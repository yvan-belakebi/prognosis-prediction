"""
slide_embedding_cox.py — Survival from pretrained slide embeddings (linear probe).

Fits a ridge-penalised Cox model on the frozen slide embeddings a TRIDENT slide
encoder wrote (e.g. MADELEINE: <job_dir>/10x_256px_0px_overlap/slide_features_madeleine/
<slide>.h5, one 512-d vector per slide). Nothing of the encoder is trained: this
measures what the pretrained embedding alone says about prognosis.

One feature vector per biopsy (biopsy_number in the labels CSV), built from the
biopsy's slides of the --stains:
    mean       the mean embedding of all its slides, whatever their stain
    per_stain  one mean embedding per stain, concatenated, plus a has_<stain>
               indicator; a stain the biopsy lacks contributes zeros (after
               standardisation: the training mean)

Every feature is standardised with the training split's mean / sd. The ridge
strength is chosen by K-fold cross-validation inside the training split (C-index
on the held-out folds, one-standard-error rule, as fuse_late.py); the model is then
refitted on the whole training split and scores every split. The val and test
splits are never used for fitting or for choosing the penalty.

Outputs (in --output_dir), the risk_scores.csv layout of evaluate_survival.py, so
compute_cindex.py / compare_cindex.py / fuse_late.py / compare_foundation_models.py
read them as they read a MIL run:
    <split>/risk_scores.csv   biopsy, risk, time, event
    summary.csv               biopsies, events and C-index per split
    cv.csv                    cross-validated C-index per ridge strength
    coefficients.csv          the fitted coefficient of every feature
    config.json               the arguments, the chosen penalty, the stains

Usage:
    python python_scripts/MIL/slide_embedding_cox.py \\
        --features_path /forskning/.../RegistryTilesAndFeatures/10x_256px_0px_overlap/slide_features_madeleine \\
        --labels_csv label_csvs/labels.csv \\
        --stains PAS "HES|HE" PASM AFOG Congo \\
        --aggregation per_stain \\
        --output_dir results/eval_slide_embedding/madeleine_per_stain
"""

import argparse
import json
import os
import sys

import h5py
import numpy as np
import pandas as pd

_here = os.path.dirname(os.path.abspath(__file__))
_eval_dir = os.path.join(os.path.dirname(_here), "evaluate_MIL")
for _p in (_here, _eval_dir):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from fuse_late import choose_lambda, fit_cox  # noqa: E402
from fuse_votes import cindex  # noqa: E402
from mil_utils import StainVocabulary, load_labels_table  # noqa: E402

SPLITS = ("train", "val", "test")


def read_embedding(path):
    """The slide's embedding as a 1-D float array, or None if it is empty."""
    with h5py.File(path, "r") as f:
        x = np.asarray(f["features"][:], dtype=np.float32).reshape(-1)
    return x if x.size else None


def load_slides(features_path, table, vocab):
    """{slide: (stain index or None, embedding)} for the labelled slides on disk.

    With a vocabulary, slides of other stains are left out; without one (all
    stains), every slide gets stain index None.
    """
    slides, n_missing, n_empty, n_other = {}, 0, 0, 0
    for name, stain in table["stain"].items():
        idx = vocab.index_of(stain) if vocab is not None else None
        if vocab is not None and idx is None:
            n_other += 1
            continue
        path = os.path.join(features_path, f"{name}.h5")
        if not os.path.isfile(path):
            n_missing += 1
            continue
        x = read_embedding(path)
        if x is None:
            n_empty += 1
            continue
        slides[name] = (idx, x)
    print(
        f"Slides with an embedding: {len(slides)}  |  not in --stains: {n_other}  "
        f"|  no feature file: {n_missing}  |  empty embedding: {n_empty}"
    )
    if not slides:
        raise SystemExit(f"No slide embeddings found in {features_path}.")
    dims = {x.shape[0] for _, x in slides.values()}
    if len(dims) != 1:
        raise SystemExit(f"Slide embeddings of different sizes: {sorted(dims)}.")
    return slides


def biopsy_table(slides, table, vocab, aggregation):
    """(features, labels): one row per biopsy, indexed by biopsy_number.

    labels holds time, event and split, which every slide of a biopsy shares.
    """
    groups = {}
    for name, (idx, x) in slides.items():
        groups.setdefault(table.at[name, "biopsy_number"], []).append((name, idx, x))

    dim = next(iter(slides.values()))[1].shape[0]
    rows, labels = {}, {}
    for biopsy, members in groups.items():
        first = members[0][0]
        labels[biopsy] = {
            "time": float(table.at[first, "time"]),
            "event": int(table.at[first, "event"]),
            "split": table.at[first, "split"],
        }
        if aggregation == "mean":
            rows[biopsy] = np.mean([x for _, _, x in members], axis=0)
            continue
        vec = np.zeros(len(vocab) * dim, dtype=np.float32)
        has = np.zeros(len(vocab), dtype=np.float32)
        for s in range(len(vocab)):
            xs = [x for _, idx, x in members if idx == s]
            if xs:
                vec[s * dim:(s + 1) * dim] = np.mean(xs, axis=0)
                has[s] = 1.0
        rows[biopsy] = np.concatenate([vec, has])

    if aggregation == "mean":
        columns = [f"emb_{i}" for i in range(dim)]
    else:
        columns = [f"{s}_emb_{i}" for s in vocab.names for i in range(dim)]
        columns += [f"has_{s}" for s in vocab.names]
    feats = pd.DataFrame.from_dict(rows, orient="index", columns=columns)
    labels = pd.DataFrame.from_dict(labels, orient="index").loc[feats.index]
    feats.index.name = labels.index.name = "biopsy"
    return feats, labels


def standardise(feats, train_mask, vocab, aggregation):
    """Standardise every column with the training biopsies' mean / sd.

    per_stain: an embedding column is standardised over the training biopsies that
    have that stain, and an absent stain is set to 0 (= that training mean), so
    absence is carried by the has_<stain> indicator alone.
    """
    X = feats.to_numpy(dtype=np.float64).copy()
    if aggregation == "mean":
        present = np.ones_like(X, dtype=bool)
    else:
        dim = (X.shape[1] - len(vocab)) // len(vocab)
        has = X[:, -len(vocab):] > 0
        present = np.ones_like(X, dtype=bool)
        present[:, : len(vocab) * dim] = np.repeat(has, dim, axis=1)
    for j in range(X.shape[1]):
        ref = X[train_mask & present[:, j], j]
        mu = ref.mean() if ref.size else 0.0
        sd = ref.std() if ref.size else 1.0
        X[:, j] = np.where(present[:, j], (X[:, j] - mu) / (sd if sd > 0 else 1.0), 0.0)
    return X


def main():
    p = argparse.ArgumentParser(
        description="Ridge Cox model on frozen slide embeddings, per biopsy.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--features_path", required=True,
                   help="TRIDENT slide_features_<encoder> dir (one <slide>.h5 per slide).")
    p.add_argument("--labels_csv", required=True,
                   help="define_labels.py CSV: file_name, biopsy_number, stain, "
                        "time, event, split.")
    p.add_argument("--stains", nargs="+", default=None,
                   help="Stains to use; '|' merges source names (\"HES|HE\"). "
                        "Default: every stain (only with --aggregation mean).")
    p.add_argument("--aggregation", choices=["mean", "per_stain"], default="mean",
                   help="How a biopsy's slide embeddings become one feature vector.")
    p.add_argument("--lambdas", nargs="+", type=float,
                   default=[1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0,
                            300.0, 1000.0, 3000.0, 1e4],
                   help="Ridge strengths tried in cross-validation.")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output_dir", required=True)
    args = p.parse_args()
    if args.aggregation == "per_stain" and not args.stains:
        p.error("--aggregation per_stain needs --stains.")

    table = load_labels_table(args.labels_csv)
    missing = {"time", "event"} - set(table.columns)
    if missing:
        p.error(f"{args.labels_csv} is missing column(s) {sorted(missing)}.")
    vocab = StainVocabulary(args.stains) if args.stains else None

    slides = load_slides(args.features_path, table, vocab)
    feats, labels = biopsy_table(slides, table, vocab, args.aggregation)
    train = (labels["split"] == "train").to_numpy()
    if not train.any():
        p.error("No biopsy in the train split.")
    X = standardise(feats, train, vocab, args.aggregation)
    time = labels["time"].to_numpy(float)
    event = labels["event"].to_numpy(int)

    for s in SPLITS:
        m = (labels["split"] == s).to_numpy()
        print(f"  {s:5s} biopsies: {m.sum():6d}  events: {int(event[m].sum()):5d}")
    print(f"Features per biopsy: {X.shape[1]} ({args.aggregation})")

    lam, cv = choose_lambda(
        X[train], time[train], event[train], args.lambdas, args.folds, args.seed
    )
    print(f"Ridge lambda={lam:g} (CV C-index on train "
          f"{cv.set_index('lambda').loc[lam, 'cv_cindex']:.4f})")
    if lam in (min(args.lambdas), max(args.lambdas)):
        print(f"  [WARN] lambda={lam:g} is at the edge of --lambdas; extend the grid "
              f"past it, the best penalty may lie beyond.")
    beta = fit_cox(X[train], time[train], event[train], lam)
    risk = X @ beta

    os.makedirs(args.output_dir, exist_ok=True)
    summary = []
    for s in SPLITS:
        m = (labels["split"] == s).to_numpy()
        if not m.any():
            continue
        out = labels.loc[m, ["time", "event"]].assign(risk=risk[m])[["risk", "time", "event"]]
        out_dir = os.path.join(args.output_dir, s)
        os.makedirs(out_dir, exist_ok=True)
        out.reset_index().to_csv(os.path.join(out_dir, "risk_scores.csv"), index=False)
        c = cindex(out, "risk")
        tag = "  (in-sample)" if s == "train" else ""
        print(f"[{s}] C-index {c:.4f}  ({m.sum()} biopsies, {int(out['event'].sum())} events){tag}")
        summary.append(dict(split=s, biopsies=int(m.sum()),
                            events=int(out["event"].sum()), c_index=c))

    pd.DataFrame(summary).to_csv(os.path.join(args.output_dir, "summary.csv"), index=False)
    cv.to_csv(os.path.join(args.output_dir, "cv.csv"), index=False)
    pd.DataFrame({"feature": feats.columns, "coefficient": beta}).to_csv(
        os.path.join(args.output_dir, "coefficients.csv"), index=False
    )
    with open(os.path.join(args.output_dir, "config.json"), "w") as f:
        json.dump({**vars(args), "chosen_lambda": lam,
                   "stain_names": vocab.names if vocab else None}, f, indent=2)
    print(f"\nRisk scores -> {args.output_dir}/<split>/risk_scores.csv")


if __name__ == "__main__":
    main()
