"""Does a second stain's risk score add prognostic value beyond a first one's?

For each pair (--base, --add), the single-stain risk scores of results/eval/<split>/
<stain>/risk_scores.csv (columns biopsy, risk, time, event) are joined on the
biopsies scored by both models, then:

  1. Likelihood-ratio test, on each split separately: Cox(base) vs Cox(base + add).
     The scores are z-scored on that split, so the hazard ratios are per SD.
     Val and test were never seen in training, so the test is valid there. Train
     scores are overfitted, so train is not used.
  2. Out-of-sample check: the Cox weights of base + add are fitted on val and
     applied to test; the test C-index of base alone vs that combination, with a
     paired bootstrap 95% CI of the difference.

Only numpy and scipy are needed (Breslow partial likelihood, ties included).

Usage:
    python python_scripts/evaluate_MIL/incremental_value.py --base HE_HES --add Trichrome
    python python_scripts/evaluate_MIL/incremental_value.py --base HE_HES \
        --add PAS PASM Trichrome Congo --suffix _c1q
"""

import argparse
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import chi2


def load_pair(eval_dir, split, base, add):
    a = pd.read_csv(os.path.join(eval_dir, split, base, "risk_scores.csv"))
    b = pd.read_csv(os.path.join(eval_dir, split, add, "risk_scores.csv"))
    df = a.merge(b[["biopsy", "risk", "time", "event"]], on="biopsy", suffixes=("_a", "_b"))
    bad = (df.time_a != df.time_b) | (df.event_a != df.event_b)
    if bad.any():
        raise ValueError(f"{split}: {bad.sum()} biopsies with different time/event in the two files")
    return df.rename(columns={"time_a": "time", "event_a": "event"})[
        ["biopsy", "risk_a", "risk_b", "time", "event"]]


def neg_log_partial_lik(beta, X, time, event):
    """Breslow: risk set of an event at t = everyone with time >= t."""
    order = np.argsort(-time, kind="stable")
    X, time, event = X[order], time[order], event[order]
    eta = X @ beta
    log_cum = np.logaddexp.accumulate(eta)              # log sum over time >= current
    # tied times: the risk set is the whole tie group -> last index of the group
    last = np.searchsorted(-time, -time, side="right") - 1
    return -np.sum(event * (eta - log_cum[last]))


def fit_cox(X, time, event):
    f = lambda b: neg_log_partial_lik(b, X, time, event)
    res = minimize(f, np.zeros(X.shape[1]), method="BFGS")
    # standard errors from a central finite-difference Hessian (BFGS's own
    # inverse-Hessian estimate is too rough for that)
    k, h = len(res.x), 1e-4
    H = np.empty((k, k))
    for i in range(k):
        for j in range(k):
            ei, ej = np.eye(k)[i] * h, np.eye(k)[j] * h
            H[i, j] = (f(res.x + ei + ej) - f(res.x + ei - ej)
                       - f(res.x - ei + ej) + f(res.x - ei - ej)) / (4 * h * h)
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    return res.x, se, -res.fun


def harrell_c(risk, time, event):
    t_i, t_j = time[:, None], time[None, :]
    comparable = (event[:, None] == 1) & (t_i < t_j)
    r_i, r_j = risk[:, None], risk[None, :]
    conc = (r_i > r_j) + 0.5 * (r_i == r_j)
    return (conc * comparable).sum() / comparable.sum()


def zscore(x, ref):
    return (x - ref.mean()) / ref.std()


def lrt(df, label):
    time, event = df.time.values, df.event.values.astype(float)
    a, b = zscore(df.risk_a.values, df.risk_a.values), zscore(df.risk_b.values, df.risk_b.values)
    beta1, _, ll1 = fit_cox(a[:, None], time, event)
    beta2, se2, ll2 = fit_cox(np.c_[a, b], time, event)
    stat = 2 * (ll2 - ll1)
    print(f"  [{label}] N={len(df)}, events={int(event.sum())}, "
          f"Spearman(base, add)={df.risk_a.corr(df.risk_b, method='spearman'):.2f}")
    print(f"    base alone : HR/SD={np.exp(beta1[0]):.2f}")
    print(f"    base + add : HR/SD base={np.exp(beta2[0]):.2f}, "
          f"add={np.exp(beta2[1]):.2f} (95% CI {np.exp(beta2[1] - 1.96 * se2[1]):.2f}-"
          f"{np.exp(beta2[1] + 1.96 * se2[1]):.2f})")
    print(f"    LRT chi2={stat:.2f}, df=1, p={chi2.sf(stat, 1):.3g}")


def out_of_sample(val, test, n_boot, seed):
    a_v, b_v = val.risk_a.values, val.risk_b.values
    beta, _, _ = fit_cox(np.c_[zscore(a_v, a_v), zscore(b_v, b_v)],
                         val.time.values, val.event.values.astype(float))
    t, e = test.time.values, test.event.values.astype(int)
    base = test.risk_a.values
    comb = beta[0] * zscore(base, a_v) + beta[1] * zscore(test.risk_b.values, b_v)
    c_base, c_comb = harrell_c(base, t, e), harrell_c(comb, t, e)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(test), len(test))
        if e[i].sum() == 0:
            continue
        diffs.append(harrell_c(comb[i], t[i], e[i]) - harrell_c(base[i], t[i], e[i]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    print(f"  [val-fitted weights on test] weights base={beta[0]:.2f}, add={beta[1]:.2f}")
    print(f"    test C-index: base {c_base:.4f}, base + add {c_comb:.4f}, "
          f"diff {c_comb - c_base:+.4f} (bootstrap 95% CI {lo:+.4f} to {hi:+.4f})")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--base", default="HE_HES", help="Stain folder of the reference model.")
    p.add_argument("--add", nargs="+", required=True, help="Stain folder(s) to test, one at a time.")
    p.add_argument("--suffix", default="", help="Folder suffix of both models, e.g. _c1q.")
    p.add_argument("--eval_dir", default="results/eval")
    p.add_argument("--n_boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    base = args.base + args.suffix
    for add in args.add:
        add = add + args.suffix
        print(f"=== {base} + {add}")
        val = load_pair(args.eval_dir, "val", base, add)
        test = load_pair(args.eval_dir, "test", base, add)
        lrt(val, "val")
        lrt(test, "test")
        out_of_sample(val, test, args.n_boot, args.seed)


if __name__ == "__main__":
    main()
