"""
multistain_data.py — Biopsy-level, multi-stain feature bags for the UNICORN-style
fusion model (see multistain_model.py).

The single-stain scripts (MIL.py, regression_MIL.py) treat one *slide* as one bag.
Here the unit of prediction is the *biopsy*: every slide of the biopsy is grouped by
its stain, so one sample is a stack of per-stain patch bags.

Inputs (flat; produced by TRIDENT and define_labels.py / define_regression_labels.py):

    features_path/{slide_id}.h5     keys 'features' (N, D), 'coords' (N, 2)
    labels_path/{slide_id}.npy      [time, event]  or  scalar (regression)
    labels CSV                      file_name, biopsy_number, stain, split

The labels CSV (loaded with mil_utils.load_labels_table) gives every slide its
biopsy, its stain and its train/val split.  All slides of a biopsy carry the same
survival/regression label, so the biopsy label is read from the first slide found.

Fixed patch count per stain
---------------------------
``__getitem__`` returns a dense ``X`` of shape ``(n_stains, patches_per_stain, D)``.
Bags larger than ``patches_per_stain`` are subsampled; bags smaller than it are
*tiled* (patches repeated) rather than zero-padded.  This keeps every sequence the
same length, so the patch-level transformer needs no padding mask and can use the
memory-efficient attention kernels — and it is close to exact: attending over k
identical copies of a patch set gives the same softmax-weighted output as attending
over the set once (each weight is simply split across its copies).  Only the stain
axis is masked, via ``stain_mask``.

``stain_dropout`` optionally masks out available stains at random during training, so
the model sees stain combinations other than the one each biopsy happens to carry.

Returned sample (all tensors, so torch's default collate stacks them):

    X          (n_stains, patches_per_stain, D)  float32, zeros where the stain is absent
    stain_mask (n_stains,)                       bool, True where the stain is present
    Y          (n_label,)                        float32, [time, event] or [target]
    coords     (n_stains, patches_per_stain, 2)  float32, only with ``coords_path``
"""

import mmap
import os

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from mil_utils import (  # noqa: F401
    StainVocabulary,
    bag_group,
    canon_stain,
    coords_file,
    discover_bags,
    drop_empty_bags,
)


# ---------------------------------------------------------------------------
# Indexing: features + labels + labels table -> one record per biopsy
# ---------------------------------------------------------------------------
def index_biopsies(
    features_path,
    labels_path,
    table,
    vocab,
    file_ext=".h5",
    authorized_slides=None,
    min_stains=1,
    verbose=True,
) -> list:
    """Group the slides under ``features_path`` into one record per biopsy.

    ``table`` is the labels table (mil_utils.load_labels_table): it gives each
    slide its biopsy and its stain. Returns a list of dicts::

        {"biopsy": str,                       # biopsy_number
         "label": np.ndarray,                 # from the first labelled slide
         "slides": {stain_idx: [h5 path, ...]},
         "bag_names": [bag name, ...]}

    Slides are dropped when they are not in the table, have no label file, have
    a stain outside ``vocab``, are excluded by ``authorized_slides``, or their
    feature file is empty or unreadable (a truncated .h5 from an interrupted
    extraction — listed by drop_empty_bags rather than crashing a worker
    mid-epoch). Biopsies left with fewer than ``min_stains`` stains are dropped.
    """
    bags = discover_bags(features_path, extensions=(file_ext,))
    labelled = set(discover_bags(labels_path, extensions=(".npy",)))

    dropped = {"unauthorized": 0, "no_label": 0, "not_in_csv": 0, "other_stain": 0}
    candidates = []
    for bag in bags:
        if authorized_slides is not None and bag not in authorized_slides:
            dropped["unauthorized"] += 1
            continue
        if bag not in labelled:
            dropped["no_label"] += 1
            continue
        if bag not in table.index:
            dropped["not_in_csv"] += 1
            continue
        stain_idx = vocab.index_of(table.at[bag, "stain"])
        if stain_idx is None:
            dropped["other_stain"] += 1
            continue
        candidates.append((bag, stain_idx))

    # Header-only check of the slides that would be used.
    usable = set(drop_empty_bags(features_path, [b for b, _ in candidates], file_ext))
    dropped["empty_or_unreadable"] = len(candidates) - len(usable)

    groups = {}
    for bag, stain_idx in candidates:
        if bag not in usable:
            continue
        biopsy = bag_group(bag, table)
        rec = groups.setdefault(
            biopsy, {"biopsy": biopsy, "label": None, "slides": {}, "bag_names": []}
        )
        rec["slides"].setdefault(stain_idx, []).append(
            os.path.join(features_path, f"{bag}{file_ext}")
        )
        rec["bag_names"].append(bag)
        if rec["label"] is None:
            rec["label"] = np.load(os.path.join(labels_path, f"{bag}.npy")).ravel()

    records = [r for r in groups.values() if len(r["slides"]) >= min_stains]

    if verbose:
        n_short = len(groups) - len(records)
        print(f"  [{features_path}] {len(records)} biopsies from {len(bags)} slides")
        print(
            f"    dropped slides — no label: {dropped['no_label']}, "
            f"not in labels CSV: {dropped['not_in_csv']}, "
            f"stain not in vocabulary: {dropped['other_stain']}, "
            f"not authorized: {dropped['unauthorized']}, "
            f"empty or unreadable: {dropped['empty_or_unreadable']}"
        )
        if n_short:
            print(f"    dropped {n_short} biopsies with < {min_stains} stain(s)")
        counts = np.zeros(len(vocab), dtype=int)
        for r in records:
            for s in r["slides"]:
                counts[s] += 1
        avail = ", ".join(
            f"{name}: {c} ({100 * c / max(len(records), 1):.0f}%)"
            for name, c in zip(vocab.names, counts)
        )
        print(f"    stain availability — {avail}")

    return records


def split_records(records, table):
    """Split records into (train, val, test) by the labels table's split column.

    define_labels.py splits by patient, so a biopsy's slides always share one
    split; a biopsy whose slides disagree is an error rather than a guess. Only
    biopsies explicitly in "train" are trained on — in particular, test biopsies
    never are.
    """
    out = {"train": [], "val": [], "test": []}
    for rec in records:
        splits = set(table.loc[rec["bag_names"], "split"])
        if len(splits) != 1 or not splits <= out.keys():
            raise ValueError(
                f"Biopsy {rec['biopsy']} has slides in splits {sorted(splits)}; "
                "expected exactly one of train / val / test."
            )
        out[splits.pop()].append(rec)
    return out["train"], out["val"], out["test"]


# ---------------------------------------------------------------------------
# Patch selection
# ---------------------------------------------------------------------------
def _choose_indices(n: int, n_patches: int, random: bool) -> np.ndarray:
    """Return ``n_patches`` sorted row indices into a bag of ``n`` patches.

    Subsamples when ``n > n_patches`` and tiles when ``n < n_patches``.  With
    ``random=False`` the selection is evenly spaced and deterministic (used for
    validation / inference so scores are reproducible); with ``random=True`` it is
    a fresh random draw each epoch, which doubles as patch-dropout augmentation.
    Indices are sorted because h5py fancy indexing requires increasing selections.
    """
    if not random:
        return np.round(np.linspace(0, n - 1, n_patches)).astype(np.int64)
    if n >= n_patches:
        idx = np.random.permutation(n)[:n_patches]
    else:
        reps = -(-n_patches // n)  # ceil
        idx = np.concatenate([np.random.permutation(n) for _ in range(reps)])[:n_patches]
    idx.sort()
    return idx


def _bag_shape(path) -> tuple:
    """(n_patches, feat_dim) of a feature file, without reading the features."""
    if path.endswith(".h5"):
        with h5py.File(path, "r") as f:
            return tuple(f["features"].shape)
    return tuple(np.load(path, mmap_mode="r").shape)


def _read_rows(path, rows: np.ndarray) -> np.ndarray:
    """Read the given (sorted, unique) feature rows from an .h5 or .npy bag.

    The .npy memmap is marked MADV_RANDOM: the rows are scattered (512 of tens of
    thousands), and the kernel's default readahead would read ~128 KB around each
    5 KB row, so most of the disk traffic would be rows never used.
    """
    if path.endswith(".h5"):
        with h5py.File(path, "r") as f:
            return np.asarray(f["features"][rows])
    arr = np.load(path, mmap_mode="r")
    mm = getattr(arr, "_mmap", None)
    if mm is not None and hasattr(mmap, "MADV_RANDOM"):  # Linux, Python 3.8+
        mm.madvise(mmap.MADV_RANDOM)
    return np.asarray(arr[rows])


def _prefetch_rows(path, rows: np.ndarray) -> None:
    """Ask the kernel to start reading the given (sorted, unique) rows of an .npy bag.

    Copying rows out of a memmap faults their pages in one at a time, so a worker
    has a single read in flight and waits out the storage latency for each 5 KB
    row. POSIX_FADV_WILLNEED queues all the rows' reads at once without waiting,
    and the copy then finds them in (or on their way to) the page cache. One
    request per run of consecutive rows. No-op for .h5 and where fadvise does not
    exist (Windows).
    """
    if not hasattr(os, "posix_fadvise") or path.endswith(".h5") or rows.size == 0:
        return
    arr = np.load(path, mmap_mode="r")
    if arr.ndim != 2 or not arr.flags.c_contiguous:
        return
    row_bytes = arr.strides[0]
    breaks = np.flatnonzero(np.diff(rows) != 1) + 1
    starts = rows[np.r_[0, breaks]]
    ends = rows[np.r_[breaks - 1, rows.size - 1]] + 1
    fd = os.open(path, os.O_RDONLY)
    try:
        for a, b in zip(starts.tolist(), ends.tolist()):
            os.posix_fadvise(fd, arr.offset + a * row_bytes, (b - a) * row_bytes,
                             os.POSIX_FADV_WILLNEED)
    finally:
        os.close(fd)


def _read_stain_bag(paths, n_patches: int, random: bool):
    """Load ``n_patches`` feature rows from one stain's slide file(s).

    Slides of the same stain within a biopsy are treated as one concatenated bag.
    Only the selected rows are read from disk (h5py fancy indexing / .npy memmap), so
    a 100k-patch slide costs the same as a small one.  Rows containing non-finite
    values are dropped (UNI-v2 bags hold a few failed patches, and a single NaN row
    turns the whole loss NaN); the selection is then refilled from the surviving rows.

    Returns a ``(n_patches, D)`` float32 tensor, or None when nothing usable is left.
    """
    return _load_stain_bag(_plan_stain_bag(paths, n_patches, random), n_patches, random)


def _plan_stain_bag(paths, n_patches: int, random: bool):
    """The rows ``_read_stain_bag`` reads: a list of (path, unique sorted rows,
    inverse), or None for an empty bag. Planning every stain of a biopsy first lets
    the dataset queue all their reads (_prefetch_rows) before waiting on any."""
    counts = [_bag_shape(p)[0] for p in paths]
    total = int(sum(counts))
    if total == 0:
        return None

    idx = _choose_indices(total, n_patches, random)
    plan = []
    offset = 0
    for p, c in zip(paths, counts):
        sel = idx[(idx >= offset) & (idx < offset + c)] - offset
        if sel.size:
            uniq, inv = np.unique(sel, return_inverse=True)
            plan.append((p, uniq, inv))
        offset += c
    return plan


def _prefetch_plans(plans) -> None:
    for plan in plans:
        for p, uniq, _ in plan or ():
            _prefetch_rows(p, uniq)


# Gap between the slides of one stain bag in the returned coordinates: the
# slides are placed side by side along x, this far apart, so no spatial edge of
# the graph model (StainGraphMIL) ever links two slides.
_SLIDE_GAP = 1e6


def _read_coords(coords_path, feat_path, rows: np.ndarray) -> np.ndarray:
    """Coordinates of the given (sorted, unique) rows of a feature file, in patch
    units when TRIDENT recorded the patch step (as in mil_utils.BagDataset).

    Read from ``coords_path``: TRIDENT's {slide}_patches.h5 (or {slide}.h5), whose
    rows match the feature rows one to one (see check_npy_features.py).
    """
    name = os.path.splitext(os.path.basename(feat_path))[0]
    path = coords_file(coords_path, name, ".h5")
    with h5py.File(path, "r") as f:
        ds = f["coords"]
        n_feat = _bag_shape(feat_path)[0]
        if ds.shape[0] != n_feat:
            raise ValueError(
                f"{name}: {ds.shape[0]} coordinates in {path} but {n_feat} feature rows."
            )
        c = np.asarray(ds[rows], dtype=np.float32)
        step = ds.attrs.get("patch_size_level0")
    return c / float(step) if step else c


def _load_stain_bag(plan, n_patches: int, random: bool, coords_path=None):
    """Read the rows of a ``_plan_stain_bag`` plan; see ``_read_stain_bag``.

    With ``coords_path``, returns ``(features, coords)``: the (n_patches, 2)
    coordinates of the same rows, the slides of the bag set ``_SLIDE_GAP`` apart.
    """
    if not plan:
        return None
    chunks = [_read_rows(p, uniq)[inv] for p, uniq, inv in plan]
    x = np.concatenate(chunks).astype(np.float32, copy=False)
    c = None
    if coords_path is not None:
        parts, shift = [], 0.0
        for p, uniq, inv in plan:
            ck = _read_coords(coords_path, p, uniq)[inv]
            ck[:, 0] += shift - ck[:, 0].min()
            shift = float(ck[:, 0].max()) + _SLIDE_GAP
            parts.append(ck)
        c = np.concatenate(parts)

    keep = np.isfinite(x).all(axis=1)
    if not keep.all():
        x = x[keep]
        c = None if c is None else c[keep]
        if x.shape[0] == 0:
            return None
        sel = _choose_indices(x.shape[0], n_patches, random)
        x = x[sel]
        c = None if c is None else c[sel]
    x = torch.from_numpy(np.ascontiguousarray(x))
    if coords_path is None:
        return x
    return x, torch.from_numpy(np.ascontiguousarray(c, dtype=np.float32))


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class MultiStainBiopsyDataset(Dataset):
    """One sample per biopsy: a fixed-size patch bag for every available stain.

    Arguments:
        records: Output of ``index_biopsies`` (possibly concatenated across cohorts
            and split by ``split_records``).
        n_stains: Size of the stain vocabulary — the first axis of ``X``.
        patches_per_stain: Patches sampled per stain (see the module docstring).
        random_subsample: Draw a fresh random patch subset on every access. Set True
            for training, False for validation / inference.
        feat_dim: Feature dimension. Read from the first record when None.
        stain_dropout: Probability of masking out each *available* stain, drawn
            independently per stain on every access (see ``__getitem__``). Training-time
            augmentation only — leave at 0.0 for validation / inference.
        per_slide: Keep the slides of a stain apart instead of pooling their
            patches: ``X`` becomes ``(n_stains, max_slides, patches_per_stain, D)``
            — ``patches_per_stain`` patches *per slide* — with a ``slide_mask``
            ``(n_stains, max_slides)``, for MultiStainFusion(per_slide=True).
        max_slides: Slide slots per stain in per-slide mode. A stain with more
            slides uses a fresh random subset of them on each training access and
            the first ``max_slides`` (by name) otherwise.
        dtype: dtype of the returned ``X``. ``torch.float16`` halves the batch the
            DataLoader workers hand over and the copy to the GPU; the consumer must
            then cast ``X`` back to float32 on the device.
        coords_path: Folder of TRIDENT's patch files ({slide}_patches.h5). When
            set, each sample also holds ``coords`` (n_stains, patches_per_stain, 2):
            the patches' positions (patch units, the slides of a stain placed
            side by side, far apart; zeros where the stain is absent), for the
            graph model. Not supported with ``per_slide``.
    """

    def __init__(
        self,
        records,
        n_stains: int,
        patches_per_stain: int = 512,
        random_subsample: bool = True,
        feat_dim: int = None,
        stain_dropout: float = 0.0,
        per_slide: bool = False,
        max_slides: int = 4,
        dtype: torch.dtype = torch.float32,
        coords_path: str = None,
    ) -> None:
        if coords_path is not None and per_slide:
            raise ValueError("coords_path is not supported with per_slide.")
        self.coords_path = coords_path
        self.records = list(records)
        self.n_stains = n_stains
        self.patches_per_stain = patches_per_stain
        self.random_subsample = random_subsample
        self.per_slide = per_slide
        self.max_slides = max_slides
        self.dtype = dtype
        self.stain_dropout = float(stain_dropout)
        if not 0.0 <= self.stain_dropout < 1.0:
            raise ValueError(f"stain_dropout must be in [0, 1), got {stain_dropout}.")
        self.feat_dim = feat_dim if feat_dim is not None else self._peek_feat_dim()

    def _peek_feat_dim(self) -> int:
        for rec in self.records:
            for paths in rec["slides"].values():
                return int(_bag_shape(paths[0])[1])
        raise ValueError("Cannot infer feat_dim: no records with feature files.")

    def __len__(self) -> int:
        return len(self.records)

    def _keep_stains(self, rec) -> list:
        """Stain indices to load for this access, after stain dropout.

        Each available stain is dropped independently with probability
        ``stain_dropout``.  Biopsies vary in which stains they have, so without this
        the model never sees a stain combination other than the one each biopsy
        happens to carry, and the aggregator is free to lean on whichever stain is
        near-universal.  Dropping is decided *before* the features are read, so a
        dropped stain costs no disk I/O.

        At least one stain always survives — an empty mask would make the
        aggregator's attention softmax undefined — so single-stain biopsies are never
        emptied, and an all-dropped draw falls back to one randomly kept stain.
        """
        stain_ids = list(rec["slides"])
        if self.stain_dropout <= 0.0 or len(stain_ids) <= 1:
            return stain_ids
        keep = [s for s in stain_ids if np.random.rand() >= self.stain_dropout]
        return keep or [stain_ids[np.random.randint(len(stain_ids))]]

    def _slide_paths(self, paths) -> list:
        """At most ``max_slides`` of a stain's slides for this access."""
        paths = sorted(paths)
        if len(paths) <= self.max_slides:
            return paths
        if self.random_subsample:
            pick = np.random.choice(len(paths), self.max_slides, replace=False)
            return [paths[k] for k in sorted(pick)]
        return paths[: self.max_slides]

    def _getitem_per_slide(self, rec):
        X = torch.zeros(
            self.n_stains, self.max_slides, self.patches_per_stain, self.feat_dim,
            dtype=self.dtype,
        )
        slide_mask = torch.zeros(self.n_stains, self.max_slides, dtype=torch.bool)
        # Plan every slide's rows, queue all their reads, then read.
        jobs = [
            (stain_idx, slot,
             _plan_stain_bag([path], self.patches_per_stain, self.random_subsample))
            for stain_idx in self._keep_stains(rec)
            for slot, path in enumerate(self._slide_paths(rec["slides"][stain_idx]))
        ]
        _prefetch_plans(plan for _, _, plan in jobs)
        for stain_idx, slot, plan in jobs:
            bag = _load_stain_bag(plan, self.patches_per_stain, self.random_subsample)
            if bag is None:
                continue
            X[stain_idx, slot] = bag
            slide_mask[stain_idx, slot] = True

        if not bool(slide_mask.any()):
            # Same guard as the pooled path: one zero-filled slide keeps the sample
            # valid instead of an all-False mask (undefined softmax).
            print(f"[WARN] {rec['biopsy']}: no usable patches; using a zero bag.")
            slide_mask[next(iter(rec["slides"]), 0), 0] = True

        return {
            "X": X,
            "slide_mask": slide_mask,
            "stain_mask": slide_mask.any(-1),
            "Y": torch.as_tensor(rec["label"], dtype=torch.float32).view(-1),
        }

    def __getitem__(self, i):
        rec = self.records[i]
        if self.per_slide:
            return self._getitem_per_slide(rec)
        X = torch.zeros(
            self.n_stains, self.patches_per_stain, self.feat_dim, dtype=self.dtype
        )
        stain_mask = torch.zeros(self.n_stains, dtype=torch.bool)
        coords = (
            torch.zeros(self.n_stains, self.patches_per_stain, 2)
            if self.coords_path is not None else None
        )

        # Plan every stain's rows, queue all their reads, then read.
        jobs = [
            (stain_idx, _plan_stain_bag(rec["slides"][stain_idx], self.patches_per_stain,
                                        self.random_subsample))
            for stain_idx in self._keep_stains(rec)
        ]
        _prefetch_plans(plan for _, plan in jobs)
        for stain_idx, plan in jobs:
            bag = _load_stain_bag(plan, self.patches_per_stain, self.random_subsample,
                                  self.coords_path)
            if bag is None:
                continue
            if coords is not None:
                bag, coords[stain_idx] = bag[0], bag[1]
            X[stain_idx] = bag
            stain_mask[stain_idx] = True

        if not bool(stain_mask.any()):
            # Every stain of this biopsy failed to load (all-NaN features). Keep the
            # sample valid — an all-False mask would make the aggregator's softmax
            # undefined — by presenting one zero-filled stain.
            print(f"[WARN] {rec['biopsy']}: no usable patches; using a zero bag.")
            stain_mask[next(iter(rec["slides"]), 0)] = True

        out = {
            "X": X,
            "stain_mask": stain_mask,
            "Y": torch.as_tensor(rec["label"], dtype=torch.float32).view(-1),
        }
        if coords is not None:
            out["coords"] = coords
        return out
