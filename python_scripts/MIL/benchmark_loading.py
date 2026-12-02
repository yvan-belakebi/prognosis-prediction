"""Time the multi-stain data loading: features alone, then features + coordinates.

Reads --n biopsies (one sample each, as a DataLoader worker would) and splits the
time between the feature reads (.npy rows) and the coordinate reads (TRIDENT
{slide}_patches.h5, graph models only), so a starved run shows which one is slow.

    python python_scripts/MIL/benchmark_loading.py --features_path F --labels_path L \
        --labels_csv C --file_ext .npy --coords_path P --stains HE_HES PAS ...
"""
import argparse
import time

import numpy as np

from mil_utils import load_labels_table
from multistain_data import (
    StainVocabulary, _load_stain_bag, _plan_stain_bag, _prefetch_plans, _read_coords,
    index_biopsies,
)

p = argparse.ArgumentParser()
for a in ("--features_path", "--labels_path", "--labels_csv", "--coords_path"):
    p.add_argument(a, required=a != "--coords_path")
p.add_argument("--file_ext", default=".npy")
p.add_argument("--stains", nargs="+", required=True)
p.add_argument("--patches_per_stain", type=int, default=256)
p.add_argument("--n", type=int, default=20)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

vocab = StainVocabulary(args.stains)
records = index_biopsies(args.features_path, args.labels_path,
                         load_labels_table(args.labels_csv), vocab,
                         file_ext=args.file_ext, verbose=False)
rng = np.random.default_rng(args.seed)
picked = [records[i] for i in rng.choice(len(records), min(args.n, len(records)),
                                         replace=False)]

t_plan = t_feat = t_coords = 0.0
n_slides = 0
for rec in picked:
    t0 = time.perf_counter()
    plans = [_plan_stain_bag(paths, args.patches_per_stain, True)
             for paths in rec["slides"].values()]
    _prefetch_plans(plans)
    t1 = time.perf_counter()
    for plan in plans:
        _load_stain_bag(plan, args.patches_per_stain, True)
    t2 = time.perf_counter()
    if args.coords_path:
        for plan in plans:
            for path, uniq, _ in plan or ():
                _read_coords(args.coords_path, path, uniq)
                n_slides += 1
    t3 = time.perf_counter()
    t_plan += t1 - t0
    t_feat += t2 - t1
    t_coords += t3 - t2

n = len(picked)
print(f"{n} biopsies, {args.features_path}")
print(f"  plan + prefetch : {t_plan / n:6.3f} s / biopsy")
print(f"  feature rows    : {t_feat / n:6.3f} s / biopsy")
if args.coords_path:
    print(f"  coordinates     : {t_coords / n:6.3f} s / biopsy ({n_slides} slide files)")
print(f"  total           : {(t_plan + t_feat + t_coords) / n:6.3f} s / biopsy "
      f"-> one worker needs {32 * (t_plan + t_feat + t_coords) / n:.0f} s per batch of 32")
