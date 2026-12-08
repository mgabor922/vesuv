"""Score predictions on validation volumes with the official metric.

Two input modes:
  --probs DIR   probability volumes ({id}.npz from scripts/predict.py or nnUNetv2_predict); the final
                pipeline (vesuv.pipeline.probability_to_mask) is applied before scoring.
  --masks DIR   binary masks ({id}.tif, e.g. an unzipped submission), scored as they are.

Prints the mean score with its parts, and the mean per scroll; writes per-volume rows to --out.
Must run with the metric environment (.venv-metric, see README).

Usage:
  .venv-metric/bin/python scripts/evaluate.py --probs outputs/val/ref --split val_quick
"""
import argparse
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from vesuv.data import RAW_DIR, label_path, load_probability, load_split, read_volume
from vesuv.metric import score_volume
from vesuv.pipeline import probability_to_mask

COLS = ["score", "topo", "sdice", "voi", "voi_split", "voi_merge", "pieces_pred", "pieces_gt", "holes_pred", "holes_gt"]


def _score(job):
    """Score one volume (runs in a worker process; the metric is CPU-bound, ~30-60 s per volume)."""
    vid, path, mode = job
    label = read_volume(label_path(vid))
    mask = probability_to_mask(load_probability(path)) if mode == "probs" else read_volume(path) > 0
    return dict(id=vid, **score_volume(mask, label))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--probs", help="directory of {id}.npz probability volumes")
    src.add_argument("--masks", help="directory of {id}.tif binary masks")
    ap.add_argument("--split", default="val", help="configs/splits.json key: val or val_quick")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", help="per-volume CSV (default: <input dir>/scores_<split>.csv)")
    a = ap.parse_args()

    mode, folder = ("probs", Path(a.probs)) if a.probs else ("masks", Path(a.masks))
    ext = ".npz" if mode == "probs" else ".tif"
    jobs = [(vid, folder / f"{vid}{ext}", mode) for vid in load_split(a.split)]
    missing = [str(p) for _, p, _ in jobs if not p.exists()]
    if missing:  # fail early rather than report a mean over a partial split
        raise SystemExit(f"{len(missing)} predictions missing, e.g. {missing[0]}")
    # One volume per task (chunksize 1): volumes take very different times, so this balances the workers.
    # Each worker needs a few GB (volumes + the metric's Betti matching); 16 workers peaked around 70 GB RAM.
    with Pool(a.workers) as pool:
        rows = pool.map(_score, jobs, chunksize=1)
    df = pd.DataFrame(rows).merge(pd.read_csv(RAW_DIR / "train.csv"), on="id")  # adds scroll_id
    out = Path(a.out) if a.out else folder / f"scores_{a.split}.csv"
    df.to_csv(out, index=False)
    print(f"{len(df)} volumes ({a.split}), per-volume scores -> {out}")
    print(df[COLS].mean().round(4).to_string())
    print("\nmean score per scroll:")
    print(df.groupby("scroll_id").score.agg(["mean", "count"]).round(3).to_string())


if __name__ == "__main__":
    main()
