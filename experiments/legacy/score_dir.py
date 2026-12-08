"""Score a directory of {id}.tif predictions against train_labels with the official metric.

Usage: .venv-metric/bin/python -m experiments.legacy.score_dir PRED_DIR OUT_CSV [--workers N]
"""
import argparse, glob, os
from multiprocessing import Pool
import numpy as np, pandas as pd, tifffile
import topometrics.leaderboard as L

def score_one(args):
    pred_p, lbl_dir = args
    vid = int(os.path.basename(pred_p)[:-4])
    pr = tifffile.imread(pred_p); gt = tifffile.imread(f"{lbl_dir}/{vid}.tif")
    assert pr.shape == gt.shape, (vid, pr.shape, gt.shape)
    r = L.compute_leaderboard_score(predictions=pr, labels=gt, dims=(0, 1, 2), spacing=(1, 1, 1),
        surface_tolerance=2.0, voi_connectivity=26, voi_transform="one_over_one_plus", voi_alpha=0.3,
        combine_weights=(0.3, 0.35, 0.35), fg_threshold=None, ignore_label=2, ignore_mask=None)
    c = r.topo.counts_by_dim
    return dict(id=vid, score=float(np.clip(r.score, 0, 1)), topo=r.topo.toposcore, sdice=r.surface_dice,
                voi=r.voi.voi_score, voi_split=r.voi.voi_split, voi_merge=r.voi.voi_merge,
                b0=c[0], b1=c[1], b2=c[2], pred_fg=float((pr > 0).mean()))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("pred_dir"); ap.add_argument("out_csv")
    ap.add_argument("--lbl_dir", default="data/raw/train_labels"); ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    jobs = [(p, a.lbl_dir) for p in sorted(glob.glob(f"{a.pred_dir}/*.tif"))]
    with Pool(a.workers) as p: rows = p.map(score_one, jobs, chunksize=1)
    df = pd.DataFrame(rows).merge(pd.read_csv("data/raw/train.csv"), on="id")
    os.makedirs(os.path.dirname(a.out_csv) or ".", exist_ok=True); df.to_csv(a.out_csv, index=False)
    cols = ["score", "topo", "sdice", "voi", "voi_split", "voi_merge"]
    print(f"n={len(df)}"); print(df[cols].mean().round(4).to_string())
    print(df.groupby("scroll_id")[cols].mean().round(3).assign(n=df.groupby("scroll_id").size()).to_string())
