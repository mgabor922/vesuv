"""Sweep binarisation threshold x small-component removal on saved probabilities, official metric.

Usage: .venv-metric/bin/python -m experiments.postprocessing.sweep_threshold PROB_DIR OUT_CSV
PROB_DIR holds nnU-Net {id}.npz files with 'probabilities' of shape (C, Z, Y, X).
"""
import glob, itertools, os, sys
from multiprocessing import Pool
import cc3d, numpy as np, pandas as pd, tifffile
import topometrics.leaderboard as L

THRESHOLDS = [float(x) for x in os.environ.get("THRS", "0.4,0.5,0.6,0.7").split(",")]
MIN_SIZES = [int(x) for x in os.environ.get("MINS", "0,1000,20000").split(",")]


def score(pr, gt):
    r = L.compute_leaderboard_score(predictions=pr, labels=gt, dims=(0, 1, 2), spacing=(1, 1, 1),
        surface_tolerance=2.0, voi_connectivity=26, voi_transform="one_over_one_plus", voi_alpha=0.3,
        combine_weights=(0.3, 0.35, 0.35), fg_threshold=None, ignore_label=2, ignore_mask=None)
    return float(np.clip(r.score, 0, 1)), r.topo.toposcore, r.surface_dice, r.voi.voi_score


def run(path):
    vid = int(os.path.basename(path)[:-4])
    prob = np.load(path)["probabilities"][1]
    gt = tifffile.imread(f"data/raw/train_labels/{vid}.tif")
    rows = []
    for t, m in itertools.product(THRESHOLDS, MIN_SIZES):
        pr = (prob > t).astype(np.uint8)
        if m:
            pr = cc3d.dust(pr, threshold=m, connectivity=26, in_place=True)
        s = score(pr, gt)
        rows.append(dict(id=vid, thr=t, min_cc=m, score=s[0], topo=s[1], sdice=s[2], voi=s[3]))
    return rows


if __name__ == "__main__":
    files = sorted(glob.glob(f"{sys.argv[1]}/*.npz"))
    with Pool(int(os.environ.get("WORKERS", 18))) as p:
        rows = [r for rs in p.imap_unordered(run, files) for r in rs]
    d = pd.DataFrame(rows)
    d.to_csv(sys.argv[2], index=False)
    t = d.groupby(["thr", "min_cc"])[["score", "topo", "sdice", "voi"]].mean().round(4)
    print(t.to_string())
    print("best:", t.score.idxmax(), t.score.max())
