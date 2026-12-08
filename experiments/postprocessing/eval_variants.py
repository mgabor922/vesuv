"""Score post-processing variants on saved validation probabilities with the official metric.

Usage: .venv-metric/bin/python -m experiments.postprocessing.eval_variants --prob_dir outputs/val/nnref_pred --out outputs/val/pp_eval.csv
"""
import argparse
import json
import glob
import os
import sys
from multiprocessing import Pool

import cc3d
import numpy as np
import pandas as pd
import tifffile
import topometrics.leaderboard as L

from experiments.postprocessing.ideas import close_per_sheet, fill_cavities, render_from_ridge, ridge_surface
from vesuv.postprocess import make_watertight, plug_edge_diagonals

THR = 0.3
MIN_CC = 20000


def dust(a, n=MIN_CC):
    return cc3d.dust(a.astype(np.uint8), threshold=n, connectivity=26).astype(bool)


VARIANTS = {
    "thr0.5 (default)": lambda p: p > 0.5,
    "thr0.3+cc20k": lambda p: dust(p > THR),
    "thr0.3+edgeplug+cc20k": lambda p: dust(plug_edge_diagonals(p > THR, p)),
    "thr0.3+watertight+cc20k": lambda p: dust(make_watertight(p > THR, p)),
    # 1st-place order: remove small -> per-sheet closing -> plug -> fill_holes
    "thr0.3+cc20k+watertight+fill": lambda p: fill_cavities(make_watertight(dust(p > THR), p)),
    "thr0.3+cc20k+close3+watertight": lambda p: make_watertight(close_per_sheet(dust(p > THR), 3), p),
    "thr0.3+cc20k+close3+watertight+fill": lambda p: fill_cavities(make_watertight(close_per_sheet(dust(p > THR), 3), p)),
    "thr0.4+watertight+cc20k": lambda p: dust(make_watertight(p > 0.4, p)),
    "thr0.5+watertight+cc20k": lambda p: dust(make_watertight(p > 0.5, p)),
    "thr0.6+watertight+cc20k": lambda p: dust(make_watertight(p > 0.6, p)),
    # idea #2 (ours): thickness re-rendering around the probability ridge
    "ridge_r1+cc20k+watertight": lambda p: make_watertight(dust(render_from_ridge(p, THR, 1.0)), p),
    "ridge_r1.5+cc20k+watertight": lambda p: make_watertight(dust(render_from_ridge(p, THR, 1.5)), p),
    "ridge_r2+cc20k+watertight": lambda p: make_watertight(dust(render_from_ridge(p, THR, 2.0)), p),
}
if os.environ.get("VARIANTS"):
    VARIANTS = {k: VARIANTS[k] for k in os.environ["VARIANTS"].split(";") if k in VARIANTS}


def score(pr, gt):
    r = L.compute_leaderboard_score(predictions=pr.astype(np.uint8), labels=gt, dims=(0, 1, 2), spacing=(1, 1, 1),
        surface_tolerance=2.0, voi_connectivity=26, voi_transform="one_over_one_plus", voi_alpha=0.3,
        combine_weights=(0.3, 0.35, 0.35), fg_threshold=None, ignore_label=2, ignore_mask=None)
    c = r.topo.counts_by_dim
    return dict(score=float(np.clip(r.score, 0, 1)), topo=r.topo.toposcore, sdice=r.surface_dice,
                voi=r.voi.voi_score, voi_split=r.voi.voi_split, voi_merge=r.voi.voi_merge,
                pieces_pred=c[0][1], pieces_gt=c[0][2], holes_pred=c[1][1], holes_gt=c[1][2], holes_matched=c[1][0])


DIST_VARIANTS = {
    # idea A (ours): render sheets as a level set of the predicted distance-to-sheet field
    "distA_d<=0.75+cc20k+watertight": lambda p, d: make_watertight(dust(d <= 0.75), p),
    "distA_d<=1.0+cc20k+watertight": lambda p, d: make_watertight(dust(d <= 1.0), p),
    "distA_d<=1.25+cc20k+watertight": lambda p, d: make_watertight(dust(d <= 1.25), p),
    # union: probability mask OR distance level set (fills where the seg head is unsure)
    "distA_p>0.3|d<=1.0+cc20k+watertight": lambda p, d: make_watertight(dust((p > THR) | (d <= 1.0)), p),
}


def run(path):
    vid = int(os.path.basename(path)[:-4])
    z = np.load(path)
    prob = z["probabilities"][1]
    dist = z["dist"].astype(np.float32) if "dist" in z.files else None
    gt = tifffile.imread(f"data/raw/train_labels/{vid}.tif")
    rows = []
    todo = [(n, (lambda f: lambda: f(prob))(f)) for n, f in VARIANTS.items()]
    if dist is not None:
        todo += [(n, (lambda f: lambda: f(prob, dist))(f)) for n, f in DIST_VARIANTS.items()
                 if not os.environ.get("VARIANTS") or n in os.environ["VARIANTS"].split(";")]
    for name, f in todo:
        pr = f()
        rows.append(dict(id=vid, variant=name, fg_ratio=float(pr[gt != 2].sum() / max((gt == 1).sum(), 1)),
                         **score(pr, gt)))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prob_dir", default="outputs/val/nnref_pred")
    ap.add_argument("--out", default="outputs/val/pp_eval.csv")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--quick", action="store_true", help="use the fixed 14-volume val_quick set")
    ap.add_argument("--n_vols", type=int, default=0, help="random subset (0 = all)")
    a = ap.parse_args()
    files = sorted(glob.glob(f"{a.prob_dir}/*.npz"))
    if a.quick:
        q = set(json.load(open("configs/splits.json"))["val_quick"])
        files = [f for f in files if int(os.path.basename(f)[:-4]) in q]
    if a.n_vols:
        files = sorted(np.random.default_rng(0).choice(files, a.n_vols, replace=False).tolist())
    with Pool(a.workers) as p:
        rows = [r for rs in p.imap_unordered(run, files) for r in rs]
    d = pd.DataFrame(rows)
    d.to_csv(a.out, index=False)
    cols = ["score", "topo", "sdice", "voi", "voi_split", "voi_merge", "pieces_pred", "pieces_gt",
            "holes_pred", "holes_gt", "holes_matched", "fg_ratio"]
    print(f"n={d.id.nunique()} volumes")
    print(d.groupby("variant", sort=False)[cols].mean().round(4).to_string())
