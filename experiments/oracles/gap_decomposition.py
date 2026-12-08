"""Where is the remaining score lost? Decompose disagreeing voxels and fix each kind with GT.

Kinds (inside the annotated region, after the scorer's ignore mask):
  near   : disagreement within 2 voxels of the other side (position / thickness errors)
  extra  : predicted voxels > 2 voxels from any GT sheet (extra sheets, false positives, unlabelled sheets)
  missed : GT voxels > 2 voxels from any prediction (sheets or sheet regions we did not predict)

Oracles (each fixes one kind with GT, others untouched):
  fix_extra  : remove predicted voxels > 2 from GT
  fix_missed : add GT voxels > 2 from the prediction
  fix_near   : inside the 2-voxel band around the prediction, replace prediction by GT
  fix_all    : all three (≈ GT)
Also: GT shifted by 1 voxel along x, the score of "perfect but 1 voxel off".

Usage: .venv-metric/bin/python -m experiments.oracles.gap_decomposition [--all]
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ndi

from experiments._common import dust, score  # noqa: E402
from vesuv.postprocess import make_watertight  # noqa: E402

B = 2


def run(vid):
    prob = np.load(f"outputs/val/nnref_pred/{vid}.npz")["probabilities"][1]
    gt = tifffile.imread(f"data/raw/train_labels/{vid}.tif")
    roi = gt != 2
    g = gt == 1
    p = make_watertight(dust(prob > 0.3), prob) & roi
    dg = ndi.distance_transform_edt(~g)
    dp = ndi.distance_transform_edt(~p)
    union = (p | g).sum()
    near_band = dp <= B
    extra = p & (dg > B)
    missed = g & (dp > B)
    stats = dict(id=vid,
                 frac_agree=(p & g).sum() / union,
                 frac_pred_only_near=(p & ~g & (dg <= B)).sum() / union,
                 frac_pred_only_far=extra.sum() / union,
                 frac_gt_only_near=(g & ~p & (dp <= B)).sum() / union,
                 frac_gt_only_far=missed.sum() / union)
    variants = {
        "baseline": p,
        "fix_extra": p & ~extra,
        "fix_missed": p | missed,
        "fix_near": (p & ~near_band) | (g & near_band),
        "fix_all": ((p & ~near_band) | (g & near_band) | missed) & ~extra,
        "GT_shift1": np.roll(g, 1, axis=2) & roi,
    }
    return [dict(stats, variant=k, **score(v, gt)) for k, v in variants.items()]


if __name__ == "__main__":
    s = json.load(open("configs/splits.json"))
    vids = s["val"] if "--all" in sys.argv else s["val_quick"]
    with Pool(14) as pool:
        rows = [r for rs in pool.imap_unordered(run, vids) for r in rs]
    d = pd.DataFrame(rows)
    d.to_csv("outputs/val/gap_decomposition.csv", index=False)
    b = d[d.variant == "baseline"]
    print("voxel composition of pred∪GT (mean over volumes):")
    print(b[[c for c in d.columns if c.startswith("frac_")]].mean().round(3).to_string())
    print()
    print(d.groupby("variant", sort=False)[["score", "topo", "sdice", "voi", "voi_split", "voi_merge",
                                            "pieces_pred", "pieces_gt"]].mean().round(4).to_string())
