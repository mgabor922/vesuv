"""Ceilings (GT-based, best case) for two untested ideas, on the quick set:

  merge_oracle: predicted pieces covering >= 2 GT sheets are split perfectly. Each voxel is assigned to
                its nearest GT sheet, and voxels bordering a different assignment are removed. This is
                the upper bound for idea C (affinity head) / E (hard-example sampling).
  ignore_oracle: predictions are cut with the TRUE annotated region (label != 2) before removing small
                pieces, so slivers created by the cut are cleaned. This is the upper bound for idea #3
                (predicting the annotated region).

Usage: .venv-metric/bin/python -m experiments.oracles.oracle_merge_ignore
"""
import json
import os
import sys
from multiprocessing import Pool

import cc3d
import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ndi

from experiments._common import dust, score  # noqa: E402
from vesuv.postprocess import make_watertight  # noqa: E402


def merge_oracle(m, gt):
    g = gt == 1
    gl = cc3d.connected_components(g.astype(np.uint8), connectivity=26)
    pl = cc3d.connected_components(m.astype(np.uint8), connectivity=26)
    both = (pl > 0) & (gl > 0)
    pairs = np.unique(np.stack([pl[both], gl[both]]), axis=1)
    merged = [p for p in np.unique(pairs[0]) if (pairs[0] == p).sum() >= 2]
    if not merged:
        return m, 0
    idx = ndi.distance_transform_edt(gl == 0, return_distances=False, return_indices=True)
    near = gl[tuple(idx)]
    region = np.isin(pl, merged)
    # 1) remove bridge material: voxels of merged pieces farther than 2 voxels from every GT sheet
    dist = ndi.distance_transform_edt(gl == 0)
    m = m & ~(region & (dist > 2))
    region &= m
    lab = np.where(region, near, 0).astype(np.int64)
    big = int(lab.max()) + 1
    # 2) cut remaining direct contacts: voxels with a 26-neighbour INSIDE the merged region assigned to a
    # different GT sheet (outside voxels are 0 for the max filter and `big` for the min filter)
    mx = ndi.maximum_filter(lab, 3)
    mn = ndi.minimum_filter(np.where(region, lab, big), 3)
    border = region & ((mx != lab) | (mn != lab))
    return m & ~border, len(merged)


def run(vid):
    prob = np.load(f"outputs/val/nnref_pred/{vid}.npz")["probabilities"][1]
    gt = tifffile.imread(f"data/raw/train_labels/{vid}.tif")
    base = make_watertight(dust(prob > 0.3), prob)
    mo, n_merged = merge_oracle(base, gt)
    mo = dust(mo)  # remove stub fragments left by the cut, as the pipeline would
    io = make_watertight(dust((prob > 0.3) & (gt != 2)), prob)
    return [dict(id=vid, variant=n, n_merged=n_merged, **score(x, gt))
            for n, x in (("baseline", base), ("merge_oracle", mo), ("ignore_oracle", io))]


if __name__ == "__main__":
    vids = json.load(open("configs/splits.json"))["val_quick"]
    with Pool(14) as p:
        rows = [r for rs in p.imap_unordered(run, vids) for r in rs]
    d = pd.DataFrame(rows)
    d.to_csv("outputs/val/oracle_merge_ignore_quick.csv", index=False)
    print(d.groupby("variant")[["score", "topo", "sdice", "voi", "voi_split", "voi_merge", "pieces_pred"]]
          .mean().round(4).to_string())
    print("merged pieces per volume:", d[d.variant == "baseline"].n_merged.mean())
