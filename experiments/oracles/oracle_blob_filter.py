"""Ceiling decomposition for the blob filter (remove_small_components), quick set.

All variants start from the pipeline's pre-filter mask (fold-0 reference model, thr 0.3 + watertight) and only
delete whole 26-connected blobs, so they cannot create new pieces (the failure mode of voxel-editing oracles).
GT is used only by the oracle variants, to bound what a perfect keep/delete decision could gain.

    .venv-metric/bin/python -m experiments.oracles.oracle_blob_filter [--split val_quick]

Variants:
    none                no filter
    size_<k>            delete blobs < k voxels (label-free; k = 20000 is the current pipeline)
    oracle_gt           keep a blob iff its annotated part touches a GT sheet voxel (any size)
    size20k_rescue      20k, but keep the small blobs that touch GT (cost of deleting good small fragments)
    size20k_dropfalse   20k, plus delete the big blobs that touch no GT (gain from deleting big false blobs)
    oracle_unique       20k, but keep a small blob if it touches a GT sheet that no big blob touches
    oracle_best         oracle_unique, plus delete big blobs that touch no GT (best whole-blob decision we can state)
"""
import argparse
from multiprocessing import Pool

import cc3d
import numpy as np
import pandas as pd

from vesuv.data import label_path, load_probability, load_split, read_volume
from vesuv.metric import score_volume
from vesuv.postprocess import make_watertight

PROB_DIR = "outputs/val/nnref_pred"  # fold-0 reference model only (never the fold-all model)
SIZES = (0, 1_000, 5_000, 20_000, 50_000, 100_000)


def run(vid, variants=None):
    prob = load_probability(f"{PROB_DIR}/{vid}.npz")
    gt = read_volume(label_path(vid))
    mask = make_watertight(prob > 0.3, prob)
    lab, n = cc3d.connected_components(mask.astype(np.uint8), connectivity=26, return_N=True)
    size = np.bincount(lab.ravel(), minlength=n + 1)
    on_gt = np.bincount(lab[(gt == 1) & mask], minlength=n + 1) > 0
    big = size >= 20_000
    # GT sheets (26-components) already touched by a big blob; a small blob is only useful if it covers another one
    gl = cc3d.connected_components((gt == 1).astype(np.uint8), connectivity=26)
    hit = (gt == 1) & mask
    covered = np.zeros(gl.max() + 1, bool)
    covered[np.unique(gl[hit & big[lab]])] = True
    unique_gt = np.zeros(n + 1, bool)
    sel = hit & ~covered[gl]
    unique_gt[np.unique(lab[sel])] = True
    keep = {f"size_{k}": size >= k for k in SIZES}
    keep["oracle_gt"] = on_gt
    keep["size20k_rescue"] = big | on_gt
    keep["size20k_dropfalse"] = big & on_gt
    keep["oracle_unique"] = big | unique_gt
    keep["oracle_best"] = (big & on_gt) | unique_gt
    if variants:
        keep = {k: v for k, v in keep.items() if k in variants}
    rows = []
    for name, k in keep.items():
        k = k.copy()
        k[0] = False
        rows.append(dict(id=vid, variant=name, **score_volume(k[lab], gt)))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val_quick")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--variants", nargs="*", help="subset of variant names (default: all)")
    a = ap.parse_args()
    with Pool(a.workers) as p:
        df = pd.DataFrame([r for rs in p.starmap(run, [(v, a.variants) for v in load_split(a.split)]) for r in rs])
    df.to_csv(f"outputs/val/oracle_blob_filter_{a.split}.csv", index=False)
    cols = ["score", "topo", "sdice", "voi", "pieces_pred", "pieces_gt", "holes_pred", "holes_gt"]
    print(df.groupby("variant")[cols].mean().sort_values("score").round(4).to_string())
