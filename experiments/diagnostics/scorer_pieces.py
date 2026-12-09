"""Which pieces does the Topo term count after the current pipeline, and which could a filter on our side reach?

Pieces = 6-connected components of (pipeline mask & annotated) inside each of the scorer's 8 octant tiles. Each piece
is classified by GT-free geometry (touches the ignore boundary = crumb candidate; touches an internal tile plane;
size; does its parent 26-blob extend beyond this tile) and, for evaluation, by GT overlap.

    .venv-metric/bin/python -m experiments.diagnostics.scorer_pieces [--split val_quick]
"""
import argparse
from multiprocessing import Pool

import cc3d
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from experiments.diagnostics.component_census import _octants
from vesuv.data import label_path, load_probability, load_split, read_volume
from vesuv.pipeline import probability_to_mask

PROB_DIR = "outputs/val/nnref_pred"  # fold-0 reference model only


def run(vid):
    prob = load_probability(f"{PROB_DIR}/{vid}.npz")
    gt = read_volume(label_path(vid))
    mask = probability_to_mask(prob, hole_radius=0)
    ann = gt != 2
    near_ign = ndi.binary_dilation(~ann)
    # the outer 3-voxel frame is label 2 in every volume, so it is known at test time (unlike the inner ignore region)
    frame = np.ones(gt.shape, bool)
    frame[3:-3, 3:-3, 3:-3] = False
    near_frame = ndi.binary_dilation(frame)
    inner = ~ann & ~frame
    near_inner = ndi.binary_dilation(inner) if inner.any() else np.zeros_like(frame)
    blob = cc3d.connected_components(mask.astype(np.uint8), connectivity=26)
    rows = []
    for who, m in (("pred", mask & ann), ("gt", gt == 1)):
        for sl in _octants(m.shape):
            lab, k = cc3d.connected_components(m[sl].astype(np.uint8), connectivity=6, return_N=True)
            if not k:
                continue
            size = np.bincount(lab.ravel(), minlength=k + 1)[1:]
            ign = np.bincount(lab[near_ign[sl]], minlength=k + 1)[1:] > 0
            fr = np.bincount(lab[near_frame[sl]], minlength=k + 1)[1:] > 0
            inn = np.bincount(lab[near_inner[sl]], minlength=k + 1)[1:] > 0
            on_gt = np.bincount(lab[gt[sl] == 1], minlength=k + 1)[1:] > 0
            # internal tile planes: the faces of this tile that are not the volume's outer faces
            plane = np.zeros(lab.shape, bool)
            for ax, s in enumerate(sl):
                idx = [slice(None)] * 3
                if s.start > 0:
                    idx[ax] = 0
                    plane[tuple(idx)] = True
                if s.stop < m.shape[ax]:
                    idx[ax] = -1
                    plane[tuple(idx)] = True
            tile_edge = np.bincount(lab[plane], minlength=k + 1)[1:] > 0
            parent_size = np.zeros(k, int)
            if who == "pred":
                bsz = np.bincount(blob.ravel())
                first = ndi.minimum(np.arange(lab.size).reshape(lab.shape), lab, np.arange(1, k + 1)).astype(int)
                parent_size = bsz[blob[sl].ravel()[first]]
            for i in range(k):
                rows.append(dict(id=vid, who=who, size=size[i], touches_ignore=ign[i], touches_frame=fr[i],
                                 touches_inner=inn[i], on_gt=on_gt[i],
                                 tile_edge=tile_edge[i], parent_size=parent_size[i]))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val_quick")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    with Pool(a.workers) as p:
        d = pd.DataFrame([r for rs in p.map(run, load_split(a.split)) for r in rs])
    d.to_csv(f"outputs/val/scorer_pieces_{a.split}.csv", index=False)
    n = d.id.nunique()
    pr = d[d.who == "pred"].copy()
    pr["band"] = pd.cut(pr["size"], [0, 10, 100, 1000, 1e9], labels=["<=10", "11-100", "101-1k", ">1k"])
    print(f"GT pieces/vol {len(d[d.who == 'gt']) / n:.1f}, pred pieces/vol {len(pr) / n:.1f}")
    print("pred pieces per volume by what they touch (outer frame = known; inner ignore = hidden), GT overlap, size")
    print(pd.crosstab([pr.touches_frame, pr.touches_inner, pr.on_gt], pr.band).div(n).round(2).to_string())
    print("\nsame, split by internal tile plane")
    print(pd.crosstab([pr.touches_frame, pr.touches_inner, pr.tile_edge], pr.band).div(n).round(2).to_string())
