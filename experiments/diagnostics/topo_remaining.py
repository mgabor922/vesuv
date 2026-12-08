"""What is left of Topo after removing the ignore-mask crumbs? Per-dimension breakdown (quick set).

Topo = weighted F1 over active dims k (pieces k=0 w=.34, holes k=1 w=.33, cavities k=2 w=.33), weights
renormalised over dims that have any feature in pred or GT. F1_k = 2*matched / (pred + gt), summed over
the 8 octant tiles. We report the counts and two "what if" values: Topo if pieces were perfect, Topo if
holes were perfect. Also: where are the GT holes, and what do the remaining extra pieces look like.

Usage: .venv-metric/bin/python -m experiments.diagnostics.topo_remaining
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

from experiments.diagnostics.prove_crumbs import CRUMB  # noqa: E402
from experiments._common import dust  # noqa: E402
from vesuv.postprocess import make_watertight  # noqa: E402
import topometrics.leaderboard as L  # noqa: E402
from topometrics.leaderboard import _octant_slices  # noqa: E402
from topometrics.toposcore import TopoScore, bm  # noqa: E402

W = {0: 0.34, 1: 0.33, 2: 0.33}


def topo_from(c):
    act = [k for k in (0, 1, 2) if c[k][1] + c[k][2] > 0]
    if not act:
        return 1.0
    f = {k: (2 * c[k][0] / (c[k][1] + c[k][2]) if c[k][2] else 0.5 / (c[k][1] + c[k][2] + 0.5)) for k in act}
    return sum(W[k] * f[k] for k in act) / sum(W[k] for k in act)


def remove_crumbs(p, g, roi):
    pm = p & roi
    out = p.copy()
    for sl in _octant_slices(p.shape, (2, 2, 2)):
        lab, n = cc3d.connected_components(pm[sl].astype(np.uint8), connectivity=6, return_N=True)
        if not n:
            continue
        sz = np.bincount(lab.ravel(), minlength=n + 1)
        has_gt = np.bincount(lab[g[sl]], minlength=n + 1) > 0
        bad = (sz <= CRUMB) & ~has_gt
        bad[0] = False
        out[sl] &= ~bad[lab]
    return out


def hole_locations(pr, gt_bin, roi):
    """Birth coordinates of GT holes (matched or not) and whether they lie next to the ignore boundary."""
    tp, tg = (~pr).astype(np.uint8), (~gt_bin).astype(np.uint8)
    near_ign = ndi.distance_transform_edt(roi) <= 2
    rows = []
    for sl in _octant_slices(tp.shape, (2, 2, 2)):
        off = np.array([s.start for s in sl])
        r = bm.compute_matching(tp[sl], tg[sl])
        for kind, arr in (("gt_matched", r.input2_matched_birth_coordinates),
                          ("gt_unmatched", r.input2_unmatched_birth_coordinates),
                          ("pred_unmatched", r.input1_unmatched_birth_coordinates)):
            if len(arr) > 1 and len(arr[1]):
                for c in np.asarray(arr[1]) + off:
                    c = tuple(int(x) for x in c)
                    rows.append(dict(kind=kind, near_ignore=bool(near_ign[c]),
                                     near_tile_edge=bool(min(min(abs(c[i] - s.start), abs(c[i] - s.stop + 1))
                                                             for i, s in enumerate(sl)) <= 2)))
    return rows


def run(vid):
    prob = np.load(f"outputs/val/nnref_pred/{vid}.npz")["probabilities"][1]
    gt = tifffile.imread(f"data/raw/train_labels/{vid}.tif")
    roi = gt != 2
    g = gt == 1
    p = remove_crumbs(make_watertight(dust(prob > 0.3), prob), g, roi)
    out = []
    for name, m in (("pred_no_crumbs", p), ("GT_shift1", np.roll(g, 1, axis=2))):
        r = L.compute_leaderboard_score(predictions=m.astype(np.uint8), labels=gt, dims=(0, 1, 2), spacing=(1, 1, 1),
                                        surface_tolerance=2.0, voi_connectivity=26, voi_transform="one_over_one_plus",
                                        voi_alpha=0.3, combine_weights=(0.3, 0.35, 0.35), fg_threshold=None,
                                        ignore_label=2, ignore_mask=None)
        c = {k: tuple(r.topo.counts_by_dim[k]) for k in (0, 1, 2)}
        perfect0 = {**c, 0: (c[0][2], c[0][2], c[0][2])}
        perfect1 = {**c, 1: (c[1][2], c[1][2], c[1][2])}
        out.append(dict(id=vid, variant=name, topo=r.topo.toposcore, topo_check=topo_from(c),
                        m0=c[0][0], p0=c[0][1], g0=c[0][2], m1=c[1][0], p1=c[1][1], g1=c[1][2], p2=c[2][1], g2=c[2][2],
                        topo_if_pieces_perfect=topo_from(perfect0), topo_if_holes_perfect=topo_from(perfect1)))
    pm = p & roi
    holes = hole_locations(pm, g, roi)
    for h in holes:
        h["id"] = vid
    return out, holes


if __name__ == "__main__":
    vids = json.load(open("configs/splits.json"))["val_quick"]
    with Pool(14) as pool:
        res = pool.map(run, vids)
    d = pd.DataFrame([r for o, _ in res for r in o])
    h = pd.DataFrame([r for _, hs in res for r in hs])
    d.to_csv("outputs/val/topo_remaining_quick.csv", index=False)
    pd.set_option("display.width", 200)
    print(d.groupby("variant")[["topo", "topo_check", "m0", "p0", "g0", "m1", "p1", "g1", "p2", "g2",
                                "topo_if_pieces_perfect", "topo_if_holes_perfect"]].mean().round(3).to_string())
    print("\nvolumes with GT holes > 0:", (d[d.variant == "pred_no_crumbs"].g1 > 0).sum(), "of", len(vids))
    print("\nhole features (per volume), by kind and location:")
    print((h.groupby(["kind", "near_ignore"]).size() / len(vids)).round(1).to_string())
    print((h.groupby(["kind", "near_tile_edge"]).size() / len(vids)).round(1).to_string())
