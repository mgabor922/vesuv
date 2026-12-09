"""Hole census: one row per hole the scorer counts in our current prediction (fold-0 model, 79 val volumes).

How a hole is found and measured (label-free part): per scorer tile, persistent homology (cripser, V-construction =
the scorer's face connectivity) of the filtration
        f = 0 on our mask (after the scorer's ignore cut),   f = 1 - p elsewhere.
Every hole of the mask is born at 0 and dies when lowering the threshold first closes it, at p_close = 1 - death.
  p_close ~ 0.29: the model almost filled it (a shallow probability dip)
  p_close ~ 0.0:  a real gap the model is sure is empty
The death voxel locates the hole (the voxel whose addition closes it). A second filtration, f = distance to the
mask, gives r_close: the dilation radius that closes each hole (1 = pinhole, 3+ = a big gap); these two runs are not
linked per hole, so r_close is reported per volume only.

GT is used only to describe holes (never in a method): cut_made (the death voxel is one of our voxels that the
ignore cut removed, i.e. the hole was created by the scorer's cut), n_gt_sheets (distinct GT sheets within 3 voxels:
>= 2 means the loop runs between two sheets, a bridge loop), distances to GT, the ignore region, tile planes and the border.

    .venv-metric/bin/python -m experiments.diagnostics.hole_census [--split val] [--workers 16]
-> outputs/val/hole_census.csv (holes), outputs/val/hole_census_vol.csv (volumes)
"""
import argparse
from multiprocessing import Pool

import cc3d
import cripser
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from experiments.diagnostics.fast_betti import octant_slices
from experiments.postprocessing.hole_eval import PRED
from vesuv.data import label_path, load_probability, load_split, read_volume
from vesuv.pipeline import probability_to_mask


def tile_ph(m, f_out, maxdim=2):
    """Persistence pairs of the filtration (0 on m, f_out elsewhere) for features born at 0, dim >= 1."""
    g = np.where(m, 0.0, f_out).astype(np.float64)
    ph = cripser.computePH(g, maxdim=maxdim)
    return ph[(ph[:, 0] >= 1) & (ph[:, 1] == 0)]


def patch_size(prob, m_cut, d, p_close, r=16):
    """Voxels the local threshold drop to p_close adds around the death voxel d (26-connected, within a 33^3 crop)."""
    sl = tuple(slice(max(c - r, 0), c + r + 1) for c in d)
    band = (~m_cut[sl]) & (prob[sl] >= p_close - 1e-6)
    lab = cc3d.connected_components(band.astype(np.uint8), connectivity=26)
    loc = tuple(int(c - s.start) for c, s in zip(d, sl))
    return int((lab == lab[loc]).sum()) if lab[loc] else 0


def run(vid):
    prob = load_probability(PRED.format(vid))
    gt = read_volume(label_path(vid))
    roi = gt != 2
    mask = probability_to_mask(prob, hole_radius=0)
    m_cut = mask & roi
    gap = ndi.distance_transform_edt(~mask)
    d_ign = ndi.distance_transform_edt(roi)
    d_gt = ndi.distance_transform_edt(gt != 1)
    gl = cc3d.connected_components((gt == 1).astype(np.uint8), connectivity=26)
    shape = np.array(mask.shape)
    planes = np.array([s // 2 for s in mask.shape])  # tile cut planes (first index of the second half)
    holes, vol = [], dict(id=vid)
    r_close, full_pclose, n_cav, n_full = [], [], 0, 0
    for t, sl in enumerate(octant_slices(mask.shape)):
        off = np.array([s.start for s in sl])
        ph = tile_ph(m_cut[sl], 1.0 - prob[sl])
        n_cav += int((ph[:, 0] == 2).sum())
        for row in ph[ph[:, 0] == 1]:
            d = tuple(int(c) for c in row[6:9] + off)
            b = tuple(int(c) for c in row[3:6] + off)
            p_close = float(1.0 - row[2])
            dd = np.array(d)
            near = gl[tuple(slice(max(c - 3, 0), c + 4) for c in d)]
            holes.append(dict(
                id=vid, tile=t, z=d[0], y=d[1], x=d[2], bz=b[0], by=b[1], bx=b[2], p_close=p_close,
                p_death=float(prob[d]), cut_made=bool(mask[d] and not roi[d]), gap=float(gap[d]),
                patch=patch_size(prob, m_cut, d, p_close),
                d_ignore=float(d_ign[d]), d_tile=int(np.abs(dd - planes).min()),
                d_border=int(min(dd.min(), (shape - 1 - dd).min())),
                d_gt=float(d_gt[d]), n_gt_sheets=int(len(np.unique(near[near > 0])))))
        # our own quality: the same without the ignore cut
        phf = tile_ph(mask[sl], 1.0 - prob[sl], maxdim=1)
        n_full += int((phf[:, 0] == 1).sum())
        full_pclose += (1.0 - phf[phf[:, 0] == 1, 2]).tolist()
        # geometric size: dilation radius that closes each hole (cut mask, as scored)
        phr = tile_ph(m_cut[sl], ndi.distance_transform_edt(~m_cut[sl]), maxdim=1)
        r_close += phr[phr[:, 0] == 1, 2].tolist()
    h = pd.DataFrame(holes)
    r_close, full_pclose = np.array(r_close), np.array(full_pclose)
    vol.update(holes_cut=len(h), cav_cut=n_cav, holes_full=n_full,
               cut_made=int(h.cut_made.sum()) if len(h) else 0,
               r_close_med=float(np.median(r_close)) if len(r_close) else np.nan,
               r_le1=int((r_close <= 1.0).sum()), r_le2=int((r_close <= 2.0).sum()), r_le3=int((r_close <= 3.0).sum()),
               full_p_med=float(np.median(full_pclose)) if len(full_pclose) else np.nan,
               full_p_gt02=int((full_pclose > 0.2).sum()), full_p_gt01=int((full_pclose > 0.1).sum()))
    return h, vol


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--ids", type=int, nargs="*")
    a = ap.parse_args()
    vids = a.ids or load_split(a.split)
    with Pool(a.workers) as p:
        res = p.map(run, vids, chunksize=1)
    h = pd.concat([r[0] for r in res if len(r[0])], ignore_index=True)
    v = pd.DataFrame([r[1] for r in res])
    suffix = "" if not a.ids else "_ids"
    h.to_csv(f"outputs/val/hole_census{suffix}.csv", index=False)
    v.to_csv(f"outputs/val/hole_census_vol{suffix}.csv", index=False)
    print(v.describe().round(2).to_string())
    print(h.describe().round(3).to_string())
