"""Quick label-free probes of hole-closing directions, scored with the fast Betti counter (no official scorer).

For the 30 volumes whose GT has 0 holes plus 10 with GT holes (cost side), per variant: holes / cavities / pieces as the
scorer will count them (after the ignore cut), holes in our full mask (before the cut), voxels added.
GT is used only for the ignore cut (as the scorer does) and to pick the volume set.

    .venv-metric/bin/python -m experiments.postprocessing.hole_probe [--variants a b ...]
"""
import argparse
from multiprocessing import Pool

import cc3d
import cripser
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from experiments.diagnostics.fast_betti import betti_tiles, octant_slices
from experiments.postprocessing.hole_eval import PRED, hole_stats
from vesuv.data import label_path, load_probability, read_volume
from vesuv.pipeline import probability_to_mask
from vesuv.postprocess import make_watertight, remove_small_components

BALL6 = ndi.generate_binary_structure(3, 1)


def dilate6(m, gate=None):
    d = ndi.binary_dilation(m, BALL6)
    return d if gate is None else m | (d & gate)


def pinhole_fill(mask, prob, delta=0.1, max_patch=50, rounds=3, tiles=True):
    """Persistence-guided pinhole fill (ours, a tighter version of ideas.persistence_fill).

    Per scorer tile (the tiling is public), every hole of the mask that would close if the threshold dropped to
    p_close >= 0.3 - delta is filled with the voxels of {p >= p_close, not in mask} that are 26-connected to its
    closing voxel, if there are at most max_patch of them. Repeated `rounds` times (fills can expose new loops).
    """
    m = mask.copy()
    for _ in range(rounds):
        add = np.zeros_like(m)
        n = 0
        for sl in (octant_slices(m.shape) if tiles else [(slice(None),) * 3]):
            off = np.array([s.start or 0 for s in sl])
            g = np.where(m[sl], 0.0, 1.0 - prob[sl]).astype(np.float64)
            ph = cripser.computePH(g, maxdim=1)
            ph = ph[(ph[:, 0] == 1) & (ph[:, 1] == 0) & (1.0 - ph[:, 2] >= 0.3 - delta)]
            for row in ph:
                d = row[6:9].astype(int) + off
                p_close = 1.0 - row[2]
                r = 6
                cs = tuple(slice(max(c - r, 0), c + r + 1) for c in d)
                band = ~m[cs] & (prob[cs] >= p_close - 1e-6)
                lab = cc3d.connected_components(band.astype(np.uint8), connectivity=26)
                loc = tuple(int(c - s.start) for c, s in zip(d, cs))
                if lab[loc] and (lab == lab[loc]).sum() <= max_patch:
                    add[cs] |= lab == lab[loc]
                    n += 1
        if not n:
            break
        m = make_watertight(m | add, prob)
    return m


def variant(name, prob, base):
    if name == "base":
        return base
    if name == "dil6":
        return dilate6(base)
    if name.startswith("dil6_p"):  # dilate by 1 only into voxels the model rates >= t
        return dilate6(base, prob >= float(name[6:]))
    if name.startswith("thr"):
        return probability_to_mask(prob, threshold=float(name[3:]), hole_radius=0)
    if name.startswith("gauss"):
        return probability_to_mask(ndi.gaussian_filter(prob, float(name[5:])), hole_radius=0)
    if name.startswith("pin"):  # pin{delta}_{max_patch}
        dl, mp = name[3:].split("_")
        return pinhole_fill(base, prob, float(dl), int(mp))
    if name.startswith("tc"):  # topological hole closing, tc{radius}[n][_p{p_low}]; n = keep cavities
        from experiments.postprocessing.topo_close import topo_close
        r, _, pl = name[2:].partition("_p")
        keep = r.endswith("n")
        return topo_close(base, prob, int(r.rstrip("n")), float(pl or 0.0), fill_cavities=not keep)
    if name.startswith("hull"):  # Aktouf-style hull then peel, hull{radius}[_p{p_low}]
        from experiments.postprocessing.topo_close import hull_close
        r, _, pl = name[4:].partition("_p")
        return hull_close(base, prob, int(r), float(pl or 0.0))
    if name == "fill_cav":
        return ndi.binary_fill_holes(base)
    raise ValueError(name)


def run(args):
    vid, names = args
    prob = load_probability(PRED.format(vid))
    gt = read_volume(label_path(vid))
    base = probability_to_mask(prob, hole_radius=0)
    rows = []
    for n in names:
        m = variant(n, prob, base)
        rows.append(dict(id=vid, variant=n, **hole_stats(m, gt, base)))
    return rows


def volume_set():
    b = pd.read_csv("outputs/val/holes_baseline.csv")
    gt0 = b[b.holes_gt == 0].id.tolist()
    others = b[b.holes_gt > 0].sort_values("id").id.tolist()[::4][:10]
    return gt0, others


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["base", "dil6", "dil6_p0.1", "dil6_p0.2", "thr0.2", "gauss0.7",
                                                       "gauss1.0", "pin0.05_20", "pin0.15_50", "fill_cav"])
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default="outputs/val/hole_probe.csv")
    ap.add_argument("--all", action="store_true", help="all 79 val volumes")
    a = ap.parse_args()
    gt0, others = volume_set()
    if a.all:
        others = [v for v in pd.read_csv("outputs/val/holes_baseline.csv").id if v not in gt0]
    with Pool(a.workers) as p:
        res = [r for rr in p.map(run, [(v, a.variants) for v in gt0 + others], chunksize=1) for r in rr]
    d = pd.DataFrame(res)
    d["gt0"] = d.id.isin(gt0)
    d.to_csv(a.out, index=False)
    g = d[d.gt0].groupby("variant", sort=False)
    s = pd.DataFrame(dict(holes_cut=g.holes_cut.mean(), holes_med=g.holes_cut.median(),
                          vols_0holes=g.holes_cut.apply(lambda x: int((x == 0).sum())),
                          vols_0both=g.apply(lambda x: int(((x.holes_cut == 0) & (x.cav_cut == 0)).sum())),
                          cav=g.cav_cut.mean(), pieces=g.pieces_cut.mean(), holes_full=g.holes_full.mean(),
                          added_pct=g.added_pct.mean(), removed_pct=g.removed_pct.mean()))
    print("30 GT-0 volumes:")
    print(s.round(2).to_string())
