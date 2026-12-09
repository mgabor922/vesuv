"""Exact ceiling of the holes lever, computed analytically from the scorer's own counts (no voxel editing,
so no side effects): rescore Topo with the predicted hole / cavity counts set to 0 (or to a target).

Step 1 (slow, cached): official score of the current pipeline on all 79 val volumes with all Betti counts
  -> outputs/val/holes_baseline.csv  (also fast label-free hole counts before the ignore cut)
Step 2 (instant): ceilings -> printed, outputs/val/holes_ceiling.csv

    .venv-metric/bin/python -m experiments.oracles.oracle_holes [--workers 16]
"""
import argparse
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

from experiments.postprocessing.hole_eval import PRED, combine, hole_stats, score_full, topo_from_counts
from vesuv.data import label_path, load_probability, load_split, read_volume
from vesuv.pipeline import probability_to_mask

BASE_CSV = "outputs/val/holes_baseline.csv"


def _base(vid):
    gt = read_volume(label_path(vid))
    m = probability_to_mask(load_probability(PRED.format(vid)), hole_radius=0)
    return dict(id=vid, **score_full(m, gt), **hole_stats(m, gt))


def ceilings(b: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def variant(name, edit):
        d = b.copy()
        edit(d)
        d["topo"] = d.apply(topo_from_counts, axis=1)
        d["score"] = [combine(t, s, v) for t, s, v in zip(d.topo, d.sdice, d.voi)]
        d["variant"] = name
        rows.append(d)

    variant("baseline", lambda d: None)
    gt0 = lambda d: d.holes_gt == 0  # noqa: E731
    # (a) holes to 0 where GT has none
    variant("holes0_gt0", lambda d: d.__setitem__("holes_pred", np.where(gt0(d), 0, d.holes_pred)))
    # (b) holes and cavities to 0 where GT has none of them
    def both(d):
        d["holes_pred"] = np.where(gt0(d), 0, d.holes_pred)
        d["cav_pred"] = np.where(d.cav_gt == 0, 0, d.cav_pred)
    variant("holes0_cav0_gt0", both)
    # (c) holes to 1 (not 0) where GT has none: F1 = 0.5/1.5 instead of the dropped dimension
    variant("holes1_gt0", lambda d: d.__setitem__("holes_pred", np.where(gt0(d), np.minimum(d.holes_pred, 1), d.holes_pred)))
    # (d) all predicted holes removed everywhere (GT>0 volumes: F1 2m/(p+g) -> 0, m is ~0 anyway)
    def all0(d):
        d["holes_pred"] = 0
        d["holes_matched"] = 0
        d["cav_pred"] = 0
        d["cav_matched"] = 0
    variant("holes0_cav0_all", all0)
    return pd.concat(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    if not os.path.exists(BASE_CSV):
        with Pool(a.workers) as p:
            b = pd.DataFrame(p.map(_base, load_split("val"), chunksize=1))
        b.to_csv(BASE_CSV, index=False)
    b = pd.read_csv(BASE_CSV)
    c = ceilings(b)
    c.to_csv("outputs/val/holes_ceiling.csv", index=False)
    cols = ["score", "topo", "sdice", "voi", "pieces_pred", "holes_pred", "cav_pred"]
    print(c.groupby("variant", sort=False)[cols].mean().round(4).to_string())
    base = c[c.variant == "baseline"].set_index("id")
    best = c[c.variant == "holes0_cav0_gt0"].set_index("id")
    d = pd.DataFrame(dict(holes=base.holes_pred, cav=base.cav_pred, holes_gt=base.holes_gt, cav_gt=base.cav_gt,
                          topo=base.topo, topo_ceil=best.topo, gain=best.score - base.score))
    print(d[d.gain > 0].sort_values("gain", ascending=False).round(4).to_string())
