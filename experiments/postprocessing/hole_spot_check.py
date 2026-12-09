"""Official-scorer spot check of topological hole closing (topo_close) on a few volumes, with all parts.

    .venv-metric/bin/python -m experiments.postprocessing.hole_spot_check --ids ... --radius 5
"""
import argparse
from multiprocessing import Pool

import pandas as pd

from experiments.postprocessing.hole_eval import PRED, score_full
from experiments.postprocessing.topo_close import topo_close
from vesuv.data import label_path, load_probability, read_volume
from vesuv.pipeline import probability_to_mask


def run(args):
    vid, radius = args
    prob = load_probability(PRED.format(vid))
    gt = read_volume(label_path(vid))
    base = probability_to_mask(prob, hole_radius=0)
    return dict(id=vid, variant=f"tc{radius}", **score_full(topo_close(base, prob, radius), gt))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", type=int, nargs="+", required=True)
    ap.add_argument("--radius", type=int, default=5)
    ap.add_argument("--out", default="outputs/val/hole_spot_check.csv")
    a = ap.parse_args()
    with Pool(min(len(a.ids), 12)) as p:
        d = pd.DataFrame(p.map(run, [(v, a.radius) for v in a.ids], chunksize=1))
    b = pd.read_csv("outputs/val/holes_baseline.csv").set_index("id").loc[d.id].reset_index()
    b["variant"] = "base"
    d = pd.concat([b[d.columns], d]).sort_values(["id", "variant"])
    d.to_csv(a.out, index=False)
    cols = ["id", "variant", "score", "topo", "sdice", "voi", "pieces_pred", "holes_pred", "cav_pred"]
    print(d[cols].round(4).to_string(index=False))
    m = d.pivot(index="id", columns="variant", values=["score", "sdice", "voi"])
    print("mean delta:", (m.xs(f"tc{a.radius}", axis=1, level=1) - m.xs("base", axis=1, level=1)).mean().round(5).to_dict())
