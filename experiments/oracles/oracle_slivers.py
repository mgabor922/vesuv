"""Ceiling for the 'ignore-boundary sliver' problem: after the scorer's ignore mask (true label 2), remove
small 6-connected pieces (whole volume) of the masked prediction. Uses only the annotated-region mask, not
GT sheet labels."""
import json, os, sys
from multiprocessing import Pool
import cc3d, numpy as np, pandas as pd, tifffile
from experiments._common import dust, score
from vesuv.postprocess import make_watertight

def run(vid):
    prob = np.load(f"outputs/val/nnref_pred/{vid}.npz")["probabilities"][1]
    gt = tifffile.imread(f"data/raw/train_labels/{vid}.tif")
    p = make_watertight(dust(prob > 0.3), prob); pm = p & (gt != 2)
    out = [dict(id=vid, variant="baseline", **score(p, gt))]
    for k in (10, 100, 1000):
        q = cc3d.dust(pm.astype(np.uint8), threshold=k + 1, connectivity=6).astype(bool)
        out.append(dict(id=vid, variant=f"mask+remove6conn<={k}", **score(q, gt)))
    return out

vids = json.load(open("configs/splits.json"))["val_quick"]
with Pool(14) as p: d = pd.DataFrame([r for rs in p.map(run, vids) for r in rs])
d.to_csv("outputs/val/oracle_slivers_quick.csv", index=False)
print(d.groupby("variant", sort=False)[["score", "topo", "sdice", "voi", "pieces_pred", "pieces_gt"]].mean().round(4).to_string())
