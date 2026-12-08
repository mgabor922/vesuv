"""What are the pieces the Topo score counts? 6-connected components of (pred & annotated) per octant tile,
classified by size and by whether they touch the ignore (label 2) boundary / overlap GT."""
import json, os, sys
from multiprocessing import Pool
import cc3d, numpy as np, pandas as pd, tifffile
from scipy import ndimage as ndi
from experiments._common import dust
from vesuv.postprocess import make_watertight
from topometrics.leaderboard import _octant_slices

def run(vid):
    prob = np.load(f"outputs/val/nnref_pred/{vid}.npz")["probabilities"][1]
    gt = tifffile.imread(f"data/raw/train_labels/{vid}.tif")
    roi = gt != 2
    p = make_watertight(dust(prob > 0.3), prob) & roi
    near_ign = ndi.binary_dilation(~roi, iterations=1)
    rows = []
    for name, m in (("pred", p), ("gt", gt == 1)):
        for sl in _octant_slices(m.shape, (2, 2, 2)):
            lab, n = cc3d.connected_components(m[sl].astype(np.uint8), connectivity=6, return_N=True)
            if not n: continue
            sz = np.bincount(lab.ravel())[1:]
            ign = np.bincount(lab[near_ign[sl]], minlength=n + 1)[1:] > 0
            ovl = np.bincount(lab[(gt[sl] == 1)], minlength=n + 1)[1:] > 0
            for s, i, o in zip(sz, ign, ovl):
                rows.append(dict(id=vid, who=name, size=s, touches_ignore=i, overlaps_gt=o))
    return rows

vids = json.load(open("configs/splits.json"))["val_quick"]
with Pool(14) as p: d = pd.DataFrame([r for rs in p.map(run, vids) for r in rs])
n = len(vids)
for who in ("gt", "pred"):
    x = d[d.who == who]
    print(f"{who}: pieces per volume (octant-tiled, 6-conn) = {len(x)/n:.1f}")
    bins = pd.cut(x["size"], [0, 10, 100, 1000, 10000, 1e9], labels=["<=10", "11-100", "101-1k", "1k-10k", ">10k"])
    print(pd.crosstab(bins, [x.touches_ignore, x.overlaps_gt]).div(n).round(1).to_string())
    print()
