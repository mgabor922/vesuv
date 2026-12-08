"""What are the GT holes the Topo score counts? Count dim-1 features of GT (as the scorer sees it) after
(a) nothing, (b) watertight plug of diagonal contacts, (c) closing r=1, (d) closing r=2. If tiny repairs
remove them, they are rasterisation pinholes, not real tears. Also renders a few GT hole locations."""
import json, os, sys
from multiprocessing import Pool
import numpy as np, tifffile, pandas as pd
from scipy import ndimage as ndi
from vesuv.postprocess import make_watertight
from topometrics.leaderboard import _octant_slices
from topometrics.toposcore import bm

def holes(m):
    t = (~m).astype(np.uint8); n = 0; coords = []
    for sl in _octant_slices(m.shape, (2, 2, 2)):
        r = bm.compute_matching(t[sl], t[sl])
        a = r.input1_matched_birth_coordinates
        if len(a) > 1 and len(a[1]):
            n += len(a[1]); coords += (np.asarray(a[1]) + [s.start for s in sl]).tolist()
    return n, coords

def ball(r):
    g = np.mgrid[-r:r+1, -r:r+1, -r:r+1]; return (g**2).sum(0) <= r*r

def run(vid):
    gt = tifffile.imread(f"data/raw/train_labels/{vid}.tif"); roi = gt != 2; g = gt == 1
    n0, c0 = holes(g)
    plug = make_watertight(g, g.astype(np.float32)) & roi
    c1 = ndi.binary_closing(g, ball(1)) & roi
    c2 = ndi.binary_closing(g, ball(2)) & roi
    return dict(id=vid, gt=n0, plug=holes(plug)[0], close1=holes(c1)[0], close2=holes(c2)[0]), c0[:3]

if __name__ == "__main__":
    vids = json.load(open("configs/splits.json"))["val_quick"]
    with Pool(14) as p: res = p.map(run, vids)
    d = pd.DataFrame([r for r, _ in res]); print(d.to_string(index=False)); print(d.drop(columns="id").mean().round(1).to_string())
    json.dump({str(r["id"]): c for r, c in res}, open("outputs/val/gt_hole_coords.json", "w"))
