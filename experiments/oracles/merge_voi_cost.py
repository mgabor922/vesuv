"""How much VOI do real merges cost? Relabel-only ceiling (no voxel changes).

Scorer's VOI: 26-connected components of pred and GT, on the union of both foregrounds (after ignore mask).
Here we recompute it twice with skimage's variation_of_information exactly as topometrics.voi does:
(a) as scored; (b) with every predicted piece that overlaps >= 2 GT sheets relabelled voxel-by-voxel to
its nearest GT sheet (a perfect split with zero voxel changes). Delta = VOI cost of merges.
"""
import json, os, sys
from multiprocessing import Pool
import cc3d, numpy as np, pandas as pd, tifffile
from scipy import ndimage as ndi
from skimage.metrics import variation_of_information
from experiments._common import dust
from vesuv.postprocess import make_watertight

def voi_score(a, b):
    s, m = variation_of_information(a, b)
    return 1 / (1 + 0.3 * (s + m)), s, m

def run(vid):
    prob = np.load(f"outputs/val/nnref_pred/{vid}.npz")["probabilities"][1]
    gt = tifffile.imread(f"data/raw/train_labels/{vid}.tif")
    pr = make_watertight(dust(prob > 0.3), prob); pr[gt == 2] = False
    g = gt == 1
    gl = cc3d.connected_components(g.astype(np.uint8), connectivity=26)
    pl = cc3d.connected_components(pr.astype(np.uint8), connectivity=26)
    u = g | pr
    base = voi_score(gl[u], pl[u])
    both = pr & g
    pairs = np.unique(np.stack([pl[both], gl[both]]), axis=1)
    merged = [p for p in np.unique(pairs[0]) if (pairs[0] == p).sum() >= 2]
    pl2 = pl.astype(np.int64).copy()
    if merged:
        idx = ndi.distance_transform_edt(gl == 0, return_distances=False, return_indices=True)
        near = gl[tuple(idx)].astype(np.int64)
        reg = np.isin(pl, merged)
        pl2[reg] = 1_000_000 + near[reg]
    fix = voi_score(gl[u], pl2[u])
    return dict(id=vid, n_merged=len(merged), voi=base[0], split=base[1], merge=base[2],
                voi_fixed=fix[0], split_fixed=fix[1], merge_fixed=fix[2])

if __name__ == "__main__":
    vids = json.load(open("configs/splits.json"))["val_quick"]
    with Pool(14) as p: d = pd.DataFrame(p.map(run, vids))
    d.to_csv("outputs/val/merge_voi_cost_quick.csv", index=False)
    print(d.drop(columns="id").mean().round(4).to_string())
    print("score gain from VOI if merges were perfectly split: %.4f" % (0.35 * (d.voi_fixed - d.voi).mean()))
