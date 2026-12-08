"""Where do the extra pieces come from? Oracle: drop predicted pieces (after the scorer's ignore mask)
that touch no GT sheet, using GT. Upper bound for removing false pieces / ignore-mask slivers."""
import glob, os, sys
from multiprocessing import Pool
import cc3d, numpy as np, pandas as pd, tifffile
from experiments._common import dust, score
from vesuv.postprocess import make_watertight

def run(path):
    vid = int(os.path.basename(path)[:-4]); prob = np.load(path)["probabilities"][1]
    gt = tifffile.imread(f"data/raw/train_labels/{vid}.tif")
    base = make_watertight(dust(prob > 0.3), prob); base[gt == 2] = False
    pl, n = cc3d.connected_components(base.astype(np.uint8), connectivity=26, return_N=True)
    keep = np.unique(pl[(gt == 1) & base]); keep = keep[keep > 0]
    orc = np.isin(pl, keep)
    sizes = np.bincount(pl.ravel())[1:]; dropped = np.setdiff1d(np.arange(1, n + 1), keep)
    return [dict(id=vid, variant="baseline", **score(base, gt)),
            dict(id=vid, variant="oracle_drop_noGT_pieces", n_dropped=len(dropped),
                 vox_dropped=int(sizes[dropped - 1].sum()) if len(dropped) else 0, **score(orc, gt))]

files = sorted(np.random.default_rng(0).choice(sorted(glob.glob("outputs/val/nnref_pred/*.npz")), 20, replace=False).tolist())
with Pool(8) as p: rows = [r for rs in p.imap_unordered(run, files) for r in rs]
d = pd.DataFrame(rows); d.to_csv("outputs/val/oracle_pieces.csv", index=False)
print(d.groupby("variant")[["score", "topo", "sdice", "voi", "voi_split", "voi_merge", "pieces_pred", "pieces_gt"]].mean().round(4).to_string())
o = d[d.variant != "baseline"]; print("dropped pieces/vol", o.n_dropped.mean(), " dropped voxels/vol", int(o.vox_dropped.mean()))
