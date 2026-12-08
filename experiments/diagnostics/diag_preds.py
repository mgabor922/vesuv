"""Diagnose predictions vs GT inside the labelled ROI: thickness, components, specks."""
import sys, glob, os, numpy as np, pandas as pd, tifffile, cc3d
from multiprocessing import Pool
from scipy import ndimage as ndi
B6 = ndi.generate_binary_structure(3, 1)

def thick(m):
    er = ndi.binary_erosion(m, B6); s = (m & ~er).sum()
    return m.sum() / max(s / 2, 1)

def run(p):
    vid = int(os.path.basename(p)[:-4]); gt = tifffile.imread(f'data/raw/train_labels/{vid}.tif')
    roi = gt != 2; pr = (tifffile.imread(p) > 0) & roi; g = gt == 1
    pc, npc = cc3d.connected_components(pr.astype(np.uint8), connectivity=26, return_N=True)
    gc, ngc = cc3d.connected_components(g.astype(np.uint8), connectivity=26, return_N=True)
    sz = np.bincount(pc.ravel())[1:] if npc else np.array([0])
    # merges: predicted comps overlapping >=2 GT comps; splits: GT comps covered by >=2 pred comps
    pairs = np.unique(np.stack([pc[pr & g], gc[pr & g]]), axis=1) if (pr & g).any() else np.zeros((2, 0), int)
    gper = np.bincount(pairs[0], minlength=npc + 1); pper = np.bincount(pairs[1], minlength=ngc + 1)
    return dict(id=vid, thick_gt=thick(g), thick_pr=thick(pr), fg_ratio=pr.sum() / max(g.sum(), 1),
                n_gt=ngc, n_pr=npc, n_pr_lt1000=int((sz < 1000).sum()), n_pr_lt20000=int((sz < 20000).sum()),
                frac_vox_in_small=float(sz[sz < 20000].sum() / max(sz.sum(), 1)),
                n_merge=int((gper >= 2).sum()), n_split=int((pper >= 2).sum()),
                n_pr_no_gt=int(npc - (gper >= 1).sum()))

if __name__ == '__main__':
    with Pool(18) as pool: rows = pool.map(run, sorted(glob.glob(f'{sys.argv[1]}/*.tif')))
    d = pd.DataFrame(rows); d.to_csv(sys.argv[2], index=False)
    print(d.drop(columns='id').describe().loc[['mean', '50%', 'min', 'max']].round(2).T.to_string())
