"""Per-volume dominant sheet normal from GT labels (structure tensor of the smoothed label)."""
import numpy as np, pandas as pd, tifffile
from multiprocessing import Pool
from scipy import ndimage as ndi

def run(vid):
    fg = (tifffile.imread(f'data/raw/train_labels/{vid}.tif') == 1).astype(np.float32)[::2, ::2, ::2]
    s = ndi.gaussian_filter(fg, 1.5)
    g = np.stack(np.gradient(s), -1).reshape(-1, 3)          # (dz, dy, dx)
    w = np.linalg.norm(g, axis=1); m = w > 1e-3
    n = g[m] / w[m, None]
    T = (n[:, :, None] * n[:, None, :]).mean(0)               # unsigned: sign-invariant
    ev, evec = np.linalg.eigh(T)
    main = evec[:, -1]
    return dict(id=vid, nz=abs(main[0]), ny=abs(main[1]), nx=abs(main[2]),
                anisotropy=ev[-1] / ev.sum(), mean_abs_nz=float(np.abs(n[:, 0]).mean()))

if __name__ == '__main__':
    d = pd.read_csv('outputs/eda/audit.csv'); d = d[d.split == 'train']
    with Pool(20) as p: rows = p.map(run, d.id.tolist(), chunksize=4)
    o = pd.DataFrame(rows).merge(d[['id', 'scroll_id']]); o.to_csv('outputs/eda/sheet_orientation.csv', index=False)
    o['dominant_axis'] = o[['nz', 'ny', 'nx']].idxmax(axis=1)
    print(o.groupby('scroll_id')[['nz', 'ny', 'nx', 'mean_abs_nz', 'anisotropy']].median().round(2))
    print(pd.crosstab(o.scroll_id, o.dominant_axis))
    print('fraction of volumes with |n_z|>0.7:', (o.nz > 0.7).mean().round(3), ' |n_z|<0.3:', (o.nz < 0.3).mean().round(3))
