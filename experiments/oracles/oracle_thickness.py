"""Oracle: how does the official metric react to thickness changes of the *true* surface?"""
import sys, numpy as np, pandas as pd, tifffile
from multiprocessing import Pool
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
import topometrics.leaderboard as L

B6 = ndi.generate_binary_structure(3, 1)

def score(p, g):
    r = L.compute_leaderboard_score(predictions=p, labels=g, dims=(0,1,2), spacing=(1,1,1), surface_tolerance=2.0,
        voi_connectivity=26, voi_transform='one_over_one_plus', voi_alpha=0.3, combine_weights=(0.3,0.35,0.35),
        fg_threshold=None, ignore_label=2, ignore_mask=None)
    return r.score, r.topo.toposcore, r.surface_dice, r.voi.voi_score

def run(vid):
    g = tifffile.imread(f'data/raw/train_labels/{vid}.tif'); fg = g == 1
    thick = ndi.binary_dilation(fg, B6)                 # ~5 vox
    thick2 = ndi.binary_dilation(fg, B6, iterations=2)  # ~7 vox
    thin = ndi.binary_erosion(fg, B6)                   # ~1 vox
    med = skeletonize(thick2).astype(bool)              # recover medial surface from a 7-vox blob
    recal = ndi.binary_dilation(med, B6)                # re-thicken to ~3
    out = {'id': vid}
    for name, p in [('gt', fg), ('thin~1', thin), ('thick~5', thick), ('thick~7', thick2),
                    ('thick7->skel', med), ('thick7->skel->dil1', recal)]:
        s = score(p.astype(np.uint8), g)
        out.update({f'{name}|score': s[0], f'{name}|topo': s[1], f'{name}|sd': s[2], f'{name}|voi': s[3]})
    return out

if __name__ == '__main__':
    d = pd.read_csv('outputs/eda/audit.csv'); d = d[d.split == 'train']
    ids = d.groupby('scroll_id').sample(2, random_state=0).id.tolist()
    with Pool(12) as p: rows = p.map(run, ids)
    df = pd.DataFrame(rows); df.to_csv('outputs/eda/oracle_thickness.csv', index=False)
    m = df.drop(columns='id').mean()
    t = pd.DataFrame({k.split('|')[0]: {} for k in m.index})
    for k, v in m.items(): t.loc[k.split('|')[1], k.split('|')[0]] = round(v, 3)
    print(t.T.to_string())
