"""Where do remaining 6-connected pieces come from after watertight PP? (6 val volumes)"""
import sys, json, numpy as np, tifffile, cc3d
sys.path.insert(0, 'scripts'); from postprocess import make_watertight
from topometrics.leaderboard import _octant_slices
def n6(m): return cc3d.connected_components(m.astype(np.uint8), connectivity=6, return_N=True)[1]
def n6_oct(m): return sum(n6(m[s]) for s in _octant_slices(m.shape, (2, 2, 2)))
for v in json.load(open('data/splits.json'))['val'][:6]:
    gt = tifffile.imread(f'data/raw/train_labels/{v}.tif'); p = np.load(f'outputs/val/nnref_pred/{v}.npz')['probabilities'][1]
    a = cc3d.dust(make_watertight(p > 0.3, p).astype(np.uint8), threshold=20000, connectivity=26).astype(bool)
    roi = gt != 2; g = gt == 1
    print(v, 'pred: whole-vol', n6(a), '| after ignore-mask', n6(a & roi), '| +octant split', n6_oct(a & roi),
          '   GT: whole', n6(g), '| octant split', n6_oct(g))
