"""Is the predicted probability ridge centred on the GT sheet? (inside annotated region)"""
import sys, json, numpy as np, tifffile
from scipy import ndimage as ndi
sys.path.insert(0, 'scripts'); from postprocess import ridge_surface
vids = json.load(open('data/splits.json'))['val']; rng = np.random.default_rng(0)
tot = np.zeros(6)
for v in rng.choice(vids, 6, replace=False):
    g = tifffile.imread(f'data/raw/train_labels/{v}.tif'); p = np.load(f'outputs/val/nnref_pred/{v}.npz')['probabilities'][1]
    roi = g != 2; gf = g == 1
    r = ridge_surface(p, 0.3) & roi
    d_out = ndi.distance_transform_edt(~gf)      # distance of ridge voxel to GT (0 if inside)
    d_in = ndi.distance_transform_edt(gf)        # depth inside GT: 1 = GT boundary layer, 2 = GT centre
    dr = np.where(gf, -d_in, d_out)[r]           # negative = inside GT (deeper = more central)
    gt_centre = gf & (d_in >= 2)                 # GT centre layer
    near = ndi.distance_transform_edt(~r) <= 1
    h = [np.mean(dr <= -2), np.mean(dr == -1), np.mean((dr > 0) & (dr <= 1.5)), np.mean(dr > 1.5),
         (gt_centre & near).sum() / max(gt_centre.sum(), 1), (gf & roi & near).sum() / max(gf.sum(), 1)]
    tot += h
    print(v, ' '.join(f'{x:.2f}' for x in h))
print('mean', ' '.join(f'{x:.2f}' for x in tot / 6))
print('cols: ridge in GT centre | ridge on GT edge layer | ridge 1 vox outside GT | ridge >1.5 outside | GT-centre covered by r1 render | GT covered by r1 render')
