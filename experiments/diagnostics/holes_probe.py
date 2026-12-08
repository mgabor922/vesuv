import numpy as np, tifffile, json, cc3d, topometrics.leaderboard as L
from scipy import ndimage as ndi
from multiprocessing import Pool
def S(p,g):
    r=L.compute_leaderboard_score(predictions=p,labels=g,dims=(0,1,2),spacing=(1,1,1),surface_tolerance=2.0,voi_connectivity=26,voi_transform='one_over_one_plus',voi_alpha=0.3,combine_weights=(0.3,0.35,0.35),fg_threshold=None,ignore_label=2,ignore_mask=None)
    c=r.topo.counts_by_dim; return round(r.score,3),round(r.topo.toposcore,3),c[0],c[1],round(r.surface_dice,3),round(r.voi.voi_score,3)
def run(v):
    g=tifffile.imread(f'data/raw/train_labels/{v}.tif'); prob=np.load(f'outputs/val/nnref_pred/{v}.npz')['probabilities'][1]
    p=(prob>0.5)
    out={'id':v}
    pr=p.copy(); pr[g==2]=0
    _,n26=cc3d.connected_components(pr.astype(np.uint8),connectivity=26,return_N=True); _,n6=cc3d.connected_components(pr.astype(np.uint8),connectivity=6,return_N=True)
    gg=(g==1); _,g26=cc3d.connected_components(gg.astype(np.uint8),connectivity=26,return_N=True); _,g6=cc3d.connected_components(gg.astype(np.uint8),connectivity=6,return_N=True)
    out['cc26/cc6 pred']=(n26,n6); out['cc26/cc6 gt']=(g26,g6)
    out['raw']=S(p.astype(np.uint8),g)
    out['closing r1']=S(ndi.binary_closing(p,ndi.generate_binary_structure(3,1)).astype(np.uint8),g)
    return out
vids=json.load(open('configs/splits.json'))['val'][:6]
with Pool(6) as P:
    for o in P.map(run,vids): print(o)
