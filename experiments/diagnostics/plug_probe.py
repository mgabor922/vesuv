import numpy as np, tifffile, json, cc3d, topometrics.leaderboard as L
from scipy import ndimage as ndi
from multiprocessing import Pool
def S(p,g):
    r=L.compute_leaderboard_score(predictions=p,labels=g,dims=(0,1,2),spacing=(1,1,1),surface_tolerance=2.0,voi_connectivity=26,voi_transform='one_over_one_plus',voi_alpha=0.3,combine_weights=(0.3,0.35,0.35),fg_threshold=None,ignore_label=2,ignore_mask=None)
    c=r.topo.counts_by_dim; return round(r.score,3),round(r.topo.toposcore,3),c[0],c[1],round(r.surface_dice,3),round(r.voi.voi_score,3)
def plug(a, prob, iters=5):
    """Add voxels until no two fg voxels touch only diagonally (edge or corner) -> 6-connected."""
    a=a.copy()
    for _ in range(iters):
        added=0
        for ax1,ax2 in ((0,1),(0,2),(1,2)):
            for sgn in (1,-1):
                sh=[0,0,0]; sh[ax1]=1; sh[ax2]=sgn
                # p at x, q at x+sh both fg; the two 'bridge' voxels x+e1, x+e2 both bg
                e1=[0,0,0]; e1[ax1]=1; e2=[0,0,0]; e2[ax2]=sgn
                p=a; q=np.roll(a,[-s for s in sh],(0,1,2)); b1=np.roll(a,[-s for s in e1],(0,1,2)); b2=np.roll(a,[-s for s in e2],(0,1,2))
                bad=p&q&~b1&~b2
                if not bad.any(): continue
                pb1=np.roll(prob,[-s for s in e1],(0,1,2)); pb2=np.roll(prob,[-s for s in e2],(0,1,2))
                use1=bad&(pb1>=pb2); use2=bad&(pb1<pb2)
                a|=np.roll(use1,e1,(0,1,2)); a|=np.roll(use2,e2,(0,1,2)); added+=int(bad.sum())
        if not added: break
    return a
def run(v):
    g=tifffile.imread(f'data/raw/train_labels/{v}.tif'); prob=np.load(f'outputs/val/nnref_pred/{v}.npz')['probabilities'][1]
    p=prob>0.5; out={'id':v}
    out['raw']=S(p.astype(np.uint8),g)
    pp=plug(p,prob); _,n6=cc3d.connected_components((pp&(g!=2)).astype(np.uint8),connectivity=6,return_N=True)
    out['plug']=S(pp.astype(np.uint8),g); out['plug cc6']=n6; out['added_frac']=round(float(pp.sum()/p.sum()-1),3)
    out['dilate6']=S(ndi.binary_dilation(p,ndi.generate_binary_structure(3,1)).astype(np.uint8),g)
    return out
vids=json.load(open('configs/splits.json'))['val'][:6]
with Pool(6) as P:
    for o in P.map(run,vids): print(o)
