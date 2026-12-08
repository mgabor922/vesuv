"""Are our predicted holes in our sheets, or created by the scorer's ignore mask? Count dim-1 features of
our prediction (thr .3 + cc20k + watertight) without and with the ignore mask (octant-tiled, like the scorer)."""
import json, os, sys
from multiprocessing import Pool
import numpy as np, tifffile, pandas as pd
from experiments.diagnostics.gt_holes import holes
from experiments._common import dust
from vesuv.postprocess import make_watertight

def run(vid):
    prob = np.load(f"{os.environ.get('PRED', 'outputs/val/nnref_pred')}/{vid}.npz")["probabilities"][1]
    gt = tifffile.imread(f"data/raw/train_labels/{vid}.tif"); roi = gt != 2
    p = make_watertight(dust(prob > 0.3), prob)
    return dict(id=vid, holes_unmasked=holes(p)[0], holes_after_scorer_mask=holes(p & roi)[0], gt_holes=holes(gt == 1)[0])

if __name__ == "__main__":
    vids = json.load(open("configs/splits.json"))["val_quick"]
    with Pool(14) as p: d = pd.DataFrame(p.map(run, vids))
    d.to_csv("outputs/val/pred_holes_origin_quick.csv", index=False)
    print(d.to_string(index=False)); print(d.drop(columns="id").median().to_string())
