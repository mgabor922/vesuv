"""Predict validation volumes with a model trained by nnUNetTrainerDist (2 seg channels + 1 distance channel).

Saves per volume an .npz with `probabilities` (2, Z, Y, X) like nnUNetv2_predict (so eval scripts work
unchanged) and `dist` (Z, Y, X) = predicted distance to the nearest sheet voxel in voxels (0..4).

Usage: .venv/bin/python -m experiments.trainers.predict_dist --out outputs/val/dist_pred [--chk checkpoint_final.pth]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import tifffile
import torch

from vesuv.inference import Predictor, softmax_surface

CLIP = 4.0
D = "data/nnunet/results/Dataset001_Vesuvius/nnUNetTrainerDist__nnUNetResEncUNetMPlans__3d_fullres_160"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/val/dist_pred")
    ap.add_argument("--chk", default="checkpoint_final.pth")
    ap.add_argument("--no_mirror", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    predictor = Predictor(f"{D}/fold_0/{a.chk}", f"{D}/plans.json", num_outputs=3, mirror=not a.no_mirror)
    for i, vid in enumerate(json.load(open("configs/splits.json"))["val"]):
        t = time.time()
        vol = tifffile.imread(f"data/raw/train_images/{vid}.tif")
        lg = predictor.logits(vol)
        p = softmax_surface(lg)
        # outside the nonzero crop the distance logit is 0 -> sigmoid 0.5; set it to "far" instead
        dist = (1.0 / (1.0 + np.exp(-lg[2]))) * CLIP
        dist[lg[0] == 10.0] = CLIP
        np.savez(f"{a.out}/{vid}.npz", probabilities=np.stack([1 - p, p]).astype(np.float32),
                 dist=dist.astype(np.float16))
        print(f"{i + 1}/79 {vid} {time.time() - t:.1f}s", flush=True)
