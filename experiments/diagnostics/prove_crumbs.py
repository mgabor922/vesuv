"""Prove (or disprove) that the small 'crumb' pieces are created by the scorer's ignore mask.

For each quick-set volume, using the baseline prediction p (thr 0.3 + cc20k + watertight):
  * the scorer sees  pm = p & (label != 2)  and counts 6-connected pieces per octant tile.
  * a crumb = a 6-connected piece of pm in an octant with <= 10 voxels and no GT overlap.
  * provenance: size of the 6-connected piece of the UNMASKED p (same octant) that contains it.
    If crumbs were tiny already before masking, the mask did not create them.
  * crumbs touching the ignore boundary vs not.
  * crumb-only removal: delete exactly the crumb voxels from p, rescore (no other change).
Also renders a few crumbs to outputs/viewer/crumbs/.

Usage: .venv-metric/bin/python -m experiments.diagnostics.prove_crumbs
"""
import json
import os
import sys
from multiprocessing import Pool

import cc3d
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tifffile  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402

from experiments._common import dust, score  # noqa: E402
from vesuv.postprocess import make_watertight  # noqa: E402
from topometrics.leaderboard import _octant_slices  # noqa: E402

CRUMB = 10
OUT = "outputs/viewer/crumbs"


def analyse(vid, render=0):
    prob = np.load(f"outputs/val/nnref_pred/{vid}.npz")["probabilities"][1]
    gt = tifffile.imread(f"data/raw/train_labels/{vid}.tif")
    img = tifffile.imread(f"data/raw/train_images/{vid}.tif")
    roi = gt != 2
    g = gt == 1
    p = make_watertight(dust(prob > 0.3), prob)
    pm = p & roi
    near_ign = ndi.binary_dilation(~roi)
    crumbs = np.zeros_like(p)
    rec = []
    for sl in _octant_slices(p.shape, (2, 2, 2)):
        lab_m, n = cc3d.connected_components(pm[sl].astype(np.uint8), connectivity=6, return_N=True)
        if not n:
            continue
        lab_u = cc3d.connected_components(p[sl].astype(np.uint8), connectivity=6)
        size_u = np.bincount(lab_u.ravel())
        sz = np.bincount(lab_m.ravel())
        has_gt = np.bincount(lab_m[g[sl]], minlength=n + 1) > 0
        touch = np.bincount(lab_m[near_ign[sl]], minlength=n + 1) > 0
        for k in range(1, n + 1):
            if sz[k] <= CRUMB and not has_gt[k]:
                vox = lab_m == k
                parent = np.bincount(lab_u[vox]).argmax()
                rec.append(dict(id=vid, size=int(sz[k]), touches_ignore=bool(touch[k]),
                                parent_size_before_mask=int(size_u[parent])))
                crumbs[sl] |= vox
    rows = [dict(id=vid, variant="baseline", **score(p, gt)),
            dict(id=vid, variant="remove_only_crumbs", **score(p & ~crumbs, gt))]
    if render:
        os.makedirs(OUT, exist_ok=True)
        rng = np.random.default_rng(vid % 1000)
        pts = np.argwhere(crumbs)
        pts = pts[(pts[:, 1] > 25) & (pts[:, 1] < p.shape[1] - 25) & (pts[:, 2] > 25) & (pts[:, 2] < p.shape[2] - 25)]
        for j, c in enumerate(pts[rng.choice(len(pts), min(render, len(pts)), replace=False)] if len(pts) else []):
            z, y, x = c
            fig, axs = plt.subplots(1, 3, figsize=(16, 5.8))
            for ax, dz in zip(axs, (-1, 0, 1)):
                zz = int(np.clip(z + dz, 0, p.shape[0] - 1))
                s = np.s_[zz, y - 25:y + 25, x - 25:x + 25]
                ax.imshow(img[s], cmap="gray")
                rgba = np.zeros(img[s].shape + (4,))
                rgba[~roi[s]] = (0.2, 0.4, 1.0, 0.35)          # ignored region (blue)
                rgba[p[s] & ~roi[s]] = (1.0, 0.85, 0.0, 0.55)   # our prediction inside ignored region (yellow)
                rgba[pm[s]] = (0.1, 0.8, 0.2, 0.6)              # our prediction the scorer keeps (green)
                rgba[g[s]] = (1.0, 0.0, 1.0, 0.35)              # GT sheet (magenta tint)
                rgba[crumbs[s]] = (1.0, 0.0, 0.0, 1.0)          # crumbs (red)
                ax.imshow(rgba, interpolation="nearest")
                ax.set_title(f"z = {zz}", fontsize=10)
                ax.axis("off")
            fig.suptitle(f"vol {vid}, 50x50 voxels around a crumb at zyx=({z},{y},{x}). Blue = ignored (label 2). "
                         f"Yellow = our sheet inside the ignored region (deleted by the scorer).\nGreen = our sheet the "
                         f"scorer keeps. Magenta = GT sheet. Red = crumb: a kept piece of <= {CRUMB} voxels touching no GT "
                         f"sheet, counted as a separate piece by Topo.", fontsize=10)
            fig.tight_layout(rect=(0, 0, 1, 0.88))
            fig.savefig(f"{OUT}/{vid}_{j}.png", dpi=75)
            plt.close(fig)
    return rec, rows


def run(args):
    return analyse(*args)


if __name__ == "__main__":
    vids = json.load(open("configs/splits.json"))["val_quick"]
    with Pool(14) as pool:
        res = pool.map(run, [(v, 2 if i < 4 else 0) for i, v in enumerate(vids)])
    crumbs = pd.DataFrame([r for rec, _ in res for r in rec])
    scores = pd.DataFrame([r for _, rows in res for r in rows])
    crumbs.to_csv("outputs/val/crumbs_quick.csv", index=False)
    n = len(vids)
    print(f"crumbs per volume: {len(crumbs) / n:.1f}")
    print(f"  touching the ignore boundary: {crumbs.touches_ignore.mean():.1%}")
    b = pd.cut(crumbs.parent_size_before_mask, [0, 10, 100, 1000, 1e4, 1e9],
               labels=["<=10 (already a crumb)", "11-100", "101-1k", "1k-10k", ">10k (part of a big sheet)"])
    print("  size of the piece each crumb belonged to BEFORE the ignore mask (same octant):")
    print((b.value_counts(normalize=True).sort_index() * 100).round(1).astype(str).add(" %").to_string())
    print()
    print(scores.groupby("variant", sort=False)[["score", "topo", "sdice", "voi", "pieces_pred", "pieces_gt"]]
          .mean().round(4).to_string())
