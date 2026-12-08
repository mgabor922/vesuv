"""Per-volume audit of the Vesuvius surface-detection training set.

Usage: python -m experiments.data_audit.audit_dataset --root data/raw --out outputs/eda/audit.csv
"""
import argparse
import os
from multiprocessing import Pool

import cc3d
import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ndi
from skimage.measure import euler_number


def audit_one(args):
    root, vid, split = args
    img_dir, lbl_dir = (("train_images", "train_labels") if split == "train"
                        else ("deprecated_train_images", "deprecated_train_labels"))
    img_p = os.path.join(root, img_dir, f"{vid}.tif")
    lbl_p = os.path.join(root, lbl_dir, f"{vid}.tif")
    if not os.path.exists(img_p):
        return {"id": vid, "split": split, "missing": True}
    im = tifffile.imread(img_p)
    lb = tifffile.imread(lbl_p)
    r = {"id": vid, "split": split, "missing": False, "shape": "x".join(map(str, im.shape)),
         "img_dtype": str(im.dtype), "lbl_shape_match": im.shape == lb.shape}
    r.update(img_mean=float(im.mean()), img_std=float(im.std()),
             img_p1=float(np.percentile(im, 1)), img_p50=float(np.percentile(im, 50)),
             img_p99=float(np.percentile(im, 99)), img_frac0=float((im == 0).mean()),
             img_frac255=float((im == 255).mean()))
    for k in (0, 1, 2):
        r[f"frac_{k}"] = float((lb == k).mean())
    r["other_labels"] = str(sorted(set(np.unique(lb).tolist()) - {0, 1, 2}))
    roi = lb != 2
    fg = lb == 1
    r["roi_frac"] = float(roi.mean())
    r["fg_in_roi"] = float(fg.sum() / max(roi.sum(), 1))
    # is the label on bright papyrus?
    r["img_mean_fg"] = float(im[fg].mean()) if fg.any() else np.nan
    r["img_mean_bg"] = float(im[lb == 0].mean()) if (lb == 0).any() else np.nan

    cc, ncc = cc3d.connected_components(fg.astype(np.uint8), connectivity=26, return_N=True)
    r["n_cc26"] = int(ncc)
    if ncc:
        sizes = np.bincount(cc.ravel())[1:]
        r["cc_max"] = int(sizes.max())
        r["cc_median"] = float(np.median(sizes))
        r["n_cc_lt1000"] = int((sizes < 1000).sum())
        r["n_cc_lt20000"] = int((sizes < 20000).sum())
    _, ncc6 = cc3d.connected_components(fg.astype(np.uint8), connectivity=6, return_N=True)
    r["n_cc6"] = int(ncc6)

    # thickness estimate: V / (S/2), S = fg voxels with a 6-neighbour background
    eroded = ndi.binary_erosion(fg, structure=ndi.generate_binary_structure(3, 1))
    surf = int((fg & ~eroded).sum())
    r["thickness_est"] = float(fg.sum() / max(surf / 2, 1))
    r["frac_fg_interior"] = float(eroded.sum() / max(fg.sum(), 1))

    # "touching sheets": fg voxels with a different component inside their 5^3 window
    if ncc > 1:
        sentinel = np.iinfo(cc.dtype).max
        mx = ndi.maximum_filter(cc, size=5)
        mn = ndi.minimum_filter(np.where(cc > 0, cc, sentinel), size=5)
        near = fg & (mx != mn) & (mn != sentinel)
        r["frac_fg_near_other_sheet_r2"] = float(near.sum() / fg.sum())
    else:
        r["frac_fg_near_other_sheet_r2"] = 0.0

    r["euler26"] = int(euler_number(fg, connectivity=3))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw")
    ap.add_argument("--out", default="outputs/eda/audit.csv")
    ap.add_argument("--workers", type=int, default=18)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    meta = pd.read_csv(os.path.join(a.root, "train.csv"))
    have = {int(f[:-4]) for f in os.listdir(os.path.join(a.root, "train_images"))}
    jobs = [(a.root, int(v), "train" if v in have else "deprecated") for v in meta["id"]]
    if a.limit:
        jobs = jobs[: a.limit]
    with Pool(a.workers) as p:
        rows = p.map(audit_one, jobs, chunksize=2)
    df = pd.DataFrame(rows).merge(meta, on="id")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    df.to_csv(a.out, index=False)
    print(df.describe(include="all").T.to_string())


if __name__ == "__main__":
    main()
