"""Ceiling test for fragment stitching: fill gaps between predicted pieces using GT (cheating on purpose).

For each GT sheet, find the predicted pieces (thr 0.3, 26-connected) lying on it. GT voxels of that
sheet that are within G voxels of TWO OR MORE different such pieces are the gap between them; add
those voxels. Then apply the usual baseline (remove <20k, watertight) and score both versions.
This is the best that same-sheet stitching could achieve (gaps up to ~2G wide).

Usage: .venv-metric/bin/python -m experiments.oracles.oracle_stitch --n_vols 20 --G 10
"""
import argparse
import glob
import os
import sys
from multiprocessing import Pool

import cc3d
import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ndi

from experiments._common import dust, score  # noqa: E402
from vesuv.postprocess import make_watertight  # noqa: E402

MIN_OVERLAP = 20  # voxels a piece must share with a GT sheet to count as lying on it


def stitch_oracle(m, gt, G):
    g = gt == 1
    gl = cc3d.connected_components(g.astype(np.uint8), connectivity=26)
    pl = cc3d.connected_components(m.astype(np.uint8), connectivity=26)
    both = (pl > 0) & (gl > 0)
    pairs, cnt = np.unique(np.stack([pl[both], gl[both]]), axis=1, return_counts=True)
    pairs = pairs[:, cnt >= MIN_OVERLAP]
    pstats = cc3d.statistics(pl)
    add = np.zeros_like(m)
    n_sheets_split = 0
    for s in np.unique(pairs[1]):
        pieces = pairs[0][pairs[1] == s]
        if len(pieces) < 2:
            continue
        n_sheets_split += 1
        near = np.zeros(m.shape, np.uint16)
        for k in pieces:
            bb = tuple(slice(max(b.start - G, 0), min(b.stop + G, n))
                       for b, n in zip(pstats["bounding_boxes"][k], m.shape))
            near[bb] += ndi.distance_transform_edt(pl[bb] != k) <= G
        add |= (gl == s) & (near >= 2)
    return m | add, n_sheets_split, int(add.sum())


def run(args):
    path, G = args
    vid = int(os.path.basename(path)[:-4])
    prob = np.load(path)["probabilities"][1]
    gt = tifffile.imread(f"data/raw/train_labels/{vid}.tif")
    m = prob > 0.3
    m[gt == 2] = False  # pieces as the scorer sees them
    stitched, n_split, n_add = stitch_oracle(m, gt, G)
    rows = []
    for name, mask in (("baseline", prob > 0.3), ("oracle_stitch", (prob > 0.3) | stitched)):
        pr = make_watertight(dust(mask), prob)
        rows.append(dict(id=vid, variant=name, sheets_split=n_split, added_vox=n_add, **score(pr, gt)))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prob_dir", default="outputs/val/nnref_pred")
    ap.add_argument("--n_vols", type=int, default=20)
    ap.add_argument("--G", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="outputs/val/oracle_stitch.csv")
    a = ap.parse_args()
    files = sorted(glob.glob(f"{a.prob_dir}/*.npz"))
    if a.n_vols:
        files = sorted(np.random.default_rng(0).choice(files, a.n_vols, replace=False).tolist())
    with Pool(a.workers) as p:
        rows = [r for rs in p.imap_unordered(run, [(f, a.G) for f in files]) for r in rs]
    d = pd.DataFrame(rows)
    d.to_csv(a.out, index=False)
    cols = ["score", "topo", "sdice", "voi", "voi_split", "voi_merge", "pieces_pred", "pieces_gt"]
    print(f"n={d.id.nunique()} volumes, G={a.G}")
    print(d.groupby("variant")[cols].mean().round(4).to_string())
    o = d[d.variant == "oracle_stitch"]
    print("sheets split per volume (mean):", o.sheets_split.mean().round(2),
          " added voxels per volume (mean):", int(o.added_vox.mean()))
