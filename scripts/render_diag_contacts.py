"""Render zoomed 2D views of diagonal-only contacts: GT vs raw prediction vs plugged prediction.

Pixels are coloured by their *6-connected* component (face neighbours only, i.e. how the
topology score sees connectivity), so a sheet that is one piece for the eye but several
pieces for the scorer shows up as several colours.

Usage: .venv/bin/python scripts/render_diag_contacts.py --n 6 --out outputs/viewer/diag_contacts
"""
import argparse
import json
import os
import sys

import cc3d
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import tifffile  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from postprocess import edge_diagonal_contacts, plug_edge_diagonals  # noqa: E402

PAL = np.array(plt.cm.tab20(np.arange(20)))
HALF = 12


def colour_cc6(mask2d_labels):
    rgb = np.ones(mask2d_labels.shape + (3,))
    for i, l in enumerate(np.unique(mask2d_labels)[1:]):
        rgb[mask2d_labels == l] = PAL[(i * 7) % 20, :3]
    return rgb


def panel(ax, img, lab, title, added=None):
    ax.imshow(img, cmap="gray", alpha=0.35)
    rgb = colour_cc6(lab)
    alpha = (lab > 0).astype(float) * 0.85
    ax.imshow(np.dstack([rgb, alpha]), interpolation="nearest")
    if added is not None and added.any():
        yy, xx = np.nonzero(added)
        ax.scatter(xx, yy, s=40, facecolors="none", edgecolors="red", linewidths=1.5)
    ax.set_xticks(np.arange(-.5, lab.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-.5, lab.shape[0], 1), minor=True)
    ax.grid(which="minor", color="k", linewidth=0.2, alpha=0.4)
    ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
    ax.set_title(title, fontsize=9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prob_dir", default="outputs/val/nnref_pred")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--out", default="outputs/viewer/diag_contacts")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    vids = json.load(open("data/splits.json"))["val"]
    rng = np.random.default_rng(1)
    for k, vid in enumerate(rng.choice(vids, a.n, replace=False)):
        gt = tifffile.imread(f"data/raw/train_labels/{vid}.tif")
        img = tifffile.imread(f"data/raw/train_images/{vid}.tif")
        prob = np.load(f"{a.prob_dir}/{vid}.npz")["probabilities"][1]
        roi = gt != 2
        raw = (prob > a.thr) & roi
        plugged = plug_edge_diagonals(raw, prob) & roi
        contacts = edge_diagonal_contacts(raw, planes=((1, 2),))  # in-plane for z-slices
        # pick a random contact voxel away from the volume border
        inner = np.zeros_like(contacts)
        inner[HALF:-HALF, HALF:-HALF, HALF:-HALF] = True
        cand = np.argwhere(contacts & inner)
        if len(cand) == 0:
            continue
        z, y, x = cand[rng.integers(len(cand))]
        sl = np.s_[z, y - HALF:y + HALF, x - HALF:x + HALF]
        labs = {n: cc3d.connected_components(m.astype(np.uint8), connectivity=6)
                for n, m in (("gt", gt == 1), ("raw", raw), ("plug", plugged))}
        n6 = {n: len(np.unique(l)) - 1 for n, l in labs.items()}
        n26 = {n: cc3d.connected_components(m.astype(np.uint8), connectivity=26, return_N=True)[1]
               for n, m in (("gt", gt == 1), ("raw", raw), ("plug", plugged))}
        fig, axs = plt.subplots(1, 3, figsize=(15, 6.2))
        panel(axs[0], img[sl], labs["gt"][sl], f"GT\nwhole volume: {n26['gt']} pieces (26-conn) / {n6['gt']} (6-conn)")
        panel(axs[1], img[sl], labs["raw"][sl],
              f"Prediction, thr {a.thr}\nwhole volume: {n26['raw']} pieces (26-conn) / {n6['raw']} (6-conn)")
        panel(axs[2], img[sl], labs["plug"][sl],
              f"Prediction + edge-diagonal plug (red circles = added)\n"
              f"whole volume: {n26['plug']} pieces (26-conn) / {n6['plug']} (6-conn)",
              added=(plugged & ~raw)[sl])
        fig.suptitle(f"vol {vid}, z-slice {z}, 24x24 voxels around ({y},{x})\n"
                     f"Colour = 3D 6-connected piece (face neighbours only, as the topology score counts). "
                     f"Different colours on one sheet = the scorer sees it as broken.", fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.88))
        fig.savefig(f"{a.out}/{k:02d}_{vid}.png", dpi=80)
        plt.close(fig)
        print(vid, n26, n6)


if __name__ == "__main__":
    main()
