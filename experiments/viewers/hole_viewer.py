"""Look at the holes the scorer counts in our predicted sheets (fold-0 model, current pipeline).

One row per hole (from experiments/diagnostics/hole_census.py). The key panels look at the sheet face-on, like a sheet
of paper held up to the light: we fit the local sheet plane around the hole and, for every pixel of that plane,
look up to 3 voxels to either side of it, so a curved sheet stays in view and the hole shows up as a gap in it.

Columns:
  1. 3D close-up: our mask (gold), the hole's closing voxel (red), GT sheet (magenta).
  2. face-on, what we submit: our mask after the scorer's ignore cut (gold), cut-away part (blue), GT (magenta outline).
  3. face-on, model probability (max across the sheet). A shallow dip (0.2-0.3) vs a true gap (~0).
  4. face-on, CT (mean across the sheet).
  5. cross-section through the hole, perpendicular to the sheet: CT + mask + GT + ignore.
  6. text: the hole's numbers.

    .venv-metric/bin/python -m experiments.viewers.hole_viewer gallery --ids 1845578058 --out outputs/viewer/holes
    .venv-metric/bin/python -m experiments.viewers.hole_viewer gallery --by kind --per 4 --out outputs/viewer/holes
"""
import argparse
import os
from multiprocessing import Pool

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402

from experiments.postprocessing.hole_eval import PRED  # noqa: E402
from experiments.viewers.blob_viewer import _mesh  # noqa: E402
from vesuv.data import image_path, label_path, load_probability, read_volume  # noqa: E402
from vesuv.pipeline import probability_to_mask  # noqa: E402

CENSUS = "outputs/val/hole_census.csv"
HALF = 24  # face-on panel half-width (voxels)
SLAB = 3   # look this many voxels to either side of the plane


def hole_kind(h):
    """Label-free kinds (+ cut_made, which needs the hidden ignore mask: shown for understanding only)."""
    k = np.full(len(h), "gap", object)
    k[(h.p_close >= 0.15).to_numpy()] = "dip"
    k[(h.p_close >= 0.25).to_numpy()] = "shallow_dip"
    k[h.cut_made.to_numpy()] = "cut_made"
    return k


KIND_TXT = {"shallow_dip": "closes if the threshold drops to 0.25-0.3", "dip": "closes at threshold 0.15-0.25",
            "gap": "needs threshold < 0.15: the model sees no sheet there",
            "cut_made": "created by the scorer's ignore cut (closing voxel is ours, in label 2)"}


def _frame(mask, centre, r=10):
    """Local sheet normal (smallest PCA axis of mask voxels near the hole) and two in-plane axes."""
    sl = tuple(slice(max(c - r, 0), c + r + 1) for c in centre)
    pts = np.argwhere(mask[sl]).astype(float)
    if len(pts) < 10:
        return np.eye(3)
    pts -= pts.mean(0)
    _, _, vt = np.linalg.svd(pts, full_matrices=False)
    n, u = vt[2], vt[0]
    if abs(u[0]) < abs(vt[1][0]):  # prefer z (scroll axis) as the vertical in-plane axis
        u = vt[1]
    if u[0] < 0:
        u = -u
    v = np.cross(n, u)
    return np.stack([n, u, v])


def face_on(vols, centre, frame):
    """Sample each volume on the plane through centre, for offsets -SLAB..SLAB along the normal.

    Returns per volume (max over the slab, sum over the slab = thickness for masks, mean over the slab)."""
    n, u, v = frame
    a = np.arange(-HALF, HALF + 1)
    uu, vv = np.meshgrid(a, a, indexing="ij")
    out = []
    for vol, order in vols:
        stack = []
        for t in range(-SLAB, SLAB + 1):
            pts = (np.array(centre)[:, None, None] + uu[None] * u[:, None, None] + vv[None] * v[:, None, None]
                   + t * n[:, None, None])
            stack.append(ndi.map_coordinates(vol.astype(np.float32), pts.reshape(3, -1), order=order,
                                             mode="nearest").reshape(uu.shape))
        stack = np.stack(stack)
        out.append((stack.max(0), stack.sum(0), stack.mean(0)))
    return out


def _load(vid):
    prob = load_probability(PRED.format(vid))
    gt = read_volume(label_path(vid))
    img = read_volume(image_path(vid))
    mask = probability_to_mask(prob, hole_radius=0)
    return prob, gt, img, mask


def render(vid, rows, after=0):
    prob, gt, img, mask = _load(vid)
    roi = gt != 2
    cut = mask & roi
    closed = None
    if after:
        from experiments.postprocessing.topo_close import topo_close
        closed = topo_close(mask, prob, after) & roi
    out = []
    for _, h in rows.iterrows():
        c = (int(h.z), int(h.y), int(h.x))
        fr = _frame(mask, c)
        (_, m_thick, _), (cutaway, _, _), (p_max, _, _), (g_max, _, _), (_, _, i_mean) = face_on(
            [(cut, 0), (mask & ~roi, 0), (prob, 1), (gt == 1, 0), (img, 1)], c, fr)
        ncol = 7 if closed is not None else 6
        fig = plt.figure(figsize=(4.7 * ncol, 5.2))
        # 1. 3D close-up: voxel cubes in a small box, so the tunnel is visible
        r = 6
        b = tuple(slice(max(x - r, 0), x + r + 1) for x in c)
        ax = fig.add_subplot(1, ncol, 1, projection="3d")
        vox = cut[b].transpose(2, 1, 0)  # (x, y, z) for ax.voxels
        cols = np.empty(vox.shape, object)
        cols[...] = "#e6b80080"
        hole = np.zeros_like(vox)
        lc = [x - s.start for x, s in zip(c, b)]
        hole[lc[2], lc[1], lc[0]] = True
        cut_vox = (mask[b] & ~roi[b]).transpose(2, 1, 0)
        cols[cut_vox] = "#4d8cff60"
        cols[hole] = "#ff0000ff"
        ax.voxels(vox | hole | cut_vox, facecolors=cols, edgecolor="#00000030", linewidth=0.2)
        n = fr[0]
        ax.view_init(elev=float(np.degrees(np.arcsin(np.clip(n[0], -1, 1)))),
                     azim=float(np.degrees(np.arctan2(n[1], n[2]))))  # look along the sheet normal
        ax.set_box_aspect(vox.shape)
        ax.set_xticklabels([]), ax.set_yticklabels([]), ax.set_zticklabels([])
        ax.set_title("3D, 13-vox box seen along the sheet normal:\nour voxels gold, cut away by ignore blue,"
                     " closing voxel red", fontsize=9)
        # 2. face-on thickness of what we submit: a hole is where it drops to 0
        ax = fig.add_subplot(1, ncol, 2)
        cmap = plt.get_cmap("YlOrBr").copy()
        cmap.set_under("black")
        im = ax.imshow(m_thick, origin="lower", cmap=cmap, vmin=0.5, vmax=2 * SLAB + 1, interpolation="nearest")
        blue = np.zeros(m_thick.shape + (4,))
        blue[(m_thick < 0.5) & (cutaway > 0.5)] = (0.3, 0.55, 1.0, 1.0)
        ax.imshow(blue, origin="lower", interpolation="nearest")
        if (g_max > 0.5).any():
            ax.contour(g_max > 0.5, levels=[0.5], colors="magenta", linewidths=1.0)
        ax.plot(HALF, HALF, "o", ms=16, mfc="none", mec="red", mew=2)
        plt.colorbar(im, ax=ax, fraction=0.046)
        ax.set_title("face-on, what we submit: sheet thickness (vox),\nblack = no sheet = hole, blue = cut by ignore,"
                     " GT magenta", fontsize=9)
        ax.axis("off")
        # 3. face-on probability
        ax = fig.add_subplot(1, ncol, 3)
        im = ax.imshow(p_max, origin="lower", cmap="magma", vmin=0, vmax=1)
        ax.contour(p_max, levels=[0.3], colors="cyan", linewidths=0.8)
        ax.plot(HALF, HALF, "o", ms=16, mfc="none", mec="lime", mew=2)
        plt.colorbar(im, ax=ax, fraction=0.046)
        ax.set_title(f"face-on, model probability (cyan = 0.3 line)\ncloses at p = {h.p_close:.2f}", fontsize=9)
        ax.axis("off")
        # 4. face-on CT
        ax = fig.add_subplot(1, ncol, 4)
        ax.imshow(i_mean, origin="lower", cmap="gray")
        ax.plot(HALF, HALF, "o", ms=16, mfc="none", mec="red", mew=2)
        ax.set_title("face-on, CT (mean across the sheet)", fontsize=9)
        ax.axis("off")
        # 5. cross-section perpendicular to the sheet: in-plane axis u (vertical) x normal (horizontal)
        ax = fig.add_subplot(1, ncol, 5)
        a = np.arange(-HALF, HALF + 1)
        uu, nn = np.meshgrid(a, np.arange(-12, 13), indexing="ij")
        pts = np.array(c)[:, None, None] + uu[None] * fr[1][:, None, None] + nn[None] * fr[0][:, None, None]
        samp = lambda vol, o: ndi.map_coordinates(vol.astype(np.float32), pts.reshape(3, -1), order=o,  # noqa: E731
                                                  mode="nearest").reshape(uu.shape)
        ax.imshow(samp(img, 1), origin="lower", cmap="gray", aspect="auto")
        ov = np.zeros(uu.shape + (4,))
        ov[samp(gt == 2, 0) > 0.5] = (0.3, 0.5, 1.0, 0.3)
        ov[samp(cut, 0) > 0.5] = (1.0, 0.85, 0.0, 0.45)
        ax.imshow(ov, origin="lower", aspect="auto", interpolation="nearest")
        gs = samp(gt == 1, 0)
        if (gs > 0.5).any():
            ax.contour(gs > 0.5, levels=[0.5], colors="magenta", linewidths=0.8)
        ax.contour(samp(prob, 1), levels=[0.3], colors="cyan", linewidths=0.6, linestyles="dotted")
        ax.plot(12, HALF, "o", ms=12, mfc="none", mec="red", mew=2)
        ax.set_title("cross-section through the hole (across the sheet):\nours yellow, GT magenta, label 2 blue",
                     fontsize=9)
        ax.axis("off")
        if closed is not None:
            (_, c_thick, _), (new, _, _) = face_on([(closed, 0), (closed & ~cut, 0)], c, fr)
            ax = fig.add_subplot(1, ncol, 7)
            im = ax.imshow(c_thick, origin="lower", cmap=cmap, vmin=0.5, vmax=2 * SLAB + 1, interpolation="nearest")
            red = np.zeros(c_thick.shape + (4,))
            red[new > 0.5] = (1.0, 0.0, 0.0, 0.9)
            ax.imshow(red, origin="lower", interpolation="nearest")
            ax.plot(HALF, HALF, "o", ms=16, mfc="none", mec="cyan", mew=2)
            ax.set_title(f"after topological closing (radius {after}):\nadded voxels red (seen face-on)", fontsize=9)
            ax.axis("off")
        # 6. text
        ax = fig.add_subplot(1, ncol, 6)
        ax.axis("off")
        txt = (f"vol {vid}  tile {int(h.tile)}\nat z,y,x = {c}\nkind: {h.kind}\n  {KIND_TXT[h.kind]}\n\n"
               f"closes at threshold p = {h.p_close:.2f}\n"
               f"patch that closes it: {int(h.patch)} vox\n"
               f"distance to our mask {h.gap:.1f}\n"
               f"distance to tile plane {int(h.d_tile)}\n"
               f"distance to volume border {int(h.d_border)}\n\n"
               f"GT (for looking only):\n"
               f"distance to label 2 {h.d_ignore:.1f}\n"
               f"distance to GT sheet {h.d_gt:.1f}\n"
               f"GT sheets within 3 vox: {int(h.n_gt_sheets)}")
        ax.text(0, 1, txt, va="top", family="monospace", fontsize=10)
        fig.tight_layout()
        fig.canvas.draw()
        out.append(((h.kind, vid, c), np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
        plt.close(fig)
    return out


KIND_COL = {"shallow_dip": "#2ca02c", "dip": "#ff7f0e", "gap": "#d62728", "cut_made": "#1f77b4"}


def overview(vid, h, out):
    """Whole volume: our sheets (grey) with every scored hole as a dot coloured by kind, and the tile planes."""
    prob, gt, img, mask = _load(vid)
    fig = plt.figure(figsize=(20, 10))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    ds = 2
    _mesh(ax, (mask & (gt != 2))[::ds, ::ds, ::ds], "#999999", 0.06, step=2, scale=ds)
    for k, g in h.groupby("kind"):
        ax.scatter(g.x, g.y, g.z, s=14, color=KIND_COL[k], depthshade=False, label=f"{k}: {KIND_TXT[k]} ({len(g)})")
    n = mask.shape[0]
    ax.set_xlim(0, n), ax.set_ylim(0, n), ax.set_zlim(0, n)
    ax.set_xlabel("x"), ax.set_ylabel("y"), ax.set_zlabel("z (scroll axis)")
    ax.view_init(elev=25, azim=-60)
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title(f"vol {vid}: our sheets after the ignore cut (grey), {len(h)} holes the scorer counts", fontsize=10)
    z = int(h.z.mode()[0]) if len(h) else n // 2
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.imshow(img[z], cmap="gray")
    rgba = np.zeros(img[z].shape + (4,))
    rgba[gt[z] == 2] = (0.3, 0.5, 1.0, 0.2)
    rgba[mask[z] & (gt[z] != 2)] = (1.0, 0.85, 0.0, 0.5)
    ax2.imshow(rgba, interpolation="nearest")
    ax2.contour(gt[z] == 1, levels=[0.5], colors="magenta", linewidths=0.6)
    hz = h[(h.z - z).abs() <= 2]
    for k, g in hz.groupby("kind"):
        ax2.scatter(g.x, g.y, s=60, facecolors="none", edgecolors=KIND_COL[k], linewidths=1.5)
    ax2.axhline(n // 2, color="white", lw=0.5, ls="--"), ax2.axvline(n // 2, color="white", lw=0.5, ls="--")
    ax2.set_title(f"z = {z}: ours yellow, GT magenta outline, label 2 light blue, holes within 2 slices circled,\n"
                  f"dashed = scorer tile planes", fontsize=10)
    ax2.axis("off")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.03, wspace=0.05)
    path = f"{out}/overview_{vid}.png"
    fig.savefig(path, dpi=80)
    plt.close(fig)
    return path


def _overview(args):
    return overview(*args)


def _render(args):
    return render(*args)


def stack(images, path):
    h = max(i.shape[1] for i in images)
    images = [np.pad(i, ((0, 0), (0, h - i.shape[1]), (0, 0)), constant_values=255) for i in images]
    plt.imsave(path, np.concatenate(images, 0))


def cmd_gallery(a):
    h = pd.read_csv(a.census)
    h["kind"] = hole_kind(h)
    h = h.sample(frac=1.0, random_state=a.seed)
    h = h[~h.assign(cz=h.z // 12, cy=h.y // 12, cx=h.x // 12).duplicated(["id", "cz", "cy", "cx"])]
    if a.ids:
        sel = h[h.id.isin(a.ids)].groupby("id").head(a.per)
    else:
        rng = np.random.default_rng(a.seed)
        sel = pd.concat([g.iloc[rng.choice(len(g), min(a.per, len(g)), replace=False)]
                         for _, g in h.groupby(a.by)])
    jobs = [(vid, g, a.after) for vid, g in sel.groupby("id")]
    with Pool(min(a.workers, len(jobs))) as p:
        res = [r for rr in p.map(_render, jobs) for r in rr]
    os.makedirs(a.out, exist_ok=True)
    groups = {}
    for key, im in res:
        groups.setdefault(key[0] if not a.ids else key[1], []).append(im)
    for g, ims in groups.items():
        path = f"{a.out}/holes_{g}{a.tag}.png"
        stack(ims, path)
        print(path)


def cmd_overview(a):
    h = pd.read_csv(a.census)
    h["kind"] = hole_kind(h)
    os.makedirs(a.out, exist_ok=True)
    with Pool(min(a.workers, len(a.ids))) as p:
        for path in p.map(_overview, [(v, h[h.id == v], a.out) for v in a.ids]):
            print(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("overview")
    o.add_argument("--ids", type=int, nargs="+", required=True)
    o.add_argument("--workers", type=int, default=4)
    o.add_argument("--census", default=CENSUS)
    o.add_argument("--out", default="outputs/viewer/holes")
    g = sub.add_parser("gallery")
    g.add_argument("--ids", type=int, nargs="*")
    g.add_argument("--by", default="kind")
    g.add_argument("--per", type=int, default=4)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--workers", type=int, default=8)
    g.add_argument("--out", default="outputs/viewer/holes")
    g.add_argument("--census", default=CENSUS)
    g.add_argument("--after", type=int, default=0, help="also show topo_close with this radius")
    g.add_argument("--tag", default="")
    a = ap.parse_args()
    cmd_gallery(a) if a.cmd == "gallery" else cmd_overview(a)
