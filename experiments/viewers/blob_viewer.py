"""Look at the blobs that remove_small_components decides about.

Reads the census (experiments/diagnostics/component_census.py) and renders, for the fold-0 reference model's
pre-filter mask (thr 0.3 + watertight):

  overview  one figure per volume: the whole volume in 3D. Blobs >= 20k voxels (kept today) are translucent grey;
            smaller blobs (deleted today) are coloured by what they really are (GT category, legend below).
            Plus a z-slice through the volume centre with the same colours.
            .venv-metric/bin/python -m experiments.viewers.blob_viewer overview --ids 1105906805 --out outputs/viewer/blobs

  gallery   one row per example blob, sampled per category and size band. Columns: 3D crop (the blob in its
            category colour, every other predicted voxel grey, GT sheets magenta wireframe-ish), CT slice through
            the blob with overlays, probability slice, and a text box with its label-free features.
            .venv-metric/bin/python -m experiments.viewers.blob_viewer gallery --per_cat 4 --out outputs/viewer/blobs

Categories (GT-derived, for looking only): true = touches a GT sheet, near = within 3 voxels of one, false = farther,
ignored = >= 99% inside label 2 (the scorer deletes it anyway).
"""
import argparse
import os
from multiprocessing import Pool

import cc3d
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402
from skimage.measure import marching_cubes  # noqa: E402

from vesuv.data import image_path, label_path, load_probability, read_volume  # noqa: E402
from vesuv.postprocess import make_watertight  # noqa: E402

PROB_DIR = "outputs/val/nnref_pred"  # fold-0 reference model only
CENSUS = "outputs/val/component_census.csv"
CAT_COL = {"true": "#2ca02c", "near": "#ff7f0e", "false": "#d62728", "ignored": "#1f77b4"}
CAT_TXT = {"true": "touches a GT sheet", "near": "within 3 vox of GT, no overlap",
           "false": "> 3 vox from any GT sheet", "ignored": ">= 99% in label 2 (scorer deletes it)"}
BIG = 20_000


def blob_kind(df):
    """Label-free kinds seen in the renders (thresholds from the census, PHASE1_POSTPROCESSING_PLAN.md)."""
    k = np.full(len(df), "weak_fragment", object)
    k[(df["p_max"] >= 0.5).to_numpy()] = "confident_interior"
    k[((df["p_max"] >= 0.5) & df["touches_border"]).to_numpy()] = "border_clipped"
    k[((df["size"] <= 100) & (df["p_max"] < 0.4)).to_numpy()] = "flicker_speck"
    return k


def _load(vid):
    prob = load_probability(f"{PROB_DIR}/{vid}.npz")
    gt = read_volume(label_path(vid))
    img = read_volume(image_path(vid))
    mask = make_watertight(prob > 0.3, prob)
    lab = cc3d.connected_components(mask.astype(np.uint8), connectivity=26)
    return prob, gt, img, lab


def _mesh(ax, m, colour, alpha, step=1, offset=(0, 0, 0), scale=1.0):
    if m.sum() < 4:
        z, y, x = np.nonzero(m)
        ax.scatter((x + offset[2]) * scale, (y + offset[1]) * scale, (z + offset[0]) * scale, s=6, color=colour)
        return
    try:
        v, f, _, _ = marching_cubes(np.pad(m, 1).astype(np.float32), 0.5, step_size=step)
    except (ValueError, RuntimeError):
        return
    v = (v - 1 + np.array(offset)) * scale
    mesh = Poly3DCollection(v[f][:, :, ::-1], alpha=alpha, linewidths=0)
    mesh.set_facecolor(colour)
    ax.add_collection3d(mesh)


# ---------------------------------------------------------------- overview

def overview(vid, cen, out):
    prob, gt, img, lab = _load(vid)
    c = cen[cen.id == vid].set_index("comp")
    fig = plt.figure(figsize=(20, 10))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    ds = 2  # 2x downsampling for the big sheets only, to keep the mesh light
    big_ids = c.index[c["size"] >= BIG].to_numpy()
    _mesh(ax, np.isin(lab[::ds, ::ds, ::ds], big_ids), "#999999", 0.05, step=2, scale=ds)
    small = c[c["size"] < BIG]
    for comp, r in small.iterrows():
        lo, hi = _bbox(lab, comp)
        if r["size"] >= 200:
            sl = tuple(slice(max(int(a) - 1, 0), int(b) + 2) for a, b in zip(lo, hi))
            _mesh(ax, lab[sl] == comp, CAT_COL[r["cat"]], 0.9, offset=[s.start for s in sl])
        else:  # too small for a visible mesh: a marker at its centre, area growing with log(size)
            z, y, x = (np.array(lo) + np.array(hi)) / 2
            ax.scatter([x], [y], [z], s=8 + 8 * np.log2(r["size"] + 1), color=CAT_COL[r["cat"]],
                       edgecolors="black", linewidths=0.3, depthshade=False)
    n = lab.shape[0]
    ax.set_xlim(0, n), ax.set_ylim(0, n), ax.set_zlim(0, n)
    ax.set_xlabel("x"), ax.set_ylabel("y"), ax.set_zlabel("z (scroll axis)")
    ax.view_init(elev=25, azim=-60)
    counts = small["cat"].value_counts()
    ax.set_title(f"vol {vid}: grey = {len(big_ids)} blobs >= 20k (kept today); coloured = {len(small)} blobs < 20k "
                 f"(deleted today)", fontsize=10)
    ax.legend(handles=[Patch(color=CAT_COL[k], label=f"{k}: {CAT_TXT[k]} ({counts.get(k, 0)})") for k in CAT_COL],
              loc="upper left", fontsize=8)

    # z-slice through the z with most small-blob voxels
    small_m = np.isin(lab, small.index.to_numpy())
    z = int(np.argmax(small_m.sum((1, 2)))) if small_m.any() else n // 2
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.imshow(img[z], cmap="gray")
    rgba = np.zeros(img[z].shape + (4,))
    rgba[gt[z] == 2] = (0.3, 0.5, 1.0, 0.18)
    rgba[np.isin(lab[z], big_ids)] = (1.0, 0.9, 0.0, 0.35)
    for comp, r in small.iterrows():
        rgba[lab[z] == comp] = to_rgba(CAT_COL[r["cat"]], 0.95)
    ax2.imshow(rgba, interpolation="nearest")
    ax2.contour(gt[z] == 1, levels=[0.5], colors="magenta", linewidths=0.6)
    ax2.set_title(f"z = {z} (slice with most small-blob voxels). yellow = kept blobs, coloured = deleted blobs,\n"
                  f"magenta outline = GT sheet, light blue = not annotated (label 2)", fontsize=10)
    ax2.axis("off")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.9, bottom=0.03, wspace=0.05)
    p = f"{out}/overview_{vid}.png"
    fig.savefig(p, dpi=80)
    plt.close(fig)
    return p


def _bbox(lab, comp):
    idx = np.nonzero(lab == comp)
    return [i.min() for i in idx], [i.max() for i in idx]


# ---------------------------------------------------------------- gallery

def _crop(center, shape, size):
    return tuple(slice(int(np.clip(c - size // 2, 0, max(s - size, 0))), int(np.clip(c - size // 2, 0, max(s - size, 0))) + size)
                 for c, s in zip(center, shape))


def _row(vid, comps, cen, crop=64):
    """Render the rows of one volume (load it once). Returns a list of (key, RGB image)."""
    prob, gt, img, lab = _load(vid)
    c = cen[cen.id == vid].set_index("comp")
    rows = []
    for comp in comps:
        r = c.loc[comp]
        vox = np.argwhere(lab == comp)
        lo, hi = vox.min(0), vox.max(0)
        centre = (lo + hi) // 2
        size = int(np.clip((hi - lo).max() + 24, crop, 128))
        sl = _crop(centre, lab.shape, size)
        off = np.array([s.start for s in sl])
        L, G, I, P = lab[sl], gt[sl], img[sl], prob[sl]
        own = L == comp
        # per axis, the slice that cuts through the most blob voxels (the centroid often misses curved blobs)
        loc = [int(np.argmax(own.sum(tuple(a for a in range(3) if a != ax)))) for ax in range(3)]
        col = CAT_COL[r["cat"]]

        fig = plt.figure(figsize=(27, 5.2))
        # 3D: only a tight box around the blob (margin 10), so the blob is not hidden behind whole sheets
        m = 10
        b = tuple(slice(max(int(l) - o - m, 0), int(h) - o + m + 1) for l, h, o in zip(lo, hi, off))
        ax = fig.add_subplot(1, 6, 1, projection="3d")
        _mesh(ax, (L[b] > 0) & ~own[b], "#999999", 0.18)
        _mesh(ax, G[b] == 1, "#ff00ff", 0.15)
        if own.sum() < 30:
            z, y, x = np.nonzero(own[b])
            ax.scatter(x, y, z, s=80, color=col, edgecolors="black", depthshade=False, zorder=10)
        else:
            _mesh(ax, own[b], col, 0.95)
        ext = [s.stop - s.start for s in b]
        ax.set_xlim(0, ext[2]), ax.set_ylim(0, ext[1]), ax.set_zlim(0, ext[0])
        ax.set_box_aspect(ext[::-1])
        ax.view_init(elev=20, azim=-60)
        ax.set_xticklabels([]), ax.set_yticklabels([]), ax.set_zticklabels([])
        ax.set_xlabel("x"), ax.set_ylabel("y"), ax.set_zlabel("z")
        ax.set_title(f"3D, blob bbox + {m} vox: blob ({r['cat']}),\nother pred grey, GT magenta", fontsize=9)
        for k, (axis, name) in enumerate(((0, "z"), (1, "y"), (2, "x"))):
            ax = fig.add_subplot(1, 6, 2 + k)
            take = lambda a: np.take(a, loc[axis], axis)  # noqa: E731
            ax.imshow(take(I), cmap="gray")
            rgba = np.zeros(take(I).shape + (4,))
            rgba[take(G) == 2] = (0.3, 0.5, 1.0, 0.25)
            rgba[(take(L) > 0) & (take(L) != comp)] = (1.0, 0.9, 0.0, 0.35)
            rgba[take(L) == comp] = to_rgba(col, 0.9)
            ax.imshow(rgba, interpolation="nearest")
            if (take(G) == 1).any():
                ax.contour(take(G) == 1, levels=[0.5], colors="magenta", linewidths=0.8)
            ax.contour(take(P), levels=[0.3], colors="cyan", linewidths=0.5, linestyles="dotted")
            ax.set_title(f"CT {name}={sl[axis].start + loc[axis]}: blob colour, other pred yellow,\n"
                         f"GT magenta, label 2 blue, prob=0.3 cyan dotted", fontsize=8)
            ax.axis("off")
        ax = fig.add_subplot(1, 6, 5)
        pz = P[loc[0]]
        im = ax.imshow(pz, cmap="magma", vmin=0, vmax=1)
        ax.contour(own[loc[0]], levels=[0.5], colors="lime", linewidths=2)
        if (G[loc[0]] == 1).any():
            ax.contour(G[loc[0]] == 1, levels=[0.5], colors="cyan", linewidths=0.6)
        plt.colorbar(im, ax=ax, fraction=0.046)
        ax.set_title(f"model probability z={sl[0].start + loc[0]}\nblob outline lime, GT cyan", fontsize=8)
        ax.axis("off")
        ax = fig.add_subplot(1, 6, 6)
        ax.axis("off")
        txt = (f"vol {vid}  blob {comp}\ncategory: {r['cat']} ({CAT_TXT[r['cat']]})\nkind: {r['kind']}\n\n"
               f"size {int(r['size'])} vox   z-extent {int(r.ext_z)}\n"
               f"prob mean {r.p_mean:.2f}  max {r.p_max:.2f}\n"
               f"prob just outside {r.shell_p:.2f}\n"
               f"planarity {r.planarity:.2f}  flatness {r.flatness:.3f}\n"
               f"|normal_z| {r.normal_z:.2f}  thickness(edt max) {r.edt_max:.1f}\n"
               f"dist to nearest >=20k blob {r.d_big:.1f}\n"
               f"CT brightness / big sheets {r.img_rel:.2f}\n"
               f"touches volume border {bool(r.touches_border)}\n\n"
               f"GT: {100 * r.frac_ign:.0f}% in label 2, {int(r.gt_ovl)} vox on GT\n"
               f"Topo pieces it creates: {int(r.topo_pieces)} ({int(r.topo_pieces_gt)} on GT)")
        ax.text(0, 1, txt, va="top", family="monospace", fontsize=10)
        fig.tight_layout()
        fig.canvas.draw()
        rows.append(((r["cat"], comp, vid), np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
        plt.close(fig)
    return rows


def pick(cen, per_cat, seed=0, by="cat"):
    """Examples per group (GT category or label-free kind), spread over size bands, deleted blobs only.

    Grouping by kind skips blobs in label 2 (they cannot affect the score)."""
    rng = np.random.default_rng(seed)
    small = cen[cen["size"] < BIG]
    if by == "kind":
        small = small[small["cat"] != "ignored"]
    bands = [(0, 100), (100, 1_000), (1_000, 5_000), (5_000, BIG)]
    picks = []
    for cat in sorted(small[by].unique()):
        sub = small[small[by] == cat]
        if by == "kind":  # kinds are already size-specific, so sample plainly
            picks += [r for _, r in sub.sample(min(per_cat, len(sub)), random_state=seed).iterrows()]
            continue
        for k in range(per_cat):
            lo, hi = bands[k % len(bands)]
            b = sub[(sub["size"] >= lo) & (sub["size"] < hi)]
            if len(b):
                picks.append(b.iloc[rng.integers(len(b))])
    return pd.DataFrame(picks)


def cmd_gallery(a, cen):
    sel = pick(cen, a.per_cat, a.seed, a.by) if not a.ids else cen[cen.id.isin(a.ids) & (cen["size"] < BIG)]
    jobs = [(vid, g.comp.tolist(), cen) for vid, g in sel.groupby("id")]
    with Pool(a.workers) as p:
        rows = [r for rs in p.starmap(_row, jobs) for r in rs]
    group = {(r.id, r.comp): r[a.by] for _, r in sel.iterrows()}
    for cat in sorted(set(group.values())):
        imgs = [im for (_, comp, vid), im in rows if group[(vid, comp)] == cat]
        if imgs:
            w = max(i.shape[1] for i in imgs)
            stack = np.concatenate([np.pad(i, ((0, 0), (0, w - i.shape[1]), (0, 0)), constant_values=255) for i in imgs])
            plt.imsave(f"{a.out}/gallery_{cat}.png", stack)
            print(f"{a.out}/gallery_{cat}.png ({len(imgs)} blobs)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("overview")
    o.add_argument("--ids", type=int, nargs="+", required=True)
    g = sub.add_parser("gallery")
    g.add_argument("--per_cat", type=int, default=4)
    g.add_argument("--ids", type=int, nargs="*", help="instead of sampling: every deleted blob of these volumes")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--by", choices=("cat", "kind"), default="cat", help="group by GT category or label-free kind")
    for s in (o, g):
        s.add_argument("--out", default="outputs/viewer/blobs")
        s.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cen = pd.read_csv(CENSUS)
    cen["kind"] = blob_kind(cen)
    if a.cmd == "overview":
        with Pool(a.workers) as p:
            print(p.starmap(overview, [(v, cen, a.out) for v in a.ids]))
    else:
        cmd_gallery(a, cen)
