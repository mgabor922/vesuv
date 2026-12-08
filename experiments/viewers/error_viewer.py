"""Find and render prediction errors (specks, merges/bridges, splits, holes) as 3D crops.

Two subcommands (run with .venv-metric, which has the official Betti-matching module):

  find    Locate errors in validation predictions and save a fixed list of crops.
          .venv-metric/bin/python -m experiments.viewers.error_viewer find --prob_dir outputs/val/nnref_pred \
              --out outputs/viewer/cases.json --per_type 6

  render  Draw every case: GT plus one column per prediction variant. Top row is a 3D view
          (each connected component in its own colour, components computed on the whole
          volume, so one colour across two sheets = merge). Bottom row is the CT slice
          through the crop centre with contours.
          .venv-metric/bin/python -m experiments.viewers.error_viewer render --cases outputs/viewer/cases.json \
              --variant raw=outputs/val/nnref_pred:thr=0.5 \
              --variant cc1000=outputs/val/nnref_pred:thr=0.5,min_cc=1000 --out outputs/viewer/raw_vs_cc

Predictions inside label-2 (ignored) voxels are removed before analysis and rendering,
exactly as the scorer does.
"""
import argparse
import json
import os
from multiprocessing import Pool

import cc3d
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import tifffile  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402
from skimage.measure import marching_cubes  # noqa: E402

LBL_DIR = "data/raw/train_labels"
IMG_DIR = "data/raw/train_images"
CROP = 80


# ---------------------------------------------------------------- predictions

def load_prob(prob_dir, vid):
    return np.load(f"{prob_dir}/{vid}.npz")["probabilities"][1]


def make_pred(prob, gt, thr=0.5, min_cc=0, postprocess=None):
    """Binarise, optionally post-process, then apply the scorer's ignore mask."""
    pr = (prob > thr).astype(np.uint8)
    if min_cc:
        pr = cc3d.dust(pr, threshold=int(min_cc), connectivity=26, in_place=True)
    if postprocess is not None:
        pr = postprocess(pr, prob).astype(np.uint8)
    pr[gt == 2] = 0
    return pr


def parse_variant(spec):
    name, rest = spec.split("=", 1)
    prob_dir, _, opts = rest.partition(":")
    kw = {}
    for kv in filter(None, opts.split(",")):
        k, v = kv.split("=")
        kw[k] = float(v)
    return name, prob_dir, kw


# ---------------------------------------------------------------- error finding

def _cluster_centres(mask, min_size=1):
    lab, n = cc3d.connected_components(mask.astype(np.uint8), connectivity=26, return_N=True)
    if n == 0:
        return []
    stats = cc3d.statistics(lab)
    out = [(int(stats["voxel_counts"][i]), np.round(stats["centroids"][i]).astype(int).tolist())
           for i in range(1, n + 1) if stats["voxel_counts"][i] >= min_size]
    return sorted(out, reverse=True)


def _label_boundary(assign, region):
    """Voxels in `region` whose 6-neighbour (also in region) has a different `assign` label."""
    b = np.zeros(region.shape, bool)
    for ax in range(3):
        a0 = [slice(None)] * 3
        a1 = [slice(None)] * 3
        a0[ax], a1[ax] = slice(None, -1), slice(1, None)
        diff = (assign[tuple(a0)] != assign[tuple(a1)]) & region[tuple(a0)] & region[tuple(a1)]
        b[tuple(a0)] |= diff
        b[tuple(a1)] |= diff
    return b


def _topo_unmatched(pr, gt_bin):
    """Unmatched Betti features from the scorer's own matcher, in global coordinates.

    Mirrors topometrics.leaderboard: inputs inverted (FG=0) and tiled into 2x2x2 octants.
    Returns {dim: (pred_extra_coords, gt_missed_coords)}.
    """
    from topometrics.leaderboard import _octant_slices
    from topometrics.toposcore import bm
    tp, tg = (~pr.astype(bool)).astype(np.uint8), (~gt_bin).astype(np.uint8)
    out = {k: ([], []) for k in (0, 1, 2)}
    for sl in _octant_slices(tp.shape, (2, 2, 2)):
        off = np.array([s.start for s in sl])
        r = bm.compute_matching(tp[sl], tg[sl])
        for k in (0, 1, 2):
            for src, dst in ((r.input1_unmatched_birth_coordinates, out[k][0]),
                             (r.input2_unmatched_birth_coordinates, out[k][1])):
                if k < len(src) and len(src[k]):
                    dst.extend((np.asarray(src[k]) + off).tolist())
    return out


def find_errors(vid, prob_dir, thr=0.5):
    gt = tifffile.imread(f"{LBL_DIR}/{vid}.tif")
    pr = make_pred(load_prob(prob_dir, vid), gt, thr).astype(bool)
    g = gt == 1
    gl = cc3d.connected_components(g.astype(np.uint8), connectivity=26)
    pl = cc3d.connected_components(pr.astype(np.uint8), connectivity=26)
    errs = []

    # specks: predicted components overlapping no GT sheet
    overl = np.unique(pl[pr & g])
    speck = pr & ~np.isin(pl, overl)
    for size, c in _cluster_centres(speck)[:5]:
        errs.append(dict(type="speck", size=size, center=c))

    # merges: predicted components touching >=2 GT sheets; bridge = where nearest-GT label flips
    pairs = np.unique(np.stack([pl[pr & g], gl[pr & g]]), axis=1)
    merged = [p for p in np.unique(pairs[0]) if (pairs[0] == p).sum() >= 2]
    if merged:
        idx = ndi.distance_transform_edt(gl == 0, return_distances=False, return_indices=True)
        near_gt = gl[tuple(idx)]
        region = np.isin(pl, merged)
        for size, c in _cluster_centres(_label_boundary(near_gt, region))[:5]:
            errs.append(dict(type="merge", size=size, center=c))

    # splits: GT sheets covered by >=2 predicted components; break = where nearest-pred label flips
    split = [q for q in np.unique(pairs[1]) if (pairs[1] == q).sum() >= 2]
    if split:
        idx = ndi.distance_transform_edt(pl == 0, return_distances=False, return_indices=True)
        near_pr = pl[tuple(idx)]
        region = np.isin(gl, split)
        for size, c in _cluster_centres(_label_boundary(near_pr, region))[:5]:
            errs.append(dict(type="split", size=size, center=c))

    # holes/tunnels and cavities from the scorer's Betti matching
    tu = _topo_unmatched(pr, g)
    for c in tu[1][0][:5]:
        errs.append(dict(type="hole", size=0, center=[int(x) for x in c]))
    for c in tu[2][0][:3]:
        errs.append(dict(type="cavity", size=0, center=[int(x) for x in c]))
    for e in errs:
        e["id"] = int(vid)
    return errs


def cmd_find(a):
    vids = json.load(open("configs/splits.json"))["val"]
    if a.n_vols:
        vids = sorted(np.random.default_rng(0).choice(vids, a.n_vols, replace=False).tolist())
    with Pool(a.workers) as p:
        allerr = [e for es in p.starmap(find_errors, [(v, a.prob_dir, a.thr) for v in vids]) for e in es]
    rng = np.random.default_rng(0)
    cases = []
    for t in ("merge", "split", "speck", "hole", "cavity"):
        cand = [e for e in allerr if e["type"] == t]
        if t in ("merge", "split", "speck"):
            cand.sort(key=lambda e: -e["size"])  # most severe first
        else:
            rng.shuffle(cand)
        used = set()
        for e in cand:  # at most one case per volume per type
            if e["id"] in used:
                continue
            used.add(e["id"])
            cases.append(e)
            if len(used) >= a.per_type:
                break
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(cases, open(a.out, "w"), indent=1)
    from collections import Counter
    print("errors found:", dict(Counter(e["type"] for e in allerr)))
    print("cases saved:", dict(Counter(e["type"] for e in cases)), "->", a.out)


# ---------------------------------------------------------------- rendering

def _crop_slices(center, shape, size=CROP):
    sl = []
    for c, n in zip(center, shape):
        s = int(np.clip(c - size // 2, 0, max(n - size, 0)))
        sl.append(slice(s, s + size))
    return tuple(sl)


# High-contrast palette; consecutive entries differ strongly so adjacent sheets never look alike.
PALETTE = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4",
           "#f032e6", "#9a6324", "#469990", "#800000", "#808000", "#000075"]
EXTRA = ["#ffe119", "#bfef45", "#fabed4", "#dcbeff", "#aaffc3", "#ffd8b1"]  # split pieces
SPECK = "#000000"


def _sheet_normal(mask):
    """Dominant unsigned normal (z, y, x) of the sheets in a crop (structure tensor)."""
    s = ndi.gaussian_filter(mask.astype(np.float32), 1.5)
    g = np.stack(np.gradient(s), -1).reshape(-1, 3)
    g = g[np.linalg.norm(g, axis=1) > 1e-3]
    if len(g) < 10:
        return np.array([0.0, 1.0, 0.0])
    w, v = np.linalg.eigh(g.T @ g)
    return v[:, -1]


def _gt_colours(gl_crop, normal):
    """GT component label -> colour, ordered by centroid position along the sheet normal."""
    labs = [l for l in np.unique(gl_crop) if l]
    pos = {l: float(np.mean(np.argwhere(gl_crop == l) @ normal)) for l in labs}
    return {l: PALETTE[i % len(PALETTE)] for i, l in enumerate(sorted(labs, key=pos.get))}


def _view_angles(normal, tilt=20.0):
    """matplotlib (elev, azim) looking along the sheets: perpendicular to the normal, slightly tilted."""
    nz, ny, nx = normal
    t = np.array([-ny, nx])  # in-plane horizontal tangent (x, y components)
    if np.linalg.norm(t) < 1e-3:
        t = np.array([1.0, 0.0])
    azim = np.degrees(np.arctan2(t[1], t[0])) + tilt
    return tilt, azim


def _draw3d(ax, lab_crop, colours, title, view, marker=None):
    for l in np.unique(lab_crop):
        if l == 0:
            continue
        m = np.pad(lab_crop == l, 1)
        col = colours.get(l, SPECK)
        if m.sum() < 8:
            ax.scatter(*np.nonzero(m)[::-1], s=4, color=col)
            continue
        try:
            v, f, _, _ = marching_cubes(m.astype(np.float32), 0.5, step_size=2)
        except (ValueError, RuntimeError):
            continue
        mesh = Poly3DCollection(v[f][:, :, ::-1], alpha=0.8, linewidths=0)  # (x,y,z) for plotting
        mesh.set_facecolor(col)
        ax.add_collection3d(mesh)
    n = lab_crop.shape[0] + 2
    ax.set_xlim(0, n), ax.set_ylim(0, n), ax.set_zlim(0, n)
    ax.set_xlabel("x"), ax.set_ylabel("y"), ax.set_zlabel("z")
    ax.view_init(elev=view[0], azim=view[1])
    if marker is not None:
        ax.scatter([marker[2] + 1], [marker[1] + 1], [marker[0] + 1], s=150, c="red", marker="x",
                   linewidths=3)
    ax.set_title(title, fontsize=9)


def render_case(case, variants, out_dir, k):
    vid = case["id"]
    gt = tifffile.imread(f"{LBL_DIR}/{vid}.tif")
    img = tifffile.imread(f"{IMG_DIR}/{vid}.tif")
    sl = _crop_slices(case["center"], gt.shape)
    local = [c - s.start for c, s in zip(case["center"], sl)]
    gl = cc3d.connected_components((gt == 1).astype(np.uint8), connectivity=26)
    cols = [("GT", gl, None)]
    for name, prob_dir, kw in variants:
        pr = make_pred(load_prob(prob_dir, vid), gt, **kw)
        pl, n = cc3d.connected_components(pr, connectivity=26, return_N=True)
        # Recolour predicted components so they match the GT column: each takes the colour of
        # the GT sheet it overlaps most. Extra pieces of an already-claimed GT sheet (splits) get
        # a new colour, and components touching no GT sheet get -1 (black). A merge therefore
        # shows as one colour across two GT sheets, and a split as two colours on one GT sheet.
        both = (pl > 0) & (gl > 0)
        mapping = np.full(n + 1, -1, np.int64)
        mapping[0] = 0
        if both.any():
            pairs, cnt = np.unique(np.stack([pl[both], gl[both]]), axis=1, return_counts=True)
            best = {}
            for p, g_, c in sorted(zip(pairs[0], pairs[1], cnt), key=lambda t: -t[2]):
                best.setdefault(p, (g_, c))
            claimed = set()
            for p, (g_, c) in sorted(best.items(), key=lambda t: -t[1][1]):
                mapping[p] = g_ if g_ not in claimed else 10_000 + p
                claimed.add(g_)
        cols.append((name, mapping[pl], n))
    from matplotlib.colors import to_rgba
    gl_crop = gl[sl]
    normal = _sheet_normal(gl_crop > 0)
    view = _view_angles(normal)
    gt_col = _gt_colours(gl_crop, normal)
    fig = plt.figure(figsize=(5.5 * len(cols), 11))
    z = local[0]
    for i, (name, lab, n) in enumerate(cols):
        crop = lab[sl]
        colours = dict(gt_col)
        extra = sorted(l for l in np.unique(crop) if l >= 10_000)
        colours.update({l: EXTRA[j % len(EXTRA)] for j, l in enumerate(extra)})
        colours[-1] = SPECK
        for l in np.unique(crop):
            if 0 < l < 10_000 and l not in colours:  # GT sheet that lies just outside the crop
                colours[l] = "#a9a9a9"
        n_spk = int((np.unique(crop) == -1).sum())
        title = (f"{name}" + (f": {n} components in whole volume" if n is not None else "") +
                 (f"\nin crop: {len(extra)} extra split pieces (yellow/pastel), "
                  f"{'specks present (black)' if n_spk else 'no specks'}" if n is not None else ""))
        _draw3d(fig.add_subplot(2, len(cols), i + 1, projection="3d"), crop, colours, title, view, local)
        ax = fig.add_subplot(2, len(cols), len(cols) + i + 1)
        ax.imshow(img[sl][z], cmap="gray")
        rgba = np.zeros(crop[z].shape + (4,))
        rgba[gt[sl][z] == 2] = (0.2, 0.4, 1.0, 0.25)
        for l in np.unique(crop[z]):
            if l:
                rgba[crop[z] == l] = to_rgba(colours.get(l, SPECK), 0.6)
        ax.imshow(rgba, interpolation="nearest")
        ax.scatter([local[2]], [local[1]], s=100, c="red", marker="x", linewidths=2.5)
        ax.set_title(f"CT z-slice {sl[0].start + z}, filled = sheets, light blue = ignored", fontsize=9)
        ax.axis("off")
    fig.suptitle(f"{case['type'].upper()}  vol {vid}  error at zyx={case['center']} (red x)  crop {CROP}^3\n"
                 f"GT sheets coloured in order along the sheet normal. Each predicted piece takes the colour of "
                 f"the GT sheet it overlaps most.\nMERGE = one colour spanning two GT sheets, SPLIT = extra "
                 f"yellow/pastel piece, black = piece touching no GT sheet.", fontsize=10)
    fig.tight_layout()
    p = f"{out_dir}/{k:02d}_{case['type']}_{vid}.png"
    fig.savefig(p, dpi=70)
    plt.close(fig)
    return p


def cmd_render(a):
    cases = json.load(open(a.cases))
    variants = [parse_variant(v) for v in a.variant]
    os.makedirs(a.out, exist_ok=True)
    with Pool(a.workers) as p:
        paths = p.starmap(render_case, [(c, variants, a.out, k) for k, c in enumerate(cases)])
    print(f"wrote {len(paths)} images to {a.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("find")
    f.add_argument("--prob_dir", default="outputs/val/nnref_pred")
    f.add_argument("--thr", type=float, default=0.5)
    f.add_argument("--out", default="outputs/viewer/cases.json")
    f.add_argument("--per_type", type=int, default=3)
    f.add_argument("--n_vols", type=int, default=10, help="random subset of val volumes (0 = all)")
    f.add_argument("--workers", type=int, default=4)
    r = sub.add_parser("render")
    r.add_argument("--cases", default="outputs/viewer/cases.json")
    r.add_argument("--variant", action="append", required=True,
                   help="name=prob_dir:thr=0.5,min_cc=1000 (repeatable; one column each)")
    r.add_argument("--out", required=True)
    r.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    {"find": cmd_find, "render": cmd_render}[a.cmd](a)
