"""Census of the blobs that remove_small_components decides about.

For every 26-connected component of the pipeline mask *before* the size filter (thr 0.3 + watertight), write one
row of features to outputs/val/component_census.csv. Label-free features are the candidates for a filter; the
GT-derived columns (prefixed `gt_` / `ign_`) are only for describing and evaluating, never for a method.

    .venv-metric/bin/python -m experiments.diagnostics.component_census [--split val] [--workers 14]

Categories (column `cat`, from GT, see agent-context/PHASE1_POSTPROCESSING_PLAN.md):
    ignored   >= 99% of the blob lies in label 2: the scorer deletes it anyway, the filter is irrelevant
    true      its annotated part overlaps GT sheet voxels (a real, labelled sheet or a fragment of one)
    near      no GT overlap, but within 3 voxels of GT (a sliver beside a labelled sheet)
    false     annotated part is > 3 voxels from any GT sheet (false positive or unlabelled real sheet)
"""
import argparse
from multiprocessing import Pool

import cc3d
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from vesuv.data import image_path, label_path, load_probability, load_split, read_volume
from vesuv.postprocess import make_watertight

# Always the fold-0 reference model: it never saw the val volumes. The fold-`all` model trained on them.
PROB_DIR = "outputs/val/nnref_pred"
THR, BIG = 0.3, 20_000


def _octants(shape):
    """The scorer's 2x2x2 tiling (topometrics.leaderboard._octant_slices with splits (2, 2, 2))."""
    halves = [((0, n // 2), (n // 2, n)) for n in shape]
    return [tuple(slice(*h[i]) for h, i in zip(halves, idx)) for idx in np.ndindex(2, 2, 2)]


def _per_label(lab, n, values):
    return np.bincount(lab.ravel(), weights=values.ravel(), minlength=n + 1)[1:]


def census(vid, thr=THR):
    prob = load_probability(f"{PROB_DIR}/{vid}.npz")
    gt = read_volume(label_path(vid))
    img = read_volume(image_path(vid)).astype(np.float32)
    mask = make_watertight(prob > thr, prob)
    lab, n = cc3d.connected_components(mask.astype(np.uint8), connectivity=26, return_N=True)
    if n == 0:
        return []
    size = np.bincount(lab.ravel(), minlength=n + 1)[1:].astype(np.int64)
    fg = lab > 0
    lf = lab[fg]
    S = lambda v: np.bincount(lf, weights=v, minlength=n + 1)[1:]  # noqa: E731

    p = prob[fg]
    zyx = np.nonzero(fg)
    c = [a.astype(np.float64) for a in zyx]
    # shape: PCA of voxel coordinates per blob from first and second moments
    m1 = np.stack([S(a) for a in c], 1) / size[:, None]
    cov = np.empty((n, 3, 3))
    for i in range(3):
        for j in range(i, 3):
            cov[:, i, j] = cov[:, j, i] = S(c[i] * c[j]) / size - m1[:, i] * m1[:, j]
    ev, evec = np.linalg.eigh(cov)  # ascending
    ev = np.clip(ev, 1e-6, None)
    normal = evec[:, :, 0]  # direction of least spread (sheet normal for a flat blob)

    # thickness: distance to background inside the mask (1 = surface voxel)
    edt = ndi.distance_transform_edt(mask)[fg]
    # context: distance to the nearest big blob, image brightness
    big_ids = np.flatnonzero(size >= BIG) + 1
    big = np.isin(lab, big_ids)
    d_big = ndi.distance_transform_edt(~big) if big.any() else np.full(mask.shape, 999.0)
    img_big = float(img[big].mean()) if big.any() else float(img[fg].mean())

    # the probability field just outside each blob (1-voxel shell): how sharply it drops at the edge
    shell = ndi.binary_dilation(mask, ndi.generate_binary_structure(3, 3)) & ~mask
    _, near_idx = ndi.distance_transform_edt(~mask, return_indices=True)
    shell_lab = lab[tuple(ix[shell] for ix in near_idx)]
    shell_p = np.bincount(shell_lab, weights=prob[shell], minlength=n + 1)[1:] / np.maximum(
        np.bincount(shell_lab, minlength=n + 1)[1:], 1)

    border = np.zeros(mask.shape, bool)
    border[:4], border[-4:], border[:, :4], border[:, -4:], border[:, :, :4], border[:, :, -4:] = (True,) * 6

    # ---- GT-derived descriptors (evaluation only)
    ann = gt != 2
    g = gt == 1
    d_gt = ndi.distance_transform_edt(~g) if g.any() else np.full(mask.shape, 999.0)
    gl = cc3d.connected_components(g.astype(np.uint8), connectivity=26)
    n_ann = S(ann[fg].astype(float))
    gt_ovl = S(g[fg].astype(float))
    min_d_gt_ann = ndi.minimum(np.where(ann, d_gt, 999.0), lab, np.arange(1, n + 1))
    n_gt_sheets = np.array([len(np.unique(gl[(lab == i) & g])) for i in range(1, n + 1)]) if g.any() else np.zeros(n)

    # pieces the Topo term will count for this blob: 6-connected pieces of (blob & annotated) per octant tile
    topo_pieces = np.zeros(n, int)
    topo_pieces_gt = np.zeros(n, int)
    for sl in _octants(mask.shape):
        sub = mask[sl] & ann[sl]
        l6, k = cc3d.connected_components(sub.astype(np.uint8), connectivity=6, return_N=True)
        if not k:
            continue
        parent = np.zeros(k + 1, int)
        parent[l6[sub]] = lab[sl][sub]
        topo_pieces += np.bincount(parent[1:], minlength=n + 1)[1:]
        hit = np.bincount(l6[sub & g[sl]], minlength=k + 1)[1:] > 0
        topo_pieces_gt += np.bincount(parent[1:][hit], minlength=n + 1)[1:]

    frac_ign = 1 - n_ann / size
    cat = np.where(frac_ign >= 0.99, "ignored",
                   np.where(gt_ovl > 0, "true", np.where(min_d_gt_ann <= 3, "near", "false")))
    return pd.DataFrame(dict(
        id=vid, comp=np.arange(1, n + 1), size=size, removed_by_20k=size < BIG,
        p_mean=S(p) / size, p_max=ndi.maximum(prob, lab, np.arange(1, n + 1)),
        p_hi=S((p > 0.7).astype(float)) / size, shell_p=shell_p,
        ext_z=ndi.maximum(zyx[0], lab[fg], np.arange(1, n + 1)) - ndi.minimum(zyx[0], lab[fg], np.arange(1, n + 1)) + 1,
        pca_l1=ev[:, 2], pca_l2=ev[:, 1], pca_l3=ev[:, 0],
        planarity=(ev[:, 1] - ev[:, 0]) / ev[:, 2], flatness=ev[:, 0] / ev[:, 1],
        normal_z=np.abs(normal[:, 0]),
        edt_mean=S(edt) / size, edt_max=ndi.maximum(edt, lf, np.arange(1, n + 1)),
        frac_surface=S((edt <= 1).astype(float)) / size,
        d_big=ndi.minimum(d_big, lab, np.arange(1, n + 1)),
        img_mean=S(img[fg]) / size, img_rel=S(img[fg]) / size / img_big,
        touches_border=_per_label(lab, n, border.astype(float)) > 0,
        frac_ign=frac_ign, gt_ovl=gt_ovl, gt_ovl_frac=gt_ovl / np.maximum(n_ann, 1),
        gt_min_dist=min_d_gt_ann, gt_n_sheets=n_gt_sheets,
        topo_pieces=topo_pieces, topo_pieces_gt=topo_pieces_gt, cat=cat,
    )).to_dict("records")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", default="outputs/val/component_census.csv")
    a = ap.parse_args()
    with Pool(a.workers) as pool:
        df = pd.DataFrame([r for rs in pool.map(census, load_split(a.split)) for r in rs])
    df.to_csv(a.out, index=False)
    print(f"{len(df)} components from {df.id.nunique()} volumes -> {a.out}")
