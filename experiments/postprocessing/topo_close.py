"""Topological hole closing (our implementation of the 3D hole-closing idea of Aktouf, Bertrand & Perroton,
DGCI 1996 / Pattern Recognition Letters 2002, ordered by the model probability instead of a distance map).

Digital topology with the scorer's convention: foreground 6-connected, background 26-connected.
For a voxel x and its 3x3x3 neighbourhood (Bertrand & Malandain 1994):
  T6(x)  = number of 6-connected foreground components in the 18-neighbourhood that touch x by a face
  T26(x) = number of 26-connected background components in the 26-neighbourhood
  x is *simple* (adding or removing it changes no Betti number) iff T6 == 1 and T26 == 1.

Per scorer tile (the 2x2x2 tiling is public; everything outside the tile counts as background):
  1. grow: for `radius` rounds, add the face-neighbours of the mask with p >= p_low, highest p first, but only if
     T6 == 1 at the moment of adding (the voxel attaches to exactly one local piece, so it can never bridge two pieces
     or two arms of one piece, i.e. never create a piece-merge or a new loop). This closes holes up to ~2*radius wide.
  2. peel: remove the added voxels again, lowest p first, as long as they are simple. Removing simple voxels never
     changes topology, so the holes stay closed, but everything not needed to close one goes away. What is left is a
     ~1-voxel membrane across each closed hole, placed where the model probability is highest.
  3. optionally fill enclosed cavities (binary_fill_holes) left by step 1.

    .venv-metric/bin/python -m experiments.postprocessing.topo_close --ids 1230055797

The winning setting (radius 5, p_low 0.05, per tile, cavity fill) is now in the pipeline as vesuv/topology.py
(bit-identical output on 6 volumes); this file keeps the research variants (global guard, hull, whole volume).
"""
import numba as nb
import numpy as np
from scipy import ndimage as ndi

from experiments.diagnostics.fast_betti import octant_slices

_OFF = np.array([(dz, dy, dx) for dz in (-1, 0, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                 if (dz, dy, dx) != (0, 0, 0)], np.int64)                      # 26 neighbour offsets
_L1 = np.abs(_OFF).sum(1)
_IS6 = _L1 == 1                                                                # face neighbours of x
_IN18 = _L1 <= 2                                                               # 18-neighbourhood
_D = np.abs(_OFF[:, None, :] - _OFF[None, :, :])
_ADJ6 = (_D.sum(2) == 1)                                                       # 6-adjacent pairs inside N26
_ADJ26 = (_D.max(2) == 1)                                                      # 26-adjacent pairs inside N26


@nb.njit(cache=True)
def _count(use, adj, seed_only):
    """Components of the nodes with use[i] (BFS over adj); if seed_only, count only those containing a seed node."""
    seen = np.zeros(26, np.bool_)
    stack = np.empty(26, np.int64)
    n = 0
    for s in range(26):
        if not use[s] or seen[s]:
            continue
        seen[s] = True
        top = 0
        stack[0] = s
        top = 1
        has_seed = seed_only[s]
        while top:
            top -= 1
            i = stack[top]
            for j in range(26):
                if adj[i, j] and use[j] and not seen[j]:
                    seen[j] = True
                    has_seed = has_seed or seed_only[j]
                    stack[top] = j
                    top += 1
        if has_seed:
            n += 1
    return n


@nb.njit(cache=True)
def _tnums(a, z, y, x, off, is6, in18, adj6, adj26):
    """(T6, T26) of voxel (z, y, x) in the padded boolean volume a (the voxel's own value is ignored)."""
    fg6 = np.zeros(26, np.bool_)
    bg = np.zeros(26, np.bool_)
    for i in range(26):
        v = a[z + off[i, 0], y + off[i, 1], x + off[i, 2]]
        fg6[i] = v and in18[i]
        bg[i] = not v
    t6 = _count(fg6, adj6, is6)
    allseed = np.ones(26, np.bool_)
    t26 = _count(bg, adj26, allseed)
    return t6, t26


@nb.njit(cache=True)
def _grow(a, cand, off, is6, in18, adj6, adj26):
    """Add candidates (sorted, highest p first) that have a face neighbour in a and T6 == 1. Returns #added."""
    added = 0
    for k in range(cand.shape[0]):
        z, y, x = cand[k, 0], cand[k, 1], cand[k, 2]
        if a[z, y, x]:
            continue
        face = False
        for i in range(26):
            if is6[i] and a[z + off[i, 0], y + off[i, 1], x + off[i, 2]]:
                face = True
                break
        if not face:
            continue
        t6, _ = _tnums(a, z, y, x, off, is6, in18, adj6, adj26)
        if t6 == 1:
            a[z, y, x] = True
            added += 1
    return added


@nb.njit(cache=True)
def _grow_global(a, lab, cand, off, is6):
    """Meet-in-the-middle growth: add a candidate (sorted, highest p first) if it has a face neighbour in a and all its
    foreground 26-neighbours carry the same component label. It may close a loop of one piece (where two growth
    fronts of the same sheet meet, T6 = 2) but can never join two different pieces. Returns #added."""
    added = 0
    for k in range(cand.shape[0]):
        z, y, x = cand[k, 0], cand[k, 1], cand[k, 2]
        if a[z, y, x]:
            continue
        face = False
        lbl = 0
        ok = True
        for i in range(26):
            zz, yy, xx = z + off[i, 0], y + off[i, 1], x + off[i, 2]
            if a[zz, yy, xx]:
                if is6[i]:
                    face = True
                if lbl == 0:
                    lbl = lab[zz, yy, xx]
                elif lab[zz, yy, xx] != lbl:
                    ok = False
                    break
        if face and ok:
            a[z, y, x] = True
            lab[z, y, x] = lbl
            added += 1
    return added


@nb.njit(cache=True)
def _peel(a, cand, off, is6, in18, adj6, adj26):
    """Remove candidates (sorted, lowest p first) that are simple; repeat until nothing changes. Returns #removed."""
    removed = 0
    changed = True
    while changed:
        changed = False
        for k in range(cand.shape[0]):
            z, y, x = cand[k, 0], cand[k, 1], cand[k, 2]
            if not a[z, y, x]:
                continue
            t6, t26 = _tnums(a, z, y, x, off, is6, in18, adj6, adj26)
            if t6 == 1 and t26 == 1:
                a[z, y, x] = False
                removed += 1
                changed = True
    return removed


def _sorted(coords, p, descending):
    o = np.argsort(-p if descending else p, kind="stable")
    return np.ascontiguousarray(coords[o])


def close_tile(m, prob, radius=1, p_low=0.0, guard="local"):
    """Hole closing on one tile (m, prob: same shape). Outside the tile is background.

    guard="local": add only voxels with T6 == 1 (zipper; cannot close a hole whose two fronts meet in the middle).
    guard="global": add voxels whose foreground 26-neighbours all belong to one 26-component (closes such holes too).
    """
    import cc3d
    a = np.pad(m.astype(bool), 1)
    pp = np.pad(prob.astype(np.float32), 1, constant_values=-1.0)
    orig = a.copy()
    inner = np.zeros_like(a)
    inner[1:-1, 1:-1, 1:-1] = True
    args = (_OFF, _IS6, _IN18, _ADJ6, _ADJ26)
    lab = cc3d.connected_components(a.astype(np.uint8), connectivity=26).astype(np.int64) if guard == "global" else None
    for _ in range(radius):
        shell = ndi.binary_dilation(a, ndi.generate_binary_structure(3, 1)) & ~a & inner & (pp >= p_low)
        c = np.argwhere(shell)
        if len(c):
            c = _sorted(c, pp[shell], True)
            if guard == "global":
                _grow_global(a, lab, c, _OFF, _IS6)
            else:
                _grow(a, c, *args)
    c = np.argwhere(a & ~orig)
    if len(c):
        _peel(a, _sorted(c, pp[a & ~orig], False), *args)
    return a[1:-1, 1:-1, 1:-1]


def hull_tile(m, prob, radius=3, p_low=0.0):
    """Aktouf-style: start from a hull (the mask grown by `radius`, each new voxel given to its nearest 26-component,
    voxels that two components claim equally dropped so sheets are never bridged), then peel simple voxels of the
    hull, lowest probability first, until none is left. The holes the hull filled stay filled."""
    import cc3d
    lab = cc3d.connected_components(m.astype(np.uint8), connectivity=26)
    dist, idx = ndi.distance_transform_edt(lab == 0, return_indices=True)
    near = lab[tuple(idx)]
    # second-nearest component test: dilate every other component's territory by 1 and look for contacts
    st = np.ones((3, 3, 3), bool)
    contested = (ndi.maximum_filter(near, footprint=st) != ndi.minimum_filter(near, footprint=st)) & (lab == 0)
    hull = m | ((dist <= radius) & ~contested & (prob >= p_low))
    a = np.pad(hull, 1)
    pp = np.pad(prob.astype(np.float32), 1, constant_values=-1.0)
    orig = np.pad(m.astype(bool), 1)
    # a hull voxel that touches no original voxel through faces would be its own piece; keep only hull parts 6-connected
    hl = cc3d.connected_components(a.astype(np.uint8), connectivity=6)
    a &= np.isin(hl, np.unique(hl[orig]))
    c = np.argwhere(a & ~orig)
    if len(c):
        # lowest p first; ties (p >= 1 rare) broken by larger distance to the mask first
        d = np.pad(dist, 1)[a & ~orig]
        order = np.lexsort((-d, pp[a & ~orig]))
        _peel(a, np.ascontiguousarray(c[order]), _OFF, _IS6, _IN18, _ADJ6, _ADJ26)
    return a[1:-1, 1:-1, 1:-1]


def hull_close(mask, prob, radius=3, p_low=0.0, fill_cavities=True):
    out = mask.astype(bool).copy()
    for sl in octant_slices(mask.shape):
        out[sl] = hull_tile(mask[sl], prob[sl], radius, p_low)
    if fill_cavities:
        out = ndi.binary_fill_holes(out)
    return out


def topo_close(mask, prob, radius=1, p_low=0.0, fill_cavities=True, guard="local", tiles=True,
               keep_cavities=False):
    """Close holes per scorer tile (or on the whole volume if not tiles); returns a superset of `mask`.

    fill_cavities: fill enclosed bubbles afterwards (growing creates some). keep_cavities: but keep the bubbles the
    input mask already had (the model's own prediction), only fill the ones closing created.
    """
    out = mask.astype(bool).copy()
    for sl in (octant_slices(mask.shape) if tiles else [(slice(None),) * 3]):
        out[sl] = close_tile(mask[sl], prob[sl], radius, p_low, guard)
    if fill_cavities:
        filled = ndi.binary_fill_holes(out)
        if keep_cavities:
            filled &= ~(ndi.binary_fill_holes(mask) & ~mask)
        out = filled
    return out


if __name__ == "__main__":
    import argparse
    import time

    from experiments.postprocessing.hole_eval import PRED, hole_stats
    from vesuv.data import label_path, load_probability, read_volume
    from vesuv.pipeline import probability_to_mask

    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", type=int, nargs="+", default=[1230055797])
    ap.add_argument("--radius", type=int, default=1)
    ap.add_argument("--p_low", type=float, default=0.0)
    a = ap.parse_args()
    for vid in a.ids:
        prob = load_probability(PRED.format(vid))
        gt = read_volume(label_path(vid))
        base = probability_to_mask(prob, hole_radius=0)
        t0 = time.time()
        m = topo_close(base, prob, a.radius, a.p_low)
        print(vid, f"{time.time() - t0:.1f}s", "base", hole_stats(base, gt), "\n   closed", hole_stats(m, gt, base))
