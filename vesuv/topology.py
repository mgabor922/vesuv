"""Topological hole closing: seal the holes (tunnels) in the predicted sheets with a thin membrane.

Why: the Topo term counts holes per scorer tile, and our sheets are full of pinholes where the probability dips just under
the threshold (median 371 holes per volume before the ignore cut, 12 per volume in GT). A 6-connected dilation closes
them but thickens every sheet (SurfaceDice -0.04). This closes each hole with the fewest voxels instead, and adds no
voxel that could join two separate pieces. Measured on the 79 val volumes (fold-0 model, official metric):
0.6108 -> 0.6164; holes 267 -> 88 per volume as scored (727 -> 10 in the full mask); SurfaceDice/VOI unchanged; +0.16%
voxels. Details: agent-context/PHASE1_HOLES_PLAN.md.

Method (ours, after the 3D hole-closing algorithm of Aktouf, Bertrand & Perroton, Pattern Recognition Letters 2002,
ordered by the model probability instead of a distance map). Digital topology with the scorer's convention: foreground
6-connected, background 26-connected. For a voxel x (Bertrand & Malandain 1994):
  T6(x)  = number of 6-connected foreground components in its 18-neighbourhood that touch x by a face,
  T26(x) = number of 26-connected background components in its 26-neighbourhood;
  x is *simple* (adding/removing it changes no Betti number) iff T6 == 1 and T26 == 1.
Per scorer tile (the 2x2x2 tiling of the metric; outside the tile counts as background):
  1. grow `radius` layers into voxels with p >= p_low, highest p first, adding a voxel only if T6 == 1 at that moment:
     it attaches to exactly one local piece, so it can neither join two pieces nor create a new loop;
  2. peel the added voxels again, lowest p first, while they are simple: topology is kept (holes stay closed) and
     everything not needed for that is removed, leaving ~1-voxel membranes where the model was most confident;
  3. fill enclosed cavities (growing creates bubbles; GT has none in all 79 val volumes).
"""
import numba as nb
import numpy as np
from scipy import ndimage as ndi

_OFF = np.array([(dz, dy, dx) for dz in (-1, 0, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                 if (dz, dy, dx) != (0, 0, 0)], np.int64)                      # the 26 neighbour offsets
_L1 = np.abs(_OFF).sum(1)
_IS6 = _L1 == 1                                                                # face neighbours
_IN18 = _L1 <= 2                                                               # 18-neighbourhood
_D = np.abs(_OFF[:, None, :] - _OFF[None, :, :])
_ADJ6 = _D.sum(2) == 1                                                         # 6-adjacent pairs inside N26
_ADJ26 = _D.max(2) == 1                                                        # 26-adjacent pairs inside N26
_FACE6 = ndi.generate_binary_structure(3, 1)


@nb.njit(nogil=True)
def _components(use, adj, seed):
    """Connected components of the neighbourhood nodes with use[i] (over adj) that contain a seed node."""
    seen = np.zeros(26, np.bool_)
    stack = np.empty(26, np.int64)
    n = 0
    for s in range(26):
        if not use[s] or seen[s]:
            continue
        seen[s] = True
        stack[0] = s
        top = 1
        has_seed = seed[s]
        while top:
            top -= 1
            i = stack[top]
            for j in range(26):
                if adj[i, j] and use[j] and not seen[j]:
                    seen[j] = True
                    has_seed = has_seed or seed[j]
                    stack[top] = j
                    top += 1
        if has_seed:
            n += 1
    return n


@nb.njit(nogil=True)
def _t_numbers(a, z, y, x, off, is6, in18, adj6, adj26):
    """(T6, T26) of voxel (z, y, x) in the padded boolean volume a (the voxel's own value is ignored)."""
    fg = np.zeros(26, np.bool_)
    bg = np.zeros(26, np.bool_)
    for i in range(26):
        v = a[z + off[i, 0], y + off[i, 1], x + off[i, 2]]
        fg[i] = v and in18[i]
        bg[i] = not v
    return _components(fg, adj6, is6), _components(bg, adj26, np.ones(26, np.bool_))


@nb.njit(nogil=True)
def _grow(a, cand, off, is6, in18, adj6, adj26):
    """Add candidates (highest p first) that touch a by a face and have T6 == 1."""
    for k in range(cand.shape[0]):
        z, y, x = cand[k, 0], cand[k, 1], cand[k, 2]
        if a[z, y, x]:
            continue
        face = False
        for i in range(26):
            if is6[i] and a[z + off[i, 0], y + off[i, 1], x + off[i, 2]]:
                face = True
                break
        if face and _t_numbers(a, z, y, x, off, is6, in18, adj6, adj26)[0] == 1:
            a[z, y, x] = True


@nb.njit(nogil=True)
def _peel(a, cand, off, is6, in18, adj6, adj26):
    """Remove candidates (lowest p first) while they are simple; repeat until nothing changes."""
    changed = True
    while changed:
        changed = False
        for k in range(cand.shape[0]):
            z, y, x = cand[k, 0], cand[k, 1], cand[k, 2]
            if not a[z, y, x]:
                continue
            t6, t26 = _t_numbers(a, z, y, x, off, is6, in18, adj6, adj26)
            if t6 == 1 and t26 == 1:
                a[z, y, x] = False
                changed = True


def _by_prob(coords, p, descending):
    order = np.argsort(-p if descending else p, kind="stable")
    return np.ascontiguousarray(coords[order])


def _close_block(mask, prob, radius, p_low):
    """Grow + peel on one block; everything outside the block counts as background."""
    a = np.pad(mask.astype(bool), 1)
    pp = np.pad(prob.astype(np.float32), 1, constant_values=-1.0)  # padding never qualifies as a candidate
    orig = a.copy()
    tables = (_OFF, _IS6, _IN18, _ADJ6, _ADJ26)
    for _ in range(radius):
        shell = ndi.binary_dilation(a, _FACE6) & ~a & (pp >= p_low)
        if shell.any():
            _grow(a, _by_prob(np.argwhere(shell), pp[shell], True), *tables)
    added = a & ~orig
    if added.any():
        _peel(a, _by_prob(np.argwhere(added), pp[added], False), *tables)
    return a[1:-1, 1:-1, 1:-1]


def _tile_slices(shape):
    """The metric's 2x2x2 tiles (topometrics.leaderboard._octant_slices with splits (2, 2, 2))."""
    cuts = []
    for n in shape:
        h = n - n // 2  # the first half gets the extra voxel, as in _axis_cuts
        cuts.append(((0, h), (h, n)))
    return [(slice(*z), slice(*y), slice(*x)) for z in cuts[0] for y in cuts[1] for x in cuts[2]]


def close_holes(mask: np.ndarray, prob: np.ndarray, radius: int = 5, p_low: float = 0.05) -> np.ndarray:
    """Seal the holes of `mask` (per scorer tile) with the fewest, most probable voxels; returns a superset of mask.

    radius: how far (in voxels) a hole's rim may grow to close it (holes up to ~2*radius wide).
    p_low: voxels the model rates below this are never added (no membranes across gaps it calls empty).
    """
    out = mask.astype(bool).copy()
    for sl in _tile_slices(mask.shape):
        out[sl] = _close_block(mask[sl], prob[sl], radius, p_low)
    return ndi.binary_fill_holes(out)
