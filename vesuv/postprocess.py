"""Post-processing building blocks used by the final pipeline (see pipeline.py).

Why "watertight" matters (agent-context/PROJECT_LOG.md, "Where the score is lost"):
the scorer's topology term (Betti matching) treats foreground as 6-connected, i.e. two voxels are only
connected if they share a face. Thin, slanted predicted sheets often form "staircases" whose steps touch
only across an edge or a corner. For the scorer such a sheet is many separate pieces, and every
diagonal-only joint opens a 1-voxel tunnel that counts as a hole. Adding the missing in-between voxels
makes each sheet face-connected while adding < 0.1% voxels (no measurable change to SurfaceDice/VOI).

2D picture (# = sheet):           after plugging (+ = added):
    . . #                             . + #
    . # .        3 pieces ->          + # .        1 piece
    # . .                             # . .

The idea comes from the 1st-place write-up (2x2x2 "6-connected watertight" lookup table):
https://www.kaggle.com/competitions/vesuvius-challenge-surface-detection/writeups/1st-place-solution-for-the-vesuvius-challenge-su
The implementation below is ours (their code was not used).

Implementation note: everything is vectorised with whole-volume shifts. `_shift(a, d)[i]` is `a[i + d]`, so
`a & _shift(a, d)` marks every voxel i whose neighbour at offset d is also foreground. np.roll wraps around the
volume edges; that is harmless here because the scorer ignores the outer 3-voxel shell (label 2).
"""
from itertools import permutations

import cc3d
import numpy as np
from scipy import ndimage as ndi

# The three axis pairs that span the planes in which an edge-diagonal step can lie: (z,y), (z,x), (y,x).
_PLANES = ((0, 1), (0, 2), (1, 2))


def _shift(x: np.ndarray, offset) -> np.ndarray:
    """Array whose value at i is x[i + offset] (wraps around the edges, see module docstring)."""
    return np.roll(x, [-o for o in offset], (0, 1, 2))


def remove_small_components(mask: np.ndarray, min_voxels: int) -> np.ndarray:
    """Drop 26-connected components with fewer than min_voxels voxels.

    26-connectivity (faces, edges and corners) so that a sheet that is still a staircase is treated as
    one component and not dropped piece by piece.
    """
    return cc3d.dust(mask.astype(np.uint8), threshold=min_voxels, connectivity=26).astype(bool)


def filter_components(mask: np.ndarray, prob: np.ndarray, min_voxels: int = 20_000, rescue_min_voxels: int = 500,
                      min_edge_contrast: float = 0.4) -> np.ndarray:
    """Keep 26-connected components >= min_voxels, plus smaller ones (>= rescue_min_voxels) with a sharp edge.

    Edge contrast = mean probability inside the component minus the mean probability of its 1-voxel outer shell
    (26-neighbours that are background; each shell voxel belongs to the nearest component). Real sheets cut off by
    the volume border are small but confident with a sharp edge (contrast ~0.5-0.8); specks and ghost smears between
    sheets sit in a probability haze (contrast < 0.4). On the 79 val volumes (fold-0 model, with hole closing after)
    this kept 32 extra blobs in the scored region, 27 of them labelled sheets, and scored +0.0008 over size-only
    (agent-context/PHASE1_POSTPROCESSING_PLAN.md section 0).
    """
    mask = mask.astype(bool)
    lab, n = cc3d.connected_components(mask.astype(np.uint8), connectivity=26, return_N=True)
    if n == 0:
        return mask
    size = np.bincount(lab.ravel(), minlength=n + 1)
    keep = size >= min_voxels
    cand = (size >= rescue_min_voxels) & ~keep
    cand[0] = keep[0] = False
    if cand.any():
        inside = np.bincount(lab.ravel(), weights=prob.ravel(), minlength=n + 1) / np.maximum(size, 1)
        shell = ndi.binary_dilation(mask, ndi.generate_binary_structure(3, 3)) & ~mask
        idx = ndi.distance_transform_edt(~mask, return_distances=False, return_indices=True)
        owner = lab[tuple(ix[shell] for ix in idx)]
        del idx
        shell_p = np.bincount(owner, weights=prob[shell], minlength=n + 1) / np.maximum(
            np.bincount(owner, minlength=n + 1), 1)
        keep |= cand & (inside - shell_p >= min_edge_contrast)
    keep[0] = False
    return keep[lab]


def remove_tile_slivers(mask: np.ndarray, max_voxels: int = 10) -> np.ndarray:
    """Inside each of the scorer's 2x2x2 tiles, delete 6-connected pieces of <= max_voxels touching an internal cut plane.

    The Topo term counts pieces per tile (the tiling is fixed and public: halves along each axis). Where one of our
    sheets crosses a cut plane by a voxel or two, the scorer counts that bit as a separate, unmatched piece.
    +0.0004 on the 79 val volumes (PHASE1_POSTPROCESSING_PLAN.md section 0).
    """
    from .topology import _tile_slices
    out = mask.astype(bool).copy()
    for sl in _tile_slices(out.shape):
        sub = out[sl]
        lab, n = cc3d.connected_components(sub.astype(np.uint8), connectivity=6, return_N=True)
        if not n:
            continue
        size = np.bincount(lab.ravel(), minlength=n + 1)
        plane = np.zeros(sub.shape, bool)
        for ax, s in enumerate(sl):
            face = [slice(None)] * 3
            if s.start > 0:
                face[ax] = 0
                plane[tuple(face)] = True
            if s.stop < out.shape[ax]:
                face[ax] = -1
                plane[tuple(face)] = True
        drop = (np.bincount(lab[plane], minlength=n + 1) > 0) & (size <= max_voxels)
        drop[0] = False
        sub[drop[lab]] = False
    return out


def edge_diagonal_contacts(mask: np.ndarray, planes=_PLANES) -> np.ndarray:
    """Foreground voxels p that touch another foreground voxel q only across an edge.

    q = p + d with d one step in two axes (e.g. (0, 1, 1)); the two voxels in between, p + e1 and p + e2
    (e.g. (0, 1, 0) and (0, 0, 1)), share a face with both p and q. If both are background, p and q are
    connected for 26- but not for 6-connectivity. Used for diagnostics/renders; the plug below repairs them.
    """
    out = np.zeros_like(mask, dtype=bool)
    for ax1, ax2 in planes:
        for sgn in (1, -1):  # both diagonals of the plane: (+1, +1) and (+1, -1)
            d, e1, e2 = [0, 0, 0], [0, 0, 0], [0, 0, 0]
            d[ax1], d[ax2], e1[ax1], e2[ax2] = 1, sgn, 1, sgn
            out |= mask & _shift(mask, d) & ~_shift(mask, e1) & ~_shift(mask, e2)
    return out


def plug_edge_diagonals(mask: np.ndarray, prob: np.ndarray, iters: int = 5) -> np.ndarray:
    """For every edge-only contact, add one of the two in-between voxels: the one the model rated higher.

    Using the probability keeps the plug on the side where the papyrus most likely is. Repeated because
    plugging can create new edge-only contacts with other neighbours; it converges in a few passes.
    """
    a = mask.astype(bool).copy()
    for _ in range(iters):
        added = 0
        for ax1, ax2 in _PLANES:
            for sgn in (1, -1):
                d, e1, e2 = [0, 0, 0], [0, 0, 0], [0, 0, 0]
                d[ax1], d[ax2], e1[ax1], e2[ax2] = 1, sgn, 1, sgn
                bad = a & _shift(a, d) & ~_shift(a, e1) & ~_shift(a, e2)  # marked at p (the first voxel of the pair)
                if not bad.any():
                    continue
                use_e1 = _shift(prob, e1) >= _shift(prob, e2)
                # np.roll(m, e) moves a mark from p to p + e, i.e. onto the in-between voxel to switch on.
                a |= np.roll(bad & use_e1, e1, (0, 1, 2))
                a |= np.roll(bad & ~use_e1, e2, (0, 1, 2))
                added += int(bad.sum())
        if not added:
            break
    return a


def plug_corner_diagonals(mask: np.ndarray, prob: np.ndarray, iters: int = 5) -> np.ndarray:
    """Face-connect voxel pairs that touch only at a corner (q = p + (1, ±1, ±1)).

    Going from p to q through faces takes three unit steps, one per axis, in any order: 6 orders, each
    passing through 2 intermediate voxels. If none of these 6 paths is already fully foreground, the pair is
    a corner-only contact; we add the path with the highest summed model probability.
    (On our validation data corner contacts were rare: +0.0004 on top of the edge plug.)
    """
    a = mask.astype(bool).copy()
    for _ in range(iters):
        added = 0
        for sy in (1, -1):
            for sx in (1, -1):  # 4 corner directions; the other 4 are the same pairs seen from q
                d = (1, sy, sx)
                paths = []
                for order in permutations(range(3)):
                    s1 = [0, 0, 0]
                    s1[order[0]] = d[order[0]]   # first intermediate voxel: one step along the first axis
                    s2 = list(s1)
                    s2[order[1]] = d[order[1]]   # second: plus one step along the second axis
                    paths.append((tuple(s1), tuple(s2)))
                connected = np.zeros_like(a)
                for s1, s2 in paths:
                    connected |= _shift(a, s1) & _shift(a, s2)
                bad = a & _shift(a, d) & ~connected
                if not bad.any():
                    continue
                best = np.stack([_shift(prob, s1) + _shift(prob, s2) for s1, s2 in paths]).argmax(0)
                for k, (s1, s2) in enumerate(paths):
                    sel = bad & (best == k)
                    a |= np.roll(sel, s1, (0, 1, 2))
                    a |= np.roll(sel, s2, (0, 1, 2))
                added += int(bad.sum())
        if not added:
            break
    return a


def make_watertight(mask: np.ndarray, prob: np.ndarray, iters: int = 5) -> np.ndarray:
    """Alternate edge and corner plugging until every 26-contact is also a face (6-) contact.

    The two can create work for each other (a corner path may introduce an edge-only contact), hence the
    outer loop; it stops as soon as a pass adds nothing.
    """
    a = mask.astype(bool)
    for _ in range(iters):
        before = int(a.sum())
        a = plug_corner_diagonals(plug_edge_diagonals(a, prob), prob)
        if int(a.sum()) == before:
            break
    return a
