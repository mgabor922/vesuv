"""Post-processing building blocks used by the final pipeline (see pipeline.py).

Making predictions "watertight" (6-connected) follows the idea in the 1st-place write-up
(https://www.kaggle.com/competitions/vesuvius-challenge-surface-detection/writeups/1st-place-solution-for-the-vesuvius-challenge-su);
the implementation is ours. Why it matters: the scorer's topology term uses face (6-) connectivity, so
sheets that touch only across edges or corners count as many pieces and open 1-voxel tunnels.
"""
from itertools import permutations

import cc3d
import numpy as np

_PLANES = ((0, 1), (0, 2), (1, 2))


def _shift(x: np.ndarray, offset) -> np.ndarray:
    """Value of x at position (i + offset) for every i (wraps; volume borders are ignored by the scorer)."""
    return np.roll(x, [-o for o in offset], (0, 1, 2))


def remove_small_components(mask: np.ndarray, min_voxels: int) -> np.ndarray:
    """Drop 26-connected components with fewer than min_voxels voxels."""
    return cc3d.dust(mask.astype(np.uint8), threshold=min_voxels, connectivity=26).astype(bool)


def edge_diagonal_contacts(mask: np.ndarray, planes=_PLANES) -> np.ndarray:
    """Foreground voxels that touch another foreground voxel only across an edge.

    p and q differ by one step in two axes and both voxels in between are background, so p and q are
    26- but not 6-connected through that edge.
    """
    out = np.zeros_like(mask, dtype=bool)
    for ax1, ax2 in planes:
        for sgn in (1, -1):
            d, e1, e2 = [0, 0, 0], [0, 0, 0], [0, 0, 0]
            d[ax1], d[ax2], e1[ax1], e2[ax2] = 1, sgn, 1, sgn
            out |= mask & _shift(mask, d) & ~_shift(mask, e1) & ~_shift(mask, e2)
    return out


def plug_edge_diagonals(mask: np.ndarray, prob: np.ndarray, iters: int = 5) -> np.ndarray:
    """For every edge-only contact add the in-between voxel with the higher model probability."""
    a = mask.astype(bool).copy()
    for _ in range(iters):
        added = 0
        for ax1, ax2 in _PLANES:
            for sgn in (1, -1):
                d, e1, e2 = [0, 0, 0], [0, 0, 0], [0, 0, 0]
                d[ax1], d[ax2], e1[ax1], e2[ax2] = 1, sgn, 1, sgn
                bad = a & _shift(a, d) & ~_shift(a, e1) & ~_shift(a, e2)
                if not bad.any():
                    continue
                use_e1 = _shift(prob, e1) >= _shift(prob, e2)
                a |= np.roll(bad & use_e1, e1, (0, 1, 2))
                a |= np.roll(bad & ~use_e1, e2, (0, 1, 2))
                added += int(bad.sum())
        if not added:
            break
    return a


def plug_corner_diagonals(mask: np.ndarray, prob: np.ndarray, iters: int = 5) -> np.ndarray:
    """Face-connect voxel pairs that touch only at a corner (differ in all three axes).

    There are 6 two-voxel face paths between them (one per axis order). If none is already foreground,
    add the path with the highest summed model probability.
    """
    a = mask.astype(bool).copy()
    for _ in range(iters):
        added = 0
        for sy in (1, -1):
            for sx in (1, -1):
                d = (1, sy, sx)
                paths = []
                for order in permutations(range(3)):
                    s1 = [0, 0, 0]
                    s1[order[0]] = d[order[0]]
                    s2 = list(s1)
                    s2[order[1]] = d[order[1]]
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
    """Alternate edge and corner plugging until every 26-contact is also a face (6-) contact."""
    a = mask.astype(bool)
    for _ in range(iters):
        before = int(a.sum())
        a = plug_corner_diagonals(plug_edge_diagonals(a, prob), prob)
        if int(a.sum()) == before:
            break
    return a
