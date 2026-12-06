"""Post-processing steps for binary sheet predictions.

plug_edge_diagonals is our own implementation of the idea in the 1st-place write-up
(make predictions 6-connected / "watertight"; https://www.kaggle.com/competitions/
vesuvius-challenge-surface-detection/writeups/1st-place-solution-for-the-vesuvius-challenge-su).
"""
import numpy as np

_PLANES = ((0, 1), (0, 2), (1, 2))


def edge_diagonal_contacts(a, planes=_PLANES):
    """Boolean mask of fg voxels p that touch another fg voxel q only across an edge.

    p and q differ by one step in two axes, and both voxels "in between" (sharing a face with
    p and with q) are background, so p and q are 26- but not 6-connected through that edge.
    Corner-only contacts (all three axes differ) are not included.
    """
    out = np.zeros_like(a, dtype=bool)
    for ax1, ax2 in planes:
        for sgn in (1, -1):
            sh, e1, e2 = [0, 0, 0], [0, 0, 0], [0, 0, 0]
            sh[ax1], sh[ax2], e1[ax1], e2[ax2] = 1, sgn, 1, sgn
            q = np.roll(a, [-s for s in sh], (0, 1, 2))
            b1 = np.roll(a, [-s for s in e1], (0, 1, 2))
            b2 = np.roll(a, [-s for s in e2], (0, 1, 2))
            out |= a & q & ~b1 & ~b2
    return out


def plug_edge_diagonals(a, prob, iters=5):
    """Add one in-between voxel (higher model probability) for every edge-only contact."""
    a = a.astype(bool).copy()
    for _ in range(iters):
        added = 0
        for ax1, ax2 in _PLANES:
            for sgn in (1, -1):
                sh, e1, e2 = [0, 0, 0], [0, 0, 0], [0, 0, 0]
                sh[ax1], sh[ax2], e1[ax1], e2[ax2] = 1, sgn, 1, sgn
                q = np.roll(a, [-s for s in sh], (0, 1, 2))
                b1 = np.roll(a, [-s for s in e1], (0, 1, 2))
                b2 = np.roll(a, [-s for s in e2], (0, 1, 2))
                bad = a & q & ~b1 & ~b2
                if not bad.any():
                    continue
                p1 = np.roll(prob, [-s for s in e1], (0, 1, 2))
                p2 = np.roll(prob, [-s for s in e2], (0, 1, 2))
                a |= np.roll(bad & (p1 >= p2), e1, (0, 1, 2))
                a |= np.roll(bad & (p1 < p2), e2, (0, 1, 2))
                added += int(bad.sum())
        if not added:
            break
    return a


def _sh(x, off):
    """Value of x at position (i + off) for every i (np.roll with wrap; borders are label 2 anyway)."""
    return np.roll(x, [-o for o in off], (0, 1, 2))


def plug_corner_diagonals(a, prob, iters=5):
    """Face-connect pairs of fg voxels that touch only at a corner (differ in all three axes).

    For p at i and q at i + (1, sy, sx) there are 6 face paths of two intermediate voxels
    (one per axis order). If none is already fully foreground, add the path with the highest
    summed model probability.
    """
    from itertools import permutations
    a = a.astype(bool).copy()
    for _ in range(iters):
        added = 0
        for sy in (1, -1):
            for sx in (1, -1):
                d = (1, sy, sx)
                q = _sh(a, d)
                paths = []
                for order in permutations(range(3)):
                    s1 = [0, 0, 0]
                    s1[order[0]] = d[order[0]]
                    s2 = list(s1)
                    s2[order[1]] = d[order[1]]
                    paths.append((tuple(s1), tuple(s2)))
                connected = np.zeros_like(a)
                for s1, s2 in paths:
                    connected |= _sh(a, s1) & _sh(a, s2)
                bad = a & q & ~connected
                if not bad.any():
                    continue
                scores = np.stack([_sh(prob, s1) + _sh(prob, s2) for s1, s2 in paths])
                best = scores.argmax(0)
                for k, (s1, s2) in enumerate(paths):
                    sel = bad & (best == k)
                    a |= np.roll(sel, s1, (0, 1, 2))
                    a |= np.roll(sel, s2, (0, 1, 2))
                added += int(bad.sum())
        if not added:
            break
    return a


def make_watertight(a, prob, iters=5):
    """Alternate edge and corner plugging until every 26-contact is also face-connected."""
    a = a.astype(bool)
    for _ in range(iters):
        before = int(a.sum())
        a = plug_corner_diagonals(plug_edge_diagonals(a, prob), prob)
        if int(a.sum()) == before:
            break
    return a


def is_watertight(a):
    """True if no fg pair touches only across an edge or a corner."""
    return not edge_diagonal_contacts(a).any() and not (a != plug_corner_diagonals(a, np.zeros(a.shape, np.float32), 1)).any()


def _close_edt(m, r):
    """Binary closing with a Euclidean ball of radius r, via distance transforms (fast for r >= 2)."""
    from scipy import ndimage as ndi
    dil = ndi.distance_transform_edt(~m) <= r
    return ndi.distance_transform_edt(dil) > r


def close_per_sheet(a, r=3):
    """Closing applied to each 26-connected component separately (1st-place step 1).

    Closing each sheet on its own cannot fuse two different sheets; a global closing could.
    """
    import cc3d
    a = a.astype(bool)
    lab, n = cc3d.connected_components(a.astype(np.uint8), connectivity=26, return_N=True)
    out = a.copy()
    pad = r + 2
    for i, bb in enumerate(cc3d.statistics(lab)["bounding_boxes"][1:], start=1):
        sl = tuple(slice(max(s.start - pad, 0), min(s.stop + pad, dim)) for s, dim in zip(bb, a.shape))
        out[sl] |= _close_edt(lab[sl] == i, r)
    return out


def fill_cavities(a):
    """scipy binary_fill_holes: fill background fully enclosed in 3D (1st-place step 4)."""
    from scipy import ndimage as ndi
    return ndi.binary_fill_holes(a)


def ridge_surface(prob, thr=0.3, sigma=1.0, return_normals=False):
    """Centre surface of the predicted sheets: voxels where the (smoothed) probability is a local
    maximum along the local sheet normal (eigenvector of the most negative Hessian eigenvalue).

    Only voxels with prob > thr are considered. Returns a boolean mask (and the normals if asked).
    """
    from scipy import ndimage as ndi
    ps = ndi.gaussian_filter(prob.astype(np.float32), sigma)
    cand = np.argwhere(prob > thr)
    g = np.gradient(ps)
    H = np.empty((len(cand), 3, 3), np.float32)
    idx = tuple(cand.T)
    for i in range(3):
        gi = np.gradient(g[i])
        for j in range(i, 3):
            H[:, i, j] = H[:, j, i] = gi[j][idx]
    del g
    w, v = np.linalg.eigh(H)
    n = v[:, :, 0]  # eigenvector of the smallest (most negative) eigenvalue = across the sheet
    centre = ps[idx]
    plus = ndi.map_coordinates(ps, (cand + n).T, order=1, mode="nearest")
    minus = ndi.map_coordinates(ps, (cand - n).T, order=1, mode="nearest")
    keep = (centre >= plus) & (centre >= minus) & (w[:, 0] < 0)
    ridge = np.zeros(prob.shape, bool)
    ridge[tuple(cand[keep].T)] = True
    if return_normals:
        return ridge, cand[keep], n[keep]
    return ridge


def render_from_ridge(prob, thr=0.3, radius=1.0, sigma=1.0):
    """Idea #2 (ours): redraw sheets at a fixed thickness around their probability ridge.

    radius 1.0 -> 6-neighbourhood ball (~3 voxels thick, the label thickness).
    """
    from scipy import ndimage as ndi
    ridge = ridge_surface(prob, thr, sigma)
    return ndi.distance_transform_edt(~ridge) <= radius


def persistence_fill(prob, thr=0.3, delta=0.05, max_fill=2000, return_stats=False):
    """Idea #1 (ours): fill only the *weak* holes of the mask prob > thr.

    Persistent homology of the superlevel filtration of `prob` (cripser, V-construction, i.e. the
    same face connectivity as the scorer) gives every hole (dim-1 feature) a birth and a death level.
    A hole that exists at `thr` but dies once the threshold is lowered by at most `delta` is one
    the model almost filled. We fill it by adding the connected region of voxels with
    thr - delta < prob <= thr that contains its death voxel: a local threshold drop that leaves the
    rest of the volume untouched.

    Safety: a region is only added if it is small (<= max_fill voxels) and touches a single sheet
    (one 26-connected component of the mask), so it cannot bridge two sheets.
    """
    import cc3d
    import cripser
    from scipy import ndimage as ndi
    m = prob > thr
    ph = cripser.computePH((1.0 - prob).astype(np.float64), maxdim=1)
    lvl = 1.0 - thr
    holes = ph[(ph[:, 0] == 1) & (ph[:, 1] <= lvl) & (ph[:, 2] > lvl) & (ph[:, 2] <= lvl + delta)]
    band = (prob <= thr) & (prob > thr - delta)
    blab = cc3d.connected_components(band.astype(np.uint8), connectivity=6)
    mlab = cc3d.connected_components(m.astype(np.uint8), connectivity=26)
    death = holes[:, 6:9].astype(int)
    ids = np.unique(blab[tuple(death.T)]) if len(death) else np.array([], int)
    ids = ids[ids > 0]
    sizes = np.bincount(blab.ravel())
    out = m.copy()
    n_ok = 0
    if len(ids):
        stats = cc3d.statistics(blab)
        for i in ids:
            if sizes[i] > max_fill:
                continue
            bb = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in stats["bounding_boxes"][i])
            reg = blab[bb] == i
            touch = np.unique(mlab[bb][ndi.binary_dilation(reg, np.ones((3, 3, 3), bool)) & ~reg])
            if len(touch[touch > 0]) == 1:
                out[bb] |= reg
                n_ok += 1
    if return_stats:
        return out, dict(weak_holes=len(holes), regions=len(ids), filled=n_ok)
    return out
