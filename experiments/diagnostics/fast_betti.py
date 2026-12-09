"""Fast Betti numbers as the scorer counts them (seconds per volume instead of ~1 min of Betti matching).

The scorer (topometrics.leaderboard) inverts the mask (foreground = 0) and runs Betti matching on a
sublevel filtration of a cubical complex whose vertices are the voxels (V-construction). The foreground
complex at level 0 therefore has:
  vertices = foreground voxels, edges = 6-adjacent foreground pairs, squares = 2x2 foreground squares,
  cubes = 2x2x2 foreground cubes.
Per tile (the 8 octants of `_octant_slices`):
  b0 = 6-connected foreground components                      (pieces)
  b2 = 26-connected background components not touching the tile boundary   (cavities)
  b1 = b0 + b2 - chi, chi = V - E + F - C                     (holes / tunnels)
The scorer's predicted counts are these Betti numbers summed over the tiles (every predicted feature is
born at level 0 and counted, matched or not), so this reproduces `holes_pred` etc. without matching.
Exception: per tile the scorer does not count the one component that never dies (the essential H0 class),
so its pieces = sum over tiles of max(b0 - 1, 0). Validated identical on 8 volumes x (pred, GT).

    .venv-metric/bin/python -m experiments.diagnostics.fast_betti        # validation against the scorer
"""
import cc3d
import numpy as np


def _axis_cuts(n, parts=2):
    base, extra = divmod(n, parts)
    cuts, start = [], 0
    for i in range(parts):
        end = start + base + (1 if i < extra else 0)
        cuts.append((start, end))
        start = end
    return cuts


def octant_slices(shape):
    """Same tiling as topometrics.leaderboard._octant_slices(shape, (2, 2, 2))."""
    return [(slice(*z), slice(*y), slice(*x))
            for z in _axis_cuts(shape[0]) for y in _axis_cuts(shape[1]) for x in _axis_cuts(shape[2])]


def euler_6(m: np.ndarray) -> int:
    """Euler characteristic of the V-construction cubical complex of a boolean volume."""
    m = m.astype(bool)
    v = int(m.sum())
    e = int((m[1:] & m[:-1]).sum() + (m[:, 1:] & m[:, :-1]).sum() + (m[:, :, 1:] & m[:, :, :-1]).sum())
    yz = m[1:, 1:] & m[:-1, 1:] & m[1:, :-1] & m[:-1, :-1]
    zx = m[1:, :, 1:] & m[:-1, :, 1:] & m[1:, :, :-1] & m[:-1, :, :-1]
    yx = m[:, 1:, 1:] & m[:, :-1, 1:] & m[:, 1:, :-1] & m[:, :-1, :-1]
    f = int(yz.sum() + zx.sum() + yx.sum())
    c = int((yz[:, :, 1:] & yz[:, :, :-1]).sum())
    return v - e + f - c


def enclosed_background(m: np.ndarray) -> int:
    """Number of 26-connected background components that do not touch the array boundary."""
    lab, n = cc3d.connected_components((~m).astype(np.uint8), connectivity=26, return_N=True)
    if n == 0:
        return 0
    border = np.zeros(n + 1, bool)
    for sl in ((0,), (-1,)):
        border[lab[sl[0]]] = True
        border[lab[:, sl[0]]] = True
        border[lab[:, :, sl[0]]] = True
    border[0] = True
    return int((~border).sum())


def betti(m: np.ndarray) -> tuple[int, int, int]:
    """(b0, b1, b2) of one boolean block, 6-connected foreground."""
    m = m.astype(bool)
    b0 = int(cc3d.connected_components(m.astype(np.uint8), connectivity=6, return_N=True)[1])
    b2 = enclosed_background(m)
    return b0, b0 + b2 - euler_6(m), b2


def betti_tiles(mask: np.ndarray, label: np.ndarray | None = None, per_tile: bool = False):
    """Betti numbers summed over the scorer's 8 tiles. With `label`, first apply the ignore cut (label == 2 -> 0).

    Returns the scorer's (pieces, holes, cavities), or the list of 8 per-tile (b0, b1, b2) if per_tile.
    """
    m = mask.astype(bool)
    if label is not None:
        m = m & (label != 2)
    tiles = [betti(m[sl]) for sl in octant_slices(m.shape)]
    if per_tile:
        return tiles
    return (sum(max(t[0] - 1, 0) for t in tiles), sum(t[1] for t in tiles), sum(t[2] for t in tiles))


def _validate(vid):
    import topometrics.leaderboard as L
    from vesuv.data import label_path, load_probability, read_volume
    from vesuv.pipeline import probability_to_mask
    import time
    gt = read_volume(label_path(vid))
    base = probability_to_mask(load_probability(f"outputs/val/nnref_pred/{vid}.npz"), hole_radius=0)
    out = []
    for name, m in (("pred", base), ("gt", gt == 1)):
        t0 = time.time()
        fast = betti_tiles(m, gt)
        t1 = time.time()
        r = L.compute_leaderboard_score(predictions=m.astype(np.uint8), labels=gt, dims=(0, 1, 2),
                                        spacing=(1.0, 1.0, 1.0), surface_tolerance=2.0, voi_connectivity=26,
                                        voi_transform="one_over_one_plus", voi_alpha=0.3,
                                        combine_weights=(0.3, 0.35, 0.35), fg_threshold=None, ignore_label=2)
        c = r.topo.counts_by_dim
        idx = 1 if name == "pred" else 2
        out.append(dict(id=vid, mask=name, fast=fast, scorer=tuple(c[k][idx] for k in range(3)),
                        fast_s=round(t1 - t0, 2)))
    return out


if __name__ == "__main__":
    from multiprocessing import Pool
    vids = [1845578058, 567464717, 633046981, 11460685, 3146430389, 602831951, 1128635125, 2517705156]
    with Pool(8) as p:
        res = [r for rr in p.map(_validate, vids) for r in rr]
    ok = 0
    for r in res:
        same = r["fast"] == r["scorer"]
        ok += same
        print(r, "OK" if same else "MISMATCH")
    print(f"{ok}/{len(res)} identical")
