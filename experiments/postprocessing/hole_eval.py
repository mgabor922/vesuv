"""Shared evaluation for the holes track: full official score with all Betti counts (incl. cavities),
analytical Topo recomputation from counts, and cheap label-free hole statistics.

`score_full` is `vesuv.metric.score_volume` plus the cavity counts (dim 2) that score_volume does not return.
"""
import numpy as np

from experiments.diagnostics.fast_betti import betti_tiles

PRED = "outputs/val/nnref_pred/{}.npz"  # fold-0 reference model only


def _report(mask, gt):
    import topometrics.leaderboard as L
    return L.compute_leaderboard_score(
        predictions=mask.astype(np.uint8), labels=gt, dims=(0, 1, 2), spacing=(1.0, 1.0, 1.0),
        surface_tolerance=2.0, voi_connectivity=26, voi_transform="one_over_one_plus", voi_alpha=0.3,
        combine_weights=(0.3, 0.35, 0.35), fg_threshold=None, ignore_label=2, ignore_mask=None)


def score_full(mask, gt) -> dict:
    r = _report(mask, gt)
    c = r.topo.counts_by_dim
    out = dict(score=float(np.clip(r.score, 0, 1)), topo=r.topo.toposcore, sdice=r.surface_dice,
               voi=r.voi.voi_score, voi_split=r.voi.voi_split, voi_merge=r.voi.voi_merge)
    for k, name in ((0, "pieces"), (1, "holes"), (2, "cav")):
        out[f"{name}_matched"], out[f"{name}_pred"], out[f"{name}_gt"] = (int(x) for x in c[k])
    return out


def topo_from_counts(row) -> float:
    """TopoScore from (matched, pred, gt) per dim, exactly as topometrics.toposcore.TopoScore.from_counts."""
    from topometrics.toposcore import TopoScore
    counts = {k: (row[f"{n}_matched"], row[f"{n}_pred"], row[f"{n}_gt"])
              for k, n in ((0, "pieces"), (1, "holes"), (2, "cav"))}
    return TopoScore.from_counts(counts, dims=(0, 1, 2)).toposcore


def combine(topo, sdice, voi) -> float:
    return float(np.clip(0.3 * topo + 0.35 * sdice + 0.35 * voi, 0, 1))


def hole_stats(mask, gt, base=None) -> dict:
    """Label-free quality numbers (GT is used only for the ignore cut, as the scorer does).

    holes_cut / cav_cut / pieces_cut: what the scorer will count; holes_full: holes in our own mask without the
    ignore cut (our own quality); added_pct: voxels added vs `base` in % of base foreground.
    """
    p, h, c = betti_tiles(mask, gt)
    _, hf, cf = betti_tiles(mask)
    out = dict(pieces_cut=p, holes_cut=h, cav_cut=c, holes_full=hf, cav_full=cf, fg=int(mask.sum()))
    if base is not None:
        out["added_pct"] = 100.0 * (mask & ~base).sum() / max(base.sum(), 1)
        out["removed_pct"] = 100.0 * (base & ~mask).sum() / max(base.sum(), 1)
    return out
