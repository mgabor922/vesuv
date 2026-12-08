"""The official competition metric with the competition's parameters.

Wraps `topometrics` (dataset `sohier/vesuvius-metric-resources`), which is byte-identical to the
scorer Kaggle runs (checked by MD5). It must be built separately (py3.11 wheels, see README) and is
therefore imported lazily, so the rest of the package works without it (e.g. on Kaggle).
"""
import numpy as np


def score_volume(prediction: np.ndarray, label: np.ndarray) -> dict:
    """Score one binary prediction against one label volume (0 bg, 1 sheet, 2 ignored).

    Returns the composite score and its parts:
      score, topo, sdice, voi, voi_split, voi_merge,
      pieces_pred / pieces_gt and holes_pred / holes_gt / holes_matched
      (Betti-0 / Betti-1 feature counts summed over the scorer's 8 octant tiles).
    """
    import topometrics.leaderboard as L

    r = L.compute_leaderboard_score(
        predictions=prediction.astype(np.uint8), labels=label, dims=(0, 1, 2), spacing=(1.0, 1.0, 1.0),
        surface_tolerance=2.0, voi_connectivity=26, voi_transform="one_over_one_plus", voi_alpha=0.3,
        combine_weights=(0.3, 0.35, 0.35), fg_threshold=None, ignore_label=2, ignore_mask=None)
    c = r.topo.counts_by_dim  # dim -> (matched, n_pred, n_gt)
    return dict(score=float(np.clip(r.score, 0, 1)), topo=r.topo.toposcore, sdice=r.surface_dice,
                voi=r.voi.voi_score, voi_split=r.voi.voi_split, voi_merge=r.voi.voi_merge,
                pieces_pred=c[0][1], pieces_gt=c[0][2],
                holes_pred=c[1][1], holes_gt=c[1][2], holes_matched=c[1][0])
