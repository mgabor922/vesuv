"""The official competition metric with the competition's parameters.

Wraps `topometrics` from the Kaggle dataset `sohier/vesuvius-metric-resources`. Its source is byte-identical
(MD5) to the scorer Kaggle runs, and the parameters below are copied from the official metric notebook
(`sohier/vesuvius-2025-metric-demo`). It needs Python 3.11 and a compiled C++ module, so it lives in a separate
environment (.venv-metric, see README) and is imported lazily: the rest of the package works without it
(e.g. inside the Kaggle notebook).

Score = 0.30 * TopoScore + 0.35 * SurfaceDice + 0.35 * VOI_score, per volume:
  * all three first set voxels with label 2 (not annotated) to background in BOTH prediction and label;
  * TopoScore: Betti matching of pieces / holes / cavities (6-connectivity), counted in 8 octant tiles,
    F1 per feature type, averaged over the types that occur;
  * SurfaceDice: fraction of surface voxels within 2 voxels of the other surface;
  * VOI_score: 1 / (1 + 0.3 * (VOI_split + VOI_merge)) on 26-connected components, computed over the union
    of predicted and true foreground (so voxel-level position errors count, see PROJECT_LOG.md).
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
    c = r.topo.counts_by_dim  # dim -> (matched, n_pred, n_gt); dim 0 = pieces, 1 = holes, 2 = cavities
    # Kaggle clips each volume's score to [0, 1] before averaging (official notebook).
    return dict(score=float(np.clip(r.score, 0, 1)), topo=r.topo.toposcore, sdice=r.surface_dice,
                voi=r.voi.voi_score, voi_split=r.voi.voi_split, voi_merge=r.voi.voi_merge,
                pieces_pred=c[0][1], pieces_gt=c[0][2],
                holes_pred=c[1][1], holes_gt=c[1][2], holes_matched=c[1][0])
