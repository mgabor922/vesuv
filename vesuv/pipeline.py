"""The final prediction pipeline: sheet probability -> submitted binary mask.

Single source of truth for the post-processing settings: scripts/evaluate.py (local validation) and the
Kaggle notebook both call probability_to_mask, so what we score locally is what we submit.

Settings and their measured effect on the 79-volume validation split (reference model; PROJECT_LOG.md):

  step (in the order they were added)  why                                                      score
  argmax (= threshold 0.5)            nnU-Net's default                                        0.578
  threshold 0.3                       fewer gaps -> fewer holes and pieces (0.2-0.4 is flat)   0.595
  + remove pieces < 20k voxels        drops specks (size taken from the 1st-place write-up)     0.601
  + watertight plug                   6-connect diagonal-only contacts (1st-place idea, ours)  0.611

Tested and not adopted (no gain or worse): higher thresholds, per-sheet closing, fill_holes,
persistence-guided hole filling, ridge/thickness re-rendering (experiments/postprocessing/).
"""
import numpy as np

from .postprocess import make_watertight, remove_small_components

THRESHOLD = 0.3
MIN_COMPONENT_VOXELS = 20_000


def probability_to_mask(prob: np.ndarray, threshold: float = THRESHOLD,
                        min_component_voxels: int = MIN_COMPONENT_VOXELS) -> np.ndarray:
    """Threshold, make watertight, then remove small components. Returns a boolean (Z, Y, X) mask.

    Plug-then-filter is the order validated at 0.611. The reverse order gives the same result within noise
    (0.6066 vs 0.6068 on 4 volumes): plugging only adds voxels between voxels that are already 26-connected,
    so it barely changes which components are small.
    """
    mask = make_watertight(prob > threshold, prob)
    return remove_small_components(mask, min_component_voxels)
