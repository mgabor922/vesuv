"""The final prediction pipeline: surface probability -> submitted binary mask.

Single source of truth for the settings used both in local evaluation (scripts/evaluate.py) and in the
Kaggle submission notebook. Chosen on the 79-volume validation split (see agent-context/PROJECT_LOG.md):

  threshold 0.3            lower than argmax (0.5): fewer holes and pieces          (0.578 -> 0.595)
  remove pieces < 20k vox  drops specks (size from the 1st-place write-up)          (-> 0.601)
  watertight plug          6-connect diagonal-only contacts (1st-place idea, ours)   (-> 0.611)
"""
import numpy as np

from .postprocess import make_watertight, remove_small_components

THRESHOLD = 0.3
MIN_COMPONENT_VOXELS = 20_000


def probability_to_mask(prob: np.ndarray, threshold: float = THRESHOLD,
                        min_component_voxels: int = MIN_COMPONENT_VOXELS) -> np.ndarray:
    """Threshold, make watertight, then remove small components. Returns a boolean mask."""
    mask = make_watertight(prob > threshold, prob)
    return remove_small_components(mask, min_component_voxels)
