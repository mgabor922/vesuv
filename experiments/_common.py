"""Short aliases used throughout the experiment scripts (they predate the vesuv package)."""
from vesuv.metric import score_volume as score  # noqa: F401
from vesuv.postprocess import remove_small_components


def dust(mask, min_voxels=20000):
    """Remove 26-connected components smaller than min_voxels (default: the pipeline's 20k)."""
    return remove_small_components(mask, min_voxels)
