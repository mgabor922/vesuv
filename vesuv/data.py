"""Paths, splits and volume I/O."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
NNUNET_DIR = ROOT / "data" / "nnunet"
SPLITS_FILE = ROOT / "configs" / "splits.json"

IGNORE_LABEL = 2


def load_split(name: str = "val") -> list[int]:
    """Volume ids of a split in configs/splits.json: 'train', 'val' (79) or 'val_quick' (14)."""
    return [int(v) for v in json.loads(SPLITS_FILE.read_text())[name]]


def image_path(vid: int) -> Path:
    return RAW_DIR / "train_images" / f"{vid}.tif"


def label_path(vid: int) -> Path:
    return RAW_DIR / "train_labels" / f"{vid}.tif"


def read_volume(path) -> np.ndarray:
    """Read a 3D TIFF as (Z, Y, X). Falls back to PIL where imagecodecs (LZW) is unavailable, e.g. on Kaggle."""
    try:
        import tifffile
        return tifffile.imread(path)
    except (ImportError, ValueError):
        from PIL import Image, ImageSequence
        with Image.open(path) as im:
            return np.stack([np.array(p) for p in ImageSequence.Iterator(im)], axis=0)


def save_probability(path, prob: np.ndarray) -> None:
    """Store a surface-probability volume (float16 is plenty for thresholding)."""
    np.savez(path, probability=prob.astype(np.float16))


def load_probability(path) -> np.ndarray:
    """Load a surface-probability volume saved by save_probability, or by nnUNetv2_predict --save_probabilities."""
    with np.load(path) as z:
        if "probability" in z.files:
            return z["probability"].astype(np.float32)
        return z["probabilities"][1].astype(np.float32)
