"""Paths, splits and volume I/O shared by the pipeline scripts.

Data layout (created by the Kaggle download, see README):
    data/raw/train_images/{id}.tif   uint8 CT volume, (Z, Y, X), mostly 320³ (some 256³, one 384³)
    data/raw/train_labels/{id}.tif   uint8 labels: 0 background, 1 papyrus sheet, 2 not annotated (ignored)
    data/raw/train.csv               id -> scroll_id
Z is the TIFF page axis and always the scroll's long axis.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]  # repository root, so scripts work from any working directory
RAW_DIR = ROOT / "data" / "raw"
NNUNET_DIR = ROOT / "data" / "nnunet"
SPLITS_FILE = ROOT / "configs" / "splits.json"


def load_split(name: str = "val") -> list[int]:
    """Volume ids of a split in configs/splits.json.

    'train' (707) / 'val' (79): random 10% per scroll, seed 42 (scripts/prepare_data.py).
    'val_quick' (14): fixed subset of 'val' whose scores track the full 'val' closely, for fast iteration.
    """
    return [int(v) for v in json.loads(SPLITS_FILE.read_text())[name]]


def image_path(vid: int) -> Path:
    return RAW_DIR / "train_images" / f"{vid}.tif"


def label_path(vid: int) -> Path:
    return RAW_DIR / "train_labels" / f"{vid}.tif"


def read_volume(path) -> np.ndarray:
    """Read a multi-page TIFF as a (Z, Y, X) array.

    The competition TIFFs are LZW-compressed. tifffile needs the `imagecodecs` package to decode that;
    where it is missing (the offline Kaggle image) tifffile raises ValueError and we fall back to PIL,
    which decodes LZW natively (the official metric reads volumes with PIL too).
    """
    try:
        import tifffile
        return tifffile.imread(path)
    except (ImportError, ValueError):
        from PIL import Image, ImageSequence
        with Image.open(path) as im:
            return np.stack([np.array(p) for p in ImageSequence.Iterator(im)], axis=0)


def save_probability(path, prob: np.ndarray) -> None:
    """Store a sheet-probability volume. float16 (precision ~1e-3) is plenty for thresholding and halves disk use."""
    np.savez(path, probability=prob.astype(np.float16))


def load_probability(path) -> np.ndarray:
    """Load a sheet-probability volume as float32.

    Accepts our format (key 'probability', from save_probability) and nnU-Net's
    (`nnUNetv2_predict --save_probabilities`: key 'probabilities', shape (2, Z, Y, X), channel 1 = sheet).
    """
    with np.load(path) as z:
        if "probability" in z.files:
            return z["probability"].astype(np.float32)
        return z["probabilities"][1].astype(np.float32)
