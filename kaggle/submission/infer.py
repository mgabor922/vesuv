# %% [markdown]
# # Vesuvius surface detection: submission notebook
#
# Reads every test volume listed in `test.csv`, predicts a binary surface mask
# (uint8, 1 = surface), writes `{id}.tif` and zips them into
# `/kaggle/working/submission.zip`, which is the file Kaggle scores.
#
# Paths can be overridden with environment variables so the same file runs
# locally (see `kaggle/submission/README.md`).

# %%
import os
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from PIL import Image, ImageSequence


def read_volume(path) -> np.ndarray:
    # PIL decodes the LZW-compressed inputs without imagecodecs (absent on Kaggle, internet is off).
    with Image.open(path) as im:
        return np.stack([np.array(p) for p in ImageSequence.Iterator(im)], axis=0)

def find_data_dir() -> Path:
    if "VESUV_DATA_DIR" in os.environ:
        return Path(os.environ["VESUV_DATA_DIR"])
    # Kaggle's mount layout has changed over time (e.g. /kaggle/input/competitions/<slug>), so search for it.
    hits = sorted(Path("/kaggle/input").rglob("test.csv"))
    hits = [h for h in hits if (h.parent / "test_images").is_dir()]
    if not hits:
        raise FileNotFoundError("test.csv not found under /kaggle/input")
    return hits[0].parent


DATA_DIR = find_data_dir()
print("DATA_DIR =", DATA_DIR)
WORK_DIR = Path(os.environ.get("VESUV_WORK_DIR", "/kaggle/working"))
PREDICTOR = os.environ.get("VESUV_PREDICTOR", "empty")

MASK_DIR = WORK_DIR / "submission_masks"
ZIP_PATH = WORK_DIR / "submission.zip"
MASK_DIR.mkdir(parents=True, exist_ok=True)


# %%
def predict_empty(volume: np.ndarray) -> np.ndarray:
    """Pipeline smoke test: predicts no surface anywhere."""
    return np.zeros(volume.shape, dtype=np.uint8)


PREDICTORS = {"empty": predict_empty}


# %%
test_df = pd.read_csv(DATA_DIR / "test.csv")
predict = PREDICTORS[PREDICTOR]
print(f"{len(test_df)} test volumes, predictor={PREDICTOR}")

t0 = time.time()
for vid in test_df["id"]:
    volume = read_volume(DATA_DIR / "test_images" / f"{vid}.tif")
    mask = predict(volume).astype(np.uint8)
    assert mask.shape == volume.shape, (mask.shape, volume.shape)
    tifffile.imwrite(MASK_DIR / f"{vid}.tif", mask)
    print(f"{vid}: shape={volume.shape} fg_frac={mask.mean():.4f} t={time.time() - t0:.1f}s")

with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(MASK_DIR.glob("*.tif")):
        zf.write(p, arcname=p.name)
print(f"wrote {ZIP_PATH} ({ZIP_PATH.stat().st_size / 1e6:.2f} MB) in {time.time() - t0:.1f}s")
