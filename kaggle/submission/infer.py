# %% [markdown]
# # Vesuvius surface detection: submission notebook
#
# Reads every test volume listed in `test.csv`, predicts a binary surface mask
# (uint8, 1 = surface), writes `{id}.tif` and zips them into
# `/kaggle/working/submission.zip`, which is the file Kaggle scores.
#
# Predictor `model` (default): our nnU-Net-trained ResEnc model run with this repository's `vesuv`
# package (shipped in the model dataset under code/): `vesuv.inference.Predictor` for the
# sliding-window prediction and `vesuv.pipeline.probability_to_mask` for post-processing
# (threshold 0.3, watertight plug, remove pieces < 20k voxels), i.e. exactly what
# scripts/evaluate.py scores locally. Volumes are split across all visible GPUs (one thread per GPU).
#
# Paths can be overridden with environment variables so the same file runs locally
# (see `kaggle/submission/README.md`).

# %%
import os
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from PIL import Image, ImageSequence


def read_volume(path) -> np.ndarray:
    # PIL decodes the LZW-compressed inputs without imagecodecs (absent on Kaggle, internet is off).
    with Image.open(path) as im:
        return np.stack([np.array(p) for p in ImageSequence.Iterator(im)], axis=0)


def find_dir(marker: str, env: str) -> Path:
    """Folder containing `marker` under /kaggle/input (or the env-var override, used for local runs)."""
    if env in os.environ:
        return Path(os.environ[env])
    # Kaggle's mount layout has changed over time (e.g. /kaggle/input/competitions/<slug>), so search for it.
    hits = sorted(Path("/kaggle/input").rglob(marker))
    if not hits:
        raise FileNotFoundError(f"{marker} not found under /kaggle/input")
    return hits[0].parent


DATA_DIR = find_dir("test.csv", "VESUV_DATA_DIR")
WORK_DIR = Path(os.environ.get("VESUV_WORK_DIR", "/kaggle/working"))
PREDICTOR = os.environ.get("VESUV_PREDICTOR", "model")  # "empty" = smoke test without a model
# 8-flip mirror TTA, as validated. ~100 s per volume per T4; without it ~8x faster if time ever runs short.
MIRROR = os.environ.get("VESUV_MIRROR", "1") == "1"
print("DATA_DIR =", DATA_DIR, "| predictor =", PREDICTOR, "| mirror TTA =", MIRROR)

MASK_DIR = WORK_DIR / "submission_masks"
ZIP_PATH = WORK_DIR / "submission.zip"
MASK_DIR.mkdir(parents=True, exist_ok=True)

# %%
N_GPU = 1
if PREDICTOR == "model":
    # The model dataset (scripts/package_kaggle_model.py): weights, plans.json, code/vesuv, wheels/.
    MODEL_DIR = find_dir("plans.json", "VESUV_MODEL_DIR")
    wheels = sorted((MODEL_DIR / "wheels").glob("*.whl"))
    # Keep Kaggle's own numba if it has one (replacing it could clash with its numpy); ours is only a fallback.
    import importlib.util
    if importlib.util.find_spec("numba") is not None:
        wheels = [w for w in wheels if not w.name.startswith(("numba-", "llvmlite-"))]
    # Internet is off on Kaggle: install the shipped wheels offline. Skipped locally (packages already there).
    if wheels and "VESUV_MODEL_DIR" not in os.environ:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps",
                        *map(str, wheels)], check=True)
    sys.path.insert(0, str(MODEL_DIR / "code"))  # makes the shipped `vesuv` package importable
    import torch
    from vesuv.inference import Predictor
    from vesuv.pipeline import probability_to_mask

    N_GPU = max(torch.cuda.device_count(), 1)
    WEIGHTS = sorted(MODEL_DIR.glob("*.pth"))[0]
    print("weights:", WEIGHTS.name, "| GPUs:", N_GPU, [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
    # One model copy per GPU (Kaggle: 2x T4); each worker thread below uses its own.
    PREDICTORS_GPU = [Predictor(WEIGHTS, MODEL_DIR / "plans.json", device=f"cuda:{i}", mirror=MIRROR)
                      for i in range(N_GPU)]


def predict_model(volume: np.ndarray, gpu: int = 0) -> np.ndarray:
    """Sheet probability on this worker's GPU, then the same post-processing as local evaluation."""
    with torch.cuda.device(gpu):  # make any implicit CUDA allocation land on this worker's GPU
        prob = PREDICTORS_GPU[gpu].surface_probability(volume)
    return probability_to_mask(prob)


def predict_empty(volume: np.ndarray, gpu: int = 0) -> np.ndarray:
    """Pipeline smoke test: predicts no surface anywhere."""
    return np.zeros(volume.shape, dtype=np.uint8)


PREDICTORS = {"empty": predict_empty, "model": predict_model}

# %%
test_df = pd.read_csv(DATA_DIR / "test.csv")
predict = PREDICTORS[PREDICTOR]
ids = list(test_df["id"])
print(f"{len(ids)} test volumes")
t0 = time.time()


def worker(gpu: int):
    """Predict every N_GPU-th volume on GPU `gpu`.

    Threads (not processes) suffice: most of the time is spent in CUDA kernels and numpy, which release the GIL.
    """
    for vid in ids[gpu::N_GPU]:
        t = time.time()
        volume = read_volume(DATA_DIR / "test_images" / f"{vid}.tif")
        mask = predict(volume, gpu).astype(np.uint8)
        assert mask.shape == volume.shape, (mask.shape, volume.shape)  # the scorer requires identical shapes
        tifffile.imwrite(MASK_DIR / f"{vid}.tif", mask)  # uncompressed: needs no imagecodecs; the zip compresses
        print(f"[gpu{gpu}] {vid}: shape={volume.shape} fg_frac={mask.mean():.4f} "
              f"{time.time() - t:.1f}s (total {time.time() - t0:.0f}s)", flush=True)


with ThreadPoolExecutor(N_GPU) as ex:
    list(ex.map(worker, range(N_GPU)))

# Kaggle scores /kaggle/working/submission.zip: one {id}.tif per test volume at the top level of the zip.
with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(MASK_DIR.glob("*.tif")):
        zf.write(p, arcname=p.name)
print(f"wrote {ZIP_PATH} ({ZIP_PATH.stat().st_size / 1e6:.2f} MB), {len(ids)} volumes in {time.time() - t0:.1f}s")
