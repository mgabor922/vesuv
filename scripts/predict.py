"""Predict surface probabilities for training/validation volumes with a trained model.

Writes one {id}.npz per volume (key 'probability', float16), readable with vesuv.data.load_probability
and consumed by scripts/evaluate.py.

Usage:
  .venv/bin/python scripts/predict.py --model-dir data/nnunet/results/Dataset001_Vesuvius/<trainer dir> \
      --fold 0 --split val --out outputs/val/ref
"""
import argparse
import time
from pathlib import Path

from vesuv.data import image_path, load_split, read_volume, save_probability
from vesuv.inference import Predictor

DEFAULT_MODEL_DIR = "data/nnunet/results/Dataset001_Vesuvius/nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres_160"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR, help="nnU-Net results folder (has plans.json)")
    ap.add_argument("--fold", default="0")
    ap.add_argument("--checkpoint", default="checkpoint_final.pth")
    ap.add_argument("--split", default="val", help="configs/splits.json key: val, val_quick, train")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-mirror", action="store_true", help="disable 8-flip test-time augmentation")
    a = ap.parse_args()

    model_dir = Path(a.model_dir)
    predictor = Predictor(model_dir / f"fold_{a.fold}" / a.checkpoint, model_dir / "plans.json", mirror=not a.no_mirror)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    vids = load_split(a.split)
    for i, vid in enumerate(vids, 1):
        # One volume at a time: the sliding window already fills the GPU (27 windows x 8 flips per volume).
        t = time.time()
        save_probability(out / f"{vid}.npz", predictor.surface_probability(read_volume(image_path(vid))))
        print(f"{i}/{len(vids)} {vid} {time.time() - t:.1f}s", flush=True)


if __name__ == "__main__":
    main()
