"""Create the train/val split and export it in nnU-Net raw format.

Split: random ~10% of current (non-deprecated) volumes, stratified by scroll_id,
fixed seed. Meant to approximate the leaderboard (test volumes presumably come
from the same scrolls). Writes data/splits.json and an nnU-Net raw dataset with
symlinked images, plus splits_final.json (fold 0 = our split) for preprocessing.

Usage: python scripts/prepare_nnunet.py
"""
import json
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
NN_RAW = ROOT / "data/nnunet/raw/Dataset001_Vesuvius"
VAL_FRAC = 0.10
SEED = 42


def main():
    meta = pd.read_csv(RAW / "train.csv")
    have = {int(p.stem) for p in (RAW / "train_images").glob("*.tif")}
    meta = meta[meta.id.isin(have)].reset_index(drop=True)  # drops the 20 deprecated volumes
    val = meta.groupby("scroll_id", group_keys=False).sample(frac=VAL_FRAC, random_state=SEED)
    train = meta.drop(val.index)
    split = {"seed": SEED, "val_frac": VAL_FRAC,
             "train": sorted(train.id.tolist()), "val": sorted(val.id.tolist())}
    (ROOT / "data/splits.json").write_text(json.dumps(split, indent=1))
    print(f"train={len(train)} val={len(val)}")
    print(pd.concat([train.scroll_id.value_counts().rename("train"),
                     val.scroll_id.value_counts().rename("val")], axis=1))

    img_dir, lbl_dir = NN_RAW / "imagesTr", NN_RAW / "labelsTr"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    spacing = json.dumps({"spacing": [1.0, 1.0, 1.0]})
    for vid in meta.id:
        for src, dst in [(RAW / "train_images" / f"{vid}.tif", img_dir / f"{vid}_0000.tif"),
                         (RAW / "train_labels" / f"{vid}.tif", lbl_dir / f"{vid}.tif")]:
            if not dst.exists():
                os.symlink(src, dst)
            dst.with_suffix(".json").write_text(spacing)
    # nnU-Net treats the highest label named "ignore" as unlabeled (excluded from loss).
    (NN_RAW / "dataset.json").write_text(json.dumps({
        "channel_names": {"0": "CT"},
        "labels": {"background": 0, "surface": 1, "ignore": 2},
        "numTraining": len(meta), "file_ending": ".tif",
        "overwrite_image_reader_writer": "Tiff3DIO"}, indent=1))
    folds = [{"train": [str(i) for i in split["train"]], "val": [str(i) for i in split["val"]]}]
    (ROOT / "data/nnunet/splits_final.json").write_text(json.dumps(folds, indent=1))


if __name__ == "__main__":
    main()
