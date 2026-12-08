"""Prepare the training data: split, nnU-Net raw export, planning/preprocessing, 160³ configuration.

Every step is idempotent and skipped if its output exists.

1. Split (configs/splits.json, tracked in git): the 786 current training volumes (the 20 'deprecated'
   ones are excluded) -> 10% validation, stratified by scroll, seed 42 (707 train / 79 val). 'val_quick'
   is a fixed 14-volume subset of 'val' for fast iteration (see PROJECT_LOG.md); it is kept as is.
2. nnU-Net raw dataset (data/nnunet/raw/Dataset001_Vesuvius): symlinked images/labels, label 2 = ignore.
3. nnUNetv2_plan_and_preprocess with the ResEnc-M planner, 3d_fullres only.
4. Adds the '3d_fullres_160' configuration (patch 160³, batch 2) to the plans.
5. Writes splits_final.json so nnU-Net fold 0 = our train/val split.

Usage: .venv/bin/python scripts/prepare_data.py
"""
import json
import os
import subprocess
import sys

import pandas as pd

from vesuv.data import NNUNET_DIR, RAW_DIR, SPLITS_FILE

DATASET = "Dataset001_Vesuvius"
VAL_FRAC, SEED = 0.10, 42
PLANS = "nnUNetResEncUNetMPlans"


def make_split(meta: pd.DataFrame) -> dict:
    if SPLITS_FILE.exists():
        print(f"split exists: {SPLITS_FILE}")
        return json.loads(SPLITS_FILE.read_text())
    val = meta.groupby("scroll_id", group_keys=False).sample(frac=VAL_FRAC, random_state=SEED)
    train = meta.drop(val.index)
    split = {"seed": SEED, "val_frac": VAL_FRAC, "train": sorted(train.id.tolist()), "val": sorted(val.id.tolist())}
    SPLITS_FILE.parent.mkdir(exist_ok=True)
    SPLITS_FILE.write_text(json.dumps(split, indent=1))
    print(f"wrote {SPLITS_FILE}: train={len(train)} val={len(val)}")
    return split


def export_raw(meta: pd.DataFrame) -> None:
    raw = NNUNET_DIR / "raw" / DATASET
    img_dir, lbl_dir = raw / "imagesTr", raw / "labelsTr"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    spacing = json.dumps({"spacing": [1.0, 1.0, 1.0]})
    for vid in meta.id:
        for src, dst in [(RAW_DIR / "train_images" / f"{vid}.tif", img_dir / f"{vid}_0000.tif"),
                         (RAW_DIR / "train_labels" / f"{vid}.tif", lbl_dir / f"{vid}.tif")]:
            if not dst.exists():
                os.symlink(src, dst)
            dst.with_suffix(".json").write_text(spacing)
    # nnU-Net treats a label named "ignore" (the highest one) as unlabeled: excluded from the loss.
    (raw / "dataset.json").write_text(json.dumps({
        "channel_names": {"0": "CT"}, "labels": {"background": 0, "surface": 1, "ignore": 2},
        "numTraining": len(meta), "file_ending": ".tif", "overwrite_image_reader_writer": "Tiff3DIO"}, indent=1))


def plan_and_preprocess() -> None:
    plans_file = NNUNET_DIR / "preprocessed" / DATASET / f"{PLANS}.json"
    if plans_file.exists():
        print(f"preprocessed data exists: {plans_file.parent}")
    else:
        env = dict(os.environ, nnUNet_raw=str(NNUNET_DIR / "raw"),
                   nnUNet_preprocessed=str(NNUNET_DIR / "preprocessed"), nnUNet_results=str(NNUNET_DIR / "results"))
        exe = os.path.join(os.path.dirname(sys.executable), "nnUNetv2_plan_and_preprocess")
        subprocess.run([exe, "-d", "1", "-pl", "nnUNetPlannerResEncM", "-c", "3d_fullres", "-np", "16",
                        "--verify_dataset_integrity"], env=env, check=True)
    plans = json.loads(plans_file.read_text())
    if "3d_fullres_160" not in plans["configurations"]:
        plans["configurations"]["3d_fullres_160"] = {"inherits_from": "3d_fullres",
                                                     "patch_size": [160, 160, 160], "batch_size": 2}
        plans_file.write_text(json.dumps(plans, indent=1))
        print("added configuration 3d_fullres_160")


def write_nnunet_split(split: dict) -> None:
    folds = [{"train": [str(i) for i in split["train"]], "val": [str(i) for i in split["val"]]}]
    (NNUNET_DIR / "preprocessed" / DATASET / "splits_final.json").write_text(json.dumps(folds, indent=1))


def main():
    meta = pd.read_csv(RAW_DIR / "train.csv")
    have = {int(p.stem) for p in (RAW_DIR / "train_images").glob("*.tif")}
    meta = meta[meta.id.isin(have)].reset_index(drop=True)  # drops the 20 deprecated volumes
    split = make_split(meta)
    export_raw(meta)
    plan_and_preprocess()
    write_nnunet_split(split)
    print("done")


if __name__ == "__main__":
    main()
