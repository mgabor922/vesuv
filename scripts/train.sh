#!/usr/bin/env bash
# Train the model: stock nnU-Net ResEnc-M (v2.8.1), patch 160^3, batch 2, 1000 epochs x 250 steps,
# default loss (Dice + CE, deep supervision, label 2 ignored) and augmentation.
#
# Usage:   scripts/train.sh FOLD [extra nnUNetv2_train args]
#   FOLD = 0    train on 707 volumes, validate on the 79 of configs/splits.json   (~15 h on one A100)
#   FOLD = all  train on all 786 volumes (final submission model)
# Resume:  scripts/train.sh FOLD --c
# Checkpoints every 50 epochs (checkpoint_latest.pth) and at the end (checkpoint_final.pth). After training,
# nnU-Net predicts its validation cases (for fold all: all 786 training volumes, ~2.5 h); not needed.
# Output:  data/nnunet/results/Dataset001_Vesuvius/nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres_160/fold_FOLD/
# Live progress: training_log_*.txt and progress.png in that folder (outputs/train_fold_FOLD.log is buffered).
# Run inside tmux so it survives logout, e.g.  tmux new -d -s train 'scripts/train.sh all'
set -euo pipefail
cd "$(dirname "$0")/.."
FOLD=${1:?usage: scripts/train.sh FOLD [extra args]}; shift
# nnU-Net finds its data through these three environment variables.
# nnUNet_n_proc_DA: CPU workers for on-the-fly augmentation; with fewer the GPU waits for data (22 cores here).
export nnUNet_raw=$PWD/data/nnunet/raw nnUNet_preprocessed=$PWD/data/nnunet/preprocessed \
       nnUNet_results=$PWD/data/nnunet/results nnUNet_n_proc_DA=${nnUNet_n_proc_DA:-18}
mkdir -p outputs
# Dataset 1, our 160³ configuration, ResEnc-M plans; log appended so resumed runs keep one log file.
.venv/bin/nnUNetv2_train 1 3d_fullres_160 "$FOLD" -p nnUNetResEncUNetMPlans "$@" 2>&1 | tee -a "outputs/train_fold_${FOLD}.log"
