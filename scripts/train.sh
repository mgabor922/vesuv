#!/usr/bin/env bash
# Train the model: stock nnU-Net ResEnc-M (v2.8.1), patch 160^3, batch 2, 1000 epochs x 250 steps,
# default loss (Dice + CE, deep supervision, label 2 ignored) and augmentation.
#
# Usage:   scripts/train.sh FOLD [extra nnUNetv2_train args]
#   FOLD = 0    train on 707 volumes, validate on the 79 of configs/splits.json   (~15 h on one A100)
#   FOLD = all  train on all 786 volumes (final submission model)
# Resume:  scripts/train.sh FOLD --c
# Output:  data/nnunet/results/Dataset001_Vesuvius/nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres_160/fold_FOLD/
# Run inside tmux so it survives logout, e.g.  tmux new -d -s train 'scripts/train.sh all'
set -euo pipefail
cd "$(dirname "$0")/.."
FOLD=${1:?usage: scripts/train.sh FOLD [extra args]}; shift
export nnUNet_raw=$PWD/data/nnunet/raw nnUNet_preprocessed=$PWD/data/nnunet/preprocessed \
       nnUNet_results=$PWD/data/nnunet/results nnUNet_n_proc_DA=${nnUNet_n_proc_DA:-18}
mkdir -p outputs
.venv/bin/nnUNetv2_train 1 3d_fullres_160 "$FOLD" -p nnUNetResEncUNetMPlans "$@" 2>&1 | tee -a "outputs/train_fold_${FOLD}.log"
