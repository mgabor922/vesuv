#!/usr/bin/env bash
# Sliding-window inference of the tolerant-recall model on the validation volumes, saving probabilities.
set -euo pipefail
cd "$(dirname "$0")/../.."
export nnUNet_raw=$PWD/data/nnunet/raw nnUNet_preprocessed=$PWD/data/nnunet/preprocessed nnUNet_results=$PWD/data/nnunet/results
.venv/bin/nnUNetv2_predict -i data/val_imgs -o outputs/val/tol_pred -d 1 -c 3d_fullres_160 -p nnUNetResEncUNetMPlans \
  -tr nnUNetTrainerTolRecall -f 0 -chk checkpoint_final.pth --save_probabilities -npp 4 -nps 4 2>&1 | tee outputs/val/tol_pred.log
