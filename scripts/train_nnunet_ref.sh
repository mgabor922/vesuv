#!/usr/bin/env bash
# Reference run: stock nnU-Net ResEnc-M, 160^3 patch, fold 0 of data/splits.json, default 1000 epochs.
# Resume after interruption with: scripts/train_nnunet_ref.sh --c
set -euo pipefail
cd "$(dirname "$0")/.."
export nnUNet_raw=$PWD/data/nnunet/raw nnUNet_preprocessed=$PWD/data/nnunet/preprocessed \
       nnUNet_results=$PWD/data/nnunet/results nnUNet_n_proc_DA=18
.venv/bin/nnUNetv2_train 1 3d_fullres_160 0 -p nnUNetResEncUNetMPlans "$@" 2>&1 | tee -a outputs/nnunet_ref160.log
