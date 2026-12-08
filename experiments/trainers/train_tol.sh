#!/usr/bin/env bash
# Model-side idea: reference recipe + tolerant recall loss (experiments/trainers/nnUNetTrainerTolRecall.py).
# Same plans/config/fold/epochs as scripts/train.sh 0. Resume with: experiments/trainers/train_tol.sh --c
set -euo pipefail
cd "$(dirname "$0")/../.."
TRAINER=${TRAINER:-nnUNetTrainerTolRecall}
ln -sfn "$PWD/experiments/trainers/nnUNetTrainerTolRecall.py" \
  "$(.venv/bin/python -c 'import nnunetv2.training.nnUNetTrainer as m, os; print(os.path.dirname(m.__file__))')/nnUNetTrainerTolRecall.py"
export nnUNet_raw=$PWD/data/nnunet/raw nnUNet_preprocessed=$PWD/data/nnunet/preprocessed \
       nnUNet_results=${nnUNet_results:-$PWD/data/nnunet/results} nnUNet_n_proc_DA=16
.venv/bin/nnUNetv2_train 1 3d_fullres_160 0 -p nnUNetResEncUNetMPlans -tr $TRAINER "$@" 2>&1 | tee -a outputs/nnunet_tol160.log
