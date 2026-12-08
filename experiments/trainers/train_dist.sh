#!/usr/bin/env bash
# Model-side idea A: reference recipe + distance-to-sheet regression head (experiments/trainers/nnUNetTrainerDist.py).
# Same plans/config/fold/epochs as scripts/train.sh 0. Resume with: experiments/trainers/train_dist.sh --c
set -euo pipefail
cd "$(dirname "$0")/../.."
ln -sfn "$PWD/experiments/trainers/nnUNetTrainerDist.py" \
  "$(.venv/bin/python -c 'import nnunetv2.training.nnUNetTrainer as m, os; print(os.path.dirname(m.__file__))')/nnUNetTrainerDist.py"
export nnUNet_raw=$PWD/data/nnunet/raw nnUNet_preprocessed=$PWD/data/nnunet/preprocessed \
       nnUNet_results=$PWD/data/nnunet/results nnUNet_n_proc_DA=16
.venv/bin/nnUNetv2_train 1 3d_fullres_160 0 -p nnUNetResEncUNetMPlans -tr nnUNetTrainerDist "$@" 2>&1 | tee -a outputs/nnunet_dist160.log
