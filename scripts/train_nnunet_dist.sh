#!/usr/bin/env bash
# Model-side idea A: reference recipe + distance-to-sheet regression head (vesuv_nnunet/nnUNetTrainerDist.py).
# Same plans/config/fold/epochs as scripts/train_nnunet_ref.sh. Resume with: scripts/train_nnunet_dist.sh --c
set -euo pipefail
cd "$(dirname "$0")/.."
ln -sfn "$PWD/vesuv_nnunet/nnUNetTrainerDist.py" \
  "$(.venv/bin/python -c 'import nnunetv2.training.nnUNetTrainer as m, os; print(os.path.dirname(m.__file__))')/nnUNetTrainerDist.py"
export nnUNet_raw=$PWD/data/nnunet/raw nnUNet_preprocessed=$PWD/data/nnunet/preprocessed \
       nnUNet_results=$PWD/data/nnunet/results nnUNet_n_proc_DA=16
.venv/bin/nnUNetv2_train 1 3d_fullres_160 0 -p nnUNetResEncUNetMPlans -tr nnUNetTrainerDist "$@" 2>&1 | tee -a outputs/nnunet_dist160.log
