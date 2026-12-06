# External sources ledger

Tracks every external solution, code, weight or idea we **looked at** and whether
we **used** it. Anything marked *used* must be cited in the README and slides.

Status legend: `reviewed` = read only, `used` = code/weights/idea adopted (say how),
`rejected` = considered and not used (say why).

| Source | What it contains | Status | Notes |
|---|---|---|---|
| [Official metric demo](https://www.kaggle.com/code/sohier/vesuvius-2025-metric-demo) + dataset `sohier/vesuvius-metric-resources` (`topometrics`, MIT per bundled LICENSE) | Exact leaderboard scorer | **used** | Built locally in `.venv-metric` (py3.11, pinned wheels) for validation scoring. Unmodified. |
| [1st place write-up](https://www.kaggle.com/competitions/vesuvius-challenge-surface-detection/writeups/1st-place-solution-for-the-vesuvius-challenge-su) (private 0.627) | nnU-Net, patch 128→192/256 fine-tune, 4000 epochs, bs 2, 4-model prob ensemble, thr 0.20–0.26. PP: remove CC<20k vox, per-sheet closing r=3, height-map hole patching, 2x2x2 LUT hole plug, fill_holes. PP gain +0.031 private. Touching sheets unsolved. Logit fusion and higher thr (0.35–0.4) were better on private. | **idea used** | The "6-connected watertight" plug idea (their step 3) prompted our connectivity diagnosis. We re-implemented it ourselves (`scripts/postprocess.py`), without using their code. The 20k min-component size also matches theirs. Cite both. |
| [2nd place write-up](https://www.kaggle.com/competitions/vesuvius-challenge-surface-detection/writeups/2nd-place-solution-vesuvius-challenge-a-postproc) (0.6225) | nnU-Net ResEnc 128³+160³, 1000 epochs, logit ensemble + mirror/rot TTA. PP: hysteresis, anisotropic closing, dust removal; Euler-number tunnel detection; PCA→2D interpolation re-surfacing of components; multi-threshold (0.2/0.5/0.6/0.7) to un-merge sheets. Notes outer 3 voxels of every face are label 2. Medial-surface loss raised topo but lowered SurfaceDice. | reviewed | |
| [3rd place repo](https://github.com/arunodhayan/Vesuvius-Challenge---Surface-Detection) (0.624 claimed) | nnU-Net cascade, rot/flip aug p=0.8, clDice | reviewed (via survey only) | |
| [8th place repo](https://github.com/LingYunGit/SurfaceDetection_8th_Solution) | nnU-Net variant, medial-surface-recall loss, patch 192→288 | reviewed (via survey only) | |
| [nnU-Net v2](https://github.com/MIC-DKFZ/nnUNet) 2.8.1 (Apache-2.0), ResEnc presets ([Isensee et al. 2024, "nnU-Net Revisited"](https://arxiv.org/abs/2404.09556)) | Self-configuring 3D U-Net framework | **used** | Reference model: stock ResEnc-M trainer, patch overridden to 160³. |
| [jirkaborovec nnU-Net notebook](https://www.kaggle.com/code/jirkaborovec/surface-nnunet-training-inference-with-2xt4) | Public nnU-Net train/infer baseline used by 1st place | not yet reviewed | |
