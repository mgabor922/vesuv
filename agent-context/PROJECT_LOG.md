# Project log: findings, decisions, ideas to try

A running record of what we found, did and still want to test. Newest entries
go in the relevant section; keep entries short and dated. External work we
look at or use is tracked separately in [EXTERNAL_SOURCES.md](EXTERNAL_SOURCES.md).

## Setup (2026-12-05)

- Server: 1x A100-SXM4 80 GB, 22 CPUs, 117 GB RAM, 1.1 TB disk.
- Deadline: last working day is Wednesday 2026-12-09.
- Environments: `.venv` (py3.12, main work), `.venv-metric` (py3.11, exact copy of
  the official `topometrics` scorer built from the pinned Kaggle wheels).
- Data: `data/raw/` (Kaggle download, gitignored).
- Kaggle account `mgabor922`. The API token is in `~/.kaggle/access_token`.
  **Revoke it after the project**, because it was pasted in chat.

## Data findings

- 786 current training volumes and 20 "deprecated" ones. All are uint8, almost all
  320³ (48 are 256³, 1 is 384³), and every label shape matches its image.
- Labels: 0 = background, 1 = surface, 2 = ignored. Label 2 covers about 40–60% of
  each volume, and the outer 3-voxel shell is always 2.
- Current labels are thin, about **3 voxels** thick. The deprecated labels are about
  8 voxels thick with holes, so the data was relabelled mid-competition. **Exclude
  the deprecated set.** The single public test image is deprecated volume 1407735.
- Labels look like smoothed meshes painted into the grid. They sit roughly on the
  papyrus, sometimes on one face of it, so label noise is ±1–2 voxels.
- Traced GT sheets essentially never touch each other. A predicted merge is a model
  error, not label ambiguity.
- 6 scrolls: 34117 (376 volumes), 35360 (170), 26010 (129), 26002 (82), 44430 (16),
  53997 (13). Brightness, density, artefacts and dead regions differ a lot between
  scrolls.
- **Orientation:** z (the TIFF page axis) is the scroll's long axis in every volume.
  The sheet normal lies in the xy plane (|n_z| < 0.3 in 93% of volumes, never along
  z). XY slices show curved arcs of the spiral; side slices show near-vertical
  wavy lines. Scroll 44430 is more tilted. Volumes are native-grid crops, not
  randomly rotated.
- No physical voxel spacing is stored (TIFF resolution 1/1).
- Scripts and outputs: `scripts/audit_dataset.py` (writes `outputs/eda/audit.csv`)
  and `scripts/sheet_orientation.py`. The figures are in `outputs/eda/`.

## Metric findings

Score = 0.30·Topo + 0.35·SurfaceDice(tolerance 2) + 0.35·VOI, averaged per volume.
Ignored voxels are zeroed in both prediction and GT first, so **predictions inside
label 2 cost nothing**.

- SurfaceDice measures position. It tolerates thickness errors.
- VOI measures splits and merges of connected components, computed on the union of
  foreground. It is very sensitive to thickness and to shifts of 1 voxel. An
  isolated false blob or a missed sheet does not affect it.
- Topo counts location-matched components, tunnels and cavities in 8 octant tiles.
  One speck or pinhole is a whole feature, so it punishes these heavily.
- **Oracle** (`scripts/oracle_thickness.py`, 12 volumes): the GT with correct position
  but wrong thickness scores 0.56 when thinned to about 1 voxel and 0.73 when
  thickened to about 5 voxels. **Thickness matters about as much as anything the
  winners reported.** Recovering thickness with naive `skeletonize` failed (0.40)
  because it produces strands, not surfaces.
- An empty prediction scores 0.203 locally on the public test volume.

## Submission pipeline

- This is a code competition, so a Kaggle notebook must run on the hidden test set
  (about 120 volumes, internet off). Code is in `kaggle/submission/`; the README
  there lists the commands.
- Late submissions are **accepted and scored**. Smoke test (empty prediction, notebook v3,
  ref 59392501): public 0.19363 / private 0.19895. Scoring took about 2.4 h (13:17 → ~15:40).
- Kaggle gotchas: data mounts at `/kaggle/input/competitions/<slug>`, and
  `imagecodecs` is missing, so TIFFs are read with PIL.

## Competition landscape (see EXTERNAL_SOURCES.md)

- The top 20 private scores span 0.609–0.627. All top teams used nnU-Net plus heavy
  post-processing (remove small components, close or plug holes, height-map
  patching, multi-threshold un-merging).
- 1st place: post-processing added +0.031, touching sheets stayed unsolved, and
  higher thresholds plus logit fusion would have done better on the private set.
- 2nd place: a medial-surface loss raised Topo but lowered SurfaceDice.

## Ideas / experiments to try

Status: `todo` / `running` / `done (result)` / `dropped (why)`.

| Idea | Why | Status |
|---|---|---|
| Hold out whole scrolls for validation (e.g. 44430 + 53997, or 26002) | Fairer generalisation estimate than a random volume split | todo |
| Restricted augmentation (rotations about z + flips) vs all 3D rotations / axis swaps | z is always the scroll axis; swapping axes creates unrealistic sheet orientations | todo |
| Tell the model which way is z, e.g. anisotropic patch or no z-swapping, vs treating axes as equivalent | Scan artefacts and sheet direction follow the z axis | todo |
| Thickness-calibrated output: predict distance to sheet centre, render sheets at the label thickness (~3 voxels) | Oracle shows thickness errors cost 0.27–0.44 | todo (first measure the baseline's thickness error) |
| Tune threshold vs thickness directly | Cheap; the winners did this implicitly | todo |
| Post-processing: remove small components, plug holes (standard, cite 1st place) | Known +0.03 gain | todo |
| Hard-example sampling near close or touching sheets | Merges hurt VOI and Topo | todo, details below |
| Separating touching sheets | Unsolved by the winners | todo |
| Exploit label-2 regions: no penalty there, so avoid conservative suppression | Predictions in ignored regions are free | todo |
| Run a public pretrained model as a reference only (cite it) | Calibrate our validation against a known leaderboard score | todo |
| Affinity / "same-sheet" output head, split merges by watershed (from connectomics, Lee et al. 2017) | Targets merges directly | idea |
| Signed-distance regression head (same idea as thickness calibration) | Dense training signal; ridge gives the sheet centre | idea |
| Surface-normal auxiliary head | Cue for separating touching sheets | idea (least proven) |
| Skeleton Recall / cbDice auxiliary loss | Cheap topology loss; caveat: built for tubes, not sheets; 2nd place saw SurfaceDice drop | idea |
| Transformers / Mamba / medical foundation models | Survey: no clear gain over a tuned nnU-Net, data-hungry, anatomy-pretrained | dropped (time budget, weak evidence) |

## Training runs

| Run | Config | Data | Status |
|---|---|---|---|
| `nnref` (tmux) | Stock nnU-Net v2.8.1 ResEnc-M, patch 160³, batch 2, default 1000 epochs × 250 steps, default aug and loss, CTNormalization, label 2 = ignore | fold 0: 707 train / 79 val (`data/splits.json`) | started 2026-12-05 15:08, ~54 s/epoch, ETA ~06:30 on 12-06 |

Attach with `tmux attach -t nnref` (detach with Ctrl-b d). Resume after a crash with
`scripts/train_nnunet_ref.sh --c`. Training curve:
`data/nnunet/results/Dataset001_Vesuvius/*/fold_0/progress.png`.

### Note: hard-example sampling and locating errors (2026-12-05)

Origin: HANDOVER.md "Previous hypotheses" #1. Training crops are placed at random (no
grid), so the lever is the rule for **where crop centres are drawn**. Currently 1 of 2 crops
per batch is centred on a random label-1 voxel and 1 is fully random. Idea: bias centres
towards places where merges happen, then compare against uniform sampling at the same
step budget.

Errors can be located deterministically, because the GT sheets are separate components:
- **Merge (bridge):** a predicted connected component that overlaps two or more GT
  components. To find where: assign every predicted voxel to its nearest GT component
  (EDT feature transform, `scipy.ndimage.distance_transform_edt(return_indices=True)`).
  Adjacent predicted voxels assigned to different GT components form the bridge.
- **Split:** a GT component covered by two or more predicted components. The gap between
  them is the break.
- **Spurious specks and holes:** the scorer's Betti matching returns *birth coordinates*
  of unmatched features (`input1_unmatched_birth_coordinates` etc. in `toposcore.py`).
  These give their locations directly from the metric code.

Two ways to get hard regions for sampling:
1. **Labels only, no model needed:** places where two different GT sheets come within
   k voxels of each other. Cheap and leak-free.
2. **Model errors:** merges and splits predicted by a trained model on *training* volumes.
   Ideally use out-of-fold predictions, because a model is over-optimistic on data it trained
   on. **Never mine the validation volumes for training.**

## Decisions log

- 2026-12-05: Validation = 10% random volumes stratified by scroll, seed 42 (79 val), chosen
  to approximate the leaderboard. Not yet checked: spatial overlap between volumes.
- 2026-12-05: Reference nnU-Net trains on the split, not on all data, so it can be scored
  locally. The final submission model may be retrained on all 786 volumes.
- 2026-12-05: Patch 160³ (user), matching the 2nd-place model for comparison. The planner
  default was 128³.
- 2026-12-05: Deprecated volumes excluded from training and validation.
- 2026-12-05: The submission notebook is built from `kaggle/submission/infer.py`,
  so the same code runs locally and on Kaggle.
