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
- Scripts and outputs: `experiments/data_audit/audit_dataset.py` (writes `outputs/eda/audit.csv`)
  and `experiments/data_audit/sheet_orientation.py`. The figures are in `outputs/eda/`.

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
- **Oracle** (`experiments/oracles/oracle_thickness.py`, 12 volumes): the GT with correct position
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
- **Model submission pipeline (2026-12-06):** our own standalone inference (`vesuv/inference.py`,
  no nnunetv2 dependency): rebuild the ResEnc net from plans.json, CTNormalization, crop to the nonzero
  bbox, sliding window 160³ step 0.5 with Gaussian blending and 8-flip mirror TTA. Validated against
  `nnUNetv2_predict`: 99.995% voxel agreement at thr 0.3. **The crop matters:** images have a 3-voxel
  zero frame that nnU-Net crops away; predicting without the crop dropped agreement to 95%.
  - Kaggle dataset `mgabor922/vesuv-model-ref` (private): fp16 weights with duplicate decoder.encoder.*
    keys dropped (406 MB), plans.json, code, and wheels (cc3d cp313, dynamic-network-architectures).
  - Notebook v4: T4×2, one thread per GPU, ~100 s per volume per GPU, so ~1.7 h for 120 volumes.
  - Local end-to-end check on 4 val volumes: 0.6068 vs 0.6066 from `eval_pp.py`.
  - **Submission 59455924** (ref model + thr 0.3 + cc20k + watertight; val 0.611): **public 0.5735 /
    private 0.5916**. For comparison, 1st place 0.627 private, the 20th-ranked team about 0.609.

## Competition landscape (see EXTERNAL_SOURCES.md)

- The top 20 private scores span 0.609–0.627. All top teams used nnU-Net plus heavy
  post-processing (remove small components, close or plug holes, height-map
  patching, multi-threshold un-merging).
- 1st place: post-processing added +0.031, touching sheets stayed unsolved, and
  higher thresholds plus logit fusion would have done better on the private set.
- 2nd place: a medial-surface loss raised Topo but lowered SurfaceDice.

## Fast iteration set (done 2026-12-07)

`configs/splits.json["val_quick"]`: 14 val volumes (34117: 6, 35360: 3, 26010: 2, 26002/44430/53997: 1).
Use with `experiments/postprocessing/eval_variants.py --quick`. Chosen by stratified sampling over scroll and baseline-score
quantiles, picking from 5000 draws the subset whose results best match the full 79 on existing per-volume
scores (`pp_eval*.csv`): baseline level error 0.0001, gains vs default within 0.002. Rank swaps only
among variants that are tied (<0.001) on the full set. It was selected using these same results, so
re-check agreement on the next full run.

### Original note

Full evaluation (79 val volumes × several variants with the official scorer) takes 30–60 min per idea,
which is too slow for trying things out. Set up a two-stage process:
1. **Quick set:** ~12 val volumes, fixed list saved in `configs/splits.json` (`"val_quick"`). Chosen
   stratified by scroll and covering the score range (easy/hard), and **checked** so that its
   baseline score and ranking of known variants (thr 0.5 vs 0.3+cc20k+watertight, ridge) match the full
   set. Fewer scorer workers per variant, more variants in parallel. Target: <5 min per idea.
2. **Full set (79):** only for ideas that look promising on the quick set, and for final numbers.
- Also keep `eval_pp.py --n_vols` for ad-hoc subsets, but use the fixed quick list for comparability.
- Caveat to report: the quick set is noisy (±0.01 is within noise), so only large effects can be
  trusted there.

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
| `nnref` (tmux) | Stock nnU-Net v2.8.1 ResEnc-M, patch 160³, batch 2, default 1000 epochs × 250 steps, default aug and loss, CTNormalization, label 2 = ignore | fold 0: 707 train / 79 val (`configs/splits.json`) | **done** 2026-12-06 06:42. nnU-Net val Dice 0.588. **Official val score 0.578** (raw argmax, no PP): Topo 0.256, SurfaceDice 0.869, VOI 0.562. |
| `nndist` (tmux) | **Idea A**: reference recipe + distance-to-sheet regression head (`experiments/trainers/nnUNetTrainerDist.py`, a subclass of the stock trainer). Extra output channel: sigmoid → clipped EDT to the nearest label-1 voxel / 4, smooth-L1 (β 0.1), weight 1.0, full resolution only. Loss masked within 4 voxels of label 2 and of the crop border. Target computed exactly on the GPU (separable min-plus, 3.6 ms per batch; checked against scipy EDT). | same fold 0 | started 2026-12-06 16:05, 1000 epochs, ~55–66 s/epoch, ETA ~09:00–11:00 on 12-07. The weight 1.0 is untuned. |
| `nntol` (tmux) | **Tolerant recall loss** (`experiments/trainers/nnUNetTrainerTolRecall.py`): reference recipe + 0.5 × mean over GT sheet voxels of −log(maxpool3(p_surface)), full resolution. Each labelled sheet voxel must have a confident prediction within 1 voxel. Targets the holes/gaps in our sheets (median ~600 per volume) while tolerating the ±1-voxel label noise. Weight 0.5 untuned. | same fold 0 | **done** 2026-12-08 13:38. Val 0.593 at best thr (0.4) vs reference 0.611: negative, see below. |

Launch/resume: `experiments/trainers/train_dist.sh [--c]`. It also symlinks the trainer into the nnU-Net
package. nnU-Net's built-in end-of-training validation is skipped for this trainer (it assumes
2 output channels); inference will need our own script that also exports the distance channel.
Attach with `tmux attach -t nndist` (detach: Ctrl-b d). Training curves:
`data/nnunet/results/Dataset001_Vesuvius/<trainer>__nnUNetResEncUNetMPlans__3d_fullres_160/fold_0/progress.png`.

### Reference model diagnosis (val, raw argmax; `experiments/diagnostics/diag_preds.py`)
- Predicted sheets are **too thick**: 3.8 vs 3.1 voxels in GT; foreground voxels 1.13× GT.
- **Specks dominate Topo:** median 17 predicted components vs 7 in GT. 9 of them are under
  1000 voxels, and about 5 per volume overlap no GT sheet.
- Merges are rare (0.35 per volume); splits average 1.9 per volume.
- Per scroll: 26010 is best (0.68); 26002 (0.48) and 35360 (0.51) are worst.
- Inference takes about 11 s per volume on the A100 (`experiments/legacy/predict_with_nnunet.sh`). Probabilities are in
  `outputs/val/nnref_pred/`.
- Scoring scripts: `scripts/evaluate.py --masks` (a directory of tifs) and `experiments/postprocessing/sweep_threshold.py`
  (threshold × min-component-size sweep on probabilities).

### Error viewer (`experiments/viewers/error_viewer.py`)
- `find` locates specks, merges (bridge voxels), splits, holes and cavities. Holes and cavities
  come from the scorer's own Betti matching. It saves fixed crops to `outputs/viewer/cases.json`
  (12 cases from 10 val volumes).
- `render` draws each crop in 3D at an angle plus a CT slice, one column per prediction variant.
  Predictions are coloured by their best-matching GT sheet, so a merge shows as one colour on two
  sheets, a split as two colours on one sheet, and black means no GT overlap. Re-render the same
  cases after each post-processing change.
- First observations (raw vs min_cc=1000), viewed only, not scored:
  - Removing small components visibly cleans messy volumes (vol 3188147679: 53 → 10 components).
    Its score effect comes from the sweep below.
  - The biggest "speck" (109k voxels, vol 677662996) is a **clearly visible papyrus sheet left
    unlabelled inside the label-0 region**, so GT is incomplete in places. Correct predictions get
    penalised, and size filtering cannot fix this.
  - The merge example absorbs a whole thin GT sheet into its neighbour, not a thin bridge.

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

### Threshold × min-component sweep, reference model (79 val; `outputs/val/nnref_sweep.csv`)

| thr | min_cc 0 | 1000 | 20000 |
|---|---|---|---|
| 0.4 | 0.587 | 0.591 | **0.594** |
| 0.5 (= argmax, used for the 0.578 headline) | 0.578 | 0.583 | 0.583 |
| 0.6 | 0.559 | 0.563 | 0.566 |
| 0.7 | 0.539 | 0.544 | 0.546 |

- **A lower threshold is better**, against the thickness intuition. Raising it thins the sheets but punches
  holes, so Topo falls from 0.28 to 0.16 while VOI barely moves. The best value is at the edge of the
  grid, so 0.15–0.3 is being swept now (`outputs/val/nnref_sweep_low.csv`). 1st place used 0.20–0.26.
- Removing small components gives a modest gain: +0.004–0.008, mostly through Topo.
- Lower thresholds (`outputs/val/nnref_sweep_low.csv`):

  | thr | min_cc 0 | 20000 |
  |---|---|---|
  | 0.15 | 0.589 | 0.594 |
  | 0.20 | 0.592 | 0.600 |
  | 0.30 | 0.595 | **0.601** |

  The optimum is about 0.3 with min_cc 20000 (0.601, +0.023 over the default). The curve is flat between 0.2 and 0.4.

### Where the score is lost (reference model, thr 0.5, 79 val)

Points lost per component, summing to 1 − 0.578 = 0.422:

| Component | Points lost | Main cause |
|---|---|---|
| **Topo** (w 0.30) | **0.223** | Holes (dim 1): 35.6k extra predicted vs 953 in GT, **6 matched**, so F1 = 0 in almost every volume. Components (dim 0): 14.2k predicted vs 2.3k GT, F1 0.23. |
| VOI (w 0.35) | 0.154 | Split and merge about equal (1.36 / 1.30) |
| SurfaceDice (w 0.35) | 0.046 | Mostly a few bad volumes |

**How we found it (2026-12-06):**
1. Split the lost points per metric component. Topo was the largest loss (0.223 of 0.422).
2. The scorer's per-dimension counts showed 35.6k extra predicted holes (6 matched) and 14.2k
   pieces against 2.3k in GT, although the 3D renders looked like clean sheets.
3. Hypothesis: the scorer uses a stricter connectivity than our 26-connected counting.
   *Provenance: we had read the 1st-place write-up, whose step 3 adds voxels so every 2×2×2
   neighbourhood is "6-connected watertight". This almost certainly prompted the check, so the
   idea is theirs.*
4. Checked on our data: predictions have far more 6-connected than 26-connected pieces
   (vol 11460685: 13 vs 71); GT is identical under both (10/10). We inferred the scorer's 6-connectivity
   from these counts; we did not read the Betti-Matching C++ code.
5. Wrote our own plug (`vesuv/postprocess.py`; 1st-place code not used) and scored it.

**Root cause:** the scorer's Betti matching treats foreground as **6-connected** (face neighbours
only). Predicted sheets are often joined only through edge or corner neighbours, so one sheet becomes
many 6-components, and each diagonal-only joint also opens a 1-voxel tunnel that counts as a hole.
GT labels are 6-watertight.

**What is ours vs prior work.** The fix is the 1st-place idea and must be cited as such. Ours: the
diagnosis that the same diagonal contacts also *fragment* sheets (Topo dim 0, and probably VOI splits),
not only "small holes", and the measured size of the effect on a stock nnU-Net. This is analysis, not a
novel method.

**Renders** (`experiments/viewers/render_diag_contacts.py` → `outputs/viewer/diag_contacts/`): 24×24 z-slice
zooms coloured by 3D 6-connected piece; red circles mark plugged voxels. Observations:
- The breaks sit where the prediction **thins to a 1-voxel staircase** on a slanted sheet, while
  GT is about 3 voxels thick there. Thinness, not only slant, causes them.
- Many in-slice diagonal steps are still 6-connected through neighbouring slices; only some are
  real breaks.
- Vol 60272894: 100 → 15 six-connected pieces after plugging (GT 7). Vol 1679790444: 753 → 584,
  so the edge plug alone is not enough (corner contacts are not handled yet).
- Untested hypothesis (user): breaks concentrate where the sheet normal is oblique to the voxel axes.

![diagonal contacts, vol 60272894](../docs/figures/diag_contact_60272894.png)

*Vol 60272894, one z-slice, 24×24 voxels. Colour = 3D 6-connected piece (face neighbours only,
as the topology score counts). Left: GT, a ~3-voxel-thick slanted band. Middle: the raw prediction
(thr 0.5) thins to a 1-voxel staircase. Most steps still connect through neighbouring slices
(blue), but the pink voxel is a separate piece for the scorer. Over the whole volume the prediction
has 12 pieces with diagonal contact allowed but 100 with faces only (GT: 7). Right: after the
edge-diagonal plug, red circles mark the added voxels. The staircase is face-connected and the
volume drops to 15 six-connected pieces.*

Contact types: an **edge contact** means two voxels differ by one step in two axes (they share an
edge); a **corner contact** means they differ in all three axes (they share only a corner point).
The current plug handles edge contacts only.

![merge example, vol 677662996](../docs/figures/merge_677662996.png)

*Merge example from the error viewer (`experiments/viewers/error_viewer.py`). Sheets are seen edge-on and GT
sheets are coloured in order along the normal. The thin orange GT sheet between blue and purple is
missing from the prediction: the blue predicted piece covers both GT sheets, a merge that VOI
penalises.*

Probe on 6 volumes (`experiments/diagnostics/plug_probe.py`):
- **Plug** (add the higher-probability voxel wherever two foreground voxels touch only across an
  edge, 3 plane pairs): 0.574 → **0.610** mean. Dim-0 components drop from 94 to 36, about the GT
  count. Corner diagonals are not handled yet, and holes *increase* (301 → 448) because the joined
  pieces now enclose gaps.
- **6-dilation:** 0.600. Holes drop from 301 to 2, but SurfaceDice falls about 0.04 from thickening.
- Next step: plug edge and corner diagonals, then fill only the tiny 1-voxel holes without thickening.

### Post-processing evaluation, all 79 val (`experiments/postprocessing/eval_variants.py` → `outputs/val/pp_eval.csv`)

| Variant | Score | Topo | SDice | VOI | pieces pred / GT | holes pred / GT (matched) |
|---|---|---|---|---|---|---|
| thr 0.5 (default) | 0.578 | 0.256 | 0.869 | 0.562 | 179 / 29 | 450 / 12 (0.08) |
| thr 0.3 + remove <20k | 0.601 | 0.321 | 0.875 | 0.567 | 119 / 29 | 197 / 12 |
| + edge plug | 0.610 | 0.353 | 0.875 | 0.567 | 101 / 29 | 265 / 12 |
| **+ watertight (edge + corner)** | **0.611** | 0.354 | 0.875 | 0.567 | 100 / 29 | 267 / 12 (0.03) |

(Piece and hole counts are summed over the scorer's 8 octant tiles and averaged per volume.)
- The watertight plug adds about +0.010. Corners add almost nothing (+0.0004); edge contacts were the
  real problem. VOI and SurfaceDice are unchanged and thickness is unchanged (the plug adds <0.1% voxels).
- **Pieces are now mostly fixed:** median 4 extra per volume. The mean (71) is driven by a few volumes:
  the top 5 hold 51% of the extra pieces (e.g. vol 628488599: 1031 vs 42).
  Probe (`experiments/diagnostics/probe_leftovers.py`): in vol 26894125 the prediction is 10 pieces before the scorer
  removes label-2 voxels and **100 after**. Predictions extend into ignored regions, and the mask cuts
  them into slivers. This is the "label 2 issue" from the 2nd-place write-up. We cannot see label 2 at
  test time (only the 3-voxel border).
- **Holes are now the main Topo loss:** median 131 extra per volume, and plugging *increased* them
  (197 → 267) because joined pieces now enclose gaps. Next step: per-sheet hole filling, e.g. 1st
  place's closing r=3, height-map patching and fill_holes (to be cited).

Cited closing / fill_holes on top (`outputs/val/pp_eval_close.csv`, 79 val):

| Variant | Score | Topo | SDice | holes pred |
|---|---|---|---|---|
| thr0.3 + cc20k + watertight (previous best) | 0.6108 | 0.354 | 0.875 | 267 |
| + fill_holes | **0.6115** | 0.357 | 0.875 | 267 |
| + per-sheet closing r=3 | **0.6115** | 0.358 | 0.873 | 260 |
| + closing + fill_holes | 0.6110 | 0.357 | 0.873 | 260 |

- **Both are negligible (≤ +0.0007, within noise).** Closing r=3 removes only about 7 of ~255 extra holes per
  volume and costs a little SurfaceDice. So the remaining holes are **larger than radius 3**,
  i.e. real gaps in the predicted sheets, not pinholes.
- Prior-work baseline frozen at **0.611** (thr 0.3 + remove <20k + watertight plug). Height-map
  patching (1st place) is not tried; the author said it gave little ("not many holes like that").
- This motivates our own ideas: the remaining Topo loss sits in large holes and gaps.

### Idea #2 (ours): thickness re-rendering from the probability ridge — negative result (2026-12-06)

Method (`vesuv/postprocess.py`: `ridge_surface`, `render_from_ridge`): smooth the probability (σ=1);
for voxels > 0.3, take the sheet normal as the Hessian eigenvector with the most negative eigenvalue;
keep voxels that are a local maximum along it (the ridge); redraw everything within radius r of the
ridge; then cc20k + watertight as in the baseline.

20 val volumes (`outputs/val/pp_ridge20.csv`; the baseline scores 0.6285 on this subset):

| Variant | Score | Topo | SDice | VOI | pieces | holes | fg ratio |
|---|---|---|---|---|---|---|---|
| baseline (thr 0.3) | **0.6285** | 0.386 | 0.883 | 0.582 | 124 | 377 | 1.35 |
| ridge r=1 | 0.6148 | 0.341 | 0.887 | 0.577 | 163 | 190 | 1.04 |
| ridge r=1.5 | 0.6161 | 0.344 | 0.888 | 0.578 | 131 | 177 | 1.34 |

- Thickness becomes right (fg ratio 1.04) and holes halve, but **pieces increase** (the ridge is patchy
  where the model is unsure) and **VOI does not improve**. Net −0.014.
- **Why VOI did not improve** (`experiments/diagnostics/probe_ridge_offset.py`, 6 volumes): the ridge is often not
  at the GT centre. Of the ridge voxels, ~70% are inside GT but mostly on its outer layer, and ~30% lie
  1–2 voxels outside it. The r=1 rendering covers only 66% of GT voxels. The model's probability peak is
  offset from the label's centre by about 1 voxel, so a thin, exactly sized sheet misses the label.
  A thick mask hedges this position uncertainty, which is why low thresholds (0.2–0.3, as 1st place)
  win.
- Lesson: **thickness calibration only pays if the centre is localised to under 1 voxel.** The oracle
  assumed perfect position. This is exactly what idea A's distance head is trained for. Re-test
  ridge/level-set rendering on the distance channel when that run finishes.

### Idea #1 (ours): persistence-guided hole fill — works mechanically, no score gain (2026-12-06)

Method (`persistence_fill` in `vesuv/postprocess.py`): cripser (cubical Ripser 0.0.39,
V-construction = face connectivity like the scorer) on `1 − prob`, about 16–22 s per 320³ volume on CPU.
Holes alive at thr 0.3 that die within `delta` lower are filled with their local band region
(thr − δ < p ≤ thr, containing the death voxel). Guard rails: size ≤ 2000 voxels, touching one sheet only.

- 1 volume: **267 of 274** holes at thr 0.3 are weak (they close within a 0.05 threshold drop).
  Filling cuts the scorer's hole count from 345 to 94 (δ 0.05) or to 76 (δ 0.1), adding only 600–3600 voxels,
  but the **score is unchanged** (0.6604 → 0.6605).
- **Why:** Topo per dimension is F1 = 2·matched / (pred + gt). With ~0 matched holes, F1 for holes
  is 0 whether we predict 345 or 94 holes. Fewer false holes only help if they reach **exactly 0** in a
  volume whose GT also has 0 (the dimension then drops out of Topo). 30 of 79 val volumes have GT
  holes = 0; the oracle gain of zero holes there is **+0.020 at most**.
- GT itself has holes in many volumes (median 1, 90th percentile 13). These are created by the ignore mask
  and octant tiling cutting clean sheets, so the remaining hole F1 is about matching those artefacts.
- Correction to earlier notes: "holes are the main Topo loss" was misleading. The hole term
  is ~0 almost everywhere and hard to move. **Pieces F1 (mean ~0.6) is the movable part of Topo.**
  Persistence also shows 56 of 74 pieces in a volume are weak (they merge with another piece within a
  0.05 threshold drop), i.e. fragments that could be reconnected if we can tell same sheet from
  neighbouring sheet.

### Idea A result: distance-to-sheet head — negative result (2026-12-07, 79 val, `outputs/val/dist_eval.csv`)

Inference: `experiments/trainers/predict_dist.py` (our standalone inference, 3 output channels). The distance channel
is learned well (MAE 0.21 voxels against the true distance on one volume).

| Model / rendering | Score | Topo | SDice | VOI | fg ratio |
|---|---|---|---|---|---|
| Reference model, thr 0.5 | 0.5776 | 0.256 | 0.869 | 0.562 | 1.13 |
| Reference model, baseline PP (thr 0.3 + cc20k + watertight) | **0.6108** | 0.354 | 0.875 | 0.567 | 1.38 |
| Dist model, thr 0.5 | 0.5805 | 0.264 | 0.871 | 0.562 | 1.14 |
| Dist model, baseline PP | 0.6101 | 0.351 | 0.876 | 0.567 | 1.39 |
| Dist model, render d ≤ 0.75 | 0.5940 | 0.341 | 0.843 | 0.562 | 0.98 |
| Dist model, render d ≤ 1.0 | 0.6013 | 0.345 | 0.860 | 0.562 | 1.21 |
| Dist model, render d ≤ 1.25 | 0.6025 | 0.349 | 0.863 | 0.560 | 1.49 |
| Dist model, p > 0.3 OR d ≤ 1.0 | 0.6093 | 0.351 | 0.875 | 0.565 | 1.42 |

- **The auxiliary head does not improve segmentation:** 0.6101 vs 0.6108 (tie, within noise).
- **Distance rendering is worse than threshold rendering.** Getting thickness right (d ≤ 0.75 gives 0.98× GT
  volume) does not raise VOI (0.562 at every setting) and lowers SurfaceDice and Topo (more holes).
- Combined with the ridge result: **VOI is insensitive to thickness calibration for our models.** The
  oracle's +0.27–0.44 assumed perfect position; with ±1 voxel position uncertainty, thinner sheets swap
  prediction-only voxels for GT-only voxels. Thickness is **not** the lever we hypothesised.
- Quick set check on these new results: same ordering as full except d ≤ 1.0 vs d ≤ 1.25 (full: 0.601/0.603,
  quick: 0.599/0.592). Differences < ~0.01 on the quick set are noise, as expected.

### Ceiling tests for piece repair (20 val volumes, baseline 0.6285)

| Oracle (uses GT, best case only) | Score | Δ | pieces pred / GT |
|---|---|---|---|
| **Fragment stitching**: fill gaps (≤ ~20 vox) between predicted pieces lying on the same GT sheet (`experiments/oracles/oracle_stitch.py`) | 0.6306 | **+0.002** | 123 / 28 |
| **Drop false pieces**: remove predicted pieces (after the ignore mask) that touch no GT sheet (`experiments/oracles/oracle_pieces.py`) | 0.6424 | **+0.014** | 81 / 28 |

- Stitching is **not worth building**: our prediction splits only 0.6 GT sheets per volume. The surface
  continuation idea (user's, brainstormed 2026-12-06) is shelved on this evidence.
- About 12 pieces per volume (~20k voxels) touch no GT sheet: unlabelled real sheets (cf. vol 677662996),
  ignore-mask slivers and false positives. Even perfect removal gains only +0.014, and it cannot be done
  without GT.
- Still ~81 pieces vs 28 in GT after the oracle: the rest come from the scorer's octant tiling and 6-connectivity
  of pieces that do overlap GT. The remaining Topo gap is mostly a **metric/annotation artefact**, so
  further post-processing gains look small. Effort should go to the model (idea A) and the submission.

### Ceilings for merge splitting (ideas C/E) and annotated-region prediction (#3) — quick set, 14 vols

`experiments/oracles/oracle_merge_ignore.py` → `outputs/val/oracle_merge_ignore_quick.csv`

| Oracle (GT-based best case) | Score | Topo | VOI | VOI split | VOI merge |
|---|---|---|---|---|---|
| baseline | 0.6106 | 0.347 | 0.566 | 1.342 | 1.240 |
| ~~merge oracle (voxel cut)~~ — **buggy, see below** | ~~0.6015~~ | | | | |
| ignore oracle: cut with the true annotated region, then remove small pieces | 0.6153 | 0.362 | 0.566 | 1.340 | 1.241 |

- **Correction (2026-12-07, prompted by the user):** the first merge oracle was wrong and lowered the score,
  which a correct ceiling cannot do. Bug 1: its "border" test also fired against empty space, shaving the
  whole outer surface of merged pieces (pieces 155 → 260). Bug 2 (after the fix): cutting a bridge in the
  middle leaves stubs that become separate pieces inside the scorer's octant tiles. A version that deletes
  bridge material (voxels > 2 from GT in merged pieces) passes synthetic tests (bridge: 0.887 → 0.898 =
  never-bridged; touching sheets: 0.508 → 0.907) but still fragments real sheets where the prediction
  extends past the annotated sheet end (0.6045, pieces 266). **Voxel-editing ceilings have side effects.**
- **Clean measurement instead** (`experiments/oracles/merge_voi_cost.py`, quick set): keep every voxel, only relabel
  predicted pieces covering ≥ 2 GT sheets to their nearest GT sheet, and recompute VOI exactly as the
  scorer does. VOI 0.5662 → 0.5680 (merge term 1.240 → 1.168, split term 1.342 → 1.395), i.e. **+0.0007 score**.
  Merges are rare (0.43 merged pieces per volume). Their Topo effect is bounded by a few piece
  matches per merged volume, estimated at ≲ +0.002. **Conclusion unchanged: ideas C/E have no meaningful ceiling,
  but now it is properly measured.**
- Other ceilings re-checked for the same failure mode: the stitch oracle only *adds* GT voxels and the
  drop-pieces oracle only removes whole pieces (both behaved sensibly, ≥ baseline); the hole ceiling was
  analytical. No voxel-cutting there.
- Annotated-region prediction (#3) has a ceiling of +0.005. Not worth a training run; metric gaming anyway.
- **Why VOI "merge" is 1.24 although merges are rare:** VOI is computed on the union of pred and GT foreground.
  Predicted-only voxels (40% of the union) are all GT background, a single GT label spanning every predicted
  piece. That makes H(PR|GT), the "merge" term, large. Likewise GT-only voxels (15%) are all PR background,
  which inflates the "split" term. **Both VOI terms are dominated by voxel position/thickness disagreement, not
  by topology.** Thinning trades one term for the other (ridge, distance results). Only better localisation
  lowers both.
- Conclusion: post-processing for this model is effectively exhausted. The remaining lever is
  localisation accuracy of the model itself.

### Where the remaining score is (2026-12-07, quick set, reference model + baseline PP = 0.6106)

`experiments/oracles/gap_decomposition.py`, `experiments/diagnostics/piece_anatomy.py`, `experiments/oracles/oracle_slivers.py`

**Voxel composition of pred ∪ GT:** agree 45% | pred-only within 2 vox of GT 27% | pred-only far (>2)
12% | GT-only within 2 vox of pred 11% | GT-only far (missed) 6%.

| Fix with GT (voxel oracle; Topo column unreliable for voxel edits) | VOI | SDice |
|---|---|---|
| baseline | 0.566 | 0.881 |
| fix extra (remove pred > 2 vox from GT) | 0.574 | 0.951 |
| fix missed (add GT > 2 vox from pred) | 0.558 | 0.933 |
| **fix near band (within 2 vox: replace by GT)** | **0.862** | 0.968 |
| GT shifted by 1 voxel | 0.634 | 1.000 |

- **VOI is almost entirely the ±2-voxel position band**, not missing or extra sheets. A *perfect* prediction
  shifted by 1 voxel only reaches VOI 0.634. With labels only accurate to ±1 voxel, realistic VOI headroom
  is small (~+0.07 VOI ≈ +0.02 score at most).
- **SurfaceDice** headroom is split between extra far voxels (incl. unlabelled real sheets) and missed regions.
- **Topo is the largest gap** (0.35 vs 0.68 for 1-voxel-shifted GT). Anatomy of the pieces it counts
  (6-conn, per octant): GT 38 per volume, prediction 163, of which **122 are ≤ 10-voxel slivers that touch
  the ignore boundary and overlap no GT**. They are created by the scorer's own label-2 mask clipping our
  sheets that run in the unannotated region.
- **Sliver ceiling** (cut with the true label-2 mask, remove 6-connected pieces ≤ k): 0.6106 → **0.645
  (k=10) / 0.650 (k=1000)**, Topo 0.347 → 0.477, VOI/SDice unchanged. **+0.04, the biggest lever found.**
  The earlier "#3 ceiling +0.005" was wrong: it removed small pieces with 26-connectivity over the whole
  volume, where slivers stay attached diagonally or across octants to big pieces.
- The annotated region is not a fixed band around GT sheets (annotated background lies up to 21–75 vox
  from GT; ignored voxels start 1–3 vox from GT). Whether it can be predicted from the image is unknown.
  This is exploiting an annotation/evaluation artefact; report it as such. 2nd place noticed "label 2
  artefacts" but only knew the 3-voxel border.

### Proof that the "crumbs" come from the scorer's ignore mask (2026-12-07, quick set)

`experiments/diagnostics/prove_crumbs.py` → `outputs/val/crumbs_quick.csv`, renders in `outputs/viewer/crumbs/`

0. **Local scorer = Kaggle scorer:** fresh download of `sohier/vesuvius-metric-resources` →
   `leaderboard.py`/`toposcore.py` have identical MD5 to ours; demo notebook parameters identical. The
   scorer sets predictions to 0 inside label 2 (`pr_eval = np.where(ign, 0, pr_raw)`, leaderboard.py:164)
   and counts 6-connected features per octant tile (`_SPLITS = (2, 2, 2)`). It does not clean up afterwards.
1. **Crumb** = a 6-connected piece of (prediction ∧ annotated) in an octant, ≤ 10 voxels, overlapping
   no GT. **122 per volume** (GT has 38 pieces in total).
2. **99.5%** of crumbs touch the ignore boundary.
3. **Provenance:** before the scorer's mask, **96%** of crumb voxels belonged to a > 10k-voxel piece of our
   prediction (3.4% to 1k–10k pieces); only 0.5% were tiny already. **The mask creates them.**
4. **Removing exactly the crumb voxels** (nothing else): 0.6106 → **0.6474**, Topo 0.347 → 0.469,
   pieces 155 → 33 (GT 31). SDice and VOI unchanged.
5. Renders: our sheets (yellow) run along the edge of the ignored region, often an **unlabelled real sheet
   right at the annotation boundary**. The boundary clips single voxels off them (red), which survive as pieces.

![crumbs](../docs/figures/crumbs_628488599.png)

*Vol 628488599, three consecutive z-slices. Blue = ignored. Yellow = our sheet inside the ignored region
(deleted by the scorer). Green = our sheet the scorer keeps. Magenta = GT. Red = crumbs. Our sheet runs
along the annotation boundary; the jagged boundary leaves single voxels on the annotated side.*

- Interpretation: the model predicts a real sheet; the annotators drew the boundary of the annotated region
  right along it without labelling it. The evaluation cuts the sheet and counts the leftovers as false pieces.
- This accounts for +0.037 of the gap. The rest of Topo (0.47 vs 0.68 for 1-voxel-shifted GT) and VOI's
  position sensitivity are separate.

### What is left of Topo after the crumbs (2026-12-07, quick set)

`experiments/diagnostics/topo_remaining.py`, `experiments/diagnostics/gt_holes.py`, `experiments/diagnostics/pred_holes_origin.py`

Topo = weighted F1 per feature type over the 8 octant tiles: pieces (w .34), holes (w .33), cavities (w .33);
a type that appears in neither pred nor GT is dropped and the weights renormalised.

| Prediction without crumbs (14 vols, mean) | matched | predicted | GT |
|---|---|---|---|
| pieces | 24.6 | 33.1 | 30.6 |
| holes | 0.1 | 415.5 | 40.9 (median 2; one volume has 497) |

- Pieces F1 ≈ 0.77 is fine now. **The hole term is ~0 in every volume**, and that alone costs about a third of Topo.
- If holes were perfect: Topo 0.469 → 0.869. If pieces were perfect: 0.469 → 0.572.
- **All-or-nothing per volume:** where GT has 0 holes and we predict 0, the hole type drops out and Topo =
  pieces F1 (vols 602831951: 0.877, 2741330005: 0.966). With 14 predicted holes and none in GT
  (vol 1845578058) Topo is 0.476. A single predicted hole costs ~0.4 Topo there.
- **GT holes are real, not pinholes:** closing GT with r=1/2 leaves the count unchanged (40.9 → 40.7/44.5).
  We match ~none of them; even GT shifted by 1 voxel matches only 9 of 41.
- **Our holes are in our sheets, not made by the scorer:** median 618 holes before the ignore mask, 240 after
  (the mask removes many of them). So unlike crumbs, these are fixable by us.
- **Key consequence:** since we match ~0 GT holes anyway, predicting **zero** holes is never worse for
  the hole term (F1 = 0 either way where GT has holes) and gains the whole term where GT has none. On the
  full val set (crumbs present), the earlier estimate of that gain was +0.020; quick set: 4 of 14 volumes
  have 0 GT holes. The costs come from voxels added to close holes (VOI/SDice) and possible bridges.
- So far: watertight plug, closing r=3, fill_holes and persistence fill (δ 0.05–0.1) reduce holes but never
  to 0 in most volumes.

### Tolerant recall loss — negative result (2026-12-08, 79 val, `outputs/val/tol_eval.csv`)

| Model + PP (cc20k + watertight) | Score | Topo | SDice | VOI | holes pred (GT 12) | fg ratio |
|---|---|---|---|---|---|---|
| Reference, thr 0.3 | **0.6108** | 0.354 | 0.875 | 0.567 | 267 | 1.38 |
| Tol-recall, thr 0.3 | 0.5866 | 0.274 | 0.871 | 0.571 | 1814 | 1.53 |
| Tol-recall, thr 0.4 | 0.5934 | 0.293 | 0.877 | 0.567 | 1869 | 1.38 |
| Tol-recall, thr 0.5 | 0.5922 | 0.292 | 0.877 | 0.565 | 2079 | 1.24 |
| Tol-recall, thr 0.6 | 0.5877 | 0.286 | 0.871 | 0.563 | 2676 | 1.10 |

- **The opposite of the intended effect: ~7× more holes**, so Topo drops by about 0.06. nnU-Net's own val Dice rose
  slightly (0.588 → 0.595), so the voxel overlap is fine; the topology is worse.
- **Why:** the term only requires the *maximum* probability within 1 voxel to be high. The cheapest way to
  satisfy it is a **speckled band**: high values at scattered voxels, dips in between. The render shows
  blotchy probability inside sheets for the tol model vs smooth bands for the reference. The dips become
  pinholes and enclosed cavities (vol 628488599: 25 → 854 enclosed background pockets, holes 1484 → 7863
  before the scorer's mask). A max-pool based recall term rewards sparse peaks, not continuity. Lesson for the
  write-up: a continuity loss must constrain the *minimum*/all voxels along the sheet (e.g. on a smoothed or
  min-pooled prediction, or a topological loss), not the local maximum.

![speckle](../docs/figures/tol_recall_speckle_628488599.png)

*Vol 628488599, z=153. Left: CT with GT (magenta). Middle: reference vs tolerant-recall probability (white = p > 0.3).
The tol model's bands are speckled inside. Right: enclosed cavities (red) in the tol model's mask.*

### What the small blobs are, and the real ceiling of the blob filter (2026-12-09, 79 val, fold-0 model)

Plan and figures: [PHASE1_POSTPROCESSING_PLAN.md](PHASE1_POSTPROCESSING_PLAN.md). Scripts: `diagnostics/component_census.py`
(→ `outputs/val/component_census.csv`), `oracles/oracle_blob_filter.py`, `diagnostics/scorer_pieces.py`, `viewers/blob_viewer.py`.

- Per volume, 59 blobs before the filter: 12.7 ≥ 20k (sheets) and 47 smaller. Of the smaller ones, 39 lie ≥ 99% in label 2
  (irrelevant). The ~7.7 that matter: 5.8 **flicker specks** (≤ 100 voxels, max p < 0.4, in the haze between sheets), 1.1
  **border-clipped sheets** (touch the volume face, max p ≥ 0.5; they carry 89% of the GT voxels the filter discards; 35/79
  volumes), 0.75 weak fragments, 0.13 confident interior blobs.
- **Whole-blob ceilings (only delete whole blobs; GT used only by the oracles):** no filter 0.6044, 5k 0.6096, **20k 0.6108**,
  20k + rescue small blobs that carry an otherwise uncovered GT sheet 0.6118, + delete big blobs touching no GT **0.6153**.
  A perfect blob classifier is worth +0.0045 at most, and only +0.0010 of that is from small blobs. The rest is 10 big
  confident blobs in 9 volumes, mostly real but unlabelled sheets.
- Quick set: best oracle only +0.0006 (0.6106 → 0.6112). 8 of the 9 big-false volumes are not in it, so **the quick set
  cannot measure blob-filter changes**. Use all 79 with differential scoring.
- Keeping every small blob that touches GT is *worse* in some volumes (−0.009, 1105906805): a speck on an already matched sheet is an
  extra piece.
- Pieces counted by Topo after the current pipeline (quick set, per volume): 163 predicted vs 38 GT. About 120 are ≤ 10-voxel
  pieces touching only the hidden inner ignore boundary (crumbs). **The known 3-voxel outer frame creates none.** Only
  ~3.4 pieces touch neither, and ~1 of those is off-GT. Nothing else small is left for a filter to reach.
- Feature separability of "touches GT" among deleted blobs is weak (AUC 0.6–0.68; max inner distance 0.75 for blobs > 100
  voxels).
- The scorer sums per-tile (matched, pred, GT) counts and only then computes F1 (`leaderboard.py`), so a tile-cached
  differential scorer is exact. That makes the full-79 ablation feasible (~1–1.5 h for ~25 variants).

### Blob-filter ablation result (2026-12-09 evening, 79 val, fold-0 model, on top of hole closing)

`experiments/postprocessing/blob_ablation.py` → `outputs/val/blob_ablation/`. Details and the full table:
[PHASE1_POSTPROCESSING_PLAN.md](PHASE1_POSTPROCESSING_PLAN.md) section 0.
- Baseline = current pipeline (dust 20k + hole closing) **0.6164**. 50 label-free variants, exact differential scoring
  (identical to the official scorer on 8 + 79 masks).
- **Winner `contrast0.4+sliver10`: 0.6176 (+0.0012, CI +0.0005…+0.0021, 28 up / 7 down, worst −0.0087, positive on both
  scroll halves), official scorer.** (a) Also keep blobs of 500–20k voxels whose mean p minus the mean p of their 1-voxel shell
  is ≥ 0.4 (sharp, confident blobs: in practice the border-clipped sheets; 27 of 32 rescued blobs are labelled sheets). (b) Per
  scorer tile, delete ≤ 10-voxel 6-pieces touching an internal tile plane.
- No filter −0.0060; pure size/confidence rules within ±0.0006; rules deleting "unlike papyrus" big blobs lose (they mostly hit
  labelled sheets). Rescuing blobs that join a big sheet at a lower threshold hurts (−0.0008).
- The combination was picked on the same 79 volumes, so +0.0012 is optimistic.
- **Adopted 2026-12-09 22:45 (user OK):** `vesuv/postprocess.py` `filter_components` (replaces the size-only filter in the
  pipeline) + `remove_tile_slivers` (after hole closing). The pipeline reproduces the ablation winner bit for bit on all 79
  volumes (0 differing voxels), i.e. official 0.6176. Submitted as **59621068** from a separate dataset/notebook
  (`mgabor922/vesuv-model-blob`, `vesuvius-surface-submission-blob` v1; same fold-all weights byte for byte) so the pending
  hole-closing submission 59616167 was not touched. Kaggle run on the public volume: 101 s, OK.
- **Kaggle (2026-12-10):** 59621068 **private 0.61067 / public 0.58770**, vs hole closing alone 59616167 0.60924 / 0.58668
  (+0.0014 / +0.0010, matching the +0.0012 on val) and the size-filter-only final 59596414 0.59066 / 0.57236.

### Holes track, phase 1: what our holes are, ceilings, topological closing prototype (2026-12-09, 79 val, fold-0 model)

Plan and figures: [PHASE1_HOLES_PLAN.md](PHASE1_HOLES_PLAN.md). Scripts: `diagnostics/fast_betti.py`, `diagnostics/hole_census.py`
(→ `outputs/val/hole_census*.csv`), `oracles/oracle_holes.py` (→ `holes_baseline.csv`, `holes_ceiling.csv`),
`postprocessing/topo_close.py`, `postprocessing/hole_probe.py` (→ `hole_probe*.csv`), `postprocessing/hole_spot_check.py`,
`viewers/hole_viewer.py`.

- **Fast counter:** Betti numbers per scorer tile from the Euler characteristic + components (0.3 s/volume), identical to
  the scorer on 8 vols × (pred, GT). The scorer's pieces = Σ over tiles of (6-components − 1); it does not count the
  essential class.
- **Scorer formula:** when GT has 0 features in a dimension, F1 = 0.5 / (pred + 0.5) (1 hole → 0.33), not 0.
  **GT has 0 cavities in all 79 val volumes.**
- **Census (21,094 scored holes):** 60% shallow dips (close at p ≥ 0.25, median patch 2 voxels), 8% dips (0.15–0.25),
  0.5% real gaps, **32% made by the scorer's ignore cut** (our voxel erased in label 2; unreachable). 97% close with a
  radius-1 dilation. Our full mask (before the cut) has 727 holes per volume (median 371).
- **Ceilings (analytical, from counts):** baseline 0.6108 → all holes and cavities 0 where GT has none: 0.6336 (+0.0228) →
  **reachable label-free** (our holes 0, cut-made holes stay): **0.6200 (+0.0092)**; 11/30 target volumes can reach 0.
- **Topological closing (ours, after Aktouf/Bertrand hole closing):** per tile, grow by r around the mask, highest p
  first, adding only voxels with T6 = 1; peel simple points lowest p first; fill cavities. r=5: holes 267 → 88 scored
  (727 → 9 full mask), +0.32% voxels, **estimated 0.6166 (+0.0058**, CI +0.0016…+0.0108, 25 up / 8 down, worst −0.015,
  +0.0094 scroll 34117 / +0.0025 others). Official scorer on 10 vols: mean +0.025, SDice −0.0003, VOI +0.0001,
  3194326202 0.658 → 0.776. Without the cavity fill it is −0.0014: growing makes bubbles.
- The losses come from the scorer formula: filling 1–2 cavities drops a dimension that scored 0.2–0.33. In one volume,
  membranes cut into crumbs by the ignore cut.
- Dropped prototypes: hull-then-peel (makes new loops in folds: 137 → 246 holes), Gaussian smoothing of p, threshold 0.2.
  Earlier, on the 30 GT-0 vols: dilation by 1 removes holes but adds 47% voxels; persistence pinhole fill leaves 110 holes per volume.
- Ablation (about 20 variants, ~1.5 h) waits for the user's go-ahead.

### Holes ablation result: topological closing r=5, gate p ≥ 0.05 → 0.6164 (+0.0056), official, 79 val (2026-12-09)

Script `experiments/postprocessing/hole_ablation.py` (fast sweep + estimate + official). CSVs: `outputs/val/hole_ablation_{fast,est,official}.csv`.
Full tables in [PHASE1_HOLES_PLAN.md](PHASE1_HOLES_PLAN.md) section 0.
- **Official, all 79:**
  - current 0.6108;
  - tc5 0.6164;
  - tc5_w (whole volume) 0.6163;
  - **tc5_p0.05 0.6164** (+0.0056, bootstrap CI +0.0016…+0.0107, 13 up / 5 down by > 0.001, worst −0.0147, scroll
    34117 +0.0094 / others +0.0020). SDice and VOI unchanged on the 49 GT>0 volumes (0.0000 / 0.0000), 0.16% voxels
    added, 1 extra merge in 1 volume.
  - Passes all acceptance criteria.
- Holes: scored 267 → 88 per volume (median 137 → 6); our full mask 727 → 9.8 (median 371 → 5, −98.6%). GT-0 volumes at
  0 holes: 7 → 9 of 30. The rest are blocked by cut-made holes.
- The gain also comes from "almost zero": with 0 GT holes, F1 = 0.5 / (pred + 0.5).
- Losers:
  - cavity bonus lost: 2600169169, 1890409640;
  - seams turned into crumbs by the hidden ignore cut: 1842921029, 1845578058, 1128635125.
- The gate p ≥ 0.05 removes the ungated loss in 677662996 (−0.0085: a large seam across an empty gap raised VOI merge
  from 1.02 to 1.22).
- The fast estimator (exact Topo counts, SDice/VOI from the baseline) was within 0.0018 of the official score for the winner.
- Flat (within 0.0013): r 3–8, gate 0–0.1, per tile vs whole volume, persistence pre/post passes.
- Negative:
  - gate 0.2: +0.0028;
  - keep the model's own cavities: +0.0043, worst −0.025;
  - pinhole fill alone: 0;
  - tangent-plane closing: −0.0004;
  - gated dilations: Topo-only +0.001 at 12–27% voxels added;
  - meet-in-the-middle growth: more holes;
  - max-tree area closing: stopped, over 5 min per volume.
- Next step (not done, `vesuv/` is off-limits in this track): add `topo_close(radius=5, p_low=0.05)` to the pipeline after
  the blob filter, and check that numba is available in the offline Kaggle image.

## Model-side options (written 2026-12-06, to pick one run for the GPU)

Each is a change to the reference recipe (same nnU-Net ResEnc-M, 160³, 1000 epochs, same split), so it
can be compared one-to-one with the reference (0.578 raw / 0.611 with the cited PP).

| # | Idea | What it targets (from our diagnosis) | Novelty | Risk / cost |
|---|---|---|---|---|
| A | **Distance-to-sheet regression head.** One extra output channel predicts the distance (clipped at ~4 vox) from each voxel to the nearest GT sheet voxel. Loss is masked away from label-2 regions and the crop border. At inference, render sheets as `distance ≤ τ`, a level set of a smooth field. | Thickness errors (1.38× too much foreground at thr 0.3), staircase thinning to 1 voxel (source of the 6-connectivity breaks and holes). Also the basis for post-processing idea #2 (thickness re-rendering). | Distance targets are known in medical segmentation. Using them to render **metric-correct thickness and watertight sheets** here is not in any write-up we read. | Medium. Custom trainer: extra channel plus a GPU distance target from the seg crop. |
| B | **Watertight loss.** Differentiable penalty on "diagonal-only" 2×2×2 patterns in the soft prediction, so the network outputs 6-connected sheets itself. | The connectivity mismatch we diagnosed (the plug added +0.010). | High. A direct follow-on of our diagnosis; not seen elsewhere. | Higher. The soft penalty may fight the Dice loss. The expected gain is bounded by what the plug already recovers (~+0.01). |
| C | **Affinity head** (connectomics-style "same sheet?" across short offsets) plus a split step. | Merges (VOI merge 1.24). | High for this competition; borrowed from connectomics. | Highest. Needs a watershed or agglomeration step; most code. |
| D | **Orientation-aware augmentation** (rotations only about z, no axis swaps) and/or per-volume intensity normalisation. | Data findings: z is always the scroll axis; scrolls differ strongly in brightness. | Low to medium. | Low. A trainer config change only. A cheap second run if time allows. |
| E | **Hard-example sampling** near close sheets (label-based). | Merges. | Medium. | Low to medium. Changes the crop sampler. |

Recommendation: **A**. It addresses the two largest measured problems (thickness, and holes from
thinning), connects to post-processing idea #2, and gives a clean ablation (same model ± head, and
mask vs distance rendering).

## Decisions log

- 2026-12-07: **Dropped "predict the annotated region" (idea #3).** Ignore regions are wraps the annotators
  chose not to trace; which wraps is a per-volume human choice, not visible in the CT. A predictor
  would delete real, labelled sheets whenever it guesses wrong, and deleting real sheets is wrong for the
  downstream task anyway. The crumb finding (+0.037 lost by every model, unfixable without the hidden masks)
  is reported as an evaluation diagnosis instead.

- 2026-12-05: Validation = 10% random volumes stratified by scroll, seed 42 (79 val), chosen
  to approximate the leaderboard. Not yet checked: spatial overlap between volumes.
- 2026-12-05: Reference nnU-Net trains on the split, not on all data, so it can be scored
  locally. The final submission model may be retrained on all 786 volumes.
- 2026-12-05: Patch 160³ (user), matching the 2nd-place model for comparison. The planner
  default was 128³.
- 2026-12-05: Deprecated volumes excluded from training and validation.
- 2026-12-05: The submission notebook is built from `kaggle/submission/infer.py`,
  so the same code runs locally and on Kaggle.
- 2026-12-08: **Codebase restructured** (user request). `vesuv/` package = everything that produces the score
  (data, inference.Predictor, postprocess, pipeline, metric), `scripts/` = pipeline entry points (prepare_data,
  train.sh, predict, evaluate, package_kaggle_model), `experiments/` = everything else, grouped, with an index
  README. Splits moved to tracked `configs/splits.json`. Verified after the move: evaluate.py reproduces 0.6106
  on val_quick; the full Kaggle flow run locally gives 0.6108; prepare_data.py is idempotent (identical plans/split
  checksums); two experiments re-run with identical results; all experiment imports resolve.
  Pipeline order fixed as threshold → watertight → remove < 20k (the order validated at 0.611); submission
  59455924 had used remove → watertight (0.6068 vs 0.6066 on 4 volumes, i.e. equivalent).
- 2026-12-08: **Final model training started**: `scripts/train.sh all` (stock recipe, all 786 volumes, 1000 epochs),
  tmux `train_all`, 18:46, ETA ~10:00 on 12-09. nnU-Net runs a "validation" on all 786 training volumes after
  training (~2.5 h); `checkpoint_final.pth` exists before that and is all we need.
- 2026-12-09: **Final model submitted.** `checkpoint_final.pth` (epoch 1000) at 10:15. Packaged as Kaggle dataset
  `mgabor922/vesuv-model-final`, notebook version 5 (2×T4, public test volume took 80 s), submission **59596414**
  "fold all + thr0.3 + watertight + cc20k". Score: **0.591 private / 0.572 public**, the same as fold 0 within noise. This model has no held-out validation score because it
  was trained on all volumes; the leaderboard is its only measurement. For comparison, fold 0 scored 0.592 private / 0.574 public.
- 2026-12-09: **Topological hole closing adopted into the pipeline** (`vesuv/topology.py::close_holes`, radius 5,
  p ≥ 0.05, after the 20k filter; `vesuv/pipeline.py`).
  - `scripts/evaluate.py --probs outputs/val/nnref_pred --split val` → **0.6164** (topo 0.373, sdice 0.8746, voi 0.5669,
    holes 88). Identical per volume to the ablation's official run, and output bit-identical to the experiment on 6 volumes.
  - New dependency numba (pyproject; installed in `.venv` and `.venv-metric`).
  - Kaggle: `package_kaggle_model.py` ships numba 0.68.1 + llvmlite 0.50.0 cp313 wheels, tested offline in a clean
    py3.13 venv. `infer.py` installs them only if Kaggle has no numba.
  - ~10–23 s CPU per volume; the numba kernels release the GIL, so the two GPU threads overlap.
  - Experiments are pinned to `hole_radius=0` (the old baseline).
  - Kaggle (19:07–19:17):
    - dataset `mgabor922/vesuv-model-final` new version: fold all + new code + numba/llvmlite wheels;
    - notebook version 6 COMPLETE on the public test volume: 2×T4, 100 s, vs 80 s without closing. The mask has
      5 holes vs 453 in an older run's mask;
    - **submission 59616167** "fold all + … + topological hole closing r5 p0.05": **0.6092 private / 0.5867 public**
      (vs 59596414 without closing: 0.5907 / 0.5724, i.e. **+0.0185 private, +0.0143 public**).
    - Compare it with 59596414: the same fold-all model without closing, 0.591 private / 0.572 public.
    - All local numbers above are from the fold-0 model (`outputs/val/nnref_pred`, `-f 0`, made on 12-06).
