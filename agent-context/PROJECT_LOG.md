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
| `nnref` (tmux) | Stock nnU-Net v2.8.1 ResEnc-M, patch 160³, batch 2, default 1000 epochs × 250 steps, default aug and loss, CTNormalization, label 2 = ignore | fold 0: 707 train / 79 val (`data/splits.json`) | **done** 2026-12-06 06:42. nnU-Net val Dice 0.588. **Official val score 0.578** (raw argmax, no PP): Topo 0.256, SurfaceDice 0.869, VOI 0.562. |
| `nndist` (tmux) | **Idea A**: reference recipe + distance-to-sheet regression head (`vesuv_nnunet/nnUNetTrainerDist.py`, a subclass of the stock trainer). Extra output channel: sigmoid → clipped EDT to the nearest label-1 voxel / 4, smooth-L1 (β 0.1), weight 1.0, full resolution only. Loss masked within 4 voxels of label 2 and of the crop border. Target computed exactly on the GPU (separable min-plus, 3.6 ms per batch; checked against scipy EDT). | same fold 0 | started 2026-12-06 16:05, 1000 epochs, ~55–66 s/epoch, ETA ~09:00–11:00 on 12-07. The weight 1.0 is untuned. |

Launch/resume: `scripts/train_nnunet_dist.sh [--c]`. It also symlinks the trainer into the nnU-Net
package. nnU-Net's built-in end-of-training validation is skipped for this trainer (it assumes
2 output channels); inference will need our own script that also exports the distance channel.
Attach with `tmux attach -t nndist` (detach: Ctrl-b d). Training curves:
`data/nnunet/results/Dataset001_Vesuvius/<trainer>__nnUNetResEncUNetMPlans__3d_fullres_160/fold_0/progress.png`.

### Reference model diagnosis (val, raw argmax; `scripts/diag_preds.py`)
- Predicted sheets are **too thick**: 3.8 vs 3.1 voxels in GT; foreground voxels 1.13× GT.
- **Specks dominate Topo:** median 17 predicted components vs 7 in GT. 9 of them are under
  1000 voxels, and about 5 per volume overlap no GT sheet.
- Merges are rare (0.35 per volume); splits average 1.9 per volume.
- Per scroll: 26010 is best (0.68); 26002 (0.48) and 35360 (0.51) are worst.
- Inference takes about 11 s per volume on the A100 (`scripts/predict_nnref_val.sh`). Probabilities are in
  `outputs/val/nnref_pred/`.
- Scoring scripts: `scripts/score_dir.py` (a directory of tifs) and `scripts/sweep_pp.py`
  (threshold × min-component-size sweep on probabilities).

### Error viewer (`scripts/error_viewer.py`)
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
5. Wrote our own plug (`scripts/postprocess.py`; 1st-place code not used) and scored it.

**Root cause:** the scorer's Betti matching treats foreground as **6-connected** (face neighbours
only). Predicted sheets are often joined only through edge or corner neighbours, so one sheet becomes
many 6-components, and each diagonal-only joint also opens a 1-voxel tunnel that counts as a hole.
GT labels are 6-watertight.

**What is ours vs prior work.** The fix is the 1st-place idea and must be cited as such. Ours: the
diagnosis that the same diagonal contacts also *fragment* sheets (Topo dim 0, and probably VOI splits),
not only "small holes", and the measured size of the effect on a stock nnU-Net. This is analysis, not a
novel method.

**Renders** (`scripts/render_diag_contacts.py` → `outputs/viewer/diag_contacts/`): 24×24 z-slice
zooms coloured by 3D 6-connected piece; red circles mark plugged voxels. Observations:
- The breaks sit where the prediction **thins to a 1-voxel staircase** on a slanted sheet, while
  GT is about 3 voxels thick there. Thinness, not only slant, causes them.
- Many in-slice diagonal steps are still 6-connected through neighbouring slices; only some are
  real breaks.
- Vol 60272894: 100 → 15 six-connected pieces after plugging (GT 7). Vol 1679790444: 753 → 584,
  so the edge plug alone is not enough (corner contacts are not handled yet).
- Untested hypothesis (user): breaks concentrate where the sheet normal is oblique to the voxel axes.

![diagonal contacts, vol 60272894](figures/diag_contact_60272894.png)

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

![merge example, vol 677662996](figures/merge_677662996.png)

*Merge example from the error viewer (`scripts/error_viewer.py`). Sheets are seen edge-on and GT
sheets are coloured in order along the normal. The thin orange GT sheet between blue and purple is
missing from the prediction: the blue predicted piece covers both GT sheets, a merge that VOI
penalises.*

Probe on 6 volumes (`scripts/plug_probe.py`):
- **Plug** (add the higher-probability voxel wherever two foreground voxels touch only across an
  edge, 3 plane pairs): 0.574 → **0.610** mean. Dim-0 components drop from 94 to 36, about the GT
  count. Corner diagonals are not handled yet, and holes *increase* (301 → 448) because the joined
  pieces now enclose gaps.
- **6-dilation:** 0.600. Holes drop from 301 to 2, but SurfaceDice falls about 0.04 from thickening.
- Next step: plug edge and corner diagonals, then fill only the tiny 1-voxel holes without thickening.

### Post-processing evaluation, all 79 val (`scripts/eval_pp.py` → `outputs/val/pp_eval.csv`)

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
  Probe (`scripts/probe_leftovers.py`): in vol 26894125 the prediction is 10 pieces before the scorer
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

Method (`scripts/postprocess.py`: `ridge_surface`, `render_from_ridge`): smooth the probability (σ=1);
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
- **Why VOI did not improve** (`scripts/probe_ridge_offset.py`, 6 volumes): the ridge is often not
  at the GT centre. Of the ridge voxels, ~70% are inside GT but mostly on its outer layer, and ~30% lie
  1–2 voxels outside it. The r=1 rendering covers only 66% of GT voxels. The model's probability peak is
  offset from the label's centre by about 1 voxel, so a thin, exactly sized sheet misses the label.
  A thick mask hedges this position uncertainty, which is why low thresholds (0.2–0.3, as 1st place)
  win.
- Lesson: **thickness calibration only pays if the centre is localised to under 1 voxel.** The oracle
  assumed perfect position. This is exactly what idea A's distance head is trained for. Re-test
  ridge/level-set rendering on the distance channel when that run finishes.

### Idea #1 (ours): persistence-guided hole fill — works mechanically, no score gain (2026-12-06)

Method (`persistence_fill` in `scripts/postprocess.py`): cripser (cubical Ripser 0.0.39,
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

- 2026-12-05: Validation = 10% random volumes stratified by scroll, seed 42 (79 val), chosen
  to approximate the leaderboard. Not yet checked: spatial overlap between volumes.
- 2026-12-05: Reference nnU-Net trains on the split, not on all data, so it can be scored
  locally. The final submission model may be retrained on all 786 volumes.
- 2026-12-05: Patch 160³ (user), matching the 2nd-place model for comparison. The planner
  default was 128³.
- 2026-12-05: Deprecated volumes excluded from training and validation.
- 2026-12-05: The submission notebook is built from `kaggle/submission/infer.py`,
  so the same code runs locally and on Kaggle.
