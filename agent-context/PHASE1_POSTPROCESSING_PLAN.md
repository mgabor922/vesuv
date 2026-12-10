# Phase 1 plan: our own replacement for `remove_small_components`

Status 2026-12-09 22:30: **ablation done** (section 0). Winner `contrast0.4+sliver10`: **0.6164 → 0.6176 (+0.0012)**, confirmed
with the official scorer on all 79 val volumes. Sections 1–7 are the plan as written before the ablation.
Model used everywhere: the **fold-0 reference model** (`outputs/val/nnref_pred/`, trained on 707 volumes, never saw
the 79 val volumes). The fold-`all` model trained on the val volumes, so it is used only for the final submission and
never in this study. Phase 1 uses no Kaggle solutions, notebooks or discussions.

## 0. Ablation results (2026-12-09, 21:05–22:30 server time)

**Baseline changed during the study.** The pipeline now ends with hole closing (PHASE1_HOLES_PLAN.md), so every variant
here is `watertight → [blob rule] → close_holes(r=5, p≥0.05) [→ post step]`. The baseline (rule = keep ≥ 20k voxels) is
exactly `vesuv.pipeline.probability_to_mask`: **0.6164** (reproduced per volume to 2e-16).

Script: `experiments/postprocessing/blob_ablation.py`. Results: `outputs/val/blob_ablation/summary.csv` (stage 2),
`summary_stage1.csv`, `per_volume.csv`, `official_winner.csv`. Exact differential scoring: only the scorer tiles that change
are re-matched. Checked identical to the official scorer on 8 masks, and on all 79 for the winner. 50 variants, 1,097
distinct masks, ~70 min on 14 workers.

**Winner, official scorer, all 79 volumes:**

| Variant | Score | Δ | 95% CI | Topo | SDice | VOI | Vols up / down | Worst | Δ scroll 34117 / others |
|---|---|---|---|---|---|---|---|---|---|
| current pipeline (dust 20k + hole closing) | 0.6164 | | | 0.373 | 0.8746 | 0.5669 | | | |
| **contrast0.4 + sliver10** | **0.6176** | **+0.0012** | +0.0005…+0.0021 | 0.377 | 0.8753 | 0.5664 | **28 / 7** | −0.0087 | +0.0010 / +0.0015 |

Acceptance (section 5): Δ ≥ +0.001 ✓, more improved than worsened ✓, no volume below −0.02 ✓, positive on both scroll halves ✓.
**Caveat:** the combination was chosen on these same 79 volumes (two stage-1 winners, then 10 combinations). Each part has
only 2–3 grid values and each is positive on both scroll halves alone, but read +0.0012 as an optimistic estimate.

**What the winner does** (two independent label-free parts that add up):
1. **Edge-contrast rescue (`contrast0.4`, +0.0008 alone).** Keep blobs ≥ 20k as before, and also blobs of 500–20k voxels whose
   mean probability inside minus the mean probability in their 1-voxel outer shell is ≥ 0.4: confident blobs with a sharp
   edge. Without being told, it picks out the **border-clipped sheets** of section 1: of the 32 rescued blobs in the scored
   region, **27 are real labelled sheets** (111k GT voxels recovered) and 5 are unlabelled. All 32 touch the volume face.
   Flicker specks and ghost smears sit in a haze (shell p ≈ 0.2), so they fail the test.
2. **Tile sliver cleanup (`sliver10`, +0.0004 alone, CI +0.0001…+0.0008).** In each of the scorer's 8 sub-cubes (fixed,
   public tiling), delete 6-connected pieces of ≤ 10 voxels that touch an internal cut plane. These are bits of our own
   sheets that cross a cut plane by a voxel or two, which the scorer counts as separate pieces.

Biggest gains: 602831951 +0.019, 294458037 +0.016, 3194326202 +0.010, 1329351767 +0.010. Losses: 1966171058 −0.009 and
2093229706 −0.005 (a rescued confident blob that is unlabelled), 3188147679 −0.007, 3074797420 −0.005.

**Full sweep** (exact scores, all 79; Δ vs 0.6164; sorted):

| Family | Variant | Δ | Up / down | Worst |
|---|---|---|---|---|
| G | contrast0.4_iso + sliver10 | +0.0012 | 25 / 4 | −0.0087 |
| G | **contrast0.4 + sliver10** | **+0.0012** | 28 / 7 | −0.0087 |
| G | core0.3 + sliver10 | +0.0011 | 24 / 5 | −0.0087 |
| B4 | contrast0.4 (edge contrast ≥ 0.4) | +0.0008 | 16 / 6 | −0.0087 |
| B3 | core0.3 (≥ 30% voxels with p > 0.7) | +0.0007 | 12 / 3 | −0.0087 |
| D3 | isolated0.1 (does not join a big sheet down to p 0.1) | +0.0007 | 15 / 7 | −0.0109 |
| G | iso_thick / iso_p0.7 / iso_p0.9 | +0.0007 / +0.0006 / +0.0005 | | |
| A3 | rel0.05 (size ≥ 5% of the median big sheet) | +0.0006 | 6 / 1 | −0.0087 |
| A1 | size30k / size10k | +0.0005 / +0.0004 | | −0.023 / −0.011 |
| A4 | ext80 | +0.0005 | 12 / 7 | −0.0109 |
| F2 | sliver10 / sliver100 | +0.0004 / −0.0001 | | |
| A2 | border 1k / 2k / 5k | −0.0002 / +0.0001 / +0.0001 | | −0.0198 |
| B2 | p_max ≥ 0.5/0.7 & size ≥ 500/2k | −0.0002…+0.0001 | | −0.0198 |
| C | thick2, plan0.3/0.5, orient | −0.0001…+0.0002 | | |
| D | notmid, coplanar, attached0.2 | −0.0001 / −0.0002 / −0.0008 | | −0.023 |
| B1 | hysteresis only (any size) p 0.5 / 0.7 / 0.9 | −0.0007 / 0.0000 / −0.0013 | | −0.102 |
| E | delete big blobs: dark / not flat / weak | −0.0005 / −0.0026 / +0.0001 (13 vols, −0.045 worst) | | |
| R0 | no filter | −0.0060 | 7 / 40 | −0.069 |

**Lessons:**
- **Confidence alone is not enough, sharpness is.** "max p ≥ 0.5" rescues also confident smears beside a sheet and fragments that
  cross the hidden ignore boundary (vol 2079519026: one rescued blob becomes 11 pieces, −0.020). Edge contrast and "isolated from
  the big sheets" both reject those.
- **Blobs attached to a big sheet at a slightly lower threshold are bad to keep** (attached0.2: −0.0008, 2 up / 11 down): they are
  extra pieces of an already-matched sheet.
- **Big blobs: you were right.** The "unlike papyrus" rules mostly delete real labelled sheets (9 / 23 / 6 of them vs 1 unlabelled
  each), so they lose. Brightness, flatness and confidence do not separate the unlabelled big sheets from the labelled ones.
- The ceiling for small-blob decisions was +0.0010 (section 2). The rescue part reaches about 80% of it (+0.0008). The sliver
  part is a separate, small lever that the ceiling did not include.

**Not done (as decided):** learned classifier, more hole variants, reconnecting fragments (D4).
**Adopted (user OK, 2026-12-09):** `filter_components` and `remove_tile_slivers` in `vesuv/postprocess.py`, wired into
`vesuv/pipeline.py`. Bit-identical to the ablation winner on all 79 volumes. Kaggle submission **59621068** (separate dataset
`vesuv-model-blob` and notebook `vesuvius-surface-submission-blob`, fold-all weights): **private 0.61067 / public 0.58770**, vs 0.60924 / 0.58668 for hole closing alone (+0.0014 / +0.0010).

## TL;DR

- The blobs the 20k filter deletes come in **four kinds** that you can tell apart without labels (section 1). Most of
  them are 1–20-voxel *flicker specks*, which really are junk. The real mistake of the 20k rule is deleting *border-clipped
  sheets*: real sheets that look small only because the volume crop cuts them.
- **The prize is small, and we measured it** (all 79 val, perfect decisions using GT, section 2):
  no filter 0.6044 → 20k **0.6108** → best per-blob keep/delete **0.6153**. So a perfect blob classifier is worth at most
  **+0.0045**, and only +0.0010 of that comes from rescuing small blobs. The remaining +0.0035 comes from deleting
  10 *big* confident blobs in 9 volumes, which are mostly real sheets the annotators did not label.
- The pieces that dominate the Topo term (about 120 of 163 per volume) are crumbs created by the hidden ignore mask, as found
  earlier. After the current pipeline only about **1 small off-GT piece per volume** is left that any filter could reach.
- Plan: about 25 label-free variants in 7 families (section 4), scored on **all 79 volumes** with a differential, tile-cached
  scorer (section 5). The quick set cannot measure effects this small (its ceiling is +0.0006, and it contains almost none
  of the volumes where the headroom lies). Estimated run time is 1–1.5 h.
- Two decisions for you (section 7): whether family E ("delete big blobs that look unlike labelled sheets") is allowed,
  given it borders on guessing the annotation; and whether to also open the adjacent *holes* lever, whose measured ceiling
  is about 4× larger.

## 1. What the small components are (intro)

**Where they come from.** The model outputs a probability per voxel. We keep voxels above 0.3, plug diagonal gaps, then
group the kept voxels into *blobs* (26-connected components: voxels that touch by a face, an edge or a corner belong to the
same blob). A typical val volume has 12–13 big blobs (the papyrus sheets, each 20k–1M voxels) and **about 46 small
ones**. Today every blob under 20,000 voxels is deleted.

**Most small blobs don't matter.** 39 of the 46 small blobs per volume lie (≥ 99%) in the unannotated region (label 2).
The scorer erases those anyway, so keeping or deleting them changes nothing. The decision matters for **~7 blobs per
volume**. We rendered them with a new viewer (section 6) and sorted them into four kinds using only label-free
properties:

| Kind (label-free rule) | Per volume* | Typical look | GT voxels they carry* | Verdict |
|---|---|---|---|---|
| **Flicker speck**: ≤ 100 voxels, max probability < 0.4 | 5.8 | 1–20 voxels, 1 voxel thick, in the dark gap between two sheets, inside a faint p ≈ 0.3 haze. The probability just crosses 0.3 there by chance. | 13 | Junk. Deleting them is right, even the third of them that touch GT: they are extra pieces beside an already matched sheet. |
| **Border-clipped sheet**: touches the volume face, max probability ≥ 0.5 | 1.1 (0.7 on GT) | A confident (p up to 0.98), ~3-voxel-thick sheet end hugging a face of the volume. Small only because the crop cuts it. | **1,793** (89% of all GT the filter throws away) | Often a **real labelled sheet**. This is what the 20k rule gets wrong (35 of 79 volumes have one). |
| **Weak fragment**: everything else with max probability < 0.5 | 0.75 | Either the only visible part of a faint GT sheet (p ≈ 0.4), or a "ghost" smear midway between two real sheets | 41 | Mixed |
| **Confident interior**: max probability ≥ 0.5, not at the border | 0.13 | A 1–4k-voxel ghost sheet in a wide gap, or a real interior sheet piece | 32 | Rare, mixed |

\* Annotated region only, mean per volume over all 79 val volumes (`outputs/val/component_census.csv`).

![flicker specks](../docs/figures/blobs_gallery_flicker_speck.png)
*Flicker specks. Columns: 3D view of the blob (coloured) with nearby prediction (grey) and GT (magenta); CT slices in z, y
and x with the blob, other prediction (yellow), GT outline (magenta) and the unannotated region (blue); model probability;
features. The speck sits in the faint purple haze between two bright sheets.*

![border-clipped](../docs/figures/blobs_gallery_border_clipped.png)
*Border-clipped sheets. Confident, properly thick sheet pieces at the volume faces that overlap GT. The 20k rule deletes them.*

![weak fragments](../docs/figures/blobs_gallery_weak_fragment.png)
*Weak fragments. Top: a faint GT sheet that the model only sees as a weak patch. Below: ghost smears between two sheets.*

![overview](../docs/figures/blobs_overview_602831951.png)
*Vol 602831951, whole volume. Grey = big blobs (kept). Coloured = blobs the 20k rule deletes. The two green ones are real
labelled sheets clipped by the volume corner and edge. Deleting them costs this volume 0.02 (Topo 0.93 → 0.88).*

**Why small components hurt the score at all.** The Topo term counts *pieces* (and holes) per octant and compares them
to GT with an F1 = 2·matched / (predicted + GT). Every extra speck adds 1 to "predicted" and nothing to "matched".
Small blobs also carry holes: deleting them lowers predicted holes 287 → 267 per volume. VOI and SurfaceDice barely
notice them. Two things limit the effect:
1. **Crumbs dilute everything.** Per volume the scorer counts 163 predicted pieces against 38 GT. About 120 of them are crumbs
   cut by the hidden ignore mask (`experiments/diagnostics/scorer_pieces.py`; the known 3-voxel outer frame creates
   none). With a denominator that large, removing 8 specks moves F1 only a little. So the entire filter step is worth only
   +0.0064 (0.6044 → 0.6108), even though it deletes ~7 relevant blobs per volume.
2. **"Touches GT" is not the same as "useful".** A speck lying on a GT sheet that a big blob already covers is an
   *unmatched extra piece*. Keeping every blob that touches GT is **worse** in some volumes (−0.009 in vol 1105906805).
   A small blob is only worth keeping if it is the only prediction of some GT sheet, which is exactly the border-clipped case.

## 2. Ceilings (how much any blob filter could gain)

`experiments/oracles/oracle_blob_filter.py`. Every variant starts from the same pre-filter mask and **only deletes whole
blobs**, so none can create new pieces (the bug of the old voxel-cutting oracle). GT is used only by the oracle rows.

| Variant (79 val) | Score | Topo | SDice | VOI | pieces | holes |
|---|---|---|---|---|---|---|
| no filter | 0.6044 | 0.333 | 0.876 | 0.566 | 109 | 287 |
| size ≥ 5k | 0.6096 | 0.350 | 0.876 | 0.566 | 101 | 274 |
| **size ≥ 20k (current, "dust")** | **0.6108** | 0.354 | 0.875 | 0.567 | 100 | 267 |
| oracle: 20k + keep small blobs that carry a GT sheet no big blob covers | 0.6118 (+0.0010) | 0.357 | 0.876 | 0.567 | 101 | 268 |
| oracle: the above + delete big blobs touching no GT | **0.6153 (+0.0045)** | 0.366 | 0.877 | 0.567 | 91 | 256 |

Quick set (14 volumes) for comparison: no filter 0.6073, 20k 0.6106, best oracle 0.6112 (+0.0006), sizes 1k/5k/50k/100k
0.6102/0.6107/0.6095/0.6068. **The quick set misses the effect**, because 8 of the 9 volumes with big false blobs are not in it.

Where the +0.0045 comes from:
- **Rescue small blobs (+0.0010).** Concentrated in a few volumes (602831951 +0.019, 294458037 +0.016, 1329351767 +0.010),
  with one loss (633046981 −0.016). These are the border-clipped sheets.
- **Delete big false blobs (+0.0035).** 10 blobs (21k–233k voxels) in 9 volumes, each worth +0.016 to +0.046 on its volume.
  All are confident (max probability 0.80–0.99) and touch the border. Most look like real unlabelled sheets
  (677662996 was already identified as one). Two (1616597122, 1818529443) lie 98% in label 2 and leave 401 / 41 crumbs
  after the scorer's cut. One (3194326202) is darker (brightness 0.78× the volume's sheets) and not planar (0.09), so it could be
  a non-papyrus artefact.

Context: the earlier "+0.014" ceiling (`oracle_pieces.py`) was measured *after* the ignore cut, so it included pieces
that the hidden mask creates. +0.0045 is the correct ceiling for a filter that runs before the scorer.

## 3. Research: blob-filtering methods for voxel data (general literature, no Kaggle)

Survey done with a research subagent, from memory. These are standard references; verify them before citing in the write-up.

| Idea family | Key references | Fits our blobs because | Python |
|---|---|---|---|
| Attribute filters / connected operators: keep a component by an attribute other than volume (extent, elongation, inertia, flatness) | Breen & Jones 1996 (CVIU, attribute openings); Salembier et al. 1998 (IEEE TIP, connected operators); Urbach & Wilkinson 2002/2008 (shape filters) | Border-clipped sheets are small but long and flat; specks are compact | `cc3d.statistics`, `skimage.measure.regionprops`, `skimage.morphology.diameter_opening`, `higra` |
| Hysteresis thresholding / morphological reconstruction: keep low-threshold blobs only if they contain a high-confidence seed | Canny 1986; Vincent 1993 (IEEE TIP, grey reconstruction) | Specks have max p ≈ 0.31; border sheets ≥ 0.5 | `skimage.filters.apply_hysteresis_threshold`, `skimage.morphology.reconstruction` |
| Persistence / dynamics: how far the threshold must drop before a blob merges with a big one (0-dim persistence, h-maxima) | Edelsbrunner & Harer 2010; Grimaud 1992 (dynamics); Wagner et al. 2012 (cubical PH) | Our earlier log: 56 of 74 pieces merge within a 0.05 threshold drop | `cripser` (we have it, ~20 s/vol), `skimage.morphology.h_maxima`, `higra` |
| Plate / sheetness filters, structure tensor | Frangi 1998; Descoteaux 2004 (sheetness); Bigün & Granlund 1987 | Real sheets are plates about 3 voxels thick with normals in xy | `skimage.feature.hessian_matrix(_eigvals)` |
| Learned false-positive reduction: per-component features → classifier | Setio et al. 2016 (TMI, nodule FP reduction); Funke et al. 2019 (connectomics agglomeration) | Combines all signals | sklearn / LightGBM |
| Context / tensor voting, gap bridging | Medioni et al. 2000; Martinez-Sanchez et al. 2014 (TomoSegMemTV, cryo-ET membranes: plate measure → tensor voting → hysteresis → size filter) | Fragments on a sheet's continuation are real; reconnect instead of delete | custom |

The closest analogue is cryo-ET membrane segmentation (thin curved sheets in 3D). Their post-processing chain is plate-ness,
then hysteresis, then a size filter: confidence comes first and size last.

## 4. Candidate techniques for the ablation

All variants are label-free and act on the same pre-filter mask (thr 0.3 + watertight); only the keep/delete rule per
blob changes. Features come from the census (`experiments/diagnostics/component_census.py`), so most rules are a one-line
filter on a table. "Ours" = derived from our measurements here; "lit." = from section 3.

Reference rows: **R0** no filter (0.6044), **R1** dust 20k = current (0.6108), **R2** oracle_best (0.6153, ceiling).

| ID | Technique | Rule / grid | Targets | Source |
|---|---|---|---|---|
| **A. Size, done better** |||||
| A1 | Size sweep in the untested range | min size ∈ {2k, 10k, 30k} | calibration of R1 | ours |
| A2 | **Border-aware size** | blobs touching the volume face: lower bar s_b ∈ {1k, 2k, 5k}; others 20k | border-clipped sheets | ours (census: 89% of discarded GT) |
| A3 | Relative size | keep if size ≥ f × median size of the volume's big blobs, f ∈ {0.02, 0.05, 0.1} | volumes with small or fragmented sheets | ours |
| A4 | Extent (diameter) filter | keep if max bounding-box extent ≥ L, L ∈ {40, 60, 80} (+ size ≥ 500) | long thin real pieces vs compact specks | lit. (attribute openings) |
| **B. Confidence** |||||
| B1 | Hysteresis (pure) | keep if max p ≥ h, any size; h ∈ {0.5, 0.7, 0.9} | specks (max p 0.31) vs real | lit. (Canny/Vincent) |
| B2 | **Hysteresis + size** | keep if size ≥ 20k OR (max p ≥ h AND size ≥ s); h ∈ {0.5, 0.7}, s ∈ {500, 2k} | rescue confident small sheets | lit. + ours |
| B3 | Confident core | keep if fraction of voxels with p > 0.7 ≥ c, c ∈ {0.1, 0.3} (+ size ≥ 500) | weak smears | ours |
| B4 | Edge contrast | keep if mean p inside − mean p in the 1-voxel shell ≥ δ | ghosts sit in a haze (shell p ≈ 0.2 vs 0.1 for sheets) | ours |
| **C. Shape** |||||
| C1 | **Has a core** | keep small blob if max inner distance ≥ 2 (at least ~3 voxels thick somewhere); best single feature (AUC 0.75 for blobs > 100 voxels) | 1-voxel skins vs real sheets | ours |
| C2 | Sheet-likeness | PCA planarity ≥ τ, or mean Hessian plate-ness ≥ τ | blob-like artefacts | lit. (Frangi/Descoteaux) |
| C3 | Orientation prior | reject small blobs with abs(normal_z) > 0.5 (real sheets have normals in xy in 93% of volumes) | horizontal smears | ours (data audit) |
| **D. Context** |||||
| D1 | **Mid-gap test** | delete small blobs whose distances to the two nearest big sheets are about equal (ratio ≥ 0.6) | ghosts and specks between sheets | ours (renders) |
| D2 | Continuation test | keep small blob if it lies within d voxels of a big sheet and its normal is within 20° of that sheet's local normal | fragments of known sheets | ours |
| D3 | Persistence / saddle | keep if the blob's merge level with a big blob is ≥ θ below 0.3, or if its own persistence (max p − merge level) ≥ π (cripser on 1 − p) | isolated vs attached | lit. + our earlier persistence work |
| D4 | Reconnect instead of delete | for blobs failing D3 with a high saddle: add the saddle path to join them to their sheet | splits | ours; low priority (stitch ceiling +0.002) |
| **E. Big blobs (larger ceiling, see decision 1)** |||||
| E1 | Outlier big blobs | delete a ≥ 20k blob if it is unlike the volume's other sheets: brightness < 0.85×, planarity < 0.15, or mean p < 0.5 | artefact-like big blobs (e.g. 3194326202) | ours |
| **F. Topology-aware** |||||
| F1 | Hole-carrying blobs | delete blobs < 50k whose Euler number shows holes (6-conn) | the holes term (all-or-nothing in 0-hole volumes) | ours |
| F2 | Per-tile sliver cleanup | inside each scorer tile (fixed, halfway planes), delete 6-connected pieces ≤ k voxels not touching the tile planes | the ~1 reachable off-GT piece per volume | ours; expected tiny |
| **G. Combinations** |||||
| G1 | Hand rule from winners | e.g. size ≥ 20k OR (border AND max p ≥ 0.5 AND size ≥ 1k) OR (core AND max p ≥ 0.7) | all | ours |
| G2 | Learned classifier | logistic / GBM on census features; target = "keeping this blob helps" | all | lit.; **see decision 2** |

Expected outcome, stated honestly: the best single families (A2, B2, C1) can recover part of the +0.0010 rescue
ceiling, so +0.0003 to +0.0008. Only E can touch the +0.0035, and it carries the annotation-guessing risk.

## 5. How the ablation will be run

**Tooling to build first (about 30 min):**
1. **Differential, tile-cached scorer** (`experiments/postprocessing/blob_ablation.py`). Per volume, cache once: the
   pre-filter blob labels, the 20k baseline score, and the scorer's per-tile counts. Facts it relies on (checked in
   `topometrics/leaderboard.py`): the scorer sums (matched, predicted, GT) counts over its 8 tiles and only then computes F1.
   So a variant that changes one blob only needs Betti matching for the tiles that blob touches, plus SurfaceDice and VOI.
   Volumes where a variant keeps exactly the baseline's blobs reuse the baseline score. **Validation gate:** must reproduce
   `score_volume` bit-for-bit on ≥ 5 volumes × 3 variants before use.
2. Rules = functions of the census table → kept blob ids per volume. Census, D-family distances and persistence are
   computed once per volume (~40 s; persistence +20 s).

**Protocol:**
- Run on **all 79 val volumes** (fold-0 probabilities). The quick set is only a smoke test (see section 2).
- Per variant report: mean score and Δ vs R1 (dust 20k), parts (topo, sdice, voi, pieces, holes), and the **paired**
  per-volume deltas: volumes improved / worsened, worst single volume, and a bootstrap 95% interval over volumes. The
  metric is deterministic, so the paired Δ is exact. The uncertainty is about generalising, not measurement noise.
- Overfitting guard: the grids are small (≤ 3 values). Keep the winner only if it also wins on both halves of a
  split by scroll (34117 vs the other scrolls).
- **Acceptance for phase 2:** Δ ≥ +0.001 on 79, more volumes improved than worsened, no volume worse than −0.02, and
  stable across the scroll split.
- Results go in PROJECT_LOG.md (new section) and `outputs/val/blob_ablation.csv`; renders of what the winner keeps and
  deletes, via `blob_viewer`.

**Time budget.** Full scoring costs about 1.5–2 min per volume per variant on 14 workers (measured today: 5 variants × 79 in
55 min). With differential scoring, a variant costs about (changed volumes × changed tiles / 8) of that: typically 15–40
changed
volumes with 1–2 tiles each, so about 2–4 min per variant. About 25 variants → **~1–1.5 h**. If it runs over 2 h,
cut in this order: D4, F2, then the grids to 2 values.

## 6. New tooling (built in this phase)

- `experiments/diagnostics/component_census.py`: one row per pre-filter blob (79 val → `outputs/val/component_census.csv`,
  4,694 blobs). Label-free features (size, max/mean probability, high-p fraction, edge contrast, PCA shape and normal,
  thickness, distance to big blobs, brightness, border contact) plus GT descriptors for evaluation (category, GT overlap,
  fraction in label 2, Topo pieces it creates).
- `experiments/oracles/oracle_blob_filter.py`: whole-blob ceilings (section 2).
- `experiments/diagnostics/scorer_pieces.py`: classifies the pieces the Topo term counts (outer frame, hidden ignore
  boundary, tile planes, GT).
- `experiments/viewers/blob_viewer.py`:
  - `overview --ids ...`: the whole volume in 3D, with deleted blobs coloured by GT category; tiny blobs are drawn as
    markers. Plus the z-slice with the most small-blob voxels.
  - `gallery --by kind|cat`: one row per blob. A 3D close-up (bounding box + 10 voxels), CT slices in z/y/x chosen where
    the blob is largest, a probability map, and the feature box.
  - Iterated four times on the renders: tight 3D box (GT meshes hid the blob), slices through the blob's largest
    cross-section (centroid slices missed curved blobs), a probability panel (reveals the p ≈ 0.3 haze of specks),
    and markers for blobs too small to mesh.

## 7. Decisions for you

**Decided 2026-12-09:** 1. Big blobs that look like papyrus are real: keep them (only "unlike papyrus" rules tested; they lost).
2. No classifier (no time). 3. Holes stay separate (done in PHASE1_HOLES_PLAN.md, now part of the baseline).

1. **Family E (big outlier blobs).** It holds most of the headroom (+0.0035), but most of those blobs are real, unlabelled
   papyrus. A rule that deletes them is effectively guessing what annotators skipped, which you ruled out for the
   ignore region. Options: (a) include only E1-style "unlike papyrus" rules, judged per blob with renders; (b) exclude E.
   **My default is (a).**
2. **G2 learned classifier.** The only out-of-sample labels we have are the 79 val volumes (fold-0 predictions on training
   volumes are in-sample, hence overconfident). Training on val breaks the "no val labels inside a method" rule, even with
   leave-one-scroll-out CV. **My default: skip G2 and report the feature AUCs only.**
3. **Scope.** The blob filter's total ceiling is +0.0045. The adjacent *holes* lever (predict zero holes in volumes whose GT
   has none) has an earlier estimated ceiling of about +0.02 and acts on the same blobs and sheets. If you want a bigger
   expected gain from this phase, I would add 3–4 hole variants (F1 plus hole closing restricted to volumes that come out
   nearly hole-free). **My default: run the blob ablation as planned and keep holes as a follow-up.**
