# Vesuvius surface detection: presentation

Short talking points. Details and every number: [overview.md](overview.md), [PROJECT_LOG.md](../agent-context/PROJECT_LOG.md),
[PHASE1_HOLES_PLAN.md](../agent-context/PHASE1_HOLES_PLAN.md), [PHASE1_POSTPROCESSING_PLAN.md](../agent-context/PHASE1_POSTPROCESSING_PLAN.md). Borrowed ideas: [EXTERNAL_SOURCES.md](../agent-context/EXTERNAL_SOURCES.md).

---

## 1. Intro

- Time: 2 weekend afternoons + 1–3 h per evening, Mon–Wed
- AI assistant did most coding and analysis; GPU and agents ran while I was away
- Strategy:
  - Start from a strong, proven baseline (score matters)
  - Then find where the score is lost and try to close those gaps
- Result: **0.611 private / 0.588 public** (1st place 0.627); val 0.611 → **0.618** from two label-free post-processing steps of our own (+0.020 private on Kaggle)

---

## 2. Data and metric

![labels](figures/data_ortho_2290837.png)

*Red = labelled sheet, blue = not annotated (ignored by the scorer), no overlay = background.*

- CT crops (mostly 320³) of rolled, carbonised scrolls; 786 train volumes, 6 scrolls
- Brightness = density → one global normalisation for all volumes, not per volume
- Labels: ~3-voxel-thick sheets, accurate to about ±1 voxel; some real sheets unlabelled
- ~50% of each volume is not annotated; the scorer deletes our prediction there

![scrolls](figures/data_gallery_by_scroll.png)

**Score = 0.30 Topo + 0.35 SurfaceDice + 0.35 VOI**
- SurfaceDice: sheet surface in the right place? 2-voxel tolerance → forgiving
- VOI: do voxels belong to the right pieces? Splits and merges; background counts as a piece
- Topo: counts pieces / holes / cavities, matched by location

---

## 3. Baseline: choices from top submissions + exploration

- Quick survey of top write-ups for architectures (new to 3D voxel segmentation)
- Almost all used 3D U-Nets; nnU-Net with a residual encoder (ResEnc-M) = strong, hard-to-beat recipe
- Plan: start from that, then improve via losses, extra heads, post-processing
- Borrowed from top solutions: threshold 0.3, remove pieces < 20k voxels, "watertight" idea
- Ours: training setup, validation split, inference code for Kaggle, all diagnostics

![steps](figures/chart_pipeline_steps.png)

**First diagnosis: Topo is the weakest term**
- ~450 predicted holes vs ~12 in GT
- Rendered the holes: thin slanted sheets become staircases whose steps touch only at edges/corners
- The scorer only counts face contact → one sheet = many pieces + many holes

![diagonal contacts](figures/diag_contact_60272894.png)

- Symptom: found by us. Explanation: prompted by the 1st-place write-up (the agent had read it). Fix: our code (+0.010)
- Lesson: should have limited the survey to architectures, not post-processing tricks

---

## 4. Improving the baseline

**Method: oracle (ceiling) tests**
- Apply a fix perfectly using the GT → max gain of that idea
- Small ceiling → don't build it; saves days

### SurfaceDice (0.88)
- Already good; tolerance makes it forgiving
- Remaining errors: label imprecision and unlabelled real sheets

### VOI (0.57)
- Thickness oracle: GT 1 voxel thinner/thicker drops a lot → looked like a lever
- Tried 2 ways to redraw sheets at the right thickness around the sheet centre:
  - Ridge re-rendering (post-processing): −0.014
  - Distance-to-sheet head (model change): no gain
  - Why: the probability peak is not at the GT sheet centre, so thinning just moves the error
- Key test: **GT shifted by 1 voxel only gets VOI 0.63** (we have 0.57)
  - Labels wobble ±1 voxel; the model can't learn which way the annotator wobbled
  - Fixing only voxels within 2 voxels of GT → VOI 0.86; fixing far missing/extra sheets → ~no change
  - Realistic headroom ≈ +0.02 total score
- Verdict: not worth it in the time left (would need other models, ensembles, ...)

### Topo (0.35): biggest gap
- **Pieces:** most extra pieces are "crumbs" made by the scorer's ignore cut

![crumbs](figures/crumbs_628488599.png)

  - Our sheets continue into the ignored region; the cut leaves 1–10 voxel slivers
  - 122 per volume vs 38 GT pieces; removing them: 0.611 → 0.647
  - Not fixable: the cut happens after our post-processing, with hidden labels
- **Cavities:** GT has 0 in every val volume; we have ~0.5 per volume
  - Scorer quirk: with 0 in GT, 1 predicted cavity scores 0.33 instead of the dimension dropping out
  - Helps only if that volume's Topo is below 0.33 → not usable on purpose
- **Holes:** the real, fixable target
  - We match ~0 GT holes anyway → fewer holes never hurts the hole term
  - With 0 GT holes, the score is 0.5 / (predicted + 0.5) → "almost zero" pays too
- Other tested model ideas: tolerant recall loss −0.017 (learned a speckled band → 7× more holes)

![speckle](figures/tol_recall_speckle_628488599.png)

---

## 5. Isolated agent study 1: closing holes

- Separate agent, no Kaggle access, handover docs scrubbed of Kaggle solutions
- Given: our pipeline, val predictions, scorer, general literature only
- Steps: census of holes → ceilings → literature survey → prototypes → ablation on all 79 val volumes

**What our holes are** (21k scored holes)
- 60% shallow dips, 8% deeper dips, 0.5% real gaps
- 32% made by the scorer's ignore cut → unreachable

![shallow dips](figures/holes_shallow_dip_tc5.png)

**Ceilings**
- All holes 0 where GT has none: +0.023 (needs hidden labels)
- Reachable without labels: **+0.009**

**Winner: topological hole closing** (adapted from Aktouf & Bertrand 1996/2002)
- Grow up to 5 voxels around the sheet, most confident voxels first
- Add a voxel only if it seals a tunnel and never joins two pieces
- Then peel back voxels that were not needed; only where the model probability ≥ 0.05

![after closing](figures/holes_after_916238493.png)

*394 → 0 holes, Topo 0.46 → 0.90. Red = added voxels.*

**Result (official scorer, 79 val)**
- **0.6108 → 0.6164 (+0.0056)**, CI +0.0016…+0.0107; 13 volumes up, 5 down
- ~60% of the reachable ceiling
- Holes in our mask: 727 → 10 per volume (−98.6%); only 0.16% voxels added
- SurfaceDice and VOI unchanged
- Losers: volumes whose lone cavities got filled; seams cut into crumbs by the ignore mask
- On Kaggle: +0.019 private / +0.014 public (section 7)

**Tried and dropped**
- Plane fitting: a global fit risks bridging neighbouring sheets (2–5 voxels apart); local tangent-plane closing tested: −0.0004
- Persistence-based filling, plain dilation (+12–47% voxels), meet-in-the-middle growth (more holes), max-tree closing (too slow)

### TL;DR of the study
- Most of our holes are tiny dips in otherwise good sheets, not real gaps
- A topology-aware closing that only seals tunnels removes ~99% of them at almost no voxel cost
- +0.0056 on val, on top of a pipeline built from winners' ideas, found without Kaggle solutions
- The rest of the hole headroom is made by the scorer's ignore cut and can't be reached without labels

---

## 6. Isolated agent study 2: small-piece removal

- Same setup; target: replace the borrowed "remove < 20k voxels" filter
- **What the small blobs are** (~47 per volume under 20k voxels):
  - ~39 lie in the ignored region → the scorer deletes them anyway
  - Of the ~8 that matter: 5.8 flicker specks (1–20 voxels, in the haze between sheets), 1.1 border-clipped sheets,
    0.9 weak or ghost fragments
  - The 20k rule's real mistake: **border-clipped sheets**, real sheets that look small only because the crop cuts them
    (89% of the labelled voxels it throws away)

![blobs](figures/blobs_gallery_border_clipped.png)

*Border-clipped sheets: real sheets at the volume faces that the 20k rule deletes.*

**Ceiling:** a perfect keep/delete decision per blob is worth only **+0.0045**
- +0.001 from small blobs; the rest is deleting big confident blobs that are mostly real but unlabelled papyrus → not
  pursued (if it looks like papyrus, it is)

**Ablation:** 50 label-free rules on all 79 val volumes
- Exact fast scorer: re-score only the scorer sub-cubes that change → ~1 h instead of ~1 day
- Size, confidence, shape, context and persistence rules all within ±0.0006; no filter −0.006

**Winner: edge-contrast rescue + sub-cube sliver cleanup**
- Also keep blobs of 500–20k voxels with a sharp edge: mean probability inside − just outside ≥ 0.4
  - Picks out the border-clipped sheets by itself: 27 of 32 rescued blobs are labelled sheets
  - Specks and smears sit in a probability haze and fail the test
- Per scorer sub-cube, delete ≤ 10-voxel bits of our sheets that poke across a cut plane
- **0.6164 → 0.6176 (+0.0012)**, CI +0.0005…+0.0021; 28 volumes up, 7 down; reaches ~80% of the small-blob ceiling

**Kaggle confirms it:** +0.0014 private / +0.0010 public over hole closing alone (see section 7)

### TL;DR of the study
- The 20k filter was close to its ceiling; most deleted blobs really are junk
- Its one systematic mistake (real sheets cut by the volume edge) is fixed by a sharpness test, not by size
- Small but consistent gain, the same on val and on the hidden test set

---

## 7. Final Kaggle results

| Submission | Val (79 vols) | Private | Public |
|---|---|---|---|
| Strong baseline: fold-0 model + borrowed post-processing (thr 0.3, < 20k removal, watertight) | 0.6108 | 0.5916 | 0.5735 |
| Final model (all 786 volumes) + same post-processing | — | 0.5907 | 0.5724 |
| + topological hole closing (study 1) | 0.6164 | 0.6092 | 0.5867 |
| **+ edge-contrast blob rule (study 2)** | **0.6176** | **0.6107** | **0.5877** |

*Val = official scorer on our 79 held-out volumes with the fold-0 model. The final model trained on those volumes, so it
has no honest val score; its post-processing rows reuse the fold-0 val numbers.*

- Our two label-free post-processing steps: val **+0.0068**, Kaggle **+0.020 private**
- Val overestimates the leaderboard by ~0.02 (0.611 val vs 0.592 private for the baseline)
- Hole closing gained more on Kaggle (+0.019) than on val (+0.0056); the blob rule matched (+0.0014 vs +0.0012)
- Training on all data did not help: fold 0 0.5916 vs final 0.5907 private, with identical post-processing
- 1st place 0.627; the top 20 spanned 0.609–0.627

---

## 8. Takeaways

- Strong baseline from proven recipes, then diagnosis-driven improvements
- Oracle tests to decide what is worth building
- Found: diagonal-contact holes, scorer-made crumbs, ±1-voxel VOI limit, incomplete labels
- Own contributions that score: topological hole closing and the edge-contrast blob rule (+0.020 private together)
- Next with more time: continuity loss on the *minimum* nearby probability; ensembles

## 9. AI use

- AI assistant (Copilot SDK in VS Code) wrote most code and analyses and drafted documents, under my direction
- Separate agents for the isolated studies
- Every number comes from code in this repository; external ideas logged in EXTERNAL_SOURCES.md
