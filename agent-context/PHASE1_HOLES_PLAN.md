# Phase 1 plan: closing the holes in our predicted sheets

Status 2026-12-09 18:15: **ablation done** (section 0). Winner: topological closing r=5 with gate p ≥ 0.05 (`tc5_p0.05`),
**0.6108 → 0.6164 (+0.0056) with the official scorer on all 79 val volumes**. It passes all acceptance criteria. Sections
1–7 below are the plan as written before the ablation.
Model used everywhere: the **fold-0 reference model** (`outputs/val/nnref_pred/`, never saw the 79 val volumes).
Phase 1 used no Kaggle solutions, notebooks or discussions. The only outside sources are general literature (section 3).

## 0. Ablation results (2026-12-09, 16:30–18:15)

Script: `experiments/postprocessing/hole_ablation.py`. Fast counts → `outputs/val/hole_ablation_fast.csv` and the per-volume
estimate → `hole_ablation_est.csv`. Official → `hole_ablation_official.csv`.

**Official scorer, all 79 volumes** (the best 3 of the sweep):

| Variant | Score | Δ | 95% CI | Topo | SDice | VOI | Vols up / down (\|Δ\| > 0.001) | Worst | Δ scroll 34117 / others | SDice / VOI Δ on the 49 GT>0 vols | Merges per vol | Voxels added |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| current pipeline | 0.6108 | | | 0.354 | 0.8747 | 0.5669 | | | | | 0.570 | |
| tc5 (no gate) | 0.6164 | +0.0056 | +0.0015…+0.0109 | 0.373 | 0.8745 | 0.5666 | 14 / 7 | −0.0146 | +0.0094 / +0.0022 | −0.0001 / −0.0003 | 0.570 | 0.32% |
| tc5_w (whole volume) | 0.6163 | +0.0055 | +0.0014…+0.0109 | 0.373 | 0.8744 | 0.5666 | 14 / 8 | −0.0146 | +0.0092 / +0.0021 | −0.0001 / −0.0003 | 0.570 | 0.38% |
| **tc5_p0.05 (winner)** | **0.6164** | **+0.0056** | **+0.0016…+0.0107** | 0.373 | **0.8746** | **0.5669** | **13 / 5** | −0.0147 | +0.0094 / +0.0020 | **0.0000 / 0.0000** | 0.582 (+1 in one vol) | **0.16%** |

Acceptance (section 6), winner against each criterion:
- Δ ≥ +0.002: ✓ (+0.0056).
- At least 2× as many volumes improved as worsened: ✓ (13 / 5).
- No volume below −0.02: ✓ (worst −0.015).
- SDice on the GT>0 volumes not lower by more than 0.001: ✓ (0.0000).
- Positive on both scroll halves: ✓.

Run time: ~17 s per volume on one CPU core (numba).

**Hole cleaning, regardless of the score** (winner vs current pipeline, 79 volumes):
- Holes as the scorer counts them: mean 267 → 88, median 137 → 6.
- Holes in our own full mask (before the ignore cut): mean 727 → 9.8, median 371 → 5. **98.6% of our holes are gone.**
- Target volumes (GT 0 holes) at exactly 0 holes and 0 cavities: 7 → 9 of 30. The other 21 are almost all blocked by
  cut-made holes, which only the hidden mask can remove.
- Cavities: 0.52 → 0 per volume.

**Why it gains even though only 2 more volumes reach 0 holes.** When GT has no holes, the scorer gives the hole
dimension F1 = 0.5 / (predicted + 0.5) (section 1). Going from 119 holes to 2 lifts it from 0.004 to 0.2, so "almost zero"
pays too, not only exactly zero. Biggest gains: 916238493 +0.133, 3194326202 +0.118, 206065757 +0.060, 3188147679 +0.045,
2079519026 +0.029, 1230055797 +0.029.

**The 5 losers** (every variant shares them):
- 2600169169 (−0.015) and 1890409640 (−0.008): the volume lost the score of its 1–2 cavities when closing filled them.
  That dimension had been above the volume's poor pieces term.
- 1842921029 (−0.011), 1845578058 (−0.003) and 1128635125 (−0.002): seams that cross the hidden ignore boundary become 2–3
  extra crumbs after the scorer's cut.

Neither cause is visible without labels.

**Why the gate matters.** Without it (tc5), volume 677662996 lost −0.0085: a large seam (0.6% voxels) spans a gap the
model calls empty, and VOI merge rises from 1.02 to 1.22. With p ≥ 0.05 the closing adds only 0.004% there. The gate
halves the voxels added overall and removes 2 of the 7 losers.

**Full sweep** (fast exact counts + the analytical estimate; Topo exact, SDice/VOI assumed unchanged; estimate vs
official max error 0.0018 for the winner):

| Variant | Est. score | Δ | Up / down | GT-0 vols at 0 holes | Holes scored mean / median | Full-mask holes mean / median | Voxels added | s / vol |
|---|---|---|---|---|---|---|---|---|
| current pipeline | 0.6108 | | | 7 | 267 / 137 | 727 / 371 | | |
| tc3 | 0.6153 | +0.0045 | 23 / 6 | 8 | 90 / 9 | 20 / 6 | 0.09% | 26 |
| tc5 | 0.6166 | +0.0058 | 25 / 8 | 9 | 88 / 6 | 9 / 4 | 0.32% | 41 |
| tc8 | 0.6162 | +0.0055 | 20 / 9 | 9 | 88 / 7 | 4.5 / 2 | 0.50% | 68 |
| **tc5_p0.05** | 0.6164 | +0.0056 | 21 / 7 | 9 | 88 / 6 | 9.8 / 5 | 0.16% | 17 |
| tc5_p0.1 | 0.6162 | +0.0055 | 20 / 7 | 9 | 89 / 8 | 10 / 5 | 0.13% | 13 |
| tc5_p0.2 | 0.6135 | +0.0028 | 18 / 7 | 7 | 92 / 9 | 19 / 7 | 0.10% | 9 |
| tc5_w (whole volume, not per tile) | 0.6167 | +0.0060 | 26 / 7 | 9 | 88 / 6 | 12 / 5 | 0.38% | 57 |
| tc5_k (keep the model's own cavities) | 0.6151 | +0.0043 | 25 / 7 | 9 | 88 / 6 | 9.8 / 4 | 0.32% | 43 |
| pin0.15 + tc5 (persistence pre-pass) | 0.6168 | +0.0060 | 28 / 12 | 9 | 88 / 6 | 9.2 / 4 | 0.41% | 127 |
| tc5 + pp0.15 (persistence patch + peel post-pass) | 0.6166 | +0.0058 | 25 / 8 | 9 | 88 / 7 | 9.3 / 4 | 0.32% | 69 |
| pin0.15 alone (earlier idea #1) | 0.6108 | 0.0000 | 21 / 11 | 7 | 127 / 35 | 176 / 76 | 0.10% | 87 |
| tangent-plane closing (σ 1.5, disc r 2) | 0.6103 | −0.0004 | 20 / 12 | 6 | 262 / 135 | 677 / 358 | 0.15% | 38 |
| 6-conn. dilation into p ≥ 0.1 * | (0.6118) | | 31 / 30 | 8 | 85 / 13 | 73 / 17 | **27%** | 1 |
| 6-conn. dilation into p ≥ 0.2 * | (0.6113) | | 33 / 25 | 7 | 95 / 14 | 79 / 18 | **12%** | 1 |

\* Topo-only estimate. The real SDice cost of adding 12–27% voxels is not included; it was −0.04 for the full dilation
earlier.

**What did not work, and why:**
- **Meet-in-the-middle growth** (let two growth fronts of the same sheet join): 1230055797 went 2 → 22 holes. A bridge
  across the middle of a slit splits one hole into two, and peeling cannot remove a bridge.
- **Hull then peel** (Aktouf's original order): it fills folds between two arms of one sheet, which makes new loops.
- **Radius 8**: closes more of our own holes (full mask 9 → 4.5), but makes more crumbs at the ignore boundary. The score
  is flat.
- **Persistence passes**: the holes left after r=5 are real gaps (p 0.03–0.2, 4–15 voxels wide), not dips, so these
  passes add nothing.
- **Max-tree area closing** (skimage): over 5 min per volume. It was stopped, as planned (first on the cut list).

Radius 3–8 and gate 0–0.1 all land within 0.0013 of each other. More tuning on 79 volumes would be fitting noise.

**Recommendation.** Add `topo_close(mask, prob, radius=5, p_low=0.05)` to `vesuv/pipeline.py` after the blob filter. It
needs numba in the Kaggle environment: check offline availability, or vendor a wheel in `build/`. It stacks with the
blob-filter track: it only adds voxels to existing sheets and never joins two, and the blob filter only deletes whole blobs.

![after closing, 3194326202](../docs/figures/holes_after_3194326202.png)
*Vol 3194326202, the biggest winner (627 → 0 holes, 0.658 → 0.776). The holes sit in a thin, sieve-like sheet that GT
does not have (27 voxels from any GT sheet, inside the annotated region). The scorer counts holes in our sheets whether
or not they are real, so sealing it (red, last column) pays.*

![after closing, 1230055797](../docs/figures/holes_after_1230055797.png)
*Vol 1230055797: pinholes along the frayed edge of a real GT sheet, each sealed by one or a few voxels (red).*

![after closing, 916238493](../docs/figures/holes_after_916238493.png)
*Vol 916238493: 394 → 0 holes, Topo 0.46 → 0.90.*

## TL;DR

- **Our holes are not big tears.** 97% of them close with a 1-voxel patch, and 60% of them close if the threshold
  drops just below 0.3 at that spot (section 1). In the model's eyes they are pinholes and slits in an otherwise
  confident sheet. **A third (32%) are not ours.** The scorer's hidden ignore cut slices our sheet and makes them, so
  nothing we do can remove them.
- **The ceilings, measured exactly from the scorer's own counts** (79 val, no voxel editing, section 2):

  | | Score | Δ | Target volumes at 0 holes |
  |---|---|---|---|
  | current pipeline | 0.6108 | | 7 / 30 |
  | **reachable**: every hole of ours removed, cut-made holes stay | **0.6200** | **+0.0092** | 11 / 30 |
  | everything removed, including cut-made holes (unreachable) | 0.6336 | +0.0228 | 30 / 30 |

  The reachable +0.009 is twice the whole blob-filter ceiling (+0.0045).
- **The literature points at digital topology**, not at morphology. "Hole closing" (Aktouf, Bertrand & Perroton 1996/2002)
  adds voxels only where they close a tunnel, never where they would join two things. We implemented our version of
  it in 2 h (`experiments/postprocessing/topo_close.py`). Ordered by the model probability and run per scorer tile, it
  **already gets about 60% of the reachable ceiling** (preliminary, section 4):
  - holes per volume 267 → 88 as scored, and **727 → 9 in our own full mask (−99%)**;
  - adds 0.3% voxels; **SDice −0.0003, VOI +0.0001**, checked with the official scorer on 10 volumes;
  - estimated score **0.6166 (+0.0058**, bootstrap 95% CI +0.0016 to +0.0108). 25 volumes improve, 8 get worse, worst
    −0.015. It is positive on both scroll halves.
- Plan: about 20 label-free variants in 6 families (section 5), swept on all 79 with an exact fast estimator
  (minutes per variant), the best 3 confirmed with the official scorer. **About 1–1.5 h.**
- **Three decisions for you** (section 7). The most important: the scorer gives a **bonus for predicting exactly one fake
  cavity or hole** where GT has none (F1 = 0.33 instead of a dropped dimension). Exploiting it is label-free and worth
  about +0.004 more, but it is pure metric gaming. **My default is to exclude it.**

## 1. What our holes are (intro)

**A hole is a tunnel**, in the sense the scorer uses: a place where a string could pass through our predicted sheet. Think of a
punched hole in paper. Two sheets joined by two bridges also count as one. The scorer counts holes separately in each of
its 8 sub-cubes, after it erases our prediction in the unannotated region (label 2). With face-only connectivity even a
single missing voxel in a 3-voxel-thick sheet is a hole, if the voxels around it are missing on the other layers too.

**How we measured them** (`experiments/diagnostics/hole_census.py` → `outputs/val/hole_census.csv`, 21,094 holes in 79
volumes). Per scorer sub-cube we lower the threshold step by step from 0.3, using persistent homology (cripser), and note:
- *p_close*: the threshold at which each hole first closes;
- *the closing voxel*: the voxel whose addition closes the hole, which locates it;
- the patch the lowered threshold would add there.

Separately, the dilation radius at which each hole closes measures its geometric size.

| Kind (from p_close) | Share of scored holes | What it looks like | Patch that closes it |
|---|---|---|---|
| **shallow dip**: closes at p ≥ 0.25 | **60%** | A pinhole or 1–2-voxel slit in a confident sheet. The probability there is 0.25–0.3, just under the threshold. | median 2 voxels |
| **dip**: closes at 0.15–0.25 | 8% | A larger thin spot, often where the sheet is faint or two sheets touch | median 120 voxels at that threshold (the drop spreads) |
| **gap**: needs < 0.15 | 0.5% | A real gap: the model sees no sheet there | median 5,700 voxels |
| **cut-made**: the closing voxel is one of ours that the scorer erased (label 2) | **32%** | Our sheet runs into the hidden ignore region; the cut leaves a ragged edge with loops | not reachable without the hidden mask |

Geometrically, 97% of all scored holes (259 of 267 per volume) close with a dilation of radius 1. This is why the old
6-connected dilation removed almost all of them, and why it cost SurfaceDice everywhere: it closed every 1-voxel hole by
thickening *every* sheet.

**Where they sit.** 63% of our own holes lie on a GT sheet, within 2 voxels. So these are real sheets with pinholes, not
ghosts. Only 1% sit between two GT sheets (bridge loops). 6% are within 2 voxels of a sub-cube plane, 3% near the
volume border. In our full mask, before the ignore cut, there are even more: a median of 371 per volume vs 137
scored, because the cut deletes half of each volume.

![shallow dips](../docs/figures/holes_shallow_dip_tc5.png)
*Shallow dips. Columns:*
1. *3D voxels around the hole, seen along the sheet normal (red = the closing voxel).*
2. *The sheet seen face-on, like paper held up to the light. Colour = our sheet's thickness in voxels; **black = no sheet
   = the hole**. Blue = removed by the ignore cut; magenta = GT outline.*
3. *Model probability, face-on. Cyan = the 0.3 line. The hole is a small dark pinprick inside a bright sheet.*
4. *CT, face-on.*
5. *Cross-section through the hole.*
6. *The hole's numbers.*
7. *After topological closing (section 4): the voxels it adds are shown in red.*

![dips](../docs/figures/holes_dip_tc5.png)
*Dips and slits. Top row: a 1-voxel-wide slit along a thin sheet, closed by a thin red seam. Bottom row: a real ~15-voxel gap
that radius 5 does not close (it is left as is, correctly: there is no sheet evidence there).*

![cut-made](../docs/figures/holes_cut_made.png)
*Cut-made holes: our sheet is whole (gold), but the blue part is erased by the scorer's ignore cut, leaving a ragged
edge with loops. No label-free method can see this.*

![overview](../docs/figures/holes_overview_1230055797.png)
*Vol 1230055797, a volume where GT has no holes: 119 scored holes, all shallow dips, spread over every sheet. Topo is 0.47.
After topological closing 2 are left. With 0 it would be 0.91.*

**Why GT has no such holes.** GT sheets are clean drawn surfaces. Their few holes (12 per volume, 0 in 30 volumes)
come from the ignore cut or the sub-cube cut, and we can't match them anyway (2 of 953 matched).

**Scorer details found on the way** (`topometrics/toposcore.py::from_counts`):
- When GT has 0 features in a dimension and we predict p > 0, that dimension's F1 is **0.5 / (p + 0.5)**, not 0.
  1 predicted hole → 0.33, 10 → 0.05. The handover's "one hole gives F1 = 0" is slightly off. The all-or-nothing
  picture still holds (0 holes drops the dimension), but a dimension with a few features can score above a poor pieces term.
- **GT has 0 cavities in all 79 volumes.** We predict cavities in 9 volumes (0.5 per volume on average).
- Pieces: the scorer does not count one "essential" component per sub-cube, so scored pieces = Σ (components − 1).

## 2. Ceilings

`experiments/oracles/oracle_holes.py`: official score of the current pipeline on all 79 volumes with all Betti counts
(`outputs/val/holes_baseline.csv`), then Topo recomputed analytically with edited counts. This edits no voxels, so it
has no side effects.

| Variant (79 val) | Score | Topo | Target vols at 0 holes |
|---|---|---|---|
| current pipeline | **0.6108** | 0.354 | 7 / 30 |
| holes → 1 in GT-0 volumes | 0.6230 | 0.395 | — |
| holes → 0 in GT-0 volumes | 0.6304 | 0.420 | 30 |
| holes and cavities → 0 in GT-0 volumes (= everywhere, same number) | **0.6336** (+0.0228) | 0.430 | 30 |
| **reachable** (label-free): our own holes → 0, cut-made holes stay, cavities → 0 | **0.6200** (+0.0092) | 0.385 | 11 |

The full ceiling (+0.023) matches the earlier "+0.02" guess. **0.0136 of it needs the hidden ignore mask**, because the
cut-made holes are the only ones left in 19 of the 30 target volumes. The volumes worth most (reachable ceiling, per volume):
3188147679 +0.16, 1230055797 +0.13, 916238493 +0.13, 3194326202 +0.12, 206065757 +0.08, 2079519026 +0.05.

## 3. Literature: hole and gap removal in 3D binary and probability volumes (general literature only)

Survey by a research subagent with web verification (URLs in section 8). Kaggle and competition material were
excluded. ⚠ = not verified.

| Family | Key references | Fits our holes because | Risk | Python |
|---|---|---|---|---|
| **Digital topology: simple points, hole closing** | Bertrand & Malandain 1994 (PRL, topological numbers); Kong & Rosenfeld 1989 (CVGIP); **Aktouf, Bertrand & Perroton 1996 (DGCI) / 2002 (PRL 23(5)), "A 3D hole closing algorithm"** | Adds only voxels that close tunnels; size-controlled; leaves the rest of the sheet untouched | A hull that spans the gap between two sheets can bridge them | none packaged; we wrote ours (numba) |
| Topology correction of segmentations | Shattuck & Leahy 2001 (TMI); Han, Xu & Prince 2002 (TMI, GTCA); Ségonne 2007/2008 (TMI/IJCV); Bazin & Pham 2007/2008 (TMI/MedIA); Wood et al. 2004 (TOG, handle removal) | Minimal voxel edits that fix topology; Han et al. alternate foreground/background fixes at increasing scale | Built for a single genus-0 brain surface; we have many sheets and real tears | none; DGtal (C++) |
| Persistence / topological simplification | Edelsbrunner, Letscher & Zomorodian 2002 (DCG); Wagner, Chen & Vuçini 2012 (cubical PH); Bauer, Lange & Wardetzky 2012 (DCG, optimal simplification, 2D); Gyulassy et al. 2005 (Vis); Kaji et al. (Cubical Ripser) | A shallow dip is a hole with low persistence; its "destroyer" voxel is exactly where to fill | Filling the death region can bridge sheets; the optimality proof is 2D only | `cripser`, `gudhi` |
| Max-tree / connected operators on the probability | Salembier et al. 1998; Breen & Jones 1996; ⚠ no single "topological thresholding" paper verified | Area/diameter closing of p fills small dark basins (dips) | Also fills the dark valleys between sheets | `skimage.morphology.area_closing`, `higra` |
| Oriented (tangent-plane) closing / diffusion | Talbot & Appleton 2007 (IVC, path openings); Weickert 1999 (IJCV, coherence-enhancing diffusion); Martinez-Sanchez et al. 2014 (JSB, TomoSegMemTV for cryo-ET membranes) | Close or smooth only *within* the sheet plane, so the sheet does not thicken | Normals are noisy in 3-voxel sheets right at a hole | `skimage.feature.structure_tensor` + custom |
| Surface fitting / mesh hole filling | Liepa 2003 (SGP); Kazhdan Poisson ⚠ | A smooth patch over the hole | Blurs the 2–5-voxel gaps between parallel sheets | `trimesh`, `pymeshfix` |
| Topology-aware losses (retraining, out of scope) | Hu et al. 2019 (NeurIPS); Shit et al. 2021 (clDice, CVPR); Stucki et al. 2023 (ICML, Betti matching loss) | Betti-matching loss is the metric itself | Needs the GPU and retraining | |

The closest analogues are the cortical-surface methods (a thin sheet whose topology is known in advance) and the
Aktouf hole closing. Their shared lesson: **change topology with voxel-level tests (simple points), not with
structuring elements.** That is the gap between "dilation closes the holes but thickens everything" and what we want.

## 4. Prototypes measured so far (preliminary, 79 val)

`experiments/postprocessing/topo_close.py`: **topological closing (ours, after Aktouf et al.)**. Foreground is 6-connected
and background 26-connected, the scorer's convention. It runs per scorer sub-cube (the tiling is public). In each:
1. **Grow** up to *r* voxel layers around our sheets. Highest model probability first. Add a voxel only if it touches
   exactly one local piece of the sheet (T6 = 1). Such a voxel can never join two sheets or two arms of a sheet.
2. **Peel** the added voxels again, lowest probability first, as long as removing them changes no topology (simple
   points). What remains is a ~1-voxel membrane across each closed hole, placed where the model was most confident.
3. Fill enclosed bubbles (cavities) that growing created.

Holes are counted with the fast counter (`experiments/diagnostics/fast_betti.py`: Euler characteristic + components per
sub-cube, 0.3 s per volume, identical to the scorer on 16/16 masks). The score is estimated by plugging the new counts into
the scorer's formula. Checked against the official scorer on 10 volumes: max |error| 0.0003. The estimate ignores the
tiny SDice/VOI change.

| Variant (79 val) | Est. score | Δ | GT-0 vols at 0 holes | Holes scored (mean / median) | Holes in full mask (mean / median) | Voxels added | Vols up / down |
|---|---|---|---|---|---|---|---|
| current pipeline | 0.6108 | | 7 | 267 / 137 | 727 / 371 | | |
| topo close r=1 | 0.6140 | +0.0033 | 8 | 95 / 10 | 52 / 15 | 0.02% | 20 / 6 |
| r=3 | 0.6153 | +0.0045 | 8 | 90 / 9 | 20 / 6 | 0.09% | 23 / 6 |
| **r=5** | **0.6166** | **+0.0058** | 9 | 88 / 6 | **9 / 4** | 0.32% | 25 / 8 |
| r=5, gate p ≥ 0.1 | 0.6162 | +0.0055 | 9 | 89 / 8 | 10 / 5 | 0.13% | 20 / 7 |
| r=5 **without** cavity fill | 0.6094 | −0.0014 | 9 | 89 / 6 | 9 / 4 | 0.15% | 19 / 24 |
| for reference: 6-conn. dilation by 1 (30 GT-0 vols only) | | | 8 | 72 / 11 (GT-0 vols) | 98 | **47%** | |
| persistence pinhole fill δ=0.15 (30 GT-0 vols) | | | 7 | 110 / 25 (GT-0 vols) | 188 | 0.09% | |

Official scorer, r=5, 10 volumes (`outputs/val/hole_spot_check.csv`): mean Δ **+0.025**. SDice −0.0003, VOI +0.0001.
Examples: 3194326202 0.658 → **0.776** (627 → 0 holes, Topo 0.41 → 0.80); 206065757 0.625 → 0.685; 3188147679 0.553 → 0.598.
Split by scroll: +0.0094 on scroll 34117 (38 vols), +0.0025 on the other scrolls (41). 30 GT-0 vols +0.015; 49 GT>0
vols +0.0004, so the cost side is flat.

**Why 8 volumes get worse** (−0.008 to −0.015). The cause is the scorer's formula, not the voxels:
- 2600169169 and 1890409640 had 1–2 cavities with 0 in GT. That dimension scored 0.2–0.33, above their poor pieces
  term (0.10). Filling the cavities drops the dimension and Topo falls.
- 1842921029: some closing membranes cross the hidden ignore boundary. After the cut they become 3 new crumbs.
- Without the cavity fill it is much worse: growing makes bubbles in 24 volumes.

**What is left.** After r=5, 18 of the 30 target volumes have no holes of ours left: the rest are cut-made. Twelve still
have 1–32 holes of ours. The biggest prizes are 1230055797 (2 left) and 3188147679 (6 left): together +0.0028 on 79
if closed. Those are larger gaps where the two growth fronts meet in the middle (T6 = 2 there, so step 1 refuses).

**Tried and dropped already:**
- *Hull then peel* (the original Aktouf order: fill a radius-r hull first, then peel). It makes new loops where the
  hull fills a fold between two arms of the same sheet: 3188147679 went 137 → 246 holes at r=3.
- *Gaussian smoothing of p* (σ 0.7/1): it removes about half the holes and moves the sheet by up to 1%.
- *Threshold 0.2*: more holes in some volumes and 8 cavities per volume.

## 5. Candidate techniques for the ablation

All are label-free. Each starts from the current pipeline's mask, so it composes with the blob-filter track. "Ours" =
derived from our measurements; "lit." = from section 3.

Reference rows: **R0** current pipeline 0.6108; **R1** reachable ceiling 0.6200; **R2** full ceiling 0.6336.

| ID | Technique | Grid | Targets | Source |
|---|---|---|---|---|
| **A. Topological closing (grow with T6 = 1, peel simple points, fill cavities)** |||||
| A1 | Radius | r ∈ {3, 5, 8} | all of our holes | lit. (Aktouf/Bertrand) + ours |
| A2 | Probability gate on added voxels | p_low ∈ {0.05, 0.1, 0.2} at the best r | fewer voxels added, no membranes in empty space | ours |
| A3 | Whole volume instead of per sub-cube | 1 run at the best r | our own quality, without relying on the tiling | ours |
| **B. Reaching the last holes** |||||
| B1 | Meet-in-the-middle: after A, allow T6 = 2 voxels if both local pieces belong to the same 6-component of the *tile* and the voxel is in a hole's death region (from cripser) | p_close ≥ {0.15, 0.2} | the 1–6 leftover holes in near-clean volumes | ours + lit. (persistence) |
| B2 | Persistence-guided pinhole fill as a pre-pass, then A | δ ∈ {0.1, 0.15}, patch ≤ 50 | wider dips | ours (earlier idea #1, tightened) |
| B3 | Iterate A + B1 until no change | max 3 rounds | | ours |
| **C. Preventing the losses** |||||
| C1 | Cavity fill only if it brings the volume's cavities to 0 *and* holes ≤ k after closing; else keep the cavities | k ∈ {0, 5} | the 2–3 volumes losing their cavity "bonus" | ours (scorer formula) |
| C2 | No membrane voxels near steep probability drop-offs (where a sheet ends) | gradient > g, g ∈ {0.2, 0.3} | membranes cut into crumbs | ours |
| **D. Shape-aware closing (literature)** |||||
| D1 | Tangent-plane closing: structure-tensor normal, 2D disc closing of radius r in the sheet plane, accepted only where it keeps T6 = 1 | σ ∈ {1, 2}, r ∈ {1, 2} | slits along a sheet | lit. (oriented morphology, TomoSegMemTV) |
| D2 | Max-tree area closing of p (6-conn.), then threshold | area ∈ {5, 20, 50} | shallow dips | lit. (connected operators) |
| **E. Old ideas re-run for the table (cost side, reference)** |||||
| E1 | 6-connected dilation gated by p | p ≥ {0.1, 0.2} | | earlier test |
| E2 | Persistence fill alone | δ = 0.15 | | earlier idea #1 |
| **F. Combinations** |||||
| F1 | Best A/B/C + blob-filter winner (if the user runs that track) | 1–2 | | |

Expected outcome, honestly: A alone is +0.005 to +0.006. B and C could add +0.001 to +0.003 (the remaining reachable
ceiling is +0.0034). D and E probably lose to A, but they give the presentation its comparison table.

## 6. How the ablation will be run

**Tooling (built, validated):**
- `experiments/diagnostics/fast_betti.py`: the scorer's pieces/holes/cavities in 0.3 s per volume. Identical to the scorer on 8
  volumes × (pred, GT).
- `experiments/postprocessing/hole_probe.py`: runs variants on all 79 volumes (or 30 GT-0 + 10 others) and writes per-volume
  counts. The estimated score comes from the analytical formula in `experiments/postprocessing/hole_eval.py`.
- `experiments/postprocessing/hole_spot_check.py`: the official scorer, with all parts.

**Protocol:**
1. Sweep every variant on **all 79** with the fast counter + estimator: ~3–6 min each on 16 workers. Log score, parts,
   holes scored (mean/median), holes in the full mask (mean/median), % holes removed, voxels added, cavities, pieces.
2. Confirm the best 3 with the **official scorer on all 79** (~10 min each on 16 workers). Report all parts,
   and SDice/VOI separately on the 49 GT>0 volumes. Count new merges: predicted blobs covering ≥ 2 GT sheets, before vs after.
3. Per variant: paired per-volume Δ (improved / worsened, worst volume), bootstrap 95% CI, and both halves of the
   scroll split (34117 vs others).
4. **Acceptance:**
   - Δ ≥ +0.002 on 79;
   - at least 2× as many volumes improved as worsened;
   - no volume below −0.02;
   - SDice on the GT>0 volumes not lower by more than 0.001;
   - positive on both scroll halves.
5. Log to PROJECT_LOG.md and `outputs/val/hole_ablation.csv`. Render the winner with
   `experiments.viewers.hole_viewer gallery --after r`.

**Time:** about 20 variants × ~5 min, plus 3 × 10 min official scoring, plus ~20 min to implement B1/C/D:
**~1.5 h**. If it runs long, cut D2, E, then A3.

**If accepted:** `topo_close` goes into `vesuv/postprocess.py` after the blob filter. It is numpy + numba, ~5–15 s per
volume on CPU. numba must then be in the Kaggle wheels (`build/`); check first that it is available offline there.

## 7. Decisions for you

**Decided 2026-12-09 16:30:**
1. Exclude. The presentation will mention it as a scorer weakness.
2. and 3. Defaults agreed.

The official-scorer demo of decision 1 (one 1-voxel bubble, 4 volumes): vol 3854101708, Topo 0.04: score
0.486 → 0.515. Vol 1230055797, Topo 0.47: 0.625 → 0.611. Vol 11460685, Topo 0.46: 0.660 → 0.648. Vol 602831951, Topo 0.88:
0.846 → 0.766. The bubble adds a dimension that scores 0.33 to the weighted Topo average. Volumes below 0.33 go up and
volumes above go down. New Topo = (Σ w·F1 of the active dimensions + 0.33·0.33) / (Σ w + 0.33).

1. **Metric gaming with "exactly one" features.** When GT has 0 cavities (true in all 79 volumes), predicting exactly
   1 cavity scores 0.33 in that dimension, instead of the dimension being dropped. In volumes with a poor pieces term that
   is a gain. Adding one deliberate fake bubble wherever holes remain is estimated at **+0.004** on top of A (0.6166 → 0.6207).
   It is label-free, but it predicts structure we know is wrong, and it relies on a scorer quirk that we cannot check
   for the hidden test set. **Default: exclude. Mention it in the presentation as a scorer weakness.**
2. **Membranes in the unannotated region.** Closing also adds voxels in label 2, which the scorer erases. That is
   harmless for the score, but it shows in our "own quality" numbers. **Default: report both (scored and full-mask
   holes), as the handover asked.**
3. **Deploy the prototype now?** A (r=5) is already +0.0058 estimated, positive on both scroll halves, and nearly free on
   SDice/VOI. **Default: run the ablation first (1.5 h), then decide.** If time runs out, A r=5 is the fallback,
   after one official 79-volume run (~10 min).

## 8. References (literature survey, section 3)

The research subagent found these links by web search and checked them against the publisher's page. I have not read
every paper myself. The Aktouf et al. paper was read from its abstract and the DGCI text, not in full. ⚠ = the link or
the reference is not fully verified.

**Digital topology, hole closing (the basis of our method)**
- Aktouf, Bertrand & Perroton, "A three-dimensional holes closing algorithm", DGCI 1996:
  https://rd.springer.com/content/pdf/10.1007/3-540-62005-2_4.pdf
- Aktouf, Bertrand & Perroton, the same, Pattern Recognition Letters 23(5), 2002:
  https://www.sciencedirect.com/science/article/pii/S0167865501001520
- Bertrand & Malandain, topological numbers / 3D simple points, Pattern Recognition Letters 1994:
  https://www.sciencedirect.com/science/article/pii/0167865594900329
- Kong & Rosenfeld, "Digital topology: introduction and survey", CVGIP 1989:
  https://www.sciencedirect.com/science/article/pii/0734189X89901473

**Topology correction of segmentations**
- Shattuck & Leahy, IEEE TMI 2001: https://ieeexplore.ieee.org/document/963819
- Han, Xu & Prince, "Topology correction in brain cortex segmentation", IEEE TMI 2002: https://ieeexplore.ieee.org/document/993130
- Han et al., IEEE TPAMI 2003: https://ieeexplore.ieee.org/document/1201824
- Bazin & Pham, IEEE TMI 2007: https://ieeexplore.ieee.org/abstract/document/4141185
- Bazin & Pham, Medical Image Analysis 2008: https://www.sciencedirect.com/science/article/pii/S1361841508000601
- Ségonne, Pacheco & Fischl, IEEE TMI 2007: https://ieeexplore.ieee.org/document/4141205
- Ségonne, IJCV 2008: https://link.springer.com/article/10.1007/s11263-007-0102-8
- Wood et al., handle removal in volumes, ACM TOG 2004: https://doi.org/10.1145/990002.990007

**Persistent homology / topological simplification**
- Edelsbrunner, Letscher & Zomorodian, Discrete & Computational Geometry 2002:
  https://link.springer.com/article/10.1007/s00454-002-2885-2
- Wagner, Chen & Vuçini, cubical persistent homology, 2012: https://rd.springer.com/content/pdf/10.1007/978-3-642-23175-9_7
- Bauer, Lange & Wardetzky, optimal topological simplification, Discrete & Computational Geometry 2012:
  https://link.springer.com/article/10.1007/s00454-011-9350-z
- Gyulassy et al., IEEE Visualization 2005: https://ieeexplore.ieee.org/abstract/document/1532839
- Kaji, Sudo & Ahara, Cubical Ripser (the `cripser` package): https://arxiv.org/abs/2005.12692,
  code https://github.com/shizuo-kaji/CubicalRipser_3dim

**Oriented closing / membrane gap filling**
- Talbot & Appleton, path openings and closings, Image and Vision Computing 2007:
  https://www.sciencedirect.com/science/article/pii/S0262885606002575
- Weickert, coherence-enhancing diffusion, IJCV 1999: https://link.springer.com/article/10.1023/A:1008009714131
- Martinez-Sanchez et al., TomoSegMemTV (cryo-ET membranes), Journal of Structural Biology 2014:
  https://www.sciencedirect.com/science/article/pii/S1047847714000495, code https://github.com/anmartinezs

**Surface / mesh hole filling**
- Liepa, "Filling holes in meshes", SGP 2003: https://diglib.eg.org/items/bd5c3658-4de6-4336-a7bd-0baf4f5618ac
- Kazhdan, Poisson surface reconstruction ⚠ (not looked up)

**Topology-aware losses (need retraining; context only)**
- Hu et al., NeurIPS 2019: https://papers.neurips.cc/paper/8803-topology-preserving-deep-image-segmentation.pdf
- Shit et al., clDice, CVPR 2021:
  https://www.openaccess.thecvf.com/content/CVPR2021/html/Shit_clDice_-_A_Novel_Topology-Preserving_Loss_Function_for_Tubular_Structure_CVPR_2021_paper.html
- Stucki et al., Betti matching, ICML 2023: https://proceedings.mlr.press/v202/stucki23a.html

**Seismic horizons**
- Wu & Fomel, least-squares horizons with local slopes, Geophysics 2018: doi 10.1190/geo2017-0830.1 ⚠
- Wu & Hale 2016 ⚠ (not found)

**Connected operators** (from the blob-filter survey, from memory, not looked up) ⚠: Salembier et al. 1998 (IEEE TIP);
Breen & Jones 1996 (CVIU).

