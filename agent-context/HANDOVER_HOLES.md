# Handover: the holes track (post-processing, phase 1 = original ideas only)

For a new agent. This file is self-contained: read it fully before anything else. Written 2026-12-09.

## 0. Your task, deliverable and rules

**Goal:** find our own post-processing that removes the **holes** in our predicted papyrus sheets, so that as many
volumes as possible end with **exactly zero holes** (why exactly zero: section 3), without hurting the other score parts.

**Deliverable for phase 1:** `agent-context/PHASE1_HOLES_PLAN.md`, then stop and report to the user. Use the sister
document [PHASE1_POSTPROCESSING_PLAN.md](PHASE1_POSTPROCESSING_PLAN.md) (blob filter track) as the template for structure
and tone. It should contain:
1. **An intro for the user** explaining what our holes are, with renders. Examples: where they sit, what they look like in
   the CT and the probability map, and why they exist. Build a viewer for this (section 6) and iterate on it: look at
   the renders yourself and improve the tool until a non-expert understands a hole from one picture.
2. **Measured ceilings** (section 5) before proposing anything expensive.
3. **A short literature survey** on hole/gap removal in 3D binary and probability volumes (general literature only, see rules).
4. **A table of candidate techniques** for an ablation, each label-free, with its parameter grid, what it targets and
   where the idea came from (our data or the literature).
5. **The ablation protocol and time estimate.** Then stop. The user prompts you to run the ablation; you run it
   methodically, one technique at a time, and log every number.

**Two phases (the user decides when to switch):**
- **Phase 1 (now): novelty.** Use only our data, our measurements, this file and general scientific literature
  (topology, mathematical morphology, persistent homology, surface reconstruction, connectomics, cryo-ET membranes,
  medical imaging, seismic horizons, ...).
- **Phase 2 (only when the user says so):** you may then read public competition solutions and see whether they add
  anything on top of the phase 1 results.

**Do NOT read in phase 1** (they contain summaries of other teams' solutions):
- Anything on kaggle.com about this competition (solutions, write-ups, notebooks, discussions), or web pages that discuss
  "Vesuvius Challenge surface detection" solutions. General Vesuvius background (scrollprize.org) is fine.
- `agent-context/EXTERNAL_SOURCES.md`, `agent-context/HANDOVER.md`, `agent-context/HANDOVER_POSTPROCESSING.md`,
  `docs/overview.md`, the "Competition landscape" section of `PROJECT_LOG.md`, `external/`, `build/`, `kaggle/`.
- Code comments that cite other teams (e.g. in `vesuv/pipeline.py`, `vesuv/postprocess.py`, `experiments/postprocessing/ideas.py`,
  `eval_variants.py`). You may use these files' **functions**; just don't follow their links.
- `PROJECT_LOG.md` you may search for specific numbers, but don't read it end to end; everything you need is summarised below.

**Rules:**
- **Model: only the fold-0 reference model's probabilities** `outputs/val/nnref_pred/{id}.npz` (trained on 707 volumes,
  never saw the 79 val volumes). Never use the fold-`all` model (it trained on the val volumes and is reserved for the final
  Kaggle submission). No GPU needed; the GPU belongs to the user.
- Methods must be **label-free**: labels (GT) only for evaluation and ceilings, never inside a method. Never try to predict
  the ignore region (label 2); the user dropped that idea on purpose.
- Every claim needs numbers from the official metric (`vesuv.metric.score_volume`), reported with its parts
  (score, topo, sdice, voi, pieces, holes).
- Ceilings that edit voxels can have side effects. **A correct ceiling never scores below the baseline**; if it does, it's a bug.
- Don't change `vesuv/` (the submitted pipeline). New code goes in `experiments/` (run as modules from the repo root).
- Log results in `PROJECT_LOG.md` (a new dated section near the end of "Training runs") and keep the user informed with
  plain, example-based explanations, with no unexplained jargon or numbers.
- **Time:** the project deadline is today (2026-12-09); presentation Thursday. Keep an ablation run ≤ 1–2 h; cut the grid if needed.

## 1. The problem in brief

- Input: 3D CT crops (uint8, mostly 320³ voxels; z = the scroll's long axis) of carbonised papyrus scrolls. Labels:
  0 background, 1 papyrus sheet (~3 voxels thick, position accurate to about ±1 voxel), **2 not annotated** (~50% of each volume;
  the outer 3-voxel frame is always 2).
- A 3D U-Net (nnU-Net) gives a per-voxel sheet probability. Our pipeline turns it into a mask
  (`vesuv/pipeline.py::probability_to_mask`): **threshold 0.3 → "watertight plug" → delete 26-connected blobs < 20k voxels.**
  The plug (`vesuv/postprocess.py::make_watertight`) adds a voxel wherever two foreground voxels touch only along an edge or
  corner, because the scorer only counts face contacts (6-connectivity).
- Score per volume = **0.30 Topo + 0.35 SurfaceDice + 0.35 VOI** (`vesuv/metric.py`, byte-identical to the official scorer):
  - The scorer first **sets our prediction to 0 wherever GT = 2**, then scores. It does no cleanup afterwards.
  - **SurfaceDice:** fraction of surface voxels within 2 voxels of the other surface. Thickening a sheet costs a little here.
  - **VOI:** based on 26-connected components over pred ∪ GT. Sensitive to ±1-voxel position and to merging two sheets.
  - **Topo:** Betti matching with **6-connectivity** foreground. The volume is cut into **8 octant sub-cubes** (halved along
    each axis at the middle). Each sub-cube is matched separately, and the counts (matched, predicted, GT) are summed over
    the 8 before scoring. Per feature dimension: dim 0 = pieces, **dim 1 = holes (tunnels)**, dim 2 = cavities (enclosed
    bubbles). F1 = 2·matched / (pred + GT). A dimension with **0 predicted and 0 GT features is dropped** and the weights
    (0.34/0.33/0.33) are renormalised over the remaining ones.

## 2. What we know about holes (all measured, 79 val unless noted)

A **hole** = an opening through a sheet that a string could pass through (a punched hole in paper). Two sheets joined by
two bridges also make one. A **cavity** = a fully enclosed empty bubble.

- Current pipeline: **267 predicted holes per volume vs 12 in GT** (mean; counts summed over the 8 sub-cubes, after the
  scorer's ignore cut). Before the ignore cut our masks have a median 618 holes per volume, 240 after; most holes are ours,
  not made by the scorer.
- **Our holes are mostly real gaps in our sheets**, not 1-voxel pinholes: a radius-3 closing per sheet removed only ~7 of
  ~255 per volume. Where the model is unsure, the probability dips below 0.3 inside a sheet.
- The edge/corner plug *increased* holes (197 → 267): joining staircase pieces closes loops around existing gaps.
- **GT holes are different:** mostly created where the ignore region or the sub-cube cut slices a clean labelled sheet.
  Closing GT with radius 1–2 doesn't remove them. We match **2 of 953** GT holes over all 79 volumes; even GT shifted by
  1 voxel matches only 9 of 41 (quick set). Treat GT holes as unmatchable.
- **Cavities:** not reported by `score_volume` (it only returns dims 0 and 1). Read them from
  `r.topo.counts_by_dim[2]` in `topometrics.leaderboard.compute_leaderboard_score` (see `vesuv/metric.py` for the call).
  The same drop-out logic applies to them; check how often they block a volume.
- **Things already tried** (none got volumes to 0 holes, so none moved the score):

  | Tried | Holes | Score effect |
  |---|---|---|
  | Per-sheet binary closing r=3 | 267 → 260 | +0.0007 (noise), SDice −0.002 |
  | `scipy.ndimage.binary_fill_holes` (fills enclosed cavities only, not tunnels) | unchanged | +0.0007 |
  | Persistence-guided fill: cripser on 1−p, fill holes that close within a threshold drop δ = 0.05/0.1, ≤ 2000 voxels (`experiments/postprocessing/ideas.py::persistence_fill`) | 345 → 94 / 76 (1 volume) | 0 |
  | 6-connected dilation by 1 (6 volumes, threshold 0.5, before the plug existed) | 301 → **2** | 0.610 → 0.600: SDice −0.04 from thickening |
  | Higher thresholds (0.4–0.7) | more holes | worse |
  | Lower thresholds 0.15–0.3 | | flat (0.3 used) |
  | Thinner sheet rendering (ridge / distance field) | holes halved, but pieces up | worse |

  The dilation row is the interesting one: holes almost vanish, but thickening costs SurfaceDice everywhere. The open
  question is how to get that closure **without** paying for it on the whole volume.

## 3. Why exactly zero (the all-or-nothing effect)

The hole F1 = 2·matched / (pred + GT), with matched ≈ 0:
- **Volumes where GT has holes (49 of 79):** the hole F1 is ≈ 0 whatever we do. 100 → 50 holes changes nothing, and
  0 holes is no worse. So closing holes never hurts the hole term; only its side effects (voxels added → SDice/VOI,
  sheets bridged → merges) can hurt.
- **Volumes where GT has 0 holes (30 of 79):** if we also predict 0 holes, the hole dimension is **dropped** and Topo is
  scored on pieces (and cavities) only. One predicted hole keeps the dimension in with F1 = 0.
  - Mean Topo: **0.92** in the 7 volumes already at 0 holes vs **0.28** in the 23 with ≥ 1.
  - Example: vol 1845578058 has 14 holes vs 0 in GT; Topo 0.46.
- Rough earlier estimate of the prize: about **+0.02** on the 79-volume score (not measured on the current pipeline).

Target volumes: `outputs/val/holes_gt0_volumes.csv` (all 30 with GT holes = 0, with our current holes, Topo, score and
whether they're in the quick set). Our current hole counts there: 0 (7 volumes), 1–5 (2: 567464717 has 1, 633046981 has 5),
6–20 (2: 1845578058, 1963069058), > 20 (19, up to 1,824). Several of the > 20 volumes also have Topo ≈ 0.05, because their
pieces term is poor too (scorer crumbs, see below). Dropping the hole term helps them less, so compute the ceiling per
volume from the counts, not from the 0.92 average.

Background you'll see in the numbers, but **not your target:** the scorer's ignore cut leaves ~120 tiny "crumbs" per volume
from our sheets that run along the annotation boundary. They inflate the piece counts; no method of ours can see them.

## 4. Metrics to report (the user asked for both)

- **Primary (score):** number of target volumes reaching **0 holes** (and 0 cavities where GT has none), Topo and total
  score on all 79, with the parts, and Δ vs the current pipeline (0.6108).
- **Secondary (cleaning quality, for the presentation):** how well each technique cleans holes regardless of the score's
  quirks:
  - holes as the scorer counts them (after the ignore cut), per volume, mean and median;
  - **holes in our full mask before the ignore cut** (our own quality, free of annotation artefacts);
  - fraction of holes removed vs baseline.
- **Costs:** voxels added (% of foreground), SurfaceDice and VOI change on the 49 volumes **with** GT holes (where there is
  no hole gain to offset them), new merges (predicted blobs covering ≥ 2 GT sheets), new pieces.

## 5. Where to start

1. **Fast hole counter** (CPU, seconds per volume): the scorer's Betti matching costs ~1–1.5 min per volume. Betti numbers
   alone are cheap: per sub-cube, b0 = 6-connected foreground components, b2 = enclosed background components (26-connected
   background not touching the sub-cube boundary), and b1 = b0 + b2 − χ, where χ is the Euler characteristic of the
   cubical complex (computable from vertex/edge/face/cube counts with array shifts). Validate it against the scorer's
   `holes_pred` on ≥ 5 volumes before trusting it. Use it for all iteration and the scorer only for final numbers.
2. **Exact ceiling**, from the scorer's per-volume counts (`counts_by_dim`): recompute Topo with the hole (and cavity) dims
   set to 0 predicted in the 23 target volumes, and with everything else unchanged. This is analytical: no voxel editing, so
   no side effects. This turns the "+0.02" guess into a number and ranks the target volumes by what they're worth.
3. **Characterise our holes** (the intro): for each hole, its size (smallest patch that closes it), the probability inside
   it (a 0.25 dip vs a true 0.0 gap), whether it lies in one sheet or between two sheets (bridge loop), and whether it is
   near the ignore boundary, the volume border or a sub-cube plane. The scorer's matcher gives the birth coordinates of
   unmatched holes: `experiments/viewers/error_viewer.py::_topo_unmatched`. A table like the blob census
   (`experiments/diagnostics/component_census.py`) and renders like `experiments/viewers/blob_viewer.py` are good starting code.
4. Then the literature survey and the technique table. Our measurements suggest some directions without prescribing them:
   most holes are probability dips, dilation closes them but costs thickness, and one hole per volume ruins the volume.

## 6. Repository and tooling

```
vesuv/            pipeline package: pipeline.py, postprocess.py (make_watertight, remove_small_components),
                  metric.py (score_volume), data.py (load_split, load_probability, read_volume, label_path, image_path)
experiments/      _common.py, diagnostics/, oracles/, postprocessing/, viewers/ (see experiments/README.md)
configs/splits.json   train (707), val (79), val_quick (14)
outputs/val/      nnref_pred/ (probabilities), *.csv results; component_census.csv, oracle_blob_filter_val.csv
                  (per-volume score/holes/pieces of the current pipeline: variant == "size_20000"), holes_gt0_volumes.csv
```

- Environments: `.venv-metric` (py3.11, the official metric + `vesuv`): **anything that scores runs here**:
  `.venv-metric/bin/python -m experiments.<group>.<name>`. `.venv` (py3.12) has torch, nnunetv2. `cripser` is available.
- Labels `data/raw/train_labels/{id}.tif`, images `data/raw/train_images/{id}.tif`.
- Scoring template:

```python
from multiprocessing import Pool
import numpy as np, pandas as pd
from vesuv.data import load_split, load_probability, read_volume, label_path
from vesuv.metric import score_volume
from vesuv.pipeline import probability_to_mask

def run(vid):
    prob = load_probability(f"outputs/val/nnref_pred/{vid}.npz")   # fold-0 model only
    gt = read_volume(label_path(vid))
    base = probability_to_mask(prob)                                # current pipeline (0.6108 on 79 val)
    mine = ...                                                      # your variant, label-free
    return [dict(id=vid, variant=n, **score_volume(m, gt)) for n, m in (("baseline", base), ("mine", mine))]
```

- **Resources:** 22 CPU cores, 117 GB RAM, shared. Scoring is ~1–1.5 min per volume per variant per worker and uses up to
  ~4 GB RAM per worker. Another agent may be running the blob-filter ablation at the same time: check `uptime` and `free -g`,
  and use ≤ 8 workers unless the machine is idle. Never touch tmux `train_all` or the GPU.
- **Iteration set:** the quick set (14 volumes) contains only 4 target volumes, 2 already at 0 holes. Iterate with
  the fast counter on the **30 GT-0 volumes** plus ~10 GT>0 volumes to watch the cost side. Confirm with the official scorer
  on all 79 before calling anything a result.

## 7. When you report back

Like the blob plan: a TL;DR with the ceiling, a plain-language intro with renders, the technique table, the protocol and
time estimate, and the open decisions for the user (with your default for each). Copy the key figures to `docs/figures/`
(`outputs/` is git-ignored). Then wait for the user.
