# Handover: post-processing exploration (small-piece removal track)

**Update 2026-12-09:** phase 1 research is done. See [PHASE1_POSTPROCESSING_PLAN.md](PHASE1_POSTPROCESSING_PLAN.md): blob
taxonomy, measured ceilings (a perfect whole-blob filter is worth +0.0045 over 20k on all 79; the quick set cannot see it),
and the ablation plan.

For an agent continuing this project. Read this first; it is self-contained. Deep details:
[PROJECT_LOG.md](PROJECT_LOG.md) (chronological log, every number), [../docs/overview.md](../docs/overview.md)
(figures), [EXTERNAL_SOURCES.md](EXTERNAL_SOURCES.md) (what we took from others).

## 0. Your task and the rules of the game

**Goal:** replace or improve **`remove_small_components`** in `vesuv/postprocess.py` (the call inside
`vesuv/pipeline.py::probability_to_mask`). Today it is `cc3d.dust(mask, threshold=20_000, connectivity=26)`: label the
predicted mask into 26-connected components (blobs) and delete every blob with fewer than 20,000 voxels. The step
and its size came from the 1st/2nd-place solutions. We want something of **our own** that decides better which predicted
blobs to keep and which to delete, scoring at least as well (+0.006 over not filtering at all, see section 4).

**Not the target: the "crumbs" from the ignore mask** (section 5, finding 2). They are created by the scorer *after*
our post-processing, so no filter on our side can see or remove them. Don't spend time on them; they are mentioned only
so you don't mistake them for something this step should fix.

**Two phases (the user decides when to move on):**
- **Phase 1, original ideas only.** Use only the data, our measurements and the findings below. **Do not read Kaggle
  solutions, notebooks, discussions or write-ups.** The point is novelty. If an idea turns out to resemble known work
  later, that's fine, but derive it from our own evidence.
- **Phase 2, only if phase 1 fails.** Now study public solutions (start with the sources in EXTERNAL_SOURCES.md:
  1st place write-up, 2nd place write-up + their notebooks `mariusheuser/interference-with-global-interpolation`) and
  improve on or combine their ideas. Record every source you read in EXTERNAL_SOURCES.md, marking reviewed vs used.

**Rules:**
- Every claim needs a number from the official metric. Report score **and** its parts (topo, sdice, voi, pieces, holes).
- Iterate on the **quick set** (14 volumes, `val_quick`): differences < ~0.01 there are noise. Confirm anything
  promising on the full **79-volume `val`** before calling it a result.
- Before building anything expensive, run a **ceiling test** (an oracle using GT that bounds the possible gain).
  Ceiling tests that *edit voxels* can have side effects; one of ours lowered the score and was buggy (section 5).
  **A correct ceiling can never score below the baseline**; if it does, there is a bug.
- Never tune on the hidden test set (impossible anyway) and never use val labels inside a method.
- Log results in PROJECT_LOG.md (newest findings in the relevant section) and keep the user informed with plain
  explanations; the user wants clear, example-based explanations and no unexplained numbers or jargon.
- Leave the existing pipeline in `vesuv/` unchanged unless a new method is validated on all 79 volumes and the user agrees.

## 1. The problem in 30 seconds

- Input: 3D CT crops (uint8, mostly 320³ voxels; z = scroll axis) of carbonised papyrus scrolls. Labels: 0 background,
  1 papyrus sheet (~3 voxels thick, position accurate to ~±1 voxel), **2 not annotated** (~50% of each volume).
- Score per volume = **0.30 Topo + 0.35 SurfaceDice + 0.35 VOI** (official `topometrics`, byte-identical to Kaggle's):
  - The scorer first **sets our prediction to 0 wherever GT = 2**, then scores. It does no clean-up afterwards.
  - **SurfaceDice:** surface voxels within 2 voxels of the other surface (forgiving).
  - **VOI:** 1/(1+0.3·(split+merge)) on **26-connected** components over pred ∪ GT. Background counts as a "piece",
    so any voxel that is sheet in one and not the other hurts it (1-voxel offsets are punished).
  - **Topo:** Betti matching with **6-connectivity** (face neighbours only), computed separately in the **8 octant
    sub-cubes** (volume halved along each axis). Per feature type (dim 0 pieces, dim 1 holes, dim 2 cavities):
    F1 = 2·matched / (pred + gt), where "matched" = same feature **at the same location**. Types absent in both are
    dropped; weights 0.34/0.33/0.33 renormalised. A single extra feature in an otherwise empty type costs a lot.

## 2. Repository

```
vesuv/            pipeline package (what produces the score)
  pipeline.py       probability_to_mask(): THE post-processing used for submission (edit point if adopted)
  postprocess.py    remove_small_components(), make_watertight() (edge + corner diagonal plug)
  metric.py         score_volume(pred, label) -> dict(score, topo, sdice, voi, voi_split, voi_merge,
                    pieces_pred, pieces_gt, holes_pred, holes_gt, holes_matched)
  data.py           load_split(), read_volume(), label_path(), image_path(), load_probability()
  inference.py      Predictor (sliding-window inference)
scripts/          prepare_data.py, train.sh, predict.py, evaluate.py, package_kaggle_model.py
experiments/      all past experiments, grouped (README.md lists them with outcomes)
  _common.py        dust(mask, n) and score(pred, label) aliases
  postprocessing/   eval_variants.py (score many variants), ideas.py (tested, not adopted), sweep_threshold.py
  oracles/          ceiling tests (oracle_slivers.py, oracle_pieces.py, merge_voi_cost.py, ...)
  diagnostics/      prove_crumbs.py, piece_anatomy.py, topo_remaining.py, gt_holes.py, ...
  viewers/          error_viewer.py (3D crops of errors, one column per variant), render_diag_contacts.py
configs/splits.json   train (707), val (79), val_quick (14)
docs/overview.md      visual overview
```

**Environments:**
- `.venv` (py3.12): torch, nnunetv2, everything except the metric.
- `.venv-metric` (py3.11): the official metric plus `vesuv`. **Anything that scores must run here.**
- Run experiment scripts as modules from the repo root: `.venv-metric/bin/python -m experiments.<group>.<name>`.

**Resources:** 1× A100 80 GB, 22 CPU cores, 117 GB RAM. Scoring is CPU-bound, about 30–60 s per volume per variant
(the Betti matching). With 14–18 workers RAM peaks around 70 GB: don't exceed ~16 workers, and don't run two big
scorings at once. The GPU may be busy with training (tmux `train_all`, see section 7); post-processing needs no GPU.

## 3. Inputs you work from

- **Saved probabilities**, reference model (fold 0, trained on 707 volumes), for all 79 val volumes:
  `outputs/val/nnref_pred/{id}.npz`. nnU-Net format; read with `vesuv.data.load_probability(path)` → float32 (Z,Y,X),
  the sheet probability. 12 GB in total, ~150 MB each.
- Labels: `data/raw/train_labels/{id}.tif` (`vesuv.data.read_volume`). Images: `data/raw/train_images/{id}.tif`.
- The final model (fold `all`) won't have honest validation predictions (it trains on val), so **develop on
  `nnref_pred`**. Its post-processing settings transfer.

**Score one variant, the template to copy:**

```python
# .venv-metric/bin/python -m experiments.postprocessing.my_variant
from multiprocessing import Pool
import numpy as np, pandas as pd
from vesuv.data import load_split, load_probability, read_volume, label_path
from vesuv.metric import score_volume
from vesuv.postprocess import make_watertight, remove_small_components

def run(vid):
    prob = load_probability(f"outputs/val/nnref_pred/{vid}.npz")
    gt = read_volume(label_path(vid))
    base = remove_small_components(make_watertight(prob > 0.3, prob), 20_000)   # current pipeline
    mine = ...                                                                   # your variant
    return [dict(id=vid, variant=n, **score_volume(m, gt)) for n, m in (("baseline", base), ("mine", mine))]

if __name__ == "__main__":
    with Pool(14) as p:
        df = pd.DataFrame([r for rs in p.map(run, load_split("val_quick")) for r in rs])
    print(df.groupby("variant")[["score", "topo", "sdice", "voi", "pieces_pred", "pieces_gt", "holes_pred"]].mean())
```

- `scripts/evaluate.py --probs DIR --split val_quick` scores the current pipeline. `experiments/postprocessing/eval_variants.py`
  has a dict of variants plus `--quick`.
- Quick-set baseline: **0.6106** (Topo 0.347, SDice 0.881, VOI 0.566, 155 pieces vs GT 31, 416 holes vs GT 41).
- Full-val baseline: **0.6108**.
- To look at what a variant changes, add a column to the error viewer:
  `.venv-metric/bin/python -m experiments.viewers.error_viewer render --variant name=outputs/val/nnref_pred:thr=0.3,min_cc=20000 --out outputs/viewer/x`.
  For new variants you need to extend `make_pred` in that file.

## 4. Current pipeline and what each step gives (79 val, reference model)

| Step | Score | Notes |
|---|---|---|
| argmax (threshold 0.5) | 0.578 | nnU-Net default |
| threshold 0.3 | 0.595 | the 0.2–0.4 range is flat; 1st place used 0.20–0.26 |
| + remove components < 20k voxels (26-conn) | 0.601 | **the step to replace** (1st/2nd-place idea; 20k is 1st place's value) |
| + watertight plug (6-connect edge/corner diagonal contacts) | **0.611** | 1st-place idea, our implementation |

**What the current filter does and doesn't do:**
- It sees our mask only (before the scorer's ignore-mask cut). A blob is deleted purely by size; probability, shape and
  position are ignored. So a small real sheet fragment is deleted, and a large false blob is kept.
- Measured (79 val, before the watertight plug): at thr 0.3, sizes 0 / 20k gave 0.595 / 0.601;
  at thr 0.4, sizes 0 / 1k / 20k gave 0.587 / 0.591 / 0.594. The gains come mostly from Topo; VOI and SurfaceDice barely
  move. Sizes above 20k are untested, and no size between 1k and 20k was tested at thr 0.3.
- The headroom it can address: about 12 predicted pieces per volume overlap no GT sheet (false blobs, plus unlabelled
  real sheets). Deleting exactly those, using GT, gives **+0.014** (`experiments/oracles/oracle_pieces.py`; that oracle
  works on the cut mask, so it's an approximate ceiling for a pre-cut filter). So the realistic prize is a fraction
  of +0.014, plus not deleting good small fragments.
- After a filter, the scorer still counts ~33 pieces vs ~31 GT (25 matched) per volume, excluding crumbs. The ~8 extra and
  ~6 missed are not characterised yet, and are worth looking at first.

## 5. Key findings (all measured; see PROJECT_LOG.md for details)

1. **6-connectivity.** Thin slanted predicted sheets touch only diagonally, so the scorer counts them as many pieces
   plus holes (71 vs 13 pieces depending on connectivity). Fixed by the watertight plug (+0.010). Corner contacts are rare (+0.0004).
2. **Crumbs from the ignore mask are 75% of the pieces Topo counts.** The scorer zeroes our prediction where GT = 2. Where
   our (often correct, real) sheets cross the annotation boundary, the jagged cut leaves 1–10-voxel crumbs. 122 per
   volume vs 38 GT pieces; 96% were part of a > 10k-voxel predicted sheet before the cut. Removing exactly them (using
   the true mask): **0.611 → 0.647**. Not achievable without the hidden mask. Predicting the annotated region was
   **dropped by the user**: which wraps get annotated is a human choice, and wrong guesses delete labelled sheets.
   (`diagnostics/prove_crumbs.py`, figure `docs/figures/crumbs_628488599.png`.)
3. **Holes term:** we match ~0 GT holes (even GT shifted by 1 voxel matches only 9 of 41). Hole F1 ≈ 0 whatever we
   predict, *unless* a volume has exactly 0 predicted holes and GT has 0, in which case the term drops out and Topo jumps
   (e.g. 0.48 → 0.88). 4 of 14 quick (30 of 79 val) volumes have 0 GT holes. Our holes exist before the cut (median 618
   per volume unmasked, 240 after). Persistence fill cut them from 345 to 94 without score change (only zero counts).
   Estimated ceiling for "zero holes" ≈ +0.02 (not measured on the final pipeline).
4. **VOI is limited by ±1-voxel position**, not thickness: pred ∪ GT = 45% agree, 38% within 2 voxels of the other side,
   17% far. GT shifted by 1 voxel scores VOI 0.634 (we have 0.566). Thickness re-rendering made things worse.
5. **Merges are rare** (0.4 merged pieces per volume): perfect splitting +0.0007 (VOI relabel measurement,
   `oracles/merge_voi_cost.py`). The first voxel-cutting merge oracle was **buggy** (lowered the score), see the log.
6. **Labels are incomplete:** some clearly visible sheets are unlabelled; predicting them costs SurfaceDice and Topo.

## 6. What has been tried (don't repeat without a new angle)

| Idea | Result (Δ vs 0.611 baseline unless noted) |
|---|---|
| Higher thresholds 0.4–0.7 | worse (more holes) |
| Per-sheet closing r=3, fill_holes (1st place) | ≤ +0.0007 (noise) |
| Ridge thickness re-rendering (ours) | −0.014 |
| Persistence-guided hole fill, weak holes only (ours) | ~0 (holes 345 → 94, but not to 0) |
| Distance-to-sheet head model + distance rendering (ours) | −0.008; with baseline PP a tie |
| Tolerant-recall loss model (ours) | −0.017 (speckled sheets, 7× more holes) |
| Fragment stitching (ceiling) | +0.002 |
| Merge splitting (ceiling, correct version) | +0.0007 |
| Remove pieces touching no GT (ceiling) | +0.014 |
| Remove ignore-mask crumbs with true mask (ceiling) | +0.037 |

## 7. State of the project / timing

- Deadline: work until **Wednesday 2026-12-09**; presentation Thursday.
- Final model `scripts/train.sh all` (all 786 volumes) is at epoch ~960 of 1000 at 09:40 on 12-09, so `checkpoint_final.pth`
  is due ~10:20. **The user/main agent will package and submit it** (Kaggle scoring takes ~2.5 h). Don't touch tmux
  `train_all` or the GPU while that's running.
- Kaggle so far: fold-0 reference + current pipeline → **0.592 private / 0.574 public**. Validation overestimates the
  leaderboard by ~0.02–0.04.
- A post-processing change can still go into the final submission if it's validated on all 79 volumes early enough.
  It's a one-function change in `vesuv/pipeline.py`, then re-package (`scripts/package_kaggle_model.py`).

## 8. Starting points for phase 1 (suggestions, not instructions)

The question for every blob: keep or delete? Size is one signal; our data suggests others:
- **Blob quality:** mean or max probability inside the blob; how sharply probability drops at its edge; sheet-likeness
  (do its voxels lie on a thin surface? e.g. the ratio of PCA eigenvalues); thickness; the fraction of the blob that is
  only 1 voxel thick.
- **Context:** distance to the nearest large sheet; is it parallel to its neighbours (sheets in one volume are roughly
  parallel, with normals in the xy plane)? Position relative to the volume border.
- **Persistence:** how far the threshold would have to drop for the blob to join a large sheet (cripser, ~20 s per volume).
  A fragment of a real sheet joins quickly; an isolated false blob doesn't. Possibly *reconnect* instead of delete.
- **Relative size:** a threshold relative to the volume's largest sheets, or per scroll, instead of a fixed 20k.
- First **characterise** the deleted and kept blobs against GT (e.g. a table of blob size, mean probability and GT
  overlap), to see which signal separates good from bad. `experiments/diagnostics/piece_anatomy.py` and `topo_remaining.py`
  are starting code.
- Check the cost side: deleting a blob that overlaps GT loses SurfaceDice and VOI, and can unmatch a GT piece.
- Don't use labels inside the method (only for evaluation), and don't try to predict the ignore region (dropped by the user).
