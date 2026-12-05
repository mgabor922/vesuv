# Vesuvius surface detection: project handover

## Purpose and status

This document summarizes previous conversation and preliminary research as of
2026-12-05. It is context, **not an authoritative specification or a chosen
implementation plan**. The next agent should independently read the
[assignment](https://app.notion.com/p/Senior-ML-Engineer-Take-Home-Assignment-Vesuvius-Challenge-828526be02ce4a8bb3822dfebdb418d0),
the [competition overview](https://www.kaggle.com/competitions/vesuvius-challenge-surface-detection/overview),
the [data page](https://www.kaggle.com/competitions/vesuvius-challenge-surface-detection/data),
the rules, and the evaluation implementation. Reassess the conclusions here,
look for anything missed, and discuss consequential decisions with the user.

The user now has access to an A100 server and plans to set up the project there
with another agent. The A100 model, VRAM, installed software, data, and access
have not been inspected in this conversation. Previously the user had a 4070 Ti
Super. No training, data audit, code implementation, Kaggle submission, or server
setup has been performed as part of this conversation.

The user is experienced with 2D U-Nets and point-cloud segmentation, but is
learning volumetric segmentation and the Vesuvius domain. Explanations grounded
in 2D segmentation, concrete examples, and clear terminology are useful.

## Assignment and constraints

The assignment requests:

- The best practical model for the Kaggle Vesuvius Challenge surface detection
  competition, a trained model, and a leaderboard submission with score and
  account/team name.
- A public GitHub repository containing the data pipeline, training, evaluation,
  inference, and a README explaining how to reproduce the run.
- A presentation of at most 30 minutes, with approximately 20 minutes of
  prepared material: problem formulation, decisions, experiments, failures,
  limitations, and next steps.
- At most **7 days from receipt of the assignment**, including exploration,
  training, and writing. The actual receipt date and remaining time are unknown;
  clarify them with the user. Work need not be full-time.
- The issuer offers GPU compute and 1 TB storage. The user reports that the A100
  server is now available.

The visible grading table awarded 10 points for communication, 10 for novelty
of research ideas, and 5 for leaderboard rank. The page also says all four
criteria matter, but one table row appeared empty in the page view; recheck the
original rather than inferring a missing criterion. A high score alone is not
enough, and copying top solutions is penalized. Equally, a novel idea that does
not work is considered weak.

AI use is encouraged but must be disclosed specifically in the README and one
presentation slide: name the tools and what they were used for. The candidate
must understand and explain decisions. Cite public data, pretrained weights,
notebooks, and code. Check applicable licenses and competition rules; the data
page listed CC BY-NC 4.0.

## Submission access: investigate immediately

The competition ended in February 2026. A prior logged-out browser view showed
a disabled **Late Submission** button; that observation is **not proof** that
late submissions or scoring are unavailable to the user's account. Verify
whether the logged-in user can accept the rules, submit a notebook, and receive
a hidden-test score. Do not claim access is available or unavailable without a
test or authoritative confirmation. If blocked, alert the issuer promptly and
clarify the expected alternative.

Regardless of Kaggle access, a carefully held-out subset of labeled training
volumes can be evaluated locally using the official metric implementation. A
local validation score is not a hidden leaderboard score or rank.

## What the problem is

We are detecting the 3D geometry of papyrus sheets in CT scans of carbonized,
rolled scrolls. A downstream pipeline can use these surfaces to construct
geometry, flatten the sheets, and then attempt ink/text detection. This
competition is **surface detection, not the older ink-detection competition**.

Papyrus has two faces / fiber layers, commonly called recto and verso. The
competition describes the recto as the inward-facing surface associated with
horizontal fibers. It states that an approximate sheet position encompassing
both faces is acceptable; it does not require estimating two faces and taking a
precise midpoint. Do not confuse the two fiber layers of one sheet with adjacent
wraps of the scroll. The major geometric risk is connecting distinct nearby
wraps or breaking a continuous sheet.

## Data and 3D segmentation

The official data page described:

- 3D TIFF CT subvolumes and corresponding training label TIFFs, with variable
  sample dimensions. TIFF pages can represent slices of an already reconstructed
  regular voxel grid; no point-cloud voxelization or CT reconstruction is
  needed.
- Labels: `0` background, `1` foreground, `2` unlabeled/ignored. Most masks cover
  only part of a volume. **Do not silently treat label 2 as negative during
  training.** Check exact behavior in official evaluation.
- Metadata includes a volume ID and a `scroll_id`. The downloadable example test
  image is a copy of a training image, not independent validation. The hidden
  test set was described as approximately 120 volumes.
- The page displayed about 27.32 GB of competition files. Check current file
  counts, size, and download/access conditions directly.

Each input is conceptually `volume[z, y, x]`, with a matching label grid. Slices
along any axis are views through the same volume. Voxel spacing defines physical
distance along each axis and need not be isotropic. Actual TIFF shapes, dtypes,
spacing, axis order, intensity distributions, ignored regions, and source
metadata were **not independently audited**; inspect them rather than assuming
values. Resampling is optional; outputs must match the original grid as required.

A 3D U-Net is analogous to a 2D U-Net with a depth dimension and 3D convolution:
inputs and logits typically have shape `[B, C, D, H, W]`. A `128 x 128 x 128`
patch is a 3D crop, not a transformer token; training uses matching input and
label crops. Inference typically uses overlapping sliding windows and blending
to reconstruct a full-resolution probability volume. Doubling each patch
dimension increases voxel count eightfold. Benchmark memory and throughput on
the actual GPU rather than assuming a feasible configuration.

## Evaluation and geometry

The competition overview specifies:

`score = 0.30 * TopoScore + 0.35 * SurfaceDice + 0.35 * VOI_score`

- Surface Dice measures boundary proximity, with tolerance `2.0` in the
  evaluator's spacing units. Verify actual spacing conventions in the code.
- VOI assesses errors in connected components, including splits and merges.
- TopoScore compares topological features such as components, tunnels/handles,
  and cavities. The official evaluator's topology matching and connectivity are
  important; simple component counts are not a replacement.

Use the [official metric demo](https://www.kaggle.com/code/sohier/vesuvius-2025-metric-demo/)
and its linked resources, verify the exact ignore-mask behavior, dependencies,
and runtime, and report metric components as well as the composite. A tiny
bridge joining two sheets can be topologically severe while barely changing
voxel overlap.

Post-processing changes the **predicted mask**, not the CT input. For example,
it may add foreground to bridge a break or fill a surface puncture, or remove
foreground from a false bridge. These are tradeoffs: a true tear may be
incorrectly filled, and dilation/closing can merge nearby wraps.

One subtlety discussed with the user: 3D `binary_fill_holes` fills background
regions disconnected from the array boundary, i.e. enclosed cavities. A
puncture through a thin sheet may look enclosed in one 2D slice but have a
background path around/through the sheet in 3D, so it is generally not an
enclosed cavity and is not automatically filled. Slice-wise filling is
orientation-dependent. Exact results depend on voxel connectivity and
boundaries.

## Prior research into leading solutions

These are references and reported results, not recommendations to reproduce or
claim their work as novel. Verify the original write-ups and licenses.

- [First place](https://www.kaggle.com/competitions/vesuvius-challenge-surface-detection/writeups/1st-place-solution-for-the-vesuvius-challenge-su):
  nnU-Net ensembles with different patch sizes and substantial post-processing,
  including connected-component filtering and sheet/height-map hole repair.
  Their reported private score improved from 0.596 without post-processing to
  0.627 with it. They said they had not found an effective solution to touching
  sheets.
- [Second place](https://www.kaggle.com/competitions/vesuvius-challenge-surface-detection/writeups/2nd-place-solution-vesuvius-challenge-a-postproc):
  nnU-Net residual-encoder models using 128-cubed and 160-cubed patches,
  ensembles, and local geometry/topology post-processing with multiple
  thresholds. Higher thresholds can separate weak bridges but also remove faint
  genuine sheet regions.
- [Third-place repository](https://github.com/arunodhayan/Vesuvius-Challenge---Surface-Detection):
  the author reports an nnU-Net cascade, rotation/flip augmentation, clDice,
  and a 0.624 private score. Treat reported scores and implementations as
  external claims to check, not independently reproduced results.

## Previous hypotheses, not decisions

The earlier discussion favored a dependable 3D baseline plus one well-tested
research idea rather than copying the winning pipeline. The user has not
approved any specific architecture or experiment.

1. **Hard-example sampling:** test whether emphasizing training crops near
   difficult close approaches, folds, or observed errors improves merge/split
   behavior versus uniform sampling at a matched compute budget. Define
   detection and sampling without leaking validation labels into training.
2. **Local surface-orientation auxiliary task:** investigate whether an
   unsigned surface-normal objective, restricted to trustworthy labels, helps
   geometric consistency. Normals are sign-ambiguous and parallel sheets may
   have similar normals, so this is not by itself a solution to merges.
3. **Evidence-guided conservative repair:** consider local probability/image
   evidence and check for added bridges before accepting a repair. Note that
   geometry-aware repair is already well represented in public solutions; a
   genuine distinction and ablation would be needed.

These ideas are hypotheses, not established results or claims of research
novelty. Independently evaluate practicality, novelty, and alternatives given
the data and time budget.

## Suggested immediate next steps

1. Read the primary sources yourself; confirm submission access, time remaining,
   compute details, and any project-specific preferences with the user.
2. Inspect the A100 server and existing files/environment before changing
   anything. Avoid disrupting shared resources or overwriting user work.
3. Audit a few real volumes and masks: shapes, dtype, range, label counts,
   orientation, spacing where available, and matching IDs. Visualize orthogonal
   slices with foreground and ignore overlays, then inspect representative
   connected components and difficult regions.
4. Design validation before tuning: keep crops from the same volume in one
   split, check for overlapping subvolumes or shared source regions, and assess
   scroll-level generalization when the data distribution permits. State the
   limitations of any split.
5. Build an understandable, reproducible 3D segmentation baseline with correct
   ignored-label handling, sliding-window inference, and official metric
   evaluation. Record versions, configurations, seeds, compute/time, and data
   provenance.
6. Diagnose errors visually and quantitatively, then select and ablate a
   focused idea. Preserve an end-to-end working model/submission pathway and
   leave time for documentation and the presentation.

Do not put credentials in the public repository, presentation, logs, or this
handover. Use the user's approved secure authentication mechanism.
