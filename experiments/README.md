# Experiments (not part of the submitted pipeline)

Everything we tried, measured or looked at that did **not** end up in the scoring pipeline. Results
and reasoning are in [agent-context/PROJECT_LOG.md](../agent-context/PROJECT_LOG.md). The pipeline itself
lives in [`vesuv/`](../vesuv) and [`scripts/`](../scripts).

Run everything **as a module from the repository root** (the scripts import each other as a package and
use paths relative to the root):

```bash
.venv-metric/bin/python -m experiments.oracles.oracle_slivers      # needs the official metric
.venv/bin/python -m experiments.trainers.predict_dist               # needs torch
```

Most analyses read saved validation probabilities from `outputs/val/<model>_pred/` (created with
`scripts/predict.py` or `legacy/predict_with_nnunet.sh`) and use the quick split (`configs/splits.json` →
`val_quick`). `_common.py` holds the `dust` / `score` aliases they share.

| Folder | What | Outcome |
|---|---|---|
| `data_audit/` | `audit_dataset.py`: per-volume stats (shapes, labels, sheets, thickness). `sheet_orientation.py`: sheet normals. | z is always the scroll axis; labels ~3 voxels thick; the 20 deprecated volumes were relabelled |
| `postprocessing/` | `eval_variants.py`: score many post-processing variants. `sweep_threshold.py`: threshold × min-component grid. `ideas.py`: tested ideas that were not adopted (ridge re-rendering, persistence hole fill, per-sheet closing, fill_holes). | thr 0.3 + remove < 20k + watertight adopted (0.611); everything in `ideas.py` ≤ +0.001 or worse |
| `trainers/` | `nnUNetTrainerDist.py` (distance-to-sheet head), `nnUNetTrainerTolRecall.py` (tolerant recall loss), their train/predict scripts | both negative (0.610 tie / 0.593) |
| `oracles/` | Ceiling tests that use GT to bound what an idea could gain: thickness, fragment stitching, merge splitting (`merge_voi_cost.py` is the correct one), false pieces, ignore-mask slivers, gap decomposition | stitching +0.002, merges +0.0007, slivers +0.04 (needs hidden labels) |
| `diagnostics/` | Measurements behind the metric findings: 6-connectivity (`plug_probe.py`, `holes_probe.py`), crumbs from the scorer's ignore mask (`prove_crumbs.py`, `piece_anatomy.py`), remaining Topo (`topo_remaining.py`, `gt_holes.py`, `pred_holes_origin.py`) | see PROJECT_LOG.md |
| `viewers/` | `error_viewer.py`: 3D crops of merges, splits, specks and holes, one column per variant. `render_diag_contacts.py`: diagonal-contact zooms | figures in `agent-context/figures/` |
| `legacy/` | Superseded by `scripts/`: nnU-Net's own predictor (`predict_with_nnunet.sh`, produced `outputs/val/nnref_pred`) and `score_dir.py` | |

Caveat: these are research scripts kept for reproducibility of the reported numbers. They were moved and
their imports rewired during the cleanup (2026-12-08). All imports were checked to resolve, and two were
re-run with identical results (`oracles/oracle_slivers.py`, `postprocessing/eval_variants.py`); the rest were not
re-run.
