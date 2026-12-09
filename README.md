# Vesuvius Challenge – Surface Detection

Detect the papyrus sheets in 3D CT crops of carbonised Herculaneum scrolls
([Kaggle competition](https://www.kaggle.com/competitions/vesuvius-challenge-surface-detection)).
Model: nnU-Net ResEnc-M (patch 160³) + our standalone inference + post-processing tuned to the metric.

| | Score |
|---|---|
| Validation (79 held-out volumes, official metric) | 0.616 (0.611 before hole closing) |
| Kaggle, fold-0 model (late submission) | 0.592 private / 0.574 public |

Visual overview (findings with figures): [docs/overview.md](docs/overview.md).
Research log with every experiment, result and decision: [agent-context/PROJECT_LOG.md](agent-context/PROJECT_LOG.md).
External work we used or reviewed: [agent-context/EXTERNAL_SOURCES.md](agent-context/EXTERNAL_SOURCES.md).

## Repository layout

```
vesuv/                      the pipeline that produces the score (python package)
  data.py                   paths, splits, volume and probability I/O
  inference.py              Predictor: nnU-Net-equivalent sliding-window inference without nnunetv2
  postprocess.py            remove small components, watertight (6-connectivity) plug
  topology.py               topological hole closing (seals pinholes in the sheets; numba)
  pipeline.py               probability -> submitted mask; the final settings live here
  metric.py                 official competition metric (topometrics) with competition parameters
scripts/                    entry points of the pipeline
  prepare_data.py           split + nnU-Net dataset + plan/preprocess
  train.sh                  train (stock nnU-Net, fold 0 or all)
  predict.py                predict probabilities for validation volumes
  evaluate.py               score probabilities (through the pipeline) or masks with the official metric
  package_kaggle_model.py   build/upload the Kaggle model dataset
kaggle/submission/          Kaggle notebook (infer.py) and how to submit (README.md)
configs/splits.json         train / val (79) / val_quick (14) volume ids
experiments/                everything tested that is not in the pipeline (see experiments/README.md)
docs/                       overview with figures (docs/figures/)
agent-context/              project log, sources
```

## Setup

Python environments (managed with [uv](https://github.com/astral-sh/uv)):

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch nnunetv2==2.8.1 kaggle pandas tifffile imagecodecs \
    connected-components-3d scipy scikit-image matplotlib
uv pip install --python .venv/bin/python -e . --no-deps
```

The official metric needs Python 3.11 and the organisers' pinned wheels, so it gets its own environment.
Download the Kaggle dataset `sohier/vesuvius-metric-resources` into `external/`, then:

```bash
uv venv --python 3.11 .venv-metric
(cd external && VIRTUAL_ENV=../.venv-metric uv pip install --no-index --find-links=wheels \
    -r topological-metrics-kaggle/requirements.txt setuptools wheel)
(cd external/topological-metrics-kaggle && PATH=$PWD/../../.venv-metric/bin:$PATH bash scripts/build_betti.sh \
    && VIRTUAL_ENV=$PWD/../../.venv-metric uv pip install -e . --no-deps --no-build-isolation)
uv pip install --python .venv-metric/bin/python pandas matplotlib && uv pip install --python .venv-metric/bin/python -e . --no-deps
uv pip install --python .venv-metric/bin/python numba cripser   # numba: vesuv/topology.py; cripser: experiments/ only
```

Data (requires accepting the competition rules on Kaggle and an API token in `~/.kaggle`):

```bash
.venv/bin/kaggle competitions download vesuvius-challenge-surface-detection -p data/zip
python3 -c "import zipfile; zipfile.ZipFile('data/zip/vesuvius-challenge-surface-detection.zip').extractall('data/raw')"
```

## Reproduce

```bash
.venv/bin/python scripts/prepare_data.py                     # ~10 min
tmux new -d -s train 'scripts/train.sh 0'                    # ~15 h on one A100 (fold 0 = 707 train volumes)
.venv/bin/python scripts/predict.py --fold 0 --split val --out outputs/val/ref      # ~30 s per volume
.venv-metric/bin/python scripts/evaluate.py --probs outputs/val/ref --split val     # -> ~0.611
```

Final model: `scripts/train.sh all` (all 786 volumes), then the Kaggle flow in
[kaggle/submission/README.md](kaggle/submission/README.md). For quick iteration use `--split val_quick`
(14 volumes, a few minutes; differences below ~0.01 are noise there).

Versions: nnunetv2 2.8.1, torch 2.15.0, dynamic-network-architectures 0.4.4; one NVIDIA A100 80 GB.
