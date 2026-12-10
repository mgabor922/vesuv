# Kaggle submission pipeline

This is a code competition. The hidden test volumes exist only inside Kaggle, so a scored submission is a
Kaggle notebook run, not an uploaded file. Kaggle re-runs the notebook on the hidden test set (internet off)
and scores the `submission.zip` it writes: one `{id}.tif` uint8 mask per test volume (1 = sheet).

- `infer.py`: the notebook source, a plain script with `# %%` cells. It loads the model dataset (weights,
  plans, and this repo's `vesuv` package under `code/`) and runs `vesuv.inference.Predictor` +
  `vesuv.pipeline.probability_to_mask` on every test volume, splitting volumes over the GPUs.
- `build_notebook.py`: converts `infer.py` into `build/kaggle_submission/` (`.ipynb` + `kernel-metadata.json`,
  private, internet off, T4×2 when `--gpu`).

## Full flow

```bash
# 1. model dataset (weights fp16 + plans + vesuv package + offline wheels) -> Kaggle
.venv/bin/python scripts/package_kaggle_model.py --fold all --name final --upload
# 2. notebook -> Kaggle (runs once on the public test volume; ~100 s per volume per T4)
.venv/bin/python kaggle/submission/build_notebook.py --gpu --dataset mgabor922/vesuv-model-final
.venv/bin/kaggle kernels push -p build/kaggle_submission
.venv/bin/kaggle kernels status mgabor922/vesuvius-surface-submission        # wait for COMPLETE
# 3. submit that notebook version; scoring takes ~2.5 h
.venv/bin/kaggle competitions submit vesuvius-challenge-surface-detection \
    -k mgabor922/vesuvius-surface-submission -v <version> -f submission.zip -m "<message>"
.venv/bin/kaggle competitions submissions vesuvius-challenge-surface-detection
```

## Run locally (end-to-end check before uploading)

Fake a test set from validation volumes, run the notebook against the locally built model dataset, then
score its masks:

```bash
.venv/bin/python scripts/package_kaggle_model.py --fold 0 --name test        # no --upload
# /tmp/fakeq: test.csv with val_quick ids + test_images/ symlinks to data/raw/train_images
VESUV_DATA_DIR=/tmp/fakeq VESUV_WORK_DIR=/tmp/kwq VESUV_MODEL_DIR=build/kaggle_model_test \
    .venv/bin/python kaggle/submission/infer.py
# unzip /tmp/kwq/submission.zip to /tmp/kwq/unz, then
.venv-metric/bin/python scripts/evaluate.py --masks /tmp/kwq/unz --split val_quick
```

Verified 2026-12-08: 0.6108 on val_quick (0.6106 from `scripts/evaluate.py --probs` on nnU-Net's own predictions).

## Kaggle environment gotchas (verified Dec 2026)

- Competition data mounts at `/kaggle/input/competitions/vesuvius-challenge-surface-detection` (older public
  notebooks used `/kaggle/input/vesuvius-challenge-surface-detection`), so `infer.py` searches for `test.csv`.
- `imagecodecs` is not installed and the input TIFFs are LZW-compressed: they are read with PIL.
- Python 3.13: `connected-components-3d` and `dynamic-network-architectures` are shipped as wheels in the
  model dataset and installed offline. `numba` + `llvmlite` (for `vesuv/topology.py`) are shipped too, but
  `infer.py` installs them only if Kaggle's image has no numba (not verified on Kaggle yet; the cp313 wheels were
  tested offline in a clean Python 3.13 venv). The local run needs numba in `.venv` as well.
- Parallel submissions: build into another folder with another kernel name so a pending submission's notebook is not
  replaced, e.g. `--name blob` for the dataset and `build_notebook.py --slug vesuvius-surface-submission-blob
  --out build/kaggle_submission_blob --dataset mgabor922/vesuv-model-blob` (used for submission 59621068).
- Submissions: our scored ones are 59392501 (empty smoke test, 0.199 private) and 59455924 (fold-0 reference,
  0.592 private / 0.574 public). The latter used the dataset `vesuv-model-ref` with the pre-refactor code
  layout, which the current notebook no longer reads.
