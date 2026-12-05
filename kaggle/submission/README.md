# Kaggle submission pipeline

This is a code competition. The hidden test volumes exist only inside Kaggle, so
a scored submission is a Kaggle notebook run, not an uploaded file. Kaggle
re-runs the notebook on the hidden test set (internet off) and scores the
`submission.zip` it writes. The zip holds one `{id}.tif` uint8 mask per test
volume, where 1 marks surface.

- `infer.py` is the notebook source, written as a plain script with `# %%` cells.
- `build_notebook.py` converts `infer.py` into `build/kaggle_submission/`
  (`.ipynb` + `kernel-metadata.json`, private kernel, internet off).

## Run locally

```bash
VESUV_DATA_DIR=data/raw VESUV_WORK_DIR=/tmp/kw .venv/bin/python kaggle/submission/infer.py
```

## Push and submit

```bash
.venv/bin/python kaggle/submission/build_notebook.py [--gpu] [--dataset user/weights-dataset]
.venv/bin/kaggle kernels push -p build/kaggle_submission
.venv/bin/kaggle kernels status mgabor922/vesuvius-surface-submission   # wait for COMPLETE
.venv/bin/kaggle competitions submit vesuvius-challenge-surface-detection \
    -k mgabor922/vesuvius-surface-submission -v <version> -f submission.zip -m "<message>"
.venv/bin/kaggle competitions submissions vesuvius-challenge-surface-detection
```

## Kaggle environment gotchas (verified Dec 2026)

- Competition data mounts at `/kaggle/input/competitions/vesuvius-challenge-surface-detection`.
  Older public notebooks used `/kaggle/input/vesuvius-challenge-surface-detection`,
  so `infer.py` searches for `test.csv` instead of hard-coding a path.
- `imagecodecs` is not installed. Input TIFFs are LZW-compressed, so they are read
  with PIL, as the official metric does. Output masks are written uncompressed and
  the zip compresses them.
