"""Convert infer.py (``# %%`` cells) into a Kaggle notebook + kernel-metadata.json.

Usage: python kaggle/submission/build_notebook.py [--gpu] [--out build/kaggle_submission] [--slug NAME]
"""
import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).parent
SLUG = "vesuvius-surface-submission"
USER = "mgabor922"


def to_cells(src: str):
    cells = []
    for chunk in re.split(r"^# %%", src, flags=re.M)[1:]:
        header, _, body = chunk.partition("\n")
        if "[markdown]" in header:
            lines = [re.sub(r"^# ?", "", l) for l in body.strip("\n").splitlines()]
            cells.append({"cell_type": "markdown", "metadata": {}, "source": "\n".join(lines)})
        else:
            cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                          "outputs": [], "source": body.strip("\n")})
    return cells


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--out", default="build/kaggle_submission")
    ap.add_argument("--dataset", action="append", default=[], help="extra dataset sources (user/slug)")
    ap.add_argument("--slug", default=SLUG, help="kernel name; a new name = a separate notebook on Kaggle")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    nb = {"cells": to_cells((HERE / "infer.py").read_text()),
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    (out / f"{a.slug}.ipynb").write_text(json.dumps(nb, indent=1))
    meta = {"id": f"{USER}/{a.slug}", "title": a.slug, "code_file": f"{a.slug}.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": True,
            "enable_gpu": a.gpu, "enable_internet": False,
            **({"machine_shape": "NvidiaTeslaT4"} if a.gpu else {}),
            "dataset_sources": a.dataset,
            "competition_sources": ["vesuvius-challenge-surface-detection"],
            "kernel_sources": [], "model_sources": []}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"built {out}")


if __name__ == "__main__":
    main()
