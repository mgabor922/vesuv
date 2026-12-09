"""Build (and optionally upload) the Kaggle dataset the submission notebook reads.

Contents of build/kaggle_model_<name>/:
  model_fp16.pth   network weights, fp16, duplicate decoder.encoder.* keys dropped (~406 MB)
  plans.json       the model's nnU-Net plans
  code/vesuv/      this repository's `vesuv` package (inference + pipeline)
  wheels/          offline wheels Kaggle may lack (cc3d, dynamic-network-architectures, numba + llvmlite; cp313)

Usage:
  .venv/bin/python scripts/package_kaggle_model.py --fold all --name final [--upload]
Then: kaggle/submission/README.md
"""
import argparse
import importlib.metadata
import json
import shutil
import subprocess
import sys
from pathlib import Path

import torch

from vesuv.data import ROOT

DEFAULT_MODEL_DIR = ROOT / "data/nnunet/results/Dataset001_Vesuvius/nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres_160"
KAGGLE_USER = "mgabor922"
# numba compiles vesuv/topology.py (hole closing). Kaggle's image usually has numba already; infer.py then skips these.
NUMBA_WHEELS = ["numba==0.68.1", "llvmlite==0.50.0"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    ap.add_argument("--fold", default="all")
    ap.add_argument("--checkpoint", default="checkpoint_final.pth")
    ap.add_argument("--name", required=True, help="dataset becomes <user>/vesuv-model-<name>")
    ap.add_argument("--upload", action="store_true", help="create the dataset, or add a new version if it exists")
    a = ap.parse_args()

    model_dir = Path(a.model_dir)
    out = ROOT / "build" / f"kaggle_model_{a.name}"
    if out.exists():
        shutil.rmtree(out)  # always rebuild from scratch so no stale files end up in the upload
    (out / "wheels").mkdir(parents=True)

    sd = torch.load(model_dir / f"fold_{a.fold}" / a.checkpoint, map_location="cpu", weights_only=False)["network_weights"]
    # Inference only needs the weights (not optimizer state etc.). fp16 halves the size with no measurable
    # change (99.993% voxel agreement). decoder.encoder.* duplicates encoder.* (see vesuv/inference.py).
    torch.save({k: v.half() for k, v in sd.items() if not k.startswith("decoder.encoder.")}, out / "model_fp16.pth")
    shutil.copy(model_dir / "plans.json", out / "plans.json")
    shutil.copytree(ROOT / "vesuv", out / "code" / "vesuv", ignore=shutil.ignore_patterns("__pycache__"))

    # Kaggle runs offline on Python 3.13 and lacks cc3d and dna (numba: see NUMBA_WHEELS); ship wheels, install with --no-index.
    # The version of dynamic-network-architectures must match ours: it defines the network classes.
    dna = importlib.metadata.version("dynamic_network_architectures")
    subprocess.run([sys.executable, "-m", "pip", "download", "-q", "--no-deps", "--only-binary=:all:",
                    "--python-version", "3.13", "--platform", "manylinux_2_28_x86_64",
                    "--platform", "manylinux2014_x86_64", "--platform", "manylinux_2_17_x86_64",
                    "-d", str(out / "wheels"), "connected-components-3d", f"dynamic-network-architectures=={dna}",
                    *NUMBA_WHEELS],
                   check=True)
    slug = f"vesuv-model-{a.name}"
    (out / "dataset-metadata.json").write_text(json.dumps({
        "title": slug, "id": f"{KAGGLE_USER}/{slug}", "licenses": [{"name": "CC-BY-NC-SA-4.0"}],
        "subtitle": f"nnU-Net ResEnc-M 160^3 fold {a.fold} + vesuv inference code"}, indent=1))
    print(f"built {out}")

    if a.upload:
        kaggle = str(Path(sys.executable).parent / "kaggle")
        # First upload creates the dataset; later uploads add a new version (the notebook uses the latest).
        exists = subprocess.run([kaggle, "datasets", "files", f"{KAGGLE_USER}/{slug}"], capture_output=True).returncode == 0
        cmd = ([kaggle, "datasets", "version", "-m", f"fold {a.fold}"] if exists else [kaggle, "datasets", "create"])
        # -r tar: upload the code/ and wheels/ folders as archives (Kaggle unpacks them).
        subprocess.run(cmd + ["-p", str(out), "-r", "tar", "-q"], check=True)
        print(f"uploaded {KAGGLE_USER}/{slug}")


if __name__ == "__main__":
    main()
