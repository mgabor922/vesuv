"""Standalone inference for our nnU-Net-trained models (no nnunetv2 dependency at prediction time).

Why our own inference instead of `nnUNetv2_predict`:
  * the Kaggle notebook runs offline on Python 3.13, where installing nnunetv2 and its dependencies is fragile;
    this module needs only torch, numpy, scipy and `dynamic_network_architectures` (the package nnU-Net
    itself uses to build the network);
  * it lets one code path serve local evaluation and the submission.

It reproduces nnU-Net's predictor step by step:
  1. crop the volume to the bounding box of nonzero voxels (nnU-Net's `crop_to_nonzero`);
  2. CTNormalization: clip to the dataset's 0.5/99.5 percentiles, then z-score with the dataset mean/std
     (statistics from plans.json, i.e. computed over all training foreground voxels, not per volume);
  3. sliding window: patch 160³, step = half a patch, predictions blended with a Gaussian weight that
     trusts the centre of each window more than its borders;
  4. mirror test-time augmentation: average over all 8 combinations of flipping the 3 axes;
  5. softmax of the two segmentation channels -> probability of "sheet".
Validated against nnUNetv2_predict: 99.995% voxel agreement at p > 0.3 (agent-context/PROJECT_LOG.md).

Why step 1 matters: the TIFFs have a zero frame (3 voxels on y/x). nnU-Net crops it before training, so
the network never saw it; predicting on the uncropped volume shifts the window grid and changes the
normalised context, which degraded agreement to ~95%.
"""
import json
import pydoc
from itertools import combinations, product
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

# All subsets of the 3 spatial axes: (), (0,), (1,), (2,), (0,1), (0,2), (1,2), (0,1,2) -> 8 mirrorings.
FLIPS = [()] + [c for r in (1, 2, 3) for c in combinations((0, 1, 2), r)]


def _resolve_config(plans: dict, config: str) -> dict:
    """A plans configuration with its 'inherits_from' chain merged in.

    Our '3d_fullres_160' only overrides patch and batch size and inherits the rest (including the
    architecture) from '3d_fullres'.
    """
    cfg = plans["configurations"][config]
    while "architecture" not in cfg:
        parent = plans["configurations"][cfg["inherits_from"]]
        cfg = {**parent, **{k: v for k, v in cfg.items() if k != "inherits_from"}}
    return cfg


def build_network(plans: dict, config: str, num_outputs: int) -> tuple[torch.nn.Module, tuple, dict]:
    """Network, patch size and intensity properties exactly as nnU-Net builds them from plans.json.

    num_outputs: 2 for our models (background, sheet). The ignore label (2) has no output channel.
    """
    cfg = _resolve_config(plans, config)
    arch = cfg["architecture"]
    kwargs = dict(arch["arch_kwargs"])
    # plans.json stores classes such as torch.nn.Conv3d or InstanceNorm3d as dotted strings.
    for k in arch["_kw_requires_import"]:
        if kwargs.get(k) is not None:
            kwargs[k] = pydoc.locate(kwargs[k])
    # Deep supervision (extra low-resolution outputs) is only used for the training loss.
    net = pydoc.locate(arch["network_class_name"])(input_channels=1, num_classes=num_outputs,
                                                    deep_supervision=False, **kwargs)
    props = plans["foreground_intensity_properties_per_channel"]["0"]
    return net, tuple(cfg["patch_size"]), props


def _nonzero_bbox(vol: np.ndarray) -> tuple:
    """Slices of the tightest box containing all nonzero voxels (step 1 in the module docstring)."""
    nz = vol != 0
    sl = []
    for ax in range(3):
        # Project onto this axis: which positions along it contain any nonzero voxel?
        idx = np.flatnonzero(nz.any(axis=tuple(i for i in range(3) if i != ax)))
        sl.append(slice(int(idx[0]), int(idx[-1]) + 1) if len(idx) else slice(0, 0))
    return tuple(sl)


def _window_starts(n: int, p: int, step: float = 0.5) -> list[int]:
    """Start positions of windows of size p along an axis of length n (nnU-Net's scheme).

    Uses the fewest windows whose spacing is at most step * p, spread evenly so that the first window
    starts at 0 and the last one ends exactly at n. E.g. n=314, p=160: starts [0, 77, 154].
    """
    if n <= p:
        return [0]
    k = int(np.ceil((n - p) / (p * step))) + 1
    return [int(round(i * (n - p) / (k - 1))) for i in range(k)]


def _gaussian_weight(patch: tuple, device) -> torch.Tensor:
    """Per-voxel blending weight for one window: a Gaussian (sigma = patch/8) peaking at the window centre.

    Predictions near a window's border have little context and are less reliable; where windows overlap,
    each voxel's result is dominated by the window it is most central in. This avoids visible seams,
    which could split or bridge sheets.
    """
    g = np.zeros(patch, np.float32)
    g[tuple(p // 2 for p in patch)] = 1
    g = gaussian_filter(g, [p / 8 for p in patch], mode="constant", cval=0)
    g /= g.max()
    g[g == 0] = g[g > 0].min()  # never weight 0, so no voxel ends up with 0 / 0 when normalising
    return torch.from_numpy(g).to(device)


class Predictor:
    """Sliding-window predictor for one trained model.

    weights: an nnU-Net checkpoint (checkpoint_final.pth) or a plain state dict (our fp16 Kaggle export).
    plans:   the model's plans.json (architecture, patch size, intensity statistics).
    num_outputs: output channels of the network (2; 3 for the distance-head experiment).
    mirror:  8-flip test-time augmentation (8x slower; nnU-Net's default).
    """

    def __init__(self, weights, plans, config: str = "3d_fullres_160", num_outputs: int = 2,
                 device: str = "cuda", mirror: bool = True):
        plans = json.loads(Path(plans).read_text())
        self.net, self.patch, self.props = build_network(plans, config, num_outputs)
        sd = torch.load(weights, map_location="cpu", weights_only=False)
        sd = sd.get("network_weights", sd)  # nnU-Net checkpoints wrap the weights with optimizer state etc.
        # Training used torch.compile, which prefixes parameter names with '_orig_mod.'; fp16 exports -> fp32.
        sd = {k.replace("_orig_mod.", ""): v.float() for k, v in sd.items()}
        missing, unexpected = self.net.load_state_dict(sd, strict=False)
        # The ResEnc decoder keeps a reference to the encoder, so every encoder tensor also appears under
        # 'decoder.encoder.*'. Our export drops those duplicates (halves the file); anything else missing or
        # unexpected means the weights do not fit the architecture.
        assert not unexpected and all(k.startswith("decoder.encoder.") for k in missing), (missing, unexpected)
        self.device = device
        self.net = self.net.to(device).eval()
        self.mirror = mirror
        self._gauss = _gaussian_weight(self.patch, device)

    def _normalize(self, vol: np.ndarray) -> np.ndarray:
        """nnU-Net's CTNormalization with the dataset statistics from plans.json."""
        p = self.props
        x = np.clip(vol.astype(np.float32), p["percentile_00_5"], p["percentile_99_5"])
        return (x - p["mean"]) / max(p["std"], 1e-8)

    @torch.no_grad()
    def _sliding_window(self, vol: np.ndarray) -> np.ndarray:
        """Network outputs (C, Z, Y, X) for an already cropped volume: Gaussian-weighted average over windows."""
        x = torch.from_numpy(self._normalize(vol))[None, None].to(self.device)  # (batch 1, channel 1, Z, Y, X)
        # Only for inputs smaller than the patch (none in this dataset, the smallest is 256³): pad at the far
        # end, cut the padding off again at the end.
        pad = [max(p - s, 0) for p, s in zip(self.patch, x.shape[2:])]
        if any(pad):
            x = F.pad(x, [0, pad[2], 0, pad[1], 0, pad[0]])  # F.pad lists the last axis first
        shape = x.shape[2:]
        out = None                                           # running sum of weighted predictions
        norm = torch.zeros(shape, device=self.device)        # running sum of weights per voxel
        flips = FLIPS if self.mirror else [()]
        for z0, y0, x0 in product(*[_window_starts(n, p) for n, p in zip(shape, self.patch)]):
            sl = (slice(z0, z0 + self.patch[0]), slice(y0, y0 + self.patch[1]), slice(x0, x0 + self.patch[2]))
            tile = x[(slice(None), slice(None)) + sl]
            acc = 0
            # Mixed precision as in nnU-Net's predictor: ~2x faster, results within float noise.
            with torch.autocast("cuda", enabled=self.device != "cpu"):
                for f in flips:
                    dims = [d + 2 for d in f]  # spatial axes are dims 2, 3, 4 of the tensor
                    o = self.net(torch.flip(tile, dims) if f else tile)
                    acc = acc + (torch.flip(o, dims) if f else o).float()  # flip the output back before averaging
            acc = acc / len(flips)
            if out is None:
                out = torch.zeros((acc.shape[1],) + tuple(shape), device=self.device)
            out[(slice(None),) + sl] += acc[0] * self._gauss
            norm[sl] += self._gauss
        out /= norm
        return out[:, :vol.shape[0], :vol.shape[1], :vol.shape[2]].cpu().numpy()  # drop padding

    def logits(self, vol: np.ndarray) -> np.ndarray:
        """Network outputs (C, Z, Y, X) for a full volume (raw logits, before softmax).

        Predicts inside the nonzero bounding box only. Outside it (the zero frame) the result is "certainly
        background": channel 0 gets logit 10, all other channels 0.
        """
        sl = _nonzero_bbox(vol)
        inner = self._sliding_window(vol[sl])
        out = np.zeros((inner.shape[0],) + vol.shape, np.float32)
        out[0] = 10.0
        out[(slice(None),) + sl] = inner
        return out

    def surface_probability(self, vol: np.ndarray) -> np.ndarray:
        """Probability (Z, Y, X, float32 in [0, 1]) that each voxel belongs to a papyrus sheet."""
        return softmax_surface(self.logits(vol))


def softmax_surface(logits: np.ndarray) -> np.ndarray:
    """Softmax over the two segmentation channels (background, sheet) -> sheet probability.

    Only channels 0 and 1 are used, so extra auxiliary channels (experiments) do not change it.
    Subtracting the max before exp() avoids overflow.
    """
    l = logits[:2]
    e = np.exp(l - l.max(0, keepdims=True))
    return (e[1] / e.sum(0)).astype(np.float32)
