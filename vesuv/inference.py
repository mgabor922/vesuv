"""Standalone inference for our nnU-Net-trained models (no nnunetv2 dependency).

Rebuilds the network from nnU-Net's plans.json and reproduces nnU-Net's predictor: crop to the nonzero
bounding box, CTNormalization, sliding window with step 0.5 of the patch, Gaussian blending and mirror
test-time augmentation over all 8 flips. Validated against nnUNetv2_predict (99.995% voxel agreement at
p > 0.3). Used locally (scripts/predict.py) and in the Kaggle submission notebook.

Note: the input TIFFs have a zero frame that nnU-Net crops before training and inference. Predicting
on the uncropped volume degrades the whole prediction (agreement drops to ~95%).
"""
import json
import pydoc
from itertools import combinations, product
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

FLIPS = [()] + [c for r in (1, 2, 3) for c in combinations((0, 1, 2), r)]


def _resolve_config(plans: dict, config: str) -> dict:
    cfg = plans["configurations"][config]
    while "architecture" not in cfg:
        parent = plans["configurations"][cfg["inherits_from"]]
        cfg = {**parent, **{k: v for k, v in cfg.items() if k != "inherits_from"}}
    return cfg


def build_network(plans: dict, config: str, num_outputs: int) -> tuple[torch.nn.Module, tuple, dict]:
    """Network, patch size and intensity properties as nnU-Net would build them from plans.json."""
    cfg = _resolve_config(plans, config)
    arch = cfg["architecture"]
    kwargs = dict(arch["arch_kwargs"])
    for k in arch["_kw_requires_import"]:
        if kwargs.get(k) is not None:
            kwargs[k] = pydoc.locate(kwargs[k])
    net = pydoc.locate(arch["network_class_name"])(input_channels=1, num_classes=num_outputs,
                                                    deep_supervision=False, **kwargs)
    props = plans["foreground_intensity_properties_per_channel"]["0"]
    return net, tuple(cfg["patch_size"]), props


def _nonzero_bbox(vol: np.ndarray) -> tuple:
    nz = vol != 0
    sl = []
    for ax in range(3):
        idx = np.flatnonzero(nz.any(axis=tuple(i for i in range(3) if i != ax)))
        sl.append(slice(int(idx[0]), int(idx[-1]) + 1) if len(idx) else slice(0, 0))
    return tuple(sl)


def _window_starts(n: int, p: int, step: float = 0.5) -> list[int]:
    if n <= p:
        return [0]
    k = int(np.ceil((n - p) / (p * step))) + 1
    return [int(round(i * (n - p) / (k - 1))) for i in range(k)]


def _gaussian_weight(patch: tuple, device) -> torch.Tensor:
    g = np.zeros(patch, np.float32)
    g[tuple(p // 2 for p in patch)] = 1
    g = gaussian_filter(g, [p / 8 for p in patch], mode="constant", cval=0)
    g /= g.max()
    g[g == 0] = g[g > 0].min()
    return torch.from_numpy(g).to(device)


class Predictor:
    """Sliding-window predictor for one trained model.

    weights: nnU-Net checkpoint (checkpoint_final.pth) or a plain state dict (e.g. our fp16 export).
    plans:   the model's plans.json.
    """

    def __init__(self, weights, plans, config: str = "3d_fullres_160", num_outputs: int = 2,
                 device: str = "cuda", mirror: bool = True):
        plans = json.loads(Path(plans).read_text())
        self.net, self.patch, self.props = build_network(plans, config, num_outputs)
        sd = torch.load(weights, map_location="cpu", weights_only=False)
        sd = sd.get("network_weights", sd)
        sd = {k.replace("_orig_mod.", ""): v.float() for k, v in sd.items()}
        missing, unexpected = self.net.load_state_dict(sd, strict=False)
        # decoder.encoder.* are references to encoder.* and may be dropped from exported weights.
        assert not unexpected and all(k.startswith("decoder.encoder.") for k in missing), (missing, unexpected)
        self.device = device
        self.net = self.net.to(device).eval()
        self.mirror = mirror
        self._gauss = _gaussian_weight(self.patch, device)

    def _normalize(self, vol: np.ndarray) -> np.ndarray:
        p = self.props
        x = np.clip(vol.astype(np.float32), p["percentile_00_5"], p["percentile_99_5"])
        return (x - p["mean"]) / max(p["std"], 1e-8)

    @torch.no_grad()
    def _sliding_window(self, vol: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(self._normalize(vol))[None, None].to(self.device)
        pad = [max(p - s, 0) for p, s in zip(self.patch, x.shape[2:])]
        if any(pad):
            x = F.pad(x, [0, pad[2], 0, pad[1], 0, pad[0]])
        shape = x.shape[2:]
        out, norm = None, torch.zeros(shape, device=self.device)
        flips = FLIPS if self.mirror else [()]
        for z0, y0, x0 in product(*[_window_starts(n, p) for n, p in zip(shape, self.patch)]):
            sl = (slice(z0, z0 + self.patch[0]), slice(y0, y0 + self.patch[1]), slice(x0, x0 + self.patch[2]))
            tile = x[(slice(None), slice(None)) + sl]
            acc = 0
            with torch.autocast("cuda", enabled=self.device != "cpu"):
                for f in flips:
                    dims = [d + 2 for d in f]
                    o = self.net(torch.flip(tile, dims) if f else tile)
                    acc = acc + (torch.flip(o, dims) if f else o).float()
            acc = acc / len(flips)
            if out is None:
                out = torch.zeros((acc.shape[1],) + tuple(shape), device=self.device)
            out[(slice(None),) + sl] += acc[0] * self._gauss
            norm[sl] += self._gauss
        out /= norm
        return out[:, :vol.shape[0], :vol.shape[1], :vol.shape[2]].cpu().numpy()

    def logits(self, vol: np.ndarray) -> np.ndarray:
        """Network outputs (C, Z, Y, X). Outside the nonzero crop: background (channel 0 logit = 10)."""
        sl = _nonzero_bbox(vol)
        inner = self._sliding_window(vol[sl])
        out = np.zeros((inner.shape[0],) + vol.shape, np.float32)
        out[0] = 10.0
        out[(slice(None),) + sl] = inner
        return out

    def surface_probability(self, vol: np.ndarray) -> np.ndarray:
        """Softmax probability of the sheet class (from the first two output channels)."""
        return softmax_surface(self.logits(vol))


def softmax_surface(logits: np.ndarray) -> np.ndarray:
    l = logits[:2]
    e = np.exp(l - l.max(0, keepdims=True))
    return (e[1] / e.sum(0)).astype(np.float32)
