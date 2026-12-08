"""nnU-Net trainer with an extra distance-to-sheet regression head (model-side idea A).

Identical to the stock nnUNetTrainer (same ResEnc network, plans, augmentation, schedule,
Dice+CE loss with deep supervision and ignore label), except:

* the network has one extra output channel (channel 2);
* that channel is trained, at full resolution only, to regress the Euclidean distance from
  each voxel to the nearest label-1 voxel, clipped at CLIP and normalised to [0, 1]
  (prediction = sigmoid(logit)). The target is computed on the GPU from the augmented label
  crop, so it is always consistent with the augmentation;
* the regression loss is masked where the target is unreliable: within CLIP voxels of an
  ignored (label 2) voxel, where an unlabelled sheet may hide, and within CLIP voxels of the
  crop border, where the nearest sheet may lie outside the crop.

Symlinked into nnunetv2/training/nnUNetTrainer/ (done by experiments/trainers/train_dist.sh) so `nnUNetv2_train -tr`
can find it (see experiments/trainers/train_dist.sh).
"""
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
from torch import autocast, nn

from nnunetv2.training.loss.dice import get_tp_fp_fn_tn
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.helpers import dummy_context

CLIP = 4.0
DIST_WEIGHT = 1.0


class DistanceTarget(nn.Module):
    """Clipped Euclidean distance to the nearest foreground voxel (exact up to `clip`).

    Separable brute-force squared-distance transform: along each axis in turn,
    f(i) = min_k f(i + k) + k^2 for |k| <= ceil(clip). A few ms per 2x160^3 batch.
    """

    def __init__(self, clip=CLIP):
        super().__init__()
        self.clip = clip
        self.r = int(np.ceil(clip))

    @torch.no_grad()
    def forward(self, fg):
        """fg: (B, 1, D, H, W) float {0,1}. Returns distances in voxels, clipped at self.clip."""
        big = float(3 * (self.r + 1) ** 2)
        f = torch.where(fg > 0.5, 0.0, big).float()
        r = self.r
        for dim in (2, 3, 4):
            pad = [0] * 6
            pad[2 * (4 - dim)] = pad[2 * (4 - dim) + 1] = r
            fp = F.pad(f, pad, value=big)
            n = f.shape[dim]
            f = torch.stack([fp.narrow(dim, r + k, n) + k * k for k in range(-r, r + 1)]).amin(0)
        return f.sqrt().clamp(max=self.clip)


class SegAndDistLoss(nn.Module):
    def __init__(self, seg_loss, ignore_label=2, clip=CLIP, weight=DIST_WEIGHT):
        super().__init__()
        self.seg_loss = seg_loss
        self.ignore_label = ignore_label
        self.dist = DistanceTarget(clip)
        self.clip = clip
        self.weight = weight
        self.last = {}

    def forward(self, output, target):
        ds = isinstance(output, (list, tuple))
        seg_out = [o[:, :2] for o in output] if ds else output[:, :2]
        l_seg = self.seg_loss(seg_out, target)
        out0, t0 = (output[0], target[0]) if ds else (output, target)
        with torch.no_grad():
            t0 = t0.float()
            d = self.dist((t0 == 1).float()) / self.clip
            near_ign = self.dist((t0 == self.ignore_label).float()) < self.clip
            valid = ~near_ign
            b = int(np.ceil(self.clip))
            border = torch.ones_like(valid)
            border[:, :, b:-b, b:-b, b:-b] = False
            valid &= ~border
        pred = torch.sigmoid(out0[:, 2:3].float())
        n = valid.sum().clamp(min=1)
        l_dist = (F.smooth_l1_loss(pred, d, reduction="none", beta=0.1) * valid).sum() / n
        self.last = {"seg": float(l_seg.detach()), "dist": float(l_dist.detach()),
                     "valid_frac": float(valid.float().mean())}
        return l_seg + self.weight * l_dist


class nnUNetTrainerDist(nnUNetTrainer):
    @staticmethod
    def build_network_architecture(plans_manager, configuration_manager, num_input_channels,
                                   num_output_channels, enable_deep_supervision=True):
        return nnUNetTrainer.build_network_architecture(plans_manager, configuration_manager, num_input_channels,
                                                        num_output_channels + 1, enable_deep_supervision)

    def _build_loss(self):
        return SegAndDistLoss(super()._build_loss(), ignore_label=self.label_manager.ignore_label).to(self.device)

    def on_train_epoch_end(self, train_outputs: List[dict]):
        super().on_train_epoch_end(train_outputs)
        if self.loss.last:
            self.print_to_log_file(f"last batch: seg_loss {self.loss.last['seg']:.4f} "
                                   f"dist_loss {self.loss.last['dist']:.4f} "
                                   f"dist_valid_frac {self.loss.last['valid_frac']:.3f}")

    def validation_step(self, batch: dict) -> dict:
        data = batch["data"].to(self.device, non_blocking=True)
        target = batch["target"]
        target = [i.to(self.device, non_blocking=True) for i in target] if isinstance(target, list) \
            else target.to(self.device, non_blocking=True)
        with autocast(self.device.type, enabled=True) if self.device.type == "cuda" else dummy_context():
            output = self.network(data)
            del data
            l = self.loss(output, target)
        if self.enable_deep_supervision:
            output, target = output[0], target[0]
        output = output[:, :2]  # segmentation channels only for the pseudo Dice
        axes = [0] + list(range(2, output.ndim))
        output_seg = output.argmax(1)[:, None]
        onehot = torch.zeros(output.shape, device=output.device, dtype=torch.float16)
        onehot.scatter_(1, output_seg, 1)
        mask = (target != self.label_manager.ignore_label).float()
        target = target.clone()
        target[target == self.label_manager.ignore_label] = 0
        tp, fp, fn, _ = get_tp_fp_fn_tn(onehot, target, axes=axes, mask=mask)
        return {"loss": l.detach().cpu().numpy(), "tp_hard": tp.detach().cpu().numpy()[1:],
                "fp_hard": fp.detach().cpu().numpy()[1:], "fn_hard": fn.detach().cpu().numpy()[1:]}

    def perform_actual_validation(self, save_probabilities: bool = False):
        # The stock nnU-Net predictor expects num_segmentation_heads output channels; we run our own
        # inference (experiments/trainers/predict_dist.py) that also exports the distance channel.
        self.print_to_log_file("Skipping nnU-Net's built-in validation; use experiments/trainers/predict_dist.py.")


class nnUNetTrainerDist_smoke(nnUNetTrainerDist):
    """Two tiny epochs to check the pipeline end to end."""

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 2
        self.num_iterations_per_epoch = 20
        self.num_val_iterations_per_epoch = 5
