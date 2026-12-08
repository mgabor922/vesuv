"""nnU-Net trainer with a "tolerant recall" loss term (our model-side idea, 2026-12-07).

Motivation (measured on validation): predicted sheets contain hundreds of holes (gaps where the
probability dips inside a sheet), while the labels are only accurate to about ±1 voxel. Standard
Dice/CE demand the exact label voxels, so they are noisy about where the gap-free sheet should be.

Extra term, full resolution only:
    p_max = maxpool3d(p_surface, kernel 3, stride 1)      # best probability within 1 voxel
    L_tol = mean over GT sheet voxels of  -log(p_max)
Every labelled sheet voxel must have a confident prediction *somewhere within 1 voxel*, so sheets
are pushed to be continuous (no gaps) without being forced onto the exact, noisy label position.
Only label-1 voxels contribute, so label-2 (ignored) voxels never enter the term.

Related work to cite: tolerance-based / boundary-tolerant Dice variants and skeleton recall
(Kirchhoff et al. 2024), which also add a recall-type term on thin structures.

Everything else is identical to the stock nnUNetTrainer (reference run).
"""
import torch
import torch.nn.functional as F
from torch import nn

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

TOL_WEIGHT = 0.5


class SegAndTolRecallLoss(nn.Module):
    def __init__(self, seg_loss, weight=TOL_WEIGHT):
        super().__init__()
        self.seg_loss = seg_loss
        self.weight = weight
        self.last = {}

    def forward(self, output, target):
        l_seg = self.seg_loss(output, target)
        ds = isinstance(output, (list, tuple))
        out0, t0 = (output[0], target[0]) if ds else (output, target)
        p = torch.softmax(out0.float(), 1)[:, 1:2]
        pmax = F.max_pool3d(p, kernel_size=3, stride=1, padding=1)
        fg = (t0 == 1).float()
        n = fg.sum().clamp(min=1)
        l_tol = -(torch.log(pmax.clamp(min=1e-6)) * fg).sum() / n
        self.last = {"seg": float(l_seg.detach()), "tol": float(l_tol.detach())}
        return l_seg + self.weight * l_tol


class nnUNetTrainerTolRecall(nnUNetTrainer):
    def _build_loss(self):
        return SegAndTolRecallLoss(super()._build_loss())

    def on_train_epoch_end(self, train_outputs):
        super().on_train_epoch_end(train_outputs)
        if self.loss.last:
            self.print_to_log_file(f"last batch: seg_loss {self.loss.last['seg']:.4f} "
                                   f"tol_recall {self.loss.last['tol']:.4f}")


class nnUNetTrainerTolRecall_smoke(nnUNetTrainerTolRecall):
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 2
        self.num_iterations_per_epoch = 20
        self.num_val_iterations_per_epoch = 5
