"""Charbonnier loss with extra weight on flat areas (versioned in lab/nn).

Plain L1/Charbonnier puts ~94% of its value on strokes and edges. Here each pixel weighs
1 + flat_gain * flat, with `flat` matching retarget.flat_weight(y, retarget.RECIPE_PARAMS)
computed on the target's coded Y' channel, normalized to mean 1 per batch.
"""
import torch
import torch.nn.functional as F
from torch import Tensor, nn


def _gauss(sigma: float, device: torch.device, dtype: torch.dtype) -> Tensor:
    r = int(3 * sigma + 0.5)
    x = torch.arange(-r, r + 1, device=device, dtype=dtype)
    k = torch.exp(-(x**2) / (2 * sigma**2))
    return k / k.sum()


def _blur(y: Tensor, sigma: float) -> Tensor:
    k = _gauss(sigma, y.device, y.dtype)
    r = k.numel() // 2
    y = F.conv2d(F.pad(y, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(y, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))


def flat_mask(y255: Tensor, lo: float = 2.0, hi: float = 6.0, halo: int = 3) -> Tensor:
    """y255: (N, 1, H, W) luma codes. 1 in flat areas, 0 on and around strokes."""
    s = _blur(y255, 1.0)
    sp = F.pad(s, (1, 1, 1, 1), mode="replicate")
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=s.device, dtype=s.dtype).view(1, 1, 3, 3)
    gx = F.conv2d(sp, kx)
    gy = F.conv2d(sp, kx.transpose(2, 3))
    g = torch.sqrt(gx**2 + gy**2 + 1e-12) / 8
    g = F.max_pool2d(F.pad(g, (halo,) * 4, mode="replicate"), 2 * halo + 1, stride=1)
    t = ((g - lo) / (hi - lo)).clamp(0, 1)
    return _blur(1 - t * t * (3 - 2 * t), 1.0)


class FlatWeightedCharbonnierLoss(nn.Module):
    def __init__(self, loss_weight: float, flat_gain: float = 3.0, eps: float = 1e-12) -> None:
        super().__init__()
        self.loss_weight = loss_weight
        self.flat_gain = flat_gain
        self.eps = eps

    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        with torch.no_grad():
            w = 1 + self.flat_gain * flat_mask(target[:, :1].float() * 255)
            w = w / w.mean()
        d = torch.sqrt((pred.float() - target.float()) ** 2 + self.eps)
        return (d * w).mean()


def register() -> None:
    """Register `flatweightedcharbonnierloss` in the trainer's loss registry (idempotent)."""
    from traiNNer.utils.registry import LOSS_REGISTRY

    if "flatweightedcharbonnierloss" in LOSS_REGISTRY:
        return
    LOSS_REGISTRY.register(FlatWeightedCharbonnierLoss)
