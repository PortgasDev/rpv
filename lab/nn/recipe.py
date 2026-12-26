"""RPV lab recipe fixes (registered by run_trainer.py before train.py starts).

1. `ycc_dunet`: wraps `DUnet` with `ycc_loss.ycc_to_rgb` so D sees BT.709 RGB instead of raw Y'CbCr.
2. `ycchighfreqloss`: luma-only (channel 0) high-pass + Laplacian + local 8x8 HF RMS energy matching.
3. `ycctemporalloss`: motion-gated consecutive-frame residual consistency loss on coded Y'CbCr.
4. `ganloss` extension: preserves vanilla/lsgan/wgan/wgan_softplus/hinge and adds `r3gan` with R1/R2.
5. `temporalpairedimagedataset`: pairs `*_fXXXX_xxxx_yyyy.png` with `*_f(XXXX+1)_xxxx_yyyy.png`.
6. `RpvSRModel`: patches `traiNNer.models.SRModel` for temporal pairs and R3GAN R1/R2 when enabled.
"""
import random
import re
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, autograd, nn
from torch.nn.utils import clip_grad_norm_
from torchvision.transforms.functional import normalize

import flat_weighted_loss as fwl
import ycc_loss

_FRAME_RE = re.compile(r"^(.+)_f(\d{4})_(\d{4}_\d{4})(\.[^.]+)$")


def _laplacian(y: Tensor) -> Tensor:
    k = torch.tensor(
        [[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]],
        device=y.device,
        dtype=y.dtype,
    ).view(1, 1, 3, 3) / 4.0
    return F.conv2d(F.pad(y, (1, 1, 1, 1), mode="replicate"), k)


class YccHighFreqLoss(nn.Module):
    """High-frequency luma loss that preserves film grain and fine detail without touching Cb/Cr."""

    def __init__(
        self,
        loss_weight: float,
        flat_gain: float = 1.0,
        rms_weight: float = 0.5,
        lap_weight: float = 0.5,
        eps: float = 1e-12,
    ) -> None:
        super().__init__()
        self.loss_weight = loss_weight
        self.flat_gain = flat_gain
        self.rms_weight = rms_weight
        self.lap_weight = lap_weight
        self.eps = eps

    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        py = pred[:, :1].float()
        ty = target[:, :1].float()
        with torch.no_grad():
            w = 1.0 + self.flat_gain * fwl.flat_mask(ty * 255.0)
            w = w / w.mean().clamp_min(self.eps)
            w_rms = F.avg_pool2d(w, kernel_size=8, stride=4) if w.shape[-2] >= 8 and w.shape[-1] >= 8 else None
            if w_rms is not None:
                w_rms = w_rms / w_rms.mean().clamp_min(self.eps)

        hp_p = py - fwl._blur(py, 1.0)
        hp_t = ty - fwl._blur(ty, 1.0)
        l_hp = (torch.sqrt((hp_p - hp_t) ** 2 + self.eps) * w).mean()

        lap_p = _laplacian(py)
        lap_t = _laplacian(ty)
        l_lap = (torch.sqrt((lap_p - lap_t) ** 2 + self.eps) * w).mean()

        if w_rms is not None:
            rms_p = torch.sqrt(F.avg_pool2d(hp_p**2, kernel_size=8, stride=4) + self.eps)
            rms_t = torch.sqrt(F.avg_pool2d(hp_t**2, kernel_size=8, stride=4) + self.eps)
            l_rms = (torch.sqrt((rms_p - rms_t) ** 2 + self.eps) * w_rms).mean()
        else:
            l_rms = py.new_zeros(())

        return l_hp + self.lap_weight * l_lap + self.rms_weight * l_rms


class YccTemporalLoss(nn.Module):
    """Consecutive-frame residual consistency weighted toward still and flat regions."""

    def __init__(
        self,
        loss_weight: float,
        flat_gain: float = 1.0,
        motion_sigma: float = 0.04,
        eps: float = 1e-12,
    ) -> None:
        super().__init__()
        self.loss_weight = loss_weight
        self.flat_gain = flat_gain
        self.motion_sigma = motion_sigma
        self.eps = eps

    def forward_pair(self, pred_t: Tensor, pred_t1: Tensor, gt_t: Tensor, gt_t1: Tensor) -> Tensor:
        pt, pt1 = pred_t.float(), pred_t1.float()
        gt, gt1 = gt_t.float(), gt_t1.float()
        with torch.no_grad():
            motion = torch.abs(gt1[:, :1] - gt[:, :1])
            still = torch.exp(-motion / max(self.motion_sigma, 1e-6))
            w = still * (1.0 + self.flat_gain * fwl.flat_mask(gt[:, :1] * 255.0))
            w = w / w.mean().clamp_min(1e-6)
        diff = (pt1 - pt) - (gt1 - gt)
        return (torch.sqrt(diff**2 + self.eps) * w).mean()

    def forward(self, pred: Tensor, gt: Tensor) -> Tensor:
        # Called directly only when no temporal pair is present in the batch.
        return pred.new_zeros(())


def _parse_frame_key(path: str) -> tuple[str, int, str, str] | None:
    p = Path(path)
    m = _FRAME_RE.match(p.name)
    if not m:
        return None
    return (f"{p.parent}::{m.group(1)}", int(m.group(2)), m.group(3), m.group(4))


def _apply_aug_hwc(img: np.ndarray, hflip: bool, vflip: bool, rot90: bool) -> np.ndarray:
    if hflip:
        img = img[:, ::-1, :]
    if vflip:
        img = img[::-1, :, :]
    if rot90:
        img = img.transpose(1, 0, 2)
    return np.ascontiguousarray(img)


def register() -> None:
    """Register RPV recipe extensions into traiNNer registries (idempotent)."""
    from traiNNer.archs.discriminator_arch import UNetDiscriminatorSN
    from traiNNer.archs.dunet_arch import DUnet
    from traiNNer.data.paired_image_dataset import PairedImageDataset
    from traiNNer.losses.gan_loss import GANLoss
    import traiNNer.models as trainer_models
    from traiNNer.models.sr_model import SRModel
    from traiNNer.utils import get_root_logger, img2tensor
    from traiNNer.utils.img_util import img2rgb, vipsimfrompath
    from traiNNer.utils.registry import ARCH_REGISTRY, DATASET_REGISTRY, LOSS_REGISTRY

    if "ycc_dunet" not in ARCH_REGISTRY:

        @ARCH_REGISTRY.register()
        class YccDUnet(nn.Module):
            """DUnet discriminator taking coded Y'CbCr input converted to BT.709 RGB."""

            def __init__(self, num_in_ch: int = 3, num_feat: int = 32) -> None:
                super().__init__()
                self.d = DUnet(num_in_ch=num_in_ch, num_feat=num_feat)

            def forward(self, x: Tensor) -> Tensor:
                return self.d(ycc_loss.ycc_to_rgb(x))

        # Registry registers under class name lowercase ("yccdunet"); expose config alias "ycc_dunet".
        ARCH_REGISTRY._obj_map["ycc_dunet"] = YccDUnet

    if "ycc_unet_sn" not in ARCH_REGISTRY:

        @ARCH_REGISTRY.register()
        class YccUNetSN(nn.Module):
            """UNetDiscriminatorSN taking coded Y'CbCr input converted to BT.709 RGB (supports double backward)."""

            def __init__(
                self,
                num_in_ch: int = 3,
                num_feat: int = 32,
                skip_connection: bool = True,
            ) -> None:
                super().__init__()
                self.d = UNetDiscriminatorSN(
                    num_in_ch=num_in_ch,
                    num_feat=num_feat,
                    skip_connection=skip_connection,
                )

            def forward(self, x: Tensor) -> Tensor:
                return self.d(ycc_loss.ycc_to_rgb(x))

        ARCH_REGISTRY._obj_map["ycc_unet_sn"] = YccUNetSN

    if "ycchighfreqloss" not in LOSS_REGISTRY:
        LOSS_REGISTRY.register(YccHighFreqLoss)

    if "ycctemporalloss" not in LOSS_REGISTRY:
        LOSS_REGISTRY.register(YccTemporalLoss)

    if not getattr(LOSS_REGISTRY._obj_map.get("ganloss"), "_rpv_r3gan", False):

        class RpvGANLoss(GANLoss):
            _rpv_r3gan = True

            def __init__(
                self,
                loss_weight: float,
                gan_type: str = "vanilla",
                real_label_val: float = 1.0,
                fake_label_val: float = 0.0,
                r1_weight: float = 0.05,
                r2_weight: float = 0.05,
                r_every: int = 16,
            ) -> None:
                self.r1_weight = float(r1_weight)
                self.r2_weight = float(r2_weight)
                self.r_every = max(int(r_every), 1)
                if gan_type == "r3gan":
                    nn.Module.__init__(self)
                    self.gan_type = "r3gan"
                    self.loss_weight = loss_weight
                    self.real_label_val = real_label_val
                    self.fake_label_val = fake_label_val
                    self.loss = None
                else:
                    super().__init__(loss_weight, gan_type, real_label_val, fake_label_val)

            def g_loss_relativistic(self, fake_pred: Tensor, real_pred: Tensor) -> Tensor:
                return F.softplus(-(fake_pred.float() - real_pred.float())).mean()

            def d_loss_relativistic(self, real_pred: Tensor, fake_pred: Tensor) -> Tensor:
                return F.softplus(-(real_pred.float() - fake_pred.float())).mean()

            def zero_centered_gp(self, pred: Tensor, inp: Tensor) -> Tensor:
                grad = autograd.grad(
                    outputs=pred.float().sum(),
                    inputs=inp,
                    create_graph=True,
                )[0]
                return grad.float().pow(2).flatten(1).sum(1).mean()

        LOSS_REGISTRY._obj_map["ganloss"] = RpvGANLoss

    if "temporalpairedimagedataset" not in DATASET_REGISTRY:

        @DATASET_REGISTRY.register()
        class TemporalPairedImageDataset(PairedImageDataset):
            """Paired image dataset that yields aligned consecutive frame pairs when available."""

            def __init__(self, opt: Any) -> None:
                super().__init__(opt)
                self._next_map: dict[int, int] = {}
                by_key: dict[tuple[str, int, str, str], int] = {}
                for idx, entry in enumerate(self.paths):
                    key = _parse_frame_key(entry["gt_path"])
                    if key is not None:
                        by_key[key] = idx
                for idx, entry in enumerate(self.paths):
                    key = _parse_frame_key(entry["gt_path"])
                    if key is not None:
                        nxt = by_key.get((key[0], key[1] + 1, key[2], key[3]))
                        if nxt is not None:
                            self._next_map[idx] = nxt

            def _load_rgb(self, path: str) -> np.ndarray:
                return img2rgb(vipsimfrompath(path).numpy())

            def __getitem__(self, index: int) -> dict[str, Any]:
                scale = self.opt.scale
                assert scale is not None
                gt_path = self.paths[index]["gt_path"]
                lq_path = self.paths[index]["lq_path"]
                nxt_idx = self._next_map.get(index)
                has_pair = nxt_idx is not None

                img_gt = self._load_rgb(gt_path)
                img_lq = self._load_rgb(lq_path)
                if has_pair:
                    assert nxt_idx is not None
                    img_gt_next = self._load_rgb(self.paths[nxt_idx]["gt_path"])
                    img_lq_next = self._load_rgb(self.paths[nxt_idx]["lq_path"])
                    if img_gt_next.shape != img_gt.shape or img_lq_next.shape != img_lq.shape:
                        has_pair = False
                        img_gt_next, img_lq_next = img_gt, img_lq
                else:
                    img_gt_next, img_lq_next = img_gt, img_lq

                if self.opt.phase == "train":
                    assert self.opt.gt_size is not None
                    lq_patch = self.opt.gt_size // scale
                    h_lq, w_lq = img_lq.shape[:2]
                    if h_lq < lq_patch or w_lq < lq_patch:
                        raise ValueError(
                            f"LQ ({h_lq}, {w_lq}) smaller than lq_patch {lq_patch}: {lq_path}"
                        )
                    top = random.randint(0, h_lq - lq_patch)
                    left = random.randint(0, w_lq - lq_patch)
                    gt_top, gt_left = top * scale, left * scale
                    gt_patch = lq_patch * scale
                    hflip = bool(self.opt.use_hflip) and random.random() < 0.5
                    vflip = bool(self.opt.use_rot) and random.random() < 0.5
                    rot90 = bool(self.opt.use_rot) and random.random() < 0.5

                    def crop_aug(arr: np.ndarray, t: int, l: int, s: int) -> np.ndarray:
                        return _apply_aug_hwc(arr[t : t + s, l : l + s, :], hflip, vflip, rot90)

                    img_lq = crop_aug(img_lq, top, left, lq_patch)
                    img_gt = crop_aug(img_gt, gt_top, gt_left, gt_patch)
                    img_lq_next = crop_aug(img_lq_next, top, left, lq_patch)
                    img_gt_next = crop_aug(img_gt_next, gt_top, gt_left, gt_patch)
                else:
                    h_lq, w_lq = img_lq.shape[:2]
                    img_gt = img_gt[: h_lq * scale, : w_lq * scale, :]
                    img_gt_next = img_gt_next[: h_lq * scale, : w_lq * scale, :]

                lq_t = img2tensor(img_lq, float32=True, from_bgr=False)
                gt_t = img2tensor(img_gt, float32=True, from_bgr=False)
                lq_next_t = img2tensor(img_lq_next, float32=True, from_bgr=False)
                gt_next_t = img2tensor(img_gt_next, float32=True, from_bgr=False)
                if self.mean is not None and self.std is not None:
                    for t in (lq_t, gt_t, lq_next_t, gt_next_t):
                        normalize(t, self.mean, self.std, inplace=True)

                return {
                    "lq": lq_t,
                    "gt": gt_t,
                    "lq_next": lq_next_t,
                    "gt_next": gt_next_t,
                    "has_temporal_pair": has_pair,
                    "lq_path": lq_path,
                    "gt_path": gt_path,
                }

    if not getattr(trainer_models.SRModel, "_rpv_recipe_model", False):

        class RpvSRModel(SRModel):
            _rpv_recipe_model = True

            def __init__(self, opt: Any) -> None:
                self.lq_next: Tensor | None = None
                self.gt_next: Tensor | None = None
                self.has_temporal_pair: Tensor | None = None
                super().__init__(opt)
                cri_gan = self.losses.get("l_g_gan")
                if (
                    self.net_d is not None
                    and cri_gan is not None
                    and getattr(cri_gan, "gan_type", None) == "r3gan"
                    and (cri_gan.r1_weight > 0.0 or cri_gan.r2_weight > 0.0)
                    and any(type(m).__name__ == "DySample" for m in self.net_d.modules())
                ):
                    raise ValueError(
                        "r3gan with R1/R2 gradient penalties requires double backward, which "
                        "DySample (grid_sample) does not support; use network_d.type: ycc_unet_sn "
                        "instead of ycc_dunet."
                    )
                cri_gan = self.losses.get("l_g_gan")
                if (
                    self.net_d is not None
                    and cri_gan is not None
                    and getattr(cri_gan, "gan_type", None) == "r3gan"
                    and (cri_gan.r1_weight > 0.0 or cri_gan.r2_weight > 0.0)
                    and any(type(m).__name__ == "DySample" for m in self.net_d.modules())
                ):
                    raise ValueError(
                        "r3gan with R1/R2 gradient penalties requires double backward, which "
                        "DySample (grid_sample) does not support; use network_d.type: ycc_unet_sn "
                        "instead of ycc_dunet."
                    )

            def feed_data(self, data: Any) -> None:
                super().feed_data(data)
                if "lq_next" in data and "gt_next" in data:
                    self.lq_next = data["lq_next"].to(
                        self.device, memory_format=self.memory_format, non_blocking=True
                    )
                    self.gt_next = data["gt_next"].to(
                        self.device, memory_format=self.memory_format, non_blocking=True
                    )
                    flag = data.get("has_temporal_pair")
                    if isinstance(flag, Tensor):
                        self.has_temporal_pair = flag.to(self.device, dtype=torch.bool)
                    elif flag is None:
                        self.has_temporal_pair = torch.ones(
                            self.lq.shape[0], device=self.device, dtype=torch.bool
                        )
                    else:
                        self.has_temporal_pair = torch.tensor(
                            [bool(v) for v in flag], device=self.device, dtype=torch.bool
                        )
                else:
                    self.lq_next = None
                    self.gt_next = None
                    self.has_temporal_pair = None

            def optimize_parameters(
                self, current_iter: int, current_accum_iter: int, apply_gradient: bool
            ) -> None:
                cri_gan = self.losses.get("l_g_gan")
                use_r3gan = cri_gan is not None and getattr(cri_gan, "gan_type", None) == "r3gan"
                use_temp = "l_g_ycctemporal" in self.losses
                if not use_r3gan and not use_temp:
                    super().optimize_parameters(current_iter, current_accum_iter, apply_gradient)
                    return

                assert self.lq is not None and self.gt is not None
                assert self.scaler_g is not None and self.scaler_d is not None
                if self.net_d is not None:
                    for p in self.net_d.parameters():
                        p.requires_grad = False

                n_samples = self.gt.shape[0]
                self.loss_samples += n_samples
                loss_dict: dict[str, Tensor | float] = OrderedDict()

                with torch.autocast(
                    device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
                ):
                    if self.optimizer_g is not None:
                        self.output = self.net_g(self.lq)
                        l_g_total = torch.tensor(0.0, device=self.output.device)
                        for label, loss in self.losses.items():
                            if label == "l_g_gan":
                                assert self.net_d is not None
                                fake_g_pred = self.net_d(self.output)
                                if use_r3gan:
                                    with torch.no_grad():
                                        real_g_pred = self.net_d(
                                            self._real_hr if self._real_hr is not None else self.gt
                                        )
                                    l_g_loss = loss.g_loss_relativistic(fake_g_pred, real_g_pred)
                                else:
                                    l_g_loss = loss(fake_g_pred, True, is_disc=False)
                            elif label == "l_g_ycctemporal":
                                if (
                                    self.lq_next is not None
                                    and self.gt_next is not None
                                    and self.has_temporal_pair is not None
                                    and bool(self.has_temporal_pair.any())
                                ):
                                    m = self.has_temporal_pair
                                    output_next = self.net_g(self.lq_next[m])
                                    l_g_loss = loss.forward_pair(
                                        self.output[m], output_next, self.gt[m], self.gt_next[m]
                                    )
                                else:
                                    l_g_loss = self.output.new_zeros(())
                            elif label == "l_g_ldl":
                                assert self.net_g_ema is not None
                                with torch.inference_mode():
                                    output_ema = self.net_g_ema(self.lq)
                                l_g_loss = loss(self.output, output_ema, self.gt)
                            else:
                                l_g_loss = loss(self.output, self.gt)

                            weighted = l_g_loss * abs(loss.loss_weight)
                            l_g_total = l_g_total + weighted / self.accum_iters
                            loss_dict[label] = weighted

                        if not l_g_total.isfinite():
                            self.nan_count += 1
                            if self.nan_count > 10:
                                raise RuntimeError("Training failed: NaN/Inf found in loss.")
                            get_root_logger().warning(
                                "NaN/Inf in loss (count: %d), skipping update", self.nan_count
                            )
                            return
                        self.nan_count = 0
                        loss_dict["l_g_total"] = l_g_total

                        self.scaler_g.scale(l_g_total).backward()
                        if apply_gradient:
                            self.scaler_g.unscale_(self.optimizer_g)
                            grads_g = [
                                torch.linalg.vector_norm(p.grad, 2)
                                for p in self.net_g.parameters()
                                if p.grad is not None
                            ]
                            if grads_g:
                                loss_dict["grad_norm_g"] = torch.linalg.vector_norm(
                                    torch.stack(grads_g)
                                ).detach()
                            if self.grad_clip:
                                clip_grad_norm_(self.net_g.parameters(), self.grad_clip_max_norm)
                            scale_before = self.scaler_g.get_scale()
                            self.scaler_g.step(self.optimizer_g)
                            self.scaler_g.update()
                            scale_after = self.scaler_g.get_scale()
                            loss_dict["scale_g"] = scale_after
                            self.optimizers_skipped[0] = scale_after < scale_before
                            self.optimizer_g.zero_grad()
                    else:
                        with torch.inference_mode():
                            self.output = self.net_g(self.lq)

                if self.net_d is not None and cri_gan is not None and self.optimizer_d is not None:
                    for p in self.net_d.parameters():
                        p.requires_grad = True
                    real_img = self._real_hr if self._real_hr is not None else self.gt
                    fake_img = self.output.detach()

                    with torch.autocast(
                        device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
                    ):
                        real_d_pred = self.net_d(real_img)
                        fake_d_pred = self.net_d(fake_img)
                        if use_r3gan:
                            l_d = cri_gan.d_loss_relativistic(real_d_pred, fake_d_pred)
                            loss_dict["l_d_rel"] = l_d
                        else:
                            l_d_real = cri_gan(real_d_pred, True, is_disc=True)
                            l_d_fake = cri_gan(fake_d_pred, False, is_disc=True)
                            l_d = l_d_real + l_d_fake
                            loss_dict["l_d_real"] = l_d_real
                            loss_dict["l_d_fake"] = l_d_fake
                        loss_dict["out_d_real"] = torch.mean(real_d_pred.detach())
                        loss_dict["out_d_fake"] = torch.mean(fake_d_pred.detach())

                    self.scaler_d.scale(l_d / self.accum_iters).backward()

                    if use_r3gan and apply_gradient and current_iter % cri_gan.r_every == 0:
                        # Run R1 and R2 backward separately in float32 outside autocast so
                        # legacy spectral_norm in-place updates cannot invalidate the graph.
                        if cri_gan.r1_weight > 0.0:
                            r_in = real_img.detach().float().requires_grad_(True)
                            r_out = self.net_d(r_in)
                            r1 = cri_gan.zero_centered_gp(r_out, r_in)
                            loss_dict["l_d_r1"] = r1.detach()
                            self.scaler_d.scale(
                                0.5 * cri_gan.r1_weight * cri_gan.r_every * r1
                            ).backward()
                        if cri_gan.r2_weight > 0.0:
                            f_in = fake_img.detach().float().requires_grad_(True)
                            f_out = self.net_d(f_in)
                            r2 = cri_gan.zero_centered_gp(f_out, f_in)
                            loss_dict["l_d_r2"] = r2.detach()
                            self.scaler_d.scale(
                                0.5 * cri_gan.r2_weight * cri_gan.r_every * r2
                            ).backward()

                    if apply_gradient:
                        self.scaler_d.unscale_(self.optimizer_d)
                        grads_d = [
                            torch.linalg.vector_norm(p.grad, 2)
                            for p in self.net_d.parameters()
                            if p.grad is not None
                        ]
                        if grads_d:
                            loss_dict["grad_norm_d"] = torch.linalg.vector_norm(
                                torch.stack(grads_d)
                            ).detach()
                        if self.grad_clip:
                            clip_grad_norm_(self.net_d.parameters(), self.grad_clip_max_norm)
                        scale_before = self.scaler_d.get_scale()
                        self.scaler_d.step(self.optimizer_d)
                        self.scaler_d.update()
                        scale_after = self.scaler_d.get_scale()
                        loss_dict["scale_d"] = scale_after
                        self.optimizers_skipped[-1] = scale_after < scale_before
                        self.optimizer_d.zero_grad()

                for key, value in loss_dict.items():
                    val = (
                        value
                        if isinstance(value, float)
                        else value.to(dtype=torch.float32).detach()
                    )
                    self.log_dict[key] = self.log_dict.get(key, 0) + val * n_samples
                self.log_dict = self.reduce_loss_dict(self.log_dict)
                if self.net_g_ema is not None and apply_gradient:
                    if not (self.use_amp and self.optimizers_skipped[0]):
                        self.net_g_ema.update()

        trainer_models.SRModel = RpvSRModel
