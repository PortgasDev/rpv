"""Tests for lab/nn/recipe.py and strict YAML validation of all new Batch 5B configs (CPU only).

    python3 scripts/cpu-proof-guard.py --heavy -- env CUDA_VISIBLE_DEVICES= lab/nn/.venv/bin/python -m unittest lab/nn/test_recipe.py
"""
import copy
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
TRAINER = HERE / "trainer"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(TRAINER))

import flat_weighted_loss  # noqa: E402
import qat  # noqa: E402
import recipe  # noqa: E402
import ycc_loss  # noqa: E402
from traiNNer.archs.discriminator_arch import UNetDiscriminatorSN  # noqa: E402
from traiNNer.archs.dunet_arch import DUnet  # noqa: E402
from traiNNer.models import build_model  # noqa: E402
from traiNNer.utils.options import yaml_load  # noqa: E402
from traiNNer.utils.redux_options import DatasetOptions, LogOptions, PathOptions, ReduxOptions, TrainOptions  # noqa: E402
from traiNNer.utils.registry import ARCH_REGISTRY, DATASET_REGISTRY, LOSS_REGISTRY  # noqa: E402

NEW_CONFIGS = ("F1P.yml", "F1G.yml", "R2S2p.yml", "R2S2g.yml", "R2K2p.yml", "R2K2g.yml", "R2V3p.yml", "R2V3g.yml")


def _register_all() -> None:
    qat.register()
    ycc_loss.register()
    flat_weighted_loss.register()
    recipe.register()


class ConfigParsing(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _register_all()

    def test_new_configs_parse_strictly_and_reference_registered_components(self) -> None:
        for name in NEW_CONFIGS:
            path = HERE / "configs" / name
            with self.subTest(config=name):
                opt, _ = yaml_load(str(path))
                self.assertTrue(opt.use_amp)
                self.assertTrue(opt.amp_bf16)
                self.assertTrue(opt.train.grad_clip)
                self.assertEqual(opt.train.grad_clip_max_norm, 2.0)
                self.assertIsNotNone(opt.network_g)
                self.assertIn(opt.network_g["type"], ARCH_REGISTRY)
                if opt.network_d is not None:
                    self.assertIn(opt.network_d["type"], ARCH_REGISTRY)
                self.assertIn(opt.datasets["train"].type, DATASET_REGISTRY)
                for loss_cfg in opt.train.losses or []:
                    self.assertIn(loss_cfg["type"].lower(), LOSS_REGISTRY)
                # Verify every dataroot list matches length and has no obvious typo.
                gt = opt.datasets["train"].dataroot_gt
                lq = opt.datasets["train"].dataroot_lq
                assert isinstance(gt, list) and isinstance(lq, list)
                self.assertEqual(len(gt), len(lq))
                for p in gt:
                    self.assertNotIn("/lq", p)
                for p in lq:
                    self.assertNotIn("/tjsd", p)
                    self.assertNotIn("/hr", p)


class RecipeModules(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _register_all()
        _register_all()  # verify idempotency

    def test_ycc_dunet_matches_dunet_on_rgb(self) -> None:
        torch.manual_seed(0)
        x = torch.rand(2, 3, 32, 32)
        ycc_d = ARCH_REGISTRY.get("ycc_dunet")(num_in_ch=3, num_feat=8).eval()
        plain_d = DUnet(num_in_ch=3, num_feat=8).eval()
        plain_d.load_state_dict(ycc_d.d.state_dict())
        with torch.no_grad():
            out_ycc = ycc_d(x)
            out_rgb = plain_d(ycc_loss.ycc_to_rgb(x))
        self.assertTrue(torch.allclose(out_ycc, out_rgb, atol=1e-6))

    def test_ycc_unet_sn_matches_unet_sn_on_rgb(self) -> None:
        torch.manual_seed(0)
        x = torch.rand(2, 3, 32, 32)
        ycc_d = ARCH_REGISTRY.get("ycc_unet_sn")(num_in_ch=3, num_feat=8).eval()
        plain_d = UNetDiscriminatorSN(num_in_ch=3, num_feat=8).eval()
        plain_d.load_state_dict(ycc_d.d.state_dict())
        with torch.no_grad():
            out_ycc = ycc_d(x)
            out_rgb = plain_d(ycc_loss.ycc_to_rgb(x))
        self.assertTrue(torch.allclose(out_ycc, out_rgb, atol=1e-6))

    def test_bf16_cpu_autocast_recipe_modules(self) -> None:
        torch.manual_seed(3)
        for arch in ("ycc_dunet", "ycc_unet_sn"):
            d = ARCH_REGISTRY.get(arch)(num_in_ch=3, num_feat=8)
            x = torch.rand(2, 3, 32, 32, requires_grad=True)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                out = d(x)
                loss = out.float().mean()
            loss.backward()
            self.assertTrue(torch.isfinite(out).all(), arch)
            self.assertIsNotNone(x.grad)
            self.assertTrue(torch.isfinite(x.grad).all(), arch)

        hf = recipe.YccHighFreqLoss(loss_weight=1.0, flat_gain=1.0)
        temp = recipe.YccTemporalLoss(loss_weight=1.0, flat_gain=1.0)
        pred_t = torch.rand(2, 3, 32, 32, requires_grad=True)
        pred_t1 = torch.rand(2, 3, 32, 32, requires_grad=True)
        gt_t = torch.rand(2, 3, 32, 32)
        gt_t1 = torch.rand(2, 3, 32, 32)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            l_hf = hf(pred_t, gt_t)
            l_temp = temp.forward_pair(pred_t, pred_t1, gt_t, gt_t1)
            total = l_hf + l_temp
        total.backward()
        self.assertTrue(torch.isfinite(l_hf))
        self.assertTrue(torch.isfinite(l_temp))
        self.assertTrue(torch.isfinite(pred_t.grad).all())
        self.assertTrue(torch.isfinite(pred_t1.grad).all())

    def test_ycc_high_freq_loss_is_luma_only_and_penalizes_blurred_grain(self) -> None:
        loss_fn = recipe.YccHighFreqLoss(loss_weight=1.0, flat_gain=1.0)
        torch.manual_seed(1)
        target = torch.full((2, 3, 48, 48), 0.5)
        target[:, 0:1] += 0.04 * torch.randn(2, 1, 48, 48)
        self.assertLess(loss_fn(target, target).item(), 1e-4)

        chroma_shifted = target.clone()
        chroma_shifted[:, 1:] = (chroma_shifted[:, 1:] + 0.3 * torch.randn_like(chroma_shifted[:, 1:])).clamp(0.0, 1.0)
        self.assertTrue(torch.allclose(loss_fn(chroma_shifted, target), loss_fn(target, target), atol=1e-7))

        blurred = target.clone()
        blurred[:, 0:1] = flat_weighted_loss._blur(target[:, 0:1], 1.5)
        self.assertGreater(loss_fn(blurred, target).item(), loss_fn(target, target).item() + 0.01)

    def test_ycc_temporal_loss_penalizes_static_flicker_and_downweights_motion(self) -> None:
        loss_fn = recipe.YccTemporalLoss(loss_weight=1.0, flat_gain=1.0, motion_sigma=0.04)
        gt_t = torch.full((1, 3, 32, 32), 0.5)
        gt_t1_still = gt_t.clone()
        pred_t = gt_t.clone()
        pred_t1_flicker = gt_t.clone()
        pred_t1_flicker[:, 0:1] += 0.1

        matched = loss_fn.forward_pair(gt_t, gt_t1_still, gt_t, gt_t1_still)
        flicker = loss_fn.forward_pair(pred_t, pred_t1_flicker, gt_t, gt_t1_still)
        self.assertLess(matched.item(), 1e-5)
        self.assertAlmostEqual(flicker.item(), 0.1 / 3.0, places=4)

        # Heavy motion on half the frame should receive much smaller weight than the still half.
        gt_t1_mix = gt_t.clone()
        gt_t1_mix[:, 0:1, :, :16] += 0.5
        err = torch.zeros_like(gt_t)
        err[:, 0:1, :, :16] = 0.1
        moving_err = loss_fn.forward_pair(gt_t, gt_t1_mix + err, gt_t, gt_t1_mix)
        err_still = torch.zeros_like(gt_t)
        err_still[:, 0:1, :, 16:] = 0.1
        still_err = loss_fn.forward_pair(gt_t, gt_t1_mix + err_still, gt_t, gt_t1_mix)
        self.assertLess(moving_err.item(), still_err.item())

    def test_rpv_gan_loss_supports_hinge_and_r3gan_with_positive_gp(self) -> None:
        gan_cls = LOSS_REGISTRY.get("ganloss")
        hinge = gan_cls(loss_weight=0.05, gan_type="hinge")
        x = torch.tensor([0.2, -0.5], requires_grad=True)
        self.assertGreater(hinge(x, True, is_disc=True).item(), 0.0)
        self.assertGreater(hinge(x, False, is_disc=True).item(), 0.0)
        self.assertTrue(torch.allclose(hinge(x, True, is_disc=False), -x.mean()))

        r3 = gan_cls(loss_weight=0.05, gan_type="r3gan", r1_weight=0.05, r2_weight=0.05, r_every=16)
        fake = torch.tensor([0.1, 0.3])
        real = torch.tensor([0.4, -0.2])
        self.assertGreater(r3.g_loss_relativistic(fake, real).item(), 0.0)
        self.assertGreater(r3.d_loss_relativistic(real, fake).item(), 0.0)

        inp = torch.randn(2, 3, 8, 8, requires_grad=True)
        pred = (inp * 2.0).sum(dim=(1, 2, 3), keepdim=False)
        gp = r3.zero_centered_gp(pred, inp)
        self.assertGreater(gp.item(), 0.0)
        self.assertTrue(torch.isfinite(gp))

    def test_r3gan_zero_centered_gp_is_spatially_scale_invariant(self) -> None:
        r3 = LOSS_REGISTRY.get("ganloss")(
            loss_weight=0.05, gan_type="r3gan", r1_weight=0.05, r2_weight=0.05, r_every=16
        )
        torch.manual_seed(0)
        inp = torch.randn(2, 3, 16, 16, requires_grad=True)
        pred_scalar = inp.mean(dim=(1, 2, 3))
        pred_col = pred_scalar[:, None]
        pred_map = pred_scalar[:, None, None, None].expand(2, 1, 16, 16)

        gp_scalar = r3.zero_centered_gp(pred_scalar, inp)
        gp_col = r3.zero_centered_gp(pred_col, inp)
        gp_map = r3.zero_centered_gp(pred_map, inp)
        self.assertTrue(torch.allclose(gp_col, gp_scalar, rtol=1e-5, atol=1e-6))
        self.assertTrue(torch.allclose(gp_map, gp_scalar, rtol=1e-5, atol=1e-6))

        torch.manual_seed(0)
        disc = ARCH_REGISTRY.get("ycc_unet_sn")(num_feat=16)
        x = torch.rand(2, 3, 64, 64, requires_grad=True)
        out = disc(x)
        self.assertEqual(tuple(out.shape), (2, 1, 64, 64))
        gp = r3.zero_centered_gp(out, x)
        self.assertTrue(torch.isfinite(gp))
        self.assertGreater(gp.item(), 0.0)
        self.assertLess(gp.item(), 1.0)

    def test_temporal_paired_dataset_pairs_adjacent_frames_and_matches_augmentation(self) -> None:
        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as tmp:
            gt_dir = Path(tmp) / "hr"
            lq_dir = Path(tmp) / "lq"
            gt_dir.mkdir()
            lq_dir.mkdir()
            names = [
                "clip_f0004_0000_0000.png",
                "clip_f0005_0000_0000.png",
                "clip_f0010_0000_0000.png",
            ]
            for idx, name in enumerate(names):
                arr = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
                arr[..., 0] = (idx * 60 + 10) % 255
                Image.fromarray(arr).save(gt_dir / name)
                Image.fromarray(arr).save(lq_dir / name)

            opt = DatasetOptions(
                name="tmp",
                type="temporalpairedimagedataset",
                dataroot_gt=[str(gt_dir)],
                dataroot_lq=[str(lq_dir)],
                gt_size=32,
                lq_size=32,
                scale=1,
                phase="train",
                use_hflip=True,
                use_rot=True,
            )
            ds = DATASET_REGISTRY.get("temporalpairedimagedataset")(opt)
            by_name = {Path(ds.paths[i]["gt_path"]).name: i for i in range(len(ds.paths))}

            paired = ds[by_name["clip_f0004_0000_0000.png"]]
            unpaired = ds[by_name["clip_f0010_0000_0000.png"]]
            self.assertTrue(paired["has_temporal_pair"])
            self.assertFalse(unpaired["has_temporal_pair"])
            # Matching crop and flips keep the constant per-frame offset intact.
            self.assertTrue(torch.allclose(paired["gt_next"][0] - paired["gt"][0], torch.full((32, 32), 60.0 / 255.0), atol=1e-5))
            self.assertTrue(torch.allclose(paired["lq_next"][0] - paired["lq"][0], torch.full((32, 32), 60.0 / 255.0), atol=1e-5))


class SmokeTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _register_all()

    def _make_opt(self, root: Path, name: str, network_d: dict[str, object] | None, losses: list[dict[str, object]]) -> ReduxOptions:
        return ReduxOptions(
            name=name,
            scale=1,
            num_gpu=0,
            is_train=True,
            dist=False,
            use_amp=False,
            amp_bf16=False,
            use_channels_last=False,
            fast_matmul=False,
            use_compile=False,
            root_path=str(root),
            datasets={
                "train": DatasetOptions(
                    name="smoke",
                    type="temporalpairedimagedataset",
                    accum_iter=1,
                )
            },
            network_g={"type": "compact_qat", "num_feat": 8, "num_conv": 2},
            network_d=network_d,
            path=PathOptions(
                experiments_root=str(root),
                models=str(root / "models"),
                resume_models=str(root / "resume"),
                training_states=str(root / "training_states"),
                log=str(root / "log"),
                visualization=str(root / "vis"),
            ),
            train=TrainOptions(
                total_iter=2,
                warmup_iter=-1,
                ema_decay=0.99,
                ema_power=0.75,
                grad_clip=True,
                grad_clip_max_norm=2.0,
                optim_g={"type": "AdamW", "lr": 1e-3, "weight_decay": 0, "betas": [0.9, 0.99]},
                optim_d={"type": "AdamW", "lr": 1e-3, "weight_decay": 0, "betas": [0.9, 0.99]} if network_d else None,
                scheduler={"type": "MultiStepLR", "milestones": [10], "gamma": 0.5},
                losses=losses,
            ),
            logger=LogOptions(print_freq=1, save_checkpoint_freq=10, use_tb_logger=False),
        )

    def _run_two_steps(self, mode: str) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for sub in ("models", "training_states", "log", "vis", "resume"):
                (root / sub).mkdir()
            losses: list[dict[str, object]] = [
                {"type": "flatweightedcharbonnierloss", "loss_weight": 1.0, "flat_gain": 1.0},
                {"type": "ycchighfreqloss", "loss_weight": 0.25, "flat_gain": 1.0},
                {"type": "ycctemporalloss", "loss_weight": 0.25, "flat_gain": 1.0},
            ]
            network_d: dict[str, object] | None = None
            if mode == "hinge":
                network_d = {"type": "ycc_dunet", "num_feat": 8}
                losses.append({"type": "ganloss", "gan_type": "hinge", "loss_weight": 0.05})
            elif mode == "r3gan":
                network_d = {"type": "ycc_unet_sn", "num_feat": 8}
                losses.append({"type": "ganloss", "gan_type": "r3gan", "loss_weight": 0.05, "r1_weight": 0.05, "r2_weight": 0.05, "r_every": 1})

            opt = self._make_opt(root, f"smoke-{mode}", network_d, losses)
            model = build_model(opt)
            self.assertEqual(model.__class__.__name__, "RpvSRModel")
            g_before = [p.detach().clone() for p in model.net_g.parameters()]
            d_before = [p.detach().clone() for p in model.net_d.parameters()] if model.net_d is not None else []

            torch.manual_seed(42)
            for step in (1, 2):
                lq = torch.rand(2, 3, 32, 32)
                gt = (lq + 0.02 * torch.randn_like(lq)).clamp(0.0, 1.0)
                lq_next = (lq + 0.01 * torch.randn_like(lq)).clamp(0.0, 1.0)
                gt_next = (gt + 0.01 * torch.randn_like(gt)).clamp(0.0, 1.0)
                model.feed_data({
                    "lq": lq,
                    "gt": gt,
                    "lq_next": lq_next,
                    "gt_next": gt_next,
                    "has_temporal_pair": torch.tensor([True, False]),
                    "lq_path": ["a", "b"],
                    "gt_path": ["a", "b"],
                })
                model.optimize_parameters(step, 1, True)
                for key, val in model.log_dict.items():
                    v = float(val)
                    self.assertTrue(np.isfinite(v), f"{mode} step {step} {key}={v}")

            self.assertIn("l_g_ycctemporal", model.log_dict)
            g_changed = any(not torch.equal(a, b) for a, b in zip(g_before, model.net_g.parameters()))
            self.assertTrue(g_changed, f"{mode}: generator weights did not update")
            if mode == "r3gan":
                self.assertIn("l_d_r1", model.log_dict)
                self.assertIn("l_d_r2", model.log_dict)
            if model.net_d is not None:
                d_changed = any(not torch.equal(a, b) for a, b in zip(d_before, model.net_d.parameters()))
                self.assertTrue(d_changed, f"{mode}: discriminator weights did not update")

    def test_rpv_sr_model_cpu_smoke_pixel_temporal(self) -> None:
        self._run_two_steps("pixel")

    def test_rpv_sr_model_cpu_smoke_hinge(self) -> None:
        self._run_two_steps("hinge")

    def test_rpv_sr_model_cpu_smoke_r3gan(self) -> None:
        self._run_two_steps("r3gan")

    def test_rpv_sr_model_r3gan_discriminator_does_not_collapse(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for sub in ("models", "training_states", "log", "vis", "resume"):
                (root / sub).mkdir()
            opt = self._make_opt(
                root,
                "smoke-r3gan-no-collapse",
                {"type": "ycc_unet_sn", "num_feat": 16},
                [
                    {"type": "flatweightedcharbonnierloss", "loss_weight": 1.0, "flat_gain": 1.0},
                    {
                        "type": "ganloss",
                        "gan_type": "r3gan",
                        "loss_weight": 0.05,
                        "r1_weight": 0.05,
                        "r2_weight": 0.05,
                        "r_every": 4,
                    },
                ],
            )
            opt.train.total_iter = 24
            opt.train.optim_g["lr"] = 5e-5
            opt.train.optim_d["lr"] = 2e-4
            opt.train.scheduler["milestones"] = [100]

            torch.manual_seed(123)
            model = build_model(opt)
            for step in range(1, 25):
                gt = torch.rand(4, 3, 32, 32)
                lq = torch.nn.functional.interpolate(
                    torch.nn.functional.avg_pool2d(gt, 4, 4),
                    size=(32, 32),
                    mode="bilinear",
                    align_corners=False,
                )
                model.reset_current_log()
                model.feed_data({
                    "lq": lq,
                    "gt": gt,
                    "lq_next": lq,
                    "gt_next": gt,
                    "has_temporal_pair": torch.zeros(4, dtype=torch.bool),
                    "lq_path": ["a"] * 4,
                    "gt_path": ["a"] * 4,
                })
                model.optimize_parameters(step, 1, True)
                step_log = model.get_current_log()
                for key, val in step_log.items():
                    v = float(val)
                    self.assertTrue(np.isfinite(v), f"step {step} {key}={v}")
                self.assertLess(
                    float(step_log["grad_norm_d"]),
                    10.0,
                    f"step {step} grad_norm_d={float(step_log['grad_norm_d'])}",
                )
                if step % 4 == 0:
                    self.assertIn("l_d_r1", step_log)
                    self.assertIn("l_d_r2", step_log)
                    self.assertLess(
                        float(step_log["l_d_r1"]),
                        1.0,
                        f"step {step} l_d_r1={float(step_log['l_d_r1'])}",
                    )
                    self.assertLess(
                        float(step_log["l_d_r2"]),
                        1.0,
                        f"step {step} l_d_r2={float(step_log['l_d_r2'])}",
                    )

            self.assertGreater(
                float(step_log["out_d_real"]),
                float(step_log["out_d_fake"]) + 1e-3,
            )
            self.assertLess(float(step_log["l_d_rel"]), math.log(2.0) - 1e-3)

    def test_r3gan_rejects_dysample_discriminator(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for sub in ("models", "training_states", "log", "vis", "resume"):
                (root / sub).mkdir()
            opt = self._make_opt(
                root,
                "smoke-reject-dysample",
                {"type": "ycc_dunet", "num_feat": 8},
                [
                    {"type": "flatweightedcharbonnierloss", "loss_weight": 1.0, "flat_gain": 1.0},
                    {"type": "ganloss", "gan_type": "r3gan", "loss_weight": 0.05, "r1_weight": 0.05, "r2_weight": 0.05, "r_every": 16},
                ],
            )
            with self.assertRaisesRegex(ValueError, "ycc_unet_sn"):
                build_model(opt)


if __name__ == "__main__":
    unittest.main()
