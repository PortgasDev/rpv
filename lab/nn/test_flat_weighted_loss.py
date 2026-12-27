"""Tests for versioned flat_weighted_loss.py (CPU, synthetic image).

    CUDA_VISIBLE_DEVICES= lab/nn/.venv/bin/python -m unittest lab/nn/test_flat_weighted_loss.py
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "trainer"))
import flat_weighted_loss as fwl  # noqa: E402
import retarget as rt  # noqa: E402


class FlatWeightedLossTest(unittest.TestCase):
    def test_flat_mask_matches_retarget_flat_weight(self):
        rng = np.random.default_rng(7)
        y = np.full((96, 96), 140.0, np.float32) + rng.normal(0.0, 0.8, (96, 96)).astype(np.float32)
        y[24:72, 46:50] = 24.0   # vertical dark stroke
        y[44:48, 20:76] = 220.0  # horizontal bright edge
        y = np.clip(y, 0.0, 255.0)
        ref = rt.flat_weight(y, rt.RECIPE_PARAMS)
        got = fwl.flat_mask(torch.from_numpy(y)[None, None])[0, 0].numpy()
        inner = (slice(8, -8), slice(8, -8))
        err = np.abs(got - ref)[inner]
        self.assertLess(float(err.mean()), 0.02)
        self.assertLess(float(np.percentile(err, 99)), 0.2)

    def test_zero_flat_gain_reduces_to_plain_charbonnier(self):
        torch.manual_seed(3)
        pred = torch.rand(2, 3, 64, 64)
        target = torch.rand(2, 3, 64, 64)
        plain = torch.sqrt((pred - target) ** 2 + 1e-12).mean()
        loss = fwl.FlatWeightedCharbonnierLoss(1.0, flat_gain=0.0)(pred, target)
        self.assertTrue(torch.allclose(loss, plain))

    def test_register_is_idempotent(self):
        from traiNNer.utils.registry import LOSS_REGISTRY
        fwl.register()
        fwl.register()
        self.assertIn("flatweightedcharbonnierloss", LOSS_REGISTRY)


if __name__ == "__main__":
    unittest.main()
