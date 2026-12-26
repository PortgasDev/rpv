"""Chroma siting of the 2x degradation recipe (CPU only).

    CUDA_VISIBLE_DEVICES= uv run --project lab/nn python -m unittest lab/nn/test_degrade.py
"""
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import degrade  # noqa: E402

W, H = 256, 128
C0 = 64   # first high chroma column of the source


def old_filter(recipe, w, h):
    """The recipe's filter string before the chroma positions were added."""
    return degrade.downscale_filter(recipe, w, h).replace(":" + degrade.CHROMA_POS, "")


def edge_after(vf):
    """Sub-pixel x of a vertical chroma edge (in lq luma pixels) after filter + chroma upsampling."""
    y = np.full((H, W), 128, np.uint8)
    u = np.full((H // 2, W // 2), 60, np.uint8)
    u[:, C0:] = 200
    v = np.full((H // 2, W // 2), 128, np.uint8)
    raw = np.concatenate([y.ravel(), u.ravel(), v.ravel()]).tobytes()
    cmd = [degrade.FFMPEG, "-v", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-i", "-",
           "-vf", vf, "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"]
    out = subprocess.run(cmd, input=raw, capture_output=True, check=True).stdout
    frame = np.frombuffer(out, np.uint8)
    _, lu, _ = degrade.planes(frame, W // 2, H // 2)
    up = degrade.upsample_chroma(lu)[H // 4]
    grad = np.diff(up)   # signed: filter ringing then cancels instead of pulling the centroid
    xs = np.arange(len(grad)) + 0.5
    return float((grad * xs).sum() / grad.sum())


# Source edge sits between chroma samples C0-1 and C0, i.e. at luma x = 2*C0 - 1; an exact reduction by 2 maps
# source x to (x + 0.5) / 2 - 0.5 in lq luma pixels.
EXPECTED = ((2 * C0 - 1) + 0.5) / 2 - 0.5


def recipe(**kw):
    base = {"fake_hd": False, "fake_hd_height": 540, "fake_hd_filter": "bicubic", "down_filter": "bicubic"}
    base.update(kw)
    return base


class ChromaSiting(unittest.TestCase):
    def test_plain_downscale_lands_on_the_exact_reduction(self):
        for f in ("bicubic", "bilinear", "lanczos", "area"):
            vf = degrade.downscale_filter(recipe(down_filter=f), W, H)
            self.assertLess(abs(edge_after(vf) - EXPECTED), 0.05, f)

    def test_fake_hd_path(self):
        vf = degrade.downscale_filter(recipe(fake_hd=True, fake_hd_height=240), W, H)
        self.assertIn(degrade.CHROMA_POS, vf.split(",")[0])
        self.assertLess(abs(edge_after(vf) - EXPECTED), 0.05)

    def test_old_filter_string_fails(self):
        vf = old_filter(recipe(), W, H)
        self.assertGreater(abs(edge_after(vf) - EXPECTED), 0.05)


class Mpeg2Recipe(unittest.TestCase):
    def test_draw_recipe_mpeg2_opt_in(self):
        import random
        rng_default = random.Random(42)
        for _ in range(200):
            r = degrade.draw_recipe(rng_default, "1x")
            self.assertNotEqual(r["codec"], "mpeg2")
            self.assertNotEqual(r["codec2"], "mpeg2")
        rng_mpeg2 = random.Random(42)
        seen_mpeg2 = False
        for _ in range(200):
            r = degrade.draw_recipe(rng_mpeg2, "1x", include_mpeg2=True)
            for idx, codec in enumerate([r["codec"]] + ([r["codec2"]] if r["twice"] else [])):
                if codec == "mpeg2":
                    seen_mpeg2 = True
                    self.assertTrue(4 <= r["crf"][idx] <= 14, r)
        self.assertTrue(seen_mpeg2)

    def test_mpeg2_encode_decode_roundtrip_1x_and_2x_chroma(self):
        y = np.full((H, W), 128, np.uint8)
        u = np.full((H // 2, W // 2), 60, np.uint8)
        u[:, C0:] = 200
        v = np.full((H // 2, W // 2), 128, np.uint8)
        frame = np.concatenate([y.ravel(), u.ravel(), v.ravel()])
        frames = np.stack([frame] * 6)
        r1 = {"codec": "mpeg2", "twice": False, "crf": [6], "codec2": None}
        out1, w1, h1 = degrade.encode_decode(frames, W, H, "24", r1)
        self.assertEqual((out1.shape, w1, h1), (frames.shape, W, H))
        vf = degrade.downscale_filter(recipe(down_filter="bicubic"), W, H)
        r2 = {"codec": "mpeg2", "twice": False, "crf": [6], "codec2": None}
        out2, w2, h2 = degrade.encode_decode(frames, W, H, "24", r2, vf=vf)
        self.assertEqual((len(out2), w2, h2), (len(frames), W // 2, H // 2))
        _, lu, _ = degrade.planes(out2[2], w2, h2)
        up = degrade.upsample_chroma(lu)[H // 4]
        grad = np.diff(up)
        xs = np.arange(len(grad)) + 0.5
        centroid = float((grad * xs).sum() / grad.sum())
        self.assertLess(abs(centroid - EXPECTED), 0.15)


class OnlyMode2x(unittest.TestCase):
    def test_only_2x_writes_only_lq2x_and_matches_lq2x_alias(self):
        import tempfile
        from unittest import mock

        y = np.full((H, W), 128, np.uint8)
        u = np.full((H // 2, W // 2), 96, np.uint8)
        v = np.full((H // 2, W // 2), 144, np.uint8)
        frame = np.concatenate([y.ravel(), u.ravel(), v.ravel()])
        clip = np.stack([frame] * 12)
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            with mock.patch.object(degrade, "read_clip", return_value=clip), \
                 mock.patch.object(degrade, "encode_decode", return_value=(clip[:, : W // 2 * H // 2 * 3 // 2], W // 2, H // 2)), \
                 mock.patch.object(degrade, "check_alignment", return_value=(True, 40.0)):
                r_alias = degrade.process_clip("c", "fake.mkv", 0.0, 12, W, H, "24/1", tmp1, 7, only="2x")
                r_lq2x = degrade.process_clip("c", "fake.mkv", 0.0, 12, W, H, "24/1", tmp2, 7, only="lq2x")
            self.assertIn("2x", r_alias["recipes"])
            self.assertNotIn("1x", r_alias["recipes"])
            self.assertEqual(r_alias["recipes"], r_lq2x["recipes"])
            self.assertFalse((Path(tmp1) / "hr").exists())
            self.assertFalse((Path(tmp1) / "lq1x").exists())


if __name__ == "__main__":
    unittest.main()
