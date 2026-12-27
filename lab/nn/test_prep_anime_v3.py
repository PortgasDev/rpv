"""CPU unit tests for lab/nn/prep_anime_v3.py."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prep_anime_v3  # noqa: E402
import teacher  # noqa: E402


class PrepAnimeV3Tests(unittest.TestCase):
    def test_held_out_isolation_blocks_all_vote_and_gate_series(self):
        for bad in ("Texhnolyze", "Kino no Tabi", "Geneshaft", "Gilgamesh", ".hack//Sign", "Bokurano", "Kurozuka", "Arslan Senki", "Ashita no Joe", "TO.BE.HERO.X", "GNOSIA"):
            self.assertTrue(prep_anime_v3.is_held_out(bad), bad)
        with self.assertRaises(ValueError):
            prep_anime_v3.assert_split_clean([("Texhnolyze", "/media/x/Texhnolyze.mkv", 1)])
        sources = prep_anime_v3.discover_train_sources()
        prep_anime_v3.assert_split_clean(sources)

    def test_bsd3_teacher_2x_runs_on_cpu_and_preserves_shape(self):
        torch.manual_seed(0)
        tiny = teacher.SRVGG(nf=8, nc=2, up=4).eval()
        rng = np.random.default_rng(3)
        tile = rng.integers(16, 235, (32, 48, 3), dtype=np.uint8)
        out = prep_anime_v3.run_bsd3_teacher_2x(tiny, tile, device="cpu", retarget_k=0.85)
        self.assertEqual(out.dtype, np.uint8)
        self.assertEqual(out.shape, (64, 96, 3))

    def test_manifest_verification_accepts_clean_and_rejects_bad_license(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            man = prep_anime_v3.make_manifest(root, [], [])
            prep_anime_v3.write_manifest(root, man)
            self.assertEqual(prep_anime_v3.verify_manifest(root), 0)
            bad = json.loads((root / "manifest.json").read_text())
            bad["provenance"]["license"] = "CC BY-NC-SA 4.0"
            (root / "manifest.json").write_text(json.dumps(bad))
            self.assertEqual(prep_anime_v3.verify_manifest(root), 1)

    def test_bsd3_teacher_batch_and_ref_hr(self):
        torch.manual_seed(0)
        tiny = teacher.SRVGG(nf=8, nc=2, up=4).eval()
        rng = np.random.default_rng(7)
        t1 = rng.integers(16, 235, (32, 48, 3), dtype=np.uint8)
        t2 = rng.integers(16, 235, (32, 48, 3), dtype=np.uint8)
        hr1 = rng.integers(16, 235, (64, 96, 3), dtype=np.uint8)
        hr2 = rng.integers(16, 235, (64, 96, 3), dtype=np.uint8)
        outs = prep_anime_v3.run_bsd3_teacher_2x_batch(tiny, [t1, t2], device="cpu", retarget_k=0.85, ref_hrs=[hr1, hr2])
        self.assertEqual(len(outs), 2)
        for out in outs:
            self.assertEqual((out.dtype, out.shape), (np.uint8, (64, 96, 3)))
        single = prep_anime_v3.run_bsd3_teacher_2x(tiny, t1, device="cpu", retarget_k=0.85, ref_hr=hr1)
        np.testing.assert_array_equal(single, outs[0])

    def test_stream_info_rounds_to_mod4_for_2x_yuv420p(self):
        from unittest import mock

        payload = json.dumps({
            "streams": [{"width": 1920, "height": 1078, "r_frame_rate": "30/1", "pix_fmt": "yuv420p10le"}],
            "format": {"duration": "600.0"},
        })
        fake_proc = mock.Mock(stdout=payload)
        with mock.patch.object(prep_anime_v3.subprocess, "run", return_value=fake_proc):
            info = prep_anime_v3.stream_info("fake.mkv")
        self.assertEqual(info["width"], 1920)
        self.assertEqual(info["height"], 1076)
        self.assertEqual(info["height"] % 4, 0)
        self.assertEqual((info["height"] // 2) % 2, 0)

    def test_filter_held_out_series_and_real_sd_bsd3_provenance(self):
        raw = {
            "Texhnolyze": ["/a/ep1.mkv"],
            "OkSeries": ["/b/ep1.mkv", "/b/Bokurano_leak.mkv"],
        }
        filtered = prep_anime_v3.filter_held_out_series(raw)
        self.assertEqual(filtered, {"OkSeries": ["/b/ep1.mkv"]})

        import provenance  # noqa: E402
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            man = prep_anime_v3.make_manifest(root, [], [])
            man["real_sd_bsd3"] = {
                "folder": f"train/{prep_anime_v3.REAL_SD_DIRNAME}",
                "tiles": 2,
                "source_classes": {"sd": 1, "720": 1},
                "teacher_sha256": "abc123",
            }
            man_path = prep_anime_v3.write_manifest(root, man)
            self.assertEqual(provenance.audit_manifest(man_path), [])


if __name__ == "__main__":
    unittest.main()
