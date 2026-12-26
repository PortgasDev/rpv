"""CPU unit tests for the 2-gate blind vote harness (lab/nn/vote_v3.py)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vote_v3  # noqa: E402


class VoteV3Tests(unittest.TestCase):
    def test_builds_blind_two_gate_html_without_leaking_labels(self):
        rng = np.random.default_rng(11)
        f480_v2 = rng.integers(0, 255, (1440, 2560, 3), dtype=np.uint8)
        f480_v3 = np.clip(f480_v2.astype(np.int16) + 5, 0, 255).astype(np.uint8)
        f720_v2 = rng.integers(0, 255, (1440, 2560, 3), dtype=np.uint8)
        f720_v3 = np.clip(f720_v2.astype(np.int16) - 5, 0, 255).astype(np.uint8)
        scenes = [
            {"id": "sc1", "res_class": "480p", "v2": f480_v2, "v3": f480_v3},
            {"id": "sc2", "res_class": "720p", "v2": f720_v2, "v3": f720_v3},
        ]
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            info1 = vote_v3.build_vote_pack_from_frames(scenes, Path(tmp1), seed=2026)
            info2 = vote_v3.build_vote_pack_from_frames(scenes, Path(tmp2), seed=2026)
            self.assertEqual(info1["rows"], 6)   # 2 crops + 2 full + 2 swapped repeats
            self.assertEqual(info1["repeats"], 2)

            html_text = (Path(tmp1) / "index.html").read_text()
            self.assertNotIn("anime-v2", html_text.lower())
            self.assertNotIn("anime-v3", html_text.lower())
            self.assertNotIn("border-left", html_text.lower())
            self.assertNotIn("border-right", html_text.lower())
            self.assertNotIn("key.json", html_text.replace("o gabarito", ""))

            key1 = json.loads((Path(tmp1) / "key.json").read_text())
            key2 = json.loads((Path(tmp2) / "key.json").read_text())
            self.assertEqual(key1, key2)

            # Verify 3x crop dimensions and full-frame 1440p dimensions.
            with Image.open(Path(tmp1) / "images/sc1_c2_3x.png") as crop_img:
                self.assertEqual(crop_img.size, (vote_v3.CROP_SIZE * 3, vote_v3.CROP_SIZE * 3))
            with Image.open(Path(tmp1) / "images/sc2_f3_1440p.png") as full_img:
                self.assertEqual(full_img.size, (2560, 1440))

            # Repeat rows must flip A/B relative to the original Gate 2 row.
            g2_orig = {r["scene_id"]: r for r in key1["rows"].values() if r["gate"] == "whole_picture_1440p" and not r["repeat"]}
            g2_reps = [r for r in key1["rows"].values() if r["repeat"]]
            self.assertEqual(len(g2_reps), 2)
            for rep in g2_reps:
                self.assertNotEqual(rep["A"], g2_orig[rep["scene_id"]]["A"])


if __name__ == "__main__":
    unittest.main()
