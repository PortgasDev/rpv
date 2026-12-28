"""CPU unit tests for the 2-gate blind vote harness (lab/nn/vote_film.py)."""
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vote_film  # noqa: E402


class VoteFilmTests(unittest.TestCase):
    def test_builds_blind_14_row_html_without_leaks_or_side_borders(self):
        rng = np.random.default_rng(19)
        scenes = []
        for i in range(6):
            src = rng.integers(0, 255, (1440, 2560, 3), dtype=np.uint8)
            cand = np.clip(src.astype(np.int16) + (i - 2), 0, 255).astype(np.uint8)
            label = "1080p · comprimido" if i < 4 else "1080p · grão leve"
            scenes.append({"id": f"film_{i + 1:02d}", "res_class": label, "source": src, "film_v1": cand})
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            info1 = vote_film.build_vote_pack_from_frames(scenes, Path(tmp1), seed=2026)
            info2 = vote_film.build_vote_pack_from_frames(scenes, Path(tmp2), seed=2026)
            self.assertEqual(info1["rows"], 14)   # 6 crops + 6 full + 2 swapped repeats
            self.assertEqual(info1["repeats"], 2)

            html_text = (Path(tmp1) / "index.html").read_text()
            low = html_text.lower()
            for forbidden in ("film_v1", "film-v1", "restore1x", "rpvnn", "border-left", "border-right", "key.json"):
                self.assertNotIn(forbidden, low)

            # Interactive in-Visor voting + fullscreen comparator contract.
            self.assertIn("<meta name='viewport'", html_text)
            for token in (
                "data-vote='A'",
                "data-vote='igual'",
                "data-vote='B'",
                "data-submit",
                "data-copy-fallback",
                "data-open-fs",
                "data-lightbox",
                "ostler.responder",
                "ostler.estado",
                "ostler-resposta",
                "requestFullscreen",
                "voto-filme-1x",
            ):
                self.assertIn(token, html_text)
            self.assertLess(
                html_text.index("class='vote-bar-actions'"),
                html_text.index("data-status"),
            )
            self.assertLess(
                html_text.index("data-status"),
                html_text.index("data-submit"),
            )
            for match in re.finditer(r"<script[^>]*>(.*?)</script>", html_text, re.DOTALL | re.IGNORECASE):
                self.assertNotIn("images/", match.group(1))
            for img_path in (Path(tmp1) / "images").glob("*.png"):
                self.assertIn(f"src='images/{img_path.name}'", html_text)

            key1 = json.loads((Path(tmp1) / "key.json").read_text())
            key2 = json.loads((Path(tmp2) / "key.json").read_text())
            self.assertEqual(key1, key2)
            self.assertEqual(key1["schema"], "rpv-blind-vote-film1x/v1")

            first_g1 = next(r for r in key1["rows"].values() if r["gate"] == "line_detail_3x")
            self.assertIn(first_g1["A"], ("film_v1", "source"))
            g2_orig = {r["scene_id"]: r for r in key1["rows"].values() if r["gate"] == "whole_picture_1440p" and not r["repeat"]}
            g2_reps = [r for r in key1["rows"].values() if r["repeat"]]
            self.assertEqual(len(g2_reps), 2)
            for rep in g2_reps:
                self.assertNotEqual(rep["A"], g2_orig[rep["scene_id"]]["A"])

            sample_crop = next((Path(tmp1) / "images").glob("*_c*_3x.png"))
            with Image.open(sample_crop) as img:
                self.assertEqual(img.size, (vote_film.CROP_SIZE * 3, vote_film.CROP_SIZE * 3))
            sample_full = next((Path(tmp1) / "images").glob("*_f*_1440p.png"))
            with Image.open(sample_full) as img:
                self.assertEqual(img.size, (2560, 1440))


if __name__ == "__main__":
    unittest.main()
