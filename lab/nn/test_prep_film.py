"""Tests for held-out film isolation in lab/nn/prep_film.py.

    python3 scripts/cpu-proof-guard.py --heavy -- env CUDA_VISIBLE_DEVICES= lab/nn/.venv/bin/python -m unittest lab/nn/test_prep_film.py
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prep_film  # noqa: E402


class HeldOutIsolation(unittest.TestCase):
    def test_held_out_patterns_catch_both_naming_styles(self) -> None:
        samples = (
            "/media/SSD/Filmes/Double Indemnity (1944)/film.mkv",
            "/media/Backup HD/Filmes/Double Indemnity (1944)/Double.Indemnity.1944.mkv",
            "/media/SSD/Filmes/Dragonslayer.1981.1080p.BluRay.mkv",
            "/media/Backup HD/Filmes/Amantes Eternos (2013)/Amantes.Eternos.2013.mkv",
            "/media/SSD/Filmes/Shaun.of.the.Dead.2004.1080p.mkv",
            "/media/SSD/Filmes/shaun of the dead/film.mkv",
        )
        for sample in samples:
            self.assertTrue(prep_film.is_held_out(sample), sample)

    def test_train_split_has_zero_held_out_leaks(self) -> None:
        prep_film.assert_split_clean()
        for label, path, _, _ in prep_film.TRAIN_FILMS:
            self.assertFalse(prep_film.is_held_out(label), label)
            self.assertFalse(prep_film.is_held_out(path), path)
        for label, path, _, _ in prep_film.VAL_FILMS:
            self.assertTrue(prep_film.is_held_out(label) or prep_film.is_held_out(path), label)


if __name__ == "__main__":
    unittest.main()
