"""Tests for held-out film isolation and resume behavior in lab/nn/prep_film.py.

    python3 scripts/cpu-proof-guard.py --heavy -- env CUDA_VISIBLE_DEVICES= lab/nn/.venv/bin/python -m unittest lab/nn/test_prep_film.py
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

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


class ResumeBehavior(unittest.TestCase):
    def test_build_skips_cached_clip_and_writes_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            train_root = base / "train"
            val_root = base / "val"
            for root, name in ((train_root, "t_0001.png"), (val_root, "v_0001.png")):
                (root / "hr").mkdir(parents=True)
                (root / "lq1x").mkdir(parents=True)
                (root / "hr" / name).write_bytes(b"ok")
                (root / "lq1x" / name).write_bytes(b"ok")
            cached_rec = {"clip": "train_cached_00", "source": "/ok/film.mkv", "tiles": ["t_0001.png"]}
            prep_film._write_json_atomic(base / "records/train_cached_00.json", cached_rec)
            jobs = [
                {
                    "split": "train", "label": "Cached", "kind": "color", "clip_id": "train_cached_00",
                    "src": "/ok/film.mkv", "start": 100.0, "frames": 12, "w": 64, "h": 64,
                    "fps": "24/1", "bit_depth": 8, "out_root": str(train_root), "seed": 1,
                },
                {
                    "split": "val", "label": "New", "kind": "bw", "clip_id": "val_new_00",
                    "src": "/ok/val.mkv", "start": 100.0, "frames": 12, "w": 64, "h": 64,
                    "fps": "24/1", "bit_depth": 8, "out_root": str(val_root), "seed": 2,
                },
            ]
            called = []

            class _FakePool:
                def __init__(self, *_a, **_kw):
                    pass

                def imap_unordered(self, _fn, pending):
                    for j in pending:
                        called.append(j["clip_id"])
                        yield {"clip": j["clip_id"], "source": j["src"], "tiles": ["v_0001.png"]}

                def close(self):
                    pass

                def join(self):
                    pass

                def terminate(self):
                    pass

            class _FakeCtx:
                def Pool(self, *a, **kw):
                    return _FakePool(*a, **kw)

            with mock.patch.object(prep_film.mp, "get_context", return_value=_FakeCtx()):
                rc = prep_film.build(workers=1, out_dir=base, jobs_override=jobs)
            self.assertEqual(rc, 0)
            self.assertEqual(called, ["val_new_00"])
            manifest = json.loads((base / "manifest.json").read_text())
            self.assertEqual(len(manifest["train_clips"]), 1)
            self.assertEqual(len(manifest["val_clips"]), 1)


if __name__ == "__main__":
    unittest.main()
