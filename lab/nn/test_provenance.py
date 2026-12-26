"""Tests for lab/nn/provenance.py plus CPU export + Rust rpv-nn parity against v2 contract."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
import export  # noqa: E402
import prep_anime_v3  # noqa: E402
import provenance  # noqa: E402
import qat  # noqa: E402

REF_V2 = ROOT / "packaging/models/rpv-restore2x-anime-v2.rpvnn"
RPV_NN_CHECK = ROOT / "target/cpu-proof-builds/185daedf422e94eb/release/rpv-nn-check"


class ProvenanceConfigAudit(unittest.TestCase):
    def test_clean_v3_configs_pass(self):
        for name in ("R2V3p.yml", "R2V3g.yml"):
            errs = provenance.audit_config(HERE / "configs" / name)
            self.assertEqual(errs, [], f"{name}: {errs}")

    def test_legacy_non_foss_configs_fail_closed(self):
        for name in ("R2S.yml", "R2S2p.yml", "R2S2g.yml", "R2K2g.yml"):
            errs = provenance.audit_config(HERE / "configs" / name)
            self.assertTrue(errs, f"expected {name} to be rejected")

    def test_forbidden_pretrain_and_losses_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad_cfg = Path(tmp) / "bad.yml"
            bad_cfg.write_text(
                "name: bad\n"
                "path:\n"
                "  pretrain_network_g: packaging/models/rpv-restore2x-anime-v2.rpvnn\n"
                "network_d:\n"
                "  type: topiq_disc\n"
                "train:\n"
                "  losses:\n"
                "    - type: yccperceptualanimeloss\n"
            )
            errs = provenance.audit_config(bad_cfg)
            self.assertGreaterEqual(len(errs), 3)

    def test_manifest_audit_checks_license_and_held_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            man = Path(tmp) / "manifest.json"
            clean = prep_anime_v3.make_manifest(
                Path(tmp),
                [{"clip_id": "train_0000", "label": "Paprika", "src": "/ok/Paprika.mkv", "tiles": []}],
                [],
            )
            man.write_text(json.dumps(clean))
            self.assertEqual(provenance.audit_manifest(man), [])

            leaked = json.loads(json.dumps(clean))
            leaked["clips"].append(
                {"clip_id": "train_0001", "label": "Texhnolyze", "src": "/bad/Texhnolyze.mkv", "tiles": []}
            )
            man.write_text(json.dumps(leaked))
            self.assertTrue(provenance.audit_manifest(man))


class ExportParityAndSidecar(unittest.TestCase):
    def test_cpu_export_matches_v2_contract_and_rust_parser(self):
        qat.register()
        cfg_path = HERE / "configs/R2V3p.yml"
        cfg = export.load_config(cfg_path)
        torch.manual_seed(0)
        net = export.build_net(cfg).eval()
        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lq_dir = root / "lq2x"
            lq_dir.mkdir(parents=True)
            names = []
            for i in range(4):
                name = f"c_f{i:04d}_0000_0000.png"
                names.append(name)
                Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)).save(lq_dir / name)
            man_path = root / "manifest.json"
            man = prep_anime_v3.make_manifest(
                root,
                [{"clip_id": "train_0000", "label": "Paprika", "src": "/ok/Paprika.mkv", "tiles": names}],
                [],
            )
            man_path.write_text(json.dumps(man))

            data = export.pack_calibrated(
                net,
                cfg,
                device="cpu",
                manifest=man_path,
                dataset=root,
                calib_count=4,
            )
            out_model = root / "rpv-restore2x-anime-v3.rpvnn"
            out_model.write_bytes(data)
            worst, ok = export.prove(net, data, dataset=root)
            self.assertTrue(ok, worst)

            sidecar = root / "rpv-restore2x-anime-v3.provenance.json"
            provenance.write_sidecar(out_model, cfg_path, man_path, sidecar)
            self.assertEqual(provenance.audit_sidecar(sidecar, REF_V2), [])

            # Optional Rust GPU parity check; never touch Vulkan inside cpu-proof-guard.py.
            if os.environ.get("RPV_PROVENANCE_GPU_CHECK") == "1" and RPV_NN_CHECK.is_file():
                in_path = root / "in.f32"
                dump_path = root / "out.f32"
                in_tensor = torch.from_numpy(rng.random((1, 3, 64, 64), dtype=np.float32))
                in_path.write_bytes(in_tensor.numpy().tobytes())
                proc = subprocess.run(
                    [
                        "python3",
                        str(ROOT / "scripts/phase7-offscreen-guard.py"),
                        "--",
                        str(RPV_NN_CHECK),
                        "model",
                        str(out_model),
                        "--size",
                        "64x64",
                        "--input",
                        str(in_path),
                        "--dump",
                        str(dump_path),
                    ],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                out_vals = np.fromfile(dump_path, dtype="<f4")
                self.assertEqual(out_vals.size, 3 * 128 * 128)
                self.assertTrue(np.isfinite(out_vals).all())

    def test_calibration_tiles_falls_back_to_train_clips(self):
        rng = np.random.default_rng(5)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lq_dir = root / "lq1x"
            lq_dir.mkdir(parents=True)
            names = []
            for i in range(4):
                name = f"f_{i:04d}.png"
                names.append(name)
                Image.fromarray(rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)).save(lq_dir / name)
            man_path = root / "manifest.json"
            man_path.write_text(json.dumps({"train_clips": [{"clip": "train_0", "tiles": names}], "val_clips": []}))
            tiles = export.calibration_tiles(1, count=4, manifest=man_path, dataset=root)
            self.assertEqual(len(tiles), 4)
            self.assertEqual(tuple(tiles[0].shape), (3, 32, 32))


if __name__ == "__main__":
    unittest.main()
