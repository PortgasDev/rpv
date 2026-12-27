"""Fail-closed FOSS provenance auditor for rpv-restore2x-anime-v3.

    provenance.py --config lab/nn/configs/R2V3p.yml [--manifest M] [--model M.rpvnn] [--reference V2.rpvnn]

Rejects AnimeJaNai (CC BY-NC-SA 4.0), unlicensed danbooru-pretrained weights, IQA-PyTorch,
SRFormer, or any ancestor derived from R2J/R2S/R2K/R1J/v2. Also validates exact drop-in
structural parity against packaging/models/rpv-restore2x-anime-v2.rpvnn.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
import gates  # noqa: E402
import prep_anime_v3  # noqa: E402
import rpvnn  # noqa: E402

DEFAULT_REFERENCE = ROOT / "packaging/models/rpv-restore2x-anime-v2.rpvnn"
EXPECTED_OPS = 59
EXPECTED_TENSORS = 39
EXPECTED_PARAMS = 78681
EXPECTED_INT8_KEYS = 9

FORBIDDEN_TOKENS = (
    "janai",
    "tjsd",
    "tj-",
    "t1b",
    "real-sd/",
    "yardstick",
    "cc by-nc",
    "by-nc-sa",
    "perceptualanimeloss",
    "yccperceptualanimeloss",
    "topiq",
    "clip_model",
    "srformer",
    "danbooru",
)

FORBIDDEN_PRETRAIN_TOKENS = (
    "rpv-r2j",
    "rpv-r2s",
    "rpv-r2k",
    "rpv-r1j",
    "r2j",
    "r2s",
    "r2k",
    "r1j",
    "anime-v2",
    "restore2x-anime-v2",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _flatten_strings(obj, prefix="") -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            out.extend(_flatten_strings(v, key))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            out.extend(_flatten_strings(item, f"{prefix}[{idx}]"))
    elif isinstance(obj, str):
        out.append((prefix, obj))
    return out


def audit_config(config_path: Path | str) -> list[str]:
    """Return list of provenance violations for a training YAML config (empty = clean)."""
    path = Path(config_path)
    raw_text = path.read_text()
    data = yaml.safe_load(raw_text)
    errors: list[str] = []

    for key, val in _flatten_strings(data):
        low = val.lower()
        for tok in FORBIDDEN_TOKENS:
            if tok in low:
                errors.append(f"{path.name}: forbidden token '{tok}' in {key}='{val}'")
        if "pretrain_network_g" in key.lower():
            for tok in FORBIDDEN_PRETRAIN_TOKENS:
                if tok in low:
                    errors.append(f"{path.name}: forbidden ancestor '{tok}' in {key}='{val}'")

    # Explicitly reject disallowed loss/arch names even if case differs.
    losses = ((data.get("train") or {}).get("losses")) or []
    for idx, loss in enumerate(losses):
        ltype = str((loss or {}).get("type", "")).lower()
        if any(tok in ltype for tok in ("perceptualanimeloss", "topiq", "clip")):
            errors.append(f"{path.name}: disallowed loss train.losses[{idx}].type='{ltype}'")

    net_d = (data.get("network_d") or {}).get("type", "")
    if isinstance(net_d, str) and any(tok in net_d.lower() for tok in ("topiq", "clip", "srformer")):
        errors.append(f"{path.name}: disallowed discriminator network_d.type='{net_d}'")

    return errors


def audit_manifest(manifest_path: Path | str) -> list[str]:
    """Return list of provenance violations for a dataset manifest JSON (empty = clean)."""
    path = Path(manifest_path)
    data = json.loads(path.read_text())
    errors: list[str] = []

    prov = data.get("provenance")
    if not isinstance(prov, dict):
        return [f"{path.name}: missing provenance object"]

    lic = str(prov.get("license", ""))
    if "bsd-3" not in lic.lower() and "mit" not in lic.lower():
        errors.append(f"{path.name}: non-permissive provenance.license='{lic}'")

    # Inspect non-denylist fields so `forbidden_teachers` itself does not trigger false positives.
    scrubbed = dict(data)
    prov_scrubbed = {k: v for k, v in prov.items() if k != "forbidden_teachers"}
    scrubbed["provenance"] = prov_scrubbed
    for key, val in _flatten_strings(scrubbed):
        low = val.lower()
        for tok in FORBIDDEN_TOKENS:
            if tok in low:
                errors.append(f"{path.name}: forbidden token '{tok}' in {key}='{val}'")

    for idx, clip in enumerate(data.get("clips") or []):
        src = str(clip.get("src", ""))
        label = str(clip.get("label", ""))
        if prep_anime_v3.is_held_out(src) or prep_anime_v3.is_held_out(label):
            errors.append(f"{path.name}: held-out leak in clips[{idx}] ({label}: {src})")

    return errors


def audit_model_contract(
    candidate_rpvnn: Path | str,
    reference_rpvnn: Path | str = DEFAULT_REFERENCE,
    expected_manifest_sha: str | None = None,
) -> list[str]:
    """Verify exact drop-in structural parity against reference v2 .rpvnn."""
    cand_path = Path(candidate_rpvnn)
    ref_path = Path(reference_rpvnn)
    cand = rpvnn.read(cand_path)
    ref = rpvnn.read(ref_path)
    errors: list[str] = []

    if cand.header.get("scale") != 2:
        errors.append(f"scale mismatch: expected 2, got {cand.header.get('scale')}")
    if cand.header.get("domain") != "ycbcr444-coded":
        errors.append(f"domain mismatch: expected ycbcr444-coded, got {cand.header.get('domain')}")
    if len(cand.header.get("ops", [])) != EXPECTED_OPS:
        errors.append(f"ops count mismatch: expected {EXPECTED_OPS}, got {len(cand.header.get('ops', []))}")
    if len(cand.tensors) != EXPECTED_TENSORS:
        errors.append(f"tensor count mismatch: expected {EXPECTED_TENSORS}, got {len(cand.tensors)}")

    cand_struct = gates.structure(cand)
    ref_struct = gates.structure(ref)
    if cand_struct["parameters"] != EXPECTED_PARAMS or cand_struct["parameters"] != ref_struct["parameters"]:
        errors.append(
            f"parameter count mismatch: cand={cand_struct['parameters']} ref={ref_struct['parameters']}"
        )
    if cand_struct["ops"] != ref_struct["ops"] or cand_struct["shapes"] != ref_struct["shapes"]:
        errors.append("model graph/shapes differ from reference v2 .rpvnn")

    int8 = cand.header.get("int8") or {}
    if len(int8) != EXPECTED_INT8_KEYS:
        errors.append(f"int8 key count mismatch: expected {EXPECTED_INT8_KEYS}, got {len(int8)}")

    if expected_manifest_sha is not None:
        got = cand.header.get("train_manifest_sha256")
        if got != expected_manifest_sha:
            errors.append(
                f"train_manifest_sha256 mismatch: expected {expected_manifest_sha}, got {got}"
            )

    return errors


def write_sidecar(
    rpvnn_path: Path | str,
    config_path: Path | str,
    manifest_path: Path | str,
    out_path: Path | str,
) -> dict:
    rpvnn_p, cfg_p, man_p, out_p = Path(rpvnn_path), Path(config_path), Path(manifest_path), Path(out_path)
    cfg_data = yaml.safe_load(cfg_p.read_text())
    man_data = json.loads(man_p.read_text())
    sidecar = {
        "schema": "rpv-model-provenance/v1",
        "model_file": rpvnn_p.name,
        "model_sha256": _sha256(rpvnn_p),
        "config_file": cfg_p.name,
        "config_sha256": _sha256(cfg_p),
        "pretrain_network_g": (cfg_data.get("path") or {}).get("pretrain_network_g"),
        "manifest_file": str(man_p),
        "manifest_sha256": _sha256(man_p),
        "dataset_license": (man_data.get("provenance") or {}).get("license"),
        "teacher": (man_data.get("provenance") or {}).get("teacher"),
    }
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(sidecar, indent=2) + "\n")
    return sidecar


def audit_sidecar(sidecar_path: Path | str, reference_rpvnn: Path | str = DEFAULT_REFERENCE) -> list[str]:
    sp = Path(sidecar_path)
    data = json.loads(sp.read_text())
    errors: list[str] = []
    for key, val in _flatten_strings(data):
        low = val.lower()
        for tok in FORBIDDEN_TOKENS:
            if tok in low:
                errors.append(f"{sp.name}: forbidden token '{tok}' in {key}='{val}'")
        if key == "pretrain_network_g":
            for tok in FORBIDDEN_PRETRAIN_TOKENS:
                if tok in low:
                    errors.append(f"{sp.name}: forbidden ancestor '{tok}' in pretrain_network_g='{val}'")
    model_path = sp.parent / str(data.get("model_file", ""))
    if not model_path.is_file():
        errors.append(f"{sp.name}: referenced model not found: {model_path}")
        return errors
    if _sha256(model_path) != data.get("model_sha256"):
        errors.append(f"{sp.name}: model_sha256 mismatch")
    errors.extend(
        audit_model_contract(
            model_path,
            reference_rpvnn=reference_rpvnn,
            expected_manifest_sha=data.get("manifest_sha256"),
        )
    )
    return errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path)
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--model", type=Path)
    ap.add_argument("--sidecar", type=Path)
    ap.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    args = ap.parse_args(argv)
    errors: list[str] = []
    if args.config:
        errors.extend(audit_config(args.config))
    if args.manifest:
        errors.extend(audit_manifest(args.manifest))
    if args.model:
        man_sha = _sha256(args.manifest) if args.manifest else None
        errors.extend(audit_model_contract(args.model, args.reference, man_sha))
    if args.sidecar:
        errors.extend(audit_sidecar(args.sidecar, args.reference))
    if not any((args.config, args.manifest, args.model, args.sidecar)):
        ap.error("provide at least one of --config, --manifest, --model, or --sidecar")
    if errors:
        for e in errors:
            print(f"FAIL: {e}", file=sys.stderr)
        return 1
    print("provenance audit ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
