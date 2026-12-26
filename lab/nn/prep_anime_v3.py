"""Build the 100% FOSS 2x anime dataset under /media/SSD/IA/rpv-nn/anime-v3/{train,val}.

  prep_anime_v3.py --dry-run          verify curated read-only sources exist and zero held-out leaks
  prep_anime_v3.py [--root R]         cut 2x clips with MPEG-2/x264/x265 + temporal pairs + BSD-3 targets
  prep_anime_v3.py --verify-manifest  re-check manifest entries, counts, and provenance metadata

Uses only own synthetic degradations (degrade.py) and offline Real-ESRGAN realesr-animevideov3.pth
(BSD-3-Clause) via teacher.py::SRVGG + retarget.py flat-level preservation.
Zero AnimeJaNai (CC BY-NC-SA 4.0) and zero unlicensed perceptual weights.
"""
import argparse
import glob
import hashlib
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import degrade  # noqa: E402
import eval as lab_eval  # noqa: E402
import prep  # noqa: E402
import retarget  # noqa: E402
import teacher  # noqa: E402

DEFAULT_ROOT = Path("/media/SSD/IA/rpv-nn/anime-v3")
LEVELS = ("light", "medium", "current")
VIDEO_EXTS = (".mkv", ".mp4", ".m2ts")
CLIP_SECONDS = 3
FFPROBE = shutil.which("ffprobe") or "/usr/bin/ffprobe"

PROVENANCE = {
    "license": "BSD-3-Clause / own-synthetic",
    "teacher": "realesr-animevideov3.pth (BSD-3-Clause)",
    "retarget": "lab/nn/retarget.py (own flat-level + grain preservation)",
    "forbidden_teachers": ["animejanai", "danbooru-pretrained", "iqa-pytorch", "srformer"],
}

# Every series used in votes, flicker gates, or held-out evaluation must never enter train.
HELD_OUT_TOKENS = (
    "texhnolyze",
    "kino",
    "geneshaft",
    "gilgamesh",
    "hack",
    "bokurano",
    "kurozuka",
    "arslan",
    "ashita no joe",
    "to.be.hero.x",
    "to be hero x",
    "gnosia",
)

# Curated read-only validation episodes (strictly excluded from train).
VAL_SOURCES = [
    ("Bokurano 18", "/media/SSD/Animes/Bokurano/Bokurano 18 - Realidade.mkv", 2),
    ("Arslan Senki 01", "/run/media/pedro/LaCIE NTFS/Animes/[Shinkai] Arslan Senki/[Shinkai] Arslan Senki - 01 [BD 1080p].mkv", 2),
]


def is_held_out(text: str | Path) -> bool:
    low = str(text).lower()
    return any(tok in low for tok in HELD_OUT_TOKENS)


def discover_train_sources() -> list[tuple[str, str, int]]:
    sources: list[tuple[str, str, int]] = []
    for label, prefix, count, clips in prep.TRAIN:
        if is_held_out(label) or is_held_out(prefix):
            raise ValueError(f"held-out series leaked into prep.TRAIN: {label} ({prefix})")
        matches = sorted(
            p for p in glob.glob(prefix + "*", recursive=False)
            for p in ([p] if Path(p).is_file() else sorted(str(f) for f in Path(p).rglob("*") if f.suffix.lower() in VIDEO_EXTS))
            if Path(p).suffix.lower() in VIDEO_EXTS and not is_held_out(p)
        )
        for path in matches[:count]:
            sources.append((label, path, clips))
    return sources


def assert_split_clean(train_sources: list[tuple[str, str, int]]) -> None:
    for label, path, _ in train_sources:
        if is_held_out(label) or is_held_out(path):
            raise ValueError(f"held-out series leaked into train split: {label} ({path})")


def run_bsd3_teacher_2x(
    net: torch.nn.Module,
    ycc_tile: np.ndarray,
    device: torch.device | str = "cpu",
    retarget_k: float = 0.85,
) -> np.ndarray:
    """Run 4x BSD-3 SRVGG teacher on coded Y'CbCr tile, 2x2 area-average to 2x, and preserve flat level."""
    rgb = lab_eval.ycc_to_rgb(ycc_tile)
    x = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)[None].float().to(device)
    with torch.inference_mode():
        y4 = net(x).clamp(0.0, 1.0)
        y2 = F.avg_pool2d(y4, kernel_size=2, stride=2)
    ycc_2x = lab_eval.rgb_to_ycc(y2[0].permute(1, 2, 0).float().cpu().numpy())
    if retarget_k > 0.0:
        h, w = ycc_tile.shape[:2]
        nn_up = np.repeat(np.repeat(ycc_tile, 2, axis=0), 2, axis=1)
        assert ycc_2x.shape[:2] == (h * 2, w * 2)
        ycc_2x = retarget.retarget(nn_up, ycc_2x, k=retarget_k)
    return ycc_2x


def stream_info(path: str) -> dict:
    out = subprocess.run(
        [
            FFPROBE, "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate,pix_fmt:format=duration",
            "-of", "json", path,
        ],
        capture_output=True, text=True, check=True,
    ).stdout
    data = json.loads(out)
    s = data["streams"][0]
    w, h = int(s["width"]), int(s["height"])
    w, h = (w // 2) * 2, (h // 2) * 2
    return {
        "width": w,
        "height": h,
        "fps": s["r_frame_rate"],
        "pix_fmt": s["pix_fmt"],
        "bit_depth": 10 if "10" in s["pix_fmt"] else 8,
        "duration": float(data["format"]["duration"]),
    }


def make_manifest(root: Path, train_clips: list[dict], val_clips: list[dict]) -> dict:
    return {
        "version": 1,
        "dataset": "anime-v3",
        "scale": 2,
        "root": str(root),
        "levels": list(LEVELS),
        "provenance": dict(PROVENANCE),
        "held_out_tokens": list(HELD_OUT_TOKENS),
        "clips": train_clips,
        "val_clips": val_clips,
    }


def write_manifest(root: Path, manifest: dict) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    path = root / "manifest.json"
    tmp = path.with_suffix(".json.part")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    tmp.replace(path)
    return path


def verify_manifest(root: Path) -> int:
    path = root / "manifest.json"
    if not path.is_file():
        print(f"ERROR: missing manifest: {path}", file=sys.stderr)
        return 1
    data = json.loads(path.read_text())
    prov = data.get("provenance", {})
    if "BSD-3" not in str(prov.get("license", "")):
        print("ERROR: manifest provenance.license is not BSD-3 permissive", file=sys.stderr)
        return 1
    for clip in data.get("clips", []):
        src = clip.get("src", "")
        if is_held_out(src) or is_held_out(clip.get("label", "")):
            print(f"ERROR: held-out leak in manifest train clip: {clip}", file=sys.stderr)
            return 1
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    print(
        f"manifest ok: {len(data.get('clips', []))} train clips, "
        f"{len(data.get('val_clips', []))} val clips, sha256={sha[:12]}"
    )
    return 0


def dry_run() -> int:
    train_sources = discover_train_sources()
    assert_split_clean(train_sources)
    missing_val = [item for item in VAL_SOURCES if not Path(item[1]).is_file()]
    print(f"=== train ({len(train_sources)} resolved files from {len(prep.TRAIN)} series) ===")
    for label, path, clips in train_sources:
        print(f"  [OK] {label} ({clips} clips): {path}")
    print(f"=== val ({len(VAL_SOURCES)} held-out files) ===")
    for label, path, clips in VAL_SOURCES:
        ok = Path(path).is_file()
        print(f"  [{'OK' if ok else 'MISSING'}] {label} ({clips} clips): {path}")
    if not train_sources:
        print("ERROR: no train sources found on mounted libraries", file=sys.stderr)
        return 1
    if missing_val:
        print(f"ERROR: {len(missing_val)} missing val source(s)", file=sys.stderr)
        return 1
    print(
        f"dry-run ok: {len(train_sources)} train + {len(VAL_SOURCES)} val sources, "
        "0 held-out leaks, license=BSD-3-Clause/own-synthetic"
    )
    return 0


def build(root: Path, weights_path: Path | None, workers: int) -> int:
    train_sources = discover_train_sources()
    assert_split_clean(train_sources)
    if not train_sources:
        raise SystemExit("no train sources found on mounted libraries")
    if weights_path is None or not weights_path.is_file():
        raise SystemExit(
            "missing BSD-3 teacher weights (--weights realesr-animevideov3.pth); "
            "place weights locally before running full dataset build"
        )
    device = teacher.device_of()
    net = teacher.load_teacher(weights_path, device)
    train_clips, val_clips = [], []
    rng = random.Random(2026)
    for split, entries, out_root, bucket in (
        ("train", train_sources, root / "train", train_clips),
        ("val", VAL_SOURCES, root / "val", val_clips),
    ):
        out_root.mkdir(parents=True, exist_ok=True)
        for label, path, clips in entries:
            if split == "train" and (is_held_out(label) or is_held_out(path)):
                raise ValueError(f"held-out series refused in train split: {path}")
            info = stream_info(path)
            num, den = (int(v) for v in info["fps"].split("/"))
            fps_val = num / max(den, 1)
            frames = max(12, int(round(CLIP_SECONDS * fps_val)))
            usable = max(30.0, info["duration"] - 90.0)
            for idx in range(clips):
                start = 45.0 + usable * (idx + 0.5) / max(clips, 1)
                clip_id = f"{split}_{len(bucket):04d}"
                seed = rng.randint(1, 2**31 - 1)
                rec = degrade.process_clip(
                    clip_id,
                    path,
                    start,
                    frames,
                    info["width"],
                    info["height"],
                    info["fps"],
                    out_root,
                    seed,
                    per_frame=4,
                    max_tiles=48,
                    bit_depth=info["bit_depth"],
                    only="2x",
                    include_mpeg2=True,
                    temporal_pairs=True,
                )
                lq_dir = out_root / "lq2x"
                for level in LEVELS:
                    (out_root / f"target-{level}").mkdir(parents=True, exist_ok=True)
                    (out_root / f"lq2x-{level}").mkdir(parents=True, exist_ok=True)
                for tile_name in rec["tiles"]:
                    lq_tile = teacher.read_tile(lq_dir / tile_name)
                    target = run_bsd3_teacher_2x(net, lq_tile, device=device)
                    for level in LEVELS:
                        teacher.write_tile(out_root / f"target-{level}" / tile_name, target)
                        dst_lq = out_root / f"lq2x-{level}" / tile_name
                        if not dst_lq.exists():
                            shutil.copy2(lq_dir / tile_name, dst_lq)
                rec.update(label=label, src=path, split=split)
                bucket.append(rec)
    del workers
    manifest = make_manifest(root, train_clips, val_clips)
    write_manifest(root, manifest)
    return verify_manifest(root)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--weights", type=Path, default=None, help="path to realesr-animevideov3.pth (BSD-3)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--verify-manifest", action="store_true")
    args = ap.parse_args(argv)
    if args.dry_run:
        return dry_run()
    if args.verify_manifest:
        return verify_manifest(args.root)
    return build(args.root, args.weights, args.workers)


if __name__ == "__main__":
    raise SystemExit(main())
