"""Build the 100% FOSS 2x anime dataset under /media/SSD/IA/rpv-nn/anime-v3/{train,val}.

  prep_anime_v3.py --dry-run                 verify curated read-only sources exist and zero held-out leaks
  prep_anime_v3.py --stage cut [--workers N] CPU only: cut 3-level synthetic clips + real SD/720p LQ tiles
  prep_anime_v3.py --stage teacher           GPU: run BSD-3 SRVGG teacher + retarget (via phase9-lab.py teacher-v3)
  prep_anime_v3.py --stage all               run cut then teacher
  prep_anime_v3.py --verify-manifest         re-check manifest entries, counts, and provenance metadata

Uses only own synthetic degradations (degrade.py) and offline Real-ESRGAN realesr-animevideov3.pth
(BSD-3-Clause) via teacher.py::SRVGG + retarget.py flat-level preservation.
Zero AnimeJaNai (CC BY-NC-SA 4.0) and zero unlicensed perceptual weights.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import errno
import glob
import hashlib
import json
import math
import multiprocessing as mp
import os
import random
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import degrade  # noqa: E402
import eval as lab_eval  # noqa: E402
import prep  # noqa: E402
import real_sd  # noqa: E402
import retarget  # noqa: E402
import teacher  # noqa: E402

DEFAULT_ROOT = Path("/media/SSD/IA/rpv-nn/anime-v3")
DEFAULT_WEIGHTS = Path("/media/SSD/IA/rpv-nn/teacher/realesr-animevideov3.pth")
LEVELS = ("light", "medium", "current")
VIDEO_EXTS = (".mkv", ".mp4", ".m2ts")
CLIP_SECONDS = 3
FFPROBE = shutil.which("ffprobe") or "/usr/bin/ffprobe"
EXIT_STOPPED = 75
PROGRESS_SECONDS = 30
MIN_FREE_BYTES = 10 * 10**9
REAL_SD_DIRNAME = "real-sd-bsd3"
REAL_TARGETS = {"sd": 3800, "720": 1900}
STOP: list[int] = []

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
    (
        "Arslan Senki 01",
        "/run/media/pedro/LaCIE NTFS/Animes/[Shinkai] Arslan Senki/[Shinkai] Arslan Senki - 01 [BD 1080p].mkv",
        2,
    ),
]


def _slug(label: str) -> str:
    return "".join(ch.lower() if ch.isalnum() else "_" for ch in label).strip("_")


def _write_json_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    with open(part, "w") as file:
        json.dump(data, file, indent=2)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    os.replace(part, path)


def _hardlink_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        try:
            if os.path.samefile(src, dst):
                return
        except OSError:
            pass
    part = dst.with_name(dst.name + ".part")
    part.unlink(missing_ok=True)
    try:
        os.link(src, part)
    except OSError as err:
        if err.errno != errno.EXDEV:
            raise
        shutil.copy2(src, part)
    os.replace(part, dst)


def is_held_out(text: str | Path) -> bool:
    low = str(text).lower()
    return any(tok in low for tok in HELD_OUT_TOKENS)


def discover_train_sources() -> list[tuple[str, str, int]]:
    sources: list[tuple[str, str, int]] = []
    for label, prefix, count, clips in prep.TRAIN:
        if is_held_out(label) or is_held_out(prefix):
            raise ValueError(f"held-out series leaked into prep.TRAIN: {label} ({prefix})")
        matches = sorted(
            p
            for p in glob.glob(prefix + "*", recursive=False)
            for p in (
                [p]
                if Path(p).is_file()
                else sorted(str(f) for f in Path(p).rglob("*") if f.suffix.lower() in VIDEO_EXTS)
            )
            if Path(p).suffix.lower() in VIDEO_EXTS and not is_held_out(p)
        )
        for path in matches[:count]:
            sources.append((label, path, clips))
    return sources


def assert_split_clean(train_sources: list[tuple[str, str, int]]) -> None:
    for label, path, _ in train_sources:
        if is_held_out(label) or is_held_out(path):
            raise ValueError(f"held-out series leaked into train split: {label} ({path})")


def run_bsd3_teacher_2x_batch(
    net: torch.nn.Module,
    ycc_tiles: list[np.ndarray],
    device: torch.device | str = "cpu",
    retarget_k: float = 0.85,
    ref_hrs: list[np.ndarray] | None = None,
) -> list[np.ndarray]:
    """Run 4x BSD-3 SRVGG teacher on a batch of Y'CbCr tiles, 2x2 area-average to 2x, and retarget."""
    if not ycc_tiles:
        return []
    rgbs = np.stack([lab_eval.ycc_to_rgb(t) for t in ycc_tiles], axis=0)
    x = torch.from_numpy(np.ascontiguousarray(rgbs)).permute(0, 3, 1, 2).float().to(device)
    with torch.inference_mode():
        y4 = net(x).clamp(0.0, 1.0)
        y2 = F.avg_pool2d(y4, kernel_size=2, stride=2)
    y2_np = y2.permute(0, 2, 3, 1).float().cpu().numpy()
    out: list[np.ndarray] = []
    for idx, tile in enumerate(ycc_tiles):
        ycc_2x = lab_eval.rgb_to_ycc(y2_np[idx])
        if retarget_k > 0.0:
            h, w = tile.shape[:2]
            if ref_hrs is not None:
                ref = ref_hrs[idx]
            else:
                ref = np.repeat(np.repeat(tile, 2, axis=0), 2, axis=1)
            assert ycc_2x.shape[:2] == (h * 2, w * 2)
            assert ref.shape[:2] == (h * 2, w * 2)
            ycc_2x = retarget.retarget(ref, ycc_2x, k=retarget_k)
        out.append(ycc_2x)
    return out


def run_bsd3_teacher_2x(
    net: torch.nn.Module,
    ycc_tile: np.ndarray,
    device: torch.device | str = "cpu",
    retarget_k: float = 0.85,
    ref_hr: np.ndarray | None = None,
) -> np.ndarray:
    """Run 4x BSD-3 SRVGG teacher on coded Y'CbCr tile, 2x2 area-average to 2x, and preserve flat level."""
    ref_list = None if ref_hr is None else [ref_hr]
    return run_bsd3_teacher_2x_batch(net, [ycc_tile], device=device, retarget_k=retarget_k, ref_hrs=ref_list)[0]


def stream_info(path: str) -> dict:
    out = subprocess.run(
        [
            FFPROBE,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,pix_fmt:format=duration",
            "-of",
            "json",
            path,
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    data = json.loads(out)
    s = data["streams"][0]
    w, h = int(s["width"]), int(s["height"])
    w, h = (w // 4) * 4, (h // 4) * 4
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
    path = root / "manifest.json"
    _write_json_atomic(path, manifest)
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
    # Verify synthetic and real-sd-bsd3 files exist when present in manifest.
    for split, key in (("train", "clips"), ("val", "val_clips")):
        split_dir = root / split
        for clip in data.get(key, []):
            for name in clip.get("tiles", []):
                for sub in ("hr", "lq2x", *(f"lq2x-{lvl}" for lvl in LEVELS), *(f"target-{lvl}" for lvl in LEVELS)):
                    p = split_dir / sub / name
                    if not (p.is_file() and p.stat().st_size > 0):
                        print(f"ERROR: missing or empty tile: {p}", file=sys.stderr)
                        return 1
    real_info = data.get("real_sd_bsd3")
    if isinstance(real_info, dict):
        real_dir = root / real_info.get("folder", f"train/{REAL_SD_DIRNAME}")
        lq_dir = real_dir / "lq"
        tgt_dir = real_dir / "target"
        lq_names = sorted(p.name for p in lq_dir.glob("*.png")) if lq_dir.is_dir() else []
        if len(lq_names) != int(real_info.get("tiles", -1)):
            print(f"ERROR: real_sd_bsd3 tile count mismatch: {len(lq_names)} vs {real_info.get('tiles')}", file=sys.stderr)
            return 1
        for name in lq_names:
            if not teacher.present(tgt_dir / name):
                print(f"ERROR: missing real_sd_bsd3 target: {tgt_dir / name}", file=sys.stderr)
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


def _clip_record_complete(record: dict | None, out_root: Path) -> bool:
    if not isinstance(record, dict) or "clip" not in record:
        return False
    tiles = record.get("tiles", [])
    if not tiles:
        return bool(record.get("rejected"))
    subs = ("hr", "lq2x", "lq2x-light", "lq2x-medium", "lq2x-current")
    for name in tiles:
        for sub in subs:
            p = out_root / sub / name
            if not (p.is_file() and p.stat().st_size > 0):
                return False
    return True


def _load_valid_clip_record(path: Path, out_root: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        rec = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return rec if _clip_record_complete(rec, out_root) else None


def _draw_level_recipes(rng: random.Random) -> dict[str, dict]:
    current = degrade.draw_recipe(rng, "2x", include_mpeg2=True)
    med_codec = rng.choice(["x264", "x265"])
    med_crf = rng.randint(22, 26) if med_codec == "x264" else rng.randint(24, 28)
    medium = {
        "codec": med_codec,
        "twice": False,
        "codec2": None,
        "crf": [med_crf],
        "fake_hd": False,
        "fake_hd_height": current["fake_hd_height"],
        "fake_hd_filter": current["fake_hd_filter"],
        "down_filter": current["down_filter"],
        "no_antialias": current["no_antialias"],
    }
    light = {
        "codec": "x264",
        "twice": False,
        "codec2": None,
        "crf": [rng.randint(16, 19)],
        "fake_hd": False,
        "fake_hd_height": current["fake_hd_height"],
        "fake_hd_filter": current["fake_hd_filter"],
        "down_filter": current["down_filter"],
        "no_antialias": current["no_antialias"],
    }
    return {"light": light, "medium": medium, "current": current}


def _cut_clip_job(job: dict) -> dict:
    if job["split"] == "train" and (is_held_out(job["label"]) or is_held_out(job["src"])):
        raise ValueError(f"held-out series refused in train clip job: {job['src']}")
    out_root = Path(job["out_root"])
    w, h, fps = job["w"], job["h"], job["fps"]
    if w % 4 != 0 or h % 4 != 0:
        raise ValueError(f"2x cut requires mod-4 dimensions, got {w}x{h}")
    clip_id = job["clip_id"]
    rng = random.Random(job["seed"])
    target = degrade.read_clip(job["src"], job["start"], job["frames"], w, h, fps, job["bit_depth"])
    n = len(target)
    record = {
        "clip": clip_id,
        "label": job["label"],
        "src": job["src"],
        "split": job["split"],
        "start": job["start"],
        "frames": n,
        "tiles": [],
        "recipes": {},
    }
    if n < job["frames"] // 2:
        record["rejected"] = "short decode"
        return record

    recipes = _draw_level_recipes(rng)
    lq_data: dict[str, np.ndarray] = {}
    for level in LEVELS:
        recipe = recipes[level]
        vf = degrade.downscale_filter(recipe, w, h)
        data, lw, lh = degrade.encode_decode(target, w, h, fps, recipe, vf)
        record["recipes"][level] = recipe
        if len(data) != n or (lw, lh) != (w // 2, h // 2):
            record["rejected"] = f"{level}: frame count or size mismatch"
            return record
        lq_data[level] = data

    # Alignment check on the hardest degradation level (same 3 positions as degrade.process_clip).
    cur = lq_data["current"]
    for i in (n // 6, n // 2, 5 * n // 6):
        ref = degrade.reference_for("2x", degrade.planes(target[i], w, h)[0])
        prev = degrade.reference_for("2x", degrade.planes(target[i - 1], w, h)[0])
        nxt = degrade.reference_for("2x", degrade.planes(target[i + 1], w, h)[0])
        ok, value = degrade.check_alignment(ref, degrade.planes(cur[i], w // 2, h // 2)[0], "2x", prev, nxt)
        record.setdefault("align_psnr", []).append(round(value, 2))
        if not ok:
            record["rejected"] = f"current: alignment failed at frame {i} (psnr {value:.2f})"
            return record

    kept, smalls = [], []
    for i in range(2, n - 2, 3):
        y = degrade.planes(target[i], w, h)[0]
        small = cv2.resize(y, (w // 8, h // 8), interpolation=cv2.INTER_AREA).astype(np.float32)
        if small.mean() < 24 or small.std() < 6:
            continue
        if any(np.abs(small - other).mean() < 2.0 for other in smalls):
            continue
        kept.append(i)
        smalls.append(small)

    per_frame, max_tiles = 4, 48
    picks = []
    for i in kept:
        luma = degrade.planes(target[i], w, h)[0]
        candidates = []
        for _ in range(per_frame * 3):
            x = rng.randrange(0, (w - degrade.TILE) // 2 + 1) * 2
            y = rng.randrange(0, (h - degrade.TILE) // 2 + 1) * 2
            candidates.append((degrade.tile_score(luma[y : y + degrade.TILE, x : x + degrade.TILE]), x, y))
        candidates.sort(reverse=True)
        chosen = []
        for score, x, y in candidates:
            if score < 6.0:
                break
            if all(abs(x - cx) >= degrade.TILE // 2 or abs(y - cy) >= degrade.TILE // 2 for cx, cy in chosen):
                chosen.append((x, y))
            if len(chosen) == per_frame:
                break
        picks += [(i, x, y) for x, y in chosen]
    if len(picks) > max_tiles:
        picks = sorted(rng.sample(picks, max_tiles))

    expanded, seen = [], set()
    for i, x, y in picks:
        for j in (i, i + 1):
            if j < n - 1 and (j, x, y) not in seen:
                seen.add((j, x, y))
                expanded.append((j, x, y))
    picks = sorted(expanded)

    dirs = {
        "hr": out_root / "hr",
        "lq2x": out_root / "lq2x",
        **{f"lq2x-{lvl}": out_root / f"lq2x-{lvl}" for lvl in LEVELS},
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    cache: dict[int, tuple[np.ndarray, dict[str, np.ndarray]]] = {}
    tile_sz = degrade.TILE
    total_bytes = 0
    for i, x, y in picks:
        if i not in cache:
            hr_full = degrade.ycc444(target[i], w, h)
            lq_full = {lvl: degrade.ycc444(lq_data[lvl][i], w // 2, h // 2) for lvl in LEVELS}
            cache[i] = (hr_full, lq_full)
        hr_full, lq_full = cache[i]
        name = f"{clip_id}_f{i:04d}_{x:04d}_{y:04d}.png"
        total_bytes += teacher.write_tile(dirs["hr"] / name, hr_full[y : y + tile_sz, x : x + tile_sz])
        for lvl in LEVELS:
            tile_lq = lq_full[lvl][y // 2 : y // 2 + tile_sz // 2, x // 2 : x // 2 + tile_sz // 2]
            total_bytes += teacher.write_tile(dirs[f"lq2x-{lvl}"] / name, tile_lq)
        _hardlink_atomic(dirs["lq2x-current"] / name, dirs["lq2x"] / name)
        record["tiles"].append(name)

    record["bytes"] = total_bytes
    return record


def _worker_init() -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    cv2.setNumThreads(1)


def filter_held_out_series(series: dict[str, list[str]]) -> dict[str, list[str]]:
    clean: dict[str, list[str]] = {}
    for label, files in series.items():
        if is_held_out(label):
            continue
        kept = [f for f in files if not is_held_out(f)]
        if kept:
            clean[label] = kept
    return clean


def _cut_real_sd_bsd3(root: Path, targets: dict[str, int]) -> int:
    real_sd.use("sd")
    real_root = root / "train" / REAL_SD_DIRNAME
    lq_dir = real_root / "lq"
    tgt_dir = real_root / "target"
    rec_dir = real_root / "records"
    for d in (lq_dir, tgt_dir, rec_dir):
        d.mkdir(parents=True, exist_ok=True)
    selection_path = real_root / "selection.json"
    if selection_path.is_file():
        chosen = json.loads(selection_path.read_text())
        if chosen.get("targets") != targets:
            raise SystemExit(f"{selection_path} was made for {chosen.get('targets')}, not {targets}")
    else:
        series, left_out = real_sd.library_series()
        series = filter_held_out_series(series)
        sources, interlaced = real_sd.select(series)
        sources = [s for s in sources if not is_held_out(s["label"]) and not is_held_out(s["path"])]
        chosen = {
            "sources": sources,
            "interlaced": interlaced,
            "left_out": left_out,
            "targets": targets,
        }
        _write_json_atomic(selection_path, chosen)

    for s in chosen["sources"]:
        if is_held_out(s["label"]) or is_held_out(s["path"]) or real_sd.excluded(s["path"]):
            raise ValueError(f"held-out source refused in {REAL_SD_DIRNAME}: {s['path']}")

    groups = real_sd.series_of(chosen["sources"])
    known = {n for f in rec_dir.glob("*.json") for n in json.loads(f.read_text())["tiles"]}
    for f in lq_dir.iterdir():
        if f.name not in known:
            f.unlink()

    for kind in real_sd.CLASSES:
        mine = [(i, g) for i, g in enumerate(groups) if g[0] == kind]
        done = 0
        for pos, (index, (_, label, files)) in enumerate(mine):
            rec_path = rec_dir / f"{kind}-{index:02d}.json"
            if not rec_path.is_file():
                if shutil.disk_usage(root).free < MIN_FREE_BYTES:
                    raise SystemExit(f"free disk space under {root} fell below {MIN_FREE_BYTES} bytes")
                quota = max(0, math.ceil((targets[kind] - done) / max(1, len(mine) - pos)))
                record = real_sd.cut_series(real_root, index, files, quota)
                if STOP or real_sd.STOP:
                    print(f"prep_anime_v3: stopped during {REAL_SD_DIRNAME} {label}", flush=True)
                    return EXIT_STOPPED
                _write_json_atomic(rec_path, record)
                print(
                    f"prep_anime_v3 {REAL_SD_DIRNAME} {kind} {label}: "
                    f"{len(record['tiles'])}/{quota} tiles, {len(record['frames'])} frames",
                    flush=True,
                )
            done += len(json.loads(rec_path.read_text())["tiles"])
    return 0


def stage_cut(root: Path, workers: int, real_sd_target: int = REAL_TARGETS["sd"], real_hd_target: int = REAL_TARGETS["720"]) -> int:
    train_sources = discover_train_sources()
    assert_split_clean(train_sources)
    if not train_sources:
        raise SystemExit("no train sources found on mounted libraries")
    missing_val = [item for item in VAL_SOURCES if not Path(item[1]).is_file()]
    if missing_val:
        raise SystemExit(f"missing val source(s): {missing_val}")

    root.mkdir(parents=True, exist_ok=True)
    jobs: list[dict] = []
    for split, entries in (("train", train_sources), ("val", VAL_SOURCES)):
        out_root = root / split
        (out_root / "records").mkdir(parents=True, exist_ok=True)
        for label, path, clips in entries:
            if split == "train" and (is_held_out(label) or is_held_out(path)):
                raise ValueError(f"held-out series refused in train split: {path}")
            info = stream_info(path)
            num, den = (int(v) for v in info["fps"].split("/"))
            fps_val = num / max(den, 1)
            frames = max(12, int(round(CLIP_SECONDS * fps_val)))
            usable = max(30.0, info["duration"] - 90.0)
            file_tag = hashlib.sha256(path.encode()).hexdigest()[:6]
            for idx in range(clips):
                start = round(45.0 + usable * (idx + 0.5) / max(clips, 1), 3)
                clip_id = f"{split}_{_slug(label)}_{file_tag}_{idx:02d}"
                jobs.append({
                    "split": split,
                    "label": label,
                    "src": path,
                    "start": start,
                    "frames": frames,
                    "w": info["width"],
                    "h": info["height"],
                    "fps": info["fps"],
                    "bit_depth": info["bit_depth"],
                    "out_root": str(out_root),
                    "clip_id": clip_id,
                    "seed": degrade.clip_seed("anime-v3", split, label, path, idx),
                })

    cached_count = 0
    pending: list[dict] = []
    for job in jobs:
        rec_path = Path(job["out_root"]) / "records" / f"{job['clip_id']}.json"
        if _load_valid_clip_record(rec_path, Path(job["out_root"])) is not None:
            cached_count += 1
        else:
            pending.append(job)

    if pending:
        print(f"prep_anime_v3 cut: {cached_count}/{len(jobs)} synthetic clips cached, {len(pending)} to cut", flush=True)
        ctx = mp.get_context("spawn")
        pool = ctx.Pool(max(1, workers), initializer=_worker_init)
        done = cached_count
        try:
            for rec in pool.imap_unordered(_cut_clip_job, pending):
                out_root = root / rec["split"]
                _write_json_atomic(out_root / "records" / f"{rec['clip']}.json", rec)
                done += 1
                print(
                    f"prep_anime_v3 cut: {done}/{len(jobs)} {rec['clip']} "
                    f"({len(rec.get('tiles', []))} tiles"
                    + (f", rejected={rec['rejected']}" if rec.get("rejected") else "")
                    + ")",
                    flush=True,
                )
                if STOP:
                    print(f"prep_anime_v3 cut: stopped by signal {STOP[0]}", flush=True)
                    pool.terminate()
                    pool.join()
                    return EXIT_STOPPED
            pool.close()
            pool.join()
        except KeyboardInterrupt:
            pool.terminate()
            pool.join()
            return EXIT_STOPPED
        if STOP:
            return EXIT_STOPPED
    else:
        print(f"prep_anime_v3 cut: all {len(jobs)} synthetic clips already cached", flush=True)

    targets = {"sd": int(real_sd_target), "720": int(real_hd_target)}
    rc = _cut_real_sd_bsd3(root, targets)
    if rc != 0:
        return rc

    train_recs = [json.loads(p.read_text()) for p in sorted((root / "train/records").glob("*.json"))]
    val_recs = [json.loads(p.read_text()) for p in sorted((root / "val/records").glob("*.json"))]
    real_lq = root / "train" / REAL_SD_DIRNAME / "lq"
    real_tiles = len(list(real_lq.glob("*.png"))) if real_lq.is_dir() else 0
    marker = {
        "schema": 1,
        "dataset": "anime-v3",
        "train_clips": len(train_recs),
        "train_tiles": sum(len(r.get("tiles", [])) for r in train_recs),
        "val_clips": len(val_recs),
        "val_tiles": sum(len(r.get("tiles", [])) for r in val_recs),
        "real_pair_tiles": real_tiles,
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    _write_json_atomic(root / "cut-complete.json", marker)
    print(f"prep_anime_v3 cut complete: {json.dumps(marker)}", flush=True)
    return 0


def _teacher_synthetic_split(
    net: torch.nn.Module,
    device: torch.device,
    split_dir: Path,
    batch_size: int,
    label: str,
) -> int:
    lq_dir = split_dir / "lq2x-light"
    hr_dir = split_dir / "hr"
    t_dirs = {lvl: split_dir / f"target-{lvl}" for lvl in LEVELS}
    for d in t_dirs.values():
        d.mkdir(parents=True, exist_ok=True)
        for stale in d.glob("*.part"):
            stale.unlink()

    names = sorted(p.name for p in lq_dir.glob("*.png"))
    todo: list[str] = []
    for name in names:
        t_light = t_dirs["light"] / name
        if teacher.present(t_light):
            for lvl in ("medium", "current"):
                _hardlink_atomic(t_light, t_dirs[lvl] / name)
        else:
            todo.append(name)

    print(f"teacher-v3 {label}: {len(names) - len(todo)}/{len(names)} present, {len(todo)} to do on {device}", flush=True)
    if not todo:
        return 0

    batches = [todo[i : i + batch_size] for i in range(0, len(todo), batch_size)]
    started, shown = time.monotonic(), None
    with ThreadPoolExecutor(3) as pool:
        for i, chunk in enumerate(batches):
            if STOP:
                print(f"teacher-v3 {label}: stopped by signal {STOP[0]}", flush=True)
                return EXIT_STOPPED
            lq_tiles = list(pool.map(teacher.read_tile, [lq_dir / n for n in chunk]))
            hr_tiles = list(pool.map(teacher.read_tile, [hr_dir / n for n in chunk]))
            targets = run_bsd3_teacher_2x_batch(net, lq_tiles, device=device, retarget_k=0.85, ref_hrs=hr_tiles)
            list(pool.map(teacher.write_tile, [t_dirs["light"] / n for n in chunk], targets))
            for n in chunk:
                src = t_dirs["light"] / n
                _hardlink_atomic(src, t_dirs["medium"] / n)
                _hardlink_atomic(src, t_dirs["current"] / n)
            now = time.monotonic()
            if shown is None or now - shown >= PROGRESS_SECONDS or i + 1 == len(batches):
                done = sum(len(b) for b in batches[: i + 1])
                rate = done / max(now - started, 1e-6)
                left_min = (len(todo) - done) / max(rate, 1e-6) / 60.0
                print(
                    f"teacher-v3 {label}: {len(names) - len(todo) + done}/{len(names)} "
                    f"({rate:.2f} tiles/s, {left_min:.1f} min left)",
                    flush=True,
                )
                shown = now
    return 0


def _teacher_real_pairs(
    net: torch.nn.Module,
    device: torch.device,
    real_root: Path,
    batch_size: int,
) -> int:
    lq_dir = real_root / "lq"
    tgt_dir = real_root / "target"
    tgt_dir.mkdir(parents=True, exist_ok=True)
    for stale in tgt_dir.glob("*.part"):
        stale.unlink()

    names = sorted(p.name for p in lq_dir.glob("*.png"))
    todo = [n for n in names if not teacher.present(tgt_dir / n)]
    print(f"teacher-v3 {REAL_SD_DIRNAME}: {len(names) - len(todo)}/{len(names)} present, {len(todo)} to do on {device}", flush=True)
    if not todo:
        return 0

    batches = [todo[i : i + batch_size] for i in range(0, len(todo), batch_size)]
    started, shown = time.monotonic(), None
    with ThreadPoolExecutor(3) as pool:
        for i, chunk in enumerate(batches):
            if STOP:
                print(f"teacher-v3 {REAL_SD_DIRNAME}: stopped by signal {STOP[0]}", flush=True)
                return EXIT_STOPPED
            lq_tiles = list(pool.map(teacher.read_tile, [lq_dir / n for n in chunk]))
            targets = run_bsd3_teacher_2x_batch(net, lq_tiles, device=device, retarget_k=0.85, ref_hrs=None)
            list(pool.map(teacher.write_tile, [tgt_dir / n for n in chunk], targets))
            now = time.monotonic()
            if shown is None or now - shown >= PROGRESS_SECONDS or i + 1 == len(batches):
                done = sum(len(b) for b in batches[: i + 1])
                rate = done / max(now - started, 1e-6)
                left_min = (len(todo) - done) / max(rate, 1e-6) / 60.0
                print(
                    f"teacher-v3 {REAL_SD_DIRNAME}: {len(names) - len(todo) + done}/{len(names)} "
                    f"({rate:.2f} tiles/s, {left_min:.1f} min left)",
                    flush=True,
                )
                shown = now
    return 0


def stage_teacher(root: Path, weights_path: Path) -> int:
    if not (root / "cut-complete.json").is_file():
        raise SystemExit(f"cut stage not complete yet: missing {root / 'cut-complete.json'}")
    if not weights_path.is_file():
        raise SystemExit(
            f"missing BSD-3 teacher weights ({weights_path}); "
            "place realesr-animevideov3.pth locally before running teacher stage"
        )
    device = teacher.device_of()
    net = teacher.load_teacher(weights_path, device)
    batch_size = 8 if device.type == "cuda" else 1

    for split in ("train", "val"):
        rc = _teacher_synthetic_split(net, device, root / split, batch_size, split)
        if rc != 0:
            return rc

    real_root = root / "train" / REAL_SD_DIRNAME
    rc = _teacher_real_pairs(net, device, real_root, batch_size)
    if rc != 0:
        return rc

    train_clips = [json.loads(p.read_text()) for p in sorted((root / "train/records").glob("*.json"))]
    val_clips = [json.loads(p.read_text()) for p in sorted((root / "val/records").glob("*.json"))]
    teacher_sha = teacher.sha256(weights_path)
    real_names = sorted(p.name for p in (real_root / "lq").glob("*.png"))
    sd_count = sum(1 for n in real_names if n.startswith("sd"))
    hd_count = sum(1 for n in real_names if n.startswith("hd"))

    manifest = make_manifest(root, train_clips, val_clips)
    manifest["teacher_sha256"] = teacher_sha
    manifest["real_sd_bsd3"] = {
        "folder": f"train/{REAL_SD_DIRNAME}",
        "tiles": len(real_names),
        "source_classes": {"sd": sd_count, "720": hd_count},
        "teacher_sha256": teacher_sha,
    }
    manifest_path = write_manifest(root, manifest)
    if verify_manifest(root) != 0:
        return 1
    import provenance  # noqa: E402

    prov_errors = provenance.audit_manifest(manifest_path)
    if prov_errors:
        for err in prov_errors:
            print(f"PROVENANCE FAIL: {err}", file=sys.stderr)
        return 1
    print(f"teacher-v3 complete: {manifest_path}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="path to realesr-animevideov3.pth (BSD-3)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--stage", choices=("cut", "teacher", "all"), default="all")
    ap.add_argument("--real-sd", type=int, default=REAL_TARGETS["sd"])
    ap.add_argument("--real-hd", type=int, default=REAL_TARGETS["720"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--verify-manifest", action="store_true")
    args = ap.parse_args(argv)
    if args.dry_run:
        return dry_run()
    if args.verify_manifest:
        return verify_manifest(args.root)

    def _handle_stop(signum, _frame):
        STOP.append(signum)
        real_sd.STOP.append(signum)

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, _handle_stop)

    if args.stage in ("cut", "all"):
        rc = stage_cut(args.root, args.workers, args.real_sd, args.real_hd)
        if rc != 0:
            return rc
    if args.stage in ("teacher", "all"):
        return stage_teacher(args.root, args.weights)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
