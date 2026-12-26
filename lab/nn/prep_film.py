"""Build the 1x film dataset under /media/SSD/IA/rpv-nn/film/{train,val} with strict held-out separation.

  prep_film.py --dry-run          verify all curated source paths exist and zero held-out leaks
  prep_film.py                    cut 1x clips with MPEG-2/x264/x265 and consecutive temporal pairs
  prep_film.py --verify-manifest  re-check manifest entries and counts

The library is strictly read-only. Never place held-out films inside TRAIN_FILMS.
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import random
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import degrade  # noqa: E402

OUT = Path("/media/SSD/IA/rpv-nn/film")
TRAIN_DIR = OUT / "train"
VAL_DIR = OUT / "val"
MANIFEST = OUT / "manifest.json"
FFPROBE = shutil.which("ffprobe") or "/usr/bin/ffprobe"
CLIP_SECONDS = 3
DEFAULT_CLIPS = 6

# Held-out films must never enter the training split (case-insensitive substring match).
HELD_OUT_TOKENS = (
    "double indemnity",
    "double.indemnity",
    "dragonslayer",
    "amantes eternos",
    "amantes.eternos",
    "shaun.of.the.dead",
    "shaun of the dead",
)

# (label, exact path, kind: "bw" | "color", clips)
TRAIN_FILMS = [
    ("The Third Man", "/media/Backup HD/Filmes/The Third Man (1949)/The.Third.Man.1949.1080p.Blu-ray.Remux.AVC.FLAC1.0-CiNEPHiLES.mkv", "bw", 6),
    ("Touch of Evil", "/media/Backup HD/Filmes/Touch of Evil (1958)/Touch.of.Evil.1958.Reconstructed.1080p.BluRay.REMUX.AVC.FLAC2.0-CALiGARi.DUAL-wastaken.mkv", "bw", 6),
    ("Gojira", "/media/Backup HD/Filmes/Gojira (1954)/Gojira.1954.1080p.BluRay.REMUX.AVC.FLAC.1.0-Vim.mkv", "bw", 6),
    ("Black God White Devil", "/media/Backup HD/Filmes/Black God White Devil (1964)/Black.God.White.Devil.1964.Criterion.1080p.BluRay.REMUX.AVC.FLAC.1.0-W32.mkv", "bw", 6),
    ("M (1931)", "/media/SSD/Filmes/M, o Vampiro de Dusseldorf (1931) 1080p Bluray/M.1931.1080p.BluRay.x264-LCHD.mkv", "bw", 5),
    ("Throne of Blood", "/media/SSD/Filmes/Trono Manchado de Sangue [Throne of Blood - Kumonosu-jô].1957.1080p/Trono Manchado de Sangue [Throne of Blood - Kumonosu-jô].1957.1080p.bluray.x264.mkv", "bw", 5),
    ("In the Mouth of Madness", "/media/SSD/Filmes/A Beira da Loucura.1994.1080p.BluRay.X264-AMIABLE.Dual.Tontom.mkv", "color", 6),
    ("eXistenZ", "/media/SSD/Filmes/eXistenZ.1999.1080p.Bluray.DTS.x264-NTb.DUAL-C76.mkv", "color", 6),
    ("Carlito's Way", "/media/SSD/Filmes/O Pagamento Final/O.Pagamento.Final.1993.BluRay.1080p.x264.DUAL-FG4LL4RD0.mkv", "color", 6),
    ("Prince of Darkness", "/media/SSD/Filmes/Prince.of.Darkness.1987.REMASTERED.1080p.BluRay.X264-AMIABLE[rarbg]/Prince.of.Darkness.1987.REMASTERED.1080p.BluRay.X264-AMIABLE.mkv", "color", 6),
    ("The Fly", "/media/SSD/Filmes/The.Fly.1986.1080p.BluRay.x265.hevc.10bit.AAC.5.1.commentary-HeVK/The.Fly.1986.1080p.BluRay.x265.hevc.10bit.AAC.5.1.commentary-HeVK.mkv", "color", 6),
    ("Videodrome", "/media/SSD/Filmes/Videodrome (1983) (1080p BluRay x265 HEVC 10bit AAC 1.0 Silence)/Videodrome (1983) (1080p BluRay x265 Silence).mkv", "color", 6),
    ("Jacob's Ladder", "/media/SSD/Filmes/Jacobs.Ladder.1990.1080p.BluRay.x265.HEVC.EAC3-SARTRE/Jacobs.Ladder.1990.1080p.BluRay.x265.HEVC.EAC3-SARTRE.mkv", "color", 5),
    ("Lisa and the Devil", "/media/SSD/Filmes/Lisa.and.the.Devil.1974.1080p.BluRay.x265/Lisa.and.the.Devil.1974.1080p.BluRay.x265.mp4", "color", 5),
    ("Dekalog 01", "/media/SSD/Séries/Dekalog (1989)/Season 01/Dekalog S01E01.mp4", "color", 4),
    ("Dekalog 05", "/media/SSD/Séries/Dekalog (1989)/Season 01/Dekalog S01E05.mp4", "color", 4),
    ("Dekalog 06", "/media/SSD/Séries/Dekalog (1989)/Season 01/Dekalog S01E06.mp4", "color", 4),
]

VAL_FILMS = [
    ("Double Indemnity", "/media/Backup HD/Filmes/Double Indemnity (1944)/Double.Indemnity.1944.REMASTERED.70th.Anniversary.Limited.Edition.1080p.BluRay.REMUX.AVC.DTS-HD.MA.2.0-BJ.mkv", "bw", 4),
    ("Dragonslayer", "/media/SSD/Filmes/Dragonslayer.1981.1080p.BluRay.Remux.AVC.TrueHD.7.1.Atmos-oldtime.Dual-CM.mkv", "color", 4),
    ("Amantes Eternos", "/media/Backup HD/Filmes/Amantes Eternos (2013)/Amantes.Eternos.2013.1080p.BluRay.DTS.x264-Ivandro.DUAL-N3G4N.mkv", "color", 4),
    ("Shaun of the Dead", "/media/SSD/Filmes/Shaun.of.the.Dead.2004.1080p.BluRay.DTS.x264-Dual-ByJames.mkv", "color", 4),
]


def is_held_out(path: str | Path) -> bool:
    low = str(path).lower()
    return any(tok in low for tok in HELD_OUT_TOKENS)


def assert_split_clean() -> None:
    for label, path, _, _ in TRAIN_FILMS:
        if is_held_out(label) or is_held_out(path):
            raise ValueError(f"held-out film leaked into TRAIN_FILMS: {label} ({path})")


def stream_info(path: str) -> dict:
    out = subprocess.run(
        [
            FFPROBE, "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate,pix_fmt,color_transfer:format=duration",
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
        "transfer": s.get("color_transfer", ""),
        "duration": float(data["format"]["duration"]),
    }


def _slug(label: str) -> str:
    return "".join(ch.lower() if ch.isalnum() else "_" for ch in label).strip("_")


def _run_job(job: dict) -> dict:
    if job["split"] == "train" and is_held_out(job["src"]):
        raise ValueError(f"held-out film refused in train job: {job['src']}")
    return degrade.process_clip(
        job["clip_id"],
        job["src"],
        job["start"],
        job["frames"],
        job["w"],
        job["h"],
        job["fps"],
        job["out_root"],
        job["seed"],
        per_frame=4,
        max_tiles=80,
        bit_depth=job["bit_depth"],
        only="1x",
        include_mpeg2=True,
        temporal_pairs=True,
    )


def dry_run() -> int:
    assert_split_clean()
    missing = []
    for split, entries in (("train", TRAIN_FILMS), ("val", VAL_FILMS)):
        print(f"=== {split} ({len(entries)} sources) ===")
        for label, path, kind, clips in entries:
            exists = Path(path).is_file()
            print(f"  [{'OK' if exists else 'MISSING'}] {label} ({kind}, {clips} clips): {path}")
            if not exists:
                missing.append((split, label, path))
    if missing:
        print(f"ERROR: {len(missing)} missing source(s)", file=sys.stderr)
        return 1
    print(f"dry-run ok: {len(TRAIN_FILMS)} train + {len(VAL_FILMS)} val sources, 0 held-out leaks")
    return 0


def build(workers: int) -> int:
    assert_split_clean()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    for split, entries, out_root in (("train", TRAIN_FILMS, TRAIN_DIR), ("val", VAL_FILMS, VAL_DIR)):
        for label, path, kind, clips in entries:
            if not Path(path).is_file():
                raise SystemExit(f"missing source: {path}")
            info = stream_info(path)
            if info["transfer"] in ("smpte2084", "arib-std-b67"):
                raise SystemExit(f"HDR source not allowed in SDR film dataset: {path}")
            num, den = (int(v) for v in info["fps"].split("/"))
            fps_val = num / max(den, 1)
            frames = max(12, int(round(fps_val * CLIP_SECONDS)))
            rng = random.Random(degrade.clip_seed("film", split, label))
            span = max(60.0, info["duration"] - 240.0)
            for idx in range(clips):
                start = 120.0 + span * ((idx + 0.5) / max(clips, 1)) + rng.uniform(-15.0, 15.0)
                start = max(60.0, min(start, info["duration"] - CLIP_SECONDS - 10.0))
                clip_id = f"{split}_{_slug(label)}_{idx:02d}"
                jobs.append({
                    "split": split,
                    "label": label,
                    "kind": kind,
                    "clip_id": clip_id,
                    "src": path,
                    "start": round(start, 3),
                    "frames": frames,
                    "w": info["width"],
                    "h": info["height"],
                    "fps": info["fps"],
                    "bit_depth": info["bit_depth"],
                    "out_root": str(out_root),
                    "seed": degrade.clip_seed(clip_id, path, round(start, 3)),
                })

    ctx = mp.get_context("spawn")
    with ctx.Pool(max(1, workers)) as pool:
        records = list(pool.map(_run_job, jobs))
    manifest = {
        "schema": 1,
        "held_out_tokens": list(HELD_OUT_TOKENS),
        "train_clips": [r for r in records if r["clip"].startswith("train_")],
        "val_clips": [r for r in records if r["clip"].startswith("val_")],
    }
    MANIFEST.write_text(json.dumps(manifest, indent=1))
    kept = sum(1 for r in records if r.get("tiles"))
    print(f"wrote {MANIFEST}: {kept}/{len(records)} clips accepted")
    return 0 if kept > 0 else 1


def verify_manifest() -> int:
    assert_split_clean()
    if not MANIFEST.is_file():
        print(f"manifest missing: {MANIFEST}", file=sys.stderr)
        return 1
    data = json.loads(MANIFEST.read_text())
    for rec in data.get("train_clips", []):
        if is_held_out(rec.get("source", "")):
            print(f"held-out leak in manifest: {rec['source']}", file=sys.stderr)
            return 1
    for split, key, folder in (("train", "train_clips", TRAIN_DIR), ("val", "val_clips", VAL_DIR)):
        total = 0
        for rec in data.get(key, []):
            for name in rec.get("tiles", []):
                if not (folder / "hr" / name).is_file() or not (folder / "lq1x" / name).is_file():
                    print(f"missing {split} tile: {name}", file=sys.stderr)
                    return 1
                total += 1
        print(f"{split}: {total} verified pairs")
    return 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--verify-manifest", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args(argv)
    if args.dry_run:
        return dry_run()
    if args.verify_manifest:
        return verify_manifest()
    return build(args.workers)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
