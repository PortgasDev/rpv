"""Two-gate blind vote harness comparing rpv-restore2x-anime-v3 against v2 (no AnimeJaNai required).

    vote_v3.py build --v3 MODEL.rpvnn [--v2 V2.rpvnn] --out DIR [--seed 2026]

Gate 1 (line/detail): side-by-side 3x pixel-exact crops (NEAREST), 2 versions (A vs B) per row.
Gate 2 (whole-picture): blind 2560x1440 full frames in both 480p and 720p classes, plus 2 swapped
repeat rows for consistency checking. Answer key is written only to DIR/key.json (outside HTML).
"""
import argparse
import html
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
import eval as lab_eval  # noqa: E402
import medida480  # noqa: E402
import rpvnn  # noqa: E402

DEFAULT_V2 = ROOT / "packaging/models/rpv-restore2x-anime-v2.rpvnn"
SCENES_720 = (
    ("s720_01", "/media/SSD/Animes/Bokurano/Bokurano 18 - Realidade.mkv", 520.5, (1280, 720), "1/1"),
    ("s720_02", "/run/media/pedro/LaCIE NTFS/Animes/[Shinkai] Arslan Senki/[Shinkai] Arslan Senki - 01 [BD 1080p].mkv", 739.6, (1280, 720), "1/1"),
)
CROP_SIZE = 160
CROP_ZOOM = 3


def pick_detail_box(rgb: np.ndarray, size: int = CROP_SIZE) -> tuple[int, int, int, int]:
    """Choose the highest-edge crop of `size x size` inside `rgb`."""
    h, w = rgb.shape[:2]
    s = min(size, h, w)
    luma = rgb.astype(np.float32).mean(axis=2)
    gx = np.abs(np.diff(luma, axis=1, prepend=luma[:, :1]))
    gy = np.abs(np.diff(luma, axis=0, prepend=luma[:1, :]))
    edge = gx + gy
    best_score, best_xy = -1.0, (0, 0)
    step = max(1, s // 4)
    for y in range(0, h - s + 1, step):
        for x in range(0, w - s + 1, step):
            score = float(edge[y:y + s, x:x + s].mean())
            if score > best_score:
                best_score, best_xy = score, (x, y)
    x0, y0 = best_xy
    return x0, y0, x0 + s, y0 + s


def save_crop_3x(rgb: np.ndarray, box: tuple[int, int, int, int], path: Path, zoom: int = CROP_ZOOM) -> tuple[int, int]:
    x0, y0, x1, y1 = box
    crop = Image.fromarray(rgb[y0:y1, x0:x1])
    scaled = crop.resize((crop.width * zoom, crop.height * zoom), Image.Resampling.NEAREST)
    path.parent.mkdir(parents=True, exist_ok=True)
    scaled.save(path)
    return scaled.size


def render_html(rows: list[dict], title: str = "Comparação cega 2-gates") -> str:
    parts = [
        "<!doctype html>",
        "<html lang='pt-BR'>",
        "<head>",
        "<meta charset='utf-8'>",
        f"<title>{html.escape(title)}</title>",
        "<style>",
        "body{margin:0;padding:24px;background:#111113;color:#f1f1f3;font:15px/1.45 system-ui,sans-serif;}",
        "h1{margin:0 0 6px;font-size:22px;font-weight:600;}",
        "p.lead{margin:0 0 24px;color:#b8b8c2;}",
        "h2{margin:28px 0 12px;font-size:17px;font-weight:600;border-bottom:1px solid #2b2b33;padding-bottom:6px;}",
        ".row{margin:0 0 24px;padding:12px;background:#18181c;border:1px solid #2b2b33;border-radius:8px;}",
        ".row-title{margin:0 0 8px;font-size:13px;color:#b8b8c2;}",
        ".pair{display:grid;grid-template-columns:1fr 1fr;gap:12px;width:100%;}",
        "figure{margin:0;}",
        "figcaption{margin:0 0 6px;font-size:12px;color:#d6d6de;font-weight:600;}",
        "img{display:block;width:100%;height:auto;border:1px solid #2e2e38;image-rendering:pixelated;}",
        ".full img{image-rendering:auto;}",
        "</style>",
        "</head>",
        "<body>",
        f"<h1>{html.escape(title)}</h1>",
        "<p class='lead'>Escolha A ou B em cada linha antes de abrir o gabarito.</p>",
    ]
    for gate, heading, cls in (
        ("line_detail_3x", "Portão 1 — Traço e detalhe (3×)", "crop"),
        ("whole_picture_1440p", "Portão 2 — Quadro inteiro (2560×1440)", "full"),
    ):
        parts.append(f"<h2>{html.escape(heading)}</h2>")
        for row in rows:
            if row["gate"] != gate:
                continue
            rid = html.escape(row["row_id"])
            res_class = html.escape(row["res_class"])
            parts.append(f"<section class='row {cls}' data-row='{rid}'>")
            parts.append(f"<div class='row-title'>Linha {rid} · {res_class}</div>")
            parts.append("<div class='pair'>")
            for side in ("A", "B"):
                rel = html.escape(row["images"][side])
                parts.append(f"<figure><figcaption>{side}</figcaption><img src='{rel}' alt='{rid} {side}'></figure>")
            parts.append("</div></section>")
    parts.append("</body></html>\n")
    return "\n".join(parts)


def build_vote_pack_from_frames(
    scenes: list[dict],
    out_dir: Path,
    seed: int = 2026,
) -> dict:
    """Build blind 2-gate vote HTML + external key.json from pre-rendered 1440p RGB frames.

    Each item in `scenes` must contain: id, res_class ('480p' | '720p'), v2 (H,W,3 uint8), v3 (H,W,3 uint8).
    """
    out = Path(out_dir)
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    html_rows: list[dict] = []
    answer_key: dict[str, dict] = {}
    row_num = 1

    def add_pair(gate: str, res_class: str, scene_id: str, path_v2: str, path_v3: str, is_repeat: bool = False, swap_from: str | None = None) -> tuple[str, str]:
        nonlocal row_num
        rid = f"r{row_num:02d}"
        row_num += 1
        if swap_from is not None:
            left_is_v3 = swap_from != "v3"
        else:
            left_is_v3 = bool(rng.randint(0, 1))
        mapping = {"A": "v3", "B": "v2"} if left_is_v3 else {"A": "v2", "B": "v3"}
        images = {"A": path_v3, "B": path_v2} if left_is_v3 else {"A": path_v2, "B": path_v3}
        html_rows.append({"row_id": rid, "gate": gate, "res_class": res_class, "images": images})
        answer_key[rid] = {
            "gate": gate,
            "scene_id": scene_id,
            "res_class": res_class,
            "A": mapping["A"],
            "B": mapping["B"],
            "repeat": is_repeat,
        }
        return rid, mapping["A"]

    gate2_refs: list[tuple[str, str, str, str, str]] = []
    for scene in scenes:
        sid = scene["id"]
        res_class = scene["res_class"]
        v2_rgb = np.asarray(scene["v2"], dtype=np.uint8)
        v3_rgb = np.asarray(scene["v3"], dtype=np.uint8)
        box = pick_detail_box(v2_rgb)
        c2_rel = f"images/{sid}_c2_3x.png"
        c3_rel = f"images/{sid}_c3_3x.png"
        save_crop_3x(v2_rgb, box, out / c2_rel)
        save_crop_3x(v3_rgb, box, out / c3_rel)
        add_pair("line_detail_3x", res_class, sid, c2_rel, c3_rel)

        f2_rel = f"images/{sid}_f2_1440p.png"
        f3_rel = f"images/{sid}_f3_1440p.png"
        Image.fromarray(v2_rgb).save(out / f2_rel)
        Image.fromarray(v3_rgb).save(out / f3_rel)
        _, first_a = add_pair("whole_picture_1440p", res_class, sid, f2_rel, f3_rel)
        gate2_refs.append((res_class, sid, f2_rel, f3_rel, first_a))

    # Add up to 2 deterministic swapped repeat rows on Gate 2.
    repeat_picks = gate2_refs[:2]
    for res_class, sid, f2_rel, f3_rel, first_a in repeat_picks:
        add_pair("whole_picture_1440p", res_class, sid, f2_rel, f3_rel, is_repeat=True, swap_from=first_a)

    (out / "index.html").write_text(render_html(html_rows))
    key_doc = {"schema": "rpv-blind-vote-v3/v1", "seed": seed, "rows": answer_key}
    (out / "key.json").write_text(json.dumps(key_doc, indent=2) + "\n")
    return {"out_dir": str(out), "rows": len(html_rows), "repeats": len(repeat_picks)}


def _render_model_1440p(apply_fn, ycc: np.ndarray, size: tuple[int, int], sar: str, seed: int) -> np.ndarray:
    up = apply_fn(np.ascontiguousarray(ycc))
    rgb = lab_eval.ycc_to_rgb(up)
    return medida480.canvas(rgb, size, sar, seed)


def build_from_models(v3_path: Path, v2_path: Path, out_dir: Path, seed: int = 2026) -> dict:
    m2, m3 = rpvnn.read(v2_path), rpvnn.read(v3_path)
    run2 = lab_eval.net_method(m2, "cpu", m2.header["int8"])
    run3 = lab_eval.net_method(m3, "cpu", m3.header["int8"])
    rendered: list[dict] = []
    for res_class, entries in (("480p", medida480.SCENES), ("720p", SCENES_720)):
        for idx, (sid, src, ts, size, sar) in enumerate(entries):
            if not Path(src).is_file():
                continue
            ycc = medida480.decode(src, ts, size)
            s = seed + idx + (100 if res_class == "720p" else 0)
            rendered.append({
                "id": sid,
                "res_class": res_class,
                "v2": _render_model_1440p(run2, ycc, size, sar, s),
                "v3": _render_model_1440p(run3, ycc, size, sar, s),
            })
    if not rendered:
        raise SystemExit("no real vote scenes available on disk")
    return build_vote_pack_from_frames(rendered, out_dir, seed=seed)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--v3", type=Path, required=True)
    b.add_argument("--v2", type=Path, default=DEFAULT_V2)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args(argv)
    info = build_from_models(args.v3, args.v2, args.out, seed=args.seed)
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
