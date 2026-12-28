"""Two-gate blind vote harness comparing rpv-restore1x-film-v1 against the degraded source.

    vote_film.py build --model MODEL.rpvnn --out DIR [--seed 2026]

Gate 1 (line/detail): side-by-side 3x pixel-exact crops (NEAREST), 2 versions (A vs B) per row.
Gate 2 (whole-picture): blind 2560x1440 full frames across 6 held-out film scenes (4 compressed
plus 2 lightly compressed to check native grain preservation), plus 2 swapped repeat rows (14 total).
Answer key is written only to DIR/key.json (outside HTML).
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import degrade  # noqa: E402
import eval as lab_eval  # noqa: E402
import gates  # noqa: E402
import medida480  # noqa: E402
import prep_film  # noqa: E402
import rpvnn  # noqa: E402
import vote_v3  # noqa: E402

CROP_SIZE = vote_v3.CROP_SIZE
CROP_ZOOM = vote_v3.CROP_ZOOM
CLIP_FRAMES = 6
PICK_FRAME = 2

# (scene_id, index in prep_film.VAL_FILMS, start_s, label, recipe)
SCENE_SPECS = (
    ("film_01", 0, 620.0, "1080p · comprimido", {"codec": "x264", "twice": False, "crf": [26], "codec2": None}),
    ("film_02", 1, 640.0, "1080p · comprimido", {"codec": "x264", "twice": False, "crf": [28], "codec2": None}),
    ("film_03", 2, 660.0, "1080p · comprimido", {"codec": "mpeg2", "twice": False, "crf": [9], "codec2": None}),
    ("film_04", 3, 680.0, "1080p · comprimido", {"codec": "mpeg2", "twice": False, "crf": [9], "codec2": None}),
    ("film_05", 0, 1200.0, "1080p · grão leve", {"codec": "x264", "twice": False, "crf": [19], "codec2": None}),
    ("film_06", 2, 1200.0, "1080p · grão leve", {"codec": "x264", "twice": False, "crf": [19], "codec2": None}),
)


def build_vote_pack_from_frames(
    scenes: list[dict],
    out_dir: Path,
    seed: int = 2026,
) -> dict:
    """Build blind 2-gate vote HTML + external key.json from pre-rendered 1440p RGB frames.

    Each item in `scenes` must contain: id, res_class, source (H,W,3 uint8), film_v1 (H,W,3 uint8).
    """
    out = Path(out_dir)
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    html_rows: list[dict] = []
    answer_key: dict[str, dict] = {}
    row_num = 1

    def add_pair(
        gate: str,
        res_class: str,
        scene_id: str,
        path_source: str,
        path_cand: str,
        is_repeat: bool = False,
        swap_from: str | None = None,
    ) -> tuple[str, str]:
        nonlocal row_num
        rid = f"r{row_num:02d}"
        row_num += 1
        if swap_from is not None:
            left_is_cand = swap_from != "film_v1"
        else:
            left_is_cand = bool(rng.randint(0, 1))
        mapping = {"A": "film_v1", "B": "source"} if left_is_cand else {"A": "source", "B": "film_v1"}
        images = {"A": path_cand, "B": path_source} if left_is_cand else {"A": path_source, "B": path_cand}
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
        src_rgb = np.asarray(scene["source"], dtype=np.uint8)
        cand_rgb = np.asarray(scene["film_v1"], dtype=np.uint8)
        box = vote_v3.pick_detail_box(src_rgb, size=CROP_SIZE)
        # Keep filenames position-randomized per scene so URLs never expose which image is the candidate.
        flip = bool(rng.randint(0, 1))
        c_src_rel = f"images/{sid}_c{'1' if flip else '0'}_3x.png"
        c_cand_rel = f"images/{sid}_c{'0' if flip else '1'}_3x.png"
        vote_v3.save_crop_3x(src_rgb, box, out / c_src_rel, zoom=CROP_ZOOM)
        vote_v3.save_crop_3x(cand_rgb, box, out / c_cand_rel, zoom=CROP_ZOOM)
        add_pair("line_detail_3x", res_class, sid, c_src_rel, c_cand_rel)

        f_src_rel = f"images/{sid}_f{'1' if flip else '0'}_1440p.png"
        f_cand_rel = f"images/{sid}_f{'0' if flip else '1'}_1440p.png"
        Image.fromarray(src_rgb).save(out / f_src_rel)
        Image.fromarray(cand_rgb).save(out / f_cand_rel)
        _, first_a = add_pair("whole_picture_1440p", res_class, sid, f_src_rel, f_cand_rel)
        gate2_refs.append((res_class, sid, f_src_rel, f_cand_rel, first_a))

    # Pick 2 deterministic swapped repeat rows (one compressed, one light-grain when available).
    repeat_picks = []
    if len(gate2_refs) >= 2:
        repeat_picks = [gate2_refs[0], gate2_refs[-1]]
    elif len(gate2_refs) == 1:
        repeat_picks = [gate2_refs[0]]
    for res_class, sid, f_src_rel, f_cand_rel, first_a in repeat_picks:
        add_pair("whole_picture_1440p", res_class, sid, f_src_rel, f_cand_rel, is_repeat=True, swap_from=first_a)

    (out / "index.html").write_text(vote_v3.render_html(html_rows, title="Comparação cega 2-gates — Filme 1×", vote_id="voto-filme-1x"))
    key_doc = {"schema": "rpv-blind-vote-film1x/v1", "seed": seed, "rows": answer_key}
    (out / "key.json").write_text(json.dumps(key_doc, indent=2) + "\n")
    return {"out_dir": str(out), "rows": len(html_rows), "repeats": len(repeat_picks)}


def _render_1x_1440p(ycc: np.ndarray, size: tuple[int, int], seed: int) -> np.ndarray:
    rgb = lab_eval.ycc_to_rgb(ycc)
    return medida480.canvas(rgb, size, "1/1", seed)


def _decode_degraded_ycc(path: str, start: float, recipe: dict) -> tuple[np.ndarray, tuple[int, int]]:
    info = prep_film.stream_info(path)
    w, h = info["width"], info["height"]
    safe_start = max(60.0, min(start, info["duration"] - 10.0))
    frames = degrade.read_clip(path, safe_start, CLIP_FRAMES, w, h, info["fps"], bit_depth=info["bit_depth"])
    dec, dw, dh = degrade.encode_decode(frames, w, h, info["fps"], recipe)
    pick = min(PICK_FRAME, len(dec) - 1)
    return degrade.ycc444(dec[pick], dw, dh), (dw, dh)


def build_from_model(model_path: Path, out_dir: Path, seed: int = 2026) -> dict:
    model = rpvnn.read(model_path)
    if model.header.get("scale") != 1:
        raise SystemExit(f"vote_film requires a 1x model, got scale {model.header.get('scale')}")
    apply = gates.tiled(lab_eval.net_method(model, "cpu", model.header["int8"]), tile=640, margin=24, scale=1)
    rendered: list[dict] = []
    for idx, (sid, film_idx, start_s, label, recipe) in enumerate(SCENE_SPECS):
        _, src_path, _, _ = prep_film.VAL_FILMS[film_idx]
        if not Path(src_path).is_file():
            continue
        lq_ycc, size = _decode_degraded_ycc(src_path, start_s, recipe)
        out_ycc = apply(np.ascontiguousarray(lq_ycc))
        s = seed + idx
        rendered.append({
            "id": sid,
            "res_class": label,
            "source": _render_1x_1440p(lq_ycc, size, s),
            "film_v1": _render_1x_1440p(out_ycc, size, s),
        })
    if not rendered:
        raise SystemExit("no held-out film scenes available on disk")
    return build_vote_pack_from_frames(rendered, out_dir, seed=seed)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--model", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args(argv)
    info = build_from_model(args.model, args.out, seed=args.seed)
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
