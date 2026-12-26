// GPU BWDIF deinterlacing (3-field spatial-temporal bob) and moving-comb metric.
// Output words hold exact native codes: 4 px/word for 8-bit R8_UNORM, 2 px/word for 10/12-bit R16_UNORM.

struct DeintParams {
    width: u32,
    height: u32,
    crop_x: u32,
    crop_y: u32,
    depth: u32,
    channel: u32,
    top_shift: u32,
    parity: u32,
    is_first_field: u32,
    temporal_flags: u32,
    out_offset_words: u32,
    out_row_words: u32,
}

var<immediate> p: DeintParams;

@group(0) @binding(0) var prev_tex: texture_2d<f32>;
@group(0) @binding(1) var cur_tex: texture_2d<f32>;
@group(0) @binding(2) var next_tex: texture_2d<f32>;
@group(0) @binding(3) var<storage, read_write> out_words: array<u32>;
@group(0) @binding(4) var<storage, read_write> comb_out: array<atomic<u32>>;

var<workgroup> wg_combed: atomic<u32>;

fn code_mult() -> f32 {
    return select(65535.0, 255.0, p.depth == 8u);
}

fn code_div() -> f32 {
    return select(1.0, 64.0, p.top_shift != 0u);
}

fn code_max() -> f32 {
    return f32((1u << p.depth) - 1u);
}

fn code_scale() -> f32 {
    return f32(1u << (p.depth - 8u));
}

fn clamp_coord(x: i32, y: i32) -> vec2<i32> {
    let cx = clamp(x, 0, i32(p.width) - 1) + i32(p.crop_x);
    let cy = clamp(y, 0, i32(p.height) - 1) + i32(p.crop_y);
    return vec2<i32>(cx, cy);
}

fn load_prev(x: i32, y: i32) -> f32 {
    let raw = textureLoad(prev_tex, clamp_coord(x, y), 0);
    let v = select(raw.r, raw.g, p.channel == 2u);
    return round(v * code_mult()) / code_div();
}

fn load_cur(x: i32, y: i32) -> f32 {
    let raw = textureLoad(cur_tex, clamp_coord(x, y), 0);
    let v = select(raw.r, raw.g, p.channel == 2u);
    return round(v * code_mult()) / code_div();
}

fn load_next(x: i32, y: i32) -> f32 {
    let raw = textureLoad(next_tex, clamp_coord(x, y), 0);
    let v = select(raw.r, raw.g, p.channel == 2u);
    return round(v * code_mult()) / code_div();
}

fn bwdif_sample(x: i32, y: i32) -> f32 {
    let kept = load_cur(x, y);
    if (u32(y) & 1u) == (p.parity & 1u) {
        return kept;
    }

    let c = load_cur(x, y - 1);
    let e = load_cur(x, y + 1);
    let a = load_cur(x, y - 3);
    let g = load_cur(x, y + 3);
    let scale = code_scale();

    // 4-tap vertical cubic baseline.
    let cubic = 0.5625 * (c + e) - 0.0625 * (a + g);

    // 5-angle ELA with slight bias toward vertical (dx = 0) on flat/noisy areas.
    var best_diff = 1e20;
    var best_dx = 0;
    for (var dx = -2; dx <= 2; dx = dx + 1) {
        let d0 = abs(load_cur(x + dx, y - 1) - load_cur(x - dx, y + 1));
        let d1 = abs(load_cur(x + dx - 1, y - 1) - load_cur(x - dx - 1, y + 1));
        let d2 = abs(load_cur(x + dx + 1, y - 1) - load_cur(x - dx + 1, y + 1));
        let bias = f32(abs(dx)) * 2.0 * scale;
        let score = d0 + d1 + d2 + bias;
        if score < best_diff {
            best_diff = score;
            best_dx = dx;
        }
    }
    var spatial = cubic;
    if best_dx != 0 {
        spatial = 0.5 * (load_cur(x + best_dx, y - 1) + load_cur(x - best_dx, y + 1));
    }
    spatial = clamp(spatial, 0.0, code_max());

    let has_prev = (p.temporal_flags & 1u) != 0u;
    let has_next = (p.temporal_flags & 2u) != 0u;
    let first = p.is_first_field != 0u;
    let use_temporal = select(has_next, has_prev, first);
    if !use_temporal {
        return spatial;
    }

    // First field uses (prev, cur) around current field's timestamp;
    // second field uses (cur, next).
    var m_other = 0.0;
    var u_other = 0.0;
    var d_other = 0.0;
    if first {
        m_other = load_prev(x, y);
        u_other = load_prev(x, y - 1);
        d_other = load_prev(x, y + 1);
    } else {
        m_other = load_next(x, y);
        u_other = load_next(x, y - 1);
        d_other = load_next(x, y + 1);
    }

    let d = 0.5 * (kept + m_other);
    let b = 0.5 * (c + u_other);
    let f = 0.5 * (e + d_other);
    let tdiff0 = abs(kept - m_other) * 0.5;
    let tdiff1 = (abs(c - u_other) + abs(e - d_other)) * 0.5;
    var diff = max(tdiff0, tdiff1);

    // If both neighbors are present, include the second-order check across the triplet.
    if has_prev && has_next {
        let m_prev = load_prev(x, y);
        let m_next = load_next(x, y);
        let tdiff2 = abs(m_prev - m_next) * 0.5;
        diff = max(diff, tdiff2 * 0.5);
    }

    let hi = max(max(d - e, d - c), min(b - c, f - e));
    let lo = min(min(d - e, d - c), max(b - c, f - e));
    diff = max(max(diff, lo), -hi);

    return clamp(spatial, d - diff, d + diff);
}

@compute @workgroup_size(8, 8)
fn bwdif(@builtin(global_invocation_id) gid: vec3<u32>) {
    let word_x = gid.x;
    let y = gid.y;
    if word_x >= p.out_row_words || y >= p.height {
        return;
    }
    let is_8 = p.depth == 8u;
    let px_per_word = select(2u, 4u, is_8);
    let shift_step = select(16u, 8u, is_8);
    let max_u = (1u << p.depth) - 1u;
    var packed = 0u;
    for (var k = 0u; k < px_per_word; k = k + 1u) {
        let x = word_x * px_per_word + k;
        if x < p.width {
            let v = u32(clamp(round(bwdif_sample(i32(x), i32(y))), 0.0, f32(max_u)));
            packed |= (v << (k * shift_step));
        }
    }
    out_words[p.out_offset_words + y * p.out_row_words + word_x] = packed;
}

@compute @workgroup_size(8, 8)
fn comb_metric(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    if lid.x == 0u && lid.y == 0u {
        atomicStore(&wg_combed, 0u);
    }
    workgroupBarrier();

    let tile_x = wid.x * 16u;
    let tile_y = wid.y * 16u;
    let scale = code_scale();
    let has_prev = (p.temporal_flags & 1u) != 0u;
    let d_thresh = 20.0 * scale;
    let bias = 16.0 * scale;
    let t_thresh = 10.0 * scale;

    var local_count = 0u;
    for (var oy = 0u; oy < 2u; oy = oy + 1u) {
        for (var ox = 0u; ox < 2u; ox = ox + 1u) {
            let x = tile_x + lid.x * 2u + ox;
            let y = tile_y + lid.y * 2u + oy;
            if x < p.width && y > 0u && y + 1u < p.height {
                let ix = i32(x);
                let iy = i32(y);
                let up = load_cur(ix, iy - 1);
                let mid = load_cur(ix, iy);
                let dn = load_cur(ix, iy + 1);
                let d1 = mid - up;
                let d2 = mid - dn;
                let same_sign = (d1 > d_thresh && d2 > d_thresh) || (d1 < -d_thresh && d2 < -d_thresh);
                if same_sign {
                    let cross = abs(d1) + abs(d2);
                    let same = abs(up - dn);
                    if cross * 2.0 > same + bias {
                        if !has_prev || abs(mid - load_prev(ix, iy)) >= t_thresh {
                            local_count = local_count + 1u;
                        }
                    }
                }
            }
        }
    }

    if local_count > 0u {
        atomicAdd(&wg_combed, local_count);
    }
    workgroupBarrier();

    if lid.x == 0u && lid.y == 0u {
        let tile_pixels = atomicLoad(&wg_combed);
        atomicAdd(&comb_out[1], 1u);
        atomicAdd(&comb_out[2], tile_pixels);
        if tile_pixels >= 12u {
            atomicAdd(&comb_out[0], 1u);
        }
    }
}
