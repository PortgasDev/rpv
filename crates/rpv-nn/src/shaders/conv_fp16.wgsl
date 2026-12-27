// Non-cooperative FP16 convolution matching pack_fp16_conv_coop layout and emit_conv_fp16 bindings.
// Uses only standard WGSL pack2x16float/unpack2x16float (SPIR-V 1.6, no shader_float16 or coop matrix).

struct P {
    w: u32,
    h: u32,
    w_off: u32,
    m_off: u32,
    b_off: u32,
    out_scale: f32,
    c0: u32,
    c0s: u32,
    c1: u32,
    c1s: u32,
    ow: u32,
    oh: u32,
    in_scale: f32,
    cin_eff: u32,
    cout: u32,
    k: u32,
    stride: u32,
    epi: u32,
    io_flags: u32,
}

@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> pdst: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> wts: array<u32>;

var<immediate> p: P;

// Max input tile for tile_w=16, tile_h=4, stride=2, k=3 is 33 x 9 = 297 px * 8 u32 (16 f16) = 2376 u32.
var<workgroup> smem_a: array<u32, 2376>;
// One kc chunk (16 cin = 8 u32) x one tap x one nt chunk (16 cout) = 128 u32.
var<workgroup> wt: array<u32, 128>;

@compute @workgroup_size(4, 16, 1)
fn main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let lx = lid.x;
    let ly = lid.y;
    let li = ly * 4u + lx;
    let oy_loc = ly & 3u;
    let oc_grp = ly >> 2u;

    let ox_base = wg.x * 16u;
    let oy_base = wg.y * 4u;
    let nt = wg.z;

    let k = p.k;
    let stride = p.stride;
    let pad = k / 2u;
    let taps = k * k;
    let k_chunks = p.cin_eff / 16u;
    let n_tiles = (p.cout + 15u) / 16u;
    let oq = (p.cout + 3u) / 4u;
    let src_words_per_px = p.cin_eff / 2u;

    let in_w = 15u * stride + k;
    let in_h = 3u * stride + k;
    let in_words = in_w * in_h * 8u;
    let ix_origin = i32(ox_base * stride) - i32(pad);
    let iy_origin = i32(oy_base * stride) - i32(pad);

    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);

    for (var kc = 0u; kc < k_chunks; kc++) {
        let kc_word_off = kc * 8u;
        for (var i = li; i < in_words; i += 64u) {
            let wl = i & 7u;
            let pix = i >> 3u;
            let px_x = pix % in_w;
            let px_y = pix / in_w;
            let gx = ix_origin + i32(px_x);
            let gy = iy_origin + i32(px_y);
            var val = 0u;
            if (gx >= 0 && gx < i32(p.w) && gy >= 0 && gy < i32(p.h)) {
                val = src[(u32(gy) * p.w + u32(gx)) * src_words_per_px + kc_word_off + wl];
            }
            smem_a[i] = val;
        }
        workgroupBarrier();

        let kc_tap_base = kc * taps;
        for (var tap = 0u; tap < taps; tap++) {
            let wt_base = p.w_off + (((kc_tap_base + tap) * n_tiles + nt) * 16u) * 8u;
            for (var i = li; i < 128u; i += 64u) {
                wt[i] = wts[wt_base + i];
            }
            workgroupBarrier();

            let ky = tap / k;
            let kx = tap % k;
            let in_y = oy_loc * stride + ky;
            let row_base = in_y * in_w;
            let a_base0 = (row_base + (lx * 4u + 0u) * stride + kx) * 8u;
            let a_base1 = (row_base + (lx * 4u + 1u) * stride + kx) * 8u;
            let a_base2 = (row_base + (lx * 4u + 2u) * stride + kx) * 8u;
            let a_base3 = (row_base + (lx * 4u + 3u) * stride + kx) * 8u;
            let ol_base = oc_grp * 4u;

            for (var wl = 0u; wl < 8u; wl++) {
                let a0 = unpack2x16float(smem_a[a_base0 + wl]);
                let a1 = unpack2x16float(smem_a[a_base1 + wl]);
                let a2 = unpack2x16float(smem_a[a_base2 + wl]);
                let a3 = unpack2x16float(smem_a[a_base3 + wl]);

                let w0 = unpack2x16float(wt[(ol_base + 0u) * 8u + wl]);
                let w1 = unpack2x16float(wt[(ol_base + 1u) * 8u + wl]);
                let w2 = unpack2x16float(wt[(ol_base + 2u) * 8u + wl]);
                let w3 = unpack2x16float(wt[(ol_base + 3u) * 8u + wl]);

                acc0.x = fma(a0.x, w0.x, fma(a0.y, w0.y, acc0.x));
                acc0.y = fma(a0.x, w1.x, fma(a0.y, w1.y, acc0.y));
                acc0.z = fma(a0.x, w2.x, fma(a0.y, w2.y, acc0.z));
                acc0.w = fma(a0.x, w3.x, fma(a0.y, w3.y, acc0.w));

                acc1.x = fma(a1.x, w0.x, fma(a1.y, w0.y, acc1.x));
                acc1.y = fma(a1.x, w1.x, fma(a1.y, w1.y, acc1.y));
                acc1.z = fma(a1.x, w2.x, fma(a1.y, w2.y, acc1.z));
                acc1.w = fma(a1.x, w3.x, fma(a1.y, w3.y, acc1.w));

                acc2.x = fma(a2.x, w0.x, fma(a2.y, w0.y, acc2.x));
                acc2.y = fma(a2.x, w1.x, fma(a2.y, w1.y, acc2.y));
                acc2.z = fma(a2.x, w2.x, fma(a2.y, w2.y, acc2.z));
                acc2.w = fma(a2.x, w3.x, fma(a2.y, w3.y, acc2.w));

                acc3.x = fma(a3.x, w0.x, fma(a3.y, w0.y, acc3.x));
                acc3.y = fma(a3.x, w1.x, fma(a3.y, w1.y, acc3.y));
                acc3.z = fma(a3.x, w2.x, fma(a3.y, w2.y, acc3.z));
                acc3.w = fma(a3.x, w3.x, fma(a3.y, w3.y, acc3.w));
            }
            workgroupBarrier();
        }
    }

    let o_quad = nt * 4u + oc_grp;
    let oy = oy_base + oy_loc;
    if (oy >= p.oh || o_quad >= oq) {
        return;
    }

    let b_idx = p.b_off + o_quad * 4u;
    let bias = vec4<f32>(
        bitcast<f32>(wts[b_idx + 0u]),
        bitcast<f32>(wts[b_idx + 1u]),
        bitcast<f32>(wts[b_idx + 2u]),
        bitcast<f32>(wts[b_idx + 3u]),
    );
    let slope = bitcast<f32>(p.c0);
    let write_f = (p.io_flags & 1u) != 0u;
    let write_p = (p.io_flags & 2u) != 0u;
    let accs = array<vec4<f32>, 4>(acc0, acc1, acc2, acc3);

    for (var m = 0u; m < 4u; m++) {
        let ox = ox_base + lx * 4u + m;
        if (ox >= p.ow) {
            continue;
        }
        let o_idx = (oy * p.ow + ox) * oq + o_quad;
        var y = accs[m] + bias;
        if (p.epi == 1u) {
            y = select(y * slope, y, y > vec4<f32>(0.0));
        } else if (p.epi == 2u) {
            let s_idx = o_idx * 2u;
            let skip = vec4<f32>(unpack2x16float(src[s_idx]), unpack2x16float(src[s_idx + 1u]));
            let z = y + skip;
            y = select(z * slope, z, z > vec4<f32>(0.0));
        }
        if (write_f) {
            dst[o_idx] = y;
        }
        if (write_p) {
            let yc = clamp(y, vec4<f32>(-65504.0), vec4<f32>(65504.0));
            pdst[o_idx] = vec2<u32>(pack2x16float(yc.xy), pack2x16float(yc.zw));
        }
    }
}
