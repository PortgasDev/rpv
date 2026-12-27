//! Step 4D GPU parity proofs for 4:2:2, 4:4:4, 12-bit restore stages, 12-bit Grain Guard,
//! 12-bit EDI edge stage, BlockQpMap cleanup, and 1x neural chroma round-trip.
use super::contour::unorm;
use super::*;
use rpv_image_vk::production::NeuralNet;

const FLOOR: [f64; 8] = [1.0, 1.4, 1.8, 2.2, 2.6, 3.0, 3.4, 3.8];

fn subsampled_planes(extent: [u32; 2], sub: [u8; 2], depth: u8) -> [Vec<f64>; 3] {
    let [w, h] = extent;
    let [cw, ch] = [w.div_ceil(1 << sub[0]), h.div_ceil(1 << sub[1])];
    let shift = f64::from(1_u32 << (depth - 8));
    let mut seed = 0x4220_4440_u32 ^ u32::from(depth) ^ (u32::from(sub[0]) << 8);
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (f64::from(seed >> 8) / 16_777_215.0 - 0.5) * 2.0
    };
    let mut luma = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            let block = 96.0 + 4.0 * f64::from(((x / 8) + (y / 8)) % 2);
            let base = if (23..=25).contains(&x) || (19..=21).contains(&y) {
                26.0
            } else {
                block
            };
            luma.push(((base + next()).clamp(0.0, 255.0) * shift).round());
        }
    }
    let mut cb = Vec::with_capacity((cw * ch) as usize);
    let mut cr = Vec::with_capacity((cw * ch) as usize);
    for y in 0..ch {
        for x in 0..cw {
            let bx = 120.0 + 6.0 * f64::from(((x / 4) + (y / 4)) % 2);
            let ramp = f64::from((x * 3 + y * 5) % 19);
            cb.push(((bx + ramp * 0.5 + next() * 0.5).clamp(0.0, 255.0) * shift).round());
            cr.push(((138.0 - ramp * 0.4 + next() * 0.5).clamp(0.0, 255.0) * shift).round());
        }
    }
    [luma, cb, cr]
}

fn pack_planar(planes: &[Vec<f64>; 3], depth: u8) -> Vec<u8> {
    let mut bytes = Vec::new();
    for plane in planes {
        for &v in plane {
            if depth == 8 {
                bytes.push(v.round().clamp(0.0, 255.0) as u8);
            } else {
                let max = (1_u32 << depth) - 1;
                bytes.extend_from_slice(
                    &(v.round().clamp(0.0, f64::from(max)) as u16).to_le_bytes(),
                );
            }
        }
    }
    bytes
}

fn planar_settings(extent: [u32; 2], sub: [u8; 2], depth: u8, deband: bool) -> Settings {
    let mut s = settings(extent, depth, deband);
    s.source.subsampling = sub;
    s.source.packing = Packing::Planar;
    s
}

#[allow(clippy::too_many_arguments)]
fn check_restored(
    packed: &[u32],
    refs: &[Vec<f64>; 3],
    extent: [u32; 2],
    sub: [u8; 2],
    depth: u8,
    chroma_reg: Option<usize>,
    tolerance: f64,
    label: &str,
) {
    let max = f64::from((1_u32 << depth) - 1);
    let [w, h] = extent;
    let [cw, ch] = [w.div_ceil(1 << sub[0]), h.div_ceil(1 << sub[1])];
    let row_words = w.div_ceil(2) as usize;
    let uv_offset = row_words * h as usize;
    let compact_words = uv_offset + (cw * ch) as usize;
    for (c, reference) in refs.iter().enumerate() {
        let reg = if c == 0 {
            0
        } else {
            let Some(r) = chroma_reg else { continue };
            r
        };
        let mut worst = 0.0_f64;
        for (i, &expected) in reference.iter().enumerate() {
            let (word, lane) = if c == 0 {
                (
                    (i / w as usize) * row_words + (i % w as usize) / 2,
                    (i % w as usize) % 2,
                )
            } else {
                (reg * compact_words + uv_offset + i, c - 1)
            };
            let actual = f64::from((packed[word] >> (16 * lane)) & 65535) / 65535.0 * max;
            let error = (actual - expected).abs() * 1023.0 / max;
            worst = worst.max(error);
            assert!(
                error <= tolerance,
                "{label} plane {c} px {i}: actual={actual:.4} expected={expected:.4} err={error:.5} > {tolerance}"
            );
        }
        println!("{label} plane {c}: worst {worst:.5} codes10");
    }
}

#[allow(clippy::too_many_arguments)]
fn run_with_block_qp(
    ctx: Arc<Device>,
    s: Settings,
    bytes: &[u8],
    seed: u64,
    cols: u32,
    rows: u32,
    codec: restore::level::Codec,
    step_q2: &[u8],
) -> Vec<u32> {
    let mut p = Pipeline::new(
        ctx.clone(),
        Plan::new(s.clone(), bytes.len() as u64).unwrap(),
        bytes.len() as u64,
    )
    .unwrap();
    unsafe { p.prepare(Input::Cpu(bytes), seed).unwrap() };
    p.set_block_qp(Some((cols, rows, codec, step_q2)));
    unsafe {
        p.prepare_frame(
            Input::Retained,
            seed,
            Some(restore::level::Quantizer::h26x(codec, 32)),
            0.0,
            false,
        )
        .unwrap();
    }
    let (_, size) = p.restored_buffer().unwrap();
    let compact = Buffer::new(ctx.clone(), size);
    submit(&ctx, |cb| unsafe {
        p.record_video(cb).unwrap();
        p.record_encode(cb).unwrap();
        ctx.device.cmd_copy_buffer(
            cb,
            p.restored_buffer().unwrap().0,
            compact.handle,
            &[vk::BufferCopy::default().size(size)],
        );
        ctx.device.cmd_pipeline_barrier2(
            cb,
            &vk::DependencyInfo::default().memory_barriers(&[vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)]),
        );
    });
    compact
        .bytes()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|v| u32::from_le_bytes(*v))
        .collect()
}

#[test]
#[ignore = "GPU proof; run only through phase7-offscreen-guard.py"]
fn subsampled_and_12bit_restore_stages_match_cpu_oracles() {
    let Some(ctx) =
        guarded_device("subsampling::subsampled_and_12bit_restore_stages_match_cpu_oracles")
    else {
        return;
    };
    let seed = 0x1234_5678_9abc;
    let q = restore::level::Quantizer::h26x(restore::level::Codec::Hevc, 40);
    let (step, strength) = (64.0, 1.0);
    let db = Deband::for_transfer(1);

    for (sub, depth, extent) in [
        ([1_u8, 0], 8_u8, [64_u32, 48]),
        ([1, 0], 10, [65, 49]),
        ([0, 0], 8, [64, 48]),
        ([0, 0], 12, [65, 49]),
    ] {
        let [w, h] = extent;
        let [cw, ch] = [w.div_ceil(1 << sub[0]), h.div_ceil(1 << sub[1])];
        let max = f64::from((1_u32 << depth) - 1);
        let scale = f64::from(1_u32 << (depth - 8));
        let planes = subsampled_planes(extent, sub, depth);
        let bytes = pack_planar(&planes, depth);

        // Single stages + full multi-stage combo (2 ping-pong regions).
        for (deblock, clean, dering, denoise, guard, deband) in [
            (true, false, false, false, false, false),
            (false, true, false, false, false, false),
            (false, false, true, false, false, false),
            (false, false, false, true, false, false),
            (false, false, false, false, false, true),
            (true, true, true, true, true, true),
        ] {
            let mut s = planar_settings(extent, sub, depth, deband);
            s.deblock = deblock;
            s.clean = clean;
            s.dering = dering;
            s.denoise = denoise;
            s.guard = guard;
            s.chroma_guided = deband;
            let floor = if guard { FLOOR } else { [0.0; 8] };
            let (packed, output, retained) = run_floored(
                ctx.clone(),
                s,
                &bytes,
                seed,
                false,
                if clean { Some(q) } else { None },
                (None, false),
                &floor,
            );
            assert_eq!(output, retained);
            let packed = packed.unwrap();

            let mut luma = planes[0].clone();
            let mut cb = planes[1].clone();
            let mut cr = planes[2].clone();
            if deblock {
                luma = restore::deblock_luma(&luma, w, h, depth, &floor).unwrap();
                unorm(&mut luma, max);
                cb = restore::deblock_chroma_sub(&cb, cw, ch, depth, sub).unwrap();
                unorm(&mut cb, max);
                cr = restore::deblock_chroma_sub(&cr, cw, ch, depth, sub).unwrap();
                unorm(&mut cr, max);
            }
            let mut luma_guide = luma.clone();
            if clean {
                let base_y = luma.clone();
                luma = restore::clean(&base_y, w, h, depth, step, strength).unwrap();
                unorm(&mut luma, max);
                let limit = 0.25 * step * strength * scale;
                for (v, &p) in luma.iter_mut().zip(&base_y) {
                    *v = v.clamp(p - limit, p + limit);
                }
                luma_guide = luma.clone();
                for c in [&mut cb, &mut cr] {
                    let base_c = c.clone();
                    *c = restore::clean(&base_c, cw, ch, depth, step, strength).unwrap();
                    unorm(c, max);
                    for (v, &p) in c.iter_mut().zip(&base_c) {
                        *v = v.clamp(p - limit, p + limit);
                    }
                }
            }
            if dering {
                luma = restore::dering(&luma, w, h, depth, false).unwrap();
                unorm(&mut luma, max);
                cb = restore::dering_chroma_sub(&cb, &luma_guide, w, h, depth, false, sub).unwrap();
                unorm(&mut cb, max);
                cr = restore::dering_chroma_sub(&cr, &luma_guide, w, h, depth, false, sub).unwrap();
                unorm(&mut cr, max);
            }
            if denoise {
                luma = restore::denoise(&luma, w, h, depth).unwrap();
                unorm(&mut luma, max);
            }
            if guard {
                luma = restore::guard(&planes[0], &luma, w, h, depth, &floor).unwrap();
                unorm(&mut luma, max);
            }
            if deband {
                let luma_in = luma.clone();
                luma = restore::deband_guarded(&luma, w, h, depth, seed, db, &floor).unwrap();
                cb = restore::deband_guarded_chroma_guided(
                    &cb, cw, ch, &luma_in, w, h, depth, seed, db, &floor,
                )
                .unwrap();
                cr = restore::deband_guarded_chroma_guided(
                    &cr, cw, ch, &luma_in, w, h, depth, seed, db, &floor,
                )
                .unwrap();
            }

            let tol = if clean || deband {
                0.15
            } else if dering || denoise || guard {
                0.05
            } else {
                0.025
            };
            let chroma_reg =
                crate::restored_chroma_region([deblock, clean, dering, denoise, guard, deband]);
            let label = format!(
                "sub={sub:?} d={depth} {extent:?} db={deblock} cl={clean} dr={dering} dn={denoise} g={guard} bd={deband}"
            );
            check_restored(
                &packed,
                &[luma, cb, cr],
                extent,
                sub,
                depth,
                chroma_reg,
                tol,
                &label,
            );
        }

        // BlockQpMap cleanup parity across 4:2:2 / 4:4:4 and 8/10/12-bit.
        let cols = w.div_ceil(16);
        let rows = h.div_ceil(16);
        let codec = restore::level::Codec::Hevc;
        let step_q2: Vec<u8> = (0..(cols * rows))
            .map(|i| 48 + ((i * 29) % 160) as u8)
            .collect();
        let steps: Vec<f64> = step_q2.iter().map(|&q2| f64::from(q2) * 0.25).collect();
        let strengths: Vec<f64> = steps
            .iter()
            .map(|&st| {
                let s = restore::level::force(Some(restore::level::Quantizer { codec, step: st }));
                (s * 255.0).round().clamp(0.0, 255.0) / 255.0
            })
            .collect();
        let mut s = planar_settings(extent, sub, depth, false);
        s.clean = true;
        let packed = run_with_block_qp(ctx.clone(), s, &bytes, seed, cols, rows, codec, &step_q2);
        let luma = restore::clean_qp::clean_qp_rect(
            &planes[0],
            w,
            h,
            depth,
            &steps,
            [cols, rows],
            [16, 16],
            &strengths,
        )
        .unwrap();
        let cblk = [16_u32 >> sub[0], 16_u32 >> sub[1]];
        let cb = restore::clean_qp::clean_qp_rect(
            &planes[1],
            w.div_ceil(1 << sub[0]),
            h.div_ceil(1 << sub[1]),
            depth,
            &steps,
            [cols, rows],
            cblk,
            &strengths,
        )
        .unwrap();
        let cr = restore::clean_qp::clean_qp_rect(
            &planes[2],
            w.div_ceil(1 << sub[0]),
            h.div_ceil(1 << sub[1]),
            depth,
            &steps,
            [cols, rows],
            cblk,
            &strengths,
        )
        .unwrap();
        let label = format!("block_qp sub={sub:?} d={depth} {extent:?}");
        check_restored(
            &packed,
            &[luma, cb, cr],
            extent,
            sub,
            depth,
            Some(0),
            0.15,
            &label,
        );
    }
}

#[test]
#[ignore = "GPU proof; run only through phase7-offscreen-guard.py"]
fn twelve_bit_grain_guard_bright_pixels_do_not_overflow() {
    let Some(ctx) =
        guarded_device("subsampling::twelve_bit_grain_guard_bright_pixels_do_not_overflow")
    else {
        return;
    };
    let extent = [64_u32, 48];
    let [w, h] = extent;
    let depth = 12_u8;
    let max = f64::from((1_u32 << depth) - 1);
    let q = restore::level::Quantizer::h26x(restore::level::Codec::Hevc, 40);
    let mut seed = 0x12b1_79aa_u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 16) % 296
    };
    let luma: Vec<f64> = (0..(w * h))
        .map(|_| f64::from((3800 + next()).min(4095)))
        .collect();
    for sub in [[1_u8, 1], [0, 0]] {
        let [cw, ch] = [w.div_ceil(1 << sub[0]), h.div_ceil(1 << sub[1])];
        let chroma = vec![2048.0_f64; (cw * ch) as usize];
        let planes = [luma.clone(), chroma.clone(), chroma];
        let bytes = pack_planar(&planes, depth);
        let mut s = planar_settings(extent, sub, depth, false);
        s.denoise = true;
        s.guard = true;
        let (packed, output, retained) = run_floored(
            ctx.clone(),
            s,
            &bytes,
            0x77,
            false,
            Some(q),
            (None, false),
            &FLOOR,
        );
        assert_eq!(output, retained);
        let packed = packed.unwrap();
        let mut ref_y = restore::denoise(&planes[0], w, h, depth).unwrap();
        unorm(&mut ref_y, max);
        ref_y = restore::guard(&planes[0], &ref_y, w, h, depth, &FLOOR).unwrap();
        unorm(&mut ref_y, max);
        // Guard against any u32 wraparound sending bright pixels near zero.
        assert!(ref_y.iter().all(|&v| v > 3700.0));
        let row_words = w.div_ceil(2) as usize;
        let mut worst = 0.0_f64;
        for (i, &expected) in ref_y.iter().enumerate() {
            let word = (i / w as usize) * row_words + (i % w as usize) / 2;
            let lane = (i % w as usize) % 2;
            let actual = f64::from((packed[word] >> (16 * lane)) & 65535) / 65535.0 * max;
            let err = (actual - expected).abs() * 1023.0 / max;
            worst = worst.max(err);
            assert!(
                err <= 0.05 && actual > 3700.0,
                "12-bit guard sub={sub:?} px {i}: actual={actual:.3} expected={expected:.3} err={err:.5}"
            );
        }
        println!("12-bit guard sub={sub:?}: worst {worst:.5} codes10");
    }
}

#[test]
#[ignore = "GPU proof; run only through phase7-offscreen-guard.py"]
fn twelve_bit_edi_edge_does_not_clip_above_4080() {
    let Some(ctx) = guarded_device("subsampling::twelve_bit_edi_edge_does_not_clip_above_4080")
    else {
        return;
    };
    let extent = [32_u32, 24];
    let [w, h] = extent;
    let depth = 12_u8;
    let max = f64::from((1_u32 << depth) - 1);
    let mut luma = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            let val = if x + y < 28 {
                4085 + (x % 6)
            } else {
                4090 + (y % 6)
            };
            luma.push(f64::from(val.min(4095)));
        }
    }
    let chroma = vec![2048.0_f64; (w.div_ceil(2) * h.div_ceil(2)) as usize];
    let planes = [luma, chroma.clone(), chroma];
    let bytes = pack_planar(&planes, depth);
    let mut s = planar_settings(extent, [1, 1], depth, false);
    s.edge = true;
    s.output = [w * 2, h * 2];
    s.canvas = s.output;
    let mut p = Pipeline::new(
        ctx.clone(),
        Plan::new(s, bytes.len() as u64).unwrap(),
        bytes.len() as u64,
    )
    .unwrap();
    unsafe { p.prepare(Input::Cpu(&bytes), 7).unwrap() };
    let (_, size) = p.restored_buffer().unwrap();
    let plane_buf = Buffer::new(ctx.clone(), size);
    submit(&ctx, |cb| unsafe {
        p.record_video(cb).unwrap();
        p.record_encode(cb).unwrap();
        ctx.device.cmd_copy_buffer(
            cb,
            p.restored_buffer().unwrap().0,
            plane_buf.handle,
            &[vk::BufferCopy::default().size(size)],
        );
        ctx.device.cmd_pipeline_barrier2(
            cb,
            &vk::DependencyInfo::default().memory_barriers(&[vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ)]),
        );
    });
    let words: Vec<u32> = plane_buf
        .bytes()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|v| u32::from_le_bytes(*v))
        .collect();
    let at = |x: i32, y: i32| {
        let cx = x.clamp(0, w as i32 - 1) as usize;
        let cy = y.clamp(0, h as i32 - 1) as usize;
        planes[0][cy * w as usize + cx]
    };
    let (tw, th) = ((w * 2) as usize, (h * 2) as usize);
    let mut above_4080 = 0_usize;
    let mut worst = 0.0_f64;
    for sy in 0..h as i32 {
        for sx in 0..w as i32 {
            let (ul, top, ur) = (at(sx - 1, sy - 1), at(sx, sy - 1), at(sx + 1, sy - 1));
            let (left, center, right) = (at(sx - 1, sy), at(sx, sy), at(sx + 1, sy));
            let (dl, bot, dr) = (at(sx - 1, sy + 1), at(sx, sy + 1), at(sx + 1, sy + 1));
            // Gradient across 4085..=4095 is < 1 code8, so w_edge == 0 and EDI outputs exact bilinear.
            let bilinear = [
                (9.0 * center + 3.0 * left + 3.0 * top + ul) * 0.0625,
                (9.0 * center + 3.0 * right + 3.0 * top + ur) * 0.0625,
                (9.0 * center + 3.0 * left + 3.0 * bot + dl) * 0.0625,
                (9.0 * center + 3.0 * right + 3.0 * bot + dr) * 0.0625,
            ];
            for (k, &expected) in bilinear.iter().enumerate() {
                let (x, y) = (
                    (sx * 2 + (k as i32 & 1)) as usize,
                    (sy * 2 + (k as i32 >> 1)) as usize,
                );
                let word = words[y * w as usize + x / 2];
                let actual = f64::from((word >> (16 * (x % 2))) & 65535) / 65535.0 * max;
                if actual > 4080.5 {
                    above_4080 += 1;
                }
                let err = (actual - expected).abs() * 1023.0 / max;
                worst = worst.max(err);
                assert!(
                    err <= 0.05,
                    "12-bit EDI ({x},{y}): actual={actual:.3} expected={expected:.3} err={err:.5}"
                );
            }
        }
    }
    assert_eq!(
        above_4080,
        tw * th,
        "expected all 12-bit EDI pixels > 4080.5"
    );
    println!(
        "12-bit EDI: {above_4080}/{total} pixels > 4080.5, worst {worst:.5} codes10",
        total = tw * th
    );
}

struct CopyNet {
    ctx: Arc<Device>,
    input: Buffer,
    output: Buffer,
    size: [u32; 3],
}
impl NeuralNet for CopyNet {
    fn input(&self) -> (vk::Buffer, u64) {
        (self.input.handle, self.input.size)
    }
    fn output(&self) -> (vk::Buffer, u64) {
        (self.output.handle, self.output.size)
    }
    fn output_size(&self) -> [u32; 3] {
        self.size
    }
    fn steps(&self) -> usize {
        1
    }
    unsafe fn record(
        &mut self,
        cb: vk::CommandBuffer,
        steps: std::ops::Range<usize>,
    ) -> rpv_image_vk::Result<()> {
        if steps.contains(&0) {
            unsafe {
                self.ctx.device.cmd_copy_buffer(
                    cb,
                    self.input.handle,
                    self.output.handle,
                    &[vk::BufferCopy::default().size(self.input.size)],
                );
                self.ctx.device.cmd_pipeline_barrier2(
                    cb,
                    &vk::DependencyInfo::default().memory_barriers(&[vk::MemoryBarrier2::default(
                    )
                    .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .dst_access_mask(vk::AccessFlags2::SHADER_READ)]),
                );
            }
        }
        Ok(())
    }
}

#[test]
#[ignore = "GPU proof; run only through phase7-offscreen-guard.py"]
fn neural_1x_chroma_roundtrip_for_422_and_444() {
    let Some(ctx) = guarded_device("subsampling::neural_1x_chroma_roundtrip_for_422_and_444")
    else {
        return;
    };
    let extent = [64_u32, 48];
    let [w, h] = extent;
    for (sub, depth) in [([1_u8, 0], 10_u8), ([0, 0], 12)] {
        let [cw, ch] = [w.div_ceil(1 << sub[0]), h.div_ceil(1 << sub[1])];
        let max = f32::from((1_u16 << depth) - 1);
        let planes = subsampled_planes(extent, sub, depth);
        let bytes = pack_planar(&planes, depth);
        let mut s = planar_settings(extent, sub, depth, false);
        s.neural = true;
        let mut p = Pipeline::new(
            ctx.clone(),
            Plan::new(s.clone(), bytes.len() as u64).unwrap(),
            bytes.len() as u64,
        )
        .unwrap();
        let buf_bytes = u64::from(w * h) * 16;
        let nn_in = Buffer::new(ctx.clone(), buf_bytes);
        let nn_out = Buffer::new(ctx.clone(), buf_bytes);
        let nn_out_handle = nn_out.handle;
        let nn_read = Buffer::new(ctx.clone(), buf_bytes);
        p.attach_neural(Box::new(CopyNet {
            ctx: ctx.clone(),
            input: nn_in,
            output: nn_out,
            size: [3, h, w],
        }))
        .unwrap();
        let (_, compact_size) = p.restored_buffer().unwrap();
        let compact = Buffer::new(ctx.clone(), compact_size);
        unsafe { p.prepare(Input::Cpu(&bytes), 1).unwrap() };
        submit(&ctx, |cb| unsafe {
            p.record_video(cb).unwrap();
            ctx.device.cmd_copy_buffer(
                cb,
                p.restored_buffer().unwrap().0,
                compact.handle,
                &[vk::BufferCopy::default().size(compact_size)],
            );
            ctx.device.cmd_copy_buffer(
                cb,
                nn_out_handle,
                nn_read.handle,
                &[vk::BufferCopy::default().size(buf_bytes)],
            );
            ctx.device.cmd_pipeline_barrier2(
                cb,
                &vk::DependencyInfo::default().memory_barriers(&[vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                    .dst_access_mask(vk::AccessFlags2::HOST_READ)]),
            );
        });
        let nn_floats: Vec<f32> = nn_read
            .bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| f32::from_le_bytes(*v))
            .collect();
        for y in 0..h as usize {
            for x in 0..w as usize {
                let idx = (y * w as usize + x) * 4;
                let want_y = planes[0][y * w as usize + x] as f32 / max;
                assert!(
                    (nn_floats[idx] - want_y).abs() <= 1e-6,
                    "nn_in y sub={sub:?} d={depth} ({x},{y})"
                );
                for c in 0..2 {
                    let want_c = if sub[0] == 0 {
                        planes[c + 1][y * cw as usize + x] as f32 / max
                    } else {
                        let cx = x / 2;
                        let a = planes[c + 1][y * cw as usize + cx] as f32;
                        let b =
                            planes[c + 1][y * cw as usize + (cx + 1).min(cw as usize - 1)] as f32;
                        (if x % 2 == 0 { a } else { 0.5 * (a + b) }) / max
                    };
                    assert!(
                        (nn_floats[idx + 1 + c] - want_c).abs() <= 1e-5,
                        "nn_in c={c} sub={sub:?} d={depth} ({x},{y}): got={} want={want_c}",
                        nn_floats[idx + 1 + c]
                    );
                }
            }
        }
        let words: Vec<u32> = compact
            .bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| u32::from_le_bytes(*v))
            .collect();
        let row_words = w.div_ceil(2) as usize;
        let uv_offset = row_words * h as usize;
        // Verify restored luma + Cb + Cr round-trip exactly for 4:2:2 and 4:4:4.
        let mut worst = 0.0_f64;
        for y in 0..h as usize {
            for x in 0..w as usize {
                let word = words[y * row_words + x / 2];
                let got = f64::from((word >> (16 * (x % 2))) & 65535) / 65535.0;
                let want = planes[0][y * w as usize + x] / f64::from(max);
                let err = (got - want).abs() * 1023.0;
                worst = worst.max(err);
                assert!(
                    err <= 0.02,
                    "nn 1x sub={sub:?} d={depth} y ({x},{y}): {err:.5}"
                );
            }
        }
        for y in 0..ch as usize {
            for x in 0..cw as usize {
                let word = words[uv_offset + y * cw as usize + x];
                for c in 0..2 {
                    let got = f64::from((word >> (16 * c)) & 65535) / 65535.0;
                    let want = planes[c + 1][y * cw as usize + x] / f64::from(max);
                    let err = (got - want).abs() * 1023.0;
                    worst = worst.max(err);
                    assert!(
                        err <= 0.02,
                        "nn 1x sub={sub:?} d={depth} c={c} ({x},{y}): got={got:.6} want={want:.6} err={err:.5}"
                    );
                }
            }
        }
        println!("nn 1x sub={sub:?} d={depth}: exact round-trip worst {worst:.5} codes10");
    }
}
