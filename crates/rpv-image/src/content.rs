//! Anime or film: a look at a keyframe's luma and chroma that tells drawn animation from live
//! action.
//!
//! Each keyframe is area-resampled to a canonical 540-row frame (keeping SD frames `<= 540` rows at
//! native even dimensions instead of crushing them) and measured on:
//! - `line`: share of dark thin-line samples (both directions) at least [`DARK_LINE_STEP`] below
//!   flat lit 3-pixel shoulders two to four samples away. Inked outlines produce many; optics and
//!   texture break them up on photographs.
//! - `mid`: share of lit samples whose raw local gradient lies in `(2, 24)` levels.
//! - `mid_s`: the same share after a 3x3 box smooth (dampens cel-era film grain).
//! - `chroma_step`: share of sharp flat-to-flat chroma transitions (jump `>= 12` on ~270p Cb/Cr).
//! - `chroma_flat`: share of saturated lit chroma samples with local chroma gradient `<= 1.0`.
//!
//! Calibrated on 98 calibration files and checked on 108 unseen validation files; see
//! `docs/solutions/restauro2-anime-ou-filme.md`. Doubt always resolves to [`Content::Unknown`].

/// What the content of a file is, as far as the scan could tell.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Content {
    Anime,
    Film,
    #[default]
    Unknown,
}

/// The measures of one keyframe.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Frame {
    /// Share of dark thin-line samples (both directions) on flat lit 3-px shoulders.
    pub line: f64,
    /// Share of lit samples with raw gradient in `(2, 24)` levels.
    pub mid: f64,
    /// Share of lit samples with 3x3-smoothed gradient in `(2, 24)` levels.
    pub mid_s: f64,
    /// Share of sharp flat-to-flat chroma transitions (jump `>= 12` on ~270p Cb/Cr).
    pub chroma_step: f64,
    /// Share of saturated lit chroma samples with local gradient `<= 1.0`.
    pub chroma_flat: f64,
}

/// Canonical height for luma measurements; shorter frames stay at native even height.
const CANON_HEIGHT: usize = 540;
/// A dark ink line must stand this many eight-bit levels below both flat shoulders.
pub const DARK_LINE_STEP: f64 = 18.0;
/// Samples darker than this (or next to one) are letterbox or night, not content.
const LIT: f64 = 24.0;
/// Minimum lit luma samples for a measurable frame.
const MIN_LIT: usize = 4000;
/// Minimum lit chroma samples for a measurable YUV frame.
const MIN_CHROMA_LIT: usize = 1000;
/// Minimum saturated chroma samples (`hypot(u, v) >= 12`) to report `chroma_flat`.
const MIN_CHROMA_SAT: usize = 300;
/// Minimum measurable frames for a film verdict.
pub const MIN_FRAMES: usize = 2;
/// Anime, the verdict that turns a network on, requires at least three measurable frames.
pub const ANIME_MIN_FRAMES: usize = 3;

/// Maximum smoothed mid-gradient share for the main anime clause.
pub const ANIME_MID_S_MAX: f64 = 0.35;
/// Primary anime rule: dark ink lines, sharp chroma steps, and flat saturated chroma.
pub const ANIME_LINE_MIN: f64 = 1.0e-4;
pub const ANIME_CHROMA_STEP_MIN: f64 = 8.0e-4;
pub const ANIME_CHROMA_FLAT_MIN: f64 = 0.40;
/// Soft-line anime rule: lighter outlines with strong cel chroma steps on a clean frame.
pub const ANIME_SOFT_LINE_MIN: f64 = 0.30e-4;
pub const ANIME_SOFT_CHROMA_STEP_MIN: f64 = 10.0e-4;
pub const ANIME_SOFT_CHROMA_FLAT_MIN: f64 = 0.48;
pub const ANIME_SOFT_MID_S_MAX: f64 = 0.22;
/// Heavy-ink-line anime rule (also covers monochrome or lightly saturated anime).
pub const ANIME_HEAVY_LINE_MIN: f64 = 1.5e-4;
pub const ANIME_HEAVY_MID_S_MAX: f64 = 0.27;
/// Flat-chroma clean anime rule (clear ink lines and flat colour with sparse chroma edges).
pub const ANIME_FLAT_LINE_MIN: f64 = 0.8e-4;
pub const ANIME_FLAT_CHROMA_FLAT_MIN: f64 = 0.50;
pub const ANIME_FLAT_MID_S_MAX: f64 = 0.22;
/// Painted-background anime rule: higher smoothed texture, strong ink lines and cel chroma.
pub const ANIME_PAINTED_LINE_MIN: f64 = 3.0e-4;
pub const ANIME_PAINTED_CHROMA_STEP_MIN: f64 = 15.0e-4;
pub const ANIME_PAINTED_CHROMA_FLAT_MIN: f64 = 0.40;
pub const ANIME_PAINTED_MID_S_MAX: f64 = 0.40;

/// Film rules: color live action, and B&W live action (no chroma steps).
pub const FILM_LINE_MAX: f64 = 0.8e-4;
pub const FILM_MID_MIN: f64 = 0.38;
pub const FILM_CHROMA_FLAT_MAX: f64 = 0.45;
pub const FILM_BW_LINE_MAX: f64 = 1.2e-4;
pub const FILM_BW_MID_MIN: f64 = 0.42;

fn round_div(a: usize, b: usize) -> usize {
    (2 * a + b) / (2 * b)
}

/// Source samples and weights of each output sample of an area average from `from` to `to`.
fn area_taps(from: usize, to: usize) -> Vec<Vec<(usize, f32)>> {
    let scale = from as f64 / to as f64;
    (0..to)
        .map(|o| {
            let (a, b) = (o as f64 * scale, (o + 1) as f64 * scale);
            let mut taps = Vec::new();
            let mut i = a.floor() as usize;
            while (i as f64) < b && i < from {
                let w = (b.min(i as f64 + 1.0) - a.max(i as f64)) / scale;
                if w > 1e-9 {
                    taps.push((i, w as f32));
                }
                i += 1;
            }
            taps
        })
        .collect()
}

/// Separable area resize from `(src_w, src_h)` to `(dst_w, dst_h)` dividing by `scale`.
fn area_resize(
    src: &[f64],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    scale: f64,
    bias: f32,
) -> Vec<f32> {
    let inv = (1.0 / scale) as f32;
    if src_w == dst_w && src_h == dst_h {
        return src.iter().map(|&v| v as f32 * inv - bias).collect();
    }
    let across = area_taps(src_w, dst_w);
    let mut down = vec![Vec::new(); src_h];
    for (o, taps) in area_taps(src_h, dst_h).into_iter().enumerate() {
        for (i, weight) in taps {
            down[i].push((o, weight));
        }
    }
    let mut row = vec![0f32; src_w];
    let mut reduced = vec![0f32; dst_w];
    let mut out = vec![0f32; dst_w * dst_h];
    for (y, targets) in down.iter().enumerate() {
        if targets.is_empty() {
            continue;
        }
        let line = &src[y * src_w..][..src_w];
        for (v, &s) in row.iter_mut().zip(line) {
            *v = s as f32 * inv;
        }
        for (r, taps) in reduced.iter_mut().zip(&across) {
            *r = taps.iter().map(|&(i, wt)| row[i] * wt).sum();
        }
        for &(o, weight) in targets {
            for (v, &r) in out[o * dst_w..][..dst_w].iter_mut().zip(&reduced) {
                *v += r * weight;
            }
        }
    }
    if bias != 0.0 {
        for v in &mut out {
            *v -= bias;
        }
    }
    out
}

/// Crop top-left `(dst_w, dst_h)` dividing by `scale` and subtracting `bias`.
fn crop_scaled(
    src: &[f64],
    src_w: usize,
    dst_w: usize,
    dst_h: usize,
    scale: f64,
    bias: f32,
) -> Vec<f32> {
    let inv = (1.0 / scale) as f32;
    let mut out = Vec::with_capacity(dst_w * dst_h);
    for y in 0..dst_h {
        let row = &src[y * src_w..][..dst_w];
        for &v in row {
            out.push(v as f32 * inv - bias);
        }
    }
    out
}

/// Samples whose 3x3 neighbourhood is all lit.
fn lit_mask(a: &[f32], w: usize, h: usize) -> Vec<bool> {
    let lit = LIT as f32;
    let mut cols = vec![true; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut ok = true;
            for dy in y.saturating_sub(1)..(y + 2).min(h) {
                ok &= a[dy * w + x] >= lit;
            }
            cols[y * w + x] = ok;
        }
    }
    let mut mask = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            mask[y * w + x] = (x.saturating_sub(1)..(x + 2).min(w)).all(|i| cols[y * w + i]);
        }
    }
    mask
}

/// Dark thin-line samples and examined samples along rows or columns of `a`.
fn dark_line_counts(
    a: &[f32],
    n: usize,
    lines: usize,
    step: usize,
    stride: usize,
) -> (usize, usize) {
    let (mut found, mut total) = (0, 0);
    let t = DARK_LINE_STEP as f32;
    let lit = LIT as f32;
    if n < 13 {
        return (0, 0);
    }
    for l in 0..lines {
        let at = |i: usize| a[l * stride + i * step];
        for i in 6..n - 6 {
            total += 1;
            let (l2, l3, l4) = (at(i - 2), at(i - 3), at(i - 4));
            let (r2, r3, r4) = (at(i + 2), at(i + 3), at(i + 4));
            let lo = l2.min(l3).min(l4);
            let hi = l2.max(l3).max(l4);
            let rlo = r2.min(r3).min(r4);
            let rhi = r2.max(r3).max(r4);
            if hi - lo > 4.0 || rhi - rlo > 4.0 || lo < lit || rlo < lit {
                continue;
            }
            let lm = (l2 + l3 + l4) / 3.0;
            let rm = (r2 + r3 + r4) / 3.0;
            if at(i) < lm.min(rm) - t {
                found += 1;
            }
        }
    }
    (found, total)
}

/// Sharp flat-to-flat chroma transitions (jump >= 12) along rows or columns.
fn chroma_step_counts(
    u: &[f32],
    v: &[f32],
    clit: &[bool],
    n: usize,
    lines: usize,
    step: usize,
    stride: usize,
) -> (usize, usize) {
    let (mut found, mut total) = (0, 0);
    if n < 13 {
        return (0, 0);
    }
    for l in 0..lines {
        let base = l * stride;
        for i in 6..n - 6 {
            total += 1;
            let (il2, il3, il4) = (
                base + (i - 2) * step,
                base + (i - 3) * step,
                base + (i - 4) * step,
            );
            let (ir2, ir3, ir4) = (
                base + (i + 2) * step,
                base + (i + 3) * step,
                base + (i + 4) * step,
            );
            if !(clit[il2] && clit[il3] && clit[il4] && clit[ir2] && clit[ir3] && clit[ir4]) {
                continue;
            }
            let (lu2, lu3, lu4) = (u[il2], u[il3], u[il4]);
            let (lv2, lv3, lv4) = (v[il2], v[il3], v[il4]);
            if lu2.max(lu3).max(lu4) - lu2.min(lu3).min(lu4) > 1.5
                || lv2.max(lv3).max(lv4) - lv2.min(lv3).min(lv4) > 1.5
            {
                continue;
            }
            let (ru2, ru3, ru4) = (u[ir2], u[ir3], u[ir4]);
            let (rv2, rv3, rv4) = (v[ir2], v[ir3], v[ir4]);
            if ru2.max(ru3).max(ru4) - ru2.min(ru3).min(ru4) > 1.5
                || rv2.max(rv3).max(rv4) - rv2.min(rv3).min(rv4) > 1.5
            {
                continue;
            }
            let du = (lu2 + lu3 + lu4) / 3.0 - (ru2 + ru3 + ru4) / 3.0;
            let dv = (lv2 + lv3 + lv4) / 3.0 - (rv2 + rv3 + rv4) / 3.0;
            if du.hypot(dv) >= 12.0 {
                found += 1;
            }
        }
    }
    (found, total)
}

fn measure_inner(
    luma: &[f64],
    chroma: Option<(&[f64], &[f64], usize, usize)>,
    width: usize,
    height: usize,
    scale: f64,
) -> Option<Frame> {
    if width < 64
        || height < 64
        || width > 8192
        || height > 8192
        || luma.len() != width * height
        || !scale.is_finite()
        || scale <= 0.0
    {
        return None;
    }
    let downscale = height > CANON_HEIGHT;
    let (w, h) = if downscale {
        let target_w = (round_div(width * CANON_HEIGHT, height) / 2 * 2).max(32);
        (target_w, CANON_HEIGHT)
    } else {
        (width & !1, height & !1)
    };
    let (cw, ch) = (w / 2, h / 2);
    if w < 32 || h < 32 || cw < 16 || ch < 16 {
        return None;
    }
    let a = if downscale {
        area_resize(luma, width, height, w, h, scale, 0.0)
    } else {
        crop_scaled(luma, width, w, h, scale, 0.0)
    };
    let mask = lit_mask(&a, w, h);
    let (mut lit, mut mid) = (0usize, 0usize);
    for y in 0..h - 1 {
        for x in 0..w - 1 {
            if !mask[y * w + x] {
                continue;
            }
            lit += 1;
            let c = a[y * w + x];
            let g = (a[y * w + x + 1] - c)
                .abs()
                .max((a[(y + 1) * w + x] - c).abs());
            if g > 2.0 && g < 24.0 {
                mid += 1;
            }
        }
    }
    if lit < MIN_LIT {
        return None;
    }

    // 3x3 smoothed luma for grain-tolerant texture measure.
    let (sw, sh) = (w - 2, h - 2);
    let mut s = vec![0f32; sw * sh];
    for y in 0..sh {
        let r0 = &a[y * w..];
        let r1 = &a[(y + 1) * w..];
        let r2 = &a[(y + 2) * w..];
        let dst = &mut s[y * sw..(y + 1) * sw];
        for x in 0..sw {
            dst[x] = (r0[x]
                + r0[x + 1]
                + r0[x + 2]
                + r1[x]
                + r1[x + 1]
                + r1[x + 2]
                + r2[x]
                + r2[x + 1]
                + r2[x + 2])
                / 9.0;
        }
    }
    let (mut s_lit, mut s_mid) = (0usize, 0usize);
    for y in 0..sh - 1 {
        for x in 0..sw - 1 {
            if !mask[(y + 1) * w + (x + 1)] {
                continue;
            }
            s_lit += 1;
            let c = s[y * sw + x];
            let sg = (s[y * sw + x + 1] - c)
                .abs()
                .max((s[(y + 1) * sw + x] - c).abs());
            if sg > 2.0 && sg < 24.0 {
                s_mid += 1;
            }
        }
    }

    let (d1, t1) = dark_line_counts(&a, w, h, 1, w);
    let (d2, t2) = dark_line_counts(&a, h, w, w, 1);
    let line = (d1 + d2) as f64 / (t1 + t2).max(1) as f64;
    let mid_f = mid as f64 / lit as f64;
    let mid_s = s_mid as f64 / s_lit.max(1) as f64;

    let (chroma_step, chroma_flat) = if let Some((cb, cr, cb_w, cb_h)) = chroma {
        if cb.len() != cb_w * cb_h || cr.len() != cb_w * cb_h || cb_w < cw || cb_h < ch {
            return None;
        }
        let (u, v) = if downscale {
            (
                area_resize(cb, cb_w, cb_h, cw, ch, scale, 128.0),
                area_resize(cr, cb_w, cb_h, cw, ch, scale, 128.0),
            )
        } else {
            (
                crop_scaled(cb, cb_w, cw, ch, scale, 128.0),
                crop_scaled(cr, cb_w, cw, ch, scale, 128.0),
            )
        };
        let lit_f = LIT as f32;
        let mut clit = vec![false; cw * ch];
        for cy in 0..ch {
            let r0 = &a[(2 * cy) * w..];
            let r1 = &a[(2 * cy + 1) * w..];
            for cx in 0..cw {
                let y_min = r0[2 * cx]
                    .min(r0[2 * cx + 1])
                    .min(r1[2 * cx])
                    .min(r1[2 * cx + 1]);
                clit[cy * cw + cx] = y_min >= lit_f;
            }
        }
        let (mut clit_n, mut n12, mut flat_n) = (0usize, 0usize, 0usize);
        for cy in 0..ch - 1 {
            for cx in 0..cw - 1 {
                let idx = cy * cw + cx;
                if !(clit[idx] && clit[idx + 1] && clit[idx + cw]) {
                    continue;
                }
                clit_n += 1;
                let (cu, cv) = (u[idx], v[idx]);
                if cu.hypot(cv) < 12.0 {
                    continue;
                }
                n12 += 1;
                let gr = (u[idx + 1] - cu).hypot(v[idx + 1] - cv);
                let gd = (u[idx + cw] - cu).hypot(v[idx + cw] - cv);
                if gr.max(gd) <= 1.0 {
                    flat_n += 1;
                }
            }
        }
        if clit_n < MIN_CHROMA_LIT {
            return None;
        }
        let cf1 = if n12 >= MIN_CHROMA_SAT {
            flat_n as f64 / n12 as f64
        } else {
            0.0
        };
        let (cs1, ct1) = chroma_step_counts(&u, &v, &clit, cw, ch, 1, cw);
        let (cs2, ct2) = chroma_step_counts(&u, &v, &clit, ch, cw, cw, 1);
        let cs12 = (cs1 + cs2) as f64 / (ct1 + ct2).max(1) as f64;
        (cs12, cf1)
    } else {
        (0.0, 0.0)
    };

    Some(Frame {
        line,
        mid: mid_f,
        mid_s,
        chroma_step,
        chroma_flat,
    })
}

/// Measures one keyframe with luma and 4:2:0 chroma planes (`cb`/`cr` sized
/// `width.div_ceil(2) x height.div_ceil(2)`). `scale` divides samples to eight-bit codes.
pub fn measure_yuv(
    luma: &[f64],
    cb: &[f64],
    cr: &[f64],
    width: usize,
    height: usize,
    scale: f64,
) -> Option<Frame> {
    measure_inner(
        luma,
        Some((cb, cr, width.div_ceil(2), height.div_ceil(2))),
        width,
        height,
        scale,
    )
}

/// Measures one keyframe using luma only (`chroma_step = 0.0`, `chroma_flat = 0.0`).
/// `luma` is row-major, `scale` divides it to eight-bit codes.
pub fn measure(luma: &[f64], width: usize, height: usize, scale: f64) -> Option<Frame> {
    measure_inner(luma, None, width, height, scale)
}

/// Whether one frame's measures satisfy the anime rule.
pub fn looks_drawn(f: &Frame) -> bool {
    let (dl, ms, cs, cf) = (f.line, f.mid_s, f.chroma_step, f.chroma_flat);
    (ms <= ANIME_MID_S_MAX
        && dl >= ANIME_LINE_MIN
        && cs >= ANIME_CHROMA_STEP_MIN
        && cf >= ANIME_CHROMA_FLAT_MIN)
        || (ms <= ANIME_SOFT_MID_S_MAX
            && dl >= ANIME_SOFT_LINE_MIN
            && cs >= ANIME_SOFT_CHROMA_STEP_MIN
            && cf >= ANIME_SOFT_CHROMA_FLAT_MIN)
        || (ms <= ANIME_HEAVY_MID_S_MAX && dl >= ANIME_HEAVY_LINE_MIN)
        || (ms <= ANIME_FLAT_MID_S_MAX
            && dl >= ANIME_FLAT_LINE_MIN
            && cf >= ANIME_FLAT_CHROMA_FLAT_MIN)
        || (ms <= ANIME_PAINTED_MID_S_MAX
            && dl >= ANIME_PAINTED_LINE_MIN
            && cs >= ANIME_PAINTED_CHROMA_STEP_MIN
            && cf >= ANIME_PAINTED_CHROMA_FLAT_MIN)
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    (v[(n - 1) / 2] + v[n / 2]) / 2.0
}

/// The verdict of a file from its measurable keyframes.
pub fn classify(frames: &[Frame]) -> Content {
    let n = frames.len();
    if n < MIN_FRAMES {
        return Content::Unknown;
    }
    let med = Frame {
        line: median(frames.iter().map(|f| f.line).collect()),
        mid: median(frames.iter().map(|f| f.mid).collect()),
        mid_s: median(frames.iter().map(|f| f.mid_s).collect()),
        chroma_step: median(frames.iter().map(|f| f.chroma_step).collect()),
        chroma_flat: median(frames.iter().map(|f| f.chroma_flat).collect()),
    };
    if n >= ANIME_MIN_FRAMES && looks_drawn(&med) {
        return Content::Anime;
    }
    if (med.line <= FILM_LINE_MAX
        && med.mid >= FILM_MID_MIN
        && med.chroma_flat <= FILM_CHROMA_FLAT_MAX)
        || (med.chroma_step == 0.0 && med.line <= FILM_BW_LINE_MAX && med.mid >= FILM_BW_MID_MIN)
    {
        return Content::Film;
    }
    Content::Unknown
}

#[cfg(test)]
#[path = "content_tests.rs"]
mod tests;
