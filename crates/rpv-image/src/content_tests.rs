use super::*;

/// A deterministic pseudo-random byte stream, so the pictures are the same on every run.
fn noise(seed: &mut u64) -> f64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*seed >> 33) % 1000) as f64 / 1000.0 - 0.5
}

const W: usize = 1920;
const H: usize = 1080;

/// Flat colour areas with inked outlines: dark vertical and horizontal lines on bright flat areas.
fn drawn_size(w: usize, h: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut y = vec![180.0; w * h];
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
    let mut cb = vec![128.0; cw * ch];
    let mut cr = vec![128.0; cw * ch];
    for py in 0..h {
        for px in 0..w {
            let area = if (px / 240 + py / 135) % 2 == 0 {
                180.0
            } else {
                120.0
            };
            let line_w = if h > 540 { 4 } else { 2 };
            let line = px % 96 < line_w || py % 108 < line_w;
            y[py * w + px] = if line { 40.0 } else { area };
        }
    }
    for cy in 0..ch {
        for cx in 0..cw {
            let tile = (cx / 48 + cy / 27) % 2;
            cb[cy * cw + cx] = if tile == 0 { 160.0 } else { 100.0 };
            cr[cy * cw + cx] = if tile == 0 { 100.0 } else { 160.0 };
        }
    }
    (y, cb, cr)
}

fn drawn() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    drawn_size(W, H)
}

/// Smooth shading with heavy grain: no flat area, no ink lines.
fn photographed(amount: f64, color: bool) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut seed = 7;
    let y: Vec<f64> = (0..W * H)
        .map(|i| {
            let (x, py) = ((i % W) as f64, (i / W) as f64);
            (110.0 + 40.0 * (x / 300.0).sin() * (py / 200.0).cos() + amount * noise(&mut seed))
                .clamp(0.0, 255.0)
        })
        .collect();
    let (cw, ch) = (W / 2, H / 2);
    let mut cb = vec![128.0; cw * ch];
    let mut cr = vec![128.0; cw * ch];
    if color {
        for cy in 0..ch {
            for cx in 0..cw {
                let idx = cy * cw + cx;
                cb[idx] = (128.0 + 28.0 * (cx as f64 / 40.0).sin() + 12.0 * noise(&mut seed))
                    .clamp(0.0, 255.0);
                cr[idx] = (128.0 + 28.0 * (cy as f64 / 35.0).cos() + 12.0 * noise(&mut seed))
                    .clamp(0.0, 255.0);
            }
        }
    }
    (y, cb, cr)
}

#[test]
fn a_drawn_frame_has_lines_chroma_steps_and_no_texture() {
    let (y, cb, cr) = drawn();
    let f_luma = measure(&y, W, H, 1.0).unwrap();
    assert!(f_luma.line > ANIME_HEAVY_LINE_MIN, "{f_luma:?}");
    assert!(f_luma.mid < 0.01, "{f_luma:?}");
    assert!(f_luma.mid_s < 0.10, "{f_luma:?}");
    assert!(looks_drawn(&f_luma));

    let f_yuv = measure_yuv(&y, &cb, &cr, W, H, 1.0).unwrap();
    assert!(f_yuv.line > ANIME_LINE_MIN, "{f_yuv:?}");
    assert!(f_yuv.chroma_step > ANIME_CHROMA_STEP_MIN, "{f_yuv:?}");
    assert!(f_yuv.chroma_flat > 0.85, "{f_yuv:?}");
    assert!(looks_drawn(&f_yuv));
}

#[test]
fn color_and_bw_photographs_classify_as_film() {
    let (yc, cbc, crc) = photographed(40.0, true);
    let fc = measure_yuv(&yc, &cbc, &crc, W, H, 1.0).unwrap();
    assert!(fc.line < FILM_LINE_MAX, "{fc:?}");
    assert!(fc.mid >= FILM_MID_MIN, "{fc:?}");
    assert!(fc.chroma_flat <= FILM_CHROMA_FLAT_MAX, "{fc:?}");
    assert!(!looks_drawn(&fc));
    assert_eq!(classify(&[fc, fc]), Content::Film);

    let (yb, cbb, crb) = photographed(40.0, false);
    let fb = measure_yuv(&yb, &cbb, &crb, W, H, 1.0).unwrap();
    assert_eq!(fb.chroma_step, 0.0);
    assert!(fb.mid >= FILM_BW_MID_MIN, "{fb:?}");
    assert_eq!(classify(&[fb, fb]), Content::Film);
}

#[test]
fn grain_on_a_drawn_frame_does_not_hide_it() {
    let (mut y, cb, cr) = drawn();
    let mut seed = 3;
    for v in &mut y {
        *v = (*v + 6.0 * noise(&mut seed)).clamp(0.0, 255.0);
    }
    let f = measure_yuv(&y, &cb, &cr, W, H, 1.0).unwrap();
    assert!(looks_drawn(&f), "{f:?}");
}

#[test]
fn sd_360p_and_480p_frames_are_not_crushed() {
    for (w, h) in [(640, 360), (720, 480)] {
        let (y, cb, cr) = drawn_size(w, h);
        let f = measure_yuv(&y, &cb, &cr, w, h, 1.0).unwrap();
        assert!(f.line > ANIME_HEAVY_LINE_MIN, "{w}x{h}: {f:?}");
        assert!(f.chroma_step > ANIME_CHROMA_STEP_MIN, "{w}x{h}: {f:?}");
        assert!(looks_drawn(&f), "{w}x{h}: {f:?}");
    }
}

#[test]
fn ten_and_twelve_bit_samples_match_eight_bit_and_odd_sizes_work() {
    let (y, cb, cr) = drawn();
    let eight = measure_yuv(&y, &cb, &cr, W, H, 1.0).unwrap();
    for scale in [4.0, 16.0] {
        let ys: Vec<f64> = y.iter().map(|v| v * scale).collect();
        let cbs: Vec<f64> = cb.iter().map(|v| v * scale).collect();
        let crs: Vec<f64> = cr.iter().map(|v| v * scale).collect();
        let got = measure_yuv(&ys, &cbs, &crs, W, H, scale).unwrap();
        assert!((got.line - eight.line).abs() < 1e-9, "scale {scale}");
        assert!((got.mid - eight.mid).abs() < 1e-9, "scale {scale}");
        assert!((got.mid_s - eight.mid_s).abs() < 1e-9, "scale {scale}");
        assert!(
            (got.chroma_step - eight.chroma_step).abs() < 1e-9,
            "scale {scale}"
        );
        assert!(
            (got.chroma_flat - eight.chroma_flat).abs() < 1e-9,
            "scale {scale}"
        );
    }
    let (yo, cbo, cro) = drawn_size(1279, 720);
    assert!(measure_yuv(&yo, &cbo, &cro, 1279, 720, 1.0).is_some());
}

#[test]
fn a_dark_tiny_or_bad_scale_frame_says_nothing() {
    let (y, cb, cr) = drawn();
    assert_eq!(measure(&vec![16.0; W * H], W, H, 1.0), None);
    assert_eq!(measure(&vec![100.0; 32 * 32], 32, 32, 1.0), None);
    assert_eq!(measure(&[100.0; 10], W, H, 1.0), None);
    assert_eq!(measure(&y, W, H, 0.0), None);
    assert_eq!(measure(&y, W, H, f64::NAN), None);
    // Mismatched chroma lengths fail cleanly.
    assert_eq!(measure_yuv(&y, &cb[..10], &cr, W, H, 1.0), None);
    // Half the frame black (letterbox) does not stop the lit half from being judged.
    let mut lb = y;
    lb[..W * H / 4].fill(0.0);
    lb[W * H * 3 / 4..].fill(0.0);
    assert!(looks_drawn(&measure_yuv(&lb, &cb, &cr, W, H, 1.0).unwrap()));
}

fn frame(line: f64, mid: f64, mid_s: f64, chroma_step: f64, chroma_flat: f64) -> Frame {
    Frame {
        line,
        mid,
        mid_s,
        chroma_step,
        chroma_flat,
    }
}

#[test]
fn classify_covers_all_five_anime_clauses_both_film_clauses_and_frame_minimums() {
    let c1 = frame(
        ANIME_LINE_MIN,
        0.25,
        ANIME_MID_S_MAX,
        ANIME_CHROMA_STEP_MIN,
        ANIME_CHROMA_FLAT_MIN,
    );
    let c2 = frame(
        ANIME_SOFT_LINE_MIN,
        0.22,
        ANIME_SOFT_MID_S_MAX,
        ANIME_SOFT_CHROMA_STEP_MIN,
        ANIME_SOFT_CHROMA_FLAT_MIN,
    );
    let c3 = frame(ANIME_HEAVY_LINE_MIN, 0.30, ANIME_HEAVY_MID_S_MAX, 0.0, 0.0);
    let c4 = frame(
        ANIME_FLAT_LINE_MIN,
        0.20,
        ANIME_FLAT_MID_S_MAX,
        0.0,
        ANIME_FLAT_CHROMA_FLAT_MIN,
    );
    let c5 = frame(
        ANIME_PAINTED_LINE_MIN,
        0.38,
        ANIME_PAINTED_MID_S_MAX,
        ANIME_PAINTED_CHROMA_STEP_MIN,
        ANIME_PAINTED_CHROMA_FLAT_MIN,
    );
    for (name, f) in [("c1", c1), ("c2", c2), ("c3", c3), ("c4", c4), ("c5", c5)] {
        assert!(looks_drawn(&f), "{name}");
        assert_eq!(classify(&[f, f, f]), Content::Anime, "{name}");
        // Only 2 frames: never Anime.
        assert_eq!(classify(&[f, f]), Content::Unknown, "{name} with 2 frames");
    }

    // Just below each clause stays Unknown (when not satisfying Film).
    assert!(!looks_drawn(&frame(
        ANIME_LINE_MIN * 0.99,
        0.25,
        0.30,
        ANIME_CHROMA_STEP_MIN,
        ANIME_CHROMA_FLAT_MIN
    )));
    assert!(!looks_drawn(&frame(
        ANIME_LINE_MIN,
        0.25,
        ANIME_MID_S_MAX * 1.01,
        ANIME_CHROMA_STEP_MIN,
        ANIME_CHROMA_FLAT_MIN
    )));
    assert!(!looks_drawn(&frame(
        ANIME_LINE_MIN,
        0.25,
        0.30,
        ANIME_CHROMA_STEP_MIN,
        ANIME_CHROMA_FLAT_MIN - 0.01
    )));
    assert!(!looks_drawn(&frame(
        ANIME_SOFT_LINE_MIN * 0.99,
        0.20,
        0.20,
        ANIME_SOFT_CHROMA_STEP_MIN,
        ANIME_SOFT_CHROMA_FLAT_MIN
    )));
    assert!(!looks_drawn(&frame(
        ANIME_HEAVY_LINE_MIN * 0.99,
        0.20,
        ANIME_HEAVY_MID_S_MAX,
        0.0,
        0.0
    )));
    assert!(!looks_drawn(&frame(
        ANIME_FLAT_LINE_MIN * 0.99,
        0.20,
        0.20,
        0.0,
        ANIME_FLAT_CHROMA_FLAT_MIN
    )));
    assert!(!looks_drawn(&frame(
        ANIME_PAINTED_LINE_MIN * 0.99,
        0.38,
        ANIME_PAINTED_MID_S_MAX,
        ANIME_PAINTED_CHROMA_STEP_MIN,
        ANIME_PAINTED_CHROMA_FLAT_MIN
    )));
    assert!(!looks_drawn(&frame(
        ANIME_PAINTED_LINE_MIN,
        0.38,
        ANIME_PAINTED_MID_S_MAX + 0.01,
        ANIME_PAINTED_CHROMA_STEP_MIN,
        ANIME_PAINTED_CHROMA_FLAT_MIN
    )));

    // Film clauses: color and B&W.
    let color_film = frame(
        FILM_LINE_MAX,
        FILM_MID_MIN,
        0.30,
        1e-3,
        FILM_CHROMA_FLAT_MAX,
    );
    assert_eq!(classify(&[color_film, color_film]), Content::Film);
    let bw_film = frame(FILM_BW_LINE_MAX, FILM_BW_MID_MIN, 0.45, 0.0, 0.0);
    assert_eq!(classify(&[bw_film, bw_film]), Content::Film);
    // Single frame or empty slice is always Unknown.
    assert_eq!(classify(&[color_film]), Content::Unknown);
    assert_eq!(classify(&[]), Content::Unknown);
    // Real live-action / documentary boundary fixtures must never classify as Anime.
    for (name, f) in [
        (
            "The Act of Killing",
            frame(1.09e-4, 0.331, 0.306, 16.43e-4, 0.292),
        ),
        (
            "Badly in Love",
            frame(0.30e-4, 0.289, 0.267, 55.66e-4, 0.532),
        ),
        ("Mad Max", frame(0.85e-4, 0.464, 0.330, 9.53e-4, 0.330)),
    ] {
        assert!(!looks_drawn(&f), "{name}");
        assert_ne!(classify(&[f; 6]), Content::Anime, "{name}");
    }
}
