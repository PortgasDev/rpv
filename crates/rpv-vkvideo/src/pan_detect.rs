//! Flow-space 4-DOF similarity RANSAC + closed-form Huber IRLS pan detector.
//!
//! Consumes the `s = 8` coarse flow grid produced by `rpv-nn`'s `extract_s8_flow` pass
//! (2 `vec4<f32>` = 32 bytes per 8x8 cell). Direct 4-DOF similarity `(tx, ty, s, r)` cannot shear,
//! rejecting static-background + moving-foreground traps while staying locked onto true camera
//! pans, zooms, dollies, and rolls (even with static credits overlays).
//!
//! A guarded 6-DOF affine polish on similarity inliers produces `h_cam: [f32; 6]` in internal
//! pixel coordinates matching `RifePanParams::h_cam`.

const SQRT_2_3: f32 = 0.816_496_6; // sqrt(2 / 3), RMS radius of (x, y) over [-1, 1]^2.

/// Maximum cell count emitted by `rpv-nn`'s `extract_s8_flow_wgsl`.
pub const COARSE_FLOW_MAX_CELLS: u32 = 1100;

/// Deterministic stride on the `s = 8` grid (`(pw/8) x (ph/8)`) matching `extract_s8_flow_wgsl`.
pub fn coarse_flow_step(pw: u32, ph: u32) -> u32 {
    let full_gw = pw / 8;
    let full_gh = ph / 8;
    let mut s = 1u32;
    while full_gw.div_ceil(s) * full_gh.div_ceil(s) > COARSE_FLOW_MAX_CELLS {
        s += 1;
    }
    s
}

/// Exact 32-byte layout emitted per 8x8 cell by `extract_s8_flow_wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CoarseCell {
    pub fx0: f32,
    pub fy0: f32,
    pub fx1: f32,
    pub fy1: f32,
    pub tex_grad: f32,
    pub diff_mad: f32,
    pub valid: f32,
    pub warped_diff: f32,
}

/// Converts a raw slice of `f32` (`8 * cell_count` floats) into `CoarseCell` values.
pub fn cells_from_f32(raw: &[f32]) -> Vec<CoarseCell> {
    let mut out = Vec::with_capacity(raw.len() / 8);
    for c in raw.as_chunks::<8>().0 {
        out.push(CoarseCell {
            fx0: c[0],
            fy0: c[1],
            fx1: c[2],
            fy1: c[3],
            tex_grad: c[4],
            diff_mad: c[5],
            valid: c[6],
            warped_diff: c[7],
        });
    }
    out
}

/// Tunable thresholds for [`PanDetector`].
#[derive(Clone, Copy, Debug)]
pub struct PanConfig {
    /// Frame-pair luma/RGB MAD below which the pair is treated as a duplicate frame (skipped).
    pub dup_mad: f32,
    /// Minimum MAD to accept a non-static pair (rejects RIFE INT8 DC bias on static shots).
    pub min_mad: f32,
    /// MAD above which the pair is classified as a cut (resets hysteresis immediately).
    pub cut_mad: f32,
    /// Primary per-cell texture gradient threshold (8-bit units).
    pub tex_min: f32,
    /// Minimum RMS camera displacement `m_cam` in internal pixels.
    pub m_cam_min: f32,
    /// Upper bound on `m_cam / max(mad, 0.5)` to reject hallucinated motion on flat shots.
    pub mmad_max: f32,
    /// Minimum fraction of textured cells matching the 4-DOF model within `max(1.0, 0.25 * pm)`.
    pub inlier_min: f32,
    /// Maximum fraction of textured cells that appear still while the model predicts motion.
    pub still_bg_max: f32,
    /// Maximum fraction of low-contrast (`tex_grad >= 0.75`) cells that appear still while the
    /// model predicts motion (catches dark static walls dropped by `tex_min`).
    pub still_bg_lowtex_max: f32,
    /// Minimum number of quadrants (out of 4) with `>= 3` textured cells and `>= 25%` inliers.
    pub quad_min: u8,
    /// Optional directional parallax fallback agreement (`> 1.0` disables the fallback).
    pub dir_agree_min: f32,
    /// Minimum cosine similarity between consecutive 4D isometric motion vectors.
    pub temp_cos_min: f32,
    /// Consecutive coherent pan pairs required to enter active pan state.
    pub min_run: u32,
    /// Number of deterministic 2-point RANSAC trials.
    pub ransac_iters: usize,
    /// Maximum strided sample count used during RANSAC scoring.
    pub max_ransac_samples: usize,
    /// Maximum strided sample count used during Huber IRLS refinement.
    pub max_irls_samples: usize,
}

impl Default for PanConfig {
    fn default() -> Self {
        Self {
            dup_mad: 0.35,
            min_mad: 0.50,
            cut_mad: 38.0,
            tex_min: 2.5,
            m_cam_min: 1.0,
            mmad_max: 10.0,
            inlier_min: 0.38,
            still_bg_max: 0.18,
            still_bg_lowtex_max: 0.26,
            quad_min: 3,
            dir_agree_min: 0.55,
            temp_cos_min: 0.75,
            min_run: 2,
            ransac_iters: 48,
            max_ransac_samples: 128,
            max_irls_samples: 160,
        }
    }
}

/// Detection outcome and estimated camera displacement field for one frame pair.
#[derive(Clone, Copy, Debug, Default)]
pub struct PanEstimate {
    pub is_dup: bool,
    pub is_cut: bool,
    pub pair_pan: bool,
    pub is_pan: bool,
    pub run: u32,
    pub m_cam: f32,
    pub mad: f32,
    pub wdiff_med: f32,
    pub inlier_frac_15: f32,
    pub inlier_frac_25: f32,
    pub a_still_bg: f32,
    pub a_still_bg_lowtex: f32,
    pub quad_ok_25: u8,
    pub dir_agree_frac: f32,
    pub dir_quad_ok: u8,
    pub valid_textured: u32,
    /// `[tx, ty, s, r]` in normalized `[-1, 1]^2` coordinates.
    pub sim4: [f32; 4],
    /// `(h0, h1, h2, h3, h4, h5)` in internal pixel coordinates matching `RifePanParams::h_cam`.
    pub h_cam: [f32; 6],
    /// Global source-pixel translation `[tx, ty]` for `Steady` / `LockOnly` camera-path tracking
    /// when `!is_cut && !is_dup && n_tex >= 12` with spatial consensus (including `dup_mad <= mad < min_mad`).
    pub global_xy: [f32; 2],
    /// Estimated shot noise floor in 8-bit levels (`[0.0, 20.0]`).
    pub sigma_bg: f32,
}

#[derive(Clone, Copy, Debug, Default)]
struct Sample {
    x: f32,
    y: f32,
    u: f32,
    v: f32,
}

#[derive(Clone, Copy, Debug, Default)]
struct TexSample {
    x: f32,
    y: f32,
    u: f32,
    v: f32,
    mag2: f32,
    diff_mad: f32,
    tex_grad: f32,
    quad: u8,
}

#[derive(Clone, Copy, Debug, Default)]
struct FitMetrics {
    sim4: [f32; 4],
    m_cam: f32,
    inlier_frac_15: f32,
    inlier_frac_25: f32,
    a_still_bg: f32,
    dir_agree_frac: f32,
    quad_ok_25: u8,
    dir_quad_ok: u8,
    h_cam: [f32; 6],
}

#[derive(Clone, Copy, Debug, Default)]
struct SigmaSample {
    x: f32,
    y: f32,
    u: f32,
    v: f32,
    tex_grad: f32,
    warped_diff: f32,
}

/// Stateful per-stream pan detector with zero steady-state allocations.
pub struct PanDetector {
    cfg: PanConfig,
    run: u32,
    prev_w: Option<[f32; 4]>,
    in_pan: bool,
    miss_streak: u8,
    /// Last four pairs, newest in bit 0: 1 = the picture was repeated.
    dup_history: u8,
    /// Time from one picture of the file to the next (0 = unknown).
    step_ns: i64,
    tex_buf: Vec<TexSample>,
    hi_tex_buf: Vec<TexSample>,
    rx: Vec<f32>,
    ry: Vec<f32>,
    ru: Vec<f32>,
    rv: Vec<f32>,
    irls_buf: Vec<Sample>,
    irls_w: Vec<f32>,
    sigma_buf: Vec<SigmaSample>,
    lowtex_still_xy: Vec<(f32, f32)>,
    wdiff_scratch: Vec<f32>,
}

impl PanDetector {
    pub fn new(cfg: PanConfig) -> Self {
        let r_cap = cfg.max_ransac_samples.max(16);
        let i_cap = cfg.max_irls_samples.max(16);
        Self {
            cfg,
            run: 0,
            prev_w: None,
            in_pan: false,
            miss_streak: 0,
            dup_history: 0,
            step_ns: 0,
            tex_buf: Vec::with_capacity(4096),
            hi_tex_buf: Vec::with_capacity(2048),
            rx: Vec::with_capacity(r_cap),
            ry: Vec::with_capacity(r_cap),
            ru: Vec::with_capacity(r_cap),
            rv: Vec::with_capacity(r_cap),
            irls_buf: Vec::with_capacity(i_cap),
            irls_w: Vec::with_capacity(i_cap),
            sigma_buf: Vec::with_capacity(128),
            lowtex_still_xy: Vec::with_capacity(2048),
            wdiff_scratch: Vec::with_capacity(128),
        }
    }

    pub fn config(&self) -> PanConfig {
        self.cfg
    }

    pub fn reset(&mut self) {
        self.run = 0;
        self.prev_w = None;
        self.in_pan = false;
        self.miss_streak = 0;
        self.dup_history = 0;
    }

    /// The file's own time from one picture to the next, never the span of a pair, which grows over repeats.
    pub fn set_step_ns(&mut self, ns: i64) {
        self.step_ns = ns;
    }

    /// A picture of the file repeated the one before. At film and TV rates a camera move brings a new picture
    /// every time; whole-picture repeats mean a drawing on twos or threes, whose motion is the character's.
    /// Faster files repeat pictures by themselves (24 fps carried in 60), so the rule stays off there.
    /// `detect_pair` calls it for the repeats it finds; the caller does for those it skipped.
    pub fn note_repeat(&mut self) {
        self.dup_history = (self.dup_history << 1 | 1) & 0xf;
        // One repeat in five is 3:2 pulldown inside a real pan; two in four is a drawing on twos.
        if self.step_ns >= 30_000_000 && (!self.in_pan || self.dup_history.count_ones() >= 2) {
            self.run = 0;
            self.prev_w = None;
            self.in_pan = false;
            self.miss_streak = 0;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn scan_grid(
        &mut self,
        cells: &[CoarseCell],
        gw: usize,
        gh: usize,
        cx0: f32,
        cy0: f32,
        inv_hx: f32,
        inv_hy: f32,
        step: usize,
        cell_step: u32,
        tex_thresh: f32,
        flow_scale: f32,
    ) -> (f32, u32, u32, f32) {
        self.tex_buf.clear();
        self.sigma_buf.clear();
        self.lowtex_still_xy.clear();
        let hm = gh / 2;
        let wm = gw / 2;
        let est_cells = gw.div_ceil(step) * gh.div_ceil(step);
        let sig_stride = (est_cells / 128).max(1);
        let lt_stride = if est_cells > 2048 {
            (est_cells / 2048).max(1)
        } else {
            1
        };
        let cell_px = cell_step as f32 * 8.0;
        let step_x_dx = (step as f32 * cell_px) * inv_hx;
        let x_start = (3.5 - cx0) * inv_hx;

        let mut mad_sum = 0.0f32;
        let mut valid_cnt = 0u32;
        let mut lowtex_valid = 0u32;
        let mut lowtex_mad_sum = 0.0f32;
        let mut lowtex_all_cnt = 0u32;
        let mut sig_rem = 1usize;
        let mut lt_rem = 1usize;

        for cy in (0..gh).step_by(step) {
            let row = &cells[cy * gw..cy * gw + gw];
            let qy = u8::from(cy >= hm) * 2;
            let y = (cy as f32 * cell_px + 3.5 - cy0) * inv_hy;
            let mut x = x_start;
            for cx in (0..gw).step_by(step) {
                let c = &row[cx];
                if c.valid > 0.5 {
                    mad_sum += c.diff_mad;
                    valid_cnt += 1;
                    if c.tex_grad < tex_thresh {
                        lowtex_mad_sum += c.diff_mad;
                        lowtex_all_cnt += 1;
                    }

                    let u = (c.fx1 - c.fx0) * flow_scale;
                    let v = (c.fy1 - c.fy0) * flow_scale;
                    let mag2 = u * u + v * v;

                    sig_rem -= 1;
                    if sig_rem == 0 {
                        sig_rem = sig_stride;
                        if self.sigma_buf.len() < 128 {
                            self.sigma_buf.push(SigmaSample {
                                x,
                                y,
                                u,
                                v,
                                tex_grad: c.tex_grad,
                                warped_diff: c.warped_diff,
                            });
                        }
                    }

                    if c.tex_grad >= 0.75 {
                        lt_rem -= 1;
                        if lt_rem == 0 {
                            lt_rem = lt_stride;
                            lowtex_valid += 1;
                            if mag2 < 0.25 && c.diff_mad < 1.5 && self.lowtex_still_xy.len() < 2048
                            {
                                self.lowtex_still_xy.push((x, y));
                            }
                        }
                        if c.tex_grad >= tex_thresh {
                            self.tex_buf.push(TexSample {
                                x,
                                y,
                                u,
                                v,
                                mag2,
                                diff_mad: c.diff_mad,
                                tex_grad: c.tex_grad,
                                quad: qy + u8::from(cx >= wm),
                            });
                        }
                    }
                }
                x += step_x_dx;
            }
        }
        let mad = if valid_cnt > 0 {
            mad_sum / valid_cnt as f32
        } else {
            0.0
        };
        let lowtex_mad = if lowtex_all_cnt > 0 {
            lowtex_mad_sum / lowtex_all_cnt as f32
        } else {
            0.0
        };
        (mad, valid_cnt, lowtex_valid, lowtex_mad)
    }

    /// Classifies one frame pair from `extract_s8_flow` output (`gw * gh` cells) at 1x scale.
    pub fn detect_pair(
        &mut self,
        cells: &[CoarseCell],
        gw: u32,
        gh: u32,
        iw: u32,
        ih: u32,
    ) -> PanEstimate {
        self.detect_pair_scaled(cells, gw, gh, iw, ih, 1)
    }

    /// Classifies one frame pair from `extract_s8_flow`, scaling flow to source-equivalent units
    /// for thresholds when `internal_scale > 1` while returning `h_cam` in internal pixel units.
    pub fn detect_pair_scaled(
        &mut self,
        cells: &[CoarseCell],
        gw: u32,
        gh: u32,
        iw: u32,
        ih: u32,
        internal_scale: u32,
    ) -> PanEstimate {
        let flow_scale = internal_scale.max(1) as f32;
        let mut out = PanEstimate::default();
        let total = (gw as usize).saturating_mul(gh as usize);
        if total == 0 || cells.len() < total || iw == 0 || ih == 0 {
            self.reset();
            return out;
        }
        let cells = &cells[..total];
        let gwu = gw as usize;
        let ghu = gh as usize;
        let cx0 = 0.5 * iw as f32;
        let cy0 = 0.5 * ih as f32;
        let inv_hx = 1.0 / cx0.max(1.0);
        let inv_hy = 1.0 / cy0.max(1.0);

        let pw = iw.div_ceil(64) * 64;
        let ph = ih.div_ceil(64) * 64;
        let full_gw = pw / 8;
        let full_gh = ph / 8;
        let gpu_step = coarse_flow_step(pw, ph);
        let cell_step = if gw >= iw / 8 {
            1
        } else if gw == full_gw.div_ceil(gpu_step) && gh == full_gh.div_ceil(gpu_step) {
            gpu_step
        } else {
            ((full_gw + gw / 2) / gw).max(1)
        };

        // Single-pass 2D strided scan (step=1 directly on compact GPU grids <= 1100 cells).
        let step = ((total as f32 / 1500.0).sqrt().ceil() as usize).max(1);
        let (mut mad, mut valid_cnt, mut lowtex_valid, mut lowtex_mad) = self.scan_grid(
            cells,
            gwu,
            ghu,
            cx0,
            cy0,
            inv_hx,
            inv_hy,
            step,
            cell_step,
            self.cfg.tex_min,
            flow_scale,
        );
        if self.tex_buf.len() < 48 && step > 1 {
            let step2 = (step / 2).max(1);
            (mad, valid_cnt, lowtex_valid, lowtex_mad) = self.scan_grid(
                cells,
                gwu,
                ghu,
                cx0,
                cy0,
                inv_hx,
                inv_hy,
                step2,
                cell_step,
                self.cfg.tex_min,
                flow_scale,
            );
        }
        if valid_cnt == 0 {
            self.reset();
            return out;
        }

        let wdiff_med = median_warped_diff(&self.sigma_buf, &mut self.wdiff_scratch);
        out.mad = mad;
        out.wdiff_med = wdiff_med;

        // Invariant 1: duplicate frames skip hysteresis; cuts/static frames reset immediately.
        if mad < self.cfg.dup_mad {
            out.is_dup = true;
            self.note_repeat();
            out.is_pan = self.in_pan;
            out.run = self.run;
            out.sigma_bg = estimate_sigma_bg(&self.sigma_buf, &mut self.wdiff_scratch, None);
            return out;
        }
        self.dup_history = (self.dup_history << 1) & 0xf;
        // Warped-residual cut guard: high-contrast ink tilts can have mad > cut_mad while
        // still matching cleanly after flow warp (low wdiff_med).
        if mad > self.cfg.cut_mad && (wdiff_med > 0.55 * mad || wdiff_med > 18.0) {
            self.reset();
            out.is_cut = true;
            return out;
        }
        if self.tex_buf.len() < 16 {
            (mad, valid_cnt, lowtex_valid, lowtex_mad) = self.scan_grid(
                cells, gwu, ghu, cx0, cy0, inv_hx, inv_hy, 1, cell_step, 1.0, flow_scale,
            );
            out.mad = mad;
            if valid_cnt == 0 {
                self.reset();
                return out;
            }
        }
        let n_tex = self.tex_buf.len();
        out.valid_textured = n_tex as u32;
        if mad < self.cfg.min_mad || n_tex < 12 {
            if n_tex >= 12 {
                let fit_g = self.fit_sim_and_metrics(false, cx0, cy0, inv_hx, inv_hy, flow_scale);
                out.global_xy = global_xy_from(&fit_g, mad, self.cfg.mmad_max);
            }
            self.reset();
            out.sigma_bg = estimate_sigma_bg(&self.sigma_buf, &mut self.wdiff_scratch, None);
            return out;
        }

        // Build compact SoA sample buffers + 4-DOF similarity RANSAC + Huber IRLS + 6-DOF polish.
        let fit = self.fit_sim_and_metrics(false, cx0, cy0, inv_hx, inv_hy, flow_scale);
        let [tx, ty, s, r] = fit.sim4;
        let m_cam = fit.m_cam;
        out.sim4 = fit.sim4;
        out.m_cam = m_cam;
        out.inlier_frac_15 = fit.inlier_frac_15;
        out.inlier_frac_25 = fit.inlier_frac_25;
        out.a_still_bg = fit.a_still_bg;
        out.dir_agree_frac = fit.dir_agree_frac;
        out.quad_ok_25 = fit.quad_ok_25;
        out.dir_quad_ok = fit.dir_quad_ok;
        out.h_cam = fit.h_cam;

        // Low-contrast still-background veto (catches dark static walls dropped by tex_min).
        let mut lowtex_still = 0u32;
        for &(x, y) in &self.lowtex_still_xy {
            let pu = tx + s * x - r * y;
            let pv = ty + r * x + s * y;
            if pu * pu + pv * pv >= 0.4225 {
                lowtex_still += 1;
            }
        }
        out.a_still_bg_lowtex = if lowtex_valid > 0 {
            lowtex_still as f32 / lowtex_valid as f32
        } else {
            0.0
        };

        // Estimate shot noise floor sigma_bg from cached sigma_buf (zero rescan of cells).
        out.sigma_bg = estimate_sigma_bg(&self.sigma_buf, &mut self.wdiff_scratch, Some(out.sim4));

        // Invariants 2 & 3: speed/MAD sanity + spatial consensus + still-BG vetoes.
        let motion_ok = m_cam >= self.cfg.m_cam_min && (m_cam / mad.max(0.5)) <= self.cfg.mmad_max;
        let primary_ok =
            out.inlier_frac_25 >= self.cfg.inlier_min && out.quad_ok_25 >= self.cfg.quad_min;
        let parallax_ok = self.cfg.dir_agree_min <= 1.0
            && out.quad_ok_25 >= self.cfg.quad_min
            && out.inlier_frac_25 >= 0.25
            && out.dir_agree_frac >= self.cfg.dir_agree_min
            && out.dir_quad_ok >= 3
            && out.a_still_bg <= 0.03
            && wdiff_med <= 0.45 * mad.max(0.5);
        // Strong multi-quadrant camera pans can retain a static painted wall on one side (~20-30%
        // of cells) once FP16 removes INT8 DC bias on zero-flow backdrop cells.
        let strong_pan_static_wall = primary_ok
            && m_cam >= 6.0
            && mad >= 5.0
            && out.inlier_frac_25 >= 0.45
            && out.quad_ok_25 >= 3
            && out.a_still_bg <= 0.30
            && out.a_still_bg_lowtex <= 0.36;
        let still_ok = (out.a_still_bg <= self.cfg.still_bg_max
            && out.a_still_bg_lowtex <= self.cfg.still_bg_lowtex_max)
            || strong_pan_static_wall;
        let spatial_ok = still_ok && (primary_ok || parallax_ok);
        // Slow radial push-in / zoom across all 4 quadrants.
        let radial_zoom_ok = m_cam >= 0.45
            && (m_cam / mad.max(0.5)) <= self.cfg.mmad_max
            && s.abs() >= 0.45
            && s.abs() >= 2.0 * r.abs()
            && out.quad_ok_25 >= 4
            && out.inlier_frac_25 >= 0.50
            && out.a_still_bg <= 0.15
            && out.a_still_bg_lowtex <= 0.30
            && wdiff_med <= 0.45 * mad.max(0.5);
        let mut pair_pan = (motion_ok && spatial_ok) || radial_zoom_ok;
        let mut adopted_sim = fit.sim4;

        // High-texture refinement (only when primary failed): isolates real structure in heavy
        // grain flooding tex_min=2.5 and in dark sky / dim FP16 zero-flow flat-void scenes.
        if !pair_pan {
            let tex_frac = n_tex as f32 / valid_cnt as f32;
            let grain_pre = tex_frac >= 0.80
                && out.sigma_bg >= 1.5
                && out.a_still_bg_lowtex <= self.cfg.still_bg_lowtex_max;
            let flat_void_pre = motion_ok
                && primary_ok
                && out.a_still_bg_lowtex > self.cfg.still_bg_lowtex_max
                && tex_frac <= 0.40
                && lowtex_mad <= 1.6
                && mad >= 1.5;
            if grain_pre || flat_void_pre {
                self.hi_tex_buf.clear();
                let mut hi_q = [0u32; 4];
                for &p in &self.tex_buf {
                    if p.tex_grad >= 10.0 {
                        hi_q[usize::from(p.quad)] += 1;
                        self.hi_tex_buf.push(p);
                    }
                }
                let hi_quad_count = hi_q.iter().filter(|&&c| c >= 3).count() as u8;
                let grain_flood =
                    grain_pre && self.hi_tex_buf.len() >= 48 && self.hi_tex_buf.len() * 2 <= n_tex;
                let flat_void_ready = flat_void_pre && self.hi_tex_buf.len() >= 20;
                if hi_quad_count >= 3 && (grain_flood || flat_void_ready) {
                    let hi = self.fit_sim_and_metrics(true, cx0, cy0, inv_hx, inv_hy, flow_scale);
                    let hi_ratio_ok = (hi.m_cam / mad.max(0.5)) <= self.cfg.mmad_max;
                    let hi_wdiff_ok = wdiff_med <= 0.45 * mad.max(0.5);
                    let grain_hi_ok = grain_flood
                        && hi.m_cam >= self.cfg.m_cam_min
                        && hi_ratio_ok
                        && hi.inlier_frac_25 >= self.cfg.inlier_min
                        && hi.quad_ok_25 >= 3
                        && hi.a_still_bg <= self.cfg.still_bg_max
                        && hi_wdiff_ok;
                    let flat_void_hi_ok = flat_void_ready
                        && hi.m_cam >= self.cfg.m_cam_min
                        && hi_ratio_ok
                        && hi.inlier_frac_25 >= 0.70
                        && hi.quad_ok_25 >= 3
                        && hi.a_still_bg <= 0.18
                        && hi_wdiff_ok;
                    if grain_hi_ok || flat_void_hi_ok {
                        out.sim4 = hi.sim4;
                        out.m_cam = hi.m_cam;
                        out.inlier_frac_15 = hi.inlier_frac_15;
                        out.inlier_frac_25 = hi.inlier_frac_25;
                        out.a_still_bg = hi.a_still_bg;
                        out.dir_agree_frac = hi.dir_agree_frac;
                        out.quad_ok_25 = hi.quad_ok_25;
                        out.dir_quad_ok = hi.dir_quad_ok;
                        out.h_cam = hi.h_cam;
                        out.sigma_bg = estimate_sigma_bg(
                            &self.sigma_buf,
                            &mut self.wdiff_scratch,
                            Some(hi.sim4),
                        );
                        adopted_sim = hi.sim4;
                        pair_pan = true;
                    }
                }
            }
        }
        out.pair_pan = pair_pan;
        out.global_xy = global_xy_from(
            &FitMetrics {
                sim4: out.sim4,
                m_cam: out.m_cam,
                inlier_frac_25: out.inlier_frac_25,
                a_still_bg: out.a_still_bg,
                quad_ok_25: out.quad_ok_25,
                ..FitMetrics::default()
            },
            out.mad,
            self.cfg.mmad_max,
        );

        // Invariant 4: 4D isometric temporal coherence with bounded 1-pair exit hysteresis.
        let [atx, aty, as_, ar] = adopted_sim;
        let w = [atx, aty, as_ * SQRT_2_3, ar * SQRT_2_3];
        let eff_m_cam = out.m_cam;
        if pair_pan {
            let coherent = self
                .prev_w
                .is_some_and(|pw| cos_4d(pw, w) >= self.cfg.temp_cos_min);
            if coherent {
                self.run += 1;
            } else {
                self.run = 1;
            }
            self.prev_w = Some(w);
            self.miss_streak = 0;
            self.in_pan = self.run >= self.cfg.min_run;
        } else if self.in_pan
            && !out.is_cut
            && !out.is_dup
            && self.miss_streak == 0
            && eff_m_cam >= 0.7 * self.cfg.m_cam_min
            && out.a_still_bg <= 0.35
            && out.a_still_bg_lowtex <= 0.45
            && self.prev_w.is_some_and(|pw| cos_4d(pw, w) >= 0.70)
        {
            self.miss_streak = 1;
        } else {
            self.reset();
        }
        out.run = self.run;
        out.is_pan = self.in_pan;
        out
    }

    fn fit_sim_and_metrics(
        &mut self,
        use_hi: bool,
        cx0: f32,
        cy0: f32,
        inv_hx: f32,
        inv_hy: f32,
        flow_scale: f32,
    ) -> FitMetrics {
        let buf = if use_hi {
            &self.hi_tex_buf
        } else {
            &self.tex_buf
        };
        let n_tex = buf.len();
        let r_cap = self.cfg.max_ransac_samples.max(16);
        let r_stride = n_tex.div_ceil(r_cap).max(1);
        self.rx.clear();
        self.ry.clear();
        self.ru.clear();
        self.rv.clear();
        for k in (0..n_tex).step_by(r_stride) {
            let p = buf[k];
            self.rx.push(p.x);
            self.ry.push(p.y);
            self.ru.push(p.u);
            self.rv.push(p.v);
        }

        // Direct 4-DOF similarity RANSAC (2-point minimal sample cannot shear; division-free SIMD).
        let nr = self.rx.len();
        let (rx, ry, ru, rv) = (
            &self.rx[..nr],
            &self.ry[..nr],
            &self.ru[..nr],
            &self.rv[..nr],
        );
        let nr64 = nr as u64;
        let early_exit_score = ((nr as u32) * 80) / 100;
        let mut rng = 0x9E37_79B9_7F4A_7C15u64 ^ (n_tex as u64);
        let mov_m2_min = 0.81 * self.cfg.m_cam_min * self.cfg.m_cam_min;
        let mut best_score = 0u32;
        let mut best_sim = [0.0f32; 4]; // [tx, ty, s, r]
        let mut best_mov_score = 0u32;
        let mut best_mov_sim = [0.0f32; 4];
        let eval_cand = |cand: [f32; 4],
                         best_score: &mut u32,
                         best_sim: &mut [f32; 4],
                         best_mov_score: &mut u32,
                         best_mov_sim: &mut [f32; 4]| {
            let score = score_sim(rx, ry, ru, rv, cand);
            if score > *best_score {
                *best_score = score;
                *best_sim = cand;
            }
            let m_cand2 = cand[0] * cand[0]
                + cand[1] * cand[1]
                + (2.0 / 3.0) * (cand[2] * cand[2] + cand[3] * cand[3]);
            if m_cand2 >= mov_m2_min && score > *best_mov_score {
                *best_mov_score = score;
                *best_mov_sim = cand;
            }
        };
        // Warm-start with previous coherent camera model and pure translation median (aligned copy).
        if let Some(pw) = self.prev_w {
            eval_cand(
                [pw[0], pw[1], pw[2] / SQRT_2_3, pw[3] / SQRT_2_3],
                &mut best_score,
                &mut best_sim,
                &mut best_mov_score,
                &mut best_mov_sim,
            );
        }
        if best_score < early_exit_score && nr > 0 {
            self.wdiff_scratch.clear();
            self.wdiff_scratch.extend_from_slice(ru);
            let med_u = median_f32(&mut self.wdiff_scratch);
            self.wdiff_scratch.clear();
            self.wdiff_scratch.extend_from_slice(rv);
            let med_v = median_f32(&mut self.wdiff_scratch);
            eval_cand(
                [med_u, med_v, 0.0, 0.0],
                &mut best_score,
                &mut best_sim,
                &mut best_mov_score,
                &mut best_mov_sim,
            );
        }
        if best_score < early_exit_score {
            for _ in 0..self.cfg.ransac_iters {
                let i = (((xorshift64(&mut rng) as u32) as u64 * nr64) >> 32) as usize;
                let mut j = (((xorshift64(&mut rng) as u32) as u64 * nr64) >> 32) as usize;
                if i == j {
                    j += 1;
                    if j == nr {
                        j = 0;
                    }
                }
                let (ax, ay, au, av) = (rx[i], ry[i], ru[i], rv[i]);
                let dx = rx[j] - ax;
                let dy = ry[j] - ay;
                let d2 = dx * dx + dy * dy;
                if d2 < 0.04 {
                    continue;
                }
                let du = ru[j] - au;
                let dv = rv[j] - av;
                let inv_d2 = 1.0 / d2;
                let s = (dx * du + dy * dv) * inv_d2;
                let r = (dx * dv - dy * du) * inv_d2;
                let tx = au - s * ax + r * ay;
                let ty = av - r * ax - s * ay;
                eval_cand(
                    [tx, ty, s, r],
                    &mut best_score,
                    &mut best_sim,
                    &mut best_mov_score,
                    &mut best_mov_sim,
                );
                if best_score >= early_exit_score {
                    break;
                }
            }
        }
        let m_best2 = best_sim[0] * best_sim[0]
            + best_sim[1] * best_sim[1]
            + (2.0 / 3.0) * (best_sim[2] * best_sim[2] + best_sim[3] * best_sim[3]);
        if m_best2 < self.cfg.m_cam_min * self.cfg.m_cam_min
            && best_mov_score >= ((nr as u32) * 35) / 100
            && (best_score < ((nr as u32) * 55) / 100 || candidate_quad_ok(buf, best_mov_sim) >= 3)
        {
            best_sim = best_mov_sim;
            best_score = best_mov_score;
        }

        // Build strided sample buffer for closed-form 3-step Huber IRLS.
        let i_cap = self.cfg.max_irls_samples.max(16);
        let i_stride = n_tex.div_ceil(i_cap).max(1);
        self.irls_buf.clear();
        self.irls_w.clear();
        let mut init_inliers = 0usize;
        let [mut tx, mut ty, mut s, mut r] = best_sim;
        for k in (0..n_tex).step_by(i_stride) {
            let t = buf[k];
            let p = Sample {
                x: t.x,
                y: t.y,
                u: t.u,
                v: t.v,
            };
            let pu = tx + s * p.x - r * p.y;
            let pv = ty + r * p.x + s * p.y;
            let pm2 = pu * pu + pv * pv;
            let thr2 = (0.0625 * pm2).max(1.0);
            let ex = pu - p.u;
            let ey = pv - p.v;
            let err2 = ex * ex + ey * ey;
            let w = if best_score > 0 && err2 <= thr2 {
                init_inliers += 1;
                1.0
            } else {
                0.0
            };
            self.irls_buf.push(p);
            self.irls_w.push(w);
        }
        if init_inliers < 6 {
            self.irls_w.fill(1.0);
            s = 0.0;
            r = 0.0;
            tx = median_f32(&mut self.ru[..nr]);
            ty = median_f32(&mut self.rv[..nr]);
        }

        // Closed-form centered 4-DOF Huber IRLS (3 steps, zero matrix inversion, zero hypot).
        for iter in 0..3 {
            let mut ws = 0.0f32;
            let (mut xb, mut yb, mut ub, mut vb) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for (p, &w) in self.irls_buf.iter().zip(&self.irls_w) {
                if w <= 0.0 {
                    continue;
                }
                ws += w;
                xb += w * p.x;
                yb += w * p.y;
                ub += w * p.u;
                vb += w * p.v;
            }
            if ws <= 1e-6 {
                break;
            }
            let inv_w = 1.0 / ws;
            xb *= inv_w;
            yb *= inv_w;
            ub *= inv_w;
            vb *= inv_w;

            let (mut den, mut ns, mut nr_num) = (0.0f32, 0.0f32, 0.0f32);
            for (p, &w) in self.irls_buf.iter().zip(&self.irls_w) {
                if w <= 0.0 {
                    continue;
                }
                let dx = p.x - xb;
                let dy = p.y - yb;
                let du = p.u - ub;
                let dv = p.v - vb;
                den += w * (dx * dx + dy * dy);
                ns += w * (dx * du + dy * dv);
                nr_num += w * (dx * dv - dy * du);
            }
            let (sn, rn) = if den > 1e-4 {
                (ns / den, nr_num / den)
            } else {
                (0.0, 0.0)
            };
            tx = ub - sn * xb + rn * yb;
            ty = vb - rn * xb - sn * yb;
            s = sn;
            r = rn;

            if iter < 2 {
                for (p, w) in self.irls_buf.iter().zip(&mut self.irls_w) {
                    let pu = tx + s * p.x - r * p.y;
                    let pv = ty + r * p.x + s * p.y;
                    let pm2 = pu * pu + pv * pv;
                    let delta2 = (0.04 * pm2).max(0.5625);
                    let ex = pu - p.u;
                    let ey = pv - p.v;
                    let err2 = ex * ex + ey * ey;
                    *w = if err2 <= delta2 {
                        1.0
                    } else if err2 <= 4.0 * delta2 {
                        (delta2 / err2).sqrt()
                    } else {
                        0.0
                    };
                }
            }
        }

        // Exact L2 RMS displacement over [-1, 1]^2.
        let m_cam = (tx * tx + ty * ty + (2.0 / 3.0) * (s * s + r * r)).sqrt();

        // Metric pass over compact textured samples + normal matrix for guarded 6-DOF polish.
        let mut inl15 = 0u32;
        let mut inl25 = 0u32;
        let mut still_bg = 0u32;
        let mut dir_ok = 0u32;
        let mut q_tex = [0u32; 4];
        let mut q_inl25 = [0u32; 4];
        let mut q_dir = [0u32; 4];

        let (mut a00f, mut a01f, mut a02f, mut a11f, mut a12f, mut a22f) =
            (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut bu0f, mut bu1f, mut bu2f) = (0.0f32, 0.0f32, 0.0f32);
        let (mut bv0f, mut bv1f, mut bv2f) = (0.0f32, 0.0f32, 0.0f32);

        for p in buf {
            let q = usize::from(p.quad);
            q_tex[q] += 1;

            let pu = tx + s * p.x - r * p.y;
            let pv = ty + r * p.x + s * p.y;
            let pm2 = pu * pu + pv * pv;
            let ex = pu - p.u;
            let ey = pv - p.v;
            let err2 = ex * ex + ey * ey;

            if err2 <= (0.0225 * pm2).max(0.5625) {
                inl15 += 1;
            }
            if err2 <= (0.0625 * pm2).max(1.0) {
                inl25 += 1;
                q_inl25[q] += 1;
                let delta2 = (0.04 * pm2).max(0.5625);
                let hw = if err2 <= delta2 {
                    1.0
                } else {
                    (delta2 / err2).sqrt()
                };
                let hx = hw * p.x;
                let hy = hw * p.y;
                a00f += hw;
                a01f += hx;
                a02f += hy;
                a11f += hx * p.x;
                a12f += hx * p.y;
                a22f += hy * p.y;
                bu0f += hw * p.u;
                bu1f += hx * p.u;
                bu2f += hy * p.u;
                bv0f += hw * p.v;
                bv1f += hx * p.v;
                bv2f += hy * p.v;
            }
            if p.mag2 < 0.1225 && p.diff_mad < 3.0 && pm2 >= 0.4225 {
                still_bg += 1;
            }
            if pm2 >= 0.64 && p.mag2 >= 0.16 && p.mag2 >= 0.1225 * pm2 && p.mag2 <= 9.0 * pm2 {
                let dot = p.u * pu + p.v * pv;
                if dot > 0.0 && dot * dot >= 0.64 * p.mag2 * pm2 {
                    dir_ok += 1;
                    q_dir[q] += 1;
                }
            }
        }
        let (a00, a01, a02, a11, a12, a22) = (
            f64::from(a00f),
            f64::from(a01f),
            f64::from(a02f),
            f64::from(a11f),
            f64::from(a12f),
            f64::from(a22f),
        );
        let (bu0, bu1, bu2) = (f64::from(bu0f), f64::from(bu1f), f64::from(bu2f));
        let (bv0, bv1, bv2) = (f64::from(bv0f), f64::from(bv1f), f64::from(bv2f));

        let inv_ntex = 1.0 / n_tex as f32;
        let mut quad_ok_25 = 0u8;
        let mut dir_quad_ok = 0u8;
        for q in 0..4 {
            if q_tex[q] >= 3 {
                let qt = q_tex[q] as f32;
                if q_inl25[q] as f32 / qt >= 0.25 {
                    quad_ok_25 += 1;
                }
                if q_dir[q] as f32 / qt >= 0.35 {
                    dir_quad_ok += 1;
                }
            }
        }

        // Guarded 6-DOF affine polish on similarity inliers -> pixel-space h_cam.
        let (mut txn, mut a11n, mut a12n, mut tyn, mut a21n, mut a22n) = (tx, s, -r, ty, r, s);
        if inl25 >= 6 {
            let det = a00 * (a11 * a22 - a12 * a12) - a01 * (a01 * a22 - a12 * a02)
                + a02 * (a01 * a12 - a11 * a02);
            if det.abs() > 1e-4 {
                let inv_det = 1.0 / det;
                let solve = |b0: f64, b1: f64, b2: f64| -> (f64, f64, f64) {
                    let d0 = b0 * (a11 * a22 - a12 * a12) - a01 * (b1 * a22 - a12 * b2)
                        + a02 * (b1 * a12 - a11 * b2);
                    let d1 = a00 * (b1 * a22 - a12 * b2) - b0 * (a01 * a22 - a12 * a02)
                        + a02 * (a01 * b2 - b1 * a02);
                    let d2 = a00 * (a11 * b2 - b1 * a12) - a01 * (a01 * b2 - b1 * a02)
                        + b0 * (a01 * a12 - a11 * a02);
                    (d0 * inv_det, d1 * inv_det, d2 * inv_det)
                };
                let (ptx, p11, p12) = solve(bu0, bu1, bu2);
                let (pty, p21, p22) = solve(bv0, bv1, bv2);
                let non_sim = ((p11 - p22) * (p11 - p22) + (p12 + p21) * (p12 + p21)).sqrt() as f32
                    / m_cam.max(1.0);
                if non_sim <= 0.25
                    && ptx.is_finite()
                    && p11.is_finite()
                    && p12.is_finite()
                    && pty.is_finite()
                    && p21.is_finite()
                    && p22.is_finite()
                {
                    txn = ptx as f32;
                    a11n = p11 as f32;
                    a12n = p12 as f32;
                    tyn = pty as f32;
                    a21n = p21 as f32;
                    a22n = p22 as f32;
                }
            }
        }
        let h0 = a11n * inv_hx;
        let h1 = a12n * inv_hy;
        let h2 = txn - h0 * cx0 - h1 * cy0;
        let h3 = a21n * inv_hx;
        let h4 = a22n * inv_hy;
        let h5 = tyn - h3 * cx0 - h4 * cy0;
        let inv_scale = 1.0 / flow_scale;

        FitMetrics {
            sim4: [tx, ty, s, r],
            m_cam,
            inlier_frac_15: inl15 as f32 * inv_ntex,
            inlier_frac_25: inl25 as f32 * inv_ntex,
            a_still_bg: still_bg as f32 * inv_ntex,
            dir_agree_frac: dir_ok as f32 * inv_ntex,
            quad_ok_25,
            dir_quad_ok,
            h_cam: [
                h0 * inv_scale,
                h1 * inv_scale,
                h2 * inv_scale,
                h3 * inv_scale,
                h4 * inv_scale,
                h5 * inv_scale,
            ],
        }
    }
}

#[inline]
fn score_sim(rx: &[f32], ry: &[f32], ru: &[f32], rv: &[f32], sim: [f32; 4]) -> u32 {
    let [tx, ty, s, r] = sim;
    let nr = rx.len();
    let n4 = nr & !3;
    let mut acc = [0u32; 4];
    let mut k = 0usize;
    while k < n4 {
        for (m, slot) in acc.iter_mut().enumerate() {
            let idx = k + m;
            let x = rx[idx];
            let y = ry[idx];
            let pu = tx + s * x - r * y;
            let pv = ty + r * x + s * y;
            let pm2 = pu * pu + pv * pv;
            let thr2 = (0.0625 * pm2).max(1.0);
            let ex = pu - ru[idx];
            let ey = pv - rv[idx];
            let err2 = ex * ex + ey * ey;
            *slot += u32::from(err2 < thr2);
        }
        k += 4;
    }
    let mut score = acc[0] + acc[1] + acc[2] + acc[3];
    while k < nr {
        let x = rx[k];
        let y = ry[k];
        let pu = tx + s * x - r * y;
        let pv = ty + r * x + s * y;
        let pm2 = pu * pu + pv * pv;
        let thr2 = (0.0625 * pm2).max(1.0);
        let ex = pu - ru[k];
        let ey = pv - rv[k];
        let err2 = ex * ex + ey * ey;
        score += u32::from(err2 < thr2);
        k += 1;
    }
    score
}

fn candidate_quad_ok(tex_buf: &[TexSample], sim: [f32; 4]) -> u8 {
    let [tx, ty, s, r] = sim;
    let mut q_tex = [0u32; 4];
    let mut q_inl = [0u32; 4];
    for p in tex_buf {
        let q = usize::from(p.quad);
        q_tex[q] += 1;
        let pu = tx + s * p.x - r * p.y;
        let pv = ty + r * p.x + s * p.y;
        let pm2 = pu * pu + pv * pv;
        let ex = pu - p.u;
        let ey = pv - p.v;
        if ex * ex + ey * ey <= (0.0625 * pm2).max(1.0) {
            q_inl[q] += 1;
        }
    }
    let mut ok = 0u8;
    for q in 0..4 {
        if q_tex[q] >= 3 && q_inl[q] * 4 >= q_tex[q] {
            ok += 1;
        }
    }
    ok
}

#[inline]
fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

#[inline]
fn cos_4d(a: [f32; 4], b: [f32; 4]) -> f32 {
    let na2 = a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + a[3] * a[3];
    let nb2 = b[0] * b[0] + b[1] * b[1] + b[2] * b[2] + b[3] * b[3];
    if na2 < 1e-12 || nb2 < 1e-12 {
        return 0.0;
    }
    let dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    dot / (na2 * nb2).sqrt()
}

fn median_f32(buf: &mut [f32]) -> f32 {
    if buf.is_empty() {
        return 0.0;
    }
    let mid = buf.len() / 2;
    buf.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    buf[mid]
}

fn median_warped_diff(sigma_buf: &[SigmaSample], scratch: &mut Vec<f32>) -> f32 {
    scratch.clear();
    for s in sigma_buf {
        scratch.push(s.warped_diff);
    }
    median_f32(scratch)
}

/// Estimates `sigma_bg` (8-bit levels, `[0.0, 20.0]`) as the median of `warped_diff` over cached
/// strided valid samples (preferring low-texture inlier cells to ignore foreground edges).
fn estimate_sigma_bg(
    sigma_buf: &[SigmaSample],
    scratch: &mut Vec<f32>,
    sim: Option<[f32; 4]>,
) -> f32 {
    scratch.clear();
    if let Some([tx, ty, s, r]) = sim {
        for p in sigma_buf {
            if p.tex_grad >= 15.0 {
                continue;
            }
            let pu = tx + s * p.x - r * p.y;
            let pv = ty + r * p.x + s * p.y;
            let pm2 = pu * pu + pv * pv;
            let ex = pu - p.u;
            let ey = pv - p.v;
            if ex * ex + ey * ey <= (0.0625 * pm2).max(1.0) {
                scratch.push(p.warped_diff);
            }
        }
    }
    if scratch.len() < 16 {
        scratch.clear();
        for p in sigma_buf {
            scratch.push(p.warped_diff);
        }
    }
    if scratch.is_empty() {
        return 0.0;
    }
    median_f32(scratch).clamp(0.0, 20.0)
}

fn global_xy_from(fit: &FitMetrics, mad: f32, mmad_max: f32) -> [f32; 2] {
    if fit.inlier_frac_25 >= 0.45
        && fit.quad_ok_25 >= 3
        && fit.a_still_bg <= 0.25
        && (fit.m_cam / mad.max(0.25)) <= mmad_max
    {
        [fit.sim4[0], fit.sim4[1]]
    } else {
        [0.0, 0.0]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_grid(
        gw: u32,
        gh: u32,
        iw: u32,
        ih: u32,
        mut cell_fn: impl FnMut(u32, u32, f32, f32) -> CoarseCell,
    ) -> Vec<CoarseCell> {
        let cx0 = 0.5 * iw as f32;
        let cy0 = 0.5 * ih as f32;
        let mut out = Vec::with_capacity((gw * gh) as usize);
        for cy in 0..gh {
            for cx in 0..gw {
                let xn = (cx as f32 * 8.0 + 3.5 - cx0) / cx0.max(1.0);
                let yn = (cy as f32 * 8.0 + 3.5 - cy0) / cy0.max(1.0);
                out.push(cell_fn(cx, cy, xn, yn));
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn sim_cell(
        tx: f32,
        ty: f32,
        s: f32,
        r: f32,
        xn: f32,
        yn: f32,
        mad: f32,
        wd: f32,
    ) -> CoarseCell {
        let u = tx + s * xn - r * yn;
        let v = ty + r * xn + s * yn;
        CoarseCell {
            fx0: -0.5 * u,
            fy0: -0.5 * v,
            fx1: 0.5 * u,
            fy1: 0.5 * v,
            tex_grad: 12.0,
            diff_mad: mad,
            valid: 1.0,
            warped_diff: wd,
        }
    }

    #[test]
    fn pure_diagonal_pan_enters_on_second_frame_with_exact_h_cam() {
        let (iw, ih) = (1920u32, 1080u32);
        let (gw, gh) = (iw.div_ceil(64) * 8, ih.div_ceil(64) * 8);
        let cells = make_grid(gw, gh, iw, ih, |cx, cy, xn, yn| {
            let valid = if cx * 8 < iw && cy * 8 < ih { 1.0 } else { 0.0 };
            let mut c = sim_cell(6.0, -3.5, 0.0, 0.0, xn, yn, 8.0, 1.5);
            c.valid = valid;
            c
        });
        let mut det = PanDetector::new(PanConfig::default());
        let e1 = det.detect_pair(&cells, gw, gh, iw, ih);
        assert!(e1.pair_pan && !e1.is_pan && e1.run == 1);
        let e2 = det.detect_pair(&cells, gw, gh, iw, ih);
        assert!(e2.is_pan && e2.run == 2);
        for (sx, sy) in [
            (0.0f32, 0.0),
            (1919.0, 0.0),
            (0.0, 1079.0),
            (1919.0, 1079.0),
        ] {
            let du = e2.h_cam[0] * sx + e2.h_cam[1] * sy + e2.h_cam[2];
            let dv = e2.h_cam[3] * sx + e2.h_cam[4] * sy + e2.h_cam[5];
            assert!((du - 6.0).abs() < 1e-3, "du={du}");
            assert!((dv + 3.5).abs() < 1e-3, "dv={dv}");
        }
    }

    #[test]
    fn pure_zoom_push_in_is_not_vetoed_at_focus_of_expansion() {
        let (iw, ih) = (640u32, 384u32);
        let (gw, gh) = (iw / 8, ih / 8);
        let cells = make_grid(gw, gh, iw, ih, |_, _, xn, yn| {
            sim_cell(0.0, 0.0, 2.0, 0.0, xn, yn, 4.0, 1.0)
        });
        let mut det = PanDetector::new(PanConfig::default());
        let _ = det.detect_pair(&cells, gw, gh, iw, ih);
        let e2 = det.detect_pair(&cells, gw, gh, iw, ih);
        assert!(e2.is_pan, "zoom should pass: {e2:?}");
        assert!(e2.a_still_bg < 0.05, "a_still_bg={}", e2.a_still_bg);
        assert!((e2.sim4[2] - 2.0).abs() < 1e-2);
    }

    #[test]
    fn pure_roll_rotation_estimates_exact_h_cam() {
        let (iw, ih) = (640u32, 384u32);
        let (gw, gh) = (iw / 8, ih / 8);
        let cells = make_grid(gw, gh, iw, ih, |_, _, xn, yn| {
            sim_cell(0.0, 0.0, 0.0, 2.5, xn, yn, 5.0, 1.0)
        });
        let mut det = PanDetector::new(PanConfig::default());
        let _ = det.detect_pair(&cells, gw, gh, iw, ih);
        let e2 = det.detect_pair(&cells, gw, gh, iw, ih);
        assert!(e2.is_pan, "roll should pass: {e2:?}");
        let sx = 639.0f32;
        let sy = 383.0f32;
        let du = e2.h_cam[0] * sx + e2.h_cam[1] * sy + e2.h_cam[2];
        let dv = e2.h_cam[3] * sx + e2.h_cam[4] * sy + e2.h_cam[5];
        let xn = (sx - 320.0) / 320.0;
        let yn = (sy - 192.0) / 192.0;
        assert!((du - (-2.5 * yn)).abs() < 1e-2, "du={du}");
        assert!((dv - (2.5 * xn)).abs() < 1e-2, "dv={dv}");
    }

    #[test]
    fn pan_with_static_credits_overlay_locks_onto_background() {
        let (iw, ih) = (640u32, 384u32);
        let (gw, gh) = (iw / 8, ih / 8);
        let cells = make_grid(gw, gh, iw, ih, |cx, cy, xn, yn| {
            // Realistic ~12.5% static credits overlay in the top corner/band.
            if cy < gh / 8 && cx < gw || (cy < gh / 4 && cx < gw / 4) {
                sim_cell(0.0, 0.0, 0.0, 0.0, xn, yn, 0.5, 0.2)
            } else {
                sim_cell(5.0, 1.0, 0.0, 0.0, xn, yn, 7.0, 1.0)
            }
        });
        let mut det = PanDetector::new(PanConfig::default());
        let _ = det.detect_pair(&cells, gw, gh, iw, ih);
        let e2 = det.detect_pair(&cells, gw, gh, iw, ih);
        assert!(e2.is_pan, "credits overlay should still pass: {e2:?}");
        assert!(
            (e2.sim4[0] - 5.0).abs() < 0.1 && (e2.sim4[1] - 1.0).abs() < 0.1,
            "sim4={:?}",
            e2.sim4
        );
    }

    #[test]
    fn shear_trap_wall_hand_is_rejected() {
        let (iw, ih) = (640u32, 384u32);
        let (gw, gh) = (iw / 8, ih / 8);
        let cells = make_grid(gw, gh, iw, ih, |cx, _, xn, yn| {
            if cx >= (gw * 65) / 100 {
                sim_cell(0.0, 14.0, 0.0, 0.0, xn, yn, 10.0, 2.0)
            } else {
                sim_cell(0.0, 0.0, 0.0, 0.0, xn, yn, 0.2, 0.2)
            }
        });
        let mut det = PanDetector::new(PanConfig::default());
        for _ in 0..4 {
            let e = det.detect_pair(&cells, gw, gh, iw, ih);
            assert!(
                !e.is_pan && !e.pair_pan,
                "shear trap must be rejected: {e:?}"
            );
        }
    }

    #[test]
    fn claymore_credits_roll_beside_still_picture_is_rejected() {
        let (iw, ih) = (640u32, 384u32);
        let (gw, gh) = (iw / 8, ih / 8);
        let cells = make_grid(gw, gh, iw, ih, |cx, _, xn, yn| {
            if cx >= gw / 2 {
                sim_cell(0.0, -6.0, 0.0, 0.0, xn, yn, 12.0, 1.0)
            } else {
                sim_cell(0.0, 0.0, 0.0, 0.0, xn, yn, 0.2, 0.2)
            }
        });
        let mut det = PanDetector::new(PanConfig::default());
        for _ in 0..4 {
            let e = det.detect_pair(&cells, gw, gh, iw, ih);
            assert!(
                !e.is_pan && !e.pair_pan,
                "roll beside still must fail: {e:?}"
            );
        }
    }

    #[test]
    fn drawings_on_twos_are_not_a_pan_but_pulldown_repeats_are() {
        let (iw, ih) = (1920u32, 1080u32);
        let (gw, gh) = (iw / 8, ih / 8);
        let pan = make_grid(gw, gh, iw, ih, |_, _, xn, yn| {
            sim_cell(20.0, 2.0, 0.0, 0.0, xn, yn, 8.0, 1.5)
        });
        let dup = make_grid(gw, gh, iw, ih, |_, _, xn, yn| {
            sim_cell(0.0, 0.0, 0.0, 0.0, xn, yn, 0.0, 0.0)
        });
        let play = |ns: i64, pattern: &str| {
            let mut det = PanDetector::new(PanConfig::default());
            det.set_step_ns(ns);
            let states = pattern.chars().map(|c| {
                let cells = if c == 'm' { &pan } else { &dup };
                if det.detect_pair(cells, gw, gh, iw, ih).is_pan {
                    'P'
                } else {
                    '.'
                }
            });
            states.collect::<String>()
        };
        assert_eq!(play(41_708_333, "mdmdmdmd"), "........", "on twos");
        assert_eq!(play(41_708_333, "mddmddm"), ".......", "on threes");
        assert_eq!(
            play(33_366_667, "mmmmdmmmmdmm"),
            ".PPPPPPPPPPP",
            "3:2 pulldown"
        );
        assert_eq!(
            play(41_708_333, "mmmdmdm"),
            ".PPPP..",
            "pan that turns into twos"
        );
        assert_eq!(
            play(16_683_333, "mdmddmdm"),
            "..PPPPPP",
            "24 fps carried in 60"
        );
        // Repeats the caller skipped (pictures decoded on the CPU) count the same.
        let mut det = PanDetector::new(PanConfig::default());
        det.set_step_ns(41_708_333);
        for _ in 0..4 {
            det.note_repeat();
            assert!(!det.detect_pair(&pan, gw, gh, iw, ih).is_pan);
        }
    }

    #[test]
    fn cut_dup_no_hold_carry_and_oscillation_behave_cleanly() {
        let (iw, ih) = (640u32, 384u32);
        let (gw, gh) = (iw / 8, ih / 8);
        let pan = make_grid(gw, gh, iw, ih, |_, _, xn, yn| {
            sim_cell(4.0, 0.0, 0.0, 0.0, xn, yn, 6.0, 1.0)
        });
        let pan_rev = make_grid(gw, gh, iw, ih, |_, _, xn, yn| {
            sim_cell(-4.0, 0.0, 0.0, 0.0, xn, yn, 6.0, 1.0)
        });
        let dup = make_grid(gw, gh, iw, ih, |_, _, xn, yn| {
            sim_cell(0.0, 0.0, 0.0, 0.0, xn, yn, 0.1, 0.1)
        });
        let still = make_grid(gw, gh, iw, ih, |_, _, xn, yn| {
            sim_cell(0.0, 0.0, 0.0, 0.0, xn, yn, 1.0, 0.5)
        });
        let cut = make_grid(gw, gh, iw, ih, |_, _, xn, yn| {
            sim_cell(4.0, 0.0, 0.0, 0.0, xn, yn, 45.0, 35.0)
        });

        let mut det = PanDetector::new(PanConfig::default());
        // [pan, dup, dup, pan] enters pan on 2nd active frame.
        assert!(!det.detect_pair(&pan, gw, gh, iw, ih).is_pan);
        let d1 = det.detect_pair(&dup, gw, gh, iw, ih);
        let d2 = det.detect_pair(&dup, gw, gh, iw, ih);
        assert!(d1.is_dup && d1.run == 1 && d2.is_dup && d2.run == 1);
        let p2 = det.detect_pair(&pan, gw, gh, iw, ih);
        assert!(p2.is_pan && p2.run == 2);

        // Cut resets immediately.
        let c = det.detect_pair(&cut, gw, gh, iw, ih);
        assert!(c.is_cut && !c.is_pan && c.run == 0);

        // No carry-over hold: single still miss drops immediately.
        assert!(!det.detect_pair(&pan, gw, gh, iw, ih).is_pan);
        assert!(det.detect_pair(&pan, gw, gh, iw, ih).is_pan);
        let s = det.detect_pair(&still, gw, gh, iw, ih);
        assert!(!s.is_pan && s.run == 0);
        let p_after = det.detect_pair(&pan, gw, gh, iw, ih);
        assert!(!p_after.is_pan && p_after.run == 1);

        // Oscillating close-up (sign flip) never reaches run == 2.
        det.reset();
        for k in 0..6 {
            let e = det.detect_pair(if k % 2 == 0 { &pan } else { &pan_rev }, gw, gh, iw, ih);
            assert!(!e.is_pan && e.run == 1, "oscillation k={k}: {e:?}");
        }
    }

    #[test]
    fn sigma_bg_median_ignores_outlier_spikes() {
        let (iw, ih) = (320u32, 192u32);
        let (gw, gh) = (iw / 8, ih / 8);
        let mut idx = 0usize;
        let cells = make_grid(gw, gh, iw, ih, |_, _, xn, yn| {
            let wd = if idx.is_multiple_of(10) { 80.0 } else { 7.5 };
            idx += 1;
            sim_cell(3.0, 0.0, 0.0, 0.0, xn, yn, 8.0, wd)
        });
        let mut det = PanDetector::new(PanConfig::default());
        let e = det.detect_pair(&cells, gw, gh, iw, ih);
        assert!((e.sigma_bg - 7.5).abs() < 0.1, "sigma_bg={}", e.sigma_bg);
    }

    #[test]
    fn high_contrast_ink_tilt_is_not_misclassified_as_cut() {
        let (iw, ih) = (640u32, 384u32);
        let (gw, gh) = (iw / 8, ih / 8);
        let cells = make_grid(gw, gh, iw, ih, |_, _, xn, yn| {
            sim_cell(0.0, 9.0, 0.0, 0.0, xn, yn, 46.0, 3.0)
        });
        let mut det = PanDetector::new(PanConfig::default());
        let e1 = det.detect_pair(&cells, gw, gh, iw, ih);
        let e2 = det.detect_pair(&cells, gw, gh, iw, ih);
        assert!(!e1.is_cut && e1.pair_pan, "e1={e1:?}");
        assert!(!e2.is_cut && e2.is_pan, "e2={e2:?}");
    }

    #[test]
    fn low_texture_static_wall_with_moving_hand_is_vetoed() {
        let (iw, ih) = (640u32, 384u32);
        let (gw, gh) = (iw / 8, ih / 8);
        let cells = make_grid(gw, gh, iw, ih, |cx, _, xn, yn| {
            if cx >= (gw * 70) / 100 {
                sim_cell(0.0, 10.0, 0.0, 0.0, xn, yn, 8.0, 1.0)
            } else {
                let mut c = sim_cell(0.0, 0.0, 0.0, 0.0, xn, yn, 0.3, 0.2);
                c.tex_grad = 1.2;
                c
            }
        });
        let mut det = PanDetector::new(PanConfig::default());
        for _ in 0..4 {
            let e = det.detect_pair(&cells, gw, gh, iw, ih);
            assert!(
                !e.pair_pan && !e.is_pan && e.a_still_bg_lowtex > 0.5,
                "low-texture static wall should be vetoed: {e:?}"
            );
        }
    }

    #[test]
    fn localized_explosion_two_quadrants_is_rejected() {
        let (iw, ih) = (640u32, 384u32);
        let (gw, gh) = (iw / 8, ih / 8);
        let cells = make_grid(gw, gh, iw, ih, |cx, cy, xn, yn| {
            if cy >= gh / 2 {
                // Coherent fast motion in bottom two quadrants only.
                sim_cell(12.0, 6.0, 0.0, 0.0, xn, yn, 16.0, 5.0)
            } else {
                // Chaotic incoherent motion in top two quadrants.
                let sign = if (cx + cy) % 2 == 0 { 1.0 } else { -1.0 };
                sim_cell(-8.0 * sign, 14.0 * sign, 0.0, 0.0, xn, yn, 16.0, 6.0)
            }
        });
        let mut det = PanDetector::new(PanConfig::default());
        for _ in 0..4 {
            let e = det.detect_pair(&cells, gw, gh, iw, ih);
            assert!(
                e.quad_ok_25 <= 2 && !e.pair_pan && !e.is_pan,
                "2-quadrant explosion must be rejected: {e:?}"
            );
        }
    }

    #[test]
    fn compact_gpu_grid_matches_full_grid_h_cam() {
        let (iw, ih) = (1920u32, 1080u32);
        let (pw, ph) = (iw.div_ceil(64) * 64, ih.div_ceil(64) * 64);
        let (fgw, fgh) = (pw / 8, ph / 8);
        let step = coarse_flow_step(pw, ph);
        assert_eq!(step, 6);
        assert_eq!(coarse_flow_step(1280, 768), 4);
        assert_eq!(coarse_flow_step(896, 512), 3);

        let full = make_grid(fgw, fgh, iw, ih, |cx, cy, xn, yn| {
            let valid = if cx * 8 < iw && cy * 8 < ih { 1.0 } else { 0.0 };
            let mut c = sim_cell(5.5, -2.5, 1.2, 0.8, xn, yn, 9.0, 1.5);
            c.valid = valid;
            c
        });
        let (cgw, cgh) = (fgw.div_ceil(step), fgh.div_ceil(step));
        let mut compact = Vec::with_capacity((cgw * cgh) as usize);
        for cy in 0..cgh {
            for cx in 0..cgw {
                compact.push(full[((cy * step) * fgw + (cx * step)) as usize]);
            }
        }

        let mut det_full = PanDetector::new(PanConfig::default());
        let _ = det_full.detect_pair(&full, fgw, fgh, iw, ih);
        let ef = det_full.detect_pair(&full, fgw, fgh, iw, ih);

        let mut det_cmp = PanDetector::new(PanConfig::default());
        let _ = det_cmp.detect_pair(&compact, cgw, cgh, iw, ih);
        let ec = det_cmp.detect_pair(&compact, cgw, cgh, iw, ih);

        assert!(ef.is_pan && ec.is_pan, "ef={ef:?} ec={ec:?}");
        for (sx, sy) in [
            (0.0f32, 0.0),
            (1919.0, 0.0),
            (0.0, 1079.0),
            (1919.0, 1079.0),
        ] {
            let duf = ef.h_cam[0] * sx + ef.h_cam[1] * sy + ef.h_cam[2];
            let dvf = ef.h_cam[3] * sx + ef.h_cam[4] * sy + ef.h_cam[5];
            let duc = ec.h_cam[0] * sx + ec.h_cam[1] * sy + ec.h_cam[2];
            let dvc = ec.h_cam[3] * sx + ec.h_cam[4] * sy + ec.h_cam[5];
            assert!(
                (duf - duc).abs() < 1e-2 && (dvf - dvc).abs() < 1e-2,
                "corner ({sx},{sy}): full=({duf},{dvf}) compact=({duc},{dvc})"
            );
        }
    }

    #[test]
    fn pan_with_heavy_static_credits_prefers_moving_background() {
        let (iw, ih) = (640u32, 384u32);
        let (gw, gh) = (iw / 8, ih / 8);
        // ~45% static crisp credits overlay (diff_mad=4.0 simulates edge/compression activity so
        // real a_still_bg stays <= 0.14), ~55% true 2.0 px pan.
        let cells = make_grid(gw, gh, iw, ih, |cx, cy, xn, yn| {
            let is_credit = ((cx + cy * 3) % 9) < 4;
            if is_credit {
                sim_cell(0.0, 0.0, 0.0, 0.0, xn, yn, 4.0, 0.5)
            } else {
                sim_cell(2.0, 0.0, 0.0, 0.0, xn, yn, 5.0, 1.0)
            }
        });
        let mut det = PanDetector::new(PanConfig::default());
        let e1 = det.detect_pair(&cells, gw, gh, iw, ih);
        let e2 = det.detect_pair(&cells, gw, gh, iw, ih);
        assert!(e1.pair_pan && e2.is_pan, "e1={e1:?} e2={e2:?}");
        assert!(
            (e2.sim4[0] - 2.0).abs() < 0.15 && e2.sim4[1].abs() < 0.15,
            "sim4={:?}",
            e2.sim4
        );
    }

    #[test]
    fn one_pair_exit_hysteresis_behavior() {
        let (iw, ih) = (640u32, 384u32);
        let (gw, gh) = (iw / 8, ih / 8);
        let pan = make_grid(gw, gh, iw, ih, |_, _, xn, yn| {
            sim_cell(4.0, 0.0, 0.0, 0.0, xn, yn, 6.0, 1.0)
        });
        // Marginal coherent pair: ~20% still background (fails still_bg_max=0.18, passes <=0.35),
        // coherent direction with pan, m_cam >= 0.7 * m_cam_min.
        let marginal = make_grid(gw, gh, iw, ih, |cx, cy, xn, yn| {
            if (cx * 3 + cy * 5) % 10 == 0 {
                sim_cell(0.0, 0.0, 0.0, 0.0, xn, yn, 1.0, 0.5)
            } else {
                sim_cell(4.0, 0.0, 0.0, 0.0, xn, yn, 6.0, 1.0)
            }
        });
        let cut = make_grid(gw, gh, iw, ih, |_, _, xn, yn| {
            sim_cell(4.0, 0.0, 0.0, 0.0, xn, yn, 50.0, 30.0)
        });

        let mut det = PanDetector::new(PanConfig::default());
        assert!(!det.detect_pair(&pan, gw, gh, iw, ih).is_pan);
        let e2 = det.detect_pair(&pan, gw, gh, iw, ih);
        assert!(e2.is_pan);
        let saved_prev = det.prev_w;

        // First marginal pair holds pan without overwriting prev_w.
        let m1 = det.detect_pair(&marginal, gw, gh, iw, ih);
        assert!(!m1.pair_pan && m1.is_pan && m1.run == e2.run, "m1={m1:?}");
        assert_eq!(det.prev_w, saved_prev);
        assert_eq!(det.miss_streak, 1);

        // Second consecutive marginal pair drops pan and resets.
        let m2 = det.detect_pair(&marginal, gw, gh, iw, ih);
        assert!(!m2.is_pan && m2.run == 0, "m2={m2:?}");

        // Cut immediately resets even on the first miss.
        let _ = det.detect_pair(&pan, gw, gh, iw, ih);
        assert!(det.detect_pair(&pan, gw, gh, iw, ih).is_pan);
        let c = det.detect_pair(&cut, gw, gh, iw, ih);
        assert!(c.is_cut && !c.is_pan && c.run == 0, "c={c:?}");

        // Before min_run is reached, a marginal pair resets instead of holding.
        let _ = det.detect_pair(&pan, gw, gh, iw, ih);
        let m_early = det.detect_pair(&marginal, gw, gh, iw, ih);
        assert!(!m_early.is_pan && m_early.run == 0, "m_early={m_early:?}");
    }

    #[test]
    fn detect_pair_scaled_matches_1x_thresholds_and_internal_h_cam() {
        let (iw, ih) = (640u32, 384u32);
        let (gw, gh) = (iw / 8, ih / 8);
        // Source pan is (1.6, 0.0) px; at internal_scale=2 the flow is (0.8, 0.0) internal px,
        // which fails 1x m_cam_min=1.0 but passes with internal_scale=2 and emits h_cam ~ 0.8.
        let cells = make_grid(gw, gh, iw, ih, |_, _, xn, yn| {
            sim_cell(0.8, 0.0, 0.0, 0.0, xn, yn, 4.0, 1.0)
        });

        let mut det_1x = PanDetector::new(PanConfig::default());
        let _ = det_1x.detect_pair(&cells, gw, gh, iw, ih);
        assert!(!det_1x.detect_pair(&cells, gw, gh, iw, ih).is_pan);

        let mut det_2x = PanDetector::new(PanConfig::default());
        let e1 = det_2x.detect_pair_scaled(&cells, gw, gh, iw, ih, 2);
        let e2 = det_2x.detect_pair_scaled(&cells, gw, gh, iw, ih, 2);
        assert!(e1.pair_pan && e2.is_pan, "e1={e1:?} e2={e2:?}");
        assert!((e2.m_cam - 1.6).abs() < 0.05, "m_cam={}", e2.m_cam);
        let du_center = e2.h_cam[0] * 320.0 + e2.h_cam[1] * 192.0 + e2.h_cam[2];
        let dv_center = e2.h_cam[3] * 320.0 + e2.h_cam[4] * 192.0 + e2.h_cam[5];
        assert!(
            (du_center - 0.8).abs() < 0.05 && dv_center.abs() < 0.05,
            "h_cam center=({du_center}, {dv_center})"
        );
    }

    #[test]
    fn strong_vertical_pan_with_static_wall_detects_in_fp16_distribution() {
        // Mirrors gnosia_677 under FP16 flow: -17 px/frame vertical pan across 3-4 quadrants
        // with a static painted left wall (~26% textured and ~34% lowtex zero-flow cells).
        let (iw, ih) = (1920u32, 1080u32);
        let (gw, gh) = (iw / 8, ih / 8);
        let cells = make_grid(gw, gh, iw, ih, |cx, cy, xn, yn| {
            let static_wall = cx < gw * 26 / 100;
            let lowtex_still = cx >= gw * 26 / 100 && cx < gw * 34 / 100 && cy % 2 == 0;
            if static_wall {
                sim_cell(0.0, 0.0, 0.0, 0.0, xn, yn, 1.0, 0.5)
            } else if lowtex_still {
                let mut c = sim_cell(0.0, 0.0, 0.0, 0.0, xn, yn, 1.0, 0.5);
                c.tex_grad = 1.2;
                c
            } else {
                sim_cell(0.0, -17.0, 0.0, 0.0, xn, yn, 14.0, 1.1)
            }
        });
        let mut det = PanDetector::new(PanConfig::default());
        let e1 = det.detect_pair(&cells, gw, gh, iw, ih);
        let e2 = det.detect_pair(&cells, gw, gh, iw, ih);
        assert!(
            e1.a_still_bg > 0.18 && e1.a_still_bg_lowtex > 0.26,
            "test must exceed base still-bg thresholds: e1={e1:?}"
        );
        assert!(e1.pair_pan && e2.is_pan, "e1={e1:?} e2={e2:?}");
        assert!(e2.quad_ok_25 >= 3 && e2.inlier_frac_25 >= 0.45, "e2={e2:?}");
    }

    #[test]
    fn static_camera_with_half_zero_flow_backdrop_is_rejected() {
        // Negative control: moving foreground across >=50% static zero-flow backdrop must stay rejected.
        let (iw, ih) = (1920u32, 1080u32);
        let (gw, gh) = (iw / 8, ih / 8);
        let cells = make_grid(gw, gh, iw, ih, |cx, cy, xn, yn| {
            let static_bg = cx < gw / 2;
            let lowtex_bg = cx >= gw / 2 && cx < gw * 55 / 100 && cy % 2 == 0;
            if static_bg {
                sim_cell(0.0, 0.0, 0.0, 0.0, xn, yn, 1.0, 0.5)
            } else if lowtex_bg {
                let mut c = sim_cell(0.0, 0.0, 0.0, 0.0, xn, yn, 1.0, 0.5);
                c.tex_grad = 1.2;
                c
            } else {
                sim_cell(0.0, -17.0, 0.0, 0.0, xn, yn, 14.0, 1.1)
            }
        });
        let mut det = PanDetector::new(PanConfig::default());
        let e1 = det.detect_pair(&cells, gw, gh, iw, ih);
        let e2 = det.detect_pair(&cells, gw, gh, iw, ih);
        assert!(!e1.pair_pan && !e2.pair_pan, "e1={e1:?} e2={e2:?}");
    }

    #[test]
    fn heavy_grain_flood_pan_recovers_via_high_texture_edges() {
        let (iw, ih) = (640u32, 384u32);
        let (gw, gh) = (iw / 8, ih / 8);
        let cells = make_grid(gw, gh, iw, ih, |cx, cy, xn, yn| {
            let strong = (cx + cy) % 4 == 0;
            if strong {
                let mut c = sim_cell(-2.5, 0.0, 0.0, 0.0, xn, yn, 9.5, 2.2);
                c.tex_grad = 12.0;
                c
            } else {
                let sign = if (cx * 7 + cy * 13) % 2 == 0 {
                    1.0
                } else {
                    -1.0
                };
                let mut c = sim_cell(18.0 * sign, -14.0 * sign, 0.0, 0.0, xn, yn, 9.5, 2.2);
                c.tex_grad = 3.5;
                c
            }
        });
        let mut det = PanDetector::new(PanConfig::default());
        let e1 = det.detect_pair(&cells, gw, gh, iw, ih);
        let e2 = det.detect_pair(&cells, gw, gh, iw, ih);
        assert!(e1.pair_pan && e2.is_pan, "e1={e1:?} e2={e2:?}");
        assert!((e2.sim4[0] + 2.5).abs() < 0.25, "sim4={:?}", e2.sim4);
    }

    #[test]
    fn strong_pan_with_dark_smooth_sky_recovers_via_high_texture_edges() {
        let (iw, ih) = (640u32, 384u32);
        let (gw, gh) = (iw / 8, ih / 8);
        let cells = make_grid(gw, gh, iw, ih, |cx, cy, xn, yn| {
            let dim_flat = !(cx % 3 == 0 && cy % 2 == 0);
            if dim_flat {
                let mut c = sim_cell(0.0, 0.0, 0.0, 0.0, xn, yn, 0.8, 0.4);
                c.tex_grad = 1.2;
                c
            } else {
                let mut c = sim_cell(0.0, 12.0, 0.0, 0.0, xn, yn, 6.0, 0.8);
                c.tex_grad = 12.0;
                c
            }
        });
        let mut det = PanDetector::new(PanConfig::default());
        let e1 = det.detect_pair(&cells, gw, gh, iw, ih);
        let e2 = det.detect_pair(&cells, gw, gh, iw, ih);
        assert!(e1.a_still_bg_lowtex > 0.26, "e1={e1:?}");
        assert!(e1.pair_pan && e2.is_pan, "e1={e1:?} e2={e2:?}");
    }

    #[test]
    fn mid_texture_non_grain_and_busy_lowtex_skip_hi_refinement() {
        let (iw, ih) = (640u32, 384u32);
        let (gw, gh) = (iw / 8, ih / 8);

        // (a) Mid-texture (~70%), low sigma_bg (~0.9) with noisy mid-tex failing primary (hikaru_1271 shape).
        // Index with cx/2, cy/2 because scan_grid uses step=2 on an 80x48 grid.
        let mid_tex = make_grid(gw, gh, iw, ih, |cx, cy, xn, yn| {
            let slot = (cx / 2) % 10;
            if slot < 3 {
                let mut c = sim_cell(5.5, 5.5, 0.0, 0.0, xn, yn, 1.4, 0.9);
                c.tex_grad = 1.2;
                c
            } else if slot < 5 {
                let mut c = sim_cell(5.5, 5.5, 0.0, 0.0, xn, yn, 6.0, 0.9);
                c.tex_grad = 12.0;
                c
            } else {
                let (ux, uy) = match ((cx / 2) + (cy / 2)) % 3 {
                    0 => (20.0, -15.0),
                    1 => (-20.0, 15.0),
                    _ => (-15.0, -20.0),
                };
                let mut c = sim_cell(ux, uy, 0.0, 0.0, xn, yn, 6.0, 0.9);
                c.tex_grad = 4.0;
                c
            }
        });
        let mut det = PanDetector::new(PanConfig::default());
        let ea1 = det.detect_pair(&mid_tex, gw, gh, iw, ih);
        let ea2 = det.detect_pair(&mid_tex, gw, gh, iw, ih);
        assert!(ea1.sigma_bg < 1.5, "ea1={ea1:?}");
        assert!(!ea1.pair_pan && !ea2.pair_pan, "ea1={ea1:?} ea2={ea2:?}");

        // (b) 50% textured with busy lowtex (lowtex_mad ~ 3.2) and lowtex still veto > 0.36 (gnosia_677 shape).
        let busy_lt = make_grid(gw, gh, iw, ih, |cx, cy, xn, yn| {
            if (cx / 2) % 2 == 0 {
                if (cy / 2) % 5 < 4 {
                    let mut c = sim_cell(0.0, 0.0, 0.0, 0.0, xn, yn, 1.0, 0.8);
                    c.tex_grad = 1.2;
                    c
                } else {
                    let mut c = sim_cell(0.0, -18.0, 0.0, 0.0, xn, yn, 12.0, 0.8);
                    c.tex_grad = 1.2;
                    c
                }
            } else {
                let mut c = sim_cell(0.0, -18.0, 0.0, 0.0, xn, yn, 12.0, 1.0);
                c.tex_grad = 12.0;
                c
            }
        });
        det.reset();
        let eb1 = det.detect_pair(&busy_lt, gw, gh, iw, ih);
        let eb2 = det.detect_pair(&busy_lt, gw, gh, iw, ih);
        assert!(eb1.a_still_bg_lowtex > 0.26, "eb1={eb1:?}");
        assert!(!eb1.pair_pan && !eb2.pair_pan, "eb1={eb1:?} eb2={eb2:?}");
    }

    #[test]
    fn slow_radial_push_in_passes_and_static_closeup_stays_rejected() {
        let (iw, ih) = (640u32, 384u32);
        let (gw, gh) = (iw / 8, ih / 8);
        let zoom = make_grid(gw, gh, iw, ih, |_, _, xn, yn| {
            sim_cell(0.0, 0.0, 0.70, 0.0, xn, yn, 2.5, 0.6)
        });
        let static_cu = make_grid(gw, gh, iw, ih, |_, _, xn, yn| {
            sim_cell(0.25, 0.15, 0.05, 0.0, xn, yn, 2.4, 0.6)
        });
        let mut det = PanDetector::new(PanConfig::default());
        let _ = det.detect_pair(&zoom, gw, gh, iw, ih);
        let ez = det.detect_pair(&zoom, gw, gh, iw, ih);
        assert!(ez.is_pan, "slow radial zoom should pass: {ez:?}");

        det.reset();
        let _ = det.detect_pair(&static_cu, gw, gh, iw, ih);
        let es = det.detect_pair(&static_cu, gw, gh, iw, ih);
        assert!(
            !es.pair_pan && !es.is_pan,
            "static closeup must fail: {es:?}"
        );
    }

    #[test]
    fn global_xy_tracks_subpixel_float_and_internal_scale_and_zeroes_cut_dup() {
        let (iw, ih) = (640u32, 384u32);
        let (gw, gh) = (iw / 8, ih / 8);
        let mut det = PanDetector::new(PanConfig::default());

        // Sub-pixel 0.25 px float below min_mad (0.50) still reports global_xy without touching is_pan.
        let subpx = make_grid(gw, gh, iw, ih, |_, _, xn, yn| {
            sim_cell(0.25, -0.10, 0.0, 0.0, xn, yn, 0.40, 0.20)
        });
        let es = det.detect_pair(&subpx, gw, gh, iw, ih);
        assert!(
            !es.is_pan && !es.pair_pan,
            "sub-pixel float must stay non-pan"
        );
        assert!(
            (es.global_xy[0] - 0.25).abs() < 0.05 && (es.global_xy[1] + 0.10).abs() < 0.05,
            "unexpected sub-pixel global_xy: {:?}",
            es.global_xy
        );

        // internal_scale=2 converts 2.0 internal px -> 4.0 source px in global_xy.
        det.reset();
        let scaled = make_grid(gw, gh, iw, ih, |_, _, xn, yn| {
            sim_cell(2.0, 0.0, 0.0, 0.0, xn, yn, 4.0, 0.5)
        });
        let ec = det.detect_pair_scaled(&scaled, gw, gh, iw, ih, 2);
        assert!(
            (ec.global_xy[0] - 4.0).abs() < 0.1 && ec.global_xy[1].abs() < 0.1,
            "unexpected scaled global_xy: {:?}",
            ec.global_xy
        );

        // Cut and duplicate must emit [0.0, 0.0].
        let dup = make_grid(gw, gh, iw, ih, |_, _, xn, yn| {
            sim_cell(4.0, 0.0, 0.0, 0.0, xn, yn, 0.10, 0.10)
        });
        let ed = det.detect_pair(&dup, gw, gh, iw, ih);
        assert!(ed.is_dup && ed.global_xy == [0.0, 0.0], "ed={ed:?}");

        let cut = make_grid(gw, gh, iw, ih, |_, _, xn, yn| {
            sim_cell(4.0, 0.0, 0.0, 0.0, xn, yn, 50.0, 40.0)
        });
        let ex = det.detect_pair(&cut, gw, gh, iw, ih);
        assert!(ex.is_cut && ex.global_xy == [0.0, 0.0], "ex={ex:?}");
    }
}
