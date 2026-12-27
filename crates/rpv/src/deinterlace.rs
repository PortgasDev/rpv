//! Pure deinterlacing policy, moving-comb metric (CPU), hysteresis tracker, and frame identity.

use rpv_core::{PixelFormat, ScanMode, VideoFrame};

/// Result of inspecting one frame for interlacing combing artifacts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CombScore {
    pub combed_tiles: u32,
    pub total_tiles: u32,
    pub combed_pixels: u32,
}

impl CombScore {
    /// Returns `true` when enough 16×16 tiles show moving combing to call the frame interlaced.
    pub fn is_combed(self) -> bool {
        if self.total_tiles == 0 || self.combed_tiles == 0 {
            return false;
        }
        self.combed_tiles >= 2
            && (u64::from(self.combed_tiles) * 100 >= u64::from(self.total_tiles) * 2)
    }
}

/// Hysteresis tracker for unflagged interlaced content (`ScanMode::Unknown`).
///
/// Latches after `>= 2` consecutive combed checks and clears after `>= 8` clean checks.
#[derive(Clone, Debug, Default)]
pub struct CombTracker {
    latched: bool,
    combed_streak: u32,
    clean_streak: u32,
    seen_frames: u64,
}

impl CombTracker {
    pub const LATCH_STREAK: u32 = 2;
    pub const CLEAR_STREAK: u32 = 8;

    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }

    pub fn is_latched(&self) -> bool {
        self.latched
    }

    /// Returns `true` when a GPU comb probe should run for the frame at `probe_seq`.
    /// Skips frames `0..=1` (no reliable temporal baseline), probes `2..=7` and every 16th frame
    /// while unlatched, and probes every frame while latched so clean progressive segments clear.
    pub fn should_probe_gpu(&self, probe_seq: u64) -> bool {
        if probe_seq < 2 {
            return false;
        }
        self.latched || probe_seq <= 7 || (probe_seq - 7).is_multiple_of(16)
    }

    /// Advances the tracker with a newly measured score for one frame.
    pub fn observe(&mut self, score: CombScore) {
        self.seen_frames = self.seen_frames.saturating_add(1);
        if score.is_combed() {
            self.combed_streak = self.combed_streak.saturating_add(1);
            self.clean_streak = 0;
            if self.combed_streak >= Self::LATCH_STREAK {
                self.latched = true;
            }
        } else {
            self.clean_streak = self.clean_streak.saturating_add(1);
            self.combed_streak = 0;
            if self.clean_streak >= Self::CLEAR_STREAK {
                self.latched = false;
            }
        }
    }

    /// Resolves the effective scan mode when `deinterlace` is enabled.
    /// Returns `Some(InterlacedTff | InterlacedBff)` if the frame should be deinterlaced.
    pub fn resolve_scan_mode(&self, frame_scan: ScanMode, enabled: bool) -> Option<ScanMode> {
        if !enabled {
            return None;
        }
        match frame_scan {
            ScanMode::InterlacedTff | ScanMode::InterlacedBff => Some(frame_scan),
            ScanMode::Progressive => None,
            ScanMode::Unknown => self.latched.then_some(ScanMode::InterlacedTff),
        }
    }
}

/// Deinterlacing field output mode for the current frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BobMode {
    Off,
    Single1x,
    Bob2x,
}

/// Chooses between 1× field-rate deinterlacing and 2× bob field doubling.
#[derive(Clone, Copy, Debug, Default)]
pub struct BobPolicy;

impl BobPolicy {
    /// Checks `RPV_DEINTERLACE_MODE=1x|2x` override (used in timing proofs).
    pub fn env_override() -> Option<BobMode> {
        match std::env::var("RPV_DEINTERLACE_MODE").ok().as_deref() {
            Some("1x") | Some("1X") => Some(BobMode::Single1x),
            Some("2x") | Some("2X") => Some(BobMode::Bob2x),
            _ => None,
        }
    }

    /// Selects `Bob2x` when `dur` is in `(0.025, 0.100]` s (~10–40 fps interlaced frames),
    /// playback speed is normal (`~1.0`), and GPU frame cost fits inside `0.45 * dur`.
    pub fn select(
        effective_scan: Option<ScanMode>,
        frame_dur_s: f64,
        speed: f64,
        gpu_frame_cost_s: f64,
        override_mode: Option<BobMode>,
    ) -> BobMode {
        if effective_scan.is_none() {
            return BobMode::Off;
        }
        if let Some(m) = override_mode {
            return m;
        }
        let normal_speed = (speed - 1.0).abs() <= 0.05;
        let bob_rate = frame_dur_s > 0.025 && frame_dur_s <= 0.100;
        let gpu_ok = gpu_frame_cost_s <= 0.0 || gpu_frame_cost_s <= 0.45 * frame_dur_s;
        if normal_speed && bob_rate && gpu_ok {
            BobMode::Bob2x
        } else {
            BobMode::Single1x
        }
    }
}

/// Computes a distinct cache/identity key for each deinterlaced field of a decoded picture.
/// Sets bit 63 so deinterlaced IDs never collide with raw decoded frame IDs.
pub fn deinterlaced_picture_id(raw_id: u64, parity: u8) -> u64 {
    (1u64 << 63) | raw_id.wrapping_shl(1) | u64::from(parity & 1)
}

/// Maps `ScanMode` + field index (`second_field`) to `(field_parity, is_first_field)`.
/// `parity == 0` keeps even rows (top field); `parity == 1` keeps odd rows (bottom field).
pub fn field_params(scan: ScanMode, second_field: bool) -> (u8, bool) {
    let tff = scan != ScanMode::InterlacedBff;
    let first_parity = u8::from(!tff);
    if second_field {
        (first_parity ^ 1, false)
    } else {
        (first_parity, true)
    }
}

#[inline]
fn sample_luma(frame: &VideoFrame, x: usize, y: usize) -> Option<i32> {
    let plane = frame.planes.first()?;
    let depth = frame.format.bit_depth();
    if depth > 8 {
        let off = y
            .checked_mul(plane.stride)?
            .checked_add(x.checked_mul(2)?)?;
        let lo = *plane.data.get(off)?;
        let hi = *plane.data.get(off + 1)?;
        let raw = u16::from_le_bytes([lo, hi]);
        let val = if matches!(frame.format, PixelFormat::P010) {
            raw >> 6
        } else {
            raw
        };
        Some(i32::from(val))
    } else {
        let off = y.checked_mul(plane.stride)?.checked_add(x)?;
        Some(i32::from(*plane.data.get(off)?))
    }
}

/// CPU moving-comb metric over 16×16 tiles of the Y plane (supports 8/10/12-bit planar and NV12/P010).
pub fn comb_metric_cpu(cur: &VideoFrame, prev: Option<&VideoFrame>) -> CombScore {
    let w = cur.width as usize;
    let h = cur.height as usize;
    if w < 2 || h < 3 || cur.planes.is_empty() {
        return CombScore::default();
    }
    let depth = cur.format.bit_depth();
    if !(8..=12).contains(&depth) {
        return CombScore::default();
    }
    let use_prev = prev.filter(|p| {
        p.width == cur.width
            && p.height == cur.height
            && std::mem::discriminant(&p.format) == std::mem::discriminant(&cur.format)
    });
    let scale = 1i32 << (depth - 8);
    let d_thresh = 20 * scale;
    let bias = 16 * scale;
    let t_thresh = 10 * scale;

    let tiles_x = w.div_ceil(16);
    let tiles_y = h.div_ceil(16);
    let mut combed_tiles = 0u32;
    let mut total_tiles = 0u32;
    let mut combed_pixels = 0u32;

    for ty in 0..tiles_y {
        let y0 = ty * 16;
        let y1 = (y0 + 16).min(h);
        for tx in 0..tiles_x {
            let x0 = tx * 16;
            let x1 = (x0 + 16).min(w);
            total_tiles = total_tiles.saturating_add(1);
            let mut tile_hits = 0u32;
            for y in y0.max(1)..y1.min(h - 1) {
                for x in x0..x1 {
                    let (Some(up), Some(mid), Some(dn)) = (
                        sample_luma(cur, x, y - 1),
                        sample_luma(cur, x, y),
                        sample_luma(cur, x, y + 1),
                    ) else {
                        continue;
                    };
                    let d1 = mid - up;
                    let d2 = mid - dn;
                    let same_sign =
                        (d1 > d_thresh && d2 > d_thresh) || (d1 < -d_thresh && d2 < -d_thresh);
                    if !same_sign {
                        continue;
                    }
                    let cross = d1.abs() + d2.abs();
                    let same = (up - dn).abs();
                    if cross * 2 <= same + bias {
                        continue;
                    }
                    if let Some(p) = use_prev
                        && let Some(pm) = sample_luma(p, x, y)
                        && (mid - pm).abs() < t_thresh
                    {
                        continue;
                    }
                    tile_hits += 1;
                }
            }
            combed_pixels = combed_pixels.saturating_add(tile_hits);
            if tile_hits >= 12 {
                combed_tiles = combed_tiles.saturating_add(1);
            }
        }
    }

    CombScore {
        combed_tiles,
        total_tiles,
        combed_pixels,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rpv_core::{ColorInfo, Plane, VideoFrameParts};

    fn make_8bit(w: u32, h: u32, fill: impl Fn(usize, usize) -> u8) -> VideoFrame {
        let mut y = vec![0u8; (w * h) as usize];
        for row in 0..h as usize {
            for col in 0..w as usize {
                y[row * w as usize + col] = fill(col, row);
            }
        }
        let cw = w.div_ceil(2) as usize;
        let ch = h.div_ceil(2) as usize;
        VideoFrame::new(VideoFrameParts {
            pts: 0,
            width: w,
            height: h,
            format: PixelFormat::Yuv420p,
            color: ColorInfo {
                matrix: 2,
                primaries: 2,
                transfer: 2,
                full_range: false,
            },
            planes: vec![
                Plane {
                    stride: w as usize,
                    data: y,
                },
                Plane {
                    stride: cw,
                    data: vec![128; cw * ch],
                },
                Plane {
                    stride: cw,
                    data: vec![128; cw * ch],
                },
            ],
        })
    }

    fn make_10bit(w: u32, h: u32, fill: impl Fn(usize, usize) -> u16) -> VideoFrame {
        let mut y = Vec::with_capacity((w * h * 2) as usize);
        for row in 0..h as usize {
            for col in 0..w as usize {
                y.extend_from_slice(&fill(col, row).to_le_bytes());
            }
        }
        let cw = w.div_ceil(2) as usize;
        let ch = h.div_ceil(2) as usize;
        VideoFrame::new(VideoFrameParts {
            pts: 0,
            width: w,
            height: h,
            format: PixelFormat::Yuv420p10,
            color: ColorInfo {
                matrix: 2,
                primaries: 2,
                transfer: 2,
                full_range: false,
            },
            planes: vec![
                Plane {
                    stride: w as usize * 2,
                    data: y,
                },
                Plane {
                    stride: cw * 2,
                    data: vec![0; cw * ch * 2],
                },
                Plane {
                    stride: cw * 2,
                    data: vec![0; cw * ch * 2],
                },
            ],
        })
    }

    #[test]
    fn comb_tracker_hysteresis_and_gpu_probe_schedule() {
        let mut t = CombTracker::new();
        assert!(!t.should_probe_gpu(0));
        assert!(!t.should_probe_gpu(1));
        for s in 2..=7 {
            assert!(t.should_probe_gpu(s));
        }
        assert!(!t.should_probe_gpu(8));
        assert!(t.should_probe_gpu(23));

        let combed = CombScore {
            combed_tiles: 4,
            total_tiles: 10,
            combed_pixels: 80,
        };
        let clean = CombScore {
            combed_tiles: 0,
            total_tiles: 10,
            combed_pixels: 0,
        };

        t.observe(combed);
        assert!(!t.is_latched());
        t.observe(combed);
        assert!(t.is_latched());
        assert!(t.should_probe_gpu(8));
        assert_eq!(
            t.resolve_scan_mode(ScanMode::Unknown, true),
            Some(ScanMode::InterlacedTff)
        );
        assert_eq!(t.resolve_scan_mode(ScanMode::Unknown, false), None);
        assert_eq!(t.resolve_scan_mode(ScanMode::Progressive, true), None);

        for _ in 0..7 {
            t.observe(clean);
            assert!(t.is_latched());
        }
        t.observe(clean);
        assert!(!t.is_latched());
    }

    #[test]
    fn bob_policy_thresholds_and_override() {
        let scan = Some(ScanMode::InterlacedTff);
        assert_eq!(
            BobPolicy::select(None, 0.033, 1.0, 0.002, None),
            BobMode::Off
        );
        assert_eq!(
            BobPolicy::select(scan, 0.033, 1.0, 0.005, None),
            BobMode::Bob2x
        );
        assert_eq!(
            BobPolicy::select(scan, 0.040, 1.0, 0.010, None),
            BobMode::Bob2x
        );
        assert_eq!(
            BobPolicy::select(scan, 0.016, 1.0, 0.002, None),
            BobMode::Single1x
        );
        assert_eq!(
            BobPolicy::select(scan, 0.033, 2.0, 0.002, None),
            BobMode::Single1x
        );
        assert_eq!(
            BobPolicy::select(scan, 0.033, 1.0, 0.020, None),
            BobMode::Single1x
        );
        assert_eq!(
            BobPolicy::select(scan, 0.033, 1.0, 0.002, Some(BobMode::Single1x)),
            BobMode::Single1x
        );
    }

    #[test]
    fn comb_metric_cpu_distinguishes_progressive_and_combed_8_and_10_bit() {
        let prog8 = make_8bit(64, 64, |x, _| if x < 32 { 20 } else { 220 });
        let prev8 = make_8bit(64, 64, |x, _| if x < 24 { 20 } else { 220 });
        let combed8 = make_8bit(64, 64, |_, y| if y % 2 == 0 { 20 } else { 220 });
        assert!(!comb_metric_cpu(&prog8, Some(&prev8)).is_combed());
        assert!(comb_metric_cpu(&combed8, Some(&prev8)).is_combed());

        let prog10 = make_10bit(64, 64, |x, _| if x < 32 { 80 } else { 880 });
        let prev10 = make_10bit(64, 64, |x, _| if x < 24 { 80 } else { 880 });
        let combed10 = make_10bit(64, 64, |_, y| if y % 2 == 0 { 80 } else { 880 });
        assert!(!comb_metric_cpu(&prog10, Some(&prev10)).is_combed());
        assert!(comb_metric_cpu(&combed10, Some(&prev10)).is_combed());

        // Tiny / odd dimensions never panic.
        let tiny = make_8bit(3, 5, |_, y| if y % 2 == 0 { 0 } else { 255 });
        let _ = comb_metric_cpu(&tiny, None);
    }

    #[test]
    fn deinterlaced_picture_ids_are_distinct_and_high_bit_tagged() {
        let id0 = deinterlaced_picture_id(42, 0);
        let id1 = deinterlaced_picture_id(42, 1);
        let id_next = deinterlaced_picture_id(43, 0);
        assert_ne!(id0, id1);
        assert_ne!(id0, id_next);
        assert_ne!(id0, 42);
        assert!(id0 & (1u64 << 63) != 0);
        assert!(id1 & (1u64 << 63) != 0);
    }
}
