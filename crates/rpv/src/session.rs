//! Per-file playback session state, GPU OSD layer animations, and debounced seek dragging.

use crate::{
    display_shape::AspectOverride,
    ui::{
        Chapter, ChipAction, Msg, StatusChip, UiLang,
        draw::{Picture, Rect},
        layout::snap_chapter_detent,
    },
};
use std::{
    path::PathBuf,
    time::{Duration, Instant},
};

/// Per-layer GPU opacity and vertical offset animated without repacking the OSD buffer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OsdLayers {
    pub hud_alpha: f32,
    pub hud_dy: f32,
    pub panel_alpha: f32,
    pub panel_dy: f32,
    pub notice_alpha: f32,
    pub notice_dy: f32,
}

impl Default for OsdLayers {
    fn default() -> Self {
        Self {
            hud_alpha: 1.0,
            hud_dy: 0.0,
            panel_alpha: 1.0,
            panel_dy: 0.0,
            notice_alpha: 1.0,
            notice_dy: 0.0,
        }
    }
}

const OSD_ENTER: Duration = Duration::from_millis(140);
const OSD_EXIT: Duration = Duration::from_millis(240);
const SEEK_DEBOUNCE: Duration = Duration::from_millis(30);

fn cubic_ease_out(t: f32) -> f32 {
    let inv = 1.0 - t.clamp(0.0, 1.0);
    1.0 - inv * inv * inv
}

#[derive(Clone, Copy, Debug)]
struct LayerAnim {
    current: f32,
    start: f32,
    target: f32,
    started_at: Option<Instant>,
}

impl LayerAnim {
    fn settled(val: f32) -> Self {
        Self {
            current: val,
            start: val,
            target: val,
            started_at: None,
        }
    }

    fn snap(&mut self, val: f32) {
        *self = Self::settled(val);
    }

    fn set_target(&mut self, target: bool, now: Instant) {
        let next = if target { 1.0 } else { 0.0 };
        if (self.target - next).abs() < f32::EPSILON {
            return;
        }
        self.start = self.current;
        self.target = next;
        self.started_at = Some(now);
    }

    fn advance(&mut self, now: Instant) {
        let Some(started) = self.started_at else {
            self.current = self.target;
            return;
        };
        let dur = if self.target > self.start {
            OSD_ENTER
        } else {
            OSD_EXIT
        };
        let elapsed = now.saturating_duration_since(started).as_secs_f32();
        let t = (elapsed / dur.as_secs_f32()).clamp(0.0, 1.0);
        let eased = cubic_ease_out(t);
        self.current = self.start + (self.target - self.start) * eased;
        if t >= 1.0 {
            self.current = self.target;
            self.started_at = None;
        }
    }

    fn is_animating(&self) -> bool {
        self.started_at.is_some()
    }

    fn is_fading_out(&self) -> bool {
        self.started_at.is_some() && self.target < self.start
    }

    fn is_fading_in(&self) -> bool {
        self.started_at.is_some() && self.target > self.start
    }
}

/// Smooth GPU-side opacity/translation animator for HUD, panel, and notice OSD layers.
/// Fades out purely via shader uniforms without repacking the OSD buffer.
#[derive(Clone, Debug)]
pub struct OsdAnim {
    hud: LayerAnim,
    panel: LayerAnim,
    notice: LayerAnim,
    log: bool,
    last_log_fading: bool,
}

impl Default for OsdAnim {
    fn default() -> Self {
        Self::new()
    }
}

impl OsdAnim {
    pub fn new() -> Self {
        let log = std::env::var_os("RPV_LOG_OSD_ANIM").is_some_and(|v| v == "1");
        Self {
            hud: LayerAnim::settled(0.0),
            panel: LayerAnim::settled(0.0),
            notice: LayerAnim::settled(0.0),
            log,
            last_log_fading: false,
        }
    }

    /// Immediately places all three layers at the given values with no transition.
    pub fn snap(&mut self, hud: bool, panel: bool, notice: bool) {
        self.hud.snap(if hud { 1.0 } else { 0.0 });
        self.panel.snap(if panel { 1.0 } else { 0.0 });
        self.notice.snap(if notice { 1.0 } else { 0.0 });
    }

    /// Updates layer visibility targets using cubic ease-out (`140 ms` enter, `240 ms` exit).
    pub fn set_targets(&mut self, hud: bool, panel: bool, notice: bool, now: Instant) {
        self.hud.set_target(hud, now);
        self.panel.set_target(panel, now);
        self.notice.set_target(notice, now);
    }

    /// Advances all layers to `now` and returns the GPU uniform parameters scaled by `scale`.
    pub fn advance(&mut self, now: Instant, scale: f32) -> OsdLayers {
        let s = scale.max(1.0);
        self.hud.advance(now);
        self.panel.advance(now);
        self.notice.advance(now);
        OsdLayers {
            hud_alpha: self.hud.current,
            hud_dy: (1.0 - self.hud.current) * 6.0 * s,
            panel_alpha: self.panel.current,
            panel_dy: (1.0 - self.panel.current) * 4.0 * s,
            notice_alpha: self.notice.current,
            notice_dy: (1.0 - self.notice.current) * 4.0 * s,
        }
    }

    pub fn is_animating(&self) -> bool {
        self.hud.is_animating() || self.panel.is_animating() || self.notice.is_animating()
    }

    /// True while at least one layer is fading out and none is fading in.
    /// When true, callers may skip repacking the OSD text buffer and animate purely on GPU.
    pub fn pure_fade_out(&self) -> bool {
        let out = self.hud.is_fading_out()
            || self.panel.is_fading_out()
            || self.notice.is_fading_out();
        let enter =
            self.hud.is_fading_in() || self.panel.is_fading_in() || self.notice.is_fading_in();
        out && !enter
    }

    /// Logs animation state when `RPV_LOG_OSD_ANIM=1`.
    pub fn log_tick(&mut self, layers: OsdLayers, repacked: bool) {
        if !self.log {
            return;
        }
        let anim = self.is_animating();
        if anim || self.last_log_fading {
            eprintln!(
                "rpv: osd-anim hud={:.2} panel={:.2} notice={:.2} pure_fade_out={} repacks={}",
                layers.hud_alpha,
                layers.panel_alpha,
                layers.notice_alpha,
                self.pure_fade_out(),
                u8::from(repacked),
            );
        }
        self.last_log_fading = anim;
    }

    pub fn any_target_visible(&self) -> bool {
        self.hud.target > 0.0 || self.panel.target > 0.0 || self.notice.target > 0.0
    }
}

/// Debounced seek bar drag state with chapter-boundary magnetic snapping.
#[derive(Clone, Debug, Default)]
pub struct SeekDrag {
    pub rect: Option<Rect>,
    pub last_dispatched_s: Option<f64>,
    pub pending_s: Option<f64>,
    pub last_dispatch: Option<Instant>,
}

impl SeekDrag {
    pub fn active(&self) -> bool {
        self.rect.is_some()
    }

    pub fn begin(
        &mut self,
        rect: Rect,
        x: f32,
        duration: f64,
        chapters: &[Chapter],
        scale: f32,
        now: Instant,
    ) -> f64 {
        self.rect = Some(rect);
        let (target, _) =
            snap_chapter_detent(x, rect.x as f32, rect.w as f32, duration, chapters, scale);
        self.last_dispatched_s = Some(target);
        self.pending_s = None;
        self.last_dispatch = Some(now);
        target
    }

    pub fn update(
        &mut self,
        x: f32,
        duration: f64,
        chapters: &[Chapter],
        scale: f32,
        now: Instant,
    ) -> Option<f64> {
        let rect = self.rect?;
        let (target, _) =
            snap_chapter_detent(x, rect.x as f32, rect.w as f32, duration, chapters, scale);
        if self
            .last_dispatched_s
            .is_some_and(|last| (last - target).abs() < 0.01)
        {
            self.pending_s = None;
            return None;
        }
        let due = self
            .last_dispatch
            .is_none_or(|t| now.saturating_duration_since(t) >= SEEK_DEBOUNCE);
        if due {
            self.last_dispatched_s = Some(target);
            self.pending_s = None;
            self.last_dispatch = Some(now);
            Some(target)
        } else {
            self.pending_s = Some(target);
            None
        }
    }

    pub fn poll_flush(&mut self, now: Instant) -> Option<f64> {
        let pending = self.pending_s?;
        let due = self
            .last_dispatch
            .is_none_or(|t| now.saturating_duration_since(t) >= SEEK_DEBOUNCE);
        if due {
            self.pending_s = None;
            self.last_dispatched_s = Some(pending);
            self.last_dispatch = Some(now);
            Some(pending)
        } else {
            None
        }
    }

    pub fn finish(&mut self) -> Option<f64> {
        let final_target = self.pending_s.take();
        self.rect = None;
        self.last_dispatched_s = None;
        self.last_dispatch = None;
        final_target
    }
}

/// Consolidated per-file playback state and temporary overrides.
#[derive(Clone, Debug)]
pub struct PlaybackSession {
    pub sub_delay_ms: i32,
    pub audio_delay_ms: i32,
    pub speed: f64,
    pub loop_file: bool,
    pub aspect_override: AspectOverride,
    pub stopped_at_end: bool,
    pub next_file: Option<PathBuf>,
    pub audio_only: bool,
    pub cover_picture: Option<Picture>,
    pub screenshot_name: Option<String>,
    pub audio_fallback_pending: bool,
    pub stable_seek_us: Option<u64>,
    pub opened_at: Option<Instant>,
    pub seek_drag: SeekDrag,
    pub ab_drag: bool,
}

impl Default for PlaybackSession {
    fn default() -> Self {
        Self {
            sub_delay_ms: 0,
            audio_delay_ms: 0,
            speed: 1.0,
            loop_file: false,
            aspect_override: AspectOverride::Auto,
            stopped_at_end: false,
            next_file: None,
            audio_only: false,
            cover_picture: None,
            screenshot_name: None,
            audio_fallback_pending: false,
            stable_seek_us: None,
            opened_at: None,
            seek_drag: SeekDrag::default(),
            ab_drag: false,
        }
    }
}

impl PlaybackSession {
    /// Resets per-file state when opening or switching to another file.
    pub fn reset_for_new_file(&mut self, keep_stop: bool) {
        let stopped_at_end = if keep_stop {
            self.stopped_at_end
        } else {
            false
        };
        *self = Self {
            stopped_at_end,
            ..Self::default()
        };
    }

    /// Resets all user-applied temporary overrides (`Ctrl+R`).
    pub fn reset_overrides(&mut self) {
        self.speed = 1.0;
        self.sub_delay_ms = 0;
        self.audio_delay_ms = 0;
        self.loop_file = false;
        self.aspect_override = AspectOverride::Auto;
    }

    /// Builds clickable amber status pills for active temporary overrides.
    pub fn status_chips(
        &self,
        ab_active: bool,
        on_top: bool,
        night_mode: bool,
        lang: UiLang,
    ) -> Vec<StatusChip> {
        let mut chips = Vec::new();
        if (self.speed - 1.0).abs() > 0.005 {
            chips.push(StatusChip {
                label: format!("{}×", lang.decimal(self.speed, 2)),
                action: ChipAction::ResetSpeed,
            });
        }
        if self.sub_delay_ms != 0 {
            let sign = if self.sub_delay_ms > 0 { "+" } else { "" };
            chips.push(StatusChip {
                label: format!("SUB {sign}{} ms", self.sub_delay_ms),
                action: ChipAction::ResetSubDelay,
            });
        }
        if self.audio_delay_ms != 0 {
            let sign = if self.audio_delay_ms > 0 { "+" } else { "" };
            chips.push(StatusChip {
                label: format!("AUD {sign}{} ms", self.audio_delay_ms),
                action: ChipAction::ResetAudioDelay,
            });
        }
        if self.loop_file {
            chips.push(StatusChip {
                label: Msg::ChipLoop.text(lang).into(),
                action: ChipAction::ToggleLoop,
            });
        }
        if night_mode {
            chips.push(StatusChip {
                label: Msg::ChipNight.text(lang).into(),
                action: ChipAction::ToggleNightMode,
            });
        }
        if on_top {
            chips.push(StatusChip {
                label: Msg::ChipOnTop.text(lang).into(),
                action: ChipAction::ToggleOnTop,
            });
        }
        if self.aspect_override != AspectOverride::Auto {
            chips.push(StatusChip {
                label: self.aspect_override.label().into(),
                action: ChipAction::ResetAspect,
            });
        }
        if ab_active {
            chips.push(StatusChip {
                label: Msg::ChipAb.text(lang).into(),
                action: ChipAction::ExitAb,
            });
        }
        chips
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn osd_anim_eases_in_and_out_and_flags_pure_fade_out() {
        let mut anim = OsdAnim::new();
        let t0 = Instant::now();
        anim.set_targets(true, false, false, t0);
        assert!(anim.is_animating());
        assert!(!anim.pure_fade_out());

        let mid_in = anim.advance(t0 + Duration::from_millis(70), 1.0);
        assert!(mid_in.hud_alpha > 0.5 && mid_in.hud_alpha < 1.0);
        assert!(mid_in.hud_dy > 0.0 && mid_in.hud_dy < 6.0);

        let done_in = anim.advance(t0 + Duration::from_millis(140), 1.0);
        assert_eq!(done_in.hud_alpha, 1.0);
        assert_eq!(done_in.hud_dy, 0.0);
        assert!(!anim.is_animating());

        let t1 = t0 + Duration::from_millis(200);
        anim.set_targets(false, false, false, t1);
        assert!(anim.pure_fade_out());
        let mid_out = anim.advance(t1 + Duration::from_millis(120), 2.0);
        assert!(mid_out.hud_alpha > 0.0 && mid_out.hud_alpha < 0.5);
        assert!(mid_out.hud_dy > 0.0 && mid_out.hud_dy < 12.0);

        let done_out = anim.advance(t1 + Duration::from_millis(240), 2.0);
        assert_eq!(done_out.hud_alpha, 0.0);
        assert_eq!(done_out.hud_dy, 12.0);
        assert!(!anim.is_animating());
        assert!(!anim.pure_fade_out());
    }

    #[test]
    fn seek_drag_debounces_and_snaps_to_chapters() {
        let mut drag = SeekDrag::default();
        let rect = Rect {
            x: 100,
            y: 0,
            w: 1000,
            h: 20,
        };
        let chapters = vec![Chapter {
            start: 50.0,
            name: "OP".into(),
        }];
        let t0 = Instant::now();
        // x=595 is 5 px from chapter 50.0 at x=600 -> snaps to 50.0.
        let s0 = drag.begin(rect, 595.0, 100.0, &chapters, 1.0, t0);
        assert!((s0 - 50.0).abs() < 1e-6);

        // Moving 10 ms later is debounced.
        assert_eq!(
            drag.update(300.0, 100.0, &chapters, 1.0, t0 + Duration::from_millis(10)),
            None
        );
        // Poll at 30 ms flushes pending seek.
        let flushed = drag.poll_flush(t0 + Duration::from_millis(30)).unwrap();
        assert!((flushed - 20.0).abs() < 1e-6);
        assert_eq!(drag.finish(), None);
    }

    #[test]
    fn session_chips_and_reset_overrides_behave_cleanly() {
        let mut s = PlaybackSession {
            speed: 1.25,
            sub_delay_ms: 150,
            audio_delay_ms: -50,
            loop_file: true,
            aspect_override: AspectOverride::R4x3,
            ..PlaybackSession::default()
        };
        let chips = s.status_chips(true, true, true, UiLang::En);
        assert_eq!(chips.len(), 8);
        assert_eq!(chips[0].action, ChipAction::ResetSpeed);
        assert_eq!(chips[4].action, ChipAction::ToggleNightMode);
        assert_eq!(chips[7].action, ChipAction::ExitAb);

        s.reset_overrides();
        assert!(s.status_chips(false, false, false, UiLang::En).is_empty());
    }
}
