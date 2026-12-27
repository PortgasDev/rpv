//! Streaming pitch-preserving time-stretcher using Waveform Similarity Overlap-Add (WSOLA).
//!
//! Operates on interleaved `f32` frames at a fixed sample rate with a periodic Hann window
//! (`W = 2 * Hs`, `Hs = 20 ms`, search tolerance `delta = 15 ms`). Because the window is
//! periodic Hann with 50% overlap, adjacent grains satisfy exact COLA (`w[i] + w[i + Hs] == 1`)
//! and preserve waveform amplitude when phase-aligned.

use rpv_core::{Error, Result};
use std::f32::consts::TAU;

use crate::{MAX_CHANNELS, MAX_RATE, MIN_RATE};

/// Slowest supported playback tempo (0.25x, 4x longer output).
pub const MIN_TEMPO: f64 = 0.25;
/// Fastest supported playback tempo (4.0x, 4x shorter output).
pub const MAX_TEMPO: f64 = 4.0;

/// Streaming WSOLA time-stretcher for interleaved `f32` audio.
pub struct Wsola {
    rate: u32,
    channels: usize,
    tempo: f64,
    hop_s: usize,
    window_len: usize,
    delta: usize,
    window: Vec<f32>,
    /// Interleaved input samples starting at absolute input frame index `in_base`.
    in_buf: Vec<f32>,
    in_base: i64,
    /// Total input frames received since creation or last [`Self::reset`].
    in_total: u64,
    /// Fractional nominal input frame index for the next synthesis hop.
    read_pos: f64,
    /// Natural continuation of the previous grain (`hop_s * channels` interleaved samples).
    ref_buf: Vec<f32>,
    /// Pending overlap-add tail (`hop_s * channels` interleaved samples).
    ola: Vec<f32>,
    /// Scratch buffer for windowed grain accumulation on `finish`.
    has_prev: bool,
    emitted: u64,
    finished: bool,
    coarse_step: usize,
    coarse_stride: usize,
}

impl Wsola {
    /// Creates a WSOLA stretcher for `rate` Hz, `channels` interleaved `f32` channels, and
    /// playback `tempo` in [`MIN_TEMPO`]..=[`MAX_TEMPO`].
    pub fn new(rate: u32, channels: usize, tempo: f64) -> Result<Self> {
        if !(MIN_RATE..=MAX_RATE).contains(&rate) {
            return Err(Error::Invalid(format!(
                "wsola sample rate {rate} outside {MIN_RATE}..={MAX_RATE}"
            )));
        }
        if channels == 0 || channels > MAX_CHANNELS {
            return Err(Error::Invalid(format!(
                "wsola channel count {channels} outside 1..={MAX_CHANNELS}"
            )));
        }
        if !tempo.is_finite() || !(MIN_TEMPO..=MAX_TEMPO).contains(&tempo) {
            return Err(Error::Invalid(format!(
                "wsola tempo {tempo} outside {MIN_TEMPO}..={MAX_TEMPO}"
            )));
        }
        let hop_s = (f64::from(rate) * 0.020).round().max(16.0) as usize;
        let window_len = hop_s * 2;
        let delta = (f64::from(rate) * 0.015).round().max(16.0) as usize;
        let window: Vec<f32> = (0..window_len)
            .map(|i| 0.5 * (1.0 - (TAU * i as f32 / window_len as f32).cos()))
            .collect();
        let (coarse_step, coarse_stride) = if rate > 48_000 { (8, 8) } else { (4, 4) };
        Ok(Self {
            rate,
            channels,
            tempo,
            hop_s,
            window_len,
            delta,
            window,
            in_buf: Vec::new(),
            in_base: 0,
            in_total: 0,
            read_pos: 0.0,
            ref_buf: vec![0.0; hop_s * channels],
            ola: vec![0.0; hop_s * channels],
            has_prev: false,
            emitted: 0,
            finished: false,
            coarse_step,
            coarse_stride,
        })
    }

    pub fn sample_rate(&self) -> u32 {
        self.rate
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    pub fn tempo(&self) -> f64 {
        self.tempo
    }

    /// Synthesis hop size in frames (20 ms).
    pub fn hop_frames(&self) -> usize {
        self.hop_s
    }

    /// Analysis/synthesis window size in frames (40 ms, `2 * hop_frames`).
    pub fn window_frames(&self) -> usize {
        self.window_len
    }

    /// Output frames emitted so far.
    pub fn output_frames(&self) -> u64 {
        self.emitted
    }

    /// Total input frames fed so far.
    pub fn input_frames(&self) -> u64 {
        self.in_total
    }

    /// Nominal remaining latency in output frames before `finish`.
    pub fn lag_frames(&self) -> f64 {
        self.in_total as f64 / self.tempo - self.emitted as f64
    }

    /// Expected total output frames for `input_frames` at the current constant tempo.
    pub fn expected_output_frames(&self, input_frames: u64) -> u64 {
        (input_frames as f64 / self.tempo).round() as u64
    }

    /// Updates tempo smoothly without clearing buffered state or overlap-add phase.
    pub fn set_tempo(&mut self, tempo: f64) -> Result<()> {
        if !tempo.is_finite() {
            return Err(Error::Invalid("wsola tempo is not finite".into()));
        }
        self.tempo = tempo.clamp(MIN_TEMPO, MAX_TEMPO);
        Ok(())
    }

    /// Clears streaming state so the stretcher can be reused for a new segment or seek.
    pub fn reset(&mut self) {
        self.in_buf.clear();
        self.in_base = 0;
        self.in_total = 0;
        self.read_pos = 0.0;
        self.ref_buf.fill(0.0);
        self.ola.fill(0.0);
        self.has_prev = false;
        self.emitted = 0;
        self.finished = false;
    }

    /// Feeds interleaved `f32` frames and appends all ready time-stretched output frames.
    pub fn process(&mut self, input: &[f32], output: &mut Vec<f32>) -> Result<usize> {
        if self.finished {
            return Err(Error::Eof);
        }
        if !input.len().is_multiple_of(self.channels) {
            return Err(Error::Invalid(format!(
                "wsola input has {} samples, not a multiple of {} channels",
                input.len(),
                self.channels
            )));
        }
        let frames = input.len() / self.channels;
        if frames > 0 {
            self.in_buf.extend_from_slice(input);
            self.in_total += frames as u64;
        }
        let produced = self.pump(false, output);
        self.compact();
        Ok(produced)
    }

    /// Flushes buffered input and emits remaining output frames so total length matches `in / tempo`.
    pub fn finish(&mut self, output: &mut Vec<f32>) -> Result<usize> {
        if self.finished {
            return Ok(0);
        }
        let mut produced = 0usize;
        if self.in_total > 0 {
            let remaining_in = (self.in_total as f64 - self.read_pos).max(0.0);
            let target_tail_frames = (remaining_in / self.tempo).round() as usize;
            let target_total = self.emitted + target_tail_frames as u64;

            // Zero-pad enough room so the final search/window reads never go out of bounds.
            let need_end = self.read_pos.round() as i64
                + (target_tail_frames as f64 * self.tempo).ceil() as i64
                + (self.delta + self.window_len) as i64;
            let cur_end = self.in_end();
            if need_end > cur_end {
                let pad_frames = (need_end - cur_end) as usize;
                self.in_buf
                    .resize(self.in_buf.len() + pad_frames * self.channels, 0.0);
            }

            // Produce grains while we still need output, clamping the final hop to target_total.
            if !self.has_prev {
                let hop_out = self.hop_s.min(target_tail_frames);
                if hop_out > 0 {
                    let ch = self.channels;
                    let end = hop_out * ch;
                    output.extend_from_slice(&self.in_buf[..end]);
                    self.copy_window_into_ref_and_ola(0);
                    self.read_pos += self.hop_s as f64 * self.tempo;
                    self.has_prev = true;
                    self.emitted += hop_out as u64;
                    produced += hop_out;
                }
            }
            while self.emitted < target_total {
                let remaining = (target_total - self.emitted) as usize;
                let take = remaining.min(self.hop_s);
                self.synthesize_one(take, output);
                produced += take;
            }
        }
        self.finished = true;
        self.in_buf.clear();
        Ok(produced)
    }

    fn in_end(&self) -> i64 {
        self.in_base + (self.in_buf.len() / self.channels) as i64
    }

    fn pump(&mut self, _flushing: bool, output: &mut Vec<f32>) -> usize {
        let mut produced = 0usize;
        let in_end = self.in_end();
        while self.emitted < u64::MAX {
            if !self.has_prev {
                if in_end < self.window_len as i64 {
                    break;
                }
                // Emit the first hop directly with zero fade-in so start-of-stream is unity gain.
                let ch = self.channels;
                output.extend_from_slice(&self.in_buf[..self.hop_s * ch]);
                self.copy_window_into_ref_and_ola(0);
                self.read_pos += self.hop_s as f64 * self.tempo;
                self.has_prev = true;
                self.emitted += self.hop_s as u64;
                produced += self.hop_s;
                continue;
            }
            let nom = self.read_pos.round() as i64;
            let search_max = nom + self.delta as i64;
            if search_max + self.window_len as i64 > in_end {
                break;
            }
            self.synthesize_one(self.hop_s, output);
            produced += self.hop_s;
        }
        produced
    }

    fn copy_window_into_ref_and_ola(&mut self, pos: i64) {
        let ch = self.channels;
        let start_frame = (pos - self.in_base).max(0) as usize + self.hop_s;
        let start = start_frame * ch;
        let len = self.hop_s * ch;
        self.ref_buf
            .copy_from_slice(&self.in_buf[start..start + len]);
        for f in 0..self.hop_s {
            let w = self.window[self.hop_s + f];
            let src_off = start + f * ch;
            let dst_off = f * ch;
            for c in 0..ch {
                self.ola[dst_off + c] = self.in_buf[src_off + c] * w;
            }
        }
    }

    fn synthesize_one(&mut self, emit_frames: usize, output: &mut Vec<f32>) {
        let ch = self.channels;
        let nom = self.read_pos.round() as i64;
        let search_min = (nom - self.delta as i64).max(self.in_base).max(0);
        let search_max = (nom + self.delta as i64)
            .min(self.in_end() - self.window_len as i64)
            .max(search_min);

        let best_pos = self.find_best_position(nom, search_min, search_max);
        let best_offset = (best_pos - self.in_base) as usize;
        let base_sample = best_offset * ch;

        output.reserve(emit_frames * ch);
        for f in 0..emit_frames {
            let w_rise = self.window[f];
            let src_off = base_sample + f * ch;
            let ola_off = f * ch;
            for c in 0..ch {
                output.push(self.ola[ola_off + c] + self.in_buf[src_off + c] * w_rise);
            }
        }
        self.copy_window_into_ref_and_ola(best_pos);
        self.read_pos += self.hop_s as f64 * self.tempo;
        self.emitted += emit_frames as u64;
    }

    fn find_best_position(&self, nom: i64, search_min: i64, search_max: i64) -> i64 {
        let clamped_nom = nom.clamp(search_min, search_max);
        if search_min >= search_max {
            return clamped_nom;
        }
        let ch = self.channels;
        let len_samples = self.hop_s * ch;
        let ref_energy = energy(&self.ref_buf[..len_samples], 1);
        if ref_energy < 1e-10 {
            return clamped_nom;
        }

        // Coarse search over candidate positions with strided samples.
        let coarse_stride = self.coarse_stride;
        let ref_energy_coarse = energy(&self.ref_buf[..len_samples], coarse_stride);
        let mut best_coarse = clamped_nom;
        let mut best_score = f64::NEG_INFINITY;
        if ref_energy_coarse >= 1e-10 {
            let mut cand = search_min;
            while cand <= search_max {
                let start = ((cand - self.in_base) as usize) * ch;
                let score = ncc(
                    &self.in_buf[start..start + len_samples],
                    &self.ref_buf[..len_samples],
                    ref_energy_coarse,
                    coarse_stride,
                );
                if score > best_score {
                    best_score = score;
                    best_coarse = cand;
                }
                cand += self.coarse_step as i64;
            }
        }

        // Fine search around the coarse peak at full sample resolution.
        let fine_min = (best_coarse - self.coarse_step as i64).max(search_min);
        let fine_max = (best_coarse + self.coarse_step as i64).min(search_max);
        let mut best = best_coarse;
        let mut best_fine = f64::NEG_INFINITY;
        for cand in fine_min..=fine_max {
            let start = ((cand - self.in_base) as usize) * ch;
            let score = ncc(
                &self.in_buf[start..start + len_samples],
                &self.ref_buf[..len_samples],
                ref_energy,
                1,
            );
            if score > best_fine {
                best_fine = score;
                best = cand;
            }
        }
        if best_fine <= f64::NEG_INFINITY {
            clamped_nom
        } else {
            best
        }
    }

    fn compact(&mut self) {
        if !self.has_prev {
            return;
        }
        let keep_from = (self.read_pos.round() as i64 - self.delta as i64).max(0);
        let drop_frames = (keep_from - self.in_base).max(0) as usize;
        if drop_frames < self.hop_s {
            return;
        }
        let avail_frames = self.in_buf.len() / self.channels;
        let drop_frames = drop_frames.min(avail_frames);
        if drop_frames > 0 {
            self.in_buf.drain(..drop_frames * self.channels);
            self.in_base += drop_frames as i64;
        }
    }
}

fn energy(samples: &[f32], stride: usize) -> f64 {
    let mut sum = 0.0f64;
    let mut i = 0;
    while i < samples.len() {
        let v = f64::from(samples[i]);
        sum += v * v;
        i += stride;
    }
    sum
}

fn ncc(cand: &[f32], reference: &[f32], ref_energy: f64, stride: usize) -> f64 {
    let mut dot = 0.0f64;
    let mut cand_energy = 0.0f64;
    let mut i = 0;
    while i < cand.len() {
        let a = f64::from(cand[i]);
        let b = f64::from(reference[i]);
        dot += a * b;
        cand_energy += a * a;
        i += stride;
    }
    if cand_energy < 1e-10 {
        return f64::NEG_INFINITY;
    }
    dot / (cand_energy * ref_energy).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine_wave(rate: u32, channels: usize, freq: f64, frames: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(frames * channels);
        for n in 0..frames {
            let phase = std::f64::consts::TAU * freq * n as f64 / f64::from(rate);
            let sample = (phase.sin() * 0.8) as f32;
            for c in 0..channels {
                if c == 0 {
                    out.push(sample);
                } else {
                    out.push((phase.cos() * 0.8) as f32);
                }
            }
        }
        out
    }

    fn estimate_frequency(samples: &[f32], channels: usize, channel: usize, rate: u32) -> f64 {
        let frames = samples.len() / channels;
        let skip = frames / 10;
        let end = frames - skip;
        let mut crossings = 0usize;
        let mut prev = samples[skip * channels + channel];
        for n in (skip + 1)..end {
            let cur = samples[n * channels + channel];
            if prev <= 0.0 && cur > 0.0 {
                crossings += 1;
            }
            prev = cur;
        }
        let duration_s = (end - skip) as f64 / f64::from(rate);
        crossings as f64 / duration_s
    }

    #[test]
    fn rejects_invalid_parameters() {
        assert!(Wsola::new(7_999, 2, 1.0).is_err());
        assert!(Wsola::new(48_000, 0, 1.0).is_err());
        assert!(Wsola::new(48_000, MAX_CHANNELS + 1, 1.0).is_err());
        assert!(Wsola::new(48_000, 2, 0.24).is_err());
        assert!(Wsola::new(48_000, 2, 4.01).is_err());
        assert!(Wsola::new(48_000, 2, f64::NAN).is_err());
    }

    #[test]
    fn preserves_pitch_and_duration_across_tempos() {
        let rate = 48_000u32;
        let input_frames = rate as usize * 2;
        let input = sine_wave(rate, 2, 440.0, input_frames);
        for tempo in [0.5, 0.75, 1.25, 1.5, 2.0, 4.0] {
            let mut wsola = Wsola::new(rate, 2, tempo).unwrap();
            let mut out = Vec::new();
            for chunk in input.chunks(1024 * 2) {
                wsola.process(chunk, &mut out).unwrap();
            }
            wsola.finish(&mut out).unwrap();
            let out_frames = out.len() / 2;
            let expected = wsola.expected_output_frames(input_frames as u64) as usize;
            let hop = wsola.hop_frames();
            assert!(
                out_frames.abs_diff(expected) <= hop,
                "tempo {tempo}: got {out_frames} frames, expected {expected} (hop {hop})"
            );
            let freq_l = estimate_frequency(&out, 2, 0, rate);
            let freq_r = estimate_frequency(&out, 2, 1, rate);
            assert!(
                (freq_l - 440.0).abs() <= 5.0 && (freq_r - 440.0).abs() <= 5.0,
                "tempo {tempo}: freq L={freq_l:.2} Hz R={freq_r:.2} Hz"
            );
            let mut max_amp = 0.0f32;
            for &v in &out {
                assert!(v.is_finite(), "tempo {tempo}: non-finite sample");
                max_amp = max_amp.max(v.abs());
            }
            assert!(
                max_amp <= 1.05,
                "tempo {tempo}: amplitude overshoot {max_amp}"
            );
        }
    }

    #[test]
    fn preserves_stereo_phase_relationship() {
        let rate = 48_000u32;
        let input_frames = rate as usize * 2;
        let input = sine_wave(rate, 2, 440.0, input_frames);
        let mut wsola = Wsola::new(rate, 2, 1.5).unwrap();
        let mut out = Vec::new();
        wsola.process(&input, &mut out).unwrap();
        wsola.finish(&mut out).unwrap();
        // sin and cos are orthogonal: inner product near 0, energies equal.
        let frames = out.len() / 2;
        let start = frames / 5;
        let end = frames - start;
        let mut dot = 0.0f64;
        let mut e_l = 0.0f64;
        let mut e_r = 0.0f64;
        for f in start..end {
            let l = f64::from(out[f * 2]);
            let r = f64::from(out[f * 2 + 1]);
            dot += l * r;
            e_l += l * l;
            e_r += r * r;
        }
        let corr = (dot / (e_l * e_r).sqrt()).abs();
        assert!(corr < 0.05, "stereo quadrature broke: corr={corr:.4}");
    }

    #[test]
    fn silence_passes_through_without_nans() {
        let mut wsola = Wsola::new(48_000, 2, 1.5).unwrap();
        let mut out = Vec::new();
        wsola.process(&vec![0.0; 48_000 * 2], &mut out).unwrap();
        wsola.finish(&mut out).unwrap();
        assert!(out.iter().all(|&s| s == 0.0));
        assert_eq!(out.len() / 2, wsola.expected_output_frames(48_000) as usize);
    }

    #[test]
    fn reset_matches_fresh_and_live_tempo_change_is_bounded() {
        let rate = 48_000u32;
        let input = sine_wave(rate, 2, 440.0, rate as usize);
        let mut a = Wsola::new(rate, 2, 1.25).unwrap();
        let mut out_a = Vec::new();
        a.process(&input, &mut out_a).unwrap();
        a.finish(&mut out_a).unwrap();

        let mut b = Wsola::new(rate, 2, 1.25).unwrap();
        let mut scratch = Vec::new();
        b.process(&input[..10_000], &mut scratch).unwrap();
        b.set_tempo(2.0).unwrap();
        b.process(&input[10_000..20_000], &mut scratch).unwrap();
        b.finish(&mut scratch).unwrap();
        b.reset();
        b.set_tempo(1.25).unwrap();
        let mut out_b = Vec::new();
        b.process(&input, &mut out_b).unwrap();
        b.finish(&mut out_b).unwrap();
        assert_eq!(out_a.len(), out_b.len());
        assert_eq!(
            out_a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            out_b.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );

        let mut live = Wsola::new(rate, 2, 1.0).unwrap();
        let mut out_live = Vec::new();
        let mid = input.len() / 2;
        live.process(&input[..mid], &mut out_live).unwrap();
        live.set_tempo(1.5).unwrap();
        live.process(&input[mid..], &mut out_live).unwrap();
        live.finish(&mut out_live).unwrap();
        assert!(out_live.iter().all(|v| v.is_finite() && v.abs() <= 1.05));
    }
}
