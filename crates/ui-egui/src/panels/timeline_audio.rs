//! Real-time `tinyaudio` interactive audio engine (`AudioPlayer`) and multi-track Timeline audio UI:
//! - In-Frame Waveform Overlay (renders peaks directly inside `exposure_strip` cells with 0 extra height)
//! - Two-row multi-track audio headers (Color, Rename, Mute, Solo, Lock, Waveform Show/Hide, dB Vol, Pan, Visual WF Gain, Add/Remove)
//! - Non-destructive clip gestures (Select, Move across tracks with 6px Snap & Ghosts, Trim L/R, Fade In/Out, Alt+Slip, Split, Join, Copy/Cut/Paste, Delete/Ripple Delete).

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError, TryLockError};

#[cfg(not(target_arch = "wasm32"))]
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};

use egui::{Rect, RichText, Sense, Stroke, StrokeKind, pos2, vec2};
use photocraft_doc::{
    AudioAsset, AudioClip, AudioClipId, AudioMarker, AudioMarkerKind, AudioTimeline, AudioTrack, AudioTrackId,
    FadeCurve, Timeline, VolumePoint,
};
use serde_json::{Value, json};

use crate::theme::Tokens;
use crate::timeline_ui::{TimelineSelection, playhead_color};

/// Height of a frame-aligned Audio Waveform Track row.
pub(crate) const AUDIO_ROW_H: f32 = 48.0;
pub(crate) const AUDIO_DROP_ZONE_H: f32 = 26.0;
pub(crate) const DEFAULT_SCRUB_WINDOW_MS: f32 = 95.0;
pub(crate) const MIN_SCRUB_WINDOW_MS: f32 = 20.0;
pub(crate) const MAX_SCRUB_WINDOW_MS: f32 = 180.0;
pub(crate) const PLAYBACK_SPEEDS: [f32; 6] = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0];

const OUTPUT_SAMPLE_RATE_F64: f64 = 48_000.0;
const MIX_HEADROOM_GAIN: f32 = 0.891_250_9; // -1 dB headroom (matches audio_mix.rs)
const LIMITER_THRESHOLD: f32 = 0.85;
const LIMITER_KNEE: f32 = 0.045; // ceiling 0.895 (< 0.90)
#[cfg(not(target_arch = "wasm32"))]
const DEVICE_RETRY_COOLDOWN: std::time::Duration = std::time::Duration::from_secs(2);
const CROSSFADE_SAMPLES: usize = 240; // ~5.0 ms @ 48 kHz
const SCRUB_FADE_IN_SAMPLES: usize = 96; // ~2.0 ms @ 48 kHz
const SCRUB_TAIL_FADE_SAMPLES: usize = 192; // ~4.0 ms @ 48 kHz
const MAX_FADE_VOICES: usize = 4;
const FORWARD_SCRUB_EXTEND_MAX_SEC: f64 = 0.120;
const FORWARD_SCRUB_BEHIND_TOL_SEC: f64 = 0.015;
const BACKWARD_SCRUB_MIN_SLICE_SAMPLES: usize = 2160; // ~45.0 ms @ 48 kHz
const CLOCK_STATE_STOPPED: u8 = 0;
const CLOCK_STATE_RUNNING: u8 = 1;
const CLOCK_STATE_WRAPPED: u8 = 2;
const SNAP_THRESHOLD_PX: f32 = 6.0;
const MIN_CLIP_DUR_SEC: f64 = 0.01;
const EDGE_HIT_PX: f32 = 7.0;
const CORNER_HIT_W: f32 = 10.0;
const CORNER_HIT_H: f32 = 10.0;
const PLAYHEAD_HIT_PX: f32 = 4.0;
const GAIN_LINE_MIN_TRACK_H: f32 = 36.0;
const GAIN_LINE_HIT_PX: f32 = 7.0;
const VOL_POINT_HIT_PX: f32 = 8.0;
const VOL_SEG_HIT_PX: f32 = 7.0;
const DRAG_DEADZONE_PX: f32 = 4.0;
const GAIN_ZERO_Y_FRAC: f32 = 0.35;
const GAIN_ZERO_SNAP_DB: f32 = 0.4;
const LEGACY_DEFAULT_TRACK_H: f32 = 34.0;
pub(crate) const MIN_AUDIO_TRACK_H: f32 = 22.0;
pub(crate) const MAX_AUDIO_TRACK_H: f32 = 160.0;
pub(crate) const DEFAULT_QUICK_DUCK_RAMP_SEC: f64 = 0.25;

pub(crate) const AUDIO_COLOR_PRESETS: [[u8; 4]; 8] = [
    [76, 154, 248, 255],
    [68, 198, 134, 255],
    [240, 168, 64, 255],
    [186, 114, 242, 255],
    [236, 98, 128, 255],
    [64, 200, 212, 255],
    [146, 206, 78, 255],
    [244, 124, 72, 255],
];

type AudioLoopKey = (u64, u32, u32, usize, usize);

/// Returns horizontal frame count covering both `scene_len` and the farthest visible audio clip end.
pub(crate) fn audio_scroll_frames(scene_len: usize, audio: Option<&AudioTimeline>, fps: f32) -> usize {
    let Some(audio) = audio else { return scene_len };
    let max_end_sec = audio
        .tracks
        .iter()
        .filter(|tr| tr.visible)
        .flat_map(|tr| tr.clips.iter())
        .map(AudioClip::timeline_end_sec)
        .fold(0.0_f64, f64::max);
    if max_end_sec <= 0.0 {
        return scene_len;
    }
    let audio_frames = (max_end_sec * f64::from(fps.max(1e-3))).ceil() as usize + 2;
    scene_len.max(audio_frames)
}

/// Authoritative audio clock snapshot sampled on the UI thread during playback.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PlaybackClockSample {
    /// Kept for clock state compatibility; the persistent stream starts immediately.
    #[allow(dead_code)]
    Pending,
    /// Audio playback is active at `timeline_sec`; `wrapped_end` is true once a non-looping
    /// `play_from` slice reaches the work-area end and needs to transition into loop playback.
    Running { timeline_sec: f64, wrapped_end: bool },
    /// No active audio playback clock.
    Stopped,
}

fn stereo_pan_gains(pan: f32) -> (f32, f32) {
    let p = if pan.is_finite() { pan.clamp(-1.0, 1.0) } else { 0.0 };
    let angle = (p + 1.0) * 0.5 * std::f32::consts::FRAC_PI_2;
    (angle.cos(), angle.sin())
}

fn apply_headroom_limiter(sample: f32) -> f32 {
    if !sample.is_finite() {
        return 0.0;
    }
    let v = sample * MIX_HEADROOM_GAIN;
    let abs = v.abs();
    if abs <= LIMITER_THRESHOLD {
        v
    } else {
        v.signum() * (LIMITER_THRESHOLD + LIMITER_KNEE * ((abs - LIMITER_THRESHOLD) / LIMITER_KNEE).tanh())
    }
}

fn eval_volume_points_gain(pts: &[VolumePoint], fallback_gain: f32, local_sec: f64) -> f32 {
    let Some(first) = pts.first() else {
        return if fallback_gain.is_finite() { fallback_gain.clamp(0.0, 2.0) } else { 1.0 };
    };
    if !local_sec.is_finite() || local_sec <= first.time_sec {
        return if first.gain.is_finite() { first.gain.clamp(0.0, 2.0) } else { 1.0 };
    }
    let Some(last) = pts.last() else {
        return if fallback_gain.is_finite() { fallback_gain.clamp(0.0, 2.0) } else { 1.0 };
    };
    if local_sec >= last.time_sec {
        return if last.gain.is_finite() { last.gain.clamp(0.0, 2.0) } else { 1.0 };
    }
    let idx = pts.partition_point(|pt| pt.time_sec <= local_sec);
    let Some(a) = idx.checked_sub(1).and_then(|i| pts.get(i)) else {
        return if first.gain.is_finite() { first.gain.clamp(0.0, 2.0) } else { 1.0 };
    };
    let Some(b) = pts.get(idx) else {
        return if last.gain.is_finite() { last.gain.clamp(0.0, 2.0) } else { 1.0 };
    };
    let ga = if a.gain.is_finite() { a.gain.clamp(0.0, 2.0) } else { 1.0 };
    let gb = if b.gain.is_finite() { b.gain.clamp(0.0, 2.0) } else { 1.0 };
    let span = b.time_sec - a.time_sec;
    if !span.is_finite() || span <= 1e-9 {
        return gb;
    }
    let t = ((local_sec - a.time_sec) / span).clamp(0.0, 1.0) as f32;
    (ga + (gb - ga) * t).clamp(0.0, 2.0)
}

#[derive(Clone, Debug)]
struct PreparedClip {
    timeline_start_sec: f64,
    duration_sec: f64,
    source_offset_sec: f64,
    playback_rate: f64,
    gain: f32,
    volume_points: Vec<VolumePoint>,
    fade_in_sec: f64,
    fade_out_sec: f64,
    fade_curve: FadeCurve,
    pan_l: f32,
    pan_r: f32,
    track_vol: f32,
    asset_dur: f64,
    asset_sr: f64,
    asset: Arc<AudioAsset>,
}

impl PreparedClip {
    fn eval_gain_at(&self, local_sec: f64) -> f32 {
        eval_volume_points_gain(&self.volume_points, self.gain, local_sec)
    }

    fn fade_envelope(&self, local_sec: f64) -> f32 {
        let dur = self.duration_sec.max(1e-6);
        let mut env = 1.0_f64;
        if self.fade_in_sec > 1e-6 && local_sec < self.fade_in_sec {
            env *= self.fade_curve.eval(local_sec / self.fade_in_sec);
        }
        if self.fade_out_sec > 1e-6 && local_sec > dur - self.fade_out_sec {
            env *= self.fade_curve.eval((dur - local_sec) / self.fade_out_sec);
        }
        env.clamp(0.0, 1.0) as f32
    }
}

#[derive(Clone, Debug, Default)]
struct PreparedAudioMix {
    clips: Vec<PreparedClip>,
}

impl PreparedAudioMix {
    fn from_timeline(audio: &AudioTimeline) -> Self {
        let mut clips = Vec::new();
        for track in &audio.tracks {
            if !audio.track_is_audible(track) {
                continue;
            }
            let (pan_l, pan_r) = stereo_pan_gains(track.pan);
            let track_vol = track.volume.clamp(0.0, 2.0);
            for clip in &track.clips {
                let Some(asset) = audio.assets.get(&clip.asset_id) else { continue };
                let asset_dur = asset.duration_seconds();
                if asset_dur <= 0.0 || asset.frame_count() == 0 {
                    continue;
                }
                clips.push(PreparedClip {
                    timeline_start_sec: clip.timeline_start_sec,
                    duration_sec: clip.duration_sec,
                    source_offset_sec: clip.source_offset_sec.clamp(0.0, asset_dur),
                    playback_rate: f64::from(clip.playback_rate.clamp(0.25, 4.0)),
                    gain: clip.gain.clamp(0.0, 2.0),
                    volume_points: clip.volume_points.clone(),
                    fade_in_sec: clip.fade_in_sec,
                    fade_out_sec: clip.fade_out_sec,
                    fade_curve: clip.fade_curve,
                    pan_l,
                    pan_r,
                    track_vol,
                    asset_dur,
                    asset_sr: f64::from(asset.sample_rate.max(1)),
                    asset: Arc::clone(asset),
                });
            }
        }
        Self { clips }
    }

    fn sample_stereo(&self, timeline_sec: f64) -> (f32, f32) {
        if !timeline_sec.is_finite() {
            return (0.0, 0.0);
        }
        let mut sum_l = 0.0f32;
        let mut sum_r = 0.0f32;
        for clip in &self.clips {
            let local_sec = timeline_sec - clip.timeline_start_sec;
            if !(0.0..clip.duration_sec).contains(&local_sec) {
                continue;
            }
            let src_sec = (clip.source_offset_sec + local_sec * clip.playback_rate).clamp(0.0, clip.asset_dur);
            let (sl, sr) = sample_cubic_stereo(&clip.asset, src_sec * clip.asset_sr);
            let g = clip.eval_gain_at(local_sec) * clip.track_vol * clip.fade_envelope(local_sec);
            sum_l += sl * g * clip.pan_l;
            sum_r += sr * g * clip.pan_r;
        }
        (sum_l, sum_r)
    }
}

fn read_pcm_stereo(pcm: &[i16], ch: usize, idx: usize) -> (f32, f32) {
    let base = idx.saturating_mul(ch);
    let Some(slice) = pcm.get(base..base + ch) else { return (0.0, 0.0) };
    if ch == 1 {
        let v = f32::from(slice.first().copied().unwrap_or(0)) / 32_768.0;
        (v, v)
    } else {
        let l = f32::from(slice.first().copied().unwrap_or(0)) / 32_768.0;
        let r = f32::from(slice.get(1).copied().unwrap_or(0)) / 32_768.0;
        (l, r)
    }
}

fn catmull_rom(y0: f32, y1: f32, y2: f32, y3: f32, t: f32) -> f32 {
    let t2 = t * t;
    let t3 = t2 * t;
    0.5 * ((2.0 * y1)
        + (-y0 + y2) * t
        + (2.0 * y0 - 5.0 * y1 + 4.0 * y2 - y3) * t2
        + (-y0 + 3.0 * y1 - 3.0 * y2 + y3) * t3)
}

fn sample_cubic_stereo(asset: &photocraft_doc::AudioAsset, frame_pos: f64) -> (f32, f32) {
    let total = asset.frame_count();
    if total == 0 || !frame_pos.is_finite() {
        return (0.0, 0.0);
    }
    let clamped = frame_pos.clamp(0.0, (total - 1) as f64);
    let i1 = (clamped.floor() as usize).min(total - 1);
    let ch = usize::from(asset.channels.max(1));
    let frac = (clamped - i1 as f64) as f32;
    if frac < 1e-6 || total < 4 {
        return read_pcm_stereo(&asset.pcm_i16, ch, i1);
    }
    let i0 = i1.saturating_sub(1);
    let i2 = (i1 + 1).min(total - 1);
    let i3 = (i1 + 2).min(total - 1);
    let (l0, r0) = read_pcm_stereo(&asset.pcm_i16, ch, i0);
    let (l1, r1) = read_pcm_stereo(&asset.pcm_i16, ch, i1);
    let (l2, r2) = read_pcm_stereo(&asset.pcm_i16, ch, i2);
    let (l3, r3) = read_pcm_stereo(&asset.pcm_i16, ch, i3);
    (catmull_rom(l0, l1, l2, l3, frac), catmull_rom(r0, r1, r2, r3, frac))
}

#[derive(Clone, Debug)]
struct FadeVoice {
    pos_sec: f64,
    rate: f64,
    gain: f32,
    remaining: usize,
    total: usize,
}

impl FadeVoice {
    fn next_sample(&mut self, audio: Option<&PreparedAudioMix>, sample_rate: f64) -> (f32, f32) {
        if self.remaining == 0 || self.total == 0 {
            return (0.0, 0.0);
        }
        let env = (self.remaining as f32 / self.total as f32) * self.gain;
        let (l, r) = audio.map_or((0.0, 0.0), |a| a.sample_stereo(self.pos_sec));
        self.pos_sec += self.rate / sample_rate;
        self.remaining -= 1;
        (l * env, r * env)
    }
}

#[derive(Default)]
enum StreamMode {
    #[default]
    Idle,
    Play {
        pos_sec: f64,
        start_sec: f64,
        end_sec: f64,
        rate: f64,
        is_loop: bool,
        wrapped_end: bool,
        cur_env: f32,
    },
    Scrub {
        pos_sec: f64,
        remaining_samples: usize,
        played_samples: usize,
        gain: f32,
        cur_env: f32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ScrubDir {
    Step,
    ForwardDrag,
    BackwardDrag,
}

#[derive(Clone, Copy, Debug)]
pub struct ScrubOptions {
    pub exact_frame: bool,
    pub window_ms: f32,
    pub volume: f32,
    pub is_drag: bool,
    pub mute_backward_drag: bool,
}

struct AudioStreamState {
    audio: Option<Arc<PreparedAudioMix>>,
    pending_retire: Vec<Arc<PreparedAudioMix>>,
    mode: StreamMode,
    prev_voices: Vec<FadeVoice>,
    sample_rate: f64,
}

impl Default for AudioStreamState {
    fn default() -> Self {
        Self {
            audio: None,
            pending_retire: Vec::new(),
            mode: StreamMode::Idle,
            prev_voices: Vec::with_capacity(MAX_FADE_VOICES),
            sample_rate: OUTPUT_SAMPLE_RATE_F64,
        }
    }
}

impl AudioStreamState {
    fn push_fade_voice(&mut self, voice: FadeVoice) {
        if self.prev_voices.len() >= MAX_FADE_VOICES
            && let Some((idx, _)) = self.prev_voices.iter().enumerate().min_by_key(|(_, v)| v.remaining)
        {
            self.prev_voices.swap_remove(idx);
        }
        self.prev_voices.push(voice);
    }

    fn snapshot_active_to_prev(&mut self) {
        match self.mode {
            StreamMode::Play {
                pos_sec,
                rate,
                cur_env,
                wrapped_end: false,
                ..
            } if cur_env > 1e-4 => {
                self.push_fade_voice(FadeVoice {
                    pos_sec,
                    rate,
                    gain: cur_env,
                    remaining: CROSSFADE_SAMPLES,
                    total: CROSSFADE_SAMPLES,
                });
            }
            StreamMode::Scrub {
                pos_sec,
                gain,
                cur_env,
                remaining_samples,
                ..
            } if remaining_samples > 0 && cur_env > 1e-4 => {
                self.push_fade_voice(FadeVoice {
                    pos_sec,
                    rate: 1.0,
                    gain: gain * cur_env,
                    remaining: SCRUB_TAIL_FADE_SAMPLES,
                    total: SCRUB_TAIL_FADE_SAMPLES,
                });
            }
            _ => {}
        }
    }

    fn mix_prev_voices(&mut self) -> (f32, f32) {
        if self.prev_voices.is_empty() {
            return (0.0, 0.0);
        }
        let audio = self.audio.as_deref();
        let sr = self.sample_rate;
        let (mut sum_l, mut sum_r) = (0.0f32, 0.0f32);
        for voice in &mut self.prev_voices {
            let (l, r) = voice.next_sample(audio, sr);
            sum_l += l;
            sum_r += r;
        }
        self.prev_voices.retain(|v| v.remaining > 0);
        (sum_l, sum_r)
    }

    fn render_play_frame(&mut self) -> (f32, f32) {
        let StreamMode::Play {
            pos_sec,
            start_sec,
            end_sec,
            rate,
            is_loop,
            wrapped_end,
            cur_env,
        } = &mut self.mode
        else {
            return (0.0, 0.0);
        };
        if *wrapped_end {
            return (0.0, 0.0);
        }
        let env = *cur_env;
        let (l, r) = self
            .audio
            .as_deref()
            .map_or((0.0, 0.0), |audio| audio.sample_stereo(*pos_sec));
        *cur_env = (*cur_env + 1.0 / CROSSFADE_SAMPLES as f32).min(1.0);
        *pos_sec += *rate / self.sample_rate;
        if *pos_sec >= *end_sec {
            let fade_gain = *cur_env;
            let old_pos = *pos_sec;
            let old_rate = *rate;
            if *is_loop {
                let dur = (*end_sec - *start_sec).max(1e-4);
                *pos_sec = *start_sec + ((old_pos - *end_sec) % dur);
                *cur_env = 0.0;
            } else {
                *pos_sec = *end_sec;
                *cur_env = 0.0;
                *wrapped_end = true;
            }
            if fade_gain > 1e-4 {
                self.push_fade_voice(FadeVoice {
                    pos_sec: old_pos,
                    rate: old_rate,
                    gain: fade_gain,
                    remaining: CROSSFADE_SAMPLES,
                    total: CROSSFADE_SAMPLES,
                });
            }
        }
        (l * env, r * env)
    }

    fn render_scrub_frame(&mut self) -> (f32, f32) {
        let StreamMode::Scrub {
            pos_sec,
            remaining_samples,
            played_samples,
            gain,
            cur_env,
        } = &mut self.mode
        else {
            return (0.0, 0.0);
        };
        if *remaining_samples == 0 {
            self.mode = StreamMode::Idle;
            return (0.0, 0.0);
        }
        let eff_env = if *remaining_samples <= SCRUB_TAIL_FADE_SAMPLES {
            let tail = (*remaining_samples - 1) as f32 / SCRUB_TAIL_FADE_SAMPLES as f32;
            cur_env.min(tail)
        } else {
            *cur_env
        };
        let (l, r) = self
            .audio
            .as_deref()
            .map_or((0.0, 0.0), |audio| audio.sample_stereo(*pos_sec));
        let out_gain = *gain * eff_env;
        if *remaining_samples > SCRUB_TAIL_FADE_SAMPLES {
            *cur_env = (*cur_env + 1.0 / SCRUB_FADE_IN_SAMPLES as f32).min(1.0);
        } else {
            *cur_env = eff_env;
        }
        *pos_sec += 1.0 / self.sample_rate;
        *remaining_samples -= 1;
        *played_samples = played_samples.saturating_add(1);
        if *remaining_samples == 0 {
            self.mode = StreamMode::Idle;
        }
        (l * out_gain, r * out_gain)
    }

    fn try_extend_forward_scrub(
        &mut self,
        clamped_target: f64,
        window_sec: f64,
        max_end_sec: Option<f64>,
        base_samples: usize,
        gain: f32,
    ) -> bool {
        let StreamMode::Scrub {
            pos_sec,
            remaining_samples,
            gain: cur_gain,
            ..
        } = &mut self.mode
        else {
            return false;
        };
        if *remaining_samples <= SCRUB_TAIL_FADE_SAMPLES {
            return false;
        }
        let delta = clamped_target - *pos_sec;
        let max_ext = window_sec.max(FORWARD_SCRUB_EXTEND_MAX_SEC);
        if !(-FORWARD_SCRUB_BEHIND_TOL_SEC..=max_ext).contains(&delta) {
            return false;
        }
        let mut target_end = clamped_target + window_sec;
        if let Some(bound) = max_end_sec {
            target_end = target_end.min(bound);
        }
        let needed_sec = (target_end - *pos_sec).clamp(0.0, window_sec + FORWARD_SCRUB_EXTEND_MAX_SEC);
        let needed = ((needed_sec * self.sample_rate).round() as usize).max(base_samples);
        *remaining_samples = (*remaining_samples).max(needed);
        *cur_gain = gain;
        true
    }

    fn should_hold_backward_slice(&self) -> bool {
        let min_slice = ((BACKWARD_SCRUB_MIN_SLICE_SAMPLES as f64) * (self.sample_rate / OUTPUT_SAMPLE_RATE_F64)).round() as usize;
        matches!(
            self.mode,
            StreamMode::Scrub {
                remaining_samples,
                played_samples,
                ..
            } if remaining_samples > SCRUB_TAIL_FADE_SAMPLES && played_samples < min_slice
        )
    }

    fn apply_scrub(
        &mut self,
        target_sec: f64,
        window_sec: f64,
        max_end_sec: Option<f64>,
        gain: f32,
        dir: ScrubDir,
        mute_backward_drag: bool,
    ) {
        let clamped_target = if target_sec.is_finite() { target_sec.max(0.0) } else { 0.0 };
        let eff_window = max_end_sec.map_or(window_sec, |b| window_sec.min((b - clamped_target).max(0.015)));
        let base_samples = ((eff_window * self.sample_rate).round() as usize)
            .max(SCRUB_TAIL_FADE_SAMPLES + SCRUB_FADE_IN_SAMPLES);
        if dir == ScrubDir::BackwardDrag {
            if mute_backward_drag {
                self.snapshot_active_to_prev();
                self.mode = StreamMode::Idle;
                return;
            }
            if self.should_hold_backward_slice() {
                return;
            }
        } else if dir == ScrubDir::ForwardDrag
            && self.try_extend_forward_scrub(clamped_target, eff_window, max_end_sec, base_samples, gain)
        {
            return;
        }
        self.snapshot_active_to_prev();
        self.mode = StreamMode::Scrub {
            pos_sec: clamped_target,
            remaining_samples: base_samples,
            played_samples: 0,
            gain,
            cur_env: 0.0,
        };
    }

    fn apply_cmd(&mut self, cmd: AudioCmd) {
        match cmd {
            AudioCmd::SetTimeline(audio) => {
                if let Some(old) = self.audio.replace(audio) {
                    self.pending_retire.push(old);
                }
            }
            AudioCmd::Play { start_sec, end_sec, rate, is_loop } => {
                self.snapshot_active_to_prev();
                self.mode = StreamMode::Play {
                    pos_sec: start_sec,
                    start_sec,
                    end_sec,
                    rate,
                    is_loop,
                    wrapped_end: false,
                    cur_env: 0.0,
                };
            }
            AudioCmd::Scrub { target_sec, window_sec, max_end_sec, gain, dir, mute_backward_drag } => {
                self.apply_scrub(target_sec, window_sec, max_end_sec, gain, dir, mute_backward_drag);
            }
            AudioCmd::Stop => {
                self.snapshot_active_to_prev();
                self.mode = StreamMode::Idle;
            }
        }
    }
}

enum AudioCmd {
    SetTimeline(Arc<PreparedAudioMix>),
    Play {
        start_sec: f64,
        end_sec: f64,
        rate: f64,
        is_loop: bool,
    },
    Scrub {
        target_sec: f64,
        window_sec: f64,
        max_end_sec: Option<f64>,
        gain: f32,
        dir: ScrubDir,
        mute_backward_drag: bool,
    },
    Stop,
}

fn next_clip_start_after(audio: &AudioTimeline, start_sec: f64) -> Option<f64> {
    let mut best: Option<f64> = None;
    for tr in &audio.tracks {
        if !audio.track_is_audible(tr) {
            continue;
        }
        for clip in &tr.clips {
            if clip.timeline_start_sec > start_sec + 1e-4 {
                best = Some(best.map_or(clip.timeline_start_sec, |b| b.min(clip.timeline_start_sec)));
            }
        }
    }
    best
}

#[cfg(test)]
fn render_audio_block(st: &mut AudioStreamState, clock_pos_bits: &AtomicU64, clock_state: &AtomicU8, data: &mut [f32]) {
    render_audio_block_generic(st, clock_pos_bits, clock_state, 2, data);
}

#[cfg(not(target_arch = "wasm32"))]
fn next_mixed_stereo(st: &mut AudioStreamState) -> (f32, f32) {
    let (pl, pr) = match st.mode {
        StreamMode::Play { .. } => st.render_play_frame(),
        StreamMode::Scrub { .. } => st.render_scrub_frame(),
        StreamMode::Idle => (0.0, 0.0),
    };
    let (fl, fr) = st.mix_prev_voices();
    (apply_headroom_limiter(pl + fl), apply_headroom_limiter(pr + fr))
}

#[cfg(not(target_arch = "wasm32"))]
fn render_audio_block_generic<T>(
    st: &mut AudioStreamState,
    clock_pos_bits: &AtomicU64,
    clock_state: &AtomicU8,
    channels: usize,
    data: &mut [T],
) where
    T: cpal::SizedSample + cpal::FromSample<f32>,
{
    if matches!(st.mode, StreamMode::Idle) && st.prev_voices.is_empty() {
        data.fill(T::EQUILIBRIUM);
        return;
    }
    let ch = channels.max(1);
    for frame in data.chunks_exact_mut(ch) {
        let (l, r) = next_mixed_stereo(st);
        if ch == 1 {
            if let Some(s) = frame.first_mut() {
                *s = T::from_sample(0.5 * (l + r));
            }
        } else {
            if let Some(s) = frame.first_mut() {
                *s = T::from_sample(l);
            }
            if let Some(s) = frame.get_mut(1) {
                *s = T::from_sample(r);
            }
            for extra in frame.iter_mut().skip(2) {
                *extra = T::EQUILIBRIUM;
            }
        }
    }
    if let StreamMode::Play { pos_sec, wrapped_end, .. } = st.mode {
        clock_pos_bits.store(pos_sec.to_bits(), Ordering::Release);
        clock_state.store(
            if wrapped_end { CLOCK_STATE_WRAPPED } else { CLOCK_STATE_RUNNING },
            Ordering::Release,
        );
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn flush_retired_mixes(retired: &Mutex<Vec<Arc<PreparedAudioMix>>>, pending: &mut Vec<Arc<PreparedAudioMix>>) {
    if pending.is_empty() {
        return;
    }
    if let Ok(mut guard) = retired.try_lock() {
        guard.append(pending);
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn drain_audio_cmds(
    cmds: &Mutex<Vec<AudioCmd>>,
    retired: &Mutex<Vec<Arc<PreparedAudioMix>>>,
    st: &mut AudioStreamState,
) {
    flush_retired_mixes(retired, &mut st.pending_retire);
    let pending = match cmds.try_lock() {
        Ok(mut guard) => {
            if guard.is_empty() {
                return;
            }
            std::mem::take(&mut *guard)
        }
        Err(TryLockError::Poisoned(poison)) => std::mem::take(&mut *poison.into_inner()),
        Err(TryLockError::WouldBlock) => return,
    };
    for cmd in pending {
        st.apply_cmd(cmd);
    }
    flush_retired_mixes(retired, &mut st.pending_retire);
}

#[cfg(not(target_arch = "wasm32"))]
fn build_cpal_stream<T>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    sample_rate: f64,
    channels: usize,
    shared: Arc<AudioStreamShared>,
) -> Result<cpal::Stream, cpal::BuildStreamError>
where
    T: cpal::SizedSample + cpal::FromSample<f32>,
{
    let err_shared = Arc::clone(&shared);
    let err_fn = move |err| {
        log::warn!("WASAPI audio stream error (will auto-reconnect): {err}");
        err_shared.needs_reopen.store(true, Ordering::Release);
    };
    let mut st = AudioStreamState { sample_rate, ..Default::default() };
    device.build_output_stream(
        config,
        move |data: &mut [T], _: &cpal::OutputCallbackInfo| {
            drain_audio_cmds(&shared.cmds, &shared.retired, &mut st);
            render_audio_block_generic(&mut st, &shared.clock_pos_bits, &shared.clock_state, channels, data);
        },
        err_fn,
        None,
    )
}

#[cfg(not(target_arch = "wasm32"))]
fn open_cpal_stream(shared: &Arc<AudioStreamShared>) -> Result<cpal::Stream, String> {
    let host = cpal::default_host();
    let device = host.default_output_device().ok_or_else(|| "no default audio output device".to_string())?;
    let supported = device.default_output_config().map_err(|e| format!("output config: {e}"))?;
    let sample_rate = f64::from(supported.sample_rate().0.max(8_000));
    let channels = usize::from(supported.channels().max(1));
    let sample_format = supported.sample_format();
    let config: cpal::StreamConfig = supported.into();
    let stream = match sample_format {
        cpal::SampleFormat::F32 => build_cpal_stream::<f32>(&device, &config, sample_rate, channels, Arc::clone(shared)),
        cpal::SampleFormat::I16 => build_cpal_stream::<i16>(&device, &config, sample_rate, channels, Arc::clone(shared)),
        cpal::SampleFormat::U16 => build_cpal_stream::<u16>(&device, &config, sample_rate, channels, Arc::clone(shared)),
        other => return Err(format!("unsupported sample format: {other:?}")),
    }
    .map_err(|e| format!("build output stream: {e}"))?;
    stream.play().map_err(|e| format!("start output stream: {e}"))?;
    Ok(stream)
}

#[derive(Default)]
struct AudioStreamShared {
    cmds: Mutex<Vec<AudioCmd>>,
    retired: Mutex<Vec<Arc<PreparedAudioMix>>>,
    clock_pos_bits: AtomicU64,
    clock_state: AtomicU8,
    needs_reopen: AtomicBool,
}

/// Identifies which panel owns an audio drag or inline rename operation so Timeline and Audio Studio
/// never draw overlapping ghosts or steal each other's text fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioPanelSource {
    Timeline,
    AudioStudio,
}

impl AudioPanelSource {
    pub(crate) const fn salt(self) -> &'static str {
        match self {
            Self::Timeline => "tl",
            Self::AudioStudio => "as",
        }
    }
}

/// Active drag state on an audio clip.
#[derive(Clone, Debug, PartialEq)]
pub enum AudioClipDrag {
    Move {
        source: AudioPanelSource,
        anchor_clip: AudioClipId,
        origin_track: AudioTrackId,
        start_x: f32,
        delta_sec: f64,
        target_track: AudioTrackId,
        create_new_track: bool,
        moved_clips: Vec<(AudioClipId, AudioTrackId, f64, f64)>,
        snap_x: Option<f32>,
    },
    TrimLeft {
        source: AudioPanelSource,
        track_id: AudioTrackId,
        clip_id: AudioClipId,
        start_x: f32,
        orig_start: f64,
        orig_offset: f64,
        orig_dur: f64,
        orig_fade_in: f64,
        orig_fade_out: f64,
        new_start: f64,
        new_offset: f64,
        new_dur: f64,
        snap_x: Option<f32>,
    },
    TrimRight {
        source: AudioPanelSource,
        track_id: AudioTrackId,
        clip_id: AudioClipId,
        start_x: f32,
        orig_start: f64,
        orig_dur: f64,
        new_dur: f64,
        snap_x: Option<f32>,
    },
    FadeIn {
        source: AudioPanelSource,
        track_id: AudioTrackId,
        clip_id: AudioClipId,
        clip_x0: f32,
        clip_dur: f64,
        max_fade: f64,
        new_fade_in: f64,
    },
    FadeOut {
        source: AudioPanelSource,
        track_id: AudioTrackId,
        clip_id: AudioClipId,
        clip_x1: f32,
        clip_dur: f64,
        max_fade: f64,
        new_fade_out: f64,
    },
    Slip {
        source: AudioPanelSource,
        track_id: AudioTrackId,
        clip_id: AudioClipId,
        start_x: f32,
        orig_offset: f64,
        new_offset: f64,
    },
    Gain {
        source: AudioPanelSource,
        track_id: AudioTrackId,
        clip_id: AudioClipId,
        wave_top: f32,
        wave_bot: f32,
        orig_gain: f32,
        new_gain: f32,
    },
    VolumePoint {
        source: AudioPanelSource,
        track_id: AudioTrackId,
        clip_id: AudioClipId,
        point_idx: usize,
        lock_time: bool,
        clip_x0: f32,
        clip_dur: f64,
        wave_top: f32,
        wave_bot: f32,
        orig_points: Vec<VolumePoint>,
        points: Vec<VolumePoint>,
        snap_x: Option<f32>,
    },
    VolumeSegment {
        source: AudioPanelSource,
        track_id: AudioTrackId,
        clip_id: AudioClipId,
        seg_idx: usize,
        start_y: f32,
        wave_top: f32,
        wave_bot: f32,
        orig_points: Vec<VolumePoint>,
        points: Vec<VolumePoint>,
    },
    ScrubPlayhead {
        source: AudioPanelSource,
    },
}

impl AudioClipDrag {
    pub(crate) fn source(&self) -> AudioPanelSource {
        match *self {
            Self::Move { source, .. }
            | Self::TrimLeft { source, .. }
            | Self::TrimRight { source, .. }
            | Self::FadeIn { source, .. }
            | Self::FadeOut { source, .. }
            | Self::Slip { source, .. }
            | Self::Gain { source, .. }
            | Self::VolumePoint { source, .. }
            | Self::VolumeSegment { source, .. }
            | Self::ScrubPlayhead { source } => source,
        }
    }
}

/// Ephemeral mutable UI bundle passed through timeline audio rows/headers.
pub(crate) struct AudioUiState<'a> {
    pub source: AudioPanelSource,
    pub clip_drag: &'a mut Option<AudioClipDrag>,
    pub selected_vol_point: &'a mut Option<(AudioTrackId, AudioClipId, usize)>,
    pub rename: &'a mut Option<(AudioTrackId, String, AudioPanelSource)>,
    pub waveform_gain: &'a mut f32,
    pub quick_duck_ramp_sec: &'a mut f64,
    pub track_rects: &'a mut Vec<(AudioTrackId, Rect)>,
    pub new_track_drop_rect: Option<Rect>,
    pub has_clipboard: bool,
}

/// Returns the active live height preview `(track_id, height)` while dragging an audio track's resize handle.
pub(crate) fn audio_track_live_height_preview(ctx: &egui::Context, source: AudioPanelSource) -> Option<(AudioTrackId, f32)> {
    ctx.data(|d| d.get_temp::<(AudioTrackId, f32)>(egui::Id::unique(("tl-aud-height-live", source.salt()))))
}

/// Resolves the rendered height of an audio track, mapping uncustomized legacy `34.0` to `48.0` (or Studio scale height).
pub(crate) fn effective_audio_track_height(
    track: &AudioTrack,
    live_preview: Option<(AudioTrackId, f32)>,
    studio_scale_h: Option<f32>,
) -> f32 {
    if let Some((tid, h)) = live_preview
        && tid == track.id
    {
        return h.clamp(MIN_AUDIO_TRACK_H, MAX_AUDIO_TRACK_H);
    }
    if !track.height.is_finite() || (track.height - LEGACY_DEFAULT_TRACK_H).abs() < 0.01 {
        studio_scale_h.unwrap_or(AUDIO_ROW_H).clamp(MIN_AUDIO_TRACK_H, MAX_AUDIO_TRACK_H)
    } else {
        track.height.clamp(MIN_AUDIO_TRACK_H, MAX_AUDIO_TRACK_H)
    }
}

/// Paints and handles a 4 px bottom-border resize handle on an audio track header.
pub(crate) fn paint_audio_track_height_handle(
    ui: &mut egui::Ui,
    t: &Tokens,
    row_rect: Rect,
    track: &AudioTrack,
    cur_h: f32,
    source: AudioPanelSource,
    out: &mut AudioMenuResult,
) {
    let handle_rect = Rect::from_min_max(pos2(row_rect.left(), (row_rect.bottom() - 4.0).max(row_rect.top())), row_rect.max);
    let resp = ui.interact(handle_rect, ui.make_persistent_id(("tl-aud-resize-h", source.salt(), track.id.0)), Sense::drag());
    let live_id = egui::Id::unique(("tl-aud-height-live", source.salt()));
    let origin_id = egui::Id::unique(("tl-aud-height-orig", source.salt(), track.id.0));
    if resp.hovered() || resp.dragged() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeVertical);
        ui.painter().line_segment(
            [pos2(row_rect.left(), row_rect.bottom() - 1.0), pos2(row_rect.right(), row_rect.bottom() - 1.0)],
            Stroke::new(2.0, t.accent),
        );
    }
    if resp.drag_started() {
        let start_y = ui.input(|i| i.pointer.press_origin().or_else(|| i.pointer.interact_pos())).map_or(row_rect.bottom(), |p| p.y);
        ui.ctx().data_mut(|d| {
            d.insert_temp(origin_id, (start_y, cur_h));
            d.insert_temp(live_id, (track.id, cur_h));
        });
    }
    if resp.dragged()
        && let Some((start_y, base_h)) = ui.ctx().data(|d| d.get_temp::<(f32, f32)>(origin_id))
        && let Some(pos) = resp.interact_pointer_pos().or_else(|| ui.input(|i| i.pointer.interact_pos().or_else(|| i.pointer.latest_pos())))
    {
        let next_h = (base_h + (pos.y - start_y)).clamp(MIN_AUDIO_TRACK_H, MAX_AUDIO_TRACK_H);
        ui.ctx().data_mut(|d| d.insert_temp(live_id, (track.id, next_h)));
    }
    if resp.drag_stopped() {
        let final_h = ui.ctx().data(|d| d.get_temp::<(AudioTrackId, f32)>(live_id)).and_then(|(tid, h)| (tid == track.id).then_some(h));
        ui.ctx().data_mut(|d| {
            d.remove::<(f32, f32)>(origin_id);
            d.remove::<(AudioTrackId, f32)>(live_id);
        });
        if let Some(h) = final_h
            && (h - cur_h).abs() > 0.5
        {
            out.actions.push(("animation.audio.setProps", json!({ "trackId": track.id.0, "height": h })));
        }
    }
}

/// Returns `true` once pointer motion exceeds the 4.0 px drag deadzone (protecting double-click from jitter).
pub(crate) fn exceeds_audio_drag_deadzone(origin: egui::Pos2, current: egui::Pos2) -> bool {
    origin.distance(current) >= DRAG_DEADZONE_PX
}

/// Desktop audio playback & scrubbing controller backed by a single persistent
/// event-driven `cpal` (WASAPI on Windows) output stream with zero disk I/O,
/// click-free crossfades, smart scrubbing, and hardware `AtomicU64` clock.
#[derive(Default)]
pub struct AudioPlayer {
    #[cfg(not(target_arch = "wasm32"))]
    stream: Option<cpal::Stream>,
    #[cfg(not(target_arch = "wasm32"))]
    device_retry_after: Option<std::time::Instant>,
    shared: Option<Arc<AudioStreamShared>>,
    cached_audio_hash: Option<u64>,
    active_loop_key: Option<AudioLoopKey>,
    last_scrub_target_sec: Option<f64>,
}

impl Drop for AudioPlayer {
    fn drop(&mut self) {
        self.stop();
        #[cfg(not(target_arch = "wasm32"))]
        {
            let _ = self.stream.take();
        }
        self.drain_retired();
    }
}

impl AudioPlayer {
    fn drain_retired(&self) {
        let Some(shared) = &self.shared else { return };
        let drained = {
            let mut guard = shared.retired.lock().unwrap_or_else(PoisonError::into_inner);
            if guard.is_empty() {
                return;
            }
            std::mem::take(&mut *guard)
        };
        drop(drained);
    }

    fn ensure_stream(&mut self) -> Option<Arc<AudioStreamShared>> {
        self.drain_retired();
        #[cfg(not(target_arch = "wasm32"))]
        {
            if let Some(shared) = &self.shared
                && shared.needs_reopen.load(Ordering::Acquire)
            {
                let _ = self.stream.take();
                self.shared = None;
                self.cached_audio_hash = None;
                self.device_retry_after = None;
            }
            if self.device_retry_after.is_some_and(|until| std::time::Instant::now() < until) {
                return None;
            }
            if let (Some(shared), Some(_)) = (&self.shared, &self.stream) {
                return Some(Arc::clone(shared));
            }
            let shared = Arc::new(AudioStreamShared::default());
            match open_cpal_stream(&shared) {
                Ok(stream) => {
                    self.stream = Some(stream);
                    self.shared = Some(Arc::clone(&shared));
                    self.device_retry_after = None;
                    Some(shared)
                }
                Err(err) => {
                    log::warn!("Failed to open WASAPI audio output device: {err}");
                    self.device_retry_after = Some(std::time::Instant::now() + DEVICE_RETRY_COOLDOWN);
                    None
                }
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            None
        }
    }

    fn take_timeline_update(&mut self, audio: &AudioTimeline) -> Option<AudioCmd> {
        let hash = audio.identity_hash();
        if self.cached_audio_hash == Some(hash) {
            return None;
        }
        self.cached_audio_hash = Some(hash);
        Some(AudioCmd::SetTimeline(Arc::new(PreparedAudioMix::from_timeline(audio))))
    }

    fn enqueue_cmds(shared: &AudioStreamShared, timeline_cmd: Option<AudioCmd>, main_cmd: AudioCmd) {
        let mut q = shared.cmds.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(tl_cmd) = timeline_cmd {
            q.push(tl_cmd);
        }
        q.push(main_cmd);
    }

    fn start_play(&mut self, audio: &AudioTimeline, start_sec: f64, end_sec: f64, speed: f32, is_loop: bool) {
        let spd = if speed.is_finite() { speed.clamp(0.25, 2.0) } else { 1.0 };
        let Some(shared) = self.ensure_stream() else { return };
        let tl_cmd = self.take_timeline_update(audio);
        shared.clock_pos_bits.store(start_sec.to_bits(), Ordering::Release);
        shared.clock_state.store(CLOCK_STATE_RUNNING, Ordering::Release);
        Self::enqueue_cmds(
            &shared,
            tl_cmd,
            AudioCmd::Play { start_sec, end_sec, rate: f64::from(spd), is_loop },
        );
    }

    /// Plays `audio` aligned to `from_frame..end_frame` at review `speed` (`0.25..=2.0`).
    pub fn play_from(&mut self, audio: &AudioTimeline, tl: &Timeline, from_frame: usize, end_frame: usize, speed: f32) {
        self.active_loop_key = None;
        self.last_scrub_target_sec = None;
        let fps = f64::from(tl.fps.max(1e-3));
        let start_sec = from_frame as f64 / fps;
        let frames = end_frame.saturating_sub(from_frame).max(1);
        let end_sec = start_sec + (frames as f64 / fps);
        self.start_play(audio, start_sec, end_sec, speed, false);
    }

    /// Plays and loops `audio` continuously across `start_frame..end_frame` at review `speed`.
    pub fn play_loop(&mut self, audio: &AudioTimeline, tl: &Timeline, start_frame: usize, end_frame: usize, speed: f32) {
        let spd = if speed.is_finite() { speed.clamp(0.25, 2.0) } else { 1.0 };
        let key: AudioLoopKey = (audio.identity_hash(), tl.fps.to_bits(), spd.to_bits(), start_frame, end_frame);
        if self.active_loop_key == Some(key) {
            return;
        }
        self.active_loop_key = Some(key);
        self.last_scrub_target_sec = None;
        let fps = f64::from(tl.fps.max(1e-3));
        let start_sec = start_frame as f64 / fps;
        let frames = end_frame.saturating_sub(start_frame).max(1);
        let end_sec = start_sec + (frames as f64 / fps);
        self.start_play(audio, start_sec, end_sec, spd, true);
    }

    /// Enqueues a click-free Krita-style scrub slice for `frame` over the persistent real-time stream.
    /// Returns `true` immediately without disk I/O or drop throttling.
    pub fn play_scrub_frame(&mut self, audio: &AudioTimeline, tl: &Timeline, frame: usize, opts: ScrubOptions) -> bool {
        self.active_loop_key = None;
        let fps = f64::from(tl.fps.max(1e-3));
        let start_sec = frame as f64 / fps;
        let dir = if !opts.is_drag {
            ScrubDir::Step
        } else if self.last_scrub_target_sec.is_some_and(|prev| start_sec > prev) {
            ScrubDir::ForwardDrag
        } else if self.last_scrub_target_sec.is_some_and(|prev| start_sec < prev) {
            ScrubDir::BackwardDrag
        } else {
            ScrubDir::Step
        };
        self.last_scrub_target_sec = Some(start_sec);

        let window_sec = if opts.exact_frame {
            (1.0 / fps).clamp(0.015, 0.250)
        } else {
            let user_ms = (if opts.window_ms.is_finite() { opts.window_ms } else { DEFAULT_SCRUB_WINDOW_MS })
                .clamp(MIN_SCRUB_WINDOW_MS, MAX_SCRUB_WINDOW_MS);
            f64::from(user_ms) / 1000.0
        };
        let vol = if opts.volume.is_finite() { opts.volume.clamp(0.0, 2.0) } else { 1.0 };

        let max_end_sec = next_clip_start_after(audio, start_sec);
        let Some(shared) = self.ensure_stream() else { return true };
        let tl_cmd = self.take_timeline_update(audio);
        shared.clock_state.store(CLOCK_STATE_STOPPED, Ordering::Release);
        Self::enqueue_cmds(
            &shared,
            tl_cmd,
            AudioCmd::Scrub {
                target_sec: start_sec,
                window_sec,
                max_end_sec,
                gain: vol,
                dir,
                mute_backward_drag: opts.mute_backward_drag,
            },
        );
        true
    }

    /// Samples the authoritative hardware-driven audio-master timeline position in seconds.
    pub fn sample_clock(&self) -> PlaybackClockSample {
        let Some(shared) = &self.shared else {
            return PlaybackClockSample::Stopped;
        };
        match shared.clock_state.load(Ordering::Acquire) {
            CLOCK_STATE_RUNNING => PlaybackClockSample::Running {
                timeline_sec: f64::from_bits(shared.clock_pos_bits.load(Ordering::Acquire)),
                wrapped_end: false,
            },
            CLOCK_STATE_WRAPPED => PlaybackClockSample::Running {
                timeline_sec: f64::from_bits(shared.clock_pos_bits.load(Ordering::Acquire)),
                wrapped_end: true,
            },
            _ => PlaybackClockSample::Stopped,
        }
    }

    /// Smoothly fades out and stops active playback or scrubbing without blocking or tearing down the device.
    pub fn stop(&mut self) {
        self.active_loop_key = None;
        self.last_scrub_target_sec = None;
        if let Some(shared) = &self.shared {
            shared.clock_state.store(CLOCK_STATE_STOPPED, Ordering::Release);
            Self::enqueue_cmds(shared, None, AudioCmd::Stop);
        }
        self.drain_retired();
    }

    /// Plays an external composite [`AudioTimeline`] (e.g. Shot Sequencer) across `start_sec..end_sec`.
    pub(crate) fn play_external_timeline(&mut self, audio: &AudioTimeline, start_sec: f64, end_sec: f64, is_loop: bool) {
        self.active_loop_key = None;
        self.last_scrub_target_sec = None;
        if !start_sec.is_finite() || !end_sec.is_finite() || end_sec <= start_sec {
            return;
        }
        self.start_play(audio, start_sec, end_sec, 1.0, is_loop);
    }

    /// Stops any active external timeline audio playback.
    pub(crate) fn stop_external(&mut self) {
        self.stop();
    }
}

#[derive(Default)]
pub(crate) struct AudioMenuResult {
    pub actions: Vec<(&'static str, Value)>,
    pub stop: bool,
    pub open_import_dialog: bool,
    pub open_add_track_dialog: bool,
    pub open_import_on_track: Option<AudioTrackId>,
    pub set_in_frames: Option<bool>,
    pub set_slip_open: Option<bool>,
    pub set_scrub_enabled: Option<bool>,
    pub set_scrub_exact_frame: Option<bool>,
    pub set_scrub_mute_backward: Option<bool>,
    pub set_scrub_volume: Option<f32>,
    pub set_scrub_window_ms: Option<f32>,
    pub open_marker_editor: Option<Option<u64>>,
    pub jump_to_frame: Option<usize>,
    pub scrubbed_frame: Option<usize>,
    pub scrub_is_drag: bool,
    pub move_clips_to_new_track: Option<Vec<(u64, f64)>>,
}

pub(crate) fn volume_to_db(vol: f32) -> f32 {
    if !vol.is_finite() || vol <= 0.001 {
        -60.0
    } else {
        (20.0 * vol.log10()).clamp(-60.0, 6.02)
    }
}

pub(crate) fn db_to_volume(db: f32) -> f32 {
    if !db.is_finite() || db <= -59.5 {
        0.0
    } else {
        10_f32.powf(db.clamp(-60.0, 6.02) / 20.0).clamp(0.0, 2.0)
    }
}

pub(crate) fn format_db(vol: f32) -> String {
    if !vol.is_finite() || vol <= 0.001 {
        "-inf".into()
    } else {
        let db = volume_to_db(vol);
        if db.abs() < 0.05 { "0dB".into() } else { format!("{db:+.1}dB") }
    }
}

pub(crate) fn clip_wave_bounds(clip_rect: Rect) -> (f32, f32) {
    let wave_top = (clip_rect.top() + 13.0).min(clip_rect.bottom() - 2.0);
    let wave_bot = (clip_rect.bottom() - 2.0).max(wave_top + 1.0);
    (wave_top, wave_bot)
}

pub(crate) fn gain_to_wave_y(gain: f32, wave_top: f32, wave_bot: f32) -> f32 {
    let bot = wave_bot.max(wave_top + 1.0);
    let zero_y = wave_top + GAIN_ZERO_Y_FRAC * (bot - wave_top);
    if !gain.is_finite() || gain <= 0.001 {
        return bot;
    }
    let db = volume_to_db(gain);
    if db >= 0.0 {
        let frac = (db / 6.02).clamp(0.0, 1.0);
        zero_y - frac * (zero_y - wave_top)
    } else {
        let frac = ((-db) / 60.0).clamp(0.0, 1.0);
        zero_y + frac * (bot - zero_y)
    }
}

pub(crate) fn wave_y_to_gain(y: f32, wave_top: f32, wave_bot: f32, snap_zero: bool) -> f32 {
    let bot = wave_bot.max(wave_top + 1.0);
    if !y.is_finite() {
        return 1.0;
    }
    let cy = y.clamp(wave_top, bot);
    if bot - cy <= 0.5 {
        return 0.0;
    }
    if cy - wave_top <= 0.5 {
        return 2.0;
    }
    let zero_y = wave_top + GAIN_ZERO_Y_FRAC * (bot - wave_top);
    let db = if cy <= zero_y {
        ((zero_y - cy) / (zero_y - wave_top).max(1e-4)) * 6.02
    } else {
        -((cy - zero_y) / (bot - zero_y).max(1e-4)) * 60.0
    };
    if snap_zero && db.abs() <= GAIN_ZERO_SNAP_DB {
        1.0
    } else {
        db_to_volume(db)
    }
}

fn format_pan(pan: f32) -> String {
    let p = if pan.is_finite() { pan.clamp(-1.0, 1.0) } else { 0.0 };
    let pct = (p * 100.0).round() as i32;
    if pct.abs() <= 2 {
        "C".into()
    } else if pct < 0 {
        format!("L{}", -pct)
    } else {
        format!("R{pct}")
    }
}

/// Paints translucent audio waveform bars inside visible strip cell bodies (`0` extra vertical rows).
#[allow(clippy::too_many_arguments)]
pub(crate) fn paint_in_frame_waveform(
    painter: &egui::Painter,
    t: &Tokens,
    strip_rect: Rect,
    top_inset: f32,
    cell_h: f32,
    p: f32,
    first_vis: usize,
    last_vis: usize,
    fps: f32,
    audio: &AudioTimeline,
) {
    if audio.is_empty() {
        return;
    }
    let fps_f = f64::from(fps.max(1e-3));
    let color = t.accent_text.gamma_multiply(0.32);
    let body_h = (cell_h - top_inset - 4.0).max(4.0);
    let baseline_y = strip_rect.top() + cell_h - 3.0;
    if p < 4.0 {
        let vis = painter.clip_rect().intersect(strip_rect);
        if vis.width() <= 0.0 {
            return;
        }
        let step_px = 3.0_f32;
        let mut x = vis.left();
        while x < vis.right() {
            let t0 = ((x - strip_rect.left()).max(0.0) as f64) / (fps_f * f64::from(p.max(1e-4)));
            let t1 = t0 + f64::from(step_px) / (fps_f * f64::from(p.max(1e-4)));
            let amp = audio.peak_for_time_range(t0, t1);
            if amp > 0.01 {
                let h = (amp * body_h).clamp(2.0, body_h);
                let rect = Rect::from_min_max(pos2(x, baseline_y - h), pos2(x + 2.0, baseline_y));
                painter.rect_filled(rect, egui::CornerRadius::from(1.0), color);
            }
            x += step_px;
        }
        return;
    }
    let bar_w = (p - 2.0).max(2.0);
    for f in first_vis..=last_vis {
        let t0 = f as f64 / fps_f;
        let t1 = (f + 1) as f64 / fps_f;
        let amp = audio.peak_for_time_range(t0, t1);
        if amp <= 0.01 {
            continue;
        }
        let h = (amp * body_h).clamp(2.0, body_h);
        let x0 = strip_rect.left() + f as f32 * p + 1.0;
        let rect = Rect::from_min_max(pos2(x0, baseline_y - h), pos2(x0 + bar_w, baseline_y));
        painter.rect_filled(rect, egui::CornerRadius::from(1.0), color);
    }
}

/// Paints the pinned 2-row audio track header cell (Color, Rename, M/S/L/W, Vol dB, Pan, WF Gain, +, Menu).
#[allow(clippy::too_many_arguments)]
pub(crate) fn paint_audio_stack_header(
    ui: &mut egui::Ui,
    t: &Tokens,
    row_rect: Rect,
    track: &AudioTrack,
    audio: &AudioTimeline,
    names_collapsed: bool,
    audio_ui: &mut AudioUiState<'_>,
    out: &mut AudioMenuResult,
) {
    ui.painter().rect_filled(row_rect.shrink2(vec2(0.0, 0.5)), egui::CornerRadius::ZERO, t.card);
    ui.painter().line_segment([row_rect.left_bottom(), row_rect.right_bottom()], Stroke::new(1.0, t.card_border));

    let audible = audio.track_is_audible(track);
    if names_collapsed {
        let icon_rect = Rect::from_min_size(pos2(row_rect.left() + 4.0, row_rect.top() + 8.0), vec2(20.0, row_rect.height() - 16.0));
        crate::icons::paint(ui, icon_rect, "audio-wave", 13.0, if audible { t.accent } else { t.text_dim });
        let m_resp = ui.interact(icon_rect, ui.make_persistent_id(("tl-aud-mute", track.id.0)), Sense::click());
        let tip = format!("{} - Click to {}", track.name, if track.mute { "Unmute" } else { "Mute" });
        let m_resp = m_resp.on_hover_text(tip);
        m_resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, format!("Mute {}", track.name)));
        if m_resp.clicked() {
            out.stop = true;
            out.actions.push(("animation.audio.setProps", json!({ "trackId": track.id.0, "muted": !track.mute })));
        }
        return;
    }

    let top_h = 24.0_f32.min(row_rect.height());
    let top_row = Rect::from_min_max(row_rect.min, pos2(row_rect.right(), row_rect.top() + top_h));
    paint_header_top_row(ui, t, top_row, track, audible, audio_ui.rename, out);
    if row_rect.height() >= 38.0 {
        let bot_row = Rect::from_min_max(pos2(row_rect.left(), row_rect.top() + 24.0), pos2(row_rect.right(), (row_rect.top() + 46.0).min(row_rect.bottom() - 2.0)));
        paint_header_bottom_row(ui, t, bot_row, track, audio_ui, out);
    }
    paint_audio_track_height_handle(ui, t, row_rect, track, row_rect.height(), audio_ui.source, out);
}

fn paint_header_top_row(
    ui: &mut egui::Ui,
    t: &Tokens,
    top_row: Rect,
    track: &AudioTrack,
    audible: bool,
    rename: &mut Option<(AudioTrackId, String, AudioPanelSource)>,
    out: &mut AudioMenuResult,
) {
    let col_rect = Rect::from_min_size(pos2(top_row.left() + 3.0, top_row.center().y - 7.0), vec2(8.0, 14.0));
    let tr_col = egui::Color32::from_rgba_unmultiplied(track.color[0], track.color[1], track.color[2], 255);
    let col_resp = ui.interact(col_rect, ui.make_persistent_id(("tl-aud-col", track.id.0)), Sense::click());
    ui.painter().rect_filled(col_rect, egui::CornerRadius::from(2.0), tr_col);
    col_resp.clone().on_hover_text(tl!("Track Color"));
    col_resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, format!("Color {}", track.name)));
    egui::Popup::menu(&col_resp).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside).show(|ui| {
        ui.label(RichText::new(tl!("Track Color")).strong().color(t.text));
        ui.horizontal(|ui| {
            for (i, &rgba) in AUDIO_COLOR_PRESETS.iter().enumerate() {
                let sw_col = egui::Color32::from_rgba_unmultiplied(rgba[0], rgba[1], rgba[2], rgba[3]);
                let (r, sw_resp) = ui.allocate_exact_size(vec2(16.0, 16.0), Sense::click());
                ui.painter().rect_filled(r, egui::CornerRadius::from(3.0), sw_col);
                if track.color == rgba {
                    ui.painter().rect_stroke(r, egui::CornerRadius::from(3.0), Stroke::new(1.5, t.accent_text), StrokeKind::Inside);
                }
                sw_resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, format!("Audio color {} {}", track.id.0, i)));
                if sw_resp.clicked() {
                    out.actions.push(("animation.audio.setProps", json!({ "trackId": track.id.0, "color": rgba })));
                    ui.close();
                }
            }
        });
    });

    let btn_y = top_row.center().y - 7.5;
    let w_rect = Rect::from_min_size(pos2(top_row.right() - 18.0, btn_y), vec2(15.0, 15.0));
    let l_rect = Rect::from_min_size(pos2(w_rect.left() - 17.0, btn_y), vec2(15.0, 15.0));
    let s_rect = Rect::from_min_size(pos2(l_rect.left() - 17.0, btn_y), vec2(15.0, 15.0));
    let m_rect = Rect::from_min_size(pos2(s_rect.left() - 17.0, btn_y), vec2(15.0, 15.0));

    paint_ms_toggle(ui, t, m_rect, "M", track.mute, t.warning, ("tl-aud-mute", track.id.0), &format!("Mute {}", track.name), || {
        out.stop = true;
        out.actions.push(("animation.audio.setProps", json!({ "trackId": track.id.0, "muted": !track.mute })));
    });
    paint_ms_toggle(ui, t, s_rect, "S", track.solo, t.accent, ("tl-aud-solo", track.id.0), &format!("Solo {}", track.name), || {
        out.stop = true;
        out.actions.push(("animation.audio.setProps", json!({ "trackId": track.id.0, "solo": !track.solo })));
    });
    paint_ms_toggle(ui, t, l_rect, "L", track.locked, t.danger, ("tl-aud-lock", track.id.0), &format!("Lock {}", track.name), || {
        out.actions.push(("animation.audio.setProps", json!({ "trackId": track.id.0, "locked": !track.locked })));
    });
    paint_ms_toggle(
        ui,
        t,
        w_rect,
        "W",
        track.waveform_visible,
        t.accent_text,
        ("tl-aud-wave", track.id.0),
        &format!("Show/Hide Waveform {}", track.name),
        || {
            out.actions.push(("animation.audio.setProps", json!({ "trackId": track.id.0, "waveformVisible": !track.waveform_visible })));
        },
    );

    let name_rect = Rect::from_min_max(pos2(col_rect.right() + 4.0, top_row.top() + 2.0), pos2((m_rect.left() - 3.0).max(col_rect.right() + 12.0), top_row.bottom() - 2.0));
    if render_audio_inline_rename(ui, track, name_rect, AudioPanelSource::Timeline, rename, out) {
        return;
    }
    let name_resp = ui.interact(name_rect, ui.make_persistent_id(("tl-aud-name", track.id.0)), Sense::click());
    let clipped = ui.painter().with_clip_rect(name_rect);
    clipped.text(
        pos2(name_rect.left(), name_rect.center().y),
        egui::Align2::LEFT_CENTER,
        &track.name,
        egui::FontId::proportional(10.5),
        if audible { t.text } else { t.text_dim },
    );
    let _ = name_resp.clone().on_hover_text(format!("{} - Double-click to rename", track.name));
    if name_resp.double_clicked() {
        *rename = Some((track.id, track.name.clone(), AudioPanelSource::Timeline));
        ui.ctx()
            .memory_mut(|m| m.request_focus(egui::Id::unique(("tl-aud-rename", AudioPanelSource::Timeline.salt(), track.id.0))));
    }
}

fn audio_rename_pass_id() -> egui::Id {
    egui::Id::unique("pc-tl-audio-rename-pass")
}

pub(crate) fn audio_rename_active(ctx: &egui::Context) -> bool {
    ctx.data(|d| d.get_temp::<u64>(audio_rename_pass_id()))
        .is_some_and(|pass| pass + 1 >= ctx.cumulative_pass_nr())
}

pub(crate) fn render_audio_inline_rename(
    ui: &mut egui::Ui,
    track: &AudioTrack,
    name_rect: Rect,
    source: AudioPanelSource,
    rename: &mut Option<(AudioTrackId, String, AudioPanelSource)>,
    out: &mut AudioMenuResult,
) -> bool {
    let Some((rid, buf, rsrc)) = rename else { return false };
    if *rid != track.id || *rsrc != source {
        return false;
    }
    let pass = ui.ctx().cumulative_pass_nr();
    ui.ctx().data_mut(|d| d.insert_temp(audio_rename_pass_id(), pass));
    let edit_id = egui::Id::unique(("tl-aud-rename", source.salt(), track.id.0));
    let mut clear = false;
    let resp = ui
        .scope_builder(egui::UiBuilder::new().max_rect(name_rect), |ui| {
            ui.add(egui::TextEdit::singleline(buf).id(edit_id).desired_width(name_rect.width().max(24.0)))
        })
        .inner;
    let esc = ui.input(|i| i.key_pressed(egui::Key::Escape));
    let enter = resp.has_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
    if esc {
        clear = true;
    } else if enter || resp.lost_focus() {
        let trimmed = buf.trim().to_string();
        if !trimmed.is_empty() && trimmed != track.name {
            out.actions.push(("animation.audio.setProps", json!({ "trackId": track.id.0, "name": trimmed })));
        }
        clear = true;
    }
    if clear {
        *rename = None;
    }
    true
}

fn paint_header_bottom_row(
    ui: &mut egui::Ui,
    t: &Tokens,
    bot_row: Rect,
    track: &AudioTrack,
    audio_ui: &mut AudioUiState<'_>,
    out: &mut AudioMenuResult,
) {
    let y = bot_row.center().y - 8.0;
    let menu_rect = Rect::from_min_size(pos2(bot_row.right() - 18.0, y), vec2(15.0, 16.0));
    let add_rect = Rect::from_min_size(pos2(menu_rect.left() - 17.0, y), vec2(15.0, 16.0));

    let avail_left = bot_row.left() + 3.0;
    let avail_right = (add_rect.left() - 3.0).max(avail_left + 30.0);
    let span = (avail_right - avail_left).max(30.0);
    let vol_w = (span * 0.39).max(26.0);
    let pan_w = (span * 0.31).max(22.0);
    let wf_w = (span - vol_w - pan_w - 4.0).max(20.0);

    let vol_rect = Rect::from_min_size(pos2(avail_left, y), vec2(vol_w, 16.0));
    let pan_rect = Rect::from_min_size(pos2(vol_rect.right() + 2.0, y), vec2(pan_w, 16.0));
    let wf_rect = Rect::from_min_size(pos2(pan_rect.right() + 2.0, y), vec2(wf_w, 16.0));

    paint_db_drag_pill(ui, t, vol_rect, track, out);
    paint_pan_drag_pill(ui, t, pan_rect, track, out);
    paint_wf_gain_pill(ui, t, wf_rect, track.id, audio_ui.waveform_gain);
    paint_track_add_button(ui, t, add_rect, track, out);
    paint_track_menu_button(ui, t, menu_rect, track, AudioPanelSource::Timeline, audio_ui.rename, out);
}

fn paint_db_drag_pill(ui: &mut egui::Ui, t: &Tokens, rect: Rect, track: &AudioTrack, out: &mut AudioMenuResult) {
    let resp = ui.interact(rect, ui.make_persistent_id(("tl-aud-vol", track.id.0)), Sense::click_and_drag());
    let temp_id = egui::Id::unique(("tl-aud-vol-live", track.id.0));
    let mut live_vol = ui.ctx().data(|d| d.get_temp::<f32>(temp_id)).unwrap_or(track.volume);
    if resp.drag_started() {
        live_vol = track.volume;
        ui.ctx().data_mut(|d| d.insert_temp(temp_id, live_vol));
    }
    if resp.dragged() {
        let db = (volume_to_db(live_vol) + resp.drag_delta().x * 0.4).clamp(-60.0, 6.02);
        live_vol = db_to_volume(db);
        ui.ctx().data_mut(|d| d.insert_temp(temp_id, live_vol));
    }
    if resp.drag_stopped() {
        ui.ctx().data_mut(|d| d.remove_temp::<f32>(temp_id));
        if (live_vol - track.volume).abs() > 1e-4 {
            out.stop = true;
            out.actions.push(("animation.audio.setProps", json!({ "trackId": track.id.0, "volume": live_vol })));
        }
    }
    if resp.double_clicked() {
        ui.ctx().data_mut(|d| d.remove_temp::<f32>(temp_id));
        out.stop = true;
        out.actions.push(("animation.audio.setProps", json!({ "trackId": track.id.0, "volume": 1.0 })));
    }
    if resp.hovered() || resp.dragged() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
    }
    let fill = if resp.hovered() || resp.dragged() { t.hover } else { t.field };
    ui.painter().rect_filled(rect, egui::CornerRadius::from(2.0), fill);
    ui.painter().rect_stroke(rect, egui::CornerRadius::from(2.0), Stroke::new(1.0, t.field_border), StrokeKind::Inside);
    ui.painter().text(rect.center(), egui::Align2::CENTER_CENTER, format_db(live_vol), egui::FontId::monospace(8.5), t.text);
    let _ = resp.on_hover_text(tl!("Track Volume (dB) - Drag horizontally, double-click for 0dB"));
}

pub(crate) fn paint_pan_drag_pill(ui: &mut egui::Ui, t: &Tokens, rect: Rect, track: &AudioTrack, out: &mut AudioMenuResult) {
    let resp = ui.interact(rect, ui.make_persistent_id(("tl-aud-pan", track.id.0)), Sense::click_and_drag());
    let temp_id = egui::Id::unique(("tl-aud-pan-live", track.id.0));
    let mut live_pan = ui.ctx().data(|d| d.get_temp::<f32>(temp_id)).unwrap_or(track.pan);
    if resp.drag_started() {
        live_pan = track.pan;
        ui.ctx().data_mut(|d| d.insert_temp(temp_id, live_pan));
    }
    if resp.dragged() {
        live_pan = (live_pan + resp.drag_delta().x * 0.02).clamp(-1.0, 1.0);
        ui.ctx().data_mut(|d| d.insert_temp(temp_id, live_pan));
    }
    if resp.drag_stopped() {
        ui.ctx().data_mut(|d| d.remove_temp::<f32>(temp_id));
        if (live_pan - track.pan).abs() > 1e-4 {
            out.stop = true;
            out.actions.push(("animation.audio.setProps", json!({ "trackId": track.id.0, "pan": live_pan })));
        }
    }
    if resp.double_clicked() {
        ui.ctx().data_mut(|d| d.remove_temp::<f32>(temp_id));
        out.stop = true;
        out.actions.push(("animation.audio.setProps", json!({ "trackId": track.id.0, "pan": 0.0 })));
    }
    if resp.hovered() || resp.dragged() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
    }
    let fill = if resp.hovered() || resp.dragged() { t.hover } else { t.field };
    ui.painter().rect_filled(rect, egui::CornerRadius::from(2.0), fill);
    ui.painter().rect_stroke(rect, egui::CornerRadius::from(2.0), Stroke::new(1.0, t.field_border), StrokeKind::Inside);
    ui.painter().text(rect.center(), egui::Align2::CENTER_CENTER, format_pan(live_pan), egui::FontId::monospace(8.5), t.text_dim);
    let _ = resp.on_hover_text(tl!("Stereo Pan - Drag L/R, double-click for Center"));
}

pub(crate) fn paint_wf_gain_pill(ui: &mut egui::Ui, t: &Tokens, rect: Rect, track_id: AudioTrackId, waveform_gain: &mut f32) {
    let resp = ui.interact(rect, ui.make_persistent_id(("tl-aud-wfg", track_id.0)), Sense::click_and_drag());
    if resp.dragged() {
        *waveform_gain = (*waveform_gain + resp.drag_delta().x * 0.03).clamp(0.25, 4.0);
    }
    if resp.double_clicked() {
        *waveform_gain = 1.0;
    }
    if resp.hovered() || resp.dragged() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
    }
    let active = (*waveform_gain - 1.0).abs() > 0.05;
    let fill = if resp.hovered() || resp.dragged() {
        t.hover
    } else if active {
        t.accent_soft
    } else {
        t.field
    };
    ui.painter().rect_filled(rect, egui::CornerRadius::from(2.0), fill);
    ui.painter().rect_stroke(rect, egui::CornerRadius::from(2.0), Stroke::new(1.0, t.field_border), StrokeKind::Inside);
    ui.painter().text(
        rect.center(),
        egui::Align2::CENTER_CENTER,
        format!("{:.1}x", *waveform_gain),
        egui::FontId::monospace(8.5),
        if active { t.accent_text } else { t.text_dim },
    );
    let _ = resp.on_hover_text(tl!("Visual Waveform Gain Display (visual only) - Drag or double-click to reset 1.0x"));
}

pub(crate) fn paint_track_add_button(ui: &mut egui::Ui, t: &Tokens, rect: Rect, track: &AudioTrack, out: &mut AudioMenuResult) {
    let resp = ui.interact(rect, ui.make_persistent_id(("tl-aud-add", track.id.0)), Sense::click());
    let fill = if resp.hovered() { t.hover } else { t.field };
    ui.painter().rect_filled(rect, egui::CornerRadius::from(2.0), fill);
    ui.painter().rect_stroke(rect, egui::CornerRadius::from(2.0), Stroke::new(1.0, t.field_border), StrokeKind::Inside);
    ui.painter().text(rect.center(), egui::Align2::CENTER_CENTER, "+", egui::FontId::monospace(10.0), t.text);
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, format!("Add Audio Track {}", track.id.0)));
    egui::Popup::menu(&resp).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside).show(|ui| {
        if ui.add_enabled(!track.locked, egui::Button::new(tl!("Import Clip onto This Track..."))).clicked() {
            out.stop = true;
            out.open_import_on_track = Some(track.id);
            ui.close();
        }
        if ui.button(tl!("Import Audio Track...")).clicked() {
            out.stop = true;
            out.open_add_track_dialog = true;
            ui.close();
        }
        if ui.button(tl!("Add Empty Track")).clicked() {
            out.actions.push(("animation.audio.addTrack", json!({})));
            ui.close();
        }
    });
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn paint_track_menu_button(
    ui: &mut egui::Ui,
    t: &Tokens,
    rect: Rect,
    track: &AudioTrack,
    source: AudioPanelSource,
    rename: &mut Option<(AudioTrackId, String, AudioPanelSource)>,
    out: &mut AudioMenuResult,
) {
    let resp = ui.interact(rect, ui.make_persistent_id(("tl-aud-menu", source.salt(), track.id.0)), Sense::click());
    let fill = if resp.hovered() { t.hover } else { t.field };
    ui.painter().rect_filled(rect, egui::CornerRadius::from(2.0), fill);
    ui.painter().rect_stroke(rect, egui::CornerRadius::from(2.0), Stroke::new(1.0, t.field_border), StrokeKind::Inside);
    ui.painter().text(rect.center(), egui::Align2::CENTER_CENTER, "...", egui::FontId::monospace(8.5), t.text_dim);
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, format!("Track Options {}", track.name)));
    let ctx = ui.ctx().clone();
    egui::Popup::menu(&resp).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside).show(|ui| {
        if ui.add_enabled(!track.locked, egui::Button::new(tl!("Import Clip onto This Track..."))).clicked() {
            out.stop = true;
            out.open_import_on_track = Some(track.id);
            ui.close();
        }
        if ui.button(tl!("Duplicate Track")).clicked() {
            out.stop = true;
            out.actions.push(("animation.audio.duplicateTrack", json!({ "trackId": track.id.0 })));
            ui.close();
        }
        ui.separator();
        if ui.button(tl!("Rename Track")).clicked() {
            *rename = Some((track.id, track.name.clone(), source));
            ctx.memory_mut(|m| m.request_focus(egui::Id::unique(("tl-aud-rename", source.salt(), track.id.0))));
            ui.close();
        }
        if ui.button(tl!("Add Empty Track")).clicked() {
            out.actions.push(("animation.audio.addTrack", json!({})));
            ui.close();
        }
        if ui.button(tl!("Import Audio Track...")).clicked() {
            out.stop = true;
            out.open_add_track_dialog = true;
            ui.close();
        }
        ui.separator();
        if ui.button(tl!("Delete Track")).clicked() {
            out.stop = true;
            out.actions.push(("animation.audio.remove", json!({ "trackId": track.id.0 })));
            ui.close();
        }
    });
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn paint_ms_toggle(
    ui: &mut egui::Ui,
    t: &Tokens,
    rect: Rect,
    letter: &str,
    active: bool,
    active_col: egui::Color32,
    id_salt: (&str, u64),
    label: &str,
    on_click: impl FnOnce(),
) {
    let resp = ui.interact(rect, ui.make_persistent_id(id_salt), Sense::click());
    let fill = if active {
        active_col.gamma_multiply(0.32)
    } else if resp.hovered() {
        t.hover
    } else {
        t.field
    };
    let border = if active { active_col } else { t.field_border };
    ui.painter().rect_filled(rect, egui::CornerRadius::from(2.0), fill);
    ui.painter().rect_stroke(rect, egui::CornerRadius::from(2.0), Stroke::new(1.0, border), StrokeKind::Inside);
    ui.painter().text(
        rect.center(),
        egui::Align2::CENTER_CENTER,
        letter,
        egui::FontId::monospace(9.0),
        if active { t.primary_text } else { t.text_dim },
    );
    let label_owned = label.to_string();
    let resp = resp.on_hover_text(label);
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, label_owned.as_str()));
    if resp.clicked() {
        on_click();
    }
}

struct ClipPreview {
    start_sec: f64,
    source_offset_sec: f64,
    duration_sec: f64,
    fade_in_sec: f64,
    fade_out_sec: f64,
    gain: f32,
    volume_points: Vec<VolumePoint>,
}

fn preview_for_clip(clip: &AudioClip, drag: Option<&AudioClipDrag>) -> ClipPreview {
    let mut pv = ClipPreview {
        start_sec: clip.timeline_start_sec,
        source_offset_sec: clip.source_offset_sec,
        duration_sec: clip.duration_sec,
        fade_in_sec: clip.fade_in_sec,
        fade_out_sec: clip.fade_out_sec,
        gain: clip.gain,
        volume_points: clip.volume_points.clone(),
    };
    match drag {
        Some(AudioClipDrag::TrimLeft { clip_id, new_start, new_offset, new_dur, .. }) if *clip_id == clip.id => {
            pv.start_sec = *new_start;
            pv.source_offset_sec = *new_offset;
            pv.duration_sec = *new_dur;
            pv.fade_in_sec = pv.fade_in_sec.min(pv.duration_sec);
            pv.fade_out_sec = pv.fade_out_sec.min((pv.duration_sec - pv.fade_in_sec).max(0.0));
            if !pv.volume_points.is_empty() {
                let mut tmp = AudioClip {
                    duration_sec: pv.duration_sec,
                    gain: pv.gain,
                    volume_points: std::mem::take(&mut pv.volume_points),
                    ..AudioClip::default()
                };
                tmp.shift_volume_points(clip.timeline_start_sec - *new_start);
                pv.volume_points = tmp.volume_points;
            }
        }
        Some(AudioClipDrag::TrimRight { clip_id, new_dur, .. }) if *clip_id == clip.id => {
            pv.duration_sec = *new_dur;
            pv.fade_out_sec = pv.fade_out_sec.min(pv.duration_sec);
            pv.fade_in_sec = pv.fade_in_sec.min((pv.duration_sec - pv.fade_out_sec).max(0.0));
            if !pv.volume_points.is_empty() && *new_dur < clip.duration_sec - 1e-6 {
                let mut tmp = AudioClip {
                    duration_sec: clip.duration_sec,
                    gain: pv.gain,
                    volume_points: std::mem::take(&mut pv.volume_points),
                    ..AudioClip::default()
                };
                tmp.clip_volume_points_to_duration(*new_dur);
                pv.volume_points = tmp.volume_points;
            }
        }
        Some(AudioClipDrag::FadeIn { clip_id, new_fade_in, .. }) if *clip_id == clip.id => {
            pv.fade_in_sec = *new_fade_in;
        }
        Some(AudioClipDrag::FadeOut { clip_id, new_fade_out, .. }) if *clip_id == clip.id => {
            pv.fade_out_sec = *new_fade_out;
        }
        Some(AudioClipDrag::Slip { clip_id, new_offset, .. }) if *clip_id == clip.id => {
            pv.source_offset_sec = *new_offset;
        }
        Some(AudioClipDrag::Gain { clip_id, new_gain, .. }) if *clip_id == clip.id => {
            pv.gain = *new_gain;
        }
        Some(AudioClipDrag::VolumePoint { clip_id, points, .. } | AudioClipDrag::VolumeSegment { clip_id, points, .. })
            if *clip_id == clip.id =>
        {
            pv.volume_points = points.clone();
        }
        _ => {}
    }
    pv
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ClipZone {
    FadeIn,
    FadeOut,
    TrimLeft,
    TrimRight,
    VolumePoint(usize),
    VolumeSegment(usize),
    GainLine,
    Body,
}

fn dist_to_segment(p: egui::Pos2, a: egui::Pos2, b: egui::Pos2) -> f32 {
    let ab = b - a;
    let len_sq = ab.length_sq();
    if !len_sq.is_finite() || len_sq <= 1e-6 {
        return p.distance(a);
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    p.distance(a + ab * t)
}

fn is_envelope_zone(zone: ClipZone) -> bool {
    matches!(zone, ClipZone::VolumePoint(_) | ClipZone::VolumeSegment(_) | ClipZone::GainLine)
}

fn hit_test_volume_points(clip_rect: Rect, pv: &ClipPreview, px_per_sec: f64, pos: egui::Pos2) -> Option<usize> {
    if pv.volume_points.is_empty() {
        return None;
    }
    let (wave_top, wave_bot) = clip_wave_bounds(clip_rect);
    let x0 = clip_rect.left();
    let mut best_pt: Option<(usize, f32)> = None;
    for (idx, pt) in pv.volume_points.iter().enumerate() {
        let p = pos2(x0 + (pt.time_sec * px_per_sec) as f32, gain_to_wave_y(pt.gain, wave_top, wave_bot));
        let d = pos.distance(p);
        if d <= VOL_POINT_HIT_PX && best_pt.is_none_or(|(_, bd)| d < bd) {
            best_pt = Some((idx, d));
        }
    }
    best_pt.map(|(idx, _)| idx)
}

fn hit_test_envelope_line_or_segment(clip_rect: Rect, pv: &ClipPreview, px_per_sec: f64, pos: egui::Pos2) -> Option<ClipZone> {
    let (wave_top, wave_bot) = clip_wave_bounds(clip_rect);
    let x0 = clip_rect.left();
    if !pv.volume_points.is_empty() {
        let mut best_seg: Option<(usize, f32)> = None;
        for (idx, pair) in pv.volume_points.windows(2).enumerate() {
            let a = pos2(x0 + (pair[0].time_sec * px_per_sec) as f32, gain_to_wave_y(pair[0].gain, wave_top, wave_bot));
            let b = pos2(x0 + (pair[1].time_sec * px_per_sec) as f32, gain_to_wave_y(pair[1].gain, wave_top, wave_bot));
            if pos.x >= a.x - 1.0 && pos.x <= b.x + 1.0 {
                let d = dist_to_segment(pos, a, b);
                if d <= VOL_SEG_HIT_PX && best_seg.is_none_or(|(_, bd)| d < bd) {
                    best_seg = Some((idx, d));
                }
            }
        }
        if let Some((idx, _)) = best_seg {
            return Some(ClipZone::VolumeSegment(idx));
        }
        let local_sec = (f64::from(pos.x - x0) / px_per_sec.max(1e-6)).clamp(0.0, pv.duration_sec.max(0.0));
        let gy = gain_to_wave_y(eval_volume_points_gain(&pv.volume_points, pv.gain, local_sec), wave_top, wave_bot);
        if (pos.y - gy).abs() <= GAIN_LINE_HIT_PX {
            return Some(ClipZone::GainLine);
        }
        return None;
    }
    let gy = gain_to_wave_y(pv.gain, wave_top, wave_bot);
    ((pos.y - gy).abs() <= GAIN_LINE_HIT_PX).then_some(ClipZone::GainLine)
}

fn hit_test_fade_corner(clip_rect: Rect, pv: &ClipPreview, px_per_sec: f64, pos: egui::Pos2) -> Option<ClipZone> {
    if pos.y > clip_rect.top() + CORNER_HIT_H {
        return None;
    }
    let fi_x = clip_rect.left() + (pv.fade_in_sec * px_per_sec) as f32;
    let fo_x = clip_rect.right() - (pv.fade_out_sec * px_per_sec) as f32;
    if (pos.x - fi_x).abs() <= CORNER_HIT_W || pos.x <= clip_rect.left() + CORNER_HIT_W {
        return Some(ClipZone::FadeIn);
    }
    if (pos.x - fo_x).abs() <= CORNER_HIT_W || pos.x >= clip_rect.right() - CORNER_HIT_W {
        return Some(ClipZone::FadeOut);
    }
    None
}

fn hit_test_clip_zone(track_rect: Rect, clip_rect: Rect, pv: &ClipPreview, px_per_sec: f64, pos: egui::Pos2) -> ClipZone {
    let can_env = track_rect.height() >= GAIN_LINE_MIN_TRACK_H && clip_rect.width() >= 10.0;
    if can_env && let Some(idx) = hit_test_volume_points(clip_rect, pv, px_per_sec, pos) {
        return ClipZone::VolumePoint(idx);
    }
    let fade_hit = hit_test_fade_corner(clip_rect, pv, px_per_sec, pos);
    if can_env
        && fade_hit.is_none()
        && pos.y >= clip_rect.top() + 8.0
        && let Some(env_zone) = hit_test_envelope_line_or_segment(clip_rect, pv, px_per_sec, pos)
    {
        return env_zone;
    }
    if let Some(fz) = fade_hit {
        return fz;
    }
    if clip_rect.width() >= EDGE_HIT_PX * 2.2 {
        if pos.x <= clip_rect.left() + EDGE_HIT_PX {
            return ClipZone::TrimLeft;
        }
        if pos.x >= clip_rect.right() - EDGE_HIT_PX {
            return ClipZone::TrimRight;
        }
    }
    ClipZone::Body
}

fn ordered_clip_ids(audio: &AudioTimeline) -> Vec<AudioClipId> {
    let mut ids = Vec::new();
    for tr in &audio.tracks {
        for c in &tr.clips {
            ids.push(c.id);
        }
    }
    ids
}

fn collect_snap_candidates(
    audio: &AudioTimeline,
    content_x0: f32,
    px_per_sec: f64,
    cur: usize,
    p: f32,
    exclude_clips: &[AudioClipId],
) -> Vec<f32> {
    let mut xs = Vec::with_capacity(16);
    xs.push(content_x0 + cur as f32 * p);
    xs.push(content_x0 + (cur as f32 + 0.5) * p);
    for m in &audio.markers {
        xs.push(content_x0 + m.frame as f32 * p);
    }
    for tr in &audio.tracks {
        for c in &tr.clips {
            if exclude_clips.contains(&c.id) {
                continue;
            }
            xs.push(content_x0 + (c.timeline_start_sec * px_per_sec) as f32);
            xs.push(content_x0 + (c.timeline_end_sec() * px_per_sec) as f32);
        }
    }
    xs
}

fn collect_point_snap_candidates(audio: &AudioTimeline, content_x0: f32, cur: usize, p: f32) -> Vec<f32> {
    let mut xs = Vec::with_capacity(audio.markers.len() + 2);
    xs.push(content_x0 + cur as f32 * p);
    xs.push(content_x0 + (cur as f32 + 0.5) * p);
    for m in &audio.markers {
        xs.push(content_x0 + m.frame as f32 * p);
    }
    xs
}

fn volume_points_to_json(pts: &[VolumePoint]) -> Value {
    Value::Array(pts.iter().map(|pt| json!({ "timeSec": pt.time_sec, "gain": pt.gain })).collect())
}

fn snap_edge(raw_x: f32, candidates: &[f32]) -> Option<(f32, f32)> {
    let mut best: Option<(f32, f32)> = None;
    for &cx in candidates {
        let dist = (raw_x - cx).abs();
        if dist <= SNAP_THRESHOLD_PX && best.is_none_or(|(bd, _)| dist < bd) {
            best = Some((dist, cx));
        }
    }
    best.map(|(_, cx)| (cx - raw_x, cx))
}

/// Renders a frame-aligned bipolar waveform track for one [`AudioTrack`] with full non-destructive
/// clip gestures (Select, Move, Trim, Fade, Slip, Split, Copy/Paste, Join, Delete/Ripple).
#[allow(clippy::too_many_arguments)]
pub(crate) fn paint_audio_track_row(
    ui: &mut egui::Ui,
    t: &Tokens,
    tl: &Timeline,
    audio: &AudioTimeline,
    track: &AudioTrack,
    track_rect: Rect,
    content_x0: f32,
    p: f32,
    len: usize,
    cur: usize,
    id_salt: &str,
    audio_ui: &mut AudioUiState<'_>,
    selection: &mut TimelineSelection,
    show_inline_badge: bool,
    out: &mut AudioMenuResult,
) {
    if !audio_ui.track_rects.iter().any(|(id, _)| *id == track.id) {
        audio_ui.track_rects.push((track.id, track_rect));
    }
    let resp = ui.interact(track_rect, ui.make_persistent_id(("tl-aud-track", id_salt, track.id.0)), Sense::click_and_drag());
    let access_name = if id_salt == "single" {
        tl!("Audio slip ribbon").to_string()
    } else {
        format!("Audio track {}", track.name)
    };
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Slider, true, access_name.as_str()));

    let clipped = ui.painter().with_clip_rect(track_rect);
    clipped.rect_filled(track_rect, egui::CornerRadius::ZERO, t.chrome);
    clipped.line_segment([track_rect.left_bottom(), track_rect.right_bottom()], Stroke::new(1.0, t.card_border));

    let first = (((track_rect.left() - content_x0) / p).floor().max(0.0) as usize).min(len.saturating_sub(1));
    let last = (((track_rect.right() - content_x0) / p).ceil().max(0.0) as usize).min(len.saturating_sub(1));
    crate::panels::timeline_ruler::paint_adaptive_grid(&clipped, t, track_rect, content_x0, p, tl.fps, first..=last);
    if (first..=last).contains(&cur) {
        let cur_rect = Rect::from_min_size(pos2(content_x0 + cur as f32 * p, track_rect.top()), vec2(p.max(1.5), track_rect.height())).shrink2(vec2(0.5, 1.0));
        clipped.rect_filled(cur_rect, egui::CornerRadius::from(2.0), t.accent_soft);
    }

    let fps_f = f64::from(tl.fps.max(1e-3));
    let px_per_sec = fps_f * f64::from(p);
    let audible = audio.track_is_audible(track);
    let track_col = egui::Color32::from_rgba_unmultiplied(track.color[0], track.color[1], track.color[2], 235);
    let wave_col = if audible { track_col } else { t.text_dim };

    let hover_pos = ui.input(|i| i.pointer.hover_pos().or_else(|| i.pointer.interact_pos()));
    let near_ph_hover = hover_pos.is_some_and(|hp| track_rect.contains(hp) && is_near_playhead(hp, content_x0, p, cur));
    let own_drag = audio_ui.clip_drag.as_ref().filter(|d| d.source() == audio_ui.source);
    for clip in &track.clips {
        let Some(asset) = audio.assets.get(&clip.asset_id) else {
            continue;
        };
        let pv = preview_for_clip(clip, own_drag);
        let x0 = content_x0 + (pv.start_sec * px_per_sec) as f32;
        let x1 = content_x0 + ((pv.start_sec + pv.duration_sec) * px_per_sec) as f32;
        if x1 < track_rect.left() || x0 > track_rect.right() {
            continue;
        }
        let vis_x0 = x0.max(track_rect.left());
        let vis_x1 = x1.min(track_rect.right());
        let clip_rect = Rect::from_min_max(pos2(vis_x0, track_rect.top() + 2.0), pos2(vis_x1.max(vis_x0 + 3.0), track_rect.bottom() - 2.0));
        let selected = selection.contains_audio_clip(clip.id);
        let clip_bg = if selected {
            track_col.gamma_multiply(0.32)
        } else if audible {
            track_col.gamma_multiply(0.19)
        } else {
            t.card.gamma_multiply(0.55)
        };
        clipped.rect_filled(clip_rect, egui::CornerRadius::from(3.0), clip_bg);
        let title_bar = Rect::from_min_max(clip_rect.min, pos2(clip_rect.right(), (clip_rect.top() + 13.0).min(clip_rect.bottom())));
        clipped.rect_filled(title_bar, egui::CornerRadius::from(2.0), wave_col.gamma_multiply(if selected { 0.30 } else { 0.16 }));

        if track.waveform_visible {
            paint_bipolar_clip_waveform(
                &clipped,
                track_rect,
                clip_rect,
                content_x0,
                px_per_sec,
                &pv,
                clip,
                asset,
                track.volume,
                *audio_ui.waveform_gain,
                wave_col,
            );
        } else {
            let cy = track_rect.center().y;
            clipped.line_segment([pos2(clip_rect.left() + 2.0, cy), pos2(clip_rect.right() - 2.0, cy)], Stroke::new(1.0, wave_col.gamma_multiply(0.45)));
        }
        paint_clip_fades(&clipped, clip_rect, x0, x1, px_per_sec, &pv, t, wave_col, selected);
        let full_rect = Rect::from_min_max(pos2(x0, track_rect.top() + 2.0), pos2(x1.max(x0 + 3.0), track_rect.bottom() - 2.0));
        paint_clip_gain_line(
            &clipped,
            t,
            track_rect,
            clip_rect,
            full_rect,
            &pv,
            track.id,
            clip.id,
            px_per_sec,
            track.locked,
            near_ph_hover,
            hover_pos,
            own_drag,
            *audio_ui.selected_vol_point,
        );

        let left_clipped = x0 < track_rect.left() - 0.5;
        let right_clipped = x1 > track_rect.right() + 0.5;
        paint_clip_border_and_grips(&clipped, track_rect, clip_rect, left_clipped, right_clipped, selected, wave_col, t);
        if clip_rect.width() >= 48.0 {
            clipped.with_clip_rect(title_bar.shrink2(vec2(4.0, 0.0))).text(
                pos2(clip_rect.left() + 5.0, clip_rect.top() + 2.0),
                egui::Align2::LEFT_TOP,
                &asset.name,
                egui::FontId::proportional(9.0),
                if selected { t.primary_text } else { t.text.gamma_multiply(0.92) },
            );
        }
    }

    let mut visible_markers: Vec<&AudioMarker> = audio.markers.iter().filter(|m| (first..=last).contains(&m.frame)).collect();
    visible_markers.sort_by_key(|m| (m.frame, m.id.0));
    let label_font = egui::FontId::proportional(9.0);
    for (idx, marker) in visible_markers.iter().enumerate() {
        let mx = content_x0 + (marker.frame as f32 + 0.5) * p;
        let mc = egui::Color32::from_rgba_unmultiplied(marker.color[0], marker.color[1], marker.color[2], 235);
        clipped.line_segment([pos2(mx, track_rect.top()), pos2(mx, track_rect.bottom())], Stroke::new(1.5, mc));
        if !marker.label.is_empty() {
            let next_mx = visible_markers.get(idx + 1).map_or(track_rect.right(), |nm| content_x0 + (nm.frame as f32 + 0.5) * p);
            let avail_w = (next_mx - mx - 8.0).min(110.0);
            let shown = elide_marker_label(&clipped, &marker.label, &label_font, t.text, avail_w);
            if !shown.is_empty() {
                let text_w = clipped.layout_no_wrap(shown.clone(), label_font.clone(), t.text).size().x;
                let pill = Rect::from_min_size(pos2(mx + 2.0, track_rect.top() + 2.0), vec2(text_w + 6.0, 12.0));
                clipped.rect_filled(pill, egui::CornerRadius::from(2.0), mc.gamma_multiply(0.85));
                clipped.text(pill.center(), egui::Align2::CENTER_CENTER, shown, label_font.clone(), egui::Color32::WHITE);
            }
        }
    }

    if show_inline_badge && track_rect.width() >= 110.0 {
        let first_start = track.clips.first().map_or(0.0, |c| c.timeline_start_sec);
        let label = format!("{} ({:+.2}s)", track.name, first_start);
        let bw = (label.len() as f32 * 5.6 + 8.0).min(150.0);
        let badge = Rect::from_min_size(pos2(track_rect.left() + 4.0, track_rect.bottom() - 15.0), vec2(bw, 13.0));
        clipped.rect_filled(badge, egui::CornerRadius::from(2.0), egui::Color32::from_black_alpha(155));
        clipped.text(badge.center(), egui::Align2::CENTER_CENTER, label, egui::FontId::monospace(9.0), t.text);
    }

    let scene_len = tl.duration.max(1);
    handle_audio_track_interaction(
        ui,
        t,
        &resp,
        tl,
        track,
        track_rect,
        audio,
        content_x0,
        p,
        len,
        scene_len,
        cur,
        px_per_sec,
        id_salt,
        audio_ui,
        selection,
        out,
    );
}

fn paint_text_readout_pill(
    clipped: &egui::Painter,
    t: &Tokens,
    track_rect: Rect,
    anchor_x: f32,
    anchor_y: f32,
    label: &str,
) {
    let w = (label.len() as f32 * 5.8 + 10.0).max(28.0);
    let bx = anchor_x.clamp(track_rect.left() + 4.0, (track_rect.right() - w - 4.0).max(track_rect.left() + 4.0));
    let by = (anchor_y - 16.0).clamp(track_rect.top() + 2.0, (track_rect.bottom() - 16.0).max(track_rect.top() + 2.0));
    let pill = Rect::from_min_size(pos2(bx, by), vec2(w, 14.0));
    clipped.rect_filled(pill, egui::CornerRadius::from(2.0), t.card);
    clipped.rect_stroke(pill, egui::CornerRadius::from(2.0), Stroke::new(1.0, t.accent_border), StrokeKind::Inside);
    clipped.text(pill.center(), egui::Align2::CENTER_CENTER, label, egui::FontId::monospace(9.0), t.accent_text);
}

fn paint_gain_readout_pill(
    clipped: &egui::Painter,
    t: &Tokens,
    track_rect: Rect,
    anchor_x: f32,
    anchor_y: f32,
    gain: f32,
) {
    let label = format_db(gain);
    paint_text_readout_pill(clipped, t, track_rect, anchor_x, anchor_y, &label);
}

fn paint_zero_db_guide(clipped: &egui::Painter, t: &Tokens, clip_rect: Rect, zero_y: f32) {
    let stroke = Stroke::new(0.8, t.text_dim.gamma_multiply(0.32));
    let mut x = clip_rect.left() + 2.0;
    let end_x = clip_rect.right() - 2.0;
    while x < end_x {
        let seg_end = (x + 4.0).min(end_x);
        clipped.line_segment([pos2(x, zero_y), pos2(seg_end, zero_y)], stroke);
        x += 8.0;
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_envelope_hover_ghost(
    clipped: &egui::Painter,
    t: &Tokens,
    track_rect: Rect,
    clip_rect: Rect,
    full_rect: Rect,
    pv: &ClipPreview,
    px_per_sec: f64,
    hover_pos: egui::Pos2,
) {
    let (wave_top, wave_bot) = clip_wave_bounds(full_rect);
    let gx = hover_pos.x.clamp(clip_rect.left() + 2.0, clip_rect.right() - 2.0);
    let local_sec = (f64::from(gx - full_rect.left()) / px_per_sec.max(1e-6)).clamp(0.0, pv.duration_sec.max(0.0));
    let gain = if pv.volume_points.is_empty() {
        pv.gain
    } else {
        eval_volume_points_gain(&pv.volume_points, pv.gain, local_sec)
    };
    let gy = gain_to_wave_y(gain, wave_top, wave_bot);
    let center = pos2(gx, gy);
    clipped.circle_filled(center, 4.0, t.accent_soft.gamma_multiply(0.8));
    clipped.circle_stroke(center, 4.0, Stroke::new(1.3, t.accent_text.gamma_multiply(0.88)));
    paint_gain_readout_pill(clipped, t, track_rect, gx + 10.0, gy, gain);
}

#[allow(clippy::too_many_arguments)]
fn paint_clip_volume_envelope(
    clipped: &egui::Painter,
    t: &Tokens,
    track_rect: Rect,
    clip_rect: Rect,
    full_rect: Rect,
    pv: &ClipPreview,
    track_id: AudioTrackId,
    clip_id: AudioClipId,
    px_per_sec: f64,
    hovered_zone: Option<ClipZone>,
    hover_pos: Option<egui::Pos2>,
    own_drag: Option<&AudioClipDrag>,
    selected_vol_point: Option<(AudioTrackId, AudioClipId, usize)>,
) {
    let (wave_top, wave_bot) = clip_wave_bounds(full_rect);
    let full_x0 = full_rect.left();
    let full_x1 = full_rect.right();
    let screen_pts: Vec<egui::Pos2> = pv
        .volume_points
        .iter()
        .map(|pt| pos2(full_x0 + (pt.time_sec * px_per_sec) as f32, gain_to_wave_y(pt.gain, wave_top, wave_bot)))
        .collect();
    let (Some(&first_p), Some(&last_p)) = (screen_pts.first(), screen_pts.last()) else {
        return;
    };
    let dragged_pt = match own_drag {
        Some(AudioClipDrag::VolumePoint { clip_id: cid, point_idx, .. }) if *cid == clip_id => Some(*point_idx),
        _ => None,
    };
    let dragged_seg = match own_drag {
        Some(AudioClipDrag::VolumeSegment { clip_id: cid, seg_idx, .. }) if *cid == clip_id => Some(*seg_idx),
        _ => None,
    };
    let selected_pt = selected_vol_point.and_then(|(tid, cid, idx)| (tid == track_id && cid == clip_id).then_some(idx));

    let flat_stroke = if hovered_zone == Some(ClipZone::GainLine) {
        Stroke::new(2.4, t.accent_text)
    } else {
        Stroke::new(1.6, t.accent_text.gamma_multiply(0.85))
    };
    if first_p.x > full_x0 + 0.5 {
        clipped.line_segment([pos2(full_x0, first_p.y), first_p], flat_stroke);
    }
    for (idx, pair) in screen_pts.windows(2).enumerate() {
        let is_drag = dragged_seg == Some(idx);
        let is_hov = hovered_zone == Some(ClipZone::VolumeSegment(idx));
        let stroke = if is_drag {
            Stroke::new(2.4, t.warning)
        } else if is_hov {
            Stroke::new(2.4, t.accent_text)
        } else {
            Stroke::new(1.6, t.accent_text.gamma_multiply(0.9))
        };
        clipped.line_segment([pair[0], pair[1]], stroke);
    }
    if last_p.x < full_x1 - 0.5 {
        clipped.line_segment([last_p, pos2(full_x1, last_p.y)], flat_stroke);
    }

    for (idx, &p) in screen_pts.iter().enumerate() {
        if p.x < clip_rect.left() - 6.0 || p.x > clip_rect.right() + 6.0 {
            continue;
        }
        let is_drag = dragged_pt == Some(idx);
        let is_sel = selected_pt == Some(idx);
        let is_hov = hovered_zone == Some(ClipZone::VolumePoint(idx));
        let radius = if is_drag || is_sel || is_hov { 4.8 } else { 3.8 };
        let col = if is_drag || is_sel { t.warning } else { t.accent_text };
        clipped.circle_filled(p, radius, t.card);
        clipped.circle_stroke(p, radius, Stroke::new(1.6, col));
    }

    if let Some(idx) = dragged_pt
        && let (Some(pt), Some(&sp)) = (pv.volume_points.get(idx), screen_pts.get(idx))
    {
        let ax = hover_pos.map_or(sp.x + 10.0, |hp| hp.x + 10.0);
        paint_gain_readout_pill(clipped, t, track_rect, ax, sp.y, pt.gain);
    } else if let Some(seg_idx) = dragged_seg
        && let Some(pa) = pv.volume_points.get(seg_idx)
    {
        let py = screen_pts.get(seg_idx).map_or(clip_rect.center().y, |p| p.y);
        let ax = hover_pos.map_or(clip_rect.center().x, |hp| hp.x + 10.0);
        if let Some(pb) = pv.volume_points.get(seg_idx + 1)
            && (volume_to_db(pa.gain) - volume_to_db(pb.gain)).abs() > 0.05
        {
            let dual = format!("{} -> {}", format_db(pa.gain), format_db(pb.gain));
            paint_text_readout_pill(clipped, t, track_rect, ax, py, &dual);
        } else {
            paint_gain_readout_pill(clipped, t, track_rect, ax, py, pa.gain);
        }
    } else if own_drag.is_none()
        && matches!(hovered_zone, Some(ClipZone::GainLine | ClipZone::VolumeSegment(_)))
        && let Some(hp) = hover_pos
    {
        paint_envelope_hover_ghost(clipped, t, track_rect, clip_rect, full_rect, pv, px_per_sec, hp);
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_clip_gain_line(
    clipped: &egui::Painter,
    t: &Tokens,
    track_rect: Rect,
    clip_rect: Rect,
    full_rect: Rect,
    pv: &ClipPreview,
    track_id: AudioTrackId,
    clip_id: AudioClipId,
    px_per_sec: f64,
    locked: bool,
    _near_ph_hover: bool,
    hover_pos: Option<egui::Pos2>,
    own_drag: Option<&AudioClipDrag>,
    selected_vol_point: Option<(AudioTrackId, AudioClipId, usize)>,
) {
    if track_rect.height() < GAIN_LINE_MIN_TRACK_H || clip_rect.width() < 8.0 {
        return;
    }
    let (wave_top, wave_bot) = clip_wave_bounds(full_rect);
    let zero_y = gain_to_wave_y(1.0, wave_top, wave_bot);
    paint_zero_db_guide(clipped, t, clip_rect, zero_y);

    // Envelope zones (VolumePoint / VolumeSegment / GainLine) always beat the Playhead.
    let hovered_zone = (!locked && own_drag.is_none())
        .then(|| {
            hover_pos
                .filter(|pos| clip_rect.contains(*pos))
                .map(|pos| hit_test_clip_zone(track_rect, full_rect, pv, px_per_sec, pos))
                .filter(|z| is_envelope_zone(*z))
        })
        .flatten();
    if !pv.volume_points.is_empty() {
        paint_clip_volume_envelope(
            clipped,
            t,
            track_rect,
            clip_rect,
            full_rect,
            pv,
            track_id,
            clip_id,
            px_per_sec,
            hovered_zone,
            hover_pos,
            own_drag,
            selected_vol_point,
        );
        return;
    }
    let gy = gain_to_wave_y(pv.gain, wave_top, wave_bot);
    let dragging_this = matches!(own_drag, Some(AudioClipDrag::Gain { clip_id: cid, .. }) if *cid == clip_id);
    let active = dragging_this || hovered_zone == Some(ClipZone::GainLine);
    let stroke = if active {
        Stroke::new(2.0, t.accent_text)
    } else {
        Stroke::new(1.0, t.text.gamma_multiply(0.55))
    };
    clipped.line_segment([pos2(clip_rect.left() + 1.0, gy), pos2(clip_rect.right() - 1.0, gy)], stroke);
    if dragging_this {
        let ax = hover_pos.map_or(clip_rect.center().x, |p| p.x + 10.0);
        paint_gain_readout_pill(clipped, t, track_rect, ax, gy, pv.gain);
    } else if hovered_zone == Some(ClipZone::GainLine)
        && let Some(hp) = hover_pos
    {
        paint_envelope_hover_ghost(clipped, t, track_rect, clip_rect, full_rect, pv, px_per_sec, hp);
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_bipolar_clip_waveform(
    clipped: &egui::Painter,
    track_rect: Rect,
    clip_rect: Rect,
    content_x0: f32,
    px_per_sec: f64,
    pv: &ClipPreview,
    clip: &AudioClip,
    asset: &photocraft_doc::AudioAsset,
    track_volume: f32,
    wf_gain: f32,
    wave_col: egui::Color32,
) {
    let mid_y = track_rect.center().y;
    let max_half = ((track_rect.height() - 8.0) * 0.5).max(2.0);
    let step_px = 2.0f32;
    let bar_w = 1.5f32;
    let rate = f64::from(clip.playback_rate.clamp(0.25, 4.0));
    let base_scale = track_volume.clamp(0.0, 2.0) * wf_gain.clamp(0.25, 4.0);
    let col = wave_col.gamma_multiply(0.9);
    let preview_clip = AudioClip {
        timeline_start_sec: pv.start_sec,
        source_offset_sec: pv.source_offset_sec,
        duration_sec: pv.duration_sec,
        gain: pv.gain,
        fade_in_sec: pv.fade_in_sec,
        fade_out_sec: pv.fade_out_sec,
        volume_points: pv.volume_points.clone(),
        ..clip.clone()
    };
    let start_x = (clip_rect.left() / step_px).floor() * step_px;
    if !px_per_sec.is_finite() || px_per_sec <= 0.0 || start_x >= clip_rect.right() {
        return;
    }
    let count = (((clip_rect.right() - start_x) / step_px).ceil() as usize).min(16_384);
    let start_t = f64::from(start_x - content_x0) / px_per_sec;
    let step_t = f64::from(step_px) / px_per_sec;
    let start_s = pv.source_offset_sec + (start_t - pv.start_sec) * rate;
    let step_s = step_t * rate;
    let mut peaks = Vec::with_capacity(count);
    asset.query_min_max_uniform(start_s, step_s, count, &mut peaks);
    for (i, &(lo, hi)) in peaks.iter().enumerate() {
        let x = start_x + (i as f32) * step_px;
        let t_mid = start_t + ((i as f64) + 0.5) * step_t;
        let local_mid = (t_mid - pv.start_sec).clamp(0.0, pv.duration_sec.max(1e-6));
        let scale = (base_scale * preview_clip.eval_gain_at(local_mid)).min(4.0);
        let env = preview_clip.fade_envelope(local_mid) as f32;
        let y_top = (mid_y - (hi * scale * env).clamp(-1.0, 1.0) * max_half).min(mid_y - 0.6);
        let y_bot = (mid_y - (lo * scale * env).clamp(-1.0, 1.0) * max_half).max(mid_y + 0.6);
        clipped.rect_filled(Rect::from_min_max(pos2(x, y_top), pos2(x + bar_w, y_bot)), egui::CornerRadius::ZERO, col);
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_clip_fades(
    clipped: &egui::Painter,
    clip_rect: Rect,
    full_x0: f32,
    full_x1: f32,
    px_per_sec: f64,
    pv: &ClipPreview,
    t: &Tokens,
    wave_col: egui::Color32,
    selected: bool,
) {
    let shade = egui::Color32::from_black_alpha(105);
    let curve_stroke = Stroke::new(1.2, t.accent_text.gamma_multiply(0.85));
    if pv.fade_in_sec > 1e-4 {
        let fi_x = (full_x0 + (pv.fade_in_sec * px_per_sec) as f32).min(full_x1);
        let pts = vec![pos2(full_x0, clip_rect.top()), pos2(fi_x, clip_rect.top()), pos2(full_x0, clip_rect.bottom())];
        clipped.add(egui::Shape::convex_polygon(pts, shade, Stroke::NONE));
        clipped.line_segment([pos2(full_x0, clip_rect.bottom()), pos2(fi_x, clip_rect.top())], curve_stroke);
    }
    if pv.fade_out_sec > 1e-4 {
        let fo_x = (full_x1 - (pv.fade_out_sec * px_per_sec) as f32).max(full_x0);
        let pts = vec![pos2(fo_x, clip_rect.top()), pos2(full_x1, clip_rect.top()), pos2(full_x1, clip_rect.bottom())];
        clipped.add(egui::Shape::convex_polygon(pts, shade, Stroke::NONE));
        clipped.line_segment([pos2(fo_x, clip_rect.top()), pos2(full_x1, clip_rect.bottom())], curve_stroke);
    }
    if selected && clip_rect.width() >= 20.0 {
        let hi = full_x0 + (pv.fade_in_sec * px_per_sec) as f32;
        let ho = full_x1 - (pv.fade_out_sec * px_per_sec) as f32;
        if (clip_rect.left()..=clip_rect.right()).contains(&hi) {
            clipped.circle_filled(pos2(hi, clip_rect.top() + 3.0), 2.5, wave_col);
        }
        if (clip_rect.left()..=clip_rect.right()).contains(&ho) {
            clipped.circle_filled(pos2(ho, clip_rect.top() + 3.0), 2.5, wave_col);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_clip_border_and_grips(
    clipped: &egui::Painter,
    track_rect: Rect,
    clip_rect: Rect,
    left_clipped: bool,
    right_clipped: bool,
    selected: bool,
    wave_col: egui::Color32,
    t: &Tokens,
) {
    let stroke = if selected {
        Stroke::new(2.0, t.accent_text)
    } else {
        Stroke::new(1.0, wave_col.gamma_multiply(0.8))
    };
    let sx0 = if left_clipped { track_rect.left() - 4.0 } else { clip_rect.left() };
    let sx1 = if right_clipped { track_rect.right() + 4.0 } else { clip_rect.right() };
    let stroke_rect = Rect::from_min_max(pos2(sx0, clip_rect.top()), pos2(sx1, clip_rect.bottom()));
    clipped.rect_stroke(stroke_rect, egui::CornerRadius::from(3.0), stroke, StrokeKind::Inside);
    if selected && clip_rect.width() >= 18.0 {
        let grip_col = t.accent_text.gamma_multiply(0.85);
        let gy0 = clip_rect.center().y - 6.0;
        let gy1 = clip_rect.center().y + 6.0;
        if !left_clipped {
            clipped.line_segment([pos2(clip_rect.left() + 3.0, gy0), pos2(clip_rect.left() + 3.0, gy1)], Stroke::new(1.5, grip_col));
        }
        if !right_clipped {
            clipped.line_segment([pos2(clip_rect.right() - 3.0, gy0), pos2(clip_rect.right() - 3.0, gy1)], Stroke::new(1.5, grip_col));
        }
    }
}

/// Paints the Camtasia-style drop zone strip below the last audio track when dragging a clip.
pub(crate) fn paint_new_track_drop_zone(painter: &egui::Painter, t: &Tokens, rect: Rect, active: bool) {
    let fill = if active { t.accent_soft } else { t.chrome.gamma_multiply(0.85) };
    let stroke = Stroke::new(if active { 1.5 } else { 1.0 }, if active { t.accent } else { t.card_border });
    let col = if active { t.accent_text } else { t.text_dim };
    painter.rect_filled(rect, egui::CornerRadius::from(3.0), fill);
    painter.rect_stroke(rect, egui::CornerRadius::from(3.0), stroke, StrokeKind::Inside);
    painter.text(
        rect.center(),
        egui::Align2::CENTER_CENTER,
        tl!("+ Drop here to create new audio track"),
        egui::FontId::proportional(10.5),
        col,
    );
}

/// Paints cross-track move ghosts and active vertical snap line on top of all visible audio rows.
pub(crate) fn paint_audio_drag_overlay(
    painter: &egui::Painter,
    t: &Tokens,
    audio_ui: &AudioUiState<'_>,
    content_x0: f32,
    px_per_sec: f64,
    bounds_rect: Rect,
) {
    let Some(drag) = audio_ui.clip_drag.as_ref().filter(|d| d.source() == audio_ui.source) else { return };
    let clipped = painter.with_clip_rect(bounds_rect);
    let snap_x = match drag {
        AudioClipDrag::Move { origin_track, delta_sec, target_track, create_new_track, moved_clips, snap_x, .. } => {
            let origin_idx = audio_ui.track_rects.iter().position(|(id, _)| id == origin_track);
            let target_idx = audio_ui.track_rects.iter().position(|(id, _)| id == target_track);
            let track_delta = match (origin_idx, target_idx) {
                (Some(o), Some(tgt)) => tgt as isize - o as isize,
                _ => 0,
            };
            for &(_, src_tid, c_start, c_dur) in moved_clips {
                let dst_rect = if *create_new_track && let Some(drop_r) = audio_ui.new_track_drop_rect {
                    drop_r
                } else {
                    let Some(src_i) = audio_ui.track_rects.iter().position(|(id, _)| *id == src_tid) else { continue };
                    let dst_i = (src_i as isize + track_delta).clamp(0, audio_ui.track_rects.len().saturating_sub(1) as isize) as usize;
                    let Some((_, r)) = audio_ui.track_rects.get(dst_i) else { continue };
                    *r
                };
                let gx0 = content_x0 + ((c_start + *delta_sec) * px_per_sec) as f32;
                let gx1 = gx0 + (c_dur * px_per_sec) as f32;
                let ghost = Rect::from_min_max(pos2(gx0, dst_rect.top() + 2.0), pos2(gx1.max(gx0 + 2.0), dst_rect.bottom() - 2.0));
                clipped.rect_filled(ghost, egui::CornerRadius::from(3.0), t.accent.gamma_multiply(0.28));
                clipped.rect_stroke(ghost, egui::CornerRadius::from(3.0), Stroke::new(1.5, t.accent_text), StrokeKind::Inside);
            }
            *snap_x
        }
        AudioClipDrag::TrimLeft { snap_x, .. }
        | AudioClipDrag::TrimRight { snap_x, .. }
        | AudioClipDrag::VolumePoint { snap_x, .. } => *snap_x,
        _ => None,
    };
    if let Some(sx) = snap_x {
        clipped.line_segment([pos2(sx, bounds_rect.top()), pos2(sx, bounds_rect.bottom())], Stroke::new(1.5, t.warning));
    }
}

fn frame_at_audio_x(x: f32, content_x0: f32, p: f32, scene_len: usize) -> usize {
    let max_f = scene_len.saturating_sub(1) as isize;
    (((x - content_x0) / p.max(1e-4)).floor() as isize).clamp(0, max_f) as usize
}

fn is_near_playhead(pos: egui::Pos2, content_x0: f32, p: f32, cur: usize) -> bool {
    let ph_x = content_x0 + (cur as f32 + 0.5) * p;
    (pos.x - ph_x).abs() <= PLAYHEAD_HIT_PX
}

fn emit_audio_scrub(target: usize, cur: usize, is_drag: bool, out: &mut AudioMenuResult) {
    out.stop = true;
    out.scrubbed_frame = Some(target);
    out.scrub_is_drag = is_drag;
    if target != cur {
        out.actions.push(("timeline.setFrame", json!({ "frame": target })));
    }
}

fn find_clip_at_pos<'a>(
    track: &'a AudioTrack,
    track_rect: Rect,
    content_x0: f32,
    px_per_sec: f64,
    pos: egui::Pos2,
    drag: Option<&AudioClipDrag>,
) -> Option<(&'a AudioClip, ClipZone, Rect, ClipPreview)> {
    for clip in &track.clips {
        let pv = preview_for_clip(clip, drag);
        let x0 = content_x0 + (pv.start_sec * px_per_sec) as f32;
        let x1 = content_x0 + ((pv.start_sec + pv.duration_sec) * px_per_sec) as f32;
        let full_rect = Rect::from_min_max(pos2(x0, track_rect.top() + 2.0), pos2(x1.max(x0 + 4.0), track_rect.bottom() - 2.0));
        let vis_rect = full_rect.intersect(track_rect);
        if vis_rect.width() > 0.0 && vis_rect.height() > 0.0 && vis_rect.contains(pos) {
            let zone = hit_test_clip_zone(track_rect, full_rect, &pv, px_per_sec, pos);
            return Some((clip, zone, full_rect, pv));
        }
    }
    None
}

fn pointer_hits_envelope(
    track: &AudioTrack,
    track_rect: Rect,
    content_x0: f32,
    px_per_sec: f64,
    pos: egui::Pos2,
) -> bool {
    !track.locked
        && find_clip_at_pos(track, track_rect, content_x0, px_per_sec, pos, None)
            .is_some_and(|(_, z, _, _)| is_envelope_zone(z))
}

/// Returns `true` if `pos` hits a VolumePoint, VolumeSegment, or GainLine on any visible unlocked track.
pub(crate) fn audio_tracks_hit_envelope(
    audio: &AudioTimeline,
    track_rects: &[(AudioTrackId, Rect)],
    content_x0: f32,
    px_per_sec: f64,
    pos: egui::Pos2,
) -> bool {
    for &(tid, tr_rect) in track_rects {
        if !tr_rect.contains(pos) {
            continue;
        }
        if let Some(track) = audio.track_by_id(tid)
            && pointer_hits_envelope(track, tr_rect, content_x0, px_per_sec, pos)
        {
            return true;
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn update_hover_cursor(
    ui: &egui::Ui,
    track: &AudioTrack,
    track_rect: Rect,
    content_x0: f32,
    p: f32,
    cur: usize,
    px_per_sec: f64,
    drag: Option<&AudioClipDrag>,
) {
    let shift_held = ui.input(|i| i.modifiers.shift);
    let icon = match drag {
        Some(AudioClipDrag::VolumePoint { lock_time, .. }) if *lock_time || shift_held => Some(egui::CursorIcon::ResizeVertical),
        Some(AudioClipDrag::Move { .. } | AudioClipDrag::VolumePoint { .. }) => Some(egui::CursorIcon::Grabbing),
        Some(AudioClipDrag::Gain { .. } | AudioClipDrag::VolumeSegment { .. }) => Some(egui::CursorIcon::ResizeVertical),
        Some(
            AudioClipDrag::TrimLeft { .. }
            | AudioClipDrag::TrimRight { .. }
            | AudioClipDrag::FadeIn { .. }
            | AudioClipDrag::FadeOut { .. }
            | AudioClipDrag::Slip { .. }
            | AudioClipDrag::ScrubPlayhead { .. },
        ) => Some(egui::CursorIcon::ResizeHorizontal),
        None => ui.input(|i| i.pointer.hover_pos()).and_then(|pos| {
            if !track_rect.contains(pos) {
                return None;
            }
            if !track.locked
                && let Some((_, zone, _, _)) = find_clip_at_pos(track, track_rect, content_x0, px_per_sec, pos, None)
                && is_envelope_zone(zone)
            {
                return Some(match zone {
                    ClipZone::VolumePoint(_) => egui::CursorIcon::Grab,
                    _ => egui::CursorIcon::ResizeVertical,
                });
            }
            if is_near_playhead(pos, content_x0, p, cur) {
                return Some(egui::CursorIcon::ResizeHorizontal);
            }
            if track.locked {
                return None;
            }
            let (_, zone, _, _) = find_clip_at_pos(track, track_rect, content_x0, px_per_sec, pos, None)?;
            Some(match zone {
                ClipZone::Body if ui.input(|i| i.modifiers.alt) => egui::CursorIcon::ResizeHorizontal,
                ClipZone::Body => egui::CursorIcon::Grab,
                _ => egui::CursorIcon::ResizeHorizontal,
            })
        }),
    };
    if let Some(ic) = icon {
        ui.ctx().set_cursor_icon(ic);
    }
}

#[allow(clippy::too_many_arguments)]
fn start_clip_drag(
    ui: &egui::Ui,
    track: &AudioTrack,
    track_rect: Rect,
    audio: &AudioTimeline,
    content_x0: f32,
    p: f32,
    cur: usize,
    px_per_sec: f64,
    len: usize,
    pos: egui::Pos2,
    audio_ui: &mut AudioUiState<'_>,
    selection: &mut TimelineSelection,
) {
    let hit = find_clip_at_pos(track, track_rect, content_x0, px_per_sec, pos, None);
    let hits_env = !track.locked && hit.as_ref().is_some_and(|(_, z, _, _)| is_envelope_zone(*z));
    if !hits_env && is_near_playhead(pos, content_x0, p, cur) {
        *audio_ui.clip_drag = Some(AudioClipDrag::ScrubPlayhead { source: audio_ui.source });
        return;
    }
    let Some((clip, zone, clip_rect, pv)) = hit else {
        *audio_ui.clip_drag = Some(AudioClipDrag::ScrubPlayhead { source: audio_ui.source });
        return;
    };
    if track.locked {
        return;
    }
    if !selection.contains_audio_clip(clip.id) {
        selection.select_audio_clip(clip.id, 0, len.saturating_sub(1));
    }
    let (alt, ctrl) = ui.input(|i| (i.modifiers.alt, i.modifiers.ctrl || i.modifiers.command));
    match zone {
        ClipZone::VolumePoint(_) if alt => return,
        ClipZone::VolumeSegment(_) | ClipZone::GainLine if ctrl => return,
        _ => {}
    }
    *audio_ui.clip_drag = Some(match zone {
        ClipZone::VolumePoint(idx) => {
            *audio_ui.selected_vol_point = Some((track.id, clip.id, idx));
            let (wave_top, wave_bot) = clip_wave_bounds(clip_rect);
            AudioClipDrag::VolumePoint {
                source: audio_ui.source,
                track_id: track.id,
                clip_id: clip.id,
                point_idx: idx,
                lock_time: false,
                clip_x0: clip_rect.left(),
                clip_dur: clip.duration_sec,
                wave_top,
                wave_bot,
                orig_points: clip.volume_points.clone(),
                points: clip.volume_points.clone(),
                snap_x: None,
            }
        }
        ClipZone::VolumeSegment(seg_idx) => {
            *audio_ui.selected_vol_point = None;
            let (wave_top, wave_bot) = clip_wave_bounds(clip_rect);
            AudioClipDrag::VolumeSegment {
                source: audio_ui.source,
                track_id: track.id,
                clip_id: clip.id,
                seg_idx,
                start_y: pos.y,
                wave_top,
                wave_bot,
                orig_points: clip.volume_points.clone(),
                points: clip.volume_points.clone(),
            }
        }
        ClipZone::GainLine if !clip.volume_points.is_empty() => {
            let local_sec = f64::from(pos.x - clip_rect.left()) / px_per_sec.max(1e-6);
            let last_idx = clip.volume_points.len() - 1;
            let point_idx = if clip.volume_points.first().is_some_and(|p| local_sec <= p.time_sec) {
                0
            } else if clip.volume_points.last().is_some_and(|p| local_sec >= p.time_sec) {
                last_idx
            } else {
                return;
            };
            *audio_ui.selected_vol_point = Some((track.id, clip.id, point_idx));
            let (wave_top, wave_bot) = clip_wave_bounds(clip_rect);
            AudioClipDrag::VolumePoint {
                source: audio_ui.source,
                track_id: track.id,
                clip_id: clip.id,
                point_idx,
                lock_time: true,
                clip_x0: clip_rect.left(),
                clip_dur: clip.duration_sec,
                wave_top,
                wave_bot,
                orig_points: clip.volume_points.clone(),
                points: clip.volume_points.clone(),
                snap_x: None,
            }
        }
        ClipZone::GainLine => {
            let (wave_top, wave_bot) = clip_wave_bounds(clip_rect);
            AudioClipDrag::Gain {
                source: audio_ui.source,
                track_id: track.id,
                clip_id: clip.id,
                wave_top,
                wave_bot,
                orig_gain: clip.gain,
                new_gain: clip.gain,
            }
        }
        ClipZone::FadeIn => AudioClipDrag::FadeIn {
            source: audio_ui.source,
            track_id: track.id,
            clip_id: clip.id,
            clip_x0: clip_rect.left(),
            clip_dur: clip.duration_sec,
            max_fade: (clip.duration_sec - clip.fade_out_sec).max(0.0),
            new_fade_in: clip.fade_in_sec,
        },
        ClipZone::FadeOut => AudioClipDrag::FadeOut {
            source: audio_ui.source,
            track_id: track.id,
            clip_id: clip.id,
            clip_x1: clip_rect.right(),
            clip_dur: clip.duration_sec,
            max_fade: (clip.duration_sec - clip.fade_in_sec).max(0.0),
            new_fade_out: clip.fade_out_sec,
        },
        ClipZone::TrimLeft => AudioClipDrag::TrimLeft {
            source: audio_ui.source,
            track_id: track.id,
            clip_id: clip.id,
            start_x: pos.x,
            orig_start: pv.start_sec,
            orig_offset: pv.source_offset_sec,
            orig_dur: pv.duration_sec,
            orig_fade_in: pv.fade_in_sec,
            orig_fade_out: pv.fade_out_sec,
            new_start: pv.start_sec,
            new_offset: pv.source_offset_sec,
            new_dur: pv.duration_sec,
            snap_x: None,
        },
        ClipZone::TrimRight => AudioClipDrag::TrimRight {
            source: audio_ui.source,
            track_id: track.id,
            clip_id: clip.id,
            start_x: pos.x,
            orig_start: pv.start_sec,
            orig_dur: pv.duration_sec,
            new_dur: pv.duration_sec,
            snap_x: None,
        },
        ClipZone::Body if alt => AudioClipDrag::Slip {
            source: audio_ui.source,
            track_id: track.id,
            clip_id: clip.id,
            start_x: pos.x,
            orig_offset: pv.source_offset_sec,
            new_offset: pv.source_offset_sec,
        },
        ClipZone::Body => {
            let sel_ids = selection.selected_audio_clips();
            let mut moved = Vec::new();
            for tr in &audio.tracks {
                if tr.locked {
                    continue;
                }
                for c in &tr.clips {
                    if sel_ids.contains(&c.id) {
                        moved.push((c.id, tr.id, c.timeline_start_sec, c.duration_sec));
                    }
                }
            }
            if moved.is_empty() {
                moved.push((clip.id, track.id, clip.timeline_start_sec, clip.duration_sec));
            }
            AudioClipDrag::Move {
                source: audio_ui.source,
                anchor_clip: clip.id,
                origin_track: track.id,
                start_x: pos.x,
                delta_sec: 0.0,
                target_track: track.id,
                create_new_track: false,
                moved_clips: moved,
                snap_x: None,
            }
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn update_active_clip_drag(
    ui: &egui::Ui,
    audio: &AudioTimeline,
    content_x0: f32,
    p: f32,
    cur: usize,
    px_per_sec: f64,
    pos: egui::Pos2,
    audio_ui: &mut AudioUiState<'_>,
) {
    let shift_bypass_snap = ui.input(|i| i.modifiers.shift);
    let track_rects = &*audio_ui.track_rects;
    let new_drop_rect = audio_ui.new_track_drop_rect;
    let Some(drag) = audio_ui.clip_drag.as_mut().filter(|d| d.source() == audio_ui.source) else { return };
    match drag {
        AudioClipDrag::Move { anchor_clip, start_x, delta_sec, target_track, create_new_track, moved_clips, snap_x, .. } => {
            let mut d_sec = ((pos.x - *start_x) as f64) / px_per_sec;
            *snap_x = None;
            if !shift_bypass_snap
                && let Some((_, _, a_start, a_dur)) = moved_clips.iter().find(|(id, _, _, _)| id == anchor_clip)
            {
                let exclude: Vec<AudioClipId> = moved_clips.iter().map(|(id, _, _, _)| *id).collect();
                let cands = collect_snap_candidates(audio, content_x0, px_per_sec, cur, p, &exclude);
                let raw_x0 = content_x0 + ((*a_start + d_sec) * px_per_sec) as f32;
                let raw_x1 = content_x0 + ((*a_start + *a_dur + d_sec) * px_per_sec) as f32;
                if let Some((dx, sx)) = snap_edge(raw_x0, &cands).or_else(|| snap_edge(raw_x1, &cands)) {
                    d_sec += f64::from(dx) / px_per_sec;
                    *snap_x = Some(sx);
                }
            }
            let min_start = moved_clips.iter().map(|(_, _, s, _)| *s).fold(f64::INFINITY, f64::min);
            if min_start.is_finite() {
                d_sec = d_sec.max(-min_start);
            }
            *delta_sec = d_sec;
            if let Some(drop_r) = new_drop_rect
                && pos.y >= drop_r.top()
            {
                *create_new_track = true;
            } else if let Some((tid, _)) = track_rects.iter().find(|(_, r)| (r.top()..=r.bottom()).contains(&pos.y)) {
                *target_track = *tid;
                *create_new_track = false;
            } else {
                *create_new_track = false;
            }
        }
        AudioClipDrag::TrimLeft { track_id, clip_id, start_x, orig_start, orig_offset, orig_dur, new_start, new_offset, new_dur, snap_x, .. } => {
            let Some(clip) = audio.track_by_id(*track_id).and_then(|tr| tr.clips.iter().find(|c| c.id == *clip_id)) else {
                return;
            };
            let rate = f64::from(clip.playback_rate.clamp(0.25, 4.0));
            let mut d_sec = ((pos.x - *start_x) as f64) / px_per_sec;
            *snap_x = None;
            if !shift_bypass_snap {
                let cands = collect_snap_candidates(audio, content_x0, px_per_sec, cur, p, &[*clip_id]);
                let raw_x = content_x0 + ((*orig_start + d_sec) * px_per_sec) as f32;
                if let Some((dx, sx)) = snap_edge(raw_x, &cands) {
                    d_sec += f64::from(dx) / px_per_sec;
                    *snap_x = Some(sx);
                }
            }
            let min_delta = (-*orig_offset / rate).max(-*orig_start);
            let max_delta = (*orig_dur - MIN_CLIP_DUR_SEC).max(0.0);
            let clamped = d_sec.clamp(min_delta, max_delta);
            *new_start = *orig_start + clamped;
            *new_offset = *orig_offset + clamped * rate;
            *new_dur = (*orig_dur - clamped).max(MIN_CLIP_DUR_SEC);
        }
        AudioClipDrag::TrimRight { track_id, clip_id, start_x, orig_start, orig_dur, new_dur, snap_x, .. } => {
            let Some(clip) = audio.track_by_id(*track_id).and_then(|tr| tr.clips.iter().find(|c| c.id == *clip_id)) else {
                return;
            };
            let asset_dur = audio.assets.get(&clip.asset_id).map_or(*orig_dur, |a| a.duration_seconds());
            let rate = f64::from(clip.playback_rate.clamp(0.25, 4.0));
            let max_dur = ((asset_dur - clip.source_offset_sec).max(MIN_CLIP_DUR_SEC)) / rate;
            let mut d_sec = ((pos.x - *start_x) as f64) / px_per_sec;
            *snap_x = None;
            if !shift_bypass_snap {
                let cands = collect_snap_candidates(audio, content_x0, px_per_sec, cur, p, &[*clip_id]);
                let raw_x = content_x0 + ((*orig_start + *orig_dur + d_sec) * px_per_sec) as f32;
                if let Some((dx, sx)) = snap_edge(raw_x, &cands) {
                    d_sec += f64::from(dx) / px_per_sec;
                    *snap_x = Some(sx);
                }
            }
            *new_dur = (*orig_dur + d_sec).clamp(MIN_CLIP_DUR_SEC.min(max_dur), max_dur);
        }
        AudioClipDrag::FadeIn { clip_x0, clip_dur, max_fade, new_fade_in, .. } => {
            let sec = (f64::from(pos.x - *clip_x0) / px_per_sec).clamp(0.0, (*clip_dur).min(*max_fade));
            *new_fade_in = if sec < 0.015 { 0.0 } else { sec };
        }
        AudioClipDrag::FadeOut { clip_x1, clip_dur, max_fade, new_fade_out, .. } => {
            let sec = (f64::from(*clip_x1 - pos.x) / px_per_sec).clamp(0.0, (*clip_dur).min(*max_fade));
            *new_fade_out = if sec < 0.015 { 0.0 } else { sec };
        }
        AudioClipDrag::Slip { track_id, clip_id, start_x, orig_offset, new_offset, .. } => {
            let Some(clip) = audio.track_by_id(*track_id).and_then(|tr| tr.clips.iter().find(|c| c.id == *clip_id)) else {
                return;
            };
            let asset_dur = audio.assets.get(&clip.asset_id).map_or(0.0, |a| a.duration_seconds());
            let rate = f64::from(clip.playback_rate.clamp(0.25, 4.0));
            let max_off = (asset_dur - clip.duration_sec * rate).max(0.0);
            let d_src = -((pos.x - *start_x) as f64 / px_per_sec) * rate;
            *new_offset = (*orig_offset + d_src).clamp(0.0, max_off);
        }
        AudioClipDrag::Gain { wave_top, wave_bot, new_gain, .. } => {
            *new_gain = wave_y_to_gain(pos.y, *wave_top, *wave_bot, !shift_bypass_snap);
        }
        AudioClipDrag::VolumePoint {
            point_idx,
            lock_time,
            clip_x0,
            clip_dur,
            wave_top,
            wave_bot,
            orig_points,
            points,
            snap_x,
            ..
        } => {
            let orig_time_sec = orig_points.get(*point_idx).map(|pt| pt.time_sec);
            update_volume_point_drag(
                audio,
                content_x0,
                p,
                cur,
                px_per_sec,
                pos,
                shift_bypass_snap,
                *point_idx,
                *lock_time,
                orig_time_sec,
                *clip_x0,
                *clip_dur,
                *wave_top,
                *wave_bot,
                points,
                snap_x,
            );
        }
        AudioClipDrag::VolumeSegment {
            seg_idx,
            start_y,
            wave_top,
            wave_bot,
            orig_points,
            points,
            ..
        } => {
            update_volume_segment_drag(
                pos.y,
                *start_y,
                *wave_top,
                *wave_bot,
                shift_bypass_snap,
                *seg_idx,
                orig_points,
                points,
            );
        }
        AudioClipDrag::ScrubPlayhead { .. } => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn update_volume_point_drag(
    audio: &AudioTimeline,
    content_x0: f32,
    p: f32,
    cur: usize,
    px_per_sec: f64,
    pos: egui::Pos2,
    shift_lock_vertical: bool,
    point_idx: usize,
    lock_time: bool,
    orig_time_sec: Option<f64>,
    clip_x0: f32,
    clip_dur: f64,
    wave_top: f32,
    wave_bot: f32,
    points: &mut [VolumePoint],
    snap_x: &mut Option<f32>,
) {
    let new_gain = wave_y_to_gain(pos.y, wave_top, wave_bot, true);
    *snap_x = None;
    if lock_time || shift_lock_vertical {
        if let Some(pt) = points.get_mut(point_idx) {
            if let Some(t0) = orig_time_sec {
                pt.time_sec = t0;
            }
            pt.gain = new_gain;
        }
        return;
    }
    let mut raw_x = pos.x;
    let cands = collect_point_snap_candidates(audio, content_x0, cur, p);
    if let Some((dx, sx)) = snap_edge(raw_x, &cands) {
        raw_x += dx;
        *snap_x = Some(sx);
    }
    let min_t = if point_idx > 0 {
        points.get(point_idx - 1).map_or(0.0, |prev| prev.time_sec + 0.005)
    } else {
        0.0
    };
    let max_t = points
        .get(point_idx + 1)
        .map_or(clip_dur.max(0.0), |next| (next.time_sec - 0.005).max(min_t));
    let local_sec = (f64::from(raw_x - clip_x0) / px_per_sec.max(1e-6)).clamp(min_t, max_t.max(min_t));
    if let Some(pt) = points.get_mut(point_idx) {
        pt.time_sec = local_sec;
        pt.gain = new_gain;
    }
}

#[allow(clippy::too_many_arguments)]
fn update_volume_segment_drag(
    pos_y: f32,
    start_y: f32,
    wave_top: f32,
    wave_bot: f32,
    shift_bypass_snap: bool,
    seg_idx: usize,
    orig_points: &[VolumePoint],
    points: &mut [VolumePoint],
) {
    let (Some(oa), Some(ob)) = (orig_points.get(seg_idx), orig_points.get(seg_idx + 1)) else {
        return;
    };
    let dy = pos_y - start_y;
    let ya0 = gain_to_wave_y(oa.gain, wave_top, wave_bot);
    let yb0 = gain_to_wave_y(ob.gain, wave_top, wave_bot);
    let mut ga = wave_y_to_gain(ya0 + dy, wave_top, wave_bot, false);
    let mut gb = wave_y_to_gain(yb0 + dy, wave_top, wave_bot, false);
    if !shift_bypass_snap {
        let db_a = volume_to_db(ga);
        let db_b = volume_to_db(gb);
        if (oa.gain - ob.gain).abs() <= 1e-4 {
            if db_a.abs() <= GAIN_ZERO_SNAP_DB {
                ga = 1.0;
                gb = 1.0;
            }
        } else if db_a.abs() <= GAIN_ZERO_SNAP_DB {
            let zero_y = gain_to_wave_y(1.0, wave_top, wave_bot);
            let snap_dy = zero_y - ya0;
            ga = 1.0;
            gb = wave_y_to_gain(yb0 + snap_dy, wave_top, wave_bot, false);
        } else if db_b.abs() <= GAIN_ZERO_SNAP_DB {
            let zero_y = gain_to_wave_y(1.0, wave_top, wave_bot);
            let snap_dy = zero_y - yb0;
            gb = 1.0;
            ga = wave_y_to_gain(ya0 + snap_dy, wave_top, wave_bot, false);
        }
    }
    if let Some(pa) = points.get_mut(seg_idx) {
        pa.gain = ga;
    }
    if let Some(pb) = points.get_mut(seg_idx + 1) {
        pb.gain = gb;
    }
}

fn commit_clip_drag(drag: AudioClipDrag, audio_ui: &AudioUiState<'_>, out: &mut AudioMenuResult) {
    match drag {
        AudioClipDrag::Move { origin_track, delta_sec, target_track, create_new_track, moved_clips, .. } => {
            if create_new_track {
                let items: Vec<(u64, f64)> = moved_clips
                    .into_iter()
                    .map(|(cid, _, c_start, _)| (cid.0, (c_start + delta_sec).clamp(0.0, 36_000.0)))
                    .collect();
                if !items.is_empty() {
                    out.stop = true;
                    out.move_clips_to_new_track = Some(items);
                }
                return;
            }
            let origin_idx = audio_ui.track_rects.iter().position(|(id, _)| *id == origin_track);
            let target_idx = audio_ui.track_rects.iter().position(|(id, _)| *id == target_track);
            let track_delta = match (origin_idx, target_idx) {
                (Some(o), Some(tgt)) => tgt as isize - o as isize,
                _ => 0,
            };
            if delta_sec.abs() <= 1e-4 && track_delta == 0 {
                return;
            }
            let payload: Vec<Value> = moved_clips
                .into_iter()
                .map(|(cid, src_tid, c_start, _)| {
                    let dst_tid = audio_ui
                        .track_rects
                        .iter()
                        .position(|(id, _)| *id == src_tid)
                        .and_then(|si| {
                            let di = (si as isize + track_delta).clamp(0, audio_ui.track_rects.len().saturating_sub(1) as isize) as usize;
                            audio_ui.track_rects.get(di).map(|(id, _)| *id)
                        })
                        .unwrap_or(target_track);
                    json!({ "clipId": cid.0, "targetTrackId": dst_tid.0, "startSec": (c_start + delta_sec).clamp(0.0, 36_000.0) })
                })
                .collect();
            out.stop = true;
            out.actions.push(("animation.audio.moveClips", json!({ "clips": payload })));
        }
        AudioClipDrag::TrimLeft { track_id, clip_id, orig_start, orig_fade_in, orig_fade_out, new_start, new_offset, new_dur, .. } => {
            if (new_start - orig_start).abs() <= 1e-4 {
                return;
            }
            let fi = orig_fade_in.min(new_dur);
            let fo = orig_fade_out.min((new_dur - fi).max(0.0));
            out.stop = true;
            out.actions.push((
                "animation.audio.setProps",
                json!({
                    "trackId": track_id.0, "clipId": clip_id.0,
                    "startSec": new_start, "sourceOffsetSec": new_offset, "durationSec": new_dur,
                    "fadeInSec": fi, "fadeOutSec": fo
                }),
            ));
        }
        AudioClipDrag::TrimRight { track_id, clip_id, orig_dur, new_dur, .. } => {
            if (new_dur - orig_dur).abs() <= 1e-4 {
                return;
            }
            out.stop = true;
            out.actions.push(("animation.audio.setProps", json!({ "trackId": track_id.0, "clipId": clip_id.0, "durationSec": new_dur })));
        }
        AudioClipDrag::FadeIn { track_id, clip_id, new_fade_in, .. } => {
            out.stop = true;
            out.actions.push(("animation.audio.setProps", json!({ "trackId": track_id.0, "clipId": clip_id.0, "fadeInSec": new_fade_in })));
        }
        AudioClipDrag::FadeOut { track_id, clip_id, new_fade_out, .. } => {
            out.stop = true;
            out.actions.push(("animation.audio.setProps", json!({ "trackId": track_id.0, "clipId": clip_id.0, "fadeOutSec": new_fade_out })));
        }
        AudioClipDrag::Slip { track_id, clip_id, orig_offset, new_offset, .. } => {
            if (new_offset - orig_offset).abs() <= 1e-4 {
                return;
            }
            out.stop = true;
            out.actions.push(("animation.audio.setProps", json!({ "trackId": track_id.0, "clipId": clip_id.0, "sourceOffsetSec": new_offset })));
        }
        AudioClipDrag::Gain { track_id, clip_id, orig_gain, new_gain, .. } => {
            if (new_gain - orig_gain).abs() <= 1e-4 {
                return;
            }
            out.stop = true;
            out.actions.push(("animation.audio.setProps", json!({ "trackId": track_id.0, "clipId": clip_id.0, "gain": new_gain })));
        }
        AudioClipDrag::VolumePoint { track_id, clip_id, orig_points, points, .. }
        | AudioClipDrag::VolumeSegment { track_id, clip_id, orig_points, points, .. } => {
            if points == orig_points {
                return;
            }
            out.stop = true;
            out.actions.push((
                "animation.audio.setProps",
                json!({
                    "trackId": track_id.0,
                    "clipId": clip_id.0,
                    "volumePoints": volume_points_to_json(&points),
                }),
            ));
        }
        AudioClipDrag::ScrubPlayhead { .. } => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn insert_volume_point_at(
    track: &AudioTrack,
    clip: &AudioClip,
    full_rect: Rect,
    audio: &AudioTimeline,
    content_x0: f32,
    p: f32,
    cur: usize,
    px_per_sec: f64,
    pos_x: f32,
    shift: bool,
    selected_vol_point: &mut Option<(AudioTrackId, AudioClipId, usize)>,
    out: &mut AudioMenuResult,
) {
    let mut raw_x = pos_x;
    if !shift {
        let cands = collect_point_snap_candidates(audio, content_x0, cur, p);
        if let Some((dx, _)) = snap_edge(raw_x, &cands) {
            raw_x += dx;
        }
    }
    let local_sec = (f64::from(raw_x - full_rect.left()) / px_per_sec.max(1e-6)).clamp(0.0, clip.duration_sec.max(0.0));
    let gain = clip.eval_gain_at(local_sec);
    let mut tmp = clip.clone();
    tmp.volume_points.push(VolumePoint { time_sec: local_sec, gain });
    tmp.sanitize_volume_points();
    let new_idx = tmp
        .volume_points
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| (a.time_sec - local_sec).abs().total_cmp(&(b.time_sec - local_sec).abs()))
        .map_or(0, |(idx, _)| idx);
    *selected_vol_point = Some((track.id, clip.id, new_idx));
    out.stop = true;
    out.actions.push((
        "animation.audio.setProps",
        json!({
            "trackId": track.id.0,
            "clipId": clip.id.0,
            "volumePoints": volume_points_to_json(&tmp.volume_points),
        }),
    ));
}

fn delete_volume_point_at(
    track_id: AudioTrackId,
    clip: &AudioClip,
    pt_idx: usize,
    selected_vol_point: &mut Option<(AudioTrackId, AudioClipId, usize)>,
    out: &mut AudioMenuResult,
) {
    if pt_idx >= clip.volume_points.len() {
        return;
    }
    let mut pts = clip.volume_points.clone();
    pts.remove(pt_idx);
    *selected_vol_point = None;
    out.stop = true;
    out.actions.push((
        "animation.audio.setProps",
        json!({
            "trackId": track_id.0,
            "clipId": clip.id.0,
            "volumePoints": volume_points_to_json(&pts),
        }),
    ));
}

#[allow(clippy::too_many_arguments)]
fn handle_clip_pointer_press(
    ui: &egui::Ui,
    track: &AudioTrack,
    track_rect: Rect,
    audio: &AudioTimeline,
    content_x0: f32,
    p: f32,
    cur: usize,
    px_per_sec: f64,
    len: usize,
    scene_len: usize,
    pos: egui::Pos2,
    audio_ui: &mut AudioUiState<'_>,
    selection: &mut TimelineSelection,
    out: &mut AudioMenuResult,
) {
    if audio_ui.clip_drag.as_ref().filter(|d| d.source() == audio_ui.source).is_none()
        && !pointer_hits_envelope(track, track_rect, content_x0, px_per_sec, pos)
        && is_near_playhead(pos, content_x0, p, cur)
    {
        emit_audio_scrub(frame_at_audio_x(pos.x, content_x0, p, scene_len), cur, false, out);
        return;
    }
    let max_f = len.saturating_sub(1);
    let (ctrl, shift) = ui.input(|i| (i.modifiers.ctrl || i.modifiers.command, i.modifiers.shift));
    if let Some((clip, zone, _, _)) = find_clip_at_pos(track, track_rect, content_x0, px_per_sec, pos, None) {
        if let ClipZone::VolumePoint(idx) = zone {
            if !track.locked {
                *audio_ui.selected_vol_point = Some((track.id, clip.id, idx));
            }
            if !selection.contains_audio_clip(clip.id) {
                selection.select_audio_clip(clip.id, 0, max_f);
            }
            return;
        }
        *audio_ui.selected_vol_point = None;
        if ctrl && !track.locked && matches!(zone, ClipZone::GainLine | ClipZone::VolumeSegment(_)) {
            if !selection.contains_audio_clip(clip.id) {
                selection.select_audio_clip(clip.id, 0, max_f);
            }
            return;
        }
        if shift {
            let ordered = ordered_clip_ids(audio);
            selection.select_audio_clip_range(&ordered, clip.id, 0, max_f, ctrl);
        } else if ctrl {
            selection.toggle_audio_clip(clip.id, 0, max_f);
        } else if !selection.contains_audio_clip(clip.id) {
            selection.select_audio_clip(clip.id, 0, max_f);
        }
    } else {
        *audio_ui.selected_vol_point = None;
        if !ctrl && !shift {
            selection.clear();
        }
        emit_audio_scrub(frame_at_audio_x(pos.x, content_x0, p, scene_len), cur, false, out);
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_audio_drag_lifecycle(
    ui: &egui::Ui,
    resp: &egui::Response,
    track: &AudioTrack,
    track_rect: Rect,
    audio: &AudioTimeline,
    content_x0: f32,
    p: f32,
    len: usize,
    scene_len: usize,
    cur: usize,
    px_per_sec: f64,
    id_salt: &str,
    audio_ui: &mut AudioUiState<'_>,
    selection: &mut TimelineSelection,
    out: &mut AudioMenuResult,
) {
    let drag_origin_id = egui::Id::unique(("tl-aud-drag-origin", id_salt, track.id.0));
    if resp.drag_started()
        && let Some(origin) = ui.input(|i| i.pointer.press_origin().or_else(|| i.pointer.interact_pos())).or_else(|| resp.interact_pointer_pos())
    {
        ui.ctx().data_mut(|d| d.insert_temp(drag_origin_id, origin));
    }
    if resp.dragged()
        && let Some(pos) = resp.interact_pointer_pos().or_else(|| ui.input(|i| i.pointer.interact_pos().or_else(|| i.pointer.latest_pos())))
    {
        if audio_ui.clip_drag.as_ref().filter(|d| d.source() == audio_ui.source).is_none() {
            let origin = ui.ctx().data(|d| d.get_temp::<egui::Pos2>(drag_origin_id)).unwrap_or(pos);
            if exceeds_audio_drag_deadzone(origin, pos) {
                start_clip_drag(ui, track, track_rect, audio, content_x0, p, cur, px_per_sec, len, origin, audio_ui, selection);
            }
        }
        if audio_ui.clip_drag.as_ref().is_some_and(|d| d.source() == audio_ui.source) {
            if matches!(audio_ui.clip_drag, Some(AudioClipDrag::ScrubPlayhead { .. })) {
                emit_audio_scrub(frame_at_audio_x(pos.x, content_x0, p, scene_len), cur, true, out);
            } else if !track.locked {
                update_active_clip_drag(ui, audio, content_x0, p, cur, px_per_sec, pos, audio_ui);
            }
        }
    }
    if resp.drag_stopped() {
        ui.ctx().data_mut(|d| d.remove::<egui::Pos2>(drag_origin_id));
        if audio_ui.clip_drag.as_ref().is_some_and(|d| d.source() == audio_ui.source) {
            if let Some(pos) = resp.interact_pointer_pos().or_else(|| ui.input(|i| i.pointer.interact_pos().or_else(|| i.pointer.latest_pos()))) {
                if matches!(audio_ui.clip_drag, Some(AudioClipDrag::ScrubPlayhead { .. })) {
                    emit_audio_scrub(frame_at_audio_x(pos.x, content_x0, p, scene_len), cur, false, out);
                } else if !track.locked {
                    update_active_clip_drag(ui, audio, content_x0, p, cur, px_per_sec, pos, audio_ui);
                }
            }
            if let Some(drag) = audio_ui.clip_drag.take()
                && (!track.locked || matches!(drag, AudioClipDrag::ScrubPlayhead { .. }))
            {
                commit_clip_drag(drag, audio_ui, out);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_audio_track_clicks(
    ui: &egui::Ui,
    resp: &egui::Response,
    track: &AudioTrack,
    track_rect: Rect,
    audio: &AudioTimeline,
    content_x0: f32,
    p: f32,
    len: usize,
    scene_len: usize,
    cur: usize,
    px_per_sec: f64,
    audio_ui: &mut AudioUiState<'_>,
    selection: &mut TimelineSelection,
    out: &mut AudioMenuResult,
) {
    let (ctrl, shift, alt) = ui.input(|i| (i.modifiers.ctrl || i.modifiers.command, i.modifiers.shift, i.modifiers.alt));
    if resp.double_clicked()
        && !track.locked
        && let Some(pos) = resp.interact_pointer_pos().or_else(|| ui.input(|i| i.pointer.interact_pos()))
        && let Some((clip, zone, full_rect, _)) = find_clip_at_pos(track, track_rect, content_x0, px_per_sec, pos, None)
        && (is_envelope_zone(zone) || !is_near_playhead(pos, content_x0, p, cur))
    {
        match zone {
            ClipZone::VolumePoint(idx) => {
                delete_volume_point_at(track.id, clip, idx, audio_ui.selected_vol_point, out);
            }
            ClipZone::GainLine | ClipZone::VolumeSegment(_) => {
                insert_volume_point_at(
                    track,
                    clip,
                    full_rect,
                    audio,
                    content_x0,
                    p,
                    cur,
                    px_per_sec,
                    pos.x,
                    shift,
                    audio_ui.selected_vol_point,
                    out,
                );
            }
            _ => {}
        }
        return;
    }
    if resp.clicked()
        && let Some(pos) = resp.interact_pointer_pos().or_else(|| ui.input(|i| i.pointer.interact_pos()))
    {
        let hit = find_clip_at_pos(track, track_rect, content_x0, px_per_sec, pos, None);
        let hits_env = !track.locked && hit.as_ref().is_some_and(|(_, z, _, _)| is_envelope_zone(*z));
        if !hits_env && is_near_playhead(pos, content_x0, p, cur) {
            emit_audio_scrub(frame_at_audio_x(pos.x, content_x0, p, scene_len), cur, false, out);
        } else if let Some((clip, zone, full_rect, _)) = hit {
            if !track.locked && alt && let ClipZone::VolumePoint(idx) = zone {
                delete_volume_point_at(track.id, clip, idx, audio_ui.selected_vol_point, out);
            } else if !track.locked && ctrl && matches!(zone, ClipZone::GainLine | ClipZone::VolumeSegment(_)) {
                insert_volume_point_at(
                    track,
                    clip,
                    full_rect,
                    audio,
                    content_x0,
                    p,
                    cur,
                    px_per_sec,
                    pos.x,
                    shift,
                    audio_ui.selected_vol_point,
                    out,
                );
            } else if let ClipZone::VolumePoint(idx) = zone {
                if !track.locked {
                    *audio_ui.selected_vol_point = Some((track.id, clip.id, idx));
                }
                if !ctrl && !shift {
                    selection.select_audio_clip(clip.id, 0, len.saturating_sub(1));
                }
            } else if !ctrl && !shift {
                *audio_ui.selected_vol_point = None;
                selection.select_audio_clip(clip.id, 0, len.saturating_sub(1));
            }
        } else {
            *audio_ui.selected_vol_point = None;
            if !ctrl && !shift && audio_ui.clip_drag.is_none() {
                selection.clear();
            }
            emit_audio_scrub(frame_at_audio_x(pos.x, content_x0, p, scene_len), cur, false, out);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_audio_track_interaction(
    ui: &egui::Ui,
    t: &Tokens,
    resp: &egui::Response,
    tl: &Timeline,
    track: &AudioTrack,
    track_rect: Rect,
    audio: &AudioTimeline,
    content_x0: f32,
    p: f32,
    len: usize,
    scene_len: usize,
    cur: usize,
    px_per_sec: f64,
    id_salt: &str,
    audio_ui: &mut AudioUiState<'_>,
    selection: &mut TimelineSelection,
    out: &mut AudioMenuResult,
) {
    let own_drag = audio_ui.clip_drag.as_ref().filter(|d| d.source() == audio_ui.source);
    update_hover_cursor(ui, track, track_rect, content_x0, p, cur, px_per_sec, own_drag);

    if ui.input(|i| i.pointer.primary_pressed())
        && resp.is_pointer_button_down_on()
        && let Some(pos) = resp.interact_pointer_pos().or_else(|| ui.input(|i| i.pointer.press_origin().or_else(|| i.pointer.interact_pos())))
    {
        handle_clip_pointer_press(ui, track, track_rect, audio, content_x0, p, cur, px_per_sec, len, scene_len, pos, audio_ui, selection, out);
    }

    handle_audio_drag_lifecycle(ui, resp, track, track_rect, audio, content_x0, p, len, scene_len, cur, px_per_sec, id_salt, audio_ui, selection, out);
    handle_audio_track_clicks(ui, resp, track, track_rect, audio, content_x0, p, len, scene_len, cur, px_per_sec, audio_ui, selection, out);

    let ctx_pos_id = egui::Id::unique(("tl-aud-ctx-pos", id_salt, track.id.0));
    if resp.secondary_clicked()
        && let Some(pos) = resp.interact_pointer_pos().or_else(|| ui.input(|i| i.pointer.interact_pos()))
    {
        ui.ctx().data_mut(|d| d.insert_temp(ctx_pos_id, pos));
        if let Some((clip, zone, _, _)) = find_clip_at_pos(track, track_rect, content_x0, px_per_sec, pos, None) {
            if let ClipZone::VolumePoint(idx) = zone
                && !track.locked
            {
                *audio_ui.selected_vol_point = Some((track.id, clip.id, idx));
            }
            if !selection.contains_audio_clip(clip.id) {
                selection.select_audio_clip(clip.id, 0, len.saturating_sub(1));
            }
        }
    }

    let fps_f = px_per_sec / f64::from(p);
    let stored_pos = ui.ctx().data(|d| d.get_temp::<egui::Pos2>(ctx_pos_id));
    let click_sec = stored_pos.map_or(cur as f64 / fps_f, |pos| f64::from(pos.x - content_x0) / px_per_sec.max(1e-6));
    let clicked_vol_point = stored_pos.and_then(|pos| {
        let (clip, zone, _, _) = find_clip_at_pos(track, track_rect, content_x0, px_per_sec, pos, None)?;
        match zone {
            ClipZone::VolumePoint(idx) => Some((clip.id, idx)),
            _ => None,
        }
    });
    let menu_ctx = TrackMenuCtx {
        cur,
        scene_len,
        fps_f,
        work_start: tl.work_start,
        work_end: tl.work_end,
        click_sec,
        clicked_vol_point,
        has_clipboard: audio_ui.has_clipboard,
    };
    show_audio_track_context_menu(resp, t, audio, track, menu_ctx, selection, audio_ui.selected_vol_point, audio_ui.quick_duck_ramp_sec, out);
}

#[derive(Clone, Copy)]
struct TrackMenuCtx {
    cur: usize,
    scene_len: usize,
    fps_f: f64,
    work_start: usize,
    work_end: usize,
    click_sec: f64,
    clicked_vol_point: Option<(AudioClipId, usize)>,
    has_clipboard: bool,
}

fn compute_quick_duck_span(clip: &AudioClip, ctx: TrackMenuCtx) -> (f64, f64) {
    let c_start = clip.timeline_start_sec;
    let c_end = clip.timeline_end_sec();
    if ctx.work_start < ctx.work_end {
        let ws = ctx.work_start as f64 / ctx.fps_f;
        let we = ctx.work_end as f64 / ctx.fps_f;
        let ov0 = ws.max(c_start);
        let ov1 = we.min(c_end);
        let ov_len = ov1 - ov0;
        if ov_len >= 0.05 && (we - ws) < clip.duration_sec - 1e-4 && ov_len < clip.duration_sec - 1e-4 {
            return (ov0, ov1);
        }
    }
    let center = ctx.click_sec.clamp(c_start, c_end);
    let mut s = (center - 0.75).max(c_start);
    let mut e = (center + 0.75).min(c_end);
    if e - s < 0.02 {
        s = c_start;
        e = c_end;
    }
    (s, e)
}

fn paint_vol_point_menu_items(
    ui: &mut egui::Ui,
    track: &AudioTrack,
    ctx: TrackMenuCtx,
    selected_vol_point: &mut Option<(AudioTrackId, AudioClipId, usize)>,
    out: &mut AudioMenuResult,
) {
    if track.locked {
        return;
    }
    let Some((cid, pt_idx)) = ctx.clicked_vol_point else { return };
    let Some(clip) = track.clips.iter().find(|c| c.id == cid) else { return };
    if pt_idx >= clip.volume_points.len() {
        return;
    }
    if ui.button("Delete Audio Point").clicked() {
        delete_volume_point_at(track.id, clip, pt_idx, selected_vol_point, out);
        ui.close();
    }
    if ui.button("Set Point to 0 dB").clicked() {
        let mut pts = clip.volume_points.clone();
        if let Some(pt) = pts.get_mut(pt_idx) {
            pt.gain = 1.0;
        }
        out.stop = true;
        out.actions.push((
            "animation.audio.setProps",
            json!({ "trackId": track.id.0, "clipId": clip.id.0, "volumePoints": volume_points_to_json(&pts) }),
        ));
        ui.close();
    }
    if ui.button("Mute Point (-inf dB)").clicked() {
        let mut pts = clip.volume_points.clone();
        if let Some(pt) = pts.get_mut(pt_idx) {
            pt.gain = 0.0;
        }
        out.stop = true;
        out.actions.push((
            "animation.audio.setProps",
            json!({ "trackId": track.id.0, "clipId": clip.id.0, "volumePoints": volume_points_to_json(&pts) }),
        ));
        ui.close();
    }
    ui.separator();
}

fn paint_quick_duck_menu_items(
    ui: &mut egui::Ui,
    track: &AudioTrack,
    clip: &AudioClip,
    ctx: TrackMenuCtx,
    quick_duck_ramp_sec: &mut f64,
    out: &mut AudioMenuResult,
) {
    if track.locked {
        return;
    }
    *quick_duck_ramp_sec = if quick_duck_ramp_sec.is_finite() {
        quick_duck_ramp_sec.clamp(0.02, 2.0)
    } else {
        DEFAULT_QUICK_DUCK_RAMP_SEC
    };
    let ramp = *quick_duck_ramp_sec;
    let (duck_start, duck_end) = compute_quick_duck_span(clip, ctx);
    let can_duck = duck_end - duck_start >= 0.02;
    if ui.add_enabled(can_duck, egui::Button::new("Quick Duck Here (-12 dB)")).clicked() {
        out.stop = true;
        out.actions.push((
            "animation.audio.insertDucking",
            json!({
                "trackId": track.id.0,
                "clipId": clip.id.0,
                "startSec": duck_start,
                "endSec": duck_end,
                "duckDb": -12.0,
                "rampSec": ramp,
            }),
        ));
        ui.close();
    }
    ui.menu_button("Quick Duck Preset", |ui| {
        ui.horizontal(|ui| {
            ui.label("Ramp:");
            for preset in [0.10_f64, 0.25, 0.50, 1.00] {
                let sel = (*quick_duck_ramp_sec - preset).abs() < 0.01;
                if ui.selectable_label(sel, format!("{preset:.2}s")).clicked() {
                    *quick_duck_ramp_sec = preset;
                }
            }
            ui.add(
                egui::DragValue::new(quick_duck_ramp_sec)
                    .range(0.02..=2.0)
                    .speed(0.02)
                    .fixed_decimals(2)
                    .suffix("s"),
            );
        });
        ui.separator();
        let cur_ramp = quick_duck_ramp_sec.clamp(0.02, 2.0);
        for (label, db) in [
            ("-6 dB (Light)", -6.0_f32),
            ("-12 dB (Dialogue)", -12.0_f32),
            ("-18 dB (Deep)", -18.0_f32),
            ("Mute (-inf dB)", -60.0_f32),
        ] {
            if ui.add_enabled(can_duck, egui::Button::new(label)).clicked() {
                out.stop = true;
                out.actions.push((
                    "animation.audio.insertDucking",
                    json!({
                        "trackId": track.id.0,
                        "clipId": clip.id.0,
                        "startSec": duck_start,
                        "endSec": duck_end,
                        "duckDb": db,
                        "rampSec": cur_ramp,
                    }),
                ));
                ui.close();
            }
        }
    });
    if (!clip.volume_points.is_empty() || (clip.gain - 1.0).abs() > 1e-4) && ui.button("Reset Volume Envelope").clicked() {
        out.stop = true;
        out.actions.push((
            "animation.audio.setProps",
            json!({ "trackId": track.id.0, "clipId": clip.id.0, "gain": 1.0, "volumePoints": [] }),
        ));
        ui.close();
    }
}

fn resolve_split_clips_for_menu(audio: &AudioTimeline, track: &AudioTrack, sel_clips: &[u64], playhead_sec: f64) -> Vec<u64> {
    let can_split = |c: &AudioClip| playhead_sec > c.timeline_start_sec + 0.005 && playhead_sec < c.timeline_end_sec() - 0.005;
    let mut from_sel: Vec<u64> = Vec::new();
    for tr in &audio.tracks {
        if tr.locked {
            continue;
        }
        for c in &tr.clips {
            if sel_clips.contains(&c.id.0) && can_split(c) {
                from_sel.push(c.id.0);
            }
        }
    }
    if !from_sel.is_empty() {
        return from_sel;
    }
    if track.locked {
        return Vec::new();
    }
    track.clips.iter().filter(|c| can_split(c)).map(|c| c.id.0).collect()
}

fn paint_clip_target_menu_items(
    ui: &mut egui::Ui,
    track: &AudioTrack,
    clip: Option<&AudioClip>,
    ctx: TrackMenuCtx,
    quick_duck_ramp_sec: &mut f64,
    out: &mut AudioMenuResult,
) {
    let Some(clip) = clip else { return };
    paint_quick_duck_menu_items(ui, track, clip, ctx, quick_duck_ramp_sec, out);
    if ui.button("Loop This Clip").clicked() {
        let start = ((clip.timeline_start_sec * ctx.fps_f).floor().max(0.0) as usize)
            .min(ctx.scene_len.saturating_sub(1));
        let end = ((clip.timeline_end_sec() * ctx.fps_f).ceil().max(0.0) as usize)
            .max(start + 1)
            .min(ctx.scene_len.max(1));
        out.actions.push(("timeline.setProps", json!({ "workStart": start, "workEnd": end })));
        ui.close();
    }
    if (clip.fade_in_sec > 1e-4 || clip.fade_out_sec > 1e-4) && !track.locked && ui.button("Reset Fades").clicked() {
        out.stop = true;
        out.actions.push(("animation.audio.setProps", json!({ "trackId": track.id.0, "clipId": clip.id.0, "fadeInSec": 0.0, "fadeOutSec": 0.0 })));
        ui.close();
    }
    if clip.timeline_start_sec.abs() > 1e-4 && !track.locked && ui.button("Reset Clip Start to 0.00s").clicked() {
        out.stop = true;
        out.actions.push(("animation.audio.setProps", json!({ "trackId": track.id.0, "clipId": clip.id.0, "startSec": 0.0 })));
        ui.close();
    }
}

fn paint_track_toggle_menu_items(ui: &mut egui::Ui, track: &AudioTrack, out: &mut AudioMenuResult) {
    if ui.add_enabled(!track.locked, egui::Button::new("Import Clip onto This Track...")).clicked() {
        out.stop = true;
        out.open_import_on_track = Some(track.id);
        ui.close();
    }
    if ui.button("Duplicate Track").clicked() {
        out.stop = true;
        out.actions.push(("animation.audio.duplicateTrack", json!({ "trackId": track.id.0 })));
        ui.close();
    }
    ui.separator();
    if ui.button(if track.mute { "Unmute Track" } else { "Mute Track" }).clicked() {
        out.stop = true;
        out.actions.push(("animation.audio.setProps", json!({ "trackId": track.id.0, "muted": !track.mute })));
        ui.close();
    }
    if ui.button(if track.solo { "Unsolo Track" } else { "Solo Track" }).clicked() {
        out.stop = true;
        out.actions.push(("animation.audio.setProps", json!({ "trackId": track.id.0, "solo": !track.solo })));
        ui.close();
    }
    if ui.button(if track.locked { "Unlock Track" } else { "Lock Track" }).clicked() {
        out.actions.push(("animation.audio.setProps", json!({ "trackId": track.id.0, "locked": !track.locked })));
        ui.close();
    }
    if ui.button(if track.waveform_visible { "Hide Waveform" } else { "Show Waveform" }).clicked() {
        out.actions.push(("animation.audio.setProps", json!({ "trackId": track.id.0, "waveformVisible": !track.waveform_visible })));
        ui.close();
    }
    ui.separator();
    if ui.button("Add Empty Track").clicked() {
        out.actions.push(("animation.audio.addTrack", json!({})));
        ui.close();
    }
    if ui.button("Remove Track").clicked() {
        out.stop = true;
        out.actions.push(("animation.audio.remove", json!({ "trackId": track.id.0 })));
        ui.close();
    }
}

#[allow(clippy::too_many_arguments)]
fn show_audio_track_context_menu(
    resp: &egui::Response,
    t: &Tokens,
    audio: &AudioTimeline,
    track: &AudioTrack,
    ctx: TrackMenuCtx,
    selection: &TimelineSelection,
    selected_vol_point: &mut Option<(AudioTrackId, AudioClipId, usize)>,
    quick_duck_ramp_sec: &mut f64,
    out: &mut AudioMenuResult,
) {
    let playhead_sec = ctx.cur as f64 / ctx.fps_f;
    let sel_clips: Vec<u64> = selection.selected_audio_clips().into_iter().map(|c| c.0).collect();
    let has_sel = !sel_clips.is_empty();
    let can_join = sel_clips.len() >= 2;
    let split_clips = resolve_split_clips_for_menu(audio, track, &sel_clips, playhead_sec);
    let can_split = !split_clips.is_empty() && !track.locked;
    let target_clip = track.clips.iter().find(|c| sel_clips.contains(&c.id.0)).or_else(|| track.clips.first());

    resp.context_menu(|ui| {
        ui.label(RichText::new(&track.name).strong().color(t.text));
        ui.separator();
        paint_vol_point_menu_items(ui, track, ctx, selected_vol_point, out);
        if ui.add_enabled(can_split, egui::Button::new("Split at Playhead (S)")).clicked() {
            out.stop = true;
            out.actions.push(("animation.audio.split", json!({ "clipIds": split_clips, "atSec": playhead_sec })));
            ui.close();
        }
        if ui.add_enabled(has_sel, egui::Button::new("Copy (Ctrl+C)")).clicked() {
            out.actions.push(("animation.audio.copy", json!({ "clipIds": sel_clips })));
            ui.close();
        }
        if ui.add_enabled(has_sel && !track.locked, egui::Button::new("Cut (Ctrl+X)")).clicked() {
            out.stop = true;
            out.actions.push(("animation.audio.cut", json!({ "clipIds": sel_clips })));
            ui.close();
        }
        if ui.add_enabled(ctx.has_clipboard, egui::Button::new("Paste at Playhead (Ctrl+V)")).clicked() {
            out.stop = true;
            out.actions.push(("animation.audio.paste", json!({ "atSec": playhead_sec, "targetTrackId": track.id.0 })));
            ui.close();
        }
        if ui.add_enabled(has_sel && !track.locked, egui::Button::new("Duplicate Clip(s)")).clicked() {
            out.stop = true;
            out.actions.push(("animation.audio.duplicate", json!({ "clipIds": sel_clips })));
            ui.close();
        }
        if ui.add_enabled(can_join && !track.locked, egui::Button::new("Join Selected Clips")).clicked() {
            out.stop = true;
            out.actions.push(("animation.audio.join", json!({ "clipIds": sel_clips })));
            ui.close();
        }
        ui.separator();
        if ui.add_enabled(has_sel && !track.locked, egui::Button::new("Delete (Leave Gap)")).clicked() {
            out.stop = true;
            out.actions.push(("animation.audio.deleteClips", json!({ "clipIds": sel_clips, "ripple": false })));
            ui.close();
        }
        if ui.add_enabled(has_sel && !track.locked, egui::Button::new("Ripple Delete (Close Gap)")).clicked() {
            out.stop = true;
            out.actions.push(("animation.audio.deleteClips", json!({ "clipIds": sel_clips, "ripple": true })));
            ui.close();
        }
        paint_clip_target_menu_items(ui, track, target_clip, ctx, quick_duck_ramp_sec, out);
        ui.separator();
        paint_track_toggle_menu_items(ui, track, out);
    });
}

/// Renders the optional Audio Slip Ribbon(s) in SingleRow mode directly below the frame strip.
#[allow(clippy::too_many_arguments)]
pub(crate) fn audio_slip_ribbon(
    ui: &mut egui::Ui,
    t: &Tokens,
    tl: &Timeline,
    audio: &AudioTimeline,
    p: f32,
    len: usize,
    vis_left: f32,
    vis_width: f32,
    content_x0: f32,
    total_w: f32,
    audio_ui: &mut AudioUiState<'_>,
    selection: &mut TimelineSelection,
    out: &mut AudioMenuResult,
) {
    let row_w = total_w.max(vis_width.max(60.0));
    let clip_w = vis_width.max(60.0);
    let cur = tl.current.min(len.saturating_sub(1));
    audio_ui.track_rects.clear();
    let mut lanes: Vec<(&AudioTrack, Rect)> = Vec::new();
    let mut union_rect: Option<Rect> = None;
    for track in &audio.tracks {
        if !track.visible {
            continue;
        }
        let (full_rect, _) = ui.allocate_exact_size(vec2(row_w, AUDIO_ROW_H), Sense::hover());
        let track_rect = Rect::from_min_size(pos2(vis_left, full_rect.top()), vec2(clip_w, AUDIO_ROW_H));
        audio_ui.track_rects.push((track.id, track_rect));
        lanes.push((track, track_rect));
        union_rect = Some(match union_rect {
            Some(r) => r.union(track_rect),
            None => track_rect,
        });
    }
    for (track, track_rect) in lanes {
        paint_audio_track_row(ui, t, tl, audio, track, track_rect, content_x0, p, len, cur, "single", audio_ui, selection, true, out);
        if track_rect.contains(pos2(content_x0 + (cur as f32 + 0.5) * p, track_rect.center().y)) {
            let ph_x = content_x0 + (cur as f32 + 0.5) * p;
            ui.painter()
                .with_clip_rect(track_rect)
                .line_segment([pos2(ph_x, track_rect.top()), pos2(ph_x, track_rect.bottom())], Stroke::new(1.5, playhead_color(t)));
        }
    }
    if let Some(bounds) = union_rect {
        let px_per_sec = f64::from(tl.fps.max(1e-3)) * f64::from(p);
        paint_audio_drag_overlay(ui.painter(), t, audio_ui, content_x0, px_per_sec, bounds);
    }
}

fn elide_marker_label(painter: &egui::Painter, label: &str, font: &egui::FontId, color: egui::Color32, max_w: f32) -> String {
    if max_w <= 14.0 || label.is_empty() {
        return String::new();
    }
    if let Some(elided) = crate::text::bidi_text::elide(label, |s| painter.layout_no_wrap(s.to_string(), font.clone(), color).size().x <= max_w) {
        return elided;
    }
    if painter.layout_no_wrap(label.to_string(), font.clone(), color).size().x <= max_w {
        return label.to_string();
    }
    let mut out = String::new();
    for ch in label.chars() {
        let mut cand = out.clone();
        cand.push(ch);
        cand.push('…');
        if painter.layout_no_wrap(cand, font.clone(), color).size().x > max_w {
            break;
        }
        out.push(ch);
    }
    if out.is_empty() { String::new() } else { format!("{out}…") }
}

fn marker_kind_str(kind: AudioMarkerKind) -> &'static str {
    match kind {
        AudioMarkerKind::Beat => "beat",
        AudioMarkerKind::Dialogue => "dialogue",
        AudioMarkerKind::Cue => "cue",
        AudioMarkerKind::Note => "note",
    }
}

fn marker_kind_label(kind: AudioMarkerKind) -> &'static str {
    match kind {
        AudioMarkerKind::Dialogue => "Dialogue",
        AudioMarkerKind::Beat => "Beat",
        AudioMarkerKind::Cue => "Cue",
        AudioMarkerKind::Note => "Note",
    }
}

/// Interactive audio/dialogue marker pin bar drawn on top of a timeline ruler or strip header.
/// Returns `true` when the pointer interacted with a marker pin so underlying ruler scrub skips.
#[allow(clippy::too_many_arguments)]
pub(crate) fn paint_ruler_markers(
    ui: &mut egui::Ui,
    t: &Tokens,
    audio: Option<&AudioTimeline>,
    ruler_rect: Rect,
    content_x0: f32,
    p: f32,
    first_vis: usize,
    last_vis: usize,
    id_salt: &str,
    out: &mut AudioMenuResult,
) -> bool {
    let Some(audio) = audio else { return false };
    if audio.markers.is_empty() {
        return false;
    }
    let mut visible: Vec<&AudioMarker> = audio.markers.iter().filter(|m| (first_vis..=last_vis).contains(&m.frame)).collect();
    visible.sort_by_key(|m| (m.frame, m.id.0));
    if visible.is_empty() {
        return false;
    }

    let clipped = ui.painter().with_clip_rect(ruler_rect);
    let font = egui::FontId::proportional(9.0);
    let mut hit_marker = false;

    for (idx, marker) in visible.iter().enumerate() {
        let mx = content_x0 + (marker.frame as f32 + 0.5) * p;
        let mc = egui::Color32::from_rgba_unmultiplied(marker.color[0], marker.color[1], marker.color[2], 245);
        let pin_top = ruler_rect.top() + 1.0;
        let pin_mid = (pin_top + 7.0).min(ruler_rect.bottom() - 2.0);
        clipped.line_segment([pos2(mx, pin_top), pos2(mx, ruler_rect.bottom())], Stroke::new(1.5, mc));
        clipped.add(egui::Shape::convex_polygon(
            vec![pos2(mx, pin_top), pos2(mx + 4.5, pin_mid * 0.5 + pin_top * 0.5), pos2(mx, pin_mid), pos2(mx - 4.5, pin_mid * 0.5 + pin_top * 0.5)],
            mc,
            Stroke::new(1.0, egui::Color32::from_black_alpha(120)),
        ));

        let next_mx = visible.get(idx + 1).map_or(ruler_rect.right(), |nm| content_x0 + (nm.frame as f32 + 0.5) * p);
        let avail_w = (next_mx - mx - 10.0).min(115.0);
        let shown = elide_marker_label(&clipped, &marker.label, &font, t.text, avail_w);
        let mut hit_w = 12.0;
        if !shown.is_empty() {
            let tw = clipped.layout_no_wrap(shown.clone(), font.clone(), t.text).size().x;
            let pill_w = tw + 6.0;
            let pill = Rect::from_min_size(pos2(mx + 4.0, pin_top), vec2(pill_w, 12.0));
            clipped.rect_filled(pill, egui::CornerRadius::from(2.0), mc.gamma_multiply(0.88));
            clipped.text(pill.center(), egui::Align2::CENTER_CENTER, shown, font.clone(), egui::Color32::WHITE);
            hit_w = (pill_w + 8.0).max(12.0);
        }

        let hit_rect = Rect::from_min_size(pos2(mx - 6.0, ruler_rect.top()), vec2(hit_w, ruler_rect.height().min(16.0)));
        let resp = ui.interact(hit_rect, ui.make_persistent_id(("tl-aud-marker", id_salt, marker.id.0)), Sense::click());
        let tip = if marker.note.is_empty() {
            format!("F{} [{}] {}\nClick: Jump | Double-click: Edit", marker.frame + 1, marker_kind_label(marker.kind), marker.label)
        } else {
            format!("F{} [{}] {}\n{}\nClick: Jump | Double-click: Edit", marker.frame + 1, marker_kind_label(marker.kind), marker.label, marker.note)
        };
        let resp = resp.on_hover_text(tip);
        resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, format!("Audio marker {}", marker.id.0)));
        if resp.double_clicked() {
            hit_marker = true;
            out.stop = true;
            out.open_marker_editor = Some(Some(marker.id.0));
        } else if resp.clicked() {
            hit_marker = true;
            out.stop = true;
            out.jump_to_frame = Some(marker.frame);
            out.actions.push(("timeline.setFrame", json!({ "frame": marker.frame })));
        } else if resp.secondary_clicked() {
            hit_marker = true;
        }
        resp.context_menu(|ui| {
            ui.label(RichText::new(format!("F{}: {}", marker.frame + 1, marker.label)).strong().color(t.text));
            ui.separator();
            if ui.button(tl!("Jump to Marker")).clicked() {
                out.stop = true;
                out.jump_to_frame = Some(marker.frame);
                out.actions.push(("timeline.setFrame", json!({ "frame": marker.frame })));
                ui.close();
            }
            if ui.button(tl!("Edit Marker...")).clicked() {
                out.stop = true;
                out.open_marker_editor = Some(Some(marker.id.0));
                ui.close();
            }
            if ui.button(tl!("Delete Marker")).clicked() {
                out.stop = true;
                out.actions.push(("animation.audio.deleteMarker", json!({ "markerId": marker.id.0 })));
                ui.close();
            }
        });
    }
    hit_marker
}

/// Active dialog/editor state for creating or editing an [`AudioMarker`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MarkerEditorState {
    pub marker_id: Option<u64>,
    pub frame: usize,
    pub label: String,
    pub note: String,
    pub color: [u8; 4],
    pub kind: AudioMarkerKind,
    pub focus_label: bool,
}

impl MarkerEditorState {
    pub fn for_new(frame: usize) -> Self {
        Self {
            marker_id: None,
            frame,
            label: String::new(),
            note: String::new(),
            color: AUDIO_COLOR_PRESETS[0],
            kind: AudioMarkerKind::Dialogue,
            focus_label: true,
        }
    }

    pub fn from_marker(m: &AudioMarker) -> Self {
        Self {
            marker_id: Some(m.id.0),
            frame: m.frame,
            label: m.label.clone(),
            note: m.note.clone(),
            color: m.color,
            kind: m.kind,
            focus_label: true,
        }
    }
}

/// Floating compact editor window for creating, editing, color-coding, and deleting [`AudioMarker`]s.
pub(crate) fn marker_editor_window(
    ctx: &egui::Context,
    t: &Tokens,
    editor: &mut Option<MarkerEditorState>,
    out: &mut AudioMenuResult,
) {
    let Some(state) = editor.as_mut() else { return };
    let title = if state.marker_id.is_some() { tl!("Edit Audio Marker") } else { tl!("Add Audio Marker") };
    let mut open = true;
    let mut save = false;
    let mut delete_id = None;
    let mut cancel = false;

    egui::Window::new(title)
        .id(egui::Id::unique("tl-audio-marker-editor"))
        .open(&mut open)
        .resizable(false)
        .collapsible(false)
        .default_width(270.0)
        .show(ctx, |ui| {
            ui.label(RichText::new(format!("Frame {}", state.frame + 1)).color(t.text_dim).monospace());
            ui.add_space(4.0);
            let lbl_title = ui.label(RichText::new(tl!("Label (Word / Hit / Beat)")).color(t.text_dim));
            let lbl_id = egui::Id::unique("tl-aud-marker-label");
            let lbl_resp = ui
                .add(egui::TextEdit::singleline(&mut state.label).id(lbl_id).desired_width(240.0))
                .labelled_by(lbl_title.id);
            if state.focus_label {
                lbl_resp.request_focus();
                state.focus_label = false;
            }
            let note_title = ui.label(RichText::new(tl!("Note")).color(t.text_dim));
            let note_resp = ui
                .add(egui::TextEdit::singleline(&mut state.note).desired_width(240.0))
                .labelled_by(note_title.id);

            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label(RichText::new(tl!("Type")).color(t.text_dim));
                for kind in [AudioMarkerKind::Dialogue, AudioMarkerKind::Beat, AudioMarkerKind::Cue, AudioMarkerKind::Note] {
                    if ui.selectable_label(state.kind == kind, marker_kind_label(kind)).clicked() {
                        state.kind = kind;
                    }
                }
            });
            ui.horizontal(|ui| {
                ui.label(RichText::new(tl!("Color")).color(t.text_dim));
                for (i, &rgba) in AUDIO_COLOR_PRESETS.iter().enumerate() {
                    let sw_col = egui::Color32::from_rgba_unmultiplied(rgba[0], rgba[1], rgba[2], rgba[3]);
                    let (r, sw_resp) = ui.allocate_exact_size(vec2(16.0, 16.0), Sense::click());
                    ui.painter().rect_filled(r, egui::CornerRadius::from(3.0), sw_col);
                    if state.color == rgba {
                        ui.painter().rect_stroke(r, egui::CornerRadius::from(3.0), Stroke::new(1.5, t.accent_text), StrokeKind::Inside);
                    }
                    sw_resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, format!("Marker color {i}")));
                    if sw_resp.clicked() {
                        state.color = rgba;
                    }
                }
            });

            if (lbl_resp.has_focus() || note_resp.has_focus()) && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                save = true;
            }
            if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                cancel = true;
            }
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                if crate::widgets::primary_button(ui, tl!("Save"), 80.0).clicked() {
                    save = true;
                }
                if let Some(mid) = state.marker_id
                    && crate::widgets::secondary_button(ui, tl!("Delete"), 70.0).clicked()
                {
                    delete_id = Some(mid);
                }
                if crate::widgets::secondary_button(ui, tl!("Cancel"), 70.0).clicked() {
                    cancel = true;
                }
            });
        });

    if let Some(mid) = delete_id {
        out.stop = true;
        out.actions.push(("animation.audio.deleteMarker", json!({ "markerId": mid })));
        *editor = None;
    } else if save {
        let trimmed_label = state.label.trim().to_string();
        let trimmed_note = state.note.trim().to_string();
        if let Some(mid) = state.marker_id {
            out.actions.push((
                "animation.audio.editMarker",
                json!({
                    "markerId": mid,
                    "frame": state.frame,
                    "label": trimmed_label,
                    "note": trimmed_note,
                    "color": state.color,
                    "kind": marker_kind_str(state.kind),
                }),
            ));
        } else {
            out.actions.push((
                "animation.audio.addMarker",
                json!({
                    "frame": state.frame,
                    "label": trimmed_label,
                    "note": trimmed_note,
                    "color": state.color,
                    "kind": marker_kind_str(state.kind),
                }),
            ));
        }
        *editor = None;
    } else if !open || cancel {
        *editor = None;
    }
}

#[derive(Clone, Copy)]
pub(crate) struct AudioToolbarOpts {
    pub in_frames: bool,
    pub slip_open: bool,
    pub scrub_enabled: bool,
    pub scrub_exact_frame: bool,
    pub scrub_mute_backward: bool,
    pub scrub_volume: f32,
    pub scrub_window_ms: f32,
}

pub(crate) fn audio_scrub_settings_ui(ui: &mut egui::Ui, t: &Tokens, opts: AudioToolbarOpts, out: &mut AudioMenuResult) {
    let mut scrub = opts.scrub_enabled;
    if ui.checkbox(&mut scrub, tl!("Scrub Audio")).changed() {
        out.set_scrub_enabled = Some(scrub);
    }
    ui.add_enabled_ui(scrub, |ui| {
        let mut exact = opts.scrub_exact_frame;
        if ui
            .checkbox(&mut exact, tl!("Exact 1-Frame Scrub"))
            .on_hover_text(tl!("Match scrub length to 1 timeline frame so adjacent clips never bleed early."))
            .changed()
        {
            out.set_scrub_exact_frame = Some(exact);
        }
        let mut mute_back = opts.scrub_mute_backward;
        if ui
            .checkbox(&mut mute_back, tl!("Mute Backward Drag"))
            .on_hover_text(tl!("Silence audio while dragging the playhead left; uncheck for clean backward slices."))
            .changed()
        {
            out.set_scrub_mute_backward = Some(mute_back);
        }
        let mut s_vol = (opts.scrub_volume * 100.0).round() as i32;
        ui.horizontal(|ui| {
            ui.label(RichText::new(tl!("Scrub Volume")).color(t.text_dim));
            if ui.add(egui::Slider::new(&mut s_vol, 0..=200).suffix("%")).changed() {
                out.set_scrub_volume = Some(s_vol.clamp(0, 200) as f32 / 100.0);
            }
        });
        ui.add_enabled_ui(!exact, |ui| {
            let mut s_win = opts.scrub_window_ms.round().clamp(MIN_SCRUB_WINDOW_MS, MAX_SCRUB_WINDOW_MS) as i32;
            ui.horizontal(|ui| {
                ui.label(RichText::new(tl!("Scrub Window")).color(t.text_dim));
                if ui.add(egui::Slider::new(&mut s_win, 20..=180).suffix(" ms")).changed() {
                    out.set_scrub_window_ms = Some(s_win.clamp(20, 180) as f32);
                }
            });
        });
    });
}

fn audio_loaded_dropdown_menu(
    ui: &mut egui::Ui,
    t: &Tokens,
    a: &AudioTimeline,
    opts: AudioToolbarOpts,
    out: &mut AudioMenuResult,
) {
    let sr = a.output_sample_rate();
    ui.label(
        RichText::new(format!("{} track(s) ({:.2}s, {} Hz)", a.tracks.len(), a.total_duration_seconds(), sr))
            .strong()
            .color(t.text),
    );
    ui.separator();
    audio_scrub_settings_ui(ui, t, opts, out);
    ui.separator();
    let mut wf = opts.in_frames;
    if ui.checkbox(&mut wf, tl!("Waveform Inside Frame Cells")).changed() {
        out.set_in_frames = Some(wf);
    }
    let mut slip = opts.slip_open;
    if ui.checkbox(&mut slip, tl!("Show Audio Slip Ribbon")).changed() {
        out.set_slip_open = Some(slip);
    }
    ui.separator();
    if ui.button(tl!("Add Audio Track...")).clicked() {
        out.stop = true;
        out.open_add_track_dialog = true;
        ui.close();
    }
    if ui.button(tl!("Add Empty Track")).clicked() {
        out.actions.push(("animation.audio.addTrack", json!({})));
        ui.close();
    }
    if ui.button(tl!("Replace Audio...")).clicked() {
        out.stop = true;
        out.open_import_dialog = true;
        ui.close();
    }
    if ui.button(tl!("Remove All Audio")).clicked() {
        out.stop = true;
        out.actions.push(("animation.audio.remove", json!({})));
        ui.close();
    }
}

/// Compact Timeline audio icon dropdown (`"audio-wave"` + `"chevron-down"`): shows import when empty
/// and global scrub/display/track management controls when audio is attached.
pub(crate) fn audio_toolbar_dropdown(
    ui: &mut egui::Ui,
    t: &Tokens,
    audio: Option<&AudioTimeline>,
    _tl: &Timeline,
    opts: AudioToolbarOpts,
    out: &mut AudioMenuResult,
) {
    let tip = match audio.filter(|a| !a.is_empty()) {
        Some(a) => {
            let sr = a.output_sample_rate();
            let start_s = a.primary_clip().map_or(0.0, |c| c.timeline_start_sec);
            format!("Audio: {} track(s) ({:.2}s @ {} Hz, start {:+.2}s)", a.tracks.len(), a.total_duration_seconds(), sr, start_s)
        }
        None => tl!("Audio Track: Import WAV/MP3/FLAC/OGG/M4A for timing & scrubbing").to_string(),
    };
    let resp = crate::timeline_ui::compact_dropdown_button(ui, t, "audio-wave", &tip, tl!("Timeline audio"));
    egui::Popup::menu(&resp).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside).show(|ui| {
        ui.set_min_width(255.0);
        if let Some(a) = audio.filter(|a| !a.is_empty()) {
            audio_loaded_dropdown_menu(ui, t, a, opts, out);
        } else {
            ui.weak(tl!("No audio loaded (0 timeline rows used)."));
            ui.separator();
            if ui.button(tl!("Import Audio (WAV/MP3/FLAC/OGG/M4A)...")).clicked() {
                out.stop = true;
                out.open_import_dialog = true;
                ui.close();
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use photocraft_doc::AudioAsset;

    use super::*;

    #[test]
    fn realtime_stream_respects_speed_mute_solo_loop_and_limiter() {
        let samples = vec![0.8f32; 9600]; // 0.2s @ 48kHz
        let mut tl = AudioTimeline::from_f32_samples("t1.wav", &samples, 48_000, 1).unwrap();
        let asset2 = Arc::new(
            AudioAsset::from_f32_mono(photocraft_doc::AudioAssetId::fresh(), "t2.wav", &vec![-0.4f32; 9600], 48_000)
                .unwrap(),
        );
        tl.add_asset_as_track(asset2, 0.0);

        let clock_pos = AtomicU64::new(0);
        let clock_state = AtomicU8::new(CLOCK_STATE_STOPPED);
        let mut st = AudioStreamState {
            audio: Some(Arc::new(PreparedAudioMix::from_timeline(&tl))),
            pending_retire: Vec::new(),
            mode: StreamMode::Play {
                pos_sec: 0.0,
                start_sec: 0.0,
                end_sec: 0.15,
                rate: 0.5,
                is_loop: false,
                wrapped_end: false,
                cur_env: 0.0,
            },
            prev_voices: Vec::new(),
            sample_rate: OUTPUT_SAMPLE_RATE_F64,
        };
        let mut buf = vec![0.0f32; 512 * 2];
        render_audio_block(&mut st, &clock_pos, &clock_state, &mut buf);
        assert_eq!(buf[0], 0.0);
        assert_eq!(buf[1], 0.0);
        assert!(buf[600].is_finite() && buf[600] > 0.05);
        let hw_pos = f64::from_bits(clock_pos.load(Ordering::Acquire));
        assert!((hw_pos - 512.0 * 0.5 / OUTPUT_SAMPLE_RATE_F64).abs() < 1e-5);
        assert_eq!(clock_state.load(Ordering::Acquire), CLOCK_STATE_RUNNING);

        // Solo track 2 isolates negative signal; muting it produces silence.
        let mut tl_solo = tl.clone();
        tl_solo.tracks[1].solo = true;
        st.audio = Some(Arc::new(PreparedAudioMix::from_timeline(&tl_solo)));
        st.mode = StreamMode::Play {
            pos_sec: 0.0,
            start_sec: 0.0,
            end_sec: 0.15,
            rate: 1.0,
            is_loop: false,
            wrapped_end: false,
            cur_env: 1.0,
        };
        render_audio_block(&mut st, &clock_pos, &clock_state, &mut buf);
        assert!(buf[600] < -0.1, "expected negative solo signal, got {}", buf[600]);

        tl_solo.tracks[1].mute = true;
        st.audio = Some(Arc::new(PreparedAudioMix::from_timeline(&tl_solo)));
        render_audio_block(&mut st, &clock_pos, &clock_state, &mut buf);
        assert!(buf.iter().all(|&s| s == 0.0));

        // -1 dB headroom + tanh soft limiter caps loud signals under 0.90.
        let mut tl_loud = AudioTimeline::from_f32_samples("loud.wav", &vec![1.0f32; 4800], 48_000, 1).unwrap();
        tl_loud.tracks[0].volume = 2.0;
        tl_loud.tracks[0].clips[0].gain = 2.0;
        st.audio = Some(Arc::new(PreparedAudioMix::from_timeline(&tl_loud)));
        st.mode = StreamMode::Play {
            pos_sec: 0.0,
            start_sec: 0.0,
            end_sec: 0.1,
            rate: 1.0,
            is_loop: false,
            wrapped_end: false,
            cur_env: 1.0,
        };
        render_audio_block(&mut st, &clock_pos, &clock_state, &mut buf);
        assert!(buf.iter().all(|&s| s.is_finite() && s.abs() < 0.90));

        // Loop wrap crossfades seamlessly; non-loop transitions to CLOCK_STATE_WRAPPED.
        st.audio = Some(Arc::new(PreparedAudioMix::from_timeline(&tl)));
        st.mode = StreamMode::Play {
            pos_sec: 0.095,
            start_sec: 0.0,
            end_sec: 0.10,
            rate: 1.0,
            is_loop: true,
            wrapped_end: false,
            cur_env: 1.0,
        };
        render_audio_block(&mut st, &clock_pos, &clock_state, &mut buf);
        assert_eq!(clock_state.load(Ordering::Acquire), CLOCK_STATE_RUNNING);
        assert!(!st.prev_voices.is_empty());
        if let StreamMode::Play { pos_sec, .. } = st.mode {
            assert!(pos_sec < 0.05);
        } else {
            panic!("expected Play mode after loop wrap");
        }

        st.mode = StreamMode::Play {
            pos_sec: 0.095,
            start_sec: 0.0,
            end_sec: 0.10,
            rate: 1.0,
            is_loop: false,
            wrapped_end: false,
            cur_env: 1.0,
        };
        render_audio_block(&mut st, &clock_pos, &clock_state, &mut buf);
        assert_eq!(clock_state.load(Ordering::Acquire), CLOCK_STATE_WRAPPED);
    }

    #[test]
    fn smart_scrub_forward_extends_and_backward_crossfades_click_free() {
        let samples = vec![0.6f32; 9600]; // 0.2s @ 48kHz
        let tl = AudioTimeline::from_f32_samples("voice.wav", &samples, 48_000, 1).unwrap();
        let clock_pos = AtomicU64::new(0);
        let clock_state = AtomicU8::new(CLOCK_STATE_STOPPED);
        let mut st = AudioStreamState {
            audio: Some(Arc::new(PreparedAudioMix::from_timeline(&tl))),
            ..Default::default()
        };

        // Start scrub at 0.0s and advance 400 samples past the 2 ms fade-in.
        st.apply_scrub(0.0, 0.10, None, 1.0, ScrubDir::Step, true);
        let mut buf = vec![0.0f32; 400 * 2];
        render_audio_block(&mut st, &clock_pos, &clock_state, &mut buf);
        assert_eq!(buf[0], 0.0);
        assert!(buf[700] > 0.1);
        assert!(st.prev_voices.is_empty());

        // Forward drag within 120 ms extends remaining_samples without cutting pos_sec.
        let expected_pos = 400.0 / OUTPUT_SAMPLE_RATE_F64;
        st.apply_scrub(0.04, 0.10, None, 1.0, ScrubDir::ForwardDrag, true);
        assert!(st.prev_voices.is_empty());
        if let StreamMode::Scrub { pos_sec, .. } = st.mode {
            assert!((pos_sec - expected_pos).abs() < 1e-6);
        } else {
            panic!("expected Scrub mode after forward extend");
        }

        // Backward drag with mute_backward_drag=false holds current slice while under min clean slice.
        st.apply_scrub(0.01, 0.10, None, 1.0, ScrubDir::BackwardDrag, false);
        assert!(st.prev_voices.is_empty());

        // Backward drag with mute_backward_drag=true fades smoothly to Idle.
        st.apply_scrub(0.01, 0.10, None, 1.0, ScrubDir::BackwardDrag, true);
        assert!(!st.prev_voices.is_empty());
        assert!(matches!(st.mode, StreamMode::Idle));

        // Step scrub immediately after backward fade-out starts cleanly and preserves prev_voices.
        st.apply_scrub(0.05, 0.10, None, 1.0, ScrubDir::Step, true);
        assert!(!st.prev_voices.is_empty());
        if let StreamMode::Scrub { pos_sec, cur_env, .. } = st.mode {
            assert!((pos_sec - 0.05).abs() < 1e-9);
            assert_eq!(cur_env, 0.0);
        } else {
            panic!("expected Scrub mode after step scrub");
        }

        // Render through full window + tail until Idle.
        let mut tail_buf = vec![0.0f32; 512 * 2];
        for _ in 0..20 {
            render_audio_block(&mut st, &clock_pos, &clock_state, &mut tail_buf);
            if matches!(st.mode, StreamMode::Idle) && st.prev_voices.is_empty() {
                break;
            }
        }
        assert!(matches!(st.mode, StreamMode::Idle));
        assert!(st.prev_voices.is_empty());
        assert_eq!(tail_buf[tail_buf.len() - 1], 0.0);
    }

    #[test]
    fn clip_gain_line_y_db_gain_roundtrip_and_zero_snap() {
        let top = 100.0_f32;
        let bot = 200.0_f32;
        let zero_y = top + 0.35 * (bot - top);

        assert!((gain_to_wave_y(2.0, top, bot) - top).abs() < 0.05);
        assert!((gain_to_wave_y(1.0, top, bot) - zero_y).abs() < 0.05);
        assert!((gain_to_wave_y(0.0, top, bot) - bot).abs() < 0.05);

        assert!((wave_y_to_gain(top, top, bot, true) - 2.0).abs() < 1e-4);
        assert!((wave_y_to_gain(zero_y, top, bot, true) - 1.0).abs() < 1e-4);
        assert!((wave_y_to_gain(bot, top, bot, true) - 0.0).abs() < 1e-4);

        let near_zero_y = zero_y - 1.5;
        assert_eq!(wave_y_to_gain(near_zero_y, top, bot, true), 1.0);
        assert!((wave_y_to_gain(near_zero_y, top, bot, false) - 1.0).abs() > 0.01);

        let g_neg6 = db_to_volume(-6.0);
        let y_neg6 = gain_to_wave_y(g_neg6, top, bot);
        assert!((wave_y_to_gain(y_neg6, top, bot, true) - g_neg6).abs() < 1e-3);
    }

    #[test]
    fn volume_envelope_hit_test_point_segment_and_live_mix_parity() {
        let track_rect = Rect::from_min_max(pos2(0.0, 0.0), pos2(500.0, 60.0));
        let clip_rect = Rect::from_min_max(pos2(20.0, 2.0), pos2(420.0, 58.0));
        let px_per_sec = 100.0_f64; // 4.0s clip across 400px
        let (wave_top, wave_bot) = clip_wave_bounds(clip_rect);
        let pts = vec![
            VolumePoint { time_sec: 1.0, gain: 1.0 },
            VolumePoint { time_sec: 1.5, gain: 0.25 },
            VolumePoint { time_sec: 2.5, gain: 0.25 },
            VolumePoint { time_sec: 3.0, gain: 1.0 },
        ];
        let pv = ClipPreview {
            start_sec: 0.2,
            source_offset_sec: 0.0,
            duration_sec: 4.0,
            fade_in_sec: 0.0,
            fade_out_sec: 0.0,
            gain: 1.0,
            volume_points: pts.clone(),
        };

        // 1. VolumePoint has priority over VolumeSegment and GainLine.
        let p1 = pos2(clip_rect.left() + 150.0, gain_to_wave_y(0.25, wave_top, wave_bot));
        assert_eq!(hit_test_clip_zone(track_rect, clip_rect, &pv, px_per_sec, p1 + vec2(2.0, -1.0)), ClipZone::VolumePoint(1));

        // 2. VolumeSegment hits between points (1, 2) away from endpoints.
        let seg_mid = pos2(clip_rect.left() + 200.0, gain_to_wave_y(0.25, wave_top, wave_bot));
        assert_eq!(hit_test_clip_zone(track_rect, clip_rect, &pv, px_per_sec, seg_mid + vec2(0.0, 2.0)), ClipZone::VolumeSegment(1));

        // 3. GainLine hits on leading flat span before pts[0].
        let lead_pos = pos2(clip_rect.left() + 50.0, gain_to_wave_y(1.0, wave_top, wave_bot));
        assert_eq!(hit_test_clip_zone(track_rect, clip_rect, &pv, px_per_sec, lead_pos), ClipZone::GainLine);

        // 4. Away from envelope falls back to Body.
        let body_pos = pos2(clip_rect.left() + 200.0, wave_top + 2.0);
        assert_eq!(hit_test_clip_zone(track_rect, clip_rect, &pv, px_per_sec, body_pos), ClipZone::Body);

        // 5. PreparedAudioMix::sample_stereo matches AudioClip::eval_gain_at across ducked envelope.
        let sr = 8_000u32;
        let samples = vec![0.5f32; (sr as usize) * 4]; // 4.0s constant 0.5 mono
        let mut tl = AudioTimeline::from_f32_samples("pad.wav", &samples, sr, 1).expect("tl");
        tl.tracks[0].clips[0].volume_points = pts;
        let mix = PreparedAudioMix::from_timeline(&tl);
        let clip = &tl.tracks[0].clips[0];
        let (pan_l, _) = stereo_pan_gains(tl.tracks[0].pan);
        let expected_base = (16_384.0_f32 / 32_768.0_f32) * pan_l;
        for &t_sec in &[0.5, 1.25, 2.0, 2.75, 3.5] {
            let (l, r) = mix.sample_stereo(t_sec);
            let expected = expected_base * clip.eval_gain_at(t_sec);
            assert!(
                (l - expected).abs() < 2e-3 && (r - expected).abs() < 2e-3,
                "live mix mismatch at t={t_sec}s: got ({l}, {r}), expected {expected}"
            );
        }
    }

    #[test]
    fn dragging_leading_and_trailing_flat_envelope_lines_adjusts_endpoint_gain_only() {
        let sr = 8_000u32;
        let tl = AudioTimeline::from_f32_samples("env.wav", &vec![0.5f32; (sr as usize) * 4], sr, 1).expect("tl");
        let wave_top = 10.0_f32;
        let wave_bot = 50.0_f32;
        let target_y = gain_to_wave_y(0.4, wave_top, wave_bot);

        // Leading flat extension drag (point_idx = 0, lock_time = true): shifts gain without changing time_sec or snap_x.
        let mut pts = vec![
            VolumePoint { time_sec: 1.0, gain: 1.0 },
            VolumePoint { time_sec: 2.5, gain: 0.75 },
        ];
        let mut snap_x = Some(123.0);
        update_volume_point_drag(
            &tl,
            0.0,
            10.0,
            0,
            100.0,
            pos2(25.0, target_y),
            false,
            0,
            true,
            None,
            0.0,
            4.0,
            wave_top,
            wave_bot,
            &mut pts,
            &mut snap_x,
        );
        assert_eq!(snap_x, None);
        assert!((pts[0].time_sec - 1.0).abs() < 1e-9, "locked leading point time_sec must remain 1.0");
        assert!((pts[0].gain - 0.4).abs() < 1e-3, "leading endpoint gain must track vertical drag");
        assert!((pts[1].time_sec - 2.5).abs() < 1e-9);
        assert!((pts[1].gain - 0.75).abs() < 1e-6);

        // Trailing flat extension drag (point_idx = last, lock_time = true): adjusts last endpoint gain only.
        let target_y_hi = gain_to_wave_y(1.5, wave_top, wave_bot);
        snap_x = Some(350.0);
        update_volume_point_drag(
            &tl,
            0.0,
            10.0,
            0,
            100.0,
            pos2(380.0, target_y_hi),
            false,
            1,
            true,
            None,
            0.0,
            4.0,
            wave_top,
            wave_bot,
            &mut pts,
            &mut snap_x,
        );
        assert_eq!(snap_x, None);
        assert!((pts[1].time_sec - 2.5).abs() < 1e-9, "locked trailing point time_sec must remain 2.5");
        assert!((pts[1].gain - 1.5).abs() < 1e-2, "trailing endpoint gain must track vertical drag");

        // Live right-trim preview clips volume points across the right boundary with interpolated gain.
        let clip = AudioClip {
            id: AudioClipId(42),
            duration_sec: 4.0,
            gain: 1.0,
            volume_points: vec![
                VolumePoint { time_sec: 1.0, gain: 1.0 },
                VolumePoint { time_sec: 3.0, gain: 0.2 },
            ],
            ..AudioClip::default()
        };
        let drag = AudioClipDrag::TrimRight {
            source: AudioPanelSource::Timeline,
            track_id: AudioTrackId(1),
            clip_id: AudioClipId(42),
            start_x: 400.0,
            orig_start: 0.0,
            orig_dur: 4.0,
            new_dur: 2.0,
            snap_x: None,
        };
        let pv = preview_for_clip(&clip, Some(&drag));
        let last = pv.volume_points.last().expect("clipped point");
        assert!((last.time_sec - 2.0).abs() < 1e-9);
        assert!((last.gain - 0.6).abs() < 1e-5);
    }

    #[test]
    fn volume_envelope_hit_priority_deadzone_shift_lock_and_track_height() {
        let sr = 8_000u32;
        let tl = AudioTimeline::from_f32_samples("env.wav", &vec![0.5f32; (sr as usize) * 4], sr, 1).expect("tl");
        let track_rect = Rect::from_min_max(pos2(0.0, 0.0), pos2(400.0, 60.0));
        let clip_rect = Rect::from_min_max(pos2(0.0, 2.0), pos2(400.0, 58.0));
        let px_per_sec = 100.0_f64;

        // 1) VolumePoint at clip edge 0.0s & +6 dB (gain=2.0) beats Playhead & TrimLeft/TrimRight and is hit-testable in upper half.
        let pv = ClipPreview {
            start_sec: 0.0,
            source_offset_sec: 0.0,
            duration_sec: 4.0,
            gain: 1.0,
            fade_in_sec: 0.0,
            fade_out_sec: 0.0,
            volume_points: vec![
                VolumePoint { time_sec: 0.0, gain: 2.0 },
                VolumePoint { time_sec: 4.0, gain: 1.0 },
            ],
        };
        let (wave_top, wave_bot) = clip_wave_bounds(clip_rect);
        let y_plus6 = gain_to_wave_y(2.0, wave_top, wave_bot);
        let edge_pt_pos = pos2(clip_rect.left() + 1.0, y_plus6);
        assert_eq!(
            hit_test_clip_zone(track_rect, clip_rect, &pv, px_per_sec, edge_pt_pos),
            ClipZone::VolumePoint(0),
            "VolumePoint at 0.0s / +6 dB must beat TrimLeft and upper title band"
        );
        let right_edge_pos = pos2(clip_rect.right() - 1.0, gain_to_wave_y(1.0, wave_top, wave_bot));
        assert_eq!(
            hit_test_clip_zone(track_rect, clip_rect, &pv, px_per_sec, right_edge_pos),
            ClipZone::VolumePoint(1),
            "VolumePoint at duration_sec must beat TrimRight"
        );
        let mut tr = tl.tracks[0].clone();
        tr.clips[0].volume_points = pv.volume_points.clone();
        assert!(
            pointer_hits_envelope(&tr, track_rect, 0.0, px_per_sec, edge_pt_pos),
            "Playhead must never intercept when pointer hits VolumePoint at 0.0s"
        );

        // 2) Sub-4px jitter does not cross deadzone; >=4px does.
        assert!(!exceeds_audio_drag_deadzone(pos2(10.0, 20.0), pos2(12.5, 22.0)));
        assert!(exceeds_audio_drag_deadzone(pos2(10.0, 20.0), pos2(15.0, 20.0)));

        // 3) Shift vertical lock preserves time_sec while adjusting gain vertically.
        let mut pts = vec![
            VolumePoint { time_sec: 1.0, gain: 1.0 },
            VolumePoint { time_sec: 3.0, gain: 1.0 },
        ];
        let mut snap_x = Some(100.0);
        let y_half = gain_to_wave_y(0.5, wave_top, wave_bot);
        update_volume_point_drag(
            &tl,
            0.0,
            10.0,
            0,
            px_per_sec,
            pos2(240.0, y_half),
            true,
            0,
            false,
            Some(1.0),
            0.0,
            4.0,
            wave_top,
            wave_bot,
            &mut pts,
            &mut snap_x,
        );
        assert!((pts[0].time_sec - 1.0).abs() < 1e-9, "Shift vertical lock must keep time_sec unchanged");
        assert!((pts[0].gain - 0.5).abs() < 1e-2, "Shift vertical lock must still adjust gain");

        // 4) Effective track height maps uncustomized 34.0 to 48.0 and respects custom 96.0.
        tr.height = 34.0;
        assert!((effective_audio_track_height(&tr, None, None) - 48.0).abs() < 1e-4);
        tr.height = 96.0;
        assert!((effective_audio_track_height(&tr, None, None) - 96.0).abs() < 1e-4);
    }
}
