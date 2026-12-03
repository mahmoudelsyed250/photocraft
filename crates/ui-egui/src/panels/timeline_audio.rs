//! On-demand interactive audio engine (`AudioPlayer`) and multi-track Timeline audio UI:
//! - In-Frame Waveform Overlay (renders peaks directly inside `exposure_strip` cells with 0 extra height)
//! - Two-row multi-track audio headers (Color, Rename, Mute, Solo, Lock, Waveform Show/Hide, dB Vol, Pan, Visual WF Gain, Add/Remove)
//! - Non-destructive clip gestures (Select, Move across tracks with 6px Snap & Ghosts, Trim L/R, Fade In/Out, Alt+Slip, Split, Join, Copy/Cut/Paste, Delete/Ripple Delete).

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};

use egui::{Rect, RichText, Sense, Stroke, StrokeKind, pos2, vec2};
use photocraft_doc::{
    AudioAsset, AudioClip, AudioClipId, AudioMarker, AudioMarkerKind, AudioTimeline, AudioTrack, AudioTrackId, Timeline,
};
use serde_json::{Value, json};
use web_time::{Duration, Instant};

use crate::theme::Tokens;
use crate::timeline_ui::{TimelineSelection, playhead_color};

/// Height of a frame-aligned Audio Waveform Track row.
pub(crate) const AUDIO_ROW_H: f32 = 48.0;
pub(crate) const AUDIO_DROP_ZONE_H: f32 = 26.0;
pub(crate) const DEFAULT_SCRUB_WINDOW_MS: f32 = 75.0;
pub(crate) const MIN_SCRUB_WINDOW_MS: f32 = 30.0;
pub(crate) const MAX_SCRUB_WINDOW_MS: f32 = 180.0;
pub(crate) const PLAYBACK_SPEEDS: [f32; 6] = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0];

const SCRUB_HANN_FADE_MS: f32 = 6.0;
const PLAY_HANN_FADE_MS: f32 = 4.0;
const LOOP_HANN_FADE_MS: f32 = 2.0;
const DRAG_SCRUB_CADENCE_MS: u64 = 55;
const DRAG_SCRUB_MIN_WIN_MS: f32 = 60.0;
const DRAG_SCRUB_MAX_WIN_MS: f32 = 75.0;
const AUDIO_STARTUP_LATENCY_COMP_SEC: f64 = 0.020;
const MAX_MIX_OUT_FRAMES: usize = 48_000 * 180;
const SNAP_THRESHOLD_PX: f32 = 6.0;
const MIN_CLIP_DUR_SEC: f64 = 0.01;
const EDGE_HIT_PX: f32 = 7.0;
const CORNER_HIT_W: f32 = 8.0;
const CORNER_HIT_H: f32 = 8.0;

const AUDIO_COLOR_PRESETS: [[u8; 4]; 8] = [
    [76, 154, 248, 255],
    [68, 198, 134, 255],
    [240, 168, 64, 255],
    [186, 114, 242, 255],
    [236, 98, 128, 255],
    [64, 200, 212, 255],
    [146, 206, 78, 255],
    [244, 124, 72, 255],
];

type AudioCacheKey = (u64, u32, u32, usize, usize);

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
    /// Background audio worker is preparing/opening the audio device for playback.
    Pending,
    /// Audio playback is active at `timeline_sec`; `wrapped_end` is true once a non-looping
    /// `play_from` slice reaches the work-area end and needs to transition into loop playback.
    Running { timeline_sec: f64, wrapped_end: bool },
    /// No active audio playback clock.
    Stopped,
}

#[derive(Clone, Debug, Default)]
struct AudioClockState {
    active_gen: u64,
    pending: bool,
    started_at: Option<Instant>,
    anchor_sec: f64,
    end_sec: f64,
    loop_start_sec: f64,
    loop_dur_sec: f64,
    is_loop: bool,
    speed: f64,
}

enum AudioCommand {
    Scrub {
        stop_gen: u64,
        audio: AudioTimeline,
        start_sec: f64,
        window_sec: f64,
        scrub_volume: f32,
    },
    PlayFrom {
        req_gen: u64,
        audio: AudioTimeline,
        start_sec: f64,
        dur_sec: f64,
        speed: f32,
    },
    PlayLoop {
        req_gen: u64,
        key: AudioCacheKey,
        audio: AudioTimeline,
        start_sec: f64,
        dur_sec: f64,
        speed: f32,
    },
    Stop {
        req_gen: u64,
    },
    Shutdown,
}

struct AudioWorkerShared {
    slot: Mutex<Option<AudioCommand>>,
    cv: Condvar,
    generation: AtomicU64,
    stop_or_play_gen: AtomicU64,
    clock: Mutex<AudioClockState>,
    instance_id: u64,
}

impl AudioWorkerShared {
    fn new(instance_id: u64) -> Self {
        Self {
            slot: Mutex::new(None),
            cv: Condvar::new(),
            generation: AtomicU64::new(0),
            stop_or_play_gen: AtomicU64::new(0),
            clock: Mutex::new(AudioClockState::default()),
            instance_id,
        }
    }

    fn next_gen(&self) -> u64 {
        self.generation.fetch_add(1, Ordering::AcqRel).saturating_add(1)
    }

    fn current_gen(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    fn next_stop_or_play_gen(&self) -> u64 {
        self.stop_or_play_gen.fetch_add(1, Ordering::AcqRel).saturating_add(1)
    }

    fn current_stop_or_play_gen(&self) -> u64 {
        self.stop_or_play_gen.load(Ordering::Acquire)
    }

    fn push(&self, cmd: AudioCommand) {
        let mut guard = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
        *guard = Some(cmd);
        self.cv.notify_one();
    }
}

fn stereo_pan_gains(pan: f32) -> (f32, f32) {
    let p = if pan.is_finite() { pan.clamp(-1.0, 1.0) } else { 0.0 };
    let angle = (p + 1.0) * 0.5 * std::f32::consts::FRAC_PI_2;
    (angle.cos(), angle.sin())
}

fn write_stereo_wav_header(out: &mut Vec<u8>, sample_rate: u32, data_bytes: u32) {
    let byte_rate = sample_rate.saturating_mul(4);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&36u32.saturating_add(data_bytes).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&4u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
}

fn audio_has_audible_overlap(audio: &AudioTimeline, start_sec: f64, end_sec: f64) -> bool {
    for track in &audio.tracks {
        if !audio.track_is_audible(track) {
            continue;
        }
        for clip in &track.clips {
            if clip.timeline_end_sec() > start_sec && clip.timeline_start_sec < end_sec && audio.assets.contains_key(&clip.asset_id) {
                return true;
            }
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn accumulate_resampled_clip(
    asset: &AudioAsset,
    clip: &AudioClip,
    track_vol: f32,
    pan_l: f32,
    pan_r: f32,
    start_sec: f64,
    timeline_dur_sec: f64,
    speed: f64,
    out_rate: f64,
    out_frames: usize,
    mix_l: &mut [f32],
    mix_r: &mut [f32],
) {
    let asset_dur = asset.duration_seconds();
    if asset_dur <= 0.0 || asset.frame_count() == 0 {
        return;
    }
    let ov_start = start_sec.max(clip.timeline_start_sec);
    let ov_end = (start_sec + timeline_dur_sec).min(clip.timeline_end_sec());
    if ov_end <= ov_start {
        return;
    }
    let i_start = (((ov_start - start_sec) / speed * out_rate).floor().max(0.0) as usize).min(out_frames);
    let i_end = (((ov_end - start_sec) / speed * out_rate).ceil().max(0.0) as usize).min(out_frames);
    let asset_rate = f64::from(asset.sample_rate.max(1));
    let clip_rate = f64::from(clip.playback_rate.clamp(0.25, 4.0));
    let clip_gain = clip.gain.clamp(0.0, 2.0) * track_vol;
    let src_off = clip.source_offset_sec.clamp(0.0, asset_dur);

    for i in i_start..i_end {
        let t = start_sec + (i as f64 / out_rate) * speed;
        let local_sec = t - clip.timeline_start_sec;
        if local_sec < 0.0 || local_sec >= clip.duration_sec {
            continue;
        }
        let src_sec = (src_off + local_sec * clip_rate).clamp(0.0, asset_dur);
        let (sl, sr) = asset.sample_interpolated_stereo(src_sec * asset_rate);
        let env = clip.fade_envelope(local_sec) as f32;
        let g = clip_gain * env;
        if let Some(slot_l) = mix_l.get_mut(i) {
            *slot_l += sl * g * pan_l;
        }
        if let Some(slot_r) = mix_r.get_mut(i) {
            *slot_r += sr * g * pan_r;
        }
    }
}

fn hann_micro_envelope(i: usize, out_frames: usize, fade_samples: usize) -> f32 {
    if fade_samples == 0 || out_frames == 0 {
        return 1.0;
    }
    let fi = if i < fade_samples {
        let phase = std::f32::consts::PI * (i as f32 / fade_samples as f32);
        0.5 * (1.0 - phase.cos())
    } else {
        1.0
    };
    let fo = if i >= out_frames - fade_samples {
        let rem = out_frames - 1 - i;
        let phase = std::f32::consts::PI * (rem as f32 / fade_samples as f32);
        0.5 * (1.0 - phase.cos())
    } else {
        1.0
    };
    fi.min(fo)
}

/// Mixes all audible tracks (`!mute`, or `solo` when any track is soloed) across
/// `[start_sec, start_sec + timeline_dur_sec)` at `speed` (`0.25..=2.0`) with clip gain, fades,
/// track volume/pan, `gain_mul`, and a smooth Hann micro-envelope (`hann_fade_ms`).
pub(crate) fn mix_stereo_wav_slice(
    audio: &AudioTimeline,
    start_sec: f64,
    timeline_dur_sec: f64,
    speed: f32,
    gain_mul: f32,
    hann_fade_ms: f32,
) -> Option<Vec<u8>> {
    if !start_sec.is_finite() || !timeline_dur_sec.is_finite() || timeline_dur_sec <= 0.0 {
        return None;
    }
    if !audio_has_audible_overlap(audio, start_sec, start_sec + timeline_dur_sec) {
        return None;
    }
    let out_sr = audio.output_sample_rate();
    let out_rate = f64::from(out_sr.max(1));
    let spd = if speed.is_finite() { f64::from(speed.clamp(0.25, 2.0)) } else { 1.0 };
    let wall_dur = (timeline_dur_sec / spd).max(0.005);
    let out_frames = ((wall_dur * out_rate).round() as usize).clamp(1, MAX_MIX_OUT_FRAMES);
    let data_bytes = u32::try_from(out_frames.checked_mul(4)?).ok()?;
    let fade_samples = if hann_fade_ms.is_finite() && hann_fade_ms > 0.0 {
        ((hann_fade_ms.clamp(0.0, 50.0) / 1000.0) * out_sr as f32).round() as usize
    } else {
        0
    }
    .min(out_frames / 2);

    let mut mix_l = vec![0.0f32; out_frames];
    let mut mix_r = vec![0.0f32; out_frames];
    for track in &audio.tracks {
        if !audio.track_is_audible(track) {
            continue;
        }
        let (pan_l, pan_r) = stereo_pan_gains(track.pan);
        let tr_vol = track.volume.clamp(0.0, 2.0);
        for clip in &track.clips {
            if clip.timeline_end_sec() <= start_sec || clip.timeline_start_sec >= start_sec + timeline_dur_sec {
                continue;
            }
            let Some(asset) = audio.assets.get(&clip.asset_id) else { continue };
            accumulate_resampled_clip(
                asset,
                clip,
                tr_vol,
                pan_l,
                pan_r,
                start_sec,
                timeline_dur_sec,
                spd,
                out_rate,
                out_frames,
                &mut mix_l,
                &mut mix_r,
            );
        }
    }

    let gain = if gain_mul.is_finite() { gain_mul.clamp(0.0, 2.0) } else { 1.0 };
    let mut out = Vec::with_capacity(44usize.saturating_add(data_bytes as usize));
    write_stereo_wav_header(&mut out, out_sr, data_bytes);
    for i in 0..out_frames {
        let env = hann_micro_envelope(i, out_frames, fade_samples) * gain;
        let l_q = (mix_l.get(i).copied().unwrap_or(0.0) * env * 32_767.0).round().clamp(-32_768.0, 32_767.0) as i16;
        let r_q = (mix_r.get(i).copied().unwrap_or(0.0) * env * 32_767.0).round().clamp(-32_768.0, 32_767.0) as i16;
        out.extend_from_slice(&l_q.to_le_bytes());
        out.extend_from_slice(&r_q.to_le_bytes());
    }
    Some(out)
}

/// Active drag state on an audio clip.
#[derive(Clone, Debug, PartialEq)]
pub enum AudioClipDrag {
    Move {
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
        track_id: AudioTrackId,
        clip_id: AudioClipId,
        start_x: f32,
        orig_start: f64,
        orig_dur: f64,
        new_dur: f64,
        snap_x: Option<f32>,
    },
    FadeIn {
        track_id: AudioTrackId,
        clip_id: AudioClipId,
        clip_x0: f32,
        clip_dur: f64,
        max_fade: f64,
        new_fade_in: f64,
    },
    FadeOut {
        track_id: AudioTrackId,
        clip_id: AudioClipId,
        clip_x1: f32,
        clip_dur: f64,
        max_fade: f64,
        new_fade_out: f64,
    },
    Slip {
        track_id: AudioTrackId,
        clip_id: AudioClipId,
        start_x: f32,
        orig_offset: f64,
        new_offset: f64,
    },
}

/// Ephemeral mutable UI bundle passed through timeline audio rows/headers.
pub(crate) struct AudioUiState<'a> {
    pub clip_drag: &'a mut Option<AudioClipDrag>,
    pub rename: &'a mut Option<(AudioTrackId, String)>,
    pub waveform_gain: &'a mut f32,
    pub track_rects: &'a mut Vec<(AudioTrackId, Rect)>,
    pub new_track_drop_rect: Option<Rect>,
    pub has_clipboard: bool,
}

#[cfg(not(target_arch = "wasm32"))]
struct AudioWorkerDiskState {
    instance_id: u64,
    ping_idx: usize,
    ping_paths: [PathBuf; 2],
    play_path: Option<PathBuf>,
    cached_loop: Option<(AudioCacheKey, PathBuf)>,
    seq: u64,
}

#[cfg(not(target_arch = "wasm32"))]
impl AudioWorkerDiskState {
    fn new(instance_id: u64) -> Self {
        let dir = std::env::temp_dir();
        let pid = std::process::id();
        Self {
            instance_id,
            ping_idx: 0,
            ping_paths: [
                dir.join(format!("photocraft_scrub_{pid}_{instance_id}_0.wav")),
                dir.join(format!("photocraft_scrub_{pid}_{instance_id}_1.wav")),
            ],
            play_path: None,
            cached_loop: None,
            seq: 0,
        }
    }

    fn cleanup(&mut self) {
        for p in &self.ping_paths {
            let _ = std::fs::remove_file(p);
        }
        if let Some(p) = self.play_path.take() {
            let _ = std::fs::remove_file(p);
        }
        if let Some((_, p)) = self.cached_loop.take() {
            let _ = std::fs::remove_file(p);
        }
    }
}

fn winmm_stop() {
    #[cfg(target_os = "windows")]
    {
        let _ = winsafe::PlaySound(winsafe::Snd::Stop);
    }
}

fn winmm_play_file(path: &std::path::Path, loops: bool) {
    #[cfg(target_os = "windows")]
    {
        let path_str = path.to_string_lossy().into_owned();
        let _ = winsafe::PlaySound(winsafe::Snd::FileAsync {
            path: &path_str,
            default: false,
            stop: true,
            sentry: false,
            loops,
        });
    }
    #[cfg(not(target_os = "windows"))]
    let _ = (path, loops);
}

#[cfg(not(target_arch = "wasm32"))]
#[allow(clippy::too_many_arguments)]
fn handle_worker_scrub(
    shared: &AudioWorkerShared,
    disk: &mut AudioWorkerDiskState,
    stop_gen: u64,
    audio: AudioTimeline,
    start_sec: f64,
    window_sec: f64,
    scrub_volume: f32,
) {
    if shared.current_stop_or_play_gen() != stop_gen {
        return;
    }
    if shared.slot.lock().unwrap_or_else(PoisonError::into_inner).is_some() {
        return;
    }
    let Some(wav) = mix_stereo_wav_slice(&audio, start_sec, window_sec, 1.0, scrub_volume, SCRUB_HANN_FADE_MS) else {
        if shared.current_stop_or_play_gen() == stop_gen {
            winmm_stop();
        }
        return;
    };
    if shared.current_stop_or_play_gen() != stop_gen {
        return;
    }
    #[cfg(target_os = "windows")]
    {
        let slot_idx = disk.ping_idx;
        disk.ping_idx ^= 1;
        let path = &disk.ping_paths[slot_idx];
        if std::fs::write(path, &wav).is_ok() && shared.current_stop_or_play_gen() == stop_gen {
            winmm_play_file(path, false);
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = (disk, wav);
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn mark_clock_started(shared: &AudioWorkerShared, req_gen: u64) {
    let mut clk = shared.clock.lock().unwrap_or_else(PoisonError::into_inner);
    if clk.active_gen == req_gen {
        clk.pending = false;
        clk.started_at = Some(Instant::now());
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn handle_worker_play_from(
    shared: &AudioWorkerShared,
    disk: &mut AudioWorkerDiskState,
    req_gen: u64,
    audio: AudioTimeline,
    start_sec: f64,
    dur_sec: f64,
    speed: f32,
) {
    let wav = mix_stereo_wav_slice(&audio, start_sec, dur_sec, speed, 1.0, PLAY_HANN_FADE_MS);
    if shared.current_gen() != req_gen {
        return;
    }
    if let Some(wav_bytes) = wav {
        #[cfg(target_os = "windows")]
        {
            disk.seq = disk.seq.saturating_add(1);
            let path = std::env::temp_dir().join(format!("photocraft_play_{}_{}_{}.wav", std::process::id(), disk.instance_id, disk.seq));
            if std::fs::write(&path, &wav_bytes).is_ok() && shared.current_gen() == req_gen {
                if let Some(old) = disk.play_path.replace(path.clone()) {
                    let _ = std::fs::remove_file(old);
                }
                winmm_play_file(&path, false);
            }
        }
        #[cfg(not(target_os = "windows"))]
        let _ = wav_bytes;
    } else {
        winmm_stop();
    }
    mark_clock_started(shared, req_gen);
}

#[cfg(not(target_arch = "wasm32"))]
#[allow(clippy::too_many_arguments)]
fn handle_worker_play_loop(
    shared: &AudioWorkerShared,
    disk: &mut AudioWorkerDiskState,
    req_gen: u64,
    key: AudioCacheKey,
    audio: AudioTimeline,
    start_sec: f64,
    dur_sec: f64,
    speed: f32,
) {
    if let Some((cached_key, cached_path)) = &disk.cached_loop
        && *cached_key == key
        && cached_path.exists()
    {
        if shared.current_gen() == req_gen {
            winmm_play_file(cached_path, true);
            mark_clock_started(shared, req_gen);
        }
        return;
    }
    let wav = mix_stereo_wav_slice(&audio, start_sec, dur_sec, speed, 1.0, LOOP_HANN_FADE_MS);
    if shared.current_gen() != req_gen {
        return;
    }
    if let Some(wav_bytes) = wav {
        #[cfg(target_os = "windows")]
        {
            disk.seq = disk.seq.saturating_add(1);
            let path = std::env::temp_dir().join(format!("photocraft_loop_{}_{}_{}.wav", std::process::id(), disk.instance_id, disk.seq));
            if std::fs::write(&path, &wav_bytes).is_ok() && shared.current_gen() == req_gen {
                if let Some((_, old)) = disk.cached_loop.replace((key, path.clone())) {
                    let _ = std::fs::remove_file(old);
                }
                winmm_play_file(&path, true);
            }
        }
        #[cfg(not(target_os = "windows"))]
        let _ = wav_bytes;
    } else {
        winmm_stop();
    }
    mark_clock_started(shared, req_gen);
}

#[cfg(not(target_arch = "wasm32"))]
fn spawn_audio_worker(shared: Arc<AudioWorkerShared>) {
    let instance_id = shared.instance_id;
    let _ = std::thread::Builder::new().name("pc-audio-worker".into()).spawn(move || {
        let mut disk = AudioWorkerDiskState::new(instance_id);
        loop {
            let cmd = {
                let mut guard = shared.slot.lock().unwrap_or_else(PoisonError::into_inner);
                while guard.is_none() {
                    guard = shared.cv.wait(guard).unwrap_or_else(PoisonError::into_inner);
                }
                guard.take()
            };
            match cmd {
                Some(AudioCommand::Shutdown) | None => break,
                Some(AudioCommand::Stop { req_gen }) => {
                    if shared.current_gen() == req_gen {
                        winmm_stop();
                    }
                }
                Some(AudioCommand::Scrub { stop_gen, audio, start_sec, window_sec, scrub_volume }) => {
                    handle_worker_scrub(&shared, &mut disk, stop_gen, audio, start_sec, window_sec, scrub_volume);
                }
                Some(AudioCommand::PlayFrom { req_gen, audio, start_sec, dur_sec, speed }) => {
                    handle_worker_play_from(&shared, &mut disk, req_gen, audio, start_sec, dur_sec, speed);
                }
                Some(AudioCommand::PlayLoop { req_gen, key, audio, start_sec, dur_sec, speed }) => {
                    handle_worker_play_loop(&shared, &mut disk, req_gen, key, audio, start_sec, dur_sec, speed);
                }
            }
        }
        winmm_stop();
        disk.cleanup();
    });
}

/// Desktop audio playback & scrubbing controller with a non-blocking `pc-audio-worker`
/// thread, ping-pong `FileAsync` scrubbing, review-speed resampling, and audio-master clock.
#[derive(Default)]
pub struct AudioPlayer {
    worker: Option<Arc<AudioWorkerShared>>,
    is_looping_key: Option<AudioCacheKey>,
    last_drag_scrub_at: Option<Instant>,
    has_played: bool,
}

impl Drop for AudioPlayer {
    fn drop(&mut self) {
        self.stop();
        if let Some(shared) = self.worker.take() {
            shared.next_stop_or_play_gen();
            shared.next_gen();
            shared.push(AudioCommand::Shutdown);
        } else if self.has_played {
            winmm_stop();
        }
    }
}

impl AudioPlayer {
    fn ensure_worker(&mut self) -> Arc<AudioWorkerShared> {
        if let Some(w) = &self.worker {
            return Arc::clone(w);
        }
        static NEXT_INSTANCE: AtomicU64 = AtomicU64::new(1);
        let shared = Arc::new(AudioWorkerShared::new(NEXT_INSTANCE.fetch_add(1, Ordering::Relaxed)));
        #[cfg(not(target_arch = "wasm32"))]
        spawn_audio_worker(Arc::clone(&shared));
        self.worker = Some(Arc::clone(&shared));
        shared
    }

    /// Plays `audio` aligned to `from_frame..end_frame` at review `speed` (`0.25..=2.0`).
    pub fn play_from(&mut self, audio: &AudioTimeline, tl: &Timeline, from_frame: usize, end_frame: usize, speed: f32) {
        self.is_looping_key = None;
        self.last_drag_scrub_at = None;
        self.has_played = true;
        let fps = f64::from(tl.fps.max(1e-3));
        let start_sec = from_frame as f64 / fps;
        let frames = end_frame.saturating_sub(from_frame).max(1);
        let dur_sec = frames as f64 / fps;
        let spd = if speed.is_finite() { speed.clamp(0.25, 2.0) } else { 1.0 };

        let shared = self.ensure_worker();
        shared.next_stop_or_play_gen();
        let req_gen = shared.next_gen();
        {
            let mut clk = shared.clock.lock().unwrap_or_else(PoisonError::into_inner);
            *clk = AudioClockState {
                active_gen: req_gen,
                pending: cfg!(not(target_arch = "wasm32")),
                started_at: cfg!(target_arch = "wasm32").then(Instant::now),
                anchor_sec: start_sec,
                end_sec: start_sec + dur_sec,
                loop_start_sec: start_sec,
                loop_dur_sec: dur_sec,
                is_loop: false,
                speed: f64::from(spd),
            };
        }
        shared.push(AudioCommand::PlayFrom {
            req_gen,
            audio: audio.clone(),
            start_sec,
            dur_sec,
            speed: spd,
        });
    }

    /// Plays and loops `audio` continuously across `start_frame..end_frame` at review `speed`.
    pub fn play_loop(&mut self, audio: &AudioTimeline, tl: &Timeline, start_frame: usize, end_frame: usize, speed: f32) {
        let spd = if speed.is_finite() { speed.clamp(0.25, 2.0) } else { 1.0 };
        let key: AudioCacheKey = (audio.identity_hash(), tl.fps.to_bits(), spd.to_bits(), start_frame, end_frame);
        if self.is_looping_key == Some(key) {
            return;
        }
        self.is_looping_key = Some(key);
        self.last_drag_scrub_at = None;
        self.has_played = true;
        let fps = f64::from(tl.fps.max(1e-3));
        let start_sec = start_frame as f64 / fps;
        let frames = end_frame.saturating_sub(start_frame).max(1);
        let dur_sec = frames as f64 / fps;

        let shared = self.ensure_worker();
        shared.next_stop_or_play_gen();
        let req_gen = shared.next_gen();
        {
            let mut clk = shared.clock.lock().unwrap_or_else(PoisonError::into_inner);
            *clk = AudioClockState {
                active_gen: req_gen,
                pending: cfg!(not(target_arch = "wasm32")),
                started_at: cfg!(target_arch = "wasm32").then(Instant::now),
                anchor_sec: start_sec,
                end_sec: start_sec + dur_sec,
                loop_start_sec: start_sec,
                loop_dur_sec: dur_sec,
                is_loop: true,
                speed: f64::from(spd),
            };
        }
        shared.push(AudioCommand::PlayLoop {
            req_gen,
            key,
            audio: audio.clone(),
            start_sec,
            dur_sec,
            speed: spd,
        });
    }

    /// Enqueues a periodic click-free Hann-windowed scrub slice for `frame` without UI-thread stalls.
    /// Returns `true` when a slice was dispatched, or `false` when dropped by the drag cadence limiter.
    pub fn play_scrub_frame(
        &mut self,
        audio: &AudioTimeline,
        tl: &Timeline,
        frame: usize,
        window_ms: f32,
        scrub_volume: f32,
        is_drag: bool,
    ) -> bool {
        if is_drag
            && self
                .last_drag_scrub_at
                .is_some_and(|prev| prev.elapsed() < Duration::from_millis(DRAG_SCRUB_CADENCE_MS))
        {
            return false;
        }
        self.last_drag_scrub_at = if is_drag { Some(Instant::now()) } else { None };
        self.is_looping_key = None;
        self.has_played = true;
        let fps = f64::from(tl.fps.max(1e-3));
        let start_sec = frame as f64 / fps;
        let base_ms = if window_ms.is_finite() { window_ms } else { DEFAULT_SCRUB_WINDOW_MS };
        let win_ms = if is_drag {
            base_ms.clamp(DRAG_SCRUB_MIN_WIN_MS, DRAG_SCRUB_MAX_WIN_MS)
        } else {
            base_ms.clamp(MIN_SCRUB_WINDOW_MS, MAX_SCRUB_WINDOW_MS)
        };
        let window_sec = f64::from(win_ms) / 1000.0;
        let vol = if scrub_volume.is_finite() { scrub_volume.clamp(0.0, 2.0) } else { 1.0 };

        let shared = self.ensure_worker();
        let stop_gen = shared.current_stop_or_play_gen();
        let _ = shared.next_gen();
        {
            let mut clk = shared.clock.lock().unwrap_or_else(PoisonError::into_inner);
            clk.active_gen = 0;
            clk.pending = false;
            clk.started_at = None;
        }
        shared.push(AudioCommand::Scrub {
            stop_gen,
            audio: audio.clone(),
            start_sec,
            window_sec,
            scrub_volume: vol,
        });
        true
    }

    /// Samples the authoritative audio-master timeline position in seconds.
    pub fn sample_clock(&self) -> PlaybackClockSample {
        let Some(shared) = &self.worker else {
            return PlaybackClockSample::Stopped;
        };
        let clk = shared.clock.lock().unwrap_or_else(PoisonError::into_inner);
        if clk.active_gen == 0 {
            return PlaybackClockSample::Stopped;
        }
        if clk.pending {
            return PlaybackClockSample::Pending;
        }
        let Some(started) = clk.started_at else {
            return PlaybackClockSample::Stopped;
        };
        let wall_elapsed = (started.elapsed().as_secs_f64() - AUDIO_STARTUP_LATENCY_COMP_SEC).max(0.0);
        let tl_elapsed = wall_elapsed * clk.speed;
        if clk.is_loop {
            let dur = clk.loop_dur_sec.max(1e-4);
            PlaybackClockSample::Running {
                timeline_sec: clk.loop_start_sec + (tl_elapsed % dur),
                wrapped_end: false,
            }
        } else {
            let t = clk.anchor_sec + tl_elapsed;
            if t >= clk.end_sec {
                PlaybackClockSample::Running { timeline_sec: clk.end_sec, wrapped_end: true }
            } else {
                PlaybackClockSample::Running { timeline_sec: t, wrapped_end: false }
            }
        }
    }

    /// Stops any active asynchronous audio playback without blocking the UI thread.
    pub fn stop(&mut self) {
        self.is_looping_key = None;
        self.last_drag_scrub_at = None;
        if let Some(shared) = &self.worker {
            shared.next_stop_or_play_gen();
            let req_gen = shared.next_gen();
            {
                let mut clk = shared.clock.lock().unwrap_or_else(PoisonError::into_inner);
                clk.active_gen = 0;
                clk.pending = false;
                clk.started_at = None;
            }
            shared.push(AudioCommand::Stop { req_gen });
        }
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
    pub set_scrub_volume: Option<f32>,
    pub set_scrub_window_ms: Option<f32>,
    pub open_marker_editor: Option<Option<u64>>,
    pub jump_to_frame: Option<usize>,
    pub move_clips_to_new_track: Option<Vec<(u64, f64)>>,
}

fn volume_to_db(vol: f32) -> f32 {
    if !vol.is_finite() || vol <= 0.001 {
        -60.0
    } else {
        (20.0 * vol.log10()).clamp(-60.0, 6.02)
    }
}

fn db_to_volume(db: f32) -> f32 {
    if !db.is_finite() || db <= -59.5 {
        0.0
    } else {
        10_f32.powf(db.clamp(-60.0, 6.02) / 20.0).clamp(0.0, 2.0)
    }
}

fn format_db(vol: f32) -> String {
    if !vol.is_finite() || vol <= 0.001 {
        "-inf".into()
    } else {
        let db = volume_to_db(vol);
        if db.abs() < 0.05 { "0dB".into() } else { format!("{db:+.1}dB") }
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
        let tip = format!("{} — Click to {}", track.name, if track.mute { "Unmute" } else { "Mute" });
        let m_resp = m_resp.on_hover_text(tip);
        m_resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, format!("Mute {}", track.name)));
        if m_resp.clicked() {
            out.stop = true;
            out.actions.push(("animation.audio.setProps", json!({ "trackId": track.id.0, "muted": !track.mute })));
        }
        return;
    }

    let top_row = Rect::from_min_max(row_rect.min, pos2(row_rect.right(), row_rect.top() + 24.0));
    let bot_row = Rect::from_min_max(pos2(row_rect.left(), row_rect.top() + 24.0), row_rect.max);
    paint_header_top_row(ui, t, top_row, track, audible, audio_ui.rename, out);
    paint_header_bottom_row(ui, t, bot_row, track, audio_ui, out);
}

fn paint_header_top_row(
    ui: &mut egui::Ui,
    t: &Tokens,
    top_row: Rect,
    track: &AudioTrack,
    audible: bool,
    rename: &mut Option<(AudioTrackId, String)>,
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
    if render_audio_inline_rename(ui, track, name_rect, rename, out) {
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
    let _ = name_resp.clone().on_hover_text(format!("{} — Double-click to rename", track.name));
    if name_resp.double_clicked() {
        *rename = Some((track.id, track.name.clone()));
        ui.ctx().memory_mut(|m| m.request_focus(egui::Id::unique(("tl-aud-rename", track.id.0))));
    }
}

fn render_audio_inline_rename(
    ui: &mut egui::Ui,
    track: &AudioTrack,
    name_rect: Rect,
    rename: &mut Option<(AudioTrackId, String)>,
    out: &mut AudioMenuResult,
) -> bool {
    let Some((rid, buf)) = rename else { return false };
    if *rid != track.id {
        return false;
    }
    let edit_id = egui::Id::unique(("tl-aud-rename", track.id.0));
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
    paint_track_menu_button(ui, t, menu_rect, track, audio_ui.rename, out);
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
    let _ = resp.on_hover_text(tl!("Track Volume (dB) — Drag horizontally, double-click for 0dB"));
}

fn paint_pan_drag_pill(ui: &mut egui::Ui, t: &Tokens, rect: Rect, track: &AudioTrack, out: &mut AudioMenuResult) {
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
    let _ = resp.on_hover_text(tl!("Stereo Pan — Drag L/R, double-click for Center"));
}

fn paint_wf_gain_pill(ui: &mut egui::Ui, t: &Tokens, rect: Rect, track_id: AudioTrackId, waveform_gain: &mut f32) {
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
    let _ = resp.on_hover_text(tl!("Visual Waveform Gain Display (visual only) — Drag or double-click to reset 1.0x"));
}

fn paint_track_add_button(ui: &mut egui::Ui, t: &Tokens, rect: Rect, track: &AudioTrack, out: &mut AudioMenuResult) {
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

fn paint_track_menu_button(
    ui: &mut egui::Ui,
    t: &Tokens,
    rect: Rect,
    track: &AudioTrack,
    rename: &mut Option<(AudioTrackId, String)>,
    out: &mut AudioMenuResult,
) {
    let resp = ui.interact(rect, ui.make_persistent_id(("tl-aud-menu", track.id.0)), Sense::click());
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
            *rename = Some((track.id, track.name.clone()));
            ctx.memory_mut(|m| m.request_focus(egui::Id::unique(("tl-aud-rename", track.id.0))));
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
fn paint_ms_toggle(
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
}

fn preview_for_clip(clip: &AudioClip, drag: Option<&AudioClipDrag>) -> ClipPreview {
    let mut pv = ClipPreview {
        start_sec: clip.timeline_start_sec,
        source_offset_sec: clip.source_offset_sec,
        duration_sec: clip.duration_sec,
        fade_in_sec: clip.fade_in_sec,
        fade_out_sec: clip.fade_out_sec,
    };
    match drag {
        Some(AudioClipDrag::TrimLeft { clip_id, new_start, new_offset, new_dur, .. }) if *clip_id == clip.id => {
            pv.start_sec = *new_start;
            pv.source_offset_sec = *new_offset;
            pv.duration_sec = *new_dur;
            pv.fade_in_sec = pv.fade_in_sec.min(pv.duration_sec);
            pv.fade_out_sec = pv.fade_out_sec.min((pv.duration_sec - pv.fade_in_sec).max(0.0));
        }
        Some(AudioClipDrag::TrimRight { clip_id, new_dur, .. }) if *clip_id == clip.id => {
            pv.duration_sec = *new_dur;
            pv.fade_out_sec = pv.fade_out_sec.min(pv.duration_sec);
            pv.fade_in_sec = pv.fade_in_sec.min((pv.duration_sec - pv.fade_out_sec).max(0.0));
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
    Body,
}

fn hit_test_clip_zone(clip_rect: Rect, pv: &ClipPreview, px_per_sec: f64, pos: egui::Pos2) -> ClipZone {
    let fi_x = clip_rect.left() + (pv.fade_in_sec * px_per_sec) as f32;
    let fo_x = clip_rect.right() - (pv.fade_out_sec * px_per_sec) as f32;
    if pos.y <= clip_rect.top() + CORNER_HIT_H {
        if (pos.x - fi_x).abs() <= CORNER_HIT_W || pos.x <= clip_rect.left() + CORNER_HIT_W {
            return ClipZone::FadeIn;
        }
        if (pos.x - fo_x).abs() <= CORNER_HIT_W || pos.x >= clip_rect.right() - CORNER_HIT_W {
            return ClipZone::FadeOut;
        }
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
    let grid_col = t.card_border.gamma_multiply(0.45);
    for f in first..=last {
        let x = content_x0 + f as f32 * p;
        clipped.line_segment([pos2(x, track_rect.top()), pos2(x, track_rect.bottom())], Stroke::new(1.0, grid_col));
    }
    if (first..=last).contains(&cur) {
        let cur_rect = Rect::from_min_size(pos2(content_x0 + cur as f32 * p, track_rect.top()), vec2(p, track_rect.height())).shrink2(vec2(0.5, 1.0));
        clipped.rect_filled(cur_rect, egui::CornerRadius::from(2.0), t.accent_soft);
    }

    let fps_f = f64::from(tl.fps.max(1e-3));
    let px_per_sec = fps_f * f64::from(p);
    let audible = audio.track_is_audible(track);
    let track_col = egui::Color32::from_rgba_unmultiplied(track.color[0], track.color[1], track.color[2], 235);
    let wave_col = if audible { track_col } else { t.text_dim };

    for clip in &track.clips {
        let Some(asset) = audio.assets.get(&clip.asset_id) else {
            continue;
        };
        let pv = preview_for_clip(clip, audio_ui.clip_drag.as_ref());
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

    handle_audio_track_interaction(ui, t, &resp, track, track_rect, audio, content_x0, p, len, cur, px_per_sec, audio_ui, selection, out);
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
    let scale = (track_volume.clamp(0.0, 2.0) * clip.gain.clamp(0.0, 2.0) * wf_gain.clamp(0.25, 4.0)).min(4.0);
    let col = wave_col.gamma_multiply(0.9);
    let preview_clip = AudioClip {
        timeline_start_sec: pv.start_sec,
        source_offset_sec: pv.source_offset_sec,
        duration_sec: pv.duration_sec,
        fade_in_sec: pv.fade_in_sec,
        fade_out_sec: pv.fade_out_sec,
        ..clip.clone()
    };
    let mut x = (clip_rect.left() / step_px).floor() * step_px;
    while x < clip_rect.right() {
        let t0 = (x - content_x0) as f64 / px_per_sec;
        let t1 = (x + step_px - content_x0) as f64 / px_per_sec;
        let local_mid = ((t0 + t1) * 0.5 - pv.start_sec).clamp(0.0, pv.duration_sec.max(1e-6));
        let env = preview_clip.fade_envelope(local_mid) as f32;
        let s0 = pv.source_offset_sec + (t0 - pv.start_sec) * rate;
        let s1 = pv.source_offset_sec + (t1 - pv.start_sec) * rate;
        let (lo, hi) = asset.min_max_for_time_range(s0, s1);
        let y_top = (mid_y - (hi * scale * env).clamp(-1.0, 1.0) * max_half).min(mid_y - 0.6);
        let y_bot = (mid_y - (lo * scale * env).clamp(-1.0, 1.0) * max_half).max(mid_y + 0.6);
        clipped.rect_filled(Rect::from_min_max(pos2(x, y_top), pos2(x + bar_w, y_bot)), egui::CornerRadius::ZERO, col);
        x += step_px;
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
    let Some(drag) = audio_ui.clip_drag.as_ref() else { return };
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
        AudioClipDrag::TrimLeft { snap_x, .. } | AudioClipDrag::TrimRight { snap_x, .. } => *snap_x,
        _ => None,
    };
    if let Some(sx) = snap_x {
        clipped.line_segment([pos2(sx, bounds_rect.top()), pos2(sx, bounds_rect.bottom())], Stroke::new(1.5, t.warning));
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
            let zone = hit_test_clip_zone(full_rect, &pv, px_per_sec, pos);
            return Some((clip, zone, full_rect, pv));
        }
    }
    None
}

fn update_hover_cursor(
    ui: &egui::Ui,
    track: &AudioTrack,
    track_rect: Rect,
    content_x0: f32,
    px_per_sec: f64,
    drag: Option<&AudioClipDrag>,
) {
    if track.locked {
        return;
    }
    let icon = match drag {
        Some(AudioClipDrag::Move { .. }) => Some(egui::CursorIcon::Grabbing),
        Some(AudioClipDrag::TrimLeft { .. } | AudioClipDrag::TrimRight { .. } | AudioClipDrag::FadeIn { .. } | AudioClipDrag::FadeOut { .. } | AudioClipDrag::Slip { .. }) => {
            Some(egui::CursorIcon::ResizeHorizontal)
        }
        None => ui.input(|i| i.pointer.hover_pos()).and_then(|pos| {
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
    px_per_sec: f64,
    len: usize,
    pos: egui::Pos2,
    audio_ui: &mut AudioUiState<'_>,
    selection: &mut TimelineSelection,
) {
    let Some((clip, zone, clip_rect, pv)) = find_clip_at_pos(track, track_rect, content_x0, px_per_sec, pos, None) else {
        return;
    };
    if !selection.contains_audio_clip(clip.id) {
        selection.select_audio_clip(clip.id, 0, len.saturating_sub(1));
    }
    let alt = ui.input(|i| i.modifiers.alt);
    *audio_ui.clip_drag = Some(match zone {
        ClipZone::FadeIn => AudioClipDrag::FadeIn {
            track_id: track.id,
            clip_id: clip.id,
            clip_x0: clip_rect.left(),
            clip_dur: clip.duration_sec,
            max_fade: (clip.duration_sec - clip.fade_out_sec).max(0.0),
            new_fade_in: clip.fade_in_sec,
        },
        ClipZone::FadeOut => AudioClipDrag::FadeOut {
            track_id: track.id,
            clip_id: clip.id,
            clip_x1: clip_rect.right(),
            clip_dur: clip.duration_sec,
            max_fade: (clip.duration_sec - clip.fade_in_sec).max(0.0),
            new_fade_out: clip.fade_out_sec,
        },
        ClipZone::TrimLeft => AudioClipDrag::TrimLeft {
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
            track_id: track.id,
            clip_id: clip.id,
            start_x: pos.x,
            orig_start: pv.start_sec,
            orig_dur: pv.duration_sec,
            new_dur: pv.duration_sec,
            snap_x: None,
        },
        ClipZone::Body if alt => AudioClipDrag::Slip {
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
    let Some(drag) = audio_ui.clip_drag.as_mut() else { return };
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
        AudioClipDrag::TrimRight { track_id, clip_id, start_x, orig_start, orig_dur, new_dur, snap_x } => {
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
        AudioClipDrag::Slip { track_id, clip_id, start_x, orig_offset, new_offset } => {
            let Some(clip) = audio.track_by_id(*track_id).and_then(|tr| tr.clips.iter().find(|c| c.id == *clip_id)) else {
                return;
            };
            let asset_dur = audio.assets.get(&clip.asset_id).map_or(0.0, |a| a.duration_seconds());
            let rate = f64::from(clip.playback_rate.clamp(0.25, 4.0));
            let max_off = (asset_dur - clip.duration_sec * rate).max(0.0);
            let d_src = -((pos.x - *start_x) as f64 / px_per_sec) * rate;
            *new_offset = (*orig_offset + d_src).clamp(0.0, max_off);
        }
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
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_clip_pointer_press(
    ui: &egui::Ui,
    track: &AudioTrack,
    track_rect: Rect,
    audio: &AudioTimeline,
    content_x0: f32,
    px_per_sec: f64,
    len: usize,
    pos: egui::Pos2,
    selection: &mut TimelineSelection,
) {
    let max_f = len.saturating_sub(1);
    let (ctrl, shift) = ui.input(|i| (i.modifiers.ctrl || i.modifiers.command, i.modifiers.shift));
    if let Some((clip, _, _, _)) = find_clip_at_pos(track, track_rect, content_x0, px_per_sec, pos, None) {
        if shift {
            let ordered = ordered_clip_ids(audio);
            selection.select_audio_clip_range(&ordered, clip.id, 0, max_f, ctrl);
        } else if ctrl {
            selection.toggle_audio_clip(clip.id, 0, max_f);
        } else if !selection.contains_audio_clip(clip.id) {
            selection.select_audio_clip(clip.id, 0, max_f);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_audio_track_interaction(
    ui: &egui::Ui,
    t: &Tokens,
    resp: &egui::Response,
    track: &AudioTrack,
    track_rect: Rect,
    audio: &AudioTimeline,
    content_x0: f32,
    p: f32,
    len: usize,
    cur: usize,
    px_per_sec: f64,
    audio_ui: &mut AudioUiState<'_>,
    selection: &mut TimelineSelection,
    out: &mut AudioMenuResult,
) {
    update_hover_cursor(ui, track, track_rect, content_x0, px_per_sec, audio_ui.clip_drag.as_ref());

    if ui.input(|i| i.pointer.primary_pressed())
        && resp.is_pointer_button_down_on()
        && let Some(pos) = resp.interact_pointer_pos().or_else(|| ui.input(|i| i.pointer.press_origin().or_else(|| i.pointer.interact_pos())))
    {
        handle_clip_pointer_press(ui, track, track_rect, audio, content_x0, px_per_sec, len, pos, selection);
    }

    if !track.locked {
        if resp.drag_started()
            && let Some(pos) = ui.input(|i| i.pointer.press_origin().or_else(|| i.pointer.interact_pos())).or_else(|| resp.interact_pointer_pos())
        {
            start_clip_drag(ui, track, track_rect, audio, content_x0, px_per_sec, len, pos, audio_ui, selection);
        }
        if resp.dragged()
            && let Some(pos) = resp.interact_pointer_pos().or_else(|| ui.input(|i| i.pointer.interact_pos().or_else(|| i.pointer.latest_pos())))
        {
            update_active_clip_drag(ui, audio, content_x0, p, cur, px_per_sec, pos, audio_ui);
        }
        if resp.drag_stopped() {
            if let Some(pos) = resp.interact_pointer_pos().or_else(|| ui.input(|i| i.pointer.interact_pos().or_else(|| i.pointer.latest_pos()))) {
                update_active_clip_drag(ui, audio, content_x0, p, cur, px_per_sec, pos, audio_ui);
            }
            if let Some(drag) = audio_ui.clip_drag.take() {
                commit_clip_drag(drag, audio_ui, out);
            }
        }
    }

    if resp.clicked()
        && let Some(pos) = resp.interact_pointer_pos().or_else(|| ui.input(|i| i.pointer.interact_pos()))
    {
        let (ctrl, shift) = ui.input(|i| (i.modifiers.ctrl || i.modifiers.command, i.modifiers.shift));
        if let Some((clip, _, _, _)) = find_clip_at_pos(track, track_rect, content_x0, px_per_sec, pos, None) {
            if !ctrl && !shift {
                selection.select_audio_clip(clip.id, 0, len.saturating_sub(1));
            }
        } else if !ctrl && !shift && audio_ui.clip_drag.is_none() {
            selection.clear();
        }
    }

    if resp.secondary_clicked()
        && let Some(pos) = resp.interact_pointer_pos().or_else(|| ui.input(|i| i.pointer.interact_pos()))
        && let Some((clip, _, _, _)) = find_clip_at_pos(track, track_rect, content_x0, px_per_sec, pos, None)
        && !selection.contains_audio_clip(clip.id)
    {
        selection.select_audio_clip(clip.id, 0, len.saturating_sub(1));
    }

    show_audio_track_context_menu(resp, t, audio, track, cur, px_per_sec / f64::from(p), audio_ui.has_clipboard, selection, out);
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

#[allow(clippy::too_many_arguments)]
fn show_audio_track_context_menu(
    resp: &egui::Response,
    t: &Tokens,
    audio: &AudioTimeline,
    track: &AudioTrack,
    cur: usize,
    fps_f: f64,
    has_clipboard: bool,
    selection: &TimelineSelection,
    out: &mut AudioMenuResult,
) {
    let playhead_sec = cur as f64 / fps_f;
    let sel_clips: Vec<u64> = selection.selected_audio_clips().into_iter().map(|c| c.0).collect();
    let has_sel = !sel_clips.is_empty();
    let can_join = sel_clips.len() >= 2;
    let split_clips = resolve_split_clips_for_menu(audio, track, &sel_clips, playhead_sec);
    let can_split = !split_clips.is_empty() && !track.locked;
    let target_clip = track.clips.iter().find(|c| sel_clips.contains(&c.id.0)).or_else(|| track.clips.first());

    resp.context_menu(|ui| {
        ui.label(RichText::new(&track.name).strong().color(t.text));
        ui.separator();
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
        if ui.add_enabled(has_clipboard, egui::Button::new("Paste at Playhead (Ctrl+V)")).clicked() {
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
        if let Some(clip) = target_clip {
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
        ui.separator();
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
    });
}

/// Renders the optional Audio Slip Ribbon(s) in SingleRow mode aligned to `scroll_x`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn audio_slip_ribbon(
    ui: &mut egui::Ui,
    t: &Tokens,
    tl: &Timeline,
    audio: &AudioTimeline,
    p: f32,
    len: usize,
    scroll_x: f32,
    audio_ui: &mut AudioUiState<'_>,
    selection: &mut TimelineSelection,
    out: &mut AudioMenuResult,
) {
    let width = ui.available_width().max(60.0);
    let cur = tl.current.min(len.saturating_sub(1));
    audio_ui.track_rects.clear();
    let mut lanes: Vec<(&AudioTrack, Rect)> = Vec::new();
    let mut union_rect: Option<Rect> = None;
    let mut first_x0 = 0.0f32;
    for track in &audio.tracks {
        if !track.visible {
            continue;
        }
        let (track_rect, _) = ui.allocate_exact_size(vec2(width, AUDIO_ROW_H), Sense::hover());
        audio_ui.track_rects.push((track.id, track_rect));
        lanes.push((track, track_rect));
        if union_rect.is_none() {
            first_x0 = track_rect.left() - scroll_x;
        }
        union_rect = Some(match union_rect {
            Some(r) => r.union(track_rect),
            None => track_rect,
        });
    }
    for (track, track_rect) in lanes {
        let content_x0 = track_rect.left() - scroll_x;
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
        paint_audio_drag_overlay(ui.painter(), t, audio_ui, first_x0, px_per_sec, bounds);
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

#[allow(clippy::too_many_arguments)]
fn audio_loaded_dropdown_menu(
    ui: &mut egui::Ui,
    t: &Tokens,
    a: &AudioTimeline,
    primary: &AudioTrack,
    in_frames: bool,
    slip_open: bool,
    scrub_enabled: bool,
    scrub_volume: f32,
    scrub_window_ms: f32,
    out: &mut AudioMenuResult,
) {
    let sr = a.output_sample_rate();
    ui.label(RichText::new(format!("{} ({:.2}s, {} Hz)", primary.name, a.total_duration_seconds(), sr)).strong().color(t.text));
    ui.separator();
    let mut muted = primary.mute;
    if ui.checkbox(&mut muted, tl!("Mute Audio")).changed() {
        out.stop = true;
        out.actions.push(("animation.audio.setProps", json!({ "trackId": primary.id.0, "muted": muted })));
    }
    let mut vol = (primary.volume * 100.0).round() as i32;
    ui.horizontal(|ui| {
        ui.label(RichText::new(tl!("Volume")).color(t.text_dim));
        if ui.add(egui::Slider::new(&mut vol, 0..=200).suffix("%")).drag_stopped() {
            out.actions.push(("animation.audio.setProps", json!({ "trackId": primary.id.0, "volume": vol.clamp(0, 200) as f32 / 100.0 })));
        }
    });
    ui.separator();
    let mut wf = in_frames;
    if ui.checkbox(&mut wf, tl!("Waveform Inside Frame Cells")).changed() {
        out.set_in_frames = Some(wf);
    }
    let mut slip = slip_open;
    if ui.checkbox(&mut slip, tl!("Show Audio Slip Ribbon")).changed() {
        out.set_slip_open = Some(slip);
    }
    let mut scrub = scrub_enabled;
    if ui.checkbox(&mut scrub, tl!("Scrub Audio")).changed() {
        out.set_scrub_enabled = Some(scrub);
    }
    ui.add_enabled_ui(scrub, |ui| {
        let mut s_vol = (scrub_volume * 100.0).round() as i32;
        ui.horizontal(|ui| {
            ui.label(RichText::new(tl!("Scrub Volume")).color(t.text_dim));
            if ui.add(egui::Slider::new(&mut s_vol, 0..=200).suffix("%")).changed() {
                out.set_scrub_volume = Some(s_vol.clamp(0, 200) as f32 / 100.0);
            }
        });
        let mut s_win = scrub_window_ms.round().clamp(MIN_SCRUB_WINDOW_MS, MAX_SCRUB_WINDOW_MS) as i32;
        ui.horizontal(|ui| {
            ui.label(RichText::new(tl!("Scrub Window")).color(t.text_dim));
            if ui.add(egui::Slider::new(&mut s_win, 30..=180).suffix(" ms")).changed() {
                out.set_scrub_window_ms = Some(s_win.clamp(30, 180) as f32);
            }
        });
    });
    if let Some(clip) = primary.clips.first()
        && clip.timeline_start_sec.abs() > 1e-4
        && ui.button(tl!("Reset Audio Start to 0s")).clicked()
    {
        out.stop = true;
        out.actions.push(("animation.audio.setProps", json!({ "trackId": primary.id.0, "clipId": clip.id.0, "startSec": 0.0 })));
        ui.close();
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
    if ui.button(tl!("Remove Audio")).clicked() {
        out.stop = true;
        out.actions.push(("animation.audio.remove", json!({})));
        ui.close();
    }
}

/// Compact Timeline audio icon dropdown (`"audio-wave"` + `"chevron-down"`): shows import when empty
/// and multi-track/volume/mute/solo/slip/scrub controls when audio is attached.
#[allow(clippy::too_many_arguments)]
pub(crate) fn audio_toolbar_dropdown(
    ui: &mut egui::Ui,
    t: &Tokens,
    audio: Option<&AudioTimeline>,
    _tl: &Timeline,
    in_frames: bool,
    slip_open: bool,
    scrub_enabled: bool,
    scrub_volume: f32,
    scrub_window_ms: f32,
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
        if let Some(a) = audio.filter(|a| !a.is_empty())
            && let Some(primary) = a.primary_track()
        {
            audio_loaded_dropdown_menu(
                ui,
                t,
                a,
                primary,
                in_frames,
                slip_open,
                scrub_enabled,
                scrub_volume,
                scrub_window_ms,
                out,
            );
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
    use super::*;

    #[test]
    fn mix_stereo_wav_slice_respects_hann_envelope_speed_and_mute_solo() {
        let samples = vec![0.8f32; 4800]; // 0.1s @ 48kHz
        let mut tl = AudioTimeline::from_f32_samples("t1.wav", &samples, 48_000, 1).unwrap();
        let asset2 = Arc::new(AudioAsset::from_f32_mono(photocraft_doc::AudioAssetId::fresh(), "t2.wav", &vec![-0.4f32; 4800], 48_000).unwrap());
        tl.add_asset_as_track(asset2, 0.0);

        // Speed 0.5x doubles output frame count for same timeline slice.
        let wav_half = mix_stereo_wav_slice(&tl, 0.0, 0.075, 0.5, 1.0, 6.0).expect("wav 0.5x");
        let pcm_half = &wav_half[44..];
        assert_eq!(pcm_half.len(), 7200 * 4);
        assert_eq!(i16::from_le_bytes([pcm_half[0], pcm_half[1]]), 0);
        assert_eq!(i16::from_le_bytes([pcm_half[pcm_half.len() - 4], pcm_half[pcm_half.len() - 3]]), 0);

        // Solo track 2 isolates negative signal, mute silences it.
        tl.tracks[1].solo = true;
        let wav_solo = mix_stereo_wav_slice(&tl, 0.0, 0.05, 1.0, 1.0, 6.0).expect("solo");
        let mid_l = i16::from_le_bytes([wav_solo[44 + 1200 * 4], wav_solo[44 + 1200 * 4 + 1]]);
        assert!(mid_l < -10_000, "expected negative solo track sample, got {mid_l}");
        tl.tracks[1].mute = true;
        assert!(mix_stereo_wav_slice(&tl, 0.0, 0.05, 1.0, 1.0, 6.0).is_none());
    }
}
