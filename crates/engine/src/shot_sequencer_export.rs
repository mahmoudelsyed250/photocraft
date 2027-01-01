//! Shot Sequencer audio assembly, incremental full-res frame caching, and FFmpeg video export
//! (`FullFilm` + `BatchShots`) reusing the Playblast H.264 NV12 / Burn-In / WAV mixdown pipeline.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use photocraft_codecs::{ChannelLayout, DecodeOptions, EncodeOptions, Format, Image, PngCompression, SampleType as CodecSample};
use photocraft_compose::Buffer;
use photocraft_doc::{
    AudioAsset, AudioAssetId, AudioClip, AudioClipId, AudioTimeline, AudioTrack, AudioTrackId, FadeCurve,
};
use serde::{Deserialize, Serialize};

use crate::jobs::JobCtx;
use crate::playblast_cmds::{
    BurnInConfig, BurnInFrameMeta, BurnInPlacement, BurnInSize, BurnInSlot, PlayblastVideoPreset,
    VideoEncoderChoice, burn_in_output_dimensions, stamp_rgba8,
};
use crate::shot_sequencer::{
    MAX_TRANSITION_FRAMES, MasterAudioSpec, SequenceFrameEval, ShotClip, ShotFileFingerprint,
    ShotOutputSpan, ShotSequenceProject, ShotTransition, atomic_write_bytes, blend_transition_rgba8,
    compute_shot_spans, evaluate_sequence_frame, format_timecode, load_shot_audio_from_pcraft,
    map_local_out_to_source, shot_total_out_frames, stat_shot_file, total_output_frames,
};
use crate::{EngineError, Result};

/// Maximum accepted Master Audio file size (256 MiB).
pub const MAX_MASTER_AUDIO_BYTES: u64 = 256 * 1024 * 1024;
const EXPORT_FRAME_LRU_CAP: usize = 4;
const STAMP_CACHE_CAP: usize = 128;

/// Export target mode for Shot Sequencer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SequenceExportMode {
    #[default]
    FullFilm,
    BatchShots,
}

impl SequenceExportMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::FullFilm => "Export Full Film",
            Self::BatchShots => "Batch Export Shots",
        }
    }
}

/// Output video container format for Shot Sequencer H.264 exports.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SequenceVideoFormat {
    #[default]
    Mp4,
    Mov,
}

impl SequenceVideoFormat {
    pub fn ext(self) -> &'static str {
        match self {
            Self::Mp4 => "mp4",
            Self::Mov => "mov",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Mp4 => "MP4 (H.264)",
            Self::Mov => "MOV (H.264)",
        }
    }
}

/// User configuration for exporting a [`ShotSequenceProject`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SequenceExportConfig {
    pub mode: SequenceExportMode,
    pub format: SequenceVideoFormat,
    pub video_preset: PlayblastVideoPreset,
    pub encoder: VideoEncoderChoice,
    pub burn_in_enabled: bool,
    pub burn_in_placement: BurnInPlacement,
    pub burn_in_note: String,
    pub configured_ffmpeg: String,
    pub out_path: PathBuf,
}

impl Default for SequenceExportConfig {
    fn default() -> Self {
        Self {
            mode: SequenceExportMode::FullFilm,
            format: SequenceVideoFormat::Mp4,
            video_preset: PlayblastVideoPreset::Balanced,
            encoder: VideoEncoderChoice::Auto,
            burn_in_enabled: false,
            burn_in_placement: BurnInPlacement::OutsideFrame,
            burn_in_note: String::new(),
            configured_ffmpeg: String::new(),
            out_path: PathBuf::new(),
        }
    }
}

/// Live export progress update reported to the Shot Sequencer UI.
#[derive(Clone, Debug, PartialEq)]
pub struct SequenceExportProgress {
    pub fraction: f32,
    pub stage: String,
}

/// Summary returned after completing a sequence export.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SequenceExportResult {
    pub outputs: Vec<PathBuf>,
    pub total_frames: usize,
    pub shots_rendered: usize,
    pub shots_reused_from_cache: usize,
    pub has_audio: bool,
}

/// Cached per-shot full-res frame directory map returned by [`ensure_sequence_shot_caches`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ShotCachePreparation {
    pub shot_dirs: HashMap<usize, PathBuf>,
    pub shots_rendered: usize,
    pub shots_reused_from_cache: usize,
}

// ---------- Master Audio Decoder & Composite Sequence Audio Assembler ----------

/// Decodes a master audio file (`.wav`, `.mp3`, `.ogg`, `.flac`) within [`MAX_MASTER_AUDIO_BYTES`]
/// into an [`AudioAsset`] with an automatically built waveform [`photocraft_doc::PeakPyramid`].
pub fn decode_master_audio_file(path: &Path) -> Result<Arc<AudioAsset>> {
    let bytes = crate::allocation::read_file_within(path, MAX_MASTER_AUDIO_BYTES)
        .map_err(|e| EngineError::Other(format!("could not read master audio `{}`: {e}", path.display())))?;
    let hint_ext = path.extension().and_then(|e| e.to_str());
    let decoded = photocraft_io::wav::decode_audio_owned_with_cancel(bytes, hint_ext, || false)
        .map_err(|e| EngineError::Other(format!("could not decode master audio `{}`: {e}", path.display())))?;
    let display_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("master_audio.wav")
        .to_string();
    let asset = AudioAsset::from_pcm_i16(
        AudioAssetId::fresh(),
        display_name,
        decoded.sample_rate,
        decoded.channels,
        Arc::new(decoded.samples),
    )
    .map_err(EngineError::Other)?;
    Ok(Arc::new(asset))
}

fn append_master_audio_track(out: &mut AudioTimeline, master: &MasterAudioSpec, asset: &Arc<AudioAsset>) {
    if master.muted || !master.gain.is_finite() || master.gain <= 0.0 {
        return;
    }
    let asset_dur = asset.duration_seconds();
    if asset_dur <= 0.0 || asset.frame_count() == 0 {
        return;
    }
    let offset = if master.offset_sec.is_finite() { master.offset_sec } else { 0.0 };
    let (timeline_start_sec, source_offset_sec, duration_sec) = if offset < 0.0 {
        let src_off = (-offset).min(asset_dur);
        (0.0, src_off, (asset_dur - src_off).max(0.0))
    } else {
        (offset, 0.0, asset_dur)
    };
    if duration_sec <= 1e-6 {
        return;
    }
    let asset_id = AudioAssetId(out.alloc_id());
    out.assets.insert(asset_id, Arc::clone(asset));

    let track_id = AudioTrackId(out.alloc_id());
    let clip_id = AudioClipId(out.alloc_id());
    let mut clip = AudioClip {
        id: clip_id,
        asset_id,
        timeline_start_sec,
        source_offset_sec,
        duration_sec,
        gain: master.gain.clamp(0.0, 2.0),
        ..AudioClip::default()
    };
    clip.sanitize(asset_dur);
    out.tracks.push(AudioTrack {
        id: track_id,
        name: "Master Audio".into(),
        volume: 1.0,
        clips: vec![clip],
        ..AudioTrack::default()
    });
}

fn fade_transition_frames(tr: ShotTransition) -> usize {
    match tr {
        ShotTransition::FadeToBlack { frames } | ShotTransition::FadeToWhite { frames } => {
            frames.min(MAX_TRANSITION_FRAMES)
        }
        ShotTransition::Cut | ShotTransition::CrossDissolve { .. } => 0,
    }
}

fn transition_audio_fades(
    project: &ShotSequenceProject,
    spans: &[ShotOutputSpan],
    span_pos: usize,
    out_fps: f32,
) -> (f64, f64) {
    let fps = f64::from(out_fps.clamp(1.0, 120.0));
    let span = spans[span_pos];
    let len = span.end_out.saturating_sub(span.start_out);
    let mut fade_in = span.overlap_in as f64 / fps;
    let mut fade_out = span.overlap_out as f64 / fps;

    if let Some(shot) = project.shots.get(span.shot_idx) {
        let d = fade_transition_frames(shot.transition_out);
        if d > 0 {
            let out_half = (d / 2).min(len);
            fade_out = fade_out.max(out_half as f64 / fps);
        }
    }
    if span_pos > 0
        && let Some(prev_shot) = project.shots.get(spans[span_pos - 1].shot_idx)
    {
        let d = fade_transition_frames(prev_shot.transition_out);
        if d > 0 {
            let in_half = d.saturating_sub(d / 2).min(len);
            fade_in = fade_in.max(in_half as f64 / fps);
        }
    }
    (fade_in, fade_out)
}

#[derive(Clone, Copy)]
struct ShotAudioWindow {
    src_start: f64,
    src_end: f64,
    out_start: f64,
    span_end: f64,
    tr_fade_in: f64,
    tr_fade_out: f64,
}

fn slice_clip_for_shot(
    out: &mut AudioTimeline,
    clip: &AudioClip,
    mapped_asset_id: AudioAssetId,
    asset_dur: f64,
    win: ShotAudioWindow,
) -> Option<AudioClip> {
    let clip_start = clip.timeline_start_sec;
    let clip_end = clip.timeline_end_sec();
    let ov_start = clip_start.max(win.src_start);
    let ov_end = clip_end.min(win.src_end);
    if ov_end <= ov_start + 1e-6 {
        return None;
    }
    let left_trim = (ov_start - clip_start).max(0.0);
    let right_trim = (clip_end - ov_end).max(0.0);
    let new_dur = ov_end - ov_start;
    let rate = f64::from(if clip.playback_rate.is_finite() { clip.playback_rate.clamp(0.25, 4.0) } else { 1.0 });
    let new_src_offset = clip.source_offset_sec + left_trim * rate;
    let new_timeline_start = win.out_start + (ov_start - win.src_start);

    let mut sliced = clip.clone();
    if left_trim > 1e-6 {
        sliced.shift_volume_points(-left_trim);
    }
    sliced.duration_sec = new_dur;
    sliced.clip_volume_points_to_duration(new_dur);
    sliced.id = AudioClipId(out.alloc_id());
    sliced.asset_id = mapped_asset_id;
    sliced.timeline_start_sec = new_timeline_start;
    sliced.source_offset_sec = new_src_offset;

    let mut fade_in = (clip.fade_in_sec - left_trim).max(0.0);
    let mut fade_out = (clip.fade_out_sec - right_trim).max(0.0);
    let mut applied_transition_fade = false;
    if win.tr_fade_in > 1e-6 && new_timeline_start < win.out_start + win.tr_fade_in {
        let needed = (win.out_start + win.tr_fade_in - new_timeline_start).min(new_dur);
        if needed > fade_in {
            fade_in = needed;
            applied_transition_fade = true;
        }
    }
    let fade_out_zone_start = win.span_end - win.tr_fade_out;
    if win.tr_fade_out > 1e-6 && new_timeline_start + new_dur > fade_out_zone_start {
        let needed = (new_timeline_start + new_dur - fade_out_zone_start).min(new_dur);
        if needed > fade_out {
            fade_out = needed;
            applied_transition_fade = true;
        }
    }
    sliced.fade_in_sec = fade_in;
    sliced.fade_out_sec = fade_out;
    if applied_transition_fade && clip.fade_in_sec <= 1e-6 && clip.fade_out_sec <= 1e-6 {
        sliced.fade_curve = FadeCurve::EqualPower;
    }
    sliced.sanitize(asset_dur);
    (sliced.duration_sec > 1e-6).then_some(sliced)
}

fn append_shot_audio_tracks(
    out: &mut AudioTimeline,
    shot: &ShotClip,
    span: ShotOutputSpan,
    shot_tl: &AudioTimeline,
    out_fps: f32,
    tr_fade_in: f64,
    tr_fade_out: f64,
) {
    let src_fps = if shot.source_fps.is_finite() { shot.source_fps.clamp(1.0, 120.0) } else { 24.0 };
    let src_start = shot.trim_in as f64 / f64::from(src_fps);
    let src_end = shot.trim_out as f64 / f64::from(src_fps);
    if src_end <= src_start + 1e-6 {
        return;
    }
    let fps_f64 = f64::from(out_fps.clamp(1.0, 120.0));
    let win = ShotAudioWindow {
        src_start,
        src_end,
        out_start: span.start_out as f64 / fps_f64,
        span_end: span.end_out as f64 / fps_f64,
        tr_fade_in,
        tr_fade_out,
    };

    let mut asset_remap: HashMap<AudioAssetId, (AudioAssetId, f64)> = HashMap::new();
    let shot_gain = shot.audio_gain.clamp(0.0, 2.0);

    for tr in &shot_tl.tracks {
        if !shot_tl.track_is_audible(tr) {
            continue;
        }
        let mut out_clips = Vec::new();
        for clip in &tr.clips {
            let Some(asset) = shot_tl.assets.get(&clip.asset_id) else {
                continue;
            };
            let (mapped_id, asset_dur) = *asset_remap.entry(clip.asset_id).or_insert_with(|| {
                let new_id = AudioAssetId(out.alloc_id());
                let dur = asset.duration_seconds();
                out.assets.insert(new_id, Arc::clone(asset));
                (new_id, dur)
            });
            if asset_dur <= 0.0 || asset.frame_count() == 0 {
                continue;
            }
            if let Some(sliced) = slice_clip_for_shot(out, clip, mapped_id, asset_dur, win) {
                out_clips.push(sliced);
            }
        }
        if out_clips.is_empty() {
            continue;
        }
        let base_vol = if tr.volume.is_finite() { tr.volume.clamp(0.0, 2.0) } else { 1.0 };
        let tr_id = AudioTrackId(out.alloc_id());
        out.tracks.push(AudioTrack {
            id: tr_id,
            name: format!("{} - {}", shot.name, tr.name),
            color: tr.color,
            mute: false,
            solo: false,
            volume: (base_vol * shot_gain).clamp(0.0, 2.0),
            pan: if tr.pan.is_finite() { tr.pan.clamp(-1.0, 1.0) } else { 0.0 },
            clips: out_clips,
            ..AudioTrack::default()
        });
    }
}

/// Assembles a composite [`AudioTimeline`] combining the sequence's optional Master Audio track
/// and every enabled unmuted shot's trimmed audio tracks with transition crossfades.
pub fn build_sequence_audio_timeline(
    project: &ShotSequenceProject,
    master_asset: Option<&Arc<AudioAsset>>,
    shot_audios: &HashMap<u64, Arc<AudioTimeline>>,
) -> AudioTimeline {
    let mut out = AudioTimeline::new();
    let out_fps = if project.output_fps.is_finite() { project.output_fps.clamp(1.0, 120.0) } else { 24.0 };

    if let (Some(master), Some(asset)) = (project.master_audio.as_ref(), master_asset) {
        append_master_audio_track(&mut out, master, asset);
    }

    let spans = compute_shot_spans(project);
    for (span_pos, &span) in spans.iter().enumerate() {
        let Some(shot) = project.shots.get(span.shot_idx) else {
            continue;
        };
        if shot.audio_muted || !shot.audio_gain.is_finite() || shot.audio_gain <= 0.0 {
            continue;
        }
        let Some(shot_tl) = shot_audios.get(&shot.id) else {
            continue;
        };
        let (tr_fade_in, tr_fade_out) = transition_audio_fades(project, &spans, span_pos, out_fps);
        append_shot_audio_tracks(&mut out, shot, span, shot_tl, out_fps, tr_fade_in, tr_fade_out);
    }
    out
}

#[cfg(not(target_arch = "wasm32"))]
fn build_single_shot_audio_timeline(shot: &ShotClip, shot_tl: &AudioTimeline, output_fps: f32) -> AudioTimeline {
    let mut out = AudioTimeline::new();
    if shot.audio_muted || !shot.audio_gain.is_finite() || shot.audio_gain <= 0.0 {
        return out;
    }
    let len = shot_total_out_frames(shot, output_fps);
    let span = ShotOutputSpan {
        shot_idx: 0,
        clip_id: shot.id,
        start_out: 0,
        end_out: len,
        overlap_in: 0,
        overlap_out: 0,
    };
    append_shot_audio_tracks(&mut out, shot, span, shot_tl, output_fps, 0.0, 0.0);
    out
}

// ---------- Film Burn-In Helpers ----------

fn seq_name_from_path(seq_path: Option<&Path>) -> String {
    seq_path
        .and_then(Path::file_stem)
        .map(|s| s.to_string_lossy().into_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "Sequence".into())
}

/// Builds the Film Burn-In [`BurnInConfig`] matching Shot Sequencer's export settings.
pub fn build_film_burn_in_config(cfg: &SequenceExportConfig, seq_path: Option<&Path>) -> BurnInConfig {
    let note = if cfg.burn_in_note.trim().is_empty() {
        seq_name_from_path(seq_path)
    } else {
        cfg.burn_in_note.trim().to_string()
    };
    BurnInConfig {
        enabled: cfg.burn_in_enabled,
        placement: cfg.burn_in_placement,
        size: BurnInSize::Medium,
        bg_opacity: 0.65,
        custom_note: note,
        top_left: BurnInSlot::Scene,
        top_center: BurnInSlot::Off,
        top_right: BurnInSlot::Camera,
        bottom_left: BurnInSlot::CustomNote,
        bottom_center: BurnInSlot::Off,
        bottom_right: BurnInSlot::Date,
    }
}

/// Computes the final encoded `(width, height)` for a sequence export including any
/// `OutsideFrame` Burn-In letterbox bars.
pub fn film_burn_in_dimensions(
    content_w: u32,
    content_h: u32,
    cfg: &SequenceExportConfig,
    seq_path: Option<&Path>,
) -> (u32, u32) {
    let burn_cfg = build_film_burn_in_config(cfg, seq_path);
    burn_in_output_dimensions(content_w, content_h, &burn_cfg, true)
}

// ---------- Incremental Full-Res Shot Frame Cache ----------

/// Root directory storing incremental full-res PNG frame caches and batch video caches.
pub fn export_cache_root() -> PathBuf {
    std::env::temp_dir().join("photocraft_seq_export_cache")
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ExportCacheComplete {
    complete: bool,
    fingerprint: ShotFileFingerprint,
    out_w: u32,
    out_h: u32,
    source_frames: usize,
}

fn blake3_hex_16(hash: blake3::Hash) -> String {
    let mut hex = String::with_capacity(32);
    for &b in hash.as_bytes().iter().take(16) {
        hex.push(char::from_digit(u32::from(b >> 4), 16).unwrap_or('0'));
        hex.push(char::from_digit(u32::from(b & 0x0f), 16).unwrap_or('0'));
    }
    hex
}

/// Deterministic incremental frame cache directory keyed by BLAKE3 of
/// `(canonical_path, fingerprint, out_w, out_h, source_frames)`.
pub fn shot_export_frame_cache_dir(
    abs_path: &Path,
    fp: ShotFileFingerprint,
    out_w: u32,
    out_h: u32,
    source_frames: usize,
) -> PathBuf {
    let canon = std::fs::canonicalize(abs_path).unwrap_or_else(|_| abs_path.to_path_buf());
    let mut hasher = blake3::Hasher::new();
    hasher.update(canon.to_string_lossy().as_bytes());
    hasher.update(&fp.mtime_secs.to_le_bytes());
    hasher.update(&fp.mtime_nanos.to_le_bytes());
    hasher.update(&fp.file_len.to_le_bytes());
    hasher.update(&out_w.to_le_bytes());
    hasher.update(&out_h.to_le_bytes());
    hasher.update(&(source_frames as u64).to_le_bytes());
    export_cache_root().join("frames").join(blake3_hex_16(hasher.finalize()))
}

fn is_shot_frame_cache_complete(
    cache_dir: &Path,
    fp: ShotFileFingerprint,
    out_w: u32,
    out_h: u32,
    trim_in: usize,
    trim_out: usize,
) -> bool {
    let Ok(raw) = std::fs::read_to_string(cache_dir.join("complete.json")) else {
        return false;
    };
    let Ok(meta) = serde_json::from_str::<ExportCacheComplete>(&raw) else {
        return false;
    };
    if !meta.complete || meta.fingerprint != fp || meta.out_w != out_w || meta.out_h != out_h {
        return false;
    }
    for src in trim_in..trim_out {
        if !cache_dir.join(format!("f_{src:05}.png")).is_file() {
            return false;
        }
    }
    true
}

fn letterbox_buffer_to_rgba8_over_white(buf: &Buffer, fit_w: u32, fit_h: u32, dst_w: u32, dst_h: u32) -> Vec<u8> {
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let mut out = vec![255u8; dw.saturating_mul(dh).saturating_mul(4)];
    let sw = buf.rect.width() as usize;
    let sh = buf.rect.height() as usize;
    if sw == 0 || sh == 0 || fit_w == 0 || fit_h == 0 {
        return out;
    }
    let fw = (fit_w as usize).min(dw);
    let fh = (fit_h as usize).min(dh);
    let ox = dw.saturating_sub(fw) / 2;
    let oy = dh.saturating_sub(fh) / 2;

    for y in 0..fh {
        let sy = (y * sh / fh).min(sh.saturating_sub(1));
        for x in 0..fw {
            let sx = (x * sw / fw).min(sw.saturating_sub(1));
            let Some(px) = buf.px.get(sy * sw + sx) else {
                continue;
            };
            let a = if px[3].is_finite() { px[3].clamp(0.0, 1.0) } else { 0.0 };
            let inv = 1.0 - a;
            let r = ((px[0].clamp(0.0, 1.0) * a + inv) * 255.0 + 0.5) as u8;
            let g = ((px[1].clamp(0.0, 1.0) * a + inv) * 255.0 + 0.5) as u8;
            let b = ((px[2].clamp(0.0, 1.0) * a + inv) * 255.0 + 0.5) as u8;
            let dst_idx = ((oy + y) * dw + (ox + x)) * 4;
            if let Some(slot) = out.get_mut(dst_idx..dst_idx + 4) {
                slot[0] = r;
                slot[1] = g;
                slot[2] = b;
                slot[3] = 255;
            }
        }
    }
    out
}

fn encode_fast_png_rgba8(rgba: Vec<u8>, w: u32, h: u32) -> Result<Vec<u8>> {
    let img = Image::from_u8(w, h, ChannelLayout::Rgba, rgba).map_err(|e| EngineError::Other(e.to_string()))?;
    let opts = EncodeOptions {
        png_compression: PngCompression::Fast,
        embed_icc: false,
        embed_metadata: false,
        ..EncodeOptions::default()
    };
    photocraft_codecs::encode(&img, Format::Png, &opts).map_err(|e| EngineError::Other(e.to_string()))
}

fn decode_png_rgba8(path: &Path) -> Result<Vec<u8>> {
    let bytes = std::fs::read(path).map_err(|e| EngineError::Other(format!("read cached frame `{}`: {e}", path.display())))?;
    let img = photocraft_codecs::decode_with(&bytes, &DecodeOptions::default())
        .map_err(|e| EngineError::Other(format!("decode cached frame `{}`: {e}", path.display())))?;
    let conv = img.convert(ChannelLayout::Rgba, CodecSample::U8);
    Ok(conv.data().to_vec())
}

/// Ensures the full-resolution clean RGBA8 PNG frame cache for `shot` at `(out_w, out_h)` is
/// populated for `shot.trim_in..shot.trim_out`. Returns `(cache_dir, reused_from_cache)`.
pub fn ensure_shot_frame_cache(
    shot: &ShotClip,
    abs_path: &Path,
    out_w: u32,
    out_h: u32,
    ctx: &JobCtx,
) -> Result<(PathBuf, bool)> {
    ctx.check()?;
    let fp = stat_shot_file(abs_path)
        .ok_or_else(|| EngineError::Other(format!("Shot file missing: {}", abs_path.display())))?;
    let cache_dir = shot_export_frame_cache_dir(abs_path, fp, out_w, out_h, shot.source_frames);
    let trim_in = shot.trim_in.min(shot.source_frames.saturating_sub(1));
    let trim_out = shot.trim_out.clamp(trim_in + 1, shot.source_frames.max(1));

    if is_shot_frame_cache_complete(&cache_dir, fp, out_w, out_h, trim_in, trim_out) {
        return Ok((cache_dir, true));
    }

    let doc = photocraft_format::load_path(abs_path)
        .map_err(|e| EngineError::Other(format!("Failed to load shot `{}`: {e}", abs_path.display())))?;
    std::fs::create_dir_all(&cache_dir)
        .map_err(|e| EngineError::Other(format!("Failed to create export cache dir: {e}")))?;

    let mut stamp_cache: HashMap<u64, Vec<u8>> = HashMap::new();
    for src in trim_in..trim_out {
        ctx.check()?;
        let frame_path = cache_dir.join(format!("f_{src:05}.png"));
        if frame_path.is_file() {
            continue;
        }
        let stamp = crate::playblast_cmds::playblast_frame_stamp(&doc, src);
        if let Some(cached_png) = stamp_cache.get(&stamp) {
            std::fs::write(&frame_path, cached_png)
                .map_err(|e| EngineError::Other(format!("write cached frame {src}: {e}")))?;
            continue;
        }
        let src_sz = doc
            .active_camera_at(src)
            .filter(|c| c.enabled)
            .map_or(doc.size, |c| c.aspect_preset.output_size(doc.size));
        let sw = f64::from(src_sz.width.max(1));
        let sh = f64::from(src_sz.height.max(1));
        let scale = (f64::from(out_w) / sw).min(f64::from(out_h) / sh);
        let fit_w = ((sw * scale).round() as u32).clamp(1, out_w);
        let fit_h = ((sh * scale).round() as u32).clamp(1, out_h);

        let buf = crate::playblast_cmds::render_doc_frame_for_sequencer(&doc, src, fit_w, fit_h, true, true);
        let rgba = letterbox_buffer_to_rgba8_over_white(&buf, fit_w, fit_h, out_w, out_h);
        let png = encode_fast_png_rgba8(rgba, out_w, out_h)?;
        std::fs::write(&frame_path, &png)
            .map_err(|e| EngineError::Other(format!("write cached frame {src}: {e}")))?;
        if stamp_cache.len() >= STAMP_CACHE_CAP {
            stamp_cache.clear();
        }
        stamp_cache.insert(stamp, png);
    }
    drop(doc);

    let meta = ExportCacheComplete {
        complete: true,
        fingerprint: fp,
        out_w,
        out_h,
        source_frames: shot.source_frames,
    };
    let meta_json = serde_json::to_string_pretty(&meta)
        .map_err(|e| EngineError::Other(format!("serialize cache marker: {e}")))?;
    atomic_write_bytes(&cache_dir.join("complete.json"), meta_json.as_bytes())?;
    Ok((cache_dir, false))
}

/// Ensures incremental full-res frame caches exist for all enabled shots in `project`.
pub fn ensure_sequence_shot_caches(
    project: &ShotSequenceProject,
    seq_path: Option<&Path>,
    out_w: u32,
    out_h: u32,
    ctx: &JobCtx,
    on_progress: &mut dyn FnMut(SequenceExportProgress),
) -> Result<ShotCachePreparation> {
    let spans = compute_shot_spans(project);
    let total_shots = spans.len().max(1);
    let mut prep = ShotCachePreparation::default();

    for (idx, span) in spans.iter().enumerate() {
        ctx.check()?;
        let Some(shot) = project.shots.get(span.shot_idx) else {
            continue;
        };
        let abs = project.resolve_shot_path(seq_path, &shot.path);
        let base_frac = 0.45 * (idx as f32 / total_shots as f32);
        on_progress(SequenceExportProgress {
            fraction: base_frac,
            stage: format!("Rendering Shot {}/{} ({})...", idx + 1, total_shots, shot.name),
        });
        let (dir, reused) = ensure_shot_frame_cache(shot, &abs, out_w, out_h, ctx)?;
        prep.shot_dirs.insert(span.shot_idx, dir);
        if reused {
            prep.shots_reused_from_cache += 1;
            on_progress(SequenceExportProgress {
                fraction: 0.45 * ((idx + 1) as f32 / total_shots as f32),
                stage: format!("Reused cached Shot {}/{} ({})", idx + 1, total_shots, shot.name),
            });
        } else {
            prep.shots_rendered += 1;
        }
    }
    Ok(prep)
}

// ---------- Export Full Film & Batch Export Shots ----------

struct FrameLru {
    entries: VecDeque<(PathBuf, usize, Vec<u8>)>,
}

impl FrameLru {
    fn new() -> Self {
        Self { entries: VecDeque::with_capacity(EXPORT_FRAME_LRU_CAP) }
    }

    fn load(&mut self, cache_dir: &Path, src_frame: usize) -> Result<Vec<u8>> {
        if let Some(pos) = self.entries.iter().position(|(d, f, _)| *f == src_frame && d == cache_dir)
            && let Some(entry) = self.entries.remove(pos)
        {
            let data = entry.2.clone();
            self.entries.push_back(entry);
            return Ok(data);
        }
        let data = decode_png_rgba8(&cache_dir.join(format!("f_{src_frame:05}.png")))?;
        if self.entries.len() >= EXPORT_FRAME_LRU_CAP {
            self.entries.pop_front();
        }
        self.entries.push_back((cache_dir.to_path_buf(), src_frame, data.clone()));
        Ok(data)
    }
}

fn rgba8_to_nv12_pooled(rgba: &[u8], w: u32, h: u32) -> Vec<u8> {
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(pool) = crate::playblast_cmds::playblast_pool() {
        return pool.install(|| crate::playblast_cmds::rgba8_to_nv12(rgba, w, h));
    }
    #[cfg(any(not(target_arch = "wasm32"), test))]
    {
        crate::playblast_cmds::rgba8_to_nv12(rgba, w, h)
    }
    #[cfg(all(target_arch = "wasm32", not(test)))]
    {
        let _ = (rgba, w, h);
        Vec::new()
    }
}

fn collect_shot_audios_for_export(
    project: &ShotSequenceProject,
    seq_path: Option<&Path>,
    known: &HashMap<u64, Arc<AudioTimeline>>,
) -> HashMap<u64, Arc<AudioTimeline>> {
    let mut merged = known.clone();
    for shot in &project.shots {
        if !shot.enabled || shot.audio_muted || shot.audio_gain <= 0.0 || merged.contains_key(&shot.id) {
            continue;
        }
        let abs = project.resolve_shot_path(seq_path, &shot.path);
        if let Some(audio) = load_shot_audio_from_pcraft(&abs) {
            merged.insert(shot.id, audio);
        }
    }
    merged
}

#[cfg(not(target_arch = "wasm32"))]
fn temp_video_sibling(out_path: &Path, ext: &str) -> PathBuf {
    let stem = out_path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "film".into());
    out_path.with_file_name(format!(".{stem}.tmp.{}.{ext}", std::process::id()))
}

#[cfg(not(target_arch = "wasm32"))]
fn atomic_move_file(tmp: &Path, dest: &Path) -> Result<()> {
    if let Some(parent) = dest.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)
            .map_err(|e| EngineError::Other(format!("mkdir `{}`: {e}", parent.display())))?;
    }
    if std::fs::rename(tmp, dest).is_ok() {
        return Ok(());
    }
    std::fs::copy(tmp, dest)
        .map_err(|e| EngineError::Other(format!("copy output `{}`: {e}", dest.display())))?;
    let _ = std::fs::remove_file(tmp);
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn stamp_film_frame_burn_in(
    rgba: &[u8],
    content_size: (u32, u32),
    burn_cfg: &BurnInConfig,
    project: &ShotSequenceProject,
    eval: SequenceFrameEval,
    out_frame: usize,
    total_frames: usize,
) -> Vec<u8> {
    if !burn_cfg.enabled {
        return rgba.to_vec();
    }
    let (content_w, content_h) = content_size;
    let (scene_label, shot_counter) = match eval {
        SequenceFrameEval::Single { shot_idx, source_frame, .. } => {
            if let Some(s) = project.shots.get(shot_idx) {
                (s.name.clone(), format!("Shot F{}/{}", source_frame + 1, s.source_frames))
            } else {
                ("Shot".into(), "Shot F1/1".into())
            }
        }
        SequenceFrameEval::Dissolve { shot_a, src_a, shot_b, .. } => {
            let a = project.shots.get(shot_a).map_or("Shot A", |s| s.name.as_str());
            let b = project.shots.get(shot_b).map_or("Shot B", |s| s.name.as_str());
            let src_tot = project.shots.get(shot_a).map_or(1, |s| s.source_frames);
            (format!("{a} -> {b}"), format!("Shot F{}/{}", src_a + 1, src_tot))
        }
        SequenceFrameEval::Empty => ("Empty".into(), "Shot F0/0".into()),
    };
    let tc = format_timecode(out_frame, project.output_fps);
    let film_tc = format!("Film F{}/{}  {tc}", out_frame + 1, total_frames);
    let meta = BurnInFrameMeta {
        scene_name: &scene_label,
        camera_name: &shot_counter,
        frame_1based: out_frame + 1,
        total_frames,
        fps: project.output_fps,
        content_w,
        content_h,
        date_str: &film_tc,
    };
    let (stamped, _, _) = stamp_rgba8(rgba, content_w, content_h, burn_cfg, &meta, true);
    stamped
}

#[cfg(not(target_arch = "wasm32"))]
fn compose_full_film_rgba8(
    shot_dirs: &HashMap<usize, PathBuf>,
    lru: &mut FrameLru,
    eval: SequenceFrameEval,
    content_w: u32,
    content_h: u32,
) -> Result<Vec<u8>> {
    match eval {
        SequenceFrameEval::Empty => Ok(vec![255u8; (content_w as usize) * (content_h as usize) * 4]),
        SequenceFrameEval::Single { shot_idx, source_frame, .. } => {
            let dir = shot_dirs
                .get(&shot_idx)
                .ok_or_else(|| EngineError::Other("missing cached shot frame dir".into()))?;
            let frame_a = lru.load(dir, source_frame)?;
            Ok(blend_transition_rgba8(&frame_a, None, eval))
        }
        SequenceFrameEval::Dissolve { shot_a, src_a, shot_b, src_b, .. } => {
            let dir_a = shot_dirs
                .get(&shot_a)
                .ok_or_else(|| EngineError::Other("missing cached shot A dir".into()))?;
            let dir_b = shot_dirs
                .get(&shot_b)
                .ok_or_else(|| EngineError::Other("missing cached shot B dir".into()))?;
            let frame_a = lru.load(dir_a, src_a)?;
            let frame_b = lru.load(dir_b, src_b)?;
            Ok(blend_transition_rgba8(&frame_a, Some(&frame_b), eval))
        }
    }
}

/// Exports the full assembled sequence (transitions, burn-in, master + per-shot audio) to MP4/MOV.
#[cfg(not(target_arch = "wasm32"))]
pub fn export_sequence_full_film(
    project: &ShotSequenceProject,
    seq_path: Option<&Path>,
    master_asset: Option<&Arc<AudioAsset>>,
    shot_audios: &HashMap<u64, Arc<AudioTimeline>>,
    cfg: &SequenceExportConfig,
    ctx: &JobCtx,
    on_progress: &mut dyn FnMut(SequenceExportProgress),
) -> Result<SequenceExportResult> {
    use crate::playblast_cmds::audio_mix::{rational_fps, write_mixed_wav_to_path};
    use crate::playblast_cmds::ffmpeg::{
        EncodeProgressRange, VideoEncodeSpec, select_video_encoder, stream_frames_to_ffmpeg,
    };
    use crate::playblast_cmds::{VideoStreamFormat, resolve_ffmpeg_path};

    ctx.check()?;
    let total = total_output_frames(project);
    if total == 0 {
        return Err(EngineError::Other("Sequence has no enabled shots to export.".into()));
    }
    let ffmpeg_exe = resolve_ffmpeg_path(&cfg.configured_ffmpeg).ok_or_else(|| {
        EngineError::Other(
            "FFmpeg executable not found. Configure FFmpeg path in Preferences -> Export or place ffmpeg next to PhotoCraft.exe."
                .into(),
        )
    })?;

    let content_w = (project.output_width & !1).max(16);
    let content_h = (project.output_height & !1).max(16);
    let burn_cfg = build_film_burn_in_config(cfg, seq_path);
    let (enc_w, enc_h) = burn_in_output_dimensions(content_w, content_h, &burn_cfg, true);

    let prep = ensure_sequence_shot_caches(project, seq_path, content_w, content_h, ctx, on_progress)?;
    ctx.check()?;

    on_progress(SequenceExportProgress { fraction: 0.48, stage: "Mixing sequence audio...".into() });
    let decoded_master = if master_asset.is_none()
        && let Some(ma) = project.master_audio.as_ref()
        && !ma.muted
        && ma.gain.is_finite()
        && ma.gain > 0.0
        && !ma.path.is_empty()
    {
        let abs = project.resolve_shot_path(seq_path, &ma.path);
        decode_master_audio_file(&abs).ok()
    } else {
        None
    };
    let effective_master = master_asset.or(decoded_master.as_ref());
    let merged_audios = collect_shot_audios_for_export(project, seq_path, shot_audios);
    let combined_audio = build_sequence_audio_timeline(project, effective_master, &merged_audios);
    let (fps_num, fps_den) = rational_fps(project.output_fps);
    let tmp_wav = export_cache_root().join(format!("seq_mix_{}.wav", std::process::id()));
    let _ = std::fs::create_dir_all(export_cache_root());
    let has_audio = write_mixed_wav_to_path(&combined_audio, 0, total - 1, fps_num, fps_den, &tmp_wav, ctx)?;

    let enc_sel = select_video_encoder(&ffmpeg_exe, cfg.encoder, enc_w, enc_h);
    let tmp_video = temp_video_sibling(&cfg.out_path, cfg.format.ext());
    let _ = std::fs::remove_file(&tmp_video);

    on_progress(SequenceExportProgress {
        fraction: 0.52,
        stage: format!("Encoding {total} frames ({})...", enc_sel.encoder.codec_name()),
    });

    let (tx, rx) = std::sync::mpsc::sync_channel::<Result<Arc<Vec<u8>>>>(4);
    let prod_proj = project.clone();
    let prod_dirs = prep.shot_dirs.clone();
    let prod_burn = burn_cfg.clone();
    let prod_ctx = ctx.clone();

    let render_handle = std::thread::Builder::new()
        .name("pc-seq-export-render".into())
        .spawn(move || {
            let mut lru = FrameLru::new();
            for out_f in 0..total {
                if prod_ctx.cancelled() {
                    let _ = tx.send(Err(EngineError::Cancelled));
                    return;
                }
                let eval = evaluate_sequence_frame(&prod_proj, out_f);
                let frame_res = compose_full_film_rgba8(&prod_dirs, &mut lru, eval, content_w, content_h)
                    .map(|rgba| {
                        let stamped = stamp_film_frame_burn_in(
                            &rgba, (content_w, content_h), &prod_burn, &prod_proj, eval, out_f, total,
                        );
                        Arc::new(rgba8_to_nv12_pooled(&stamped, enc_w, enc_h))
                    });
                let is_err = frame_res.is_err();
                if tx.send(frame_res).is_err() || is_err {
                    return;
                }
            }
        })
        .map_err(|e| {
            let _ = std::fs::remove_file(&tmp_wav);
            EngineError::Other(format!("spawn export render thread: {e}"))
        })?;

    let spec = VideoEncodeSpec {
        ffmpeg_exe: &ffmpeg_exe,
        out_path: &tmp_video,
        wav_path: has_audio.then_some(tmp_wav.as_path()),
        width: enc_w,
        height: enc_h,
        fps_num,
        fps_den,
        stream_format: VideoStreamFormat::H264Nv12(enc_sel.encoder),
        video_preset: cfg.video_preset,
        total_frames: total,
        progress: Some(EncodeProgressRange {
            start_frac: 0.52,
            end_frac: 0.98,
            global_offset: 0,
            global_total: total,
            chunk_index: None,
        }),
    };

    let encode_res = stream_frames_to_ffmpeg(&spec, rx, render_handle, ctx);
    let _ = std::fs::remove_file(&tmp_wav);
    if let Err(err) = encode_res {
        let _ = std::fs::remove_file(&tmp_video);
        return Err(err);
    }
    if let Err(err) = atomic_move_file(&tmp_video, &cfg.out_path) {
        let _ = std::fs::remove_file(&tmp_video);
        return Err(err);
    }

    on_progress(SequenceExportProgress { fraction: 1.0, stage: "Export complete".into() });
    Ok(SequenceExportResult {
        outputs: vec![cfg.out_path.clone()],
        total_frames: total,
        shots_rendered: prep.shots_rendered,
        shots_reused_from_cache: prep.shots_reused_from_cache,
        has_audio,
    })
}

#[cfg(target_arch = "wasm32")]
pub fn export_sequence_full_film(
    _project: &ShotSequenceProject,
    _seq_path: Option<&Path>,
    _master_asset: Option<&Arc<AudioAsset>>,
    _shot_audios: &HashMap<u64, Arc<AudioTimeline>>,
    _cfg: &SequenceExportConfig,
    _ctx: &JobCtx,
    _on_progress: &mut dyn FnMut(SequenceExportProgress),
) -> Result<SequenceExportResult> {
    Err(EngineError::Other("Sequence video export requires desktop build.".into()))
}

#[cfg(not(target_arch = "wasm32"))]
fn sanitize_batch_shot_name(raw: &str, fallback_num: usize) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_us = false;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' {
            out.push(ch);
            prev_us = false;
        } else if !prev_us && !out.is_empty() {
            out.push('_');
            prev_us = true;
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() { format!("Shot_{fallback_num:02}") } else { trimmed.to_string() }
}

#[cfg(not(target_arch = "wasm32"))]
#[allow(clippy::too_many_arguments)]
fn batch_shot_video_cache_path(
    abs_path: &Path,
    fp: ShotFileFingerprint,
    shot: &ShotClip,
    content_w: u32,
    content_h: u32,
    output_fps: f32,
    cfg: &SequenceExportConfig,
    burn_cfg: &BurnInConfig,
) -> PathBuf {
    let canon = std::fs::canonicalize(abs_path).unwrap_or_else(|_| abs_path.to_path_buf());
    let mut h = blake3::Hasher::new();
    h.update(canon.to_string_lossy().as_bytes());
    h.update(&fp.mtime_secs.to_le_bytes());
    h.update(&fp.mtime_nanos.to_le_bytes());
    h.update(&fp.file_len.to_le_bytes());
    h.update(&content_w.to_le_bytes());
    h.update(&content_h.to_le_bytes());
    h.update(&output_fps.to_bits().to_le_bytes());
    h.update(&(shot.trim_in as u64).to_le_bytes());
    h.update(&(shot.trim_out as u64).to_le_bytes());
    h.update(&(shot.hold_end as u64).to_le_bytes());
    h.update(&[u8::from(shot.audio_muted)]);
    h.update(&shot.audio_gain.to_bits().to_le_bytes());
    h.update(cfg.format.ext().as_bytes());
    h.update(&[match cfg.video_preset {
        PlayblastVideoPreset::Fast => 0,
        PlayblastVideoPreset::Balanced => 1,
        PlayblastVideoPreset::High => 2,
    }]);
    h.update(&burn_cfg.config_hash().to_le_bytes());
    export_cache_root()
        .join("videos")
        .join(format!("{}.{}", blake3_hex_16(h.finalize()), cfg.format.ext()))
}

#[cfg(not(target_arch = "wasm32"))]
#[allow(clippy::too_many_arguments)]
fn encode_single_batch_shot(
    ffmpeg_exe: &Path,
    shot: &ShotClip,
    frame_dir: &Path,
    shot_audio: Option<&Arc<AudioTimeline>>,
    content_w: u32,
    content_h: u32,
    output_fps: f32,
    cfg: &SequenceExportConfig,
    burn_cfg: &BurnInConfig,
    dest_cache_file: &Path,
    ctx: &JobCtx,
) -> Result<(usize, bool)> {
    use crate::playblast_cmds::audio_mix::{rational_fps, write_mixed_wav_to_path};
    use crate::playblast_cmds::ffmpeg::{VideoEncodeSpec, select_video_encoder, stream_frames_to_ffmpeg};
    use crate::playblast_cmds::VideoStreamFormat;

    let total = shot_total_out_frames(shot, output_fps);
    let (enc_w, enc_h) = burn_in_output_dimensions(content_w, content_h, burn_cfg, true);
    let (fps_num, fps_den) = rational_fps(output_fps);

    let tmp_wav = export_cache_root().join(format!("shot_{}_{}.wav", shot.id, std::process::id()));
    let has_audio = if let Some(tl) = shot_audio {
        let single_tl = build_single_shot_audio_timeline(shot, tl, output_fps);
        write_mixed_wav_to_path(&single_tl, 0, total.saturating_sub(1), fps_num, fps_den, &tmp_wav, ctx)?
    } else {
        false
    };

    let enc_sel = select_video_encoder(ffmpeg_exe, cfg.encoder, enc_w, enc_h);
    let tmp_video = temp_video_sibling(dest_cache_file, cfg.format.ext());
    let _ = std::fs::remove_file(&tmp_video);

    let (tx, rx) = std::sync::mpsc::sync_channel::<Result<Arc<Vec<u8>>>>(4);
    let prod_shot = shot.clone();
    let prod_dir = frame_dir.to_path_buf();
    let prod_burn = burn_cfg.clone();
    let prod_ctx = ctx.clone();

    let render_handle = std::thread::Builder::new()
        .name("pc-seq-batch-render".into())
        .spawn(move || {
            let mut lru = FrameLru::new();
            for local_out in 0..total {
                if prod_ctx.cancelled() {
                    let _ = tx.send(Err(EngineError::Cancelled));
                    return;
                }
                let src = map_local_out_to_source(&prod_shot, output_fps, local_out);
                let frame_res = lru.load(&prod_dir, src).map(|rgba| {
                    let stamped = if prod_burn.enabled {
                        let shot_ctr = format!("Shot F{}/{}", src + 1, prod_shot.source_frames);
                        let tc = format_timecode(local_out, output_fps);
                        let clip_tc = format!("Clip F{}/{}  {tc}", local_out + 1, total);
                        let meta = BurnInFrameMeta {
                            scene_name: &prod_shot.name,
                            camera_name: &shot_ctr,
                            frame_1based: local_out + 1,
                            total_frames: total,
                            fps: output_fps,
                            content_w,
                            content_h,
                            date_str: &clip_tc,
                        };
                        stamp_rgba8(&rgba, content_w, content_h, &prod_burn, &meta, true).0
                    } else {
                        rgba
                    };
                    Arc::new(rgba8_to_nv12_pooled(&stamped, enc_w, enc_h))
                });
                let is_err = frame_res.is_err();
                if tx.send(frame_res).is_err() || is_err {
                    return;
                }
            }
        })
        .map_err(|e| {
            let _ = std::fs::remove_file(&tmp_wav);
            EngineError::Other(format!("spawn batch render thread: {e}"))
        })?;

    let spec = VideoEncodeSpec {
        ffmpeg_exe,
        out_path: &tmp_video,
        wav_path: has_audio.then_some(tmp_wav.as_path()),
        width: enc_w,
        height: enc_h,
        fps_num,
        fps_den,
        stream_format: VideoStreamFormat::H264Nv12(enc_sel.encoder),
        video_preset: cfg.video_preset,
        total_frames: total,
        progress: None,
    };

    let encode_res = stream_frames_to_ffmpeg(&spec, rx, render_handle, ctx);
    let _ = std::fs::remove_file(&tmp_wav);
    if let Err(err) = encode_res {
        let _ = std::fs::remove_file(&tmp_video);
        return Err(err);
    }
    if let Err(err) = atomic_move_file(&tmp_video, dest_cache_file) {
        let _ = std::fs::remove_file(&tmp_video);
        return Err(err);
    }
    Ok((total, has_audio))
}

/// Batch-exports each enabled shot as `01_<safe_name>.mp4` / `.mov` inside `cfg.out_path`,
/// reusing cached per-shot video files whenever shot content and settings are unchanged.
#[cfg(not(target_arch = "wasm32"))]
pub fn export_sequence_batch_shots(
    project: &ShotSequenceProject,
    seq_path: Option<&Path>,
    shot_audios: &HashMap<u64, Arc<AudioTimeline>>,
    cfg: &SequenceExportConfig,
    ctx: &JobCtx,
    on_progress: &mut dyn FnMut(SequenceExportProgress),
) -> Result<SequenceExportResult> {
    use crate::playblast_cmds::resolve_ffmpeg_path;

    ctx.check()?;
    let spans = compute_shot_spans(project);
    if spans.is_empty() {
        return Err(EngineError::Other("Sequence has no enabled shots to export.".into()));
    }
    let ffmpeg_exe = resolve_ffmpeg_path(&cfg.configured_ffmpeg).ok_or_else(|| {
        EngineError::Other(
            "FFmpeg executable not found. Configure FFmpeg path in Preferences -> Export or place ffmpeg next to PhotoCraft.exe."
                .into(),
        )
    })?;

    std::fs::create_dir_all(&cfg.out_path)
        .map_err(|e| EngineError::Other(format!("Failed to create output folder `{}`: {e}", cfg.out_path.display())))?;
    let content_w = (project.output_width & !1).max(16);
    let content_h = (project.output_height & !1).max(16);
    let burn_cfg = build_film_burn_in_config(cfg, seq_path);
    let merged_audios = collect_shot_audios_for_export(project, seq_path, shot_audios);

    let total_shots = spans.len();
    let mut outputs = Vec::with_capacity(total_shots);
    let mut total_frames = 0usize;
    let mut shots_rendered = 0usize;
    let mut shots_reused = 0usize;
    let mut any_audio = false;

    for (idx, span) in spans.iter().enumerate() {
        ctx.check()?;
        let Some(shot) = project.shots.get(span.shot_idx) else {
            continue;
        };
        let num = idx + 1;
        let safe = sanitize_batch_shot_name(&shot.name, num);
        let dest = cfg.out_path.join(format!("{num:02}_{safe}.{}", cfg.format.ext()));
        let abs = project.resolve_shot_path(seq_path, &shot.path);
        let fp = stat_shot_file(&abs)
            .ok_or_else(|| EngineError::Other(format!("Shot file missing: {}", abs.display())))?;
        let cache_video = batch_shot_video_cache_path(
            &abs, fp, shot, content_w, content_h, project.output_fps, cfg, &burn_cfg,
        );
        let shot_frames = shot_total_out_frames(shot, project.output_fps);

        if cache_video.is_file() && std::fs::metadata(&cache_video).is_ok_and(|m| m.len() > 0) {
            on_progress(SequenceExportProgress {
                fraction: idx as f32 / total_shots as f32,
                stage: format!("Reusing cached Shot {num}/{total_shots} ({})...", shot.name),
            });
            std::fs::copy(&cache_video, &dest)
                .map_err(|e| EngineError::Other(format!("copy cached shot video `{}`: {e}", dest.display())))?;
            shots_reused += 1;
            if !shot.audio_muted && shot.audio_gain > 0.0 && merged_audios.contains_key(&shot.id) {
                any_audio = true;
            }
        } else {
            on_progress(SequenceExportProgress {
                fraction: idx as f32 / total_shots as f32,
                stage: format!("Rendering Shot {num}/{total_shots} ({})...", shot.name),
            });
            let (frame_dir, _) = ensure_shot_frame_cache(shot, &abs, content_w, content_h, ctx)?;
            let (_, shot_has_audio) = encode_single_batch_shot(
                &ffmpeg_exe,
                shot,
                &frame_dir,
                merged_audios.get(&shot.id),
                content_w,
                content_h,
                project.output_fps,
                cfg,
                &burn_cfg,
                &cache_video,
                ctx,
            )?;
            std::fs::copy(&cache_video, &dest)
                .map_err(|e| EngineError::Other(format!("copy shot video `{}`: {e}", dest.display())))?;
            shots_rendered += 1;
            any_audio |= shot_has_audio;
        }
        total_frames = total_frames.saturating_add(shot_frames);
        outputs.push(dest);
    }

    on_progress(SequenceExportProgress { fraction: 1.0, stage: "Batch export complete".into() });
    Ok(SequenceExportResult {
        outputs,
        total_frames,
        shots_rendered,
        shots_reused_from_cache: shots_reused,
        has_audio: any_audio,
    })
}

#[cfg(target_arch = "wasm32")]
pub fn export_sequence_batch_shots(
    _project: &ShotSequenceProject,
    _seq_path: Option<&Path>,
    _shot_audios: &HashMap<u64, Arc<AudioTimeline>>,
    _cfg: &SequenceExportConfig,
    _ctx: &JobCtx,
    _on_progress: &mut dyn FnMut(SequenceExportProgress),
) -> Result<SequenceExportResult> {
    Err(EngineError::Other("Batch shot export requires desktop build.".into()))
}

/// Dispatches to [`export_sequence_full_film`] or [`export_sequence_batch_shots`] based on `cfg.mode`.
pub fn run_sequence_export(
    project: &ShotSequenceProject,
    seq_path: Option<&Path>,
    master_asset: Option<&Arc<AudioAsset>>,
    shot_audios: &HashMap<u64, Arc<AudioTimeline>>,
    cfg: &SequenceExportConfig,
    ctx: &JobCtx,
    on_progress: &mut dyn FnMut(SequenceExportProgress),
) -> Result<SequenceExportResult> {
    match cfg.mode {
        SequenceExportMode::FullFilm => {
            export_sequence_full_film(project, seq_path, master_asset, shot_audios, cfg, ctx, on_progress)
        }
        SequenceExportMode::BatchShots => {
            export_sequence_batch_shots(project, seq_path, shot_audios, cfg, ctx, on_progress)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::playblast_cmds::audio_mix::{rational_fps, write_mixed_wav_to_path};
    use crate::shot_sequencer::create_blank_shot_file;

    fn temp_export_test_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("pc_seq_exp_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn make_tone_asset(name: &str, freq_hz: f32, dur_sec: f64, sr: u32) -> Arc<AudioAsset> {
        let frames = (dur_sec * f64::from(sr)).round() as usize;
        let mut samples = Vec::with_capacity(frames);
        for i in 0..frames {
            let t = i as f32 / sr as f32;
            samples.push((t * freq_hz * std::f32::consts::TAU).sin() * 0.5);
        }
        Arc::new(AudioAsset::from_f32_mono(AudioAssetId::fresh(), name, &samples, sr).unwrap())
    }

    #[test]
    fn sequence_audio_timeline_combines_master_and_trimmed_shot_audio_with_mute_gain_and_transitions() {
        let sr = 8_000u32;
        let master_asset = make_tone_asset("music.wav", 220.0, 4.0, sr);
        let shot1_asset = make_tone_asset("shot1.wav", 440.0, 2.0, sr);
        let shot2_asset = make_tone_asset("shot2.wav", 660.0, 2.0, sr);
        let shot3_asset = make_tone_asset("shot3.wav", 880.0, 2.0, sr);

        let mut proj = ShotSequenceProject {
            output_fps: 24.0,
            master_audio: Some(MasterAudioSpec {
                path: "music.wav".into(),
                offset_sec: -0.5,
                gain: 0.75,
                muted: false,
            }),
            ..Default::default()
        };
        // Shot 1: 48f @ 24fps, trimmed 12..36 (0.5s..1.5s -> 24 out frames = 1.0s), CrossDissolve 6f out.
        let id1 = proj.alloc_clip_id();
        proj.shots.push(ShotClip {
            id: id1,
            name: "Shot_01".into(),
            source_frames: 48,
            source_fps: 24.0,
            trim_in: 12,
            trim_out: 36,
            transition_out: ShotTransition::CrossDissolve { frames: 6 },
            audio_muted: false,
            audio_gain: 1.5,
            ..Default::default()
        });
        // Shot 2: 24f @ 24fps (starts at out frame 18 due to 6f crossfade), audible.
        let id2 = proj.alloc_clip_id();
        proj.shots.push(ShotClip {
            id: id2,
            name: "Shot_02".into(),
            source_frames: 24,
            source_fps: 24.0,
            trim_in: 0,
            trim_out: 24,
            audio_muted: false,
            audio_gain: 0.5,
            ..Default::default()
        });
        // Shot 3: muted shot must be skipped completely.
        let id3 = proj.alloc_clip_id();
        proj.shots.push(ShotClip {
            id: id3,
            name: "Shot_03".into(),
            source_frames: 24,
            source_fps: 24.0,
            trim_in: 0,
            trim_out: 24,
            audio_muted: true,
            audio_gain: 1.0,
            ..Default::default()
        });

        let mut shot_audios = HashMap::new();
        shot_audios.insert(id1, Arc::new(AudioTimeline::from_single_asset(shot1_asset, 0.0)));
        shot_audios.insert(id2, Arc::new(AudioTimeline::from_single_asset(shot2_asset, 0.0)));
        shot_audios.insert(id3, Arc::new(AudioTimeline::from_single_asset(shot3_asset, 0.0)));

        let combined = build_sequence_audio_timeline(&proj, Some(&master_asset), &shot_audios);
        // Expected 3 tracks: Master Audio + Shot_01 + Shot_02 (Shot_03 muted!).
        assert_eq!(combined.tracks.len(), 3, "master + 2 unmuted shots");

        // Verify negative master offset (-0.5s -> start 0.0, source_offset 0.5, dur 3.5).
        let master_clip = &combined.tracks[0].clips[0];
        assert!((master_clip.timeline_start_sec - 0.0).abs() < 1e-6);
        assert!((master_clip.source_offset_sec - 0.5).abs() < 1e-6);
        assert!((master_clip.duration_sec - 3.5).abs() < 1e-6);
        assert!((master_clip.gain - 0.75).abs() < 1e-6);

        // Verify Shot_01 trimmed 12..36 -> start 0.0, source_offset 0.5s, dur 1.0s, gain 1.5, fade_out 0.25s.
        assert!((combined.tracks[1].volume - 1.5).abs() < 1e-6);
        let s1_clip = &combined.tracks[1].clips[0];
        assert!((s1_clip.timeline_start_sec - 0.0).abs() < 1e-6);
        assert!((s1_clip.source_offset_sec - 0.5).abs() < 1e-6);
        assert!((s1_clip.duration_sec - 1.0).abs() < 1e-6);
        assert!((s1_clip.fade_out_sec - 0.25).abs() < 1e-4, "6f crossfade @ 24fps = 0.25s fade_out");

        // Verify Shot_02 starts at frame 18 / 24 = 0.75s, gain 0.5, fade_in 0.25s.
        assert!((combined.tracks[2].volume - 0.5).abs() < 1e-6);
        let s2_clip = &combined.tracks[2].clips[0];
        assert!((s2_clip.timeline_start_sec - 0.75).abs() < 1e-6);
        assert!((s2_clip.fade_in_sec - 0.25).abs() < 1e-4, "6f crossfade @ 24fps = 0.25s fade_in");

        // Verify muted master skips the Master Audio track.
        let mut muted_proj = proj.clone();
        muted_proj.master_audio.as_mut().unwrap().muted = true;
        let without_master = build_sequence_audio_timeline(&muted_proj, Some(&master_asset), &shot_audios);
        assert_eq!(without_master.tracks.len(), 2, "muted master must be skipped");

        // Write non-silent mixed WAV via write_mixed_wav_to_path.
        let dir = temp_export_test_dir("audio_wav");
        let wav_path = dir.join("mixed.wav");
        let total = total_output_frames(&proj);
        let (fps_num, fps_den) = rational_fps(proj.output_fps);
        let ctx = JobCtx::new();
        let wrote = write_mixed_wav_to_path(&combined, 0, total - 1, fps_num, fps_den, &wav_path, &ctx).unwrap();
        assert!(wrote, "combined timeline must produce audible WAV");
        let wav_bytes = std::fs::read(&wav_path).unwrap();
        assert!(wav_bytes.len() > 44);
        let pcm_has_signal = wav_bytes[44..].as_chunks::<2>().0.iter().any(|b| i16::from_le_bytes(*b).abs() > 100);
        assert!(pcm_has_signal, "mixed WAV PCM must be non-silent");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn incremental_shot_export_cache_reuses_unchanged_shots_and_invalidates_modified_shot() {
        let dir = temp_export_test_dir("inc_cache");
        let s1_path = dir.join("Shot_01.pcraft");
        let s2_path = dir.join("Shot_02.pcraft");
        create_blank_shot_file(&s1_path, 96, 54, 24.0, 3).unwrap();
        create_blank_shot_file(&s2_path, 96, 54, 24.0, 3).unwrap();

        let mut proj = ShotSequenceProject {
            output_width: 96,
            output_height: 54,
            output_fps: 24.0,
            ..Default::default()
        };
        let id1 = proj.alloc_clip_id();
        proj.shots.push(ShotClip::from_path(id1, &s1_path, 3, 24.0, 96, 54));
        let id2 = proj.alloc_clip_id();
        proj.shots.push(ShotClip::from_path(id2, &s2_path, 3, 24.0, 96, 54));

        let ctx = JobCtx::new();
        let mut progress_log = Vec::new();
        let prep1 = ensure_sequence_shot_caches(&proj, None, 96, 54, &ctx, &mut |p| progress_log.push(p)).unwrap();
        assert_eq!((prep1.shots_rendered, prep1.shots_reused_from_cache), (2, 0));
        let dir1_a = prep1.shot_dirs[&0].clone();
        let dir2_a = prep1.shot_dirs[&1].clone();
        assert!(dir1_a.join("complete.json").is_file());
        assert!(dir2_a.join("f_00002.png").is_file());

        // Second pass reuses both shots without re-rendering.
        let prep2 = ensure_sequence_shot_caches(&proj, None, 96, 54, &ctx, &mut |_| {}).unwrap();
        assert_eq!((prep2.shots_rendered, prep2.shots_reused_from_cache), (0, 2));

        // Modify only Shot 2 (change duration to 5 frames -> different file length / fingerprint).
        create_blank_shot_file(&s2_path, 96, 54, 24.0, 5).unwrap();
        proj.shots[1].apply_probed_metadata(5, 24.0, 96, 54);
        let prep3 = ensure_sequence_shot_caches(&proj, None, 96, 54, &ctx, &mut |_| {}).unwrap();
        assert_eq!((prep3.shots_rendered, prep3.shots_reused_from_cache), (1, 1));
        let dir2_b = prep3.shot_dirs[&1].clone();
        assert_ne!(dir2_a, dir2_b, "modified shot 2 must produce a fresh cache directory");

        // Verify optional Film Burn-In dimensions match burn_in_output_dimensions.
        let cfg = SequenceExportConfig {
            burn_in_enabled: true,
            burn_in_placement: BurnInPlacement::OutsideFrame,
            burn_in_note: "Animatic v1".into(),
            ..Default::default()
        };
        let burn_cfg = build_film_burn_in_config(&cfg, None);
        let expected_dims = burn_in_output_dimensions(96, 54, &burn_cfg, true);
        let actual_dims = film_burn_in_dimensions(96, 54, &cfg, None);
        assert_eq!(actual_dims, expected_dims);
        assert!(actual_dims.1 > 54, "OutsideFrame burn-in adds letterbox height");

        let _ = std::fs::remove_dir_all(&dir1_a);
        let _ = std::fs::remove_dir_all(&dir2_a);
        let _ = std::fs::remove_dir_all(&dir2_b);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
