//! Production animation preview export (`file.export.playblast`):
//! - Bounded-memory render -> encode streaming pipeline (`sync_channel(3)`)
//! - Full 2D camera composition (`CameraCutTrack`, `eval_final_at` + Shake, Motion Blur, `ignore_camera`)
//!   with Bilinear (`Draft 720p`) and Bicubic (`Full Resolution`) resampling
//! - Streaming `f32` stereo audio mixdown with headroom, soft limiter, constant-power pan, and
//!   zero-drift cumulative sample timing for fractional FPS (`23.976`, `29.97`, `59.94`)
//! - Windows-hardened `ffmpeg` muxing (`CREATE_NO_WINDOW`, even dimensions for `yuv420p`) with
//!   clean `PNG Sequence + WAV` fallback when `ffmpeg` is absent, and partial-file cleanup on Cancel.

mod audio_mix;
mod ffmpeg;

use std::path::Path;
#[cfg(not(target_arch = "wasm32"))]
use std::path::PathBuf;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::Arc;

use photocraft_compose::camera::CameraResampleQuality;
use photocraft_doc::{CameraAspectPreset, Document};
use photocraft_geom::{Rect, Size};
use serde_json::{Value, json};

use crate::commands::CommandSpec;
use crate::jobs::JobCtx;
use crate::{EngineError, Result, Session};

pub use audio_mix::{cumulative_sample_at_frame, rational_fps, soft_limit_sample, stereo_pan_gains};
pub use ffmpeg::{build_ffmpeg_fallback_command, resolve_ffmpeg_path};

const MAX_PLAYBLAST_FRAMES: usize = 10_000;
#[cfg(not(target_arch = "wasm32"))]
const STREAM_CHANNEL_CAPACITY: usize = 3;

fn bad(cmd: &str, msg: impl Into<String>) -> EngineError {
    EngineError::BadParams { cmd: cmd.into(), msg: msg.into() }
}

fn has_doc(s: &Session) -> std::result::Result<(), String> {
    s.active().map(|_| ()).ok_or_else(|| "no document".into())
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PlayblastFormat {
    Mp4,
    Mov,
    Gif,
    Png,
    Jpg,
    Webp,
}

impl PlayblastFormat {
    fn parse(raw: &str) -> Option<Self> {
        match raw.to_ascii_lowercase().as_str() {
            "mp4" => Some(Self::Mp4),
            "mov" => Some(Self::Mov),
            "gif" => Some(Self::Gif),
            "png" => Some(Self::Png),
            "jpg" | "jpeg" => Some(Self::Jpg),
            "webp" => Some(Self::Webp),
            _ => None,
        }
    }

    pub fn ext(self) -> &'static str {
        match self {
            Self::Mp4 => "mp4",
            Self::Mov => "mov",
            Self::Gif => "gif",
            Self::Png => "png",
            Self::Jpg => "jpg",
            Self::Webp => "webp",
        }
    }

    pub fn is_video(self) -> bool {
        matches!(self, Self::Mp4 | Self::Mov)
    }
}

#[derive(Clone, Copy, PartialEq)]
pub enum PlayblastQuality {
    Draft720p,
    Fit1080p,
    Full,
    Scale(f32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlayblastVideoPreset {
    Fast,
    Balanced,
    High,
}

impl PlayblastVideoPreset {
    fn parse(raw: &str) -> Option<Self> {
        match raw.to_ascii_lowercase().as_str() {
            "fast" => Some(Self::Fast),
            "balanced" => Some(Self::Balanced),
            "high" => Some(Self::High),
            _ => None,
        }
    }

    fn from_quality_default(quality: PlayblastQuality) -> Self {
        match quality {
            PlayblastQuality::Draft720p => Self::Fast,
            PlayblastQuality::Full => Self::High,
            PlayblastQuality::Fit1080p | PlayblastQuality::Scale(_) => Self::Balanced,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn ffmpeg_preset_and_crf(self) -> (&'static str, u8) {
        match self {
            Self::Fast => ("veryfast", 22),
            Self::Balanced => ("faster", 19),
            Self::High => ("medium", 17),
        }
    }
}

impl PlayblastQuality {
    fn resample_quality(self, video_preset: PlayblastVideoPreset) -> CameraResampleQuality {
        if matches!(self, Self::Full) || video_preset == PlayblastVideoPreset::High {
            CameraResampleQuality::Bicubic
        } else {
            CameraResampleQuality::Bilinear
        }
    }
}

/// Rounds a pixel dimension up to the nearest even integer `>= 2` for `yuv420p` compatibility.
pub fn even_dimension(v: u32) -> u32 {
    ((v.max(2).saturating_add(1)) & !1).max(2)
}

/// Computes playblast `(width, height)` for `doc` at frame `from`, respecting active camera aspect
/// presets (`2.39:1`, `9:16`, etc.), quality scaling, and optional even-dimension alignment.
pub fn playblast_output_dimensions(
    doc: &Document,
    from: usize,
    use_camera: bool,
    quality: PlayblastQuality,
    needs_even: bool,
) -> (u32, u32) {
    let base_size: Size = if use_camera
        && let Some(cam) = doc.active_camera_at(from).filter(|c| c.enabled)
    {
        cam.aspect_preset.output_size(doc.size)
    } else {
        doc.size
    };
    let bw = base_size.width.max(1);
    let bh = base_size.height.max(1);
    let (raw_w, raw_h) = match quality {
        PlayblastQuality::Full => (bw, bh),
        PlayblastQuality::Fit1080p => {
            let s = (1920.0 / f64::from(bw)).min(1080.0 / f64::from(bh)).min(1.0);
            (
                ((f64::from(bw) * s).round() as u32).clamp(1, bw),
                ((f64::from(bh) * s).round() as u32).clamp(1, bh),
            )
        }
        PlayblastQuality::Draft720p => {
            let s = (1280.0 / f64::from(bw)).min(720.0 / f64::from(bh)).min(1.0);
            (
                ((f64::from(bw) * s).round() as u32).clamp(1, bw),
                ((f64::from(bh) * s).round() as u32).clamp(1, bh),
            )
        }
        PlayblastQuality::Scale(scale) => (
            ((f64::from(bw) * f64::from(scale)).round() as u32).clamp(1, bw),
            ((f64::from(bh) * f64::from(scale)).round() as u32).clamp(1, bh),
        ),
    };
    if needs_even {
        (even_dimension(raw_w), even_dimension(raw_h))
    } else {
        (raw_w, raw_h)
    }
}

fn opt_frame_bound(cmd: &str, p: &Value, key: &str, max_inclusive: usize) -> Result<Option<usize>> {
    let Some(v) = p.get(key).filter(|v| !v.is_null()) else { return Ok(None) };
    let idx = v
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .filter(|n| *n <= max_inclusive)
        .ok_or_else(|| bad(cmd, format!("`{key}` must be an integer in 0..={max_inclusive}, got {v}")))?;
    Ok(Some(idx))
}

fn scale_param(cmd: &str, p: &Value) -> Result<f32> {
    let Some(v) = p.get("scale").filter(|v| !v.is_null()) else { return Ok(1.0) };
    v.as_f64()
        .filter(|s| s.is_finite() && (0.1..=1.0).contains(s))
        .map(|s| s as f32)
        .ok_or_else(|| bad(cmd, format!("`scale` must be a number in 0.1..=1.0, got {v}")))
}

fn quality_param(cmd: &str, p: &Value) -> Result<PlayblastQuality> {
    if let Some(v) = p.get("quality").filter(|v| !v.is_null()) {
        let raw = v.as_str().ok_or_else(|| bad(cmd, format!("`quality` must be a string, got {v}")))?;
        return match raw.to_ascii_lowercase().as_str() {
            "draft720p" | "draft" | "720p" => Ok(PlayblastQuality::Draft720p),
            "1080p" | "hd1080p" | "fit1080p" => Ok(PlayblastQuality::Fit1080p),
            "full" | "fullresolution" | "full_resolution" => Ok(PlayblastQuality::Full),
            _ => Err(bad(cmd, format!("unsupported playblast `quality`: `{raw}`"))),
        };
    }
    Ok(PlayblastQuality::Scale(scale_param(cmd, p)?))
}

fn video_preset_param(cmd: &str, p: &Value, quality: PlayblastQuality) -> Result<PlayblastVideoPreset> {
    let Some(v) = p.get("videoPreset").filter(|v| !v.is_null()) else {
        return Ok(PlayblastVideoPreset::from_quality_default(quality));
    };
    let raw = v.as_str().ok_or_else(|| bad(cmd, format!("`videoPreset` must be a string, got {v}")))?;
    PlayblastVideoPreset::parse(raw).ok_or_else(|| bad(cmd, format!("unsupported playblast `videoPreset`: `{raw}`")))
}

fn bool_param(cmd: &str, p: &Value, key: &str, default: bool) -> Result<bool> {
    match p.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(b)) => Ok(*b),
        Some(v) => Err(bad(cmd, format!("`{key}` must be a boolean, got {v}"))),
    }
}

fn opt_string_param(cmd: &str, p: &Value, key: &str) -> Result<Option<String>> {
    match p.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.trim().to_string())),
        Some(v) => Err(bad(cmd, format!("`{key}` must be a string, got {v}"))),
    }
}

/// Hides a locked white/opaque Background layer on an export snapshot when transparent output is requested.
fn hide_background_layer(doc: &mut Document) {
    if let Some(id) = doc.layers.first().map(|l| l.id)
        && doc.is_background(id)
        && let Some(bottom) = doc.layers.first_mut()
    {
        bottom.visible = false;
    }
}

/// Matches a rendered buffer's dimensions exactly to `(out_w, out_h)` via edge-replicate padding.
fn fit_buffer_to_dimensions(buf: photocraft_compose::Buffer, out_w: u32, out_h: u32) -> photocraft_compose::Buffer {
    let target_w = out_w.max(1);
    let target_h = out_h.max(1);
    let expected_px = (target_w as usize).saturating_mul(target_h as usize);
    if buf.rect.width() == target_w && buf.rect.height() == target_h && buf.px.len() == expected_px {
        return buf;
    }
    let mut dst = photocraft_compose::Buffer::transparent(Rect::from_size(Size::new(target_w, target_h)));
    let sw = buf.rect.width() as usize;
    let sh = buf.rect.height() as usize;
    let dw = target_w as usize;
    let dh = target_h as usize;
    if sw == 0 || sh == 0 || buf.px.len() < sw.saturating_mul(sh) {
        return dst;
    }
    let copy_w = sw.min(dw);
    for y in 0..dh {
        let sy = y.min(sh - 1);
        let Some(src_row) = buf.px.get(sy * sw..(sy + 1) * sw) else {
            continue;
        };
        let Some(dst_row) = dst.px.get_mut(y * dw..(y + 1) * dw) else {
            continue;
        };
        if let (Some(dst_head), Some(src_head)) = (dst_row.get_mut(..copy_w), src_row.get(..copy_w)) {
            dst_head.copy_from_slice(src_head);
        }
        if dw > copy_w
            && let (Some(edge), Some(dst_tail)) = (src_row.last().copied(), dst_row.get_mut(copy_w..))
        {
            dst_tail.fill(edge);
        }
    }
    dst
}

fn render_playblast_frame(
    base: &Document,
    frame: usize,
    out_w: u32,
    out_h: u32,
    use_camera: bool,
    quality: CameraResampleQuality,
) -> photocraft_compose::Buffer {
    let mut resolved = base.frame_at(frame);
    if let photocraft_doc::FrameAt::Owned(ref mut doc) = resolved {
        crate::video_cmds::resolve_linked_layers_at_blocking(doc, frame);
    }
    let fps = base.timeline.as_ref().map_or(24.0, |t| t.fps);
    let cam = if use_camera { base.active_camera_at(frame).filter(|c| c.enabled) } else { None };
    let buf = match cam {
        None => photocraft_compose::render_reduced(resolved.doc(), out_w, out_h),
        Some(track) => {
            let is_trivial = !track.has_shake()
                && !track.motion_blur.enabled
                && track.aspect_preset == CameraAspectPreset::MatchCanvas
                && track.eval_base_at(frame, fps).is_identity();
            if is_trivial && (quality == CameraResampleQuality::Bilinear || (out_w == base.size.width && out_h == base.size.height)) {
                photocraft_compose::render_reduced(resolved.doc(), out_w, out_h)
            } else {
                photocraft_compose::camera::render_camera_frame_with_quality(resolved.doc(), track, frame, fps, out_w, out_h, quality)
            }
        }
    };
    fit_buffer_to_dimensions(buf, out_w, out_h)
}

fn buffer_to_rgb24(buf: &photocraft_compose::Buffer) -> Vec<u8> {
    let opaque = buf.over_background([1.0, 1.0, 1.0]).to_rgba8();
    let mut rgb = Vec::with_capacity(opaque.pixels.len() / 4 * 3);
    for &[r, g, b, _] in opaque.pixels.as_chunks::<4>().0 {
        rgb.extend_from_slice(&[r, g, b]);
    }
    rgb
}

fn encode_frame_bytes(buf: &photocraft_compose::Buffer, w: u32, h: u32, fmt: PlayblastFormat, transparent_bg: bool) -> Result<Vec<u8>> {
    use photocraft_codecs::{ChannelLayout, EncodeOptions, Format, Image, PngCompression};
    match fmt {
        PlayblastFormat::Png => {
            let rgba = if transparent_bg { buf.to_rgba8() } else { buf.over_background([1.0, 1.0, 1.0]).to_rgba8() };
            let img = Image::from_u8(w, h, ChannelLayout::Rgba, rgba.pixels).map_err(|e| EngineError::Other(e.to_string()))?;
            let opts = EncodeOptions { png_compression: PngCompression::Fast, ..EncodeOptions::default() };
            photocraft_codecs::encode(&img, Format::Png, &opts).map_err(|e| EngineError::Other(e.to_string()))
        }
        PlayblastFormat::Webp => {
            let rgba = if transparent_bg { buf.to_rgba8() } else { buf.over_background([1.0, 1.0, 1.0]).to_rgba8() };
            let img = Image::from_u8(w, h, ChannelLayout::Rgba, rgba.pixels).map_err(|e| EngineError::Other(e.to_string()))?;
            photocraft_codecs::encode(&img, Format::WebP, &EncodeOptions::default()).map_err(|e| EngineError::Other(e.to_string()))
        }
        PlayblastFormat::Jpg => {
            let rgb = buffer_to_rgb24(buf);
            let img = Image::from_u8(w, h, ChannelLayout::Rgb, rgb).map_err(|e| EngineError::Other(e.to_string()))?;
            photocraft_codecs::encode(&img, Format::Jpeg, &EncodeOptions::default()).map_err(|e| EngineError::Other(e.to_string()))
        }
        PlayblastFormat::Gif | PlayblastFormat::Mp4 | PlayblastFormat::Mov => {
            Err(EngineError::Other("internal frame dispatch error".into()))
        }
    }
}

struct PlayblastJobConfig {
    base: Document,
    path: String,
    fmt: PlayblastFormat,
    quality: PlayblastQuality,
    video_preset: PlayblastVideoPreset,
    from: usize,
    to: usize,
    out_w: u32,
    out_h: u32,
    fps: f32,
    use_camera: bool,
    transparent_bg: bool,
    include_audio: bool,
    configured_ffmpeg: String,
}

fn export_playblast_gif(cfg: &PlayblastJobConfig, ctx: &JobCtx) -> Result<usize> {
    crate::video_cmds::check_gif_frame_limits(u64::from(cfg.out_w), u64::from(cfg.out_h)).map_err(EngineError::Other)?;
    let delay = (100.0 / cfg.fps).round().clamp(1.0, 65535.0) as u16;
    let total = cfg.to - cfg.from + 1;
    let resample = cfg.quality.resample_quality(cfg.video_preset);
    let mut unique_rendered = 0usize;
    let res = crate::video_cmds::stream_gif_to_file(&cfg.path, cfg.out_w, cfg.out_h, true, |enc| {
        let mut last: Option<(u64, crate::video_cmds::EncodedGifFrame)> = None;
        for (idx, f) in (cfg.from..=cfg.to).enumerate() {
            ctx.check()?;
            let stamp = cfg.base.content_stamp(f);
            if let Some((prev_stamp, prev)) = &last
                && *prev_stamp == stamp
            {
                enc.write_encoded_frame(prev, delay)?;
            } else {
                let buf = render_playblast_frame(&cfg.base, f, cfg.out_w, cfg.out_h, cfg.use_camera, resample);
                unique_rendered += 1;
                let px = if cfg.transparent_bg { buf.into_px() } else { buf.over_background([1.0, 1.0, 1.0]).into_px() };
                let gf = crate::video_cmds::gif_frame(px, cfg.out_w as usize, delay)?;
                let encoded = crate::video_cmds::encode_gif_frame_lzw(gf, cfg.out_w as usize, cfg.out_h as usize)?;
                enc.write_encoded_frame(&encoded, delay)?;
                last = Some((stamp, encoded));
            }
            let done = idx + 1;
            ctx.progress(done as f32 / total.max(1) as f32, &format!("Encoding GIF frame {done} / {total}..."));
        }
        Ok(())
    });
    if res.is_err() {
        let _ = std::fs::remove_file(&cfg.path);
    }
    res.map(|()| unique_rendered)
}

#[cfg(not(target_arch = "wasm32"))]
struct RenderProducer {
    rx: std::sync::mpsc::Receiver<Result<Arc<Vec<u8>>>>,
    unique_count: Arc<std::sync::atomic::AtomicUsize>,
    handle: std::thread::JoinHandle<()>,
}

#[cfg(not(target_arch = "wasm32"))]
fn spawn_render_producer(
    cfg: &PlayblastJobConfig,
    as_rgb24: bool,
    seq_fmt: PlayblastFormat,
    ctx: &JobCtx,
) -> Result<RenderProducer> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let (tx, rx) = std::sync::mpsc::sync_channel::<Result<Arc<Vec<u8>>>>(STREAM_CHANNEL_CAPACITY);
    let unique_count = Arc::new(AtomicUsize::new(0));
    let unique_ref = Arc::clone(&unique_count);
    let base = cfg.base.clone();
    let from = cfg.from;
    let to = cfg.to;
    let out_w = cfg.out_w;
    let out_h = cfg.out_h;
    let use_camera = cfg.use_camera;
    let transparent_bg = cfg.transparent_bg;
    let quality = cfg.quality.resample_quality(cfg.video_preset);
    let rctx = ctx.clone();

    let handle = std::thread::Builder::new()
        .name("pc-playblast-render".into())
        .spawn(move || {
            let mut last: Option<(u64, Arc<Vec<u8>>)> = None;
            for f in from..=to {
                if rctx.cancelled() {
                    let _ = tx.send(Err(EngineError::Cancelled));
                    return;
                }
                let stamp = base.content_stamp(f);
                let payload = if let Some((prev_stamp, prev_bytes)) = &last
                    && *prev_stamp == stamp
                {
                    Arc::clone(prev_bytes)
                } else {
                    let buf = render_playblast_frame(&base, f, out_w, out_h, use_camera, quality);
                    let encoded = if as_rgb24 {
                        Ok(buffer_to_rgb24(&buf))
                    } else {
                        encode_frame_bytes(&buf, out_w, out_h, seq_fmt, transparent_bg)
                    };
                    drop(buf);
                    match encoded {
                        Ok(bytes) => {
                            unique_ref.fetch_add(1, Ordering::Relaxed);
                            let arc = Arc::new(bytes);
                            last = Some((stamp, Arc::clone(&arc)));
                            arc
                        }
                        Err(err) => {
                            let _ = tx.send(Err(err));
                            return;
                        }
                    }
                };
                if tx.send(Ok(payload)).is_err() {
                    return;
                }
            }
        })
        .map_err(|e| EngineError::Other(format!("failed to start playblast render thread: {e}")))?;
    Ok(RenderProducer { rx, unique_count, handle })
}

#[cfg(not(target_arch = "wasm32"))]
fn cleanup_files(files: &[PathBuf]) {
    for p in files {
        let _ = std::fs::remove_file(p);
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn export_playblast_sequence_streaming(
    cfg: &PlayblastJobConfig,
    dir: &Path,
    seq_fmt: PlayblastFormat,
    with_wav: bool,
    ctx: &JobCtx,
) -> Result<(usize, Option<PathBuf>)> {
    use std::sync::atomic::Ordering;

    std::fs::create_dir_all(dir).map_err(|e| EngineError::Other(format!("mkdir `{}`: {e}", dir.display())))?;
    let stem = crate::video_cmds::safe_stem(&cfg.base.name);
    let ext = seq_fmt.ext();
    let total = cfg.to - cfg.from + 1;
    let mut created_files: Vec<PathBuf> = Vec::with_capacity(total + 1);

    let RenderProducer { rx, unique_count, handle: render_handle } = spawn_render_producer(cfg, false, seq_fmt, ctx)?;
    for (idx, f) in (cfg.from..=cfg.to).enumerate() {
        if ctx.cancelled() {
            drop(rx);
            let _ = render_handle.join();
            cleanup_files(&created_files);
            return Err(EngineError::Cancelled);
        }
        let bytes = match rx.recv() {
            Ok(Ok(b)) => b,
            Ok(Err(err)) => {
                drop(rx);
                let _ = render_handle.join();
                cleanup_files(&created_files);
                return Err(err);
            }
            Err(_) => break,
        };
        let file_path = dir.join(format!("{stem}_{f:04}.{ext}"));
        if let Err(err) = crate::file_cmds::write_file(&file_path.to_string_lossy(), &bytes) {
            drop(rx);
            let _ = render_handle.join();
            cleanup_files(&created_files);
            return Err(err);
        }
        created_files.push(file_path);
        let done = idx + 1;
        let base_frac = if with_wav { 0.90 } else { 1.0 };
        ctx.progress(base_frac * (done as f32 / total.max(1) as f32), &format!("Exporting frame {done} / {total}..."));
    }
    let _ = render_handle.join();

    let mut audio_out = None;
    if with_wav && let Some(audio) = cfg.base.audio.as_ref() {
        let (fps_num, fps_den) = rational_fps(cfg.fps);
        let wav_path = dir.join(format!("{stem}_audio.wav"));
        match audio_mix::write_mixed_wav_to_path(audio, cfg.from, cfg.to, fps_num, fps_den, &wav_path, ctx) {
            Ok(true) => {
                created_files.push(wav_path.clone());
                audio_out = Some(wav_path);
            }
            Ok(false) => {}
            Err(err) => {
                cleanup_files(&created_files);
                return Err(err);
            }
        }
    }
    if ctx.cancelled() {
        cleanup_files(&created_files);
        return Err(EngineError::Cancelled);
    }
    ctx.progress(1.0, "Export complete");
    Ok((unique_count.load(Ordering::Relaxed), audio_out))
}

#[cfg(target_arch = "wasm32")]
fn export_playblast_sequence_inline(cfg: &PlayblastJobConfig, dir: &Path, seq_fmt: PlayblastFormat, ctx: &JobCtx) -> Result<(usize, Option<std::path::PathBuf>)> {
    std::fs::create_dir_all(dir).map_err(|e| EngineError::Other(format!("mkdir `{}`: {e}", dir.display())))?;
    let stem = crate::video_cmds::safe_stem(&cfg.base.name);
    let ext = seq_fmt.ext();
    let resample = cfg.quality.resample_quality(cfg.video_preset);
    let mut unique_rendered = 0usize;
    let mut last: Option<(u64, Vec<u8>)> = None;
    let total = cfg.to - cfg.from + 1;
    for (idx, f) in (cfg.from..=cfg.to).enumerate() {
        ctx.check()?;
        let stamp = cfg.base.content_stamp(f);
        let file_path = dir.join(format!("{stem}_{f:04}.{ext}"));
        if let Some((prev_stamp, prev_bytes)) = &last
            && *prev_stamp == stamp
        {
            crate::file_cmds::write_file(&file_path.to_string_lossy(), prev_bytes)?;
        } else {
            let buf = render_playblast_frame(&cfg.base, f, cfg.out_w, cfg.out_h, cfg.use_camera, resample);
            let bytes = encode_frame_bytes(&buf, cfg.out_w, cfg.out_h, seq_fmt, cfg.transparent_bg)?;
            drop(buf);
            unique_rendered += 1;
            crate::file_cmds::write_file(&file_path.to_string_lossy(), &bytes)?;
            last = Some((stamp, bytes));
        }
        ctx.progress((idx + 1) as f32 / total.max(1) as f32, "Exporting frames...");
    }
    Ok((unique_rendered, None))
}

#[cfg(not(target_arch = "wasm32"))]
fn fallback_dir_for_video_path(raw_path: &str, doc_name: &str) -> PathBuf {
    let p = Path::new(raw_path);
    let is_video_file = p
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| matches!(e.to_ascii_lowercase().as_str(), "mp4" | "mov"));
    if is_video_file {
        let stem = p
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| crate::video_cmds::safe_stem(doc_name));
        let parent = p.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
        parent.join(format!("{stem}_playblast_frames"))
    } else {
        p.to_path_buf()
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn export_playblast_video_or_fallback(cfg: &PlayblastJobConfig, ctx: &JobCtx) -> Result<Value> {
    use std::sync::atomic::Ordering;

    let count = cfg.to - cfg.from + 1;
    let (fps_num, fps_den) = rational_fps(cfg.fps);
    let Some(ffmpeg_exe) = resolve_ffmpeg_path(&cfg.configured_ffmpeg) else {
        let dir = fallback_dir_for_video_path(&cfg.path, &cfg.base.name);
        let (unique_rendered, audio_path) = export_playblast_sequence_streaming(cfg, &dir, PlayblastFormat::Png, cfg.include_audio, ctx)?;
        let stem = crate::video_cmds::safe_stem(&cfg.base.name);
        let audio_str = audio_path.as_ref().map(|p| p.to_string_lossy().into_owned());
        let out_name = format!("{stem}_playblast.{}", cfg.fmt.ext());
        let ffmpeg_cmd = build_ffmpeg_fallback_command(&dir, &stem, cfg.from, fps_num, fps_den, audio_str.as_deref(), &out_name);
        return Ok(json!({
            "frames": count,
            "uniqueRendered": unique_rendered,
            "width": cfg.out_w,
            "height": cfg.out_h,
            "format": "png+wav",
            "path": dir.to_string_lossy(),
            "audioPath": audio_str,
            "fallback": true,
            "ffmpegCommand": ffmpeg_cmd,
            "notice": "FFmpeg was not found. Exported PNG Sequence + WAV instead.",
        }));
    };

    ctx.check()?;
    let temp_wav = if cfg.include_audio && let Some(audio) = cfg.base.audio.as_ref() {
        let tmp = tempfile::Builder::new()
            .prefix("pc-playblast-")
            .suffix(".wav")
            .tempfile()
            .map_err(|e| EngineError::Other(format!("create temp WAV: {e}")))?;
        let has_audio = audio_mix::write_mixed_wav_to_path(audio, cfg.from, cfg.to, fps_num, fps_den, tmp.path(), ctx)?;
        if has_audio { Some(tmp) } else { None }
    } else {
        None
    };

    let RenderProducer { rx, unique_count, handle: render_handle } = spawn_render_producer(cfg, true, PlayblastFormat::Png, ctx)?;
    let (preset, crf) = cfg.video_preset.ffmpeg_preset_and_crf();
    let out_path = Path::new(&cfg.path);
    let spec = ffmpeg::native::VideoEncodeSpec {
        ffmpeg_exe: &ffmpeg_exe,
        out_path,
        wav_path: temp_wav.as_ref().map(|t| t.path()),
        width: cfg.out_w,
        height: cfg.out_h,
        fps_num,
        fps_den,
        preset,
        crf,
        total_frames: count,
    };
    ffmpeg::native::stream_frames_to_ffmpeg(&spec, rx, render_handle, ctx)?;
    drop(temp_wav);
    ctx.progress(1.0, "Export complete");

    Ok(json!({
        "frames": count,
        "uniqueRendered": unique_count.load(Ordering::Relaxed),
        "width": cfg.out_w,
        "height": cfg.out_h,
        "format": cfg.fmt.ext(),
        "path": cfg.path,
        "fallback": false,
        "audioIncluded": cfg.include_audio && cfg.base.audio.is_some(),
        "ffmpegPath": ffmpeg_exe.to_string_lossy(),
    }))
}

fn execute_playblast(cfg: PlayblastJobConfig, ctx: &JobCtx) -> Result<Value> {
    let count = cfg.to - cfg.from + 1;
    if cfg.fmt == PlayblastFormat::Gif {
        let unique_rendered = export_playblast_gif(&cfg, ctx)?;
        return Ok(json!({
            "frames": count,
            "uniqueRendered": unique_rendered,
            "width": cfg.out_w,
            "height": cfg.out_h,
            "format": cfg.fmt.ext(),
            "path": cfg.path,
            "fallback": false,
        }));
    }
    if cfg.fmt.is_video() {
        #[cfg(not(target_arch = "wasm32"))]
        {
            return export_playblast_video_or_fallback(&cfg, ctx);
        }
        #[cfg(target_arch = "wasm32")]
        {
            return Err(EngineError::Other("video playblast muxing requires desktop PhotoCraft; export GIF or PNG Sequence on web".into()));
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    let (unique_rendered, audio_path) =
        export_playblast_sequence_streaming(&cfg, Path::new(&cfg.path), cfg.fmt, cfg.include_audio && cfg.fmt == PlayblastFormat::Png, ctx)?;
    #[cfg(target_arch = "wasm32")]
    let (unique_rendered, audio_path) = export_playblast_sequence_inline(&cfg, Path::new(&cfg.path), cfg.fmt, ctx)?;

    Ok(json!({
        "frames": count,
        "uniqueRendered": unique_rendered,
        "width": cfg.out_w,
        "height": cfg.out_h,
        "format": cfg.fmt.ext(),
        "path": cfg.path,
        "audioPath": audio_path.map(|p| p.to_string_lossy().into_owned()),
        "fallback": false,
    }))
}

fn playblast(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "file.export.playblast";
    let path = p
        .get("path")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| bad(CMD, "need a non-empty `path`"))?
        .to_string();
    let fmt_str = p.get("format").and_then(Value::as_str).unwrap_or("gif");
    let fmt = PlayblastFormat::parse(fmt_str).ok_or_else(|| bad(CMD, format!("unsupported playblast `format`: `{fmt_str}`")))?;
    let quality = quality_param(CMD, p)?;
    let video_preset = video_preset_param(CMD, p, quality)?;
    let use_camera = bool_param(CMD, p, "useCamera", true)?;
    let transparent_bg = bool_param(CMD, p, "transparentBackground", false)?;
    let include_audio = bool_param(CMD, p, "includeAudio", fmt.is_video())?;
    let configured_ffmpeg = opt_string_param(CMD, p, "ffmpegPath")?.unwrap_or_else(|| s.prefs().export.ffmpeg_path.clone());

    let st = s.active().ok_or(EngineError::NoDocument)?;
    let mut base = crate::video_cmds::snapshot_for_write(&st.doc);
    if transparent_bg && !fmt.is_video() {
        hide_background_layer(&mut base);
    }
    let duration = base.timeline.as_ref().map_or(1, |t| t.duration).max(1);
    let max_idx = duration - 1;
    let default_from = base.timeline.as_ref().map_or(0, |t| t.work_start.min(max_idx));
    let default_to = base.timeline.as_ref().map_or(max_idx, |t| t.work_end.saturating_sub(1).clamp(default_from, max_idx));
    let from = opt_frame_bound(CMD, p, "from", max_idx)?.unwrap_or(default_from);
    let to = opt_frame_bound(CMD, p, "to", max_idx)?.unwrap_or(default_to);
    if from > to {
        return Err(bad(CMD, format!("`from` ({from}) must be <= `to` ({to})")));
    }
    let count = to - from + 1;
    if count > MAX_PLAYBLAST_FRAMES {
        return Err(bad(CMD, format!("playblast range {count} frames exceeds limit {MAX_PLAYBLAST_FRAMES}")));
    }

    let (out_w, out_h) = playblast_output_dimensions(&base, from, use_camera, quality, fmt.is_video());
    let fps = base.timeline.as_ref().map(|t| t.fps).filter(|f| f.is_finite() && *f > 0.0).unwrap_or(12.0);
    let cfg = PlayblastJobConfig {
        base,
        path,
        fmt,
        quality,
        video_preset,
        from,
        to,
        out_w,
        out_h,
        fps,
        use_camera,
        transparent_bg,
        include_audio,
        configured_ffmpeg,
    };

    crate::jobs::run(s, "Export Playblast", true, move |ctx| execute_playblast(cfg, ctx), |_s, val| Ok(val))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![CommandSpec {
        id: "file.export.playblast",
        label: "Export Playblast…",
        menu: &[],
        shortcut: None,
        params: r#"{path, format?:"mp4"|"mov"|"gif"|"png"|"jpg"|"webp", quality?:"draft720p"|"1080p"|"full", videoPreset?:"fast"|"balanced"|"high", from?:0, to?:end, scale?:1.0, useCamera?:true, transparentBackground?:false, includeAudio?:bool, ffmpegPath?:string} → {frames, uniqueRendered, width, height, format, path, fallback}"#,
        enabled: has_doc,
        journal: false,
        run: |s, p| playblast(s, p),
    }]
}

#[cfg(test)]
mod tests {
    use super::*;
    use photocraft_doc::{AudioAsset, AudioAssetId, AudioTimeline};

    #[test]
    fn playblast_deduplicates_held_frames_and_scales_output() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 32, "height": 16})).unwrap();
        s.execute("timeline.create", json!({"duration": 6, "fps": 12.0})).unwrap();
        s.execute("layer.videoLayers.newBlankVideoLayer", json!({})).unwrap();
        s.execute("animation.hold", json!({"frame": 0, "by": 3})).unwrap();
        s.execute("animation.insertCel", json!({"frame": 4})).unwrap();

        let gif_path = dir.path().join("preview.gif");
        let r = s
            .execute(
                "file.export.playblast",
                json!({"path": gif_path.to_string_lossy(), "format": "gif", "from": 0, "to": 5, "scale": 0.5}),
            )
            .expect("gif playblast");
        assert_eq!(r["frames"], 6);
        assert!(r["uniqueRendered"].as_u64().unwrap() < 6, "held frames reuse cache: {r}");
        assert_eq!(r["width"], 16);
        assert_eq!(r["height"], 8);
        assert!(gif_path.is_file());

        let seq_dir = dir.path().join("seq");
        let r2 = s
            .execute(
                "file.export.playblast",
                json!({"path": seq_dir.to_string_lossy(), "format": "png", "from": 0, "to": 3, "scale": 0.5}),
            )
            .expect("png playblast");
        assert_eq!(r2["frames"], 4);
        assert_eq!(r2["uniqueRendered"], 1);
    }

    #[test]
    fn playblast_rejects_hostile_params() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 16, "height": 16})).unwrap();
        s.execute("timeline.create", json!({"duration": 4, "fps": 12.0})).unwrap();
        assert!(s.execute("file.export.playblast", json!({})).is_err());
        assert!(s.execute("file.export.playblast", json!({"path": "out.gif", "scale": 0.0})).is_err());
        assert!(s.execute("file.export.playblast", json!({"path": "out.gif", "scale": 2.5})).is_err());
        assert!(s.execute("file.export.playblast", json!({"path": "out.gif", "from": 3, "to": 1})).is_err());
        assert!(s.execute("file.export.playblast", json!({"path": "out.gif", "to": 999999})).is_err());
        assert!(s.execute("file.export.playblast", json!({"path": "out.avi", "format": "avi"})).is_err());
        assert!(s.execute("file.export.playblast", json!({"path": "out.mp4", "format": "mp4", "quality": "4k"})).is_err());
    }

    #[test]
    fn playblast_applies_camera_track_when_enabled() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 32, "height": 32})).unwrap();
        s.execute("timeline.create", json!({"duration": 4, "fps": 12.0})).unwrap();
        s.execute("layer.videoLayers.newBlankVideoLayer", json!({})).unwrap();
        s.execute("animation.camera.enable", json!({"enabled": true})).unwrap();
        s.execute("animation.camera.setKey", json!({"frame": 2, "x": 10.0, "zoom": 1.5, "interp": "hold"})).unwrap();

        let seq_dir = dir.path().join("cam_seq");
        let r = s
            .execute(
                "file.export.playblast",
                json!({"path": seq_dir.to_string_lossy(), "format": "png", "from": 0, "to": 3, "useCamera": true}),
            )
            .expect("camera playblast");
        assert_eq!(r["frames"], 4);
        assert_eq!(r["uniqueRendered"], 3, "frames 2 and 3 hold same pose, 0->1->2 animate camera");
    }

    #[test]
    fn playblast_transparent_background_hides_white_bg_only_in_export() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 8, "height": 8, "background": "white"})).unwrap();
        s.execute("timeline.create", json!({"duration": 2, "fps": 12.0})).unwrap();
        s.execute("layer.videoLayers.newBlankVideoLayer", json!({})).unwrap();

        let trans_dir = dir.path().join("trans");
        s.execute(
            "file.export.playblast",
            json!({"path": trans_dir.to_string_lossy(), "format": "png", "from": 0, "to": 1, "transparentBackground": true}),
        )
        .expect("transparent png playblast");
        let trans_file = std::fs::read_dir(&trans_dir).unwrap().next().unwrap().unwrap().path();
        let trans_img = photocraft_codecs::decode(&std::fs::read(&trans_file).unwrap()).unwrap();
        assert_eq!(&trans_img.data()[..4], &[0, 0, 0, 0], "transparentBackground must hide white Background layer");

        let opaque_dir = dir.path().join("opaque");
        s.execute(
            "file.export.playblast",
            json!({"path": opaque_dir.to_string_lossy(), "format": "png", "from": 0, "to": 1, "transparentBackground": false}),
        )
        .expect("opaque png playblast");
        let opaque_file = std::fs::read_dir(&opaque_dir).unwrap().next().unwrap().unwrap().path();
        let opaque_img = photocraft_codecs::decode(&std::fs::read(&opaque_file).unwrap()).unwrap();
        assert_eq!(&opaque_img.data()[..4], &[255, 255, 255, 255], "default playblast keeps opaque white background");

        let live_bg = &s.active().unwrap().doc.layers[0];
        assert!(live_bg.visible, "live document Background layer must remain visible");
    }

    #[test]
    fn rational_fps_and_cumulative_samples_stay_drift_free() {
        assert_eq!(rational_fps(23.976), (24_000, 1001));
        assert_eq!(rational_fps(29.97), (30_000, 1001));
        assert_eq!(rational_fps(59.94), (60_000, 1001));
        assert_eq!(rational_fps(24.0), (24, 1));

        // 1001 frames at 24000/1001 fps and 48,000 Hz = 1001 * 48000 * 1001 / 24000 = 2,004,002 samples exact.
        let s = cumulative_sample_at_frame(1001, 48_000, 24_000, 1001);
        assert_eq!(s, 2_004_002);
    }

    #[test]
    fn even_dimension_and_camera_aspect_output_prevent_odd_yuv420p() {
        assert_eq!(even_dimension(1), 2);
        assert_eq!(even_dimension(803), 804);
        assert_eq!(even_dimension(1920), 1920);

        let mut doc = Document::new("cinema", Size::new(1920, 1080), photocraft_color::ColorMode::Rgb, photocraft_color::SampleType::U8);
        let track = photocraft_doc::CameraTrack { aspect_preset: CameraAspectPreset::Cinema239, ..Default::default() };
        doc.cameras = Some(photocraft_doc::CameraRig::from_single(track));

        let (w, h) = playblast_output_dimensions(&doc, 0, true, PlayblastQuality::Full, true);
        assert!(w.is_multiple_of(2));
        assert!(h.is_multiple_of(2));
        assert_eq!((w, h), (1920, 804));
    }

    #[test]
    fn soft_limiter_and_wav_mixdown_respect_headroom_mute_solo_and_pan() {
        assert!(soft_limit_sample(10.0) <= 0.995);
        assert!(soft_limit_sample(-10.0) >= -0.995);

        let dir = tempfile::tempdir().expect("tempdir");
        let pcm = Arc::new(vec![32_000i16; 48_000]);
        let a1 = Arc::new(AudioAsset::from_pcm_i16(AudioAssetId(1), "lead.wav", 48_000, 1, Arc::clone(&pcm)).unwrap());
        let a2 = Arc::new(AudioAsset::from_pcm_i16(AudioAssetId(2), "bg.wav", 48_000, 1, pcm).unwrap());
        let mut tl = AudioTimeline::new();
        let (_t1, _) = tl.add_asset_as_track(a1, 0.0);
        let (_t2, _) = tl.add_asset_as_track(a2, 0.0);
        tl.tracks[0].pan = -1.0; // hard left
        tl.tracks[1].mute = true;

        let wav_path = dir.path().join("mix.wav");
        let wrote = audio_mix::write_mixed_wav_to_path(&tl, 0, 23, 24, 1, &wav_path, &JobCtx::new()).unwrap();
        assert!(wrote);
        let bytes = std::fs::read(&wav_path).unwrap();
        assert_eq!(&bytes[0..4], b"RIFF");
        assert_eq!(bytes.len(), 44 + 48_000 * 4);
        let l0 = i16::from_le_bytes([bytes[44], bytes[45]]);
        let r0 = i16::from_le_bytes([bytes[46], bytes[47]]);
        assert!(l0 > 20_000, "left channel should carry panned mono signal: {l0}");
        assert!(r0.abs() < 100, "right channel should be silent when hard-panned left and track 2 muted: {r0}");
    }

    #[test]
    fn missing_ffmpeg_exports_clean_png_wav_fallback_with_command() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 16, "height": 12})).unwrap();
        s.execute("timeline.create", json!({"duration": 3, "fps": 23.976})).unwrap();
        s.execute("layer.videoLayers.newBlankVideoLayer", json!({})).unwrap();
        let samples = vec![0.4f32; 4800];
        let tl = AudioTimeline::from_f32_samples("voice.wav", &samples, 48_000, 1).unwrap();
        s.edit("attach audio", |doc, _| {
            doc.audio = Some(tl);
            Ok(())
        })
        .unwrap();

        let fake_mp4 = dir.path().join("shot.mp4");
        if resolve_ffmpeg_path("").is_none() {
            let r = s
                .execute(
                    "file.export.playblast",
                    json!({
                        "path": fake_mp4.to_string_lossy(),
                        "format": "mp4",
                        "quality": "draft720p",
                        "from": 0,
                        "to": 2,
                        "includeAudio": true,
                    }),
                )
                .expect("fallback export");
            assert_eq!(r["fallback"], true);
            assert_eq!(r["format"], "png+wav");
            assert!(r["ffmpegCommand"].as_str().unwrap().contains("24000/1001"));
            let out_dir = PathBuf::from(r["path"].as_str().unwrap());
            assert!(out_dir.join("Untitled_0000.png").is_file());
            assert!(out_dir.join("Untitled_audio.wav").is_file());
        } else {
            let cmd = build_ffmpeg_fallback_command(dir.path(), "shot", 0, 24_000, 1001, Some("shot_audio.wav"), "shot.mp4");
            assert!(cmd.contains("24000/1001") && cmd.contains("yuv420p") && cmd.contains("shot_audio.wav"));
        }
    }

    #[test]
    fn cancelled_playblast_cleans_up_partial_files() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut doc = Document::new("cancel-test", Size::new(16, 16), photocraft_color::ColorMode::Rgb, photocraft_color::SampleType::U8);
        doc.timeline = Some(photocraft_doc::Timeline::new(5, 24.0));
        let out_dir = dir.path().join("partial_seq");
        let cfg = PlayblastJobConfig {
            base: doc,
            path: out_dir.to_string_lossy().into_owned(),
            fmt: PlayblastFormat::Png,
            quality: PlayblastQuality::Full,
            video_preset: PlayblastVideoPreset::High,
            from: 0,
            to: 4,
            out_w: 16,
            out_h: 16,
            fps: 24.0,
            use_camera: false,
            transparent_bg: false,
            include_audio: false,
            configured_ffmpeg: String::new(),
        };
        let ctx = JobCtx::new();
        ctx.cancel();
        let res = execute_playblast(cfg, &ctx);
        assert!(matches!(res, Err(EngineError::Cancelled)));
        let entries = std::fs::read_dir(&out_dir).map(|d| d.count()).unwrap_or(0);
        assert_eq!(entries, 0, "partial files must be cleaned up on Cancel");
    }

    #[test]
    fn odd_canvas_dimensions_pad_to_even_rgb24_frame_size() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 17, "height": 15, "background": "white"})).unwrap();
        let doc = s.active().unwrap().doc.clone();
        let (out_w, out_h) = playblast_output_dimensions(&doc, 0, false, PlayblastQuality::Full, true);
        assert_eq!((out_w, out_h), (18, 16));

        let buf = render_playblast_frame(&doc, 0, out_w, out_h, false, CameraResampleQuality::Bicubic);
        assert_eq!((buf.rect.width(), buf.rect.height()), (18, 16));
        let rgb = buffer_to_rgb24(&buf);
        assert_eq!(rgb.len(), 18 * 16 * 3);
        let last_px = &rgb[rgb.len() - 3..];
        assert_eq!(last_px, &[255, 255, 255], "edge-replicate padding must repeat edge pixel");
    }

    #[test]
    fn fit1080p_scales_down_4k_without_upscaling_720p() {
        let doc_4k = Document::new("4k", Size::new(3840, 2160), photocraft_color::ColorMode::Rgb, photocraft_color::SampleType::U8);
        assert_eq!(playblast_output_dimensions(&doc_4k, 0, false, PlayblastQuality::Fit1080p, true), (1920, 1080));

        let doc_720 = Document::new("720", Size::new(1280, 720), photocraft_color::ColorMode::Rgb, photocraft_color::SampleType::U8);
        assert_eq!(playblast_output_dimensions(&doc_720, 0, false, PlayblastQuality::Fit1080p, true), (1280, 720));

        assert!(matches!(quality_param("t", &json!({"quality": "1080p"})), Ok(PlayblastQuality::Fit1080p)));
        assert!(matches!(quality_param("t", &json!({"quality": "hd1080p"})), Ok(PlayblastQuality::Fit1080p)));
        assert!(matches!(quality_param("t", &json!({"quality": "fit1080p"})), Ok(PlayblastQuality::Fit1080p)));
        assert!(quality_param("t", &json!({"quality": "4k"})).is_err());
    }

    #[test]
    fn video_preset_param_accepts_valid_and_rejects_invalid() {
        assert_eq!(video_preset_param("t", &json!({"videoPreset": "fast"}), PlayblastQuality::Full).unwrap(), PlayblastVideoPreset::Fast);
        assert_eq!(
            video_preset_param("t", &json!({"videoPreset": "balanced"}), PlayblastQuality::Full).unwrap(),
            PlayblastVideoPreset::Balanced
        );
        assert_eq!(
            video_preset_param("t", &json!({"videoPreset": "HIGH"}), PlayblastQuality::Draft720p).unwrap(),
            PlayblastVideoPreset::High
        );
        assert_eq!(video_preset_param("t", &json!({}), PlayblastQuality::Draft720p).unwrap(), PlayblastVideoPreset::Fast);
        assert_eq!(video_preset_param("t", &json!({"videoPreset": null}), PlayblastQuality::Full).unwrap(), PlayblastVideoPreset::High);
        assert_eq!(
            video_preset_param("t", &json!({}), PlayblastQuality::Fit1080p).unwrap(),
            PlayblastVideoPreset::Balanced
        );
        assert!(video_preset_param("t", &json!({"videoPreset": "ultra"}), PlayblastQuality::Full).is_err());
        assert!(video_preset_param("t", &json!({"videoPreset": 42}), PlayblastQuality::Full).is_err());

        #[cfg(not(target_arch = "wasm32"))]
        {
            assert_eq!(PlayblastVideoPreset::Fast.ffmpeg_preset_and_crf(), ("veryfast", 22));
            assert_eq!(PlayblastVideoPreset::Balanced.ffmpeg_preset_and_crf(), ("faster", 19));
            assert_eq!(PlayblastVideoPreset::High.ffmpeg_preset_and_crf(), ("medium", 17));
        }
        assert_eq!(PlayblastQuality::Draft720p.resample_quality(PlayblastVideoPreset::High), CameraResampleQuality::Bicubic);
        assert_eq!(PlayblastQuality::Full.resample_quality(PlayblastVideoPreset::Fast), CameraResampleQuality::Bicubic);
        assert_eq!(
            PlayblastQuality::Fit1080p.resample_quality(PlayblastVideoPreset::Balanced),
            CameraResampleQuality::Bilinear
        );
    }
}
