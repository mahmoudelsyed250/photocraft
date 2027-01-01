//! Production animation preview export (`file.export.playblast`):
//! - Bounded-memory render -> encode streaming pipeline (`sync_channel(4)`) with LRU frame dedupe
//!   and dynamic RAM-budgeted batch parallelism (zero nested Rayon)
//! - Full 2D camera composition (`CameraCutTrack`, `eval_final_at` + Shake, Motion Blur, `ignore_camera`)
//!   with Bilinear (`Draft 720p`) and Bicubic (`Full Resolution`) resampling
//! - Streaming `f32` stereo audio mixdown with headroom, soft limiter, constant-power pan, and
//!   zero-drift cumulative sample timing for fractional FPS (`23.976`, `29.97`, `59.94`)
//! - Windows-hardened `ffmpeg` muxing (`CREATE_NO_WINDOW`, even dimensions for `nv12`/`yuv420p`) with
//!   clean `PNG Sequence + WAV` fallback when `ffmpeg` is absent, and partial-file cleanup on Cancel.

pub(crate) mod audio_mix;
mod burn_in;
pub(crate) mod ffmpeg;
mod sprite_sheet;

use std::path::Path;
#[cfg(any(not(target_arch = "wasm32"), test))]
use std::path::PathBuf;
use std::sync::Arc;

use photocraft_compose::camera::CameraResampleQuality;
use photocraft_doc::{CameraAspectPreset, Document};
use photocraft_geom::{Rect, Size};
use serde_json::{Value, json};

use crate::commands::CommandSpec;
use crate::jobs::JobCtx;
use crate::{EngineError, Result, Session};

pub use audio_mix::{cumulative_sample_at_frame, rational_fps, soft_limit_sample, stereo_pan_gains};
pub use burn_in::{
    BurnInConfig, BurnInFrameMeta, BurnInPlacement, BurnInPreset, BurnInSize, BurnInSlot, burn_in_bar_heights,
    burn_in_output_dimensions, format_slot_text, stamp_rgba8, today_date_string,
};
pub use ffmpeg::{
    AlphaVideoCodec, ResolvedVideoEncoder, VideoEncoderChoice, VideoStreamFormat, build_ffmpeg_fallback_command,
    ffmpeg_alpha_video_encoder_args, ffmpeg_video_encoder_args, hw_encoder_dimensions_supported, resolve_ffmpeg_path,
};
pub use sprite_sheet::{
    SpriteSheetConfig, SpriteSheetJsonFormat, SpriteSheetLayout, SpriteSheetPivotPreset, SpriteSheetPreview,
    estimate_sprite_sheet_preview,
};

const MAX_PLAYBLAST_FRAMES: usize = 10_000;
#[cfg(any(not(target_arch = "wasm32"), test))]
const CHUNKED_EXPORT_THRESHOLD_FRAMES: usize = 120;
#[cfg(any(not(target_arch = "wasm32"), test))]
const DEFAULT_EXPORT_CHUNK_FRAMES: usize = 100;
const MAX_EXPORT_CHUNK_FRAMES: usize = 2_000;
#[cfg(any(not(target_arch = "wasm32"), test))]
const CHUNK_MANIFEST_VERSION: u32 = 2;
const MAX_STATIC_FLATTEN_AREA: u64 = 64_000_000;
#[cfg(not(target_arch = "wasm32"))]
const STREAM_CHANNEL_CAPACITY: usize = 4;
#[cfg(not(target_arch = "wasm32"))]
const PREFETCH_CHANNEL_CAPACITY: usize = 16;
#[cfg(not(target_arch = "wasm32"))]
const PREFETCH_MAX_BYTES: usize = 64 * 1024 * 1024;
#[cfg(not(target_arch = "wasm32"))]
const PREFETCH_READY_LIMIT: usize = 32;
const DEDUPE_MAX_ENTRIES: usize = 24;
const DEDUPE_MAX_BYTES: usize = 64 * 1024 * 1024;
const BATCH_BUFFER_BUDGET_BYTES: usize = 128 * 1024 * 1024;
const MAX_BATCH_FRAMES: usize = 8;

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
    MovProRes4444,
    WebmVp9Alpha,
    Gif,
    Png,
    Jpg,
    Webp,
    SpriteSheet,
}

impl PlayblastFormat {
    fn parse(raw: &str) -> Option<Self> {
        match raw.to_ascii_lowercase().as_str() {
            "mp4" => Some(Self::Mp4),
            "mov" => Some(Self::Mov),
            "mov_prores4444" | "prores4444" => Some(Self::MovProRes4444),
            "webm_vp9" | "webm" => Some(Self::WebmVp9Alpha),
            "gif" => Some(Self::Gif),
            "png" => Some(Self::Png),
            "jpg" | "jpeg" => Some(Self::Jpg),
            "webp" => Some(Self::Webp),
            "spritesheet" | "sprite_sheet" => Some(Self::SpriteSheet),
            _ => None,
        }
    }

    pub fn ext(self) -> &'static str {
        match self {
            Self::Mp4 => "mp4",
            Self::Mov | Self::MovProRes4444 => "mov",
            Self::WebmVp9Alpha => "webm",
            Self::Gif => "gif",
            Self::Png | Self::SpriteSheet => "png",
            Self::Jpg => "jpg",
            Self::Webp => "webp",
        }
    }

    pub fn is_h264_video(self) -> bool {
        matches!(self, Self::Mp4 | Self::Mov)
    }

    pub fn is_alpha_video(self) -> bool {
        matches!(self, Self::MovProRes4444 | Self::WebmVp9Alpha)
    }

    pub fn alpha_codec(self) -> Option<AlphaVideoCodec> {
        match self {
            Self::MovProRes4444 => Some(AlphaVideoCodec::ProRes4444),
            Self::WebmVp9Alpha => Some(AlphaVideoCodec::Vp9Alpha),
            _ => None,
        }
    }

    pub fn is_video(self) -> bool {
        matches!(self, Self::Mp4 | Self::Mov | Self::MovProRes4444 | Self::WebmVp9Alpha)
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

    fn ffmpeg_preset_and_crf(self) -> (&'static str, u8) {
        match self {
            Self::Fast => ("veryfast", 22),
            Self::Balanced => ("faster", 19),
            Self::High => ("medium", 17),
        }
    }

    #[cfg(any(not(target_arch = "wasm32"), test))]
    fn as_str(self) -> &'static str {
        match self {
            Self::Fast => "fast",
            Self::Balanced => "balanced",
            Self::High => "high",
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

    #[cfg(any(not(target_arch = "wasm32"), test))]
    fn manifest_fields(self) -> (Option<String>, Option<f32>) {
        match self {
            Self::Draft720p => (Some("draft720p".into()), None),
            Self::Fit1080p => (Some("1080p".into()), None),
            Self::Full => (Some("full".into()), None),
            Self::Scale(s) => (None, Some(s)),
        }
    }
}

#[cfg(any(not(target_arch = "wasm32"), test))]
fn scale_to_milli(scale: Option<f32>) -> Option<u32> {
    scale.filter(|s| s.is_finite() && *s > 0.0).map(|s| (s * 1000.0).round() as u32)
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

fn encoder_param(cmd: &str, p: &Value) -> Result<VideoEncoderChoice> {
    let Some(v) = p.get("encoder").filter(|v| !v.is_null()) else {
        return Ok(VideoEncoderChoice::Auto);
    };
    let raw = v.as_str().ok_or_else(|| bad(cmd, format!("`encoder` must be a string, got {v}")))?;
    VideoEncoderChoice::parse(raw).ok_or_else(|| bad(cmd, format!("unsupported playblast `encoder`: `{raw}`")))
}

fn chunk_size_param(cmd: &str, p: &Value) -> Result<Option<usize>> {
    let Some(v) = p.get("chunkSize").filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let size = v
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .filter(|n| *n <= MAX_EXPORT_CHUNK_FRAMES)
        .ok_or_else(|| bad(cmd, format!("`chunkSize` must be an integer in 0..={MAX_EXPORT_CHUNK_FRAMES}, got {v}")))?;
    Ok(Some(size))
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum IgnoreCameraState {
    Unset,
    Uniform(bool),
    Mixed,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DepthPlaneState {
    Unset,
    Uniform(u32, bool),
    Mixed,
}

fn canonical_depth_key(z_depth: f32, maintain_size: bool) -> (u32, bool) {
    let z = photocraft_doc::clamp_depth_z(z_depth);
    let clean = if z == 0.0 { 0.0 } else { z };
    (clean.to_bits(), maintain_size)
}

#[derive(Clone, Copy)]
struct UnitSummary {
    is_static: bool,
    has_artboard: bool,
    has_knockout: bool,
    ignore_camera: IgnoreCameraState,
    depth_plane: DepthPlaneState,
    upper_flattenable: bool,
    depth_exceeded: bool,
}

impl UnitSummary {
    fn new() -> Self {
        Self {
            is_static: true,
            has_artboard: false,
            has_knockout: false,
            ignore_camera: IgnoreCameraState::Unset,
            depth_plane: DepthPlaneState::Unset,
            upper_flattenable: true,
            depth_exceeded: false,
        }
    }

    fn record_ignore_camera(&mut self, value: bool) {
        self.ignore_camera = match self.ignore_camera {
            IgnoreCameraState::Unset => IgnoreCameraState::Uniform(value),
            IgnoreCameraState::Uniform(prev) if prev == value => IgnoreCameraState::Uniform(prev),
            _ => IgnoreCameraState::Mixed,
        };
    }

    fn record_depth_plane(&mut self, z_depth: f32, maintain_size: bool) {
        let (z_bits, ms) = canonical_depth_key(z_depth, maintain_size);
        self.depth_plane = match self.depth_plane {
            DepthPlaneState::Unset => DepthPlaneState::Uniform(z_bits, ms),
            DepthPlaneState::Uniform(pz, pms) if pz == z_bits && pms == ms => DepthPlaneState::Uniform(pz, pms),
            _ => DepthPlaneState::Mixed,
        };
    }

    fn uniform_ignore_camera(&self) -> Option<bool> {
        match self.ignore_camera {
            IgnoreCameraState::Uniform(v) => Some(v),
            IgnoreCameraState::Unset | IgnoreCameraState::Mixed => None,
        }
    }

    fn uniform_depth_plane(&self) -> Option<(u32, bool)> {
        match self.depth_plane {
            DepthPlaneState::Uniform(z_bits, ms) => Some((z_bits, ms)),
            DepthPlaneState::Unset | DepthPlaneState::Mixed => None,
        }
    }

    fn bottom_candidate_depth(&self) -> Option<(u32, bool)> {
        if self.is_static
            && !self.has_artboard
            && !self.has_knockout
            && !self.depth_exceeded
            && self.uniform_ignore_camera() == Some(false)
        {
            self.uniform_depth_plane()
        } else {
            None
        }
    }

    fn upper_candidate_key(&self) -> Option<(bool, (u32, bool))> {
        if self.is_static && !self.has_artboard && !self.has_knockout && !self.depth_exceeded && self.upper_flattenable {
            Some((self.uniform_ignore_camera()?, self.uniform_depth_plane()?))
        } else {
            None
        }
    }
}

fn inspect_layer_tree(layer: &photocraft_doc::Layer, depth: usize, acc: &mut UnitSummary) {
    use photocraft_doc::{AdvancedBlending, BlendIf, BlendMode, Knockout, LayerContent, MAX_GROUP_DEPTH};

    if depth > MAX_GROUP_DEPTH {
        acc.depth_exceeded = true;
        acc.is_static = false;
        acc.upper_flattenable = false;
        return;
    }
    if layer.video.is_some()
        || layer.has_active_anim_fx()
        || layer.has_active_anim_motion()
        || layer.has_active_anim_puppet()
        || matches!(&layer.content, LayerContent::Smart(sm) if sm.precomp.is_some())
    {
        acc.is_static = false;
    }
    if layer.advanced.knockout != Knockout::None {
        acc.has_knockout = true;
    }
    acc.record_ignore_camera(layer.ignore_camera);
    acc.record_depth_plane(layer.z_depth, layer.maintain_size);

    let layer_upper_ok = layer.blend == BlendMode::Normal
        && !matches!(layer.content, LayerContent::Adjustment(_))
        && layer.excluded_channels == 0
        && layer.blend_if == BlendIf::default()
        && layer.advanced == AdvancedBlending::default();
    if !layer_upper_ok {
        acc.upper_flattenable = false;
    }

    if let LayerContent::Group(g) = &layer.content {
        if g.artboard.is_some() {
            acc.has_artboard = true;
        }
        for child in &g.children {
            inspect_layer_tree(child, depth + 1, acc);
        }
    }
}

fn partition_visible_clipping_units(layers: &[photocraft_doc::Layer]) -> Vec<(std::ops::Range<usize>, UnitSummary)> {
    let mut units = Vec::new();
    let mut i = 0;
    while i < layers.len() {
        let mut end = i + 1;
        while end < layers.len() && layers.get(end).is_some_and(|l| l.clipped) {
            end += 1;
        }
        if layers.get(i).is_some_and(|l| l.visible) {
            let mut summary = UnitSummary::new();
            if let Some(slice) = layers.get(i..end) {
                for l in slice {
                    inspect_layer_tree(l, 0, &mut summary);
                }
            }
            units.push((i..end, summary));
        }
        i = end;
    }
    units
}

enum SpanAction {
    Keep(std::ops::Range<usize>),
    Flatten {
        unit_start: usize,
        unit_end: usize,
        ignore_camera: bool,
        depth_plane: (u32, bool),
        is_bottom: bool,
    },
}

fn plan_static_spans(units: &[(std::ops::Range<usize>, UnitSummary)]) -> (Vec<SpanAction>, bool) {
    let mut plan = Vec::with_capacity(units.len());
    let mut i = 0;
    let mut emitted_any = false;
    let mut any_flattened = false;

    while i < units.len() {
        if !emitted_any
            && let Some(dp) = units.get(i).and_then(|u| u.1.bottom_candidate_depth())
        {
            let mut end = i + 1;
            while end < units.len() && units.get(end).and_then(|u| u.1.bottom_candidate_depth()) == Some(dp) {
                end += 1;
            }
            let above_has_knockout = units.get(end..).is_some_and(|rest| rest.iter().any(|u| u.1.has_knockout));
            if end - i >= 2 && !above_has_knockout {
                plan.push(SpanAction::Flatten {
                    unit_start: i,
                    unit_end: end,
                    ignore_camera: false,
                    depth_plane: dp,
                    is_bottom: true,
                });
                any_flattened = true;
                emitted_any = true;
                i = end;
                continue;
            }
        } else if emitted_any
            && let Some((ic, dp)) = units.get(i).and_then(|u| u.1.upper_candidate_key())
        {
            let mut end = i + 1;
            while end < units.len() && units.get(end).and_then(|u| u.1.upper_candidate_key()) == Some((ic, dp)) {
                end += 1;
            }
            if end - i >= 2 {
                plan.push(SpanAction::Flatten {
                    unit_start: i,
                    unit_end: end,
                    ignore_camera: ic,
                    depth_plane: dp,
                    is_bottom: false,
                });
                any_flattened = true;
                i = end;
                continue;
            }
        }

        if let Some((range, _)) = units.get(i) {
            plan.push(SpanAction::Keep(range.clone()));
            emitted_any = true;
        }
        i += 1;
    }
    (plan, any_flattened)
}

fn flatten_span_layers(
    doc: &Document,
    span_layers: Vec<photocraft_doc::Layer>,
    name: &str,
    ignore_camera: bool,
    depth_plane: (u32, bool),
) -> photocraft_doc::Layer {
    let fmt = doc.pixel_format();
    let mut sub_doc = Document::new("__playblast_span", doc.size, doc.mode, doc.depth);
    sub_doc.icc_profile = doc.icc_profile.clone();
    sub_doc.global_light = doc.global_light;
    sub_doc.patterns = doc.patterns.clone();
    sub_doc.layers = span_layers;

    let surf = photocraft_compose::flatten_to_surface(&sub_doc, fmt, None);
    let mut flat = photocraft_doc::Layer::raster(name, fmt);
    flat.content = photocraft_doc::LayerContent::Raster(surf);
    flat.ignore_camera = ignore_camera;
    flat.z_depth = f32::from_bits(depth_plane.0);
    flat.maintain_size = depth_plane.1;
    flat
}

/// Pre-flattens eligible contiguous static layer spans on an export snapshot once before rendering.
fn flatten_static_spans_for_export(doc: &mut Document) {
    if doc.mode != photocraft_doc::ColorMode::Rgb
        || !doc.channels.is_empty()
        || doc.size.area() > MAX_STATIC_FLATTEN_AREA
        || doc.layers.len() < 2
    {
        return;
    }
    let units = partition_visible_clipping_units(&doc.layers);
    let (plan, any_flattened) = plan_static_spans(&units);
    if !any_flattened {
        return;
    }

    let mut slots: Vec<Option<photocraft_doc::Layer>> = std::mem::take(&mut doc.layers).into_iter().map(Some).collect();
    let mut out = Vec::with_capacity(plan.len());
    for action in plan {
        match action {
            SpanAction::Keep(range) => {
                for idx in range {
                    if let Some(layer) = slots.get_mut(idx).and_then(Option::take) {
                        out.push(layer);
                    }
                }
            }
            SpanAction::Flatten { unit_start, unit_end, ignore_camera, depth_plane, is_bottom } => {
                let mut span_layers = Vec::new();
                if let Some(slice) = units.get(unit_start..unit_end) {
                    for (range, _) in slice {
                        for idx in range.clone() {
                            if let Some(layer) = slots.get_mut(idx).and_then(Option::take) {
                                span_layers.push(layer);
                            }
                        }
                    }
                }
                let name = if is_bottom { "__playblast_static_bg" } else { "__playblast_static_fg" };
                out.push(flatten_span_layers(doc, span_layers, name, ignore_camera, depth_plane));
            }
        }
    }
    doc.layers = out;
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn playblast_pool() -> Option<&'static rayon::ThreadPool> {
    static POOL: std::sync::OnceLock<Option<rayon::ThreadPool>> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        let avail = std::thread::available_parallelism().map(usize::from).unwrap_or(4);
        let threads = if avail >= 8 { avail - 2 } else { avail.saturating_sub(1).max(1) };
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("pc-playblast-{i}"))
            .build()
            .ok()
    })
    .as_ref()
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

#[derive(Clone, Copy)]
pub(super) struct FrameRenderOpts {
    pub(super) out_w: u32,
    pub(super) out_h: u32,
    pub(super) use_camera: bool,
    pub(super) resample: CameraResampleQuality,
    pub(super) fmt: PlayblastFormat,
    pub(super) quality: PlayblastQuality,
    pub(super) video_preset: PlayblastVideoPreset,
}

impl FrameRenderOpts {
    pub(super) fn from_cfg(cfg: &PlayblastJobConfig) -> Self {
        Self {
            out_w: cfg.content_w,
            out_h: cfg.content_h,
            use_camera: cfg.use_camera,
            resample: cfg.quality.resample_quality(cfg.video_preset),
            fmt: cfg.fmt,
            quality: cfg.quality,
            video_preset: cfg.video_preset,
        }
    }
}

fn export_linked_divisor(doc: &Document, frame: usize, out_w: u32, out_h: u32, use_camera: bool) -> u8 {
    let doc_w = f64::from(doc.size.width.max(1));
    let doc_h = f64::from(doc.size.height.max(1));
    let fps = doc.timeline.as_ref().map(|t| t.fps).filter(|f| f.is_finite() && *f > 0.0).unwrap_or(24.0);
    let cam_zoom = if use_camera
        && let Some(cam) = doc.active_camera_at(frame).filter(|c| c.enabled)
    {
        let z = f64::from(cam.eval_final_at(frame, fps).zoom);
        if z.is_finite() && z > 0.0 { z } else { 1.0 }
    } else {
        1.0
    };
    let effective_scale = (f64::from(out_w) / doc_w).max(f64::from(out_h) / doc_h) * cam_zoom;
    if effective_scale <= 0.28 {
        4
    } else if effective_scale <= 0.55 {
        2
    } else {
        1
    }
}

fn export_linked_high_quality(div: u8, fmt: PlayblastFormat, quality: PlayblastQuality, video_preset: PlayblastVideoPreset) -> bool {
    div == 1 && (video_preset == PlayblastVideoPreset::High || (!fmt.is_video() && matches!(quality, PlayblastQuality::Full)))
}

#[cfg(not(target_arch = "wasm32"))]
fn collect_layer_linked_paths_at(
    doc: &Document,
    layers: &[photocraft_doc::Layer],
    frame: usize,
    depth: usize,
    seen: &mut std::collections::HashSet<PathBuf>,
    out: &mut Vec<PathBuf>,
) {
    if depth > photocraft_doc::MAX_GROUP_DEPTH {
        return;
    }
    for l in layers {
        if !doc.props_at(l, frame).visible {
            continue;
        }
        if let Some(v) = &l.video
            && let Some(seq) = &v.linked
            && !v.is_empty()
            && (v.show_altered || v.original_frames.is_none())
            && let Some(at) = v.resolved_source_frame(frame)
            && let Some(idx) = v.cel_at(at).and_then(|cid| v.cel(cid)).and_then(|c| c.linked_index)
            && let Some(path) = crate::linked_seq_cache::linked_frame_path(seq, idx)
            && seen.insert(path.clone())
        {
            out.push(path);
        }
        if let Some(ch) = l.children() {
            collect_layer_linked_paths_at(doc, ch, frame, depth + 1, seen, out);
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn collect_linked_prefetch_paths(doc: &Document, from: usize, to: usize) -> Vec<PathBuf> {
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for f in from..=to {
        collect_layer_linked_paths_at(doc, &doc.layers, f, 0, &mut seen, &mut out);
    }
    out
}

#[cfg(not(target_arch = "wasm32"))]
struct PrefetchConsumerState {
    rx: Option<std::sync::mpsc::Receiver<(PathBuf, Vec<u8>)>>,
    ready: std::collections::HashMap<PathBuf, Vec<u8>>,
    order: std::collections::VecDeque<PathBuf>,
    ready_bytes: usize,
}

/// Bounded single-thread SSD prefetcher (`pc-playblast-io`) that reads upcoming linked sequence
/// frame bytes ahead of decoding while keeping buffered memory capped at ~64 MiB.
#[cfg(not(target_arch = "wasm32"))]
pub(super) struct LinkedFilePrefetcher {
    consumer: std::sync::Mutex<PrefetchConsumerState>,
    budget: Arc<(std::sync::Mutex<usize>, std::sync::Condvar)>,
    stop: Arc<std::sync::atomic::AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

#[cfg(not(target_arch = "wasm32"))]
impl LinkedFilePrefetcher {
    fn read_disk_file(path: &Path) -> Result<Vec<u8>> {
        crate::allocation::read_file_within(path, crate::animation_sequence_cmds::MAX_SINGLE_FILE_BYTES)
            .map_err(|e| EngineError::Other(format!("read `{}`: {e}", path.display())))
    }

    fn release_budget(budget: &(std::sync::Mutex<usize>, std::sync::Condvar), bytes: usize) {
        let (lock, cvar) = budget;
        let mut used = lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        *used = used.saturating_sub(bytes);
        cvar.notify_all();
    }

    fn wait_for_budget(
        budget: &(std::sync::Mutex<usize>, std::sync::Condvar),
        stop: &std::sync::atomic::AtomicBool,
        ctx: &JobCtx,
    ) -> bool {
        use std::sync::atomic::Ordering;

        let (lock, cvar) = budget;
        let mut used = lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        while *used >= PREFETCH_MAX_BYTES {
            if stop.load(Ordering::Acquire) || ctx.cancelled() {
                return false;
            }
            let (guard, _) = cvar
                .wait_timeout(used, std::time::Duration::from_millis(25))
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            used = guard;
        }
        !stop.load(Ordering::Acquire) && !ctx.cancelled()
    }

    fn io_worker_loop(
        paths: Vec<PathBuf>,
        tx: &std::sync::mpsc::SyncSender<(PathBuf, Vec<u8>)>,
        budget: &(std::sync::Mutex<usize>, std::sync::Condvar),
        stop: &std::sync::atomic::AtomicBool,
        ctx: &JobCtx,
    ) {
        for path in paths {
            if !Self::wait_for_budget(budget, stop, ctx) {
                break;
            }
            let Ok(bytes) = Self::read_disk_file(&path) else {
                continue;
            };
            let len = bytes.len();
            {
                let (lock, _) = budget;
                let mut used = lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                *used = used.saturating_add(len);
            }
            if tx.send((path, bytes)).is_err() {
                Self::release_budget(budget, len);
                break;
            }
        }
    }

    pub(super) fn start(doc: &Document, from: usize, to: usize, ctx: &JobCtx) -> Option<Self> {
        let paths = collect_linked_prefetch_paths(doc, from, to);
        if paths.is_empty() {
            return None;
        }
        let (tx, rx) = std::sync::mpsc::sync_channel::<(PathBuf, Vec<u8>)>(PREFETCH_CHANNEL_CAPACITY);
        let budget = Arc::new((std::sync::Mutex::new(0usize), std::sync::Condvar::new()));
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let bg_budget = Arc::clone(&budget);
        let bg_stop = Arc::clone(&stop);
        let bg_ctx = ctx.clone();

        let handle = std::thread::Builder::new()
            .name("pc-playblast-io".into())
            .spawn(move || Self::io_worker_loop(paths, &tx, &bg_budget, &bg_stop, &bg_ctx))
            .ok();
        let rx_opt = if handle.is_some() { Some(rx) } else { None };
        Some(Self {
            consumer: std::sync::Mutex::new(PrefetchConsumerState {
                rx: rx_opt,
                ready: std::collections::HashMap::new(),
                order: std::collections::VecDeque::new(),
                ready_bytes: 0,
            }),
            budget,
            stop,
            handle,
        })
    }

    fn evict_excess_ready(state: &mut PrefetchConsumerState, budget: &(std::sync::Mutex<usize>, std::sync::Condvar)) {
        let mut freed = 0usize;
        while state.ready.len() > PREFETCH_READY_LIMIT
            || (state.ready.len() > 1 && state.ready_bytes > PREFETCH_MAX_BYTES / 2)
        {
            let Some(old_path) = state.order.pop_front() else {
                break;
            };
            if let Some(old_bytes) = state.ready.remove(&old_path) {
                let len = old_bytes.len();
                state.ready_bytes = state.ready_bytes.saturating_sub(len);
                freed = freed.saturating_add(len);
            }
        }
        if freed > 0 {
            Self::release_budget(budget, freed);
        }
    }

    fn take_ready(&self, path: &Path) -> Option<Vec<u8>> {
        let mut state = self.consumer.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(bytes) = state.ready.remove(path) {
            let len = bytes.len();
            state.ready_bytes = state.ready_bytes.saturating_sub(len);
            Self::release_budget(&self.budget, len);
            return Some(bytes);
        }
        let mut drained = Vec::new();
        if let Some(rx) = state.rx.as_ref() {
            while let Ok(item) = rx.try_recv() {
                drained.push(item);
            }
        }
        let mut found = None;
        for (p, data) in drained {
            if found.is_none() && p == path {
                Self::release_budget(&self.budget, data.len());
                found = Some(data);
            } else {
                let len = data.len();
                if let Some(prev) = state.ready.insert(p.clone(), data) {
                    state.ready_bytes = state.ready_bytes.saturating_sub(prev.len());
                    Self::release_budget(&self.budget, prev.len());
                }
                state.ready_bytes = state.ready_bytes.saturating_add(len);
                state.order.push_back(p);
            }
        }
        Self::evict_excess_ready(&mut state, &self.budget);
        found
    }

    fn take_or_read(&self, path: &Path) -> Result<Vec<u8>> {
        if let Some(bytes) = self.take_ready(path) {
            return Ok(bytes);
        }
        Self::read_disk_file(path)
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for LinkedFilePrefetcher {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Release);
        {
            let mut state = self.consumer.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            state.rx.take();
            state.ready.clear();
            state.order.clear();
            state.ready_bytes = 0;
        }
        {
            let (lock, cvar) = &*self.budget;
            let mut used = lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            *used = 0;
            cvar.notify_all();
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(any(not(target_arch = "wasm32"), test))]
fn camera_track_is_trivial_always(track: &photocraft_doc::CameraTrack) -> bool {
    if !track.enabled {
        return true;
    }
    if track.has_shake()
        || track.motion_blur.enabled
        || track.multiplane.enabled
        || track.post_fx.is_active()
        || track.has_active_particles()
        || track.has_any_fx_keys()
        || track.aspect_preset != CameraAspectPreset::MatchCanvas
    {
        return false;
    }
    track.base_pose.is_identity()
        && track.keys.iter().all(|k| {
            k.x.abs() < 1e-4 && k.y.abs() < 1e-4 && (k.zoom - 1.0).abs() < 1e-4 && k.rotation.abs() < 1e-4
        })
        && track.channel_tracks.iter().all(|(&ch, tr)| {
            let (def, _, _) = ch.bounds();
            tr.keys.iter().all(|k| (k.value - def).abs() < 1e-4)
        })
}

#[cfg(any(not(target_arch = "wasm32"), test))]
fn layer_video_is_fast_rgba8_eligible(v: &photocraft_doc::VideoData) -> bool {
    use photocraft_color::PixelFormat;
    use photocraft_doc::BlendMode;

    if v.overrides.frames.values().any(|ov| ov.blend.is_some_and(|b| b != BlendMode::Normal)) {
        return false;
    }
    if !v.cels.iter().all(|c| c.surface.format() == PixelFormat::RGBA8) {
        return false;
    }
    if v.original_frames.as_ref().is_some_and(|fs| fs.iter().any(|s| s.format() != PixelFormat::RGBA8)) {
        return false;
    }
    if let Some(seq) = &v.linked
        && crate::linked_seq_cache::is_pure_translation(seq.transform).is_none()
    {
        return false;
    }
    true
}

#[cfg(any(not(target_arch = "wasm32"), test))]
fn layer_is_fast_rgba8_eligible(layer: &photocraft_doc::Layer) -> bool {
    use photocraft_color::PixelFormat;
    use photocraft_doc::{AdvancedBlending, BlendIf, BlendMode, LayerContent};

    let could_be_visible = layer.visible
        || layer
            .video
            .as_ref()
            .is_some_and(|v| v.overrides.frames.values().any(|ov| ov.visible == Some(true)));
    if !could_be_visible {
        return true;
    }
    let LayerContent::Raster(surf) = &layer.content else {
        return false;
    };
    if surf.format() != PixelFormat::RGBA8 {
        return false;
    }
    if layer.blend != BlendMode::Normal
        || layer.clipped
        || layer.mask.is_some()
        || layer.vector_mask.is_some()
        || (layer.effects.enabled && !layer.effects.items.is_empty())
        || layer.excluded_channels != 0
        || layer.blend_if != BlendIf::default()
        || layer.advanced != AdvancedBlending::default()
        || layer.has_active_anim_fx()
        || layer.has_active_anim_motion()
        || layer.has_active_anim_puppet()
    {
        return false;
    }
    layer.video.as_ref().is_none_or(layer_video_is_fast_rgba8_eligible)
}

#[cfg(any(not(target_arch = "wasm32"), test))]
fn is_fast_rgba8_eligible(doc: &Document, opts: FrameRenderOpts) -> bool {
    use photocraft_color::{ColorMode, SampleType};

    if doc.mode != ColorMode::Rgb || doc.depth != SampleType::U8 || !doc.channels.is_empty() {
        return false;
    }
    if doc.size.width == 0 || doc.size.height == 0 {
        return false;
    }
    if opts.out_w < doc.size.width
        || opts.out_h < doc.size.height
        || opts.out_w.saturating_sub(doc.size.width) > 1
        || opts.out_h.saturating_sub(doc.size.height) > 1
    {
        return false;
    }
    if opts.use_camera
        && doc.cameras.as_ref().is_some_and(|rig| !rig.tracks.iter().all(camera_track_is_trivial_always))
    {
        return false;
    }
    doc.layers.iter().all(layer_is_fast_rgba8_eligible)
}

#[cfg(any(not(target_arch = "wasm32"), test))]
#[inline]
fn div255_round(x: u32) -> u32 {
    let t = x + 128;
    (t + (t >> 8)) >> 8
}

#[cfg(any(not(target_arch = "wasm32"), test))]
#[inline]
fn blend_pixel_rgba8(dst: &mut [u8; 4], src: [u8; 4], op_q16: u32) {
    let sa = if op_q16 >= 65_536 {
        u32::from(src[3])
    } else {
        (u32::from(src[3]) * op_q16 + 32_768) >> 16
    };
    if sa == 0 {
        return;
    }
    if sa == 255 {
        *dst = [src[0], src[1], src[2], 255];
        return;
    }
    let da = u32::from(dst[3]);
    if da == 255 {
        let inv = 255 - sa;
        dst[0] = div255_round(u32::from(src[0]) * sa + u32::from(dst[0]) * inv) as u8;
        dst[1] = div255_round(u32::from(src[1]) * sa + u32::from(dst[1]) * inv) as u8;
        dst[2] = div255_round(u32::from(src[2]) * sa + u32::from(dst[2]) * inv) as u8;
        return;
    }
    if da == 0 {
        *dst = [src[0], src[1], src[2], sa as u8];
        return;
    }
    let sa_w = sa * 255;
    let da_w = da * (255 - sa);
    let out_a_w = sa_w + da_w;
    let half = out_a_w >> 1;
    dst[0] = ((u32::from(src[0]) * sa_w + u32::from(dst[0]) * da_w + half) / out_a_w).min(255) as u8;
    dst[1] = ((u32::from(src[1]) * sa_w + u32::from(dst[1]) * da_w + half) / out_a_w).min(255) as u8;
    dst[2] = ((u32::from(src[2]) * sa_w + u32::from(dst[2]) * da_w + half) / out_a_w).min(255) as u8;
    dst[3] = div255_round(out_a_w).min(255) as u8;
}

#[cfg(any(not(target_arch = "wasm32"), test))]
struct FastRgba8Canvas<'a> {
    pixels: &'a mut [u8],
    out_w: usize,
    doc_w: i32,
    doc_h: i32,
}

#[cfg(any(not(target_arch = "wasm32"), test))]
fn blend_row_rgba8(dst_row: &mut [u8], src_row: &[u8], op_q16: u32, opaque_src: bool) {
    if opaque_src && op_q16 >= 65_536 {
        let len = dst_row.len().min(src_row.len());
        if let (Some(d), Some(s)) = (dst_row.get_mut(..len), src_row.get(..len)) {
            d.copy_from_slice(s);
        }
        return;
    }
    for (dst_px, &src_px) in dst_row.as_chunks_mut::<4>().0.iter_mut().zip(src_row.as_chunks::<4>().0) {
        blend_pixel_rgba8(dst_px, src_px, op_q16);
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn composite_flat_rgba8_frame(
    canvas: &mut FastRgba8Canvas<'_>,
    flat: &crate::linked_seq_cache::FlatRgba8Frame,
    eff_op: f32,
) {
    let fw = i32::try_from(flat.width).unwrap_or(0);
    let fh = i32::try_from(flat.height).unwrap_or(0);
    if fw <= 0 || fh <= 0 {
        return;
    }
    let x0 = flat.ox.max(0);
    let y0 = flat.oy.max(0);
    let x1 = flat.ox.saturating_add(fw).min(canvas.doc_w);
    let y1 = flat.oy.saturating_add(fh).min(canvas.doc_h);
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    let op_q16 = if eff_op >= 0.999 { 65_536 } else { (eff_op * 65_536.0 + 0.5) as u32 };
    let opaque_src = !flat.has_alpha;
    let span_bytes = (x1 - x0) as usize * 4;
    let src_stride = flat.width as usize * 4;
    let dst_stride = canvas.out_w * 4;
    let src_x_off = (x0 - flat.ox) as usize * 4;
    let dst_x_off = x0 as usize * 4;

    for y in y0..y1 {
        let sy = (y - flat.oy) as usize;
        let src_start = sy * src_stride + src_x_off;
        let dst_start = y as usize * dst_stride + dst_x_off;
        if let (Some(src_row), Some(dst_row)) = (
            flat.pixels.get(src_start..src_start + span_bytes),
            canvas.pixels.get_mut(dst_start..dst_start + span_bytes),
        ) {
            blend_row_rgba8(dst_row, src_row, op_q16, opaque_src);
        }
    }
}

#[cfg(any(not(target_arch = "wasm32"), test))]
fn composite_tile_bytes(canvas: &mut FastRgba8Canvas<'_>, tx0: i32, ty0: i32, tile_bytes: &[u8], op_q16: u32) {
    let ts = photocraft_geom::TILE_SIZE;
    let x0 = tx0.max(0);
    let y0 = ty0.max(0);
    let x1 = tx0.saturating_add(ts).min(canvas.doc_w);
    let y1 = ty0.saturating_add(ts).min(canvas.doc_h);
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    let span_bytes = (x1 - x0) as usize * 4;
    let tile_stride = ts as usize * 4;
    let dst_stride = canvas.out_w * 4;
    let src_x_off = (x0 - tx0) as usize * 4;
    let dst_x_off = x0 as usize * 4;

    for y in y0..y1 {
        let sy = (y - ty0) as usize;
        let src_start = sy * tile_stride + src_x_off;
        let dst_start = y as usize * dst_stride + dst_x_off;
        if let (Some(src_row), Some(dst_row)) = (
            tile_bytes.get(src_start..src_start + span_bytes),
            canvas.pixels.get_mut(dst_start..dst_start + span_bytes),
        ) {
            blend_row_rgba8(dst_row, src_row, op_q16, false);
        }
    }
}

#[cfg(any(not(target_arch = "wasm32"), test))]
fn composite_solid_tile(canvas: &mut FastRgba8Canvas<'_>, tx0: i32, ty0: i32, px: [u8; 4], op_q16: u32) {
    let ts = photocraft_geom::TILE_SIZE;
    let x0 = tx0.max(0);
    let y0 = ty0.max(0);
    let x1 = tx0.saturating_add(ts).min(canvas.doc_w);
    let y1 = ty0.saturating_add(ts).min(canvas.doc_h);
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    let span_bytes = (x1 - x0) as usize * 4;
    let dst_stride = canvas.out_w * 4;
    let dst_x_off = x0 as usize * 4;

    for y in y0..y1 {
        let dst_start = y as usize * dst_stride + dst_x_off;
        if let Some(dst_row) = canvas.pixels.get_mut(dst_start..dst_start + span_bytes) {
            for dst_px in dst_row.as_chunks_mut::<4>().0 {
                blend_pixel_rgba8(dst_px, px, op_q16);
            }
        }
    }
}

#[cfg(any(not(target_arch = "wasm32"), test))]
fn composite_surface_rgba8(canvas: &mut FastRgba8Canvas<'_>, surf: &photocraft_raster::Surface, eff_op: f32) {
    let op_q16 = if eff_op >= 0.999 { 65_536 } else { (eff_op * 65_536.0 + 0.5) as u32 };
    let ts = photocraft_geom::TILE_SIZE;
    let default_opaque_px = match surf.default_bytes() {
        &[r, g, b, a] if a > 0 => Some([r, g, b, a]),
        _ => None,
    };
    if let Some(def_px) = default_opaque_px {
        let stored: std::collections::HashMap<photocraft_geom::TileCoord, &Arc<photocraft_raster::Tile>> =
            surf.tiles().map(|(&c, t)| (c, t)).collect();
        let tiles_x = (canvas.doc_w.max(0) as u32).div_ceil(ts as u32) as i32;
        let tiles_y = (canvas.doc_h.max(0) as u32).div_ceil(ts as u32) as i32;
        for ty in 0..tiles_y {
            for tx in 0..tiles_x {
                let tc = photocraft_geom::TileCoord::new(tx, ty);
                if let Some(tile) = stored.get(&tc) {
                    let bytes = tile.bytes();
                    composite_tile_bytes(canvas, tx * ts, ty * ts, &bytes, op_q16);
                } else {
                    composite_solid_tile(canvas, tx * ts, ty * ts, def_px, op_q16);
                }
            }
        }
        return;
    }
    for (tc, tile) in surf.tiles() {
        let tx0 = tc.tx.saturating_mul(ts);
        let ty0 = tc.ty.saturating_mul(ts);
        if tx0 >= canvas.doc_w || ty0 >= canvas.doc_h || tx0 + ts <= 0 || ty0 + ts <= 0 {
            continue;
        }
        let bytes = tile.bytes();
        composite_tile_bytes(canvas, tx0, ty0, &bytes, op_q16);
    }
}

#[cfg(any(not(target_arch = "wasm32"), test))]
fn edge_replicate_rgba8(pixels: &mut [u8], doc_w: u32, doc_h: u32, out_w: u32, out_h: u32) {
    let dw = doc_w as usize;
    let dh = doc_h as usize;
    let ow = out_w as usize;
    let oh = out_h as usize;
    if dw == 0 || dh == 0 || (dw >= ow && dh >= oh) {
        return;
    }
    let row_bytes = ow * 4;
    if ow > dw {
        for y in 0..dh.min(oh) {
            let row_start = y * row_bytes;
            let edge_start = row_start + (dw - 1) * 4;
            let edge = match pixels.get(edge_start..edge_start + 4) {
                Some(&[r, g, b, a]) => [r, g, b, a],
                _ => continue,
            };
            if let Some(tail) = pixels.get_mut(row_start + dw * 4..row_start + row_bytes) {
                for px in tail.as_chunks_mut::<4>().0 {
                    *px = edge;
                }
            }
        }
    }
    if oh > dh {
        let src_start = (dh - 1) * row_bytes;
        for y in dh..oh {
            let dst_start = y * row_bytes;
            if dst_start + row_bytes <= pixels.len() && src_start + row_bytes <= pixels.len() {
                pixels.copy_within(src_start..src_start + row_bytes, dst_start);
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn composite_linked_flat_layer(
    canvas: &mut FastRgba8Canvas<'_>,
    seq: &photocraft_doc::LinkedSequence,
    file_index: u32,
    doc_size: Size,
    doc_is_srgb: bool,
    eff_op: f32,
    prefetcher: Option<&LinkedFilePrefetcher>,
) -> bool {
    let Some(path) = crate::linked_seq_cache::linked_frame_path(seq, file_index) else {
        return false;
    };
    let bytes_res = match prefetcher {
        Some(pf) => pf.take_or_read(&path),
        None => LinkedFilePrefetcher::read_disk_file(&path),
    };
    let Ok(bytes) = bytes_res else {
        return false;
    };
    let Ok(Some(flat)) = crate::linked_seq_cache::decode_linked_flat_rgba8_from_bytes(&bytes, &path, seq, doc_size, 1, doc_is_srgb) else {
        return false;
    };
    composite_flat_rgba8_frame(canvas, &flat, eff_op);
    true
}

#[cfg(any(not(target_arch = "wasm32"), test))]
fn composite_fast_layer(
    canvas: &mut FastRgba8Canvas<'_>,
    doc: &Document,
    layer: &photocraft_doc::Layer,
    frame: usize,
    #[cfg(not(target_arch = "wasm32"))] doc_is_srgb: bool,
    #[cfg(not(target_arch = "wasm32"))] prefetcher: Option<&LinkedFilePrefetcher>,
) -> bool {
    let props = doc.props_at(layer, frame);
    if !props.visible {
        return true;
    }
    let fill_op = if layer.fill_opacity.is_finite() { layer.fill_opacity.clamp(0.0, 1.0) } else { 1.0 };
    let eff_op = (props.opacity * fill_op).clamp(0.0, 1.0);
    if eff_op <= 0.0 {
        return true;
    }
    if let Some(v) = &layer.video
        && !v.is_empty()
    {
        let Some(at) = v.resolved_source_frame(frame) else {
            return true;
        };
        if !v.show_altered && v.original_frames.is_some() {
            if let Some(surf) = v.original_frames.as_ref().and_then(|fs| fs.get(at)) {
                composite_surface_rgba8(canvas, surf, eff_op);
            }
            return true;
        }
        let Some(cel) = v.cel_at(at).and_then(|cid| v.cel(cid)) else {
            return true;
        };
        if let (Some(idx), Some(seq)) = (cel.linked_index, v.linked.as_ref()) {
            #[cfg(not(target_arch = "wasm32"))]
            return composite_linked_flat_layer(
                canvas,
                seq,
                idx,
                doc.size,
                doc_is_srgb,
                eff_op,
                prefetcher,
            );
            #[cfg(target_arch = "wasm32")]
            {
                let _ = (idx, seq);
                return false;
            }
        }
        composite_surface_rgba8(canvas, &cel.surface, eff_op);
        return true;
    }
    if let photocraft_doc::LayerContent::Raster(surf) = &layer.content {
        composite_surface_rgba8(canvas, surf, eff_op);
        return true;
    }
    false
}

#[cfg(any(not(target_arch = "wasm32"), test))]
fn try_composite_fast_rgba8(
    doc: &Document,
    frame: usize,
    opts: FrameRenderOpts,
    opaque_white_bg: bool,
    #[cfg(not(target_arch = "wasm32"))] prefetcher: Option<&LinkedFilePrefetcher>,
) -> Option<Vec<u8>> {
    let total_bytes = (opts.out_w as usize).checked_mul(opts.out_h as usize)?.checked_mul(4)?;
    let fill = if opaque_white_bg { 255u8 } else { 0u8 };
    let mut pixels = vec![fill; total_bytes];
    let mut canvas = FastRgba8Canvas {
        pixels: &mut pixels,
        out_w: opts.out_w as usize,
        doc_w: i32::try_from(doc.size.width).ok()?,
        doc_h: i32::try_from(doc.size.height).ok()?,
    };
    #[cfg(not(target_arch = "wasm32"))]
    let doc_is_srgb = crate::linked_seq_cache::doc_is_srgb(doc);
    for layer in &doc.layers {
        #[cfg(not(target_arch = "wasm32"))]
        let ok = composite_fast_layer(&mut canvas, doc, layer, frame, doc_is_srgb, prefetcher);
        #[cfg(target_arch = "wasm32")]
        let ok = composite_fast_layer(&mut canvas, doc, layer, frame);
        if !ok {
            return None;
        }
    }
    edge_replicate_rgba8(&mut pixels, doc.size.width, doc.size.height, opts.out_w, opts.out_h);
    Some(pixels)
}

#[cfg(not(target_arch = "wasm32"))]
fn prepare_playblast_doc_with_prefetch<'a>(
    base: &'a Document,
    frame: usize,
    opts: FrameRenderOpts,
    prefetcher: Option<&LinkedFilePrefetcher>,
) -> photocraft_doc::FrameAt<'a> {
    let mut resolved = if base.has_animated_precomps() && !base.has_video_layers() {
        photocraft_doc::FrameAt::Owned(Box::new(base.clone()))
    } else {
        base.frame_at(frame)
    };
    if let photocraft_doc::FrameAt::Owned(ref mut doc) = resolved {
        if base.has_video_layers() {
            let div = export_linked_divisor(base, frame, opts.out_w, opts.out_h, opts.use_camera);
            let hq = export_linked_high_quality(div, opts.fmt, opts.quality, opts.video_preset);
            if let Some(pf) = prefetcher {
                crate::video_cmds::resolve_linked_layers_for_export_with_reader(doc, frame, div, hq, &|p| pf.take_or_read(p));
            } else {
                crate::video_cmds::resolve_linked_layers_for_export(doc, frame, div, hq);
            }
        }
        if base.has_animated_precomps() {
            crate::smart_cmds::sync_precomps_at_frame(doc, frame);
        }
    }
    resolved
}

#[cfg(any(target_arch = "wasm32", test))]
fn prepare_playblast_doc(base: &Document, frame: usize, opts: FrameRenderOpts) -> photocraft_doc::FrameAt<'_> {
    let mut resolved = if base.has_animated_precomps() && !base.has_video_layers() {
        photocraft_doc::FrameAt::Owned(Box::new(base.clone()))
    } else {
        base.frame_at(frame)
    };
    if let photocraft_doc::FrameAt::Owned(ref mut doc) = resolved {
        if base.has_video_layers() {
            let div = export_linked_divisor(base, frame, opts.out_w, opts.out_h, opts.use_camera);
            let hq = export_linked_high_quality(div, opts.fmt, opts.quality, opts.video_preset);
            crate::video_cmds::resolve_linked_layers_for_export(doc, frame, div, hq);
        }
        if base.has_animated_precomps() {
            crate::smart_cmds::sync_precomps_at_frame(doc, frame);
        }
    }
    resolved
}

fn compose_playblast_frame(
    base: &Document,
    resolved_doc: &Document,
    frame: usize,
    opts: FrameRenderOpts,
) -> photocraft_compose::Buffer {
    let fps = base.timeline.as_ref().map_or(24.0, |t| t.fps);
    let cam = if opts.use_camera { base.active_camera_at(frame).filter(|c| c.enabled) } else { None };
    let buf = match cam {
        None => photocraft_compose::render_reduced_at_frame(resolved_doc, opts.out_w, opts.out_h, frame),
        Some(track) => {
            let is_trivial = !track.has_shake()
                && !track.motion_blur.enabled
                && !track.multiplane.enabled
                && !track.eval_post_fx_at(frame).is_active()
                && !track.has_active_particles_at(frame)
                && track.aspect_preset == CameraAspectPreset::MatchCanvas
                && track.eval_base_at(frame, fps).is_identity();
            if is_trivial
                && (opts.resample == CameraResampleQuality::Bilinear
                    || (opts.out_w == base.size.width && opts.out_h == base.size.height))
            {
                photocraft_compose::render_reduced_at_frame(resolved_doc, opts.out_w, opts.out_h, frame)
            } else {
                photocraft_compose::camera::render_camera_frame_with_quality(
                    resolved_doc,
                    track,
                    frame,
                    fps,
                    opts.out_w,
                    opts.out_h,
                    opts.resample,
                )
            }
        }
    };
    fit_buffer_to_dimensions(buf, opts.out_w, opts.out_h)
}

#[cfg(any(target_arch = "wasm32", test))]
fn render_playblast_frame_with_opts(base: &Document, frame: usize, opts: FrameRenderOpts) -> photocraft_compose::Buffer {
    let resolved = prepare_playblast_doc(base, frame, opts);
    compose_playblast_frame(base, resolved.doc(), frame, opts)
}

/// Renders one document frame for Shot Sequencer (disk proxy or full-res export) using the full
/// Playblast pipeline (2D Camera pan/zoom/shake/Motion Blur/2.5D Multiplane/Post-FX/Particles,
/// linked sequences, and animated precomps), falling back to `render_reduced_at_frame` when no
/// active camera is enabled.
pub(crate) fn render_doc_frame_for_sequencer(
    base: &Document,
    frame: usize,
    out_w: u32,
    out_h: u32,
    use_camera: bool,
    bicubic: bool,
) -> photocraft_compose::Buffer {
    let opts = FrameRenderOpts {
        out_w: out_w.max(1),
        out_h: out_h.max(1),
        use_camera,
        resample: if bicubic { CameraResampleQuality::Bicubic } else { CameraResampleQuality::Bilinear },
        fmt: PlayblastFormat::Png,
        quality: if bicubic { PlayblastQuality::Full } else { PlayblastQuality::Draft720p },
        video_preset: if bicubic { PlayblastVideoPreset::High } else { PlayblastVideoPreset::Fast },
    };
    #[cfg(not(target_arch = "wasm32"))]
    let resolved = prepare_playblast_doc_with_prefetch(base, frame, opts, None);
    #[cfg(target_arch = "wasm32")]
    let resolved = prepare_playblast_doc(base, frame, opts);
    compose_playblast_frame(base, resolved.doc(), frame, opts)
}

#[cfg(test)]
fn render_playblast_frame(
    base: &Document,
    frame: usize,
    out_w: u32,
    out_h: u32,
    use_camera: bool,
    quality: CameraResampleQuality,
) -> photocraft_compose::Buffer {
    let opts = FrameRenderOpts {
        out_w,
        out_h,
        use_camera,
        resample: quality,
        fmt: PlayblastFormat::Png,
        quality: PlayblastQuality::Full,
        video_preset: PlayblastVideoPreset::High,
    };
    render_playblast_frame_with_opts(base, frame, opts)
}

#[inline]
fn quantize_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

#[inline]
fn over_white_rgb_u8(p: [f32; 4]) -> [u8; 3] {
    let a = if p[3].is_finite() { p[3].clamp(0.0, 1.0) } else { 0.0 };
    let inv_a = 1.0 - a;
    [
        quantize_u8(p[0] * a + inv_a),
        quantize_u8(p[1] * a + inv_a),
        quantize_u8(p[2] * a + inv_a),
    ]
}

fn write_rgb24_over_white_slice(out: &mut [[u8; 3]], src: &[[f32; 4]]) {
    for (dst, &p) in out.iter_mut().zip(src) {
        *dst = over_white_rgb_u8(p);
    }
}

fn write_rgba8_over_white_slice(out: &mut [[u8; 4]], src: &[[f32; 4]]) {
    for (dst, &p) in out.iter_mut().zip(src) {
        let [r, g, b] = over_white_rgb_u8(p);
        *dst = [r, g, b, 255];
    }
}

#[cfg(any(not(target_arch = "wasm32"), test))]
#[inline]
fn clamp01(v: f32) -> f32 {
    if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }
}

#[cfg(any(not(target_arch = "wasm32"), test))]
#[inline]
fn over_white_rgb_f32(p: [f32; 4]) -> [f32; 3] {
    let a = clamp01(p[3]);
    let inv_a = 1.0 - a;
    [
        clamp01(p[0]) * a + inv_a,
        clamp01(p[1]) * a + inv_a,
        clamp01(p[2]) * a + inv_a,
    ]
}

#[cfg(any(not(target_arch = "wasm32"), test))]
#[inline]
fn rgb_to_y_bt709(r: f32, g: f32, b: f32) -> u8 {
    (16.0 + 46.559 * r + 156.629 * g + 15.812 * b + 0.5).clamp(16.0, 235.0) as u8
}

#[cfg(any(not(target_arch = "wasm32"), test))]
#[inline]
fn rgb_to_uv_bt709(r: f32, g: f32, b: f32) -> [u8; 2] {
    let u = (128.0 - 25.664 * r - 86.336 * g + 112.0 * b + 0.5).clamp(16.0, 240.0) as u8;
    let v = (128.0 + 112.0 * r - 101.730 * g - 10.270 * b + 0.5).clamp(16.0, 240.0) as u8;
    [u, v]
}

#[cfg(any(not(target_arch = "wasm32"), test))]
fn write_nv12_row_pair(y_pair: &mut [u8], uv_row: &mut [u8], src_pair: &[[f32; 4]], w: usize) {
    let Some((y_top, y_bot)) = y_pair.split_at_mut_checked(w) else {
        return;
    };
    let Some((src_top, src_bot)) = src_pair.split_at_checked(w) else {
        return;
    };
    for ((((yt, yb), uv), st), sb) in y_top
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(y_bot.as_chunks_mut::<2>().0)
        .zip(uv_row.as_chunks_mut::<2>().0)
        .zip(src_top.as_chunks::<2>().0)
        .zip(src_bot.as_chunks::<2>().0)
    {
        let p00 = over_white_rgb_f32(st[0]);
        let p01 = over_white_rgb_f32(st[1]);
        let p10 = over_white_rgb_f32(sb[0]);
        let p11 = over_white_rgb_f32(sb[1]);
        yt[0] = rgb_to_y_bt709(p00[0], p00[1], p00[2]);
        yt[1] = rgb_to_y_bt709(p01[0], p01[1], p01[2]);
        yb[0] = rgb_to_y_bt709(p10[0], p10[1], p10[2]);
        yb[1] = rgb_to_y_bt709(p11[0], p11[1], p11[2]);
        let r_avg = 0.25 * (p00[0] + p01[0] + p10[0] + p11[0]);
        let g_avg = 0.25 * (p00[1] + p01[1] + p10[1] + p11[1]);
        let b_avg = 0.25 * (p00[2] + p01[2] + p10[2] + p11[2]);
        *uv = rgb_to_uv_bt709(r_avg, g_avg, b_avg);
    }
}

/// Converts a composited linear/sRGB float buffer (even `width`, `height`) directly into BT.709
/// limited-range NV12 bytes (`Y` plane `[16..=235]` followed by interleaved `UV` plane `[16..=240]`),
/// composited over opaque white without any intermediate allocations.
#[cfg(any(not(target_arch = "wasm32"), test))]
fn buffer_to_nv12(buf: &photocraft_compose::Buffer, width: u32, height: u32) -> Vec<u8> {
    let w = (width as usize) & !1;
    let h = (height as usize) & !1;
    let y_len = w.saturating_mul(h);
    let uv_len = (w / 2).saturating_mul(h / 2).saturating_mul(2);
    let mut out = vec![0u8; y_len.saturating_add(uv_len)];
    if w == 0 || h == 0 || buf.px.len() < y_len {
        if let Some((y_plane, uv_plane)) = out.split_at_mut_checked(y_len) {
            y_plane.fill(16);
            uv_plane.fill(128);
        }
        return out;
    }
    let Some((y_plane, uv_plane)) = out.split_at_mut_checked(y_len) else {
        return out;
    };
    let Some(src_px) = buf.px.get(..y_len) else {
        return out;
    };
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        y_plane
            .par_chunks_exact_mut(2 * w)
            .zip(uv_plane.par_chunks_exact_mut(w))
            .zip(src_px.par_chunks_exact(2 * w))
            .for_each(|((y_pair, uv_row), src_pair)| {
                write_nv12_row_pair(y_pair, uv_row, src_pair, w);
            });
    }
    #[cfg(target_arch = "wasm32")]
    {
        for ((y_pair, uv_row), src_pair) in y_plane
            .chunks_exact_mut(2 * w)
            .zip(uv_plane.chunks_exact_mut(w))
            .zip(src_px.chunks_exact(2 * w))
        {
            write_nv12_row_pair(y_pair, uv_row, src_pair, w);
        }
    }
    out
}

#[cfg(any(not(target_arch = "wasm32"), test))]
#[inline]
fn rgba8_over_white_i32(px: [u8; 4]) -> [i32; 3] {
    let a = u32::from(px[3]);
    if a == 255 {
        [i32::from(px[0]), i32::from(px[1]), i32::from(px[2])]
    } else {
        let inv = 255 - a;
        let mix = |c: u8| -> i32 { div255_round(u32::from(c) * a + 255 * inv) as i32 };
        [mix(px[0]), mix(px[1]), mix(px[2])]
    }
}

#[cfg(any(not(target_arch = "wasm32"), test))]
#[inline]
fn rgb_i32_to_y_bt709(rgb: [i32; 3]) -> u8 {
    let y = 16 + ((11_966 * rgb[0] + 40_254 * rgb[1] + 4_064 * rgb[2] + 32_768) >> 16);
    y.clamp(16, 235) as u8
}

#[cfg(any(not(target_arch = "wasm32"), test))]
#[inline]
fn rgb4_sum_to_uv_bt709(r4: i32, g4: i32, b4: i32) -> [u8; 2] {
    let u = (((128 << 16) - 1_649 * r4 - 5_547 * g4 + 7_196 * b4 + 32_768) >> 16).clamp(16, 240) as u8;
    let v = (((128 << 16) + 7_196 * r4 - 6_536 * g4 - 660 * b4 + 32_768) >> 16).clamp(16, 240) as u8;
    [u, v]
}

#[cfg(any(not(target_arch = "wasm32"), test))]
fn write_rgba8_nv12_row_pair(y_pair: &mut [u8], uv_row: &mut [u8], src_pair: &[[u8; 4]], w: usize) {
    let Some((y_top, y_bot)) = y_pair.split_at_mut_checked(w) else {
        return;
    };
    let Some((src_top, src_bot)) = src_pair.split_at_checked(w) else {
        return;
    };
    for ((((yt, yb), uv), st), sb) in y_top
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(y_bot.as_chunks_mut::<2>().0)
        .zip(uv_row.as_chunks_mut::<2>().0)
        .zip(src_top.as_chunks::<2>().0)
        .zip(src_bot.as_chunks::<2>().0)
    {
        let p00 = rgba8_over_white_i32(st[0]);
        let p01 = rgba8_over_white_i32(st[1]);
        let p10 = rgba8_over_white_i32(sb[0]);
        let p11 = rgba8_over_white_i32(sb[1]);
        yt[0] = rgb_i32_to_y_bt709(p00);
        yt[1] = rgb_i32_to_y_bt709(p01);
        yb[0] = rgb_i32_to_y_bt709(p10);
        yb[1] = rgb_i32_to_y_bt709(p11);
        let r4 = p00[0] + p01[0] + p10[0] + p11[0];
        let g4 = p00[1] + p01[1] + p10[1] + p11[1];
        let b4 = p00[2] + p01[2] + p10[2] + p11[2];
        *uv = rgb4_sum_to_uv_bt709(r4, g4, b4);
    }
}

#[cfg(any(not(target_arch = "wasm32"), test))]
fn rgba8_to_nv12_impl(rgba: &[u8], width: u32, height: u32, parallel: bool) -> Vec<u8> {
    let w = (width as usize) & !1;
    let h = (height as usize) & !1;
    let y_len = w.saturating_mul(h);
    let uv_len = (w / 2).saturating_mul(h / 2).saturating_mul(2);
    let mut out = vec![0u8; y_len.saturating_add(uv_len)];
    let src_quads = rgba.as_chunks::<4>().0;
    if w == 0 || h == 0 || src_quads.len() < y_len {
        if let Some((y_plane, uv_plane)) = out.split_at_mut_checked(y_len) {
            y_plane.fill(16);
            uv_plane.fill(128);
        }
        return out;
    }
    let Some((y_plane, uv_plane)) = out.split_at_mut_checked(y_len) else {
        return out;
    };
    let Some(src_px) = src_quads.get(..y_len) else {
        return out;
    };
    #[cfg(not(target_arch = "wasm32"))]
    if parallel {
        use rayon::prelude::*;
        y_plane
            .par_chunks_exact_mut(2 * w)
            .zip(uv_plane.par_chunks_exact_mut(w))
            .zip(src_px.par_chunks_exact(2 * w))
            .for_each(|((y_pair, uv_row), src_pair)| {
                write_rgba8_nv12_row_pair(y_pair, uv_row, src_pair, w);
            });
        return out;
    }
    #[cfg(target_arch = "wasm32")]
    let _ = parallel;
    for ((y_pair, uv_row), src_pair) in y_plane
        .chunks_exact_mut(2 * w)
        .zip(uv_plane.chunks_exact_mut(w))
        .zip(src_px.chunks_exact(2 * w))
    {
        write_rgba8_nv12_row_pair(y_pair, uv_row, src_pair, w);
    }
    out
}

/// Converts a flat RGBA8 buffer directly into BT.709 limited-range NV12 bytes (`Y` in `[16..=235]`,
/// interleaved `UV` in `[16..=240]`) in parallel via `rayon` without any `f32` conversion.
#[cfg(any(not(target_arch = "wasm32"), test))]
pub(crate) fn rgba8_to_nv12(rgba: &[u8], width: u32, height: u32) -> Vec<u8> {
    rgba8_to_nv12_impl(rgba, width, height, true)
}

fn encode_rgba8_frame_bytes(rgba: Vec<u8>, w: u32, h: u32, fmt: PlayblastFormat) -> Result<Vec<u8>> {
    use photocraft_codecs::{ChannelLayout, EncodeOptions, Format, Image, PngCompression};
    match fmt {
        PlayblastFormat::Png => {
            let img = Image::from_u8(w, h, ChannelLayout::Rgba, rgba).map_err(|e| EngineError::Other(e.to_string()))?;
            let opts = EncodeOptions { png_compression: PngCompression::Fast, ..EncodeOptions::default() };
            photocraft_codecs::encode(&img, Format::Png, &opts).map_err(|e| EngineError::Other(e.to_string()))
        }
        PlayblastFormat::Webp => {
            let img = Image::from_u8(w, h, ChannelLayout::Rgba, rgba).map_err(|e| EngineError::Other(e.to_string()))?;
            photocraft_codecs::encode(&img, Format::WebP, &EncodeOptions::default()).map_err(|e| EngineError::Other(e.to_string()))
        }
        PlayblastFormat::Jpg => {
            let mut rgb = Vec::with_capacity((rgba.len() / 4).saturating_mul(3));
            for &[r, g, b, _] in rgba.as_chunks::<4>().0 {
                rgb.extend_from_slice(&[r, g, b]);
            }
            let img = Image::from_u8(w, h, ChannelLayout::Rgb, rgb).map_err(|e| EngineError::Other(e.to_string()))?;
            photocraft_codecs::encode(&img, Format::Jpeg, &EncodeOptions::default()).map_err(|e| EngineError::Other(e.to_string()))
        }
        PlayblastFormat::Gif
        | PlayblastFormat::Mp4
        | PlayblastFormat::Mov
        | PlayblastFormat::MovProRes4444
        | PlayblastFormat::WebmVp9Alpha
        | PlayblastFormat::SpriteSheet => Err(EngineError::Other("internal frame dispatch error".into())),
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn render_clean_rgba8_frame_with_prefetch(
    base: &Document,
    frame: usize,
    opts: FrameRenderOpts,
    transparent_bg: bool,
    prefetcher: Option<&LinkedFilePrefetcher>,
) -> Vec<u8> {
    if is_fast_rgba8_eligible(base, opts)
        && let Some(rgba) = try_composite_fast_rgba8(base, frame, opts, !transparent_bg, prefetcher)
    {
        return rgba;
    }
    let resolved = prepare_playblast_doc_with_prefetch(base, frame, opts, prefetcher);
    let buf = compose_playblast_frame(base, resolved.doc(), frame, opts);
    drop(resolved);
    if transparent_bg {
        buffer_to_rgba8_serial(&buf)
    } else {
        buffer_to_rgba8_over_white_serial(&buf)
    }
}

#[cfg(target_arch = "wasm32")]
pub(super) fn render_clean_rgba8_frame(
    base: &Document,
    frame: usize,
    opts: FrameRenderOpts,
    transparent_bg: bool,
) -> Vec<u8> {
    let resolved = prepare_playblast_doc(base, frame, opts);
    let buf = compose_playblast_frame(base, resolved.doc(), frame, opts);
    drop(resolved);
    if transparent_bg {
        buf.to_rgba8().pixels
    } else {
        buffer_to_rgba8_over_white(&buf)
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn buffer_to_rgb24_serial(buf: &photocraft_compose::Buffer) -> Vec<u8> {
    let mut rgb = vec![0u8; buf.px.len().saturating_mul(3)];
    write_rgb24_over_white_slice(rgb.as_chunks_mut::<3>().0, &buf.px);
    rgb
}

fn buffer_to_rgb24(buf: &photocraft_compose::Buffer) -> Vec<u8> {
    let mut rgb = vec![0u8; buf.px.len().saturating_mul(3)];
    let out_triples = rgb.as_chunks_mut::<3>().0;
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        out_triples
            .par_chunks_mut(16 * 1024)
            .zip(buf.px.par_chunks(16 * 1024))
            .for_each(|(o, s)| write_rgb24_over_white_slice(o, s));
    }
    #[cfg(target_arch = "wasm32")]
    {
        write_rgb24_over_white_slice(out_triples, &buf.px);
    }
    rgb
}

#[cfg(not(target_arch = "wasm32"))]
fn buffer_to_rgba8_over_white_serial(buf: &photocraft_compose::Buffer) -> Vec<u8> {
    let mut rgba = vec![0u8; buf.px.len().saturating_mul(4)];
    write_rgba8_over_white_slice(rgba.as_chunks_mut::<4>().0, &buf.px);
    rgba
}

fn buffer_to_rgba8_over_white(buf: &photocraft_compose::Buffer) -> Vec<u8> {
    let mut rgba = vec![0u8; buf.px.len().saturating_mul(4)];
    let out_quads = rgba.as_chunks_mut::<4>().0;
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        out_quads
            .par_chunks_mut(16 * 1024)
            .zip(buf.px.par_chunks(16 * 1024))
            .for_each(|(o, s)| write_rgba8_over_white_slice(o, s));
    }
    #[cfg(target_arch = "wasm32")]
    {
        write_rgba8_over_white_slice(out_quads, &buf.px);
    }
    rgba
}

#[cfg(not(target_arch = "wasm32"))]
fn buffer_to_rgba8_serial(buf: &photocraft_compose::Buffer) -> Vec<u8> {
    let mut rgba = vec![0u8; buf.px.len().saturating_mul(4)];
    for (dst, &p) in rgba.as_chunks_mut::<4>().0.iter_mut().zip(&buf.px) {
        *dst = [quantize_u8(p[0]), quantize_u8(p[1]), quantize_u8(p[2]), quantize_u8(p[3])];
    }
    rgba
}

fn encode_frame_bytes_impl(
    buf: &photocraft_compose::Buffer,
    w: u32,
    h: u32,
    fmt: PlayblastFormat,
    transparent_bg: bool,
    parallel_px: bool,
) -> Result<Vec<u8>> {
    use photocraft_codecs::{ChannelLayout, EncodeOptions, Format, Image, PngCompression};
    #[cfg(target_arch = "wasm32")]
    let _ = parallel_px;
    let rgba_pixels = |transparent: bool| -> Vec<u8> {
        #[cfg(not(target_arch = "wasm32"))]
        if !parallel_px {
            return if transparent { buffer_to_rgba8_serial(buf) } else { buffer_to_rgba8_over_white_serial(buf) };
        }
        if transparent { buf.to_rgba8().pixels } else { buffer_to_rgba8_over_white(buf) }
    };
    match fmt {
        PlayblastFormat::Png => {
            let img = Image::from_u8(w, h, ChannelLayout::Rgba, rgba_pixels(transparent_bg))
                .map_err(|e| EngineError::Other(e.to_string()))?;
            let opts = EncodeOptions { png_compression: PngCompression::Fast, ..EncodeOptions::default() };
            photocraft_codecs::encode(&img, Format::Png, &opts).map_err(|e| EngineError::Other(e.to_string()))
        }
        PlayblastFormat::Webp => {
            let img = Image::from_u8(w, h, ChannelLayout::Rgba, rgba_pixels(transparent_bg))
                .map_err(|e| EngineError::Other(e.to_string()))?;
            photocraft_codecs::encode(&img, Format::WebP, &EncodeOptions::default()).map_err(|e| EngineError::Other(e.to_string()))
        }
        PlayblastFormat::Jpg => {
            #[cfg(not(target_arch = "wasm32"))]
            let rgb = if parallel_px { buffer_to_rgb24(buf) } else { buffer_to_rgb24_serial(buf) };
            #[cfg(target_arch = "wasm32")]
            let rgb = buffer_to_rgb24(buf);
            let img = Image::from_u8(w, h, ChannelLayout::Rgb, rgb).map_err(|e| EngineError::Other(e.to_string()))?;
            photocraft_codecs::encode(&img, Format::Jpeg, &EncodeOptions::default()).map_err(|e| EngineError::Other(e.to_string()))
        }
        PlayblastFormat::Gif
        | PlayblastFormat::Mp4
        | PlayblastFormat::Mov
        | PlayblastFormat::MovProRes4444
        | PlayblastFormat::WebmVp9Alpha
        | PlayblastFormat::SpriteSheet => Err(EngineError::Other("internal frame dispatch error".into())),
    }
}

#[cfg(target_arch = "wasm32")]
fn encode_frame_bytes(buf: &photocraft_compose::Buffer, w: u32, h: u32, fmt: PlayblastFormat, transparent_bg: bool) -> Result<Vec<u8>> {
    encode_frame_bytes_impl(buf, w, h, fmt, transparent_bg, true)
}

struct FrameDedupeCache<T> {
    entries: Vec<(u64, T, usize)>,
    total_bytes: usize,
    max_entries: usize,
    max_bytes: usize,
}

impl<T: Clone> FrameDedupeCache<T> {
    fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            entries: Vec::with_capacity(max_entries.min(32)),
            total_bytes: 0,
            max_entries: max_entries.max(1),
            max_bytes: max_bytes.max(1),
        }
    }

    fn get(&mut self, stamp: u64) -> Option<T> {
        let pos = self.entries.iter().position(|(k, _, _)| *k == stamp)?;
        let entry = self.entries.remove(pos);
        let val = entry.1.clone();
        self.entries.push(entry);
        Some(val)
    }

    fn insert(&mut self, stamp: u64, value: T, bytes: usize) {
        if let Some(pos) = self.entries.iter().position(|(k, _, _)| *k == stamp) {
            let old = self.entries.remove(pos);
            self.total_bytes = self.total_bytes.saturating_sub(old.2);
        }
        while !self.entries.is_empty()
            && (self.entries.len() >= self.max_entries || self.total_bytes.saturating_add(bytes) > self.max_bytes)
        {
            let oldest = self.entries.remove(0);
            self.total_bytes = self.total_bytes.saturating_sub(oldest.2);
        }
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        self.entries.push((stamp, value, bytes));
    }
}

pub(super) fn dynamic_batch_size(out_w: u32, out_h: u32) -> usize {
    let px_bytes = (out_w as usize)
        .saturating_mul(out_h as usize)
        .saturating_mul(std::mem::size_of::<[f32; 4]>())
        .max(1);
    (BATCH_BUFFER_BUDGET_BYTES / px_bytes).clamp(1, MAX_BATCH_FRAMES)
}

struct BatchFramePlan<T> {
    batch_stamps: Vec<(usize, u64, Option<T>)>,
    unique_misses: Vec<(usize, u64)>,
}

pub(crate) fn playblast_frame_stamp(doc: &Document, frame: usize) -> u64 {
    let base = doc.content_stamp(frame);
    let Some(cam) = doc.active_camera_at(frame).filter(|c| c.enabled) else {
        return base;
    };
    if cam.extra_particle_layers.is_empty() && !cam.has_any_fx_keys() {
        return base;
    }
    let mut h = std::collections::hash_map::DefaultHasher::new();
    std::hash::Hash::hash(&base, &mut h);
    cam.hash_fx_at(frame, &mut h);
    let pf = cam.eval_post_fx_at(frame);
    if pf.is_active() && pf.film_grain.enabled && pf.film_grain.animated {
        std::hash::Hash::hash(&frame, &mut h);
    }
    std::hash::Hasher::finish(&h)
}

fn collect_batch_stamps<T: Clone>(
    base: &Document,
    batch_start: usize,
    batch_end: usize,
    cache: &mut FrameDedupeCache<T>,
) -> BatchFramePlan<T> {
    let count = batch_end.saturating_sub(batch_start) + 1;
    let mut batch_stamps = Vec::with_capacity(count);
    let mut unique_misses = Vec::with_capacity(count);
    let mut seen = Vec::with_capacity(count);
    for f in batch_start..=batch_end {
        let stamp = playblast_frame_stamp(base, f);
        let cached = cache.get(stamp);
        if cached.is_none() && !seen.contains(&stamp) {
            seen.push(stamp);
            unique_misses.push((f, stamp));
        }
        batch_stamps.push((f, stamp, cached));
    }
    BatchFramePlan { batch_stamps, unique_misses }
}

fn resolve_batch_docs<'a>(
    base: &'a Document,
    misses: &[(usize, u64)],
    opts: FrameRenderOpts,
    has_linked: bool,
    #[cfg(not(target_arch = "wasm32"))] prefetcher: Option<&LinkedFilePrefetcher>,
) -> Vec<(usize, u64, photocraft_doc::FrameAt<'a>)> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        if has_linked && misses.len() > 1 {
            use rayon::prelude::*;
            return misses
                .par_iter()
                .map(|&(f, stamp)| (f, stamp, prepare_playblast_doc_with_prefetch(base, f, opts, prefetcher)))
                .collect();
        }
        misses
            .iter()
            .map(|&(f, stamp)| (f, stamp, prepare_playblast_doc_with_prefetch(base, f, opts, prefetcher)))
            .collect()
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = has_linked;
        misses.iter().map(|&(f, stamp)| (f, stamp, prepare_playblast_doc(base, f, opts))).collect()
    }
}

fn compose_batch_buffers(
    base: &Document,
    misses: &[(usize, u64)],
    opts: FrameRenderOpts,
    has_linked: bool,
    #[cfg(not(target_arch = "wasm32"))] prefetcher: Option<&LinkedFilePrefetcher>,
    ctx: &JobCtx,
) -> Result<Vec<(u64, photocraft_compose::Buffer)>> {
    #[cfg(not(target_arch = "wasm32"))]
    let resolved_docs = resolve_batch_docs(base, misses, opts, has_linked, prefetcher);
    #[cfg(target_arch = "wasm32")]
    let resolved_docs = resolve_batch_docs(base, misses, opts, has_linked);
    let mut out = Vec::with_capacity(resolved_docs.len());
    for (f, stamp, resolved) in resolved_docs {
        ctx.check()?;
        let buf = compose_playblast_frame(base, resolved.doc(), f, opts);
        drop(resolved);
        out.push((stamp, buf));
    }
    Ok(out)
}

fn resolve_batch_payload<T: Clone>(
    stamp: u64,
    cached: Option<T>,
    cache: &mut FrameDedupeCache<T>,
    batch_produced: &[(u64, T)],
) -> Result<T> {
    if let Some(hit) = cached {
        return Ok(hit);
    }
    if let Some(hit) = cache.get(stamp) {
        return Ok(hit);
    }
    batch_produced
        .iter()
        .find(|(s, _)| *s == stamp)
        .map(|(_, v)| v.clone())
        .ok_or_else(|| EngineError::Other("internal playblast dedupe cache miss".into()))
}

fn encode_gif_buffer(
    buf: photocraft_compose::Buffer,
    out_w: u32,
    out_h: u32,
    delay: u16,
    transparent_bg: bool,
) -> Result<Arc<crate::video_cmds::EncodedGifFrame>> {
    let mut px = buf.into_px();
    if !transparent_bg {
        for p in &mut px {
            let a = p[3];
            let inv_a = 1.0 - a;
            p[0] = p[0] * a + inv_a;
            p[1] = p[1] * a + inv_a;
            p[2] = p[2] * a + inv_a;
            p[3] = 1.0;
        }
    }
    let gf = crate::video_cmds::gif_frame(px, out_w as usize, delay)?;
    let encoded = crate::video_cmds::encode_gif_frame_lzw(gf, out_w as usize, out_h as usize)?;
    Ok(Arc::new(encoded))
}

fn encode_gif_batch(
    buffers: Vec<(u64, photocraft_compose::Buffer)>,
    out_w: u32,
    out_h: u32,
    delay: u16,
    transparent_bg: bool,
) -> Result<Vec<(u64, Arc<crate::video_cmds::EncodedGifFrame>)>> {
    #[cfg(not(target_arch = "wasm32"))]
    if buffers.len() > 1 {
        use rayon::prelude::*;
        return buffers
            .into_par_iter()
            .map(|(stamp, buf)| Ok((stamp, encode_gif_buffer(buf, out_w, out_h, delay, transparent_bg)?)))
            .collect();
    }
    buffers
        .into_iter()
        .map(|(stamp, buf)| Ok((stamp, encode_gif_buffer(buf, out_w, out_h, delay, transparent_bg)?)))
        .collect()
}

pub(super) struct PlayblastJobConfig {
    pub(super) base: Document,
    pub(super) path: String,
    pub(super) fmt: PlayblastFormat,
    pub(super) quality: PlayblastQuality,
    pub(super) video_preset: PlayblastVideoPreset,
    pub(super) encoder: VideoEncoderChoice,
    pub(super) from: usize,
    pub(super) to: usize,
    pub(super) content_w: u32,
    pub(super) content_h: u32,
    pub(super) out_w: u32,
    pub(super) out_h: u32,
    pub(super) fps: f32,
    pub(super) use_camera: bool,
    pub(super) transparent_bg: bool,
    pub(super) include_audio: bool,
    pub(super) configured_ffmpeg: String,
    pub(super) chunk_size: Option<usize>,
    pub(super) fresh: bool,
    pub(super) burn_in: BurnInConfig,
    pub(super) burn_in_date: String,
    pub(super) sprite_sheet: SpriteSheetConfig,
}

impl PlayblastJobConfig {
    fn manifest_burn_in_hash(&self) -> u64 {
        if self.burn_in.enabled { self.burn_in.config_hash() } else { 0 }
    }
}

fn burn_in_camera_label(base: &Document, frame: usize, use_camera: bool) -> String {
    if !use_camera {
        return "Canvas".to_string();
    }
    base.active_camera_at(frame)
        .filter(|c| c.enabled)
        .map(|c| c.name.clone())
        .unwrap_or_else(|| "No Camera".to_string())
}

struct BurnInStampCtx<'a> {
    base: &'a Document,
    total_frames: usize,
    fps: f32,
    content_w: u32,
    content_h: u32,
    use_camera: bool,
    burn_in: &'a BurnInConfig,
    date_str: &'a str,
    needs_even: bool,
}

fn stamp_clean_rgba8_for_frame(ctx: &BurnInStampCtx<'_>, clean_rgba: &[u8], frame: usize) -> (Vec<u8>, u32, u32) {
    let cam_name = burn_in_camera_label(ctx.base, frame, ctx.use_camera);
    let meta = BurnInFrameMeta {
        scene_name: &ctx.base.name,
        camera_name: &cam_name,
        frame_1based: frame.saturating_add(1),
        total_frames: ctx.total_frames,
        fps: ctx.fps,
        content_w: ctx.content_w,
        content_h: ctx.content_h,
        date_str: ctx.date_str,
    };
    burn_in::stamp_rgba8(clean_rgba, ctx.content_w, ctx.content_h, ctx.burn_in, &meta, ctx.needs_even)
}

fn encode_gif_from_rgba8(
    rgba: &[u8],
    out_w: u32,
    out_h: u32,
    delay: u16,
) -> Result<crate::video_cmds::EncodedGifFrame> {
    let mut px = Vec::with_capacity((out_w as usize).saturating_mul(out_h as usize));
    for &[r, g, b, a] in rgba.as_chunks::<4>().0 {
        px.push([
            f32::from(r) / 255.0,
            f32::from(g) / 255.0,
            f32::from(b) / 255.0,
            f32::from(a) / 255.0,
        ]);
    }
    let gf = crate::video_cmds::gif_frame(px, out_w as usize, delay)?;
    crate::video_cmds::encode_gif_frame_lzw(gf, out_w as usize, out_h as usize)
}

fn buffers_to_clean_rgba8_batch(
    buffers: Vec<(u64, photocraft_compose::Buffer)>,
    transparent_bg: bool,
) -> Vec<(u64, Arc<Vec<u8>>)> {
    #[cfg(not(target_arch = "wasm32"))]
    if buffers.len() > 1 {
        use rayon::prelude::*;
        return buffers
            .into_par_iter()
            .map(|(stamp, buf)| {
                let rgba = if transparent_bg {
                    buffer_to_rgba8_serial(&buf)
                } else {
                    buffer_to_rgba8_over_white_serial(&buf)
                };
                (stamp, Arc::new(rgba))
            })
            .collect();
    }
    buffers
        .into_iter()
        .map(|(stamp, buf)| {
            let rgba = if transparent_bg { buf.to_rgba8().pixels } else { buffer_to_rgba8_over_white(&buf) };
            (stamp, Arc::new(rgba))
        })
        .collect()
}

fn stamp_and_encode_gif_batch(
    items: Vec<(usize, Arc<Vec<u8>>)>,
    stamp_ctx: &BurnInStampCtx<'_>,
    delay: u16,
) -> Result<Vec<crate::video_cmds::EncodedGifFrame>> {
    #[cfg(not(target_arch = "wasm32"))]
    if items.len() > 1 {
        use rayon::prelude::*;
        return items
            .into_par_iter()
            .map(|(f, clean)| {
                let (stamped, sw, sh) = stamp_clean_rgba8_for_frame(stamp_ctx, &clean, f);
                encode_gif_from_rgba8(&stamped, sw, sh, delay)
            })
            .collect();
    }
    items
        .into_iter()
        .map(|(f, clean)| {
            let (stamped, sw, sh) = stamp_clean_rgba8_for_frame(stamp_ctx, &clean, f);
            encode_gif_from_rgba8(&stamped, sw, sh, delay)
        })
        .collect()
}

fn export_playblast_gif_burn_in(cfg: &PlayblastJobConfig, ctx: &JobCtx) -> Result<usize> {
    let delay = (100.0 / cfg.fps).round().clamp(1.0, 65535.0) as u16;
    let total = cfg.to - cfg.from + 1;
    let total_meta_frames = cfg.base.timeline.as_ref().map_or(cfg.to + 1, |t| t.duration.max(cfg.to + 1));
    let opts = FrameRenderOpts::from_cfg(cfg);
    let batch_size = dynamic_batch_size(cfg.out_w, cfg.out_h);
    let has_linked = crate::video_cmds::doc_has_linked_video(&cfg.base);
    #[cfg(not(target_arch = "wasm32"))]
    let prefetcher = if has_linked { LinkedFilePrefetcher::start(&cfg.base, cfg.from, cfg.to, ctx) } else { None };
    let stamp_ctx = BurnInStampCtx {
        base: &cfg.base,
        total_frames: total_meta_frames,
        fps: cfg.fps,
        content_w: cfg.content_w,
        content_h: cfg.content_h,
        use_camera: cfg.use_camera,
        burn_in: &cfg.burn_in,
        date_str: &cfg.burn_in_date,
        needs_even: false,
    };
    let mut unique_rendered = 0usize;
    let res = crate::video_cmds::stream_gif_to_file(&cfg.path, cfg.out_w, cfg.out_h, true, |enc| {
        let mut cache: FrameDedupeCache<Arc<Vec<u8>>> = FrameDedupeCache::new(DEDUPE_MAX_ENTRIES, DEDUPE_MAX_BYTES);
        let mut written = 0usize;
        let mut batch_start = cfg.from;
        while batch_start <= cfg.to {
            ctx.check()?;
            let batch_end = batch_start.saturating_add(batch_size - 1).min(cfg.to);
            let BatchFramePlan { batch_stamps, unique_misses } =
                collect_batch_stamps(&cfg.base, batch_start, batch_end, &mut cache);
            let produced = if unique_misses.is_empty() {
                Vec::new()
            } else {
                #[cfg(not(target_arch = "wasm32"))]
                let buffers = compose_batch_buffers(&cfg.base, &unique_misses, opts, has_linked, prefetcher.as_ref(), ctx)?;
                #[cfg(target_arch = "wasm32")]
                let buffers = compose_batch_buffers(&cfg.base, &unique_misses, opts, has_linked, ctx)?;
                let clean_batch = buffers_to_clean_rgba8_batch(buffers, cfg.transparent_bg);
                unique_rendered += clean_batch.len();
                for (stamp, rgba) in &clean_batch {
                    cache.insert(*stamp, Arc::clone(rgba), rgba.len());
                }
                clean_batch
            };
            let mut batch_inputs = Vec::with_capacity(batch_stamps.len());
            for (f, stamp, cached) in batch_stamps {
                let clean = resolve_batch_payload(stamp, cached, &mut cache, &produced)?;
                batch_inputs.push((f, clean));
            }
            ctx.check()?;
            let encoded_batch = stamp_and_encode_gif_batch(batch_inputs, &stamp_ctx, delay)?;
            for encoded in &encoded_batch {
                ctx.check()?;
                enc.write_encoded_frame(encoded, delay)?;
                written += 1;
                ctx.progress(written as f32 / total.max(1) as f32, &format!("Encoding GIF frame {written} / {total}..."));
            }
            batch_start = batch_end.saturating_add(1);
        }
        Ok(())
    });
    if res.is_err() {
        let _ = std::fs::remove_file(&cfg.path);
    }
    res.map(|()| unique_rendered)
}

fn export_playblast_gif(cfg: &PlayblastJobConfig, ctx: &JobCtx) -> Result<usize> {
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(pool) = playblast_pool() {
        return pool.install(|| export_playblast_gif_inner(cfg, ctx));
    }
    export_playblast_gif_inner(cfg, ctx)
}

fn export_playblast_gif_inner(cfg: &PlayblastJobConfig, ctx: &JobCtx) -> Result<usize> {
    crate::video_cmds::check_gif_frame_limits(u64::from(cfg.out_w), u64::from(cfg.out_h)).map_err(EngineError::Other)?;
    if cfg.burn_in.enabled {
        return export_playblast_gif_burn_in(cfg, ctx);
    }
    let delay = (100.0 / cfg.fps).round().clamp(1.0, 65535.0) as u16;
    let total = cfg.to - cfg.from + 1;
    let opts = FrameRenderOpts::from_cfg(cfg);
    let batch_size = dynamic_batch_size(cfg.out_w, cfg.out_h);
    let has_linked = crate::video_cmds::doc_has_linked_video(&cfg.base);
    #[cfg(not(target_arch = "wasm32"))]
    let prefetcher = if has_linked { LinkedFilePrefetcher::start(&cfg.base, cfg.from, cfg.to, ctx) } else { None };
    let mut unique_rendered = 0usize;
    let res = crate::video_cmds::stream_gif_to_file(&cfg.path, cfg.out_w, cfg.out_h, true, |enc| {
        let mut cache: FrameDedupeCache<Arc<crate::video_cmds::EncodedGifFrame>> =
            FrameDedupeCache::new(DEDUPE_MAX_ENTRIES, DEDUPE_MAX_BYTES);
        let mut written = 0usize;
        let mut batch_start = cfg.from;
        while batch_start <= cfg.to {
            ctx.check()?;
            let batch_end = batch_start.saturating_add(batch_size - 1).min(cfg.to);
            let BatchFramePlan { batch_stamps, unique_misses } =
                collect_batch_stamps(&cfg.base, batch_start, batch_end, &mut cache);
            let produced = if unique_misses.is_empty() {
                Vec::new()
            } else {
                #[cfg(not(target_arch = "wasm32"))]
                let buffers = compose_batch_buffers(&cfg.base, &unique_misses, opts, has_linked, prefetcher.as_ref(), ctx)?;
                #[cfg(target_arch = "wasm32")]
                let buffers = compose_batch_buffers(&cfg.base, &unique_misses, opts, has_linked, ctx)?;
                let encoded = encode_gif_batch(buffers, cfg.out_w, cfg.out_h, delay, cfg.transparent_bg)?;
                unique_rendered += encoded.len();
                for (stamp, frame) in &encoded {
                    cache.insert(*stamp, Arc::clone(frame), frame.approx_bytes());
                }
                encoded
            };
            for (_, stamp, cached) in batch_stamps {
                ctx.check()?;
                let frame = resolve_batch_payload(stamp, cached, &mut cache, &produced)?;
                enc.write_encoded_frame(&frame, delay)?;
                written += 1;
                ctx.progress(written as f32 / total.max(1) as f32, &format!("Encoding GIF frame {written} / {total}..."));
            }
            batch_start = batch_end.saturating_add(1);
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
#[derive(Clone, Copy, PartialEq, Eq)]
enum ProducerOutputMode {
    H264Nv12,
    AlphaRgba,
    ImageSeq(PlayblastFormat),
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone)]
struct ProducerSpec {
    opts: FrameRenderOpts,
    mode: ProducerOutputMode,
    transparent_bg: bool,
    has_linked: bool,
    fast_rgba8: bool,
    fps: f32,
    total_meta_frames: usize,
    burn_in: BurnInConfig,
    burn_in_date: String,
}

#[cfg(not(target_arch = "wasm32"))]
impl ProducerSpec {
    fn caches_clean_rgba8(&self) -> bool {
        self.burn_in.enabled || self.mode == ProducerOutputMode::AlphaRgba
    }

    fn clean_rgba8_opaque_bg(&self) -> bool {
        match self.mode {
            ProducerOutputMode::H264Nv12 => true,
            ProducerOutputMode::AlphaRgba => !self.transparent_bg,
            ProducerOutputMode::ImageSeq(fmt) => fmt == PlayblastFormat::Jpg || !self.transparent_bg,
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn render_one_clean_rgba8_frame(
    base: &Document,
    frame: usize,
    spec: &ProducerSpec,
    prefetcher: Option<&LinkedFilePrefetcher>,
    parallel_px: bool,
) -> Arc<Vec<u8>> {
    let opaque_bg = spec.clean_rgba8_opaque_bg();
    if spec.fast_rgba8
        && let Some(rgba) = try_composite_fast_rgba8(base, frame, spec.opts, opaque_bg, prefetcher)
    {
        return Arc::new(rgba);
    }
    let resolved = prepare_playblast_doc_with_prefetch(base, frame, spec.opts, prefetcher);
    let buf = compose_playblast_frame(base, resolved.doc(), frame, spec.opts);
    drop(resolved);
    let rgba = if !parallel_px {
        if opaque_bg { buffer_to_rgba8_over_white_serial(&buf) } else { buffer_to_rgba8_serial(&buf) }
    } else if opaque_bg {
        buffer_to_rgba8_over_white(&buf)
    } else {
        buf.to_rgba8().pixels
    };
    Arc::new(rgba)
}

#[cfg(not(target_arch = "wasm32"))]
fn produce_clean_rgba8_batch(
    base: &Document,
    misses: &[(usize, u64)],
    spec: &ProducerSpec,
    prefetcher: Option<&LinkedFilePrefetcher>,
    ctx: &JobCtx,
) -> Result<Vec<(u64, Arc<Vec<u8>>)>> {
    if spec.fast_rgba8 {
        if misses.len() > 1 {
            use rayon::prelude::*;
            return misses
                .par_iter()
                .map(|&(f, stamp)| {
                    ctx.check()?;
                    Ok((stamp, render_one_clean_rgba8_frame(base, f, spec, prefetcher, false)))
                })
                .collect();
        }
        let mut out = Vec::with_capacity(misses.len());
        for &(f, stamp) in misses {
            ctx.check()?;
            out.push((stamp, render_one_clean_rgba8_frame(base, f, spec, prefetcher, true)));
        }
        return Ok(out);
    }
    let opaque_bg = spec.clean_rgba8_opaque_bg();
    let buffers = compose_batch_buffers(base, misses, spec.opts, spec.has_linked, prefetcher, ctx)?;
    if buffers.len() > 1 {
        use rayon::prelude::*;
        return Ok(buffers
            .into_par_iter()
            .map(|(stamp, buf)| {
                let rgba = if opaque_bg { buffer_to_rgba8_over_white_serial(&buf) } else { buffer_to_rgba8_serial(&buf) };
                (stamp, Arc::new(rgba))
            })
            .collect());
    }
    Ok(buffers
        .into_iter()
        .map(|(stamp, buf)| {
            let rgba = if opaque_bg { buffer_to_rgba8_over_white(&buf) } else { buf.to_rgba8().pixels };
            (stamp, Arc::new(rgba))
        })
        .collect())
}

#[cfg(not(target_arch = "wasm32"))]
fn render_one_video_frame_nv12(
    base: &Document,
    frame: usize,
    spec: &ProducerSpec,
    prefetcher: Option<&LinkedFilePrefetcher>,
    parallel_nv12: bool,
) -> Arc<Vec<u8>> {
    if spec.fast_rgba8
        && let Some(rgba) = try_composite_fast_rgba8(base, frame, spec.opts, true, prefetcher)
    {
        let nv12 = if parallel_nv12 {
            rgba8_to_nv12(&rgba, spec.opts.out_w, spec.opts.out_h)
        } else {
            rgba8_to_nv12_impl(&rgba, spec.opts.out_w, spec.opts.out_h, false)
        };
        return Arc::new(nv12);
    }
    let resolved = prepare_playblast_doc_with_prefetch(base, frame, spec.opts, prefetcher);
    let buf = compose_playblast_frame(base, resolved.doc(), frame, spec.opts);
    drop(resolved);
    Arc::new(buffer_to_nv12(&buf, spec.opts.out_w, spec.opts.out_h))
}

#[cfg(not(target_arch = "wasm32"))]
fn produce_video_frame_batch(
    base: &Document,
    misses: &[(usize, u64)],
    spec: &ProducerSpec,
    prefetcher: Option<&LinkedFilePrefetcher>,
    ctx: &JobCtx,
) -> Result<Vec<(u64, Arc<Vec<u8>>)>> {
    if spec.fast_rgba8 {
        if misses.len() > 1 {
            use rayon::prelude::*;
            return misses
                .par_iter()
                .map(|&(f, stamp)| {
                    ctx.check()?;
                    Ok((stamp, render_one_video_frame_nv12(base, f, spec, prefetcher, false)))
                })
                .collect();
        }
        let mut out = Vec::with_capacity(misses.len());
        for &(f, stamp) in misses {
            ctx.check()?;
            out.push((stamp, render_one_video_frame_nv12(base, f, spec, prefetcher, true)));
        }
        return Ok(out);
    }
    let resolved_docs = resolve_batch_docs(base, misses, spec.opts, spec.has_linked, prefetcher);
    let mut out = Vec::with_capacity(resolved_docs.len());
    for (f, stamp, resolved) in resolved_docs {
        ctx.check()?;
        let buf = compose_playblast_frame(base, resolved.doc(), f, spec.opts);
        drop(resolved);
        let nv12 = buffer_to_nv12(&buf, spec.opts.out_w, spec.opts.out_h);
        drop(buf);
        out.push((stamp, Arc::new(nv12)));
    }
    Ok(out)
}

#[cfg(not(target_arch = "wasm32"))]
fn render_one_image_frame(
    base: &Document,
    frame: usize,
    spec: &ProducerSpec,
    seq_fmt: PlayblastFormat,
    prefetcher: Option<&LinkedFilePrefetcher>,
    parallel_px: bool,
) -> Result<Arc<Vec<u8>>> {
    let opaque_bg = seq_fmt == PlayblastFormat::Jpg || !spec.transparent_bg;
    if spec.fast_rgba8
        && let Some(rgba) = try_composite_fast_rgba8(base, frame, spec.opts, opaque_bg, prefetcher)
    {
        let bytes = encode_rgba8_frame_bytes(rgba, spec.opts.out_w, spec.opts.out_h, seq_fmt)?;
        return Ok(Arc::new(bytes));
    }
    let resolved = prepare_playblast_doc_with_prefetch(base, frame, spec.opts, prefetcher);
    let buf = compose_playblast_frame(base, resolved.doc(), frame, spec.opts);
    drop(resolved);
    let bytes = encode_frame_bytes_impl(&buf, spec.opts.out_w, spec.opts.out_h, seq_fmt, spec.transparent_bg, parallel_px)?;
    Ok(Arc::new(bytes))
}

#[cfg(not(target_arch = "wasm32"))]
fn produce_image_batch(
    base: &Document,
    misses: &[(usize, u64)],
    spec: &ProducerSpec,
    seq_fmt: PlayblastFormat,
    prefetcher: Option<&LinkedFilePrefetcher>,
    ctx: &JobCtx,
) -> Result<Vec<(u64, Arc<Vec<u8>>)>> {
    if spec.fast_rgba8 {
        if misses.len() > 1 {
            use rayon::prelude::*;
            return misses
                .par_iter()
                .map(|&(f, stamp)| {
                    ctx.check()?;
                    Ok((stamp, render_one_image_frame(base, f, spec, seq_fmt, prefetcher, false)?))
                })
                .collect();
        }
        let mut out = Vec::with_capacity(misses.len());
        for &(f, stamp) in misses {
            ctx.check()?;
            out.push((stamp, render_one_image_frame(base, f, spec, seq_fmt, prefetcher, true)?));
        }
        return Ok(out);
    }
    let buffers = compose_batch_buffers(base, misses, spec.opts, spec.has_linked, prefetcher, ctx)?;
    if buffers.len() > 1 {
        use rayon::prelude::*;
        return buffers
            .into_par_iter()
            .map(|(stamp, buf)| {
                let bytes = encode_frame_bytes_impl(&buf, spec.opts.out_w, spec.opts.out_h, seq_fmt, spec.transparent_bg, false)?;
                Ok((stamp, Arc::new(bytes)))
            })
            .collect();
    }
    buffers
        .into_iter()
        .map(|(stamp, buf)| {
            let bytes = encode_frame_bytes_impl(&buf, spec.opts.out_w, spec.opts.out_h, seq_fmt, spec.transparent_bg, true)?;
            Ok((stamp, Arc::new(bytes)))
        })
        .collect()
}

#[cfg(not(target_arch = "wasm32"))]
fn produce_and_cache_batch(
    base: &Document,
    unique_misses: &[(usize, u64)],
    spec: &ProducerSpec,
    prefetcher: Option<&LinkedFilePrefetcher>,
    cache: &mut FrameDedupeCache<Arc<Vec<u8>>>,
    unique_ref: &std::sync::atomic::AtomicUsize,
    rctx: &JobCtx,
) -> Result<Vec<(u64, Arc<Vec<u8>>)>> {
    use std::sync::atomic::Ordering;

    if unique_misses.is_empty() {
        return Ok(Vec::new());
    }
    let items = if spec.caches_clean_rgba8() {
        produce_clean_rgba8_batch(base, unique_misses, spec, prefetcher, rctx)?
    } else {
        match spec.mode {
            ProducerOutputMode::H264Nv12 => produce_video_frame_batch(base, unique_misses, spec, prefetcher, rctx)?,
            ProducerOutputMode::ImageSeq(seq_fmt) => {
                produce_image_batch(base, unique_misses, spec, seq_fmt, prefetcher, rctx)?
            }
            ProducerOutputMode::AlphaRgba => produce_clean_rgba8_batch(base, unique_misses, spec, prefetcher, rctx)?,
        }
    };
    unique_ref.fetch_add(items.len(), Ordering::Relaxed);
    for (stamp, bytes) in &items {
        cache.insert(*stamp, Arc::clone(bytes), bytes.len());
    }
    Ok(items)
}

#[cfg(not(target_arch = "wasm32"))]
type FrameBytes = Arc<Vec<u8>>;

#[cfg(not(target_arch = "wasm32"))]
fn finalize_emitted_payload(
    base: &Document,
    frame: usize,
    payload: FrameBytes,
    spec: &ProducerSpec,
) -> Result<FrameBytes> {
    if !spec.burn_in.enabled {
        return Ok(payload);
    }
    let needs_even = matches!(spec.mode, ProducerOutputMode::H264Nv12 | ProducerOutputMode::AlphaRgba);
    let stamp_ctx = BurnInStampCtx {
        base,
        total_frames: spec.total_meta_frames,
        fps: spec.fps,
        content_w: spec.opts.out_w,
        content_h: spec.opts.out_h,
        use_camera: spec.opts.use_camera,
        burn_in: &spec.burn_in,
        date_str: &spec.burn_in_date,
        needs_even,
    };
    let (stamped, sw, sh) = stamp_clean_rgba8_for_frame(&stamp_ctx, &payload, frame);
    match spec.mode {
        ProducerOutputMode::H264Nv12 => Ok(Arc::new(rgba8_to_nv12(&stamped, sw, sh))),
        ProducerOutputMode::AlphaRgba => Ok(Arc::new(stamped)),
        ProducerOutputMode::ImageSeq(seq_fmt) => Ok(Arc::new(encode_rgba8_frame_bytes(stamped, sw, sh, seq_fmt)?)),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn emit_batch_frames(
    base: &Document,
    spec: &ProducerSpec,
    batch_stamps: Vec<(usize, u64, Option<FrameBytes>)>,
    produced: &[(u64, FrameBytes)],
    cache: &mut FrameDedupeCache<FrameBytes>,
    tx: &std::sync::mpsc::SyncSender<Result<FrameBytes>>,
    rctx: &JobCtx,
) -> bool {
    for (frame, stamp, cached) in batch_stamps {
        if rctx.cancelled() {
            let _ = tx.send(Err(EngineError::Cancelled));
            return false;
        }
        let raw_payload = match resolve_batch_payload(stamp, cached, cache, produced) {
            Ok(p) => p,
            Err(err) => {
                let _ = tx.send(Err(err));
                return false;
            }
        };
        let payload = match finalize_emitted_payload(base, frame, raw_payload, spec) {
            Ok(p) => p,
            Err(err) => {
                let _ = tx.send(Err(err));
                return false;
            }
        };
        if tx.send(Ok(payload)).is_err() {
            return false;
        }
    }
    true
}

#[cfg(not(target_arch = "wasm32"))]
fn run_render_producer_loop(
    base: &Document,
    from: usize,
    to: usize,
    spec: &ProducerSpec,
    tx: &std::sync::mpsc::SyncSender<Result<Arc<Vec<u8>>>>,
    unique_ref: &std::sync::atomic::AtomicUsize,
    rctx: &JobCtx,
) {
    let batch_size = dynamic_batch_size(spec.opts.out_w, spec.opts.out_h);
    let prefetcher = if spec.has_linked { LinkedFilePrefetcher::start(base, from, to, rctx) } else { None };
    let mut cache: FrameDedupeCache<Arc<Vec<u8>>> = FrameDedupeCache::new(DEDUPE_MAX_ENTRIES, DEDUPE_MAX_BYTES);
    let mut batch_start = from;
    while batch_start <= to {
        if rctx.cancelled() {
            let _ = tx.send(Err(EngineError::Cancelled));
            return;
        }
        let batch_end = batch_start.saturating_add(batch_size - 1).min(to);
        let BatchFramePlan { batch_stamps, unique_misses } =
            collect_batch_stamps(base, batch_start, batch_end, &mut cache);
        let produced = match produce_and_cache_batch(base, &unique_misses, spec, prefetcher.as_ref(), &mut cache, unique_ref, rctx) {
            Ok(items) => items,
            Err(err) => {
                let _ = tx.send(Err(err));
                return;
            }
        };
        if !emit_batch_frames(base, spec, batch_stamps, &produced, &mut cache, tx, rctx) {
            return;
        }
        batch_start = batch_end.saturating_add(1);
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn spawn_render_producer_range(
    cfg: &PlayblastJobConfig,
    range: (usize, usize),
    mode: ProducerOutputMode,
    ctx: &JobCtx,
) -> Result<RenderProducer> {
    use std::sync::atomic::AtomicUsize;
    let (tx, rx) = std::sync::mpsc::sync_channel::<Result<Arc<Vec<u8>>>>(STREAM_CHANNEL_CAPACITY);
    let unique_count = Arc::new(AtomicUsize::new(0));
    let unique_ref = Arc::clone(&unique_count);
    let base = cfg.base.clone();
    let (from, to) = range;
    let opts = FrameRenderOpts::from_cfg(cfg);
    let total_meta_frames = base.timeline.as_ref().map_or(cfg.to + 1, |t| t.duration.max(cfg.to + 1));
    let spec = ProducerSpec {
        opts,
        mode,
        transparent_bg: cfg.transparent_bg,
        has_linked: crate::video_cmds::doc_has_linked_video(&base),
        fast_rgba8: is_fast_rgba8_eligible(&base, opts),
        fps: cfg.fps,
        total_meta_frames,
        burn_in: cfg.burn_in.clone(),
        burn_in_date: cfg.burn_in_date.clone(),
    };
    let rctx = ctx.clone();

    let handle = std::thread::Builder::new()
        .name("pc-playblast-render".into())
        .spawn(move || {
            if let Some(pool) = playblast_pool() {
                pool.install(|| run_render_producer_loop(&base, from, to, &spec, &tx, &unique_ref, &rctx));
            } else {
                run_render_producer_loop(&base, from, to, &spec, &tx, &unique_ref, &rctx);
            }
        })
        .map_err(|e| EngineError::Other(format!("failed to start playblast render thread: {e}")))?;
    Ok(RenderProducer { rx, unique_count, handle })
}

#[cfg(not(target_arch = "wasm32"))]
struct SequenceExportOutcome {
    unique_rendered: usize,
    resumed_frames: usize,
    audio_path: Option<PathBuf>,
}

#[cfg(any(not(target_arch = "wasm32"), test))]
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
struct SequenceManifest {
    version: u32,
    width: u32,
    height: u32,
    format: String,
    stem: String,
    from: usize,
    to: usize,
    transparent_bg: bool,
    frame_stamps: Vec<u64>,
    #[serde(default)]
    quality: Option<String>,
    #[serde(default)]
    scale: Option<f32>,
    #[serde(default)]
    use_camera: Option<bool>,
    #[serde(default)]
    include_audio: Option<bool>,
    #[serde(default)]
    burn_in_hash: u64,
}

#[cfg(any(not(target_arch = "wasm32"), test))]
impl SequenceManifest {
    fn settings_match(&self, other: &Self) -> bool {
        self.version == other.version
            && self.width == other.width
            && self.height == other.height
            && self.format == other.format
            && self.stem == other.stem
            && self.from == other.from
            && self.to == other.to
            && self.transparent_bg == other.transparent_bg
            && self.burn_in_hash == other.burn_in_hash
    }
}

#[cfg(any(not(target_arch = "wasm32"), test))]
fn seq_manifest_path(dir: &Path, stem: &str) -> PathBuf {
    dir.join(format!(".{stem}.playblast_seq_manifest.json"))
}

#[cfg(any(not(target_arch = "wasm32"), test))]
fn read_seq_manifest(dir: &Path, stem: &str) -> Option<SequenceManifest> {
    let raw = std::fs::read_to_string(seq_manifest_path(dir, stem)).ok()?;
    serde_json::from_str(&raw).ok()
}

#[cfg(any(not(target_arch = "wasm32"), test))]
fn write_seq_manifest(dir: &Path, stem: &str, manifest: &SequenceManifest) -> Result<()> {
    let final_path = seq_manifest_path(dir, stem);
    let tmp_path = dir.join(format!(".{stem}.playblast_seq_manifest.json.tmp"));
    let json_bytes = serde_json::to_vec_pretty(manifest)
        .map_err(|e| EngineError::Other(format!("serialize sequence manifest: {e}")))?;
    std::fs::write(&tmp_path, json_bytes)
        .map_err(|e| EngineError::Other(format!("write `{}`: {e}", tmp_path.display())))?;
    std::fs::rename(&tmp_path, &final_path)
        .map_err(|e| EngineError::Other(format!("commit `{}`: {e}", final_path.display())))?;
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn write_file_atomic(final_path: &Path, bytes: &[u8]) -> Result<()> {
    let tmp_name = final_path
        .file_name()
        .map(|n| format!("{}.tmp", n.to_string_lossy()))
        .unwrap_or_else(|| "frame.tmp".into());
    let tmp_path = final_path.with_file_name(tmp_name);
    if let Err(err) = crate::file_cmds::write_file(&tmp_path.to_string_lossy(), bytes) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Err(e) = std::fs::rename(&tmp_path, final_path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(EngineError::Other(format!("commit `{}`: {e}", final_path.display())));
    }
    Ok(())
}

pub(super) fn write_file_atomic_portable(final_path: &Path, bytes: &[u8]) -> Result<()> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        write_file_atomic(final_path, bytes)
    }
    #[cfg(target_arch = "wasm32")]
    {
        crate::file_cmds::write_file(&final_path.to_string_lossy(), bytes)
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn coalesce_missing_spans(from: usize, resumed: &[bool]) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut i = 0;
    while i < resumed.len() {
        if resumed[i] {
            i += 1;
            continue;
        }
        let start = i;
        while i < resumed.len() && !resumed[i] {
            i += 1;
        }
        spans.push((from + start, from + i - 1));
    }
    spans
}

#[cfg(not(target_arch = "wasm32"))]
fn plan_sequence_resume(
    dir: &Path,
    desired: &SequenceManifest,
    fresh: bool,
) -> Result<(Vec<bool>, usize)> {
    let existing = if fresh { None } else { read_seq_manifest(dir, &desired.stem) };
    let mut resumed = vec![false; desired.frame_stamps.len()];
    let mut resumed_count = 0usize;
    if let Some(prev) = existing.filter(|p| p.settings_match(desired)) {
        for (idx, &stamp) in desired.frame_stamps.iter().enumerate() {
            if prev.frame_stamps.get(idx).copied() != Some(stamp) {
                continue;
            }
            let f = desired.from + idx;
            let file_path = dir.join(format!("{}_{f:04}.{}", desired.stem, desired.format));
            if std::fs::metadata(&file_path).is_ok_and(|m| m.is_file() && m.len() > 0) {
                resumed[idx] = true;
                resumed_count += 1;
            }
        }
    }
    write_seq_manifest(dir, &desired.stem, desired)?;
    Ok((resumed, resumed_count))
}

#[cfg(not(target_arch = "wasm32"))]
fn export_playblast_sequence_streaming(
    cfg: &PlayblastJobConfig,
    dir: &Path,
    seq_fmt: PlayblastFormat,
    with_wav: bool,
    frame_stamps: &[u64],
    ctx: &JobCtx,
) -> Result<SequenceExportOutcome> {
    use std::sync::atomic::Ordering;

    std::fs::create_dir_all(dir).map_err(|e| EngineError::Other(format!("mkdir `{}`: {e}", dir.display())))?;
    let stem = crate::video_cmds::safe_stem(&cfg.base.name);
    let ext = seq_fmt.ext();
    let total = cfg.to - cfg.from + 1;
    let (quality, scale) = cfg.quality.manifest_fields();
    let manifest = SequenceManifest {
        version: CHUNK_MANIFEST_VERSION,
        width: cfg.out_w,
        height: cfg.out_h,
        format: ext.to_string(),
        stem: stem.clone(),
        from: cfg.from,
        to: cfg.to,
        transparent_bg: cfg.transparent_bg,
        frame_stamps: frame_stamps.to_vec(),
        quality,
        scale,
        use_camera: Some(cfg.use_camera),
        include_audio: Some(cfg.include_audio),
        burn_in_hash: cfg.manifest_burn_in_hash(),
    };
    let (resumed, resumed_frames) = plan_sequence_resume(dir, &manifest, cfg.fresh)?;
    let spans = coalesce_missing_spans(cfg.from, &resumed);
    let base_frac = if with_wav { 0.90 } else { 1.0 };
    let mut done = resumed_frames;
    let mut unique_rendered = 0usize;
    if resumed_frames > 0 {
        ctx.progress(
            base_frac * (done as f32 / total.max(1) as f32),
            &format!("Resumed {resumed_frames} / {total} frames..."),
        );
    }

    for (span_from, span_to) in spans {
        if ctx.cancelled() {
            return Err(EngineError::Cancelled);
        }
        let RenderProducer { rx, unique_count, handle: render_handle } =
            spawn_render_producer_range(cfg, (span_from, span_to), ProducerOutputMode::ImageSeq(seq_fmt), ctx)?;
        for f in span_from..=span_to {
            if ctx.cancelled() {
                drop(rx);
                let _ = render_handle.join();
                return Err(EngineError::Cancelled);
            }
            let bytes = match rx.recv() {
                Ok(Ok(b)) => b,
                Ok(Err(err)) => {
                    drop(rx);
                    let _ = render_handle.join();
                    return Err(err);
                }
                Err(_) => break,
            };
            let file_path = dir.join(format!("{stem}_{f:04}.{ext}"));
            if let Err(err) = write_file_atomic(&file_path, &bytes) {
                drop(rx);
                let _ = render_handle.join();
                return Err(err);
            }
            done += 1;
            ctx.progress(base_frac * (done as f32 / total.max(1) as f32), &format!("Exporting frame {done} / {total}..."));
        }
        let _ = render_handle.join();
        unique_rendered += unique_count.load(Ordering::Relaxed);
    }

    let mut audio_out = None;
    if with_wav && let Some(audio) = cfg.base.audio.as_ref() {
        let (fps_num, fps_den) = rational_fps(cfg.fps);
        let wav_path = dir.join(format!("{stem}_audio.wav"));
        match audio_mix::write_mixed_wav_to_path(audio, cfg.from, cfg.to, fps_num, fps_den, &wav_path, ctx) {
            Ok(true) => audio_out = Some(wav_path),
            Ok(false) => {}
            Err(err) => {
                let _ = std::fs::remove_file(&wav_path);
                return Err(err);
            }
        }
    }
    if ctx.cancelled() {
        return Err(EngineError::Cancelled);
    }
    let _ = std::fs::remove_file(seq_manifest_path(dir, &stem));
    ctx.progress(1.0, "Export complete");
    Ok(SequenceExportOutcome { unique_rendered, resumed_frames, audio_path: audio_out })
}

#[cfg(target_arch = "wasm32")]
fn export_playblast_sequence_inline(cfg: &PlayblastJobConfig, dir: &Path, seq_fmt: PlayblastFormat, ctx: &JobCtx) -> Result<(usize, Option<std::path::PathBuf>)> {
    std::fs::create_dir_all(dir).map_err(|e| EngineError::Other(format!("mkdir `{}`: {e}", dir.display())))?;
    let stem = crate::video_cmds::safe_stem(&cfg.base.name);
    let ext = seq_fmt.ext();
    let opts = FrameRenderOpts::from_cfg(cfg);
    let mut unique_rendered = 0usize;
    let mut cache: FrameDedupeCache<Arc<Vec<u8>>> = FrameDedupeCache::new(DEDUPE_MAX_ENTRIES, DEDUPE_MAX_BYTES);
    let total = cfg.to - cfg.from + 1;
    let total_meta_frames = cfg.base.timeline.as_ref().map_or(cfg.to + 1, |t| t.duration.max(cfg.to + 1));
    let keep_alpha = seq_fmt != PlayblastFormat::Jpg && cfg.transparent_bg;
    for (idx, f) in (cfg.from..=cfg.to).enumerate() {
        ctx.check()?;
        let stamp = playblast_frame_stamp(&cfg.base, f);
        let file_path = dir.join(format!("{stem}_{f:04}.{ext}"));
        if cfg.burn_in.enabled {
            let clean = if let Some(hit) = cache.get(stamp) {
                hit
            } else {
                let rgba = Arc::new(render_clean_rgba8_frame(&cfg.base, f, opts, keep_alpha));
                unique_rendered += 1;
                cache.insert(stamp, Arc::clone(&rgba), rgba.len());
                rgba
            };
            let stamp_ctx = BurnInStampCtx {
                base: &cfg.base,
                total_frames: total_meta_frames,
                fps: cfg.fps,
                content_w: cfg.content_w,
                content_h: cfg.content_h,
                use_camera: cfg.use_camera,
                burn_in: &cfg.burn_in,
                date_str: &cfg.burn_in_date,
                needs_even: false,
            };
            let (stamped, sw, sh) = stamp_clean_rgba8_for_frame(&stamp_ctx, &clean, f);
            let bytes = encode_rgba8_frame_bytes(stamped, sw, sh, seq_fmt)?;
            crate::file_cmds::write_file(&file_path.to_string_lossy(), &bytes)?;
        } else if let Some(prev_bytes) = cache.get(stamp) {
            crate::file_cmds::write_file(&file_path.to_string_lossy(), &prev_bytes)?;
        } else {
            let buf = render_playblast_frame_with_opts(&cfg.base, f, opts);
            let bytes = encode_frame_bytes(&buf, cfg.content_w, cfg.content_h, seq_fmt, cfg.transparent_bg)?;
            drop(buf);
            unique_rendered += 1;
            crate::file_cmds::write_file(&file_path.to_string_lossy(), &bytes)?;
            let byte_len = bytes.len();
            cache.insert(stamp, Arc::new(bytes), byte_len);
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
        .is_some_and(|e| matches!(e.to_ascii_lowercase().as_str(), "mp4" | "mov" | "webm"));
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

#[cfg(any(not(target_arch = "wasm32"), test))]
const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
#[cfg(any(not(target_arch = "wasm32"), test))]
const FNV_PRIME: u64 = 0x0100_0000_01b3;

#[cfg(any(not(target_arch = "wasm32"), test))]
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
struct ChunkManifest {
    version: u32,
    width: u32,
    height: u32,
    fps_num: u32,
    fps_den: u32,
    format: String,
    encoder: String,
    video_preset: String,
    from: usize,
    to: usize,
    chunk_size: usize,
    chunk_stamps: Vec<u64>,
    #[serde(default)]
    doc_stem: String,
    #[serde(default)]
    quality: Option<String>,
    #[serde(default)]
    scale: Option<f32>,
    #[serde(default)]
    use_camera: Option<bool>,
    #[serde(default)]
    include_audio: Option<bool>,
    #[serde(default)]
    burn_in_hash: u64,
}

#[cfg(any(not(target_arch = "wasm32"), test))]
impl ChunkManifest {
    fn non_encoder_settings_match(&self, other: &Self) -> bool {
        self.version == other.version
            && self.width == other.width
            && self.height == other.height
            && self.fps_num == other.fps_num
            && self.fps_den == other.fps_den
            && self.format == other.format
            && self.video_preset == other.video_preset
            && self.from == other.from
            && self.to == other.to
            && self.chunk_size == other.chunk_size
            && self.burn_in_hash == other.burn_in_hash
    }

    fn settings_match(&self, other: &Self) -> bool {
        self.non_encoder_settings_match(other) && self.encoder == other.encoder
    }
}

#[cfg(any(not(target_arch = "wasm32"), test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ChunkRange {
    index: usize,
    from: usize,
    to: usize,
}

#[cfg(any(not(target_arch = "wasm32"), test))]
impl ChunkRange {
    fn len(self) -> usize {
        self.to.saturating_sub(self.from).saturating_add(1)
    }
}

#[cfg(any(not(target_arch = "wasm32"), test))]
#[derive(Clone, Debug, PartialEq, Eq)]
struct ChunkResumePlan {
    invalidate_all: bool,
    resumed: Vec<bool>,
}

#[cfg(any(not(target_arch = "wasm32"), test))]
fn resolve_export_chunk_size(requested: Option<usize>, count: usize) -> Option<usize> {
    match requested {
        Some(0) => None,
        Some(n) => Some(n),
        None if count >= CHUNKED_EXPORT_THRESHOLD_FRAMES => Some(DEFAULT_EXPORT_CHUNK_FRAMES),
        None => None,
    }
}

#[cfg(any(not(target_arch = "wasm32"), test))]
fn compute_chunk_ranges(from: usize, to: usize, chunk_size: usize) -> Vec<ChunkRange> {
    let step = chunk_size.max(1);
    let mut ranges = Vec::new();
    let mut cur = from;
    let mut index = 0usize;
    while cur <= to {
        let end = cur.saturating_add(step - 1).min(to);
        ranges.push(ChunkRange { index, from: cur, to: end });
        cur = end.saturating_add(1);
        index += 1;
    }
    ranges
}

#[cfg(any(not(target_arch = "wasm32"), test))]
fn hash_u64_mix(acc: u64, value: u64) -> u64 {
    let mut h = acc;
    for b in value.to_le_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

/// Summary of an unfinished Playblast export saved on disk that can be resumed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResumablePlayblastInfo {
    pub path: String,
    pub format: String,
    pub completed: usize,
    pub total: usize,
    pub from: usize,
    pub to: usize,
    pub is_sequence: bool,
    pub doc_stem: String,
    pub video_preset: Option<String>,
    pub encoder: Option<String>,
    pub quality: Option<String>,
    pub scale_milli: Option<u32>,
    pub use_camera: Option<bool>,
    pub include_audio: Option<bool>,
    pub transparent_bg: Option<bool>,
}

/// Inspects `path` for an unfinished chunked video export or image sequence export on disk.
pub fn inspect_resumable_export(path: &Path, doc_stem: &str) -> Option<ResumablePlayblastInfo> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let want_stem = crate::video_cmds::safe_stem(doc_stem);
        let chunk_dir = chunk_dir_for_output(path);
        if let Some(m) = read_chunk_manifest(&chunk_dir)
            && m.version == CHUNK_MANIFEST_VERSION
            && !m.chunk_stamps.is_empty()
            && (m.doc_stem.is_empty() || m.doc_stem == want_stem)
        {
            let completed = (0..m.chunk_stamps.len())
                .filter(|&i| std::fs::metadata(chunk_file_path(&chunk_dir, i, &m.format)).is_ok_and(|md| md.is_file() && md.len() > 0))
                .count();
            if completed > 0 {
                return Some(ResumablePlayblastInfo {
                    path: path.to_string_lossy().into_owned(),
                    format: m.format,
                    completed,
                    total: m.chunk_stamps.len(),
                    from: m.from,
                    to: m.to,
                    is_sequence: false,
                    doc_stem: if m.doc_stem.is_empty() { want_stem } else { m.doc_stem },
                    video_preset: Some(m.video_preset),
                    encoder: Some(m.encoder),
                    quality: m.quality,
                    scale_milli: scale_to_milli(m.scale),
                    use_camera: m.use_camera,
                    include_audio: m.include_audio,
                    transparent_bg: None,
                });
            }
        }
        if let Some(m) = read_seq_manifest(path, &want_stem)
            && m.version == CHUNK_MANIFEST_VERSION
            && !m.frame_stamps.is_empty()
        {
            let completed = (0..m.frame_stamps.len())
                .filter(|&i| {
                    let f = m.from + i;
                    std::fs::metadata(path.join(format!("{}_{f:04}.{}", m.stem, m.format)))
                        .is_ok_and(|md| md.is_file() && md.len() > 0)
                })
                .count();
            if completed > 0 && completed < m.frame_stamps.len() {
                return Some(ResumablePlayblastInfo {
                    path: path.to_string_lossy().into_owned(),
                    format: m.format,
                    completed,
                    total: m.frame_stamps.len(),
                    from: m.from,
                    to: m.to,
                    is_sequence: true,
                    doc_stem: m.stem,
                    video_preset: None,
                    encoder: None,
                    quality: m.quality,
                    scale_milli: scale_to_milli(m.scale),
                    use_camera: m.use_camera,
                    include_audio: m.include_audio,
                    transparent_bg: Some(m.transparent_bg),
                });
            }
        }
        None
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (path, doc_stem);
        None
    }
}

/// Explicitly deletes saved intermediate chunk/sequence resume state for `path`.
pub fn discard_resumable_export(path: &Path, doc_stem: &str) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let chunk_dir = chunk_dir_for_output(path);
        if chunk_dir.exists() {
            let _ = std::fs::remove_dir_all(&chunk_dir);
        }
        let stem = crate::video_cmds::safe_stem(doc_stem);
        if let Some(m) = read_seq_manifest(path, &stem) {
            for f in m.from..=m.to {
                let frame_name = format!("{}_{f:04}.{}", m.stem, m.format);
                let _ = std::fs::remove_file(path.join(&frame_name));
                let _ = std::fs::remove_file(path.join(format!("{frame_name}.tmp")));
            }
            let _ = std::fs::remove_file(path.join(format!("{}_audio.wav", m.stem)));
        }
        let manifest = seq_manifest_path(path, &stem);
        if manifest.exists() {
            let _ = std::fs::remove_file(&manifest);
        }
        let manifest_tmp = path.join(format!(".{stem}.playblast_seq_manifest.json.tmp"));
        if manifest_tmp.exists() {
            let _ = std::fs::remove_file(&manifest_tmp);
        }
    }
    #[cfg(target_arch = "wasm32")]
    let _ = (path, doc_stem);
}

#[cfg(any(not(target_arch = "wasm32"), test))]
struct Blake3StdHasher(blake3::Hasher);

#[cfg(any(not(target_arch = "wasm32"), test))]
impl Blake3StdHasher {
    fn new() -> Self {
        Self(blake3::Hasher::new())
    }

    fn finish_u64(&self) -> u64 {
        let digest = self.0.finalize();
        let b = digest.as_bytes();
        u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
    }
}

#[cfg(any(not(target_arch = "wasm32"), test))]
impl std::hash::Hasher for Blake3StdHasher {
    fn write(&mut self, bytes: &[u8]) {
        self.0.update(bytes);
    }

    fn finish(&self) -> u64 {
        self.finish_u64()
    }
}

/// Memoizes per-tile pixel hashes and external linked file metadata during one export so
/// cross-process persistent stamps stay both fast and 100% deterministic across restarts.
#[cfg(any(not(target_arch = "wasm32"), test))]
#[derive(Default)]
struct PersistentStampCache {
    tile_hashes: std::collections::HashMap<usize, [u8; 32]>,
    file_meta: std::collections::HashMap<PathBuf, (u64, u128)>,
}

#[cfg(any(not(target_arch = "wasm32"), test))]
impl PersistentStampCache {
    fn hash_surface(&mut self, surf: &photocraft_raster::Surface, h: &mut Blake3StdHasher) {
        use std::hash::Hash;

        (surf.format().mode as u8).hash(h);
        (surf.format().sample as u8).hash(h);
        surf.format().alpha.hash(h);
        surf.default_bytes().hash(h);
        surf.tile_count().hash(h);
        for (coord, tile) in surf.tiles() {
            coord.tx.hash(h);
            coord.ty.hash(h);
            let ptr = Arc::as_ptr(tile) as usize;
            let digest = *self.tile_hashes.entry(ptr).or_insert_with(|| {
                let bytes = tile.bytes();
                *blake3::hash(&bytes).as_bytes()
            });
            h.0.update(&digest);
        }
    }

    fn hash_linked_file(&mut self, base_dir: &str, rel: &str, h: &mut Blake3StdHasher) {
        use std::hash::Hash;

        base_dir.hash(h);
        rel.hash(h);
        let full = crate::linked_seq_cache::resolve_linked_path(base_dir, rel);
        let (len, mtime_ns) = *self.file_meta.entry(full.clone()).or_insert_with(|| {
            match std::fs::metadata(&full) {
                Ok(md) => {
                    let mtime = md
                        .modified()
                        .ok()
                        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                        .map_or(0, |d| d.as_nanos());
                    (md.len(), mtime)
                }
                Err(_) => (0, 0),
            }
        });
        len.hash(h);
        mtime_ns.hash(h);
    }
}

#[cfg(any(not(target_arch = "wasm32"), test))]
fn hash_persistent_camera(doc: &Document, frame: usize, fps: f32, use_camera: bool, h: &mut Blake3StdHasher) {
    use std::hash::Hash;

    use_camera.hash(h);
    if !use_camera {
        return;
    }
    let Some(cam) = doc.active_camera_at(frame).filter(|c| c.enabled) else {
        0u8.hash(h);
        return;
    };
    1u8.hash(h);
    cam.aspect_preset.hash(h);
    cam.eval_final_at(frame, fps).hash_into(h);
    cam.motion_blur.hash_into(h);
    cam.multiplane.hash_into(h);
    if cam.multiplane.enabled {
        cam.multiplane.eval_depth_at(frame).hash_into(h);
    }
    if cam.motion_blur.enabled && cam.motion_blur.shutter_angle > 0.0 {
        let half = 0.5 * f64::from(cam.motion_blur.shutter_angle) / 360.0;
        cam.eval_final_at_f64((frame as f64) - half, fps).hash_into(h);
        cam.eval_final_at_f64((frame as f64) + half, fps).hash_into(h);
    }
    cam.post_fx.hash_into(h);
    cam.particles.hash_into(h);
    cam.hash_fx_at(frame, h);
    let pf = cam.eval_post_fx_at(frame);
    if cam.has_active_particles_at(frame) || (pf.is_active() && pf.film_grain.enabled && pf.film_grain.animated) {
        frame.hash(h);
    }
}

#[cfg(any(not(target_arch = "wasm32"), test))]
fn hash_persistent_layer_content(
    l: &photocraft_doc::Layer,
    frame: usize,
    cache: &mut PersistentStampCache,
    h: &mut Blake3StdHasher,
) {
    use photocraft_doc::LayerContent;
    use std::hash::Hash;

    if let Some(v) = &l.video {
        1u8.hash(h);
        if v.is_empty() {
            0u8.hash(h);
            return;
        }
        let Some(at) = v.resolved_source_frame(frame) else {
            0u8.hash(h);
            return;
        };
        if !v.show_altered
            && let Some(orig) = v.original_frames.as_ref().and_then(|fs| fs.get(at))
        {
            2u8.hash(h);
            cache.hash_surface(orig, h);
            return;
        }
        let Some(cid) = v.cel_at(at) else {
            0u8.hash(h);
            return;
        };
        let Some(cel) = v.cel(cid) else {
            0u8.hash(h);
            return;
        };
        if let (Some(idx), Some(seq)) = (cel.linked_index, v.linked.as_ref()) {
            3u8.hash(h);
            idx.hash(h);
            seq.center_align.hash(h);
            seq.scale.to_bits().hash(h);
            for m in seq.transform {
                m.to_bits().hash(h);
            }
            if let Some(rel) = seq.files.get(idx as usize) {
                cache.hash_linked_file(&seq.base_dir, rel, h);
            }
        } else {
            4u8.hash(h);
            cache.hash_surface(&cel.surface, h);
        }
        return;
    }

    0u8.hash(h);
    match &l.content {
        LayerContent::Raster(s) => {
            1u8.hash(h);
            cache.hash_surface(s, h);
        }
        LayerContent::Group(g) => {
            2u8.hash(h);
            g.artboard.is_some().hash(h);
            g.children.len().hash(h);
        }
        other => {
            3u8.hash(h);
            let dbg = format!("{other:?}");
            h.0.update(dbg.as_bytes());
        }
    }
}

#[cfg(any(not(target_arch = "wasm32"), test))]
#[derive(Clone, Copy)]
struct PersistentLayerHashCtx<'a> {
    doc: &'a Document,
    frame: usize,
    fps: f32,
    scene_duration: usize,
    timeline_step: u32,
}

#[cfg(any(not(target_arch = "wasm32"), test))]
fn hash_persistent_layer_anim(
    l: &photocraft_doc::Layer,
    fx_enabled: bool,
    ctx: PersistentLayerHashCtx<'_>,
    cache: &mut PersistentStampCache,
    h: &mut Blake3StdHasher,
) {
    use std::hash::Hash;

    if let Some(fx) = l.anim_fx.as_deref() {
        1u8.hash(h);
        fx.hash_scalars_into(h);
        if let Some(m) = &fx.motion_mask {
            cache.hash_surface(&m.surface, h);
        }
        if fx_enabled && fx.has_any_effect() {
            let eff_fx: std::borrow::Cow<'_, photocraft_doc::LayerAnimFx> =
                if let Some(m) = l.anim_motion.as_deref().filter(|m| m.is_active() && m.has_fx_keys()) {
                    std::borrow::Cow::Owned(m.eval_fx_at(fx, ctx.frame))
                } else {
                    std::borrow::Cow::Borrowed(fx)
                };
            let (phase, env) = eff_fx.timing.eval_time_and_envelope_stepped(ctx.frame, ctx.fps, ctx.scene_duration, ctx.timeline_step);
            if eff_fx.uses_continuous_phase() {
                phase.to_bits().hash(h);
            }
            env.to_bits().hash(h);
            if eff_fx.line_boil.enabled {
                eff_fx.line_boil.eval_step_seed(ctx.frame, ctx.timeline_step).hash(h);
            }
        }
    } else {
        0u8.hash(h);
    }
    if let Some(m) = l.anim_motion.as_deref().filter(|m| m.is_active()) {
        1u8.hash(h);
        m.hash_at(ctx.frame, l.z_depth, h);
    } else {
        0u8.hash(h);
    }
    if let Some(p) = l.anim_puppet.as_deref().filter(|p| p.is_active()) {
        1u8.hash(h);
        p.hash_at(ctx.frame, h);
    } else {
        0u8.hash(h);
    }
}

#[cfg(any(not(target_arch = "wasm32"), test))]
fn hash_persistent_layer_masks_and_fx(
    l: &photocraft_doc::Layer,
    cache: &mut PersistentStampCache,
    h: &mut Blake3StdHasher,
) {
    use std::hash::Hash;

    if !l.effects.items.is_empty() {
        let dbg = format!("{:?}", l.effects);
        h.0.update(dbg.as_bytes());
    }
    if let Some(mask) = &l.mask {
        1u8.hash(h);
        mask.enabled.hash(h);
        mask.density.to_bits().hash(h);
        mask.feather.to_bits().hash(h);
        cache.hash_surface(&mask.surface, h);
    } else {
        0u8.hash(h);
    }
    if let Some(vm) = &l.vector_mask
        && let Ok(bytes) = serde_json::to_vec(vm)
    {
        h.0.update(&bytes);
    }
}

#[cfg(any(not(target_arch = "wasm32"), test))]
fn hash_persistent_layer_tree(
    ctx: PersistentLayerHashCtx<'_>,
    l: &photocraft_doc::Layer,
    depth: usize,
    cache: &mut PersistentStampCache,
    h: &mut Blake3StdHasher,
) {
    use photocraft_doc::{LayerContent, MAX_GROUP_DEPTH};
    use std::hash::Hash;

    let props = ctx.doc.props_at(l, ctx.frame);
    props.visible.hash(h);
    if !props.visible {
        return;
    }
    props.opacity.to_bits().hash(h);
    (props.blend as u8).hash(h);
    props.fx_enabled.hash(h);
    l.fill_opacity.to_bits().hash(h);
    l.clipped.hash(h);
    l.ignore_camera.hash(h);
    l.z_depth.to_bits().hash(h);
    l.maintain_size.hash(h);
    l.excluded_channels.hash(h);
    l.advanced.hash(h);
    l.blend_if.hash(h);
    hash_persistent_layer_anim(l, props.fx_enabled, ctx, cache, h);
    hash_persistent_layer_masks_and_fx(l, cache, h);
    hash_persistent_layer_content(l, ctx.frame, cache, h);
    if depth < MAX_GROUP_DEPTH
        && let LayerContent::Group(g) = &l.content
    {
        for child in &g.children {
            hash_persistent_layer_tree(ctx, child, depth + 1, cache, h);
        }
    }
}

/// Deterministic, cross-process persistent frame content hash (zero RAM pointers, zero session
/// IDs, includes external linked file size/mtime) so resume survives power cuts and restarts.
#[cfg(any(not(target_arch = "wasm32"), test))]
fn compute_persistent_frame_stamp(
    doc: &Document,
    frame: usize,
    use_camera: bool,
    cache: &mut PersistentStampCache,
) -> u64 {
    use std::hash::Hash;

    let mut h = Blake3StdHasher::new();
    doc.size.width.hash(&mut h);
    doc.size.height.hash(&mut h);
    (doc.mode as u8).hash(&mut h);
    (doc.depth as u8).hash(&mut h);
    if let Some(icc) = &doc.icc_profile {
        h.0.update(icc);
    }
    doc.global_light.angle.to_bits().hash(&mut h);
    doc.global_light.altitude.to_bits().hash(&mut h);
    doc.color_table.is_some().hash(&mut h);
    doc.duotone.is_some().hash(&mut h);
    let fps = doc.timeline.as_ref().map_or(24.0, |t| t.fps);
    let scene_duration = doc.timeline.as_ref().map_or(24, |t| t.duration.max(1));
    let timeline_step = doc.timeline.as_ref().map_or(1, |t| t.step.max(1));
    fps.to_bits().hash(&mut h);
    timeline_step.hash(&mut h);
    hash_persistent_camera(doc, frame, fps, use_camera, &mut h);
    let ctx = PersistentLayerHashCtx { doc, frame, fps, scene_duration, timeline_step };
    for l in &doc.layers {
        hash_persistent_layer_tree(ctx, l, 0, cache, &mut h);
    }
    h.finish_u64()
}

#[cfg(any(not(target_arch = "wasm32"), test))]
fn compute_chunk_stamp_cached(
    doc: &Document,
    chunk_from: usize,
    chunk_to: usize,
    use_camera: bool,
    cache: &mut PersistentStampCache,
) -> u64 {
    let mut h = FNV_OFFSET_BASIS;
    h = hash_u64_mix(h, u64::from(use_camera));
    h = hash_u64_mix(h, chunk_from as u64);
    h = hash_u64_mix(h, chunk_to as u64);
    for f in chunk_from..=chunk_to {
        h = hash_u64_mix(h, compute_persistent_frame_stamp(doc, f, use_camera, cache));
    }
    h
}

#[cfg(any(not(target_arch = "wasm32"), test))]
fn compute_all_chunk_stamps(doc: &Document, ranges: &[ChunkRange], use_camera: bool) -> Vec<u64> {
    let mut cache = PersistentStampCache::default();
    ranges
        .iter()
        .map(|r| compute_chunk_stamp_cached(doc, r.from, r.to, use_camera, &mut cache))
        .collect()
}

#[cfg(not(target_arch = "wasm32"))]
fn compute_all_sequence_stamps(doc: &Document, from: usize, to: usize, use_camera: bool) -> Vec<u64> {
    let mut cache = PersistentStampCache::default();
    (from..=to)
        .map(|f| compute_persistent_frame_stamp(doc, f, use_camera, &mut cache))
        .collect()
}

#[cfg(any(not(target_arch = "wasm32"), test))]
fn chunk_dir_for_output(out_path: &Path) -> PathBuf {
    let parent = out_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let file_name = out_path
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|n| !n.is_empty())
        .unwrap_or("playblast");
    parent.join(format!(".{file_name}.playblast_chunks"))
}

#[cfg(any(not(target_arch = "wasm32"), test))]
fn chunk_file_path(chunk_dir: &Path, index: usize, ext: &str) -> PathBuf {
    chunk_dir.join(format!("chunk_{index:04}.{ext}"))
}

#[cfg(any(not(target_arch = "wasm32"), test))]
fn chunk_part_path(chunk_dir: &Path, index: usize, ext: &str) -> PathBuf {
    chunk_dir.join(format!("chunk_{index:04}.part.{ext}"))
}

#[cfg(any(not(target_arch = "wasm32"), test))]
fn plan_chunk_resume(chunk_dir: &Path, desired: &ChunkManifest, existing: Option<&ChunkManifest>) -> ChunkResumePlan {
    let Some(prev) = existing.filter(|prev| prev.settings_match(desired)) else {
        return ChunkResumePlan {
            invalidate_all: true,
            resumed: vec![false; desired.chunk_stamps.len()],
        };
    };
    let resumed = desired
        .chunk_stamps
        .iter()
        .enumerate()
        .map(|(idx, &stamp)| {
            if prev.chunk_stamps.get(idx).copied() != Some(stamp) {
                return false;
            }
            let path = chunk_file_path(chunk_dir, idx, &desired.format);
            std::fs::metadata(&path).is_ok_and(|m| m.is_file() && m.len() > 0)
        })
        .collect();
    ChunkResumePlan { invalidate_all: false, resumed }
}

#[cfg(any(not(target_arch = "wasm32"), test))]
fn read_chunk_manifest(chunk_dir: &Path) -> Option<ChunkManifest> {
    let raw = std::fs::read_to_string(chunk_dir.join("manifest.json")).ok()?;
    serde_json::from_str(&raw).ok()
}

#[cfg(any(not(target_arch = "wasm32"), test))]
fn write_chunk_manifest(chunk_dir: &Path, manifest: &ChunkManifest) -> Result<()> {
    let manifest_path = chunk_dir.join("manifest.json");
    let tmp_path = chunk_dir.join("manifest.json.tmp");
    let json_bytes = serde_json::to_vec_pretty(manifest)
        .map_err(|e| EngineError::Other(format!("serialize chunk manifest: {e}")))?;
    std::fs::write(&tmp_path, json_bytes)
        .map_err(|e| EngineError::Other(format!("write `{}`: {e}", tmp_path.display())))?;
    std::fs::rename(&tmp_path, &manifest_path)
        .map_err(|e| EngineError::Other(format!("commit `{}`: {e}", manifest_path.display())))?;
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn prepare_chunk_dir(chunk_dir: &Path, desired: &ChunkManifest, fresh: bool) -> Result<ChunkResumePlan> {
    let existing = if fresh { None } else { read_chunk_manifest(chunk_dir) };
    let plan = plan_chunk_resume(chunk_dir, desired, existing.as_ref());
    if (fresh || plan.invalidate_all) && chunk_dir.exists() {
        let _ = std::fs::remove_dir_all(chunk_dir);
    }
    std::fs::create_dir_all(chunk_dir)
        .map_err(|e| EngineError::Other(format!("mkdir `{}`: {e}", chunk_dir.display())))?;
    if let Ok(entries) = std::fs::read_dir(chunk_dir) {
        for entry in entries.flatten() {
            if entry.file_name().to_string_lossy().contains(".part.") {
                let _ = std::fs::remove_file(entry.path());
            }
        }
    }
    for (idx, &is_resumed) in plan.resumed.iter().enumerate() {
        if !is_resumed {
            let stale = chunk_file_path(chunk_dir, idx, &desired.format);
            let _ = std::fs::remove_file(stale);
        }
    }
    write_chunk_manifest(chunk_dir, desired)?;
    Ok(plan)
}

#[cfg(not(target_arch = "wasm32"))]
fn stream_format_codec_name(sf: VideoStreamFormat) -> &'static str {
    match sf {
        VideoStreamFormat::H264Nv12(enc) => enc.codec_name(),
        VideoStreamFormat::AlphaRgba(codec) => codec.codec_name(),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn stream_format_can_retry_cpu(sf: VideoStreamFormat) -> bool {
    matches!(sf, VideoStreamFormat::H264Nv12(enc) if enc != ResolvedVideoEncoder::Cpu)
}

#[cfg(not(target_arch = "wasm32"))]
struct VideoRangeTarget<'a> {
    ffmpeg_exe: &'a Path,
    out_path: &'a Path,
    wav_path: Option<&'a Path>,
    fps: (u32, u32),
    stream_format: VideoStreamFormat,
    range: (usize, usize),
    progress: Option<ffmpeg::native::EncodeProgressRange>,
}

#[cfg(not(target_arch = "wasm32"))]
fn encode_video_range(cfg: &PlayblastJobConfig, target: &VideoRangeTarget<'_>, ctx: &JobCtx) -> Result<usize> {
    use std::sync::atomic::Ordering;

    let (from, to) = target.range;
    let count = to.saturating_sub(from).saturating_add(1);
    let mode = match target.stream_format {
        VideoStreamFormat::H264Nv12(_) => ProducerOutputMode::H264Nv12,
        VideoStreamFormat::AlphaRgba(_) => ProducerOutputMode::AlphaRgba,
    };
    let RenderProducer { rx, unique_count, handle: render_handle } =
        spawn_render_producer_range(cfg, (from, to), mode, ctx)?;
    let spec = ffmpeg::native::VideoEncodeSpec {
        ffmpeg_exe: target.ffmpeg_exe,
        out_path: target.out_path,
        wav_path: target.wav_path,
        width: cfg.out_w,
        height: cfg.out_h,
        fps_num: target.fps.0,
        fps_den: target.fps.1,
        stream_format: target.stream_format,
        video_preset: cfg.video_preset,
        total_frames: count,
        progress: target.progress,
    };
    ffmpeg::native::stream_frames_to_ffmpeg(&spec, rx, render_handle, ctx)?;
    Ok(unique_count.load(Ordering::Relaxed))
}

#[cfg(not(target_arch = "wasm32"))]
fn encode_video_attempt(
    cfg: &PlayblastJobConfig,
    ffmpeg_exe: &Path,
    wav_path: Option<&Path>,
    fps: (u32, u32),
    stream_format: VideoStreamFormat,
    ctx: &JobCtx,
) -> Result<usize> {
    let target = VideoRangeTarget {
        ffmpeg_exe,
        out_path: Path::new(&cfg.path),
        wav_path,
        fps,
        stream_format,
        range: (cfg.from, cfg.to),
        progress: None,
    };
    encode_video_range(cfg, &target, ctx)
}

#[cfg(not(target_arch = "wasm32"))]
struct PrecomputedChunks {
    chunk_size: usize,
    ranges: Vec<ChunkRange>,
    stamps: Vec<u64>,
}

#[cfg(not(target_arch = "wasm32"))]
struct ChunkedExportCtx<'a> {
    cfg: &'a PlayblastJobConfig,
    ffmpeg_exe: &'a Path,
    wav_path: Option<&'a Path>,
    fps: (u32, u32),
    chunks: &'a PrecomputedChunks,
    chunk_dir: &'a Path,
}

#[cfg(not(target_arch = "wasm32"))]
struct ChunkedPassOutcome {
    unique_rendered: usize,
    resumed_chunks: usize,
    total_chunks: usize,
}

#[cfg(not(target_arch = "wasm32"))]
enum ChunkedPassResult {
    Done(ChunkedPassOutcome),
    RetryOnCpu,
}

/// Removes only an incomplete merged output file on cancel while keeping finished chunks and
/// `manifest.json` intact in `chunk_dir` so the user can resume cleanly later.
#[cfg(not(target_arch = "wasm32"))]
fn cleanup_chunked_cancel(_chunk_dir: &Path, out_path: &Path) {
    let _ = std::fs::remove_file(out_path);
}

#[cfg(not(target_arch = "wasm32"))]
fn build_chunk_manifest_for_ctx(ec: &ChunkedExportCtx<'_>, stream_format: VideoStreamFormat) -> ChunkManifest {
    let (quality, scale) = ec.cfg.quality.manifest_fields();
    ChunkManifest {
        version: CHUNK_MANIFEST_VERSION,
        width: ec.cfg.out_w,
        height: ec.cfg.out_h,
        fps_num: ec.fps.0,
        fps_den: ec.fps.1,
        format: ec.cfg.fmt.ext().to_string(),
        encoder: stream_format_codec_name(stream_format).to_string(),
        video_preset: ec.cfg.video_preset.as_str().to_string(),
        from: ec.cfg.from,
        to: ec.cfg.to,
        chunk_size: ec.chunks.chunk_size,
        chunk_stamps: ec.chunks.stamps.clone(),
        doc_stem: crate::video_cmds::safe_stem(&ec.cfg.base.name),
        quality,
        scale,
        use_camera: Some(ec.cfg.use_camera),
        include_audio: Some(ec.cfg.include_audio),
        burn_in_hash: ec.cfg.manifest_burn_in_hash(),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn encode_and_commit_chunk(
    ec: &ChunkedExportCtx<'_>,
    chunk: ChunkRange,
    stream_format: VideoStreamFormat,
    completed_frames: usize,
    ctx: &JobCtx,
) -> Result<usize> {
    let ext = ec.cfg.fmt.ext();
    let part_path = chunk_part_path(ec.chunk_dir, chunk.index, ext);
    let final_path = chunk_file_path(ec.chunk_dir, chunk.index, ext);
    let total_frames = ec.cfg.to.saturating_sub(ec.cfg.from).saturating_add(1).max(1);
    let total_chunks = ec.chunks.ranges.len().max(1);
    let start_frac = 0.05 + 0.90 * (completed_frames as f32 / total_frames as f32);
    let end_frac = 0.05 + 0.90 * ((completed_frames + chunk.len()) as f32 / total_frames as f32);
    let target = VideoRangeTarget {
        ffmpeg_exe: ec.ffmpeg_exe,
        out_path: &part_path,
        wav_path: None,
        fps: ec.fps,
        stream_format,
        range: (chunk.from, chunk.to),
        progress: Some(ffmpeg::native::EncodeProgressRange {
            start_frac,
            end_frac,
            global_offset: completed_frames,
            global_total: total_frames,
            chunk_index: Some((chunk.index + 1, total_chunks)),
        }),
    };
    let unique = match encode_video_range(ec.cfg, &target, ctx) {
        Ok(u) => u,
        Err(err) => {
            let _ = std::fs::remove_file(&part_path);
            return Err(err);
        }
    };
    if ctx.cancelled() {
        let _ = std::fs::remove_file(&part_path);
        return Err(EngineError::Cancelled);
    }
    if let Err(e) = std::fs::rename(&part_path, &final_path) {
        let _ = std::fs::remove_file(&part_path);
        return Err(EngineError::Other(format!("commit chunk `{}`: {e}", final_path.display())));
    }
    Ok(unique)
}

#[cfg(not(target_arch = "wasm32"))]
fn run_chunked_video_pass(
    ec: &ChunkedExportCtx<'_>,
    stream_format: VideoStreamFormat,
    ctx: &JobCtx,
) -> Result<ChunkedPassResult> {
    let out_path = Path::new(&ec.cfg.path);
    let manifest = build_chunk_manifest_for_ctx(ec, stream_format);
    let plan = prepare_chunk_dir(ec.chunk_dir, &manifest, ec.cfg.fresh)?;
    let total_frames = ec.cfg.to.saturating_sub(ec.cfg.from).saturating_add(1).max(1);
    let total_chunks = ec.chunks.ranges.len();
    let mut completed_frames = 0usize;
    let mut resumed_chunks = 0usize;
    let mut unique_rendered = 0usize;
    let mut any_encoded_ok = false;

    for &chunk in &ec.chunks.ranges {
        if ctx.cancelled() {
            cleanup_chunked_cancel(ec.chunk_dir, out_path);
            return Err(EngineError::Cancelled);
        }
        if plan.resumed.get(chunk.index).copied().unwrap_or(false) {
            resumed_chunks += 1;
            completed_frames += chunk.len();
            let frac = 0.05 + 0.90 * (completed_frames as f32 / total_frames as f32);
            ctx.progress(frac, &format!("Resumed chunk {} / {}...", chunk.index + 1, total_chunks));
            continue;
        }
        match encode_and_commit_chunk(ec, chunk, stream_format, completed_frames, ctx) {
            Ok(unique) => {
                any_encoded_ok = true;
                unique_rendered += unique;
                completed_frames += chunk.len();
            }
            Err(err) if matches!(err, EngineError::Cancelled) || ctx.cancelled() => {
                cleanup_chunked_cancel(ec.chunk_dir, out_path);
                return Err(EngineError::Cancelled);
            }
            Err(_) if !any_encoded_ok && stream_format_can_retry_cpu(stream_format) => {
                return Ok(ChunkedPassResult::RetryOnCpu);
            }
            Err(err) => return Err(err),
        }
    }

    if ctx.cancelled() {
        cleanup_chunked_cancel(ec.chunk_dir, out_path);
        return Err(EngineError::Cancelled);
    }
    ctx.progress(0.95, &format!("Merging {total_chunks} video chunks..."));
    let ext = ec.cfg.fmt.ext();
    let chunk_paths: Vec<PathBuf> = ec.chunks.ranges.iter().map(|c| chunk_file_path(ec.chunk_dir, c.index, ext)).collect();
    if let Err(err) = ffmpeg::native::concat_video_chunks(ec.ffmpeg_exe, &chunk_paths, ec.wav_path, out_path, ec.cfg.fmt, ctx) {
        if matches!(err, EngineError::Cancelled) || ctx.cancelled() {
            cleanup_chunked_cancel(ec.chunk_dir, out_path);
            return Err(EngineError::Cancelled);
        }
        return Err(err);
    }
    let _ = std::fs::remove_dir_all(ec.chunk_dir);
    Ok(ChunkedPassResult::Done(ChunkedPassOutcome { unique_rendered, resumed_chunks, total_chunks }))
}

#[cfg(not(target_arch = "wasm32"))]
struct ActiveEncoderState {
    stream_format: VideoStreamFormat,
    fallback: bool,
    note: Option<String>,
}

#[cfg(not(target_arch = "wasm32"))]
fn prefer_saved_cpu_chunks_on_auto(ec: &ChunkedExportCtx<'_>, enc: &mut ActiveEncoderState) {
    if ec.cfg.fresh || ec.cfg.encoder != VideoEncoderChoice::Auto || !stream_format_can_retry_cpu(enc.stream_format) {
        return;
    }
    let Some(existing) = read_chunk_manifest(ec.chunk_dir) else { return };
    if existing.encoder != ResolvedVideoEncoder::Cpu.codec_name() {
        return;
    }
    let probe = build_chunk_manifest_for_ctx(ec, VideoStreamFormat::H264Nv12(ResolvedVideoEncoder::Cpu));
    if !existing.non_encoder_settings_match(&probe) {
        return;
    }
    let has_saved_chunk = (0..existing.chunk_stamps.len())
        .any(|i| std::fs::metadata(chunk_file_path(ec.chunk_dir, i, &existing.format)).is_ok_and(|m| m.is_file() && m.len() > 0));
    if has_saved_chunk {
        enc.stream_format = VideoStreamFormat::H264Nv12(ResolvedVideoEncoder::Cpu);
        enc.fallback = true;
        enc.note = Some("resuming saved CPU chunks".into());
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn export_playblast_video_chunked(
    ec: &ChunkedExportCtx<'_>,
    enc: &mut ActiveEncoderState,
    ctx: &JobCtx,
) -> Result<ChunkedPassOutcome> {
    prefer_saved_cpu_chunks_on_auto(ec, enc);
    match run_chunked_video_pass(ec, enc.stream_format, ctx)? {
        ChunkedPassResult::Done(outcome) => Ok(outcome),
        ChunkedPassResult::RetryOnCpu => {
            let _ = std::fs::remove_dir_all(ec.chunk_dir);
            let failed_codec = stream_format_codec_name(enc.stream_format);
            enc.stream_format = VideoStreamFormat::H264Nv12(ResolvedVideoEncoder::Cpu);
            enc.fallback = true;
            enc.note = Some(format!("{failed_codec} failed at runtime; using CPU"));
            ctx.progress(0.05, "Hardware encoder failed, falling back to CPU (libx264)...");
            match run_chunked_video_pass(ec, enc.stream_format, ctx)? {
                ChunkedPassResult::Done(outcome) => Ok(outcome),
                ChunkedPassResult::RetryOnCpu => Err(EngineError::Other("CPU video chunk export failed".into())),
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn export_playblast_video_single(
    cfg: &PlayblastJobConfig,
    ffmpeg_exe: &Path,
    wav_path: Option<&Path>,
    fps: (u32, u32),
    enc: &mut ActiveEncoderState,
    ctx: &JobCtx,
) -> Result<usize> {
    match encode_video_attempt(cfg, ffmpeg_exe, wav_path, fps, enc.stream_format, ctx) {
        Ok(unique) => Ok(unique),
        Err(err)
            if stream_format_can_retry_cpu(enc.stream_format)
                && !matches!(err, EngineError::Cancelled)
                && !ctx.cancelled() =>
        {
            let _ = std::fs::remove_file(&cfg.path);
            let failed_codec = stream_format_codec_name(enc.stream_format);
            enc.stream_format = VideoStreamFormat::H264Nv12(ResolvedVideoEncoder::Cpu);
            enc.fallback = true;
            enc.note = Some(format!("{failed_codec} failed at runtime; using CPU"));
            ctx.progress(0.05, "Hardware encoder failed, falling back to CPU (libx264)...");
            encode_video_attempt(cfg, ffmpeg_exe, wav_path, fps, enc.stream_format, ctx)
        }
        Err(err) => Err(err),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn export_playblast_video_fallback_png(
    cfg: &PlayblastJobConfig,
    fps: (u32, u32),
    seq_stamps: &[u64],
    ctx: &JobCtx,
) -> Result<Value> {
    let count = cfg.to - cfg.from + 1;
    let dir = fallback_dir_for_video_path(&cfg.path, &cfg.base.name);
    let outcome = export_playblast_sequence_streaming(cfg, &dir, PlayblastFormat::Png, cfg.include_audio, seq_stamps, ctx)?;
    let stem = crate::video_cmds::safe_stem(&cfg.base.name);
    let audio_str = outcome.audio_path.as_ref().map(|p| p.to_string_lossy().into_owned());
    let out_name = format!("{stem}_playblast.{}", cfg.fmt.ext());
    let ffmpeg_cmd = build_ffmpeg_fallback_command(&dir, &stem, cfg.from, fps.0, fps.1, audio_str.as_deref(), &out_name);
    Ok(json!({
        "frames": count,
        "uniqueRendered": outcome.unique_rendered,
        "resumedFrames": outcome.resumed_frames,
        "width": cfg.out_w,
        "height": cfg.out_h,
        "format": "png+wav",
        "path": dir.to_string_lossy(),
        "audioPath": audio_str,
        "fallback": true,
        "ffmpegCommand": ffmpeg_cmd,
        "notice": "FFmpeg was not found. Exported PNG Sequence + WAV instead.",
    }))
}

#[cfg(not(target_arch = "wasm32"))]
fn mix_temp_wav(cfg: &PlayblastJobConfig, fps: (u32, u32), ctx: &JobCtx) -> Result<Option<tempfile::NamedTempFile>> {
    if !cfg.include_audio {
        return Ok(None);
    }
    let Some(audio) = cfg.base.audio.as_ref() else {
        return Ok(None);
    };
    let tmp = tempfile::Builder::new()
        .prefix("pc-playblast-")
        .suffix(".wav")
        .tempfile()
        .map_err(|e| EngineError::Other(format!("create temp WAV: {e}")))?;
    let has_audio = audio_mix::write_mixed_wav_to_path(audio, cfg.from, cfg.to, fps.0, fps.1, tmp.path(), ctx)?;
    Ok(if has_audio { Some(tmp) } else { None })
}

#[cfg(not(target_arch = "wasm32"))]
fn export_playblast_video_or_fallback(
    cfg: &PlayblastJobConfig,
    precomputed_chunks: Option<&PrecomputedChunks>,
    seq_stamps: &[u64],
    ctx: &JobCtx,
) -> Result<Value> {
    let count = cfg.to - cfg.from + 1;
    let fps = rational_fps(cfg.fps);
    let Some(ffmpeg_exe) = resolve_ffmpeg_path(&cfg.configured_ffmpeg) else {
        return export_playblast_video_fallback_png(cfg, fps, seq_stamps, ctx);
    };

    ctx.check()?;
    let mut enc = if let Some(alpha_codec) = cfg.fmt.alpha_codec() {
        ActiveEncoderState {
            stream_format: VideoStreamFormat::AlphaRgba(alpha_codec),
            fallback: false,
            note: None,
        }
    } else {
        let selection = ffmpeg::native::select_video_encoder(&ffmpeg_exe, cfg.encoder, cfg.out_w, cfg.out_h);
        ActiveEncoderState {
            stream_format: VideoStreamFormat::H264Nv12(selection.encoder),
            fallback: selection.fallback,
            note: selection.note,
        }
    };
    ctx.check()?;

    let temp_wav = mix_temp_wav(cfg, fps, ctx)?;
    let wav_path = temp_wav.as_ref().map(|t| t.path());

    let (unique_rendered, chunk_stats) = if let Some(chunks) = precomputed_chunks {
        let chunk_dir = chunk_dir_for_output(Path::new(&cfg.path));
        let ec = ChunkedExportCtx { cfg, ffmpeg_exe: &ffmpeg_exe, wav_path, fps, chunks, chunk_dir: &chunk_dir };
        let outcome = export_playblast_video_chunked(&ec, &mut enc, ctx)?;
        (outcome.unique_rendered, Some((outcome.resumed_chunks, outcome.total_chunks)))
    } else {
        let unique = export_playblast_video_single(cfg, &ffmpeg_exe, wav_path, fps, &mut enc, ctx)?;
        (unique, None)
    };
    drop(temp_wav);
    ctx.progress(1.0, "Export complete");

    let mut out = json!({
        "frames": count,
        "uniqueRendered": unique_rendered,
        "width": cfg.out_w,
        "height": cfg.out_h,
        "format": cfg.fmt.ext(),
        "path": cfg.path,
        "fallback": false,
        "audioIncluded": cfg.include_audio && cfg.base.audio.is_some(),
        "ffmpegPath": ffmpeg_exe.to_string_lossy(),
        "encoderUsed": stream_format_codec_name(enc.stream_format),
        "encoderFallback": enc.fallback,
    });
    if let Some(note) = enc.note.filter(|s| !s.is_empty()) {
        out["encoderNote"] = Value::String(note);
    }
    if let Some((resumed_chunks, total_chunks)) = chunk_stats {
        out["chunked"] = Value::Bool(true);
        out["resumedChunks"] = json!(resumed_chunks);
        out["totalChunks"] = json!(total_chunks);
    }
    Ok(out)
}

fn execute_playblast(mut cfg: PlayblastJobConfig, ctx: &JobCtx) -> Result<Value> {
    ctx.check()?;
    let count = cfg.to - cfg.from + 1;
    // Precompute chunk stamps before `flatten_static_spans_for_export` allocates fresh layer IDs
    // so repeated exports of an unmodified scene produce deterministic, resumable chunk stamps.
    #[cfg(not(target_arch = "wasm32"))]
    let precomputed_chunks = if cfg.fmt.is_video()
        && let Some(chunk_size) = resolve_export_chunk_size(cfg.chunk_size, count)
    {
        let ranges = compute_chunk_ranges(cfg.from, cfg.to, chunk_size);
        let stamps = compute_all_chunk_stamps(&cfg.base, &ranges, cfg.use_camera);
        Some(PrecomputedChunks { chunk_size, ranges, stamps })
    } else {
        None
    };
    #[cfg(not(target_arch = "wasm32"))]
    let precomputed_seq_stamps = if matches!(cfg.fmt, PlayblastFormat::Png | PlayblastFormat::Jpg | PlayblastFormat::Webp)
        || (cfg.fmt.is_video() && resolve_ffmpeg_path(&cfg.configured_ffmpeg).is_none())
    {
        compute_all_sequence_stamps(&cfg.base, cfg.from, cfg.to, cfg.use_camera)
    } else {
        Vec::new()
    };

    #[cfg(not(target_arch = "wasm32"))]
    if let Some(pool) = playblast_pool() {
        pool.install(|| flatten_static_spans_for_export(&mut cfg.base));
    } else {
        flatten_static_spans_for_export(&mut cfg.base);
    }
    #[cfg(target_arch = "wasm32")]
    flatten_static_spans_for_export(&mut cfg.base);

    if cfg.fmt == PlayblastFormat::SpriteSheet {
        return sprite_sheet::export_playblast_sprite_sheet(&cfg, ctx);
    }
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
            return export_playblast_video_or_fallback(&cfg, precomputed_chunks.as_ref(), &precomputed_seq_stamps, ctx);
        }
        #[cfg(target_arch = "wasm32")]
        {
            return Err(EngineError::Other("video playblast muxing requires desktop PhotoCraft; export GIF or PNG Sequence on web".into()));
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    let (unique_rendered, resumed_frames, audio_path) = {
        let outcome = export_playblast_sequence_streaming(
            &cfg,
            Path::new(&cfg.path),
            cfg.fmt,
            cfg.include_audio && cfg.fmt == PlayblastFormat::Png,
            &precomputed_seq_stamps,
            ctx,
        )?;
        (outcome.unique_rendered, outcome.resumed_frames, outcome.audio_path)
    };
    #[cfg(target_arch = "wasm32")]
    let (unique_rendered, resumed_frames, audio_path) = {
        let (u, a) = export_playblast_sequence_inline(&cfg, Path::new(&cfg.path), cfg.fmt, ctx)?;
        (u, 0usize, a)
    };

    Ok(json!({
        "frames": count,
        "uniqueRendered": unique_rendered,
        "resumedFrames": resumed_frames,
        "width": cfg.out_w,
        "height": cfg.out_h,
        "format": cfg.fmt.ext(),
        "path": cfg.path,
        "audioPath": audio_path.map(|p| p.to_string_lossy().into_owned()),
        "fallback": false,
    }))
}

fn burn_in_param(cmd: &str, p: &Value) -> Result<BurnInConfig> {
    let Some(v) = p.get("burnIn").filter(|v| !v.is_null()) else {
        return Ok(BurnInConfig::default());
    };
    if !v.is_object() {
        return Err(bad(cmd, "`burnIn` must be a JSON object"));
    }
    let parsed: BurnInConfig =
        serde_json::from_value(v.clone()).map_err(|e| bad(cmd, format!("invalid `burnIn` config: {e}")))?;
    Ok(parsed.sanitized())
}

fn sprite_sheet_param(cmd: &str, p: &Value) -> Result<SpriteSheetConfig> {
    let Some(v) = p.get("spriteSheet").filter(|v| !v.is_null()) else {
        return Ok(SpriteSheetConfig::default());
    };
    if !v.is_object() {
        return Err(bad(cmd, "`spriteSheet` must be a JSON object"));
    }
    let parsed: SpriteSheetConfig =
        serde_json::from_value(v.clone()).map_err(|e| bad(cmd, format!("invalid `spriteSheet` config: {e}")))?;
    Ok(parsed.sanitized())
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
    let encoder = encoder_param(CMD, p)?;
    let chunk_size = chunk_size_param(CMD, p)?;
    let fresh = bool_param(CMD, p, "fresh", false)?;
    let use_camera = bool_param(CMD, p, "useCamera", true)?;
    let default_transparent = fmt.is_alpha_video() || fmt == PlayblastFormat::SpriteSheet;
    let transparent_bg = bool_param(CMD, p, "transparentBackground", default_transparent)?;
    let include_audio = bool_param(CMD, p, "includeAudio", fmt.is_video())?;
    let configured_ffmpeg = opt_string_param(CMD, p, "ffmpegPath")?.unwrap_or_else(|| s.prefs().export.ffmpeg_path.clone());
    let mut burn_in = burn_in_param(CMD, p)?;
    if fmt == PlayblastFormat::SpriteSheet {
        burn_in.enabled = false;
    }
    let sprite_sheet = sprite_sheet_param(CMD, p)?;

    let st = s.active().ok_or(EngineError::NoDocument)?;
    let mut base = crate::video_cmds::snapshot_for_write(&st.doc);
    if transparent_bg && !fmt.is_h264_video() {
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

    let (content_w, content_h) = playblast_output_dimensions(&base, from, use_camera, quality, fmt.is_video());
    let (out_w, out_h) = if fmt == PlayblastFormat::SpriteSheet {
        (content_w, content_h)
    } else {
        burn_in::burn_in_output_dimensions(content_w, content_h, &burn_in, fmt.is_video())
    };
    let fps = base.timeline.as_ref().map(|t| t.fps).filter(|f| f.is_finite() && *f > 0.0).unwrap_or(12.0);
    let cfg = PlayblastJobConfig {
        base,
        path,
        fmt,
        quality,
        video_preset,
        encoder,
        from,
        to,
        content_w,
        content_h,
        out_w,
        out_h,
        fps,
        use_camera,
        transparent_bg,
        include_audio,
        configured_ffmpeg,
        chunk_size,
        fresh,
        burn_in,
        burn_in_date: burn_in::today_date_string(),
        sprite_sheet,
    };

    crate::jobs::run(s, "Export Playblast", true, move |ctx| execute_playblast(cfg, ctx), |_s, val| Ok(val))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![CommandSpec {
        id: "file.export.playblast",
        label: "Export Playblast…",
        menu: &[],
        shortcut: None,
        params: r#"{path, format?:"mp4"|"mov"|"mov_prores4444"|"webm_vp9"|"gif"|"png"|"jpg"|"webp"|"spritesheet", quality?:"draft720p"|"1080p"|"full", videoPreset?:"fast"|"balanced"|"high", encoder?:"auto"|"cpu"|"nvenc"|"amf"|"qsv"|"mf"|"videotoolbox", from?:0, to?:end, scale?:1.0, useCamera?:true, transparentBackground?:bool, includeAudio?:bool, ffmpegPath?:string, chunkSize?:number, fresh?:false, burnIn?:BurnInConfig, spriteSheet?:SpriteSheetConfig} → {frames, uniqueRendered, width, height, format, path, jsonPath?, fallback, encoderUsed?, encoderFallback?, encoderNote?, chunked?, resumedChunks?, totalChunks?, resumedFrames?}"#,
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
            encoder: VideoEncoderChoice::Auto,
            from: 0,
            to: 4,
            content_w: 16,
            content_h: 16,
            out_w: 16,
            out_h: 16,
            fps: 24.0,
            use_camera: false,
            transparent_bg: false,
            include_audio: false,
            configured_ffmpeg: String::new(),
            chunk_size: None,
            fresh: false,
            burn_in: BurnInConfig::default(),
            burn_in_date: String::new(),
            sprite_sheet: SpriteSheetConfig::default(),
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

    #[test]
    fn buffer_to_rgb24_matches_reference_for_transparent_semitransparent_and_opaque() {
        let mut buf = photocraft_compose::Buffer::transparent(Rect::from_size(Size::new(4, 2)));
        buf.px = vec![
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 1.0],
            [0.2, 0.6, 0.9, 0.5],
            [0.75, 0.25, 0.1, 0.25],
            [0.0, 1.0, 0.0, 0.75],
            [1.0, 1.0, 1.0, 1.0],
            [0.33, 0.66, 0.99, 0.0],
            [0.125, 0.875, 0.5, 0.9],
        ];
        let ref_rgba = buf.over_background([1.0, 1.0, 1.0]).to_rgba8();
        let mut ref_rgb = Vec::with_capacity(ref_rgba.pixels.len() / 4 * 3);
        for &[r, g, b, _] in ref_rgba.pixels.as_chunks::<4>().0 {
            ref_rgb.extend_from_slice(&[r, g, b]);
        }
        assert_eq!(buffer_to_rgb24(&buf), ref_rgb);
        assert_eq!(buffer_to_rgba8_over_white(&buf), ref_rgba.pixels);
    }

    #[test]
    fn frame_dedupe_cache_reuses_non_adjacent_cycle() {
        let mut cache: FrameDedupeCache<u32> = FrameDedupeCache::new(4, 1024);
        let sequence = [101u64, 202, 101, 202];
        let mut unique = 0usize;
        for &stamp in &sequence {
            if cache.get(stamp).is_none() {
                unique += 1;
                cache.insert(stamp, stamp as u32, 64);
            }
        }
        assert_eq!(unique, 2, "A, B, A, B must reuse non-adjacent entries");

        // End-to-end verification on playblast export with A, B, A, B cel cycle.
        let dir = tempfile::tempdir().expect("tempdir");
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 16, "height": 16})).unwrap();
        s.execute("timeline.create", json!({"duration": 4, "fps": 12.0})).unwrap();
        s.execute("layer.videoLayers.newBlankVideoLayer", json!({})).unwrap();
        s.edit("setup ABAB cycle", |doc, _| {
            let fmt = photocraft_color::PixelFormat::RGBA8;
            let layer = doc.layers.last_mut().expect("video layer");
            let v = layer.video.as_mut().expect("video data");
            let mut cel_a = photocraft_doc::Cel::blank(fmt);
            cel_a.surface.fill_rect(Rect::from_xywh(0, 0, 8, 8), &[1.0, 0.0, 0.0, 1.0]);
            let mut cel_b = photocraft_doc::Cel::blank(fmt);
            cel_b.surface.fill_rect(Rect::from_xywh(8, 8, 8, 8), &[0.0, 0.0, 1.0, 1.0]);
            let id_a = v.push_cel(cel_a);
            let id_b = v.push_cel(cel_b);
            v.exposure = vec![id_a, id_b, id_a, id_b];
            v.touch();
            crate::video_cmds::sync(doc);
            Ok(())
        })
        .unwrap();

        let seq_dir = dir.path().join("abab_png");
        let r = s
            .execute(
                "file.export.playblast",
                json!({"path": seq_dir.to_string_lossy(), "format": "png", "from": 0, "to": 3}),
            )
            .expect("abab png playblast");
        assert_eq!(r["frames"], 4);
        assert_eq!(r["uniqueRendered"], 2);

        let gif_path = dir.path().join("abab.gif");
        let r_gif = s
            .execute(
                "file.export.playblast",
                json!({"path": gif_path.to_string_lossy(), "format": "gif", "from": 0, "to": 3}),
            )
            .expect("abab gif playblast");
        assert_eq!(r_gif["frames"], 4);
        assert_eq!(r_gif["uniqueRendered"], 2);
    }

    #[test]
    fn export_linked_divisor_adapts_to_720p_and_camera_zoom() {
        let mut doc = Document::new("4k-cam", Size::new(3840, 2160), photocraft_color::ColorMode::Rgb, photocraft_color::SampleType::U8);
        doc.timeline = Some(photocraft_doc::Timeline::new(10, 24.0));
        let mut cam = photocraft_doc::CameraTrack::default();
        cam.set_key(photocraft_doc::CameraKey { frame: 0, zoom: 1.0, ..Default::default() });
        cam.set_key(photocraft_doc::CameraKey { frame: 5, zoom: 2.5, ..Default::default() });
        doc.cameras = Some(photocraft_doc::CameraRig::from_single(cam));

        // 720p from 4K without zoom (effective_scale = 0.333 <= 0.55) -> div = 2.
        assert_eq!(export_linked_divisor(&doc, 0, 1280, 720, false), 2);
        assert_eq!(export_linked_divisor(&doc, 0, 1280, 720, true), 2);

        // 720p from 4K with 2.5x camera zoom (effective_scale = 0.833 > 0.55) -> div = 1.
        assert_eq!(export_linked_divisor(&doc, 5, 1280, 720, true), 1);
        // With camera disabled, zoom is ignored -> div = 2.
        assert_eq!(export_linked_divisor(&doc, 5, 1280, 720, false), 2);

        // Quarter scale (effective_scale = 0.25 <= 0.28) -> div = 4.
        assert_eq!(export_linked_divisor(&doc, 0, 960, 540, false), 4);

        // high_quality rule: High video or Full non-video when div == 1; Fast/Balanced video stay fast.
        assert!(!export_linked_high_quality(1, PlayblastFormat::Mp4, PlayblastQuality::Full, PlayblastVideoPreset::Fast));
        assert!(!export_linked_high_quality(1, PlayblastFormat::Mp4, PlayblastQuality::Full, PlayblastVideoPreset::Balanced));
        assert!(export_linked_high_quality(1, PlayblastFormat::Mp4, PlayblastQuality::Full, PlayblastVideoPreset::High));
        assert!(!export_linked_high_quality(2, PlayblastFormat::Mp4, PlayblastQuality::Draft720p, PlayblastVideoPreset::High));
        assert!(export_linked_high_quality(1, PlayblastFormat::Png, PlayblastQuality::Full, PlayblastVideoPreset::Balanced));
        assert!(!export_linked_high_quality(1, PlayblastFormat::Png, PlayblastQuality::Draft720p, PlayblastVideoPreset::Balanced));
    }

    #[test]
    fn frame_dedupe_cache_survives_in_batch_lru_eviction() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 8, "height": 8})).unwrap();
        s.execute("timeline.create", json!({"duration": 5, "fps": 12.0})).unwrap();
        s.execute("layer.videoLayers.newBlankVideoLayer", json!({})).unwrap();
        s.edit("setup S0, S1, S0, S2, S3 cels", |doc, _| {
            let fmt = photocraft_color::PixelFormat::RGBA8;
            let layer = doc.layers.last_mut().expect("video layer");
            let v = layer.video.as_mut().expect("video data");
            let mut ids = Vec::new();
            for i in 0..4u8 {
                let mut cel = photocraft_doc::Cel::blank(fmt);
                let c = f32::from(i + 1) * 0.2;
                cel.surface.fill_rect(Rect::from_xywh(i32::from(i), 0, 2, 2), &[c, 0.1, 0.2, 1.0]);
                ids.push(v.push_cel(cel));
            }
            v.exposure = vec![ids[0], ids[1], ids[0], ids[2], ids[3]];
            v.touch();
            crate::video_cmds::sync(doc);
            Ok(())
        })
        .unwrap();
        let doc = &s.active().unwrap().doc;
        let s0 = doc.content_stamp(0);
        let s1 = doc.content_stamp(1);
        let s2 = doc.content_stamp(3);
        let s3 = doc.content_stamp(4);
        assert_eq!(doc.content_stamp(2), s0);
        assert_ne!(s0, s1);
        assert_ne!(s0, s2);
        assert_ne!(s0, s3);
        assert_ne!(s2, s3);

        // Capacity-2 cache initially holds [S0, S1].
        let mut cache: FrameDedupeCache<Arc<Vec<u8>>> = FrameDedupeCache::new(2, 1024);
        let v0 = Arc::new(vec![10u8; 4]);
        let v1 = Arc::new(vec![11u8; 4]);
        cache.insert(s0, Arc::clone(&v0), 4);
        cache.insert(s1, Arc::clone(&v1), 4);

        // Batch frames 2..=4 have stamps [S0, S2, S3].
        let BatchFramePlan { batch_stamps, unique_misses } = collect_batch_stamps(doc, 2, 4, &mut cache);
        assert_eq!(unique_misses, vec![(3, s2), (4, s3)]);

        // Inserting S2 and S3 evicts both S1 and S0 from the capacity-2 cache.
        let v2 = Arc::new(vec![12u8; 4]);
        let v3 = Arc::new(vec![13u8; 4]);
        let produced = vec![(s2, Arc::clone(&v2)), (s3, Arc::clone(&v3))];
        for (stamp, payload) in &produced {
            cache.insert(*stamp, Arc::clone(payload), payload.len());
        }
        assert!(cache.get(s0).is_none(), "S0 must have been evicted by S2 and S3");

        // All 3 frames in the batch must still resolve cleanly without any cache miss error.
        let mut out = Vec::new();
        for (_, stamp, cached) in batch_stamps {
            out.push(resolve_batch_payload(stamp, cached, &mut cache, &produced).expect("no cache miss"));
        }
        assert_eq!(out, vec![v0, v2, v3]);
    }

    #[test]
    fn encoder_param_accepts_valid_and_rejects_hostile() {
        assert_eq!(encoder_param("t", &json!({})).unwrap(), VideoEncoderChoice::Auto);
        assert_eq!(encoder_param("t", &json!({"encoder": null})).unwrap(), VideoEncoderChoice::Auto);
        assert_eq!(encoder_param("t", &json!({"encoder": "auto"})).unwrap(), VideoEncoderChoice::Auto);
        assert_eq!(encoder_param("t", &json!({"encoder": "cpu"})).unwrap(), VideoEncoderChoice::Cpu);
        assert_eq!(encoder_param("t", &json!({"encoder": "nvenc"})).unwrap(), VideoEncoderChoice::Nvenc);
        assert_eq!(encoder_param("t", &json!({"encoder": "AMF"})).unwrap(), VideoEncoderChoice::Amf);
        assert_eq!(encoder_param("t", &json!({"encoder": "Qsv"})).unwrap(), VideoEncoderChoice::Qsv);
        assert_eq!(encoder_param("t", &json!({"encoder": "mf"})).unwrap(), VideoEncoderChoice::MediaFoundation);
        assert_eq!(encoder_param("t", &json!({"encoder": "MediaFoundation"})).unwrap(), VideoEncoderChoice::MediaFoundation);
        assert_eq!(encoder_param("t", &json!({"encoder": "videotoolbox"})).unwrap(), VideoEncoderChoice::VideoToolbox);
        assert_eq!(encoder_param("t", &json!({"encoder": "VT"})).unwrap(), VideoEncoderChoice::VideoToolbox);

        assert!(matches!(encoder_param("t", &json!({"encoder": "vaapi"})), Err(EngineError::BadParams { .. })));
        assert!(matches!(encoder_param("t", &json!({"encoder": ""})), Err(EngineError::BadParams { .. })));
        assert!(matches!(encoder_param("t", &json!({"encoder": 42})), Err(EngineError::BadParams { .. })));
        assert!(matches!(encoder_param("t", &json!({"encoder": true})), Err(EngineError::BadParams { .. })));
        assert!(matches!(encoder_param("t", &json!({"encoder": "h264_nvenc"})), Err(EngineError::BadParams { .. })));

        // Out-of-range / NaN alpha pixels stay safe in over_white_rgb_u8.
        assert_eq!(over_white_rgb_u8([0.5, 0.5, 0.5, f32::NAN]), [255, 255, 255]);
        assert_eq!(over_white_rgb_u8([0.0, 0.0, 0.0, 2.0]), [0, 0, 0]);
        assert_eq!(over_white_rgb_u8([0.0, 0.0, 0.0, -1.0]), [255, 255, 255]);
    }

    #[test]
    fn buffer_to_nv12_matches_bt709_limited_range_and_exact_size() {
        // 10x2 buffer = five 2x2 uniform blocks: Black, White, Transparent, Pure Red, Pure Blue.
        let w = 10u32;
        let h = 2u32;
        let blocks: [[f32; 4]; 5] = [
            [0.0, 0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0, 1.0],
            [0.2, 0.4, 0.8, 0.0],
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
        ];
        let mut buf = photocraft_compose::Buffer::transparent(Rect::from_size(Size::new(w, h)));
        for y in 0..2usize {
            for (bi, &px) in blocks.iter().enumerate() {
                buf.px[y * (w as usize) + bi * 2] = px;
                buf.px[y * (w as usize) + bi * 2 + 1] = px;
            }
        }

        let nv12 = buffer_to_nv12(&buf, w, h);
        let y_len = (w as usize) * (h as usize);
        let uv_len = (w as usize / 2) * (h as usize / 2) * 2;
        assert_eq!(nv12.len(), y_len + uv_len);
        assert_eq!(nv12.len(), (w as usize) * (h as usize) * 3 / 2);

        let y_plane = &nv12[..y_len];
        let uv_plane = &nv12[y_len..];

        // Expected (Y, U, V) in BT.709 limited range:
        let expected: [(u8, u8, u8); 5] = [
            (16, 128, 128),  // Black
            (235, 128, 128), // White
            (235, 128, 128), // Transparent over white
            (63, 102, 240),  // Pure red
            (32, 240, 118),  // Pure blue
        ];
        for (bi, &(ey, eu, ev)) in expected.iter().enumerate() {
            for row in 0..2usize {
                assert_eq!(y_plane[row * (w as usize) + bi * 2], ey);
                assert_eq!(y_plane[row * (w as usize) + bi * 2 + 1], ey);
            }
            assert_eq!(uv_plane[bi * 2], eu);
            assert_eq!(uv_plane[bi * 2 + 1], ev);
        }
    }

    #[test]
    fn flatten_static_spans_preserves_pixels_and_respects_adjustments_and_clipping() {
        use photocraft_color::{ColorMode, PixelFormat, SampleType};
        use photocraft_doc::{Adjustment, BlendMode, Layer, LayerContent, Surface, VideoData};

        let size = Size::new(16, 16);
        let fmt = PixelFormat::RGBA8;

        // (a) 3 static background layers beneath a video layer collapse to 1 static bg + 1 video,
        // producing bit-exact composited pixels.
        let mut doc = Document::new("static-bg", size, ColorMode::Rgb, SampleType::U8);
        doc.layers.clear();
        let mut bg1 = Layer::raster("bg1", fmt);
        bg1.surface_mut().unwrap().fill_rect(Rect::from_xywh(0, 0, 16, 16), &[0.9, 0.85, 0.8, 1.0]);
        let mut bg2 = Layer::raster("bg2", fmt);
        bg2.surface_mut().unwrap().fill_rect(Rect::from_xywh(2, 2, 12, 12), &[0.2, 0.5, 0.8, 0.6]);
        let mut bg3 = Layer::raster("bg3", fmt);
        bg3.blend = BlendMode::Multiply;
        bg3.surface_mut().unwrap().fill_rect(Rect::from_xywh(4, 4, 8, 8), &[0.8, 0.4, 0.6, 1.0]);

        let mut vid_surf = Surface::new(fmt);
        vid_surf.fill_rect(Rect::from_xywh(6, 6, 4, 4), &[1.0, 0.1, 0.1, 1.0]);
        let mut vid = Layer::raster("anim", fmt);
        vid.content = LayerContent::Raster(vid_surf.clone());
        vid.video = Some(VideoData::new(vec![vid_surf], 24.0));
        doc.layers = vec![bg1, bg2, bg3, vid];

        let bounds = Rect::from_size(size);
        let before_px = photocraft_compose::render(&doc, bounds).to_rgba8().pixels;
        let mut flattened = doc.clone();
        flatten_static_spans_for_export(&mut flattened);
        assert_eq!(flattened.layers.len(), 2, "3 static bg layers must collapse into 1 + video layer");
        let after_px = photocraft_compose::render(&flattened, bounds).to_rgba8().pixels;
        assert_eq!(before_px, after_px, "pre-flattened bottom span must preserve pixels exactly");

        // (b) Adjustment and BlendMode::Multiply above a video layer must NOT be merged.
        let mut doc_upper = doc.clone();
        doc_upper.layers.drain(0..2); // leave 1 static bg + 1 video so bottom does not flatten
        let adj = Layer::new("invert", LayerContent::Adjustment(Adjustment::Invert));
        let mut mul = Layer::raster("mul", fmt);
        mul.blend = BlendMode::Multiply;
        mul.surface_mut().unwrap().fill_rect(Rect::from_xywh(0, 0, 16, 16), &[0.5, 0.7, 0.9, 1.0]);
        let mut norm = Layer::raster("norm", fmt);
        norm.surface_mut().unwrap().fill_rect(Rect::from_xywh(0, 0, 4, 4), &[0.1, 0.9, 0.2, 1.0]);
        doc_upper.layers.push(adj);
        doc_upper.layers.push(mul);
        doc_upper.layers.push(norm);
        let before_upper = photocraft_compose::render(&doc_upper, bounds).to_rgba8().pixels;
        let count_before = doc_upper.layers.len();
        flatten_static_spans_for_export(&mut doc_upper);
        assert_eq!(doc_upper.layers.len(), count_before, "Adjustment and Multiply above video must not merge");
        assert_eq!(before_upper, photocraft_compose::render(&doc_upper, bounds).to_rgba8().pixels);

        // (c) A layer with clipped = true attached to a video base must stay attached to its base.
        let mut doc_clip = Document::new("clip", size, ColorMode::Rgb, SampleType::U8);
        doc_clip.layers.clear();
        let mut vid_surf2 = Surface::new(fmt);
        vid_surf2.fill_rect(Rect::from_xywh(2, 2, 10, 10), &[0.3, 0.6, 0.9, 1.0]);
        let mut vid_base = Layer::raster("vid_base", fmt);
        vid_base.content = LayerContent::Raster(vid_surf2.clone());
        vid_base.video = Some(VideoData::new(vec![vid_surf2], 24.0));
        let mut clipped_top = Layer::raster("clipped_shade", fmt);
        clipped_top.clipped = true;
        clipped_top.surface_mut().unwrap().fill_rect(Rect::from_xywh(0, 0, 16, 16), &[0.9, 0.2, 0.2, 0.5]);
        let mut fg_static = Layer::raster("fg_static", fmt);
        fg_static.surface_mut().unwrap().fill_rect(Rect::from_xywh(12, 12, 4, 4), &[0.2, 0.8, 0.3, 1.0]);
        doc_clip.layers = vec![vid_base, clipped_top, fg_static];

        let before_clip = photocraft_compose::render(&doc_clip, bounds).to_rgba8().pixels;
        flatten_static_spans_for_export(&mut doc_clip);
        assert_eq!(doc_clip.layers.len(), 3, "clipped layer must not detach from video base or merge with fg");
        assert!(doc_clip.layers[1].clipped, "clipped flag must remain intact");
        assert_eq!(before_clip, photocraft_compose::render(&doc_clip, bounds).to_rgba8().pixels);
    }

    #[test]
    fn fast_rgba8_composite_matches_cpu_compositor_within_1_lsb() {
        use photocraft_color::{ColorMode, PixelFormat, SampleType};
        use photocraft_doc::Layer;

        let size = Size::new(16, 12);
        let fmt = PixelFormat::RGBA8;
        let mut doc = Document::new("fast-rgba8", size, ColorMode::Rgb, SampleType::U8);
        doc.layers.clear();

        let mut bg = Layer::raster("bg", fmt);
        bg.surface_mut().unwrap().fill_rect(Rect::from_size(size), &[0.92, 0.88, 0.80, 1.0]);

        let mut semi = Layer::raster("semi", fmt);
        semi.opacity = 0.65;
        semi.fill_opacity = 0.8;
        semi.surface_mut().unwrap().fill_rect(Rect::from_xywh(2, 1, 12, 9), &[0.15, 0.55, 0.85, 0.75]);

        let mut grad = Layer::raster("grad", fmt);
        grad.opacity = 0.9;
        {
            let surf = grad.surface_mut().unwrap();
            for y in 0..12i32 {
                for x in 0..16i32 {
                    let r = x as f32 / 15.0;
                    let g = y as f32 / 11.0;
                    let b = ((x + y) as f32) / 26.0;
                    let a = ((x * 13 + y * 7) % 256) as f32 / 255.0;
                    surf.write_pixel(x, y, &[r, g, b, a]);
                }
            }
        }
        doc.layers = vec![bg, semi, grad];

        let opts = FrameRenderOpts {
            out_w: size.width,
            out_h: size.height,
            use_camera: false,
            resample: CameraResampleQuality::Bicubic,
            fmt: PlayblastFormat::Png,
            quality: PlayblastQuality::Full,
            video_preset: PlayblastVideoPreset::High,
        };
        assert!(is_fast_rgba8_eligible(&doc, opts));

        #[cfg(not(target_arch = "wasm32"))]
        let fast = try_composite_fast_rgba8(&doc, 0, opts, true, None).expect("fast composite");
        #[cfg(target_arch = "wasm32")]
        let fast = try_composite_fast_rgba8(&doc, 0, opts, true).expect("fast composite");

        let ref_px = photocraft_compose::render(&doc, Rect::from_size(size)).to_rgba8().pixels;
        assert_eq!(fast.len(), ref_px.len());
        for (i, (&f, &r)) in fast.iter().zip(&ref_px).enumerate() {
            assert!(f.abs_diff(r) <= 1, "opaque canvas mismatch at byte {i}: fast={f} ref={r}");
        }

        // Transparent canvas (semi-transparent over semi-transparent over transparent) must also match within 1 LSB.
        doc.layers.remove(0);
        #[cfg(not(target_arch = "wasm32"))]
        let fast_t = try_composite_fast_rgba8(&doc, 0, opts, false, None).expect("transparent fast composite");
        #[cfg(target_arch = "wasm32")]
        let fast_t = try_composite_fast_rgba8(&doc, 0, opts, false).expect("transparent fast composite");
        let ref_t = photocraft_compose::render(&doc, Rect::from_size(size)).to_rgba8().pixels;
        assert_eq!(fast_t.len(), ref_t.len());
        for (i, (&f, &r)) in fast_t.iter().zip(&ref_t).enumerate() {
            assert!(f.abs_diff(r) <= 1, "transparent canvas mismatch at byte {i}: fast={f} ref={r}");
        }

        // Odd canvas dimensions padded by +1 via even_dimension must edge-replicate identically.
        let mut odd_doc = Document::new("odd", Size::new(17, 15), ColorMode::Rgb, SampleType::U8);
        odd_doc.layers.clear();
        let mut odd_layer = Layer::raster("l", fmt);
        odd_layer.surface_mut().unwrap().fill_rect(Rect::from_xywh(0, 0, 17, 15), &[0.4, 0.7, 0.2, 1.0]);
        odd_doc.layers.push(odd_layer);
        let odd_opts = FrameRenderOpts { out_w: 18, out_h: 16, ..opts };
        assert!(is_fast_rgba8_eligible(&odd_doc, odd_opts));
        #[cfg(not(target_arch = "wasm32"))]
        let odd_fast = try_composite_fast_rgba8(&odd_doc, 0, odd_opts, true, None).expect("odd fast composite");
        #[cfg(target_arch = "wasm32")]
        let odd_fast = try_composite_fast_rgba8(&odd_doc, 0, odd_opts, true).expect("odd fast composite");
        let odd_ref = fit_buffer_to_dimensions(photocraft_compose::render(&odd_doc, Rect::from_size(odd_doc.size)), 18, 16)
            .to_rgba8()
            .pixels;
        assert_eq!(odd_fast.len(), odd_ref.len());
        for (i, (&f, &r)) in odd_fast.iter().zip(&odd_ref).enumerate() {
            assert!(f.abs_diff(r) <= 1, "odd edge-replicate mismatch at byte {i}: fast={f} ref={r}");
        }
    }

    #[test]
    fn fast_rgba8_eligibility_rejects_multiply_masks_and_effects() {
        use photocraft_color::{Color, ColorMode, PixelFormat, SampleType};
        use photocraft_doc::{BlendMode, Effect, FxCommon, Layer, LayerMask, LinkedSequence, VideoData};

        let size = Size::new(32, 24);
        let base_doc = || {
            let mut d = Document::new("elig", size, ColorMode::Rgb, SampleType::U8);
            d.layers.clear();
            d.layers.push(Layer::raster("base", PixelFormat::RGBA8));
            d
        };
        let opts = FrameRenderOpts {
            out_w: size.width,
            out_h: size.height,
            use_camera: true,
            resample: CameraResampleQuality::Bicubic,
            fmt: PlayblastFormat::Mp4,
            quality: PlayblastQuality::Full,
            video_preset: PlayblastVideoPreset::Balanced,
        };

        assert!(is_fast_rgba8_eligible(&base_doc(), opts));

        // Reject BlendMode::Multiply.
        let mut mul_doc = base_doc();
        mul_doc.layers[0].blend = BlendMode::Multiply;
        assert!(!is_fast_rgba8_eligible(&mul_doc, opts));

        // Reject LayerMask.
        let mut mask_doc = base_doc();
        mask_doc.layers[0].mask = Some(LayerMask::reveal_all());
        assert!(!is_fast_rgba8_eligible(&mask_doc, opts));

        // Reject enabled Layer Effect, but allow when effects.enabled == false.
        let mut fx_doc = base_doc();
        fx_doc.layers[0].effects.enabled = true;
        fx_doc.layers[0].effects.items.push(Effect::ColorOverlay {
            common: FxCommon::new(BlendMode::Normal, 1.0),
            color: Color::BLACK,
        });
        assert!(!is_fast_rgba8_eligible(&fx_doc, opts));
        fx_doc.layers[0].effects.enabled = false;
        assert!(is_fast_rgba8_eligible(&fx_doc, opts));

        // Reject clipped layers and non-pure-translation linked sequences.
        let mut clip_doc = base_doc();
        clip_doc.layers[0].clipped = true;
        assert!(!is_fast_rgba8_eligible(&clip_doc, opts));

        let mut rot_linked = base_doc();
        let mut vid = VideoData::new(vec![photocraft_raster::Surface::new(PixelFormat::RGBA8)], 24.0);
        vid.linked = Some(Arc::new(LinkedSequence {
            transform: [0.0, 1.0, -1.0, 0.0, 0.0, 0.0],
            ..Default::default()
        }));
        rot_linked.layers[0].video = Some(vid);
        assert!(!is_fast_rgba8_eligible(&rot_linked, opts));

        // Reject downscaled output and non-trivial camera.
        let scaled_opts = FrameRenderOpts { out_w: 16, out_h: 12, ..opts };
        assert!(!is_fast_rgba8_eligible(&base_doc(), scaled_opts));

        let mut cam_doc = base_doc();
        let mut cam = photocraft_doc::CameraTrack::default();
        cam.set_key(photocraft_doc::CameraKey { frame: 0, zoom: 1.5, ..Default::default() });
        cam_doc.cameras = Some(photocraft_doc::CameraRig::from_single(cam));
        assert!(!is_fast_rgba8_eligible(&cam_doc, opts));
        assert!(is_fast_rgba8_eligible(&cam_doc, FrameRenderOpts { use_camera: false, ..opts }));
    }

    #[test]
    fn rgba8_to_nv12_matches_buffer_to_nv12_for_primary_colors() {
        let colors: [[u8; 4]; 10] = [
            [0, 0, 0, 255],       // Black
            [255, 255, 255, 255], // White
            [255, 0, 0, 255],     // Red
            [0, 255, 0, 255],     // Green
            [0, 0, 255, 255],     // Blue
            [255, 255, 0, 255],   // Yellow
            [0, 255, 255, 255],   // Cyan
            [255, 0, 255, 255],   // Magenta
            [128, 128, 128, 255], // Mid-gray
            [255, 0, 0, 128],     // Semi-transparent red over white
        ];
        let w = (colors.len() * 2) as u32;
        let h = 2u32;
        let mut rgba = vec![0u8; (w as usize) * (h as usize) * 4];
        let mut buf = photocraft_compose::Buffer::transparent(Rect::from_size(Size::new(w, h)));
        for y in 0..2usize {
            for (bi, &px) in colors.iter().enumerate() {
                for dx in 0..2usize {
                    let idx = y * (w as usize) + bi * 2 + dx;
                    rgba[idx * 4..idx * 4 + 4].copy_from_slice(&px);
                    buf.px[idx] = px.map(|c| f32::from(c) / 255.0);
                }
            }
        }
        let fast = rgba8_to_nv12(&rgba, w, h);
        let reference = buffer_to_nv12(&buf, w, h);
        assert_eq!(fast.len(), reference.len());
        for (i, (&f, &r)) in fast.iter().zip(&reference).enumerate() {
            assert!(f.abs_diff(r) <= 1, "NV12 mismatch at byte {i}: fast={f} ref={r}");
        }
    }

    #[test]
    fn chunk_size_param_accepts_valid_and_rejects_hostile() {
        assert_eq!(chunk_size_param("t", &json!({})).unwrap(), None);
        assert_eq!(chunk_size_param("t", &json!({"chunkSize": null})).unwrap(), None);
        assert_eq!(chunk_size_param("t", &json!({"chunkSize": 0})).unwrap(), Some(0));
        assert_eq!(chunk_size_param("t", &json!({"chunkSize": 1})).unwrap(), Some(1));
        assert_eq!(chunk_size_param("t", &json!({"chunkSize": 250})).unwrap(), Some(250));
        assert_eq!(chunk_size_param("t", &json!({"chunkSize": 2000})).unwrap(), Some(2000));

        assert!(matches!(chunk_size_param("t", &json!({"chunkSize": -1})), Err(EngineError::BadParams { .. })));
        assert!(matches!(chunk_size_param("t", &json!({"chunkSize": 2001})), Err(EngineError::BadParams { .. })));
        assert!(matches!(chunk_size_param("t", &json!({"chunkSize": "250"})), Err(EngineError::BadParams { .. })));
        assert!(matches!(chunk_size_param("t", &json!({"chunkSize": true})), Err(EngineError::BadParams { .. })));
        assert!(matches!(chunk_size_param("t", &json!({"chunkSize": 12.5})), Err(EngineError::BadParams { .. })));

        assert_eq!(resolve_export_chunk_size(None, CHUNKED_EXPORT_THRESHOLD_FRAMES - 1), None);
        assert_eq!(
            resolve_export_chunk_size(None, CHUNKED_EXPORT_THRESHOLD_FRAMES),
            Some(DEFAULT_EXPORT_CHUNK_FRAMES)
        );
        assert_eq!(resolve_export_chunk_size(Some(0), 2_000), None);
        assert_eq!(resolve_export_chunk_size(Some(120), 600), Some(120));
    }

    #[test]
    fn chunk_manifest_plan_resumes_valid_chunks_and_invalidates_modified_ones() {
        let dir = tempfile::tempdir().expect("tempdir");
        let chunk_dir = chunk_dir_for_output(&dir.path().join("scene01.mp4"));
        std::fs::create_dir_all(&chunk_dir).expect("mkdir");

        // Build a 10-frame animated document split into 5 chunks of 2 frames.
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 32, "height": 32})).unwrap();
        s.execute("timeline.create", json!({"duration": 10, "fps": 24.0})).unwrap();
        s.execute("layer.videoLayers.newBlankVideoLayer", json!({})).unwrap();
        let ranges = compute_chunk_ranges(0, 9, 2);
        assert_eq!(ranges.len(), 5);
        let base_stamps = compute_all_chunk_stamps(&s.active().unwrap().doc, &ranges, true);

        let initial_manifest = ChunkManifest {
            version: CHUNK_MANIFEST_VERSION,
            width: 1920,
            height: 1080,
            fps_num: 24,
            fps_den: 1,
            format: "mp4".into(),
            encoder: "h264_nvenc".into(),
            video_preset: PlayblastVideoPreset::Balanced.as_str().into(),
            from: 0,
            to: 9,
            chunk_size: 2,
            chunk_stamps: base_stamps.clone(),
            doc_stem: "scene01".into(),
            quality: Some("1080p".into()),
            scale: None,
            use_camera: Some(true),
            include_audio: Some(true),
            burn_in_hash: 0,
        };
        write_chunk_manifest(&chunk_dir, &initial_manifest).expect("write manifest");

        // Write valid non-empty chunk files for chunks 0, 1, 2; leave chunk 3 empty (0 bytes); omit chunk 4.
        std::fs::write(chunk_file_path(&chunk_dir, 0, "mp4"), b"fake-mp4-chunk-0").unwrap();
        std::fs::write(chunk_file_path(&chunk_dir, 1, "mp4"), b"fake-mp4-chunk-1").unwrap();
        std::fs::write(chunk_file_path(&chunk_dir, 2, "mp4"), b"fake-mp4-chunk-2").unwrap();
        std::fs::write(chunk_file_path(&chunk_dir, 3, "mp4"), b"").unwrap();

        let loaded = read_chunk_manifest(&chunk_dir).expect("read manifest");
        assert_eq!(loaded, initial_manifest);

        // (a) & (b): Modify stamp of chunk 1; chunks 0 & 2 match and are non-empty -> resumed;
        // chunk 1 (modified stamp), chunk 3 (0 bytes), and chunk 4 (missing) must re-render.
        let mut modified_manifest = initial_manifest.clone();
        modified_manifest.chunk_stamps[1] ^= 0xdead_beef;
        let plan = plan_chunk_resume(&chunk_dir, &modified_manifest, Some(&loaded));
        assert!(!plan.invalidate_all);
        assert_eq!(plan.resumed, vec![true, false, true, false, false]);

        // (c1) Changing dimensions invalidates the entire old manifest.
        let mut resized = initial_manifest.clone();
        resized.width = 1280;
        resized.height = 720;
        let resize_plan = plan_chunk_resume(&chunk_dir, &resized, Some(&loaded));
        assert!(resize_plan.invalidate_all);
        assert_eq!(resize_plan.resumed, vec![false; 5]);

        // (c2) Changing encoder invalidates the entire old manifest.
        let mut diff_enc = initial_manifest.clone();
        diff_enc.encoder = "libx264".into();
        let enc_plan = plan_chunk_resume(&chunk_dir, &diff_enc, Some(&loaded));
        assert!(enc_plan.invalidate_all);
        assert_eq!(enc_plan.resumed, vec![false; 5]);
    }

    #[test]
    fn test_playblast_preserves_multiplane_and_different_z_static_layers() {
        use photocraft_color::{ColorMode, PixelFormat, SampleType};
        use photocraft_doc::{CameraDof, CameraKey, CameraMultiplane, CameraRig, CameraTrack, Layer};

        let size = Size::new(400, 120);
        let fmt = PixelFormat::RGBA8;

        // 1. camera_track_is_trivial_always must return false whenever multiplane is enabled.
        let mp_cam_idle = CameraTrack {
            multiplane: CameraMultiplane { enabled: true, ..CameraMultiplane::default() },
            ..CameraTrack::default()
        };
        assert!(!camera_track_is_trivial_always(&mp_cam_idle), "multiplane camera must never be treated as trivial");

        // 2. Static span flattening must NOT merge static layers with different z_depth,
        //    but MUST still merge adjacent same-Z static spans and preserve (z_depth, maintain_size).
        let mut doc = Document::new("mp-playblast", size, ColorMode::Rgb, SampleType::U8);
        doc.layers.clear();

        let mut far_a = Layer::raster("far_a", fmt);
        far_a.z_depth = 400.0;
        far_a.maintain_size = true;
        far_a.surface_mut().unwrap().fill_rect(Rect::from_xywh(190, 70, 20, 20), &[0.0, 0.0, 1.0, 1.0]);

        let mut far_b = Layer::raster("far_b", fmt);
        far_b.z_depth = 400.0;
        far_b.maintain_size = true;
        far_b.surface_mut().unwrap().fill_rect(Rect::from_xywh(194, 74, 12, 12), &[0.0, 0.5, 1.0, 1.0]);

        let mut near = Layer::raster("near", fmt);
        near.z_depth = -200.0;
        near.maintain_size = false;
        near.surface_mut().unwrap().fill_rect(Rect::from_xywh(190, 20, 20, 20), &[1.0, 0.0, 0.0, 1.0]);

        doc.layers = vec![far_a, far_b, near];

        let mut flattened = doc.clone();
        flatten_static_spans_for_export(&mut flattened);
        assert_eq!(flattened.layers.len(), 2, "same-Z far pair flattens to 1, different-Z near layer stays separate");
        assert!((flattened.layers[0].z_depth - 400.0).abs() < 1e-4 && flattened.layers[0].maintain_size);
        assert!((flattened.layers[1].z_depth + 200.0).abs() < 1e-4 && !flattened.layers[1].maintain_size);

        // 3. Playblast renders 2.5D parallax & DoF cleanly without falling back to flat 2D.
        let mut cam = CameraTrack {
            multiplane: CameraMultiplane {
                enabled: true,
                dof: CameraDof { enabled: true, focus_z: -200.0, focus_band: 40.0, aperture: 25.0, max_blur_radius: 10.0 },
                ..CameraMultiplane::default()
            },
            ..CameraTrack::default()
        };
        cam.set_key(CameraKey { frame: 0, x: 40.0, y: 0.0, zoom: 1.0, rotation: 0.0, ..CameraKey::default() });
        flattened.cameras = Some(CameraRig::from_single(cam));

        let opts = FrameRenderOpts {
            out_w: size.width,
            out_h: size.height,
            use_camera: true,
            resample: CameraResampleQuality::Bilinear,
            fmt: PlayblastFormat::Png,
            quality: PlayblastQuality::Full,
            video_preset: PlayblastVideoPreset::Balanced,
        };
        assert!(!is_fast_rgba8_eligible(&flattened, opts), "multiplane must not take flat 2D fast RGBA8 path");

        let out = render_playblast_frame(&flattened, 0, size.width, size.height, true, CameraResampleQuality::Bilinear);
        let centroid = |ch: usize| -> f64 {
            let (mut sx, mut sw) = (0.0f64, 0.0f64);
            for y in 0..size.height as i32 {
                for x in 0..size.width as i32 {
                    let p = out.get(x, y);
                    let w = f64::from(p[ch] * p[3]);
                    if w > 0.25 {
                        sx += f64::from(x) * w;
                        sw += w;
                    }
                }
            }
            if sw > 0.0 { sx / sw } else { 0.0 }
        };
        let near_shift = 199.5 - centroid(0);
        let far_shift = 199.5 - centroid(2);
        assert!(
            near_shift > far_shift * 2.0,
            "playblast must preserve 2.5D parallax: near_shift={near_shift}, far_shift={far_shift}"
        );
    }

    #[test]
    fn test_playblast_does_not_flatten_mixed_z_group() {
        use photocraft_color::{ColorMode, PixelFormat, SampleType};
        use photocraft_doc::{Layer, LayerContent};

        let size = Size::new(128, 128);
        let fmt = PixelFormat::RGBA8;
        let mut doc = Document::new("mp-mixed-group", size, ColorMode::Rgb, SampleType::U8);
        doc.layers.clear();

        // Bottom uniform-Z static span (two Z=200 layers -> should flatten into 1).
        let mut bg_a = Layer::raster("bg_a", fmt);
        bg_a.z_depth = 200.0;
        bg_a.surface_mut().unwrap().fill_rect(Rect::from_xywh(0, 0, 64, 64), &[0.1, 0.2, 0.3, 1.0]);

        let mut bg_b = Layer::raster("bg_b", fmt);
        bg_b.z_depth = 200.0;
        bg_b.surface_mut().unwrap().fill_rect(Rect::from_xywh(16, 16, 32, 32), &[0.2, 0.4, 0.6, 1.0]);

        // Static PassThrough Group with mixed-Z children + adjacent Z=0 static layer -> group must NOT flatten.
        let mut child_far = Layer::raster("child_far", fmt);
        child_far.z_depth = 300.0;
        child_far.surface_mut().unwrap().fill_rect(Rect::from_xywh(10, 10, 20, 20), &[0.0, 0.0, 1.0, 1.0]);

        let mut child_near = Layer::raster("child_near", fmt);
        child_near.z_depth = -150.0;
        child_near.surface_mut().unwrap().fill_rect(Rect::from_xywh(20, 20, 20, 20), &[1.0, 0.0, 0.0, 1.0]);

        let mixed_group = Layer::group("MixedZGroup", vec![child_far, child_near]);

        let mut sibling_zero = Layer::raster("sibling_zero", fmt);
        sibling_zero.z_depth = 0.0;
        sibling_zero.surface_mut().unwrap().fill_rect(Rect::from_xywh(60, 60, 20, 20), &[0.0, 1.0, 0.0, 1.0]);

        // Uniform-Z static group + same-Z static sibling -> still flattens normally.
        let mut u_child = Layer::raster("u_child", fmt);
        u_child.z_depth = -50.0;
        u_child.surface_mut().unwrap().fill_rect(Rect::from_xywh(70, 10, 20, 20), &[0.8, 0.8, 0.0, 1.0]);
        let mut uniform_group = Layer::group("UniformGroup", vec![u_child]);
        uniform_group.z_depth = -50.0;
        uniform_group.blend = photocraft_color::BlendMode::Normal;

        let mut u_sib = Layer::raster("u_sib", fmt);
        u_sib.z_depth = -50.0;
        u_sib.surface_mut().unwrap().fill_rect(Rect::from_xywh(80, 20, 20, 20), &[0.9, 0.5, 0.0, 1.0]);

        doc.layers = vec![bg_a, bg_b, mixed_group, sibling_zero, uniform_group, u_sib];

        flatten_static_spans_for_export(&mut doc);

        // Expect: [flattened bg (Z=200), intact MixedZGroup, sibling_zero (Z=0), flattened uniform span (Z=-50)].
        assert_eq!(doc.layers.len(), 4, "expected 4 layers after flattening uniform spans only");
        assert!((doc.layers[0].z_depth - 200.0).abs() < 1e-4);
        assert!(matches!(doc.layers[0].content, LayerContent::Raster(_)));
        assert_eq!(doc.layers[1].name, "MixedZGroup");
        let LayerContent::Group(g) = &doc.layers[1].content else {
            panic!("mixed-Z PassThrough group must remain unflattened");
        };
        assert_eq!(g.children.len(), 2);
        assert!((g.children[0].z_depth - 300.0).abs() < 1e-4);
        assert!((g.children[1].z_depth + 150.0).abs() < 1e-4);
        assert_eq!(doc.layers[2].name, "sibling_zero");
        assert!((doc.layers[3].z_depth + 50.0).abs() < 1e-4);
        assert!(matches!(doc.layers[3].content, LayerContent::Raster(_)));
    }

    #[test]
    fn playblast_preserves_and_animates_static_layer_anim_fx() {
        use photocraft_color::{ColorMode, PixelFormat, SampleType};
        use photocraft_doc::{AnimFxTiming, AnimFxWave, Layer, LayerAnimFx, Timeline};

        let size = Size::new(64, 64);
        let fmt = PixelFormat::RGBA8;
        let mut doc = Document::new("anim-fx-playblast", size, ColorMode::Rgb, SampleType::U8);
        doc.layers.clear();
        doc.timeline = Some(Timeline { fps: 24.0, duration: 48, current: 0, work_start: 0, work_end: 48, ..Default::default() });

        let mut bg = Layer::raster("Background", fmt);
        bg.surface_mut().unwrap().fill_rect(Rect::from_xywh(0, 0, 64, 64), &[0.1, 0.1, 0.2, 1.0]);

        let mut fg = Layer::raster("WavingForeground", fmt);
        fg.surface_mut().unwrap().fill_rect(Rect::from_xywh(28, 8, 8, 48), &[1.0, 0.3, 0.1, 1.0]);
        fg.anim_fx = Some(Box::new(LayerAnimFx {
            enabled: true,
            timing: AnimFxTiming { seamless_loop: true, loop_frames: 24, ..Default::default() },
            wave: AnimFxWave {
                enabled: true,
                amplitude_px: 8.0,
                wavelength_px: 32.0,
                frequency_hz: 1.0,
                angle_deg: 90.0,
                ..Default::default()
            },
            ..Default::default()
        }));

        doc.layers = vec![bg, fg];
        assert!(!doc.has_video_layers());
        assert!(doc.has_active_anim_fx());

        let opts = FrameRenderOpts {
            out_w: size.width,
            out_h: size.height,
            use_camera: false,
            resample: CameraResampleQuality::Bilinear,
            fmt: PlayblastFormat::Png,
            quality: PlayblastQuality::Full,
            video_preset: PlayblastVideoPreset::Balanced,
        };
        assert!(!is_fast_rgba8_eligible(&doc, opts), "active Anim FX must bypass flat fast RGBA8 path");

        let mut flattened = doc.clone();
        flatten_static_spans_for_export(&mut flattened);
        assert_eq!(flattened.layers.len(), 2, "static Anim FX layer must not be flattened into background");
        assert!(flattened.layers[1].anim_fx.is_some(), "Anim FX config must survive static-span flattening");

        let f0 = render_playblast_frame(&flattened, 0, size.width, size.height, false, CameraResampleQuality::Bilinear);
        let f6 = render_playblast_frame(&flattened, 6, size.width, size.height, false, CameraResampleQuality::Bilinear);
        let f24 = render_playblast_frame(&flattened, 24, size.width, size.height, false, CameraResampleQuality::Bilinear);

        let max_diff = f0
            .px
            .iter()
            .zip(&f6.px)
            .flat_map(|(a, b)| (0..4).map(move |c| (a[c] - b[c]).abs()))
            .fold(0.0f32, f32::max);
        assert!(max_diff > 0.2, "playblast frame 0 vs frame 6 must animate static Anim FX layer, diff={max_diff}");
        assert_eq!(f0.px, f24.px, "playblast frame 0 vs loop_frames must match bit-for-bit");
    }

    #[test]
    fn playblast_preserves_and_animates_static_layer_anim_motion() {
        use photocraft_color::{ColorMode, PixelFormat, SampleType};
        use photocraft_doc::{AnimChannelId, CameraInterp, Layer, LayerMotion, ScalarKey, Timeline};

        let size = Size::new(64, 64);
        let fmt = PixelFormat::RGBA8;
        let mut doc = Document::new("anim-motion-playblast", size, ColorMode::Rgb, SampleType::U8);
        doc.layers.clear();
        doc.timeline = Some(Timeline { fps: 24.0, duration: 24, current: 0, work_start: 0, work_end: 24, ..Default::default() });

        let mut bg = Layer::raster("Background", fmt);
        bg.surface_mut().unwrap().fill_rect(Rect::from_xywh(0, 0, 64, 64), &[0.1, 0.1, 0.2, 1.0]);

        let mut fg = Layer::raster("MovingForeground", fmt);
        fg.surface_mut().unwrap().fill_rect(Rect::from_xywh(8, 24, 12, 12), &[1.0, 0.3, 0.1, 1.0]);
        let mut motion = LayerMotion::default();
        motion.set_key(AnimChannelId::PosX, ScalarKey { frame: 0, value: 0.0, interp: CameraInterp::Hold, breakdown: false });
        motion.set_key(AnimChannelId::PosX, ScalarKey { frame: 6, value: 28.0, interp: CameraInterp::Hold, breakdown: false });
        fg.anim_motion = Some(Box::new(motion));

        doc.layers = vec![bg, fg];
        assert!(!doc.has_video_layers());
        assert!(doc.has_active_anim_motion());

        let opts = FrameRenderOpts {
            out_w: size.width,
            out_h: size.height,
            use_camera: false,
            resample: CameraResampleQuality::Bilinear,
            fmt: PlayblastFormat::Png,
            quality: PlayblastQuality::Full,
            video_preset: PlayblastVideoPreset::Balanced,
        };
        assert!(!is_fast_rgba8_eligible(&doc, opts), "active LayerMotion must bypass flat fast RGBA8 path");

        let mut flattened = doc.clone();
        flatten_static_spans_for_export(&mut flattened);
        assert_eq!(flattened.layers.len(), 2, "static LayerMotion layer must not be flattened into background");
        assert!(flattened.layers[1].anim_motion.is_some(), "LayerMotion config must survive static-span flattening");

        // Hold segment frames 0 and 3 share the same dedupe content stamp; frame 6 differs.
        assert_eq!(flattened.content_stamp(0), flattened.content_stamp(3), "held LayerMotion frames must share dedupe stamp");
        assert_ne!(flattened.content_stamp(0), flattened.content_stamp(6), "moved LayerMotion frame must get distinct dedupe stamp");

        let f0 = render_playblast_frame(&flattened, 0, size.width, size.height, false, CameraResampleQuality::Bilinear);
        let f3 = render_playblast_frame(&flattened, 3, size.width, size.height, false, CameraResampleQuality::Bilinear);
        let f6 = render_playblast_frame(&flattened, 6, size.width, size.height, false, CameraResampleQuality::Bilinear);

        assert_eq!(f0.px, f3.px, "held LayerMotion frames must render identically");
        assert!(f0.get(14, 30)[0] > 0.9, "frame 0 foreground should sit at rest position");
        assert!(f6.get(14, 30)[0] < 0.2, "frame 6 foreground should move away from rest position");
        assert!(f6.get(42, 30)[0] > 0.9, "frame 6 foreground should land at translated position");
    }

    #[test]
    fn playblast_preserves_static_layer_anim_puppet() {
        use photocraft_color::{ColorMode, PixelFormat, SampleType};
        use photocraft_doc::puppet::MAX_PUPPET_COORD_PX;
        use photocraft_doc::{AnimPuppetDensity, AnimPuppetMode, CameraInterp, Layer, LayerPuppet, ScalarKey, Timeline};

        let size = Size::new(64, 64);
        let fmt = PixelFormat::RGBA8;
        let mut doc = Document::new("anim-puppet-playblast", size, ColorMode::Rgb, SampleType::U8);
        doc.layers.clear();
        doc.timeline = Some(Timeline { fps: 24.0, duration: 24, current: 0, work_start: 0, work_end: 24, ..Default::default() });

        let mut bg = Layer::raster("Background", fmt);
        bg.surface_mut().unwrap().fill_rect(Rect::from_xywh(0, 0, 64, 64), &[0.1, 0.1, 0.2, 1.0]);

        let mut fg = Layer::raster("PuppetArm", fmt);
        fg.surface_mut().unwrap().fill_rect(Rect::from_xywh(12, 24, 40, 16), &[1.0, 0.4, 0.1, 1.0]);

        let mut puppet = LayerPuppet {
            enabled: true,
            mode: AnimPuppetMode::Normal,
            density: AnimPuppetDensity::Normal,
            expansion: 2.0,
            ..Default::default()
        };
        let p_root = puppet.add_pin([16.0, 32.0], Some("Root".into())).expect("root pin");
        let p_tip = puppet.add_pin([48.0, 32.0], Some("Tip".into())).expect("tip pin");
        if let Some(root) = puppet.pin_mut(p_root) {
            root.dx.set_key(ScalarKey { frame: 0, value: 0.0, interp: CameraInterp::Hold, breakdown: false }, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
        }
        if let Some(tip) = puppet.pin_mut(p_tip) {
            tip.dy.set_key(ScalarKey { frame: 0, value: 0.0, interp: CameraInterp::Linear, breakdown: false }, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
            tip.dy.set_key(ScalarKey { frame: 8, value: -18.0, interp: CameraInterp::Hold, breakdown: false }, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
        }
        fg.anim_puppet = Some(Box::new(puppet));

        doc.layers = vec![bg, fg];
        assert!(!doc.has_video_layers());
        assert!(doc.has_active_anim_puppet());

        let opts = FrameRenderOpts {
            out_w: size.width,
            out_h: size.height,
            use_camera: false,
            resample: CameraResampleQuality::Bilinear,
            fmt: PlayblastFormat::Png,
            quality: PlayblastQuality::Full,
            video_preset: PlayblastVideoPreset::Balanced,
        };
        assert!(!is_fast_rgba8_eligible(&doc, opts), "active LayerPuppet must bypass flat fast RGBA8 path");

        let mut flattened = doc.clone();
        flatten_static_spans_for_export(&mut flattened);
        assert_eq!(flattened.layers.len(), 2, "static LayerPuppet layer must not be flattened into background");
        assert!(flattened.layers[1].anim_puppet.is_some(), "LayerPuppet config must survive static-span flattening");

        let f0 = render_playblast_frame(&flattened, 0, size.width, size.height, false, CameraResampleQuality::Bilinear);
        let f8 = render_playblast_frame(&flattened, 8, size.width, size.height, false, CameraResampleQuality::Bilinear);
        let max_diff = f0
            .px
            .iter()
            .zip(&f8.px)
            .flat_map(|(a, b)| (0..4).map(move |c| (a[c] - b[c]).abs()))
            .fold(0.0f32, f32::max);
        assert!(max_diff > 0.25, "playblast frame 0 vs frame 8 must visibly animate static LayerPuppet, diff={max_diff}");
    }

    #[test]
    fn playblast_preserves_static_camera_post_fx_and_particles() {
        use photocraft_color::{ColorMode, PixelFormat, SampleType};
        use photocraft_doc::camera::{CameraParticles, CameraPostFx, CameraVignette};
        use photocraft_doc::{CameraRig, CameraTrack, Document, Layer};

        let size = Size::new(64, 64);
        let fmt = PixelFormat::RGBA8;
        let mut doc = Document::new("cam-fx-playblast", size, ColorMode::Rgb, SampleType::U8);
        doc.layers.clear();
        let mut bg = Layer::raster("Background", fmt);
        bg.surface_mut().unwrap().fill_rect(Rect::from_size(size), &[0.85, 0.85, 0.85, 1.0]);
        doc.layers = vec![bg];

        let opts = FrameRenderOpts {
            out_w: size.width,
            out_h: size.height,
            use_camera: true,
            resample: CameraResampleQuality::Bilinear,
            fmt: PlayblastFormat::Png,
            quality: PlayblastQuality::Full,
            video_preset: PlayblastVideoPreset::Balanced,
        };

        let cam_fx = CameraTrack {
            enabled: true,
            post_fx: CameraPostFx {
                enabled: true,
                vignette: CameraVignette { enabled: true, intensity: 0.9, ..CameraVignette::default() },
                ..CameraPostFx::default()
            },
            ..CameraTrack::default()
        };
        assert!(cam_fx.post_fx.is_active());
        assert!(!camera_track_is_trivial_always(&cam_fx), "post-fx camera must never be treated as trivial");
        let mut fx_doc = doc.clone();
        fx_doc.cameras = Some(CameraRig::from_single(cam_fx));
        assert!(!is_fast_rgba8_eligible(&fx_doc, opts), "active camera post-fx must bypass flat fast RGBA8 path");
        assert!(is_fast_rgba8_eligible(&fx_doc, FrameRenderOpts { use_camera: false, ..opts }));

        let cam_pt = CameraTrack {
            enabled: true,
            particles: CameraParticles {
                enabled: true,
                count: 400,
                size_px: 8.0,
                opacity: 1.0,
                speed_px_s: 220.0,
                color_rgb: [1.0, 0.0, 0.0],
                secondary_color_rgb: [1.0, 0.0, 0.0],
                ..CameraParticles::default()
            },
            ..CameraTrack::default()
        };
        assert!(cam_pt.particles.is_active());
        assert!(!camera_track_is_trivial_always(&cam_pt), "particles camera must never be treated as trivial");
        let mut pt_doc = doc.clone();
        pt_doc.cameras = Some(CameraRig::from_single(cam_pt));
        assert!(!is_fast_rgba8_eligible(&pt_doc, opts), "active camera particles must bypass flat fast RGBA8 path");

        let flat = compose_playblast_frame(&doc, &doc, 0, FrameRenderOpts { use_camera: false, ..opts });
        let fx_frame = compose_playblast_frame(&fx_doc, &fx_doc, 0, opts);
        let max_diff = flat
            .px
            .iter()
            .zip(&fx_frame.px)
            .flat_map(|(a, b)| (0..4).map(move |c| (a[c] - b[c]).abs()))
            .fold(0.0f32, f32::max);
        assert!(max_diff > 0.05, "active camera post-fx must render in playblast instead of trivial bypass, diff={max_diff}");

        let pt_f0 = compose_playblast_frame(&pt_doc, &pt_doc, 0, opts);
        let pt_f5 = compose_playblast_frame(&pt_doc, &pt_doc, 5, opts);
        assert_ne!(pt_doc.content_stamp(0), pt_doc.content_stamp(5), "animated particles must change content_stamp across frames");
        let pt_diff_f0 = flat
            .px
            .iter()
            .zip(&pt_f0.px)
            .flat_map(|(a, b)| (0..4).map(move |c| (a[c] - b[c]).abs()))
            .fold(0.0f32, f32::max);
        assert!(pt_diff_f0 > 0.1, "active camera particles must render visibly at frame 0, diff={pt_diff_f0}");
        let pt_diff_anim = pt_f0
            .px
            .iter()
            .zip(&pt_f5.px)
            .flat_map(|(a, b)| (0..4).map(move |c| (a[c] - b[c]).abs()))
            .fold(0.0f32, f32::max);
        assert!(pt_diff_anim > 0.1, "active camera particles must visibly animate between frame 0 and frame 5, diff={pt_diff_anim}");
    }

    #[test]
    fn persistent_chunk_stamps_survive_reopen_and_cancel_keeps_chunks() {
        use photocraft_color::{ColorMode, PixelFormat, SampleType};
        use photocraft_doc::{Layer, Timeline};

        let make_doc = || {
            let mut doc = Document::new("scene_resume", Size::new(32, 32), ColorMode::Rgb, SampleType::U8);
            doc.layers.clear();
            doc.timeline = Some(Timeline { fps: 24.0, duration: 6, current: 0, work_start: 0, work_end: 6, ..Default::default() });
            let mut layer = Layer::raster("Art", PixelFormat::RGBA8);
            layer.surface_mut().unwrap().fill_rect(Rect::from_xywh(4, 4, 8, 8), &[0.9, 0.2, 0.1, 1.0]);
            doc.layers.push(layer);
            doc
        };
        // Two independently allocated Documents (different DocId + different tile Arc addresses).
        let doc_a = make_doc();
        let doc_b = make_doc();
        assert_ne!(doc_a.id, doc_b.id);
        let ranges = compute_chunk_ranges(0, 5, 2);
        let stamps_a = compute_all_chunk_stamps(&doc_a, &ranges, true);
        let stamps_b = compute_all_chunk_stamps(&doc_b, &ranges, true);
        assert_eq!(stamps_a, stamps_b, "persistent chunk stamps must be deterministic across restarts");

        // Changing a pixel must change the stamp.
        let mut doc_c = make_doc();
        doc_c.layers[0].surface_mut().unwrap().write_pixel(5, 5, &[0.0, 1.0, 0.0, 1.0]);
        assert_ne!(stamps_a, compute_all_chunk_stamps(&doc_c, &ranges, true));

        // Cancel cleanup must preserve chunk_dir while removing any incomplete merged output.
        let dir = tempfile::tempdir().expect("tempdir");
        let out_mp4 = dir.path().join("shot.mp4");
        let chunk_dir = chunk_dir_for_output(&out_mp4);
        std::fs::create_dir_all(&chunk_dir).unwrap();
        let manifest = ChunkManifest {
            version: CHUNK_MANIFEST_VERSION,
            width: 32,
            height: 32,
            fps_num: 24,
            fps_den: 1,
            format: "mp4".into(),
            encoder: "libx264".into(),
            video_preset: "balanced".into(),
            from: 0,
            to: 5,
            chunk_size: 2,
            chunk_stamps: stamps_a,
            doc_stem: "scene_resume".into(),
            quality: Some("full".into()),
            scale: None,
            use_camera: Some(true),
            include_audio: Some(true),
            burn_in_hash: 0,
        };
        write_chunk_manifest(&chunk_dir, &manifest).unwrap();
        std::fs::write(chunk_file_path(&chunk_dir, 0, "mp4"), b"chunk0").unwrap();
        std::fs::write(&out_mp4, b"partial-output").unwrap();

        cleanup_chunked_cancel(&chunk_dir, &out_mp4);
        assert!(!out_mp4.exists(), "partial merged output should be removed on cancel");
        let info = inspect_resumable_export(&out_mp4, "scene_resume").expect("saved chunks must remain resumable");
        assert_eq!((info.completed, info.total, info.is_sequence), (1, 3, false));

        discard_resumable_export(&out_mp4, "scene_resume");
        assert!(inspect_resumable_export(&out_mp4, "scene_resume").is_none());
    }

    #[test]
    fn resumable_export_isolates_doc_stem_preserves_settings_and_discards_partial_sequence_frames() {
        let dir = tempfile::tempdir().expect("tempdir");

        // 1) Chunked video manifest: isolated by doc_stem and preserves quality/preset/encoder/camera/audio.
        let out_mp4 = dir.path().join("shot_alpha.mp4");
        let chunk_dir = chunk_dir_for_output(&out_mp4);
        std::fs::create_dir_all(&chunk_dir).unwrap();
        let chunk_manifest = ChunkManifest {
            version: CHUNK_MANIFEST_VERSION,
            width: 1280,
            height: 720,
            fps_num: 24,
            fps_den: 1,
            format: "mp4".into(),
            encoder: "h264_nvenc".into(),
            video_preset: "high".into(),
            from: 2,
            to: 11,
            chunk_size: 5,
            chunk_stamps: vec![111, 222],
            doc_stem: "scene_alpha".into(),
            quality: Some("draft720p".into()),
            scale: None,
            use_camera: Some(false),
            include_audio: Some(false),
            burn_in_hash: 0,
        };
        write_chunk_manifest(&chunk_dir, &chunk_manifest).unwrap();
        std::fs::write(chunk_file_path(&chunk_dir, 0, "mp4"), b"chunk0").unwrap();

        assert!(
            inspect_resumable_export(&out_mp4, "other_scene").is_none(),
            "mismatched doc_stem must not expose another document's resumable export"
        );
        let chunk_info = inspect_resumable_export(&out_mp4, "scene_alpha").expect("matching doc_stem must be resumable");
        assert_eq!(chunk_info.doc_stem, "scene_alpha");
        assert_eq!(chunk_info.quality.as_deref(), Some("draft720p"));
        assert_eq!(chunk_info.video_preset.as_deref(), Some("high"));
        assert_eq!(chunk_info.encoder.as_deref(), Some("h264_nvenc"));
        assert_eq!(chunk_info.use_camera, Some(false));
        assert_eq!(chunk_info.include_audio, Some(false));

        // 2) Sequence manifest: preserves transparent_bg/scale and discard deletes partial PNG frames + wav + manifest.
        let seq_dir = dir.path().join("seq_out");
        std::fs::create_dir_all(&seq_dir).unwrap();
        let seq_manifest = SequenceManifest {
            version: CHUNK_MANIFEST_VERSION,
            width: 640,
            height: 360,
            format: "png".into(),
            stem: "scene_beta".into(),
            from: 0,
            to: 3,
            transparent_bg: true,
            frame_stamps: vec![10, 20, 30, 40],
            quality: None,
            scale: Some(0.5),
            use_camera: Some(true),
            include_audio: Some(false),
            burn_in_hash: 0,
        };
        write_seq_manifest(&seq_dir, "scene_beta", &seq_manifest).unwrap();
        let f0 = seq_dir.join("scene_beta_0000.png");
        let f1 = seq_dir.join("scene_beta_0001.png");
        let f2_tmp = seq_dir.join("scene_beta_0002.png.tmp");
        let wav = seq_dir.join("scene_beta_audio.wav");
        let unrelated = seq_dir.join("keep_me.png");
        std::fs::write(&f0, b"png0").unwrap();
        std::fs::write(&f1, b"png1").unwrap();
        std::fs::write(&f2_tmp, b"tmp").unwrap();
        std::fs::write(&wav, b"wav").unwrap();
        std::fs::write(&unrelated, b"unrelated").unwrap();

        assert!(inspect_resumable_export(&seq_dir, "other_doc").is_none());
        let seq_info = inspect_resumable_export(&seq_dir, "scene_beta").expect("partial sequence must be resumable");
        assert!(seq_info.is_sequence);
        assert_eq!((seq_info.completed, seq_info.total), (2, 4));
        assert_eq!(seq_info.transparent_bg, Some(true));
        assert_eq!(seq_info.scale_milli, Some(500));
        assert_eq!(seq_info.use_camera, Some(true));
        assert_eq!(seq_info.include_audio, Some(false));

        discard_resumable_export(&seq_dir, "scene_beta");
        assert!(inspect_resumable_export(&seq_dir, "scene_beta").is_none());
        assert!(!seq_manifest_path(&seq_dir, "scene_beta").exists(), "manifest must be deleted");
        assert!(!f0.exists() && !f1.exists(), "rendered partial sequence frames must be deleted");
        assert!(!f2_tmp.exists() && !wav.exists(), "partial tmp and audio wav must be deleted");
        assert!(unrelated.exists(), "unrelated files in directory must not be touched");
    }

    #[test]
    fn playblast_burn_in_preserves_frame_dedupe_on_held_sequence() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 200, "height": 100, "background": "white"})).unwrap();
        s.execute("timeline.create", json!({"duration": 6, "fps": 24.0})).unwrap();
        s.execute("layer.videoLayers.newBlankVideoLayer", json!({})).unwrap();
        s.execute("animation.hold", json!({"frame": 0, "by": 5})).unwrap();

        let seq_dir = dir.path().join("burn_in_seq");
        let burn_in = BurnInConfig::from_preset(BurnInPreset::FrameCounterOnly);
        let r = s
            .execute(
                "file.export.playblast",
                json!({
                    "path": seq_dir.to_string_lossy(),
                    "format": "png",
                    "from": 0,
                    "to": 5,
                    "burnIn": burn_in,
                }),
            )
            .expect("burn-in png sequence playblast");
        assert_eq!(r["frames"], 6);
        assert_eq!(r["uniqueRendered"], 1, "post-cache Burn-In must render only 1 unique clean frame: {r}");

        let stem = crate::video_cmds::safe_stem(&s.active().unwrap().doc.name);
        let f0_bytes = std::fs::read(seq_dir.join(format!("{stem}_0000.png"))).expect("frame 0 png");
        let f5_bytes = std::fs::read(seq_dir.join(format!("{stem}_0005.png"))).expect("frame 5 png");
        let img0 = photocraft_codecs::decode(&f0_bytes).expect("decode f0");
        let img5 = photocraft_codecs::decode(&f5_bytes).expect("decode f5");
        assert_eq!((img0.width(), img0.height()), (200, 100));
        assert_eq!((img5.width(), img5.height()), (200, 100));
        assert_ne!(img0.data(), img5.data(), "frame 1 (F0001) and frame 6 (F0006) must have distinct stamped pixels");
    }

    #[test]
    fn parallel_gif_burn_in_export_preserves_dedupe_and_order() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 96, "height": 64, "background": "white"})).unwrap();
        s.execute("timeline.create", json!({"duration": 9, "fps": 12.0})).unwrap();
        s.execute("layer.videoLayers.newBlankVideoLayer", json!({})).unwrap();

        // Draw 3 distinct frames (0, 1, 2) and loop them across 0..=8 (3 full cycles).
        for (f, color) in [(0usize, "#ff0000"), (1, "#00ff00"), (2, "#0000ff")] {
            s.execute("timeline.setFrame", json!({"frame": f})).unwrap();
            s.execute("select.rect", json!({"x": 4, "y": 4, "width": 16, "height": 16})).unwrap();
            s.execute("edit.fill", json!({"color": color})).unwrap();
        }
        s.execute("select.deselect", json!({})).unwrap();
        s.execute("animation.loop.set", json!({"mode": "loop", "from": 0, "to": 2})).unwrap();

        let gif_path = dir.path().join("burn_in_loop.gif");
        let burn_in = BurnInConfig::from_preset(BurnInPreset::FrameCounterOnly);
        let r = s
            .execute(
                "file.export.playblast",
                json!({
                    "path": gif_path.to_string_lossy(),
                    "format": "gif",
                    "from": 0,
                    "to": 8,
                    "burnIn": burn_in,
                }),
            )
            .expect("parallel gif burn-in export");
        assert_eq!(r["frames"], 9);
        assert_eq!(r["uniqueRendered"], 3, "3-frame live loop over 9 frames must render only 3 unique clean frames: {r}");
        let bytes = std::fs::read(&gif_path).expect("read gif");
        assert!(bytes.starts_with(b"GIF89a"), "output must be valid GIF89a");
        let mut frame_count = 0usize;
        let _ = photocraft_io::import_gif_frames("burn_in_loop.gif", &bytes, &mut |_doc, _delay| {
            frame_count += 1;
            Ok(())
        })
        .expect("decode exported GIF frames");
        assert_eq!(frame_count, 9, "exported GIF must contain all 9 ordered frames");
    }

    #[test]
    fn playblast_animates_and_deduplicates_precomp_without_video_layers() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 32, "height": 32, "background": "white"})).unwrap();
        s.execute("timeline.create", json!({"duration": 8, "fps": 24.0})).unwrap();
        s.execute("layer.videoLayers.newBlankVideoLayer", json!({})).unwrap();
        for (f, color) in [(0usize, "#ff0000"), (1, "#00ff00"), (2, "#0000ff"), (3, "#ffff00")] {
            s.execute("timeline.setFrame", json!({"frame": f})).unwrap();
            s.execute("select.rect", json!({"x": 4, "y": 4, "width": 12, "height": 12})).unwrap();
            s.execute("edit.fill", json!({"color": color})).unwrap();
        }
        s.execute("select.deselect", json!({})).unwrap();
        s.execute("layer.smartObjects.convertToPreComp", json!({})).unwrap();

        {
            let doc = &s.active().unwrap().doc;
            assert!(!doc.has_video_layers(), "parent document must have no direct VideoData layers");
            assert!(doc.has_animated_precomps(), "parent document must have an Animated Pre-Comp");
        }

        let seq_dir = dir.path().join("precomp_seq");
        let r = s
            .execute(
                "file.export.playblast",
                json!({
                    "path": seq_dir.to_string_lossy(),
                    "format": "png",
                    "from": 0,
                    "to": 7,
                }),
            )
            .expect("playblast png sequence for precomp");
        assert_eq!(r["frames"], 8);
        assert_eq!(r["uniqueRendered"], 4, "4-frame looped Pre-Comp over 8 frames must deduplicate to 4 unique renders: {r}");

        let stem = crate::video_cmds::safe_stem(&s.active().unwrap().doc.name);
        let f0 = photocraft_codecs::decode(&std::fs::read(seq_dir.join(format!("{stem}_0000.png"))).unwrap()).unwrap();
        let f1 = photocraft_codecs::decode(&std::fs::read(seq_dir.join(format!("{stem}_0001.png"))).unwrap()).unwrap();
        let f4 = photocraft_codecs::decode(&std::fs::read(seq_dir.join(format!("{stem}_0004.png"))).unwrap()).unwrap();
        assert_ne!(f0.data(), f1.data(), "frame 0 and frame 1 of Pre-Comp must differ");
        assert_eq!(f0.data(), f4.data(), "looped frame 4 must match frame 0 identically");
    }
}
