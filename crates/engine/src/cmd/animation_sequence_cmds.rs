//! Image sequence import commands (`animation.layer.importSequence` and `animation.cel.importSequence`).
//!
//! Uses natural filename ordering (`shot_2.png` before `shot_10.png`), pre-checks the `MAX_FRAMES`
//! ceiling before reading or decoding any bytes, decodes in parallel into RGBA8 with automatic
//! disk-spill maintenance so large sequences do not fail at a hard 2048 MiB RAM cap, and exposes
//! opt-in duplicate-hold and scale options.

use std::cmp::Ordering;
use std::path::Path;
use std::sync::Arc;

use photocraft_algo::transform::{Homography, Interp, warp_surface};
use photocraft_color::PixelFormat;
use photocraft_doc::{Cel, CelId, CelKind, LabelColor, Layer, LayerContent, LinkedSequence, Timeline, VideoData, VideoSource};
use photocraft_geom::Rect;
use photocraft_raster::Surface;
use serde_json::{Value, json};

use crate::commands::CommandSpec;
use crate::jobs::JobCtx;
use crate::{EngineError, Result, Session};

/// Soft memory threshold above which we emit a warning only if disk spill is disabled/paused.
const SOFT_RAM_WARNING_BYTES: u64 = 2 << 30;
/// Maximum single image file size read from disk per frame.
pub(crate) const MAX_SINGLE_FILE_BYTES: u64 = 512 << 20;
/// Parallel decode chunk size between `spill::maintain_budget()` sweeps.
const DECODE_CHUNK_SIZE: usize = 16;

fn bad(cmd: &str, msg: impl Into<String>) -> EngineError {
    EngineError::BadParams { cmd: cmd.into(), msg: msg.into() }
}

fn has_doc(s: &Session) -> std::result::Result<(), String> {
    s.active().map(|_| ()).ok_or_else(|| "no document".into())
}

fn has_video(s: &Session) -> std::result::Result<(), String> {
    match s.active() {
        Some(st) => match st.active_layer.and_then(|id| st.doc.layer(id)) {
            Some(l) if l.video.is_some() => Ok(()),
            _ => Err("select an animation layer".into()),
        },
        None => Err("no document".into()),
    }
}

fn cmp_digit_runs(ab: &[u8], i0: usize, i1: usize, bb: &[u8], j0: usize, j1: usize) -> Ordering {
    let mut mi = i0;
    while mi < i1 && ab[mi] == b'0' {
        mi += 1;
    }
    let mut nj = j0;
    while nj < j1 && bb[nj] == b'0' {
        nj += 1;
    }
    let (mt, nt) = (&ab[mi..i1], &bb[nj..j1]);
    mt.len().cmp(&nt.len()).then_with(|| mt.cmp(nt))
}

/// Natural comparison so digit runs sort numerically (`shot_2.png` < `shot_10.png`).
pub fn natural_cmp(a: &str, b: &str) -> Ordering {
    let (ab, bb) = (a.as_bytes(), b.as_bytes());
    let (mut i, mut j) = (0usize, 0usize);
    while i < ab.len() && j < bb.len() {
        if ab[i].is_ascii_digit() && bb[j].is_ascii_digit() {
            let i0 = i;
            while i < ab.len() && ab[i].is_ascii_digit() {
                i += 1;
            }
            let j0 = j;
            while j < bb.len() && bb[j].is_ascii_digit() {
                j += 1;
            }
            match cmp_digit_runs(ab, i0, i, bb, j0, j) {
                Ordering::Equal => continue,
                o => return o,
            }
        }
        let (Some(c), Some(d)) = (a[i..].chars().next(), b[j..].chars().next()) else {
            break;
        };
        i += c.len_utf8();
        j += d.len_utf8();
        let ord = if c.is_ascii() && d.is_ascii() {
            c.to_ascii_lowercase().cmp(&d.to_ascii_lowercase())
        } else {
            c.to_lowercase().cmp(d.to_lowercase())
        };
        if ord != Ordering::Equal {
            return ord;
        }
    }
    match (i < ab.len(), j < bb.len()) {
        (false, true) => Ordering::Less,
        (true, false) => Ordering::Greater,
        _ => a.cmp(b),
    }
}

fn path_filename(s: &str) -> &str {
    s.rsplit(['/', '\\']).next().unwrap_or(s)
}

fn sort_paths_naturally(paths: &mut [String]) {
    paths.sort_by(|a, b| {
        let fa = path_filename(a);
        let fb = path_filename(b);
        natural_cmp(fa, fb).then_with(|| natural_cmp(a, b))
    });
}

fn is_supported_seq_image(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    ext.eq_ignore_ascii_case("png")
        || ext.eq_ignore_ascii_case("jpg")
        || ext.eq_ignore_ascii_case("jpeg")
        || ext.eq_ignore_ascii_case("webp")
        || ext.eq_ignore_ascii_case("bmp")
        || ext.eq_ignore_ascii_case("tga")
        || ext.eq_ignore_ascii_case("tif")
        || ext.eq_ignore_ascii_case("tiff")
        || ext.eq_ignore_ascii_case("gif")
}

enum SequenceSourceInput {
    Folder(String),
    Paths(Vec<String>),
}

#[cfg(not(target_arch = "wasm32"))]
fn read_folder_sequence_paths_with_ctx(
    cmd: &str,
    folder: &str,
    ctx: Option<&JobCtx>,
) -> Result<(Vec<String>, Option<String>)> {
    let dir = Path::new(folder);
    if !dir.is_dir() {
        return Err(bad(cmd, format!("`folder` is not a readable directory: `{folder}`")));
    }
    let entries = std::fs::read_dir(dir).map_err(|e| EngineError::Other(format!("read folder `{folder}`: {e}")))?;
    let mut out = Vec::new();
    for (scanned, entry) in entries.enumerate() {
        if scanned.is_multiple_of(256) && ctx.is_some_and(JobCtx::cancelled) {
            return Err(EngineError::Cancelled);
        }
        let entry = entry.map_err(|e| EngineError::Other(format!("read folder `{folder}`: {e}")))?;
        let path = entry.path();
        if !is_supported_seq_image(&path) {
            continue;
        }
        let is_file = entry
            .file_type()
            .map(|ft| ft.is_file() || (ft.is_symlink() && path.is_file()))
            .unwrap_or_else(|_| path.is_file());
        if is_file {
            if out.len() >= photocraft_doc::video::MAX_FRAMES {
                return Err(bad(
                    cmd,
                    format!("folder `{folder}` exceeds the {} frame limit", photocraft_doc::video::MAX_FRAMES),
                ));
            }
            out.push(path.to_string_lossy().into_owned());
        }
    }
    if ctx.is_some_and(JobCtx::cancelled) {
        return Err(EngineError::Cancelled);
    }
    if out.is_empty() {
        return Err(bad(cmd, format!("no supported images found in `{folder}`")));
    }
    sort_paths_naturally(&mut out);
    let hint = dir.file_name().and_then(|n| n.to_str()).map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
    Ok((out, hint))
}

#[cfg(target_arch = "wasm32")]
fn read_folder_sequence_paths_with_ctx(
    _cmd: &str,
    _folder: &str,
    _ctx: Option<&JobCtx>,
) -> Result<(Vec<String>, Option<String>)> {
    Err(EngineError::Other("reading image sequence folders from disk is unavailable on the web".into()))
}

fn parse_source_input(cmd: &str, p: &Value) -> Result<SequenceSourceInput> {
    if !matches!(p, Value::Object(_)) {
        return Err(bad(cmd, "expected a JSON object"));
    }
    if let Some(folder_val) = p.get("folder").filter(|v| !v.is_null()) {
        let folder = folder_val
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| bad(cmd, "`folder` must be a non-empty directory path"))?;
        return Ok(SequenceSourceInput::Folder(folder.to_string()));
    }
    let items = p.get("paths").and_then(Value::as_array).ok_or_else(|| bad(cmd, "`paths` must be a non-empty array of strings"))?;
    if items.is_empty() || items.len() > photocraft_doc::video::MAX_FRAMES {
        return Err(bad(cmd, format!("`paths` must contain 1..={} paths", photocraft_doc::video::MAX_FRAMES)));
    }
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let s = item
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| bad(cmd, "every path in `paths` must be a non-empty string"))?;
        out.push(s.to_string());
    }
    Ok(SequenceSourceInput::Paths(out))
}

fn resolve_sequence_source_with_ctx(
    cmd: &str,
    source: SequenceSourceInput,
    ctx: Option<&JobCtx>,
) -> Result<(Vec<String>, Option<String>)> {
    match source {
        SequenceSourceInput::Folder(folder) => read_folder_sequence_paths_with_ctx(cmd, &folder, ctx),
        SequenceSourceInput::Paths(mut paths) => {
            if ctx.is_some_and(JobCtx::cancelled) {
                return Err(EngineError::Cancelled);
            }
            sort_paths_naturally(&mut paths);
            Ok((paths, None))
        }
    }
}

fn parse_source_paths(cmd: &str, p: &Value) -> Result<(Vec<String>, Option<String>)> {
    let source = parse_source_input(cmd, p)?;
    resolve_sequence_source_with_ctx(cmd, source, None)
}

fn split_base_dir_and_files(paths: &[String]) -> (String, Vec<String>) {
    let Some(first) = paths.first() else {
        return (String::new(), Vec::new());
    };
    let Some(base) = Path::new(first).parent().filter(|p| !p.as_os_str().is_empty()) else {
        return (String::new(), paths.to_vec());
    };
    let mut rels = Vec::with_capacity(paths.len());
    for raw in paths {
        let path = Path::new(raw);
        let Some(parent) = path.parent() else {
            return (String::new(), paths.to_vec());
        };
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            return (String::new(), paths.to_vec());
        };
        if parent != base {
            return (String::new(), paths.to_vec());
        }
        rels.push(name.to_string());
    }
    (base.to_string_lossy().into_owned(), rels)
}

fn parse_step_mode(cmd: &str, p: &Value, timeline_step: u32) -> Result<usize> {
    match p.get("stepMode") {
        None | Some(Value::Null) => Ok(1),
        Some(Value::String(m)) if m == "ones" => Ok(1),
        Some(Value::String(m)) if m == "timelineStep" => Ok((timeline_step as usize).clamp(1, photocraft_doc::video::MAX_STEP as usize)),
        Some(v) => Err(bad(cmd, format!("`stepMode` must be \"ones\" or \"timelineStep\", got {v}"))),
    }
}

fn bool_opt(cmd: &str, p: &Value, key: &str, default: bool) -> Result<bool> {
    match p.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(b)) => Ok(*b),
        Some(v) => Err(bad(cmd, format!("`{key}` must be true or false, got {v}"))),
    }
}

fn parse_center_align(cmd: &str, p: &Value) -> Result<bool> {
    match p.get("align") {
        None | Some(Value::Null) => Ok(true),
        Some(Value::String(s)) if s == "center" => Ok(true),
        Some(Value::String(s)) if s == "topLeft" => Ok(false),
        Some(v) => Err(bad(cmd, format!("`align` must be \"center\" or \"topLeft\", got {v}"))),
    }
}

fn parse_scale_opt(cmd: &str, p: &Value) -> Result<f64> {
    match p.get("scale") {
        None | Some(Value::Null) => Ok(1.0),
        Some(v) => v
            .as_f64()
            .filter(|f| f.is_finite() && (0.05..=1.0).contains(f))
            .ok_or_else(|| bad(cmd, "`scale` must be a number in 0.05..=1.0")),
    }
}

fn parse_at_opt(cmd: &str, p: &Value) -> Result<Option<usize>> {
    match p.get("at").filter(|v| !v.is_null()) {
        None => Ok(None),
        Some(v) => v
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n <= photocraft_doc::video::MAX_FRAMES)
            .map(Some)
            .ok_or_else(|| bad(cmd, format!("`at` must be a whole frame number from 0 to {}, got {v}", photocraft_doc::video::MAX_FRAMES))),
    }
}

pub(crate) struct DecodedFrame {
    pub(crate) surface: Surface,
    hash: Option<[u8; 32]>,
}

struct LoadedSequence {
    frames: Vec<DecodedFrame>,
    warning: Option<String>,
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn img_to_rgba8(img: &photocraft_codecs::Image) -> Option<Vec<u8>> {
    use photocraft_codecs::{ChannelLayout, SampleType};
    if img.sample_type() != SampleType::U8 {
        return None;
    }
    let (w, h) = img.dimensions();
    let px_count = (w as usize).checked_mul(h as usize)?;
    let data = img.data();
    match img.layout() {
        ChannelLayout::Rgba => (data.len() == px_count * 4).then(|| data.to_vec()),
        ChannelLayout::Rgb => {
            if data.len() != px_count * 3 {
                return None;
            }
            let mut out = Vec::with_capacity(px_count * 4);
            for c in data.as_chunks::<3>().0 {
                out.extend_from_slice(&[c[0], c[1], c[2], 255]);
            }
            Some(out)
        }
        ChannelLayout::Gray => {
            if data.len() != px_count {
                return None;
            }
            let mut out = Vec::with_capacity(px_count * 4);
            for &g in data {
                out.extend_from_slice(&[g, g, g, 255]);
            }
            Some(out)
        }
        ChannelLayout::GrayA => {
            if data.len() != px_count * 2 {
                return None;
            }
            let mut out = Vec::with_capacity(px_count * 4);
            for ga in data.as_chunks::<2>().0 {
                out.extend_from_slice(&[ga[0], ga[0], ga[0], ga[1]]);
            }
            Some(out)
        }
        _ => None,
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn sample_box_rgba8(src: &[u8], sw: usize, sh: usize, fx0: f64, fx1: f64, fy0: f64, fy1: f64) -> [u8; 4] {
    let max_x = sw.saturating_sub(1);
    let max_y = sh.saturating_sub(1);
    let sy0 = (fy0.floor().max(0.0) as usize).min(max_y);
    let sy1 = ((fy1.ceil().max(1.0) as usize).saturating_sub(1)).min(max_y);
    let sx0 = (fx0.floor().max(0.0) as usize).min(max_x);
    let sx1 = ((fx1.ceil().max(1.0) as usize).saturating_sub(1)).min(max_x);

    let mut total_w = 0.0f64;
    let mut sum_a = 0.0f64;
    let mut sum_r = 0.0f64;
    let mut sum_g = 0.0f64;
    let mut sum_b = 0.0f64;

    for sy in sy0..=sy1 {
        let wy = ((sy as f64 + 1.0).min(fy1) - (sy as f64).max(fy0)).max(0.0);
        if wy <= 0.0 {
            continue;
        }
        for sx in sx0..=sx1 {
            let wx = ((sx as f64 + 1.0).min(fx1) - (sx as f64).max(fx0)).max(0.0);
            let area_w = wx * wy;
            if area_w <= 0.0 {
                continue;
            }
            let idx = (sy * sw + sx) * 4;
            let Some(&[r, g, b, a_u8]) = src.get(idx..idx + 4) else {
                continue;
            };
            let color_w = area_w * (f64::from(a_u8) / 255.0);
            total_w += area_w;
            sum_a += color_w;
            sum_r += f64::from(r) * color_w;
            sum_g += f64::from(g) * color_w;
            sum_b += f64::from(b) * color_w;
        }
    }

    if total_w <= 1e-12 {
        return [0, 0, 0, 0];
    }
    let out_a = ((sum_a / total_w) * 255.0).round().clamp(0.0, 255.0) as u8;
    if sum_a > 1e-9 {
        let out_r = (sum_r / sum_a).round().clamp(0.0, 255.0) as u8;
        let out_g = (sum_g / sum_a).round().clamp(0.0, 255.0) as u8;
        let out_b = (sum_b / sum_a).round().clamp(0.0, 255.0) as u8;
        [out_r, out_g, out_b, out_a]
    } else {
        [0, 0, 0, 0]
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn downscale_rgba8(w: u32, h: u32, src: &[u8], scale: f64) -> (u32, u32, Vec<u8>) {
    if w == 0 || h == 0 || scale >= 0.999 {
        return (w, h, src.to_vec());
    }
    let nw = ((f64::from(w) * scale).round() as u32).max(1);
    let nh = ((f64::from(h) * scale).round() as u32).max(1);
    let mut out = Vec::with_capacity((nw as usize) * (nh as usize) * 4);
    let (sw, sh) = (w as usize, h as usize);
    let scale_x = f64::from(w) / f64::from(nw);
    let scale_y = f64::from(h) / f64::from(nh);
    for dy in 0..nh {
        let fy0 = f64::from(dy) * scale_y;
        let fy1 = f64::from(dy + 1) * scale_y;
        for dx in 0..nw {
            let fx0 = f64::from(dx) * scale_x;
            let fx1 = f64::from(dx + 1) * scale_x;
            out.extend_from_slice(&sample_box_rgba8(src, sw, sh, fx0, fx1, fy0, fy1));
        }
    }
    (nw, nh, out)
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn center_offset(w: u32, h: u32, doc_size: photocraft_geom::Size, center_align: bool) -> (i32, i32) {
    if center_align && (w != doc_size.width || h != doc_size.height) {
        ((doc_size.width as i32 - w as i32) / 2, (doc_size.height as i32 - h as i32) / 2)
    } else {
        (0, 0)
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[allow(clippy::too_many_arguments)]
fn decode_fast_rgba8(
    bytes: &[u8],
    path: &Path,
    target_fmt: PixelFormat,
    doc_size: photocraft_geom::Size,
    center_align: bool,
    scale: f64,
    hash_content: bool,
    doc_is_srgb: bool,
) -> Option<DecodedFrame> {
    if target_fmt != PixelFormat::RGBA8 {
        return None;
    }
    let skip_ext = path.extension().is_some_and(|e| {
        e.eq_ignore_ascii_case("tga") || e.eq_ignore_ascii_case("tif") || e.eq_ignore_ascii_case("tiff")
    });
    if skip_ext {
        return None;
    }
    let img = photocraft_codecs::decode_with(bytes, &photocraft_codecs::DecodeOptions::default()).ok()?;
    if !crate::linked_seq_cache::icc_allows_fast_srgb(img.icc.as_deref(), doc_is_srgb) {
        return None;
    }
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 || u64::from(w) * u64::from(h) > photocraft_compose::MAX_RENDER_PIXELS {
        return None;
    }
    let rgba = img_to_rgba8(&img)?;
    let (fw, fh, rgba) = downscale_rgba8(w, h, &rgba, scale);
    let hash = hash_content.then(|| {
        let mut h = blake3::Hasher::new();
        h.update(&fw.to_le_bytes());
        h.update(&fh.to_le_bytes());
        h.update(&rgba);
        *h.finalize().as_bytes()
    });
    let (dx, dy) = center_offset(fw, fh, doc_size, center_align);
    let rect = Rect::new(dx, dy, dx.saturating_add(fw as i32), dy.saturating_add(fh as i32));
    let mut surface = Surface::from_interleaved(PixelFormat::RGBA8, rect, &rgba);
    surface.prune();
    Some(DecodedFrame { surface, hash })
}

#[cfg(not(target_arch = "wasm32"))]
fn hash_surface(surface: &Surface) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    let b = surface.content_bounds();
    hasher.update(&b.x0.to_le_bytes());
    hasher.update(&b.y0.to_le_bytes());
    hasher.update(&b.x1.to_le_bytes());
    hasher.update(&b.y1.to_le_bytes());
    for (tc, tile) in surface.tiles() {
        hasher.update(&tc.tx.to_le_bytes());
        hasher.update(&tc.ty.to_le_bytes());
        hasher.update(&tile.bytes());
    }
    *hasher.finalize().as_bytes()
}

#[cfg(not(target_arch = "wasm32"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_fallback(
    bytes: &[u8],
    path: &Path,
    opts: &photocraft_io::ImportOptions,
    cmd: &str,
    target_fmt: PixelFormat,
    doc_size: photocraft_geom::Size,
    center_align: bool,
    scale: f64,
    hash_content: bool,
) -> Result<DecodedFrame> {
    let name = path.to_string_lossy();
    let mut imported = crate::file_cmds::import_with_options(&name, bytes, opts)?;
    if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("tga")) {
        photocraft_io::tga_alpha_channel_to_transparency(&mut imported);
    }
    let mut surface = match imported.layers.as_slice() {
        [single]
            if single.visible
                && single.mask.is_none()
                && !photocraft_compose::effects::has_effects(single)
                && (single.opacity - 1.0).abs() < 1e-6 =>
        {
            if let LayerContent::Raster(s) = &single.content {
                s.try_convert(target_fmt).map_err(|e| EngineError::Other(e.to_string()))?
            } else {
                crate::file_cmds::flattened_checked(&imported, target_fmt, cmd)?
            }
        }
        _ => crate::file_cmds::flattened_checked(&imported, target_fmt, cmd)?,
    };
    if scale < 0.999 {
        let b = surface.content_bounds();
        if !b.is_empty() {
            let h = Homography([scale, 0.0, 0.0, 0.0, scale, 0.0, 0.0, 0.0, 1.0]);
            surface = warp_surface(&surface, b, &h, Interp::Bilinear)?;
        }
    }
    if center_align {
        let b = surface.content_bounds();
        if !b.is_empty() && (b.width() != doc_size.width || b.height() != doc_size.height) {
            let dx = (doc_size.width as i32 - b.width() as i32) / 2 - b.x0;
            let dy = (doc_size.height as i32 - b.height() as i32) / 2 - b.y0;
            if dx != 0 || dy != 0 {
                surface = crate::layer_multi_cmds::shift_surface(&surface, dx, dy);
            }
        }
    }
    let hash = hash_content.then(|| hash_surface(&surface));
    Ok(DecodedFrame { surface, hash })
}

#[derive(Clone, Copy)]
struct LoadSeqSpec {
    target_fmt: PixelFormat,
    doc_size: photocraft_geom::Size,
    center_align: bool,
    scale: f64,
    hash_content: bool,
    doc_is_srgb: bool,
}

#[cfg(not(target_arch = "wasm32"))]
fn load_sequence_surfaces_job(
    opts: &photocraft_io::ImportOptions,
    cmd: &str,
    paths: &[String],
    spec: LoadSeqSpec,
    ctx: &JobCtx,
) -> Result<LoadedSequence> {
    use rayon::prelude::*;

    let total = paths.len().max(1);
    let mut frames = Vec::with_capacity(paths.len());
    let mut kept_bytes = 0u64;

    for chunk in paths.chunks(DECODE_CHUNK_SIZE) {
        ctx.check()?;
        let decoded: Vec<Result<DecodedFrame>> = chunk
            .par_iter()
            .map(|path_str| {
                if ctx.cancelled() {
                    return Err(EngineError::Cancelled);
                }
                let path = Path::new(path_str);
                let bytes = crate::allocation::read_file_within(path, MAX_SINGLE_FILE_BYTES)
                    .map_err(|e| EngineError::Other(format!("read `{}`: {e}", path.display())))?;
                if let Some(fast) = decode_fast_rgba8(
                    &bytes,
                    path,
                    spec.target_fmt,
                    spec.doc_size,
                    spec.center_align,
                    spec.scale,
                    spec.hash_content,
                    spec.doc_is_srgb,
                ) {
                    return Ok(fast);
                }
                decode_fallback(
                    &bytes,
                    path,
                    opts,
                    cmd,
                    spec.target_fmt,
                    spec.doc_size,
                    spec.center_align,
                    spec.scale,
                    spec.hash_content,
                )
            })
            .collect();

        for item in decoded {
            let frame = item?;
            kept_bytes = kept_bytes.saturating_add(photocraft_raster::stored_tiles_bytes(
                frame.surface.tile_count() as u64,
                &frame.surface.format(),
            ));
            frames.push(frame);
        }
        photocraft_raster::spill::maintain_budget();
        let done = frames.len();
        ctx.progress(done as f32 / total as f32, &format!("Importing frame {done} / {total}..."));
    }

    let warning = if kept_bytes > SOFT_RAM_WARNING_BYTES {
        let spill_blocked = !photocraft_raster::spill::enabled()
            || photocraft_raster::spill::paused()
            || photocraft_raster::spill::last_error().is_some();
        spill_blocked.then(|| {
            let mb = kept_bytes >> 20;
            let detail = photocraft_raster::spill::last_error().unwrap_or_else(|| "scratch disk spill is disabled or paused".into());
            format!("Sequence uses {mb} MiB and {detail}; consider enabling a scratch disk with free space.")
        })
    } else {
        None
    };

    Ok(LoadedSequence { frames, warning })
}

#[cfg(target_arch = "wasm32")]
fn load_sequence_surfaces_job(
    _opts: &photocraft_io::ImportOptions,
    _cmd: &str,
    _paths: &[String],
    _spec: LoadSeqSpec,
    _ctx: &JobCtx,
) -> Result<LoadedSequence> {
    Err(EngineError::Other("reading image sequence paths from disk is unavailable on the web".into()))
}

fn push_sequence_cels(
    frames: Vec<DecodedFrame>,
    step: usize,
    auto_hold_duplicates: bool,
    push_fn: &mut impl FnMut(Surface) -> CelId,
) -> Vec<CelId> {
    let mut exposure = Vec::with_capacity(frames.len() * step);
    let mut prev: Option<([u8; 32], CelId)> = None;
    for frame in frames {
        let cid = if auto_hold_duplicates
            && let (Some(h), Some((ph, pcid))) = (frame.hash, prev)
            && h == ph
        {
            pcid
        } else {
            let new_cid = push_fn(frame.surface);
            if let Some(h) = frame.hash {
                prev = Some((h, new_cid));
            }
            new_cid
        };
        for _ in 0..step {
            exposure.push(cid);
        }
    }
    exposure
}

struct LinkedImportArgs {
    source: SequenceSourceInput,
    step: usize,
    at: usize,
    requested_at: Option<usize>,
    auto_extend: bool,
    center_align: bool,
    scale: f64,
    layer_name: Option<String>,
    target_fmt: PixelFormat,
    doc_size: photocraft_geom::Size,
    doc_is_srgb: bool,
    initial_timeline_cur: usize,
}

struct PreparedLinkedSequence {
    arc_seq: Arc<LinkedSequence>,
    image_count: usize,
    added_frames: usize,
    total_frames: usize,
    folder_hint: Option<String>,
}

fn validate_frame_bounds(cmd: &str, image_count: usize, step: usize, at: usize) -> Result<(usize, usize)> {
    let added_frames = image_count
        .checked_mul(step)
        .filter(|&n| (1..=photocraft_doc::video::MAX_FRAMES).contains(&n))
        .ok_or_else(|| bad(cmd, format!("sequence exceeds the {} frame limit", photocraft_doc::video::MAX_FRAMES)))?;
    let total_frames = at
        .checked_add(added_frames)
        .filter(|&n| n <= photocraft_doc::video::MAX_FRAMES)
        .ok_or_else(|| bad(cmd, format!("sequence exceeds the {} frame limit", photocraft_doc::video::MAX_FRAMES)))?;
    Ok((added_frames, total_frames))
}

fn import_linked_layer_sequence(s: &mut Session, cmd: &'static str, args: LinkedImportArgs) -> Result<Value> {
    let source = args.source;
    let step = args.step;
    let at = args.at;
    let requested_at = args.requested_at;
    let center_align = args.center_align;
    let scale = args.scale;
    let doc_size = args.doc_size;
    let target_fmt = args.target_fmt;
    let doc_is_srgb = args.doc_is_srgb;
    let initial_timeline_cur = args.initial_timeline_cur;
    let auto_extend = args.auto_extend;
    let custom_name = args.layer_name;

    crate::jobs::run(
        s,
        "Import Linked Image Sequence",
        true,
        move |ctx| {
            ctx.progress(0.0, "Scanning image sequence folder...");
            let (paths, folder_hint) = resolve_sequence_source_with_ctx(cmd, source, Some(ctx))?;
            let image_count = paths.len();
            let (added_frames, total_frames) = validate_frame_bounds(cmd, image_count, step, at)?;
            ctx.check()?;
            let (base_dir, files) = split_base_dir_and_files(&paths);
            let mut seq = LinkedSequence {
                base_dir,
                files,
                center_align,
                scale,
                transform: LinkedSequence::IDENTITY_TRANSFORM,
            };
            seq.sanitize();
            let arc_seq = Arc::new(seq);

            // Resolve which file index is shown at the resulting playhead so frame 0 / `at` renders immediately.
            ctx.progress(0.7, "Decoding first frame...");
            let shown_frame = if requested_at.is_some() { at } else { initial_timeline_cur };
            let initial_idx = if (at..at.saturating_add(added_frames)).contains(&shown_frame) {
                ((shown_frame - at) / step.max(1)).min(image_count.saturating_sub(1)) as u32
            } else {
                0
            };
            let _first_surface =
                crate::linked_seq_cache::resolve_linked_surface_srgb(&arc_seq, initial_idx, doc_size, target_fmt, 1, doc_is_srgb)?;
            ctx.progress(1.0, "Ready");
            Ok(PreparedLinkedSequence { arc_seq, image_count, added_frames, total_frames, folder_hint })
        },
        move |s, prep| {
            let PreparedLinkedSequence { arc_seq, image_count, added_frames, total_frames, folder_hint } = prep;
            let layer_name = custom_name.or(folder_hint);
            let layer_id = s.edit("Import Linked Image Sequence", move |doc, active| {
                crate::video_cmds::store(doc);
                let fmt = doc.pixel_format();
                if doc.timeline.is_none() {
                    doc.timeline = Some(Timeline::new(total_frames, 12.0));
                }
                let fps = doc.timeline.as_ref().map_or(12.0, |t| t.fps);
                let mut cels = Vec::with_capacity(image_count.saturating_add(1));
                cels.push(Cel::blank(fmt));
                let mut exposure = Vec::with_capacity(at.saturating_add(added_frames));
                exposure.resize(at, CelId::EMPTY);
                for i in 0..image_count {
                    let cid = CelId(u32::try_from(cels.len()).unwrap_or(u32::MAX));
                    cels.push(Cel {
                        surface: Surface::new(fmt),
                        label: LabelColor::None,
                        kind: CelKind::Key,
                        linked_index: Some(u32::try_from(i).unwrap_or(u32::MAX)),
                    });
                    for _ in 0..step {
                        exposure.push(cid);
                    }
                }
                let mut v = VideoData::from_cels(cels, exposure, fps);
                v.source = VideoSource::Blank;
                v.original_frames = None;
                v.linked = Some(Arc::clone(&arc_seq));

                let mut sync_len = None;
                if let Some(t) = &mut doc.timeline {
                    if auto_extend {
                        let old = t.duration;
                        crate::video_cmds::grow_duration(t, total_frames);
                        if t.duration > old {
                            sync_len = Some(t.duration);
                        }
                    }
                    if v.len() < t.duration {
                        v.resize(t.duration, fmt);
                    }
                    if requested_at.is_some() {
                        t.current = at.min(t.duration.saturating_sub(1));
                        t.clamp();
                    }
                }
                if let Some(len) = sync_len {
                    crate::video_cmds::sync_other_video_lengths(doc, len);
                }

                let name = layer_name.unwrap_or_else(|| doc.next_layer_name("Sequence"));
                let mut layer = Layer::raster(name, fmt);
                layer.video = Some(v);
                let id = crate::layer_place::insert_new(doc, *active, layer, crate::layer_place::Place::AutoEditable);
                *active = Some(id);
                crate::video_cmds::sync(doc);
                Ok(id)
            })?;

            Ok(json!({
                "layer": layer_id.0,
                "at": at,
                "images": image_count,
                "frames": added_frames,
                "step": step,
                "linked": true,
            }))
        },
    )
}

struct EmbeddedLayerApplyArgs {
    at: usize,
    requested_at: Option<usize>,
    added_frames: usize,
    step: usize,
    total_frames: usize,
    auto_extend: bool,
    auto_hold: bool,
    custom_name: Option<String>,
}

fn apply_embedded_layer_sequence(s: &mut Session, loaded: LoadedSequence, args: EmbeddedLayerApplyArgs) -> Result<Value> {
    let image_count = loaded.frames.len();
    let warning = loaded.warning;
    let frames = loaded.frames;
    let layer_id = s.edit("Import Image Sequence Layer", move |doc, active| {
        crate::video_cmds::store(doc);
        let fmt = doc.pixel_format();
        if doc.timeline.is_none() {
            doc.timeline = Some(Timeline::new(args.total_frames, 12.0));
        }
        let fps = doc.timeline.as_ref().map_or(12.0, |t| t.fps);
        let mut cels = vec![Cel::blank(fmt)];
        let mut exposure = Vec::with_capacity(args.at.saturating_add(args.added_frames));
        exposure.resize(args.at, CelId::EMPTY);
        let mut seq_exposure = push_sequence_cels(frames, args.step, args.auto_hold, &mut |surf| {
            let cid = CelId(u32::try_from(cels.len()).unwrap_or(u32::MAX));
            cels.push(Cel::from_surface(surf));
            cid
        });
        exposure.append(&mut seq_exposure);
        let mut v = VideoData::from_cels(cels, exposure, fps);
        v.source = VideoSource::Blank;
        v.original_frames = None;

        let mut sync_len = None;
        if let Some(t) = &mut doc.timeline {
            if args.auto_extend {
                let old = t.duration;
                crate::video_cmds::grow_duration(t, args.total_frames);
                if t.duration > old {
                    sync_len = Some(t.duration);
                }
            }
            if v.len() < t.duration {
                v.resize(t.duration, fmt);
            }
            if args.requested_at.is_some() {
                t.current = args.at.min(t.duration.saturating_sub(1));
                t.clamp();
            }
        }
        if let Some(len) = sync_len {
            crate::video_cmds::sync_other_video_lengths(doc, len);
        }

        let name = args.custom_name.unwrap_or_else(|| doc.next_layer_name("Sequence"));
        let mut layer = Layer::raster(name, fmt);
        layer.video = Some(v);
        let id = crate::layer_place::insert_new(doc, *active, layer, crate::layer_place::Place::AutoEditable);
        *active = Some(id);
        crate::video_cmds::sync(doc);
        Ok(id)
    })?;

    let mut out = json!({
        "layer": layer_id.0,
        "at": args.at,
        "images": image_count,
        "frames": args.added_frames,
        "step": args.step,
    });
    if let Some(w) = warning {
        out["warning"] = json!(w);
    }
    Ok(out)
}

fn parse_optional_name(cmd: &str, p: &Value) -> Result<Option<String>> {
    match p.get("name") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(name)) if !name.trim().is_empty() => Ok(Some(name.trim().to_string())),
        Some(v) => Err(bad(cmd, format!("`name` must be a non-empty string, got {v}"))),
    }
}

fn import_layer_sequence(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.layer.importSequence";
    let source = parse_source_input(cmd, p)?;
    let linked = bool_opt(cmd, p, "linked", false)?;
    let auto_extend = bool_opt(cmd, p, "autoExtendTimeline", true)?;
    let auto_hold = bool_opt(cmd, p, "autoHoldDuplicates", false)?;
    let scale = parse_scale_opt(cmd, p)?;
    let requested_at = parse_at_opt(cmd, p)?;
    let center_align = parse_center_align(cmd, p)?;
    let custom_name = parse_optional_name(cmd, p)?;

    let (target_fmt, doc_size, doc_is_srgb, timeline_step, timeline_cur) = {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        let f = st.doc.pixel_format();
        let step = st.doc.timeline.as_ref().map_or(1, |t| t.step);
        let cur = st.doc.timeline.as_ref().map_or(0, |t| t.current);
        (
            PixelFormat::new(f.mode, f.sample, true),
            st.doc.size,
            crate::linked_seq_cache::doc_is_srgb(&st.doc),
            step,
            cur,
        )
    };
    let step = parse_step_mode(cmd, p, timeline_step)?;
    let at = requested_at.unwrap_or(0);

    if linked {
        return import_linked_layer_sequence(
            s,
            cmd,
            LinkedImportArgs {
                source,
                step,
                at,
                requested_at,
                auto_extend,
                center_align,
                scale,
                layer_name: custom_name,
                target_fmt,
                doc_size,
                doc_is_srgb,
                initial_timeline_cur: timeline_cur,
            },
        );
    }

    let opts = crate::jobs::import_options(s.prefs());
    let spec = LoadSeqSpec { target_fmt, doc_size, center_align, scale, hash_content: auto_hold, doc_is_srgb };
    crate::jobs::run(
        s,
        "Import Image Sequence Layer",
        true,
        move |ctx| {
            ctx.progress(0.0, "Scanning image sequence folder...");
            let (paths, folder_hint) = resolve_sequence_source_with_ctx(cmd, source, Some(ctx))?;
            let (added_frames, total_frames) = validate_frame_bounds(cmd, paths.len(), step, at)?;
            let loaded = load_sequence_surfaces_job(&opts, cmd, &paths, spec, ctx)?;
            Ok((loaded, added_frames, total_frames, folder_hint))
        },
        move |s, (loaded, added_frames, total_frames, folder_hint)| {
            apply_embedded_layer_sequence(
                s,
                loaded,
                EmbeddedLayerApplyArgs {
                    at,
                    requested_at,
                    added_frames,
                    step,
                    total_frames,
                    auto_extend,
                    auto_hold,
                    custom_name: custom_name.or(folder_hint),
                },
            )
        },
    )
}

struct EmbeddedCelApplyArgs {
    at: usize,
    total_added: usize,
    step: usize,
    auto_hold: bool,
    replace_mode: bool,
    mode_label: String,
}

fn apply_embedded_cel_sequence(s: &mut Session, loaded: LoadedSequence, args: EmbeddedCelApplyArgs) -> Result<Value> {
    let image_count = loaded.frames.len();
    let warning = loaded.warning;
    let frames = loaded.frames;
    let at = args.at;
    let total_added = args.total_added;
    let layer_frames = s.edit("Import Image Sequence into Cels", move |doc, active| {
        crate::video_cmds::store(doc);
        let fmt = doc.pixel_format();
        let id = active.ok_or(EngineError::NoDocument)?;
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        let v = layer.video.as_mut().ok_or_else(no_cels_err)?;
        let new_ids = push_sequence_cels(frames, args.step, args.auto_hold, &mut |surf| v.push_cel(Cel::from_surface(surf)));
        if args.replace_mode {
            let needed = at.saturating_add(total_added);
            if needed > v.len() {
                v.resize(needed, fmt);
            }
            for (offset, cid) in new_ids.into_iter().enumerate() {
                if let Some(slot) = v.exposure.get_mut(at + offset) {
                    *slot = cid;
                }
            }
            v.compact();
            v.touch();
        } else {
            let pos = at.min(v.len());
            v.exposure.splice(pos..pos, new_ids);
            if let Some(orig) = &mut v.original_frames {
                let opos = pos.min(orig.len());
                orig.splice(opos..opos, std::iter::repeat_n(Surface::new(fmt), total_added));
            }
            v.touch();
        }
        let n = v.len();
        let mut sync_len = None;
        if let Some(t) = &mut doc.timeline {
            let old = t.duration;
            crate::video_cmds::grow_duration(t, n);
            if t.duration > old {
                sync_len = Some(t.duration);
            }
            t.current = at.min(t.duration.saturating_sub(1));
            t.clamp();
        }
        if let Some(len) = sync_len {
            crate::video_cmds::sync_other_video_lengths(doc, len);
        }
        crate::video_cmds::sync(doc);
        Ok(n)
    })?;

    let mut out = json!({
        "at": at,
        "images": image_count,
        "insertedFrames": total_added,
        "frames": layer_frames,
        "mode": args.mode_label,
        "step": args.step,
    });
    if let Some(w) = warning {
        out["warning"] = json!(w);
    }
    Ok(out)
}

fn import_cel_sequence(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.cel.importSequence";
    let (paths, _) = parse_source_paths(cmd, p)?;
    if bool_opt(cmd, p, "linked", false)? {
        return Err(bad(cmd, "`linked` streaming is supported only on `animation.layer.importSequence`"));
    }
    let mode = match p.get("mode") {
        None | Some(Value::Null) => "insert",
        Some(Value::String(m)) if m == "insert" || m == "replace" => m.as_str(),
        Some(v) => return Err(bad(cmd, format!("`mode` must be \"insert\" or \"replace\", got {v}"))),
    };
    let requested_at = parse_at_opt(cmd, p)?;
    let auto_hold = bool_opt(cmd, p, "autoHoldDuplicates", false)?;
    let scale = parse_scale_opt(cmd, p)?;

    let center_align = parse_center_align(cmd, p)?;
    let (target_fmt, doc_size, doc_is_srgb, timeline_step, at, v_len) = {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        let active_id = st.active_layer.ok_or_else(|| bad(cmd, "select an animation layer"))?;
        let layer = st.doc.layer(active_id).ok_or(EngineError::NoLayer(active_id))?;
        let v = layer.video.as_ref().ok_or_else(no_cels_err)?;
        let cur = st.doc.timeline.as_ref().map_or(0, |t| t.current).min(v.len().saturating_sub(1));
        let at = requested_at.unwrap_or(cur);
        let f = st.doc.pixel_format();
        let step = st.doc.timeline.as_ref().map_or(1, |t| t.step);
        (
            PixelFormat::new(f.mode, f.sample, true),
            st.doc.size,
            crate::linked_seq_cache::doc_is_srgb(&st.doc),
            step,
            at,
            v.len(),
        )
    };

    let step = parse_step_mode(cmd, p, timeline_step)?;
    let total_added = paths
        .len()
        .checked_mul(step)
        .filter(|&n| (1..=photocraft_doc::video::MAX_FRAMES).contains(&n))
        .ok_or_else(|| bad(cmd, format!("sequence exceeds the {} frame limit", photocraft_doc::video::MAX_FRAMES)))?;

    if mode == "insert" {
        if at > v_len {
            return Err(bad(cmd, format!("frame {at} is outside the layer's {v_len} frames")));
        }
        if v_len.checked_add(total_added).is_none_or(|n| n > photocraft_doc::video::MAX_FRAMES) {
            return Err(bad(cmd, format!("a video layer is limited to {} frames", photocraft_doc::video::MAX_FRAMES)));
        }
    } else if at.checked_add(total_added).is_none_or(|n| n > photocraft_doc::video::MAX_FRAMES) {
        return Err(bad(cmd, format!("a video layer is limited to {} frames", photocraft_doc::video::MAX_FRAMES)));
    }

    let opts = crate::jobs::import_options(s.prefs());
    let spec = LoadSeqSpec { target_fmt, doc_size, center_align, scale, hash_content: auto_hold, doc_is_srgb };
    let apply_args = EmbeddedCelApplyArgs {
        at,
        total_added,
        step,
        auto_hold,
        replace_mode: mode == "replace",
        mode_label: mode.to_string(),
    };
    crate::jobs::run(
        s,
        "Import Image Sequence into Cels",
        true,
        move |ctx| load_sequence_surfaces_job(&opts, cmd, &paths, spec, ctx),
        move |s, loaded| apply_embedded_cel_sequence(s, loaded, apply_args),
    )
}

fn set_preview_quality(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.setPreviewQuality";
    let raw = p
        .get("quality")
        .and_then(Value::as_str)
        .ok_or_else(|| bad(cmd, "`quality` must be \"full\", \"half\", or \"quarter\""))?;
    let quality = crate::linked_seq_cache::PreviewQuality::parse(raw)
        .ok_or_else(|| bad(cmd, format!("`quality` must be \"full\", \"half\", or \"quarter\", got `{raw}`")))?;
    crate::linked_seq_cache::set_preview_quality(quality);
    crate::video_cmds::resync_linked_after_quality_change(s);
    Ok(json!({ "quality": quality.as_str(), "divisor": quality.divisor() }))
}

fn no_cels_err() -> EngineError {
    EngineError::BadParams { cmd: "animation.cel.importSequence".into(), msg: "the active layer has no cels; select an animation layer".into() }
}

macro_rules! spec {
    ($id:expr, $label:expr, $params:expr, $en:expr, $run:expr) => {
        CommandSpec { id: $id, label: $label, menu: &[], shortcut: None, params: $params, enabled: $en, journal: true, run: $run }
    };
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        spec!(
            "animation.layer.importSequence",
            "Import Image Sequence Layer",
            r#"{paths?:[str], folder?:str, linked?:false, stepMode?:"ones"|"timelineStep", autoExtendTimeline?:true, autoHoldDuplicates?:false, scale?:1.0, at?:0, name?:str} → {layer, at, images, frames, step, linked?}"#,
            has_doc,
            |s, p| import_layer_sequence(s, p)
        ),
        spec!(
            "animation.cel.importSequence",
            "Import Image Sequence into Layer",
            r#"{paths?:[str], folder?:str, mode?:"insert"|"replace", stepMode?:"ones"|"timelineStep", autoHoldDuplicates?:false, scale?:1.0, at?:current} → {at, images, insertedFrames, frames, mode, step}"#,
            has_video,
            |s, p| import_cel_sequence(s, p)
        ),
        CommandSpec {
            id: "animation.setPreviewQuality",
            label: "Set Preview Quality",
            menu: &[],
            shortcut: None,
            params: r#"{quality:"full"|"half"|"quarter"} → {quality, divisor}"#,
            enabled: has_doc,
            journal: false,
            run: |s, p| set_preview_quality(s, p),
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use photocraft_doc::LayerId;
    use std::path::PathBuf;

    fn write_test_png(dir: &Path, name: &str, rgba: [u8; 4]) -> PathBuf {
        let path = dir.join(name);
        let mut doc = photocraft_doc::Document::new("", photocraft_doc::Size::new(4, 4), photocraft_color::ColorMode::Rgb, photocraft_color::SampleType::U8);
        let mut layer = Layer::raster("Layer 1", PixelFormat::RGBA8);
        if let Some(s) = layer.surface_mut() {
            s.fill_rect(
                photocraft_geom::Rect::new(0, 0, 4, 4),
                &rgba.map(|v| f32::from(v) / 255.0),
            );
        }
        doc.layers.push(layer);
        let bytes = photocraft_io::export(&doc, "frame.png", &Default::default()).unwrap().bytes;
        std::fs::write(&path, bytes).unwrap();
        path
    }

    #[test]
    fn natural_cmp_orders_numeric_suffixes_numerically() {
        let mut items = vec![
            "shot_10.png".to_string(),
            "shot_2.png".to_string(),
            "shot_1.png".to_string(),
            "shot_11.png".to_string(),
        ];
        sort_paths_naturally(&mut items);
        assert_eq!(items, vec!["shot_1.png", "shot_2.png", "shot_10.png", "shot_11.png"]);
    }

    #[test]
    fn natural_cmp_handles_leading_zeros_case_mixed_paths_and_unicode() {
        assert_eq!(natural_cmp("frame_002.png", "frame_10.png"), Ordering::Less);
        assert_eq!(natural_cmp("frame_01.png", "frame_1.png"), Ordering::Less);
        assert_eq!(natural_cmp("frame_1.png", "frame_01.png"), Ordering::Greater);
        assert_eq!(natural_cmp("000", "0"), Ordering::Greater);
        assert_eq!(natural_cmp("Frame_2.PNG", "frame_10.png"), Ordering::Less);
        assert_eq!(natural_cmp("A.png", "a.png"), Ordering::Less);
        assert_eq!(natural_cmp("", ""), Ordering::Equal);
        assert_eq!(natural_cmp("", "a"), Ordering::Less);
        assert_eq!(natural_cmp("a", ""), Ordering::Greater);
        assert_eq!(natural_cmp("مشهد_2.png", "مشهد_10.png"), Ordering::Less);
        assert_eq!(natural_cmp("Ä_2.png", "ä_10.png"), Ordering::Less);

        let mut paths = vec![
            r"C:\shots\b\frame_10.png".to_string(),
            r"C:\shots\a\frame_002.png".to_string(),
            "/shots/a/frame_2.png".to_string(),
            "/shots/b/frame_1.png".to_string(),
        ];
        sort_paths_naturally(&mut paths);
        assert_eq!(
            paths,
            vec![
                "/shots/b/frame_1.png",
                r"C:\shots\a\frame_002.png",
                "/shots/a/frame_2.png",
                r"C:\shots\b\frame_10.png",
            ]
        );
    }

    #[test]
    fn import_sequence_creates_editable_layer_and_supports_cel_insert_replace() {
        let dir = std::env::temp_dir().join(format!("photocraft-seq-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let p2 = write_test_png(&dir, "frame_2.png", [0, 255, 0, 255]);
        let p10 = write_test_png(&dir, "frame_10.png", [0, 0, 255, 255]);
        let p1 = write_test_png(&dir, "frame_1.png", [255, 0, 0, 255]);

        let mut s = Session::new();
        s.execute("file.new", json!({"width": 8, "height": 8, "background": "transparent"})).unwrap();
        s.execute("timeline.create", json!({"duration": 4, "fps": 12.0})).unwrap();
        s.execute("layer.videoLayers.newBlankVideoLayer", json!({})).unwrap();
        s.execute("animation.setStep", json!({"step": 2})).unwrap();

        let paths = vec![
            p10.to_string_lossy().into_owned(),
            p2.to_string_lossy().into_owned(),
            p1.to_string_lossy().into_owned(),
        ];
        let r = s
            .execute("animation.layer.importSequence", json!({"paths": paths, "stepMode": "timelineStep"}))
            .unwrap();
        assert_eq!(r["images"], 3);
        assert_eq!(r["frames"], 6);
        assert_eq!(r["step"], 2);
        let id = LayerId(r["layer"].as_u64().unwrap());
        let layer = s.active().unwrap().doc.layer(id).unwrap();
        let v = layer.video.as_ref().unwrap();
        assert_eq!(v.len(), 6);
        // 4x4 images are centered onto the 8x8 canvas by default: (2..6, 2..6).
        // Frame 0..2 = red (frame_1), 2..4 = green (frame_2), 4..6 = blue (frame_10)
        assert!(v.frame(0).unwrap().rgba(0, 0)[3] < 0.05, "margin around centered image is transparent");
        assert!(v.frame(0).unwrap().rgba(3, 3)[0] > 0.9);
        assert!(v.frame(2).unwrap().rgba(3, 3)[1] > 0.9);
        assert!(v.frame(4).unwrap().rgba(3, 3)[2] > 0.9);

        // Insert 1 image into the current layer at frame 1.
        let ins = s
            .execute(
                "animation.cel.importSequence",
                json!({"paths": [p1.to_string_lossy().into_owned()], "mode": "insert", "at": 1}),
            )
            .unwrap();
        assert_eq!(ins["frames"], 7);

        // Hostile inputs fail before reading disk.
        assert!(s.execute("animation.layer.importSequence", json!({"paths": []})).is_err());
        assert!(s.execute("animation.layer.importSequence", json!({"paths": [p1.to_string_lossy().into_owned()], "stepMode": "bad"})).is_err());
        assert!(s.execute("animation.cel.importSequence", json!({"paths": [p1.to_string_lossy().into_owned()], "mode": "bad"})).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn import_layer_sequence_at_target_frame_preserves_leading_empty_slots() {
        let dir = std::env::temp_dir().join(format!("photocraft-seq-at-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let p1 = write_test_png(&dir, "a.png", [255, 0, 0, 255]);
        let p2 = write_test_png(&dir, "b.png", [0, 255, 0, 255]);

        let mut s = Session::new();
        s.execute("file.new", json!({"width": 8, "height": 8, "background": "transparent"})).unwrap();
        s.execute("timeline.create", json!({"duration": 6, "fps": 12.0})).unwrap();

        let paths = vec![p1.to_string_lossy().into_owned(), p2.to_string_lossy().into_owned()];
        let r = s.execute("animation.layer.importSequence", json!({"paths": paths, "at": 15})).unwrap();
        assert_eq!(r["at"], 15);
        assert_eq!(r["frames"], 2);
        let st = s.active().unwrap();
        let id = LayerId(r["layer"].as_u64().unwrap());
        let v = st.doc.layer(id).unwrap().video.as_ref().unwrap();
        assert_eq!(v.len(), 17);
        for f in 0..15 {
            assert!(v.cel_at(f).unwrap().is_empty(), "frame {f} must stay blank before target frame 15");
        }
        assert!(!v.cel_at(15).unwrap().is_empty());
        assert!(v.frame(15).unwrap().rgba(3, 3)[0] > 0.9);
        assert!(v.frame(16).unwrap().rgba(3, 3)[1] > 0.9);
        assert_eq!(st.doc.timeline.as_ref().unwrap().current, 15);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn import_sequence_auto_hold_duplicates_reuses_cel_id_only_when_opted_in() {
        let dir = std::env::temp_dir().join(format!("photocraft-seq-hold-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let p1 = write_test_png(&dir, "f1.png", [255, 0, 0, 255]);
        let p2 = write_test_png(&dir, "f2.png", [255, 0, 0, 255]);
        let p3 = write_test_png(&dir, "f3.png", [0, 0, 255, 255]);

        let mut s = Session::new();
        s.execute("file.new", json!({"width": 8, "height": 8, "background": "transparent"})).unwrap();
        let paths = vec![
            p1.to_string_lossy().into_owned(),
            p2.to_string_lossy().into_owned(),
            p3.to_string_lossy().into_owned(),
        ];

        // Default (autoHoldDuplicates = false): creates distinct CelIds.
        let r_off = s.execute("animation.layer.importSequence", json!({"paths": paths.clone()})).unwrap();
        let v_off = s.active().unwrap().doc.layer(LayerId(r_off["layer"].as_u64().unwrap())).unwrap().video.as_ref().unwrap();
        assert_ne!(v_off.cel_at(0), v_off.cel_at(1), "default must not merge duplicates");

        // Opted-in (autoHoldDuplicates = true): merges consecutive identical frames into a hold.
        let r_on = s
            .execute("animation.layer.importSequence", json!({"paths": paths, "autoHoldDuplicates": true}))
            .unwrap();
        let v_on = s.active().unwrap().doc.layer(LayerId(r_on["layer"].as_u64().unwrap())).unwrap().video.as_ref().unwrap();
        assert_eq!(v_on.cel_at(0), v_on.cel_at(1), "consecutive duplicates share one CelId when opted in");
        assert_ne!(v_on.cel_at(1), v_on.cel_at(2));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn import_sequence_scale_downscales_imported_frames() {
        let dir = std::env::temp_dir().join(format!("photocraft-seq-scale-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let p1 = write_test_png(&dir, "big.png", [0, 255, 0, 255]);

        let mut s = Session::new();
        s.execute("file.new", json!({"width": 8, "height": 8, "background": "transparent"})).unwrap();
        let r = s
            .execute(
                "animation.layer.importSequence",
                json!({"paths": [p1.to_string_lossy().into_owned()], "scale": 0.5, "align": "topLeft"}),
            )
            .unwrap();
        let v = s.active().unwrap().doc.layer(LayerId(r["layer"].as_u64().unwrap())).unwrap().video.as_ref().unwrap();
        let b = v.frame(0).unwrap().content_bounds();
        assert_eq!(b, Rect::new(0, 0, 2, 2));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn downscale_rgba8_box_filter_averages_checkerboard_without_alpha_fringe() {
        // 4x4 black/white checkerboard downscaled by 0.5 -> 2x2 uniform ~128 gray.
        let mut checker = Vec::with_capacity(4 * 4 * 4);
        for y in 0..4usize {
            for x in 0..4usize {
                let v = if (x + y).is_multiple_of(2) { 255u8 } else { 0u8 };
                checker.extend_from_slice(&[v, v, v, 255]);
            }
        }
        let (nw, nh, out_checker) = downscale_rgba8(4, 4, &checker, 0.5);
        assert_eq!((nw, nh), (2, 2));
        for px in out_checker.as_chunks::<4>().0 {
            assert!((127..=129).contains(&px[0]) && px[0] == px[1] && px[1] == px[2] && px[3] == 255, "expected ~128 gray, got {px:?}");
        }

        // Opaque red next to fully transparent [0, 0, 0, 0]: premultiplied box filter keeps pure red [255, 0, 0, ~128].
        let edge = [255u8, 0, 0, 255, 0, 0, 0, 0];
        let (ew, eh, out_edge) = downscale_rgba8(2, 1, &edge, 0.5);
        assert_eq!((ew, eh), (1, 1));
        assert_eq!(out_edge[0], 255, "must keep pure red without dark fringe: {out_edge:?}");
        assert_eq!(out_edge[1], 0);
        assert_eq!(out_edge[2], 0);
        assert!((127..=129).contains(&out_edge[3]), "expected ~50% alpha, got {out_edge:?}");
    }

    #[test]
    fn import_folder_linked_creates_lightweight_sequence_and_undoes_in_one_step() {
        let dir = std::env::temp_dir().join(format!("photocraft-seq-linked-folder-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        write_test_png(&dir, "shot_2.png", [0, 255, 0, 255]);
        write_test_png(&dir, "shot_10.png", [0, 0, 255, 255]);
        write_test_png(&dir, "shot_1.png", [255, 0, 0, 255]);
        std::fs::write(dir.join("notes.txt"), b"ignore me").unwrap();

        let mut s = Session::new();
        s.execute("file.new", json!({"width": 8, "height": 8, "background": "transparent"})).unwrap();
        let before_layers = s.active().unwrap().doc.layers.len();

        let r = s
            .execute(
                "animation.layer.importSequence",
                json!({
                    "folder": dir.to_string_lossy(),
                    "linked": true,
                    "stepMode": "ones"
                }),
            )
            .unwrap();
        assert_eq!(r["images"], 3);
        assert_eq!(r["frames"], 3);
        assert_eq!(r["linked"], true);

        let id = LayerId(r["layer"].as_u64().unwrap());
        let st = s.active().unwrap();
        let layer = st.doc.layer(id).unwrap();
        let v = layer.video.as_ref().unwrap();
        let seq = v.linked.as_ref().expect("VideoData.linked must be populated");
        assert_eq!(seq.files, vec!["shot_1.png", "shot_2.png", "shot_10.png"]);
        assert_eq!(v.cels.len(), 4);
        for i in 0..3u32 {
            let cel = &v.cels[i as usize + 1];
            assert_eq!(cel.linked_index, Some(i));
            assert!(cel.surface.content_bounds().is_empty(), "linked cel surface stays unmaterialized");
        }
        // Frame 0 was resolved immediately onto the layer's displayed content.
        let shown = layer.surface().unwrap();
        assert!(shown.rgba(3, 3)[0] > 0.9, "first frame must be visible immediately");

        // Undo removes the imported linked sequence layer in 1 step.
        assert!(s.undo());
        assert_eq!(s.active().unwrap().doc.layers.len(), before_layers);

        // Preview quality command updates atomic divisor and rejects invalid values.
        assert_eq!(
            s.execute("animation.setPreviewQuality", json!({"quality": "half"})).unwrap()["divisor"],
            2
        );
        assert_eq!(crate::linked_seq_cache::preview_divisor(), 2);
        assert!(s.execute("animation.setPreviewQuality", json!({"quality": "ultra"})).is_err());
        s.execute("animation.setPreviewQuality", json!({"quality": "full"})).unwrap();

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn import_folder_linked_runs_as_background_job_and_applies_cleanly() {
        let dir = std::env::temp_dir().join(format!("photocraft-seq-linked-bg-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        write_test_png(&dir, "f_10.png", [0, 0, 255, 255]);
        write_test_png(&dir, "f_2.png", [0, 255, 0, 255]);
        write_test_png(&dir, "f_1.png", [255, 0, 0, 255]);

        let mut s = Session::new();
        s.execute("file.new", json!({"width": 8, "height": 8, "background": "transparent"})).unwrap();
        let before_layers = s.active().unwrap().doc.layers.len();

        let started = s
            .start(
                "animation.layer.importSequence",
                json!({
                    "folder": dir.to_string_lossy(),
                    "linked": true,
                    "stepMode": "ones"
                }),
            )
            .unwrap();
        assert!(
            matches!(started, crate::jobs::Started::Job(_)),
            "linked folder import must run asynchronously under Session::start"
        );

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let mut done_val = None;
        while done_val.is_none() && std::time::Instant::now() < deadline {
            for ev in s.poll_jobs() {
                match ev.outcome {
                    crate::jobs::JobOutcome::Done(v) => done_val = Some(v),
                    crate::jobs::JobOutcome::Failed(err) => panic!("background linked import failed: {err}"),
                    crate::jobs::JobOutcome::Cancelled => panic!("background linked import was cancelled"),
                }
            }
            if done_val.is_none() {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        }
        let r = done_val.expect("background linked import job did not finish in time");
        assert_eq!(r["images"], 3);
        assert_eq!(r["frames"], 3);
        assert_eq!(r["linked"], true);

        let id = LayerId(r["layer"].as_u64().unwrap());
        let st = s.active().unwrap();
        let layer = st.doc.layer(id).unwrap();
        let v = layer.video.as_ref().unwrap();
        let seq = v.linked.as_ref().expect("VideoData.linked must be populated");
        assert_eq!(seq.files, ["f_1.png", "f_2.png", "f_10.png"]);
        let shown = layer.surface().unwrap();
        assert!(shown.rgba(3, 3)[0] > 0.9, "frame 0 must be visible immediately");

        assert!(s.undo());
        assert_eq!(s.active().unwrap().doc.layers.len(), before_layers);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn decode_fast_rgba8_accepts_srgb_icc_and_rejects_non_srgb_icc_or_doc() {
        let mk_png = |icc: Option<Arc<Vec<u8>>>| -> Vec<u8> {
            let mut doc = photocraft_doc::Document::new("icc", photocraft_geom::Size::new(8, 8), photocraft_color::ColorMode::Rgb, photocraft_color::SampleType::U8);
            doc.icc_profile = icc;
            let mut layer = photocraft_doc::Layer::raster("L", PixelFormat::RGBA8);
            if let Some(s) = layer.surface_mut() {
                s.fill_rect(Rect::new(0, 0, 8, 8), &[0.25, 0.5, 0.75, 1.0]);
            }
            doc.layers.push(layer);
            let opts = photocraft_io::ExportOptions::default();
            photocraft_io::export(&doc, "frame.png", &opts).unwrap().bytes
        };

        let builtin_srgb = craft_cms::Builtin::Srgb.profile().to_bytes();
        let mut alt_srgb = craft_cms::Builtin::Srgb.profile().clone();
        alt_srgb.description = "Photoshop sRGB IEC61966-2.1".into();
        let custom_srgb = alt_srgb.with_encoded_bytes().to_bytes();
        assert_ne!(custom_srgb, builtin_srgb);

        let png_srgb = mk_png(Some(builtin_srgb));
        let png_custom_srgb = mk_png(Some(custom_srgb));
        let png_p3 = mk_png(Some(craft_cms::Builtin::DisplayP3.profile().to_bytes()));
        let png_adobe = mk_png(Some(craft_cms::Builtin::AdobeRgbCompat.profile().to_bytes()));

        let path = Path::new("frame.png");
        let sz = photocraft_geom::Size::new(8, 8);
        assert!(decode_fast_rgba8(&png_srgb, path, PixelFormat::RGBA8, sz, false, 1.0, false, true).is_some());
        assert!(decode_fast_rgba8(&png_custom_srgb, path, PixelFormat::RGBA8, sz, false, 1.0, false, true).is_some());
        assert!(decode_fast_rgba8(&png_srgb, path, PixelFormat::RGBA8, sz, false, 1.0, false, false).is_none());
        assert!(decode_fast_rgba8(&png_p3, path, PixelFormat::RGBA8, sz, false, 1.0, false, true).is_none());
        assert!(decode_fast_rgba8(&png_adobe, path, PixelFormat::RGBA8, sz, false, 1.0, false, true).is_none());
    }
}
