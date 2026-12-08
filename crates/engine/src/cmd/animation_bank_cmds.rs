//! Stage 3B Pose & Lip-Sync Bank, Rhubarb Lip Sync JSON import, Offline Auto Lip-Sync
//! (`RMS` + Zero-Crossing Rate from `Document.audio`), and one-click `Impact Frame` preset (`I.6`).

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use photocraft_color::{ColorMode, PixelFormat, SampleType};
use photocraft_doc::camera::{CameraInterp, CameraKey};
use photocraft_doc::{Cel, CelId, CelKind, Document, Layer, LayerId, Size};
use photocraft_geom::Rect;
use photocraft_raster::{Surface, from_rgba, to_rgba};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::commands::CommandSpec;
use crate::{EngineError, Result, Session};

const MAX_SWATCH_ITEMS: usize = 512;
const MAX_RHUBARB_CUES: usize = 20_000;
const MAX_TAGS_PER_SWATCH: usize = 16;
const MAX_TAG_LEN: usize = 48;

fn bad(cmd: &str, msg: impl Into<String>) -> EngineError {
    EngineError::BadParams { cmd: cmd.into(), msg: msg.into() }
}

fn has_doc(s: &Session) -> std::result::Result<(), String> {
    s.active().map(|_| ()).ok_or_else(|| "no document".into())
}

fn has_timeline(s: &Session) -> std::result::Result<(), String> {
    match s.active() {
        Some(st) if st.doc.timeline.is_some() => Ok(()),
        Some(_) => Err("create a timeline first".into()),
        None => Err("no document".into()),
    }
}

fn has_audio_timeline(s: &Session) -> std::result::Result<(), String> {
    let Some(st) = s.active() else { return Err("no document".into()) };
    if st.doc.timeline.is_none() {
        return Err("create a timeline first".into());
    }
    if st.doc.audio.is_none() {
        return Err("import a WAV audio track first".into());
    }
    Ok(())
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BankEntryMeta {
    pub id: String,
    pub name: String,
    pub category: String,
    #[serde(default)]
    pub tags: Vec<String>,
    pub width: u32,
    pub height: u32,
}

fn sanitize_id(raw: &str) -> String {
    let cleaned: String = raw
        .trim()
        .to_ascii_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .take(48)
        .collect();
    cleaned.trim_matches('_').to_string()
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn swatch_id_for(category: &str, name: &str) -> String {
    let slug = sanitize_id(name);
    if name.is_ascii() && !slug.is_empty() {
        let mut id = format!("{category}_{slug}");
        id.truncate(64);
        return id.trim_matches('_').to_string();
    }
    let h = fnv1a64(format!("{category}\0{}", name.trim()).as_bytes());
    let hash = format!("u{:012x}", h & 0xFFFF_FFFF_FFFF);
    let prefix = if slug.is_empty() {
        category.to_string()
    } else {
        let max_slug = 64usize.saturating_sub(category.len() + 1 + 1 + hash.len());
        let trimmed_slug: String = slug.chars().take(max_slug).collect();
        let trimmed_slug = trimmed_slug.trim_matches('_');
        if trimmed_slug.is_empty() { category.to_string() } else { format!("{category}_{trimmed_slug}") }
    };
    format!("{prefix}_{hash}")
}

fn valid_id(cmd: &str, raw: &str) -> Result<String> {
    let s = raw.trim();
    if s.is_empty()
        || s.len() > 64
        || s.contains("..")
        || s.contains('/')
        || s.contains('\\')
        || !s.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        return Err(bad(cmd, format!("invalid bank swatch id `{raw}`")));
    }
    Ok(s.to_string())
}

fn normalize_category(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "hand" | "hands" => "hand".into(),
        "prop" | "props" => "prop".into(),
        "eye" | "eyes" => "eye".into(),
        "pose" | "poses" | "body" => "pose".into(),
        _ => "mouth".into(),
    }
}

fn push_unique_tag(tags: &mut Vec<String>, seen: &mut Vec<String>, raw: &str) {
    if tags.len() >= MAX_TAGS_PER_SWATCH {
        return;
    }
    let trimmed: String = raw.trim().chars().take(MAX_TAG_LEN).collect();
    let trimmed = trimmed.trim();
    if trimmed.is_empty() {
        return;
    }
    let key = trimmed.to_lowercase();
    if !seen.contains(&key) {
        seen.push(key);
        tags.push(trimmed.to_string());
    }
}

fn normalize_tags(val: Option<&Value>) -> Vec<String> {
    let mut tags = Vec::new();
    let mut seen = Vec::new();
    match val {
        Some(Value::Array(arr)) => {
            for item in arr {
                if let Some(s) = item.as_str() {
                    push_unique_tag(&mut tags, &mut seen, s);
                }
            }
        }
        Some(Value::String(s)) => {
            for part in s.split([',', '،', ';', '|']) {
                push_unique_tag(&mut tags, &mut seen, part);
            }
        }
        _ => {}
    }
    tags
}

fn convert_surface(src: &Surface, area: Rect, dst_fmt: PixelFormat) -> Surface {
    let mut dst = Surface::new(dst_fmt);
    if area.is_empty() {
        return dst;
    }
    let src_fmt = src.format();
    let ch = src_fmt.channels().clamp(1, 8);
    let mut buf = [0.0f32; 8];
    for y in area.y0..area.y1 {
        for x in area.x0..area.x1 {
            src.read_pixel(x, y, &mut buf[..ch]);
            let rgba = to_rgba(&src_fmt, &buf[..ch]);
            if rgba[3] > 0.001 {
                dst.write_pixel(x - area.x0, y - area.y0, &from_rgba(&dst_fmt, rgba));
            }
        }
    }
    dst
}

fn surface_to_png_bytes(src: &Surface, area: Rect) -> Result<Vec<u8>> {
    let w = area.width().max(1);
    let h = area.height().max(1);
    let mut doc = Document::new("", Size::new(w, h), ColorMode::Rgb, SampleType::U8);
    let mut layer = Layer::raster("Swatch", PixelFormat::RGBA8);
    *layer.surface_mut().ok_or_else(|| EngineError::Other("swatch raster layer missing surface".into()))? = convert_surface(src, area, PixelFormat::RGBA8);
    doc.layers.push(layer);
    photocraft_io::export(&doc, "swatch.png", &Default::default())
        .map(|out| out.bytes)
        .map_err(|e| EngineError::Other(format!("failed to encode swatch PNG: {e}")))
}

fn png_bytes_to_surface(bytes: &[u8], target_fmt: PixelFormat) -> Result<(Surface, u32, u32)> {
    let res = photocraft_io::import("swatch.png", bytes).map_err(|e| EngineError::Other(format!("failed to decode swatch PNG: {e}")))?;
    let w = res.document.size.width;
    let h = res.document.size.height;
    let Some(src) = res.document.layers.first().and_then(|l| l.surface()) else {
        return Ok((Surface::new(target_fmt), w, h));
    };
    Ok((convert_surface(src, res.document.bounds(), target_fmt), w, h))
}

#[cfg(not(target_arch = "wasm32"))]
fn default_bank_dir() -> Result<PathBuf> {
    let base = std::env::var_os("PHOTOCRAFT_CONFIG_DIR")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("APPDATA").map(|p| PathBuf::from(p).join("PhotoCraft")))
        .or_else(|| std::env::var_os("HOME").map(|p| PathBuf::from(p).join(".config").join("photocraft")))
        .ok_or_else(|| EngineError::Other("cannot resolve config directory for Pose Bank".into()))?;
    Ok(base.join("anim_bank"))
}

#[cfg(target_arch = "wasm32")]
fn default_bank_dir() -> Result<PathBuf> {
    Err(EngineError::Other("pose bank disk storage is unavailable in web builds".into()))
}

#[cfg(not(target_arch = "wasm32"))]
fn matches_query_tokens(meta: &BankEntryMeta, tokens: &[String]) -> bool {
    if tokens.is_empty() {
        return true;
    }
    let name_l = meta.name.to_lowercase();
    let cat_l = meta.category.to_lowercase();
    let tags_l: Vec<String> = meta.tags.iter().map(|t| t.to_lowercase()).collect();
    tokens.iter().all(|tok| name_l.contains(tok) || cat_l.contains(tok) || tags_l.iter().any(|t| t.contains(tok)))
}

#[cfg(not(target_arch = "wasm32"))]
fn list_swatches_in(dir: &Path, cat_filter: Option<&str>, tag_filter: Option<&str>, query: Option<&str>) -> Result<Vec<BankEntryMeta>> {
    if !dir.exists() {
        return Ok(Vec::new());
    }
    let tokens: Vec<String> = query.map(|q| q.split_whitespace().map(str::to_lowercase).collect()).unwrap_or_default();
    let tag_lc = tag_filter.map(str::to_lowercase);
    let mut items = Vec::new();
    let entries = std::fs::read_dir(dir).map_err(|e| EngineError::Other(format!("cannot read anim_bank dir: {e}")))?;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let Ok(raw) = std::fs::read_to_string(&p) else { continue };
        let Ok(meta) = serde_json::from_str::<BankEntryMeta>(&raw) else { continue };
        let cat_ok = cat_filter.is_none_or(|cf| meta.category.eq_ignore_ascii_case(cf));
        let tag_ok = tag_lc.as_ref().is_none_or(|tf| meta.category.to_lowercase() == *tf || meta.tags.iter().any(|t| t.to_lowercase() == *tf));
        if cat_ok && tag_ok && matches_query_tokens(&meta, &tokens) {
            items.push(meta);
        }
        if items.len() >= MAX_SWATCH_ITEMS {
            break;
        }
    }
    items.sort_by(|a, b| a.category.cmp(&b.category).then_with(|| a.name.cmp(&b.name)));
    Ok(items)
}

#[cfg(not(target_arch = "wasm32"))]
fn surface_region_to_rgba8(src: &Surface, area: Rect) -> (u32, u32, Vec<u8>) {
    if area.is_empty() {
        return (0, 0, Vec::new());
    }
    let w = area.width();
    let h = area.height();
    let fmt = src.format();
    let ch = fmt.channels().clamp(1, 8);
    let vals = src.read_region(area);
    let mut out = Vec::with_capacity((w as usize).saturating_mul(h as usize).saturating_mul(4));
    for px in vals.chunks_exact(ch) {
        let rgba = to_rgba(&fmt, px);
        out.push((rgba[0].clamp(0.0, 1.0) * 255.0).round() as u8);
        out.push((rgba[1].clamp(0.0, 1.0) * 255.0).round() as u8);
        out.push((rgba[2].clamp(0.0, 1.0) * 255.0).round() as u8);
        out.push((rgba[3].clamp(0.0, 1.0) * 255.0).round() as u8);
    }
    (w, h, out)
}

#[cfg(not(target_arch = "wasm32"))]
fn write_swatch_thumb_rgba8(dir: &Path, id: &str, rgba: &[u8], w: u32, h: u32) {
    if w == 0 || h == 0 {
        return;
    }
    let (tw, th, thumb) = downsample_rgba_u8(rgba, w, h, 128);
    if tw == 0 || th == 0 {
        return;
    }
    let Ok(img) = photocraft_codecs::Image::from_u8(tw, th, photocraft_codecs::ChannelLayout::Rgba, thumb) else {
        return;
    };
    let opts = photocraft_codecs::EncodeOptions {
        png_compression: photocraft_codecs::PngCompression::Fast,
        embed_icc: false,
        embed_metadata: false,
        ..Default::default()
    };
    if let Ok(bytes) = photocraft_codecs::encode(&img, photocraft_codecs::Format::Png, &opts) {
        let _ = std::fs::write(dir.join(format!("{id}.thumb.png")), bytes);
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn decode_png_rgba8_fast(bytes: &[u8]) -> Option<(u32, u32, Vec<u8>)> {
    let img = photocraft_codecs::decode_with(bytes, &photocraft_codecs::DecodeOptions::default()).ok()?;
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 {
        return None;
    }
    let expected = (w as usize).checked_mul(h as usize)?.checked_mul(4)?;
    if let Some(rgba) = crate::animation_sequence_cmds::img_to_rgba8(&img)
        && rgba.len() == expected
    {
        return Some((w, h, rgba));
    }
    let conv = img.convert(photocraft_codecs::ChannelLayout::Rgba, photocraft_codecs::SampleType::U8);
    let data = conv.data();
    (data.len() == expected).then(|| (w, h, data.to_vec()))
}

#[cfg(not(target_arch = "wasm32"))]
fn save_swatch_in(dir: &Path, id: &str, name: &str, category: &str, tags: Vec<String>, src: &Surface, bounds: Rect) -> Result<BankEntryMeta> {
    std::fs::create_dir_all(dir).map_err(|e| EngineError::Other(format!("cannot create anim_bank dir: {e}")))?;
    let png = surface_to_png_bytes(src, bounds)?;
    let meta = BankEntryMeta {
        id: id.to_string(),
        name: name.to_string(),
        category: category.to_string(),
        tags,
        width: bounds.width(),
        height: bounds.height(),
    };
    std::fs::write(dir.join(format!("{id}.png")), png).map_err(|e| EngineError::Other(format!("cannot write swatch PNG: {e}")))?;
    let json_txt = serde_json::to_string_pretty(&meta).map_err(|e| EngineError::Other(e.to_string()))?;
    std::fs::write(dir.join(format!("{id}.json")), json_txt).map_err(|e| EngineError::Other(format!("cannot write swatch metadata: {e}")))?;
    let (rw, rh, rgba) = surface_region_to_rgba8(src, bounds);
    write_swatch_thumb_rgba8(dir, id, &rgba, rw, rh);
    Ok(meta)
}

#[cfg(not(target_arch = "wasm32"))]
fn load_swatch_in(dir: &Path, id: &str, fmt: PixelFormat) -> Result<(Surface, u32, u32)> {
    let png_path = dir.join(format!("{id}.png"));
    let bytes = std::fs::read(&png_path).map_err(|e| EngineError::Other(format!("swatch `{id}` not found: {e}")))?;
    png_bytes_to_surface(&bytes, fmt)
}

#[cfg(not(target_arch = "wasm32"))]
fn delete_swatch_in(dir: &Path, id: &str) -> bool {
    let mut removed = false;
    if std::fs::remove_file(dir.join(format!("{id}.png"))).is_ok() {
        removed = true;
    }
    if std::fs::remove_file(dir.join(format!("{id}.thumb.png"))).is_ok() {
        removed = true;
    }
    if std::fs::remove_file(dir.join(format!("{id}.json"))).is_ok() {
        removed = true;
    }
    removed
}

#[cfg(not(target_arch = "wasm32"))]
fn sample_box_rgba8(src: &[u8], sw: u32, sx0: u32, sx1: u32, sy0: u32, sy1: u32) -> [u8; 4] {
    let (mut r_acc, mut g_acc, mut b_acc, mut a_acc, mut cnt) = (0u32, 0u32, 0u32, 0u32, 0u32);
    for sy in sy0..sy1 {
        for sx in sx0..sx1 {
            let i = (sy as usize * sw as usize + sx as usize) * 4;
            let Some(p) = src.get(i..i + 4) else { continue };
            let a = u32::from(p[3]);
            r_acc += u32::from(p[0]) * a;
            g_acc += u32::from(p[1]) * a;
            b_acc += u32::from(p[2]) * a;
            a_acc += a;
            cnt += 1;
        }
    }
    if let (Some(r), Some(g), Some(b)) = (r_acc.checked_div(a_acc), g_acc.checked_div(a_acc), b_acc.checked_div(a_acc)) {
        [r.min(255) as u8, g.min(255) as u8, b.min(255) as u8, (a_acc / cnt.max(1)).min(255) as u8]
    } else {
        [0, 0, 0, 0]
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn downsample_rgba_u8(src: &[u8], sw: u32, sh: u32, max_dim: u32) -> (u32, u32, Vec<u8>) {
    let max_d = max_dim.max(1);
    let Some(expected) = (sw as usize).checked_mul(sh as usize).and_then(|n| n.checked_mul(4)) else {
        return (0, 0, Vec::new());
    };
    let Some(valid_src) = src.get(..expected) else {
        return (0, 0, Vec::new());
    };
    if sw == 0 || sh == 0 {
        return (0, 0, Vec::new());
    }
    if sw <= max_d && sh <= max_d {
        return (sw, sh, valid_src.to_vec());
    }
    let scale = (max_d as f32 / sw.max(sh) as f32).min(1.0);
    let dw = ((sw as f32 * scale).round() as u32).max(1);
    let dh = ((sh as f32 * scale).round() as u32).max(1);
    let mut dst = vec![0u8; (dw as usize).saturating_mul(dh as usize).saturating_mul(4)];
    for dy in 0..dh {
        let sy0 = (dy as f32 * sh as f32 / dh as f32).floor() as u32;
        let sy1 = (((dy + 1) as f32 * sh as f32 / dh as f32).ceil() as u32).clamp(sy0 + 1, sh);
        for dx in 0..dw {
            let sx0 = (dx as f32 * sw as f32 / dw as f32).floor() as u32;
            let sx1 = (((dx + 1) as f32 * sw as f32 / dw as f32).ceil() as u32).clamp(sx0 + 1, sw);
            let rgba = sample_box_rgba8(valid_src, sw, sx0, sx1, sy0, sy1);
            let out_i = (dy as usize * dw as usize + dx as usize) * 4;
            if let Some(out) = dst.get_mut(out_i..out_i + 4) {
                out.copy_from_slice(&rgba);
            }
        }
    }
    (dw, dh, dst)
}

#[cfg(not(target_arch = "wasm32"))]
pub fn load_swatch_thumbnail_rgba8(id: &str, max_dim: u32) -> Result<(u32, u32, Vec<u8>)> {
    let sid = valid_id("animation.bank.thumbnail", id)?;
    let dir = default_bank_dir()?;
    let max_d = max_dim.max(1);
    if let Ok(thumb_bytes) = std::fs::read(dir.join(format!("{sid}.thumb.png")))
        && let Some((tw, th, rgba)) = decode_png_rgba8_fast(&thumb_bytes)
    {
        return Ok(if tw <= max_d && th <= max_d { (tw, th, rgba) } else { downsample_rgba_u8(&rgba, tw, th, max_d) });
    }
    let png_bytes = std::fs::read(dir.join(format!("{sid}.png"))).map_err(|e| EngineError::Other(format!("swatch `{sid}` not found: {e}")))?;
    let (w, h, rgba) = if let Some(decoded) = decode_png_rgba8_fast(&png_bytes) {
        decoded
    } else {
        let (surf, w, h) = png_bytes_to_surface(&png_bytes, PixelFormat::RGBA8)?;
        surface_region_to_rgba8(&surf, Rect::new(0, 0, w as i32, h as i32))
    };
    let (tw, th, thumb_rgba) = downsample_rgba_u8(&rgba, w, h, 128);
    write_swatch_thumb_rgba8(&dir, &sid, &thumb_rgba, tw, th);
    Ok(if max_d < 128 && (tw > max_d || th > max_d) {
        downsample_rgba_u8(&thumb_rgba, tw, th, max_d)
    } else {
        (tw, th, thumb_rgba)
    })
}

#[cfg(target_arch = "wasm32")]
fn list_swatches_in(_: &Path, _: Option<&str>, _: Option<&str>, _: Option<&str>) -> Result<Vec<BankEntryMeta>> {
    Err(EngineError::Other("pose bank disk storage is unavailable in web builds".into()))
}

#[cfg(target_arch = "wasm32")]
fn save_swatch_in(_: &Path, _: &str, _: &str, _: &str, _: Vec<String>, _: &Surface, _: Rect) -> Result<BankEntryMeta> {
    Err(EngineError::Other("pose bank disk storage is unavailable in web builds".into()))
}

#[cfg(target_arch = "wasm32")]
fn load_swatch_in(_: &Path, _: &str, _: PixelFormat) -> Result<(Surface, u32, u32)> {
    Err(EngineError::Other("pose bank disk storage is unavailable in web builds".into()))
}

#[cfg(target_arch = "wasm32")]
fn delete_swatch_in(_: &Path, _: &str) -> bool {
    false
}

#[cfg(target_arch = "wasm32")]
pub fn load_swatch_thumbnail_rgba8(_: &str, _: u32) -> Result<(u32, u32, Vec<u8>)> {
    Err(EngineError::Other("pose bank disk storage is unavailable in web builds".into()))
}

fn read_pixel_rgba(src: &Surface, x: i32, y: i32) -> [f32; 4] {
    let sfmt = src.format();
    let ch = sfmt.channels().clamp(1, 8);
    let mut buf = [0.0f32; 8];
    src.read_pixel(x, y, &mut buf[..ch]);
    to_rgba(&sfmt, &buf[..ch])
}

fn stamp_surface(dst: &mut Surface, src: &Surface, src_size: (u32, u32), offset: (i32, i32), bounds: Rect, replace: bool) {
    let (src_w, src_h) = src_size;
    let (dx, dy) = offset;
    let dfmt = dst.format();
    let dch = dfmt.channels().clamp(1, 8);
    let mut dbuf = [0.0f32; 8];
    for sy in 0..src_h as i32 {
        let tx = dy.saturating_add(sy);
        if tx < bounds.y0 || tx >= bounds.y1 {
            continue;
        }
        for sx in 0..src_w as i32 {
            let cx = dx.saturating_add(sx);
            if cx < bounds.x0 || cx >= bounds.x1 {
                continue;
            }
            let s_rgba = read_pixel_rgba(src, sx, sy);
            let sa = s_rgba[3];
            if sa <= 0.005 {
                continue;
            }
            if !replace && sa < 0.995 {
                dst.read_pixel(cx, tx, &mut dbuf[..dch]);
                let d_rgba = to_rgba(&dfmt, &dbuf[..dch]);
                let da = d_rgba[3];
                if da > 0.005 {
                    let out_a = sa + da * (1.0 - sa);
                    let inv_a = 1.0 / out_a.max(1e-5);
                    let out = [
                        ((s_rgba[0] * sa + d_rgba[0] * da * (1.0 - sa)) * inv_a).clamp(0.0, 1.0),
                        ((s_rgba[1] * sa + d_rgba[1] * da * (1.0 - sa)) * inv_a).clamp(0.0, 1.0),
                        ((s_rgba[2] * sa + d_rgba[2] * da * (1.0 - sa)) * inv_a).clamp(0.0, 1.0),
                        out_a.clamp(0.0, 1.0),
                    ];
                    dst.write_pixel(cx, tx, &from_rgba(&dfmt, out));
                    continue;
                }
            }
            dst.write_pixel(cx, tx, &from_rgba(&dfmt, s_rgba));
        }
    }
}

fn is_opaque_white_canvas_bg(src: &Surface, bounds: Rect) -> bool {
    if bounds.is_empty() {
        return false;
    }
    let x0 = bounds.x0;
    let x1 = bounds.x1 - 1;
    let y0 = bounds.y0;
    let y1 = bounds.y1 - 1;
    let mx = x0 + (x1 - x0) / 2;
    let my = y0 + (y1 - y0) / 2;
    let pts = [(x0, y0), (x1, y0), (x0, y1), (x1, y1), (mx, y0), (mx, y1), (x0, my), (x1, my)];
    pts.into_iter().all(|(x, y)| {
        let p = read_pixel_rgba(src, x, y);
        p[3] > 0.98 && p[0] > 0.96 && p[1] > 0.96 && p[2] > 0.96
    })
}

fn read_rgba_region(src: &Surface, sel: Option<&Surface>, rect: Rect) -> Vec<[f32; 4]> {
    let w = rect.width() as usize;
    let h = rect.height() as usize;
    let mut out = vec![[0.0f32; 4]; w * h];
    let sch = sel.map_or(0, |s| s.format().channels().clamp(1, 8));
    let mut sbuf = [0.0f32; 8];
    for y in rect.y0..rect.y1 {
        let ry = (y - rect.y0) as usize;
        for x in rect.x0..rect.x1 {
            let mut rgba = read_pixel_rgba(src, x, y);
            if let Some(s) = sel {
                s.read_pixel(x, y, &mut sbuf[..sch]);
                rgba[3] *= sbuf[0].clamp(0.0, 1.0);
            }
            out[ry * w + (x - rect.x0) as usize] = rgba;
        }
    }
    out
}

fn is_near_white_bg(p: [f32; 4]) -> bool {
    p[3] >= 0.95 && p[0] >= 0.94 && p[1] >= 0.94 && p[2] >= 0.94
}

fn defringe_border_neighbors(px: &mut [[f32; 4]], bg: &[bool], w: usize, h: usize) {
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if bg[i] || px[i][3] <= 0.01 {
                continue;
            }
            let touches_bg = (x > 0 && bg[i - 1]) || (x + 1 < w && bg[i + 1]) || (y > 0 && bg[i - w]) || (y + 1 < h && bg[i + w]);
            if !touches_bg {
                continue;
            }
            let [r, g, b, a] = px[i];
            let min_c = r.min(g).min(b);
            let max_c = r.max(g).max(b);
            if (max_c - min_c) < 0.12 && min_c > 0.72 {
                let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                let new_a = (1.0 - luma).clamp(0.0, 1.0) * a;
                if new_a <= 0.01 {
                    px[i] = [0.0; 4];
                } else {
                    let k = 1.0 - new_a;
                    px[i] = [((r - k) / new_a).clamp(0.0, 1.0), ((g - k) / new_a).clamp(0.0, 1.0), ((b - k) / new_a).clamp(0.0, 1.0), new_a];
                }
            }
        }
    }
}

fn strip_white_border_bg(px: &mut [[f32; 4]], w: usize, h: usize) {
    if w == 0 || h == 0 {
        return;
    }
    let mut bg = vec![false; w * h];
    let mut stack = Vec::new();
    for x in 0..w {
        for y in [0usize, h - 1] {
            let idx = y * w + x;
            if !bg[idx] && is_near_white_bg(px[idx]) {
                bg[idx] = true;
                stack.push((x, y));
            }
        }
    }
    for y in 0..h {
        for x in [0usize, w - 1] {
            let idx = y * w + x;
            if !bg[idx] && is_near_white_bg(px[idx]) {
                bg[idx] = true;
                stack.push((x, y));
            }
        }
    }
    while let Some((x, y)) = stack.pop() {
        px[y * w + x] = [0.0; 4];
        let neighbors = [
            x.checked_sub(1).map(|nx| (nx, y)),
            (x + 1 < w).then_some((x + 1, y)),
            y.checked_sub(1).map(|ny| (x, ny)),
            (y + 1 < h).then_some((x, y + 1)),
        ];
        for (nx, ny) in neighbors.into_iter().flatten() {
            let ni = ny * w + nx;
            if !bg[ni] && is_near_white_bg(px[ni]) {
                bg[ni] = true;
                stack.push((nx, ny));
            }
        }
    }
    defringe_border_neighbors(px, &bg, w, h);
}

fn crop_visible_alpha_surface(px: &[[f32; 4]], w: usize, h: usize) -> Option<(Surface, u32, u32)> {
    let (mut min_x, mut min_y, mut max_x, mut max_y) = (usize::MAX, usize::MAX, 0usize, 0usize);
    for y in 0..h {
        for x in 0..w {
            if px[y * w + x][3] > 0.01 {
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
            }
        }
    }
    if min_x == usize::MAX {
        return None;
    }
    let out_w = (max_x - min_x + 1) as u32;
    let out_h = (max_y - min_y + 1) as u32;
    let mut out = Surface::new(PixelFormat::RGBA8);
    for y in min_y..=max_y {
        for x in min_x..=max_x {
            let rgba = px[y * w + x];
            if rgba[3] > 0.01 {
                out.write_pixel((x - min_x) as i32, (y - min_y) as i32, &rgba);
            }
        }
    }
    Some((out, out_w, out_h))
}

fn active_target_surface(doc: &Document, layer: Option<LayerId>, frame: usize) -> Option<(LayerId, Surface)> {
    let id = layer?;
    let l = doc.layer(id)?;
    let surf = match &l.video {
        Some(v) => v.frame(frame.min(v.len().saturating_sub(1)))?,
        None => l.surface()?,
    };
    Some((id, surf.clone()))
}

fn extract_cropped_transparent_swatch(doc: &Document, lid: LayerId, surf: &Surface) -> Option<(Surface, u32, u32)> {
    let clip_rect = match doc.selection.as_ref() {
        Some(sel) => {
            let sb = sel.content_bounds();
            if sb.is_empty() {
                return None;
            }
            doc.bounds().intersect(&sb)
        }
        None => doc.bounds(),
    };
    let strip_white = doc.is_background(lid) || is_opaque_white_canvas_bg(surf, doc.bounds());
    let scan_rect = if strip_white { clip_rect } else { surf.content_bounds().intersect(&clip_rect) };
    if scan_rect.is_empty() {
        return None;
    }
    let w = scan_rect.width() as usize;
    let h = scan_rect.height() as usize;
    let mut px = read_rgba_region(surf, doc.selection.as_ref(), scan_rect);
    if strip_white {
        strip_white_border_bg(&mut px, w, h);
    }
    crop_visible_alpha_surface(&px, w, h)
}

fn save_swatch_cmd(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.bank.saveSwatch";
    if !p.is_object() {
        return Err(bad(cmd, "expected JSON object"));
    }
    let name = p.get("name").and_then(Value::as_str).map(str::trim).filter(|n| !n.is_empty()).ok_or_else(|| bad(cmd, "`name` is required"))?;
    let category = normalize_category(p.get("category").and_then(Value::as_str).unwrap_or("mouth"));
    let tags = normalize_tags(p.get("tags"));
    let base_id = swatch_id_for(&category, name);
    let st = s.active().ok_or(EngineError::NoDocument)?;
    let lid = p.get("layer").and_then(Value::as_u64).map(LayerId).or(st.active_layer).ok_or(EngineError::NoDocument)?;
    let frame = p.get("frame").and_then(Value::as_u64).map(|f| f as usize).unwrap_or_else(|| st.doc.timeline.as_ref().map_or(0, |t| t.current));
    let (_, surf) = active_target_surface(&st.doc, Some(lid), frame).ok_or_else(|| bad(cmd, "active layer has no raster pixels"))?;
    let (cropped, cw, ch) = extract_cropped_transparent_swatch(&st.doc, lid, &surf).ok_or_else(|| bad(cmd, "active frame has no visible drawing to save"))?;
    let dir = default_bank_dir()?;
    let meta = save_swatch_in(&dir, &base_id, name, &category, tags, &cropped, Rect::new(0, 0, cw as i32, ch as i32))?;
    Ok(json!({ "id": meta.id, "name": meta.name, "category": meta.category, "tags": meta.tags, "width": meta.width, "height": meta.height }))
}

fn list_swatches_cmd(_: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.bank.list";
    if !p.is_object() && !p.is_null() {
        return Err(bad(cmd, "expected JSON object"));
    }
    let filter = p.get("category").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty());
    let tag = p.get("tag").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty());
    let query = p.get("query").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty());
    let dir = default_bank_dir()?;
    let items = list_swatches_in(&dir, filter, tag, query)?;
    Ok(json!({ "items": items }))
}

fn delete_swatch_cmd(_: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.bank.delete";
    let raw = p.get("id").and_then(Value::as_str).ok_or_else(|| bad(cmd, "`id` required"))?;
    let id = valid_id(cmd, raw)?;
    let dir = default_bank_dir()?;
    Ok(json!({ "deleted": delete_swatch_in(&dir, &id) }))
}

fn apply_swatch_cmd(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.bank.applySwatch";
    if !p.is_object() {
        return Err(bad(cmd, "expected JSON object"));
    }
    let raw = p.get("id").and_then(Value::as_str).ok_or_else(|| bad(cmd, "`id` required"))?;
    let swatch_id = valid_id(cmd, raw)?;
    let dir = default_bank_dir()?;

    let (target_fmt, bounds, cur_frame, layer_id, doc_w, doc_h) = {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        let lid = p.get("layer").and_then(Value::as_u64).map(LayerId).or(st.active_layer).ok_or_else(|| bad(cmd, "no active layer"))?;
        let cur = st.doc.timeline.as_ref().map_or(0, |t| t.current);
        let f = p.get("frame").and_then(Value::as_u64).map(|n| n as usize).unwrap_or(cur);
        (st.doc.pixel_format(), st.doc.bounds(), f, lid, st.doc.size.width as i32, st.doc.size.height as i32)
    };

    let (swatch, sw, sh) = load_swatch_in(&dir, &swatch_id, target_fmt)?;
    let dx = p.get("x").and_then(Value::as_i64).map(|v| v as i32).unwrap_or((doc_w - sw as i32) / 2);
    let dy = p.get("y").and_then(Value::as_i64).map(|v| v as i32).unwrap_or((doc_h - sh as i32) / 2);
    let replace = p.get("replace").and_then(Value::as_bool).unwrap_or(false);

    s.edit("Apply Pose Swatch", |doc, _| {
        crate::video_cmds::store(doc);
        let fmt = doc.pixel_format();
        let l = doc.layer_mut(layer_id).ok_or(EngineError::NoLayer(layer_id))?;
        if let Some(v) = &mut l.video {
            let f = cur_frame.min(v.len().saturating_sub(1));
            let mut surf = if replace { Surface::new(fmt) } else { v.frame(f).cloned().unwrap_or_else(|| Surface::new(fmt)) };
            stamp_surface(&mut surf, &swatch, (sw, sh), (dx, dy), bounds, replace);
            let cid = v.push_cel(Cel::from_surface(surf));
            if let Some(slot) = v.exposure.get_mut(f) {
                *slot = cid;
            }
            v.touch();
        } else if let Some(s_mut) = l.surface_mut() {
            if replace {
                *s_mut = Surface::new(fmt);
            }
            stamp_surface(s_mut, &swatch, (sw, sh), (dx, dy), bounds, replace);
        } else {
            return Err(bad(cmd, "target layer does not hold pixels"));
        }
        crate::video_cmds::sync(doc);
        Ok(json!({ "applied": true, "frame": cur_frame, "width": sw, "height": sh }))
    })
}

fn procedural_mouth_surface(code: &str, fmt: PixelFormat, cx: i32, cy: i32, bounds: Rect) -> Surface {
    let mut surf = Surface::new(fmt);
    let (rx, ry, open): (i32, i32, bool) = match code.to_ascii_uppercase().as_str() {
        "A" => (10, 2, false),
        "B" => (10, 4, true),
        "C" => (11, 7, true),
        "D" => (12, 10, true),
        "E" => (9, 8, true),
        "F" => (6, 6, true),
        "G" => (10, 5, true),
        "H" => (11, 6, true),
        _ => (9, 1, false),
    };
    let ink = from_rgba(&fmt, [0.1, 0.08, 0.12, 1.0]);
    let fill = from_rgba(&fmt, [0.55, 0.16, 0.22, 1.0]);
    for dy in -ry..=ry {
        for dx in -rx..=rx {
            let x = cx + dx;
            let y = cy + dy;
            if !bounds.contains(x, y) {
                continue;
            }
            let norm = (dx as f32 / rx.max(1) as f32).powi(2) + (dy as f32 / ry.max(1) as f32).powi(2);
            if norm <= 1.0 {
                if !open || norm >= 0.65 {
                    surf.write_pixel(x, y, &ink);
                } else {
                    surf.write_pixel(x, y, &fill);
                }
            }
        }
    }
    surf
}

fn apply_lip_sync_sequence(
    s: &mut Session,
    cmd: &str,
    label: &str,
    pose_per_frame: &[(usize, String)],
    layer_id_opt: Option<LayerId>,
    center: (i32, i32),
    map_override: Option<&serde_json::Map<String, Value>>,
) -> Result<(Vec<(usize, CelId)>, usize)> {
    let bank_dir = default_bank_dir().ok();
    let (fmt, bounds) = {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        (st.doc.pixel_format(), st.doc.bounds())
    };
    let mut pose_surfaces: HashMap<String, Surface> = HashMap::new();
    for (_, code) in pose_per_frame {
        if pose_surfaces.contains_key(code) {
            continue;
        }
        let custom_id = map_override.and_then(|m| m.get(code)).and_then(Value::as_str);
        let surf = if let (Some(dir), Some(sid)) = (&bank_dir, custom_id)
            && let Ok((sw, w, h)) = load_swatch_in(dir, sid, fmt)
        {
            let mut out = Surface::new(fmt);
            stamp_surface(&mut out, &sw, (w, h), (center.0 - w as i32 / 2, center.1 - h as i32 / 2), bounds, false);
            out
        } else if let Some(dir) = &bank_dir
            && let Ok((sw, w, h)) = load_swatch_in(dir, &format!("mouth_{}", code.to_ascii_lowercase()), fmt)
        {
            let mut out = Surface::new(fmt);
            stamp_surface(&mut out, &sw, (w, h), (center.0 - w as i32 / 2, center.1 - h as i32 / 2), bounds, false);
            out
        } else {
            procedural_mouth_surface(code, fmt, center.0, center.1, bounds)
        };
        pose_surfaces.insert(code.clone(), surf);
    }
    let distinct = pose_surfaces.len();

    let mut applied = Vec::new();
    s.edit(label, |doc, active| {
        crate::video_cmds::store(doc);
        let dur = doc.timeline.as_ref().map_or(1, |t| t.duration);
        let fps = doc.timeline.as_ref().map_or(12.0, |t| t.fps);
        let target_id = if let Some(id) = layer_id_opt {
            let l = doc.layer(id).ok_or(EngineError::NoLayer(id))?;
            if l.video.is_none() {
                return Err(bad(cmd, "target layer must be an animation layer"));
            }
            id
        } else {
            let mut layer = Layer::raster("Lip Sync", fmt);
            crate::new_layer::make_animation_layer(doc, &mut layer);
            if let Some(v) = &mut layer.video {
                v.fps = fps;
                v.resize(dur, fmt);
            }
            let nid = crate::layer_place::insert_new(doc, *active, layer, crate::layer_place::Place::Auto);
            *active = Some(nid);
            nid
        };

        let l = doc.layer_mut(target_id).ok_or(EngineError::NoLayer(target_id))?;
        let v = l.video.as_mut().ok_or_else(|| bad(cmd, "target layer must be an animation layer"))?;
        v.resize(dur, fmt);
        let mut pose_cels: HashMap<String, CelId> = HashMap::new();
        for (code, surf) in pose_surfaces {
            let mut cel = Cel::from_surface(surf);
            cel.kind = CelKind::Key;
            pose_cels.insert(code, v.push_cel(cel));
        }
        for (f, code) in pose_per_frame {
            if *f < dur
                && let Some(&cid) = pose_cels.get(code)
                && let Some(slot) = v.exposure.get_mut(*f)
            {
                *slot = cid;
                applied.push((*f, cid));
            }
        }
        v.touch();
        crate::video_cmds::sync(doc);
        Ok(json!({ "layer": target_id.0 }))
    })?;
    Ok((applied, distinct))
}

fn import_rhubarb_cmd(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.bank.importRhubarb";
    let raw_json = p.get("json").ok_or_else(|| bad(cmd, "`json` required"))?;
    let owned: Value;
    let root = match raw_json {
        Value::String(txt) => {
            if txt.trim().is_empty() {
                return Err(bad(cmd, "Rhubarb `json` string is empty"));
            }
            owned = serde_json::from_str(txt).map_err(|e| bad(cmd, format!("invalid Rhubarb JSON: {e}")))?;
            &owned
        }
        Value::Object(_) => raw_json,
        _ => return Err(bad(cmd, "`json` must be string or object")),
    };
    let cues = root.get("mouthCues").and_then(Value::as_array).ok_or_else(|| bad(cmd, "Rhubarb JSON missing `mouthCues` array"))?;
    if cues.is_empty() || cues.len() > MAX_RHUBARB_CUES {
        return Err(bad(cmd, format!("`mouthCues` count must be 1..={MAX_RHUBARB_CUES}")));
    }

    let (dur, fps, offset, doc_w, doc_h) = {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        let tl = st.doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline"))?;
        (tl.duration, f64::from(tl.fps.max(1.0)), tl.audio_offset as isize, st.doc.size.width as i32, st.doc.size.height as i32)
    };

    let mut frame_map: BTreeMap<usize, String> = BTreeMap::new();
    for cue in cues {
        let start = cue.get("start").and_then(Value::as_f64).filter(|n| n.is_finite() && *n >= 0.0).ok_or_else(|| bad(cmd, "cue.start invalid"))?;
        let end = cue.get("end").and_then(Value::as_f64).filter(|n| n.is_finite() && *n >= start).ok_or_else(|| bad(cmd, "cue.end invalid"))?;
        let val = cue.get("value").and_then(Value::as_str).unwrap_or("X").to_ascii_uppercase();
        let f0 = ((start * fps).floor() as isize + offset).max(0) as usize;
        let f1 = ((end * fps).ceil() as isize + offset).max(0) as usize;
        for f in f0.min(dur)..f1.min(dur) {
            frame_map.insert(f, val.clone());
        }
    }
    let seq: Vec<(usize, String)> = frame_map.into_iter().collect();
    let cx = p.get("x").and_then(Value::as_i64).map(|v| v as i32).unwrap_or(doc_w / 2);
    let cy = p.get("y").and_then(Value::as_i64).map(|v| v as i32).unwrap_or((doc_h * 2) / 3);
    let lid = p.get("layer").and_then(Value::as_u64).map(LayerId);
    let map = p.get("map").and_then(Value::as_object);

    let (applied, _) = apply_lip_sync_sequence(s, cmd, "Import Rhubarb Lip Sync", &seq, lid, (cx, cy), map)?;
    Ok(json!({ "framesUpdated": applied.len(), "cues": cues.len() }))
}

fn auto_lip_sync_cmd(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.bank.autoLipSync";
    let threshold = p.get("threshold").and_then(Value::as_f64).filter(|x| x.is_finite() && *x > 0.0).map_or(0.02, |x| x as f32);

    let (dur, fps, samples, doc_w, doc_h) = {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        let tl = st.doc.timeline.as_ref().ok_or_else(|| bad(cmd, "create a timeline first"))?;
        let audio = st.doc.audio.as_ref().filter(|a| !a.is_empty()).ok_or_else(|| bad(cmd, "import an audio track first"))?;
        let fps = f64::from(tl.fps.max(1.0));
        let total_sec = tl.duration as f64 / fps;
        let samples = audio.mix_mono_f32_slice(0.0, total_sec, 16_000);
        (tl.duration, fps, samples, st.doc.size.width as i32, st.doc.size.height as i32)
    };

    let spf = (16_000.0 / fps).max(1.0);

    let mut raw_poses = Vec::with_capacity(dur);
    for f in 0..dur {
        let s0 = (f as f64 * spf) as usize;
        let s1 = ((f + 1) as f64 * spf).ceil() as usize;
        let slice = samples.get(s0.min(samples.len())..s1.min(samples.len())).unwrap_or(&[]);
        if slice.is_empty() {
            raw_poses.push("X");
            continue;
        }
        let mut sq = 0.0f64;
        let mut zc = 0usize;
        for w in slice.windows(2) {
            sq += f64::from(w[0]) * f64::from(w[0]);
            if (w[0] >= 0.0) != (w[1] >= 0.0) {
                zc += 1;
            }
        }
        let rms = (sq / slice.len() as f64).sqrt() as f32;
        let zcr = zc as f32 / slice.len().max(1) as f32;
        let pose = if rms < threshold {
            "X"
        } else if rms < threshold * 2.2 {
            if zcr > 0.25 { "F" } else { "B" }
        } else if rms < threshold * 4.5 {
            if zcr > 0.22 { "E" } else { "C" }
        } else {
            "D"
        };
        raw_poses.push(pose);
    }
    let seq: Vec<(usize, String)> = raw_poses.into_iter().enumerate().map(|(f, code)| (f, code.to_string())).collect();
    let cx = p.get("x").and_then(Value::as_i64).map(|v| v as i32).unwrap_or(doc_w / 2);
    let cy = p.get("y").and_then(Value::as_i64).map(|v| v as i32).unwrap_or((doc_h * 2) / 3);
    let lid = p.get("layer").and_then(Value::as_u64).map(LayerId);
    let map = p.get("map").and_then(Value::as_object);

    let (applied, distinct) = apply_lip_sync_sequence(s, cmd, "Offline Auto Lip-Sync", &seq, lid, (cx, cy), map)?;
    Ok(json!({ "framesAnalyzed": applied.len(), "distinctPoses": distinct }))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ImpactPreset {
    SpeedlinesRadial,
    PartialSubjectInvert,
    Halftone,
    ScreenFlash,
}

impl ImpactPreset {
    fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "speedlines" | "speedlines_radial" => Some(Self::SpeedlinesRadial),
            "partial_invert" | "invert" => Some(Self::PartialSubjectInvert),
            "halftone" => Some(Self::Halftone),
            "screen_flash" | "flash" => Some(Self::ScreenFlash),
            _ => None,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::SpeedlinesRadial => "speedlines",
            Self::PartialSubjectInvert => "partial_invert",
            Self::Halftone => "halftone",
            Self::ScreenFlash => "screen_flash",
        }
    }
}

fn subject_focal_center(base: Option<&Surface>, bounds: Rect) -> (f32, f32, f32) {
    let fallback_cx = bounds.x0 as f32 + bounds.width() as f32 * 0.5;
    let fallback_cy = bounds.y0 as f32 + bounds.height() as f32 * 0.5;
    let min_dim = (bounds.width().min(bounds.height()) as f32).max(8.0);
    let Some(src) = base else {
        return (fallback_cx, fallback_cy, min_dim * 0.25);
    };
    let cb = src.content_bounds().intersect(&bounds);
    if cb.is_empty() {
        return (fallback_cx, fallback_cy, min_dim * 0.25);
    }
    let cx = cb.x0 as f32 + cb.width() as f32 * 0.5;
    let cy = cb.y0 as f32 + cb.height() as f32 * 0.5;
    let r = (cb.width().max(cb.height()) as f32 * 0.5).max(8.0);
    (cx, cy, r)
}

fn hash_sector(sector: i32) -> f32 {
    let mut x = (sector as u32).wrapping_mul(0x9e37_79b1);
    x ^= x >> 16;
    x = x.wrapping_mul(0x85eb_ca6b);
    x ^= x >> 13;
    (x & 0xFFFF) as f32 / 65535.0
}

fn render_speedlines_radial(base: Option<&Surface>, bounds: Rect, fmt: PixelFormat, intensity: f32) -> Surface {
    let mut out = Surface::new(fmt);
    let (cx, cy, subj_r) = subject_focal_center(base, bounds);
    let max_dim = (bounds.width().max(bounds.height()) as f32).max(16.0);
    let inner_r = (subj_r * (1.15 - 0.55 * intensity)).max(max_dim * 0.10);
    let step = 0.085 - 0.025 * intensity;

    for y in bounds.y0..bounds.y1 {
        for x in bounds.x0..bounds.x1 {
            if let Some(src) = base {
                let s = read_pixel_rgba(src, x, y);
                if s[3] > 0.05 {
                    out.write_pixel(x, y, &from_rgba(&fmt, s));
                    continue;
                }
            }
            let dx = x as f32 + 0.5 - cx;
            let dy = y as f32 + 0.5 - cy;
            let dist = dx.hypot(dy);
            let ang = dy.atan2(dx) + std::f32::consts::PI;
            let sector = (ang / step).floor() as i32;
            let frac = (ang / step) - sector as f32;
            let h0 = hash_sector(sector);
            let h1 = hash_sector(sector.wrapping_add(97));
            let reach = inner_r * (0.78 + 0.55 * h0);
            let width = 0.14 + 0.24 * intensity * h1;
            if dist > reach && (frac - 0.5).abs() < width * 0.5 {
                let fade = ((dist - reach) / (max_dim * 0.25)).clamp(0.0, 1.0);
                let alpha = (0.55 + 0.45 * intensity) * fade;
                let rgb = if sector.rem_euclid(5) == 0 { [0.98, 0.98, 0.95] } else { [0.04, 0.04, 0.06] };
                out.write_pixel(x, y, &from_rgba(&fmt, [rgb[0], rgb[1], rgb[2], alpha]));
            }
        }
    }
    out
}

fn has_drawn_neighbor(src: &Surface, x: i32, y: i32, bounds: Rect) -> bool {
    for dy in -2..=2 {
        for dx in -2..=2 {
            if dx == 0 && dy == 0 {
                continue;
            }
            let nx = x + dx;
            let ny = y + dy;
            if bounds.contains(nx, ny) && read_pixel_rgba(src, nx, ny)[3] > 0.2 {
                return true;
            }
        }
    }
    false
}

fn invert_subject_pixel(rgba: [f32; 4], intensity: f32) -> [f32; 4] {
    let [r, g, b, a] = rgba;
    let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let inv = [1.0 - r, 1.0 - g, 1.0 - b];
    let stark = if luma < 0.45 { [0.98, 0.98, 1.0] } else { [0.04, 0.04, 0.07] };
    let mix = intensity.clamp(0.0, 1.0);
    [
        inv[0] + (stark[0] - inv[0]) * mix,
        inv[1] + (stark[1] - inv[1]) * mix,
        inv[2] + (stark[2] - inv[2]) * mix,
        a,
    ]
}

fn render_partial_subject_invert(base: Option<&Surface>, bounds: Rect, fmt: PixelFormat, intensity: f32) -> Surface {
    let mut out = Surface::new(fmt);
    let Some(src) = base.filter(|s| !s.content_bounds().intersect(&bounds).is_empty()) else {
        let (cx, cy, subj_r) = subject_focal_center(None, bounds);
        let r_max = subj_r * 0.95;
        let dark = from_rgba(&fmt, [0.04, 0.04, 0.07, 0.92 * intensity]);
        for y in bounds.y0..bounds.y1 {
            for x in bounds.x0..bounds.x1 {
                let dx = x as f32 + 0.5 - cx;
                let dy = y as f32 + 0.5 - cy;
                let dist = dx.hypot(dy);
                let cross = (dx.abs() < 2.5 || dy.abs() < 2.5) && dist < r_max;
                if cross || (dist - r_max * 0.45).abs() < 2.0 {
                    out.write_pixel(x, y, &dark);
                }
            }
        }
        return out;
    };

    let cb = src.content_bounds().intersect(&bounds);
    let scan = Rect::new(
        (cb.x0 - 2).max(bounds.x0),
        (cb.y0 - 2).max(bounds.y0),
        (cb.x1 + 2).min(bounds.x1),
        (cb.y1 + 2).min(bounds.y1),
    );
    let rim_ink = from_rgba(&fmt, [0.04, 0.04, 0.07, (0.92 * intensity).clamp(0.15, 1.0)]);

    for y in scan.y0..scan.y1 {
        for x in scan.x0..scan.x1 {
            let rgba = read_pixel_rgba(src, x, y);
            if rgba[3] > 0.05 {
                out.write_pixel(x, y, &from_rgba(&fmt, invert_subject_pixel(rgba, intensity)));
            } else if has_drawn_neighbor(src, x, y, bounds) {
                out.write_pixel(x, y, &rim_ink);
            }
        }
    }
    out
}

fn render_halftone(base: Option<&Surface>, bounds: Rect, fmt: PixelFormat, intensity: f32) -> Surface {
    let mut out = Surface::new(fmt);
    let (cx, cy, subj_r) = subject_focal_center(base, bounds);
    let max_r = (bounds.width().max(bounds.height()) as f32 * 0.55).max(16.0);
    let cell = (9.0 - 3.5 * intensity).clamp(5.0, 9.0);
    let cos45 = std::f32::consts::FRAC_1_SQRT_2;

    for y in bounds.y0..bounds.y1 {
        for x in bounds.x0..bounds.x1 {
            let px = x as f32 + 0.5;
            let py = y as f32 + 0.5;
            let rx = (px * cos45 - py * cos45) / cell;
            let ry = (px * cos45 + py * cos45) / cell;
            let dot_d = (rx - rx.round()).hypot(ry - ry.round());

            if let Some(src) = base {
                let s = read_pixel_rgba(src, x, y);
                if s[3] > 0.05 {
                    let luma = 0.2126 * s[0] + 0.7152 * s[1] + 0.0722 * s[2];
                    if luma < 0.22 {
                        out.write_pixel(x, y, &from_rgba(&fmt, [0.04, 0.04, 0.06, s[3]]));
                    } else {
                        let dot_r = (1.0 - luma) * 0.45 * intensity + 0.12;
                        let c = if dot_d < dot_r { [0.06, 0.06, 0.08, s[3]] } else { [0.98, 0.98, 0.96, s[3]] };
                        out.write_pixel(x, y, &from_rgba(&fmt, c));
                    }
                    continue;
                }
            }

            let dist = (px - cx).hypot(py - cy);
            if dist > subj_r * 0.60 {
                let radial_t = ((dist - subj_r * 0.60) / max_r).clamp(0.0, 1.0);
                let dot_r = 0.44 * radial_t * intensity;
                if dot_d < dot_r {
                    out.write_pixel(x, y, &from_rgba(&fmt, [0.05, 0.05, 0.07, (0.85 * intensity).clamp(0.15, 1.0)]));
                }
            }
        }
    }
    out
}

fn render_screen_flash(base: Option<&Surface>, bounds: Rect, fmt: PixelFormat, intensity: f32) -> Surface {
    let mut out = Surface::new(fmt);
    let (cx, cy, subj_r) = subject_focal_center(base, bounds);
    let max_r = (subj_r * 2.2).max((bounds.width().min(bounds.height()) as f32) * 0.55).max(12.0);
    let boost = 0.45 + 0.50 * intensity;

    for y in bounds.y0..bounds.y1 {
        for x in bounds.x0..bounds.x1 {
            let dx = x as f32 + 0.5 - cx;
            let dy = y as f32 + 0.5 - cy;
            let dist = dx.hypot(dy);
            let ang = dy.atan2(dx);
            let star = ((ang * 6.0).cos().abs()).powf(4.0);
            let ray_reach = max_r * (0.55 + 0.75 * star);

            if let Some(src) = base {
                let s = read_pixel_rgba(src, x, y);
                if s[3] > 0.05 {
                    let flashed = [
                        s[0] + (1.0 - s[0]) * boost,
                        s[1] + (0.99 - s[1]) * boost,
                        s[2] + (0.94 - s[2]) * boost,
                        s[3],
                    ];
                    out.write_pixel(x, y, &from_rgba(&fmt, flashed));
                    continue;
                }
            }

            if dist < ray_reach {
                let falloff = (1.0 - dist / ray_reach).powf(1.4);
                let alpha = (falloff * (0.45 + 0.55 * intensity)).clamp(0.0, 1.0);
                if alpha > 0.02 {
                    out.write_pixel(x, y, &from_rgba(&fmt, [1.0, 0.99, 0.93, alpha]));
                }
            }
        }
    }
    out
}

fn make_impact_surface(base: Option<&Surface>, bounds: Rect, fmt: PixelFormat, preset: ImpactPreset, intensity: f32) -> Surface {
    if bounds.is_empty() {
        return Surface::new(fmt);
    }
    match preset {
        ImpactPreset::SpeedlinesRadial => render_speedlines_radial(base, bounds, fmt, intensity),
        ImpactPreset::PartialSubjectInvert => render_partial_subject_invert(base, bounds, fmt, intensity),
        ImpactPreset::Halftone => render_halftone(base, bounds, fmt, intensity),
        ImpactPreset::ScreenFlash => render_screen_flash(base, bounds, fmt, intensity),
    }
}

fn parse_impact_preset(cmd: &str, p: &Value) -> Result<ImpactPreset> {
    let raw = p.get("preset").or_else(|| p.get("style"));
    match raw {
        None | Some(Value::Null) => Ok(ImpactPreset::SpeedlinesRadial),
        Some(Value::String(s)) => ImpactPreset::parse(s).ok_or_else(|| bad(cmd, format!("unknown impact `preset` `{s}`"))),
        Some(_) => Err(bad(cmd, "`preset` must be a string")),
    }
}

fn apply_impact_camera_shake(doc: &mut Document, cur: usize, impact_f: usize, shake_px: f32, shake_frames: usize, intensity: f32) -> usize {
    let Some((duration, fps)) = doc.timeline.as_ref().map(|tl| (tl.duration, tl.fps)) else {
        return 0;
    };
    if shake_px <= 0.0 || shake_frames == 0 {
        return 0;
    }
    let rig = doc.cameras.get_or_insert_with(photocraft_doc::CameraRig::default);
    if rig.tracks.is_empty() {
        rig.add_camera(None, photocraft_doc::CameraAspectPreset::MatchCanvas);
    }
    let Some(cam) = rig.active_camera_mut() else {
        return 0;
    };
    let mut shake_keys = 0usize;
    cam.enabled = true;
    let base_pose = cam.eval_base_at(cur, fps);
    cam.set_key(CameraKey {
        frame: cur as u32,
        x: base_pose.x,
        y: base_pose.y,
        zoom: base_pose.zoom,
        rotation: base_pose.rotation,
        interp: CameraInterp::Linear,
        ..Default::default()
    });
    for i in 1..=shake_frames {
        let target_f = impact_f + i - 1;
        if target_f >= duration {
            break;
        }
        let sign = if !i.is_multiple_of(2) { 1.0 } else { -1.0 };
        let decay = 1.0 - (i as f32 / (shake_frames as f32 + 1.0));
        let dx = sign * shake_px * decay;
        let dy = -sign * shake_px * 0.6 * decay;
        cam.set_key(CameraKey {
            frame: target_f as u32,
            x: base_pose.x + dx,
            y: base_pose.y + dy,
            zoom: base_pose.zoom + 0.06 * intensity * decay,
            rotation: base_pose.rotation,
            interp: CameraInterp::Linear,
            ..Default::default()
        });
        shake_keys += 1;
    }
    let settle = (impact_f + shake_frames).min(duration.saturating_sub(1));
    cam.set_key(CameraKey {
        frame: settle as u32,
        x: base_pose.x,
        y: base_pose.y,
        zoom: base_pose.zoom,
        rotation: base_pose.rotation,
        interp: CameraInterp::Linear,
        ..Default::default()
    });
    doc.sync_legacy_timeline_camera();
    shake_keys + 1
}

fn impact_frame_cmd(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.preset.impactFrame";
    if !p.is_object() && !p.is_null() {
        return Err(bad(cmd, "expected JSON object"));
    }
    let hold_frames = match p.get("holdFrames").filter(|v| !v.is_null()) {
        Some(v) => v.as_u64().and_then(|n| usize::try_from(n).ok()).filter(|n| (1..=4).contains(n)).ok_or_else(|| bad(cmd, "`holdFrames` must be 1..=4"))?,
        None => 1,
    };
    let preset = parse_impact_preset(cmd, p)?;
    let intensity = match p.get("intensity").filter(|v| !v.is_null()) {
        Some(v) => v.as_f64().filter(|x| x.is_finite() && (0.05..=1.0).contains(x)).ok_or_else(|| bad(cmd, "`intensity` must be 0.05..=1.0"))? as f32,
        None => 0.85,
    };
    let shake_px = match p.get("shakePx").filter(|v| !v.is_null()) {
        Some(v) => v.as_f64().filter(|x| x.is_finite() && (0.0..=40.0).contains(x)).ok_or_else(|| bad(cmd, "`shakePx` must be 0..=40"))? as f32,
        None => 14.0,
    };
    let shake_frames = match p.get("shakeFrames").filter(|v| !v.is_null()) {
        Some(v) => v.as_u64().and_then(|n| usize::try_from(n).ok()).filter(|n| *n <= 8).ok_or_else(|| bad(cmd, "`shakeFrames` must be 0..=8"))?,
        None => if shake_px > 0.0 { (hold_frames + 2).min(4) } else { 0 },
    };

    s.edit("Impact Frame Preset", |doc, active| {
        crate::video_cmds::store(doc);
        let fmt = doc.pixel_format();
        let bounds = doc.bounds();
        let lid = *active;
        let lid = lid.filter(|id| doc.layer(*id).is_some_and(|l| l.video.is_some())).ok_or_else(|| bad(cmd, "select an animation layer"))?;
        let tl = doc.timeline.as_mut().ok_or_else(|| bad(cmd, "no timeline"))?;
        let cur = tl.current.min(tl.duration.saturating_sub(1));
        let impact_f = cur + 1;
        let total_insert = hold_frames + 1;
        tl.duration = (tl.duration + total_insert).min(photocraft_doc::video::MAX_FRAMES);

        let (base_cid, base_surf) = {
            let v = doc.layer(lid).and_then(|l| l.video.as_ref());
            let cid = v.and_then(|vid| vid.cel_at(cur)).unwrap_or(CelId::EMPTY);
            let surf = v.and_then(|vid| vid.frame(cur)).cloned();
            (cid, surf)
        };
        let impact_surf = make_impact_surface(base_surf.as_ref(), bounds, fmt, preset, intensity);

        if let Some(l) = doc.layer_mut(lid)
            && let Some(v) = &mut l.video
        {
            v.insert_frames_at(impact_f, total_insert, fmt);
            let mut cel = Cel::from_surface(impact_surf);
            cel.kind = CelKind::Key;
            let impact_cid = v.push_cel(cel);
            if let Some(slot) = v.exposure.get_mut(impact_f) {
                *slot = impact_cid;
            }
            for k in 1..=hold_frames {
                if let Some(slot) = v.exposure.get_mut(impact_f + k) {
                    *slot = base_cid;
                }
            }
            v.touch();
        }
        let dur_after = doc.timeline.as_ref().map_or(1, |t| t.duration);
        crate::video_cmds::resize_layers(doc, dur_after, fmt);

        let shake_keys = apply_impact_camera_shake(doc, cur, impact_f, shake_px, shake_frames, intensity);
        crate::video_cmds::sync(doc);
        Ok(json!({
            "frame": cur,
            "impactFrame": impact_f,
            "holdFrames": hold_frames,
            "preset": preset.as_str(),
            "intensity": intensity,
            "shakeKeys": shake_keys,
        }))
    })
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        CommandSpec {
            id: "animation.bank.saveSwatch",
            label: "Save Pose Swatch to Bank",
            menu: &[],
            shortcut: None,
            params: r##"{name:str, category?:"mouth"|"eye"|"hand"|"prop"|"pose", tags?:[str]|str, frame?:usize, layer?:u64} → {id, name, category, tags, width, height}"##,
            enabled: has_doc,
            journal: false,
            run: save_swatch_cmd,
        },
        CommandSpec {
            id: "animation.bank.list",
            label: "List Pose Bank Swatches",
            menu: &[],
            shortcut: None,
            params: r##"{category?:"mouth"|"eye"|"hand"|"prop"|"pose", tag?:str, query?:str} → {items:[{id, name, category, tags, width, height}]}"##,
            enabled: has_doc,
            journal: false,
            run: list_swatches_cmd,
        },
        CommandSpec {
            id: "animation.bank.delete",
            label: "Delete Pose Bank Swatch",
            menu: &[],
            shortcut: None,
            params: r##"{id:str} → {deleted:bool}"##,
            enabled: has_doc,
            journal: false,
            run: delete_swatch_cmd,
        },
        CommandSpec {
            id: "animation.bank.applySwatch",
            label: "Apply Pose Swatch to Frame",
            menu: &[],
            shortcut: None,
            params: r##"{id:str, frame?:usize, x?:i32, y?:i32, replace?:false, layer?:u64} → {applied, frame, width, height}"##,
            enabled: has_doc,
            journal: true,
            run: apply_swatch_cmd,
        },
        CommandSpec {
            id: "animation.bank.importRhubarb",
            label: "Import Rhubarb Lip-Sync JSON",
            menu: &[],
            shortcut: None,
            params: r##"{json:str|obj, layer?:u64, x?:i32, y?:i32, map?:obj} → {framesUpdated, cues}"##,
            enabled: has_timeline,
            journal: true,
            run: import_rhubarb_cmd,
        },
        CommandSpec {
            id: "animation.bank.autoLipSync",
            label: "Auto Lip-Sync from Audio",
            menu: &[],
            shortcut: None,
            params: r##"{layer?:u64, x?:i32, y?:i32, threshold?:f32, map?:obj} → {framesAnalyzed, distinctPoses}"##,
            enabled: has_audio_timeline,
            journal: true,
            run: auto_lip_sync_cmd,
        },
        CommandSpec {
            id: "animation.preset.impactFrame",
            label: "Insert Impact Frame + Camera Shake",
            menu: &[],
            shortcut: None,
            params: r##"{preset?:"speedlines"|"partial_invert"|"halftone"|"screen_flash", intensity?:0.05..=1.0, holdFrames?:1..=4, style?:"flash"|"invert", shakePx?:0..=40, shakeFrames?:0..=8} → {frame, impactFrame, holdFrames, preset, intensity, shakeKeys}"##,
            enabled: has_timeline,
            journal: true,
            run: impact_frame_cmd,
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use photocraft_doc::audio::AudioTimeline;

    #[test]
    fn bank_save_list_apply_and_delete_roundtrip() {
        let tmp = tempfile::tempdir().unwrap();
        let mut src = Surface::new(PixelFormat::RGBA8);
        src.write_pixel(2, 2, &[1.0, 0.2, 0.3, 1.0]);
        let tags = normalize_tags(Some(&json!(["فم", "غضب", "angry", "فم"])));
        assert_eq!(tags, vec!["فم", "غضب", "angry"]);

        let meta = save_swatch_in(tmp.path(), "mouth_test_ah", "Test Ah", "mouth", tags, &src, Rect::new(0, 0, 6, 6)).unwrap();
        assert_eq!(meta.id, "mouth_test_ah");
        assert_eq!(meta.tags.len(), 3);

        let items = list_swatches_in(tmp.path(), Some("mouth"), Some("غضب"), Some("test")).unwrap();
        assert_eq!(items.len(), 1);
        let (loaded, w, h) = load_swatch_in(tmp.path(), "mouth_test_ah", PixelFormat::RGBA8).unwrap();
        assert_eq!((w, h), (6, 6));
        assert!(!loaded.content_bounds().is_empty());

        assert!(delete_swatch_in(tmp.path(), "mouth_test_ah"));
        assert!(list_swatches_in(tmp.path(), None, None, None).unwrap().is_empty());
    }

    #[test]
    fn bank_autocrops_strips_white_bg_and_supports_arabic_names() {
        let tmp = tempfile::tempdir().unwrap();
        let mut doc = Document::new("Pose", Size::new(24, 24), ColorMode::Rgb, SampleType::U8);
        let mut layer = Layer::raster("Background", PixelFormat::RGBA8);
        layer.locks.transparency = true;
        layer.locks.position = true;
        if let Some(surf) = layer.surface_mut() {
            for y in 0..24 {
                for x in 0..24 {
                    surf.write_pixel(x, y, &[1.0, 1.0, 1.0, 1.0]);
                }
            }
            for y in 8..14 {
                for x in 10..16 {
                    surf.write_pixel(x, y, &[0.05, 0.05, 0.05, 1.0]);
                }
            }
        }
        let lid = layer.id;
        doc.layers.push(layer);
        let surf = doc.layer(lid).unwrap().surface().unwrap().clone();
        let (cropped, cw, ch) = extract_cropped_transparent_swatch(&doc, lid, &surf).unwrap();
        assert_eq!((cw, ch), (6, 6));

        let ar_id = swatch_id_for("eye", "عين - غضب");
        assert!(valid_id("test", &ar_id).is_ok());
        save_swatch_in(tmp.path(), &ar_id, "عين - غضب", "eye", vec!["غضب".into()], &cropped, Rect::new(0, 0, 6, 6)).unwrap();

        let found = list_swatches_in(tmp.path(), None, None, Some("عين غضب")).unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].name, "عين - غضب");

        let (reloaded, rw, rh) = load_swatch_in(tmp.path(), &ar_id, PixelFormat::RGBA8).unwrap();
        assert_eq!((rw, rh), (6, 6));
        assert!(read_pixel_rgba(&reloaded, 0, 0)[3] > 0.9);
    }

    #[test]
    fn rhubarb_and_offline_auto_lip_sync_populate_timeline_cels() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 48, "height": 48, "background": "transparent"})).unwrap();
        s.execute("timeline.create", json!({"duration": 6, "fps": 12.0})).unwrap();

        let rhubarb = json!({
            "mouthCues": [
                { "start": 0.0, "end": 0.2, "value": "A" },
                { "start": 0.2, "end": 0.4, "value": "D" }
            ]
        });
        let r = s.execute("animation.bank.importRhubarb", json!({ "json": rhubarb })).unwrap();
        assert!(r["framesUpdated"].as_u64().unwrap() >= 4);

        s.edit("Attach Audio", |doc, _| {
            let mut samples = vec![0.0f32; 4000];
            for (i, sp) in samples.iter_mut().enumerate() {
                if i > 1000 && i < 3000 {
                    *sp = (i as f32 * 0.25).sin() * 0.6;
                }
            }
            doc.audio = Some(AudioTimeline::from_f32_samples("voice.wav", &samples, 8000, 1).map_err(EngineError::Other)?);
            Ok(())
        })
        .unwrap();

        let auto_res = s.execute("animation.bank.autoLipSync", json!({})).unwrap();
        assert_eq!(auto_res["framesAnalyzed"], 6);
        assert!(auto_res["distinctPoses"].as_u64().unwrap() >= 2);
    }

    #[test]
    fn impact_frame_presets_preserve_transparent_canvas_and_exact_timing() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 48, "height": 48, "background": "transparent"})).unwrap();
        s.execute("timeline.create", json!({"duration": 6, "fps": 12.0})).unwrap();
        s.execute("layer.new.layer", json!({"name": "Hero"})).unwrap();
        s.execute("select.rect", json!({"x": 16, "y": 16, "width": 12, "height": 12})).unwrap();
        s.execute("edit.fill", json!({"color": "#112233"})).unwrap();
        s.execute("select.deselect", json!({})).unwrap();

        let res = s
            .execute("animation.preset.impactFrame", json!({"preset": "partial_invert", "intensity": 0.9, "holdFrames": 1, "shakePx": 16.0}))
            .unwrap();
        assert_eq!(res["holdFrames"], 1);
        assert_eq!(res["preset"], "partial_invert");
        assert!(res["shakeKeys"].as_u64().unwrap() >= 3);

        let st = s.active().unwrap();
        let tl = st.doc.timeline.as_ref().unwrap();
        assert_eq!(tl.duration, 8);
        assert!(tl.camera.as_ref().is_some_and(|c| !c.keys.is_empty()));

        let v = st.doc.layer(st.active_layer.unwrap()).unwrap().video.as_ref().unwrap();
        let impact_surf = v.frame(1).unwrap();
        // Partial Subject Invert must keep empty corners transparent (not solid black canvas).
        assert!(read_pixel_rgba(impact_surf, 0, 0)[3] < 0.01);
        assert!(read_pixel_rgba(impact_surf, 20, 20)[3] > 0.9);
        // Hold frame right after impact holds the base cel without blank gaps.
        assert_eq!(v.cel_at(2), v.cel_at(0));

        for preset in ["speedlines", "halftone", "screen_flash"] {
            let r = s.execute("animation.preset.impactFrame", json!({"preset": preset, "intensity": 0.75})).unwrap();
            assert_eq!(r["preset"], preset);
        }

        for bad in [json!({"holdFrames": 99}), json!({"preset": "bad"}), json!({"intensity": 5.0}), json!({"shakePx": 500})] {
            assert!(s.execute("animation.preset.impactFrame", bad).is_err());
        }
    }
}
