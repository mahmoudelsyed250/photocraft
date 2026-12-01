//! Stage 3B Pose & Lip-Sync Bank, Rhubarb Lip Sync JSON import, Offline Auto Lip-Sync
//! (`RMS` + Zero-Crossing Rate from `Document.audio`), and one-click `Impact Frame` preset (`I.6`).

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use photocraft_color::{ColorMode, PixelFormat, SampleType};
use photocraft_doc::camera::{CameraInterp, CameraKey, CameraTrack};
use photocraft_doc::{Cel, CelId, CelKind, Document, Layer, LayerId, Size};
use photocraft_geom::Rect;
use photocraft_raster::{Surface, from_rgba, to_rgba};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::commands::CommandSpec;
use crate::{EngineError, Result, Session};

const MAX_SWATCH_ITEMS: usize = 512;
const MAX_RHUBARB_CUES: usize = 20_000;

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
        _ => "mouth".into(),
    }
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
fn list_swatches_in(dir: &Path, cat_filter: Option<&str>) -> Result<Vec<BankEntryMeta>> {
    if !dir.exists() {
        return Ok(Vec::new());
    }
    let mut items = Vec::new();
    let entries = std::fs::read_dir(dir).map_err(|e| EngineError::Other(format!("cannot read anim_bank dir: {e}")))?;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let Ok(raw) = std::fs::read_to_string(&p) else { continue };
        let Ok(meta) = serde_json::from_str::<BankEntryMeta>(&raw) else { continue };
        if cat_filter.is_none_or(|cf| meta.category.eq_ignore_ascii_case(cf)) {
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
fn save_swatch_in(dir: &Path, id: &str, name: &str, category: &str, src: &Surface, bounds: Rect) -> Result<BankEntryMeta> {
    std::fs::create_dir_all(dir).map_err(|e| EngineError::Other(format!("cannot create anim_bank dir: {e}")))?;
    let png = surface_to_png_bytes(src, bounds)?;
    let meta = BankEntryMeta {
        id: id.to_string(),
        name: name.to_string(),
        category: category.to_string(),
        width: bounds.width(),
        height: bounds.height(),
    };
    std::fs::write(dir.join(format!("{id}.png")), png).map_err(|e| EngineError::Other(format!("cannot write swatch PNG: {e}")))?;
    let json_txt = serde_json::to_string_pretty(&meta).map_err(|e| EngineError::Other(e.to_string()))?;
    std::fs::write(dir.join(format!("{id}.json")), json_txt).map_err(|e| EngineError::Other(format!("cannot write swatch metadata: {e}")))?;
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
    if std::fs::remove_file(dir.join(format!("{id}.json"))).is_ok() {
        removed = true;
    }
    removed
}

#[cfg(target_arch = "wasm32")]
fn list_swatches_in(_: &Path, _: Option<&str>) -> Result<Vec<BankEntryMeta>> {
    Err(EngineError::Other("pose bank disk storage is unavailable in web builds".into()))
}

#[cfg(target_arch = "wasm32")]
fn save_swatch_in(_: &Path, _: &str, _: &str, _: &str, _: &Surface, _: Rect) -> Result<BankEntryMeta> {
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

fn stamp_surface(dst: &mut Surface, src: &Surface, src_w: u32, src_h: u32, dx: i32, dy: i32, bounds: Rect) {
    let sfmt = src.format();
    let dfmt = dst.format();
    let ch = sfmt.channels().clamp(1, 8);
    let mut buf = [0.0f32; 8];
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
            src.read_pixel(sx, sy, &mut buf[..ch]);
            let rgba = to_rgba(&sfmt, &buf[..ch]);
            if rgba[3] > 0.01 {
                dst.write_pixel(cx, tx, &from_rgba(&dfmt, rgba));
            }
        }
    }
}

fn active_or_target_surface(doc: &Document, layer: Option<LayerId>, frame: usize) -> Option<(LayerId, Surface, Rect)> {
    let id = layer?;
    let l = doc.layer(id)?;
    let surf = match &l.video {
        Some(v) => v.frame(frame.min(v.len().saturating_sub(1)))?,
        None => l.surface()?,
    };
    let bounds = surf.content_bounds();
    let area = if bounds.is_empty() { doc.bounds() } else { bounds };
    Some((id, surf.clone(), area))
}

fn save_swatch_cmd(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.bank.saveSwatch";
    if !p.is_object() {
        return Err(bad(cmd, "expected JSON object"));
    }
    let name = p.get("name").and_then(Value::as_str).map(str::trim).filter(|n| !n.is_empty()).ok_or_else(|| bad(cmd, "`name` is required"))?;
    let category = normalize_category(p.get("category").and_then(Value::as_str).unwrap_or("mouth"));
    let base_id = sanitize_id(&format!("{category}_{name}"));
    if base_id.is_empty() {
        return Err(bad(cmd, "`name` must contain ASCII letters or digits"));
    }
    let st = s.active().ok_or(EngineError::NoDocument)?;
    let lid = p.get("layer").and_then(Value::as_u64).map(LayerId).or(st.active_layer).ok_or(EngineError::NoDocument)?;
    let frame = p.get("frame").and_then(Value::as_u64).map(|f| f as usize).unwrap_or_else(|| st.doc.timeline.as_ref().map_or(0, |t| t.current));
    let (_, surf, area) = active_or_target_surface(&st.doc, Some(lid), frame).ok_or_else(|| bad(cmd, "active layer has no raster pixels"))?;
    let dir = default_bank_dir()?;
    let meta = save_swatch_in(&dir, &base_id, name, &category, &surf, area)?;
    Ok(json!({ "id": meta.id, "name": meta.name, "category": meta.category, "width": meta.width, "height": meta.height }))
}

fn list_swatches_cmd(_: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.bank.list";
    if !p.is_object() && !p.is_null() {
        return Err(bad(cmd, "expected JSON object"));
    }
    let filter = p.get("category").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty());
    let dir = default_bank_dir()?;
    let items = list_swatches_in(&dir, filter)?;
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
            stamp_surface(&mut surf, &swatch, sw, sh, dx, dy, bounds);
            let cid = v.push_cel(Cel::from_surface(surf));
            if let Some(slot) = v.exposure.get_mut(f) {
                *slot = cid;
            }
            v.touch();
        } else if let Some(s_mut) = l.surface_mut() {
            if replace {
                *s_mut = Surface::new(fmt);
            }
            stamp_surface(s_mut, &swatch, sw, sh, dx, dy, bounds);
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
            stamp_surface(&mut out, &sw, w, h, center.0 - w as i32 / 2, center.1 - h as i32 / 2, bounds);
            out
        } else if let Some(dir) = &bank_dir
            && let Ok((sw, w, h)) = load_swatch_in(dir, &format!("mouth_{}", code.to_ascii_lowercase()), fmt)
        {
            let mut out = Surface::new(fmt);
            stamp_surface(&mut out, &sw, w, h, center.0 - w as i32 / 2, center.1 - h as i32 / 2, bounds);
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

    let (dur, fps, offset, sr, pcm_bytes, doc_w, doc_h) = {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        let tl = st.doc.timeline.as_ref().ok_or_else(|| bad(cmd, "create a timeline first"))?;
        let audio = st.doc.audio.as_ref().ok_or_else(|| bad(cmd, "import a WAV audio track first"))?;
        (
            tl.duration,
            f64::from(tl.fps.max(1.0)),
            tl.audio_offset,
            audio.sample_rate.max(1) as f64,
            audio.pcm_i16_le.clone(),
            st.doc.size.width as i32,
            st.doc.size.height as i32,
        )
    };

    let samples: Vec<f32> = pcm_bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&pair| f32::from(i16::from_le_bytes(pair)) / 32_768.0)
        .collect();
    let spf = (sr / fps).max(1.0);

    let mut raw_poses = Vec::with_capacity(dur);
    for f in 0..dur {
        let shifted = f as i64 - i64::from(offset);
        if shifted < 0 {
            raw_poses.push("X");
            continue;
        }
        let s0 = ((shifted as f64) * spf) as usize;
        let s1 = (((shifted + 1) as f64) * spf).ceil() as usize;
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

fn make_impact_surface(base: Option<&Surface>, bounds: Rect, fmt: PixelFormat, invert_style: bool) -> Surface {
    let mut out = Surface::new(fmt);
    if bounds.is_empty() {
        return out;
    }
    if invert_style && let Some(src) = base {
        let sfmt = src.format();
        let ch = sfmt.channels().clamp(1, 8);
        let mut buf = [0.0f32; 8];
        let black = from_rgba(&fmt, [0.05, 0.05, 0.08, 1.0]);
        let white = from_rgba(&fmt, [0.98, 0.98, 0.96, 1.0]);
        for y in bounds.y0..bounds.y1 {
            for x in bounds.x0..bounds.x1 {
                src.read_pixel(x, y, &mut buf[..ch]);
                let rgba = to_rgba(&sfmt, &buf[..ch]);
                if rgba[3] > 0.2 {
                    out.write_pixel(x, y, &white);
                } else {
                    out.write_pixel(x, y, &black);
                }
            }
        }
        return out;
    }

    let cx = bounds.x0 as f32 + bounds.width() as f32 * 0.5;
    let cy = bounds.y0 as f32 + bounds.height() as f32 * 0.5;
    let max_r = (bounds.width().min(bounds.height()) as f32 * 0.45).max(8.0);
    let white = from_rgba(&fmt, [1.0, 1.0, 0.95, 1.0]);
    for y in bounds.y0..bounds.y1 {
        for x in bounds.x0..bounds.x1 {
            let dx = x as f32 + 0.5 - cx;
            let dy = y as f32 + 0.5 - cy;
            let dist = dx.hypot(dy);
            let ang = dy.atan2(dx);
            let ray = ((ang * 10.0).cos().abs() > 0.85) && dist < max_r * 1.4;
            if dist < max_r * 0.35 || ray {
                out.write_pixel(x, y, &white);
            }
        }
    }
    out
}

fn impact_frame_cmd(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.preset.impactFrame";
    if !p.is_object() && !p.is_null() {
        return Err(bad(cmd, "expected JSON object"));
    }
    let hold_frames = match p.get("holdFrames").filter(|v| !v.is_null()) {
        Some(v) => v.as_u64().and_then(|n| usize::try_from(n).ok()).filter(|n| (1..=4).contains(n)).ok_or_else(|| bad(cmd, "`holdFrames` must be 1..=4"))?,
        None => 2,
    };
    let invert_style = match p.get("style").and_then(Value::as_str) {
        None | Some("flash") => false,
        Some("invert") => true,
        Some(other) => return Err(bad(cmd, format!("`style` must be \"flash\" or \"invert\", got `{other}`"))),
    };
    let shake_px = match p.get("shakePx").filter(|v| !v.is_null()) {
        Some(v) => v.as_f64().filter(|x| x.is_finite() && (0.0..=40.0).contains(x)).ok_or_else(|| bad(cmd, "`shakePx` must be 0..=40"))? as f32,
        None => 12.0,
    };
    let shake_frames = match p.get("shakeFrames").filter(|v| !v.is_null()) {
        Some(v) => v.as_u64().and_then(|n| usize::try_from(n).ok()).filter(|n| *n <= 8).ok_or_else(|| bad(cmd, "`shakeFrames` must be 0..=8"))?,
        None => 4,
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

        let base_surf = doc.layer(lid).and_then(|l| l.video.as_ref()).and_then(|v| v.frame(cur)).cloned();
        let impact_surf = make_impact_surface(base_surf.as_ref(), bounds, fmt, invert_style);

        if let Some(l) = doc.layer_mut(lid)
            && let Some(v) = &mut l.video
        {
            v.insert_frames_at(impact_f, total_insert, fmt);
            let _ = v.extend_hold_by(cur, hold_frames);
            let mut cel = Cel::from_surface(impact_surf);
            cel.kind = CelKind::Key;
            let cid = v.push_cel(cel);
            if let Some(slot) = v.exposure.get_mut(impact_f) {
                *slot = cid;
            }
            v.touch();
        }
        let dur_after = doc.timeline.as_ref().map_or(1, |t| t.duration);
        crate::video_cmds::resize_layers(doc, dur_after, fmt);

        let mut shake_keys = 0usize;
        if shake_px > 0.0
            && shake_frames > 0
            && let Some(tl) = doc.timeline.as_mut()
        {
            let cam = tl.camera.get_or_insert_with(CameraTrack::default);
            cam.enabled = true;
            let base_pose = cam.eval_at(cur);
            cam.set_key(CameraKey { frame: cur as u32, x: base_pose.x, y: base_pose.y, zoom: base_pose.zoom, rotation: base_pose.rotation, interp: CameraInterp::Linear });
            for i in 1..=shake_frames {
                let target_f = impact_f + i - 1;
                if target_f >= tl.duration {
                    break;
                }
                let sign = if i % 2 == 1 { 1.0 } else { -1.0 };
                let decay = 1.0 - (i as f32 / (shake_frames as f32 + 1.0));
                let dx = sign * shake_px * decay;
                let dy = -sign * shake_px * 0.6 * decay;
                cam.set_key(CameraKey {
                    frame: target_f as u32,
                    x: base_pose.x + dx,
                    y: base_pose.y + dy,
                    zoom: base_pose.zoom + 0.04 * decay,
                    rotation: base_pose.rotation,
                    interp: CameraInterp::Linear,
                });
                shake_keys += 1;
            }
            let settle = (impact_f + shake_frames).min(tl.duration.saturating_sub(1));
            cam.set_key(CameraKey {
                frame: settle as u32,
                x: base_pose.x,
                y: base_pose.y,
                zoom: base_pose.zoom,
                rotation: base_pose.rotation,
                interp: CameraInterp::Linear,
            });
            shake_keys += 1;
        }
        crate::video_cmds::sync(doc);
        Ok(json!({ "frame": cur, "impactFrame": impact_f, "holdFrames": hold_frames, "shakeKeys": shake_keys }))
    })
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        CommandSpec {
            id: "animation.bank.saveSwatch",
            label: "Save Pose Swatch to Bank",
            menu: &[],
            shortcut: None,
            params: r##"{name:str, category?:"mouth"|"hand"|"prop", frame?:usize, layer?:u64} → {id, name, category, width, height}"##,
            enabled: has_doc,
            journal: false,
            run: save_swatch_cmd,
        },
        CommandSpec {
            id: "animation.bank.list",
            label: "List Pose Bank Swatches",
            menu: &[],
            shortcut: None,
            params: r##"{category?:"mouth"|"hand"|"prop"} → {items:[{id, name, category, width, height}]}"##,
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
            params: r##"{holdFrames?:1..=4, style?:"flash"|"invert", shakePx?:0..=40, shakeFrames?:0..=8} → {frame, impactFrame, holdFrames, shakeKeys}"##,
            enabled: has_timeline,
            journal: true,
            run: impact_frame_cmd,
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use photocraft_doc::audio::AudioTrack;

    #[test]
    fn bank_save_list_apply_and_delete_roundtrip() {
        let tmp = tempfile::tempdir().unwrap();
        let mut src = Surface::new(PixelFormat::RGBA8);
        src.write_pixel(2, 2, &[1.0, 0.2, 0.3, 1.0]);
        let meta = save_swatch_in(tmp.path(), "mouth_test_ah", "Test Ah", "mouth", &src, Rect::new(0, 0, 6, 6)).unwrap();
        assert_eq!(meta.id, "mouth_test_ah");

        let items = list_swatches_in(tmp.path(), Some("mouth")).unwrap();
        assert_eq!(items.len(), 1);
        let (loaded, w, h) = load_swatch_in(tmp.path(), "mouth_test_ah", PixelFormat::RGBA8).unwrap();
        assert_eq!((w, h), (6, 6));
        assert!(!loaded.content_bounds().is_empty());

        assert!(delete_swatch_in(tmp.path(), "mouth_test_ah"));
        assert!(list_swatches_in(tmp.path(), None).unwrap().is_empty());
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
            doc.audio = Some(AudioTrack::from_f32_samples("voice.wav", &samples, 8000, 1).map_err(EngineError::Other)?);
            Ok(())
        })
        .unwrap();

        let auto_res = s.execute("animation.bank.autoLipSync", json!({})).unwrap();
        assert_eq!(auto_res["framesAnalyzed"], 6);
        assert!(auto_res["distinctPoses"].as_u64().unwrap() >= 2);
    }

    #[test]
    fn impact_frame_adds_hold_impact_cel_and_camera_shake_and_rejects_bad_params() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 48, "height": 48, "background": "transparent"})).unwrap();
        s.execute("timeline.create", json!({"duration": 6, "fps": 12.0})).unwrap();
        s.execute("layer.new.layer", json!({"name": "Hero"})).unwrap();
        s.execute("select.rect", json!({"x": 8, "y": 8, "width": 12, "height": 12})).unwrap();
        s.execute("edit.fill", json!({"color": "#112233"})).unwrap();
        s.execute("select.deselect", json!({})).unwrap();

        let res = s
            .execute("animation.preset.impactFrame", json!({"holdFrames": 2, "style": "invert", "shakePx": 16.0, "shakeFrames": 3}))
            .unwrap();
        assert_eq!(res["holdFrames"], 2);
        assert!(res["shakeKeys"].as_u64().unwrap() >= 3);
        let st = s.active().unwrap();
        assert!(st.doc.timeline.as_ref().unwrap().camera.as_ref().is_some_and(|c| !c.keys.is_empty()));

        for bad in [json!({"holdFrames": 99}), json!({"style": "bad"}), json!({"shakePx": 500})] {
            assert!(s.execute("animation.preset.impactFrame", bad).is_err());
        }
    }
}
