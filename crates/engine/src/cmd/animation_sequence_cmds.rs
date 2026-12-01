//! Image sequence import commands (`animation.layer.importSequence` and `animation.cel.importSequence`).
//!
//! Uses natural filename ordering (`shot_2.png` before `shot_10.png`), pre-checks the `MAX_FRAMES`
//! ceiling before reading or decoding any bytes, and enforces `MAX_FOOTAGE_BYTES`.

use std::cmp::Ordering;
use std::path::Path;

use photocraft_color::PixelFormat;
use photocraft_doc::{Cel, CelId, Layer, Timeline, VideoData, VideoSource};
use photocraft_raster::Surface;
use serde_json::{Value, json};

use crate::commands::CommandSpec;
use crate::{EngineError, Result, Session};

/// Frame storage limit across an imported image sequence (2 GiB).
const MAX_FOOTAGE_BYTES: u64 = 2 << 30;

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

/// Natural comparison so digit runs sort numerically (`shot_2.png` < `shot_10.png`).
pub fn natural_cmp(a: &str, b: &str) -> Ordering {
    let (mut x, mut y) = (a.chars().peekable(), b.chars().peekable());
    loop {
        match (x.peek().copied(), y.peek().copied()) {
            (None, None) => return a.cmp(b),
            (None, Some(_)) => return Ordering::Less,
            (Some(_), None) => return Ordering::Greater,
            (Some(c), Some(d)) if c.is_ascii_digit() && d.is_ascii_digit() => {
                let mut m = String::new();
                while let Some(ch) = x.peek().copied().filter(char::is_ascii_digit) {
                    m.push(ch);
                    x.next();
                }
                let mut n = String::new();
                while let Some(ch) = y.peek().copied().filter(char::is_ascii_digit) {
                    n.push(ch);
                    y.next();
                }
                let (mt, nt) = (m.trim_start_matches('0'), n.trim_start_matches('0'));
                match mt.len().cmp(&nt.len()).then_with(|| mt.cmp(nt)) {
                    Ordering::Equal => {}
                    o => return o,
                }
            }
            (Some(c), Some(d)) => {
                x.next();
                y.next();
                match c.to_lowercase().cmp(d.to_lowercase()) {
                    Ordering::Equal => {}
                    o => return o,
                }
            }
        }
    }
}

fn sort_paths_naturally(paths: &mut [String]) {
    paths.sort_by(|a, b| {
        let fa = Path::new(a).file_name().and_then(|s| s.to_str()).unwrap_or(a);
        let fb = Path::new(b).file_name().and_then(|s| s.to_str()).unwrap_or(b);
        natural_cmp(fa, fb).then_with(|| natural_cmp(a, b))
    });
}

fn parse_paths(cmd: &str, p: &Value) -> Result<Vec<String>> {
    if !matches!(p, Value::Object(_)) {
        return Err(bad(cmd, "expected a JSON object"));
    }
    let items = p.get("paths").and_then(Value::as_array).ok_or_else(|| bad(cmd, "`paths` must be a non-empty array of strings"))?;
    if items.is_empty() || items.len() > photocraft_doc::video::MAX_FRAMES {
        return Err(bad(cmd, format!("`paths` must contain 1..={} paths", photocraft_doc::video::MAX_FRAMES)));
    }
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let s = item.as_str().map(str::trim).filter(|s| !s.is_empty()).ok_or_else(|| bad(cmd, "every path in `paths` must be a non-empty string"))?;
        out.push(s.to_string());
    }
    sort_paths_naturally(&mut out);
    Ok(out)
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

#[cfg(not(target_arch = "wasm32"))]
fn load_sequence_surfaces(s: &Session, cmd: &str, paths: &[String], target_fmt: PixelFormat, doc_size: photocraft_geom::Size, center_align: bool) -> Result<Vec<Surface>> {
    let opts = crate::jobs::import_options(s.prefs());
    let mut surfaces = Vec::with_capacity(paths.len());
    let mut kept_bytes = 0u64;
    for path_str in paths {
        let path = Path::new(path_str);
        let bytes = crate::allocation::read_file_within(path, MAX_FOOTAGE_BYTES)
            .map_err(|e| EngineError::Other(format!("read `{}`: {e}", path.display())))?;
        let name = path.to_string_lossy();
        let mut imported = crate::file_cmds::import_with_options(&name, &bytes, &opts)?;
        if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("tga")) {
            photocraft_io::tga_alpha_channel_to_transparency(&mut imported);
        }
        let mut surface = crate::file_cmds::flattened_checked(&imported, target_fmt, cmd)?;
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
        kept_bytes = kept_bytes.saturating_add(photocraft_raster::stored_tiles_bytes(surface.tile_count() as u64, &surface.format()));
        if kept_bytes > MAX_FOOTAGE_BYTES {
            return Err(EngineError::Other(format!(
                "the image sequence exceeds the {} MiB memory limit",
                MAX_FOOTAGE_BYTES >> 20
            )));
        }
        surfaces.push(surface);
    }
    Ok(surfaces)
}

#[cfg(target_arch = "wasm32")]
fn load_sequence_surfaces(_s: &Session, _cmd: &str, _paths: &[String], _target_fmt: PixelFormat, _doc_size: photocraft_geom::Size, _center_align: bool) -> Result<Vec<Surface>> {
    Err(EngineError::Other("reading image sequence paths from disk is unavailable on the web".into()))
}

fn import_layer_sequence(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.layer.importSequence";
    let paths = parse_paths(cmd, p)?;
    let auto_extend = bool_opt(cmd, p, "autoExtendTimeline", true)?;
    let center_align = parse_center_align(cmd, p)?;
    let custom_name = match p.get("name") {
        None | Some(Value::Null) => None,
        Some(Value::String(name)) if !name.trim().is_empty() => Some(name.trim().to_string()),
        Some(v) => return Err(bad(cmd, format!("`name` must be a non-empty string, got {v}"))),
    };

    let (target_fmt, doc_size, timeline_step) = {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        let f = st.doc.pixel_format();
        let step = st.doc.timeline.as_ref().map_or(1, |t| t.step);
        (PixelFormat::new(f.mode, f.sample, true), st.doc.size, step)
    };
    let step = parse_step_mode(cmd, p, timeline_step)?;
    let total_frames = paths
        .len()
        .checked_mul(step)
        .filter(|&n| (1..=photocraft_doc::video::MAX_FRAMES).contains(&n))
        .ok_or_else(|| bad(cmd, format!("sequence exceeds the {} frame limit", photocraft_doc::video::MAX_FRAMES)))?;

    let surfaces = load_sequence_surfaces(s, cmd, &paths, target_fmt, doc_size, center_align)?;
    let image_count = surfaces.len();

    let layer_id = s.edit("Import Image Sequence Layer", move |doc, active| {
        crate::video_cmds::store(doc);
        let fmt = doc.pixel_format();
        if doc.timeline.is_none() {
            doc.timeline = Some(Timeline::new(total_frames, 12.0));
        }
        let fps = doc.timeline.as_ref().map_or(12.0, |t| t.fps);
        let mut cels = vec![Cel::blank(fmt)];
        let mut exposure = Vec::with_capacity(total_frames);
        for surf in surfaces {
            let cid = CelId(u32::try_from(cels.len()).unwrap_or(u32::MAX));
            cels.push(Cel::from_surface(surf));
            for _ in 0..step {
                exposure.push(cid);
            }
        }
        let mut v = VideoData::from_cels(cels, exposure, fps);
        v.source = VideoSource::Blank;
        v.original_frames = None;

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
        }
        if let Some(len) = sync_len {
            crate::video_cmds::sync_other_video_lengths(doc, len);
        }

        let name = custom_name.unwrap_or_else(|| doc.next_layer_name("Sequence"));
        let mut layer = Layer::raster(name, fmt);
        layer.video = Some(v);
        let id = crate::layer_place::insert_new(doc, *active, layer, crate::layer_place::Place::AutoEditable);
        *active = Some(id);
        crate::video_cmds::sync(doc);
        Ok(id)
    })?;

    Ok(json!({
        "layer": layer_id.0,
        "images": image_count,
        "frames": total_frames,
        "step": step,
    }))
}

fn import_cel_sequence(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.cel.importSequence";
    let paths = parse_paths(cmd, p)?;
    let mode = match p.get("mode") {
        None | Some(Value::Null) => "insert",
        Some(Value::String(m)) if m == "insert" || m == "replace" => m.as_str(),
        Some(v) => return Err(bad(cmd, format!("`mode` must be \"insert\" or \"replace\", got {v}"))),
    };
    let requested_at = match p.get("at").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => Some(
            v.as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .filter(|&n| n <= photocraft_doc::video::MAX_FRAMES)
                .ok_or_else(|| bad(cmd, format!("`at` must be a whole frame number from 0 to {}, got {v}", photocraft_doc::video::MAX_FRAMES)))?,
        ),
    };

    let center_align = parse_center_align(cmd, p)?;
    let (target_fmt, doc_size, timeline_step, at, v_len) = {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        let active_id = st.active_layer.ok_or_else(|| bad(cmd, "select an animation layer"))?;
        let layer = st.doc.layer(active_id).ok_or(EngineError::NoLayer(active_id))?;
        let v = layer.video.as_ref().ok_or_else(no_cels_err)?;
        let cur = st.doc.timeline.as_ref().map_or(0, |t| t.current).min(v.len().saturating_sub(1));
        let at = requested_at.unwrap_or(cur);
        let f = st.doc.pixel_format();
        let step = st.doc.timeline.as_ref().map_or(1, |t| t.step);
        (PixelFormat::new(f.mode, f.sample, true), st.doc.size, step, at, v.len())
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

    let surfaces = load_sequence_surfaces(s, cmd, &paths, target_fmt, doc_size, center_align)?;
    let image_count = surfaces.len();
    let replace_mode = mode == "replace";

    let layer_frames = s.edit("Import Image Sequence into Cels", move |doc, active| {
        crate::video_cmds::store(doc);
        let fmt = doc.pixel_format();
        let id = active.ok_or(EngineError::NoDocument)?;
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        let v = layer.video.as_mut().ok_or_else(no_cels_err)?;
        let mut new_ids = Vec::with_capacity(total_added);
        for surf in surfaces {
            let cid = v.push_cel(Cel::from_surface(surf));
            for _ in 0..step {
                new_ids.push(cid);
            }
        }
        if replace_mode {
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

    Ok(json!({
        "at": at,
        "images": image_count,
        "insertedFrames": total_added,
        "frames": layer_frames,
        "mode": mode,
        "step": step,
    }))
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
            r#"{paths:[str], stepMode?:"ones"|"timelineStep", autoExtendTimeline?:true, name?:str} → {layer, images, frames, step}"#,
            has_doc,
            |s, p| import_layer_sequence(s, p)
        ),
        spec!(
            "animation.cel.importSequence",
            "Import Image Sequence into Layer",
            r#"{paths:[str], mode?:"insert"|"replace", stepMode?:"ones"|"timelineStep", at?:current} → {at, images, insertedFrames, frames, mode, step}"#,
            has_video,
            |s, p| import_cel_sequence(s, p)
        ),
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
}
