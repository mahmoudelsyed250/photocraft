//! Animator Coloring Suite commands (`I.3`): gap-closing smart bucket with under-lineart area
//! scaling, freehand Enclose & Fill for pockets, frame-range guided multi-frame fill across unique
//! `CelId`s in one Undo step, and dominant Character Color Swatch extraction.

use std::collections::BTreeSet;

use photocraft_algo::anim_fill::{
    MAX_AREA_SCALE, MAX_GAP_RADIUS, SmartFillOptions, enclose_and_fill_mask, extract_dominant_swatches, smart_bucket_mask, write_mask_to_surface,
};
use photocraft_doc::{CelId, Document, LayerId};
use photocraft_raster::Surface;
use serde_json::{Value, json};

use crate::commands::{CommandSpec, parse_hex};
use crate::{EngineError, Result, Session};

const MAX_MULTI_FILL_FRAMES: usize = 500;
const MAX_LASSO_POINTS: usize = 16_384;

fn bad(cmd: &str, msg: impl Into<String>) -> EngineError {
    EngineError::BadParams { cmd: cmd.into(), msg: msg.into() }
}

fn has_doc(s: &Session) -> std::result::Result<(), String> {
    s.active().map(|_| ()).ok_or_else(|| "no document".into())
}

fn opt_obj(cmd: &str, p: &Value) -> Result<()> {
    match p {
        Value::Object(_) | Value::Null => Ok(()),
        _ => Err(bad(cmd, "expected a JSON object")),
    }
}

fn fill_color_rgba(cmd: &str, s: &Session, p: &Value) -> Result<[f32; 4]> {
    match p.get("color").filter(|v| !v.is_null()) {
        None => {
            let fg = s.tools.foreground;
            Ok([fg[0], fg[1], fg[2], 1.0])
        }
        Some(Value::String(hex)) => parse_hex(hex).ok_or_else(|| bad(cmd, format!("invalid hex `color`: `{hex}`"))),
        Some(Value::Array(arr)) if arr.len() >= 3 => {
            let mut out = [0.0f32, 0.0, 0.0, 1.0];
            for (dst, v) in out.iter_mut().zip(arr.iter().take(4)) {
                let n = v
                    .as_f64()
                    .filter(|x| x.is_finite() && (0.0..=1.0).contains(x))
                    .ok_or_else(|| bad(cmd, "`color` components must be finite 0..=1"))?;
                *dst = n as f32;
            }
            Ok(out)
        }
        Some(v) => Err(bad(cmd, format!("`color` must be hex or [r,g,b,a?], got {v}"))),
    }
}

fn opt_u32_clamped(cmd: &str, p: &Value, key: &str, default: u32, max: u32) -> Result<u32> {
    let Some(v) = p.get(key).filter(|v| !v.is_null()) else {
        return Ok(default);
    };
    v.as_u64()
        .and_then(|n| u32::try_from(n).ok())
        .filter(|n| *n <= max)
        .ok_or_else(|| bad(cmd, format!("`{key}` must be an integer in 0..={max}, got {v}")))
}

fn opt_line_layer(cmd: &str, p: &Value) -> Result<Option<LayerId>> {
    let Some(v) = p.get("lineLayer").filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let id = v.as_u64().ok_or_else(|| bad(cmd, "`lineLayer` must be a layer id"))?;
    Ok(Some(LayerId(id)))
}

fn opt_frame(cmd: &str, p: &Value, key: &str) -> Result<Option<usize>> {
    let Some(v) = p.get(key).filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    v.as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .filter(|n| *n <= crate::timeline_cmds::MAX_DURATION)
        .map(Some)
        .ok_or_else(|| bad(cmd, format!("`{key}` must be a valid frame index")))
}

/// Resolves `lineLayer` if specified, otherwise finds the nearest visible raster/video layer above `target_id`.
pub(crate) fn auto_line_layer_id(doc: &Document, target_id: LayerId) -> Option<LayerId> {
    let walked = doc.walk();
    let mut target_idx = None;
    for (idx, (_, _, l)) in walked.iter().enumerate() {
        if l.id == target_id {
            target_idx = Some(idx);
            break;
        }
    }
    let start = target_idx? + 1;
    for (_, _, l) in walked.get(start..).unwrap_or_default() {
        if l.visible && !l.is_group() && (l.video.is_some() || l.surface().is_some()) {
            return Some(l.id);
        }
    }
    None
}

fn surface_of_layer_at(doc: &Document, id: LayerId, frame: usize) -> Option<Surface> {
    let l = doc.layer(id)?;
    if let Some(v) = &l.video {
        let at = frame.min(v.len().saturating_sub(1));
        return v.frame(at).cloned();
    }
    l.surface().cloned()
}

fn check_unlocked_target(cmd: &str, doc: &Document, id: LayerId) -> Result<()> {
    let l = doc.layer(id).ok_or(EngineError::NoLayer(id))?;
    if l.is_group() {
        return Err(bad(cmd, "select a pixel or animation layer to fill into"));
    }
    let locks = doc.effective_locks(id);
    if locks.all || locks.pixels {
        return Err(bad(cmd, format!("layer `{}` is locked", l.name)));
    }
    Ok(())
}

fn smart_fill(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "animation.fill.smart";
    opt_obj(CMD, p)?;
    let x = p.get("x").and_then(Value::as_i64).and_then(|n| i32::try_from(n).ok()).ok_or_else(|| bad(CMD, "`x` integer is required"))?;
    let y = p.get("y").and_then(Value::as_i64).and_then(|n| i32::try_from(n).ok()).ok_or_else(|| bad(CMD, "`y` integer is required"))?;
    let rgba = fill_color_rgba(CMD, s, p)?;
    let gap_radius = opt_u32_clamped(CMD, p, "gapRadius", 3, MAX_GAP_RADIUS)?;
    let area_scale = opt_u32_clamped(CMD, p, "areaScale", 1, MAX_AREA_SCALE)?;
    let req_line = opt_line_layer(CMD, p)?;
    let req_frame = opt_frame(CMD, p, "frame")?;

    s.edit("Smart Animator Fill", move |doc, active| {
        crate::video_cmds::store(doc);
        let id = active.ok_or(EngineError::NoDocument)?;
        check_unlocked_target(CMD, doc, id)?;
        let frame = req_frame.unwrap_or_else(|| doc.timeline.as_ref().map_or(0, |t| t.current));
        let bounds = doc.bounds();
        if !bounds.contains(x, y) {
            return Err(bad(CMD, "seed point is outside canvas bounds"));
        }
        let line_id = req_line.or_else(|| auto_line_layer_id(doc, id)).filter(|lid| *lid != id);
        let line_surf = line_id.and_then(|lid| surface_of_layer_at(doc, lid, frame));
        let cur_surf = surface_of_layer_at(doc, id, frame).ok_or_else(|| bad(CMD, "active layer has no raster surface"))?;

        let opts = SmartFillOptions { gap_radius, area_scale, ..Default::default() };
        let res = smart_bucket_mask(line_surf.as_ref(), &cur_surf, bounds, x, y, opts);
        if res.pixel_count == 0 {
            return Ok(json!({ "filled": 0, "touchedBorder": res.touched_border }));
        }

        let mut next_surf = cur_surf;
        let written = write_mask_to_surface(&mut next_surf, bounds, &res.mask, rgba);
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        if let Some(v) = &mut layer.video {
            let f_clamped = frame.min(v.len().saturating_sub(1));
            crate::video_cmds::set_frame_surface(v, f_clamped, next_surf);
        } else if let Some(s_mut) = layer.surface_mut() {
            *s_mut = next_surf;
        }
        crate::video_cmds::sync(doc);
        Ok(json!({ "filled": written, "touchedBorder": res.touched_border, "frame": frame }))
    })
}

fn enclose_fill(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "animation.fill.enclose";
    opt_obj(CMD, p)?;
    let arr = p.get("points").and_then(Value::as_array).ok_or_else(|| bad(CMD, "`points` array is required"))?;
    if arr.len() < 3 || arr.len() > MAX_LASSO_POINTS {
        return Err(bad(CMD, format!("`points` must contain 3..={MAX_LASSO_POINTS} vertices")));
    }
    let mut pts = Vec::with_capacity(arr.len());
    for item in arr {
        let pair = item.as_array().filter(|a| a.len() == 2).ok_or_else(|| bad(CMD, "each point must be [x, y]"))?;
        let px = pair[0].as_f64().filter(|x| x.is_finite()).ok_or_else(|| bad(CMD, "non-finite lasso x"))?;
        let py = pair[1].as_f64().filter(|y| y.is_finite()).ok_or_else(|| bad(CMD, "non-finite lasso y"))?;
        pts.push([px, py]);
    }
    let rgba = fill_color_rgba(CMD, s, p)?;
    let gap_radius = opt_u32_clamped(CMD, p, "gapRadius", 2, MAX_GAP_RADIUS)?;
    let area_scale = opt_u32_clamped(CMD, p, "areaScale", 1, MAX_AREA_SCALE)?;
    let fill_tiny = match p.get("fillTinyGaps") {
        None | Some(Value::Null) => true,
        Some(Value::Bool(b)) => *b,
        Some(v) => return Err(bad(CMD, format!("`fillTinyGaps` must be bool, got {v}"))),
    };
    let req_line = opt_line_layer(CMD, p)?;
    let req_frame = opt_frame(CMD, p, "frame")?;

    s.edit("Enclose & Fill", move |doc, active| {
        crate::video_cmds::store(doc);
        let id = active.ok_or(EngineError::NoDocument)?;
        check_unlocked_target(CMD, doc, id)?;
        let frame = req_frame.unwrap_or_else(|| doc.timeline.as_ref().map_or(0, |t| t.current));
        let bounds = doc.bounds();
        let line_id = req_line.or_else(|| auto_line_layer_id(doc, id)).filter(|lid| *lid != id);
        let line_surf = line_id
            .and_then(|lid| surface_of_layer_at(doc, lid, frame))
            .or_else(|| surface_of_layer_at(doc, id, frame))
            .ok_or_else(|| bad(CMD, "no lineart surface available for enclose fill"))?;
        let cur_surf = surface_of_layer_at(doc, id, frame).ok_or_else(|| bad(CMD, "active layer has no raster surface"))?;

        let opts = SmartFillOptions { gap_radius, area_scale, ..Default::default() };
        let res = enclose_and_fill_mask(&line_surf, bounds, &pts, opts, fill_tiny);
        if res.pixel_count == 0 {
            return Ok(json!({ "filled": 0, "frame": frame }));
        }
        let mut next_surf = cur_surf;
        let written = write_mask_to_surface(&mut next_surf, bounds, &res.mask, rgba);
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        if let Some(v) = &mut layer.video {
            let f_clamped = frame.min(v.len().saturating_sub(1));
            crate::video_cmds::set_frame_surface(v, f_clamped, next_surf);
        } else if let Some(s_mut) = layer.surface_mut() {
            *s_mut = next_surf;
        }
        crate::video_cmds::sync(doc);
        Ok(json!({ "filled": written, "frame": frame }))
    })
}

fn multi_frame_fill(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "animation.fill.multiFrame";
    opt_obj(CMD, p)?;
    let x0 = p.get("x0").and_then(Value::as_f64).filter(|x| x.is_finite()).ok_or_else(|| bad(CMD, "`x0` finite number required"))?;
    let y0 = p.get("y0").and_then(Value::as_f64).filter(|y| y.is_finite()).ok_or_else(|| bad(CMD, "`y0` finite number required"))?;
    let x1 = p.get("x1").and_then(Value::as_f64).filter(|x| x.is_finite()).unwrap_or(x0);
    let y1 = p.get("y1").and_then(Value::as_f64).filter(|y| y.is_finite()).unwrap_or(y0);
    let from = opt_frame(CMD, p, "fromFrame")?.ok_or_else(|| bad(CMD, "`fromFrame` required"))?;
    let to = opt_frame(CMD, p, "toFrame")?.ok_or_else(|| bad(CMD, "`toFrame` required"))?;
    if from > to {
        return Err(bad(CMD, "`fromFrame` must be <= `toFrame`"));
    }
    let span = to - from + 1;
    if span > MAX_MULTI_FILL_FRAMES {
        return Err(bad(CMD, format!("range {span} exceeds max {MAX_MULTI_FILL_FRAMES} frames")));
    }
    let rgba = fill_color_rgba(CMD, s, p)?;
    let gap_radius = opt_u32_clamped(CMD, p, "gapRadius", 3, MAX_GAP_RADIUS)?;
    let area_scale = opt_u32_clamped(CMD, p, "areaScale", 1, MAX_AREA_SCALE)?;
    let req_line = opt_line_layer(CMD, p)?;

    s.edit("Frame-Range Guided Fill", move |doc, active| {
        crate::video_cmds::store(doc);
        let id = active.ok_or(EngineError::NoDocument)?;
        check_unlocked_target(CMD, doc, id)?;
        let Some(v_len) = doc.layer(id).and_then(|l| l.video.as_ref()).map(|v| v.len()) else {
            return Err(bad(CMD, "active layer must be an animation layer for multi-frame fill"));
        };
        if to >= v_len {
            return Err(bad(CMD, format!("frame range {from}..={to} exceeds layer length {v_len}")));
        }
        let line_id = req_line.or_else(|| auto_line_layer_id(doc, id)).filter(|lid| *lid != id);
        let bounds = doc.bounds();
        let opts = SmartFillOptions { gap_radius, area_scale, ..Default::default() };

        let mut seen_cels = BTreeSet::new();
        let mut updates: Vec<(usize, Surface)> = Vec::new();
        let mut leaked_frames = 0usize;
        for f in from..=to {
            let cid = doc.layer(id).and_then(|l| l.video.as_ref()).and_then(|v| v.cel_at(f)).unwrap_or(CelId::EMPTY);
            if !cid.is_empty() && !seen_cels.insert(cid) {
                continue;
            }
            let t = if to == from { 0.0 } else { (f - from) as f64 / (to - from) as f64 };
            let sx = (x0 + (x1 - x0) * t).round() as i32;
            let sy = (y0 + (y1 - y0) * t).round() as i32;
            if !bounds.contains(sx, sy) {
                continue;
            }
            let line_surf = line_id.and_then(|lid| surface_of_layer_at(doc, lid, f));
            let Some(cur_surf) = surface_of_layer_at(doc, id, f) else { continue };
            let res = smart_bucket_mask(line_surf.as_ref(), &cur_surf, bounds, sx, sy, opts);
            if res.touched_border {
                leaked_frames += 1;
                continue;
            }
            if res.pixel_count > 0 {
                let mut next_surf = cur_surf;
                write_mask_to_surface(&mut next_surf, bounds, &res.mask, rgba);
                updates.push((f, next_surf));
            }
        }

        let updated_count = updates.len();
        if let Some(v) = doc.layer_mut(id).and_then(|l| l.video.as_mut()) {
            for (f, surf) in updates {
                crate::video_cmds::set_frame_surface(v, f, surf);
            }
        }
        crate::video_cmds::sync(doc);
        Ok(json!({ "updated": updated_count, "leakedSkipped": leaked_frames, "fromFrame": from, "toFrame": to }))
    })
}

fn extract_swatches_cmd(s: &Session, p: &Value) -> Result<Value> {
    const CMD: &str = "animation.fill.extractSwatches";
    opt_obj(CMD, p)?;
    let max = opt_u32_clamped(CMD, p, "max", 10, 16)?.max(1) as usize;
    let req_frame = opt_frame(CMD, p, "frame")?;
    let st = s.active().ok_or(EngineError::NoDocument)?;
    let frame = req_frame.unwrap_or_else(|| st.doc.timeline.as_ref().map_or(0, |t| t.current));
    let id = match p.get("layer").filter(|v| !v.is_null()) {
        Some(v) => LayerId(v.as_u64().ok_or_else(|| bad(CMD, "`layer` must be a layer id"))?),
        None => st.active_layer.ok_or_else(|| bad(CMD, "no active layer"))?,
    };
    let surf = surface_of_layer_at(&st.doc, id, frame).ok_or_else(|| bad(CMD, "target layer has no raster surface"))?;
    let swatches = extract_dominant_swatches(&surf, st.doc.bounds(), max);
    let hexes: Vec<String> = swatches.iter().map(|c| format!("#{:02x}{:02x}{:02x}", c[0], c[1], c[2])).collect();
    Ok(json!({ "swatches": hexes, "layer": id.0, "frame": frame }))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        CommandSpec {
            id: "animation.fill.smart",
            label: "Smart Animator Fill",
            menu: &[],
            shortcut: None,
            params: r#"{x:i32, y:i32, color?:str, lineLayer?:u64, gapRadius?:0..15, areaScale?:0..3, frame?:usize} → {filled, touchedBorder}"#,
            enabled: has_doc,
            journal: true,
            run: |s, p| smart_fill(s, p),
        },
        CommandSpec {
            id: "animation.fill.enclose",
            label: "Enclose & Fill",
            menu: &[],
            shortcut: None,
            params: r#"{points:[[f64,f64]], color?:str, lineLayer?:u64, gapRadius?:0..15, areaScale?:0..3, fillTinyGaps?:true, frame?:usize} → {filled}"#,
            enabled: has_doc,
            journal: true,
            run: |s, p| enclose_fill(s, p),
        },
        CommandSpec {
            id: "animation.fill.multiFrame",
            label: "Frame-Range Guided Fill",
            menu: &[],
            shortcut: None,
            params: r#"{x0:f64, y0:f64, x1?:f64, y1?:f64, fromFrame:usize, toFrame:usize, color?:str, lineLayer?:u64, gapRadius?:0..15, areaScale?:0..3} → {updated, leakedSkipped}"#,
            enabled: has_doc,
            journal: true,
            run: |s, p| multi_frame_fill(s, p),
        },
        CommandSpec {
            id: "animation.fill.extractSwatches",
            label: "Extract Character Swatches",
            menu: &[],
            shortcut: None,
            params: r#"{frame?:usize, layer?:u64, max?:1..16} → {swatches}"#,
            enabled: has_doc,
            journal: false,
            run: |s, p| extract_swatches_cmd(s, p),
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smart_fill_and_multi_frame_work_and_reject_hostile_params() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 32, "height": 32, "background": "transparent"})).unwrap();
        s.execute("timeline.create", json!({"duration": 4, "fps": 12.0})).unwrap();
        let color_id = LayerId(s.execute("layer.new.layer", json!({"name": "Color"})).unwrap()["layer"].as_u64().unwrap());
        let line_id = LayerId(s.execute("layer.new.staticLayer", json!({"name": "Line"})).unwrap()["layer"].as_u64().unwrap());

        s.edit("Draw Line Box", |doc, _| {
            let surf = doc.layer_mut(line_id).unwrap().surface_mut().unwrap();
            for x in 4..=20 {
                surf.write_pixel(x, 4, &[0.0, 0.0, 0.0, 1.0]);
                surf.write_pixel(x, 20, &[0.0, 0.0, 0.0, 1.0]);
            }
            for y in 4..=20 {
                surf.write_pixel(4, y, &[0.0, 0.0, 0.0, 1.0]);
                if y != 12 {
                    surf.write_pixel(20, y, &[0.0, 0.0, 0.0, 1.0]);
                }
            }
            Ok(())
        })
        .unwrap();

        s.execute("layer.select", json!({"layer": color_id.0})).unwrap();
        let r = s.execute("animation.fill.multiFrame", json!({
            "x0": 10.0, "y0": 10.0, "fromFrame": 0, "toFrame": 2, "color": "#ff4020", "gapRadius": 3, "areaScale": 1
        }))
        .unwrap();
        assert_eq!(r["updated"], 3);
        let sw = s.execute("animation.fill.extractSwatches", json!({"frame": 0, "layer": color_id.0})).unwrap();
        assert!(!sw["swatches"].as_array().unwrap().is_empty());

        for bad in [json!({}), json!({"x": 5, "y": 5, "gapRadius": 99}), json!({"x": -1, "y": 5})] {
            assert!(s.execute("animation.fill.smart", bad).is_err());
        }
        assert!(s.execute("animation.fill.enclose", json!({"points": [[0.0, 0.0]]})).is_err());
        assert!(s.execute("animation.fill.multiFrame", json!({"x0": 5, "y0": 5, "fromFrame": 3, "toFrame": 1})).is_err());
    }
}
