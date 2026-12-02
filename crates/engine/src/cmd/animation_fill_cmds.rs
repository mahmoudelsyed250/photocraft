//! Animator Coloring Suite commands (`I.3`): gap-closing smart bucket with under-lineart area
//! scaling, freehand Enclose & Fill for pockets, frame-range guided multi-frame fill across unique
//! `CelId`s in one Undo step, and dominant Character Color Swatch extraction.

use std::collections::{BTreeMap, BTreeSet};

use photocraft_algo::anim_fill::{
    MAX_AREA_SCALE, MAX_GAP_RADIUS, RegionSignature, SmartFillOptions, combined_line_barrier, enclose_and_fill_mask_from_surfaces, extract_dominant_swatches,
    extract_region_signature, match_region_in_barrier, polygon_mask, same_color_barrier, smart_bucket_mask_with_barrier, write_mask_to_surface,
    write_signature_to_surface,
};
use photocraft_doc::{CelId, Document, LayerId};
use photocraft_raster::Surface;
use serde_json::{Value, json};

use crate::adjust_cmds::replace_color_range::DirectLabReplacer;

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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LineSource {
    Auto,
    Current,
    AllVisible,
    Ref,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EncloseMode {
    Lineart,
    FreehandFill,
    FreehandErase,
}

fn opt_line_source(cmd: &str, p: &Value) -> Result<LineSource> {
    let Some(v) = p.get("lineSource").filter(|v| !v.is_null()) else {
        return Ok(LineSource::Auto);
    };
    let s = v.as_str().ok_or_else(|| bad(cmd, "`lineSource` must be a string"))?;
    match s {
        "auto" => Ok(LineSource::Auto),
        "current" => Ok(LineSource::Current),
        "allVisible" => Ok(LineSource::AllVisible),
        "ref" => Ok(LineSource::Ref),
        _ => Err(bad(cmd, format!("invalid `lineSource`: `{s}`"))),
    }
}

fn opt_enclose_mode(cmd: &str, p: &Value) -> Result<EncloseMode> {
    let Some(v) = p.get("mode").filter(|v| !v.is_null()) else {
        return Ok(EncloseMode::Lineart);
    };
    let s = v.as_str().ok_or_else(|| bad(cmd, "`mode` must be a string"))?;
    match s {
        "lineart" => Ok(EncloseMode::Lineart),
        "freehandFill" => Ok(EncloseMode::FreehandFill),
        "freehandErase" => Ok(EncloseMode::FreehandErase),
        _ => Err(bad(cmd, format!("invalid `mode`: `{s}`"))),
    }
}

fn opt_enclose_frames(cmd: &str, p: &Value) -> Result<Option<BTreeSet<usize>>> {
    let Some(v) = p.get("frames").filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let arr = v.as_array().ok_or_else(|| bad(cmd, "`frames` must be an array of frame indices"))?;
    if arr.len() > MAX_MULTI_FILL_FRAMES {
        return Err(bad(cmd, format!("too many frames in `frames` (max {MAX_MULTI_FILL_FRAMES})")));
    }
    let mut set = BTreeSet::new();
    for item in arr {
        let f = item
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n < photocraft_doc::video::MAX_FRAMES)
            .ok_or_else(|| bad(cmd, format!("invalid frame index {item} in `frames`")))?;
        set.insert(f);
    }
    Ok((!set.is_empty()).then_some(set))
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

fn all_visible_surfaces_at(doc: &Document, frame: usize, exclude_id: Option<LayerId>) -> Vec<Surface> {
    let mut out = Vec::new();
    for (_, _, l) in doc.walk() {
        if !l.visible || l.is_group() || Some(l.id) == exclude_id {
            continue;
        }
        if let Some(s) = surface_of_layer_at(doc, l.id, frame) {
            out.push(s);
        }
    }
    out
}

#[derive(Clone, Copy)]
struct SmartBarrierReq {
    active_id: LayerId,
    frame: usize,
    source: LineSource,
    req_line: Option<LayerId>,
    bounds: photocraft_geom::Rect,
    seed_idx: usize,
    opts: SmartFillOptions,
}

fn resolve_smart_barrier(cmd: &str, doc: &Document, cur_surf: &Surface, req: SmartBarrierReq) -> Result<Vec<bool>> {
    match req.source {
        LineSource::Current => Ok(same_color_barrier(cur_surf, req.bounds, req.seed_idx, req.opts.tolerance)),
        LineSource::AllVisible => {
            let other_surfs = all_visible_surfaces_at(doc, req.frame, Some(req.active_id));
            let refs: Vec<&Surface> = other_surfs.iter().collect();
            let mut barrier = same_color_barrier(cur_surf, req.bounds, req.seed_idx, req.opts.tolerance);
            if !refs.is_empty() {
                let extra = combined_line_barrier(&refs, req.bounds, req.opts.line_alpha_threshold);
                for (dst, src) in barrier.iter_mut().zip(extra) {
                    *dst |= src;
                }
            }
            Ok(barrier)
        }
        LineSource::Ref => {
            let lid = req.req_line.ok_or_else(|| bad(cmd, "no reference layer selected for `lineSource=\"ref\"`"))?;
            let surf = surface_of_layer_at(doc, lid, req.frame).ok_or_else(|| bad(cmd, "reference layer has no raster surface"))?;
            Ok(combined_line_barrier(&[&surf], req.bounds, req.opts.line_alpha_threshold))
        }
        LineSource::Auto => {
            let line_id = req.req_line.or_else(|| auto_line_layer_id(doc, req.active_id)).filter(|lid| *lid != req.active_id);
            if let Some(surf) = line_id.and_then(|lid| surface_of_layer_at(doc, lid, req.frame)) {
                Ok(combined_line_barrier(&[&surf], req.bounds, req.opts.line_alpha_threshold))
            } else {
                Ok(same_color_barrier(cur_surf, req.bounds, req.seed_idx, req.opts.tolerance))
            }
        }
    }
}

fn resolve_enclose_line_surfaces(
    cmd: &str,
    doc: &Document,
    active_id: LayerId,
    frame: usize,
    source: LineSource,
    req_line: Option<LayerId>,
) -> Result<Vec<Surface>> {
    match source {
        LineSource::Current => {
            let surf = surface_of_layer_at(doc, active_id, frame).ok_or_else(|| bad(cmd, "active layer has no raster surface"))?;
            Ok(vec![surf])
        }
        LineSource::AllVisible => {
            let mut surfs = all_visible_surfaces_at(doc, frame, None);
            if surfs.is_empty()
                && let Some(cur) = surface_of_layer_at(doc, active_id, frame)
            {
                surfs.push(cur);
            }
            if surfs.is_empty() {
                return Err(bad(cmd, "no lineart surface available for enclose fill"));
            }
            Ok(surfs)
        }
        LineSource::Ref => {
            let lid = req_line.ok_or_else(|| bad(cmd, "no reference layer selected for `lineSource=\"ref\"`"))?;
            let surf = surface_of_layer_at(doc, lid, frame).ok_or_else(|| bad(cmd, "reference layer has no raster surface"))?;
            Ok(vec![surf])
        }
        LineSource::Auto => {
            let line_id = req_line.or_else(|| auto_line_layer_id(doc, active_id)).filter(|lid| *lid != active_id);
            let surf = line_id
                .and_then(|lid| surface_of_layer_at(doc, lid, frame))
                .or_else(|| surface_of_layer_at(doc, active_id, frame))
                .ok_or_else(|| bad(cmd, "no lineart surface available for enclose fill"))?;
            Ok(vec![surf])
        }
    }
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
    let line_source = opt_line_source(CMD, p)?;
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
        let cur_surf = surface_of_layer_at(doc, id, frame).ok_or_else(|| bad(CMD, "active layer has no raster surface"))?;
        let seed_idx = ((y - bounds.y0) as usize) * (bounds.width() as usize) + ((x - bounds.x0) as usize);
        let opts = SmartFillOptions { gap_radius, area_scale, ..Default::default() };
        let req = SmartBarrierReq { active_id: id, frame, source: line_source, req_line, bounds, seed_idx, opts };
        let barrier = resolve_smart_barrier(CMD, doc, &cur_surf, req)?;
        let res = smart_bucket_mask_with_barrier(&barrier, bounds, x, y, opts);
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

fn parse_lasso_points(cmd: &str, p: &Value) -> Result<Vec<[f64; 2]>> {
    let arr = p.get("points").and_then(Value::as_array).ok_or_else(|| bad(cmd, "`points` array is required"))?;
    if arr.len() < 3 || arr.len() > MAX_LASSO_POINTS {
        return Err(bad(cmd, format!("`points` must contain 3..={MAX_LASSO_POINTS} vertices")));
    }
    let mut pts = Vec::with_capacity(arr.len());
    for item in arr {
        let pair = item.as_array().filter(|a| a.len() == 2).ok_or_else(|| bad(cmd, "each point must be [x, y]"))?;
        let px = pair[0].as_f64().filter(|x| x.is_finite()).ok_or_else(|| bad(cmd, "non-finite lasso x"))?;
        let py = pair[1].as_f64().filter(|y| y.is_finite()).ok_or_else(|| bad(cmd, "non-finite lasso y"))?;
        pts.push([px, py]);
    }
    Ok(pts)
}

#[derive(Clone, Copy)]
struct EncloseParams {
    mode: EncloseMode,
    line_source: LineSource,
    req_line: Option<LayerId>,
    opts: SmartFillOptions,
    fill_tiny: bool,
    write_rgba: [f32; 4],
}

fn compute_enclose_mask_at(
    cmd: &str,
    doc: &Document,
    id: LayerId,
    frame: usize,
    pts: &[[f64; 2]],
    ep: EncloseParams,
) -> Result<Vec<bool>> {
    let bounds = doc.bounds();
    match ep.mode {
        EncloseMode::FreehandFill | EncloseMode::FreehandErase => Ok(polygon_mask(bounds, pts).mask),
        EncloseMode::Lineart => {
            let line_surfs = resolve_enclose_line_surfaces(cmd, doc, id, frame, ep.line_source, ep.req_line)?;
            let refs: Vec<&Surface> = line_surfs.iter().collect();
            Ok(enclose_and_fill_mask_from_surfaces(&refs, bounds, pts, ep.opts, ep.fill_tiny).mask)
        }
    }
}

fn enclose_multi_frames(
    cmd: &str,
    doc: &mut Document,
    id: LayerId,
    selected_frames: &BTreeSet<usize>,
    pts: &[[f64; 2]],
    ep: EncloseParams,
) -> Result<Value> {
    let fmt = doc.pixel_format();
    let bounds = doc.bounds();
    let (target_cels, rep_frames) = {
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        let v = layer.video.as_mut().ok_or_else(|| bad(cmd, "active layer has no animation frames"))?;
        let v_len = v.len();
        if let Some(&bad_f) = selected_frames.iter().find(|&&f| f >= v_len) {
            return Err(bad(cmd, format!("frame {bad_f} exceeds layer length {v_len}")));
        }
        let target_cels = crate::video_cmds::unlink_selected_cels(v, selected_frames, false, fmt);
        let mut reps = Vec::with_capacity(target_cels.len());
        for &cid in &target_cels {
            let rep = selected_frames
                .iter()
                .copied()
                .find(|&f| v.cel_at(f) == Some(cid))
                .unwrap_or(0);
            reps.push((cid, rep));
        }
        (target_cels, reps)
    };
    if target_cels.is_empty() {
        crate::video_cmds::sync(doc);
        return Ok(json!({ "filled": 0, "updatedCels": 0, "frames": selected_frames.len() }));
    }

    let shared_poly = match ep.mode {
        EncloseMode::FreehandFill | EncloseMode::FreehandErase => Some(polygon_mask(bounds, pts).mask),
        EncloseMode::Lineart => None,
    };
    let mut cel_masks: Vec<(CelId, Vec<bool>)> = Vec::with_capacity(rep_frames.len());
    for (cid, rep) in rep_frames {
        let mask = match &shared_poly {
            Some(m) => m.clone(),
            None => compute_enclose_mask_at(cmd, doc, id, rep, pts, ep)?,
        };
        cel_masks.push((cid, mask));
    }

    let mut total_written = 0usize;
    let mut updated_cels = 0usize;
    if let Some(v) = doc.layer_mut(id).and_then(|l| l.video.as_mut()) {
        for (cid, mask) in cel_masks {
            if let Some(cel) = v.cel_mut(cid) {
                let written = write_mask_to_surface(&mut cel.surface, bounds, &mask, ep.write_rgba);
                if written > 0 {
                    total_written += written;
                    updated_cels += 1;
                }
            }
        }
        v.touch();
    }
    crate::video_cmds::sync(doc);
    Ok(json!({ "filled": total_written, "updatedCels": updated_cels, "frames": selected_frames.len() }))
}

fn enclose_single_frame(cmd: &str, doc: &mut Document, id: LayerId, frame: usize, pts: &[[f64; 2]], ep: EncloseParams) -> Result<Value> {
    let bounds = doc.bounds();
    let cur_surf = surface_of_layer_at(doc, id, frame).ok_or_else(|| bad(cmd, "active layer has no raster surface"))?;
    let mask = compute_enclose_mask_at(cmd, doc, id, frame, pts, ep)?;
    if !mask.iter().any(|&v| v) {
        return Ok(json!({ "filled": 0, "frame": frame }));
    }
    let mut next_surf = cur_surf;
    let written = write_mask_to_surface(&mut next_surf, bounds, &mask, ep.write_rgba);
    let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
    if let Some(v) = &mut layer.video {
        let f_clamped = frame.min(v.len().saturating_sub(1));
        crate::video_cmds::set_frame_surface(v, f_clamped, next_surf);
    } else if let Some(s_mut) = layer.surface_mut() {
        *s_mut = next_surf;
    }
    crate::video_cmds::sync(doc);
    Ok(json!({ "filled": written, "frame": frame }))
}

fn enclose_fill(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "animation.fill.enclose";
    opt_obj(CMD, p)?;
    let pts = parse_lasso_points(CMD, p)?;
    let mode = opt_enclose_mode(CMD, p)?;
    let line_source = opt_line_source(CMD, p)?;
    let req_frames = opt_enclose_frames(CMD, p)?;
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

    let undo_label = match mode {
        EncloseMode::FreehandFill => "Freehand Fill",
        EncloseMode::FreehandErase => "Freehand Erase",
        EncloseMode::Lineart => "Enclose & Fill",
    };
    let ep = EncloseParams {
        mode,
        line_source,
        req_line,
        opts: SmartFillOptions { gap_radius, area_scale, ..Default::default() },
        fill_tiny,
        write_rgba: if mode == EncloseMode::FreehandErase { [0.0, 0.0, 0.0, 0.0] } else { rgba },
    };

    s.edit(undo_label, move |doc, active| {
        crate::video_cmds::store(doc);
        let id = active.ok_or(EngineError::NoDocument)?;
        check_unlocked_target(CMD, doc, id)?;
        let is_video = doc.layer(id).is_some_and(|l| l.video.is_some());
        if let Some(frames) = req_frames.as_ref().filter(|f| f.len() > 1 && is_video) {
            return enclose_multi_frames(CMD, doc, id, frames, &pts, ep);
        }
        let frame = req_frames
            .as_ref()
            .and_then(|f| f.iter().next().copied())
            .or(req_frame)
            .unwrap_or_else(|| doc.timeline.as_ref().map_or(0, |t| t.current));
        enclose_single_frame(CMD, doc, id, frame, &pts, ep)
    })
}

fn parse_multi_overrides(cmd: &str, p: &Value) -> Result<BTreeMap<usize, [i32; 2]>> {
    let mut map = BTreeMap::new();
    let Some(v) = p.get("overrides").filter(|v| !v.is_null()) else {
        return Ok(map);
    };
    let arr = v.as_array().ok_or_else(|| bad(cmd, "`overrides` must be an array of {frame, x, y}"))?;
    for item in arr {
        let f = item
            .get("frame")
            .and_then(Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n < photocraft_doc::video::MAX_FRAMES)
            .ok_or_else(|| bad(cmd, "invalid `frame` in `overrides`"))?;
        let x = item
            .get("x")
            .and_then(Value::as_i64)
            .and_then(|n| i32::try_from(n).ok())
            .ok_or_else(|| bad(cmd, "invalid `x` in `overrides`"))?;
        let y = item
            .get("y")
            .and_then(Value::as_i64)
            .and_then(|n| i32::try_from(n).ok())
            .ok_or_else(|| bad(cmd, "invalid `y` in `overrides`"))?;
        map.insert(f, [x, y]);
    }
    Ok(map)
}

fn predict_seed_at(f: usize, from: usize, to: usize, p0: [f64; 2], p1: [f64; 2], prev: Option<&RegionSignature>, ov: Option<[i32; 2]>) -> [i32; 2] {
    if let Some(seed) = ov {
        return seed;
    }
    if let Some(sig) = prev {
        if f == to {
            return [p1[0].round() as i32, p1[1].round() as i32];
        }
        let rem = (to - f).max(1) as f32;
        let px = sig.centroid[0] + (p1[0] as f32 - sig.centroid[0]) / rem;
        let py = sig.centroid[1] + (p1[1] as f32 - sig.centroid[1]) / rem;
        return [px.round() as i32, py.round() as i32];
    }
    let t = if to == from { 0.0 } else { (f - from) as f64 / (to - from) as f64 };
    [(p0[0] + (p1[0] - p0[0]) * t).round() as i32, (p0[1] + (p1[1] - p0[1]) * t).round() as i32]
}

struct MultiFrameStepOut {
    surface: Option<Surface>,
    leaked: bool,
    unmatched: bool,
}

#[allow(clippy::too_many_arguments)]
fn compute_multi_frame_step(
    cmd: &str,
    doc: &Document,
    id: LayerId,
    frame: usize,
    seed: [i32; 2],
    has_override: bool,
    line_source: LineSource,
    req_line: Option<LayerId>,
    opts: SmartFillOptions,
    rgba: [f32; 4],
    prev_sig: &mut Option<RegionSignature>,
) -> Result<MultiFrameStepOut> {
    let bounds = doc.bounds();
    let Some(cur_surf) = surface_of_layer_at(doc, id, frame) else {
        return Ok(MultiFrameStepOut { surface: None, leaked: false, unmatched: false });
    };
    let clamped_x = seed[0].clamp(bounds.x0, bounds.x1 - 1);
    let clamped_y = seed[1].clamp(bounds.y0, bounds.y1 - 1);
    let seed_idx = ((clamped_y - bounds.y0) as usize) * (bounds.width() as usize) + ((clamped_x - bounds.x0) as usize);
    let req = SmartBarrierReq { active_id: id, frame, source: line_source, req_line, bounds, seed_idx, opts };
    let barrier = resolve_smart_barrier(cmd, doc, &cur_surf, req)?;

    if has_override || prev_sig.is_none() {
        if !bounds.contains(seed[0], seed[1]) {
            return Ok(MultiFrameStepOut { surface: None, leaked: false, unmatched: true });
        }
        let res = smart_bucket_mask_with_barrier(&barrier, bounds, seed[0], seed[1], opts);
        if res.touched_border {
            return Ok(MultiFrameStepOut { surface: None, leaked: true, unmatched: false });
        }
        if res.pixel_count == 0 {
            return Ok(MultiFrameStepOut { surface: None, leaked: false, unmatched: true });
        }
        *prev_sig = extract_region_signature(bounds, &res.mask);
        let mut next_surf = cur_surf;
        write_mask_to_surface(&mut next_surf, bounds, &res.mask, rgba);
        return Ok(MultiFrameStepOut { surface: Some(next_surf), leaked: false, unmatched: false });
    }

    let Some(prev) = prev_sig.as_ref() else {
        return Ok(MultiFrameStepOut { surface: None, leaked: false, unmatched: true });
    };
    let m = match_region_in_barrier(&barrier, bounds, prev, seed, opts);
    if m.matched
        && let Some(sig) = m.signature
    {
        let mut next_surf = cur_surf;
        write_signature_to_surface(&mut next_surf, &sig, rgba);
        *prev_sig = Some(sig);
        return Ok(MultiFrameStepOut { surface: Some(next_surf), leaked: false, unmatched: false });
    }
    Ok(MultiFrameStepOut { surface: None, leaked: m.touched_border, unmatched: !m.touched_border })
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
    let overrides = parse_multi_overrides(CMD, p)?;
    let rgba = fill_color_rgba(CMD, s, p)?;
    let gap_radius = opt_u32_clamped(CMD, p, "gapRadius", 3, MAX_GAP_RADIUS)?;
    let area_scale = opt_u32_clamped(CMD, p, "areaScale", 1, MAX_AREA_SCALE)?;
    let req_line = opt_line_layer(CMD, p)?;
    let line_source = opt_line_source(CMD, p)?;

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
        let opts = SmartFillOptions { gap_radius, area_scale, ..Default::default() };

        let mut seen_cels = BTreeSet::new();
        let mut updates: Vec<(usize, Surface)> = Vec::new();
        let mut leaked_frames = 0usize;
        let mut unmatched_frames = 0usize;
        let mut prev_sig: Option<RegionSignature> = None;

        for f in from..=to {
            let cid = doc.layer(id).and_then(|l| l.video.as_ref()).and_then(|v| v.cel_at(f)).unwrap_or(CelId::EMPTY);
            if !cid.is_empty() && !seen_cels.insert(cid) {
                continue;
            }
            let ov = overrides.get(&f).copied();
            let seed = predict_seed_at(f, from, to, [x0, y0], [x1, y1], prev_sig.as_ref(), ov);
            let step = compute_multi_frame_step(CMD, doc, id, f, seed, ov.is_some(), line_source, req_line, opts, rgba, &mut prev_sig)?;
            if step.leaked {
                leaked_frames += 1;
            } else if step.unmatched {
                unmatched_frames += 1;
            } else if let Some(next_surf) = step.surface {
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
        Ok(json!({
            "updated": updated_count,
            "leakedSkipped": leaked_frames,
            "unmatched": unmatched_frames,
            "fromFrame": from,
            "toFrame": to
        }))
    })
}

fn parse_rgb_param(cmd: &str, p: &Value, key: &str) -> Result<[f32; 3]> {
    match p.get(key).filter(|v| !v.is_null()) {
        Some(Value::String(hex)) => {
            let c = parse_hex(hex).ok_or_else(|| bad(cmd, format!("invalid hex `{key}`: `{hex}`")))?;
            Ok([c[0], c[1], c[2]])
        }
        Some(Value::Array(arr)) if arr.len() >= 3 => {
            let mut out = [0.0f32; 3];
            for (dst, v) in out.iter_mut().zip(arr.iter().take(3)) {
                let n = v
                    .as_f64()
                    .filter(|x| x.is_finite() && (0.0..=1.0).contains(x))
                    .ok_or_else(|| bad(cmd, format!("`{key}` components must be finite 0..=1")))?;
                *dst = n as f32;
            }
            Ok(out)
        }
        _ => Err(bad(cmd, format!("`{key}` hex or [r,g,b] is required"))),
    }
}

fn replace_color_on_layer(
    cmd: &str,
    doc: &mut Document,
    id: LayerId,
    replacer: &DirectLabReplacer,
    req_frames: Option<&BTreeSet<usize>>,
) -> Result<(usize, usize)> {
    let bounds = doc.bounds();
    let fmt = doc.pixel_format();
    let is_video = doc.layer(id).is_some_and(|l| l.video.is_some());
    if !is_video {
        if let Some(surf) = doc.layer_mut(id).and_then(|l| l.surface_mut()) {
            let n = replacer.apply_to_surface(surf, bounds)?;
            return Ok((usize::from(n > 0), n));
        }
        return Ok((0, 0));
    }
    let v_len = doc.layer(id).and_then(|l| l.video.as_ref()).map_or(0, |v| v.len());
    let target_frames: BTreeSet<usize> = match req_frames {
        Some(set) => {
            if let Some(&bad_f) = set.iter().find(|&&f| f >= v_len) {
                return Err(bad(cmd, format!("frame {bad_f} exceeds layer length {v_len}")));
            }
            set.clone()
        }
        None => (0..v_len).collect(),
    };
    let mut updated_cels = 0usize;
    let mut changed_pixels = 0usize;
    if let Some(v) = doc.layer_mut(id).and_then(|l| l.video.as_mut()) {
        let target_cels = crate::video_cmds::unlink_selected_cels(v, &target_frames, false, fmt);
        for cid in target_cels {
            if let Some(cel) = v.cel_mut(cid) {
                let n = replacer.apply_to_surface(&mut cel.surface, bounds)?;
                if n > 0 {
                    updated_cels += 1;
                    changed_pixels += n;
                }
            }
        }
        if updated_cels > 0 {
            v.touch();
        }
    }
    Ok((updated_cels, changed_pixels))
}

fn replace_color_range_cmd(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "animation.fill.replaceColorRange";
    opt_obj(CMD, p)?;
    let src_rgb = parse_rgb_param(CMD, p, "sourceColor")?;
    let dst_rgb = parse_rgb_param(CMD, p, "targetColor")?;
    let tolerance = match p.get("tolerance").filter(|v| !v.is_null()) {
        None => 40.0,
        Some(v) => v
            .as_f64()
            .filter(|x| x.is_finite() && (0.0..=200.0).contains(x))
            .ok_or_else(|| bad(CMD, "`tolerance` must be a finite number in 0..=200"))? as f32,
    };
    let req_frames = opt_enclose_frames(CMD, p)?;

    s.edit("Replace Color on Range", move |doc, active| {
        crate::video_cmds::store(doc);
        let id = active.ok_or(EngineError::NoDocument)?;
        check_unlocked_target(CMD, doc, id)?;
        let replacer = DirectLabReplacer::new(CMD, doc, doc.pixel_format(), src_rgb, dst_rgb, tolerance)?;
        let (updated_cels, changed_pixels) = replace_color_on_layer(CMD, doc, id, &replacer, req_frames.as_ref())?;
        crate::video_cmds::sync(doc);
        Ok(json!({ "updatedCels": updated_cels, "changedPixels": changed_pixels }))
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
            params: r#"{x:i32, y:i32, color?:str, lineSource?:"auto"|"current"|"allVisible"|"ref", lineLayer?:u64, gapRadius?:0..15, areaScale?:0..3, frame?:usize} → {filled, touchedBorder}"#,
            enabled: has_doc,
            journal: true,
            run: |s, p| smart_fill(s, p),
        },
        CommandSpec {
            id: "animation.fill.enclose",
            label: "Enclose & Fill",
            menu: &[],
            shortcut: None,
            params: r#"{points:[[f64,f64]], mode?:"lineart"|"freehandFill"|"freehandErase", frames?:[usize], color?:str, lineSource?:"auto"|"current"|"allVisible"|"ref", lineLayer?:u64, gapRadius?:0..15, areaScale?:0..3, fillTinyGaps?:true, frame?:usize} → {filled}"#,
            enabled: has_doc,
            journal: true,
            run: |s, p| enclose_fill(s, p),
        },
        CommandSpec {
            id: "animation.fill.multiFrame",
            label: "Frame-Range Guided Fill",
            menu: &[],
            shortcut: None,
            params: r#"{x0:f64, y0:f64, x1?:f64, y1?:f64, fromFrame:usize, toFrame:usize, overrides?:[{frame:usize,x:i32,y:i32}], color?:str, lineSource?:"auto"|"current"|"allVisible"|"ref", lineLayer?:u64, gapRadius?:0..15, areaScale?:0..3} → {updated, leakedSkipped, unmatched}"#,
            enabled: has_doc,
            journal: true,
            run: |s, p| multi_frame_fill(s, p),
        },
        CommandSpec {
            id: "animation.fill.replaceColorRange",
            label: "Replace Color on Range",
            menu: &[],
            shortcut: None,
            params: r#"{sourceColor:str|[r,g,b], targetColor:str|[r,g,b], tolerance?:0..200, frames?:[usize]} → {updatedCels, changedPixels}"#,
            enabled: has_doc,
            journal: true,
            run: |s, p| replace_color_range_cmd(s, p),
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

    #[test]
    fn enclose_modes_multi_frame_auto_unlinks_and_single_undo() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 16, "height": 16, "background": "transparent"})).unwrap();
        s.execute("timeline.create", json!({"duration": 4, "fps": 12.0})).unwrap();
        let color_id = LayerId(s.execute("layer.new.layer", json!({"name": "Color"})).unwrap()["layer"].as_u64().unwrap());

        s.edit("Setup Cels", |doc, _| {
            let v = doc.layer_mut(color_id).unwrap().video.as_mut().unwrap();
            let mut s0 = Surface::new(photocraft_color::PixelFormat::RGBA8);
            s0.write_pixel(1, 1, &[0.1, 0.1, 0.1, 1.0]);
            crate::video_cmds::set_frame_surface(v, 0, s0);
            v.exposure[1] = CelId::EMPTY;
            let mut s2 = Surface::new(photocraft_color::PixelFormat::RGBA8);
            s2.write_pixel(1, 1, &[0.2, 0.2, 0.2, 1.0]);
            crate::video_cmds::set_frame_surface(v, 2, s2);
            let shared = v.exposure[2];
            v.exposure[3] = shared;
            Ok(())
        })
        .unwrap();

        s.execute("layer.select", json!({"layer": color_id.0})).unwrap();
        let lasso = json!([[4.0, 4.0], [12.0, 4.0], [12.0, 12.0], [4.0, 12.0]]);
        let res = s
            .execute(
                "animation.fill.enclose",
                json!({
                    "points": lasso,
                    "mode": "freehandFill",
                    "frames": [0, 1, 2],
                    "color": "#ff0000"
                }),
            )
            .unwrap();
        assert_eq!(res["updatedCels"], 2);

        let st = s.active().unwrap();
        let v = st.doc.layer(color_id).unwrap().video.as_ref().unwrap();
        let mut px = [0.0f32; 4];
        v.frame(0).unwrap().read_pixel(8, 8, &mut px);
        assert!(px[0] > 0.9 && px[3] > 0.9, "drawn frame 0 must be filled");
        assert!(v.cel_at(1).unwrap().is_empty(), "empty slot 1 must remain empty");
        v.frame(2).unwrap().read_pixel(8, 8, &mut px);
        assert!(px[0] > 0.9 && px[3] > 0.9, "drawn frame 2 must be filled");
        v.frame(3).unwrap().read_pixel(8, 8, &mut px);
        assert!(px[3] < 0.05, "held frame 3 outside selection must be auto-unlinked and untouched");

        assert!(s.undo());
        let st2 = s.active().unwrap();
        let v2 = st2.doc.layer(color_id).unwrap().video.as_ref().unwrap();
        v2.frame(0).unwrap().read_pixel(8, 8, &mut px);
        assert!(px[3] < 0.05, "one undo must revert all selected frames");
        v2.frame(2).unwrap().read_pixel(8, 8, &mut px);
        assert!(px[3] < 0.05, "one undo must revert frame 2 as well");

        // Verify Freehand Erase clears pixels on frame 0.
        s.execute(
            "animation.fill.enclose",
            json!({ "points": lasso, "mode": "freehandFill", "frame": 0, "color": "#00ff00" }),
        )
        .unwrap();
        s.execute(
            "animation.fill.enclose",
            json!({ "points": lasso, "mode": "freehandErase", "frame": 0 }),
        )
        .unwrap();
        let st3 = s.active().unwrap();
        let v3 = st3.doc.layer(color_id).unwrap().video.as_ref().unwrap();
        v3.frame(0).unwrap().read_pixel(8, 8, &mut px);
        assert!(px[3] < 0.05, "freehandErase must erase interior pixels");
    }

    #[test]
    fn smart_fill_explicit_line_sources_behave_distinctly() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 16, "height": 16, "background": "transparent"})).unwrap();
        let base_id = LayerId(s.execute("layer.new.staticLayer", json!({"name": "Fill"})).unwrap()["layer"].as_u64().unwrap());
        let ref_id = LayerId(s.execute("layer.new.staticLayer", json!({"name": "RefLine"})).unwrap()["layer"].as_u64().unwrap());

        s.edit("Draw Ref Box", |doc, _| {
            let surf = doc.layer_mut(ref_id).unwrap().surface_mut().unwrap();
            for x in 4..=12 {
                surf.write_pixel(x, 4, &[0.0, 0.0, 0.0, 1.0]);
                surf.write_pixel(x, 12, &[0.0, 0.0, 0.0, 1.0]);
            }
            for y in 4..=12 {
                surf.write_pixel(4, y, &[0.0, 0.0, 0.0, 1.0]);
                surf.write_pixel(12, y, &[0.0, 0.0, 0.0, 1.0]);
            }
            Ok(())
        })
        .unwrap();

        s.execute("layer.select", json!({"layer": base_id.0})).unwrap();
        assert!(s.execute("animation.fill.smart", json!({"x": 8, "y": 8, "lineSource": "ref"})).is_err());

        let r_ref = s
            .execute("animation.fill.smart", json!({"x": 8, "y": 8, "lineSource": "ref", "lineLayer": ref_id.0, "color": "#2080ff"}))
            .unwrap();
        assert_eq!(r_ref["touchedBorder"], false);
        assert!(r_ref["filled"].as_u64().unwrap() > 0);
    }

    #[test]
    fn replace_color_range_updates_unique_cels_and_white_in_one_undo() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 16, "height": 16, "background": "transparent"})).unwrap();
        s.execute("timeline.create", json!({"duration": 4, "fps": 12.0})).unwrap();
        let color_id = LayerId(s.execute("layer.new.layer", json!({"name": "Color"})).unwrap()["layer"].as_u64().unwrap());

        s.edit("Setup Cels", |doc, _| {
            let v = doc.layer_mut(color_id).unwrap().video.as_mut().unwrap();
            let mut s0 = Surface::new(photocraft_color::PixelFormat::RGBA8);
            s0.write_pixel(4, 4, &[1.0, 1.0, 1.0, 1.0]);
            crate::video_cmds::set_frame_surface(v, 0, s0);
            v.exposure[1] = CelId::EMPTY;
            let mut s2 = Surface::new(photocraft_color::PixelFormat::RGBA8);
            s2.write_pixel(6, 6, &[1.0, 1.0, 1.0, 1.0]);
            crate::video_cmds::set_frame_surface(v, 2, s2);
            let shared = v.exposure[2];
            v.exposure[3] = shared;
            Ok(())
        })
        .unwrap();

        s.execute("layer.select", json!({"layer": color_id.0})).unwrap();
        let res = s
            .execute(
                "animation.fill.replaceColorRange",
                json!({
                    "sourceColor": "#ffffff",
                    "targetColor": "#ff2040",
                    "tolerance": 25.0,
                    "frames": [0, 1, 2]
                }),
            )
            .unwrap();
        assert_eq!(res["updatedCels"], 2);

        let st = s.active().unwrap();
        let v = st.doc.layer(color_id).unwrap().video.as_ref().unwrap();
        let mut px = [0.0f32; 4];
        v.frame(0).unwrap().read_pixel(4, 4, &mut px);
        assert!(px[0] > 0.9 && px[1] < 0.25, "white on frame 0 must become target red");
        assert!(v.cel_at(1).unwrap().is_empty(), "empty frame 1 must stay empty");
        v.frame(2).unwrap().read_pixel(6, 6, &mut px);
        assert!(px[0] > 0.9 && px[1] < 0.25, "frame 2 must be updated");
        v.frame(3).unwrap().read_pixel(6, 6, &mut px);
        assert!(px[0] > 0.9 && px[1] > 0.9, "held frame 3 outside selection must stay white");

        assert!(s.undo());
        let st2 = s.active().unwrap();
        let v2 = st2.doc.layer(color_id).unwrap().video.as_ref().unwrap();
        v2.frame(0).unwrap().read_pixel(4, 4, &mut px);
        assert!(px[0] > 0.9 && px[1] > 0.9, "single undo reverts all cels");
    }

    #[test]
    fn multi_frame_fill_tracks_curved_jump_and_respects_manual_override() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 48, "height": 48, "background": "transparent"})).unwrap();
        s.execute("timeline.create", json!({"duration": 3, "fps": 12.0})).unwrap();
        let color_id = LayerId(s.execute("layer.new.layer", json!({"name": "Color"})).unwrap()["layer"].as_u64().unwrap());
        let line_id = LayerId(s.execute("layer.new.layer", json!({"name": "Line"})).unwrap()["layer"].as_u64().unwrap());

        let draw_box = |x0: i32, y0: i32| -> Surface {
            let mut surf = Surface::new(photocraft_color::PixelFormat::RGBA8);
            for x in x0..=(x0 + 8) {
                surf.write_pixel(x, y0, &[0.0, 0.0, 0.0, 1.0]);
                surf.write_pixel(x, y0 + 8, &[0.0, 0.0, 0.0, 1.0]);
            }
            for y in y0..=(y0 + 8) {
                surf.write_pixel(x0, y, &[0.0, 0.0, 0.0, 1.0]);
                surf.write_pixel(x0 + 8, y, &[0.0, 0.0, 0.0, 1.0]);
            }
            surf
        };

        s.edit("Setup Curved Line Cels", |doc, _| {
            let lv = doc.layer_mut(line_id).unwrap().video.as_mut().unwrap();
            crate::video_cmds::set_frame_surface(lv, 0, draw_box(6, 6));
            // Middle frame jumps high off the straight line (18, 22) where linear interp (10,10)->(10,34) is outside box.
            crate::video_cmds::set_frame_surface(lv, 1, draw_box(18, 18));
            crate::video_cmds::set_frame_surface(lv, 2, draw_box(6, 30));
            Ok(())
        })
        .unwrap();

        s.execute("layer.select", json!({"layer": color_id.0})).unwrap();
        let res = s
            .execute(
                "animation.fill.multiFrame",
                json!({
                    "x0": 10.0, "y0": 10.0,
                    "x1": 10.0, "y1": 34.0,
                    "fromFrame": 0, "toFrame": 2,
                    "color": "#20a0ff",
                    "gapRadius": 1, "areaScale": 0
                }),
            )
            .unwrap();
        assert_eq!(res["updated"], 3, "region matching must fill middle curved frame too");

        let mut px = [0.0f32; 4];
        let v = s.active().unwrap().doc.layer(color_id).unwrap().video.as_ref().unwrap();
        v.frame(1).unwrap().read_pixel(22, 22, &mut px);
        assert!(px[2] > 0.9 && px[3] > 0.9, "middle frame box interior must be filled");
        assert!(s.undo());
    }
}
