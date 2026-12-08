//! Animator Coloring Suite commands (`I.3`): gap-closing smart bucket with under-lineart area
//! scaling, freehand Enclose & Fill for pockets, frame-range guided multi-frame fill across unique
//! `CelId`s in one Undo step, and dominant Character Color Swatch extraction.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicUsize, Ordering};

use photocraft_algo::anim_fill::{
    FillPaintMode, MAX_AREA_SCALE, MAX_GAP_RADIUS, RegionSignature, SmartFillOptions, SmartFillResult, combined_line_barrier,
    enclose_and_fill_mask_from_surfaces, extract_dominant_swatches, extract_region_signature, match_region_in_barrier_opts, polygon_alpha_mask,
    same_color_barrier, smart_bucket_masks_with_barrier, write_alpha_mask_to_surface_opts, write_mask_to_surface_opts,
};
use photocraft_doc::{Cel, CelId, Document, LayerId};
use photocraft_geom::Rect;
use photocraft_raster::{Surface, to_rgba};
use rayon::prelude::*;
use serde_json::{Value, json};

use crate::adjust_cmds::replace_color_range::DirectLabReplacer;
use crate::commands::{CommandSpec, parse_hex};
use crate::jobs::JobCtx;
use crate::{EngineError, Result, Session};

const MAX_MULTI_FILL_FRAMES: usize = 500;
const MAX_LASSO_POINTS: usize = 16_384;
const BG_MULTI_FRAME_THRESHOLD: usize = 12;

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

fn opt_paint_mode(cmd: &str, p: &Value) -> Result<FillPaintMode> {
    let Some(v) = p.get("paintMode").filter(|v| !v.is_null()) else {
        return Ok(FillPaintMode::Normal);
    };
    let s = v.as_str().ok_or_else(|| bad(cmd, "`paintMode` must be a string"))?;
    match s {
        "normal" => Ok(FillPaintMode::Normal),
        "behind" => Ok(FillPaintMode::Behind),
        "repaint" => Ok(FillPaintMode::Repaint),
        _ => Err(bad(cmd, format!("invalid `paintMode`: `{s}`"))),
    }
}

fn opt_bool(cmd: &str, p: &Value, key: &str, default: bool) -> Result<bool> {
    match p.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(b)) => Ok(*b),
        Some(v) => Err(bad(cmd, format!("`{key}` must be bool, got {v}"))),
    }
}

fn opt_tolerance(cmd: &str, p: &Value, default: f32) -> Result<f32> {
    let Some(v) = p.get("tolerance").filter(|v| !v.is_null()) else {
        return Ok(default);
    };
    v.as_f64()
        .filter(|x| x.is_finite() && (0.0..=1.0).contains(x))
        .map(|x| x as f32)
        .ok_or_else(|| bad(cmd, "`tolerance` must be a finite number in 0.0..=1.0"))
}

fn opt_min_area_ratio(cmd: &str, p: &Value, default: f32) -> Result<f32> {
    let Some(v) = p.get("minAreaRatio").filter(|v| !v.is_null()) else {
        return Ok(default);
    };
    v.as_f64()
        .filter(|x| x.is_finite() && (0.02..=0.50).contains(x))
        .map(|x| x as f32)
        .ok_or_else(|| bad(cmd, "`minAreaRatio` must be a finite number in 0.02..=0.50"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AutoTrackDir {
    Forward,
    Backward,
}

fn opt_auto_track(cmd: &str, p: &Value) -> Result<Option<AutoTrackDir>> {
    let Some(v) = p.get("autoTrack").filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let s = v.as_str().ok_or_else(|| bad(cmd, "`autoTrack` must be \"forward\" or \"backward\""))?;
    match s {
        "forward" => Ok(Some(AutoTrackDir::Forward)),
        "backward" => Ok(Some(AutoTrackDir::Backward)),
        _ => Err(bad(cmd, format!("invalid `autoTrack`: `{s}`"))),
    }
}

fn parse_smart_seeds(cmd: &str, p: &Value) -> Result<(Vec<[i32; 2]>, bool)> {
    if let Some(v) = p.get("seeds").filter(|v| !v.is_null()) {
        let arr = v.as_array().ok_or_else(|| bad(cmd, "`seeds` must be an array of [x, y]"))?;
        if arr.is_empty() || arr.len() > MAX_LASSO_POINTS {
            return Err(bad(cmd, format!("`seeds` must contain 1..={MAX_LASSO_POINTS} points")));
        }
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            let pair = item.as_array().filter(|a| a.len() == 2).ok_or_else(|| bad(cmd, "each seed must be [x, y]"))?;
            let sx = pair[0].as_i64().and_then(|n| i32::try_from(n).ok()).ok_or_else(|| bad(cmd, "invalid seed x"))?;
            let sy = pair[1].as_i64().and_then(|n| i32::try_from(n).ok()).ok_or_else(|| bad(cmd, "invalid seed y"))?;
            out.push([sx, sy]);
        }
        return Ok((out, true));
    }
    let x = p.get("x").and_then(Value::as_i64).and_then(|n| i32::try_from(n).ok()).ok_or_else(|| bad(cmd, "`x` integer is required"))?;
    let y = p.get("y").and_then(Value::as_i64).and_then(|n| i32::try_from(n).ok()).ok_or_else(|| bad(cmd, "`y` integer is required"))?;
    Ok((vec![[x, y]], false))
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
        return crate::video_cmds::resolve_video_frame_surface(v, frame, doc.size, doc.pixel_format(), 1, true);
    }
    l.surface().cloned()
}

fn all_visible_surfaces_at(doc: &Document, frame: usize, exclude_id: Option<LayerId>) -> Vec<Surface> {
    let mut out = Vec::new();
    for (_, _, l) in doc.walk() {
        if !l.visible || l.is_group() || doc.is_background(l.id) || Some(l.id) == exclude_id {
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

#[derive(Clone)]
struct SmartFillParams {
    seeds: Vec<[i32; 2]>,
    had_seeds_array: bool,
    line_source: LineSource,
    req_line: Option<LayerId>,
    opts: SmartFillOptions,
    fill_tiny: bool,
    paint_mode: FillPaintMode,
    erase: bool,
    write_rgba: [f32; 4],
}

#[derive(Clone, Copy)]
enum MultiCelTarget {
    Existing { rep_frame: usize },
    Empty { frame: usize },
}

impl MultiCelTarget {
    fn frame(self) -> usize {
        match self {
            Self::Existing { rep_frame } => rep_frame,
            Self::Empty { frame } => frame,
        }
    }
}

fn collect_multi_targets(
    cmd: &str,
    doc: &Document,
    id: LayerId,
    selected_frames: &BTreeSet<usize>,
    include_empty: bool,
) -> Result<Vec<MultiCelTarget>> {
    let layer = doc.layer(id).ok_or(EngineError::NoLayer(id))?;
    let v = layer.video.as_ref().ok_or_else(|| bad(cmd, "active layer has no animation frames"))?;
    let v_len = v.len();
    if let Some(&bad_f) = selected_frames.iter().find(|&&f| f >= v_len) {
        return Err(bad(cmd, format!("frame {bad_f} exceeds layer length {v_len}")));
    }
    let mut seen_cels = BTreeSet::new();
    let mut targets = Vec::with_capacity(selected_frames.len());
    for &f in selected_frames {
        let cid = v.cel_at(f).unwrap_or(CelId::EMPTY);
        if cid.is_empty() {
            if include_empty {
                targets.push(MultiCelTarget::Empty { frame: f });
            }
        } else if seen_cels.insert(cid) {
            targets.push(MultiCelTarget::Existing { rep_frame: f });
        }
    }
    Ok(targets)
}

fn filter_seeds_by_paint_mode(cur_surf: &Surface, seeds: Vec<[i32; 2]>, paint_mode: FillPaintMode, erase: bool) -> Vec<[i32; 2]> {
    if erase || paint_mode == FillPaintMode::Normal {
        return seeds;
    }
    let fmt = cur_surf.format();
    let ch = fmt.channels().clamp(1, 8);
    let mut buf = [0.0f32; 8];
    seeds
        .into_iter()
        .filter(|&[sx, sy]| {
            cur_surf.read_pixel(sx, sy, &mut buf[..ch]);
            let dst_alpha = to_rgba(&fmt, &buf[..ch])[3];
            match paint_mode {
                FillPaintMode::Normal => true,
                FillPaintMode::Behind => dst_alpha <= 0.02,
                FillPaintMode::Repaint => dst_alpha > 0.02,
            }
        })
        .collect()
}

fn seed_color_groups(cur_surf: &Surface, seeds: &[[i32; 2]], tol: f32) -> Vec<Vec<[i32; 2]>> {
    let fmt = cur_surf.format();
    let ch = fmt.channels().clamp(1, 8);
    let mut buf = [0.0f32; 8];
    let mut groups: Vec<([f32; 4], Vec<[i32; 2]>)> = Vec::new();
    for &[sx, sy] in seeds {
        cur_surf.read_pixel(sx, sy, &mut buf[..ch]);
        let rgba = to_rgba(&fmt, &buf[..ch]);
        if let Some((_, list)) = groups.iter_mut().find(|(c, _)| {
            (c[0] - rgba[0]).abs() <= tol
                && (c[1] - rgba[1]).abs() <= tol
                && (c[2] - rgba[2]).abs() <= tol
                && (c[3] - rgba[3]).abs() <= tol
        }) {
            list.push([sx, sy]);
        } else {
            groups.push((rgba, vec![[sx, sy]]));
        }
    }
    groups.into_iter().map(|(_, list)| list).collect()
}

fn smart_color_groups_fill(
    cur_surf: &Surface,
    bounds: Rect,
    seeds: &[[i32; 2]],
    extra_barrier: Option<&[bool]>,
    opts: SmartFillOptions,
    fill_tiny: bool,
) -> SmartFillResult {
    let w = bounds.width() as usize;
    let h = bounds.height() as usize;
    let groups = seed_color_groups(cur_surf, seeds, opts.tolerance);
    let mut merged = vec![false; w * h];
    let mut touched_border = false;
    for group in groups {
        let [sx, sy] = group[0];
        let seed_idx = ((sy - bounds.y0) as usize) * w + ((sx - bounds.x0) as usize);
        let mut barrier = same_color_barrier(cur_surf, bounds, seed_idx, opts.tolerance);
        if let Some(extra) = extra_barrier {
            for (dst, &src) in barrier.iter_mut().zip(extra) {
                *dst |= src;
            }
        }
        let res = smart_bucket_masks_with_barrier(&barrier, bounds, &group, opts, fill_tiny);
        touched_border |= res.touched_border;
        for (dst, add) in merged.iter_mut().zip(res.mask) {
            *dst |= add;
        }
    }
    let pixel_count = merged.iter().filter(|&&v| v).count();
    SmartFillResult { area: bounds, mask: merged, pixel_count, touched_border }
}

fn compute_smart_mask_at(cmd: &str, doc: &Document, id: LayerId, frame: usize, sp: &SmartFillParams) -> Result<(Surface, SmartFillResult)> {
    let bounds = doc.bounds();
    let in_bounds: Vec<[i32; 2]> = sp.seeds.iter().copied().filter(|&[x, y]| bounds.contains(x, y)).collect();
    if in_bounds.is_empty() || (!sp.had_seeds_array && in_bounds.len() != sp.seeds.len()) {
        return Err(bad(cmd, "seed point is outside canvas bounds"));
    }
    let cur_surf = surface_of_layer_at(doc, id, frame).ok_or_else(|| bad(cmd, "active layer has no raster surface"))?;
    let filtered = filter_seeds_by_paint_mode(&cur_surf, in_bounds, sp.paint_mode, sp.erase);
    if filtered.is_empty() {
        return Ok((cur_surf, SmartFillResult::empty(bounds)));
    }
    let res = match sp.line_source {
        LineSource::Ref => {
            let lid = sp.req_line.ok_or_else(|| bad(cmd, "no reference layer selected for `lineSource=\"ref\"`"))?;
            let surf = surface_of_layer_at(doc, lid, frame).ok_or_else(|| bad(cmd, "reference layer has no raster surface"))?;
            let barrier = combined_line_barrier(&[&surf], bounds, sp.opts.line_alpha_threshold);
            smart_bucket_masks_with_barrier(&barrier, bounds, &filtered, sp.opts, sp.fill_tiny)
        }
        LineSource::Auto => {
            let line_id = sp.req_line.or_else(|| auto_line_layer_id(doc, id)).filter(|lid| *lid != id);
            if let Some(surf) = line_id.and_then(|lid| surface_of_layer_at(doc, lid, frame)) {
                let barrier = combined_line_barrier(&[&surf], bounds, sp.opts.line_alpha_threshold);
                smart_bucket_masks_with_barrier(&barrier, bounds, &filtered, sp.opts, sp.fill_tiny)
            } else {
                smart_color_groups_fill(&cur_surf, bounds, &filtered, None, sp.opts, sp.fill_tiny)
            }
        }
        LineSource::Current => smart_color_groups_fill(&cur_surf, bounds, &filtered, None, sp.opts, sp.fill_tiny),
        LineSource::AllVisible => {
            let other_surfs = all_visible_surfaces_at(doc, frame, Some(id));
            let extra = if other_surfs.is_empty() {
                None
            } else {
                let refs: Vec<&Surface> = other_surfs.iter().collect();
                Some(combined_line_barrier(&refs, bounds, sp.opts.line_alpha_threshold))
            };
            smart_color_groups_fill(&cur_surf, bounds, &filtered, extra.as_deref(), sp.opts, sp.fill_tiny)
        }
    };
    Ok((cur_surf, res))
}

fn compute_smart_multi_results(
    cmd: &str,
    doc: &Document,
    id: LayerId,
    targets: &[MultiCelTarget],
    sp: &SmartFillParams,
    ctx: Option<&JobCtx>,
) -> Result<Vec<(MultiCelTarget, SmartFillResult)>> {
    let total = targets.len().max(1);
    let done = AtomicUsize::new(0);
    targets
        .par_iter()
        .map(|&target| {
            if let Some(c) = ctx {
                c.check()?;
            }
            let (_, res) = compute_smart_mask_at(cmd, doc, id, target.frame(), sp)?;
            if let Some(c) = ctx {
                let n = done.fetch_add(1, Ordering::Relaxed) + 1;
                c.progress(n as f32 / total as f32, &format!("Smart Fill {n} / {total}..."));
            }
            Ok((target, res))
        })
        .collect()
}

fn apply_smart_multi_results(
    doc: &mut Document,
    id: LayerId,
    selected_frames: &BTreeSet<usize>,
    results: Vec<(MultiCelTarget, SmartFillResult)>,
    sp: &SmartFillParams,
) -> Value {
    let fmt = doc.pixel_format();
    let effective_mode = if sp.erase { FillPaintMode::Normal } else { sp.paint_mode };
    let mut total_written = 0usize;
    let mut updated_cels = 0usize;
    let mut any_border = false;
    if let Some(v) = doc.layer_mut(id).and_then(|l| l.video.as_mut()) {
        let _ = crate::video_cmds::unlink_selected_cels(v, selected_frames, false, fmt);
        for (target, res) in results {
            any_border |= res.touched_border;
            if res.pixel_count == 0 {
                continue;
            }
            match target {
                MultiCelTarget::Existing { rep_frame } => {
                    if let Some(cid) = v.cel_at(rep_frame).filter(|c| !c.is_empty())
                        && let Some(cel) = v.cel_mut(cid)
                    {
                        let written = write_mask_to_surface_opts(&mut cel.surface, res.area, &res.mask, sp.write_rgba, effective_mode);
                        if written > 0 {
                            total_written += written;
                            updated_cels += 1;
                        }
                    }
                }
                MultiCelTarget::Empty { frame } => {
                    let mut filled_surf = Surface::new(fmt);
                    let written = write_mask_to_surface_opts(&mut filled_surf, res.area, &res.mask, sp.write_rgba, effective_mode);
                    if written > 0 {
                        let new_cid = v.push_cel(Cel::from_surface(filled_surf));
                        if let Some(slot) = v.exposure.get_mut(frame) {
                            *slot = new_cid;
                        }
                        total_written += written;
                        updated_cels += 1;
                    }
                }
            }
        }
        if updated_cels > 0 {
            v.touch();
        }
    }
    crate::video_cmds::sync(doc);
    json!({
        "filled": total_written,
        "updatedCels": updated_cels,
        "frames": selected_frames.len(),
        "touchedBorder": any_border
    })
}

fn smart_multi_frames(
    cmd: &str,
    doc: &mut Document,
    id: LayerId,
    selected_frames: &BTreeSet<usize>,
    sp: &SmartFillParams,
) -> Result<Value> {
    let targets = collect_multi_targets(cmd, doc, id, selected_frames, !sp.erase)?;
    if targets.is_empty() {
        crate::video_cmds::sync(doc);
        return Ok(json!({ "filled": 0, "updatedCels": 0, "frames": selected_frames.len(), "touchedBorder": false }));
    }
    let results = compute_smart_multi_results(cmd, doc, id, &targets, sp, None)?;
    Ok(apply_smart_multi_results(doc, id, selected_frames, results, sp))
}

fn smart_single_frame(cmd: &str, doc: &mut Document, id: LayerId, frame: usize, sp: &SmartFillParams) -> Result<Value> {
    let (mut next_surf, res) = compute_smart_mask_at(cmd, doc, id, frame, sp)?;
    if res.pixel_count == 0 {
        return Ok(json!({ "filled": 0, "touchedBorder": res.touched_border, "frame": frame }));
    }
    let effective_mode = if sp.erase { FillPaintMode::Normal } else { sp.paint_mode };
    let written = write_mask_to_surface_opts(&mut next_surf, res.area, &res.mask, sp.write_rgba, effective_mode);
    if written > 0 {
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        if let Some(v) = &mut layer.video {
            let f_clamped = frame.min(v.len().saturating_sub(1));
            crate::video_cmds::set_frame_surface(v, f_clamped, next_surf);
        } else if let Some(s_mut) = layer.surface_mut() {
            *s_mut = next_surf;
        }
        crate::video_cmds::sync(doc);
    }
    Ok(json!({ "filled": written, "touchedBorder": res.touched_border, "frame": frame }))
}

fn smart_fill(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "animation.fill.smart";
    opt_obj(CMD, p)?;
    let (seeds, had_seeds_array) = parse_smart_seeds(CMD, p)?;
    let rgba = fill_color_rgba(CMD, s, p)?;
    let gap_radius = opt_u32_clamped(CMD, p, "gapRadius", 3, MAX_GAP_RADIUS)?;
    let area_scale = opt_u32_clamped(CMD, p, "areaScale", 1, MAX_AREA_SCALE)?;
    let tolerance = opt_tolerance(CMD, p, 0.12)?;
    let fill_tiny = opt_bool(CMD, p, "fillTinyGaps", false)?;
    let paint_mode = opt_paint_mode(CMD, p)?;
    let erase = opt_bool(CMD, p, "erase", false)?;
    let req_line = opt_line_layer(CMD, p)?;
    let line_source = opt_line_source(CMD, p)?;
    let req_frame = opt_frame(CMD, p, "frame")?;
    let req_frames = opt_enclose_frames(CMD, p)?;

    let sp = SmartFillParams {
        seeds,
        had_seeds_array,
        line_source,
        req_line,
        opts: SmartFillOptions { gap_radius, area_scale, tolerance, ..Default::default() },
        fill_tiny,
        paint_mode,
        erase,
        write_rgba: if erase { [0.0, 0.0, 0.0, 0.0] } else { rgba },
    };
    let label = if erase { "Smart Unpaint Pocket" } else { "Smart Animator Fill" };

    if let Some(frames) = req_frames.as_ref().filter(|f| f.len() >= BG_MULTI_FRAME_THRESHOLD) {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        let id = st.active_layer.ok_or(EngineError::NoDocument)?;
        if st.doc.layer(id).is_some_and(|l| l.video.is_some()) {
            check_unlocked_target(CMD, &st.doc, id)?;
            let mut work_doc = (*st.doc).clone();
            crate::video_cmds::store(&mut work_doc);
            let targets = collect_multi_targets(CMD, &work_doc, id, frames, !sp.erase)?;
            let frames_owned = frames.clone();
            let sp_work = sp.clone();
            return crate::jobs::run(
                s,
                label,
                true,
                move |ctx| compute_smart_multi_results(CMD, &work_doc, id, &targets, &sp_work, Some(ctx)),
                move |s, results| {
                    s.edit(label, move |doc, _| {
                        crate::video_cmds::store(doc);
                        Ok(apply_smart_multi_results(doc, id, &frames_owned, results, &sp))
                    })
                },
            );
        }
    }

    s.edit(label, move |doc, active| {
        crate::video_cmds::store(doc);
        let id = active.ok_or(EngineError::NoDocument)?;
        check_unlocked_target(CMD, doc, id)?;
        let is_video = doc.layer(id).is_some_and(|l| l.video.is_some());
        if let Some(frames) = req_frames.as_ref().filter(|f| f.len() > 1 && is_video) {
            return smart_multi_frames(CMD, doc, id, frames, &sp);
        }
        let frame = req_frames
            .as_ref()
            .and_then(|f| f.iter().next().copied())
            .or(req_frame)
            .unwrap_or_else(|| doc.timeline.as_ref().map_or(0, |t| t.current));
        smart_single_frame(CMD, doc, id, frame, &sp)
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
    paint_mode: FillPaintMode,
    anti_alias: bool,
    erase: bool,
    write_rgba: [f32; 4],
}

#[derive(Clone)]
enum EncloseComputedMask {
    Binary(Rect, Vec<bool>),
    Alpha(Rect, Vec<f32>),
}

impl EncloseComputedMask {
    fn is_empty(&self) -> bool {
        match self {
            Self::Binary(_, m) => !m.iter().any(|&v| v),
            Self::Alpha(_, m) => !m.iter().any(|&a| a > 0.0),
        }
    }
}

fn write_enclose_mask(surf: &mut Surface, mask: &EncloseComputedMask, ep: EncloseParams) -> usize {
    match mask {
        EncloseComputedMask::Binary(roi, m) => {
            let mode = if ep.erase { FillPaintMode::Normal } else { ep.paint_mode };
            write_mask_to_surface_opts(surf, *roi, m, ep.write_rgba, mode)
        }
        EncloseComputedMask::Alpha(roi, m) => {
            let erase = ep.erase || ep.mode == EncloseMode::FreehandErase;
            write_alpha_mask_to_surface_opts(surf, *roi, m, ep.write_rgba, ep.paint_mode, erase)
        }
    }
}

fn compute_enclose_mask_at(
    cmd: &str,
    doc: &Document,
    id: LayerId,
    frame: usize,
    pts: &[[f64; 2]],
    ep: EncloseParams,
) -> Result<EncloseComputedMask> {
    let bounds = doc.bounds();
    match ep.mode {
        EncloseMode::FreehandFill | EncloseMode::FreehandErase => {
            let (roi, alphas, _) = polygon_alpha_mask(bounds, pts, ep.anti_alias);
            Ok(EncloseComputedMask::Alpha(roi, alphas))
        }
        EncloseMode::Lineart => {
            let line_surfs = resolve_enclose_line_surfaces(cmd, doc, id, frame, ep.line_source, ep.req_line)?;
            let refs: Vec<&Surface> = line_surfs.iter().collect();
            let res = enclose_and_fill_mask_from_surfaces(&refs, bounds, pts, ep.opts, ep.fill_tiny);
            Ok(EncloseComputedMask::Binary(res.area, res.mask))
        }
    }
}

fn compute_enclose_multi_results(
    cmd: &str,
    doc: &Document,
    id: LayerId,
    targets: &[MultiCelTarget],
    pts: &[[f64; 2]],
    ep: EncloseParams,
    ctx: Option<&JobCtx>,
) -> Result<Vec<(MultiCelTarget, EncloseComputedMask)>> {
    let bounds = doc.bounds();
    match ep.mode {
        EncloseMode::FreehandFill | EncloseMode::FreehandErase => {
            if let Some(c) = ctx {
                c.check()?;
            }
            let (roi, alphas, _) = polygon_alpha_mask(bounds, pts, ep.anti_alias);
            let shared = EncloseComputedMask::Alpha(roi, alphas);
            Ok(targets.iter().map(|&t| (t, shared.clone())).collect())
        }
        EncloseMode::Lineart => {
            let total = targets.len().max(1);
            let done = AtomicUsize::new(0);
            targets
                .par_iter()
                .map(|&target| {
                    if let Some(c) = ctx {
                        c.check()?;
                    }
                    let mask = compute_enclose_mask_at(cmd, doc, id, target.frame(), pts, ep)?;
                    if let Some(c) = ctx {
                        let n = done.fetch_add(1, Ordering::Relaxed) + 1;
                        c.progress(n as f32 / total as f32, &format!("Enclose Fill {n} / {total}..."));
                    }
                    Ok((target, mask))
                })
                .collect()
        }
    }
}

fn apply_enclose_multi_results(
    doc: &mut Document,
    id: LayerId,
    selected_frames: &BTreeSet<usize>,
    results: Vec<(MultiCelTarget, EncloseComputedMask)>,
    ep: EncloseParams,
) -> Value {
    let fmt = doc.pixel_format();
    let mut total_written = 0usize;
    let mut updated_cels = 0usize;
    if let Some(v) = doc.layer_mut(id).and_then(|l| l.video.as_mut()) {
        let _ = crate::video_cmds::unlink_selected_cels(v, selected_frames, false, fmt);
        for (target, mask) in results {
            if mask.is_empty() {
                continue;
            }
            match target {
                MultiCelTarget::Existing { rep_frame } => {
                    if let Some(cid) = v.cel_at(rep_frame).filter(|c| !c.is_empty())
                        && let Some(cel) = v.cel_mut(cid)
                    {
                        let written = write_enclose_mask(&mut cel.surface, &mask, ep);
                        if written > 0 {
                            total_written += written;
                            updated_cels += 1;
                        }
                    }
                }
                MultiCelTarget::Empty { frame } => {
                    let mut filled_surf = Surface::new(fmt);
                    let written = write_enclose_mask(&mut filled_surf, &mask, ep);
                    if written > 0 {
                        let new_cid = v.push_cel(Cel::from_surface(filled_surf));
                        if let Some(slot) = v.exposure.get_mut(frame) {
                            *slot = new_cid;
                        }
                        total_written += written;
                        updated_cels += 1;
                    }
                }
            }
        }
        if updated_cels > 0 {
            v.touch();
        }
    }
    crate::video_cmds::sync(doc);
    json!({ "filled": total_written, "updatedCels": updated_cels, "frames": selected_frames.len() })
}

fn enclose_multi_frames(
    cmd: &str,
    doc: &mut Document,
    id: LayerId,
    selected_frames: &BTreeSet<usize>,
    pts: &[[f64; 2]],
    ep: EncloseParams,
) -> Result<Value> {
    let include_empty = !ep.erase && ep.mode != EncloseMode::FreehandErase;
    let targets = collect_multi_targets(cmd, doc, id, selected_frames, include_empty)?;
    if targets.is_empty() {
        crate::video_cmds::sync(doc);
        return Ok(json!({ "filled": 0, "updatedCels": 0, "frames": selected_frames.len() }));
    }
    let cel_masks = compute_enclose_multi_results(cmd, doc, id, &targets, pts, ep, None)?;
    Ok(apply_enclose_multi_results(doc, id, selected_frames, cel_masks, ep))
}

fn enclose_single_frame(cmd: &str, doc: &mut Document, id: LayerId, frame: usize, pts: &[[f64; 2]], ep: EncloseParams) -> Result<Value> {
    let cur_surf = surface_of_layer_at(doc, id, frame).ok_or_else(|| bad(cmd, "active layer has no raster surface"))?;
    let mask = compute_enclose_mask_at(cmd, doc, id, frame, pts, ep)?;
    if mask.is_empty() {
        return Ok(json!({ "filled": 0, "frame": frame }));
    }
    let mut next_surf = cur_surf;
    let written = write_enclose_mask(&mut next_surf, &mask, ep);
    if written > 0 {
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        if let Some(v) = &mut layer.video {
            let f_clamped = frame.min(v.len().saturating_sub(1));
            crate::video_cmds::set_frame_surface(v, f_clamped, next_surf);
        } else if let Some(s_mut) = layer.surface_mut() {
            *s_mut = next_surf;
        }
        crate::video_cmds::sync(doc);
    }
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
    let fill_tiny = opt_bool(CMD, p, "fillTinyGaps", true)?;
    let paint_mode = opt_paint_mode(CMD, p)?;
    let anti_alias = opt_bool(CMD, p, "antiAlias", false)?;
    let erase = opt_bool(CMD, p, "erase", false)?;
    let req_line = opt_line_layer(CMD, p)?;
    let req_frame = opt_frame(CMD, p, "frame")?;

    let effective_erase = erase || mode == EncloseMode::FreehandErase;
    let undo_label = if effective_erase {
        if mode == EncloseMode::Lineart { "Enclose Unpaint" } else { "Freehand Erase" }
    } else {
        match mode {
            EncloseMode::FreehandFill => "Freehand Fill",
            EncloseMode::FreehandErase => "Freehand Erase",
            EncloseMode::Lineart => "Enclose & Fill",
        }
    };
    let ep = EncloseParams {
        mode,
        line_source,
        req_line,
        opts: SmartFillOptions { gap_radius, area_scale, ..Default::default() },
        fill_tiny,
        paint_mode,
        anti_alias,
        erase,
        write_rgba: if effective_erase { [0.0, 0.0, 0.0, 0.0] } else { rgba },
    };

    if let Some(frames) = req_frames.as_ref().filter(|f| f.len() >= BG_MULTI_FRAME_THRESHOLD) {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        let id = st.active_layer.ok_or(EngineError::NoDocument)?;
        if st.doc.layer(id).is_some_and(|l| l.video.is_some()) {
            check_unlocked_target(CMD, &st.doc, id)?;
            let mut work_doc = (*st.doc).clone();
            crate::video_cmds::store(&mut work_doc);
            let targets = collect_multi_targets(CMD, &work_doc, id, frames, !effective_erase)?;
            let frames_owned = frames.clone();
            return crate::jobs::run(
                s,
                undo_label,
                true,
                move |ctx| compute_enclose_multi_results(CMD, &work_doc, id, &targets, &pts, ep, Some(ctx)),
                move |s, results| {
                    s.edit(undo_label, move |doc, _| {
                        crate::video_cmds::store(doc);
                        Ok(apply_enclose_multi_results(doc, id, &frames_owned, results, ep))
                    })
                },
            );
        }
    }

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

fn parse_multi_waypoints(cmd: &str, p: &Value) -> Result<Vec<(usize, [f64; 2])>> {
    let Some(v) = p.get("waypoints").filter(|v| !v.is_null()) else {
        return Ok(Vec::new());
    };
    let arr = v.as_array().ok_or_else(|| bad(cmd, "`waypoints` must be an array of {frame, x, y}"))?;
    let mut map = BTreeMap::new();
    for item in arr {
        let f = item
            .get("frame")
            .and_then(Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n < photocraft_doc::video::MAX_FRAMES)
            .ok_or_else(|| bad(cmd, "invalid `frame` in `waypoints`"))?;
        let x = item.get("x").and_then(Value::as_f64).filter(|n| n.is_finite()).ok_or_else(|| bad(cmd, "invalid `x` in `waypoints`"))?;
        let y = item.get("y").and_then(Value::as_f64).filter(|n| n.is_finite()).ok_or_else(|| bad(cmd, "invalid `y` in `waypoints`"))?;
        map.insert(f, [x, y]);
    }
    Ok(map.into_iter().collect())
}

fn predict_seed_at(f: usize, waypoints: &[(usize, [f64; 2])], prev: Option<&RegionSignature>, ov: Option<[i32; 2]>) -> [i32; 2] {
    if let Some(seed) = ov {
        return seed;
    }
    if waypoints.is_empty() {
        return prev.map_or([0, 0], |s| [s.centroid[0].round() as i32, s.centroid[1].round() as i32]);
    }
    let first = waypoints[0];
    let last = waypoints[waypoints.len() - 1];
    if f <= first.0 {
        return [first.1[0].round() as i32, first.1[1].round() as i32];
    }
    if f >= last.0 {
        return [last.1[0].round() as i32, last.1[1].round() as i32];
    }
    let idx = waypoints.partition_point(|&(wf, _)| wf <= f);
    let (wf0, p0) = waypoints[idx.saturating_sub(1)];
    let (wf1, p1) = waypoints.get(idx).copied().unwrap_or((wf0, p0));
    if wf0 == f || wf0 == wf1 {
        return [p0[0].round() as i32, p0[1].round() as i32];
    }
    if let Some(sig) = prev {
        let rem = (wf1 - f + 1).max(1) as f32;
        let px = sig.centroid[0] + (p1[0] as f32 - sig.centroid[0]) / rem;
        let py = sig.centroid[1] + (p1[1] as f32 - sig.centroid[1]) / rem;
        return [px.round() as i32, py.round() as i32];
    }
    let t = (f - wf0) as f64 / (wf1 - wf0) as f64;
    [(p0[0] + (p1[0] - p0[0]) * t).round() as i32, (p0[1] + (p1[1] - p0[1]) * t).round() as i32]
}

struct MultiStepConfig {
    line_source: LineSource,
    req_line: Option<LayerId>,
    opts: SmartFillOptions,
    fill_tiny: bool,
    paint_mode: FillPaintMode,
    rgba: [f32; 4],
}

struct MultiFrameStepOut {
    surface: Option<Surface>,
    leaked: bool,
    unmatched: bool,
}

#[derive(Clone, Copy)]
struct MultiStepInput {
    frame: usize,
    seed: [i32; 2],
    has_override: bool,
}

fn compute_multi_frame_step(
    cmd: &str,
    doc: &Document,
    id: LayerId,
    input: MultiStepInput,
    cfg: &MultiStepConfig,
    prev_sig: &mut Option<RegionSignature>,
) -> Result<MultiFrameStepOut> {
    let bounds = doc.bounds();
    let cur_surf = surface_of_layer_at(doc, id, input.frame).unwrap_or_else(|| Surface::new(doc.pixel_format()));
    let clamped_x = input.seed[0].clamp(bounds.x0, bounds.x1 - 1);
    let clamped_y = input.seed[1].clamp(bounds.y0, bounds.y1 - 1);
    let seed_idx = ((clamped_y - bounds.y0) as usize) * (bounds.width() as usize) + ((clamped_x - bounds.x0) as usize);
    let req = SmartBarrierReq { active_id: id, frame: input.frame, source: cfg.line_source, req_line: cfg.req_line, bounds, seed_idx, opts: cfg.opts };
    let barrier = resolve_smart_barrier(cmd, doc, &cur_surf, req)?;

    if input.has_override || prev_sig.is_none() {
        if !bounds.contains(input.seed[0], input.seed[1]) {
            return Ok(MultiFrameStepOut { surface: None, leaked: false, unmatched: true });
        }
        let res = smart_bucket_masks_with_barrier(&barrier, bounds, &[input.seed], cfg.opts, cfg.fill_tiny);
        if res.touched_border {
            return Ok(MultiFrameStepOut { surface: None, leaked: true, unmatched: false });
        }
        if res.pixel_count == 0 {
            return Ok(MultiFrameStepOut { surface: None, leaked: false, unmatched: true });
        }
        *prev_sig = extract_region_signature(bounds, &res.mask);
        let mut next_surf = cur_surf;
        let written = write_mask_to_surface_opts(&mut next_surf, bounds, &res.mask, cfg.rgba, cfg.paint_mode);
        return Ok(MultiFrameStepOut { surface: (written > 0).then_some(next_surf), leaked: false, unmatched: false });
    }

    let Some(prev) = prev_sig.as_ref() else {
        return Ok(MultiFrameStepOut { surface: None, leaked: false, unmatched: true });
    };
    let m = match_region_in_barrier_opts(&barrier, bounds, prev, input.seed, cfg.opts, cfg.fill_tiny);
    if m.matched
        && let Some(sig) = m.signature
    {
        let mut next_surf = cur_surf;
        let written = write_mask_to_surface_opts(&mut next_surf, sig.mask_rect, &sig.compact_mask, cfg.rgba, cfg.paint_mode);
        *prev_sig = Some(sig);
        return Ok(MultiFrameStepOut { surface: (written > 0).then_some(next_surf), leaked: false, unmatched: false });
    }
    Ok(MultiFrameStepOut { surface: None, leaked: m.touched_border, unmatched: !m.touched_border })
}

struct RangeFrameSpan {
    from: usize,
    to: usize,
    frames: Vec<usize>,
    waypoints: Vec<(usize, [f64; 2])>,
}

struct MultiFramePlan {
    from: usize,
    to: usize,
    frames: Vec<usize>,
    waypoints: Vec<(usize, [f64; 2])>,
    overrides: BTreeMap<usize, [i32; 2]>,
    auto_track: Option<AutoTrackDir>,
    cfg: MultiStepConfig,
}

struct MultiFrameComputed {
    from: usize,
    to: usize,
    is_auto_track: bool,
    updates: Vec<(usize, Surface)>,
    leaked_frames: usize,
    unmatched_frames: usize,
    stopped_at: Option<usize>,
}

fn range_fill_touched_span(computed: &MultiFrameComputed) -> BTreeSet<usize> {
    if computed.updates.is_empty() {
        return BTreeSet::new();
    }
    if !computed.is_auto_track {
        let (lo, hi) = (computed.from.min(computed.to), computed.from.max(computed.to));
        return (lo..=hi).collect();
    }
    let mut span = BTreeSet::new();
    if computed.stopped_at != Some(computed.from) {
        if computed.from <= computed.to {
            let hi = computed.stopped_at.map_or(computed.to, |s| s.saturating_sub(1)).min(computed.to);
            if computed.from <= hi {
                span.extend(computed.from..=hi);
            }
        } else {
            let lo = computed.stopped_at.map_or(computed.to, |s| s.saturating_add(1)).max(computed.to);
            if lo <= computed.from {
                span.extend(lo..=computed.from);
            }
        }
    }
    span.extend(computed.updates.iter().map(|&(f, _)| f));
    span
}

fn opt_finite_coord(p: &Value, key: &str) -> Option<f64> {
    p.get(key).and_then(Value::as_f64).filter(|n| n.is_finite())
}

fn build_auto_track_plan(
    cmd: &str,
    p: &Value,
    doc: &Document,
    v_len: usize,
    dir: AutoTrackDir,
    waypoints: Vec<(usize, [f64; 2])>,
) -> Result<RangeFrameSpan> {
    let from = opt_frame(cmd, p, "fromFrame")?
        .or_else(|| waypoints.first().map(|w| w.0))
        .unwrap_or_else(|| doc.timeline.as_ref().map_or(0, |t| t.current));
    if from >= v_len {
        return Err(bad(cmd, format!("`fromFrame` {from} exceeds layer length {v_len}")));
    }
    let sx = opt_finite_coord(p, "x0").or_else(|| waypoints.first().map(|w| w.1[0])).ok_or_else(|| bad(cmd, "`x0` finite number required"))?;
    let sy = opt_finite_coord(p, "y0").or_else(|| waypoints.first().map(|w| w.1[1])).ok_or_else(|| bad(cmd, "`y0` finite number required"))?;
    let req_to = opt_frame(cmd, p, "toFrame")?;
    let tl = doc.timeline.as_ref();

    let (end, frames): (usize, Vec<usize>) = match dir {
        AutoTrackDir::Forward => {
            let e = match req_to {
                Some(t) if t < from => return Err(bad(cmd, "`toFrame` must be >= `fromFrame` for forward autoTrack")),
                Some(t) if t >= v_len => return Err(bad(cmd, format!("frame {t} exceeds layer length {v_len}"))),
                Some(t) => t,
                None => tl
                    .map(|t| t.work_end.saturating_sub(1))
                    .filter(|&w| w >= from && w < v_len)
                    .unwrap_or(v_len - 1)
                    .min(from + MAX_MULTI_FILL_FRAMES - 1),
            };
            let span = e - from + 1;
            if span > MAX_MULTI_FILL_FRAMES {
                return Err(bad(cmd, format!("range {span} exceeds max {MAX_MULTI_FILL_FRAMES} frames")));
            }
            (e, (from..=e).collect())
        }
        AutoTrackDir::Backward => {
            let e = match req_to {
                Some(t) if t > from => return Err(bad(cmd, "`toFrame` must be <= `fromFrame` for backward autoTrack")),
                Some(t) => t,
                None => tl
                    .map(|t| t.work_start)
                    .filter(|&w| w <= from)
                    .unwrap_or(0)
                    .max(from.saturating_sub(MAX_MULTI_FILL_FRAMES - 1)),
            };
            let span = from - e + 1;
            if span > MAX_MULTI_FILL_FRAMES {
                return Err(bad(cmd, format!("range {span} exceeds max {MAX_MULTI_FILL_FRAMES} frames")));
            }
            (e, (e..=from).rev().collect())
        }
    };
    Ok(RangeFrameSpan { from, to: end, frames, waypoints: vec![(from, [sx, sy])] })
}

fn build_waypoint_range_plan(
    cmd: &str,
    p: &Value,
    v_len: usize,
    mut waypoints: Vec<(usize, [f64; 2])>,
) -> Result<RangeFrameSpan> {
    let req_from = opt_frame(cmd, p, "fromFrame")?;
    let req_to = opt_frame(cmd, p, "toFrame")?;
    let (from, to) = if waypoints.len() >= 2 {
        let f = req_from.unwrap_or(waypoints[0].0);
        let t = req_to.unwrap_or(waypoints[waypoints.len() - 1].0);
        (f, t)
    } else {
        let x0 = opt_finite_coord(p, "x0").or_else(|| waypoints.first().map(|w| w.1[0])).ok_or_else(|| bad(cmd, "`x0` finite number required"))?;
        let y0 = opt_finite_coord(p, "y0").or_else(|| waypoints.first().map(|w| w.1[1])).ok_or_else(|| bad(cmd, "`y0` finite number required"))?;
        let x1 = opt_finite_coord(p, "x1").unwrap_or(x0);
        let y1 = opt_finite_coord(p, "y1").unwrap_or(y0);
        let f = req_from.ok_or_else(|| bad(cmd, "`fromFrame` required"))?;
        let t = req_to.ok_or_else(|| bad(cmd, "`toFrame` required"))?;
        waypoints = if f == t { vec![(f, [x0, y0])] } else { vec![(f, [x0, y0]), (t, [x1, y1])] };
        (f, t)
    };
    if from > to {
        return Err(bad(cmd, "`fromFrame` must be <= `toFrame`"));
    }
    let span = to - from + 1;
    if span > MAX_MULTI_FILL_FRAMES {
        return Err(bad(cmd, format!("range {span} exceeds max {MAX_MULTI_FILL_FRAMES} frames")));
    }
    if to >= v_len {
        return Err(bad(cmd, format!("frame range {from}..={to} exceeds layer length {v_len}")));
    }
    Ok(RangeFrameSpan { from, to, frames: (from..=to).collect(), waypoints })
}

fn build_multi_frame_plan(cmd: &str, s: &Session, p: &Value, doc: &Document, id: LayerId) -> Result<MultiFramePlan> {
    let v_len = doc
        .layer(id)
        .and_then(|l| l.video.as_ref())
        .map(|v| v.len())
        .ok_or_else(|| bad(cmd, "active layer must be an animation layer for multi-frame fill"))?;
    let auto_track = opt_auto_track(cmd, p)?;
    let waypoints = parse_multi_waypoints(cmd, p)?;
    let span = match auto_track {
        Some(dir) => build_auto_track_plan(cmd, p, doc, v_len, dir, waypoints)?,
        None => build_waypoint_range_plan(cmd, p, v_len, waypoints)?,
    };
    let overrides = parse_multi_overrides(cmd, p)?;
    let rgba = fill_color_rgba(cmd, s, p)?;
    let gap_radius = opt_u32_clamped(cmd, p, "gapRadius", 3, MAX_GAP_RADIUS)?;
    let area_scale = opt_u32_clamped(cmd, p, "areaScale", 1, MAX_AREA_SCALE)?;
    let min_area_ratio = opt_min_area_ratio(cmd, p, 0.12)?;
    let fill_tiny = opt_bool(cmd, p, "fillTinyGaps", false)?;
    let paint_mode = opt_paint_mode(cmd, p)?;
    let req_line = opt_line_layer(cmd, p)?;
    let line_source = opt_line_source(cmd, p)?;
    let opts = SmartFillOptions { gap_radius, area_scale, min_area_ratio, ..Default::default() };
    Ok(MultiFramePlan {
        from: span.from,
        to: span.to,
        frames: span.frames,
        waypoints: span.waypoints,
        overrides,
        auto_track,
        cfg: MultiStepConfig { line_source, req_line, opts, fill_tiny, paint_mode, rgba },
    })
}

fn predict_auto_track_seed(prev: Option<&RegionSignature>, prev_prev: Option<[f32; 2]>, fallback: [i32; 2], ov: Option<[i32; 2]>) -> [i32; 2] {
    if let Some(seed) = ov {
        return seed;
    }
    let Some(sig) = prev else {
        return fallback;
    };
    let vel = prev_prev.map_or([0.0, 0.0], |pp| [sig.centroid[0] - pp[0], sig.centroid[1] - pp[1]]);
    [(sig.centroid[0] + vel[0]).round() as i32, (sig.centroid[1] + vel[1]).round() as i32]
}

fn execute_multi_frame_plan(cmd: &str, doc: &Document, id: LayerId, plan: &MultiFramePlan, ctx: &JobCtx) -> Result<MultiFrameComputed> {
    let mut seen_cels = BTreeSet::new();
    let mut updates: Vec<(usize, Surface)> = Vec::new();
    let mut leaked_frames = 0usize;
    let mut unmatched_frames = 0usize;
    let mut stopped_at: Option<usize> = None;
    let mut prev_sig: Option<RegionSignature> = None;
    let mut prev_prev_centroid: Option<[f32; 2]> = None;
    let total = plan.frames.len().max(1);
    let start_pt = plan.waypoints.first().map_or([0, 0], |w| [w.1[0].round() as i32, w.1[1].round() as i32]);

    for (idx, &f) in plan.frames.iter().enumerate() {
        ctx.check()?;
        let done = idx + 1;
        ctx.progress(done as f32 / total as f32, &format!("Range Fill {done} / {total}..."));
        let cid = doc.layer(id).and_then(|l| l.video.as_ref()).and_then(|v| v.cel_at(f)).unwrap_or(CelId::EMPTY);
        if !cid.is_empty() && !seen_cels.insert(cid) {
            continue;
        }
        let ov = plan.overrides.get(&f).copied();
        let seed = if plan.auto_track.is_some() {
            predict_auto_track_seed(prev_sig.as_ref(), prev_prev_centroid, start_pt, ov)
        } else {
            predict_seed_at(f, &plan.waypoints, prev_sig.as_ref(), ov)
        };
        let prev_c = prev_sig.as_ref().map(|s| s.centroid);
        let wp_exact = plan.auto_track.is_none() && plan.waypoints.binary_search_by_key(&f, |&(wf, _)| wf).is_ok();
        let input = MultiStepInput { frame: f, seed, has_override: ov.is_some() || wp_exact };
        let step = compute_multi_frame_step(cmd, doc, id, input, &plan.cfg, &mut prev_sig)?;
        if step.leaked || step.unmatched {
            if step.leaked {
                leaked_frames += 1;
            } else {
                unmatched_frames += 1;
            }
            if plan.auto_track.is_some() {
                stopped_at = Some(f);
                break;
            }
        } else {
            if let Some(c) = prev_c {
                prev_prev_centroid = Some(c);
            }
            if let Some(next_surf) = step.surface {
                updates.push((f, next_surf));
            }
        }
    }
    Ok(MultiFrameComputed {
        from: plan.from,
        to: plan.to,
        is_auto_track: plan.auto_track.is_some(),
        updates,
        leaked_frames,
        unmatched_frames,
        stopped_at,
    })
}

fn multi_frame_fill(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "animation.fill.multiFrame";
    opt_obj(CMD, p)?;
    let st = s.active().ok_or(EngineError::NoDocument)?;
    let id = st.active_layer.ok_or(EngineError::NoDocument)?;
    check_unlocked_target(CMD, &st.doc, id)?;
    let mut work_doc = (*st.doc).clone();
    crate::video_cmds::store(&mut work_doc);
    let plan = build_multi_frame_plan(CMD, s, p, &work_doc, id)?;

    crate::jobs::run(
        s,
        "Range Fill",
        true,
        move |ctx| execute_multi_frame_plan(CMD, &work_doc, id, &plan, ctx),
        move |s, computed| {
            s.edit("Multi-Frame Range Fill", move |doc, _| {
                crate::video_cmds::store(doc);
                let updated_count = computed.updates.len();
                let fmt = doc.pixel_format();
                let touched_span = range_fill_touched_span(&computed);
                if let Some(v) = doc.layer_mut(id).and_then(|l| l.video.as_mut()) {
                    if !touched_span.is_empty() {
                        let _ = crate::video_cmds::unlink_selected_cels(v, &touched_span, false, fmt);
                    }
                    for (f, surf) in computed.updates {
                        crate::video_cmds::set_frame_surface(v, f, surf);
                    }
                }
                crate::video_cmds::sync(doc);
                Ok(json!({
                    "updated": updated_count,
                    "leakedSkipped": computed.leaked_frames,
                    "unmatched": computed.unmatched_frames,
                    "fromFrame": computed.from,
                    "toFrame": computed.to,
                    "stoppedAt": computed.stopped_at
                }))
            })
        },
    )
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
            params: r#"{x?:i32, y?:i32, seeds?:[[i32,i32]], frames?:[usize], color?:str, paintMode?:"normal"|"behind"|"repaint", tolerance?:0.0..=1.0, fillTinyGaps?:bool, erase?:bool, lineSource?:"auto"|"current"|"allVisible"|"ref", lineLayer?:u64, gapRadius?:0..15, areaScale?:0..3, frame?:usize} → {filled, touchedBorder}"#,
            enabled: has_doc,
            journal: true,
            run: |s, p| smart_fill(s, p),
        },
        CommandSpec {
            id: "animation.fill.enclose",
            label: "Enclose & Fill",
            menu: &[],
            shortcut: None,
            params: r#"{points:[[f64,f64]], mode?:"lineart"|"freehandFill"|"freehandErase", paintMode?:"normal"|"behind"|"repaint", antiAlias?:bool, erase?:bool, frames?:[usize], color?:str, lineSource?:"auto"|"current"|"allVisible"|"ref", lineLayer?:u64, gapRadius?:0..15, areaScale?:0..3, fillTinyGaps?:true, frame?:usize} → {filled}"#,
            enabled: has_doc,
            journal: true,
            run: |s, p| enclose_fill(s, p),
        },
        CommandSpec {
            id: "animation.fill.multiFrame",
            label: "Frame-Range Guided Fill",
            menu: &[],
            shortcut: None,
            params: r#"{x0?:f64, y0?:f64, x1?:f64, y1?:f64, fromFrame?:usize, toFrame?:usize, waypoints?:[{frame:usize,x:f64,y:f64}], autoTrack?:"forward"|"backward", overrides?:[{frame:usize,x:i32,y:i32}], color?:str, paintMode?:"normal"|"behind"|"repaint", minAreaRatio?:0.02..=0.50, fillTinyGaps?:bool, lineSource?:"auto"|"current"|"allVisible"|"ref", lineLayer?:u64, gapRadius?:0..15, areaScale?:0..3} → {updated, leakedSkipped, unmatched, stoppedAt}"#,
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
        assert_eq!(res["updatedCels"], 3);

        let st = s.active().unwrap();
        let v = st.doc.layer(color_id).unwrap().video.as_ref().unwrap();
        let mut px = [0.0f32; 4];
        v.frame(0).unwrap().read_pixel(8, 8, &mut px);
        assert!(px[0] > 0.9 && px[3] > 0.9, "drawn frame 0 must be filled");
        assert!(!v.cel_at(1).unwrap().is_empty(), "selected empty slot 1 must be filled with a new cel");
        v.frame(1).unwrap().read_pixel(8, 8, &mut px);
        assert!(px[0] > 0.9 && px[3] > 0.9, "empty slot 1 pixels must be painted");
        v.frame(2).unwrap().read_pixel(8, 8, &mut px);
        assert!(px[0] > 0.9 && px[3] > 0.9, "drawn frame 2 must be filled");
        v.frame(3).unwrap().read_pixel(8, 8, &mut px);
        assert!(px[3] < 0.05, "held frame 3 outside selection must be auto-unlinked and untouched");

        assert!(s.undo());
        let st2 = s.active().unwrap();
        let v2 = st2.doc.layer(color_id).unwrap().video.as_ref().unwrap();
        v2.frame(0).unwrap().read_pixel(8, 8, &mut px);
        assert!(px[3] < 0.05, "one undo must revert all selected frames");
        assert!(v2.cel_at(1).unwrap().is_empty(), "one undo must restore slot 1 back to CelId::EMPTY");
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

    #[test]
    fn enclose_lineart_ignores_visible_white_background_in_all_visible() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 24, "height": 24, "background": "white"})).unwrap();
        s.execute("timeline.create", json!({"duration": 2, "fps": 12.0})).unwrap();
        let color_id = LayerId(s.execute("layer.new.layer", json!({"name": "Color"})).unwrap()["layer"].as_u64().unwrap());
        let line_id = LayerId(s.execute("layer.new.staticLayer", json!({"name": "Line"})).unwrap()["layer"].as_u64().unwrap());

        s.edit("Draw Closed Box", |doc, _| {
            let surf = doc.layer_mut(line_id).unwrap().surface_mut().unwrap();
            for x in 6..=18 {
                surf.write_pixel(x, 6, &[0.0, 0.0, 0.0, 1.0]);
                surf.write_pixel(x, 18, &[0.0, 0.0, 0.0, 1.0]);
            }
            for y in 6..=18 {
                surf.write_pixel(6, y, &[0.0, 0.0, 0.0, 1.0]);
                surf.write_pixel(18, y, &[0.0, 0.0, 0.0, 1.0]);
            }
            Ok(())
        })
        .unwrap();

        s.execute("layer.select", json!({"layer": color_id.0})).unwrap();
        let lasso = json!([[3.0, 3.0], [21.0, 3.0], [21.0, 21.0], [3.0, 21.0]]);
        let res = s
            .execute(
                "animation.fill.enclose",
                json!({
                    "points": lasso,
                    "mode": "lineart",
                    "lineSource": "allVisible",
                    "color": "#ff3040",
                    "gapRadius": 2,
                    "areaScale": 0
                }),
            )
            .unwrap();
        assert!(res["filled"].as_u64().unwrap() > 0, "enclose lineart must ignore white Background in allVisible");
        let mut px = [0.0f32; 4];
        let v = s.active().unwrap().doc.layer(color_id).unwrap().video.as_ref().unwrap();
        v.frame(0).unwrap().read_pixel(12, 12, &mut px);
        assert!(px[0] > 0.9 && px[3] > 0.9, "box interior must be filled");
        v.frame(0).unwrap().read_pixel(1, 1, &mut px);
        assert!(px[3] < 0.05, "exterior outside lasso must stay transparent");
    }

    #[test]
    fn smart_bucket_drag_seeds_single_undo_and_unpaint_pocket() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 32, "height": 32, "background": "transparent"})).unwrap();
        let color_id = LayerId(s.execute("layer.new.staticLayer", json!({"name": "Color"})).unwrap()["layer"].as_u64().unwrap());
        let line_id = LayerId(s.execute("layer.new.staticLayer", json!({"name": "Line"})).unwrap()["layer"].as_u64().unwrap());

        s.edit("Draw Two Boxes", |doc, _| {
            let surf = doc.layer_mut(line_id).unwrap().surface_mut().unwrap();
            for x in 2..=12 {
                surf.write_pixel(x, 2, &[0.0, 0.0, 0.0, 1.0]);
                surf.write_pixel(x, 12, &[0.0, 0.0, 0.0, 1.0]);
            }
            for y in 2..=12 {
                surf.write_pixel(2, y, &[0.0, 0.0, 0.0, 1.0]);
                surf.write_pixel(12, y, &[0.0, 0.0, 0.0, 1.0]);
            }
            for x in 18..=28 {
                surf.write_pixel(x, 18, &[0.0, 0.0, 0.0, 1.0]);
                surf.write_pixel(x, 28, &[0.0, 0.0, 0.0, 1.0]);
            }
            for y in 18..=28 {
                surf.write_pixel(18, y, &[0.0, 0.0, 0.0, 1.0]);
                surf.write_pixel(28, y, &[0.0, 0.0, 0.0, 1.0]);
            }
            Ok(())
        })
        .unwrap();

        s.execute("layer.select", json!({"layer": color_id.0})).unwrap();
        let res = s
            .execute(
                "animation.fill.smart",
                json!({
                    "seeds": [[7, 7], [23, 23]],
                    "color": "#2090ff",
                    "lineSource": "allVisible",
                    "gapRadius": 1,
                    "areaScale": 0
                }),
            )
            .unwrap();
        assert!(res["filled"].as_u64().unwrap() > 100);
        let mut px = [0.0f32; 4];
        let surf = s.active().unwrap().doc.layer(color_id).unwrap().surface().unwrap();
        surf.read_pixel(7, 7, &mut px);
        assert!(px[2] > 0.9 && px[3] > 0.9);
        surf.read_pixel(23, 23, &mut px);
        assert!(px[2] > 0.9 && px[3] > 0.9);

        // Unpaint only the first pocket with erase: true
        s.execute(
            "animation.fill.smart",
            json!({ "x": 7, "y": 7, "erase": true, "lineSource": "allVisible", "gapRadius": 1, "areaScale": 0 }),
        )
        .unwrap();
        let surf2 = s.active().unwrap().doc.layer(color_id).unwrap().surface().unwrap();
        surf2.read_pixel(7, 7, &mut px);
        assert!(px[3] < 0.05, "unpainted pocket must be transparent");
        surf2.read_pixel(23, 23, &mut px);
        assert!(px[2] > 0.9 && px[3] > 0.9, "adjacent pocket must remain painted");

        assert!(s.undo());
        assert!(s.undo(), "single undo must revert both drag-fill pockets");
        let surf3 = s.active().unwrap().doc.layer(color_id).unwrap().surface().unwrap();
        surf3.read_pixel(23, 23, &mut px);
        assert!(px[3] < 0.05);
    }

    #[test]
    fn smart_bucket_paint_modes_behind_and_repaint() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 16, "height": 16, "background": "transparent"})).unwrap();
        let color_id = LayerId(s.execute("layer.new.staticLayer", json!({"name": "Color"})).unwrap()["layer"].as_u64().unwrap());
        let line_id = LayerId(s.execute("layer.new.staticLayer", json!({"name": "Line"})).unwrap()["layer"].as_u64().unwrap());

        s.edit("Setup Box and Stroke", |doc, _| {
            let lsurf = doc.layer_mut(line_id).unwrap().surface_mut().unwrap();
            for x in 2..=13 {
                lsurf.write_pixel(x, 2, &[0.0, 0.0, 0.0, 1.0]);
                lsurf.write_pixel(x, 13, &[0.0, 0.0, 0.0, 1.0]);
            }
            for y in 2..=13 {
                lsurf.write_pixel(2, y, &[0.0, 0.0, 0.0, 1.0]);
                lsurf.write_pixel(13, y, &[0.0, 0.0, 0.0, 1.0]);
            }
            let csurf = doc.layer_mut(color_id).unwrap().surface_mut().unwrap();
            for y in 6..=9 {
                for x in 6..=9 {
                    csurf.write_pixel(x, y, &[0.1, 0.8, 0.2, 1.0]);
                }
            }
            Ok(())
        })
        .unwrap();

        s.execute("layer.select", json!({"layer": color_id.0})).unwrap();
        s.execute(
            "animation.fill.smart",
            json!({ "x": 4, "y": 4, "color": "#ff2020", "paintMode": "behind", "lineSource": "allVisible", "gapRadius": 0, "areaScale": 0 }),
        )
        .unwrap();
        let mut px = [0.0f32; 4];
        let surf = s.active().unwrap().doc.layer(color_id).unwrap().surface().unwrap();
        surf.read_pixel(4, 4, &mut px);
        assert!(px[0] > 0.9 && px[1] < 0.2, "behind must fill transparent area");
        surf.read_pixel(7, 7, &mut px);
        assert!(px[1] > 0.7 && px[0] < 0.2, "behind must preserve existing green stroke");

        s.execute(
            "animation.fill.smart",
            json!({ "x": 4, "y": 4, "color": "#2040ff", "paintMode": "repaint", "lineSource": "allVisible", "gapRadius": 0, "areaScale": 0 }),
        )
        .unwrap();
        let surf2 = s.active().unwrap().doc.layer(color_id).unwrap().surface().unwrap();
        surf2.read_pixel(4, 4, &mut px);
        assert!(px[2] > 0.9, "repaint must recolor existing painted region");
        surf2.read_pixel(0, 0, &mut px);
        assert!(px[3] < 0.05, "repaint must keep outside transparent");
    }

    #[test]
    fn smart_bucket_multi_frame_parallel_auto_unlinks_in_one_undo() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 20, "height": 20, "background": "transparent"})).unwrap();
        s.execute("timeline.create", json!({"duration": 4, "fps": 12.0})).unwrap();
        let color_id = LayerId(s.execute("layer.new.layer", json!({"name": "Color"})).unwrap()["layer"].as_u64().unwrap());
        let line_id = LayerId(s.execute("layer.new.staticLayer", json!({"name": "Line"})).unwrap()["layer"].as_u64().unwrap());

        s.edit("Setup Multi Cels", |doc, _| {
            let lsurf = doc.layer_mut(line_id).unwrap().surface_mut().unwrap();
            for x in 4..=15 {
                lsurf.write_pixel(x, 4, &[0.0, 0.0, 0.0, 1.0]);
                lsurf.write_pixel(x, 15, &[0.0, 0.0, 0.0, 1.0]);
            }
            for y in 4..=15 {
                lsurf.write_pixel(4, y, &[0.0, 0.0, 0.0, 1.0]);
                lsurf.write_pixel(15, y, &[0.0, 0.0, 0.0, 1.0]);
            }
            let v = doc.layer_mut(color_id).unwrap().video.as_mut().unwrap();
            let s0 = Surface::new(photocraft_color::PixelFormat::RGBA8);
            crate::video_cmds::set_frame_surface(v, 0, s0);
            v.exposure[1] = CelId::EMPTY;
            let s2 = Surface::new(photocraft_color::PixelFormat::RGBA8);
            crate::video_cmds::set_frame_surface(v, 2, s2);
            let shared = v.exposure[2];
            v.exposure[3] = shared;
            Ok(())
        })
        .unwrap();

        s.execute("layer.select", json!({"layer": color_id.0})).unwrap();
        let res = s
            .execute(
                "animation.fill.smart",
                json!({
                    "x": 9, "y": 9,
                    "frames": [0, 1, 2],
                    "color": "#ff8010",
                    "lineSource": "allVisible",
                    "gapRadius": 1,
                    "areaScale": 0
                }),
            )
            .unwrap();
        assert_eq!(res["updatedCels"], 3);
        let mut px = [0.0f32; 4];
        let v = s.active().unwrap().doc.layer(color_id).unwrap().video.as_ref().unwrap();
        v.frame(0).unwrap().read_pixel(9, 9, &mut px);
        assert!(px[0] > 0.9 && px[3] > 0.9);
        assert!(!v.cel_at(1).unwrap().is_empty(), "selected empty slot 1 must become a filled cel");
        v.frame(1).unwrap().read_pixel(9, 9, &mut px);
        assert!(px[0] > 0.9 && px[3] > 0.9, "selected empty slot 1 must be painted");
        v.frame(2).unwrap().read_pixel(9, 9, &mut px);
        assert!(px[0] > 0.9 && px[3] > 0.9);
        v.frame(3).unwrap().read_pixel(9, 9, &mut px);
        assert!(px[3] < 0.05, "unselected hold frame 3 must be unlinked and untouched");

        assert!(s.undo());
        let v2 = s.active().unwrap().doc.layer(color_id).unwrap().video.as_ref().unwrap();
        v2.frame(0).unwrap().read_pixel(9, 9, &mut px);
        assert!(px[3] < 0.05);
        assert!(v2.cel_at(1).unwrap().is_empty(), "one undo must restore slot 1 to empty");
        v2.frame(2).unwrap().read_pixel(9, 9, &mut px);
        assert!(px[3] < 0.05);
    }

    #[test]
    fn multi_frame_fill_waypoints_curved_path_respects_behind_in_one_undo() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 64, "height": 64, "background": "transparent"})).unwrap();
        s.execute("timeline.create", json!({"duration": 5, "fps": 12.0})).unwrap();
        let color_id = LayerId(s.execute("layer.new.layer", json!({"name": "Color"})).unwrap()["layer"].as_u64().unwrap());
        let line_id = LayerId(s.execute("layer.new.layer", json!({"name": "Line"})).unwrap()["layer"].as_u64().unwrap());

        let draw_box = |x0: i32, y0: i32| -> Surface {
            let mut surf = Surface::new(photocraft_color::PixelFormat::RGBA8);
            for x in x0..=(x0 + 10) {
                surf.write_pixel(x, y0, &[0.0, 0.0, 0.0, 1.0]);
                surf.write_pixel(x, y0 + 10, &[0.0, 0.0, 0.0, 1.0]);
            }
            for y in y0..=(y0 + 10) {
                surf.write_pixel(x0, y, &[0.0, 0.0, 0.0, 1.0]);
                surf.write_pixel(x0 + 10, y, &[0.0, 0.0, 0.0, 1.0]);
            }
            surf
        };

        // L-shaped path: F0(6,6) -> F1(20,6) -> F2(34,6) -> F3(34,20) -> F4(34,34).
        s.edit("Setup L-Shape Cels", |doc, _| {
            let lv = doc.layer_mut(line_id).unwrap().video.as_mut().unwrap();
            crate::video_cmds::set_frame_surface(lv, 0, draw_box(6, 6));
            crate::video_cmds::set_frame_surface(lv, 1, draw_box(20, 6));
            crate::video_cmds::set_frame_surface(lv, 2, draw_box(34, 6));
            crate::video_cmds::set_frame_surface(lv, 3, draw_box(34, 20));
            crate::video_cmds::set_frame_surface(lv, 4, draw_box(34, 34));

            let cv = doc.layer_mut(color_id).unwrap().video.as_mut().unwrap();
            let mut pre = Surface::new(photocraft_color::PixelFormat::RGBA8);
            pre.write_pixel(38, 10, &[0.1, 0.9, 0.2, 1.0]);
            crate::video_cmds::set_frame_surface(cv, 2, pre);
            Ok(())
        })
        .unwrap();

        s.execute("layer.select", json!({"layer": color_id.0})).unwrap();
        let res = s
            .execute(
                "animation.fill.multiFrame",
                json!({
                    "waypoints": [
                        { "frame": 0, "x": 11.0, "y": 11.0 },
                        { "frame": 2, "x": 39.0, "y": 11.0 },
                        { "frame": 4, "x": 39.0, "y": 39.0 }
                    ],
                    "paintMode": "behind",
                    "color": "#ff3020",
                    "gapRadius": 0,
                    "areaScale": 0
                }),
            )
            .unwrap();
        assert_eq!(res["updated"], 5, "all 5 frames on L-shape waypoints must fill");

        let mut px = [0.0f32; 4];
        let cv = s.active().unwrap().doc.layer(color_id).unwrap().video.as_ref().unwrap();
        cv.frame(1).unwrap().read_pixel(25, 11, &mut px);
        assert!(px[0] > 0.9 && px[3] > 0.9, "F1 interpolated between W1 and W2 must fill");
        cv.frame(2).unwrap().read_pixel(38, 10, &mut px);
        assert!(px[1] > 0.8 && px[0] < 0.2, "Behind mode must preserve pre-painted green pixel on F2");
        cv.frame(2).unwrap().read_pixel(40, 11, &mut px);
        assert!(px[0] > 0.9 && px[3] > 0.9, "Behind mode must fill unpainted interior on F2");
        cv.frame(3).unwrap().read_pixel(39, 25, &mut px);
        assert!(px[0] > 0.9 && px[3] > 0.9, "F3 interpolated between W2 and W3 must fill");
        cv.frame(4).unwrap().read_pixel(39, 39, &mut px);
        assert!(px[0] > 0.9 && px[3] > 0.9, "F4 at W3 must fill");

        assert!(s.undo());
        let cv2 = s.active().unwrap().doc.layer(color_id).unwrap().video.as_ref().unwrap();
        assert!(cv2.cel_at(1).unwrap().is_empty(), "single undo reverts F1");
        assert!(cv2.cel_at(4).unwrap().is_empty(), "single undo reverts F4");
        cv2.frame(2).unwrap().read_pixel(40, 11, &mut px);
        assert!(px[3] < 0.05, "single undo reverts F2 fill while keeping pre-existing stroke");
    }

    #[test]
    fn multi_frame_auto_track_forward_stops_cleanly_at_open_frame_and_undoes() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 64, "height": 32, "background": "transparent"})).unwrap();
        s.execute("timeline.create", json!({"duration": 6, "fps": 12.0})).unwrap();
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

        s.edit("Setup Moving Box and Open Frame 5", |doc, _| {
            let lv = doc.layer_mut(line_id).unwrap().video.as_mut().unwrap();
            for f in 0..5 {
                crate::video_cmds::set_frame_surface(lv, f, draw_box(6 + (f as i32) * 4, 8));
            }
            // Frame 5 left open/empty so autoTrack stops cleanly there.
            Ok(())
        })
        .unwrap();

        s.execute("layer.select", json!({"layer": color_id.0})).unwrap();
        let res = s
            .execute(
                "animation.fill.multiFrame",
                json!({
                    "fromFrame": 0,
                    "x0": 10.0,
                    "y0": 12.0,
                    "autoTrack": "forward",
                    "color": "#20a0ff",
                    "gapRadius": 0,
                    "areaScale": 0
                }),
            )
            .unwrap();
        assert_eq!(res["updated"], 5);
        assert_eq!(res["stoppedAt"], 5);

        let mut px = [0.0f32; 4];
        let cv = s.active().unwrap().doc.layer(color_id).unwrap().video.as_ref().unwrap();
        for f in 0..5 {
            cv.frame(f).unwrap().read_pixel(10 + (f as i32) * 4, 12, &mut px);
            assert!(px[2] > 0.9 && px[3] > 0.9, "autoTrack must fill frame {f}");
        }
        assert!(cv.cel_at(5).unwrap().is_empty(), "open frame 5 must remain untouched");

        assert!(s.undo());
        let cv2 = s.active().unwrap().doc.layer(color_id).unwrap().video.as_ref().unwrap();
        for f in 0..5 {
            assert!(cv2.cel_at(f).unwrap().is_empty(), "single undo must revert frame {f}");
        }
    }

    #[test]
    fn enclose_multi_frame_fills_all_empty_cels_on_new_color_layer_in_one_undo() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 24, "height": 24, "background": "transparent"})).unwrap();
        s.execute("timeline.create", json!({"duration": 4, "fps": 12.0})).unwrap();
        let color_id = LayerId(s.execute("layer.new.layer", json!({"name": "Color"})).unwrap()["layer"].as_u64().unwrap());
        let line_id = LayerId(s.execute("layer.new.staticLayer", json!({"name": "Line"})).unwrap()["layer"].as_u64().unwrap());

        s.edit("Draw Closed Box", |doc, _| {
            let surf = doc.layer_mut(line_id).unwrap().surface_mut().unwrap();
            for x in 6..=16 {
                surf.write_pixel(x, 6, &[0.0, 0.0, 0.0, 1.0]);
                surf.write_pixel(x, 16, &[0.0, 0.0, 0.0, 1.0]);
            }
            for y in 6..=16 {
                surf.write_pixel(6, y, &[0.0, 0.0, 0.0, 1.0]);
                surf.write_pixel(16, y, &[0.0, 0.0, 0.0, 1.0]);
            }
            Ok(())
        })
        .unwrap();

        s.execute("layer.select", json!({"layer": color_id.0})).unwrap();
        let lasso = json!([[3.0, 3.0], [19.0, 3.0], [19.0, 19.0], [3.0, 19.0]]);
        let res = s
            .execute(
                "animation.fill.enclose",
                json!({
                    "points": lasso,
                    "mode": "lineart",
                    "lineSource": "allVisible",
                    "frames": [0, 1, 2],
                    "color": "#ff4080",
                    "gapRadius": 0,
                    "areaScale": 0
                }),
            )
            .unwrap();
        assert_eq!(res["updatedCels"], 3, "all 3 empty frames must receive new cels");

        let mut px = [0.0f32; 4];
        let v = s.active().unwrap().doc.layer(color_id).unwrap().video.as_ref().unwrap();
        for f in 0..3 {
            assert!(!v.cel_at(f).unwrap().is_empty(), "frame {f} must have a new cel");
            v.frame(f).unwrap().read_pixel(11, 11, &mut px);
            assert!(px[0] > 0.9 && px[3] > 0.9, "frame {f} interior must be filled");
        }
        assert!(v.cel_at(3).unwrap().is_empty(), "unselected frame 3 must stay CelId::EMPTY");

        assert!(s.undo());
        let v2 = s.active().unwrap().doc.layer(color_id).unwrap().video.as_ref().unwrap();
        for f in 0..3 {
            assert!(v2.cel_at(f).unwrap().is_empty(), "single undo must restore frame {f} to empty");
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn smart_bucket_and_enclose_lineart_respect_linked_sequence_lineart_on_disk() {
        let dir = std::env::temp_dir().join(format!("photocraft-fill-linked-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // Write a 32x32 PNG containing a closed black box [6..=24] x [6..=24] on transparent background.
        let mut img_doc = Document::new("", photocraft_geom::Size::new(32, 32), photocraft_color::ColorMode::Rgb, photocraft_color::SampleType::U8);
        let mut l = photocraft_doc::Layer::raster("LineImg", photocraft_color::PixelFormat::RGBA8);
        if let Some(surf) = l.surface_mut() {
            for x in 6..=24 {
                surf.write_pixel(x, 6, &[0.0, 0.0, 0.0, 1.0]);
                surf.write_pixel(x, 24, &[0.0, 0.0, 0.0, 1.0]);
            }
            for y in 6..=24 {
                surf.write_pixel(6, y, &[0.0, 0.0, 0.0, 1.0]);
                surf.write_pixel(24, y, &[0.0, 0.0, 0.0, 1.0]);
            }
        }
        img_doc.layers.push(l);
        let png_bytes = photocraft_io::export(&img_doc, "line.png", &Default::default()).unwrap().bytes;
        std::fs::write(dir.join("line_001.png"), png_bytes).unwrap();

        let mut s = Session::new();
        s.execute("file.new", json!({"width": 32, "height": 32, "background": "transparent"})).unwrap();
        s.execute("timeline.create", json!({"duration": 2, "fps": 12.0})).unwrap();
        let color_id = LayerId(s.execute("layer.new.layer", json!({"name": "Color"})).unwrap()["layer"].as_u64().unwrap());
        let line_id = LayerId(s.execute("layer.new.layer", json!({"name": "LineLinked"})).unwrap()["layer"].as_u64().unwrap());

        let seq = photocraft_doc::LinkedSequence {
            base_dir: dir.to_string_lossy().into_owned(),
            files: vec!["line_001.png".into()],
            center_align: false,
            scale: 1.0,
            transform: photocraft_doc::LinkedSequence::IDENTITY_TRANSFORM,
        };
        s.edit("Attach Linked Lineart", |doc, _| {
            let fmt = doc.pixel_format();
            let v = doc.layer_mut(line_id).unwrap().video.as_mut().unwrap();
            let mut cel = Cel::blank(fmt);
            cel.linked_index = Some(0);
            let cid = v.push_cel(cel);
            v.exposure[0] = cid;
            v.exposure[1] = cid;
            v.linked = Some(std::sync::Arc::new(seq));
            Ok(())
        })
        .unwrap();

        s.execute("layer.select", json!({"layer": color_id.0})).unwrap();
        let smart_res = s
            .execute(
                "animation.fill.smart",
                json!({
                    "x": 15, "y": 15, "frame": 0,
                    "color": "#ff3040", "lineSource": "auto", "gapRadius": 0, "areaScale": 0
                }),
            )
            .unwrap();
        assert_eq!(smart_res["touchedBorder"], false, "linked lineart must block leak");
        assert!(smart_res["filled"].as_u64().unwrap() > 100);

        let lasso = json!([[3.0, 3.0], [27.0, 3.0], [27.0, 27.0], [3.0, 27.0]]);
        let enc_res = s
            .execute(
                "animation.fill.enclose",
                json!({
                    "points": lasso, "mode": "lineart", "lineSource": "auto",
                    "frame": 1, "color": "#2090ff", "gapRadius": 0, "areaScale": 0
                }),
            )
            .unwrap();
        assert!(enc_res["filled"].as_u64().unwrap() > 100);

        let mut px = [0.0f32; 4];
        let cv = s.active().unwrap().doc.layer(color_id).unwrap().video.as_ref().unwrap();
        cv.frame(0).unwrap().read_pixel(15, 15, &mut px);
        assert!(px[0] > 0.9 && px[3] > 0.9, "smart bucket interior must be filled");
        cv.frame(0).unwrap().read_pixel(2, 2, &mut px);
        assert!(px[3] < 0.05, "smart bucket must not leak outside linked box");
        cv.frame(1).unwrap().read_pixel(15, 15, &mut px);
        assert!(px[2] > 0.9 && px[3] > 0.9, "enclose lineart interior must be filled");
        cv.frame(1).unwrap().read_pixel(2, 2, &mut px);
        assert!(px[3] < 0.05, "enclose lineart must not leak outside linked box");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn multi_frame_three_waypoints_large_mid_jump_and_external_hold_isolated() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 64, "height": 64, "background": "transparent"})).unwrap();
        s.execute("timeline.create", json!({"duration": 4, "fps": 12.0})).unwrap();
        let color_id = LayerId(s.execute("layer.new.layer", json!({"name": "Color"})).unwrap()["layer"].as_u64().unwrap());
        let line_id = LayerId(s.execute("layer.new.layer", json!({"name": "Line"})).unwrap()["layer"].as_u64().unwrap());

        let draw_box = |x0: i32, y0: i32, size: i32| -> Surface {
            let mut surf = Surface::new(photocraft_color::PixelFormat::RGBA8);
            for x in x0..=(x0 + size) {
                surf.write_pixel(x, y0, &[0.0, 0.0, 0.0, 1.0]);
                surf.write_pixel(x, y0 + size, &[0.0, 0.0, 0.0, 1.0]);
            }
            for y in y0..=(y0 + size) {
                surf.write_pixel(x0, y, &[0.0, 0.0, 0.0, 1.0]);
                surf.write_pixel(x0 + size, y, &[0.0, 0.0, 0.0, 1.0]);
            }
            surf
        };

        s.edit("Setup 3-Waypoint Jump and External Hold", |doc, _| {
            let lv = doc.layer_mut(line_id).unwrap().video.as_mut().unwrap();
            crate::video_cmds::set_frame_surface(lv, 0, draw_box(4, 4, 8));
            // Large mid-frame jump in position & size so only exact waypoint re-anchoring matches cleanly.
            crate::video_cmds::set_frame_surface(lv, 1, draw_box(42, 42, 16));
            crate::video_cmds::set_frame_surface(lv, 2, draw_box(4, 44, 8));
            crate::video_cmds::set_frame_surface(lv, 3, draw_box(4, 44, 8));

            let cv = doc.layer_mut(color_id).unwrap().video.as_mut().unwrap();
            let mut held = Surface::new(photocraft_color::PixelFormat::RGBA8);
            held.write_pixel(1, 1, &[0.1, 0.9, 0.2, 1.0]);
            crate::video_cmds::set_frame_surface(cv, 2, held);
            let shared = cv.exposure[2];
            cv.exposure[3] = shared;
            Ok(())
        })
        .unwrap();

        s.execute("layer.select", json!({"layer": color_id.0})).unwrap();
        let res = s
            .execute(
                "animation.fill.multiFrame",
                json!({
                    "waypoints": [
                        { "frame": 0, "x": 8.0, "y": 8.0 },
                        { "frame": 1, "x": 50.0, "y": 50.0 },
                        { "frame": 2, "x": 8.0, "y": 48.0 }
                    ],
                    "color": "#ff3020",
                    "gapRadius": 0,
                    "areaScale": 0
                }),
            )
            .unwrap();
        assert_eq!(res["updated"], 3);
        assert_eq!(res["unmatched"], 0);

        let mut px = [0.0f32; 4];
        let cv = s.active().unwrap().doc.layer(color_id).unwrap().video.as_ref().unwrap();
        cv.frame(0).unwrap().read_pixel(8, 8, &mut px);
        assert!(px[0] > 0.9 && px[3] > 0.9, "F0 must be filled");
        cv.frame(1).unwrap().read_pixel(50, 50, &mut px);
        assert!(px[0] > 0.9 && px[3] > 0.9, "middle waypoint F1 must re-anchor and fill despite large jump");
        cv.frame(2).unwrap().read_pixel(8, 48, &mut px);
        assert!(px[0] > 0.9 && px[3] > 0.9, "F2 must be filled");
        cv.frame(3).unwrap().read_pixel(8, 48, &mut px);
        assert!(px[3] < 0.05, "held frame 3 outside range must be unlinked and untouched");
        cv.frame(3).unwrap().read_pixel(1, 1, &mut px);
        assert!(px[1] > 0.8 && px[3] > 0.9, "held frame 3 must retain its original pixel");

        assert!(s.undo());
        let cv2 = s.active().unwrap().doc.layer(color_id).unwrap().video.as_ref().unwrap();
        assert!(cv2.cel_at(0).unwrap().is_empty());
        assert!(cv2.cel_at(1).unwrap().is_empty());
        cv2.frame(2).unwrap().read_pixel(8, 48, &mut px);
        assert!(px[3] < 0.05, "single undo reverts F2 fill");
    }
}
