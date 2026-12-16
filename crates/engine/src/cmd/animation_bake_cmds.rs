//! 2D animation cycle C commands: baking visible layers into frames or new animation layers,
//! safe animated/static layer toggling, and direct shape/path rasterization onto raster cels.

use std::borrow::Cow;
use std::collections::hash_map::DefaultHasher;
use std::collections::{BTreeSet, HashMap};
use std::hash::{Hash, Hasher};

use photocraft_algo::selection as sel;
use photocraft_color::{BlendMode, PixelFormat};
use photocraft_doc::{Cel, CelId, Document, Layer, LayerAnimFx, LayerContent, LayerId, VideoData};
use photocraft_geom::Rect;
use photocraft_raster::Surface;
use rayon::prelude::*;
use serde_json::{Value, json};

use crate::commands::CommandSpec;
use crate::{EngineError, Result, Session};

fn bad(cmd: &str, msg: impl Into<String>) -> EngineError {
    EngineError::BadParams { cmd: cmd.into(), msg: msg.into() }
}

fn object(p: &Value, cmd: &str) -> Result<()> {
    match p {
        Value::Object(_) | Value::Null => Ok(()),
        _ => Err(bad(cmd, "expected a JSON object")),
    }
}

fn bool_param(cmd: &str, p: &Value, key: &str, default: bool) -> Result<bool> {
    match p.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(b)) => Ok(*b),
        Some(v) => Err(bad(cmd, format!("`{key}` must be true or false, got {v}"))),
    }
}

fn with_alpha(doc: &Document) -> PixelFormat {
    let f = doc.pixel_format();
    PixelFormat::new(f.mode, f.sample, true)
}

fn select_only(s: &mut Session, id: LayerId) {
    if let Some(st) = s.active_mut() {
        st.selected_layers = vec![id];
        st.active_layer = Some(id);
        st.layer_anchor = Some(id);
        crate::fix_selection(st);
    }
}

fn has_video(s: &Session) -> std::result::Result<(), String> {
    match s.active() {
        Some(st) => match st.active_layer.and_then(|id| st.doc.layer(id)) {
            Some(l) if l.video.is_some() => Ok(()),
            _ => Err("select an animation layer first, or use Layer from Visible".into()),
        },
        None => Err("no document".into()),
    }
}

fn has_timeline(s: &Session) -> std::result::Result<(), String> {
    match s.active() {
        Some(st) if st.doc.timeline.is_some() => Ok(()),
        Some(_) => Err("no timeline (create one first)".into()),
        None => Err("no document".into()),
    }
}

fn can_toggle_kind(s: &Session) -> std::result::Result<(), String> {
    let st = s.active().ok_or("no document")?;
    if st.doc.timeline.is_none() {
        return Err("no timeline (create one first)".into());
    }
    let id = st.active_layer.ok_or("no active layer")?;
    let l = st.doc.layer(id).ok_or("no active layer")?;
    if matches!(l.content, LayerContent::Raster(_)) && l.frame.is_none() {
        Ok(())
    } else {
        Err("only raster layers can switch between animated and static".into())
    }
}

fn can_rasterize_shape(s: &Session) -> std::result::Result<(), String> {
    let st = s.active().ok_or("no document")?;
    let id = st.active_layer.ok_or("no active layer")?;
    let l = st.doc.layer(id).ok_or("no active layer")?;
    if matches!(l.content, LayerContent::Raster(_)) {
        Ok(())
    } else {
        Err("select a raster or animation layer".into())
    }
}

/// Whether `layer` at `path` should be included when baking visible layers.
///
/// Kept separate so future cycles (e.g. `LayerRole::Reference` in Cycle G) can be excluded in
/// one place without duplicating compositing logic.
pub(crate) fn is_included_in_bake(doc: &Document, path: &[usize], layer: &Layer, exclude_target: Option<LayerId>) -> bool {
    if layer.is_group() || exclude_target == Some(layer.id) {
        return false;
    }
    (1..=path.len()).all(|n| doc.layer_at(&path[..n]).is_some_and(|a| a.visible))
}

/// Clone `doc` with any excluded or non-included layers hidden, returning `(bake_doc, source_ids)`.
fn prepare_bake_doc(doc: &Document, exclude_target: Option<LayerId>, animation_only: bool) -> Result<(Document, Vec<LayerId>)> {
    let has_any_anim = animation_only && doc.walk().into_iter().any(|(_, _, l)| !l.is_group() && l.video.is_some());
    let mut source_ids = Vec::new();
    let mut hide_in_tmp = Vec::new();
    for (path, _, layer) in doc.walk() {
        if layer.is_group() {
            continue;
        }
        let excluded_by_anim_only = animation_only && (doc.is_background(layer.id) || (has_any_anim && layer.video.is_none()));
        if !excluded_by_anim_only && is_included_in_bake(doc, &path, layer, exclude_target) {
            source_ids.push(layer.id);
        } else if layer.visible {
            hide_in_tmp.push(layer.id);
        }
    }
    if source_ids.is_empty() {
        return Err(EngineError::Other("there are no visible source layers to record".into()));
    }
    let mut tmp = doc.clone();
    for id in hide_in_tmp {
        if let Some(l) = tmp.layer_mut(id) {
            l.visible = false;
        }
    }
    Ok((tmp, source_ids))
}

/// Distinct non-empty drawings actually referenced by `v`'s exposure.
pub fn drawn_cel_ids(v: &VideoData) -> BTreeSet<CelId> {
    v.exposure
        .iter()
        .copied()
        .filter(|id| !id.is_empty() && v.cel(*id).is_some_and(|c| !c.is_blank()))
        .collect()
}

fn cel_bake(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "animation.cel.bake";
    object(p, CMD)?;
    let hide_sources = bool_param(CMD, p, "hideSources", false)?;
    let animation_only = bool_param(CMD, p, "animationOnly", false)?;
    let (id, frame, cel) = s.edit("Record Visible into Frame", |doc, active| {
        crate::video_cmds::store(doc);
        let id = active.ok_or(EngineError::NoDocument)?;
        let locks = doc.effective_locks(id);
        let target = doc.layer(id).ok_or(EngineError::NoLayer(id))?;
        if target.video.is_none() {
            return Err(bad(CMD, "select an animation layer first, or use Layer from Visible"));
        }
        if locks.all || locks.pixels {
            return Err(EngineError::Other(format!("Could not complete your request because the layer \"{}\" is locked", target.name)));
        }
        let (tmp, source_ids) = prepare_bake_doc(doc, Some(id), animation_only)?;
        let fmt = with_alpha(doc);
        let surf = photocraft_compose::flatten_to_surface(&tmp, fmt, None);
        let cur = doc.timeline.as_ref().map_or(0, |t| t.current);
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        let v = layer.video.as_mut().ok_or_else(|| bad(CMD, "select an animation layer first, or use Layer from Visible"))?;
        if v.is_empty() {
            return Err(bad(CMD, "the animation layer has no frames"));
        }
        let frame = cur.min(v.len() - 1);
        crate::video_cmds::set_frame_surface(v, frame, surf);
        let cel = v.cel_at(frame).unwrap_or(CelId::EMPTY);
        if hide_sources {
            for src_id in source_ids {
                if let Some(sl) = doc.layer_mut(src_id) {
                    sl.visible = false;
                }
            }
        }
        crate::video_cmds::sync(doc);
        Ok((id, frame, cel))
    })?;
    Ok(json!({ "layer": id.0, "frame": frame, "cel": cel.0 }))
}

fn layer_from_visible(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "animation.layer.fromVisible";
    object(p, CMD)?;
    let hide_sources = bool_param(CMD, p, "hideSources", false)?;
    let animation_only = bool_param(CMD, p, "animationOnly", false)?;
    let name = match p.get("name") {
        None | Some(Value::Null) => None,
        Some(Value::String(n)) => Some(n.clone()),
        Some(v) => return Err(bad(CMD, format!("`name` must be a string, got {v}"))),
    };
    let (id, frame) = s.edit("Layer from Visible", |doc, active| {
        crate::video_cmds::store(doc);
        let (frames, playhead, fps) = {
            let t = doc.timeline.as_ref().ok_or_else(|| bad(CMD, "no timeline (create one first)"))?;
            let frames = t.duration.clamp(1, photocraft_doc::video::MAX_FRAMES);
            (frames, t.current.min(frames - 1), t.fps)
        };
        let (tmp, source_ids) = prepare_bake_doc(doc, None, animation_only)?;
        let fmt = with_alpha(doc);
        let surf = photocraft_compose::flatten_to_surface(&tmp, fmt, None);
        let mut exposure = vec![CelId::EMPTY; frames];
        let mut cels = vec![Cel::blank(fmt)];
        if !surf.content_bounds().is_empty() {
            exposure[playhead] = CelId(1);
            cels.push(Cel::from_surface(surf));
        }
        let layer_name = name.clone().unwrap_or_else(|| doc.next_layer_name("Layer"));
        let mut layer = Layer::raster(layer_name, fmt);
        layer.video = Some(VideoData::from_cels(cels, exposure, fps));
        let id = crate::layer_place::insert_new(doc, *active, layer, crate::layer_place::Place::Above);
        if hide_sources {
            for src_id in source_ids {
                if let Some(sl) = doc.layer_mut(src_id) {
                    sl.visible = false;
                }
            }
        }
        *active = Some(id);
        crate::video_cmds::sync(doc);
        Ok((id, playhead))
    })?;
    select_only(s, id);
    Ok(json!({ "layer": id.0, "frame": frame }))
}

fn toggle_kind(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "animation.layer.toggleKind";
    object(p, CMD)?;
    let target_id = crate::commands::layer_param(s, p)?;
    let label = {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        let l = st.doc.layer(target_id).ok_or(EngineError::NoLayer(target_id))?;
        match &l.video {
            None => "Convert to Animation Layer",
            Some(v) if drawn_cel_ids(v).len() > 1 => "Extract Static Layer",
            Some(_) => "Convert to Static Layer",
        }
    };
    let (result_id, kind, extracted, source_layer) = s.edit(label, |doc, active| {
        crate::video_cmds::store(doc);
        let (frames, playhead, cur_raw, fps) = {
            let t = doc.timeline.as_ref().ok_or_else(|| bad(CMD, "no timeline (create one first)"))?;
            let frames = t.duration.clamp(1, photocraft_doc::video::MAX_FRAMES);
            (frames, t.current.min(frames - 1), t.current, t.fps)
        };
        let locks = doc.effective_locks(target_id);
        let is_bg = doc.is_background(target_id);
        let fmt = doc.pixel_format();
        let l = doc.layer(target_id).ok_or(EngineError::NoLayer(target_id))?;
        if !matches!(l.content, LayerContent::Raster(_)) || l.frame.is_some() {
            return Err(bad(CMD, "only raster layers can switch between animated and static"));
        }
        match &l.video {
            None => {
                if locks.all || locks.pixels {
                    return Err(EngineError::Other(format!("Could not complete your request because the layer \"{}\" is locked", l.name)));
                }
                let surface = l.surface().cloned().unwrap_or_else(|| Surface::new(fmt));
                let mut exposure = vec![CelId::EMPTY; frames];
                let mut cels = vec![Cel::blank(fmt)];
                if !surface.content_bounds().is_empty() {
                    exposure[playhead] = CelId(1);
                    cels.push(Cel::from_surface(surface));
                }
                let layer = doc.layer_mut(target_id).ok_or(EngineError::NoLayer(target_id))?;
                if is_bg {
                    layer.locks.transparency = false;
                    layer.locks.position = false;
                }
                layer.video = Some(VideoData::from_cels(cels, exposure, fps));
                crate::video_cmds::sync(doc);
                Ok((target_id, "animated", false, None))
            }
            Some(v) => {
                let drawn = drawn_cel_ids(v);
                if drawn.len() <= 1 {
                    if locks.all || locks.pixels {
                        return Err(EngineError::Other(format!("Could not complete your request because the layer \"{}\" is locked", l.name)));
                    }
                    let preserved = drawn
                        .iter()
                        .next()
                        .and_then(|id| v.cel(*id))
                        .map(|c| c.surface.clone())
                        .unwrap_or_else(|| Surface::new(fmt));
                    let layer = doc.layer_mut(target_id).ok_or(EngineError::NoLayer(target_id))?;
                    layer.content = LayerContent::Raster(preserved);
                    layer.video = None;
                    crate::video_cmds::sync(doc);
                    Ok((target_id, "static", false, None))
                } else {
                    let frame_idx = cur_raw.min(v.len().saturating_sub(1));
                    let surf = v.frame(frame_idx).cloned().unwrap_or_else(|| Surface::new(fmt));
                    let frame_num = cur_raw.saturating_add(1);
                    let static_layer = Layer::new(format!("{} (Frame {frame_num})", l.name), LayerContent::Raster(surf));
                    let new_id = crate::layer_place::insert_new(doc, Some(target_id), static_layer, crate::layer_place::Place::Above);
                    *active = Some(new_id);
                    crate::video_cmds::sync(doc);
                    Ok((new_id, "static", true, Some(target_id)))
                }
            }
        }
    })?;
    if extracted {
        select_only(s, result_id);
    }
    let mut out = json!({ "layer": result_id.0, "kind": kind, "extracted": extracted });
    if let (Some(src), Some(obj)) = (source_layer, out.as_object_mut()) {
        obj.insert("sourceLayer".into(), json!(src.0));
    }
    Ok(out)
}

fn composite_surface_over(dst: &mut Surface, src: &Surface, area: Rect, selection: Option<&Surface>, lock_alpha: bool) {
    let dst_fmt = dst.format();
    let src_fmt = src.format();
    let dst_ch = dst_fmt.channels();
    let src_ch = src_fmt.channels();
    if dst_ch == 0 || src_ch == 0 || area.is_empty() {
        return;
    }
    let src_vals = src.read_region(area);
    let mut dst_vals = dst.read_region(area);
    let sel_mask = selection.map(|s| sel::mask_from_surface(Some(s), area));
    for (idx, (dpx, spx)) in dst_vals.chunks_exact_mut(dst_ch).zip(src_vals.chunks_exact(src_ch)).enumerate() {
        let mut s_rgba = photocraft_raster::to_rgba(&src_fmt, spx);
        if let Some(m) = sel_mask.as_ref().and_then(|v| v.get(idx)) {
            s_rgba[3] *= *m;
        }
        if s_rgba[3] <= 0.0 {
            continue;
        }
        let d_rgba = photocraft_raster::to_rgba(&dst_fmt, dpx);
        if lock_alpha && d_rgba[3] <= 0.0 {
            continue;
        }
        let mut out = photocraft_compose::psblend::composite(BlendMode::Normal, d_rgba, s_rgba, 1.0);
        if lock_alpha {
            out[3] = d_rgba[3];
        }
        photocraft_raster::from_rgba_into(&dst_fmt, out, dpx);
    }
    dst.write_region(area, &dst_vals);
    dst.prune();
}

fn shape_rasterize(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "animation.shape.rasterize";
    object(p, CMD)?;
    let id = crate::commands::layer_param(s, p)?;
    let (sh, label) = crate::vector_cmds::build_shape_layer(s, CMD, p, "Draw Shape Pixels")?;
    let area = s.edit(label, |doc, _| {
        let locks = doc.effective_locks(id);
        let bounds = doc.bounds();
        let selection = doc.selection.clone();
        let l = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        if locks.all || locks.pixels {
            return Err(EngineError::Other(format!("Could not complete your request because the layer \"{}\" is locked", l.name)));
        }
        let target_fmt = l.surface().map(Surface::format).ok_or_else(|| bad(CMD, "select a raster or animation layer"))?;
        let render_fmt = PixelFormat::new(target_fmt.mode, target_fmt.sample, true);
        let rendered = photocraft_vector::render_shape(&sh, render_fmt, bounds);
        let area = rendered.content_bounds().intersect(&bounds);
        if area.is_empty() {
            return Ok(Rect::EMPTY);
        }
        let surf = l.surface_mut().ok_or_else(|| bad(CMD, "select a raster or animation layer"))?;
        composite_surface_over(surf, &rendered, area, selection.as_ref(), locks.transparency);
        Ok(area)
    })?;
    Ok(json!({ "layer": id.0, "bounds": [area.x0, area.y0, area.width(), area.height()] }))
}

#[derive(Hash, PartialEq, Eq)]
enum MergeSlotKey {
    Hidden,
    Static(u64),
    Cel(CelId, u32, u8, u64),
    OrigFrame(usize, u32, u8, u64),
}

struct PreparedMergeInputs {
    ordered_ids: Vec<LayerId>,
    ancestor_visible: Vec<bool>,
    rel_ancestors: Vec<Vec<LayerId>>,
    shared_ancestors_have_motion: bool,
    out_len: usize,
    target_frames: Vec<usize>,
    fps: f32,
    top_id: LayerId,
    merged_name: String,
    fmt: PixelFormat,
}

fn parse_merge_layer_ids(s: &Session, p: &Value, cmd: &str) -> Result<Vec<LayerId>> {
    let ids = if let Some(arr) = p.get("layers").filter(|v| !v.is_null()) {
        let items = arr.as_array().ok_or_else(|| bad(cmd, "`layers` must be an array of layer ids"))?;
        let mut out = Vec::with_capacity(items.len());
        for v in items {
            let id = v.as_u64().map(LayerId).ok_or_else(|| bad(cmd, format!("invalid layer id {v}")))?;
            if !out.contains(&id) {
                out.push(id);
            }
        }
        out
    } else {
        s.active().ok_or(EngineError::NoDocument)?.selected_layers()
    };
    if ids.len() < 2 {
        return Err(bad(cmd, "select 2 or more layers to merge"));
    }
    Ok(ids)
}

fn parse_merge_frames_filter(p: &Value, cmd: &str) -> Result<Option<Vec<usize>>> {
    let Some(arr) = p.get("frames").filter(|v| !v.is_null()) else { return Ok(None) };
    let items = arr.as_array().ok_or_else(|| bad(cmd, "`frames` must be an array of frame numbers"))?;
    if items.is_empty() || items.len() > photocraft_doc::video::MAX_FRAMES {
        return Err(bad(cmd, format!("`frames` must contain 1..={} frame indices", photocraft_doc::video::MAX_FRAMES)));
    }
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let f = item
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n < photocraft_doc::video::MAX_FRAMES)
            .ok_or_else(|| bad(cmd, format!("invalid frame index {item}")))?;
        out.push(f);
    }
    out.sort_unstable();
    out.dedup();
    Ok(Some(out))
}

fn prepare_merge_inputs(doc: &Document, layer_ids: &[LayerId], frames_filter: Option<Vec<usize>>, name: Option<String>, cmd: &str) -> Result<PreparedMergeInputs> {
    let wanted: BTreeSet<LayerId> = layer_ids.iter().copied().collect();
    let mut ordered_ids = Vec::new();
    let mut ancestor_visible = Vec::new();
    let mut all_ancestors: Vec<Vec<LayerId>> = Vec::new();
    for (path, _, layer) in doc.walk() {
        if !wanted.contains(&layer.id) {
            continue;
        }
        if layer.is_group() {
            return Err(bad(cmd, format!("cannot merge folder layer \"{}\" with Merge Animation Layers", layer.name)));
        }
        let locks = doc.effective_locks(layer.id);
        if locks.all || locks.pixels || locks.position {
            return Err(EngineError::Other(format!("Cannot merge animation layers: layer \"{}\" is locked", layer.name)));
        }
        let anc_vis = (1..path.len()).all(|n| doc.layer_at(&path[..n]).is_some_and(|a| a.visible));
        let ancs: Vec<LayerId> = (1..path.len()).filter_map(|n| doc.layer_at(&path[..n]).map(|a| a.id)).collect();
        ordered_ids.push(layer.id);
        ancestor_visible.push(anc_vis);
        all_ancestors.push(ancs);
    }
    if ordered_ids.len() < 2 {
        return Err(bad(cmd, "select 2 or more valid layers to merge"));
    }
    let top_id = *ordered_ids.last().ok_or_else(|| bad(cmd, "no top layer"))?;
    let top_ancestors: BTreeSet<LayerId> = doc
        .path_of(top_id)
        .map(|p| (1..p.len()).filter_map(|n| doc.layer_at(&p[..n]).map(|a| a.id)).collect())
        .unwrap_or_default();
    let shared_ancestors_have_motion = top_ancestors
        .iter()
        .filter_map(|&aid| doc.layer(aid))
        .any(Layer::has_active_anim_motion);
    let rel_ancestors: Vec<Vec<LayerId>> =
        all_ancestors.into_iter().map(|ancs| ancs.into_iter().filter(|id| !top_ancestors.contains(id)).collect()).collect();
    let top_layer = doc.layer(top_id).ok_or(EngineError::NoLayer(top_id))?;
    let out_len = ordered_ids
        .iter()
        .filter_map(|&id| doc.layer(id).and_then(|l| l.video.as_ref()).map(VideoData::len))
        .max()
        .unwrap_or_else(|| doc.timeline.as_ref().map_or(1, |t| t.duration))
        .clamp(1, photocraft_doc::video::MAX_FRAMES);
    let target_frames = match frames_filter {
        Some(fs) => {
            for &f in &fs {
                if f >= out_len {
                    return Err(bad(cmd, format!("frame {f} is outside the merged {out_len} frames")));
                }
            }
            fs
        }
        None => (0..out_len).collect(),
    };
    let fps = doc.timeline.as_ref().map_or(12.0, |t| t.fps);
    let merged_name = name.unwrap_or_else(|| format!("{} (Merged)", top_layer.name));
    Ok(PreparedMergeInputs {
        ordered_ids,
        ancestor_visible,
        rel_ancestors,
        shared_ancestors_have_motion,
        out_len,
        target_frames,
        fps,
        top_id,
        merged_name,
        fmt: with_alpha(doc),
    })
}

#[inline]
fn canon_f32_bits(v: f32) -> u32 {
    if v.is_nan() || v == 0.0 { 0.0f32.to_bits() } else { v.to_bits() }
}

fn hash_layer_anim_fx_at(
    fx: &LayerAnimFx,
    motion: Option<&photocraft_doc::LayerMotion>,
    frame: usize,
    fps: f32,
    scene_duration: usize,
    h: &mut DefaultHasher,
) {
    let eff_fx: Cow<'_, LayerAnimFx> = if let Some(m) = motion.filter(|m| m.enabled && m.has_fx_keys()) {
        Cow::Owned(m.eval_fx_at(fx, frame))
    } else {
        Cow::Borrowed(fx)
    };
    let (phase, env) = eff_fx.timing.eval_time_and_envelope(frame, fps, scene_duration);
    canon_f32_bits(phase).hash(h);
    canon_f32_bits(env).hash(h);
    eff_fx.hash_scalars_into(h);
}

fn layer_merge_anim_fp(doc: &Document, layer: &Layer, rel_ancestors: &[LayerId], frame: usize) -> u64 {
    let props = doc.props_at(layer, frame);
    let layer_has_motion = layer.has_active_anim_motion();
    let layer_has_fx = layer.anim_fx.as_deref().is_some_and(|fx| fx.has_any_effect() && (fx.enabled || props.fx_enabled));
    let layer_has_puppet = layer.has_active_anim_puppet();
    let anc_has_anim = rel_ancestors
        .iter()
        .filter_map(|&id| doc.layer(id))
        .any(|a| a.has_active_anim_motion() || a.has_active_anim_fx());
    if !layer_has_motion && !layer_has_fx && !layer_has_puppet && !anc_has_anim {
        return 0;
    }
    let mut h = DefaultHasher::new();
    let (fps, scene_duration) = doc.timeline.as_ref().map_or((24.0, 24), |t| (t.fps, t.duration.max(1)));
    if let Some(m) = layer.anim_motion.as_deref().filter(|m| m.is_active()) {
        true.hash(&mut h);
        m.hash_at(frame, layer.z_depth, &mut h);
    } else {
        false.hash(&mut h);
    }
    if let Some(p) = layer.anim_puppet.as_deref().filter(|p| p.is_active()) {
        true.hash(&mut h);
        p.hash_at(frame, &mut h);
    } else {
        false.hash(&mut h);
    }
    for &aid in rel_ancestors {
        if let Some(anc) = doc.layer(aid) {
            aid.hash(&mut h);
            canon_f32_bits(anc.opacity).hash(&mut h);
            if let Some(m) = anc.anim_motion.as_deref().filter(|m| m.is_active()) {
                true.hash(&mut h);
                m.hash_at(frame, anc.z_depth, &mut h);
            } else {
                false.hash(&mut h);
            }
            if anc.has_active_anim_fx()
                && let Some(fx) = anc.anim_fx.as_deref()
            {
                true.hash(&mut h);
                hash_layer_anim_fx_at(fx, anc.anim_motion.as_deref(), frame, fps, scene_duration, &mut h);
            } else {
                false.hash(&mut h);
            }
        }
    }
    props.fx_enabled.hash(&mut h);
    if props.fx_enabled
        && let Some(fx) = layer.anim_fx.as_deref()
        && fx.has_any_effect()
    {
        hash_layer_anim_fx_at(fx, layer.anim_motion.as_deref(), frame, fps, scene_duration, &mut h);
    }
    let fp = h.finish();
    if fp == 0 { 1 } else { fp }
}

fn build_slot_keys(doc: &Document, layers: &[&Layer], ancestor_visible: &[bool], rel_ancestors: &[Vec<LayerId>], frame: usize) -> Option<Vec<MergeSlotKey>> {
    let mut keys = Vec::with_capacity(layers.len());
    let mut any_visible = false;
    for (i, &layer) in layers.iter().enumerate() {
        let props = doc.props_at(layer, frame);
        if !ancestor_visible[i] || !props.visible {
            keys.push(MergeSlotKey::Hidden);
            continue;
        }
        let op = props.opacity.to_bits();
        let bl = props.blend as u8;
        let fp = layer_merge_anim_fp(doc, layer, &rel_ancestors[i], frame);
        match &layer.video {
            Some(v) => {
                if frame >= v.len() {
                    keys.push(MergeSlotKey::Hidden);
                } else if !v.show_altered && v.original_frames.is_some() {
                    any_visible = true;
                    keys.push(MergeSlotKey::OrigFrame(frame, op, bl, fp));
                } else {
                    let cid = v.cel_at(frame).unwrap_or(CelId::EMPTY);
                    if cid.is_empty() {
                        keys.push(MergeSlotKey::Hidden);
                    } else {
                        any_visible = true;
                        keys.push(MergeSlotKey::Cel(cid, op, bl, fp));
                    }
                }
            }
            None => {
                any_visible = true;
                keys.push(MergeSlotKey::Static(fp));
            }
        }
    }
    any_visible.then_some(keys)
}

const MAX_UNCROPPED_BAKE_PIXELS: u64 = 67_108_864;

fn anim_fx_disp_margin(layer: &Layer, frame: usize) -> i32 {
    let Some(fx) = layer.anim_fx.as_deref() else { return 0 };
    let eff: Cow<'_, LayerAnimFx> = if let Some(m) = layer.anim_motion.as_deref().filter(|m| m.enabled && m.has_fx_keys()) {
        Cow::Owned(m.eval_fx_at(fx, frame))
    } else {
        Cow::Borrowed(fx)
    };
    if !eff.is_active() {
        return 0;
    }
    let finite_clamp = |v: f32, d: f32, lo: f32, hi: f32| if v.is_finite() { v.clamp(lo, hi) } else { d };
    let max_amp = photocraft_doc::anim_fx::MAX_ANIM_FX_AMPLITUDE_PX;
    let wave_amp = if eff.wave.enabled { finite_clamp(eff.wave.amplitude_px, 10.0, 0.0, max_amp) } else { 0.0 };
    let sway_bias = if eff.wave.enabled { finite_clamp(eff.wave.sway_bias, 0.0, -1.0, 1.0) } else { 0.0 };
    let turb = if eff.turbulence.enabled { finite_clamp(eff.turbulence.strength_px, 8.0, 0.0, max_amp) } else { 0.0 };
    (wave_amp * (1.0 + sway_bias.abs()) + turb).ceil() as i32 + 2
}

fn anim_puppet_disp_margin(layer: &Layer, base: Rect, frame: usize) -> i32 {
    let Some(p) = layer.anim_puppet.as_deref().filter(|p| p.is_active() && !p.is_identity_at(frame)) else {
        return 0;
    };
    let (max_disp, may_rotate) = p.max_pin_displacement_at(frame);
    let diag = if may_rotate { f64::from(base.width()).hypot(f64::from(base.height())) } else { 0.0 };
    let exp = if p.expansion.is_finite() {
        f64::from(p.expansion.max(0.0))
    } else {
        f64::from(photocraft_doc::puppet::DEFAULT_PUPPET_EXPANSION_PX)
    };
    (max_disp + exp + diag).ceil().clamp(0.0, 32_768.0) as i32 + 4
}

fn accumulate_uncropped_layer_bounds(tmp: &Document, layers: &[Layer], canvas: Rect, frame: usize, depth: usize, acc: &mut Rect) {
    if depth > photocraft_doc::MAX_GROUP_DEPTH {
        return;
    }
    for l in layers {
        if !l.visible {
            continue;
        }
        let eff_margin = if photocraft_compose::effects::has_effects(l) { photocraft_compose::effects::margin(l) } else { 0 };
        let fx_margin = anim_fx_disp_margin(l, frame);
        let own = photocraft_compose::layer_bounds(l, canvas);
        if !own.is_empty() {
            let puppet_margin = anim_puppet_disp_margin(l, own, frame);
            let expanded = own.inflate(eff_margin.saturating_add(fx_margin).saturating_add(puppet_margin));
            *acc = acc.union(&expanded);
            let world = photocraft_compose::layer_world_affine(tmp, l.id, frame);
            let mapped = photocraft_compose::transform_rect_bounds(expanded, &world);
            if !mapped.is_empty() {
                *acc = acc.union(&mapped);
            }
        }
        if let LayerContent::Group(g) = &l.content {
            accumulate_uncropped_layer_bounds(tmp, &g.children, canvas, frame, depth + 1, acc);
        }
    }
}

fn uncropped_render_rect(tmp: &Document, frame: usize) -> Rect {
    let canvas = tmp.bounds();
    let mut rect = canvas;
    accumulate_uncropped_layer_bounds(tmp, &tmp.layers, canvas, frame, 0, &mut rect);
    if u64::from(rect.width()).saturating_mul(u64::from(rect.height())) > MAX_UNCROPPED_BAKE_PIXELS {
        canvas
    } else {
        rect
    }
}

fn wrap_with_relative_ancestors(doc: &Document, mut layer_mut: Layer, rel_ancestors: &[LayerId]) -> Layer {
    let canvas = doc.bounds();
    for &aid in rel_ancestors.iter().rev() {
        let Some(anc) = doc.layer(aid) else { continue };
        if !anc.has_active_anim_motion() && !anc.has_active_anim_fx() && anc.opacity >= 1.0 {
            continue;
        }
        let mut shell = Layer::group(anc.name.clone(), vec![layer_mut]);
        shell.opacity = anc.opacity;
        shell.anim_motion = anc.anim_motion.clone().map(|mut m| {
            if m.pivot.is_none() {
                let [px, py] = photocraft_compose::default_layer_pivot(anc, canvas);
                m.pivot = Some([px as f32, py as f32]);
            }
            m
        });
        shell.anim_fx = anc.anim_fx.clone();
        layer_mut = shell;
    }
    layer_mut
}

#[allow(clippy::too_many_arguments)]
fn composite_tuple_frame(
    doc: &Document,
    base_solo: &Document,
    orig_layers: &[&Layer],
    ancestor_visible: &[bool],
    rel_ancestors: &[Vec<LayerId>],
    shared_ancestors_have_motion: bool,
    frame: usize,
    fmt: PixelFormat,
) -> Surface {
    let mut tmp = base_solo.clone();
    let mut resolved = Vec::with_capacity(tmp.layers.len());
    for (idx, mut layer_mut) in tmp.layers.into_iter().enumerate() {
        let orig = orig_layers[idx];
        let props = doc.props_at(orig, frame);
        if !ancestor_visible[idx] || !props.visible {
            layer_mut.visible = false;
            resolved.push(layer_mut);
            continue;
        }
        if let Some(v) = &orig.video {
            if frame >= v.len() {
                layer_mut.visible = false;
                resolved.push(layer_mut);
                continue;
            }
            let shown = if v.show_altered || v.original_frames.is_none() {
                let cid = v.cel_at(frame).unwrap_or(CelId::EMPTY);
                if cid.is_empty() {
                    None
                } else {
                    v.frame(frame)
                }
            } else {
                v.original_frames.as_ref().and_then(|o| o.get(frame))
            };
            let Some(surf) = shown else {
                layer_mut.visible = false;
                resolved.push(layer_mut);
                continue;
            };
            layer_mut.visible = true;
            layer_mut.opacity = props.opacity;
            layer_mut.blend = props.blend;
            layer_mut.content = LayerContent::Raster(surf.clone());
            layer_mut.video = None;
        } else {
            layer_mut.visible = true;
            layer_mut.opacity = props.opacity;
            layer_mut.blend = props.blend;
        }
        if let Some(fx) = layer_mut.anim_fx.as_deref_mut() {
            fx.enabled = props.fx_enabled;
        }
        resolved.push(wrap_with_relative_ancestors(doc, layer_mut, &rel_ancestors[idx]));
    }
    tmp.layers = resolved;
    if shared_ancestors_have_motion {
        let render_rect = uncropped_render_rect(&tmp, frame);
        photocraft_compose::composite_to_surface_at_frame(&tmp, render_rect, fmt, None, frame)
    } else {
        photocraft_compose::flatten_to_surface_at_frame(&tmp, fmt, None, frame)
    }
}

pub(crate) fn merge_animation_layers_direct(
    s: &mut Session,
    layer_ids: Vec<LayerId>,
    keep_originals: bool,
    frames_filter: Option<Vec<usize>>,
    name: Option<String>,
) -> Result<Value> {
    const CMD: &str = "animation.layers.merge";
    let (prep, frame_to_unique, unique_surfaces, is_range) = {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        let snap = crate::video_cmds::snapshot_for_write(&st.doc);
        let is_range = frames_filter.is_some();
        let prep = prepare_merge_inputs(&snap, &layer_ids, frames_filter, name, CMD)?;
        let orig_layers: Vec<&Layer> = prep.ordered_ids.iter().filter_map(|&id| snap.layer(id)).collect();
        let mut tuple_map: HashMap<Vec<MergeSlotKey>, usize> = HashMap::new();
        let mut unique_rep_frames: Vec<usize> = Vec::new();
        let mut frame_to_unique: Vec<(usize, Option<usize>)> = Vec::with_capacity(prep.target_frames.len());

        for &f in &prep.target_frames {
            let Some(key) = build_slot_keys(&snap, &orig_layers, &prep.ancestor_visible, &prep.rel_ancestors, f) else {
                frame_to_unique.push((f, None));
                continue;
            };
            let uid = if let Some(&existing) = tuple_map.get(&key) {
                existing
            } else {
                let next = unique_rep_frames.len();
                tuple_map.insert(key, next);
                unique_rep_frames.push(f);
                next
            };
            frame_to_unique.push((f, Some(uid)));
        }

        let mut base_solo = snap.clone();
        base_solo.layers = orig_layers.iter().map(|l| (*l).clone()).collect();
        let surfaces: Vec<Surface> = unique_rep_frames
            .par_iter()
            .map(|&rep_f| {
                composite_tuple_frame(
                    &snap,
                    &base_solo,
                    &orig_layers,
                    &prep.ancestor_visible,
                    &prep.rel_ancestors,
                    prep.shared_ancestors_have_motion,
                    rep_f,
                    prep.fmt,
                )
            })
            .collect();
        (prep, frame_to_unique, surfaces, is_range)
    };

    let label = if is_range {
        "Merge Selected Animation Range"
    } else if keep_originals {
        "Merge Animation Layers (Keep Originals)"
    } else {
        "Merge Animation Layers"
    };
    let unique_count = unique_surfaces.len();
    let merged_count = prep.ordered_ids.len();
    let out_len = prep.out_len;

    let merged_id = s.edit(label, move |doc, active| {
        crate::video_cmds::store(doc);
        let mut cels = vec![Cel::blank(prep.fmt)];
        let mut unique_cids = Vec::with_capacity(unique_surfaces.len());
        for surf in unique_surfaces {
            if surf.content_bounds().is_empty() {
                unique_cids.push(CelId::EMPTY);
            } else {
                let cid = CelId(u32::try_from(cels.len()).unwrap_or(u32::MAX));
                cels.push(Cel::from_surface(surf));
                unique_cids.push(cid);
            }
        }
        let mut exposure = vec![CelId::EMPTY; prep.out_len];
        for (f, u_opt) in frame_to_unique {
            if let Some(uid) = u_opt
                && f < exposure.len()
            {
                exposure[f] = unique_cids[uid];
            }
        }
        let mut merged = Layer::raster(prep.merged_name.clone(), prep.fmt);
        let top_orig = doc.layer(prep.top_id).ok_or(EngineError::NoLayer(prep.top_id))?.clone();
        merged.label = top_orig.label;
        merged.video = Some(VideoData::from_cels(cels, exposure, prep.fps));

        let new_id = if is_range {
            let nid = crate::layer_place::insert_new(doc, Some(prep.top_id), merged, crate::layer_place::Place::Above);
            if !keep_originals {
                for &lid in &prep.ordered_ids {
                    if let Some(v) = doc.layer_mut(lid).and_then(|l| l.video.as_mut()) {
                        for &f in &prep.target_frames {
                            let _ = v.delete_cel_at(f);
                        }
                        v.compact();
                        v.touch();
                    }
                }
            }
            nid
        } else if keep_originals {
            crate::layer_place::insert_new(doc, Some(prep.top_id), merged, crate::layer_place::Place::Above)
        } else {
            let nid = merged.id;
            for &lid in &prep.ordered_ids {
                if lid != prep.top_id {
                    doc.remove(lid);
                }
            }
            *doc.layer_mut(prep.top_id).ok_or(EngineError::NoLayer(prep.top_id))? = merged;
            nid
        };

        if let Some(t) = &mut doc.timeline {
            crate::video_cmds::grow_duration(t, prep.out_len);
            t.clamp();
        }
        crate::video_cmds::sync_other_video_lengths(doc, prep.out_len);
        *active = Some(new_id);
        crate::video_cmds::sync(doc);
        Ok(new_id)
    })?;

    select_only(s, merged_id);
    Ok(json!({
        "layer": merged_id.0,
        "frames": out_len,
        "uniqueCels": unique_count,
        "mergedCount": merged_count,
        "keepOriginals": keep_originals,
    }))
}

fn subtree_has_visible_animation(children: &[Layer], depth: usize) -> bool {
    if depth > photocraft_doc::MAX_GROUP_DEPTH {
        return false;
    }
    for child in children {
        if !child.visible {
            continue;
        }
        if child.video.is_some() || child.has_active_anim_motion() || child.has_active_anim_fx() || child.has_active_anim_puppet() {
            return true;
        }
        if let LayerContent::Group(g) = &child.content
            && subtree_has_visible_animation(&g.children, depth + 1)
        {
            return true;
        }
    }
    false
}

/// Whether `layer.mergeGroup` on `id` must bake per-frame animation (video cels, active
/// `LayerMotion`, or active `LayerAnimFx` on the group or any visible descendant).
pub(crate) fn group_needs_animated_merge(doc: &Document, id: LayerId) -> bool {
    if doc.timeline.is_none() {
        return false;
    }
    let Some(group) = doc.layer(id) else {
        return false;
    };
    let LayerContent::Group(g) = &group.content else {
        return false;
    };
    group.video.is_some()
        || group.has_active_anim_motion()
        || group.has_active_anim_fx()
        || group.has_active_anim_puppet()
        || subtree_has_visible_animation(&g.children, 0)
}

fn max_visible_video_len(children: &[Layer], depth: usize) -> Option<usize> {
    if depth > photocraft_doc::MAX_GROUP_DEPTH {
        return None;
    }
    let mut best: Option<usize> = None;
    for child in children {
        if !child.visible {
            continue;
        }
        if let Some(v) = &child.video {
            best = Some(best.map_or(v.len(), |m| m.max(v.len())));
        }
        if let LayerContent::Group(g) = &child.content
            && let Some(sub) = max_visible_video_len(&g.children, depth + 1)
        {
            best = Some(best.map_or(sub, |m| m.max(sub)));
        }
    }
    best
}

#[derive(Clone, Copy)]
struct GroupSigCtx<'a> {
    doc: &'a Document,
    frame: usize,
    fps: f32,
    scene_duration: usize,
}

fn hash_group_node_at(ctx: GroupSigCtx<'_>, layer: &Layer, is_root: bool, depth: usize, sig: &mut Vec<u64>) {
    if depth > photocraft_doc::MAX_GROUP_DEPTH {
        return;
    }
    let mut h = DefaultHasher::new();
    layer.id.hash(&mut h);
    let props = ctx.doc.props_at(layer, ctx.frame);
    if !is_root && !props.visible {
        0u8.hash(&mut h);
        sig.push(h.finish());
        return;
    }
    1u8.hash(&mut h);
    if !is_root {
        canon_f32_bits(props.opacity).hash(&mut h);
        (props.blend as u8).hash(&mut h);
        props.fx_enabled.hash(&mut h);
        match &layer.video {
            Some(v) if ctx.frame >= v.len() => 0u8.hash(&mut h),
            Some(v) if !v.show_altered && v.original_frames.is_some() => {
                1u8.hash(&mut h);
                ctx.frame.hash(&mut h);
            }
            Some(v) => {
                2u8.hash(&mut h);
                v.cel_at(ctx.frame).unwrap_or(CelId::EMPTY).hash(&mut h);
            }
            None => 3u8.hash(&mut h),
        }
    }
    if let Some(m) = layer.anim_motion.as_deref().filter(|m| m.is_active()) {
        true.hash(&mut h);
        m.hash_at(ctx.frame, layer.z_depth, &mut h);
    } else {
        false.hash(&mut h);
    }
    if let Some(p) = layer.anim_puppet.as_deref().filter(|p| p.is_active()) {
        true.hash(&mut h);
        p.hash_at(ctx.frame, &mut h);
    } else {
        false.hash(&mut h);
    }
    let fx_active = if is_root { layer.has_active_anim_fx() } else { props.fx_enabled && layer.anim_fx.as_deref().is_some_and(LayerAnimFx::has_any_effect) };
    if fx_active
        && let Some(fx) = layer.anim_fx.as_deref()
    {
        true.hash(&mut h);
        hash_layer_anim_fx_at(fx, layer.anim_motion.as_deref(), ctx.frame, ctx.fps, ctx.scene_duration, &mut h);
    } else {
        false.hash(&mut h);
    }
    sig.push(h.finish());
    if let LayerContent::Group(g) = &layer.content {
        for child in &g.children {
            hash_group_node_at(ctx, child, false, depth + 1, sig);
        }
    }
}

fn resolve_group_children_for_frame(doc: &Document, children: &mut [Layer], frame: usize, depth: usize) {
    if depth > photocraft_doc::MAX_GROUP_DEPTH {
        return;
    }
    for child in children {
        let props = doc.props_at(child, frame);
        if !props.visible {
            child.visible = false;
            continue;
        }
        child.visible = true;
        child.opacity = props.opacity;
        child.blend = props.blend;
        if let Some(fx) = child.anim_fx.as_deref_mut() {
            fx.enabled = props.fx_enabled;
        }
        if let Some(v) = &child.video {
            if frame >= v.len() {
                child.visible = false;
                child.video = None;
                continue;
            }
            let shown = if v.show_altered || v.original_frames.is_none() {
                let cid = v.cel_at(frame).unwrap_or(CelId::EMPTY);
                if cid.is_empty() { None } else { v.frame(frame).cloned() }
            } else {
                v.original_frames.as_ref().and_then(|o| o.get(frame)).cloned()
            };
            if let Some(surf) = shown {
                child.content = LayerContent::Raster(surf);
                child.video = None;
            } else {
                child.visible = false;
                child.video = None;
                continue;
            }
        }
        if let LayerContent::Group(g) = &mut child.content {
            resolve_group_children_for_frame(doc, &mut g.children, frame, depth + 1);
        }
    }
}

fn composite_group_frame(doc: &Document, group: &Layer, frame: usize, fmt: PixelFormat, ancestor_has_motion: bool) -> Surface {
    let mut solo = group.clone();
    solo.opacity = 1.0;
    solo.blend = BlendMode::Normal;
    solo.clipped = false;
    if let LayerContent::Group(g) = &mut solo.content {
        resolve_group_children_for_frame(doc, &mut g.children, frame, 0);
    }
    let mut tmp = doc.clone();
    tmp.layers = vec![solo];
    let render_rect = if ancestor_has_motion { uncropped_render_rect(&tmp, frame) } else { tmp.bounds() };
    photocraft_compose::composite_to_surface_at_frame(&tmp, render_rect, fmt, None, frame)
}

fn ensure_group_mergeable(doc: &Document, id: LayerId) -> Result<&Layer> {
    let group = doc.layer(id).ok_or(EngineError::NoLayer(id))?;
    if !group.is_group() {
        return Err(EngineError::Other("layer is not a group".into()));
    }
    if !group.visible {
        return Err(EngineError::Other("the group is hidden".into()));
    }
    let locks = doc.effective_locks(id);
    if locks.all || locks.pixels || locks.position {
        return Err(EngineError::Other(format!("Could not complete your request because the layer \"{}\" is locked", group.name)));
    }
    Ok(group)
}

/// Bakes an animated/motion/Anim-FX group into a single animation layer per frame with
/// held-frame deduplication in 1 Undo step (`layer.mergeGroup`).
pub(crate) fn merge_group_animated(s: &mut Session, id: LayerId) -> Result<Value> {
    let (out_len, fps, fmt, frame_to_unique, unique_surfaces) = {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        let snap = crate::video_cmds::snapshot_for_write(&st.doc);
        let group = ensure_group_mergeable(&snap, id)?;
        let out_len = group
            .children()
            .and_then(|c| max_visible_video_len(c, 0))
            .unwrap_or_else(|| snap.timeline.as_ref().map_or(1, |t| t.duration))
            .clamp(1, photocraft_doc::video::MAX_FRAMES);
        let (fps, scene_duration) = snap.timeline.as_ref().map_or((12.0, out_len.max(1)), |t| (t.fps, t.duration.max(1)));
        let fmt = with_alpha(&snap);
        let ancestor_has_motion = snap
            .path_of(id)
            .is_some_and(|p| (1..p.len()).filter_map(|n| snap.layer_at(&p[..n])).any(Layer::has_active_anim_motion));

        let mut sig_map: HashMap<Vec<u64>, usize> = HashMap::new();
        let mut unique_rep_frames: Vec<usize> = Vec::new();
        let mut frame_to_unique: Vec<usize> = Vec::with_capacity(out_len);
        for f in 0..out_len {
            let mut sig = Vec::new();
            let ctx = GroupSigCtx { doc: &snap, frame: f, fps, scene_duration };
            hash_group_node_at(ctx, group, true, 0, &mut sig);
            let uid = if let Some(&existing) = sig_map.get(&sig) {
                existing
            } else {
                let next = unique_rep_frames.len();
                sig_map.insert(sig, next);
                unique_rep_frames.push(f);
                next
            };
            frame_to_unique.push(uid);
        }

        let surfaces: Vec<Surface> = unique_rep_frames
            .par_iter()
            .map(|&rep_f| composite_group_frame(&snap, group, rep_f, fmt, ancestor_has_motion))
            .collect();
        (out_len, fps, fmt, frame_to_unique, surfaces)
    };

    s.edit("Merge Group", move |doc, active| {
        crate::video_cmds::store(doc);
        let group = ensure_group_mergeable(doc, id)?.clone();
        let mut cels = vec![Cel::blank(fmt)];
        let mut unique_cids = Vec::with_capacity(unique_surfaces.len());
        for surf in unique_surfaces {
            if surf.content_bounds().is_empty() {
                unique_cids.push(CelId::EMPTY);
            } else {
                let cid = CelId(u32::try_from(cels.len()).unwrap_or(u32::MAX));
                cels.push(Cel::from_surface(surf));
                unique_cids.push(cid);
            }
        }
        let exposure: Vec<CelId> = frame_to_unique.into_iter().map(|uid| unique_cids[uid]).collect();
        let mut merged = Layer::raster(group.name.clone(), fmt);
        merged.id = group.id;
        merged.opacity = group.opacity;
        merged.blend = if group.blend == BlendMode::PassThrough { BlendMode::Normal } else { group.blend };
        merged.clipped = group.clipped;
        merged.locks = group.locks;
        merged.label = group.label;
        merged.anim_motion = None;
        merged.anim_fx = None;
        merged.anim_puppet = None;
        merged.video = Some(VideoData::from_cels(cels, exposure, fps));
        *doc.layer_mut(id).ok_or(EngineError::NoLayer(id))? = merged;

        if let Some(t) = &mut doc.timeline {
            crate::video_cmds::grow_duration(t, out_len);
            t.clamp();
        }
        crate::video_cmds::sync_other_video_lengths(doc, out_len);
        *active = Some(id);
        crate::video_cmds::sync(doc);
        Ok(())
    })?;

    select_only(s, id);
    Ok(json!({ "layer": id.0 }))
}

fn layers_merge(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "animation.layers.merge";
    object(p, CMD)?;
    let layer_ids = parse_merge_layer_ids(s, p, CMD)?;
    let keep_originals = bool_param(CMD, p, "keepOriginals", false)?;
    let frames_filter = parse_merge_frames_filter(p, CMD)?;
    let name = match p.get("name") {
        None | Some(Value::Null) => None,
        Some(Value::String(n)) => Some(n.clone()),
        Some(v) => return Err(bad(CMD, format!("`name` must be a string, got {v}"))),
    };
    merge_animation_layers_direct(s, layer_ids, keep_originals, frames_filter, name)
}

fn can_merge_layers(s: &Session) -> std::result::Result<(), String> {
    let Some(st) = s.active() else { return Err("no document".into()) };
    if st.doc.timeline.is_none() && !st.doc.has_video_layers() {
        return Err("no timeline or animation layers".into());
    }
    Ok(())
}

macro_rules! spec {
    ($id:expr, $label:expr, $params:expr, $en:expr, $run:expr) => {
        CommandSpec { id: $id, label: $label, menu: &[], shortcut: None, params: $params, enabled: $en, journal: true, run: $run }
    };
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        spec!(
            "animation.cel.bake",
            "Record Visible into Frame",
            r#"{"hideSources":bool=false, "animationOnly":bool=false} → {layer, frame, cel}"#,
            has_video,
            |s, p| cel_bake(s, p)
        ),
        spec!(
            "animation.layer.fromVisible",
            "Layer from Visible",
            r#"{"name":str?, "hideSources":bool=false, "animationOnly":bool=false} → {layer, frame}"#,
            has_timeline,
            |s, p| layer_from_visible(s, p)
        ),
        spec!(
            "animation.layer.toggleKind",
            "Toggle Animated / Static Layer",
            r#"{"layer":id?} → {layer, kind:"animated"|"static", extracted:bool}"#,
            can_toggle_kind,
            |s, p| toggle_kind(s, p)
        ),
        spec!(
            "animation.shape.rasterize",
            "Draw Shape Pixels",
            r#"{"layer":id?,"kind":"rect|roundedRect|ellipse|triangle|polygon|star|line|path"="rect",...} → {layer, bounds:[x,y,w,h]}"#,
            can_rasterize_shape,
            |s, p| shape_rasterize(s, p)
        ),
        spec!(
            "animation.layers.merge",
            "Merge Animation Layers",
            r#"{"layers"?:[id,…],"keepOriginals"?:false,"frames"?:[usize,…],"name"?:str} → {layer, frames, uniqueCels, mergedCount, keepOriginals}"#,
            can_merge_layers,
            |s, p| layers_merge(s, p)
        ),
    ]
}

#[cfg(test)]
mod tests {
    use photocraft_doc::{CelId, LayerId};
    use serde_json::json;

    use crate::Session;

    fn anim_session(depth: u32) -> (Session, LayerId, LayerId) {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 32, "height": 32, "depth": depth, "background": "transparent"})).unwrap();
        s.execute("timeline.create", json!({"duration": 6, "fps": 12.0})).unwrap();
        s.execute("layer.new.layer", json!({"name": "Anim"})).unwrap();
        let anim = s.active().unwrap().active_layer.unwrap();
        let bg = s.active().unwrap().doc.layers[0].id;
        (s, bg, anim)
    }

    fn rgba(s: &Session, id: LayerId, x: i32, y: i32) -> [f32; 4] {
        s.active().unwrap().doc.layer(id).unwrap().surface().unwrap().rgba(x, y)
    }

    fn close(a: [f32; 4], b: [f32; 4]) -> bool {
        a.iter().zip(b).all(|(x, y)| (x - y).abs() < 0.02)
    }

    #[test]
    fn bake_visible_into_active_cel_excludes_target_keeps_or_hides_sources_and_undoes() {
        for depth in [8, 16, 32] {
            let (mut s, bg, anim) = anim_session(depth);
            s.execute("layer.select", json!({"layer": bg.0})).unwrap();
            s.execute("edit.fill", json!({"color": "#ff0000"})).unwrap();
            s.execute("layer.new.staticLayer", json!({"name": "Sketch"})).unwrap();
            let sketch = s.active().unwrap().active_layer.unwrap();
            s.execute("select.rect", json!({"x": 4, "y": 4, "width": 12, "height": 12})).unwrap();
            s.execute("edit.fill", json!({"color": "#0000ff"})).unwrap();
            s.execute("select.deselect", json!({})).unwrap();

            // Target is the animation layer, which already has a semi-transparent pixel of its own:
            // excluding the target ensures its own pixels are not doubled onto itself.
            s.execute("layer.select", json!({"layer": anim.0})).unwrap();
            s.execute("timeline.setFrame", json!({"frame": 2})).unwrap();
            s.execute("select.rect", json!({"x": 0, "y": 0, "width": 4, "height": 4})).unwrap();
            s.execute("edit.fill", json!({"color": "#00ff0080"})).unwrap();
            s.execute("select.deselect", json!({})).unwrap();

            let steps = s.active().unwrap().history.past_len();
            let r = s.execute("animation.cel.bake", json!({"hideSources": false})).unwrap();
            assert_eq!(r["layer"], anim.0);
            assert_eq!(r["frame"], 2);
            assert_eq!(s.active().unwrap().history.past_len(), steps + 1);
            assert!(close(rgba(&s, anim, 8, 8), [0.0, 0.0, 1.0, 1.0]), "{depth}-bit sketch baked");
            assert!(close(rgba(&s, anim, 2, 2), [1.0, 0.0, 0.0, 1.0]), "{depth}-bit target excluded so red wins cleanly");
            assert!(s.active().unwrap().doc.layer(sketch).unwrap().visible, "sources remain visible by default");
            assert!(s.active().unwrap().doc.layer(bg).unwrap().visible);

            // Undo restores frame 2 back to its pre-bake green stroke.
            s.undo();
            assert!(close(rgba(&s, anim, 8, 8), [0.0, 0.0, 0.0, 0.0]));
            assert!(close(rgba(&s, anim, 2, 2), [0.0, 1.0, 0.0, 0.5]));

            // With hideSources: true, sources hide in one undoable step while target stays visible.
            s.execute("animation.cel.bake", json!({"hideSources": true})).unwrap();
            assert!(!s.active().unwrap().doc.layer(sketch).unwrap().visible);
            assert!(!s.active().unwrap().doc.layer(bg).unwrap().visible);
            assert!(s.active().unwrap().doc.layer(anim).unwrap().visible);
            s.undo();
            assert!(s.active().unwrap().doc.layer(sketch).unwrap().visible);
            assert!(s.active().unwrap().doc.layer(bg).unwrap().visible);
        }

        // Refuses static active layer cleanly.
        let (mut s, bg, _) = anim_session(8);
        s.execute("layer.select", json!({"layer": bg.0})).unwrap();
        assert!(!s.is_enabled("animation.cel.bake"));
        assert!(s.execute("animation.cel.bake", json!({})).is_err());
    }

    #[test]
    fn layer_from_visible_creates_animation_layer_with_optional_hide_sources() {
        let (mut s, bg, _anim) = anim_session(8);
        s.execute("layer.select", json!({"layer": bg.0})).unwrap();
        s.execute("edit.fill", json!({"color": "#00aa44"})).unwrap();
        s.execute("timeline.setFrame", json!({"frame": 4})).unwrap();

        let steps = s.active().unwrap().history.past_len();
        let r = s.execute("animation.layer.fromVisible", json!({"hideSources": true})).unwrap();
        let created = LayerId(r["layer"].as_u64().unwrap());
        assert_eq!(r["frame"], 4);
        assert_eq!(s.active().unwrap().history.past_len(), steps + 1);
        assert_eq!(s.active().unwrap().active_layer, Some(created));
        assert!(!s.active().unwrap().doc.layer(bg).unwrap().visible);

        let v = s.active().unwrap().doc.layer(created).unwrap().video.as_ref().unwrap();
        assert_eq!(v.len(), 6);
        assert_eq!(v.cel_at(0), Some(CelId::EMPTY));
        assert_ne!(v.cel_at(4), Some(CelId::EMPTY));
        assert!(close(rgba(&s, created, 10, 10), [0.0, 0.667, 0.267, 1.0]));

        s.undo();
        assert!(s.active().unwrap().doc.layer(created).is_none());
        assert!(s.active().unwrap().doc.layer(bg).unwrap().visible);
    }

    #[test]
    fn toggle_kind_static_to_anim_places_pixels_at_current_frame_and_safe_extracts() {
        let (mut s, _bg, anim) = anim_session(8);
        s.execute("layer.new.staticLayer", json!({"name": "Hero"})).unwrap();
        let hero = s.active().unwrap().active_layer.unwrap();
        s.execute("edit.fill", json!({"color": "#ff8800"})).unwrap();

        // STATIC -> ANIM at playhead 3 puts pixels at frame 3 only.
        s.execute("timeline.setFrame", json!({"frame": 3})).unwrap();
        let r = s.execute("animation.layer.toggleKind", json!({"layer": hero.0})).unwrap();
        assert_eq!(r["kind"], "animated");
        assert_eq!(r["extracted"], false);
        {
            let v = s.active().unwrap().doc.layer(hero).unwrap().video.as_ref().unwrap();
            assert_eq!(v.len(), 6);
            assert_ne!(v.cel_at(3), Some(CelId::EMPTY));
            for f in [0, 1, 2, 4, 5] {
                assert_eq!(v.cel_at(f), Some(CelId::EMPTY), "frame {f} stays blank");
            }
        }
        s.undo();
        assert!(s.active().unwrap().doc.layer(hero).unwrap().video.is_none());
        s.redo();
        assert!(s.active().unwrap().doc.layer(hero).unwrap().video.is_some());

        // ANIM (<= 1 non-empty cel) -> STATIC converts in-place even while on a blank frame.
        s.execute("timeline.setFrame", json!({"frame": 0})).unwrap();
        let r = s.execute("animation.layer.toggleKind", json!({"layer": hero.0})).unwrap();
        assert_eq!(r["kind"], "static");
        assert_eq!(r["extracted"], false);
        assert!(s.active().unwrap().doc.layer(hero).unwrap().video.is_none());
        assert!(close(rgba(&s, hero, 8, 8), [1.0, 0.533, 0.0, 1.0]), "single cel drawing preserved");

        // ANIM (> 1 non-empty cels) -> Safe Extract keeps animation layer and auto-selects static copy.
        s.execute("layer.select", json!({"layer": anim.0})).unwrap();
        s.execute("timeline.setFrame", json!({"frame": 1})).unwrap();
        s.execute("edit.fill", json!({"color": "#1122cc"})).unwrap();
        s.execute("timeline.setFrame", json!({"frame": 4})).unwrap();
        s.execute("edit.fill", json!({"color": "#cc2211"})).unwrap();

        let r = s.execute("animation.layer.toggleKind", json!({"layer": anim.0})).unwrap();
        assert_eq!(r["kind"], "static");
        assert_eq!(r["extracted"], true);
        let extracted = LayerId(r["layer"].as_u64().unwrap());
        assert_ne!(extracted, anim);
        let st = s.active().unwrap();
        assert_eq!(st.active_layer, Some(extracted), "extracted static layer is auto-selected");
        let ext_layer = st.doc.layer(extracted).unwrap();
        assert_eq!(ext_layer.name, "Anim (Frame 5)");
        assert!(ext_layer.video.is_none());
        assert!(close(rgba(&s, extracted, 8, 8), [0.8, 0.133, 0.067, 1.0]));
        // Original animation layer and both its frames remain intact.
        let orig_v = st.doc.layer(anim).unwrap().video.as_ref().unwrap();
        assert_ne!(orig_v.cel_at(1), Some(CelId::EMPTY));
        assert_ne!(orig_v.cel_at(4), Some(CelId::EMPTY));
    }

    #[test]
    fn rasterize_shape_draws_directly_into_active_animation_frame() {
        let (mut s, _bg, anim) = anim_session(8);
        s.execute("timeline.setFrame", json!({"frame": 2})).unwrap();
        let before_layers = s.active().unwrap().doc.layer_count();
        s.execute(
            "animation.shape.rasterize",
            json!({"kind": "rect", "rect": [4, 4, 16, 16], "fill": "#ff0000", "stroke": null}),
        )
        .unwrap();
        assert_eq!(s.active().unwrap().doc.layer_count(), before_layers, "no Shape layer created");
        assert!(s.active().unwrap().doc.layer(anim).unwrap().video.is_some());
        assert!(close(rgba(&s, anim, 10, 10), [1.0, 0.0, 0.0, 1.0]));
        assert!(close(rgba(&s, anim, 1, 1), [0.0, 0.0, 0.0, 0.0]));
        {
            let v = s.active().unwrap().doc.layer(anim).unwrap().video.as_ref().unwrap();
            assert_eq!(v.cel_at(0), Some(CelId::EMPTY), "other frames stay blank");
            assert_ne!(v.cel_at(2), Some(CelId::EMPTY), "drawn frame stored in cel");
        }
        s.undo();
        assert!(close(rgba(&s, anim, 10, 10), [0.0, 0.0, 0.0, 0.0]));

        // Line and open Pen path rasterize cleanly as well.
        s.execute(
            "animation.shape.rasterize",
            json!({"kind": "line", "from": [2, 20], "to": [28, 20], "weight": 3, "fill": "#0000ff"}),
        )
        .unwrap();
        assert!(close(rgba(&s, anim, 15, 20), [0.0, 0.0, 1.0, 1.0]));
        s.execute(
            "animation.shape.rasterize",
            json!({
                "kind": "path",
                "path": {"subpaths": [{"closed": false, "knots": [[2, 26], [28, 26]]}]},
                "fill": null,
                "stroke": {"width": 4, "color": "#00ff00"}
            }),
        )
        .unwrap();
        assert!(close(rgba(&s, anim, 15, 26), [0.0, 1.0, 0.0, 1.0]));
    }

    #[test]
    fn bad_params_return_err_never_panic() {
        let mut empty = Session::new();
        for cmd in ["animation.cel.bake", "animation.layer.fromVisible", "animation.layer.toggleKind", "animation.shape.rasterize"] {
            assert!(empty.execute(cmd, json!({})).is_err(), "{cmd} without doc");
        }

        let (mut s, _bg, anim) = anim_session(8);
        assert!(s.execute("animation.cel.bake", json!({"hideSources": "yes"})).is_err());
        assert!(s.execute("animation.cel.bake", json!([1, 2])).is_err());
        assert!(s.execute("animation.layer.fromVisible", json!({"hideSources": 1})).is_err());
        assert!(s.execute("animation.layer.fromVisible", json!({"name": 42})).is_err());
        assert!(s.execute("animation.layer.toggleKind", json!({"layer": 999999})).is_err());
        assert!(s.execute("animation.shape.rasterize", json!({"kind": "unknown"})).is_err());
        assert!(s.execute("animation.shape.rasterize", json!({"kind": "rect", "rect": [0, 0, 1e9, 1e9]})).is_err());

        // Locked layer refuses destructive mutations.
        s.execute("layer.setProps", json!({"layer": anim.0, "locks": {"pixels": true}})).unwrap();
        assert!(s.execute("animation.cel.bake", json!({})).is_err());
        assert!(s.execute("animation.layer.toggleKind", json!({"layer": anim.0})).is_err());
        assert!(s.execute("animation.shape.rasterize", json!({"kind": "rect", "rect": [0, 0, 10, 10]})).is_err());
    }

    #[test]
    fn pr38_animation_layers_merge_dedups_holds_respects_overrides_and_routes_cmd_e() {
        let (mut s, _bg, l1) = anim_session(8);
        s.execute("layer.new.layer", json!({"name": "Lineart"})).unwrap();
        let l2 = s.active().unwrap().active_layer.unwrap();
        s.execute("layer.setProps", json!({"layer": l2.0, "blend": "multiply"})).unwrap();

        // Layer 1 (bottom): red fill on frames 0..=2 (held).
        s.execute("layer.select", json!({"layer": l1.0})).unwrap();
        s.execute("timeline.setFrame", json!({"frame": 0})).unwrap();
        s.execute("select.rect", json!({"x": 0, "y": 0, "width": 16, "height": 16})).unwrap();
        s.execute("edit.fill", json!({"color": "#ff8080"})).unwrap();
        s.execute("select.deselect", json!({})).unwrap();
        s.execute("animation.hold", json!({"frame": 0, "by": 2})).unwrap();

        // Layer 2 (top, Multiply): green fill on frame 0..=2, frame 1 hidden via FrameOverrides.
        s.execute("layer.select", json!({"layer": l2.0})).unwrap();
        s.execute("timeline.setFrame", json!({"frame": 0})).unwrap();
        s.execute("select.rect", json!({"x": 0, "y": 0, "width": 16, "height": 16})).unwrap();
        s.execute("edit.fill", json!({"color": "#80ff80"})).unwrap();
        s.execute("select.deselect", json!({})).unwrap();
        s.execute("animation.hold", json!({"frame": 0, "by": 2})).unwrap();
        s.execute("animation.frame.toggleVisible", json!({"layer": l2.0, "frames": [1], "visible": false})).unwrap();

        // Locked layer refusal.
        s.execute("layer.setProps", json!({"layer": l2.0, "locks": {"pixels": true}})).unwrap();
        assert!(s.execute("animation.layers.merge", json!({"layers": [l1.0, l2.0]})).is_err());
        s.execute("layer.setProps", json!({"layer": l2.0, "locks": {"pixels": false}})).unwrap();

        // Merge with Keep Originals: deduplicates identical tuples (frames 0 and 2 share 1 cel!).
        let res = s.execute("animation.layers.merge", json!({"layers": [l1.0, l2.0], "keepOriginals": true})).unwrap();
        let merged_keep = LayerId(res["layer"].as_u64().unwrap());
        assert_eq!(res["uniqueCels"], 2, "frame 0 & 2 share tuple, frame 1 has hidden l2");
        assert!(s.active().unwrap().doc.layer(l1).is_some());
        assert!(s.active().unwrap().doc.layer(l2).is_some());
        let vm = s.active().unwrap().doc.layer(merged_keep).unwrap().video.as_ref().unwrap();
        assert_eq!(vm.cel_at(0), vm.cel_at(2));
        assert_ne!(vm.cel_at(0), vm.cel_at(1));
        assert!(close(vm.frame(0).unwrap().rgba(4, 4), [0.5, 0.5, 0.25, 1.0]), "Multiply blend applied");
        assert!(close(vm.frame(1).unwrap().rgba(4, 4), [1.0, 0.5, 0.5, 1.0]), "Hidden l2 frame 1 contributes 0 pixels");
        assert!(s.undo());
        assert!(s.active().unwrap().doc.layer(merged_keep).is_none());

        // Selected Range merge [0] leaves frame 1 & 2 intact on originals.
        let r_range = s.execute("animation.layers.merge", json!({"layers": [l1.0, l2.0], "frames": [0], "keepOriginals": false})).unwrap();
        let range_id = LayerId(r_range["layer"].as_u64().unwrap());
        let vr = s.active().unwrap().doc.layer(range_id).unwrap().video.as_ref().unwrap();
        assert_ne!(vr.cel_at(0), Some(CelId::EMPTY));
        assert_eq!(vr.cel_at(1), Some(CelId::EMPTY));
        assert!(!s.active().unwrap().doc.layer(l1).unwrap().video.as_ref().unwrap().cel_at(2).unwrap().is_empty());
        assert!(s.undo());

        // Auto-route layer.mergeDown / layer.mergeLayers on animation layers in 1 Undo step.
        s.execute("layer.select", json!({"layer": l2.0})).unwrap();
        s.execute("layer.mergeDown", json!({})).unwrap();
        assert!(s.active().unwrap().doc.layer(l1).is_none());
        let top_merged = s.active().unwrap().active_layer.unwrap();
        assert!(s.active().unwrap().doc.layer(top_merged).unwrap().video.is_some());
        assert!(s.undo());
        assert!(s.active().unwrap().doc.layer(l1).is_some());
        assert!(s.active().unwrap().doc.layer(l2).is_some());
    }

    #[test]
    fn animation_only_bake_and_from_visible_single_undo_preserves_visibility() {
        let (mut s, bg, anim1) = anim_session(8);
        s.execute("layer.select", json!({"layer": bg.0})).unwrap();
        s.execute("edit.fill", json!({"color": "#ff0000"})).unwrap();

        s.execute("layer.new.staticLayer", json!({"name": "Static"})).unwrap();
        let stat = s.active().unwrap().active_layer.unwrap();
        s.execute("select.rect", json!({"x": 0, "y": 0, "width": 16, "height": 16})).unwrap();
        s.execute("edit.fill", json!({"color": "#0000ff"})).unwrap();
        s.execute("select.deselect", json!({})).unwrap();

        s.execute("layer.select", json!({"layer": anim1.0})).unwrap();
        s.execute("select.rect", json!({"x": 4, "y": 4, "width": 8, "height": 8})).unwrap();
        s.execute("edit.fill", json!({"color": "#00ff00"})).unwrap();
        s.execute("select.deselect", json!({})).unwrap();

        s.execute("layer.new.layer", json!({"name": "Anim2"})).unwrap();
        let anim2 = s.active().unwrap().active_layer.unwrap();
        let past_before = s.active().unwrap().history.past_len();

        s.execute("animation.cel.bake", json!({"hideSources": false, "animationOnly": true})).unwrap();
        assert_eq!(s.active().unwrap().history.past_len(), past_before + 1, "single Undo step");
        assert!(s.active().unwrap().doc.layer(bg).unwrap().visible);
        assert!(s.active().unwrap().doc.layer(stat).unwrap().visible);
        assert!(s.active().unwrap().doc.layer(anim1).unwrap().visible);
        // Outside anim1 (e.g. x=1, y=1) must be transparent (no bg red, no static blue).
        assert!(close(rgba(&s, anim2, 1, 1), [0.0, 0.0, 0.0, 0.0]));
        assert!(close(rgba(&s, anim2, 6, 6), [0.0, 1.0, 0.0, 1.0]));

        assert!(s.undo());
        assert_eq!(s.active().unwrap().history.past_len(), past_before);
        assert!(s.active().unwrap().doc.layer(anim2).unwrap().video.as_ref().unwrap().cel_at(0).unwrap().is_empty());

        // Doc with NO animation layers + animationOnly=true hides only Background in tmp snapshot.
        let mut s2 = Session::new();
        s2.execute("file.new", json!({"width": 32, "height": 32, "background": "white"})).unwrap();
        s2.execute("timeline.create", json!({"duration": 4, "fps": 12.0})).unwrap();
        let bg2 = s2.active().unwrap().doc.layers[0].id;
        s2.execute("layer.new.staticLayer", json!({"name": "Ink"})).unwrap();
        s2.execute("select.rect", json!({"x": 2, "y": 2, "width": 6, "height": 6})).unwrap();
        s2.execute("edit.fill", json!({"color": "#00ff00"})).unwrap();
        s2.execute("select.deselect", json!({})).unwrap();

        let past2 = s2.active().unwrap().history.past_len();
        let res = s2.execute("animation.layer.fromVisible", json!({"hideSources": false, "animationOnly": true})).unwrap();
        let cap_id = LayerId(res["layer"].as_u64().unwrap());
        assert_eq!(s2.active().unwrap().history.past_len(), past2 + 1);
        assert!(s2.active().unwrap().doc.layer(bg2).unwrap().visible);
        assert!(close(rgba(&s2, cap_id, 20, 20), [0.0, 0.0, 0.0, 0.0]), "Background excluded");
        assert!(close(rgba(&s2, cap_id, 4, 4), [0.0, 1.0, 0.0, 1.0]), "Static Ink kept");
        assert!(s2.undo());
        assert!(s2.active().unwrap().doc.layer(cap_id).is_none());
    }

    #[test]
    fn merge_animation_layers_bakes_layer_motion_per_frame_dedups_holds_and_respects_shared_rig_group() {
        // Part 1: animation.layers.merge with keyed PosX (Hold 0..=2 at 0.0, Hold 3..=5 at +16.0) + Opacity.
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 48, "height": 32, "depth": 8, "background": "transparent"})).unwrap();
        s.execute("timeline.create", json!({"duration": 6, "fps": 12.0})).unwrap();
        let l1 = s.active().unwrap().doc.layers[0].id;
        s.execute("layer.select", json!({"layer": l1.0})).unwrap();
        s.execute("select.rect", json!({"x": 0, "y": 0, "width": 6, "height": 6})).unwrap();
        s.execute("edit.fill", json!({"color": "#0000ff"})).unwrap();
        s.execute("select.deselect", json!({})).unwrap();

        s.execute("layer.new.staticLayer", json!({"name": "Mover"})).unwrap();
        let l2 = s.active().unwrap().active_layer.unwrap();
        s.execute("select.rect", json!({"x": 4, "y": 8, "width": 8, "height": 8})).unwrap();
        s.execute("edit.fill", json!({"color": "#ff0000"})).unwrap();
        s.execute("select.deselect", json!({})).unwrap();

        s.execute("animation.motion.setKey", json!({"layer": l2.0, "frame": 0, "channel": "posX", "value": 0.0, "interp": "hold"})).unwrap();
        s.execute("animation.motion.setKey", json!({"layer": l2.0, "frame": 3, "channel": "posX", "value": 16.0, "interp": "hold"})).unwrap();
        s.execute("animation.motion.setKey", json!({"layer": l2.0, "frame": 0, "channel": "opacity", "value": 1.0, "interp": "hold"})).unwrap();
        s.execute("animation.motion.setKey", json!({"layer": l2.0, "frame": 3, "channel": "opacity", "value": 0.5, "interp": "hold"})).unwrap();

        let past_before = s.active().unwrap().history.past_len();
        let res = s.execute("animation.layers.merge", json!({"layers": [l1.0, l2.0]})).unwrap();
        let merged_id = LayerId(res["layer"].as_u64().unwrap());
        assert_eq!(res["uniqueCels"], 2, "held motion spans 0..=2 and 3..=5 must deduplicate into 2 unique cels");
        assert_eq!(s.active().unwrap().history.past_len(), past_before + 1, "merge must be 1 Undo step");
        {
            let doc = &s.active().unwrap().doc;
            let merged = doc.layer(merged_id).unwrap();
            assert!(merged.anim_motion.is_none(), "merged layer must clear anim_motion");
            let vm = merged.video.as_ref().unwrap();
            assert_eq!(vm.cel_at(0), vm.cel_at(1));
            assert_eq!(vm.cel_at(0), vm.cel_at(2));
            assert_eq!(vm.cel_at(3), vm.cel_at(4));
            assert_eq!(vm.cel_at(3), vm.cel_at(5));
            assert_ne!(vm.cel_at(0), vm.cel_at(3));
            assert!(close(vm.frame(0).unwrap().rgba(8, 12), [1.0, 0.0, 0.0, 1.0]), "frame 0 keeps rest pixels");
            assert!(close(vm.frame(0).unwrap().rgba(24, 12), [0.0, 0.0, 0.0, 0.0]), "frame 0 empty at translated spot");
            assert!(close(vm.frame(3).unwrap().rgba(24, 12), [1.0, 0.0, 0.0, 0.5]), "frame 3 bakes +16 translation and 0.5 opacity");
            assert!(close(vm.frame(3).unwrap().rgba(8, 12), [0.0, 0.0, 0.0, 0.0]), "frame 3 rest spot empty");
        }
        assert!(s.undo());
        assert_eq!(s.active().unwrap().history.past_len(), past_before);
        assert!(s.active().unwrap().doc.layer(l1).is_some());
        assert!(s.active().unwrap().doc.layer(l2).unwrap().anim_motion.is_some());

        // Part 2: Sibling merge inside a moving PassThrough Group must NOT double-apply group's translation.
        let mut s_rig = Session::new();
        s_rig.execute("file.new", json!({"width": 64, "height": 32, "depth": 8, "background": "transparent"})).unwrap();
        s_rig.execute("timeline.create", json!({"duration": 6, "fps": 12.0})).unwrap();
        let sib_a = s_rig.active().unwrap().doc.layers[0].id;
        s_rig.execute("layer.select", json!({"layer": sib_a.0})).unwrap();
        s_rig.execute("select.rect", json!({"x": 4, "y": 8, "width": 8, "height": 8})).unwrap();
        s_rig.execute("edit.fill", json!({"color": "#ff0000"})).unwrap();
        s_rig.execute("select.deselect", json!({})).unwrap();

        s_rig.execute("layer.new.staticLayer", json!({"name": "SibB"})).unwrap();
        let sib_b = s_rig.active().unwrap().active_layer.unwrap();
        s_rig.execute("select.rect", json!({"x": 10, "y": 8, "width": 8, "height": 8})).unwrap();
        s_rig.execute("edit.fill", json!({"color": "#00ff00"})).unwrap();
        s_rig.execute("select.deselect", json!({})).unwrap();

        s_rig.execute("layer.select", json!({"layers": [sib_a.0, sib_b.0]})).unwrap();
        let g_res = s_rig.execute("layer.groupLayers", json!({"name": "Rig"})).unwrap();
        let rig_id = LayerId(g_res["layer"].as_u64().unwrap());
        s_rig.execute("animation.motion.setKey", json!({"layer": rig_id.0, "frame": 0, "channel": "posX", "value": 16.0, "interp": "hold"})).unwrap();

        let before_buf = {
            let doc = &s_rig.active().unwrap().doc;
            photocraft_compose::render_at_frame(doc, doc.bounds(), 0)
        };
        assert!(close(before_buf.get(22, 12), [1.0, 0.0, 0.0, 1.0]), "rig translates sib_a to x=20..28");
        assert!(close(before_buf.get(30, 12), [0.0, 1.0, 0.0, 1.0]), "rig translates sib_b to x=26..34");

        let rig_merge = s_rig.execute("animation.layers.merge", json!({"layers": [sib_a.0, sib_b.0]})).unwrap();
        let rig_merged_id = LayerId(rig_merge["layer"].as_u64().unwrap());
        assert!(s_rig.active().unwrap().doc.layer(rig_merged_id).unwrap().anim_motion.is_none());
        let after_buf = {
            let doc = &s_rig.active().unwrap().doc;
            photocraft_compose::render_at_frame(doc, doc.bounds(), 0)
        };
        let max_diff = before_buf
            .px
            .iter()
            .zip(&after_buf.px)
            .flat_map(|(a, b)| (0..4).map(move |c| (a[c] - b[c]).abs()))
            .fold(0.0f32, f32::max);
        assert!(max_diff < 0.02, "sibling merge inside moving group must not double-bake group motion, max_diff={max_diff}");

        // Part 3: layer.mergeDown on two static layers on a timeline where one has active LayerMotion auto-routes.
        s.execute("layer.select", json!({"layer": l2.0})).unwrap();
        let past_md = s.active().unwrap().history.past_len();
        s.execute("layer.mergeDown", json!({})).unwrap();
        assert_eq!(s.active().unwrap().history.past_len(), past_md + 1, "mergeDown must take 1 Undo step");
        let md_id = s.active().unwrap().active_layer.unwrap();
        {
            let doc = &s.active().unwrap().doc;
            let md_layer = doc.layer(md_id).unwrap();
            let vm = md_layer.video.as_ref().expect("mergeDown with active LayerMotion must auto-route to animated bake");
            assert!(md_layer.anim_motion.is_none());
            assert!(close(vm.frame(0).unwrap().rgba(8, 12), [1.0, 0.0, 0.0, 1.0]));
            assert!(close(vm.frame(3).unwrap().rgba(24, 12), [1.0, 0.0, 0.0, 0.5]));
        }
        assert!(s.undo());
        assert_eq!(s.active().unwrap().history.past_len(), past_md);
        assert!(s.active().unwrap().doc.layer(l1).is_some());
        assert!(s.active().unwrap().doc.layer(l2).is_some());
    }

    #[test]
    fn sibling_merge_in_moving_rig_preserves_offcanvas_rest_pose_limbs_and_merge_group_bakes_rig() {
        // (a) Two siblings painted at x = -24..-8 inside a Rig group with PosX = +40 merged via
        // animation.layers.merge keep visible pixels on canvas at x = 16..32 after merge.
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 64, "height": 32, "depth": 8, "background": "transparent"})).unwrap();
        s.execute("timeline.create", json!({"duration": 6, "fps": 12.0})).unwrap();
        let sib_a = s.active().unwrap().doc.layers[0].id;
        s.execute("layer.new.staticLayer", json!({"name": "SibB"})).unwrap();
        let sib_b = s.active().unwrap().active_layer.unwrap();
        s.execute("layer.select", json!({"layers": [sib_a.0, sib_b.0]})).unwrap();
        let rig_id = LayerId(s.execute("layer.groupLayers", json!({"name": "Rig"})).unwrap()["layer"].as_u64().unwrap());
        s.execute("animation.motion.setKey", json!({"layer": rig_id.0, "frame": 0, "channel": "posX", "value": 40.0, "interp": "hold"}))
            .unwrap();

        // Paint sib_a at rest-pose (-20, 14) and sib_b at rest-pose (-12, 14) inside [-24..-8].
        s.execute("layer.select", json!({"layer": sib_a.0})).unwrap();
        s.execute(
            "paint.stroke",
            json!({"points": [[-20.0, 14.0]], "size": 6.0, "hardness": 1.0, "color": "#ff0000", "brush": {"smoothing": {"enabled": false}}}),
        )
        .unwrap();
        s.execute("layer.select", json!({"layer": sib_b.0})).unwrap();
        s.execute(
            "paint.stroke",
            json!({"points": [[-12.0, 14.0]], "size": 6.0, "hardness": 1.0, "color": "#00ff00", "brush": {"smoothing": {"enabled": false}}}),
        )
        .unwrap();

        let merged_res = s.execute("animation.layers.merge", json!({"layers": [sib_a.0, sib_b.0]})).unwrap();
        let merged_id = LayerId(merged_res["layer"].as_u64().unwrap());
        let comp = {
            let doc = &s.active().unwrap().doc;
            assert!(doc.layer(merged_id).unwrap().surface().unwrap().rgba(-20, 14)[0] > 0.9, "off-canvas rest-pose pixels must survive merge");
            photocraft_compose::render_at_frame(doc, doc.bounds(), 0)
        };
        assert!(close(comp.get(20, 14), [1.0, 0.0, 0.0, 1.0]), "sib_a off-canvas limb must stay visible at canvas x=20");
        assert!(close(comp.get(28, 14), [0.0, 1.0, 0.0, 1.0]), "sib_b off-canvas limb must stay visible at canvas x=28");

        // (b) layer.mergeGroup on a moving Rig group on a timeline bakes per-frame motion into an
        // animation layer with deduplicated holds and 1-step Undo.
        s.execute("animation.motion.setKey", json!({"layer": rig_id.0, "frame": 3, "channel": "posX", "value": 52.0, "interp": "hold"}))
            .unwrap();
        s.execute("layer.select", json!({"layer": rig_id.0})).unwrap();
        let past_before = s.active().unwrap().history.past_len();
        let mg = s.execute("layer.mergeGroup", json!({"layer": rig_id.0})).unwrap();
        assert_eq!(mg["layer"], rig_id.0);
        assert_eq!(s.active().unwrap().history.past_len(), past_before + 1, "animated mergeGroup must be 1 Undo step");
        {
            let doc = &s.active().unwrap().doc;
            let baked = doc.layer(rig_id).unwrap();
            assert!(!baked.is_group(), "merged group must become a raster animation layer");
            assert!(baked.anim_motion.is_none(), "baked animation layer must clear anim_motion");
            let v = baked.video.as_ref().expect("merged moving group must produce VideoData");
            assert_eq!(v.len(), 6);
            assert_eq!(v.cel_at(0), v.cel_at(1));
            assert_eq!(v.cel_at(0), v.cel_at(2));
            assert_eq!(v.cel_at(3), v.cel_at(4));
            assert_eq!(v.cel_at(3), v.cel_at(5));
            assert_ne!(v.cel_at(0), v.cel_at(3), "held spans at PosX=40 and PosX=52 must bake into distinct cels");
            assert!(close(v.frame(0).unwrap().rgba(20, 14), [1.0, 0.0, 0.0, 1.0]), "frame 0 bakes PosX=+40 to canvas x=20");
            assert!(close(v.frame(3).unwrap().rgba(32, 14), [1.0, 0.0, 0.0, 1.0]), "frame 3 bakes PosX=+52 to canvas x=32");
        }
        assert!(s.undo());
        assert_eq!(s.active().unwrap().history.past_len(), past_before);
        let restored = s.active().unwrap().doc.layer(rig_id).unwrap();
        assert!(restored.is_group(), "1-step Undo must restore the Rig group");
        assert!(restored.anim_motion.is_some(), "1-step Undo must restore Rig group anim_motion");
    }

    #[test]
    fn merge_down_merge_layers_and_merge_group_bake_active_puppet_with_dedup_and_undo() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 96, "height": 64, "depth": 8, "background": "transparent"})).unwrap();
        s.execute("timeline.create", json!({"duration": 6, "fps": 12.0})).unwrap();

        let l1 = s.active().unwrap().doc.layers[0].id;
        s.execute("layer.select", json!({"layer": l1.0})).unwrap();
        s.execute("select.rect", json!({"x": 4, "y": 4, "width": 8, "height": 8})).unwrap();
        s.execute("edit.fill", json!({"color": "#0000ff"})).unwrap();
        s.execute("select.deselect", json!({})).unwrap();

        s.execute("layer.new.staticLayer", json!({"name": "PuppetBar"})).unwrap();
        let l2 = s.active().unwrap().active_layer.unwrap();
        s.execute("select.rect", json!({"x": 16, "y": 24, "width": 60, "height": 16})).unwrap();
        s.execute("edit.fill", json!({"color": "#ff0000"})).unwrap();
        s.execute("select.deselect", json!({})).unwrap();

        s.execute("animation.puppet.addPin", json!({"layer": l2.0, "x": 22.0, "y": 32.0})).unwrap();
        s.execute("animation.puppet.addPin", json!({"layer": l2.0, "x": 70.0, "y": 32.0})).unwrap();
        s.execute("animation.puppet.setKey", json!({"layer": l2.0, "pinId": 2, "frame": 0, "dy": 0.0, "interp": "hold"})).unwrap();
        s.execute("animation.puppet.setKey", json!({"layer": l2.0, "pinId": 2, "frame": 3, "dy": 16.0, "interp": "hold"})).unwrap();

        let verify_baked_video = |s: &Session, merged_id: LayerId, label: &str| {
            let doc = &s.active().unwrap().doc;
            let baked = doc.layer(merged_id).unwrap();
            assert!(!baked.is_group(), "{label}: output must be a raster layer");
            assert!(baked.anim_puppet.is_none(), "{label}: output must clear anim_puppet");
            let vm = baked.video.as_ref().expect("active puppet merge must produce VideoData");
            assert_eq!(vm.len(), 6, "{label}: frame count");
            assert_eq!(vm.cel_at(0), vm.cel_at(1), "{label}: held span 0..=2 shares cel");
            assert_eq!(vm.cel_at(0), vm.cel_at(2), "{label}: held span 0..=2 shares cel");
            assert_eq!(vm.cel_at(3), vm.cel_at(4), "{label}: held span 3..=5 shares cel");
            assert_eq!(vm.cel_at(3), vm.cel_at(5), "{label}: held span 3..=5 shares cel");
            assert_ne!(vm.cel_at(0), vm.cel_at(3), "{label}: distinct puppet poses produce distinct cels");
            assert!(close(vm.frame(0).unwrap().rgba(8, 8), [0.0, 0.0, 1.0, 1.0]), "{label}: lower blue square preserved at F0");
            assert!(vm.frame(0).unwrap().rgba(70, 32)[0] > 0.5 && vm.frame(0).unwrap().rgba(70, 32)[3] > 0.5, "{label}: rest tip at F0");
            assert!(vm.frame(3).unwrap().rgba(70, 48)[0] > 0.5 && vm.frame(3).unwrap().rgba(70, 48)[3] > 0.5, "{label}: deformed tip baked at F3");
            assert!(vm.frame(3).unwrap().rgba(70, 32)[3] < 0.2, "{label}: rest tip vacated at F3");
        };

        // 1. layer.mergeDown auto-routes when upper layer has active anim_puppet.
        s.execute("layer.select", json!({"layer": l2.0})).unwrap();
        let past_md = s.active().unwrap().history.past_len();
        s.execute("layer.mergeDown", json!({})).unwrap();
        assert_eq!(s.active().unwrap().history.past_len(), past_md + 1, "mergeDown must be 1 Undo step");
        let md_id = s.active().unwrap().active_layer.unwrap();
        verify_baked_video(&s, md_id, "mergeDown");
        assert!(s.undo());
        assert_eq!(s.active().unwrap().history.past_len(), past_md);
        assert!(s.active().unwrap().doc.layer(l1).is_some());
        assert!(s.active().unwrap().doc.layer(l2).unwrap().anim_puppet.is_some());

        // 2. layer.mergeLayers auto-routes when any selected layer has active anim_puppet.
        s.execute("layer.select", json!({"layers": [l1.0, l2.0]})).unwrap();
        let past_ml = s.active().unwrap().history.past_len();
        let ml_res = s.execute("layer.mergeLayers", json!({})).unwrap();
        assert_eq!(s.active().unwrap().history.past_len(), past_ml + 1, "mergeLayers must be 1 Undo step");
        assert_eq!(ml_res["uniqueCels"], 2, "mergeLayers must deduplicate held puppet spans into 2 unique cels");
        let ml_id = LayerId(ml_res["layer"].as_u64().unwrap());
        verify_baked_video(&s, ml_id, "mergeLayers");
        assert!(s.undo());
        assert_eq!(s.active().unwrap().history.past_len(), past_ml);
        assert!(s.active().unwrap().doc.layer(l1).is_some());
        assert!(s.active().unwrap().doc.layer(l2).unwrap().anim_puppet.is_some());

        // 3. layer.mergeGroup auto-routes when a visible descendant has active anim_puppet.
        s.execute("layer.select", json!({"layers": [l1.0, l2.0]})).unwrap();
        let grp_id = LayerId(s.execute("layer.groupLayers", json!({"name": "PuppetGroup"})).unwrap()["layer"].as_u64().unwrap());
        s.execute("layer.select", json!({"layer": grp_id.0})).unwrap();
        let past_mg = s.active().unwrap().history.past_len();
        let mg_res = s.execute("layer.mergeGroup", json!({"layer": grp_id.0})).unwrap();
        assert_eq!(mg_res["layer"], grp_id.0);
        assert_eq!(s.active().unwrap().history.past_len(), past_mg + 1, "mergeGroup must be 1 Undo step");
        verify_baked_video(&s, grp_id, "mergeGroup");
        assert!(s.undo());
        assert_eq!(s.active().unwrap().history.past_len(), past_mg);
        assert!(s.active().unwrap().doc.layer(grp_id).unwrap().is_group());
        assert!(s.active().unwrap().doc.layer(l2).unwrap().anim_puppet.is_some());
    }
}
