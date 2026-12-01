//! 2D animation cycle C commands: baking visible layers into frames or new animation layers,
//! safe animated/static layer toggling, and direct shape/path rasterization onto raster cels.

use std::collections::BTreeSet;

use photocraft_algo::selection as sel;
use photocraft_color::{BlendMode, PixelFormat};
use photocraft_doc::{Cel, CelId, Document, Layer, LayerContent, LayerId, VideoData};
use photocraft_geom::Rect;
use photocraft_raster::Surface;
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
fn prepare_bake_doc(doc: &Document, exclude_target: Option<LayerId>) -> Result<(Document, Vec<LayerId>)> {
    let mut source_ids = Vec::new();
    let mut hide_in_tmp = Vec::new();
    for (path, _, layer) in doc.walk() {
        if layer.is_group() {
            continue;
        }
        if is_included_in_bake(doc, &path, layer, exclude_target) {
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
        let (tmp, source_ids) = prepare_bake_doc(doc, Some(id))?;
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
        let (tmp, source_ids) = prepare_bake_doc(doc, None)?;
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

macro_rules! spec {
    ($id:expr, $label:expr, $params:expr, $en:expr, $run:expr) => {
        CommandSpec { id: $id, label: $label, menu: &[], shortcut: None, params: $params, enabled: $en, journal: true, run: $run }
    };
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        spec!("animation.cel.bake", "Record Visible into Frame", r#"{"hideSources":bool=false} → {layer, frame, cel}"#, has_video, |s, p| cel_bake(s, p)),
        spec!(
            "animation.layer.fromVisible",
            "Layer from Visible",
            r#"{"name":str?, "hideSources":bool=false} → {layer, frame}"#,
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
}
