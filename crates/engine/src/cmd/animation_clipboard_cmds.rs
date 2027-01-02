//! Frame clipboard, range manipulation, and frame insertion/deletion commands for 2D animation.
//!
//! Commands here are driven by the Timeline strip context menu, multi-frame drag, and agents;
//! they carry no menu path so `cargo xtask parity` excludes them.

use photocraft_color::{ColorMode, SampleType};
use photocraft_doc::{
    Cel, CelId, DocId, Document, FrameOverride, Layer, LayerContent, LayerId, LayerMotion, LayerMotionClip, LayerPuppet, LayerPuppetClip, Size, Surface,
    VideoData,
};
use serde_json::{Value, json};

use crate::animation_cmds::{
    clear_frames_layer_keys, cycle_layer_keys, has_video_or_keyed, layer_has_keyframes, reverse_layer_keys, ripple_delete_indices_layer_keys,
    ripple_delete_layer_keys, ripple_insert_layer_keys, ripple_linked_keyed_layers_delete, ripple_linked_keyed_layers_delete_indices,
    ripple_linked_keyed_layers_insert,
};
use crate::commands::CommandSpec;
use crate::{EngineError, Result, Session};

const MAX_CYCLE_COUNT: usize = 100;

/// One run of identical exposure copied to [`Session::frame_clipboard`].
#[derive(Clone, Debug)]
pub struct ClipRun {
    pub cel: Option<Cel>,
    pub hold: usize,
}

/// Per-layer motion & puppet keyframe slice stored alongside cel runs in [`FrameClipboard`].
#[derive(Clone, Debug, Default)]
pub struct LayerKeyClip {
    pub motion: Option<LayerMotionClip>,
    pub puppet: Option<LayerPuppetClip>,
    pub span: usize,
}

/// Deep-copied frame runs with source document color & dimension metadata for cross-document paste.
#[derive(Clone, Debug)]
pub struct FrameClipboard {
    pub runs: Vec<ClipRun>,
    pub layer_runs: Vec<(LayerId, Vec<ClipRun>)>,
    pub single_keys: Option<LayerKeyClip>,
    pub layer_keys: Vec<(LayerId, LayerKeyClip)>,
    pub total_frames: usize,
    pub source_doc: DocId,
    pub size: Size,
    pub mode: ColorMode,
    pub depth: SampleType,
    pub icc_profile: Option<std::sync::Arc<Vec<u8>>>,
    pub resolution_dpi: f32,
}

fn bad(cmd: &str, msg: impl Into<String>) -> EngineError {
    EngineError::BadParams { cmd: cmd.into(), msg: msg.into() }
}

fn no_cels() -> EngineError {
    EngineError::BadParams { cmd: "animation".into(), msg: "the active layer has no cels; select an animation layer".into() }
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

fn object_param(cmd: &str, p: &Value) -> Result<()> {
    match p {
        Value::Object(_) | Value::Null => Ok(()),
        _ => Err(bad(cmd, "expected a JSON object")),
    }
}

fn usize_param(cmd: &str, p: &Value, key: &str, max: usize) -> Result<Option<usize>> {
    let Some(v) = p.get(key).filter(|v| !v.is_null()) else { return Ok(None) };
    v.as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .filter(|n| *n <= max)
        .map(Some)
        .ok_or_else(|| bad(cmd, format!("`{key}` must be a whole number from 0 to {max}, got {v}")))
}

fn bool_opt(cmd: &str, p: &Value, key: &str, default: bool) -> Result<bool> {
    match p.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(b)) => Ok(*b),
        Some(v) => Err(bad(cmd, format!("`{key}` must be true or false, got {v}"))),
    }
}

fn resolve_selection(cmd: &str, p: &Value, v_len: usize, cur: usize) -> Result<Vec<usize>> {
    if let Some(arr_val) = p.get("frames").filter(|v| !v.is_null()) {
        let items = arr_val.as_array().ok_or_else(|| bad(cmd, "`frames` must be an array of frame numbers"))?;
        if items.is_empty() || items.len() > photocraft_doc::video::MAX_FRAMES {
            return Err(bad(cmd, format!("`frames` must contain 1..={} frame indices", photocraft_doc::video::MAX_FRAMES)));
        }
        let mut out = Vec::with_capacity(items.len());
        for item in items {
            let idx = item
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .filter(|n| *n < v_len)
                .ok_or_else(|| bad(cmd, format!("frame index {item} is outside the layer's {v_len} frames")))?;
            out.push(idx);
        }
        out.sort_unstable();
        out.dedup();
        return Ok(out);
    }
    let from = usize_param(cmd, p, "from", photocraft_doc::video::MAX_FRAMES)?;
    let to = usize_param(cmd, p, "to", photocraft_doc::video::MAX_FRAMES)?;
    match (from, to) {
        (Some(f), Some(t)) => {
            if f > t || t >= v_len {
                return Err(bad(cmd, format!("invalid frame range {f}..={t} for {v_len} frames")));
            }
            Ok((f..=t).collect())
        }
        (Some(_), None) | (None, Some(_)) => Err(bad(cmd, "`from` and `to` must both be provided")),
        (None, None) => {
            if cur >= v_len {
                return Err(bad(cmd, format!("frame {cur} is outside the layer's {v_len} frames")));
            }
            Ok(vec![cur])
        }
    }
}

fn build_runs(v: &VideoData, selected: &[usize]) -> Vec<ClipRun> {
    let mut runs: Vec<ClipRun> = Vec::new();
    let mut prev_id: Option<CelId> = None;
    for &idx in selected {
        let id = v.cel_at(idx).unwrap_or(CelId::EMPTY);
        if prev_id == Some(id)
            && let Some(last) = runs.last_mut()
        {
            last.hold = last.hold.saturating_add(1);
            continue;
        }
        let cel = if id.is_empty() { None } else { v.cel(id).cloned() };
        runs.push(ClipRun { cel, hold: 1 });
        prev_id = Some(id);
    }
    runs
}

fn extract_layer_key_clip(layer: &Layer, selected: &[usize]) -> Option<LayerKeyClip> {
    let &first = selected.first()?;
    let last = selected.last().copied().unwrap_or(first);
    let from_u32 = u32::try_from(first).unwrap_or(u32::MAX);
    let to_u32 = u32::try_from(last).unwrap_or(u32::MAX);
    let span = last.saturating_sub(first).saturating_add(1);
    let motion = layer
        .anim_motion
        .as_deref()
        .map(|m| m.extract_range(from_u32, to_u32))
        .filter(|c| !c.is_empty());
    let puppet = layer
        .anim_puppet
        .as_deref()
        .map(|p| p.extract_range(from_u32, to_u32))
        .filter(|c| !c.is_empty());
    if motion.is_some() || puppet.is_some() || layer_has_keyframes(layer) {
        Some(LayerKeyClip { motion, puppet, span })
    } else {
        None
    }
}

fn paste_layer_key_clip(layer: &mut Layer, at: usize, key_clip: &LayerKeyClip, insert: bool) {
    let at_u32 = u32::try_from(at).unwrap_or(u32::MAX);
    let span_u32 = u32::try_from(key_clip.span).unwrap_or(u32::MAX);
    if let Some(mc) = &key_clip.motion {
        let m = layer.anim_motion.get_or_insert_with(|| Box::new(LayerMotion::default()));
        m.paste_range(at_u32, mc, insert, span_u32);
    } else if let Some(m) = layer.anim_motion.as_deref_mut() {
        if insert {
            m.ripple_insert(at_u32, span_u32);
        } else if span_u32 > 0 {
            m.clear_range(at_u32, at_u32.saturating_add(span_u32.saturating_sub(1)));
        }
    }
    if let Some(pc) = &key_clip.puppet {
        let p = layer.anim_puppet.get_or_insert_with(|| Box::new(LayerPuppet::default()));
        p.paste_range(at_u32, pc, insert, span_u32);
    } else if let Some(p) = layer.anim_puppet.as_deref_mut() {
        if insert {
            p.ripple_insert(at_u32, span_u32);
        } else if span_u32 > 0 {
            p.clear_range(at_u32, at_u32.saturating_add(span_u32.saturating_sub(1)));
        }
    }
}

fn build_clipboard(doc: &Document, layer: &Layer, selected: &[usize]) -> FrameClipboard {
    let runs = layer.video.as_ref().map(|v| build_runs(v, selected)).unwrap_or_default();
    let single_keys = extract_layer_key_clip(layer, selected);
    FrameClipboard {
        runs,
        layer_runs: Vec::new(),
        single_keys,
        layer_keys: Vec::new(),
        total_frames: selected.len(),
        source_doc: doc.id,
        size: doc.size,
        mode: doc.mode,
        depth: doc.depth,
        icc_profile: doc.icc_profile.clone(),
        resolution_dpi: doc.resolution_dpi,
    }
}

fn build_multi_clipboard(doc: &Document, targets: &[(LayerId, Vec<usize>)], cmd: &str) -> Result<FrameClipboard> {
    let mut layer_runs = Vec::new();
    let mut layer_keys = Vec::new();
    let mut total_frames = 0usize;
    let tl_len = doc.timeline.as_ref().map_or(1, |t| t.duration.max(1));
    for (lid, frames) in targets {
        let layer = doc.layer(*lid).ok_or(EngineError::NoLayer(*lid))?;
        if let Some(v) = layer.video.as_ref() {
            for &f in frames {
                if f >= v.len() {
                    return Err(bad(cmd, format!("frame {f} is outside the layer's {} frames", v.len())));
                }
            }
            layer_runs.push((*lid, build_runs(v, frames)));
        } else if layer_has_keyframes(layer) {
            for &f in frames {
                if f >= tl_len {
                    return Err(bad(cmd, format!("frame {f} is outside the timeline's {tl_len} frames")));
                }
            }
        } else {
            return Err(no_cels());
        }
        if let Some(kc) = extract_layer_key_clip(layer, frames) {
            layer_keys.push((*lid, kc));
        }
        total_frames = total_frames.max(frames.len());
    }
    let runs = layer_runs.first().map(|(_, r)| r.clone()).unwrap_or_default();
    let single_keys = if targets.len() == 1 { layer_keys.first().map(|(_, k)| k.clone()) } else { None };
    Ok(FrameClipboard {
        runs,
        layer_runs,
        single_keys,
        layer_keys,
        total_frames,
        source_doc: doc.id,
        size: doc.size,
        mode: doc.mode,
        depth: doc.depth,
        icc_profile: doc.icc_profile.clone(),
        resolution_dpi: doc.resolution_dpi,
    })
}

fn copy_cels(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.cel.copy";
    object_param(cmd, p)?;
    let st = s.active().ok_or(EngineError::NoDocument)?;
    let snap = crate::video_cmds::snapshot_for_write(&st.doc);
    if let Some(targets) = crate::animation_cmds::parse_targets_param(cmd, p)? {
        let clip = build_multi_clipboard(&snap, &targets, cmd)?;
        let runs = clip.runs.len();
        let total = clip.total_frames;
        let layers = targets.len();
        s.frame_clipboard = Some(clip);
        return Ok(json!({ "copiedFrames": total, "runs": runs, "layers": layers }));
    }
    let active = st.active_layer.ok_or_else(|| bad(cmd, "select an animation layer"))?;
    let layer = snap.layer(active).ok_or(EngineError::NoLayer(active))?;
    let frame_len = if let Some(v) = layer.video.as_ref() {
        v.len()
    } else if layer_has_keyframes(layer) {
        snap.timeline.as_ref().map_or(1, |t| t.duration.max(1))
    } else {
        return Err(no_cels());
    };
    let cur = snap.timeline.as_ref().map_or(0, |t| t.current).min(frame_len.saturating_sub(1));
    let selected = resolve_selection(cmd, p, frame_len, cur)?;
    let clip = build_clipboard(&snap, layer, &selected);
    let runs = clip.runs.len();
    let total = clip.total_frames;
    s.frame_clipboard = Some(clip);
    Ok(json!({ "copiedFrames": total, "runs": runs }))
}

fn cut_cels(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.cel.cut";
    object_param(cmd, p)?;
    let st = s.active().ok_or(EngineError::NoDocument)?;
    let snap = crate::video_cmds::snapshot_for_write(&st.doc);
    if let Some(targets) = crate::animation_cmds::parse_targets_param(cmd, p)? {
        let clip = build_multi_clipboard(&snap, &targets, cmd)?;
        let runs = clip.runs.len();
        let total = clip.total_frames;
        let layers = targets.len();
        let clear_targets = targets;
        s.edit("Cut Frames", move |doc, _| {
            crate::video_cmds::store(doc);
            let tl_len = doc.timeline.as_ref().map_or(1, |t| t.duration.max(1));
            for (lid, frames) in clear_targets {
                let locks = doc.effective_locks(lid);
                if locks.all || locks.pixels {
                    let name = doc.layer(lid).map_or("layer", |l| l.name.as_str());
                    return Err(EngineError::Other(format!("Could not complete your request because the layer \"{name}\" is locked")));
                }
                let layer = doc.layer_mut(lid).ok_or(EngineError::NoLayer(lid))?;
                if let Some(v) = layer.video.as_mut() {
                    for &idx in &frames {
                        if idx >= v.len() {
                            return Err(bad(cmd, format!("frame {idx} is outside the layer's {} frames", v.len())));
                        }
                        v.delete_cel_at(idx);
                    }
                    v.compact();
                    clear_frames_layer_keys(layer, &frames);
                } else if layer_has_keyframes(layer) {
                    for &idx in &frames {
                        if idx >= tl_len {
                            return Err(bad(cmd, format!("frame {idx} is outside the timeline's {tl_len} frames")));
                        }
                    }
                    clear_frames_layer_keys(layer, &frames);
                } else {
                    return Err(no_cels());
                }
            }
            crate::video_cmds::sync(doc);
            Ok(())
        })?;
        s.frame_clipboard = Some(clip);
        return Ok(json!({ "copiedFrames": total, "runs": runs, "layers": layers }));
    }
    let active = st.active_layer.ok_or_else(|| bad(cmd, "select an animation layer"))?;
    let layer = snap.layer(active).ok_or(EngineError::NoLayer(active))?;
    let frame_len = if let Some(v) = layer.video.as_ref() {
        v.len()
    } else if layer_has_keyframes(layer) {
        snap.timeline.as_ref().map_or(1, |t| t.duration.max(1))
    } else {
        return Err(no_cels());
    };
    let cur = snap.timeline.as_ref().map_or(0, |t| t.current).min(frame_len.saturating_sub(1));
    let selected = resolve_selection(cmd, p, frame_len, cur)?;
    let clip = build_clipboard(&snap, layer, &selected);
    let runs = clip.runs.len();
    let total = clip.total_frames;
    let to_clear = selected.clone();

    s.edit("Cut Frames", move |doc, active_id| {
        crate::video_cmds::store(doc);
        let id = active_id.ok_or(EngineError::NoDocument)?;
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        if let Some(v) = layer.video.as_mut() {
            for &idx in &to_clear {
                if idx >= v.len() {
                    return Err(bad(cmd, format!("frame {idx} is outside the layer's {} frames", v.len())));
                }
            }
            for &idx in &to_clear {
                v.delete_cel_at(idx);
            }
            v.compact();
            clear_frames_layer_keys(layer, &to_clear);
        } else if layer_has_keyframes(layer) {
            clear_frames_layer_keys(layer, &to_clear);
        } else {
            return Err(no_cels());
        }
        crate::video_cmds::sync(doc);
        Ok(())
    })?;
    s.frame_clipboard = Some(clip);
    Ok(json!({ "copiedFrames": total, "runs": runs }))
}

fn adapt_runs_list(s: &Session, clip: &FrameClipboard, raw_runs: &[ClipRun], dest: &Document) -> Result<(Vec<ClipRun>, bool, bool)> {
    let mut runs = raw_runs.to_vec();
    let target_fmt = dest.pixel_format();
    let src_raster_mode = Document::pixel_format_for(clip.mode, clip.depth).mode;
    let color_differs = (src_raster_mode, &clip.icc_profile) != (target_fmt.mode, &dest.icc_profile);
    let depth_differs = clip.depth != target_fmt.sample;
    let mut converted = false;

    if color_differs || depth_differs {
        if color_differs {
            let mut scratch = Document::new("", clip.size, src_raster_mode, clip.depth);
            scratch.icc_profile = clip.icc_profile.clone();
            scratch.resolution_dpi = clip.resolution_dpi;
            let mut run_indices = Vec::new();
            for (idx, run) in runs.iter().enumerate() {
                if let Some(cel) = &run.cel {
                    let mut l = Layer::raster(format!("clip-{idx}"), cel.surface.format());
                    l.content = LayerContent::Raster(cel.surface.clone());
                    scratch.layers.push(l);
                    run_indices.push(idx);
                }
            }
            if !run_indices.is_empty() {
                let profile = crate::color_cmds::document_profile(dest);
                crate::color_cmds::convert_document(&mut scratch, &profile, s.color.settings.intent(), s.color.settings.bpc)?;
                for (layer_idx, run_idx) in run_indices.into_iter().enumerate() {
                    if let Some(layer) = scratch.layers.get(layer_idx)
                        && let Some(surf) = layer.surface()
                        && let Some(Some(cel)) = runs.get_mut(run_idx).map(|r| &mut r.cel)
                    {
                        cel.surface = if surf.format() != target_fmt { surf.convert(target_fmt) } else { surf.clone() };
                    }
                }
                converted = true;
            }
        } else {
            for run in &mut runs {
                if let Some(cel) = &mut run.cel
                    && cel.surface.format() != target_fmt
                {
                    cel.surface = cel.surface.convert(target_fmt);
                    converted = true;
                }
            }
        }
    }

    let mut recentered = false;
    if clip.source_doc != dest.id && clip.size != dest.size {
        let dx = ((i64::from(dest.size.width) - i64::from(clip.size.width)) / 2).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        let dy = ((i64::from(dest.size.height) - i64::from(clip.size.height)) / 2).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        if dx != 0 || dy != 0 {
            for run in &mut runs {
                if let Some(cel) = &mut run.cel
                    && !cel.surface.content_bounds().is_empty()
                {
                    cel.surface = crate::edit_cmds::shifted(&cel.surface, dx, dy);
                    recentered = true;
                }
            }
        }
    }

    Ok((runs, converted, recentered))
}

fn apply_runs_paste_on_video(
    cmd: &str,
    v: &mut VideoData,
    runs: Vec<ClipRun>,
    at: usize,
    replace_mode: bool,
    format: photocraft_color::PixelFormat,
) -> Result<usize> {
    let total: usize = runs.iter().map(|r| r.hold).sum();
    if replace_mode {
        if at.checked_add(total).is_none_or(|n| n > photocraft_doc::video::MAX_FRAMES) {
            return Err(bad(cmd, format!("a video layer is limited to {} frames", photocraft_doc::video::MAX_FRAMES)));
        }
    } else if v.len().checked_add(total).is_none_or(|n| n > photocraft_doc::video::MAX_FRAMES) {
        return Err(bad(cmd, format!("a video layer is limited to {} frames", photocraft_doc::video::MAX_FRAMES)));
    }
    let mut pasted_ids = Vec::with_capacity(total);
    for run in runs {
        let cid = match run.cel {
            Some(cel) => v.push_cel(cel),
            None => CelId::EMPTY,
        };
        for _ in 0..run.hold {
            pasted_ids.push(cid);
        }
    }
    if replace_mode {
        let needed = at.saturating_add(total);
        if needed > v.len() {
            v.resize(needed, format);
        }
        for (offset, cid) in pasted_ids.into_iter().enumerate() {
            if let Some(slot) = v.exposure.get_mut(at + offset) {
                *slot = cid;
            }
        }
        v.compact();
        v.touch();
    } else {
        let pos = at.min(v.len());
        v.exposure.splice(pos..pos, pasted_ids);
        if let Some(orig) = &mut v.original_frames {
            let insert_at = pos.min(orig.len());
            orig.splice(insert_at..insert_at, std::iter::repeat_n(Surface::new(format), total));
        }
        v.touch();
    }
    Ok(total)
}

fn paste_multi_layers(s: &mut Session, cmd: &str, clip: &FrameClipboard, at: usize, replace_mode: bool) -> Result<Value> {
    let mut adapted = Vec::with_capacity(clip.layer_runs.len());
    let mut converted = false;
    let mut recentered = false;
    {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        for (lid, runs) in &clip.layer_runs {
            let (r, c, rc) = adapt_runs_list(s, clip, runs, &st.doc)?;
            converted |= c;
            recentered |= rc;
            adapted.push((*lid, r));
        }
    }
    let layer_keys = clip.layer_keys.clone();
    let mut pasted_layers = 0usize;
    let total_pasted = clip.total_frames;
    s.edit("Paste Frames", move |doc, _| {
        crate::video_cmds::store(doc);
        let format = doc.pixel_format();
        let mut video_pasted_ids = Vec::new();
        for (lid, runs) in adapted {
            let locks = doc.effective_locks(lid);
            if locks.all || locks.pixels {
                continue;
            }
            let Some(v) = doc.layer_mut(lid).and_then(|l| l.video.as_mut()) else {
                continue;
            };
            apply_runs_paste_on_video(cmd, v, runs, at, replace_mode, format)?;
            video_pasted_ids.push(lid);
            pasted_layers += 1;
        }
        for (lid, key_clip) in &layer_keys {
            let locks = doc.effective_locks(*lid);
            if locks.all || locks.pixels {
                continue;
            }
            if let Some(layer) = doc.layer_mut(*lid) {
                paste_layer_key_clip(layer, at, key_clip, !replace_mode);
                if !video_pasted_ids.contains(lid) {
                    pasted_layers += 1;
                }
            }
        }
        if pasted_layers == 0 {
            return Err(bad(cmd, "none of the copied animation or keyframed layers exist or are unlocked"));
        }
        let max_len = if doc.has_video_layers() {
            crate::video_cmds::max_video_len(doc).max(1)
        } else {
            let cur_dur = doc.timeline.as_ref().map_or(1, |t| t.duration.max(1));
            if replace_mode {
                cur_dur.max(at.saturating_add(total_pasted))
            } else {
                cur_dur.saturating_add(total_pasted).min(photocraft_doc::video::MAX_FRAMES)
            }
        };
        if let Some(t) = &mut doc.timeline {
            crate::video_cmds::grow_duration(t, max_len);
            t.current = at.min(t.duration.saturating_sub(1));
            t.clamp();
        }
        if doc.has_video_layers() {
            crate::video_cmds::sync_other_video_lengths(doc, max_len);
        }
        crate::video_cmds::sync(doc);
        Ok(())
    })?;
    Ok(json!({
        "at": at,
        "pastedFrames": total_pasted,
        "layers": pasted_layers,
        "mode": if replace_mode { "replace" } else { "insert" },
        "converted": converted,
        "recentered": recentered,
    }))
}

fn paste_cels(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.cel.paste";
    object_param(cmd, p)?;
    let mode = match p.get("mode") {
        None | Some(Value::Null) => "insert",
        Some(Value::String(m)) if m == "insert" || m == "replace" => m.as_str(),
        Some(v) => return Err(bad(cmd, format!("`mode` must be \"insert\" or \"replace\", got {v}"))),
    };
    let requested_at = usize_param(cmd, p, "at", photocraft_doc::video::MAX_FRAMES)?;
    let clip = s.frame_clipboard.clone().ok_or_else(|| bad(cmd, "the frame clipboard is empty"))?;
    if clip.total_frames == 0 || clip.total_frames > photocraft_doc::video::MAX_FRAMES {
        return Err(bad(cmd, "invalid frame clipboard size"));
    }
    let multi_count = clip.layer_runs.len().max(clip.layer_keys.len());
    if multi_count > 1 || (clip.layer_runs.len() == 1 && !clip.layer_keys.is_empty() && clip.layer_keys[0].0 != clip.layer_runs[0].0) {
        let at_default = {
            let st = s.active().ok_or(EngineError::NoDocument)?;
            let len = st.doc.timeline.as_ref().map_or(1, |t| t.duration.max(1));
            st.doc.timeline.as_ref().map_or(0, |t| t.current).min(len - 1)
        };
        let at = requested_at.unwrap_or(at_default);
        return paste_multi_layers(s, cmd, &clip, at, mode == "replace");
    }

    let (runs, converted, recentered, at_default, frame_len, is_video_active) = {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        let active_id = st.active_layer.ok_or_else(|| bad(cmd, "select an animation layer"))?;
        let layer = st.doc.layer(active_id).ok_or(EngineError::NoLayer(active_id))?;
        if let Some(v) = layer.video.as_ref() {
            let cur = st.doc.timeline.as_ref().map_or(0, |t| t.current).min(v.len().saturating_sub(1));
            let (runs, converted, recentered) = adapt_runs_list(s, &clip, &clip.runs, &st.doc)?;
            (runs, converted, recentered, cur, v.len(), true)
        } else if layer_has_keyframes(layer) || clip.single_keys.is_some() {
            let len = st.doc.timeline.as_ref().map_or(1, |t| t.duration.max(1));
            let cur = st.doc.timeline.as_ref().map_or(0, |t| t.current).min(len - 1);
            (Vec::new(), false, false, cur, len, false)
        } else {
            return Err(no_cels());
        }
    };
    let at = requested_at.unwrap_or(at_default);
    if mode == "insert" {
        if at > frame_len {
            return Err(bad(cmd, format!("frame {at} is outside the layer's {frame_len} frames")));
        }
        if frame_len.checked_add(clip.total_frames).is_none_or(|n| n > photocraft_doc::video::MAX_FRAMES) {
            return Err(bad(cmd, format!("a video layer is limited to {} frames", photocraft_doc::video::MAX_FRAMES)));
        }
    } else if at.checked_add(clip.total_frames).is_none_or(|n| n > photocraft_doc::video::MAX_FRAMES) {
        return Err(bad(cmd, format!("a video layer is limited to {} frames", photocraft_doc::video::MAX_FRAMES)));
    }

    let total_pasted = clip.total_frames;
    let replace_mode = mode == "replace";
    let single_keys = clip.single_keys.clone();
    s.edit("Paste Frames", move |doc, active_id| {
        crate::video_cmds::store(doc);
        let format = doc.pixel_format();
        let id = active_id.ok_or(EngineError::NoDocument)?;
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        let new_len = if is_video_active {
            let v = layer.video.as_mut().ok_or_else(no_cels)?;
            if !runs.is_empty() {
                apply_runs_paste_on_video(cmd, v, runs, at, replace_mode, format)?;
            }
            if let Some(kc) = &single_keys {
                paste_layer_key_clip(layer, at, kc, !replace_mode);
            }
            layer.video.as_ref().map_or(frame_len, VideoData::len)
        } else {
            if let Some(kc) = &single_keys {
                paste_layer_key_clip(layer, at, kc, !replace_mode);
            } else if !replace_mode {
                ripple_insert_layer_keys(layer, at, total_pasted);
            }
            if replace_mode {
                frame_len.max(at.saturating_add(total_pasted))
            } else {
                frame_len.saturating_add(total_pasted).min(photocraft_doc::video::MAX_FRAMES)
            }
        };

        let mut sync_len = None;
        if let Some(t) = &mut doc.timeline {
            let old = t.duration;
            crate::video_cmds::grow_duration(t, new_len);
            if t.duration > old {
                sync_len = Some(t.duration);
            }
            t.current = at.min(t.duration.saturating_sub(1));
            t.clamp();
        }
        if let Some(len) = sync_len
            && doc.has_video_layers()
        {
            crate::video_cmds::sync_other_video_lengths(doc, len);
        }
        crate::video_cmds::sync(doc);
        Ok(())
    })?;

    Ok(json!({
        "at": at,
        "pastedFrames": total_pasted,
        "mode": mode,
        "converted": converted,
        "recentered": recentered,
    }))
}

struct CrossSlot {
    old_f: usize,
    dest_f: usize,
    cel: Option<photocraft_doc::Cel>,
    orig: Option<Surface>,
    ov: Option<FrameOverride>,
}

struct MovedSlot {
    old_f: usize,
    dest_f: usize,
    cid: CelId,
    orig: Option<Surface>,
    ov: Option<FrameOverride>,
}

fn check_layer_unlocked(doc: &photocraft_doc::Document, lid: LayerId) -> Result<()> {
    let locks = doc.effective_locks(lid);
    if locks.all || locks.position || locks.pixels {
        let name = doc.layer(lid).map_or("layer", |l| l.name.as_str());
        return Err(EngineError::Other(format!("Could not complete your request because the layer \"{name}\" is locked")));
    }
    Ok(())
}

fn ensure_video_cap(v: &mut VideoData, min_len: usize, format: photocraft_color::PixelFormat) {
    if min_len > v.len() {
        let extra = min_len - v.len();
        v.resize(min_len, format);
        if let Some(orig) = &mut v.original_frames {
            orig.extend(std::iter::repeat_n(Surface::new(format), extra));
        }
    }
}

fn clear_video_frames(v: &mut VideoData, frames: &[usize], format: photocraft_color::PixelFormat) {
    for &f in frames {
        if let Some(slot) = v.exposure.get_mut(f) {
            *slot = CelId::EMPTY;
        }
        v.overrides.clear(f);
        if let Some(orig) = &mut v.original_frames
            && f < orig.len()
        {
            orig[f] = Surface::new(format);
        }
    }
}

fn write_video_slot(v: &mut VideoData, idx: usize, cid: CelId, ov: Option<FrameOverride>, orig: Option<Surface>) {
    if let Some(slot) = v.exposure.get_mut(idx) {
        *slot = cid;
    }
    if let Some(o) = ov {
        v.overrides.set(idx, o);
    } else {
        v.overrides.clear(idx);
    }
    if let (Some(s), Some(orig_vec)) = (orig, &mut v.original_frames)
        && idx < orig_vec.len()
    {
        orig_vec[idx] = s;
    }
}

fn swap_cross_layer(
    doc: &mut photocraft_doc::Document,
    src_lid: LayerId,
    dst_lid: LayerId,
    src_captured: &[CrossSlot],
    max_dest: usize,
) -> Result<Option<usize>> {
    let format = doc.pixel_format();
    let dst_captured: Vec<CrossSlot> = {
        let v_dst = doc.layer_mut(dst_lid).and_then(|l| l.video.as_mut()).ok_or_else(no_cels)?;
        ensure_video_cap(v_dst, max_dest + 1, format);
        src_captured
            .iter()
            .map(|s_item| {
                let cid = v_dst.cel_at(s_item.dest_f).unwrap_or(CelId::EMPTY);
                let cel = if cid.is_empty() { None } else { v_dst.cel(cid).cloned() };
                CrossSlot {
                    old_f: s_item.old_f,
                    dest_f: s_item.dest_f,
                    cel,
                    orig: v_dst.original_frames.as_ref().and_then(|o| o.get(s_item.dest_f).cloned()),
                    ov: v_dst.overrides.at(s_item.dest_f).cloned(),
                }
            })
            .collect()
    };
    let mut last_dest = None;
    {
        let v_dst = doc.layer_mut(dst_lid).and_then(|l| l.video.as_mut()).ok_or_else(no_cels)?;
        for item in src_captured {
            let new_cid = item.cel.clone().map_or(CelId::EMPTY, |c| v_dst.push_cel(c));
            write_video_slot(v_dst, item.dest_f, new_cid, item.ov.clone(), item.orig.clone());
            last_dest = Some(item.dest_f);
        }
        v_dst.compact();
        v_dst.touch();
    }
    {
        let v_src = doc.layer_mut(src_lid).and_then(|l| l.video.as_mut()).ok_or_else(no_cels)?;
        for item in dst_captured {
            let new_cid = item.cel.map_or(CelId::EMPTY, |c| v_src.push_cel(c));
            write_video_slot(v_src, item.old_f, new_cid, item.ov, item.orig);
        }
        v_src.compact();
        v_src.touch();
    }
    Ok(last_dest)
}

fn place_cross_layer(
    doc: &mut photocraft_doc::Document,
    src_lid: LayerId,
    dst_lid: LayerId,
    frames: &[usize],
    src_captured: Vec<CrossSlot>,
    mode: &str,
) -> Result<Option<usize>> {
    let format = doc.pixel_format();
    let max_dest = src_captured.iter().map(|x| x.dest_f).max().unwrap_or(0);
    let min_dest = src_captured.iter().map(|x| x.dest_f).min().unwrap_or(0);
    {
        let v_src = doc.layer_mut(src_lid).and_then(|l| l.video.as_mut()).ok_or_else(no_cels)?;
        clear_video_frames(v_src, frames, format);
        v_src.compact();
        v_src.touch();
    }
    let mut last_dest = None;
    let v_dst = doc.layer_mut(dst_lid).and_then(|l| l.video.as_mut()).ok_or_else(no_cels)?;
    let collision = mode == "insert"
        && src_captured.iter().any(|item| !v_dst.cel_at(item.dest_f).unwrap_or(CelId::EMPTY).is_empty());
    if collision {
        let span = (max_dest - min_dest) + 1;
        ensure_video_cap(v_dst, min_dest, format);
        let mut new_cids = vec![CelId::EMPTY; span];
        for item in &src_captured {
            new_cids[item.dest_f - min_dest] = item.cel.clone().map_or(CelId::EMPTY, |c| v_dst.push_cel(c));
            last_dest = Some(item.dest_f);
        }
        let pos = min_dest.min(v_dst.exposure.len());
        v_dst.exposure.splice(pos..pos, new_cids);
        if let Some(orig_vec) = &mut v_dst.original_frames {
            let mut new_orig: Vec<Surface> = (0..span).map(|_| Surface::new(format)).collect();
            for item in &src_captured {
                if let Some(o) = item.orig.clone() {
                    new_orig[item.dest_f - min_dest] = o;
                }
            }
            let opos = pos.min(orig_vec.len());
            orig_vec.splice(opos..opos, new_orig);
        }
    } else {
        ensure_video_cap(v_dst, max_dest + 1, format);
        for item in src_captured {
            let new_cid = item.cel.map_or(CelId::EMPTY, |c| v_dst.push_cel(c));
            write_video_slot(v_dst, item.dest_f, new_cid, item.ov, item.orig);
            last_dest = Some(item.dest_f);
        }
    }
    v_dst.compact();
    v_dst.touch();
    Ok(last_dest)
}

fn move_frames_cross_layer(
    doc: &mut photocraft_doc::Document,
    cmd: &str,
    src_lid: LayerId,
    dst_lid: LayerId,
    frames: &[usize],
    delta: i64,
    mode: &str,
) -> Result<Option<usize>> {
    check_layer_unlocked(doc, src_lid)?;
    check_layer_unlocked(doc, dst_lid)?;
    let src_captured: Vec<CrossSlot> = {
        let v_src = doc.layer(src_lid).and_then(|l| l.video.as_ref()).ok_or_else(no_cels)?;
        let mut out = Vec::with_capacity(frames.len());
        for &f in frames {
            if f >= v_src.len() {
                return Err(bad(cmd, format!("frame {f} is outside the layer's {} frames", v_src.len())));
            }
            let dest = i64::try_from(f).unwrap_or(i64::MAX).saturating_add(delta);
            if dest < 0 || dest >= photocraft_doc::video::MAX_FRAMES as i64 {
                return Err(bad(cmd, format!("moving frame {f} by {delta} leaves valid frame bounds")));
            }
            let cid = v_src.cel_at(f).unwrap_or(CelId::EMPTY);
            let cel = if cid.is_empty() { None } else { v_src.cel(cid).cloned() };
            out.push(CrossSlot {
                old_f: f,
                dest_f: dest as usize,
                cel,
                orig: v_src.original_frames.as_ref().and_then(|o| o.get(f).cloned()),
                ov: v_src.overrides.at(f).cloned(),
            });
        }
        out
    };
    let max_dest = src_captured.iter().map(|x| x.dest_f).max().unwrap_or(0);
    if mode == "swap" {
        swap_cross_layer(doc, src_lid, dst_lid, &src_captured, max_dest)
    } else {
        place_cross_layer(doc, src_lid, dst_lid, frames, src_captured, mode)
    }
}

fn swap_in_layer(v: &mut VideoData, captured: Vec<MovedSlot>) -> Option<usize> {
    let displaced: Vec<MovedSlot> = captured
        .iter()
        .map(|item| MovedSlot {
            old_f: item.old_f,
            dest_f: item.dest_f,
            cid: v.cel_at(item.dest_f).unwrap_or(CelId::EMPTY),
            orig: v.original_frames.as_ref().and_then(|o| o.get(item.dest_f).cloned()),
            ov: v.overrides.at(item.dest_f).cloned(),
        })
        .collect();
    for d in displaced {
        write_video_slot(v, d.old_f, d.cid, d.ov, d.orig);
    }
    let mut last = None;
    for item in captured {
        write_video_slot(v, item.dest_f, item.cid, item.ov, item.orig);
        last = Some(item.dest_f);
    }
    last
}

fn insert_in_layer(
    v: &mut VideoData,
    frames: &[usize],
    captured: &[MovedSlot],
    min_dest: usize,
    max_dest: usize,
    format: photocraft_color::PixelFormat,
) -> Option<usize> {
    clear_video_frames(v, frames, format);
    let span = (max_dest - min_dest) + 1;
    let mut ins_cids = vec![CelId::EMPTY; span];
    let mut last = None;
    for item in captured {
        ins_cids[item.dest_f - min_dest] = item.cid;
        last = Some(item.dest_f);
    }
    let pos = min_dest.min(v.exposure.len());
    v.exposure.splice(pos..pos, ins_cids);
    if let Some(orig_vec) = &mut v.original_frames {
        let mut ins_orig: Vec<Surface> = (0..span).map(|_| Surface::new(format)).collect();
        for item in captured {
            if let Some(o) = item.orig.clone() {
                ins_orig[item.dest_f - min_dest] = o;
            }
        }
        let opos = pos.min(orig_vec.len());
        orig_vec.splice(opos..opos, ins_orig);
    }
    last
}

fn move_frames_in_layer(
    doc: &mut photocraft_doc::Document,
    cmd: &str,
    lid: LayerId,
    frames: &[usize],
    delta: i64,
    mode: &str,
) -> Result<Option<usize>> {
    check_layer_unlocked(doc, lid)?;
    let format = doc.pixel_format();
    let v = doc.layer_mut(lid).and_then(|l| l.video.as_mut()).ok_or_else(no_cels)?;
    let mut max_dest = 0usize;
    let mut min_dest = usize::MAX;
    for &f in frames {
        if f >= v.len() {
            return Err(bad(cmd, format!("frame {f} is outside the layer's {} frames", v.len())));
        }
        let dest = i64::try_from(f).unwrap_or(i64::MAX).saturating_add(delta);
        if dest < 0 || dest >= photocraft_doc::video::MAX_FRAMES as i64 {
            return Err(bad(cmd, format!("moving frame {f} by {delta} leaves valid frame bounds")));
        }
        max_dest = max_dest.max(dest as usize);
        min_dest = min_dest.min(dest as usize);
    }
    let captured: Vec<MovedSlot> = frames
        .iter()
        .map(|&f| MovedSlot {
            old_f: f,
            dest_f: (f as i64 + delta) as usize,
            cid: v.cel_at(f).unwrap_or(CelId::EMPTY),
            orig: v.original_frames.as_ref().and_then(|o| o.get(f).cloned()),
            ov: v.overrides.at(f).cloned(),
        })
        .collect();
    ensure_video_cap(v, max_dest + 1, format);
    let collision = mode == "insert"
        && captured
            .iter()
            .any(|item| !frames.contains(&item.dest_f) && !v.cel_at(item.dest_f).unwrap_or(CelId::EMPTY).is_empty());
    let last = if mode == "swap" {
        swap_in_layer(v, captured)
    } else if collision {
        insert_in_layer(v, frames, &captured, min_dest, max_dest, format)
    } else {
        clear_video_frames(v, frames, format);
        let mut last_d = None;
        for item in captured {
            write_video_slot(v, item.dest_f, item.cid, item.ov, item.orig);
            last_d = Some(item.dest_f);
        }
        last_d
    };
    v.compact();
    v.touch();
    Ok(last)
}

fn move_selection_by_delta(s: &mut Session, cmd: &str, p: &Value, delta: i64) -> Result<Value> {
    if delta.unsigned_abs() > photocraft_doc::video::MAX_FRAMES as u64 {
        return Err(bad(cmd, "`delta` is out of range"));
    }
    let target_layer = p.get("targetLayer").and_then(Value::as_u64).map(LayerId);
    let mode = p.get("mode").and_then(Value::as_str).unwrap_or("replace").to_owned();
    if delta == 0 && target_layer.is_none() {
        return Ok(json!({ "moved": false, "delta": 0 }));
    }
    let active_id = s.active().and_then(|st| st.active_layer).unwrap_or(LayerId(0));
    let targets = crate::animation_cmds::resolve_multi_targets(cmd, p, active_id)?
        .ok_or_else(|| bad(cmd, "`targets` or `frames` is required when `delta` is given"))?;

    s.edit("Move Selected Frames", move |doc, _| {
        crate::video_cmds::store(doc);
        let mut layers_updated = 0usize;
        let mut last_dest = None;
        if let Some(dst_lid) = target_layer
            && targets.len() == 1
            && targets[0].0 != dst_lid
        {
            last_dest = move_frames_cross_layer(doc, cmd, targets[0].0, dst_lid, &targets[0].1, delta, &mode)?;
            layers_updated = 2;
        } else {
            for (lid, frames) in targets {
                last_dest = move_frames_in_layer(doc, cmd, lid, &frames, delta, &mode)?;
                layers_updated += 1;
            }
        }
        let max_len = crate::video_cmds::max_video_len(doc).max(1);
        if let Some(t) = &mut doc.timeline {
            crate::video_cmds::grow_duration(t, max_len);
            if let Some(dest) = last_dest {
                t.current = dest.min(t.duration.saturating_sub(1));
            }
            t.clamp();
        }
        crate::video_cmds::sync_other_video_lengths(doc, max_len);
        crate::video_cmds::sync(doc);
        Ok(json!({ "moved": true, "delta": delta, "layersUpdated": layers_updated }))
    })
}

fn move_range(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.range.move";
    if !matches!(p, Value::Object(_)) {
        return Err(bad(cmd, "expected a JSON object"));
    }
    if let Some(delta) = p.get("delta").and_then(Value::as_i64) {
        return move_selection_by_delta(s, cmd, p, delta);
    }
    let from = usize_param(cmd, p, "from", photocraft_doc::video::MAX_FRAMES)?.ok_or_else(|| bad(cmd, "`from` is required"))?;
    let to = usize_param(cmd, p, "to", photocraft_doc::video::MAX_FRAMES)?.ok_or_else(|| bad(cmd, "`to` is required"))?;
    let target = usize_param(cmd, p, "target", photocraft_doc::video::MAX_FRAMES)?.ok_or_else(|| bad(cmd, "`target` is required"))?;
    if from > to {
        return Err(bad(cmd, format!("invalid range {from}..={to}")));
    }

    let v_len = {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        let active_id = st.active_layer.ok_or_else(|| bad(cmd, "select an animation layer"))?;
        let layer = st.doc.layer(active_id).ok_or(EngineError::NoLayer(active_id))?;
        let v = layer.video.as_ref().ok_or_else(no_cels)?;
        v.len()
    };
    if to >= v_len || target > v_len {
        return Err(bad(cmd, format!("range {from}..={to} / target {target} is outside {v_len} frames")));
    }
    if (from..=to + 1).contains(&target) {
        return Ok(json!({ "from": from, "to": to, "target": target, "moved": false }));
    }

    let span = to - from + 1;
    let insert_at = if target > to { target - span } else { target };
    s.edit("Move Frame Range", move |doc, active_id| {
        crate::video_cmds::store(doc);
        let id = active_id.ok_or(EngineError::NoDocument)?;
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        let v = layer.video.as_mut().ok_or_else(no_cels)?;
        if to >= v.len() || target > v.len() {
            return Err(bad(cmd, "range moved out of bounds"));
        }
        let moved: Vec<CelId> = v.exposure.drain(from..=to).collect();
        let pos = insert_at.min(v.exposure.len());
        v.exposure.splice(pos..pos, moved);
        if let Some(orig) = &mut v.original_frames
            && to < orig.len()
        {
            let moved_orig: Vec<Surface> = orig.drain(from..=to).collect();
            let opos = insert_at.min(orig.len());
            orig.splice(opos..opos, moved_orig);
        }
        v.touch();
        if let Some(t) = &mut doc.timeline {
            t.current = pos.min(t.duration.saturating_sub(1));
            t.clamp();
        }
        crate::video_cmds::sync(doc);
        Ok(())
    })?;

    Ok(json!({ "from": from, "to": to, "target": insert_at, "moved": true }))
}

fn insert_frames_on_video(v: &mut VideoData, pos: usize, count: usize, format: photocraft_color::PixelFormat) {
    let at = pos.min(v.len());
    v.insert_frames_at(at, count, format);
    if let Some(orig) = &mut v.original_frames {
        let opos = at.min(orig.len());
        orig.splice(opos..opos, std::iter::repeat_n(Surface::new(format), count));
    }
}

fn delete_indices_desc(v: &mut VideoData, indices_asc: &[usize]) -> usize {
    let valid: Vec<usize> = indices_asc.iter().copied().filter(|&i| i < v.len()).collect();
    if valid.is_empty() {
        return 0;
    }
    let mut deleted = 0usize;
    if valid.len() >= v.len() {
        for &idx in valid.iter().skip(1).rev() {
            v.remove_frames_at(idx, 1);
            if let Some(orig) = &mut v.original_frames
                && idx < orig.len()
            {
                orig.remove(idx);
            }
            deleted += 1;
        }
        v.delete_cel_at(0);
        v.compact();
    } else {
        for idx in valid.into_iter().rev() {
            v.remove_frames_at(idx, 1);
            if let Some(orig) = &mut v.original_frames
                && idx < orig.len()
            {
                orig.remove(idx);
            }
            deleted += 1;
        }
    }
    deleted
}

fn delete_range_on_video(v: &mut VideoData, at: usize, removable: usize) -> usize {
    if at >= v.len() || v.len() <= 1 || removable == 0 {
        return 0;
    }
    let rem = removable.min(v.len() - at).min(v.len() - 1);
    if rem == 0 {
        return 0;
    }
    v.remove_frames_at(at, rem);
    if let Some(orig) = &mut v.original_frames {
        for _ in 0..rem {
            if at < orig.len() {
                orig.remove(at);
            }
        }
    }
    rem
}

fn insert_frames(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.frame.insert";
    object_param(cmd, p)?;
    let requested = usize_param(cmd, p, "at", photocraft_doc::video::MAX_FRAMES)?;
    let count = usize_param(cmd, p, "count", photocraft_doc::video::MAX_INSERTED_FRAMES)?.unwrap_or(1);
    if count == 0 || count > photocraft_doc::video::MAX_INSERTED_FRAMES {
        return Err(bad(cmd, format!("`count` must be 1..={}", photocraft_doc::video::MAX_INSERTED_FRAMES)));
    }
    let before = bool_opt(cmd, p, "before", false)?;
    let linked = bool_opt(cmd, p, "linked", false)?;

    s.edit("Insert Blank Frame(s)", move |doc, active_id| {
        crate::video_cmds::store(doc);
        let format = doc.pixel_format();
        let cur = doc.timeline.as_ref().map_or(0, |t| t.current);
        let id = active_id.ok_or(EngineError::NoDocument)?;
        let active_is_group = doc.layer(id).is_some_and(|l| l.video.is_none() && l.is_group());
        let group_targets = if active_is_group { crate::animation_cmds::group_unlocked_video_layers(doc, id) } else { Vec::new() };
        if active_is_group && group_targets.is_empty() {
            return Err(bad(cmd, "folder contains no unlocked animation layers"));
        }
        let active_len = if active_is_group {
            group_targets
                .iter()
                .filter_map(|&tid| doc.layer(tid).and_then(|l| l.video.as_ref()).map(VideoData::len))
                .max()
                .unwrap_or(1)
        } else if let Some(v) = doc.layer(id).and_then(|l| l.video.as_ref()) {
            v.len()
        } else if doc.layer(id).is_some_and(layer_has_keyframes) {
            doc.timeline.as_ref().map_or(1, |t| t.duration.max(1))
        } else {
            return Err(no_cels());
        };
        let base = requested.unwrap_or(cur);
        if base > active_len {
            return Err(bad(cmd, format!("frame {base} is outside the layer's {active_len} frames")));
        }
        let pos = if before { base.min(active_len) } else { base.saturating_add(1).min(active_len) };

        let targets = if linked && !active_is_group {
            crate::animation_cmds::unlocked_video_layers(doc, id)
        } else if active_is_group {
            group_targets
        } else {
            vec![id]
        };
        let mut active_now = active_len;
        let mut updated = 0usize;
        for &tid in &targets {
            let Some(layer) = doc.layer_mut(tid) else {
                continue;
            };
            if let Some(v) = layer.video.as_mut() {
                if v.len().checked_add(count).is_none_or(|n| n > photocraft_doc::video::MAX_FRAMES) {
                    return Err(bad(cmd, format!("a video layer is limited to {} frames", photocraft_doc::video::MAX_FRAMES)));
                }
                insert_frames_on_video(v, pos, count, format);
                let new_vlen = v.len();
                ripple_insert_layer_keys(layer, pos, count);
                updated += 1;
                if tid == id {
                    active_now = new_vlen;
                }
            } else if tid == id && layer_has_keyframes(layer) {
                if active_len.checked_add(count).is_none_or(|n| n > photocraft_doc::video::MAX_FRAMES) {
                    return Err(bad(cmd, format!("a timeline is limited to {} frames", photocraft_doc::video::MAX_FRAMES)));
                }
                ripple_insert_layer_keys(layer, pos, count);
                updated += 1;
                active_now = active_len.saturating_add(count);
            } else if !active_is_group && tid == id {
                return Err(no_cels());
            }
        }
        if linked {
            updated += ripple_linked_keyed_layers_insert(doc, &targets, pos, count);
        }

        let max_len = crate::video_cmds::max_video_len(doc).max(active_now).max(1);
        if let Some(t) = &mut doc.timeline {
            crate::video_cmds::grow_duration(t, max_len);
            t.current = pos.min(t.duration.saturating_sub(1));
            t.clamp();
        }
        if doc.has_video_layers() {
            crate::video_cmds::sync_other_video_lengths(doc, max_len);
        }
        crate::video_cmds::sync(doc);
        Ok(json!({ "at": pos, "count": count, "frames": active_now, "linked": linked, "layersUpdated": updated }))
    })
}

fn delete_frames(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.frame.delete";
    object_param(cmd, p)?;
    let linked = bool_opt(cmd, p, "linked", false)?;
    if let Some(targets) = crate::animation_cmds::parse_targets_param(cmd, p)? {
        return s.edit("Delete Frame Slot(s)", move |doc, active_id| {
            crate::video_cmds::store(doc);
            let format = doc.pixel_format();
            let id = active_id.ok_or(EngineError::NoDocument)?;
            let tl_len = doc.timeline.as_ref().map_or(1, |t| t.duration.max(1));
            let mut deleted = 0usize;
            let mut updated = 0usize;
            let mut touched: Vec<LayerId> = Vec::with_capacity(targets.len());
            let mut primary_frames: Vec<usize> = Vec::new();
            for (lid, frames) in targets {
                let locks = doc.effective_locks(lid);
                if locks.all || locks.position || locks.pixels {
                    let name = doc.layer(lid).map_or("layer", |l| l.name.as_str());
                    return Err(EngineError::Other(format!("Could not complete your request because the layer \"{name}\" is locked")));
                }
                if lid == id || primary_frames.is_empty() {
                    primary_frames = frames.clone();
                }
                let layer = doc.layer_mut(lid).ok_or(EngineError::NoLayer(lid))?;
                if let Some(v) = layer.video.as_mut() {
                    if v.len() <= 1 {
                        return Err(bad(cmd, "cannot delete the only remaining frame slot; use Clear Cel Drawing instead"));
                    }
                    for &f in &frames {
                        if f >= v.len() {
                            return Err(bad(cmd, format!("frame {f} is outside the layer's {} frames", v.len())));
                        }
                    }
                    let rem = delete_indices_desc(v, &frames);
                    if rem > 0 {
                        ripple_delete_indices_layer_keys(layer, &frames);
                        updated += 1;
                        deleted = deleted.max(rem);
                    }
                } else if layer_has_keyframes(layer) {
                    if tl_len <= 1 {
                        return Err(bad(cmd, "cannot delete the only remaining frame slot"));
                    }
                    for &f in &frames {
                        if f >= tl_len {
                            return Err(bad(cmd, format!("frame {f} is outside the timeline's {tl_len} frames")));
                        }
                    }
                    ripple_delete_indices_layer_keys(layer, &frames);
                    updated += 1;
                    deleted = deleted.max(frames.len().min(tl_len.saturating_sub(1)));
                } else {
                    return Err(no_cels());
                }
                touched.push(lid);
            }
            if linked && !primary_frames.is_empty() {
                for tid in crate::animation_cmds::unlocked_video_layers(doc, id) {
                    if touched.contains(&tid) {
                        continue;
                    }
                    if let Some(layer) = doc.layer_mut(tid)
                        && let Some(v) = layer.video.as_mut()
                    {
                        let valid: Vec<usize> = primary_frames.iter().copied().filter(|&f| f < v.len()).collect();
                        if !valid.is_empty() && delete_indices_desc(v, &valid) > 0 {
                            ripple_delete_indices_layer_keys(layer, &valid);
                            updated += 1;
                        }
                    }
                    touched.push(tid);
                }
                updated += ripple_linked_keyed_layers_delete_indices(doc, &touched, &primary_frames);
            }
            let max_len = if doc.has_video_layers() {
                crate::video_cmds::max_video_len(doc).max(1)
            } else {
                tl_len.saturating_sub(deleted).max(1)
            };
            if let Some(v_mut) = doc.layer_mut(id).and_then(|l| l.video.as_mut())
                && v_mut.len() < max_len
            {
                v_mut.resize(max_len, format);
            }
            if doc.has_video_layers() {
                crate::video_cmds::sync_other_video_lengths(doc, max_len);
            }
            if let Some(t) = &mut doc.timeline {
                let old = t.duration;
                t.duration = max_len;
                if t.work_end >= old || t.work_end > t.duration {
                    t.work_end = t.duration;
                }
                t.clamp();
            }
            crate::video_cmds::sync(doc);
            let frames_now = doc.layer(id).and_then(|l| l.video.as_ref()).map_or(max_len, VideoData::len);
            Ok(json!({ "deleted": deleted, "frames": frames_now, "duration": max_len, "layersUpdated": updated }))
        });
    }
    let requested = usize_param(cmd, p, "at", photocraft_doc::video::MAX_FRAMES)?;
    let count = usize_param(cmd, p, "count", photocraft_doc::video::MAX_INSERTED_FRAMES)?.unwrap_or(1);
    if count == 0 {
        return Err(bad(cmd, "`count` must be at least 1"));
    }

    s.edit("Delete Frame Slot(s)", move |doc, active_id| {
        crate::video_cmds::store(doc);
        let format = doc.pixel_format();
        let cur = doc.timeline.as_ref().map_or(0, |t| t.current);
        let id = active_id.ok_or(EngineError::NoDocument)?;
        let active_is_group = doc.layer(id).is_some_and(|l| l.video.is_none() && l.is_group());
        let group_targets = if active_is_group { crate::animation_cmds::group_unlocked_video_layers(doc, id) } else { Vec::new() };
        if active_is_group && group_targets.is_empty() {
            return Err(bad(cmd, "folder contains no unlocked animation layers"));
        }
        let active_len = if active_is_group {
            group_targets
                .iter()
                .filter_map(|&tid| doc.layer(tid).and_then(|l| l.video.as_ref()).map(VideoData::len))
                .max()
                .unwrap_or(1)
        } else if let Some(v) = doc.layer(id).and_then(|l| l.video.as_ref()) {
            v.len()
        } else if doc.layer(id).is_some_and(layer_has_keyframes) {
            doc.timeline.as_ref().map_or(1, |t| t.duration.max(1))
        } else {
            return Err(no_cels());
        };
        if active_len <= 1 {
            return Err(bad(cmd, "cannot delete the only remaining frame slot; use Clear Cel Drawing instead"));
        }

        enum DeleteMode {
            Indices(Vec<usize>),
            Range { at: usize, removable: usize },
        }
        let mode = if let Some(arr_val) = p.get("frames").filter(|v| !v.is_null()) {
            let items = arr_val.as_array().ok_or_else(|| bad(cmd, "`frames` must be an array of frame numbers"))?;
            if items.is_empty() || items.len() > photocraft_doc::video::MAX_FRAMES {
                return Err(bad(cmd, format!("`frames` must contain 1..={} frame indices", photocraft_doc::video::MAX_FRAMES)));
            }
            let mut indices = Vec::with_capacity(items.len());
            for item in items {
                let idx = item
                    .as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .filter(|n| *n < active_len)
                    .ok_or_else(|| bad(cmd, format!("frame index {item} is outside the layer's {active_len} frames")))?;
                indices.push(idx);
            }
            indices.sort_unstable();
            indices.dedup();
            DeleteMode::Indices(indices)
        } else {
            let at = requested.unwrap_or(cur);
            if at >= active_len {
                return Err(bad(cmd, format!("frame {at} is outside the layer's {active_len} frames")));
            }
            let removable = count.min(active_len - at).min(active_len - 1);
            if removable == 0 {
                return Err(bad(cmd, "cannot delete the last remaining frame slot"));
            }
            DeleteMode::Range { at, removable }
        };

        let targets = if linked && !active_is_group {
            crate::animation_cmds::unlocked_video_layers(doc, id)
        } else if active_is_group {
            group_targets
        } else {
            vec![id]
        };
        let mut deleted = 0usize;
        let mut updated = 0usize;
        for &tid in &targets {
            let Some(layer) = doc.layer_mut(tid) else {
                continue;
            };
            if let Some(v) = layer.video.as_mut() {
                let removed = match &mode {
                    DeleteMode::Indices(indices) => delete_indices_desc(v, indices),
                    DeleteMode::Range { at, removable } => delete_range_on_video(v, *at, *removable),
                };
                if removed > 0 {
                    match &mode {
                        DeleteMode::Indices(indices) => ripple_delete_indices_layer_keys(layer, indices),
                        DeleteMode::Range { at, .. } => ripple_delete_layer_keys(layer, *at, at.saturating_add(removed.saturating_sub(1))),
                    }
                    updated += 1;
                }
                if tid == id || (active_is_group && removed > deleted) {
                    deleted = removed;
                }
            } else if tid == id && layer_has_keyframes(layer) {
                let removed = match &mode {
                    DeleteMode::Indices(indices) => {
                        ripple_delete_indices_layer_keys(layer, indices);
                        indices.len().min(active_len.saturating_sub(1))
                    }
                    DeleteMode::Range { at, removable } => {
                        ripple_delete_layer_keys(layer, *at, at.saturating_add(removable.saturating_sub(1)));
                        *removable
                    }
                };
                if removed > 0 {
                    updated += 1;
                    deleted = removed;
                }
            } else if !active_is_group && tid == id {
                return Err(no_cels());
            }
        }
        if linked && deleted > 0 {
            match &mode {
                DeleteMode::Indices(indices) => {
                    updated += ripple_linked_keyed_layers_delete_indices(doc, &targets, indices);
                }
                DeleteMode::Range { at, .. } => {
                    updated += ripple_linked_keyed_layers_delete(doc, &targets, *at, at.saturating_add(deleted.saturating_sub(1)));
                }
            }
        }

        let max_len = if doc.has_video_layers() {
            crate::video_cmds::max_video_len(doc).max(1)
        } else {
            active_len.saturating_sub(deleted).max(1)
        };
        if let Some(layer_mut) = doc.layer_mut(id)
            && let Some(v_mut) = &mut layer_mut.video
            && v_mut.len() < max_len
        {
            v_mut.resize(max_len, format);
        }
        if (linked || active_is_group) && doc.has_video_layers() {
            crate::video_cmds::sync_other_video_lengths(doc, max_len);
        }
        if let Some(t) = &mut doc.timeline {
            let old = t.duration;
            t.duration = max_len;
            if t.work_end >= old || t.work_end > t.duration {
                t.work_end = t.duration;
            }
            t.clamp();
        }
        crate::video_cmds::sync(doc);
        let frames_now = doc.layer(id).and_then(|l| l.video.as_ref()).map_or(max_len, VideoData::len);
        Ok(json!({ "deleted": deleted, "frames": frames_now, "duration": max_len, "linked": linked, "layersUpdated": updated }))
    })
}

fn reverse_range(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.range.reverse";
    if !matches!(p, Value::Object(_)) {
        return Err(bad(cmd, "expected a JSON object"));
    }
    if let Some(targets) = crate::animation_cmds::parse_targets_param(cmd, p)? {
        return s.edit("Reverse Frame Range", move |doc, _| {
            crate::video_cmds::store(doc);
            let tl_len = doc.timeline.as_ref().map_or(1, |t| t.duration.max(1));
            let mut layers_updated = 0usize;
            for (lid, frames) in targets {
                check_layer_unlocked(doc, lid)?;
                let from = frames.first().copied().unwrap_or(0);
                let to = frames.last().copied().unwrap_or(from);
                if from >= to {
                    return Err(bad(cmd, "`reverse` needs at least 2 frames (`from < to`)"));
                }
                let layer = doc.layer_mut(lid).ok_or(EngineError::NoLayer(lid))?;
                if let Some(v) = layer.video.as_mut() {
                    if to >= v.len() || !v.reverse(from, to) {
                        return Err(bad(cmd, format!("invalid range {from}..={to} for {} frames", v.len())));
                    }
                    if let Some(orig) = &mut v.original_frames
                        && to < orig.len()
                    {
                        orig[from..=to].reverse();
                    }
                    reverse_layer_keys(layer, from, to);
                } else if layer_has_keyframes(layer) {
                    if to >= tl_len {
                        return Err(bad(cmd, format!("invalid range {from}..={to} for {tl_len} frames")));
                    }
                    reverse_layer_keys(layer, from, to);
                } else {
                    return Err(no_cels());
                }
                layers_updated += 1;
            }
            crate::video_cmds::sync(doc);
            let frames_now = doc.timeline.as_ref().map_or(1, |t| t.duration.max(1));
            Ok(json!({ "layersUpdated": layers_updated, "frames": frames_now }))
        });
    }
    let from = usize_param(cmd, p, "from", photocraft_doc::video::MAX_FRAMES)?.ok_or_else(|| bad(cmd, "`from` is required"))?;
    let to = usize_param(cmd, p, "to", photocraft_doc::video::MAX_FRAMES)?.ok_or_else(|| bad(cmd, "`to` is required"))?;
    if from >= to {
        return Err(bad(cmd, "`reverse` needs at least 2 frames (`from < to`)"));
    }

    s.edit("Reverse Frame Range", move |doc, active_id| {
        crate::video_cmds::store(doc);
        let tl_len = doc.timeline.as_ref().map_or(1, |t| t.duration.max(1));
        let id = active_id.ok_or(EngineError::NoDocument)?;
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        let frames_now = if let Some(v) = layer.video.as_mut() {
            if to >= v.len() || !v.reverse(from, to) {
                return Err(bad(cmd, format!("invalid range {from}..={to} for {} frames", v.len())));
            }
            if let Some(orig) = &mut v.original_frames
                && to < orig.len()
            {
                orig[from..=to].reverse();
            }
            let len = v.len();
            reverse_layer_keys(layer, from, to);
            len
        } else if layer_has_keyframes(layer) {
            if to >= tl_len {
                return Err(bad(cmd, format!("invalid range {from}..={to} for {tl_len} frames")));
            }
            reverse_layer_keys(layer, from, to);
            tl_len
        } else {
            return Err(no_cels());
        };
        crate::video_cmds::sync(doc);
        Ok(json!({ "from": from, "to": to, "frames": frames_now }))
    })
}

fn clone_cels_sequence(v: &mut VideoData, indices: &[usize], count: usize, format: photocraft_color::PixelFormat) -> Vec<CelId> {
    let mut inserted = Vec::with_capacity(indices.len() * (count - 1));
    for _ in 0..(count - 1) {
        let mut prev_old: Option<CelId> = None;
        let mut prev_new = CelId::EMPTY;
        for &idx in indices {
            let old_id = v.cel_at(idx).unwrap_or(CelId::EMPTY);
            if old_id.is_empty() {
                prev_old = Some(CelId::EMPTY);
                prev_new = CelId::EMPTY;
                inserted.push(CelId::EMPTY);
            } else if prev_old == Some(old_id) {
                inserted.push(prev_new);
            } else {
                let cel = v.cel(old_id).cloned().unwrap_or_else(|| Cel::blank(format));
                let new_id = v.push_cel(cel);
                prev_old = Some(old_id);
                prev_new = new_id;
                inserted.push(new_id);
            }
        }
    }
    inserted
}

fn cycle_video_frames(v: &mut VideoData, cmd: &str, frames: &[usize], count: usize, selected_only: bool, format: photocraft_color::PixelFormat) -> Result<()> {
    let from = frames[0];
    let to = *frames.last().unwrap_or(&from);
    if to >= v.len() {
        return Err(bad(cmd, format!("range {from}..={to} is outside {} frames", v.len())));
    }
    let source_indices: Vec<usize> = if selected_only { frames.to_vec() } else { (from..=to).collect() };
    let extra = (count - 1).checked_mul(source_indices.len()).ok_or_else(|| bad(cmd, "cycle length overflows"))?;
    if v.len().checked_add(extra).is_none_or(|n| n > photocraft_doc::video::MAX_FRAMES) {
        return Err(bad(cmd, format!("a video layer is limited to {} frames", photocraft_doc::video::MAX_FRAMES)));
    }
    let inserted = clone_cels_sequence(v, &source_indices, count, format);
    let pos = (to + 1).min(v.exposure.len());
    v.exposure.splice(pos..pos, inserted);
    if let Some(orig) = &mut v.original_frames
        && to < orig.len()
    {
        let mut orig_insert = Vec::with_capacity(extra);
        for _ in 0..(count - 1) {
            for &idx in &source_indices {
                orig_insert.push(orig.get(idx).cloned().unwrap_or_else(|| Surface::new(format)));
            }
        }
        let opos = (to + 1).min(orig.len());
        orig.splice(opos..opos, orig_insert);
    }
    v.touch();
    Ok(())
}

fn cycle_range(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.range.cycle";
    if !matches!(p, Value::Object(_)) {
        return Err(bad(cmd, "expected a JSON object"));
    }
    let mode = match p.get("mode") {
        None | Some(Value::Null) => "fullRange",
        Some(Value::String(m)) if m == "fullRange" || m == "selectedOnly" => m.as_str(),
        Some(v) => return Err(bad(cmd, format!("`mode` must be \"fullRange\" or \"selectedOnly\", got {v}"))),
    };
    let count = usize_param(cmd, p, "count", MAX_CYCLE_COUNT)?.filter(|c| *c >= 2).ok_or_else(|| bad(cmd, format!("`count` must be 2..={MAX_CYCLE_COUNT}")))?;
    let active_id = s.active().and_then(|st| st.active_layer).unwrap_or(LayerId(0));
    if let Some(targets) = crate::animation_cmds::resolve_multi_targets(cmd, p, active_id)? {
        let selected_only = mode == "selectedOnly";
        return s.edit("Cycle Frame Range", move |doc, _| {
            crate::video_cmds::store(doc);
            let format = doc.pixel_format();
            let tl_len = doc.timeline.as_ref().map_or(1, |t| t.duration.max(1));
            let mut layers_updated = 0usize;
            let mut max_keyed_len = tl_len;
            for (lid, frames) in targets {
                check_layer_unlocked(doc, lid)?;
                let from = frames[0];
                let to = *frames.last().unwrap_or(&from);
                let layer = doc.layer_mut(lid).ok_or(EngineError::NoLayer(lid))?;
                if let Some(v) = layer.video.as_mut() {
                    cycle_video_frames(v, cmd, &frames, count, selected_only, format)?;
                    cycle_layer_keys(layer, from, to, count - 1);
                } else if layer_has_keyframes(layer) {
                    if to >= tl_len {
                        return Err(bad(cmd, format!("range {from}..={to} is outside {tl_len} frames")));
                    }
                    let extra = (count - 1).saturating_mul(to.saturating_sub(from).saturating_add(1));
                    if tl_len.checked_add(extra).is_none_or(|n| n > photocraft_doc::video::MAX_FRAMES) {
                        return Err(bad(cmd, format!("a timeline is limited to {} frames", photocraft_doc::video::MAX_FRAMES)));
                    }
                    cycle_layer_keys(layer, from, to, count - 1);
                    max_keyed_len = max_keyed_len.max(tl_len.saturating_add(extra));
                } else {
                    return Err(no_cels());
                }
                layers_updated += 1;
            }
            let max_len = if doc.has_video_layers() {
                crate::video_cmds::max_video_len(doc).max(max_keyed_len).max(1)
            } else {
                max_keyed_len.max(1)
            };
            if let Some(t) = &mut doc.timeline {
                crate::video_cmds::grow_duration(t, max_len);
                t.clamp();
            }
            if doc.has_video_layers() {
                crate::video_cmds::sync_other_video_lengths(doc, max_len);
            }
            crate::video_cmds::sync(doc);
            Ok(json!({ "count": count, "mode": mode, "frames": max_len, "layersUpdated": layers_updated }))
        });
    }
    let from = usize_param(cmd, p, "from", photocraft_doc::video::MAX_FRAMES)?.ok_or_else(|| bad(cmd, "`from` is required"))?;
    let to = usize_param(cmd, p, "to", photocraft_doc::video::MAX_FRAMES)?.ok_or_else(|| bad(cmd, "`to` is required"))?;
    if from > to {
        return Err(bad(cmd, format!("invalid range {from}..={to}")));
    }

    s.edit("Cycle Frame Range", move |doc, active_id| {
        crate::video_cmds::store(doc);
        let format = doc.pixel_format();
        let tl_len = doc.timeline.as_ref().map_or(1, |t| t.duration.max(1));
        let id = active_id.ok_or(EngineError::NoDocument)?;
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        let n = if let Some(v) = layer.video.as_mut() {
            if to >= v.len() {
                return Err(bad(cmd, format!("range {from}..={to} is outside {} frames", v.len())));
            }
            let frames: Vec<usize> = (from..=to).collect();
            cycle_video_frames(v, cmd, &frames, count, false, format)?;
            let len = v.len();
            cycle_layer_keys(layer, from, to, count - 1);
            len
        } else if layer_has_keyframes(layer) {
            if to >= tl_len {
                return Err(bad(cmd, format!("range {from}..={to} is outside {tl_len} frames")));
            }
            let extra = (count - 1).saturating_mul(to.saturating_sub(from).saturating_add(1));
            if tl_len.checked_add(extra).is_none_or(|n| n > photocraft_doc::video::MAX_FRAMES) {
                return Err(bad(cmd, format!("a timeline is limited to {} frames", photocraft_doc::video::MAX_FRAMES)));
            }
            cycle_layer_keys(layer, from, to, count - 1);
            tl_len.saturating_add(extra)
        } else {
            return Err(no_cels());
        };

        let mut sync_len = None;
        if let Some(t) = &mut doc.timeline {
            let old = t.duration;
            crate::video_cmds::grow_duration(t, n);
            if t.duration > old {
                sync_len = Some(t.duration);
            }
        }
        if let Some(len) = sync_len
            && doc.has_video_layers()
        {
            crate::video_cmds::sync_other_video_lengths(doc, len);
        }
        crate::video_cmds::sync(doc);
        Ok(json!({ "from": from, "to": to, "count": count, "frames": n }))
    })
}

macro_rules! spec {
    ($id:expr, $label:expr, $params:expr, $journal:expr, $en:expr, $run:expr) => {
        CommandSpec { id: $id, label: $label, menu: &[], shortcut: None, params: $params, enabled: $en, journal: $journal, run: $run }
    };
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        spec!(
            "animation.cel.copy",
            "Copy Frames",
            r#"{frames?:[usize], from?:usize, to?:usize} → {copiedFrames, runs}"#,
            false,
            has_video_or_keyed,
            |s, p| copy_cels(s, p)
        ),
        spec!(
            "animation.cel.cut",
            "Cut Frames",
            r#"{frames?:[usize], from?:usize, to?:usize} → {copiedFrames, runs}"#,
            true,
            has_video_or_keyed,
            |s, p| cut_cels(s, p)
        ),
        spec!(
            "animation.cel.paste",
            "Paste Frames",
            r#"{at?:current, mode?:"insert"|"replace"} → {at, pastedFrames, mode, converted, recentered}"#,
            true,
            has_video_or_keyed,
            |s, p| paste_cels(s, p)
        ),
        spec!(
            "animation.range.move",
            "Move Frame Range",
            r#"{from?:usize, to?:usize, target?:usize, delta?:i64, frames?:[usize], targets?:[{layer,frames}]} → {moved}"#,
            true,
            has_video,
            |s, p| move_range(s, p)
        ),
        spec!(
            "animation.frame.insert",
            "Insert Blank Frame(s)",
            r#"{at?:current, count?:1, before?:false, linked?:false} → {at, count, frames}"#,
            true,
            crate::animation_cmds::has_video_or_video_group,
            |s, p| insert_frames(s, p)
        ),
        spec!(
            "animation.frame.delete",
            "Delete Frame Slot(s)",
            r#"{at?:current, count?:1, frames?:[usize], linked?:false} → {deleted, frames, duration}"#,
            true,
            crate::animation_cmds::has_video_or_video_group,
            |s, p| delete_frames(s, p)
        ),
        spec!(
            "animation.range.reverse",
            "Reverse Frame Range",
            r#"{from?:usize, to?:usize, targets?:[{layer,frames}]} → {from?, to?, frames}"#,
            true,
            has_video_or_keyed,
            |s, p| reverse_range(s, p)
        ),
        spec!(
            "animation.range.cycle",
            "Cycle Frame Range",
            r#"{from?:usize, to?:usize, frames?:[usize], targets?:[{layer,frames}], count:2..=100, mode?:"fullRange"|"selectedOnly"} → {count, frames}"#,
            true,
            has_video_or_keyed,
            |s, p| cycle_range(s, p)
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use photocraft_doc::LayerId;

    fn session() -> Session {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 32, "height": 32, "background": "transparent"})).unwrap();
        s.execute("timeline.create", json!({"duration": 6, "fps": 12.0})).unwrap();
        s.execute("layer.videoLayers.newBlankVideoLayer", json!({})).unwrap();
        s
    }

    fn layer_id(s: &Session) -> LayerId {
        s.active().unwrap().active_layer.unwrap()
    }

    fn video(s: &Session) -> &VideoData {
        s.active().unwrap().doc.layer(layer_id(s)).unwrap().video.as_ref().unwrap()
    }

    fn paint_frame(s: &mut Session, frame: usize, hex: &str) {
        s.execute("timeline.setFrame", json!({"frame": frame})).unwrap();
        s.execute("select.rect", json!({"x": 4, "y": 4, "width": 8, "height": 8})).unwrap();
        s.execute("edit.fill", json!({"color": hex})).unwrap();
        s.execute("select.deselect", json!({})).unwrap();
    }

    #[test]
    fn copy_cut_and_paste_insert_replace_and_cross_doc_adapt() {
        let mut s = session();
        paint_frame(&mut s, 0, "#ff0000");
        paint_frame(&mut s, 1, "#00ff00");
        let a = video(&s).cel_at(0).unwrap();
        let b = video(&s).cel_at(1).unwrap();
        assert_ne!(a, b);

        let r = s.execute("animation.cel.copy", json!({"from": 0, "to": 1})).unwrap();
        assert_eq!(r["copiedFrames"], 2);

        let r = s.execute("animation.cel.paste", json!({"at": 4, "mode": "replace"})).unwrap();
        assert_eq!(r["pastedFrames"], 2);
        let pasted_a = video(&s).cel_at(4).unwrap();
        let pasted_b = video(&s).cel_at(5).unwrap();
        assert_ne!(pasted_a, a, "paste creates independent CelIds");
        assert_ne!(pasted_b, b, "paste creates independent CelIds");

        let before_len = video(&s).len();
        s.execute("animation.cel.paste", json!({"at": 2, "mode": "insert"})).unwrap();
        assert_eq!(video(&s).len(), before_len + 2);

        s.execute("animation.cel.cut", json!({"frames": [2, 3]})).unwrap();
        assert_eq!(video(&s).cel_at(2), Some(CelId::EMPTY));
        assert_eq!(video(&s).cel_at(3), Some(CelId::EMPTY));

        // Cross-document paste into a 16-bit Grayscale document of different size.
        s.execute("file.new", json!({"width": 64, "height": 64, "mode": "gray", "depth": 16, "background": "transparent"})).unwrap();
        s.execute("timeline.create", json!({"duration": 4, "fps": 12.0})).unwrap();
        s.execute("layer.videoLayers.newBlankVideoLayer", json!({})).unwrap();
        let cross = s.execute("animation.cel.paste", json!({"at": 0, "mode": "replace"})).unwrap();
        assert_eq!(cross["converted"], true);
        assert_eq!(cross["recentered"], true);
        let dst_cel = video(&s).frame(0).unwrap();
        assert_eq!(dst_cel.format().mode, ColorMode::Grayscale);
        assert_eq!(dst_cel.format().sample, SampleType::U16);
    }

    #[test]
    fn move_insert_delete_reverse_and_cycle_behave_cleanly() {
        let mut s = session();
        paint_frame(&mut s, 0, "#ff0000");
        paint_frame(&mut s, 1, "#00ff00");
        paint_frame(&mut s, 2, "#0000ff");
        let (c0, c1, c2) = (video(&s).cel_at(0).unwrap(), video(&s).cel_at(1).unwrap(), video(&s).cel_at(2).unwrap());

        // Move range 0..=1 past index 4 -> [c2, empty, c0, c1, empty, empty]
        s.execute("animation.range.move", json!({"from": 0, "to": 1, "target": 4})).unwrap();
        assert_eq!(&video(&s).exposure[0..4], &[c2, CelId::EMPTY, c0, c1]);

        // Reverse 2..=3 -> swaps c0 and c1
        s.execute("animation.range.reverse", json!({"from": 2, "to": 3})).unwrap();
        assert_eq!(&video(&s).exposure[2..4], &[c1, c0]);

        // Cycle 2..=3 x2 -> appends 2 fresh cloned cels right after index 3
        let before = video(&s).len();
        s.execute("animation.range.cycle", json!({"from": 2, "to": 3, "count": 2})).unwrap();
        assert_eq!(video(&s).len(), before + 2);
        assert_ne!(video(&s).cel_at(4).unwrap(), c1);

        // Insert & delete frames in descending order without panicking.
        s.execute("animation.frame.insert", json!({"at": 0, "count": 2, "before": true})).unwrap();
        let after_ins = video(&s).len();
        s.execute("animation.frame.delete", json!({"frames": [0, 2, 1]})).unwrap();
        assert_eq!(video(&s).len(), after_ins - 3);
    }

    #[test]
    fn clipboard_and_range_commands_reject_hostile_params() {
        let mut s = session();
        assert!(s.execute("animation.cel.paste", json!({})).is_err(), "empty clipboard");
        assert!(s.execute("animation.cel.copy", json!({"frames": []})).is_err());
        assert!(s.execute("animation.cel.copy", json!({"from": 4, "to": 1})).is_err());
        assert!(s.execute("animation.cel.copy", json!({"frames": [999]})).is_err());
        assert!(s.execute("animation.range.move", json!({"from": 2, "to": 1, "target": 0})).is_err());
        assert!(s.execute("animation.range.reverse", json!({"from": 1, "to": 1})).is_err());
        assert!(s.execute("animation.range.cycle", json!({"from": 0, "to": 1, "count": 1})).is_err());
        assert!(s.execute("animation.frame.insert", json!({"count": 0})).is_err());
        assert!(s.execute("animation.frame.delete", json!({"count": 0})).is_err());
        assert!(s.execute("animation.frame.insert", json!({"linked": 42})).is_err());
    }

    #[test]
    fn linked_frame_insert_and_delete_sync_layers_in_one_undo_step() {
        let mut s = session();
        let l1 = layer_id(&s);
        let l2 = LayerId(s.execute("layer.new.layer", json!({"name": "L2"})).unwrap()["layer"].as_u64().unwrap());
        s.execute("layer.select", json!({"layer": l1.0})).unwrap();
        paint_frame(&mut s, 1, "#ff0000");
        s.execute("layer.select", json!({"layer": l2.0})).unwrap();
        paint_frame(&mut s, 1, "#00ff00");
        s.execute("layer.select", json!({"layer": l1.0})).unwrap();
        let c2_before = s.active().unwrap().doc.layer(l2).unwrap().video.as_ref().unwrap().cel_at(1).unwrap();

        let start = video(&s).len();
        s.execute("animation.frame.insert", json!({"at": 1, "count": 2, "before": true, "linked": true})).unwrap();
        assert_eq!(video(&s).len(), start + 2);
        let v2 = s.active().unwrap().doc.layer(l2).unwrap().video.as_ref().unwrap();
        assert_eq!(v2.len(), start + 2);
        assert_eq!(v2.cel_at(3), Some(c2_before), "linked insert shifts downstream cels across all layers");

        assert!(s.undo(), "linked insert uses one undo step");
        assert_eq!(video(&s).len(), start);
        assert_eq!(s.active().unwrap().doc.layer(l2).unwrap().video.as_ref().unwrap().cel_at(1), Some(c2_before));

        s.execute("animation.frame.delete", json!({"at": 0, "count": 1, "linked": true})).unwrap();
        assert_eq!(video(&s).len(), start - 1);
        assert_eq!(s.active().unwrap().doc.layer(l2).unwrap().video.as_ref().unwrap().cel_at(0), Some(c2_before));
    }

    #[test]
    fn pr13_14_15_multilayer_clipboard_disjoint_move_and_cycle_modes() {
        let mut s = session();
        let l1 = layer_id(&s);
        let l2 = LayerId(s.execute("layer.new.layer", json!({"name": "L2"})).unwrap()["layer"].as_u64().unwrap());
        s.execute("layer.select", json!({"layer": l1.0})).unwrap();
        paint_frame(&mut s, 0, "#ff0000");
        paint_frame(&mut s, 2, "#00ff00");
        s.execute("layer.select", json!({"layer": l2.0})).unwrap();
        paint_frame(&mut s, 0, "#0000ff");
        paint_frame(&mut s, 2, "#ffff00");

        let targets = json!([
            { "layer": l1.0, "frames": [0, 2] },
            { "layer": l2.0, "frames": [0, 2] }
        ]);
        // 2D copy & paste across both layers in 1 Undo step.
        let c = s.execute("animation.cel.copy", json!({"targets": targets})).unwrap();
        assert_eq!(c["layers"], 2);
        s.execute("animation.cel.paste", json!({"at": 4, "mode": "replace"})).unwrap();
        assert!(!s.active().unwrap().doc.layer(l1).unwrap().video.as_ref().unwrap().cel_at(4).unwrap().is_empty());
        assert!(!s.active().unwrap().doc.layer(l2).unwrap().video.as_ref().unwrap().cel_at(5).unwrap().is_empty());
        assert!(s.undo());
        assert!(s.active().unwrap().doc.layer(l2).unwrap().video.as_ref().unwrap().cel_at(5).unwrap().is_empty());

        // Disjoint 2D range.move by delta +1 in 1 Undo step.
        let c1_0 = s.active().unwrap().doc.layer(l1).unwrap().video.as_ref().unwrap().cel_at(0).unwrap();
        let c1_2 = s.active().unwrap().doc.layer(l1).unwrap().video.as_ref().unwrap().cel_at(2).unwrap();
        s.execute("animation.range.move", json!({"targets": targets, "delta": 1})).unwrap();
        let v1_moved = s.active().unwrap().doc.layer(l1).unwrap().video.as_ref().unwrap();
        assert_eq!(v1_moved.cel_at(0), Some(CelId::EMPTY));
        assert_eq!(v1_moved.cel_at(1), Some(c1_0));
        assert_eq!(v1_moved.cel_at(3), Some(c1_2));
        assert!(s.undo());
        assert_eq!(s.active().unwrap().doc.layer(l1).unwrap().video.as_ref().unwrap().cel_at(0), Some(c1_0));

        // PR #15 Cycle modes: selectedOnly (no gaps) vs fullRange (with gaps).
        let before_len = video(&s).len();
        s.execute("layer.select", json!({"layer": l1.0})).unwrap();
        s.execute("animation.range.cycle", json!({"frames": [0, 2], "count": 2, "mode": "selectedOnly"})).unwrap();
        assert_eq!(video(&s).len(), before_len + 2, "selectedOnly repeats only 2 selected frames without gap");
        assert!(!video(&s).cel_at(3).unwrap().is_empty());
        assert!(!video(&s).cel_at(4).unwrap().is_empty());
        assert!(s.undo());

        s.execute("animation.range.cycle", json!({"frames": [0, 2], "count": 2, "mode": "fullRange"})).unwrap();
        assert_eq!(video(&s).len(), before_len + 3, "fullRange repeats 0..=2 including empty gap at 1");
        assert!(video(&s).cel_at(4).unwrap().is_empty());
    }

    #[test]
    fn keyframed_adjustment_layer_classified_keyed_selected_and_synced_across_cycle_reverse_and_link_tracks() {
        use photocraft_doc::AnimChannelId;

        let mut s = session();
        let vid_id = layer_id(&s);
        paint_frame(&mut s, 0, "#ff0000");
        paint_frame(&mut s, 1, "#00ff00");
        paint_frame(&mut s, 2, "#0000ff");
        let (c0, c1, c2) = (
            s.active().unwrap().doc.layer(vid_id).unwrap().video.as_ref().unwrap().cel_at(0).unwrap(),
            s.active().unwrap().doc.layer(vid_id).unwrap().video.as_ref().unwrap().cel_at(1).unwrap(),
            s.active().unwrap().doc.layer(vid_id).unwrap().video.as_ref().unwrap().cel_at(2).unwrap(),
        );

        // Add an Exposure adjustment layer and key it at F0 (0.0) and F2 (2.0).
        let adj_id = LayerId(
            s.execute("layer.newAdjustmentLayer.exposure", json!({}))
                .expect("exposure adjustment")["layer"]
                .as_u64()
                .unwrap(),
        );
        s.execute(
            "animation.motion.setKey",
            json!({"layer": adj_id.0, "frame": 0, "channel": "adjExposure", "value": 0.0}),
        )
        .unwrap();
        s.execute(
            "animation.motion.setKey",
            json!({"layer": adj_id.0, "frame": 2, "channel": "adjExposure", "value": 2.0}),
        )
        .unwrap();

        let adj_key = |sess: &Session, f: u32| {
            sess.active()
                .unwrap()
                .doc
                .layer(adj_id)
                .unwrap()
                .anim_motion
                .as_deref()
                .and_then(|m| m.track(AnimChannelId::AdjExposure))
                .and_then(|t| t.key_at(f))
                .map(|k| k.value)
        };

        // 1) Atomic multi-layer Reverse across Video + Adjustment in 1 Undo step.
        let targets = json!([
            { "layer": vid_id.0, "frames": [0, 1, 2] },
            { "layer": adj_id.0, "frames": [0, 1, 2] }
        ]);
        let past_rev = s.active().unwrap().history.past_len();
        s.execute("animation.range.reverse", json!({"targets": targets})).unwrap();
        assert_eq!(s.active().unwrap().history.past_len(), past_rev + 1);
        assert_eq!(&s.active().unwrap().doc.layer(vid_id).unwrap().video.as_ref().unwrap().exposure[0..3], &[c2, c1, c0]);
        assert_eq!(adj_key(&s, 0), Some(2.0));
        assert_eq!(adj_key(&s, 2), Some(0.0));
        assert!(s.undo());
        assert_eq!(&s.active().unwrap().doc.layer(vid_id).unwrap().video.as_ref().unwrap().exposure[0..3], &[c0, c1, c2]);
        assert_eq!(adj_key(&s, 0), Some(0.0));
        assert_eq!(adj_key(&s, 2), Some(2.0));

        // 2) Atomic multi-layer Cycle across Video + Adjustment in 1 Undo step.
        let past_cyc = s.active().unwrap().history.past_len();
        s.execute("animation.range.cycle", json!({"targets": targets, "count": 2, "mode": "fullRange"})).unwrap();
        assert_eq!(s.active().unwrap().history.past_len(), past_cyc + 1);
        assert_eq!(adj_key(&s, 3), Some(0.0));
        assert_eq!(adj_key(&s, 5), Some(2.0));
        assert!(s.undo());
        assert_eq!(adj_key(&s, 3), None);

        // 3) Linked Insert & Delete on Video layer ripples Adjustment keyframes atomically in 1 Undo step.
        s.execute("layer.select", json!({"layer": vid_id.0})).unwrap();
        let past_ins = s.active().unwrap().history.past_len();
        s.execute("animation.frame.insert", json!({"at": 1, "count": 2, "before": true, "linked": true})).unwrap();
        assert_eq!(s.active().unwrap().history.past_len(), past_ins + 1);
        assert_eq!(adj_key(&s, 0), Some(0.0));
        assert_eq!(adj_key(&s, 4), Some(2.0));
        assert!(s.undo());
        assert_eq!(adj_key(&s, 2), Some(2.0));

        let past_del = s.active().unwrap().history.past_len();
        s.execute("animation.frame.delete", json!({"at": 1, "count": 1, "linked": true})).unwrap();
        assert_eq!(s.active().unwrap().history.past_len(), past_del + 1);
        assert_eq!(adj_key(&s, 1), Some(2.0));
        assert!(s.undo());
        assert_eq!(adj_key(&s, 2), Some(2.0));
    }
}
