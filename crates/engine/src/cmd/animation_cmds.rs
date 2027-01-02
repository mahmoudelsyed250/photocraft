//! 2D animation: the x-sheet's cel and exposure commands over the active layer's [`VideoData`].
//!
//! A drawing is a cel; the exposure names the drawing each frame shows, so a hold costs one
//! [`CelId`] per frame and editing a held drawing is one history step. Cel edits record history;
//! navigation and the drawing step do not, as in Photoshop. These commands are dispatched by the
//! Timeline panel and by scripts/agents; they carry no menu path, so `cargo xtask parity` does not
//! list them.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use photocraft_doc::{
    Cel, CelId, CelKind, Document, FrameOverride, Layer, LayerId, LayerMotion, LayerPuppet, PixelFormat, ResolvedVideoFrame, Surface, VideoData, VideoLoop,
    VideoLoopAfterEnd, VideoLoopMode,
};
use serde_json::{Value, json};

use crate::commands::CommandSpec;
use crate::{EngineError, Result, Session};

/// Most drawings `animation.exposureInfo` lists in one reply (a million-frame timeline would
/// otherwise build a huge value).
const MAX_REPORTED_DRAWINGS: usize = 2_000;
/// Most frames one hold may add at once.
const MAX_BY: u64 = 10_000;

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

fn has_any_video(s: &Session) -> std::result::Result<(), String> {
    let Some(st) = s.active() else {
        return Err("no document".into());
    };
    if st.doc.has_video_layers() {
        Ok(())
    } else {
        Err("select an animation layer".into())
    }
}

/// True when `layer` carries any keyframed Layer Motion (transform/FX/adjustment) or Puppet keys.
pub(crate) fn layer_has_keyframes(layer: &Layer) -> bool {
    layer.anim_motion.as_deref().is_some_and(LayerMotion::has_any_keys)
        || layer.anim_puppet.as_deref().is_some_and(LayerPuppet::has_any_keys)
}

pub(crate) fn has_video_or_keyed(s: &Session) -> std::result::Result<(), String> {
    match s.active() {
        Some(st) => match st.active_layer.and_then(|id| st.doc.layer(id)) {
            Some(l) if l.video.is_some() || layer_has_keyframes(l) => Ok(()),
            _ => Err("select an animation or keyframed layer".into()),
        },
        None => Err("no document".into()),
    }
}

pub(crate) fn has_video_or_video_group(s: &Session) -> std::result::Result<(), String> {
    let Some(st) = s.active() else {
        return Err("no document".into());
    };
    let Some(id) = st.active_layer else {
        return Err("select an animation layer or folder".into());
    };
    let Some(l) = st.doc.layer(id) else {
        return Err("select an animation layer or folder".into());
    };
    if l.video.is_some() || layer_has_keyframes(l) {
        return Ok(());
    }
    if l.is_group() && !group_unlocked_video_layers(&st.doc, id).is_empty() {
        return Ok(());
    }
    Err("select an animation layer or folder with animation layers".into())
}

pub(crate) fn unlocked_keyed_non_video_layers(doc: &Document, exclude: &[LayerId]) -> Vec<LayerId> {
    let mut out = Vec::new();
    for (_, _, layer) in doc.walk() {
        if layer.video.is_none() && layer_has_keyframes(layer) && !exclude.contains(&layer.id) {
            let locks = doc.effective_locks(layer.id);
            if !locks.all && !locks.position {
                out.push(layer.id);
            }
        }
    }
    out
}

pub(crate) fn ripple_insert_layer_keys(layer: &mut Layer, at: usize, count: usize) {
    if count == 0 {
        return;
    }
    let at_u32 = u32::try_from(at).unwrap_or(u32::MAX);
    let count_u32 = u32::try_from(count).unwrap_or(u32::MAX);
    if let Some(m) = layer.anim_motion.as_deref_mut() {
        m.ripple_insert(at_u32, count_u32);
    }
    if let Some(p) = layer.anim_puppet.as_deref_mut() {
        p.ripple_insert(at_u32, count_u32);
    }
}

pub(crate) fn ripple_delete_layer_keys(layer: &mut Layer, from: usize, to: usize) {
    if to < from {
        return;
    }
    let from_u32 = u32::try_from(from).unwrap_or(u32::MAX);
    let to_u32 = u32::try_from(to).unwrap_or(u32::MAX);
    if let Some(m) = layer.anim_motion.as_deref_mut() {
        m.ripple_delete(from_u32, to_u32);
    }
    if let Some(p) = layer.anim_puppet.as_deref_mut() {
        p.ripple_delete(from_u32, to_u32);
    }
}

pub(crate) fn ripple_delete_indices_layer_keys(layer: &mut Layer, indices_asc: &[usize]) {
    for &f in indices_asc.iter().rev() {
        ripple_delete_layer_keys(layer, f, f);
    }
}

pub(crate) fn clear_frames_layer_keys(layer: &mut Layer, frames: &[usize]) {
    for &f in frames {
        let f_u32 = u32::try_from(f).unwrap_or(u32::MAX);
        if let Some(m) = layer.anim_motion.as_deref_mut() {
            m.clear_range(f_u32, f_u32);
        }
        if let Some(p) = layer.anim_puppet.as_deref_mut() {
            p.clear_range(f_u32, f_u32);
        }
    }
}

pub(crate) fn duplicate_layer_keys(layer: &mut Layer, frames: &[usize], block_mode: bool, step_n: usize) {
    let Some(&first) = frames.first() else { return };
    let last = frames.last().copied().unwrap_or(first);
    if block_mode {
        let from_u32 = u32::try_from(first).unwrap_or(u32::MAX);
        let to_u32 = u32::try_from(last).unwrap_or(u32::MAX);
        if let Some(m) = layer.anim_motion.as_deref_mut() {
            m.duplicate_range(from_u32, to_u32, true);
        }
        if let Some(p) = layer.anim_puppet.as_deref_mut() {
            p.duplicate_range(from_u32, to_u32, true);
        }
    } else {
        for &f in frames.iter().rev() {
            let f_u32 = u32::try_from(f).unwrap_or(u32::MAX);
            for _ in 0..step_n {
                if let Some(m) = layer.anim_motion.as_deref_mut() {
                    m.duplicate_range(f_u32, f_u32, true);
                }
                if let Some(p) = layer.anim_puppet.as_deref_mut() {
                    p.duplicate_range(f_u32, f_u32, true);
                }
            }
        }
    }
}

pub(crate) fn cycle_layer_keys(layer: &mut Layer, from: usize, to: usize, repeats: usize) {
    if to < from || repeats == 0 {
        return;
    }
    let from_u32 = u32::try_from(from).unwrap_or(u32::MAX);
    let to_u32 = u32::try_from(to).unwrap_or(u32::MAX);
    if let Some(m) = layer.anim_motion.as_deref_mut() {
        m.cycle_range(from_u32, to_u32, repeats, false);
    }
    if let Some(p) = layer.anim_puppet.as_deref_mut() {
        p.cycle_range(from_u32, to_u32, repeats, false);
    }
}

pub(crate) fn reverse_layer_keys(layer: &mut Layer, from: usize, to: usize) {
    if to <= from {
        return;
    }
    let from_u32 = u32::try_from(from).unwrap_or(u32::MAX);
    let to_u32 = u32::try_from(to).unwrap_or(u32::MAX);
    if let Some(m) = layer.anim_motion.as_deref_mut() {
        m.reverse_range(from_u32, to_u32);
    }
    if let Some(p) = layer.anim_puppet.as_deref_mut() {
        p.reverse_range(from_u32, to_u32);
    }
}

pub(crate) fn ripple_linked_keyed_layers_insert(doc: &mut Document, exclude: &[LayerId], at: usize, count: usize) -> usize {
    if count == 0 {
        return 0;
    }
    let ids = unlocked_keyed_non_video_layers(doc, exclude);
    let mut updated = 0usize;
    for tid in ids {
        if let Some(l) = doc.layer_mut(tid) {
            ripple_insert_layer_keys(l, at, count);
            updated += 1;
        }
    }
    updated
}

pub(crate) fn ripple_linked_keyed_layers_delete(doc: &mut Document, exclude: &[LayerId], from: usize, to: usize) -> usize {
    if to < from {
        return 0;
    }
    let ids = unlocked_keyed_non_video_layers(doc, exclude);
    let mut updated = 0usize;
    for tid in ids {
        if let Some(l) = doc.layer_mut(tid) {
            ripple_delete_layer_keys(l, from, to);
            updated += 1;
        }
    }
    updated
}

pub(crate) fn ripple_linked_keyed_layers_delete_indices(doc: &mut Document, exclude: &[LayerId], indices_asc: &[usize]) -> usize {
    if indices_asc.is_empty() {
        return 0;
    }
    let ids = unlocked_keyed_non_video_layers(doc, exclude);
    let mut updated = 0usize;
    for tid in ids {
        if let Some(l) = doc.layer_mut(tid) {
            ripple_delete_indices_layer_keys(l, indices_asc);
            updated += 1;
        }
    }
    updated
}

/// The optional `frame` param: a whole frame number the timeline could hold. The layer's own range
/// is checked per command, where its length is known.
fn frame_param(cmd: &str, p: &Value) -> Result<Option<usize>> {
    let Some(v) = p.get("frame").filter(|v| !v.is_null()) else { return Ok(None) };
    v.as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .filter(|n| *n <= crate::timeline_cmds::MAX_DURATION)
        .map(Some)
        .ok_or_else(|| {
            bad(
                cmd,
                format!("`frame` must be a whole frame number from 0 to {}, got {v}", crate::timeline_cmds::MAX_DURATION),
            )
        })
}

/// The optional `by` (number of frames one command applies at once).
fn by_param(cmd: &str, p: &Value) -> Result<usize> {
    let Some(v) = p.get("by").filter(|v| !v.is_null()) else { return Ok(1) };
    v.as_u64()
        .filter(|n| (1..=MAX_BY).contains(n))
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| bad(cmd, format!("`by` must be a whole number from 1 to {MAX_BY}, got {v}")))
}

/// Optional boolean param (missing or `null` -> `default`; any other non-bool is an error).
fn bool_opt(cmd: &str, p: &Value, key: &str, default: bool) -> Result<bool> {
    match p.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(b)) => Ok(*b),
        Some(v) => Err(bad(cmd, format!("`{key}` must be true or false, got {v}"))),
    }
}

fn object_param(cmd: &str, p: &Value) -> Result<()> {
    match p {
        Value::Object(_) | Value::Null => Ok(()),
        _ => Err(bad(cmd, "expected a JSON object")),
    }
}

fn kind_param(cmd: &str, p: &Value) -> Result<CelKind> {
    let raw = p
        .get("kind")
        .and_then(Value::as_str)
        .ok_or_else(|| bad(cmd, "`kind` must be one of \"key\", \"breakdown\", \"inBetween\""))?;
    match raw {
        "key" => Ok(CelKind::Key),
        "breakdown" => Ok(CelKind::Breakdown),
        "inBetween" | "inbetween" => Ok(CelKind::InBetween),
        _ => Err(bad(cmd, format!("unknown cel kind `{raw}`"))),
    }
}

fn frames_list_param(cmd: &str, p: &Value, v_len: usize) -> Result<Option<Vec<usize>>> {
    let Some(arr) = p.get("frames").filter(|v| !v.is_null()) else { return Ok(None) };
    let items = arr.as_array().ok_or_else(|| bad(cmd, "`frames` must be an array of frame numbers"))?;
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
    Ok(Some(out))
}

/// Per-layer sorted frame target list for 2D multi-layer timeline commands.
pub(crate) type LayerFrameTargets = Vec<(LayerId, Vec<usize>)>;

/// Parses optional `"targets": [{"layer": id, "frames": [usize, ...]}]` for 2D multi-layer operations.
pub(crate) fn parse_targets_param(cmd: &str, p: &Value) -> Result<Option<LayerFrameTargets>> {
    let Some(raw) = p.get("targets").filter(|v| !v.is_null()) else { return Ok(None) };
    let items = raw.as_array().ok_or_else(|| bad(cmd, "`targets` must be an array of {layer, frames}"))?;
    if items.is_empty() || items.len() > 4096 {
        return Err(bad(cmd, "`targets` must be a non-empty array"));
    }
    let mut grouped: BTreeMap<LayerId, BTreeSet<usize>> = BTreeMap::new();
    for entry in items {
        let obj = entry.as_object().ok_or_else(|| bad(cmd, "each target must be an object {layer, frames}"))?;
        let lid = obj
            .get("layer")
            .and_then(Value::as_u64)
            .map(LayerId)
            .ok_or_else(|| bad(cmd, "target `layer` must be a layer id"))?;
        let f_arr = obj
            .get("frames")
            .and_then(Value::as_array)
            .ok_or_else(|| bad(cmd, "target `frames` must be an array of frame numbers"))?;
        if f_arr.is_empty() || f_arr.len() > photocraft_doc::video::MAX_FRAMES {
            return Err(bad(cmd, "target `frames` must be non-empty"));
        }
        let set = grouped.entry(lid).or_default();
        for fval in f_arr {
            let f = fval
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .filter(|&n| n < photocraft_doc::video::MAX_FRAMES)
                .ok_or_else(|| bad(cmd, format!("invalid frame index {fval} in target")))?;
            set.insert(f);
        }
    }
    Ok(Some(grouped.into_iter().map(|(lid, s)| (lid, s.into_iter().collect())).collect()))
}

/// Resolves target `(LayerId, sorted_frames)` from `"targets"`, or `"frames"` on active layer.
pub(crate) fn resolve_multi_targets(cmd: &str, p: &Value, active_id: LayerId) -> Result<Option<LayerFrameTargets>> {
    if let Some(targets) = parse_targets_param(cmd, p)? {
        return Ok(Some(targets));
    }
    let Some(arr) = p.get("frames").filter(|v| !v.is_null()) else { return Ok(None) };
    let items = arr.as_array().ok_or_else(|| bad(cmd, "`frames` must be an array of frame numbers"))?;
    if items.is_empty() || items.len() > photocraft_doc::video::MAX_FRAMES {
        return Err(bad(cmd, format!("`frames` must contain 1..={} frame indices", photocraft_doc::video::MAX_FRAMES)));
    }
    let mut set = BTreeSet::new();
    for item in items {
        let f = item
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n < photocraft_doc::video::MAX_FRAMES)
            .ok_or_else(|| bad(cmd, format!("invalid frame index {item} in `frames`")))?;
        set.insert(f);
    }
    Ok(Some(vec![(active_id, set.into_iter().collect())]))
}

/// Checks pixel+position lock on `layer_id` and returns a clean error if locked.
fn ensure_layer_unlocked(doc: &Document, layer_id: LayerId) -> Result<()> {
    let locks = doc.effective_locks(layer_id);
    if locks.all || locks.pixels || locks.position {
        let name = doc.layer(layer_id).map_or("layer", |l| l.name.as_str());
        return Err(EngineError::Other(format!("Could not complete your request because the layer \"{name}\" is locked")));
    }
    Ok(())
}

/// Deduplicates selected frames sharing the same non-empty contiguous hold run so Hold/Reduce acts once per block.
fn dedup_hold_heads(v: &VideoData, frames_asc: &[usize]) -> Vec<usize> {
    let mut out = Vec::new();
    let mut prev_run_head: Option<(CelId, usize)> = None;
    for &f in frames_asc {
        let Some(cid) = v.cel_at(f) else { continue };
        if cid.is_empty() {
            prev_run_head = None;
            out.push(f);
            continue;
        }
        let mut head = f;
        while head > 0 && v.cel_at(head - 1) == Some(cid) {
            head -= 1;
        }
        if prev_run_head == Some((cid, head)) {
            continue;
        }
        prev_run_head = Some((cid, head));
        out.push(head);
    }
    out
}

fn in_range(cmd: &str, v: &VideoData, frame: usize) -> Result<()> {
    if frame < v.len() {
        Ok(())
    } else {
        Err(bad(cmd, format!("frame {frame} is outside the layer's {} frames", v.len())))
    }
}

fn too_many_frames(cmd: &str) -> EngineError {
    bad(cmd, format!("a video layer is limited to {} frames", photocraft_doc::video::MAX_FRAMES))
}

fn state(v: &VideoData, frame: usize) -> Value {
    json!({"frame": frame, "frames": v.len(), "cels": v.cels.len()})
}

/// Insert a copy of the original footage at `at`, keeping a file-backed track's two stacks aligned.
fn copy_original(v: &mut VideoData, source: usize, at: usize, format: photocraft_doc::PixelFormat) {
    if v.original_frames.is_none() {
        return;
    }
    let Some(original) = &mut v.original_frames else { return };
    let orig = original.get(source).cloned().unwrap_or_else(|| Surface::new(format));
    original.insert(at.min(original.len()), orig);
}

/// Drop `count` entries of a file-backed track's original footage at `at`.
fn trim_original(v: &mut VideoData, at: usize, count: usize) {
    let Some(original) = &mut v.original_frames else { return };
    for _ in 0..count {
        if at < original.len() {
            original.remove(at);
        }
    }
}

/// Edit the active layer's video stack at `frame` (default: the playhead) as one history step,
/// then show the playhead's frame again (or move it when `f` returns a new playhead index).
fn edit_cels_playhead(
    s: &mut Session,
    cmd: &str,
    label: &str,
    p: &Value,
    f: impl FnOnce(&mut VideoData, usize, usize, photocraft_doc::PixelFormat) -> Result<(Value, Option<usize>)>,
) -> Result<Value> {
    object_param(cmd, p)?;
    let requested = frame_param(cmd, p)?;
    let format = s.active().ok_or(EngineError::NoDocument)?.doc.pixel_format();
    s.edit(label, move |doc, active| {
        // Keep paint made on the displayed frame before the stack changes under it.
        crate::video_cmds::store(doc);
        let cur = requested.unwrap_or_else(|| doc.timeline.as_ref().map_or(0, |t| t.current));
        let doc_step = doc.timeline.as_ref().map_or(1, |t| t.step as usize).clamp(1, photocraft_doc::video::MAX_STEP as usize);
        let id = active.ok_or(EngineError::NoDocument)?;
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        let v = layer.video.as_mut().ok_or_else(no_cels)?;
        let (out, next_playhead) = f(v, cur, doc_step, format)?;
        let n = v.len();
        let mut sync_len = None;
        if let Some(t) = &mut doc.timeline {
            let old_duration = t.duration;
            crate::video_cmds::grow_duration(t, n);
            if t.duration > old_duration {
                sync_len = Some(t.duration);
            }
            if let Some(target) = next_playhead {
                t.current = target;
                t.clamp();
            }
        }
        if let Some(len) = sync_len {
            crate::video_cmds::sync_other_video_lengths(doc, len);
        }
        crate::video_cmds::sync(doc);
        Ok(out)
    })
}

fn edit_cels(
    s: &mut Session,
    cmd: &str,
    label: &str,
    p: &Value,
    f: impl FnOnce(&mut VideoData, usize, photocraft_doc::PixelFormat) -> Result<Value>,
) -> Result<Value> {
    edit_cels_playhead(s, cmd, label, p, |v, frame, _step, format| f(v, frame, format).map(|out| (out, None)))
}

/// First slot after `frame`'s contiguous hold block (`(frame + 1).min(v.len())` for empty slots).
fn after_slot(v: &VideoData, frame: usize) -> usize {
    if frame >= v.len() {
        return v.len();
    }
    let Some(id) = v.cel_at(frame) else { return v.len() };
    if id.is_empty() {
        return (frame + 1).min(v.len());
    }
    let mut i = frame + 1;
    while v.cel_at(i) == Some(id) {
        i += 1;
    }
    i.min(v.len())
}

fn insert_cel(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.insertCel";
    object_param(cmd, p)?;
    let after = bool_opt(cmd, p, "after", false)?;
    let use_step = bool_opt(cmd, p, "useStep", false)?;
    let auto_classify = s.auto_classify_new_cels;
    edit_cels_playhead(s, cmd, "Insert Cel", p, move |v, frame, doc_step, format| {
        let count = if use_step { doc_step } else { 1 };
        if v.len().saturating_add(count) > photocraft_doc::video::MAX_FRAMES {
            return Err(too_many_frames(cmd));
        }
        let at = if after { after_slot(v, frame) } else { frame.min(v.len()) };
        let id = v.insert_blank_at(at, format).ok_or_else(|| bad(cmd, format!("frame {frame} is outside the layer's {} frames", v.len())))?;
        if auto_classify {
            let inferred = crate::video_cmds::infer_cel_kind(v, at);
            if let Some(cel) = v.cel_mut(id) {
                cel.kind = inferred;
            }
        }
        if let Some(original) = &mut v.original_frames {
            original.insert(at.min(original.len()), Surface::new(format));
        }
        if count > 1 {
            let extra = (count - 1).min(photocraft_doc::video::MAX_FRAMES.saturating_sub(v.len()));
            v.extend_hold_by(at, extra);
            for _ in 0..extra {
                copy_original(v, at, at + 1, format);
            }
        }
        let move_to = after.then_some(at);
        Ok((json!({"frame": at, "cel": id.0, "frames": v.len(), "cels": v.cels.len()}), move_to))
    })
}

fn duplicate_cel_multi(s: &mut Session, cmd: &str, p: &Value, targets: Vec<(LayerId, Vec<usize>)>, count: usize, mode: &str) -> Result<Value> {
    let block_mode = mode == "block";
    let use_step = bool_opt(cmd, p, "useStep", false)?;
    let format = s.active().ok_or(EngineError::NoDocument)?.doc.pixel_format();
    s.edit("Duplicate Cel(s)", move |doc, _| {
        crate::video_cmds::store(doc);
        let step_n = if use_step {
            doc.timeline.as_ref().map_or(1, |t| t.step as usize).clamp(1, photocraft_doc::video::MAX_STEP as usize)
        } else {
            count
        };
        let mut layers_updated = 0usize;
        let mut duplicated = 0usize;
        let mut last_at = None;
        let mut extra_duration = 0usize;
        let timeline_len = doc.timeline.as_ref().map_or(1, |t| t.duration.max(1));
        for (lid, frames) in targets {
            ensure_layer_unlocked(doc, lid)?;
            let is_video = doc.layer(lid).is_some_and(|l| l.video.is_some());
            if !is_video {
                let is_keyed = doc.layer(lid).is_some_and(layer_has_keyframes);
                if !is_keyed {
                    return Err(no_cels());
                }
                for &f in &frames {
                    if f >= timeline_len {
                        return Err(bad(cmd, format!("frame {f} is outside the timeline's {timeline_len} frames")));
                    }
                }
                let added = if block_mode { frames.len() } else { frames.len().saturating_mul(step_n) };
                if let Some(l) = doc.layer_mut(lid) {
                    duplicate_layer_keys(l, &frames, block_mode, step_n);
                }
                duplicated += added;
                extra_duration = extra_duration.max(added);
                last_at = Some(frames.last().copied().unwrap_or(0) + 1);
                layers_updated += 1;
                continue;
            }
            let v = doc.layer_mut(lid).and_then(|l| l.video.as_mut()).ok_or_else(no_cels)?;
            for &f in &frames {
                in_range(cmd, v, f)?;
            }
            if block_mode {
                let mut cloned_ids = Vec::with_capacity(frames.len());
                let mut prev_src: Option<CelId> = None;
                let mut prev_new = CelId::EMPTY;
                for &f in &frames {
                    let src_id = v.cel_at(f).unwrap_or(CelId::EMPTY);
                    if src_id.is_empty() {
                        prev_src = Some(CelId::EMPTY);
                        prev_new = CelId::EMPTY;
                        cloned_ids.push(CelId::EMPTY);
                    } else if prev_src == Some(src_id) {
                        cloned_ids.push(prev_new);
                    } else {
                        let cel = v.cel(src_id).cloned().unwrap_or_else(|| Cel::blank(format));
                        let nid = v.push_cel(cel);
                        prev_src = Some(src_id);
                        prev_new = nid;
                        cloned_ids.push(nid);
                    }
                }
                if v.len().saturating_add(cloned_ids.len()) > photocraft_doc::video::MAX_FRAMES {
                    return Err(too_many_frames(cmd));
                }
                let insert_at = (frames.last().copied().unwrap_or(0) + 1).min(v.len());
                let added = cloned_ids.len();
                v.exposure.splice(insert_at..insert_at, cloned_ids);
                for (off, &src_f) in frames.iter().enumerate() {
                    copy_original(v, src_f, insert_at + off, format);
                }
                v.touch();
                if let Some(l) = doc.layer_mut(lid) {
                    duplicate_layer_keys(l, &frames, true, step_n);
                }
                duplicated += added;
                last_at = Some(insert_at);
            } else {
                let extra_total = frames.len().saturating_mul(step_n);
                if v.len().saturating_add(extra_total) > photocraft_doc::video::MAX_FRAMES {
                    return Err(too_many_frames(cmd));
                }
                for &f in frames.iter().rev() {
                    let src_id = v.cel_at(f).unwrap_or(CelId::EMPTY);
                    let at = (f + 1).min(v.len());
                    if src_id.is_empty() {
                        v.insert_frames_at(at, step_n, format);
                    } else {
                        let cel = v.cel(src_id).cloned().unwrap_or_else(|| Cel::blank(format));
                        let nid = v.push_cel(cel);
                        v.exposure.splice(at..at, std::iter::repeat_n(nid, step_n));
                    }
                    for _ in 0..step_n {
                        copy_original(v, f, at, format);
                    }
                    duplicated += step_n;
                    last_at = Some(at);
                }
                v.touch();
                if let Some(l) = doc.layer_mut(lid) {
                    duplicate_layer_keys(l, &frames, false, step_n);
                }
            }
            layers_updated += 1;
        }
        if !doc.has_video_layers()
            && extra_duration > 0
            && let Some(t) = &mut doc.timeline
        {
            let target = t.duration.saturating_add(extra_duration).min(photocraft_doc::video::MAX_FRAMES);
            crate::video_cmds::grow_duration(t, target);
        }
        finish_linked_timing(doc, false, last_at);
        Ok(json!({ "duplicated": duplicated, "layersUpdated": layers_updated, "mode": mode }))
    })
}

fn duplicate_cel(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.duplicateCel";
    object_param(cmd, p)?;
    let mode = match p.get("mode") {
        None | Some(Value::Null) => "inPlace",
        Some(Value::String(m)) if m == "inPlace" || m == "block" => m.as_str(),
        Some(v) => return Err(bad(cmd, format!("`mode` must be \"inPlace\" or \"block\", got {v}"))),
    };
    let active_id = s.active().and_then(|st| st.active_layer).unwrap_or(LayerId(0));
    if let Some(targets) = resolve_multi_targets(cmd, p, active_id)? {
        return duplicate_cel_multi(s, cmd, p, targets, 1, mode);
    }
    let after = bool_opt(cmd, p, "after", false)?;
    let use_step = bool_opt(cmd, p, "useStep", false)?;
    let requested = frame_param(cmd, p)?;
    let format = s.active().ok_or(EngineError::NoDocument)?.doc.pixel_format();
    s.edit("Duplicate Cel", move |doc, active| {
        crate::video_cmds::store(doc);
        let frame = requested.unwrap_or_else(|| doc.timeline.as_ref().map_or(0, |t| t.current));
        let doc_step = doc.timeline.as_ref().map_or(1, |t| t.step as usize).clamp(1, photocraft_doc::video::MAX_STEP as usize);
        let count = if use_step { doc_step } else { 1 };
        let id = active.ok_or(EngineError::NoDocument)?;
        ensure_layer_unlocked(doc, id)?;
        let is_video = doc.layer(id).is_some_and(|l| l.video.is_some());
        if !is_video {
            if !doc.layer(id).is_some_and(layer_has_keyframes) {
                return Err(no_cels());
            }
            let tl_len = doc.timeline.as_ref().map_or(1, |t| t.duration.max(1));
            if frame >= tl_len {
                return Err(bad(cmd, format!("frame {frame} is outside the timeline's {tl_len} frames")));
            }
            if let Some(l) = doc.layer_mut(id) {
                duplicate_layer_keys(l, &[frame], false, count);
            }
            if !doc.has_video_layers()
                && let Some(t) = &mut doc.timeline
            {
                let target = t.duration.saturating_add(count).min(photocraft_doc::video::MAX_FRAMES);
                crate::video_cmds::grow_duration(t, target);
            }
            finish_linked_timing(doc, false, after.then_some(frame + 1));
            return Ok(json!({"frame": frame + 1, "duplicated": count, "layersUpdated": 1}));
        }
        let l = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        let v = l.video.as_mut().ok_or_else(no_cels)?;
        in_range(cmd, v, frame)?;
        if v.len().saturating_add(count) > photocraft_doc::video::MAX_FRAMES {
            return Err(too_many_frames(cmd));
        }
        let cel = v.cel_at(frame).and_then(|cid| v.cel(cid)).cloned().ok_or_else(|| bad(cmd, format!("the drawing at frame {frame} is missing")))?;
        let at = if after { after_slot(v, frame) } else { (frame + 1).min(v.len()) };
        copy_original(v, frame, at, format);
        let nid = v.push_cel(cel);
        v.exposure.insert(at, nid);
        if count > 1 {
            let extra = (count - 1).min(photocraft_doc::video::MAX_FRAMES.saturating_sub(v.len()));
            v.extend_hold_by(at, extra);
            for _ in 0..extra {
                copy_original(v, at, at + 1, format);
            }
        }
        v.touch();
        let frames_len = v.len();
        let cels_len = v.cels.len();
        duplicate_layer_keys(l, &[frame], false, count);
        let move_to = after.then_some(at);
        finish_linked_timing(doc, false, move_to);
        Ok(json!({"frame": at, "cel": nid.0, "frames": frames_len, "cels": cels_len}))
    })
}

fn delete_cel(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "animation.deleteCel";
    if !matches!(p, Value::Object(_)) {
        return Err(bad(CMD, "expected a JSON object"));
    }
    if let Some(targets) = parse_targets_param(CMD, p)? {
        return s.edit("Clear Cels", move |doc, _| {
            crate::video_cmds::store(doc);
            let mut cleared = 0usize;
            let mut updated = 0usize;
            for (lid, frames) in targets {
                ensure_layer_unlocked(doc, lid)?;
                let v = doc
                    .layer_mut(lid)
                    .and_then(|l| l.video.as_mut())
                    .ok_or_else(|| EngineError::Other("selected layer is not an animation layer".into()))?;
                for &f in &frames {
                    in_range(CMD, v, f)?;
                }
                for &f in &frames {
                    if v.cel_at(f).is_some_and(|c| !c.is_empty()) {
                        cleared += 1;
                    }
                    let _ = v.delete_cel_at(f);
                }
                v.compact();
                v.touch();
                updated += 1;
            }
            crate::video_cmds::sync(doc);
            Ok(json!({ "cleared": cleared, "layersUpdated": updated }))
        });
    }
    if let Some(arr) = p.get("frames").and_then(Value::as_array) {
        if arr.is_empty() || arr.len() > photocraft_doc::video::MAX_FRAMES {
            return Err(bad(CMD, format!("`frames` must contain 1..={} frame indices", photocraft_doc::video::MAX_FRAMES)));
        }
        let mut frames = Vec::with_capacity(arr.len());
        for v in arr {
            let f = v
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .filter(|&n| n < crate::timeline_cmds::MAX_DURATION)
                .ok_or_else(|| bad(CMD, format!("invalid frame index {v} in `frames`")))?;
            frames.push(f);
        }
        frames.sort_unstable();
        frames.dedup();
        let st = s.active().ok_or(EngineError::NoDocument)?;
        let active_id = st.active_layer.ok_or_else(|| bad(CMD, "select an animation layer"))?;
        let layer = st.doc.layer(active_id).ok_or(EngineError::NoLayer(active_id))?;
        let v_ref = layer.video.as_ref().ok_or_else(|| EngineError::Other("the active layer is not an animation layer".into()))?;
        for &f in &frames {
            in_range(CMD, v_ref, f)?;
        }
        let mut res = Value::Null;
        s.edit("Clear Cels", |doc, active| {
            crate::video_cmds::store(doc);
            let tl_cur = doc.timeline.as_ref().map_or(0, |t| t.current);
            let id = active.ok_or(EngineError::NoDocument)?;
            let l = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
            let v = l.video.as_mut().ok_or_else(|| EngineError::Other("the active layer is not an animation layer".into()))?;
            let mut cleared = 0usize;
            for &f in &frames {
                in_range(CMD, v, f)?;
                if v.cel_at(f).is_some_and(|c| !c.is_empty()) {
                    cleared += 1;
                }
                let _ = v.delete_cel_at(f);
            }
            v.compact();
            v.touch();
            let cur = tl_cur.min(v.len().saturating_sub(1));
            let mut out = state(v, cur);
            if let Some(obj) = out.as_object_mut() {
                obj.insert("cleared".into(), json!(cleared));
            }
            res = out;
            crate::video_cmds::sync(doc);
            Ok(())
        })?;
        return Ok(res);
    }
    if let Some(v) = p.get("frames").filter(|v| !v.is_null()) {
        return Err(bad(CMD, format!("`frames` must be an array of frame indices, got {v}")));
    }
    edit_cels(s, CMD, "Delete Cel", p, |v, frame, _format| {
        in_range(CMD, v, frame)?;
        if !v.delete_cel_at(frame) {
            return Err(bad(CMD, format!("frame {frame} is outside the layer's {} frames", v.len())));
        }
        // The drawing is unreferenced now; drop it so its tiles are freed.
        v.compact();
        Ok(state(v, frame))
    })
}

/// Active animation layer first, followed by all other position-unlocked animation layers.
pub(crate) fn unlocked_video_layers(doc: &Document, active_id: LayerId) -> Vec<LayerId> {
    let mut out = vec![active_id];
    for (_, _, layer) in doc.walk() {
        if layer.video.is_some() && layer.id != active_id {
            let locks = doc.effective_locks(layer.id);
            if !locks.all && !locks.position {
                out.push(layer.id);
            }
        }
    }
    out
}

/// Position-unlocked descendant animation layers inside `group_id` (depth-bounded iterative walk).
pub(crate) fn group_unlocked_video_layers(doc: &Document, group_id: LayerId) -> Vec<LayerId> {
    let mut out = Vec::new();
    let Some(root) = doc.layer(group_id) else {
        return out;
    };
    let photocraft_doc::LayerContent::Group(g) = &root.content else {
        return out;
    };
    let mut stack: Vec<(&photocraft_doc::Layer, usize)> = g.children.iter().rev().map(|c| (c, 0usize)).collect();
    while let Some((layer, depth)) = stack.pop() {
        if layer.video.is_some() {
            let locks = doc.effective_locks(layer.id);
            if !locks.all && !locks.position {
                out.push(layer.id);
            }
        }
        if depth < photocraft_doc::MAX_GROUP_DEPTH
            && let photocraft_doc::LayerContent::Group(child_group) = &layer.content
        {
            for child in child_group.children.iter().rev() {
                stack.push((child, depth + 1));
            }
        }
    }
    out
}

fn finish_linked_timing(doc: &mut Document, shrink_duration: bool, next_playhead: Option<usize>) {
    let has_vid = doc.has_video_layers();
    let max_len = if has_vid {
        crate::video_cmds::max_video_len(doc).max(1)
    } else {
        doc.timeline.as_ref().map_or(1, |t| t.duration.max(1))
    };
    if let Some(t) = &mut doc.timeline {
        let old = t.duration;
        if shrink_duration && has_vid {
            t.duration = max_len;
            if t.work_end >= old || t.work_end > t.duration {
                t.work_end = t.duration;
            }
        } else {
            crate::video_cmds::grow_duration(t, max_len);
        }
        if let Some(target) = next_playhead {
            t.current = target;
        }
        t.clamp();
    }
    if has_vid {
        crate::video_cmds::sync_other_video_lengths(doc, max_len);
    }
    crate::video_cmds::sync(doc);
}

fn apply_stretch_drawn(
    cmd: &str,
    v: &mut VideoData,
    frame: usize,
    id: CelId,
    delta: i64,
    clear_only: bool,
    format: PixelFormat,
) -> Result<(usize, usize, Option<usize>, usize, usize)> {
    let mut head = frame;
    while head > 0 && v.cel_at(head - 1) == Some(id) {
        head -= 1;
    }
    let mut tail = frame;
    while tail + 1 < v.len() && v.cel_at(tail + 1) == Some(id) {
        tail += 1;
    }
    let mut new_playhead = None;
    let mut pushed = 0usize;
    let mut removed = 0usize;
    if delta > 0 {
        let add = usize::try_from(delta).unwrap_or(0);
        let mut empty_after = 0usize;
        while empty_after < add && v.cel_at(tail + 1 + empty_after) == Some(VideoData::EMPTY) {
            empty_after += 1;
        }
        let push_needed = add.saturating_sub(empty_after);
        if v.len().saturating_add(push_needed) > photocraft_doc::video::MAX_FRAMES {
            return Err(too_many_frames(cmd));
        }
        for i in 1..=empty_after {
            if let Some(slot) = v.exposure.get_mut(tail + i) {
                *slot = id;
            }
        }
        let insert_pos = tail + empty_after + 1;
        if push_needed > 0 {
            v.exposure.splice(insert_pos..insert_pos, std::iter::repeat_n(id, push_needed));
            for _ in 0..push_needed {
                copy_original(v, tail, insert_pos, format);
            }
            pushed = push_needed;
        }
        v.touch();
    } else if delta < 0 {
        let rem = usize::try_from(delta.unsigned_abs()).unwrap_or(0);
        let removable = rem.min(tail - head);
        if removable > 0 {
            let start = tail + 1 - removable;
            if clear_only {
                for i in start..=tail {
                    if let Some(slot) = v.exposure.get_mut(i) {
                        *slot = VideoData::EMPTY;
                    }
                }
                v.compact();
                v.touch();
            } else {
                v.exposure.drain(start..=tail);
                trim_original(v, start, removable);
                v.touch();
                removed = removable;
            }
            if frame >= start {
                new_playhead = Some(start.saturating_sub(1).max(head));
            }
        }
    }
    let mut new_tail = head;
    while new_tail + 1 < v.len() && v.cel_at(new_tail + 1) == Some(id) {
        new_tail += 1;
    }
    Ok((head, new_tail - head + 1, new_playhead, pushed, removed))
}

fn extend_layer_hold(v: &mut VideoData, cmd: &str, frame: usize, by: usize, format: PixelFormat) -> Result<CelId> {
    if v.len().saturating_add(by) > photocraft_doc::video::MAX_FRAMES {
        return Err(too_many_frames(cmd));
    }
    let id = v.extend_hold_by(frame, by).ok_or_else(|| bad(cmd, format!("frame {frame} is outside the layer's {} frames", v.len())))?;
    for _ in 0..by {
        copy_original(v, frame, frame + 1, format);
    }
    Ok(id)
}

fn reduce_layer_hold(v: &mut VideoData, frame: usize, by: usize) -> (bool, usize) {
    if frame >= v.len() {
        return (false, 0);
    }
    if v.cel_at(frame).is_none_or(CelId::is_empty) {
        let mut removed = 0usize;
        let mut cur = frame;
        while removed < by && v.len() > 1 {
            if cur < v.len() && v.cel_at(cur) == Some(VideoData::EMPTY) {
                v.remove_frames_at(cur, 1);
                trim_original(v, cur, 1);
                removed += 1;
            } else if cur > 0 && v.cel_at(cur - 1) == Some(VideoData::EMPTY) {
                cur -= 1;
                v.remove_frames_at(cur, 1);
                trim_original(v, cur, 1);
                removed += 1;
            } else {
                break;
            }
        }
        return (removed > 0, removed);
    }
    let before = v.len();
    let changed = v.reduce_hold_by(frame, by);
    let removed = before.saturating_sub(v.len());
    trim_original(v, frame, removed);
    (changed, removed)
}

fn hold_group(s: &mut Session, cmd: &str, p: &Value, by: usize) -> Result<Value> {
    let requested = frame_param(cmd, p)?;
    let format = s.active().ok_or(EngineError::NoDocument)?.doc.pixel_format();
    s.edit("Hold Cel (Group)", move |doc, active| {
        crate::video_cmds::store(doc);
        let cur = requested.unwrap_or_else(|| doc.timeline.as_ref().map_or(0, |t| t.current));
        let group_id = active.ok_or(EngineError::NoDocument)?;
        let targets = group_unlocked_video_layers(doc, group_id);
        if targets.is_empty() {
            return Err(bad(cmd, "folder contains no unlocked animation layers"));
        }
        let mut updated = 0usize;
        for tid in targets {
            let Some(v) = doc.layer_mut(tid).and_then(|l| l.video.as_mut()) else { continue };
            if cur >= v.len() {
                continue;
            }
            extend_layer_hold(v, cmd, cur, by, format)?;
            updated += 1;
        }
        finish_linked_timing(doc, false, None);
        Ok(json!({ "frame": cur, "group": group_id.0, "layersUpdated": updated }))
    })
}

fn reduce_hold_group(s: &mut Session, cmd: &str, p: &Value, by: usize) -> Result<Value> {
    let requested = frame_param(cmd, p)?;
    s.edit("Reduce Hold (Group)", move |doc, active| {
        crate::video_cmds::store(doc);
        let cur = requested.unwrap_or_else(|| doc.timeline.as_ref().map_or(0, |t| t.current));
        let group_id = active.ok_or(EngineError::NoDocument)?;
        let targets = group_unlocked_video_layers(doc, group_id);
        if targets.is_empty() {
            return Err(bad(cmd, "folder contains no unlocked animation layers"));
        }
        let mut updated = 0usize;
        let mut any_removed = false;
        for tid in targets {
            let Some(v) = doc.layer_mut(tid).and_then(|l| l.video.as_mut()) else { continue };
            let (changed, removed) = reduce_layer_hold(v, cur, by);
            if changed {
                updated += 1;
            }
            any_removed |= removed > 0;
        }
        if any_removed {
            finish_linked_timing(doc, true, None);
        }
        Ok(json!({"frame": cur, "reduced": any_removed, "group": group_id.0, "layersUpdated": updated}))
    })
}

/// Resolves the hold/reduce count: explicit `by` wins, otherwise `useStep: true` uses `Timeline.step`, else `1`.
fn resolve_hold_by(cmd: &str, p: &Value, s: &Session) -> Result<usize> {
    let use_step = bool_opt(cmd, p, "useStep", false)?;
    if p.get("by").filter(|v| !v.is_null()).is_some() {
        return by_param(cmd, p);
    }
    if use_step {
        let step = s
            .active()
            .and_then(|st| st.doc.timeline.as_ref())
            .map_or(1, |t| t.step as usize)
            .clamp(1, photocraft_doc::video::MAX_STEP as usize);
        return Ok(step);
    }
    Ok(1)
}

fn hold_multi(s: &mut Session, cmd: &str, targets: Vec<(LayerId, Vec<usize>)>, by: usize, linked: bool) -> Result<Value> {
    let format = s.active().ok_or(EngineError::NoDocument)?.doc.pixel_format();
    s.edit("Hold Cel(s)", move |doc, active| {
        crate::video_cmds::store(doc);
        let mut updated = 0usize;
        let active_id = active.ok_or(EngineError::NoDocument)?;
        let extra_layers: Vec<LayerId> = if linked { unlocked_video_layers(doc, active_id) } else { Vec::new() };
        let mut primary_heads: Vec<usize> = Vec::new();
        let timeline_len = doc.timeline.as_ref().map_or(1, |t| t.duration.max(1));
        for (lid, frames) in &targets {
            ensure_layer_unlocked(doc, *lid)?;
            let is_video = doc.layer(*lid).is_some_and(|l| l.video.is_some());
            if !is_video {
                if !doc.layer(*lid).is_some_and(layer_has_keyframes) {
                    return Err(no_cels());
                }
                for &f in frames {
                    if f >= timeline_len {
                        return Err(bad(cmd, format!("frame {f} is outside the timeline's {timeline_len} frames")));
                    }
                }
                if *lid == active_id || primary_heads.is_empty() {
                    primary_heads = frames.clone();
                }
                if let Some(l) = doc.layer_mut(*lid) {
                    for &f in frames.iter().rev() {
                        ripple_insert_layer_keys(l, f.saturating_add(1), by);
                    }
                }
                updated += 1;
                continue;
            }
            let v = doc.layer_mut(*lid).and_then(|l| l.video.as_mut()).ok_or_else(no_cels)?;
            for &f in frames {
                in_range(cmd, v, f)?;
            }
            let heads = dedup_hold_heads(v, frames);
            if *lid == active_id || primary_heads.is_empty() {
                primary_heads = heads.clone();
            }
            for &head in heads.iter().rev() {
                extend_layer_hold(v, cmd, head, by, format)?;
            }
            if let Some(l) = doc.layer_mut(*lid) {
                for &head in heads.iter().rev() {
                    ripple_insert_layer_keys(l, head.saturating_add(1), by);
                }
            }
            updated += 1;
        }
        if linked {
            let target_ids: BTreeSet<LayerId> = targets.iter().map(|(id, _)| *id).collect();
            let mut touched: Vec<LayerId> = target_ids.iter().copied().collect();
            for tid in extra_layers.into_iter().filter(|id| !target_ids.contains(id)) {
                let Some(v) = doc.layer_mut(tid).and_then(|l| l.video.as_mut()) else { continue };
                let mut shifted_heads = Vec::new();
                for &head in primary_heads.iter().rev() {
                    if head < v.len() {
                        extend_layer_hold(v, cmd, head, by, format)?;
                        shifted_heads.push(head);
                    }
                }
                if let Some(l) = doc.layer_mut(tid) {
                    for head in shifted_heads {
                        ripple_insert_layer_keys(l, head.saturating_add(1), by);
                    }
                }
                touched.push(tid);
                updated += 1;
            }
            for &head in primary_heads.iter().rev() {
                updated += ripple_linked_keyed_layers_insert(doc, &touched, head.saturating_add(1), by);
            }
        }
        finish_linked_timing(doc, false, None);
        Ok(json!({ "layersUpdated": updated, "linked": linked }))
    })
}

fn hold(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.hold";
    object_param(cmd, p)?;
    let by = resolve_hold_by(cmd, p, s)?;
    let linked = bool_opt(cmd, p, "linked", false)?;
    let active_id = s.active().and_then(|st| st.active_layer).unwrap_or(LayerId(0));
    if let Some(targets) = resolve_multi_targets(cmd, p, active_id)? {
        return hold_multi(s, cmd, targets, by, linked);
    }
    if !linked {
        let active_is_group = s.active().and_then(|st| st.active_layer.and_then(|id| st.doc.layer(id))).is_some_and(|l| l.video.is_none() && l.is_group());
        if active_is_group {
            return hold_group(s, cmd, p, by);
        }
        let requested = frame_param(cmd, p)?;
        let format = s.active().ok_or(EngineError::NoDocument)?.doc.pixel_format();
        return s.edit("Hold Cel", move |doc, active| {
            crate::video_cmds::store(doc);
            let frame = requested.unwrap_or_else(|| doc.timeline.as_ref().map_or(0, |t| t.current));
            let lid = active.ok_or(EngineError::NoDocument)?;
            ensure_layer_unlocked(doc, lid)?;
            let is_video = doc.layer(lid).is_some_and(|l| l.video.is_some());
            if !is_video {
                if !doc.layer(lid).is_some_and(layer_has_keyframes) {
                    return Err(no_cels());
                }
                let tl_len = doc.timeline.as_ref().map_or(1, |t| t.duration.max(1));
                if frame >= tl_len {
                    return Err(bad(cmd, format!("frame {frame} is outside the timeline's {tl_len} frames")));
                }
                if let Some(l) = doc.layer_mut(lid) {
                    ripple_insert_layer_keys(l, frame.saturating_add(1), by);
                }
                if !doc.has_video_layers()
                    && let Some(t) = &mut doc.timeline
                {
                    let target = t.duration.saturating_add(by).min(photocraft_doc::video::MAX_FRAMES);
                    crate::video_cmds::grow_duration(t, target);
                }
                finish_linked_timing(doc, false, None);
                return Ok(json!({"frame": frame, "layersUpdated": 1}));
            }
            let l = doc.layer_mut(lid).ok_or(EngineError::NoLayer(lid))?;
            let v = l.video.as_mut().ok_or_else(no_cels)?;
            in_range(cmd, v, frame)?;
            let cid = extend_layer_hold(v, cmd, frame, by, format)?;
            let frames_len = v.len();
            let cels_len = v.cels.len();
            ripple_insert_layer_keys(l, frame.saturating_add(1), by);
            finish_linked_timing(doc, false, None);
            Ok(json!({"frame": frame, "cel": cid.0, "frames": frames_len, "cels": cels_len}))
        });
    }

    let requested = frame_param(cmd, p)?;
    let format = s.active().ok_or(EngineError::NoDocument)?.doc.pixel_format();
    s.edit("Hold Cel (Linked)", move |doc, active| {
        crate::video_cmds::store(doc);
        let cur = requested.unwrap_or_else(|| doc.timeline.as_ref().map_or(0, |t| t.current));
        let active_id = active.ok_or(EngineError::NoDocument)?;
        let active_is_group = doc.layer(active_id).is_some_and(|l| l.video.is_none() && l.is_group());
        let targets = if active_is_group {
            unlocked_video_layers(doc, active_id).into_iter().filter(|id| *id != active_id).collect()
        } else {
            unlocked_video_layers(doc, active_id)
        };
        let mut out_active = None;
        let mut updated = 0usize;

        for tid in &targets {
            let tid = *tid;
            let Some(v) = doc.layer_mut(tid).and_then(|l| l.video.as_mut()) else {
                if tid == active_id {
                    return Err(no_cels());
                }
                continue;
            };
            if tid == active_id {
                in_range(cmd, v, cur)?;
            } else if cur >= v.len() {
                continue;
            }
            let id = extend_layer_hold(v, cmd, cur, by, format)?;
            let active_stats = (tid == active_id).then(|| (id.0, v.len(), v.cels.len()));
            if let Some(l) = doc.layer_mut(tid) {
                ripple_insert_layer_keys(l, cur.saturating_add(1), by);
            }
            updated += 1;
            if let Some(stats) = active_stats {
                out_active = Some(stats);
            }
        }
        updated += ripple_linked_keyed_layers_insert(doc, &targets, cur.saturating_add(1), by);
        finish_linked_timing(doc, false, None);
        if let Some((cel, frames, cels)) = out_active {
            Ok(json!({"frame": cur, "cel": cel, "frames": frames, "cels": cels, "linked": true, "layersUpdated": updated}))
        } else {
            Ok(json!({"frame": cur, "linked": true, "layersUpdated": updated}))
        }
    })
}

fn reduce_hold_multi(s: &mut Session, cmd: &str, targets: Vec<(LayerId, Vec<usize>)>, by: usize, linked: bool) -> Result<Value> {
    s.edit("Reduce Hold(s)", move |doc, active| {
        crate::video_cmds::store(doc);
        let mut updated = 0usize;
        let mut any_removed = false;
        let active_id = active.ok_or(EngineError::NoDocument)?;
        let extra_layers: Vec<LayerId> = if linked { unlocked_video_layers(doc, active_id) } else { Vec::new() };
        let mut primary_heads: Vec<usize> = Vec::new();
        let timeline_len = doc.timeline.as_ref().map_or(1, |t| t.duration.max(1));
        for (lid, frames) in &targets {
            ensure_layer_unlocked(doc, *lid)?;
            let is_video = doc.layer(*lid).is_some_and(|l| l.video.is_some());
            if !is_video {
                if !doc.layer(*lid).is_some_and(layer_has_keyframes) {
                    return Err(no_cels());
                }
                for &f in frames {
                    if f >= timeline_len {
                        return Err(bad(cmd, format!("frame {f} is outside the timeline's {timeline_len} frames")));
                    }
                }
                if *lid == active_id || primary_heads.is_empty() {
                    primary_heads = frames.clone();
                }
                if let Some(l) = doc.layer_mut(*lid) {
                    for &f in frames.iter().rev() {
                        ripple_delete_layer_keys(l, f.saturating_add(1), f.saturating_add(by));
                    }
                }
                any_removed = true;
                updated += 1;
                continue;
            }
            let v = doc.layer_mut(*lid).and_then(|l| l.video.as_mut()).ok_or_else(no_cels)?;
            for &f in frames {
                in_range(cmd, v, f)?;
            }
            let heads = dedup_hold_heads(v, frames);
            if *lid == active_id || primary_heads.is_empty() {
                primary_heads = heads.clone();
            }
            let mut layer_changed = false;
            let mut removed_runs = Vec::new();
            for &head in heads.iter().rev() {
                let (changed, removed) = reduce_layer_hold(v, head, by);
                layer_changed |= changed;
                any_removed |= removed > 0;
                if removed > 0 {
                    removed_runs.push((head, removed));
                }
            }
            if let Some(l) = doc.layer_mut(*lid) {
                for (head, removed) in removed_runs {
                    ripple_delete_layer_keys(l, head.saturating_add(1), head.saturating_add(removed));
                }
            }
            if layer_changed {
                updated += 1;
            }
        }
        if linked && any_removed {
            let target_ids: BTreeSet<LayerId> = targets.iter().map(|(id, _)| *id).collect();
            let mut touched: Vec<LayerId> = target_ids.iter().copied().collect();
            for tid in extra_layers.into_iter().filter(|id| !target_ids.contains(id)) {
                let Some(v) = doc.layer_mut(tid).and_then(|l| l.video.as_mut()) else { continue };
                let mut layer_changed = false;
                let mut removed_runs = Vec::new();
                for &head in primary_heads.iter().rev() {
                    if head < v.len() {
                        let (changed, removed) = reduce_layer_hold(v, head, by);
                        layer_changed |= changed;
                        if removed > 0 {
                            removed_runs.push((head, removed));
                        }
                    }
                }
                if let Some(l) = doc.layer_mut(tid) {
                    for (head, removed) in removed_runs {
                        ripple_delete_layer_keys(l, head.saturating_add(1), head.saturating_add(removed));
                    }
                }
                touched.push(tid);
                if layer_changed {
                    updated += 1;
                }
            }
            for &head in primary_heads.iter().rev() {
                updated += ripple_linked_keyed_layers_delete(doc, &touched, head.saturating_add(1), head.saturating_add(by));
            }
        }
        if any_removed {
            finish_linked_timing(doc, true, None);
        }
        Ok(json!({ "reduced": any_removed, "layersUpdated": updated, "linked": linked }))
    })
}

fn reduce_hold(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.reduceHold";
    object_param(cmd, p)?;
    let by = resolve_hold_by(cmd, p, s)?;
    let linked = bool_opt(cmd, p, "linked", false)?;
    let active_id = s.active().and_then(|st| st.active_layer).unwrap_or(LayerId(0));
    if let Some(targets) = resolve_multi_targets(cmd, p, active_id)? {
        return reduce_hold_multi(s, cmd, targets, by, linked);
    }
    if !linked {
        let active_is_group = s.active().and_then(|st| st.active_layer.and_then(|id| st.doc.layer(id))).is_some_and(|l| l.video.is_none() && l.is_group());
        if active_is_group {
            return reduce_hold_group(s, cmd, p, by);
        }
        let requested = frame_param(cmd, p)?;
        return s.edit("Reduce Hold", move |doc, active| {
            crate::video_cmds::store(doc);
            let cur = requested.unwrap_or_else(|| doc.timeline.as_ref().map_or(0, |t| t.current));
            let id = active.ok_or(EngineError::NoDocument)?;
            ensure_layer_unlocked(doc, id)?;
            let is_video = doc.layer(id).is_some_and(|l| l.video.is_some());
            if !is_video {
                if !doc.layer(id).is_some_and(layer_has_keyframes) {
                    return Err(no_cels());
                }
                let tl_len = doc.timeline.as_ref().map_or(1, |t| t.duration.max(1));
                if cur >= tl_len {
                    return Err(bad(cmd, format!("frame {cur} is outside the timeline's {tl_len} frames")));
                }
                if let Some(l) = doc.layer_mut(id) {
                    ripple_delete_layer_keys(l, cur.saturating_add(1), cur.saturating_add(by));
                }
                finish_linked_timing(doc, false, None);
                return Ok(json!({"frame": cur, "reduced": true, "layersUpdated": 1}));
            }
            let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
            let v = layer.video.as_mut().ok_or_else(no_cels)?;
            in_range(cmd, v, cur)?;
            let (changed, removed) = reduce_layer_hold(v, cur, by);
            let frames = v.len();
            let cels = v.cels.len();
            if removed > 0 {
                ripple_delete_layer_keys(layer, cur.saturating_add(1), cur.saturating_add(removed));
                let max_len = crate::video_cmds::max_video_len(doc).max(1);
                if let Some(t) = &mut doc.timeline {
                    let old = t.duration;
                    t.duration = max_len;
                    if t.work_end >= old || t.work_end > t.duration {
                        t.work_end = t.duration;
                    }
                    t.clamp();
                }
            }
            crate::video_cmds::sync(doc);
            Ok(json!({"frame": cur, "reduced": changed, "frames": frames, "cels": cels}))
        });
    }

    let requested = frame_param(cmd, p)?;
    s.edit("Reduce Hold (Linked)", move |doc, active| {
        crate::video_cmds::store(doc);
        let cur = requested.unwrap_or_else(|| doc.timeline.as_ref().map_or(0, |t| t.current));
        let active_id = active.ok_or(EngineError::NoDocument)?;
        let active_is_group = doc.layer(active_id).is_some_and(|l| l.video.is_none() && l.is_group());
        let targets: Vec<LayerId> = if active_is_group {
            unlocked_video_layers(doc, active_id).into_iter().filter(|id| *id != active_id).collect()
        } else {
            unlocked_video_layers(doc, active_id)
        };
        let mut active_removed = 0usize;
        let mut any_removed = false;
        let mut updated = 0usize;
        let mut out_active = None;

        for tid in &targets {
            let tid = *tid;
            let Some(v) = doc.layer_mut(tid).and_then(|l| l.video.as_mut()) else {
                if tid == active_id {
                    return Err(no_cels());
                }
                continue;
            };
            if active_is_group {
                if cur >= v.len() {
                    continue;
                }
                let (changed, removed) = reduce_layer_hold(v, cur, by);
                if removed > 0
                    && let Some(l) = doc.layer_mut(tid)
                {
                    ripple_delete_layer_keys(l, cur.saturating_add(1), cur.saturating_add(removed));
                }
                if changed {
                    updated += 1;
                }
                any_removed |= removed > 0;
            } else if tid == active_id {
                in_range(cmd, v, cur)?;
                let (changed, removed) = reduce_layer_hold(v, cur, by);
                let (v_len, cels_len) = (v.len(), v.cels.len());
                active_removed = removed;
                any_removed = removed > 0;
                if removed > 0
                    && let Some(l) = doc.layer_mut(tid)
                {
                    ripple_delete_layer_keys(l, cur.saturating_add(1), cur.saturating_add(removed));
                }
                if changed {
                    updated += 1;
                }
                out_active = Some((changed, v_len, cels_len));
            } else if cur < v.len() && active_removed > 0 {
                let (changed, removed) = reduce_layer_hold(v, cur, active_removed);
                if removed > 0
                    && let Some(l) = doc.layer_mut(tid)
                {
                    ripple_delete_layer_keys(l, cur.saturating_add(1), cur.saturating_add(removed));
                }
                if changed {
                    updated += 1;
                }
            }
        }
        let linked_del = if active_is_group { by } else { active_removed };
        if any_removed && linked_del > 0 {
            updated += ripple_linked_keyed_layers_delete(doc, &targets, cur.saturating_add(1), cur.saturating_add(linked_del));
        }
        if any_removed {
            finish_linked_timing(doc, true, None);
        }
        if let Some((reduced, frames, cels)) = out_active {
            Ok(json!({"frame": cur, "reduced": reduced, "frames": frames, "cels": cels, "linked": true, "layersUpdated": updated}))
        } else {
            Ok(json!({"frame": cur, "reduced": any_removed, "linked": true, "layersUpdated": updated}))
        }
    })
}

fn unlink_cel(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.unlinkCel";
    object_param(cmd, p)?;
    let split_hold = bool_opt(cmd, p, "splitHold", false)?;
    let active_id = s.active().and_then(|st| st.active_layer).unwrap_or(LayerId(0));
    if let Some(targets) = resolve_multi_targets(cmd, p, active_id)? {
        return s.edit("Unlink Cel(s)", move |doc, _| {
            crate::video_cmds::store(doc);
            let mut unlinked = 0usize;
            for (lid, frames) in targets {
                ensure_layer_unlocked(doc, lid)?;
                let v = doc.layer_mut(lid).and_then(|l| l.video.as_mut()).ok_or_else(no_cels)?;
                for &f in &frames {
                    in_range(cmd, v, f)?;
                }
                for &f in &frames {
                    let Some(id) = v.cel_at(f) else { continue };
                    if id.is_empty() {
                        continue;
                    }
                    let held = (f > 0 && v.cel_at(f - 1) == Some(id)) || (f + 1 < v.len() && v.cel_at(f + 1) == Some(id));
                    if !held {
                        continue;
                    }
                    let res = if split_hold { v.split_hold_at(f) } else { v.unlink_at(f) };
                    if res.is_some() {
                        unlinked += 1;
                    }
                }
            }
            if unlinked == 0 {
                return Err(bad(cmd, "no held drawing in the selection to unlink"));
            }
            crate::video_cmds::sync(doc);
            Ok(json!({ "unlinked": unlinked }))
        });
    }
    edit_cels(s, cmd, "Unlink Cel", p, move |v, frame, _format| {
        in_range(cmd, v, frame)?;
        let id = v.cel_at(frame).ok_or_else(|| bad(cmd, format!("frame {frame} is outside the layer's {} frames", v.len())))?;
        if id.is_empty() {
            return Err(bad(cmd, format!("the cel at frame {frame} is empty; there is nothing to unlink")));
        }
        let held = (frame > 0 && v.cel_at(frame - 1) == Some(id)) || (frame + 1 < v.len() && v.cel_at(frame + 1) == Some(id));
        if !held {
            return Err(bad(cmd, format!("the drawing at frame {frame} is not held; there is nothing to unlink")));
        }
        let new = if split_hold {
            v.split_hold_at(frame)
        } else {
            v.unlink_at(frame)
        }
        .ok_or_else(|| bad(cmd, "the drawing could not be forked"))?;
        Ok(json!({"frame": frame, "cel": new.0, "frames": v.len(), "cels": v.cels.len()}))
    })
}

fn set_auto_unlink(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.setAutoUnlink";
    if !matches!(p, Value::Object(_)) {
        return Err(bad(cmd, "expected a JSON object with `enabled`"));
    }
    let enabled = p
        .get("enabled")
        .and_then(Value::as_bool)
        .ok_or_else(|| bad(cmd, "`enabled` must be a boolean"))?;
    s.auto_unlink_held = enabled;
    Ok(json!({ "autoUnlink": s.auto_unlink_held }))
}

fn set_auto_classify(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.setAutoClassify";
    if !matches!(p, Value::Object(_)) {
        return Err(bad(cmd, "expected a JSON object with `enabled`"));
    }
    let enabled = p
        .get("enabled")
        .and_then(Value::as_bool)
        .ok_or_else(|| bad(cmd, "`enabled` must be a boolean"))?;
    s.auto_classify_new_cels = enabled;
    Ok(json!({ "autoClassify": s.auto_classify_new_cels }))
}

fn toggle_frame_visible(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.frame.toggleVisible";
    object_param(cmd, p)?;
    let explicit_visible = match p.get("visible") {
        None | Some(Value::Null) => None,
        Some(Value::Bool(b)) => Some(*b),
        Some(v) => return Err(bad(cmd, format!("`visible` must be true or false, got {v}"))),
    };
    let active_id = s.active().and_then(|st| st.active_layer).ok_or_else(|| bad(cmd, "select an animation layer"))?;
    let layer_override_id = match p.get("layer") {
        None | Some(Value::Null) => active_id,
        Some(v) => LayerId(v.as_u64().ok_or_else(|| bad(cmd, "`layer` must be a layer id"))?),
    };
    let requested = frame_param(cmd, p)?;
    s.edit("Toggle Frame Visibility", move |doc, _| {
        crate::video_cmds::store(doc);
        let cur = requested.unwrap_or_else(|| doc.timeline.as_ref().map_or(0, |t| t.current));
        let targets = match resolve_multi_targets(cmd, p, layer_override_id)? {
            Some(t) => t,
            None => vec![(layer_override_id, vec![cur])],
        };
        let all_hidden = explicit_visible.is_none()
            && targets.iter().all(|(lid, frames)| {
                doc.layer(*lid).and_then(|l| l.video.as_ref()).is_some_and(|v| {
                    frames.iter().all(|&f| f < v.len() && v.overrides.at(f).and_then(|o| o.visible) == Some(false))
                })
            });
        let target_visible = explicit_visible.unwrap_or(all_hidden);
        let mut updated = 0usize;
        for (lid, frames) in targets {
            let v = doc.layer_mut(lid).and_then(|l| l.video.as_mut()).ok_or_else(no_cels)?;
            for f in frames {
                in_range(cmd, v, f)?;
                let mut ov = v.overrides.at(f).cloned().unwrap_or_else(FrameOverride::default);
                ov.visible = if target_visible { None } else { Some(false) };
                v.overrides.set(f, ov);
                updated += 1;
            }
            v.touch();
        }
        crate::video_cmds::sync(doc);
        Ok(json!({ "updated": updated, "hidden": !target_visible }))
    })
}

fn set_cel_kind(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.cel.setKind";
    if !matches!(p, Value::Object(_)) {
        return Err(bad(cmd, "expected a JSON object with `kind`"));
    }
    let kind = kind_param(cmd, p)?;
    if let Some(targets) = parse_targets_param(cmd, p)? {
        return s.edit("Set Cel Kind", move |doc, _| {
            crate::video_cmds::store(doc);
            let mut updated = 0usize;
            for (lid, frames) in targets {
                let v = doc.layer_mut(lid).and_then(|l| l.video.as_mut()).ok_or_else(no_cels)?;
                let mut cel_ids = BTreeSet::new();
                for f in frames {
                    in_range(cmd, v, f)?;
                    if let Some(cid) = v.cel_at(f)
                        && !cid.is_empty()
                    {
                        cel_ids.insert(cid);
                    }
                }
                for cid in &cel_ids {
                    if let Some(cel) = v.cel_mut(*cid) {
                        cel.kind = kind;
                    }
                }
                if !cel_ids.is_empty() {
                    v.touch();
                    updated += cel_ids.len();
                }
            }
            if updated == 0 {
                return Err(bad(cmd, "selected frames are empty; paint or insert a cel before setting its kind"));
            }
            crate::video_cmds::sync(doc);
            Ok(json!({ "kind": kind, "updated": updated }))
        });
    }
    let requested = frame_param(cmd, p)?;
    s.edit("Set Cel Kind", move |doc, active| {
        crate::video_cmds::store(doc);
        let cur = requested.unwrap_or_else(|| doc.timeline.as_ref().map_or(0, |t| t.current));
        let id = active.ok_or(EngineError::NoDocument)?;
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        let v = layer.video.as_mut().ok_or_else(no_cels)?;
        let frames = match frames_list_param(cmd, p, v.len())? {
            Some(list) => list,
            None => {
                in_range(cmd, v, cur)?;
                vec![cur]
            }
        };
        let multi = frames.len() > 1;
        let mut cel_ids = BTreeSet::new();
        for f in &frames {
            let cid = v.cel_at(*f).ok_or_else(|| bad(cmd, format!("frame {f} is outside the layer's {} frames", v.len())))?;
            if cid.is_empty() {
                if multi {
                    continue;
                }
                return Err(bad(cmd, format!("frame {f} is empty; paint or insert a cel before setting its kind")));
            }
            cel_ids.insert(cid);
        }
        if cel_ids.is_empty() {
            return Err(bad(cmd, "selected frames are empty; paint or insert a cel before setting its kind"));
        }
        for cid in &cel_ids {
            if let Some(cel) = v.cel_mut(*cid) {
                cel.kind = kind;
            }
        }
        v.touch();
        crate::video_cmds::sync(doc);
        Ok(json!({ "kind": kind, "updated": cel_ids.len() }))
    })
}

fn stretch_cel(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.cel.stretch";
    if !matches!(p, Value::Object(_)) {
        return Err(bad(cmd, "expected a JSON object with `delta`"));
    }
    let delta = p
        .get("delta")
        .and_then(Value::as_i64)
        .filter(|d| d.unsigned_abs() <= MAX_BY)
        .ok_or_else(|| bad(cmd, format!("`delta` must be an integer from -{MAX_BY} to {MAX_BY}")))?;
    let clear_only = bool_opt(cmd, p, "clearOnly", false)?;
    let linked = bool_opt(cmd, p, "linked", false)?;
    if !linked {
        let requested = frame_param(cmd, p)?;
        let format = s.active().ok_or(EngineError::NoDocument)?.doc.pixel_format();
        return s.edit("Stretch Cel Hold", move |doc, active| {
            crate::video_cmds::store(doc);
            let frame = requested.unwrap_or_else(|| doc.timeline.as_ref().map_or(0, |t| t.current));
            let lid = active.ok_or(EngineError::NoDocument)?;
            let l = doc.layer_mut(lid).ok_or(EngineError::NoLayer(lid))?;
            let v = l.video.as_mut().ok_or_else(no_cels)?;
            in_range(cmd, v, frame)?;
            let id = v.cel_at(frame).ok_or_else(|| bad(cmd, format!("frame {frame} is outside the layer's {} frames", v.len())))?;
            if id.is_empty() {
                return Err(bad(cmd, format!("frame {frame} is empty; draw or duplicate a cel before stretching")));
            }
            let (head, span, new_playhead, pushed, removed) = apply_stretch_drawn(cmd, v, frame, id, delta, clear_only, format)?;
            let frames_len = v.len();
            let cels_len = v.cels.len();
            if pushed > 0 {
                ripple_insert_layer_keys(l, head.saturating_add(1), pushed);
            } else if !clear_only && removed > 0 {
                ripple_delete_layer_keys(l, head.saturating_add(1), head.saturating_add(removed));
            }
            finish_linked_timing(doc, delta < 0 && !clear_only && removed > 0, new_playhead);
            Ok(json!({"frame": head, "frames": frames_len, "cels": cels_len, "span": span}))
        });
    }

    let requested = frame_param(cmd, p)?;
    let format = s.active().ok_or(EngineError::NoDocument)?.doc.pixel_format();
    s.edit("Stretch Cel Hold (Linked)", move |doc, active| {
        crate::video_cmds::store(doc);
        let frame = requested.unwrap_or_else(|| doc.timeline.as_ref().map_or(0, |t| t.current));
        let active_id = active.ok_or(EngineError::NoDocument)?;
        let targets = unlocked_video_layers(doc, active_id);
        let mut active_info = None;
        let mut active_pushed = 0usize;
        let mut active_removed = 0usize;
        let mut updated = 0usize;

        for tid in &targets {
            let tid = *tid;
            let Some(v) = doc.layer_mut(tid).and_then(|l| l.video.as_mut()) else {
                if tid == active_id {
                    return Err(no_cels());
                }
                continue;
            };
            if tid == active_id {
                in_range(cmd, v, frame)?;
                let id = v.cel_at(frame).ok_or_else(|| bad(cmd, format!("frame {frame} is outside the layer's {} frames", v.len())))?;
                if id.is_empty() {
                    return Err(bad(cmd, format!("frame {frame} is empty; draw or duplicate a cel before stretching")));
                }
                let (head, span, new_playhead, pushed, removed) = apply_stretch_drawn(cmd, v, frame, id, delta, clear_only, format)?;
                let (v_len, cels_len) = (v.len(), v.cels.len());
                if pushed > 0
                    && let Some(l) = doc.layer_mut(tid)
                {
                    ripple_insert_layer_keys(l, head.saturating_add(1), pushed);
                } else if !clear_only
                    && removed > 0
                    && let Some(l) = doc.layer_mut(tid)
                {
                    ripple_delete_layer_keys(l, head.saturating_add(1), head.saturating_add(removed));
                }
                active_pushed = pushed;
                active_removed = removed;
                active_info = Some((head, v_len, cels_len, span, new_playhead));
                updated += 1;
            } else if frame < v.len() {
                let cid = v.cel_at(frame).unwrap_or(CelId::EMPTY);
                if !cid.is_empty() {
                    let (head, _, _, pushed, removed) = apply_stretch_drawn(cmd, v, frame, cid, delta, clear_only, format)?;
                    if pushed > 0
                        && let Some(l) = doc.layer_mut(tid)
                    {
                        ripple_insert_layer_keys(l, head.saturating_add(1), pushed);
                    } else if !clear_only
                        && removed > 0
                        && let Some(l) = doc.layer_mut(tid)
                    {
                        ripple_delete_layer_keys(l, head.saturating_add(1), head.saturating_add(removed));
                    }
                    updated += 1;
                } else if delta > 0 && active_pushed > 0 {
                    if v.len().saturating_add(active_pushed) > photocraft_doc::video::MAX_FRAMES {
                        return Err(too_many_frames(cmd));
                    }
                    let pos = (frame + 1).min(v.len());
                    v.insert_frames_at(pos, active_pushed, format);
                    if let Some(orig) = &mut v.original_frames {
                        let opos = pos.min(orig.len());
                        orig.splice(opos..opos, std::iter::repeat_n(Surface::new(format), active_pushed));
                    }
                    if let Some(l) = doc.layer_mut(tid) {
                        ripple_insert_layer_keys(l, pos, active_pushed);
                    }
                    updated += 1;
                } else if delta < 0 && !clear_only && active_removed > 0 {
                    let mut left = active_removed;
                    let mut actual_removed = 0usize;
                    while left > 0 && v.len() > 1 && frame < v.len() && v.cel_at(frame) == Some(VideoData::EMPTY) {
                        v.remove_frames_at(frame, 1);
                        trim_original(v, frame, 1);
                        left -= 1;
                        actual_removed += 1;
                    }
                    if actual_removed > 0
                        && let Some(l) = doc.layer_mut(tid)
                    {
                        ripple_delete_layer_keys(l, frame, frame.saturating_add(actual_removed.saturating_sub(1)));
                    }
                    updated += 1;
                }
            }
        }
        let (head, frames, cels, span, new_playhead) = active_info.ok_or_else(no_cels)?;
        if active_pushed > 0 {
            updated += ripple_linked_keyed_layers_insert(doc, &targets, head.saturating_add(1), active_pushed);
        } else if !clear_only && active_removed > 0 {
            updated += ripple_linked_keyed_layers_delete(doc, &targets, head.saturating_add(1), head.saturating_add(active_removed));
        }
        finish_linked_timing(doc, delta < 0 && !clear_only && active_removed > 0, new_playhead);
        Ok(json!({"frame": head, "frames": frames, "cels": cels, "span": span, "linked": true, "layersUpdated": updated}))
    })
}

/// Change the document without a history step (navigation, drawing step), keeping paint and the
/// displayed frame in sync. On error the live document is left untouched.
fn edit_navigation(s: &mut Session, f: impl FnOnce(&mut Document) -> Result<Value>) -> Result<Value> {
    let st = s.active_mut().ok_or(EngineError::NoDocument)?;
    let generation = photocraft_raster::spill::read_error_generation();
    let mut doc = (*st.doc).clone();
    crate::video_cmds::store(&mut doc);
    let out = f(&mut doc)?;
    if let Some(t) = &mut doc.timeline {
        t.clamp();
    }
    crate::video_cmds::sync(&mut doc);
    // Storing and syncing bypass `edit_with`; apply the same scratch guard.
    photocraft_raster::spill::check_since(generation).and_then(|()| doc.scratch_health()).map_err(EngineError::Other)?;
    let before = st.doc.clone();
    st.doc = Arc::new(doc);
    st.revision += 1;
    // The canvas shows another frame now, so say what it must repaint: without this the canvas
    // keeps the last command's damage and repaints only that, leaving the frame stale. A video
    // layer's frame can change any pixel, so the whole canvas; a document without one changes
    // nothing.
    st.last_damage = crate::layer_multi_cmds::step_damage(&before, &st.doc);
    Ok(out)
}

fn navigate(s: &mut Session, cmd: &str, forward: bool) -> Result<Value> {
    let (cur, target, len) = {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        let id = st.active_layer.ok_or_else(|| bad(cmd, "select an animation layer"))?;
        let layer = st.doc.layer(id).ok_or(EngineError::NoLayer(id))?;
        let v = layer.video.as_ref().ok_or_else(no_cels)?;
        let t = st.doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let target = if forward { v.next_drawing(t.current) } else { v.prev_drawing(t.current) };
        (t.current, target, v.len())
    };
    let Some(target) = target else {
        return Ok(json!({"frame": cur, "frames": len, "moved": false}));
    };
    edit_navigation(s, |doc| {
        let t = doc.timeline.as_mut().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        crate::video_cmds::grow_duration(t, len);
        t.current = target;
        t.clamp();
        Ok(json!({"frame": t.current, "frames": len, "moved": true, "duration": t.duration}))
    })
}

fn navigate_kind(s: &mut Session, cmd: &str, kind: CelKind, forward: bool) -> Result<Value> {
    let (cur, target, len) = {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        let id = st.active_layer.ok_or_else(|| bad(cmd, "select an animation layer"))?;
        let layer = st.doc.layer(id).ok_or(EngineError::NoLayer(id))?;
        let v = layer.video.as_ref().ok_or_else(no_cels)?;
        let t = st.doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let target = if forward {
            let start = after_slot(v, t.current);
            (start..v.len()).find(|&i| {
                v.cel_at(i)
                    .filter(|c| !c.is_empty())
                    .and_then(|c| v.cel(c))
                    .is_some_and(|cel| cel.kind == kind)
            })
        } else {
            let mut head = t.current.min(v.len());
            if let Some(cur_id) = v.cel_at(t.current).filter(|c| !c.is_empty()) {
                while head > 0 && v.cel_at(head - 1) == Some(cur_id) {
                    head -= 1;
                }
            }
            (0..head)
                .rev()
                .find(|&i| {
                    v.cel_at(i)
                        .filter(|c| !c.is_empty())
                        .and_then(|c| v.cel(c))
                        .is_some_and(|cel| cel.kind == kind)
                })
                .map(|mut found| {
                    if let Some(cid) = v.cel_at(found) {
                        while found > 0 && v.cel_at(found - 1) == Some(cid) {
                            found -= 1;
                        }
                    }
                    found
                })
        };
        (t.current, target, v.len())
    };
    let Some(target) = target else {
        return Ok(json!({"frame": cur, "frames": len, "moved": false}));
    };
    edit_navigation(s, |doc| {
        let t = doc.timeline.as_mut().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        crate::video_cmds::grow_duration(t, len);
        t.current = target;
        t.clamp();
        Ok(json!({"frame": t.current, "frames": len, "moved": true, "duration": t.duration}))
    })
}

fn set_step(s: &mut Session, p: &Value) -> Result<Value> {
    let max = photocraft_doc::video::MAX_STEP;
    let step = p
        .get("step")
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok())
        .filter(|n| (1..=max).contains(n))
        .ok_or_else(|| bad("animation.setStep", format!("`step` must be a whole number from 1 to {max}")))?;
    edit_navigation(s, |doc| {
        let t = doc.timeline.as_mut().ok_or_else(|| bad("animation.setStep", "no timeline (create one first)"))?;
        t.step = step;
        t.clamp();
        Ok(json!({"step": t.step}))
    })
}

fn exposure_info(s: &Session, p: &Value) -> Result<Value> {
    let cmd = "animation.exposureInfo";
    let st = s.active().ok_or(EngineError::NoDocument)?;
    let requested = frame_param(cmd, p)?;
    let id = st.active_layer.ok_or_else(|| bad(cmd, "select an animation layer"))?;
    let layer = st.doc.layer(id).ok_or(EngineError::NoLayer(id))?;
    let v = layer.video.as_ref().ok_or_else(no_cels)?;
    let playhead = st.doc.timeline.as_ref().map_or(0, |t| t.current);
    let frame = requested.unwrap_or(playhead).min(v.len().saturating_sub(1));
    let total_drawings = v.drawings().count();
    let drawings: Vec<Value> = v
        .drawings()
        .take(MAX_REPORTED_DRAWINGS)
        .map(|(frame, cel, c)| {
            json!({
                "frame": frame,
                "cel": cel.0,
                "kind": c.kind,
                "blank": c.is_blank(),
            })
        })
        .collect();
    let mut out = json!({
        "layer": id.0,
        "name": layer.name,
        "frame": frame,
        "playhead": playhead,
        "frames": v.len(),
        "cels": v.cels.len(),
        "drawings": drawings,
        "drawingsTotal": total_drawings,
        "truncated": total_drawings > MAX_REPORTED_DRAWINGS,
        "currentCel": v.cel_at(frame).map(|c| c.0),
        "step": st.doc.timeline.as_ref().map_or(1, |t| t.step),
        "fps": st.doc.timeline.as_ref().map_or(v.fps, |t| t.fps),
        "overrides": v.overrides.len(),
        "showAltered": v.show_altered,
    });
    if p.get("exposure").and_then(Value::as_bool).unwrap_or(false) && v.len() <= photocraft_doc::video::MAX_FRAMES {
        out["exposure"] = json!(v.exposure.iter().map(|c| c.0).collect::<Vec<u32>>());
    }
    Ok(out)
}

fn parse_optional_layer_id(cmd: &str, p: &Value) -> Result<Option<LayerId>> {
    match p.get("layer") {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_u64()
            .map(|n| Some(LayerId(n)))
            .ok_or_else(|| bad(cmd, "`layer` must be a layer id")),
    }
}

fn parse_loop_mode_opt(cmd: &str, p: &Value) -> Result<Option<VideoLoopMode>> {
    match p.get("mode") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => match s.as_str() {
            "off" => Ok(Some(VideoLoopMode::Off)),
            "loop" => Ok(Some(VideoLoopMode::Loop)),
            "pingPong" | "pingpong" => Ok(Some(VideoLoopMode::PingPong)),
            other => Err(bad(cmd, format!("unknown live loop mode `{other}`"))),
        },
        Some(v) => Err(bad(cmd, format!("`mode` must be \"off\", \"loop\", or \"pingPong\", got {v}"))),
    }
}

fn parse_loop_after_end_opt(cmd: &str, p: &Value) -> Result<Option<VideoLoopAfterEnd>> {
    match p.get("afterEnd") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => match s.as_str() {
            "holdLast" => Ok(Some(VideoLoopAfterEnd::HoldLast)),
            "blank" => Ok(Some(VideoLoopAfterEnd::Blank)),
            "continue" => Ok(Some(VideoLoopAfterEnd::Continue)),
            other => Err(bad(cmd, format!("unknown live loop afterEnd `{other}`"))),
        },
        Some(v) => Err(bad(cmd, format!("`afterEnd` must be \"holdLast\", \"blank\", or \"continue\", got {v}"))),
    }
}

fn parse_loop_usize_opt(cmd: &str, p: &Value, key: &str) -> Result<Option<usize>> {
    match p.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n <= photocraft_doc::video::MAX_FRAMES)
            .map(Some)
            .ok_or_else(|| bad(cmd, format!("`{key}` must be a whole number 0..={}, got {v}", photocraft_doc::video::MAX_FRAMES))),
    }
}

fn parse_loop_repeats_opt(cmd: &str, p: &Value) -> Result<Option<Option<u32>>> {
    let Some(val) = p.get("repeats") else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(Some(None));
    }
    let max_rep = photocraft_doc::video::MAX_FRAMES as u64;
    val.as_u64()
        .filter(|&n| (1..=max_rep).contains(&n))
        .and_then(|n| u32::try_from(n).ok())
        .map(|n| Some(Some(n)))
        .ok_or_else(|| bad(cmd, format!("`repeats` must be null or 1..={max_rep}, got {val}")))
}

fn loop_set(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.loop.set";
    object_param(cmd, p)?;
    let layer_opt = parse_optional_layer_id(cmd, p)?;
    let mode_opt = parse_loop_mode_opt(cmd, p)?;
    let from_opt = parse_loop_usize_opt(cmd, p, "from")?;
    let to_opt = parse_loop_usize_opt(cmd, p, "to")?;
    let repeats_opt = parse_loop_repeats_opt(cmd, p)?;
    let start_offset_opt = parse_loop_usize_opt(cmd, p, "startOffset")?;
    let after_end_opt = parse_loop_after_end_opt(cmd, p)?;

    s.edit("Set Live Loop", move |doc, active| {
        crate::video_cmds::store(doc);
        let target_id = layer_opt.or(*active).ok_or_else(|| bad(cmd, "select an animation layer"))?;
        let layer = doc.layer_mut(target_id).ok_or(EngineError::NoLayer(target_id))?;
        let v = layer.video.as_mut().ok_or_else(no_cels)?;
        let was_off = !v.live_loop.is_active();
        if let Some(m) = mode_opt {
            v.live_loop.mode = m;
        }
        if was_off && v.live_loop.is_active() && from_opt.is_none() && to_opt.is_none() {
            let (df, dt) = v.drawn_frame_span().unwrap_or((0, v.len().saturating_sub(1)));
            v.live_loop.from = df;
            v.live_loop.to = dt;
        }
        if let Some(f) = from_opt {
            v.live_loop.from = f;
        }
        if let Some(t) = to_opt {
            v.live_loop.to = t;
            if from_opt.is_none() && v.live_loop.from > t {
                v.live_loop.from = t;
            }
        }
        if let Some(r) = repeats_opt {
            v.live_loop.repeats = r;
        }
        if let Some(off) = start_offset_opt {
            v.live_loop.start_offset = off;
        }
        if let Some(ae) = after_end_opt {
            v.live_loop.after_end = ae;
        }
        v.live_loop.sanitize(v.len());
        let out_loop = v.live_loop;
        v.touch();
        crate::video_cmds::sync(doc);
        Ok(json!({ "layer": target_id.0, "liveLoop": out_loop }))
    })
}

fn materialize_baked_frame(
    v: &mut VideoData,
    snapshot: &VideoData,
    f: usize,
    cycle_cels: &mut std::collections::HashMap<(usize, CelId), CelId>,
) {
    let (baked_cid, src_for_override) = match snapshot.resolve_frame(f) {
        ResolvedVideoFrame::Blank => (CelId::EMPTY, None),
        ResolvedVideoFrame::Direct(src) => (snapshot.cel_at(src).unwrap_or(CelId::EMPTY), Some(src)),
        ResolvedVideoFrame::Looped { source, cycle_index, .. } => {
            let orig_cid = snapshot.cel_at(source).unwrap_or(CelId::EMPTY);
            let cid = if orig_cid.is_empty() {
                CelId::EMPTY
            } else if let Some(&existing) = cycle_cels.get(&(cycle_index, orig_cid)) {
                existing
            } else if let Some(orig_cel) = snapshot.cel(orig_cid) {
                let cloned = v.push_cel(orig_cel.clone());
                cycle_cels.insert((cycle_index, orig_cid), cloned);
                cloned
            } else {
                CelId::EMPTY
            };
            (cid, Some(source))
        }
    };
    if let Some(slot) = v.exposure.get_mut(f) {
        *slot = baked_cid;
    }
    if let Some(ov) = src_for_override.and_then(|src| snapshot.overrides.at(src)) {
        v.overrides.set(f, ov.clone());
    } else {
        v.overrides.clear(f);
    }
}

fn loop_bake(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.loop.bake";
    object_param(cmd, p)?;
    let layer_opt = parse_optional_layer_id(cmd, p)?;
    let until_opt = match p.get("untilFrame") {
        None | Some(Value::Null) => None,
        Some(v) => Some(
            v.as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .filter(|&n| n < photocraft_doc::video::MAX_FRAMES)
                .ok_or_else(|| bad(cmd, format!("`untilFrame` must be 0..{}, got {v}", photocraft_doc::video::MAX_FRAMES)))?,
        ),
    };

    s.edit("Bake Loop to Frames", move |doc, active| {
        crate::video_cmds::store(doc);
        let fmt = doc.pixel_format();
        let target_id = layer_opt.or(*active).ok_or_else(|| bad(cmd, "select an animation layer"))?;
        let tl_last = doc.timeline.as_ref().map(|t| t.duration.saturating_sub(1));
        let layer = doc.layer_mut(target_id).ok_or(EngineError::NoLayer(target_id))?;
        let v = layer.video.as_mut().ok_or_else(no_cels)?;
        if !v.live_loop.is_active() {
            return Err(bad(cmd, "live loop is not active on this layer"));
        }
        let default_until = tl_last.unwrap_or_else(|| v.len().saturating_sub(1));
        let target_end = until_opt.unwrap_or(default_until).min(photocraft_doc::video::MAX_FRAMES - 1);
        let snapshot = v.clone();
        if v.exposure.len() <= target_end {
            v.resize(target_end + 1, fmt);
        }
        let mut cycle_cels: std::collections::HashMap<(usize, CelId), CelId> = std::collections::HashMap::new();
        for f in 0..=target_end {
            materialize_baked_frame(v, &snapshot, f, &mut cycle_cels);
        }
        v.live_loop = VideoLoop::default();
        v.compact();
        v.touch();
        let new_len = v.len();
        let cels_count = v.cels.len();
        if let Some(t) = &mut doc.timeline {
            crate::video_cmds::grow_duration(t, new_len);
        }
        crate::video_cmds::sync(doc);
        Ok(json!({ "layer": target_id.0, "bakedFrames": target_end + 1, "cels": cels_count }))
    })
}

macro_rules! spec {
    ($id:expr, $label:expr, $params:expr, $en:expr, $run:expr) => {
        CommandSpec { id: $id, label: $label, menu: &[], shortcut: None, params: $params, enabled: $en, journal: false, run: $run }
    };
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        spec!(
            "animation.insertCel",
            "Insert Cel",
            r#"{frame?:current, after?:false, useStep?:false} → {frame, cel, frames, cels}"#,
            has_video,
            |s, p| insert_cel(s, p)
        ),
        spec!(
            "animation.duplicateCel",
            "Duplicate Cel",
            r#"{frame?:current, after?:false, useStep?:false} → {frame, cel, frames, cels}"#,
            has_video_or_keyed,
            |s, p| duplicate_cel(s, p)
        ),
        spec!(
            "animation.deleteCel",
            "Delete Cel",
            r#"{frame?:current, frames?:[usize,…]} → {frame, cleared?, frames, cels}"#,
            has_video,
            |s, p| delete_cel(s, p)
        ),
        spec!(
            "animation.hold",
            "Hold Cel",
            r#"{frame?:current, by?:1, useStep?:false, linked?:false} → {frame, cel?, frames?, cels?, layersUpdated?}"#,
            has_video_or_video_group,
            |s, p| hold(s, p)
        ),
        spec!(
            "animation.reduceHold",
            "Reduce Hold",
            r#"{frame?:current, by?:1, useStep?:false, linked?:false} → {frame, reduced, frames?, cels?, layersUpdated?}"#,
            has_video_or_video_group,
            |s, p| reduce_hold(s, p)
        ),
        spec!(
            "animation.unlinkCel",
            "Unlink Cel",
            r#"{frame?:current, splitHold?:false} → {frame, cel, frames, cels}"#,
            has_video,
            |s, p| unlink_cel(s, p)
        ),
        spec!(
            "animation.setAutoUnlink",
            "Auto-Unlink Held Frames on Paint",
            r#"{enabled:bool} → {autoUnlink}"#,
            |_| Ok(()),
            |s, p| set_auto_unlink(s, p)
        ),
        spec!(
            "animation.setAutoClassify",
            "Auto-Classify New Drawings",
            r#"{enabled:bool} → {autoClassify}"#,
            |_| Ok(()),
            |s, p| set_auto_classify(s, p)
        ),
        spec!(
            "animation.frame.toggleVisible",
            "Toggle Frame Visibility",
            r#"{layer?:id, frame?:current, frames?:[usize], targets?:[{layer,frames}], visible?:bool} → {updated, hidden}"#,
            has_video,
            |s, p| toggle_frame_visible(s, p)
        ),
        spec!(
            "animation.cel.setKind",
            "Set Cel Kind",
            r#"{frame?:current, frames?:[usize], kind:"key"|"breakdown"|"inBetween"} → {kind, updated}"#,
            has_video,
            |s, p| set_cel_kind(s, p)
        ),
        spec!(
            "animation.cel.stretch",
            "Stretch Cel Hold",
            r#"{frame?:current, delta:i64, clearOnly?:false, linked?:false} → {frame, frames, cels, span}"#,
            has_video,
            |s, p| stretch_cel(s, p)
        ),
        spec!("animation.nextKey", "Next Key", r#"{} → {frame, frames, moved}"#, has_video, |s, _p| navigate_kind(s, "animation.nextKey", CelKind::Key, true)),
        spec!(
            "animation.previousKey",
            "Previous Key",
            r#"{} → {frame, frames, moved}"#,
            has_video,
            |s, _p| navigate_kind(s, "animation.previousKey", CelKind::Key, false)
        ),
        CommandSpec {
            id: "animation.nextDrawing",
            label: "Next Drawing",
            menu: &[],
            shortcut: Some("Alt+Shift+PageDown"),
            params: "{} → {frame, frames, moved}",
            enabled: has_video,
            journal: false,
            run: |s, _p| navigate(s, "animation.nextDrawing", true),
        },
        CommandSpec {
            id: "animation.previousDrawing",
            label: "Previous Drawing",
            menu: &[],
            shortcut: Some("Alt+Shift+PageUp"),
            params: "{} → {frame, frames, moved}",
            enabled: has_video,
            journal: false,
            run: |s, _p| navigate(s, "animation.previousDrawing", false),
        },
        spec!("animation.setStep", "Drawing Step", r#"{step} → {step}"#, has_video, |s, p| set_step(s, p)),
        spec!(
            "animation.exposureInfo",
            "Exposure Info",
            r#"{frame?:current, exposure?:false} → {frames, cels, drawings, …}"#,
            has_video,
            |s, p| exposure_info(s, p)
        ),
        spec!(
            "animation.loop.set",
            "Set Live Loop",
            r#"{layer?:id, mode?:"off"|"loop"|"pingPong", from?:usize, to?:usize, repeats?:u32|null, startOffset?:usize, afterEnd?:"holdLast"|"blank"|"continue"} → {layer, liveLoop}"#,
            has_any_video,
            |s, p| loop_set(s, p)
        ),
        spec!(
            "animation.loop.bake",
            "Bake Loop to Frames",
            r#"{layer?:id, untilFrame?:usize} → {layer, bakedFrames, cels}"#,
            has_any_video,
            |s, p| loop_bake(s, p)
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use photocraft_doc::{CelId, LayerId};
    fn session() -> Session {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 16, "height": 16})).unwrap();
        s.execute("timeline.create", json!({"duration": 12, "fps": 24.0})).unwrap();
        let r = s.execute("layer.videoLayers.newBlankVideoLayer", json!({})).unwrap();
        assert!(r["layer"].as_u64().is_some());
        s
    }

    fn layer_id(s: &Session) -> LayerId {
        s.active().unwrap().active_layer.unwrap()
    }

    fn video(s: &Session) -> &VideoData {
        s.active().unwrap().doc.layer(layer_id(s)).unwrap().video.as_ref().unwrap()
    }

    fn frames(s: &Session) -> usize {
        video(s).len()
    }

    fn exposure(s: &Session) -> Vec<CelId> {
        video(s).exposure.clone()
    }

    #[test]
    fn insert_duplicate_delete() {
        let mut s = session();
        let start = frames(&s);
        let r = s.execute("animation.insertCel", json!({})).unwrap();
        assert_eq!(r["frame"], 0);
        assert_eq!(frames(&s), start + 1);

        let r = s.execute("animation.duplicateCel", json!({"frame": 0})).unwrap();
        assert_eq!(r["frame"], 1);
        assert_eq!(frames(&s), start + 2);
        let e = exposure(&s);
        assert_ne!(e[0], e[1], "the copy is its own drawing");
        assert_eq!(e[2], CelId::EMPTY);

        s.execute("animation.deleteCel", json!({"frame": 1})).unwrap();
        assert_eq!(exposure(&s)[1], CelId::EMPTY);
        assert_eq!(frames(&s), start + 2, "deleting a cel keeps its frame");
    }

    #[test]
    fn holds_reduce_and_unlink() {
        let mut s = session();
        s.execute("animation.insertCel", json!({})).unwrap();
        s.execute("animation.duplicateCel", json!({"frame": 0})).unwrap();
        // Frame 0 is drawing A; frame 1 is its copy B.
        let a = exposure(&s)[0];
        let b = exposure(&s)[1];
        assert_ne!(a, b);

        s.execute("animation.hold", json!({"frame": 0})).unwrap();
        let e = exposure(&s);
        assert_eq!(&e[0..3], &[a, a, b]);

        s.execute("animation.reduceHold", json!({"frame": 1})).unwrap();
        let e = exposure(&s);
        assert_eq!(&e[0..2], &[a, b]);

        // Hold again and fork the held copy.
        s.execute("animation.hold", json!({"frame": 0})).unwrap();
        let r = s.execute("animation.unlinkCel", json!({"frame": 1})).unwrap();
        let fork = CelId(u32::try_from(r["cel"].as_u64().unwrap()).unwrap());
        let e = exposure(&s);
        assert_eq!(e[0], a);
        assert_eq!(e[1], fork);
        assert_ne!(e[1], e[0]);
    }

    #[test]
    fn drawings_navigate_by_exposure() {
        let mut s = session();
        s.execute("animation.hold", json!({"frame": 0})).unwrap();
        s.execute("animation.hold", json!({"frame": 0})).unwrap();
        s.execute("timeline.setFrame", json!({"frame": 0})).unwrap();
        let r = s.execute("animation.nextDrawing", json!({})).unwrap();
        // One drawing across the whole timeline: there is nowhere to go.
        assert_eq!(r["frame"], 0);
        assert_eq!(r["moved"], false);

        // A second drawing after the hold gives the next button a target.
        s.execute("animation.insertCel", json!({"frame": 3})).unwrap();
        s.execute("animation.duplicateCel", json!({"frame": 3})).unwrap();
        s.execute("timeline.setFrame", json!({"frame": 0})).unwrap();
        let r = s.execute("animation.nextDrawing", json!({})).unwrap();
        assert_eq!(r["frame"], 3);
        let r = s.execute("animation.previousDrawing", json!({})).unwrap();
        assert_eq!(r["frame"], 2);
    }

    #[test]
    fn step_is_kept_in_range() {
        let mut s = session();
        assert_eq!(s.execute("animation.setStep", json!({"step": 3})).unwrap()["step"], 3);
        assert_eq!(s.active().unwrap().doc.timeline.as_ref().unwrap().step, 3);
        assert_eq!(s.execute("animation.setStep", json!({"step": 300})).unwrap()["step"], 300);
        assert_eq!(s.active().unwrap().doc.timeline.as_ref().unwrap().step, 300);
        assert_eq!(s.execute("animation.setStep", json!({"step": 500})).unwrap()["step"], 500);
        assert_eq!(s.active().unwrap().doc.timeline.as_ref().unwrap().step, 500);
        assert!(s.execute("animation.setStep", json!({"step": 0})).is_err());
        assert!(s.execute("animation.setStep", json!({"step": 501})).is_err());
        assert!(s.execute("animation.setStep", json!({"step": "3"})).is_err());
        assert!(s.execute("animation.setStep", json!({})).is_err());
    }

    #[test]
    fn exposure_info_reports_the_stack() {
        let mut s = session();
        s.execute("animation.insertCel", json!({})).unwrap();
        s.execute("animation.duplicateCel", json!({"frame": 0})).unwrap();
        let r = s.execute("animation.exposureInfo", json!({"frame": 1, "exposure": true})).unwrap();
        assert_eq!(r["frames"], frames(&s));
        assert!(r["cels"].as_u64().unwrap() >= 2);
        assert_eq!(r["drawings"].as_array().unwrap().len(), 3);
        assert_eq!(r["drawings"][0]["frame"], 0);
        assert_eq!(r["drawings"][1]["frame"], 1);
        assert_eq!(r["currentCel"].as_u64().unwrap(), exposure(&s)[1].0 as u64);
        assert_eq!(r["exposure"].as_array().unwrap().len(), frames(&s));
        assert_eq!(r["step"], 1);
    }

    #[test]
    fn cel_edits_are_one_history_step() {
        let mut s = session();
        let start = frames(&s);
        s.execute("animation.insertCel", json!({})).unwrap();
        assert_eq!(frames(&s), start + 1);
        assert!(s.undo(), "inserting a cel is undoable");
        assert_eq!(frames(&s), start);
    }

    #[test]
    fn commands_fail_gracefully() {
        // No document at all.
        let mut empty = Session::new();
        for id in ["animation.insertCel", "animation.hold", "animation.nextDrawing", "animation.exposureInfo"] {
            assert!(empty.execute(id, json!({})).is_err(), "{id} needs a document");
        }

        // A document with no animation layer.
        let mut plain = Session::new();
        plain.execute("file.new", json!({"width": 8, "height": 8})).unwrap();
        for id in ["animation.insertCel", "animation.duplicateCel", "animation.deleteCel", "animation.hold", "animation.reduceHold", "animation.unlinkCel"] {
            assert!(plain.execute(id, json!({})).is_err(), "{id} needs an animation layer");
        }

        let mut s = session();
        // Out of range and wrong-typed frames.
        assert!(s.execute("animation.deleteCel", json!({"frame": 9_999})).is_err());
        assert!(s.execute("animation.hold", json!({"frame": 9_999})).is_err());
        assert!(s.execute("animation.unlinkCel", json!({"frame": 9_999})).is_err());
        assert!(s.execute("animation.deleteCel", json!({"frame": "1"})).is_err());
        assert!(s.execute("animation.hold", json!({"by": 0})).is_err());
        assert!(s.execute("animation.hold", json!({"by": -1})).is_err());
        // Unlink needs a held drawing, not a lone one.
        s.execute("animation.insertCel", json!({})).unwrap();
        assert!(s.execute("animation.unlinkCel", json!({"frame": 0})).is_err());
        // Reduce on a lone non-held drawing changes nothing and is not an error.
        let r = s.execute("animation.reduceHold", json!({"frame": 0})).unwrap();
        assert_eq!(r["reduced"], false);
    }

    #[test]
    fn inserting_stops_at_the_frame_cap() {
        let mut s = session();
        let id = layer_id(&s);
        if let Some(st) = s.active_mut() {
            let doc = Arc::make_mut(&mut st.doc);
            let layer = doc.layer_mut(id).unwrap();
            let v = layer.video.as_mut().unwrap();
            v.exposure.resize(photocraft_doc::video::MAX_FRAMES, CelId::EMPTY);
        }
        assert!(s.execute("animation.insertCel", json!({"frame": 0})).is_err());
        assert!(s.execute("animation.duplicateCel", json!({"frame": 0})).is_err());
        assert!(s.execute("animation.hold", json!({"frame": 0, "by": 1})).is_err());
    }

    #[test]
    fn insert_after_with_step_advances_playhead_and_syncs_other_layers() {
        let mut s = session();
        let first = layer_id(&s);
        let second = LayerId(s.execute("layer.new.layer", json!({})).unwrap()["layer"].as_u64().unwrap());
        s.execute("layer.select", json!({"layer": first.0})).unwrap();
        s.execute("animation.setStep", json!({"step": 3})).unwrap();
        let start = frames(&s);
        s.execute("timeline.setFrame", json!({"frame": 1})).unwrap();

        let r = s.execute("animation.insertCel", json!({"frame": 1, "after": true, "useStep": true})).unwrap();
        assert_eq!(r["frame"], 2);
        assert_eq!(frames(&s), start + 3);
        assert_eq!(s.active().unwrap().doc.timeline.as_ref().unwrap().current, 2);
        assert_eq!(s.active().unwrap().doc.timeline.as_ref().unwrap().duration, start + 3);
        let second_v = s.active().unwrap().doc.layer(second).unwrap().video.as_ref().unwrap();
        assert_eq!(second_v.len(), start + 3, "other video layers grow with blank cels");
        assert_eq!(exposure(&s)[2], exposure(&s)[3]);
        assert_eq!(exposure(&s)[3], exposure(&s)[4]);
    }

    #[test]
    fn auto_unlink_splits_hold_in_single_undo_step_and_set_kind_navigates_keys() {
        let mut s = session();
        s.execute("select.rect", json!({"x": 2, "y": 2, "width": 4, "height": 4})).unwrap();
        s.execute("edit.fill", json!({"color": "#ff0000"})).unwrap();
        s.execute("animation.hold", json!({"frame": 0, "by": 3})).unwrap();
        let orig = exposure(&s)[0];
        assert_eq!(&exposure(&s)[0..4], &[orig, orig, orig, orig]);

        s.execute("animation.setAutoUnlink", json!({"enabled": true})).unwrap();
        s.execute("timeline.setFrame", json!({"frame": 2})).unwrap();
        s.execute("edit.fill", json!({"color": "#00ff00"})).unwrap();

        let e = exposure(&s);
        assert_eq!(e[0], orig);
        assert_eq!(e[1], orig);
        assert_ne!(e[2], orig);
        assert_eq!(e[2], e[3], "splitting a hold preserves downstream hold frames");

        assert!(s.undo(), "paint + split hold share one undo step");
        assert_eq!(&exposure(&s)[0..4], &[orig, orig, orig, orig]);

        s.execute("animation.cel.setKind", json!({"frame": 0, "kind": "key"})).unwrap();
        s.execute("animation.duplicateCel", json!({"frame": 0, "after": true})).unwrap();
        s.execute("animation.cel.setKind", json!({"frame": 4, "kind": "breakdown"})).unwrap();
        s.execute("animation.duplicateCel", json!({"frame": 4, "after": true})).unwrap();
        s.execute("animation.cel.setKind", json!({"frame": 5, "kind": "key"})).unwrap();
        s.execute("timeline.setFrame", json!({"frame": 0})).unwrap();
        assert_eq!(s.execute("animation.nextKey", json!({})).unwrap()["frame"], 5);
        assert_eq!(s.execute("animation.previousKey", json!({})).unwrap()["frame"], 0);
    }

    #[test]
    fn stretch_fills_empty_before_pushing_and_rejects_bad_params() {
        let mut s = session();
        s.execute("select.rect", json!({"x": 1, "y": 1, "width": 3, "height": 3})).unwrap();
        s.execute("edit.fill", json!({"color": "#ff0000"})).unwrap();
        let orig = exposure(&s)[0];
        let start = frames(&s);

        // Stretch by +2 eats two empty slots without growing total frames.
        let r = s.execute("animation.cel.stretch", json!({"frame": 0, "delta": 2})).unwrap();
        assert_eq!(r["span"], 3);
        assert_eq!(frames(&s), start);
        assert_eq!(&exposure(&s)[0..3], &[orig, orig, orig]);

        // Shrink by -1 clears in place with clearOnly=true.
        let r = s.execute("animation.cel.stretch", json!({"frame": 0, "delta": -1, "clearOnly": true})).unwrap();
        assert_eq!(r["span"], 2);
        assert_eq!(frames(&s), start);
        assert_eq!(exposure(&s)[2], CelId::EMPTY);

        // Hostile params fail cleanly.
        assert!(s.execute("animation.setAutoUnlink", json!({})).is_err());
        assert!(s.execute("animation.cel.setKind", json!({"frame": 11, "kind": "key"})).is_err());
        assert!(s.execute("animation.cel.setKind", json!({"frame": 0, "kind": "bogus"})).is_err());
        assert!(s.execute("animation.cel.stretch", json!({"frame": 0, "delta": 99_999})).is_err());
        assert!(s.execute("animation.hold", json!({"linked": "yes"})).is_err());
    }

    #[test]
    fn linked_hold_reduce_and_stretch_sync_all_unlocked_layers_in_one_undo_step() {
        let mut s = session();
        let layer1 = layer_id(&s);
        let layer2 = LayerId(s.execute("layer.new.layer", json!({"name": "Layer2"})).unwrap()["layer"].as_u64().unwrap());
        let locked_layer = LayerId(s.execute("layer.new.layer", json!({"name": "Locked"})).unwrap()["layer"].as_u64().unwrap());

        // Paint on frame 0 in all three layers, then position-lock the third layer.
        for lid in [layer1, layer2, locked_layer] {
            s.execute("layer.select", json!({"layer": lid.0})).unwrap();
            s.execute("select.rect", json!({"x": 1, "y": 1, "width": 3, "height": 3})).unwrap();
            s.execute("edit.fill", json!({"color": "#ff0000"})).unwrap();
            s.execute("select.deselect", json!({})).unwrap();
        }
        s.execute("layer.setProps", json!({"layer": locked_layer.0, "locks": {"position": true}})).unwrap();
        s.execute("layer.select", json!({"layer": layer1.0})).unwrap();

        let start = frames(&s);
        let r = s.execute("animation.hold", json!({"frame": 0, "by": 2, "linked": true})).unwrap();
        assert_eq!(r["linked"], true);
        assert_eq!(r["layersUpdated"], 2);
        assert_eq!(frames(&s), start + 2);
        let v2 = s.active().unwrap().doc.layer(layer2).unwrap().video.as_ref().unwrap();
        assert_eq!(v2.cel_at(0), v2.cel_at(1));
        assert_eq!(v2.cel_at(1), v2.cel_at(2));
        let v_locked = s.active().unwrap().doc.layer(locked_layer).unwrap().video.as_ref().unwrap();
        assert_ne!(v_locked.cel_at(0), v_locked.cel_at(1), "locked layer is not retimed");

        // Single undo reverts both unlocked layers together.
        assert!(s.undo());
        assert_eq!(frames(&s), start);
        let v2_after_undo = s.active().unwrap().doc.layer(layer2).unwrap().video.as_ref().unwrap();
        assert_ne!(v2_after_undo.cel_at(0), v2_after_undo.cel_at(1));

        // Linked stretch (+1) and linked reduceHold (-1) keep layers in lockstep.
        s.execute("animation.cel.stretch", json!({"frame": 0, "delta": 1, "linked": true})).unwrap();
        let v2_stretched = s.active().unwrap().doc.layer(layer2).unwrap().video.as_ref().unwrap();
        assert_eq!(v2_stretched.cel_at(0), v2_stretched.cel_at(1));
        s.execute("animation.reduceHold", json!({"frame": 0, "by": 1, "linked": true})).unwrap();
        assert_eq!(frames(&s), start);
    }

    #[test]
    fn group_scoped_hold_and_reduce_retiming() {
        let mut s = session();
        let outside = layer_id(&s);
        let child_a = LayerId(s.execute("layer.new.layer", json!({"name": "CharA"})).unwrap()["layer"].as_u64().unwrap());
        let child_b = LayerId(s.execute("layer.new.layer", json!({"name": "CharB"})).unwrap()["layer"].as_u64().unwrap());
        s.execute("layer.select", json!({"layer": child_a.0})).unwrap();
        s.execute("layer.select", json!({"layer": child_b.0, "mode": "add"})).unwrap();
        let group = LayerId(s.execute("layer.groupLayers", json!({"name": "Character"})).unwrap()["layer"].as_u64().unwrap());
        for child in [child_a, child_b] {
            s.execute("layer.select", json!({"layer": child.0})).unwrap();
            s.execute("select.rect", json!({"x": 1, "y": 1, "width": 3, "height": 3})).unwrap();
            s.execute("edit.fill", json!({"color": "#00ff00"})).unwrap();
            s.execute("select.deselect", json!({})).unwrap();
        }
        s.execute("layer.select", json!({"layer": outside.0})).unwrap();
        s.execute("select.rect", json!({"x": 1, "y": 1, "width": 3, "height": 3})).unwrap();
        s.execute("edit.fill", json!({"color": "#ff0000"})).unwrap();
        s.execute("select.deselect", json!({})).unwrap();

        let outside_c0 = s.active().unwrap().doc.layer(outside).unwrap().video.as_ref().unwrap().cel_at(0);
        s.execute("layer.select", json!({"layer": group.0})).unwrap();
        let r = s.execute("animation.hold", json!({"frame": 0, "by": 2})).unwrap();
        assert_eq!(r["layersUpdated"], 2);
        let doc = &s.active().unwrap().doc;
        let va = doc.layer(child_a).unwrap().video.as_ref().unwrap();
        let vb = doc.layer(child_b).unwrap().video.as_ref().unwrap();
        assert_eq!(va.cel_at(0), va.cel_at(2));
        assert_eq!(vb.cel_at(0), vb.cel_at(2));
        let vo = doc.layer(outside).unwrap().video.as_ref().unwrap();
        assert_eq!(vo.cel_at(0), outside_c0);
        assert_ne!(vo.cel_at(1), outside_c0, "outside layer must not be retimed by group hold");

        assert!(s.undo());
        let va_undo = s.active().unwrap().doc.layer(child_a).unwrap().video.as_ref().unwrap();
        assert_ne!(va_undo.cel_at(0), va_undo.cel_at(1));
    }

    #[test]
    fn delete_cel_clears_mixed_empty_and_drawn_frames_in_one_undo_step() {
        let mut s = session();
        s.execute("timeline.setFrame", json!({"frame": 0})).unwrap();
        s.execute("select.rect", json!({"x": 0, "y": 0, "width": 4, "height": 4})).unwrap();
        s.execute("edit.fill", json!({"color": "#ff0000"})).unwrap();
        s.execute("timeline.setFrame", json!({"frame": 2})).unwrap();
        s.execute("edit.fill", json!({"color": "#00ff00"})).unwrap();
        s.execute("select.deselect", json!({})).unwrap();
        // Frame 1 is empty, 0 and 2 are drawn.
        let r = s.execute("animation.deleteCel", json!({"frames": [0, 1, 2]})).unwrap();
        assert_eq!(r["cleared"], 2);
        let v = video(&s);
        assert!(v.cel_at(0).unwrap().is_empty());
        assert!(v.cel_at(1).unwrap().is_empty());
        assert!(v.cel_at(2).unwrap().is_empty());
        assert!(s.undo());
        let v_back = video(&s);
        assert!(!v_back.cel_at(0).unwrap().is_empty());
        assert!(!v_back.cel_at(2).unwrap().is_empty());
    }

    #[test]
    fn translate_with_frames_moves_multiple_cels_without_double_shifting() {
        let mut s = session();
        s.execute("timeline.setFrame", json!({"frame": 0})).unwrap();
        s.execute("select.rect", json!({"x": 0, "y": 0, "width": 2, "height": 2})).unwrap();
        s.execute("edit.fill", json!({"color": "#ff0000"})).unwrap();
        s.execute("timeline.setFrame", json!({"frame": 2})).unwrap();
        s.execute("edit.fill", json!({"color": "#0000ff"})).unwrap();
        s.execute("select.deselect", json!({})).unwrap();
        s.execute("timeline.setFrame", json!({"frame": 0})).unwrap();

        s.execute("layer.translate", json!({"dx": 4, "dy": 3, "frames": [0, 1, 2]})).unwrap();
        let v = video(&s);
        // Frame 0 moved from (0..2, 0..2) to (4..6, 3..5) exactly once:
        assert!(v.frame(0).unwrap().rgba(5, 4)[0] > 0.9);
        assert!(v.frame(0).unwrap().rgba(0, 0)[3] < 0.05);
        // Frame 2 ALSO moved to (4..6, 3..5):
        assert!(v.frame(2).unwrap().rgba(5, 4)[2] > 0.9);
        assert!(v.frame(2).unwrap().rgba(0, 0)[3] < 0.05);

        assert!(s.undo());
        let v_back = video(&s);
        assert!(v_back.frame(0).unwrap().rgba(1, 1)[0] > 0.9);
        assert!(v_back.frame(2).unwrap().rgba(1, 1)[2] > 0.9);
    }

    #[test]
    fn hold_and_reduce_respect_use_step_in_one_undo_step() {
        let mut s = session();
        s.execute("animation.setStep", json!({"step": 3})).unwrap();
        let initial_len = video(&s).len();

        // Omitting useStep keeps the default by=1 behavior.
        s.execute("animation.hold", json!({"frame": 0})).unwrap();
        assert_eq!(video(&s).len(), initial_len + 1);
        assert!(s.undo());
        assert_eq!(video(&s).len(), initial_len);

        // useStep: true extends by Timeline.step (3 frames) in a single Undo step.
        s.execute("animation.hold", json!({"frame": 0, "useStep": true})).unwrap();
        let v_held = video(&s);
        assert_eq!(v_held.len(), initial_len + 3);
        let c0 = v_held.cel_at(0).unwrap();
        assert_eq!(v_held.cel_at(1), Some(c0));
        assert_eq!(v_held.cel_at(2), Some(c0));
        assert_eq!(v_held.cel_at(3), Some(c0));

        // useStep: true reduces by Timeline.step (3 frames) in a single Undo step.
        s.execute("animation.reduceHold", json!({"frame": 0, "useStep": true})).unwrap();
        assert_eq!(video(&s).len(), initial_len);
        assert!(s.undo());
        assert_eq!(video(&s).len(), initial_len + 3);
        assert!(s.undo());
        assert_eq!(video(&s).len(), initial_len);

        assert!(s.execute("animation.hold", json!({"useStep": "yes"})).is_err());
    }

    #[test]
    fn multilayer_targets_execute_in_one_undo_step_and_toggle_visibility() {
        let mut s = session();
        let l1 = layer_id(&s);
        let l2 = LayerId(s.execute("layer.new.layer", json!({"name": "L2"})).unwrap()["layer"].as_u64().unwrap());
        for lid in [l1, l2] {
            s.execute("layer.select", json!({"layer": lid.0})).unwrap();
            for f in [0usize, 1] {
                s.execute("timeline.setFrame", json!({"frame": f})).unwrap();
                s.execute("select.rect", json!({"x": 0, "y": 0, "width": 4, "height": 4})).unwrap();
                s.execute("edit.fill", json!({"color": if f == 0 { "#ff0000" } else { "#00ff00" }})).unwrap();
                s.execute("select.deselect", json!({})).unwrap();
            }
        }
        s.execute("layer.select", json!({"layer": l1.0})).unwrap();
        let targets = json!([
            { "layer": l1.0, "frames": [0, 1] },
            { "layer": l2.0, "frames": [0, 1] }
        ]);

        // Set CelKind across both layers in 1 Undo step.
        s.execute("animation.cel.setKind", json!({"targets": targets, "kind": "breakdown"})).unwrap();
        let v1 = s.active().unwrap().doc.layer(l1).unwrap().video.as_ref().unwrap();
        let v2 = s.active().unwrap().doc.layer(l2).unwrap().video.as_ref().unwrap();
        assert_eq!(v1.cel(v1.cel_at(0).unwrap()).unwrap().kind, CelKind::Breakdown);
        assert_eq!(v2.cel(v2.cel_at(1).unwrap()).unwrap().kind, CelKind::Breakdown);
        assert!(s.undo());
        let v2_back = s.active().unwrap().doc.layer(l2).unwrap().video.as_ref().unwrap();
        assert_eq!(v2_back.cel(v2_back.cel_at(1).unwrap()).unwrap().kind, CelKind::Key);

        // Duplicate In-Place vs Block across multiple layers in 1 Undo step.
        let len_before = frames(&s);
        s.execute("animation.duplicateCel", json!({"targets": targets, "mode": "block"})).unwrap();
        assert_eq!(frames(&s), len_before + 2);
        assert!(s.undo());
        assert_eq!(frames(&s), len_before);

        // Per-frame visibility toggle via FrameOverrides in 1 Undo step.
        let vis_res = s.execute("animation.frame.toggleVisible", json!({"targets": [{"layer": l1.0, "frames": [1]}]})).unwrap();
        assert_eq!(vis_res["hidden"], true);
        let doc = &s.active().unwrap().doc;
        assert!(doc.props_at(doc.layer(l1).unwrap(), 0).visible);
        assert!(!doc.props_at(doc.layer(l1).unwrap(), 1).visible);
        assert!(s.undo());
        let doc_back = &s.active().unwrap().doc;
        assert!(doc_back.props_at(doc_back.layer(l1).unwrap(), 1).visible);

        // Auto-classify newly inserted/drawn cels.
        s.execute("animation.setAutoClassify", json!({"enabled": true})).unwrap();
        s.execute("timeline.setFrame", json!({"frame": 2})).unwrap();
        let ins = s.execute("animation.insertCel", json!({"frame": 1, "after": false})).unwrap();
        let cid = CelId(ins["cel"].as_u64().unwrap() as u32);
        let v_ins = s.active().unwrap().doc.layer(l1).unwrap().video.as_ref().unwrap();
        assert_eq!(v_ins.cel(cid).unwrap().kind, CelKind::Breakdown);

        // Multi-layer deleteCel clears all selected cells in 1 Undo step.
        s.execute("animation.deleteCel", json!({"targets": targets})).unwrap();
        let doc_clr = &s.active().unwrap().doc;
        assert!(doc_clr.layer(l1).unwrap().video.as_ref().unwrap().cel_at(0).unwrap().is_empty());
        assert!(doc_clr.layer(l2).unwrap().video.as_ref().unwrap().cel_at(0).unwrap().is_empty());
        assert!(s.undo());
        assert!(!s.active().unwrap().doc.layer(l2).unwrap().video.as_ref().unwrap().cel_at(0).unwrap().is_empty());
    }

    #[test]
    fn reduce_hold_shrinks_empty_frames_single_layer_at_start_and_end_and_preserves_unlinked_layer() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 16, "height": 16})).unwrap();
        s.execute("timeline.create", json!({"duration": 15, "fps": 24.0})).unwrap();
        s.execute("layer.videoLayers.newBlankVideoLayer", json!({})).unwrap();
        s.execute("animation.setStep", json!({"step": 3})).unwrap();

        // Single animation layer with 15 empty frames: reduceHold at frame 0 with Step=3 -> 12 frames + timeline 12.
        assert_eq!(frames(&s), 15);
        assert_eq!(s.active().unwrap().doc.timeline.as_ref().unwrap().duration, 15);
        let r0 = s.execute("animation.reduceHold", json!({"frame": 0, "useStep": true})).unwrap();
        assert_eq!(r0["reduced"], true);
        assert_eq!(frames(&s), 12);
        let tl = s.active().unwrap().doc.timeline.as_ref().unwrap();
        assert_eq!((tl.duration, tl.work_end), (12, 12));

        // Undo back to 15 and reduce from the last empty frame (frame 14): must also shrink to 12 frames.
        assert!(s.undo());
        assert_eq!(frames(&s), 15);
        let r_end = s.execute("animation.reduceHold", json!({"frame": 14, "useStep": true})).unwrap();
        assert_eq!(r_end["reduced"], true);
        assert_eq!(frames(&s), 12);
        let tl_end = s.active().unwrap().doc.timeline.as_ref().unwrap();
        assert_eq!((tl_end.duration, tl_end.work_end), (12, 12));

        // Undo back to 15, add a second 15-frame video layer, and reduce only the active unlinked layer:
        // active layer shrinks to 12 and MUST NOT be re-padded back to 15 by sync_other_video_lengths.
        assert!(s.undo());
        let l1 = layer_id(&s);
        let l2 = LayerId(s.execute("layer.videoLayers.newBlankVideoLayer", json!({})).unwrap()["layer"].as_u64().unwrap());
        s.execute("layer.select", json!({"layer": l1.0})).unwrap();
        s.execute("animation.reduceHold", json!({"frame": 14, "useStep": true})).unwrap();
        let doc = &s.active().unwrap().doc;
        assert_eq!(doc.layer(l1).unwrap().video.as_ref().unwrap().len(), 12);
        assert_eq!(doc.layer(l2).unwrap().video.as_ref().unwrap().len(), 15);
        assert_eq!(doc.timeline.as_ref().unwrap().duration, 15);
    }

    #[test]
    fn reduce_hold_linked_shrinks_empty_frames_and_handles_active_group() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 16, "height": 16})).unwrap();
        s.execute("timeline.create", json!({"duration": 15, "fps": 24.0})).unwrap();
        let l1 = LayerId(s.execute("layer.videoLayers.newBlankVideoLayer", json!({})).unwrap()["layer"].as_u64().unwrap());
        let l2 = LayerId(s.execute("layer.videoLayers.newBlankVideoLayer", json!({})).unwrap()["layer"].as_u64().unwrap());
        s.execute("animation.setStep", json!({"step": 3})).unwrap();
        s.execute("layer.select", json!({"layer": l1.0})).unwrap();

        let r = s.execute("animation.reduceHold", json!({"frame": 14, "useStep": true, "linked": true})).unwrap();
        assert_eq!(r["reduced"], true);
        assert_eq!(r["linked"], true);
        assert_eq!(r["layersUpdated"], 2);
        let doc = &s.active().unwrap().doc;
        assert_eq!(doc.layer(l1).unwrap().video.as_ref().unwrap().len(), 12);
        assert_eq!(doc.layer(l2).unwrap().video.as_ref().unwrap().len(), 12);
        assert_eq!(doc.timeline.as_ref().unwrap().duration, 12);

        // Linked reduceHold when the active layer is a Group skips the group itself and shrinks unlocked video layers.
        s.execute("layer.select", json!({"layer": l1.0})).unwrap();
        let group = LayerId(s.execute("layer.groupLayers", json!({"name": "G"})).unwrap()["layer"].as_u64().unwrap());
        s.execute("layer.select", json!({"layer": group.0})).unwrap();
        let rg = s.execute("animation.reduceHold", json!({"frame": 11, "useStep": true, "linked": true})).unwrap();
        assert_eq!(rg["reduced"], true);
        assert_eq!(rg["linked"], true);
        assert_eq!(rg["layersUpdated"], 2);
        let doc_g = &s.active().unwrap().doc;
        assert_eq!(doc_g.layer(l1).unwrap().video.as_ref().unwrap().len(), 9);
        assert_eq!(doc_g.layer(l2).unwrap().video.as_ref().unwrap().len(), 9);
        assert_eq!(doc_g.timeline.as_ref().unwrap().duration, 9);
    }

    #[test]
    fn animation_loop_set_echo_paint_and_bake_cow_atomic_undo() {
        let mut s = session();
        // Paint red on frame 0 and blue on frame 1 (held across frame 2 -> [R, B, B]).
        s.execute("timeline.setFrame", json!({"frame": 0})).unwrap();
        s.execute("select.rect", json!({"x": 0, "y": 0, "width": 4, "height": 4})).unwrap();
        s.execute("edit.fill", json!({"color": "#ff0000"})).unwrap();
        s.execute("timeline.setFrame", json!({"frame": 1})).unwrap();
        s.execute("edit.fill", json!({"color": "#0000ff"})).unwrap();
        s.execute("select.deselect", json!({})).unwrap();
        s.execute("animation.cel.stretch", json!({"frame": 1, "delta": 1})).unwrap();

        // Activate Live Loop with auto-detected drawn span (0..=2).
        let set_res = s.execute("animation.loop.set", json!({"mode": "loop"})).unwrap();
        assert_eq!(set_res["liveLoop"]["mode"], "loop");
        assert_eq!(set_res["liveLoop"]["from"], 0);
        assert_eq!(set_res["liveLoop"]["to"], 2);

        // Navigate to echo frame 3 (cycle 1, source 0) and paint green pixel at (8, 8): updates source 0 and cycle 2 (frame 6).
        s.execute("timeline.setFrame", json!({"frame": 3})).unwrap();
        s.execute("select.rect", json!({"x": 8, "y": 8, "width": 2, "height": 2})).unwrap();
        s.execute("edit.fill", json!({"color": "#00ff00"})).unwrap();
        s.execute("select.deselect", json!({})).unwrap();
        assert!(video(&s).frame(0).unwrap().rgba(8, 8)[1] > 0.9, "echo paint writes directly into source cel 0");
        assert!(s.active().unwrap().doc.frame_at(6).doc().layer(layer_id(&s)).unwrap().surface().unwrap().rgba(8, 8)[1] > 0.9);

        // Start offset = 2: frame 0 is Blank; painting on frame 0 must NOT corrupt source frame 0!
        s.execute("animation.loop.set", json!({"startOffset": 2})).unwrap();
        s.execute("timeline.setFrame", json!({"frame": 0})).unwrap();
        s.execute("select.rect", json!({"x": 12, "y": 12, "width": 2, "height": 2})).unwrap();
        s.execute("edit.fill", json!({"color": "#ffffff"})).unwrap();
        s.execute("select.deselect", json!({})).unwrap();
        assert!(video(&s).frame(0).unwrap().rgba(12, 12)[3] < 0.05, "painting on pre-offset Blank slot must not overwrite source 0");

        // Restore startOffset = 0 and bake 9 frames (0..=8 -> 3 cycles of 0..=2).
        s.execute("animation.loop.set", json!({"startOffset": 0})).unwrap();
        let bake_res = s.execute("animation.loop.bake", json!({"untilFrame": 8})).unwrap();
        assert_eq!(bake_res["bakedFrames"], 9);
        let v_baked = video(&s);
        assert!(v_baked.live_loop.is_off());
        // Held frames inside cycle 1 (frames 4 and 5) share one CelId, distinct from cycle 0 (frames 1 and 2).
        assert_eq!(v_baked.cel_at(1), v_baked.cel_at(2));
        assert_eq!(v_baked.cel_at(4), v_baked.cel_at(5));
        assert_ne!(v_baked.cel_at(1), v_baked.cel_at(4));
        assert_ne!(v_baked.cel_at(0), v_baked.cel_at(3));

        // Painting cycle 1 (frame 3) after bake does not mutate cycle 0 (frame 0).
        s.execute("timeline.setFrame", json!({"frame": 3})).unwrap();
        s.execute("select.rect", json!({"x": 10, "y": 10, "width": 2, "height": 2})).unwrap();
        s.execute("edit.fill", json!({"color": "#ffff00"})).unwrap();
        s.execute("select.deselect", json!({})).unwrap();
        assert!(video(&s).frame(3).unwrap().rgba(10, 10)[0] > 0.9);
        assert!(video(&s).frame(0).unwrap().rgba(10, 10)[3] < 0.05);

        // Undo paint, then 1 atomic Undo restores live_loop!
        assert!(s.undo());
        assert!(s.undo());
        assert_eq!(video(&s).live_loop.mode, VideoLoopMode::Loop);
        assert_eq!((video(&s).live_loop.from, video(&s).live_loop.to), (0, 2));
    }
}
