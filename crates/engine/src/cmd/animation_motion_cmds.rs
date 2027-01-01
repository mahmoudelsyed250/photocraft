//! Per-layer keyframed motion commands: author, edit, shift, clear, toggle, and inspect
//! [`LayerMotion`] scalar tracks and transform pivot with atomic 1-Undo history and strict
//! hostile-input validation.

use std::collections::{BTreeMap, BTreeSet};

use photocraft_doc::camera::{CameraInterp, MAX_BEZIER_Y};
use photocraft_doc::motion::{
    AnimChannelId, LayerMotion, LayerTransformPose, MAX_MOTION_CHANNELS, MAX_MOTION_OFFSET_PX, MAX_SCALAR_KEYS, ScalarKey,
};
use photocraft_doc::{Document, LayerId};
use serde_json::{Map, Value, json};

use crate::commands::{CommandSpec, layer_param};
use crate::timeline_cmds::MAX_DURATION;
use crate::{EngineError, Result, Session};

const MAX_FRAME_LIST: usize = 10_000;
const MAX_CHANNEL_LIST: usize = 256;
const MAX_FRAME_U32: u32 = MAX_DURATION as u32;

fn bad(cmd: &str, msg: impl Into<String>) -> EngineError {
    EngineError::BadParams { cmd: cmd.into(), msg: msg.into() }
}

fn has_doc(s: &Session) -> std::result::Result<(), String> {
    if s.active().is_some() { Ok(()) } else { Err("no document".into()) }
}

fn has_layer_target(s: &Session) -> std::result::Result<(), String> {
    has_doc(s)?;
    if s.active().is_some_and(|st| st.active_layer.is_some()) { Ok(()) } else { Err("no active layer".into()) }
}

/// Checks ONLY `locks.all || locks.pixels` so default Background layers (which lock position only)
/// remain editable for non-destructive motion.
fn ensure_motion_layer_unlocked(doc: &Document, id: LayerId) -> Result<()> {
    let layer = doc.layer(id).ok_or(EngineError::NoLayer(id))?;
    let locks = doc.effective_locks(id);
    if locks.all || locks.pixels {
        return Err(EngineError::Other(format!("Could not complete your request because the layer \"{}\" is locked", layer.name)));
    }
    Ok(())
}

fn default_frame(doc: &Document) -> u32 {
    doc.timeline.as_ref().map_or(0, |t| t.current.min(MAX_DURATION) as u32)
}

// ---------- strict JSON readers ----------

fn object_param<'a>(cmd: &str, p: &'a Value) -> Result<&'a Map<String, Value>> {
    p.as_object().ok_or_else(|| bad(cmd, "expected a JSON object"))
}

fn opt_root_object<'a>(cmd: &str, p: &'a Value) -> Result<Option<&'a Map<String, Value>>> {
    match p {
        Value::Object(m) => Ok(Some(m)),
        Value::Null => Ok(None),
        _ => Err(bad(cmd, "expected a JSON object")),
    }
}

fn opt_bool(cmd: &str, obj: &Map<String, Value>, key: &str) -> Result<Option<bool>> {
    match obj.get(key) {
        None => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(v) => Err(bad(cmd, format!("`{key}` must be a boolean, got {v}"))),
    }
}

fn req_bool(cmd: &str, obj: &Map<String, Value>, key: &str) -> Result<bool> {
    match obj.get(key) {
        Some(Value::Bool(b)) => Ok(*b),
        Some(v) => Err(bad(cmd, format!("`{key}` must be a boolean, got {v}"))),
        None => Err(bad(cmd, format!("missing `{key}`"))),
    }
}

fn parse_f32_in_range(cmd: &str, label: &str, v: &Value, lo: f32, hi: f32) -> Result<f32> {
    let Some(x) = v.as_f64() else {
        return Err(bad(cmd, format!("`{label}` must be a finite number in {lo}..={hi}, got {v}")));
    };
    let n = x as f32;
    if x.is_finite() && n.is_finite() && (lo..=hi).contains(&n) && !(lo == 0.0 && x < 0.0) {
        Ok(n)
    } else {
        Err(bad(cmd, format!("`{label}` must be a finite number in {lo}..={hi}, got {v}")))
    }
}

fn parse_channel_id(cmd: &str, raw: &str) -> Result<AnimChannelId> {
    AnimChannelId::from_id(raw).ok_or_else(|| bad(cmd, format!("unknown motion channel {raw:?}")))
}

fn parse_channel_value(cmd: &str, ch: AnimChannelId, v: &Value) -> Result<f32> {
    let (_, lo, hi) = ch.bounds();
    parse_f32_in_range(cmd, ch.id(), v, lo, hi)
}

fn parse_u32_frame(cmd: &str, v: &Value, label: &str) -> Result<u32> {
    v.as_u64()
        .and_then(|n| u32::try_from(n).ok())
        .filter(|&n| n <= MAX_FRAME_U32)
        .ok_or_else(|| bad(cmd, format!("`{label}` must be an integer in 0..={MAX_FRAME_U32}, got {v}")))
}

fn opt_frame(cmd: &str, obj: Option<&Map<String, Value>>, key: &str) -> Result<Option<u32>> {
    let Some(v) = obj.and_then(|m| m.get(key)).filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    parse_u32_frame(cmd, v, key).map(Some)
}

fn parse_frames_array(cmd: &str, v: &Value) -> Result<Vec<u32>> {
    let arr = v
        .as_array()
        .filter(|a| !a.is_empty() && a.len() <= MAX_FRAME_LIST)
        .ok_or_else(|| bad(cmd, format!("`frames` must be a non-empty array of at most {MAX_FRAME_LIST} frame indices")))?;
    let mut frames = Vec::with_capacity(arr.len());
    for item in arr {
        frames.push(parse_u32_frame(cmd, item, "frames[]")?);
    }
    frames.sort_unstable();
    frames.dedup();
    Ok(frames)
}

fn parse_frame_list(cmd: &str, obj: Option<&Map<String, Value>>, fallback: u32) -> Result<Vec<u32>> {
    let single = obj.and_then(|m| m.get("frame")).filter(|v| !v.is_null());
    let multi = obj.and_then(|m| m.get("frames")).filter(|v| !v.is_null());
    match (single, multi) {
        (Some(_), Some(_)) => Err(bad(cmd, "specify either `frame` or `frames`, not both")),
        (Some(v), None) => Ok(vec![parse_u32_frame(cmd, v, "frame")?]),
        (None, Some(v)) => parse_frames_array(cmd, v),
        (None, None) => Ok(vec![fallback]),
    }
}

fn parse_opt_channels(cmd: &str, obj: Option<&Map<String, Value>>) -> Result<Option<Vec<AnimChannelId>>> {
    let single = obj.and_then(|m| m.get("channel")).filter(|v| !v.is_null());
    let multi = obj.and_then(|m| m.get("channels")).filter(|v| !v.is_null());
    match (single, multi) {
        (Some(_), Some(_)) => Err(bad(cmd, "specify either `channel` or `channels`, not both")),
        (Some(v), None) => {
            let s = v.as_str().ok_or_else(|| bad(cmd, format!("`channel` must be a string, got {v}")))?;
            Ok(Some(vec![parse_channel_id(cmd, s)?]))
        }
        (None, Some(v)) => {
            let arr = v
                .as_array()
                .filter(|a| !a.is_empty() && a.len() <= MAX_CHANNEL_LIST)
                .ok_or_else(|| bad(cmd, format!("`channels` must be a non-empty array of at most {MAX_CHANNEL_LIST} channel ids")))?;
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                let s = item.as_str().ok_or_else(|| bad(cmd, format!("`channels[]` entries must be strings, got {item}")))?;
                out.push(parse_channel_id(cmd, s)?);
            }
            out.sort_unstable();
            out.dedup();
            Ok(Some(out))
        }
        (None, None) => Ok(None),
    }
}

fn parse_interp(cmd: &str, v: &Value) -> Result<CameraInterp> {
    if let Some(s) = v.as_str() {
        return match s {
            "auto" => Ok(CameraInterp::Auto),
            "hold" => Ok(CameraInterp::Hold),
            "linear" => Ok(CameraInterp::Linear),
            "easeIn" => Ok(CameraInterp::EaseIn),
            "easeOut" => Ok(CameraInterp::EaseOut),
            "easeInOut" => Ok(CameraInterp::EaseInOut),
            _ => Err(bad(cmd, format!("unknown `interp` {s:?} (auto|hold|linear|easeIn|easeOut|easeInOut|{{\"bezier\":[x1,y1,x2,y2]}})",))),
        };
    }
    if let Some(obj) = v.as_object()
        && obj.len() == 1
        && let Some(arr) = obj.get("bezier").and_then(Value::as_array)
        && let [v_x1, v_y1, v_x2, v_y2] = arr.as_slice()
    {
        let x1 = parse_f32_in_range(cmd, "interp.bezier[0]", v_x1, 0.0, 1.0)?;
        let y1 = parse_f32_in_range(cmd, "interp.bezier[1]", v_y1, -MAX_BEZIER_Y, MAX_BEZIER_Y)?;
        let x2 = parse_f32_in_range(cmd, "interp.bezier[2]", v_x2, 0.0, 1.0)?;
        let y2 = parse_f32_in_range(cmd, "interp.bezier[3]", v_y2, -MAX_BEZIER_Y, MAX_BEZIER_Y)?;
        return Ok(CameraInterp::Bezier { cp1: [x1, y1], cp2: [x2, y2] });
    }
    Err(bad(cmd, r#"`interp` must be "auto"|"hold"|"linear"|"easeIn"|"easeOut"|"easeInOut" or {"bezier":[x1,y1,x2,y2]}"#))
}

fn opt_interp(cmd: &str, obj: &Map<String, Value>) -> Result<Option<CameraInterp>> {
    match obj.get("interp") {
        None => Ok(None),
        Some(v) => parse_interp(cmd, v).map(Some),
    }
}

fn parse_pivot_param(cmd: &str, obj: &Map<String, Value>) -> Result<Option<[f32; 2]>> {
    let Some(v) = obj.get("pivot") else {
        return Err(bad(cmd, "missing `pivot` (expected [x, y] or null)"));
    };
    if v.is_null() {
        return Ok(None);
    }
    let Some([vx, vy]) = v.as_array().map(Vec::as_slice) else {
        return Err(bad(cmd, format!("`pivot` must be [x, y] or null, got {v}")));
    };
    let x = parse_f32_in_range(cmd, "pivot[0]", vx, -MAX_MOTION_OFFSET_PX, MAX_MOTION_OFFSET_PX)?;
    let y = parse_f32_in_range(cmd, "pivot[1]", vy, -MAX_MOTION_OFFSET_PX, MAX_MOTION_OFFSET_PX)?;
    Ok(Some([x, y]))
}

fn prune_if_empty(slot: &mut Option<Box<LayerMotion>>) {
    if slot.as_deref().is_some_and(LayerMotion::is_empty) {
        *slot = None;
    }
}

fn prune_orphan_spatial_handles(motion: &mut LayerMotion) {
    let tracks = &motion.tracks;
    motion.spatial_handles.retain(|&frame, h| {
        let has_pos = tracks.get(&AnimChannelId::PosX).is_some_and(|t| t.key_at(frame).is_some())
            || tracks.get(&AnimChannelId::PosY).is_some_and(|t| t.key_at(frame).is_some());
        !h.is_zero() && has_pos
    });
}

fn parse_opt_tan_param(cmd: &str, obj: &Map<String, Value>, key: &str) -> Result<Option<[f32; 2]>> {
    let Some(v) = obj.get(key).filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let Some([vx, vy]) = v.as_array().map(Vec::as_slice) else {
        return Err(bad(cmd, format!("`{key}` must be [x, y], got {v}")));
    };
    let x = parse_f32_in_range(cmd, &format!("{key}[0]"), vx, -MAX_MOTION_OFFSET_PX, MAX_MOTION_OFFSET_PX)?;
    let y = parse_f32_in_range(cmd, &format!("{key}[1]"), vy, -MAX_MOTION_OFFSET_PX, MAX_MOTION_OFFSET_PX)?;
    Ok(Some([x, y]))
}

fn resolve_target_channels(motion: &LayerMotion, explicit: Option<&[AnimChannelId]>) -> Vec<AnimChannelId> {
    match explicit {
        Some(list) => list.to_vec(),
        None => motion.tracks.keys().copied().collect(),
    }
}

// ---------- command 1: animation.motion.setKey ----------

fn parse_set_key_entries(cmd: &str, obj: &Map<String, Value>) -> Result<BTreeMap<AnimChannelId, f32>> {
    let has_channel = obj.contains_key("channel");
    let has_value = obj.contains_key("value");
    let has_single = has_channel || has_value;
    let has_batch = obj.contains_key("channels");

    if has_single && has_batch {
        return Err(bad(cmd, "specify either `channel`+`value` or `channels`, not both"));
    }
    if !has_single && !has_batch {
        return Err(bad(cmd, "expected `channel`+`value` or `channels`"));
    }

    let mut entries = BTreeMap::new();
    if has_single {
        let ch_v = obj.get("channel").ok_or_else(|| bad(cmd, "missing `channel`"))?;
        let ch_s = ch_v.as_str().ok_or_else(|| bad(cmd, format!("`channel` must be a string, got {ch_v}")))?;
        let val_v = obj.get("value").ok_or_else(|| bad(cmd, "missing `value`"))?;
        let ch = parse_channel_id(cmd, ch_s)?;
        let val = parse_channel_value(cmd, ch, val_v)?;
        entries.insert(ch, val);
    } else {
        let Some(map) = obj.get("channels").and_then(Value::as_object) else {
            return Err(bad(cmd, "`channels` must be a non-empty JSON object"));
        };
        if map.is_empty() || map.len() > MAX_MOTION_CHANNELS {
            return Err(bad(cmd, format!("`channels` must contain 1..={MAX_MOTION_CHANNELS} entries")));
        }
        for (k, v) in map {
            let ch = parse_channel_id(cmd, k)?;
            let val = parse_channel_value(cmd, ch, v)?;
            entries.insert(ch, val);
        }
    }
    Ok(entries)
}

fn apply_set_keys(
    cmd: &str,
    motion: &mut LayerMotion,
    frame: u32,
    entries: &BTreeMap<AnimChannelId, f32>,
    interp: Option<CameraInterp>,
    breakdown: Option<bool>,
) -> Result<usize> {
    let mut updated = 0usize;
    for (&ch, &value) in entries {
        let existing = motion.track(ch).and_then(|t| t.key_at(frame)).copied();
        if existing.is_none() && motion.track(ch).is_some_and(|t| t.len() >= MAX_SCALAR_KEYS) {
            return Err(bad(cmd, format!("channel `{}` reached maximum keyframe count ({MAX_SCALAR_KEYS})", ch.id())));
        }
        if existing.is_none() && motion.track(ch).is_none() && motion.tracks.len() >= MAX_MOTION_CHANNELS {
            return Err(bad(cmd, format!("layer reached maximum motion channel count ({MAX_MOTION_CHANNELS})")));
        }
        let next = match existing {
            Some(prev) => ScalarKey {
                frame,
                value,
                interp: interp.unwrap_or(prev.interp),
                breakdown: breakdown.unwrap_or(prev.breakdown),
            },
            None => ScalarKey {
                frame,
                value,
                interp: interp.unwrap_or(CameraInterp::Linear),
                breakdown: breakdown.unwrap_or(false),
            },
        };
        if existing != Some(next) {
            motion.set_key(ch, next);
            updated += 1;
        }
    }
    Ok(updated)
}

fn motion_set_key(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.motion.setKey";
    let obj = object_param(cmd, p)?;
    let entries = parse_set_key_entries(cmd, obj)?;
    let interp = opt_interp(cmd, obj)?;
    let breakdown = opt_bool(cmd, obj, "breakdown")?;
    let requested_frame = opt_frame(cmd, Some(obj), "frame")?;
    let id = layer_param(s, p)?;

    let frame = {
        let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
        ensure_motion_layer_unlocked(doc, id)?;
        let frame = requested_frame.unwrap_or_else(|| default_frame(doc));
        let before = doc.layer(id).and_then(|l| l.anim_motion.as_deref());
        let mut preview = before.cloned().unwrap_or_default();
        let updated = apply_set_keys(cmd, &mut preview, frame, &entries, interp, breakdown)?;
        if updated == 0 && before == Some(&preview) {
            return Ok(json!({
                "layer": id.0,
                "frame": frame,
                "updated": 0,
                "active": preview.is_active(),
            }));
        }
        frame
    };

    s.edit("Set Motion Keyframe", move |doc, _| {
        ensure_motion_layer_unlocked(doc, id)?;
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        let motion = layer.anim_motion.get_or_insert_with(|| Box::new(LayerMotion::default()));
        let updated = apply_set_keys(cmd, motion, frame, &entries, interp, breakdown)?;
        let active = motion.is_active();
        prune_if_empty(&mut layer.anim_motion);
        Ok(json!({
            "layer": id.0,
            "frame": frame,
            "updated": updated,
            "active": active,
        }))
    })
}

// ---------- command 2: animation.motion.deleteKey ----------

fn apply_delete_keys(motion: &mut LayerMotion, frames: &[u32], channels: Option<&[AnimChannelId]>) -> usize {
    let targets = resolve_target_channels(motion, channels);
    let mut deleted = 0usize;
    for ch in targets {
        for &frame in frames {
            if motion.delete_key(ch, frame) {
                deleted += 1;
            }
        }
    }
    prune_orphan_spatial_handles(motion);
    deleted
}

fn motion_delete_key(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.motion.deleteKey";
    let obj = opt_root_object(cmd, p)?;
    let channels = parse_opt_channels(cmd, obj)?;
    let id = layer_param(s, p)?;

    let frames = {
        let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
        ensure_motion_layer_unlocked(doc, id)?;
        let frames = parse_frame_list(cmd, obj, default_frame(doc))?;
        let Some(before) = doc.layer(id).and_then(|l| l.anim_motion.as_deref()) else {
            return Ok(json!({ "layer": id.0, "deleted": 0, "hasMotion": false }));
        };
        let mut preview = before.clone();
        let deleted = apply_delete_keys(&mut preview, &frames, channels.as_deref());
        let after = (!preview.is_empty()).then_some(preview);
        if deleted == 0 && after.as_ref() == Some(before) {
            return Ok(json!({ "layer": id.0, "deleted": 0, "hasMotion": true }));
        }
        frames
    };

    s.edit("Delete Motion Keyframe", move |doc, _| {
        ensure_motion_layer_unlocked(doc, id)?;
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        let deleted = layer.anim_motion.as_deref_mut().map_or(0, |m| apply_delete_keys(m, &frames, channels.as_deref()));
        prune_if_empty(&mut layer.anim_motion);
        Ok(json!({
            "layer": id.0,
            "deleted": deleted,
            "hasMotion": layer.anim_motion.is_some(),
        }))
    })
}

// ---------- command 3: animation.motion.moveKeys ----------

fn parse_move_spec(cmd: &str, obj: &Map<String, Value>) -> Result<(Vec<u32>, i64)> {
    let has_frames = obj.get("frames").is_some_and(|v| !v.is_null());
    let has_from = obj.get("fromFrame").is_some_and(|v| !v.is_null());
    let (frames, from_frame) = match (has_frames, has_from) {
        (true, true) => return Err(bad(cmd, "specify either `frames` or `fromFrame`, not both")),
        (false, false) => return Err(bad(cmd, "expected `frames` or `fromFrame`")),
        (true, false) => {
            let v = obj.get("frames").ok_or_else(|| bad(cmd, "missing `frames`"))?;
            (parse_frames_array(cmd, v)?, None)
        }
        (false, true) => {
            let v = obj.get("fromFrame").ok_or_else(|| bad(cmd, "missing `fromFrame`"))?;
            let f = parse_u32_frame(cmd, v, "fromFrame")?;
            (vec![f], Some(f))
        }
    };

    let has_delta = obj.get("delta").is_some_and(|v| !v.is_null());
    let has_to = obj.get("toFrame").is_some_and(|v| !v.is_null());
    let delta = match (has_delta, has_to) {
        (true, true) => return Err(bad(cmd, "specify either `delta` or `toFrame`, not both")),
        (false, false) => return Err(bad(cmd, "expected `delta` or `toFrame`")),
        (true, false) => {
            let v = obj.get("delta").ok_or_else(|| bad(cmd, "missing `delta`"))?;
            let d = v
                .as_i64()
                .and_then(|n| i32::try_from(n).ok())
                .ok_or_else(|| bad(cmd, format!("`delta` must be a 32-bit signed integer, got {v}")))?;
            i64::from(d)
        }
        (false, true) => {
            let from = from_frame.ok_or_else(|| bad(cmd, "`toFrame` requires `fromFrame` (use `delta` with `frames`)"))?;
            let v = obj.get("toFrame").ok_or_else(|| bad(cmd, "missing `toFrame`"))?;
            let to = parse_u32_frame(cmd, v, "toFrame")?;
            i64::from(to) - i64::from(from)
        }
    };

    for &f in &frames {
        let target = i64::from(f) + delta;
        if target < 0 || target > i64::from(MAX_FRAME_U32) {
            return Err(bad(cmd, format!("shifted frame {target} (from {f} by {delta}) is out of range 0..={MAX_FRAME_U32}")));
        }
    }
    Ok((frames, delta))
}

fn remap_spatial_handles_for_move(
    motion: &mut LayerMotion,
    frames: &[u32],
    delta: i64,
    targets: &[AnimChannelId],
) {
    let moves_x = targets.contains(&AnimChannelId::PosX);
    let moves_y = targets.contains(&AnimChannelId::PosY);
    if (!moves_x && !moves_y) || motion.spatial_handles.is_empty() {
        return;
    }
    let mut moved_frames = Vec::new();
    let mut remove_old = Vec::new();
    for &f in frames {
        let had_x = motion.track(AnimChannelId::PosX).is_some_and(|t| t.key_at(f).is_some());
        let had_y = motion.track(AnimChannelId::PosY).is_some_and(|t| t.key_at(f).is_some());
        let moved_any = (moves_x && had_x) || (moves_y && had_y);
        if moved_any && let Some(&handle) = motion.spatial_handles.get(&f) {
            moved_frames.push(((i64::from(f) + delta) as u32, handle));
            let stays = (had_x && !moves_x) || (had_y && !moves_y);
            if !stays {
                remove_old.push(f);
            }
        }
    }
    for f in remove_old {
        motion.spatial_handles.remove(&f);
    }
    for (new_f, handle) in moved_frames {
        motion.spatial_handles.insert(new_f, handle);
    }
}

fn apply_move_keys(motion: &mut LayerMotion, frames: &[u32], delta: i64, channels: Option<&[AnimChannelId]>) -> usize {
    if delta == 0 {
        return 0;
    }
    let targets = resolve_target_channels(motion, channels);
    remap_spatial_handles_for_move(motion, frames, delta, &targets);
    let mut moved = 0usize;
    for ch in targets {
        let Some(track) = motion.tracks.get_mut(&ch) else {
            continue;
        };
        let extracted: Vec<ScalarKey> = track.keys.iter().copied().filter(|k| frames.binary_search(&k.frame).is_ok()).collect();
        if extracted.is_empty() {
            continue;
        }
        track.keys.retain(|k| frames.binary_search(&k.frame).is_err());
        let (def, min, max) = ch.bounds();
        for mut k in extracted {
            k.frame = (i64::from(k.frame) + delta) as u32;
            track.set_key(k, def, min, max);
            moved += 1;
        }
    }
    motion.tracks.retain(|_, t| !t.is_empty());
    prune_orphan_spatial_handles(motion);
    moved
}

fn motion_move_keys(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.motion.moveKeys";
    let obj = object_param(cmd, p)?;
    let (frames, delta) = parse_move_spec(cmd, obj)?;
    let channels = parse_opt_channels(cmd, Some(obj))?;
    let id = layer_param(s, p)?;

    {
        let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
        ensure_motion_layer_unlocked(doc, id)?;
        if delta == 0 {
            return Ok(json!({ "layer": id.0, "moved": 0 }));
        }
        let Some(before) = doc.layer(id).and_then(|l| l.anim_motion.as_deref()) else {
            return Ok(json!({ "layer": id.0, "moved": 0 }));
        };
        let mut preview = before.clone();
        let moved = apply_move_keys(&mut preview, &frames, delta, channels.as_deref());
        if moved == 0 && &preview == before {
            return Ok(json!({ "layer": id.0, "moved": 0 }));
        }
    }

    s.edit("Move Motion Keyframes", move |doc, _| {
        ensure_motion_layer_unlocked(doc, id)?;
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        let moved = layer.anim_motion.as_deref_mut().map_or(0, |m| apply_move_keys(m, &frames, delta, channels.as_deref()));
        prune_if_empty(&mut layer.anim_motion);
        Ok(json!({
            "layer": id.0,
            "moved": moved,
        }))
    })
}

// ---------- command 4: animation.motion.setInterp ----------

fn apply_set_interp(
    motion: &mut LayerMotion,
    frames: &[u32],
    channels: Option<&[AnimChannelId]>,
    interp: Option<CameraInterp>,
    breakdown: Option<bool>,
) -> usize {
    let targets = resolve_target_channels(motion, channels);
    let mut updated = 0usize;
    for ch in targets {
        let Some(track) = motion.track_mut(ch) else {
            continue;
        };
        for &frame in frames {
            let Some(key) = track.key_at_mut(frame) else {
                continue;
            };
            let next_interp = interp.unwrap_or(key.interp);
            let next_breakdown = breakdown.unwrap_or(key.breakdown);
            if key.interp != next_interp || key.breakdown != next_breakdown {
                key.interp = next_interp;
                key.breakdown = next_breakdown;
                updated += 1;
            }
        }
    }
    updated
}

fn motion_set_interp(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.motion.setInterp";
    let obj = object_param(cmd, p)?;
    let interp = opt_interp(cmd, obj)?;
    let breakdown = opt_bool(cmd, obj, "breakdown")?;
    if interp.is_none() && breakdown.is_none() {
        return Err(bad(cmd, "expected at least one of `interp` or `breakdown`"));
    }
    let channels = parse_opt_channels(cmd, Some(obj))?;
    let id = layer_param(s, p)?;

    let frames = {
        let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
        ensure_motion_layer_unlocked(doc, id)?;
        let frames = parse_frame_list(cmd, Some(obj), default_frame(doc))?;
        let Some(before) = doc.layer(id).and_then(|l| l.anim_motion.as_deref()) else {
            return Ok(json!({ "layer": id.0, "updated": 0 }));
        };
        let mut preview = before.clone();
        let updated = apply_set_interp(&mut preview, &frames, channels.as_deref(), interp, breakdown);
        if updated == 0 && &preview == before {
            return Ok(json!({ "layer": id.0, "updated": 0 }));
        }
        frames
    };

    s.edit("Set Motion Keyframe Interpolation", move |doc, _| {
        ensure_motion_layer_unlocked(doc, id)?;
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        let updated = layer
            .anim_motion
            .as_deref_mut()
            .map_or(0, |m| apply_set_interp(m, &frames, channels.as_deref(), interp, breakdown));
        Ok(json!({
            "layer": id.0,
            "updated": updated,
        }))
    })
}

// ---------- command 4b: animation.motion.editKeys ----------

#[derive(Clone, Copy, Debug)]
struct MotionKeyEdit {
    orig_frame: u32,
    new_frame: u32,
    value: Option<f32>,
    interp: Option<CameraInterp>,
    breakdown: Option<bool>,
}

fn parse_motion_key_edit(cmd: &str, ch: AnimChannelId, item: &Value) -> Result<MotionKeyEdit> {
    let obj = item.as_object().ok_or_else(|| bad(cmd, "`edits[]` entries must be JSON objects"))?;
    let orig_v = obj.get("origFrame").ok_or_else(|| bad(cmd, "missing `edits[].origFrame`"))?;
    let orig_frame = parse_u32_frame(cmd, orig_v, "edits[].origFrame")?;
    let new_frame = match obj.get("newFrame") {
        Some(v) if !v.is_null() => parse_u32_frame(cmd, v, "edits[].newFrame")?,
        _ => orig_frame,
    };
    let value = match obj.get("value") {
        None => None,
        Some(v) => Some(parse_channel_value(cmd, ch, v)?),
    };
    let interp = opt_interp(cmd, obj)?;
    let breakdown = opt_bool(cmd, obj, "breakdown")?;
    Ok(MotionKeyEdit { orig_frame, new_frame, value, interp, breakdown })
}

fn parse_edit_keys_params(cmd: &str, obj: &Map<String, Value>) -> Result<(AnimChannelId, Vec<MotionKeyEdit>, bool)> {
    let ch_v = obj.get("channel").ok_or_else(|| bad(cmd, "missing `channel`"))?;
    let ch_s = ch_v.as_str().ok_or_else(|| bad(cmd, format!("`channel` must be a string, got {ch_v}")))?;
    let ch = parse_channel_id(cmd, ch_s)?;

    let arr = obj
        .get("edits")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty() && a.len() <= MAX_FRAME_LIST)
        .ok_or_else(|| bad(cmd, format!("`edits` must be a non-empty array of at most {MAX_FRAME_LIST} edit objects")))?;

    let mut seen_orig = BTreeSet::new();
    let mut edits = Vec::with_capacity(arr.len());
    for item in arr {
        let edit = parse_motion_key_edit(cmd, ch, item)?;
        if !seen_orig.insert(edit.orig_frame) {
            return Err(bad(cmd, format!("duplicate `origFrame` {} in `edits`", edit.orig_frame)));
        }
        edits.push(edit);
    }

    let slide_breakdowns = opt_bool(cmd, obj, "slideBreakdowns")?.unwrap_or(false);
    Ok((ch, edits, slide_breakdowns))
}

fn slide_breakdown_frame(orig_keys: &[ScalarKey], idx: usize, moved_frames: &BTreeMap<u32, u32>) -> Option<u32> {
    let bd = orig_keys.get(idx)?;
    let prev = orig_keys.get(..idx)?.iter().rfind(|k| !k.breakdown)?;
    let next = orig_keys.get(idx + 1..)?.iter().find(|k| !k.breakdown)?;
    let prev_new = moved_frames.get(&prev.frame).copied().unwrap_or(prev.frame);
    let next_new = moved_frames.get(&next.frame).copied().unwrap_or(next.frame);
    if prev_new == prev.frame && next_new == next.frame {
        return None;
    }
    let span = f64::from(next.frame) - f64::from(prev.frame);
    if span <= 0.0 {
        return None;
    }
    let ratio = (f64::from(bd.frame) - f64::from(prev.frame)) / span;
    let slid = (f64::from(prev_new) + ratio * (f64::from(next_new) - f64::from(prev_new)))
        .round()
        .clamp(0.0, f64::from(MAX_FRAME_U32)) as u32;
    (slid != bd.frame).then_some(slid)
}

fn apply_edit_keys(motion: &mut LayerMotion, ch: AnimChannelId, edits: &[MotionKeyEdit], slide_breakdowns: bool) -> usize {
    let Some(track) = motion.tracks.get_mut(&ch) else {
        return 0;
    };
    let orig_keys = track.keys.clone();
    let edit_map: BTreeMap<u32, MotionKeyEdit> = edits.iter().copied().map(|e| (e.orig_frame, e)).collect();

    let mut moved_frames: BTreeMap<u32, u32> = BTreeMap::new();
    for k in &orig_keys {
        if let Some(edit) = edit_map.get(&k.frame)
            && edit.new_frame != k.frame
        {
            moved_frames.insert(k.frame, edit.new_frame);
        }
    }
    let do_slide = slide_breakdowns && !moved_frames.is_empty();

    let mut updated = 0usize;
    let mut remaining = Vec::with_capacity(orig_keys.len());
    let mut edited = Vec::with_capacity(edits.len());

    for (idx, &orig) in orig_keys.iter().enumerate() {
        if let Some(edit) = edit_map.get(&orig.frame) {
            let next = ScalarKey {
                frame: edit.new_frame,
                value: edit.value.unwrap_or(orig.value),
                interp: edit.interp.unwrap_or(orig.interp),
                breakdown: edit.breakdown.unwrap_or(orig.breakdown),
            };
            if next != orig {
                updated += 1;
            }
            edited.push(next);
        } else {
            let mut kept = orig;
            if do_slide
                && kept.breakdown
                && let Some(slid) = slide_breakdown_frame(&orig_keys, idx, &moved_frames)
            {
                kept.frame = slid;
                updated += 1;
            }
            remaining.push(kept);
        }
    }

    let (def, min, max) = ch.bounds();
    track.keys = remaining;
    track.keys.extend(edited);
    track.normalize(def, min, max);
    motion.tracks.retain(|_, t| !t.is_empty());
    if matches!(ch, AnimChannelId::PosX | AnimChannelId::PosY) && !motion.spatial_handles.is_empty() {
        let other = if ch == AnimChannelId::PosX { AnimChannelId::PosY } else { AnimChannelId::PosX };
        let mut remapped = Vec::new();
        let mut remove_old = Vec::new();
        for (&old_f, &new_f) in &moved_frames {
            if let Some(&handle) = motion.spatial_handles.get(&old_f) {
                remapped.push((new_f, handle));
                if !motion.track(other).is_some_and(|t| t.key_at(old_f).is_some()) {
                    remove_old.push(old_f);
                }
            }
        }
        for f in remove_old {
            motion.spatial_handles.remove(&f);
        }
        for (new_f, handle) in remapped {
            motion.spatial_handles.insert(new_f, handle);
        }
        prune_orphan_spatial_handles(motion);
    }
    updated
}

fn motion_edit_keys(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.motion.editKeys";
    let obj = object_param(cmd, p)?;
    let (ch, edits, slide_breakdowns) = parse_edit_keys_params(cmd, obj)?;
    let id = layer_param(s, p)?;

    {
        let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
        ensure_motion_layer_unlocked(doc, id)?;
        let Some(before) = doc.layer(id).and_then(|l| l.anim_motion.as_deref()) else {
            return Ok(json!({ "layer": id.0, "channel": ch.id(), "updated": 0 }));
        };
        let mut preview = before.clone();
        let updated = apply_edit_keys(&mut preview, ch, &edits, slide_breakdowns);
        if updated == 0 && &preview == before {
            return Ok(json!({ "layer": id.0, "channel": ch.id(), "updated": 0 }));
        }
    }

    s.edit("Edit Motion Keyframes", move |doc, _| {
        ensure_motion_layer_unlocked(doc, id)?;
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        let updated = layer
            .anim_motion
            .as_deref_mut()
            .map_or(0, |m| apply_edit_keys(m, ch, &edits, slide_breakdowns));
        prune_if_empty(&mut layer.anim_motion);
        Ok(json!({
            "layer": id.0,
            "channel": ch.id(),
            "updated": updated,
        }))
    })
}

fn parse_opt_infinity(cmd: &str, obj: &Map<String, Value>, key: &str) -> Result<Option<photocraft_doc::InfinityMode>> {
    let Some(v) = obj.get(key).filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let s = v.as_str().ok_or_else(|| bad(cmd, format!("`{key}` must be a string, got {v}")))?;
    photocraft_doc::InfinityMode::from_id(s)
        .map(Some)
        .ok_or_else(|| bad(cmd, format!("unknown infinity mode `{s}` (constant|cycle|cycleOffset|oscillate)")))
}

fn motion_insert_key(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.motion.insertKey";
    let obj = object_param(cmd, p)?;
    let ch_s = obj.get("channel").and_then(Value::as_str).ok_or_else(|| bad(cmd, "missing string `channel`"))?;
    let ch = parse_channel_id(cmd, ch_s)?;
    let default_interp = match obj.get("defaultInterp").filter(|v| !v.is_null()) {
        Some(v) => parse_interp(cmd, v)?,
        None => CameraInterp::Auto,
    };
    let id = layer_param(s, p)?;
    let frame = match opt_frame(cmd, Some(obj), "frame")? {
        Some(f) => f,
        None => default_frame(&s.active().ok_or(EngineError::NoDocument)?.doc),
    };
    {
        let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
        ensure_motion_layer_unlocked(doc, id)?;
    }

    s.edit("Insert Motion Keyframe", move |doc, _| {
        ensure_motion_layer_unlocked(doc, id)?;
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        let (def, lo, hi) = ch.bounds();
        let fallback = if ch == AnimChannelId::DepthZ { layer.z_depth } else { def };
        let motion = layer.anim_motion.get_or_insert_with(|| Box::new(LayerMotion::default()));
        motion.enabled = true;
        let inserted = motion
            .tracks
            .entry(ch)
            .or_default()
            .insert_key_preserving_curve(frame, fallback, def, lo, hi, false, default_interp);
        let value = motion.track(ch).and_then(|t| t.key_at(frame)).map_or(fallback, |k| k.value);
        prune_if_empty(&mut layer.anim_motion);
        Ok(json!({ "layer": id.0, "channel": ch.id(), "frame": frame, "inserted": inserted, "value": value }))
    })
}

fn motion_set_infinity(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.motion.setInfinity";
    let obj = object_param(cmd, p)?;
    let ch_s = obj.get("channel").and_then(Value::as_str).ok_or_else(|| bad(cmd, "missing string `channel`"))?;
    let ch = parse_channel_id(cmd, ch_s)?;
    let pre = parse_opt_infinity(cmd, obj, "pre")?;
    let post = parse_opt_infinity(cmd, obj, "post")?;
    if pre.is_none() && post.is_none() {
        return Err(bad(cmd, "provide at least one of `pre` or `post`"));
    }
    let id = layer_param(s, p)?;
    {
        let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
        ensure_motion_layer_unlocked(doc, id)?;
    }

    s.edit("Set Motion Channel Infinity", move |doc, _| {
        ensure_motion_layer_unlocked(doc, id)?;
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        let updated = if let Some(track) = layer.anim_motion.as_deref_mut().and_then(|m| m.tracks.get_mut(&ch)) {
            if let Some(m) = pre {
                track.pre_infinity = m;
            }
            if let Some(m) = post {
                track.post_infinity = m;
            }
            true
        } else {
            false
        };
        Ok(json!({ "layer": id.0, "channel": ch.id(), "updated": updated }))
    })
}

fn parse_batch_edit_items(cmd: &str, obj: &Map<String, Value>) -> Result<Vec<(AnimChannelId, Vec<MotionKeyEdit>)>> {
    let arr = obj
        .get("items")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty() && a.len() <= 64)
        .ok_or_else(|| bad(cmd, "`items` must be a non-empty array of at most 64 channel edit objects"))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let item_obj = item.as_object().ok_or_else(|| bad(cmd, "`items[]` must be objects"))?;
        let ch_s = item_obj.get("channel").and_then(Value::as_str).ok_or_else(|| bad(cmd, "missing `items[].channel`"))?;
        let ch = parse_channel_id(cmd, ch_s)?;
        let edits_arr = item_obj
            .get("edits")
            .and_then(Value::as_array)
            .filter(|a| !a.is_empty() && a.len() <= MAX_FRAME_LIST)
            .ok_or_else(|| bad(cmd, "`items[].edits` must be a non-empty array"))?;
        let mut seen = BTreeSet::new();
        let mut edits = Vec::with_capacity(edits_arr.len());
        for ev in edits_arr {
            let e = parse_motion_key_edit(cmd, ch, ev)?;
            if !seen.insert(e.orig_frame) {
                return Err(bad(cmd, format!("duplicate `origFrame` {} in `items[].edits`", e.orig_frame)));
            }
            edits.push(e);
        }
        out.push((ch, edits));
    }
    Ok(out)
}

fn motion_batch_edit_keys(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.motion.batchEditKeys";
    let obj = object_param(cmd, p)?;
    let items = parse_batch_edit_items(cmd, obj)?;
    let slide_breakdowns = opt_bool(cmd, obj, "slideBreakdowns")?.unwrap_or(false);
    let id = layer_param(s, p)?;
    {
        let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
        ensure_motion_layer_unlocked(doc, id)?;
        let Some(before) = doc.layer(id).and_then(|l| l.anim_motion.as_deref()) else {
            return Ok(json!({ "layer": id.0, "updated": 0 }));
        };
        let mut preview = before.clone();
        let mut updated = 0usize;
        for (ch, edits) in &items {
            updated += apply_edit_keys(&mut preview, *ch, edits, slide_breakdowns);
        }
        if updated == 0 && &preview == before {
            return Ok(json!({ "layer": id.0, "updated": 0 }));
        }
    }

    s.edit("Batch Edit Motion Keyframes", move |doc, _| {
        ensure_motion_layer_unlocked(doc, id)?;
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        let mut updated = 0usize;
        if let Some(m) = layer.anim_motion.as_deref_mut() {
            for (ch, edits) in &items {
                updated += apply_edit_keys(m, *ch, edits, slide_breakdowns);
            }
        }
        prune_if_empty(&mut layer.anim_motion);
        Ok(json!({ "layer": id.0, "updated": updated }))
    })
}

fn motion_batch_delete_keys(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.motion.batchDeleteKeys";
    let obj = object_param(cmd, p)?;
    let arr = obj
        .get("items")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty() && a.len() <= 64)
        .ok_or_else(|| bad(cmd, "`items` must be a non-empty array of at most 64 channel delete objects"))?;
    let mut items = Vec::with_capacity(arr.len());
    for item in arr {
        let item_obj = item.as_object().ok_or_else(|| bad(cmd, "`items[]` must be objects"))?;
        let ch_s = item_obj.get("channel").and_then(Value::as_str).ok_or_else(|| bad(cmd, "missing `items[].channel`"))?;
        let ch = parse_channel_id(cmd, ch_s)?;
        let frames_v = item_obj.get("frames").ok_or_else(|| bad(cmd, "missing `items[].frames`"))?;
        let frames = parse_frames_array(cmd, frames_v)?;
        items.push((ch, frames));
    }
    let id = layer_param(s, p)?;
    {
        let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
        ensure_motion_layer_unlocked(doc, id)?;
    }

    s.edit("Batch Delete Motion Keyframes", move |doc, _| {
        ensure_motion_layer_unlocked(doc, id)?;
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        let mut deleted = 0usize;
        if let Some(m) = layer.anim_motion.as_deref_mut() {
            for (ch, frames) in &items {
                deleted += apply_delete_keys(m, frames, Some(&[*ch]));
            }
        }
        prune_if_empty(&mut layer.anim_motion);
        Ok(json!({ "layer": id.0, "deleted": deleted }))
    })
}

// ---------- command 5: animation.motion.setPivot ----------

fn pivot_json(pivot: Option<[f32; 2]>) -> Value {
    match pivot {
        Some([x, y]) => json!([x, y]),
        None => Value::Null,
    }
}

fn motion_set_pivot(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.motion.setPivot";
    let obj = object_param(cmd, p)?;
    let pivot = parse_pivot_param(cmd, obj)?;
    let id = layer_param(s, p)?;

    {
        let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
        ensure_motion_layer_unlocked(doc, id)?;
        let before = doc.layer(id).and_then(|l| l.anim_motion.as_deref());
        let after = match (before, pivot) {
            (None, None) => None,
            (None, Some(pt)) => Some(LayerMotion { pivot: Some(pt), ..LayerMotion::default() }),
            (Some(cur), next) => {
                let mut preview = cur.clone();
                preview.pivot = next;
                (!preview.is_empty()).then_some(preview)
            }
        };
        if before == after.as_ref() {
            return Ok(json!({
                "layer": id.0,
                "pivot": pivot_json(pivot),
                "hasMotion": before.is_some(),
            }));
        }
    }

    s.edit("Set Motion Pivot", move |doc, _| {
        ensure_motion_layer_unlocked(doc, id)?;
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        match pivot {
            Some(pt) => {
                let motion = layer.anim_motion.get_or_insert_with(|| Box::new(LayerMotion::default()));
                motion.pivot = Some(pt);
            }
            None => {
                if let Some(motion) = layer.anim_motion.as_deref_mut() {
                    motion.pivot = None;
                }
            }
        }
        prune_if_empty(&mut layer.anim_motion);
        Ok(json!({
            "layer": id.0,
            "pivot": pivot_json(pivot),
            "hasMotion": layer.anim_motion.is_some(),
        }))
    })
}

// ---------- command 6: animation.motion.setEnabled ----------

fn motion_set_enabled(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.motion.setEnabled";
    let obj = object_param(cmd, p)?;
    let enabled = req_bool(cmd, obj, "enabled")?;
    let id = layer_param(s, p)?;

    {
        let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
        ensure_motion_layer_unlocked(doc, id)?;
        let Some(cur) = doc.layer(id).and_then(|l| l.anim_motion.as_deref()) else {
            return Ok(json!({ "layer": id.0, "enabled": enabled, "active": false, "changed": false }));
        };
        if cur.enabled == enabled {
            return Ok(json!({ "layer": id.0, "enabled": cur.enabled, "active": cur.is_active(), "changed": false }));
        }
    }

    s.edit("Set Motion Enabled", move |doc, _| {
        ensure_motion_layer_unlocked(doc, id)?;
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        let Some(motion) = layer.anim_motion.as_deref_mut() else {
            return Ok(json!({ "layer": id.0, "enabled": enabled, "active": false, "changed": false }));
        };
        motion.enabled = enabled;
        let active = motion.is_active();
        prune_if_empty(&mut layer.anim_motion);
        Ok(json!({
            "layer": id.0,
            "enabled": enabled,
            "active": active,
            "changed": true,
        }))
    })
}

// ---------- command 7: animation.motion.clearTrack ----------

#[derive(Clone)]
enum ClearTarget {
    All,
    Transform,
    Fx,
    Channels(Vec<AnimChannelId>),
}

fn parse_clear_target(cmd: &str, obj: Option<&Map<String, Value>>) -> Result<ClearTarget> {
    let channels = parse_opt_channels(cmd, obj)?;
    let scope = match obj.and_then(|m| m.get("scope")) {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => match s.as_str() {
            "all" => Some(ClearTarget::All),
            "transform" => Some(ClearTarget::Transform),
            "fx" => Some(ClearTarget::Fx),
            _ => return Err(bad(cmd, format!("unknown `scope` {s:?} (transform|fx|all)"))),
        },
        Some(v) => return Err(bad(cmd, format!("`scope` must be a string, got {v}"))),
    };
    match (channels, scope) {
        (Some(_), Some(_)) => Err(bad(cmd, "specify either `channel`/`channels` or `scope`, not both")),
        (Some(list), None) => Ok(ClearTarget::Channels(list)),
        (None, Some(sc)) => Ok(sc),
        (None, None) => Ok(ClearTarget::All),
    }
}

fn apply_clear_target(motion: &mut LayerMotion, target: &ClearTarget, keep_pivot: bool) {
    match target {
        ClearTarget::All => {
            motion.tracks.clear();
            motion.spatial_handles.clear();
            motion.auto_orient = false;
            motion.auto_orient_offset_deg = 0.0;
            if !keep_pivot {
                motion.pivot = None;
            }
        }
        ClearTarget::Transform => {
            motion.tracks.retain(|ch, _| !ch.is_transform());
            motion.spatial_handles.clear();
            if !keep_pivot {
                motion.pivot = None;
            }
        }
        ClearTarget::Fx => {
            motion.tracks.retain(|ch, _| !ch.is_fx());
        }
        ClearTarget::Channels(list) => {
            for &ch in list {
                let _ = motion.clear_channel(ch);
            }
            prune_orphan_spatial_handles(motion);
        }
    }
}

fn motion_clear_track(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.motion.clearTrack";
    let obj = opt_root_object(cmd, p)?;
    let target = parse_clear_target(cmd, obj)?;
    let keep_pivot = obj.map_or(Ok(None), |m| opt_bool(cmd, m, "keepPivot"))?.unwrap_or(false);
    let id = layer_param(s, p)?;

    {
        let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
        ensure_motion_layer_unlocked(doc, id)?;
        let Some(before) = doc.layer(id).and_then(|l| l.anim_motion.as_deref()) else {
            return Ok(json!({ "layer": id.0, "cleared": false, "hasMotion": false }));
        };
        let mut preview = before.clone();
        apply_clear_target(&mut preview, &target, keep_pivot);
        let after = (!preview.is_empty()).then_some(preview);
        if after.as_ref() == Some(before) {
            return Ok(json!({ "layer": id.0, "cleared": false, "hasMotion": true }));
        }
    }

    s.edit("Clear Motion Track", move |doc, _| {
        ensure_motion_layer_unlocked(doc, id)?;
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        if let Some(motion) = layer.anim_motion.as_deref_mut() {
            apply_clear_target(motion, &target, keep_pivot);
        }
        prune_if_empty(&mut layer.anim_motion);
        Ok(json!({
            "layer": id.0,
            "cleared": true,
            "hasMotion": layer.anim_motion.is_some(),
        }))
    })
}

// ---------- command 7b: animation.motion.setAutoOrient ----------

fn motion_set_auto_orient(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.motion.setAutoOrient";
    let obj = object_param(cmd, p)?;
    let enabled = opt_bool(cmd, obj, "enabled")?;
    let offset_deg = match obj.get("offsetDeg").filter(|v| !v.is_null()) {
        Some(v) => Some(parse_f32_in_range(cmd, "offsetDeg", v, -360.0, 360.0)?),
        None => None,
    };
    if enabled.is_none() && offset_deg.is_none() {
        return Err(bad(cmd, "expected at least one of `enabled` or `offsetDeg`"));
    }
    let id = layer_param(s, p)?;

    {
        let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
        ensure_motion_layer_unlocked(doc, id)?;
        let before = doc.layer(id).and_then(|l| l.anim_motion.as_deref());
        let mut preview = before.cloned().unwrap_or_default();
        if let Some(en) = enabled {
            preview.auto_orient = en;
        }
        if let Some(deg) = offset_deg {
            preview.auto_orient_offset_deg = deg;
        }
        preview.sanitize();
        let after = (!preview.is_empty()).then_some(preview);
        if before == after.as_ref() {
            let (cur_en, cur_deg) = before.map_or((false, 0.0), |m| (m.auto_orient, m.auto_orient_offset_deg));
            return Ok(json!({
                "layer": id.0,
                "enabled": cur_en,
                "offsetDeg": cur_deg,
                "changed": false,
                "hasMotion": before.is_some(),
            }));
        }
    }

    s.edit("Set Motion Auto-Orient", move |doc, _| {
        ensure_motion_layer_unlocked(doc, id)?;
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        let motion = layer.anim_motion.get_or_insert_with(|| Box::new(LayerMotion::default()));
        if let Some(en) = enabled {
            motion.auto_orient = en;
        }
        if let Some(deg) = offset_deg {
            motion.auto_orient_offset_deg = deg;
        }
        motion.sanitize();
        let cur_en = motion.auto_orient;
        let cur_deg = motion.auto_orient_offset_deg;
        prune_if_empty(&mut layer.anim_motion);
        Ok(json!({
            "layer": id.0,
            "enabled": cur_en,
            "offsetDeg": cur_deg,
            "changed": true,
            "hasMotion": layer.anim_motion.is_some(),
        }))
    })
}

// ---------- command 7c: animation.motion.setSpatialHandle ----------

fn apply_spatial_handle_edit(
    motion: &mut LayerMotion,
    frame: u32,
    in_tan: Option<[f32; 2]>,
    out_tan: Option<[f32; 2]>,
    broken: Option<bool>,
    clear: bool,
) -> bool {
    if clear {
        return motion.spatial_handles.remove(&frame).is_some();
    }
    if !motion.has_position_key_at(frame) {
        return false;
    }
    let prev = motion.spatial_handles.get(&frame).copied();
    let mut next = prev.unwrap_or_default();
    if let Some(v) = in_tan {
        next.in_tan = v;
    }
    if let Some(v) = out_tan {
        next.out_tan = v;
    }
    if let Some(b) = broken {
        next.broken = b;
    }
    next.sanitize();
    if next.is_zero() {
        motion.spatial_handles.remove(&frame).is_some()
    } else if prev == Some(next) {
        false
    } else {
        motion.spatial_handles.insert(frame, next);
        true
    }
}

fn motion_set_spatial_handle(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.motion.setSpatialHandle";
    let obj = object_param(cmd, p)?;
    let frame_v = obj.get("frame").ok_or_else(|| bad(cmd, "missing `frame`"))?;
    let frame = parse_u32_frame(cmd, frame_v, "frame")?;
    let clear = opt_bool(cmd, obj, "clear")?.unwrap_or(false);
    let in_tan = parse_opt_tan_param(cmd, obj, "inTan")?;
    let out_tan = parse_opt_tan_param(cmd, obj, "outTan")?;
    let broken = opt_bool(cmd, obj, "broken")?;
    if !clear && in_tan.is_none() && out_tan.is_none() && broken.is_none() {
        return Err(bad(cmd, "expected `clear`, `inTan`, `outTan`, or `broken`"));
    }
    let id = layer_param(s, p)?;

    {
        let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
        ensure_motion_layer_unlocked(doc, id)?;
        let Some(before) = doc.layer(id).and_then(|l| l.anim_motion.as_deref()) else {
            return Ok(json!({ "layer": id.0, "frame": frame, "changed": false }));
        };
        let mut preview = before.clone();
        let changed = apply_spatial_handle_edit(&mut preview, frame, in_tan, out_tan, broken, clear);
        let after = (!preview.is_empty()).then_some(preview);
        if !changed && after.as_ref() == Some(before) {
            return Ok(json!({ "layer": id.0, "frame": frame, "changed": false }));
        }
    }

    s.edit("Set Motion Path Handle", move |doc, _| {
        ensure_motion_layer_unlocked(doc, id)?;
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        let changed = layer
            .anim_motion
            .as_deref_mut()
            .is_some_and(|m| apply_spatial_handle_edit(m, frame, in_tan, out_tan, broken, clear));
        let cleared = layer
            .anim_motion
            .as_deref()
            .is_none_or(|m| !m.spatial_handles.contains_key(&frame));
        prune_if_empty(&mut layer.anim_motion);
        Ok(json!({
            "layer": id.0,
            "frame": frame,
            "changed": changed,
            "cleared": cleared,
        }))
    })
}

// ---------- command 7d: animation.motion.shiftPositionPath ----------

fn apply_shift_position_path(motion: &mut LayerMotion, dx: f32, dy: f32) -> usize {
    if dx.abs() < 1e-6 && dy.abs() < 1e-6 {
        return 0;
    }
    let has_x = motion.track(AnimChannelId::PosX).is_some_and(|t| !t.is_empty());
    let has_y = motion.track(AnimChannelId::PosY).is_some_and(|t| !t.is_empty());
    if !has_x && !has_y {
        return 0;
    }
    let mut shifted = 0usize;
    if has_x {
        if let Some(tx) = motion.track_mut(AnimChannelId::PosX)
            && dx.abs() >= 1e-6
        {
            for k in &mut tx.keys {
                let next = (k.value + dx).clamp(-MAX_MOTION_OFFSET_PX, MAX_MOTION_OFFSET_PX);
                if (next - k.value).abs() > 1e-6 {
                    k.value = next;
                    shifted += 1;
                }
            }
        }
        if !has_y && dy.abs() >= 1e-6 {
            let src_keys: Vec<ScalarKey> = motion
                .track(AnimChannelId::PosX)
                .map(|t| t.keys.clone())
                .unwrap_or_default();
            let clamped_y = dy.clamp(-MAX_MOTION_OFFSET_PX, MAX_MOTION_OFFSET_PX);
            for k in src_keys {
                motion.set_key(
                    AnimChannelId::PosY,
                    ScalarKey { frame: k.frame, value: clamped_y, interp: k.interp, breakdown: k.breakdown },
                );
                shifted += 1;
            }
        }
    }
    if has_y {
        if let Some(ty) = motion.track_mut(AnimChannelId::PosY)
            && dy.abs() >= 1e-6
        {
            for k in &mut ty.keys {
                let next = (k.value + dy).clamp(-MAX_MOTION_OFFSET_PX, MAX_MOTION_OFFSET_PX);
                if (next - k.value).abs() > 1e-6 {
                    k.value = next;
                    shifted += 1;
                }
            }
        }
        if !has_x && dx.abs() >= 1e-6 {
            let src_keys: Vec<ScalarKey> = motion
                .track(AnimChannelId::PosY)
                .map(|t| t.keys.clone())
                .unwrap_or_default();
            let clamped_x = dx.clamp(-MAX_MOTION_OFFSET_PX, MAX_MOTION_OFFSET_PX);
            for k in src_keys {
                motion.set_key(
                    AnimChannelId::PosX,
                    ScalarKey { frame: k.frame, value: clamped_x, interp: k.interp, breakdown: k.breakdown },
                );
                shifted += 1;
            }
        }
    }
    shifted
}

fn motion_shift_position_path(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.motion.shiftPositionPath";
    let obj = object_param(cmd, p)?;
    let dx_v = obj.get("dx").ok_or_else(|| bad(cmd, "missing `dx`"))?;
    let dy_v = obj.get("dy").ok_or_else(|| bad(cmd, "missing `dy`"))?;
    let dx = parse_f32_in_range(cmd, "dx", dx_v, -MAX_MOTION_OFFSET_PX, MAX_MOTION_OFFSET_PX)?;
    let dy = parse_f32_in_range(cmd, "dy", dy_v, -MAX_MOTION_OFFSET_PX, MAX_MOTION_OFFSET_PX)?;
    let id = layer_param(s, p)?;

    {
        let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
        ensure_motion_layer_unlocked(doc, id)?;
        let Some(before) = doc.layer(id).and_then(|l| l.anim_motion.as_deref()) else {
            return Ok(json!({ "layer": id.0, "shifted": 0 }));
        };
        let mut preview = before.clone();
        let shifted = apply_shift_position_path(&mut preview, dx, dy);
        if shifted == 0 && &preview == before {
            return Ok(json!({ "layer": id.0, "shifted": 0 }));
        }
    }

    s.edit("Shift Motion Path", move |doc, _| {
        ensure_motion_layer_unlocked(doc, id)?;
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        let shifted = layer
            .anim_motion
            .as_deref_mut()
            .map_or(0, |m| apply_shift_position_path(m, dx, dy));
        Ok(json!({
            "layer": id.0,
            "shifted": shifted,
        }))
    })
}

// ---------- command 8: animation.motion.get ----------

fn pose_json(pose: LayerTransformPose) -> Value {
    json!({
        "posX": pose.pos_x,
        "posY": pose.pos_y,
        "depthZ": pose.depth_z,
        "scaleX": pose.scale_x,
        "scaleY": pose.scale_y,
        "rotation": pose.rotation,
        "opacity": pose.opacity,
        "pivot": pivot_json(pose.pivot),
    })
}

fn motion_get(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.motion.get";
    let obj = opt_root_object(cmd, p)?;
    let requested_frame = opt_frame(cmd, obj, "frame")?;
    let id = layer_param(s, p)?;
    let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
    let layer = doc.layer(id).ok_or(EngineError::NoLayer(id))?;
    let frame = requested_frame.unwrap_or_else(|| default_frame(doc));

    let Some(motion) = layer.anim_motion.as_deref() else {
        return Ok(json!({
            "layer": id.0,
            "frame": frame,
            "hasMotion": false,
            "enabled": false,
            "active": false,
            "pivot": Value::Null,
            "autoOrient": false,
            "autoOrientOffsetDeg": 0.0,
            "spatialHandles": {},
            "keyFrames": [],
            "pose": pose_json(LayerTransformPose::default()),
            "tracks": {},
        }));
    };

    let pose = motion.eval_transform_at(frame as usize, layer.z_depth);
    let tracks = serde_json::to_value(&motion.tracks).unwrap_or_else(|_| json!({}));
    let spatial_handles = serde_json::to_value(&motion.spatial_handles).unwrap_or_else(|_| json!({}));
    Ok(json!({
        "layer": id.0,
        "frame": frame,
        "hasMotion": true,
        "enabled": motion.enabled,
        "active": motion.is_active(),
        "pivot": pivot_json(motion.pivot),
        "autoOrient": motion.auto_orient,
        "autoOrientOffsetDeg": motion.auto_orient_offset_deg,
        "spatialHandles": spatial_handles,
        "keyFrames": motion.all_key_frames(),
        "pose": pose_json(pose),
        "tracks": tracks,
    }))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        CommandSpec {
            id: "animation.motion.setKey",
            label: "Set Motion Keyframe",
            menu: &[],
            shortcut: None,
            params: r##"{"layer":id?,"frame":u32?,"channel":str,"value":f32,"interp":"hold|linear|easeIn|easeOut|easeInOut"|{"bezier":[x1,y1,x2,y2]}?,"breakdown":bool?} | {"layer":id?,"frame":u32?,"channels":{"posX":f32,...},"interp":...,"breakdown":bool?}"##,
            enabled: has_layer_target,
            run: motion_set_key,
            journal: true,
        },
        CommandSpec {
            id: "animation.motion.deleteKey",
            label: "Delete Motion Keyframe",
            menu: &[],
            shortcut: None,
            params: r##"{"layer":id?,"frame":u32?,"frames":[u32]?,"channel":str?,"channels":[str]?}"##,
            enabled: has_layer_target,
            run: motion_delete_key,
            journal: true,
        },
        CommandSpec {
            id: "animation.motion.moveKeys",
            label: "Move Motion Keyframes",
            menu: &[],
            shortcut: None,
            params: r##"{"layer":id?,"frames":[u32]|"fromFrame":u32,"delta":i32|"toFrame":u32,"channel":str?,"channels":[str]?}"##,
            enabled: has_layer_target,
            run: motion_move_keys,
            journal: true,
        },
        CommandSpec {
            id: "animation.motion.setInterp",
            label: "Set Motion Keyframe Interpolation",
            menu: &[],
            shortcut: None,
            params: r##"{"layer":id?,"frame":u32?,"frames":[u32]?,"channel":str?,"channels":[str]?,"interp":"hold|linear|easeIn|easeOut|easeInOut"|{"bezier":[x1,y1,x2,y2]}?,"breakdown":bool?}"##,
            enabled: has_layer_target,
            run: motion_set_interp,
            journal: true,
        },
        CommandSpec {
            id: "animation.motion.editKeys",
            label: "Edit Motion Keyframes",
            menu: &[],
            shortcut: None,
            params: r##"{"layer":id?,"channel":str,"edits":[{"origFrame":u32,"newFrame":u32?,"value":f32?,"interp":"auto|hold|linear|easeIn|easeOut|easeInOut"|{"bezier":[x1,y1,x2,y2]}?,"breakdown":bool?}],"slideBreakdowns":bool=false}"##,
            enabled: has_layer_target,
            run: motion_edit_keys,
            journal: true,
        },
        CommandSpec {
            id: "animation.motion.insertKey",
            label: "Insert Motion Keyframe (Preserve Curve)",
            menu: &[],
            shortcut: None,
            params: r##"{"layer":id?,"channel":str,"frame":u32?,"defaultInterp":...}"##,
            enabled: has_layer_target,
            run: motion_insert_key,
            journal: true,
        },
        CommandSpec {
            id: "animation.motion.setInfinity",
            label: "Set Motion Channel Infinity",
            menu: &[],
            shortcut: None,
            params: r##"{"layer":id?,"channel":str,"pre":"constant|cycle|cycleOffset|oscillate"?,"post":"constant|cycle|cycleOffset|oscillate"?}"##,
            enabled: has_layer_target,
            run: motion_set_infinity,
            journal: true,
        },
        CommandSpec {
            id: "animation.motion.batchEditKeys",
            label: "Batch Edit Motion Keyframes",
            menu: &[],
            shortcut: None,
            params: r##"{"layer":id?,"items":[{"channel":str,"edits":[{"origFrame":u32,"newFrame":u32?,"value":f32?,"interp":...,"breakdown":bool?}]}],"slideBreakdowns":bool=false}"##,
            enabled: has_layer_target,
            run: motion_batch_edit_keys,
            journal: true,
        },
        CommandSpec {
            id: "animation.motion.batchDeleteKeys",
            label: "Batch Delete Motion Keyframes",
            menu: &[],
            shortcut: None,
            params: r##"{"layer":id?,"items":[{"channel":str,"frames":[u32]}]}"##,
            enabled: has_layer_target,
            run: motion_batch_delete_keys,
            journal: true,
        },
        CommandSpec {
            id: "animation.motion.setPivot",
            label: "Set Motion Pivot",
            menu: &[],
            shortcut: None,
            params: r##"{"layer":id?,"pivot":[x,y]|null}"##,
            enabled: has_layer_target,
            run: motion_set_pivot,
            journal: true,
        },
        CommandSpec {
            id: "animation.motion.setEnabled",
            label: "Set Motion Enabled",
            menu: &[],
            shortcut: None,
            params: r##"{"layer":id?,"enabled":bool}"##,
            enabled: has_layer_target,
            run: motion_set_enabled,
            journal: true,
        },
        CommandSpec {
            id: "animation.motion.clearTrack",
            label: "Clear Motion Track",
            menu: &[],
            shortcut: None,
            params: r##"{"layer":id?,"channel":str?,"channels":[str]?,"scope":"transform|fx|all"?,"keepPivot":bool=false}"##,
            enabled: has_layer_target,
            run: motion_clear_track,
            journal: true,
        },
        CommandSpec {
            id: "animation.motion.setAutoOrient",
            label: "Set Motion Auto-Orient",
            menu: &[],
            shortcut: None,
            params: r##"{"layer":id?,"enabled":bool?,"offsetDeg":f32?}"##,
            enabled: has_layer_target,
            run: motion_set_auto_orient,
            journal: true,
        },
        CommandSpec {
            id: "animation.motion.setSpatialHandle",
            label: "Set Motion Path Handle",
            menu: &[],
            shortcut: None,
            params: r##"{"layer":id?,"frame":u32,"inTan":[f32,f32]?,"outTan":[f32,f32]?,"broken":bool?,"clear":bool?}"##,
            enabled: has_layer_target,
            run: motion_set_spatial_handle,
            journal: true,
        },
        CommandSpec {
            id: "animation.motion.shiftPositionPath",
            label: "Shift Motion Position Path",
            menu: &[],
            shortcut: None,
            params: r##"{"layer":id?,"dx":f32,"dy":f32}"##,
            enabled: has_layer_target,
            run: motion_shift_position_path,
            journal: true,
        },
        CommandSpec {
            id: "animation.motion.get",
            label: "Get Motion",
            menu: &[],
            shortcut: None,
            params: r##"{"layer":id?,"frame":u32?}"##,
            enabled: has_layer_target,
            run: motion_get,
            journal: false,
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn new_doc_session(width: u32, height: u32) -> Session {
        let mut s = Session::new();
        s.execute("file.new", json!({ "width": width, "height": height })).unwrap();
        s
    }

    fn active_layer_id(s: &Session) -> LayerId {
        s.active().unwrap().active_layer.unwrap()
    }

    fn assert_motion_set_and_get(s: &mut Session, bg_id: LayerId) {
        // Single-channel setKey on Background layer (position-locked only -> editable).
        let r0 = s
            .execute("animation.motion.setKey", json!({ "frame": 0, "channel": "posX", "value": 0.0, "interp": "linear" }))
            .unwrap();
        assert_eq!(r0["layer"], bg_id.0);
        assert_eq!(r0["frame"], 0);
        assert_eq!(r0["updated"], 1);
        assert_eq!(r0["active"], true);

        let r1 = s
            .execute("animation.motion.setKey", json!({ "frame": 10, "channel": "posX", "value": 100.0 }))
            .unwrap();
        assert_eq!(r1["updated"], 1);

        // Batch multi-channel setKey with explicit interp + breakdown.
        let r_batch = s
            .execute(
                "animation.motion.setKey",
                json!({
                    "frame": 0,
                    "channels": { "posY": 20.0, "scaleX": 2.0, "opacity": 0.5, "depthZ": -15.0, "fxWaveAmplitude": 12.0 },
                    "interp": "easeInOut",
                    "breakdown": true
                }),
            )
            .unwrap();
        assert_eq!(r_batch["updated"], 5);
        assert_eq!(r_batch["active"], true);

        // Evaluate pose at in-between frame 5.
        let got = s.execute("animation.motion.get", json!({ "frame": 5 })).unwrap();
        assert_eq!(got["layer"], bg_id.0);
        assert_eq!(got["frame"], 5);
        assert_eq!(got["hasMotion"], true);
        assert_eq!(got["enabled"], true);
        assert_eq!(got["active"], true);
        assert_eq!(got["keyFrames"], json!([0, 10]));
        assert!((got["pose"]["posX"].as_f64().unwrap() - 50.0).abs() < 1e-4);
        assert!((got["pose"]["posY"].as_f64().unwrap() - 20.0).abs() < 1e-4);
        assert!((got["pose"]["scaleX"].as_f64().unwrap() - 2.0).abs() < 1e-4);
        assert!((got["pose"]["opacity"].as_f64().unwrap() - 0.5).abs() < 1e-4);
        assert!((got["pose"]["depthZ"].as_f64().unwrap() - (-15.0)).abs() < 1e-4);
        assert_eq!(got["tracks"]["posX"]["keys"].as_array().unwrap().len(), 2);

        // Updating value at existing frame preserves interp and breakdown when omitted.
        let r_upd = s
            .execute("animation.motion.setKey", json!({ "frame": 0, "channel": "posY", "value": 40.0 }))
            .unwrap();
        assert_eq!(r_upd["updated"], 1);
        let key_y = s
            .active()
            .unwrap()
            .doc
            .layer(bg_id)
            .unwrap()
            .anim_motion
            .as_deref()
            .unwrap()
            .track(AnimChannelId::PosY)
            .unwrap()
            .key_at(0)
            .copied()
            .unwrap();
        assert_eq!(key_y.value, 40.0);
        assert_eq!(key_y.interp, CameraInterp::EaseInOut);
        assert!(key_y.breakdown);

        // 0-Undo no-op on identical setKey.
        let rev_before = s.active().unwrap().revision;
        let r_noop = s
            .execute("animation.motion.setKey", json!({ "frame": 0, "channel": "posY", "value": 40.0 }))
            .unwrap();
        assert_eq!(r_noop["updated"], 0);
        assert_eq!(s.active().unwrap().revision, rev_before);
    }

    fn assert_motion_pivot_and_enabled(s: &mut Session) {
        let p_res = s.execute("animation.motion.setPivot", json!({ "pivot": [64.0, 32.0] })).unwrap();
        assert_eq!(p_res["pivot"], json!([64.0, 32.0]));
        assert_eq!(p_res["hasMotion"], true);
        let rev_after_pivot = s.active().unwrap().revision;
        s.execute("animation.motion.setPivot", json!({ "pivot": [64.0, 32.0] })).unwrap();
        assert_eq!(s.active().unwrap().revision, rev_after_pivot);

        let e_off = s.execute("animation.motion.setEnabled", json!({ "enabled": false })).unwrap();
        assert_eq!(e_off["enabled"], false);
        assert_eq!(e_off["active"], false);
        assert_eq!(e_off["changed"], true);
        let got_off = s.execute("animation.motion.get", json!({ "frame": 5 })).unwrap();
        assert_eq!(got_off["pose"]["posX"], 0.0);

        let rev_after_off = s.active().unwrap().revision;
        let e_off_noop = s.execute("animation.motion.setEnabled", json!({ "enabled": false })).unwrap();
        assert_eq!(e_off_noop["changed"], false);
        assert_eq!(s.active().unwrap().revision, rev_after_off);

        let e_on = s.execute("animation.motion.setEnabled", json!({ "enabled": true })).unwrap();
        assert_eq!(e_on["active"], true);
        assert_eq!(e_on["changed"], true);
    }

    fn assert_motion_clear_delete_and_undo(s: &mut Session, bg_id: LayerId) {
        // clearTrack with keepPivot: true clears all keys while preserving pivot.
        let c_keep = s.execute("animation.motion.clearTrack", json!({ "keepPivot": true })).unwrap();
        assert_eq!(c_keep["cleared"], true);
        assert_eq!(c_keep["hasMotion"], true);
        let got_keep = s.execute("animation.motion.get", json!({})).unwrap();
        assert_eq!(got_keep["pivot"], json!([64.0, 32.0]));
        assert_eq!(got_keep["keyFrames"], json!([]));

        // 1-step Undo restores all cleared tracks; Redo clears them again.
        assert_eq!(s.execute("edit.undo", json!({})).unwrap(), true);
        assert_eq!(s.execute("animation.motion.get", json!({})).unwrap()["keyFrames"], json!([0, 10]));
        assert_eq!(s.execute("edit.redo", json!({})).unwrap(), true);
        assert_eq!(s.execute("animation.motion.get", json!({})).unwrap()["keyFrames"], json!([]));

        // clearTrack without keepPivot prunes anim_motion to None.
        let c_all = s.execute("animation.motion.clearTrack", json!({})).unwrap();
        assert_eq!(c_all["cleared"], true);
        assert_eq!(c_all["hasMotion"], false);
        assert!(s.active().unwrap().doc.layer(bg_id).unwrap().anim_motion.is_none());

        // 0-Undo no-op clearTrack when anim_motion is None.
        let rev_none = s.active().unwrap().revision;
        let c_noop = s.execute("animation.motion.clearTrack", json!({})).unwrap();
        assert_eq!(c_noop["cleared"], false);
        assert_eq!(c_noop["hasMotion"], false);
        assert_eq!(s.active().unwrap().revision, rev_none);

        // deleteKey prunes empty anim_motion and undoes/redoes atomically in 1 step.
        s.execute("animation.motion.setKey", json!({ "frame": 3, "channel": "rotation", "value": 45.0 })).unwrap();
        let d_miss_rev = s.active().unwrap().revision;
        let d_miss = s.execute("animation.motion.deleteKey", json!({ "frame": 9 })).unwrap();
        assert_eq!(d_miss["deleted"], 0);
        assert_eq!(s.active().unwrap().revision, d_miss_rev);

        let d_hit = s.execute("animation.motion.deleteKey", json!({ "frame": 3 })).unwrap();
        assert_eq!(d_hit["deleted"], 1);
        assert_eq!(d_hit["hasMotion"], false);
        assert!(s.active().unwrap().doc.layer(bg_id).unwrap().anim_motion.is_none());

        assert_eq!(s.execute("edit.undo", json!({})).unwrap(), true);
        assert_eq!(s.execute("animation.motion.get", json!({ "frame": 3 })).unwrap()["pose"]["rotation"], 45.0);
        assert_eq!(s.execute("edit.redo", json!({})).unwrap(), true);
        assert_eq!(s.execute("animation.motion.get", json!({ "frame": 3 })).unwrap()["hasMotion"], false);
    }

    #[test]
    fn motion_set_get_delete_clear_and_atomic_undo_redo() {
        let mut s = new_doc_session(128, 128);
        s.execute("timeline.create", json!({ "duration": 24, "fps": 24.0 })).unwrap();
        let bg_id = active_layer_id(&s);
        assert_motion_set_and_get(&mut s, bg_id);
        assert_motion_pivot_and_enabled(&mut s);
        assert_motion_clear_delete_and_undo(&mut s, bg_id);
    }

    #[test]
    fn motion_move_keys_handles_adjacent_shift_and_set_interp_bezier() {
        let mut s = new_doc_session(64, 64);
        s.execute("timeline.create", json!({ "duration": 20, "fps": 24.0 })).unwrap();
        let id = active_layer_id(&s);

        s.execute("animation.motion.setKey", json!({ "frame": 2, "channels": { "posX": 20.0, "posY": 200.0 } })).unwrap();
        s.execute("animation.motion.setKey", json!({ "frame": 3, "channel": "posX", "value": 30.0 })).unwrap();

        // Shift adjacent frames [2, 3] by +1 -> [3, 4] without clobbering key at 3.
        let mv_pos = s.execute("animation.motion.moveKeys", json!({ "frames": [2, 3], "delta": 1 })).unwrap();
        assert_eq!(mv_pos["layer"], id.0);
        assert_eq!(mv_pos["moved"], 3);
        let motion = s.active().unwrap().doc.layer(id).unwrap().anim_motion.as_deref().unwrap();
        assert_eq!(motion.track(AnimChannelId::PosX).unwrap().key_at(2), None);
        assert_eq!(motion.track(AnimChannelId::PosX).unwrap().key_at(3).map(|k| k.value), Some(20.0));
        assert_eq!(motion.track(AnimChannelId::PosX).unwrap().key_at(4).map(|k| k.value), Some(30.0));
        assert_eq!(motion.track(AnimChannelId::PosY).unwrap().key_at(3).map(|k| k.value), Some(200.0));

        // Negative shift on single channel posX via fromFrame + toFrame (4 -> 10, then [3, 10] by -2 -> [1, 8]).
        let mv_to = s
            .execute("animation.motion.moveKeys", json!({ "fromFrame": 4, "toFrame": 10, "channel": "posX" }))
            .unwrap();
        assert_eq!(mv_to["moved"], 1);
        let mv_neg = s
            .execute("animation.motion.moveKeys", json!({ "frames": [3, 10], "delta": -2, "channel": "posX" }))
            .unwrap();
        assert_eq!(mv_neg["moved"], 2);
        let motion = s.active().unwrap().doc.layer(id).unwrap().anim_motion.as_deref().unwrap();
        assert_eq!(motion.track(AnimChannelId::PosX).unwrap().key_at(1).map(|k| k.value), Some(20.0));
        assert_eq!(motion.track(AnimChannelId::PosX).unwrap().key_at(8).map(|k| k.value), Some(30.0));
        assert_eq!(motion.track(AnimChannelId::PosY).unwrap().key_at(3).map(|k| k.value), Some(200.0));

        // setInterp with Bezier overshoot + breakdown; non-existent frame 5 is not created.
        let si = s
            .execute(
                "animation.motion.setInterp",
                json!({
                    "frames": [1, 5],
                    "channel": "posX",
                    "interp": { "bezier": [0.25, 1.8, 0.75, 1.8] },
                    "breakdown": true
                }),
            )
            .unwrap();
        assert_eq!(si["updated"], 1);
        let k1 = s
            .active()
            .unwrap()
            .doc
            .layer(id)
            .unwrap()
            .anim_motion
            .as_deref()
            .unwrap()
            .track(AnimChannelId::PosX)
            .unwrap()
            .key_at(1)
            .copied()
            .unwrap();
        assert_eq!(k1.interp, CameraInterp::Bezier { cp1: [0.25, 1.8], cp2: [0.75, 1.8] });
        assert!(k1.breakdown);
        assert_eq!(
            s.active().unwrap().doc.layer(id).unwrap().anim_motion.as_deref().unwrap().track(AnimChannelId::PosX).unwrap().key_at(5),
            None
        );

        let mid = s.execute("animation.motion.get", json!({ "frame": 4 })).unwrap()["pose"]["posX"].as_f64().unwrap();
        assert!(mid > 30.0, "Bezier Y overshoot should exceed 30.0, got {mid}");

        // Undo rolls back setInterp, then negative shift, then toFrame shift, then adjacent +1 shift.
        assert_eq!(s.execute("edit.undo", json!({})).unwrap(), true);
        let k1_after_undo = s
            .active()
            .unwrap()
            .doc
            .layer(id)
            .unwrap()
            .anim_motion
            .as_deref()
            .unwrap()
            .track(AnimChannelId::PosX)
            .unwrap()
            .key_at(1)
            .copied()
            .unwrap();
        assert_eq!(k1_after_undo.interp, CameraInterp::Linear);
        assert!(!k1_after_undo.breakdown);

        assert_eq!(s.execute("edit.undo", json!({})).unwrap(), true);
        assert_eq!(s.execute("edit.undo", json!({})).unwrap(), true);
        assert_eq!(s.execute("edit.undo", json!({})).unwrap(), true);
        let restored = s.active().unwrap().doc.layer(id).unwrap().anim_motion.as_deref().unwrap();
        assert_eq!(restored.track(AnimChannelId::PosX).unwrap().key_at(2).map(|k| k.value), Some(20.0));
        assert_eq!(restored.track(AnimChannelId::PosX).unwrap().key_at(3).map(|k| k.value), Some(30.0));
    }

    #[test]
    fn motion_duplicate_layer_clones_anim_motion_independently() {
        let mut s = new_doc_session(64, 64);
        s.execute("layer.new.layer", json!({ "name": "Hero" })).unwrap();
        let orig_id = active_layer_id(&s);

        s.execute("animation.motion.setKey", json!({ "layer": orig_id.0, "frame": 0, "channels": { "posX": 12.0, "rotation": 15.0 } }))
            .unwrap();
        s.execute("animation.motion.setKey", json!({ "layer": orig_id.0, "frame": 8, "channel": "posX", "value": 92.0 }))
            .unwrap();
        s.execute("animation.motion.setPivot", json!({ "layer": orig_id.0, "pivot": [16.0, 24.0] })).unwrap();

        let dup_res = s.execute("layer.duplicate", json!({ "layer": orig_id.0 })).unwrap();
        let dup_id = LayerId(dup_res["layer"].as_u64().unwrap());
        assert_ne!(dup_id, orig_id);

        let orig_before = s.execute("animation.motion.get", json!({ "layer": orig_id.0, "frame": 4 })).unwrap();
        let dup_before = s.execute("animation.motion.get", json!({ "layer": dup_id.0, "frame": 4 })).unwrap();
        assert_eq!(dup_before["hasMotion"], true);
        assert_eq!(dup_before["pivot"], orig_before["pivot"]);
        assert_eq!(dup_before["keyFrames"], orig_before["keyFrames"]);
        assert_eq!(dup_before["pose"], orig_before["pose"]);
        assert_eq!(dup_before["tracks"], orig_before["tracks"]);

        // Mutating the duplicate leaves the original completely untouched.
        s.execute("animation.motion.setKey", json!({ "layer": dup_id.0, "frame": 8, "channel": "posX", "value": -50.0 })).unwrap();
        s.execute("animation.motion.setPivot", json!({ "layer": dup_id.0, "pivot": [4.0, 8.0] })).unwrap();

        let orig_after = s.execute("animation.motion.get", json!({ "layer": orig_id.0, "frame": 4 })).unwrap();
        let dup_after = s.execute("animation.motion.get", json!({ "layer": dup_id.0, "frame": 4 })).unwrap();
        assert_eq!(orig_after["pose"], orig_before["pose"]);
        assert_eq!(orig_after["pivot"], json!([16.0, 24.0]));
        assert_eq!(dup_after["pivot"], json!([4.0, 8.0]));
        assert_ne!(dup_after["pose"]["posX"], orig_after["pose"]["posX"]);
    }

    #[test]
    fn motion_commands_reject_hostile_params_and_locked_layers() {
        let mut s = new_doc_session(64, 64);
        s.execute("layer.new.layer", json!({ "name": "MotionTarget" })).unwrap();
        let id = active_layer_id(&s);

        let rev0 = s.active().unwrap().revision;
        for (cmd, params) in [
            ("animation.motion.setKey", json!(42)),
            ("animation.motion.setKey", json!({})),
            ("animation.motion.setKey", json!({ "channel": "posX" })),
            ("animation.motion.setKey", json!({ "value": 10.0 })),
            ("animation.motion.setKey", json!({ "channel": "posX", "value": 10.0, "channels": { "posY": 5.0 } })),
            ("animation.motion.setKey", json!({ "channels": {} })),
            ("animation.motion.setKey", json!({ "channel": "unknownChannel", "value": 1.0 })),
            ("animation.motion.setKey", json!({ "channel": "posX", "value": f32::NAN })),
            ("animation.motion.setKey", json!({ "channel": "posX", "value": f32::INFINITY })),
            ("animation.motion.setKey", json!({ "channel": "posX", "value": "NaN" })),
            ("animation.motion.setKey", json!({ "channel": "posX", "value": 1e308 })),
            ("animation.motion.setKey", json!({ "channel": "posX", "value": 200_000.0 })),
            ("animation.motion.setKey", json!({ "channel": "opacity", "value": 1.5 })),
            ("animation.motion.setKey", json!({ "channel": "opacity", "value": -0.01 })),
            ("animation.motion.setKey", json!({ "channel": "scaleX", "value": 0.001 })),
            ("animation.motion.setKey", json!({ "channel": "scaleX", "value": 200.0 })),
            ("animation.motion.setKey", json!({ "channel": "posX", "value": 1.0, "frame": MAX_DURATION + 1 })),
            ("animation.motion.setKey", json!({ "channel": "posX", "value": 1.0, "frame": -1 })),
            ("animation.motion.setKey", json!({ "channel": "posX", "value": 1.0, "interp": "cubic" })),
            ("animation.motion.setKey", json!({ "channel": "posX", "value": 1.0, "interp": { "bezier": [-0.1, 0.0, 0.5, 1.0] } })),
            ("animation.motion.setKey", json!({ "channel": "posX", "value": 1.0, "interp": { "bezier": [0.2, 0.0, 1.1, 1.0] } })),
            ("animation.motion.setKey", json!({ "channel": "posX", "value": 1.0, "interp": { "bezier": [0.2, 6.0, 0.8, 1.0] } })),
            ("animation.motion.setKey", json!({ "channel": "posX", "value": 1.0, "interp": { "bezier": [0.2, 0.0, 0.8] } })),
            ("animation.motion.deleteKey", json!("bad")),
            ("animation.motion.deleteKey", json!({ "frames": [] })),
            ("animation.motion.deleteKey", json!({ "frame": 0, "frames": [0] })),
            ("animation.motion.deleteKey", json!({ "channel": "bogus" })),
            ("animation.motion.moveKeys", json!({})),
            ("animation.motion.moveKeys", json!({ "frames": [], "delta": 1 })),
            ("animation.motion.moveKeys", json!({ "fromFrame": 2, "delta": -5 })),
            ("animation.motion.moveKeys", json!({ "fromFrame": MAX_DURATION, "delta": 1 })),
            ("animation.motion.moveKeys", json!({ "frames": [1, 2], "toFrame": 5 })),
            ("animation.motion.moveKeys", json!({ "fromFrame": 1, "delta": 1, "toFrame": 2 })),
            ("animation.motion.moveKeys", json!({ "fromFrame": 1, "toFrame": MAX_DURATION + 1 })),
            ("animation.motion.setInterp", json!({})),
            ("animation.motion.setInterp", json!({ "frame": 0 })),
            ("animation.motion.setInterp", json!({ "interp": { "bezier": [0.5, -10.0, 0.5, 1.0] } })),
            ("animation.motion.setPivot", json!({})),
            ("animation.motion.setPivot", json!({ "pivot": [200_000.0, 0.0] })),
            ("animation.motion.setPivot", json!({ "pivot": [f32::NAN, 0.0] })),
            ("animation.motion.setPivot", json!({ "pivot": [1.0] })),
            ("animation.motion.setEnabled", json!({})),
            ("animation.motion.setEnabled", json!({ "enabled": "yes" })),
            ("animation.motion.clearTrack", json!({ "scope": "video" })),
            ("animation.motion.clearTrack", json!({ "channel": "posX", "scope": "all" })),
            ("animation.motion.clearTrack", json!({ "keepPivot": 1 })),
            ("animation.motion.get", json!(123)),
            ("animation.motion.get", json!({ "frame": MAX_DURATION + 1 })),
        ] {
            assert!(s.execute(cmd, params.clone()).is_err(), "{cmd} should reject {params}");
        }
        assert_eq!(s.active().unwrap().revision, rev0, "rejected calls must not mutate document");

        // Lock pixels on the layer: every mutating motion command must fail without bumping revision.
        s.execute("layer.setProps", json!({ "layer": id.0, "locks": { "pixels": true } })).unwrap();
        let rev_locked = s.active().unwrap().revision;
        for (cmd, params) in [
            ("animation.motion.setKey", json!({ "layer": id.0, "frame": 0, "channel": "posX", "value": 10.0 })),
            ("animation.motion.deleteKey", json!({ "layer": id.0, "frame": 0 })),
            ("animation.motion.moveKeys", json!({ "layer": id.0, "fromFrame": 0, "delta": 1 })),
            ("animation.motion.setInterp", json!({ "layer": id.0, "frame": 0, "interp": "hold" })),
            ("animation.motion.setPivot", json!({ "layer": id.0, "pivot": [10.0, 10.0] })),
            ("animation.motion.setEnabled", json!({ "layer": id.0, "enabled": false })),
            ("animation.motion.clearTrack", json!({ "layer": id.0 })),
        ] {
            assert!(s.execute(cmd, params.clone()).is_err(), "{cmd} should reject pixel-locked layer");
        }
        assert_eq!(s.active().unwrap().revision, rev_locked);

        // Read-only get still succeeds on locked layers.
        assert!(s.execute("animation.motion.get", json!({ "layer": id.0 })).is_ok());
    }

    #[test]
    fn motion_edit_keys_batches_retime_value_bezier_breakdown_slide_atomically() {
        let mut s = new_doc_session(64, 64);
        s.execute("timeline.create", json!({ "duration": 60, "fps": 24.0 })).unwrap();
        let id = active_layer_id(&s);

        // Author keys at F0 (0.0), F10 (50.0, breakdown), F20 (100.0).
        s.execute("animation.motion.setKey", json!({ "layer": id.0, "frame": 0, "channel": "posX", "value": 0.0 })).unwrap();
        s.execute(
            "animation.motion.setKey",
            json!({ "layer": id.0, "frame": 10, "channel": "posX", "value": 50.0, "breakdown": true }),
        )
        .unwrap();
        s.execute("animation.motion.setKey", json!({ "layer": id.0, "frame": 20, "channel": "posX", "value": 100.0 })).unwrap();

        let hist_before = s.active().unwrap().history.entries().len();
        // Simultaneous retime + value + Bezier tangent + breakdown edit across F0 & F20, with slideBreakdowns: true.
        // Moving F20 -> F40 while F0 stays at F0 should slide the midpoint breakdown F10 -> F20 proportionally.
        // Non-existent origFrame 99 must be ignored (no phantom key created).
        let res = s
            .execute(
                "animation.motion.editKeys",
                json!({
                    "layer": id.0,
                    "channel": "posX",
                    "edits": [
                        { "origFrame": 0, "newFrame": 0, "value": 10.0, "interp": { "bezier": [0.25, 1.4, 0.75, 0.8] }, "breakdown": false },
                        { "origFrame": 20, "newFrame": 40, "value": 180.0, "interp": "easeOut" },
                        { "origFrame": 99, "newFrame": 35, "value": 500.0 }
                    ],
                    "slideBreakdowns": true
                }),
            )
            .unwrap();
        assert_eq!(res["layer"], id.0);
        assert_eq!(res["channel"], "posX");
        assert!(res["updated"].as_u64().unwrap() >= 2);
        assert_eq!(
            s.active().unwrap().history.entries().len(),
            hist_before + 1,
            "editKeys must create exactly 1 atomic Undo step"
        );

        let track = s
            .active()
            .unwrap()
            .doc
            .layer(id)
            .unwrap()
            .anim_motion
            .as_deref()
            .unwrap()
            .track(AnimChannelId::PosX)
            .unwrap()
            .clone();
        assert_eq!(track.len(), 3, "non-existent origFrame must not create phantom keys");
        let k0 = track.key_at(0).copied().unwrap();
        assert_eq!(k0.value, 10.0);
        assert_eq!(k0.interp, CameraInterp::Bezier { cp1: [0.25, 1.4], cp2: [0.75, 0.8] });
        assert!(!k0.breakdown);
        let k_bd = track.key_at(20).copied().expect("breakdown key should slide proportionally from F10 to F20");
        assert_eq!(k_bd.value, 50.0);
        assert!(k_bd.breakdown);
        assert_eq!(track.key_at(10), None);
        let k_end = track.key_at(40).copied().unwrap();
        assert_eq!(k_end.value, 180.0);
        assert_eq!(k_end.interp, CameraInterp::EaseOut);

        // 0-Undo no-op on identical edit.
        let rev_before_noop = s.active().unwrap().revision;
        let hist_before_noop = s.active().unwrap().history.entries().len();
        let noop = s
            .execute(
                "animation.motion.editKeys",
                json!({
                    "layer": id.0,
                    "channel": "posX",
                    "edits": [
                        { "origFrame": 40, "newFrame": 40, "value": 180.0, "interp": "easeOut" }
                    ],
                    "slideBreakdowns": true
                }),
            )
            .unwrap();
        assert_eq!(noop["updated"], 0);
        assert_eq!(s.active().unwrap().revision, rev_before_noop);
        assert_eq!(s.active().unwrap().history.entries().len(), hist_before_noop);

        // 1 Undo restores F0/F10/F20 atomically.
        assert_eq!(s.execute("edit.undo", json!({})).unwrap(), true);
        let restored = s
            .active()
            .unwrap()
            .doc
            .layer(id)
            .unwrap()
            .anim_motion
            .as_deref()
            .unwrap()
            .track(AnimChannelId::PosX)
            .unwrap();
        assert_eq!(restored.key_at(0).map(|k| k.value), Some(0.0));
        assert_eq!(restored.key_at(10).map(|k| (k.value, k.breakdown)), Some((50.0, true)));
        assert_eq!(restored.key_at(20).map(|k| k.value), Some(100.0));
        assert_eq!(restored.key_at(40), None);

        // Hostile inputs must be rejected without bumping revision.
        let rev_hostile = s.active().unwrap().revision;
        for params in [
            json!({ "channel": "posX", "edits": [] }),
            json!({ "channel": "bogus", "edits": [{ "origFrame": 0, "newFrame": 1 }] }),
            json!({
                "channel": "posX",
                "edits": [
                    { "origFrame": 0, "newFrame": 2 },
                    { "origFrame": 0, "newFrame": 3 }
                ]
            }),
            json!({ "channel": "posX", "edits": [{ "origFrame": 0, "newFrame": 1, "value": 250_000.0 }] }),
            json!({ "channel": "posX", "edits": [{ "origFrame": 0, "newFrame": 1, "interp": { "bezier": [-0.2, 0.0, 0.5, 1.0] } }] }),
            json!({ "channel": "posX", "edits": [{ "origFrame": 0, "newFrame": MAX_DURATION + 1 }] }),
            json!({ "channel": "posX", "edits": [{ "origFrame": 0, "newFrame": 1 }], "slideBreakdowns": "yes" }),
        ] {
            assert!(
                s.execute("animation.motion.editKeys", params.clone()).is_err(),
                "animation.motion.editKeys should reject {params}"
            );
        }
        assert_eq!(s.active().unwrap().revision, rev_hostile);

        // Pixel-locked layer must be rejected.
        s.execute("layer.setProps", json!({ "layer": id.0, "locks": { "pixels": true } })).unwrap();
        let rev_locked = s.active().unwrap().revision;
        assert!(
            s.execute(
                "animation.motion.editKeys",
                json!({ "layer": id.0, "channel": "posX", "edits": [{ "origFrame": 0, "newFrame": 5 }] })
            )
            .is_err()
        );
        assert_eq!(s.active().unwrap().revision, rev_locked);
    }

    #[test]
    fn motion_insert_key_infinity_and_multi_channel_batch_edit_delete() {
        let mut s = new_doc_session(64, 64);
        s.execute("timeline.create", json!({ "duration": 32, "fps": 24.0 })).unwrap();
        let id = active_layer_id(&s);

        s.execute("animation.motion.setKey", json!({ "layer": id.0, "frame": 0, "channel": "posX", "value": 0.0, "interp": "easeInOut" })).unwrap();
        s.execute("animation.motion.setKey", json!({ "layer": id.0, "frame": 12, "channel": "posX", "value": 120.0, "interp": "easeInOut" })).unwrap();
        s.execute("animation.motion.setKey", json!({ "layer": id.0, "frame": 0, "channel": "posY", "value": 10.0, "interp": "linear" })).unwrap();
        s.execute("animation.motion.setKey", json!({ "layer": id.0, "frame": 12, "channel": "posY", "value": 50.0, "interp": "linear" })).unwrap();

        let before_f6 = s.active().unwrap().doc.layer(id).unwrap().anim_motion.as_deref().unwrap().eval_transform_at(6, 0.0).pos_x;
        let hist0 = s.active().unwrap().history.entries().len();
        let ins = s.execute("animation.motion.insertKey", json!({ "layer": id.0, "channel": "posX", "frame": 6 })).unwrap();
        assert_eq!(ins["inserted"], true);
        assert_eq!(s.active().unwrap().history.entries().len(), hist0 + 1);
        let after_f6 = s.active().unwrap().doc.layer(id).unwrap().anim_motion.as_deref().unwrap().eval_transform_at(6, 0.0).pos_x;
        assert!((before_f6 - after_f6).abs() < 1e-2);

        // setInfinity + Undo roundtrip
        s.execute("animation.motion.setInfinity", json!({ "layer": id.0, "channel": "posX", "pre": "oscillate", "post": "cycleOffset" })).unwrap();
        let tr = s.active().unwrap().doc.layer(id).unwrap().anim_motion.as_deref().unwrap().track(AnimChannelId::PosX).unwrap();
        assert_eq!(tr.pre_infinity, photocraft_doc::InfinityMode::Oscillate);
        assert_eq!(tr.post_infinity, photocraft_doc::InfinityMode::CycleOffset);

        // batchEditKeys across PosX + PosY in 1 atomic Undo step
        let hist_be = s.active().unwrap().history.entries().len();
        s.execute(
            "animation.motion.batchEditKeys",
            json!({
                "layer": id.0,
                "items": [
                    { "channel": "posX", "edits": [{ "origFrame": 0, "interp": "auto" }, { "origFrame": 12, "interp": "auto" }] },
                    { "channel": "posY", "edits": [{ "origFrame": 0, "interp": "auto" }, { "origFrame": 12, "interp": "auto" }] }
                ]
            }),
        )
        .unwrap();
        assert_eq!(s.active().unwrap().history.entries().len(), hist_be + 1);
        let m = s.active().unwrap().doc.layer(id).unwrap().anim_motion.as_deref().unwrap();
        assert_eq!(m.track(AnimChannelId::PosX).unwrap().key_at(12).unwrap().interp, CameraInterp::Auto);
        assert_eq!(m.track(AnimChannelId::PosY).unwrap().key_at(12).unwrap().interp, CameraInterp::Auto);

        // batchDeleteKeys across PosX + PosY in 1 atomic Undo step
        let hist_bd = s.active().unwrap().history.entries().len();
        let del = s
            .execute(
                "animation.motion.batchDeleteKeys",
                json!({
                    "layer": id.0,
                    "items": [
                        { "channel": "posX", "frames": [6] },
                        { "channel": "posY", "frames": [12] }
                    ]
                }),
            )
            .unwrap();
        assert_eq!(del["deleted"], 2);
        assert_eq!(s.active().unwrap().history.entries().len(), hist_bd + 1);
        s.execute("edit.undo", json!({})).unwrap();
        let m2 = s.active().unwrap().doc.layer(id).unwrap().anim_motion.as_deref().unwrap();
        assert!(m2.track(AnimChannelId::PosX).unwrap().key_at(6).is_some());
        assert!(m2.track(AnimChannelId::PosY).unwrap().key_at(12).is_some());

        // Hostile params and locked layer rejected.
        assert!(s.execute("animation.motion.setInfinity", json!({ "channel": "posX" })).is_err());
        assert!(s.execute("animation.motion.setInfinity", json!({ "channel": "posX", "pre": "bogus" })).is_err());
        assert!(s.execute("animation.motion.batchEditKeys", json!({ "items": [] })).is_err());
        assert!(s.execute("animation.motion.batchDeleteKeys", json!({ "items": [] })).is_err());
        s.execute("layer.setProps", json!({ "layer": id.0, "locks": { "pixels": true } })).unwrap();
        assert!(s.execute("animation.motion.insertKey", json!({ "layer": id.0, "channel": "posX", "frame": 3 })).is_err());
    }

    #[test]
    fn keyframed_color_balance_per_frame_undo_and_clear_channels() {
        let mut s = new_doc_session(64, 64);
        s.execute("timeline.create", json!({ "frames": 24, "fps": 24.0 })).unwrap();
        let created = s.execute("layer.newAdjustmentLayer.colorBalance", json!({})).unwrap();
        let id = LayerId(created["layer"].as_u64().unwrap());

        let hist0 = s.active().unwrap().history.entries().len();
        s.execute(
            "animation.motion.setKey",
            json!({ "layer": id.0, "frame": 0, "channel": "adjCbShadowsR", "value": 25.0 }),
        )
        .unwrap();
        assert_eq!(s.active().unwrap().history.entries().len(), hist0 + 1);

        s.execute(
            "animation.motion.setKey",
            json!({ "layer": id.0, "frame": 10, "channel": "adjCbShadowsR", "value": -40.0 }),
        )
        .unwrap();
        assert_eq!(s.active().unwrap().history.entries().len(), hist0 + 2);

        // Undoing frame 10 preserves frame 0 key independently.
        s.execute("edit.undo", json!({})).unwrap();
        let m = s.active().unwrap().doc.layer(id).unwrap().anim_motion.as_deref().unwrap();
        let tr = m.track(AnimChannelId::AdjCbShadowsR).expect("frame 0 key preserved");
        assert_eq!(tr.len(), 1);
        assert_eq!(tr.key_at(0).unwrap().value, 25.0);
        assert!(tr.key_at(10).is_none());

        // Redo frame 10, also key midtones + posX, then clear only adjustment channels in 1 atomic Undo step.
        s.execute("edit.redo", json!({})).unwrap();
        s.execute(
            "animation.motion.setKey",
            json!({ "layer": id.0, "frame": 5, "channels": { "adjCbMidtonesG": 30.0, "posX": 15.0 } }),
        )
        .unwrap();

        let hist_before_clear = s.active().unwrap().history.entries().len();
        let cleared = s
            .execute(
                "animation.motion.clearTrack",
                json!({
                    "layer": id.0,
                    "channels": ["adjCbShadowsR", "adjCbMidtonesG"]
                }),
            )
            .unwrap();
        assert_eq!(cleared["cleared"], true);
        assert_eq!(s.active().unwrap().history.entries().len(), hist_before_clear + 1);

        let after_clear = s.active().unwrap().doc.layer(id).unwrap().anim_motion.as_deref().unwrap();
        assert!(!after_clear.has_adjustment_keys(), "adjustment channels cleared");
        assert!(after_clear.has_transform_keys(), "transform channel untouched");

        // 1 Undo restores both cleared adjustment channels.
        s.execute("edit.undo", json!({})).unwrap();
        let restored = s.active().unwrap().doc.layer(id).unwrap().anim_motion.as_deref().unwrap();
        assert!(restored.track(AnimChannelId::AdjCbShadowsR).is_some_and(|t| t.len() == 2));
        assert!(restored.track(AnimChannelId::AdjCbMidtonesG).is_some_and(|t| t.len() == 1));
    }

    fn assert_spatial_path_commands_and_move_remap(s: &mut Session, id: LayerId) {
        use photocraft_doc::motion::SpatialPathHandle;

        // 1. setAutoOrient commits 1 Undo step + 0-Undo no-op on repeat.
        let h0 = s.active().unwrap().history.entries().len();
        let ao = s
            .execute("animation.motion.setAutoOrient", json!({ "layer": id.0, "enabled": true, "offsetDeg": 30.0 }))
            .unwrap();
        assert_eq!(ao["enabled"], true);
        assert_eq!(ao["offsetDeg"], 30.0);
        assert_eq!(ao["changed"], true);
        assert_eq!(s.active().unwrap().history.entries().len(), h0 + 1);
        let rev_ao = s.active().unwrap().revision;
        let ao_noop = s
            .execute("animation.motion.setAutoOrient", json!({ "layer": id.0, "enabled": true, "offsetDeg": 30.0 }))
            .unwrap();
        assert_eq!(ao_noop["changed"], false);
        assert_eq!(s.active().unwrap().revision, rev_ao);

        // 2. setSpatialHandle commits 1 Undo step + 0-Undo no-op on repeat.
        let h1 = s.active().unwrap().history.entries().len();
        let sh = s
            .execute(
                "animation.motion.setSpatialHandle",
                json!({ "layer": id.0, "frame": 0, "outTan": [0.0, -60.0], "broken": false }),
            )
            .unwrap();
        assert_eq!(sh["changed"], true);
        assert_eq!(s.active().unwrap().history.entries().len(), h1 + 1);
        let rev_sh = s.active().unwrap().revision;
        let sh_noop = s
            .execute(
                "animation.motion.setSpatialHandle",
                json!({ "layer": id.0, "frame": 0, "outTan": [0.0, -60.0], "broken": false }),
            )
            .unwrap();
        assert_eq!(sh_noop["changed"], false);
        assert_eq!(s.active().unwrap().revision, rev_sh);

        // 3. shiftPositionPath shifts PosX by +25 and creates matching PosY keys at +40 in 1 Undo step.
        let h2 = s.active().unwrap().history.entries().len();
        let shifted = s
            .execute("animation.motion.shiftPositionPath", json!({ "layer": id.0, "dx": 25.0, "dy": 40.0 }))
            .unwrap();
        assert_eq!(shifted["shifted"], 4);
        assert_eq!(s.active().unwrap().history.entries().len(), h2 + 1);
        let m_shifted = s.active().unwrap().doc.layer(id).unwrap().anim_motion.as_deref().unwrap();
        assert_eq!(m_shifted.track(AnimChannelId::PosX).unwrap().key_at(0).unwrap().value, 25.0);
        assert_eq!(m_shifted.track(AnimChannelId::PosX).unwrap().key_at(10).unwrap().value, 125.0);
        assert_eq!(m_shifted.track(AnimChannelId::PosY).unwrap().key_at(0).unwrap().value, 40.0);
        assert_eq!(m_shifted.track(AnimChannelId::PosY).unwrap().key_at(10).unwrap().value, 40.0);

        // 4. moveKeys remaps spatial_handles frame index from F0 -> F4.
        let h3 = s.active().unwrap().history.entries().len();
        s.execute("animation.motion.moveKeys", json!({ "layer": id.0, "frames": [0], "delta": 4 })).unwrap();
        assert_eq!(s.active().unwrap().history.entries().len(), h3 + 1);
        let m_moved = s.active().unwrap().doc.layer(id).unwrap().anim_motion.as_deref().unwrap();
        assert!(!m_moved.spatial_handles.contains_key(&0), "old frame 0 handle must move");
        assert_eq!(
            m_moved.spatial_handles.get(&4),
            Some(&SpatialPathHandle { in_tan: [0.0, 0.0], out_tan: [0.0, -60.0], broken: false })
        );
    }

    fn assert_spatial_path_undo_and_hostile(s: &mut Session, id: LayerId) {
        // 5. Undo reverts moveKeys -> shiftPositionPath -> setSpatialHandle -> setAutoOrient cleanly.
        assert_eq!(s.execute("edit.undo", json!({})).unwrap(), true);
        let m_u1 = s.active().unwrap().doc.layer(id).unwrap().anim_motion.as_deref().unwrap();
        assert!(m_u1.spatial_handles.contains_key(&0));
        assert!(!m_u1.spatial_handles.contains_key(&4));

        assert_eq!(s.execute("edit.undo", json!({})).unwrap(), true);
        let m_u2 = s.active().unwrap().doc.layer(id).unwrap().anim_motion.as_deref().unwrap();
        assert_eq!(m_u2.track(AnimChannelId::PosX).unwrap().key_at(0).unwrap().value, 0.0);
        assert!(m_u2.track(AnimChannelId::PosY).is_none());

        assert_eq!(s.execute("edit.undo", json!({})).unwrap(), true);
        let m_u3 = s.active().unwrap().doc.layer(id).unwrap().anim_motion.as_deref().unwrap();
        assert!(m_u3.spatial_handles.is_empty());

        assert_eq!(s.execute("edit.undo", json!({})).unwrap(), true);
        let m_u4 = s.active().unwrap().doc.layer(id).unwrap().anim_motion.as_deref().unwrap();
        assert!(!m_u4.auto_orient);
        assert_eq!(m_u4.auto_orient_offset_deg, 0.0);

        // 6. Hostile params rejected cleanly.
        for (cmd, params) in [
            ("animation.motion.setAutoOrient", json!({})),
            ("animation.motion.setAutoOrient", json!({ "offsetDeg": 500.0 })),
            ("animation.motion.setAutoOrient", json!({ "enabled": "true" })),
            ("animation.motion.setSpatialHandle", json!({ "frame": 0 })),
            ("animation.motion.setSpatialHandle", json!({ "frame": 0, "inTan": [f32::NAN, 0.0] })),
            ("animation.motion.setSpatialHandle", json!({ "frame": 0, "outTan": [200_000.0, 0.0] })),
            ("animation.motion.shiftPositionPath", json!({ "dx": 10.0 })),
            ("animation.motion.shiftPositionPath", json!({ "dx": 200_000.0, "dy": 0.0 })),
        ] {
            assert!(s.execute(cmd, params.clone()).is_err(), "{cmd} must reject {params}");
        }
    }

    #[test]
    fn auto_orient_spatial_handle_and_shift_position_path_atomic_undo() {
        let mut s = new_doc_session(128, 128);
        s.execute("timeline.create", json!({ "duration": 40, "fps": 24.0 })).unwrap();
        let id = active_layer_id(&s);

        // Seed PosX-only keyframes at F0 and F10 so we also test diagonal shiftPositionPath creating PosY keys.
        s.execute("animation.motion.setKey", json!({ "layer": id.0, "frame": 0, "channel": "posX", "value": 0.0 })).unwrap();
        s.execute("animation.motion.setKey", json!({ "layer": id.0, "frame": 10, "channel": "posX", "value": 100.0 })).unwrap();

        assert_spatial_path_commands_and_move_remap(&mut s, id);
        assert_spatial_path_undo_and_hostile(&mut s, id);
    }
}
