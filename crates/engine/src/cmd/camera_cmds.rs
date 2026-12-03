//! 2D animation camera rig, cut track, shake, motion blur, and HUD layer pinning commands.

use photocraft_doc::LabelColor;
use photocraft_doc::camera::{
    CameraAspectPreset, CameraId, CameraInterp, CameraKey, CameraMotionBlur, CameraPose, CameraRig, CameraTrack, HandheldPreset, ImpactShake,
    MAX_BEZIER_Y, MAX_CAMERA_OFFSET, MAX_CAMERA_ROTATION, MAX_CAMERA_ZOOM, MAX_CAMERAS, MAX_IMPACT_SHAKES, MAX_MOTION_BLUR_SAMPLES, MAX_SHUTTER_ANGLE,
    MIN_CAMERA_ZOOM, MIN_MOTION_BLUR_SAMPLES,
};
use serde_json::{Value, json};

use crate::commands::CommandSpec;
use crate::{EngineError, Result, Session};

const MAX_REPORTED_KEYS: usize = 2_000;

/// Session-scoped per-channel locks blocking gizmo, numeric, paste, and auto-key edits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct CameraChannelLocks {
    pub x: bool,
    pub y: bool,
    pub zoom: bool,
    pub rotation: bool,
}

impl CameraChannelLocks {
    pub fn any(self) -> bool {
        self.x || self.y || self.zoom || self.rotation
    }
}

fn resolve_target_doc_cam(s: &Session, cam_id: Option<CameraId>) -> Option<(photocraft_doc::DocId, CameraId)> {
    let st = s.active()?;
    let id = cam_id.or_else(|| st.doc.active_camera().map(|c| c.id)).unwrap_or_default();
    Some((st.doc.id, id))
}

fn bad(cmd: &str, msg: impl Into<String>) -> EngineError {
    EngineError::BadParams { cmd: cmd.into(), msg: msg.into() }
}

fn has_timeline(s: &Session) -> std::result::Result<(), String> {
    let Some(st) = s.active() else {
        return Err("no document".into());
    };
    if st.doc.timeline.is_none() {
        return Err("no timeline (create one first)".into());
    }
    Ok(())
}

fn has_layer_target(s: &Session) -> std::result::Result<(), String> {
    let st = s.active().ok_or("no document open")?;
    if st.selected_layers().is_empty() {
        Err("no layer selected".into())
    } else {
        Ok(())
    }
}

fn object_param(cmd: &str, p: &Value) -> Result<()> {
    match p {
        Value::Object(_) | Value::Null => Ok(()),
        _ => Err(bad(cmd, "expected a JSON object")),
    }
}

fn req_object<'a>(cmd: &str, p: &'a Value) -> Result<&'a serde_json::Map<String, Value>> {
    p.as_object().ok_or_else(|| bad(cmd, "expected a JSON object"))
}

fn frame_param(cmd: &str, p: &Value, key: &str, duration: usize, default_frame: usize) -> Result<usize> {
    let Some(v) = p.get(key).filter(|v| !v.is_null()) else {
        return Ok(default_frame.min(duration.saturating_sub(1)));
    };
    v.as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .filter(|n| *n < duration && *n <= crate::timeline_cmds::MAX_DURATION)
        .ok_or_else(|| bad(cmd, format!("`{key}` must be an integer in 0..{}, got {v}", duration.max(1))))
}

fn req_u32_frame(cmd: &str, p: &Value, key: &str, duration: usize) -> Result<u32> {
    let Some(v) = p.get(key) else {
        return Err(bad(cmd, format!("missing `{key}`")));
    };
    v.as_u64()
        .and_then(|n| u32::try_from(n).ok())
        .filter(|n| (*n as usize) < duration && (*n as usize) <= crate::timeline_cmds::MAX_DURATION)
        .ok_or_else(|| bad(cmd, format!("`{key}` must be an integer in 0..{}, got {v}", duration.max(1))))
}

fn opt_f32(cmd: &str, p: &Value, key: &str, min: f32, max: f32) -> Result<Option<f32>> {
    let Some(v) = p.get(key).filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let n = v
        .as_f64()
        .filter(|x| x.is_finite())
        .map(|x| x as f32)
        .filter(|x| x.is_finite() && (min..=max).contains(x))
        .ok_or_else(|| bad(cmd, format!("`{key}` must be a finite number in {min}..={max}, got {v}")))?;
    Ok(Some(n))
}

fn opt_bool(cmd: &str, p: &Value, key: &str) -> Result<Option<bool>> {
    match p.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(v) => Err(bad(cmd, format!("`{key}` must be a boolean, got {v}"))),
    }
}

fn opt_camera_id(cmd: &str, p: &Value) -> Result<Option<CameraId>> {
    let Some(v) = p.get("cameraId").filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let id = v.as_u64().filter(|n| *n > 0).ok_or_else(|| bad(cmd, format!("`cameraId` must be a positive integer, got {v}")))?;
    Ok(Some(CameraId(id)))
}

fn parse_cp(cmd: &str, v: &Value, label: &str) -> Result<[f32; 2]> {
    let arr = v.as_array().filter(|a| a.len() == 2).ok_or_else(|| bad(cmd, format!("`{label}` must be [x, y]")))?;
    let x = arr[0]
        .as_f64()
        .filter(|n| n.is_finite() && (0.0..=1.0).contains(n))
        .ok_or_else(|| bad(cmd, format!("`{label}[0]` must be in 0.0..=1.0")))? as f32;
    let y = arr[1]
        .as_f64()
        .filter(|n| n.is_finite() && (-f64::from(MAX_BEZIER_Y)..=f64::from(MAX_BEZIER_Y)).contains(n))
        .ok_or_else(|| bad(cmd, format!("`{label}[1]` must be in -{MAX_BEZIER_Y}..={MAX_BEZIER_Y}")))? as f32;
    Ok([x, y])
}

fn parse_interp_value(cmd: &str, v: &Value, root: Option<&Value>) -> Result<CameraInterp> {
    if let Some(raw) = v.as_str() {
        return match raw {
            "hold" => Ok(CameraInterp::Hold),
            "linear" => Ok(CameraInterp::Linear),
            "easeIn" | "ease_in" => Ok(CameraInterp::EaseIn),
            "easeOut" | "ease_out" => Ok(CameraInterp::EaseOut),
            "easeInOut" | "ease_in_out" => Ok(CameraInterp::EaseInOut),
            "bezier" => {
                let cp1 = root.and_then(|r| r.get("cp1")).map(|c| parse_cp(cmd, c, "cp1")).transpose()?.unwrap_or([0.25, 0.1]);
                let cp2 = root.and_then(|r| r.get("cp2")).map(|c| parse_cp(cmd, c, "cp2")).transpose()?.unwrap_or([0.25, 1.0]);
                Ok(CameraInterp::Bezier { cp1, cp2 }.sanitized())
            }
            _ => Err(bad(cmd, format!("unknown camera interpolation `{raw}`"))),
        };
    }
    if let Some(obj) = v.as_object() {
        if let Some(b) = obj.get("bezier") {
            let cp1 = b.get("cp1").ok_or_else(|| bad(cmd, "bezier.cp1 required")).and_then(|c| parse_cp(cmd, c, "bezier.cp1"))?;
            let cp2 = b.get("cp2").ok_or_else(|| bad(cmd, "bezier.cp2 required")).and_then(|c| parse_cp(cmd, c, "bezier.cp2"))?;
            return Ok(CameraInterp::Bezier { cp1, cp2 }.sanitized());
        }
        if let Some(cp1_v) = obj.get("cp1")
            && let Some(cp2_v) = obj.get("cp2")
        {
            let cp1 = parse_cp(cmd, cp1_v, "cp1")?;
            let cp2 = parse_cp(cmd, cp2_v, "cp2")?;
            return Ok(CameraInterp::Bezier { cp1, cp2 }.sanitized());
        }
    }
    Err(bad(cmd, "`interp` must be \"hold\", \"linear\", \"easeIn\", \"easeOut\", \"easeInOut\", or \"bezier\""))
}

fn opt_interp(cmd: &str, p: &Value, key: &str, allow_root_cp: bool) -> Result<Option<CameraInterp>> {
    let Some(v) = p.get(key).filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    parse_interp_value(cmd, v, if allow_root_cp { Some(p) } else { None }).map(Some)
}

fn interp_json(i: CameraInterp) -> Value {
    match i {
        CameraInterp::Hold => json!("hold"),
        CameraInterp::Linear => json!("linear"),
        CameraInterp::EaseIn => json!("easeIn"),
        CameraInterp::EaseOut => json!("easeOut"),
        CameraInterp::EaseInOut => json!("easeInOut"),
        CameraInterp::Bezier { cp1, cp2 } => json!({ "bezier": { "cp1": cp1, "cp2": cp2 } }),
    }
}

fn parse_aspect_preset(cmd: &str, v: &Value) -> Result<CameraAspectPreset> {
    if let Some(s) = v.as_str() {
        return match s {
            "matchCanvas" | "match_canvas" => Ok(CameraAspectPreset::MatchCanvas),
            "16:9" | "widescreen16x9" => Ok(CameraAspectPreset::Widescreen16x9),
            "2.39:1" | "cinema239" => Ok(CameraAspectPreset::Cinema239),
            "4:3" | "classic4x3" => Ok(CameraAspectPreset::Classic4x3),
            "1:1" | "square1x1" => Ok(CameraAspectPreset::Square1x1),
            "9:16" | "vertical9x16" => Ok(CameraAspectPreset::Vertical9x16),
            _ => Err(bad(cmd, format!("unknown `aspectPreset` `{s}`"))),
        };
    }
    if let Some(obj) = v.as_object() {
        let src = obj.get("custom").and_then(Value::as_object).unwrap_or(obj);
        let w = src
            .get("width")
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
            .filter(|n| (1..=32_768).contains(n))
            .ok_or_else(|| bad(cmd, "custom `width` must be 1..=32768"))?;
        let h = src
            .get("height")
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
            .filter(|n| (1..=32_768).contains(n))
            .ok_or_else(|| bad(cmd, "custom `height` must be 1..=32768"))?;
        return Ok(CameraAspectPreset::Custom { width: w, height: h });
    }
    Err(bad(cmd, "`aspectPreset` must be a preset string or {width, height}"))
}

fn ensure_rig(doc: &mut photocraft_doc::Document) -> &mut CameraRig {
    if doc.cameras.is_none() {
        if let Some(legacy) = doc.timeline.as_ref().and_then(|t| t.camera.as_ref()).cloned() {
            let mut rig = CameraRig::from_single(legacy);
            rig.normalize();
            doc.cameras = Some(rig);
        } else {
            let mut rig = CameraRig::default();
            rig.add_camera(None, CameraAspectPreset::MatchCanvas);
            doc.cameras = Some(rig);
        }
    }
    let rig = doc.cameras.get_or_insert_with(CameraRig::default);
    if rig.tracks.is_empty() {
        rig.add_camera(None, CameraAspectPreset::MatchCanvas);
    }
    rig
}

fn target_camera_mut<'a>(doc: &'a mut photocraft_doc::Document, cmd: &str, id_opt: Option<CameraId>) -> Result<&'a mut CameraTrack> {
    let rig = ensure_rig(doc);
    match id_opt {
        Some(id) => rig.camera_mut(id).ok_or_else(|| bad(cmd, format!("no camera with id {}", id.0))),
        None => rig.active_camera_mut().ok_or_else(|| bad(cmd, "no active camera")),
    }
}

fn pose_json(p: CameraPose) -> Value {
    json!({ "x": p.x, "y": p.y, "zoom": p.zoom, "rotation": p.rotation })
}

fn key_json(k: &CameraKey) -> Value {
    let mut obj = serde_json::Map::new();
    obj.insert("frame".into(), json!(k.frame));
    obj.insert("x".into(), json!(k.x));
    obj.insert("y".into(), json!(k.y));
    obj.insert("zoom".into(), json!(k.zoom));
    obj.insert("rotation".into(), json!(k.rotation));
    obj.insert("interp".into(), interp_json(k.interp));
    if let Some(ix) = k.interp_x {
        obj.insert("interpX".into(), interp_json(ix));
    }
    if let Some(iy) = k.interp_y {
        obj.insert("interpY".into(), interp_json(iy));
    }
    if let Some(iz) = k.interp_zoom {
        obj.insert("interpZoom".into(), interp_json(iz));
    }
    if let Some(ir) = k.interp_rot {
        obj.insert("interpRot".into(), interp_json(ir));
    }
    Value::Object(obj)
}

fn enable_camera(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.enable";
    object_param(cmd, p)?;
    let requested = opt_bool(cmd, p, "enabled")?;
    let cam_id = opt_camera_id(cmd, p)?;

    s.edit("Toggle 2D Camera Track", move |doc, _| {
        let had_camera = doc.cameras.as_ref().is_some_and(|r| !r.tracks.is_empty()) || doc.timeline.as_ref().is_some_and(|t| t.camera.is_some());
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, cmd, cam_id)?;
        if !had_camera {
            track.enabled = requested.unwrap_or(true);
            if track.keys.is_empty() {
                track.set_key(CameraKey { frame: 0, ..CameraKey::default() });
            }
        } else {
            track.enabled = requested.unwrap_or(!track.enabled);
        }
        let enabled = track.enabled;
        let key_count = track.keys.len();
        let id = track.id.0;
        doc.sync_legacy_timeline_camera();
        Ok(json!({ "cameraId": id, "enabled": enabled, "keyCount": key_count }))
    })
}

fn set_key(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.setKey";
    object_param(cmd, p)?;
    let (duration, cur_playhead, fps) = {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        let tl = st.doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        (tl.duration.max(1), tl.current, tl.fps)
    };
    let frame = frame_param(cmd, p, "frame", duration, cur_playhead)?;
    let cam_id = opt_camera_id(cmd, p)?;
    let x_opt = opt_f32(cmd, p, "x", -MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET)?;
    let y_opt = opt_f32(cmd, p, "y", -MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET)?;
    let zoom_opt = opt_f32(cmd, p, "zoom", MIN_CAMERA_ZOOM, MAX_CAMERA_ZOOM)?;
    let rot_opt = opt_f32(cmd, p, "rotation", -MAX_CAMERA_ROTATION, MAX_CAMERA_ROTATION)?;
    let interp_opt = opt_interp(cmd, p, "interp", true)?;
    let ix_opt = opt_interp(cmd, p, "interpX", false)?;
    let iy_opt = opt_interp(cmd, p, "interpY", false)?;
    let iz_opt = opt_interp(cmd, p, "interpZoom", false)?;
    let ir_opt = opt_interp(cmd, p, "interpRot", false)?;
    let locks = resolve_target_doc_cam(s, cam_id).map_or(CameraChannelLocks::default(), |(doc_id, cid)| s.camera_channel_locks(doc_id, cid));

    s.edit("Set Camera Keyframe", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, cmd, cam_id)?;
        if track.locked {
            return Err(bad(cmd, format!("camera `{}` is locked", track.name)));
        }
        // Always read base pose (never bake shake into keyframes).
        let cur_pose = track.eval_base_at(frame, fps);
        let existing = track.key_at(frame as u32).cloned();
        let mut key = CameraKey {
            frame: frame as u32,
            x: if locks.x { cur_pose.x } else { x_opt.unwrap_or(cur_pose.x) },
            y: if locks.y { cur_pose.y } else { y_opt.unwrap_or(cur_pose.y) },
            zoom: if locks.zoom { cur_pose.zoom } else { zoom_opt.unwrap_or(cur_pose.zoom) },
            rotation: if locks.rotation { cur_pose.rotation } else { rot_opt.unwrap_or(cur_pose.rotation) },
            interp: interp_opt.unwrap_or_else(|| existing.as_ref().map_or(CameraInterp::Linear, |k| k.interp)),
            interp_x: ix_opt.or_else(|| existing.as_ref().and_then(|k| k.interp_x)),
            interp_y: iy_opt.or_else(|| existing.as_ref().and_then(|k| k.interp_y)),
            interp_zoom: iz_opt.or_else(|| existing.as_ref().and_then(|k| k.interp_zoom)),
            interp_rot: ir_opt.or_else(|| existing.as_ref().and_then(|k| k.interp_rot)),
        };
        key.sanitize();
        track.set_key(key.clone());
        let key_count = track.keys.len();
        let id = track.id.0;
        doc.sync_legacy_timeline_camera();
        Ok(json!({
            "cameraId": id,
            "frame": key.frame,
            "x": key.x,
            "y": key.y,
            "zoom": key.zoom,
            "rotation": key.rotation,
            "interp": interp_json(key.interp),
            "keyCount": key_count,
        }))
    })
}

fn delete_key(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.deleteKey";
    object_param(cmd, p)?;
    let (duration, cur_playhead) = {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        let tl = st.doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        (tl.duration.max(1), tl.current)
    };
    let frame = frame_param(cmd, p, "frame", duration, cur_playhead)?;
    let cam_id = opt_camera_id(cmd, p)?;
    s.edit("Delete Camera Keyframe", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        if doc.cameras.is_none() && doc.timeline.as_ref().and_then(|t| t.camera.as_ref()).is_none() {
            return Ok(json!({ "frame": frame, "deleted": false, "keyCount": 0 }));
        }
        let track = target_camera_mut(doc, cmd, cam_id)?;
        if track.locked {
            return Err(bad(cmd, format!("camera `{}` is locked", track.name)));
        }
        let deleted = track.delete_key(frame as u32);
        let key_count = track.keys.len();
        doc.sync_legacy_timeline_camera();
        Ok(json!({ "frame": frame, "deleted": deleted, "keyCount": key_count }))
    })
}

fn remove_camera(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.remove";
    object_param(cmd, p)?;
    let cam_id = opt_camera_id(cmd, p)?;
    s.edit("Remove 2D Camera Track", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let removed = if let Some(rig) = &mut doc.cameras {
            let target = cam_id.or(rig.active_camera_id).or_else(|| rig.tracks.first().map(|t| t.id));
            let ok = target.is_some_and(|id| rig.remove_camera(id));
            if rig.tracks.is_empty() {
                doc.cameras = None;
                if let Some(tl) = &mut doc.timeline {
                    tl.camera = None;
                }
            } else {
                doc.sync_legacy_timeline_camera();
            }
            ok
        } else if let Some(tl) = &mut doc.timeline {
            tl.camera.take().is_some()
        } else {
            false
        };
        Ok(json!({ "removed": removed }))
    })
}

fn camera_info(s: &Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.info";
    object_param(cmd, p)?;
    let st = s.active().ok_or(EngineError::NoDocument)?;
    let tl = st.doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
    let frame = frame_param(cmd, p, "frame", tl.duration.max(1), tl.current)?;
    let cam_id = opt_camera_id(cmd, p)?;

    let track = match (cam_id, &st.doc.cameras) {
        (Some(id), Some(rig)) => rig.camera(id),
        (Some(_), None) => None,
        (None, _) => st.doc.active_camera_at(frame),
    };
    let Some(track) = track else {
        return Ok(json!({
            "present": false,
            "enabled": false,
            "frame": frame,
            "pose": pose_json(CameraPose::default()),
            "finalPose": pose_json(CameraPose::default()),
            "hasKey": false,
            "keyCount": 0,
            "keys": [],
            "cameras": [],
            "cuts": [],
        }));
    };
    let base_pose = track.eval_base_at(frame, tl.fps);
    let final_pose = track.eval_final_at(frame, tl.fps);
    let channel_locks = s.camera_channel_locks(st.doc.id, track.id);
    let keys: Vec<Value> = track.keys.iter().take(MAX_REPORTED_KEYS).map(key_json).collect();
    let cameras: Vec<Value> = st
        .doc
        .cameras
        .as_ref()
        .map(|rig| {
            rig.tracks
                .iter()
                .map(|c| json!({ "id": c.id.0, "name": c.name, "enabled": c.enabled, "locked": c.locked, "keyCount": c.keys.len() }))
                .collect()
        })
        .unwrap_or_default();
    let cuts: Vec<Value> = st
        .doc
        .cameras
        .as_ref()
        .map(|rig| rig.cuts.cuts.iter().map(|c| json!({ "frame": c.frame, "cameraId": c.camera_id.0 })).collect())
        .unwrap_or_default();

    Ok(json!({
        "present": true,
        "cameraId": track.id.0,
        "name": track.name,
        "enabled": track.enabled,
        "locked": track.locked,
        "channelLocks": channel_locks,
        "color": track.color.id(),
        "aspectPreset": track.aspect_preset,
        "safeGuides": track.safe_guides,
        "handheld": track.handheld,
        "impactShakes": track.impact_shakes,
        "motionBlur": track.motion_blur,
        "frame": frame,
        "pose": pose_json(base_pose),
        "finalPose": pose_json(final_pose),
        "hasKey": track.key_at(frame as u32).is_some(),
        "keyCount": track.keys.len(),
        "keys": keys,
        "truncated": track.keys.len() > MAX_REPORTED_KEYS,
        "activeCameraId": st.doc.cameras.as_ref().and_then(|r| r.active_camera_id.map(|id| id.0)),
        "cameras": cameras,
        "cuts": cuts,
    }))
}

fn add_camera(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.add";
    object_param(cmd, p)?;
    let name = match p.get("name") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return Err(bad(cmd, "`name` cannot be empty"));
            }
            Some(trimmed.to_string())
        }
        Some(v) => return Err(bad(cmd, format!("`name` must be a string, got {v}"))),
    };
    let preset = match p.get("aspectPreset").filter(|v| !v.is_null()) {
        Some(v) => parse_aspect_preset(cmd, v)?,
        None => CameraAspectPreset::MatchCanvas,
    };
    let select = opt_bool(cmd, p, "select")?.unwrap_or(true);

    s.edit("Add 2D Camera", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let rig = ensure_rig(doc);
        if rig.tracks.len() >= MAX_CAMERAS {
            return Err(bad(cmd, format!("maximum {MAX_CAMERAS} cameras reached")));
        }
        let Some(track) = rig.add_camera(name.as_deref(), preset) else {
            return Err(bad(cmd, format!("maximum {MAX_CAMERAS} cameras reached")));
        };
        track.set_key(CameraKey { frame: 0, ..CameraKey::default() });
        let id = track.id;
        let out_name = track.name.clone();
        if select {
            rig.active_camera_id = Some(id);
        }
        let is_active = rig.active_camera_id == Some(id);
        doc.sync_legacy_timeline_camera();
        Ok(json!({ "cameraId": id.0, "name": out_name, "active": is_active }))
    })
}

fn rename_camera(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.rename";
    let obj = req_object(cmd, p)?;
    let name = obj
        .get("name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|n| !n.is_empty() && n.len() <= 128)
        .ok_or_else(|| bad(cmd, "`name` must be a non-empty string (<= 128 chars)"))?
        .to_string();
    let cam_id = opt_camera_id(cmd, p)?;
    s.edit("Rename 2D Camera", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, cmd, cam_id)?;
        track.name.clone_from(&name);
        let id = track.id.0;
        doc.sync_legacy_timeline_camera();
        Ok(json!({ "cameraId": id, "name": name }))
    })
}

fn select_camera(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.select";
    req_object(cmd, p)?;
    let id = opt_camera_id(cmd, p)?.ok_or_else(|| bad(cmd, "missing `cameraId`"))?;
    s.edit("Select Active 2D Camera", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let rig = ensure_rig(doc);
        if rig.camera(id).is_none() {
            return Err(bad(cmd, format!("no camera with id {}", id.0)));
        }
        rig.active_camera_id = Some(id);
        doc.sync_legacy_timeline_camera();
        Ok(json!({ "activeCameraId": id.0 }))
    })
}

fn apply_safe_guides_patch(cmd: &str, guides: &mut photocraft_doc::camera::CameraSafeGuides, v: &Value) -> Result<()> {
    let obj = v.as_object().ok_or_else(|| bad(cmd, "`safeGuides` must be an object"))?;
    if let Some(b) = opt_bool(cmd, v, "actionSafe")? {
        guides.action_safe = b;
    }
    if let Some(b) = opt_bool(cmd, v, "titleSafe")? {
        guides.title_safe = b;
    }
    if let Some(b) = opt_bool(cmd, v, "ruleOfThirds")? {
        guides.rule_of_thirds = b;
    }
    if let Some(b) = opt_bool(cmd, v, "centerCross")? {
        guides.center_cross = b;
    }
    if let Some(op) = obj.get("matteOpacity").filter(|x| !x.is_null()) {
        let m = op
            .as_u64()
            .and_then(|n| u8::try_from(n).ok())
            .filter(|n| *n <= 100)
            .ok_or_else(|| bad(cmd, "`matteOpacity` must be 0..=100"))?;
        guides.matte_opacity = m;
    }
    guides.sanitize();
    Ok(())
}

fn set_camera_settings(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.setSettings";
    req_object(cmd, p)?;
    let cam_id = opt_camera_id(cmd, p)?;
    let enabled = opt_bool(cmd, p, "enabled")?;
    let locked = opt_bool(cmd, p, "locked")?;
    let color = match p.get("color").filter(|v| !v.is_null()) {
        Some(v) => Some(
            v.as_str()
                .and_then(LabelColor::from_id)
                .ok_or_else(|| bad(cmd, "`color` must be a valid LabelColor id"))?,
        ),
        None => None,
    };
    let preset = match p.get("aspectPreset").filter(|v| !v.is_null()) {
        Some(v) => Some(parse_aspect_preset(cmd, v)?),
        None => None,
    };
    let guides_val = p.get("safeGuides").filter(|v| !v.is_null()).cloned();
    if let Some(gv) = &guides_val {
        let mut probe = photocraft_doc::camera::CameraSafeGuides::default();
        apply_safe_guides_patch(cmd, &mut probe, gv)?;
    }

    s.edit("Update Camera Settings", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, cmd, cam_id)?;
        if let Some(b) = enabled {
            track.enabled = b;
        }
        if let Some(b) = locked {
            track.locked = b;
        }
        if let Some(c) = color {
            track.color = c;
        }
        if let Some(ap) = preset {
            track.aspect_preset = ap;
        }
        if let Some(gv) = &guides_val {
            apply_safe_guides_patch(cmd, &mut track.safe_guides, gv)?;
        }
        let id = track.id.0;
        let out_enabled = track.enabled;
        let out_locked = track.locked;
        doc.sync_legacy_timeline_camera();
        Ok(json!({ "cameraId": id, "enabled": out_enabled, "locked": out_locked }))
    })
}

fn add_cut(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.cut.add";
    req_object(cmd, p)?;
    let (duration, cur_playhead) = {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        let tl = st.doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        (tl.duration.max(1), tl.current)
    };
    let frame = frame_param(cmd, p, "frame", duration, cur_playhead)?;
    let camera_id = opt_camera_id(cmd, p)?.ok_or_else(|| bad(cmd, "missing `cameraId`"))?;

    s.edit("Add Camera Cut", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let rig = ensure_rig(doc);
        if rig.camera(camera_id).is_none() {
            return Err(bad(cmd, format!("no camera with id {}", camera_id.0)));
        }
        rig.cuts.add_cut(frame as u32, camera_id);
        let count = rig.cuts.cuts.len();
        Ok(json!({ "frame": frame, "cameraId": camera_id.0, "cutCount": count }))
    })
}

fn remove_cut(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.cut.remove";
    object_param(cmd, p)?;
    let (duration, cur_playhead) = {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        let tl = st.doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        (tl.duration.max(1), tl.current)
    };
    let frame = frame_param(cmd, p, "frame", duration, cur_playhead)?;

    s.edit("Remove Camera Cut", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let Some(rig) = &mut doc.cameras else {
            return Ok(json!({ "frame": frame, "removed": false, "cutCount": 0 }));
        };
        let removed = rig.cuts.remove_cut(frame as u32);
        let count = rig.cuts.cuts.len();
        Ok(json!({ "frame": frame, "removed": removed, "cutCount": count }))
    })
}

fn clear_cuts(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.cut.clear";
    object_param(cmd, p)?;
    s.edit("Clear Camera Cuts", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let cleared = doc.cameras.as_mut().map_or(0, |rig| {
            let n = rig.cuts.cuts.len();
            rig.cuts.cuts.clear();
            n
        });
        Ok(json!({ "cleared": cleared }))
    })
}

fn parse_handheld_preset(cmd: &str, v: &Value) -> Result<HandheldPreset> {
    let s = v.as_str().ok_or_else(|| bad(cmd, "`preset` must be a string"))?;
    match s {
        "subtle" => Ok(HandheldPreset::Subtle),
        "documentary" => Ok(HandheldPreset::Documentary),
        "action" => Ok(HandheldPreset::Action),
        "custom" => Ok(HandheldPreset::Custom),
        _ => Err(bad(cmd, format!("unknown handheld `preset` `{s}`"))),
    }
}

fn set_handheld_shake(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.shake.setHandheld";
    req_object(cmd, p)?;
    let cam_id = opt_camera_id(cmd, p)?;
    let enabled = opt_bool(cmd, p, "enabled")?;
    let preset = match p.get("preset").filter(|v| !v.is_null()) {
        Some(v) => Some(parse_handheld_preset(cmd, v)?),
        None => None,
    };
    let x_amp = opt_f32(cmd, p, "xAmp", 0.0, 2_000.0)?;
    let y_amp = opt_f32(cmd, p, "yAmp", 0.0, 2_000.0)?;
    let rot_amp = opt_f32(cmd, p, "rotAmp", 0.0, 90.0)?;
    let freq = opt_f32(cmd, p, "freq", 0.05, 60.0)?;
    let smoothing = opt_f32(cmd, p, "smoothing", 0.0, 1.0)?;
    let seed = match p.get("seed").filter(|v| !v.is_null()) {
        Some(v) => Some(v.as_u64().ok_or_else(|| bad(cmd, "`seed` must be an unsigned integer"))?),
        None => None,
    };

    s.edit("Configure Handheld Camera Shake", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, cmd, cam_id)?;
        if let Some(pr) = preset {
            track.handheld.preset = pr;
            if pr != HandheldPreset::Custom {
                let (xa, ya, ra, fr, sm) = pr.params();
                track.handheld.x_amp = xa;
                track.handheld.y_amp = ya;
                track.handheld.rot_amp = ra;
                track.handheld.freq = fr;
                track.handheld.smoothing = sm;
            }
        }
        if let Some(b) = enabled {
            track.handheld.enabled = b;
        }
        if let Some(v) = x_amp {
            track.handheld.x_amp = v;
        }
        if let Some(v) = y_amp {
            track.handheld.y_amp = v;
        }
        if let Some(v) = rot_amp {
            track.handheld.rot_amp = v;
        }
        if let Some(v) = freq {
            track.handheld.freq = v;
        }
        if let Some(v) = smoothing {
            track.handheld.smoothing = v;
        }
        if let Some(sd) = seed {
            track.handheld.seed = sd;
        }
        track.handheld.sanitize();
        let hh = track.handheld;
        doc.sync_legacy_timeline_camera();
        Ok(json!({ "handheld": hh }))
    })
}

fn add_impact_shake(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.shake.addImpact";
    object_param(cmd, p)?;
    let (duration, cur_playhead) = {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        let tl = st.doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        (tl.duration.max(1), tl.current)
    };
    let cam_id = opt_camera_id(cmd, p)?;
    let start_frame = frame_param(cmd, p, "startFrame", duration, cur_playhead)? as u32;
    let duration_frames = match p.get("durationFrames").filter(|v| !v.is_null()) {
        Some(v) => v
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .filter(|n| (1..=10_000).contains(n))
            .ok_or_else(|| bad(cmd, "`durationFrames` must be 1..=10000"))?,
        None => 8,
    };
    let intensity = opt_f32(cmd, p, "intensity", 0.0, 5_000.0)?.unwrap_or(16.0);
    let decay = opt_f32(cmd, p, "decay", 0.0, 20.0)?.unwrap_or(3.5);
    let seed = match p.get("seed").filter(|v| !v.is_null()) {
        Some(v) => v.as_u64().ok_or_else(|| bad(cmd, "`seed` must be an unsigned integer"))?,
        None => 7,
    };

    s.edit("Add Impact Camera Shake", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, cmd, cam_id)?;
        if track.impact_shakes.len() >= MAX_IMPACT_SHAKES {
            return Err(bad(cmd, format!("maximum {MAX_IMPACT_SHAKES} impact shakes reached")));
        }
        let next_id = track.impact_shakes.iter().map(|i| i.id).max().unwrap_or(0).saturating_add(1);
        let mut imp = ImpactShake { id: next_id, start_frame, duration_frames, intensity, decay, seed };
        imp.sanitize();
        track.impact_shakes.push(imp);
        let count = track.impact_shakes.len();
        doc.sync_legacy_timeline_camera();
        Ok(json!({ "impact": imp, "impactCount": count }))
    })
}

fn remove_impact_shake(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.shake.removeImpact";
    let obj = req_object(cmd, p)?;
    let cam_id = opt_camera_id(cmd, p)?;
    let id = obj.get("id").and_then(Value::as_u64).filter(|n| *n > 0).ok_or_else(|| bad(cmd, "`id` must be a positive integer"))?;
    s.edit("Remove Impact Camera Shake", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, cmd, cam_id)?;
        let before = track.impact_shakes.len();
        track.impact_shakes.retain(|i| i.id != id);
        let removed = track.impact_shakes.len() != before;
        let count = track.impact_shakes.len();
        doc.sync_legacy_timeline_camera();
        Ok(json!({ "id": id, "removed": removed, "impactCount": count }))
    })
}

fn set_motion_blur(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.setMotionBlur";
    req_object(cmd, p)?;
    let cam_id = opt_camera_id(cmd, p)?;
    let enabled = opt_bool(cmd, p, "enabled")?;
    let samples = match p.get("samples").filter(|v| !v.is_null()) {
        Some(v) => Some(
            v.as_u64()
                .and_then(|n| u8::try_from(n).ok())
                .filter(|n| (MIN_MOTION_BLUR_SAMPLES..=MAX_MOTION_BLUR_SAMPLES).contains(n))
                .ok_or_else(|| bad(cmd, format!("`samples` must be {MIN_MOTION_BLUR_SAMPLES}..={MAX_MOTION_BLUR_SAMPLES}")))?,
        ),
        None => None,
    };
    let shutter_angle = opt_f32(cmd, p, "shutterAngle", 0.0, MAX_SHUTTER_ANGLE)?;

    s.edit("Configure Camera Motion Blur", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, cmd, cam_id)?;
        let mut mb: CameraMotionBlur = track.motion_blur;
        if let Some(b) = enabled {
            mb.enabled = b;
        }
        if let Some(sm) = samples {
            mb.samples = sm;
        }
        if let Some(sa) = shutter_angle {
            mb.shutter_angle = sa;
        }
        mb.sanitize();
        track.motion_blur = mb;
        doc.sync_legacy_timeline_camera();
        Ok(json!({ "motionBlur": mb }))
    })
}

fn reverse_keys(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.reverseKeys";
    req_object(cmd, p)?;
    let duration = s.active().and_then(|st| st.doc.timeline.as_ref()).map_or(0, |t| t.duration.max(1));
    if duration == 0 {
        return Err(bad(cmd, "no timeline (create one first)"));
    }
    let cam_id = opt_camera_id(cmd, p)?;
    let start_f = req_u32_frame(cmd, p, "startFrame", duration)?;
    let end_f = req_u32_frame(cmd, p, "endFrame", duration)?;
    if end_f <= start_f {
        return Err(bad(cmd, "`endFrame` must be greater than `startFrame`"));
    }

    s.edit("Reverse Camera Keyframes", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, cmd, cam_id)?;
        if track.locked {
            return Err(bad(cmd, format!("camera `{}` is locked", track.name)));
        }
        let reversed = track.reverse_range(start_f, end_f);
        let key_count = track.keys.len();
        doc.sync_legacy_timeline_camera();
        Ok(json!({ "reversed": reversed, "keyCount": key_count }))
    })
}

fn stretch_keys(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.stretchKeys";
    let obj = req_object(cmd, p)?;
    let duration = s.active().and_then(|st| st.doc.timeline.as_ref()).map_or(0, |t| t.duration.max(1));
    if duration == 0 {
        return Err(bad(cmd, "no timeline (create one first)"));
    }
    let cam_id = opt_camera_id(cmd, p)?;
    let start_f = req_u32_frame(cmd, p, "startFrame", duration)?;
    let end_f = req_u32_frame(cmd, p, "endFrame", duration)?;
    if end_f <= start_f {
        return Err(bad(cmd, "`endFrame` must be greater than `startFrame`"));
    }
    let factor = obj
        .get("factor")
        .and_then(Value::as_f64)
        .filter(|f| f.is_finite() && (0.05..=20.0).contains(f))
        .ok_or_else(|| bad(cmd, "`factor` must be a finite number in 0.05..=20.0"))?;
    let max_frame = (duration - 1) as u32;

    s.edit("Stretch Camera Keyframes", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, cmd, cam_id)?;
        if track.locked {
            return Err(bad(cmd, format!("camera `{}` is locked", track.name)));
        }
        let stretched = track.stretch_range(start_f, end_f, factor, max_frame);
        let key_count = track.keys.len();
        doc.sync_legacy_timeline_camera();
        Ok(json!({ "stretched": stretched, "keyCount": key_count }))
    })
}

fn copy_keys(s: &Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.copyKeys";
    req_object(cmd, p)?;
    let st = s.active().ok_or(EngineError::NoDocument)?;
    let tl = st.doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
    let duration = tl.duration.max(1);
    let cam_id = opt_camera_id(cmd, p)?;
    let start_f = req_u32_frame(cmd, p, "startFrame", duration)?;
    let end_f = req_u32_frame(cmd, p, "endFrame", duration)?;
    if end_f < start_f {
        return Err(bad(cmd, "`endFrame` must be >= `startFrame`"));
    }
    let track = match (cam_id, &st.doc.cameras) {
        (Some(id), Some(rig)) => rig.camera(id),
        (Some(_), None) => None,
        (None, _) => st.doc.active_camera(),
    };
    let copied: Vec<Value> = track.map(|t| t.copy_range(start_f, end_f).iter().map(key_json).collect()).unwrap_or_default();
    Ok(json!({ "count": copied.len(), "keys": copied }))
}

fn parse_key_object(cmd: &str, v: &Value, max_rel_frame: u32) -> Result<CameraKey> {
    req_object(cmd, v)?;
    let rel_frame = v
        .get("frame")
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok())
        .filter(|n| *n <= max_rel_frame)
        .ok_or_else(|| bad(cmd, format!("key `frame` must be 0..={max_rel_frame}")))?;
    let x = opt_f32(cmd, v, "x", -MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET)?.unwrap_or(0.0);
    let y = opt_f32(cmd, v, "y", -MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET)?.unwrap_or(0.0);
    let zoom = opt_f32(cmd, v, "zoom", MIN_CAMERA_ZOOM, MAX_CAMERA_ZOOM)?.unwrap_or(1.0);
    let rotation = opt_f32(cmd, v, "rotation", -MAX_CAMERA_ROTATION, MAX_CAMERA_ROTATION)?.unwrap_or(0.0);
    let interp = opt_interp(cmd, v, "interp", true)?.unwrap_or(CameraInterp::Linear);
    let interp_x = opt_interp(cmd, v, "interpX", false)?;
    let interp_y = opt_interp(cmd, v, "interpY", false)?;
    let interp_zoom = opt_interp(cmd, v, "interpZoom", false)?;
    let interp_rot = opt_interp(cmd, v, "interpRot", false)?;
    let mut k = CameraKey { frame: rel_frame, x, y, zoom, rotation, interp, interp_x, interp_y, interp_zoom, interp_rot };
    k.sanitize();
    Ok(k)
}

fn paste_keys(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.pasteKeys";
    let obj = req_object(cmd, p)?;
    let (duration, cur_playhead, fps) = {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        let tl = st.doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        (tl.duration.max(1), tl.current, tl.fps)
    };
    let cam_id = opt_camera_id(cmd, p)?;
    let at_frame = frame_param(cmd, p, "atFrame", duration, cur_playhead)? as u32;
    let arr = obj.get("keys").and_then(Value::as_array).ok_or_else(|| bad(cmd, "`keys` must be a JSON array"))?;
    if arr.len() > MAX_REPORTED_KEYS {
        return Err(bad(cmd, format!("cannot paste more than {MAX_REPORTED_KEYS} keys at once")));
    }
    let max_frame = (duration - 1) as u32;
    let mut parsed = Vec::with_capacity(arr.len());
    for item in arr {
        parsed.push(parse_key_object(cmd, item, max_frame)?);
    }
    let locks = resolve_target_doc_cam(s, cam_id).map_or(CameraChannelLocks::default(), |(doc_id, cid)| s.camera_channel_locks(doc_id, cid));

    s.edit("Paste Camera Keyframes", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, cmd, cam_id)?;
        if track.locked {
            return Err(bad(cmd, format!("camera `{}` is locked", track.name)));
        }
        let effective_keys = if locks.any() {
            let before_track = track.clone();
            let mut filtered = Vec::with_capacity(parsed.len());
            for src in &parsed {
                let target = at_frame.saturating_add(src.frame);
                if target > max_frame {
                    continue;
                }
                let base = before_track.eval_base_at(target as usize, fps);
                let mut k = src.clone();
                if locks.x {
                    k.x = base.x;
                }
                if locks.y {
                    k.y = base.y;
                }
                if locks.zoom {
                    k.zoom = base.zoom;
                }
                if locks.rotation {
                    k.rotation = base.rotation;
                }
                filtered.push(k);
            }
            filtered
        } else {
            parsed.clone()
        };
        let pasted = track.paste_keys(at_frame, &effective_keys, max_frame);
        let key_count = track.keys.len();
        doc.sync_legacy_timeline_camera();
        Ok(json!({ "pasted": pasted, "keyCount": key_count }))
    })
}

fn set_locks(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.setLocks";
    req_object(cmd, p)?;
    let cam_id = opt_camera_id(cmd, p)?;
    let lock_x = opt_bool(cmd, p, "lockX")?;
    let lock_y = opt_bool(cmd, p, "lockY")?;
    let lock_zoom = opt_bool(cmd, p, "lockZoom")?;
    let lock_rot = opt_bool(cmd, p, "lockRot")?;
    {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        if st.doc.timeline.is_none() {
            return Err(bad(cmd, "no timeline (create one first)"));
        }
    }
    let (doc_id, resolved_cam_id) = resolve_target_doc_cam(s, cam_id).ok_or(EngineError::NoDocument)?;
    let mut locks = s.camera_channel_locks(doc_id, resolved_cam_id);
    if let Some(b) = lock_x {
        locks.x = b;
    }
    if let Some(b) = lock_y {
        locks.y = b;
    }
    if let Some(b) = lock_zoom {
        locks.zoom = b;
    }
    if let Some(b) = lock_rot {
        locks.rotation = b;
    }
    s.set_camera_channel_locks(doc_id, resolved_cam_id, locks);
    Ok(json!({ "cameraId": resolved_cam_id.0, "locks": locks }))
}

fn set_ignore_camera(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "layer.setIgnoreCamera";
    let obj = req_object(cmd, p)?;
    let ignore = obj.get("ignoreCamera").and_then(Value::as_bool).ok_or_else(|| bad(cmd, "`ignoreCamera` must be a boolean"))?;
    if p.get("layer") == Some(&Value::Null) {
        return Err(bad(cmd, "`layer` must name a layer when supplied"));
    }
    let st = s.active().ok_or(EngineError::NoDocument)?;
    let targets = match crate::commands::explicit_layer(s, p)? {
        Some(id) => vec![id],
        None => st.selected_layers(),
    };
    if targets.is_empty() {
        return Err(bad(cmd, "no layer selected"));
    }
    let mut paths = Vec::with_capacity(targets.len());
    for id in &targets {
        let path = st.doc.path_of(*id).ok_or(EngineError::NoLayer(*id))?;
        paths.push((*id, path));
    }
    s.edit("Toggle Pin Layer to Screen (Ignore Camera)", move |doc, _| {
        for (id, path) in &paths {
            doc.layer_at_mut(path).ok_or(EngineError::NoLayer(*id))?.ignore_camera = ignore;
        }
        Ok(json!({ "ignoreCamera": ignore, "count": paths.len() }))
    })
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        CommandSpec {
            id: "animation.camera.enable",
            label: "Enable 2D Camera",
            menu: &[],
            shortcut: None,
            params: r#"{enabled?:bool, cameraId?:u64} → {cameraId, enabled, keyCount}"#,
            enabled: has_timeline,
            journal: true,
            run: enable_camera,
        },
        CommandSpec {
            id: "animation.camera.setKey",
            label: "Set Camera Keyframe",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, frame?:current, x?:f32, y?:f32, zoom?:0.05..20, rotation?:-3600..3600, interp?, interpX?, interpY?, interpZoom?, interpRot?} → {cameraId, frame, x, y, zoom, rotation, interp, keyCount}"#,
            enabled: has_timeline,
            journal: true,
            run: set_key,
        },
        CommandSpec {
            id: "animation.camera.deleteKey",
            label: "Delete Camera Keyframe",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, frame?:current} → {frame, deleted, keyCount}"#,
            enabled: has_timeline,
            journal: true,
            run: delete_key,
        },
        CommandSpec {
            id: "animation.camera.remove",
            label: "Remove 2D Camera Track",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64} → {removed}"#,
            enabled: has_timeline,
            journal: true,
            run: remove_camera,
        },
        CommandSpec {
            id: "animation.camera.info",
            label: "2D Camera Info",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, frame?:current} → {present, enabled, frame, pose, finalPose, hasKey, keyCount, keys, cameras, cuts}"#,
            enabled: has_timeline,
            journal: false,
            run: |s, p| camera_info(s, p),
        },
        CommandSpec {
            id: "animation.camera.add",
            label: "Add 2D Camera",
            menu: &[],
            shortcut: None,
            params: r#"{name?:str, aspectPreset?:str|{width,height}, select?:bool} → {cameraId, name, active}"#,
            enabled: has_timeline,
            journal: true,
            run: add_camera,
        },
        CommandSpec {
            id: "animation.camera.rename",
            label: "Rename 2D Camera",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, name:str} → {cameraId, name}"#,
            enabled: has_timeline,
            journal: true,
            run: rename_camera,
        },
        CommandSpec {
            id: "animation.camera.select",
            label: "Select Active 2D Camera",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId:u64} → {activeCameraId}"#,
            enabled: has_timeline,
            journal: true,
            run: select_camera,
        },
        CommandSpec {
            id: "animation.camera.setSettings",
            label: "Set 2D Camera Settings",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, enabled?:bool, locked?:bool, color?:str, aspectPreset?, safeGuides?} → {cameraId, enabled, locked}"#,
            enabled: has_timeline,
            journal: true,
            run: set_camera_settings,
        },
        CommandSpec {
            id: "animation.camera.setLocks",
            label: "Set 2D Camera Channel Locks",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, lockX?:bool, lockY?:bool, lockZoom?:bool, lockRot?:bool} → {cameraId, locks}"#,
            enabled: has_timeline,
            journal: false,
            run: set_locks,
        },
        CommandSpec {
            id: "animation.camera.cut.add",
            label: "Add Camera Cut",
            menu: &[],
            shortcut: None,
            params: r#"{frame?:current, cameraId:u64} → {frame, cameraId, cutCount}"#,
            enabled: has_timeline,
            journal: true,
            run: add_cut,
        },
        CommandSpec {
            id: "animation.camera.cut.remove",
            label: "Remove Camera Cut",
            menu: &[],
            shortcut: None,
            params: r#"{frame?:current} → {frame, removed, cutCount}"#,
            enabled: has_timeline,
            journal: true,
            run: remove_cut,
        },
        CommandSpec {
            id: "animation.camera.cut.clear",
            label: "Clear Camera Cuts",
            menu: &[],
            shortcut: None,
            params: r#"{} → {cleared}"#,
            enabled: has_timeline,
            journal: true,
            run: clear_cuts,
        },
        CommandSpec {
            id: "animation.camera.shake.setHandheld",
            label: "Configure Handheld Camera Shake",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, enabled?:bool, preset?:str, xAmp?:f32, yAmp?:f32, rotAmp?:f32, freq?:f32, smoothing?:f32, seed?:u64} → {handheld}"#,
            enabled: has_timeline,
            journal: true,
            run: set_handheld_shake,
        },
        CommandSpec {
            id: "animation.camera.shake.addImpact",
            label: "Add Impact Camera Shake",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, startFrame?:current, durationFrames?:1..10000, intensity?:f32, decay?:f32, seed?:u64} → {impact, impactCount}"#,
            enabled: has_timeline,
            journal: true,
            run: add_impact_shake,
        },
        CommandSpec {
            id: "animation.camera.shake.removeImpact",
            label: "Remove Impact Camera Shake",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, id:u64} → {id, removed, impactCount}"#,
            enabled: has_timeline,
            journal: true,
            run: remove_impact_shake,
        },
        CommandSpec {
            id: "animation.camera.setMotionBlur",
            label: "Configure Camera Motion Blur",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, enabled?:bool, samples?:4..8, shutterAngle?:0..360} → {motionBlur}"#,
            enabled: has_timeline,
            journal: true,
            run: set_motion_blur,
        },
        CommandSpec {
            id: "animation.camera.reverseKeys",
            label: "Reverse Camera Keyframes",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, startFrame:u32, endFrame:u32} → {reversed, keyCount}"#,
            enabled: has_timeline,
            journal: true,
            run: reverse_keys,
        },
        CommandSpec {
            id: "animation.camera.stretchKeys",
            label: "Stretch Camera Keyframes",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, startFrame:u32, endFrame:u32, factor:0.05..20} → {stretched, keyCount}"#,
            enabled: has_timeline,
            journal: true,
            run: stretch_keys,
        },
        CommandSpec {
            id: "animation.camera.copyKeys",
            label: "Copy Camera Keyframes",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, startFrame:u32, endFrame:u32} → {count, keys}"#,
            enabled: has_timeline,
            journal: false,
            run: |s, p| copy_keys(s, p),
        },
        CommandSpec {
            id: "animation.camera.pasteKeys",
            label: "Paste Camera Keyframes",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, atFrame?:current, keys:[...]} → {pasted, keyCount}"#,
            enabled: has_timeline,
            journal: true,
            run: paste_keys,
        },
        CommandSpec {
            id: "layer.setIgnoreCamera",
            label: "Pin Layer to Screen (Ignore Camera)",
            menu: &[],
            shortcut: None,
            params: r#"{layer?:id, ignoreCamera:bool} → {ignoreCamera, count}"#,
            enabled: has_layer_target,
            journal: true,
            run: set_ignore_camera,
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn camera_enable_set_delete_remove_and_undo() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 64, "height": 48})).unwrap();
        s.execute("timeline.create", json!({"duration": 10, "fps": 24.0})).unwrap();

        let r = s.execute("animation.camera.enable", json!({"enabled": true})).unwrap();
        assert_eq!(r["enabled"], true);
        assert_eq!(r["keyCount"], 1);

        s.execute("animation.camera.setKey", json!({"frame": 4, "x": 20.0, "y": -10.0, "zoom": 2.0, "rotation": 15.0, "interp": "easeInOut"}))
            .unwrap();
        let info = s.execute("animation.camera.info", json!({"frame": 2})).unwrap();
        assert_eq!(info["present"], true);
        assert!((info["pose"]["x"].as_f64().unwrap() - 10.0).abs() < 1e-4);
        assert!((info["pose"]["zoom"].as_f64().unwrap() - 2.0_f64.sqrt()).abs() < 1e-4);

        let del = s.execute("animation.camera.deleteKey", json!({"frame": 4})).unwrap();
        assert_eq!(del["deleted"], true);
        assert_eq!(del["keyCount"], 1);
        assert!(s.undo());
        assert_eq!(s.execute("animation.camera.info", json!({})).unwrap()["keyCount"], 2);

        let rem = s.execute("animation.camera.remove", json!({})).unwrap();
        assert_eq!(rem["removed"], true);
        assert_eq!(s.execute("animation.camera.info", json!({})).unwrap()["present"], false);
    }

    #[test]
    fn multi_camera_cuts_shake_blur_and_ignore_camera_commands() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 128, "height": 72})).unwrap();
        s.execute("timeline.create", json!({"duration": 20, "fps": 24.0})).unwrap();

        let c1 = s.execute("animation.camera.add", json!({"name": "Wide", "aspectPreset": "16:9"})).unwrap()["cameraId"].as_u64().unwrap();
        let c2 = s.execute("animation.camera.add", json!({"name": "Tight", "aspectPreset": "1:1"})).unwrap()["cameraId"].as_u64().unwrap();
        s.execute("animation.camera.setKey", json!({"cameraId": c1, "frame": 0, "x": 5.0})).unwrap();
        s.execute("animation.camera.setKey", json!({"cameraId": c2, "frame": 0, "x": 50.0, "zoom": 2.0})).unwrap();
        s.execute("animation.camera.cut.add", json!({"frame": 6, "cameraId": c2})).unwrap();

        let at_6 = s.execute("animation.camera.info", json!({"frame": 6})).unwrap();
        assert_eq!(at_6["cameraId"], c2);
        assert!((at_6["pose"]["x"].as_f64().unwrap() - 50.0).abs() < 1e-4);

        s.execute("animation.camera.shake.setHandheld", json!({"cameraId": c1, "enabled": true, "preset": "action"})).unwrap();
        let imp = s.execute("animation.camera.shake.addImpact", json!({"cameraId": c1, "startFrame": 2, "durationFrames": 5, "intensity": 20.0})).unwrap();
        let imp_id = imp["impact"]["id"].as_u64().unwrap();
        s.execute("animation.camera.setMotionBlur", json!({"cameraId": c1, "enabled": true, "samples": 8, "shutterAngle": 180.0})).unwrap();
        let info_c1 = s.execute("animation.camera.info", json!({"cameraId": c1, "frame": 3})).unwrap();
        assert_ne!(info_c1["pose"], info_c1["finalPose"]);
        s.execute("animation.camera.shake.removeImpact", json!({"cameraId": c1, "id": imp_id})).unwrap();

        let hud_res = s.execute("layer.setIgnoreCamera", json!({"ignoreCamera": true})).unwrap();
        assert_eq!(hud_res["ignoreCamera"], true);
        assert!(s.active().unwrap().doc.has_camera_ignored_layers());
    }

    #[test]
    fn keyframe_reverse_stretch_copy_paste_commands() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 64, "height": 48})).unwrap();
        s.execute("timeline.create", json!({"duration": 30, "fps": 24.0})).unwrap();
        s.execute("animation.camera.enable", json!({"enabled": true})).unwrap();
        s.execute("animation.camera.setKey", json!({"frame": 0, "x": 0.0, "interp": "bezier", "cp1": [0.1, 0.9], "cp2": [0.8, 0.2]})).unwrap();
        s.execute("animation.camera.setKey", json!({"frame": 10, "x": 100.0})).unwrap();

        let copied = s.execute("animation.camera.copyKeys", json!({"startFrame": 0, "endFrame": 10})).unwrap();
        assert_eq!(copied["count"], 2);
        s.execute("animation.camera.pasteKeys", json!({"atFrame": 15, "keys": copied["keys"]})).unwrap();
        assert_eq!(s.execute("animation.camera.info", json!({})).unwrap()["keyCount"], 4);

        s.execute("animation.camera.reverseKeys", json!({"startFrame": 0, "endFrame": 10})).unwrap();
        assert!((s.execute("animation.camera.info", json!({"frame": 0})).unwrap()["pose"]["x"].as_f64().unwrap() - 100.0).abs() < 1e-4);

        s.execute("animation.camera.stretchKeys", json!({"startFrame": 0, "endFrame": 10, "factor": 0.5})).unwrap();
        assert!((s.execute("animation.camera.info", json!({"frame": 5})).unwrap()["pose"]["x"].as_f64().unwrap() - 0.0).abs() < 1e-4);
    }

    #[test]
    fn camera_rejects_hostile_params() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 32, "height": 32})).unwrap();
        s.execute("timeline.create", json!({"duration": 6, "fps": 24.0})).unwrap();

        for bad in [
            json!("not-an-object"),
            json!({"zoom": 0.0}),
            json!({"zoom": -2.0}),
            json!({"zoom": 100.0}),
            json!({"rotation": 9999.0}),
            json!({"frame": 9999}),
            json!({"interp": "cubic"}),
            json!({"interp": "bezier", "cp1": [-0.5, 0.0]}),
        ] {
            assert!(s.execute("animation.camera.setKey", bad.clone()).is_err(), "accepted {bad}");
        }
        assert!(s.execute("animation.camera.enable", json!({"enabled": "yes"})).is_err());
        assert!(s.execute("animation.camera.setMotionBlur", json!({"samples": 2})).is_err());
        assert!(s.execute("animation.camera.setMotionBlur", json!({"shutterAngle": 999.0})).is_err());
        assert!(s.execute("layer.setIgnoreCamera", json!({})).is_err());
    }

    #[test]
    fn camera_channel_locks_block_set_key_and_paste() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 64, "height": 48})).unwrap();
        s.execute("timeline.create", json!({"duration": 15, "fps": 24.0})).unwrap();
        s.execute("animation.camera.enable", json!({"enabled": true})).unwrap();
        s.execute("animation.camera.setKey", json!({"frame": 0, "x": 10.0, "y": 20.0, "zoom": 1.5, "rotation": 5.0})).unwrap();

        let lock_res = s.execute("animation.camera.setLocks", json!({"lockX": true, "lockZoom": true})).unwrap();
        assert_eq!(lock_res["locks"]["x"], true);
        assert_eq!(lock_res["locks"]["y"], false);
        assert_eq!(lock_res["locks"]["zoom"], true);

        s.execute("animation.camera.setKey", json!({"frame": 4, "x": 99.0, "y": 42.0, "zoom": 3.0, "rotation": 30.0})).unwrap();
        let info4 = s.execute("animation.camera.info", json!({"frame": 4})).unwrap();
        assert_eq!(info4["channelLocks"]["x"], true);
        assert!((info4["pose"]["x"].as_f64().unwrap() - 10.0).abs() < 1e-4, "locked X must stay 10.0");
        assert!((info4["pose"]["y"].as_f64().unwrap() - 42.0).abs() < 1e-4, "unlocked Y must update to 42.0");
        assert!((info4["pose"]["zoom"].as_f64().unwrap() - 1.5).abs() < 1e-4, "locked Zoom must stay 1.5");
        assert!((info4["pose"]["rotation"].as_f64().unwrap() - 30.0).abs() < 1e-4, "unlocked Rot must update to 30.0");

        let copied = s.execute("animation.camera.copyKeys", json!({"startFrame": 4, "endFrame": 4})).unwrap();
        s.execute("animation.camera.setLocks", json!({"lockX": false, "lockY": true, "lockZoom": false, "lockRot": true})).unwrap();
        s.execute("animation.camera.pasteKeys", json!({"atFrame": 8, "keys": copied["keys"]})).unwrap();
        let info8 = s.execute("animation.camera.info", json!({"frame": 8})).unwrap();
        // Frame 8 had interpolated/held y=42.0 and rot=30.0; let's test pasting a different key at frame 0's values onto frame 10 with y/rot locked.
        let copied0 = s.execute("animation.camera.copyKeys", json!({"startFrame": 0, "endFrame": 0})).unwrap();
        s.execute("animation.camera.pasteKeys", json!({"atFrame": 10, "keys": copied0["keys"]})).unwrap();
        let info10 = s.execute("animation.camera.info", json!({"frame": 10})).unwrap();
        assert!((info10["pose"]["x"].as_f64().unwrap() - 10.0).abs() < 1e-4, "unlocked X pastes 10.0");
        assert!((info10["pose"]["y"].as_f64().unwrap() - 42.0).abs() < 1e-4, "locked Y stays 42.0");
        assert!((info10["pose"]["zoom"].as_f64().unwrap() - 1.5).abs() < 1e-4, "unlocked Zoom pastes 1.5");
        assert!((info10["pose"]["rotation"].as_f64().unwrap() - 30.0).abs() < 1e-4, "locked Rot stays 30.0");
        assert_eq!(info8["channelLocks"]["y"], true);
    }
}
