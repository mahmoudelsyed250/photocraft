//! 2D animation camera rig, cut track, shake, motion blur, and HUD layer pinning commands.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use photocraft_doc::LabelColor;
use photocraft_doc::camera::{
    CameraAspectPreset, CameraBloom, CameraChromaticAberration, CameraDepthKey, CameraDepthPose, CameraDof, CameraFilmGrain, CameraFxChannelId,
    CameraHaze, CameraId, CameraInterp, CameraKey, CameraLetterbox, CameraMotionBlur, CameraMultiplane, CameraParticles, CameraPose, CameraPostFx,
    CameraRig, CameraTrack, CameraTransformChannelId, CameraVignette, HandheldPreset, ImpactShake, MAX_BEZIER_Y, MAX_CAMERA_OFFSET,
    MAX_CAMERA_ROTATION, MAX_CAMERA_ZOOM, MAX_CAMERAS, MAX_DEPTH_Z, MAX_DOF_APERTURE, MAX_DOF_BLUR_RADIUS, MAX_FOCAL_LENGTH_MM, MAX_IMPACT_SHAKES,
    MAX_MOTION_BLUR_SAMPLES, MAX_NEAR_CLIP, MAX_PARTICLE_COUNT, MAX_PARTICLE_LAYERS, MAX_PARTICLE_SIZE_PX, MAX_PARTICLE_SPEED_PX_S,
    MAX_PARTICLE_TURBULENCE_PX, MAX_POST_FX_BLOOM_INTENSITY, MAX_POST_FX_BLOOM_RADIUS_PX, MAX_POST_FX_CA_STRENGTH_PX, MAX_POST_FX_GRAIN_SIZE,
    MAX_POST_FX_LETTERBOX_PCT, MAX_SHUTTER_ANGLE, MIN_CAMERA_ZOOM, MIN_FOCAL_LENGTH_MM, MIN_MOTION_BLUR_SAMPLES, MIN_NEAR_CLIP,
    MIN_PARTICLE_SIZE_PX, MIN_POST_FX_BLOOM_RADIUS_PX, MIN_POST_FX_GRAIN_SIZE, ParticleKind, ParticleLayerSlot,
};
use photocraft_doc::motion::{InfinityMode, ScalarKey, ScalarTrack};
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
    pub cam_z: bool,
    pub focus_z: bool,
}

impl CameraChannelLocks {
    pub fn any(self) -> bool {
        self.x || self.y || self.zoom || self.rotation || self.cam_z || self.focus_z
    }

    pub fn is_locked(self, ch: CameraTransformChannelId) -> bool {
        match ch {
            CameraTransformChannelId::X => self.x,
            CameraTransformChannelId::Y => self.y,
            CameraTransformChannelId::Zoom => self.zoom,
            CameraTransformChannelId::Rotation => self.rotation,
            CameraTransformChannelId::CamZ => self.cam_z,
            CameraTransformChannelId::FocusZ => self.focus_z,
        }
    }
}

fn all_synthesized_keys(track: &CameraTrack) -> Vec<CameraKey> {
    track
        .all_transform_key_frames()
        .into_iter()
        .filter_map(|f| track.synthesized_key_at(f))
        .collect()
}

fn synthesized_depth_key_at(mp: &CameraMultiplane, frame: usize) -> Option<CameraDepthKey> {
    let f = u32::try_from(frame).ok()?;
    let kc = mp.cam_z_track.key_at(f);
    let kf = mp.focus_z_track.key_at(f);
    if kc.is_none() && kf.is_none() {
        return mp.depth_keys.iter().find(|k| k.frame == frame).cloned();
    }
    let pose = mp.eval_depth_at(frame);
    let primary = kc.or(kf).map_or(CameraInterp::Linear, |k| k.interp);
    Some(CameraDepthKey {
        frame,
        cam_z: pose.cam_z,
        focus_z: pose.focus_z,
        interp: primary,
        interp_cam_z: kc.map(|k| k.interp),
        interp_focus_z: kf.map(|k| k.interp),
    })
}

fn all_synthesized_depth_keys(mp: &CameraMultiplane) -> Vec<CameraDepthKey> {
    mp.all_depth_key_frames()
        .into_iter()
        .filter_map(|f| synthesized_depth_key_at(mp, f as usize))
        .collect()
}

fn transform_key_count(track: &CameraTrack) -> usize {
    track.all_transform_key_frames().len()
}

fn depth_key_count(mp: &CameraMultiplane) -> usize {
    mp.all_depth_key_frames().len()
}

fn delete_transform_frames(track: &mut CameraTrack, pred: impl Fn(u32) -> bool) {
    track.ensure_migrated();
    for ch in CameraTransformChannelId::TWO_D {
        if let Some(tr) = track.channel_tracks.get_mut(&ch) {
            tr.keys.retain(|k| !pred(k.frame));
        }
    }
    track.channel_tracks.retain(|_, tr| !tr.is_empty());
    track.keys.retain(|k| !pred(k.frame));
}

fn delete_depth_frames(mp: &mut CameraMultiplane, pred: impl Fn(usize) -> bool) {
    mp.ensure_depth_migrated();
    mp.cam_z_track.keys.retain(|k| !pred(k.frame as usize));
    mp.focus_z_track.keys.retain(|k| !pred(k.frame as usize));
    mp.depth_keys.retain(|k| !pred(k.frame));
}

fn parse_transform_channel(cmd: &str, p: &Value) -> Result<CameraTransformChannelId> {
    let raw = p
        .get("channel")
        .and_then(Value::as_str)
        .ok_or_else(|| bad(cmd, "missing string `channel` (x|y|zoom|rotation|camZ|focusZ)"))?;
    CameraTransformChannelId::from_id(raw)
        .ok_or_else(|| bad(cmd, format!("unknown camera channel `{raw}` (x|y|zoom|rotation|camZ|focusZ)")))
}

fn parse_opt_infinity_mode(cmd: &str, p: &Value, key: &str) -> Result<Option<InfinityMode>> {
    let Some(v) = p.get(key).filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let s = v.as_str().ok_or_else(|| bad(cmd, format!("`{key}` must be a string, got {v}")))?;
    InfinityMode::from_id(s)
        .map(Some)
        .ok_or_else(|| bad(cmd, format!("unknown infinity mode `{s}` (constant|cycle|cycleOffset|oscillate)")))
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
            "auto" => Ok(CameraInterp::Auto),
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
            if let Some(arr) = b.as_array() {
                if arr.len() != 4 {
                    return Err(bad(cmd, "`bezier` array must be [x1, y1, x2, y2]"));
                }
                let cp1 = parse_cp(cmd, &Value::Array(vec![arr[0].clone(), arr[1].clone()]), "bezier[0..2]")?;
                let cp2 = parse_cp(cmd, &Value::Array(vec![arr[2].clone(), arr[3].clone()]), "bezier[2..4]")?;
                return Ok(CameraInterp::Bezier { cp1, cp2 }.sanitized());
            }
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
    Err(bad(cmd, "`interp` must be \"auto\", \"hold\", \"linear\", \"easeIn\", \"easeOut\", \"easeInOut\", or \"bezier\""))
}

fn opt_interp(cmd: &str, p: &Value, key: &str, allow_root_cp: bool) -> Result<Option<CameraInterp>> {
    let Some(v) = p.get(key).filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    parse_interp_value(cmd, v, if allow_root_cp { Some(p) } else { None }).map(Some)
}

fn interp_json(i: CameraInterp) -> Value {
    match i {
        CameraInterp::Auto => json!("auto"),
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
    obj.insert("breakdown".into(), json!(k.breakdown));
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
        } else {
            track.enabled = requested.unwrap_or(!track.enabled);
        }
        let enabled = track.enabled;
        let key_count = transform_key_count(track);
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
    let breakdown_opt = opt_bool(cmd, p, "breakdown")?;
    let clear_ch_interps = opt_bool(cmd, p, "clearChannelInterps")?.unwrap_or(false);
    let locks = resolve_target_doc_cam(s, cam_id).map_or(CameraChannelLocks::default(), |(doc_id, cid)| s.camera_channel_locks(doc_id, cid));

    s.edit("Set Camera Keyframe", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, cmd, cam_id)?;
        if track.locked {
            return Err(bad(cmd, format!("camera `{}` is locked", track.name)));
        }
        // Always read base pose (never bake shake into keyframes).
        let cur_pose = track.eval_base_at(frame, fps);
        let existing = track.synthesized_key_at(frame as u32);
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
            breakdown: breakdown_opt.unwrap_or_else(|| existing.as_ref().is_some_and(|k| k.breakdown)),
        };
        if clear_ch_interps && let Some(i) = interp_opt {
            if ix_opt.is_none() {
                key.interp_x = None;
            }
            if iy_opt.is_none() {
                key.interp_y = None;
            }
            if iz_opt.is_none() {
                key.interp_zoom = None;
            }
            if ir_opt.is_none() {
                key.interp_rot = None;
            }
            key.interp = i;
        }
        key.sanitize();
        track.set_key(key.clone());
        let key_count = transform_key_count(track);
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
            "breakdown": key.breakdown,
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
        let key_count = transform_key_count(track);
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
    let all_keys = all_synthesized_keys(track);
    let keys: Vec<Value> = all_keys.iter().take(MAX_REPORTED_KEYS).map(key_json).collect();
    let cameras: Vec<Value> = st
        .doc
        .cameras
        .as_ref()
        .map(|rig| {
            rig.tracks
                .iter()
                .map(|c| json!({ "id": c.id.0, "name": c.name, "enabled": c.enabled, "locked": c.locked, "keyCount": transform_key_count(c) }))
                .collect()
        })
        .unwrap_or_default();
    let cuts: Vec<Value> = st
        .doc
        .cameras
        .as_ref()
        .map(|rig| rig.cuts.cuts.iter().map(|c| json!({ "frame": c.frame, "cameraId": c.camera_id.0 })).collect())
        .unwrap_or_default();
    let depth_frames = track.all_depth_key_frames();
    let has_depth_key = u32::try_from(frame).is_ok_and(|f| depth_frames.binary_search(&f).is_ok());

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
        "basePose": pose_json(track.base_pose),
        "channelTracks": &track.channel_tracks,
        "handheld": track.handheld,
        "impactShakes": track.impact_shakes,
        "motionBlur": track.motion_blur,
        "multiplane": track.multiplane,
        "postFx": track.post_fx,
        "particles": track.particles,
        "particleLayers": track.all_particle_layers(),
        "fxTracks": &track.fx_tracks,
        "depthPose": track.multiplane.eval_depth_at(frame),
        "hasDepthKey": has_depth_key,
        "depthKeyCount": depth_frames.len(),
        "frame": frame,
        "pose": pose_json(base_pose),
        "finalPose": pose_json(final_pose),
        "hasKey": track.has_any_key_at(frame as u32),
        "keyCount": all_keys.len(),
        "keys": keys,
        "truncated": all_keys.len() > MAX_REPORTED_KEYS,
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

fn duplicate_camera(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.duplicate";
    object_param(cmd, p)?;
    let cam_id = opt_camera_id(cmd, p)?;
    let name = match p.get("name") {
        None | Some(Value::Null) => None,
        Some(Value::String(raw)) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() || trimmed.chars().count() > 128 {
                return Err(bad(cmd, "`name` must be a non-empty string (<= 128 chars)"));
            }
            Some(trimmed.to_string())
        }
        Some(v) => return Err(bad(cmd, format!("`name` must be a string, got {v}"))),
    };
    let select = opt_bool(cmd, p, "select")?.unwrap_or(true);

    s.edit("Duplicate 2D Camera", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let rig = ensure_rig(doc);
        if rig.tracks.len() >= MAX_CAMERAS {
            return Err(bad(cmd, format!("maximum {MAX_CAMERAS} cameras reached")));
        }
        let src = match cam_id {
            Some(id) => rig.camera(id).ok_or_else(|| bad(cmd, format!("no camera with id {}", id.0)))?,
            None => rig.active_camera().ok_or_else(|| bad(cmd, "no active camera"))?,
        }
        .clone();
        let new_id = rig.alloc_id();
        let out_name = name.clone().unwrap_or_else(|| format!("{} Copy", src.name));
        let mut copy = CameraTrack {
            id: new_id,
            name: out_name.clone(),
            enabled: src.enabled,
            locked: false,
            color: src.color,
            aspect_preset: src.aspect_preset,
            safe_guides: src.safe_guides,
            base_pose: src.base_pose,
            channel_tracks: src.channel_tracks,
            keys: src.keys,
            handheld: src.handheld,
            impact_shakes: src.impact_shakes,
            motion_blur: src.motion_blur,
            multiplane: src.multiplane,
            post_fx: src.post_fx,
            particles: src.particles,
            extra_particle_layers: src.extra_particle_layers,
            fx_tracks: src.fx_tracks,
        };
        copy.normalize();
        let key_count = transform_key_count(&copy);
        rig.tracks.push(copy);
        if select {
            rig.active_camera_id = Some(new_id);
        }
        let is_active = rig.active_camera_id == Some(new_id);
        doc.sync_legacy_timeline_camera();
        Ok(json!({ "cameraId": new_id.0, "name": out_name, "active": is_active, "keyCount": key_count }))
    })
}

fn hold_pose(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.holdPose";
    req_object(cmd, p)?;
    let (duration, fps) = {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        let tl = st.doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        (tl.duration.max(1), tl.fps)
    };
    let cam_id = opt_camera_id(cmd, p)?;
    let start_frame = req_u32_frame(cmd, p, "startFrame", duration)?;
    let end_frame = req_u32_frame(cmd, p, "endFrame", duration)?;
    if end_frame < start_frame {
        return Err(bad(cmd, "`endFrame` must be >= `startFrame`"));
    }
    let x_opt = opt_f32(cmd, p, "x", -MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET)?;
    let y_opt = opt_f32(cmd, p, "y", -MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET)?;
    let zoom_opt = opt_f32(cmd, p, "zoom", MIN_CAMERA_ZOOM, MAX_CAMERA_ZOOM)?;
    let rot_opt = opt_f32(cmd, p, "rotation", -MAX_CAMERA_ROTATION, MAX_CAMERA_ROTATION)?;
    let clear_interior = opt_bool(cmd, p, "clearInterior")?.unwrap_or(true);
    let locks = resolve_target_doc_cam(s, cam_id).map_or(CameraChannelLocks::default(), |(doc_id, cid)| s.camera_channel_locks(doc_id, cid));

    s.edit("Hold Camera Pose on Range", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, cmd, cam_id)?;
        if track.locked {
            return Err(bad(cmd, format!("camera `{}` is locked", track.name)));
        }
        let base = track.eval_base_at(start_frame as usize, fps);
        let pose = CameraPose {
            x: if locks.x { base.x } else { x_opt.unwrap_or(base.x) },
            y: if locks.y { base.y } else { y_opt.unwrap_or(base.y) },
            zoom: if locks.zoom { base.zoom } else { zoom_opt.unwrap_or(base.zoom) },
            rotation: if locks.rotation { base.rotation } else { rot_opt.unwrap_or(base.rotation) },
        };
        let existing_start = track.synthesized_key_at(start_frame);
        let existing_end = (end_frame > start_frame).then(|| track.synthesized_key_at(end_frame)).flatten();
        if clear_interior && end_frame > start_frame {
            let interior = start_frame.saturating_add(1)..end_frame;
            delete_transform_frames(track, |f| interior.contains(&f));
        }
        let mut start_key = CameraKey {
            frame: start_frame,
            x: pose.x,
            y: pose.y,
            zoom: pose.zoom,
            rotation: pose.rotation,
            breakdown: existing_start.as_ref().is_some_and(|k| k.breakdown),
            ..CameraKey::default()
        };
        start_key.set_all_interp(CameraInterp::Hold);
        start_key.sanitize();
        track.set_key(start_key);

        if end_frame > start_frame {
            let mut end_key = CameraKey {
                frame: end_frame,
                x: pose.x,
                y: pose.y,
                zoom: pose.zoom,
                rotation: pose.rotation,
                interp: existing_end.as_ref().map_or(CameraInterp::Linear, |k| k.interp),
                interp_x: existing_end.as_ref().and_then(|k| k.interp_x),
                interp_y: existing_end.as_ref().and_then(|k| k.interp_y),
                interp_zoom: existing_end.as_ref().and_then(|k| k.interp_zoom),
                interp_rot: existing_end.as_ref().and_then(|k| k.interp_rot),
                breakdown: existing_end.as_ref().is_some_and(|k| k.breakdown),
            };
            end_key.sanitize();
            track.set_key(end_key);
        }

        track.normalize();
        let id = track.id.0;
        let key_count = transform_key_count(track);
        doc.sync_legacy_timeline_camera();
        Ok(json!({ "cameraId": id, "startFrame": start_frame, "endFrame": end_frame, "keyCount": key_count }))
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
        "medium" | "documentary" => Ok(HandheldPreset::Documentary),
        "strong" | "action" => Ok(HandheldPreset::Action),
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

fn update_impact_shake(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.shake.updateImpact";
    let obj = req_object(cmd, p)?;
    let duration = s.active().and_then(|st| st.doc.timeline.as_ref()).map_or(0, |t| t.duration.max(1));
    if duration == 0 {
        return Err(bad(cmd, "no timeline (create one first)"));
    }
    let cam_id = opt_camera_id(cmd, p)?;
    let id = obj.get("id").and_then(Value::as_u64).filter(|n| *n > 0).ok_or_else(|| bad(cmd, "`id` must be a positive integer"))?;
    let start_opt = if p.get("startFrame").is_some_and(|v| !v.is_null()) {
        Some(req_u32_frame(cmd, p, "startFrame", duration)?)
    } else {
        None
    };
    let dur_opt = match p.get("durationFrames").filter(|v| !v.is_null()) {
        Some(v) => Some(
            v.as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .filter(|n| (1..=10_000).contains(n))
                .ok_or_else(|| bad(cmd, "`durationFrames` must be 1..=10000"))?,
        ),
        None => None,
    };
    let intensity_opt = opt_f32(cmd, p, "intensity", 0.0, 5_000.0)?;
    let decay_opt = opt_f32(cmd, p, "decay", 0.0, 20.0)?;
    let seed_opt = match p.get("seed").filter(|v| !v.is_null()) {
        Some(v) => Some(v.as_u64().ok_or_else(|| bad(cmd, "`seed` must be an unsigned integer"))?),
        None => None,
    };

    s.edit("Update Impact Camera Shake", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, cmd, cam_id)?;
        let imp = track
            .impact_shakes
            .iter_mut()
            .find(|i| i.id == id)
            .ok_or_else(|| bad(cmd, format!("no impact shake with id {id}")))?;
        if let Some(sf) = start_opt {
            imp.start_frame = sf;
        }
        if let Some(df) = dur_opt {
            imp.duration_frames = df;
        }
        if let Some(int) = intensity_opt {
            imp.intensity = int;
        }
        if let Some(dc) = decay_opt {
            imp.decay = dc;
        }
        if let Some(sd) = seed_opt {
            imp.seed = sd;
        }
        imp.sanitize();
        let out = *imp;
        doc.sync_legacy_timeline_camera();
        Ok(json!({ "impact": out }))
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

fn reverse_depth_range(mp: &mut CameraMultiplane, start_frame: usize, end_frame: usize) -> usize {
    if end_frame <= start_frame {
        return 0;
    }
    mp.ensure_depth_migrated();
    let sf = start_frame.min(u32::MAX as usize) as u32;
    let ef = end_frame.min(u32::MAX as usize) as u32;
    let a = mp.cam_z_track.reverse_range(sf, ef);
    let b = mp.focus_z_track.reverse_range(sf, ef);
    mp.normalize();
    a.max(b)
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
        let reversed_depth = reverse_depth_range(&mut track.multiplane, start_f as usize, end_f as usize);
        let key_count = transform_key_count(track);
        doc.sync_legacy_timeline_camera();
        Ok(json!({ "reversed": reversed, "reversedDepth": reversed_depth, "keyCount": key_count }))
    })
}

fn parse_frame_list(cmd: &str, p: &Value, key: &str, duration: usize) -> Result<Vec<u32>> {
    let arr = p.get(key).and_then(Value::as_array).ok_or_else(|| bad(cmd, format!("`{key}` must be a JSON array")))?;
    if arr.is_empty() {
        return Err(bad(cmd, format!("`{key}` cannot be empty")));
    }
    if arr.len() > MAX_REPORTED_KEYS {
        return Err(bad(cmd, format!("cannot process more than {MAX_REPORTED_KEYS} keys at once")));
    }
    let mut set = BTreeSet::new();
    for v in arr {
        let f = v
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .filter(|n| (*n as usize) < duration && (*n as usize) <= crate::timeline_cmds::MAX_DURATION)
            .ok_or_else(|| bad(cmd, format!("`{key}` entries must be integers in 0..{}", duration.max(1))))?;
        set.insert(f);
    }
    Ok(set.into_iter().collect())
}

fn stretch_scalar_push_forward(tr: &mut ScalarTrack, start_f: u32, end_f: u32, factor: f64, max_frame: u32) -> usize {
    let mut before: Vec<ScalarKey> = Vec::new();
    let mut inside: Vec<ScalarKey> = Vec::new();
    let mut after: Vec<ScalarKey> = Vec::new();
    for k in tr.keys.drain(..) {
        if k.frame < start_f {
            before.push(k);
        } else if k.frame <= end_f {
            inside.push(k);
        } else {
            after.push(k);
        }
    }
    if inside.is_empty() {
        tr.keys = before;
        tr.keys.extend(after);
        return 0;
    }
    let stretched = inside.len();
    let mut prev_frame: Option<u32> = None;
    for k in &mut inside {
        let rel = f64::from(k.frame - start_f) * factor;
        let raw = (f64::from(start_f) + rel).round().clamp(0.0, f64::from(max_frame)) as u32;
        k.frame = match prev_frame {
            Some(prev) => raw.max(prev.saturating_add(1)),
            None => raw,
        };
        prev_frame = Some(k.frame);
    }
    if inside.last().is_some_and(|k| k.frame > max_frame) {
        let mut limit = max_frame;
        for k in inside.iter_mut().rev() {
            k.frame = k.frame.min(limit);
            limit = k.frame.saturating_sub(1);
        }
    }
    if let Some(last_in) = inside.last().map(|k| k.frame) {
        let mut prev = last_in;
        for k in &mut after {
            if k.frame <= prev {
                k.frame = prev.saturating_add(1).min(max_frame);
            }
            prev = k.frame;
        }
    }
    let mut combined = before;
    combined.extend(inside);
    combined.extend(after);
    if combined.windows(2).any(|w| w[0].frame >= w[1].frame) && combined.last().is_some_and(|k| k.frame >= max_frame) {
        let mut limit = max_frame;
        for k in combined.iter_mut().rev() {
            if k.frame > limit {
                k.frame = limit;
            }
            limit = k.frame.saturating_sub(1);
        }
    }
    tr.keys = combined;
    stretched
}

fn stretch_push_forward(track: &mut CameraTrack, start_f: u32, end_f: u32, factor: f64, max_frame: u32) -> usize {
    track.ensure_migrated();
    let mut max_stretched = 0;
    for ch in CameraTransformChannelId::TWO_D {
        if let Some(tr) = track.channel_tracks.get_mut(&ch) {
            max_stretched = max_stretched.max(stretch_scalar_push_forward(tr, start_f, end_f, factor, max_frame));
        }
    }
    track.normalize();
    max_stretched
}

fn stretch_depth_push_forward(mp: &mut CameraMultiplane, start_f: usize, end_f: usize, factor: f64, max_frame: usize) -> usize {
    mp.ensure_depth_migrated();
    let sf = start_f.min(u32::MAX as usize) as u32;
    let ef = end_f.min(u32::MAX as usize) as u32;
    let mf = max_frame.min(u32::MAX as usize) as u32;
    let a = stretch_scalar_push_forward(&mut mp.cam_z_track, sf, ef, factor, mf);
    let b = stretch_scalar_push_forward(&mut mp.focus_z_track, sf, ef, factor, mf);
    mp.normalize();
    a.max(b)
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
        let stretched = stretch_push_forward(track, start_f, end_f, factor, max_frame);
        let stretched_depth = stretch_depth_push_forward(&mut track.multiplane, start_f as usize, end_f as usize, factor, max_frame as usize);
        let key_count = transform_key_count(track);
        doc.sync_legacy_timeline_camera();
        Ok(json!({ "stretched": stretched, "stretchedDepth": stretched_depth, "keyCount": key_count }))
    })
}

enum CopyTarget {
    Frames(Vec<u32>),
    Range(u32, u32),
}

fn collect_relative_keys_and_depth(track: &CameraTrack, target: &CopyTarget) -> (Vec<CameraKey>, Vec<CameraDepthKey>) {
    let all_2d = all_synthesized_keys(track);
    let all_depth = all_synthesized_depth_keys(&track.multiplane);
    let (mut keys, mut depth, origin) = match target {
        CopyTarget::Frames(list) => {
            let wanted: BTreeSet<u32> = list.iter().copied().collect();
            let keys: Vec<CameraKey> = all_2d.into_iter().filter(|k| wanted.contains(&k.frame)).collect();
            let depth: Vec<CameraDepthKey> = all_depth
                .into_iter()
                .filter(|k| u32::try_from(k.frame).is_ok_and(|f| wanted.contains(&f)))
                .collect();
            let origin = match (keys.first().map(|k| k.frame as usize), depth.first().map(|k| k.frame)) {
                (Some(a), Some(b)) => a.min(b),
                (Some(a), None) => a,
                (None, Some(b)) => b,
                (None, None) => 0,
            };
            (keys, depth, origin)
        }
        CopyTarget::Range(s, e) => {
            let keys: Vec<CameraKey> = all_2d.into_iter().filter(|k| (*s..=*e).contains(&k.frame)).collect();
            let (su, eu) = (*s as usize, *e as usize);
            let depth: Vec<CameraDepthKey> = all_depth.into_iter().filter(|k| (su..=eu).contains(&k.frame)).collect();
            (keys, depth, su)
        }
    };
    let origin_u32 = origin as u32;
    for k in &mut keys {
        k.frame = k.frame.saturating_sub(origin_u32);
    }
    for k in &mut depth {
        k.frame = k.frame.saturating_sub(origin);
    }
    (keys, depth)
}

fn parse_copy_target(cmd: &str, p: &Value, duration: usize) -> Result<CopyTarget> {
    if p.get("frames").is_some_and(|v| !v.is_null()) {
        Ok(CopyTarget::Frames(parse_frame_list(cmd, p, "frames", duration)?))
    } else {
        let start_f = req_u32_frame(cmd, p, "startFrame", duration)?;
        let end_f = req_u32_frame(cmd, p, "endFrame", duration)?;
        if end_f < start_f {
            return Err(bad(cmd, "`endFrame` must be >= `startFrame`"));
        }
        Ok(CopyTarget::Range(start_f, end_f))
    }
}

fn store_camera_clipboards(s: &mut Session, rel_keys: &[CameraKey], rel_depth: &[CameraDepthKey]) {
    if !rel_keys.is_empty() || !rel_depth.is_empty() {
        s.camera_clipboard = (!rel_keys.is_empty()).then(|| rel_keys.to_vec());
        s.camera_depth_clipboard = (!rel_depth.is_empty()).then(|| rel_depth.to_vec());
    }
}

fn retain_outside_copy_target(track: &mut CameraTrack, target: &CopyTarget) {
    match target {
        CopyTarget::Frames(list) => {
            let wanted: BTreeSet<u32> = list.iter().copied().collect();
            delete_transform_frames(track, |f| wanted.contains(&f));
            delete_depth_frames(&mut track.multiplane, |f| u32::try_from(f).is_ok_and(|u| wanted.contains(&u)));
        }
        CopyTarget::Range(sf, ef) => {
            let (s, e) = (*sf, *ef);
            delete_transform_frames(track, |f| (s..=e).contains(&f));
            let (su, eu) = (s as usize, e as usize);
            delete_depth_frames(&mut track.multiplane, |f| (su..=eu).contains(&f));
        }
    }
}

fn copy_keys(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.copyKeys";
    req_object(cmd, p)?;
    let (duration, cam_id) = {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        if st.doc.timeline.is_none() {
            return Err(bad(cmd, "no timeline (create one first)"));
        }
        (st.doc.timeline.as_ref().map_or(1, |t| t.duration.max(1)), opt_camera_id(cmd, p)?)
    };
    let target = parse_copy_target(cmd, p, duration)?;
    let (rel_keys, rel_depth) = {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        let track = match (cam_id, &st.doc.cameras) {
            (Some(id), Some(rig)) => rig.camera(id),
            (Some(_), None) => None,
            (None, _) => st.doc.active_camera(),
        };
        track.map(|t| collect_relative_keys_and_depth(t, &target)).unwrap_or_default()
    };
    store_camera_clipboards(s, &rel_keys, &rel_depth);
    let copied: Vec<Value> = rel_keys.iter().map(key_json).collect();
    Ok(json!({ "count": copied.len(), "depthCount": rel_depth.len(), "keys": copied }))
}

fn cut_keys(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.cutKeys";
    req_object(cmd, p)?;
    let duration = s.active().and_then(|st| st.doc.timeline.as_ref()).map_or(0, |t| t.duration.max(1));
    if duration == 0 {
        return Err(bad(cmd, "no timeline (create one first)"));
    }
    let cam_id = opt_camera_id(cmd, p)?;
    let target = parse_copy_target(cmd, p, duration)?;
    let (copied, copied_depth) = {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        let track = match (cam_id, &st.doc.cameras) {
            (Some(id), Some(rig)) => rig.camera(id),
            (Some(_), None) => None,
            (None, _) => st.doc.active_camera(),
        };
        track.map(|t| collect_relative_keys_and_depth(t, &target)).unwrap_or_default()
    };
    store_camera_clipboards(s, &copied, &copied_depth);
    s.edit("Cut Camera Keyframes", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, cmd, cam_id)?;
        if track.locked {
            return Err(bad(cmd, format!("camera `{}` is locked", track.name)));
        }
        let before = transform_key_count(track);
        let before_depth = depth_key_count(&track.multiplane);
        retain_outside_copy_target(track, &target);
        let deleted = before.saturating_sub(transform_key_count(track));
        let deleted_depth = before_depth.saturating_sub(depth_key_count(&track.multiplane));
        let key_count = transform_key_count(track);
        doc.sync_legacy_timeline_camera();
        Ok(json!({ "cut": deleted, "cutDepth": deleted_depth, "copied": copied.len(), "keyCount": key_count }))
    })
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
    let breakdown = opt_bool(cmd, v, "breakdown")?.unwrap_or(false);
    let mut k = CameraKey { frame: rel_frame, x, y, zoom, rotation, interp, interp_x, interp_y, interp_zoom, interp_rot, breakdown };
    k.sanitize();
    Ok(k)
}

fn apply_locks_for_paste(track: &CameraTrack, at_frame: u32, keys: &[CameraKey], max_frame: u32, fps: f32, locks: CameraChannelLocks) -> Vec<CameraKey> {
    if !locks.any() {
        return keys.to_vec();
    }
    let mut filtered = Vec::with_capacity(keys.len());
    for src in keys {
        let target = at_frame.saturating_add(src.frame);
        if target > max_frame {
            continue;
        }
        let base = track.eval_base_at(target as usize, fps);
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
}

fn paste_depth_keys_with_locks(
    mp: &mut CameraMultiplane,
    at_frame: usize,
    keys: &[CameraDepthKey],
    max_frame: usize,
    locks: CameraChannelLocks,
) -> usize {
    let mut prepared = Vec::with_capacity(keys.len());
    for src in keys {
        let target = at_frame.saturating_add(src.frame);
        if target > max_frame {
            continue;
        }
        let mut k = src.clone();
        k.frame = target;
        if locks.cam_z || locks.focus_z {
            let base = mp.eval_depth_at(target);
            if locks.cam_z {
                k.cam_z = base.cam_z;
            }
            if locks.focus_z {
                k.focus_z = base.focus_z;
            }
        }
        k.sanitize();
        prepared.push(k);
    }
    let count = prepared.len();
    for k in prepared {
        mp.set_depth_key(k);
    }
    if count > 0 {
        mp.normalize();
    }
    count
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
    let max_frame = (duration - 1) as u32;
    let (parsed, parsed_depth) = match obj.get("keys").filter(|v| !v.is_null()) {
        Some(v) => {
            let arr = v.as_array().ok_or_else(|| bad(cmd, "`keys` must be a JSON array"))?;
            if arr.len() > MAX_REPORTED_KEYS {
                return Err(bad(cmd, format!("cannot paste more than {MAX_REPORTED_KEYS} keys at once")));
            }
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                out.push(parse_key_object(cmd, item, max_frame)?);
            }
            (out, Vec::new())
        }
        None => {
            let clip_2d = s.camera_clipboard.clone().unwrap_or_default();
            let clip_depth = s.camera_depth_clipboard.clone().unwrap_or_default();
            if clip_2d.is_empty() && clip_depth.is_empty() {
                return Err(bad(cmd, "camera clipboard is empty"));
            }
            (clip_2d, clip_depth)
        }
    };
    let locks = resolve_target_doc_cam(s, cam_id).map_or(CameraChannelLocks::default(), |(doc_id, cid)| s.camera_channel_locks(doc_id, cid));

    s.edit("Paste Camera Keyframes", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, cmd, cam_id)?;
        if track.locked {
            return Err(bad(cmd, format!("camera `{}` is locked", track.name)));
        }
        let effective_keys = apply_locks_for_paste(track, at_frame, &parsed, max_frame, fps, locks);
        let pasted_frames: Vec<u32> = effective_keys
            .iter()
            .filter_map(|k| {
                let f = at_frame.saturating_add(k.frame);
                (f <= max_frame).then_some(f)
            })
            .collect();
        let pasted = track.paste_keys(at_frame, &effective_keys, max_frame);
        let pasted_depth = paste_depth_keys_with_locks(&mut track.multiplane, at_frame as usize, &parsed_depth, max_frame as usize, locks);
        let key_count = transform_key_count(track);
        let depth_key_count = depth_key_count(&track.multiplane);
        doc.sync_legacy_timeline_camera();
        Ok(json!({
            "pasted": pasted,
            "pastedDepth": pasted_depth,
            "frames": pasted_frames,
            "keyCount": key_count,
            "depthKeyCount": depth_key_count,
        }))
    })
}

fn slide_proportional_breakdowns(
    orig_keys: &[CameraKey],
    direct_moves: &BTreeMap<u32, u32>,
    direct_orig_set: &BTreeSet<u32>,
    max_frame: u32,
) -> BTreeMap<u32, u32> {
    let mut slid = BTreeMap::new();
    for (idx, k) in orig_keys.iter().enumerate() {
        if !k.breakdown || direct_orig_set.contains(&k.frame) {
            continue;
        }
        let Some(prev_n) = orig_keys[..idx].iter().rfind(|x| !x.breakdown) else { continue };
        let Some(next_n) = orig_keys[idx + 1..].iter().find(|x| !x.breakdown) else { continue };
        if next_n.frame <= prev_n.frame {
            continue;
        }
        let p_new = direct_moves.get(&prev_n.frame).copied().unwrap_or(prev_n.frame);
        let n_new = direct_moves.get(&next_n.frame).copied().unwrap_or(next_n.frame);
        if p_new == prev_n.frame && n_new == next_n.frame {
            continue;
        }
        let ratio = f64::from(k.frame - prev_n.frame) / f64::from(next_n.frame - prev_n.frame);
        let raw = (f64::from(p_new) + ratio * (f64::from(n_new) - f64::from(p_new))).round().clamp(0.0, f64::from(max_frame)) as u32;
        let target = if n_new > p_new.saturating_add(1) {
            raw.clamp(p_new + 1, n_new - 1)
        } else {
            raw
        };
        slid.insert(k.frame, target);
    }
    slid
}

fn find_free_frame(preferred: u32, occupied: &BTreeSet<u32>, max_frame: u32) -> Option<u32> {
    if !occupied.contains(&preferred) && preferred <= max_frame {
        return Some(preferred);
    }
    for d in 1..=max_frame {
        let up = preferred.saturating_add(d);
        if up <= max_frame && !occupied.contains(&up) {
            return Some(up);
        }
        if let Some(dn) = preferred.checked_sub(d)
            && !occupied.contains(&dn)
        {
            return Some(dn);
        }
    }
    None
}

fn place_slid_breakdowns(track: &mut CameraTrack, slid: Vec<(CameraKey, u32)>, occupied: &mut BTreeSet<u32>, max_frame: u32) {
    for (mut k, target) in slid {
        if let Some(free) = find_free_frame(target, occupied, max_frame) {
            k.frame = free;
            occupied.insert(free);
            track.set_key(k);
        }
    }
}

fn move_scalar_keys_by_delta(tr: &mut ScalarTrack, wanted: &BTreeSet<u32>, delta: i32, max_frame: i64) -> usize {
    let mut moving: Vec<ScalarKey> = Vec::new();
    tr.keys.retain(|k| {
        if wanted.contains(&k.frame) {
            moving.push(*k);
            false
        } else {
            true
        }
    });
    if moving.is_empty() {
        return 0;
    }
    let moved = moving.len();
    let mut prev_frame: Option<u32> = None;
    for k in &mut moving {
        let shifted = (i64::from(k.frame) + i64::from(delta)).clamp(0, max_frame) as u32;
        k.frame = match prev_frame {
            Some(prev) => shifted.max(prev.saturating_add(1)),
            None => shifted,
        };
        prev_frame = Some(k.frame);
    }
    let max_u = max_frame as u32;
    if moving.last().is_some_and(|k| k.frame > max_u) {
        let mut limit = max_u;
        for k in moving.iter_mut().rev() {
            k.frame = k.frame.min(limit);
            limit = k.frame.saturating_sub(1);
        }
    }
    for k in moving {
        let pos = tr.keys.partition_point(|existing| existing.frame < k.frame);
        if let Some(existing) = tr.keys.get_mut(pos)
            && existing.frame == k.frame
        {
            *existing = k;
        } else {
            tr.keys.insert(pos, k);
        }
    }
    moved
}

fn move_depth_keys_by_delta(mp: &mut CameraMultiplane, wanted: &BTreeSet<u32>, delta: i32, max_frame: i64) -> usize {
    mp.ensure_depth_migrated();
    let a = move_scalar_keys_by_delta(&mut mp.cam_z_track, wanted, delta, max_frame);
    let b = move_scalar_keys_by_delta(&mut mp.focus_z_track, wanted, delta, max_frame);
    mp.normalize();
    a.max(b)
}

fn move_keys(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.moveKeys";
    let obj = req_object(cmd, p)?;
    let duration = s.active().and_then(|st| st.doc.timeline.as_ref()).map_or(0, |t| t.duration.max(1));
    if duration == 0 {
        return Err(bad(cmd, "no timeline (create one first)"));
    }
    let cam_id = opt_camera_id(cmd, p)?;
    let frames = parse_frame_list(cmd, p, "frames", duration)?;
    let slide_breakdowns = opt_bool(cmd, p, "slideBreakdowns")?.unwrap_or(true);
    let delta = obj
        .get("delta")
        .and_then(Value::as_i64)
        .and_then(|d| i32::try_from(d).ok())
        .ok_or_else(|| bad(cmd, "`delta` must be an integer"))?;
    if delta == 0 {
        let count = s.active().and_then(|st| st.doc.active_camera()).map_or(0, transform_key_count);
        return Ok(json!({ "moved": 0, "frames": frames, "keyCount": count }));
    }
    let max_frame = (duration - 1) as i64;
    let wanted: BTreeSet<u32> = frames.iter().copied().collect();

    s.edit("Move Camera Keyframes", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, cmd, cam_id)?;
        if track.locked {
            return Err(bad(cmd, format!("camera `{}` is locked", track.name)));
        }
        let orig_keys = all_synthesized_keys(track);
        let mut moving: Vec<CameraKey> = orig_keys.iter().filter(|k| wanted.contains(&k.frame)).cloned().collect();
        delete_transform_frames(track, |f| wanted.contains(&f));
        let moved = moving.len();
        let mut prev_frame: Option<u32> = None;
        let mut direct_moves = BTreeMap::new();
        for k in &mut moving {
            let orig_f = k.frame;
            let shifted = (i64::from(orig_f) + i64::from(delta)).clamp(0, max_frame) as u32;
            k.frame = match prev_frame {
                Some(prev) => shifted.max(prev.saturating_add(1)),
                None => shifted,
            };
            prev_frame = Some(k.frame);
            direct_moves.insert(orig_f, k.frame);
        }
        if moving.last().is_some_and(|k| i64::from(k.frame) > max_frame) {
            let mut limit = max_frame as u32;
            for k in moving.iter_mut().rev() {
                k.frame = k.frame.min(limit);
                limit = k.frame.saturating_sub(1);
            }
            direct_moves.clear();
            for (src, dst) in orig_keys.iter().filter(|k| wanted.contains(&k.frame)).zip(moving.iter()) {
                direct_moves.insert(src.frame, dst.frame);
            }
        }
        let slid_map = if slide_breakdowns {
            slide_proportional_breakdowns(&orig_keys, &direct_moves, &wanted, max_frame as u32)
        } else {
            BTreeMap::new()
        };
        let mut slid_keys = Vec::new();
        if !slid_map.is_empty() {
            for k in &orig_keys {
                if let Some(&target) = slid_map.get(&k.frame) {
                    slid_keys.push((k.clone(), target));
                }
            }
            delete_transform_frames(track, |f| slid_map.contains_key(&f));
        }
        let out_frames: Vec<u32> = moving.iter().map(|k| k.frame).collect();
        for k in moving {
            track.set_key(k);
        }
        let mut occupied: BTreeSet<u32> = track.all_transform_key_frames().into_iter().collect();
        place_slid_breakdowns(track, slid_keys, &mut occupied, max_frame as u32);
        let moved_depth = move_depth_keys_by_delta(&mut track.multiplane, &wanted, delta, max_frame);
        track.normalize();
        let key_count = transform_key_count(track);
        doc.sync_legacy_timeline_camera();
        Ok(json!({ "moved": moved, "movedDepth": moved_depth, "frames": out_frames, "keyCount": key_count }))
    })
}

struct CameraKeyEditSpec {
    orig_frame: u32,
    new_frame: u32,
    x: Option<f32>,
    y: Option<f32>,
    zoom: Option<f32>,
    rotation: Option<f32>,
    breakdown: Option<bool>,
    interp: Option<CameraInterp>,
    interp_x: Option<CameraInterp>,
    interp_y: Option<CameraInterp>,
    interp_zoom: Option<CameraInterp>,
    interp_rot: Option<CameraInterp>,
    clear_channel_interps: bool,
}

fn parse_edit_key_spec(cmd: &str, v: &Value, duration: usize) -> Result<CameraKeyEditSpec> {
    req_object(cmd, v)?;
    let orig_frame = req_u32_frame(cmd, v, "origFrame", duration)?;
    let new_frame = if v.get("newFrame").is_some_and(|n| !n.is_null()) {
        req_u32_frame(cmd, v, "newFrame", duration)?
    } else {
        orig_frame
    };
    Ok(CameraKeyEditSpec {
        orig_frame,
        new_frame,
        x: opt_f32(cmd, v, "x", -MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET)?,
        y: opt_f32(cmd, v, "y", -MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET)?,
        zoom: opt_f32(cmd, v, "zoom", MIN_CAMERA_ZOOM, MAX_CAMERA_ZOOM)?,
        rotation: opt_f32(cmd, v, "rotation", -MAX_CAMERA_ROTATION, MAX_CAMERA_ROTATION)?,
        breakdown: opt_bool(cmd, v, "breakdown")?,
        interp: opt_interp(cmd, v, "interp", true)?,
        interp_x: opt_interp(cmd, v, "interpX", false)?,
        interp_y: opt_interp(cmd, v, "interpY", false)?,
        interp_zoom: opt_interp(cmd, v, "interpZoom", false)?,
        interp_rot: opt_interp(cmd, v, "interpRot", false)?,
        clear_channel_interps: opt_bool(cmd, v, "clearChannelInterps")?.unwrap_or(false),
    })
}

fn build_edited_key(track: &CameraTrack, spec: &CameraKeyEditSpec, fps: f32, locks: CameraChannelLocks) -> CameraKey {
    let mut key = track.synthesized_key_at(spec.orig_frame).unwrap_or_else(|| {
        let base = track.eval_base_at(spec.orig_frame as usize, fps);
        CameraKey { frame: spec.orig_frame, x: base.x, y: base.y, zoom: base.zoom, rotation: base.rotation, ..CameraKey::default() }
    });
    key.frame = spec.new_frame;
    if !locks.x && let Some(v) = spec.x {
        key.x = v;
    }
    if !locks.y && let Some(v) = spec.y {
        key.y = v;
    }
    if !locks.zoom && let Some(v) = spec.zoom {
        key.zoom = v;
    }
    if !locks.rotation && let Some(v) = spec.rotation {
        key.rotation = v;
    }
    if let Some(bd) = spec.breakdown {
        key.breakdown = bd;
    }
    if spec.clear_channel_interps {
        key.interp_x = None;
        key.interp_y = None;
        key.interp_zoom = None;
        key.interp_rot = None;
    }
    if let Some(i) = spec.interp {
        key.interp = i;
    }
    if let Some(i) = spec.interp_x {
        key.interp_x = Some(i);
    }
    if let Some(i) = spec.interp_y {
        key.interp_y = Some(i);
    }
    if let Some(i) = spec.interp_zoom {
        key.interp_zoom = Some(i);
    }
    if let Some(i) = spec.interp_rot {
        key.interp_rot = Some(i);
    }
    key.sanitize();
    key
}

fn decollide_edited_frames(edited: &mut [(u32, CameraKey)], max_frame: u32) {
    edited.sort_by_key(|(orig, k)| (k.frame, *orig));
    let mut prev: Option<u32> = None;
    for (_, k) in edited.iter_mut() {
        k.frame = match prev {
            Some(p) => k.frame.max(p.saturating_add(1)),
            None => k.frame,
        };
        prev = Some(k.frame);
    }
    if edited.last().is_some_and(|(_, k)| k.frame > max_frame) {
        let mut limit = max_frame;
        for (_, k) in edited.iter_mut().rev() {
            k.frame = k.frame.min(limit);
            limit = k.frame.saturating_sub(1);
        }
    }
}

fn edit_keys(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.editKeys";
    let obj = req_object(cmd, p)?;
    let (duration, fps) = {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        let tl = st.doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        (tl.duration.max(1), tl.fps)
    };
    let cam_id = opt_camera_id(cmd, p)?;
    let slide_breakdowns = opt_bool(cmd, p, "slideBreakdowns")?.unwrap_or(true);
    let arr = obj.get("edits").and_then(Value::as_array).ok_or_else(|| bad(cmd, "`edits` must be a JSON array"))?;
    if arr.is_empty() {
        return Err(bad(cmd, "`edits` cannot be empty"));
    }
    if arr.len() > MAX_REPORTED_KEYS {
        return Err(bad(cmd, format!("cannot edit more than {MAX_REPORTED_KEYS} keys at once")));
    }
    let mut specs_vec = Vec::with_capacity(arr.len());
    for item in arr {
        specs_vec.push(parse_edit_key_spec(cmd, item, duration)?);
    }
    let locks = resolve_target_doc_cam(s, cam_id).map_or(CameraChannelLocks::default(), |(doc_id, cid)| s.camera_channel_locks(doc_id, cid));
    let max_frame = (duration - 1) as u32;

    s.edit("Edit Camera Keys", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, cmd, cam_id)?;
        if track.locked {
            return Err(bad(cmd, format!("camera `{}` is locked", track.name)));
        }
        let orig_keys = all_synthesized_keys(track);
        let mut edited: Vec<(u32, CameraKey)> = specs_vec
            .iter()
            .map(|sp| (sp.orig_frame, build_edited_key(track, sp, fps, locks)))
            .collect();
        decollide_edited_frames(&mut edited, max_frame);

        let direct_orig_set: BTreeSet<u32> = edited.iter().map(|(orig, _)| *orig).collect();
        let direct_moves: BTreeMap<u32, u32> = edited.iter().map(|(orig, k)| (*orig, k.frame)).collect();
        let slid_map = if slide_breakdowns {
            slide_proportional_breakdowns(&orig_keys, &direct_moves, &direct_orig_set, max_frame)
        } else {
            BTreeMap::new()
        };

        let mut slid_keys = Vec::new();
        for k in &orig_keys {
            if !direct_orig_set.contains(&k.frame)
                && let Some(&target) = slid_map.get(&k.frame)
            {
                slid_keys.push((k.clone(), target));
            }
        }
        delete_transform_frames(track, |f| direct_orig_set.contains(&f) || slid_map.contains_key(&f));

        let out_frames: Vec<u32> = edited.iter().map(|(_, k)| k.frame).collect();
        for (_, k) in edited {
            track.set_key(k);
        }
        let mut occupied: BTreeSet<u32> = track.all_transform_key_frames().into_iter().collect();
        place_slid_breakdowns(track, slid_keys, &mut occupied, max_frame);
        track.normalize();
        let key_count = transform_key_count(track);
        doc.sync_legacy_timeline_camera();
        Ok(json!({ "edited": out_frames.len(), "frames": out_frames, "keyCount": key_count }))
    })
}

fn delete_keys(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.deleteKeys";
    req_object(cmd, p)?;
    let duration = s.active().and_then(|st| st.doc.timeline.as_ref()).map_or(0, |t| t.duration.max(1));
    if duration == 0 {
        return Err(bad(cmd, "no timeline (create one first)"));
    }
    let cam_id = opt_camera_id(cmd, p)?;
    let frames = parse_frame_list(cmd, p, "frames", duration)?;
    let wanted: BTreeSet<u32> = frames.into_iter().collect();

    s.edit("Delete Camera Keyframes", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, cmd, cam_id)?;
        if track.locked {
            return Err(bad(cmd, format!("camera `{}` is locked", track.name)));
        }
        let before = transform_key_count(track);
        delete_transform_frames(track, |f| wanted.contains(&f));
        let deleted = before.saturating_sub(transform_key_count(track));
        let key_count = transform_key_count(track);
        doc.sync_legacy_timeline_camera();
        Ok(json!({ "deleted": deleted, "keyCount": key_count }))
    })
}

fn shared_frame_bounds(keys: &[CameraKey], depth_keys: &[CameraDepthKey]) -> Option<(usize, usize)> {
    let first = match (keys.first().map(|k| k.frame as usize), depth_keys.first().map(|k| k.frame)) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }?;
    let last = match (keys.last().map(|k| k.frame as usize), depth_keys.last().map(|k| k.frame)) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }?;
    Some((first, last))
}

fn duplicate_keys(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.duplicateKeys";
    req_object(cmd, p)?;
    let (duration, fps) = {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        let tl = st.doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        (tl.duration.max(1), tl.fps)
    };
    let cam_id = opt_camera_id(cmd, p)?;
    let frames = parse_frame_list(cmd, p, "frames", duration)?;
    let offset = match p.get("offset").filter(|v| !v.is_null()) {
        Some(v) => v.as_u64().and_then(|n| u32::try_from(n).ok()).filter(|n| *n >= 1).ok_or_else(|| bad(cmd, "`offset` must be >= 1"))?,
        None => 1,
    };
    let max_frame = (duration - 1) as u32;
    let locks = resolve_target_doc_cam(s, cam_id).map_or(CameraChannelLocks::default(), |(doc_id, cid)| s.camera_channel_locks(doc_id, cid));
    let wanted: BTreeSet<u32> = frames.into_iter().collect();

    s.edit("Duplicate Camera Keyframes", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, cmd, cam_id)?;
        if track.locked {
            return Err(bad(cmd, format!("camera `{}` is locked", track.name)));
        }
        let src: Vec<CameraKey> = all_synthesized_keys(track).into_iter().filter(|k| wanted.contains(&k.frame)).collect();
        let src_depth: Vec<CameraDepthKey> = all_synthesized_depth_keys(&track.multiplane)
            .into_iter()
            .filter(|k| u32::try_from(k.frame).is_ok_and(|f| wanted.contains(&f)))
            .collect();
        let Some((first_u, last_u)) = shared_frame_bounds(&src, &src_depth) else {
            return Ok(json!({ "duplicated": 0, "frames": [], "keyCount": transform_key_count(track) }));
        };
        let at_frame_u = last_u.saturating_add(offset as usize);
        let at_frame = u32::try_from(at_frame_u).unwrap_or(u32::MAX);
        let rel: Vec<CameraKey> = src
            .into_iter()
            .map(|mut k| {
                k.frame = k.frame.saturating_sub(first_u as u32);
                k
            })
            .collect();
        let rel_depth: Vec<CameraDepthKey> = src_depth
            .into_iter()
            .map(|mut k| {
                k.frame = k.frame.saturating_sub(first_u);
                k
            })
            .collect();
        let effective = apply_locks_for_paste(track, at_frame, &rel, max_frame, fps, locks);
        let out_frames: Vec<u32> = effective
            .iter()
            .filter_map(|k| {
                let f = at_frame.saturating_add(k.frame);
                (f <= max_frame).then_some(f)
            })
            .collect();
        let duplicated = track.paste_keys(at_frame, &effective, max_frame);
        let duplicated_depth = paste_depth_keys_with_locks(&mut track.multiplane, at_frame_u, &rel_depth, max_frame as usize, locks);
        let key_count = transform_key_count(track);
        let depth_key_count = depth_key_count(&track.multiplane);
        doc.sync_legacy_timeline_camera();
        Ok(json!({
            "duplicated": duplicated,
            "duplicatedDepth": duplicated_depth,
            "frames": out_frames,
            "keyCount": key_count,
            "depthKeyCount": depth_key_count,
        }))
    })
}

fn navigate_to_frame(s: &mut Session, target: usize) -> Result<usize> {
    let st = s.active_mut().ok_or(EngineError::NoDocument)?;
    let generation = photocraft_raster::spill::read_error_generation();
    let mut doc = (*st.doc).clone();
    crate::video_cmds::store(&mut doc);
    if let Some(t) = &mut doc.timeline {
        t.current = target;
        t.clamp();
    }
    crate::video_cmds::sync(&mut doc);
    photocraft_raster::spill::check_since(generation).and_then(|()| doc.scratch_health()).map_err(EngineError::Other)?;
    let before = st.doc.clone();
    st.doc = Arc::new(doc);
    st.revision += 1;
    st.last_damage = crate::layer_multi_cmds::step_damage(&before, &st.doc);
    let actual = st.doc.timeline.as_ref().map_or(target, |t| t.current);
    Ok(actual)
}

fn jump_camera_key(s: &mut Session, p: &Value, forward: bool) -> Result<Value> {
    let cmd = if forward { "animation.camera.nextKey" } else { "animation.camera.prevKey" };
    object_param(cmd, p)?;
    let cam_id = opt_camera_id(cmd, p)?;
    let (cur, target_opt) = {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        let tl = st.doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let max_f = tl.duration.saturating_sub(1);
        let cur = tl.current.min(max_f);
        let track = match (cam_id, &st.doc.cameras) {
            (Some(id), Some(rig)) => rig.camera(id),
            (Some(_), None) => None,
            (None, _) => st.doc.active_camera().or(tl.camera.as_ref()),
        };
        let found = track.and_then(|tr| {
            let iter = tr
                .all_transform_key_frames()
                .into_iter()
                .map(|f| (f as usize).min(max_f))
                .chain(tr.all_depth_key_frames().into_iter().map(|f| (f as usize).min(max_f)))
                .chain(tr.fx_tracks.values().flat_map(|t| t.keys.iter().map(|k| (k.frame as usize).min(max_f))));
            if forward {
                iter.filter(|&f| f > cur).min()
            } else {
                iter.filter(|&f| f < cur).max()
            }
        });
        (cur, found)
    };
    if let Some(target) = target_opt {
        let actual = navigate_to_frame(s, target)?;
        Ok(json!({ "frame": actual, "moved": true }))
    } else {
        Ok(json!({ "frame": cur, "moved": false }))
    }
}

fn set_locks(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.setLocks";
    req_object(cmd, p)?;
    let cam_id = opt_camera_id(cmd, p)?;
    let lock_x = opt_bool(cmd, p, "lockX")?;
    let lock_y = opt_bool(cmd, p, "lockY")?;
    let lock_zoom = opt_bool(cmd, p, "lockZoom")?;
    let lock_rot = opt_bool(cmd, p, "lockRot")?;
    let lock_cam_z = opt_bool(cmd, p, "lockCamZ")?;
    let lock_focus_z = opt_bool(cmd, p, "lockFocusZ")?;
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
    if let Some(b) = lock_cam_z {
        locks.cam_z = b;
    }
    if let Some(b) = lock_focus_z {
        locks.focus_z = b;
    }
    s.set_camera_channel_locks(doc_id, resolved_cam_id, locks);
    Ok(json!({ "cameraId": resolved_cam_id.0, "locks": locks }))
}

fn parse_single_impact_shake(cmd: &str, v: &Value, duration: usize, label: &str) -> Result<ImpactShake> {
    v.as_object().ok_or_else(|| bad(cmd, format!("`{label}` must be a JSON object")))?;
    let start_frame = req_u32_frame(cmd, v, "startFrame", duration)?;
    let duration_frames = v
        .get("durationFrames")
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok())
        .filter(|n| (1..=10_000).contains(n))
        .ok_or_else(|| bad(cmd, format!("`{label}.durationFrames` must be 1..=10000")))?;
    let intensity = opt_f32(cmd, v, "intensity", 0.0, 5_000.0)?.ok_or_else(|| bad(cmd, format!("missing `{label}.intensity`")))?;
    let decay = opt_f32(cmd, v, "decay", 0.0, 20.0)?.ok_or_else(|| bad(cmd, format!("missing `{label}.decay`")))?;
    let seed = match v.get("seed").filter(|x| !x.is_null()) {
        Some(x) => x.as_u64().ok_or_else(|| bad(cmd, format!("`{label}.seed` must be an unsigned integer")))?,
        None => 7,
    };
    let mut imp = ImpactShake { id: 0, start_frame, duration_frames, intensity, decay, seed };
    imp.sanitize();
    Ok(imp)
}

fn parse_preset_impact_shakes(cmd: &str, p: &Value, duration: usize) -> Result<Vec<ImpactShake>> {
    let mut out = Vec::new();
    if let Some(v) = p.get("impactShake").filter(|v| !v.is_null()) {
        out.push(parse_single_impact_shake(cmd, v, duration, "impactShake")?);
    }
    if let Some(v) = p.get("impactShakes").filter(|v| !v.is_null()) {
        let arr = v.as_array().ok_or_else(|| bad(cmd, "`impactShakes` must be a JSON array"))?;
        if arr.len().saturating_add(out.len()) > MAX_IMPACT_SHAKES {
            return Err(bad(cmd, format!("cannot apply more than {MAX_IMPACT_SHAKES} impact shakes at once")));
        }
        for item in arr {
            out.push(parse_single_impact_shake(cmd, item, duration, "impactShakes[]")?);
        }
    }
    Ok(out)
}

fn parse_preset_keys(cmd: &str, obj: &serde_json::Map<String, Value>, max_frame: u32) -> Result<Vec<CameraKey>> {
    let arr = obj.get("keys").and_then(Value::as_array).ok_or_else(|| bad(cmd, "`keys` must be a JSON array"))?;
    if arr.is_empty() {
        return Err(bad(cmd, "`keys` cannot be empty"));
    }
    if arr.len() > MAX_REPORTED_KEYS {
        return Err(bad(cmd, format!("cannot apply more than {MAX_REPORTED_KEYS} keys at once")));
    }
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        out.push(parse_key_object(cmd, item, max_frame)?);
    }
    Ok(out)
}

fn apply_locks_for_preset(track: &CameraTrack, keys: &[CameraKey], fps: f32, locks: CameraChannelLocks) -> Vec<CameraKey> {
    let mut out = Vec::with_capacity(keys.len());
    for src in keys {
        let mut k = src.clone();
        if locks.any() {
            let base = track.eval_base_at(k.frame as usize, fps);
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
        }
        k.sanitize();
        out.push(k);
    }
    out
}

fn apply_preset(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.applyPreset";
    let obj = req_object(cmd, p)?;
    let (duration, fps) = {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        let tl = st.doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        (tl.duration.max(1), tl.fps)
    };
    let cam_id = opt_camera_id(cmd, p)?;
    let start_frame = req_u32_frame(cmd, p, "startFrame", duration)?;
    let end_frame = req_u32_frame(cmd, p, "endFrame", duration)?;
    if end_frame < start_frame {
        return Err(bad(cmd, "`endFrame` must be >= `startFrame`"));
    }
    let replace_range = opt_bool(cmd, p, "replaceRange")?.unwrap_or(true);
    let enable_camera = opt_bool(cmd, p, "enableCamera")?.unwrap_or(true);
    let max_frame = (duration - 1) as u32;
    let parsed_keys = parse_preset_keys(cmd, obj, max_frame)?;
    let parsed_shakes = parse_preset_impact_shakes(cmd, p, duration)?;
    let preset_25d = parse_preset_25d(cmd, p, duration)?;
    let locks = resolve_target_doc_cam(s, cam_id).map_or(CameraChannelLocks::default(), |(doc_id, cid)| s.camera_channel_locks(doc_id, cid));

    s.edit("Apply Camera Preset", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, cmd, cam_id)?;
        if track.locked {
            return Err(bad(cmd, format!("camera `{}` is locked", track.name)));
        }
        let prepared = apply_locks_for_preset(track, &parsed_keys, fps, locks);
        if enable_camera {
            track.enabled = true;
        }
        if replace_range {
            delete_transform_frames(track, |f| (start_frame..=end_frame).contains(&f));
            track.impact_shakes.retain(|imp| !(start_frame..=end_frame).contains(&imp.start_frame));
        }
        let applied_keys = prepared.len();
        for k in prepared {
            track.set_key(k);
        }
        let mut next_id = track.impact_shakes.iter().map(|i| i.id).max().unwrap_or(0);
        for mut imp in parsed_shakes {
            if track.impact_shakes.len() >= MAX_IMPACT_SHAKES {
                break;
            }
            next_id = next_id.saturating_add(1);
            imp.id = next_id;
            imp.sanitize();
            track.impact_shakes.push(imp);
        }
        apply_preset_25d(&mut track.multiplane, &preset_25d, (start_frame as usize, end_frame as usize), replace_range, locks);
        track.normalize();
        let id = track.id.0;
        let key_count = transform_key_count(track);
        let depth_key_count = depth_key_count(&track.multiplane);
        doc.sync_legacy_timeline_camera();
        Ok(json!({
            "cameraId": id,
            "appliedKeys": applied_keys,
            "startFrame": start_frame,
            "endFrame": end_frame,
            "keyCount": key_count,
            "depthKeyCount": depth_key_count,
        }))
    })
}

fn split_track_at_frame(track: &mut CameraTrack, frame: u32, _fps: f32) -> bool {
    track.ensure_migrated();
    if track.has_any_key_at(frame) {
        return true;
    }
    let keyed: Vec<CameraTransformChannelId> = CameraTransformChannelId::TWO_D
        .into_iter()
        .filter(|&ch| track.channel_track(ch).is_some())
        .collect();
    if keyed.is_empty() {
        for ch in CameraTransformChannelId::TWO_D {
            track.insert_channel_key_preserving_curve(ch, frame, CameraInterp::Linear);
        }
    } else {
        for ch in keyed {
            track.insert_channel_key_preserving_curve(ch, frame, CameraInterp::Linear);
        }
    }
    track.normalize();
    false
}

fn split_depth_track_at_frame(mp: &mut CameraMultiplane, frame: usize) -> bool {
    mp.ensure_depth_migrated();
    let f = frame.min(u32::MAX as usize) as u32;
    let has_any = !mp.cam_z_track.is_empty() || !mp.focus_z_track.is_empty();
    let already = mp.cam_z_track.key_at(f).is_some() || mp.focus_z_track.key_at(f).is_some();
    if !has_any || already {
        return true;
    }
    if !mp.cam_z_track.is_empty() {
        mp.cam_z_track
            .insert_key_preserving_curve(f, mp.cam_z, 0.0, -MAX_DEPTH_Z, MAX_DEPTH_Z, false, CameraInterp::Linear);
    }
    if !mp.focus_z_track.is_empty() {
        mp.focus_z_track
            .insert_key_preserving_curve(f, mp.dof.focus_z, 0.0, -MAX_DEPTH_Z, MAX_DEPTH_Z, false, CameraInterp::Linear);
    }
    mp.normalize();
    false
}

fn split_at(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.splitAt";
    object_param(cmd, p)?;
    let (duration, cur_playhead, fps) = {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        let tl = st.doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        (tl.duration.max(1), tl.current, tl.fps)
    };
    let frame = frame_param(cmd, p, "frame", duration, cur_playhead)? as u32;
    let cam_id = opt_camera_id(cmd, p)?;

    {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        let track_opt = match (cam_id, &st.doc.cameras) {
            (Some(id), Some(rig)) => match rig.camera(id) {
                Some(t) => Some(t),
                None => return Err(bad(cmd, format!("no camera with id {}", id.0))),
            },
            (Some(_), None) => None,
            (None, _) => st.doc.active_camera().or_else(|| st.doc.timeline.as_ref().and_then(|t| t.camera.as_ref())),
        };
        if let Some(tr) = track_opt {
            if tr.locked {
                return Err(bad(cmd, format!("camera `{}` is locked", tr.name)));
            }
            let already_2d = tr.has_any_key_at(frame);
            let depth_frames = tr.all_depth_key_frames();
            let already_depth = depth_frames.is_empty() || depth_frames.binary_search(&frame).is_ok();
            if already_2d && already_depth {
                return Ok(json!({
                    "cameraId": tr.id.0,
                    "frame": frame,
                    "keyCount": transform_key_count(tr),
                    "alreadyKeyed": true,
                }));
            }
        }
    }

    s.edit("Split Camera Motion", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, cmd, cam_id)?;
        if track.locked {
            return Err(bad(cmd, format!("camera `{}` is locked", track.name)));
        }
        let already_2d = split_track_at_frame(track, frame, fps);
        let already_depth = split_depth_track_at_frame(&mut track.multiplane, frame as usize);
        let already = already_2d && already_depth;
        let id = track.id.0;
        let key_count = transform_key_count(track);
        let depth_key_count = depth_key_count(&track.multiplane);
        doc.sync_legacy_timeline_camera();
        Ok(json!({
            "cameraId": id,
            "frame": frame,
            "keyCount": key_count,
            "depthKeyCount": depth_key_count,
            "alreadyKeyed": already,
        }))
    })
}

fn remap_span_keys(inside: &mut [CameraKey], start_frame: u32, end_frame: u32, new_start: u32, new_end: u32) {
    let old_span = f64::from(end_frame.saturating_sub(start_frame)).max(1.0);
    let new_span = f64::from(new_end.saturating_sub(new_start)).max(1.0);
    for k in inside.iter_mut() {
        let ratio = f64::from(k.frame.saturating_sub(start_frame)) / old_span;
        let raw = (f64::from(new_start) + ratio * new_span)
            .round()
            .clamp(f64::from(new_start), f64::from(new_end)) as u32;
        k.frame = raw;
    }
    let slots = new_end.saturating_sub(new_start).saturating_add(1) as usize;
    if inside.len() <= slots {
        let mut prev: Option<u32> = None;
        for k in inside.iter_mut() {
            k.frame = match prev {
                Some(p) => k.frame.max(p.saturating_add(1)),
                None => k.frame,
            };
            prev = Some(k.frame);
        }
        if inside.last().is_some_and(|k| k.frame > new_end) {
            let mut limit = new_end;
            for k in inside.iter_mut().rev() {
                k.frame = k.frame.min(limit);
                limit = k.frame.saturating_sub(1);
            }
        }
    }
}

fn remap_span_shakes(shakes: &mut [ImpactShake], old_range: (u32, u32), new_range: (u32, u32), max_frame: u32) {
    let (start_frame, end_frame) = old_range;
    let (new_start, new_end) = new_range;
    let old_span = f64::from(end_frame.saturating_sub(start_frame)).max(1.0);
    let new_span = f64::from(new_end.saturating_sub(new_start)).max(1.0);
    let scale = new_span / old_span;
    for imp in shakes.iter_mut() {
        if (start_frame..=end_frame).contains(&imp.start_frame) {
            let rel = f64::from(imp.start_frame - start_frame) / old_span;
            imp.start_frame = (f64::from(new_start) + rel * new_span).round().clamp(0.0, f64::from(max_frame)) as u32;
            imp.duration_frames = ((f64::from(imp.duration_frames) * scale).round() as u32).clamp(1, 10_000);
            imp.sanitize();
        }
    }
}

fn remap_span_depth_keys(inside: &mut [CameraDepthKey], start_frame: usize, end_frame: usize, new_start: usize, new_end: usize) {
    let old_span = (end_frame.saturating_sub(start_frame) as f64).max(1.0);
    let new_span = (new_end.saturating_sub(new_start) as f64).max(1.0);
    for k in inside.iter_mut() {
        let ratio = (k.frame.saturating_sub(start_frame) as f64) / old_span;
        let raw = (new_start as f64 + ratio * new_span)
            .round()
            .clamp(new_start as f64, new_end as f64) as usize;
        k.frame = raw;
    }
    let slots = new_end.saturating_sub(new_start).saturating_add(1);
    if inside.len() <= slots {
        let mut prev: Option<usize> = None;
        for k in inside.iter_mut() {
            k.frame = match prev {
                Some(p) => k.frame.max(p.saturating_add(1)),
                None => k.frame,
            };
            prev = Some(k.frame);
        }
        if inside.last().is_some_and(|k| k.frame > new_end) {
            let mut limit = new_end;
            for k in inside.iter_mut().rev() {
                k.frame = k.frame.min(limit);
                limit = k.frame.saturating_sub(1);
            }
        }
    }
}

fn trim_span(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.trimSpan";
    req_object(cmd, p)?;
    let duration = s.active().and_then(|st| st.doc.timeline.as_ref()).map_or(0, |t| t.duration.max(1));
    if duration == 0 {
        return Err(bad(cmd, "no timeline (create one first)"));
    }
    let cam_id = opt_camera_id(cmd, p)?;
    let start_frame = req_u32_frame(cmd, p, "startFrame", duration)?;
    let end_frame = req_u32_frame(cmd, p, "endFrame", duration)?;
    let new_start = req_u32_frame(cmd, p, "newStartFrame", duration)?;
    let new_end = req_u32_frame(cmd, p, "newEndFrame", duration)?;
    if start_frame >= end_frame {
        return Err(bad(cmd, "`startFrame` must be less than `endFrame`"));
    }
    if new_start >= new_end {
        return Err(bad(cmd, "`newStartFrame` must be less than `newEndFrame`"));
    }
    let max_frame = (duration - 1) as u32;

    s.edit("Trim Camera Clip Span", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, cmd, cam_id)?;
        if track.locked {
            return Err(bad(cmd, format!("camera `{}` is locked", track.name)));
        }
        let mut inside: Vec<CameraKey> = all_synthesized_keys(track)
            .into_iter()
            .filter(|k| (start_frame..=end_frame).contains(&k.frame))
            .collect();
        let (start_u, end_u) = (start_frame as usize, end_frame as usize);
        let (new_start_u, new_end_u) = (new_start as usize, new_end as usize);
        let mut inside_depth: Vec<CameraDepthKey> = all_synthesized_depth_keys(&track.multiplane)
            .into_iter()
            .filter(|k| (start_u..=end_u).contains(&k.frame))
            .collect();
        if inside.len() < 2 && inside_depth.len() < 2 {
            return Err(bad(cmd, "target span must contain at least 2 keyframes"));
        }
        delete_transform_frames(track, |f| (start_frame..=end_frame).contains(&f) || (new_start..=new_end).contains(&f));
        delete_depth_frames(&mut track.multiplane, |f| (start_u..=end_u).contains(&f) || (new_start_u..=new_end_u).contains(&f));
        let moved_keys = inside.len();
        if !inside.is_empty() {
            remap_span_keys(&mut inside, start_frame, end_frame, new_start, new_end);
            for k in inside {
                track.set_key(k);
            }
        }
        let moved_depth_keys = inside_depth.len();
        if !inside_depth.is_empty() {
            remap_span_depth_keys(&mut inside_depth, start_u, end_u, new_start_u, new_end_u);
            for k in inside_depth {
                track.multiplane.set_depth_key(k);
            }
        }
        remap_span_shakes(&mut track.impact_shakes, (start_frame, end_frame), (new_start, new_end), max_frame);
        track.normalize();
        let id = track.id.0;
        let key_count = transform_key_count(track);
        let depth_key_count = depth_key_count(&track.multiplane);
        doc.sync_legacy_timeline_camera();
        Ok(json!({
            "cameraId": id,
            "movedKeys": moved_keys,
            "movedDepthKeys": moved_depth_keys,
            "startFrame": new_start,
            "endFrame": new_end,
            "keyCount": key_count,
            "depthKeyCount": depth_key_count,
        }))
    })
}

fn layer_bounds_at_frame(layer: &photocraft_doc::Layer, frame: usize, depth: usize) -> Option<photocraft_geom::Rect> {
    if depth > photocraft_doc::MAX_GROUP_DEPTH {
        return None;
    }
    if let Some(video) = &layer.video {
        return video.frame(frame).map(photocraft_raster::Surface::content_bounds).filter(|r| !r.is_empty());
    }
    match &layer.content {
        photocraft_doc::LayerContent::Raster(s) => {
            let r = s.content_bounds();
            (!r.is_empty()).then_some(r)
        }
        photocraft_doc::LayerContent::Text(t) => t.cache.as_ref().map(|s| s.content_bounds()).filter(|r| !r.is_empty()),
        photocraft_doc::LayerContent::Shape(sh) => sh.cache.as_ref().map(|s| s.content_bounds()).filter(|r| !r.is_empty()),
        photocraft_doc::LayerContent::Smart(sm) => sm.cache.as_ref().map(|s| s.content_bounds()).filter(|r| !r.is_empty()),
        photocraft_doc::LayerContent::Group(g) => {
            let mut acc = photocraft_geom::Rect::EMPTY;
            for child in &g.children {
                if let Some(r) = layer_bounds_at_frame(child, frame, depth + 1) {
                    acc = acc.union(&r);
                }
            }
            (!acc.is_empty()).then_some(acc)
        }
        photocraft_doc::LayerContent::Adjustment(_) | photocraft_doc::LayerContent::Fill(_) => None,
    }
}

fn bidirectional_ema(vals: &[f64], smoothing: f32) -> Vec<f64> {
    let n = vals.len();
    if n <= 1 || !smoothing.is_finite() || smoothing <= 1e-6 {
        return vals.to_vec();
    }
    let alpha = (1.0 - f64::from(smoothing.clamp(0.0, 0.95))).clamp(0.05, 1.0);
    let mut fwd = vec![0.0_f64; n];
    fwd[0] = vals[0];
    for i in 1..n {
        fwd[i] = alpha * vals[i] + (1.0 - alpha) * fwd[i - 1];
    }
    let mut bwd = vec![0.0_f64; n];
    bwd[n - 1] = vals[n - 1];
    for i in (0..n - 1).rev() {
        bwd[i] = alpha * vals[i] + (1.0 - alpha) * bwd[i + 1];
    }
    (0..n).map(|i| 0.5 * (fwd[i] + bwd[i])).collect()
}

struct FollowLayerParams {
    cam_id: Option<CameraId>,
    layer_id: photocraft_doc::LayerId,
    start_frame: u32,
    end_frame: u32,
    step: u32,
    smoothing: f32,
    padding: f32,
    track_zoom: bool,
    replace_range: bool,
    fps: f32,
    locks: CameraChannelLocks,
}

fn parse_follow_layer_params(s: &Session, cmd: &str, p: &Value) -> Result<FollowLayerParams> {
    req_object(cmd, p)?;
    let st = s.active().ok_or(EngineError::NoDocument)?;
    let tl = st.doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
    let duration = tl.duration.max(1);
    let fps = tl.fps;
    let cam_id = opt_camera_id(cmd, p)?;
    let layer_id = match p.get("layer") {
        None | Some(Value::Null) => st.selected_layers().first().copied().ok_or_else(|| bad(cmd, "no active layer"))?,
        Some(v) => {
            let n = v.as_u64().filter(|x| *x > 0).ok_or_else(|| bad(cmd, "`layer` must be a positive layer id"))?;
            photocraft_doc::LayerId(n)
        }
    };
    if st.doc.layer(layer_id).is_none() {
        return Err(EngineError::NoLayer(layer_id));
    }
    let start_frame = req_u32_frame(cmd, p, "startFrame", duration)?;
    let end_frame = req_u32_frame(cmd, p, "endFrame", duration)?;
    if end_frame < start_frame {
        return Err(bad(cmd, "`endFrame` must be >= `startFrame`"));
    }
    let max_step = photocraft_doc::video::MAX_STEP;
    let step = match p.get("step").filter(|v| !v.is_null()) {
        Some(v) => v
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .filter(|n| (1..=max_step).contains(n))
            .ok_or_else(|| bad(cmd, format!("`step` must be an integer in 1..={max_step}")))?,
        None => 2,
    };
    let smoothing = opt_f32(cmd, p, "smoothing", 0.0, 0.95)?.unwrap_or(0.45);
    let padding = opt_f32(cmd, p, "padding", 1.0, 3.0)?.unwrap_or(1.20);
    let track_zoom = opt_bool(cmd, p, "trackZoom")?.unwrap_or(false);
    let replace_range = opt_bool(cmd, p, "replaceRange")?.unwrap_or(true);
    let locks = resolve_target_doc_cam(s, cam_id).map_or(CameraChannelLocks::default(), |(doc_id, cid)| s.camera_channel_locks(doc_id, cid));
    Ok(FollowLayerParams {
        cam_id,
        layer_id,
        start_frame,
        end_frame,
        step,
        smoothing,
        padding,
        track_zoom,
        replace_range,
        fps,
        locks,
    })
}

fn collect_follow_samples(
    doc: &photocraft_doc::Document,
    layer: &photocraft_doc::Layer,
    aspect_preset: CameraAspectPreset,
    fp: &FollowLayerParams,
) -> Vec<(u32, f64, f64, f64)> {
    let dw = f64::from(doc.size.width.max(1));
    let dh = f64::from(doc.size.height.max(1));
    let (ap_w, ap_h) = aspect_preset.aperture_size_in_doc(doc.size);
    let pad = f64::from(fp.padding).max(1.0);
    let mut out = Vec::new();
    let mut f = fp.start_frame;
    while f <= fp.end_frame && out.len() < MAX_REPORTED_KEYS {
        if let Some(r) = layer_bounds_at_frame(layer, f as usize, 0) {
            let cx = (f64::from(r.x0) + f64::from(r.x1)) * 0.5;
            let cy = (f64::from(r.y0) + f64::from(r.y1)) * 0.5;
            let x = (cx - dw * 0.5).clamp(-f64::from(MAX_CAMERA_OFFSET), f64::from(MAX_CAMERA_OFFSET));
            let y = (cy - dh * 0.5).clamp(-f64::from(MAX_CAMERA_OFFSET), f64::from(MAX_CAMERA_OFFSET));
            let tw = f64::from(r.width().max(1)) * pad;
            let th = f64::from(r.height().max(1)) * pad;
            let z = (ap_w / tw).min(ap_h / th).clamp(f64::from(MIN_CAMERA_ZOOM), f64::from(MAX_CAMERA_ZOOM));
            out.push((f, x, y, z));
        }
        if f == fp.end_frame {
            break;
        }
        let next = f.saturating_add(fp.step);
        f = if next > fp.end_frame { fp.end_frame } else { next };
    }
    out
}

fn build_followed_keys(track: &CameraTrack, samples: &[(u32, f64, f64, f64)], fp: &FollowLayerParams) -> Vec<CameraKey> {
    let raw_x: Vec<f64> = samples.iter().map(|s| s.1).collect();
    let raw_y: Vec<f64> = samples.iter().map(|s| s.2).collect();
    let raw_ln_z: Vec<f64> = samples.iter().map(|s| s.3.max(f64::from(MIN_CAMERA_ZOOM)).ln()).collect();
    let sx = bidirectional_ema(&raw_x, fp.smoothing);
    let sy = bidirectional_ema(&raw_y, fp.smoothing);
    let slz = bidirectional_ema(&raw_ln_z, fp.smoothing);

    let last_idx = samples.len().saturating_sub(1);
    let mut keys = Vec::with_capacity(samples.len());
    for (i, &(frame, _, _, _)) in samples.iter().enumerate() {
        let base = track.eval_base_at(frame as usize, fp.fps);
        let x = if fp.locks.x {
            base.x
        } else {
            (sx.get(i).copied().unwrap_or(f64::from(base.x)) as f32).clamp(-MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET)
        };
        let y = if fp.locks.y {
            base.y
        } else {
            (sy.get(i).copied().unwrap_or(f64::from(base.y)) as f32).clamp(-MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET)
        };
        let zoom = if fp.locks.zoom || !fp.track_zoom {
            base.zoom
        } else {
            (slz.get(i).copied().unwrap_or_else(|| f64::from(base.zoom).ln()).exp() as f32).clamp(MIN_CAMERA_ZOOM, MAX_CAMERA_ZOOM)
        };
        let interp = if i < last_idx { CameraInterp::EaseInOut } else { CameraInterp::Linear };
        let mut key = CameraKey { frame, x, y, zoom, rotation: base.rotation, interp, ..CameraKey::default() };
        key.sanitize();
        keys.push(key);
    }
    keys
}

fn follow_layer(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.followLayer";
    let fp = parse_follow_layer_params(s, cmd, p)?;

    s.edit("Auto-Follow Layer with 2D Camera", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let layer_clone = doc.layer(fp.layer_id).ok_or(EngineError::NoLayer(fp.layer_id))?.clone();
        let aspect_preset = match (fp.cam_id, &doc.cameras) {
            (Some(id), Some(rig)) => rig.camera(id).map_or(CameraAspectPreset::MatchCanvas, |c| c.aspect_preset),
            (None, Some(rig)) => rig.active_camera().map_or(CameraAspectPreset::MatchCanvas, |c| c.aspect_preset),
            _ => CameraAspectPreset::MatchCanvas,
        };
        let samples = collect_follow_samples(doc, &layer_clone, aspect_preset, &fp);
        if samples.is_empty() {
            return Err(bad(cmd, "target layer has no drawable content in the requested range"));
        }
        let track = target_camera_mut(doc, cmd, fp.cam_id)?;
        if track.locked {
            return Err(bad(cmd, format!("camera `{}` is locked", track.name)));
        }
        let keys = build_followed_keys(track, &samples, &fp);
        track.enabled = true;
        if fp.replace_range {
            delete_transform_frames(track, |f| (fp.start_frame..=fp.end_frame).contains(&f));
        }
        let generated_keys = keys.len();
        for k in keys {
            track.set_key(k);
        }
        track.normalize();
        let id = track.id.0;
        let key_count = transform_key_count(track);
        doc.sync_legacy_timeline_camera();
        Ok(json!({
            "cameraId": id,
            "layerId": fp.layer_id.0,
            "keyCount": key_count,
            "generatedKeys": generated_keys,
        }))
    })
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

fn opt_rgb(cmd: &str, p: &Value, key: &str) -> Result<Option<[f32; 3]>> {
    let Some(v) = p.get(key).filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let arr = v.as_array().filter(|a| a.len() == 3).ok_or_else(|| bad(cmd, format!("`{key}` must be [r, g, b]")))?;
    let mut rgb = [0.0_f32; 3];
    for (idx, dst) in rgb.iter_mut().enumerate() {
        let ch = arr
            .get(idx)
            .and_then(Value::as_f64)
            .filter(|n| n.is_finite())
            .map(|n| n as f32)
            .filter(|n| n.is_finite() && (0.0..=1.0).contains(n))
            .ok_or_else(|| bad(cmd, format!("`{key}[{idx}]` must be a finite number in 0.0..=1.0")))?;
        *dst = ch;
    }
    Ok(Some(rgb))
}

#[derive(Clone, Copy, Default)]
struct DofPatch {
    enabled: Option<bool>,
    focus_z: Option<f32>,
    focus_band: Option<f32>,
    aperture: Option<f32>,
    max_blur_radius: Option<f32>,
}

fn parse_dof_patch(cmd: &str, v: &Value) -> Result<DofPatch> {
    v.as_object().ok_or_else(|| bad(cmd, "`dof` must be a JSON object"))?;
    Ok(DofPatch {
        enabled: opt_bool(cmd, v, "enabled")?,
        focus_z: opt_f32(cmd, v, "focusZ", -MAX_DEPTH_Z, MAX_DEPTH_Z)?,
        focus_band: opt_f32(cmd, v, "focusBand", 0.0, MAX_DEPTH_Z)?,
        aperture: opt_f32(cmd, v, "aperture", 0.0, MAX_DOF_APERTURE)?,
        max_blur_radius: opt_f32(cmd, v, "maxBlurRadius", 0.0, MAX_DOF_BLUR_RADIUS)?,
    })
}

fn apply_dof_patch(dof: &mut CameraDof, patch: &DofPatch) {
    if let Some(b) = patch.enabled {
        dof.enabled = b;
    }
    if let Some(v) = patch.focus_z {
        dof.focus_z = v;
    }
    if let Some(v) = patch.focus_band {
        dof.focus_band = v;
    }
    if let Some(v) = patch.aperture {
        dof.aperture = v;
    }
    if let Some(v) = patch.max_blur_radius {
        dof.max_blur_radius = v;
    }
    dof.sanitize();
}

#[derive(Clone, Copy, Default)]
struct HazePatch {
    enabled: Option<bool>,
    start_z: Option<f32>,
    end_z: Option<f32>,
    density: Option<f32>,
    color_rgb: Option<[f32; 3]>,
}

fn parse_haze_patch(cmd: &str, v: &Value) -> Result<HazePatch> {
    v.as_object().ok_or_else(|| bad(cmd, "`haze` must be a JSON object"))?;
    Ok(HazePatch {
        enabled: opt_bool(cmd, v, "enabled")?,
        start_z: opt_f32(cmd, v, "startZ", -MAX_DEPTH_Z, MAX_DEPTH_Z)?,
        end_z: opt_f32(cmd, v, "endZ", -MAX_DEPTH_Z, MAX_DEPTH_Z)?,
        density: opt_f32(cmd, v, "density", 0.0, 1.0)?,
        color_rgb: opt_rgb(cmd, v, "colorRgb")?,
    })
}

fn apply_haze_patch(haze: &mut CameraHaze, patch: &HazePatch) {
    if let Some(b) = patch.enabled {
        haze.enabled = b;
    }
    if let Some(v) = patch.start_z {
        haze.start_z = v;
    }
    if let Some(v) = patch.end_z {
        haze.end_z = v;
    }
    if let Some(v) = patch.density {
        haze.density = v;
    }
    if let Some(rgb) = patch.color_rgb {
        haze.color_rgb = rgb;
    }
    haze.sanitize();
}

#[derive(Clone, Copy, Default)]
struct MultiplanePatch {
    enabled: Option<bool>,
    focal_length_mm: Option<f32>,
    near_clip: Option<f32>,
    cam_z: Option<f32>,
    dof: Option<DofPatch>,
    haze: Option<HazePatch>,
}

fn parse_multiplane_patch(cmd: &str, p: &Value) -> Result<MultiplanePatch> {
    req_object(cmd, p)?;
    let dof = match p.get("dof").filter(|v| !v.is_null()) {
        Some(v) => Some(parse_dof_patch(cmd, v)?),
        None => None,
    };
    let haze = match p.get("haze").filter(|v| !v.is_null()) {
        Some(v) => Some(parse_haze_patch(cmd, v)?),
        None => None,
    };
    Ok(MultiplanePatch {
        enabled: opt_bool(cmd, p, "enabled")?,
        focal_length_mm: opt_f32(cmd, p, "focalLengthMm", MIN_FOCAL_LENGTH_MM, MAX_FOCAL_LENGTH_MM)?,
        near_clip: opt_f32(cmd, p, "nearClip", MIN_NEAR_CLIP, MAX_NEAR_CLIP)?,
        cam_z: opt_f32(cmd, p, "camZ", -MAX_DEPTH_Z, MAX_DEPTH_Z)?,
        dof,
        haze,
    })
}

fn apply_multiplane_patch(mp: &mut CameraMultiplane, patch: &MultiplanePatch) {
    if let Some(b) = patch.enabled {
        mp.enabled = b;
    }
    if let Some(v) = patch.focal_length_mm {
        mp.focal_length_mm = v;
    }
    if let Some(v) = patch.near_clip {
        mp.near_clip = v;
    }
    if let Some(v) = patch.cam_z {
        mp.cam_z = v;
    }
    if let Some(dof) = &patch.dof {
        apply_dof_patch(&mut mp.dof, dof);
    }
    if let Some(haze) = &patch.haze {
        apply_haze_patch(&mut mp.haze, haze);
    }
}

struct PresetDepthKeySpec {
    frame: usize,
    cam_z: Option<f32>,
    focus_z: Option<f32>,
    interp: Option<CameraInterp>,
    interp_cam_z: Option<CameraInterp>,
    interp_focus_z: Option<CameraInterp>,
}

struct Preset25dPatch {
    enable_multiplane: Option<bool>,
    dof: Option<DofPatch>,
    haze: Option<HazePatch>,
    depth_keys: Option<Vec<PresetDepthKeySpec>>,
}

fn parse_preset_depth_key(cmd: &str, v: &Value, duration: usize) -> Result<PresetDepthKeySpec> {
    req_object(cmd, v)?;
    let frame = req_u32_frame(cmd, v, "frame", duration)? as usize;
    Ok(PresetDepthKeySpec {
        frame,
        cam_z: opt_f32(cmd, v, "camZ", -MAX_DEPTH_Z, MAX_DEPTH_Z)?,
        focus_z: opt_f32(cmd, v, "focusZ", -MAX_DEPTH_Z, MAX_DEPTH_Z)?,
        interp: opt_interp(cmd, v, "interp", true)?,
        interp_cam_z: opt_interp(cmd, v, "interpCamZ", false)?,
        interp_focus_z: opt_interp(cmd, v, "interpFocusZ", false)?,
    })
}

fn parse_preset_25d(cmd: &str, p: &Value, duration: usize) -> Result<Preset25dPatch> {
    let enable_multiplane = opt_bool(cmd, p, "enableMultiplane")?;
    let dof = match p.get("dof").filter(|v| !v.is_null()) {
        Some(v) => Some(parse_dof_patch(cmd, v)?),
        None => None,
    };
    let haze = match p.get("haze").filter(|v| !v.is_null()) {
        Some(v) => Some(parse_haze_patch(cmd, v)?),
        None => None,
    };
    let depth_keys = match p.get("depthKeys").filter(|v| !v.is_null()) {
        Some(v) => {
            let arr = v.as_array().ok_or_else(|| bad(cmd, "`depthKeys` must be a JSON array"))?;
            if arr.len() > MAX_REPORTED_KEYS {
                return Err(bad(cmd, format!("cannot apply more than {MAX_REPORTED_KEYS} depth keys at once")));
            }
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                out.push(parse_preset_depth_key(cmd, item, duration)?);
            }
            Some(out)
        }
        None => None,
    };
    Ok(Preset25dPatch { enable_multiplane, dof, haze, depth_keys })
}

fn prepare_preset_depth_keys(
    mp: &CameraMultiplane,
    specs: &[PresetDepthKeySpec],
    dof_patch: Option<&DofPatch>,
    locks: CameraChannelLocks,
) -> Vec<CameraDepthKey> {
    let mut out = Vec::with_capacity(specs.len());
    for sp in specs {
        let base: CameraDepthPose = mp.eval_depth_at(sp.frame);
        let cam_z = if locks.cam_z { base.cam_z } else { sp.cam_z.unwrap_or(base.cam_z) };
        let focus_z = if locks.focus_z {
            base.focus_z
        } else {
            sp.focus_z.or_else(|| dof_patch.and_then(|d| d.focus_z)).unwrap_or(base.focus_z)
        };
        let mut k = CameraDepthKey {
            frame: sp.frame,
            cam_z,
            focus_z,
            interp: sp.interp.unwrap_or_else(|| CameraDepthKey::default().interp),
            interp_cam_z: sp.interp_cam_z,
            interp_focus_z: sp.interp_focus_z,
        };
        k.sanitize();
        out.push(k);
    }
    out
}

fn apply_preset_25d(
    mp: &mut CameraMultiplane,
    patch: &Preset25dPatch,
    range: (usize, usize),
    replace_range: bool,
    locks: CameraChannelLocks,
) {
    let prepared_depth = patch
        .depth_keys
        .as_ref()
        .map(|specs| prepare_preset_depth_keys(mp, specs, patch.dof.as_ref(), locks));
    if let Some(b) = patch.enable_multiplane {
        mp.enabled = b;
    }
    if let Some(dof) = &patch.dof {
        apply_dof_patch(&mut mp.dof, dof);
    }
    if let Some(haze) = &patch.haze {
        apply_haze_patch(&mut mp.haze, haze);
    }
    if let Some(depth_keys) = prepared_depth {
        if replace_range {
            let (sf, ef) = range;
            delete_depth_frames(mp, |f| (sf..=ef).contains(&f));
        }
        for dk in depth_keys {
            mp.set_depth_key(dk);
        }
    }
}

fn set_multiplane(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.setMultiplane";
    let patch = parse_multiplane_patch(cmd, p)?;
    let cam_id = opt_camera_id(cmd, p)?;

    s.edit("Configure 2.5D Multiplane", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, cmd, cam_id)?;
        apply_multiplane_patch(&mut track.multiplane, &patch);
        track.multiplane.normalize();
        let id = track.id.0;
        let mp = track.multiplane.clone();
        doc.sync_legacy_timeline_camera();
        Ok(json!({ "cameraId": id, "multiplane": mp }))
    })
}

#[derive(Clone, Copy, Default)]
struct BloomPatch {
    enabled: Option<bool>,
    threshold: Option<f32>,
    soft_knee: Option<f32>,
    intensity: Option<f32>,
    radius_px: Option<f32>,
    tint_rgb: Option<[f32; 3]>,
}

#[derive(Clone, Copy, Default)]
struct ChromaticAberrationPatch {
    enabled: Option<bool>,
    strength_px: Option<f32>,
    radial: Option<bool>,
}

#[derive(Clone, Copy, Default)]
struct VignettePatch {
    enabled: Option<bool>,
    intensity: Option<f32>,
    roundness: Option<f32>,
    feather: Option<f32>,
    color_rgb: Option<[f32; 3]>,
}

#[derive(Clone, Copy, Default)]
struct FilmGrainPatch {
    enabled: Option<bool>,
    amount: Option<f32>,
    size: Option<f32>,
    colored: Option<bool>,
    animated: Option<bool>,
    seed: Option<u64>,
}

#[derive(Clone, Copy, Default)]
struct LetterboxPatch {
    enabled: Option<bool>,
    height_pct: Option<f32>,
    opacity: Option<f32>,
    color_rgb: Option<[f32; 3]>,
}

#[derive(Clone, Copy, Default)]
struct PostFxPatch {
    reset: bool,
    preset: Option<CameraPostFx>,
    enabled: Option<bool>,
    bloom: Option<BloomPatch>,
    chromatic_aberration: Option<ChromaticAberrationPatch>,
    vignette: Option<VignettePatch>,
    film_grain: Option<FilmGrainPatch>,
    letterbox: Option<LetterboxPatch>,
}

fn apply_post_fx_preset(name: &str) -> Option<CameraPostFx> {
    match name {
        "clean" => Some(CameraPostFx::default()),
        "animeGlow" => Some(CameraPostFx {
            enabled: true,
            bloom: CameraBloom {
                enabled: true,
                threshold: 0.68,
                soft_knee: 0.45,
                intensity: 0.78,
                radius_px: 28.0,
                tint_rgb: [1.0, 0.95, 0.86],
            },
            vignette: CameraVignette {
                enabled: true,
                intensity: 0.22,
                roundness: 0.80,
                feather: 0.65,
                ..CameraVignette::default()
            },
            ..CameraPostFx::default()
        }),
        "cinematic35mm" => Some(CameraPostFx {
            enabled: true,
            bloom: CameraBloom {
                enabled: true,
                threshold: 0.78,
                soft_knee: 0.35,
                intensity: 0.40,
                radius_px: 20.0,
                ..CameraBloom::default()
            },
            vignette: CameraVignette {
                enabled: true,
                intensity: 0.38,
                roundness: 0.75,
                feather: 0.55,
                ..CameraVignette::default()
            },
            film_grain: CameraFilmGrain {
                enabled: true,
                amount: 0.14,
                size: 1.25,
                colored: false,
                animated: true,
                ..CameraFilmGrain::default()
            },
            letterbox: CameraLetterbox {
                enabled: true,
                height_pct: 12.0,
                opacity: 1.0,
                ..CameraLetterbox::default()
            },
            ..CameraPostFx::default()
        }),
        "retroVhs" => Some(CameraPostFx {
            enabled: true,
            bloom: CameraBloom {
                enabled: true,
                threshold: 0.65,
                soft_knee: 0.40,
                intensity: 0.55,
                radius_px: 18.0,
                tint_rgb: [1.0, 0.90, 0.95],
            },
            chromatic_aberration: CameraChromaticAberration {
                enabled: true,
                strength_px: 4.5,
                radial: false,
            },
            vignette: CameraVignette {
                enabled: true,
                intensity: 0.45,
                roundness: 0.55,
                feather: 0.50,
                ..CameraVignette::default()
            },
            film_grain: CameraFilmGrain {
                enabled: true,
                amount: 0.28,
                size: 1.8,
                colored: true,
                animated: true,
                ..CameraFilmGrain::default()
            },
            ..CameraPostFx::default()
        }),
        "dramaticNoir" => Some(CameraPostFx {
            enabled: true,
            bloom: CameraBloom {
                enabled: true,
                threshold: 0.74,
                soft_knee: 0.25,
                intensity: 0.50,
                radius_px: 24.0,
                tint_rgb: [0.92, 0.95, 1.0],
            },
            chromatic_aberration: CameraChromaticAberration {
                enabled: true,
                strength_px: 1.8,
                radial: true,
            },
            vignette: CameraVignette {
                enabled: true,
                intensity: 0.65,
                roundness: 0.70,
                feather: 0.48,
                ..CameraVignette::default()
            },
            film_grain: CameraFilmGrain {
                enabled: true,
                amount: 0.18,
                size: 1.35,
                colored: false,
                animated: true,
                ..CameraFilmGrain::default()
            },
            letterbox: CameraLetterbox {
                enabled: true,
                height_pct: 12.5,
                opacity: 1.0,
                ..CameraLetterbox::default()
            },
        }),
        _ => None,
    }
}

fn parse_bloom_patch(cmd: &str, v: &Value) -> Result<BloomPatch> {
    v.as_object().ok_or_else(|| bad(cmd, "`bloom` must be a JSON object"))?;
    Ok(BloomPatch {
        enabled: opt_bool(cmd, v, "enabled")?,
        threshold: opt_f32(cmd, v, "threshold", 0.0, 1.0)?,
        soft_knee: opt_f32(cmd, v, "softKnee", 0.0, 1.0)?,
        intensity: opt_f32(cmd, v, "intensity", 0.0, MAX_POST_FX_BLOOM_INTENSITY)?,
        radius_px: opt_f32(cmd, v, "radiusPx", MIN_POST_FX_BLOOM_RADIUS_PX, MAX_POST_FX_BLOOM_RADIUS_PX)?,
        tint_rgb: opt_rgb(cmd, v, "tintRgb")?,
    })
}

fn parse_ca_patch(cmd: &str, v: &Value) -> Result<ChromaticAberrationPatch> {
    v.as_object().ok_or_else(|| bad(cmd, "`chromaticAberration` must be a JSON object"))?;
    Ok(ChromaticAberrationPatch {
        enabled: opt_bool(cmd, v, "enabled")?,
        strength_px: opt_f32(cmd, v, "strengthPx", 0.0, MAX_POST_FX_CA_STRENGTH_PX)?,
        radial: opt_bool(cmd, v, "radial")?,
    })
}

fn parse_vignette_patch(cmd: &str, v: &Value) -> Result<VignettePatch> {
    v.as_object().ok_or_else(|| bad(cmd, "`vignette` must be a JSON object"))?;
    Ok(VignettePatch {
        enabled: opt_bool(cmd, v, "enabled")?,
        intensity: opt_f32(cmd, v, "intensity", 0.0, 1.0)?,
        roundness: opt_f32(cmd, v, "roundness", 0.0, 1.0)?,
        feather: opt_f32(cmd, v, "feather", 0.05, 1.0)?,
        color_rgb: opt_rgb(cmd, v, "colorRgb")?,
    })
}

fn parse_film_grain_patch(cmd: &str, v: &Value) -> Result<FilmGrainPatch> {
    v.as_object().ok_or_else(|| bad(cmd, "`filmGrain` must be a JSON object"))?;
    let seed = match v.get("seed").filter(|x| !x.is_null()) {
        Some(sv) => Some(sv.as_u64().ok_or_else(|| bad(cmd, format!("`seed` must be a non-negative integer, got {sv}")))?),
        None => None,
    };
    Ok(FilmGrainPatch {
        enabled: opt_bool(cmd, v, "enabled")?,
        amount: opt_f32(cmd, v, "amount", 0.0, 1.0)?,
        size: opt_f32(cmd, v, "size", MIN_POST_FX_GRAIN_SIZE, MAX_POST_FX_GRAIN_SIZE)?,
        colored: opt_bool(cmd, v, "colored")?,
        animated: opt_bool(cmd, v, "animated")?,
        seed,
    })
}

fn parse_letterbox_patch(cmd: &str, v: &Value) -> Result<LetterboxPatch> {
    v.as_object().ok_or_else(|| bad(cmd, "`letterbox` must be a JSON object"))?;
    Ok(LetterboxPatch {
        enabled: opt_bool(cmd, v, "enabled")?,
        height_pct: opt_f32(cmd, v, "heightPct", 0.0, MAX_POST_FX_LETTERBOX_PCT)?,
        opacity: opt_f32(cmd, v, "opacity", 0.0, 1.0)?,
        color_rgb: opt_rgb(cmd, v, "colorRgb")?,
    })
}

fn parse_post_fx_patch(cmd: &str, p: &Value) -> Result<PostFxPatch> {
    req_object(cmd, p)?;
    let reset = opt_bool(cmd, p, "reset")?.unwrap_or(false);
    let preset = match p.get("preset").filter(|v| !v.is_null()) {
        Some(v) => {
            let name = v.as_str().ok_or_else(|| bad(cmd, format!("`preset` must be a string, got {v}")))?;
            Some(apply_post_fx_preset(name).ok_or_else(|| bad(cmd, format!("unknown post-fx preset `{name}`")))?)
        }
        None => None,
    };
    let enabled = opt_bool(cmd, p, "enabled")?;
    let bloom = match p.get("bloom").filter(|v| !v.is_null()) {
        Some(v) => Some(parse_bloom_patch(cmd, v)?),
        None => None,
    };
    let chromatic_aberration = match p.get("chromaticAberration").filter(|v| !v.is_null()) {
        Some(v) => Some(parse_ca_patch(cmd, v)?),
        None => None,
    };
    let vignette = match p.get("vignette").filter(|v| !v.is_null()) {
        Some(v) => Some(parse_vignette_patch(cmd, v)?),
        None => None,
    };
    let film_grain = match p.get("filmGrain").filter(|v| !v.is_null()) {
        Some(v) => Some(parse_film_grain_patch(cmd, v)?),
        None => None,
    };
    let letterbox = match p.get("letterbox").filter(|v| !v.is_null()) {
        Some(v) => Some(parse_letterbox_patch(cmd, v)?),
        None => None,
    };
    Ok(PostFxPatch { reset, preset, enabled, bloom, chromatic_aberration, vignette, film_grain, letterbox })
}

fn apply_bloom_patch(b: &mut CameraBloom, bp: &BloomPatch) {
    if let Some(v) = bp.enabled {
        b.enabled = v;
    }
    if let Some(v) = bp.threshold {
        b.threshold = v;
    }
    if let Some(v) = bp.soft_knee {
        b.soft_knee = v;
    }
    if let Some(v) = bp.intensity {
        b.intensity = v;
    }
    if let Some(v) = bp.radius_px {
        b.radius_px = v;
    }
    if let Some(v) = bp.tint_rgb {
        b.tint_rgb = v;
    }
}

fn apply_ca_patch(ca: &mut CameraChromaticAberration, cp: &ChromaticAberrationPatch) {
    if let Some(v) = cp.enabled {
        ca.enabled = v;
    }
    if let Some(v) = cp.strength_px {
        ca.strength_px = v;
    }
    if let Some(v) = cp.radial {
        ca.radial = v;
    }
}

fn apply_vignette_patch(vig: &mut CameraVignette, vp: &VignettePatch) {
    if let Some(v) = vp.enabled {
        vig.enabled = v;
    }
    if let Some(v) = vp.intensity {
        vig.intensity = v;
    }
    if let Some(v) = vp.roundness {
        vig.roundness = v;
    }
    if let Some(v) = vp.feather {
        vig.feather = v;
    }
    if let Some(v) = vp.color_rgb {
        vig.color_rgb = v;
    }
}

fn apply_film_grain_patch(fg: &mut CameraFilmGrain, gp: &FilmGrainPatch) {
    if let Some(v) = gp.enabled {
        fg.enabled = v;
    }
    if let Some(v) = gp.amount {
        fg.amount = v;
    }
    if let Some(v) = gp.size {
        fg.size = v;
    }
    if let Some(v) = gp.colored {
        fg.colored = v;
    }
    if let Some(v) = gp.animated {
        fg.animated = v;
    }
    if let Some(v) = gp.seed {
        fg.seed = v;
    }
}

fn apply_letterbox_patch(lb: &mut CameraLetterbox, lp: &LetterboxPatch) {
    if let Some(v) = lp.enabled {
        lb.enabled = v;
    }
    if let Some(v) = lp.height_pct {
        lb.height_pct = v;
    }
    if let Some(v) = lp.opacity {
        lb.opacity = v;
    }
    if let Some(v) = lp.color_rgb {
        lb.color_rgb = v;
    }
}

fn apply_post_fx_patch(pf: &mut CameraPostFx, patch: &PostFxPatch) {
    if let Some(b) = patch.enabled {
        pf.enabled = b;
    }
    if let Some(bp) = &patch.bloom {
        apply_bloom_patch(&mut pf.bloom, bp);
    }
    if let Some(cp) = &patch.chromatic_aberration {
        apply_ca_patch(&mut pf.chromatic_aberration, cp);
    }
    if let Some(vp) = &patch.vignette {
        apply_vignette_patch(&mut pf.vignette, vp);
    }
    if let Some(gp) = &patch.film_grain {
        apply_film_grain_patch(&mut pf.film_grain, gp);
    }
    if let Some(lp) = &patch.letterbox {
        apply_letterbox_patch(&mut pf.letterbox, lp);
    }
}

fn set_post_fx(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.setPostFx";
    let patch = parse_post_fx_patch(cmd, p)?;
    let cam_id = opt_camera_id(cmd, p)?;

    s.edit("Configure Camera Post-FX", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, cmd, cam_id)?;
        if patch.reset {
            track.post_fx = CameraPostFx::default();
        } else if let Some(preset_pf) = patch.preset {
            track.post_fx = preset_pf;
        }
        apply_post_fx_patch(&mut track.post_fx, &patch);
        track.post_fx.sanitize();
        let id = track.id.0;
        let pf = track.post_fx;
        doc.sync_legacy_timeline_camera();
        Ok(json!({ "cameraId": id, "postFx": pf }))
    })
}

#[derive(Clone, Copy, Default)]
struct ParticlesPatch {
    layer_index: Option<usize>,
    blizzard_storm: bool,
    reset: bool,
    preset: Option<CameraParticles>,
    enabled: Option<bool>,
    kind: Option<ParticleKind>,
    count: Option<u16>,
    size_px: Option<f32>,
    opacity: Option<f32>,
    speed_px_s: Option<f32>,
    wind_px_s: Option<f32>,
    turbulence_px: Option<f32>,
    gust_strength: Option<f32>,
    swirl_strength: Option<f32>,
    z_min: Option<f32>,
    z_max: Option<f32>,
    color_rgb: Option<[f32; 3]>,
    secondary_color_rgb: Option<[f32; 3]>,
    additive: Option<bool>,
    seed: Option<u64>,
}

fn blizzard_storm_layers() -> (CameraParticles, Vec<CameraParticles>) {
    let l1 = CameraParticles {
        enabled: true,
        kind: ParticleKind::WindMist,
        count: 320,
        size_px: 24.0,
        opacity: 0.42,
        speed_px_s: 60.0,
        wind_px_s: -950.0,
        turbulence_px: 48.0,
        gust_strength: 0.80,
        swirl_strength: 0.70,
        z_min: 250.0,
        z_max: 1_200.0,
        color_rgb: [0.90, 0.95, 1.0],
        secondary_color_rgb: [0.76, 0.85, 0.96],
        additive: false,
        seed: 101,
    };
    let l2 = CameraParticles {
        enabled: true,
        kind: ParticleKind::Snow,
        count: 4_500,
        size_px: 6.0,
        opacity: 0.90,
        speed_px_s: 360.0,
        wind_px_s: -1_250.0,
        turbulence_px: 95.0,
        gust_strength: 0.75,
        swirl_strength: 0.65,
        z_min: -200.0,
        z_max: 600.0,
        color_rgb: [0.97, 0.99, 1.0],
        secondary_color_rgb: [0.80, 0.89, 1.0],
        additive: false,
        seed: 202,
    };
    let l3 = CameraParticles {
        enabled: true,
        kind: ParticleKind::Snow,
        count: 350,
        size_px: 18.0,
        opacity: 0.85,
        speed_px_s: 480.0,
        wind_px_s: -1_500.0,
        turbulence_px: 60.0,
        gust_strength: 0.80,
        swirl_strength: 0.55,
        z_min: -550.0,
        z_max: -150.0,
        color_rgb: [1.0, 1.0, 1.0],
        secondary_color_rgb: [0.86, 0.93, 1.0],
        additive: false,
        seed: 303,
    };
    (l1, vec![l2, l3])
}

fn opt_particle_layer_index(cmd: &str, p: &Value) -> Result<Option<usize>> {
    match p.get("layerIndex").filter(|v| !v.is_null()) {
        None => Ok(None),
        Some(v) => {
            let idx = v
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .filter(|&i| i < MAX_PARTICLE_LAYERS)
                .ok_or_else(|| bad(cmd, format!("`layerIndex` must be an integer in 0..{}, got {v}", MAX_PARTICLE_LAYERS)))?;
            Ok(Some(idx))
        }
    }
}

fn req_particle_layer_index(cmd: &str, p: &Value) -> Result<usize> {
    opt_particle_layer_index(cmd, p)?.ok_or_else(|| bad(cmd, "`layerIndex` is required"))
}

fn apply_particles_preset(name: &str) -> Option<CameraParticles> {
    match name {
        "rain" => Some(CameraParticles {
            enabled: true,
            kind: ParticleKind::Rain,
            count: 1_200,
            size_px: 2.8,
            opacity: 0.62,
            speed_px_s: 2_600.0,
            wind_px_s: -320.0,
            turbulence_px: 12.0,
            gust_strength: 0.25,
            swirl_strength: 0.05,
            z_min: -350.0,
            z_max: 650.0,
            color_rgb: [0.80, 0.90, 1.0],
            secondary_color_rgb: [0.62, 0.78, 0.96],
            additive: false,
            seed: 11,
        }),
        "snow" => Some(CameraParticles {
            enabled: true,
            kind: ParticleKind::Snow,
            count: 220,
            size_px: 6.0,
            opacity: 0.88,
            speed_px_s: 95.0,
            wind_px_s: 28.0,
            turbulence_px: 30.0,
            gust_strength: 0.0,
            swirl_strength: 0.0,
            z_min: -300.0,
            z_max: 500.0,
            color_rgb: [0.98, 0.99, 1.0],
            secondary_color_rgb: [0.84, 0.92, 1.0],
            additive: false,
            seed: 22,
        }),
        "blizzard" => Some(CameraParticles {
            enabled: true,
            kind: ParticleKind::Snow,
            count: 4_500,
            size_px: 6.5,
            opacity: 0.92,
            speed_px_s: 360.0,
            wind_px_s: -1_250.0,
            turbulence_px: 95.0,
            gust_strength: 0.75,
            swirl_strength: 0.65,
            z_min: -500.0,
            z_max: 1_000.0,
            color_rgb: [0.97, 0.99, 1.0],
            secondary_color_rgb: [0.80, 0.89, 1.0],
            additive: false,
            seed: 77,
        }),
        "sakura" => Some(CameraParticles {
            enabled: true,
            kind: ParticleKind::Sakura,
            count: 140,
            size_px: 9.5,
            opacity: 0.92,
            speed_px_s: 85.0,
            wind_px_s: 95.0,
            turbulence_px: 48.0,
            gust_strength: 0.0,
            swirl_strength: 0.0,
            z_min: -250.0,
            z_max: 450.0,
            color_rgb: [1.0, 0.76, 0.86],
            secondary_color_rgb: [1.0, 0.93, 0.96],
            additive: false,
            seed: 33,
        }),
        "dust" => Some(CameraParticles {
            enabled: true,
            kind: ParticleKind::Dust,
            count: 160,
            size_px: 4.5,
            opacity: 0.55,
            speed_px_s: -12.0,
            wind_px_s: 14.0,
            turbulence_px: 36.0,
            gust_strength: 0.0,
            swirl_strength: 0.0,
            z_min: -200.0,
            z_max: 400.0,
            color_rgb: [1.0, 0.95, 0.78],
            secondary_color_rgb: [0.95, 0.88, 0.65],
            additive: true,
            seed: 44,
        }),
        "embers" => Some(CameraParticles {
            enabled: true,
            kind: ParticleKind::Embers,
            count: 180,
            size_px: 5.5,
            opacity: 0.95,
            speed_px_s: -220.0,
            wind_px_s: 55.0,
            turbulence_px: 58.0,
            gust_strength: 0.0,
            swirl_strength: 0.0,
            z_min: -250.0,
            z_max: 400.0,
            color_rgb: [1.0, 0.85, 0.30],
            secondary_color_rgb: [1.0, 0.36, 0.08],
            additive: true,
            seed: 55,
        }),
        "heavyStorm" => Some(CameraParticles {
            enabled: true,
            kind: ParticleKind::Rain,
            count: 3_600,
            size_px: 3.4,
            opacity: 0.74,
            speed_px_s: 4_200.0,
            wind_px_s: -1_150.0,
            turbulence_px: 28.0,
            gust_strength: 0.80,
            swirl_strength: 0.35,
            z_min: -450.0,
            z_max: 850.0,
            color_rgb: [0.76, 0.86, 0.98],
            secondary_color_rgb: [0.55, 0.68, 0.86],
            additive: false,
            seed: 66,
        }),
        _ => None,
    }
}

fn parse_particle_kind(cmd: &str, v: &Value) -> Result<ParticleKind> {
    let raw = v.as_str().ok_or_else(|| bad(cmd, format!("`kind` must be a string, got {v}")))?;
    match raw {
        "rain" => Ok(ParticleKind::Rain),
        "snow" => Ok(ParticleKind::Snow),
        "dust" => Ok(ParticleKind::Dust),
        "sakura" => Ok(ParticleKind::Sakura),
        "embers" => Ok(ParticleKind::Embers),
        "windMist" => Ok(ParticleKind::WindMist),
        _ => Err(bad(cmd, format!("unknown particle kind `{raw}`"))),
    }
}

fn parse_particles_patch(cmd: &str, p: &Value) -> Result<ParticlesPatch> {
    req_object(cmd, p)?;
    let layer_index = opt_particle_layer_index(cmd, p)?;
    let reset = opt_bool(cmd, p, "reset")?.unwrap_or(false);
    let mut blizzard_storm = false;
    let preset = match p.get("preset").filter(|v| !v.is_null()) {
        Some(v) => {
            let name = v.as_str().ok_or_else(|| bad(cmd, format!("`preset` must be a string, got {v}")))?;
            if name == "blizzardStorm" {
                blizzard_storm = true;
                None
            } else {
                Some(apply_particles_preset(name).ok_or_else(|| bad(cmd, format!("unknown particles preset `{name}`")))?)
            }
        }
        None => None,
    };
    let enabled = opt_bool(cmd, p, "enabled")?;
    let kind = match p.get("kind").filter(|v| !v.is_null()) {
        Some(v) => Some(parse_particle_kind(cmd, v)?),
        None => None,
    };
    let count = match p.get("count").filter(|v| !v.is_null()) {
        Some(v) => Some(
            v.as_u64()
                .and_then(|n| u16::try_from(n).ok())
                .filter(|n| *n <= MAX_PARTICLE_COUNT)
                .ok_or_else(|| bad(cmd, format!("`count` must be an integer in 0..={MAX_PARTICLE_COUNT}, got {v}")))?,
        ),
        None => None,
    };
    let size_px = opt_f32(cmd, p, "sizePx", MIN_PARTICLE_SIZE_PX, MAX_PARTICLE_SIZE_PX)?;
    let opacity = opt_f32(cmd, p, "opacity", 0.0, 1.0)?;
    let speed_px_s = opt_f32(cmd, p, "speedPxS", -MAX_PARTICLE_SPEED_PX_S, MAX_PARTICLE_SPEED_PX_S)?;
    let wind_px_s = opt_f32(cmd, p, "windPxS", -MAX_PARTICLE_SPEED_PX_S, MAX_PARTICLE_SPEED_PX_S)?;
    let turbulence_px = opt_f32(cmd, p, "turbulencePx", 0.0, MAX_PARTICLE_TURBULENCE_PX)?;
    let gust_strength = opt_f32(cmd, p, "gustStrength", 0.0, 1.0)?;
    let swirl_strength = opt_f32(cmd, p, "swirlStrength", 0.0, 1.0)?;
    let z_min = opt_f32(cmd, p, "zMin", -MAX_DEPTH_Z, MAX_DEPTH_Z)?;
    let z_max = opt_f32(cmd, p, "zMax", -MAX_DEPTH_Z, MAX_DEPTH_Z)?;
    if let (Some(lo), Some(hi)) = (z_min, z_max)
        && lo > hi
    {
        return Err(bad(cmd, "`zMin` must be <= `zMax`"));
    }
    let color_rgb = opt_rgb(cmd, p, "colorRgb")?;
    let secondary_color_rgb = opt_rgb(cmd, p, "secondaryColorRgb")?;
    let additive = opt_bool(cmd, p, "additive")?;
    let seed = match p.get("seed").filter(|v| !v.is_null()) {
        Some(v) => Some(v.as_u64().ok_or_else(|| bad(cmd, format!("`seed` must be a non-negative integer, got {v}")))?),
        None => None,
    };
    Ok(ParticlesPatch {
        layer_index,
        blizzard_storm,
        reset,
        preset,
        enabled,
        kind,
        count,
        size_px,
        opacity,
        speed_px_s,
        wind_px_s,
        turbulence_px,
        gust_strength,
        swirl_strength,
        z_min,
        z_max,
        color_rgb,
        secondary_color_rgb,
        additive,
        seed,
    })
}

fn apply_particles_patch(pt: &mut CameraParticles, patch: &ParticlesPatch) {
    if let Some(v) = patch.enabled {
        pt.enabled = v;
    }
    if let Some(v) = patch.kind {
        pt.kind = v;
    }
    if let Some(v) = patch.count {
        pt.count = v;
    }
    if let Some(v) = patch.size_px {
        pt.size_px = v;
    }
    if let Some(v) = patch.opacity {
        pt.opacity = v;
    }
    if let Some(v) = patch.speed_px_s {
        pt.speed_px_s = v;
    }
    if let Some(v) = patch.wind_px_s {
        pt.wind_px_s = v;
    }
    if let Some(v) = patch.turbulence_px {
        pt.turbulence_px = v;
    }
    if let Some(v) = patch.gust_strength {
        pt.gust_strength = v;
    }
    if let Some(v) = patch.swirl_strength {
        pt.swirl_strength = v;
    }
    if let Some(v) = patch.z_min {
        pt.z_min = v;
    }
    if let Some(v) = patch.z_max {
        pt.z_max = v;
        if patch.z_min.is_none() && pt.z_min > pt.z_max {
            pt.z_min = pt.z_max;
        }
    }
    if let Some(v) = patch.color_rgb {
        pt.color_rgb = v;
    }
    if let Some(v) = patch.secondary_color_rgb {
        pt.secondary_color_rgb = v;
    }
    if let Some(v) = patch.additive {
        pt.additive = v;
    }
    if let Some(v) = patch.seed {
        pt.seed = v;
    }
}

fn set_particles(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.setParticles";
    let patch = parse_particles_patch(cmd, p)?;
    let cam_id = opt_camera_id(cmd, p)?;

    s.edit("Configure 2.5D Particles", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, cmd, cam_id)?;
        if patch.blizzard_storm {
            let (l1, extras) = blizzard_storm_layers();
            track.particles = l1;
            track.extra_particle_layers = extras;
            track.normalize();
            let id = track.id.0;
            let layers = track.all_particle_layers();
            let count = track.particle_layer_count();
            let pt = track.particles;
            doc.sync_legacy_timeline_camera();
            return Ok(json!({ "cameraId": id, "layerIndex": 0, "layerCount": count, "particles": pt, "particleLayers": layers }));
        }
        let idx = patch.layer_index.unwrap_or(0);
        let layer_count = track.particle_layer_count();
        let Some(target) = track.particle_layer_mut(idx) else {
            return Err(bad(cmd, format!("`layerIndex` {idx} out of range (count {layer_count})")));
        };
        if patch.reset {
            *target = CameraParticles::default();
        } else if let Some(preset_pt) = patch.preset {
            *target = preset_pt;
        }
        apply_particles_patch(target, &patch);
        target.sanitize();
        let pt = *target;
        let id = track.id.0;
        let layers = track.all_particle_layers();
        doc.sync_legacy_timeline_camera();
        Ok(json!({ "cameraId": id, "layerIndex": idx, "layerCount": layer_count, "particles": pt, "particleLayers": layers }))
    })
}

fn add_particle_layer(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.particles.addLayer";
    object_param(cmd, p)?;
    let cam_id = opt_camera_id(cmd, p)?;
    let preset_pt = match p.get("preset").filter(|v| !v.is_null()) {
        Some(v) => {
            let name = v.as_str().ok_or_else(|| bad(cmd, format!("`preset` must be a string, got {v}")))?;
            Some(apply_particles_preset(name).ok_or_else(|| bad(cmd, format!("unknown particles preset `{name}`")))?)
        }
        None => None,
    };

    s.edit("Add 2.5D Particle Layer", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, cmd, cam_id)?;
        let cur_count = track.particle_layer_count();
        if cur_count >= MAX_PARTICLE_LAYERS {
            return Err(bad(cmd, format!("maximum {MAX_PARTICLE_LAYERS} particle layers reached")));
        }
        let mut layer = preset_pt.unwrap_or_else(|| CameraParticles { enabled: true, ..CameraParticles::default() });
        layer.enabled = true;
        layer.seed = layer.seed.wrapping_add((cur_count as u64).saturating_mul(101)).max(1);
        layer.sanitize();
        track.extra_particle_layers.push(layer);
        let new_idx = cur_count;
        let new_count = track.particle_layer_count();
        let id = track.id.0;
        doc.sync_legacy_timeline_camera();
        Ok(json!({ "cameraId": id, "layerIndex": new_idx, "layerCount": new_count, "particles": layer }))
    })
}

fn duplicate_particle_layer(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.particles.duplicateLayer";
    object_param(cmd, p)?;
    let cam_id = opt_camera_id(cmd, p)?;
    let src_idx = opt_particle_layer_index(cmd, p)?.unwrap_or(0);

    s.edit("Duplicate 2.5D Particle Layer", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, cmd, cam_id)?;
        let cur_count = track.particle_layer_count();
        if cur_count >= MAX_PARTICLE_LAYERS {
            return Err(bad(cmd, format!("maximum {MAX_PARTICLE_LAYERS} particle layers reached")));
        }
        let Some(mut copy) = track.particle_layer(src_idx).copied() else {
            return Err(bad(cmd, format!("`layerIndex` {src_idx} out of range (count {cur_count})")));
        };
        copy.seed = copy.seed.wrapping_add(137).max(1);
        copy.sanitize();
        track.extra_particle_layers.push(copy);
        let new_idx = cur_count;
        if let (Some(src_slot), Some(dst_slot)) = (ParticleLayerSlot::from_index(src_idx), ParticleLayerSlot::from_index(new_idx)) {
            let cloned_fx: Vec<(CameraFxChannelId, photocraft_doc::motion::ScalarTrack)> = track
                .fx_tracks
                .iter()
                .filter_map(|(&ch, tr)| {
                    if ch.particle_slot() == Some(src_slot) {
                        ch.with_particle_slot(dst_slot).map(|dst_ch| (dst_ch, tr.clone()))
                    } else {
                        None
                    }
                })
                .collect();
            for (dst_ch, tr) in cloned_fx {
                track.fx_tracks.insert(dst_ch, tr);
            }
        }
        track.normalize();
        let new_count = track.particle_layer_count();
        let id = track.id.0;
        doc.sync_legacy_timeline_camera();
        Ok(json!({ "cameraId": id, "layerIndex": new_idx, "layerCount": new_count, "particles": copy }))
    })
}

fn delete_particle_layer(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.particles.deleteLayer";
    req_object(cmd, p)?;
    let cam_id = opt_camera_id(cmd, p)?;
    let del_idx = req_particle_layer_index(cmd, p)?;

    s.edit("Delete 2.5D Particle Layer", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, cmd, cam_id)?;
        let cur_count = track.particle_layer_count();
        if cur_count <= 1 {
            return Err(bad(cmd, "cannot delete the last remaining particle layer"));
        }
        if del_idx >= cur_count {
            return Err(bad(cmd, format!("`layerIndex` {del_idx} out of range (count {cur_count})")));
        }
        if del_idx == 0 {
            track.particles = track.extra_particle_layers.remove(0);
        } else {
            track.extra_particle_layers.remove(del_idx - 1);
        }
        let mut rebuilt = BTreeMap::new();
        for (ch, tr) in std::mem::take(&mut track.fx_tracks) {
            match ch.particle_slot() {
                None => {
                    rebuilt.insert(ch, tr);
                }
                Some(slot) if slot.index() < del_idx => {
                    rebuilt.insert(ch, tr);
                }
                Some(slot) if slot.index() > del_idx => {
                    if let Some(next_slot) = ParticleLayerSlot::from_index(slot.index() - 1)
                        && let Some(next_ch) = ch.with_particle_slot(next_slot)
                    {
                        rebuilt.insert(next_ch, tr);
                    }
                }
                Some(_) => {}
            }
        }
        track.fx_tracks = rebuilt;
        track.normalize();
        let new_count = track.particle_layer_count();
        let active_idx = del_idx.min(new_count.saturating_sub(1));
        let id = track.id.0;
        doc.sync_legacy_timeline_camera();
        Ok(json!({ "cameraId": id, "layerCount": new_count, "activeIndex": active_idx }))
    })
}

fn parse_fx_channel(cmd: &str, p: &Value) -> Result<CameraFxChannelId> {
    let raw = p
        .get("channel")
        .and_then(Value::as_str)
        .ok_or_else(|| bad(cmd, "`channel` must be a string"))?;
    CameraFxChannelId::from_id(raw).ok_or_else(|| bad(cmd, format!("unknown camera FX channel `{raw}`")))
}

fn eval_current_fx_value(track: &CameraTrack, ch: CameraFxChannelId, frame: usize) -> f32 {
    let f = frame as f64;
    let fallback = match ch {
        CameraFxChannelId::ParticleWind(s) => track.particle_layer(s.index()).map_or(0.0, |p| p.wind_px_s),
        CameraFxChannelId::ParticleSpeed(s) => track.particle_layer(s.index()).map_or(0.0, |p| p.speed_px_s),
        CameraFxChannelId::ParticleGust(s) => track.particle_layer(s.index()).map_or(0.0, |p| p.gust_strength),
        CameraFxChannelId::ParticleSwirl(s) => track.particle_layer(s.index()).map_or(0.0, |p| p.swirl_strength),
        CameraFxChannelId::ParticleOpacity(s) => track.particle_layer(s.index()).map_or(0.85, |p| p.opacity),
        CameraFxChannelId::ParticleTurbulence(s) => track.particle_layer(s.index()).map_or(0.0, |p| p.turbulence_px),
        CameraFxChannelId::ParticleCount(s) => track.particle_layer(s.index()).map_or(0.0, |p| f32::from(p.count)),
        CameraFxChannelId::HazeDensity => track.multiplane.haze.density,
        CameraFxChannelId::HazeStartZ => track.multiplane.haze.start_z,
        CameraFxChannelId::HazeEndZ => track.multiplane.haze.end_z,
        CameraFxChannelId::BloomIntensity => track.post_fx.bloom.intensity,
        CameraFxChannelId::BloomThreshold => track.post_fx.bloom.threshold,
        CameraFxChannelId::BloomRadius => track.post_fx.bloom.radius_px,
        CameraFxChannelId::CaStrength => track.post_fx.chromatic_aberration.strength_px,
        CameraFxChannelId::VignetteIntensity => track.post_fx.vignette.intensity,
        CameraFxChannelId::GrainAmount => track.post_fx.film_grain.amount,
        CameraFxChannelId::LetterboxHeight => track.post_fx.letterbox.height_pct,
        CameraFxChannelId::HandheldXAmp => track.handheld.x_amp,
        CameraFxChannelId::HandheldYAmp => track.handheld.y_amp,
    };
    track.eval_fx_scalar_at_f64(ch, f, fallback)
}

fn decollide_fx_frames(edited: &mut [(u32, ScalarKey)], max_frame: u32) {
    edited.sort_by_key(|(orig, k)| (k.frame, *orig));
    let mut prev: Option<u32> = None;
    for (_, k) in edited.iter_mut() {
        k.frame = match prev {
            Some(p) => k.frame.min(max_frame).max(p.saturating_add(1)),
            None => k.frame.min(max_frame),
        };
        prev = Some(k.frame);
    }
    if edited.last().is_some_and(|(_, k)| k.frame > max_frame) {
        let mut limit = max_frame;
        for (_, k) in edited.iter_mut().rev() {
            k.frame = k.frame.min(limit);
            limit = k.frame.saturating_sub(1);
        }
    }
}

fn set_fx_key(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.fx.setKey";
    req_object(cmd, p)?;
    let (duration, cur_playhead) = {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        let tl = st.doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        (tl.duration.max(1), tl.current)
    };
    let cam_id = opt_camera_id(cmd, p)?;
    let ch = parse_fx_channel(cmd, p)?;
    let (_, lo, hi) = ch.bounds();
    let frame = frame_param(cmd, p, "frame", duration, cur_playhead)? as u32;
    let value_opt = opt_f32(cmd, p, "value", lo, hi)?;
    let interp_opt = opt_interp(cmd, p, "interp", true)?;
    let breakdown_opt = opt_bool(cmd, p, "breakdown")?;

    s.edit("Set Camera FX Keyframe", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, cmd, cam_id)?;
        if track.locked {
            return Err(bad(cmd, format!("camera `{}` is locked", track.name)));
        }
        let existing = track.fx_track(ch).and_then(|t| t.key_at(frame)).copied();
        let value = value_opt.unwrap_or_else(|| existing.map_or_else(|| eval_current_fx_value(track, ch, frame as usize), |k| k.value));
        let interp = interp_opt.unwrap_or_else(|| existing.map_or(CameraInterp::Linear, |k| k.interp));
        let breakdown = breakdown_opt.unwrap_or_else(|| existing.is_some_and(|k| k.breakdown));
        track.set_fx_key(ch, ScalarKey { frame, value, interp, breakdown });
        track.normalize();
        let key_count = track.fx_track(ch).map_or(0, photocraft_doc::motion::ScalarTrack::len);
        let id = track.id.0;
        doc.sync_legacy_timeline_camera();
        Ok(json!({ "cameraId": id, "channel": ch.id(), "frame": frame, "value": value, "keyCount": key_count }))
    })
}

fn delete_fx_key(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.fx.deleteKey";
    req_object(cmd, p)?;
    let (duration, cur_playhead) = {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        let tl = st.doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        (tl.duration.max(1), tl.current)
    };
    let cam_id = opt_camera_id(cmd, p)?;
    let ch = parse_fx_channel(cmd, p)?;
    let frame = frame_param(cmd, p, "frame", duration, cur_playhead)? as u32;

    s.edit("Delete Camera FX Keyframe", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, cmd, cam_id)?;
        if track.locked {
            return Err(bad(cmd, format!("camera `{}` is locked", track.name)));
        }
        let deleted = track.delete_fx_key(ch, frame);
        let key_count = track.fx_track(ch).map_or(0, photocraft_doc::motion::ScalarTrack::len);
        let id = track.id.0;
        doc.sync_legacy_timeline_camera();
        Ok(json!({ "cameraId": id, "channel": ch.id(), "frame": frame, "deleted": deleted, "keyCount": key_count }))
    })
}

fn delete_fx_keys(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.fx.deleteKeys";
    req_object(cmd, p)?;
    let duration = {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        let tl = st.doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        tl.duration.max(1)
    };
    let cam_id = opt_camera_id(cmd, p)?;
    let ch = parse_fx_channel(cmd, p)?;
    let frames = parse_frame_list(cmd, p, "frames", duration)?;

    s.edit("Delete Camera FX Keyframes", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, cmd, cam_id)?;
        if track.locked {
            return Err(bad(cmd, format!("camera `{}` is locked", track.name)));
        }
        let mut deleted = 0usize;
        let mut remove_empty = false;
        let mut key_count = 0usize;
        if let Some(tr) = track.fx_tracks.get_mut(&ch) {
            let before = tr.len();
            tr.keys.retain(|k| frames.binary_search(&k.frame).is_err());
            deleted = before.saturating_sub(tr.len());
            key_count = tr.len();
            remove_empty = tr.is_empty();
        }
        if remove_empty {
            track.fx_tracks.remove(&ch);
        }
        let id = track.id.0;
        doc.sync_legacy_timeline_camera();
        Ok(json!({ "cameraId": id, "channel": ch.id(), "deleted": deleted, "keyCount": key_count }))
    })
}

struct FxKeyEditSpec {
    orig_frame: u32,
    new_frame: u32,
    value: Option<f32>,
    interp: Option<CameraInterp>,
    breakdown: Option<bool>,
}

fn parse_fx_key_edit_spec(cmd: &str, v: &Value, duration: usize, lo: f32, hi: f32) -> Result<FxKeyEditSpec> {
    req_object(cmd, v)?;
    let orig_frame = req_u32_frame(cmd, v, "origFrame", duration)?;
    let new_frame = if v.get("newFrame").is_some_and(|n| !n.is_null()) {
        req_u32_frame(cmd, v, "newFrame", duration)?
    } else {
        orig_frame
    };
    Ok(FxKeyEditSpec {
        orig_frame,
        new_frame,
        value: opt_f32(cmd, v, "value", lo, hi)?,
        interp: opt_interp(cmd, v, "interp", true)?,
        breakdown: opt_bool(cmd, v, "breakdown")?,
    })
}

fn edit_fx_keys(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.fx.editKeys";
    let obj = req_object(cmd, p)?;
    let duration = s.active().and_then(|st| st.doc.timeline.as_ref()).map_or(0, |t| t.duration.max(1));
    if duration == 0 {
        return Err(bad(cmd, "no timeline (create one first)"));
    }
    let cam_id = opt_camera_id(cmd, p)?;
    let ch = parse_fx_channel(cmd, p)?;
    let (def, lo, hi) = ch.bounds();
    let arr = obj.get("edits").and_then(Value::as_array).ok_or_else(|| bad(cmd, "`edits` must be a JSON array"))?;
    if arr.is_empty() {
        return Err(bad(cmd, "`edits` cannot be empty"));
    }
    if arr.len() > MAX_REPORTED_KEYS {
        return Err(bad(cmd, format!("cannot edit more than {MAX_REPORTED_KEYS} FX keys at once")));
    }
    let mut specs_vec = Vec::with_capacity(arr.len());
    for item in arr {
        specs_vec.push(parse_fx_key_edit_spec(cmd, item, duration, lo, hi)?);
    }
    let max_frame = duration.saturating_sub(1) as u32;

    s.edit("Edit Camera FX Keyframes", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, cmd, cam_id)?;
        if track.locked {
            return Err(bad(cmd, format!("camera `{}` is locked", track.name)));
        }
        let mut edited: Vec<(u32, ScalarKey)> = specs_vec
            .iter()
            .map(|sp| {
                let mut key = track
                    .fx_track(ch)
                    .and_then(|t| t.key_at(sp.orig_frame))
                    .copied()
                    .unwrap_or_else(|| ScalarKey {
                        frame: sp.orig_frame,
                        value: eval_current_fx_value(track, ch, sp.orig_frame as usize),
                        ..ScalarKey::default()
                    });
                key.frame = sp.new_frame;
                if let Some(v) = sp.value {
                    key.value = v;
                }
                if let Some(i) = sp.interp {
                    key.interp = i;
                }
                if let Some(b) = sp.breakdown {
                    key.breakdown = b;
                }
                key.sanitize_with(def, lo, hi);
                (sp.orig_frame, key)
            })
            .collect();
        decollide_fx_frames(&mut edited, max_frame);
        let orig_set: BTreeSet<u32> = edited.iter().map(|(orig, _)| *orig).collect();
        if let Some(tr) = track.fx_tracks.get_mut(&ch) {
            tr.keys.retain(|k| !orig_set.contains(&k.frame));
        }
        let final_frames: Vec<u32> = edited.iter().map(|(_, k)| k.frame).collect();
        for (_, k) in edited {
            track.set_fx_key(ch, k);
        }
        track.normalize();
        let key_count = track.fx_track(ch).map_or(0, photocraft_doc::motion::ScalarTrack::len);
        let id = track.id.0;
        doc.sync_legacy_timeline_camera();
        Ok(json!({ "cameraId": id, "channel": ch.id(), "edited": final_frames.len(), "frames": final_frames, "keyCount": key_count }))
    })
}

fn clear_fx_channel(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.fx.clearChannel";
    req_object(cmd, p)?;
    let cam_id = opt_camera_id(cmd, p)?;
    let ch = parse_fx_channel(cmd, p)?;

    s.edit("Clear Camera FX Channel", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, cmd, cam_id)?;
        if track.locked {
            return Err(bad(cmd, format!("camera `{}` is locked", track.name)));
        }
        let cleared = track.clear_fx_channel(ch);
        let id = track.id.0;
        doc.sync_legacy_timeline_camera();
        Ok(json!({ "cameraId": id, "channel": ch.id(), "cleared": cleared }))
    })
}

struct SetDepthKeyParams {
    cam_id: Option<CameraId>,
    frame: usize,
    cam_z: Option<f32>,
    focus_z: Option<f32>,
    interp: Option<CameraInterp>,
    interp_cam_z: Option<CameraInterp>,
    interp_focus_z: Option<CameraInterp>,
    clear_channel_interps: bool,
    locks: CameraChannelLocks,
}

fn parse_set_depth_key_params(s: &Session, cmd: &str, p: &Value) -> Result<SetDepthKeyParams> {
    object_param(cmd, p)?;
    let (duration, cur_playhead) = {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        let tl = st.doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        (tl.duration.max(1), tl.current)
    };
    let cam_id = opt_camera_id(cmd, p)?;
    let frame = frame_param(cmd, p, "frame", duration, cur_playhead)?;
    let locks = resolve_target_doc_cam(s, cam_id).map_or(CameraChannelLocks::default(), |(doc_id, cid)| s.camera_channel_locks(doc_id, cid));
    Ok(SetDepthKeyParams {
        cam_id,
        frame,
        cam_z: opt_f32(cmd, p, "camZ", -MAX_DEPTH_Z, MAX_DEPTH_Z)?,
        focus_z: opt_f32(cmd, p, "focusZ", -MAX_DEPTH_Z, MAX_DEPTH_Z)?,
        interp: opt_interp(cmd, p, "interp", true)?,
        interp_cam_z: opt_interp(cmd, p, "interpCamZ", false)?,
        interp_focus_z: opt_interp(cmd, p, "interpFocusZ", false)?,
        clear_channel_interps: opt_bool(cmd, p, "clearChannelInterps")?.unwrap_or(false),
        locks,
    })
}

fn build_set_depth_key(mp: &CameraMultiplane, dp: &SetDepthKeyParams) -> CameraDepthKey {
    let existing = synthesized_depth_key_at(mp, dp.frame);
    let cur_pose: CameraDepthPose = existing.as_ref().map_or_else(|| mp.eval_depth_at(dp.frame), CameraDepthKey::pose);
    let cam_z = if dp.locks.cam_z { cur_pose.cam_z } else { dp.cam_z.unwrap_or(cur_pose.cam_z) };
    let focus_z = if dp.locks.focus_z { cur_pose.focus_z } else { dp.focus_z.unwrap_or(cur_pose.focus_z) };
    let interp_cam_z = if dp.clear_channel_interps {
        dp.interp_cam_z
    } else {
        dp.interp_cam_z.or_else(|| existing.as_ref().and_then(|k| k.interp_cam_z))
    };
    let interp_focus_z = if dp.clear_channel_interps {
        dp.interp_focus_z
    } else {
        dp.interp_focus_z.or_else(|| existing.as_ref().and_then(|k| k.interp_focus_z))
    };
    let mut key = CameraDepthKey {
        frame: dp.frame,
        cam_z,
        focus_z,
        interp: dp.interp.unwrap_or_else(|| existing.as_ref().map_or(CameraDepthKey::default().interp, |k| k.interp)),
        interp_cam_z,
        interp_focus_z,
    };
    key.sanitize();
    key
}

fn set_depth_key(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.setDepthKey";
    let dp = parse_set_depth_key_params(s, cmd, p)?;

    s.edit("Set Camera Depth Keyframe", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, cmd, dp.cam_id)?;
        if track.locked {
            return Err(bad(cmd, format!("camera `{}` is locked", track.name)));
        }
        let key = build_set_depth_key(&track.multiplane, &dp);
        let out_cam_z = key.cam_z;
        let out_focus_z = key.focus_z;
        track.multiplane.set_depth_key(key);
        track.multiplane.normalize();
        let id = track.id.0;
        let count = depth_key_count(&track.multiplane);
        doc.sync_legacy_timeline_camera();
        Ok(json!({
            "cameraId": id,
            "frame": dp.frame,
            "camZ": out_cam_z,
            "focusZ": out_focus_z,
            "depthKeyCount": count,
        }))
    })
}

fn delete_depth_keys(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.deleteDepthKeys";
    req_object(cmd, p)?;
    let duration = s.active().and_then(|st| st.doc.timeline.as_ref()).map_or(0, |t| t.duration.max(1));
    if duration == 0 {
        return Err(bad(cmd, "no timeline (create one first)"));
    }
    let cam_id = opt_camera_id(cmd, p)?;
    let frames = parse_frame_list(cmd, p, "frames", duration)?;
    let wanted: BTreeSet<usize> = frames.into_iter().map(|f| f as usize).collect();

    s.edit("Delete Camera Depth Keyframes", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, cmd, cam_id)?;
        if track.locked {
            return Err(bad(cmd, format!("camera `{}` is locked", track.name)));
        }
        let before = depth_key_count(&track.multiplane);
        delete_depth_frames(&mut track.multiplane, |f| wanted.contains(&f));
        let deleted = before.saturating_sub(depth_key_count(&track.multiplane));
        let count = depth_key_count(&track.multiplane);
        let id = track.id.0;
        doc.sync_legacy_timeline_camera();
        Ok(json!({ "cameraId": id, "deleted": deleted, "depthKeyCount": count }))
    })
}

struct DepthKeyEditSpec {
    orig_frame: usize,
    new_frame: usize,
    cam_z: Option<f32>,
    focus_z: Option<f32>,
    interp: Option<CameraInterp>,
    interp_cam_z: Option<CameraInterp>,
    interp_focus_z: Option<CameraInterp>,
    clear_channel_interps: bool,
}

fn parse_edit_depth_key_spec(cmd: &str, v: &Value, duration: usize) -> Result<DepthKeyEditSpec> {
    req_object(cmd, v)?;
    let orig_frame = req_u32_frame(cmd, v, "origFrame", duration)? as usize;
    let new_frame = if v.get("newFrame").is_some_and(|n| !n.is_null()) {
        req_u32_frame(cmd, v, "newFrame", duration)? as usize
    } else {
        orig_frame
    };
    Ok(DepthKeyEditSpec {
        orig_frame,
        new_frame,
        cam_z: opt_f32(cmd, v, "camZ", -MAX_DEPTH_Z, MAX_DEPTH_Z)?,
        focus_z: opt_f32(cmd, v, "focusZ", -MAX_DEPTH_Z, MAX_DEPTH_Z)?,
        interp: opt_interp(cmd, v, "interp", true)?,
        interp_cam_z: opt_interp(cmd, v, "interpCamZ", false)?,
        interp_focus_z: opt_interp(cmd, v, "interpFocusZ", false)?,
        clear_channel_interps: opt_bool(cmd, v, "clearChannelInterps")?.unwrap_or(false),
    })
}

fn build_edited_depth_key(mp: &CameraMultiplane, spec: &DepthKeyEditSpec, locks: CameraChannelLocks) -> CameraDepthKey {
    let mut key = synthesized_depth_key_at(mp, spec.orig_frame).unwrap_or_else(|| {
        let pose = mp.eval_depth_at(spec.orig_frame);
        CameraDepthKey { frame: spec.orig_frame, cam_z: pose.cam_z, focus_z: pose.focus_z, ..CameraDepthKey::default() }
    });
    key.frame = spec.new_frame;
    if !locks.cam_z && let Some(v) = spec.cam_z {
        key.cam_z = v;
    }
    if !locks.focus_z && let Some(v) = spec.focus_z {
        key.focus_z = v;
    }
    if spec.clear_channel_interps {
        key.interp_cam_z = None;
        key.interp_focus_z = None;
    }
    if let Some(i) = spec.interp {
        key.interp = i;
    }
    if let Some(i) = spec.interp_cam_z {
        key.interp_cam_z = Some(i);
    }
    if let Some(i) = spec.interp_focus_z {
        key.interp_focus_z = Some(i);
    }
    key.sanitize();
    key
}

fn decollide_depth_frames(edited: &mut [(usize, CameraDepthKey)], max_frame: usize) {
    edited.sort_by_key(|(orig, k)| (k.frame, *orig));
    let mut prev: Option<usize> = None;
    for (_, k) in edited.iter_mut() {
        k.frame = match prev {
            Some(p) => k.frame.min(max_frame).max(p.saturating_add(1)),
            None => k.frame.min(max_frame),
        };
        prev = Some(k.frame);
    }
    if edited.last().is_some_and(|(_, k)| k.frame > max_frame) {
        let mut limit = max_frame;
        for (_, k) in edited.iter_mut().rev() {
            k.frame = k.frame.min(limit);
            limit = k.frame.saturating_sub(1);
        }
    }
}

fn edit_depth_keys(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.editDepthKeys";
    let obj = req_object(cmd, p)?;
    let duration = s.active().and_then(|st| st.doc.timeline.as_ref()).map_or(0, |t| t.duration.max(1));
    if duration == 0 {
        return Err(bad(cmd, "no timeline (create one first)"));
    }
    let cam_id = opt_camera_id(cmd, p)?;
    let arr = obj.get("edits").and_then(Value::as_array).ok_or_else(|| bad(cmd, "`edits` must be a JSON array"))?;
    if arr.is_empty() {
        return Err(bad(cmd, "`edits` cannot be empty"));
    }
    if arr.len() > MAX_REPORTED_KEYS {
        return Err(bad(cmd, format!("cannot edit more than {MAX_REPORTED_KEYS} depth keys at once")));
    }
    let mut specs_vec = Vec::with_capacity(arr.len());
    for item in arr {
        specs_vec.push(parse_edit_depth_key_spec(cmd, item, duration)?);
    }
    let locks = resolve_target_doc_cam(s, cam_id).map_or(CameraChannelLocks::default(), |(doc_id, cid)| s.camera_channel_locks(doc_id, cid));
    let max_frame = duration - 1;

    s.edit("Edit Camera Depth Keyframes", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, cmd, cam_id)?;
        if track.locked {
            return Err(bad(cmd, format!("camera `{}` is locked", track.name)));
        }
        let mut edited: Vec<(usize, CameraDepthKey)> = specs_vec
            .iter()
            .map(|sp| (sp.orig_frame, build_edited_depth_key(&track.multiplane, sp, locks)))
            .collect();
        decollide_depth_frames(&mut edited, max_frame);
        let direct_orig_set: BTreeSet<usize> = edited.iter().map(|(orig, _)| *orig).collect();
        delete_depth_frames(&mut track.multiplane, |f| direct_orig_set.contains(&f));
        let final_frames: Vec<usize> = edited.iter().map(|(_, k)| k.frame).collect();
        for (_, k) in edited {
            track.multiplane.set_depth_key(k);
        }
        track.multiplane.normalize();
        let id = track.id.0;
        let count = depth_key_count(&track.multiplane);
        doc.sync_legacy_timeline_camera();
        Ok(json!({
            "cameraId": id,
            "edited": final_frames.len(),
            "frames": final_frames,
            "depthKeyCount": count,
        }))
    })
}

fn slide_scalar_breakdowns_for_batch(
    orig_keys: &[ScalarKey],
    direct_moves: &BTreeMap<u32, u32>,
    direct_orig: &BTreeSet<u32>,
    max_frame: u32,
) -> BTreeMap<u32, u32> {
    let mut slid = BTreeMap::new();
    for (idx, k) in orig_keys.iter().enumerate() {
        if !k.breakdown || direct_orig.contains(&k.frame) {
            continue;
        }
        let Some(prev) = orig_keys.get(..idx).and_then(|s| s.iter().rfind(|p| !p.breakdown)) else {
            continue;
        };
        let Some(next) = orig_keys.get(idx + 1..).and_then(|s| s.iter().find(|n| !n.breakdown)) else {
            continue;
        };
        let prev_new = direct_moves.get(&prev.frame).copied().unwrap_or(prev.frame);
        let next_new = direct_moves.get(&next.frame).copied().unwrap_or(next.frame);
        if prev_new == prev.frame && next_new == next.frame {
            continue;
        }
        let span = f64::from(next.frame) - f64::from(prev.frame);
        if span <= 0.0 {
            continue;
        }
        let ratio = (f64::from(k.frame) - f64::from(prev.frame)) / span;
        let target = (f64::from(prev_new) + ratio * (f64::from(next_new) - f64::from(prev_new)))
            .round()
            .clamp(0.0, f64::from(max_frame)) as u32;
        if target != k.frame {
            slid.insert(k.frame, target);
        }
    }
    slid
}

fn apply_scalar_track_batch_edits(
    track: &mut ScalarTrack,
    specs: &[FxKeyEditSpec],
    fallback_eval: impl Fn(u32) -> f32,
    bounds: (f32, f32, f32),
    max_frame: u32,
    slide_breakdowns: bool,
) -> Vec<u32> {
    let (def, lo, hi) = bounds;
    let orig_keys = track.keys.clone();
    let mut edited: Vec<(u32, ScalarKey)> = specs
        .iter()
        .map(|sp| {
            let mut key = track.key_at(sp.orig_frame).copied().unwrap_or_else(|| ScalarKey {
                frame: sp.orig_frame,
                value: fallback_eval(sp.orig_frame),
                ..ScalarKey::default()
            });
            key.frame = sp.new_frame;
            if let Some(v) = sp.value {
                key.value = v;
            }
            if let Some(i) = sp.interp {
                key.interp = i;
            }
            if let Some(b) = sp.breakdown {
                key.breakdown = b;
            }
            key.sanitize_with(def, lo, hi);
            (sp.orig_frame, key)
        })
        .collect();
    decollide_fx_frames(&mut edited, max_frame);
    let orig_set: BTreeSet<u32> = edited.iter().map(|(o, _)| *o).collect();
    let move_map: BTreeMap<u32, u32> = edited.iter().map(|(o, k)| (*o, k.frame)).collect();
    let slid_map = if slide_breakdowns {
        slide_scalar_breakdowns_for_batch(&orig_keys, &move_map, &orig_set, max_frame)
    } else {
        BTreeMap::new()
    };
    let mut slid_keys = Vec::new();
    track.keys.retain(|k| {
        if orig_set.contains(&k.frame) {
            false
        } else if let Some(&target) = slid_map.get(&k.frame) {
            slid_keys.push((*k, target));
            false
        } else {
            true
        }
    });
    let final_frames: Vec<u32> = edited.iter().map(|(_, k)| k.frame).collect();
    for (_, k) in edited {
        track.set_key(k, def, lo, hi);
    }
    let mut occupied: BTreeSet<u32> = track.keys.iter().map(|k| k.frame).collect();
    for (mut k, pref) in slid_keys {
        if let Some(f) = find_free_frame(pref, &occupied, max_frame) {
            k.frame = f;
            occupied.insert(f);
            track.set_key(k, def, lo, hi);
        }
    }
    track.normalize(def, lo, hi);
    final_frames
}

fn parse_transform_channel_values(cmd: &str, v: &Value) -> Result<Vec<(CameraTransformChannelId, f32)>> {
    let map = v
        .as_object()
        .filter(|m| !m.is_empty() && m.len() <= 8)
        .ok_or_else(|| bad(cmd, "`channels` must be a non-empty JSON object"))?;
    let mut out = Vec::with_capacity(map.len());
    for (k, val) in map {
        let ch = CameraTransformChannelId::from_id(k)
            .ok_or_else(|| bad(cmd, format!("unknown camera channel `{k}` (x|y|zoom|rotation|camZ|focusZ)")))?;
        let (_, lo, hi) = ch.bounds();
        let n = val
            .as_f64()
            .filter(|x| x.is_finite())
            .map(|x| x as f32)
            .filter(|x| x.is_finite() && (lo..=hi).contains(x))
            .ok_or_else(|| bad(cmd, format!("`channels.{k}` must be a finite number in {lo}..={hi}, got {val}")))?;
        out.push((ch, n));
    }
    Ok(out)
}

fn set_channel_keys_batch(
    s: &mut Session,
    cmd: &str,
    p: &Value,
    cam_id: Option<CameraId>,
    frame: u32,
    channels_val: &Value,
) -> Result<Value> {
    let entries = parse_transform_channel_values(cmd, channels_val)?;
    let interp_opt = opt_interp(cmd, p, "interp", true)?;
    let breakdown_opt = opt_bool(cmd, p, "breakdown")?;
    let interp_new_only = opt_bool(cmd, p, "interpNewOnly")?.unwrap_or(true);
    let locks = resolve_target_doc_cam(s, cam_id).map_or(CameraChannelLocks::default(), |(doc_id, cid)| s.camera_channel_locks(doc_id, cid));
    let cmd_owned = cmd.to_owned();

    s.edit("Set Camera Channel Keyframes", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(&cmd_owned, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, &cmd_owned, cam_id)?;
        if track.locked {
            return Err(bad(&cmd_owned, format!("camera `{}` is locked", track.name)));
        }
        track.ensure_migrated();
        let mut keyed = serde_json::Map::new();
        for &(ch, value) in &entries {
            if locks.is_locked(ch) {
                continue;
            }
            let existing = track.channel_track(ch).and_then(|t| t.key_at(frame)).copied();
            let interp = match (existing, interp_opt, interp_new_only) {
                (Some(ex), _, true) | (Some(ex), None, false) => ex.interp,
                (Some(_), Some(i), false) | (None, Some(i), _) => i,
                (None, None, _) => CameraInterp::Auto,
            };
            let breakdown = breakdown_opt.unwrap_or_else(|| existing.is_some_and(|k| k.breakdown));
            track.set_channel_key(ch, ScalarKey { frame, value, interp, breakdown });
            keyed.insert(ch.id().to_owned(), json!(value));
        }
        track.normalize();
        let id = track.id.0;
        let kc = transform_key_count(track);
        let dkc = depth_key_count(&track.multiplane);
        doc.sync_legacy_timeline_camera();
        Ok(json!({
            "cameraId": id,
            "frame": frame,
            "channels": Value::Object(keyed),
            "keyCount": kc,
            "depthKeyCount": dkc,
        }))
    })
}

fn set_channel_key(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.setChannelKey";
    req_object(cmd, p)?;
    let (duration, cur_playhead) = {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        let tl = st.doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        (tl.duration.max(1), tl.current)
    };
    let cam_id = opt_camera_id(cmd, p)?;
    let frame = frame_param(cmd, p, "frame", duration, cur_playhead)? as u32;
    if let Some(channels_val) = p.get("channels").filter(|v| !v.is_null()) {
        return set_channel_keys_batch(s, cmd, p, cam_id, frame, channels_val);
    }
    let ch = parse_transform_channel(cmd, p)?;
    let (_, lo, hi) = ch.bounds();
    let value_opt = opt_f32(cmd, p, "value", lo, hi)?;
    let interp_opt = opt_interp(cmd, p, "interp", true)?;
    let breakdown_opt = opt_bool(cmd, p, "breakdown")?;
    let interp_new_only = opt_bool(cmd, p, "interpNewOnly")?.unwrap_or(false);
    let locks = resolve_target_doc_cam(s, cam_id).map_or(CameraChannelLocks::default(), |(doc_id, cid)| s.camera_channel_locks(doc_id, cid));
    if locks.is_locked(ch) {
        return Err(bad(cmd, format!("camera channel `{}` is locked", ch.id())));
    }

    s.edit("Set Camera Channel Keyframe", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, cmd, cam_id)?;
        if track.locked {
            return Err(bad(cmd, format!("camera `{}` is locked", track.name)));
        }
        track.ensure_migrated();
        let existing = track.channel_track(ch).and_then(|t| t.key_at(frame)).copied();
        let value = value_opt.unwrap_or_else(|| existing.map_or_else(|| track.eval_channel_at_f64(ch, f64::from(frame)), |k| k.value));
        let interp = match (existing, interp_opt, interp_new_only) {
            (Some(ex), _, true) | (Some(ex), None, false) => ex.interp,
            (Some(_), Some(i), false) | (None, Some(i), _) => i,
            (None, None, _) => CameraInterp::Auto,
        };
        let breakdown = breakdown_opt.unwrap_or_else(|| existing.is_some_and(|k| k.breakdown));
        track.set_channel_key(ch, ScalarKey { frame, value, interp, breakdown });
        track.normalize();
        let key_count = track.channel_track(ch).map_or(0, ScalarTrack::len);
        let id = track.id.0;
        doc.sync_legacy_timeline_camera();
        Ok(json!({ "cameraId": id, "channel": ch.id(), "frame": frame, "value": value, "interp": interp_json(interp), "keyCount": key_count }))
    })
}

fn set_static_pose(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.setStaticPose";
    req_object(cmd, p)?;
    let cam_id = opt_camera_id(cmd, p)?;
    let x_opt = opt_f32(cmd, p, "x", -MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET)?;
    let y_opt = opt_f32(cmd, p, "y", -MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET)?;
    let zoom_opt = opt_f32(cmd, p, "zoom", MIN_CAMERA_ZOOM, MAX_CAMERA_ZOOM)?;
    let rot_opt = opt_f32(cmd, p, "rotation", -MAX_CAMERA_ROTATION, MAX_CAMERA_ROTATION)?;
    let locks = resolve_target_doc_cam(s, cam_id).map_or(CameraChannelLocks::default(), |(doc_id, cid)| s.camera_channel_locks(doc_id, cid));

    s.edit("Set Static Camera Pose", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, cmd, cam_id)?;
        if track.locked {
            return Err(bad(cmd, format!("camera `{}` is locked", track.name)));
        }
        if !locks.x && let Some(v) = x_opt {
            track.set_base_channel_value(CameraTransformChannelId::X, v);
        }
        if !locks.y && let Some(v) = y_opt {
            track.set_base_channel_value(CameraTransformChannelId::Y, v);
        }
        if !locks.zoom && let Some(v) = zoom_opt {
            track.set_base_channel_value(CameraTransformChannelId::Zoom, v);
        }
        if !locks.rotation && let Some(v) = rot_opt {
            track.set_base_channel_value(CameraTransformChannelId::Rotation, v);
        }
        track.base_pose.sanitize();
        let pose = track.base_pose;
        let id = track.id.0;
        doc.sync_legacy_timeline_camera();
        Ok(json!({ "cameraId": id, "basePose": pose_json(pose) }))
    })
}

fn delete_channel_keys(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.deleteChannelKeys";
    let obj = req_object(cmd, p)?;
    let duration = s.active().and_then(|st| st.doc.timeline.as_ref()).map_or(0, |t| t.duration.max(1));
    if duration == 0 {
        return Err(bad(cmd, "no timeline (create one first)"));
    }
    let cam_id = opt_camera_id(cmd, p)?;
    let arr = obj
        .get("items")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty() && a.len() <= 16)
        .ok_or_else(|| bad(cmd, "`items` must be a non-empty array of channel delete objects"))?;
    let mut items = Vec::with_capacity(arr.len());
    for item in arr {
        req_object(cmd, item)?;
        let ch = parse_transform_channel(cmd, item)?;
        let frames = parse_frame_list(cmd, item, "frames", duration)?;
        items.push((ch, frames));
    }

    s.edit("Delete Camera Channel Keyframes", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, cmd, cam_id)?;
        if track.locked {
            return Err(bad(cmd, format!("camera `{}` is locked", track.name)));
        }
        let mut deleted = 0usize;
        for (ch, frames) in &items {
            for &f in frames {
                if track.delete_channel_key(*ch, f) {
                    deleted += 1;
                }
            }
        }
        track.normalize();
        let id = track.id.0;
        let kc = transform_key_count(track);
        let dkc = depth_key_count(&track.multiplane);
        doc.sync_legacy_timeline_camera();
        Ok(json!({ "cameraId": id, "deleted": deleted, "keyCount": kc, "depthKeyCount": dkc }))
    })
}

fn clear_camera_channel(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.clearChannel";
    req_object(cmd, p)?;
    let cam_id = opt_camera_id(cmd, p)?;
    let channel_opt = match p.get("channel").filter(|v| !v.is_null()) {
        Some(_) => Some(parse_transform_channel(cmd, p)?),
        None => None,
    };
    let scope_opt = match p.get("scope").filter(|v| !v.is_null()) {
        Some(v) => {
            let s = v.as_str().ok_or_else(|| bad(cmd, "`scope` must be a string"))?;
            match s {
                "transform" | "depth" | "fx" | "all" => Some(s.to_string()),
                _ => return Err(bad(cmd, format!("unknown scope `{s}` (transform|depth|fx|all)"))),
            }
        }
        None => None,
    };
    if channel_opt.is_none() && scope_opt.is_none() {
        return Err(bad(cmd, "provide `channel` or `scope`"));
    }

    s.edit("Clear Camera Channel", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, cmd, cam_id)?;
        if track.locked {
            return Err(bad(cmd, format!("camera `{}` is locked", track.name)));
        }
        let mut cleared = false;
        if let Some(ch) = channel_opt {
            cleared |= track.clear_channel(ch);
        }
        if let Some(ref sc) = scope_opt {
            if sc == "transform" || sc == "all" {
                for ch in CameraTransformChannelId::TWO_D {
                    cleared |= track.clear_channel(ch);
                }
            }
            if sc == "depth" || sc == "all" {
                for ch in CameraTransformChannelId::DEPTH {
                    cleared |= track.clear_channel(ch);
                }
            }
            if (sc == "fx" || sc == "all") && !track.fx_tracks.is_empty() {
                track.fx_tracks.clear();
                cleared = true;
            }
        }
        track.normalize();
        let id = track.id.0;
        doc.sync_legacy_timeline_camera();
        Ok(json!({ "cameraId": id, "cleared": cleared }))
    })
}

fn insert_channel_key(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.insertChannelKey";
    req_object(cmd, p)?;
    let (duration, cur_playhead) = {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        let tl = st.doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        (tl.duration.max(1), tl.current)
    };
    let cam_id = opt_camera_id(cmd, p)?;
    let ch = parse_transform_channel(cmd, p)?;
    let frame = frame_param(cmd, p, "frame", duration, cur_playhead)? as u32;
    let default_interp = opt_interp(cmd, p, "defaultInterp", false)?.unwrap_or(CameraInterp::Auto);
    let locks = resolve_target_doc_cam(s, cam_id).map_or(CameraChannelLocks::default(), |(doc_id, cid)| s.camera_channel_locks(doc_id, cid));
    if locks.is_locked(ch) {
        return Err(bad(cmd, format!("camera channel `{}` is locked", ch.id())));
    }

    s.edit("Insert Camera Channel Keyframe", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, cmd, cam_id)?;
        if track.locked {
            return Err(bad(cmd, format!("camera `{}` is locked", track.name)));
        }
        let inserted = track.insert_channel_key_preserving_curve(ch, frame, default_interp);
        track.normalize();
        let value = track.eval_channel_at_f64(ch, f64::from(frame));
        let id = track.id.0;
        doc.sync_legacy_timeline_camera();
        Ok(json!({ "cameraId": id, "channel": ch.id(), "frame": frame, "inserted": inserted, "value": value }))
    })
}

fn set_channel_infinity(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.setChannelInfinity";
    req_object(cmd, p)?;
    let cam_id = opt_camera_id(cmd, p)?;
    let ch = parse_transform_channel(cmd, p)?;
    let pre = parse_opt_infinity_mode(cmd, p, "pre")?;
    let post = parse_opt_infinity_mode(cmd, p, "post")?;
    if pre.is_none() && post.is_none() {
        return Err(bad(cmd, "provide at least one of `pre` or `post`"));
    }

    s.edit("Set Camera Channel Infinity", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, cmd, cam_id)?;
        if track.locked {
            return Err(bad(cmd, format!("camera `{}` is locked", track.name)));
        }
        let updated = track.set_channel_infinity(ch, pre, post);
        let id = track.id.0;
        doc.sync_legacy_timeline_camera();
        Ok(json!({ "cameraId": id, "channel": ch.id(), "updated": updated }))
    })
}

fn batch_edit_channels(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.batchEditChannels";
    let obj = req_object(cmd, p)?;
    let duration = s.active().and_then(|st| st.doc.timeline.as_ref()).map_or(0, |t| t.duration.max(1));
    if duration == 0 {
        return Err(bad(cmd, "no timeline (create one first)"));
    }
    let cam_id = opt_camera_id(cmd, p)?;
    let slide_breakdowns = opt_bool(cmd, p, "slideBreakdowns")?.unwrap_or(false);
    let arr = obj
        .get("items")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty() && a.len() <= 16)
        .ok_or_else(|| bad(cmd, "`items` must be a non-empty array of channel edit objects"))?;
    let mut parsed = Vec::with_capacity(arr.len());
    for item in arr {
        let item_obj = req_object(cmd, item)?;
        let ch = parse_transform_channel(cmd, item)?;
        let (_, lo, hi) = ch.bounds();
        let edits_arr = item_obj
            .get("edits")
            .and_then(Value::as_array)
            .filter(|a| !a.is_empty() && a.len() <= MAX_REPORTED_KEYS)
            .ok_or_else(|| bad(cmd, "`items[].edits` must be a non-empty array"))?;
        let mut specs_vec = Vec::with_capacity(edits_arr.len());
        for ev in edits_arr {
            specs_vec.push(parse_fx_key_edit_spec(cmd, ev, duration, lo, hi)?);
        }
        parsed.push((ch, specs_vec));
    }
    let locks = resolve_target_doc_cam(s, cam_id).map_or(CameraChannelLocks::default(), |(doc_id, cid)| s.camera_channel_locks(doc_id, cid));
    let max_frame = (duration - 1) as u32;

    s.edit("Batch Edit Camera Channels", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, cmd, cam_id)?;
        if track.locked {
            return Err(bad(cmd, format!("camera `{}` is locked", track.name)));
        }
        track.ensure_migrated();
        let mut total_edited = 0usize;
        for (ch, specs_vec) in &parsed {
            if locks.is_locked(*ch) {
                continue;
            }
            let bounds = ch.bounds();
            let fallbacks: Vec<f32> = specs_vec
                .iter()
                .map(|sp| track.eval_channel_at_f64(*ch, f64::from(sp.orig_frame)))
                .collect();
            let fb_map: BTreeMap<u32, f32> = specs_vec.iter().zip(fallbacks).map(|(sp, v)| (sp.orig_frame, v)).collect();
            let tr = match ch {
                CameraTransformChannelId::CamZ => &mut track.multiplane.cam_z_track,
                CameraTransformChannelId::FocusZ => &mut track.multiplane.focus_z_track,
                _ => track.channel_tracks.entry(*ch).or_default(),
            };
            let frames = apply_scalar_track_batch_edits(
                tr,
                specs_vec,
                |f| fb_map.get(&f).copied().unwrap_or(bounds.0),
                bounds,
                max_frame,
                slide_breakdowns,
            );
            total_edited += frames.len();
        }
        track.normalize();
        let id = track.id.0;
        doc.sync_legacy_timeline_camera();
        Ok(json!({ "cameraId": id, "edited": total_edited }))
    })
}

fn fx_insert_key(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.fx.insertKey";
    req_object(cmd, p)?;
    let (duration, cur_playhead) = {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        let tl = st.doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        (tl.duration.max(1), tl.current)
    };
    let cam_id = opt_camera_id(cmd, p)?;
    let ch = parse_fx_channel(cmd, p)?;
    let frame = frame_param(cmd, p, "frame", duration, cur_playhead)? as u32;
    let default_interp = opt_interp(cmd, p, "defaultInterp", false)?.unwrap_or(CameraInterp::Auto);

    s.edit("Insert Camera FX Keyframe", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, cmd, cam_id)?;
        if track.locked {
            return Err(bad(cmd, format!("camera `{}` is locked", track.name)));
        }
        let (def, lo, hi) = ch.bounds();
        let fallback = eval_current_fx_value(track, ch, frame as usize);
        let inserted = track
            .fx_tracks
            .entry(ch)
            .or_default()
            .insert_key_preserving_curve(frame, fallback, def, lo, hi, false, default_interp);
        track.normalize();
        let value = eval_current_fx_value(track, ch, frame as usize);
        let id = track.id.0;
        doc.sync_legacy_timeline_camera();
        Ok(json!({ "cameraId": id, "channel": ch.id(), "frame": frame, "inserted": inserted, "value": value }))
    })
}

fn fx_set_infinity(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.fx.setInfinity";
    req_object(cmd, p)?;
    let cam_id = opt_camera_id(cmd, p)?;
    let ch = parse_fx_channel(cmd, p)?;
    let pre = parse_opt_infinity_mode(cmd, p, "pre")?;
    let post = parse_opt_infinity_mode(cmd, p, "post")?;
    if pre.is_none() && post.is_none() {
        return Err(bad(cmd, "provide at least one of `pre` or `post`"));
    }

    s.edit("Set Camera FX Infinity", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, cmd, cam_id)?;
        if track.locked {
            return Err(bad(cmd, format!("camera `{}` is locked", track.name)));
        }
        let updated = if let Some(tr) = track.fx_tracks.get_mut(&ch) {
            if let Some(m) = pre {
                tr.pre_infinity = m;
            }
            if let Some(m) = post {
                tr.post_infinity = m;
            }
            true
        } else {
            false
        };
        let id = track.id.0;
        doc.sync_legacy_timeline_camera();
        Ok(json!({ "cameraId": id, "channel": ch.id(), "updated": updated }))
    })
}

fn fx_batch_edit(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.fx.batchEdit";
    let obj = req_object(cmd, p)?;
    let duration = s.active().and_then(|st| st.doc.timeline.as_ref()).map_or(0, |t| t.duration.max(1));
    if duration == 0 {
        return Err(bad(cmd, "no timeline (create one first)"));
    }
    let cam_id = opt_camera_id(cmd, p)?;
    let slide_breakdowns = opt_bool(cmd, p, "slideBreakdowns")?.unwrap_or(false);
    let arr = obj
        .get("items")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty() && a.len() <= 64)
        .ok_or_else(|| bad(cmd, "`items` must be a non-empty array of FX edit objects"))?;
    let mut parsed = Vec::with_capacity(arr.len());
    for item in arr {
        let item_obj = req_object(cmd, item)?;
        let ch = parse_fx_channel(cmd, item)?;
        let (_, lo, hi) = ch.bounds();
        let edits_arr = item_obj
            .get("edits")
            .and_then(Value::as_array)
            .filter(|a| !a.is_empty() && a.len() <= MAX_REPORTED_KEYS)
            .ok_or_else(|| bad(cmd, "`items[].edits` must be a non-empty array"))?;
        let mut specs_vec = Vec::with_capacity(edits_arr.len());
        for ev in edits_arr {
            specs_vec.push(parse_fx_key_edit_spec(cmd, ev, duration, lo, hi)?);
        }
        parsed.push((ch, specs_vec));
    }
    let max_frame = (duration - 1) as u32;

    s.edit("Batch Edit Camera FX Keyframes", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, cmd, cam_id)?;
        if track.locked {
            return Err(bad(cmd, format!("camera `{}` is locked", track.name)));
        }
        let mut total_edited = 0usize;
        for (ch, specs_vec) in &parsed {
            let bounds = ch.bounds();
            let fb_map: BTreeMap<u32, f32> = specs_vec
                .iter()
                .map(|sp| (sp.orig_frame, eval_current_fx_value(track, *ch, sp.orig_frame as usize)))
                .collect();
            let tr = track.fx_tracks.entry(*ch).or_default();
            let frames = apply_scalar_track_batch_edits(
                tr,
                specs_vec,
                |f| fb_map.get(&f).copied().unwrap_or(bounds.0),
                bounds,
                max_frame,
                slide_breakdowns,
            );
            total_edited += frames.len();
        }
        track.normalize();
        let id = track.id.0;
        doc.sync_legacy_timeline_camera();
        Ok(json!({ "cameraId": id, "edited": total_edited }))
    })
}

fn fx_batch_delete_keys(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.fx.batchDeleteKeys";
    let obj = req_object(cmd, p)?;
    let duration = s.active().and_then(|st| st.doc.timeline.as_ref()).map_or(0, |t| t.duration.max(1));
    if duration == 0 {
        return Err(bad(cmd, "no timeline (create one first)"));
    }
    let cam_id = opt_camera_id(cmd, p)?;
    let arr = obj
        .get("items")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty() && a.len() <= 64)
        .ok_or_else(|| bad(cmd, "`items` must be a non-empty array of FX delete objects"))?;
    let mut items = Vec::with_capacity(arr.len());
    for item in arr {
        req_object(cmd, item)?;
        let ch = parse_fx_channel(cmd, item)?;
        let frames = parse_frame_list(cmd, item, "frames", duration)?;
        items.push((ch, frames));
    }

    s.edit("Batch Delete Camera FX Keyframes", move |doc, _| {
        doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = target_camera_mut(doc, cmd, cam_id)?;
        if track.locked {
            return Err(bad(cmd, format!("camera `{}` is locked", track.name)));
        }
        let mut deleted = 0usize;
        for (ch, frames) in &items {
            for &f in frames {
                if track.delete_fx_key(*ch, f) {
                    deleted += 1;
                }
            }
        }
        track.normalize();
        let id = track.id.0;
        doc.sync_legacy_timeline_camera();
        Ok(json!({ "cameraId": id, "deleted": deleted }))
    })
}

fn set_layer_depth(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "layer.setDepth";
    req_object(cmd, p)?;
    let z_depth = opt_f32(cmd, p, "zDepth", -MAX_DEPTH_Z, MAX_DEPTH_Z)?;
    let maintain_size = opt_bool(cmd, p, "maintainSize")?;
    if z_depth.is_none() && maintain_size.is_none() {
        return Err(bad(cmd, "at least one of `zDepth` or `maintainSize` must be supplied"));
    }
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
    s.edit("Set Layer Depth", move |doc, _| {
        for (id, path) in &paths {
            let layer = doc.layer_at_mut(path).ok_or(EngineError::NoLayer(*id))?;
            if let Some(z) = z_depth {
                layer.z_depth = z;
            }
            if let Some(ms) = maintain_size {
                layer.maintain_size = ms;
            }
        }
        Ok(json!({ "count": paths.len(), "zDepth": z_depth, "maintainSize": maintain_size }))
    })
}

fn resolve_distribute_targets(s: &Session, cmd: &str, p: &Value) -> Result<Vec<(photocraft_doc::LayerId, Vec<usize>)>> {
    let st = s.active().ok_or(EngineError::NoDocument)?;
    let raw_ids: Vec<photocraft_doc::LayerId> = match p.get("layers").filter(|v| !v.is_null()) {
        Some(v) => {
            let arr = v.as_array().ok_or_else(|| bad(cmd, "`layers` must be a JSON array of layer ids"))?;
            if arr.len() > MAX_REPORTED_KEYS {
                return Err(bad(cmd, format!("cannot distribute more than {MAX_REPORTED_KEYS} layers at once")));
            }
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                let n = item
                    .as_u64()
                    .filter(|x| *x > 0)
                    .ok_or_else(|| bad(cmd, "`layers` entries must be positive integer layer ids"))?;
                out.push(photocraft_doc::LayerId(n));
            }
            out
        }
        None => st.selected_layers(),
    };
    let mut seen = BTreeSet::new();
    let mut paths = Vec::with_capacity(raw_ids.len());
    for id in raw_ids {
        if seen.insert(id) {
            let path = st.doc.path_of(id).ok_or(EngineError::NoLayer(id))?;
            paths.push((id, path));
        }
    }
    if paths.len() < 2 {
        return Err(bad(cmd, "`layer.distributeZ` requires at least 2 distinct layers"));
    }
    Ok(paths)
}

fn distribute_layer_z(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "layer.distributeZ";
    req_object(cmd, p)?;
    let start_z = opt_f32(cmd, p, "startZ", -MAX_DEPTH_Z, MAX_DEPTH_Z)?.ok_or_else(|| bad(cmd, "missing `startZ`"))?;
    let end_z = opt_f32(cmd, p, "endZ", -MAX_DEPTH_Z, MAX_DEPTH_Z)?.ok_or_else(|| bad(cmd, "missing `endZ`"))?;
    let maintain_size = opt_bool(cmd, p, "maintainSize")?;
    let paths = resolve_distribute_targets(s, cmd, p)?;

    s.edit("Distribute Layer Z Depth", move |doc, _| {
        let count = paths.len();
        let denom = (count - 1) as f64;
        for (i, (id, path)) in paths.iter().enumerate() {
            let z = if i == 0 {
                start_z
            } else if i + 1 == count {
                end_z
            } else {
                let t = (i as f64) / denom;
                ((f64::from(start_z) + (f64::from(end_z) - f64::from(start_z)) * t) as f32).clamp(-MAX_DEPTH_Z, MAX_DEPTH_Z)
            };
            let layer = doc.layer_at_mut(path).ok_or(EngineError::NoLayer(*id))?;
            layer.z_depth = z;
            if let Some(ms) = maintain_size {
                layer.maintain_size = ms;
            }
        }
        Ok(json!({ "count": count, "startZ": start_z, "endZ": end_z }))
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
            params: r#"{cameraId?:u64, frame?:current, x?:f32, y?:f32, zoom?:0.02..50, rotation?:-3600..3600, breakdown?:bool, interp?, interpX?, interpY?, interpZoom?, interpRot?, clearChannelInterps?:bool} → {cameraId, frame, x, y, zoom, rotation, interp, breakdown, keyCount}"#,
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
            params: r#"{cameraId?:u64, frame?:current} → {present, enabled, frame, pose, finalPose, hasKey, keyCount, keys, multiplane, postFx, particles, depthPose, hasDepthKey, depthKeyCount, cameras, cuts}"#,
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
            id: "animation.camera.duplicate",
            label: "Duplicate 2D Camera",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, name?:str, select?:bool} → {cameraId, name, active, keyCount}"#,
            enabled: has_timeline,
            journal: true,
            run: duplicate_camera,
        },
        CommandSpec {
            id: "animation.camera.holdPose",
            label: "Hold Camera Pose on Range",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, startFrame:u32, endFrame:u32, x?:f32, y?:f32, zoom?:f32, rotation?:f32, clearInterior?:bool} → {cameraId, startFrame, endFrame, keyCount}"#,
            enabled: has_timeline,
            journal: true,
            run: hold_pose,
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
            params: r#"{cameraId?:u64, lockX?:bool, lockY?:bool, lockZoom?:bool, lockRot?:bool, lockCamZ?:bool, lockFocusZ?:bool} → {cameraId, locks}"#,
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
            id: "animation.camera.shake.updateImpact",
            label: "Update Impact Camera Shake",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, id:u64, startFrame?:u32, durationFrames?:1..10000, intensity?:f32, decay?:f32, seed?:u64} → {impact}"#,
            enabled: has_timeline,
            journal: true,
            run: update_impact_shake,
        },
        CommandSpec {
            id: "animation.camera.setMotionBlur",
            label: "Configure Camera Motion Blur",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, enabled?:bool, samples?:4..16, shutterAngle?:0..360} → {motionBlur}"#,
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
            params: r#"{cameraId?:u64, frames?:[u32], startFrame?:u32, endFrame?:u32} → {count, keys}"#,
            enabled: has_timeline,
            journal: false,
            run: copy_keys,
        },
        CommandSpec {
            id: "animation.camera.cutKeys",
            label: "Cut Camera Keyframes",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, frames?:[u32], startFrame?:u32, endFrame?:u32} → {cut, copied, keyCount}"#,
            enabled: has_timeline,
            journal: true,
            run: cut_keys,
        },
        CommandSpec {
            id: "animation.camera.pasteKeys",
            label: "Paste Camera Keyframes",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, atFrame?:current, keys?:[...]} → {pasted, frames, keyCount}"#,
            enabled: has_timeline,
            journal: true,
            run: paste_keys,
        },
        CommandSpec {
            id: "animation.camera.moveKeys",
            label: "Move Camera Keyframes",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, frames:[u32], delta:i32, slideBreakdowns?:bool} → {moved, frames, keyCount}"#,
            enabled: has_timeline,
            journal: true,
            run: move_keys,
        },
        CommandSpec {
            id: "animation.camera.editKeys",
            label: "Edit Camera Keys",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, edits:[{origFrame:u32, newFrame?:u32, x?:f32, y?:f32, zoom?:f32, rotation?:f32, breakdown?:bool, interp?, interpX?, interpY?, interpZoom?, interpRot?, clearChannelInterps?:bool}], slideBreakdowns?:bool} → {edited, frames, keyCount}"#,
            enabled: has_timeline,
            journal: true,
            run: edit_keys,
        },
        CommandSpec {
            id: "animation.camera.deleteKeys",
            label: "Delete Camera Keyframes",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, frames:[u32]} → {deleted, keyCount}"#,
            enabled: has_timeline,
            journal: true,
            run: delete_keys,
        },
        CommandSpec {
            id: "animation.camera.duplicateKeys",
            label: "Duplicate Camera Keyframes",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, frames:[u32], offset?:u32} → {duplicated, frames, keyCount}"#,
            enabled: has_timeline,
            journal: true,
            run: duplicate_keys,
        },
        CommandSpec {
            id: "animation.camera.prevKey",
            label: "Previous Camera Keyframe",
            menu: &[],
            shortcut: Some("Ctrl+Alt+ArrowLeft"),
            params: r#"{cameraId?:u64} → {frame, moved}"#,
            enabled: has_timeline,
            journal: false,
            run: |s, p| jump_camera_key(s, p, false),
        },
        CommandSpec {
            id: "animation.camera.nextKey",
            label: "Next Camera Keyframe",
            menu: &[],
            shortcut: Some("Ctrl+Alt+ArrowRight"),
            params: r#"{cameraId?:u64} → {frame, moved}"#,
            enabled: has_timeline,
            journal: false,
            run: |s, p| jump_camera_key(s, p, true),
        },
        CommandSpec {
            id: "animation.camera.applyPreset",
            label: "Apply Camera Preset",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, startFrame:u32, endFrame:u32, replaceRange?:bool, keys:[{frame:u32, x?:f32, y?:f32, zoom?:f32, rotation?:f32, interp?, interpX?, interpY?, interpZoom?, interpRot?, breakdown?:bool}], impactShake?:{startFrame:u32, durationFrames:u32, intensity:f32, decay:f32, seed?:u64}, impactShakes?:[{startFrame:u32, durationFrames:u32, intensity:f32, decay:f32, seed?:u64}], enableCamera?:bool, enableMultiplane?:bool, dof?:{enabled?:bool, focusZ?:f32, focusBand?:f32, aperture?:f32, maxBlurRadius?:f32}, haze?:{enabled?:bool, startZ?:f32, endZ?:f32, density?:f32, colorRgb?:[f32;3]}, depthKeys?:[{frame:u32, camZ?:f32, focusZ?:f32, interp?, interpCamZ?, interpFocusZ?}]} → {cameraId, appliedKeys, startFrame, endFrame, keyCount, depthKeyCount}"#,
            enabled: has_timeline,
            journal: true,
            run: apply_preset,
        },
        CommandSpec {
            id: "animation.camera.splitAt",
            label: "Split Camera Motion at Frame",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, frame?:current} → {cameraId, frame, keyCount, alreadyKeyed}"#,
            enabled: has_timeline,
            journal: true,
            run: split_at,
        },
        CommandSpec {
            id: "animation.camera.trimSpan",
            label: "Trim Camera Clip Span",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, startFrame:u32, endFrame:u32, newStartFrame:u32, newEndFrame:u32} → {cameraId, movedKeys, startFrame, endFrame, keyCount}"#,
            enabled: has_timeline,
            journal: true,
            run: trim_span,
        },
        CommandSpec {
            id: "animation.camera.followLayer",
            label: "Auto-Follow Layer with 2D Camera",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, layer?:u64, startFrame:u32, endFrame:u32, step?:1..24, smoothing?:0..0.95, padding?:1..3, trackZoom?:bool, replaceRange?:bool} → {cameraId, layerId, keyCount, generatedKeys}"#,
            enabled: has_timeline,
            journal: true,
            run: follow_layer,
        },
        CommandSpec {
            id: "animation.camera.setMultiplane",
            label: "Configure 2.5D Multiplane Camera",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, enabled?:bool, focalLengthMm?:12..400, nearClip?:1..5000, camZ?:-50000..50000, dof?:{enabled?:bool, focusZ?:f32, focusBand?:f32, aperture?:0..100, maxBlurRadius?:0..180}, haze?:{enabled?:bool, startZ?:f32, endZ?:f32, density?:0..1, colorRgb?:[f32;3]}} → {cameraId, multiplane}"#,
            enabled: has_timeline,
            journal: true,
            run: set_multiplane,
        },
        CommandSpec {
            id: "animation.camera.setPostFx",
            label: "Configure Camera Post-FX",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, enabled?:bool, reset?:bool, preset?:"clean"|"animeGlow"|"cinematic35mm"|"retroVhs"|"dramaticNoir", bloom?:{enabled?:bool, threshold?:0..1, softKnee?:0..1, intensity?:0..5, radiusPx?:1..250, tintRgb?:[f32;3]}, chromaticAberration?:{enabled?:bool, strengthPx?:0..64, radial?:bool}, vignette?:{enabled?:bool, intensity?:0..1, roundness?:0..1, feather?:0.05..1, colorRgb?:[f32;3]}, filmGrain?:{enabled?:bool, amount?:0..1, size?:1..8, colored?:bool, animated?:bool, seed?:u64}, letterbox?:{enabled?:bool, heightPct?:0..35, opacity?:0..1, colorRgb?:[f32;3]}} → {cameraId, postFx}"#,
            enabled: has_timeline,
            journal: true,
            run: set_post_fx,
        },
        CommandSpec {
            id: "animation.camera.setParticles",
            label: "Configure 2.5D Particles",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, layerIndex?:0..3, reset?:bool, preset?:"rain"|"snow"|"blizzard"|"blizzardStorm"|"sakura"|"dust"|"embers"|"heavyStorm", enabled?:bool, kind?:"rain"|"snow"|"dust"|"sakura"|"embers"|"windMist", count?:0..15000, sizePx?:0.5..256, opacity?:0..1, speedPxS?:-12000..12000, windPxS?:-12000..12000, turbulencePx?:0..1500, gustStrength?:0..1, swirlStrength?:0..1, zMin?:-50000..50000, zMax?:-50000..50000, colorRgb?:[f32;3], secondaryColorRgb?:[f32;3], additive?:bool, seed?:u64} → {cameraId, layerIndex, layerCount, particles, particleLayers}"#,
            enabled: has_timeline,
            journal: true,
            run: set_particles,
        },
        CommandSpec {
            id: "animation.camera.particles.addLayer",
            label: "Add 2.5D Particle Layer",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, preset?:str} → {cameraId, layerIndex, layerCount, particles}"#,
            enabled: has_timeline,
            journal: true,
            run: add_particle_layer,
        },
        CommandSpec {
            id: "animation.camera.particles.duplicateLayer",
            label: "Duplicate 2.5D Particle Layer",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, layerIndex?:0..3} → {cameraId, layerIndex, layerCount, particles}"#,
            enabled: has_timeline,
            journal: true,
            run: duplicate_particle_layer,
        },
        CommandSpec {
            id: "animation.camera.particles.deleteLayer",
            label: "Delete 2.5D Particle Layer",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, layerIndex:0..3} → {cameraId, layerCount, activeIndex}"#,
            enabled: has_timeline,
            journal: true,
            run: delete_particle_layer,
        },
        CommandSpec {
            id: "animation.camera.fx.setKey",
            label: "Set Camera FX Keyframe",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, frame?:current, channel:str, value?:f32, interp?, breakdown?:bool} → {cameraId, channel, frame, value, keyCount}"#,
            enabled: has_timeline,
            journal: true,
            run: set_fx_key,
        },
        CommandSpec {
            id: "animation.camera.fx.deleteKey",
            label: "Delete Camera FX Keyframe",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, frame?:current, channel:str} → {cameraId, channel, frame, deleted, keyCount}"#,
            enabled: has_timeline,
            journal: true,
            run: delete_fx_key,
        },
        CommandSpec {
            id: "animation.camera.fx.deleteKeys",
            label: "Delete Camera FX Keyframes",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, channel:str, frames:[u32]} → {cameraId, channel, deleted, keyCount}"#,
            enabled: has_timeline,
            journal: true,
            run: delete_fx_keys,
        },
        CommandSpec {
            id: "animation.camera.fx.editKeys",
            label: "Edit Camera FX Keyframes",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, channel:str, edits:[{origFrame:u32, newFrame?:u32, value?:f32, interp?, breakdown?:bool}]} → {cameraId, channel, edited, frames, keyCount}"#,
            enabled: has_timeline,
            journal: true,
            run: edit_fx_keys,
        },
        CommandSpec {
            id: "animation.camera.fx.clearChannel",
            label: "Clear Camera FX Channel",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, channel:str} → {cameraId, channel, cleared}"#,
            enabled: has_timeline,
            journal: true,
            run: clear_fx_channel,
        },
        CommandSpec {
            id: "animation.camera.fx.insertKey",
            label: "Insert Camera FX Keyframe",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, channel:str, frame?:current, defaultInterp?} → {cameraId, channel, frame, inserted, value}"#,
            enabled: has_timeline,
            journal: true,
            run: fx_insert_key,
        },
        CommandSpec {
            id: "animation.camera.fx.setInfinity",
            label: "Set Camera FX Infinity",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, channel:str, pre?:str, post?:str} → {cameraId, channel, updated}"#,
            enabled: has_timeline,
            journal: true,
            run: fx_set_infinity,
        },
        CommandSpec {
            id: "animation.camera.fx.batchEdit",
            label: "Batch Edit Camera FX Keyframes",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, items:[{channel:str, edits:[{origFrame:u32, newFrame?:u32, value?:f32, interp?, breakdown?:bool}]}], slideBreakdowns?:bool} → {cameraId, edited}"#,
            enabled: has_timeline,
            journal: true,
            run: fx_batch_edit,
        },
        CommandSpec {
            id: "animation.camera.fx.batchDeleteKeys",
            label: "Batch Delete Camera FX Keyframes",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, items:[{channel:str, frames:[u32]}]} → {cameraId, deleted}"#,
            enabled: has_timeline,
            journal: true,
            run: fx_batch_delete_keys,
        },
        CommandSpec {
            id: "animation.camera.setChannelKey",
            label: "Set Camera Channel Keyframe",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, frame?:current, channel:str, value?:f32, interp?, breakdown?:bool} → {cameraId, channel, frame, value, interp, keyCount}"#,
            enabled: has_timeline,
            journal: true,
            run: set_channel_key,
        },
        CommandSpec {
            id: "animation.camera.setStaticPose",
            label: "Set Static Camera Pose",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, x?:f32, y?:f32, zoom?:f32, rotation?:f32} → {cameraId, basePose}"#,
            enabled: has_timeline,
            journal: true,
            run: set_static_pose,
        },
        CommandSpec {
            id: "animation.camera.deleteChannelKeys",
            label: "Delete Camera Channel Keyframes",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, items:[{channel:str, frames:[u32]}]} → {cameraId, deleted, keyCount, depthKeyCount}"#,
            enabled: has_timeline,
            journal: true,
            run: delete_channel_keys,
        },
        CommandSpec {
            id: "animation.camera.clearChannel",
            label: "Clear Camera Channel",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, channel?:str, scope?:"transform"|"depth"|"fx"|"all"} → {cameraId, cleared}"#,
            enabled: has_timeline,
            journal: true,
            run: clear_camera_channel,
        },
        CommandSpec {
            id: "animation.camera.insertChannelKey",
            label: "Insert Camera Channel Keyframe",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, channel:str, frame?:current, defaultInterp?} → {cameraId, channel, frame, inserted, value}"#,
            enabled: has_timeline,
            journal: true,
            run: insert_channel_key,
        },
        CommandSpec {
            id: "animation.camera.setChannelInfinity",
            label: "Set Camera Channel Infinity",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, channel:str, pre?:str, post?:str} → {cameraId, channel, updated}"#,
            enabled: has_timeline,
            journal: true,
            run: set_channel_infinity,
        },
        CommandSpec {
            id: "animation.camera.batchEditChannels",
            label: "Batch Edit Camera Channels",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, items:[{channel:str, edits:[{origFrame:u32, newFrame?:u32, value?:f32, interp?, breakdown?:bool}]}], slideBreakdowns?:bool} → {cameraId, edited}"#,
            enabled: has_timeline,
            journal: true,
            run: batch_edit_channels,
        },
        CommandSpec {
            id: "animation.camera.setDepthKey",
            label: "Set Camera Depth Keyframe",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, frame?:current, camZ?:-50000..50000, focusZ?:-50000..50000, interp?, interpCamZ?, interpFocusZ?, clearChannelInterps?:bool} → {cameraId, frame, camZ, focusZ, depthKeyCount}"#,
            enabled: has_timeline,
            journal: true,
            run: set_depth_key,
        },
        CommandSpec {
            id: "animation.camera.deleteDepthKeys",
            label: "Delete Camera Depth Keyframes",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, frames:[u32]} → {cameraId, deleted, depthKeyCount}"#,
            enabled: has_timeline,
            journal: true,
            run: delete_depth_keys,
        },
        CommandSpec {
            id: "animation.camera.editDepthKeys",
            label: "Edit Camera Depth Keyframes",
            menu: &[],
            shortcut: None,
            params: r#"{cameraId?:u64, edits:[{origFrame:u32, newFrame?:u32, camZ?:f32, focusZ?:f32, interp?, interpCamZ?, interpFocusZ?, clearChannelInterps?:bool}]} → {cameraId, edited, frames, depthKeyCount}"#,
            enabled: has_timeline,
            journal: true,
            run: edit_depth_keys,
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
        CommandSpec {
            id: "layer.setDepth",
            label: "Set Layer Z Depth",
            menu: &[],
            shortcut: None,
            params: r#"{layer?:id, zDepth?:-50000..50000, maintainSize?:bool} → {count, zDepth, maintainSize}"#,
            enabled: has_layer_target,
            journal: true,
            run: set_layer_depth,
        },
        CommandSpec {
            id: "layer.distributeZ",
            label: "Distribute Layer Z Depth",
            menu: &[],
            shortcut: None,
            params: r#"{layers?:[u64], startZ:-50000..50000, endZ:-50000..50000, maintainSize?:bool} → {count, startZ, endZ}"#,
            enabled: has_layer_target,
            journal: true,
            run: distribute_layer_z,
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
        assert_eq!(r["keyCount"], 0);

        s.execute("animation.camera.setKey", json!({"frame": 0, "x": 0.0, "y": 0.0, "zoom": 1.0, "rotation": 0.0, "interp": "linear"}))
            .unwrap();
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

    #[test]
    fn batch_4c_move_delete_duplicate_stretch_nav_and_shake_commands() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 64, "height": 48})).unwrap();
        s.execute("timeline.create", json!({"duration": 25, "fps": 24.0})).unwrap();
        s.execute("animation.camera.enable", json!({"enabled": true})).unwrap();
        s.execute("animation.camera.setKey", json!({"frame": 0, "x": 0.0})).unwrap();
        s.execute("animation.camera.setKey", json!({"frame": 2, "x": 20.0})).unwrap();
        s.execute("animation.camera.setKey", json!({"frame": 4, "x": 40.0})).unwrap();
        s.execute("animation.camera.setKey", json!({"frame": 6, "x": 60.0})).unwrap();

        // Stretch 0..=4 by 0.5 -> push-forward prevents collision on 0, 1, 2; key at 6 stays safe.
        // Stretch 0..=4 by 2.0 -> 0, 4, 8 collides with key at 6 -> key at 6 pushes to 9.
        let st = s.execute("animation.camera.stretchKeys", json!({"startFrame": 0, "endFrame": 4, "factor": 2.0})).unwrap();
        assert_eq!(st["stretched"], 3);
        assert_eq!(st["keyCount"], 4);
        let frames: Vec<u64> = s.execute("animation.camera.info", json!({})).unwrap()["keys"]
            .as_array()
            .unwrap()
            .iter()
            .map(|k| k["frame"].as_u64().unwrap())
            .collect();
        assert_eq!(frames, vec![0, 4, 8, 9]);

        // Move [4, 8] by +2 -> [6, 10] in 1 Undo step (0 stays at 0, 9 stays at 9).
        s.execute("animation.camera.moveKeys", json!({"frames": [4, 8], "delta": 2})).unwrap();
        let moved_frames: Vec<u64> = s.execute("animation.camera.info", json!({})).unwrap()["keys"]
            .as_array()
            .unwrap()
            .iter()
            .map(|k| k["frame"].as_u64().unwrap())
            .collect();
        assert_eq!(moved_frames, vec![0, 6, 9, 10]);
        assert!(s.undo());

        // Duplicate [0, 4] -> pasted after 4 (frames 5, 9 — wait: 9 already exists, updates cleanly)
        s.execute("animation.camera.duplicateKeys", json!({"frames": [0, 4], "offset": 1})).unwrap();
        assert!(s.undo());

        // Clipboard copyKeys + pasteKeys without explicit `keys`, and cutKeys + deleteKeys.
        s.execute("animation.camera.copyKeys", json!({"frames": [0, 8]})).unwrap();
        let pasted = s.execute("animation.camera.pasteKeys", json!({"atFrame": 12})).unwrap();
        assert_eq!(pasted["pasted"], 2);
        let cut = s.execute("animation.camera.cutKeys", json!({"frames": [12, 20]})).unwrap();
        assert_eq!(cut["cut"], 2);
        let del = s.execute("animation.camera.deleteKeys", json!({"frames": [4, 8]})).unwrap();
        assert_eq!(del["deleted"], 2);

        // Prev / Next Key navigation.
        s.execute("timeline.setFrame", json!({"frame": 0})).unwrap();
        let nk = s.execute("animation.camera.nextKey", json!({})).unwrap();
        assert_eq!(nk["frame"], 9);
        assert_eq!(nk["moved"], true);
        let pk = s.execute("animation.camera.prevKey", json!({})).unwrap();
        assert_eq!(pk["frame"], 0);

        // Handheld "medium" / "strong" aliases + updateImpact.
        let hh = s.execute("animation.camera.shake.setHandheld", json!({"enabled": true, "preset": "medium"})).unwrap();
        assert_eq!(hh["handheld"]["preset"], "documentary");
        let imp = s.execute("animation.camera.shake.addImpact", json!({"startFrame": 2, "durationFrames": 6})).unwrap();
        let imp_id = imp["impact"]["id"].as_u64().unwrap();
        let upd = s.execute("animation.camera.shake.updateImpact", json!({"id": imp_id, "durationFrames": 12, "intensity": 40.0})).unwrap();
        assert_eq!(upd["impact"]["durationFrames"], 12);
    }

    #[test]
    fn camera_edit_keys_atomic_single_undo() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 64, "height": 48})).unwrap();
        s.execute("timeline.create", json!({"duration": 30, "fps": 24.0})).unwrap();
        s.execute("animation.camera.enable", json!({"enabled": true})).unwrap();
        s.execute("animation.camera.setKey", json!({"frame": 2, "x": 10.0, "y": 5.0, "zoom": 1.0, "rotation": 0.0})).unwrap();
        s.execute("animation.camera.setKey", json!({"frame": 8, "x": 40.0, "y": -5.0, "zoom": 1.5, "rotation": 10.0})).unwrap();

        let past_before = s.active().unwrap().history.past_len();
        let res = s
            .execute(
                "animation.camera.editKeys",
                json!({
                    "edits": [
                        { "origFrame": 2, "newFrame": 4, "x": 25.0, "interpX": "easeInOut", "breakdown": true },
                        { "origFrame": 8, "newFrame": 14, "zoom": 2.5, "interpZoom": { "bezier": { "cp1": [0.33, 0.0], "cp2": [0.67, 1.0] } } }
                    ]
                }),
            )
            .unwrap();
        assert_eq!(res["edited"], 2);
        assert_eq!(s.active().unwrap().history.past_len(), past_before + 1, "must commit in 1 Undo step");

        let info = s.execute("animation.camera.info", json!({})).unwrap();
        let keys = info["keys"].as_array().unwrap();
        let k4 = keys.iter().find(|k| k["frame"] == 4).unwrap();
        assert!((k4["x"].as_f64().unwrap() - 25.0).abs() < 1e-4);
        assert_eq!(k4["breakdown"], true);
        assert_eq!(k4["interpX"], "easeInOut");
        let k14 = keys.iter().find(|k| k["frame"] == 14).unwrap();
        assert!((k14["zoom"].as_f64().unwrap() - 2.5).abs() < 1e-4);

        assert!(s.undo());
        assert_eq!(s.active().unwrap().history.past_len(), past_before);
        let keys_after = s.execute("animation.camera.info", json!({})).unwrap()["keys"].as_array().unwrap().clone();
        assert!(keys_after.iter().any(|k| k["frame"] == 2 && (k["x"].as_f64().unwrap() - 10.0).abs() < 1e-4 && k["breakdown"] == false));
        assert!(keys_after.iter().any(|k| k["frame"] == 8 && (k["zoom"].as_f64().unwrap() - 1.5).abs() < 1e-4));
    }

    #[test]
    fn camera_breakdown_proportional_slide_and_undo() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 64, "height": 48})).unwrap();
        s.execute("timeline.create", json!({"duration": 40, "fps": 24.0})).unwrap();
        s.execute("animation.camera.enable", json!({"enabled": true})).unwrap();
        s.execute("animation.camera.setKey", json!({"frame": 0, "x": 0.0, "breakdown": false})).unwrap();
        s.execute("animation.camera.setKey", json!({"frame": 4, "x": 50.0, "breakdown": true})).unwrap();
        s.execute("animation.camera.setKey", json!({"frame": 10, "x": 100.0, "breakdown": false})).unwrap();

        // Moving normal key 10 -> 20 slides breakdown 4 -> 8 (4/10 * 20 = 8).
        s.execute("animation.camera.moveKeys", json!({"frames": [10], "delta": 10})).unwrap();
        let frames_after_move: Vec<(u64, bool)> = s.execute("animation.camera.info", json!({})).unwrap()["keys"]
            .as_array()
            .unwrap()
            .iter()
            .map(|k| (k["frame"].as_u64().unwrap(), k["breakdown"].as_bool().unwrap()))
            .collect();
        assert_eq!(frames_after_move, vec![(0, false), (8, true), (20, false)]);

        assert!(s.undo());
        let frames_restored: Vec<(u64, bool)> = s.execute("animation.camera.info", json!({})).unwrap()["keys"]
            .as_array()
            .unwrap()
            .iter()
            .map(|k| (k["frame"].as_u64().unwrap(), k["breakdown"].as_bool().unwrap()))
            .collect();
        assert_eq!(frames_restored, vec![(0, false), (4, true), (10, false)]);

        // Atomic editKeys moving 10 -> 20 also slides breakdown 4 -> 8 in 1 Undo step.
        s.execute("animation.camera.editKeys", json!({"edits": [{"origFrame": 10, "newFrame": 20, "x": 120.0}]})).unwrap();
        let frames_after_edit: Vec<(u64, bool)> = s.execute("animation.camera.info", json!({})).unwrap()["keys"]
            .as_array()
            .unwrap()
            .iter()
            .map(|k| (k["frame"].as_u64().unwrap(), k["breakdown"].as_bool().unwrap()))
            .collect();
        assert_eq!(frames_after_edit, vec![(0, false), (8, true), (20, false)]);

        assert!(s.undo());
        let frames_restored2: Vec<(u64, bool)> = s.execute("animation.camera.info", json!({})).unwrap()["keys"]
            .as_array()
            .unwrap()
            .iter()
            .map(|k| (k["frame"].as_u64().unwrap(), k["breakdown"].as_bool().unwrap()))
            .collect();
        assert_eq!(frames_restored2, vec![(0, false), (4, true), (10, false)]);

        // slideBreakdowns: false keeps breakdown pinned at 4.
        s.execute("animation.camera.editKeys", json!({"edits": [{"origFrame": 10, "newFrame": 20}], "slideBreakdowns": false})).unwrap();
        let frames_no_slide: Vec<u64> = s.execute("animation.camera.info", json!({})).unwrap()["keys"]
            .as_array()
            .unwrap()
            .iter()
            .map(|k| k["frame"].as_u64().unwrap())
            .collect();
        assert_eq!(frames_no_slide, vec![0, 4, 20]);
    }

    fn assert_duplicate_camera_atomic(s: &mut Session, src_id: u64) -> u64 {
        let past_before = s.active().unwrap().history.past_len();
        let dup = s.execute("animation.camera.duplicate", json!({"cameraId": src_id})).unwrap();
        let dup_id = dup["cameraId"].as_u64().unwrap();
        assert_ne!(dup_id, src_id);
        assert_eq!(dup["name"], "Hero Cam Copy");
        assert_eq!(dup["active"], true);
        assert_eq!(dup["keyCount"], 3);
        assert_eq!(s.active().unwrap().history.past_len(), past_before + 1);

        let dup_info = s.execute("animation.camera.info", json!({"cameraId": dup_id})).unwrap();
        assert_eq!(dup_info["locked"], false);
        assert_eq!(dup_info["keyCount"], 3);
        assert_eq!(dup_info["handheld"]["enabled"], true);
        assert_eq!(dup_info["motionBlur"]["enabled"], true);
        assert_eq!(dup_info["motionBlur"]["samples"], 6);

        assert!(s.undo());
        assert_eq!(s.active().unwrap().history.past_len(), past_before);
        assert_eq!(s.execute("animation.camera.info", json!({})).unwrap()["cameraId"], src_id);
        assert!(s.redo());
        dup_id
    }

    fn assert_hold_pose_atomic(s: &mut Session, src_id: u64, dup_id: u64) {
        assert!(s.execute("animation.camera.holdPose", json!({"cameraId": src_id, "startFrame": 4, "endFrame": 16, "x": 15.0})).is_err());

        s.execute(
            "animation.camera.setKey",
            json!({"cameraId": dup_id, "frame": 4, "x": 20.0, "y": 33.0, "interpX": "easeIn", "interpY": "easeOut"}),
        )
        .unwrap();
        s.execute("animation.camera.setLocks", json!({"cameraId": dup_id, "lockY": true})).unwrap();

        let past_before = s.active().unwrap().history.past_len();
        let held = s
            .execute(
                "animation.camera.holdPose",
                json!({"cameraId": dup_id, "startFrame": 4, "endFrame": 16, "x": 55.0, "y": 99.0, "zoom": 1.8, "rotation": -10.0}),
            )
            .unwrap();
        assert_eq!(held["cameraId"], dup_id);
        assert_eq!(held["startFrame"], 4);
        assert_eq!(held["endFrame"], 16);
        assert_eq!(s.active().unwrap().history.past_len(), past_before + 1);

        let info_after = s.execute("animation.camera.info", json!({"cameraId": dup_id, "frame": 10})).unwrap();
        let keys = info_after["keys"].as_array().unwrap();
        let frames: Vec<u64> = keys.iter().map(|k| k["frame"].as_u64().unwrap()).collect();
        assert_eq!(frames, vec![0, 4, 16]);
        let k4 = keys.iter().find(|k| k["frame"] == 4).unwrap();
        assert_eq!(k4["interp"], "hold");
        assert!(k4.get("interpX").is_none());
        assert!(k4.get("interpY").is_none());
        assert!((k4["x"].as_f64().unwrap() - 55.0).abs() < 1e-4);
        assert!((k4["y"].as_f64().unwrap() - 33.0).abs() < 1e-4);
        let k16 = keys.iter().find(|k| k["frame"] == 16).unwrap();
        assert_eq!(k16["interp"], "easeOut");
        assert!((k16["x"].as_f64().unwrap() - 55.0).abs() < 1e-4);
        assert!((k16["zoom"].as_f64().unwrap() - 1.8).abs() < 1e-4);
        assert!((info_after["pose"]["x"].as_f64().unwrap() - 55.0).abs() < 1e-4);

        assert!(s.undo());
        let restored: Vec<u64> = s.execute("animation.camera.info", json!({"cameraId": dup_id})).unwrap()["keys"]
            .as_array()
            .unwrap()
            .iter()
            .map(|k| k["frame"].as_u64().unwrap())
            .collect();
        assert_eq!(restored, vec![0, 4, 8, 16]);
    }

    fn assert_duplicate_and_hold_reject_hostile(s: &mut Session) {
        let overlong = "a".repeat(129);
        for bad_dup in [
            json!("bad"),
            json!({"name": ""}),
            json!({"name": "   "}),
            json!({"name": overlong}),
            json!({"name": 123}),
            json!({"select": "yes"}),
            json!({"cameraId": 9999}),
        ] {
            assert!(s.execute("animation.camera.duplicate", bad_dup.clone()).is_err(), "duplicate accepted {bad_dup}");
        }
        for bad_hold in [
            json!("bad"),
            json!({}),
            json!({"startFrame": 10, "endFrame": 5}),
            json!({"startFrame": 0, "endFrame": 999}),
            json!({"startFrame": 0, "endFrame": 5, "zoom": 0.0}),
            json!({"startFrame": 0, "endFrame": 5, "rotation": 9999.0}),
            json!({"startFrame": 0, "endFrame": 5, "x": 999999.0}),
            json!({"startFrame": 0, "endFrame": 5, "clearInterior": "yes"}),
        ] {
            assert!(s.execute("animation.camera.holdPose", bad_hold.clone()).is_err(), "holdPose accepted {bad_hold}");
        }
    }

    #[test]
    fn duplicate_and_hold_pose_commands_are_atomic_and_reject_hostile_params() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 128, "height": 72})).unwrap();
        s.execute("timeline.create", json!({"duration": 30, "fps": 24.0})).unwrap();

        let src_id = s
            .execute("animation.camera.add", json!({"name": "Hero Cam", "aspectPreset": "16:9"}))
            .unwrap()["cameraId"]
            .as_u64()
            .unwrap();
        s.execute("animation.camera.setKey", json!({"cameraId": src_id, "frame": 0, "x": 12.0, "y": -6.0, "zoom": 1.4, "rotation": 5.0}))
            .unwrap();
        s.execute("animation.camera.setKey", json!({"cameraId": src_id, "frame": 8, "x": 40.0, "y": 10.0, "zoom": 2.0, "interp": "easeIn"}))
            .unwrap();
        s.execute("animation.camera.setKey", json!({"cameraId": src_id, "frame": 16, "x": 80.0, "y": 20.0, "zoom": 2.5, "interp": "easeOut"}))
            .unwrap();
        s.execute("animation.camera.shake.setHandheld", json!({"cameraId": src_id, "enabled": true, "preset": "subtle"}))
            .unwrap();
        s.execute("animation.camera.setMotionBlur", json!({"cameraId": src_id, "enabled": true, "samples": 6, "shutterAngle": 120.0}))
            .unwrap();
        s.execute("animation.camera.setSettings", json!({"cameraId": src_id, "locked": true})).unwrap();

        let dup_id = assert_duplicate_camera_atomic(&mut s, src_id);
        assert_hold_pose_atomic(&mut s, src_id, dup_id);
        assert_duplicate_and_hold_reject_hostile(&mut s);
    }

    fn assert_apply_preset_rejects_hostile(s: &mut Session) {
        for bad_preset in [
            json!("bad"),
            json!({}),
            json!({"startFrame": 10, "endFrame": 5, "keys": [{"frame": 5, "x": 1.0}]}),
            json!({"startFrame": 0, "endFrame": 999, "keys": [{"frame": 0}]}),
            json!({"startFrame": 0, "endFrame": 10, "keys": []}),
            json!({"startFrame": 0, "endFrame": 10, "keys": "nope"}),
            json!({"startFrame": 0, "endFrame": 10, "keys": [{"frame": 999}]}),
            json!({"startFrame": 0, "endFrame": 10, "keys": [{"frame": 5, "zoom": 0.0}]}),
            json!({"startFrame": 0, "endFrame": 10, "keys": [{"frame": 5, "rotation": 9999.0}]}),
            json!({"startFrame": 0, "endFrame": 10, "keys": [{"frame": 5}], "replaceRange": "yes"}),
            json!({"startFrame": 0, "endFrame": 10, "keys": [{"frame": 5}], "enableCamera": 1}),
            json!({"startFrame": 0, "endFrame": 10, "keys": [{"frame": 5}], "impactShake": "bad"}),
            json!({"startFrame": 0, "endFrame": 10, "keys": [{"frame": 5}], "impactShake": {"startFrame": 5, "durationFrames": 0, "intensity": 10.0, "decay": 3.0}}),
            json!({"startFrame": 0, "endFrame": 10, "keys": [{"frame": 5}], "impactShake": {"startFrame": 5, "durationFrames": 6, "intensity": -1.0, "decay": 3.0}}),
            json!({"startFrame": 0, "endFrame": 10, "keys": [{"frame": 5}], "impactShake": {"startFrame": 5, "durationFrames": 6, "intensity": 10.0, "decay": 99.0}}),
        ] {
            assert!(
                s.execute("animation.camera.applyPreset", bad_preset.clone()).is_err(),
                "applyPreset accepted hostile payload: {bad_preset}"
            );
        }
    }

    #[test]
    fn apply_preset_command_is_atomic_replaces_range_honors_locks_and_rejects_hostile() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 128, "height": 72})).unwrap();
        s.execute("timeline.create", json!({"duration": 30, "fps": 24.0})).unwrap();

        // Seed keys before (F2), inside (F8, F12), and after (F25) the target range 5..=15.
        s.execute("animation.camera.enable", json!({"enabled": true})).unwrap();
        s.execute("animation.camera.deleteKey", json!({"frame": 0})).unwrap();
        s.execute("animation.camera.setKey", json!({"frame": 2, "x": 10.0, "y": -5.0, "zoom": 1.2, "rotation": 4.0})).unwrap();
        s.execute("animation.camera.setKey", json!({"frame": 8, "x": 30.0, "y": 15.0, "zoom": 1.5, "rotation": 10.0})).unwrap();
        s.execute("animation.camera.setKey", json!({"frame": 12, "x": 50.0, "y": 25.0, "zoom": 1.8, "rotation": 15.0})).unwrap();
        s.execute("animation.camera.setKey", json!({"frame": 25, "x": 90.0, "y": 40.0, "zoom": 2.0, "rotation": 20.0})).unwrap();

        let res = s
            .execute(
                "animation.camera.applyPreset",
                json!({
                    "startFrame": 5,
                    "endFrame": 15,
                    "replaceRange": true,
                    "keys": [
                        {"frame": 5, "x": 100.0, "y": 0.0, "zoom": 1.0, "rotation": 0.0, "interp": "easeInOut"},
                        {"frame": 10, "x": 150.0, "y": -20.0, "zoom": 1.6, "rotation": -8.0, "interp": "easeOut"},
                        {"frame": 15, "x": 200.0, "y": 0.0, "zoom": 2.2, "rotation": 0.0, "interp": "linear"}
                    ],
                    "impactShake": {
                        "startFrame": 10,
                        "durationFrames": 6,
                        "intensity": 18.0,
                        "decay": 3.5,
                        "seed": 42
                    },
                    "enableCamera": true
                }),
            )
            .unwrap();
        assert_eq!(res["appliedKeys"], 3);
        assert_eq!(res["startFrame"], 5);
        assert_eq!(res["endFrame"], 15);
        assert_eq!(res["keyCount"], 5);

        let info = s.execute("animation.camera.info", json!({})).unwrap();
        let frames: Vec<u64> = info["keys"].as_array().unwrap().iter().map(|k| k["frame"].as_u64().unwrap()).collect();
        assert_eq!(frames, vec![2, 5, 10, 15, 25], "interior F8/F12 replaced while F2 and F25 preserved");
        assert_eq!(info["impactShakes"].as_array().unwrap().len(), 1);

        // Single undo restores both interior keys and removes the impact shake atomically.
        assert!(s.undo());
        let undone = s.execute("animation.camera.info", json!({})).unwrap();
        let undone_frames: Vec<u64> = undone["keys"].as_array().unwrap().iter().map(|k| k["frame"].as_u64().unwrap()).collect();
        assert_eq!(undone_frames, vec![2, 8, 12, 25]);
        assert!(undone["impactShakes"].as_array().unwrap().is_empty());

        // Channel locks preserve pre-deletion base values on locked channels (X and Rotation).
        s.execute("animation.camera.setLocks", json!({"lockX": true, "lockRot": true})).unwrap();
        let orig_f8 = s.execute("animation.camera.info", json!({"frame": 8})).unwrap()["pose"].clone();
        s.execute(
            "animation.camera.applyPreset",
            json!({
                "startFrame": 5,
                "endFrame": 15,
                "replaceRange": true,
                "keys": [
                    {"frame": 8, "x": -400.0, "y": 77.0, "zoom": 2.4, "rotation": 45.0, "interp": "linear"}
                ]
            }),
        )
        .unwrap();
        let locked_f8 = s.execute("animation.camera.info", json!({"frame": 8})).unwrap()["pose"].clone();
        assert!((locked_f8["x"].as_f64().unwrap() - orig_f8["x"].as_f64().unwrap()).abs() < 1e-4, "locked X kept original base");
        assert!((locked_f8["rotation"].as_f64().unwrap() - orig_f8["rotation"].as_f64().unwrap()).abs() < 1e-4, "locked Rotation kept original base");
        assert!((locked_f8["y"].as_f64().unwrap() - 77.0).abs() < 1e-4, "unlocked Y updated");
        assert!((locked_f8["zoom"].as_f64().unwrap() - 2.4).abs() < 1e-4, "unlocked Zoom updated");

        // Locked camera track must reject applyPreset.
        s.execute("animation.camera.setSettings", json!({"locked": true})).unwrap();
        assert!(
            s.execute(
                "animation.camera.applyPreset",
                json!({"startFrame": 0, "endFrame": 5, "keys": [{"frame": 0, "x": 1.0}]})
            )
            .is_err()
        );
        s.execute("animation.camera.setSettings", json!({"locked": false})).unwrap();

        assert_apply_preset_rejects_hostile(&mut s);
    }

    #[test]
    fn apply_preset_supports_multiple_impact_shakes_and_replaces_in_range() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 128, "height": 72})).unwrap();
        s.execute("timeline.create", json!({"duration": 40, "fps": 24.0})).unwrap();
        s.execute("animation.camera.enable", json!({"enabled": true})).unwrap();

        // Seed outside-range impact shakes at F2 and F35 that must survive range 5..=25 replacement.
        s.execute(
            "animation.camera.shake.addImpact",
            json!({"startFrame": 2, "durationFrames": 4, "intensity": 10.0, "decay": 3.0, "seed": 1}),
        )
        .unwrap();
        s.execute(
            "animation.camera.shake.addImpact",
            json!({"startFrame": 35, "durationFrames": 4, "intensity": 10.0, "decay": 3.0, "seed": 2}),
        )
        .unwrap();

        // Apply preset with 2 impact shakes in one atomic Undo step.
        s.execute(
            "animation.camera.applyPreset",
            json!({
                "startFrame": 5,
                "endFrame": 25,
                "replaceRange": true,
                "keys": [
                    {"frame": 5, "x": 0.0, "y": 0.0, "zoom": 1.0, "rotation": 0.0},
                    {"frame": 25, "x": 40.0, "y": 0.0, "zoom": 1.3, "rotation": 0.0}
                ],
                "impactShakes": [
                    {"startFrame": 6, "durationFrames": 5, "intensity": 14.0, "decay": 3.0, "seed": 42},
                    {"startFrame": 18, "durationFrames": 6, "intensity": 18.0, "decay": 3.5, "seed": 43}
                ]
            }),
        )
        .unwrap();

        let info1 = s.execute("animation.camera.info", json!({})).unwrap();
        let shakes1 = info1["impactShakes"].as_array().unwrap();
        assert_eq!(shakes1.len(), 4);
        let frames1: Vec<u64> = shakes1.iter().map(|v| v["startFrame"].as_u64().unwrap()).collect();
        assert_eq!(frames1, vec![2, 35, 6, 18]);
        let ids1: BTreeSet<u64> = shakes1.iter().map(|v| v["id"].as_u64().unwrap()).collect();
        assert_eq!(ids1.len(), 4, "all impact shake ids must be unique");

        // Re-applying with replaceRange: true must replace in-range shakes (F6, F18) instead of stacking.
        s.execute(
            "animation.camera.applyPreset",
            json!({
                "startFrame": 5,
                "endFrame": 25,
                "replaceRange": true,
                "keys": [
                    {"frame": 5, "x": 0.0, "y": 0.0, "zoom": 1.0, "rotation": 0.0},
                    {"frame": 25, "x": 80.0, "y": 0.0, "zoom": 1.5, "rotation": 0.0}
                ],
                "impactShakes": [
                    {"startFrame": 8, "durationFrames": 5, "intensity": 16.0, "decay": 3.0, "seed": 100},
                    {"startFrame": 20, "durationFrames": 6, "intensity": 20.0, "decay": 3.5, "seed": 101}
                ]
            }),
        )
        .unwrap();

        let info2 = s.execute("animation.camera.info", json!({})).unwrap();
        let shakes2 = info2["impactShakes"].as_array().unwrap();
        assert_eq!(shakes2.len(), 4, "re-apply with replaceRange must not stack in-range shakes");
        let frames2: Vec<u64> = shakes2.iter().map(|v| v["startFrame"].as_u64().unwrap()).collect();
        assert_eq!(frames2, vec![2, 35, 8, 20]);

        // Single undo restores previous in-range shakes; second undo removes first batch atomically.
        assert!(s.undo());
        let after_undo1 = s.execute("animation.camera.info", json!({})).unwrap();
        let frames_u1: Vec<u64> = after_undo1["impactShakes"].as_array().unwrap().iter().map(|v| v["startFrame"].as_u64().unwrap()).collect();
        assert_eq!(frames_u1, vec![2, 35, 6, 18]);

        assert!(s.undo());
        let after_undo2 = s.execute("animation.camera.info", json!({})).unwrap();
        let frames_u2: Vec<u64> = after_undo2["impactShakes"].as_array().unwrap().iter().map(|v| v["startFrame"].as_u64().unwrap()).collect();
        assert_eq!(frames_u2, vec![2, 35]);

        // Hostile / invalid impactShakes payloads must be rejected with Err.
        let too_many: Vec<Value> = (0..=MAX_IMPACT_SHAKES)
            .map(|i| json!({"startFrame": (i % 20) as u32, "durationFrames": 4, "intensity": 10.0, "decay": 3.0, "seed": i as u64}))
            .collect();
        for bad_payload in [
            json!({"startFrame": 0, "endFrame": 10, "keys": [{"frame": 5}], "impactShakes": "bad"}),
            json!({"startFrame": 0, "endFrame": 10, "keys": [{"frame": 5}], "impactShakes": ["bad"]}),
            json!({"startFrame": 0, "endFrame": 10, "keys": [{"frame": 5}], "impactShakes": [{"startFrame": 5, "durationFrames": 0, "intensity": 10.0, "decay": 3.0}]}),
            json!({"startFrame": 0, "endFrame": 10, "keys": [{"frame": 5}], "impactShakes": [{"startFrame": 5, "durationFrames": 6, "intensity": -1.0, "decay": 3.0}]}),
            json!({"startFrame": 0, "endFrame": 10, "keys": [{"frame": 5}], "impactShakes": [{"startFrame": 5, "durationFrames": 6, "intensity": 10.0, "decay": 99.0}]}),
            json!({"startFrame": 0, "endFrame": 10, "keys": [{"frame": 5}], "impactShakes": [{"startFrame": 5, "durationFrames": 6, "intensity": 10.0, "decay": 3.0, "seed": "bad"}]}),
            json!({"startFrame": 0, "endFrame": 20, "keys": [{"frame": 5}], "impactShakes": too_many}),
        ] {
            assert!(
                s.execute("animation.camera.applyPreset", bad_payload.clone()).is_err(),
                "applyPreset accepted invalid impactShakes payload: {bad_payload}"
            );
        }
    }

    #[test]
    fn split_at_preserves_bezier_curve_and_trim_span_rescales_atomically() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 128, "height": 72})).unwrap();
        s.execute("timeline.create", json!({"duration": 40, "fps": 24.0})).unwrap();
        s.execute("animation.camera.enable", json!({"enabled": true})).unwrap();
        s.execute(
            "animation.camera.setKey",
            json!({
                "frame": 0,
                "x": 0.0,
                "y": 0.0,
                "zoom": 1.0,
                "rotation": 0.0,
                "interp": "bezier",
                "cp1": [0.80, 0.05],
                "cp2": [0.20, 0.95]
            }),
        )
        .unwrap();
        s.execute(
            "animation.camera.setKey",
            json!({"frame": 20, "x": 160.0, "y": -80.0, "zoom": 2.4, "rotation": 45.0, "interp": "linear"}),
        )
        .unwrap();

        // Snapshot exact Bezier trajectory across all 21 frames before splitAt.
        let before_poses: Vec<CameraPose> = {
            let track = s.active().unwrap().doc.active_camera().unwrap();
            (0..=20).map(|f| track.eval_base_at(f, 24.0)).collect()
        };

        let past_before = s.active().unwrap().history.past_len();
        let split_res = s.execute("animation.camera.splitAt", json!({"frame": 8})).unwrap();
        assert_eq!(split_res["frame"], 8);
        assert_eq!(split_res["keyCount"], 3);
        assert_eq!(split_res["alreadyKeyed"], false);
        assert_eq!(s.active().unwrap().history.past_len(), past_before + 1);

        // Verify evaluated poses match the original Bezier curve to < 1e-2 everywhere!
        {
            let track = s.active().unwrap().doc.active_camera().unwrap();
            for (f, orig) in before_poses.iter().enumerate() {
                let after = track.eval_base_at(f, 24.0);
                assert!((after.x - orig.x).abs() < 1e-2, "frame {f} x drift: {} vs {}", after.x, orig.x);
                assert!((after.y - orig.y).abs() < 1e-2, "frame {f} y drift: {} vs {}", after.y, orig.y);
                assert!((after.zoom - orig.zoom).abs() < 1e-2, "frame {f} zoom drift: {} vs {}", after.zoom, orig.zoom);
                assert!((after.rotation - orig.rotation).abs() < 1e-2, "frame {f} rot drift: {} vs {}", after.rotation, orig.rotation);
            }
        }

        // Calling splitAt on an already-keyed frame succeeds without altering key count or Undo stack.
        let dup_split = s.execute("animation.camera.splitAt", json!({"frame": 8})).unwrap();
        assert_eq!(dup_split["alreadyKeyed"], true);
        assert_eq!(dup_split["keyCount"], 3);

        // 1 Undo restores original 2 keys.
        assert!(s.undo());
        assert_eq!(s.execute("animation.camera.info", json!({})).unwrap()["keyCount"], 2);
        assert!(s.redo());
        assert_eq!(s.execute("animation.camera.info", json!({})).unwrap()["keyCount"], 3);

        // Add an ImpactShake inside 0..=20 and trimSpan 0..=20 -> 4..=34 (1.5x stretch).
        s.execute("animation.camera.shake.addImpact", json!({"startFrame": 10, "durationFrames": 6, "intensity": 20.0})).unwrap();
        let past_trim = s.active().unwrap().history.past_len();
        let trim_res = s
            .execute("animation.camera.trimSpan", json!({"startFrame": 0, "endFrame": 20, "newStartFrame": 4, "newEndFrame": 34}))
            .unwrap();
        assert_eq!(trim_res["movedKeys"], 3);
        assert_eq!(trim_res["startFrame"], 4);
        assert_eq!(trim_res["endFrame"], 34);
        assert_eq!(s.active().unwrap().history.past_len(), past_trim + 1);

        let info = s.execute("animation.camera.info", json!({})).unwrap();
        let frames: Vec<u64> = info["keys"].as_array().unwrap().iter().map(|k| k["frame"].as_u64().unwrap()).collect();
        assert_eq!(frames, vec![4, 16, 34]);
        let imp = &info["impactShakes"].as_array().unwrap()[0];
        assert_eq!(imp["startFrame"], 19);
        assert_eq!(imp["durationFrames"], 9);

        // 1 Undo restores pre-trim frames and impact shake.
        assert!(s.undo());
        let undone = s.execute("animation.camera.info", json!({})).unwrap();
        let undone_frames: Vec<u64> = undone["keys"].as_array().unwrap().iter().map(|k| k["frame"].as_u64().unwrap()).collect();
        assert_eq!(undone_frames, vec![0, 8, 20]);
        assert_eq!(undone["impactShakes"].as_array().unwrap()[0]["startFrame"], 10);

        // Hostile inputs rejected with Err.
        for bad in [json!("bad"), json!({"frame": 9999}), json!({"cameraId": 9999})] {
            assert!(s.execute("animation.camera.splitAt", bad).is_err());
        }
        for bad in [
            json!("bad"),
            json!({}),
            json!({"startFrame": 10, "endFrame": 10, "newStartFrame": 0, "newEndFrame": 5}),
            json!({"startFrame": 0, "endFrame": 10, "newStartFrame": 8, "newEndFrame": 4}),
            json!({"startFrame": 0, "endFrame": 999, "newStartFrame": 0, "newEndFrame": 5}),
            json!({"startFrame": 25, "endFrame": 30, "newStartFrame": 25, "newEndFrame": 35}),
        ] {
            assert!(s.execute("animation.camera.trimSpan", bad).is_err());
        }
    }

    #[test]
    fn follow_layer_tracks_animated_cel_bounds_and_honors_locks() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 200, "height": 100})).unwrap();
        s.execute("timeline.create", json!({"duration": 10, "fps": 24.0})).unwrap();

        // Populate an animated VideoData layer with two distinct drawn cels:
        // frames 0..=4: box at x=[20..40], y=[40..60] -> center (30, 50) -> offset (-70, 0)
        // frames 5..=9: box at x=[160..180], y=[10..30] -> center (170, 20) -> offset (+70, -30)
        let layer_id = s.active().unwrap().selected_layers()[0];
        let fmt = photocraft_doc::PixelFormat::RGBA8;
        let mut s_left = photocraft_raster::Surface::new(fmt);
        s_left.fill_rect(photocraft_geom::Rect::new(20, 40, 40, 60), &[1.0, 0.2, 0.2, 1.0]);
        let mut s_right = photocraft_raster::Surface::new(fmt);
        s_right.fill_rect(photocraft_geom::Rect::new(160, 10, 180, 30), &[0.2, 0.8, 0.2, 1.0]);
        let frames_vec = vec![
            s_left.clone(),
            s_left.clone(),
            s_left.clone(),
            s_left.clone(),
            s_left,
            s_right.clone(),
            s_right.clone(),
            s_right.clone(),
            s_right.clone(),
            s_right,
        ];
        s.edit("Seed Video Layer", move |doc, _| {
            let path = doc.path_of(layer_id).unwrap();
            let layer = doc.layer_at_mut(&path).unwrap();
            layer.video = Some(photocraft_doc::VideoData::new(frames_vec, 24.0));
            Ok(Value::Null)
        })
        .unwrap();

        s.execute("animation.camera.enable", json!({"enabled": true})).unwrap();
        s.execute("animation.camera.setKey", json!({"frame": 0, "x": 0.0, "y": 12.0, "zoom": 1.0})).unwrap();
        // Lock Y channel so followLayer only animates X (and zoom when requested).
        s.execute("animation.camera.setLocks", json!({"lockY": true})).unwrap();

        let past_before = s.active().unwrap().history.past_len();
        let res = s
            .execute(
                "animation.camera.followLayer",
                json!({
                    "layer": layer_id.0,
                    "startFrame": 0,
                    "endFrame": 8,
                    "step": 2,
                    "smoothing": 0.0,
                    "padding": 1.25,
                    "trackZoom": true,
                    "replaceRange": true
                }),
            )
            .unwrap();
        assert_eq!(res["layerId"], layer_id.0);
        assert_eq!(res["generatedKeys"], 5);
        assert_eq!(s.active().unwrap().history.past_len(), past_before + 1);

        let info0 = s.execute("animation.camera.info", json!({"frame": 0})).unwrap();
        let info8 = s.execute("animation.camera.info", json!({"frame": 8})).unwrap();
        assert!((info0["pose"]["x"].as_f64().unwrap() - (-70.0)).abs() < 1e-2);
        assert!((info8["pose"]["x"].as_f64().unwrap() - 70.0).abs() < 1e-2);
        // Locked Y stays at 12.0 across the entire tracked range.
        assert!((info0["pose"]["y"].as_f64().unwrap() - 12.0).abs() < 1e-2);
        assert!((info8["pose"]["y"].as_f64().unwrap() - 12.0).abs() < 1e-2);
        // trackZoom=true zoomed in to frame the 20x20 box inside 200x100 with 1.25x padding (100 / 25 = 4.0x).
        assert!((info0["pose"]["zoom"].as_f64().unwrap() - 4.0).abs() < 1e-2);

        // 1 Undo restores original single key.
        assert!(s.undo());
        assert_eq!(s.execute("animation.camera.info", json!({})).unwrap()["keyCount"], 1);

        // Hostile params rejected with Err.
        for bad in [
            json!("bad"),
            json!({}),
            json!({"startFrame": 8, "endFrame": 2}),
            json!({"startFrame": 0, "endFrame": 999}),
            json!({"startFrame": 0, "endFrame": 4, "step": 0}),
            json!({"startFrame": 0, "endFrame": 4, "step": 501}),
            json!({"startFrame": 0, "endFrame": 4, "smoothing": 0.99}),
            json!({"startFrame": 0, "endFrame": 4, "padding": 0.5}),
            json!({"startFrame": 0, "endFrame": 4, "layer": 999_999}),
        ] {
            assert!(s.execute("animation.camera.followLayer", bad.clone()).is_err(), "accepted {bad}");
        }
    }

    #[test]
    fn test_multiplane_settings_and_undo() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 128, "height": 72})).unwrap();
        s.execute("timeline.create", json!({"duration": 20, "fps": 24.0})).unwrap();
        s.execute("animation.camera.enable", json!({"enabled": true})).unwrap();

        let past_before = s.active().unwrap().history.past_len();
        let res = s
            .execute(
                "animation.camera.setMultiplane",
                json!({
                    "enabled": true,
                    "focalLengthMm": 35.0,
                    "nearClip": 120.0,
                    "camZ": 250.0,
                    "dof": { "enabled": true, "focusZ": 180.0, "focusBand": 40.0, "aperture": 60.0, "maxBlurRadius": 32.0 },
                    "haze": { "enabled": true, "startZ": 200.0, "endZ": 1500.0, "density": 0.5, "colorRgb": [0.7, 0.8, 0.9] }
                }),
            )
            .unwrap();
        assert_eq!(s.active().unwrap().history.past_len(), past_before + 1);
        assert_eq!(res["multiplane"]["enabled"], true);

        let info = s.execute("animation.camera.info", json!({"frame": 0})).unwrap();
        assert_eq!(info["multiplane"]["enabled"], true);
        assert!((info["multiplane"]["focalLengthMm"].as_f64().unwrap() - 35.0).abs() < 1e-4);
        assert!((info["multiplane"]["nearClip"].as_f64().unwrap() - 120.0).abs() < 1e-4);
        assert!((info["depthPose"]["camZ"].as_f64().unwrap() - 250.0).abs() < 1e-4);
        assert!((info["depthPose"]["focusZ"].as_f64().unwrap() - 180.0).abs() < 1e-4);
        assert_eq!(info["multiplane"]["dof"]["enabled"], true);
        assert_eq!(info["multiplane"]["haze"]["enabled"], true);
        assert_eq!(info["hasDepthKey"], false);
        assert_eq!(info["depthKeyCount"], 0);

        assert!(s.undo());
        assert_eq!(s.active().unwrap().history.past_len(), past_before);
        let undone = s.execute("animation.camera.info", json!({"frame": 0})).unwrap();
        assert_eq!(undone["multiplane"]["enabled"], false);
        assert_eq!(undone["multiplane"]["dof"]["enabled"], false);
        assert_eq!(undone["multiplane"]["haze"]["enabled"], false);
        assert!((undone["depthPose"]["camZ"].as_f64().unwrap()).abs() < 1e-4);

        for bad in [
            json!("not-an-object"),
            json!({"focalLengthMm": 5.0}),
            json!({"focalLengthMm": 500.0}),
            json!({"nearClip": 0.0}),
            json!({"nearClip": 9999.0}),
            json!({"camZ": 99999.0}),
            json!({"dof": "bad"}),
            json!({"dof": {"aperture": 150.0}}),
            json!({"dof": {"maxBlurRadius": 200.0}}),
            json!({"dof": {"focusBand": -1.0}}),
            json!({"haze": {"density": 1.5}}),
            json!({"haze": {"colorRgb": [0.5, 0.5]}}),
            json!({"haze": {"colorRgb": [0.5, 1.5, 0.5]}}),
        ] {
            assert!(s.execute("animation.camera.setMultiplane", bad.clone()).is_err(), "accepted {bad}");
        }
    }

    #[test]
    fn test_depth_keys_crud_locks_and_undo() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 128, "height": 72})).unwrap();
        s.execute("timeline.create", json!({"duration": 30, "fps": 24.0})).unwrap();
        s.execute("animation.camera.enable", json!({"enabled": true})).unwrap();
        s.execute("animation.camera.setMultiplane", json!({"enabled": true})).unwrap();

        let k0 = s
            .execute(
                "animation.camera.setDepthKey",
                json!({"frame": 0, "camZ": 0.0, "focusZ": 100.0, "interp": "linear", "interpCamZ": "easeIn"}),
            )
            .unwrap();
        assert_eq!(k0["depthKeyCount"], 1);
        s.execute("animation.camera.setDepthKey", json!({"frame": 10, "camZ": 400.0, "focusZ": 500.0})).unwrap();

        let info5 = s.execute("animation.camera.info", json!({"frame": 5})).unwrap();
        assert_eq!(info5["depthKeyCount"], 2);
        assert_eq!(info5["hasDepthKey"], false);
        assert!((info5["depthPose"]["focusZ"].as_f64().unwrap() - 300.0).abs() < 1e-3);

        let locks_res = s.execute("animation.camera.setLocks", json!({"lockCamZ": true, "lockFocusZ": false})).unwrap();
        assert_eq!(locks_res["locks"]["camZ"], true);
        assert_eq!(locks_res["locks"]["focusZ"], false);

        s.execute("animation.camera.setDepthKey", json!({"frame": 10, "camZ": 999.0, "focusZ": 700.0})).unwrap();
        let info10 = s.execute("animation.camera.info", json!({"frame": 10})).unwrap();
        assert_eq!(info10["hasDepthKey"], true);
        assert!((info10["depthPose"]["camZ"].as_f64().unwrap() - 400.0).abs() < 1e-3, "locked camZ must stay 400");
        assert!((info10["depthPose"]["focusZ"].as_f64().unwrap() - 700.0).abs() < 1e-3, "unlocked focusZ updated");

        s.execute("animation.camera.setLocks", json!({"lockCamZ": false, "lockFocusZ": true})).unwrap();
        let past_before = s.active().unwrap().history.past_len();
        let edited = s
            .execute(
                "animation.camera.editDepthKeys",
                json!({
                    "edits": [
                        { "origFrame": 0, "newFrame": 2, "camZ": 50.0, "focusZ": -999.0, "clearChannelInterps": true },
                        { "origFrame": 10, "newFrame": 14, "camZ": 600.0, "focusZ": -999.0 }
                    ]
                }),
            )
            .unwrap();
        assert_eq!(edited["edited"], 2);
        assert_eq!(edited["frames"], json!([2, 14]));
        assert_eq!(s.active().unwrap().history.past_len(), past_before + 1);
        let info2 = s.execute("animation.camera.info", json!({"frame": 2})).unwrap();
        assert!((info2["depthPose"]["camZ"].as_f64().unwrap() - 50.0).abs() < 1e-3);
        assert!((info2["depthPose"]["focusZ"].as_f64().unwrap() - 100.0).abs() < 1e-3, "locked focusZ preserved");

        assert!(s.undo());
        let restored = s.execute("animation.camera.info", json!({"frame": 10})).unwrap();
        assert_eq!(restored["hasDepthKey"], true);
        assert!((restored["depthPose"]["camZ"].as_f64().unwrap() - 400.0).abs() < 1e-3);

        let del_past = s.active().unwrap().history.past_len();
        let del = s.execute("animation.camera.deleteDepthKeys", json!({"frames": [0, 10]})).unwrap();
        assert_eq!(del["deleted"], 2);
        assert_eq!(del["depthKeyCount"], 0);
        assert_eq!(s.active().unwrap().history.past_len(), del_past + 1);
        assert!(s.undo());
        assert_eq!(s.execute("animation.camera.info", json!({})).unwrap()["depthKeyCount"], 2);
    }

    #[test]
    fn test_layer_set_depth_distribute_z_and_damage() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 64, "height": 64})).unwrap();
        let bg = s.active().unwrap().selected_layers()[0];
        let l1 = photocraft_doc::LayerId(s.execute("layer.new.layer", json!({"name": "Mid"})).unwrap()["layer"].as_u64().unwrap());
        let l2 = photocraft_doc::LayerId(s.execute("layer.new.layer", json!({"name": "Near"})).unwrap()["layer"].as_u64().unwrap());

        let doc_before_z = s.active().unwrap().doc.clone();
        let r1 = s.execute("layer.setDepth", json!({"layer": bg.0, "zDepth": 300.0})).unwrap();
        assert_eq!(r1["count"], 1);
        let doc_after_z = s.active().unwrap().doc.clone();
        assert!((doc_after_z.layer(bg).unwrap().z_depth - 300.0).abs() < 1e-4);
        let dmg_z = crate::layer_multi_cmds::step_damage(&doc_before_z, &doc_after_z);
        assert!(dmg_z.is_none_or(|r| !r.is_empty()), "z_depth change must produce non-empty damage");

        let r2 = s.execute("layer.setDepth", json!({"layer": bg.0, "maintainSize": false})).unwrap();
        assert_eq!(r2["count"], 1);
        let doc_after_ms = s.active().unwrap().doc.clone();
        assert!(!doc_after_ms.layer(bg).unwrap().maintain_size);
        let dmg_ms = crate::layer_multi_cmds::step_damage(&doc_after_z, &doc_after_ms);
        assert!(dmg_ms.is_none_or(|r| !r.is_empty()), "maintain_size change must produce non-empty damage");

        s.execute("layer.select", json!({"layer": l1.0})).unwrap();
        s.execute("layer.select", json!({"layer": l2.0, "mode": "add"})).unwrap();
        let multi = s.execute("layer.setDepth", json!({"zDepth": -150.0, "maintainSize": false})).unwrap();
        assert_eq!(multi["count"], 2);
        assert!((s.active().unwrap().doc.layer(l1).unwrap().z_depth - (-150.0)).abs() < 1e-4);
        assert!((s.active().unwrap().doc.layer(l2).unwrap().z_depth - (-150.0)).abs() < 1e-4);

        let past_before = s.active().unwrap().history.past_len();
        let dist = s
            .execute(
                "layer.distributeZ",
                json!({"layers": [bg.0, l1.0, l2.0], "startZ": 400.0, "endZ": -200.0, "maintainSize": true}),
            )
            .unwrap();
        assert_eq!(dist["count"], 3);
        assert_eq!(s.active().unwrap().history.past_len(), past_before + 1);
        let doc_dist = &s.active().unwrap().doc;
        assert!((doc_dist.layer(bg).unwrap().z_depth - 400.0).abs() < 1e-4);
        assert!((doc_dist.layer(l1).unwrap().z_depth - 100.0).abs() < 1e-4);
        assert!((doc_dist.layer(l2).unwrap().z_depth - (-200.0)).abs() < 1e-4);
        assert!(doc_dist.layer(bg).unwrap().maintain_size);

        assert!(s.undo());
        assert_eq!(s.active().unwrap().history.past_len(), past_before);
        assert!((s.active().unwrap().doc.layer(bg).unwrap().z_depth - 300.0).abs() < 1e-4);
        assert!((s.active().unwrap().doc.layer(l1).unwrap().z_depth - (-150.0)).abs() < 1e-4);

        assert!(s.execute("layer.setDepth", json!({})).is_err());
        assert!(s.execute("layer.setDepth", json!({"zDepth": 99999.0})).is_err());
        assert!(s.execute("layer.distributeZ", json!({"layers": [bg.0], "startZ": 0.0, "endZ": 100.0})).is_err());
    }

    #[test]
    fn test_apply_preset_with_25d_depth_keys_single_undo() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 128, "height": 72})).unwrap();
        s.execute("timeline.create", json!({"duration": 30, "fps": 24.0})).unwrap();
        s.execute("animation.camera.enable", json!({"enabled": true})).unwrap();
        s.execute("animation.camera.setDepthKey", json!({"frame": 2, "camZ": -50.0, "focusZ": 0.0})).unwrap();
        s.execute("animation.camera.setDepthKey", json!({"frame": 8, "camZ": 100.0, "focusZ": 20.0})).unwrap();

        let past_before = s.active().unwrap().history.past_len();
        let res = s
            .execute(
                "animation.camera.applyPreset",
                json!({
                    "startFrame": 5,
                    "endFrame": 15,
                    "replaceRange": true,
                    "keys": [
                        { "frame": 5, "x": 0.0, "y": 0.0, "zoom": 1.0 },
                        { "frame": 15, "x": 80.0, "y": -20.0, "zoom": 1.5 }
                    ],
                    "enableMultiplane": true,
                    "dof": { "enabled": true, "focusZ": 120.0, "aperture": 45.0, "maxBlurRadius": 20.0 },
                    "haze": { "enabled": true, "startZ": 150.0, "endZ": 900.0, "density": 0.4, "colorRgb": [0.8, 0.85, 0.95] },
                    "depthKeys": [
                        { "frame": 5, "camZ": 0.0, "focusZ": 120.0, "interp": "easeInOut" },
                        { "frame": 15, "camZ": 300.0, "focusZ": 240.0, "interp": "linear" }
                    ]
                }),
            )
            .unwrap();
        assert_eq!(s.active().unwrap().history.past_len(), past_before + 1);
        assert_eq!(res["appliedKeys"], 2);
        assert_eq!(res["depthKeyCount"], 3);

        let info15 = s.execute("animation.camera.info", json!({"frame": 15})).unwrap();
        assert_eq!(info15["multiplane"]["enabled"], true);
        assert_eq!(info15["multiplane"]["dof"]["enabled"], true);
        assert_eq!(info15["multiplane"]["haze"]["enabled"], true);
        assert!((info15["pose"]["x"].as_f64().unwrap() - 80.0).abs() < 1e-3);
        assert!((info15["depthPose"]["camZ"].as_f64().unwrap() - 300.0).abs() < 1e-3);
        assert!((info15["depthPose"]["focusZ"].as_f64().unwrap() - 240.0).abs() < 1e-3);

        assert!(s.undo());
        assert_eq!(s.active().unwrap().history.past_len(), past_before);
        let undone = s.execute("animation.camera.info", json!({"frame": 8})).unwrap();
        assert_eq!(undone["keyCount"], 1);
        assert_eq!(undone["multiplane"]["enabled"], false);
        assert_eq!(undone["multiplane"]["dof"]["enabled"], false);
        assert_eq!(undone["multiplane"]["haze"]["enabled"], false);
        assert_eq!(undone["depthKeyCount"], 2);
        assert_eq!(undone["hasDepthKey"], true);
        assert!((undone["depthPose"]["camZ"].as_f64().unwrap() - 100.0).abs() < 1e-3);
    }

    fn setup_depth_sync_session() -> Session {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 128, "height": 72})).unwrap();
        s.execute("timeline.create", json!({"duration": 40, "fps": 24.0})).unwrap();
        s.execute("animation.camera.enable", json!({"enabled": true})).unwrap();
        s.execute("animation.camera.setMultiplane", json!({"enabled": true})).unwrap();
        s.execute("animation.camera.setKey", json!({"frame": 0, "x": 0.0, "y": 0.0, "zoom": 1.0})).unwrap();
        s.execute("animation.camera.setKey", json!({"frame": 10, "x": 100.0, "y": 20.0, "zoom": 1.5})).unwrap();
        s.execute(
            "animation.camera.setDepthKey",
            json!({"frame": 0, "camZ": 0.0, "focusZ": 100.0, "interp": "easeIn", "interpCamZ": "easeIn", "interpFocusZ": "easeOut"}),
        )
        .unwrap();
        s.execute("animation.camera.setDepthKey", json!({"frame": 10, "camZ": 300.0, "focusZ": 500.0, "interp": "linear"}))
            .unwrap();
        s
    }

    fn depth_frames(s: &Session) -> Vec<usize> {
        s.active()
            .unwrap()
            .doc
            .active_camera()
            .unwrap()
            .all_depth_key_frames()
            .into_iter()
            .map(|f| f as usize)
            .collect()
    }

    fn assert_depth_move_and_trim() {
        // 1. moveKeys + single Undo.
        let mut s = setup_depth_sync_session();
        let past0 = s.active().unwrap().history.past_len();
        s.execute("animation.camera.moveKeys", json!({"frames": [0, 10], "delta": 4})).unwrap();
        assert_eq!(s.active().unwrap().history.past_len(), past0 + 1);
        assert_eq!(depth_frames(&s), vec![4, 14]);
        assert!(s.undo());
        assert_eq!(depth_frames(&s), vec![0, 10]);

        // 2. trimSpan (combined + depth-only span) + single Undo.
        let past_trim = s.active().unwrap().history.past_len();
        s.execute(
            "animation.camera.trimSpan",
            json!({"startFrame": 0, "endFrame": 10, "newStartFrame": 2, "newEndFrame": 14}),
        )
        .unwrap();
        assert_eq!(s.active().unwrap().history.past_len(), past_trim + 1);
        assert_eq!(depth_frames(&s), vec![2, 14]);
        assert!(s.undo());
        assert_eq!(depth_frames(&s), vec![0, 10]);

        s.execute("animation.camera.setDepthKey", json!({"frame": 20, "camZ": 50.0, "focusZ": 60.0})).unwrap();
        s.execute("animation.camera.setDepthKey", json!({"frame": 28, "camZ": 150.0, "focusZ": 160.0})).unwrap();
        let past_depth_trim = s.active().unwrap().history.past_len();
        s.execute(
            "animation.camera.trimSpan",
            json!({"startFrame": 20, "endFrame": 28, "newStartFrame": 22, "newEndFrame": 32}),
        )
        .unwrap();
        assert_eq!(s.active().unwrap().history.past_len(), past_depth_trim + 1);
        assert_eq!(depth_frames(&s), vec![0, 10, 22, 32]);
        assert!(s.undo());
        assert_eq!(depth_frames(&s), vec![0, 10, 20, 28]);
    }

    fn assert_depth_reverse_and_stretch() {
        // 3. reverseKeys (values + curve inversion on interp, interp_cam_z, interp_focus_z) + single Undo.
        let mut s_rev = setup_depth_sync_session();
        let past_rev = s_rev.active().unwrap().history.past_len();
        s_rev.execute("animation.camera.reverseKeys", json!({"startFrame": 0, "endFrame": 10})).unwrap();
        assert_eq!(s_rev.active().unwrap().history.past_len(), past_rev + 1);
        let cam_rev = s_rev.active().unwrap().doc.active_camera().unwrap();
        let cz = &cam_rev.multiplane.cam_z_track.keys;
        let fz = &cam_rev.multiplane.focus_z_track.keys;
        assert_eq!(cz.len(), 2);
        assert_eq!(cz[0].frame, 0);
        assert!((cz[0].value - 300.0).abs() < 1e-3);
        assert!((fz[0].value - 500.0).abs() < 1e-3);
        assert_eq!(cz[0].interp, CameraInterp::EaseOut);
        assert_eq!(fz[0].interp, CameraInterp::EaseIn);
        assert_eq!(cz[1].frame, 10);
        assert!(cz[1].value.abs() < 1e-3);
        assert!((fz[1].value - 100.0).abs() < 1e-3);
        assert!(s_rev.undo());
        assert!((s_rev.active().unwrap().doc.active_camera().unwrap().multiplane.cam_z_track.keys[0].value).abs() < 1e-3);

        // 4. stretchKeys (with collision push-forward) + single Undo.
        let mut s_str = setup_depth_sync_session();
        s_str.execute("animation.camera.setDepthKey", json!({"frame": 5, "camZ": 120.0, "focusZ": 220.0})).unwrap();
        s_str.execute("animation.camera.setDepthKey", json!({"frame": 8, "camZ": 200.0, "focusZ": 300.0})).unwrap();
        let past_str = s_str.active().unwrap().history.past_len();
        s_str.execute("animation.camera.stretchKeys", json!({"startFrame": 0, "endFrame": 5, "factor": 2.0})).unwrap();
        assert_eq!(s_str.active().unwrap().history.past_len(), past_str + 1);
        assert_eq!(depth_frames(&s_str), vec![0, 10, 11, 12]);
        assert!(s_str.undo());
        assert_eq!(depth_frames(&s_str), vec![0, 5, 8, 10]);
    }

    fn assert_depth_copy_cut_paste() {
        // 5. copyKeys / cutKeys / pasteKeys + locks + 2D-only stale clipboard clear + explicit JSON keys.
        let mut s_cp = setup_depth_sync_session();
        s_cp.execute("animation.camera.copyKeys", json!({"startFrame": 0, "endFrame": 10})).unwrap();
        assert!(s_cp.camera_depth_clipboard.as_ref().is_some_and(|c| c.len() == 2));

        // Lock camZ, unlock focusZ, paste at frame 15 -> camZ evaluates target (300.0), focusZ pastes (100.0, 500.0).
        s_cp.execute("animation.camera.setLocks", json!({"lockCamZ": true, "lockFocusZ": false})).unwrap();
        let past_paste = s_cp.active().unwrap().history.past_len();
        s_cp.execute("animation.camera.pasteKeys", json!({"atFrame": 15})).unwrap();
        assert_eq!(s_cp.active().unwrap().history.past_len(), past_paste + 1);
        let p15 = s_cp.execute("animation.camera.info", json!({"frame": 15})).unwrap();
        assert!((p15["depthPose"]["camZ"].as_f64().unwrap() - 300.0).abs() < 1e-3, "locked camZ preserved on paste");
        assert!((p15["depthPose"]["focusZ"].as_f64().unwrap() - 100.0).abs() < 1e-3, "unlocked focusZ pasted");
        assert!(s_cp.undo());
        assert_eq!(depth_frames(&s_cp), vec![0, 10]);

        // Lock focusZ, unlock camZ, paste at frame 15 -> focusZ stays 500.0, camZ updates to 0.0.
        s_cp.execute("animation.camera.setLocks", json!({"lockCamZ": false, "lockFocusZ": true})).unwrap();
        s_cp.execute("animation.camera.pasteKeys", json!({"atFrame": 15})).unwrap();
        let p15b = s_cp.execute("animation.camera.info", json!({"frame": 15})).unwrap();
        assert!(p15b["depthPose"]["camZ"].as_f64().unwrap().abs() < 1e-3, "unlocked camZ pasted");
        assert!((p15b["depthPose"]["focusZ"].as_f64().unwrap() - 500.0).abs() < 1e-3, "locked focusZ preserved on paste");
        assert!(s_cp.undo());
        s_cp.execute("animation.camera.setLocks", json!({"lockCamZ": false, "lockFocusZ": false})).unwrap();

        // Explicit JSON "keys" must not pull stale clipboard depth keys.
        s_cp.execute("animation.camera.pasteKeys", json!({"atFrame": 20, "keys": [{"frame": 0, "x": 12.0}]}))
            .unwrap();
        assert_eq!(depth_frames(&s_cp), vec![0, 10]);

        // 2D-only copy must clear stale depth clipboard.
        s_cp.execute("animation.camera.copyKeys", json!({"frames": [20]})).unwrap();
        assert!(s_cp.camera_depth_clipboard.is_none(), "2D-only copy must clear stale depth clipboard");
        s_cp.execute("animation.camera.pasteKeys", json!({"atFrame": 25})).unwrap();
        assert_eq!(depth_frames(&s_cp), vec![0, 10]);

        // cutKeys removes both 2D and depth keys and populates clipboards; single Undo restores both.
        let past_cut = s_cp.active().unwrap().history.past_len();
        s_cp.execute("animation.camera.cutKeys", json!({"frames": [0, 10]})).unwrap();
        assert_eq!(s_cp.active().unwrap().history.past_len(), past_cut + 1);
        assert!(depth_frames(&s_cp).is_empty());
        assert!(s_cp.camera_depth_clipboard.as_ref().is_some_and(|c| c.len() == 2));
        assert!(s_cp.undo());
        assert_eq!(depth_frames(&s_cp), vec![0, 10]);
    }

    fn assert_depth_duplicate() {
        // 6. duplicateKeys (including locks + single Undo).
        let mut s_dup = setup_depth_sync_session();
        s_dup.execute("animation.camera.setLocks", json!({"lockCamZ": true, "lockFocusZ": false})).unwrap();
        let past_dup = s_dup.active().unwrap().history.past_len();
        s_dup.execute("animation.camera.duplicateKeys", json!({"frames": [0, 10], "offset": 3})).unwrap();
        assert_eq!(s_dup.active().unwrap().history.past_len(), past_dup + 1);
        assert_eq!(depth_frames(&s_dup), vec![0, 10, 13, 23]);
        let d13 = s_dup.execute("animation.camera.info", json!({"frame": 13})).unwrap();
        assert!((d13["depthPose"]["camZ"].as_f64().unwrap() - 300.0).abs() < 1e-3, "locked camZ preserved on duplicate");
        assert!((d13["depthPose"]["focusZ"].as_f64().unwrap() - 100.0).abs() < 1e-3, "unlocked focusZ duplicated");
        assert!(s_dup.undo());
        assert_eq!(depth_frames(&s_dup), vec![0, 10]);
    }

    fn assert_depth_split_and_nav() {
        // 7. splitAt curve continuity + alreadyKeyed when both keyed + single Undo.
        let mut s_sp = Session::new();
        s_sp.execute("file.new", json!({"width": 128, "height": 72})).unwrap();
        s_sp.execute("timeline.create", json!({"duration": 30, "fps": 24.0})).unwrap();
        s_sp.execute("animation.camera.enable", json!({"enabled": true})).unwrap();
        s_sp.execute("animation.camera.setMultiplane", json!({"enabled": true})).unwrap();
        s_sp.execute("animation.camera.setKey", json!({"frame": 0, "x": 0.0})).unwrap();
        s_sp.execute("animation.camera.setKey", json!({"frame": 20, "x": 200.0})).unwrap();
        s_sp.execute(
            "animation.camera.setDepthKey",
            json!({"frame": 0, "camZ": 0.0, "focusZ": 0.0, "interp": {"bezier": {"cp1": [0.2, 0.85], "cp2": [0.75, 0.15]}}}),
        )
        .unwrap();
        s_sp.execute("animation.camera.setDepthKey", json!({"frame": 20, "camZ": 400.0, "focusZ": 200.0}))
            .unwrap();
        let before_samples: Vec<CameraDepthPose> = [3.0, 7.0, 10.0, 14.0, 17.0]
            .into_iter()
            .map(|t| s_sp.active().unwrap().doc.active_camera().unwrap().multiplane.eval_depth_at_f64(t))
            .collect();
        let past_sp = s_sp.active().unwrap().history.past_len();
        let sp_res = s_sp.execute("animation.camera.splitAt", json!({"frame": 10})).unwrap();
        assert_eq!(sp_res["alreadyKeyed"], false);
        assert_eq!(s_sp.active().unwrap().history.past_len(), past_sp + 1);
        assert_eq!(depth_frames(&s_sp), vec![0, 10, 20]);
        let after_samples: Vec<CameraDepthPose> = [3.0, 7.0, 10.0, 14.0, 17.0]
            .into_iter()
            .map(|t| s_sp.active().unwrap().doc.active_camera().unwrap().multiplane.eval_depth_at_f64(t))
            .collect();
        for (a, b) in before_samples.iter().zip(&after_samples) {
            assert!((a.cam_z - b.cam_z).abs() < 0.05, "bezier split broke camZ curve: {a:?} vs {b:?}");
            assert!((a.focus_z - b.focus_z).abs() < 0.05, "bezier split broke focusZ curve: {a:?} vs {b:?}");
        }
        let sp_again = s_sp.execute("animation.camera.splitAt", json!({"frame": 10})).unwrap();
        assert_eq!(sp_again["alreadyKeyed"], true);
        assert!(s_sp.undo());
        assert_eq!(depth_frames(&s_sp), vec![0, 20]);

        // 8. prevKey / nextKey land on depth-only keyframes as well as 2D keyframes.
        let mut s_nav = Session::new();
        s_nav.execute("file.new", json!({"width": 128, "height": 72})).unwrap();
        s_nav.execute("timeline.create", json!({"duration": 30, "fps": 24.0})).unwrap();
        s_nav.execute("animation.camera.enable", json!({"enabled": true})).unwrap();
        s_nav.execute("animation.camera.setMultiplane", json!({"enabled": true})).unwrap();
        s_nav.execute("animation.camera.setKey", json!({"frame": 0, "x": 0.0})).unwrap();
        s_nav.execute("animation.camera.setDepthKey", json!({"frame": 7, "camZ": 150.0, "focusZ": 50.0})).unwrap();
        s_nav.execute("animation.camera.setKey", json!({"frame": 15, "x": 90.0})).unwrap();
        assert_eq!(s_nav.active().unwrap().doc.timeline.as_ref().unwrap().current, 0);
        let n1 = s_nav.execute("animation.camera.nextKey", json!({})).unwrap();
        assert_eq!(n1["frame"], 7);
        assert_eq!(n1["moved"], true);
        let n2 = s_nav.execute("animation.camera.nextKey", json!({})).unwrap();
        assert_eq!(n2["frame"], 15);
        let p1 = s_nav.execute("animation.camera.prevKey", json!({})).unwrap();
        assert_eq!(p1["frame"], 7);
        let p2 = s_nav.execute("animation.camera.prevKey", json!({})).unwrap();
        assert_eq!(p2["frame"], 0);
    }

    #[test]
    fn test_depth_keys_sync_across_bulk_and_navigation_commands() {
        assert_depth_move_and_trim();
        assert_depth_reverse_and_stretch();
        assert_depth_copy_cut_paste();
        assert_depth_duplicate();
        assert_depth_split_and_nav();
    }

    #[test]
    fn camera_set_post_fx_presets_patches_duplicate_undo_and_hostile_rejection() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 128, "height": 72})).unwrap();
        s.execute("timeline.create", json!({"duration": 24, "fps": 24.0})).unwrap();
        s.execute("animation.camera.enable", json!({"enabled": true})).unwrap();

        // Curated presets + override in 1 atomic Undo step.
        let past_before = s.active().unwrap().history.past_len();
        let res = s
            .execute(
                "animation.camera.setPostFx",
                json!({
                    "preset": "animeGlow",
                    "bloom": { "intensity": 1.25 },
                    "letterbox": { "enabled": true, "heightPct": 10.0 }
                }),
            )
            .unwrap();
        assert_eq!(s.active().unwrap().history.past_len(), past_before + 1);
        assert_eq!(res["postFx"]["enabled"], true);
        assert_eq!(res["postFx"]["bloom"]["enabled"], true);
        assert!((res["postFx"]["bloom"]["intensity"].as_f64().unwrap() - 1.25).abs() < 1e-4);
        assert_eq!(res["postFx"]["vignette"]["enabled"], true);
        assert_eq!(res["postFx"]["letterbox"]["enabled"], true);
        assert!((res["postFx"]["letterbox"]["heightPct"].as_f64().unwrap() - 10.0).abs() < 1e-4);

        // animation.camera.info reports postFx identically.
        let info = s.execute("animation.camera.info", json!({})).unwrap();
        assert_eq!(info["postFx"], res["postFx"]);

        // Test remaining curated presets.
        for (preset, check_ca, check_grain, check_lb) in [
            ("cinematic35mm", false, true, true),
            ("retroVhs", true, true, false),
            ("dramaticNoir", true, true, true),
            ("clean", false, false, false),
        ] {
            let r = s.execute("animation.camera.setPostFx", json!({"preset": preset})).unwrap();
            assert_eq!(r["postFx"]["chromaticAberration"]["enabled"], check_ca, "preset {preset} CA");
            assert_eq!(r["postFx"]["filmGrain"]["enabled"], check_grain, "preset {preset} grain");
            assert_eq!(r["postFx"]["letterbox"]["enabled"], check_lb, "preset {preset} letterbox");
        }

        // Nested patch + duplicate preserves post_fx.
        s.execute(
            "animation.camera.setPostFx",
            json!({
                "enabled": true,
                "bloom": { "enabled": true, "threshold": 0.6, "softKnee": 0.4, "intensity": 1.1, "radiusPx": 30.0, "tintRgb": [1.0, 0.9, 0.8] },
                "chromaticAberration": { "enabled": true, "strengthPx": 3.5, "radial": false },
                "vignette": { "enabled": true, "intensity": 0.5, "roundness": 0.6, "feather": 0.4, "colorRgb": [0.05, 0.02, 0.1] },
                "filmGrain": { "enabled": true, "amount": 0.2, "size": 2.0, "colored": true, "animated": false, "seed": 99 },
                "letterbox": { "enabled": true, "heightPct": 14.0, "opacity": 0.9, "colorRgb": [0.02, 0.02, 0.02] }
            }),
        )
        .unwrap();
        let src_pf = s.active().unwrap().doc.active_camera().unwrap().post_fx;
        let dup = s.execute("animation.camera.duplicate", json!({"name": "Dup PostFX", "select": true})).unwrap();
        let dup_id = dup["cameraId"].as_u64().unwrap();
        let dup_info = s.execute("animation.camera.info", json!({"cameraId": dup_id})).unwrap();
        let dup_pf: CameraPostFx = serde_json::from_value(dup_info["postFx"].clone()).unwrap();
        assert_eq!(dup_pf, src_pf, "duplicated camera must preserve post_fx identically");

        // reset: true restores default in 1 Undo step, and undo brings back src_pf.
        let past_reset = s.active().unwrap().history.past_len();
        let reset_r = s.execute("animation.camera.setPostFx", json!({"reset": true})).unwrap();
        assert_eq!(s.active().unwrap().history.past_len(), past_reset + 1);
        let reset_pf: CameraPostFx = serde_json::from_value(reset_r["postFx"].clone()).unwrap();
        assert_eq!(reset_pf, CameraPostFx::default());
        assert!(s.undo());
        assert_eq!(s.active().unwrap().doc.active_camera().unwrap().post_fx, src_pf);

        // Hostile-input rejection without mutating state.
        let before_hostile = s.active().unwrap().doc.active_camera().unwrap().post_fx;
        for bad_params in [
            json!({"preset": "unknownPreset"}),
            json!({"preset": 123}),
            json!({"bloom": {"intensity": 99.0}}),
            json!({"bloom": {"intensity": 1e308}}),
            json!({"bloom": {"threshold": "NaN"}}),
            json!({"bloom": {"radiusPx": 0.1}}),
            json!({"bloom": {"tintRgb": [1.0, 2.0]}}),
            json!({"bloom": {"tintRgb": [1.0, -0.1, 0.5]}}),
            json!({"chromaticAberration": {"strengthPx": -1.0}}),
            json!({"vignette": {"feather": 0.01}}),
            json!({"filmGrain": {"size": 10.0}}),
            json!({"filmGrain": {"seed": -5}}),
            json!({"letterbox": {"heightPct": 50.0}}),
            json!({"letterbox": "not-an-object"}),
            json!({"enabled": "yes"}),
        ] {
            assert!(
                s.execute("animation.camera.setPostFx", bad_params.clone()).is_err(),
                "expected hostile params to fail: {bad_params}"
            );
        }
        assert_eq!(
            s.active().unwrap().doc.active_camera().unwrap().post_fx,
            before_hostile,
            "rejected hostile inputs must not mutate post_fx"
        );
    }

    #[test]
    fn camera_set_particles_presets_patches_duplicate_undo_and_hostile_rejection() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 128, "height": 72})).unwrap();
        s.execute("timeline.create", json!({"duration": 24, "fps": 24.0})).unwrap();
        s.execute("animation.camera.enable", json!({"enabled": true})).unwrap();

        // Curated preset + field overrides in 1 atomic Undo step.
        let past_before = s.active().unwrap().history.past_len();
        let res = s
            .execute(
                "animation.camera.setParticles",
                json!({
                    "preset": "embers",
                    "count": 320,
                    "opacity": 0.9,
                    "windPxS": 75.0,
                    "seed": 777
                }),
            )
            .unwrap();
        assert_eq!(s.active().unwrap().history.past_len(), past_before + 1);
        assert_eq!(res["particles"]["enabled"], true);
        assert_eq!(res["particles"]["kind"], "embers");
        assert_eq!(res["particles"]["count"], 320);
        assert!((res["particles"]["opacity"].as_f64().unwrap() - 0.9).abs() < 1e-4);
        assert!((res["particles"]["windPxS"].as_f64().unwrap() - 75.0).abs() < 1e-4);
        assert_eq!(res["particles"]["additive"], true);
        assert_eq!(res["particles"]["seed"], 777);

        // animation.camera.info reports particles identically.
        let info = s.execute("animation.camera.info", json!({})).unwrap();
        assert_eq!(info["particles"], res["particles"]);

        // Undo reverts atomic preset + overrides cleanly, then test all 6 curated presets.
        assert!(s.undo());
        assert_eq!(s.active().unwrap().doc.active_camera().unwrap().particles, CameraParticles::default());

        for (preset, expected_kind, expected_count, expected_additive) in [
            ("rain", "rain", 1_200, false),
            ("snow", "snow", 220, false),
            ("blizzard", "snow", 4_500, false),
            ("sakura", "sakura", 140, false),
            ("dust", "dust", 160, true),
            ("embers", "embers", 180, true),
            ("heavyStorm", "rain", 3_600, false),
        ] {
            let r = s.execute("animation.camera.setParticles", json!({"preset": preset})).unwrap();
            assert_eq!(r["particles"]["enabled"], true, "preset {preset} enabled");
            assert_eq!(r["particles"]["kind"], expected_kind, "preset {preset} kind");
            assert_eq!(r["particles"]["count"], expected_count, "preset {preset} count");
            assert_eq!(r["particles"]["additive"], expected_additive, "preset {preset} additive");
        }

        // Full patch (including windMist, gustStrength, swirlStrength) + duplicate preserves particles identically.
        s.execute(
            "animation.camera.setParticles",
            json!({
                "enabled": true,
                "kind": "windMist",
                "count": 2_400,
                "sizePx": 18.5,
                "opacity": 0.82,
                "speedPxS": 90.0,
                "windPxS": -620.0,
                "turbulencePx": 42.0,
                "gustStrength": 0.75,
                "swirlStrength": 0.65,
                "zMin": -180.0,
                "zMax": 360.0,
                "colorRgb": [1.0, 0.72, 0.84],
                "secondaryColorRgb": [1.0, 0.90, 0.95],
                "additive": false,
                "seed": 404
            }),
        )
        .unwrap();
        let src_pt = s.active().unwrap().doc.active_camera().unwrap().particles;
        assert_eq!(src_pt.kind, ParticleKind::WindMist);
        assert!((src_pt.gust_strength - 0.75).abs() < 1e-4);
        assert!((src_pt.swirl_strength - 0.65).abs() < 1e-4);
        let dup = s.execute("animation.camera.duplicate", json!({"name": "Dup Particles", "select": true})).unwrap();
        let dup_id = dup["cameraId"].as_u64().unwrap();
        let dup_info = s.execute("animation.camera.info", json!({"cameraId": dup_id})).unwrap();
        let dup_pt: CameraParticles = serde_json::from_value(dup_info["particles"].clone()).unwrap();
        assert_eq!(dup_pt, src_pt, "duplicated camera must preserve particles identically");

        // reset: true restores default in 1 Undo step, and undo restores src_pt.
        let past_reset = s.active().unwrap().history.past_len();
        let reset_r = s.execute("animation.camera.setParticles", json!({"reset": true})).unwrap();
        assert_eq!(s.active().unwrap().history.past_len(), past_reset + 1);
        let reset_pt: CameraParticles = serde_json::from_value(reset_r["particles"].clone()).unwrap();
        assert_eq!(reset_pt, CameraParticles::default());
        assert!(s.undo());
        assert_eq!(s.active().unwrap().doc.active_camera().unwrap().particles, src_pt);

        // Hostile-input rejection without mutating state.
        assert_particles_hostile_inputs_rejected(&mut s);
    }

    fn assert_particles_hostile_inputs_rejected(s: &mut Session) {
        let before_hostile = s.active().unwrap().doc.active_camera().unwrap().particles;
        for bad_params in [
            json!({"preset": "unknownPreset"}),
            json!({"preset": 123}),
            json!({"kind": "tornado"}),
            json!({"kind": 42}),
            json!({"count": 15_001}),
            json!({"count": -5}),
            json!({"count": 10.5}),
            json!({"sizePx": 0.0}),
            json!({"sizePx": -1.0}),
            json!({"sizePx": 300.0}),
            json!({"sizePx": "NaN"}),
            json!({"opacity": 1.5}),
            json!({"speedPxS": 15_000.0}),
            json!({"windPxS": -15_000.0}),
            json!({"turbulencePx": -2.0}),
            json!({"turbulencePx": 2_000.0}),
            json!({"gustStrength": -0.1}),
            json!({"gustStrength": 1.5}),
            json!({"swirlStrength": -0.1}),
            json!({"swirlStrength": 1.5}),
            json!({"zMin": 400.0, "zMax": 100.0}),
            json!({"zMin": 90000.0}),
            json!({"colorRgb": [1.0, 0.5]}),
            json!({"colorRgb": [1.0, -0.1, 0.5]}),
            json!({"secondaryColorRgb": [1.2, 0.5, 0.5]}),
            json!({"seed": -1}),
            json!({"seed": "abc"}),
            json!({"additive": "yes"}),
            json!({"enabled": 1}),
        ] {
            assert!(
                s.execute("animation.camera.setParticles", bad_params.clone()).is_err(),
                "expected hostile params to fail: {bad_params}"
            );
        }
        assert_eq!(
            s.active().unwrap().doc.active_camera().unwrap().particles,
            before_hostile,
            "rejected hostile inputs must not mutate particles"
        );
    }

    #[test]
    fn particle_layers_crud_blizzard_storm_preset_and_camera_fx_keys_atomic_undo() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 128, "height": 72})).unwrap();
        s.execute("timeline.create", json!({"duration": 24, "fps": 24.0})).unwrap();
        assert!(s.execute("animation.camera.add", json!({})).is_ok());

        // Reject deleting the last remaining particle layer.
        assert!(s.execute("animation.camera.particles.deleteLayer", json!({"layerIndex": 0})).is_err());

        // Blizzard Storm preset atomically populates 3 layers in 1 Undo step.
        let bs = s.execute("animation.camera.setParticles", json!({"preset": "blizzardStorm"})).unwrap();
        assert_eq!(bs["layerCount"], 3);
        {
            let cam = s.active().unwrap().doc.active_camera().unwrap();
            assert_eq!(cam.particle_layer_count(), 3);
            assert_eq!(cam.particle_layer(0).unwrap().kind, ParticleKind::WindMist);
            assert_eq!(cam.particle_layer(1).unwrap().count, 4_500);
            assert_eq!(cam.particle_layer(2).unwrap().seed, 303);
        }
        assert!(s.undo());
        assert_eq!(s.active().unwrap().doc.active_camera().unwrap().particle_layer_count(), 1);
        assert!(s.redo());
        assert_eq!(s.active().unwrap().doc.active_camera().unwrap().particle_layer_count(), 3);

        // Keyframe FX on L2 Wind, Bloom, and Haze; duplicate L2 -> L4 clones FX keys.
        s.execute("animation.camera.fx.setKey", json!({"channel": "p2Wind", "frame": 0, "value": -1000.0})).unwrap();
        s.execute("animation.camera.fx.setKey", json!({"channel": "p2Wind", "frame": 10, "value": -200.0})).unwrap();
        s.execute("animation.camera.fx.setKey", json!({"channel": "bloomIntensity", "frame": 5, "value": 2.4})).unwrap();
        let dup = s.execute("animation.camera.particles.duplicateLayer", json!({"layerIndex": 1})).unwrap();
        assert_eq!(dup["layerIndex"], 3);
        assert_eq!(dup["layerCount"], 4);
        assert!(s.execute("animation.camera.particles.addLayer", json!({})).is_err(), "cannot exceed 4 layers");
        assert!(s.active().unwrap().doc.active_camera().unwrap().fx_track(CameraFxChannelId::ParticleWind(ParticleLayerSlot::L4)).is_some());

        // Delete L1 promotes L2->L1 and shifts FX slots down (L2->L1, L4->L3).
        let del = s.execute("animation.camera.particles.deleteLayer", json!({"layerIndex": 0})).unwrap();
        assert_eq!(del["layerCount"], 3);
        {
            let cam = s.active().unwrap().doc.active_camera().unwrap();
            assert_eq!(cam.particle_layer(0).unwrap().seed, 202);
            assert!(cam.fx_track(CameraFxChannelId::ParticleWind(ParticleLayerSlot::L1)).is_some());
            assert!(cam.fx_track(CameraFxChannelId::ParticleWind(ParticleLayerSlot::L3)).is_some());
            assert!(cam.fx_track(CameraFxChannelId::ParticleWind(ParticleLayerSlot::L4)).is_none());
        }

        // Atomic editKeys, deleteKey, clearChannel + Undo/Redo.
        s.execute(
            "animation.camera.fx.editKeys",
            json!({"channel": "p1Wind", "edits": [{"origFrame": 0, "newFrame": 2, "value": -800.0}, {"origFrame": 10, "newFrame": 12, "value": -100.0}]}),
        ).unwrap();
        assert!(s.active().unwrap().doc.active_camera().unwrap().fx_track(CameraFxChannelId::ParticleWind(ParticleLayerSlot::L1)).unwrap().key_at(2).is_some());
        assert!(s.undo());
        assert!(s.active().unwrap().doc.active_camera().unwrap().fx_track(CameraFxChannelId::ParticleWind(ParticleLayerSlot::L1)).unwrap().key_at(0).is_some());
        assert!(s.redo());
        s.execute("animation.camera.fx.deleteKey", json!({"channel": "p1Wind", "frame": 2})).unwrap();
        s.execute("animation.camera.fx.clearChannel", json!({"channel": "p1Wind"})).unwrap();
        assert!(s.active().unwrap().doc.active_camera().unwrap().fx_track(CameraFxChannelId::ParticleWind(ParticleLayerSlot::L1)).is_none());

        // Hostile inputs rejected.
        for (cmd, bad) in [
            ("animation.camera.setParticles", json!({"layerIndex": 4, "enabled": true})),
            ("animation.camera.particles.deleteLayer", json!({"layerIndex": -1})),
            ("animation.camera.fx.setKey", json!({"channel": "nope", "value": 1.0})),
            ("animation.camera.fx.setKey", json!({"channel": "hazeDensity", "value": 5.0})),
            ("animation.camera.fx.editKeys", json!({"channel": "bloomIntensity", "edits": []})),
        ] {
            assert!(s.execute(cmd, bad.clone()).is_err(), "expected {cmd} {bad} to fail");
        }
    }

    #[test]
    fn delete_fx_keys_batch_is_atomic_and_rejects_hostile() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 128, "height": 72})).unwrap();
        s.execute("timeline.create", json!({"duration": 24, "fps": 24.0})).unwrap();
        s.execute("animation.camera.add", json!({})).unwrap();

        for (frame, val) in [(0, 0.5), (5, 1.5), (10, 2.5)] {
            s.execute("animation.camera.fx.setKey", json!({"channel": "bloomIntensity", "frame": frame, "value": val})).unwrap();
        }
        let past_before = s.active().unwrap().history.past_len();
        let del = s.execute("animation.camera.fx.deleteKeys", json!({"channel": "bloomIntensity", "frames": [0, 10]})).unwrap();
        assert_eq!(del["deleted"], 2);
        assert_eq!(del["keyCount"], 1);
        assert_eq!(s.active().unwrap().history.past_len(), past_before + 1);
        {
            let tr = s.active().unwrap().doc.active_camera().unwrap().fx_track(CameraFxChannelId::BloomIntensity).unwrap();
            assert_eq!(tr.len(), 1);
            assert!(tr.key_at(5).is_some());
        }

        // Single Undo restores both deleted keys.
        assert!(s.undo());
        {
            let tr = s.active().unwrap().doc.active_camera().unwrap().fx_track(CameraFxChannelId::BloomIntensity).unwrap();
            assert_eq!(tr.len(), 3);
            assert!(tr.key_at(0).is_some() && tr.key_at(5).is_some() && tr.key_at(10).is_some());
        }
        assert!(s.redo());

        // Deleting the last remaining key removes the empty FX track entry.
        let del_last = s.execute("animation.camera.fx.deleteKeys", json!({"channel": "bloomIntensity", "frames": [5]})).unwrap();
        assert_eq!(del_last["deleted"], 1);
        assert_eq!(del_last["keyCount"], 0);
        assert!(s.active().unwrap().doc.active_camera().unwrap().fx_track(CameraFxChannelId::BloomIntensity).is_none());

        // Hostile inputs and locked camera fail with Err.
        s.execute("animation.camera.fx.setKey", json!({"channel": "bloomIntensity", "frame": 2, "value": 1.0})).unwrap();
        for bad in [
            json!({"channel": "bloomIntensity", "frames": []}),
            json!({"channel": "bloomIntensity", "frames": [999]}),
            json!({"channel": "bloomIntensity", "frames": [-1]}),
            json!({"channel": "bloomIntensity", "frames": "bad"}),
            json!({"channel": "unknownChannel", "frames": [2]}),
        ] {
            assert!(s.execute("animation.camera.fx.deleteKeys", bad.clone()).is_err(), "expected {bad} to fail");
        }
        s.execute("animation.camera.setSettings", json!({"locked": true})).unwrap();
        assert!(s.execute("animation.camera.fx.deleteKeys", json!({"channel": "bloomIntensity", "frames": [2]})).is_err());
    }

    #[test]
    fn camera_starts_static_per_channel_key_batch_edit_insert_and_infinity_atomic_undo() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 128, "height": 72})).unwrap();
        s.execute("timeline.create", json!({"duration": 30, "fps": 24.0})).unwrap();

        let en = s.execute("animation.camera.enable", json!({"enabled": true})).unwrap();
        assert_eq!(en["keyCount"], 0, "enable must start static with 0 keys");
        let added = s.execute("animation.camera.add", json!({"name": "Cam B"})).unwrap();
        let cam_b = added["cameraId"].as_u64().unwrap();
        let info_b = s.execute("animation.camera.info", json!({"cameraId": cam_b})).unwrap();
        assert_eq!(info_b["keyCount"], 0, "add must start static with 0 keys");

        // setChannelKey keys ONLY the targeted channel and honors per-channel locks.
        s.execute("animation.camera.setChannelKey", json!({"cameraId": cam_b, "channel": "zoom", "frame": 0, "value": 1.0, "interp": "easeInOut"}))
            .unwrap();
        s.execute("animation.camera.setChannelKey", json!({"cameraId": cam_b, "channel": "zoom", "frame": 10, "value": 4.0, "interp": "auto"}))
            .unwrap();
        {
            let tr = s.active().unwrap().doc.cameras.as_ref().unwrap().camera(CameraId(cam_b)).unwrap();
            assert!(tr.channel_track(CameraTransformChannelId::Zoom).is_some());
            assert!(tr.channel_track(CameraTransformChannelId::X).is_none());
            assert!(tr.channel_track(CameraTransformChannelId::Y).is_none());
            assert!(tr.channel_track(CameraTransformChannelId::Rotation).is_none());
        }
        s.execute("animation.camera.setLocks", json!({"cameraId": cam_b, "lockX": true})).unwrap();
        assert!(
            s.execute("animation.camera.setChannelKey", json!({"cameraId": cam_b, "channel": "x", "frame": 0, "value": 50.0}))
                .is_err(),
            "locked channel X must reject setChannelKey"
        );
        s.execute("animation.camera.setLocks", json!({"cameraId": cam_b, "lockX": false})).unwrap();

        // insertChannelKey preserves curve values < 1e-2.
        let before_f5 = s
            .active()
            .unwrap()
            .doc
            .cameras
            .as_ref()
            .unwrap()
            .camera(CameraId(cam_b))
            .unwrap()
            .eval_base_at_f64(5.0, 24.0)
            .zoom;
        let past_ins = s.active().unwrap().history.past_len();
        let ins = s
            .execute("animation.camera.insertChannelKey", json!({"cameraId": cam_b, "channel": "zoom", "frame": 5}))
            .unwrap();
        assert_eq!(ins["inserted"], true);
        assert_eq!(s.active().unwrap().history.past_len(), past_ins + 1);
        let after_f5 = s
            .active()
            .unwrap()
            .doc
            .cameras
            .as_ref()
            .unwrap()
            .camera(CameraId(cam_b))
            .unwrap()
            .eval_base_at_f64(5.0, 24.0)
            .zoom;
        assert!((before_f5 - after_f5).abs() < 1e-2);

        // setChannelInfinity round-trips with Undo/Redo.
        s.execute("animation.camera.setChannelInfinity", json!({"cameraId": cam_b, "channel": "zoom", "pre": "oscillate", "post": "cycleOffset"}))
            .unwrap();
        {
            let tr = s
                .active()
                .unwrap()
                .doc
                .cameras
                .as_ref()
                .unwrap()
                .camera(CameraId(cam_b))
                .unwrap()
                .channel_track(CameraTransformChannelId::Zoom)
                .unwrap();
            assert_eq!(tr.pre_infinity, InfinityMode::Oscillate);
            assert_eq!(tr.post_infinity, InfinityMode::CycleOffset);
        }
        assert!(s.undo());
        {
            let tr = s
                .active()
                .unwrap()
                .doc
                .cameras
                .as_ref()
                .unwrap()
                .camera(CameraId(cam_b))
                .unwrap()
                .channel_track(CameraTransformChannelId::Zoom)
                .unwrap();
            assert_eq!(tr.pre_infinity, InfinityMode::Constant);
        }
        assert!(s.redo());

        // batchEditChannels + deleteChannelKeys across multiple channels in 1 atomic Undo step each.
        s.execute("animation.camera.setChannelKey", json!({"cameraId": cam_b, "channel": "camZ", "frame": 0, "value": 10.0})).unwrap();
        s.execute("animation.camera.setChannelKey", json!({"cameraId": cam_b, "channel": "camZ", "frame": 10, "value": 100.0})).unwrap();
        let past_be = s.active().unwrap().history.past_len();
        s.execute(
            "animation.camera.batchEditChannels",
            json!({
                "cameraId": cam_b,
                "items": [
                    { "channel": "zoom", "edits": [{ "origFrame": 0, "interp": "auto" }, { "origFrame": 10, "interp": "auto" }] },
                    { "channel": "camZ", "edits": [{ "origFrame": 0, "interp": "auto" }, { "origFrame": 10, "interp": "auto" }] }
                ]
            }),
        )
        .unwrap();
        assert_eq!(s.active().unwrap().history.past_len(), past_be + 1);

        let past_del = s.active().unwrap().history.past_len();
        let del = s
            .execute(
                "animation.camera.deleteChannelKeys",
                json!({
                    "cameraId": cam_b,
                    "items": [
                        { "channel": "zoom", "frames": [5] },
                        { "channel": "camZ", "frames": [10] }
                    ]
                }),
            )
            .unwrap();
        assert_eq!(del["deleted"], 2);
        assert_eq!(s.active().unwrap().history.past_len(), past_del + 1);
        assert!(s.undo());
        let tr_restored = s.active().unwrap().doc.cameras.as_ref().unwrap().camera(CameraId(cam_b)).unwrap();
        assert!(tr_restored.channel_track(CameraTransformChannelId::Zoom).unwrap().key_at(5).is_some());
        assert!(tr_restored.channel_track(CameraTransformChannelId::CamZ).unwrap().key_at(10).is_some());
    }

    #[test]
    fn set_channel_key_channels_map_keys_subset_with_interp_new_only_and_flat_bezier() {
        let mut s = Session::new();
        s.execute("file.new", json!({ "width": 320, "height": 180 })).unwrap();
        s.execute("timeline.create", json!({ "duration": 24, "fps": 24.0 })).unwrap();
        s.execute("animation.camera.enable", json!({ "enabled": true })).unwrap();
        // Pre-seed X at frame 0 with custom Hold interpolation.
        s.execute(
            "animation.camera.setChannelKey",
            json!({ "frame": 0, "channel": "x", "value": 10.0, "interp": "hold" }),
        )
        .unwrap();

        let flat = CameraInterp::Bezier { cp1: [0.33, 0.0], cp2: [0.67, 1.0] };
        let past_before = s.active().unwrap().history.past_len();
        s.execute(
            "animation.camera.setChannelKey",
            json!({
                "frame": 0,
                "channels": { "x": 40.0, "y": -20.0 },
                "interp": { "bezier": { "cp1": [0.33, 0.0], "cp2": [0.67, 1.0] } },
                "interpNewOnly": true,
            }),
        )
        .unwrap();

        assert_eq!(s.active().unwrap().history.past_len(), past_before + 1, "batch channels map must be 1 atomic Undo step");
        let cam = s.active().unwrap().doc.active_camera().unwrap().clone();
        let kx = cam.channel_track(CameraTransformChannelId::X).unwrap().key_at(0).copied().unwrap();
        let ky = cam.channel_track(CameraTransformChannelId::Y).unwrap().key_at(0).copied().unwrap();
        assert!((kx.value - 40.0).abs() < 1e-4);
        assert_eq!(kx.interp, CameraInterp::Hold, "existing key custom Hold interp must be preserved");
        assert!((ky.value - (-20.0)).abs() < 1e-4);
        assert_eq!(ky.interp, flat, "new key must store exact Flat Bezier interp");
        assert!(cam.channel_track(CameraTransformChannelId::Zoom).is_none(), "Zoom must remain unkeyed");
        assert!(cam.channel_track(CameraTransformChannelId::Rotation).is_none(), "Rotation must remain unkeyed");

        // Single Undo reverts both X value update and Y key creation.
        assert!(s.undo());
        let cam_undone = s.active().unwrap().doc.active_camera().unwrap();
        assert!((cam_undone.channel_track(CameraTransformChannelId::X).unwrap().key_at(0).unwrap().value - 10.0).abs() < 1e-4);
        assert!(cam_undone.channel_track(CameraTransformChannelId::Y).is_none());
    }
}
