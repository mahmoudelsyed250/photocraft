//! 2D animation camera track commands (`animation.camera.*`).

use photocraft_doc::camera::{
    CameraInterp, CameraKey, CameraTrack, MAX_CAMERA_OFFSET, MAX_CAMERA_ROTATION, MAX_CAMERA_ZOOM, MIN_CAMERA_ZOOM,
};
use serde_json::{Value, json};

use crate::commands::CommandSpec;
use crate::{EngineError, Result, Session};

const MAX_REPORTED_KEYS: usize = 2_000;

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

fn object_param(cmd: &str, p: &Value) -> Result<()> {
    match p {
        Value::Object(_) | Value::Null => Ok(()),
        _ => Err(bad(cmd, "expected a JSON object")),
    }
}

fn frame_param(cmd: &str, p: &Value, duration: usize) -> Result<usize> {
    let cur_default = duration.saturating_sub(1);
    let Some(v) = p.get("frame").filter(|v| !v.is_null()) else {
        return Ok(cur_default);
    };
    v.as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .filter(|n| *n < duration && *n <= crate::timeline_cmds::MAX_DURATION)
        .ok_or_else(|| bad(cmd, format!("`frame` must be an integer in 0..{}, got {v}", duration.max(1))))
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

fn opt_interp(cmd: &str, p: &Value) -> Result<Option<CameraInterp>> {
    let Some(v) = p.get("interp").filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let raw = v.as_str().ok_or_else(|| bad(cmd, "`interp` must be \"hold\", \"linear\", or \"easeInOut\""))?;
    match raw {
        "hold" => Ok(Some(CameraInterp::Hold)),
        "linear" => Ok(Some(CameraInterp::Linear)),
        "easeInOut" | "ease_in_out" => Ok(Some(CameraInterp::EaseInOut)),
        _ => Err(bad(cmd, format!("unknown camera interpolation `{raw}`"))),
    }
}

fn interp_str(i: CameraInterp) -> &'static str {
    match i {
        CameraInterp::Hold => "hold",
        CameraInterp::Linear => "linear",
        CameraInterp::EaseInOut => "easeInOut",
    }
}

fn enable_camera(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.enable";
    object_param(cmd, p)?;
    let requested = match p.get("enabled") {
        None | Some(Value::Null) => None,
        Some(Value::Bool(b)) => Some(*b),
        Some(v) => return Err(bad(cmd, format!("`enabled` must be a boolean, got {v}"))),
    };
    s.edit("Toggle 2D Camera Track", move |doc, _| {
        let tl = doc.timeline.as_mut().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let enabled = match &mut tl.camera {
            Some(cam) => {
                cam.enabled = requested.unwrap_or(!cam.enabled);
                cam.enabled
            }
            None => {
                let on = requested.unwrap_or(true);
                let mut track = CameraTrack { enabled: on, keys: Vec::new() };
                track.set_key(CameraKey { frame: 0, ..CameraKey::default() });
                tl.camera = Some(track);
                on
            }
        };
        let key_count = tl.camera.as_ref().map_or(0, |c| c.keys.len());
        Ok(json!({ "enabled": enabled, "keyCount": key_count }))
    })
}

fn set_key(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.setKey";
    object_param(cmd, p)?;
    let (duration, cur_playhead) = {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        let tl = st.doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        (tl.duration.max(1), tl.current)
    };
    let frame = if p.get("frame").is_some_and(|v| !v.is_null()) {
        frame_param(cmd, p, duration)?
    } else {
        cur_playhead.min(duration - 1)
    };
    let x_opt = opt_f32(cmd, p, "x", -MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET)?;
    let y_opt = opt_f32(cmd, p, "y", -MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET)?;
    let zoom_opt = opt_f32(cmd, p, "zoom", MIN_CAMERA_ZOOM, MAX_CAMERA_ZOOM)?;
    let rot_opt = opt_f32(cmd, p, "rotation", -MAX_CAMERA_ROTATION, MAX_CAMERA_ROTATION)?;
    let interp_opt = opt_interp(cmd, p)?;

    s.edit("Set Camera Keyframe", move |doc, _| {
        let tl = doc.timeline.as_mut().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let track = tl.camera.get_or_insert_with(CameraTrack::default);
        let cur_pose = track.eval_at(frame);
        let existing_interp = track.key_at(frame as u32).map(|k| k.interp).unwrap_or(CameraInterp::Linear);
        let mut key = CameraKey {
            frame: frame as u32,
            x: x_opt.unwrap_or(cur_pose.x),
            y: y_opt.unwrap_or(cur_pose.y),
            zoom: zoom_opt.unwrap_or(cur_pose.zoom),
            rotation: rot_opt.unwrap_or(cur_pose.rotation),
            interp: interp_opt.unwrap_or(existing_interp),
        };
        key.sanitize();
        track.set_key(key.clone());
        Ok(json!({
            "frame": key.frame,
            "x": key.x,
            "y": key.y,
            "zoom": key.zoom,
            "rotation": key.rotation,
            "interp": interp_str(key.interp),
            "keyCount": track.keys.len(),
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
    let frame = if p.get("frame").is_some_and(|v| !v.is_null()) {
        frame_param(cmd, p, duration)?
    } else {
        cur_playhead.min(duration - 1)
    };
    s.edit("Delete Camera Keyframe", move |doc, _| {
        let tl = doc.timeline.as_mut().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let Some(track) = &mut tl.camera else {
            return Ok(json!({ "frame": frame, "deleted": false, "keyCount": 0 }));
        };
        let deleted = track.delete_key(frame as u32);
        Ok(json!({ "frame": frame, "deleted": deleted, "keyCount": track.keys.len() }))
    })
}

fn remove_camera(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.remove";
    object_param(cmd, p)?;
    s.edit("Remove 2D Camera Track", move |doc, _| {
        let tl = doc.timeline.as_mut().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
        let removed = tl.camera.take().is_some();
        Ok(json!({ "removed": removed }))
    })
}

fn camera_info(s: &Session, p: &Value) -> Result<Value> {
    let cmd = "animation.camera.info";
    object_param(cmd, p)?;
    let st = s.active().ok_or(EngineError::NoDocument)?;
    let tl = st.doc.timeline.as_ref().ok_or_else(|| bad(cmd, "no timeline (create one first)"))?;
    let frame = if p.get("frame").is_some_and(|v| !v.is_null()) {
        frame_param(cmd, p, tl.duration.max(1))?
    } else {
        tl.current.min(tl.duration.saturating_sub(1))
    };
    let Some(track) = &tl.camera else {
        return Ok(json!({
            "present": false,
            "enabled": false,
            "frame": frame,
            "pose": { "x": 0.0, "y": 0.0, "zoom": 1.0, "rotation": 0.0 },
            "hasKey": false,
            "keyCount": 0,
            "keys": [],
        }));
    };
    let pose = track.eval_at(frame);
    let keys: Vec<Value> = track
        .keys
        .iter()
        .take(MAX_REPORTED_KEYS)
        .map(|k| {
            json!({
                "frame": k.frame,
                "x": k.x,
                "y": k.y,
                "zoom": k.zoom,
                "rotation": k.rotation,
                "interp": interp_str(k.interp),
            })
        })
        .collect();
    Ok(json!({
        "present": true,
        "enabled": track.enabled,
        "frame": frame,
        "pose": { "x": pose.x, "y": pose.y, "zoom": pose.zoom, "rotation": pose.rotation },
        "hasKey": track.key_at(frame as u32).is_some(),
        "keyCount": track.keys.len(),
        "keys": keys,
        "truncated": track.keys.len() > MAX_REPORTED_KEYS,
    }))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        CommandSpec {
            id: "animation.camera.enable",
            label: "Enable 2D Camera",
            menu: &[],
            shortcut: None,
            params: r#"{enabled?:bool} → {enabled, keyCount}"#,
            enabled: has_timeline,
            journal: true,
            run: enable_camera,
        },
        CommandSpec {
            id: "animation.camera.setKey",
            label: "Set Camera Keyframe",
            menu: &[],
            shortcut: None,
            params: r#"{frame?:current, x?:f32, y?:f32, zoom?:0.05..20, rotation?:-3600..3600, interp?:"hold"|"linear"|"easeInOut"} → {frame, x, y, zoom, rotation, interp, keyCount}"#,
            enabled: has_timeline,
            journal: true,
            run: set_key,
        },
        CommandSpec {
            id: "animation.camera.deleteKey",
            label: "Delete Camera Keyframe",
            menu: &[],
            shortcut: None,
            params: r#"{frame?:current} → {frame, deleted, keyCount}"#,
            enabled: has_timeline,
            journal: true,
            run: delete_key,
        },
        CommandSpec {
            id: "animation.camera.remove",
            label: "Remove 2D Camera Track",
            menu: &[],
            shortcut: None,
            params: r#"{} → {removed}"#,
            enabled: has_timeline,
            journal: true,
            run: remove_camera,
        },
        CommandSpec {
            id: "animation.camera.info",
            label: "2D Camera Info",
            menu: &[],
            shortcut: None,
            params: r#"{frame?:current} → {present, enabled, frame, pose, hasKey, keyCount, keys}"#,
            enabled: has_timeline,
            journal: false,
            run: |s, p| camera_info(s, p),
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
        assert!((info["pose"]["zoom"].as_f64().unwrap() - 1.5).abs() < 1e-4);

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
        ] {
            assert!(s.execute("animation.camera.setKey", bad.clone()).is_err(), "accepted {bad}");
        }
        assert!(s.execute("animation.camera.enable", json!({"enabled": "yes"})).is_err());
    }
}
