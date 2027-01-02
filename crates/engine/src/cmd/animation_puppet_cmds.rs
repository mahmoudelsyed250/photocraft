//! Per-layer keyframed Puppet Warp commands: author pins, animate pin offsets/rotation,
//! configure rig settings, clear, bake (single-frame or all-frames with held-frame deduplication),
//! and inspect [`LayerPuppet`] with atomic 1-Undo history and strict hostile-input validation.

use std::collections::hash_map::DefaultHasher;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use photocraft_algo::puppet::{
    ITERATIONS, PuppetDensity, PuppetMesh, PuppetMode, PuppetPinRigOpt, PuppetRigSolverOpts, PuppetSolver, build_mesh, render, render_mask,
};
use photocraft_algo::transform::Interp;
use photocraft_doc::camera::{CameraInterp, MAX_BEZIER_Y};
use photocraft_doc::motion::{InfinityMode, MAX_SCALAR_KEYS, ScalarKey, ScalarTrack};
use photocraft_doc::puppet::{
    AnimPuppetDensity, AnimPuppetMode, DEFAULT_PUPPET_EXPANSION_PX, DEFAULT_PUPPET_JOINT_SOFTNESS, EvaluatedPuppetPin, LayerPuppet,
    MAX_PUPPET_COORD_PX, MAX_PUPPET_DEPTH, MAX_PUPPET_EXPANSION_PX, MAX_PUPPET_INFLUENCE_RADIUS_PX, MAX_PUPPET_PINS,
    MAX_PUPPET_ROTATION_DEG, PuppetPinId, PuppetPinTrack,
};
use photocraft_doc::{Cel, CelId, Document, LayerContent, LayerId, VideoData};
use photocraft_geom::Rect;
use photocraft_raster::Surface;
use rayon::prelude::*;
use serde_json::{Map, Value, json};

use crate::commands::{CommandSpec, layer_param};
use crate::timeline_cmds::MAX_DURATION;
use crate::{EngineError, Result, Session};

const MAX_FRAME_LIST: usize = 10_000;
const MAX_CHANNEL_LIST: usize = 16;
const MAX_FRAME_U32: u32 = MAX_DURATION as u32;
/// Maximum deformed bounding-box area (16 MP) allowed when baking an animated puppet rig.
const MAX_ANIM_PUPPET_PIXELS: f64 = 16_777_216.0;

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
/// remain editable for non-destructive puppet rigs, matching `animation.motion.*`.
fn ensure_puppet_layer_unlocked(doc: &Document, id: LayerId) -> Result<()> {
    let layer = doc.layer(id).ok_or(EngineError::NoLayer(id))?;
    let locks = doc.effective_locks(id);
    if locks.all || locks.pixels {
        return Err(EngineError::Other(format!("Could not complete your request because the layer \"{}\" is locked", layer.name)));
    }
    Ok(())
}

/// Rejects layers without a raster/cached surface (groups, fills, adjustments).
fn ensure_puppet_surface_layer(cmd: &str, doc: &Document, id: LayerId) -> Result<()> {
    let layer = doc.layer(id).ok_or(EngineError::NoLayer(id))?;
    if layer.surface().is_none() {
        return Err(bad(cmd, format!("layer \"{}\" is not a surface-backed layer", layer.name)));
    }
    Ok(())
}

fn default_frame(doc: &Document) -> u32 {
    doc.timeline.as_ref().map_or(0, |t| t.current.min(MAX_DURATION) as u32)
}

fn prune_if_empty(slot: &mut Option<Box<LayerPuppet>>) {
    if slot.as_deref().is_some_and(LayerPuppet::is_empty) {
        *slot = None;
    }
}

// ---------- pin sub-channel selector ----------

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum PuppetPinChannel {
    Dx,
    Dy,
    Rotate,
}

impl PuppetPinChannel {
    const ALL: [Self; 3] = [Self::Dx, Self::Dy, Self::Rotate];

    fn from_id(s: &str) -> Option<Self> {
        match s {
            "dx" => Some(Self::Dx),
            "dy" => Some(Self::Dy),
            "rotate" => Some(Self::Rotate),
            _ => None,
        }
    }

    fn id(self) -> &'static str {
        match self {
            Self::Dx => "dx",
            Self::Dy => "dy",
            Self::Rotate => "rotate",
        }
    }

    fn bounds(self) -> (f32, f32, f32) {
        match self {
            Self::Dx | Self::Dy => (0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX),
            Self::Rotate => (0.0, -MAX_PUPPET_ROTATION_DEG, MAX_PUPPET_ROTATION_DEG),
        }
    }

    fn track(self, pin: &PuppetPinTrack) -> &ScalarTrack {
        match self {
            Self::Dx => &pin.dx,
            Self::Dy => &pin.dy,
            Self::Rotate => &pin.rotate,
        }
    }

    fn track_mut(self, pin: &mut PuppetPinTrack) -> &mut ScalarTrack {
        match self {
            Self::Dx => &mut pin.dx,
            Self::Dy => &mut pin.dy,
            Self::Rotate => &mut pin.rotate,
        }
    }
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

fn parse_i32_in_range(cmd: &str, label: &str, v: &Value, lo: i32, hi: i32) -> Result<i32> {
    v.as_i64()
        .and_then(|n| i32::try_from(n).ok())
        .filter(|n| (lo..=hi).contains(n))
        .ok_or_else(|| bad(cmd, format!("`{label}` must be an integer in {lo}..={hi}, got {v}")))
}

fn parse_pin_id(cmd: &str, label: &str, v: &Value) -> Result<PuppetPinId> {
    let raw = v
        .as_u64()
        .and_then(|n| u32::try_from(n).ok())
        .filter(|&n| n >= 1)
        .ok_or_else(|| bad(cmd, format!("`{label}` must be a positive integer, got {v}")))?;
    Ok(PuppetPinId(raw))
}

fn req_pin_id(cmd: &str, obj: &Map<String, Value>, key: &str) -> Result<PuppetPinId> {
    let v = obj.get(key).ok_or_else(|| bad(cmd, format!("missing `{key}`")))?;
    parse_pin_id(cmd, key, v)
}

fn opt_pin_id(cmd: &str, obj: Option<&Map<String, Value>>, key: &str) -> Result<Option<PuppetPinId>> {
    let Some(v) = obj.and_then(|m| m.get(key)).filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    parse_pin_id(cmd, key, v).map(Some)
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

fn parse_channel_id(cmd: &str, raw: &str) -> Result<PuppetPinChannel> {
    PuppetPinChannel::from_id(raw).ok_or_else(|| bad(cmd, format!("unknown puppet channel {raw:?} (dx|dy|rotate)")))
}

fn parse_channels_or_all(cmd: &str, obj: Option<&Map<String, Value>>) -> Result<Vec<PuppetPinChannel>> {
    let single = obj.and_then(|m| m.get("channel")).filter(|v| !v.is_null());
    let multi = obj.and_then(|m| m.get("channels")).filter(|v| !v.is_null());
    match (single, multi) {
        (Some(_), Some(_)) => Err(bad(cmd, "specify either `channel` or `channels`, not both")),
        (Some(v), None) => {
            let s = v.as_str().ok_or_else(|| bad(cmd, format!("`channel` must be a string, got {v}")))?;
            Ok(vec![parse_channel_id(cmd, s)?])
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
            Ok(out)
        }
        (None, None) => Ok(PuppetPinChannel::ALL.to_vec()),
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
    Err(bad(cmd, r#"`interp` must be "hold"|"linear"|"easeIn"|"easeOut"|"easeInOut" or {"bezier":[x1,y1,x2,y2]}"#))
}

fn opt_interp(cmd: &str, obj: &Map<String, Value>) -> Result<Option<CameraInterp>> {
    match obj.get("interp") {
        None => Ok(None),
        Some(v) => parse_interp(cmd, v).map(Some),
    }
}

fn opt_mode(cmd: &str, obj: &Map<String, Value>) -> Result<Option<AnimPuppetMode>> {
    match obj.get("mode") {
        None => Ok(None),
        Some(Value::String(s)) => AnimPuppetMode::from_id(s)
            .map(Some)
            .ok_or_else(|| bad(cmd, format!("unknown `mode` {s:?} (rigid|normal|distort)"))),
        Some(v) => Err(bad(cmd, format!("`mode` must be a string (rigid|normal|distort), got {v}"))),
    }
}

fn opt_density(cmd: &str, obj: &Map<String, Value>) -> Result<Option<AnimPuppetDensity>> {
    match obj.get("density") {
        None => Ok(None),
        Some(Value::String(s)) => AnimPuppetDensity::from_id(s)
            .map(Some)
            .ok_or_else(|| bad(cmd, format!("unknown `density` {s:?} (fewer|normal|more)"))),
        Some(v) => Err(bad(cmd, format!("`density` must be a string (fewer|normal|more), got {v}"))),
    }
}

fn opt_expansion(cmd: &str, obj: &Map<String, Value>) -> Result<Option<f32>> {
    match obj.get("expansion") {
        None => Ok(None),
        Some(v) => parse_f32_in_range(cmd, "expansion", v, -MAX_PUPPET_EXPANSION_PX, MAX_PUPPET_EXPANSION_PX).map(Some),
    }
}

fn parse_non_empty_name(cmd: &str, v: &Value) -> Result<String> {
    let Some(s) = v.as_str() else {
        return Err(bad(cmd, format!("`name` must be a non-empty string, got {v}")));
    };
    if s.trim().is_empty() {
        return Err(bad(cmd, "`name` must not be empty or whitespace-only"));
    }
    Ok(s.to_string())
}

fn parse_src_pair(cmd: &str, v: &Value) -> Result<[f32; 2]> {
    let Some([vx, vy]) = v.as_array().map(Vec::as_slice) else {
        return Err(bad(cmd, format!("`src` must be [x, y], got {v}")));
    };
    let x = parse_f32_in_range(cmd, "src[0]", vx, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX)?;
    let y = parse_f32_in_range(cmd, "src[1]", vy, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX)?;
    Ok([x, y])
}

fn opt_influence_radius(cmd: &str, obj: &Map<String, Value>) -> Result<Option<f32>> {
    match obj.get("influenceRadius") {
        None => Ok(None),
        Some(v) => parse_f32_in_range(cmd, "influenceRadius", v, 0.0, MAX_PUPPET_INFLUENCE_RADIUS_PX).map(Some),
    }
}

fn opt_joint_softness(cmd: &str, obj: &Map<String, Value>) -> Result<Option<f32>> {
    match obj.get("jointSoftness") {
        None => Ok(None),
        Some(v) => parse_f32_in_range(cmd, "jointSoftness", v, 0.0, 1.0).map(Some),
    }
}

fn opt_infinity_mode(cmd: &str, obj: &Map<String, Value>, key: &str) -> Result<Option<InfinityMode>> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => InfinityMode::from_id(s)
            .map(Some)
            .ok_or_else(|| bad(cmd, format!("unknown `{key}` {s:?} (constant|cycle|cycleOffset|oscillate)"))),
        Some(v) => Err(bad(cmd, format!("`{key}` must be a string (constant|cycle|cycleOffset|oscillate), got {v}"))),
    }
}

fn ensure_explicit_pin_exists(cmd: &str, puppet: Option<&LayerPuppet>, pin_id: Option<PuppetPinId>) -> Result<()> {
    if let Some(pid) = pin_id
        && puppet.and_then(|p| p.pin(pid)).is_none()
    {
        return Err(bad(cmd, format!("puppet pin {} does not exist on layer", pid.0)));
    }
    Ok(())
}

fn opt_stiffness(cmd: &str, obj: &Map<String, Value>) -> Result<Option<f32>> {
    let raw = obj.get("stiffness").or_else(|| obj.get("stiff"));
    match raw {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(if *b { 1.0 } else { 0.0 })),
        Some(v) => Ok(Some(parse_f32_in_range(cmd, "stiffness", v, 0.0, 1.0)?)),
    }
}

// ---------- command 1: animation.puppet.addPin ----------

fn puppet_add_pin(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.puppet.addPin";
    let obj = object_param(cmd, p)?;
    let vx = obj.get("x").ok_or_else(|| bad(cmd, "missing `x`"))?;
    let vy = obj.get("y").ok_or_else(|| bad(cmd, "missing `y`"))?;
    let x = parse_f32_in_range(cmd, "x", vx, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX)?;
    let y = parse_f32_in_range(cmd, "y", vy, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX)?;
    let name = match obj.get("name") {
        None | Some(Value::Null) => None,
        Some(v) => Some(parse_non_empty_name(cmd, v)?),
    };
    let depth = match obj.get("depth") {
        None => 0,
        Some(v) => parse_i32_in_range(cmd, "depth", v, -MAX_PUPPET_DEPTH, MAX_PUPPET_DEPTH)?,
    };
    let fixed_rotate = opt_bool(cmd, obj, "fixedRotate")?.unwrap_or(false);
    let parent_id = opt_pin_id(cmd, Some(obj), "parentId")?;
    let rigid_bone = opt_bool(cmd, obj, "rigidBone")?.unwrap_or(false);
    let keep_world_angle = opt_bool(cmd, obj, "keepWorldAngle")?.unwrap_or(false);
    let stiffness = opt_stiffness(cmd, obj)?.unwrap_or(0.0);
    let influence_radius = opt_influence_radius(cmd, obj)?.unwrap_or(0.0);
    let joint_softness = opt_joint_softness(cmd, obj)?.unwrap_or(DEFAULT_PUPPET_JOINT_SOFTNESS);
    let mode = opt_mode(cmd, obj)?;
    let density = opt_density(cmd, obj)?;
    let expansion = opt_expansion(cmd, obj)?;
    let id = layer_param(s, p)?;

    {
        let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
        ensure_puppet_layer_unlocked(doc, id)?;
        ensure_puppet_surface_layer(cmd, doc, id)?;
        let rig = doc.layer(id).and_then(|l| l.anim_puppet.as_deref());
        if rig.is_some_and(|r| r.pins.len() >= MAX_PUPPET_PINS) {
            return Err(bad(cmd, format!("layer reached maximum puppet pin count ({MAX_PUPPET_PINS})")));
        }
        ensure_explicit_pin_exists(cmd, rig, parent_id)?;
    }

    s.edit("Add Puppet Pin", move |doc, _| {
        ensure_puppet_layer_unlocked(doc, id)?;
        ensure_puppet_surface_layer(cmd, doc, id)?;
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        ensure_explicit_pin_exists(cmd, layer.anim_puppet.as_deref(), parent_id)?;
        let puppet = layer.anim_puppet.get_or_insert_with(|| Box::new(LayerPuppet::default()));
        if puppet.pins.len() >= MAX_PUPPET_PINS {
            return Err(bad(cmd, format!("layer reached maximum puppet pin count ({MAX_PUPPET_PINS})")));
        }
        if let Some(m) = mode {
            puppet.mode = m;
        }
        if let Some(d) = density {
            puppet.density = d;
        }
        if let Some(e) = expansion {
            puppet.expansion = e;
        }
        let pin_id = puppet
            .add_pin([x, y], name)
            .ok_or_else(|| bad(cmd, format!("layer reached maximum puppet pin count ({MAX_PUPPET_PINS})")))?;
        if let Some(pin) = puppet.pin_mut(pin_id) {
            pin.depth = depth;
            pin.fixed_rotate = fixed_rotate;
            pin.parent_id = parent_id;
            pin.rigid_bone = rigid_bone;
            pin.keep_world_angle = keep_world_angle;
            pin.stiffness = stiffness;
            pin.influence_radius = influence_radius;
            pin.joint_softness = joint_softness;
        }
        if let Some(pid) = parent_id
            && let Some(parent) = puppet.pin_mut(pid)
        {
            parent.fixed_rotate = true;
        }
        puppet.sanitize();
        let (pin_name, pin_src, pin_parent) = puppet
            .pin(pin_id)
            .map_or_else(|| (String::new(), [x, y], None), |pin| (pin.name.clone(), pin.src, pin.parent_id.map(|p| p.0)));
        let pin_count = puppet.pins.len();
        let active = puppet.is_active();
        Ok(json!({
            "layer": id.0,
            "pinId": pin_id.0,
            "name": pin_name,
            "src": [pin_src[0], pin_src[1]],
            "parentId": pin_parent,
            "pinCount": pin_count,
            "active": active,
        }))
    })
}

// ---------- command 2: animation.puppet.removePin ----------

fn puppet_remove_pin(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.puppet.removePin";
    let obj = object_param(cmd, p)?;
    let pin_id = req_pin_id(cmd, obj, "pinId")?;
    let id = layer_param(s, p)?;

    {
        let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
        ensure_puppet_layer_unlocked(doc, id)?;
        ensure_puppet_surface_layer(cmd, doc, id)?;
        let before = doc.layer(id).and_then(|l| l.anim_puppet.as_deref());
        if before.and_then(|rig| rig.pin(pin_id)).is_none() {
            return Ok(json!({
                "layer": id.0,
                "pinId": pin_id.0,
                "removed": false,
                "hasPuppet": before.is_some(),
                "pinCount": before.map_or(0, |r| r.pins.len()),
            }));
        }
    }

    s.edit("Remove Puppet Pin", move |doc, _| {
        ensure_puppet_layer_unlocked(doc, id)?;
        ensure_puppet_surface_layer(cmd, doc, id)?;
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        let removed = layer.anim_puppet.as_deref_mut().is_some_and(|rig| rig.remove_pin(pin_id));
        prune_if_empty(&mut layer.anim_puppet);
        let pin_count = layer.anim_puppet.as_deref().map_or(0, |r| r.pins.len());
        Ok(json!({
            "layer": id.0,
            "pinId": pin_id.0,
            "removed": removed,
            "hasPuppet": layer.anim_puppet.is_some(),
            "pinCount": pin_count,
        }))
    })
}

// ---------- command 3: animation.puppet.setPinProps ----------

#[derive(Clone, Debug)]
struct PinPropsPatch {
    src: Option<[f32; 2]>,
    name: Option<String>,
    depth: Option<i32>,
    fixed_rotate: Option<bool>,
    parent_id: Option<Option<PuppetPinId>>,
    rigid_bone: Option<bool>,
    ik_enabled: Option<bool>,
    bake_frame: Option<u32>,
    ik_flip_bend: Option<bool>,
    keep_world_angle: Option<bool>,
    stiffness: Option<f32>,
    influence_radius: Option<f32>,
    joint_softness: Option<f32>,
}

impl PinPropsPatch {
    fn is_empty(&self) -> bool {
        self.src.is_none()
            && self.name.is_none()
            && self.depth.is_none()
            && self.fixed_rotate.is_none()
            && self.parent_id.is_none()
            && self.rigid_bone.is_none()
            && self.ik_enabled.is_none()
            && self.ik_flip_bend.is_none()
            && self.keep_world_angle.is_none()
            && self.stiffness.is_none()
            && self.influence_radius.is_none()
            && self.joint_softness.is_none()
    }
}

fn parse_pin_props_patch(cmd: &str, obj: &Map<String, Value>) -> Result<PinPropsPatch> {
    let parent_id = match obj.get("parentId") {
        None => None,
        Some(Value::Null) => Some(None),
        Some(v) => Some(Some(parse_pin_id(cmd, "parentId", v)?)),
    };
    let patch = PinPropsPatch {
        src: match obj.get("src") {
            None => None,
            Some(v) => Some(parse_src_pair(cmd, v)?),
        },
        name: match obj.get("name") {
            None => None,
            Some(v) => Some(parse_non_empty_name(cmd, v)?),
        },
        depth: match obj.get("depth") {
            None => None,
            Some(v) => Some(parse_i32_in_range(cmd, "depth", v, -MAX_PUPPET_DEPTH, MAX_PUPPET_DEPTH)?),
        },
        fixed_rotate: opt_bool(cmd, obj, "fixedRotate")?,
        parent_id,
        rigid_bone: opt_bool(cmd, obj, "rigidBone")?,
        ik_enabled: opt_bool(cmd, obj, "ikEnabled")?,
        bake_frame: opt_frame(cmd, Some(obj), "bakeFrame")?,
        ik_flip_bend: opt_bool(cmd, obj, "ikFlipBend")?,
        keep_world_angle: opt_bool(cmd, obj, "keepWorldAngle")?,
        stiffness: opt_stiffness(cmd, obj)?,
        influence_radius: opt_influence_radius(cmd, obj)?,
        joint_softness: opt_joint_softness(cmd, obj)?,
    };
    if patch.is_empty() {
        return Err(bad(cmd, "expected at least one puppet pin property to update"));
    }
    Ok(patch)
}

fn apply_pin_props_patch(cmd: &str, puppet: &mut LayerPuppet, pin_id: PuppetPinId, patch: &PinPropsPatch) -> Result<()> {
    if puppet.pin(pin_id).is_none() {
        return Err(bad(cmd, format!("puppet pin {} does not exist on layer", pin_id.0)));
    }
    if let Some(Some(pid)) = patch.parent_id {
        if pid == pin_id {
            return Err(bad(cmd, "a puppet pin cannot be parented to itself"));
        }
        if puppet.pin(pid).is_none() {
            return Err(bad(cmd, format!("parent puppet pin {} does not exist on layer", pid.0)));
        }
        if puppet.is_descendant(pid, pin_id) {
            return Err(bad(cmd, format!("parenting pin {} under {} would create a cycle", pin_id.0, pid.0)));
        }
    }
    // Bake IK pose into FK keys on `bakeFrame` BEFORE turning off `ik_enabled` so there is zero pop.
    if patch.ik_enabled == Some(false)
        && let Some(bf) = patch.bake_frame
        && puppet.pin(pin_id).is_some_and(|p| p.ik_enabled)
    {
        let baked = puppet.bake_ik_to_fk_pose_at(pin_id, f64::from(bf));
        for (target_id, dx, dy, rot_opt) in baked {
            if let Some(tp) = puppet.pin_mut(target_id) {
                let write_val = |tr: &mut ScalarTrack, val: f32, lo: f32, hi: f32| {
                    let (interp, bd) = tr.key_at(bf).map_or((CameraInterp::Linear, false), |k| (k.interp, k.breakdown));
                    tr.set_key(ScalarKey { frame: bf, value: val, interp, breakdown: bd }, 0.0, lo, hi);
                };
                write_val(&mut tp.dx, dx, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
                write_val(&mut tp.dy, dy, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
                if let Some(r) = rot_opt {
                    write_val(&mut tp.rotate, r, -MAX_PUPPET_ROTATION_DEG, MAX_PUPPET_ROTATION_DEG);
                }
            }
        }
    }
    if let Some(pin) = puppet.pin_mut(pin_id) {
        if let Some(pt) = patch.src {
            pin.src = pt;
        }
        if let Some(n) = &patch.name {
            pin.name = n.clone();
        }
        if let Some(d) = patch.depth {
            pin.depth = d;
        }
        if let Some(fr) = patch.fixed_rotate {
            pin.fixed_rotate = fr;
        }
        if let Some(pid) = patch.parent_id {
            pin.parent_id = pid;
        }
        if let Some(rb) = patch.rigid_bone {
            pin.rigid_bone = rb;
        }
        if let Some(flip) = patch.ik_flip_bend {
            pin.ik_flip_bend = flip;
        }
        if let Some(kwa) = patch.keep_world_angle {
            pin.keep_world_angle = kwa;
        }
        if let Some(stiff) = patch.stiffness {
            pin.stiffness = stiff;
        }
        if let Some(rad) = patch.influence_radius {
            pin.influence_radius = rad;
        }
        if let Some(soft) = patch.joint_softness {
            pin.joint_softness = soft;
        }
    }
    if let Some(Some(pid)) = patch.parent_id
        && let Some(parent) = puppet.pin_mut(pid)
    {
        parent.fixed_rotate = true;
    }
    if let Some(ik) = patch.ik_enabled {
        if ik {
            let Some((_, mid, _)) = puppet.ik_chain(pin_id) else {
                return Err(bad(cmd, "2-Bone IK requires a valid 3-pin chain (grandparent -> parent -> pin)"));
            };
            let conflict = puppet
                .pins
                .iter()
                .any(|other| other.id != pin_id && other.ik_enabled && puppet.ik_chain(other.id).is_some_and(|(_, m, _)| m == mid));
            if conflict {
                return Err(bad(cmd, format!("middle pin {} is already claimed by another 2-Bone IK chain", mid.0)));
            }
        }
        if let Some(pin) = puppet.pin_mut(pin_id) {
            pin.ik_enabled = ik;
        }
    }
    puppet.sanitize();
    Ok(())
}

fn pin_props_response(layer_id: LayerId, pin: &PuppetPinTrack, changed: bool) -> Value {
    json!({
        "layer": layer_id.0,
        "pinId": pin.id.0,
        "changed": changed,
        "name": pin.name,
        "src": [pin.src[0], pin.src[1]],
        "depth": pin.depth,
        "fixedRotate": pin.fixed_rotate,
        "parentId": pin.parent_id.map(|p| p.0),
        "rigidBone": pin.rigid_bone,
        "ikEnabled": pin.ik_enabled,
        "ikFlipBend": pin.ik_flip_bend,
        "keepWorldAngle": pin.keep_world_angle,
        "stiff": pin.stiffness >= 0.5,
        "stiffness": pin.stiffness,
        "influenceRadius": pin.influence_radius,
        "jointSoftness": pin.joint_softness,
    })
}

fn puppet_set_pin_props(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.puppet.setPinProps";
    let obj = object_param(cmd, p)?;
    let pin_id = req_pin_id(cmd, obj, "pinId")?;
    let patch = parse_pin_props_patch(cmd, obj)?;
    let id = layer_param(s, p)?;

    {
        let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
        ensure_puppet_layer_unlocked(doc, id)?;
        ensure_puppet_surface_layer(cmd, doc, id)?;
        let before = doc
            .layer(id)
            .and_then(|l| l.anim_puppet.as_deref())
            .ok_or_else(|| bad(cmd, format!("puppet pin {} does not exist on layer", pin_id.0)))?;
        let mut preview = before.clone();
        apply_pin_props_patch(cmd, &mut preview, pin_id, &patch)?;
        if &preview == before
            && let Some(pin) = before.pin(pin_id)
        {
            return Ok(pin_props_response(id, pin, false));
        }
    }

    s.edit("Set Puppet Pin Properties", move |doc, _| {
        ensure_puppet_layer_unlocked(doc, id)?;
        ensure_puppet_surface_layer(cmd, doc, id)?;
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        let puppet = layer
            .anim_puppet
            .as_deref_mut()
            .ok_or_else(|| bad(cmd, format!("puppet pin {} does not exist on layer", pin_id.0)))?;
        apply_pin_props_patch(cmd, puppet, pin_id, &patch)?;
        let pin = puppet
            .pin(pin_id)
            .ok_or_else(|| bad(cmd, format!("puppet pin {} does not exist on layer", pin_id.0)))?;
        Ok(pin_props_response(id, pin, true))
    })
}

// ---------- command 4: animation.puppet.setKey ----------

#[derive(Clone, Debug)]
struct PinKeyEntry {
    pin_id: PuppetPinId,
    channels: BTreeMap<PuppetPinChannel, f32>,
}

fn parse_pin_channel_values(cmd: &str, obj: &Map<String, Value>, prefix: &str) -> Result<BTreeMap<PuppetPinChannel, f32>> {
    let mut map = BTreeMap::new();
    for ch in PuppetPinChannel::ALL {
        let key = ch.id();
        if let Some(v) = obj.get(key) {
            let (_, lo, hi) = ch.bounds();
            let label = if prefix.is_empty() { key.to_string() } else { format!("{prefix}.{key}") };
            let val = parse_f32_in_range(cmd, &label, v, lo, hi)?;
            map.insert(ch, val);
        }
    }
    if map.is_empty() {
        return Err(bad(cmd, "expected at least one of `dx`, `dy`, or `rotate`"));
    }
    Ok(map)
}

fn parse_set_key_entries(cmd: &str, obj: &Map<String, Value>) -> Result<Vec<PinKeyEntry>> {
    let has_single = obj.contains_key("pinId") || obj.contains_key("dx") || obj.contains_key("dy") || obj.contains_key("rotate");
    let has_batch = obj.contains_key("pins");

    if has_single && has_batch {
        return Err(bad(cmd, "specify either `pinId`+(`dx`/`dy`/`rotate`) or `pins`, not both"));
    }
    if !has_single && !has_batch {
        return Err(bad(cmd, "expected `pinId`+(`dx`/`dy`/`rotate`) or `pins`"));
    }

    if has_single {
        let pin_id = req_pin_id(cmd, obj, "pinId")?;
        let channels = parse_pin_channel_values(cmd, obj, "")?;
        return Ok(vec![PinKeyEntry { pin_id, channels }]);
    }

    let Some(arr) = obj.get("pins").and_then(Value::as_array) else {
        return Err(bad(cmd, format!("`pins` must be a non-empty array of 1..={MAX_PUPPET_PINS} objects")));
    };
    if arr.is_empty() || arr.len() > MAX_PUPPET_PINS {
        return Err(bad(cmd, format!("`pins` must contain 1..={MAX_PUPPET_PINS} entries")));
    }

    let mut seen = BTreeSet::new();
    let mut entries = Vec::with_capacity(arr.len());
    for item in arr {
        let item_obj = item.as_object().ok_or_else(|| bad(cmd, "`pins[]` entries must be JSON objects"))?;
        let pin_id = req_pin_id(cmd, item_obj, "pinId")?;
        if !seen.insert(pin_id) {
            return Err(bad(cmd, format!("duplicate `pinId` {} in `pins`", pin_id.0)));
        }
        let channels = parse_pin_channel_values(cmd, item_obj, "pins[]")?;
        entries.push(PinKeyEntry { pin_id, channels });
    }
    Ok(entries)
}

fn apply_set_keys(
    cmd: &str,
    puppet: &mut LayerPuppet,
    frame: u32,
    entries: &[PinKeyEntry],
    interp: Option<CameraInterp>,
    breakdown: Option<bool>,
) -> Result<usize> {
    // Validate every pinId exists and track capacities before mutating.
    for entry in entries {
        let pin = puppet
            .pin(entry.pin_id)
            .ok_or_else(|| bad(cmd, format!("puppet pin {} does not exist on layer", entry.pin_id.0)))?;
        for &ch in entry.channels.keys() {
            let track = ch.track(pin);
            if track.key_at(frame).is_none() && track.len() >= MAX_SCALAR_KEYS {
                return Err(bad(
                    cmd,
                    format!("pin {} channel `{}` reached maximum keyframe count ({MAX_SCALAR_KEYS})", entry.pin_id.0, ch.id()),
                ));
            }
        }
    }

    let mut updated = 0usize;
    for entry in entries {
        let pin = puppet
            .pin_mut(entry.pin_id)
            .ok_or_else(|| bad(cmd, format!("puppet pin {} does not exist on layer", entry.pin_id.0)))?;
        for (&ch, &value) in &entry.channels {
            let (def, lo, hi) = ch.bounds();
            let track = ch.track_mut(pin);
            let existing = track.key_at(frame).copied();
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
                track.set_key(next, def, lo, hi);
                updated += 1;
            }
        }
    }
    puppet.sanitize();
    Ok(updated)
}

fn puppet_set_key(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.puppet.setKey";
    let obj = object_param(cmd, p)?;
    let entries = parse_set_key_entries(cmd, obj)?;
    let interp = opt_interp(cmd, obj)?;
    let breakdown = opt_bool(cmd, obj, "breakdown")?;
    let requested_frame = opt_frame(cmd, Some(obj), "frame")?;
    let id = layer_param(s, p)?;

    let frame = {
        let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
        ensure_puppet_layer_unlocked(doc, id)?;
        ensure_puppet_surface_layer(cmd, doc, id)?;
        let frame = requested_frame.unwrap_or_else(|| default_frame(doc));
        let before = doc
            .layer(id)
            .and_then(|l| l.anim_puppet.as_deref())
            .ok_or_else(|| bad(cmd, "layer has no puppet pins"))?;
        let mut preview = before.clone();
        let updated = apply_set_keys(cmd, &mut preview, frame, &entries, interp, breakdown)?;
        if updated == 0 && &preview == before {
            return Ok(json!({
                "layer": id.0,
                "frame": frame,
                "updated": 0,
                "active": before.is_active(),
            }));
        }
        frame
    };

    s.edit("Set Puppet Keyframe", move |doc, _| {
        ensure_puppet_layer_unlocked(doc, id)?;
        ensure_puppet_surface_layer(cmd, doc, id)?;
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        let puppet = layer.anim_puppet.as_deref_mut().ok_or_else(|| bad(cmd, "layer has no puppet pins"))?;
        let updated = apply_set_keys(cmd, puppet, frame, &entries, interp, breakdown)?;
        let active = puppet.is_active();
        Ok(json!({
            "layer": id.0,
            "frame": frame,
            "updated": updated,
            "active": active,
        }))
    })
}

// ---------- command 5: animation.puppet.deleteKey ----------

#[derive(Clone, Debug)]
struct DeleteKeyItem {
    pin_id: PuppetPinId,
    channel: PuppetPinChannel,
    frames: Vec<u32>,
}

#[derive(Clone, Debug)]
enum DeleteKeyRequest {
    Single {
        pin_id: Option<PuppetPinId>,
        frames: Vec<u32>,
        channels: Vec<PuppetPinChannel>,
    },
    Items(Vec<DeleteKeyItem>),
}

fn parse_delete_key_items(cmd: &str, obj: &Map<String, Value>) -> Result<Vec<DeleteKeyItem>> {
    if obj.contains_key("pinId")
        || obj.contains_key("frame")
        || obj.contains_key("frames")
        || obj.contains_key("channel")
        || obj.contains_key("channels")
    {
        return Err(bad(cmd, "specify either `items` or `pinId`/`frame`/`frames`/`channel`/`channels`, not both"));
    }
    let arr = obj
        .get("items")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty() && a.len() <= MAX_FRAME_LIST)
        .ok_or_else(|| bad(cmd, format!("`items` must be a non-empty array of at most {MAX_FRAME_LIST} objects")))?;
    let mut items = Vec::with_capacity(arr.len());
    let mut total_frames = 0usize;
    for entry in arr {
        let m = entry.as_object().ok_or_else(|| bad(cmd, "`items[]` entries must be JSON objects"))?;
        let pin_id = req_pin_id(cmd, m, "pinId")?;
        let ch_raw = m
            .get("channel")
            .and_then(Value::as_str)
            .ok_or_else(|| bad(cmd, "`items[].channel` must be a string (dx|dy|rotate)"))?;
        let channel = parse_channel_id(cmd, ch_raw)?;
        let fv = m.get("frames").ok_or_else(|| bad(cmd, "missing `items[].frames`"))?;
        let frames = parse_frames_array(cmd, fv)?;
        total_frames = total_frames.saturating_add(frames.len());
        if total_frames > MAX_FRAME_LIST {
            return Err(bad(cmd, format!("total frames across `items` must not exceed {MAX_FRAME_LIST}")));
        }
        items.push(DeleteKeyItem { pin_id, channel, frames });
    }
    Ok(items)
}

fn ensure_delete_request_pins_exist(cmd: &str, puppet: Option<&LayerPuppet>, req: &DeleteKeyRequest) -> Result<()> {
    match req {
        DeleteKeyRequest::Single { pin_id, .. } => ensure_explicit_pin_exists(cmd, puppet, *pin_id),
        DeleteKeyRequest::Items(items) => {
            for item in items {
                ensure_explicit_pin_exists(cmd, puppet, Some(item.pin_id))?;
            }
            Ok(())
        }
    }
}

fn apply_delete_keys(puppet: &mut LayerPuppet, pin_id: Option<PuppetPinId>, frames: &[u32], channels: &[PuppetPinChannel]) -> usize {
    let mut deleted = 0usize;
    for pin in &mut puppet.pins {
        if pin_id.is_some_and(|pid| pin.id != pid) {
            continue;
        }
        for &ch in channels {
            let track = ch.track_mut(pin);
            for &frame in frames {
                if track.delete_key(frame) {
                    deleted += 1;
                }
            }
        }
    }
    deleted
}

fn apply_delete_request(puppet: &mut LayerPuppet, req: &DeleteKeyRequest) -> usize {
    match req {
        DeleteKeyRequest::Single { pin_id, frames, channels } => apply_delete_keys(puppet, *pin_id, frames, channels),
        DeleteKeyRequest::Items(items) => {
            let mut deleted = 0usize;
            for item in items {
                if let Some(pin) = puppet.pin_mut(item.pin_id) {
                    let track = item.channel.track_mut(pin);
                    for &frame in &item.frames {
                        if track.delete_key(frame) {
                            deleted += 1;
                        }
                    }
                }
            }
            deleted
        }
    }
}

fn puppet_delete_key(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.puppet.deleteKey";
    let obj = opt_root_object(cmd, p)?;
    let parsed_items = match obj {
        Some(m) if m.contains_key("items") => Some(parse_delete_key_items(cmd, m)?),
        _ => None,
    };
    let single_parsed = if parsed_items.is_none() {
        Some((opt_pin_id(cmd, obj, "pinId")?, parse_channels_or_all(cmd, obj)?))
    } else {
        None
    };
    let id = layer_param(s, p)?;

    let req = {
        let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
        ensure_puppet_layer_unlocked(doc, id)?;
        ensure_puppet_surface_layer(cmd, doc, id)?;
        let req = match parsed_items {
            Some(items) => DeleteKeyRequest::Items(items),
            None => {
                let (pin_id, channels) = single_parsed.ok_or_else(|| bad(cmd, "invalid deleteKey parameters"))?;
                let frames = parse_frame_list(cmd, obj, default_frame(doc))?;
                DeleteKeyRequest::Single { pin_id, frames, channels }
            }
        };
        let before = doc.layer(id).and_then(|l| l.anim_puppet.as_deref());
        ensure_delete_request_pins_exist(cmd, before, &req)?;
        let Some(before) = before else {
            return Ok(json!({ "layer": id.0, "deleted": 0, "hasKeys": false }));
        };
        let mut preview = before.clone();
        let deleted = apply_delete_request(&mut preview, &req);
        if deleted == 0 && &preview == before {
            return Ok(json!({ "layer": id.0, "deleted": 0, "hasKeys": before.has_any_keys() }));
        }
        req
    };

    s.edit("Delete Puppet Keyframe", move |doc, _| {
        ensure_puppet_layer_unlocked(doc, id)?;
        ensure_puppet_surface_layer(cmd, doc, id)?;
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        ensure_delete_request_pins_exist(cmd, layer.anim_puppet.as_deref(), &req)?;
        let deleted = layer
            .anim_puppet
            .as_deref_mut()
            .map_or(0, |rig| apply_delete_request(rig, &req));
        prune_if_empty(&mut layer.anim_puppet);
        let has_keys = layer.anim_puppet.as_deref().is_some_and(LayerPuppet::has_any_keys);
        Ok(json!({
            "layer": id.0,
            "deleted": deleted,
            "hasKeys": has_keys,
        }))
    })
}

// ---------- command 6: animation.puppet.moveKeys ----------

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

fn apply_move_keys(puppet: &mut LayerPuppet, pin_id: Option<PuppetPinId>, frames: &[u32], delta: i64, channels: &[PuppetPinChannel]) -> usize {
    if delta == 0 {
        return 0;
    }
    let mut moved = 0usize;
    for pin in &mut puppet.pins {
        if pin_id.is_some_and(|pid| pin.id != pid) {
            continue;
        }
        for &ch in channels {
            let (def, lo, hi) = ch.bounds();
            let track = ch.track_mut(pin);
            let extracted: Vec<ScalarKey> = track.keys.iter().copied().filter(|k| frames.binary_search(&k.frame).is_ok()).collect();
            if extracted.is_empty() {
                continue;
            }
            track.keys.retain(|k| frames.binary_search(&k.frame).is_err());
            for mut k in extracted {
                k.frame = (i64::from(k.frame) + delta) as u32;
                track.set_key(k, def, lo, hi);
                moved += 1;
            }
        }
    }
    moved
}

fn puppet_move_keys(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.puppet.moveKeys";
    let obj = object_param(cmd, p)?;
    let pin_id = opt_pin_id(cmd, Some(obj), "pinId")?;
    let (frames, delta) = parse_move_spec(cmd, obj)?;
    let channels = parse_channels_or_all(cmd, Some(obj))?;
    let id = layer_param(s, p)?;

    {
        let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
        ensure_puppet_layer_unlocked(doc, id)?;
        ensure_puppet_surface_layer(cmd, doc, id)?;
        let before = doc.layer(id).and_then(|l| l.anim_puppet.as_deref());
        ensure_explicit_pin_exists(cmd, before, pin_id)?;
        if delta == 0 {
            return Ok(json!({ "layer": id.0, "moved": 0 }));
        }
        let Some(before) = before else {
            return Ok(json!({ "layer": id.0, "moved": 0 }));
        };
        let mut preview = before.clone();
        let moved = apply_move_keys(&mut preview, pin_id, &frames, delta, &channels);
        if moved == 0 && &preview == before {
            return Ok(json!({ "layer": id.0, "moved": 0 }));
        }
    }

    s.edit("Move Puppet Keyframes", move |doc, _| {
        ensure_puppet_layer_unlocked(doc, id)?;
        ensure_puppet_surface_layer(cmd, doc, id)?;
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        ensure_explicit_pin_exists(cmd, layer.anim_puppet.as_deref(), pin_id)?;
        let moved = layer
            .anim_puppet
            .as_deref_mut()
            .map_or(0, |rig| apply_move_keys(rig, pin_id, &frames, delta, &channels));
        Ok(json!({
            "layer": id.0,
            "moved": moved,
        }))
    })
}

// ---------- command 7: animation.puppet.setInterp ----------

fn apply_set_interp(
    puppet: &mut LayerPuppet,
    pin_id: Option<PuppetPinId>,
    frames: &[u32],
    channels: &[PuppetPinChannel],
    interp: Option<CameraInterp>,
    breakdown: Option<bool>,
) -> usize {
    let mut updated = 0usize;
    for pin in &mut puppet.pins {
        if pin_id.is_some_and(|pid| pin.id != pid) {
            continue;
        }
        for &ch in channels {
            let track = ch.track_mut(pin);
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
    }
    updated
}

fn puppet_set_interp(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.puppet.setInterp";
    let obj = object_param(cmd, p)?;
    let interp = opt_interp(cmd, obj)?;
    let breakdown = opt_bool(cmd, obj, "breakdown")?;
    if interp.is_none() && breakdown.is_none() {
        return Err(bad(cmd, "expected at least one of `interp` or `breakdown`"));
    }
    let pin_id = opt_pin_id(cmd, Some(obj), "pinId")?;
    let channels = parse_channels_or_all(cmd, Some(obj))?;
    let id = layer_param(s, p)?;

    let frames = {
        let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
        ensure_puppet_layer_unlocked(doc, id)?;
        ensure_puppet_surface_layer(cmd, doc, id)?;
        let frames = parse_frame_list(cmd, Some(obj), default_frame(doc))?;
        let before = doc.layer(id).and_then(|l| l.anim_puppet.as_deref());
        ensure_explicit_pin_exists(cmd, before, pin_id)?;
        let Some(before) = before else {
            return Ok(json!({ "layer": id.0, "updated": 0 }));
        };
        let mut preview = before.clone();
        let updated = apply_set_interp(&mut preview, pin_id, &frames, &channels, interp, breakdown);
        if updated == 0 && &preview == before {
            return Ok(json!({ "layer": id.0, "updated": 0 }));
        }
        frames
    };

    s.edit("Set Puppet Keyframe Interpolation", move |doc, _| {
        ensure_puppet_layer_unlocked(doc, id)?;
        ensure_puppet_surface_layer(cmd, doc, id)?;
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        ensure_explicit_pin_exists(cmd, layer.anim_puppet.as_deref(), pin_id)?;
        let updated = layer
            .anim_puppet
            .as_deref_mut()
            .map_or(0, |rig| apply_set_interp(rig, pin_id, &frames, &channels, interp, breakdown));
        Ok(json!({
            "layer": id.0,
            "updated": updated,
        }))
    })
}

// ---------- command 8: animation.puppet.setSettings ----------

fn puppet_set_settings(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.puppet.setSettings";
    let obj = object_param(cmd, p)?;
    let enabled = opt_bool(cmd, obj, "enabled")?;
    let mode = opt_mode(cmd, obj)?;
    let density = opt_density(cmd, obj)?;
    let expansion = opt_expansion(cmd, obj)?;
    if enabled.is_none() && mode.is_none() && density.is_none() && expansion.is_none() {
        return Err(bad(cmd, "expected at least one of `enabled`, `mode`, `density`, or `expansion`"));
    }
    let id = layer_param(s, p)?;

    {
        let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
        ensure_puppet_layer_unlocked(doc, id)?;
        ensure_puppet_surface_layer(cmd, doc, id)?;
        let Some(before) = doc.layer(id).and_then(|l| l.anim_puppet.as_deref()) else {
            return Ok(json!({
                "layer": id.0,
                "hasPuppet": false,
                "changed": false,
            }));
        };
        let mut preview = before.clone();
        if let Some(en) = enabled {
            preview.enabled = en;
        }
        if let Some(m) = mode {
            preview.mode = m;
        }
        if let Some(d) = density {
            preview.density = d;
        }
        if let Some(e) = expansion {
            preview.expansion = e;
        }
        preview.sanitize();
        if &preview == before {
            return Ok(json!({
                "layer": id.0,
                "hasPuppet": true,
                "changed": false,
                "enabled": before.enabled,
                "active": before.is_active(),
                "mode": before.mode.id(),
                "density": before.density.id(),
                "expansion": before.expansion,
            }));
        }
    }

    s.edit("Set Puppet Settings", move |doc, _| {
        ensure_puppet_layer_unlocked(doc, id)?;
        ensure_puppet_surface_layer(cmd, doc, id)?;
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        let Some(puppet) = layer.anim_puppet.as_deref_mut() else {
            return Ok(json!({
                "layer": id.0,
                "hasPuppet": false,
                "changed": false,
            }));
        };
        if let Some(en) = enabled {
            puppet.enabled = en;
        }
        if let Some(m) = mode {
            puppet.mode = m;
        }
        if let Some(d) = density {
            puppet.density = d;
        }
        if let Some(e) = expansion {
            puppet.expansion = e;
        }
        puppet.sanitize();
        Ok(json!({
            "layer": id.0,
            "hasPuppet": true,
            "changed": true,
            "enabled": puppet.enabled,
            "active": puppet.is_active(),
            "mode": puppet.mode.id(),
            "density": puppet.density.id(),
            "expansion": puppet.expansion,
        }))
    })
}

// ---------- command 9: animation.puppet.clear ----------

#[derive(Clone, Copy, PartialEq, Eq)]
enum PuppetClearScope {
    All,
    Keys,
}

fn parse_clear_scope(cmd: &str, obj: Option<&Map<String, Value>>) -> Result<PuppetClearScope> {
    match obj.and_then(|m| m.get("scope")) {
        None | Some(Value::Null) => Ok(PuppetClearScope::All),
        Some(Value::String(s)) => match s.as_str() {
            "all" => Ok(PuppetClearScope::All),
            "keys" => Ok(PuppetClearScope::Keys),
            _ => Err(bad(cmd, format!("unknown `scope` {s:?} (all|keys)"))),
        },
        Some(v) => Err(bad(cmd, format!("`scope` must be a string (all|keys), got {v}"))),
    }
}

fn puppet_clear(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.puppet.clear";
    let obj = opt_root_object(cmd, p)?;
    let scope = parse_clear_scope(cmd, obj)?;
    let id = layer_param(s, p)?;

    {
        let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
        ensure_puppet_layer_unlocked(doc, id)?;
        ensure_puppet_surface_layer(cmd, doc, id)?;
        let Some(before) = doc.layer(id).and_then(|l| l.anim_puppet.as_deref()) else {
            return Ok(json!({ "layer": id.0, "cleared": false, "hasPuppet": false }));
        };
        if scope == PuppetClearScope::Keys && !before.has_any_keys() {
            return Ok(json!({ "layer": id.0, "cleared": false, "hasPuppet": true }));
        }
    }

    s.edit("Clear Puppet", move |doc, _| {
        ensure_puppet_layer_unlocked(doc, id)?;
        ensure_puppet_surface_layer(cmd, doc, id)?;
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        match scope {
            PuppetClearScope::All => {
                layer.anim_puppet = None;
            }
            PuppetClearScope::Keys => {
                if let Some(rig) = layer.anim_puppet.as_deref_mut() {
                    for pin in &mut rig.pins {
                        pin.dx.keys.clear();
                        pin.dy.keys.clear();
                        pin.rotate.keys.clear();
                    }
                }
                prune_if_empty(&mut layer.anim_puppet);
            }
        }
        Ok(json!({
            "layer": id.0,
            "cleared": true,
            "hasPuppet": layer.anim_puppet.is_some(),
        }))
    })
}

// ---------- command 10: animation.puppet.bake ----------

fn algo_mode(mode: AnimPuppetMode) -> PuppetMode {
    match mode {
        AnimPuppetMode::Rigid => PuppetMode::Rigid,
        AnimPuppetMode::Normal => PuppetMode::Normal,
        AnimPuppetMode::Distort => PuppetMode::Distort,
    }
}

fn algo_density(density: AnimPuppetDensity) -> PuppetDensity {
    match density {
        AnimPuppetDensity::Fewer => PuppetDensity::Fewer,
        AnimPuppetDensity::Normal => PuppetDensity::Normal,
        AnimPuppetDensity::More => PuppetDensity::More,
    }
}

fn sanitized_expansion(puppet: &LayerPuppet) -> f64 {
    if puppet.expansion.is_finite() {
        f64::from(puppet.expansion.clamp(-MAX_PUPPET_EXPANSION_PX, MAX_PUPPET_EXPANSION_PX))
    } else {
        f64::from(DEFAULT_PUPPET_EXPANSION_PX)
    }
}

fn build_puppet_rig_solver(mesh: PuppetMesh, puppet: &LayerPuppet, pin_src: &[[f64; 2]]) -> PuppetSolver {
    let fixed_rot: Vec<bool> = puppet.pins.iter().map(|p| p.fixed_rotate || p.keep_world_angle).collect();
    let pin_opts: Vec<PuppetPinRigOpt> = puppet
        .pins
        .iter()
        .map(|p| PuppetPinRigOpt {
            influence_radius: f64::from(p.influence_radius),
            joint_softness: f64::from(p.joint_softness),
            stiffness: f64::from(p.stiffness),
        })
        .collect();
    let rigid_bones: Vec<(usize, usize)> = puppet
        .pins
        .iter()
        .enumerate()
        .filter_map(|(ci, pin)| {
            if !pin.rigid_bone {
                return None;
            }
            let pid = pin.parent_id?;
            let pi = puppet.pins.iter().position(|p| p.id == pid)?;
            (pi != ci).then_some((pi, ci))
        })
        .collect();
    PuppetSolver::new_with_rig(
        mesh,
        pin_src,
        &fixed_rot,
        &PuppetRigSolverOpts { pin_opts: &pin_opts, rigid_bones: &rigid_bones },
    )
}

fn solve_and_render_with_solver(
    src: &Surface,
    rest_bounds: Rect,
    mask: Option<&Surface>,
    solver: &PuppetSolver,
    puppet: &LayerPuppet,
    pin_src: &[[f64; 2]],
    evaluated: &[EvaluatedPuppetPin],
) -> (Surface, Option<Surface>) {
    if rest_bounds.is_empty() || solver.mesh.tris.is_empty() || evaluated.is_empty() {
        return (src.clone(), mask.cloned());
    }
    let pin_dst: Vec<[f64; 2]> = evaluated.iter().map(|p| p.dst).collect();
    let pin_rot: Vec<Option<f64>> = evaluated.iter().map(|p| p.rotate).collect();
    let pin_depths: Vec<i32> = evaluated.iter().map(|p| p.depth).collect();

    let (deformed, _) = solver.solve(&pin_dst, &pin_rot, algo_mode(puppet.mode), ITERATIONS, None);
    if deformed.len() != solver.mesh.verts.len() || deformed.is_empty() {
        return (src.clone(), mask.cloned());
    }
    let (mut x0, mut y0, mut x1, mut y1) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for p in &deformed {
        if !(p[0].is_finite() && p[1].is_finite()) {
            return (src.clone(), mask.cloned());
        }
        x0 = x0.min(p[0]);
        y0 = y0.min(p[1]);
        x1 = x1.max(p[0]);
        y1 = y1.max(p[1]);
    }
    let area = (x1 - x0 + 1.0) * (y1 - y0 + 1.0);
    if !area.is_finite() || area > MAX_ANIM_PUPPET_PIXELS {
        return (src.clone(), mask.cloned());
    }

    let order = solver.draw_order(&pin_depths, pin_src);
    let out_surface = render(src, rest_bounds, &solver.mesh, &deformed, &order, Interp::Bilinear);
    let out_mask = mask.map(|m| render_mask(m, &solver.mesh, &deformed, &order, Interp::Bilinear));
    (out_surface, out_mask)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum BakeSourceKey {
    Static,
    Cel(CelId),
    OrigFrame(usize),
    Empty,
}

struct PreparedRestSurface {
    surface: Surface,
    rest_bounds: Rect,
    solver: Option<Arc<PuppetSolver>>,
}

fn ensure_bakeable_raster_puppet<'a>(cmd: &str, doc: &'a Document, id: LayerId) -> Result<(&'a photocraft_doc::Layer, &'a LayerPuppet)> {
    ensure_puppet_layer_unlocked(doc, id)?;
    let layer = doc.layer(id).ok_or(EngineError::NoLayer(id))?;
    if !matches!(layer.content, LayerContent::Raster(_)) {
        return Err(bad(cmd, format!("layer \"{}\" must be a raster layer to bake puppet warp", layer.name)));
    }
    let puppet = layer
        .anim_puppet
        .as_deref()
        .filter(|p| p.is_active())
        .ok_or_else(|| bad(cmd, format!("layer \"{}\" has no active puppet rig to bake", layer.name)))?;
    Ok((layer, puppet))
}

fn puppet_bake_single_frame(s: &mut Session, id: LayerId, requested_frame: Option<u32>, cmd: &str) -> Result<Value> {
    let (target_frame, baked_surface, baked_mask) = {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        let snap = crate::video_cmds::snapshot_for_write(&st.doc);
        let (layer, puppet) = ensure_bakeable_raster_puppet(cmd, &snap, id)?;
        let frame = requested_frame.unwrap_or_else(|| default_frame(&snap)) as usize;

        let src_surface = if let Some(v) = &layer.video {
            if frame >= v.len() {
                return Err(bad(cmd, format!("frame {frame} is outside the layer's {} frames", v.len())));
            }
            crate::video_cmds::resolve_video_frame_surface(v, frame, snap.size, snap.pixel_format(), 1, true)
                .unwrap_or_else(|| Surface::new(snap.pixel_format()))
        } else {
            match &layer.content {
                LayerContent::Raster(surf) => surf.clone(),
                _ => return Err(bad(cmd, "layer must be a raster layer to bake puppet warp")),
            }
        };

        let linked_mask = layer.mask.as_ref().filter(|m| m.enabled && m.linked).map(|m| &m.surface);
        let rest_bounds = src_surface.content_bounds();
        let (out_surf, out_mask) = if puppet.is_identity_at(frame) || rest_bounds.is_empty() {
            (src_surface, linked_mask.cloned())
        } else {
            let evaluated = puppet.eval_at(frame);
            let pin_src: Vec<[f64; 2]> = evaluated.iter().map(|p| p.src).collect();
            let mesh = build_mesh(&src_surface, rest_bounds, algo_density(puppet.density), sanitized_expansion(puppet));
            let solver = build_puppet_rig_solver(mesh, puppet, &pin_src);
            solve_and_render_with_solver(&src_surface, rest_bounds, linked_mask, &solver, puppet, &pin_src, &evaluated)
        };
        (frame, out_surf, out_mask)
    };

    s.edit("Bake Puppet Warp", move |doc, _| {
        if doc.has_video_layers() {
            crate::video_cmds::store(doc);
        }
        let _ = ensure_bakeable_raster_puppet(cmd, doc, id)?;
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        if let Some(v) = &mut layer.video {
            crate::video_cmds::set_frame_surface(v, target_frame, baked_surface);
        } else if let LayerContent::Raster(surf) = &mut layer.content {
            *surf = baked_surface;
        }
        if let Some(bm) = baked_mask
            && let Some(m) = &mut layer.mask
            && m.enabled
            && m.linked
        {
            m.surface = bm;
        }
        layer.anim_puppet = None;
        if doc.has_video_layers() {
            crate::video_cmds::sync(doc);
        }
        Ok(json!({
            "layer": id.0,
            "baked": true,
            "allFrames": false,
            "frames": 1,
            "uniqueCels": 1,
        }))
    })
}

fn read_mask_channel_0(mask_surf: &Surface, r: Rect) -> Vec<f32> {
    let raw = mask_surf.read_region(r);
    let ch = mask_surf.channels();
    if ch <= 1 {
        raw
    } else {
        raw.chunks_exact(ch).map(|p| p[0]).collect()
    }
}

fn read_feathered_mask_values(mask_surf: &Surface, r: Rect, feather: f32) -> Vec<f32> {
    let w = r.width() as usize;
    let h = r.height() as usize;
    if !(feather.is_finite() && feather > 0.0) {
        return read_mask_channel_0(mask_surf, r);
    }
    let pad = photocraft_algo::selection::feather_reach(feather).min(1024);
    let pad_i32 = i32::try_from(pad).unwrap_or(0);
    let pr = Rect::new(
        r.x0.saturating_sub(pad_i32),
        r.y0.saturating_sub(pad_i32),
        r.x1.saturating_add(pad_i32),
        r.y1.saturating_add(pad_i32),
    );
    let pw = pr.width() as usize;
    let ph = pr.height() as usize;
    let max_padded = 64 * 1024 * 1024;
    if pad == 0 || pw.checked_mul(ph).is_none_or(|n| n > max_padded) {
        let base = read_mask_channel_0(mask_surf, r);
        return photocraft_algo::selection::feather(&base, w, h, feather);
    }
    let padded = read_mask_channel_0(mask_surf, pr);
    let blurred = photocraft_algo::selection::feather(&padded, pw, ph, feather);
    let mut cropped = vec![0.0f32; w.saturating_mul(h)];
    let pad_x = r.x0.saturating_sub(pr.x0).max(0) as usize;
    let pad_y = r.y0.saturating_sub(pr.y0).max(0) as usize;
    for y in 0..h {
        let src_start = (y + pad_y).saturating_mul(pw).saturating_add(pad_x);
        let dst_start = y.saturating_mul(w);
        if let (Some(src), Some(dst)) = (blurred.get(src_start..src_start + w), cropped.get_mut(dst_start..dst_start + w)) {
            dst.copy_from_slice(src);
        }
    }
    cropped
}

fn apply_warped_mask_to_surface(surf: &mut Surface, mask_surf: &Surface, density: f32, feather: f32) {
    if !surf.format().alpha {
        let fmt = surf.format();
        *surf = surf.convert(photocraft_color::PixelFormat::new(fmt.mode, fmt.sample, true));
    }
    let r = surf.content_bounds();
    if r.is_empty() {
        return;
    }
    let n = surf.channels();
    if n < 2 {
        return;
    }
    let mask_vals = read_feathered_mask_values(mask_surf, r, feather);
    let mut px = surf.read_region(r);
    let d = if density.is_finite() { density.clamp(0.0, 1.0) } else { 1.0 };
    for (chunk, &mv) in px.chunks_exact_mut(n).zip(&mask_vals) {
        let m = if mv.is_finite() { mv.clamp(0.0, 1.0) } else { 0.0 };
        let cov = ((1.0 - d) + d * m).clamp(0.0, 1.0);
        if let Some(alpha) = chunk.last_mut() {
            *alpha *= cov;
        }
    }
    surf.write_region(r, &px);
    surf.prune();
}

fn puppet_bake_all_frames(s: &mut Session, id: LayerId, cmd: &str) -> Result<Value> {
    let (out_len, fmt, frame_to_unique, baked_surfaces, had_linked_mask) = {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        let snap = crate::video_cmds::snapshot_for_write(&st.doc);
        if snap.timeline.is_none() {
            return Err(bad(cmd, "`allFrames: true` requires a timeline"));
        }
        let (layer, puppet) = ensure_bakeable_raster_puppet(cmd, &snap, id)?;
        let linked_mask: Option<(Surface, f32, f32)> = layer
            .mask
            .as_ref()
            .filter(|m| m.enabled && m.linked)
            .map(|m| (m.surface.clone(), m.density, m.feather));
        let had_linked_mask = linked_mask.is_some();
        let out_len = layer
            .video
            .as_ref()
            .map(VideoData::len)
            .filter(|&n| n > 0)
            .unwrap_or_else(|| snap.timeline.as_ref().map_or(1, |t| t.duration))
            .clamp(1, photocraft_doc::video::MAX_FRAMES);

        let doc_fmt = snap.pixel_format();
        let fmt = photocraft_color::PixelFormat::new(doc_fmt.mode, doc_fmt.sample, true);

        let mut job_map: HashMap<(BakeSourceKey, u64), usize> = HashMap::new();
        let mut unique_jobs: Vec<(BakeSourceKey, usize)> = Vec::new();
        let mut frame_to_unique: Vec<Option<usize>> = Vec::with_capacity(out_len);
        let mut rest_rep_frame: HashMap<BakeSourceKey, usize> = HashMap::new();

        for f in 0..out_len {
            let src_key = match &layer.video {
                Some(v) => {
                    if f >= v.len() {
                        BakeSourceKey::Empty
                    } else if !v.show_altered && v.original_frames.is_some() {
                        BakeSourceKey::OrigFrame(f)
                    } else {
                        let cid = v.cel_at(f).unwrap_or(CelId::EMPTY);
                        if cid.is_empty() { BakeSourceKey::Empty } else { BakeSourceKey::Cel(cid) }
                    }
                }
                None => BakeSourceKey::Static,
            };
            if src_key == BakeSourceKey::Empty {
                frame_to_unique.push(None);
                continue;
            }
            rest_rep_frame.entry(src_key).or_insert(f);
            let mut h = DefaultHasher::new();
            puppet.hash_at(f, &mut h);
            let pose_hash = h.finish();
            let uid = if let Some(&existing) = job_map.get(&(src_key, pose_hash)) {
                existing
            } else {
                let next = unique_jobs.len();
                job_map.insert((src_key, pose_hash), next);
                unique_jobs.push((src_key, f));
                next
            };
            frame_to_unique.push(Some(uid));
        }

        let rest_eval = puppet.eval_at(0);
        let pin_src: Vec<[f64; 2]> = rest_eval.iter().map(|p| p.src).collect();
        let exp = sanitized_expansion(puppet);
        let density = algo_density(puppet.density);

        // Build ARAP mesh & Cholesky solver once per distinct rest surface.
        let mut rest_map: HashMap<BakeSourceKey, PreparedRestSurface> = HashMap::with_capacity(rest_rep_frame.len());
        for (src_key, rep_f) in rest_rep_frame {
            let surface = match src_key {
                BakeSourceKey::Static => match &layer.content {
                    LayerContent::Raster(surf) => surf.clone(),
                    _ => Surface::new(fmt),
                },
                BakeSourceKey::Cel(_) | BakeSourceKey::OrigFrame(_) => layer
                    .video
                    .as_ref()
                    .and_then(|v| crate::video_cmds::resolve_video_frame_surface(v, rep_f, snap.size, snap.pixel_format(), 1, true))
                    .unwrap_or_else(|| Surface::new(fmt)),
                BakeSourceKey::Empty => Surface::new(fmt),
            };
            let rest_bounds = surface.content_bounds();
            let solver = if rest_bounds.is_empty() || pin_src.is_empty() {
                None
            } else {
                let mesh = build_mesh(&surface, rest_bounds, density, exp);
                Some(Arc::new(build_puppet_rig_solver(mesh, puppet, &pin_src)))
            };
            rest_map.insert(src_key, PreparedRestSurface { surface, rest_bounds, solver });
        }

        let baked_surfaces: Vec<Surface> = unique_jobs
            .par_iter()
            .map(|&(src_key, rep_f)| {
                let Some(rest) = rest_map.get(&src_key) else {
                    return Surface::new(fmt);
                };
                let mask_ref = linked_mask.as_ref().map(|(s, _, _)| s);
                let (mut surf, out_mask) = if puppet.is_identity_at(rep_f) || rest.rest_bounds.is_empty() {
                    (rest.surface.clone(), mask_ref.cloned())
                } else if let Some(solver) = rest.solver.as_deref() {
                    let evaluated = puppet.eval_at(rep_f);
                    solve_and_render_with_solver(&rest.surface, rest.rest_bounds, mask_ref, solver, puppet, &pin_src, &evaluated)
                } else {
                    (rest.surface.clone(), mask_ref.cloned())
                };
                if let (Some(wm), Some((_, mask_density, mask_feather))) = (out_mask.as_ref(), linked_mask.as_ref()) {
                    apply_warped_mask_to_surface(&mut surf, wm, *mask_density, *mask_feather);
                }
                surf
            })
            .collect();

        (out_len, fmt, frame_to_unique, baked_surfaces, had_linked_mask)
    };

    s.edit("Bake Puppet Warp (All Frames)", move |doc, _| {
        crate::video_cmds::store(doc);
        let _ = ensure_bakeable_raster_puppet(cmd, doc, id)?;
        let mut cels = vec![Cel::blank(fmt)];
        let mut unique_cids = Vec::with_capacity(baked_surfaces.len());
        for surf in baked_surfaces {
            if surf.content_bounds().is_empty() {
                unique_cids.push(CelId::EMPTY);
            } else {
                let cid = CelId(u32::try_from(cels.len()).unwrap_or(u32::MAX));
                cels.push(Cel::from_surface(surf));
                unique_cids.push(cid);
            }
        }
        let unique_cels = cels.len().saturating_sub(1);
        let mut exposure = vec![CelId::EMPTY; out_len];
        for (f, u_opt) in frame_to_unique.into_iter().enumerate() {
            if let Some(uid) = u_opt
                && let Some(slot) = exposure.get_mut(f)
                && let Some(&cid) = unique_cids.get(uid)
            {
                *slot = cid;
            }
        }
        let fps = doc.timeline.as_ref().map_or(12.0, |t| t.fps);
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        layer.video = Some(VideoData::from_cels(cels, exposure, fps));
        layer.anim_puppet = None;
        if had_linked_mask {
            layer.mask = None;
        }
        if let Some(t) = &mut doc.timeline {
            crate::video_cmds::grow_duration(t, out_len);
            t.clamp();
        }
        crate::video_cmds::sync_other_video_lengths(doc, out_len);
        crate::video_cmds::sync(doc);
        Ok(json!({
            "layer": id.0,
            "baked": true,
            "allFrames": true,
            "frames": out_len,
            "uniqueCels": unique_cels,
        }))
    })
}

fn puppet_bake(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.puppet.bake";
    let obj = opt_root_object(cmd, p)?;
    let all_frames = obj.map_or(Ok(None), |m| opt_bool(cmd, m, "allFrames"))?.unwrap_or(false);
    let requested_frame = opt_frame(cmd, obj, "frame")?;
    let id = layer_param(s, p)?;

    if all_frames {
        puppet_bake_all_frames(s, id, cmd)
    } else {
        puppet_bake_single_frame(s, id, requested_frame, cmd)
    }
}

// ---------- command 11: animation.puppet.get ----------

fn puppet_get(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.puppet.get";
    let obj = opt_root_object(cmd, p)?;
    let requested_frame = opt_frame(cmd, obj, "frame")?;
    let id = layer_param(s, p)?;
    let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
    let layer = doc.layer(id).ok_or(EngineError::NoLayer(id))?;
    let frame = requested_frame.unwrap_or_else(|| default_frame(doc));

    let Some(puppet) = layer.anim_puppet.as_deref() else {
        return Ok(json!({
            "layer": id.0,
            "frame": frame,
            "hasPuppet": false,
            "enabled": false,
            "active": false,
            "mode": AnimPuppetMode::default().id(),
            "density": AnimPuppetDensity::default().id(),
            "expansion": DEFAULT_PUPPET_EXPANSION_PX,
            "keyFrames": [],
            "pins": [],
        }));
    };

    let f64_frame = f64::from(frame);
    let evaluated = puppet.eval_at(frame as usize);
    let pins: Vec<Value> = puppet
        .pins
        .iter()
        .zip(&evaluated)
        .map(|(pin, ev)| {
            let dx = pin.dx.eval_at_f64(f64_frame, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
            let dy = pin.dy.eval_at_f64(f64_frame, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
            let rotate = pin.rotate.eval_at_f64(f64_frame, 0.0, -MAX_PUPPET_ROTATION_DEG, MAX_PUPPET_ROTATION_DEG);
            json!({
                "id": pin.id.0,
                "name": pin.name,
                "src": [pin.src[0], pin.src[1]],
                "dst": [ev.dst[0], ev.dst[1]],
                "dx": dx,
                "dy": dy,
                "rotate": rotate,
                "worldRotate": ev.world_rotate_deg,
                "fixedRotate": pin.fixed_rotate,
                "depth": pin.depth,
                "parentId": pin.parent_id.map(|p| p.0),
                "rigidBone": pin.rigid_bone,
                "ikEnabled": pin.ik_enabled,
                "ikFlipBend": pin.ik_flip_bend,
                "keepWorldAngle": pin.keep_world_angle,
                "stiff": pin.stiffness >= 0.5,
                "stiffness": pin.stiffness,
                "influenceRadius": pin.influence_radius,
                "jointSoftness": pin.joint_softness,
                "canIk": puppet.ik_chain(pin.id).is_some(),
                "hasKeys": pin.has_any_keys(),
                "tracks": {
                    "dx": serde_json::to_value(&pin.dx).unwrap_or_else(|_| json!({})),
                    "dy": serde_json::to_value(&pin.dy).unwrap_or_else(|_| json!({})),
                    "rotate": serde_json::to_value(&pin.rotate).unwrap_or_else(|_| json!({})),
                },
            })
        })
        .collect();

    Ok(json!({
        "layer": id.0,
        "frame": frame,
        "hasPuppet": true,
        "enabled": puppet.enabled,
        "active": puppet.is_active(),
        "mode": puppet.mode.id(),
        "density": puppet.density.id(),
        "expansion": puppet.expansion,
        "keyFrames": puppet.all_key_frames(),
        "pins": pins,
    }))
}

// ---------- command 12: animation.puppet.editKeys ----------

#[derive(Clone, Copy, Debug)]
struct PuppetKeyEdit {
    pin_id: PuppetPinId,
    channel: PuppetPinChannel,
    old_frame: u32,
    new_frame: u32,
    value: Option<f32>,
    interp: Option<CameraInterp>,
    breakdown: Option<bool>,
}

fn parse_puppet_key_edits(cmd: &str, obj: &Map<String, Value>) -> Result<Vec<PuppetKeyEdit>> {
    let arr = obj
        .get("edits")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty() && a.len() <= MAX_FRAME_LIST)
        .ok_or_else(|| bad(cmd, format!("`edits` must be a non-empty array of at most {MAX_FRAME_LIST} objects")))?;
    let mut edits = Vec::with_capacity(arr.len());
    for item in arr {
        let m = item.as_object().ok_or_else(|| bad(cmd, "`edits[]` entries must be JSON objects"))?;
        let pin_id = req_pin_id(cmd, m, "pinId")?;
        let ch_raw = m
            .get("channel")
            .and_then(Value::as_str)
            .ok_or_else(|| bad(cmd, "`edits[].channel` must be a string (dx|dy|rotate)"))?;
        let channel = parse_channel_id(cmd, ch_raw)?;
        let old_v = m.get("oldFrame").ok_or_else(|| bad(cmd, "missing `edits[].oldFrame`"))?;
        let new_v = m.get("newFrame").ok_or_else(|| bad(cmd, "missing `edits[].newFrame`"))?;
        let old_frame = parse_u32_frame(cmd, old_v, "edits[].oldFrame")?;
        let new_frame = parse_u32_frame(cmd, new_v, "edits[].newFrame")?;
        let (_, lo, hi) = channel.bounds();
        let value = match m.get("value") {
            None | Some(Value::Null) => None,
            Some(v) => Some(parse_f32_in_range(cmd, "edits[].value", v, lo, hi)?),
        };
        let interp = opt_interp(cmd, m)?;
        let breakdown = opt_bool(cmd, m, "breakdown")?;
        edits.push(PuppetKeyEdit { pin_id, channel, old_frame, new_frame, value, interp, breakdown });
    }
    Ok(edits)
}

fn apply_puppet_key_edits(cmd: &str, puppet: &mut LayerPuppet, edits: &[PuppetKeyEdit]) -> Result<usize> {
    let mut grouped: BTreeMap<(PuppetPinId, PuppetPinChannel), Vec<PuppetKeyEdit>> = BTreeMap::new();
    for &e in edits {
        if puppet.pin(e.pin_id).is_none() {
            return Err(bad(cmd, format!("puppet pin {} does not exist on layer", e.pin_id.0)));
        }
        grouped.entry((e.pin_id, e.channel)).or_default().push(e);
    }
    // Check capacity before mutating.
    for (&(pin_id, ch), group) in &grouped {
        let Some(pin) = puppet.pin(pin_id) else {
            return Err(bad(cmd, format!("puppet pin {} does not exist on layer", pin_id.0)));
        };
        let tr = ch.track(pin);
        let removed: BTreeSet<u32> = group.iter().filter_map(|e| tr.key_at(e.old_frame).map(|_| e.old_frame)).collect();
        let remaining = tr.len().saturating_sub(removed.len());
        let added: BTreeSet<u32> = group
            .iter()
            .filter(|e| tr.key_at(e.old_frame).is_some())
            .map(|e| e.new_frame)
            .collect();
        if remaining.saturating_add(added.len()) > MAX_SCALAR_KEYS {
            return Err(bad(
                cmd,
                format!("pin {} channel `{}` would exceed maximum keyframe count ({MAX_SCALAR_KEYS})", pin_id.0, ch.id()),
            ));
        }
    }
    let mut updated = 0usize;
    for ((pin_id, ch), group) in grouped {
        let (def, lo, hi) = ch.bounds();
        let Some(pin) = puppet.pin_mut(pin_id) else {
            continue;
        };
        let tr = ch.track_mut(pin);
        let mut extracted: Vec<(u32, ScalarKey)> = Vec::new();
        for e in &group {
            if let Some(&orig) = tr.key_at(e.old_frame) {
                let next = ScalarKey {
                    frame: e.new_frame,
                    value: e.value.unwrap_or(orig.value),
                    interp: e.interp.unwrap_or(orig.interp),
                    breakdown: e.breakdown.unwrap_or(orig.breakdown),
                };
                extracted.push((e.old_frame, next));
            }
        }
        if extracted.is_empty() {
            continue;
        }
        let remove_frames: BTreeSet<u32> = extracted.iter().map(|&(f, _)| f).collect();
        tr.keys.retain(|k| !remove_frames.contains(&k.frame));
        for (_, key) in extracted {
            tr.set_key(key, def, lo, hi);
            updated += 1;
        }
    }
    puppet.sanitize();
    Ok(updated)
}

fn puppet_edit_keys(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.puppet.editKeys";
    let obj = object_param(cmd, p)?;
    let edits = parse_puppet_key_edits(cmd, obj)?;
    let id = layer_param(s, p)?;

    {
        let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
        ensure_puppet_layer_unlocked(doc, id)?;
        ensure_puppet_surface_layer(cmd, doc, id)?;
        let before = doc
            .layer(id)
            .and_then(|l| l.anim_puppet.as_deref())
            .ok_or_else(|| bad(cmd, "layer has no puppet pins"))?;
        let mut preview = before.clone();
        let updated = apply_puppet_key_edits(cmd, &mut preview, &edits)?;
        if updated == 0 || &preview == before {
            return Ok(json!({ "layer": id.0, "updated": 0 }));
        }
    }

    s.edit("Edit Puppet Keyframes", move |doc, _| {
        ensure_puppet_layer_unlocked(doc, id)?;
        ensure_puppet_surface_layer(cmd, doc, id)?;
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        let puppet = layer.anim_puppet.as_deref_mut().ok_or_else(|| bad(cmd, "layer has no puppet pins"))?;
        let updated = apply_puppet_key_edits(cmd, puppet, &edits)?;
        Ok(json!({ "layer": id.0, "updated": updated }))
    })
}

// ---------- command 13: animation.puppet.setInfinity ----------

fn puppet_set_infinity(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.puppet.setInfinity";
    let obj = object_param(cmd, p)?;
    let pin_id = req_pin_id(cmd, obj, "pinId")?;
    let ch_raw = obj
        .get("channel")
        .and_then(Value::as_str)
        .ok_or_else(|| bad(cmd, "`channel` must be a string (dx|dy|rotate)"))?;
    let channel = parse_channel_id(cmd, ch_raw)?;
    let pre = opt_infinity_mode(cmd, obj, "pre")?;
    let post = opt_infinity_mode(cmd, obj, "post")?;
    if pre.is_none() && post.is_none() {
        return Err(bad(cmd, "expected at least one of `pre` or `post`"));
    }
    let id = layer_param(s, p)?;

    {
        let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
        ensure_puppet_layer_unlocked(doc, id)?;
        ensure_puppet_surface_layer(cmd, doc, id)?;
        let before = doc
            .layer(id)
            .and_then(|l| l.anim_puppet.as_deref())
            .ok_or_else(|| bad(cmd, format!("puppet pin {} does not exist on layer", pin_id.0)))?;
        let pin = before
            .pin(pin_id)
            .ok_or_else(|| bad(cmd, format!("puppet pin {} does not exist on layer", pin_id.0)))?;
        let tr = channel.track(pin);
        let next_pre = pre.unwrap_or(tr.pre_infinity);
        let next_post = post.unwrap_or(tr.post_infinity);
        if tr.pre_infinity == next_pre && tr.post_infinity == next_post {
            return Ok(json!({
                "layer": id.0,
                "pinId": pin_id.0,
                "channel": channel.id(),
                "pre": tr.pre_infinity.id(),
                "post": tr.post_infinity.id(),
                "changed": false,
            }));
        }
    }

    s.edit("Set Puppet Channel Infinity", move |doc, _| {
        ensure_puppet_layer_unlocked(doc, id)?;
        ensure_puppet_surface_layer(cmd, doc, id)?;
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        let puppet = layer
            .anim_puppet
            .as_deref_mut()
            .ok_or_else(|| bad(cmd, format!("puppet pin {} does not exist on layer", pin_id.0)))?;
        let pin = puppet
            .pin_mut(pin_id)
            .ok_or_else(|| bad(cmd, format!("puppet pin {} does not exist on layer", pin_id.0)))?;
        let tr = channel.track_mut(pin);
        if let Some(m) = pre {
            tr.pre_infinity = m;
        }
        if let Some(m) = post {
            tr.post_infinity = m;
        }
        Ok(json!({
            "layer": id.0,
            "pinId": pin_id.0,
            "channel": channel.id(),
            "pre": tr.pre_infinity.id(),
            "post": tr.post_infinity.id(),
            "changed": true,
        }))
    })
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        CommandSpec {
            id: "animation.puppet.addPin",
            label: "Add Puppet Pin",
            menu: &[],
            shortcut: None,
            params: r##"{"layer":id?,"x":f32,"y":f32,"name":str?,"depth":i32=0,"fixedRotate":bool=false,"parentId":u32?,"rigidBone":bool=false,"keepWorldAngle":bool=false,"stiff":bool|f32=0.0,"stiffness":0..1?,"influenceRadius":0..2000?,"jointSoftness":0..1?,"mode":"rigid|normal|distort"?,"density":"fewer|normal|more"?,"expansion":-200..200?}"##,
            enabled: has_layer_target,
            run: puppet_add_pin,
            journal: true,
        },
        CommandSpec {
            id: "animation.puppet.removePin",
            label: "Remove Puppet Pin",
            menu: &[],
            shortcut: None,
            params: r##"{"layer":id?,"pinId":u32}"##,
            enabled: has_layer_target,
            run: puppet_remove_pin,
            journal: true,
        },
        CommandSpec {
            id: "animation.puppet.setPinProps",
            label: "Set Puppet Pin Properties",
            menu: &[],
            shortcut: None,
            params: r##"{"layer":id?,"pinId":u32,"src":[x,y]?,"name":str?,"depth":i32?,"fixedRotate":bool?,"parentId":u32|null?,"rigidBone":bool?,"ikEnabled":bool?,"bakeFrame":u32?,"ikFlipBend":bool?,"keepWorldAngle":bool?,"stiff":bool|f32?,"stiffness":0..1?,"influenceRadius":0..2000?,"jointSoftness":0..1?}"##,
            enabled: has_layer_target,
            run: puppet_set_pin_props,
            journal: true,
        },
        CommandSpec {
            id: "animation.puppet.setKey",
            label: "Set Puppet Keyframe",
            menu: &[],
            shortcut: None,
            params: r##"{"layer":id?,"pinId":u32,"frame":u32?,"dx":f32?,"dy":f32?,"rotate":f32?,"interp":"hold|linear|easeIn|easeOut|easeInOut"|{"bezier":[x1,y1,x2,y2]}?,"breakdown":bool?} | {"layer":id?,"frame":u32?,"pins":[{"pinId":u32,"dx":f32?,"dy":f32?,"rotate":f32?}],"interp":...,"breakdown":bool?}"##,
            enabled: has_layer_target,
            run: puppet_set_key,
            journal: true,
        },
        CommandSpec {
            id: "animation.puppet.deleteKey",
            label: "Delete Puppet Keyframe",
            menu: &[],
            shortcut: None,
            params: r##"{"layer":id?,"pinId":u32?,"frame":u32?,"frames":[u32]?,"channel":"dx|dy|rotate"?,"channels":["dx|dy|rotate"]?} | {"layer":id?,"items":[{"pinId":u32,"channel":"dx|dy|rotate","frames":[u32]}]}"##,
            enabled: has_layer_target,
            run: puppet_delete_key,
            journal: true,
        },
        CommandSpec {
            id: "animation.puppet.moveKeys",
            label: "Move Puppet Keyframes",
            menu: &[],
            shortcut: None,
            params: r##"{"layer":id?,"pinId":u32?,"frames":[u32]|"fromFrame":u32,"delta":i32|"toFrame":u32,"channel":"dx|dy|rotate"?,"channels":["dx|dy|rotate"]?}"##,
            enabled: has_layer_target,
            run: puppet_move_keys,
            journal: true,
        },
        CommandSpec {
            id: "animation.puppet.setInterp",
            label: "Set Puppet Keyframe Interpolation",
            menu: &[],
            shortcut: None,
            params: r##"{"layer":id?,"pinId":u32?,"frame":u32?,"frames":[u32]?,"channel":"dx|dy|rotate"?,"channels":["dx|dy|rotate"]?,"interp":"hold|linear|easeIn|easeOut|easeInOut"|{"bezier":[x1,y1,x2,y2]}?,"breakdown":bool?}"##,
            enabled: has_layer_target,
            run: puppet_set_interp,
            journal: true,
        },
        CommandSpec {
            id: "animation.puppet.setSettings",
            label: "Set Puppet Settings",
            menu: &[],
            shortcut: None,
            params: r##"{"layer":id?,"enabled":bool?,"mode":"rigid|normal|distort"?,"density":"fewer|normal|more"?,"expansion":-200..200?}"##,
            enabled: has_layer_target,
            run: puppet_set_settings,
            journal: true,
        },
        CommandSpec {
            id: "animation.puppet.clear",
            label: "Clear Puppet",
            menu: &[],
            shortcut: None,
            params: r##"{"layer":id?,"scope":"all|keys"="all"}"##,
            enabled: has_layer_target,
            run: puppet_clear,
            journal: true,
        },
        CommandSpec {
            id: "animation.puppet.bake",
            label: "Bake Puppet Warp",
            menu: &[],
            shortcut: None,
            params: r##"{"layer":id?,"allFrames":bool=false,"frame":u32?}"##,
            enabled: has_layer_target,
            run: puppet_bake,
            journal: true,
        },
        CommandSpec {
            id: "animation.puppet.get",
            label: "Get Puppet",
            menu: &[],
            shortcut: None,
            params: r##"{"layer":id?,"frame":u32?}"##,
            enabled: has_layer_target,
            run: puppet_get,
            journal: false,
        },
        CommandSpec {
            id: "animation.puppet.editKeys",
            label: "Edit Puppet Keyframes",
            menu: &[],
            shortcut: None,
            params: r##"{"layer":id?,"edits":[{"pinId":u32,"channel":"dx|dy|rotate","oldFrame":u32,"newFrame":u32,"value":f32?,"interp":"auto|hold|linear|easeIn|easeOut|easeInOut"|{"bezier":[x1,y1,x2,y2]}?,"breakdown":bool?}]}"##,
            enabled: has_layer_target,
            run: puppet_edit_keys,
            journal: true,
        },
        CommandSpec {
            id: "animation.puppet.setInfinity",
            label: "Set Puppet Channel Infinity",
            menu: &[],
            shortcut: None,
            params: r##"{"layer":id?,"pinId":u32,"channel":"dx|dy|rotate","pre":"constant|cycle|cycleOffset|oscillate"?,"post":"constant|cycle|cycleOffset|oscillate"?}"##,
            enabled: has_layer_target,
            run: puppet_set_infinity,
            journal: true,
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn new_doc_session(width: u32, height: u32) -> Session {
        let mut s = Session::new();
        s.execute("file.new", json!({ "width": width, "height": height, "background": "transparent" })).unwrap();
        s
    }

    fn active_layer_id(s: &Session) -> LayerId {
        s.active().unwrap().active_layer.unwrap()
    }

    fn assert_puppet_pins_and_props(s: &mut Session, layer_id: LayerId) {
        // Initial get on layer without puppet.
        let empty = s.execute("animation.puppet.get", json!({})).unwrap();
        assert_eq!(empty["layer"], layer_id.0);
        assert_eq!(empty["hasPuppet"], false);
        assert_eq!(empty["active"], false);
        assert_eq!(empty["pins"], json!([]));

        // 0-Undo no-op on setSettings/removePin/clear when absent.
        let rev0 = s.active().unwrap().revision;
        let past0 = s.active().unwrap().history.past_len();
        let noop_settings = s.execute("animation.puppet.setSettings", json!({ "enabled": false })).unwrap();
        assert_eq!(noop_settings["hasPuppet"], false);
        assert_eq!(noop_settings["changed"], false);
        let noop_rm = s.execute("animation.puppet.removePin", json!({ "pinId": 99 })).unwrap();
        assert_eq!(noop_rm["removed"], false);
        let noop_clr = s.execute("animation.puppet.clear", json!({})).unwrap();
        assert_eq!(noop_clr["cleared"], false);
        assert_eq!(s.active().unwrap().revision, rev0);
        assert_eq!(s.active().unwrap().history.past_len(), past0);

        // addPin (pin 1 with settings, pin 2 with depth & fixedRotate).
        let p1 = s
            .execute(
                "animation.puppet.addPin",
                json!({ "x": 20.0, "y": 40.0, "name": "Root", "mode": "rigid", "density": "more", "expansion": 6.0 }),
            )
            .unwrap();
        assert_eq!(p1["pinId"], 1);
        assert_eq!(p1["name"], "Root");
        assert_eq!(p1["pinCount"], 1);
        assert_eq!(p1["active"], true);

        let p2 = s
            .execute("animation.puppet.addPin", json!({ "x": 100.0, "y": 40.0, "depth": 3, "fixedRotate": true }))
            .unwrap();
        assert_eq!(p2["pinId"], 2);
        assert_eq!(p2["name"], "Pin 2");
        assert_eq!(p2["pinCount"], 2);
    }

    fn assert_puppet_set_and_get_keys(s: &mut Session) {
        // setPinProps + 0-Undo no-op on identical props.
        let props_res = s
            .execute("animation.puppet.setPinProps", json!({ "pinId": 2, "name": "Tip", "src": [104.0, 42.0], "depth": 5 }))
            .unwrap();
        assert_eq!(props_res["changed"], true);
        assert_eq!(props_res["name"], "Tip");
        assert_eq!(props_res["depth"], 5);
        let past_before_noop = s.active().unwrap().history.past_len();
        let props_noop = s
            .execute("animation.puppet.setPinProps", json!({ "pinId": 2, "name": "Tip", "depth": 5 }))
            .unwrap();
        assert_eq!(props_noop["changed"], false);
        assert_eq!(s.active().unwrap().history.past_len(), past_before_noop);

        // Single-pin setKey + batch setKey.
        let k1 = s
            .execute("animation.puppet.setKey", json!({ "pinId": 2, "frame": 0, "dx": 0.0, "dy": 0.0, "interp": "linear" }))
            .unwrap();
        assert_eq!(k1["updated"], 2);
        let k_batch = s
            .execute(
                "animation.puppet.setKey",
                json!({
                    "frame": 4,
                    "pins": [
                        { "pinId": 1, "dx": 2.0 },
                        { "pinId": 2, "dx": 20.0, "dy": -12.0, "rotate": 30.0 }
                    ],
                    "interp": "easeInOut",
                    "breakdown": true
                }),
            )
            .unwrap();
        assert_eq!(k_batch["updated"], 4);

        // Identical setKey is 0-Undo no-op.
        let past_k = s.active().unwrap().history.past_len();
        let k_noop = s
            .execute("animation.puppet.setKey", json!({ "pinId": 1, "frame": 4, "dx": 2.0 }))
            .unwrap();
        assert_eq!(k_noop["updated"], 0);
        assert_eq!(s.active().unwrap().history.past_len(), past_k);

        // get at midpoint frame 2.
        let got = s.execute("animation.puppet.get", json!({ "frame": 2 })).unwrap();
        assert_eq!(got["hasPuppet"], true);
        assert_eq!(got["mode"], "rigid");
        assert_eq!(got["density"], "more");
        assert_eq!(got["expansion"], 6.0);
        assert_eq!(got["keyFrames"], json!([0, 4]));
        assert!((got["pins"][1]["dx"].as_f64().unwrap() - 10.0).abs() < 1e-4);
        assert!((got["pins"][1]["dy"].as_f64().unwrap() - (-6.0)).abs() < 1e-4);
    }

    fn assert_puppet_move_and_interp(s: &mut Session, layer_id: LayerId) {
        // Add adjacent key at frame 1 so we test moveKeys (+1) without clobbering.
        s.execute("animation.puppet.setKey", json!({ "pinId": 2, "frame": 1, "dx": 5.0 })).unwrap();
        let mv1 = s
            .execute("animation.puppet.moveKeys", json!({ "pinId": 2, "frames": [0, 1], "delta": 1, "channel": "dx" }))
            .unwrap();
        assert_eq!(mv1["moved"], 2);
        {
            let pin2 = s.active().unwrap().doc.layer(layer_id).unwrap().anim_puppet.as_deref().unwrap().pin(PuppetPinId(2)).unwrap();
            assert_eq!(pin2.dx.key_at(0), None);
            assert_eq!(pin2.dx.key_at(1).map(|k| k.value), Some(0.0));
            assert_eq!(pin2.dx.key_at(2).map(|k| k.value), Some(5.0));
        }

        // moveKeys via fromFrame/toFrame.
        let mv2 = s
            .execute("animation.puppet.moveKeys", json!({ "pinId": 2, "fromFrame": 2, "toFrame": 3, "channel": "dx" }))
            .unwrap();
        assert_eq!(mv2["moved"], 1);
        {
            let pin2 = s.active().unwrap().doc.layer(layer_id).unwrap().anim_puppet.as_deref().unwrap().pin(PuppetPinId(2)).unwrap();
            assert_eq!(pin2.dx.key_at(2), None);
            assert_eq!(pin2.dx.key_at(3).map(|k| k.value), Some(5.0));
        }

        // setInterp with Bezier overshoot + breakdown; missing frame must NOT create phantom key.
        let interp_res = s
            .execute(
                "animation.puppet.setInterp",
                json!({
                    "pinId": 2,
                    "frames": [1, 99],
                    "channel": "dx",
                    "interp": { "bezier": [0.25, 1.5, 0.75, -0.5] },
                    "breakdown": true
                }),
            )
            .unwrap();
        assert_eq!(interp_res["updated"], 1);
        {
            let pin2 = s.active().unwrap().doc.layer(layer_id).unwrap().anim_puppet.as_deref().unwrap().pin(PuppetPinId(2)).unwrap();
            assert_eq!(pin2.dx.key_at(99), None, "setInterp must not create phantom keys");
            let k = pin2.dx.key_at(1).unwrap();
            assert_eq!(k.interp, CameraInterp::Bezier { cp1: [0.25, 1.5], cp2: [0.75, -0.5] });
            assert!(k.breakdown);
        }
    }

    fn assert_puppet_settings_clear_and_undo(s: &mut Session, layer_id: LayerId) {
        // setSettings updates rig + 0-Undo no-op on repeat.
        let st_res = s
            .execute("animation.puppet.setSettings", json!({ "enabled": false, "mode": "distort", "expansion": -4.0 }))
            .unwrap();
        assert_eq!(st_res["changed"], true);
        assert_eq!(st_res["enabled"], false);
        assert_eq!(st_res["active"], false);
        let past_st = s.active().unwrap().history.past_len();
        let st_noop = s
            .execute("animation.puppet.setSettings", json!({ "enabled": false, "mode": "distort" }))
            .unwrap();
        assert_eq!(st_noop["changed"], false);
        assert_eq!(s.active().unwrap().history.past_len(), past_st);

        // deleteKey removes targeted key.
        let del = s
            .execute("animation.puppet.deleteKey", json!({ "pinId": 2, "frame": 3, "channel": "dx" }))
            .unwrap();
        assert_eq!(del["deleted"], 1);
        assert_eq!(del["hasKeys"], true);

        // clear("keys") keeps pins at rest pose and clears tracks; repeat is 0-Undo no-op.
        let past_ck = s.active().unwrap().history.past_len();
        let ck = s.execute("animation.puppet.clear", json!({ "scope": "keys" })).unwrap();
        assert_eq!(ck["cleared"], true);
        assert_eq!(ck["hasPuppet"], true);
        assert_eq!(s.active().unwrap().history.past_len(), past_ck + 1);
        let ck_noop = s.execute("animation.puppet.clear", json!({ "scope": "keys" })).unwrap();
        assert_eq!(ck_noop["cleared"], false);
        assert_eq!(s.active().unwrap().history.past_len(), past_ck + 1);

        // clear("all") removes anim_puppet in 1 atomic Undo step; undo/redo restores it cleanly.
        let past_ca = s.active().unwrap().history.past_len();
        let ca = s.execute("animation.puppet.clear", json!({ "scope": "all" })).unwrap();
        assert_eq!(ca["cleared"], true);
        assert_eq!(ca["hasPuppet"], false);
        assert_eq!(s.active().unwrap().history.past_len(), past_ca + 1);
        assert!(s.active().unwrap().doc.layer(layer_id).unwrap().anim_puppet.is_none());

        assert!(s.undo());
        assert_eq!(s.active().unwrap().doc.layer(layer_id).unwrap().anim_puppet.as_deref().unwrap().pins.len(), 2);
        assert!(s.redo());
        assert!(s.active().unwrap().doc.layer(layer_id).unwrap().anim_puppet.is_none());
    }

    #[test]
    fn puppet_pins_keys_move_interp_settings_clear_and_atomic_undo() {
        let mut s = new_doc_session(128, 128);
        let layer_id = active_layer_id(&s);
        assert_puppet_pins_and_props(&mut s, layer_id);
        assert_puppet_set_and_get_keys(&mut s);
        assert_puppet_move_and_interp(&mut s, layer_id);
        assert_puppet_settings_clear_and_undo(&mut s, layer_id);
    }

    fn assert_bake_single_frame(s: &mut Session, layer_id: LayerId) {
        let past_before_single = s.active().unwrap().history.past_len();
        let b1 = s
            .execute("animation.puppet.bake", json!({ "layer": layer_id.0, "allFrames": false, "frame": 3 }))
            .unwrap();
        assert_eq!(b1["baked"], true);
        assert_eq!(b1["allFrames"], false);
        assert_eq!(b1["frames"], 1);
        assert_eq!(s.active().unwrap().history.past_len(), past_before_single + 1, "single-frame bake must be 1 Undo step");
        {
            let layer = s.active().unwrap().doc.layer(layer_id).unwrap();
            assert!(layer.anim_puppet.is_none(), "single-frame bake clears anim_puppet");
            assert!((layer.opacity - 0.65).abs() < 1e-4, "bake preserves layer opacity");
            let surf = layer.surface().unwrap();
            assert!(surf.rgba(70, 48)[3] > 0.5 && surf.rgba(70, 48)[0] > 0.5, "deformed tip pixels land at y=48");
            assert!(surf.rgba(70, 32)[3] < 0.2, "rest tip spot vacated after downward bend");
            let mask = layer.mask.as_ref().expect("linked mask preserved");
            assert!(mask.surface.rgba(70, 48)[0] > 0.5, "linked mask warps along with pixels to y=48");
        }
        assert!(s.undo());
        assert_eq!(s.active().unwrap().history.past_len(), past_before_single);
        assert!(s.active().unwrap().doc.layer(layer_id).unwrap().anim_puppet.is_some());
    }

    fn assert_bake_all_frames(s: &mut Session, layer_id: LayerId) {
        let past_before_all = s.active().unwrap().history.past_len();
        let b_all = s
            .execute("animation.puppet.bake", json!({ "layer": layer_id.0, "allFrames": true }))
            .unwrap();
        assert_eq!(b_all["baked"], true);
        assert_eq!(b_all["allFrames"], true);
        assert_eq!(b_all["frames"], 6);
        assert_eq!(b_all["uniqueCels"], 2, "held puppet spans 0..=2 and 3..=5 must deduplicate into 2 unique cels");
        assert_eq!(s.active().unwrap().history.past_len(), past_before_all + 1, "allFrames bake must be 1 Undo step");
        {
            let doc = &s.active().unwrap().doc;
            let layer = doc.layer(layer_id).unwrap();
            assert!(layer.anim_puppet.is_none(), "allFrames bake clears anim_puppet");
            assert!(layer.mask.is_none(), "allFrames bake clears baked linked mask so deformed cels are not clipped");
            assert!((layer.opacity - 0.65).abs() < 1e-4, "allFrames bake preserves layer opacity");
            let v = layer.video.as_ref().expect("allFrames bake writes VideoData");
            assert_eq!(v.len(), 6);
            assert_eq!(v.cel_at(0), v.cel_at(1));
            assert_eq!(v.cel_at(0), v.cel_at(2));
            assert_eq!(v.cel_at(3), v.cel_at(4));
            assert_eq!(v.cel_at(3), v.cel_at(5));
            assert_ne!(v.cel_at(0), v.cel_at(3));
            assert!(v.frame(0).unwrap().rgba(70, 32)[3] > 0.5, "frame 0 stays at rest y=32");
            assert!(v.frame(3).unwrap().rgba(70, 48)[3] > 0.5, "frame 3 deforms tip to y=48");
            let comp_f3 = photocraft_compose::render_at_frame(doc, Rect::from_xywh(0, 0, 96, 64), 3);
            let px = comp_f3.get(70, 48);
            assert!(px[0] > 0.5 && px[3] > 0.3, "composited frame 3 must render visible red pixels at (70, 48), got {px:?}");
        }
        assert!(s.undo());
        assert_eq!(s.active().unwrap().history.past_len(), past_before_all);
        let restored = s.active().unwrap().doc.layer(layer_id).unwrap();
        assert!(restored.anim_puppet.is_some());
        assert!(restored.mask.is_some(), "undo must restore linked mask intact");
    }

    #[test]
    fn puppet_bake_single_frame_and_all_frames_dedups_holds_and_preserves_props() {
        let mut s = new_doc_session(96, 64);
        s.execute("timeline.create", json!({ "duration": 6, "fps": 12.0 })).unwrap();
        let layer_id = active_layer_id(&s);

        // Draw a horizontal bar at x=16..76, y=24..40 with custom opacity and a linked mask covering the bar.
        s.execute("select.rect", json!({ "x": 16, "y": 24, "width": 60, "height": 16 })).unwrap();
        s.execute("edit.fill", json!({ "color": "#ff0000" })).unwrap();
        s.execute("layer.layerMask.revealSelection", json!({})).unwrap();
        s.execute("layer.setProps", json!({ "layer": layer_id.0, "opacity": 0.65 })).unwrap();

        // Add two pins (left anchor + right tip) and bend the tip downward at frame 3..5 (held).
        s.execute("animation.puppet.addPin", json!({ "layer": layer_id.0, "x": 22.0, "y": 32.0 })).unwrap();
        s.execute("animation.puppet.addPin", json!({ "layer": layer_id.0, "x": 70.0, "y": 32.0 })).unwrap();
        s.execute("animation.puppet.setKey", json!({ "layer": layer_id.0, "pinId": 2, "frame": 0, "dy": 0.0, "interp": "hold" })).unwrap();
        s.execute("animation.puppet.setKey", json!({ "layer": layer_id.0, "pinId": 2, "frame": 3, "dy": 16.0, "interp": "hold" })).unwrap();

        assert_bake_single_frame(&mut s, layer_id);
        assert_bake_all_frames(&mut s, layer_id);
    }

    #[test]
    fn puppet_commands_reject_hostile_params_non_surface_and_locked_layers() {
        let mut s = new_doc_session(64, 64);
        let raster_id = active_layer_id(&s);
        let rev_start = s.active().unwrap().revision;

        // Hostile numeric / range / missing / unknown-pin inputs must fail without bumping revision.
        let bad_calls: Vec<(&str, Value)> = vec![
            ("animation.puppet.addPin", json!({ "x": 1_000_000.0, "y": 10.0 })),
            ("animation.puppet.addPin", json!({ "x": "NaN", "y": 10.0 })),
            ("animation.puppet.addPin", json!({ "x": 10.0, "y": 10.0, "expansion": 500.0 })),
            ("animation.puppet.addPin", json!({ "x": 10.0, "y": 10.0, "depth": 50_000 })),
            ("animation.puppet.addPin", json!({ "x": 10.0, "y": 10.0, "mode": "rubber" })),
            ("animation.puppet.addPin", json!({ "x": 10.0, "y": 10.0, "density": "ultra" })),
            ("animation.puppet.addPin", json!({ "x": 10.0, "y": 10.0, "name": "   " })),
            ("animation.puppet.setPinProps", json!({ "pinId": 1, "name": "A" })),
            ("animation.puppet.setKey", json!({ "pinId": 1, "frame": 0, "dx": 5.0 })),
            ("animation.puppet.setKey", json!({ "pinId": 1, "frame": MAX_DURATION + 1, "dx": 5.0 })),
            ("animation.puppet.setKey", json!({ "pinId": 1, "frame": 0, "dx": 5.0, "interp": { "bezier": [1.5, 0.0, 0.5, 1.0] } })),
            ("animation.puppet.setKey", json!({ "pinId": 1, "frame": 0, "dx": 5.0, "interp": { "bezier": [0.2, MAX_BEZIER_Y + 1.0, 0.5, 1.0] } })),
            ("animation.puppet.deleteKey", json!({ "pinId": 42, "frame": 0 })),
            ("animation.puppet.moveKeys", json!({ "fromFrame": 0, "delta": -1 })),
            ("animation.puppet.setInterp", json!({ "frame": 0 })),
            ("animation.puppet.setSettings", json!({})),
            ("animation.puppet.bake", json!({})),
        ];
        for (cmd, params) in bad_calls {
            assert!(s.execute(cmd, params.clone()).is_err(), "{cmd}({params}) should fail");
        }
        assert_eq!(s.active().unwrap().revision, rev_start, "rejected calls must not bump revision");

        // Group layer and Fill layer reject puppet commands without bumping revision.
        let group_res = s.execute("layer.new.group", json!({ "name": "G" })).unwrap();
        let group_id = LayerId(group_res["layer"].as_u64().unwrap());
        let rev_g = s.active().unwrap().revision;
        assert!(s.execute("animation.puppet.addPin", json!({ "layer": group_id.0, "x": 10.0, "y": 10.0 })).is_err());
        assert_eq!(s.active().unwrap().revision, rev_g);

        s.execute("layer.newFillLayer.solidColor", json!({ "color": "#00ff00" })).unwrap();
        let fill_id = active_layer_id(&s);
        let rev_f = s.active().unwrap().revision;
        assert!(s.execute("animation.puppet.addPin", json!({ "layer": fill_id.0, "x": 10.0, "y": 10.0 })).is_err());
        assert_eq!(s.active().unwrap().revision, rev_f);

        // > MAX_PUPPET_PINS rejected.
        s.execute("layer.select", json!({ "layer": raster_id.0 })).unwrap();
        for i in 0..MAX_PUPPET_PINS {
            s.execute("animation.puppet.addPin", json!({ "x": i as f32, "y": 10.0 })).unwrap();
        }
        let rev_max = s.active().unwrap().revision;
        assert!(s.execute("animation.puppet.addPin", json!({ "x": 99.0, "y": 10.0 })).is_err());
        assert_eq!(s.active().unwrap().revision, rev_max);

        // Pixel-locked layer rejects mutating puppet commands while read-only get succeeds.
        s.execute("layer.setProps", json!({ "layer": raster_id.0, "locks": { "pixels": true } })).unwrap();
        let rev_locked = s.active().unwrap().revision;
        assert!(s.execute("animation.puppet.setPinProps", json!({ "layer": raster_id.0, "pinId": 1, "name": "Locked" })).is_err());
        assert!(s.execute("animation.puppet.setKey", json!({ "layer": raster_id.0, "pinId": 1, "frame": 0, "dx": 5.0 })).is_err());
        assert!(s.execute("animation.puppet.setSettings", json!({ "layer": raster_id.0, "enabled": false })).is_err());
        assert!(s.execute("animation.puppet.clear", json!({ "layer": raster_id.0 })).is_err());
        assert!(s.execute("animation.puppet.bake", json!({ "layer": raster_id.0 })).is_err());
        assert_eq!(s.active().unwrap().revision, rev_locked);

        let got = s.execute("animation.puppet.get", json!({ "layer": raster_id.0 })).unwrap();
        assert_eq!(got["hasPuppet"], true);
        assert_eq!(got["pins"].as_array().unwrap().len(), MAX_PUPPET_PINS);
    }

    #[test]
    fn puppet_duplicate_and_translate_keep_pins_independent_and_aligned() {
        let mut s = new_doc_session(96, 96);
        let orig_id = active_layer_id(&s);
        s.execute("select.rect", json!({ "x": 10, "y": 10, "width": 20, "height": 20 })).unwrap();
        s.execute("edit.fill", json!({ "color": "#0088ff" })).unwrap();
        s.execute("select.deselect", json!({})).unwrap();

        s.execute("animation.puppet.addPin", json!({ "layer": orig_id.0, "x": 15.0, "y": 20.0, "name": "A" })).unwrap();
        s.execute("animation.puppet.addPin", json!({ "layer": orig_id.0, "x": 25.0, "y": 20.0, "name": "B" })).unwrap();
        s.execute("animation.puppet.setKey", json!({ "layer": orig_id.0, "pinId": 2, "frame": 0, "dx": 4.0 })).unwrap();

        // Duplicate layer -> pins are independent.
        s.execute("layer.duplicate", json!({ "layer": orig_id.0 })).unwrap();
        let dup_id = active_layer_id(&s);
        assert_ne!(dup_id, orig_id);

        // Mutate duplicate's pin without affecting original.
        s.execute("animation.puppet.setPinProps", json!({ "layer": dup_id.0, "pinId": 1, "src": [1.0, 2.0] })).unwrap();
        let orig_pin1 = s.active().unwrap().doc.layer(orig_id).unwrap().anim_puppet.as_deref().unwrap().pin(PuppetPinId(1)).unwrap().src;
        assert_eq!(orig_pin1, [15.0, 20.0], "duplicate must clone anim_puppet independently");

        // Translate original layer by (+12, -5) -> rest pins shift with the pixels.
        s.execute("layer.translate", json!({ "layer": orig_id.0, "dx": 12, "dy": -5 })).unwrap();
        let orig_rig = s.active().unwrap().doc.layer(orig_id).unwrap().anim_puppet.as_deref().unwrap();
        assert_eq!(orig_rig.pin(PuppetPinId(1)).unwrap().src, [27.0, 15.0]);
        assert_eq!(orig_rig.pin(PuppetPinId(2)).unwrap().src, [37.0, 15.0]);
        // Keyed relative offset dx stays 4.0 so dst shifts accordingly to 41.0.
        assert!((orig_rig.eval_at(0)[1].dst[0] - 41.0).abs() < 1e-4);
    }

    #[test]
    fn puppet_hierarchy_ik_bake_disable_and_graph_edit_keys_atomic_undo() {
        let mut s = new_doc_session(128, 128);
        let lid = active_layer_id(&s);

        // Build 3-pin chain Shoulder(1) -> Elbow(2) -> Hand(3).
        s.execute("animation.puppet.addPin", json!({ "layer": lid.0, "x": 10.0, "y": 50.0, "name": "Shoulder", "fixedRotate": true })).unwrap();
        s.execute("animation.puppet.addPin", json!({ "layer": lid.0, "x": 60.0, "y": 65.0, "name": "Elbow", "parentId": 1, "rigidBone": true })).unwrap();
        s.execute("animation.puppet.addPin", json!({ "layer": lid.0, "x": 110.0, "y": 50.0, "name": "Hand", "parentId": 2, "rigidBone": true })).unwrap();

        // Reject self-parenting and cycle parenting.
        assert!(s.execute("animation.puppet.setPinProps", json!({ "pinId": 1, "parentId": 1 })).is_err());
        assert!(s.execute("animation.puppet.setPinProps", json!({ "pinId": 1, "parentId": 3 })).is_err());
        // Reject IK on non-3-pin chain (Elbow only has 1 ancestor).
        assert!(s.execute("animation.puppet.setPinProps", json!({ "pinId": 2, "ikEnabled": true })).is_err());

        // Enable 2-Bone IK on Hand(3), pull Hand to (80, 80) at F4.
        s.execute("animation.puppet.setPinProps", json!({ "pinId": 3, "ikEnabled": true })).unwrap();
        s.execute("animation.puppet.setKey", json!({ "pinId": 3, "frame": 4, "dx": -30.0, "dy": 30.0 })).unwrap();
        let before_disable = s.active().unwrap().doc.layer(lid).unwrap().anim_puppet.as_deref().unwrap().eval_at(4);

        // Disable IK with bakeFrame: 4 in 1 atomic Undo step; evaluated pose must match with zero pop.
        let past_before_bake = s.active().unwrap().history.past_len();
        s.execute("animation.puppet.setPinProps", json!({ "pinId": 3, "ikEnabled": false, "bakeFrame": 4 })).unwrap();
        assert_eq!(s.active().unwrap().history.past_len(), past_before_bake + 1, "IK bake-disable must be 1 Undo step");
        let after_disable = s.active().unwrap().doc.layer(lid).unwrap().anim_puppet.as_deref().unwrap().eval_at(4);
        for (a, b) in before_disable.iter().zip(&after_disable) {
            assert!((a.dst[0] - b.dst[0]).abs() < 1e-3 && (a.dst[1] - b.dst[1]).abs() < 1e-3, "zero-pop IK bake failed: {:?} vs {:?}", a.dst, b.dst);
        }
        // Undo restores IK enabled cleanly.
        assert!(s.undo());
        assert!(s.active().unwrap().doc.layer(lid).unwrap().anim_puppet.as_deref().unwrap().pin(PuppetPinId(3)).unwrap().ik_enabled);

        // editKeys atomic frame + value + interp edit and 1-step Undo.
        let past_before_edit = s.active().unwrap().history.past_len();
        let ed = s
            .execute(
                "animation.puppet.editKeys",
                json!({
                    "layer": lid.0,
                    "edits": [
                        { "pinId": 3, "channel": "dx", "oldFrame": 4, "newFrame": 8, "value": -12.5, "interp": "easeInOut", "breakdown": true },
                        { "pinId": 3, "channel": "dy", "oldFrame": 4, "newFrame": 8, "value": 15.0 }
                    ]
                }),
            )
            .unwrap();
        assert_eq!(ed["updated"], 2);
        assert_eq!(s.active().unwrap().history.past_len(), past_before_edit + 1);
        {
            let hand = s.active().unwrap().doc.layer(lid).unwrap().anim_puppet.as_deref().unwrap().pin(PuppetPinId(3)).unwrap();
            assert!(hand.dx.key_at(4).is_none());
            let k = hand.dx.key_at(8).expect("moved dx key at F8");
            assert!((k.value - (-12.5)).abs() < 1e-4);
            assert_eq!(k.interp, CameraInterp::EaseInOut);
            assert!(k.breakdown);
            assert!((hand.dy.key_at(8).expect("moved dy key at F8").value - 15.0).abs() < 1e-4);
        }
        assert!(s.undo());
        assert!(s.active().unwrap().doc.layer(lid).unwrap().anim_puppet.as_deref().unwrap().pin(PuppetPinId(3)).unwrap().dx.key_at(4).is_some());

        // setInfinity validation and mutation.
        assert!(s.execute("animation.puppet.setInfinity", json!({ "pinId": 3, "channel": "dx" })).is_err());
        assert!(s.execute("animation.puppet.setInfinity", json!({ "pinId": 3, "channel": "dx", "pre": "bogus" })).is_err());
        assert!(s.execute("animation.puppet.setInfinity", json!({ "pinId": 99, "channel": "dx", "post": "cycle" })).is_err());
        let inf = s
            .execute("animation.puppet.setInfinity", json!({ "pinId": 3, "channel": "dx", "pre": "oscillate", "post": "cycleOffset" }))
            .unwrap();
        assert_eq!(inf["changed"], true);
        let hand = s.active().unwrap().doc.layer(lid).unwrap().anim_puppet.as_deref().unwrap().pin(PuppetPinId(3)).unwrap();
        assert_eq!(hand.dx.pre_infinity, InfinityMode::Oscillate);
        assert_eq!(hand.dx.post_infinity, InfinityMode::CycleOffset);
    }

    #[test]
    fn puppet_delete_key_batch_items_is_single_undo_step() {
        let mut s = new_doc_session(128, 128);
        let lid = active_layer_id(&s);
        s.execute("animation.puppet.addPin", json!({ "x": 20.0, "y": 20.0 })).unwrap();
        s.execute("animation.puppet.addPin", json!({ "x": 80.0, "y": 20.0, "fixedRotate": true })).unwrap();
        s.execute(
            "animation.puppet.setKey",
            json!({ "frame": 0, "pins": [{ "pinId": 1, "dx": 5.0, "dy": 6.0 }, { "pinId": 2, "dx": 10.0, "rotate": 15.0 }] }),
        )
        .unwrap();
        s.execute(
            "animation.puppet.setKey",
            json!({ "frame": 5, "pins": [{ "pinId": 1, "dx": 25.0, "dy": 12.0 }, { "pinId": 2, "dx": 30.0, "rotate": 45.0 }] }),
        )
        .unwrap();

        // Mutual exclusivity & validation errors must fail cleanly without mutating the doc.
        assert!(
            s.execute(
                "animation.puppet.deleteKey",
                json!({ "pinId": 1, "items": [{ "pinId": 1, "channel": "dx", "frames": [0] }] }),
            )
            .is_err()
        );
        assert!(s.execute("animation.puppet.deleteKey", json!({ "items": [] })).is_err());
        assert!(
            s.execute(
                "animation.puppet.deleteKey",
                json!({
                    "items": [
                        { "pinId": 1, "channel": "dx", "frames": [0] },
                        { "pinId": 99, "channel": "dx", "frames": [0] }
                    ]
                }),
            )
            .is_err()
        );
        assert!(
            s.active().unwrap().doc.layer(lid).unwrap().anim_puppet.as_deref().unwrap().pin(PuppetPinId(1)).unwrap().dx.key_at(0).is_some(),
            "failed batch validation must leave all existing keys intact"
        );

        let past_before = s.active().unwrap().history.past_len();
        let res = s
            .execute(
                "animation.puppet.deleteKey",
                json!({
                    "layer": lid.0,
                    "items": [
                        { "pinId": 1, "channel": "dx", "frames": [0, 5] },
                        { "pinId": 2, "channel": "dx", "frames": [5] },
                        { "pinId": 2, "channel": "rotate", "frames": [0] }
                    ]
                }),
            )
            .unwrap();
        assert_eq!(res["deleted"], 4);
        assert_eq!(s.active().unwrap().history.past_len(), past_before + 1, "batch deleteKey must be 1 Undo step");
        {
            let rig = s.active().unwrap().doc.layer(lid).unwrap().anim_puppet.as_deref().unwrap();
            let p1 = rig.pin(PuppetPinId(1)).unwrap();
            let p2 = rig.pin(PuppetPinId(2)).unwrap();
            assert!(p1.dx.is_empty());
            assert_eq!(p1.dy.len(), 2);
            assert!(p2.dx.key_at(0).is_some() && p2.dx.key_at(5).is_none());
            assert!(p2.rotate.key_at(0).is_none() && p2.rotate.key_at(5).is_some());
        }

        // Single Undo restores all 4 deleted keys across both pins and all 3 channels.
        assert!(s.undo());
        {
            let rig = s.active().unwrap().doc.layer(lid).unwrap().anim_puppet.as_deref().unwrap();
            let p1 = rig.pin(PuppetPinId(1)).unwrap();
            let p2 = rig.pin(PuppetPinId(2)).unwrap();
            assert_eq!(p1.dx.len(), 2);
            assert_eq!(p1.dy.len(), 2);
            assert_eq!(p2.dx.len(), 2);
            assert_eq!(p2.dy.len(), 2);
            assert_eq!(p2.rotate.len(), 2);
        }
    }

    #[test]
    fn puppet_autochain_rest_pose_keep_angle_and_continuous_stiffness_compat() {
        use photocraft_doc::puppet::PuppetPinTrack;

        let mut s = new_doc_session(128, 128);
        let lid = active_layer_id(&s);

        // 1) Auto-Chain addPin with parentId automatically enables fixed_rotate on parent in same Undo step.
        s.execute("animation.puppet.addPin", json!({ "x": 20.0, "y": 40.0, "name": "Root" })).unwrap();
        assert!(
            !s.active().unwrap().doc.layer(lid).unwrap().anim_puppet.as_deref().unwrap().pin(PuppetPinId(1)).unwrap().fixed_rotate
        );
        let past_chain = s.active().unwrap().history.past_len();
        s.execute("animation.puppet.addPin", json!({ "x": 60.0, "y": 40.0, "name": "Mid", "parentId": 1 })).unwrap();
        assert_eq!(s.active().unwrap().history.past_len(), past_chain + 1);
        assert!(
            s.active().unwrap().doc.layer(lid).unwrap().anim_puppet.as_deref().unwrap().pin(PuppetPinId(1)).unwrap().fixed_rotate,
            "Auto-Chain addPin with parentId must set fixed_rotate = true on parent"
        );

        // 2) Parenting via setPinProps also enables fixed_rotate on parent in same Undo step.
        s.execute("animation.puppet.addPin", json!({ "x": 100.0, "y": 40.0, "name": "Tip" })).unwrap();
        assert!(
            !s.active().unwrap().doc.layer(lid).unwrap().anim_puppet.as_deref().unwrap().pin(PuppetPinId(2)).unwrap().fixed_rotate
        );
        let past_parent = s.active().unwrap().history.past_len();
        s.execute("animation.puppet.setPinProps", json!({ "pinId": 3, "parentId": 2, "stiffness": 0.65 })).unwrap();
        assert_eq!(s.active().unwrap().history.past_len(), past_parent + 1);
        {
            let rig = s.active().unwrap().doc.layer(lid).unwrap().anim_puppet.as_deref().unwrap();
            assert!(rig.pin(PuppetPinId(2)).unwrap().fixed_rotate, "parenting via setPinProps must set fixed_rotate = true on parent");
            assert!((rig.pin(PuppetPinId(3)).unwrap().stiffness - 0.65).abs() < 1e-4);
        }

        // Legacy boolean "stiff": true/false accepted in setPinProps AND in serde JSON deserialization.
        s.execute("animation.puppet.setPinProps", json!({ "pinId": 3, "stiff": true })).unwrap();
        assert!(
            (s.active().unwrap().doc.layer(lid).unwrap().anim_puppet.as_deref().unwrap().pin(PuppetPinId(3)).unwrap().stiffness - 1.0).abs()
                < 1e-4
        );
        s.execute("animation.puppet.setPinProps", json!({ "pinId": 3, "stiff": false })).unwrap();
        assert!(
            s.active().unwrap().doc.layer(lid).unwrap().anim_puppet.as_deref().unwrap().pin(PuppetPinId(3)).unwrap().stiffness.abs() < 1e-4
        );

        let legacy_true: PuppetPinTrack =
            serde_json::from_str(r#"{"id":1,"name":"A","src":[10.0,20.0],"stiff":true}"#).expect("legacy stiff:true");
        assert!((legacy_true.stiffness - 1.0).abs() < 1e-6);
        let legacy_false: PuppetPinTrack =
            serde_json::from_str(r#"{"id":2,"name":"B","src":[10.0,20.0],"stiff":false}"#).expect("legacy stiff:false");
        assert!(legacy_false.stiffness.abs() < 1e-6);
        let cont_json = serde_json::to_string(&PuppetPinTrack { stiffness: 0.42, ..legacy_true }).unwrap();
        let cont_back: PuppetPinTrack = serde_json::from_str(&cont_json).unwrap();
        assert!((cont_back.stiffness - 0.42).abs() < 1e-5);
    }
}
