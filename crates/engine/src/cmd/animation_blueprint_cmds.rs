//! 100% offline AI Motion Blueprint builder (`animation.blueprint.build`, `I.1`):
//! turns structured JSON (`rigKeyPoses` with automatic Linear/EaseInOut/Hold in-betweening,
//! procedural `shapes`, `motionArcs`, `markers`, and `cameraKeys`) into a ready animation guide
//! layer + Timeline setup in a single `Undo` step without modifying `.pcraft`.

use std::collections::{BTreeMap, HashMap};

use photocraft_doc::camera::{
    CameraInterp, CameraKey, MAX_CAMERA_OFFSET, MAX_CAMERA_ROTATION, MAX_CAMERA_ZOOM, MIN_CAMERA_ZOOM,
};
use photocraft_doc::{Cel, CelKind, Document, LabelColor, Layer, Marker, MarkerKind, Timeline, VideoData};
use photocraft_geom::Rect;
use photocraft_raster::{Surface, from_rgba};
use serde_json::{Value, json};

use crate::commands::{CommandSpec, parse_hex};
use crate::{EngineError, Result, Session};

const MAX_BLUEPRINT_DURATION: usize = 2_000;
const MAX_SHAPES_PER_FRAME: usize = 512;
const MAX_RIG_POSES: usize = 256;
const MAX_JOINTS: usize = 64;
const MAX_BONES: usize = 128;
const MAX_POLY_POINTS: usize = 256;
const MAX_MARKERS: usize = 256;
const MAX_CAMERA_KEYS: usize = 256;
const MAX_ARCS: usize = 64;
const MAX_COORD: f64 = 16_384.0;
const MAX_THICKNESS: f32 = 256.0;

/// Human + LLM schema prompt copied by the `Copy Format Guide` button in the Blueprint dialog.
pub const BLUEPRINT_FORMAT_GUIDE: &str = r##"Generate a PhotoCraft AI Motion Blueprint JSON object ONLY (no markdown prose):
{
  "fps": 12,
  "duration": 12,
  "normalized": true,
  "rigKeyPoses": [
    {
      "frame": 0,
      "interp": "easeInOut",
      "color": "#2563eb",
      "head": { "center": [0.35, 0.34], "radius": 0.06 },
      "joints": { "neck": [0.35, 0.42], "hip": [0.35, 0.60], "lFoot": [0.30, 0.80], "rFoot": [0.40, 0.78] },
      "bones": [["neck", "hip"], ["hip", "lFoot"], ["hip", "rFoot"]]
    }
  ],
  "frames": [
    {
      "frame": 4,
      "kind": "breakdown",
      "shapes": [
        { "type": "smear_wedge", "p0": [0.45, 0.30], "p1": [0.58, 0.25], "p2": [0.56, 0.38], "color": "#f97316" }
      ]
    }
  ],
  "motionArcs": [{ "points": [[0.2, 0.7], [0.5, 0.3], [0.8, 0.7]], "color": "#22c55e" }],
  "markers": [{ "frame": 0, "label": "Contact", "kind": "beat" }],
  "cameraKeys": [{ "frame": 0, "x": 0, "y": 0, "zoom": 1.0, "rotation": 0, "interp": "easeInOut" }]
}
Notes: Set "normalized": true so [0..1] maps cleanly to canvas width/height. Use "interp": "linear"|"easeInOut"|"hold"."##;

/// Built-in runnable sample loaded by `Load Sample` in the UI.
pub const SAMPLE_WALK_BLUEPRINT: &str = r##"{
  "fps": 12,
  "duration": 12,
  "normalized": true,
  "rigKeyPoses": [
    {
      "frame": 0,
      "interp": "easeInOut",
      "color": "#2563eb",
      "head": { "center": [0.22, 0.34], "radius": 0.055 },
      "joints": {
        "neck": [0.22, 0.41],
        "hip": [0.22, 0.58],
        "lHand": [0.14, 0.54],
        "rHand": [0.30, 0.50],
        "lFoot": [0.15, 0.78],
        "rFoot": [0.29, 0.76]
      },
      "bones": [["neck", "hip"], ["neck", "lHand"], ["neck", "rHand"], ["hip", "lFoot"], ["hip", "rFoot"]]
    },
    {
      "frame": 5,
      "interp": "easeInOut",
      "color": "#2563eb",
      "head": { "center": [0.50, 0.26], "radius": 0.055 },
      "joints": {
        "neck": [0.50, 0.33],
        "hip": [0.50, 0.50],
        "lHand": [0.60, 0.44],
        "rHand": [0.40, 0.46],
        "lFoot": [0.46, 0.72],
        "rFoot": [0.56, 0.66]
      },
      "bones": [["neck", "hip"], ["neck", "lHand"], ["neck", "rHand"], ["hip", "lFoot"], ["hip", "rFoot"]]
    },
    {
      "frame": 11,
      "interp": "hold",
      "color": "#2563eb",
      "head": { "center": [0.78, 0.34], "radius": 0.055 },
      "joints": {
        "neck": [0.78, 0.41],
        "hip": [0.78, 0.58],
        "lHand": [0.70, 0.50],
        "rHand": [0.86, 0.54],
        "lFoot": [0.71, 0.76],
        "rFoot": [0.85, 0.78]
      },
      "bones": [["neck", "hip"], ["neck", "lHand"], ["neck", "rHand"], ["hip", "lFoot"], ["hip", "rFoot"]]
    }
  ],
  "frames": [
    {
      "frame": 5,
      "kind": "breakdown",
      "shapes": [
        { "type": "smear_wedge", "p0": [0.36, 0.28], "p1": [0.48, 0.23], "p2": [0.47, 0.31], "color": "#f97316" }
      ]
    }
  ],
  "motionArcs": [
    { "points": [[0.22, 0.34], [0.50, 0.22], [0.78, 0.34]], "color": "#22c55e" }
  ],
  "markers": [
    { "frame": 0, "label": "Start Key", "kind": "beat" },
    { "frame": 5, "label": "Apex", "kind": "breakdown" }
  ],
  "cameraKeys": [
    { "frame": 0, "x": 0, "y": 0, "zoom": 1.0, "rotation": 0, "interp": "easeInOut" },
    { "frame": 11, "x": 18, "y": -6, "zoom": 1.12, "rotation": 0, "interp": "linear" }
  ]
}"##;

const CMD: &str = "animation.blueprint.build";

fn bad(msg: impl Into<String>) -> EngineError {
    EngineError::BadParams { cmd: CMD.into(), msg: msg.into() }
}

fn has_doc(s: &Session) -> std::result::Result<(), String> {
    s.active().map(|_| ()).ok_or_else(|| "no document".into())
}

#[derive(Clone, Copy)]
enum InterpCurve {
    Linear,
    EaseInOut,
    Hold,
}

struct RigHead {
    center: [f32; 2],
    radius: f32,
}

struct RigPose {
    frame: usize,
    interp: InterpCurve,
    color: [f32; 4],
    head: Option<RigHead>,
    joints: HashMap<String, [f32; 2]>,
    bones: Vec<(String, String)>,
}

enum BpShape {
    Line { a: [f32; 2], b: [f32; 2], width: f32, color: [f32; 4] },
    Circle { center: [f32; 2], radius: f32, filled: bool, color: [f32; 4] },
    Poly { points: Vec<[f32; 2]>, closed: bool, width: f32, color: [f32; 4] },
    SmearWedge { p0: [f32; 2], p1: [f32; 2], p2: [f32; 2], color: [f32; 4] },
}

struct BpFrame {
    frame: usize,
    hold: usize,
    kind: CelKind,
    shapes: Vec<BpShape>,
}

type MotionArc = (Vec<[f32; 2]>, [f32; 4]);

struct ParsedBlueprint {
    fps: Option<f32>,
    duration: usize,
    rig_poses: Vec<RigPose>,
    frames: Vec<BpFrame>,
    arcs: Vec<MotionArc>,
    markers: Vec<Marker>,
    camera_keys: Vec<CameraKey>,
}

fn parse_coord_pair(v: &Value, normalized: bool, doc_w: f64, doc_h: f64, ctx: &str) -> Result<[f32; 2]> {
    let arr = v.as_array().filter(|a| a.len() == 2).ok_or_else(|| bad(format!("{ctx} must be [x, y]")))?;
    let x = arr[0].as_f64().filter(|n| n.is_finite() && (-MAX_COORD..=MAX_COORD).contains(n)).ok_or_else(|| bad(format!("{ctx}[0] out of range")))?;
    let y = arr[1].as_f64().filter(|n| n.is_finite() && (-MAX_COORD..=MAX_COORD).contains(n)).ok_or_else(|| bad(format!("{ctx}[1] out of range")))?;
    if normalized {
        Ok([(x * doc_w) as f32, (y * doc_h) as f32])
    } else {
        Ok([x as f32, y as f32])
    }
}

fn parse_radius(v: &Value, normalized: bool, doc_min: f64, ctx: &str) -> Result<f32> {
    let r = v.as_f64().filter(|n| n.is_finite() && *n > 0.0 && *n <= 4096.0).ok_or_else(|| bad(format!("{ctx} must be > 0")))?;
    let px = if normalized && r <= 2.0 { r * doc_min } else { r };
    Ok((px as f32).clamp(1.0, 4096.0))
}

fn parse_rgba(v: Option<&Value>, default_hex: &str) -> Result<[f32; 4]> {
    let Some(val) = v.filter(|x| !x.is_null()) else {
        return Ok(parse_hex(default_hex).unwrap_or([0.15, 0.39, 0.92, 1.0]));
    };
    let s = val.as_str().ok_or_else(|| bad("`color` must be a hex string like `#2563eb`"))?;
    parse_hex(s).ok_or_else(|| bad(format!("invalid hex color `{s}`")))
}

fn parse_interp(v: Option<&Value>) -> Result<InterpCurve> {
    match v.and_then(Value::as_str) {
        None | Some("linear") => Ok(InterpCurve::Linear),
        Some("easeInOut") | Some("ease_in_out") => Ok(InterpCurve::EaseInOut),
        Some("hold") => Ok(InterpCurve::Hold),
        Some(other) => Err(bad(format!("unknown `interp` `{other}`"))),
    }
}

fn parse_cel_kind(v: Option<&Value>) -> Result<CelKind> {
    match v.and_then(Value::as_str) {
        None | Some("key") => Ok(CelKind::Key),
        Some("breakdown") => Ok(CelKind::Breakdown),
        Some("inBetween") | Some("in_between") => Ok(CelKind::InBetween),
        Some(other) => Err(bad(format!("unknown frame `kind` `{other}`"))),
    }
}

fn parse_rig_poses(root: &Value, dur: usize, norm: bool, doc_w: f64, doc_h: f64) -> Result<Vec<RigPose>> {
    let Some(arr) = root.get("rigKeyPoses").and_then(Value::as_array) else {
        return Ok(Vec::new());
    };
    if arr.len() > MAX_RIG_POSES {
        return Err(bad(format!("`rigKeyPoses` exceeds {MAX_RIG_POSES} poses")));
    }
    let doc_min = doc_w.min(doc_h);
    let mut poses = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let frame_u = item.get("frame").and_then(Value::as_u64).ok_or_else(|| bad(format!("rigKeyPoses[{idx}].frame required")))?;
        let frame = usize::try_from(frame_u).ok().filter(|f| *f < dur).ok_or_else(|| bad(format!("rigKeyPoses[{idx}].frame out of duration")))?;
        let interp = parse_interp(item.get("interp"))?;
        let color = parse_rgba(item.get("color"), "#2563eb")?;
        let joints_obj = item.get("joints").and_then(Value::as_object).ok_or_else(|| bad(format!("rigKeyPoses[{idx}].joints must be an object")))?;
        if joints_obj.len() > MAX_JOINTS {
            return Err(bad(format!("rigKeyPoses[{idx}].joints exceeds {MAX_JOINTS}")));
        }
        let mut joints = HashMap::with_capacity(joints_obj.len());
        for (name, coord) in joints_obj {
            joints.insert(name.clone(), parse_coord_pair(coord, norm, doc_w, doc_h, &format!("joint `{name}`"))?);
        }
        let mut bones = Vec::new();
        if let Some(bone_arr) = item.get("bones").and_then(Value::as_array) {
            if bone_arr.len() > MAX_BONES {
                return Err(bad(format!("rigKeyPoses[{idx}].bones exceeds {MAX_BONES}")));
            }
            for b in bone_arr {
                let pair = b.as_array().filter(|a| a.len() == 2).ok_or_else(|| bad("each bone must be [jointA, jointB]"))?;
                let a = pair[0].as_str().ok_or_else(|| bad("bone endpoint must be string"))?.to_string();
                let c = pair[1].as_str().ok_or_else(|| bad("bone endpoint must be string"))?.to_string();
                bones.push((a, c));
            }
        }
        let head = if let Some(h) = item.get("head").filter(|v| !v.is_null()) {
            let center = parse_coord_pair(h.get("center").ok_or_else(|| bad("head.center required"))?, norm, doc_w, doc_h, "head.center")?;
            let radius = parse_radius(h.get("radius").ok_or_else(|| bad("head.radius required"))?, norm, doc_min, "head.radius")?;
            Some(RigHead { center, radius })
        } else {
            None
        };
        poses.push(RigPose { frame, interp, color, head, joints, bones });
    }
    poses.sort_by_key(|p| p.frame);
    Ok(poses)
}

fn parse_shape(v: &Value, norm: bool, doc_w: f64, doc_h: f64) -> Result<BpShape> {
    let kind = v.get("type").and_then(Value::as_str).ok_or_else(|| bad("shape missing `type`"))?;
    let color = parse_rgba(v.get("color"), "#f97316")?;
    let doc_min = doc_w.min(doc_h);
    let width = v
        .get("width")
        .and_then(Value::as_f64)
        .filter(|w| w.is_finite() && *w > 0.0 && *w <= f64::from(MAX_THICKNESS))
        .map_or(2.0, |w| w as f32);
    match kind {
        "line" => Ok(BpShape::Line {
            a: parse_coord_pair(v.get("a").or_else(|| v.get("p0")).ok_or_else(|| bad("line needs `a`/`p0`"))?, norm, doc_w, doc_h, "line.a")?,
            b: parse_coord_pair(v.get("b").or_else(|| v.get("p1")).ok_or_else(|| bad("line needs `b`/`p1`"))?, norm, doc_w, doc_h, "line.b")?,
            width,
            color,
        }),
        "circle" => Ok(BpShape::Circle {
            center: parse_coord_pair(v.get("center").ok_or_else(|| bad("circle needs `center`"))?, norm, doc_w, doc_h, "circle.center")?,
            radius: parse_radius(v.get("radius").ok_or_else(|| bad("circle needs `radius`"))?, norm, doc_min, "circle.radius")?,
            filled: v.get("filled").and_then(Value::as_bool).unwrap_or(false),
            color,
        }),
        "poly" => {
            let pts_raw = v.get("points").and_then(Value::as_array).ok_or_else(|| bad("poly needs `points`"))?;
            if !(2..=MAX_POLY_POINTS).contains(&pts_raw.len()) {
                return Err(bad(format!("poly points must be 2..={MAX_POLY_POINTS}")));
            }
            let mut points = Vec::with_capacity(pts_raw.len());
            for p in pts_raw {
                points.push(parse_coord_pair(p, norm, doc_w, doc_h, "poly.point")?);
            }
            let closed = v.get("closed").and_then(Value::as_bool).unwrap_or(false);
            Ok(BpShape::Poly { points, closed, width, color })
        }
        "smear_wedge" => Ok(BpShape::SmearWedge {
            p0: parse_coord_pair(v.get("p0").ok_or_else(|| bad("smear_wedge needs `p0`"))?, norm, doc_w, doc_h, "smear.p0")?,
            p1: parse_coord_pair(v.get("p1").ok_or_else(|| bad("smear_wedge needs `p1`"))?, norm, doc_w, doc_h, "smear.p1")?,
            p2: parse_coord_pair(v.get("p2").ok_or_else(|| bad("smear_wedge needs `p2`"))?, norm, doc_w, doc_h, "smear.p2")?,
            color,
        }),
        _ => Err(bad(format!("unknown blueprint shape type `{kind}`"))),
    }
}

fn parse_frames(root: &Value, dur: usize, norm: bool, doc_w: f64, doc_h: f64) -> Result<Vec<BpFrame>> {
    let Some(arr) = root.get("frames").and_then(Value::as_array) else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let frame_u = item.get("frame").and_then(Value::as_u64).ok_or_else(|| bad(format!("frames[{idx}].frame required")))?;
        let frame = usize::try_from(frame_u).ok().filter(|f| *f < dur).ok_or_else(|| bad(format!("frames[{idx}].frame out of duration")))?;
        let hold = item.get("hold").and_then(Value::as_u64).and_then(|h| usize::try_from(h).ok()).unwrap_or(1).clamp(1, dur);
        let kind = parse_cel_kind(item.get("kind"))?;
        let mut shapes = Vec::new();
        if let Some(sh_arr) = item.get("shapes").and_then(Value::as_array) {
            if sh_arr.len() > MAX_SHAPES_PER_FRAME {
                return Err(bad(format!("frames[{idx}].shapes exceeds {MAX_SHAPES_PER_FRAME}")));
            }
            for s in sh_arr {
                shapes.push(parse_shape(s, norm, doc_w, doc_h)?);
            }
        }
        out.push(BpFrame { frame, hold, kind, shapes });
    }
    Ok(out)
}

fn parse_arcs(root: &Value, norm: bool, doc_w: f64, doc_h: f64) -> Result<Vec<MotionArc>> {
    let Some(arr) = root.get("motionArcs").and_then(Value::as_array) else {
        return Ok(Vec::new());
    };
    if arr.len() > MAX_ARCS {
        return Err(bad(format!("`motionArcs` exceeds {MAX_ARCS}")));
    }
    let mut arcs = Vec::with_capacity(arr.len());
    for item in arr {
        let pts_raw = item.get("points").and_then(Value::as_array).ok_or_else(|| bad("motionArc needs `points`"))?;
        if !(2..=MAX_POLY_POINTS).contains(&pts_raw.len()) {
            return Err(bad(format!("motionArc points must be 2..={MAX_POLY_POINTS}")));
        }
        let mut pts = Vec::with_capacity(pts_raw.len());
        for p in pts_raw {
            pts.push(parse_coord_pair(p, norm, doc_w, doc_h, "arc.point")?);
        }
        let col = parse_rgba(item.get("color"), "#22c55e")?;
        arcs.push((pts, col));
    }
    Ok(arcs)
}

fn parse_markers(root: &Value, dur: usize) -> Result<Vec<Marker>> {
    let Some(arr) = root.get("markers").and_then(Value::as_array) else {
        return Ok(Vec::new());
    };
    if arr.len() > MAX_MARKERS {
        return Err(bad(format!("`markers` exceeds {MAX_MARKERS}")));
    }
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let f = item.get("frame").and_then(Value::as_u64).ok_or_else(|| bad("marker.frame required"))?;
        let frame = u32::try_from(f).ok().filter(|n| (*n as usize) < dur).ok_or_else(|| bad("marker.frame out of duration"))?;
        let label = item.get("label").and_then(Value::as_str).unwrap_or("Beat").chars().take(64).collect();
        let kind = match item.get("kind").and_then(Value::as_str) {
            Some("beat") => MarkerKind::Beat,
            Some("cut") => MarkerKind::Cut,
            Some("custom") | Some("breakdown") => MarkerKind::Custom,
            _ => MarkerKind::Note,
        };
        out.push(Marker { frame, label, color: LabelColor::Blue, kind });
    }
    Ok(out)
}

fn parse_camera_keys(root: &Value, dur: usize) -> Result<Vec<CameraKey>> {
    let Some(arr) = root.get("cameraKeys").and_then(Value::as_array) else {
        return Ok(Vec::new());
    };
    if arr.len() > MAX_CAMERA_KEYS {
        return Err(bad(format!("`cameraKeys` exceeds {MAX_CAMERA_KEYS}")));
    }
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let f = item.get("frame").and_then(Value::as_u64).ok_or_else(|| bad("cameraKey.frame required"))?;
        let frame = u32::try_from(f).ok().filter(|n| (*n as usize) < dur).ok_or_else(|| bad("cameraKey.frame out of duration"))?;
        let x = item.get("x").and_then(Value::as_f64).filter(|n| n.is_finite()).unwrap_or(0.0) as f32;
        let y = item.get("y").and_then(Value::as_f64).filter(|n| n.is_finite()).unwrap_or(0.0) as f32;
        let zoom = item.get("zoom").and_then(Value::as_f64).filter(|n| n.is_finite()).unwrap_or(1.0) as f32;
        let rot = item.get("rotation").and_then(Value::as_f64).filter(|n| n.is_finite()).unwrap_or(0.0) as f32;
        let interp = match item.get("interp").and_then(Value::as_str) {
            Some("hold") => CameraInterp::Hold,
            Some("easeInOut") | Some("ease_in_out") => CameraInterp::EaseInOut,
            _ => CameraInterp::Linear,
        };
        out.push(CameraKey {
            frame,
            x: x.clamp(-MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET),
            y: y.clamp(-MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET),
            zoom: zoom.clamp(MIN_CAMERA_ZOOM, MAX_CAMERA_ZOOM),
            rotation: rot.clamp(-MAX_CAMERA_ROTATION, MAX_CAMERA_ROTATION),
            interp,
            ..Default::default()
        });
    }
    Ok(out)
}

fn parse_blueprint(p: &Value, doc: &Document) -> Result<ParsedBlueprint> {
    let json_val = p.get("json").ok_or_else(|| bad("missing `json` parameter"))?;
    let owned: Value;
    let root = match json_val {
        Value::String(s) => {
            if s.trim().is_empty() {
                return Err(bad("`json` string is empty"));
            }
            owned = serde_json::from_str(s).map_err(|e| bad(format!("invalid blueprint JSON: {e}")))?;
            &owned
        }
        Value::Object(_) => json_val,
        _ => return Err(bad("`json` must be a JSON string or object")),
    };
    if !root.is_object() {
        return Err(bad("blueprint JSON root must be an object"));
    }

    let fps = match root.get("fps").filter(|v| !v.is_null()) {
        Some(v) => Some(
            v.as_f64()
                .filter(|n| n.is_finite() && (1.0..=1000.0).contains(n))
                .map(|n| n as f32)
                .ok_or_else(|| bad("`fps` must be in 1..=1000"))?,
        ),
        None => None,
    };
    let doc_dur = doc.timeline.as_ref().map_or(1, |tl| tl.duration);
    let duration = match root.get("duration").filter(|v| !v.is_null()) {
        Some(v) => v
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .filter(|n| (1..=MAX_BLUEPRINT_DURATION).contains(n))
            .ok_or_else(|| bad(format!("`duration` must be 1..={MAX_BLUEPRINT_DURATION}")))?,
        None => doc_dur.clamp(1, MAX_BLUEPRINT_DURATION),
    };
    let norm = root.get("normalized").and_then(Value::as_bool).unwrap_or(false);
    let doc_w = f64::from(doc.size.width.max(1));
    let doc_h = f64::from(doc.size.height.max(1));

    let rig_poses = parse_rig_poses(root, duration, norm, doc_w, doc_h)?;
    let frames = parse_frames(root, duration, norm, doc_w, doc_h)?;
    let arcs = parse_arcs(root, norm, doc_w, doc_h)?;
    let markers = parse_markers(root, duration)?;
    let camera_keys = parse_camera_keys(root, duration)?;

    if rig_poses.is_empty() && frames.is_empty() && arcs.is_empty() && markers.is_empty() && camera_keys.is_empty() {
        return Err(bad("blueprint contains no poses, frames, arcs, markers, or cameraKeys"));
    }
    Ok(ParsedBlueprint { fps, duration, rig_poses, frames, arcs, markers, camera_keys })
}

fn draw_dot(surf: &mut Surface, bounds: Rect, cx: f32, cy: f32, radius: f32, encoded: &[f32]) {
    let r = radius.clamp(0.5, 64.0).ceil() as i32;
    let r2 = radius * radius;
    let x0 = ((cx.floor() as i32) - r).max(bounds.x0);
    let x1 = ((cx.ceil() as i32) + r).min(bounds.x1 - 1);
    let y0 = ((cy.floor() as i32) - r).max(bounds.y0);
    let y1 = ((cy.ceil() as i32) + r).min(bounds.y1 - 1);
    for y in y0..=y1 {
        for x in x0..=x1 {
            let dx = x as f32 + 0.5 - cx;
            let dy = y as f32 + 0.5 - cy;
            if dx * dx + dy * dy <= r2 {
                surf.write_pixel(x, y, encoded);
            }
        }
    }
}

fn draw_line(surf: &mut Surface, bounds: Rect, a: [f32; 2], b: [f32; 2], width: f32, rgba: [f32; 4]) {
    let encoded = from_rgba(&surf.format(), rgba);
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let steps = dx.hypot(dy).ceil().clamp(1.0, 8192.0) as usize;
    let r = (width * 0.5).max(0.75);
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        draw_dot(surf, bounds, a[0] + dx * t, a[1] + dy * t, r, &encoded);
    }
}

fn draw_circle_outline(surf: &mut Surface, bounds: Rect, center: [f32; 2], radius: f32, filled: bool, rgba: [f32; 4]) {
    let encoded = from_rgba(&surf.format(), rgba);
    if filled {
        draw_dot(surf, bounds, center[0], center[1], radius, &encoded);
        return;
    }
    let steps = (std::f32::consts::TAU * radius).ceil().clamp(12.0, 512.0) as usize;
    let mut prev = [center[0] + radius, center[1]];
    for i in 1..=steps {
        let ang = std::f32::consts::TAU * (i as f32 / steps as f32);
        let cur = [center[0] + radius * ang.cos(), center[1] + radius * ang.sin()];
        draw_line(surf, bounds, prev, cur, 2.0, rgba);
        prev = cur;
    }
}

fn fill_triangle(surf: &mut Surface, bounds: Rect, p0: [f32; 2], p1: [f32; 2], p2: [f32; 2], rgba: [f32; 4]) {
    let encoded = from_rgba(&surf.format(), rgba);
    let min_x = (p0[0].min(p1[0]).min(p2[0]).floor() as i32).max(bounds.x0);
    let max_x = (p0[0].max(p1[0]).max(p2[0]).ceil() as i32).min(bounds.x1 - 1);
    let min_y = (p0[1].min(p1[1]).min(p2[1]).floor() as i32).max(bounds.y0);
    let max_y = (p0[1].max(p1[1]).max(p2[1]).ceil() as i32).min(bounds.y1 - 1);
    let edge = |a: [f32; 2], b: [f32; 2], c: [f32; 2]| (c[0] - a[0]) * (b[1] - a[1]) - (c[1] - a[1]) * (b[0] - a[0]);
    for y in min_y..=max_y {
        for x in min_x..=max_x {
            let p = [x as f32 + 0.5, y as f32 + 0.5];
            let w0 = edge(p1, p2, p);
            let w1 = edge(p2, p0, p);
            let w2 = edge(p0, p1, p);
            if (w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0) || (w0 <= 0.0 && w1 <= 0.0 && w2 <= 0.0) {
                surf.write_pixel(x, y, &encoded);
            }
        }
    }
}

fn render_shape(surf: &mut Surface, bounds: Rect, shape: &BpShape) {
    match shape {
        BpShape::Line { a, b, width, color } => draw_line(surf, bounds, *a, *b, *width, *color),
        BpShape::Circle { center, radius, filled, color } => draw_circle_outline(surf, bounds, *center, *radius, *filled, *color),
        BpShape::Poly { points, closed, width, color } => {
            for w in points.windows(2) {
                draw_line(surf, bounds, w[0], w[1], *width, *color);
            }
            if *closed
                && let (Some(&first), Some(&last)) = (points.first(), points.last())
            {
                draw_line(surf, bounds, last, first, *width, *color);
            }
        }
        BpShape::SmearWedge { p0, p1, p2, color } => fill_triangle(surf, bounds, *p0, *p1, *p2, *color),
    }
}

fn lerp2(a: [f32; 2], b: [f32; 2], t: f32) -> [f32; 2] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
}

fn curve_u(curve: InterpCurve, raw: f32) -> f32 {
    let t = raw.clamp(0.0, 1.0);
    match curve {
        InterpCurve::Linear => t,
        InterpCurve::EaseInOut => t * t * (3.0 - 2.0 * t),
        InterpCurve::Hold => 0.0,
    }
}

fn interpolate_and_draw_rig(
    video: &mut VideoData,
    bounds: Rect,
    fmt: photocraft_color::PixelFormat,
    poses: &[RigPose],
    drawn_frames: &mut BTreeMap<usize, Surface>,
) {
    for (idx, a) in poses.iter().enumerate() {
        let next = poses.get(idx + 1);
        let end_frame = next.map_or(a.frame, |b| b.frame);
        let span = end_frame.saturating_sub(a.frame);
        for f in a.frame..=end_frame {
            if f > a.frame && next.is_some_and(|b| f == b.frame) {
                continue;
            }
            let raw = if span == 0 { 0.0 } else { (f - a.frame) as f32 / span as f32 };
            let u = curve_u(a.interp, raw);
            let mut joints = HashMap::with_capacity(a.joints.len());
            for (name, &pa) in &a.joints {
                let pos = next.and_then(|b| b.joints.get(name)).map_or(pa, |&pb| lerp2(pa, pb, u));
                joints.insert(name.as_str(), pos);
            }
            let surf = drawn_frames.entry(f).or_insert_with(|| Surface::new(fmt));
            let joint_enc = from_rgba(&surf.format(), a.color);
            for (ja, jb) in &a.bones {
                if let (Some(&pa), Some(&pb)) = (joints.get(ja.as_str()), joints.get(jb.as_str())) {
                    draw_line(surf, bounds, pa, pb, 2.5, a.color);
                }
            }
            for &pos in joints.values() {
                draw_dot(surf, bounds, pos[0], pos[1], 3.0, &joint_enc);
            }
            if let Some(ha) = &a.head {
                let (hc, hr) = match next.and_then(|b| b.head.as_ref()) {
                    Some(hb) => (lerp2(ha.center, hb.center, u), ha.radius + (hb.radius - ha.radius) * u),
                    None => (ha.center, ha.radius),
                };
                draw_circle_outline(surf, bounds, hc, hr, false, a.color);
            }
            if f == a.frame
                && let Some(cid) = video.cel_at(f)
                && !cid.is_empty()
                && let Some(cel) = video.cel_mut(cid)
            {
                cel.kind = CelKind::Key;
            }
        }
    }
}

fn build_blueprint(s: &mut Session, p: &Value) -> Result<Value> {
    if !p.is_object() {
        return Err(bad("expected a JSON object"));
    }
    let layer_name = p.get("layerName").and_then(Value::as_str).filter(|n| !n.trim().is_empty()).unwrap_or("AI Blueprint").to_string();

    let (parsed, bounds, fmt) = {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        (parse_blueprint(p, &st.doc)?, st.doc.bounds(), st.doc.pixel_format())
    };

    let out = s.edit("Build AI Motion Blueprint", |doc, active| {
        crate::video_cmds::store(doc);
        let target_dur = parsed.duration.max(doc.timeline.as_ref().map_or(1, |t| t.duration));
        let target_fps = parsed.fps.unwrap_or_else(|| doc.timeline.as_ref().map_or(12.0, |t| t.fps));

        let tl = doc.timeline.get_or_insert_with(|| Timeline::new(target_dur, target_fps));
        if parsed.fps.is_some() {
            tl.fps = target_fps;
        }
        tl.duration = tl.duration.max(target_dur);
        let dur = tl.duration;
        for m in &parsed.markers {
            tl.markers.push(m.clone());
        }
        if !parsed.camera_keys.is_empty() {
            let rig = doc.cameras.get_or_insert_with(photocraft_doc::CameraRig::default);
            if rig.tracks.is_empty() {
                rig.add_camera(None, photocraft_doc::CameraAspectPreset::MatchCanvas);
            }
            if let Some(cam) = rig.active_camera_mut() {
                cam.enabled = true;
                for ck in &parsed.camera_keys {
                    cam.set_key(ck.clone());
                }
            }
        }
        tl.clamp();
        doc.sync_legacy_timeline_camera();
        crate::video_cmds::resize_layers(doc, dur, fmt);

        let mut layer = Layer::raster(&layer_name, fmt);
        crate::new_layer::make_animation_layer(doc, &mut layer);
        let mut drawn: BTreeMap<usize, Surface> = BTreeMap::new();
        let mut temp_video = layer.video.take().unwrap_or_else(|| VideoData::new(vec![Surface::new(fmt)], target_fps));
        temp_video.resize(dur, fmt);

        interpolate_and_draw_rig(&mut temp_video, bounds, fmt, &parsed.rig_poses, &mut drawn);

        for bf in &parsed.frames {
            let surf = drawn.entry(bf.frame).or_insert_with(|| Surface::new(fmt));
            for sh in &bf.shapes {
                render_shape(surf, bounds, sh);
            }
        }

        let frames_rendered = drawn.len();
        for (frame, surf) in drawn {
            if frame < dur {
                let mut cel = Cel::from_surface(surf);
                cel.kind = if parsed.rig_poses.iter().any(|rp| rp.frame == frame) {
                    CelKind::Key
                } else {
                    parsed.frames.iter().find(|bf| bf.frame == frame).map_or(CelKind::InBetween, |bf| bf.kind)
                };
                let cid = temp_video.push_cel(cel);
                if let Some(slot) = temp_video.exposure.get_mut(frame) {
                    *slot = cid;
                }
            }
        }
        for bf in &parsed.frames {
            if bf.hold > 1
                && bf.frame < dur
                && let Some(cid) = temp_video.cel_at(bf.frame)
                && !cid.is_empty()
            {
                let max_extra = (bf.hold - 1).min(dur - 1 - bf.frame);
                for offset in 1..=max_extra {
                    if let Some(slot) = temp_video.exposure.get_mut(bf.frame + offset)
                        && slot.is_empty()
                    {
                        *slot = cid;
                    }
                }
            }
        }
        temp_video.touch();
        layer.video = Some(temp_video);
        let main_id = crate::layer_place::insert_new(doc, *active, layer, crate::layer_place::Place::Auto);
        *active = Some(main_id);

        if !parsed.arcs.is_empty() {
            let mut arc_layer = Layer::raster("Blueprint Arcs", fmt);
            if let Some(s_arc) = arc_layer.surface_mut() {
                for (pts, col) in &parsed.arcs {
                    for w in pts.windows(2) {
                        draw_line(s_arc, bounds, w[0], w[1], 2.0, *col);
                    }
                }
            }
            arc_layer.opacity = 0.65;
            let _ = crate::layer_place::insert_new(doc, Some(main_id), arc_layer, crate::layer_place::Place::Auto);
        }

        crate::video_cmds::sync(doc);
        Ok(json!({
            "layer": main_id.0,
            "framesRendered": frames_rendered,
            "rigPoses": parsed.rig_poses.len(),
            "markersAdded": parsed.markers.len(),
            "cameraKeysAdded": parsed.camera_keys.len(),
        }))
    })?;
    Ok(out)
}

pub fn specs() -> Vec<CommandSpec> {
    vec![CommandSpec {
        id: CMD,
        label: "Build AI Motion Blueprint",
        menu: &[],
        shortcut: None,
        params: r##"{json:str|obj, layerName?:"AI Blueprint"} → {layer, framesRendered, rigPoses, markersAdded, cameraKeysAdded}"##,
        enabled: has_doc,
        journal: true,
        run: |s, p| build_blueprint(s, p),
    }]
}

#[cfg(test)]
mod tests {
    use super::*;
    use photocraft_doc::LayerId;

    #[test]
    fn blueprint_interpolates_rig_poses_shapes_markers_and_camera_keys() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 100, "height": 100, "background": "transparent"})).unwrap();
        let res = s
            .execute(
                CMD,
                json!({
                    "json": SAMPLE_WALK_BLUEPRINT,
                    "layerName": "Walk Guide"
                }),
            )
            .unwrap();
        assert_eq!(res["rigPoses"], 3);
        assert_eq!(res["framesRendered"], 12);
        assert_eq!(res["markersAdded"], 2);
        assert_eq!(res["cameraKeysAdded"], 2);

        let st = s.active().unwrap();
        let tl = st.doc.timeline.as_ref().unwrap();
        assert_eq!(tl.duration, 12);
        assert_eq!(tl.markers.len(), 2);
        assert!(tl.camera.as_ref().is_some_and(|c| c.all_transform_key_frames().len() == 2));
        assert!(tl.camera.as_ref().is_some_and(|c| {
            let p = c.eval_base_at(11, 12.0);
            (p.x - 18.0).abs() < 1e-3 && (p.zoom - 1.12).abs() < 1e-3
        }));
        let main = st.doc.layer(LayerId(res["layer"].as_u64().unwrap())).unwrap();
        let v = main.video.as_ref().unwrap();
        // Frame 3 was interpolated cleanly between frame 0 and frame 5 poses!
        assert!(!v.frame(3).unwrap().content_bounds().is_empty());
        assert_ne!(v.cel_at(0), v.cel_at(3));

        s.execute("edit.undo", json!({})).unwrap();
        assert!(s.active().unwrap().doc.layer(LayerId(res["layer"].as_u64().unwrap())).is_none());
    }

    #[test]
    fn blueprint_rejects_hostile_and_malformed_inputs() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 32, "height": 32})).unwrap();
        for bad in [
            json!({}),
            json!({"json": ""}),
            json!({"json": "{bad json"}),
            json!({"json": {"duration": 999999}}),
            json!({"json": {"fps": 0}}),
            json!({"json": {"rigKeyPoses": [{"frame": 0, "joints": {"a": [1e9, 0.0]}}]}}),
        ] {
            assert!(s.execute(CMD, bad).is_err());
        }
    }
}
