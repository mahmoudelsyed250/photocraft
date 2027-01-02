//! Interactive on-canvas Layer Motion transform & pivot gizmo, parent-local Cutout Rig math,
//! top-center `LAYER MOTION` status banner, and Auto-Key OFF dirty strip.

use std::f64::consts::{PI, TAU};

use egui::{CornerRadius, CursorIcon, Modifiers, PointerButton, Pos2, Rect, Sense, Stroke, pos2, vec2};
use photocraft_doc::camera::CameraInterp;
use photocraft_doc::motion::{
    AnimChannelId, LayerMotion, LayerTransformPose, MAX_MOTION_OFFSET_PX, MAX_MOTION_ROTATION_DEG, MAX_MOTION_SCALE, MIN_MOTION_SCALE, ScalarKey,
    SpatialPathHandle,
};
use photocraft_doc::{Document, Layer, LayerId};
use photocraft_geom::{Affine, Point};
use serde_json::{Map, Value, json};

use crate::PhotocraftApp;
use crate::canvas::ViewXform;
use crate::panels::layer_motion_panel::{LayerMotionLivePreview, MotionPathRange, sanitize_ascii_truncated};
use crate::theme::Tokens;

const PIVOT_HIT_PX: f32 = 12.0;
const CORNER_HIT_PX: f32 = 10.0;
const EDGE_HIT_PX: f32 = 9.0;
const ROTATE_EDGE_HIT_PX: f32 = 24.0;
const ROTATE_CORNER_HIT_PX: f32 = 28.0;
const PATH_HANDLE_HIT_PX: f32 = 9.0;
const PATH_KEY_HIT_PX: f32 = 10.0;
const PATH_SEG_HIT_PX: f32 = 8.0;
const MAX_PATH_DOTS: u32 = 600;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MotionPathHit {
    SpatialHandle { frame: u32, is_out: bool },
    Keyframe(u32),
    PathSegment,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum MotionPathDragKind {
    SpatialHandle {
        key_frame: u32,
        is_out: bool,
        anchor_parent: [f64; 2],
        start_handle: SpatialPathHandle,
        current_handle: SpatialPathHandle,
    },
    Keyframe {
        key_frame: u32,
        start_pos: [f32; 2],
        current_pos: [f32; 2],
    },
    WholePath {
        dx: f32,
        dy: f32,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct MotionPathDrag {
    pub doc_id: u64,
    pub layer_id: u64,
    pub frame: usize,
    pub kind: MotionPathDragKind,
    pub base_motion: LayerMotion,
    pub pre_drag_preview: Option<LayerMotionLivePreview>,
    pub parent_inv: Affine,
    pub start_pointer_parent: [f64; 2],
    pub moved: bool,
}

struct PathHandleGeom {
    frame: u32,
    is_out: bool,
    is_stub: bool,
    anchor_scr: Pos2,
    tip_scr: Pos2,
    anchor_parent: [f64; 2],
    parent_world: Affine,
}

struct MotionPathGeom {
    effective_motion: LayerMotion,
    polyline_scr: Vec<Pos2>,
    dots_scr: Vec<Pos2>,
    keys_scr: Vec<(u32, Pos2)>,
    handles: Vec<PathHandleGeom>,
    cur_parent_world: Affine,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LayerMotionGizmoHandle {
    Pivot,
    CornerScale(usize),
    EdgeScale(usize),
    OuterRotate,
    MoveBody,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct LayerMotionGizmoDrag {
    pub doc_id: u64,
    pub layer_id: u64,
    pub frame: usize,
    pub handle: LayerMotionGizmoHandle,
    pub start_pose: LayerTransformPose,
    pub current_pose: LayerTransformPose,
    pub start_pivot: [f32; 2],
    pub current_pivot: [f32; 2],
    pub base_motion: LayerMotion,
    pub pre_drag_preview: Option<LayerMotionLivePreview>,
    pub parent_inv: Affine,
    pub start_pointer_parent: [f64; 2],
    pub prev_angle_rad: f64,
    pub accum_rot_deg: f64,
    pub moved: bool,
}

struct LayerMotionGeom {
    corners_scr: [Pos2; 4],
    edges_scr: [Pos2; 4],
    pivot_scr: Pos2,
    quad_center_scr: Pos2,
    pivot_local: [f32; 2],
    custom_pivot: bool,
    pose: LayerTransformPose,
    effective_motion: LayerMotion,
    parent_world: Affine,
}

#[derive(Default)]
struct BannerCollect {
    exit: bool,
    key_now: bool,
    discard: bool,
}

fn affine_is_identity(aff: &Affine) -> bool {
    const ID: [f64; 6] = Affine::IDENTITY.m;
    aff.m.iter().zip(ID).all(|(&a, b)| a.is_finite() && (a - b).abs() < 1e-5)
}

/// Composes every strict ancestor's local affine from root down to `layer_id`'s parent
/// (`local.then(&world)`), matching `photocraft_compose::layer_world_affine` without the layer itself.
pub(crate) fn layer_parent_world_affine(doc: &Document, layer_id: LayerId, frame: usize) -> Affine {
    let Some(path) = doc.path_of(layer_id) else {
        return Affine::IDENTITY;
    };
    let canvas = doc.bounds();
    let mut world = Affine::IDENTITY;
    for len in 1..path.len() {
        let Some(prefix) = path.get(..len) else {
            break;
        };
        let Some(ancestor) = doc.layer_at(prefix) else {
            break;
        };
        let local = photocraft_compose::motion::layer_local_affine(ancestor, canvas, frame);
        if !affine_is_identity(&local) {
            world = local.then(&world);
        }
    }
    world
}

fn layer_motion_mode_target(app: &PhotocraftApp) -> Option<(u64, LayerId, usize)> {
    let tl = &app.ui.timeline;
    if !tl.layer_motion_ui.edit_on_canvas
        || tl.layer_motion_ui.puppet_edit_on_canvas
        || tl.layer_motion_ui.rest_pose
        || tl.camera_view_active
        || tl.camera_edit_on_canvas
        || tl.anim_fx_ui.pin_brush_active
    {
        return None;
    }
    let st = app.session.active()?;
    let doc = &st.doc;
    let layer_id = st.active_layer?;
    let layer = doc.layer(layer_id)?;
    let locks = doc.effective_locks(layer_id);
    if locks.all || locks.pixels {
        return None;
    }
    if !layer.anim_motion.as_deref().is_none_or(|m| m.enabled) {
        return None;
    }
    let frame = doc.timeline.as_ref().map_or(0, |t| t.current);
    Some((doc.id.0, layer_id, frame))
}

/// Returns `Some((doc_id, layer_id, frame))` when Layer Motion Edit on Canvas is ready for
/// interactive gizmo manipulation (paused, unlocked active layer, motion enabled, no conflicting mode).
pub(crate) fn layer_motion_edit_ready(app: &PhotocraftApp) -> Option<(u64, LayerId, usize)> {
    if app.ui.timeline.playing {
        return None;
    }
    layer_motion_mode_target(app)
}

fn effective_layer_motion(app: &PhotocraftApp, doc: &Document, layer: &Layer, frame: usize) -> LayerMotion {
    if let Some(prev) = app
        .ui
        .timeline
        .layer_motion_live_preview
        .as_ref()
        .filter(|p| p.doc_id == doc.id.0 && p.layer_id == layer.id.0 && p.frame == frame)
    {
        return prev.motion.clone();
    }
    layer.anim_motion.as_deref().cloned().unwrap_or_default()
}

fn compute_gizmo_geom(
    app: &PhotocraftApp,
    doc: &Document,
    layer_id: LayerId,
    frame: usize,
    xf: &ViewXform,
) -> Option<LayerMotionGeom> {
    let layer = doc.layer(layer_id)?;
    let effective_motion = effective_layer_motion(app, doc, layer, frame);
    let pose = effective_motion.eval_transform_at(frame, layer.z_depth);
    let canvas_bounds = doc.bounds();
    let r = photocraft_compose::layer_bounds(layer, canvas_bounds);
    let rest = if r.is_empty() { canvas_bounds } else { r };
    let default_pivot = photocraft_compose::default_layer_pivot(layer, canvas_bounds);
    let custom_pivot = pose.pivot.is_some();
    let pivot_local = pose.pivot.unwrap_or([default_pivot[0] as f32, default_pivot[1] as f32]);

    let local = pose.to_affine(default_pivot);
    let parent_world = layer_parent_world_affine(doc, layer_id, frame);
    let full_world = local.then(&parent_world);

    let x0 = f64::from(rest.x0);
    let y0 = f64::from(rest.y0);
    let x1 = f64::from(rest.x1);
    let y1 = f64::from(rest.y1);
    let mx = (x0 + x1) * 0.5;
    let my = (y0 + y1) * 0.5;

    let to_scr = |aff: &Affine, pt: Point| -> Option<Pos2> {
        let w = aff.apply(pt);
        if !w.x.is_finite() || !w.y.is_finite() {
            return None;
        }
        let s = xf.to_screen(w.x as f32, w.y as f32);
        (s.x.is_finite() && s.y.is_finite()).then_some(s)
    };

    let corners_scr = [
        to_scr(&full_world, Point::new(x0, y0))?,
        to_scr(&full_world, Point::new(x1, y0))?,
        to_scr(&full_world, Point::new(x1, y1))?,
        to_scr(&full_world, Point::new(x0, y1))?,
    ];
    let edges_scr = [
        to_scr(&full_world, Point::new(mx, y0))?,
        to_scr(&full_world, Point::new(x1, my))?,
        to_scr(&full_world, Point::new(mx, y1))?,
        to_scr(&full_world, Point::new(x0, my))?,
    ];
    let quad_center_scr = to_scr(&full_world, Point::new(mx, my))?;
    let piv_parent = local.apply(Point::new(f64::from(pivot_local[0]), f64::from(pivot_local[1])));
    let pivot_scr = to_scr(&parent_world, piv_parent)?;

    Some(LayerMotionGeom {
        corners_scr,
        edges_scr,
        pivot_scr,
        quad_center_scr,
        pivot_local,
        custom_pivot,
        pose,
        effective_motion,
        parent_world,
    })
}

fn point_in_convex_quad(p: Pos2, q: [Pos2; 4]) -> bool {
    let mut sign = 0i8;
    for i in 0..4 {
        let a = q[i];
        let b = q[(i + 1) % 4];
        let cross = (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
        if cross.abs() < 1e-4 {
            continue;
        }
        let s = if cross > 0.0 { 1 } else { -1 };
        if sign == 0 {
            sign = s;
        } else if sign != s {
            return false;
        }
    }
    sign != 0
}

fn dist_to_segment(p: Pos2, a: Pos2, b: Pos2) -> f32 {
    let ab = b - a;
    let len_sq = ab.length_sq();
    if len_sq <= 1e-6 {
        return p.distance(a);
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    p.distance(a + ab * t)
}

/// Zoom-independent logical-px hit-testing with strict priority:
/// `Pivot (<= 12 px) -> CornerScale (<= 10 px) -> EdgeScale (<= 9 px) -> OuterRotate -> MoveBody`.
pub(crate) fn hit_test_layer_motion_gizmo(
    pointer_scr: Pos2,
    corners_scr: [Pos2; 4],
    edges_scr: [Pos2; 4],
    pivot_scr: Pos2,
) -> Option<LayerMotionGizmoHandle> {
    if !pointer_scr.x.is_finite() || !pointer_scr.y.is_finite() {
        return None;
    }
    if pointer_scr.distance(pivot_scr) <= PIVOT_HIT_PX {
        return Some(LayerMotionGizmoHandle::Pivot);
    }
    let mut best_corner: Option<(usize, f32)> = None;
    for (idx, &c) in corners_scr.iter().enumerate() {
        let d = pointer_scr.distance(c);
        if d <= CORNER_HIT_PX && best_corner.is_none_or(|(_, bd)| d < bd) {
            best_corner = Some((idx, d));
        }
    }
    if let Some((idx, _)) = best_corner {
        return Some(LayerMotionGizmoHandle::CornerScale(idx));
    }
    let mut best_edge: Option<(usize, f32)> = None;
    for (idx, &e) in edges_scr.iter().enumerate() {
        let d = pointer_scr.distance(e);
        if d <= EDGE_HIT_PX && best_edge.is_none_or(|(_, bd)| d < bd) {
            best_edge = Some((idx, d));
        }
    }
    if let Some((idx, _)) = best_edge {
        return Some(LayerMotionGizmoHandle::EdgeScale(idx));
    }
    if !point_in_convex_quad(pointer_scr, corners_scr) {
        let min_edge = (0..4)
            .map(|i| dist_to_segment(pointer_scr, corners_scr[i], corners_scr[(i + 1) % 4]))
            .fold(f32::INFINITY, f32::min);
        let min_corner = corners_scr.iter().map(|&c| pointer_scr.distance(c)).fold(f32::INFINITY, f32::min);
        if min_edge <= ROTATE_EDGE_HIT_PX || min_corner <= ROTATE_CORNER_HIT_PX {
            return Some(LayerMotionGizmoHandle::OuterRotate);
        }
        return None;
    }
    Some(LayerMotionGizmoHandle::MoveBody)
}

fn wrap_pi(rad: f64) -> f64 {
    if !rad.is_finite() {
        return 0.0;
    }
    (rad + PI).rem_euclid(TAU) - PI
}

fn unrotate_vec(dx: f64, dy: f64, rot_deg: f32) -> (f64, f64) {
    let (s, c) = (-f64::from(rot_deg).to_radians()).sin_cos();
    (dx * c - dy * s, dx * s + dy * c)
}

fn apply_move_drag(snap: &mut LayerMotionGizmoDrag, cur_parent: Point, mods: Modifiers) {
    let raw_dx = cur_parent.x - snap.start_pointer_parent[0];
    let raw_dy = cur_parent.y - snap.start_pointer_parent[1];
    let (dx, dy) = if mods.shift {
        if raw_dx.abs() >= raw_dy.abs() { (raw_dx, 0.0) } else { (0.0, raw_dy) }
    } else {
        (raw_dx, raw_dy)
    };
    let nx = (f64::from(snap.start_pose.pos_x) + dx) as f32;
    let ny = (f64::from(snap.start_pose.pos_y) + dy) as f32;
    if nx.is_finite() && ny.is_finite() {
        snap.current_pose.pos_x = nx.clamp(-MAX_MOTION_OFFSET_PX, MAX_MOTION_OFFSET_PX);
        snap.current_pose.pos_y = ny.clamp(-MAX_MOTION_OFFSET_PX, MAX_MOTION_OFFSET_PX);
        if (snap.current_pose.pos_x - snap.start_pose.pos_x).abs() > 1e-4
            || (snap.current_pose.pos_y - snap.start_pose.pos_y).abs() > 1e-4
        {
            snap.moved = true;
        }
    }
}

fn apply_rotate_drag(snap: &mut LayerMotionGizmoDrag, cur_parent: Point, p_dest: [f64; 2], mods: Modifiers) {
    let rx = cur_parent.x - p_dest[0];
    let ry = cur_parent.y - p_dest[1];
    if rx.hypot(ry) <= 1e-3 {
        return;
    }
    let a = ry.atan2(rx);
    if !a.is_finite() {
        return;
    }
    let delta_deg = wrap_pi(a - snap.prev_angle_rad).to_degrees();
    snap.accum_rot_deg += delta_deg;
    snap.prev_angle_rad = a;
    let mut rot = (f64::from(snap.start_pose.rotation) + snap.accum_rot_deg) as f32;
    if mods.shift {
        rot = (rot / 15.0).round() * 15.0;
    }
    if rot.is_finite() {
        snap.current_pose.rotation = rot.clamp(-MAX_MOTION_ROTATION_DEG, MAX_MOTION_ROTATION_DEG);
        if (snap.current_pose.rotation - snap.start_pose.rotation).abs() > 1e-4 || snap.accum_rot_deg.abs() > 1e-3 {
            snap.moved = true;
        }
    }
}

fn apply_corner_scale_drag(
    snap: &mut LayerMotionGizmoDrag,
    cur_parent: Point,
    p_dest: [f64; 2],
    mods: Modifiers,
    scale_linked: bool,
) {
    let v0 = unrotate_vec(snap.start_pointer_parent[0] - p_dest[0], snap.start_pointer_parent[1] - p_dest[1], snap.start_pose.rotation);
    let v1 = unrotate_vec(cur_parent.x - p_dest[0], cur_parent.y - p_dest[1], snap.start_pose.rotation);
    let proportional = scale_linked ^ mods.shift;
    let (rx, ry) = if proportional {
        let denom = (v0.0 * v0.0 + v0.1 * v0.1).max(16.0);
        let r = (v1.0 * v0.0 + v1.1 * v0.1) / denom;
        (r, r)
    } else {
        let rx = if v0.0.abs() > 4.0 { v1.0 / v0.0 } else { 1.0 };
        let ry = if v0.1.abs() > 4.0 { v1.1 / v0.1 } else { 1.0 };
        (rx, ry)
    };
    let sx = (f64::from(snap.start_pose.scale_x) * rx) as f32;
    let sy = (f64::from(snap.start_pose.scale_y) * ry) as f32;
    if sx.is_finite() {
        snap.current_pose.scale_x = sx.clamp(MIN_MOTION_SCALE, MAX_MOTION_SCALE);
    }
    if sy.is_finite() {
        snap.current_pose.scale_y = sy.clamp(MIN_MOTION_SCALE, MAX_MOTION_SCALE);
    }
    if (snap.current_pose.scale_x - snap.start_pose.scale_x).abs() > 1e-4
        || (snap.current_pose.scale_y - snap.start_pose.scale_y).abs() > 1e-4
    {
        snap.moved = true;
    }
}

fn apply_edge_scale_drag(snap: &mut LayerMotionGizmoDrag, cur_parent: Point, p_dest: [f64; 2], edge: usize) {
    let v0 = unrotate_vec(snap.start_pointer_parent[0] - p_dest[0], snap.start_pointer_parent[1] - p_dest[1], snap.start_pose.rotation);
    let v1 = unrotate_vec(cur_parent.x - p_dest[0], cur_parent.y - p_dest[1], snap.start_pose.rotation);
    if edge == 1 || edge == 3 {
        let rx = if v0.0.abs() > 4.0 { v1.0 / v0.0 } else { 1.0 };
        let sx = (f64::from(snap.start_pose.scale_x) * rx) as f32;
        if sx.is_finite() {
            snap.current_pose.scale_x = sx.clamp(MIN_MOTION_SCALE, MAX_MOTION_SCALE);
            if (snap.current_pose.scale_x - snap.start_pose.scale_x).abs() > 1e-4 {
                snap.moved = true;
            }
        }
    } else {
        let ry = if v0.1.abs() > 4.0 { v1.1 / v0.1 } else { 1.0 };
        let sy = (f64::from(snap.start_pose.scale_y) * ry) as f32;
        if sy.is_finite() {
            snap.current_pose.scale_y = sy.clamp(MIN_MOTION_SCALE, MAX_MOTION_SCALE);
            if (snap.current_pose.scale_y - snap.start_pose.scale_y).abs() > 1e-4 {
                snap.moved = true;
            }
        }
    }
}

fn apply_pivot_drag(snap: &mut LayerMotionGizmoDrag, cur_parent: Point, mods: Modifiers) {
    let raw_dx = cur_parent.x - snap.start_pointer_parent[0];
    let raw_dy = cur_parent.y - snap.start_pointer_parent[1];
    let (dx, dy) = if mods.shift {
        if raw_dx.abs() >= raw_dy.abs() { (raw_dx, 0.0) } else { (0.0, raw_dy) }
    } else {
        (raw_dx, raw_dy)
    };
    let px = (f64::from(snap.start_pivot[0]) + dx) as f32;
    let py = (f64::from(snap.start_pivot[1]) + dy) as f32;
    if px.is_finite() && py.is_finite() {
        snap.current_pivot = [
            px.clamp(-MAX_MOTION_OFFSET_PX, MAX_MOTION_OFFSET_PX),
            py.clamp(-MAX_MOTION_OFFSET_PX, MAX_MOTION_OFFSET_PX),
        ];
        if (snap.current_pivot[0] - snap.start_pivot[0]).abs() > 1e-4
            || (snap.current_pivot[1] - snap.start_pivot[1]).abs() > 1e-4
        {
            snap.moved = true;
        }
    }
}

/// Updates `snap` in parent-local space (`snap.parent_inv`) from a document-space pointer `cur_doc`.
/// Returns `false` if the projected coordinate is non-finite.
pub(crate) fn compute_layer_motion_drag(
    snap: &mut LayerMotionGizmoDrag,
    cur_doc: [f64; 2],
    mods: Modifiers,
    scale_linked: bool,
) -> bool {
    if !cur_doc[0].is_finite() || !cur_doc[1].is_finite() {
        return false;
    }
    let cur_parent = snap.parent_inv.apply(Point::new(cur_doc[0], cur_doc[1]));
    if !cur_parent.x.is_finite() || !cur_parent.y.is_finite() {
        return false;
    }
    let p_dest = [
        f64::from(snap.start_pivot[0]) + f64::from(snap.start_pose.pos_x),
        f64::from(snap.start_pivot[1]) + f64::from(snap.start_pose.pos_y),
    ];
    match snap.handle {
        LayerMotionGizmoHandle::MoveBody => apply_move_drag(snap, cur_parent, mods),
        LayerMotionGizmoHandle::OuterRotate => apply_rotate_drag(snap, cur_parent, p_dest, mods),
        LayerMotionGizmoHandle::CornerScale(_) => apply_corner_scale_drag(snap, cur_parent, p_dest, mods, scale_linked),
        LayerMotionGizmoHandle::EdgeScale(edge) => apply_edge_scale_drag(snap, cur_parent, p_dest, edge),
        LayerMotionGizmoHandle::Pivot => apply_pivot_drag(snap, cur_parent, mods),
    }
    true
}

fn modified_channels_for_drag(snap: &LayerMotionGizmoDrag) -> Vec<(AnimChannelId, f32)> {
    match snap.handle {
        LayerMotionGizmoHandle::Pivot => Vec::new(),
        LayerMotionGizmoHandle::MoveBody => vec![
            (AnimChannelId::PosX, snap.current_pose.pos_x),
            (AnimChannelId::PosY, snap.current_pose.pos_y),
        ],
        LayerMotionGizmoHandle::CornerScale(_) => vec![
            (AnimChannelId::ScaleX, snap.current_pose.scale_x),
            (AnimChannelId::ScaleY, snap.current_pose.scale_y),
        ],
        LayerMotionGizmoHandle::EdgeScale(edge) => {
            if edge == 1 || edge == 3 {
                vec![(AnimChannelId::ScaleX, snap.current_pose.scale_x)]
            } else {
                vec![(AnimChannelId::ScaleY, snap.current_pose.scale_y)]
            }
        }
        LayerMotionGizmoHandle::OuterRotate => vec![(AnimChannelId::Rotation, snap.current_pose.rotation)],
    }
}

fn build_preview_motion(snap: &LayerMotionGizmoDrag) -> LayerMotion {
    let mut motion = snap.base_motion.clone();
    motion.enabled = true;
    if snap.handle == LayerMotionGizmoHandle::Pivot {
        motion.pivot = Some(snap.current_pivot);
    } else {
        let frame = snap.frame as u32;
        for (ch, value) in modified_channels_for_drag(snap) {
            let interp = motion
                .track(ch)
                .and_then(|tr| tr.key_at(frame))
                .map_or(CameraInterp::Linear, |k| k.interp);
            motion.set_key(ch, ScalarKey { frame, value, interp, breakdown: false });
        }
    }
    motion.sanitize();
    motion
}

pub(crate) fn commit_layer_motion_gizmo_drag(app: &mut PhotocraftApp, snap: LayerMotionGizmoDrag) {
    if !snap.moved {
        app.ui.timeline.layer_motion_live_preview = snap.pre_drag_preview;
        return;
    }
    if snap.handle == LayerMotionGizmoHandle::Pivot {
        app.ui.timeline.layer_motion_live_preview = None;
        let payload = json!({
            "layer": snap.layer_id,
            "pivot": [snap.current_pivot[0], snap.current_pivot[1]],
        });
        if let Err(err) = app.run("animation.motion.setPivot", payload) {
            app.ui.status = err;
            app.ui.status_error = true;
        }
        return;
    }
    let channels = modified_channels_for_drag(&snap);
    let frame_u32 = snap.frame as u32;
    let committed_has_key = app
        .session
        .active()
        .and_then(|st| st.doc.layer(LayerId(snap.layer_id)))
        .and_then(|l| l.anim_motion.as_deref())
        .is_some_and(|m| channels.iter().any(|&(ch, _)| m.track(ch).and_then(|tr| tr.key_at(frame_u32)).is_some()));

    if app.ui.timeline.layer_motion_ui.auto_key || committed_has_key {
        app.ui.timeline.layer_motion_live_preview = None;
        let mut map = Map::new();
        for (ch, val) in channels {
            map.insert(ch.id().to_owned(), json!(val));
        }
        let mut body = Map::new();
        body.insert("layer".into(), json!(snap.layer_id));
        body.insert("frame".into(), json!(frame_u32));
        body.insert("channels".into(), Value::Object(map));
        if !committed_has_key {
            body.insert(
                "interp".into(),
                crate::panels::timeline_layer_graph::motion_interp_json_val(app.ui.timeline.camera_graph.default_tangent),
            );
        }
        let payload = Value::Object(body);
        if let Err(err) = app.run("animation.motion.setKey", payload) {
            app.ui.status = err;
            app.ui.status_error = true;
        }
    } else {
        let motion = build_preview_motion(&snap);
        app.ui.timeline.layer_motion_live_preview = Some(LayerMotionLivePreview {
            doc_id: snap.doc_id,
            layer_id: snap.layer_id,
            frame: snap.frame,
            motion,
            dragging: false,
        });
    }
}

fn update_active_gizmo_drag(
    app: &mut PhotocraftApp,
    ctx: &egui::Context,
    response: &egui::Response,
    xf: &ViewXform,
    mods: Modifiers,
    target: (u64, LayerId, usize),
) {
    let (doc_id, layer_id, frame) = target;
    let stale = app
        .ui
        .timeline
        .layer_motion_gizmo_drag
        .as_ref()
        .is_some_and(|d| d.doc_id != doc_id || d.layer_id != layer_id.0 || d.frame != frame);
    if stale {
        app.ui.timeline.layer_motion_gizmo_drag = None;
        return;
    }
    if response.drag_stopped() || !ctx.input(|i| i.pointer.primary_down()) {
        if let Some(snap) = app.ui.timeline.layer_motion_gizmo_drag.take() {
            commit_layer_motion_gizmo_drag(app, snap);
            ctx.request_repaint();
        }
        return;
    }
    let Some(cur_scr) = response.interact_pointer_pos().or_else(|| ctx.input(|i| i.pointer.latest_pos())) else {
        return;
    };
    let cur_doc = xf.to_doc(cur_scr);
    let scale_linked = app.ui.timeline.layer_motion_ui.scale_linked;
    let preview = if let Some(snap) = app.ui.timeline.layer_motion_gizmo_drag.as_mut() {
        if compute_layer_motion_drag(snap, cur_doc, mods, scale_linked) {
            Some(LayerMotionLivePreview {
                doc_id,
                layer_id: layer_id.0,
                frame,
                motion: build_preview_motion(snap),
                dragging: true,
            })
        } else {
            None
        }
    } else {
        None
    };
    if let Some(p) = preview {
        app.ui.timeline.layer_motion_live_preview = Some(p);
        ctx.request_repaint();
    }
}

fn try_start_gizmo_drag(
    app: &mut PhotocraftApp,
    ctx: &egui::Context,
    response: &egui::Response,
    xf: &ViewXform,
    mods: Modifiers,
    target: (u64, LayerId, usize),
    geom: &LayerMotionGeom,
) {
    let (doc_id, layer_id, frame) = target;
    let Some(start_scr) = ctx.input(|i| i.pointer.press_origin()).or_else(|| response.interact_pointer_pos()) else {
        return;
    };
    if app.ui.timeline.layer_motion_banner_rect.is_some_and(|r| r.contains(start_scr)) {
        return;
    }
    let Some(handle) = hit_test_layer_motion_gizmo(start_scr, geom.corners_scr, geom.edges_scr, geom.pivot_scr) else {
        return;
    };
    let Some(parent_inv) = geom.parent_world.inverse() else {
        return;
    };
    let start_doc = xf.to_doc(start_scr);
    let start_parent = parent_inv.apply(Point::new(start_doc[0], start_doc[1]));
    if !start_parent.x.is_finite() || !start_parent.y.is_finite() {
        return;
    }
    let p_dest = [
        f64::from(geom.pivot_local[0]) + f64::from(geom.pose.pos_x),
        f64::from(geom.pivot_local[1]) + f64::from(geom.pose.pos_y),
    ];
    let prev_angle_rad = (start_parent.y - p_dest[1]).atan2(start_parent.x - p_dest[0]);
    let mut drag = LayerMotionGizmoDrag {
        doc_id,
        layer_id: layer_id.0,
        frame,
        handle,
        start_pose: geom.pose,
        current_pose: geom.pose,
        start_pivot: geom.pivot_local,
        current_pivot: geom.pivot_local,
        base_motion: geom.effective_motion.clone(),
        pre_drag_preview: app.ui.timeline.layer_motion_live_preview.clone(),
        parent_inv,
        start_pointer_parent: [start_parent.x, start_parent.y],
        prev_angle_rad: if prev_angle_rad.is_finite() { prev_angle_rad } else { 0.0 },
        accum_rot_deg: 0.0,
        moved: false,
    };
    if let Some(cur_scr) = response.interact_pointer_pos().or_else(|| ctx.input(|i| i.pointer.latest_pos())) {
        let scale_linked = app.ui.timeline.layer_motion_ui.scale_linked;
        if compute_layer_motion_drag(&mut drag, xf.to_doc(cur_scr), mods, scale_linked) && drag.moved {
            app.ui.timeline.layer_motion_live_preview = Some(LayerMotionLivePreview {
                doc_id,
                layer_id: layer_id.0,
                frame,
                motion: build_preview_motion(&drag),
                dragging: true,
            });
        }
    }
    app.ui.timeline.layer_motion_gizmo_drag = Some(drag);
    ctx.request_repaint();
}

/// Handles canvas pointer input while Layer Motion Edit on Canvas or interactive Motion Path
/// editing is active. Returns `true` whenever Layer Motion owns the pointer gesture.
pub(crate) fn handle_layer_motion_canvas_input(
    app: &mut PhotocraftApp,
    ctx: &egui::Context,
    response: &egui::Response,
    xf: &ViewXform,
    mods: Modifiers,
) -> bool {
    if app.ui.timeline.motion_path_drag.is_some() {
        return handle_active_motion_path_drag(app, ctx, response, xf, mods);
    }
    if app.ui.timeline.layer_motion_gizmo_drag.is_none()
        && handle_motion_path_pointer_start(app, ctx, response, xf, mods)
    {
        return true;
    }
    let Some(target) = layer_motion_edit_ready(app) else {
        app.ui.timeline.layer_motion_gizmo_drag = None;
        return false;
    };
    if egui::Popup::is_any_open(ctx) {
        if !ctx.input(|i| i.pointer.primary_down()) {
            app.ui.timeline.layer_motion_gizmo_drag = None;
        }
        return true;
    }
    let pointer_pos = ctx
        .input(|i| i.pointer.press_origin())
        .or_else(|| response.interact_pointer_pos())
        .or_else(|| response.hover_pos());
    let over_banner = app
        .ui
        .timeline
        .layer_motion_banner_rect
        .is_some_and(|r| pointer_pos.is_some_and(|p| r.contains(p)));
    if over_banner && app.ui.timeline.layer_motion_gizmo_drag.is_none() {
        return true;
    }
    if app.ui.timeline.layer_motion_gizmo_drag.is_some() {
        update_active_gizmo_drag(app, ctx, response, xf, mods, target);
        return true;
    }

    let (_, layer_id, frame) = target;
    let doc_arc = match app.session.active() {
        Some(st) => st.doc.clone(),
        None => return true,
    };
    let Some(geom) = compute_gizmo_geom(app, &doc_arc, layer_id, frame, xf) else {
        return true;
    };

    let mut reset_pivot = false;
    if response.double_clicked_by(PointerButton::Primary)
        && let Some(p) = response.interact_pointer_pos().or_else(|| ctx.input(|i| i.pointer.latest_pos()))
        && hit_test_layer_motion_gizmo(p, geom.corners_scr, geom.edges_scr, geom.pivot_scr) == Some(LayerMotionGizmoHandle::Pivot)
    {
        reset_pivot = true;
    }
    if reset_pivot {
        app.ui.timeline.layer_motion_live_preview = None;
        if let Err(err) = app.run("animation.motion.setPivot", json!({ "layer": layer_id.0, "pivot": Value::Null })) {
            app.ui.status = err;
            app.ui.status_error = true;
        }
        ctx.request_repaint();
        return true;
    }

    if response.drag_started_by(PointerButton::Primary) {
        try_start_gizmo_drag(app, ctx, response, xf, mods, target, &geom);
    }
    true
}

fn paint_dashed_line(painter: &egui::Painter, a: Pos2, b: Pos2, stroke: Stroke) {
    let d = b - a;
    let len = d.length();
    if !len.is_finite() || len <= 1.0 {
        return;
    }
    let dir = d / len;
    let mut s = 0.0;
    while s < len {
        let e = (s + 5.0).min(len);
        painter.line_segment([a + dir * s, a + dir * e], stroke);
        s += 9.0;
    }
}

fn paint_gizmo_visuals(painter: &egui::Painter, geom: &LayerMotionGeom, t: &Tokens) {
    let quad_stroke = Stroke::new(1.5, t.accent_text);
    for i in 0..4 {
        painter.line_segment([geom.corners_scr[i], geom.corners_scr[(i + 1) % 4]], quad_stroke);
    }
    for &pt in &geom.corners_scr {
        let outward = (pt - geom.quad_center_scr).normalized() * 14.0;
        painter.circle_stroke(pt + outward, 3.2, Stroke::new(1.2, t.accent_text));
    }
    for &e in &geom.edges_scr {
        let r = 3.5;
        let diamond = vec![pos2(e.x, e.y - r), pos2(e.x + r, e.y), pos2(e.x, e.y + r), pos2(e.x - r, e.y)];
        painter.add(egui::Shape::convex_polygon(diamond, t.card, Stroke::new(1.2, t.accent_text)));
    }
    for &c in &geom.corners_scr {
        let hr = Rect::from_center_size(c, vec2(8.0, 8.0));
        painter.rect_filled(hr, CornerRadius::from(1.5), t.accent);
        painter.rect_stroke(hr, CornerRadius::from(1.5), Stroke::new(1.2, t.accent_text), egui::StrokeKind::Outside);
    }
    let piv_col = if geom.custom_pivot { t.warning } else { t.accent_text };
    if geom.custom_pivot || geom.pivot_scr.distance(geom.quad_center_scr) > 2.0 {
        paint_dashed_line(painter, geom.quad_center_scr, geom.pivot_scr, Stroke::new(1.0, piv_col));
    }
    painter.circle_filled(geom.pivot_scr, 4.0, t.card);
    painter.circle_stroke(geom.pivot_scr, 6.0, Stroke::new(1.4, piv_col));
    painter.line_segment([geom.pivot_scr - vec2(9.0, 0.0), geom.pivot_scr + vec2(9.0, 0.0)], Stroke::new(1.2, piv_col));
    painter.line_segment([geom.pivot_scr - vec2(0.0, 9.0), geom.pivot_scr + vec2(0.0, 9.0)], Stroke::new(1.2, piv_col));
}

fn paint_dirty_strip(
    ui: &mut egui::Ui,
    painter: &egui::Painter,
    canvas_rect: Rect,
    bar_rect: Rect,
    frame: usize,
    t: &Tokens,
    out: &mut BannerCollect,
) -> Rect {
    let msg = format!("Unkeyed motion F{} (Auto-Key OFF)", frame + 1);
    let wg = painter.layout_no_wrap(msg, crate::theme::semibold(10.0), t.warning);
    let warn_w = (wg.size().x + 140.0).clamp(240.0, (canvas_rect.width() - 24.0).max(240.0));
    let warn_rect = Rect::from_center_size(pos2(canvas_rect.center().x, bar_rect.bottom() + 14.0), vec2(warn_w, 22.0));

    painter.rect_filled(warn_rect, CornerRadius::from(4.0), t.card);
    painter.rect_stroke(warn_rect, CornerRadius::from(4.0), Stroke::new(1.2, t.warning), egui::StrokeKind::Inside);
    painter.galley(pos2(warn_rect.left() + 8.0, warn_rect.center().y - wg.size().y * 0.5), wg, t.warning);

    let disc_rect = Rect::from_min_size(pos2(warn_rect.right() - 52.0, warn_rect.top() + 2.5), vec2(46.0, 17.0));
    let key_rect = Rect::from_min_size(pos2(disc_rect.left() - 68.0, warn_rect.top() + 2.5), vec2(64.0, 17.0));

    let key_resp = ui.interact(key_rect, ui.make_persistent_id("lm-banner-key-now"), Sense::click());
    painter.rect_filled(key_rect, CornerRadius::from(3.0), if key_resp.hovered() { t.warning } else { t.accent_soft });
    painter.rect_stroke(key_rect, CornerRadius::from(3.0), Stroke::new(1.0, t.warning), egui::StrokeKind::Inside);
    painter.text(key_rect.center(), egui::Align2::CENTER_CENTER, tl!("Key Now"), egui::FontId::monospace(9.0), t.text);
    if key_resp.on_hover_text(tl!("Commit previewed motion channels at current frame")).clicked() {
        out.key_now = true;
    }

    let disc_resp = ui.interact(disc_rect, ui.make_persistent_id("lm-banner-discard"), Sense::click());
    painter.rect_filled(disc_rect, CornerRadius::from(3.0), if disc_resp.hovered() { t.hover } else { t.field });
    painter.rect_stroke(disc_rect, CornerRadius::from(3.0), Stroke::new(1.0, t.field_border), egui::StrokeKind::Inside);
    painter.text(disc_rect.center(), egui::Align2::CENTER_CENTER, tl!("Discard"), egui::FontId::monospace(9.0), t.text_dim);
    if disc_resp.on_hover_text(tl!("Discard unkeyed motion preview (Esc)")).clicked() {
        out.discard = true;
    }

    bar_rect.union(warn_rect)
}

fn commit_unkeyed_preview_key_now(app: &mut PhotocraftApp, doc_id: u64, layer_id: LayerId, frame: usize) {
    let Some(preview) = app
        .ui
        .timeline
        .layer_motion_live_preview
        .as_ref()
        .filter(|p| p.doc_id == doc_id && p.layer_id == layer_id.0 && p.frame == frame)
        .cloned()
    else {
        return;
    };
    let frame_u32 = frame as u32;
    let mut map = Map::new();
    for (&ch, track) in &preview.motion.tracks {
        if let Some(key) = track.key_at(frame_u32) {
            map.insert(ch.id().to_owned(), json!(key.value));
        }
    }
    if map.is_empty() {
        let base_z = app
            .session
            .active()
            .and_then(|st| st.doc.layer(layer_id))
            .map_or(0.0, |l| l.z_depth);
        let pose = preview.motion.eval_transform_at(frame, base_z);
        map.insert("posX".to_owned(), json!(pose.pos_x));
        map.insert("posY".to_owned(), json!(pose.pos_y));
        map.insert("scaleX".to_owned(), json!(pose.scale_x));
        map.insert("scaleY".to_owned(), json!(pose.scale_y));
        map.insert("rotation".to_owned(), json!(pose.rotation));
    }
    let any_committed_key = app
        .session
        .active()
        .and_then(|st| st.doc.layer(layer_id))
        .and_then(|l| l.anim_motion.as_deref())
        .is_some_and(|m| {
            map.keys()
                .filter_map(|k| AnimChannelId::from_id(k))
                .any(|ch| m.track(ch).and_then(|tr| tr.key_at(frame_u32)).is_some())
        });
    app.ui.timeline.layer_motion_live_preview = None;
    let mut body = Map::new();
    body.insert("layer".into(), json!(layer_id.0));
    body.insert("frame".into(), json!(frame_u32));
    body.insert("channels".into(), Value::Object(map));
    if !any_committed_key {
        body.insert(
            "interp".into(),
            crate::panels::timeline_layer_graph::motion_interp_json_val(app.ui.timeline.camera_graph.default_tangent),
        );
    }
    let payload = Value::Object(body);
    if let Err(err) = app.run("animation.motion.setKey", payload) {
        app.ui.status = err;
        app.ui.status_error = true;
    }
}

fn apply_banner_collect(app: &mut PhotocraftApp, doc_id: u64, layer_id: LayerId, frame: usize, collect: BannerCollect) {
    if collect.exit {
        app.ui.timeline.layer_motion_ui.edit_on_canvas = false;
        app.ui.timeline.layer_motion_gizmo_drag = None;
        app.ui.timeline.layer_motion_banner_rect = None;
    } else if collect.discard {
        app.ui.timeline.layer_motion_live_preview = None;
    } else if collect.key_now {
        commit_unkeyed_preview_key_now(app, doc_id, layer_id, frame);
    }
}

/// Paints the Layer Motion spatial path (when `show_motion_path` is enabled), transform/pivot
/// gizmo, top-center `LAYER MOTION` banner, and Auto-Key OFF dirty strip on the primary canvas.
pub(crate) fn paint_layer_motion_overlay(
    app: &mut PhotocraftApp,
    ui: &mut egui::Ui,
    painter: &egui::Painter,
    xf: &ViewXform,
    doc: &Document,
    canvas_rect: Rect,
    t: &Tokens,
) {
    app.ui.timeline.layer_motion_banner_rect = None;
    paint_motion_path_overlay(app, ui, painter, xf, doc, t);
    let Some((doc_id, layer_id, frame)) = layer_motion_mode_target(app) else {
        return;
    };
    if doc.id.0 != doc_id {
        return;
    }
    let Some(layer) = doc.layer(layer_id) else {
        return;
    };

    if !app.ui.timeline.playing
        && let Some(geom) = compute_gizmo_geom(app, doc, layer_id, frame, xf)
    {
        paint_gizmo_visuals(painter, &geom, t);
    }

    let empty_video_frame = layer.video.as_ref().filter(|v| !v.is_empty()).is_some_and(|v| {
        let at = frame.min(v.len().saturating_sub(1));
        let cur_cid = v.effective_cel_at(at).unwrap_or(photocraft_doc::VideoData::EMPTY);
        !crate::panels::timeline_ui::is_drawn_cel(Some(v), cur_cid)
    });
    let mode_tag = if app.ui.timeline.layer_motion_ui.auto_key { "AUTO-KEY" } else { "PREVIEW" };
    let layer_name = sanitize_ascii_truncated(&layer.name, 20);
    let empty_suffix = if empty_video_frame { " [EMPTY FRAME]" } else { "" };
    let label = format!("LAYER MOTION: {layer_name} ({mode_tag}){empty_suffix}");
    let text_col = if empty_video_frame { t.warning } else { t.accent_text };
    let border_col = if empty_video_frame { t.warning } else { t.accent };
    let label_g = painter.layout_no_wrap(label, crate::theme::semibold(10.5), text_col);
    let bar_w = (label_g.size().x + 68.0).clamp(210.0, (canvas_rect.width() - 24.0).max(210.0));
    let bar_rect = Rect::from_center_size(pos2(canvas_rect.center().x, canvas_rect.top() + 20.0), vec2(bar_w, 24.0));

    painter.rect_filled(bar_rect, CornerRadius::from(4.0), t.card);
    painter.rect_stroke(bar_rect, CornerRadius::from(4.0), Stroke::new(1.5, border_col), egui::StrokeKind::Inside);
    painter.galley(pos2(bar_rect.left() + 10.0, bar_rect.center().y - label_g.size().y * 0.5), label_g, text_col);

    let mut collect = BannerCollect::default();
    let exit_rect = Rect::from_min_size(pos2(bar_rect.right() - 48.0, bar_rect.top() + 3.0), vec2(42.0, 18.0));
    let exit_resp = ui.interact(exit_rect, ui.make_persistent_id("lm-banner-exit"), Sense::click());
    painter.rect_filled(exit_rect, CornerRadius::from(3.0), if exit_resp.hovered() { t.accent } else { t.accent_soft });
    painter.rect_stroke(exit_rect, CornerRadius::from(3.0), Stroke::new(1.0, t.accent), egui::StrokeKind::Inside);
    painter.text(
        exit_rect.center(),
        egui::Align2::CENTER_CENTER,
        tl!("Exit"),
        egui::FontId::monospace(9.5),
        if exit_resp.hovered() { t.primary_text } else { t.accent_text },
    );
    if exit_resp.on_hover_text(tl!("Exit Layer Motion Edit on Canvas (Esc)")).clicked() {
        collect.exit = true;
    }

    let show_dirty = !app.ui.timeline.layer_motion_ui.auto_key
        && app
            .ui
            .timeline
            .layer_motion_live_preview
            .as_ref()
            .is_some_and(|p| p.doc_id == doc_id && p.layer_id == layer_id.0 && p.frame == frame && !p.dragging);
    let banner_union = if show_dirty {
        paint_dirty_strip(ui, painter, canvas_rect, bar_rect, frame, t, &mut collect)
    } else {
        bar_rect
    };
    app.ui.timeline.layer_motion_banner_rect = Some(banner_union);

    apply_banner_collect(app, doc_id, layer_id, frame, collect);
}

fn cursor_for_handle(handle: LayerMotionGizmoHandle, dragging: bool) -> CursorIcon {
    match handle {
        LayerMotionGizmoHandle::Pivot => CursorIcon::Crosshair,
        LayerMotionGizmoHandle::CornerScale(i) => {
            if i.is_multiple_of(2) {
                CursorIcon::ResizeNwSe
            } else {
                CursorIcon::ResizeNeSw
            }
        }
        LayerMotionGizmoHandle::EdgeScale(e) => {
            if e == 1 || e == 3 {
                CursorIcon::ResizeHorizontal
            } else {
                CursorIcon::ResizeVertical
            }
        }
        LayerMotionGizmoHandle::OuterRotate => {
            if dragging {
                CursorIcon::Grabbing
            } else {
                CursorIcon::Grab
            }
        }
        LayerMotionGizmoHandle::MoveBody => {
            if dragging {
                CursorIcon::Grabbing
            } else {
                CursorIcon::Move
            }
        }
    }
}

/// Returns a handle-specific cursor whenever the pointer hovers/drags a Motion Path handle,
/// keyframe diamond, Shift+Path segment, or Layer Motion Edit on Canvas gizmo.
pub(crate) fn layer_motion_owns_cursor(app: &PhotocraftApp, xf: &ViewXform, response: &egui::Response) -> Option<CursorIcon> {
    if let Some(drag) = &app.ui.timeline.motion_path_drag {
        return Some(match drag.kind {
            MotionPathDragKind::SpatialHandle { .. } => CursorIcon::Grabbing,
            MotionPathDragKind::Keyframe { .. } | MotionPathDragKind::WholePath { .. } => CursorIcon::Move,
        });
    }
    if let Some((_, layer_id, frame)) = motion_path_edit_ready(app)
        && let Some(hover) = response.hover_pos()
        && !app.ui.timeline.layer_motion_banner_rect.is_some_and(|r| r.contains(hover))
        && let Some(doc) = app.session.active().map(|s| &s.doc)
        && let Some(geom) = compute_motion_path_geom(app, doc, layer_id, frame, xf)
    {
        let shift = response.ctx.input(|i| i.modifiers.shift);
        if let Some(hit) = hit_test_motion_path_geom(hover, &geom, shift) {
            return Some(match hit {
                MotionPathHit::SpatialHandle { .. } => CursorIcon::Grab,
                MotionPathHit::Keyframe(_) | MotionPathHit::PathSegment => CursorIcon::Move,
            });
        }
    }
    let (_, layer_id, frame) = layer_motion_edit_ready(app)?;
    if let Some(drag) = &app.ui.timeline.layer_motion_gizmo_drag {
        return Some(cursor_for_handle(drag.handle, true));
    }
    let hover = response.hover_pos()?;
    if app.ui.timeline.layer_motion_banner_rect.is_some_and(|r| r.contains(hover)) {
        return Some(CursorIcon::Default);
    }
    let doc = &app.session.active()?.doc;
    let Some(geom) = compute_gizmo_geom(app, doc, layer_id, frame, xf) else {
        return Some(CursorIcon::Default);
    };
    Some(
        hit_test_layer_motion_gizmo(hover, geom.corners_scr, geom.edges_scr, geom.pivot_scr)
            .map_or(CursorIcon::Default, |h| cursor_for_handle(h, false)),
    )
}

// ----------------------------------------------------------------------------- on-canvas motion path

pub(crate) fn motion_path_display_target(app: &PhotocraftApp) -> Option<(u64, LayerId, usize)> {
    let tl = &app.ui.timeline;
    if !tl.layer_motion_ui.show_motion_path || tl.layer_motion_ui.rest_pose {
        return None;
    }
    let st = app.session.active()?;
    let doc = &st.doc;
    let layer_id = st.active_layer?;
    let layer = doc.layer(layer_id)?;
    let frame = doc.timeline.as_ref().map_or(0, |t| t.current);
    let eff = effective_layer_motion(app, doc, layer, frame);
    if !eff.enabled || eff.position_key_frames().len() < 2 {
        return None;
    }
    Some((doc.id.0, layer_id, frame))
}

fn motion_path_camera_view_affine(app: &PhotocraftApp, doc: &Document, layer_id: LayerId, frame: usize) -> Affine {
    if !app.ui.timeline.camera_view_active || doc.layer(layer_id).is_some_and(|l| l.ignore_camera) {
        return Affine::IDENTITY;
    }
    let Some(cam) = super::camera_overlay::active_camera_for_preview(doc, frame) else {
        return Affine::IDENTITY;
    };
    if !cam.enabled {
        return Affine::IDENTITY;
    }
    let fps = doc.timeline.as_ref().map_or(24.0, |t| t.fps);
    let pose = if app.ui.timeline.playing {
        cam.eval_at(frame)
    } else {
        super::camera_overlay::effective_edit_pose(app, cam, frame, fps)
    };
    pose.doc_from_viewport_affine(doc.size, doc.size)
        .inverse()
        .unwrap_or(Affine::IDENTITY)
}

fn motion_path_edit_ready(app: &PhotocraftApp) -> Option<(u64, LayerId, usize)> {
    let tl = &app.ui.timeline;
    if tl.playing
        || tl.layer_motion_ui.puppet_edit_on_canvas
        || tl.camera_edit_on_canvas
        || tl.anim_fx_ui.pin_brush_active
    {
        return None;
    }
    let (doc_id, layer_id, frame) = motion_path_display_target(app)?;
    let doc = &app.session.active()?.doc;
    let locks = doc.effective_locks(layer_id);
    if locks.all || locks.pixels {
        return None;
    }
    Some((doc_id, layer_id, frame))
}

fn resolve_motion_path_window(
    range: MotionPathRange,
    doc: &Document,
    cur_frame: usize,
    first_key: u32,
    last_key: u32,
) -> Option<(u32, u32)> {
    let (lo, hi) = match range {
        MotionPathRange::Window30 => {
            let c = cur_frame as u32;
            (c.saturating_sub(30).max(first_key), c.saturating_add(30).min(last_key))
        }
        MotionPathRange::WorkArea => {
            if let Some(tl) = doc.timeline.as_ref() {
                let w0 = (tl.work_start as u32).max(first_key);
                let w1 = (tl.work_end.saturating_sub(1) as u32).min(last_key);
                (w0, w1)
            } else {
                (first_key, last_key)
            }
        }
        MotionPathRange::AllKeys => (first_key, last_key),
    };
    (lo <= hi).then_some((lo, hi))
}

fn eval_motion_path_scr(
    doc: &Document,
    layer_id: LayerId,
    motion: &LayerMotion,
    pivot_local: [f32; 2],
    cam_view: &Affine,
    f: f64,
    xf: &ViewXform,
) -> Option<Pos2> {
    let pos = motion.eval_position_at_f64(f);
    let piv_parent = Point::new(f64::from(pivot_local[0]) + f64::from(pos[0]), f64::from(pivot_local[1]) + f64::from(pos[1]));
    let parent_world = layer_parent_world_affine(doc, layer_id, f.round().max(0.0) as usize).then(cam_view);
    let w = parent_world.apply(piv_parent);
    if !w.x.is_finite() || !w.y.is_finite() {
        return None;
    }
    let s = xf.to_screen(w.x as f32, w.y as f32);
    (s.x.is_finite() && s.y.is_finite()).then_some(s)
}

#[allow(clippy::too_many_arguments)]
fn build_selected_path_handles(
    doc: &Document,
    layer_id: LayerId,
    motion: &LayerMotion,
    pivot_local: [f32; 2],
    cam_view: &Affine,
    pos_frames: &[u32],
    sel_kf: u32,
    xf: &ViewXform,
) -> Vec<PathHandleGeom> {
    let Ok(sel_idx) = pos_frames.binary_search(&sel_kf) else {
        return Vec::new();
    };
    let h = motion.spatial_handles.get(&sel_kf).copied().unwrap_or_default();
    let cur_pos = motion.eval_position_at_f64(f64::from(sel_kf));
    let anchor_parent = [
        f64::from(pivot_local[0]) + f64::from(cur_pos[0]),
        f64::from(pivot_local[1]) + f64::from(cur_pos[1]),
    ];
    let parent_world = layer_parent_world_affine(doc, layer_id, sel_kf as usize).then(cam_view);
    let aw = parent_world.apply(Point::new(anchor_parent[0], anchor_parent[1]));
    let anchor_scr = xf.to_screen(aw.x as f32, aw.y as f32);
    if !anchor_scr.x.is_finite() || !anchor_scr.y.is_finite() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(2);
    let mut push_side = |is_out: bool, raw_tan: [f32; 2], neighbor: Option<u32>| {
        let non_zero = raw_tan[0].abs() >= 1e-4 || raw_tan[1].abs() >= 1e-4;
        let (tan, is_stub) = if non_zero {
            (raw_tan, false)
        } else if let Some(nkf) = neighbor {
            let np = motion.eval_position_at_f64(f64::from(nkf));
            let dx = np[0] - cur_pos[0];
            let dy = np[1] - cur_pos[1];
            if dx.hypot(dy) <= 4.0 {
                return;
            }
            ([dx * 0.25, dy * 0.25], true)
        } else {
            return;
        };
        let tip_w = parent_world.apply(Point::new(anchor_parent[0] + f64::from(tan[0]), anchor_parent[1] + f64::from(tan[1])));
        let tip_scr = xf.to_screen(tip_w.x as f32, tip_w.y as f32);
        if tip_scr.x.is_finite() && tip_scr.y.is_finite() {
            out.push(PathHandleGeom {
                frame: sel_kf,
                is_out,
                is_stub,
                anchor_scr,
                tip_scr,
                anchor_parent,
                parent_world,
            });
        }
    };
    push_side(false, h.in_tan, sel_idx.checked_sub(1).and_then(|i| pos_frames.get(i).copied()));
    push_side(true, h.out_tan, pos_frames.get(sel_idx + 1).copied());
    out
}

fn compute_motion_path_geom(
    app: &PhotocraftApp,
    doc: &Document,
    layer_id: LayerId,
    frame: usize,
    xf: &ViewXform,
) -> Option<MotionPathGeom> {
    let layer = doc.layer(layer_id)?;
    let effective_motion = effective_layer_motion(app, doc, layer, frame);
    if !effective_motion.enabled {
        return None;
    }
    let pos_frames = effective_motion.position_key_frames();
    let (Some(&first_key), Some(&last_key)) = (pos_frames.first(), pos_frames.last()) else {
        return None;
    };
    if pos_frames.len() < 2 {
        return None;
    }
    let (lo, hi) = resolve_motion_path_window(app.ui.timeline.layer_motion_ui.motion_path_range, doc, frame, first_key, last_key)?;
    let canvas_bounds = doc.bounds();
    let default_pivot = photocraft_compose::default_layer_pivot(layer, canvas_bounds);
    let pivot_local = effective_motion.pivot.unwrap_or([default_pivot[0] as f32, default_pivot[1] as f32]);

    let cam_view = motion_path_camera_view_affine(app, doc, layer_id, frame);
    let span = hi.saturating_sub(lo);
    let stride = span.saturating_add(1).div_ceil(MAX_PATH_DOTS).max(1);
    let sub_steps = stride == 1 && span <= 120 && !effective_motion.spatial_handles.is_empty();
    let mut polyline_scr = Vec::new();
    let mut dots_scr = Vec::new();

    let mut f = lo;
    loop {
        if let Some(pt) = eval_motion_path_scr(doc, layer_id, &effective_motion, pivot_local, &cam_view, f64::from(f), xf) {
            polyline_scr.push(pt);
            if pos_frames.binary_search(&f).is_err() && dots_scr.len() < MAX_PATH_DOTS as usize {
                dots_scr.push(pt);
            }
        }
        if sub_steps && f < hi {
            for frac in [0.25_f64, 0.5, 0.75] {
                if let Some(pt) = eval_motion_path_scr(doc, layer_id, &effective_motion, pivot_local, &cam_view, f64::from(f) + frac, xf) {
                    polyline_scr.push(pt);
                }
            }
        }
        if f >= hi {
            break;
        }
        f = f.saturating_add(stride).min(hi);
    }

    let mut keys_scr = Vec::new();
    for &kf in &pos_frames {
        if (lo..=hi).contains(&kf)
            && let Some(pt) = eval_motion_path_scr(doc, layer_id, &effective_motion, pivot_local, &cam_view, f64::from(kf), xf)
        {
            keys_scr.push((kf, pt));
        }
    }

    let handles = app
        .ui
        .timeline
        .layer_motion_ui
        .selected_path_key_frame
        .filter(|kf| (lo..=hi).contains(kf))
        .map_or_else(Vec::new, |sel_kf| {
            build_selected_path_handles(doc, layer_id, &effective_motion, pivot_local, &cam_view, &pos_frames, sel_kf, xf)
        });
    let cur_parent_world = layer_parent_world_affine(doc, layer_id, frame).then(&cam_view);
    Some(MotionPathGeom {
        effective_motion,
        polyline_scr,
        dots_scr,
        keys_scr,
        handles,
        cur_parent_world,
    })
}

/// Zoom-independent logical-px hit test for on-canvas Motion Path with strict priority:
/// `SpatialHandle (<= 9 px) -> Keyframe diamond (<= 10 px) -> Shift+Path segment (<= 8 px)`.
pub(crate) fn hit_test_motion_path(
    pointer_scr: Pos2,
    handles: &[(u32, bool, Pos2)],
    diamonds: &[(u32, Pos2)],
    polyline: &[Pos2],
    shift_held: bool,
) -> Option<MotionPathHit> {
    if !pointer_scr.x.is_finite() || !pointer_scr.y.is_finite() {
        return None;
    }
    let mut best_handle: Option<(u32, bool, f32)> = None;
    for &(frame, is_out, pt) in handles {
        let d = pointer_scr.distance(pt);
        if d <= PATH_HANDLE_HIT_PX && best_handle.is_none_or(|(_, _, bd)| d < bd) {
            best_handle = Some((frame, is_out, d));
        }
    }
    if let Some((frame, is_out, _)) = best_handle {
        return Some(MotionPathHit::SpatialHandle { frame, is_out });
    }
    let mut best_key: Option<(u32, f32)> = None;
    for &(frame, pt) in diamonds {
        let d = pointer_scr.distance(pt);
        if d <= PATH_KEY_HIT_PX && best_key.is_none_or(|(_, bd)| d < bd) {
            best_key = Some((frame, d));
        }
    }
    if let Some((frame, _)) = best_key {
        return Some(MotionPathHit::Keyframe(frame));
    }
    if shift_held {
        for win in polyline.windows(2) {
            if let [a, b] = *win
                && dist_to_segment(pointer_scr, a, b) <= PATH_SEG_HIT_PX
            {
                return Some(MotionPathHit::PathSegment);
            }
        }
    }
    None
}

fn hit_test_motion_path_geom(pointer_scr: Pos2, geom: &MotionPathGeom, shift_held: bool) -> Option<MotionPathHit> {
    let handles: Vec<(u32, bool, Pos2)> = geom.handles.iter().map(|h| (h.frame, h.is_out, h.tip_scr)).collect();
    hit_test_motion_path(pointer_scr, &handles, &geom.keys_scr, &geom.polyline_scr, shift_held)
}

fn motion_path_menu_ids(doc_id: u64, layer_id: LayerId) -> (egui::Id, egui::Id) {
    let menu_id = egui::Id::unique(("motion-path-kf-ctx-menu", doc_id, layer_id.0));
    (menu_id, menu_id.with("state"))
}

fn handle_motion_path_context_menu(
    app: &mut PhotocraftApp,
    ui: &egui::Ui,
    doc_id: u64,
    layer_id: LayerId,
    geom: &MotionPathGeom,
) {
    let (menu_id, state_id) = motion_path_menu_ids(doc_id, layer_id);
    if app.ui.timeline.playing || app.ui.timeline.motion_path_drag.is_some() {
        ui.ctx().data_mut(|d| d.remove::<(u32, Pos2)>(state_id));
        return;
    }
    if ui.input(|i| i.pointer.secondary_clicked())
        && let Some(pos) = ui.input(|i| i.pointer.interact_pos())
        && let Some(MotionPathHit::Keyframe(kf)) = hit_test_motion_path_geom(pos, geom, false)
    {
        app.ui.canvas_tool_menu = None;
        app.ui.timeline.layer_motion_ui.selected_path_key_frame = Some(kf);
        ui.ctx().data_mut(|d| d.insert_temp(state_id, (kf, pos)));
        crate::canvas_popup::mark_open(ui.ctx(), menu_id);
    }
    let Some((kf, menu_pos)) = ui.ctx().data(|d| d.get_temp::<(u32, Pos2)>(state_id)) else {
        return;
    };
    let cur_interp = geom
        .effective_motion
        .track(AnimChannelId::PosX)
        .and_then(|tr| tr.key_at(kf))
        .or_else(|| geom.effective_motion.track(AnimChannelId::PosY).and_then(|tr| tr.key_at(kf)))
        .map(|k| k.interp);
    let mut cmds: Vec<(&'static str, Value)> = Vec::new();
    let mut item_clicked = false;
    let area = egui::Area::new(menu_id)
        .order(egui::Order::Foreground)
        .fixed_pos(menu_pos)
        .show(ui.ctx(), |ui| {
            egui::Frame::popup(ui.style()).show(ui, |ui| {
                ui.set_min_width(160.0);
                for (label, mode_id, variant) in [
                    ("Auto", "auto", CameraInterp::Auto),
                    ("Hold", "hold", CameraInterp::Hold),
                    ("Linear", "linear", CameraInterp::Linear),
                    ("Ease In", "easeIn", CameraInterp::EaseIn),
                    ("Ease Out", "easeOut", CameraInterp::EaseOut),
                    ("Ease In-Out", "easeInOut", CameraInterp::EaseInOut),
                ] {
                    if ui.selectable_label(cur_interp == Some(variant), tl!(label)).clicked() {
                        cmds.push((
                            "animation.motion.setInterp",
                            json!({
                                "layer": layer_id.0,
                                "frames": [kf],
                                "channels": ["posX", "posY"],
                                "interp": mode_id,
                            }),
                        ));
                        item_clicked = true;
                    }
                }
                ui.separator();
                if ui.button(tl!("Reset Spatial Handles")).clicked() {
                    cmds.push((
                        "animation.motion.setSpatialHandle",
                        json!({ "layer": layer_id.0, "frame": kf, "clear": true }),
                    ));
                    item_clicked = true;
                }
                if ui.button(tl!("Delete Keyframe")).clicked() {
                    cmds.push((
                        "animation.motion.deleteKey",
                        json!({ "layer": layer_id.0, "frames": [kf], "channels": ["posX", "posY"] }),
                    ));
                    item_clicked = true;
                }
            });
        });
    let esc = ui.input(|i| i.key_pressed(egui::Key::Escape));
    if item_clicked || esc || crate::canvas_popup::outside_pressed(ui.ctx(), menu_id, area.response.rect) {
        ui.ctx().data_mut(|d| d.remove::<(u32, Pos2)>(state_id));
    }
    for (cmd, params) in cmds {
        app.ui.timeline.layer_motion_live_preview = None;
        if let Err(err) = app.run(cmd, params) {
            app.ui.status = err;
            app.ui.status_error = true;
        }
    }
}

fn paint_motion_path_overlay(
    app: &mut PhotocraftApp,
    ui: &egui::Ui,
    painter: &egui::Painter,
    xf: &ViewXform,
    doc: &Document,
    t: &Tokens,
) {
    let Some((doc_id, layer_id, frame)) = motion_path_display_target(app) else {
        return;
    };
    if doc.id.0 != doc_id {
        return;
    }
    let Some(geom) = compute_motion_path_geom(app, doc, layer_id, frame, xf) else {
        return;
    };
    let line_col = t.accent.gamma_multiply(0.65);
    if geom.polyline_scr.len() >= 2 {
        painter.add(egui::Shape::line(geom.polyline_scr.clone(), Stroke::new(1.5, line_col)));
    }
    let dot_col = t.accent_text.gamma_multiply(0.85);
    for &dot in &geom.dots_scr {
        painter.circle_filled(dot, 2.0, dot_col);
    }
    let cur_u32 = frame as u32;
    let sel_kf = app.ui.timeline.layer_motion_ui.selected_path_key_frame;
    for &(kf, pt) in &geom.keys_scr {
        let is_cur = kf == cur_u32;
        let is_sel = sel_kf == Some(kf);
        let r = 5.0;
        let diamond = vec![pos2(pt.x, pt.y - r), pos2(pt.x + r, pt.y), pos2(pt.x, pt.y + r), pos2(pt.x - r, pt.y)];
        let (fill, stroke) = if is_sel {
            (t.warning, Stroke::new(1.4, t.card))
        } else if is_cur {
            (t.accent, Stroke::new(1.4, t.accent_text))
        } else {
            (t.card, Stroke::new(1.3, t.accent_text))
        };
        painter.add(egui::Shape::convex_polygon(diamond, fill, stroke));
    }
    for h in &geom.handles {
        if h.is_stub {
            paint_dashed_line(painter, h.anchor_scr, h.tip_scr, Stroke::new(1.0, t.text_dim.gamma_multiply(0.65)));
            painter.circle_filled(h.tip_scr, 4.0, t.card.gamma_multiply(0.85));
            painter.circle_stroke(h.tip_scr, 4.0, Stroke::new(1.1, t.text_dim));
        } else {
            painter.line_segment([h.anchor_scr, h.tip_scr], Stroke::new(1.2, t.warning));
            painter.circle_filled(h.tip_scr, 4.0, t.warning);
            painter.circle_stroke(h.tip_scr, 4.0, Stroke::new(1.1, t.card));
        }
    }
    if !app.ui.timeline.playing
        && app.ui.timeline.motion_path_drag.is_none()
        && let Some(hp) = ui.input(|i| i.pointer.hover_pos())
        && !app.ui.timeline.layer_motion_banner_rect.is_some_and(|r| r.contains(hp))
        && matches!(hit_test_motion_path_geom(hp, &geom, true), Some(MotionPathHit::PathSegment))
    {
        let hint = tl!("Shift+Drag path to move all keys");
        let g = painter.layout_no_wrap(hint.to_string(), egui::FontId::proportional(10.0), t.text_dim);
        let pill = Rect::from_min_size(hp + vec2(12.0, -20.0), g.size() + vec2(10.0, 6.0));
        painter.rect_filled(pill, CornerRadius::from(3.0), t.card.gamma_multiply(0.92));
        painter.rect_stroke(pill, CornerRadius::from(3.0), Stroke::new(1.0, t.field_border), egui::StrokeKind::Inside);
        painter.galley(pill.min + vec2(5.0, 3.0), g, t.text_dim);
    }
    if motion_path_edit_ready(app).is_some() {
        handle_motion_path_context_menu(app, ui, doc_id, layer_id, &geom);
    }
}

/// Updates an active [`MotionPathDrag`] from document-space pointer `cur_doc` and modifiers.
/// Mirrors opposite spatial Bezier handles unless `broken` is true or `Alt` is held (which sets `broken = true`).
pub(crate) fn compute_motion_path_drag(drag: &mut MotionPathDrag, cur_doc: [f64; 2], mods: Modifiers) -> bool {
    if !cur_doc[0].is_finite() || !cur_doc[1].is_finite() {
        return false;
    }
    let cur_parent = drag.parent_inv.apply(Point::new(cur_doc[0], cur_doc[1]));
    if !cur_parent.x.is_finite() || !cur_parent.y.is_finite() {
        return false;
    }
    match &mut drag.kind {
        MotionPathDragKind::SpatialHandle {
            is_out,
            anchor_parent,
            start_handle,
            current_handle,
            ..
        } => {
            let tx = ((cur_parent.x - anchor_parent[0]) as f32).clamp(-MAX_MOTION_OFFSET_PX, MAX_MOTION_OFFSET_PX);
            let ty = ((cur_parent.y - anchor_parent[1]) as f32).clamp(-MAX_MOTION_OFFSET_PX, MAX_MOTION_OFFSET_PX);
            if mods.alt {
                current_handle.broken = true;
            }
            if *is_out {
                current_handle.out_tan = [tx, ty];
                if !current_handle.broken {
                    current_handle.in_tan = [-tx, -ty];
                }
            } else {
                current_handle.in_tan = [tx, ty];
                if !current_handle.broken {
                    current_handle.out_tan = [-tx, -ty];
                }
            }
            if current_handle != start_handle {
                drag.moved = true;
            }
        }
        MotionPathDragKind::Keyframe { start_pos, current_pos, .. } => {
            let raw_dx = cur_parent.x - drag.start_pointer_parent[0];
            let raw_dy = cur_parent.y - drag.start_pointer_parent[1];
            let nx = (f64::from(start_pos[0]) + raw_dx) as f32;
            let ny = (f64::from(start_pos[1]) + raw_dy) as f32;
            if nx.is_finite() && ny.is_finite() {
                current_pos[0] = nx.clamp(-MAX_MOTION_OFFSET_PX, MAX_MOTION_OFFSET_PX);
                current_pos[1] = ny.clamp(-MAX_MOTION_OFFSET_PX, MAX_MOTION_OFFSET_PX);
                if (current_pos[0] - start_pos[0]).abs() > 1e-4 || (current_pos[1] - start_pos[1]).abs() > 1e-4 {
                    drag.moved = true;
                }
            }
        }
        MotionPathDragKind::WholePath { dx, dy } => {
            let raw_dx = (cur_parent.x - drag.start_pointer_parent[0]) as f32;
            let raw_dy = (cur_parent.y - drag.start_pointer_parent[1]) as f32;
            if raw_dx.is_finite() && raw_dy.is_finite() {
                *dx = raw_dx.clamp(-MAX_MOTION_OFFSET_PX, MAX_MOTION_OFFSET_PX);
                *dy = raw_dy.clamp(-MAX_MOTION_OFFSET_PX, MAX_MOTION_OFFSET_PX);
                if dx.abs() > 1e-4 || dy.abs() > 1e-4 {
                    drag.moved = true;
                }
            }
        }
    }
    true
}

fn shift_motion_preview_positions(motion: &mut LayerMotion, dx: f32, dy: f32) {
    let has_x = motion.track(AnimChannelId::PosX).is_some_and(|t| !t.is_empty());
    let has_y = motion.track(AnimChannelId::PosY).is_some_and(|t| !t.is_empty());
    if has_x {
        if let Some(tx) = motion.track_mut(AnimChannelId::PosX) {
            for k in &mut tx.keys {
                k.value = (k.value + dx).clamp(-MAX_MOTION_OFFSET_PX, MAX_MOTION_OFFSET_PX);
            }
        }
        if !has_y && dy.abs() >= 1e-6 {
            let keys: Vec<ScalarKey> = motion.track(AnimChannelId::PosX).map(|t| t.keys.clone()).unwrap_or_default();
            for k in keys {
                motion.set_key(AnimChannelId::PosY, ScalarKey { value: dy, ..k });
            }
        }
    }
    if has_y {
        if let Some(ty) = motion.track_mut(AnimChannelId::PosY) {
            for k in &mut ty.keys {
                k.value = (k.value + dy).clamp(-MAX_MOTION_OFFSET_PX, MAX_MOTION_OFFSET_PX);
            }
        }
        if !has_x && dx.abs() >= 1e-6 {
            let keys: Vec<ScalarKey> = motion.track(AnimChannelId::PosY).map(|t| t.keys.clone()).unwrap_or_default();
            for k in keys {
                motion.set_key(AnimChannelId::PosX, ScalarKey { value: dx, ..k });
            }
        }
    }
}

fn build_motion_path_preview(drag: &MotionPathDrag) -> LayerMotion {
    let mut motion = drag.base_motion.clone();
    motion.enabled = true;
    match drag.kind {
        MotionPathDragKind::SpatialHandle { key_frame, current_handle, .. } => {
            if current_handle.is_zero() {
                motion.spatial_handles.remove(&key_frame);
            } else {
                motion.spatial_handles.insert(key_frame, current_handle);
            }
        }
        MotionPathDragKind::Keyframe { key_frame, current_pos, .. } => {
            for (ch, val) in [(AnimChannelId::PosX, current_pos[0]), (AnimChannelId::PosY, current_pos[1])] {
                let existing = motion.track(ch).and_then(|t| t.key_at(key_frame)).copied();
                let (interp, breakdown) = existing.map_or((CameraInterp::Linear, false), |k| (k.interp, k.breakdown));
                motion.set_key(ch, ScalarKey { frame: key_frame, value: val, interp, breakdown });
            }
        }
        MotionPathDragKind::WholePath { dx, dy } => {
            shift_motion_preview_positions(&mut motion, dx, dy);
        }
    }
    motion.sanitize();
    motion
}

fn commit_motion_path_drag(app: &mut PhotocraftApp, drag: MotionPathDrag) {
    if !drag.moved {
        app.ui.timeline.layer_motion_live_preview = drag.pre_drag_preview;
        return;
    }
    app.ui.timeline.layer_motion_live_preview = None;
    let res = match drag.kind {
        MotionPathDragKind::SpatialHandle { key_frame, current_handle, .. } => {
            if current_handle.is_zero() {
                app.run(
                    "animation.motion.setSpatialHandle",
                    json!({ "layer": drag.layer_id, "frame": key_frame, "clear": true }),
                )
            } else {
                app.run(
                    "animation.motion.setSpatialHandle",
                    json!({
                        "layer": drag.layer_id,
                        "frame": key_frame,
                        "inTan": current_handle.in_tan,
                        "outTan": current_handle.out_tan,
                        "broken": current_handle.broken,
                    }),
                )
            }
        }
        MotionPathDragKind::Keyframe { key_frame, current_pos, .. } => app.run(
            "animation.motion.setKey",
            json!({
                "layer": drag.layer_id,
                "frame": key_frame,
                "channels": { "posX": current_pos[0], "posY": current_pos[1] },
            }),
        ),
        MotionPathDragKind::WholePath { dx, dy } => app.run(
            "animation.motion.shiftPositionPath",
            json!({ "layer": drag.layer_id, "dx": dx, "dy": dy }),
        ),
    };
    if let Err(err) = res {
        app.ui.status = err;
        app.ui.status_error = true;
    }
}

fn handle_active_motion_path_drag(
    app: &mut PhotocraftApp,
    ctx: &egui::Context,
    response: &egui::Response,
    xf: &ViewXform,
    mods: Modifiers,
) -> bool {
    let Some((doc_id, layer_id, frame)) = motion_path_edit_ready(app) else {
        if let Some(drag) = app.ui.timeline.motion_path_drag.take() {
            app.ui.timeline.layer_motion_live_preview = drag.pre_drag_preview;
        }
        return false;
    };
    let stale = app
        .ui
        .timeline
        .motion_path_drag
        .as_ref()
        .is_some_and(|d| d.doc_id != doc_id || d.layer_id != layer_id.0 || d.frame != frame);
    if stale {
        app.ui.timeline.motion_path_drag = None;
        return false;
    }
    if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        if let Some(drag) = app.ui.timeline.motion_path_drag.take() {
            app.ui.timeline.layer_motion_live_preview = drag.pre_drag_preview;
            ctx.request_repaint();
        }
        return true;
    }
    if response.drag_stopped() || !ctx.input(|i| i.pointer.primary_down()) {
        if let Some(drag) = app.ui.timeline.motion_path_drag.take() {
            commit_motion_path_drag(app, drag);
            ctx.request_repaint();
        }
        return true;
    }
    let Some(cur_scr) = response.interact_pointer_pos().or_else(|| ctx.input(|i| i.pointer.latest_pos())) else {
        return true;
    };
    let cur_doc = xf.to_doc(cur_scr);
    let preview = app.ui.timeline.motion_path_drag.as_mut().and_then(|drag| {
        compute_motion_path_drag(drag, cur_doc, mods).then(|| LayerMotionLivePreview {
            doc_id,
            layer_id: layer_id.0,
            frame,
            motion: build_motion_path_preview(drag),
            dragging: true,
        })
    });
    if let Some(p) = preview {
        app.ui.timeline.layer_motion_live_preview = Some(p);
        ctx.request_repaint();
    }
    true
}

fn start_motion_path_drag_for_hit(
    app: &mut PhotocraftApp,
    doc: &Document,
    target: (u64, LayerId, usize),
    hit: MotionPathHit,
    geom: &MotionPathGeom,
    start_doc: [f64; 2],
) -> Option<MotionPathDrag> {
    let (doc_id, layer_id, frame) = target;
    let (parent_world, kind) = match hit {
        MotionPathHit::SpatialHandle { frame: kf, is_out } => {
            let hg = geom.handles.iter().find(|h| h.frame == kf && h.is_out == is_out)?;
            let start_handle = geom.effective_motion.spatial_handles.get(&kf).copied().unwrap_or_default();
            (
                hg.parent_world,
                MotionPathDragKind::SpatialHandle {
                    key_frame: kf,
                    is_out,
                    anchor_parent: hg.anchor_parent,
                    start_handle,
                    current_handle: start_handle,
                },
            )
        }
        MotionPathHit::Keyframe(kf) => {
            app.ui.timeline.layer_motion_ui.selected_path_key_frame = Some(kf);
            let start_pos = geom.effective_motion.eval_position_at_f64(f64::from(kf));
            let cam_view = motion_path_camera_view_affine(app, doc, layer_id, frame);
            (
                layer_parent_world_affine(doc, layer_id, kf as usize).then(&cam_view),
                MotionPathDragKind::Keyframe { key_frame: kf, start_pos, current_pos: start_pos },
            )
        }
        MotionPathHit::PathSegment => (geom.cur_parent_world, MotionPathDragKind::WholePath { dx: 0.0, dy: 0.0 }),
    };
    let parent_inv = parent_world.inverse()?;
    let start_parent = parent_inv.apply(Point::new(start_doc[0], start_doc[1]));
    if !start_parent.x.is_finite() || !start_parent.y.is_finite() {
        return None;
    }
    Some(MotionPathDrag {
        doc_id,
        layer_id: layer_id.0,
        frame,
        kind,
        base_motion: geom.effective_motion.clone(),
        pre_drag_preview: app.ui.timeline.layer_motion_live_preview.clone(),
        parent_inv,
        start_pointer_parent: [start_parent.x, start_parent.y],
        moved: false,
    })
}

fn handle_motion_path_pointer_start(
    app: &mut PhotocraftApp,
    ctx: &egui::Context,
    response: &egui::Response,
    xf: &ViewXform,
    mods: Modifiers,
) -> bool {
    let Some(target) = motion_path_edit_ready(app) else {
        return false;
    };
    if egui::Popup::is_any_open(ctx) {
        return false;
    }
    let (_, layer_id, frame) = target;
    let Some(doc_arc) = app.session.active().map(|s| s.doc.clone()) else {
        return false;
    };
    let Some(geom) = compute_motion_path_geom(app, &doc_arc, layer_id, frame, xf) else {
        return false;
    };

    if response.double_clicked_by(PointerButton::Primary)
        && let Some(p) = response.interact_pointer_pos().or_else(|| ctx.input(|i| i.pointer.latest_pos()))
        && !app.ui.timeline.layer_motion_banner_rect.is_some_and(|r| r.contains(p))
        && let Some(MotionPathHit::SpatialHandle { frame: kf, .. }) = hit_test_motion_path_geom(p, &geom, false)
    {
        app.ui.timeline.layer_motion_live_preview = None;
        if let Err(err) = app.run(
            "animation.motion.setSpatialHandle",
            json!({ "layer": layer_id.0, "frame": kf, "clear": true }),
        ) {
            app.ui.status = err;
            app.ui.status_error = true;
        }
        ctx.request_repaint();
        return true;
    }

    if response.drag_started_by(PointerButton::Primary)
        && let Some(start_scr) = ctx.input(|i| i.pointer.press_origin()).or_else(|| response.interact_pointer_pos())
        && !app.ui.timeline.layer_motion_banner_rect.is_some_and(|r| r.contains(start_scr))
        && let Some(hit) = hit_test_motion_path_geom(start_scr, &geom, mods.shift)
        && let Some(mut drag) = start_motion_path_drag_for_hit(app, &doc_arc, target, hit, &geom, xf.to_doc(start_scr))
    {
        if let Some(cur_scr) = response.interact_pointer_pos().or_else(|| ctx.input(|i| i.pointer.latest_pos()))
            && compute_motion_path_drag(&mut drag, xf.to_doc(cur_scr), mods)
            && drag.moved
        {
            app.ui.timeline.layer_motion_live_preview = Some(LayerMotionLivePreview {
                doc_id: target.0,
                layer_id: layer_id.0,
                frame,
                motion: build_motion_path_preview(&drag),
                dragging: true,
            });
        }
        app.ui.timeline.motion_path_drag = Some(drag);
        ctx.request_repaint();
        return true;
    }

    if response.clicked_by(PointerButton::Primary)
        && let Some(p) = response.interact_pointer_pos().or_else(|| ctx.input(|i| i.pointer.latest_pos()))
        && !app.ui.timeline.layer_motion_banner_rect.is_some_and(|r| r.contains(p))
        && let Some(MotionPathHit::Keyframe(kf)) = hit_test_motion_path_geom(p, &geom, false)
    {
        app.ui.timeline.layer_motion_ui.selected_path_key_frame = Some(kf);
        ctx.request_repaint();
        return true;
    }

    if ctx.input(|i| i.pointer.primary_pressed())
        && let Some(p) = ctx
            .input(|i| i.pointer.press_origin().or_else(|| i.pointer.latest_pos()))
            .or_else(|| response.interact_pointer_pos())
        && !app.ui.timeline.layer_motion_banner_rect.is_some_and(|r| r.contains(p))
        && hit_test_motion_path_geom(p, &geom, mods.shift).is_some()
    {
        return true;
    }

    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rotated_scaled_quad(center: Pos2, half_w: f32, half_h: f32, deg: f32) -> ([Pos2; 4], [Pos2; 4]) {
        let (s, c) = deg.to_radians().sin_cos();
        let xform = |lx: f32, ly: f32| pos2(center.x + lx * c - ly * s, center.y + lx * s + ly * c);
        let corners = [
            xform(-half_w, -half_h),
            xform(half_w, -half_h),
            xform(half_w, half_h),
            xform(-half_w, half_h),
        ];
        let edges = [
            xform(0.0, -half_h),
            xform(half_w, 0.0),
            xform(0.0, half_h),
            xform(-half_w, 0.0),
        ];
        (corners, edges)
    }

    fn make_drag(handle: LayerMotionGizmoHandle, pose: LayerTransformPose, pivot: [f32; 2], parent_inv: Affine, start_ptr_parent: [f64; 2]) -> LayerMotionGizmoDrag {
        let p_dest = [f64::from(pivot[0]) + f64::from(pose.pos_x), f64::from(pivot[1]) + f64::from(pose.pos_y)];
        let prev_angle_rad = (start_ptr_parent[1] - p_dest[1]).atan2(start_ptr_parent[0] - p_dest[0]);
        LayerMotionGizmoDrag {
            doc_id: 1,
            layer_id: 1,
            frame: 0,
            handle,
            start_pose: pose,
            current_pose: pose,
            start_pivot: pivot,
            current_pivot: pivot,
            base_motion: LayerMotion::default(),
            pre_drag_preview: None,
            parent_inv,
            start_pointer_parent: start_ptr_parent,
            prev_angle_rad,
            accum_rot_deg: 0.0,
            moved: false,
        }
    }

    #[test]
    fn hit_test_priority_prefers_pivot_then_corners_edges_outer_rotate_then_body() {
        let center = pos2(300.0, 200.0);
        let (corners, edges) = rotated_scaled_quad(center, 90.0, 50.0, 30.0);

        // 1. Pivot wins even when positioned directly on top of a corner.
        assert_eq!(
            hit_test_layer_motion_gizmo(corners[0] + vec2(2.0, 1.0), corners, edges, corners[0]),
            Some(LayerMotionGizmoHandle::Pivot)
        );
        // Pivot wins even when placed on an edge midpoint.
        assert_eq!(
            hit_test_layer_motion_gizmo(edges[1] + vec2(1.0, -2.0), corners, edges, edges[1]),
            Some(LayerMotionGizmoHandle::Pivot)
        );

        // 2. Corners win within <= 10 px when pivot is at center.
        for (i, &c) in corners.iter().enumerate() {
            assert_eq!(
                hit_test_layer_motion_gizmo(c + vec2(3.0, -3.0), corners, edges, center),
                Some(LayerMotionGizmoHandle::CornerScale(i))
            );
        }

        // 3. Edge midpoints win within <= 9 px.
        for (i, &e) in edges.iter().enumerate() {
            assert_eq!(
                hit_test_layer_motion_gizmo(e + vec2(2.0, 2.0), corners, edges, center),
                Some(LayerMotionGizmoHandle::EdgeScale(i))
            );
        }

        // 4. OuterRotate wins outside the quad within 24 px of an edge or 28 px of a corner.
        let out_edge = edges[0] + (edges[0] - center).normalized() * 16.0;
        assert_eq!(
            hit_test_layer_motion_gizmo(out_edge, corners, edges, center),
            Some(LayerMotionGizmoHandle::OuterRotate)
        );
        let out_corner = corners[2] + (corners[2] - center).normalized() * 20.0;
        assert_eq!(
            hit_test_layer_motion_gizmo(out_corner, corners, edges, center),
            Some(LayerMotionGizmoHandle::OuterRotate)
        );
        // Far outside returns None.
        let far_out = corners[2] + (corners[2] - center).normalized() * 60.0;
        assert_eq!(hit_test_layer_motion_gizmo(far_out, corners, edges, center), None);

        // 5. Interior away from pivot/corners/edges returns MoveBody.
        let interior = center + (corners[0] - center) * 0.4;
        assert_eq!(
            hit_test_layer_motion_gizmo(interior, corners, edges, center),
            Some(LayerMotionGizmoHandle::MoveBody)
        );
    }

    fn assert_move_and_scale_drag_math() {
        let base_pose = LayerTransformPose::default();
        let pivot = [100.0, 100.0];

        // MoveBody free & Shift axis lock.
        let mut mv = make_drag(LayerMotionGizmoHandle::MoveBody, base_pose, pivot, Affine::IDENTITY, [120.0, 110.0]);
        assert!(compute_layer_motion_drag(&mut mv, [155.0, 122.0], Modifiers::NONE, true));
        assert!((mv.current_pose.pos_x - 35.0).abs() < 1e-4);
        assert!((mv.current_pose.pos_y - 12.0).abs() < 1e-4);
        assert!(compute_layer_motion_drag(&mut mv, [155.0, 122.0], Modifiers::SHIFT, true));
        assert!((mv.current_pose.pos_x - 35.0).abs() < 1e-4);
        assert!(mv.current_pose.pos_y.abs() < 1e-4);

        // CornerScale proportional vs non-proportional.
        let mut sc = make_drag(LayerMotionGizmoHandle::CornerScale(2), base_pose, pivot, Affine::IDENTITY, [150.0, 150.0]);
        assert!(compute_layer_motion_drag(&mut sc, [200.0, 200.0], Modifiers::NONE, true));
        assert!((sc.current_pose.scale_x - 2.0).abs() < 1e-4);
        assert!((sc.current_pose.scale_y - 2.0).abs() < 1e-4);
        assert!(compute_layer_motion_drag(&mut sc, [200.0, 125.0], Modifiers::SHIFT, true));
        assert!((sc.current_pose.scale_x - 2.0).abs() < 1e-4);
        assert!((sc.current_pose.scale_y - 0.5).abs() < 1e-4);

        // Single-axis EdgeScale.
        let mut ex = make_drag(LayerMotionGizmoHandle::EdgeScale(1), base_pose, pivot, Affine::IDENTITY, [150.0, 100.0]);
        assert!(compute_layer_motion_drag(&mut ex, [225.0, 140.0], Modifiers::NONE, true));
        assert!((ex.current_pose.scale_x - 2.5).abs() < 1e-4);
        assert!((ex.current_pose.scale_y - 1.0).abs() < 1e-4);

        let mut ey = make_drag(LayerMotionGizmoHandle::EdgeScale(0), base_pose, pivot, Affine::IDENTITY, [100.0, 50.0]);
        assert!(compute_layer_motion_drag(&mut ey, [140.0, 25.0], Modifiers::NONE, true));
        assert!((ey.current_pose.scale_x - 1.0).abs() < 1e-4);
        assert!((ey.current_pose.scale_y - 1.5).abs() < 1e-4);
    }

    fn assert_rotate_pivot_and_parent_rig_math() {
        let base_pose = LayerTransformPose::default();
        let pivot = [100.0, 100.0];

        // Continuous >360 deg OuterRotate + Shift 15-deg snap.
        let mut rot = make_drag(LayerMotionGizmoHandle::OuterRotate, base_pose, pivot, Affine::IDENTITY, [200.0, 100.0]);
        for step in 1..=9 {
            let angle = f64::from(step) * 45.0_f64.to_radians();
            let px = 100.0 + 100.0 * angle.cos();
            let py = 100.0 + 100.0 * angle.sin();
            assert!(compute_layer_motion_drag(&mut rot, [px, py], Modifiers::NONE, true));
        }
        assert!((rot.current_pose.rotation - 405.0).abs() < 1e-3, "expected 405 deg unwrapped, got {}", rot.current_pose.rotation);
        let a_snap = (405.0_f64 + 6.0).to_radians();
        assert!(compute_layer_motion_drag(
            &mut rot,
            [100.0 + 100.0 * a_snap.cos(), 100.0 + 100.0 * a_snap.sin()],
            Modifiers::SHIFT,
            true,
        ));
        assert!((rot.current_pose.rotation - 405.0).abs() < 1e-3, "expected snap to 405 deg, got {}", rot.current_pose.rotation);

        // Pivot drag (glued 1:1 with Shift constraint).
        let mut piv = make_drag(LayerMotionGizmoHandle::Pivot, base_pose, pivot, Affine::IDENTITY, [100.0, 100.0]);
        assert!(compute_layer_motion_drag(&mut piv, [130.0, 110.0], Modifiers::NONE, true));
        assert!((piv.current_pivot[0] - 130.0).abs() < 1e-4);
        assert!((piv.current_pivot[1] - 110.0).abs() < 1e-4);
        assert!(compute_layer_motion_drag(&mut piv, [130.0, 110.0], Modifiers::SHIFT, true));
        assert!((piv.current_pivot[0] - 130.0).abs() < 1e-4);
        assert!((piv.current_pivot[1] - 100.0).abs() < 1e-4);

        // Parent Group Cutout Rig: rotated 90 deg + scaled 2x + translated (40, 20).
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({ "width": 200, "height": 200 })).expect("new doc");
        let child_reply = app.run("layer.new.layer", json!({ "name": "Child" })).expect("add child");
        let child_id = LayerId(child_reply.get("layer").and_then(Value::as_u64).expect("child id"));
        let group_reply = app.run("layer.groupLayers", json!({ "name": "RigGroup" })).expect("group child");
        let group_id = LayerId(group_reply.get("layer").and_then(Value::as_u64).expect("group id"));
        app.run(
            "animation.motion.setKey",
            json!({
                "layer": group_id.0,
                "frame": 0,
                "channels": { "posX": 40.0, "posY": 20.0, "scaleX": 2.0, "scaleY": 2.0, "rotation": 90.0 }
            }),
        )
        .expect("group motion");

        let doc = &app.session.active().expect("doc").doc;
        let parent_world = layer_parent_world_affine(doc, child_id, 0);
        let parent_inv = parent_world.inverse().expect("invertible parent rig");
        let start_doc = [120.0, 90.0];
        let end_doc = [150.0, 130.0];
        let start_parent = parent_inv.apply(Point::new(start_doc[0], start_doc[1]));
        let mut child_mv = make_drag(
            LayerMotionGizmoHandle::MoveBody,
            LayerTransformPose::default(),
            [100.0, 100.0],
            parent_inv,
            [start_parent.x, start_parent.y],
        );
        assert!(compute_layer_motion_drag(&mut child_mv, end_doc, Modifiers::NONE, true));
        let before_world = child_mv.start_pose.to_affine([100.0, 100.0]).then(&parent_world).apply(Point::new(100.0, 100.0));
        let after_world = child_mv.current_pose.to_affine([100.0, 100.0]).then(&parent_world).apply(Point::new(100.0, 100.0));
        assert!(((after_world.x - before_world.x) - (end_doc[0] - start_doc[0])).abs() < 1e-3);
        assert!(((after_world.y - before_world.y) - (end_doc[1] - start_doc[1])).abs() < 1e-3);
    }

    #[test]
    fn gizmo_drag_math_handles_move_scale_edge_rotate_pivot_and_parent_group_rig() {
        assert_move_and_scale_drag_math();
        assert_rotate_pivot_and_parent_rig_math();
    }

    #[test]
    fn gizmo_commit_auto_key_on_vs_off_undo_and_escape_priority() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({ "width": 128, "height": 128 })).expect("new doc");
        app.run("timeline.create", json!({ "duration": 10, "fps": 24.0 })).expect("timeline");
        let (doc_id, layer_id, undo_before) = {
            let st = app.session.active().expect("doc");
            (st.doc.id.0, st.active_layer.expect("layer"), st.history.entries().len())
        };

        // Auto-Key ON: single-axis EdgeScale commits 1 atomic Undo step with ONLY scaleX.
        app.ui.timeline.layer_motion_ui.auto_key = true;
        let mut edge_drag = make_drag(LayerMotionGizmoHandle::EdgeScale(1), LayerTransformPose::default(), [64.0, 64.0], Affine::IDENTITY, [96.0, 64.0]);
        edge_drag.doc_id = doc_id;
        edge_drag.layer_id = layer_id.0;
        edge_drag.frame = 0;
        assert!(compute_layer_motion_drag(&mut edge_drag, [128.0, 64.0], Modifiers::NONE, true));
        commit_layer_motion_gizmo_drag(&mut app, edge_drag);

        let st = app.session.active().expect("doc");
        assert_eq!(st.history.entries().len(), undo_before + 1, "Auto-Key ON must commit exactly 1 Undo step");
        let motion = st.doc.layer(layer_id).expect("layer").anim_motion.as_deref().expect("motion");
        assert!(motion.track(AnimChannelId::ScaleX).and_then(|t| t.key_at(0)).is_some());
        assert!(motion.track(AnimChannelId::ScaleY).is_none(), "EdgeScale(1) must not key ScaleY");
        assert!(motion.track(AnimChannelId::PosX).is_none(), "EdgeScale(1) must not key PosX");

        // Auto-Key OFF on an unkeyed frame: retains resting dragging: false preview -> is_preview_interactive_drag == false.
        app.run("timeline.setFrame", json!({ "frame": 4 })).expect("frame 4");
        app.ui.timeline.layer_motion_ui.auto_key = false;
        crate::panels::layer_motion_panel::set_edit_on_canvas(&mut app, true);
        let mut mv_drag = make_drag(LayerMotionGizmoHandle::MoveBody, LayerTransformPose::default(), [64.0, 64.0], Affine::IDENTITY, [64.0, 64.0]);
        mv_drag.doc_id = doc_id;
        mv_drag.layer_id = layer_id.0;
        mv_drag.frame = 4;
        assert!(compute_layer_motion_drag(&mut mv_drag, [84.0, 74.0], Modifiers::NONE, true));
        commit_layer_motion_gizmo_drag(&mut app, mv_drag);

        let resting = app.ui.timeline.layer_motion_live_preview.clone().expect("resting preview kept");
        assert!(!resting.dragging, "resting unkeyed preview must have dragging = false");
        assert!(
            !crate::canvas::camera_overlay::is_preview_interactive_drag(&app),
            "resting unkeyed preview must not hold Camera Monitor/PiP at half resolution"
        );

        // Start a second drag on top of the resting preview, then verify strict Esc priority:
        // Esc 1: cancel active drag -> restore pre_drag_preview, stay in edit_on_canvas.
        let mut drag2 = make_drag(LayerMotionGizmoHandle::OuterRotate, LayerTransformPose::default(), [64.0, 64.0], Affine::IDENTITY, [100.0, 64.0]);
        drag2.doc_id = doc_id;
        drag2.layer_id = layer_id.0;
        drag2.frame = 4;
        drag2.pre_drag_preview = Some(resting.clone());
        app.ui.timeline.layer_motion_gizmo_drag = Some(drag2);
        app.ui.timeline.layer_motion_live_preview = Some(LayerMotionLivePreview { dragging: true, ..resting.clone() });
        app.ui.timeline.layer_motion_banner_rect = Some(Rect::from_min_size(pos2(10.0, 10.0), vec2(200.0, 24.0)));
        assert!(
            crate::canvas::camera_overlay::is_preview_interactive_drag(&app),
            "active gizmo drag must enable interactive drag preview"
        );

        let ctx = egui::Context::default();
        PhotocraftApp::setup_context(&ctx, crate::theme::ThemeKind::ALL[0]);
        let run_esc = |app: &mut PhotocraftApp| -> bool {
            let mut handled = false;
            let esc = egui::Event::Key {
                key: egui::Key::Escape,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: Modifiers::NONE,
            };
            let _ = ctx.run_ui(egui::RawInput { events: vec![esc], ..Default::default() }, |_| {
                handled = crate::panels::timeline_ui::handle_timeline_escape(app, &ctx);
            });
            handled
        };

        assert!(run_esc(&mut app), "Esc 1 must cancel active gizmo drag");
        assert!(app.ui.timeline.layer_motion_gizmo_drag.is_none());
        assert_eq!(app.ui.timeline.layer_motion_live_preview, Some(resting));
        assert!(app.ui.timeline.layer_motion_ui.edit_on_canvas);

        assert!(run_esc(&mut app), "Esc 2 must discard resting live preview");
        assert!(app.ui.timeline.layer_motion_live_preview.is_none());
        assert!(app.ui.timeline.layer_motion_ui.edit_on_canvas);

        assert!(run_esc(&mut app), "Esc 3 must exit edit_on_canvas");
        assert!(!app.ui.timeline.layer_motion_ui.edit_on_canvas);
        assert!(app.ui.timeline.layer_motion_banner_rect.is_none());
    }

    #[test]
    fn canvas_edit_modes_are_mutually_exclusive_and_display_filters_preview_frame() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({ "width": 64, "height": 64 })).expect("new doc");
        app.run("timeline.create", json!({ "duration": 10, "fps": 24.0 })).expect("timeline");

        // Arm all conflicting canvas modes, then enter Layer Motion Edit on Canvas.
        app.ui.timeline.layer_motion_ui.rest_pose = true;
        app.ui.timeline.camera_edit_on_canvas = true;
        app.ui.timeline.anim_fx_ui.pin_brush_active = true;
        app.ui.timeline.onion.shift_trace_editing = true;

        crate::panels::layer_motion_panel::set_edit_on_canvas(&mut app, true);
        assert!(app.ui.timeline.layer_motion_ui.edit_on_canvas);
        assert!(!app.ui.timeline.layer_motion_ui.rest_pose);
        assert!(!app.ui.timeline.camera_edit_on_canvas);
        assert!(!app.ui.timeline.anim_fx_ui.pin_brush_active);
        assert!(!app.ui.timeline.onion.shift_trace_editing);

        // Entering Camera Edit disarms Layer Motion Edit on Canvas.
        crate::panels::timeline_ui::test_toggle_camera_edit_on_canvas(&mut app);
        assert!(app.ui.timeline.camera_edit_on_canvas);
        assert!(!app.ui.timeline.layer_motion_ui.edit_on_canvas);

        // Entering Rest Pose disarms Layer Motion Edit on Canvas.
        crate::panels::layer_motion_panel::set_edit_on_canvas(&mut app, true);
        assert!(app.ui.timeline.layer_motion_ui.edit_on_canvas);
        crate::panels::layer_motion_panel::set_rest_pose(&mut app, true);
        assert!(app.ui.timeline.layer_motion_ui.rest_pose);
        assert!(!app.ui.timeline.layer_motion_ui.edit_on_canvas);
        crate::panels::layer_motion_panel::set_rest_pose(&mut app, false);

        // display_doc ignores a layer_motion_live_preview tagged for a different frame.
        let (doc_id, layer_id) = {
            let st = app.session.active().expect("doc");
            (st.doc.id.0, st.active_layer.expect("layer"))
        };
        let mut motion = LayerMotion::default();
        motion.set_key(AnimChannelId::PosX, ScalarKey { frame: 3, value: 50.0, interp: CameraInterp::Linear, breakdown: false });
        app.ui.timeline.layer_motion_live_preview = Some(LayerMotionLivePreview {
            doc_id,
            layer_id: layer_id.0,
            frame: 3,
            motion,
            dragging: false,
        });

        // Timeline is currently on frame 0 -> preview for frame 3 must be ignored.
        let (doc_f0, key_f0) = crate::canvas::display_doc(&mut app, 0);
        assert_eq!(key_f0, 0, "preview for frame 3 must not render on frame 0");
        assert!(doc_f0.layer(layer_id).expect("layer").anim_motion.is_none());

        // Seeking to frame 3 -> preview for frame 3 applies.
        app.run("timeline.setFrame", json!({ "frame": 3 })).expect("seek frame 3");
        let (doc_f3, key_f3) = crate::canvas::display_doc(&mut app, 0);
        assert_ne!(key_f3, 0, "preview for frame 3 must apply on frame 3");
        let pose_f3 = doc_f3
            .layer(layer_id)
            .expect("layer")
            .anim_motion
            .as_deref()
            .expect("motion")
            .eval_transform_at(3, 0.0);
        assert!((pose_f3.pos_x - 50.0).abs() < 1e-4);
    }

    fn assert_motion_path_hit_and_alt_break() {
        let handle_pt = pos2(100.0, 100.0);
        let key_pt = pos2(102.0, 100.0);
        let handles = [(10_u32, true, handle_pt)];
        let diamonds = [(10_u32, key_pt), (20_u32, pos2(250.0, 100.0))];
        let polyline = [pos2(102.0, 100.0), pos2(250.0, 100.0)];

        assert_eq!(
            hit_test_motion_path(pos2(101.0, 100.0), &handles, &diamonds, &polyline, true),
            Some(MotionPathHit::SpatialHandle { frame: 10, is_out: true }),
            "SpatialHandle must beat overlapping Keyframe diamond and PathSegment"
        );
        assert_eq!(
            hit_test_motion_path(pos2(246.0, 100.0), &handles, &diamonds, &polyline, true),
            Some(MotionPathHit::Keyframe(20)),
            "Keyframe diamond must beat PathSegment"
        );
        assert_eq!(
            hit_test_motion_path(pos2(180.0, 104.0), &handles, &diamonds, &polyline, false),
            None,
            "PathSegment must require Shift held"
        );
        assert_eq!(
            hit_test_motion_path(pos2(180.0, 104.0), &handles, &diamonds, &polyline, true),
            Some(MotionPathHit::PathSegment),
            "Shift+hover within 8px of polyline must hit PathSegment"
        );

        let mut handle_drag = MotionPathDrag {
            doc_id: 1,
            layer_id: 1,
            frame: 0,
            kind: MotionPathDragKind::SpatialHandle {
                key_frame: 10,
                is_out: true,
                anchor_parent: [100.0, 100.0],
                start_handle: SpatialPathHandle::default(),
                current_handle: SpatialPathHandle::default(),
            },
            base_motion: LayerMotion::default(),
            pre_drag_preview: None,
            parent_inv: Affine::IDENTITY,
            start_pointer_parent: [100.0, 100.0],
            moved: false,
        };
        assert!(compute_motion_path_drag(&mut handle_drag, [130.0, 80.0], Modifiers::NONE));
        let MotionPathDragKind::SpatialHandle { current_handle, .. } = handle_drag.kind else {
            panic!("expected SpatialHandle");
        };
        assert!(!current_handle.broken);
        assert_eq!(current_handle.out_tan, [30.0, -20.0]);
        assert_eq!(current_handle.in_tan, [-30.0, 20.0], "symmetric drag must mirror opposite handle");

        assert!(compute_motion_path_drag(&mut handle_drag, [145.0, 110.0], Modifiers::ALT));
        let MotionPathDragKind::SpatialHandle { current_handle: broken_h, .. } = handle_drag.kind else {
            panic!("expected SpatialHandle");
        };
        assert!(broken_h.broken, "Alt+Drag must break tangent symmetry");
        assert_eq!(broken_h.out_tan, [45.0, 10.0]);
        assert_eq!(broken_h.in_tan, [-30.0, 20.0], "broken handle must leave opposite tangent untouched");
    }

    fn assert_motion_path_esc_cancel_zero_undo() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({ "width": 128, "height": 128 })).expect("new doc");
        app.run("timeline.create", json!({ "duration": 20, "fps": 24.0 })).expect("timeline");
        let (doc_id, layer_id, undo_before) = {
            let st = app.session.active().expect("doc");
            (st.doc.id.0, st.active_layer.expect("layer"), st.history.entries().len())
        };
        let mut pre_motion = LayerMotion::default();
        pre_motion.set_key(AnimChannelId::PosX, ScalarKey { frame: 0, value: 12.0, interp: CameraInterp::Linear, breakdown: false });
        let pre_preview = LayerMotionLivePreview {
            doc_id,
            layer_id: layer_id.0,
            frame: 0,
            motion: pre_motion,
            dragging: false,
        };
        let mut drag_motion = LayerMotion::default();
        drag_motion.set_key(AnimChannelId::PosX, ScalarKey { frame: 0, value: 99.0, interp: CameraInterp::Linear, breakdown: false });

        app.ui.timeline.layer_motion_ui.show_motion_path = true;
        app.ui.timeline.layer_motion_live_preview = Some(LayerMotionLivePreview {
            doc_id,
            layer_id: layer_id.0,
            frame: 0,
            motion: drag_motion,
            dragging: true,
        });
        app.ui.timeline.motion_path_drag = Some(MotionPathDrag {
            doc_id,
            layer_id: layer_id.0,
            frame: 0,
            kind: MotionPathDragKind::WholePath { dx: 87.0, dy: 0.0 },
            base_motion: LayerMotion::default(),
            pre_drag_preview: Some(pre_preview.clone()),
            parent_inv: Affine::IDENTITY,
            start_pointer_parent: [0.0, 0.0],
            moved: true,
        });

        let ctx = egui::Context::default();
        PhotocraftApp::setup_context(&ctx, crate::theme::ThemeKind::ALL[0]);
        let esc = egui::Event::Key {
            key: egui::Key::Escape,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: Modifiers::NONE,
        };
        let mut handled = false;
        let _ = ctx.run_ui(egui::RawInput { events: vec![esc], ..Default::default() }, |_| {
            handled = crate::panels::timeline_ui::handle_timeline_escape(&mut app, &ctx);
        });
        assert!(handled, "Esc must cancel active motion_path_drag");
        assert!(app.ui.timeline.motion_path_drag.is_none());
        assert_eq!(app.ui.timeline.layer_motion_live_preview, Some(pre_preview));
        assert_eq!(
            app.session.active().expect("doc").history.entries().len(),
            undo_before,
            "Esc cancel must create 0 Undo steps"
        );
    }

    #[test]
    fn motion_path_hit_test_and_esc_cancel_restores_pre_drag_state() {
        assert_motion_path_hit_and_alt_break();
        assert_motion_path_esc_cancel_zero_undo();
    }

    #[test]
    fn motion_path_press_claims_pointer_before_brush_when_edit_on_canvas_off() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({ "width": 128, "height": 128 })).expect("new doc");
        app.run("timeline.create", json!({ "duration": 20, "fps": 24.0 })).expect("timeline");
        let layer_id = app.session.active().expect("doc").active_layer.expect("layer");
        app.run(
            "animation.motion.setKey",
            json!({ "layer": layer_id.0, "frame": 0, "channels": { "posX": 0.0, "posY": 0.0 } }),
        )
        .expect("key F0");
        app.run(
            "animation.motion.setKey",
            json!({ "layer": layer_id.0, "frame": 10, "channels": { "posX": 40.0, "posY": 20.0 } }),
        )
        .expect("key F10");
        app.ui.timeline.layer_motion_ui.show_motion_path = true;
        app.ui.timeline.layer_motion_ui.edit_on_canvas = false;

        let xf = ViewXform {
            rect: Rect::from_min_size(pos2(0.0, 0.0), vec2(200.0, 200.0)),
            zoom: 1.0,
            center: [64.0, 64.0],
            flip: false,
            rotation: 0.0,
            aspect: 1.0,
        };
        let key_scr = {
            let doc = &app.session.active().expect("doc").doc;
            let geom = compute_motion_path_geom(&app, doc, layer_id, 0, &xf).expect("motion path geom");
            geom.keys_scr[0].1
        };

        let ctx = egui::Context::default();
        PhotocraftApp::setup_context(&ctx, crate::theme::ThemeKind::ALL[0]);
        let mut claimed = false;
        let press_input = egui::RawInput {
            events: vec![
                egui::Event::PointerMoved(key_scr),
                egui::Event::PointerButton {
                    pos: key_scr,
                    button: PointerButton::Primary,
                    pressed: true,
                    modifiers: Modifiers::NONE,
                },
            ],
            ..Default::default()
        };
        let _ = ctx.run_ui(press_input, |ui| {
            let resp = ui.allocate_rect(Rect::from_min_size(pos2(0.0, 0.0), vec2(200.0, 200.0)), Sense::click_and_drag());
            claimed = handle_motion_path_pointer_start(&mut app, &ctx, &resp, &xf, Modifiers::NONE);
        });
        assert!(claimed, "primary_pressed over a motion path keyframe diamond must claim pointer even when edit_on_canvas is false");
    }
}
