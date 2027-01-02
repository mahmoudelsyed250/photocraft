//! Interactive on-canvas Animated Puppet Warp pin placement, dragging, rotation ring,
//! right-click pin menu, top-center `PUPPET WARP` status banner, and Auto-Key OFF dirty strip.

use std::f64::consts::{PI, TAU};

use egui::{CornerRadius, CursorIcon, Modifiers, PointerButton, Pos2, Rect, Sense, Stroke, pos2, vec2};
use photocraft_doc::puppet::{
    LayerPuppet, MAX_PUPPET_COORD_PX, MAX_PUPPET_DEPTH, MAX_PUPPET_INFLUENCE_RADIUS_PX, MAX_PUPPET_ROTATION_DEG, PuppetPinId, PuppetPinTrack,
};
use photocraft_doc::{Document, Layer, LayerId};
use photocraft_geom::{Affine, Point};
use serde_json::{Map, Value, json};

use crate::PhotocraftApp;
use crate::canvas::ViewXform;
use crate::panels::layer_motion_panel::{PuppetLivePreview, preview_puppet_with_pin_keys, sanitize_ascii_truncated};
use crate::theme::Tokens;

const PIN_HIT_PX: f32 = 11.0;
const ROT_RING_RADIUS_PX: f32 = 22.0;
const ROT_HANDLE_HIT_PX: f32 = 9.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PuppetPinDragKind {
    Move,
    Rotate,
    Radius,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PuppetPinDrag {
    pub doc_id: u64,
    pub layer_id: u64,
    pub frame: usize,
    pub pin_id: PuppetPinId,
    pub kind: PuppetPinDragKind,
    pub rest_pose: bool,
    pub start_src: [f32; 2],
    pub current_src: [f32; 2],
    pub start_radius: f32,
    pub current_radius: f32,
    pub start_dx: f32,
    pub start_dy: f32,
    pub start_rotate: f32,
    pub current_dx: f32,
    pub current_dy: f32,
    pub current_rotate: f32,
    pub base_puppet: LayerPuppet,
    pub pre_drag_preview: Option<PuppetLivePreview>,
    pub layer_world_inv: Affine,
    pub start_pointer_local: [f64; 2],
    pub prev_angle_rad: f64,
    pub accum_rot_deg: f64,
    pub moved: bool,
}

struct PuppetPinScreen {
    id: PuppetPinId,
    parent_id: Option<PuppetPinId>,
    src_scr: Pos2,
    dst_scr: Pos2,
    rot_handle_scr: Option<Pos2>,
    radius_handle_scr: Option<Pos2>,
    depth: i32,
    fixed_rotate: bool,
    rigid_bone: bool,
    ik_enabled: bool,
    in_ik_chain: bool,
    stiffness: f32,
    influence_radius_scr: Option<f32>,
    keyed: bool,
}

#[derive(Default)]
struct PuppetOverlayCollect {
    exit: bool,
    key_now: bool,
    discard: bool,
    clear_selected_pin: bool,
    commands: Vec<(&'static str, Value)>,
}

fn pin_menu_ids(doc_id: u64, layer_id: LayerId) -> (egui::Id, egui::Id) {
    let menu_id = egui::Id::unique(("puppet-pin-ctx-menu", doc_id, layer_id.0));
    (menu_id, menu_id.with("state"))
}

fn puppet_mode_target(app: &PhotocraftApp) -> Option<(u64, LayerId, usize)> {
    let tl = &app.ui.timeline;
    if !tl.layer_motion_ui.puppet_edit_on_canvas
        || tl.camera_view_active
        || tl.camera_edit_on_canvas
        || tl.layer_motion_ui.edit_on_canvas
        || tl.anim_fx_ui.pin_brush_active
    {
        return None;
    }
    let st = app.session.active()?;
    let doc = &st.doc;
    let layer_id = st.active_layer?;
    let layer = doc.layer(layer_id)?;
    let _ = layer.surface()?;
    let locks = doc.effective_locks(layer_id);
    if locks.all || locks.pixels {
        return None;
    }
    if !layer.anim_puppet.as_deref().is_none_or(|p| p.enabled) {
        return None;
    }
    let frame = doc.timeline.as_ref().map_or(0, |t| t.current);
    Some((doc.id.0, layer_id, frame))
}

/// Returns `Some((doc_id, layer_id, frame))` when Puppet Warp Edit Pins mode is ready for
/// interactive pin placement, dragging, and rotation on the canvas.
pub(crate) fn puppet_edit_ready(app: &PhotocraftApp) -> Option<(u64, LayerId, usize)> {
    if app.ui.timeline.playing {
        return None;
    }
    puppet_mode_target(app)
}

fn effective_layer_puppet(app: &PhotocraftApp, doc: &Document, layer: &Layer, frame: usize) -> Option<LayerPuppet> {
    if let Some(prev) = app
        .ui
        .timeline
        .puppet_live_preview
        .as_ref()
        .filter(|p| p.doc_id == doc.id.0 && p.layer_id == layer.id.0 && p.frame == frame)
    {
        return Some(prev.puppet.clone());
    }
    layer.anim_puppet.as_deref().cloned()
}

/// Computes the effective world affine for `layer_id` at `frame`, combining ancestor transforms
/// with the active layer's effective local affine (honoring `layer_motion_live_preview`).
fn effective_layer_world_affine(app: &PhotocraftApp, doc: &Document, layer_id: LayerId, frame: usize) -> Affine {
    if app.ui.timeline.layer_motion_ui.rest_pose {
        return Affine::IDENTITY;
    }
    let Some(layer) = doc.layer(layer_id) else {
        return Affine::IDENTITY;
    };
    let Some(prev) = app
        .ui
        .timeline
        .layer_motion_live_preview
        .as_ref()
        .filter(|p| p.doc_id == doc.id.0 && p.layer_id == layer_id.0 && p.frame == frame)
    else {
        return photocraft_compose::layer_world_affine(doc, layer_id, frame);
    };
    let parent_world = super::layer_motion_overlay::layer_parent_world_affine(doc, layer_id, frame);
    if !prev.motion.enabled {
        return parent_world;
    }
    let canvas_bounds = doc.bounds();
    let default_pivot = photocraft_compose::default_layer_pivot(layer, canvas_bounds);
    let local = prev.motion.eval_transform_at(frame, layer.z_depth).to_affine(default_pivot);
    local.then(&parent_world)
}

fn to_screen_pt(world: &Affine, xf: &ViewXform, local: [f64; 2]) -> Option<Pos2> {
    let w = world.apply(Point::new(local[0], local[1]));
    if !w.x.is_finite() || !w.y.is_finite() {
        return None;
    }
    let s = xf.to_screen(w.x as f32, w.y as f32);
    (s.x.is_finite() && s.y.is_finite()).then_some(s)
}

fn pin_rot_handle_screen(world: &Affine, xf: &ViewXform, dst_local: [f64; 2], dst_scr: Pos2, rot_deg: f64) -> Pos2 {
    let rad = rot_deg.to_radians();
    let tip_local = [dst_local[0] + rad.cos() * 16.0, dst_local[1] + rad.sin() * 16.0];
    if let Some(tip_scr) = to_screen_pt(world, xf, tip_local) {
        let dir = tip_scr - dst_scr;
        if dir.length_sq() > 1e-4 {
            return dst_scr + dir.normalized() * ROT_RING_RADIUS_PX;
        }
    }
    dst_scr + vec2(rad.cos() as f32, rad.sin() as f32) * ROT_RING_RADIUS_PX
}

fn collect_pins_screen(
    puppet: &LayerPuppet,
    committed: Option<&LayerPuppet>,
    world: &Affine,
    xf: &ViewXform,
    frame: usize,
    selected: Option<PuppetPinId>,
    rest_pose: bool,
) -> Vec<PuppetPinScreen> {
    let f = frame as u32;
    let evaluated = puppet.eval_at(frame);
    let mut ik_bone_children: std::collections::HashSet<PuppetPinId> = std::collections::HashSet::new();
    for pin in &puppet.pins {
        if pin.ik_enabled
            && let Some((_, mid, tip)) = puppet.ik_chain(pin.id)
        {
            ik_bone_children.insert(mid);
            ik_bone_children.insert(tip);
        }
    }
    let mut out = Vec::with_capacity(puppet.pins.len());
    for (pin, ev) in puppet.pins.iter().zip(&evaluated) {
        let Some(src_scr) = to_screen_pt(world, xf, ev.src) else {
            continue;
        };
        let active_local = if rest_pose { ev.src } else { ev.dst };
        let Some(dst_scr) = to_screen_pt(world, xf, active_local) else {
            continue;
        };
        let is_selected = selected == Some(pin.id);
        let rot_handle_scr = (!rest_pose && is_selected && (pin.fixed_rotate || pin.keep_world_angle))
            .then(|| pin_rot_handle_screen(world, xf, ev.dst, dst_scr, ev.world_rotate_deg));
        let influence_radius_scr = (is_selected && pin.influence_radius > 0.0)
            .then(|| {
                let r = f64::from(pin.influence_radius);
                let rx = to_screen_pt(world, xf, [active_local[0] + r, active_local[1]]).map_or(0.0, |p| p.distance(dst_scr));
                let ry = to_screen_pt(world, xf, [active_local[0], active_local[1] + r]).map_or(0.0, |p| p.distance(dst_scr));
                0.5 * (rx + ry)
            })
            .filter(|&r| r.is_finite() && r > 1.0);
        let radius_handle_scr = (rest_pose && is_selected).then(|| {
            let handle_r = influence_radius_scr.unwrap_or(20.0);
            dst_scr + vec2(handle_r, 0.0)
        });
        let keyed = committed.and_then(|c| c.pin(pin.id)).is_some_and(|cp| {
            cp.dx.key_at(f).is_some()
                || cp.dy.key_at(f).is_some()
                || ((cp.fixed_rotate || cp.keep_world_angle) && cp.rotate.key_at(f).is_some())
        });
        out.push(PuppetPinScreen {
            id: pin.id,
            parent_id: pin.parent_id,
            src_scr,
            dst_scr,
            rot_handle_scr,
            radius_handle_scr,
            depth: pin.depth,
            fixed_rotate: pin.fixed_rotate || pin.keep_world_angle,
            rigid_bone: pin.rigid_bone && pin.parent_id.is_some(),
            ik_enabled: pin.ik_enabled,
            in_ik_chain: ik_bone_children.contains(&pin.id),
            stiffness: pin.stiffness,
            influence_radius_scr,
            keyed,
        });
    }
    out
}

fn hit_test_puppet_screen(
    pointer_scr: Pos2,
    pins: &[PuppetPinScreen],
    selected: Option<PuppetPinId>,
) -> Option<(PuppetPinId, PuppetPinDragKind)> {
    if !pointer_scr.x.is_finite() || !pointer_scr.y.is_finite() {
        return None;
    }
    if let Some(sel_id) = selected
        && let Some(p) = pins.iter().find(|p| p.id == sel_id)
        && let Some(rad_pos) = p.radius_handle_scr
        && pointer_scr.distance(rad_pos) <= ROT_HANDLE_HIT_PX
    {
        return Some((sel_id, PuppetPinDragKind::Radius));
    }
    let hit_tuples = pins_hit_tuples(pins);
    hit_test_puppet_pins(pointer_scr, &hit_tuples, selected)
}

fn pins_hit_tuples(pins: &[PuppetPinScreen]) -> Vec<(PuppetPinId, Pos2, Option<Pos2>)> {
    pins.iter().map(|p| (p.id, p.dst_scr, p.rot_handle_scr)).collect()
}

/// Zoom-independent hit-testing with strict priority:
/// selected pin's rotation handle (`<= ROT_HANDLE_HIT_PX`) first, then nearest pin body (`<= PIN_HIT_PX`).
pub(crate) fn hit_test_puppet_pins(
    pointer_scr: Pos2,
    pins_scr: &[(PuppetPinId, Pos2, Option<Pos2>)],
    selected: Option<PuppetPinId>,
) -> Option<(PuppetPinId, PuppetPinDragKind)> {
    if !pointer_scr.x.is_finite() || !pointer_scr.y.is_finite() {
        return None;
    }
    if let Some(sel_id) = selected
        && let Some((_, _, Some(rot_pos))) = pins_scr.iter().find(|&&(id, _, _)| id == sel_id)
        && pointer_scr.distance(*rot_pos) <= ROT_HANDLE_HIT_PX
    {
        return Some((sel_id, PuppetPinDragKind::Rotate));
    }
    let mut best: Option<(PuppetPinId, f32)> = None;
    for &(id, dst_scr, _) in pins_scr {
        let d = pointer_scr.distance(dst_scr);
        if d <= PIN_HIT_PX && best.is_none_or(|(_, bd)| d < bd) {
            best = Some((id, d));
        }
    }
    best.map(|(id, _)| (id, PuppetPinDragKind::Move))
}

fn wrap_pi(rad: f64) -> f64 {
    if !rad.is_finite() {
        return 0.0;
    }
    (rad + PI).rem_euclid(TAU) - PI
}

/// Updates `snap` in layer-local rest space (`snap.layer_world_inv`) from document-space `cur_doc`.
/// Returns `false` if the projected coordinate is non-finite.
pub(crate) fn compute_puppet_pin_drag(snap: &mut PuppetPinDrag, cur_doc: [f64; 2], mods: Modifiers) -> bool {
    if !cur_doc[0].is_finite() || !cur_doc[1].is_finite() {
        return false;
    }
    let cur_local = snap.layer_world_inv.apply(Point::new(cur_doc[0], cur_doc[1]));
    if !cur_local.x.is_finite() || !cur_local.y.is_finite() {
        return false;
    }
    match snap.kind {
        PuppetPinDragKind::Move if snap.rest_pose => {
            let raw_dx = cur_local.x - snap.start_pointer_local[0];
            let raw_dy = cur_local.y - snap.start_pointer_local[1];
            let (dx, dy) = if mods.shift {
                if raw_dx.abs() >= raw_dy.abs() { (raw_dx, 0.0) } else { (0.0, raw_dy) }
            } else {
                (raw_dx, raw_dy)
            };
            let nx = (f64::from(snap.start_src[0]) + dx) as f32;
            let ny = (f64::from(snap.start_src[1]) + dy) as f32;
            if nx.is_finite() && ny.is_finite() {
                snap.current_src = [
                    nx.clamp(-MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX),
                    ny.clamp(-MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX),
                ];
                if (snap.current_src[0] - snap.start_src[0]).abs() > 1e-4
                    || (snap.current_src[1] - snap.start_src[1]).abs() > 1e-4
                {
                    snap.moved = true;
                }
            }
        }
        PuppetPinDragKind::Radius => {
            let r = (cur_local.x - f64::from(snap.start_src[0])).hypot(cur_local.y - f64::from(snap.start_src[1])) as f32;
            if r.is_finite() {
                let next_r = if r < 4.0 { 0.0 } else { r.clamp(0.0, MAX_PUPPET_INFLUENCE_RADIUS_PX) };
                if (next_r - snap.start_radius).abs() > 1e-3 {
                    snap.current_radius = next_r;
                    snap.moved = true;
                }
            }
        }
        PuppetPinDragKind::Move => {
            let raw_dx = cur_local.x - snap.start_pointer_local[0];
            let raw_dy = cur_local.y - snap.start_pointer_local[1];
            let (base_dx, base_dy) = if mods.shift {
                if raw_dx.abs() >= raw_dy.abs() { (raw_dx, 0.0) } else { (0.0, raw_dy) }
            } else {
                (raw_dx, raw_dy)
            };
            let (dx, dy) = if snap
                .base_puppet
                .pin(snap.pin_id)
                .is_some_and(|p| p.parent_id.is_some() && !p.ik_enabled)
            {
                let pr = -snap.base_puppet.effective_parent_world_rot_deg(snap.pin_id, snap.frame as f64).to_radians();
                let (s, c) = pr.sin_cos();
                (base_dx * c - base_dy * s, base_dx * s + base_dy * c)
            } else {
                (base_dx, base_dy)
            };
            let nx = (f64::from(snap.start_dx) + dx) as f32;
            let ny = (f64::from(snap.start_dy) + dy) as f32;
            if nx.is_finite() && ny.is_finite() {
                snap.current_dx = nx.clamp(-MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
                snap.current_dy = ny.clamp(-MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
                if (snap.current_dx - snap.start_dx).abs() > 1e-4 || (snap.current_dy - snap.start_dy).abs() > 1e-4 {
                    snap.moved = true;
                }
            }
        }
        PuppetPinDragKind::Rotate => {
            let dst = snap
                .base_puppet
                .eval_at(snap.frame)
                .into_iter()
                .find(|p| p.id == snap.pin_id)
                .map_or_else(
                    || {
                        let src = snap.base_puppet.pin(snap.pin_id).map_or([0.0, 0.0], |p| p.src);
                        [f64::from(src[0]) + f64::from(snap.start_dx), f64::from(src[1]) + f64::from(snap.start_dy)]
                    },
                    |ev| ev.dst,
                );
            let rx = cur_local.x - dst[0];
            let ry = cur_local.y - dst[1];
            if rx.hypot(ry) <= 1e-3 {
                return true;
            }
            let a = ry.atan2(rx);
            if !a.is_finite() {
                return true;
            }
            let delta_deg = wrap_pi(a - snap.prev_angle_rad).to_degrees();
            snap.accum_rot_deg += delta_deg;
            snap.prev_angle_rad = a;
            let mut rot = (f64::from(snap.start_rotate) + snap.accum_rot_deg) as f32;
            if mods.shift {
                rot = (rot / 15.0).round() * 15.0;
            }
            if rot.is_finite() {
                snap.current_rotate = rot.clamp(-MAX_PUPPET_ROTATION_DEG, MAX_PUPPET_ROTATION_DEG);
                if (snap.current_rotate - snap.start_rotate).abs() > 1e-4 || snap.accum_rot_deg.abs() > 1e-3 {
                    snap.moved = true;
                }
            }
        }
    }
    true
}

fn preview_from_drag(snap: &PuppetPinDrag, dragging: bool) -> PuppetLivePreview {
    if snap.rest_pose && snap.kind == PuppetPinDragKind::Move {
        let mut next = snap.base_puppet.clone();
        if let Some(pin) = next.pin_mut(snap.pin_id) {
            pin.src = snap.current_src;
        }
        next.sanitize();
        return PuppetLivePreview {
            doc_id: snap.doc_id,
            layer_id: snap.layer_id,
            frame: snap.frame,
            puppet: next,
            dragging,
        };
    }
    if snap.kind == PuppetPinDragKind::Radius {
        let mut next = snap.base_puppet.clone();
        if let Some(pin) = next.pin_mut(snap.pin_id) {
            pin.influence_radius = snap.current_radius;
        }
        next.sanitize();
        return PuppetLivePreview {
            doc_id: snap.doc_id,
            layer_id: snap.layer_id,
            frame: snap.frame,
            puppet: next,
            dragging,
        };
    }
    let (dx, dy, rot) = match snap.kind {
        PuppetPinDragKind::Move => (Some(snap.current_dx), Some(snap.current_dy), None),
        PuppetPinDragKind::Rotate => (None, None, Some(snap.current_rotate)),
        PuppetPinDragKind::Radius => (None, None, None),
    };
    preview_puppet_with_pin_keys(
        snap.doc_id,
        snap.layer_id,
        snap.frame,
        &snap.base_puppet,
        snap.pin_id,
        dx,
        dy,
        rot,
        dragging,
    )
}

pub(crate) fn commit_puppet_pin_drag(app: &mut PhotocraftApp, snap: PuppetPinDrag) {
    if !snap.moved {
        app.ui.timeline.puppet_live_preview = snap.pre_drag_preview;
        return;
    }
    if snap.rest_pose && snap.kind == PuppetPinDragKind::Move {
        app.ui.timeline.puppet_live_preview = None;
        if let Err(err) = app.run(
            "animation.puppet.setPinProps",
            json!({ "layer": snap.layer_id, "pinId": snap.pin_id.0, "src": [snap.current_src[0], snap.current_src[1]] }),
        ) {
            app.ui.status = err;
            app.ui.status_error = true;
        }
        return;
    }
    if snap.kind == PuppetPinDragKind::Radius {
        app.ui.timeline.puppet_live_preview = None;
        if let Err(err) = app.run(
            "animation.puppet.setPinProps",
            json!({ "layer": snap.layer_id, "pinId": snap.pin_id.0, "influenceRadius": snap.current_radius }),
        ) {
            app.ui.status = err;
            app.ui.status_error = true;
        }
        return;
    }
    let frame_u32 = snap.frame as u32;
    let committed_has_key = app
        .session
        .active()
        .and_then(|st| st.doc.layer(LayerId(snap.layer_id)))
        .and_then(|l| l.anim_puppet.as_deref())
        .and_then(|rig| rig.pin(snap.pin_id))
        .is_some_and(|pin| match snap.kind {
            PuppetPinDragKind::Move => pin.dx.key_at(frame_u32).is_some() || pin.dy.key_at(frame_u32).is_some(),
            PuppetPinDragKind::Rotate => pin.rotate.key_at(frame_u32).is_some(),
            PuppetPinDragKind::Radius => false,
        });

    if app.ui.timeline.layer_motion_ui.auto_key || committed_has_key {
        app.ui.timeline.puppet_live_preview = None;
        let payload = match snap.kind {
            PuppetPinDragKind::Move => json!({
                "layer": snap.layer_id,
                "frame": frame_u32,
                "pinId": snap.pin_id.0,
                "dx": snap.current_dx,
                "dy": snap.current_dy,
            }),
            PuppetPinDragKind::Rotate => json!({
                "layer": snap.layer_id,
                "frame": frame_u32,
                "pinId": snap.pin_id.0,
                "rotate": snap.current_rotate,
            }),
            PuppetPinDragKind::Radius => return,
        };
        if let Err(err) = app.run("animation.puppet.setKey", payload) {
            app.ui.status = err;
            app.ui.status_error = true;
        }
    } else {
        app.ui.timeline.puppet_live_preview = Some(preview_from_drag(&snap, false));
    }
}

fn update_active_pin_drag(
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
        .puppet_pin_drag
        .as_ref()
        .is_some_and(|d| d.doc_id != doc_id || d.layer_id != layer_id.0 || d.frame != frame);
    if stale {
        app.ui.timeline.puppet_pin_drag = None;
        return;
    }
    if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        if let Some(snap) = app.ui.timeline.puppet_pin_drag.take() {
            app.ui.timeline.puppet_live_preview = snap.pre_drag_preview;
            ctx.request_repaint();
        }
        return;
    }
    if response.drag_stopped() || !ctx.input(|i| i.pointer.primary_down()) {
        if let Some(snap) = app.ui.timeline.puppet_pin_drag.take() {
            commit_puppet_pin_drag(app, snap);
            ctx.request_repaint();
        }
        return;
    }
    let Some(cur_scr) = response.interact_pointer_pos().or_else(|| ctx.input(|i| i.pointer.latest_pos())) else {
        return;
    };
    let cur_doc = xf.to_doc(cur_scr);
    let preview = app.ui.timeline.puppet_pin_drag.as_mut().and_then(|snap| {
        compute_puppet_pin_drag(snap, cur_doc, mods).then(|| preview_from_drag(snap, true))
    });
    if let Some(p) = preview {
        app.ui.timeline.puppet_live_preview = Some(p);
        ctx.request_repaint();
    }
}

struct PinDragStartCtx<'a> {
    ctx: &'a egui::Context,
    response: &'a egui::Response,
    xf: &'a ViewXform,
    mods: Modifiers,
    target: (u64, LayerId, usize),
    world_inv: Affine,
    puppet: &'a LayerPuppet,
    pins_scr: &'a [PuppetPinScreen],
}

fn pin_drag_start_offsets(puppet: &LayerPuppet, pin: &PuppetPinTrack, frame: usize) -> (f32, f32, [f64; 2]) {
    let f = frame as f64;
    let raw_dx = pin.dx.eval_at_f64(f, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
    let raw_dy = pin.dy.eval_at_f64(f, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
    let ev_dst = puppet.eval_at(frame).into_iter().find(|p| p.id == pin.id).map(|ev| ev.dst);
    let dst = ev_dst.unwrap_or([
        f64::from(pin.src[0]) + f64::from(raw_dx),
        f64::from(pin.src[1]) + f64::from(raw_dy),
    ]);
    if pin.ik_enabled
        && let Some(ev) = ev_dst
        && ev[0].is_finite()
        && ev[1].is_finite()
    {
        let dx = (ev[0] - f64::from(pin.src[0])) as f32;
        let dy = (ev[1] - f64::from(pin.src[1])) as f32;
        if dx.is_finite() && dy.is_finite() {
            return (
                dx.clamp(-MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX),
                dy.clamp(-MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX),
                ev,
            );
        }
    }
    (raw_dx, raw_dy, dst)
}

fn try_start_pin_drag(app: &mut PhotocraftApp, start: &PinDragStartCtx<'_>) {
    let (doc_id, layer_id, frame) = start.target;
    let Some(start_scr) = start
        .ctx
        .input(|i| i.pointer.press_origin())
        .or_else(|| start.response.interact_pointer_pos())
    else {
        return;
    };
    if app.ui.timeline.puppet_banner_rect.is_some_and(|r| r.contains(start_scr)) {
        return;
    }
    let selected = app.ui.timeline.layer_motion_ui.selected_puppet_pin.map(PuppetPinId);
    let Some((pin_id, kind)) = hit_test_puppet_screen(start_scr, start.pins_scr, selected) else {
        return;
    };
    let Some(pin) = start.puppet.pin(pin_id) else {
        return;
    };
    let start_doc = start.xf.to_doc(start_scr);
    let start_local = start.world_inv.apply(Point::new(start_doc[0], start_doc[1]));
    if !start_local.x.is_finite() || !start_local.y.is_finite() {
        return;
    }
    let rest_pose = app.ui.timeline.layer_motion_ui.rest_pose;
    let f = frame as f64;
    let (start_dx, start_dy, dst) = pin_drag_start_offsets(start.puppet, pin, frame);
    let start_rotate = pin.rotate.eval_at_f64(f, 0.0, -MAX_PUPPET_ROTATION_DEG, MAX_PUPPET_ROTATION_DEG);
    let prev_angle_rad = (start_local.y - dst[1]).atan2(start_local.x - dst[0]);
    app.ui.timeline.layer_motion_ui.selected_puppet_pin = Some(pin_id.0);
    let mut drag = PuppetPinDrag {
        doc_id,
        layer_id: layer_id.0,
        frame,
        pin_id,
        kind,
        rest_pose,
        start_src: pin.src,
        current_src: pin.src,
        start_radius: pin.influence_radius,
        current_radius: pin.influence_radius,
        start_dx,
        start_dy,
        start_rotate,
        current_dx: start_dx,
        current_dy: start_dy,
        current_rotate: start_rotate,
        base_puppet: start.puppet.clone(),
        pre_drag_preview: app.ui.timeline.puppet_live_preview.clone(),
        layer_world_inv: start.world_inv,
        start_pointer_local: [start_local.x, start_local.y],
        prev_angle_rad: if prev_angle_rad.is_finite() { prev_angle_rad } else { 0.0 },
        accum_rot_deg: 0.0,
        moved: false,
    };
    if let Some(cur_scr) = start
        .response
        .interact_pointer_pos()
        .or_else(|| start.ctx.input(|i| i.pointer.latest_pos()))
        && compute_puppet_pin_drag(&mut drag, start.xf.to_doc(cur_scr), start.mods)
        && drag.moved
    {
        app.ui.timeline.puppet_live_preview = Some(preview_from_drag(&drag, true));
    }
    app.ui.timeline.puppet_pin_drag = Some(drag);
    start.ctx.request_repaint();
}

struct PuppetClickCtx<'a> {
    ctx: &'a egui::Context,
    xf: &'a ViewXform,
    mods: Modifiers,
    layer_id: LayerId,
    world_inv: Affine,
    pins_hit: &'a [(PuppetPinId, Pos2, Option<Pos2>)],
}

fn handle_puppet_primary_click(app: &mut PhotocraftApp, click_scr: Pos2, c: &PuppetClickCtx<'_>) {
    if app.ui.timeline.puppet_banner_rect.is_some_and(|r| r.contains(click_scr)) {
        return;
    }
    let selected = app.ui.timeline.layer_motion_ui.selected_puppet_pin.map(PuppetPinId);
    if let Some((pin_id, _)) = hit_test_puppet_pins(click_scr, c.pins_hit, selected) {
        if c.mods.alt {
            app.ui.timeline.puppet_live_preview = None;
            if app.ui.timeline.layer_motion_ui.selected_puppet_pin == Some(pin_id.0) {
                app.ui.timeline.layer_motion_ui.selected_puppet_pin = None;
            }
            if let Err(err) = app.run("animation.puppet.removePin", json!({ "layer": c.layer_id.0, "pinId": pin_id.0 })) {
                app.ui.status = err;
                app.ui.status_error = true;
            }
        } else {
            app.ui.timeline.layer_motion_ui.selected_puppet_pin = Some(pin_id.0);
        }
        c.ctx.request_repaint();
        return;
    }
    let doc_pt = c.xf.to_doc(click_scr);
    let local = c.world_inv.apply(Point::new(doc_pt[0], doc_pt[1]));
    if !local.x.is_finite() || !local.y.is_finite() {
        return;
    }
    app.ui.timeline.puppet_live_preview = None;
    let auto_parent = if app.ui.timeline.layer_motion_ui.puppet_auto_chain
        && let Some(sel_raw) = app.ui.timeline.layer_motion_ui.selected_puppet_pin
        && app
            .session
            .active()
            .and_then(|st| st.doc.layer(c.layer_id))
            .and_then(|l| l.anim_puppet.as_deref())
            .is_some_and(|rig| rig.pin(PuppetPinId(sel_raw)).is_some())
    {
        Some(sel_raw)
    } else {
        None
    };
    let mut body = Map::new();
    body.insert("layer".to_owned(), json!(c.layer_id.0));
    body.insert("x".to_owned(), json!(local.x as f32));
    body.insert("y".to_owned(), json!(local.y as f32));
    if let Some(pid) = auto_parent {
        body.insert("parentId".to_owned(), json!(pid));
    }
    match app.run("animation.puppet.addPin", Value::Object(body)) {
        Ok(reply) => {
            if let Some(pid) = reply.get("pinId").and_then(Value::as_u64).and_then(|n| u32::try_from(n).ok()) {
                app.ui.timeline.layer_motion_ui.selected_puppet_pin = Some(pid);
            }
        }
        Err(err) => {
            app.ui.status = err;
            app.ui.status_error = true;
        }
    }
    c.ctx.request_repaint();
}

/// Handles canvas pointer input while Puppet Warp Edit Pins mode is active.
/// Returns `true` whenever Edit Pins owns the canvas (preventing paint/move tools underneath).
pub(crate) fn handle_puppet_canvas_input(
    app: &mut PhotocraftApp,
    ctx: &egui::Context,
    response: &egui::Response,
    xf: &ViewXform,
    mods: Modifiers,
) -> bool {
    let Some(target) = puppet_edit_ready(app) else {
        app.ui.timeline.puppet_pin_drag = None;
        return false;
    };
    let (doc_id, layer_id, frame) = target;
    let (_, menu_state_id) = pin_menu_ids(doc_id, layer_id);
    let pin_menu_open = ctx.data(|d| d.get_temp::<(u32, Pos2)>(menu_state_id)).is_some();
    if egui::Popup::is_any_open(ctx) || pin_menu_open {
        if !ctx.input(|i| i.pointer.primary_down()) {
            app.ui.timeline.puppet_pin_drag = None;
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
        .puppet_banner_rect
        .is_some_and(|r| pointer_pos.is_some_and(|p| r.contains(p)));
    if over_banner && app.ui.timeline.puppet_pin_drag.is_none() {
        return true;
    }
    if app.ui.timeline.puppet_pin_drag.is_some() {
        update_active_pin_drag(app, ctx, response, xf, mods, target);
        return true;
    }

    let doc_arc = match app.session.active() {
        Some(st) => st.doc.clone(),
        None => return true,
    };
    let Some(layer) = doc_arc.layer(layer_id) else {
        return true;
    };
    let world = effective_layer_world_affine(app, &doc_arc, layer_id, frame);
    let Some(world_inv) = world.inverse() else {
        return true;
    };
    let eff_puppet = effective_layer_puppet(app, &doc_arc, layer, frame);
    let selected = app.ui.timeline.layer_motion_ui.selected_puppet_pin.map(PuppetPinId);
    let rest_pose = app.ui.timeline.layer_motion_ui.rest_pose;
    let pins_scr = eff_puppet
        .as_ref()
        .map(|p| collect_pins_screen(p, layer.anim_puppet.as_deref(), &world, xf, frame, selected, rest_pose))
        .unwrap_or_default();
    let pins_hit = pins_hit_tuples(&pins_scr);

    if response.drag_started_by(PointerButton::Primary)
        && let Some(puppet) = eff_puppet.as_ref()
    {
        try_start_pin_drag(
            app,
            &PinDragStartCtx {
                ctx,
                response,
                xf,
                mods,
                target,
                world_inv,
                puppet,
                pins_scr: &pins_scr,
            },
        );
        return true;
    }
    if response.clicked_by(PointerButton::Primary)
        && let Some(click_scr) = response.interact_pointer_pos().or_else(|| ctx.input(|i| i.pointer.latest_pos()))
    {
        handle_puppet_primary_click(
            app,
            click_scr,
            &PuppetClickCtx {
                ctx,
                xf,
                mods,
                layer_id,
                world_inv,
                pins_hit: &pins_hit,
            },
        );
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
        let e = (s + 4.0).min(len);
        painter.line_segment([a + dir * s, a + dir * e], stroke);
        s += 7.0;
    }
}

fn paint_dashed_circle(painter: &egui::Painter, center: Pos2, radius: f32, stroke: Stroke) {
    if !radius.is_finite() || radius <= 2.0 {
        return;
    }
    let segs = 36usize;
    for i in (0..segs).step_by(2) {
        let a0 = (i as f32 / segs as f32) * std::f32::consts::TAU;
        let a1 = ((i + 1) as f32 / segs as f32) * std::f32::consts::TAU;
        let p0 = center + vec2(a0.cos(), a0.sin()) * radius;
        let p1 = center + vec2(a1.cos(), a1.sin()) * radius;
        painter.line_segment([p0, p1], stroke);
    }
}

fn paint_puppet_bones(painter: &egui::Painter, pins: &[PuppetPinScreen], t: &Tokens) {
    for child in pins {
        let Some(pid) = child.parent_id else {
            continue;
        };
        let Some(parent) = pins.iter().find(|p| p.id == pid) else {
            continue;
        };
        let a = parent.dst_scr;
        let b = child.dst_scr;
        let d = b - a;
        let len = d.length();
        if !len.is_finite() || len <= 3.0 {
            continue;
        }
        let dir = d / len;
        let perp = vec2(-dir.y, dir.x);
        let bone_col = if child.in_ik_chain { t.warning } else { t.accent };
        let base_off = dir * (len * 0.12).min(8.0);
        let base_w = (len * 0.08).clamp(3.5, 6.5);
        let poly = vec![a, a + base_off + perp * base_w, b, a + base_off - perp * base_w];
        let fill = bone_col.gamma_multiply(if child.in_ik_chain { 0.28 } else { 0.18 });
        if child.rigid_bone || child.in_ik_chain {
            let stroke_w = if child.rigid_bone { 1.8 } else { 1.5 };
            painter.add(egui::Shape::convex_polygon(poly, fill, Stroke::new(stroke_w, bone_col)));
        } else {
            painter.add(egui::Shape::convex_polygon(poly, fill, Stroke::NONE));
            paint_dashed_line(painter, a, b, Stroke::new(1.1, bone_col.gamma_multiply(0.75)));
        }
    }
}

fn paint_puppet_pins_visuals(painter: &egui::Painter, pins: &[PuppetPinScreen], selected: Option<PuppetPinId>, t: &Tokens) {
    paint_puppet_bones(painter, pins, t);
    for pin in pins {
        let is_sel = selected == Some(pin.id);
        if let Some(rad_scr) = pin.influence_radius_scr {
            paint_dashed_circle(painter, pin.dst_scr, rad_scr, Stroke::new(1.0, t.accent.gamma_multiply(0.55)));
        }
        if let Some(rh) = pin.radius_handle_scr {
            let r_scr = pin.influence_radius_scr.unwrap_or(20.0);
            if pin.influence_radius_scr.is_none() {
                paint_dashed_circle(painter, pin.dst_scr, r_scr, Stroke::new(0.8, t.text_dim.gamma_multiply(0.45)));
            }
            painter.circle_filled(rh, 4.2, t.accent_soft);
            painter.circle_stroke(rh, 4.2, Stroke::new(1.3, t.accent));
        }
        if pin.src_scr.distance(pin.dst_scr) > 2.0 {
            paint_dashed_line(painter, pin.src_scr, pin.dst_scr, Stroke::new(1.0, t.text_dim));
            painter.circle_stroke(pin.src_scr, 3.0, Stroke::new(1.0, t.text_dim));
        }
        if is_sel
            && pin.fixed_rotate
            && let Some(rot_pos) = pin.rot_handle_scr
        {
            painter.circle_stroke(pin.dst_scr, ROT_RING_RADIUS_PX, Stroke::new(1.2, t.warning));
            painter.line_segment([pin.dst_scr, rot_pos], Stroke::new(1.0, t.warning));
            painter.circle_filled(rot_pos, 4.5, t.warning);
            painter.circle_stroke(rot_pos, 4.5, Stroke::new(1.2, t.card));
        }
        if pin.ik_enabled {
            let r = 10.5;
            let c = pin.dst_scr;
            let diamond = vec![pos2(c.x, c.y - r), pos2(c.x + r, c.y), pos2(c.x, c.y + r), pos2(c.x - r, c.y)];
            painter.add(egui::Shape::convex_polygon(diamond, t.warning.gamma_multiply(0.14), Stroke::new(1.5, t.warning)));
        }
        let ring_col = if is_sel { t.warning } else { t.accent };
        let fill_col = if is_sel { t.accent_soft } else { t.card };
        painter.circle_filled(pin.dst_scr, 5.5, fill_col);
        painter.circle_stroke(pin.dst_scr, if is_sel { 7.0 } else { 5.5 }, Stroke::new(1.6, ring_col));
        if pin.stiffness > 0.01 {
            let sr = Rect::from_center_size(pin.dst_scr, vec2(4.5, 4.5));
            painter.rect_stroke(sr, CornerRadius::ZERO, Stroke::new(1.2, t.text), egui::StrokeKind::Inside);
        }
        if pin.keyed {
            painter.circle_filled(pin.dst_scr, 2.2, t.warning);
        }
        if pin.depth != 0 {
            let badge = format!("{:+}", pin.depth);
            let pos = pin.dst_scr + vec2(9.0, -9.0);
            let g = painter.layout_no_wrap(badge, egui::FontId::monospace(9.0), t.text);
            let br = Rect::from_min_size(pos, g.size() + vec2(4.0, 2.0));
            painter.rect_filled(br, CornerRadius::from(3.0), t.card);
            painter.rect_stroke(br, CornerRadius::from(3.0), Stroke::new(1.0, t.field_border), egui::StrokeKind::Inside);
            painter.galley(br.min + vec2(2.0, 1.0), g, t.text);
        }
    }
}

fn collect_limb_pin_ids(rig: &LayerPuppet, pin_id: PuppetPinId) -> Vec<PuppetPinId> {
    let mut ids = vec![pin_id];
    let mut cur = rig.pin(pin_id).and_then(|p| p.parent_id);
    for _ in 0..rig.pins.len() {
        let Some(pid) = cur else {
            break;
        };
        if !ids.contains(&pid) {
            ids.push(pid);
        }
        cur = rig.pin(pid).and_then(|p| p.parent_id);
    }
    for p in &rig.pins {
        if rig.is_descendant(p.id, pin_id) && !ids.contains(&p.id) {
            ids.push(p.id);
        }
    }
    ids
}

fn render_pin_rig_context_items(
    ui: &mut egui::Ui,
    layer_id: LayerId,
    frame: usize,
    rig: &LayerPuppet,
    pin: &PuppetPinTrack,
    out: &mut PuppetOverlayCollect,
) -> bool {
    let mut clicked = false;
    let can_ik = pin.ik_enabled
        || rig.ik_chain(pin.id).is_some_and(|(_, mid, _)| {
            !rig.pins
                .iter()
                .any(|o| o.id != pin.id && o.ik_enabled && rig.ik_chain(o.id).is_some_and(|(_, m, _)| m == mid))
        });
    let ik_lbl = if pin.ik_enabled { tl!("Disable 2-Bone IK") } else { tl!("Enable 2-Bone IK") };
    if ui.add_enabled(can_ik, egui::Button::new(ik_lbl)).clicked() {
        let mut body = Map::new();
        body.insert("layer".to_owned(), json!(layer_id.0));
        body.insert("pinId".to_owned(), json!(pin.id.0));
        body.insert("ikEnabled".to_owned(), json!(!pin.ik_enabled));
        if pin.ik_enabled {
            body.insert("bakeFrame".to_owned(), json!(frame as u32));
        }
        out.commands.push(("animation.puppet.setPinProps", Value::Object(body)));
        clicked = true;
    }
    let elbow_ik_tip = rig
        .pins
        .iter()
        .find(|t| t.ik_enabled && rig.ik_chain(t.id).is_some_and(|(_, m, _)| m == pin.id));
    if pin.ik_enabled && ui.button(tl!("Flip Bend")).clicked() {
        out.commands.push((
            "animation.puppet.setPinProps",
            json!({ "layer": layer_id.0, "pinId": pin.id.0, "ikFlipBend": !pin.ik_flip_bend }),
        ));
        clicked = true;
    } else if let Some(tip) = elbow_ik_tip
        && ui.button(tl!("Flip Bend")).clicked()
    {
        out.commands.push((
            "animation.puppet.setPinProps",
            json!({ "layer": layer_id.0, "pinId": tip.id.0, "ikFlipBend": !tip.ik_flip_bend }),
        ));
        clicked = true;
    }
    if pin.parent_id.is_some() {
        let rb_lbl = if pin.rigid_bone { tl!("Disable Rigid Bone") } else { tl!("Enable Rigid Bone") };
        if ui.button(rb_lbl).clicked() {
            out.commands.push((
                "animation.puppet.setPinProps",
                json!({ "layer": layer_id.0, "pinId": pin.id.0, "rigidBone": !pin.rigid_bone }),
            ));
            clicked = true;
        }
        let kwa_lbl = if pin.keep_world_angle { tl!("Disable Keep World Angle") } else { tl!("Enable Keep World Angle") };
        if ui.button(kwa_lbl).clicked() {
            out.commands.push((
                "animation.puppet.setPinProps",
                json!({ "layer": layer_id.0, "pinId": pin.id.0, "keepWorldAngle": !pin.keep_world_angle }),
            ));
            clicked = true;
        }
        if ui.button(tl!("Unparent")).clicked() {
            out.commands.push((
                "animation.puppet.setPinProps",
                json!({ "layer": layer_id.0, "pinId": pin.id.0, "parentId": Value::Null }),
            ));
            clicked = true;
        }
    }
    let is_stiff = pin.stiffness > 0.01;
    let stiff_lbl = if is_stiff { tl!("Unfreeze / Soften Pin") } else { tl!("Stiff / Freeze Pin") };
    if ui.button(stiff_lbl).clicked() {
        out.commands.push((
            "animation.puppet.setPinProps",
            json!({ "layer": layer_id.0, "pinId": pin.id.0, "stiffness": if is_stiff { 0.0 } else { 1.0 } }),
        ));
        clicked = true;
    }
    if ui.button(tl!("Reset Limb Pose")).clicked() {
        let limb_ids = collect_limb_pin_ids(rig, pin.id);
        let pins_arr: Vec<Value> = limb_ids
            .into_iter()
            .map(|pid| json!({ "pinId": pid.0, "dx": 0.0, "dy": 0.0, "rotate": 0.0 }))
            .collect();
        out.commands.push((
            "animation.puppet.setKey",
            json!({ "layer": layer_id.0, "frame": frame as u32, "pins": pins_arr }),
        ));
        clicked = true;
    }
    clicked
}

fn render_pin_context_menu_items(
    ui: &mut egui::Ui,
    layer_id: LayerId,
    frame: usize,
    rig: &LayerPuppet,
    pin: &PuppetPinTrack,
    committed_pin: Option<&PuppetPinTrack>,
    out: &mut PuppetOverlayCollect,
) -> bool {
    let f = frame as u32;
    let f64_f = frame as f64;
    let dx = pin.dx.eval_at_f64(f64_f, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
    let dy = pin.dy.eval_at_f64(f64_f, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
    let rot = pin.rotate.eval_at_f64(f64_f, 0.0, -MAX_PUPPET_ROTATION_DEG, MAX_PUPPET_ROTATION_DEG);
    let has_key_here = committed_pin.is_some_and(|cp| {
        cp.dx.key_at(f).is_some() || cp.dy.key_at(f).is_some() || cp.rotate.key_at(f).is_some()
    });
    let mut clicked = false;

    if ui.button(tl!("Set Key")).clicked() {
        let mut payload = Map::new();
        payload.insert("layer".to_owned(), json!(layer_id.0));
        payload.insert("frame".to_owned(), json!(f));
        payload.insert("pinId".to_owned(), json!(pin.id.0));
        payload.insert("dx".to_owned(), json!(dx));
        payload.insert("dy".to_owned(), json!(dy));
        if pin.fixed_rotate || pin.keep_world_angle {
            payload.insert("rotate".to_owned(), json!(rot));
        }
        out.commands.push(("animation.puppet.setKey", Value::Object(payload)));
        clicked = true;
    }
    if ui.add_enabled(has_key_here, egui::Button::new(tl!("Delete Key"))).clicked() {
        out.commands.push((
            "animation.puppet.deleteKey",
            json!({ "layer": layer_id.0, "frame": f, "pinId": pin.id.0 }),
        ));
        clicked = true;
    }
    let fr_lbl = if pin.fixed_rotate { tl!("Disable Fixed Rotate") } else { tl!("Enable Fixed Rotate") };
    if ui.button(fr_lbl).clicked() {
        out.commands.push((
            "animation.puppet.setPinProps",
            json!({ "layer": layer_id.0, "pinId": pin.id.0, "fixedRotate": !pin.fixed_rotate }),
        ));
        clicked = true;
    }
    if ui.button(tl!("Reset Pin Pose")).clicked() {
        let mut payload = Map::new();
        payload.insert("layer".to_owned(), json!(layer_id.0));
        payload.insert("frame".to_owned(), json!(f));
        payload.insert("pinId".to_owned(), json!(pin.id.0));
        payload.insert("dx".to_owned(), json!(0.0));
        payload.insert("dy".to_owned(), json!(0.0));
        if pin.fixed_rotate || pin.keep_world_angle {
            payload.insert("rotate".to_owned(), json!(0.0));
        }
        out.commands.push(("animation.puppet.setKey", Value::Object(payload)));
        clicked = true;
    }
    ui.separator();
    clicked |= render_pin_rig_context_items(ui, layer_id, frame, rig, pin, out);
    ui.separator();
    if ui.add_enabled(pin.depth < MAX_PUPPET_DEPTH, egui::Button::new(tl!("Depth +1"))).clicked() {
        let d = pin.depth.saturating_add(1).clamp(-MAX_PUPPET_DEPTH, MAX_PUPPET_DEPTH);
        out.commands.push(("animation.puppet.setPinProps", json!({ "layer": layer_id.0, "pinId": pin.id.0, "depth": d })));
        clicked = true;
    }
    if ui.add_enabled(pin.depth > -MAX_PUPPET_DEPTH, egui::Button::new(tl!("Depth -1"))).clicked() {
        let d = pin.depth.saturating_sub(1).clamp(-MAX_PUPPET_DEPTH, MAX_PUPPET_DEPTH);
        out.commands.push(("animation.puppet.setPinProps", json!({ "layer": layer_id.0, "pinId": pin.id.0, "depth": d })));
        clicked = true;
    }
    ui.separator();
    if ui.button(tl!("Remove Pin")).clicked() {
        out.clear_selected_pin = true;
        out.commands.push(("animation.puppet.removePin", json!({ "layer": layer_id.0, "pinId": pin.id.0 })));
        clicked = true;
    }
    clicked
}

struct PinMenuCtx<'a> {
    doc_id: u64,
    layer_id: LayerId,
    frame: usize,
    eff_puppet: Option<&'a LayerPuppet>,
    committed: Option<&'a LayerPuppet>,
    pins_hit: &'a [(PuppetPinId, Pos2, Option<Pos2>)],
}

fn handle_pin_context_menu(app: &mut PhotocraftApp, ui: &egui::Ui, m: &PinMenuCtx<'_>, out: &mut PuppetOverlayCollect) {
    let (menu_id, state_id) = pin_menu_ids(m.doc_id, m.layer_id);
    if app.ui.timeline.playing || app.ui.timeline.puppet_pin_drag.is_some() {
        ui.ctx().data_mut(|d| d.remove::<(u32, Pos2)>(state_id));
        return;
    }
    if ui.input(|i| i.pointer.secondary_clicked())
        && let Some(pos) = ui.input(|i| i.pointer.interact_pos())
    {
        let selected = app.ui.timeline.layer_motion_ui.selected_puppet_pin.map(PuppetPinId);
        if let Some((pin_id, _)) = hit_test_puppet_pins(pos, m.pins_hit, selected) {
            app.ui.canvas_tool_menu = None;
            app.ui.timeline.layer_motion_ui.selected_puppet_pin = Some(pin_id.0);
            ui.ctx().data_mut(|d| d.insert_temp(state_id, (pin_id.0, pos)));
            crate::canvas_popup::mark_open(ui.ctx(), menu_id);
        }
    }
    let Some((menu_pin_raw, menu_pos)) = ui.ctx().data(|d| d.get_temp::<(u32, Pos2)>(state_id)) else {
        return;
    };
    let Some(rig) = m.eff_puppet else {
        ui.ctx().data_mut(|d| d.remove::<(u32, Pos2)>(state_id));
        return;
    };
    let Some(pin) = rig.pin(PuppetPinId(menu_pin_raw)) else {
        ui.ctx().data_mut(|d| d.remove::<(u32, Pos2)>(state_id));
        return;
    };
    let committed_pin = m.committed.and_then(|c| c.pin(pin.id));
    let mut item_clicked = false;
    let area = egui::Area::new(menu_id)
        .order(egui::Order::Foreground)
        .fixed_pos(menu_pos)
        .show(ui.ctx(), |ui| {
            egui::Frame::popup(ui.style()).show(ui, |ui| {
                ui.set_min_width(148.0);
                item_clicked = render_pin_context_menu_items(ui, m.layer_id, m.frame, rig, pin, committed_pin, out);
            });
        });
    let esc = ui.input(|i| i.key_pressed(egui::Key::Escape));
    if item_clicked || esc || crate::canvas_popup::outside_pressed(ui.ctx(), menu_id, area.response.rect) {
        ui.ctx().data_mut(|d| d.remove::<(u32, Pos2)>(state_id));
    }
}

fn paint_puppet_dirty_strip(
    ui: &mut egui::Ui,
    painter: &egui::Painter,
    canvas_rect: Rect,
    bar_rect: Rect,
    frame: usize,
    t: &Tokens,
    out: &mut PuppetOverlayCollect,
) -> Rect {
    let msg = format!("Unkeyed puppet F{} (Auto-Key OFF)", frame + 1);
    let wg = painter.layout_no_wrap(msg, crate::theme::semibold(10.0), t.warning);
    let warn_w = (wg.size().x + 140.0).clamp(240.0, (canvas_rect.width() - 24.0).max(240.0));
    let warn_rect = Rect::from_center_size(pos2(canvas_rect.center().x, bar_rect.bottom() + 14.0), vec2(warn_w, 22.0));

    painter.rect_filled(warn_rect, CornerRadius::from(4.0), t.card);
    painter.rect_stroke(warn_rect, CornerRadius::from(4.0), Stroke::new(1.2, t.warning), egui::StrokeKind::Inside);
    painter.galley(pos2(warn_rect.left() + 8.0, warn_rect.center().y - wg.size().y * 0.5), wg, t.warning);

    let disc_rect = Rect::from_min_size(pos2(warn_rect.right() - 52.0, warn_rect.top() + 2.5), vec2(46.0, 17.0));
    let key_rect = Rect::from_min_size(pos2(disc_rect.left() - 68.0, warn_rect.top() + 2.5), vec2(64.0, 17.0));

    let key_resp = ui.interact(key_rect, ui.make_persistent_id("puppet-banner-key-now"), Sense::click());
    painter.rect_filled(key_rect, CornerRadius::from(3.0), if key_resp.hovered() { t.warning } else { t.accent_soft });
    painter.rect_stroke(key_rect, CornerRadius::from(3.0), Stroke::new(1.0, t.warning), egui::StrokeKind::Inside);
    painter.text(key_rect.center(), egui::Align2::CENTER_CENTER, tl!("Key Now"), egui::FontId::monospace(9.0), t.text);
    if key_resp.on_hover_text(tl!("Commit previewed puppet pin poses at current frame")).clicked() {
        out.key_now = true;
    }

    let disc_resp = ui.interact(disc_rect, ui.make_persistent_id("puppet-banner-discard"), Sense::click());
    painter.rect_filled(disc_rect, CornerRadius::from(3.0), if disc_resp.hovered() { t.hover } else { t.field });
    painter.rect_stroke(disc_rect, CornerRadius::from(3.0), Stroke::new(1.0, t.field_border), egui::StrokeKind::Inside);
    painter.text(disc_rect.center(), egui::Align2::CENTER_CENTER, tl!("Discard"), egui::FontId::monospace(9.0), t.text_dim);
    if disc_resp.on_hover_text(tl!("Discard unkeyed puppet preview (Esc)")).clicked() {
        out.discard = true;
    }

    bar_rect.union(warn_rect)
}

fn commit_unkeyed_puppet_preview_key_now(app: &mut PhotocraftApp, doc_id: u64, layer_id: LayerId, frame: usize) {
    let Some(preview) = app
        .ui
        .timeline
        .puppet_live_preview
        .as_ref()
        .filter(|p| p.doc_id == doc_id && p.layer_id == layer_id.0 && p.frame == frame)
        .cloned()
    else {
        return;
    };
    let committed = app
        .session
        .active()
        .and_then(|st| st.doc.layer(layer_id))
        .and_then(|l| l.anim_puppet.as_deref())
        .cloned();
    let f = frame as f64;
    let build_entry = |pin: &PuppetPinTrack| -> Value {
        let dx = pin.dx.eval_at_f64(f, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
        let dy = pin.dy.eval_at_f64(f, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
        let mut obj = Map::new();
        obj.insert("pinId".to_owned(), json!(pin.id.0));
        obj.insert("dx".to_owned(), json!(dx));
        obj.insert("dy".to_owned(), json!(dy));
        if pin.fixed_rotate || pin.keep_world_angle {
            let rot = pin.rotate.eval_at_f64(f, 0.0, -MAX_PUPPET_ROTATION_DEG, MAX_PUPPET_ROTATION_DEG);
            obj.insert("rotate".to_owned(), json!(rot));
        }
        Value::Object(obj)
    };
    let mut pins_arr: Vec<Value> = preview
        .puppet
        .pins
        .iter()
        .filter(|pin| {
            let Some(cp) = committed.as_ref().and_then(|c| c.pin(pin.id)) else {
                return true;
            };
            let pdx = pin.dx.eval_at_f64(f, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
            let pdy = pin.dy.eval_at_f64(f, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
            let prot = pin.rotate.eval_at_f64(f, 0.0, -MAX_PUPPET_ROTATION_DEG, MAX_PUPPET_ROTATION_DEG);
            let cdx = cp.dx.eval_at_f64(f, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
            let cdy = cp.dy.eval_at_f64(f, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
            let crot = cp.rotate.eval_at_f64(f, 0.0, -MAX_PUPPET_ROTATION_DEG, MAX_PUPPET_ROTATION_DEG);
            (pdx - cdx).abs() > 1e-4
                || (pdy - cdy).abs() > 1e-4
                || ((pin.fixed_rotate || pin.keep_world_angle) && (prot - crot).abs() > 1e-4)
        })
        .map(build_entry)
        .collect();
    if pins_arr.is_empty() {
        pins_arr = preview.puppet.pins.iter().map(build_entry).collect();
    }
    app.ui.timeline.puppet_live_preview = None;
    if pins_arr.is_empty() {
        return;
    }
    let payload = json!({
        "layer": layer_id.0,
        "frame": frame as u32,
        "pins": pins_arr,
    });
    if let Err(err) = app.run("animation.puppet.setKey", payload) {
        app.ui.status = err;
        app.ui.status_error = true;
    }
}

fn apply_overlay_collect(app: &mut PhotocraftApp, doc_id: u64, layer_id: LayerId, frame: usize, collect: PuppetOverlayCollect) {
    if collect.exit {
        app.ui.timeline.layer_motion_ui.puppet_edit_on_canvas = false;
        app.ui.timeline.puppet_pin_drag = None;
        app.ui.timeline.puppet_banner_rect = None;
        return;
    }
    if collect.discard {
        app.ui.timeline.puppet_live_preview = None;
    } else if collect.key_now {
        commit_unkeyed_puppet_preview_key_now(app, doc_id, layer_id, frame);
    }
    if collect.clear_selected_pin {
        app.ui.timeline.layer_motion_ui.selected_puppet_pin = None;
    }
    if !collect.commands.is_empty() {
        app.ui.timeline.puppet_live_preview = None;
        for (cmd, params) in collect.commands {
            if let Err(err) = app.run(cmd, params) {
                app.ui.status = err;
                app.ui.status_error = true;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_ik_flip_pills(
    ui: &mut egui::Ui,
    painter: &egui::Painter,
    puppet: &LayerPuppet,
    pins_scr: &[PuppetPinScreen],
    selected: Option<PuppetPinId>,
    hovered_pin: Option<PuppetPinId>,
    layer_id: LayerId,
    t: &Tokens,
    out: &mut PuppetOverlayCollect,
) -> Option<Rect> {
    let mut union_rect: Option<Rect> = None;
    for tip_pin in &puppet.pins {
        if !tip_pin.ik_enabled {
            continue;
        }
        let Some((root_id, mid_id, tip_id)) = puppet.ik_chain(tip_pin.id) else {
            continue;
        };
        let active = selected == Some(tip_id)
            || selected == Some(mid_id)
            || hovered_pin == Some(tip_id)
            || hovered_pin == Some(mid_id);
        if !active {
            continue;
        }
        let Some(mid_scr) = pins_scr.iter().find(|p| p.id == mid_id).map(|p| p.dst_scr) else {
            continue;
        };
        let offset = match (
            pins_scr.iter().find(|p| p.id == root_id).map(|p| p.dst_scr),
            pins_scr.iter().find(|p| p.id == tip_id).map(|p| p.dst_scr),
        ) {
            (Some(r), Some(tp)) => {
                let chord_mid = pos2((r.x + tp.x) * 0.5, (r.y + tp.y) * 0.5);
                let away = mid_scr - chord_mid;
                if away.length_sq() > 4.0 {
                    away.normalized() * 24.0
                } else {
                    vec2(18.0, -18.0)
                }
            }
            _ => vec2(18.0, -18.0),
        };
        let pill_rect = Rect::from_center_size(mid_scr + offset, vec2(44.0, 18.0));
        let resp = ui.interact(pill_rect, ui.make_persistent_id(("puppet-ik-flip", layer_id.0, tip_id.0)), Sense::click());
        let bg = if resp.hovered() { t.warning } else { t.card };
        let fg = if resp.hovered() { t.primary_text } else { t.warning };
        painter.rect_filled(pill_rect, CornerRadius::from(4.0), bg);
        painter.rect_stroke(pill_rect, CornerRadius::from(4.0), Stroke::new(1.2, t.warning), egui::StrokeKind::Inside);
        let icon_rect = Rect::from_min_size(pos2(pill_rect.left() + 4.0, pill_rect.top() + 3.0), vec2(12.0, 12.0));
        crate::icons::paint(ui, icon_rect, "arrow-left-right", 10.5, fg);
        painter.text(
            pos2(icon_rect.right() + 2.0, pill_rect.center().y),
            egui::Align2::LEFT_CENTER,
            tl!("Flip"),
            egui::FontId::monospace(9.0),
            fg,
        );
        if resp.on_hover_text(tl!("Flip 2-Bone IK elbow bend direction")).clicked() {
            out.commands.push((
                "animation.puppet.setPinProps",
                json!({ "layer": layer_id.0, "pinId": tip_id.0, "ikFlipBend": !tip_pin.ik_flip_bend }),
            ));
        }
        union_rect = Some(union_rect.map_or(pill_rect, |u| u.union(pill_rect)));
    }
    union_rect
}

/// Paints Puppet Warp pins, rotation ring, right-click context menu, top-center `PUPPET WARP`
/// banner, and Auto-Key OFF dirty strip on the primary canvas.
pub(crate) fn paint_puppet_overlay(
    app: &mut PhotocraftApp,
    ui: &mut egui::Ui,
    painter: &egui::Painter,
    xf: &ViewXform,
    doc: &Document,
    canvas_rect: Rect,
    t: &Tokens,
) {
    app.ui.timeline.puppet_banner_rect = None;
    let Some((doc_id, layer_id, frame)) = puppet_mode_target(app) else {
        return;
    };
    if doc.id.0 != doc_id {
        return;
    }
    let Some(layer) = doc.layer(layer_id) else {
        return;
    };

    let rest_pose = app.ui.timeline.layer_motion_ui.rest_pose;
    let eff_puppet = effective_layer_puppet(app, doc, layer, frame);
    let selected = app.ui.timeline.layer_motion_ui.selected_puppet_pin.map(PuppetPinId);
    let mut pins_hit = Vec::new();
    let mut collect = PuppetOverlayCollect::default();
    let mut flip_pill_union: Option<Rect> = None;
    if !app.ui.timeline.playing
        && let Some(puppet) = eff_puppet.as_ref()
    {
        let world = effective_layer_world_affine(app, doc, layer_id, frame);
        let pins_scr = collect_pins_screen(puppet, layer.anim_puppet.as_deref(), &world, xf, frame, selected, rest_pose);
        paint_puppet_pins_visuals(painter, &pins_scr, selected, t);
        pins_hit = pins_hit_tuples(&pins_scr);
        if !rest_pose && app.ui.timeline.puppet_pin_drag.is_none() {
            let hover_pin = ui
                .input(|i| i.pointer.hover_pos())
                .and_then(|hp| hit_test_puppet_pins(hp, &pins_hit, selected).map(|(id, _)| id));
            flip_pill_union = paint_ik_flip_pills(ui, painter, puppet, &pins_scr, selected, hover_pin, layer_id, t, &mut collect);
        }
    }

    handle_pin_context_menu(
        app,
        ui,
        &PinMenuCtx {
            doc_id,
            layer_id,
            frame,
            eff_puppet: eff_puppet.as_ref(),
            committed: layer.anim_puppet.as_deref(),
            pins_hit: &pins_hit,
        },
        &mut collect,
    );

    let pin_count = eff_puppet.as_ref().map_or(0, |p| p.pins.len());
    let mode_tag = if rest_pose {
        "REST POSE"
    } else if app.ui.timeline.layer_motion_ui.auto_key {
        "AUTO-KEY"
    } else {
        "PREVIEW"
    };
    let layer_name = sanitize_ascii_truncated(&layer.name, 20);
    let label = format!("PUPPET WARP: {layer_name} ({mode_tag}) [{pin_count} pins]");
    let label_g = painter.layout_no_wrap(label, crate::theme::semibold(10.5), t.accent_text);
    let bar_w = (label_g.size().x + 68.0).clamp(220.0, (canvas_rect.width() - 24.0).max(220.0));
    let bar_rect = Rect::from_center_size(pos2(canvas_rect.center().x, canvas_rect.top() + 20.0), vec2(bar_w, 24.0));

    painter.rect_filled(bar_rect, CornerRadius::from(4.0), t.card);
    painter.rect_stroke(bar_rect, CornerRadius::from(4.0), Stroke::new(1.5, t.accent), egui::StrokeKind::Inside);
    painter.galley(pos2(bar_rect.left() + 10.0, bar_rect.center().y - label_g.size().y * 0.5), label_g, t.accent_text);

    let exit_rect = Rect::from_min_size(pos2(bar_rect.right() - 48.0, bar_rect.top() + 3.0), vec2(42.0, 18.0));
    let exit_resp = ui.interact(exit_rect, ui.make_persistent_id("puppet-banner-exit"), Sense::click());
    painter.rect_filled(exit_rect, CornerRadius::from(3.0), if exit_resp.hovered() { t.accent } else { t.accent_soft });
    painter.rect_stroke(exit_rect, CornerRadius::from(3.0), Stroke::new(1.0, t.accent), egui::StrokeKind::Inside);
    painter.text(
        exit_rect.center(),
        egui::Align2::CENTER_CENTER,
        tl!("Exit"),
        egui::FontId::monospace(9.5),
        if exit_resp.hovered() { t.primary_text } else { t.accent_text },
    );
    if exit_resp.on_hover_text(tl!("Exit Puppet Warp Edit Pins mode (Esc)")).clicked() {
        collect.exit = true;
    }

    let show_dirty = !app.ui.timeline.layer_motion_ui.auto_key
        && app
            .ui
            .timeline
            .puppet_live_preview
            .as_ref()
            .is_some_and(|p| p.doc_id == doc_id && p.layer_id == layer_id.0 && p.frame == frame && !p.dragging);
    let banner_union = if show_dirty {
        paint_puppet_dirty_strip(ui, painter, canvas_rect, bar_rect, frame, t, &mut collect)
    } else {
        bar_rect
    };
    let banner_union = match flip_pill_union {
        Some(fr) => banner_union.union(fr),
        None => banner_union,
    };
    app.ui.timeline.puppet_banner_rect = Some(banner_union);

    apply_overlay_collect(app, doc_id, layer_id, frame, collect);
}

/// Returns a Puppet Warp cursor icon (hiding brush outlines) whenever Edit Pins mode is ready.
pub(crate) fn puppet_owns_cursor(
    app: &PhotocraftApp,
    xf: &ViewXform,
    response: &egui::Response,
    mods: Modifiers,
) -> Option<CursorIcon> {
    let (_, layer_id, frame) = puppet_edit_ready(app)?;
    if app.ui.timeline.puppet_pin_drag.is_some() {
        return Some(CursorIcon::Grabbing);
    }
    let hover = response.hover_pos()?;
    if app.ui.timeline.puppet_banner_rect.is_some_and(|r| r.contains(hover)) {
        return Some(CursorIcon::Default);
    }
    let doc = &app.session.active()?.doc;
    let layer = doc.layer(layer_id)?;
    let Some(puppet) = effective_layer_puppet(app, doc, layer, frame) else {
        return Some(CursorIcon::Crosshair);
    };
    let rest_pose = app.ui.timeline.layer_motion_ui.rest_pose;
    let world = effective_layer_world_affine(app, doc, layer_id, frame);
    let selected = app.ui.timeline.layer_motion_ui.selected_puppet_pin.map(PuppetPinId);
    let pins_scr = collect_pins_screen(&puppet, layer.anim_puppet.as_deref(), &world, xf, frame, selected, rest_pose);
    match hit_test_puppet_screen(hover, &pins_scr, selected) {
        Some((_, PuppetPinDragKind::Move)) if mods.alt => Some(CursorIcon::NotAllowed),
        Some((_, PuppetPinDragKind::Radius)) => Some(CursorIcon::ResizeHorizontal),
        Some(_) => Some(CursorIcon::Grab),
        None => Some(CursorIcon::Crosshair),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use photocraft_doc::camera::CameraInterp;
    use photocraft_doc::motion::ScalarKey;

    #[allow(clippy::too_many_arguments)]
    fn make_pin_drag(
        kind: PuppetPinDragKind,
        puppet: LayerPuppet,
        pin_id: PuppetPinId,
        world_inv: Affine,
        start_local: [f64; 2],
        start_dx: f32,
        start_dy: f32,
        start_rotate: f32,
    ) -> PuppetPinDrag {
        let src = puppet.pin(pin_id).map_or([0.0, 0.0], |p| p.src);
        let dst = [f64::from(src[0]) + f64::from(start_dx), f64::from(src[1]) + f64::from(start_dy)];
        let prev_angle_rad = (start_local[1] - dst[1]).atan2(start_local[0] - dst[0]);
        PuppetPinDrag {
            doc_id: 1,
            layer_id: 1,
            frame: 0,
            pin_id,
            kind,
            rest_pose: false,
            start_src: src,
            current_src: src,
            start_radius: 0.0,
            current_radius: 0.0,
            start_dx,
            start_dy,
            start_rotate,
            current_dx: start_dx,
            current_dy: start_dy,
            current_rotate: start_rotate,
            base_puppet: puppet,
            pre_drag_preview: None,
            layer_world_inv: world_inv,
            start_pointer_local: start_local,
            prev_angle_rad,
            accum_rot_deg: 0.0,
            moved: false,
        }
    }

    fn assert_hit_test_and_drag_math() {
        let p1 = PuppetPinId(1);
        let p2 = PuppetPinId(2);
        let p1_pos = pos2(100.0, 100.0);
        let p2_pos = pos2(122.0, 100.0);
        // Place p1's rotation handle directly on top of p2's body; selected rotation handle must win.
        let pins = vec![(p1, p1_pos, Some(p2_pos)), (p2, p2_pos, None)];
        assert_eq!(
            hit_test_puppet_pins(p2_pos + vec2(2.0, -1.0), &pins, Some(p1)),
            Some((p1, PuppetPinDragKind::Rotate)),
            "selected pin rotation handle must have priority over pin body"
        );
        assert_eq!(
            hit_test_puppet_pins(p1_pos + vec2(3.0, 2.0), &pins, Some(p1)),
            Some((p1, PuppetPinDragKind::Move)),
            "pin body hit within PIN_HIT_PX must return Move"
        );
        assert_eq!(hit_test_puppet_pins(pos2(300.0, 300.0), &pins, Some(p1)), None);

        // Build simple rig with 1 pin at (50, 50) for Move + Rotate math.
        let mut rig = LayerPuppet::default();
        let pid = rig.add_pin([50.0, 50.0], Some("P1".to_owned())).expect("add pin");
        rig.pin_mut(pid).expect("pin").fixed_rotate = true;

        // Move free & Shift H/V lock.
        let mut mv = make_pin_drag(PuppetPinDragKind::Move, rig.clone(), pid, Affine::IDENTITY, [50.0, 50.0], 0.0, 0.0, 0.0);
        assert!(compute_puppet_pin_drag(&mut mv, [82.0, 61.0], Modifiers::NONE));
        assert!((mv.current_dx - 32.0).abs() < 1e-4);
        assert!((mv.current_dy - 11.0).abs() < 1e-4);
        assert!(compute_puppet_pin_drag(&mut mv, [82.0, 61.0], Modifiers::SHIFT));
        assert!((mv.current_dx - 32.0).abs() < 1e-4);
        assert!(mv.current_dy.abs() < 1e-4);

        // Rotate unwrapped >360 deg + Shift 15-deg snap.
        let mut rot = make_pin_drag(PuppetPinDragKind::Rotate, rig.clone(), pid, Affine::IDENTITY, [90.0, 50.0], 0.0, 0.0, 0.0);
        for step in 1..=9 {
            let a = f64::from(step) * 45.0_f64.to_radians();
            assert!(compute_puppet_pin_drag(&mut rot, [50.0 + 40.0 * a.cos(), 50.0 + 40.0 * a.sin()], Modifiers::NONE));
        }
        assert!((rot.current_rotate - 405.0).abs() < 1e-3, "expected 405 deg unwrapped, got {}", rot.current_rotate);
        let a_snap = (405.0_f64 + 6.0).to_radians();
        assert!(compute_puppet_pin_drag(&mut rot, [50.0 + 40.0 * a_snap.cos(), 50.0 + 40.0 * a_snap.sin()], Modifiers::SHIFT));
        assert!((rot.current_rotate - 405.0).abs() < 1e-3, "Shift must snap to 15-deg increment");

        // Inverse-transformed dragging inside a rotated (90 deg) + scaled (2x) + translated parent Group rig.
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({ "width": 200, "height": 200 })).expect("new doc");
        let child_reply = app.run("layer.new.layer", json!({ "name": "Child" })).expect("child");
        let child_id = LayerId(child_reply["layer"].as_u64().expect("child id"));
        let group_reply = app.run("layer.groupLayers", json!({ "name": "RigGroup" })).expect("group");
        let group_id = LayerId(group_reply["layer"].as_u64().expect("group id"));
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
        let world = effective_layer_world_affine(&app, doc, child_id, 0);
        let world_inv = world.inverse().expect("invertible world affine");
        let start_doc = [120.0, 90.0];
        let end_doc = [150.0, 130.0];
        let start_local = world_inv.apply(Point::new(start_doc[0], start_doc[1]));
        let mut child_mv = make_pin_drag(
            PuppetPinDragKind::Move,
            rig,
            pid,
            world_inv,
            [start_local.x, start_local.y],
            0.0,
            0.0,
            0.0,
        );
        assert!(compute_puppet_pin_drag(&mut child_mv, end_doc, Modifiers::NONE));
        let before_w = world.apply(Point::new(50.0, 50.0));
        let after_w = world.apply(Point::new(50.0 + f64::from(child_mv.current_dx), 50.0 + f64::from(child_mv.current_dy)));
        assert!(((after_w.x - before_w.x) - (end_doc[0] - start_doc[0])).abs() < 1e-3);
        assert!(((after_w.y - before_w.y) - (end_doc[1] - start_doc[1])).abs() < 1e-3);
    }

    #[test]
    fn puppet_hit_test_parent_rig_drag_math_commit_and_escape_priority() {
        assert_hit_test_and_drag_math();

        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({ "width": 128, "height": 128 })).expect("new doc");
        app.run("timeline.create", json!({ "duration": 10, "fps": 24.0 })).expect("timeline");
        let (doc_id, layer_id) = {
            let st = app.session.active().expect("doc");
            (st.doc.id.0, st.active_layer.expect("layer"))
        };
        app.run("animation.puppet.addPin", json!({ "layer": layer_id.0, "x": 40.0, "y": 40.0, "fixedRotate": true }))
            .expect("add pin");
        let base_rig = app
            .session
            .active()
            .expect("doc")
            .doc
            .layer(layer_id)
            .expect("layer")
            .anim_puppet
            .as_deref()
            .expect("rig")
            .clone();

        // Auto-Key ON: commits 1 atomic Undo step.
        app.ui.timeline.layer_motion_ui.auto_key = true;
        let undo_before = app.session.active().expect("doc").history.entries().len();
        let mut mv = make_pin_drag(PuppetPinDragKind::Move, base_rig.clone(), PuppetPinId(1), Affine::IDENTITY, [40.0, 40.0], 0.0, 0.0, 0.0);
        mv.doc_id = doc_id;
        mv.layer_id = layer_id.0;
        mv.frame = 0;
        assert!(compute_puppet_pin_drag(&mut mv, [60.0, 50.0], Modifiers::NONE));
        commit_puppet_pin_drag(&mut app, mv);
        let st = app.session.active().expect("doc");
        assert_eq!(st.history.entries().len(), undo_before + 1, "Auto-Key ON must commit 1 Undo step");
        let pin1 = st.doc.layer(layer_id).expect("layer").anim_puppet.as_deref().expect("rig").pin(PuppetPinId(1)).expect("pin1");
        assert!((pin1.dx.key_at(0).expect("dx key").value - 20.0).abs() < 1e-4);
        assert!((pin1.dy.key_at(0).expect("dy key").value - 10.0).abs() < 1e-4);

        // Auto-Key OFF on unkeyed frame 4: retains resting dragging: false preview -> is_preview_interactive_drag == false.
        app.run("timeline.setFrame", json!({ "frame": 4 })).expect("frame 4");
        app.ui.timeline.layer_motion_ui.auto_key = false;
        crate::panels::layer_motion_panel::set_puppet_edit_on_canvas(&mut app, true);
        let rig_f4 = app
            .session
            .active()
            .expect("doc")
            .doc
            .layer(layer_id)
            .expect("layer")
            .anim_puppet
            .as_deref()
            .expect("rig")
            .clone();
        let mut mv_off = make_pin_drag(PuppetPinDragKind::Move, rig_f4.clone(), PuppetPinId(1), Affine::IDENTITY, [60.0, 50.0], 20.0, 10.0, 0.0);
        mv_off.doc_id = doc_id;
        mv_off.layer_id = layer_id.0;
        mv_off.frame = 4;
        assert!(compute_puppet_pin_drag(&mut mv_off, [75.0, 55.0], Modifiers::NONE));
        commit_puppet_pin_drag(&mut app, mv_off);

        let resting = app.ui.timeline.puppet_live_preview.clone().expect("resting preview retained");
        assert!(!resting.dragging, "resting puppet preview must have dragging = false");
        assert!(
            !crate::canvas::camera_overlay::is_preview_interactive_drag(&app),
            "resting puppet preview must not hold Camera Monitor/PiP at half resolution"
        );

        // Active drag on top of resting preview -> strict 3-step Esc priority.
        let mut drag2 = make_pin_drag(PuppetPinDragKind::Rotate, rig_f4, PuppetPinId(1), Affine::IDENTITY, [80.0, 50.0], 35.0, 15.0, 0.0);
        drag2.doc_id = doc_id;
        drag2.layer_id = layer_id.0;
        drag2.frame = 4;
        drag2.pre_drag_preview = Some(resting.clone());
        app.ui.timeline.puppet_pin_drag = Some(drag2);
        app.ui.timeline.puppet_live_preview = Some(PuppetLivePreview { dragging: true, ..resting.clone() });
        app.ui.timeline.puppet_banner_rect = Some(Rect::from_min_size(pos2(10.0, 10.0), vec2(200.0, 24.0)));
        assert!(crate::canvas::camera_overlay::is_preview_interactive_drag(&app), "active pin drag must enable interactive drag");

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

        assert!(run_esc(&mut app), "Esc 1 must cancel active pin drag");
        assert!(app.ui.timeline.puppet_pin_drag.is_none());
        assert_eq!(app.ui.timeline.puppet_live_preview, Some(resting));
        assert!(app.ui.timeline.layer_motion_ui.puppet_edit_on_canvas);

        assert!(run_esc(&mut app), "Esc 2 must discard resting puppet preview");
        assert!(app.ui.timeline.puppet_live_preview.is_none());
        assert!(app.ui.timeline.layer_motion_ui.puppet_edit_on_canvas);

        assert!(run_esc(&mut app), "Esc 3 must exit puppet_edit_on_canvas");
        assert!(!app.ui.timeline.layer_motion_ui.puppet_edit_on_canvas);
        assert!(app.ui.timeline.puppet_banner_rect.is_none());
    }

    #[test]
    fn puppet_canvas_mode_mutual_exclusion_and_rest_pose_flattening() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({ "width": 64, "height": 64 })).expect("new doc");
        app.run("timeline.create", json!({ "duration": 10, "fps": 24.0 })).expect("timeline");
        let (doc_id, layer_id) = {
            let st = app.session.active().expect("doc");
            (st.doc.id.0, st.active_layer.expect("layer"))
        };
        app.run("animation.puppet.addPin", json!({ "layer": layer_id.0, "x": 20.0, "y": 20.0 })).expect("add pin");

        // Arm all conflicting canvas modes, then enter Puppet Edit Pins.
        app.ui.timeline.layer_motion_ui.edit_on_canvas = true;
        app.ui.timeline.layer_motion_ui.rest_pose = true;
        app.ui.timeline.camera_edit_on_canvas = true;
        app.ui.timeline.anim_fx_ui.pin_brush_active = true;
        app.ui.timeline.onion.shift_trace_editing = true;

        crate::panels::layer_motion_panel::set_puppet_edit_on_canvas(&mut app, true);
        assert!(app.ui.timeline.layer_motion_ui.puppet_edit_on_canvas);
        assert!(!app.ui.timeline.layer_motion_ui.edit_on_canvas);
        assert!(!app.ui.timeline.layer_motion_ui.rest_pose);
        assert!(!app.ui.timeline.camera_edit_on_canvas);
        assert!(!app.ui.timeline.anim_fx_ui.pin_brush_active);
        assert!(!app.ui.timeline.onion.shift_trace_editing);

        // Entering Rest Pose disarms puppet_edit_on_canvas and flattens anim_puppet.enabled in display_doc without mutating committed doc.
        crate::panels::layer_motion_panel::set_rest_pose(&mut app, true);
        assert!(app.ui.timeline.layer_motion_ui.rest_pose);
        assert!(!app.ui.timeline.layer_motion_ui.puppet_edit_on_canvas);

        let (rest_doc, rest_key) = crate::canvas::display_doc(&mut app, 0);
        assert_ne!(rest_key, 0, "Rest Pose on puppet-rigged layer must produce a non-zero preview key");
        assert!(
            !rest_doc
                .layer(layer_id)
                .expect("layer in rest_doc")
                .anim_puppet
                .as_deref()
                .expect("puppet in rest_doc")
                .enabled,
            "Rest Pose must disable anim_puppet.enabled in display_doc"
        );
        assert!(
            app.session
                .active()
                .expect("doc")
                .doc
                .layer(layer_id)
                .expect("layer")
                .anim_puppet
                .as_deref()
                .expect("committed puppet")
                .enabled,
            "Rest Pose must not mutate committed doc"
        );
        crate::panels::layer_motion_panel::set_rest_pose(&mut app, false);

        // puppet_live_preview applies ONLY on its matching frame.
        let mut preview_rig = app
            .session
            .active()
            .expect("doc")
            .doc
            .layer(layer_id)
            .expect("layer")
            .anim_puppet
            .as_deref()
            .expect("rig")
            .clone();
        preview_rig.pin_mut(PuppetPinId(1)).expect("pin1").dx.set_key(
            ScalarKey { frame: 3, value: 25.0, interp: CameraInterp::Linear, breakdown: false },
            0.0,
            -MAX_PUPPET_COORD_PX,
            MAX_PUPPET_COORD_PX,
        );
        app.ui.timeline.puppet_live_preview = Some(PuppetLivePreview {
            doc_id,
            layer_id: layer_id.0,
            frame: 3,
            puppet: preview_rig,
            dragging: false,
        });

        let (doc_f0, key_f0) = crate::canvas::display_doc(&mut app, 0);
        assert_eq!(key_f0, 0, "puppet preview for frame 3 must be ignored on frame 0");
        assert!(doc_f0.layer(layer_id).expect("layer").anim_puppet.as_deref().expect("rig").pin(PuppetPinId(1)).expect("pin").dx.is_empty());

        app.run("timeline.setFrame", json!({ "frame": 3 })).expect("seek frame 3");
        let (doc_f3, key_f3) = crate::canvas::display_doc(&mut app, 0);
        assert_ne!(key_f3, 0, "puppet preview for frame 3 must apply on frame 3");
        let ev = doc_f3.layer(layer_id).expect("layer").anim_puppet.as_deref().expect("rig").eval_at(3);
        assert!((ev[0].dst[0] - 45.0).abs() < 1e-4, "expected preview dst.x == 45.0, got {}", ev[0].dst[0]);
    }

    #[test]
    fn ik_tip_drag_starts_from_clamped_visual_position_without_dead_zone() {
        let mut rig = LayerPuppet::default();
        let root = rig.add_pin([0.0, 0.0], Some("Root".to_owned())).expect("root");
        let mid = rig.add_pin([50.0, 0.0], Some("Mid".to_owned())).expect("mid");
        let tip = rig.add_pin([100.0, 0.0], Some("Tip".to_owned())).expect("tip");
        rig.pin_mut(mid).expect("mid").parent_id = Some(root);
        {
            let t = rig.pin_mut(tip).expect("tip");
            t.parent_id = Some(mid);
            t.ik_enabled = true;
            // Over-extend the IK tip far beyond maximum 100px two-bone arm reach.
            t.dx.set_key(
                ScalarKey { frame: 0, value: 400.0, interp: CameraInterp::Linear, breakdown: false },
                0.0,
                -MAX_PUPPET_COORD_PX,
                MAX_PUPPET_COORD_PX,
            );
            t.dy.set_key(
                ScalarKey { frame: 0, value: 300.0, interp: CameraInterp::Linear, breakdown: false },
                0.0,
                -MAX_PUPPET_COORD_PX,
                MAX_PUPPET_COORD_PX,
            );
        }
        rig.sanitize();

        let tip_pin = rig.pin(tip).expect("tip");
        let ev_tip = rig.eval_at(0).into_iter().find(|p| p.id == tip).expect("eval tip");
        // Arm length is 100px from root (0,0), so visual tip is clamped well inside (500, 300).
        let clamped_reach = ev_tip.dst[0].hypot(ev_tip.dst[1]);
        assert!(clamped_reach <= 100.1, "expected visually clamped reach <= 100, got {clamped_reach}");

        let (start_dx, start_dy, dst) = pin_drag_start_offsets(&rig, tip_pin, 0);
        let expected_dx = (ev_tip.dst[0] - f64::from(tip_pin.src[0])) as f32;
        let expected_dy = (ev_tip.dst[1] - f64::from(tip_pin.src[1])) as f32;
        assert!((start_dx - expected_dx).abs() < 1e-4, "start_dx must match visually clamped position");
        assert!((start_dy - expected_dy).abs() < 1e-4, "start_dy must match visually clamped position");
        assert!((dst[0] - ev_tip.dst[0]).abs() < 1e-4 && (dst[1] - ev_tip.dst[1]).abs() < 1e-4);

        // Pulling 15px back toward root must immediately reduce reach with zero dead-zone.
        let mut drag = make_pin_drag(
            PuppetPinDragKind::Move,
            rig.clone(),
            tip,
            Affine::IDENTITY,
            ev_tip.dst,
            start_dx,
            start_dy,
            0.0,
        );
        let pull_doc = [ev_tip.dst[0] - 15.0, ev_tip.dst[1]];
        assert!(compute_puppet_pin_drag(&mut drag, pull_doc, Modifiers::NONE));
        let preview = preview_from_drag(&drag, true);
        let moved_tip = preview.puppet.eval_at(0).into_iter().find(|p| p.id == tip).expect("moved tip");
        assert!(
            (moved_tip.dst[0] - pull_doc[0]).abs() < 0.25 && (moved_tip.dst[1] - pull_doc[1]).abs() < 0.25,
            "dragging back an over-extended IK tip must respond immediately without dead-zone; got {:?}, want {:?}",
            moved_tip.dst,
            pull_doc
        );
    }
}
