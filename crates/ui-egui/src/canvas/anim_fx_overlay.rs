//! On-canvas Anim FX interaction & visualization:
//! - Interactive Motion Pin Mask Brush (`Pin` / `Move`, `Alt` flip, live stroke preview, 1-Undo commit).
//! - Cached translucent rubylith overlay for `motion_mask` (`MAX_MASK_CACHE = 4`, `MAX_MASK_SIDE = 1024`).
//! - Direct canvas gizmos for Light Rays sun origin (`source_x`/`source_y`), Water horizon (`horizon_y`),
//!   and Auto Cel-Shading Light Direction (`light_angle_deg`).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use egui::{Color32, CornerRadius, CursorIcon, FontId, PointerButton, Pos2, Rect, Stroke, StrokeKind, pos2, vec2};
use photocraft_doc::anim_fx::{AnimFxMask, LayerAnimFx};
use photocraft_doc::motion::AnimChannelId;
use photocraft_doc::{Document, LayerId};
use serde_json::json;

use super::paint::paint_mapped_image_at;
use super::view_xform::ViewXform;
use crate::PhotocraftApp;
use crate::panels::anim_fx_studio::AnimFxLivePreview;
use crate::panels::layer_motion_panel::{ChannelKeyState, channel_key_state, preview_motion_with_channels};
use crate::theme::Tokens;

const MAX_MASK_CACHE: usize = 4;
const MAX_MASK_SIDE: usize = 1024;
const BAND_OUT_ROWS: usize = 64;
const MAX_BAND_READ_PIXELS: usize = 2_097_152;
const MAX_PIN_STROKE_POINTS: usize = 4096;
const LIGHT_RAYS_HIT_RADIUS: f32 = 14.0;
const WATER_HORIZON_HIT_BAND: f32 = 12.0;
const CEL_LIGHT_RING_RADIUS: f32 = 56.0;
const CEL_LIGHT_HIT_RADIUS: f32 = 14.0;

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct AnimFxPinStroke {
    pub doc_id: u64,
    pub layer_id: u64,
    pub mode_pin: bool,
    pub points: Vec<[f32; 2]>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum AnimFxGizmoDrag {
    LightRaysOrigin { doc_id: u64, layer_id: u64, start_x: f32, start_y: f32 },
    WaterHorizon { doc_id: u64, layer_id: u64, start_y: f32 },
    CelLightAngle {
        doc_id: u64,
        layer_id: u64,
        frame: usize,
        start_angle_deg: f32,
        current_angle_deg: f32,
        keyed: bool,
        moved: bool,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct MaskOverlayKey {
    doc_id: u64,
    layer_id: u64,
    surface_fp: u64,
    invert: bool,
    rect: photocraft_geom::Rect,
}

struct MaskCacheEntry {
    stamp: u64,
    texture: Option<egui::TextureHandle>,
}

#[derive(Default)]
struct MaskOverlayCache {
    clock: u64,
    entries: HashMap<MaskOverlayKey, MaskCacheEntry>,
}

impl MaskOverlayCache {
    fn lookup(&mut self, key: &MaskOverlayKey) -> Option<Option<egui::TextureId>> {
        self.clock = self.clock.saturating_add(1);
        let stamp = self.clock;
        let entry = self.entries.get_mut(key)?;
        entry.stamp = stamp;
        Some(entry.texture.as_ref().map(egui::TextureHandle::id))
    }

    fn insert(&mut self, key: MaskOverlayKey, texture: Option<egui::TextureHandle>) -> Option<egui::TextureId> {
        while self.entries.len() >= MAX_MASK_CACHE {
            let victim = self.entries.iter().min_by_key(|(_, e)| e.stamp).map(|(k, _)| *k)?;
            self.entries.remove(&victim);
        }
        self.clock = self.clock.saturating_add(1);
        let id = texture.as_ref().map(egui::TextureHandle::id);
        self.entries.insert(key, MaskCacheEntry { stamp: self.clock, texture });
        id
    }
}

fn mask_overlay_cache(ctx: &egui::Context) -> Arc<Mutex<MaskOverlayCache>> {
    let id = egui::Id::unique("photocraft-anim-fx-mask-cache");
    ctx.data_mut(|d| Arc::clone(d.get_temp_mut_or_default::<Arc<Mutex<MaskOverlayCache>>>(id)))
}

/// Returns `Some((doc_id, layer_id))` only when the Motion Pin Brush is armed and editable on the canvas.
pub(crate) fn anim_fx_pin_brush_ready(app: &PhotocraftApp) -> Option<(u64, LayerId)> {
    if !app.ui.timeline.anim_fx_ui.pin_brush_active
        || app.ui.timeline.camera_view_active
        || app.ui.timeline.camera_edit_on_canvas
        || app.ui.timeline.layer_motion_ui.puppet_edit_on_canvas
    {
        return None;
    }
    let st = app.session.active()?;
    let layer_id = st.active_layer?;
    st.doc.layer(layer_id)?;
    let locks = st.doc.effective_locks(layer_id);
    if locks.all || locks.pixels {
        return None;
    }
    Some((st.doc.id.0, layer_id))
}

/// Returns `Some((doc_id, layer_id, fx, [w, h]))` only when canvas Anim FX gizmos should be shown and interactive.
pub(crate) fn anim_fx_gizmos_visible(app: &PhotocraftApp) -> Option<(u64, LayerId, LayerAnimFx, [u32; 2])> {
    if !app.ui.timeline.anim_fx_ui.show_canvas_gizmos
        || app.ui.timeline.anim_fx_ui.pin_brush_active
        || app.ui.timeline.camera_view_active
        || app.ui.timeline.camera_edit_on_canvas
        || app.ui.timeline.layer_motion_ui.edit_on_canvas
        || app.ui.timeline.layer_motion_ui.puppet_edit_on_canvas
        || !crate::panel_docking::is_visible(app, "window.panel.animFx")
    {
        return None;
    }
    let st = app.session.active()?;
    let layer_id = st.active_layer?;
    let layer = st.doc.layer(layer_id)?;
    let locks = st.doc.effective_locks(layer_id);
    if locks.all || locks.pixels {
        return None;
    }
    let frame = st.doc.timeline.as_ref().map_or(0, |t| t.current);
    let fx = if let Some(prev) = app
        .ui
        .timeline
        .anim_fx_live_preview
        .as_ref()
        .filter(|p| p.doc_id == st.doc.id.0 && p.layer_id == layer_id.0)
    {
        prev.fx.clone()
    } else {
        let base_fx = layer.anim_fx.as_deref()?;
        let motion_preview = app
            .ui
            .timeline
            .layer_motion_live_preview
            .as_ref()
            .filter(|p| p.doc_id == st.doc.id.0 && p.layer_id == layer_id.0 && p.frame == frame);
        let eff_motion = motion_preview.map(|p| &p.motion).or(layer.anim_motion.as_deref());
        if let Some(m) = eff_motion.filter(|m| m.enabled && m.has_fx_keys()) {
            m.eval_fx_at(base_fx, frame)
        } else {
            base_fx.clone()
        }
    };
    let effective_enabled = layer
        .video
        .as_ref()
        .and_then(|v| v.overrides.at(frame.min(v.len().saturating_sub(1))))
        .and_then(|o| o.fx_enabled)
        .unwrap_or(fx.enabled);
    if !effective_enabled || (!fx.light_rays.enabled && !fx.water.enabled && !fx.cel_shading.enabled) {
        return None;
    }
    Some((st.doc.id.0, layer_id, fx, [st.doc.size.width, st.doc.size.height]))
}

fn push_pin_stroke_point(points: &mut Vec<[f32; 2]>, pt: [f32; 2]) {
    if !pt[0].is_finite() || !pt[1].is_finite() || points.len() >= MAX_PIN_STROKE_POINTS {
        return;
    }
    if let Some(&last) = points.last()
        && (pt[0] - last[0]).hypot(pt[1] - last[1]) < 1.0
    {
        return;
    }
    points.push(pt);
}

fn affine_is_identity(aff: &photocraft_geom::Affine) -> bool {
    aff.m.iter().zip(photocraft_geom::Affine::IDENTITY.m).all(|(&a, b)| a.is_finite() && (a - b).abs() <= 1e-5)
}

fn commit_pin_stroke(app: &mut PhotocraftApp, stroke: AnimFxPinStroke) {
    if stroke.points.is_empty() {
        return;
    }
    let Some(st) = app.session.active().filter(|st| st.doc.id.0 == stroke.doc_id) else {
        return;
    };
    let (mut radius, hardness, strength) = app.ui.timeline.anim_fx_ui.sanitized_pin_brush();
    let frame = st.doc.timeline.as_ref().map_or(0, |t| t.current);
    let world = if app.ui.timeline.layer_motion_ui.rest_pose {
        photocraft_geom::Affine::IDENTITY
    } else {
        photocraft_compose::layer_world_affine(&st.doc, LayerId(stroke.layer_id), frame)
    };
    let points: Vec<[f32; 2]> = if !affine_is_identity(&world)
        && let Some(inv) = world.inverse()
    {
        let sx = world.m[0].hypot(world.m[1]);
        let sy = world.m[2].hypot(world.m[3]);
        let avg_scale = ((sx + sy) * 0.5).clamp(0.05, 20.0);
        radius = (f64::from(radius) / avg_scale).clamp(1.0, 1_500.0) as f32;
        stroke
            .points
            .iter()
            .map(|&[x, y]| {
                let p = inv.apply(photocraft_geom::Point::new(f64::from(x), f64::from(y)));
                [p.x as f32, p.y as f32]
            })
            .collect()
    } else {
        stroke.points
    };
    let mode = if stroke.mode_pin { "pin" } else { "move" };
    let params = json!({
        "layer": stroke.layer_id,
        "points": points,
        "mode": mode,
        "radius": radius,
        "hardness": hardness,
        "strength": strength,
    });
    if let Err(err) = app.run("animation.fx.mask.paint", params) {
        app.ui.status = err;
        app.ui.status_error = true;
    }
}

struct PinBrushStepOutcome {
    committed: Vec<AnimFxPinStroke>,
    changed: bool,
}

fn process_pin_brush_events(
    active_stroke: &mut Option<AnimFxPinStroke>,
    events: &[egui::Event],
    canvas_rect: Rect,
    xf: &ViewXform,
    base_mode_pin: bool,
    target: (u64, u64),
    can_start_on_canvas: bool,
) -> PinBrushStepOutcome {
    let mut down = active_stroke.is_some();
    let mut committed = Vec::new();
    let mut changed = false;

    for ev in events {
        match ev {
            egui::Event::PointerButton { pos, button: PointerButton::Primary, pressed: true, modifiers }
                if !down && can_start_on_canvas && canvas_rect.contains(*pos) =>
            {
                let d = xf.to_doc(*pos);
                let mut stroke = AnimFxPinStroke {
                    doc_id: target.0,
                    layer_id: target.1,
                    mode_pin: base_mode_pin ^ modifiers.alt,
                    points: Vec::new(),
                };
                push_pin_stroke_point(&mut stroke.points, [d[0] as f32, d[1] as f32]);
                *active_stroke = Some(stroke);
                down = true;
                changed = true;
            }
            egui::Event::PointerMoved(pos) if down => {
                if let Some(stroke) = active_stroke.as_mut() {
                    let d = xf.to_doc(*pos);
                    push_pin_stroke_point(&mut stroke.points, [d[0] as f32, d[1] as f32]);
                    changed = true;
                }
            }
            egui::Event::PointerButton { pos, button: PointerButton::Primary, pressed: false, .. } if down => {
                if let Some(mut stroke) = active_stroke.take() {
                    let d = xf.to_doc(*pos);
                    push_pin_stroke_point(&mut stroke.points, [d[0] as f32, d[1] as f32]);
                    committed.push(stroke);
                }
                down = false;
                changed = true;
            }
            _ => {}
        }
    }

    PinBrushStepOutcome { committed, changed }
}

fn handle_pin_brush_input(
    app: &mut PhotocraftApp,
    ctx: &egui::Context,
    response: &egui::Response,
    xf: &ViewXform,
    doc_id: u64,
    layer_id: LayerId,
) -> bool {
    if app
        .ui
        .timeline
        .anim_fx_pin_stroke
        .as_ref()
        .is_some_and(|s| s.doc_id != doc_id || s.layer_id != layer_id.0)
    {
        app.ui.timeline.anim_fx_pin_stroke = None;
    }
    let can_start_on_canvas = !egui::Popup::is_any_open(ctx)
        && (response.is_pointer_button_down_on()
            || response.clicked_by(PointerButton::Primary)
            || response.drag_started_by(PointerButton::Primary)
            || response.dragged_by(PointerButton::Primary));
    let base_mode_pin = app.ui.timeline.anim_fx_ui.pin_brush_mode_pin;
    let outcome = ctx.input(|i| {
        process_pin_brush_events(
            &mut app.ui.timeline.anim_fx_pin_stroke,
            &i.events,
            response.rect,
            xf,
            base_mode_pin,
            (doc_id, layer_id.0),
            can_start_on_canvas,
        )
    });
    for stroke in outcome.committed {
        commit_pin_stroke(app, stroke);
    }
    let down = app.ui.timeline.anim_fx_pin_stroke.is_some();
    let mut repaint = outcome.changed || down;
    if down
        && !ctx.input(|i| i.pointer.primary_down())
        && let Some(stroke) = app.ui.timeline.anim_fx_pin_stroke.take()
    {
        commit_pin_stroke(app, stroke);
        repaint = true;
    }
    if repaint {
        ctx.request_repaint();
    }
    true
}

fn light_rays_screen_pos(xf: &ViewXform, fx: &LayerAnimFx, doc_size: [u32; 2]) -> Pos2 {
    xf.to_screen(fx.light_rays.source_x * doc_size[0] as f32, fx.light_rays.source_y * doc_size[1] as f32)
}

fn water_horizon_screen_span(xf: &ViewXform, fx: &LayerAnimFx, doc_size: [u32; 2]) -> (Pos2, Pos2, Pos2) {
    let hy = fx.water.horizon_y * doc_size[1] as f32;
    let w = doc_size[0] as f32;
    (xf.to_screen(0.0, hy), xf.to_screen(w, hy), xf.to_screen(w * 0.5, hy))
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

fn hit_light_rays_handle(pos: Pos2, xf: &ViewXform, fx: &LayerAnimFx, doc_size: [u32; 2]) -> bool {
    fx.light_rays.enabled && pos.distance(light_rays_screen_pos(xf, fx, doc_size)) <= LIGHT_RAYS_HIT_RADIUS
}

fn hit_water_horizon_handle(pos: Pos2, xf: &ViewXform, fx: &LayerAnimFx, doc_size: [u32; 2]) -> bool {
    if !fx.water.enabled {
        return false;
    }
    let (a, b, mid) = water_horizon_screen_span(xf, fx, doc_size);
    let pill = Rect::from_center_size(mid, vec2(84.0, 22.0));
    pill.contains(pos) || dist_to_segment(pos, a, b) <= WATER_HORIZON_HIT_BAND
}

fn cel_light_center_and_handle(
    doc: &Document,
    layer_id: LayerId,
    frame: usize,
    rest_pose: bool,
    xf: &ViewXform,
    angle_deg: f32,
) -> (Pos2, Pos2) {
    let bounds = doc
        .layer(layer_id)
        .map(|l| photocraft_compose::layer_bounds(l, doc.bounds()))
        .filter(|r| !r.is_empty())
        .unwrap_or_else(|| doc.bounds());
    let cx = f64::from(bounds.x0) + f64::from(bounds.width()) * 0.5;
    let cy = f64::from(bounds.y0) + f64::from(bounds.height()) * 0.5;
    let world = if rest_pose {
        photocraft_geom::Affine::IDENTITY
    } else {
        photocraft_compose::layer_world_affine(doc, layer_id, frame)
    };
    let pt = world.apply(photocraft_geom::Point::new(cx, cy));
    let center = xf.to_screen(pt.x as f32, pt.y as f32);
    let rad = angle_deg.to_radians();
    let handle = center + vec2(rad.cos(), rad.sin()) * CEL_LIGHT_RING_RADIUS;
    (center, handle)
}

fn cel_light_gizmo_points(app: &PhotocraftApp, layer_id: LayerId, fx: &LayerAnimFx, xf: &ViewXform) -> Option<(Pos2, Pos2)> {
    if !fx.cel_shading.enabled {
        return None;
    }
    let st = app.session.active()?;
    let frame = st.doc.timeline.as_ref().map_or(0, |t| t.current);
    let rest_pose = app.ui.timeline.layer_motion_ui.rest_pose;
    Some(cel_light_center_and_handle(&st.doc, layer_id, frame, rest_pose, xf, fx.cel_shading.light_angle_deg))
}

fn hit_cel_light_handle(pos: Pos2, _center: Pos2, handle: Pos2) -> bool {
    pos.distance(handle) <= CEL_LIGHT_HIT_RADIUS
}

fn cel_angle_from_pointer(center: Pos2, pointer: Pos2, snap_shift: bool) -> f32 {
    let d = pointer - center;
    if d.length_sq() <= 1e-4 {
        return 0.0;
    }
    let raw = d.y.atan2(d.x).to_degrees().rem_euclid(360.0);
    if snap_shift {
        ((raw / 15.0).round() * 15.0).rem_euclid(360.0)
    } else {
        raw
    }
}

fn apply_cel_light_drag_preview(
    app: &mut PhotocraftApp,
    drag: AnimFxGizmoDrag,
    base_fx: &LayerAnimFx,
    xf: &ViewXform,
    pos: Pos2,
    snap_shift: bool,
) -> AnimFxGizmoDrag {
    let AnimFxGizmoDrag::CelLightAngle {
        doc_id,
        layer_id,
        frame,
        start_angle_deg,
        keyed,
        mut moved,
        ..
    } = drag
    else {
        return drag;
    };
    let Some((center, committed_motion)) = app
        .session
        .active()
        .filter(|st| st.doc.id.0 == doc_id)
        .map(|st| {
            let rest_pose = app.ui.timeline.layer_motion_ui.rest_pose;
            let (c, _) = cel_light_center_and_handle(&st.doc, LayerId(layer_id), frame, rest_pose, xf, start_angle_deg);
            let m = st
                .doc
                .layer(LayerId(layer_id))
                .and_then(|l| l.anim_motion.as_deref())
                .cloned()
                .unwrap_or_default();
            (c, m)
        })
    else {
        return drag;
    };
    let angle = cel_angle_from_pointer(center, pos, snap_shift);
    let diff = ((angle - start_angle_deg + 180.0).rem_euclid(360.0) - 180.0).abs();
    moved |= diff > 1e-3;
    if !keyed {
        let mut fx = base_fx.clone();
        fx.cel_shading.light_angle_deg = angle;
        fx.sanitize();
        app.ui.timeline.anim_fx_live_preview = Some(AnimFxLivePreview { doc_id, layer_id, fx });
    } else {
        let base_motion = app
            .ui
            .timeline
            .layer_motion_live_preview
            .as_ref()
            .filter(|p| p.doc_id == doc_id && p.layer_id == layer_id && p.frame == frame)
            .map_or(committed_motion, |p| p.motion.clone());
        app.ui.timeline.layer_motion_live_preview = Some(preview_motion_with_channels(
            doc_id,
            layer_id,
            frame,
            &base_motion,
            &[(AnimChannelId::FxCelLightAngle, angle)],
            true,
        ));
    }
    AnimFxGizmoDrag::CelLightAngle {
        doc_id,
        layer_id,
        frame,
        start_angle_deg,
        current_angle_deg: angle,
        keyed,
        moved,
    }
}

fn apply_gizmo_drag_preview(
    app: &mut PhotocraftApp,
    drag: AnimFxGizmoDrag,
    base_fx: &LayerAnimFx,
    xf: &ViewXform,
    pos: Pos2,
    doc_size: [u32; 2],
    snap_shift: bool,
) -> AnimFxGizmoDrag {
    if matches!(drag, AnimFxGizmoDrag::CelLightAngle { .. }) {
        return apply_cel_light_drag_preview(app, drag, base_fx, xf, pos, snap_shift);
    }
    let d = xf.to_doc(pos);
    let w = doc_size[0].max(1) as f32;
    let h = doc_size[1].max(1) as f32;
    let mut fx = base_fx.clone();
    let (doc_id, layer_id) = match drag {
        AnimFxGizmoDrag::LightRaysOrigin { doc_id, layer_id, .. } => {
            let nx = (d[0] as f32 / w).clamp(-1.0, 2.0);
            let ny = (d[1] as f32 / h).clamp(-1.0, 2.0);
            if nx.is_finite() && ny.is_finite() {
                fx.light_rays.source_x = nx;
                fx.light_rays.source_y = ny;
            }
            (doc_id, layer_id)
        }
        AnimFxGizmoDrag::WaterHorizon { doc_id, layer_id, .. } => {
            let ny = (d[1] as f32 / h).clamp(0.0, 1.0);
            if ny.is_finite() {
                fx.water.horizon_y = ny;
            }
            (doc_id, layer_id)
        }
        AnimFxGizmoDrag::CelLightAngle { .. } => return drag,
    };
    fx.sanitize();
    app.ui.timeline.anim_fx_live_preview = Some(AnimFxLivePreview { doc_id, layer_id, fx });
    drag
}

fn commit_cel_light_drag(
    app: &mut PhotocraftApp,
    doc_id: u64,
    layer_id: u64,
    frame: usize,
    current_angle_deg: f32,
    keyed: bool,
    moved: bool,
) {
    let Some((committed_fx, committed_motion)) = app
        .session
        .active()
        .filter(|st| st.doc.id.0 == doc_id)
        .and_then(|st| st.doc.layer(LayerId(layer_id)))
        .map(|l| {
            (
                l.anim_fx.as_deref().cloned().unwrap_or_default(),
                l.anim_motion.as_deref().cloned().unwrap_or_default(),
            )
        })
    else {
        return;
    };
    if !moved {
        if keyed {
            let committed_angle = committed_motion.eval_fx_at(&committed_fx, frame).cel_shading.light_angle_deg.rem_euclid(360.0);
            let should_clear = app.ui.timeline.layer_motion_live_preview.as_ref().is_some_and(|p| {
                p.dragging
                    || (p.doc_id == doc_id
                        && p.layer_id == layer_id
                        && p.frame == frame
                        && ((p.motion.eval_fx_at(&committed_fx, frame).cel_shading.light_angle_deg.rem_euclid(360.0)
                            - committed_angle
                            + 180.0)
                            .rem_euclid(360.0)
                            - 180.0)
                            .abs()
                            <= 1e-3)
            });
            if should_clear {
                app.ui.timeline.layer_motion_live_preview = None;
            }
        }
        return;
    }
    let angle = current_angle_deg.rem_euclid(360.0);
    if !keyed {
        if let Err(err) = app.run("animation.fx.set", json!({ "layer": layer_id, "celShading": { "lightAngleDeg": angle } })) {
            app.ui.status = err;
            app.ui.status_error = true;
        }
        return;
    }
    let key_state = channel_key_state(&committed_motion, AnimChannelId::FxCelLightAngle, frame as u32);
    if app.ui.timeline.layer_motion_ui.auto_key || key_state == ChannelKeyState::Keyed {
        app.ui.timeline.layer_motion_live_preview = None;
        let params = json!({
            "layer": layer_id,
            "frame": frame as u32,
            "channel": AnimChannelId::FxCelLightAngle.id(),
            "value": angle,
        });
        if let Err(err) = app.run("animation.motion.setKey", params) {
            app.ui.status = err;
            app.ui.status_error = true;
        }
    } else {
        let base_motion = app
            .ui
            .timeline
            .layer_motion_live_preview
            .as_ref()
            .filter(|p| p.doc_id == doc_id && p.layer_id == layer_id && p.frame == frame)
            .map_or(committed_motion, |p| p.motion.clone());
        app.ui.timeline.layer_motion_live_preview = Some(preview_motion_with_channels(
            doc_id,
            layer_id,
            frame,
            &base_motion,
            &[(AnimChannelId::FxCelLightAngle, angle)],
            false,
        ));
    }
}

fn commit_gizmo_drag(app: &mut PhotocraftApp, drag: AnimFxGizmoDrag, preview: Option<AnimFxLivePreview>) {
    if let AnimFxGizmoDrag::CelLightAngle {
        doc_id,
        layer_id,
        frame,
        current_angle_deg,
        keyed,
        moved,
        ..
    } = drag
    {
        commit_cel_light_drag(app, doc_id, layer_id, frame, current_angle_deg, keyed, moved);
        return;
    }
    let Some(prev) = preview else {
        return;
    };
    let (doc_id, params) = match drag {
        AnimFxGizmoDrag::LightRaysOrigin { doc_id, layer_id, start_x, start_y } => {
            let nx = prev.fx.light_rays.source_x;
            let ny = prev.fx.light_rays.source_y;
            if (nx - start_x).abs() <= 1e-4 && (ny - start_y).abs() <= 1e-4 {
                return;
            }
            (doc_id, json!({ "layer": layer_id, "lightRays": { "sourceX": nx, "sourceY": ny } }))
        }
        AnimFxGizmoDrag::WaterHorizon { doc_id, layer_id, start_y } => {
            let ny = prev.fx.water.horizon_y;
            if (ny - start_y).abs() <= 1e-4 {
                return;
            }
            (doc_id, json!({ "layer": layer_id, "water": { "horizonY": ny } }))
        }
        AnimFxGizmoDrag::CelLightAngle { .. } => return,
    };
    if app.session.active().is_none_or(|st| st.doc.id.0 != doc_id) {
        return;
    }
    if let Err(err) = app.run("animation.fx.set", params) {
        app.ui.status = err;
        app.ui.status_error = true;
    }
}

fn try_start_gizmo_drag(
    app: &PhotocraftApp,
    doc_id: u64,
    layer_id: LayerId,
    fx: &LayerAnimFx,
    doc_size: [u32; 2],
    xf: &ViewXform,
    pos: Pos2,
) -> Option<AnimFxGizmoDrag> {
    if hit_light_rays_handle(pos, xf, fx, doc_size) {
        return Some(AnimFxGizmoDrag::LightRaysOrigin {
            doc_id,
            layer_id: layer_id.0,
            start_x: fx.light_rays.source_x,
            start_y: fx.light_rays.source_y,
        });
    }
    if hit_water_horizon_handle(pos, xf, fx, doc_size) {
        return Some(AnimFxGizmoDrag::WaterHorizon {
            doc_id,
            layer_id: layer_id.0,
            start_y: fx.water.horizon_y,
        });
    }
    let (center, handle) = cel_light_gizmo_points(app, layer_id, fx, xf)?;
    if hit_cel_light_handle(pos, center, handle) {
        let frame = app.session.active().and_then(|st| st.doc.timeline.as_ref()).map_or(0, |t| t.current);
        let keyed = app
            .session
            .active()
            .and_then(|st| st.doc.layer(layer_id))
            .and_then(|l| l.anim_motion.as_deref())
            .is_some_and(|m| channel_key_state(m, AnimChannelId::FxCelLightAngle, frame as u32) != ChannelKeyState::Static);
        let start_angle_deg = fx.cel_shading.light_angle_deg.rem_euclid(360.0);
        return Some(AnimFxGizmoDrag::CelLightAngle {
            doc_id,
            layer_id: layer_id.0,
            frame,
            start_angle_deg,
            current_angle_deg: start_angle_deg,
            keyed,
            moved: false,
        });
    }
    None
}

fn handle_gizmo_drag_input(
    app: &mut PhotocraftApp,
    ctx: &egui::Context,
    response: &egui::Response,
    xf: &ViewXform,
    mods: egui::Modifiers,
) -> bool {
    let Some((doc_id, layer_id, fx, doc_size)) = anim_fx_gizmos_visible(app) else {
        app.ui.timeline.anim_fx_gizmo_drag = None;
        return false;
    };
    let cur_frame = app.session.active().and_then(|st| st.doc.timeline.as_ref()).map_or(0, |t| t.current);
    if let Some(drag) = app.ui.timeline.anim_fx_gizmo_drag {
        let matches = match drag {
            AnimFxGizmoDrag::LightRaysOrigin { doc_id: d, layer_id: l, .. }
            | AnimFxGizmoDrag::WaterHorizon { doc_id: d, layer_id: l, .. } => d == doc_id && l == layer_id.0,
            AnimFxGizmoDrag::CelLightAngle { doc_id: d, layer_id: l, frame: f, .. } => d == doc_id && l == layer_id.0 && f == cur_frame,
        };
        if !matches {
            app.ui.timeline.anim_fx_gizmo_drag = None;
        }
    }

    let primary_down = ctx.input(|i| i.pointer.primary_down());
    let primary_pressed = ctx.input(|i| i.pointer.primary_pressed());
    if app.ui.timeline.anim_fx_gizmo_drag.is_none()
        && ((response.is_pointer_button_down_on() && primary_pressed) || response.drag_started_by(PointerButton::Primary))
        && let Some(pos) = ctx.input(|i| i.pointer.press_origin()).or_else(|| response.interact_pointer_pos())
    {
        app.ui.timeline.anim_fx_gizmo_drag = try_start_gizmo_drag(app, doc_id, layer_id, &fx, doc_size, xf, pos);
    }

    let Some(drag) = app.ui.timeline.anim_fx_gizmo_drag else {
        return false;
    };
    if primary_down {
        if let Some(pos) = response.interact_pointer_pos().or_else(|| ctx.input(|i| i.pointer.latest_pos())) {
            let updated = apply_gizmo_drag_preview(app, drag, &fx, xf, pos, doc_size, mods.shift);
            app.ui.timeline.anim_fx_gizmo_drag = Some(updated);
        }
        ctx.request_repaint();
    } else {
        app.ui.timeline.anim_fx_gizmo_drag = None;
        let preview = app.ui.timeline.anim_fx_live_preview.take();
        commit_gizmo_drag(app, drag, preview);
        ctx.request_repaint();
    }
    true
}

/// Handles on-canvas Pin Brush painting and Anim FX gizmo drags before regular canvas tools run.
pub(crate) fn handle_anim_fx_canvas_input(
    app: &mut PhotocraftApp,
    ctx: &egui::Context,
    response: &egui::Response,
    xf: &ViewXform,
    mods: egui::Modifiers,
) -> bool {
    if let Some((doc_id, layer_id)) = anim_fx_pin_brush_ready(app) {
        return handle_pin_brush_input(app, ctx, response, xf, doc_id, layer_id);
    }
    if app.ui.timeline.anim_fx_pin_stroke.is_some() {
        app.ui.timeline.anim_fx_pin_stroke = None;
    }
    handle_gizmo_drag_input(app, ctx, response, xf, mods)
}

#[inline]
fn mask_sample_to_color(raw: f32, invert: bool) -> Color32 {
    let clamped = raw.clamp(0.0, 1.0);
    let eff = if invert { 1.0 - clamped } else { clamped };
    let alpha = ((1.0 - eff).clamp(0.0, 1.0) * 140.0).round() as u8;
    if alpha == 0 {
        Color32::TRANSPARENT
    } else {
        Color32::from_rgba_unmultiplied(235, 45, 55, alpha)
    }
}

fn mask_overlay_rect(doc: &Document, layer_id: LayerId, mask: &AnimFxMask) -> photocraft_geom::Rect {
    let doc_rect = doc.bounds();
    if doc_rect.is_empty() || mask.surface.tile_count() == 0 {
        return doc_rect;
    }
    let tile_bounds = mask.surface.tile_bounds();
    if tile_bounds.is_empty() {
        return doc_rect;
    }
    let frame = doc.timeline.as_ref().map_or(0, |t| t.current);
    let world = photocraft_compose::layer_world_affine(doc, layer_id, frame);
    let extends_outside = tile_bounds.x0 < doc_rect.x0
        || tile_bounds.y0 < doc_rect.y0
        || tile_bounds.x1 > doc_rect.x1
        || tile_bounds.y1 > doc_rect.y1;
    if !affine_is_identity(&world) || extends_outside {
        doc_rect.union(&tile_bounds).intersect(&doc_rect.inflate(8192))
    } else {
        doc_rect
    }
}

fn fill_mask_band_exact(
    mask: &AnimFxMask,
    pixels: &mut [Color32],
    tw: usize,
    ty_range: std::ops::Range<usize>,
    rect: photocraft_geom::Rect,
    ch: usize,
) {
    let y0 = rect.y0.saturating_add(ty_range.start as i32);
    let y1 = rect.y0.saturating_add(ty_range.end as i32);
    let doc_band = photocraft_geom::Rect::new(rect.x0, y0, rect.x1, y1);
    if !mask.surface.has_tiles_in(doc_band) {
        return;
    }
    if let Ok(buf) = mask.surface.try_read_region(doc_band) {
        let stride = tw * ch;
        for (row_idx, ty) in ty_range.enumerate() {
            let src_row = &buf[row_idx * stride..(row_idx + 1) * stride];
            let out_row = &mut pixels[ty * tw..(ty + 1) * tw];
            for (tx, dst) in out_row.iter_mut().enumerate() {
                *dst = mask_sample_to_color(src_row[tx * ch], mask.invert);
            }
        }
        return;
    }
    let sample_ch = ch.min(8);
    let mut sample = [0.0f32; 8];
    for ty in ty_range {
        let y = rect.y0.saturating_add(ty as i32);
        let out_row = &mut pixels[ty * tw..(ty + 1) * tw];
        for (tx, dst) in out_row.iter_mut().enumerate() {
            let x = rect.x0.saturating_add(tx as i32);
            mask.surface.read_pixel(x, y, &mut sample[..sample_ch]);
            *dst = mask_sample_to_color(sample[0], mask.invert);
        }
    }
}

struct MaskDownsampleCtx {
    tw: usize,
    rect: photocraft_geom::Rect,
    max_x: i32,
    max_y: i32,
    sx_scale: f32,
    sy_scale: f32,
    ch: usize,
}

impl MaskDownsampleCtx {
    #[inline]
    fn sample_x(&self, tx: usize) -> i32 {
        self.rect
            .x0
            .saturating_add(((tx as f32 + 0.5) * self.sx_scale).floor() as i32)
            .clamp(self.rect.x0, self.max_x)
    }

    #[inline]
    fn sample_y(&self, ty: usize) -> i32 {
        self.rect
            .y0
            .saturating_add(((ty as f32 + 0.5) * self.sy_scale).floor() as i32)
            .clamp(self.rect.y0, self.max_y)
    }
}

fn fill_mask_band_downsampled(
    mask: &AnimFxMask,
    pixels: &mut [Color32],
    ty_range: std::ops::Range<usize>,
    cfg: &MaskDownsampleCtx,
) {
    let y0 = cfg.sample_y(ty_range.start);
    let y1 = cfg.sample_y(ty_range.end - 1);
    let doc_band = photocraft_geom::Rect::new(cfg.rect.x0, y0, cfg.rect.x1, y1.saturating_add(1));
    if !mask.surface.has_tiles_in(doc_band) {
        return;
    }
    let band_pixels = (doc_band.width() as usize).saturating_mul(doc_band.height() as usize);
    if band_pixels <= MAX_BAND_READ_PIXELS
        && let Ok(buf) = mask.surface.try_read_region(doc_band)
    {
        let band_w = doc_band.width() as usize;
        for ty in ty_range {
            let y = cfg.sample_y(ty);
            let row_base = y.abs_diff(y0) as usize * band_w * cfg.ch;
            let out_row = &mut pixels[ty * cfg.tw..(ty + 1) * cfg.tw];
            for (tx, dst) in out_row.iter_mut().enumerate() {
                let col = cfg.sample_x(tx).abs_diff(cfg.rect.x0) as usize;
                *dst = mask_sample_to_color(buf[row_base + col * cfg.ch], mask.invert);
            }
        }
        return;
    }
    fill_mask_band_downsampled_rows(mask, pixels, ty_range, cfg);
}

fn fill_mask_band_downsampled_rows(
    mask: &AnimFxMask,
    pixels: &mut [Color32],
    ty_range: std::ops::Range<usize>,
    cfg: &MaskDownsampleCtx,
) {
    let sample_ch = cfg.ch.min(8);
    let mut sample = [0.0f32; 8];
    for ty in ty_range {
        let y = cfg.sample_y(ty);
        let row_rect = photocraft_geom::Rect::new(cfg.rect.x0, y, cfg.rect.x1, y.saturating_add(1));
        if !mask.surface.has_tiles_in(row_rect) {
            continue;
        }
        let out_row = &mut pixels[ty * cfg.tw..(ty + 1) * cfg.tw];
        if (row_rect.width() as usize) <= MAX_BAND_READ_PIXELS
            && let Ok(row_buf) = mask.surface.try_read_region(row_rect)
        {
            for (tx, dst) in out_row.iter_mut().enumerate() {
                let col = cfg.sample_x(tx).abs_diff(cfg.rect.x0) as usize;
                *dst = mask_sample_to_color(row_buf[col * cfg.ch], mask.invert);
            }
        } else {
            for (tx, dst) in out_row.iter_mut().enumerate() {
                let x = cfg.sample_x(tx);
                mask.surface.read_pixel(x, y, &mut sample[..sample_ch]);
                *dst = mask_sample_to_color(sample[0], mask.invert);
            }
        }
    }
}

fn build_mask_overlay_image(mask: &AnimFxMask, rect: photocraft_geom::Rect) -> Option<egui::ColorImage> {
    if rect.is_empty() {
        return None;
    }
    let (rect_w, rect_h) = (rect.width(), rect.height());
    let default_raw = mask.surface.default_pixel().first().copied().unwrap_or(1.0).clamp(0.0, 1.0);
    let default_eff = if mask.invert { 1.0 - default_raw } else { default_raw };
    let default_alpha = ((1.0 - default_eff).clamp(0.0, 1.0) * 140.0).round() as u8;
    let default_col = if default_alpha == 0 {
        Color32::TRANSPARENT
    } else {
        Color32::from_rgba_unmultiplied(235, 45, 55, default_alpha)
    };
    if mask.surface.tile_count() == 0 {
        return if default_alpha == 0 {
            None
        } else {
            Some(egui::ColorImage::new([1, 1], vec![default_col]))
        };
    }

    let max_dim = rect_w.max(rect_h) as f32;
    let (tw, th) = if max_dim > MAX_MASK_SIDE as f32 {
        let s = MAX_MASK_SIDE as f32 / max_dim;
        (
            ((rect_w as f32 * s).round() as usize).clamp(1, MAX_MASK_SIDE),
            ((rect_h as f32 * s).round() as usize).clamp(1, MAX_MASK_SIDE),
        )
    } else {
        (rect_w as usize, rect_h as usize)
    };
    let ch = mask.surface.format().channels().max(1);
    let mut pixels = vec![default_col; tw.saturating_mul(th)];

    if tw == rect_w as usize && th == rect_h as usize {
        for ty0 in (0..th).step_by(BAND_OUT_ROWS) {
            let ty1 = (ty0 + BAND_OUT_ROWS).min(th);
            fill_mask_band_exact(mask, &mut pixels, tw, ty0..ty1, rect, ch);
        }
    } else {
        let cfg = MaskDownsampleCtx {
            tw,
            rect,
            max_x: rect.x1.saturating_sub(1),
            max_y: rect.y1.saturating_sub(1),
            sx_scale: rect_w as f32 / tw as f32,
            sy_scale: rect_h as f32 / th as f32,
            ch,
        };
        for ty0 in (0..th).step_by(BAND_OUT_ROWS) {
            let ty1 = (ty0 + BAND_OUT_ROWS).min(th);
            fill_mask_band_downsampled(mask, &mut pixels, ty0..ty1, &cfg);
        }
    }
    Some(egui::ColorImage::new([tw, th], pixels))
}

fn paint_mask_overlay_quad(
    painter: &egui::Painter,
    xf: &ViewXform,
    id: egui::TextureId,
    doc: &Document,
    layer_id: LayerId,
    rect: photocraft_geom::Rect,
    rest_pose: bool,
) {
    let frame = doc.timeline.as_ref().map_or(0, |t| t.current);
    let world = if rest_pose {
        photocraft_geom::Affine::IDENTITY
    } else {
        photocraft_compose::layer_world_affine(doc, layer_id, frame)
    };
    if !affine_is_identity(&world) {
        let (x0, y0, x1, y1) = (f64::from(rect.x0), f64::from(rect.y0), f64::from(rect.x1), f64::from(rect.y1));
        let mut mesh = egui::Mesh::with_texture(id);
        for (dx, dy, u, v) in [(x0, y0, 0.0, 0.0), (x1, y0, 1.0, 0.0), (x1, y1, 1.0, 1.0), (x0, y1, 0.0, 1.0)] {
            let p = world.apply(photocraft_geom::Point::new(dx, dy));
            mesh.vertices.push(egui::epaint::Vertex {
                pos: xf.to_screen(p.x as f32, p.y as f32),
                uv: pos2(u, v),
                color: Color32::WHITE,
            });
        }
        mesh.indices.extend_from_slice(&[0, 1, 2, 0, 2, 3]);
        painter.add(egui::Shape::mesh(mesh));
    } else {
        paint_mapped_image_at(
            painter,
            xf,
            id,
            Rect::from_min_max(Pos2::ZERO, pos2(1.0, 1.0)),
            [rect.x0 as f32, rect.y0 as f32],
            [rect.width() as f32, rect.height() as f32],
            Color32::WHITE,
        );
    }
}

/// Paints the cached translucent rubylith Motion Pin Mask overlay directly above the canvas composite.
pub(crate) fn paint_anim_fx_mask_overlay(
    app: &PhotocraftApp,
    ctx: &egui::Context,
    painter: &egui::Painter,
    xf: &ViewXform,
    doc: &Document,
) {
    let ui_state = &app.ui.timeline.anim_fx_ui;
    if !ui_state.show_mask_overlay {
        return;
    }
    if !ui_state.pin_brush_active && !crate::panel_docking::is_visible(app, "window.panel.animFx") {
        return;
    }
    let Some(st) = app.session.active().filter(|s| s.doc.id == doc.id) else {
        return;
    };
    let Some(layer_id) = st.active_layer else {
        return;
    };
    let Some(layer) = doc.layer(layer_id) else {
        return;
    };
    let Some(mask) = layer
        .anim_fx
        .as_deref()
        .and_then(|fx| fx.motion_mask.as_ref())
        .filter(|m| m.enabled)
    else {
        return;
    };
    let rect = mask_overlay_rect(doc, layer.id, mask);
    if rect.is_empty() {
        return;
    }

    let fp = crate::surface_fingerprint(&mask.surface);
    let key = MaskOverlayKey {
        doc_id: doc.id.0,
        layer_id: layer.id.0,
        surface_fp: fp,
        invert: mask.invert,
        rect,
    };
    let cache = mask_overlay_cache(ctx);
    let hit = cache.lock().unwrap_or_else(PoisonError::into_inner).lookup(&key);
    let tex_id = match hit {
        Some(v) => v,
        None => {
            let handle = build_mask_overlay_image(mask, rect).map(|img| {
                ctx.load_texture(
                    format!("anim-fx-mask-{}-{}-{fp:x}", doc.id.0, layer.id.0),
                    img,
                    egui::TextureOptions::LINEAR,
                )
            });
            cache.lock().unwrap_or_else(PoisonError::into_inner).insert(key, handle)
        }
    };

    if let Some(id) = tex_id {
        paint_mask_overlay_quad(painter, xf, id, doc, layer.id, rect, app.ui.timeline.layer_motion_ui.rest_pose);
    }
}

#[cfg(test)]
pub(crate) fn test_active_layer_paint_xform(
    app: &PhotocraftApp,
    target: &serde_json::Value,
) -> Option<(photocraft_geom::Affine, photocraft_geom::Affine, f64)> {
    super::strokes::active_layer_paint_xform(app, target)
}

fn paint_live_pin_stroke(app: &PhotocraftApp, painter: &egui::Painter, xf: &ViewXform) {
    let Some(stroke) = app.ui.timeline.anim_fx_pin_stroke.as_ref() else {
        return;
    };
    if stroke.points.is_empty() || app.session.active().is_none_or(|st| st.doc.id.0 != stroke.doc_id) {
        return;
    }
    let (radius, _, _) = app.ui.timeline.anim_fx_ui.sanitized_pin_brush();
    let r_screen = (radius * xf.zoom).max(2.0);
    let color = if stroke.mode_pin {
        Color32::from_rgba_unmultiplied(235, 50, 60, 130)
    } else {
        Color32::from_rgba_unmultiplied(55, 210, 110, 130)
    };
    let pts: Vec<Pos2> = stroke.points.iter().map(|p| xf.to_screen(p[0], p[1])).collect();
    if pts.len() == 1 {
        painter.circle_filled(pts[0], r_screen, color);
    } else {
        painter.add(egui::Shape::line(pts.clone(), Stroke::new(r_screen * 2.0, color)));
        if let Some(&first) = pts.first() {
            painter.circle_filled(first, r_screen, color);
        }
        if let Some(&last) = pts.last() {
            painter.circle_filled(last, r_screen, color);
        }
    }
}

fn paint_pin_brush_banner(app: &PhotocraftApp, painter: &egui::Painter, rect: Rect, t: &Tokens) {
    let effective_pin = app.ui.timeline.anim_fx_ui.pin_brush_mode_pin ^ painter.ctx().input(|i| i.modifiers.alt);
    let text = if effective_pin {
        tl!("ANIM FX PIN BRUSH (Pin | Alt: Move | Esc: Done)")
    } else {
        tl!("ANIM FX PIN BRUSH (Move | Alt: Pin | Esc: Done)")
    };
    let galley = painter.layout_no_wrap(text.to_owned(), FontId::proportional(11.0), t.text);
    let pill_size = galley.size() + vec2(18.0, 10.0);
    let pill = Rect::from_center_size(pos2(rect.center().x, rect.top() + 18.0), pill_size);
    let border_col = if effective_pin {
        Color32::from_rgb(235, 70, 80)
    } else {
        Color32::from_rgb(65, 205, 115)
    };
    painter.rect_filled(pill, CornerRadius::from(t.radius_sm), t.card.gamma_multiply(0.92));
    painter.rect_stroke(pill, CornerRadius::from(t.radius_sm), Stroke::new(1.5, border_col), StrokeKind::Inside);
    painter.galley(pill.center() - galley.size() * 0.5, galley, t.text);
}

fn paint_light_rays_gizmo(
    app: &PhotocraftApp,
    painter: &egui::Painter,
    xf: &ViewXform,
    fx: &LayerAnimFx,
    doc_size: [u32; 2],
    t: &Tokens,
) {
    if !fx.light_rays.enabled {
        return;
    }
    let center = light_rays_screen_pos(xf, fx, doc_size);
    let dragging = matches!(app.ui.timeline.anim_fx_gizmo_drag, Some(AnimFxGizmoDrag::LightRaysOrigin { .. }));
    let hovered = dragging
        || painter
            .ctx()
            .input(|i| i.pointer.hover_pos().is_some_and(|p| p.distance(center) <= LIGHT_RAYS_HIT_RADIUS));
    let fg = if dragging || hovered { Color32::from_rgb(255, 215, 90) } else { t.accent };
    let outline = Color32::from_black_alpha(190);
    painter.circle_stroke(center, 10.0, Stroke::new(3.0, outline));
    painter.circle_stroke(center, 10.0, Stroke::new(1.5, fg));
    painter.circle_filled(center, 3.0, fg);
    for (dx, dy) in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
        let a = center + vec2(dx * 13.0, dy * 13.0);
        let b = center + vec2(dx * 18.0, dy * 18.0);
        painter.line_segment([a, b], Stroke::new(3.0, outline));
        painter.line_segment([a, b], Stroke::new(1.5, fg));
    }
    if hovered {
        let label = tl!("Light Origin");
        let g = painter.layout_no_wrap(label.to_owned(), FontId::proportional(10.5), t.text);
        let tag = Rect::from_min_size(center + vec2(14.0, -g.size().y * 0.5 - 3.0), g.size() + vec2(10.0, 6.0));
        painter.rect_filled(tag, CornerRadius::from(t.radius_sm), t.card.gamma_multiply(0.9));
        painter.rect_stroke(tag, CornerRadius::from(t.radius_sm), Stroke::new(1.0, fg), StrokeKind::Inside);
        painter.galley(tag.min + vec2(5.0, 3.0), g, t.text);
    }
}

fn paint_water_horizon_gizmo(
    app: &PhotocraftApp,
    painter: &egui::Painter,
    xf: &ViewXform,
    fx: &LayerAnimFx,
    doc_size: [u32; 2],
    t: &Tokens,
) {
    if !fx.water.enabled {
        return;
    }
    let (a, b, mid) = water_horizon_screen_span(xf, fx, doc_size);
    let dragging = matches!(app.ui.timeline.anim_fx_gizmo_drag, Some(AnimFxGizmoDrag::WaterHorizon { .. }));
    let hovered = dragging
        || painter
            .ctx()
            .input(|i| i.pointer.hover_pos().is_some_and(|p| hit_water_horizon_handle(p, xf, fx, doc_size)));
    let fg = if dragging || hovered { Color32::from_rgb(90, 220, 255) } else { t.accent_text };
    let outline = Color32::from_black_alpha(180);
    painter.line_segment([a, b], Stroke::new(3.0, outline));
    painter.line_segment([a, b], Stroke::new(1.5, fg));

    let pct = (fx.water.horizon_y * 100.0).round() as i32;
    let g = painter.layout_no_wrap(format!("Horizon {pct}%"), FontId::proportional(10.5), t.text);
    let pill = Rect::from_center_size(mid, g.size() + vec2(14.0, 6.0));
    painter.rect_filled(pill, CornerRadius::from(t.radius_sm), t.card.gamma_multiply(0.92));
    painter.rect_stroke(pill, CornerRadius::from(t.radius_sm), Stroke::new(1.2, fg), StrokeKind::Inside);
    painter.galley(pill.center() - g.size() * 0.5, g, t.text);
}

fn paint_cel_light_gizmo(
    app: &PhotocraftApp,
    painter: &egui::Painter,
    xf: &ViewXform,
    layer_id: LayerId,
    fx: &LayerAnimFx,
    t: &Tokens,
) {
    let Some((center, handle)) = cel_light_gizmo_points(app, layer_id, fx, xf) else {
        return;
    };
    let dragging = matches!(app.ui.timeline.anim_fx_gizmo_drag, Some(AnimFxGizmoDrag::CelLightAngle { .. }));
    let hovered = dragging
        || painter
            .ctx()
            .input(|i| i.pointer.hover_pos().is_some_and(|p| hit_cel_light_handle(p, center, handle)));

    // Subtle dashed compass circle around the layer center.
    let ring_dark = Color32::from_black_alpha(120);
    let ring_fg = if dragging || hovered {
        Color32::from_rgba_unmultiplied(255, 218, 108, 210)
    } else {
        Color32::from_rgba_unmultiplied(245, 214, 128, 140)
    };
    let dashes = 24usize;
    let step = std::f32::consts::TAU / dashes as f32;
    for i in 0..dashes {
        let a0 = i as f32 * step;
        let a1 = a0 + step * 0.55;
        let p0 = center + vec2(a0.cos(), a0.sin()) * CEL_LIGHT_RING_RADIUS;
        let p1 = center + vec2(a1.cos(), a1.sin()) * CEL_LIGHT_RING_RADIUS;
        painter.line_segment([p0, p1], Stroke::new(2.4, ring_dark));
        painter.line_segment([p0, p1], Stroke::new(1.1, ring_fg));
    }

    // Directional arrow from sun handle toward center.
    let rad = fx.cel_shading.light_angle_deg.to_radians();
    let dir = vec2(rad.cos(), rad.sin());
    let perp = vec2(-dir.y, dir.x);
    let outline = Color32::from_black_alpha(190);
    let sun_fg = if dragging || hovered {
        Color32::from_rgb(255, 220, 96)
    } else {
        Color32::from_rgb(245, 198, 72)
    };
    let arrow_start = handle - dir * 9.0;
    let arrow_tip = center + dir * 7.0;
    let barb_l = arrow_tip + dir * 8.0 + perp * 4.5;
    let barb_r = arrow_tip + dir * 8.0 - perp * 4.5;
    for seg in [[arrow_start, arrow_tip], [arrow_tip, barb_l], [arrow_tip, barb_r]] {
        painter.line_segment(seg, Stroke::new(3.0, outline));
        painter.line_segment(seg, Stroke::new(1.5, sun_fg));
    }
    painter.circle_filled(center, 3.0, outline);
    painter.circle_filled(center, 1.8, ring_fg);

    // Golden sun handle dot with dark contrast outline.
    painter.circle_filled(handle, 8.0, outline);
    painter.circle_filled(handle, 6.2, sun_fg);
    painter.circle_filled(handle, 2.2, Color32::from_rgb(255, 250, 224));

    if hovered {
        let deg = fx.cel_shading.light_angle_deg.rem_euclid(360.0).round() as i32 % 360;
        let g = painter.layout_no_wrap(format!("{deg}°"), FontId::proportional(10.5), t.text);
        let tag = Rect::from_min_size(handle + vec2(12.0, -g.size().y * 0.5 - 3.0), g.size() + vec2(10.0, 6.0));
        painter.rect_filled(tag, CornerRadius::from(t.radius_sm), t.card.gamma_multiply(0.92));
        painter.rect_stroke(tag, CornerRadius::from(t.radius_sm), Stroke::new(1.0, sun_fg), StrokeKind::Inside);
        painter.galley(tag.min + vec2(5.0, 3.0), g, t.text);
    }
}

/// Paints live Pin Brush stroke feedback, top-center status pill, and Light Rays / Water / Cel Light canvas gizmos.
pub(crate) fn paint_anim_fx_gizmos_and_banner(
    app: &PhotocraftApp,
    painter: &egui::Painter,
    xf: &ViewXform,
    rect: Rect,
    t: &Tokens,
) {
    paint_live_pin_stroke(app, painter, xf);
    if anim_fx_pin_brush_ready(app).is_some() {
        paint_pin_brush_banner(app, painter, rect, t);
    }
    if let Some((_, layer_id, fx, doc_size)) = anim_fx_gizmos_visible(app) {
        paint_water_horizon_gizmo(app, painter, xf, &fx, doc_size, t);
        paint_light_rays_gizmo(app, painter, xf, &fx, doc_size, t);
        paint_cel_light_gizmo(app, painter, xf, layer_id, &fx, t);
    }
}

/// Paints the custom dual-contrast Pin Brush cursor or returns the appropriate gizmo hover/drag cursor icon.
pub(crate) fn anim_fx_owns_cursor(
    app: &PhotocraftApp,
    painter: &egui::Painter,
    xf: &ViewXform,
    response: &egui::Response,
    mods: egui::Modifiers,
) -> Option<CursorIcon> {
    if anim_fx_pin_brush_ready(app).is_some() {
        let pos = response.hover_pos()?;
        let mode_pin = app.ui.timeline.anim_fx_ui.pin_brush_mode_pin ^ mods.alt;
        let (radius, _, _) = app.ui.timeline.anim_fx_ui.sanitized_pin_brush();
        let r = (radius * xf.zoom).max(2.0);
        let col = if mode_pin { Color32::from_rgb(245, 70, 80) } else { Color32::from_rgb(70, 220, 120) };
        painter.circle_stroke(pos, r + 1.0, Stroke::new(1.5, Color32::from_black_alpha(200)));
        painter.circle_stroke(pos, r, Stroke::new(1.5, col));
        painter.circle_filled(pos, 1.5, col);
        return Some(CursorIcon::None);
    }
    let (_, layer_id, fx, doc_size) = anim_fx_gizmos_visible(app)?;
    match app.ui.timeline.anim_fx_gizmo_drag {
        Some(AnimFxGizmoDrag::LightRaysOrigin { .. } | AnimFxGizmoDrag::CelLightAngle { .. }) => return Some(CursorIcon::Grabbing),
        Some(AnimFxGizmoDrag::WaterHorizon { .. }) => return Some(CursorIcon::ResizeVertical),
        None => {}
    }
    let pos = response.hover_pos()?;
    if hit_light_rays_handle(pos, xf, &fx, doc_size) {
        return Some(CursorIcon::Grab);
    }
    if hit_water_horizon_handle(pos, xf, &fx, doc_size) {
        return Some(CursorIcon::ResizeVertical);
    }
    if let Some((center, handle)) = cel_light_gizmo_points(app, layer_id, &fx, xf)
        && hit_cel_light_handle(pos, center, handle)
    {
        return Some(CursorIcon::Grab);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_view_xform() -> ViewXform {
        ViewXform {
            rect: Rect::from_min_size(Pos2::ZERO, vec2(200.0, 200.0)),
            center: [100.0, 100.0],
            zoom: 1.0,
            rotation: 0.0,
            flip: false,
            aspect: 1.0,
        }
    }

    #[test]
    fn pin_brush_stroke_dedup_and_commit_creates_one_undo_step_and_updates_mask() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({ "width": 64, "height": 64 })).expect("new doc");
        let (doc_id, layer_id, undo_before) = {
            let st = app.session.active().expect("active doc");
            let lid = st.active_layer.expect("active layer");
            (st.doc.id.0, lid, st.history.entries().len())
        };
        app.ui.timeline.anim_fx_ui.pin_brush_active = true;
        app.ui.timeline.anim_fx_ui.pin_brush_radius = 8.0;
        app.ui.timeline.anim_fx_ui.pin_brush_hardness = 0.8;
        app.ui.timeline.anim_fx_ui.pin_brush_strength = 1.0;

        let mut pts = Vec::new();
        push_pin_stroke_point(&mut pts, [20.0, 20.0]);
        push_pin_stroke_point(&mut pts, [20.4, 20.3]); // < 1.0 px duplicate skipped
        push_pin_stroke_point(&mut pts, [30.0, 20.0]);
        assert_eq!(pts.len(), 2, "points closer than 1.0 px must be deduplicated");

        commit_pin_stroke(
            &mut app,
            AnimFxPinStroke {
                doc_id,
                layer_id: layer_id.0,
                mode_pin: true,
                points: pts,
            },
        );

        let st_after = app.session.active().expect("active doc");
        assert_eq!(st_after.history.entries().len(), undo_before + 1, "commit must add exactly one Undo step");
        let mask = st_after
            .doc
            .layer(layer_id)
            .and_then(|l| l.anim_fx.as_deref())
            .and_then(|fx| fx.motion_mask.as_ref())
            .expect("motion mask must exist after paint");
        let mut px = [1.0f32; 4];
        let ch = mask.surface.format().channels().clamp(1, 4);
        mask.surface.read_pixel(20, 20, &mut px[..ch]);
        assert!(px[0] < 0.05, "pinned stroke pixel must be near 0.0, got {}", px[0]);
        mask.surface.read_pixel(58, 58, &mut px[..ch]);
        assert!(px[0] > 0.95, "untouched pixel must remain near 1.0, got {}", px[0]);
    }

    #[test]
    fn gizmo_drag_updates_live_preview_and_escape_cancels_cleanly() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({ "width": 100, "height": 100 })).expect("new doc");
        let _ = crate::panel_docking::command(&mut app, "window.panel.animFx", &json!({ "show": true })).expect("open Anim FX");
        app.run(
            "animation.fx.set",
            json!({
                "lightRays": { "enabled": true, "sourceX": 0.5, "sourceY": 0.2 },
                "water": { "enabled": true, "horizonY": 0.6 },
            }),
        )
        .expect("enable light rays and water");

        let (doc_id, layer_id, base_fx, undo_before) = {
            let st = app.session.active().expect("active doc");
            let lid = st.active_layer.expect("active layer");
            let fx = st.doc.layer(lid).and_then(|l| l.anim_fx.as_deref()).cloned().expect("anim_fx");
            (st.doc.id.0, lid, fx, st.history.entries().len())
        };
        let xf = test_view_xform();

        // Simulate Light Rays origin drag -> updates live preview without touching Document or Undo.
        let lr_drag = AnimFxGizmoDrag::LightRaysOrigin { doc_id, layer_id: layer_id.0, start_x: 0.5, start_y: 0.2 };
        app.ui.timeline.anim_fx_gizmo_drag = Some(lr_drag);
        let _ = apply_gizmo_drag_preview(&mut app, lr_drag, &base_fx, &xf, xf.to_screen(80.0, 30.0), [100, 100], false);
        let prev_lr = app.ui.timeline.anim_fx_live_preview.as_ref().expect("light rays live preview");
        assert!((prev_lr.fx.light_rays.source_x - 0.8).abs() < 1e-3);
        assert!((prev_lr.fx.light_rays.source_y - 0.3).abs() < 1e-3);

        // Simulate Water horizon drag -> updates live preview without touching Document or Undo.
        let wa_drag = AnimFxGizmoDrag::WaterHorizon { doc_id, layer_id: layer_id.0, start_y: 0.6 };
        app.ui.timeline.anim_fx_gizmo_drag = Some(wa_drag);
        let _ = apply_gizmo_drag_preview(&mut app, wa_drag, &base_fx, &xf, xf.to_screen(50.0, 75.0), [100, 100], false);
        let prev_wa = app.ui.timeline.anim_fx_live_preview.as_ref().expect("water live preview");
        assert!((prev_wa.fx.water.horizon_y - 0.75).abs() < 1e-3);

        // Committed Document & Undo stack must remain untouched.
        let st_mid = app.session.active().expect("active doc");
        assert_eq!(st_mid.history.entries().len(), undo_before);
        let committed_fx = st_mid.doc.layer(layer_id).and_then(|l| l.anim_fx.as_deref()).expect("committed fx");
        assert!((committed_fx.light_rays.source_x - 0.5).abs() < 1e-4);
        assert!((committed_fx.water.horizon_y - 0.6).abs() < 1e-4);

        // Escape cancels gizmo drag and live preview cleanly.
        let ctx = egui::Context::default();
        PhotocraftApp::setup_context(&ctx, crate::theme::ThemeKind::ALL[0]);
        let esc_event = egui::Event::Key {
            key: egui::Key::Escape,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        };
        let mut escaped = false;
        let _ = ctx.run_ui(egui::RawInput { events: vec![esc_event], ..Default::default() }, |_| {
            escaped = crate::panels::timeline_ui::handle_timeline_escape(&mut app, &ctx);
        });
        assert!(escaped, "Escape must cancel active gizmo drag");
        assert!(app.ui.timeline.anim_fx_gizmo_drag.is_none());
        assert!(app.ui.timeline.anim_fx_live_preview.is_none());
    }

    #[test]
    fn mask_overlay_cache_reuses_texture_when_fingerprint_unchanged() {
        let mut mask = AnimFxMask::full_motion();
        let ch = mask.surface.format().channels();
        let pinned_region = photocraft_geom::Rect::new(0, 0, 16, 16);
        mask.surface.try_write_region(pinned_region, &vec![0.0f32; 16 * 16 * ch]).expect("write pinned block");

        // Verify MAX_MASK_SIDE downsampling cap on large document dimensions.
        let big_img = build_mask_overlay_image(&mask, photocraft_geom::Rect::new(0, 0, 4096, 2048)).expect("build downsampled overlay");
        assert_eq!(big_img.size[0], MAX_MASK_SIDE);
        assert_eq!(big_img.size[1], MAX_MASK_SIDE / 2);

        // Verify rubylith alpha mapping: pinned (0.0) -> alpha 140, unpinned (1.0) -> alpha 0.
        let rect_64 = photocraft_geom::Rect::new(0, 0, 64, 64);
        let img = build_mask_overlay_image(&mask, rect_64).expect("build 64x64 overlay");
        let pinned_px = img.pixels[4 * 64 + 4];
        let unpinned_px = img.pixels[48 * 64 + 48];
        assert_eq!(pinned_px.a(), 140, "pinned weight 0.0 must map to translucent red alpha 140");
        assert_eq!(unpinned_px.a(), 0, "unpinned weight 1.0 must map to 0 alpha");

        // Verify cache lookup reuses the same TextureId for an unchanged fingerprint.
        let ctx = egui::Context::default();
        let fp = crate::surface_fingerprint(&mask.surface);
        let key = MaskOverlayKey { doc_id: 1, layer_id: 2, surface_fp: fp, invert: false, rect: rect_64 };
        let handle = ctx.load_texture("test-anim-fx-mask", img, egui::TextureOptions::LINEAR);
        let expected_id = handle.id();
        let mut cache = MaskOverlayCache::default();
        let inserted = cache.insert(key, Some(handle));
        assert_eq!(inserted, Some(expected_id));
        assert_eq!(cache.lookup(&key), Some(Some(expected_id)));
    }

    #[test]
    fn pin_brush_ignores_pre_press_hover_moves_and_commits_single_frame_tap() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({ "width": 64, "height": 64 })).expect("new doc");
        let (layer_id, undo_before) = {
            let st = app.session.active().expect("active doc");
            (st.active_layer.expect("active layer"), st.history.entries().len())
        };
        app.ui.timeline.anim_fx_ui.pin_brush_active = true;
        app.ui.timeline.anim_fx_ui.pin_brush_mode_pin = true;
        app.ui.timeline.anim_fx_ui.pin_brush_radius = 6.0;
        app.ui.timeline.anim_fx_ui.pin_brush_hardness = 0.8;
        app.ui.timeline.anim_fx_ui.pin_brush_strength = 1.0;

        let xf = test_view_xform();
        let far_point = xf.to_screen(56.0, 56.0);
        let tap = xf.to_screen(12.0, 12.0);

        let ctx = egui::Context::default();
        PhotocraftApp::setup_context(&ctx, crate::theme::ThemeKind::ALL[0]);
        let mut warmup = ctx.run_ui(egui::RawInput { screen_rect: Some(xf.rect), ..Default::default() }, |ui| {
            let _ = ui.allocate_rect(xf.rect, egui::Sense::click_and_drag());
        });
        warmup.textures_delta.clear();
        let raw = egui::RawInput {
            screen_rect: Some(xf.rect),
            events: vec![
                egui::Event::PointerMoved(far_point),
                egui::Event::PointerButton {
                    pos: tap,
                    button: PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                },
                egui::Event::PointerButton {
                    pos: tap,
                    button: PointerButton::Primary,
                    pressed: false,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
            ..Default::default()
        };
        let mut handled = false;
        let mut out = ctx.run_ui(raw, |ui| {
            let response = ui.allocate_rect(xf.rect, egui::Sense::click_and_drag());
            handled = handle_anim_fx_canvas_input(&mut app, &ctx, &response, &xf, egui::Modifiers::NONE);
        });
        out.textures_delta.clear();

        assert!(handled, "Pin Brush must handle primary tap input");
        assert!(app.ui.timeline.anim_fx_pin_stroke.is_none(), "single-frame tap must commit and clear stroke");
        let st_after = app.session.active().expect("active doc");
        assert_eq!(st_after.history.entries().len(), undo_before + 1, "single-frame tap must commit 1 Undo step");
        let mask = st_after
            .doc
            .layer(layer_id)
            .and_then(|l| l.anim_fx.as_deref())
            .and_then(|fx| fx.motion_mask.as_ref())
            .expect("motion mask must exist after tap");
        let mut px = [1.0f32; 4];
        let ch = mask.surface.format().channels().clamp(1, 4);
        mask.surface.read_pixel(12, 12, &mut px[..ch]);
        assert!(px[0] < 0.05, "tapped pixel must be pinned (< 0.05), got {}", px[0]);
        mask.surface.read_pixel(56, 56, &mut px[..ch]);
        assert!(px[0] > 0.95, "pre-press hover point must remain unpinned (> 0.95), got {}", px[0]);
    }

    #[test]
    fn mask_overlay_fast_paths_uniform_sparse_masks() {
        let full = AnimFxMask::full_motion();
        assert_eq!(full.surface.tile_count(), 0);
        assert!(!full.invert);
        assert!(
            build_mask_overlay_image(&full, photocraft_geom::Rect::new(0, 0, 512, 512)).is_none(),
            "uniform full_motion mask must return None"
        );

        let pinned = AnimFxMask::pinned_all();
        assert_eq!(pinned.surface.tile_count(), 0);
        assert!(!pinned.invert);
        let img = build_mask_overlay_image(&pinned, photocraft_geom::Rect::new(0, 0, 512, 512))
            .expect("uniform pinned_all mask must return 1x1 image");
        assert_eq!(img.size, [1, 1], "uniform pinned_all fast path must emit a 1x1 rubylith image");
        assert_eq!(img.pixels.len(), 1);
        assert_eq!(img.pixels[0].a(), 140, "uniform pinned_all alpha must be 140");
        assert_eq!(img.pixels[0], Color32::from_rgba_unmultiplied(235, 45, 55, 140));
    }

    #[test]
    fn gizmos_hidden_when_master_fx_disabled_and_escape_exits_pin_brush_with_panels_closed() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({ "width": 100, "height": 100 })).expect("new doc");
        let _ = crate::panel_docking::command(&mut app, "window.panel.animFx", &json!({ "show": true }))
            .expect("open Anim FX");
        app.run(
            "animation.fx.set",
            json!({
                "enabled": true,
                "lightRays": { "enabled": true, "sourceX": 0.5, "sourceY": 0.2 },
            }),
        )
        .expect("enable light rays");
        assert!(anim_fx_gizmos_visible(&app).is_some(), "gizmos must show when master FX and Light Rays are enabled");

        app.run("animation.fx.set", json!({ "enabled": false })).expect("disable master FX");
        assert!(anim_fx_gizmos_visible(&app).is_none(), "gizmos must hide when master fx.enabled is false");

        let _ = crate::panel_docking::command(&mut app, "window.panel.animFx", &json!({ "show": false }))
            .expect("close Anim FX");
        let _ = crate::panel_docking::command(&mut app, "window.panel.timeline", &json!({ "show": false }))
            .expect("close Timeline");
        app.ui.timeline.open = false;
        assert!(!crate::panel_docking::is_visible(&app, "window.panel.animFx"));
        assert!(!app.ui.timeline.open);

        app.ui.timeline.anim_fx_ui.pin_brush_active = true;
        let ctx = egui::Context::default();
        PhotocraftApp::setup_context(&ctx, crate::theme::ThemeKind::ALL[0]);
        let esc_event = egui::Event::Key {
            key: egui::Key::Escape,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        };
        let mut escaped = false;
        let mut out = ctx.run_ui(egui::RawInput { events: vec![esc_event], ..Default::default() }, |_| {
            escaped = crate::panels::timeline_ui::handle_timeline_escape(&mut app, &ctx);
        });
        out.textures_delta.clear();
        assert!(escaped, "Escape must exit Pin Brush even when Anim FX and Timeline panels are closed");
        assert!(!app.ui.timeline.anim_fx_ui.pin_brush_active);
    }

    #[test]
    fn pin_brush_does_not_paint_through_overlapping_floating_window() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({ "width": 64, "height": 64 })).expect("new doc");
        let (layer_id, undo_before) = {
            let st = app.session.active().expect("active doc");
            (st.active_layer.expect("active layer"), st.history.entries().len())
        };
        app.ui.timeline.anim_fx_ui.pin_brush_active = true;
        app.ui.timeline.anim_fx_ui.pin_brush_mode_pin = true;
        app.ui.timeline.anim_fx_ui.pin_brush_radius = 6.0;
        app.ui.timeline.anim_fx_ui.pin_brush_hardness = 0.8;
        app.ui.timeline.anim_fx_ui.pin_brush_strength = 1.0;

        let xf = test_view_xform();
        let click_pos = xf.to_screen(24.0, 24.0);
        let panel_rect = Rect::from_center_size(click_pos, vec2(80.0, 80.0));

        let ctx = egui::Context::default();
        PhotocraftApp::setup_context(&ctx, crate::theme::ThemeKind::ALL[0]);

        let run_frame = |app: &mut PhotocraftApp, events: Vec<egui::Event>| -> (bool, bool) {
            let mut panel_hit = false;
            let mut canvas_down = false;
            let mut out = ctx.run_ui(egui::RawInput { screen_rect: Some(xf.rect), events, ..Default::default() }, |ui| {
                let response = ui.allocate_rect(xf.rect, egui::Sense::click_and_drag());
                canvas_down = response.is_pointer_button_down_on() || response.clicked_by(PointerButton::Primary);
                let _ = handle_anim_fx_canvas_input(app, &ctx, &response, &xf, egui::Modifiers::NONE);
                egui::Area::new(egui::Id::unique("pin-brush-test-floating-panel"))
                    .order(egui::Order::Foreground)
                    .fixed_pos(panel_rect.min)
                    .show(&ctx, |fui| {
                        let pr = fui.allocate_rect(panel_rect, egui::Sense::click_and_drag());
                        panel_hit = pr.is_pointer_button_down_on() || pr.clicked_by(PointerButton::Primary);
                    });
            });
            out.textures_delta.clear();
            (panel_hit, canvas_down)
        };

        // Warm-up frame so egui records both the canvas and the overlapping floating Area.
        let _ = run_frame(&mut app, vec![]);
        let (panel_hit_press, canvas_down_press) = run_frame(
            &mut app,
            vec![
                egui::Event::PointerMoved(click_pos),
                egui::Event::PointerButton {
                    pos: click_pos,
                    button: PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
        );
        assert!(panel_hit_press, "overlapping floating panel must capture the pointer press");
        assert!(!canvas_down_press, "canvas response behind floating panel must not receive press");
        assert!(app.ui.timeline.anim_fx_pin_stroke.is_none(), "Pin Brush must not start a stroke through a floating panel");

        let _ = run_frame(
            &mut app,
            vec![egui::Event::PointerButton {
                pos: click_pos,
                button: PointerButton::Primary,
                pressed: false,
                modifiers: egui::Modifiers::NONE,
            }],
        );
        assert!(app.ui.timeline.anim_fx_pin_stroke.is_none());
        let st_after = app.session.active().expect("active doc");
        assert_eq!(st_after.history.entries().len(), undo_before, "Undo history must remain untouched");
        assert!(
            st_after
                .doc
                .layer(layer_id)
                .and_then(|l| l.anim_fx.as_deref())
                .and_then(|fx| fx.motion_mask.as_ref())
                .is_none(),
            "motion_mask must not be created or mutated by clicks on floating panels"
        );
    }

    #[test]
    fn inverse_transform_brush_and_pin_brush_land_under_cursor_on_transformed_layer() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({ "width": 64, "height": 64, "background": "transparent" })).expect("new doc");
        app.run("timeline.create", json!({ "duration": 6, "fps": 12.0 })).expect("timeline");
        let (doc_id, layer_id) = {
            let st = app.session.active().expect("active doc");
            (st.doc.id.0, st.active_layer.expect("active layer"))
        };
        app.run("animation.motion.setPivot", json!({ "layer": layer_id.0, "pivot": [32.0, 32.0] })).expect("pivot");
        app.run("animation.motion.setKey", json!({ "layer": layer_id.0, "frame": 0, "channel": "posX", "value": 30.0, "interp": "hold" }))
            .expect("posX");
        app.run("animation.motion.setKey", json!({ "layer": layer_id.0, "frame": 0, "channel": "rotation", "value": 90.0, "interp": "hold" }))
            .expect("rotation");
        app.run("animation.motion.setKey", json!({ "layer": layer_id.0, "frame": 0, "channel": "scaleX", "value": 2.0, "interp": "hold" }))
            .expect("scaleX");
        app.run("animation.motion.setKey", json!({ "layer": layer_id.0, "frame": 0, "channel": "scaleY", "value": 2.0, "interp": "hold" }))
            .expect("scaleY");

        let inv = {
            let st = app.session.active().expect("active doc");
            photocraft_compose::layer_world_affine(&st.doc, layer_id, 0).inverse().expect("invertible world affine")
        };
        let rest_pt = inv.apply(photocraft_geom::Point::new(42.0, 32.0));
        let (rx, ry) = (rest_pt.x.round() as i32, rest_pt.y.round() as i32);
        assert!((rx - 42).abs() + (ry - 32).abs() > 6, "rest-pose coord ({rx}, {ry}) must be distinct from canvas (42, 32)");

        app.ui.tool = crate::Tool::Brush;
        app.run("tools.setColor", json!({ "foreground": "#ff0000" })).expect("fg color");
        app.run("tools.setBrush", json!({ "size": 8.0, "hardness": 1.0, "opacity": 1.0, "flow": 1.0, "smoothing": { "enabled": false } }))
            .expect("brush");
        let rev_before = app.session.active().expect("active doc").revision;

        super::super::tool_input::tool_event(
            &mut app,
            super::super::tool_input::ToolEvent::Down { x: 42.0, y: 32.0, pressure: 1.0 },
            egui::Modifiers::NONE,
        );
        let live_key = app.live_stroke.as_ref().expect("live stroke active").display_key();
        let live_dmg = super::super::textures::damage_since(&app, 0, (rev_before, 0), (rev_before, live_key), 0, (0, None))
            .expect("live stroke damage");
        assert!(
            (live_dmg.x0..live_dmg.x1).contains(&42) && (live_dmg.y0..live_dmg.y1).contains(&32),
            "live damage_since must project onto visible cursor (42, 32), got {live_dmg:?}"
        );

        super::super::tool_input::tool_event(
            &mut app,
            super::super::tool_input::ToolEvent::Up { x: 42.0, y: 32.0 },
            egui::Modifiers::NONE,
        );
        assert!(app.committed_stroke.is_some(), "transformed brush stroke must commit with fromLive: true");
        let rev_after = app.session.active().expect("active doc").revision;
        let commit_dmg = super::super::textures::damage_since(&app, 0, (rev_before, 0), (rev_after, 0), 0, (rev_before, None))
            .expect("committed stroke damage");
        assert!(
            (commit_dmg.x0..commit_dmg.x1).contains(&42) && (commit_dmg.y0..commit_dmg.y1).contains(&32),
            "committed damage_since must project onto visible cursor (42, 32), got {commit_dmg:?}"
        );

        {
            let doc = &app.session.active().expect("active doc").doc;
            let comp = photocraft_compose::render_at_frame(doc, doc.bounds(), 0);
            let vis_px = comp.get(42, 32);
            assert!(vis_px[0] > 0.9 && vis_px[3] > 0.9, "composite pixel at cursor (42, 32) must be painted, got {vis_px:?}");
            let raw_rest = doc.layer(layer_id).expect("layer").surface().expect("surface").rgba(42, 32);
            assert!(raw_rest[3] < 0.05, "raw rest-pose pixel (42, 32) must remain unpainted, got {raw_rest:?}");
        }

        // Pin Brush at visible canvas point (42, 32) must pin rest-pose (rx, ry) and leave raw (42, 32) unpinned.
        app.ui.timeline.anim_fx_ui.pin_brush_active = true;
        app.ui.timeline.anim_fx_ui.pin_brush_radius = 6.0;
        app.ui.timeline.anim_fx_ui.pin_brush_hardness = 1.0;
        app.ui.timeline.anim_fx_ui.pin_brush_strength = 1.0;
        commit_pin_stroke(
            &mut app,
            AnimFxPinStroke {
                doc_id,
                layer_id: layer_id.0,
                mode_pin: true,
                points: vec![[42.0, 32.0]],
            },
        );
        let st_after = app.session.active().expect("active doc");
        let mask = st_after
            .doc
            .layer(layer_id)
            .and_then(|l| l.anim_fx.as_deref())
            .and_then(|fx| fx.motion_mask.as_ref())
            .expect("motion mask created");
        let mut px = [1.0f32; 4];
        let ch = mask.surface.format().channels().clamp(1, 4);
        mask.surface.read_pixel(rx, ry, &mut px[..ch]);
        assert!(px[0] < 0.1, "inverse-transformed rest-pose ({rx}, {ry}) must be pinned (< 0.1), got {}", px[0]);
        mask.surface.read_pixel(42, 32, &mut px[..ch]);
        assert!(px[0] > 0.9, "raw canvas coordinate (42, 32) in rest-pose mask must remain unpinned (> 0.9), got {}", px[0]);
    }

    #[test]
    fn mask_overlay_covers_negative_rest_pose_tiles_on_transformed_layer() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({ "width": 64, "height": 64 })).expect("new doc");
        app.run("timeline.create", json!({ "duration": 6, "fps": 12.0 })).expect("timeline");
        let layer_id = app.session.active().expect("active doc").active_layer.expect("active layer");
        app.run("animation.motion.setKey", json!({ "layer": layer_id.0, "frame": 0, "channel": "posX", "value": 40.0, "interp": "hold" }))
            .expect("posX");

        let mut mask = AnimFxMask::full_motion();
        let ch = mask.surface.format().channels();
        let neg_region = photocraft_geom::Rect::new(-24, 8, 0, 24);
        mask.surface
            .try_write_region(neg_region, &vec![0.0f32; 24 * 16 * ch])
            .expect("write negative rest-pose mask tiles");

        let doc = &app.session.active().expect("active doc").doc;
        let rect = mask_overlay_rect(doc, layer_id, &mask);
        assert!(rect.x0 < 0, "mask_overlay_rect must extend to negative x0, got {rect:?}");
        assert!(rect.contains(-12, 16), "mask_overlay_rect must include (-12, 16), got {rect:?}");

        let img = build_mask_overlay_image(&mask, rect).expect("build overlay image for negative rest-pose tiles");
        let tx = (-12i32).abs_diff(rect.x0) as usize;
        let ty = 16i32.abs_diff(rect.y0) as usize;
        let pinned_px = img.pixels[ty * img.size[0] + tx];
        assert_eq!(pinned_px.a(), 140, "negative rest-pose pinned pixel (-12, 16) must map to rubylith alpha 140, got {pinned_px:?}");
        let unpinned_tx = 32i32.abs_diff(rect.x0) as usize;
        let unpinned_ty = 48i32.abs_diff(rect.y0) as usize;
        assert_eq!(img.pixels[unpinned_ty * img.size[0] + unpinned_tx].a(), 0, "unpinned pixel must stay transparent");
    }

    #[test]
    fn cel_light_gizmo_drag_snaps_with_shift_routes_keyed_vs_static_and_hides_in_layer_motion_edit() {
        // 1) cel_angle_from_pointer 15-deg Shift snap check.
        let c = pos2(100.0, 100.0);
        let raw_pt = c + vec2(37.0_f32.to_radians().cos(), 37.0_f32.to_radians().sin()) * 56.0;
        let unsnapped = cel_angle_from_pointer(c, raw_pt, false);
        let snapped = cel_angle_from_pointer(c, raw_pt, true);
        assert!((unsnapped - 37.0).abs() < 0.2, "unsnapped angle should be ~37 deg, got {unsnapped}");
        assert!((snapped - 30.0).abs() < 1e-3, "Shift snap should quantize 37 deg to 30 deg, got {snapped}");
        let raw_pt2 = c + vec2(38.0_f32.to_radians().cos(), 38.0_f32.to_radians().sin()) * 56.0;
        assert!((cel_angle_from_pointer(c, raw_pt2, true) - 45.0).abs() < 1e-3, "Shift snap should quantize 38 deg to 45 deg");

        // 2) Setup doc + timeline + Cel Shading + Anim FX panel visible.
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({ "width": 100, "height": 100 })).expect("new doc");
        app.run("timeline.create", json!({ "duration": 24, "fps": 24.0 })).expect("timeline");
        let _ = crate::panel_docking::command(&mut app, "window.panel.animFxCelShading", &json!({ "show": true }))
            .expect("open Cel Shading tab");
        app.run("animation.fx.set", json!({ "celShading": { "enabled": true, "lightAngleDeg": 225.0 } }))
            .expect("enable cel shading");

        assert!(anim_fx_gizmos_visible(&app).is_some(), "Cel Light gizmo must be visible when Cel Shading enabled");
        app.ui.timeline.layer_motion_ui.edit_on_canvas = true;
        assert!(
            anim_fx_gizmos_visible(&app).is_none(),
            "Anim FX gizmos must hide while layer_motion_ui.edit_on_canvas is active"
        );
        app.ui.timeline.layer_motion_ui.edit_on_canvas = false;

        let (doc_id, layer_id, base_fx, undo_before) = {
            let st = app.session.active().expect("active doc");
            let lid = st.active_layer.expect("active layer");
            let fx = st.doc.layer(lid).and_then(|l| l.anim_fx.as_deref()).cloned().expect("fx");
            (st.doc.id.0, lid, fx, st.history.entries().len())
        };
        let xf = test_view_xform();
        let (center, _) = cel_light_gizmo_points(&app, layer_id, &base_fx, &xf).expect("cel gizmo points");

        // 3) Static drag preview + 1-Undo animation.fx.set commit (with Shift snap to 315 deg).
        let static_drag = AnimFxGizmoDrag::CelLightAngle {
            doc_id,
            layer_id: layer_id.0,
            frame: 0,
            start_angle_deg: 225.0,
            current_angle_deg: 225.0,
            keyed: false,
            moved: false,
        };
        let ptr_312 = center + vec2(312.0_f32.to_radians().cos(), 312.0_f32.to_radians().sin()) * CEL_LIGHT_RING_RADIUS;
        let updated_static = apply_gizmo_drag_preview(&mut app, static_drag, &base_fx, &xf, ptr_312, [100, 100], true);
        let prev = app.ui.timeline.anim_fx_live_preview.as_ref().expect("static live preview");
        assert!((prev.fx.cel_shading.light_angle_deg - 315.0).abs() < 1e-3);
        assert_eq!(app.session.active().expect("doc").history.entries().len(), undo_before);

        let taken_prev = app.ui.timeline.anim_fx_live_preview.take();
        commit_gizmo_drag(&mut app, updated_static, taken_prev);
        let st_after_static = app.session.active().expect("doc");
        assert_eq!(st_after_static.history.entries().len(), undo_before + 1, "static commit must add 1 Undo step");
        let committed_ang = st_after_static
            .doc
            .layer(layer_id)
            .and_then(|l| l.anim_fx.as_deref())
            .expect("fx")
            .cel_shading
            .light_angle_deg;
        assert!((committed_ang - 315.0).abs() < 1e-3, "static commit must update light_angle_deg to 315, got {committed_ang}");

        // 4) Keyed FxCelLightAngle drag preview -> single-press Esc cancel clears both drag & layer_motion_live_preview.
        app.run("animation.motion.setKey", json!({ "layer": layer_id.0, "frame": 0, "channel": "fxCelLightAngle", "value": 180.0 }))
            .expect("key F0");
        app.run("animation.motion.setKey", json!({ "layer": layer_id.0, "frame": 10, "channel": "fxCelLightAngle", "value": 300.0 }))
            .expect("key F10");
        app.run("timeline.setFrame", json!({ "frame": 5 })).expect("seek F5");

        let fx_f5 = anim_fx_gizmos_visible(&app).expect("visible at F5").2;
        assert!((fx_f5.cel_shading.light_angle_deg - 240.0).abs() < 1e-2, "anim_fx_gizmos_visible must evaluate keyed FxCelLightAngle at F5");

        let keyed_drag = AnimFxGizmoDrag::CelLightAngle {
            doc_id,
            layer_id: layer_id.0,
            frame: 5,
            start_angle_deg: 240.0,
            current_angle_deg: 240.0,
            keyed: true,
            moved: false,
        };
        let ptr_90 = center + vec2(0.0, CEL_LIGHT_RING_RADIUS);
        let updated_keyed = apply_gizmo_drag_preview(&mut app, keyed_drag, &fx_f5, &xf, ptr_90, [100, 100], false);
        app.ui.timeline.anim_fx_gizmo_drag = Some(updated_keyed);
        assert!(
            app.ui.timeline.layer_motion_live_preview.as_ref().is_some_and(|p| p.dragging),
            "keyed Cel Light drag must populate dragging layer_motion_live_preview"
        );

        let ctx = egui::Context::default();
        PhotocraftApp::setup_context(&ctx, crate::theme::ThemeKind::ALL[0]);
        let esc_event = egui::Event::Key {
            key: egui::Key::Escape,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        };
        let mut escaped = false;
        let _ = ctx.run_ui(egui::RawInput { events: vec![esc_event], ..Default::default() }, |_| {
            escaped = crate::panels::timeline_ui::handle_timeline_escape(&mut app, &ctx);
        });
        assert!(escaped, "single Esc must cancel keyed Cel Light gizmo drag");
        assert!(app.ui.timeline.anim_fx_gizmo_drag.is_none(), "Esc must clear anim_fx_gizmo_drag");
        assert!(
            app.ui.timeline.layer_motion_live_preview.is_none(),
            "single Esc must clear dragging layer_motion_live_preview"
        );

        // 5) Keyed commit with Auto-Key ON -> commits animation.motion.setKey at F5.
        app.ui.timeline.layer_motion_ui.auto_key = true;
        let updated_keyed_commit = apply_gizmo_drag_preview(&mut app, keyed_drag, &fx_f5, &xf, ptr_90, [100, 100], true);
        commit_gizmo_drag(&mut app, updated_keyed_commit, None);
        assert!(app.ui.timeline.layer_motion_live_preview.is_none(), "Auto-Key commit must clear live preview");
        let f5_key = app
            .session
            .active()
            .expect("doc")
            .doc
            .layer(layer_id)
            .and_then(|l| l.anim_motion.as_deref())
            .and_then(|m| m.track(AnimChannelId::FxCelLightAngle))
            .and_then(|tr| tr.key_at(5))
            .expect("F5 key committed");
        assert!((f5_key.value - 90.0).abs() < 1e-2, "F5 FxCelLightAngle key must be 90 deg, got {}", f5_key.value);
    }
}
