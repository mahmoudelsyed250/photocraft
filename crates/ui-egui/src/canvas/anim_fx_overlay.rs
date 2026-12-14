//! On-canvas Anim FX interaction & visualization:
//! - Interactive Motion Pin Mask Brush (`Pin` / `Move`, `Alt` flip, live stroke preview, 1-Undo commit).
//! - Cached translucent rubylith overlay for `motion_mask` (`MAX_MASK_CACHE = 4`, `MAX_MASK_SIDE = 1024`).
//! - Direct canvas gizmos for Light Rays sun origin (`source_x`/`source_y`) and Water horizon (`horizon_y`).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use egui::{Color32, CornerRadius, CursorIcon, FontId, PointerButton, Pos2, Rect, Stroke, StrokeKind, pos2, vec2};
use photocraft_doc::anim_fx::{AnimFxMask, LayerAnimFx};
use photocraft_doc::{Document, LayerId};
use serde_json::json;

use super::paint::paint_mapped_image_at;
use super::view_xform::ViewXform;
use crate::PhotocraftApp;
use crate::panels::anim_fx_studio::AnimFxLivePreview;
use crate::theme::Tokens;

const MAX_MASK_CACHE: usize = 4;
const MAX_MASK_SIDE: usize = 1024;
const MAX_PIN_STROKE_POINTS: usize = 4096;
const LIGHT_RAYS_HIT_RADIUS: f32 = 14.0;
const WATER_HORIZON_HIT_BAND: f32 = 12.0;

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
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct MaskOverlayKey {
    doc_id: u64,
    layer_id: u64,
    surface_fp: u64,
    invert: bool,
    width: u32,
    height: u32,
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
    let fx = app
        .ui
        .timeline
        .anim_fx_live_preview
        .as_ref()
        .filter(|p| p.doc_id == st.doc.id.0 && p.layer_id == layer_id.0)
        .map(|p| p.fx.clone())
        .or_else(|| layer.anim_fx.as_deref().cloned())?;
    if !fx.light_rays.enabled && !fx.water.enabled {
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

fn commit_pin_stroke(app: &mut PhotocraftApp, stroke: AnimFxPinStroke) {
    if stroke.points.is_empty() {
        return;
    }
    if app.session.active().is_none_or(|st| st.doc.id.0 != stroke.doc_id) {
        return;
    }
    let (radius, hardness, strength) = app.ui.timeline.anim_fx_ui.sanitized_pin_brush();
    let mode = if stroke.mode_pin { "pin" } else { "move" };
    let params = json!({
        "layer": stroke.layer_id,
        "points": stroke.points,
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

fn handle_pin_brush_input(
    app: &mut PhotocraftApp,
    ctx: &egui::Context,
    response: &egui::Response,
    xf: &ViewXform,
    mods: egui::Modifiers,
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
    let primary_down = ctx.input(|i| i.pointer.primary_down());
    let active_on_canvas = primary_down
        && (response.is_pointer_button_down_on()
            || response.drag_started_by(PointerButton::Primary)
            || response.dragged_by(PointerButton::Primary)
            || app.ui.timeline.anim_fx_pin_stroke.is_some());
    if active_on_canvas {
        if app.ui.timeline.anim_fx_pin_stroke.is_none() {
            let mode_pin = app.ui.timeline.anim_fx_ui.pin_brush_mode_pin ^ mods.alt;
            app.ui.timeline.anim_fx_pin_stroke = Some(AnimFxPinStroke {
                doc_id,
                layer_id: layer_id.0,
                mode_pin,
                points: Vec::new(),
            });
        }
        let moved: Vec<Pos2> = ctx.input(|i| {
            i.events
                .iter()
                .filter_map(|ev| match ev {
                    egui::Event::PointerButton { pos, button: PointerButton::Primary, pressed: true, .. }
                    | egui::Event::PointerMoved(pos) => Some(*pos),
                    _ => None,
                })
                .collect()
        });
        if let Some(stroke) = app.ui.timeline.anim_fx_pin_stroke.as_mut() {
            if moved.is_empty() {
                if let Some(p) = response.interact_pointer_pos().or_else(|| ctx.input(|i| i.pointer.latest_pos())) {
                    let d = xf.to_doc(p);
                    push_pin_stroke_point(&mut stroke.points, [d[0] as f32, d[1] as f32]);
                }
            } else {
                for p in moved {
                    let d = xf.to_doc(p);
                    push_pin_stroke_point(&mut stroke.points, [d[0] as f32, d[1] as f32]);
                }
            }
        }
        ctx.request_repaint();
    } else if !primary_down
        && let Some(stroke) = app.ui.timeline.anim_fx_pin_stroke.take()
    {
        commit_pin_stroke(app, stroke);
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

fn apply_gizmo_drag_preview(
    app: &mut PhotocraftApp,
    drag: AnimFxGizmoDrag,
    base_fx: &LayerAnimFx,
    xf: &ViewXform,
    pos: Pos2,
    doc_size: [u32; 2],
) {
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
    };
    fx.sanitize();
    app.ui.timeline.anim_fx_live_preview = Some(AnimFxLivePreview { doc_id, layer_id, fx });
}

fn commit_gizmo_drag(app: &mut PhotocraftApp, drag: AnimFxGizmoDrag, preview: Option<AnimFxLivePreview>) {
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
    };
    if app.session.active().is_none_or(|st| st.doc.id.0 != doc_id) {
        return;
    }
    if let Err(err) = app.run("animation.fx.set", params) {
        app.ui.status = err;
        app.ui.status_error = true;
    }
}

fn handle_gizmo_drag_input(
    app: &mut PhotocraftApp,
    ctx: &egui::Context,
    response: &egui::Response,
    xf: &ViewXform,
) -> bool {
    let Some((doc_id, layer_id, fx, doc_size)) = anim_fx_gizmos_visible(app) else {
        app.ui.timeline.anim_fx_gizmo_drag = None;
        return false;
    };
    if let Some(drag) = app.ui.timeline.anim_fx_gizmo_drag {
        let matches = match drag {
            AnimFxGizmoDrag::LightRaysOrigin { doc_id: d, layer_id: l, .. }
            | AnimFxGizmoDrag::WaterHorizon { doc_id: d, layer_id: l, .. } => d == doc_id && l == layer_id.0,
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
        if hit_light_rays_handle(pos, xf, &fx, doc_size) {
            app.ui.timeline.anim_fx_gizmo_drag = Some(AnimFxGizmoDrag::LightRaysOrigin {
                doc_id,
                layer_id: layer_id.0,
                start_x: fx.light_rays.source_x,
                start_y: fx.light_rays.source_y,
            });
        } else if hit_water_horizon_handle(pos, xf, &fx, doc_size) {
            app.ui.timeline.anim_fx_gizmo_drag = Some(AnimFxGizmoDrag::WaterHorizon {
                doc_id,
                layer_id: layer_id.0,
                start_y: fx.water.horizon_y,
            });
        }
    }

    let Some(drag) = app.ui.timeline.anim_fx_gizmo_drag else {
        return false;
    };
    if primary_down {
        if let Some(pos) = response.interact_pointer_pos().or_else(|| ctx.input(|i| i.pointer.latest_pos())) {
            apply_gizmo_drag_preview(app, drag, &fx, xf, pos, doc_size);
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
        return handle_pin_brush_input(app, ctx, response, xf, mods, doc_id, layer_id);
    }
    if app.ui.timeline.anim_fx_pin_stroke.is_some() {
        app.ui.timeline.anim_fx_pin_stroke = None;
    }
    handle_gizmo_drag_input(app, ctx, response, xf)
}

fn build_mask_overlay_image(mask: &AnimFxMask, doc_w: u32, doc_h: u32) -> Option<egui::ColorImage> {
    if doc_w == 0 || doc_h == 0 {
        return None;
    }
    let max_dim = doc_w.max(doc_h) as f32;
    let (tw, th) = if max_dim > MAX_MASK_SIDE as f32 {
        let s = MAX_MASK_SIDE as f32 / max_dim;
        (
            ((doc_w as f32 * s).round() as usize).clamp(1, MAX_MASK_SIDE),
            ((doc_h as f32 * s).round() as usize).clamp(1, MAX_MASK_SIDE),
        )
    } else {
        (doc_w as usize, doc_h as usize)
    };
    let fmt = mask.surface.format();
    let ch = fmt.channels().clamp(1, 8);
    let sx_scale = doc_w as f32 / tw as f32;
    let sy_scale = doc_h as f32 / th as f32;
    let max_x = i32::try_from(doc_w - 1).unwrap_or(i32::MAX);
    let max_y = i32::try_from(doc_h - 1).unwrap_or(i32::MAX);
    let mut pixels = Vec::with_capacity(tw.saturating_mul(th));
    let mut sample = [0.0f32; 8];
    for ty in 0..th {
        let y = (((ty as f32 + 0.5) * sy_scale).floor() as i32).clamp(0, max_y);
        for tx in 0..tw {
            let x = (((tx as f32 + 0.5) * sx_scale).floor() as i32).clamp(0, max_x);
            mask.surface.read_pixel(x, y, &mut sample[..ch]);
            let raw = sample[0].clamp(0.0, 1.0);
            let effective_weight = if mask.invert { 1.0 - raw } else { raw };
            let alpha = ((1.0 - effective_weight).clamp(0.0, 1.0) * 140.0).round() as u8;
            pixels.push(if alpha == 0 {
                Color32::TRANSPARENT
            } else {
                Color32::from_rgba_unmultiplied(235, 45, 55, alpha)
            });
        }
    }
    Some(egui::ColorImage::new([tw, th], pixels))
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
    if doc.size.width == 0 || doc.size.height == 0 {
        return;
    }

    let fp = crate::surface_fingerprint(&mask.surface);
    let key = MaskOverlayKey {
        doc_id: doc.id.0,
        layer_id: layer.id.0,
        surface_fp: fp,
        invert: mask.invert,
        width: doc.size.width,
        height: doc.size.height,
    };
    let cache = mask_overlay_cache(ctx);
    let hit = cache.lock().unwrap_or_else(PoisonError::into_inner).lookup(&key);
    let tex_id = match hit {
        Some(v) => v,
        None => {
            let handle = build_mask_overlay_image(mask, doc.size.width, doc.size.height).map(|img| {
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
        paint_mapped_image_at(
            painter,
            xf,
            id,
            Rect::from_min_max(Pos2::ZERO, pos2(1.0, 1.0)),
            [0.0, 0.0],
            [doc.size.width as f32, doc.size.height as f32],
            Color32::WHITE,
        );
    }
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
    let text = if app.ui.timeline.anim_fx_ui.pin_brush_mode_pin {
        tl!("ANIM FX PIN BRUSH (Pin | Alt: Move | Esc: Done)")
    } else {
        tl!("ANIM FX PIN BRUSH (Move | Alt: Pin | Esc: Done)")
    };
    let galley = painter.layout_no_wrap(text.to_owned(), FontId::proportional(11.0), t.text);
    let pill_size = galley.size() + vec2(18.0, 10.0);
    let pill = Rect::from_center_size(pos2(rect.center().x, rect.top() + 18.0), pill_size);
    let border_col = if app.ui.timeline.anim_fx_ui.pin_brush_mode_pin {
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

/// Paints live Pin Brush stroke feedback, top-center status pill, and Light Rays / Water canvas gizmos.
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
    if let Some((_, _, fx, doc_size)) = anim_fx_gizmos_visible(app) {
        paint_water_horizon_gizmo(app, painter, xf, &fx, doc_size, t);
        paint_light_rays_gizmo(app, painter, xf, &fx, doc_size, t);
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
    let (_, _, fx, doc_size) = anim_fx_gizmos_visible(app)?;
    match app.ui.timeline.anim_fx_gizmo_drag {
        Some(AnimFxGizmoDrag::LightRaysOrigin { .. }) => return Some(CursorIcon::Grabbing),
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
        apply_gizmo_drag_preview(&mut app, lr_drag, &base_fx, &xf, xf.to_screen(80.0, 30.0), [100, 100]);
        let prev_lr = app.ui.timeline.anim_fx_live_preview.as_ref().expect("light rays live preview");
        assert!((prev_lr.fx.light_rays.source_x - 0.8).abs() < 1e-3);
        assert!((prev_lr.fx.light_rays.source_y - 0.3).abs() < 1e-3);

        // Simulate Water horizon drag -> updates live preview without touching Document or Undo.
        let wa_drag = AnimFxGizmoDrag::WaterHorizon { doc_id, layer_id: layer_id.0, start_y: 0.6 };
        app.ui.timeline.anim_fx_gizmo_drag = Some(wa_drag);
        apply_gizmo_drag_preview(&mut app, wa_drag, &base_fx, &xf, xf.to_screen(50.0, 75.0), [100, 100]);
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
        let big_img = build_mask_overlay_image(&mask, 4096, 2048).expect("build downsampled overlay");
        assert_eq!(big_img.size[0], MAX_MASK_SIDE);
        assert_eq!(big_img.size[1], MAX_MASK_SIDE / 2);

        // Verify rubylith alpha mapping: pinned (0.0) -> alpha 140, unpinned (1.0) -> alpha 0.
        let img = build_mask_overlay_image(&mask, 64, 64).expect("build 64x64 overlay");
        let pinned_px = img.pixels[4 * 64 + 4];
        let unpinned_px = img.pixels[48 * 64 + 48];
        assert_eq!(pinned_px.a(), 140, "pinned weight 0.0 must map to translucent red alpha 140");
        assert_eq!(unpinned_px.a(), 0, "unpinned weight 1.0 must map to 0 alpha");

        // Verify cache lookup reuses the same TextureId for an unchanged fingerprint.
        let ctx = egui::Context::default();
        let fp = crate::surface_fingerprint(&mask.surface);
        let key = MaskOverlayKey { doc_id: 1, layer_id: 2, surface_fp: fp, invert: false, width: 64, height: 64 };
        let handle = ctx.load_texture("test-anim-fx-mask", img, egui::TextureOptions::LINEAR);
        let expected_id = handle.id();
        let mut cache = MaskOverlayCache::default();
        let inserted = cache.insert(key, Some(handle));
        assert_eq!(inserted, Some(expected_id));
        assert_eq!(cache.lookup(&key), Some(Some(expected_id)));
    }
}
