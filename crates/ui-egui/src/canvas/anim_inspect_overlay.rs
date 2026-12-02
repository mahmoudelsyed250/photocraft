//! Canvas Stage 3A overlays & interaction:
//! - Silhouette & Black-Light Gap Inspector post-composite cache (`paint_inspector_overlay`).
//! - Interactive Spacing Arc (P0-Ctrl-P1 Bezier ruler with eased steps), Arc Tracker Pins,
//!   and Animator Coloring Suite canvas gestures (`handle_anim_tools_input` + `paint_motion_guides`).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use egui::{Color32, CursorIcon, PointerButton, Pos2, Rect, Stroke, pos2, vec2};
use photocraft_algo::anim_fill::{GapBridge, MAX_FILL_PIXELS, SmartFillOptions, detect_endpoint_bridges};
use photocraft_doc::{Document, Layer, LayerId};
use photocraft_geom::Rect as DRect;
use serde_json::json;

use super::paint::paint_mapped_image_at;
use super::view_xform::ViewXform;
use crate::PhotocraftApp;
use crate::panels::timeline_anim_tools::{AnimColorMode, CanvasInspectorMode, EncloseSubMode, FillLineSource, SpacingArcState};
use crate::theme::Tokens;

const MAX_INSPECT_SIDE: usize = 1024;
const MAX_INSPECT_CACHE: usize = 8;
const MAX_GAP_PREVIEW_CACHE: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct InspectCacheKey {
    doc_id: u64,
    mode: u8,
    frame: usize,
    layer_fingerprint: u64,
}

enum CachedInspect {
    Empty,
    Ready { bounds: DRect, texture: egui::TextureHandle },
}

struct InspectEntry {
    stamp: u64,
    payload: CachedInspect,
}

#[derive(Default)]
struct InspectorCache {
    clock: u64,
    entries: HashMap<InspectCacheKey, InspectEntry>,
}

impl InspectorCache {
    fn lookup(&mut self, key: &InspectCacheKey) -> Option<Option<(DRect, egui::TextureId)>> {
        self.clock = self.clock.saturating_add(1);
        let stamp = self.clock;
        let entry = self.entries.get_mut(key)?;
        entry.stamp = stamp;
        Some(match &entry.payload {
            CachedInspect::Empty => None,
            CachedInspect::Ready { bounds, texture } => Some((*bounds, texture.id())),
        })
    }

    fn insert(&mut self, key: InspectCacheKey, payload: CachedInspect) -> Option<(DRect, egui::TextureId)> {
        while self.entries.len() >= MAX_INSPECT_CACHE {
            let victim = self.entries.iter().min_by_key(|(_, e)| e.stamp).map(|(k, _)| *k)?;
            self.entries.remove(&victim);
        }
        self.clock = self.clock.saturating_add(1);
        let out = match &payload {
            CachedInspect::Empty => None,
            CachedInspect::Ready { bounds, texture } => Some((*bounds, texture.id())),
        };
        self.entries.insert(key, InspectEntry { stamp: self.clock, payload });
        out
    }
}

fn inspect_cache(ctx: &egui::Context) -> Arc<Mutex<InspectorCache>> {
    let id = egui::Id::unique("photocraft-anim-inspector-cache");
    ctx.data_mut(|d| Arc::clone(d.get_temp_mut_or_default::<Arc<Mutex<InspectorCache>>>(id)))
}

fn layer_surface_at(layer: &Layer, frame: usize) -> Option<&photocraft_raster::Surface> {
    if let Some(v) = &layer.video {
        let at = frame.min(v.len().saturating_sub(1));
        return v.frame(at);
    }
    layer.surface()
}

fn active_doc_frame(doc: &Document) -> usize {
    doc.timeline.as_ref().map_or(0, |tl| tl.current.min(tl.duration.saturating_sub(1)))
}

fn resolve_lineart_layer_id(doc: &Document, active_id: Option<LayerId>, override_id: Option<u64>) -> Option<LayerId> {
    if let Some(id) = override_id
        && doc.layer(LayerId(id)).is_some()
    {
        return Some(LayerId(id));
    }
    let order = doc.walk();
    let active_pos = active_id.and_then(|aid| order.iter().position(|(_, _, l)| l.id == aid));
    for (idx, (_, _, layer)) in order.iter().enumerate() {
        if !layer.visible || layer.is_group() || Some(layer.id) == active_id {
            continue;
        }
        if active_pos.is_none_or(|p| idx > p) {
            return Some(layer.id);
        }
    }
    order
        .into_iter()
        .rev()
        .find(|(_, _, l)| Some(l.id) != active_id && l.visible && !l.is_group())
        .map(|(_, _, l)| l.id)
}

fn inspect_fingerprint(doc: &Document, mode: CanvasInspectorMode, frame: usize, active_id: Option<LayerId>, line_id: Option<LayerId>) -> u64 {
    let mut h: u64 = 0x9e37_79b9_7f4a_7c15 ^ (mode as u64);
    for (_, _, l) in doc.walk() {
        if !l.visible || l.is_group() {
            continue;
        }
        if mode == CanvasInspectorMode::BlackLight && Some(l.id) != active_id && Some(l.id) != line_id {
            continue;
        }
        let fp = layer_surface_at(l, frame).map_or(0, crate::surface_fingerprint);
        h = h.rotate_left(7) ^ l.id.0.wrapping_mul(0x517c_c1b7_2722_0a95) ^ fp;
    }
    h
}

fn build_silhouette_image(doc: &Document, frame: usize, bounds: DRect) -> Option<egui::ColorImage> {
    let w = bounds.width();
    let h = bounds.height();
    if w == 0 || h == 0 {
        return None;
    }
    let max_dim = w.max(h) as f32;
    let (tw, th) = if max_dim > MAX_INSPECT_SIDE as f32 {
        let s = MAX_INSPECT_SIDE as f32 / max_dim;
        (((w as f32 * s).round() as usize).clamp(1, MAX_INSPECT_SIDE), ((h as f32 * s).round() as usize).clamp(1, MAX_INSPECT_SIDE))
    } else {
        (w as usize, h as usize)
    };
    let mut surfaces: Vec<(&photocraft_raster::Surface, usize, bool)> = Vec::new();
    for (_, _, l) in doc.walk() {
        if !l.visible || l.is_group() || l.opacity <= 0.01 {
            continue;
        }
        if let Some(s) = layer_surface_at(l, frame) {
            let fmt = s.format();
            if fmt.channels() > 0 {
                surfaces.push((s, fmt.channels(), fmt.alpha));
            }
        }
    }
    let sx_scale = w as f32 / tw as f32;
    let sy_scale = h as f32 / th as f32;
    let max_x = i32::try_from(w - 1).unwrap_or(i32::MAX);
    let max_y = i32::try_from(h - 1).unwrap_or(i32::MAX);
    let mut pixels = Vec::with_capacity(tw.saturating_mul(th));
    let mut sample = [0.0f32; 8];
    let bg = Color32::from_rgba_unmultiplied(238, 240, 244, 210);
    let fg = Color32::from_rgba_unmultiplied(18, 20, 26, 250);
    for ty in 0..th {
        let dy = (((ty as f32 + 0.5) * sy_scale).floor() as i32).clamp(0, max_y);
        let y = bounds.y0.saturating_add(dy);
        for tx in 0..tw {
            let dx = (((tx as f32 + 0.5) * sx_scale).floor() as i32).clamp(0, max_x);
            let x = bounds.x0.saturating_add(dx);
            let mut hit = false;
            for &(s, ch, has_alpha) in &surfaces {
                let slice = &mut sample[..ch.min(8)];
                s.read_pixel(x, y, slice);
                let a = if has_alpha { slice.last().copied().unwrap_or(0.0) } else { 1.0 };
                if a >= 0.2 {
                    hit = true;
                    break;
                }
            }
            pixels.push(if hit { fg } else { bg });
        }
    }
    Some(egui::ColorImage::new([tw, th], pixels))
}

fn build_black_light_image(doc: &Document, frame: usize, active_id: Option<LayerId>, line_id: Option<LayerId>, bounds: DRect) -> Option<egui::ColorImage> {
    let w = bounds.width() as usize;
    let h = bounds.height() as usize;
    if w == 0 || h == 0 || (w as u64).saturating_mul(h as u64) > 2_097_152 {
        // Keep real-time inspection snappy; downsampled or capped cleanly to 2 MP.
        return build_black_light_downsampled(doc, frame, active_id, line_id, bounds);
    }
    let line_surface = line_id.and_then(|id| doc.layer(id)).and_then(|l| layer_surface_at(l, frame))?;
    let color_surface = active_id.and_then(|id| doc.layer(id)).and_then(|l| layer_surface_at(l, frame));
    let gaps = photocraft_algo::anim_fill::detect_unfilled_gaps(color_surface, line_surface, bounds);
    if gaps.len() != w * h {
        return None;
    }
    let pixels: Vec<Color32> = gaps
        .into_iter()
        .map(|is_gap| {
            if is_gap {
                Color32::from_rgba_unmultiplied(0, 238, 255, 225)
            } else {
                Color32::from_rgba_unmultiplied(8, 10, 18, 195)
            }
        })
        .collect();
    Some(egui::ColorImage::new([w, h], pixels))
}

fn build_black_light_downsampled(doc: &Document, frame: usize, active_id: Option<LayerId>, line_id: Option<LayerId>, bounds: DRect) -> Option<egui::ColorImage> {
    let w = bounds.width();
    let h = bounds.height();
    if w == 0 || h == 0 {
        return None;
    }
    let line_surface = line_id.and_then(|id| doc.layer(id)).and_then(|l| layer_surface_at(l, frame))?;
    let color_surface = active_id.and_then(|id| doc.layer(id)).and_then(|l| layer_surface_at(l, frame));
    let max_dim = w.max(h) as f32;
    let s = (MAX_INSPECT_SIDE as f32 / max_dim).min(1.0);
    let tw = ((w as f32 * s).round() as usize).clamp(1, MAX_INSPECT_SIDE);
    let th = ((h as f32 * s).round() as usize).clamp(1, MAX_INSPECT_SIDE);
    let mut pixels = Vec::with_capacity(tw * th);
    let mut ls_buf = [0.0f32; 8];
    let mut cs_buf = [0.0f32; 8];
    let lch = line_surface.channels().clamp(1, 8);
    let cch = color_surface.map_or(0, |c| c.channels().clamp(1, 8));
    for ty in 0..th {
        let y = bounds.y0.saturating_add(((ty as f32 + 0.5) * h as f32 / th as f32) as i32);
        for tx in 0..tw {
            let x = bounds.x0.saturating_add(((tx as f32 + 0.5) * w as f32 / tw as f32) as i32);
            line_surface.read_pixel(x, y, &mut ls_buf[..lch]);
            let la = ls_buf[lch - 1];
            let ca = if let Some(cs) = color_surface {
                cs.read_pixel(x, y, &mut cs_buf[..cch]);
                cs_buf[cch - 1]
            } else {
                0.0
            };
            let col = if la < 0.15 && ca < 0.15 {
                Color32::from_rgba_unmultiplied(0, 225, 255, 85)
            } else {
                Color32::from_rgba_unmultiplied(8, 10, 18, 200)
            };
            pixels.push(col);
        }
    }
    Some(egui::ColorImage::new([tw, th], pixels))
}

/// Paints Silhouette or Black-Light Gap Inspector right above the canvas composite.
pub(crate) fn paint_inspector_overlay(
    app: &PhotocraftApp,
    ctx: &egui::Context,
    painter: &egui::Painter,
    xf: &ViewXform,
    doc: &Document,
    _shown_area: DRect,
) {
    let mode = app.ui.timeline.guides.inspector;
    if mode == CanvasInspectorMode::Off {
        return;
    }
    let bounds = doc.bounds();
    if bounds.is_empty() {
        return;
    }
    let frame = active_doc_frame(doc);
    let active_id = app.session.active().and_then(|st| st.active_layer);
    let line_id = resolve_lineart_layer_id(doc, active_id, app.ui.timeline.anim_color.line_layer_id);
    let fp = inspect_fingerprint(doc, mode, frame, active_id, line_id);
    let key = InspectCacheKey {
        doc_id: doc.id.0,
        mode: match mode {
            CanvasInspectorMode::Off => 0,
            CanvasInspectorMode::Silhouette => 1,
            CanvasInspectorMode::BlackLight => 2,
        },
        frame,
        layer_fingerprint: fp,
    };

    let cache = inspect_cache(ctx);
    let hit = cache.lock().unwrap_or_else(PoisonError::into_inner).lookup(&key);
    let tex = match hit {
        Some(v) => v,
        None => {
            let img = match mode {
                CanvasInspectorMode::Off => None,
                CanvasInspectorMode::Silhouette => build_silhouette_image(doc, frame, bounds),
                CanvasInspectorMode::BlackLight => build_black_light_image(doc, frame, active_id, line_id, bounds),
            };
            let payload = match img {
                Some(color_img) => {
                    let handle = ctx.load_texture(format!("anim-inspect-{}-{:x}", doc.id.0, fp), color_img, egui::TextureOptions::NEAREST);
                    CachedInspect::Ready { bounds, texture: handle }
                }
                None => CachedInspect::Empty,
            };
            cache.lock().unwrap_or_else(PoisonError::into_inner).insert(key, payload)
        }
    };

    if let Some((area, tex_id)) = tex {
        paint_mapped_image_at(
            painter,
            xf,
            tex_id,
            Rect::from_min_max(Pos2::ZERO, pos2(1.0, 1.0)),
            [area.x0 as f32, area.y0 as f32],
            [area.width() as f32, area.height() as f32],
            Color32::WHITE,
        );
    }
}

fn arc_points(arc: &SpacingArcState, doc: &Document) -> ([f32; 2], [f32; 2], [f32; 2]) {
    if arc.pts_initialized {
        return (arc.p0, arc.ctrl, arc.p1);
    }
    let cx = doc.size.width as f32 * 0.5;
    let cy = doc.size.height as f32 * 0.5;
    let span = (doc.size.width.min(doc.size.height) as f32 * 0.22).max(24.0);
    ([cx - span, cy + span * 0.3], [cx, cy - span * 0.9], [cx + span, cy + span * 0.3])
}

fn ensure_arc_points(arc: &mut SpacingArcState, doc: &Document) {
    if !arc.pts_initialized {
        let (p0, ctrl, p1) = arc_points(arc, doc);
        arc.p0 = p0;
        arc.ctrl = ctrl;
        arc.p1 = p1;
        arc.pts_initialized = true;
    }
}

fn ease_progress(t: f32, ease_in: bool, ease_out: bool) -> f32 {
    match (ease_in, ease_out) {
        (true, true) => 0.5 * (1.0 - (t * std::f32::consts::PI).cos()),
        (true, false) => t * t,
        (false, true) => 1.0 - (1.0 - t) * (1.0 - t),
        (false, false) => t,
    }
}

fn eval_quad_bezier(p0: [f32; 2], c: [f32; 2], p1: [f32; 2], t: f32) -> [f32; 2] {
    let u = 1.0 - t;
    [
        u * u * p0[0] + 2.0 * u * t * c[0] + t * t * p1[0],
        u * u * p0[1] + 2.0 * u * t * c[1] + t * t * p1[1],
    ]
}

fn active_doc_size_or_none(app: &PhotocraftApp) -> Option<(f32, f32, usize)> {
    let st = app.session.active()?;
    let frame = st.doc.timeline.as_ref().map_or(0, |tl| tl.current.min(tl.duration.saturating_sub(1)));
    Some((st.doc.size.width as f32, st.doc.size.height as f32, frame))
}

fn handle_arc_drag(app: &mut PhotocraftApp, ctx: &egui::Context, response: &egui::Response, xf: &ViewXform) -> bool {
    if !app.ui.timeline.guides.arc.enabled {
        app.ui.timeline.guides.arc.drag_handle = None;
        return false;
    }
    if let Some(st) = app.session.active() {
        ensure_arc_points(&mut app.ui.timeline.guides.arc, &st.doc);
    }
    let ptr = response.interact_pointer_pos().or_else(|| ctx.input(|i| i.pointer.hover_pos()));
    let arc = &mut app.ui.timeline.guides.arc;
    if let Some(h_idx) = arc.drag_handle {
        if response.dragged_by(PointerButton::Primary)
            && let Some(pos) = ptr
        {
            let d = xf.to_doc(pos);
            let p = [d[0] as f32, d[1] as f32];
            match h_idx {
                0 => arc.p0 = p,
                1 => arc.ctrl = p,
                _ => arc.p1 = p,
            }
            ctx.set_cursor_icon(CursorIcon::Grabbing);
            return true;
        }
        arc.drag_handle = None;
        return response.drag_stopped();
    }

    if let Some(pos) = ptr {
        let handles = [arc.p0, arc.ctrl, arc.p1];
        for (i, &hp) in handles.iter().enumerate() {
            let sp = xf.to_screen(hp[0], hp[1]);
            if sp.distance(pos) <= 10.0 {
                ctx.set_cursor_icon(CursorIcon::Grab);
                if response.drag_started_by(PointerButton::Primary) {
                    arc.drag_handle = Some(i as u8);
                    return true;
                }
            }
        }
    }
    false
}

fn handle_smart_bucket_input(app: &mut PhotocraftApp, response: &egui::Response, xf: &ViewXform, frame: usize) -> bool {
    let hover = if response.hovered() {
        response.hover_pos().map(|p| {
            let d = xf.to_doc(p);
            [d[0] as f32, d[1] as f32]
        })
    } else {
        None
    };
    app.ui.timeline.anim_color.hover_doc_pos = hover;

    if response.clicked_by(PointerButton::Primary)
        && let Some(pos) = response.interact_pointer_pos()
    {
        let ac = &app.ui.timeline.anim_color;
        let d = xf.to_doc(pos);
        let mut params = json!({
            "x": d[0].round() as i32,
            "y": d[1].round() as i32,
            "gapRadius": ac.gap_radius,
            "areaScale": ac.area_scale,
            "lineSource": ac.line_source.as_param(),
            "frame": frame
        });
        if ac.line_source == FillLineSource::RefLayer
            && let Some(lid) = ac.line_layer_id
        {
            params["lineLayer"] = json!(lid);
        }
        let _ = app.run("animation.fill.smart", params);
        return true;
    }
    false
}

fn handle_enclose_input(app: &mut PhotocraftApp, ctx: &egui::Context, response: &egui::Response, xf: &ViewXform, frame: usize) -> bool {
    app.ui.timeline.anim_color.hover_doc_pos = None;
    let enclose_mode = app.ui.timeline.anim_color.enclose_mode;
    let erasing = enclose_mode == EncloseSubMode::FreehandErase
        || (enclose_mode == EncloseSubMode::FreehandFill && ctx.input(|i| i.modifiers.alt));

    if response.dragged_by(PointerButton::Primary)
        && let Some(pos) = response.interact_pointer_pos()
    {
        let pt = xf.to_doc(pos);
        app.ui.timeline.anim_color.lasso_erasing = erasing;
        let pts = &mut app.ui.timeline.anim_color.lasso_pts;
        if pts.last().is_none_or(|p| (p[0] - pt[0]).hypot(p[1] - pt[1]) >= 2.0) && pts.len() < 8192 {
            pts.push(pt);
        }
        return true;
    }
    if response.drag_stopped() && !app.ui.timeline.anim_color.lasso_pts.is_empty() {
        let pts = std::mem::take(&mut app.ui.timeline.anim_color.lasso_pts);
        let was_erasing = std::mem::take(&mut app.ui.timeline.anim_color.lasso_erasing);
        if pts.len() >= 3 {
            let ac = &app.ui.timeline.anim_color;
            let mode_str = if was_erasing {
                "freehandErase"
            } else {
                match enclose_mode {
                    EncloseSubMode::FreehandFill => "freehandFill",
                    EncloseSubMode::FreehandErase => "freehandErase",
                    EncloseSubMode::EncloseLineart => "lineart",
                }
            };
            let active_id = app.session.active().and_then(|st| st.active_layer);
            let selected_frames: Vec<usize> = app.ui.timeline.selection.active_layer_frames(active_id).into_iter().collect();
            let mut params = json!({
                "points": pts,
                "mode": mode_str,
                "gapRadius": ac.gap_radius,
                "areaScale": ac.area_scale,
                "fillTinyGaps": ac.fill_tiny_gaps,
                "lineSource": ac.line_source.as_param(),
                "frame": frame
            });
            if selected_frames.len() > 1 {
                params["frames"] = json!(selected_frames);
            }
            if ac.line_source == FillLineSource::RefLayer
                && let Some(lid) = ac.line_layer_id
            {
                params["lineLayer"] = json!(lid);
            }
            let _ = app.run("animation.fill.enclose", params);
        }
        return true;
    }
    false
}

fn handle_range_fill_input(app: &mut PhotocraftApp, response: &egui::Response, xf: &ViewXform, frame: usize) -> bool {
    app.ui.timeline.anim_color.hover_doc_pos = None;
    if response.clicked_by(PointerButton::Primary)
        && let Some(pos) = response.interact_pointer_pos()
    {
        let pt = xf.to_doc(pos);
        if app.ui.timeline.anim_color.range_start.is_none() || app.ui.timeline.anim_color.range_end.is_some() {
            app.ui.timeline.anim_color.range_start = Some((frame, pt));
            app.ui.timeline.anim_color.range_end = None;
        } else {
            app.ui.timeline.anim_color.range_end = Some((frame, pt));
        }
        return true;
    }
    false
}

fn handle_color_suite_input(app: &mut PhotocraftApp, ctx: &egui::Context, response: &egui::Response, xf: &ViewXform) -> bool {
    let mode = app.ui.timeline.anim_color.mode;
    if mode == AnimColorMode::Off {
        app.ui.timeline.anim_color.lasso_pts.clear();
        app.ui.timeline.anim_color.lasso_erasing = false;
        app.ui.timeline.anim_color.hover_doc_pos = None;
        return false;
    }
    let Some((_, _, frame)) = active_doc_size_or_none(app) else {
        return false;
    };
    if response.hovered() {
        ctx.set_cursor_icon(CursorIcon::Crosshair);
    }
    match mode {
        AnimColorMode::Off => false,
        AnimColorMode::SmartBucket => handle_smart_bucket_input(app, response, xf, frame),
        AnimColorMode::EncloseFill => handle_enclose_input(app, ctx, response, xf, frame),
        AnimColorMode::RangeFill => handle_range_fill_input(app, response, xf, frame),
    }
}

/// Captures primary canvas input for Spacing Arc handle drags, Arc Tracker Pins, and Animator Coloring Suite.
pub(crate) fn handle_anim_tools_input(app: &mut PhotocraftApp, ctx: &egui::Context, response: &egui::Response, xf: &ViewXform) -> bool {
    if handle_arc_drag(app, ctx, response, xf) {
        return true;
    }
    if handle_color_suite_input(app, ctx, response, xf) {
        return true;
    }
    if app.ui.timeline.guides.track_pins_enabled
        && response.clicked_by(PointerButton::Primary)
        && let Some(pos) = response.interact_pointer_pos()
        && let Some((_, _, frame)) = active_doc_size_or_none(app)
    {
        let d = xf.to_doc(pos);
        crate::panels::timeline_anim_tools::upsert_arc_pin(&mut app.ui.timeline.guides.track_pins, frame, [d[0] as f32, d[1] as f32]);
        return true;
    }
    false
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct GapPreviewKey {
    doc_id: u64,
    frame: usize,
    source_mode: u8,
    ref_layer: u64,
    active_layer: u64,
    gap_radius: u8,
    fingerprint: u64,
}

#[derive(Default)]
struct GapPreviewCache {
    clock: u64,
    entries: HashMap<GapPreviewKey, (u64, Vec<GapBridge>)>,
}

impl GapPreviewCache {
    fn get_or_compute(&mut self, key: GapPreviewKey, compute: impl FnOnce() -> Vec<GapBridge>) -> Vec<GapBridge> {
        self.clock = self.clock.saturating_add(1);
        let stamp = self.clock;
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.0 = stamp;
            return entry.1.clone();
        }
        let bridges = compute();
        while self.entries.len() >= MAX_GAP_PREVIEW_CACHE {
            let Some(victim) = self.entries.iter().min_by_key(|(_, (s, _))| *s).map(|(k, _)| *k) else { break };
            self.entries.remove(&victim);
        }
        self.entries.insert(key, (stamp, bridges.clone()));
        bridges
    }
}

fn gap_preview_cache(ctx: &egui::Context) -> Arc<Mutex<GapPreviewCache>> {
    let id = egui::Id::unique("photocraft-gap-preview-cache");
    ctx.data_mut(|d| Arc::clone(d.get_temp_mut_or_default::<Arc<Mutex<GapPreviewCache>>>(id)))
}

fn resolve_gap_preview_surfaces(
    doc: &Document,
    frame: usize,
    source: FillLineSource,
    active_id: Option<LayerId>,
    ref_id: Option<u64>,
) -> Vec<&photocraft_raster::Surface> {
    match source {
        FillLineSource::CurrentLayer => active_id
            .and_then(|id| doc.layer(id))
            .and_then(|l| layer_surface_at(l, frame))
            .into_iter()
            .collect(),
        FillLineSource::AllVisible => doc
            .walk()
            .into_iter()
            .filter(|(_, _, l)| l.visible && !l.is_group())
            .filter_map(|(_, _, l)| layer_surface_at(l, frame))
            .collect(),
        FillLineSource::RefLayer => ref_id
            .map(LayerId)
            .and_then(|id| doc.layer(id))
            .and_then(|l| layer_surface_at(l, frame))
            .into_iter()
            .collect(),
    }
}

fn paint_gap_preview_overlay(app: &PhotocraftApp, painter: &egui::Painter, xf: &ViewXform, doc: &Document, t: &Tokens) {
    let ac = &app.ui.timeline.anim_color;
    if ac.mode != AnimColorMode::SmartBucket || !ac.gap_preview || ac.gap_radius == 0 || ac.hover_doc_pos.is_none() {
        return;
    }
    let bounds = doc.bounds();
    if bounds.is_empty() || u64::from(bounds.width()).saturating_mul(u64::from(bounds.height())) > MAX_FILL_PIXELS {
        return;
    }
    let frame = active_doc_frame(doc);
    let active_id = app.session.active().and_then(|st| st.active_layer);
    let surfaces = resolve_gap_preview_surfaces(doc, frame, ac.line_source, active_id, ac.line_layer_id);
    if surfaces.is_empty() {
        return;
    }
    let mut fp = 0x9e37_79b9_7f4a_7c15u64;
    for &s in &surfaces {
        fp = fp.rotate_left(7) ^ crate::surface_fingerprint(s);
    }
    let key = GapPreviewKey {
        doc_id: doc.id.0,
        frame,
        source_mode: ac.line_source.as_u8(),
        ref_layer: ac.line_layer_id.unwrap_or(0),
        active_layer: active_id.map_or(0, |id| id.0),
        gap_radius: ac.gap_radius,
        fingerprint: fp,
    };
    let cache = gap_preview_cache(painter.ctx());
    let bridges = cache.lock().unwrap_or_else(PoisonError::into_inner).get_or_compute(key, || {
        let opts = SmartFillOptions { gap_radius: u32::from(ac.gap_radius), ..Default::default() };
        detect_endpoint_bridges(&surfaces, bounds, opts)
    });
    for b in bridges {
        let p0 = xf.to_screen(b.a[0] as f32 + 0.5, b.a[1] as f32 + 0.5);
        let p1 = xf.to_screen(b.b[0] as f32 + 0.5, b.b[1] as f32 + 0.5);
        painter.line_segment([p0, p1], Stroke::new(2.0, t.warning));
        painter.circle_filled(p0, 2.5, t.warning);
        painter.circle_filled(p1, 2.5, t.warning);
    }
}

/// Paints interactive Spacing Arc ruler, Arc Tracker Pins, and Coloring Suite live guides over canvas.
pub(crate) fn paint_motion_guides(app: &PhotocraftApp, painter: &egui::Painter, xf: &ViewXform, doc: &Document, t: &Tokens) {
    paint_gap_preview_overlay(app, painter, xf, doc, t);
    if app.ui.timeline.guides.arc.enabled {
        let arc = &app.ui.timeline.guides.arc;
        let (p0, ctrl, p1) = arc_points(arc, doc);
        let samples = 36usize;
        let mut pts = Vec::with_capacity(samples + 1);
        for i in 0..=samples {
            let p = eval_quad_bezier(p0, ctrl, p1, i as f32 / samples as f32);
            pts.push(xf.to_screen(p[0], p[1]));
        }
        painter.add(egui::Shape::line(pts, Stroke::new(1.5, t.accent)));

        let steps = arc.steps.clamp(2, 24) as usize;
        for i in 0..=steps {
            let raw = i as f32 / steps as f32;
            let eased = ease_progress(raw, arc.ease_in, arc.ease_out);
            let p = eval_quad_bezier(p0, ctrl, p1, eased);
            let sp = xf.to_screen(p[0], p[1]);
            painter.circle_filled(sp, 3.0, t.accent_text);
        }
        for (i, hp) in [p0, ctrl, p1].iter().enumerate() {
            let sp = xf.to_screen(hp[0], hp[1]);
            let fill = if i == 1 { t.warning } else { t.accent };
            painter.circle_filled(sp, 5.5, fill);
            painter.circle_stroke(sp, 5.5, Stroke::new(1.2, t.card));
        }
    }

    if !app.ui.timeline.guides.track_pins.is_empty() {
        let cur = active_doc_frame(doc);
        let screen_pts: Vec<(usize, Pos2)> = app.ui.timeline.guides.track_pins.iter().map(|p| (p.frame, xf.to_screen(p.pos[0], p.pos[1]))).collect();
        let line: Vec<Pos2> = screen_pts.iter().map(|(_, p)| *p).collect();
        if line.len() >= 2 {
            painter.add(egui::Shape::line(line, Stroke::new(1.5, t.accent_text)));
        }
        for (f, sp) in screen_pts {
            let r = if f == cur { 5.5 } else { 3.5 };
            let col = if f == cur { t.warning } else { t.accent };
            painter.circle_filled(sp, r, col);
            painter.text(sp + vec2(6.0, -6.0), egui::Align2::LEFT_BOTTOM, format!("{}", f + 1), egui::FontId::monospace(9.5), t.text);
        }
    }

    if !app.ui.timeline.anim_color.lasso_pts.is_empty() {
        let mut pts: Vec<Pos2> = app.ui.timeline.anim_color.lasso_pts.iter().map(|p| xf.to_screen(p[0] as f32, p[1] as f32)).collect();
        if let Some(&first) = pts.first() {
            pts.push(first);
        }
        let lasso_col = if app.ui.timeline.anim_color.lasso_erasing { t.danger } else { t.accent };
        painter.add(egui::Shape::line(pts, Stroke::new(1.5, lasso_col)));
    }
    if let Some((f0, p0)) = app.ui.timeline.anim_color.range_start {
        let sp = xf.to_screen(p0[0] as f32, p0[1] as f32);
        painter.circle_stroke(sp, 7.0, Stroke::new(1.8, t.accent));
        painter.text(sp + vec2(8.0, -4.0), egui::Align2::LEFT_BOTTOM, format!("A:{}", f0 + 1), egui::FontId::monospace(10.0), t.accent_text);
    }
    if let Some((f1, p1)) = app.ui.timeline.anim_color.range_end {
        let sp = xf.to_screen(p1[0] as f32, p1[1] as f32);
        painter.circle_stroke(sp, 7.0, Stroke::new(1.8, t.warning));
        painter.text(sp + vec2(8.0, -4.0), egui::Align2::LEFT_BOTTOM, format!("B:{}", f1 + 1), egui::FontId::monospace(10.0), t.warning);
    }
}
