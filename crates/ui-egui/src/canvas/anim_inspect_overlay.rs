//! Canvas Stage 3A overlays & interaction:
//! - Silhouette & Black-Light Gap Inspector post-composite cache (`paint_inspector_overlay`).
//! - Interactive Spacing Arc (P0-Ctrl-P1 Bezier ruler with eased steps), Arc Tracker Pins,
//!   and Animator Coloring Suite canvas gestures (`handle_anim_tools_input` + `paint_motion_guides`).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, Mutex, PoisonError};

use egui::{Color32, CursorIcon, PointerButton, Pos2, Rect, Stroke, pos2, vec2};
use photocraft_algo::anim_fill::{
    GapBridge, MAX_FILL_PIXELS, RegionSignature, SmartFillOptions, combined_line_barrier, detect_endpoint_bridges,
    detect_unfilled_gaps_grid, detect_unfilled_gaps_with_threshold, extract_region_signature, is_paper_pixel, match_region_in_barrier_opts,
    pixel_luma, same_color_barrier, smart_bucket_masks_with_barrier,
};
use photocraft_doc::{CelId, Document, Layer, LayerId, VideoData};
use photocraft_geom::Rect as DRect;
use serde_json::json;

use super::paint::paint_mapped_image_at;
use super::view_xform::ViewXform;
use crate::PhotocraftApp;
use crate::panels::timeline_anim_tools::{
    AnimColorMode, AnimColorUiState, AutoNextStepMode, CanvasInspectorMode, EncloseShapeTool, EncloseSubMode, FillLineSource, RangeFillPreview,
    RangePreviewEntry, SpacingArcState, sync_range_endpoints,
};
use crate::theme::Tokens;

const MAX_INSPECT_SIDE: usize = 1024;
const MAX_INSPECT_CACHE: usize = 8;
const MAX_GAP_PREVIEW_CACHE: usize = 4;
const ARC_HANDLE_HIT_RADIUS: f32 = 14.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct InspectCacheKey {
    doc_id: u64,
    mode: u8,
    sensitivity: u8,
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

fn layer_surface_at<'a>(
    doc: &Document,
    layer: &'a Layer,
    frame: usize,
    blocking_linked: bool,
) -> Option<std::borrow::Cow<'a, photocraft_raster::Surface>> {
    if let Some(v) = &layer.video {
        if v.is_empty() {
            return None;
        }
        let at = frame.min(v.len().saturating_sub(1));
        let is_linked = v.linked.is_some()
            && v.cel_at(at).and_then(|cid| v.cel(cid)).is_some_and(|c| c.linked_index.is_some());
        if is_linked {
            let div = if blocking_linked { 1 } else { photocraft_engine::linked_seq_cache::preview_divisor() };
            return photocraft_engine::video_cmds::resolve_video_frame_surface(
                v,
                frame,
                doc.size,
                doc.pixel_format(),
                div,
                blocking_linked,
            )
            .map(std::borrow::Cow::Owned);
        }
        return v.frame(at).map(std::borrow::Cow::Borrowed);
    }
    layer.surface().map(std::borrow::Cow::Borrowed)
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
        if !layer.visible || layer.is_group() || doc.is_background(layer.id) || Some(layer.id) == active_id {
            continue;
        }
        if active_pos.is_none_or(|p| idx > p) {
            return Some(layer.id);
        }
    }
    order
        .into_iter()
        .rev()
        .find(|(_, _, l)| Some(l.id) != active_id && l.visible && !l.is_group() && !doc.is_background(l.id))
        .map(|(_, _, l)| l.id)
}

fn inspect_fingerprint(doc: &Document, mode: CanvasInspectorMode, frame: usize, active_id: Option<LayerId>, line_id: Option<LayerId>) -> u64 {
    let mut h: u64 = 0x9e37_79b9_7f4a_7c15 ^ (mode as u64);
    for (_, _, l) in doc.walk() {
        if !l.visible || l.is_group() || doc.is_background(l.id) {
            continue;
        }
        if mode == CanvasInspectorMode::BlackLight && Some(l.id) != active_id && Some(l.id) != line_id {
            continue;
        }
        let fp = layer_surface_at(doc, l, frame, false).as_deref().map_or(0, crate::surface_fingerprint);
        h = h.rotate_left(7) ^ l.id.0.wrapping_mul(0x517c_c1b7_2722_0a95) ^ fp;
    }
    h
}

fn inspector_thresholds(sensitivity: u8) -> (f32, f32, usize) {
    let t = f32::from(sensitivity.min(100)) / 100.0;
    let alpha_thresh = 0.35 - 0.31 * t;
    let paper_luma_thresh = 0.78 + 0.205 * t;
    let min_gap_px = if sensitivity >= 85 { 1 } else { 2 };
    (alpha_thresh, paper_luma_thresh, min_gap_px)
}

fn build_silhouette_image(doc: &Document, frame: usize, bounds: DRect, sensitivity: u8) -> Option<egui::ColorImage> {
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
    let mut surfaces: Vec<(std::borrow::Cow<'_, photocraft_raster::Surface>, photocraft_doc::PixelFormat, usize)> = Vec::new();
    for (_, _, l) in doc.walk() {
        if !l.visible || l.is_group() || l.opacity <= 0.01 || doc.is_background(l.id) {
            continue;
        }
        if let Some(s) = layer_surface_at(doc, l, frame, false) {
            let fmt = s.format();
            if fmt.channels() > 0 {
                surfaces.push((s, fmt, fmt.channels()));
            }
        }
    }
    let (alpha_thresh, paper_luma_thresh, _) = inspector_thresholds(sensitivity);
    let sx_scale = w as f32 / tw as f32;
    let sy_scale = h as f32 / th as f32;
    let max_x = i32::try_from(w - 1).unwrap_or(i32::MAX);
    let max_y = i32::try_from(h - 1).unwrap_or(i32::MAX);
    let mut pixels = Vec::with_capacity(tw.saturating_mul(th));
    let mut sample = [0.0f32; 8];
    let bg = Color32::from_rgba_unmultiplied(240, 242, 246, 235);
    let fg = Color32::from_rgba_unmultiplied(18, 20, 26, 250);
    for ty in 0..th {
        let dy = (((ty as f32 + 0.5) * sy_scale).floor() as i32).clamp(0, max_y);
        let y = bounds.y0.saturating_add(dy);
        for tx in 0..tw {
            let dx = (((tx as f32 + 0.5) * sx_scale).floor() as i32).clamp(0, max_x);
            let x = bounds.x0.saturating_add(dx);
            let mut hit = false;
            for (s, fmt, ch) in &surfaces {
                let slice = &mut sample[..(*ch).min(8)];
                s.read_pixel(x, y, slice);
                let rgba = photocraft_raster::to_rgba(fmt, slice);
                if !is_paper_pixel(rgba, alpha_thresh, paper_luma_thresh) {
                    hit = true;
                    break;
                }
            }
            pixels.push(if hit { fg } else { bg });
        }
    }
    Some(egui::ColorImage::new([tw, th], pixels))
}

fn resolve_black_light_surfaces(
    doc: &Document,
    frame: usize,
    active_id: Option<LayerId>,
    line_id: Option<LayerId>,
) -> Option<(
    std::borrow::Cow<'_, photocraft_raster::Surface>,
    Option<std::borrow::Cow<'_, photocraft_raster::Surface>>,
)> {
    let active_non_bg = active_id.filter(|&id| !doc.is_background(id));
    let line_non_bg = line_id.filter(|&id| !doc.is_background(id));
    if let Some(ls) = line_non_bg.and_then(|id| doc.layer(id)).and_then(|l| layer_surface_at(doc, l, frame, false)) {
        let cs = active_non_bg
            .filter(|&aid| Some(aid) != line_non_bg)
            .and_then(|id| doc.layer(id))
            .and_then(|l| layer_surface_at(doc, l, frame, false));
        return Some((ls, cs));
    }
    active_non_bg
        .and_then(|id| doc.layer(id))
        .and_then(|l| layer_surface_at(doc, l, frame, false))
        .map(|ls| (ls, None))
}

fn sample_rgba_at(surface: &photocraft_raster::Surface, fmt: &photocraft_doc::PixelFormat, ch: usize, x: i32, y: i32, buf: &mut [f32; 8]) -> [f32; 4] {
    let slice = &mut buf[..ch.min(8)];
    surface.read_pixel(x, y, slice);
    photocraft_raster::to_rgba(fmt, slice)
}

fn color_surface_has_white_paper(
    color_surface: &photocraft_raster::Surface,
    bounds: DRect,
    tw: usize,
    th: usize,
    alpha_thresh: f32,
    paper_luma_thresh: f32,
) -> bool {
    let w = bounds.width();
    let h = bounds.height();
    if tw == 0 || th == 0 || w == 0 || h == 0 {
        return false;
    }
    let fmt = color_surface.format();
    let ch = fmt.channels().clamp(1, 8);
    let mut buf = [0.0f32; 8];
    let mut sampled = 0usize;
    let mut paper_like = 0usize;
    let step_x = (tw / 24).max(1);
    let step_y = (th / 24).max(1);
    for tx in (0..tw).step_by(step_x) {
        let x = bounds.x0.saturating_add(((tx as f32 + 0.5) * w as f32 / tw as f32) as i32);
        for ty in [0, th - 1] {
            let y = bounds.y0.saturating_add(((ty as f32 + 0.5) * h as f32 / th as f32) as i32);
            let p = sample_rgba_at(color_surface, &fmt, ch, x, y, &mut buf);
            sampled += 1;
            if p[3] >= alpha_thresh && pixel_luma(p) > paper_luma_thresh {
                paper_like += 1;
            }
        }
    }
    for ty in (0..th).step_by(step_y) {
        let y = bounds.y0.saturating_add(((ty as f32 + 0.5) * h as f32 / th as f32) as i32);
        for tx in [0, tw - 1] {
            let x = bounds.x0.saturating_add(((tx as f32 + 0.5) * w as f32 / tw as f32) as i32);
            let p = sample_rgba_at(color_surface, &fmt, ch, x, y, &mut buf);
            sampled += 1;
            if p[3] >= alpha_thresh && pixel_luma(p) > paper_luma_thresh {
                paper_like += 1;
            }
        }
    }
    sampled > 0 && paper_like * 2 >= sampled
}

fn build_black_light_image(
    doc: &Document,
    frame: usize,
    active_id: Option<LayerId>,
    line_id: Option<LayerId>,
    bounds: DRect,
    sensitivity: u8,
) -> Option<egui::ColorImage> {
    let w = bounds.width() as usize;
    let h = bounds.height() as usize;
    if w == 0 || h == 0 || (w as u64).saturating_mul(h as u64) > 2_097_152 {
        return build_black_light_downsampled(doc, frame, active_id, line_id, bounds, sensitivity);
    }
    let (line_surface, color_surface) = resolve_black_light_surfaces(doc, frame, active_id, line_id)?;
    let (alpha_thresh, paper_luma_thresh, min_gap_px) = inspector_thresholds(sensitivity);
    let gaps = detect_unfilled_gaps_with_threshold(color_surface.as_deref(), line_surface.as_ref(), bounds, alpha_thresh, paper_luma_thresh, min_gap_px);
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

fn build_black_light_downsampled(
    doc: &Document,
    frame: usize,
    active_id: Option<LayerId>,
    line_id: Option<LayerId>,
    bounds: DRect,
    sensitivity: u8,
) -> Option<egui::ColorImage> {
    let w = bounds.width();
    let h = bounds.height();
    if w == 0 || h == 0 {
        return None;
    }
    let (line_surface, color_surface) = resolve_black_light_surfaces(doc, frame, active_id, line_id)?;
    let (alpha_thresh, paper_luma_thresh, min_gap_px) = inspector_thresholds(sensitivity);
    let max_dim = w.max(h) as f32;
    let s = (MAX_INSPECT_SIDE as f32 / max_dim).min(1.0);
    let tw = ((w as f32 * s).round() as usize).clamp(1, MAX_INSPECT_SIDE);
    let th = ((h as f32 * s).round() as usize).clamp(1, MAX_INSPECT_SIDE);

    let l_fmt = line_surface.format();
    let lch = l_fmt.channels().clamp(1, 8);
    let color_paper = color_surface
        .as_deref()
        .is_some_and(|cs| color_surface_has_white_paper(cs, bounds, tw, th, alpha_thresh, paper_luma_thresh));
    let mut ls_buf = [0.0f32; 8];
    let mut cs_buf = [0.0f32; 8];
    let mut solid = Vec::with_capacity(tw * th);

    for ty in 0..th {
        let y = bounds.y0.saturating_add(((ty as f32 + 0.5) * h as f32 / th as f32) as i32);
        for tx in 0..tw {
            let x = bounds.x0.saturating_add(((tx as f32 + 0.5) * w as f32 / tw as f32) as i32);
            let lp = sample_rgba_at(line_surface.as_ref(), &l_fmt, lch, x, y, &mut ls_buf);
            let mut is_solid = !is_paper_pixel(lp, alpha_thresh, paper_luma_thresh);
            if !is_solid && let Some(cs) = color_surface.as_deref() {
                let c_fmt = cs.format();
                let cch = c_fmt.channels().clamp(1, 8);
                let cp = sample_rgba_at(cs, &c_fmt, cch, x, y, &mut cs_buf);
                is_solid = if color_paper { !is_paper_pixel(cp, alpha_thresh, paper_luma_thresh) } else { cp[3] >= alpha_thresh };
            }
            solid.push(is_solid);
        }
    }
    let gaps = detect_unfilled_gaps_grid(tw, th, &solid, min_gap_px);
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
    let sensitivity = app.ui.timeline.guides.inspector_sensitivity;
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
        sensitivity,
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
                CanvasInspectorMode::Silhouette => build_silhouette_image(doc, frame, bounds, sensitivity),
                CanvasInspectorMode::BlackLight => build_black_light_image(doc, frame, active_id, line_id, bounds, sensitivity),
            };
            let payload = match img {
                Some(color_img) => {
                    let handle = ctx.load_texture(format!("anim-inspect-{}-{:x}-s{}", doc.id.0, fp, sensitivity), color_img, egui::TextureOptions::NEAREST);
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

fn nearest_arc_handle(arc: &SpacingArcState, xf: &ViewXform, pos: Pos2) -> Option<u8> {
    let handles = [arc.p0, arc.ctrl, arc.p1];
    let mut best: Option<(u8, f32)> = None;
    for (i, &hp) in handles.iter().enumerate() {
        let sp = xf.to_screen(hp[0], hp[1]);
        let d = sp.distance(pos);
        if d <= ARC_HANDLE_HIT_RADIUS && best.is_none_or(|(_, bd)| d < bd) {
            best = Some((i as u8, d));
        }
    }
    best.map(|(idx, _)| idx)
}

fn set_arc_handle_pos(arc: &mut SpacingArcState, h_idx: u8, xf: &ViewXform, pos: Pos2) {
    let d = xf.to_doc(pos);
    let p = [d[0] as f32, d[1] as f32];
    match h_idx {
        0 => arc.p0 = p,
        1 => arc.ctrl = p,
        _ => arc.p1 = p,
    }
}

/// Captures Spacing Arc handle presses and drags with strict priority over canvas tools.
pub(crate) fn handle_arc_priority_input(
    app: &mut PhotocraftApp,
    ctx: &egui::Context,
    response: &egui::Response,
    rect: Rect,
    xf: &ViewXform,
) -> bool {
    if !app.ui.timeline.guides.arc.enabled {
        app.ui.timeline.guides.arc.drag_handle = None;
        app.ui.timeline.guides.arc.hover_handle = None;
        return false;
    }
    if let Some(st) = app.session.active() {
        ensure_arc_points(&mut app.ui.timeline.guides.arc, &st.doc);
    }
    let (primary_pressed, primary_down, secondary_down, press_origin, latest_pos) = ctx.input(|i| {
        (
            i.pointer.primary_pressed(),
            i.pointer.primary_down(),
            i.pointer.secondary_down(),
            i.pointer.press_origin(),
            i.pointer.latest_pos(),
        )
    });
    let arc = &mut app.ui.timeline.guides.arc;
    if let Some(h_idx) = arc.drag_handle {
        if primary_down {
            if let Some(pos) = response.interact_pointer_pos().or(latest_pos) {
                set_arc_handle_pos(arc, h_idx, xf, pos);
            }
            arc.hover_handle = Some(h_idx);
            ctx.set_cursor_icon(CursorIcon::Grabbing);
            ctx.request_repaint();
            return true;
        }
        arc.drag_handle = None;
        return true;
    }

    arc.hover_handle = response.hover_pos().and_then(|p| nearest_arc_handle(arc, xf, p));
    let press_in_canvas = response.is_pointer_button_down_on() || press_origin.is_some_and(|p| rect.contains(p));
    if primary_pressed
        && !secondary_down
        && press_in_canvas
        && let Some(pos) = press_origin.or_else(|| response.interact_pointer_pos()).or(latest_pos)
        && let Some(h_idx) = nearest_arc_handle(arc, xf, pos)
    {
        arc.drag_handle = Some(h_idx);
        arc.hover_handle = Some(h_idx);
        set_arc_handle_pos(arc, h_idx, xf, pos);
        ctx.set_cursor_icon(CursorIcon::Grabbing);
        ctx.request_repaint();
        return true;
    }
    if arc.hover_handle.is_some() {
        ctx.set_cursor_icon(CursorIcon::Grab);
    }
    false
}

/// Returns the Grab/Grabbing cursor when hovering or dragging a Spacing Arc control handle.
pub(crate) fn arc_handle_owns_cursor(app: &PhotocraftApp, xf: &ViewXform, response: &egui::Response) -> Option<CursorIcon> {
    let arc = &app.ui.timeline.guides.arc;
    if !arc.enabled {
        return None;
    }
    if arc.drag_handle.is_some() {
        return Some(CursorIcon::Grabbing);
    }
    response
        .hover_pos()
        .and_then(|p| nearest_arc_handle(arc, xf, p))
        .map(|_| CursorIcon::Grab)
}

fn video_has_holds(v: &VideoData) -> bool {
    v.exposure.windows(2).any(|w| !w[0].is_empty() && w[0] == w[1])
}

fn sync_auto_next_frame_counter(app: &mut PhotocraftApp, current_frame: usize) {
    let ac = &mut app.ui.timeline.anim_color;
    if ac.auto_next_last_frame.is_some_and(|f| f != current_frame) {
        ac.auto_next_counter = 0;
        ac.auto_next_last_frame = Some(current_frame);
    }
}

fn drawing_step_target(v: &VideoData, current_frame: usize, reverse: bool) -> Option<usize> {
    if reverse { v.prev_drawing(current_frame) } else { v.next_drawing(current_frame) }
}

fn compute_auto_next_target(app: &PhotocraftApp, current_frame: usize) -> Option<usize> {
    let st = app.session.active()?;
    let tl = st.doc.timeline.as_ref()?;
    let dur = tl.duration.max(1);
    let ac = &app.ui.timeline.anim_color;
    let rev = ac.auto_next_reverse;
    match ac.auto_next_step {
        AutoNextStepMode::NextFrame => {
            if rev {
                (current_frame > 0).then(|| current_frame - 1)
            } else {
                (current_frame + 1 < dur).then(|| current_frame + 1)
            }
        }
        AutoNextStepMode::TimelineStep => {
            let step = tl.step.max(1) as usize;
            if rev {
                (current_frame > 0).then(|| current_frame.saturating_sub(step))
            } else {
                let next = (current_frame + step).min(dur - 1);
                (next != current_frame).then_some(next)
            }
        }
        AutoNextStepMode::NextDrawing => {
            let active_id = st.active_layer;
            let active_video = active_id.and_then(|id| st.doc.layer(id)).and_then(|l| l.video.as_ref());
            if let Some(av) = active_video
                && video_has_holds(av)
            {
                return drawing_step_target(av, current_frame, rev);
            }
            let line_id = match ac.line_source {
                FillLineSource::RefLayer => ac.line_layer_id.map(LayerId),
                _ => resolve_lineart_layer_id(&st.doc, active_id, ac.line_layer_id),
            };
            let line_video = line_id.and_then(|id| st.doc.layer(id)).and_then(|l| l.video.as_ref());
            if let Some(lv) = line_video
                && video_has_holds(lv)
            {
                drawing_step_target(lv, current_frame, rev)
            } else {
                active_video.and_then(|av| drawing_step_target(av, current_frame, rev))
            }
        }
    }
}

fn advance_auto_next(app: &mut PhotocraftApp, current_frame: usize) {
    if !app.ui.timeline.anim_color.auto_next {
        return;
    }
    sync_auto_next_frame_counter(app, current_frame);
    let strokes = app.ui.timeline.anim_color.auto_next_strokes.clamp(1, 16);
    app.ui.timeline.anim_color.auto_next_counter = app.ui.timeline.anim_color.auto_next_counter.saturating_add(1);
    if app.ui.timeline.anim_color.auto_next_counter < strokes {
        app.ui.timeline.anim_color.auto_next_last_frame = Some(current_frame);
        return;
    }
    app.ui.timeline.anim_color.auto_next_counter = 0;
    if let Some(next) = compute_auto_next_target(app, current_frame)
        && next != current_frame
    {
        app.ui.timeline.anim_color.auto_next_last_frame = Some(next);
        let _ = app.run("timeline.setFrame", json!({ "frame": next as u64 }));
    }
}

fn commit_smart_bucket_stroke(app: &mut PhotocraftApp, pts: &[[f64; 2]], erasing: bool, frame: usize) {
    let active_id = app.session.active().and_then(|st| st.active_layer);
    let selected_frames: Vec<usize> = app.ui.timeline.selection.active_layer_frames(active_id).into_iter().collect();
    let ac = &app.ui.timeline.anim_color;
    let apply_multi = ac.bucket_apply_selected && selected_frames.len() > 1;
    let inv_xform = if !apply_multi
        && (ac.line_source == FillLineSource::CurrentLayer
            || (ac.line_source == FillLineSource::RefLayer && ac.line_layer_id == active_id.map(|id| id.0)))
    {
        super::strokes::active_layer_paint_xform(app, &json!("pixels")).map(|(_, inv, _)| inv)
    } else {
        None
    };
    let mut seeds: Vec<[i32; 2]> = Vec::with_capacity(pts.len());
    for p in pts {
        let mapped = if let Some(inv) = inv_xform {
            let q = inv.apply(photocraft_geom::Point::new(p[0], p[1]));
            [q.x, q.y]
        } else {
            *p
        };
        let s = [mapped[0].round() as i32, mapped[1].round() as i32];
        if seeds.last().copied() != Some(s) {
            seeds.push(s);
        }
    }
    if seeds.is_empty() {
        return;
    }
    let mut params = json!({
        "gapRadius": ac.gap_radius,
        "areaScale": ac.area_scale,
        "tolerance": ac.tolerance,
        "fillTinyGaps": ac.fill_tiny_gaps,
        "paintMode": ac.paint_mode.as_param(),
        "erase": erasing,
        "lineSource": ac.line_source.as_param(),
        "frame": frame
    });
    if seeds.len() == 1 {
        params["x"] = json!(seeds[0][0]);
        params["y"] = json!(seeds[0][1]);
    } else {
        params["seeds"] = json!(seeds);
    }
    if apply_multi {
        params["frames"] = json!(selected_frames);
    }
    if ac.line_source == FillLineSource::RefLayer
        && let Some(lid) = ac.line_layer_id
    {
        params["lineLayer"] = json!(lid);
    }
    if let Ok(val) = app.run("animation.fill.smart", params)
        && !apply_multi
        && val.get("filled").and_then(serde_json::Value::as_u64).unwrap_or(0) > 0
    {
        advance_auto_next(app, frame);
    }
}

fn handle_smart_bucket_input(app: &mut PhotocraftApp, ctx: &egui::Context, response: &egui::Response, xf: &ViewXform, frame: usize) -> bool {
    let hover = if response.hovered() {
        response.hover_pos().map(|p| {
            let d = xf.to_doc(p);
            [d[0] as f32, d[1] as f32]
        })
    } else {
        None
    };
    app.ui.timeline.anim_color.hover_doc_pos = hover;

    let (primary_down, primary_released, alt_held, latest_pos) = ctx.input(|i| {
        (
            i.pointer.button_down(PointerButton::Primary),
            i.pointer.button_released(PointerButton::Primary),
            i.modifiers.alt,
            i.pointer.latest_pos(),
        )
    });

    if !app.ui.timeline.anim_color.bucket_dragging
        && primary_down
        && (response.is_pointer_button_down_on() || response.drag_started_by(PointerButton::Primary))
        && let Some(pos) = response.interact_pointer_pos().or(latest_pos)
    {
        app.ui.timeline.anim_color.bucket_dragging = true;
        app.ui.timeline.anim_color.bucket_drag_erasing = alt_held;
        app.ui.timeline.anim_color.bucket_drag_pts.clear();
        app.ui.timeline.anim_color.bucket_drag_pts.push(xf.to_doc(pos));
        ctx.request_repaint();
        return true;
    }

    if app.ui.timeline.anim_color.bucket_dragging {
        if primary_down && !primary_released {
            if let Some(pos) = response.interact_pointer_pos().or(latest_pos) {
                let pt = xf.to_doc(pos);
                let pts = &mut app.ui.timeline.anim_color.bucket_drag_pts;
                if pts.last().is_none_or(|p| (p[0] - pt[0]).hypot(p[1] - pt[1]) >= 4.0) && pts.len() < 4096 {
                    pts.push(pt);
                }
            }
            ctx.request_repaint();
            return true;
        }
        app.ui.timeline.anim_color.bucket_dragging = false;
        let pts = std::mem::take(&mut app.ui.timeline.anim_color.bucket_drag_pts);
        let erasing = std::mem::take(&mut app.ui.timeline.anim_color.bucket_drag_erasing);
        commit_smart_bucket_stroke(app, &pts, erasing, frame);
        return true;
    }

    if response.clicked_by(PointerButton::Primary)
        && let Some(pos) = response.interact_pointer_pos()
    {
        commit_smart_bucket_stroke(app, &[xf.to_doc(pos)], alt_held, frame);
        return true;
    }
    false
}

fn commit_enclose_polygon(app: &mut PhotocraftApp, pts: Vec<[f64; 2]>, was_erasing: bool, frame: usize) {
    if pts.len() < 3 {
        return;
    }
    let enclose_mode = app.ui.timeline.anim_color.enclose_mode;
    let mode_str = match enclose_mode {
        EncloseSubMode::FreehandFill if was_erasing => "freehandErase",
        EncloseSubMode::FreehandFill => "freehandFill",
        EncloseSubMode::FreehandErase => "freehandErase",
        EncloseSubMode::EncloseLineart => "lineart",
    };
    let active_id = app.session.active().and_then(|st| st.active_layer);
    let selected_frames: Vec<usize> = app.ui.timeline.selection.active_layer_frames(active_id).into_iter().collect();
    let ac = &app.ui.timeline.anim_color;
    let pts = if selected_frames.len() <= 1
        && (enclose_mode != EncloseSubMode::EncloseLineart || ac.line_source == FillLineSource::CurrentLayer)
        && let Some((_, inv, _)) = super::strokes::active_layer_paint_xform(app, &json!("pixels"))
    {
        pts.into_iter()
            .map(|p| {
                let q = inv.apply(photocraft_geom::Point::new(p[0], p[1]));
                [q.x, q.y]
            })
            .collect()
    } else {
        pts
    };
    let mut params = json!({
        "points": pts,
        "mode": mode_str,
        "paintMode": ac.paint_mode.as_param(),
        "antiAlias": ac.anti_alias,
        "erase": was_erasing || enclose_mode == EncloseSubMode::FreehandErase,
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
    if let Ok(val) = app.run("animation.fill.enclose", params) {
        let pending = val.get("pending").and_then(serde_json::Value::as_bool).unwrap_or(false);
        let filled = val.get("filled").and_then(serde_json::Value::as_u64).unwrap_or(0);
        if !pending && enclose_mode == EncloseSubMode::EncloseLineart && filled == 0 {
            app.ui.status = tl!("Enclose Lineart: no closed pocket found inside lasso.").to_string();
            app.ui.status_error = false;
        }
        if (pending || filled > 0) && selected_frames.len() <= 1 {
            advance_auto_next(app, frame);
        }
    }
}

fn compute_shape_rect(origin: [f64; 2], current: [f64; 2], shift_equal: bool, alt_center: bool) -> [f64; 4] {
    let mut dx = current[0] - origin[0];
    let mut dy = current[1] - origin[1];
    if shift_equal {
        let side = dx.abs().max(dy.abs());
        dx = if dx < 0.0 { -side } else { side };
        dy = if dy < 0.0 { -side } else { side };
    }
    if alt_center {
        let rx = dx.abs();
        let ry = dy.abs();
        [origin[0] - rx, origin[1] - ry, origin[0] + rx, origin[1] + ry]
    } else {
        let x0 = origin[0].min(origin[0] + dx);
        let y0 = origin[1].min(origin[1] + dy);
        let x1 = origin[0].max(origin[0] + dx);
        let y1 = origin[1].max(origin[1] + dy);
        [x0, y0, x1, y1]
    }
}

fn shape_polygon_points(shape: EncloseShapeTool, r: [f64; 4]) -> Vec<[f64; 2]> {
    let [x0, y0, x1, y1] = r;
    match shape {
        EncloseShapeTool::Rectangle => vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
        EncloseShapeTool::Ellipse => {
            let cx = (x0 + x1) * 0.5;
            let cy = (y0 + y1) * 0.5;
            let rx = (x1 - x0) * 0.5;
            let ry = (y1 - y0) * 0.5;
            let steps = 48usize;
            (0..steps)
                .map(|i| {
                    let theta = std::f64::consts::TAU * (i as f64) / (steps as f64);
                    [cx + rx * theta.cos(), cy + ry * theta.sin()]
                })
                .collect()
        }
        _ => Vec::new(),
    }
}

fn handle_enclose_freehand(app: &mut PhotocraftApp, response: &egui::Response, xf: &ViewXform, erasing: bool, frame: usize) -> bool {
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
        commit_enclose_polygon(app, pts, was_erasing, frame);
        return true;
    }
    false
}

fn handle_enclose_polygonal(app: &mut PhotocraftApp, response: &egui::Response, xf: &ViewXform, erasing: bool, frame: usize) -> bool {
    app.ui.timeline.anim_color.hover_doc_pos = if response.hovered() {
        response.hover_pos().map(|p| {
            let d = xf.to_doc(p);
            [d[0] as f32, d[1] as f32]
        })
    } else {
        None
    };
    if response.double_clicked_by(PointerButton::Primary) && app.ui.timeline.anim_color.lasso_pts.len() >= 3 {
        let pts = std::mem::take(&mut app.ui.timeline.anim_color.lasso_pts);
        let was_erasing = std::mem::take(&mut app.ui.timeline.anim_color.lasso_erasing);
        commit_enclose_polygon(app, pts, was_erasing, frame);
        return true;
    }
    if response.clicked_by(PointerButton::Primary)
        && let Some(pos) = response.interact_pointer_pos()
    {
        let pt = xf.to_doc(pos);
        if app.ui.timeline.anim_color.lasso_pts.len() >= 3
            && let Some(first) = app.ui.timeline.anim_color.lasso_pts.first()
            && xf.to_screen(first[0] as f32, first[1] as f32).distance(pos) <= 8.0
        {
            let pts = std::mem::take(&mut app.ui.timeline.anim_color.lasso_pts);
            let was_erasing = std::mem::take(&mut app.ui.timeline.anim_color.lasso_erasing);
            commit_enclose_polygon(app, pts, was_erasing, frame);
            return true;
        }
        if app.ui.timeline.anim_color.lasso_pts.is_empty() {
            app.ui.timeline.anim_color.lasso_erasing = erasing;
        }
        if app.ui.timeline.anim_color.lasso_pts.len() < 4096 {
            app.ui.timeline.anim_color.lasso_pts.push(pt);
        }
        return true;
    }
    false
}

fn handle_enclose_shape_drag(
    app: &mut PhotocraftApp,
    ctx: &egui::Context,
    response: &egui::Response,
    xf: &ViewXform,
    erasing: bool,
    frame: usize,
) -> bool {
    let (shift, alt) = ctx.input(|i| (i.modifiers.shift, i.modifiers.alt));
    if response.dragged_by(PointerButton::Primary)
        && let Some(pos) = response.interact_pointer_pos()
    {
        let pt = xf.to_doc(pos);
        let ac = &mut app.ui.timeline.anim_color;
        if ac.shape_drag_origin.is_none() {
            ac.shape_drag_origin = Some(pt);
            ac.lasso_erasing = erasing;
        }
        ac.shape_drag_current = Some(pt);
        ac.shape_shift = shift;
        ac.shape_alt_center = alt;
        return true;
    }
    if response.drag_stopped() && app.ui.timeline.anim_color.shape_drag_origin.is_some() {
        let ac = &mut app.ui.timeline.anim_color;
        let origin = ac.shape_drag_origin.take();
        let current = ac.shape_drag_current.take();
        let shift_eq = std::mem::take(&mut ac.shape_shift);
        let alt_ctr = std::mem::take(&mut ac.shape_alt_center);
        let was_erasing = std::mem::take(&mut ac.lasso_erasing);
        let shape = ac.enclose_shape;
        if let (Some(o), Some(c)) = (origin, current) {
            let r = compute_shape_rect(o, c, shift_eq, alt_ctr);
            if (r[2] - r[0]).abs() >= 1.0 && (r[3] - r[1]).abs() >= 1.0 {
                let pts = shape_polygon_points(shape, r);
                commit_enclose_polygon(app, pts, was_erasing, frame);
            }
        }
        return true;
    }
    false
}

fn handle_enclose_input(app: &mut PhotocraftApp, ctx: &egui::Context, response: &egui::Response, xf: &ViewXform, frame: usize) -> bool {
    let enclose_mode = app.ui.timeline.anim_color.enclose_mode;
    let shape = app.ui.timeline.anim_color.enclose_shape;
    if shape != EncloseShapeTool::Polygonal {
        app.ui.timeline.anim_color.hover_doc_pos = None;
    }
    let erasing = enclose_mode == EncloseSubMode::FreehandErase
        || ((enclose_mode == EncloseSubMode::FreehandFill || enclose_mode == EncloseSubMode::EncloseLineart)
            && ctx.input(|i| i.modifiers.alt));
    match shape {
        EncloseShapeTool::Freehand => handle_enclose_freehand(app, response, xf, erasing, frame),
        EncloseShapeTool::Polygonal => handle_enclose_polygonal(app, response, xf, erasing, frame),
        EncloseShapeTool::Rectangle | EncloseShapeTool::Ellipse => handle_enclose_shape_drag(app, ctx, response, xf, erasing, frame),
    }
}

pub(crate) fn anim_polygonal_active(app: &PhotocraftApp) -> bool {
    let ac = &app.ui.timeline.anim_color;
    ac.mode == AnimColorMode::EncloseFill && ac.enclose_shape == EncloseShapeTool::Polygonal && !ac.lasso_pts.is_empty()
}

pub(crate) fn anim_polygonal_retract(app: &mut PhotocraftApp) {
    let ac = &mut app.ui.timeline.anim_color;
    ac.lasso_pts.pop();
    if ac.lasso_pts.is_empty() {
        ac.lasso_erasing = false;
    }
}

pub(crate) fn anim_polygonal_cancel(app: &mut PhotocraftApp) {
    let ac = &mut app.ui.timeline.anim_color;
    ac.lasso_pts.clear();
    ac.lasso_erasing = false;
}

pub(crate) fn anim_polygonal_commit(app: &mut PhotocraftApp) {
    if app.ui.timeline.anim_color.lasso_pts.len() < 3 {
        return;
    }
    let frame = active_doc_size_or_none(app).map_or(0, |(_, _, f)| f);
    let pts = std::mem::take(&mut app.ui.timeline.anim_color.lasso_pts);
    let was_erasing = std::mem::take(&mut app.ui.timeline.anim_color.lasso_erasing);
    commit_enclose_polygon(app, pts, was_erasing, frame);
}

struct PreviewBarrierReq {
    active_id: LayerId,
    frame: usize,
    source: FillLineSource,
    req_line: Option<u64>,
    bounds: DRect,
    seed: [i32; 2],
    opts: SmartFillOptions,
}

fn resolve_preview_barrier(doc: &Document, req: PreviewBarrierReq) -> Option<Vec<bool>> {
    let cur_surf = doc.layer(req.active_id).and_then(|l| layer_surface_at(doc, l, req.frame, true))?;
    let cx = req.seed[0].clamp(req.bounds.x0, req.bounds.x1 - 1);
    let cy = req.seed[1].clamp(req.bounds.y0, req.bounds.y1 - 1);
    let seed_idx = ((cy - req.bounds.y0) as usize) * (req.bounds.width() as usize) + ((cx - req.bounds.x0) as usize);
    match req.source {
        FillLineSource::CurrentLayer => Some(same_color_barrier(cur_surf.as_ref(), req.bounds, seed_idx, req.opts.tolerance)),
        FillLineSource::AllVisible => {
            let mut barrier = same_color_barrier(cur_surf.as_ref(), req.bounds, seed_idx, req.opts.tolerance);
            let other: Vec<std::borrow::Cow<'_, photocraft_raster::Surface>> = doc
                .walk()
                .into_iter()
                .filter(|(_, _, l)| l.visible && !l.is_group() && !doc.is_background(l.id) && l.id != req.active_id)
                .filter_map(|(_, _, l)| layer_surface_at(doc, l, req.frame, true))
                .collect();
            if !other.is_empty() {
                let other_refs: Vec<&photocraft_raster::Surface> = other.iter().map(std::borrow::Cow::as_ref).collect();
                let extra = combined_line_barrier(&other_refs, req.bounds, req.opts.line_alpha_threshold);
                for (dst, src) in barrier.iter_mut().zip(extra) {
                    *dst |= src;
                }
            }
            Some(barrier)
        }
        FillLineSource::RefLayer => {
            let lid = req.req_line.map(LayerId)?;
            let surf = doc.layer(lid).and_then(|l| layer_surface_at(doc, l, req.frame, true))?;
            Some(combined_line_barrier(&[surf.as_ref()], req.bounds, req.opts.line_alpha_threshold))
        }
    }
}

fn preview_seed_for_waypoints(
    f: usize,
    waypoints: &[(usize, [f64; 2])],
    prev: Option<&RegionSignature>,
    ov: Option<[i32; 2]>,
) -> [i32; 2] {
    if let Some(seed) = ov {
        return seed;
    }
    if waypoints.is_empty() {
        return prev.map_or([0, 0], |s| [s.centroid[0].round() as i32, s.centroid[1].round() as i32]);
    }
    let first = waypoints[0];
    let last = waypoints[waypoints.len() - 1];
    if f <= first.0 {
        return [first.1[0].round() as i32, first.1[1].round() as i32];
    }
    if f >= last.0 {
        return [last.1[0].round() as i32, last.1[1].round() as i32];
    }
    let idx = waypoints.partition_point(|&(wf, _)| wf <= f);
    let (wf0, p0) = waypoints[idx.saturating_sub(1)];
    let (wf1, p1) = waypoints.get(idx).copied().unwrap_or((wf0, p0));
    if wf0 == f || wf0 == wf1 {
        return [p0[0].round() as i32, p0[1].round() as i32];
    }
    if let Some(sig) = prev {
        let rem = (wf1 - f + 1).max(1) as f32;
        let px = sig.centroid[0] + (p1[0] as f32 - sig.centroid[0]) / rem;
        let py = sig.centroid[1] + (p1[1] as f32 - sig.centroid[1]) / rem;
        return [px.round() as i32, py.round() as i32];
    }
    let t = (f - wf0) as f64 / (wf1 - wf0) as f64;
    [(p0[0] + (p1[0] - p0[0]) * t).round() as i32, (p0[1] + (p1[1] - p0[1]) * t).round() as i32]
}

fn collected_range_waypoints(ac: &AnimColorUiState) -> Vec<(usize, [f64; 2])> {
    if ac.range_waypoints.len() >= 2 {
        return ac.range_waypoints.iter().map(|(&f, &p)| (f, p)).collect();
    }
    if let Some(((f0, p0), (f1, p1))) = ac.range_start.zip(ac.range_end) {
        return if f0 <= f1 { vec![(f0, p0), (f1, p1)] } else { vec![(f1, p1), (f0, p0)] };
    }
    Vec::new()
}

fn eval_range_preview_entry(
    barrier: &[bool],
    bounds: DRect,
    seed: [i32; 2],
    manual: bool,
    opts: SmartFillOptions,
    fill_tiny: bool,
    prev_sig: &mut Option<RegionSignature>,
) -> RangePreviewEntry {
    if manual || prev_sig.is_none() {
        let res = smart_bucket_masks_with_barrier(barrier, bounds, &[seed], opts, fill_tiny);
        if res.touched_border || res.pixel_count == 0 {
            return RangePreviewEntry { seed: Some(seed), signature: None, score: 0.0, leaked: res.touched_border, manual };
        }
        let sig = extract_region_signature(bounds, &res.mask);
        *prev_sig = sig.clone();
        return RangePreviewEntry { seed: Some(seed), signature: sig, score: 1.0, leaked: false, manual };
    }
    let Some(prev) = prev_sig.as_ref() else {
        return RangePreviewEntry { seed: Some(seed), signature: None, score: 0.0, leaked: false, manual: false };
    };
    let m = match_region_in_barrier_opts(barrier, bounds, prev, seed, opts, fill_tiny);
    if m.matched {
        *prev_sig = m.signature.clone();
        RangePreviewEntry { seed: m.seed, signature: m.signature, score: m.score, leaked: false, manual: false }
    } else {
        RangePreviewEntry { seed: Some(seed), signature: None, score: m.score, leaked: m.touched_border, manual: false }
    }
}

/// Computes non-destructive Region Matching preview across consecutive unique cels along `range_waypoints`.
pub(crate) fn recompute_range_preview(app: &mut PhotocraftApp) {
    let preview = {
        let Some(st) = app.session.active() else {
            return;
        };
        let Some(active_id) = st.active_layer else {
            return;
        };
        let ac = &app.ui.timeline.anim_color;
        let waypoints = collected_range_waypoints(ac);
        if waypoints.len() < 2 {
            return;
        }
        let from = waypoints[0].0;
        let to = waypoints[waypoints.len() - 1].0;
        let Some(v_len) = st.doc.layer(active_id).and_then(|l| l.video.as_ref()).map(|v| v.len()) else {
            return;
        };
        let bounds = st.doc.bounds();
        if bounds.is_empty() || u64::from(bounds.width()).saturating_mul(u64::from(bounds.height())) > MAX_FILL_PIXELS || to >= v_len {
            return;
        }
        let opts = SmartFillOptions {
            gap_radius: u32::from(ac.gap_radius),
            area_scale: u32::from(ac.area_scale),
            min_area_ratio: ac.min_area_ratio.clamp(0.02, 0.50),
            ..Default::default()
        };
        let mut seen_cels = BTreeSet::new();
        let mut entries = BTreeMap::new();
        let mut prev_sig: Option<RegionSignature> = None;

        for f in from..=to {
            let cid = st.doc.layer(active_id).and_then(|l| l.video.as_ref()).and_then(|v| v.cel_at(f)).unwrap_or(CelId::EMPTY);
            if !cid.is_empty() && !seen_cels.insert(cid) {
                continue;
            }
            let ov = ac.range_overrides.get(&f).copied();
            let wp_exact = ac.range_waypoints.contains_key(&f);
            let seed = preview_seed_for_waypoints(f, &waypoints, prev_sig.as_ref(), ov);
            let req = PreviewBarrierReq {
                active_id,
                frame: f,
                source: ac.line_source,
                req_line: ac.line_layer_id,
                bounds,
                seed,
                opts,
            };
            let Some(barrier) = resolve_preview_barrier(&st.doc, req) else {
                continue;
            };
            let entry = eval_range_preview_entry(&barrier, bounds, seed, ov.is_some() || wp_exact, opts, ac.fill_tiny_gaps, &mut prev_sig);
            entries.insert(f, entry);
        }
        RangeFillPreview { from, to, entries }
    };
    app.ui.timeline.anim_color.range_preview = Some(preview);
}

fn representative_frame_in_range(app: &PhotocraftApp, from: usize, to: usize, frame: usize) -> usize {
    let Some(st) = app.session.active() else {
        return frame;
    };
    let Some(v) = st.active_layer.and_then(|id| st.doc.layer(id)).and_then(|l| l.video.as_ref()) else {
        return frame;
    };
    let Some(cid) = v.cel_at(frame).filter(|c| !c.is_empty()) else {
        return frame;
    };
    (from..=to).find(|&f| v.cel_at(f) == Some(cid)).unwrap_or(frame)
}

fn handle_range_fill_input(app: &mut PhotocraftApp, response: &egui::Response, xf: &ViewXform, frame: usize) -> bool {
    app.ui.timeline.anim_color.hover_doc_pos = None;
    if response.clicked_by(PointerButton::Primary)
        && let Some(pos) = response.interact_pointer_pos()
    {
        let pt = xf.to_doc(pos);
        let ac = &mut app.ui.timeline.anim_color;
        let was_previewing = ac.range_preview.is_some();
        ac.range_waypoints.insert(frame, pt);
        ac.range_waypoint_order.retain(|&f| f != frame);
        ac.range_waypoint_order.push(frame);
        ac.range_overrides.remove(&frame);
        sync_range_endpoints(ac);
        ac.range_preview = None;
        let wp_count = ac.range_waypoints.len();
        let span = ac
            .range_waypoints
            .keys()
            .next()
            .zip(ac.range_waypoints.keys().next_back())
            .map_or(0, |(&f0, &f1)| f1.saturating_sub(f0).saturating_add(1));
        if was_previewing && wp_count >= 2 {
            if span <= 30 {
                recompute_range_preview(app);
            } else {
                app.ui.status = tl!("Waypoint added - click Preview Range to refresh (>30 frames).").to_string();
                app.ui.status_error = false;
            }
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
        app.ui.timeline.anim_color.bucket_drag_pts.clear();
        app.ui.timeline.anim_color.bucket_dragging = false;
        app.ui.timeline.anim_color.shape_drag_origin = None;
        app.ui.timeline.anim_color.shape_drag_current = None;
        app.ui.timeline.anim_color.hover_doc_pos = None;
        return false;
    }
    let Some((_, _, frame)) = active_doc_size_or_none(app) else {
        return false;
    };
    sync_auto_next_frame_counter(app, frame);
    if response.hovered() {
        ctx.set_cursor_icon(CursorIcon::Crosshair);
    }
    match mode {
        AnimColorMode::Off => false,
        AnimColorMode::SmartBucket => handle_smart_bucket_input(app, ctx, response, xf, frame),
        AnimColorMode::EncloseFill => handle_enclose_input(app, ctx, response, xf, frame),
        AnimColorMode::RangeFill => handle_range_fill_input(app, response, xf, frame),
    }
}

/// Captures primary canvas input for Arc Tracker Pins and Animator Coloring Suite (Spacing Arc runs earlier at strict priority).
pub(crate) fn handle_anim_tools_input(app: &mut PhotocraftApp, ctx: &egui::Context, response: &egui::Response, xf: &ViewXform) -> bool {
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
) -> Vec<std::borrow::Cow<'_, photocraft_raster::Surface>> {
    match source {
        FillLineSource::CurrentLayer => active_id
            .and_then(|id| doc.layer(id))
            .and_then(|l| layer_surface_at(doc, l, frame, false))
            .into_iter()
            .collect(),
        FillLineSource::AllVisible => doc
            .walk()
            .into_iter()
            .filter(|(_, _, l)| l.visible && !l.is_group() && !doc.is_background(l.id))
            .filter_map(|(_, _, l)| layer_surface_at(doc, l, frame, false))
            .collect(),
        FillLineSource::RefLayer => ref_id
            .map(LayerId)
            .and_then(|id| doc.layer(id))
            .and_then(|l| layer_surface_at(doc, l, frame, false))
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
    let refs: Vec<&photocraft_raster::Surface> = surfaces.iter().map(std::borrow::Cow::as_ref).collect();
    let mut fp = 0x9e37_79b9_7f4a_7c15u64;
    for &s in &refs {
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
        detect_endpoint_bridges(&refs, bounds, opts)
    });
    for b in bridges {
        let p0 = xf.to_screen(b.a[0] as f32 + 0.5, b.a[1] as f32 + 0.5);
        let p1 = xf.to_screen(b.b[0] as f32 + 0.5, b.b[1] as f32 + 0.5);
        painter.line_segment([p0, p1], Stroke::new(2.0, t.warning));
        painter.circle_filled(p0, 2.5, t.warning);
        painter.circle_filled(p1, 2.5, t.warning);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct RangePreviewTexKey {
    doc_id: u64,
    frame: usize,
    area: usize,
    bbox: [i32; 4],
    manual: bool,
}

#[derive(Default)]
struct RangePreviewTexCache {
    key: Option<RangePreviewTexKey>,
    texture: Option<egui::TextureHandle>,
}

fn range_preview_tex_cache(ctx: &egui::Context) -> Arc<Mutex<RangePreviewTexCache>> {
    let id = egui::Id::unique("photocraft-range-preview-tex-cache");
    ctx.data_mut(|d| Arc::clone(d.get_temp_mut_or_default::<Arc<Mutex<RangePreviewTexCache>>>(id)))
}

fn paint_range_preview_overlay(app: &PhotocraftApp, painter: &egui::Painter, xf: &ViewXform, doc: &Document, t: &Tokens) {
    let ac = &app.ui.timeline.anim_color;
    if ac.mode != AnimColorMode::RangeFill {
        return;
    }
    let Some(prev) = &ac.range_preview else {
        return;
    };
    let cur = active_doc_frame(doc);
    if !(prev.from..=prev.to).contains(&cur) {
        return;
    }
    let rep = representative_frame_in_range(app, prev.from, prev.to, cur);
    let Some(entry) = prev.entries.get(&cur).or_else(|| prev.entries.get(&rep)) else {
        return;
    };
    let stroke_col = if entry.manual {
        t.warning
    } else if entry.signature.is_some() {
        t.accent
    } else {
        t.danger
    };
    if let Some(sig) = &entry.signature {
        let key = RangePreviewTexKey {
            doc_id: doc.id.0,
            frame: rep,
            area: sig.area,
            bbox: sig.bbox,
            manual: entry.manual,
        };
        let cache = range_preview_tex_cache(painter.ctx());
        let tex_id = {
            let mut guard = cache.lock().unwrap_or_else(PoisonError::into_inner);
            if guard.key != Some(key) || guard.texture.is_none() {
                let mw = sig.mask_rect.width() as usize;
                let mh = sig.mask_rect.height() as usize;
                let fill = if entry.manual {
                    Color32::from_rgba_unmultiplied(255, 190, 48, 120)
                } else {
                    Color32::from_rgba_unmultiplied(56, 189, 248, 115)
                };
                let pixels: Vec<Color32> = sig.compact_mask.iter().map(|&on| if on { fill } else { Color32::TRANSPARENT }).collect();
                let img = egui::ColorImage::new([mw.max(1), mh.max(1)], pixels);
                let handle = painter.ctx().load_texture(format!("range-prev-{}-{}", doc.id.0, rep), img, egui::TextureOptions::NEAREST);
                guard.key = Some(key);
                guard.texture = Some(handle);
            }
            guard.texture.as_ref().map(egui::TextureHandle::id)
        };
        if let Some(id) = tex_id {
            paint_mapped_image_at(
                painter,
                xf,
                id,
                Rect::from_min_max(Pos2::ZERO, pos2(1.0, 1.0)),
                [sig.mask_rect.x0 as f32, sig.mask_rect.y0 as f32],
                [sig.mask_rect.width() as f32, sig.mask_rect.height() as f32],
                Color32::WHITE,
            );
        }
        let r = xf.doc_rect(sig.mask_rect);
        painter.rect_stroke(r, 0.0, Stroke::new(1.5, stroke_col), egui::StrokeKind::Outside);
    }
    if let Some([sx, sy]) = entry.seed {
        let sp = xf.to_screen(sx as f32 + 0.5, sy as f32 + 0.5);
        painter.circle_stroke(sp, 6.0, Stroke::new(1.8, stroke_col));
        let tag = if entry.manual {
            "Manual"
        } else if entry.signature.is_some() {
            "Matched"
        } else {
            "Unmatched (click to fix)"
        };
        painter.text(sp + vec2(8.0, -4.0), egui::Align2::LEFT_BOTTOM, tag, egui::FontId::monospace(10.0), stroke_col);
    }
}

fn paint_color_suite_gestures(app: &PhotocraftApp, painter: &egui::Painter, xf: &ViewXform, t: &Tokens) {
    let ac = &app.ui.timeline.anim_color;
    if ac.mode == AnimColorMode::SmartBucket {
        if !ac.bucket_drag_pts.is_empty() {
            let col = if ac.bucket_drag_erasing { t.danger } else { t.accent };
            let spts: Vec<Pos2> = ac.bucket_drag_pts.iter().map(|p| xf.to_screen(p[0] as f32, p[1] as f32)).collect();
            if spts.len() >= 2 {
                painter.add(egui::Shape::line(spts.clone(), Stroke::new(1.5, col)));
            }
            for sp in spts {
                painter.circle_filled(sp, 2.5, col);
            }
        }
        if let Some(hp) = ac.hover_doc_pos
            && painter.ctx().input(|i| i.modifiers.alt)
        {
            let sp = xf.to_screen(hp[0], hp[1]);
            painter.circle_stroke(sp, 7.0, Stroke::new(1.8, t.danger));
        }
    }
    if let (Some(o), Some(c)) = (ac.shape_drag_origin, ac.shape_drag_current) {
        let col = if ac.lasso_erasing { t.danger } else { t.accent };
        let r = compute_shape_rect(o, c, ac.shape_shift, ac.shape_alt_center);
        if ac.enclose_shape == EncloseShapeTool::Rectangle {
            let p0 = xf.to_screen(r[0] as f32, r[1] as f32);
            let p1 = xf.to_screen(r[2] as f32, r[3] as f32);
            painter.rect_stroke(Rect::from_two_pos(p0, p1), 0.0, Stroke::new(1.5, col), egui::StrokeKind::Outside);
        } else {
            let mut pts: Vec<Pos2> = shape_polygon_points(EncloseShapeTool::Ellipse, r)
                .into_iter()
                .map(|p| xf.to_screen(p[0] as f32, p[1] as f32))
                .collect();
            if let Some(&first) = pts.first() {
                pts.push(first);
            }
            painter.add(egui::Shape::line(pts, Stroke::new(1.5, col)));
        }
    }
    if !ac.lasso_pts.is_empty() {
        let col = if ac.lasso_erasing { t.danger } else { t.accent };
        let mut pts: Vec<Pos2> = ac.lasso_pts.iter().map(|p| xf.to_screen(p[0] as f32, p[1] as f32)).collect();
        if ac.enclose_shape == EncloseShapeTool::Polygonal {
            if let Some(hp) = ac.hover_doc_pos {
                pts.push(xf.to_screen(hp[0], hp[1]));
            }
            if pts.len() >= 2 {
                painter.add(egui::Shape::line(pts, Stroke::new(1.5, col)));
            }
            for (idx, p) in ac.lasso_pts.iter().enumerate() {
                let sp = xf.to_screen(p[0] as f32, p[1] as f32);
                painter.circle_filled(sp, 3.0, col);
                if idx == 0 && ac.lasso_pts.len() >= 3 {
                    painter.circle_stroke(sp, 6.0, Stroke::new(1.3, col));
                }
            }
        } else {
            if let Some(&first) = pts.first() {
                pts.push(first);
            }
            painter.add(egui::Shape::line(pts, Stroke::new(1.5, col)));
        }
    }
    paint_range_waypoints(ac, painter, xf, t);
}

fn paint_dashed_segment(painter: &egui::Painter, a: Pos2, b: Pos2, stroke: Stroke, dash: f32, gap: f32) {
    let delta = b - a;
    let len = delta.length();
    if len <= 0.5 {
        return;
    }
    let dir = delta / len;
    let step = (dash + gap).max(1.0);
    let mut dist = 0.0;
    while dist < len {
        let end = (dist + dash).min(len);
        painter.line_segment([a + dir * dist, a + dir * end], stroke);
        dist += step;
    }
}

fn paint_range_waypoints(ac: &AnimColorUiState, painter: &egui::Painter, xf: &ViewXform, t: &Tokens) {
    if ac.mode != AnimColorMode::RangeFill {
        return;
    }
    let wps: Vec<(usize, [f64; 2])> = if !ac.range_waypoints.is_empty() {
        ac.range_waypoints.iter().map(|(&f, &p)| (f, p)).collect()
    } else {
        let mut fallback = Vec::new();
        if let Some(a) = ac.range_start {
            fallback.push(a);
        }
        if let Some(b) = ac.range_end {
            fallback.push(b);
        }
        fallback
    };
    if wps.is_empty() {
        return;
    }
    let screen_pts: Vec<(usize, Pos2)> = wps.iter().map(|&(f, p)| (f, xf.to_screen(p[0] as f32, p[1] as f32))).collect();
    for pair in screen_pts.windows(2) {
        paint_dashed_segment(painter, pair[0].1, pair[1].1, Stroke::new(1.5, t.accent), 6.0, 4.0);
    }
    let last_idx = screen_pts.len() - 1;
    for (idx, &(f, sp)) in screen_pts.iter().enumerate() {
        let col = if idx == 0 {
            t.accent
        } else if idx == last_idx {
            t.warning
        } else {
            t.accent_text
        };
        painter.circle_filled(sp, 3.5, col);
        painter.circle_stroke(sp, 7.0, Stroke::new(1.8, col));
        painter.text(sp + vec2(8.0, -4.0), egui::Align2::LEFT_BOTTOM, format!("W{}:F{}", idx + 1, f + 1), egui::FontId::monospace(10.0), col);
    }
}

/// Paints interactive Spacing Arc ruler, Arc Tracker Pins, and Coloring Suite live guides over canvas.
pub(crate) fn paint_motion_guides(app: &PhotocraftApp, painter: &egui::Painter, xf: &ViewXform, doc: &Document, t: &Tokens) {
    paint_gap_preview_overlay(app, painter, xf, doc, t);
    paint_range_preview_overlay(app, painter, xf, doc, t);
    if app.ui.timeline.guides.arc.enabled {
        let arc = &app.ui.timeline.guides.arc;
        let (p0, ctrl, p1) = arc_points(arc, doc);
        let sp0 = xf.to_screen(p0[0], p0[1]);
        let sctrl = xf.to_screen(ctrl[0], ctrl[1]);
        let sp1 = xf.to_screen(p1[0], p1[1]);
        painter.line_segment([sp0, sctrl], Stroke::new(1.0, t.field_border));
        painter.line_segment([sctrl, sp1], Stroke::new(1.0, t.field_border));

        let samples = 36usize;
        let mut pts = Vec::with_capacity(samples + 1);
        for i in 0..=samples {
            let p = eval_quad_bezier(p0, ctrl, p1, i as f32 / samples as f32);
            pts.push(xf.to_screen(p[0], p[1]));
        }
        painter.add(egui::Shape::line(pts, Stroke::new(1.75, t.accent)));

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
            let active = arc.drag_handle == Some(i as u8) || arc.hover_handle == Some(i as u8);
            let r = if active { 8.5 } else { 6.5 };
            let fill = if i == 1 { t.warning } else { t.accent };
            if active {
                painter.circle_stroke(sp, r + 3.0, Stroke::new(1.5, fill));
            }
            painter.circle_filled(sp, r, fill);
            painter.circle_stroke(sp, r, Stroke::new(1.4, t.card));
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

    paint_color_suite_gestures(app, painter, xf, t);
}
