//! Light Table (Onion Skin 10..1 | 0 | 1..10) & Shift & Trace post-composite canvas overlay.
//!
//! Renders neighbor cels from visible video layers on top of either the CPU or GPU canvas composite
//! using an O(1) cel-tile-pointer LRU texture cache (`128` entries) that does not invalidate when
//! painting on the current active cel.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use egui::{Color32, CursorIcon, Mesh, PointerButton, Pos2, Stroke, pos2};
use photocraft_doc::{Cel, CelId, CelKind, Document, LayerId, VideoData};
use photocraft_geom::Rect as DRect;

use super::view_xform::ViewXform;
use crate::PhotocraftApp;
use crate::theme::Tokens;
use crate::timeline_ui::{OnionSkinSettings, OnionStepMode};

const MAX_CACHE_ENTRIES: usize = 128;
const MAX_ONION_TEX_SIDE: usize = 2048;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct OnionCacheKey {
    layer_id: u64,
    cel_id: u32,
    cel_hash: u64,
    tint: [u8; 3],
}

enum CachedCelTexture {
    Empty,
    Ready { bounds: DRect, texture: egui::TextureHandle },
}

struct OnionCacheEntry {
    stamp: u64,
    payload: CachedCelTexture,
}

#[derive(Default)]
struct OnionTextureCache {
    clock: u64,
    entries: HashMap<OnionCacheKey, OnionCacheEntry>,
}

impl OnionTextureCache {
    fn lookup(&mut self, key: &OnionCacheKey) -> Option<Option<(DRect, egui::TextureId)>> {
        self.clock = self.clock.saturating_add(1);
        let stamp = self.clock;
        let entry = self.entries.get_mut(key)?;
        entry.stamp = stamp;
        Some(match &entry.payload {
            CachedCelTexture::Empty => None,
            CachedCelTexture::Ready { bounds, texture } => Some((*bounds, texture.id())),
        })
    }

    fn insert(&mut self, key: OnionCacheKey, payload: CachedCelTexture) -> Option<(DRect, egui::TextureId)> {
        while self.entries.len() >= MAX_CACHE_ENTRIES {
            let oldest = self.entries.iter().min_by_key(|(_, entry)| entry.stamp).map(|(k, _)| *k);
            let Some(victim) = oldest else { break };
            self.entries.remove(&victim);
        }
        self.clock = self.clock.saturating_add(1);
        let out = match &payload {
            CachedCelTexture::Empty => None,
            CachedCelTexture::Ready { bounds, texture } => Some((*bounds, texture.id())),
        };
        self.entries.insert(key, OnionCacheEntry { stamp: self.clock, payload });
        out
    }
}

/// Whether dragging on the canvas currently repositions the Shift & Trace onion-skin ghost.
pub fn shift_trace_editing_active(app: &PhotocraftApp) -> bool {
    let onion = &app.ui.timeline.onion;
    onion.enabled
        && onion.shift_trace_enabled
        && onion.shift_trace_editing
        && app.session.active().is_some_and(|st| st.doc.timeline.is_some())
}

/// Resolves up to `max_steps` `(slot_index, CelId)` targets before or after `current` according
/// to `mode`. `slot_index` is in `0..max_steps` (`0` = step 1 closest to current).
pub(crate) fn resolve_steps(
    video: &VideoData,
    current: usize,
    mode: OnionStepMode,
    forward: bool,
    max_steps: usize,
) -> Vec<(usize, CelId)> {
    let len = video.len();
    let limit = max_steps.min(10);
    if len == 0 || limit == 0 {
        return Vec::new();
    }
    let cur = current.min(len - 1);
    match mode {
        OnionStepMode::Frames => resolve_frame_steps(video, cur, len, forward, limit),
        OnionStepMode::Instances => resolve_cel_steps(video, cur, len, forward, limit, false),
        OnionStepMode::KeysOnly => resolve_cel_steps(video, cur, len, forward, limit, true),
    }
}

fn resolve_frame_steps(video: &VideoData, cur: usize, len: usize, forward: bool, limit: usize) -> Vec<(usize, CelId)> {
    let mut out = Vec::with_capacity(limit);
    for step in 1..=limit {
        let target = if forward {
            cur.checked_add(step).filter(|&f| f < len)
        } else {
            cur.checked_sub(step)
        };
        let Some(frame) = target else { break };
        if let Some(cid) = video.cel_at(frame)
            && !cid.is_empty()
        {
            out.push((step - 1, cid));
        }
    }
    out
}

fn resolve_cel_steps(video: &VideoData, cur: usize, len: usize, forward: bool, limit: usize, keys_only: bool) -> Vec<(usize, CelId)> {
    let mut out = Vec::with_capacity(limit);
    let cur_cid = video.cel_at(cur).unwrap_or(CelId::EMPTY);
    let mut in_current_hold = !cur_cid.is_empty();
    let mut last_emitted: Option<CelId> = None;
    let mut frame = cur;

    while out.len() < limit {
        let next = if forward {
            frame.checked_add(1).filter(|&f| f < len)
        } else {
            frame.checked_sub(1)
        };
        let Some(f) = next else { break };
        frame = f;

        let cid = video.cel_at(frame).unwrap_or(CelId::EMPTY);
        if cid.is_empty() {
            in_current_hold = false;
            continue;
        }
        if in_current_hold && cid == cur_cid {
            continue;
        }
        in_current_hold = false;
        if last_emitted == Some(cid) {
            continue;
        }
        last_emitted = Some(cid);
        if keys_only && !video.cel(cid).is_some_and(|cel| cel.kind == CelKind::Key) {
            continue;
        }
        out.push((out.len(), cid));
    }
    out
}

fn shift_trace_point(x: f32, y: f32, doc: &Document, onion: &OnionSkinSettings) -> (f32, f32) {
    if !onion.shift_trace_enabled {
        return (x, y);
    }
    let cx = doc.size.width as f32 * 0.5;
    let cy = doc.size.height as f32 * 0.5;
    let scale = crate::timeline_ui::sanitize_shift_scale(onion.shift_scale);
    let sx = if onion.shift_flip_h { -scale } else { scale };
    let sy = if onion.shift_flip_v { -scale } else { scale };
    let deg = if onion.shift_rotation_deg.is_finite() { onion.shift_rotation_deg } else { 0.0 };
    let (s, c) = deg.to_radians().sin_cos();
    let ox = crate::timeline_ui::sanitize_shift_offset(onion.shift_offset[0]);
    let oy = crate::timeline_ui::sanitize_shift_offset(onion.shift_offset[1]);
    let dx = (x - cx) * sx;
    let dy = (y - cy) * sy;
    (cx + dx * c - dy * s + ox, cy + dx * s + dy * c + oy)
}

fn build_tinted_cel_image(cel: &Cel, bounds: DRect, tint: [u8; 3]) -> Option<egui::ColorImage> {
    let w = bounds.width();
    let h = bounds.height();
    if w == 0 || h == 0 {
        return None;
    }
    let max_x = i32::try_from(w - 1).unwrap_or(i32::MAX);
    let max_y = i32::try_from(h - 1).unwrap_or(i32::MAX);
    let max_dim = w.max(h) as f32;
    let (tex_w, tex_h) = if max_dim > MAX_ONION_TEX_SIDE as f32 {
        let scale = MAX_ONION_TEX_SIDE as f32 / max_dim;
        (
            ((w as f32 * scale).round() as usize).clamp(1, MAX_ONION_TEX_SIDE),
            ((h as f32 * scale).round() as usize).clamp(1, MAX_ONION_TEX_SIDE),
        )
    } else {
        (w as usize, h as usize)
    };
    let pixel_count = tex_w.checked_mul(tex_h)?;
    let fmt = cel.surface.format();
    let ch = fmt.channels();
    if ch == 0 {
        return None;
    }

    let region = cel.surface.read_region(bounds);
    let mut pixels = Vec::with_capacity(pixel_count);
    let scale_x = w as f32 / tex_w as f32;
    let scale_y = h as f32 / tex_h as f32;
    let w_usize = w as usize;

    for ty in 0..tex_h {
        let dy = if tex_h == h as usize {
            i32::try_from(ty).unwrap_or(max_y)
        } else {
            ((ty as f32 + 0.5) * scale_y).floor() as i32
        }
        .clamp(0, max_y);
        let row_base = (dy as usize) * w_usize;
        for tx in 0..tex_w {
            let dx = if tex_w == w as usize {
                i32::try_from(tx).unwrap_or(max_x)
            } else {
                ((tx as f32 + 0.5) * scale_x).floor() as i32
            }
            .clamp(0, max_x);
            let base = (row_base + dx as usize) * ch;
            let alpha_f = if fmt.alpha { region.get(base + ch - 1).copied().unwrap_or(0.0) } else { 1.0 };
            let alpha = if alpha_f.is_finite() { (alpha_f.clamp(0.0, 1.0) * 255.0 + 0.5) as u8 } else { 0 };
            pixels.push(Color32::from_rgba_unmultiplied(tint[0], tint[1], tint[2], alpha));
        }
    }
    Some(egui::ColorImage::new([tex_w, tex_h], pixels))
}

fn cache_handle(ctx: &egui::Context) -> Arc<Mutex<OnionTextureCache>> {
    let cache_id = egui::Id::unique("photocraft-onion-skin-lru-cache");
    ctx.data_mut(|d| Arc::clone(d.get_temp_mut_or_default::<Arc<Mutex<OnionTextureCache>>>(cache_id)))
}

fn get_or_upload_cel_texture(
    ctx: &egui::Context,
    doc: &Document,
    layer_id: LayerId,
    cel_id: CelId,
    cel: &Cel,
    tint: [u8; 3],
) -> Option<(DRect, egui::TextureId)> {
    let cel_hash = crate::surface_fingerprint(&cel.surface);
    let key = OnionCacheKey { layer_id: layer_id.0, cel_id: cel_id.0, cel_hash, tint };
    let cache = cache_handle(ctx);

    {
        let mut guard = cache.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(hit) = guard.lookup(&key) {
            return hit;
        }
    }

    let bounds = cel.surface.content_bounds().intersect(&doc.bounds());
    let payload = if bounds.is_empty() {
        CachedCelTexture::Empty
    } else if let Some(image) = build_tinted_cel_image(cel, bounds, tint) {
        let name = format!("onion-{}-{}-{:x}-{:02x}{:02x}{:02x}", layer_id.0, cel_id.0, cel_hash, tint[0], tint[1], tint[2]);
        let texture = ctx.load_texture(name, image, egui::TextureOptions::LINEAR);
        CachedCelTexture::Ready { bounds, texture }
    } else {
        CachedCelTexture::Empty
    };

    let mut guard = cache.lock().unwrap_or_else(PoisonError::into_inner);
    guard.insert(key, payload)
}

fn paint_cel_quad(
    painter: &egui::Painter,
    xf: &ViewXform,
    doc: &Document,
    onion: &OnionSkinSettings,
    bounds: DRect,
    tex: egui::TextureId,
    opacity: f32,
) {
    let alpha = if opacity.is_finite() { (opacity.clamp(0.0, 1.0) * 255.0 + 0.5) as u8 } else { 0 };
    if alpha == 0 {
        return;
    }
    let corners = [
        (bounds.x0 as f32, bounds.y0 as f32),
        (bounds.x1 as f32, bounds.y0 as f32),
        (bounds.x1 as f32, bounds.y1 as f32),
        (bounds.x0 as f32, bounds.y1 as f32),
    ];
    let uvs = [pos2(0.0, 0.0), pos2(1.0, 0.0), pos2(1.0, 1.0), pos2(0.0, 1.0)];
    let color = Color32::from_white_alpha(alpha);
    let mut mesh = Mesh::with_texture(tex);
    for ((cx, cy), uv) in corners.into_iter().zip(uvs) {
        let (dx, dy) = shift_trace_point(cx, cy, doc, onion);
        mesh.vertices.push(egui::epaint::Vertex { pos: xf.to_screen(dx, dy), uv, color });
    }
    mesh.add_triangle(0, 1, 2);
    mesh.add_triangle(0, 2, 3);
    painter.add(egui::Shape::mesh(mesh));
}

#[allow(clippy::too_many_arguments)]
fn paint_direction(
    ctx: &egui::Context,
    painter: &egui::Painter,
    xf: &ViewXform,
    doc: &Document,
    onion: &OnionSkinSettings,
    layer_id: LayerId,
    video: &VideoData,
    cur_frame: usize,
    cur_cid: CelId,
    forward: bool,
) {
    let (on_flags, opacities, tint) = if forward {
        (&onion.after_on, &onion.after_opacity, onion.color_after)
    } else {
        (&onion.before_on, &onion.before_opacity, onion.color_before)
    };
    let steps = resolve_steps(video, cur_frame, onion.mode, forward, 10);
    // Draw farthest ghosts first so closer steps stack visually in front.
    for (slot, cid) in steps.into_iter().rev() {
        let Some(&slot_on) = on_flags.get(slot) else { continue };
        let Some(&opacity) = opacities.get(slot) else { continue };
        if !slot_on || !opacity.is_finite() || opacity <= 0.01 {
            continue;
        }
        if cid == cur_cid && !onion.shift_trace_enabled {
            continue;
        }
        let Some(cel) = video.cel(cid) else { continue };
        let linked_temp: Option<Cel> = if let (Some(idx), Some(seq)) = (cel.linked_index, video.linked.as_ref()) {
            let f = doc.pixel_format();
            let target_fmt = photocraft_color::PixelFormat::new(f.mode, f.sample, true);
            let div = photocraft_engine::linked_seq_cache::preview_divisor();
            let Some(surface) = photocraft_engine::linked_seq_cache::lookup_cached(seq, idx, doc.size, target_fmt, div) else {
                continue;
            };
            Some(Cel { surface, label: cel.label, kind: cel.kind, linked_index: None })
        } else {
            None
        };
        let effective_cel = linked_temp.as_ref().unwrap_or(cel);
        if let Some((bounds, tex)) = get_or_upload_cel_texture(ctx, doc, layer_id, cid, effective_cel, tint) {
            paint_cel_quad(painter, xf, doc, onion, bounds, tex, opacity);
        }
    }
}

fn paint_shift_trace_guide(painter: &egui::Painter, ctx: &egui::Context, xf: &ViewXform, doc: &Document, onion: &OnionSkinSettings) {
    let t = Tokens::get(ctx);
    let w = doc.size.width as f32;
    let h = doc.size.height as f32;
    let corners = [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)];
    let pts: Vec<Pos2> = corners
        .into_iter()
        .map(|(x, y)| {
            let (sx, sy) = shift_trace_point(x, y, doc, onion);
            xf.to_screen(sx, sy)
        })
        .collect();
    let stroke = Stroke::new(1.25, t.accent);
    for idx in 0..4 {
        let next = if idx == 3 { 0 } else { idx + 1 };
        if let (Some(&a), Some(&b)) = (pts.get(idx), pts.get(next)) {
            painter.line_segment([a, b], stroke);
        }
    }
    let (px, py) = shift_trace_point(w * 0.5, h * 0.5, doc, onion);
    let center = xf.to_screen(px, py);
    painter.line_segment([center - egui::vec2(7.0, 0.0), center + egui::vec2(7.0, 0.0)], stroke);
    painter.line_segment([center - egui::vec2(0.0, 7.0), center + egui::vec2(0.0, 7.0)], stroke);
}

/// Paints active before/after onion skins over the canvas composite for both CPU and GPU pipelines.
pub fn paint(app: &PhotocraftApp, ctx: &egui::Context, painter: &egui::Painter, xf: &ViewXform, doc: &Document, _shown_area: DRect) {
    let onion = &app.ui.timeline.onion;
    if !onion.enabled {
        return;
    }
    let Some(tl) = &doc.timeline else { return };

    for (path, _, layer) in doc.walk() {
        let Some(video) = &layer.video else { continue };
        if video.is_empty() || !doc.shown_at(&path) || onion.muted_layers.contains(&layer.id.0) {
            continue;
        }
        let cur_frame = tl.current.min(video.len() - 1);
        let cur_cid = video.cel_at(cur_frame).unwrap_or(CelId::EMPTY);
        paint_direction(ctx, painter, xf, doc, onion, layer.id, video, cur_frame, cur_cid, false);
        paint_direction(ctx, painter, xf, doc, onion, layer.id, video, cur_frame, cur_cid, true);
    }

    if onion.shift_trace_enabled && onion.shift_trace_editing {
        paint_shift_trace_guide(painter, ctx, xf, doc, onion);
    }
}

/// Intercepts canvas pointer strokes while `Move Ghost on Canvas` (`shift_trace_editing`) is active
/// so dragging translates (or Alt/Shift-dragging rotates) the shifted onion skin without painting.
pub fn handle_canvas_input(
    app: &mut PhotocraftApp,
    ctx: &egui::Context,
    response: &egui::Response,
    xf: &ViewXform,
    mods: egui::Modifiers,
) -> bool {
    if !shift_trace_editing_active(app) {
        return false;
    }
    let dragging = response.dragged_by(PointerButton::Primary);
    if response.hovered() || dragging {
        ctx.set_cursor_icon(if dragging { CursorIcon::Grabbing } else { CursorIcon::Move });
    }
    if dragging {
        let delta = response.drag_delta();
        let onion = &mut app.ui.timeline.onion;
        if mods.alt || mods.shift {
            let mut next_deg = if onion.shift_rotation_deg.is_finite() { onion.shift_rotation_deg } else { 0.0 } + delta.x * 0.35;
            next_deg = ((next_deg + 180.0).rem_euclid(360.0)) - 180.0;
            onion.shift_rotation_deg = next_deg;
        } else {
            let zoom = if xf.zoom.is_finite() && xf.zoom > 1e-4 { xf.zoom } else { 1.0 };
            let doc_delta = xf.unmap_vec(delta) / zoom;
            if doc_delta.x.is_finite() && doc_delta.y.is_finite() {
                let ox = crate::timeline_ui::sanitize_shift_offset(onion.shift_offset[0]);
                let oy = crate::timeline_ui::sanitize_shift_offset(onion.shift_offset[1]);
                onion.shift_offset = [
                    crate::timeline_ui::sanitize_shift_offset(ox + doc_delta.x),
                    crate::timeline_ui::sanitize_shift_offset(oy + doc_delta.y),
                ];
            }
        }
        ctx.request_repaint();
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use photocraft_color::PixelFormat;
    use photocraft_raster::Surface;

    #[test]
    fn resolve_steps_respects_instances_frames_and_keys_modes() {
        let fmt = PixelFormat::RGBA8;
        let mut c1 = Cel::blank(fmt);
        c1.kind = CelKind::Key;
        let mut c2 = Cel::blank(fmt);
        c2.kind = CelKind::InBetween;
        let mut c3 = Cel::blank(fmt);
        c3.kind = CelKind::Breakdown;
        let mut c4 = Cel::blank(fmt);
        c4.kind = CelKind::Key;

        let (id1, id2, id3, id4) = (CelId(1), CelId(2), CelId(3), CelId(4));
        let exposure = vec![id1, id1, id2, CelId::EMPTY, id3, id3, id4, id4, CelId::EMPTY, CelId::EMPTY];
        let video = VideoData::from_cels(vec![Cel::blank(fmt), c1, c2, c3, c4], exposure, 12.0);

        // Standing on frame 4 (first hold of id3):
        // Instances before -> (0, id2), (1, id1)
        assert_eq!(resolve_steps(&video, 4, OnionStepMode::Instances, false, 10), vec![(0, id2), (1, id1)]);
        // Instances after -> (0, id4)
        assert_eq!(resolve_steps(&video, 4, OnionStepMode::Instances, true, 10), vec![(0, id4)]);

        // Frames mode preserves exact step-1 frame slots (skipping blank slots):
        // cur = 4 -> step 1 is frame 3 (EMPTY), step 2 is frame 2 (id2 -> slot 1), step 3 is frame 1 (id1 -> slot 2), step 4 is frame 0 (id1 -> slot 3)
        assert_eq!(resolve_steps(&video, 4, OnionStepMode::Frames, false, 10), vec![(1, id2), (2, id1), (3, id1)]);

        // KeysOnly skips InBetween(id2) and selects only CelKind::Key(id1) before and (id4) after:
        assert_eq!(resolve_steps(&video, 4, OnionStepMode::KeysOnly, false, 10), vec![(0, id1)]);
        assert_eq!(resolve_steps(&video, 4, OnionStepMode::KeysOnly, true, 10), vec![(0, id4)]);
    }

    #[test]
    fn cache_fingerprint_unchanged_for_neighbor_when_painting_current_cel() {
        let fmt = PixelFormat::RGBA8;
        let (id_before, id_current) = (CelId(1), CelId(2));
        let mut video = VideoData::from_cels(
            vec![Cel::blank(fmt), Cel::from_surface(Surface::new(fmt)), Cel::from_surface(Surface::new(fmt))],
            vec![id_before, id_current],
            12.0,
        );

        video.cel_mut(id_before).unwrap().surface.write_pixel(2, 2, &[1.0, 0.0, 0.0, 1.0]);
        let neighbor_hash_before = crate::surface_fingerprint(&video.cel(id_before).unwrap().surface);

        // Paint on current cel (which also increments video.epoch when edited in a command).
        video.cel_mut(id_current).unwrap().surface.write_pixel(5, 5, &[0.0, 1.0, 0.0, 1.0]);
        video.touch();

        let neighbor_hash_after = crate::surface_fingerprint(&video.cel(id_before).unwrap().surface);
        assert_eq!(neighbor_hash_before, neighbor_hash_after, "neighbor cel fingerprint must stay O(1) invariant when painting current cel");
    }

    #[test]
    fn shift_trace_point_handles_unbounded_offsets_scale_flips_and_nan_guardrails() {
        let doc = Document::new("t", photocraft_doc::Size::new(100, 100), photocraft_color::ColorMode::Rgb, photocraft_color::SampleType::U8);
        let mut onion = OnionSkinSettings {
            shift_trace_enabled: true,
            shift_offset: [1200.0, -900.0],
            shift_scale: 2.0,
            shift_flip_h: true,
            shift_flip_v: false,
            shift_rotation_deg: 0.0,
            ..Default::default()
        };
        // Point (60, 40) relative to center (50, 50) is (+10, -10).
        // Flip H + Scale 2x -> (-20, -20) -> center + offset -> (50 - 20 + 1200, 50 - 20 - 900) = (1230, -870).
        let (x, y) = shift_trace_point(60.0, 40.0, &doc, &onion);
        assert!((x - 1230.0).abs() < 1e-4 && (y + 870.0).abs() < 1e-4, "got ({x}, {y})");

        // Guardrail: NaN / Inf / 0.0 scale / huge offsets stay finite and clamped cleanly.
        onion.shift_offset = [f32::NAN, f32::INFINITY];
        onion.shift_scale = 0.0;
        onion.shift_rotation_deg = f32::NAN;
        onion.shift_flip_h = false;
        let (gx, gy) = shift_trace_point(70.0, 50.0, &doc, &onion);
        assert!(gx.is_finite() && gy.is_finite());
        // scale 0.0 clamps to 0.05 -> 50 + 20 * 0.05 = 51.0; Inf offset clamps to 100_000.0.
        assert!((gx - 51.0).abs() < 1e-4);
        assert!((gy - (50.0 + crate::timeline_ui::SHIFT_OFFSET_MAX)).abs() < 1e-2);
    }
}
