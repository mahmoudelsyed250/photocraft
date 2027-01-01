//! Light Table (Onion Skin 10..1 | 0 | 1..10) & Shift & Trace post-composite canvas overlay.
//!
//! Renders neighbor cels from visible video layers on top of either the CPU or GPU canvas composite
//! using an O(1) cel-tile-pointer LRU texture cache (`128` entries) that does not invalidate when
//! painting on the current active cel.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use egui::{Color32, CursorIcon, Mesh, PointerButton, Pos2, Stroke, pos2};
use photocraft_doc::{Cel, CelId, CelKind, Document, LayerId, ResolvedVideoFrame, VideoData, VideoLoopMode};
use photocraft_geom::Rect as DRect;

use super::view_xform::ViewXform;
use crate::PhotocraftApp;
use crate::theme::Tokens;
use crate::timeline_ui::{OnionDisplayMode, OnionSkinSettings, OnionStepMode};

const MAX_CACHE_ENTRIES: usize = 128;
const MAX_ONION_TEX_SIDE: usize = 2048;
const PINNED_TINT: [u8; 3] = [46, 204, 113];
const PINNED_OPACITY: f32 = 0.38;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct OnionCacheKey {
    layer_id: u64,
    cel_id: u32,
    cel_hash: u64,
    tint: [u8; 3],
    display_mode: OnionDisplayMode,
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

/// Resolves up to `max_steps` `(slot_index, frame_index, CelId)` targets before or after `current`
/// according to `mode`. `slot_index` is in `0..max_steps` (`0` = step 1 closest to current).
pub(crate) fn resolve_steps_with_frames(
    video: &VideoData,
    current: usize,
    mode: OnionStepMode,
    forward: bool,
    max_steps: usize,
) -> Vec<(usize, usize, CelId)> {
    let len = video.len();
    let limit = max_steps.min(10);
    if len == 0 || limit == 0 {
        return Vec::new();
    }
    if let Some(loop_steps) = resolve_loop_steps_with_frames(video, current, mode, forward, limit) {
        return loop_steps;
    }
    let cur = current.min(len - 1);
    match mode {
        OnionStepMode::Frames => resolve_frame_steps(video, cur, len, forward, limit),
        OnionStepMode::Instances => resolve_cel_steps(video, cur, len, forward, limit, false),
        OnionStepMode::KeysOnly => resolve_cel_steps(video, cur, len, forward, limit, true),
    }
}

#[derive(Clone, Copy)]
struct ActiveLoopCursor {
    mode: VideoLoopMode,
    from: usize,
    span_len: usize,
    cycle_len: usize,
    pos: usize,
    cur_src: usize,
}

impl ActiveLoopCursor {
    fn from_video(video: &VideoData, current: usize) -> Option<Self> {
        if !video.live_loop.is_active() || video.is_empty() {
            return None;
        }
        let last_idx = video.len() - 1;
        let from = video.live_loop.from.min(last_idx);
        let to = video.live_loop.to.clamp(from, last_idx);
        let span_len = to - from + 1;
        let cur_src = match video.resolve_frame(current) {
            ResolvedVideoFrame::Looped { source, .. } => source,
            ResolvedVideoFrame::Direct(src) if (from..=to).contains(&src) => src,
            _ => return None,
        };
        let cycle_len = match video.live_loop.mode {
            VideoLoopMode::Off => return None,
            VideoLoopMode::Loop => span_len,
            VideoLoopMode::PingPong => {
                if span_len <= 1 {
                    1
                } else {
                    (span_len - 1).saturating_mul(2)
                }
            }
        };
        let loop_start = from.saturating_add(video.live_loop.start_offset);
        let pos = match video.live_loop.mode {
            VideoLoopMode::Loop | VideoLoopMode::Off => cur_src.saturating_sub(from) % cycle_len.max(1),
            VideoLoopMode::PingPong => {
                if cycle_len <= 1 {
                    0
                } else if current >= loop_start {
                    (current - loop_start) % cycle_len
                } else {
                    cur_src.saturating_sub(from)
                }
            }
        };
        Some(Self { mode: video.live_loop.mode, from, span_len, cycle_len, pos, cur_src })
    }

    fn source_at_offset(self, step: usize, forward: bool) -> usize {
        if self.cycle_len <= 1 {
            return self.from;
        }
        let step_mod = step % self.cycle_len;
        let next_pos = if forward {
            (self.pos + step_mod) % self.cycle_len
        } else {
            (self.pos + self.cycle_len - step_mod) % self.cycle_len
        };
        match self.mode {
            VideoLoopMode::Loop | VideoLoopMode::Off => self.from + next_pos,
            VideoLoopMode::PingPong => {
                let half = self.span_len - 1;
                if next_pos <= half {
                    self.from + next_pos
                } else {
                    self.from + (self.cycle_len - next_pos)
                }
            }
        }
    }
}

fn resolve_loop_steps_with_frames(
    video: &VideoData,
    current: usize,
    mode: OnionStepMode,
    forward: bool,
    limit: usize,
) -> Option<Vec<(usize, usize, CelId)>> {
    let cursor = ActiveLoopCursor::from_video(video, current)?;
    let max_walk = cursor.cycle_len.saturating_sub(1);
    if max_walk == 0 {
        return Some(Vec::new());
    }
    let out = match mode {
        OnionStepMode::Frames => resolve_loop_frame_steps(video, cursor, forward, limit.min(max_walk)),
        OnionStepMode::Instances => resolve_loop_cel_steps(video, cursor, forward, limit, max_walk, false),
        OnionStepMode::KeysOnly => resolve_loop_cel_steps(video, cursor, forward, limit, max_walk, true),
    };
    Some(out)
}

fn resolve_loop_frame_steps(
    video: &VideoData,
    cursor: ActiveLoopCursor,
    forward: bool,
    max_step: usize,
) -> Vec<(usize, usize, CelId)> {
    let mut out = Vec::with_capacity(max_step);
    for step in 1..=max_step {
        let src = cursor.source_at_offset(step, forward);
        if src == cursor.cur_src {
            continue;
        }
        if let Some(cid) = video.cel_at(src)
            && !cid.is_empty()
        {
            out.push((step - 1, src, cid));
        }
    }
    out
}

fn resolve_loop_cel_steps(
    video: &VideoData,
    cursor: ActiveLoopCursor,
    forward: bool,
    limit: usize,
    max_walk: usize,
    keys_only: bool,
) -> Vec<(usize, usize, CelId)> {
    let mut out = Vec::with_capacity(limit);
    let cur_cid = video.cel_at(cursor.cur_src).unwrap_or(CelId::EMPTY);
    let mut in_current_hold = !cur_cid.is_empty();
    let mut last_emitted: Option<CelId> = None;

    for step in 1..=max_walk {
        if out.len() >= limit {
            break;
        }
        let src = cursor.source_at_offset(step, forward);
        if src == cursor.cur_src {
            continue;
        }
        let cid = video.cel_at(src).unwrap_or(CelId::EMPTY);
        if cid.is_empty() {
            in_current_hold = false;
            continue;
        }
        if in_current_hold && cid == cur_cid {
            continue;
        }
        in_current_hold = false;
        if cid == cur_cid || last_emitted == Some(cid) {
            continue;
        }
        last_emitted = Some(cid);
        if keys_only && !video.cel(cid).is_some_and(|cel| cel.kind == CelKind::Key) {
            continue;
        }
        out.push((out.len(), src, cid));
    }
    out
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
    resolve_steps_with_frames(video, current, mode, forward, max_steps)
        .into_iter()
        .map(|(slot, _, cid)| (slot, cid))
        .collect()
}

fn resolve_frame_steps(video: &VideoData, cur: usize, len: usize, forward: bool, limit: usize) -> Vec<(usize, usize, CelId)> {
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
            out.push((step - 1, frame, cid));
        }
    }
    out
}

fn resolve_cel_steps(video: &VideoData, cur: usize, len: usize, forward: bool, limit: usize, keys_only: bool) -> Vec<(usize, usize, CelId)> {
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
        out.push((out.len(), frame, cid));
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

#[inline]
fn shade_onion_pixel(sample: &[f32], ch: usize, has_alpha: bool, tint: [u8; 3], display_mode: OnionDisplayMode) -> Color32 {
    let alpha_f = if has_alpha { sample.get(ch - 1).copied().unwrap_or(0.0) } else { 1.0 };
    let a = if alpha_f.is_finite() { alpha_f.clamp(0.0, 1.0) } else { 0.0 };
    if a <= 0.0 {
        return Color32::TRANSPARENT;
    }
    let color_ch = if has_alpha { ch.saturating_sub(1) } else { ch };
    let clamp01 = |v: f32| if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
    let r = clamp01(sample.first().copied().unwrap_or(0.0));
    let (g, b, luma) = if color_ch >= 3 {
        let g = clamp01(sample.get(1).copied().unwrap_or(r));
        let b = clamp01(sample.get(2).copied().unwrap_or(r));
        let luma = (0.2126 * r + 0.7152 * g + 0.0722 * b).clamp(0.0, 1.0);
        (g, b, luma)
    } else {
        (r, r, r)
    };
    match display_mode {
        OnionDisplayMode::SmartTint => {
            let lift = luma * 0.88;
            let inv = 1.0 - lift;
            let out_r = (f32::from(tint[0]) * inv + 255.0 * lift + 0.5).clamp(0.0, 255.0) as u8;
            let out_g = (f32::from(tint[1]) * inv + 255.0 * lift + 0.5).clamp(0.0, 255.0) as u8;
            let out_b = (f32::from(tint[2]) * inv + 255.0 * lift + 0.5).clamp(0.0, 255.0) as u8;
            let out_a = (a * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            Color32::from_rgba_unmultiplied(out_r, out_g, out_b, out_a)
        }
        OnionDisplayMode::Original => {
            let out_r = (r * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            let out_g = (g * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            let out_b = (b * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            let out_a = (a * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            Color32::from_rgba_unmultiplied(out_r, out_g, out_b, out_a)
        }
        OnionDisplayMode::DropWhite => {
            let eff_a = (a * (1.0 - luma)).clamp(0.0, 1.0);
            let out_a = (eff_a * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            Color32::from_rgba_unmultiplied(tint[0], tint[1], tint[2], out_a)
        }
    }
}

fn build_onion_cel_image(cel: &Cel, bounds: DRect, tint: [u8; 3], display_mode: OnionDisplayMode) -> Option<egui::ColorImage> {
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
    let mut pixels = vec![Color32::TRANSPARENT; pixel_count];
    let scale_x = w as f32 / tex_w as f32;
    let scale_y = h as f32 / tex_h as f32;
    let w_usize = w as usize;
    let has_alpha = fmt.alpha;

    let fill_row = |(ty, row): (usize, &mut [Color32])| {
        let dy = if tex_h == h as usize {
            i32::try_from(ty).unwrap_or(max_y)
        } else {
            ((ty as f32 + 0.5) * scale_y).floor() as i32
        }
        .clamp(0, max_y);
        let row_base = (dy as usize) * w_usize;
        for (tx, dst) in row.iter_mut().enumerate() {
            let dx = if tex_w == w as usize {
                i32::try_from(tx).unwrap_or(max_x)
            } else {
                ((tx as f32 + 0.5) * scale_x).floor() as i32
            }
            .clamp(0, max_x);
            let base = (row_base + dx as usize) * ch;
            let sample = region.get(base..base + ch).unwrap_or(&[]);
            *dst = shade_onion_pixel(sample, ch, has_alpha, tint, display_mode);
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        pixels.par_chunks_mut(tex_w).enumerate().for_each(fill_row);
    }
    #[cfg(target_arch = "wasm32")]
    {
        pixels.chunks_mut(tex_w).enumerate().for_each(fill_row);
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
    display_mode: OnionDisplayMode,
) -> Option<(DRect, egui::TextureId)> {
    let cel_hash = crate::surface_fingerprint(&cel.surface);
    let cache_tint = if display_mode == OnionDisplayMode::Original { [0, 0, 0] } else { tint };
    let key = OnionCacheKey { layer_id: layer_id.0, cel_id: cel_id.0, cel_hash, tint: cache_tint, display_mode };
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
    } else if let Some(image) = build_onion_cel_image(cel, bounds, tint, display_mode) {
        let mode_tag = match display_mode {
            OnionDisplayMode::SmartTint => "st",
            OnionDisplayMode::Original => "orig",
            OnionDisplayMode::DropWhite => "dw",
        };
        let name = format!(
            "onion-{}-{}-{:x}-{}-{:02x}{:02x}{:02x}",
            layer_id.0, cel_id.0, cel_hash, mode_tag, cache_tint[0], cache_tint[1], cache_tint[2]
        );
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

enum EffectiveCel<'a> {
    Borrowed(&'a Cel),
    Owned(Cel),
}

impl EffectiveCel<'_> {
    fn as_cel(&self) -> &Cel {
        match self {
            Self::Borrowed(c) => c,
            Self::Owned(c) => c,
        }
    }
}

fn resolve_effective_cel<'a>(doc: &Document, video: &'a VideoData, cid: CelId) -> Option<EffectiveCel<'a>> {
    let cel = video.cel(cid)?;
    if let (Some(idx), Some(seq)) = (cel.linked_index, video.linked.as_ref()) {
        let f = doc.pixel_format();
        let target_fmt = photocraft_color::PixelFormat::new(f.mode, f.sample, true);
        let div = photocraft_engine::linked_seq_cache::preview_divisor();
        let surface = photocraft_engine::linked_seq_cache::lookup_cached(seq, idx, doc.size, target_fmt, div)?;
        return Some(EffectiveCel::Owned(Cel { surface, label: cel.label, kind: cel.kind, linked_index: None }));
    }
    Some(EffectiveCel::Borrowed(cel))
}

#[allow(clippy::too_many_arguments)]
fn paint_pinned_frames(
    ctx: &egui::Context,
    painter: &egui::Painter,
    xf: &ViewXform,
    doc: &Document,
    onion: &OnionSkinSettings,
    layer_id: LayerId,
    video: &VideoData,
    cur_cid: CelId,
    master: f32,
) {
    let eff_opacity = PINNED_OPACITY * master;
    if !eff_opacity.is_finite() || eff_opacity <= 0.005 {
        return;
    }
    for pin in &onion.pinned_frames {
        if !pin.enabled || pin.frame >= video.len() {
            continue;
        }
        let Some(cid) = video.cel_at(pin.frame) else { continue };
        if cid.is_empty() || (cid == cur_cid && !onion.shift_trace_enabled) {
            continue;
        }
        let Some(effective_cel) = resolve_effective_cel(doc, video, cid) else { continue };
        if let Some((bounds, tex)) = get_or_upload_cel_texture(ctx, doc, layer_id, cid, effective_cel.as_cel(), PINNED_TINT, onion.display_mode) {
            paint_cel_quad(painter, xf, doc, onion, bounds, tex, eff_opacity);
        }
    }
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
    master: f32,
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
        let eff_opacity = opacity * master;
        if !slot_on || !opacity.is_finite() || opacity <= 0.01 || !eff_opacity.is_finite() || eff_opacity <= 0.005 {
            continue;
        }
        if cid == cur_cid && !onion.shift_trace_enabled {
            continue;
        }
        let Some(effective_cel) = resolve_effective_cel(doc, video, cid) else { continue };
        if let Some((bounds, tex)) = get_or_upload_cel_texture(ctx, doc, layer_id, cid, effective_cel.as_cel(), tint, onion.display_mode) {
            paint_cel_quad(painter, xf, doc, onion, bounds, tex, eff_opacity);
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
    if !onion.enabled || (app.ui.timeline.playing && onion.hide_on_play) {
        return;
    }
    let Some(tl) = &doc.timeline else { return };
    let master = crate::timeline_ui::sanitize_master_opacity(onion.master_opacity);
    if master <= 0.005 {
        if onion.shift_trace_enabled && onion.shift_trace_editing {
            paint_shift_trace_guide(painter, ctx, xf, doc, onion);
        }
        return;
    }
    let active_layer_id = if onion.active_layer_only {
        app.session.active().and_then(|st| st.active_layer)
    } else {
        None
    };

    for (path, _, layer) in doc.walk() {
        let Some(video) = &layer.video else { continue };
        if video.is_empty() || !doc.shown_at(&path) || onion.muted_layers.contains(&layer.id.0) {
            continue;
        }
        if onion.active_layer_only && active_layer_id != Some(layer.id) {
            continue;
        }
        let cur_frame = if video.live_loop.is_active() { tl.current } else { tl.current.min(video.len() - 1) };
        let cur_cid = video.effective_cel_at(cur_frame).unwrap_or(CelId::EMPTY);
        paint_pinned_frames(ctx, painter, xf, doc, onion, layer.id, video, cur_cid, master);
        paint_direction(ctx, painter, xf, doc, onion, layer.id, video, cur_frame, cur_cid, false, master);
        paint_direction(ctx, painter, xf, doc, onion, layer.id, video, cur_frame, cur_cid, true, master);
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

    #[test]
    fn onion_display_modes_preserve_detail_on_opaque_cels_and_drop_white_paper() {
        let mut surf = Surface::new(PixelFormat::RGBA8);
        surf.write_pixel(0, 0, &[0.0, 0.0, 0.0, 1.0]);
        surf.write_pixel(1, 0, &[128.0 / 255.0, 128.0 / 255.0, 128.0 / 255.0, 1.0]);
        surf.write_pixel(2, 0, &[1.0, 1.0, 1.0, 1.0]);
        let cel = Cel::from_surface(surf);
        let bounds = DRect::new(0, 0, 3, 1);
        let tint = [235, 65, 55];

        let smart = build_onion_cel_image(&cel, bounds, tint, OnionDisplayMode::SmartTint).expect("smart tint image");
        let [s_ink, s_mid, s_white] = [smart.pixels[0], smart.pixels[1], smart.pixels[2]];
        assert_eq!(s_ink, Color32::from_rgba_unmultiplied(235, 65, 55, 255));
        assert_eq!(s_mid.a(), 255);
        assert_eq!(s_white.a(), 255);
        assert!(s_mid.g() > s_ink.g() && s_mid.b() > s_ink.b(), "mid-gray must lift above dark ink");
        assert!(s_white.g() > s_mid.g() && s_white.b() > s_mid.b(), "white must lift above mid-gray");
        assert_ne!(s_ink, s_white, "SmartTint must preserve tonal detail on opaque cels");

        let orig = build_onion_cel_image(&cel, bounds, tint, OnionDisplayMode::Original).expect("original image");
        assert_eq!(orig.pixels[0], Color32::from_rgba_unmultiplied(0, 0, 0, 255));
        assert_eq!(orig.pixels[1], Color32::from_rgba_unmultiplied(128, 128, 128, 255));
        assert_eq!(orig.pixels[2], Color32::from_rgba_unmultiplied(255, 255, 255, 255));

        let drop_w = build_onion_cel_image(&cel, bounds, tint, OnionDisplayMode::DropWhite).expect("drop white image");
        assert_eq!(drop_w.pixels[0], Color32::from_rgba_unmultiplied(235, 65, 55, 255));
        assert!(drop_w.pixels[1].a() > 0 && drop_w.pixels[1].a() < 255);
        assert_eq!(drop_w.pixels[2].a(), 0, "pure white paper must become fully transparent in DropWhite mode");
    }

    #[test]
    fn resolve_steps_with_frames_returns_exact_frame_indices_and_pinned_frames_dedup() {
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

        assert_eq!(
            resolve_steps_with_frames(&video, 4, OnionStepMode::Instances, false, 10),
            [(0, 2, id2), (1, 1, id1)]
        );
        assert_eq!(
            resolve_steps_with_frames(&video, 4, OnionStepMode::Instances, true, 10),
            [(0, 6, id4)]
        );
        assert_eq!(
            resolve_steps_with_frames(&video, 4, OnionStepMode::Frames, false, 10),
            [(1, 2, id2), (2, 1, id1), (3, 0, id1)]
        );
        assert_eq!(
            resolve_steps_with_frames(&video, 4, OnionStepMode::KeysOnly, false, 10),
            [(0, 1, id1)]
        );
        assert_eq!(
            resolve_steps_with_frames(&video, 4, OnionStepMode::KeysOnly, true, 10),
            [(0, 6, id4)]
        );

        let mut onion = OnionSkinSettings::default();
        assert_eq!(onion.display_mode, OnionDisplayMode::SmartTint);
        assert!(onion.hide_on_play);
        assert!((onion.master_opacity - 1.0).abs() < 1e-6);
        assert_eq!(crate::timeline_ui::sanitize_master_opacity(f32::NAN), 1.0);
        assert_eq!(crate::timeline_ui::sanitize_master_opacity(-0.5), 0.0);
        assert_eq!(crate::timeline_ui::sanitize_master_opacity(2.5), 1.0);
        assert!((crate::timeline_ui::sanitize_master_opacity(0.65) - 0.65).abs() < 1e-6);

        onion.toggle_pin_frame(1);
        onion.toggle_pin_frame(4);
        onion.toggle_pin_frame(9);
        onion.toggle_pin_frame(12);
        assert_eq!(onion.pinned_frames.len(), 3, "pinned_frames must cap at 3 unique pins");
        assert_eq!(
            onion.pinned_frames.iter().map(|p| (p.frame, p.enabled)).collect::<Vec<_>>(),
            [(1, true), (4, true), (9, true)]
        );

        onion.toggle_pin_frame(4);
        assert_eq!(onion.pinned_frames.len(), 3, "re-toggling existing pin must not duplicate");
        assert!(!onion.pinned_frames[1].enabled);

        onion.remove_pin_frame(4);
        onion.toggle_pin_frame(12);
        assert_eq!(
            onion.pinned_frames.iter().map(|p| (p.frame, p.enabled)).collect::<Vec<_>>(),
            [(1, true), (9, true), (12, true)]
        );
    }

    #[test]
    fn onion_skin_wraps_around_live_loop_boundaries() {
        use photocraft_doc::{VideoLoop, VideoLoopMode};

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
        let exposure = vec![id1, id2, id3, id4, CelId::EMPTY, CelId::EMPTY, CelId::EMPTY, CelId::EMPTY];
        let mut video = VideoData::from_cels(vec![Cel::blank(fmt), c1, c2, c3, c4], exposure, 12.0);
        video.live_loop = VideoLoop {
            mode: VideoLoopMode::Loop,
            from: 0,
            to: 3,
            repeats: None,
            start_offset: 0,
            after_end: photocraft_doc::VideoLoopAfterEnd::HoldLast,
        };

        // Loop: standing on last loop frame (3, id4), forward wraps to 0 (id1), 1 (id2), 2 (id3) and never self-ghosts id4!
        assert_eq!(
            resolve_steps_with_frames(&video, 3, OnionStepMode::Frames, true, 10),
            [(0, 0, id1), (1, 1, id2), (2, 2, id3)]
        );
        // Standing on first loop frame (0, id1), backward wraps to 3 (id4), 2 (id3), 1 (id2).
        assert_eq!(
            resolve_steps_with_frames(&video, 0, OnionStepMode::Frames, false, 10),
            [(0, 3, id4), (1, 2, id3), (2, 1, id2)]
        );
        // Standing on looped echo frame 7 (maps to source 3, id4): Instances wraps to id1, id2, id3.
        assert_eq!(
            resolve_steps_with_frames(&video, 7, OnionStepMode::Instances, true, 10),
            [(0, 0, id1), (1, 1, id2), (2, 2, id3)]
        );
        // KeysOnly standing on frame 3 (id4 Key) wraps forward to frame 0 (id1 Key) only (no self-ghosting id4).
        assert_eq!(
            resolve_steps_with_frames(&video, 3, OnionStepMode::KeysOnly, true, 10),
            [(0, 0, id1)]
        );
        // KeysOnly standing on frame 0 (id1 Key) wraps backward to frame 3 (id4 Key).
        assert_eq!(
            resolve_steps_with_frames(&video, 0, OnionStepMode::KeysOnly, false, 10),
            [(0, 3, id4)]
        );

        // PingPong (0..=3 -> cycle 0, 1, 2, 3, 2, 1, cycle_len = 6):
        // Standing on turnaround peak frame 3 (id4): forward reverses to 2 (id3), 1 (id2), 0 (id1), 1 (id2), 2 (id3) — never id4!
        video.live_loop.mode = VideoLoopMode::PingPong;
        let pp_fwd = resolve_steps_with_frames(&video, 3, OnionStepMode::Frames, true, 3);
        assert_eq!(pp_fwd, [(0, 2, id3), (1, 1, id2), (2, 0, id1)]);
        // Standing on frame 0 (id1): backward reverses to 1 (id2), 2 (id3), 3 (id4) — never id1!
        let pp_back = resolve_steps_with_frames(&video, 0, OnionStepMode::Frames, false, 3);
        assert_eq!(pp_back, [(0, 1, id2), (1, 2, id3), (2, 3, id4)]);
        // Instances on PingPong at frame 3 (id4): forward visits id3, id2, id1 without self-ghosting id4.
        let pp_inst = resolve_steps_with_frames(&video, 3, OnionStepMode::Instances, true, 10);
        assert!(pp_inst.iter().all(|&(_, _, cid)| cid != id4), "must never self-ghost current cel");
        assert_eq!(&pp_inst[..3], &[(0, 2, id3), (1, 1, id2), (2, 0, id1)]);
        // KeysOnly on PingPong at frame 3 (id4 Key) finds frame 0 (id1 Key).
        assert_eq!(resolve_steps_with_frames(&video, 3, OnionStepMode::KeysOnly, true, 10), [(0, 0, id1)]);
    }
}
