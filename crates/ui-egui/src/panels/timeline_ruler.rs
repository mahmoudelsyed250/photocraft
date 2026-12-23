//! Shared logarithmic zoom, `zoom_around_x` anchoring, and adaptive timecode LOD ruler/grid
//! used across SingleRow Timeline, Multi-Track Stack, Audio Studio, and Camera & Graph.

use egui::{Align2, CornerRadius, FontId, Pos2, Rect, Stroke, Vec2, pos2, vec2};

use crate::theme::Tokens;
use crate::timeline_ui::playhead_color;

pub(crate) const MIN_TIMELINE_PITCH: f32 = 0.002;
pub(crate) const MAX_TIMELINE_PITCH: f32 = 96.0;
#[cfg(test)]
pub(crate) const MAX_STRIP_PITCH: f32 = 48.0;
pub(crate) const DEFAULT_MIN_LABEL_PX: f32 = 84.0;
const MAX_RULER_FRAME: usize = 1_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RulerUnit {
    Frames,
    Seconds,
    Minutes,
    Hours,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RulerLod {
    pub major_step_frames: usize,
    pub minor_step_frames: usize,
    pub unit: RulerUnit,
}

pub(crate) struct RulerPaintParams {
    pub ruler_rect: Rect,
    pub content_x0: f32,
    pub p: f32,
    pub fps: f32,
    pub len: usize,
    pub cur: usize,
    pub work_start: usize,
    pub work_end: usize,
    pub draw_playhead_head: bool,
}

pub(crate) fn clamp_pitch_range(pitch: f32, min_p: f32, max_p: f32, fallback: f32) -> f32 {
    let lo = min_p.max(1e-4);
    let hi = max_p.max(lo);
    if pitch.is_finite() {
        pitch.clamp(lo, hi)
    } else {
        fallback.clamp(lo, hi)
    }
}

pub(crate) fn pitch_to_slider(pitch: f32, min_p: f32, max_p: f32) -> f32 {
    let lo = min_p.max(1e-4);
    let hi = max_p.max(lo + 1e-4);
    let p = clamp_pitch_range(pitch, lo, hi, lo);
    ((p / lo).ln() / (hi / lo).ln()).clamp(0.0, 1.0)
}

pub(crate) fn slider_to_pitch(t: f32, min_p: f32, max_p: f32) -> f32 {
    let lo = min_p.max(1e-4);
    let hi = max_p.max(lo + 1e-4);
    let u = if t.is_finite() { t.clamp(0.0, 1.0) } else { 0.5 };
    (lo * (hi / lo).powf(u)).clamp(lo, hi)
}

pub(crate) fn zoom_around_x(old_pitch: f32, new_pitch: f32, scroll_x: f32, anchor_local_x: f32) -> f32 {
    let old_p = if old_pitch.is_finite() { old_pitch.max(1e-4) } else { 1.0 };
    let new_p = if new_pitch.is_finite() { new_pitch.max(1e-4) } else { old_p };
    let sx = if scroll_x.is_finite() { scroll_x.max(0.0) } else { 0.0 };
    let ax = if anchor_local_x.is_finite() { anchor_local_x.max(0.0) } else { 0.0 };
    let frame_under = (sx + ax) / old_p;
    (frame_under * new_p - ax).max(0.0)
}

pub(crate) fn format_pitch(p: f32) -> String {
    if !p.is_finite() {
        "18px".to_string()
    } else if p < 0.01 {
        format!("{p:.3}px")
    } else if p < 0.1 {
        format!("{p:.2}px")
    } else if p < 1.0 {
        format!("{p:.1}px")
    } else {
        format!("{p:.0}px")
    }
}

pub(crate) fn consume_ctrl_zoom_factor(ui: &egui::Ui, target_rect: Rect) -> Option<(f32, Pos2)> {
    let hover = ui.input(|i| i.pointer.hover_pos())?;
    if !target_rect.contains(hover) {
        return None;
    }
    let ctrl_or_zoom = ui.input(|i| {
        i.modifiers.command
            || i.modifiers.ctrl
            || i.events.iter().any(|ev| matches!(ev, egui::Event::Zoom(_)))
    });
    if !ctrl_or_zoom {
        return None;
    }
    let (zd, fallback_dy) = ui.input_mut(|i| {
        let zd = i.zoom_delta();
        let mut dy = 0.0_f32;
        i.events.retain(|ev| match ev {
            egui::Event::MouseWheel { unit, delta, .. } => {
                let scale = match unit {
                    egui::MouseWheelUnit::Line => 1.0,
                    egui::MouseWheelUnit::Page => 4.0,
                    egui::MouseWheelUnit::Point => 0.04,
                };
                dy += (delta.y + delta.x) * scale;
                false
            }
            egui::Event::Zoom(z) => {
                if z.is_finite() && *z > 0.0 {
                    dy += (*z - 1.0) * 8.0;
                }
                false
            }
            _ => true,
        });
        i.smooth_scroll_delta = Vec2::ZERO;
        (zd, dy)
    });
    let factor = if zd.is_finite() && (zd - 1.0).abs() > 1e-4 {
        zd.clamp(0.4, 2.5)
    } else if fallback_dy.abs() > 1e-3 {
        1.15_f32.powf(fallback_dy.clamp(-6.0, 6.0))
    } else {
        1.0
    };
    Some((factor, hover))
}

pub(crate) fn consume_shift_wheel_x(ui: &egui::Ui) -> f32 {
    ui.input_mut(|i| {
        let dx = if i.smooth_scroll_delta.x.abs() > 0.01 {
            i.smooth_scroll_delta.x
        } else {
            i.smooth_scroll_delta.y
        };
        if dx.abs() > 0.01 {
            i.events.retain(|ev| !matches!(ev, egui::Event::MouseWheel { .. }));
            i.smooth_scroll_delta = Vec2::ZERO;
            dx
        } else {
            0.0
        }
    })
}

pub(crate) fn paint_zoom_link_button(ui: &mut egui::Ui, linked: &mut bool) -> egui::Response {
    let icon = if *linked { "link" } else { "unlink" };
    let tip = "Sync Zoom & Scroll across Timeline, Audio Studio & Camera Graph (Click to toggle)";
    let resp = crate::icons::button(ui, icon, 20.0, *linked, tip);
    if resp.clicked() {
        *linked = !*linked;
    }
    resp
}

pub(crate) fn clamp_render_scroll_x(shared_scroll_x: f32, max_sx: f32) -> f32 {
    let sx = if shared_scroll_x.is_finite() { shared_scroll_x.max(0.0) } else { 0.0 };
    let hi = if max_sx.is_finite() { max_sx.max(0.0) } else { 0.0 };
    sx.clamp(0.0, hi)
}

pub(crate) fn scroll_offset_changed_by_user(new_x: f32, applied_x: f32, actual_max_sx: f32) -> bool {
    let expected = clamp_render_scroll_x(applied_x, actual_max_sx);
    new_x.is_finite() && (new_x - expected).abs() > 0.5
}

pub(crate) fn compute_follow_scroll_x(
    cur_frame: usize,
    pitch: f32,
    cur_scroll_x: f32,
    visible_w: f32,
    max_scroll_x: f32,
) -> Option<f32> {
    if !pitch.is_finite() || pitch <= 0.0 || !visible_w.is_finite() || visible_w <= 0.0 {
        return None;
    }
    let sx = if cur_scroll_x.is_finite() { cur_scroll_x.max(0.0) } else { 0.0 };
    let max_sx = if max_scroll_x.is_finite() { max_scroll_x.max(0.0) } else { 0.0 };
    let ph_x = (cur_frame as f32 + 0.5) * pitch;
    let safe_lo = sx + 16.0;
    let safe_hi = sx + (visible_w - 16.0).max(16.0);
    if (safe_lo..=safe_hi).contains(&ph_x) {
        return None;
    }
    let target = (ph_x - 48.0).clamp(0.0, max_sx);
    ((target - sx).abs() > 0.5).then_some(target)
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ScrubEdgeParams {
    pub pointer_x: f32,
    pub vis_left: f32,
    pub vis_right: f32,
    pub scroll_x: f32,
    pub max_scroll_x: f32,
    pub pitch: f32,
    pub duration: usize,
    pub dt: f32,
}

pub(crate) fn scrub_frame_with_edge_scroll(p: ScrubEdgeParams) -> (usize, Option<f32>) {
    let safe_dur = p.duration.max(1);
    let safe_pitch = if p.pitch.is_finite() && p.pitch > 0.0 { p.pitch } else { 1.0 };
    let lo_x = if p.vis_left.is_finite() { p.vis_left } else { 0.0 };
    let hi_x = if p.vis_right.is_finite() { p.vis_right.max(lo_x) } else { lo_x };
    let cur_sx = if p.scroll_x.is_finite() { p.scroll_x.max(0.0) } else { 0.0 };
    let max_sx = if p.max_scroll_x.is_finite() { p.max_scroll_x.max(0.0) } else { 0.0 };
    let dt = if p.dt.is_finite() { p.dt.clamp(0.001, 0.05) } else { 0.016 };
    let ptr_x = if p.pointer_x.is_finite() { p.pointer_x } else { lo_x };

    let clamped_x = ptr_x.clamp(lo_x, hi_x);
    let edge_scrolled = if ptr_x > hi_x - 12.0 && cur_sx < max_sx {
        let overshoot = (ptr_x - (hi_x - 12.0)).max(0.0);
        let speed = (overshoot * 6.0).clamp(60.0, 720.0);
        let next = (cur_sx + speed * dt).clamp(0.0, max_sx);
        ((next - cur_sx).abs() > 1e-3).then_some(next)
    } else if ptr_x < lo_x + 12.0 && cur_sx > 0.0 {
        let overshoot = ((lo_x + 12.0) - ptr_x).max(0.0);
        let speed = (overshoot * 6.0).clamp(60.0, 720.0);
        let next = (cur_sx - speed * dt).clamp(0.0, max_sx);
        ((next - cur_sx).abs() > 1e-3).then_some(next)
    } else {
        None
    };

    let final_sx = edge_scrolled.unwrap_or(cur_sx);
    let target_frame = (((clamped_x - lo_x + final_sx) / safe_pitch).floor() as isize)
        .clamp(0, (safe_dur - 1) as isize) as usize;
    (target_frame, edge_scrolled)
}

pub(crate) fn paint_log_zoom_slider(
    ui: &mut egui::Ui,
    pitch: &mut f32,
    min_p: f32,
    max_p: f32,
    width: Option<f32>,
) -> egui::Response {
    let mut t_val = pitch_to_slider(*pitch, min_p, max_p);
    let mut slider = egui::Slider::new(&mut t_val, 0.0..=1.0)
        .show_value(false)
        .clamping(egui::SliderClamping::Always)
        .custom_formatter(|v, _| format_pitch(slider_to_pitch(v as f32, min_p, max_p)));
    if let Some(w) = width {
        ui.spacing_mut().slider_width = w;
    } else {
        slider = slider.trailing_fill(true);
    }
    let resp = ui.add(slider);
    if resp.changed() {
        *pitch = slider_to_pitch(t_val, min_p, max_p);
    }
    resp
}

pub(crate) fn compute_ruler_lod(p: f32, fps: f32, min_label_px: f32) -> RulerLod {
    let safe_p = if p.is_finite() { p.max(1e-4) } else { 1.0 };
    let safe_min_px = if min_label_px.is_finite() { min_label_px.max(24.0) } else { DEFAULT_MIN_LABEL_PX };
    let fps_i = if fps.is_finite() { fps.clamp(1.0, 1000.0).round() as usize } else { 24 };
    let min_frames = fps_i.saturating_mul(60);
    let hour_frames = min_frames.saturating_mul(60);

    let candidates: [(usize, usize, RulerUnit); 17] = [
        (1, 1, RulerUnit::Frames),
        (2, 1, RulerUnit::Frames),
        (5, 1, RulerUnit::Frames),
        (10, 2, RulerUnit::Frames),
        (fps_i, (fps_i / 4).max(1), RulerUnit::Seconds),
        (fps_i.saturating_mul(2), (fps_i / 2).max(1), RulerUnit::Seconds),
        (fps_i.saturating_mul(5), fps_i, RulerUnit::Seconds),
        (fps_i.saturating_mul(10), fps_i.saturating_mul(2), RulerUnit::Seconds),
        (fps_i.saturating_mul(30), fps_i.saturating_mul(5), RulerUnit::Seconds),
        (min_frames, fps_i.saturating_mul(10), RulerUnit::Minutes),
        (min_frames.saturating_mul(5), min_frames, RulerUnit::Minutes),
        (min_frames.saturating_mul(15), min_frames.saturating_mul(5), RulerUnit::Minutes),
        (min_frames.saturating_mul(30), min_frames.saturating_mul(5), RulerUnit::Minutes),
        (hour_frames, min_frames.saturating_mul(15), RulerUnit::Hours),
        (hour_frames.saturating_mul(2), min_frames.saturating_mul(30), RulerUnit::Hours),
        (hour_frames.saturating_mul(4), hour_frames, RulerUnit::Hours),
        (hour_frames.saturating_mul(6), hour_frames, RulerUnit::Hours),
    ];

    for (major, minor, unit) in candidates {
        if unit != RulerUnit::Frames && major <= 10 {
            continue;
        }
        if (major as f32) * safe_p >= safe_min_px {
            return RulerLod {
                major_step_frames: major.max(1),
                minor_step_frames: minor.clamp(1, major.max(1)),
                unit,
            };
        }
    }
    RulerLod {
        major_step_frames: hour_frames.saturating_mul(6).max(1),
        minor_step_frames: hour_frames.max(1),
        unit: RulerUnit::Hours,
    }
}

pub(crate) fn format_ruler_tick(frame: usize, fps: f32, lod: RulerLod) -> String {
    if lod.unit == RulerUnit::Frames {
        return (frame + 1).to_string();
    }
    let safe_fps = if fps.is_finite() { f64::from(fps.max(1e-3)) } else { 24.0 };
    let total_sec = (frame as f64 / safe_fps).round().max(0.0) as u64;
    let h = total_sec / 3600;
    let m = (total_sec % 3600) / 60;
    let s = total_sec % 60;
    if h > 0 || lod.unit == RulerUnit::Hours {
        format!("{h}:{m:02}:{s:02}")
    } else {
        format!("{m}:{s:02}")
    }
}

pub(crate) fn visible_tick_frames(first_vis: usize, last_vis: usize, step: usize) -> impl Iterator<Item = usize> {
    let s = step.max(1);
    let rem = first_vis % s;
    let start = if rem == 0 {
        first_vis
    } else {
        first_vis.saturating_add(s - rem)
    };
    (start..=last_vis).step_by(s)
}

fn paint_ruler_work_area(clipped: &egui::Painter, t: &Tokens, params: &RulerPaintParams) {
    let len = params.len.max(1);
    let sx0 = params.content_x0.max(params.ruler_rect.left());
    let sx1 = (params.content_x0 + len as f32 * params.p).min(params.ruler_rect.right());
    let ws = params.work_start.min(len - 1);
    let we = params.work_end.clamp(ws + 1, len);
    let cropped = ws > 0 || we < len;
    if cropped && sx1 > sx0 {
        let scene_rect = Rect::from_min_max(pos2(sx0, params.ruler_rect.top()), pos2(sx1, params.ruler_rect.bottom()));
        clipped.rect_filled(scene_rect, CornerRadius::ZERO, t.card.gamma_multiply(0.72));
    }
    let wx0 = (params.content_x0 + ws as f32 * params.p).max(params.ruler_rect.left());
    let wx1 = (params.content_x0 + we as f32 * params.p).min(params.ruler_rect.right());
    if wx1 > wx0 {
        let work_rect = Rect::from_min_max(pos2(wx0, params.ruler_rect.top()), pos2(wx1, params.ruler_rect.bottom()));
        clipped.rect_filled(work_rect, CornerRadius::ZERO, t.card);
        if cropped {
            let bar = Rect::from_min_max(pos2(wx0, params.ruler_rect.top()), pos2(wx1, params.ruler_rect.top() + 2.0));
            clipped.rect_filled(bar, CornerRadius::ZERO, t.accent_border);
        }
    }
    let scene_end_x = params.content_x0 + len as f32 * params.p;
    if (params.ruler_rect.left()..=params.ruler_rect.right()).contains(&scene_end_x) {
        clipped.line_segment(
            [pos2(scene_end_x, params.ruler_rect.top()), pos2(scene_end_x, params.ruler_rect.bottom())],
            Stroke::new(1.0, t.card_border),
        );
    }
}

fn paint_minor_ruler_ticks(clipped: &egui::Painter, t: &Tokens, params: &RulerPaintParams, lod: RulerLod, first: usize, last: usize) {
    if lod.minor_step_frames >= lod.major_step_frames || (lod.minor_step_frames as f32) * params.p < 10.0 {
        return;
    }
    let rect = params.ruler_rect;
    let in_scene = Stroke::new(1.0, t.card_border.gamma_multiply(0.55));
    let past_scene = Stroke::new(1.0, t.card_border.gamma_multiply(0.32));
    for f in visible_tick_frames(first, last, lod.minor_step_frames) {
        let x = params.content_x0 + (f as f32 + 0.5) * params.p;
        let stroke = if f < params.len { in_scene } else { past_scene };
        clipped.line_segment([pos2(x, rect.bottom() - 4.0), pos2(x, rect.bottom())], stroke);
    }
}

fn paint_ruler_ticks_and_labels(
    clipped: &egui::Painter,
    t: &Tokens,
    params: &RulerPaintParams,
    first: usize,
    last: usize,
    cur_x_center: f32,
) {
    let lod = compute_ruler_lod(params.p, params.fps, DEFAULT_MIN_LABEL_PX);
    let rect = params.ruler_rect;
    let font = FontId::monospace(9.5);
    paint_minor_ruler_ticks(clipped, t, params, lod, first, last);

    let major_in = Stroke::new(1.0, t.card_border);
    let major_out = Stroke::new(1.0, t.card_border.gamma_multiply(0.55));
    let label_out = t.text_dim.gamma_multiply(0.55);
    let mut last_label_right = f32::NEG_INFINITY;
    for f in visible_tick_frames(first, last, lod.major_step_frames) {
        let x = params.content_x0 + (f as f32 + 0.5) * params.p;
        let in_scene = f < params.len;
        clipped.line_segment([pos2(x, rect.bottom() - 7.0), pos2(x, rect.bottom())], if in_scene { major_in } else { major_out });
        if (x - cur_x_center).abs() < 34.0 || x < last_label_right + 12.0 {
            continue;
        }
        let text = format_ruler_tick(f, params.fps, lod);
        let align = if x - rect.left() < 18.0 { Align2::LEFT_CENTER } else { Align2::CENTER_CENTER };
        let tx = if align == Align2::LEFT_CENTER { rect.left() + 3.0 } else { x };
        let ty = rect.top() + (rect.height() - 4.0) * 0.5;
        clipped.text(pos2(tx, ty), align, &text, font.clone(), if in_scene { t.text_dim } else { label_out });
        last_label_right = tx + (text.len() as f32 * 5.6);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CacheBarRun {
    pub start: usize,
    pub end: usize,
    pub tier: crate::canvas::playback_cache::FrameCacheTier,
}

pub(crate) fn collect_cache_bar_runs(
    first_vis: usize,
    last_vis: usize,
    p: f32,
    mut tier_at: impl FnMut(usize) -> crate::canvas::playback_cache::FrameCacheTier,
) -> Vec<CacheBarRun> {
    use crate::canvas::playback_cache::FrameCacheTier;

    if first_vis > last_vis || !p.is_finite() || p <= 0.0 {
        return Vec::new();
    }
    let step = (1.5 / p.max(1e-4)).floor().max(1.0) as usize;
    let mut runs: Vec<CacheBarRun> = Vec::new();
    let mut f = first_vis;
    loop {
        let end = f.saturating_add(step).min(last_vis.saturating_add(1));
        let tier = tier_at(f);
        if tier != FrameCacheTier::None {
            if let Some(prev) = runs.last_mut().filter(|r| r.tier == tier && r.end >= f) {
                prev.end = end;
            } else {
                runs.push(CacheBarRun { start: f, end, tier });
            }
        }
        if end > last_vis || f >= last_vis {
            break;
        }
        f = end;
    }
    runs
}

pub(crate) fn paint_ruler_cache_bar(
    painter: &egui::Painter,
    ruler_rect: Rect,
    content_x0: f32,
    p: f32,
    runs: &[CacheBarRun],
) {
    use crate::canvas::playback_cache::FrameCacheTier;

    if runs.is_empty() || ruler_rect.width() <= 0.0 || !p.is_finite() || p <= 0.0 {
        return;
    }
    let clipped = painter.with_clip_rect(ruler_rect);
    let y1 = (ruler_rect.bottom() - 1.0).max(ruler_rect.top());
    let y0 = (y1 - 2.0).max(ruler_rect.top());
    let ram_color = egui::Color32::from_rgb(72, 214, 114);
    let disk_color = egui::Color32::from_rgb(56, 178, 172);
    for run in runs {
        let color = match run.tier {
            FrameCacheTier::RamGpu => ram_color,
            FrameCacheTier::Disk => disk_color,
            FrameCacheTier::None => continue,
        };
        let x0 = (content_x0 + run.start as f32 * p).max(ruler_rect.left());
        let x1 = (content_x0 + run.end as f32 * p).min(ruler_rect.right()).max(x0 + 1.0);
        if x1 > ruler_rect.left() && x0 < ruler_rect.right() {
            clipped.rect_filled(Rect::from_min_max(pos2(x0, y0), pos2(x1, y1)), CornerRadius::ZERO, color);
        }
    }
}

pub(crate) fn paint_ruler_playhead_head(
    painter: &egui::Painter,
    t: &Tokens,
    ruler_rect: Rect,
    content_x0: f32,
    p: f32,
    cur: usize,
) {
    if ruler_rect.width() <= 0.0 || ruler_rect.height() <= 0.0 || !p.is_finite() || p <= 0.0 {
        return;
    }
    let first = (((ruler_rect.left() - content_x0) / p).floor().max(0.0) as usize).min(MAX_RULER_FRAME);
    let last = (((ruler_rect.right() - content_x0) / p).ceil().max(0.0) as usize).min(MAX_RULER_FRAME);
    if !(first..=last).contains(&cur) {
        return;
    }
    let clipped = painter.with_clip_rect(ruler_rect);
    let cur_x = content_x0 + (cur as f32 + 0.5) * p;
    let half_w = 5.0_f32.min(p.max(8.0) * 0.45).max(3.0);
    let top_y = (ruler_rect.bottom() - 6.0).max(ruler_rect.top() + 2.0);
    clipped.add(egui::Shape::convex_polygon(
        vec![pos2(cur_x - half_w, top_y), pos2(cur_x + half_w, top_y), pos2(cur_x, ruler_rect.bottom())],
        playhead_color(t),
        Stroke::NONE,
    ));
}

pub(crate) fn paint_adaptive_ruler(painter: &egui::Painter, t: &Tokens, params: &RulerPaintParams) {
    let rect = params.ruler_rect;
    if rect.width() <= 0.0 || rect.height() <= 0.0 || !params.p.is_finite() || params.p <= 0.0 {
        return;
    }
    let clipped = painter.with_clip_rect(rect);
    clipped.rect_filled(rect, CornerRadius::ZERO, t.chrome);
    paint_ruler_work_area(&clipped, t, params);

    let first = (((rect.left() - params.content_x0) / params.p).floor().max(0.0) as usize).min(MAX_RULER_FRAME);
    let last = (((rect.right() - params.content_x0) / params.p).ceil().max(0.0) as usize).min(MAX_RULER_FRAME);
    let cur_x = params.content_x0 + (params.cur as f32 + 0.5) * params.p;

    paint_ruler_ticks_and_labels(&clipped, t, params, first, last, cur_x);

    if (first..=last).contains(&params.cur) {
        let cur_txt = (params.cur + 1).to_string();
        let pill_w = (cur_txt.len() as f32 * 6.0 + 8.0).max(params.p.min(28.0)).min(44.0);
        let pill = Rect::from_center_size(pos2(cur_x, rect.center().y), vec2(pill_w, (rect.height() - 2.0).max(8.0)));
        clipped.rect_filled(pill, CornerRadius::from(2.0), t.accent_soft);
        clipped.text(pos2(cur_x, rect.center().y - 1.0), Align2::CENTER_CENTER, cur_txt, FontId::monospace(9.5), t.accent_text);
        if params.draw_playhead_head {
            paint_ruler_playhead_head(&clipped, t, rect, params.content_x0, params.p, params.cur);
        }
    }
    painter.line_segment([rect.left_bottom(), rect.right_bottom()], Stroke::new(1.0, t.card_border));
}

pub(crate) fn paint_adaptive_grid(
    painter: &egui::Painter,
    t: &Tokens,
    rect: Rect,
    content_x0: f32,
    p: f32,
    fps: f32,
    vis_range: std::ops::RangeInclusive<usize>,
) {
    if !p.is_finite() || p <= 0.0 || rect.width() <= 0.0 {
        return;
    }
    let first_vis = (((rect.left() - content_x0) / p).floor().max(0.0) as usize).min(MAX_RULER_FRAME);
    let last_vis = (((rect.right() - content_x0) / p).ceil().max(0.0) as usize).min(MAX_RULER_FRAME);
    if first_vis > last_vis {
        return;
    }
    let scene_end = *vis_range.end();
    let lod = compute_ruler_lod(p, fps, DEFAULT_MIN_LABEL_PX);
    if lod.minor_step_frames < lod.major_step_frames && (lod.minor_step_frames as f32) * p >= 14.0 {
        let minor_in = Stroke::new(1.0, t.card_border.gamma_multiply(0.24));
        let minor_out = Stroke::new(1.0, t.card_border.gamma_multiply(0.13));
        for f in visible_tick_frames(first_vis, last_vis, lod.minor_step_frames) {
            let x = content_x0 + f as f32 * p;
            if (rect.left()..=rect.right()).contains(&x) {
                painter.line_segment([pos2(x, rect.top()), pos2(x, rect.bottom())], if f <= scene_end { minor_in } else { minor_out });
            }
        }
    }
    let major_in = Stroke::new(1.0, t.card_border.gamma_multiply(0.48));
    let major_out = Stroke::new(1.0, t.card_border.gamma_multiply(0.26));
    for f in visible_tick_frames(first_vis, last_vis, lod.major_step_frames) {
        let x = content_x0 + f as f32 * p;
        if (rect.left()..=rect.right()).contains(&x) {
            painter.line_segment([pos2(x, rect.top()), pos2(x, rect.bottom())], if f <= scene_end { major_in } else { major_out });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_zoom_slider_roundtrip_and_bounds() {
        assert_eq!(MIN_TIMELINE_PITCH, 0.002);
        for (min_p, max_p) in [(MIN_TIMELINE_PITCH, MAX_STRIP_PITCH), (MIN_TIMELINE_PITCH, MAX_TIMELINE_PITCH)] {
            assert!((pitch_to_slider(min_p, min_p, max_p) - 0.0).abs() < 1e-5);
            assert!((pitch_to_slider(max_p, min_p, max_p) - 1.0).abs() < 1e-5);
            for sample in [0.002_f32, 0.005, 0.02, 0.1, 0.5, 1.0, 4.0, 18.0, 48.0, max_p] {
                let s = pitch_to_slider(sample, min_p, max_p);
                let back = slider_to_pitch(s, min_p, max_p);
                assert!((back - sample).abs() / sample < 1e-4, "roundtrip {sample} -> {s} -> {back}");
            }
            assert!(slider_to_pitch(f32::NAN, min_p, max_p).is_finite());
        }
        assert_eq!(format_pitch(0.002), "0.002px");
        assert_eq!(format_pitch(0.005), "0.005px");
        assert_eq!(format_pitch(0.02), "0.02px");
    }

    #[test]
    fn zoom_around_x_keeps_anchor_frame_fixed() {
        let old_p = 12.0_f32;
        let new_p = 24.0_f32;
        let scroll_x = 120.0_f32;
        let anchor_x = 180.0_f32;
        let frame_before = (scroll_x + anchor_x) / old_p;
        let new_scroll = zoom_around_x(old_p, new_p, scroll_x, anchor_x);
        let frame_after = (new_scroll + anchor_x) / new_p;
        assert!((frame_before - frame_after).abs() < 1e-4);
        assert_eq!(zoom_around_x(18.0, 0.002, 5.0, 100.0), 0.0);
    }

    #[test]
    fn adaptive_ruler_lod_progresses_from_frames_to_hours() {
        let near = compute_ruler_lod(32.0, 24.0, 84.0);
        assert_eq!((near.unit, near.major_step_frames), (RulerUnit::Frames, 5));

        let mid = compute_ruler_lod(4.0, 24.0, 84.0);
        assert_eq!((mid.unit, mid.major_step_frames), (RulerUnit::Seconds, 24));

        let far = compute_ruler_lod(0.25, 24.0, 84.0);
        assert_eq!(far.unit, RulerUnit::Seconds);
        assert_eq!(far.major_step_frames, 720);

        let very_far = compute_ruler_lod(0.02, 24.0, 84.0);
        assert_eq!(very_far.unit, RulerUnit::Minutes);
        assert_eq!(very_far.major_step_frames, 7200);

        let one_hr = compute_ruler_lod(0.002, 24.0, 84.0);
        assert_eq!(one_hr.unit, RulerUnit::Hours);
        assert_eq!(one_hr.major_step_frames, 86_400);

        let two_hr = compute_ruler_lod(0.02, 1.0, 84.0);
        assert_eq!(two_hr.unit, RulerUnit::Hours);
        assert_eq!(two_hr.major_step_frames, 7200);

        let four_hr = compute_ruler_lod(0.01, 1.0, 84.0);
        assert_eq!(four_hr.unit, RulerUnit::Hours);
        assert_eq!(four_hr.major_step_frames, 14_400);

        let six_hr = compute_ruler_lod(0.004, 1.0, 84.0);
        assert_eq!(six_hr.unit, RulerUnit::Hours);
        assert_eq!(six_hr.major_step_frames, 21_600);
    }

    #[test]
    fn format_ruler_tick_formats_frames_seconds_minutes_hours() {
        let frame_lod = RulerLod { major_step_frames: 1, minor_step_frames: 1, unit: RulerUnit::Frames };
        assert_eq!(format_ruler_tick(0, 24.0, frame_lod), "1");
        assert_eq!(format_ruler_tick(23, 24.0, frame_lod), "24");

        let sec_lod = RulerLod { major_step_frames: 120, minor_step_frames: 24, unit: RulerUnit::Seconds };
        assert_eq!(format_ruler_tick(0, 24.0, sec_lod), "0:00");
        assert_eq!(format_ruler_tick(120, 24.0, sec_lod), "0:05");
        assert_eq!(format_ruler_tick(1440, 24.0, sec_lod), "1:00");
        assert_eq!(format_ruler_tick(86_400, 24.0, sec_lod), "1:00:00");

        let hr_lod = RulerLod { major_step_frames: 86_400, minor_step_frames: 21_600, unit: RulerUnit::Hours };
        assert_eq!(format_ruler_tick(86_400, 24.0, hr_lod), "1:00:00");
    }

    #[test]
    fn visible_tick_frames_is_bounded_on_100k_frames() {
        let lod = compute_ruler_lod(0.02, 24.0, 84.0);
        let ticks: Vec<usize> = visible_tick_frames(0, 99_999, lod.major_step_frames).collect();
        assert!(!ticks.is_empty() && ticks.len() <= 30, "got {} ticks", ticks.len());
        assert_eq!(ticks[0], 0);
        assert!(ticks.iter().all(|t| t.is_multiple_of(lod.major_step_frames)));

        let ultra_far = compute_ruler_lod(MIN_TIMELINE_PITCH, 24.0, 84.0);
        let far_ticks: Vec<usize> = visible_tick_frames(0, 600_000, ultra_far.major_step_frames).collect();
        assert!(!far_ticks.is_empty() && far_ticks.len() <= 20, "got {} ticks", far_ticks.len());
    }

    #[test]
    fn follow_scroll_is_width_independent_and_clamped() {
        // Inside safe visible margin -> None.
        assert_eq!(compute_follow_scroll_x(5, 20.0, 0.0, 420.0, 2000.0), None);
        // Offscreen frame produces identical deterministic offset regardless of panel width.
        let narrow = compute_follow_scroll_x(40, 20.0, 0.0, 420.0, 2000.0);
        let wide = compute_follow_scroll_x(40, 20.0, 0.0, 960.0, 2000.0);
        let expected = Some((40.5 * 20.0) - 48.0);
        assert_eq!(narrow, expected);
        assert_eq!(wide, expected);
        // Clamped to 0.0 and max_scroll_x, and returns None when already clamped at target.
        assert_eq!(compute_follow_scroll_x(0, 20.0, 100.0, 400.0, 2000.0), Some(0.0));
        assert_eq!(compute_follow_scroll_x(0, 20.0, 0.0, 400.0, 2000.0), None);
        assert_eq!(compute_follow_scroll_x(200, 20.0, 0.0, 400.0, 1200.0), Some(1200.0));
        assert_eq!(compute_follow_scroll_x(200, 20.0, 1200.0, 400.0, 1200.0), None);
        // Invalid inputs return None safely.
        assert_eq!(compute_follow_scroll_x(10, 0.0, 0.0, 400.0, 1000.0), None);
        assert_eq!(compute_follow_scroll_x(10, 20.0, 0.0, 0.0, 1000.0), None);
    }

    #[test]
    fn scrub_frame_clamps_pointer_and_edge_scrolls_with_dt() {
        // Interior pointer: no edge scroll, exact frame under pointer.
        let (f_mid, sx_mid) = scrub_frame_with_edge_scroll(ScrubEdgeParams {
            pointer_x: 250.0,
            vis_left: 100.0,
            vis_right: 500.0,
            scroll_x: 0.0,
            max_scroll_x: 2000.0,
            pitch: 20.0,
            duration: 500,
            dt: 0.016,
        });
        assert_eq!(f_mid, 7);
        assert_eq!(sx_mid, None);

        // Far past right edge: pointer is clamped to vis_right (no 200 -> 320 jump) + dt clamped to 0.05.
        let (f_right, sx_right) = scrub_frame_with_edge_scroll(ScrubEdgeParams {
            pointer_x: 1200.0,
            vis_left: 100.0,
            vis_right: 500.0,
            scroll_x: 100.0,
            max_scroll_x: 2000.0,
            pitch: 20.0,
            duration: 500,
            dt: 0.5,
        });
        let expected_sx = 100.0 + 720.0 * 0.05;
        assert_eq!(sx_right, Some(expected_sx));
        assert_eq!(f_right, ((400.0 + expected_sx) / 20.0).floor() as usize);

        // Left edge overshoot scrolls left and clamps at 0.0.
        let (f_left, sx_left) = scrub_frame_with_edge_scroll(ScrubEdgeParams {
            pointer_x: 0.0,
            vis_left: 100.0,
            vis_right: 500.0,
            scroll_x: 10.0,
            max_scroll_x: 2000.0,
            pitch: 20.0,
            duration: 500,
            dt: 0.05,
        });
        assert_eq!(sx_left, Some(0.0));
        assert_eq!(f_left, 0);
    }

    #[test]
    fn collect_cache_bar_runs_coalesces_tiers_and_bounds_work_on_100k_frames() {
        use crate::canvas::playback_cache::FrameCacheTier;

        let runs = collect_cache_bar_runs(0, 11, 10.0, |f| match f {
            0..=2 | 7..=8 => FrameCacheTier::RamGpu,
            3..=4 | 9..=10 => FrameCacheTier::Disk,
            _ => FrameCacheTier::None,
        });
        assert_eq!(
            runs,
            [
                CacheBarRun { start: 0, end: 3, tier: FrameCacheTier::RamGpu },
                CacheBarRun { start: 3, end: 5, tier: FrameCacheTier::Disk },
                CacheBarRun { start: 7, end: 9, tier: FrameCacheTier::RamGpu },
                CacheBarRun { start: 9, end: 11, tier: FrameCacheTier::Disk },
            ]
        );

        let mut samples = 0usize;
        let big = collect_cache_bar_runs(0, 99_999, 0.01, |f| {
            samples += 1;
            if (f / 5_000).is_multiple_of(2) {
                FrameCacheTier::RamGpu
            } else {
                FrameCacheTier::Disk
            }
        });
        assert!(samples < 1_000, "sampling must stay O(visible pixels), got {samples}");
        assert!(!big.is_empty() && big.len() <= 30, "expected bounded coalesced runs, got {}", big.len());
    }
}
