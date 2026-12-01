//! Canvas 2D Camera Viewfinder overlay, live Camera View projection, and canvas pan drag.

use egui::{Color32, CornerRadius, PointerButton, Pos2, Rect, Stroke, pos2, vec2};
use photocraft_doc::Document;
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::{ViewXform, fit_view};
use crate::state::View;
use crate::theme::Tokens;

/// Computes the temporary Camera View viewport and aperture rect when `camera_view_active` is on.
pub(crate) fn effective_camera_view(app: &PhotocraftApp, doc: &Document, rect: Rect, ppp: f32, aspect: f32) -> Option<(View, Rect)> {
    if !app.ui.timeline.camera_view_active {
        return None;
    }
    let tl = doc.timeline.as_ref()?;
    let cam = tl.camera.as_ref().filter(|c| c.enabled)?;
    let mut pose = cam.eval_at(tl.current);
    if let Some((dx, dy)) = app.ui.timeline.camera_drag_preview {
        pose.x += dx;
        pose.y += dy;
    }
    let mut fit = View::default();
    let area = vec2((rect.width() * 0.92).max(32.0), (rect.height() * 0.92).max(32.0));
    fit_view(&mut fit, doc, area, ppp, aspect);
    let aperture_w = (doc.size.width.max(1) as f32) * (fit.zoom * if aspect.is_finite() && aspect > 0.0 { aspect } else { 1.0 }) / ppp;
    let aperture_h = (doc.size.height.max(1) as f32) * fit.zoom / ppp;
    let aperture = Rect::from_center_size(rect.center(), vec2(aperture_w, aperture_h));

    let mut cam_view = fit;
    cam_view.zoom = (cam_view.zoom * pose.zoom).clamp(0.01, 256.0);
    cam_view.center = [doc.size.width as f32 * 0.5 + pose.x, doc.size.height as f32 * 0.5 + pose.y];
    cam_view.rotation = -pose.rotation;
    Some((cam_view, aperture))
}

/// Applies temporary Camera View override for this frame and returns `(preview_aperture, saved_view)`.
pub(crate) fn begin_camera_view(
    app: &PhotocraftApp,
    doc: &Document,
    rect: Rect,
    ppp: f32,
    aspect: f32,
    view: &mut View,
) -> (Option<Rect>, View) {
    let saved = view.clone();
    let Some((cam_v, aperture)) = effective_camera_view(app, doc, rect, ppp, aspect) else {
        return (None, saved);
    };
    *view = cam_v;
    (Some(aperture), saved)
}

/// Paints studio matte over Canvas View aperture and restores user viewport without clobbering it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn finish_camera_view(
    app: &mut PhotocraftApp,
    painter: &egui::Painter,
    rect: Rect,
    ctx: &egui::Context,
    idx: usize,
    primary: bool,
    aperture: Option<Rect>,
    saved: View,
    view: View,
) -> View {
    let Some(ap) = aperture else {
        return view;
    };
    paint_camera_aperture_matte(painter, rect, ap, &crate::theme::Tokens::get(ctx));
    if primary && let Some(slot) = app.ui.views.get_mut(idx) {
        *slot = saved.clone();
    }
    saved
}

/// Paints the dark studio matte surrounding the Camera View aperture.
pub(crate) fn paint_camera_aperture_matte(painter: &egui::Painter, canvas_rect: Rect, aperture: Rect, t: &Tokens) {
    let ap = aperture.intersect(canvas_rect);
    let matte = Color32::from_black_alpha(155);
    if ap.top() > canvas_rect.top() {
        painter.rect_filled(Rect::from_min_max(canvas_rect.min, pos2(canvas_rect.right(), ap.top())), CornerRadius::ZERO, matte);
    }
    if ap.bottom() < canvas_rect.bottom() {
        painter.rect_filled(Rect::from_min_max(pos2(canvas_rect.left(), ap.bottom()), canvas_rect.max), CornerRadius::ZERO, matte);
    }
    if ap.left() > canvas_rect.left() {
        painter.rect_filled(Rect::from_min_max(pos2(canvas_rect.left(), ap.top()), pos2(ap.left(), ap.bottom())), CornerRadius::ZERO, matte);
    }
    if ap.right() < canvas_rect.right() {
        painter.rect_filled(Rect::from_min_max(pos2(ap.right(), ap.top()), pos2(canvas_rect.right(), ap.bottom())), CornerRadius::ZERO, matte);
    }
    painter.rect_stroke(ap, CornerRadius::ZERO, Stroke::new(1.5, t.accent), egui::StrokeKind::Outside);
    let tag_rect = Rect::from_min_size(ap.left_top() + vec2(6.0, 6.0), vec2(74.0, 16.0));
    painter.rect_filled(tag_rect, CornerRadius::from(3.0), t.accent_soft);
    painter.text(tag_rect.center(), egui::Align2::CENTER_CENTER, "CAM VIEW", egui::FontId::monospace(9.5), t.accent_text);
}

/// Paints the 2D Camera Viewfinder rectangle, center crosshair, and zoom readout on the canvas.
pub(crate) fn paint_viewfinder_overlay(app: &PhotocraftApp, painter: &egui::Painter, xf: &ViewXform, doc: &Document, t: &Tokens) {
    if app.ui.timeline.camera_view_active || !app.ui.timeline.camera_overlay_visible {
        return;
    }
    let Some(tl) = &doc.timeline else { return };
    let Some(cam) = tl.camera.as_ref().filter(|c| c.enabled) else { return };
    let mut pose = cam.eval_at(tl.current);
    if let Some((dx, dy)) = app.ui.timeline.camera_drag_preview {
        pose.x += dx;
        pose.y += dy;
    }
    let pts: [Pos2; 4] = pose.viewport_corners(doc.size).map(|[x, y]| xf.to_screen(x as f32, y as f32));
    let stroke_col = if app.ui.timeline.camera_edit_on_canvas { t.accent_text } else { t.accent };
    let stroke = Stroke::new(1.5, stroke_col);
    for i in 0..4 {
        painter.line_segment([pts[i], pts[(i + 1) % 4]], stroke);
    }
    let center = pos2((pts[0].x + pts[2].x) * 0.5, (pts[0].y + pts[2].y) * 0.5);
    painter.line_segment([center - vec2(6.0, 0.0), center + vec2(6.0, 0.0)], stroke);
    painter.line_segment([center - vec2(0.0, 6.0), center + vec2(0.0, 6.0)], stroke);

    let badge = Rect::from_min_size(pts[0] + vec2(4.0, 4.0), vec2(66.0, 15.0));
    painter.rect_filled(badge, CornerRadius::from(3.0), t.card);
    painter.rect_stroke(badge, CornerRadius::from(3.0), Stroke::new(1.0, stroke_col), egui::StrokeKind::Inside);
    painter.text(
        badge.center(),
        egui::Align2::CENTER_CENTER,
        format!("CAM {:.2}x", pose.zoom),
        egui::FontId::monospace(9.0),
        t.accent_text,
    );
}

/// Captures primary canvas drag to pan the active 2D camera and commit a keyframe on release.
pub(crate) fn handle_camera_canvas_drag(app: &mut PhotocraftApp, ctx: &egui::Context, response: &egui::Response, xf: &ViewXform) -> bool {
    if !app.ui.timeline.camera_edit_on_canvas || app.ui.timeline.camera_view_active {
        app.ui.timeline.camera_drag_preview = None;
        return false;
    }
    let Some((cur, base_pose)) = app.session.active().and_then(|st| {
        let tl = st.doc.timeline.as_ref()?;
        let cam = tl.camera.as_ref().filter(|c| c.enabled)?;
        Some((tl.current, cam.eval_at(tl.current)))
    }) else {
        app.ui.timeline.camera_drag_preview = None;
        return false;
    };

    if response.dragged_by(PointerButton::Primary) {
        let delta = xf.unmap_vec(response.drag_delta()) / xf.zoom.max(1e-4);
        if delta.is_finite() {
            let prev = app.ui.timeline.camera_drag_preview.unwrap_or((0.0, 0.0));
            app.ui.timeline.camera_drag_preview = Some((prev.0 - delta.x, prev.1 - delta.y));
        }
        ctx.set_cursor_icon(egui::CursorIcon::Grabbing);
        return true;
    }
    if response.drag_stopped()
        && let Some((dx, dy)) = app.ui.timeline.camera_drag_preview.take()
    {
        let nx = base_pose.x + dx;
        let ny = base_pose.y + dy;
        let _ = app.run("animation.camera.setKey", json!({ "frame": cur, "x": nx, "y": ny }));
        return true;
    }
    if response.hovered() {
        ctx.set_cursor_icon(egui::CursorIcon::Move);
    }
    app.ui.timeline.camera_drag_preview.is_some()
}
