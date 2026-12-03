//! Interactive 2D Camera canvas gizmos, zoom-independent hit-testing, non-jumping Pivot anchor,
//! safe area guides, and top-center `CAMERA EDIT MODE` status bar.

use std::f64::consts::{PI, TAU};

use egui::{Color32, CornerRadius, CursorIcon, Modifiers, PointerButton, Pos2, Rect, Sense, Stroke, pos2, vec2};
use photocraft_doc::camera::{MAX_CAMERA_OFFSET, MAX_CAMERA_ROTATION, MAX_CAMERA_ZOOM, MIN_CAMERA_ZOOM, pivot_zoom_rotate_offset};
use photocraft_doc::{CameraPose, CameraSafeGuides, CameraTrack, Document};
use photocraft_engine::CameraChannelLocks;
use serde_json::json;

use super::camera_overlay::{active_camera_for_edit, active_camera_for_preview, effective_edit_pose};
use crate::PhotocraftApp;
use crate::canvas::ViewXform;
use crate::theme::Tokens;

const PIVOT_HIT_PX: f32 = 12.0;
const CORNER_HIT_PX: f32 = 10.0;
const ROTATE_EDGE_HIT_PX: f32 = 22.0;
const ROTATE_CORNER_HIT_PX: f32 = 28.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CameraGizmoHandle {
    Pivot,
    CornerZoom(usize),
    OuterRotate,
    MoveBody,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CameraDragSnapshot {
    pub camera_id: u64,
    pub frame: usize,
    pub handle: CameraGizmoHandle,
    pub start_pose: CameraPose,
    pub current_pose: CameraPose,
    pub start_pivot_doc: [f64; 2],
    pub start_pointer_doc: [f64; 2],
    pub moved: bool,
}

fn default_pivot_doc(doc: &Document, pose: CameraPose) -> [f64; 2] {
    [f64::from(doc.size.width.max(1)) * 0.5 + f64::from(pose.x), f64::from(doc.size.height.max(1)) * 0.5 + f64::from(pose.y)]
}

fn bilerp_quad(pts: [Pos2; 4], u: f32, v: f32) -> Pos2 {
    let top = pts[0].lerp(pts[1], u);
    let bot = pts[3].lerp(pts[2], u);
    top.lerp(bot, v)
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

/// Strict zoom-independent logical-px hit test: `Pivot -> Corner Zoom -> Outer Rotate -> Move Body`.
pub(crate) fn hit_test_gizmo(pointer_scr: Pos2, corners_scr: [Pos2; 4], pivot_scr: Pos2) -> Option<CameraGizmoHandle> {
    if pointer_scr.distance(pivot_scr) <= PIVOT_HIT_PX {
        return Some(CameraGizmoHandle::Pivot);
    }
    for (idx, &corner) in corners_scr.iter().enumerate() {
        if pointer_scr.distance(corner) <= CORNER_HIT_PX {
            return Some(CameraGizmoHandle::CornerZoom(idx));
        }
    }
    let inside = point_in_convex_quad(pointer_scr, corners_scr);
    if !inside {
        let min_edge = (0..4).map(|i| dist_to_segment(pointer_scr, corners_scr[i], corners_scr[(i + 1) % 4])).fold(f32::INFINITY, f32::min);
        let min_corner = corners_scr.iter().map(|&c| pointer_scr.distance(c)).fold(f32::INFINITY, f32::min);
        if min_edge <= ROTATE_EDGE_HIT_PX || min_corner <= ROTATE_CORNER_HIT_PX {
            return Some(CameraGizmoHandle::OuterRotate);
        }
        return None;
    }
    Some(CameraGizmoHandle::MoveBody)
}

fn paint_dashed_line(painter: &egui::Painter, a: Pos2, b: Pos2, stroke: Stroke) {
    let d = b - a;
    let len = d.length();
    if len <= 1.0 {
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

fn paint_quad_safe_guides(painter: &egui::Painter, pts: [Pos2; 4], guides: CameraSafeGuides, t: &Tokens) {
    let action_stroke = Stroke::new(1.0, t.accent_text.gamma_multiply(0.55));
    let sub_stroke = Stroke::new(1.0, Color32::from_white_alpha(120));
    if guides.action_safe {
        let q = [bilerp_quad(pts, 0.05, 0.05), bilerp_quad(pts, 0.95, 0.05), bilerp_quad(pts, 0.95, 0.95), bilerp_quad(pts, 0.05, 0.95)];
        for i in 0..4 {
            painter.line_segment([q[i], q[(i + 1) % 4]], action_stroke);
        }
    }
    if guides.title_safe {
        let q = [bilerp_quad(pts, 0.10, 0.10), bilerp_quad(pts, 0.90, 0.10), bilerp_quad(pts, 0.90, 0.90), bilerp_quad(pts, 0.10, 0.90)];
        for i in 0..4 {
            painter.line_segment([q[i], q[(i + 1) % 4]], sub_stroke);
        }
    }
    if guides.rule_of_thirds {
        for frac in [1.0 / 3.0, 2.0 / 3.0] {
            painter.line_segment([bilerp_quad(pts, frac, 0.0), bilerp_quad(pts, frac, 1.0)], sub_stroke);
            painter.line_segment([bilerp_quad(pts, 0.0, frac), bilerp_quad(pts, 1.0, frac)], sub_stroke);
        }
    }
    if guides.center_cross {
        let c = bilerp_quad(pts, 0.5, 0.5);
        let hx = (pts[1] - pts[0]).normalized() * 7.0;
        let hy = (pts[3] - pts[0]).normalized() * 7.0;
        painter.line_segment([c - hx, c + hx], action_stroke);
        painter.line_segment([c - hy, c + hy], action_stroke);
    }
}

fn paint_gizmo_handles(
    painter: &egui::Painter,
    pts: [Pos2; 4],
    pivot_scr: Pos2,
    pivot_offset: bool,
    locks: CameraChannelLocks,
    t: &Tokens,
) {
    let center = bilerp_quad(pts, 0.5, 0.5);
    if pivot_offset {
        paint_dashed_line(painter, center, pivot_scr, Stroke::new(1.0, t.warning));
    }
    // Corner Zoom handles (visually flagged when Zoom is locked).
    let corner_col = if locks.zoom { t.text_dim } else { t.accent_text };
    for &c in &pts {
        let hr = Rect::from_center_size(c, vec2(8.0, 8.0));
        painter.rect_filled(hr, CornerRadius::from(1.5), if locks.zoom { t.card } else { t.accent });
        painter.rect_stroke(hr, CornerRadius::from(1.5), Stroke::new(1.2, corner_col), egui::StrokeKind::Outside);
        if locks.zoom {
            painter.line_segment([hr.left_top(), hr.right_bottom()], Stroke::new(1.0, t.text_dim));
        }
    }
    // Subtle outer Rotate indicators at corners.
    let rot_col = if locks.rotation { t.text_dim } else { t.accent_text };
    for &pt in &pts {
        let outward = ((pt - center).normalized()) * 14.0;
        let rp = pt + outward;
        painter.circle_stroke(rp, 3.2, Stroke::new(1.2, rot_col));
    }
    // Pivot crosshair + ring.
    let piv_col = if pivot_offset { t.warning } else { t.accent_text };
    painter.circle_filled(pivot_scr, 4.0, t.card);
    painter.circle_stroke(pivot_scr, 6.0, Stroke::new(1.4, piv_col));
    painter.line_segment([pivot_scr - vec2(9.0, 0.0), pivot_scr + vec2(9.0, 0.0)], Stroke::new(1.2, piv_col));
    painter.line_segment([pivot_scr - vec2(0.0, 9.0), pivot_scr + vec2(0.0, 9.0)], Stroke::new(1.2, piv_col));
}

fn paint_camera_edit_banner(
    app: &mut PhotocraftApp,
    ui: &mut egui::Ui,
    painter: &egui::Painter,
    rect: Rect,
    cam: &CameraTrack,
    locks: CameraChannelLocks,
    t: &Tokens,
) {
    let lock_tag = if locks.any() { " [LOCKED]" } else { "" };
    let key_tag = if app.ui.timeline.camera_auto_key { "AUTO-KEY" } else { "PREVIEW" };
    let label = format!("CAMERA EDIT MODE: {} ({key_tag}){lock_tag}", cam.name);
    let label_g = painter.layout_no_wrap(label, crate::theme::semibold(10.5), t.accent_text);
    let bar_w = (label_g.size().x + 122.0).clamp(240.0, (rect.width() - 24.0).max(240.0));
    let bar_rect = Rect::from_center_size(pos2(rect.center().x, rect.top() + 20.0), vec2(bar_w, 24.0));
    app.ui.timeline.camera_banner_rect = Some(bar_rect);

    painter.rect_filled(bar_rect, CornerRadius::from(4.0), t.card);
    painter.rect_stroke(bar_rect, CornerRadius::from(4.0), Stroke::new(1.5, t.accent), egui::StrokeKind::Inside);
    painter.galley(pos2(bar_rect.left() + 10.0, bar_rect.center().y - label_g.size().y * 0.5), label_g, t.accent_text);

    let exit_rect = Rect::from_min_size(pos2(bar_rect.right() - 48.0, bar_rect.top() + 3.0), vec2(42.0, 18.0));
    let fit_rect = Rect::from_min_size(pos2(exit_rect.left() - 42.0, bar_rect.top() + 3.0), vec2(38.0, 18.0));

    let fit_resp = ui.interact(fit_rect, ui.make_persistent_id("cam-banner-fit"), Sense::click());
    painter.rect_filled(fit_rect, CornerRadius::from(3.0), if fit_resp.hovered() { t.hover } else { t.field });
    painter.rect_stroke(fit_rect, CornerRadius::from(3.0), Stroke::new(1.0, t.field_border), egui::StrokeKind::Inside);
    painter.text(fit_rect.center(), egui::Align2::CENTER_CENTER, tl!("Fit"), egui::FontId::monospace(9.5), t.text);
    if fit_resp.on_hover_text(tl!("Fit Camera to View (workspace only)")).clicked() {
        app.ui.timeline.camera_fit_requested = true;
    }

    let exit_resp = ui.interact(exit_rect, ui.make_persistent_id("cam-banner-exit"), Sense::click());
    painter.rect_filled(exit_rect, CornerRadius::from(3.0), if exit_resp.hovered() { t.accent } else { t.accent_soft });
    painter.rect_stroke(exit_rect, CornerRadius::from(3.0), Stroke::new(1.0, t.accent), egui::StrokeKind::Inside);
    painter.text(
        exit_rect.center(),
        egui::Align2::CENTER_CENTER,
        tl!("Exit"),
        egui::FontId::monospace(9.5),
        if exit_resp.hovered() { t.primary_text } else { t.accent_text },
    );
    if exit_resp.on_hover_text(tl!("Exit Camera Edit Mode (Esc)")).clicked() {
        app.ui.timeline.camera_edit_on_canvas = false;
        app.ui.timeline.camera_drag = None;
        app.ui.timeline.camera_free_preview = None;
    }
}

/// Paints the 2D Camera Viewfinder rectangle, safe guides, and interactive Edit Mode gizmos.
pub(crate) fn paint_viewfinder_overlay(
    app: &mut PhotocraftApp,
    ui: &mut egui::Ui,
    painter: &egui::Painter,
    xf: &ViewXform,
    doc: &Document,
    rect: Rect,
    t: &Tokens,
) {
    app.ui.timeline.camera_banner_rect = None;
    if app.ui.timeline.camera_view_active {
        return;
    }
    let Some(tl) = &doc.timeline else { return };
    let edit_mode = app.ui.timeline.camera_edit_on_canvas;
    if !edit_mode && !app.ui.timeline.camera_overlay_visible {
        return;
    }
    let cam = if edit_mode { active_camera_for_edit(doc) } else { active_camera_for_preview(doc, tl.current) };
    let Some(cam) = cam.filter(|c| c.enabled || edit_mode) else {
        return;
    };
    let pose = if edit_mode {
        effective_edit_pose(app, cam, tl.current, tl.fps)
    } else {
        cam.eval_final_at(tl.current, tl.fps)
    };
    let out_size = cam.output_size(doc.size);
    let pts: [Pos2; 4] = pose.viewport_corners_for_output(doc.size, out_size).map(|[x, y]| xf.to_screen(x as f32, y as f32));
    let locks = app.session.camera_channel_locks(doc.id, cam.id);

    let stroke_col = if edit_mode { t.accent_text } else { t.accent };
    let stroke = Stroke::new(if edit_mode { 1.75 } else { 1.35 }, stroke_col);
    for i in 0..4 {
        if edit_mode && locks.x && locks.y {
            paint_dashed_line(painter, pts[i], pts[(i + 1) % 4], stroke);
        } else {
            painter.line_segment([pts[i], pts[(i + 1) % 4]], stroke);
        }
    }
    paint_quad_safe_guides(painter, pts, cam.safe_guides, t);

    let badge = Rect::from_min_size(pts[0] + vec2(4.0, 4.0), vec2(74.0, 15.0));
    painter.rect_filled(badge, CornerRadius::from(3.0), t.card);
    painter.rect_stroke(badge, CornerRadius::from(3.0), Stroke::new(1.0, stroke_col), egui::StrokeKind::Inside);
    painter.text(
        badge.center(),
        egui::Align2::CENTER_CENTER,
        format!("CAM {:.2}x", pose.zoom),
        egui::FontId::monospace(9.0),
        t.accent_text,
    );

    if !edit_mode {
        return;
    }
    let piv_doc = app.ui.timeline.camera_pivot_doc.unwrap_or_else(|| default_pivot_doc(doc, pose));
    let piv_scr = xf.to_screen(piv_doc[0] as f32, piv_doc[1] as f32);
    paint_gizmo_handles(painter, pts, piv_scr, app.ui.timeline.camera_pivot_doc.is_some(), locks, t);
    paint_camera_edit_banner(app, ui, painter, rect, cam, locks, t);
}

fn handle_is_locked(handle: CameraGizmoHandle, locks: CameraChannelLocks) -> bool {
    match handle {
        CameraGizmoHandle::Pivot => false,
        CameraGizmoHandle::MoveBody => locks.x && locks.y,
        CameraGizmoHandle::CornerZoom(_) => locks.zoom,
        CameraGizmoHandle::OuterRotate => locks.rotation,
    }
}

fn cursor_for_handle(handle: CameraGizmoHandle, locks: CameraChannelLocks, dragging: bool) -> CursorIcon {
    if handle_is_locked(handle, locks) {
        return CursorIcon::NotAllowed;
    }
    match handle {
        CameraGizmoHandle::Pivot => CursorIcon::Crosshair,
        CameraGizmoHandle::CornerZoom(i) => {
            if i.is_multiple_of(2) {
                CursorIcon::ResizeNwSe
            } else {
                CursorIcon::ResizeNeSw
            }
        }
        CameraGizmoHandle::OuterRotate => {
            if dragging {
                CursorIcon::Grabbing
            } else {
                CursorIcon::Grab
            }
        }
        CameraGizmoHandle::MoveBody => {
            if dragging {
                CursorIcon::Grabbing
            } else {
                CursorIcon::Move
            }
        }
    }
}

fn compute_drag_pose(
    snap: &CameraDragSnapshot,
    doc: &Document,
    cur_doc: [f64; 2],
    mods: Modifiers,
    locks: CameraChannelLocks,
) -> (CameraPose, Option<[f64; 2]>) {
    let mut pose = snap.start_pose;
    let dx = cur_doc[0] - snap.start_pointer_doc[0];
    let dy = cur_doc[1] - snap.start_pointer_doc[1];
    match snap.handle {
        CameraGizmoHandle::Pivot => {
            let (cdx, cdy) = if mods.shift {
                if dx.abs() >= dy.abs() { (dx, 0.0) } else { (0.0, dy) }
            } else {
                (dx, dy)
            };
            return (pose, Some([snap.start_pivot_doc[0] + cdx, snap.start_pivot_doc[1] + cdy]));
        }
        CameraGizmoHandle::MoveBody => {
            let (mut mdx, mut mdy) = if mods.shift {
                if dx.abs() >= dy.abs() { (dx as f32, 0.0) } else { (0.0, dy as f32) }
            } else {
                (dx as f32, dy as f32)
            };
            if locks.x {
                mdx = 0.0;
            }
            if locks.y {
                mdy = 0.0;
            }
            pose.x = (snap.start_pose.x + mdx).clamp(-MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET);
            pose.y = (snap.start_pose.y + mdy).clamp(-MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET);
        }
        CameraGizmoHandle::CornerZoom(_) => {
            if locks.zoom {
                return (pose, None);
            }
            let piv = snap.start_pivot_doc;
            let d0 = (snap.start_pointer_doc[0] - piv[0]).hypot(snap.start_pointer_doc[1] - piv[1]).max(4.0);
            let d1 = (cur_doc[0] - piv[0]).hypot(cur_doc[1] - piv[1]).max(1.0);
            let new_zoom = ((f64::from(snap.start_pose.zoom) * (d0 / d1)) as f32).clamp(MIN_CAMERA_ZOOM, MAX_CAMERA_ZOOM);
            let (nx, ny) = pivot_zoom_rotate_offset(snap.start_pose, doc.size, piv, new_zoom, snap.start_pose.rotation);
            pose.zoom = new_zoom;
            if !locks.x {
                pose.x = nx;
            }
            if !locks.y {
                pose.y = ny;
            }
        }
        CameraGizmoHandle::OuterRotate => {
            if locks.rotation {
                return (pose, None);
            }
            let piv = snap.start_pivot_doc;
            let a0 = (snap.start_pointer_doc[1] - piv[1]).atan2(snap.start_pointer_doc[0] - piv[0]);
            let a1 = (cur_doc[1] - piv[1]).atan2(cur_doc[0] - piv[0]);
            let da = (a1 - a0 + PI).rem_euclid(TAU) - PI;
            let mut new_rot = snap.start_pose.rotation + da.to_degrees() as f32;
            if mods.shift {
                new_rot = (new_rot / 15.0).round() * 15.0;
            }
            new_rot = new_rot.clamp(-MAX_CAMERA_ROTATION, MAX_CAMERA_ROTATION);
            let (nx, ny) = pivot_zoom_rotate_offset(snap.start_pose, doc.size, piv, snap.start_pose.zoom, new_rot);
            pose.rotation = new_rot;
            if !locks.x {
                pose.x = nx;
            }
            if !locks.y {
                pose.y = ny;
            }
        }
    }
    (pose, None)
}

fn commit_camera_drag(app: &mut PhotocraftApp, snap: CameraDragSnapshot) {
    if snap.handle == CameraGizmoHandle::Pivot || !snap.moved {
        return;
    }
    let p = snap.current_pose;
    if app.ui.timeline.camera_auto_key {
        let _ = app.run(
            "animation.camera.setKey",
            json!({
                "cameraId": snap.camera_id,
                "frame": snap.frame,
                "x": p.x,
                "y": p.y,
                "zoom": p.zoom,
                "rotation": p.rotation,
            }),
        );
    } else {
        app.ui.timeline.camera_free_preview = Some((snap.camera_id, snap.frame, p));
    }
}

/// Captures pointer interaction on 2D Camera gizmos strictly when `Camera Edit Mode` is active.
pub(crate) fn handle_camera_canvas_drag(
    app: &mut PhotocraftApp,
    ctx: &egui::Context,
    response: &egui::Response,
    xf: &ViewXform,
    mods: Modifiers,
) -> bool {
    if !app.ui.timeline.camera_edit_on_canvas || app.ui.timeline.camera_view_active {
        app.ui.timeline.camera_drag = None;
        return false;
    }
    let Some((doc, cur, cam_id, locks, base_pose, out_size)) = app.session.active().and_then(|st| {
        let tl = st.doc.timeline.as_ref()?;
        let cam = active_camera_for_edit(&st.doc)?;
        let locks = app.session.camera_channel_locks(st.doc.id, cam.id);
        let pose = effective_edit_pose(app, cam, tl.current, tl.fps);
        Some((st.doc.clone(), tl.current, cam.id.0, locks, pose, cam.output_size(st.doc.size)))
    }) else {
        app.ui.timeline.camera_drag = None;
        return false;
    };

    let corners_scr: [Pos2; 4] = base_pose.viewport_corners_for_output(doc.size, out_size).map(|[x, y]| xf.to_screen(x as f32, y as f32));
    let piv_doc = app.ui.timeline.camera_pivot_doc.unwrap_or_else(|| default_pivot_doc(&doc, base_pose));
    let piv_scr = xf.to_screen(piv_doc[0] as f32, piv_doc[1] as f32);

    if response.double_clicked()
        && ctx.input(|i| i.pointer.button_double_clicked(PointerButton::Primary))
        && let Some(p) = response.interact_pointer_pos()
        && matches!(hit_test_gizmo(p, corners_scr, piv_scr), Some(CameraGizmoHandle::Pivot))
    {
        app.ui.timeline.camera_pivot_doc = None;
        app.ui.timeline.camera_drag = None;
        return true;
    }

    if app.ui.timeline.camera_drag.is_none()
        && let Some(p) = response.hover_pos().or_else(|| response.interact_pointer_pos())
        && app.ui.timeline.camera_banner_rect.is_some_and(|r| r.contains(p))
    {
        return true;
    }

    if response.drag_started_by(PointerButton::Primary)
        && let Some(start_scr) = ctx.input(|i| i.pointer.press_origin()).or_else(|| response.interact_pointer_pos())
        && let Some(handle) = hit_test_gizmo(start_scr, corners_scr, piv_scr)
    {
        app.ui.timeline.camera_drag = Some(CameraDragSnapshot {
            camera_id: cam_id,
            frame: cur,
            handle,
            start_pose: base_pose,
            current_pose: base_pose,
            start_pivot_doc: piv_doc,
            start_pointer_doc: xf.to_doc(start_scr),
            moved: false,
        });
    }

    if response.dragged_by(PointerButton::Primary)
        && let Some(mut snap) = app.ui.timeline.camera_drag
    {
        if let Some(cur_scr) = response.interact_pointer_pos() {
            let cur_doc = xf.to_doc(cur_scr);
            if cur_doc.iter().all(|v| v.is_finite()) {
                let (next_pose, next_piv) = compute_drag_pose(&snap, &doc, cur_doc, mods, locks);
                snap.current_pose = next_pose;
                snap.moved = true;
                if let Some(np) = next_piv {
                    app.ui.timeline.camera_pivot_doc = Some(np);
                }
            }
        }
        app.ui.timeline.camera_drag = Some(snap);
        ctx.set_cursor_icon(cursor_for_handle(snap.handle, locks, true));
        return true;
    }

    if response.drag_stopped()
        && let Some(snap) = app.ui.timeline.camera_drag.take()
    {
        commit_camera_drag(app, snap);
        return true;
    }

    if let Some(p) = response.hover_pos()
        && let Some(handle) = hit_test_gizmo(p, corners_scr, piv_scr)
    {
        ctx.set_cursor_icon(cursor_for_handle(handle, locks, false));
    }
    true
}
