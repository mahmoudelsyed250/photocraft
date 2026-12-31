//! Interactive 2D Camera canvas gizmos, zoom-independent hit-testing, non-jumping Pivot anchor,
//! safe area guides, and top-center `CAMERA EDIT MODE` status bar.

use std::f64::consts::{PI, TAU};

use egui::{Color32, CornerRadius, CursorIcon, Modifiers, PointerButton, Pos2, Rect, Sense, Stroke, pos2, vec2};
use photocraft_doc::camera::{MAX_CAMERA_OFFSET, MAX_CAMERA_ROTATION, MAX_CAMERA_ZOOM, MIN_CAMERA_ZOOM, pivot_zoom_rotate_offset};
use photocraft_doc::{CameraInterp, CameraPose, CameraSafeGuides, CameraTrack, Document};
use photocraft_engine::CameraChannelLocks;
use serde_json::json;

use super::camera_overlay::{active_camera_for_edit, active_camera_for_preview, effective_depth_pose, effective_edit_pose};
use crate::PhotocraftApp;
use crate::canvas::ViewXform;
use crate::theme::Tokens;

const PIVOT_HIT_PX: f32 = 12.0;
const CORNER_HIT_PX: f32 = 10.0;
const MOTION_KEY_HIT_PX: f32 = 9.0;
const ROTATE_EDGE_HIT_PX: f32 = 22.0;
const ROTATE_CORNER_HIT_PX: f32 = 28.0;
const ARROW_SPACING_PX: f32 = 56.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CameraGizmoHandle {
    Pivot,
    CornerZoom(usize),
    MotionPathKey(u32),
    OuterRotate,
    MoveBody,
    DollyZ,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CameraDragSnapshot {
    pub camera_id: u64,
    pub frame: usize,
    pub handle: CameraGizmoHandle,
    pub start_pose: CameraPose,
    pub current_pose: CameraPose,
    pub start_depth_pose: photocraft_doc::CameraDepthPose,
    pub current_depth_pose: photocraft_doc::CameraDepthPose,
    pub start_pivot_doc: [f64; 2],
    pub start_pointer_doc: [f64; 2],
    pub start_pointer_scr: Pos2,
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

/// Builds 4 disjoint exterior quads around `pts` covering `rect` with zero double-alpha overlap.
/// Returns `None` if `pts` is degenerate/non-finite or `rect` is empty.
pub(crate) fn build_exterior_matte_quads(pts: [Pos2; 4], rect: Rect) -> Option<[[Pos2; 4]; 4]> {
    if !rect.is_positive() || !pts.iter().all(|p| p.x.is_finite() && p.y.is_finite()) {
        return None;
    }
    let area2 = ((pts[1].x - pts[0].x) * (pts[3].y - pts[0].y) - (pts[1].y - pts[0].y) * (pts[3].x - pts[0].x)).abs();
    if !area2.is_finite() || area2 <= 1e-3 {
        return None;
    }
    let c = bilerp_quad(pts, 0.5, 0.5);
    if !c.x.is_finite() || !c.y.is_finite() {
        return None;
    }
    let mut dirs = [egui::Vec2::ZERO; 4];
    let mut max_len = 0.0_f32;
    for i in 0..4 {
        let d = pts[i] - c;
        let len = d.length();
        if !len.is_finite() || len <= 1e-4 {
            return None;
        }
        dirs[i] = d / len;
        max_len = max_len.max(len);
    }
    let mut inradius = f32::INFINITY;
    for i in 0..4 {
        let a = dirs[i];
        let b = dirs[(i + 1) % 4];
        let edge = (b - a).length();
        if !edge.is_finite() || edge <= 1e-4 {
            return None;
        }
        let cross = (a.x * b.y - a.y * b.x).abs();
        inradius = inradius.min(cross / edge);
    }
    if !inradius.is_finite() || inradius <= 1e-4 {
        return None;
    }
    let corners = [rect.left_top(), rect.right_top(), rect.right_bottom(), rect.left_bottom()];
    let max_d = corners.iter().map(|&p| p.distance(c)).fold(0.0_f32, f32::max);
    let r = (max_d / inradius + 64.0).max(max_len + 64.0);
    if !r.is_finite() {
        return None;
    }
    let out = [c + dirs[0] * r, c + dirs[1] * r, c + dirs[2] * r, c + dirs[3] * r];
    if !out.iter().all(|p| p.x.is_finite() && p.y.is_finite()) {
        return None;
    }
    Some([
        [pts[0], pts[1], out[1], out[0]],
        [pts[1], pts[2], out[2], out[1]],
        [pts[2], pts[3], out[3], out[2]],
        [pts[3], pts[0], out[0], out[3]],
    ])
}

fn paint_viewfinder_matte(painter: &egui::Painter, pts: [Pos2; 4], rect: Rect, matte_opacity: u8) {
    if matte_opacity == 0 {
        return;
    }
    let Some(quads) = build_exterior_matte_quads(pts, rect) else {
        return;
    };
    let matte_alpha = ((u16::from(matte_opacity.min(100)) * 235) / 100) as u8;
    let color = Color32::from_black_alpha(matte_alpha);
    let mut mesh = egui::Mesh::default();
    for q in quads {
        let base = mesh.vertices.len() as u32;
        for pos in q {
            mesh.vertices.push(egui::epaint::Vertex { pos, uv: egui::epaint::WHITE_UV, color });
        }
        mesh.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    painter.with_clip_rect(rect).add(egui::Shape::mesh(mesh));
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

fn paint_camera_dirty_overlay_strip(
    app: &mut PhotocraftApp,
    ui: &mut egui::Ui,
    painter: &egui::Painter,
    rect: Rect,
    bar_rect: Rect,
    cam: &CameraTrack,
    t: &Tokens,
) {
    let (cur, fps) = app
        .session
        .active()
        .and_then(|s| s.doc.timeline.as_ref())
        .map_or((0, 24.0), |tl| (tl.current, tl.fps));
    if app.ui.timeline.camera_auto_key {
        return;
    }
    let cid = cam.id.0;
    let pose_prev = app
        .ui
        .timeline
        .camera_free_preview
        .filter(|(id, fp_frame, _)| *id == cid && *fp_frame == cur)
        .map(|(_, _, p)| p);
    let depth_prev = app
        .ui
        .timeline
        .camera_depth_free_preview
        .filter(|(id, fp_frame, _)| *id == cid && *fp_frame == cur)
        .map(|(_, _, dp)| dp);
    if pose_prev.is_none() && depth_prev.is_none() {
        return;
    }
    let has_key = (pose_prev.is_some() && cam.has_any_key_at(cur as u32))
        || (depth_prev.is_some()
            && (cam.multiplane.cam_z_track.key_at(cur as u32).is_some()
                || cam.multiplane.focus_z_track.key_at(cur as u32).is_some()));
    let warn_msg = if has_key {
        format!("Modified key F{} (Auto-Key OFF)", cur + 1)
    } else if pose_prev.is_none() {
        format!("Unkeyed depth F{} (Auto-Key OFF)", cur + 1)
    } else {
        format!("Unkeyed pose F{} (Auto-Key OFF)", cur + 1)
    };
    let key_lbl = if has_key { "Update Key" } else { "Key Now" };
    let wg = painter.layout_no_wrap(warn_msg, crate::theme::semibold(10.0), t.warning);
    let warn_w = (wg.size().x + 140.0).clamp(240.0, (rect.width() - 24.0).max(240.0));
    let warn_rect = Rect::from_center_size(pos2(rect.center().x, bar_rect.bottom() + 14.0), vec2(warn_w, 22.0));
    app.ui.timeline.camera_banner_rect = Some(bar_rect.union(warn_rect));

    painter.rect_filled(warn_rect, CornerRadius::from(4.0), t.card);
    painter.rect_stroke(warn_rect, CornerRadius::from(4.0), Stroke::new(1.2, t.warning), egui::StrokeKind::Inside);
    painter.galley(pos2(warn_rect.left() + 8.0, warn_rect.center().y - wg.size().y * 0.5), wg, t.warning);

    let disc_rect = Rect::from_min_size(pos2(warn_rect.right() - 52.0, warn_rect.top() + 2.5), vec2(46.0, 17.0));
    let key_rect = Rect::from_min_size(pos2(disc_rect.left() - 74.0, warn_rect.top() + 2.5), vec2(70.0, 17.0));

    let key_resp = ui.interact(key_rect, ui.make_persistent_id("cam-banner-key-now"), Sense::click());
    painter.rect_filled(key_rect, CornerRadius::from(3.0), if key_resp.hovered() { t.warning } else { t.accent_soft });
    painter.rect_stroke(key_rect, CornerRadius::from(3.0), Stroke::new(1.0, t.warning), egui::StrokeKind::Inside);
    painter.text(key_rect.center(), egui::Align2::CENTER_CENTER, key_lbl, egui::FontId::monospace(9.0), t.text);
    if key_resp.clicked() {
        let def_t = crate::panels::timeline_camera::camera_interp_json(app.ui.timeline.camera_graph.default_tangent);
        if let Some(fp_pose) = pose_prev {
            let mut changed = crate::panels::timeline_camera::changed_pose_channels(cam.eval_base_at(cur, fps), fp_pose);
            if changed.is_empty() {
                use photocraft_doc::CameraTransformChannelId as Ch;
                changed = vec![
                    (Ch::X, fp_pose.x),
                    (Ch::Y, fp_pose.y),
                    (Ch::Zoom, fp_pose.zoom),
                    (Ch::Rotation, fp_pose.rotation),
                ];
            }
            let mut ch_map = serde_json::Map::new();
            for (ch, v) in changed {
                ch_map.insert(ch.id().to_owned(), json!(v));
            }
            let _ = app.run(
                "animation.camera.setChannelKey",
                json!({
                    "cameraId": cid,
                    "frame": cur as u32,
                    "channels": ch_map,
                    "interp": def_t.clone(),
                    "interpNewOnly": true,
                }),
            );
            app.ui.timeline.camera_free_preview = None;
        }
        if let Some(dp) = depth_prev {
            let cur_d = cam.multiplane.eval_depth_at(cur);
            let mut d_map = serde_json::Map::new();
            if (dp.cam_z - cur_d.cam_z).abs() > 1e-4 {
                d_map.insert("camZ".into(), json!(dp.cam_z));
            }
            if (dp.focus_z - cur_d.focus_z).abs() > 1e-4 {
                d_map.insert("focusZ".into(), json!(dp.focus_z));
            }
            if d_map.is_empty() {
                d_map.insert("camZ".into(), json!(dp.cam_z));
                d_map.insert("focusZ".into(), json!(dp.focus_z));
            }
            let _ = app.run(
                "animation.camera.setChannelKey",
                json!({
                    "cameraId": cid,
                    "frame": cur as u32,
                    "channels": d_map,
                    "interp": def_t,
                    "interpNewOnly": true,
                }),
            );
            app.ui.timeline.camera_depth_free_preview = None;
        }
    }

    let disc_resp = ui.interact(disc_rect, ui.make_persistent_id("cam-banner-discard"), Sense::click());
    painter.rect_filled(disc_rect, CornerRadius::from(3.0), if disc_resp.hovered() { t.hover } else { t.field });
    painter.rect_stroke(disc_rect, CornerRadius::from(3.0), Stroke::new(1.0, t.field_border), egui::StrokeKind::Inside);
    painter.text(disc_rect.center(), egui::Align2::CENTER_CENTER, "Discard", egui::FontId::monospace(9.0), t.text_dim);
    if disc_resp.clicked() {
        app.ui.timeline.camera_free_preview = None;
        app.ui.timeline.camera_depth_free_preview = None;
    }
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
    let lock_tag = if cam.locked {
        " [CAM LOCKED]"
    } else if locks.any() {
        " [LOCKED]"
    } else {
        ""
    };
    let key_tag = if app.ui.timeline.camera_drag_to_frame {
        "DRAG-TO-FRAME"
    } else if app.ui.timeline.camera_auto_key {
        "AUTO-KEY"
    } else {
        "PREVIEW"
    };
    let label = format!("CAMERA EDIT MODE: {} ({key_tag}){lock_tag}", cam.name);
    let label_g = painter.layout_no_wrap(label, crate::theme::semibold(10.5), t.accent_text);
    let bar_w = (label_g.size().x + 172.0).clamp(290.0, (rect.width() - 24.0).max(290.0));
    let bar_rect = Rect::from_center_size(pos2(rect.center().x, rect.top() + 20.0), vec2(bar_w, 24.0));
    app.ui.timeline.camera_banner_rect = Some(bar_rect);

    painter.rect_filled(bar_rect, CornerRadius::from(4.0), t.card);
    painter.rect_stroke(bar_rect, CornerRadius::from(4.0), Stroke::new(1.5, t.accent), egui::StrokeKind::Inside);
    painter.galley(pos2(bar_rect.left() + 10.0, bar_rect.center().y - label_g.size().y * 0.5), label_g, t.accent_text);

    let exit_rect = Rect::from_min_size(pos2(bar_rect.right() - 48.0, bar_rect.top() + 3.0), vec2(42.0, 18.0));
    let fit_rect = Rect::from_min_size(pos2(exit_rect.left() - 42.0, bar_rect.top() + 3.0), vec2(38.0, 18.0));
    let frame_rect = Rect::from_min_size(pos2(fit_rect.left() - 50.0, bar_rect.top() + 3.0), vec2(46.0, 18.0));

    let frame_on = app.ui.timeline.camera_drag_to_frame;
    let frame_resp = ui.interact(frame_rect, ui.make_persistent_id("cam-banner-frame"), Sense::click());
    let (frame_fill, frame_stroke, frame_fg) = if cam.locked {
        (t.field, Stroke::new(1.0, t.field_border), t.text_dim)
    } else if frame_on {
        (t.accent, Stroke::new(1.0, t.accent), t.primary_text)
    } else if frame_resp.hovered() {
        (t.hover, Stroke::new(1.0, t.accent), t.text)
    } else {
        (t.field, Stroke::new(1.0, t.field_border), t.text)
    };
    painter.rect_filled(frame_rect, CornerRadius::from(3.0), frame_fill);
    painter.rect_stroke(frame_rect, CornerRadius::from(3.0), frame_stroke, egui::StrokeKind::Inside);
    painter.text(frame_rect.center(), egui::Align2::CENTER_CENTER, tl!("Frame"), egui::FontId::monospace(9.5), frame_fg);
    if frame_resp.on_hover_text(tl!("Drag a box on canvas to frame the camera (Esc cancels)")).clicked() && !cam.locked {
        let next = !app.ui.timeline.camera_drag_to_frame;
        app.ui.timeline.camera_drag_to_frame = next;
        if next {
            app.ui.timeline.camera_drag = None;
        } else {
            app.ui.timeline.camera_frame_box_drag = None;
        }
    }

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
        app.ui.timeline.camera_depth_free_preview = None;
        app.ui.timeline.multiplane_live_preview = None;
        app.ui.timeline.camera_drag_to_frame = false;
        app.ui.timeline.camera_frame_box_drag = None;
    }

    paint_camera_dirty_overlay_strip(app, ui, painter, rect, bar_rect, cam, t);
}

fn paint_spaced_arrowheads(painter: &egui::Painter, pts: &[Pos2], bounds: Rect, col: Color32) {
    let mut accum = ARROW_SPACING_PX * 0.5;
    for win in pts.windows(2) {
        let a = win[0];
        let b = win[1];
        let d = b - a;
        let len = d.length();
        if len < 1.5 {
            continue;
        }
        let dir = d / len;
        let perp = vec2(-dir.y, dir.x);
        let mut cursor = ARROW_SPACING_PX - accum;
        while cursor <= len {
            let tip = a + dir * cursor;
            if bounds.contains(tip) {
                let left = tip - dir * 6.5 + perp * 3.4;
                let right = tip - dir * 6.5 - perp * 3.4;
                painter.add(egui::Shape::convex_polygon(vec![tip, left, right], col, Stroke::NONE));
            }
            cursor += ARROW_SPACING_PX;
        }
        accum = (accum + len) % ARROW_SPACING_PX;
    }
}

fn paint_hold_jump_marker(painter: &egui::Painter, pa: Pos2, pb: Pos2, col: Color32, card_col: Color32) {
    paint_dashed_line(painter, pa, pb, Stroke::new(1.2, col.gamma_multiply(0.7)));
    let mid = pa.lerp(pb, 0.5);
    painter.circle_filled(mid, 4.5, card_col);
    painter.circle_stroke(mid, 4.5, Stroke::new(1.2, col));
    painter.line_segment([mid - vec2(2.6, 2.6), mid + vec2(2.6, 2.6)], Stroke::new(1.2, col));
    painter.line_segment([mid + vec2(-2.6, 2.6), mid + vec2(2.6, -2.6)], Stroke::new(1.2, col));
}

fn motion_path_key_frames(cam: &CameraTrack) -> Vec<u32> {
    use photocraft_doc::CameraTransformChannelId as Ch;
    let tx = cam.channel_track(Ch::X);
    let ty = cam.channel_track(Ch::Y);
    if tx.is_none() && ty.is_none() {
        return cam.keys.iter().map(|k| k.frame).collect();
    }
    let mut set = std::collections::BTreeSet::new();
    if let Some(t) = tx {
        set.extend(t.keys.iter().map(|k| k.frame));
    }
    if let Some(t) = ty {
        set.extend(t.keys.iter().map(|k| k.frame));
    }
    set.into_iter().collect()
}

fn axis_is_hold_at(cam: &CameraTrack, ch: photocraft_doc::CameraTransformChannelId, sf: u32) -> bool {
    if let Some(tr) = cam.channel_track(ch) {
        return tr.keys.iter().rfind(|k| k.frame <= sf).is_some_and(|k| k.interp == CameraInterp::Hold);
    }
    cam.keys.iter().rfind(|k| k.frame <= sf).is_some_and(|k| match ch {
        photocraft_doc::CameraTransformChannelId::X => k.effective_interp_x() == CameraInterp::Hold,
        photocraft_doc::CameraTransformChannelId::Y => k.effective_interp_y() == CameraInterp::Hold,
        _ => k.interp == CameraInterp::Hold,
    })
}

fn apply_motion_path_drag_preview(cam: &CameraTrack, drag: &CameraDragSnapshot) -> CameraTrack {
    use photocraft_doc::CameraTransformChannelId as Ch;
    let mut c = cam.clone();
    let f = drag.frame as u32;
    for (ch, val) in [(Ch::X, drag.current_pose.x), (Ch::Y, drag.current_pose.y)] {
        let ex = c.channel_track(ch).and_then(|tr| tr.key_at(f)).copied();
        c.set_channel_key(
            ch,
            photocraft_doc::motion::ScalarKey {
                frame: f,
                value: val,
                interp: ex.map_or(CameraInterp::Linear, |k| k.interp),
                breakdown: ex.is_some_and(|k| k.breakdown),
            },
        );
    }
    c
}

#[allow(clippy::too_many_arguments)]
fn paint_motion_path(
    app: &PhotocraftApp,
    painter: &egui::Painter,
    xf: &ViewXform,
    doc: &Document,
    cam: &CameraTrack,
    cur: usize,
    fps: f32,
    rect: Rect,
    edit_mode: bool,
    t: &Tokens,
) {
    let frames = motion_path_key_frames(cam);
    if frames.len() < 2 {
        return;
    }
    let owned_cam = app
        .ui
        .timeline
        .camera_drag
        .as_ref()
        .filter(|drag| drag.camera_id == cam.id.0 && matches!(drag.handle, CameraGizmoHandle::MotionPathKey(_)))
        .map(|drag| apply_motion_path_drag_preview(cam, drag));
    let path_cam = owned_cam.as_ref().unwrap_or(cam);
    let doc_cx = doc.size.width as f32 * 0.5;
    let doc_cy = doc.size.height as f32 * 0.5;
    let bounds = rect.expand(16.0);
    let path_col = if edit_mode { t.accent_text } else { t.accent.gamma_multiply(0.85) };
    let total_span = frames.last().copied().unwrap_or(0).saturating_sub(frames.first().copied().unwrap_or(0)) as usize;
    let step = (total_span / 1_500).max(1);

    for win in frames.windows(2) {
        let [sf, ef] = [win[0], win[1]];
        let a_pose = path_cam.eval_base_at(sf as usize, fps);
        let b_pose = path_cam.eval_base_at(ef as usize, fps);
        let pa = xf.to_screen(doc_cx + a_pose.x, doc_cy + a_pose.y);
        let pb = xf.to_screen(doc_cx + b_pose.x, doc_cy + b_pose.y);
        let dx = (b_pose.x - a_pose.x).abs();
        let dy = (b_pose.y - a_pose.y).abs();
        let x_hold = axis_is_hold_at(path_cam, photocraft_doc::CameraTransformChannelId::X, sf);
        let y_hold = axis_is_hold_at(path_cam, photocraft_doc::CameraTransformChannelId::Y, sf);
        let x_held = x_hold || dx < 1e-4;
        let y_held = y_hold || dy < 1e-4;
        if x_held && y_held && (x_hold || y_hold) && (dx > 1e-4 || dy > 1e-4) {
            paint_hold_jump_marker(painter, pa, pb, t.warning, t.card);
            continue;
        }
        let sf_u = sf as usize;
        let ef_u = ef as usize;
        let mut pts = Vec::with_capacity(((ef_u - sf_u) / step) + 2);
        let mut f = sf_u;
        while f < ef_u {
            let pose = path_cam.eval_base_at(f, fps);
            pts.push(xf.to_screen(doc_cx + pose.x, doc_cy + pose.y));
            f = f.saturating_add(step);
        }
        pts.push(pb);

        if pts.len() >= 2 {
            painter.add(egui::Shape::line(pts.clone(), Stroke::new(1.5, path_col.gamma_multiply(0.85))));
            for pt in pts.iter().skip(1).take(pts.len().saturating_sub(2)) {
                if bounds.contains(*pt) {
                    painter.circle_filled(*pt, 1.8, path_col.gamma_multiply(0.9));
                }
            }
            paint_spaced_arrowheads(painter, &pts, bounds, path_col);
        }
    }

    for &kf in &frames {
        let k_pose = path_cam.eval_base_at(kf as usize, fps);
        let pt = xf.to_screen(doc_cx + k_pose.x, doc_cy + k_pose.y);
        if !bounds.contains(pt) {
            continue;
        }
        let is_cur = kf as usize == cur;
        let is_sel = app.ui.timeline.selection.contains_camera_frame(kf as usize);
        let r = if edit_mode { if is_cur || is_sel { 5.4 } else { 4.5 } } else { 3.2 };
        let fill = if is_sel { t.warning } else if is_cur { t.accent_text } else { t.card };
        painter.circle_filled(pt, r, fill);
        painter.circle_stroke(pt, r, Stroke::new(1.4, path_col));
        if edit_mode {
            painter.text(pt + vec2(7.0, -7.0), egui::Align2::LEFT_BOTTOM, format!("F{}", kf + 1), egui::FontId::monospace(9.0), path_col);
        }
    }
}

struct GhostFrameSpec {
    frame: u32,
    pose: CameraPose,
    color: Color32,
    prefix: &'static str,
}

fn paint_ghost_frame(
    painter: &egui::Painter,
    xf: &ViewXform,
    doc_size: photocraft_geom::Size,
    out_size: photocraft_geom::Size,
    spec: GhostFrameSpec,
    t: &Tokens,
) {
    let gpts: [Pos2; 4] = spec
        .pose
        .viewport_corners_for_output(doc_size, out_size)
        .map(|[x, y]| xf.to_screen(x as f32, y as f32));
    let stroke = Stroke::new(1.2, spec.color);
    for i in 0..4 {
        paint_dashed_line(painter, gpts[i], gpts[(i + 1) % 4], stroke);
    }
    let tag = format!("{} F{}", spec.prefix, spec.frame + 1);
    let g = painter.layout_no_wrap(tag, egui::FontId::monospace(8.5), spec.color);
    let chip_w = (g.size().x + 8.0).max(40.0);
    let chip = Rect::from_min_size(gpts[0] + vec2(4.0, -16.0), vec2(chip_w, 13.0));
    painter.rect_filled(chip, CornerRadius::from(2.5), t.card.gamma_multiply(0.85));
    painter.rect_stroke(chip, CornerRadius::from(2.5), Stroke::new(1.0, spec.color), egui::StrokeKind::Inside);
    painter.galley(pos2(chip.left() + 4.0, chip.center().y - g.size().y * 0.5), g, spec.color);
}

fn paint_camera_ghost_frames(
    painter: &egui::Painter,
    xf: &ViewXform,
    doc: &Document,
    cam: &CameraTrack,
    cur: usize,
    fps: f32,
    t: &Tokens,
) {
    let out_size = cam.output_size(doc.size);
    let mut frames = cam.all_transform_key_frames();
    if frames.is_empty() {
        frames = cam.keys.iter().map(|k| k.frame).collect();
    }
    if let Some(prev_f) = frames.iter().rev().copied().find(|&f| (f as usize) < cur) {
        let pose = cam.eval_base_at(prev_f as usize, fps);
        paint_ghost_frame(
            painter,
            xf,
            doc.size,
            out_size,
            GhostFrameSpec { frame: prev_f, pose, color: t.warning.gamma_multiply(0.55), prefix: "Prev" },
            t,
        );
    }
    if let Some(next_f) = frames.iter().copied().find(|&f| (f as usize) > cur) {
        let pose = cam.eval_base_at(next_f as usize, fps);
        paint_ghost_frame(
            painter,
            xf,
            doc.size,
            out_size,
            GhostFrameSpec { frame: next_f, pose, color: t.accent.gamma_multiply(0.55), prefix: "Next" },
            t,
        );
    }
}

struct DragFramePreviewCtx<'a> {
    doc: &'a Document,
    cam: &'a CameraTrack,
    base_pose: CameraPose,
    locks: CameraChannelLocks,
    box_drag: ([f64; 2], [f64; 2]),
}

fn paint_drag_to_frame_preview(painter: &egui::Painter, xf: &ViewXform, pctx: &DragFramePreviewCtx<'_>, t: &Tokens) {
    let (a, b) = pctx.box_drag;
    let sa = xf.to_screen(a[0] as f32, a[1] as f32);
    let sb = xf.to_screen(b[0] as f32, b[1] as f32);
    let r = Rect::from_two_pos(sa, sb);
    let box_pts = [r.left_top(), r.right_top(), r.right_bottom(), r.left_bottom()];
    let box_stroke = Stroke::new(1.2, t.warning);
    for i in 0..4 {
        paint_dashed_line(painter, box_pts[i], box_pts[(i + 1) % 4], box_stroke);
    }
    if (b[0] - a[0]).abs() < 4.0 || (b[1] - a[1]).abs() < 4.0 {
        return;
    }
    let Some(preview_pose) = crate::panels::timeline_camera::pose_to_frame_doc_rect(
        pctx.doc.size,
        pctx.cam.aspect_preset,
        [a[0], a[1], b[0], b[1]],
        1.0,
        pctx.base_pose,
        pctx.locks,
    ) else {
        return;
    };
    let out_size = pctx.cam.output_size(pctx.doc.size);
    let ppts: [Pos2; 4] = preview_pose
        .viewport_corners_for_output(pctx.doc.size, out_size)
        .map(|[x, y]| xf.to_screen(x as f32, y as f32));
    painter.add(egui::Shape::convex_polygon(ppts.to_vec(), t.accent.gamma_multiply(0.10), Stroke::NONE));
    let quad_stroke = Stroke::new(1.8, t.accent_text);
    for i in 0..4 {
        painter.line_segment([ppts[i], ppts[(i + 1) % 4]], quad_stroke);
    }
}

fn clamp_preview_chip_rect(anchor: Pos2, chip_size: egui::Vec2, canvas_rect: Rect) -> Rect {
    let min_x = canvas_rect.left() + 4.0;
    let max_x = (canvas_rect.right() - chip_size.x - 4.0).max(min_x);
    let min_y = canvas_rect.top() + 4.0;
    let max_y = (canvas_rect.bottom() - chip_size.y - 4.0).max(min_y);
    let clamped_x = if anchor.x.is_finite() { anchor.x.clamp(min_x, max_x) } else { min_x };
    let clamped_y = if anchor.y.is_finite() { anchor.y.clamp(min_y, max_y) } else { min_y };
    Rect::from_min_size(pos2(clamped_x, clamped_y), chip_size)
}

fn paint_preset_preview_if_any(
    app: &PhotocraftApp,
    painter: &egui::Painter,
    xf: &ViewXform,
    doc: &Document,
    frame: usize,
    canvas_rect: Rect,
    t: &Tokens,
) {
    let Some(preview) = app.ui.timeline.camera_preset_preview.as_ref().filter(|p| !p.lens_preview) else {
        return;
    };
    let default_cam = CameraTrack::default();
    let cam = active_camera_for_preview(doc, frame).unwrap_or(&default_cam);
    let out_size = cam.output_size(doc.size);
    let pts: [Pos2; 4] = preview
        .pose
        .viewport_corners_for_output(doc.size, out_size)
        .map(|[x, y]| xf.to_screen(x as f32, y as f32));

    let quad_stroke = Stroke::new(2.0, t.warning);
    for i in 0..4 {
        painter.line_segment([pts[i], pts[(i + 1) % 4]], quad_stroke);
    }

    if preview.path_doc.len() >= 2 {
        let scr: Vec<Pos2> = preview.path_doc.iter().map(|&[x, y]| xf.to_screen(x, y)).collect();
        let path_stroke = Stroke::new(1.5, t.warning);
        for win in scr.windows(2) {
            paint_dashed_line(painter, win[0], win[1], path_stroke);
        }
        if let Some(&first) = scr.first() {
            painter.circle_filled(first, 3.0, t.warning);
        }
        if let Some(&last) = scr.last() {
            painter.circle_stroke(last, 4.0, Stroke::new(1.4, t.warning));
        }
    }

    let tag = format!("PREVIEW: {}", preview.label);
    let g = painter.layout_no_wrap(tag, egui::FontId::monospace(9.0), t.warning);
    let chip_w = (g.size().x + 10.0).clamp(64.0, 220.0);
    let chip = clamp_preview_chip_rect(pts[0] + vec2(4.0, -18.0), vec2(chip_w, 15.0), canvas_rect);
    painter.rect_filled(chip, CornerRadius::from(3.0), t.card);
    painter.rect_stroke(chip, CornerRadius::from(3.0), Stroke::new(1.0, t.warning), egui::StrokeKind::Inside);
    painter
        .with_clip_rect(chip.shrink2(vec2(3.0, 1.0)))
        .galley(pos2(chip.left() + 5.0, chip.center().y - g.size().y * 0.5), g, t.warning);
}

fn apply_viewfinder_shake(cam: &CameraTrack, base: CameraPose, frame: usize, fps: f32) -> CameraPose {
    if !cam.has_shake() {
        return base;
    }
    let safe_fps = if fps.is_finite() && fps > 0.0 { f64::from(fps) } else { 24.0 };
    let f = frame as f64;
    let (mut dx, mut dy, mut drot) = cam.handheld.eval_offset(f / safe_fps);
    for imp in &cam.impact_shakes {
        let (ix, iy, ir) = imp.eval_offset(f, safe_fps);
        dx += ix;
        dy += iy;
        drot += ir;
    }
    let clamp_f = |v: f64, fallback: f32, lo: f32, hi: f32| -> f32 {
        let f32v = v as f32;
        if f32v.is_finite() { f32v.clamp(lo, hi) } else { fallback }
    };
    CameraPose {
        x: clamp_f(f64::from(base.x) + dx, base.x, -MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET),
        y: clamp_f(f64::from(base.y) + dy, base.y, -MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET),
        zoom: base.zoom,
        rotation: clamp_f(f64::from(base.rotation) + drot, base.rotation, -MAX_CAMERA_ROTATION, MAX_CAMERA_ROTATION),
    }
}

fn viewfinder_camera_pose(app: &PhotocraftApp, cam: &CameraTrack, frame: usize, fps: f32, edit_mode: bool) -> CameraPose {
    if edit_mode {
        return effective_edit_pose(app, cam, frame, fps);
    }
    if let Some((cid, f, preview_base)) = app.ui.timeline.camera_free_preview
        && cid == cam.id.0
        && f == frame
    {
        return apply_viewfinder_shake(cam, preview_base, frame, fps);
    }
    cam.eval_final_at(frame, fps)
}

fn paint_viewfinder_quad(
    painter: &egui::Painter,
    pts: [Pos2; 4],
    stroke_col: Color32,
    edit_mode: bool,
    locks: CameraChannelLocks,
    dimmed_for_preview: bool,
) {
    if dimmed_for_preview {
        let dimmed = Stroke::new(1.1, stroke_col.gamma_multiply(0.28));
        for i in 0..4 {
            paint_dashed_line(painter, pts[i], pts[(i + 1) % 4], dimmed);
        }
        return;
    }
    let stroke = Stroke::new(if edit_mode { 1.75 } else { 1.35 }, stroke_col);
    for i in 0..4 {
        if edit_mode && locks.x && locks.y {
            paint_dashed_line(painter, pts[i], pts[(i + 1) % 4], stroke);
        } else {
            painter.line_segment([pts[i], pts[(i + 1) % 4]], stroke);
        }
    }
}

fn cam_badge_rect(anchor: Pos2) -> Rect {
    Rect::from_min_size(anchor + vec2(4.0, 4.0), vec2(74.0, 15.0))
}

fn dolly_z_pill_rect(anchor: Pos2) -> Rect {
    Rect::from_min_size(anchor + vec2(82.0, 4.0), vec2(66.0, 15.0))
}

fn compute_dolly_z_drag(start_z: f32, start_scr: Pos2, cur_scr: Pos2, shift: bool) -> f32 {
    let delta_px = (cur_scr.x - start_scr.x) - (cur_scr.y - start_scr.y);
    let scale = if shift { 0.25 } else { 2.0 };
    photocraft_doc::camera::clamp_depth_z(start_z + delta_px * scale)
}

fn paint_viewfinder_cam_badge(painter: &egui::Painter, anchor: Pos2, zoom: f32, stroke_col: Color32, t: &Tokens) {
    let badge = cam_badge_rect(anchor);
    painter.rect_filled(badge, CornerRadius::from(3.0), t.card);
    painter.rect_stroke(badge, CornerRadius::from(3.0), Stroke::new(1.0, stroke_col), egui::StrokeKind::Inside);
    painter.text(
        badge.center(),
        egui::Align2::CENTER_CENTER,
        format!("CAM {:.2}x", zoom),
        egui::FontId::monospace(9.0),
        t.accent_text,
    );
}

fn paint_viewfinder_dolly_z_pill(
    painter: &egui::Painter,
    anchor: Pos2,
    cam_z: f32,
    highlighted: bool,
    locked: bool,
    stroke_col: Color32,
    t: &Tokens,
) {
    let pill = dolly_z_pill_rect(anchor);
    let (fill, stroke, text_col) = if locked {
        (t.field, Stroke::new(1.0, t.field_border), t.text_dim)
    } else if highlighted {
        (t.accent_soft, Stroke::new(1.2, t.accent), t.accent_text)
    } else {
        (t.card, Stroke::new(1.0, stroke_col), t.text)
    };
    painter.rect_filled(pill, CornerRadius::from(3.0), fill);
    painter.rect_stroke(pill, CornerRadius::from(3.0), stroke, egui::StrokeKind::Inside);
    painter.text(
        pill.center(),
        egui::Align2::CENTER_CENTER,
        format!("Z {:.0}", cam_z),
        egui::FontId::monospace(9.0),
        text_col,
    );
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
    let lens_preview = app.ui.timeline.camera_preset_preview.as_ref().is_some_and(|p| p.lens_preview);
    if app.ui.timeline.camera_view_active || lens_preview {
        return;
    }
    let Some(tl) = &doc.timeline else { return };
    let preset_preview_active = app.ui.timeline.camera_preset_preview.as_ref().is_some_and(|p| !p.lens_preview);
    let edit_mode = app.ui.timeline.camera_edit_on_canvas;
    let cam = if edit_mode { active_camera_for_edit(doc) } else { active_camera_for_preview(doc, tl.current) }
        .filter(|c| c.enabled || edit_mode);
    if (edit_mode || app.ui.timeline.camera_overlay_visible)
        && let Some(cam) = cam
    {
        let pose = viewfinder_camera_pose(app, cam, tl.current, tl.fps, edit_mode);
        let out_size = cam.output_size(doc.size);
        let pts: [Pos2; 4] = pose.viewport_corners_for_output(doc.size, out_size).map(|[x, y]| xf.to_screen(x as f32, y as f32));
        let locks = app.session.camera_channel_locks(doc.id, cam.id);

        let matte_opacity = crate::panels::timeline_camera::effective_matte_opacity(ui.ctx(), cam);
        paint_viewfinder_matte(painter, pts, rect, matte_opacity);

        if app.ui.timeline.camera_ghost_frames {
            paint_camera_ghost_frames(painter, xf, doc, cam, tl.current, tl.fps, t);
        }

        let stroke_col = if edit_mode { t.accent_text } else { t.accent };
        let dimmed_for_preview = preset_preview_active && !edit_mode;
        paint_viewfinder_quad(painter, pts, stroke_col, edit_mode, locks, dimmed_for_preview);
        if !dimmed_for_preview {
            paint_quad_safe_guides(painter, pts, cam.safe_guides, t);
            paint_motion_path(app, painter, xf, doc, cam, tl.current, tl.fps, rect, edit_mode, t);
            paint_viewfinder_cam_badge(painter, pts[0], pose.zoom, stroke_col, t);
            if cam.multiplane.enabled && edit_mode {
                let depth_pose = effective_depth_pose(app, cam, tl.current);
                let pill_hit = dolly_z_pill_rect(pts[0]).expand(3.0);
                let hovered = ui.ctx().input(|i| i.pointer.hover_pos()).is_some_and(|p| pill_hit.contains(p));
                let dragging = app
                    .ui
                    .timeline
                    .camera_drag
                    .is_some_and(|d| d.handle == CameraGizmoHandle::DollyZ && d.camera_id == cam.id.0);
                paint_viewfinder_dolly_z_pill(painter, pts[0], depth_pose.cam_z, hovered || dragging, locks.cam_z, stroke_col, t);
            }
        }

        if edit_mode {
            if let Some(box_drag) = app.ui.timeline.camera_frame_box_drag {
                let pctx = DragFramePreviewCtx { doc, cam, base_pose: pose, locks, box_drag };
                paint_drag_to_frame_preview(painter, xf, &pctx, t);
            }
            let piv_doc = app.ui.timeline.camera_pivot_doc.unwrap_or_else(|| default_pivot_doc(doc, pose));
            let piv_scr = xf.to_screen(piv_doc[0] as f32, piv_doc[1] as f32);
            paint_gizmo_handles(painter, pts, piv_scr, app.ui.timeline.camera_pivot_doc.is_some(), locks, t);
            paint_camera_edit_banner(app, ui, painter, rect, cam, locks, t);
        }
    }
    paint_preset_preview_if_any(app, painter, xf, doc, tl.current, rect, t);
}

fn handle_is_locked(handle: CameraGizmoHandle, locks: CameraChannelLocks) -> bool {
    match handle {
        CameraGizmoHandle::Pivot => false,
        CameraGizmoHandle::MoveBody | CameraGizmoHandle::MotionPathKey(_) => locks.x && locks.y,
        CameraGizmoHandle::CornerZoom(_) => locks.zoom,
        CameraGizmoHandle::OuterRotate => locks.rotation,
        CameraGizmoHandle::DollyZ => locks.cam_z,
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
        CameraGizmoHandle::MoveBody | CameraGizmoHandle::MotionPathKey(_) => {
            if dragging {
                CursorIcon::Grabbing
            } else {
                CursorIcon::Move
            }
        }
        CameraGizmoHandle::DollyZ => CursorIcon::ResizeHorizontal,
    }
}

fn hit_test_motion_path_key(pointer_scr: Pos2, doc: &Document, cam: &CameraTrack, fps: f32, xf: &ViewXform) -> Option<(u32, CameraPose)> {
    let doc_cx = doc.size.width as f32 * 0.5;
    let doc_cy = doc.size.height as f32 * 0.5;
    let mut best: Option<(u32, CameraPose, f32)> = None;
    for f in motion_path_key_frames(cam) {
        let pose = cam.eval_base_at(f as usize, fps);
        let pt = xf.to_screen(doc_cx + pose.x, doc_cy + pose.y);
        let d = pointer_scr.distance(pt);
        if d <= MOTION_KEY_HIT_PX && best.is_none_or(|(_, _, bd)| d < bd) {
            best = Some((f, pose, d));
        }
    }
    best.map(|(f, p, _)| (f, p))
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
        CameraGizmoHandle::MoveBody | CameraGizmoHandle::MotionPathKey(_) => {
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
        CameraGizmoHandle::DollyZ => {}
    }
    (pose, None)
}

fn commit_camera_drag(app: &mut PhotocraftApp, snap: CameraDragSnapshot) {
    if snap.handle == CameraGizmoHandle::Pivot || !snap.moved {
        return;
    }
    let default_tangent = app.ui.timeline.camera_graph.default_tangent;
    let def_t = crate::panels::timeline_camera::camera_interp_json(default_tangent);
    if snap.handle == CameraGizmoHandle::DollyZ {
        let cam_z_tr = app.session.active().and_then(|st| {
            st.doc
                .cameras
                .as_ref()
                .and_then(|r| r.camera(photocraft_doc::CameraId(snap.camera_id)))
                .or_else(|| active_camera_for_edit(&st.doc))
                .and_then(|c| c.channel_track(photocraft_doc::CameraTransformChannelId::CamZ))
                .cloned()
        });
        let has_depth_key = cam_z_tr.as_ref().is_some_and(|t| t.key_at(snap.frame as u32).is_some());
        if app.ui.timeline.camera_auto_key || has_depth_key {
            let mut m = serde_json::Map::new();
            m.insert("cameraId".into(), json!(snap.camera_id));
            m.insert("frame".into(), json!(snap.frame as u32));
            m.insert("channel".into(), json!("camZ"));
            m.insert("value".into(), json!(snap.current_depth_pose.cam_z));
            if !has_depth_key {
                m.insert("interp".into(), def_t);
            }
            let _ = app.run("animation.camera.setChannelKey", serde_json::Value::Object(m));
            app.ui.timeline.camera_depth_free_preview = None;
        } else if cam_z_tr.is_none() {
            let _ = app.run(
                "animation.camera.setMultiplane",
                json!({
                    "cameraId": snap.camera_id,
                    "camZ": snap.current_depth_pose.cam_z,
                }),
            );
            app.ui.timeline.camera_depth_free_preview = None;
        } else {
            app.ui.timeline.camera_depth_free_preview = Some((snap.camera_id, snap.frame, snap.current_depth_pose));
        }
        return;
    }
    let p = snap.current_pose;
    if matches!(snap.handle, CameraGizmoHandle::MotionPathKey(_)) {
        let _ = app.run(
            "animation.camera.setChannelKey",
            json!({
                "cameraId": snap.camera_id,
                "frame": snap.frame as u32,
                "channels": { "x": p.x, "y": p.y },
                "interp": def_t,
                "interpNewOnly": true,
            }),
        );
        return;
    }
    let cam_fps_opt = app.session.active().and_then(|st| {
        let fps = st.doc.timeline.as_ref().map_or(24.0, |tl| tl.fps);
        let cam = st
            .doc
            .cameras
            .as_ref()
            .and_then(|r| r.camera(photocraft_doc::CameraId(snap.camera_id)))
            .or_else(|| active_camera_for_edit(&st.doc))
            .cloned()?;
        Some((cam, fps))
    });
    if let Some((cam, fps)) = cam_fps_opt {
        if crate::panels::timeline_camera::changed_pose_channels(cam.eval_base_at(snap.frame, fps), p).is_empty() {
            app.ui.timeline.camera_free_preview = None;
            return;
        }
        match crate::panels::timeline_camera::apply_pose_update_action(
            &cam,
            snap.frame,
            fps,
            app.ui.timeline.camera_auto_key,
            default_tangent,
            p,
        ) {
            Ok((cmd, params)) => {
                let _ = app.run(cmd, params);
                app.ui.timeline.camera_free_preview = None;
            }
            Err(fp) => {
                app.ui.timeline.camera_free_preview = Some(fp);
            }
        }
    }
}

struct DragFrameInput<'a> {
    doc: &'a Document,
    cur: usize,
    fps: f32,
    cam: &'a CameraTrack,
    base_pose: CameraPose,
    locks: CameraChannelLocks,
}

fn handle_drag_to_frame_interaction(
    app: &mut PhotocraftApp,
    ctx: &egui::Context,
    response: &egui::Response,
    xf: &ViewXform,
    inp: &DragFrameInput<'_>,
) -> bool {
    if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        app.ui.timeline.camera_drag_to_frame = false;
        app.ui.timeline.camera_frame_box_drag = None;
        return true;
    }
    if app.ui.timeline.camera_frame_box_drag.is_none()
        && let Some(p) = response.hover_pos().or_else(|| response.interact_pointer_pos())
        && app.ui.timeline.camera_banner_rect.is_some_and(|r| r.contains(p))
    {
        return true;
    }
    if inp.cam.locked {
        ctx.set_cursor_icon(CursorIcon::NotAllowed);
        app.ui.timeline.camera_frame_box_drag = None;
        return true;
    }
    ctx.set_cursor_icon(CursorIcon::Crosshair);
    if response.drag_started_by(PointerButton::Primary)
        && let Some(start_scr) = ctx.input(|i| i.pointer.press_origin()).or_else(|| response.interact_pointer_pos())
    {
        let start_doc = xf.to_doc(start_scr);
        if start_doc.iter().all(|v| v.is_finite()) {
            app.ui.timeline.camera_frame_box_drag = Some((start_doc, start_doc));
        }
    }
    if response.dragged_by(PointerButton::Primary)
        && let Some((start_doc, _)) = app.ui.timeline.camera_frame_box_drag
        && let Some(cur_scr) = response.interact_pointer_pos()
    {
        let cur_doc = xf.to_doc(cur_scr);
        if cur_doc.iter().all(|v| v.is_finite()) {
            app.ui.timeline.camera_frame_box_drag = Some((start_doc, cur_doc));
        }
    }
    if response.drag_stopped()
        && let Some((a, b)) = app.ui.timeline.camera_frame_box_drag.take()
        && (b[0] - a[0]).abs() >= 4.0
        && (b[1] - a[1]).abs() >= 4.0
    {
        if let Some(framed) = crate::panels::timeline_camera::pose_to_frame_doc_rect(
            inp.doc.size,
            inp.cam.aspect_preset,
            [a[0], a[1], b[0], b[1]],
            1.0,
            inp.base_pose,
            inp.locks,
        ) {
            if crate::panels::timeline_camera::changed_pose_channels(inp.cam.eval_base_at(inp.cur, inp.fps), framed).is_empty() {
                app.ui.timeline.camera_free_preview = None;
            } else {
                match crate::panels::timeline_camera::apply_pose_update_action(
                    inp.cam,
                    inp.cur,
                    inp.fps,
                    app.ui.timeline.camera_auto_key,
                    app.ui.timeline.camera_graph.default_tangent,
                    framed,
                ) {
                    Ok((cmd, params)) => {
                        let _ = app.run(cmd, params);
                        app.ui.timeline.camera_free_preview = None;
                    }
                    Err(fp) => {
                        app.ui.timeline.camera_free_preview = Some(fp);
                    }
                }
            }
        }
        app.ui.timeline.camera_drag_to_frame = false;
        app.ui.timeline.camera_frame_box_drag = None;
    }
    true
}

struct GizmoHitCtx<'a> {
    doc: &'a Document,
    cam: &'a CameraTrack,
    cur: usize,
    fps: f32,
    base_pose: CameraPose,
    base_depth_pose: photocraft_doc::CameraDepthPose,
    locks: CameraChannelLocks,
    corners_scr: [Pos2; 4],
    piv_doc: [f64; 2],
    piv_scr: Pos2,
}

fn begin_camera_canvas_drag(
    start_scr: Pos2,
    xf: &ViewXform,
    hctx: &GizmoHitCtx<'_>,
) -> Option<CameraDragSnapshot> {
    let start_depth = hctx.base_depth_pose;
    if hctx.cam.multiplane.enabled && dolly_z_pill_rect(hctx.corners_scr[0]).expand(3.0).contains(start_scr) {
        if hctx.locks.cam_z {
            return None;
        }
        return Some(CameraDragSnapshot {
            camera_id: hctx.cam.id.0,
            frame: hctx.cur,
            handle: CameraGizmoHandle::DollyZ,
            start_pose: hctx.base_pose,
            current_pose: hctx.base_pose,
            start_depth_pose: start_depth,
            current_depth_pose: start_depth,
            start_pivot_doc: hctx.piv_doc,
            start_pointer_doc: xf.to_doc(start_scr),
            start_pointer_scr: start_scr,
            moved: false,
        });
    }
    let gizmo_hit = hit_test_gizmo(start_scr, hctx.corners_scr, hctx.piv_scr);
    let motion_hit = (!matches!(gizmo_hit, Some(CameraGizmoHandle::Pivot | CameraGizmoHandle::CornerZoom(_))))
        .then(|| hit_test_motion_path_key(start_scr, hctx.doc, hctx.cam, hctx.fps, xf))
        .flatten();
    if let Some((kf, key_pose)) = motion_hit {
        return Some(CameraDragSnapshot {
            camera_id: hctx.cam.id.0,
            frame: kf as usize,
            handle: CameraGizmoHandle::MotionPathKey(kf),
            start_pose: key_pose,
            current_pose: key_pose,
            start_depth_pose: start_depth,
            current_depth_pose: start_depth,
            start_pivot_doc: hctx.piv_doc,
            start_pointer_doc: xf.to_doc(start_scr),
            start_pointer_scr: start_scr,
            moved: false,
        });
    }
    gizmo_hit.map(|handle| CameraDragSnapshot {
        camera_id: hctx.cam.id.0,
        frame: hctx.cur,
        handle,
        start_pose: hctx.base_pose,
        current_pose: hctx.base_pose,
        start_depth_pose: start_depth,
        current_depth_pose: start_depth,
        start_pivot_doc: hctx.piv_doc,
        start_pointer_doc: xf.to_doc(start_scr),
        start_pointer_scr: start_scr,
        moved: false,
    })
}

fn update_camera_drag_step(
    app: &mut PhotocraftApp,
    snap: &mut CameraDragSnapshot,
    doc: &Document,
    cur_scr: Pos2,
    xf: &ViewXform,
    mods: Modifiers,
    locks: CameraChannelLocks,
) {
    if snap.handle == CameraGizmoHandle::DollyZ {
        if cur_scr.x.is_finite() && cur_scr.y.is_finite() {
            snap.current_depth_pose.cam_z = compute_dolly_z_drag(snap.start_depth_pose.cam_z, snap.start_pointer_scr, cur_scr, mods.shift);
            snap.moved = true;
        }
        return;
    }
    let cur_doc = xf.to_doc(cur_scr);
    if cur_doc.iter().all(|v| v.is_finite()) {
        let (next_pose, next_piv) = compute_drag_pose(snap, doc, cur_doc, mods, locks);
        snap.current_pose = next_pose;
        snap.moved = true;
        if let Some(np) = next_piv {
            app.ui.timeline.camera_pivot_doc = Some(np);
        }
    }
}

fn update_camera_hover_cursor(ctx: &egui::Context, p: Pos2, xf: &ViewXform, hctx: &GizmoHitCtx<'_>) {
    if hctx.cam.multiplane.enabled && dolly_z_pill_rect(hctx.corners_scr[0]).expand(3.0).contains(p) {
        ctx.set_cursor_icon(cursor_for_handle(CameraGizmoHandle::DollyZ, hctx.locks, false));
        return;
    }
    let gizmo_hit = hit_test_gizmo(p, hctx.corners_scr, hctx.piv_scr);
    if let Some(handle @ (CameraGizmoHandle::Pivot | CameraGizmoHandle::CornerZoom(_))) = gizmo_hit {
        ctx.set_cursor_icon(cursor_for_handle(handle, hctx.locks, false));
    } else if let Some((kf, _)) = hit_test_motion_path_key(p, hctx.doc, hctx.cam, hctx.fps, xf) {
        ctx.set_cursor_icon(cursor_for_handle(CameraGizmoHandle::MotionPathKey(kf), hctx.locks, false));
    } else if let Some(handle) = gizmo_hit {
        ctx.set_cursor_icon(cursor_for_handle(handle, hctx.locks, false));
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
    if super::camera_overlay::pip_owns_pointer(app, ctx, response) {
        return true;
    }
    if !app.ui.timeline.camera_edit_on_canvas || app.ui.timeline.camera_view_active {
        app.ui.timeline.camera_drag = None;
        app.ui.timeline.camera_drag_to_frame = false;
        app.ui.timeline.camera_frame_box_drag = None;
        return false;
    }
    let Some((doc, cur, fps, cam, locks, base_pose, base_depth_pose, out_size)) = app.session.active().and_then(|st| {
        let tl = st.doc.timeline.as_ref()?;
        let cam = active_camera_for_edit(&st.doc)?.clone();
        let locks = app.session.camera_channel_locks(st.doc.id, cam.id);
        let pose = effective_edit_pose(app, &cam, tl.current, tl.fps);
        let depth_pose = effective_depth_pose(app, &cam, tl.current);
        let out_size = cam.output_size(st.doc.size);
        Some((st.doc.clone(), tl.current, tl.fps, cam, locks, pose, depth_pose, out_size))
    }) else {
        app.ui.timeline.camera_drag = None;
        app.ui.timeline.camera_drag_to_frame = false;
        app.ui.timeline.camera_frame_box_drag = None;
        return false;
    };
    if app.ui.timeline.camera_drag_to_frame {
        let inp = DragFrameInput { doc: &doc, cur, fps, cam: &cam, base_pose, locks };
        return handle_drag_to_frame_interaction(app, ctx, response, xf, &inp);
    }

    let corners_scr: [Pos2; 4] = base_pose.viewport_corners_for_output(doc.size, out_size).map(|[x, y]| xf.to_screen(x as f32, y as f32));
    let piv_doc = app.ui.timeline.camera_pivot_doc.unwrap_or_else(|| default_pivot_doc(&doc, base_pose));
    let piv_scr = xf.to_screen(piv_doc[0] as f32, piv_doc[1] as f32);
    let hctx = GizmoHitCtx { doc: &doc, cam: &cam, cur, fps, base_pose, base_depth_pose, locks, corners_scr, piv_doc, piv_scr };

    if response.double_clicked()
        && ctx.input(|i| i.pointer.button_double_clicked(PointerButton::Primary))
        && let Some(p) = response.interact_pointer_pos()
        && matches!(hit_test_gizmo(p, corners_scr, piv_scr), Some(CameraGizmoHandle::Pivot))
    {
        app.ui.timeline.camera_pivot_doc = None;
        app.ui.timeline.camera_drag = None;
        return true;
    }

    if app.ui.timeline.camera_drag.is_some_and(|d| d.handle == CameraGizmoHandle::DollyZ)
        && ctx.input(|i| i.key_pressed(egui::Key::Escape))
    {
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
    {
        app.ui.timeline.camera_drag = begin_camera_canvas_drag(start_scr, xf, &hctx);
    }

    if response.dragged_by(PointerButton::Primary)
        && let Some(mut snap) = app.ui.timeline.camera_drag
    {
        if let Some(cur_scr) = response.interact_pointer_pos() {
            update_camera_drag_step(app, &mut snap, &doc, cur_scr, xf, mods, locks);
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

    if let Some(p) = response.hover_pos() {
        update_camera_hover_cursor(ctx, p, xf, &hctx);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strictly_in_convex_quad(p: Pos2, q: [Pos2; 4]) -> bool {
        let mut sign = 0i8;
        for i in 0..4 {
            let a = q[i];
            let b = q[(i + 1) % 4];
            let cross = (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
            if cross.abs() <= 1e-2 {
                return false;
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

    #[test]
    fn exterior_matte_quads_cover_rotated_frame_without_nan_or_overlap() {
        let rect = Rect::from_min_max(pos2(0.0, 0.0), pos2(800.0, 600.0));
        let center = pos2(430.0, 290.0);
        let angle = 37.0_f32.to_radians();
        let (s, c) = angle.sin_cos();
        let hw = 160.0_f32;
        let hh = 90.0_f32;
        let rot = |dx: f32, dy: f32| pos2(center.x + dx * c - dy * s, center.y + dx * s + dy * c);
        let pts = [rot(-hw, -hh), rot(hw, -hh), rot(hw, hh), rot(-hw, hh)];

        let quads = build_exterior_matte_quads(pts, rect).expect("valid rotated quad produces 4 exterior matte quads");
        for q in &quads {
            for p in q {
                assert!(p.x.is_finite() && p.y.is_finite(), "matte vertex must be finite: {p:?}");
            }
        }

        // Points strictly inside the camera frame must not lie inside any exterior matte quad.
        assert_eq!(quads.iter().filter(|q| strictly_in_convex_quad(center, **q)).count(), 0);

        // Sample exterior points across the entire canvas rect: no point may belong to > 1 quad (zero overlap),
        // and every point strictly outside the rotated frame must be covered by at least 1 quad (no gaps).
        let mut tested_exterior = 0usize;
        for gy in (15..600).step_by(30) {
            for gx in (15..800).step_by(30) {
                let p = pos2(gx as f32, gy as f32);
                let strict_hits = quads.iter().filter(|q| strictly_in_convex_quad(p, **q)).count();
                assert!(strict_hits <= 1, "double-alpha overlap detected at {p:?}: {strict_hits} quads");
                if !point_in_convex_quad(p, pts) {
                    let cover_hits = quads.iter().filter(|q| point_in_convex_quad(p, **q)).count();
                    assert!(cover_hits >= 1, "uncovered exterior gap at {p:?}");
                    tested_exterior += 1;
                }
            }
        }
        assert!(tested_exterior > 100);

        // Degenerate / zero-area and non-finite quads return None cleanly.
        assert!(build_exterior_matte_quads([center; 4], rect).is_none());
        assert!(build_exterior_matte_quads([pos2(f32::NAN, 0.0), pts[1], pts[2], pts[3]], rect).is_none());
    }

    #[test]
    fn clamp_preview_chip_rect_stays_inside_canvas_bounds() {
        let canvas = Rect::from_min_max(pos2(20.0, 30.0), pos2(620.0, 430.0));
        let chip_size = vec2(120.0, 15.0);
        let anchors = [
            pos2(200.0, -40.0),  // above top edge
            pos2(-30.0, 200.0),  // left of left edge
            pos2(700.0, 200.0),  // past right edge
            pos2(200.0, 500.0),  // below bottom edge
            pos2(-10.0, -10.0),  // top-left outside
            pos2(900.0, 900.0),  // bottom-right outside
            pos2(250.0, 180.0),  // inside canvas
        ];
        for anchor in anchors {
            let chip = clamp_preview_chip_rect(anchor, chip_size, canvas);
            assert!(canvas.contains_rect(chip), "chip {chip:?} escaped canvas {canvas:?} for anchor {anchor:?}");
            assert!(chip.left() >= canvas.left() + 4.0);
            assert!(chip.right() <= canvas.right() - 4.0);
            assert!(chip.top() >= canvas.top() + 4.0);
            assert!(chip.bottom() <= canvas.bottom() - 4.0);
            assert_eq!(chip.size(), chip_size);
        }
        let non_finite_anchors = [
            pos2(f32::NAN, 100.0),
            pos2(100.0, f32::INFINITY),
            pos2(f32::NEG_INFINITY, f32::NAN),
        ];
        for anchor in non_finite_anchors {
            let chip = clamp_preview_chip_rect(anchor, chip_size, canvas);
            assert!(
                chip.min.x.is_finite() && chip.min.y.is_finite() && chip.max.x.is_finite() && chip.max.y.is_finite(),
                "chip {chip:?} must have finite coordinates for anchor {anchor:?}"
            );
            assert!(canvas.contains_rect(chip), "chip {chip:?} escaped canvas {canvas:?} for anchor {anchor:?}");
            assert!(chip.left() >= canvas.left() + 4.0);
            assert!(chip.right() <= canvas.right() - 4.0);
            assert!(chip.top() >= canvas.top() + 4.0);
            assert!(chip.bottom() <= canvas.bottom() - 4.0);
            assert_eq!(chip.size(), chip_size);
        }
    }

    #[test]
    fn dolly_z_pill_does_not_overlap_cam_badge() {
        for anchor in [pos2(0.0, 0.0), pos2(120.0, 85.0), pos2(-40.0, 300.0)] {
            let badge = cam_badge_rect(anchor);
            let pill = dolly_z_pill_rect(anchor);
            assert!(!badge.intersects(pill), "pill {pill:?} must not overlap badge {badge:?}");
            assert!((pill.left() - badge.right() - 4.0).abs() < 1e-4);
            assert!((pill.top() - badge.top()).abs() < 1e-4);
            assert!((pill.height() - badge.height()).abs() < 1e-4);
            assert_eq!(pill.size(), vec2(66.0, 15.0));
        }
    }

    #[test]
    fn dolly_z_drag_math_respects_shift_precision_and_max_depth_clamping() {
        let start = pos2(200.0, 150.0);
        // Right (+25px) -> +50.0 normal, +6.25 with Shift.
        assert!((compute_dolly_z_drag(10.0, start, pos2(225.0, 150.0), false) - 60.0).abs() < 1e-4);
        assert!((compute_dolly_z_drag(10.0, start, pos2(225.0, 150.0), true) - 16.25).abs() < 1e-4);
        // Up (-20px Y) -> positive Z (+40.0 normal, +5.0 Shift).
        assert!((compute_dolly_z_drag(0.0, start, pos2(200.0, 130.0), false) - 40.0).abs() < 1e-4);
        assert!((compute_dolly_z_drag(0.0, start, pos2(200.0, 130.0), true) - 5.0).abs() < 1e-4);
        // Left (-15px) & Down (+10px Y) -> negative Z (-50.0 normal, -6.25 Shift).
        assert!((compute_dolly_z_drag(0.0, start, pos2(185.0, 160.0), false) + 50.0).abs() < 1e-4);
        assert!((compute_dolly_z_drag(0.0, start, pos2(185.0, 160.0), true) + 6.25).abs() < 1e-4);
        // Clamping at +/- MAX_DEPTH_Z and non-finite safety.
        let max_z = photocraft_doc::camera::MAX_DEPTH_Z;
        assert_eq!(compute_dolly_z_drag(max_z - 10.0, start, pos2(start.x + 500.0, start.y), false), max_z);
        assert_eq!(compute_dolly_z_drag(-max_z + 10.0, start, pos2(start.x - 500.0, start.y), false), -max_z);
        assert_eq!(compute_dolly_z_drag(0.0, start, pos2(f32::NAN, start.y), false), 0.0);
    }

    #[test]
    fn dolly_z_second_drag_with_auto_key_off_starts_from_preview_depth() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), Default::default());
        app.run("file.new", json!({ "width": 320, "height": 240 })).unwrap();
        let doc = app.session.active().expect("active document").doc.clone();
        let mut cam = CameraTrack::default();
        cam.multiplane.enabled = true;
        cam.multiplane.cam_z = 0.0;
        let cur = 5usize;
        app.ui.timeline.camera_auto_key = false;
        app.ui.timeline.camera_depth_free_preview = Some((
            cam.id.0,
            cur,
            photocraft_doc::CameraDepthPose { cam_z: 200.0, focus_z: 0.0 },
        ));
        let base_depth_pose = effective_depth_pose(&app, &cam, cur);
        assert!((base_depth_pose.cam_z - 200.0).abs() < 1e-4);

        let base_pose = CameraPose::default();
        let out_size = cam.output_size(doc.size);
        let xf = ViewXform {
            rect: Rect::from_min_size(pos2(0.0, 0.0), vec2(800.0, 600.0)),
            zoom: 1.0,
            center: [160.0, 120.0],
            flip: false,
            rotation: 0.0,
            aspect: 1.0,
        };
        let corners_scr: [Pos2; 4] = base_pose
            .viewport_corners_for_output(doc.size, out_size)
            .map(|[x, y]| xf.to_screen(x as f32, y as f32));
        let piv_doc = default_pivot_doc(&doc, base_pose);
        let piv_scr = xf.to_screen(piv_doc[0] as f32, piv_doc[1] as f32);
        let hctx = GizmoHitCtx {
            doc: &doc,
            cam: &cam,
            cur,
            fps: 24.0,
            base_pose,
            base_depth_pose,
            locks: CameraChannelLocks::default(),
            corners_scr,
            piv_doc,
            piv_scr,
        };
        let start_scr = dolly_z_pill_rect(corners_scr[0]).center();
        let drag = begin_camera_canvas_drag(start_scr, &xf, &hctx).expect("DollyZ pill must start drag");
        assert_eq!(drag.handle, CameraGizmoHandle::DollyZ);
        assert!(
            (drag.start_depth_pose.cam_z - 200.0).abs() < 1e-4,
            "expected DollyZ drag to seed from preview cam_z=200.0, got {}",
            drag.start_depth_pose.cam_z
        );
        assert!((drag.current_depth_pose.cam_z - 200.0).abs() < 1e-4);
    }

    #[test]
    fn motion_path_and_ghost_frames_read_per_channel_tracks() {
        use photocraft_doc::CameraTransformChannelId as Ch;
        use photocraft_doc::motion::ScalarKey;

        let doc = Document::new(
            "cam-tracks",
            photocraft_geom::Size::new(320, 240),
            photocraft_color::ColorMode::Rgb,
            photocraft_color::SampleType::U8,
        );
        let mut cam = CameraTrack::default();
        cam.set_channel_key(Ch::X, ScalarKey { frame: 0, value: -50.0, interp: CameraInterp::Linear, breakdown: false });
        cam.set_channel_key(Ch::X, ScalarKey { frame: 10, value: 80.0, interp: CameraInterp::Linear, breakdown: false });
        cam.set_channel_key(Ch::Zoom, ScalarKey { frame: 5, value: 1.5, interp: CameraInterp::Linear, breakdown: false });
        assert!(cam.keys.is_empty(), "legacy cam.keys must stay empty");

        assert_eq!(motion_path_key_frames(&cam), [0, 10]);
        assert_eq!(cam.all_transform_key_frames(), [0, 5, 10]);

        let xf = ViewXform {
            rect: Rect::from_min_size(pos2(0.0, 0.0), vec2(800.0, 600.0)),
            zoom: 1.0,
            center: [160.0, 120.0],
            flip: false,
            rotation: 0.0,
            aspect: 1.0,
        };
        let p0 = xf.to_screen(160.0 - 50.0, 120.0);
        let p10 = xf.to_screen(160.0 + 80.0, 120.0);
        let (hit0_f, hit0_pose) = hit_test_motion_path_key(p0, &doc, &cam, 24.0, &xf).expect("F0 motion path key must hit");
        assert_eq!(hit0_f, 0);
        assert!((hit0_pose.x - (-50.0)).abs() < 1e-4);

        let (hit10_f, hit10_pose) = hit_test_motion_path_key(p10, &doc, &cam, 24.0, &xf).expect("F10 motion path key must hit");
        assert_eq!(hit10_f, 10);
        assert!((hit10_pose.x - 80.0).abs() < 1e-4);
    }
}
