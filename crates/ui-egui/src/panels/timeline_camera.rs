//! On-demand 2D animation camera toolbar controls and pinned camera keyframe row.

use egui::{Pos2, Rect, RichText, Sense, Stroke, StrokeKind, pos2, vec2};
use photocraft_doc::{CameraInterp, CameraTrack, Timeline};
use serde_json::{Value, json};

use crate::theme::Tokens;

/// Height of the optional on-demand 2D Camera keyframe track row (0 when absent).
pub(crate) const CAMERA_ROW_H: f32 = 22.0;

#[derive(Default)]
pub(crate) struct CameraMenuResult {
    pub stop: bool,
    pub actions: Vec<(&'static str, Value)>,
    pub toggle_camera_view: bool,
    pub set_overlay_visible: Option<bool>,
    pub toggle_edit_on_canvas: bool,
    pub scrubbed_frame: Option<usize>,
}

fn interp_key_str(interp: CameraInterp) -> &'static str {
    match interp {
        CameraInterp::Hold => "hold",
        CameraInterp::Linear => "linear",
        CameraInterp::EaseIn => "easeIn",
        CameraInterp::EaseOut => "easeOut",
        CameraInterp::EaseInOut => "easeInOut",
        CameraInterp::Bezier { .. } => "bezier",
    }
}

fn camera_pose_controls(ui: &mut egui::Ui, t: &Tokens, cam: &CameraTrack, cur: usize, res: &mut CameraMenuResult) {
    let pose = cam.eval_at(cur);
    let existing = cam.key_at(cur as u32);
    let mut x = pose.x;
    let mut y = pose.y;
    let mut zoom = pose.zoom;
    let mut rot = pose.rotation;

    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(RichText::new("X").color(t.text_dim));
        changed |= ui.add(egui::DragValue::new(&mut x).speed(1.0).range(-100_000.0..=100_000.0).suffix(" px")).changed();
        ui.label(RichText::new("Y").color(t.text_dim));
        changed |= ui.add(egui::DragValue::new(&mut y).speed(1.0).range(-100_000.0..=100_000.0).suffix(" px")).changed();
    });
    ui.horizontal(|ui| {
        ui.label(RichText::new("Zoom").color(t.text_dim));
        changed |= ui.add(egui::DragValue::new(&mut zoom).speed(0.02).range(0.05..=20.0).suffix("x")).changed();
        ui.label(RichText::new("Rot").color(t.text_dim));
        changed |= ui.add(egui::DragValue::new(&mut rot).speed(0.5).range(-3600.0..=3600.0).suffix(" deg")).changed();
    });
    if changed {
        res.stop = true;
        res.actions.push(("animation.camera.setKey", json!({ "frame": cur, "x": x, "y": y, "zoom": zoom, "rotation": rot })));
    }

    let active_interp = existing.map(|k| k.interp).unwrap_or(CameraInterp::Linear);
    ui.horizontal(|ui| {
        ui.label(RichText::new("Interp").color(t.text_dim));
        for (val, label) in [(CameraInterp::Hold, "Hold"), (CameraInterp::Linear, "Linear"), (CameraInterp::EaseInOut, "Ease")] {
            if ui.selectable_label(active_interp == val, label).clicked() {
                res.stop = true;
                res.actions.push(("animation.camera.setKey", json!({ "frame": cur, "interp": interp_key_str(val) })));
            }
        }
    });

    ui.horizontal(|ui| {
        if ui.button(tl!("Set Key")).clicked() {
            res.stop = true;
            res.actions.push(("animation.camera.setKey", json!({ "frame": cur })));
        }
        if ui.add_enabled(existing.is_some(), egui::Button::new(tl!("Delete Key"))).clicked() {
            res.stop = true;
            res.actions.push(("animation.camera.deleteKey", json!({ "frame": cur })));
        }
        if ui.button(tl!("Reset")).clicked() {
            res.stop = true;
            res.actions.push(("animation.camera.setKey", json!({ "frame": cur, "x": 0.0, "y": 0.0, "zoom": 1.0, "rotation": 0.0 })));
        }
    });
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn camera_toolbar_dropdown(
    ui: &mut egui::Ui,
    t: &Tokens,
    tl: &Timeline,
    camera_view_active: bool,
    camera_overlay_visible: bool,
    camera_edit_on_canvas: bool,
    res: &mut CameraMenuResult,
) {
    let active = tl.camera.as_ref().is_some_and(|c| c.enabled) || camera_view_active;
    let tip = tl!("2D Animation Camera: Pan, zoom, and rotate keyframes + Camera View");
    let (rect, resp) = ui.allocate_exact_size(vec2(34.0, 22.0), Sense::click());
    let open = egui::Popup::is_id_open(ui.ctx(), egui::Popup::default_response_id(&resp));
    let (fill, stroke, tint) = if active || open {
        (t.accent_soft, Stroke::new(1.0, t.accent), t.accent_text)
    } else if resp.hovered() {
        (t.hover, Stroke::new(1.0, t.field_border), t.text)
    } else {
        (t.field, Stroke::new(1.0, t.field_border), t.icon)
    };
    ui.painter().rect_filled(rect, egui::CornerRadius::from(t.radius_sm), fill);
    ui.painter().rect_stroke(rect, egui::CornerRadius::from(t.radius_sm), stroke, StrokeKind::Inside);
    let icon_rect = Rect::from_min_max(rect.min + vec2(3.0, 0.0), pos2(rect.left() + 19.0, rect.bottom()));
    let arrow_rect = Rect::from_min_max(pos2(rect.right() - 13.0, rect.top()), rect.max - vec2(2.0, 0.0));
    crate::icons::paint(ui, icon_rect, "scan", 13.0, tint);
    crate::icons::paint(ui, arrow_rect, "chevron-down", 10.0, tint);
    let resp = resp.on_hover_text(tip);
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, tl!("Timeline camera")));

    egui::Popup::menu(&resp).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside).show(|ui| {
        ui.set_min_width(235.0);
        let Some(cam) = &tl.camera else {
            if ui.button(tl!("Add 2D Camera Track")).clicked() {
                res.stop = true;
                res.actions.push(("animation.camera.enable", json!({ "enabled": true })));
                ui.close();
            }
            ui.weak(tl!("Animate camera pan, zoom, and rotation."));
            return;
        };
        let cur = tl.current.min(tl.duration.saturating_sub(1));
        let mut enabled = cam.enabled;
        if ui.checkbox(&mut enabled, tl!("Enable 2D Camera")).clicked() {
            res.actions.push(("animation.camera.enable", json!({ "enabled": enabled })));
        }
        let mut view_on = camera_view_active;
        if ui.checkbox(&mut view_on, tl!("Camera View (Live Preview)")).clicked() {
            res.toggle_camera_view = true;
        }
        let mut show_ov = camera_overlay_visible;
        if ui.checkbox(&mut show_ov, tl!("Show Viewfinder Frame")).clicked() {
            res.set_overlay_visible = Some(show_ov);
        }
        let mut drag_on = camera_edit_on_canvas;
        if ui.checkbox(&mut drag_on, tl!("Drag Camera on Canvas")).clicked() {
            res.toggle_edit_on_canvas = true;
        }
        ui.separator();
        camera_pose_controls(ui, t, cam, cur, res);
        ui.separator();
        if ui.button(tl!("Remove Camera Track")).clicked() {
            res.stop = true;
            res.actions.push(("animation.camera.remove", json!({})));
            ui.close();
        }
    });
}

/// Paints the pinned `"CAM"` label cell in the Multi-Track Stack left header column.
pub(crate) fn paint_camera_stack_header(
    ui: &mut egui::Ui,
    t: &Tokens,
    row_rect: Rect,
    cam: &CameraTrack,
    names_collapsed: bool,
    res: &mut CameraMenuResult,
) {
    ui.painter().rect_filled(row_rect.shrink2(vec2(0.0, 0.5)), egui::CornerRadius::ZERO, t.card);
    let dot_rect = Rect::from_min_size(pos2(row_rect.left() + 6.0, row_rect.top() + 3.0), vec2(16.0, CAMERA_ROW_H - 6.0));
    let dot_resp = ui.interact(dot_rect, ui.make_persistent_id("tl-cam-toggle"), Sense::click());
    crate::icons::paint(ui, dot_rect, "scan", 12.0, if cam.enabled { t.accent } else { t.text_dim });
    let dot_resp = dot_resp.on_hover_text(if cam.enabled { tl!("Disable 2D Camera") } else { tl!("Enable 2D Camera") });
    dot_resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, tl!("Toggle 2D Camera")));
    if dot_resp.clicked() {
        res.actions.push(("animation.camera.enable", json!({ "enabled": !cam.enabled })));
    }
    if !names_collapsed {
        ui.painter().text(
            pos2(dot_rect.right() + 4.0, row_rect.center().y),
            egui::Align2::LEFT_CENTER,
            "CAM",
            egui::FontId::monospace(10.0),
            if cam.enabled { t.accent_text } else { t.text_dim },
        );
    }
}

fn diamond_points(center: Pos2, r: f32) -> Vec<Pos2> {
    vec![pos2(center.x, center.y - r), pos2(center.x + r, center.y), pos2(center.x, center.y + r), pos2(center.x - r, center.y)]
}

/// Paints and handles interaction on the on-demand 2D Camera keyframe row.
#[allow(clippy::too_many_arguments)]
pub(crate) fn paint_camera_track_row(
    ui: &mut egui::Ui,
    t: &Tokens,
    cam: &CameraTrack,
    track_rect: Rect,
    content_x0: f32,
    p: f32,
    first_vis: usize,
    last_vis: usize,
    len: usize,
    cur: usize,
    id_salt: &str,
    res: &mut CameraMenuResult,
) {
    let painter = ui.painter().with_clip_rect(track_rect);
    painter.rect_filled(track_rect, egui::CornerRadius::ZERO, t.chrome);
    painter.line_segment([track_rect.left_bottom(), track_rect.right_bottom()], Stroke::new(1.0, t.card_border));

    let span_y = track_rect.center().y;
    let bar_col = if cam.enabled { t.accent_border } else { t.card_border };
    if let (Some(first_k), Some(last_k)) = (cam.keys.first(), cam.keys.last())
        && cam.keys.len() >= 2
    {
        let x0 = content_x0 + (first_k.frame as f32 + 0.5) * p;
        let x1 = content_x0 + (last_k.frame as f32 + 0.5) * p;
        painter.line_segment([pos2(x0, span_y), pos2(x1, span_y)], Stroke::new(1.5, bar_col));
    }

    if (first_vis..=last_vis).contains(&cur) {
        let cur_rect = Rect::from_min_size(pos2(content_x0 + cur as f32 * p, track_rect.top()), vec2(p, CAMERA_ROW_H)).shrink2(vec2(0.5, 1.0));
        painter.rect_filled(cur_rect, egui::CornerRadius::from(2.0), t.accent_soft);
    }

    for k in &cam.keys {
        let kf = k.frame as usize;
        if !(first_vis..=last_vis).contains(&kf) {
            continue;
        }
        let cx = content_x0 + (kf as f32 + 0.5) * p;
        let col = if kf == cur { t.accent_text } else if cam.enabled { t.accent } else { t.text_dim };
        painter.add(egui::Shape::convex_polygon(diamond_points(pos2(cx, span_y), 4.5), col, Stroke::new(1.0, t.card)));
    }

    let resp = ui.interact(track_rect, ui.make_persistent_id(("tl-cam-track", id_salt)), Sense::click_and_drag());
    let hovered_frame = ui.input(|i| i.pointer.interact_pos().or_else(|| i.pointer.hover_pos())).map(|pos| {
        (((pos.x - content_x0) / p).floor() as isize).clamp(0, (len.saturating_sub(1)) as isize) as usize
    });
    if (resp.clicked() || resp.dragged())
        && let Some(target) = hovered_frame
        && target != cur
    {
        res.stop = true;
        res.scrubbed_frame = Some(target);
        res.actions.push(("timeline.setFrame", json!({ "frame": target })));
    }
    let ctx_frame = hovered_frame.unwrap_or(cur);
    let has_here = cam.key_at(ctx_frame as u32).is_some();
    resp.context_menu(|ui| {
        ui.label(RichText::new(format!("Camera Frame {}", ctx_frame + 1)).strong().color(t.text));
        ui.separator();
        if ui.button(tl!("Set / Update Camera Keyframe")).clicked() {
            res.stop = true;
            res.actions.push(("animation.camera.setKey", json!({ "frame": ctx_frame })));
            ui.close();
        }
        for (val, label) in [(CameraInterp::Hold, "Hold"), (CameraInterp::Linear, "Linear"), (CameraInterp::EaseInOut, "Ease In/Out")] {
            if ui.button(format!("Interp: {label}")).clicked() {
                res.stop = true;
                res.actions.push(("animation.camera.setKey", json!({ "frame": ctx_frame, "interp": interp_key_str(val) })));
                ui.close();
            }
        }
        if ui.add_enabled(has_here, egui::Button::new(tl!("Delete Camera Keyframe"))).clicked() {
            res.stop = true;
            res.actions.push(("animation.camera.deleteKey", json!({ "frame": ctx_frame })));
            ui.close();
        }
    });
}
