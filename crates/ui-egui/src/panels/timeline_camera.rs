//! On-demand 2D animation camera toolbar controls and pinned camera keyframe row.

use egui::{Pos2, Rect, RichText, Sense, Stroke, StrokeKind, pos2, vec2};
use photocraft_doc::camera::{MAX_SHUTTER_ANGLE, MAX_MOTION_BLUR_SAMPLES, MIN_MOTION_BLUR_SAMPLES};
use photocraft_doc::{CameraAspectPreset, CameraInterp, CameraPose, CameraTrack, Document, Timeline};
use photocraft_engine::CameraChannelLocks;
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
    pub set_auto_key: Option<bool>,
    pub reset_pivot: bool,
    pub fit_camera_to_view: bool,
    pub set_free_preview: Option<(u64, usize, CameraPose)>,
    pub scrubbed_frame: Option<usize>,
}

pub(crate) struct CameraDropdownState<'a> {
    pub doc: Option<&'a Document>,
    pub tl: &'a Timeline,
    pub locks: CameraChannelLocks,
    pub camera_view_active: bool,
    pub camera_overlay_visible: bool,
    pub camera_edit_on_canvas: bool,
    pub camera_auto_key: bool,
    pub free_preview: Option<(u64, usize, CameraPose)>,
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

fn lock_icon_button(ui: &mut egui::Ui, t: &Tokens, label: &str, locked: bool) -> bool {
    let (rect, resp) = ui.allocate_exact_size(vec2(18.0, 18.0), Sense::click());
    let (fill, stroke, tint) = if locked {
        (t.accent_soft, Stroke::new(1.0, t.accent), t.accent_text)
    } else if resp.hovered() {
        (t.hover, Stroke::new(1.0, t.field_border), t.text)
    } else {
        (t.field, Stroke::new(1.0, t.field_border), t.text_dim)
    };
    ui.painter().rect_filled(rect, egui::CornerRadius::from(t.radius_sm), fill);
    ui.painter().rect_stroke(rect, egui::CornerRadius::from(t.radius_sm), stroke, StrokeKind::Inside);
    crate::icons::paint(ui, rect, if locked { "lock" } else { "lock-open" }, 11.0, tint);
    let resp = resp.on_hover_text(label);
    resp.widget_info(|| egui::WidgetInfo::selected(egui::Role::Button, true, locked, label));
    resp.clicked()
}

fn push_pose_update(
    cam: &CameraTrack,
    cur: usize,
    auto_key: bool,
    pose: CameraPose,
    res: &mut CameraMenuResult,
) {
    res.stop = true;
    if auto_key {
        res.actions.push((
            "animation.camera.setKey",
            json!({
                "cameraId": cam.id.0,
                "frame": cur,
                "x": pose.x,
                "y": pose.y,
                "zoom": pose.zoom,
                "rotation": pose.rotation,
            }),
        ));
    } else {
        res.set_free_preview = Some((cam.id.0, cur, pose));
    }
}

fn camera_mode_toggles(ui: &mut egui::Ui, cam: &CameraTrack, state: &CameraDropdownState<'_>, res: &mut CameraMenuResult) {
    let mut enabled = cam.enabled;
    if ui.checkbox(&mut enabled, tl!("Enable 2D Camera")).clicked() {
        res.actions.push(("animation.camera.enable", json!({ "cameraId": cam.id.0, "enabled": enabled })));
    }
    let mut view_on = state.camera_view_active;
    if ui.checkbox(&mut view_on, tl!("Look Through Camera")).clicked() {
        res.toggle_camera_view = true;
    }
    let mut edit_on = state.camera_edit_on_canvas;
    if ui.checkbox(&mut edit_on, tl!("Camera Edit Mode")).clicked() {
        res.toggle_edit_on_canvas = true;
    }
    let mut show_ov = state.camera_overlay_visible;
    if ui.checkbox(&mut show_ov, tl!("Show Viewfinder Frame")).clicked() {
        res.set_overlay_visible = Some(show_ov);
    }
    ui.horizontal(|ui| {
        let mut auto_key = state.camera_auto_key;
        if ui.checkbox(&mut auto_key, tl!("Auto-Key")).clicked() {
            res.set_auto_key = Some(auto_key);
        }
        if ui.button(tl!("Fit Camera to View")).clicked() {
            res.fit_camera_to_view = true;
        }
    });
}

fn camera_reset_buttons(
    ui: &mut egui::Ui,
    cam: &CameraTrack,
    cur: usize,
    pose: CameraPose,
    locks: CameraChannelLocks,
    auto_key: bool,
    res: &mut CameraMenuResult,
) {
    ui.horizontal_wrapped(|ui| {
        if ui.add_enabled(!(locks.x && locks.y), egui::Button::new(tl!("Reset Pos"))).clicked() {
            let mut next = pose;
            if !locks.x {
                next.x = 0.0;
            }
            if !locks.y {
                next.y = 0.0;
            }
            push_pose_update(cam, cur, auto_key, next, res);
        }
        if ui.add_enabled(!locks.zoom, egui::Button::new(tl!("Reset Zoom"))).clicked() {
            let next = CameraPose { zoom: 1.0, ..pose };
            push_pose_update(cam, cur, auto_key, next, res);
        }
        if ui.add_enabled(!locks.rotation, egui::Button::new(tl!("Reset Rot"))).clicked() {
            let next = CameraPose { rotation: 0.0, ..pose };
            push_pose_update(cam, cur, auto_key, next, res);
        }
        if ui.button(tl!("Reset Pivot")).clicked() {
            res.reset_pivot = true;
        }
        if ui.button(tl!("Reset All")).clicked() {
            let mut next = pose;
            if !locks.x {
                next.x = 0.0;
            }
            if !locks.y {
                next.y = 0.0;
            }
            if !locks.zoom {
                next.zoom = 1.0;
            }
            if !locks.rotation {
                next.rotation = 0.0;
            }
            res.reset_pivot = true;
            push_pose_update(cam, cur, auto_key, next, res);
        }
    });
}

fn camera_pose_controls(
    ui: &mut egui::Ui,
    t: &Tokens,
    cam: &CameraTrack,
    cur: usize,
    state: &CameraDropdownState<'_>,
    res: &mut CameraMenuResult,
) {
    let base_pose = if let Some((cid, f, p)) = state.free_preview
        && cid == cam.id.0
        && f == cur
    {
        p
    } else {
        cam.eval_base_at(cur, state.tl.fps)
    };
    let locks = state.locks;
    let mut x = base_pose.x;
    let mut y = base_pose.y;
    let mut zoom = base_pose.zoom;
    let mut rot = base_pose.rotation;
    let mut changed = false;

    ui.horizontal(|ui| {
        if lock_icon_button(ui, t, tl!("Lock X"), locks.x) {
            res.actions.push(("animation.camera.setLocks", json!({ "cameraId": cam.id.0, "lockX": !locks.x })));
        }
        ui.label(RichText::new("X").color(t.text_dim));
        changed |= ui.add_enabled(!locks.x, egui::DragValue::new(&mut x).speed(1.0).range(-100_000.0..=100_000.0).suffix(" px")).changed();
        if lock_icon_button(ui, t, tl!("Lock Y"), locks.y) {
            res.actions.push(("animation.camera.setLocks", json!({ "cameraId": cam.id.0, "lockY": !locks.y })));
        }
        ui.label(RichText::new("Y").color(t.text_dim));
        changed |= ui.add_enabled(!locks.y, egui::DragValue::new(&mut y).speed(1.0).range(-100_000.0..=100_000.0).suffix(" px")).changed();
    });
    ui.horizontal(|ui| {
        if lock_icon_button(ui, t, tl!("Lock Zoom"), locks.zoom) {
            res.actions.push(("animation.camera.setLocks", json!({ "cameraId": cam.id.0, "lockZoom": !locks.zoom })));
        }
        ui.label(RichText::new("Zoom").color(t.text_dim));
        changed |= ui.add_enabled(!locks.zoom, egui::DragValue::new(&mut zoom).speed(0.02).range(0.05..=20.0).suffix("x")).changed();
        if lock_icon_button(ui, t, tl!("Lock Rotation"), locks.rotation) {
            res.actions.push(("animation.camera.setLocks", json!({ "cameraId": cam.id.0, "lockRot": !locks.rotation })));
        }
        ui.label(RichText::new("Rot").color(t.text_dim));
        changed |= ui.add_enabled(!locks.rotation, egui::DragValue::new(&mut rot).speed(0.5).range(-3600.0..=3600.0).suffix(" deg")).changed();
    });
    if changed {
        let next = CameraPose {
            x: if locks.x { base_pose.x } else { x },
            y: if locks.y { base_pose.y } else { y },
            zoom: if locks.zoom { base_pose.zoom } else { zoom },
            rotation: if locks.rotation { base_pose.rotation } else { rot },
        };
        push_pose_update(cam, cur, state.camera_auto_key, next, res);
    }

    camera_reset_buttons(ui, cam, cur, base_pose, locks, state.camera_auto_key, res);

    let existing = cam.key_at(cur as u32);
    let active_interp = existing.map(|k| k.interp).unwrap_or(CameraInterp::Linear);
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new("Interp").color(t.text_dim));
        for (val, label) in [
            (CameraInterp::Hold, "Hold"),
            (CameraInterp::Linear, "Linear"),
            (CameraInterp::EaseIn, "Ease In"),
            (CameraInterp::EaseOut, "Ease Out"),
            (CameraInterp::EaseInOut, "Ease In/Out"),
        ] {
            if ui.selectable_label(active_interp == val, label).clicked() {
                res.stop = true;
                res.actions.push(("animation.camera.setKey", json!({ "cameraId": cam.id.0, "frame": cur, "interp": interp_key_str(val) })));
            }
        }
    });

    ui.horizontal(|ui| {
        if ui.button(tl!("Set Key")).clicked() {
            res.stop = true;
            res.actions.push((
                "animation.camera.setKey",
                json!({
                    "cameraId": cam.id.0,
                    "frame": cur,
                    "x": base_pose.x,
                    "y": base_pose.y,
                    "zoom": base_pose.zoom,
                    "rotation": base_pose.rotation,
                }),
            ));
        }
        if ui.add_enabled(existing.is_some(), egui::Button::new(tl!("Delete Key"))).clicked() {
            res.stop = true;
            res.actions.push(("animation.camera.deleteKey", json!({ "cameraId": cam.id.0, "frame": cur })));
        }
    });
}

fn camera_aspect_controls(ui: &mut egui::Ui, t: &Tokens, cam: &CameraTrack, res: &mut CameraMenuResult) {
    ui.label(RichText::new(tl!("Aspect Ratio")).small().color(t.text_dim));
    let presets = [
        (CameraAspectPreset::MatchCanvas, "matchCanvas", tl!("Doc Native")),
        (CameraAspectPreset::Widescreen16x9, "16:9", "16:9"),
        (CameraAspectPreset::Vertical9x16, "9:16", "9:16"),
        (CameraAspectPreset::Square1x1, "1:1", "1:1"),
        (CameraAspectPreset::Classic4x3, "4:3", "4:3"),
        (CameraAspectPreset::Cinema239, "2.39:1", "2.39:1"),
    ];
    ui.horizontal_wrapped(|ui| {
        for (preset, key, label) in presets {
            if ui.selectable_label(cam.aspect_preset == preset, label).clicked() {
                res.actions.push(("animation.camera.setSettings", json!({ "cameraId": cam.id.0, "aspectPreset": key })));
            }
        }
    });
}

fn camera_guides_controls(ui: &mut egui::Ui, t: &Tokens, cam: &CameraTrack, res: &mut CameraMenuResult) {
    ui.label(RichText::new(tl!("Safe Areas & Guides")).small().color(t.text_dim));
    let mut g = cam.safe_guides;
    let mut changed = false;
    ui.horizontal(|ui| {
        changed |= ui.checkbox(&mut g.action_safe, tl!("Safe Action Area")).changed();
        changed |= ui.checkbox(&mut g.title_safe, tl!("Safe Title Area")).changed();
    });
    ui.horizontal(|ui| {
        changed |= ui.checkbox(&mut g.rule_of_thirds, tl!("Rule of Thirds")).changed();
        changed |= ui.checkbox(&mut g.center_cross, tl!("Center Cross")).changed();
    });
    ui.horizontal(|ui| {
        ui.label(RichText::new(tl!("Matte")).color(t.text_dim));
        changed |= ui.add(egui::DragValue::new(&mut g.matte_opacity).speed(1).range(0..=100).suffix("%")).changed();
    });
    if changed {
        res.actions.push((
            "animation.camera.setSettings",
            json!({
                "cameraId": cam.id.0,
                "safeGuides": {
                    "actionSafe": g.action_safe,
                    "titleSafe": g.title_safe,
                    "ruleOfThirds": g.rule_of_thirds,
                    "centerCross": g.center_cross,
                    "matteOpacity": g.matte_opacity,
                }
            }),
        ));
    }
}

fn camera_motion_blur_controls(ui: &mut egui::Ui, t: &Tokens, cam: &CameraTrack, res: &mut CameraMenuResult) {
    let mut mb = cam.motion_blur;
    let mut changed = ui.checkbox(&mut mb.enabled, tl!("Motion Blur (Live Preview)")).changed();
    ui.horizontal(|ui| {
        ui.label(RichText::new(tl!("Samples")).color(t.text_dim));
        changed |= ui
            .add_enabled(mb.enabled, egui::DragValue::new(&mut mb.samples).speed(0.2).range(MIN_MOTION_BLUR_SAMPLES..=MAX_MOTION_BLUR_SAMPLES))
            .changed();
        ui.label(RichText::new(tl!("Shutter")).color(t.text_dim));
        changed |= ui
            .add_enabled(mb.enabled, egui::DragValue::new(&mut mb.shutter_angle).speed(2.0).range(0.0..=MAX_SHUTTER_ANGLE).suffix(" deg"))
            .changed();
    });
    if changed {
        res.actions.push((
            "animation.camera.setMotionBlur",
            json!({
                "cameraId": cam.id.0,
                "enabled": mb.enabled,
                "samples": mb.samples.clamp(MIN_MOTION_BLUR_SAMPLES, MAX_MOTION_BLUR_SAMPLES),
                "shutterAngle": mb.shutter_angle.clamp(0.0, MAX_SHUTTER_ANGLE),
            }),
        ));
    }
}

pub(crate) fn camera_toolbar_dropdown(ui: &mut egui::Ui, t: &Tokens, state: &CameraDropdownState<'_>, res: &mut CameraMenuResult) {
    let cam_opt = state.doc.and_then(crate::canvas::camera_overlay::active_camera_for_edit).or(state.tl.camera.as_ref());
    let active = cam_opt.is_some_and(|c| c.enabled) || state.camera_view_active || state.camera_edit_on_canvas;
    let tip = tl!("2D Animation Camera: Pan, zoom, rotate, safe guides, motion blur, and Look Through Camera");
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
        ui.set_min_width(275.0);
        let Some(cam) = cam_opt else {
            if ui.button(tl!("Add 2D Camera Track")).clicked() {
                res.stop = true;
                res.actions.push(("animation.camera.enable", json!({ "enabled": true })));
                ui.close();
            }
            ui.weak(tl!("Animate camera pan, zoom, and rotation."));
            return;
        };
        let cur = state.tl.current.min(state.tl.duration.saturating_sub(1));
        camera_mode_toggles(ui, cam, state, res);
        ui.separator();
        camera_pose_controls(ui, t, cam, cur, state, res);
        ui.separator();
        camera_aspect_controls(ui, t, cam, res);
        ui.separator();
        camera_guides_controls(ui, t, cam, res);
        ui.separator();
        camera_motion_blur_controls(ui, t, cam, res);
        ui.separator();
        if ui.button(tl!("Remove Camera Track")).clicked() {
            res.stop = true;
            res.actions.push(("animation.camera.remove", json!({ "cameraId": cam.id.0 })));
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
        res.actions.push(("animation.camera.enable", json!({ "cameraId": cam.id.0, "enabled": !cam.enabled })));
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
            res.actions.push(("animation.camera.setKey", json!({ "cameraId": cam.id.0, "frame": ctx_frame })));
            ui.close();
        }
        for (val, label) in [(CameraInterp::Hold, "Hold"), (CameraInterp::Linear, "Linear"), (CameraInterp::EaseInOut, "Ease In/Out")] {
            if ui.button(format!("Interp: {label}")).clicked() {
                res.stop = true;
                res.actions.push(("animation.camera.setKey", json!({ "cameraId": cam.id.0, "frame": ctx_frame, "interp": interp_key_str(val) })));
                ui.close();
            }
        }
        if ui.add_enabled(has_here, egui::Button::new(tl!("Delete Camera Keyframe"))).clicked() {
            res.stop = true;
            res.actions.push(("animation.camera.deleteKey", json!({ "cameraId": cam.id.0, "frame": ctx_frame })));
            ui.close();
        }
    });
}
