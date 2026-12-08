//! On-demand 2D animation camera toolbar controls, multi-camera & cut track UI,
//! shake controls, keyframe multi-select/drag/context menu, and unified Auto-Key/Dirty banner.

use egui::{Color32, CornerRadius, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, pos2, vec2};
use photocraft_doc::camera::{MAX_SHUTTER_ANGLE, MAX_MOTION_BLUR_SAMPLES, MIN_MOTION_BLUR_SAMPLES};
use photocraft_doc::{CameraAspectPreset, CameraInterp, CameraPose, CameraTrack, Document, HandheldPreset, Timeline};
use photocraft_engine::CameraChannelLocks;
use serde_json::{Value, json};

use crate::panels::timeline_camera_graph::CameraGraphState;
use crate::panels::timeline_ui::TimelineSelection;
use crate::theme::Tokens;

/// Height of the optional on-demand 2D Camera keyframe track row (0 when absent).
pub(crate) const CAMERA_ROW_H: f32 = 22.0;
/// Height of the on-demand Camera Cut Track row.
pub(crate) const CUTS_ROW_H: f32 = 20.0;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CameraKeyDragState {
    pub camera_id: u64,
    pub frames: Vec<usize>,
    pub origin_frame: usize,
    pub delta: i32,
    pub moved: bool,
}

pub(crate) struct CameraUiState<'a> {
    pub key_anchor: &'a mut Option<usize>,
    pub key_drag: &'a mut Option<CameraKeyDragState>,
    pub graph: &'a mut CameraGraphState,
    pub rename_buf: &'a mut Option<(u64, String)>,
    pub stretch_factor: &'a mut f32,
    pub has_clipboard: bool,
}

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
    pub discard_free_preview: bool,
    pub fit_frame_range: Option<(usize, usize)>,
    pub scrubbed_frame: Option<usize>,
    pub scrub_is_drag: bool,
    pub camera_quick_cmd: Option<bool>,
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
    pub camera_popup_open: bool,
}

pub(crate) fn interp_key_str(interp: CameraInterp) -> &'static str {
    match interp {
        CameraInterp::Hold => "hold",
        CameraInterp::Linear => "linear",
        CameraInterp::EaseIn => "easeIn",
        CameraInterp::EaseOut => "easeOut",
        CameraInterp::EaseInOut => "easeInOut",
        CameraInterp::Bezier { .. } => "bezier",
    }
}

/// Unified pose-update path shared by canvas gizmos and numeric controls.
pub(crate) fn apply_pose_update_action(
    cam: &CameraTrack,
    cur: usize,
    auto_key: bool,
    pose: CameraPose,
) -> Result<(&'static str, Value), (u64, usize, CameraPose)> {
    if auto_key {
        Ok((
            "animation.camera.setKey",
            json!({
                "cameraId": cam.id.0,
                "frame": cur,
                "x": pose.x,
                "y": pose.y,
                "zoom": pose.zoom,
                "rotation": pose.rotation,
            }),
        ))
    } else {
        Err((cam.id.0, cur, pose))
    }
}

fn push_pose_update(cam: &CameraTrack, cur: usize, auto_key: bool, pose: CameraPose, res: &mut CameraMenuResult) {
    res.stop = true;
    match apply_pose_update_action(cam, cur, auto_key, pose) {
        Ok(action) => res.actions.push(action),
        Err(fp) => res.set_free_preview = Some(fp),
    }
}

/// Renders an inline Dirty Warning banner with 1-click `Key Now` / `Update Key Now` and `Discard`.
pub(crate) fn paint_camera_dirty_banner(
    ui: &mut egui::Ui,
    t: &Tokens,
    cam: &CameraTrack,
    cur: usize,
    auto_key: bool,
    free_preview: Option<(u64, usize, CameraPose)>,
    res: &mut CameraMenuResult,
) {
    if auto_key {
        return;
    }
    let Some((cid, f, pose)) = free_preview else { return };
    if cid != cam.id.0 || f != cur {
        return;
    }
    let has_key = cam.key_at(cur as u32).is_some();
    let msg = if has_key {
        format!("Key F{} modified (Auto-Key OFF)", cur + 1)
    } else {
        format!("Unkeyed preview F{} (Auto-Key OFF)", cur + 1)
    };
    let key_lbl = if has_key { "Update Key Now" } else { "Key Now" };
    egui::Frame::NONE
        .fill(t.warning.gamma_multiply(0.16))
        .stroke(Stroke::new(1.0, t.warning))
        .corner_radius(CornerRadius::from(3.0))
        .inner_margin(egui::Margin::symmetric(6, 2))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new(msg).small().strong().color(t.warning));
                if ui.small_button(key_lbl).clicked() {
                    res.stop = true;
                    res.discard_free_preview = true;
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
                }
                if ui.small_button("Discard").clicked() {
                    res.discard_free_preview = true;
                }
            });
        });
}

/// Renders Multi-Camera switcher (`Active Camera`, `Add Camera`, `Rename`, `Cut Here`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn paint_camera_rig_switcher(
    ui: &mut egui::Ui,
    t: &Tokens,
    doc: Option<&Document>,
    cam: &CameraTrack,
    cur: usize,
    rename_buf: &mut Option<(u64, String)>,
    compact: bool,
    res: &mut CameraMenuResult,
) {
    let tracks: Vec<&CameraTrack> = doc
        .and_then(|d| d.cameras.as_ref())
        .map(|r| r.tracks.iter().collect())
        .filter(|v: &Vec<&CameraTrack>| !v.is_empty())
        .unwrap_or_else(|| vec![cam]);

    ui.horizontal(|ui| {
        if !compact {
            ui.label(RichText::new("Camera").small().color(t.text_dim));
        }
        let id_salt = ("cam-rig-combo", compact, ui.scope_id());
        craft_ui::ComboBox::from_id_salt(egui::Id::unique(id_salt))
            .width(if compact { 96.0 } else { 124.0 })
            .selected_text(&cam.name)
            .show_ui(ui, |ui| {
                for tr in &tracks {
                    if ui.selectable_label(tr.id == cam.id, &tr.name).clicked() {
                        res.stop = true;
                        res.actions.push(("animation.camera.select", json!({ "cameraId": tr.id.0 })));
                    }
                }
            });

        if ui.small_button("+ Cam").on_hover_text("Add a new 2D Camera").clicked() {
            res.stop = true;
            res.actions.push(("animation.camera.add", json!({ "select": true })));
        }

        let renaming_this = rename_buf.as_ref().is_some_and(|(id, _)| *id == cam.id.0);
        if renaming_this {
            crate::panels::timeline_camera_graph::mark_camera_rename_active(ui.ctx());
            if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                *rename_buf = None;
            } else if let Some((_, buf)) = rename_buf {
                let resp = ui.add(egui::TextEdit::singleline(buf).desired_width(82.0));
                let enter = resp.has_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                if enter || ui.small_button("OK").clicked() {
                    let trimmed = buf.trim().to_string();
                    if !trimmed.is_empty() {
                        res.actions.push(("animation.camera.rename", json!({ "cameraId": cam.id.0, "name": trimmed })));
                    }
                    *rename_buf = None;
                }
            }
        } else if ui.small_button("Rename").clicked() {
            *rename_buf = Some((cam.id.0, cam.name.clone()));
        }

        if ui.small_button("Cut Here").on_hover_text("Insert Camera Cut to active camera at Playhead").clicked() {
            res.stop = true;
            res.actions.push(("animation.camera.cut.add", json!({ "frame": cur, "cameraId": cam.id.0 })));
        }
    });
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
    ui.painter().rect_filled(rect, CornerRadius::from(t.radius_sm), fill);
    ui.painter().rect_stroke(rect, CornerRadius::from(t.radius_sm), stroke, StrokeKind::Inside);
    crate::icons::paint(ui, rect, if locked { "lock" } else { "lock-open" }, 11.0, tint);
    let resp = resp.on_hover_text(label);
    resp.widget_info(|| egui::WidgetInfo::selected(egui::Role::Button, true, locked, label));
    resp.clicked()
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
            push_pose_update(cam, cur, auto_key, CameraPose { zoom: 1.0, ..pose }, res);
        }
        if ui.add_enabled(!locks.rotation, egui::Button::new(tl!("Reset Rot"))).clicked() {
            push_pose_update(cam, cur, auto_key, CameraPose { rotation: 0.0, ..pose }, res);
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
            res.discard_free_preview = true;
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
        if ui.small_button("< Key").on_hover_text("Prev Key (Ctrl+Alt+Left)").clicked() {
            res.stop = true;
            res.actions.push(("animation.camera.prevKey", json!({ "cameraId": cam.id.0 })));
        }
        if ui.small_button("Key >").on_hover_text("Next Key (Ctrl+Alt+Right)").clicked() {
            res.stop = true;
            res.actions.push(("animation.camera.nextKey", json!({ "cameraId": cam.id.0 })));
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

fn camera_handheld_shake_controls(ui: &mut egui::Ui, t: &Tokens, cam: &CameraTrack, res: &mut CameraMenuResult) {
    let mut hh = cam.handheld;
    let mut changed = ui.checkbox(&mut hh.enabled, tl!("Handheld Shake")).changed();
    ui.horizontal_wrapped(|ui| {
        for (preset, key, label) in [
            (HandheldPreset::Subtle, "subtle", "Subtle"),
            (HandheldPreset::Documentary, "medium", "Medium"),
            (HandheldPreset::Action, "strong", "Strong"),
            (HandheldPreset::Custom, "custom", "Custom"),
        ] {
            if ui.selectable_label(hh.preset == preset, label).clicked() {
                res.actions.push(("animation.camera.shake.setHandheld", json!({ "cameraId": cam.id.0, "preset": key, "enabled": true })));
            }
        }
    });
    let mut amp = hh.x_amp;
    let mut freq = hh.freq;
    let mut seed = hh.seed;
    ui.horizontal(|ui| {
        ui.label(RichText::new("Amp").small().color(t.text_dim));
        if ui.add_enabled(hh.enabled, egui::DragValue::new(&mut amp).speed(0.3).range(0.0..=500.0).suffix(" px")).changed() {
            hh.x_amp = amp;
            hh.y_amp = (amp * 0.85).clamp(0.0, 500.0);
            hh.preset = HandheldPreset::Custom;
            changed = true;
        }
        ui.label(RichText::new("Freq").small().color(t.text_dim));
        if ui.add_enabled(hh.enabled, egui::DragValue::new(&mut freq).speed(0.1).range(0.05..=60.0).suffix(" Hz")).changed() {
            hh.freq = freq;
            hh.preset = HandheldPreset::Custom;
            changed = true;
        }
        ui.label(RichText::new("Seed").small().color(t.text_dim));
        if ui.add_enabled(hh.enabled, egui::DragValue::new(&mut seed).speed(1.0).range(0..=999_999)).changed() {
            hh.seed = seed;
            changed = true;
        }
    });
    if changed {
        res.actions.push((
            "animation.camera.shake.setHandheld",
            json!({
                "cameraId": cam.id.0,
                "enabled": hh.enabled,
                "xAmp": hh.x_amp,
                "yAmp": hh.y_amp,
                "rotAmp": hh.rot_amp,
                "freq": hh.freq,
                "smoothing": hh.smoothing,
                "seed": hh.seed,
            }),
        ));
    }
}

fn camera_impact_shake_controls(ui: &mut egui::Ui, t: &Tokens, cam: &CameraTrack, cur: usize, res: &mut CameraMenuResult) {
    ui.horizontal(|ui| {
        if ui.button(tl!("Add Impact Burst at Playhead")).clicked() {
            res.stop = true;
            res.actions.push((
                "animation.camera.shake.addImpact",
                json!({ "cameraId": cam.id.0, "startFrame": cur, "durationFrames": 8, "intensity": 18.0, "decay": 3.5 }),
            ));
        }
    });
    for imp in &cam.impact_shakes {
        let mut dur = imp.duration_frames;
        let mut intensity = imp.intensity;
        let mut decay = imp.decay;
        let mut seed = imp.seed;
        let mut changed = false;
        ui.horizontal(|ui| {
            ui.label(RichText::new(format!("F{}", imp.start_frame + 1)).small().monospace().color(t.accent_text));
            changed |= ui.add(egui::DragValue::new(&mut dur).speed(0.5).range(1..=10_000).prefix("D:").suffix("f")).changed();
            changed |= ui.add(egui::DragValue::new(&mut intensity).speed(0.5).range(0.0..=5_000.0).prefix("I:")).changed();
            changed |= ui.add(egui::DragValue::new(&mut decay).speed(0.1).range(0.0..=20.0).prefix("K:")).changed();
            changed |= ui.add(egui::DragValue::new(&mut seed).speed(1.0).range(0..=999_999).prefix("S:")).changed();
            if crate::icons::button(ui, "trash", 16.0, false, "Delete impact shake").clicked() {
                res.actions.push(("animation.camera.shake.removeImpact", json!({ "cameraId": cam.id.0, "id": imp.id })));
            }
        });
        if changed {
            res.actions.push((
                "animation.camera.shake.updateImpact",
                json!({
                    "cameraId": cam.id.0,
                    "id": imp.id,
                    "durationFrames": dur,
                    "intensity": intensity,
                    "decay": decay,
                    "seed": seed,
                }),
            ));
        }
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

pub(crate) fn camera_toolbar_dropdown(
    ui: &mut egui::Ui,
    t: &Tokens,
    state: &CameraDropdownState<'_>,
    res: &mut CameraMenuResult,
) {
    let cam_opt = state.doc.and_then(crate::canvas::camera_overlay::active_camera_for_edit).or(state.tl.camera.as_ref());
    let active = cam_opt.is_some_and(|c| c.enabled) || state.camera_view_active || state.camera_edit_on_canvas;
    let (rect, _) = ui.allocate_exact_size(vec2(38.0, 22.0), Sense::hover());
    let icon_rect = Rect::from_min_max(rect.min, pos2(rect.left() + 23.0, rect.bottom()));
    let arrow_rect = Rect::from_min_max(pos2(rect.left() + 23.0, rect.top()), rect.max);

    let icon_tip = if cam_opt.is_some() {
        tl!("Click: Enable/Disable | Ctrl+Click: Remove Camera")
    } else {
        tl!("Click: Add & Enable 2D Camera Track")
    };
    let icon_label = if cam_opt.is_some() { tl!("Toggle 2D Camera") } else { tl!("Add 2D Camera") };
    let icon_resp = ui
        .interact(icon_rect, ui.scope_id().with("cam-icon-toggle"), Sense::click())
        .on_hover_text(icon_tip);
    icon_resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, icon_label));

    let arrow_resp = ui
        .interact(arrow_rect, ui.scope_id().with("cam-menu-open"), Sense::click())
        .on_hover_text(tl!("2D Camera Panel (Left-click: Open/Focus | Right-click: Close)"));
    arrow_resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, tl!("Timeline camera")));

    let open = state.camera_popup_open;
    let hovered = icon_resp.hovered() || arrow_resp.hovered();
    let (fill, stroke, icon_tint) = if active {
        (t.accent_soft, Stroke::new(1.0, t.accent), t.accent_text)
    } else if open || hovered {
        (t.hover, Stroke::new(1.0, t.field_border), t.text)
    } else {
        (t.field, Stroke::new(1.0, t.field_border), t.icon)
    };
    let arrow_tint = if open { t.accent_text } else { icon_tint };
    ui.painter().rect_filled(rect, CornerRadius::from(t.radius_sm), fill);
    ui.painter().rect_stroke(rect, CornerRadius::from(t.radius_sm), stroke, StrokeKind::Inside);
    ui.painter().line_segment(
        [pos2(icon_rect.right(), rect.top() + 3.0), pos2(icon_rect.right(), rect.bottom() - 3.0)],
        Stroke::new(1.0, t.field_border),
    );
    crate::icons::paint(ui, icon_rect, "scan", 13.0, icon_tint);
    crate::icons::paint(ui, arrow_rect, "chevron-down", 10.0, arrow_tint);

    let ctrl_held = ui.input(|i| i.modifiers.ctrl || i.modifiers.command);
    if icon_resp.clicked() {
        res.stop = true;
        if let Some(cam) = cam_opt {
            if ctrl_held {
                res.actions.push(("animation.camera.remove", json!({ "cameraId": cam.id.0 })));
            } else {
                res.actions.push(("animation.camera.enable", json!({ "cameraId": cam.id.0, "enabled": !cam.enabled })));
            }
        } else {
            res.actions.push(("animation.camera.enable", json!({ "enabled": true })));
        }
    }
    if arrow_resp.clicked() {
        res.camera_quick_cmd = Some(true);
    } else if arrow_resp.secondary_clicked() {
        res.camera_quick_cmd = Some(false);
    }
}

fn paint_camera_remove_button(ui: &mut egui::Ui, cam: &CameraTrack, res: &mut CameraMenuResult) {
    if ui.button(tl!("Remove Camera Track")).clicked() {
        res.stop = true;
        res.actions.push(("animation.camera.remove", json!({ "cameraId": cam.id.0 })));
    }
}

fn resolve_active_camera<'a>(
    ui: &mut egui::Ui,
    state: &'a CameraDropdownState<'a>,
    res: &mut CameraMenuResult,
) -> Option<&'a CameraTrack> {
    let cam_opt = state.doc.and_then(crate::canvas::camera_overlay::active_camera_for_edit).or(state.tl.camera.as_ref());
    if cam_opt.is_none() {
        if ui.button(tl!("Add 2D Camera Track")).clicked() {
            res.stop = true;
            res.actions.push(("animation.camera.enable", json!({ "enabled": true })));
        }
        ui.weak(tl!("Animate camera pan, zoom, and rotation."));
    }
    cam_opt
}

fn paint_camera_framing_and_shake_col(ui: &mut egui::Ui, t: &Tokens, cam: &CameraTrack, cur: usize, res: &mut CameraMenuResult) {
    camera_aspect_controls(ui, t, cam, res);
    ui.separator();
    camera_guides_controls(ui, t, cam, res);
    ui.separator();
    camera_motion_blur_controls(ui, t, cam, res);
    ui.separator();
    egui::CollapsingHeader::new("Shake (Handheld & Impact)")
        .id_salt(egui::Id::unique("cam-quick-shake-collapse"))
        .show(ui, |ui| {
            camera_handheld_shake_controls(ui, t, cam, res);
            ui.separator();
            camera_impact_shake_controls(ui, t, cam, cur, res);
        });
}

pub(crate) fn paint_camera_full_settings(
    ui: &mut egui::Ui,
    t: &Tokens,
    state: &CameraDropdownState<'_>,
    rename_buf: &mut Option<(u64, String)>,
    close_on_action: bool,
    res: &mut CameraMenuResult,
) {
    ui.push_id("cam-quick-full-panel", |ui| {
        let Some(cam) = resolve_active_camera(ui, state, res) else { return };
        let cur = state.tl.current.min(state.tl.duration.saturating_sub(1));
        let mut scroll = egui::ScrollArea::vertical()
            .id_salt(egui::Id::unique(("cam-quick-full-scroll", close_on_action)))
            .auto_shrink([false, false]);
        if close_on_action {
            scroll = scroll.max_height(460.0);
        }
        scroll.show(ui, |ui| {
            paint_camera_rig_switcher(ui, t, state.doc, cam, cur, rename_buf, false, res);
            paint_camera_dirty_banner(ui, t, cam, cur, state.camera_auto_key, state.free_preview, res);
            ui.separator();

            let avail_w = ui.available_width();
            if avail_w >= 740.0 {
                ui.columns(3, |cols| {
                    camera_mode_toggles(&mut cols[0], cam, state, res);
                    cols[0].add_space(4.0);
                    paint_camera_remove_button(&mut cols[0], cam, res);
                    camera_pose_controls(&mut cols[1], t, cam, cur, state, res);
                    paint_camera_framing_and_shake_col(&mut cols[2], t, cam, cur, res);
                });
            } else if avail_w >= 500.0 {
                ui.columns(2, |cols| {
                    camera_mode_toggles(&mut cols[0], cam, state, res);
                    cols[0].add_space(4.0);
                    paint_camera_remove_button(&mut cols[0], cam, res);
                    cols[0].separator();
                    camera_pose_controls(&mut cols[0], t, cam, cur, state, res);
                    paint_camera_framing_and_shake_col(&mut cols[1], t, cam, cur, res);
                });
            } else {
                camera_mode_toggles(ui, cam, state, res);
                ui.add_space(4.0);
                paint_camera_remove_button(ui, cam, res);
                ui.separator();
                camera_pose_controls(ui, t, cam, cur, state, res);
                ui.separator();
                paint_camera_framing_and_shake_col(ui, t, cam, cur, res);
            }
        });
    });
}

pub(crate) fn paint_camera_transform_tab(
    ui: &mut egui::Ui,
    t: &Tokens,
    state: &CameraDropdownState<'_>,
    rename_buf: &mut Option<(u64, String)>,
    res: &mut CameraMenuResult,
) {
    let Some(cam) = resolve_active_camera(ui, state, res) else { return };
    let cur = state.tl.current.min(state.tl.duration.saturating_sub(1));
    paint_camera_rig_switcher(ui, t, state.doc, cam, cur, rename_buf, false, res);
    paint_camera_dirty_banner(ui, t, cam, cur, state.camera_auto_key, state.free_preview, res);
    ui.separator();
    camera_mode_toggles(ui, cam, state, res);
    ui.add_space(4.0);
    camera_pose_controls(ui, t, cam, cur, state, res);
    ui.separator();
    paint_camera_remove_button(ui, cam, res);
}

pub(crate) fn paint_camera_framing_tab(
    ui: &mut egui::Ui,
    t: &Tokens,
    state: &CameraDropdownState<'_>,
    rename_buf: &mut Option<(u64, String)>,
    res: &mut CameraMenuResult,
) {
    let Some(cam) = resolve_active_camera(ui, state, res) else { return };
    let cur = state.tl.current.min(state.tl.duration.saturating_sub(1));
    paint_camera_rig_switcher(ui, t, state.doc, cam, cur, rename_buf, false, res);
    ui.separator();
    camera_aspect_controls(ui, t, cam, res);
    ui.separator();
    camera_guides_controls(ui, t, cam, res);
    ui.separator();
    camera_motion_blur_controls(ui, t, cam, res);
}

pub(crate) fn paint_camera_shake_tab(
    ui: &mut egui::Ui,
    t: &Tokens,
    state: &CameraDropdownState<'_>,
    rename_buf: &mut Option<(u64, String)>,
    res: &mut CameraMenuResult,
) {
    let Some(cam) = resolve_active_camera(ui, state, res) else { return };
    let cur = state.tl.current.min(state.tl.duration.saturating_sub(1));
    paint_camera_rig_switcher(ui, t, state.doc, cam, cur, rename_buf, false, res);
    ui.separator();
    camera_handheld_shake_controls(ui, t, cam, res);
    ui.separator();
    camera_impact_shake_controls(ui, t, cam, cur, res);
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
    ui.painter().rect_filled(row_rect.shrink2(vec2(0.0, 0.5)), CornerRadius::ZERO, t.card);
    let dot_rect = Rect::from_min_size(pos2(row_rect.left() + 6.0, row_rect.top() + 3.0), vec2(16.0, CAMERA_ROW_H - 6.0));
    let dot_resp = ui.interact(dot_rect, ui.make_persistent_id("tl-cam-toggle"), Sense::click());
    crate::icons::paint(ui, dot_rect, "scan", 12.0, if cam.enabled { t.accent } else { t.text_dim });
    let dot_resp = dot_resp.on_hover_text(if cam.enabled { tl!("Disable 2D Camera") } else { tl!("Enable 2D Camera") });
    dot_resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, tl!("Toggle camera track")));
    if dot_resp.clicked() {
        res.actions.push(("animation.camera.enable", json!({ "cameraId": cam.id.0, "enabled": !cam.enabled })));
    }
    if !names_collapsed {
        ui.painter().text(
            pos2(dot_rect.right() + 4.0, row_rect.center().y),
            egui::Align2::LEFT_CENTER,
            &cam.name,
            egui::FontId::monospace(10.0),
            if cam.enabled { t.accent_text } else { t.text_dim },
        );
    }
}

/// Paints the left header for the Camera Cut Track row (`CUTS` + `+` button).
pub(crate) fn paint_camera_cuts_stack_header(
    ui: &mut egui::Ui,
    t: &Tokens,
    row_rect: Rect,
    active_cam: Option<&CameraTrack>,
    cur: usize,
    names_collapsed: bool,
    res: &mut CameraMenuResult,
) {
    ui.painter().rect_filled(row_rect.shrink2(vec2(0.0, 0.5)), CornerRadius::ZERO, t.card);
    if !names_collapsed {
        ui.painter().text(
            pos2(row_rect.left() + 8.0, row_rect.center().y),
            egui::Align2::LEFT_CENTER,
            "CUTS",
            egui::FontId::monospace(9.5),
            t.text_dim,
        );
    }
    if let Some(cam) = active_cam {
        let add_rect = Rect::from_min_size(pos2(row_rect.right() - 22.0, row_rect.top() + 2.0), vec2(16.0, 16.0));
        let resp = ui.interact(add_rect, ui.make_persistent_id("tl-cam-cut-add"), Sense::click());
        crate::icons::paint(ui, add_rect, "plus", 11.0, if resp.hovered() { t.accent_text } else { t.text_dim });
        if resp.on_hover_text(format!("Cut to {} at F{}", cam.name, cur + 1)).clicked() {
            res.stop = true;
            res.actions.push(("animation.camera.cut.add", json!({ "frame": cur, "cameraId": cam.id.0 })));
        }
    }
}

fn diamond_points(center: Pos2, r: f32) -> Vec<Pos2> {
    vec![pos2(center.x, center.y - r), pos2(center.x + r, center.y), pos2(center.x, center.y + r), pos2(center.x - r, center.y)]
}

fn hit_key_at_pointer(cam: &CameraTrack, content_x0: f32, p: f32, pos: Pos2) -> Option<usize> {
    let mut best: Option<(usize, f32)> = None;
    for k in &cam.keys {
        let cx = content_x0 + (k.frame as f32 + 0.5) * p;
        let d = (pos.x - cx).abs();
        if d <= (p * 0.45).clamp(6.0, 11.0) && best.is_none_or(|(_, bd)| d < bd) {
            best = Some((k.frame as usize, d));
        }
    }
    best.map(|(f, _)| f)
}

#[allow(clippy::too_many_arguments)]
fn paint_camera_keys_and_ghosts(
    painter: &egui::Painter,
    t: &Tokens,
    cam: &CameraTrack,
    track_rect: Rect,
    content_x0: f32,
    p: f32,
    first_vis: usize,
    last_vis: usize,
    len: usize,
    cur: usize,
    selection: &TimelineSelection,
    key_drag: Option<&CameraKeyDragState>,
) {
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
        painter.rect_filled(cur_rect, CornerRadius::from(2.0), t.accent_soft);
    }

    for k in &cam.keys {
        let kf = k.frame as usize;
        if !(first_vis..=last_vis).contains(&kf) {
            continue;
        }
        let cx = content_x0 + (kf as f32 + 0.5) * p;
        let selected = selection.contains_camera_frame(kf);
        let fill = if selected {
            t.warning
        } else if kf == cur {
            t.accent_text
        } else if cam.enabled {
            t.accent
        } else {
            t.text_dim
        };
        let stroke = Stroke::new(if selected { 1.5 } else { 1.0 }, if selected { t.text } else { t.card });
        painter.add(egui::Shape::convex_polygon(diamond_points(pos2(cx, span_y), if selected { 5.2 } else { 4.5 }), fill, stroke));
    }

    if let Some(drag) = key_drag
        && drag.camera_id == cam.id.0
        && drag.delta != 0
    {
        for &src in &drag.frames {
            let dst = (src as isize + drag.delta as isize).clamp(0, len.saturating_sub(1) as isize) as usize;
            if (first_vis..=last_vis).contains(&dst) {
                let gx = content_x0 + (dst as f32 + 0.5) * p;
                painter.add(egui::Shape::convex_polygon(
                    diamond_points(pos2(gx, span_y), 5.0),
                    t.warning.gamma_multiply(0.35),
                    Stroke::new(1.4, t.warning),
                ));
            }
        }
        let anchor_dst = (drag.origin_frame as isize + drag.delta as isize).clamp(0, len.saturating_sub(1) as isize) as usize;
        let gx = content_x0 + (anchor_dst as f32 + 0.5) * p;
        let sign = if drag.delta > 0 { "+" } else { "" };
        painter.text(pos2(gx + 8.0, span_y), egui::Align2::LEFT_CENTER, format!("{sign}{}f", drag.delta), egui::FontId::monospace(9.5), t.warning);
    }
}

#[allow(clippy::too_many_arguments)]
fn camera_track_context_menu(
    ui: &mut egui::Ui,
    t: &Tokens,
    cam: &CameraTrack,
    ctx_frame: usize,
    selection: &TimelineSelection,
    has_clipboard: bool,
    stretch_factor: &mut f32,
    res: &mut CameraMenuResult,
) {
    let has_here = cam.key_at(ctx_frame as u32).is_some();
    let sel_frames: Vec<usize> = selection.camera_frames().map(|s| s.iter().copied().collect()).unwrap_or_default();
    let active_frames: Vec<usize> = if !sel_frames.is_empty() {
        sel_frames.clone()
    } else if has_here {
        vec![ctx_frame]
    } else {
        Vec::new()
    };
    let range_opt = if sel_frames.len() >= 2 {
        Some((sel_frames[0] as u32, sel_frames[sel_frames.len() - 1] as u32))
    } else if cam.keys.len() >= 2 {
        Some((cam.keys[0].frame, cam.keys[cam.keys.len() - 1].frame))
    } else {
        None
    };

    ui.label(RichText::new(format!("Camera Frame {}", ctx_frame + 1)).strong().color(t.text));
    ui.separator();
    if ui.button(tl!("Set / Update Camera Keyframe")).clicked() {
        res.stop = true;
        res.discard_free_preview = true;
        res.actions.push(("animation.camera.setKey", json!({ "cameraId": cam.id.0, "frame": ctx_frame })));
        ui.close();
    }
    ui.horizontal(|ui| {
        if ui.button("Prev Key").clicked() {
            res.stop = true;
            res.actions.push(("animation.camera.prevKey", json!({ "cameraId": cam.id.0 })));
            ui.close();
        }
        if ui.button("Next Key").clicked() {
            res.stop = true;
            res.actions.push(("animation.camera.nextKey", json!({ "cameraId": cam.id.0 })));
            ui.close();
        }
    });
    ui.separator();
    if ui.add_enabled(!active_frames.is_empty(), egui::Button::new("Copy Keys")).clicked() {
        res.actions.push(("animation.camera.copyKeys", json!({ "cameraId": cam.id.0, "frames": active_frames })));
        ui.close();
    }
    if ui.add_enabled(!active_frames.is_empty(), egui::Button::new("Cut Keys")).clicked() {
        res.stop = true;
        res.actions.push(("animation.camera.cutKeys", json!({ "cameraId": cam.id.0, "frames": active_frames })));
        ui.close();
    }
    if ui.add_enabled(has_clipboard, egui::Button::new("Paste Keys at Frame")).clicked() {
        res.stop = true;
        res.actions.push(("animation.camera.pasteKeys", json!({ "cameraId": cam.id.0, "atFrame": ctx_frame })));
        ui.close();
    }
    if ui.add_enabled(!active_frames.is_empty(), egui::Button::new("Duplicate Keys")).clicked() {
        res.stop = true;
        res.actions.push(("animation.camera.duplicateKeys", json!({ "cameraId": cam.id.0, "frames": active_frames })));
        ui.close();
    }
    ui.separator();
    if let Some((sf, ef)) = range_opt {
        if ui.button(format!("Reverse Keys (F{}..F{})", sf + 1, ef + 1)).clicked() {
            res.stop = true;
            res.actions.push(("animation.camera.reverseKeys", json!({ "cameraId": cam.id.0, "startFrame": sf, "endFrame": ef })));
            ui.close();
        }
        ui.horizontal(|ui| {
            ui.label(RichText::new("Stretch").small().color(t.text_dim));
            ui.add(egui::DragValue::new(stretch_factor).speed(0.05).range(0.1..=10.0).suffix("x"));
            if ui.button("Apply").clicked() {
                res.stop = true;
                res.actions.push((
                    "animation.camera.stretchKeys",
                    json!({ "cameraId": cam.id.0, "startFrame": sf, "endFrame": ef, "factor": *stretch_factor }),
                ));
                ui.close();
            }
        });
        ui.separator();
    }
    for (val, label) in [(CameraInterp::Hold, "Hold"), (CameraInterp::Linear, "Linear"), (CameraInterp::EaseInOut, "Ease In/Out")] {
        if ui.button(format!("Interp: {label}")).clicked() {
            res.stop = true;
            res.actions.push(("animation.camera.setKey", json!({ "cameraId": cam.id.0, "frame": ctx_frame, "interp": interp_key_str(val) })));
            ui.close();
        }
    }
    ui.separator();
    if ui.add_enabled(!active_frames.is_empty(), egui::Button::new(tl!("Delete Camera Keyframe"))).clicked() {
        res.stop = true;
        res.actions.push(("animation.camera.deleteKeys", json!({ "cameraId": cam.id.0, "frames": active_frames })));
        ui.close();
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_camera_track_click(
    ui: &egui::Ui,
    cam: &CameraTrack,
    content_x0: f32,
    p: f32,
    cur: usize,
    pos: Pos2,
    hovered_frame: Option<usize>,
    selection: &mut TimelineSelection,
    key_anchor: &mut Option<usize>,
    res: &mut CameraMenuResult,
) {
    if let Some(hit_kf) = hit_key_at_pointer(cam, content_x0, p, pos) {
        let ctrl = ui.input(|i| i.modifiers.ctrl || i.modifiers.command);
        if ui.input(|i| i.modifiers.shift) {
            let anchor = key_anchor.unwrap_or(hit_kf);
            let all_frames: Vec<usize> = cam.keys.iter().map(|k| k.frame as usize).collect();
            selection.select_camera_range(&all_frames, anchor, hit_kf, ctrl);
        } else {
            selection.select_camera_frame(hit_kf, ctrl);
            *key_anchor = Some(hit_kf);
        }
        if hit_kf != cur {
            res.stop = true;
            res.scrubbed_frame = Some(hit_kf);
            res.actions.push(("timeline.setFrame", json!({ "frame": hit_kf })));
        }
    } else if let Some(target) = hovered_frame {
        if !ui.input(|i| i.modifiers.ctrl || i.modifiers.command) {
            selection.clear();
        }
        if target != cur {
            res.stop = true;
            res.scrubbed_frame = Some(target);
            res.actions.push(("timeline.setFrame", json!({ "frame": target })));
        }
    }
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
    selection: &mut TimelineSelection,
    cam_ui: &mut CameraUiState<'_>,
    res: &mut CameraMenuResult,
) {
    let painter = ui.painter().with_clip_rect(track_rect);
    painter.rect_filled(track_rect, CornerRadius::ZERO, t.chrome);
    painter.line_segment([track_rect.left_bottom(), track_rect.right_bottom()], Stroke::new(1.0, t.card_border));

    paint_camera_keys_and_ghosts(&painter, t, cam, track_rect, content_x0, p, first_vis, last_vis, len, cur, selection, cam_ui.key_drag.as_ref());

    let resp = ui.interact(track_rect, ui.make_persistent_id(("tl-cam-track", id_salt)), Sense::click_and_drag());
    let pointer_pos = ui.input(|i| i.pointer.interact_pos().or_else(|| i.pointer.hover_pos()));
    let hovered_frame = pointer_pos.map(|pos| (((pos.x - content_x0) / p).floor() as isize).clamp(0, (len.saturating_sub(1)) as isize) as usize);

    if resp.drag_started_by(egui::PointerButton::Primary)
        && !cam.locked
        && let Some(start_pos) = ui.input(|i| i.pointer.press_origin()).or(pointer_pos)
        && let Some(hit_kf) = hit_key_at_pointer(cam, content_x0, p, start_pos)
    {
        let drag_frames: Vec<usize> = if selection.contains_camera_frame(hit_kf) {
            selection.camera_frames().map(|s| s.iter().copied().collect()).unwrap_or_else(|| vec![hit_kf])
        } else {
            selection.select_camera_frame(hit_kf, false);
            *cam_ui.key_anchor = Some(hit_kf);
            vec![hit_kf]
        };
        *cam_ui.key_drag = Some(CameraKeyDragState {
            camera_id: cam.id.0,
            frames: drag_frames,
            origin_frame: hit_kf,
            delta: 0,
            moved: false,
        });
    }

    if resp.dragged_by(egui::PointerButton::Primary) {
        if let Some(drag) = cam_ui.key_drag.as_mut()
            && drag.camera_id == cam.id.0
        {
            if let Some(hf) = hovered_frame {
                drag.delta = hf as i32 - drag.origin_frame as i32;
                drag.moved = drag.delta != 0;
            }
        } else if let Some(target) = hovered_frame
            && target != cur
        {
            res.stop = true;
            res.scrubbed_frame = Some(target);
            res.actions.push(("timeline.setFrame", json!({ "frame": target })));
        }
    }

    if resp.drag_stopped()
        && let Some(drag) = cam_ui.key_drag.take()
        && drag.camera_id == cam.id.0
        && drag.moved
        && drag.delta != 0
    {
        res.stop = true;
        res.actions.push(("animation.camera.moveKeys", json!({ "cameraId": cam.id.0, "frames": drag.frames, "delta": drag.delta })));
    }

    if resp.clicked()
        && let Some(pos) = pointer_pos
    {
        handle_camera_track_click(ui, cam, content_x0, p, cur, pos, hovered_frame, selection, cam_ui.key_anchor, res);
    }

    let ctx_frame = hovered_frame.unwrap_or(cur);
    resp.context_menu(|ui| {
        camera_track_context_menu(ui, t, cam, ctx_frame, selection, cam_ui.has_clipboard, cam_ui.stretch_factor, res);
    });
}

fn camera_tint_color(idx: usize) -> Color32 {
    const PALETTE: [Color32; 6] = [
        Color32::from_rgb(76, 138, 224),
        Color32::from_rgb(84, 178, 130),
        Color32::from_rgb(214, 146, 68),
        Color32::from_rgb(176, 108, 212),
        Color32::from_rgb(214, 96, 114),
        Color32::from_rgb(80, 178, 196),
    ];
    PALETTE[idx % PALETTE.len()]
}

/// Paints and handles interaction on the timeline `CameraCutTrack` row (`CUTS`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn paint_camera_cuts_track_row(
    ui: &mut egui::Ui,
    t: &Tokens,
    doc: &Document,
    track_rect: Rect,
    content_x0: f32,
    p: f32,
    len: usize,
    cur: usize,
    res: &mut CameraMenuResult,
) {
    let painter = ui.painter().with_clip_rect(track_rect);
    painter.rect_filled(track_rect, CornerRadius::ZERO, t.chrome);
    painter.line_segment([track_rect.left_bottom(), track_rect.right_bottom()], Stroke::new(1.0, t.card_border));

    let Some(rig) = doc.cameras.as_ref() else { return };
    for (i, cut) in rig.cuts.cuts.iter().enumerate() {
        let next_f = rig.cuts.cuts.get(i + 1).map_or(len, |c| c.frame as usize);
        let x0 = (content_x0 + cut.frame as f32 * p).max(track_rect.left());
        let x1 = (content_x0 + next_f as f32 * p).min(track_rect.right());
        let cam_idx = rig.tracks.iter().position(|c| c.id == cut.camera_id).unwrap_or(0);
        let col = camera_tint_color(cam_idx);
        if x1 > x0 {
            let span_r = Rect::from_min_max(pos2(x0, track_rect.top() + 2.0), pos2(x1, track_rect.bottom() - 2.0));
            painter.rect_filled(span_r, CornerRadius::from(2.0), col.gamma_multiply(0.22));
        }
        let mx = content_x0 + (cut.frame as f32 + 0.5) * p;
        if (track_rect.left() - 20.0..=track_rect.right() + 20.0).contains(&mx) {
            painter.line_segment([pos2(mx, track_rect.top()), pos2(mx, track_rect.bottom())], Stroke::new(1.8, col));
            let cam_name = rig.camera(cut.camera_id).map_or("Cam", |c| c.name.as_str());
            let chip_r = Rect::from_min_size(pos2(mx + 2.0, track_rect.top() + 2.0), vec2(54.0, CUTS_ROW_H - 4.0));
            painter.rect_filled(chip_r, CornerRadius::from(2.0), col.gamma_multiply(0.85));
            painter.text(chip_r.center(), egui::Align2::CENTER_CENTER, cam_name, egui::FontId::monospace(8.5), Color32::WHITE);
        }
    }

    let resp = ui.interact(track_rect, ui.make_persistent_id("tl-cam-cuts-row"), Sense::click());
    let pointer_pos = ui.input(|i| i.pointer.interact_pos().or_else(|| i.pointer.hover_pos()));
    let hovered_frame = pointer_pos.map(|pos| (((pos.x - content_x0) / p).floor() as isize).clamp(0, (len.saturating_sub(1)) as isize) as usize);

    if resp.clicked()
        && let Some(pos) = pointer_pos
    {
        if let Some(hit_cut) = rig.cuts.cuts.iter().find(|c| (pos.x - (content_x0 + (c.frame as f32 + 0.5) * p)).abs() <= 24.0) {
            res.stop = true;
            res.scrubbed_frame = Some(hit_cut.frame as usize);
            res.actions.push(("timeline.setFrame", json!({ "frame": hit_cut.frame })));
            res.actions.push(("animation.camera.select", json!({ "cameraId": hit_cut.camera_id.0 })));
        } else if let Some(target) = hovered_frame
            && target != cur
        {
            res.stop = true;
            res.scrubbed_frame = Some(target);
            res.actions.push(("timeline.setFrame", json!({ "frame": target })));
        }
    }

    let ctx_frame = hovered_frame.unwrap_or(cur);
    resp.context_menu(|ui| {
        ui.label(RichText::new(format!("Camera Cut at F{}", ctx_frame + 1)).strong().color(t.text));
        ui.separator();
        for tr in &rig.tracks {
            if ui.button(format!("Cut to {}", tr.name)).clicked() {
                res.stop = true;
                res.actions.push(("animation.camera.cut.add", json!({ "frame": ctx_frame, "cameraId": tr.id.0 })));
                ui.close();
            }
        }
        let has_cut = rig.cuts.cuts.iter().any(|c| c.frame == ctx_frame as u32);
        ui.separator();
        if ui.add_enabled(has_cut, egui::Button::new("Remove Cut Here")).clicked() {
            res.stop = true;
            res.actions.push(("animation.camera.cut.remove", json!({ "frame": ctx_frame })));
            ui.close();
        }
        if ui.add_enabled(!rig.cuts.cuts.is_empty(), egui::Button::new("Clear All Cuts")).clicked() {
            res.stop = true;
            res.actions.push(("animation.camera.cut.clear", json!({})));
            ui.close();
        }
    });
}
