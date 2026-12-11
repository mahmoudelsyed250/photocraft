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

/// Returns `Some(interp)` when all four effective channel interpolations match, or `None` when mixed.
pub(crate) fn uniform_key_interp(key: Option<&photocraft_doc::CameraKey>) -> Option<CameraInterp> {
    let Some(k) = key else {
        return Some(CameraInterp::Linear);
    };
    let ix = k.effective_interp_x();
    if k.effective_interp_y() == ix && k.effective_interp_zoom() == ix && k.effective_interp_rot() == ix {
        Some(ix)
    } else {
        None
    }
}

pub(crate) fn camera_interp_set_key_action(camera_id: u64, frame: usize, val: CameraInterp) -> (&'static str, Value) {
    (
        "animation.camera.setKey",
        json!({
            "cameraId": camera_id,
            "frame": frame,
            "interp": interp_key_str(val),
            "clearChannelInterps": true,
        }),
    )
}

#[derive(Clone, Copy, Debug)]
struct DragDraft<T> {
    val: T,
    cancelled: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DragAction<T> {
    Idle,
    Drafting(T),
    Committed(T),
    Cancelled,
}

#[derive(Clone, Copy, Debug)]
struct PoseDraftAnchor {
    pose: CameraPose,
    had_free_preview: bool,
}

#[derive(Clone, Copy, Debug)]
struct MatteOpacityDraft {
    owner: egui::Id,
    opacity: u8,
}

fn matte_opacity_draft_id(camera_id: u64) -> egui::Id {
    egui::Id::unique(("cam-matte-opacity-draft", camera_id))
}

/// Returns the active matte opacity (`0..=100`) for `cam`, honoring any live numeric drag draft.
pub(crate) fn effective_matte_opacity(ctx: &egui::Context, cam: &CameraTrack) -> u8 {
    ctx.data(|d| d.get_temp::<MatteOpacityDraft>(matte_opacity_draft_id(cam.id.0)))
        .map_or(cam.safe_guides.matte_opacity, |draft| draft.opacity)
        .min(100)
}

fn set_matte_opacity_draft(ctx: &egui::Context, camera_id: u64, owner: egui::Id, opacity: u8) {
    ctx.data_mut(|d| {
        d.insert_temp(matte_opacity_draft_id(camera_id), MatteOpacityDraft { owner, opacity: opacity.min(100) });
    });
}

fn clear_matte_opacity_draft(ctx: &egui::Context, camera_id: u64, owner: egui::Id) {
    ctx.data_mut(|d| {
        let id = matte_opacity_draft_id(camera_id);
        if d.get_temp::<MatteOpacityDraft>(id).is_some_and(|draft| draft.owner == owner) {
            d.remove::<MatteOpacityDraft>(id);
        }
    });
}

fn drag_value_step<T, F>(
    ui: &mut egui::Ui,
    draft_id: egui::Id,
    stored: T,
    enabled: bool,
    differs: impl FnOnce(T, T) -> bool,
    add_widget: F,
) -> (T, DragAction<T>)
where
    T: Copy + Send + Sync + 'static,
    F: FnOnce(&mut egui::Ui, &mut T) -> egui::Response,
{
    let prev = ui.ctx().data(|d| d.get_temp::<DragDraft<T>>(draft_id));
    let mut val = prev.map_or(stored, |d| d.val);
    let resp = ui.add_enabled_ui(enabled, |ui| add_widget(ui, &mut val)).inner;
    let escape = ui.input(|i| i.key_pressed(egui::Key::Escape));
    let enter = ui.input(|i| i.key_pressed(egui::Key::Enter));

    if prev.is_some_and(|d| d.cancelled) {
        if !resp.dragged() {
            ui.ctx().data_mut(|d| d.remove::<DragDraft<T>>(draft_id));
        }
        return (stored, DragAction::Cancelled);
    }

    if escape && (resp.has_focus() || resp.dragged() || resp.lost_focus()) {
        ui.ctx().data_mut(|d| {
            if resp.dragged() {
                d.insert_temp(draft_id, DragDraft { val: stored, cancelled: true });
            } else {
                d.remove::<DragDraft<T>>(draft_id);
            }
        });
        return (stored, DragAction::Cancelled);
    }

    if resp.changed() {
        ui.ctx().data_mut(|d| d.insert_temp(draft_id, DragDraft { val, cancelled: false }));
    }

    let finish = resp.drag_stopped()
        || resp.lost_focus()
        || (resp.has_focus() && enter)
        || (resp.changed() && !resp.dragged() && !resp.has_focus());

    if finish {
        ui.ctx().data_mut(|d| d.remove::<DragDraft<T>>(draft_id));
        if differs(val, stored) {
            return (val, DragAction::Committed(val));
        }
        return (stored, if prev.is_some() { DragAction::Cancelled } else { DragAction::Idle });
    }

    if resp.dragged() || resp.has_focus() {
        let action = if resp.changed() || prev.is_some() { DragAction::Drafting(val) } else { DragAction::Idle };
        return (val, action);
    }

    if prev.is_some() {
        ui.ctx().data_mut(|d| d.remove::<DragDraft<T>>(draft_id));
    }
    (stored, DragAction::Idle)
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
            ui.horizontal_wrapped(|ui| {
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

    let avail = ui.available_width();
    let combo_w = if compact {
        96.0_f32.min((avail - 40.0).max(64.0))
    } else {
        124.0_f32.min((avail - 76.0).max(72.0))
    };
    let rename_w = 82.0_f32.min((avail - 48.0).max(56.0));

    ui.horizontal_wrapped(|ui| {
        if !compact {
            ui.label(RichText::new("Camera").small().color(t.text_dim));
        }
        let id_salt = ("cam-rig-combo", compact, ui.scope_id());
        craft_ui::ComboBox::from_id_salt(egui::Id::unique(id_salt))
            .width(combo_w)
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
                let resp = ui.add(egui::TextEdit::singleline(buf).desired_width(rename_w));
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
    ui.horizontal_wrapped(|ui| {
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

struct PoseChannelSpec {
    salt: &'static str,
    lock_field: &'static str,
    lock_label: &'static str,
    label: &'static str,
    locked: bool,
    stored: f32,
    speed: f64,
    range: std::ops::RangeInclusive<f32>,
    suffix: &'static str,
}

#[allow(clippy::too_many_arguments)]
fn paint_pose_channel_field(
    ui: &mut egui::Ui,
    t: &Tokens,
    scope_id: egui::Id,
    cam_id: u64,
    cur: usize,
    spec: PoseChannelSpec,
    res: &mut CameraMenuResult,
) -> (f32, DragAction<f32>) {
    if lock_icon_button(ui, t, spec.lock_label, spec.locked) {
        res.actions.push(("animation.camera.setLocks", json!({ "cameraId": cam_id, spec.lock_field: !spec.locked })));
    }
    ui.label(RichText::new(spec.label).color(t.text_dim));
    let draft_id = egui::Id::unique(("cam-pose-dv", scope_id, cam_id, cur, spec.salt));
    drag_value_step(
        ui,
        draft_id,
        spec.stored,
        !spec.locked,
        |a, b| (a - b).abs() > 1e-4,
        |ui, v| ui.add(egui::DragValue::new(v).speed(spec.speed).range(spec.range).suffix(spec.suffix)),
    )
}

fn paint_pose_interp_row(ui: &mut egui::Ui, t: &Tokens, cam: &CameraTrack, cur: usize, existing: Option<&photocraft_doc::CameraKey>, res: &mut CameraMenuResult) {
    let uniform = uniform_key_interp(existing);
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new("Interp").color(t.text_dim));
        if uniform.is_none() {
            egui::Frame::NONE
                .fill(t.warning.gamma_multiply(0.18))
                .stroke(Stroke::new(1.0, t.warning))
                .corner_radius(CornerRadius::from(3.0))
                .inner_margin(egui::Margin::symmetric(4, 1))
                .show(ui, |ui| {
                    ui.label(RichText::new("Mixed").small().strong().color(t.warning));
                });
        }
        for (val, label) in [
            (CameraInterp::Hold, "Hold"),
            (CameraInterp::Linear, "Linear"),
            (CameraInterp::EaseIn, "Ease In"),
            (CameraInterp::EaseOut, "Ease Out"),
            (CameraInterp::EaseInOut, "Ease In/Out"),
        ] {
            if ui.selectable_label(uniform == Some(val), label).clicked() {
                res.stop = true;
                res.actions.push(camera_interp_set_key_action(cam.id.0, cur, val));
            }
        }
    });
}

fn paint_pose_key_buttons(
    ui: &mut egui::Ui,
    cam: &CameraTrack,
    cur: usize,
    pose: CameraPose,
    has_existing: bool,
    res: &mut CameraMenuResult,
) {
    ui.horizontal_wrapped(|ui| {
        if ui.button(tl!("Set Key")).clicked() {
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
        if ui.add_enabled(has_existing, egui::Button::new(tl!("Delete Key"))).clicked() {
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

#[allow(clippy::too_many_arguments)]
fn apply_pose_drag_outcomes(
    ctx: &egui::Context,
    anchor_id: egui::Id,
    anchor: Option<PoseDraftAnchor>,
    had_free_preview: bool,
    cam: &CameraTrack,
    cur: usize,
    auto_key: bool,
    stored_pose: CameraPose,
    next_pose: CameraPose,
    actions: [DragAction<f32>; 4],
    res: &mut CameraMenuResult,
) {
    let any_committed = actions.iter().any(|a| matches!(a, DragAction::Committed(_)));
    let any_drafting = actions.iter().any(|a| matches!(a, DragAction::Drafting(_)));
    let any_cancelled = actions.iter().any(|a| matches!(a, DragAction::Cancelled));

    if any_committed {
        ctx.data_mut(|d| d.remove::<PoseDraftAnchor>(anchor_id));
        if auto_key {
            res.discard_free_preview = true;
            push_pose_update(cam, cur, true, next_pose, res);
        } else {
            res.stop = true;
            res.set_free_preview = Some((cam.id.0, cur, next_pose));
        }
    } else if any_drafting {
        if anchor.is_none() {
            ctx.data_mut(|d| d.insert_temp(anchor_id, PoseDraftAnchor { pose: stored_pose, had_free_preview }));
        }
        res.stop = true;
        res.set_free_preview = Some((cam.id.0, cur, next_pose));
    } else if any_cancelled {
        ctx.data_mut(|d| d.remove::<PoseDraftAnchor>(anchor_id));
        if auto_key || !anchor.is_some_and(|a| a.had_free_preview) {
            res.discard_free_preview = true;
        } else if let Some(a) = anchor {
            res.set_free_preview = Some((cam.id.0, cur, a.pose));
        }
    } else if anchor.is_some() {
        ctx.data_mut(|d| d.remove::<PoseDraftAnchor>(anchor_id));
    }
}

fn camera_pose_controls(
    ui: &mut egui::Ui,
    t: &Tokens,
    cam: &CameraTrack,
    cur: usize,
    state: &CameraDropdownState<'_>,
    res: &mut CameraMenuResult,
) {
    let committed_pose = cam.eval_base_at(cur, state.tl.fps);
    let free_matches = state.free_preview.filter(|(cid, f, _)| *cid == cam.id.0 && *f == cur);
    let current_pose = free_matches.map_or(committed_pose, |(_, _, p)| p);
    let scope_id = ui.scope_id();
    let anchor_id = egui::Id::unique(("cam-pose-anchor", scope_id, cam.id.0, cur));
    let anchor = ui.ctx().data(|d| d.get_temp::<PoseDraftAnchor>(anchor_id));
    let stored_pose = if let Some(a) = anchor {
        a.pose
    } else if state.camera_auto_key {
        committed_pose
    } else {
        current_pose
    };
    let locks = state.locks;
    let narrow = ui.available_width() < 260.0;

    let x_spec = PoseChannelSpec {
        salt: "x",
        lock_field: "lockX",
        lock_label: tl!("Lock X"),
        label: "X",
        locked: locks.x,
        stored: stored_pose.x,
        speed: 1.0,
        range: -100_000.0..=100_000.0,
        suffix: " px",
    };
    let y_spec = PoseChannelSpec {
        salt: "y",
        lock_field: "lockY",
        lock_label: tl!("Lock Y"),
        label: "Y",
        locked: locks.y,
        stored: stored_pose.y,
        speed: 1.0,
        range: -100_000.0..=100_000.0,
        suffix: " px",
    };
    let z_spec = PoseChannelSpec {
        salt: "zoom",
        lock_field: "lockZoom",
        lock_label: tl!("Lock Zoom"),
        label: "Zoom",
        locked: locks.zoom,
        stored: stored_pose.zoom,
        speed: 0.02,
        range: 0.05..=20.0,
        suffix: "x",
    };
    let r_spec = PoseChannelSpec {
        salt: "rot",
        lock_field: "lockRot",
        lock_label: tl!("Lock Rotation"),
        label: "Rot",
        locked: locks.rotation,
        stored: stored_pose.rotation,
        speed: 0.5,
        range: -3600.0..=3600.0,
        suffix: " deg",
    };

    let (x, ax, y, ay, zoom, az, rot, ar) = if narrow {
        let (x, ax) = ui.horizontal(|ui| paint_pose_channel_field(ui, t, scope_id, cam.id.0, cur, x_spec, res)).inner;
        let (y, ay) = ui.horizontal(|ui| paint_pose_channel_field(ui, t, scope_id, cam.id.0, cur, y_spec, res)).inner;
        let (zoom, az) = ui.horizontal(|ui| paint_pose_channel_field(ui, t, scope_id, cam.id.0, cur, z_spec, res)).inner;
        let (rot, ar) = ui.horizontal(|ui| paint_pose_channel_field(ui, t, scope_id, cam.id.0, cur, r_spec, res)).inner;
        (x, ax, y, ay, zoom, az, rot, ar)
    } else {
        let ((x, ax), (y, ay)) = ui
            .horizontal(|ui| {
                let rx = paint_pose_channel_field(ui, t, scope_id, cam.id.0, cur, x_spec, res);
                let ry = paint_pose_channel_field(ui, t, scope_id, cam.id.0, cur, y_spec, res);
                (rx, ry)
            })
            .inner;
        let ((zoom, az), (rot, ar)) = ui
            .horizontal(|ui| {
                let rz = paint_pose_channel_field(ui, t, scope_id, cam.id.0, cur, z_spec, res);
                let rr = paint_pose_channel_field(ui, t, scope_id, cam.id.0, cur, r_spec, res);
                (rz, rr)
            })
            .inner;
        (x, ax, y, ay, zoom, az, rot, ar)
    };

    let next_pose = CameraPose {
        x: if locks.x { stored_pose.x } else { x },
        y: if locks.y { stored_pose.y } else { y },
        zoom: if locks.zoom { stored_pose.zoom } else { zoom },
        rotation: if locks.rotation { stored_pose.rotation } else { rot },
    };
    apply_pose_drag_outcomes(
        ui.ctx(),
        anchor_id,
        anchor,
        free_matches.is_some(),
        cam,
        cur,
        state.camera_auto_key,
        stored_pose,
        next_pose,
        [ax, ay, az, ar],
        res,
    );

    camera_reset_buttons(ui, cam, cur, current_pose, locks, state.camera_auto_key, res);

    let existing = cam.key_at(cur as u32);
    paint_pose_interp_row(ui, t, cam, cur, existing, res);
    paint_pose_key_buttons(ui, cam, cur, current_pose, existing.is_some(), res);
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
    let mut commit = false;
    ui.horizontal_wrapped(|ui| {
        commit |= ui.checkbox(&mut g.action_safe, tl!("Safe Action Area")).changed();
        commit |= ui.checkbox(&mut g.title_safe, tl!("Safe Title Area")).changed();
    });
    ui.horizontal_wrapped(|ui| {
        commit |= ui.checkbox(&mut g.rule_of_thirds, tl!("Rule of Thirds")).changed();
        commit |= ui.checkbox(&mut g.center_cross, tl!("Center Cross")).changed();
    });
    let matte_id = egui::Id::unique(("cam-matte-dv", ui.scope_id(), cam.id.0));
    let (_, matte_action) = ui
        .horizontal_wrapped(|ui| {
            ui.label(RichText::new(tl!("Matte")).color(t.text_dim));
            drag_value_step(ui, matte_id, g.matte_opacity, true, |a, b| a != b, |ui, v| {
                ui.add(egui::DragValue::new(v).speed(1).range(0..=100).suffix("%"))
            })
        })
        .inner;
    match matte_action {
        DragAction::Drafting(v) => set_matte_opacity_draft(ui.ctx(), cam.id.0, matte_id, v),
        DragAction::Committed(v) => {
            clear_matte_opacity_draft(ui.ctx(), cam.id.0, matte_id);
            g.matte_opacity = v;
            commit = true;
        }
        DragAction::Cancelled | DragAction::Idle => clear_matte_opacity_draft(ui.ctx(), cam.id.0, matte_id),
    }
    if commit {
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

fn paint_handheld_amp_field(ui: &mut egui::Ui, t: &Tokens, scope_id: egui::Id, cam_id: u64, enabled: bool, stored: f32) -> DragAction<f32> {
    ui.label(RichText::new("Amp").small().color(t.text_dim));
    let id = egui::Id::unique(("cam-hh-amp", scope_id, cam_id));
    drag_value_step(ui, id, stored, enabled, |a, b| (a - b).abs() > 1e-4, |ui, v| {
        ui.add(egui::DragValue::new(v).speed(0.3).range(0.0..=500.0).suffix(" px"))
    })
    .1
}

fn paint_handheld_freq_field(ui: &mut egui::Ui, t: &Tokens, scope_id: egui::Id, cam_id: u64, enabled: bool, stored: f32) -> DragAction<f32> {
    ui.label(RichText::new("Freq").small().color(t.text_dim));
    let id = egui::Id::unique(("cam-hh-freq", scope_id, cam_id));
    drag_value_step(ui, id, stored, enabled, |a, b| (a - b).abs() > 1e-4, |ui, v| {
        ui.add(egui::DragValue::new(v).speed(0.1).range(0.05..=60.0).suffix(" Hz"))
    })
    .1
}

fn paint_handheld_seed_field(ui: &mut egui::Ui, t: &Tokens, scope_id: egui::Id, cam_id: u64, enabled: bool, stored: u64) -> DragAction<u64> {
    ui.label(RichText::new("Seed").small().color(t.text_dim));
    let id = egui::Id::unique(("cam-hh-seed", scope_id, cam_id));
    drag_value_step(ui, id, stored, enabled, |a, b| a != b, |ui, v| {
        ui.add(egui::DragValue::new(v).speed(1.0).range(0..=999_999))
    })
    .1
}

fn camera_handheld_shake_controls(ui: &mut egui::Ui, t: &Tokens, cam: &CameraTrack, res: &mut CameraMenuResult) {
    let mut hh = cam.handheld;
    let mut commit = ui.checkbox(&mut hh.enabled, tl!("Handheld Shake")).changed();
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
    let scope_id = ui.scope_id();
    let narrow = ui.available_width() < 260.0;
    let (a_amp, a_freq, a_seed) = if narrow {
        let a_amp = ui.horizontal(|ui| paint_handheld_amp_field(ui, t, scope_id, cam.id.0, hh.enabled, hh.x_amp)).inner;
        let a_freq = ui.horizontal(|ui| paint_handheld_freq_field(ui, t, scope_id, cam.id.0, hh.enabled, hh.freq)).inner;
        let a_seed = ui.horizontal(|ui| paint_handheld_seed_field(ui, t, scope_id, cam.id.0, hh.enabled, hh.seed)).inner;
        (a_amp, a_freq, a_seed)
    } else {
        ui.horizontal_wrapped(|ui| {
            let a_amp = paint_handheld_amp_field(ui, t, scope_id, cam.id.0, hh.enabled, hh.x_amp);
            let a_freq = paint_handheld_freq_field(ui, t, scope_id, cam.id.0, hh.enabled, hh.freq);
            let a_seed = paint_handheld_seed_field(ui, t, scope_id, cam.id.0, hh.enabled, hh.seed);
            (a_amp, a_freq, a_seed)
        })
        .inner
    };
    if let DragAction::Committed(amp) = a_amp {
        hh.x_amp = amp;
        hh.y_amp = (amp * 0.85).clamp(0.0, 500.0);
        hh.preset = HandheldPreset::Custom;
        commit = true;
    }
    if let DragAction::Committed(freq) = a_freq {
        hh.freq = freq;
        hh.preset = HandheldPreset::Custom;
        commit = true;
    }
    if let DragAction::Committed(seed) = a_seed {
        hh.seed = seed;
        commit = true;
    }
    if commit {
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

fn paint_impact_shake_row(ui: &mut egui::Ui, t: &Tokens, scope_id: egui::Id, cam_id: u64, imp: &photocraft_doc::ImpactShake, res: &mut CameraMenuResult) {
    let mut dur = imp.duration_frames;
    let mut intensity = imp.intensity;
    let mut decay = imp.decay;
    let mut seed = imp.seed;
    let (a_dur, a_int, a_dec, a_seed) = ui
        .horizontal_wrapped(|ui| {
            ui.label(RichText::new(format!("F{}", imp.start_frame + 1)).small().monospace().color(t.accent_text));
            let a_dur = drag_value_step(ui, egui::Id::unique(("cam-imp-d", scope_id, cam_id, imp.id)), dur, true, |a, b| a != b, |ui, v| {
                ui.add(egui::DragValue::new(v).speed(0.5).range(1..=10_000).prefix("D:").suffix("f"))
            })
            .1;
            let a_int = drag_value_step(
                ui,
                egui::Id::unique(("cam-imp-i", scope_id, cam_id, imp.id)),
                intensity,
                true,
                |a, b| (a - b).abs() > 1e-4,
                |ui, v| ui.add(egui::DragValue::new(v).speed(0.5).range(0.0..=5_000.0).prefix("I:")),
            )
            .1;
            let a_dec = drag_value_step(
                ui,
                egui::Id::unique(("cam-imp-k", scope_id, cam_id, imp.id)),
                decay,
                true,
                |a, b| (a - b).abs() > 1e-4,
                |ui, v| ui.add(egui::DragValue::new(v).speed(0.1).range(0.0..=20.0).prefix("K:")),
            )
            .1;
            let a_seed = drag_value_step(ui, egui::Id::unique(("cam-imp-s", scope_id, cam_id, imp.id)), seed, true, |a, b| a != b, |ui, v| {
                ui.add(egui::DragValue::new(v).speed(1.0).range(0..=999_999).prefix("S:"))
            })
            .1;
            if crate::icons::button(ui, "trash", 16.0, false, "Delete impact shake").clicked() {
                res.actions.push(("animation.camera.shake.removeImpact", json!({ "cameraId": cam_id, "id": imp.id })));
            }
            (a_dur, a_int, a_dec, a_seed)
        })
        .inner;
    let mut commit = false;
    if let DragAction::Committed(v) = a_dur {
        dur = v;
        commit = true;
    }
    if let DragAction::Committed(v) = a_int {
        intensity = v;
        commit = true;
    }
    if let DragAction::Committed(v) = a_dec {
        decay = v;
        commit = true;
    }
    if let DragAction::Committed(v) = a_seed {
        seed = v;
        commit = true;
    }
    if commit {
        res.actions.push((
            "animation.camera.shake.updateImpact",
            json!({
                "cameraId": cam_id,
                "id": imp.id,
                "durationFrames": dur,
                "intensity": intensity,
                "decay": decay,
                "seed": seed,
            }),
        ));
    }
}

fn camera_impact_shake_controls(ui: &mut egui::Ui, t: &Tokens, cam: &CameraTrack, cur: usize, res: &mut CameraMenuResult) {
    ui.horizontal_wrapped(|ui| {
        if ui.button(tl!("Add Impact Burst at Playhead")).clicked() {
            res.stop = true;
            res.actions.push((
                "animation.camera.shake.addImpact",
                json!({ "cameraId": cam.id.0, "startFrame": cur, "durationFrames": 8, "intensity": 18.0, "decay": 3.5 }),
            ));
        }
    });
    let scope_id = ui.scope_id();
    for imp in &cam.impact_shakes {
        paint_impact_shake_row(ui, t, scope_id, cam.id.0, imp, res);
    }
}

fn paint_mb_samples_field(ui: &mut egui::Ui, t: &Tokens, scope_id: egui::Id, cam_id: u64, enabled: bool, stored: u8) -> DragAction<u8> {
    ui.label(RichText::new(tl!("Samples")).color(t.text_dim));
    let id = egui::Id::unique(("cam-mb-samples", scope_id, cam_id));
    drag_value_step(ui, id, stored, enabled, |a, b| a != b, |ui, v| {
        ui.add(egui::DragValue::new(v).speed(0.2).range(MIN_MOTION_BLUR_SAMPLES..=MAX_MOTION_BLUR_SAMPLES))
    })
    .1
}

fn paint_mb_shutter_field(ui: &mut egui::Ui, t: &Tokens, scope_id: egui::Id, cam_id: u64, enabled: bool, stored: f32) -> DragAction<f32> {
    ui.label(RichText::new(tl!("Shutter")).color(t.text_dim));
    let id = egui::Id::unique(("cam-mb-shutter", scope_id, cam_id));
    drag_value_step(ui, id, stored, enabled, |a, b| (a - b).abs() > 1e-4, |ui, v| {
        ui.add(egui::DragValue::new(v).speed(2.0).range(0.0..=MAX_SHUTTER_ANGLE).suffix(" deg"))
    })
    .1
}

fn camera_motion_blur_controls(ui: &mut egui::Ui, t: &Tokens, cam: &CameraTrack, res: &mut CameraMenuResult) {
    let mut mb = cam.motion_blur;
    let mut commit = ui.checkbox(&mut mb.enabled, tl!("Motion Blur (Live Preview)")).changed();
    let scope_id = ui.scope_id();
    let narrow = ui.available_width() < 260.0;
    let (a_samples, a_shutter) = if narrow {
        let a_samples = ui.horizontal(|ui| paint_mb_samples_field(ui, t, scope_id, cam.id.0, mb.enabled, mb.samples)).inner;
        let a_shutter = ui.horizontal(|ui| paint_mb_shutter_field(ui, t, scope_id, cam.id.0, mb.enabled, mb.shutter_angle)).inner;
        (a_samples, a_shutter)
    } else {
        ui.horizontal_wrapped(|ui| {
            let a_samples = paint_mb_samples_field(ui, t, scope_id, cam.id.0, mb.enabled, mb.samples);
            let a_shutter = paint_mb_shutter_field(ui, t, scope_id, cam.id.0, mb.enabled, mb.shutter_angle);
            (a_samples, a_shutter)
        })
        .inner
    };
    if let DragAction::Committed(s) = a_samples {
        mb.samples = s;
        commit = true;
    }
    if let DragAction::Committed(sh) = a_shutter {
        mb.shutter_angle = sh;
        commit = true;
    }
    if commit {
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
        ui.spacing_mut().scroll.fade.strength = 0.0;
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
            res.actions.push(camera_interp_set_key_action(cam.id.0, ctx_frame, val));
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

#[cfg(test)]
mod tests {
    use super::*;
    use egui_kittest::{Harness, kittest::Queryable};
    use photocraft_doc::{CameraKey, CameraTrack, Timeline};

    #[test]
    fn interp_buttons_emit_clear_channel_interps_and_detect_mixed_channels() {
        let mut cam = CameraTrack { enabled: true, ..CameraTrack::default() };
        cam.set_key(CameraKey {
            frame: 0,
            interp: CameraInterp::Linear,
            interp_x: Some(CameraInterp::EaseIn),
            interp_y: Some(CameraInterp::Hold),
            ..CameraKey::default()
        });
        assert_eq!(uniform_key_interp(cam.key_at(0)), None);

        cam.set_key(CameraKey {
            frame: 2,
            interp: CameraInterp::EaseOut,
            ..CameraKey::default()
        });
        assert_eq!(uniform_key_interp(cam.key_at(2)), Some(CameraInterp::EaseOut));

        let tl = Timeline { duration: 12, fps: 24.0, current: 0, camera: Some(cam), ..Timeline::default() };

        struct HarnessState {
            tl: Timeline,
            rename_buf: Option<(u64, String)>,
            captured: Vec<(&'static str, Value)>,
        }

        let mut h = Harness::builder()
            .with_size(vec2(260.0, 520.0))
            .with_step_dt(0.016)
            .build_ui_state(
                |ui, st: &mut HarnessState| {
                    if !ui.ctx().fonts(|f| f.families().contains(&egui::FontFamily::Name("medium".into()))) {
                        return;
                    }
                    let t = Tokens::get(ui.ctx());
                    let state = CameraDropdownState {
                        doc: None,
                        tl: &st.tl,
                        locks: CameraChannelLocks::default(),
                        camera_view_active: false,
                        camera_overlay_visible: true,
                        camera_edit_on_canvas: false,
                        camera_auto_key: true,
                        free_preview: None,
                        camera_popup_open: false,
                    };
                    let mut res = CameraMenuResult::default();
                    paint_camera_transform_tab(ui, &t, &state, &mut st.rename_buf, &mut res);
                    st.captured.extend(res.actions);
                },
                HarnessState { tl, rename_buf: None, captured: Vec::new() },
            );
        crate::PhotocraftApp::setup_context(&h.ctx, crate::theme::ThemeKind::ALL[0]);
        h.run_steps(2);

        // Mixed badge is displayed because interp_x != interp_y on frame 0.
        assert!(h.query_by_label("Mixed").is_some());

        // Clicking an Interp button emits animation.camera.setKey with clearChannelInterps: true.
        h.get_by_label("Ease Out").click();
        h.run_steps(1);
        let found = h.state().captured.iter().find(|(cmd, _)| *cmd == "animation.camera.setKey");
        let (_, params) = found.expect("clicking Interp button should queue animation.camera.setKey");
        assert_eq!(params.get("interp").and_then(Value::as_str), Some("easeOut"));
        assert_eq!(params.get("clearChannelInterps").and_then(Value::as_bool), Some(true));
    }
}
