//! On-demand 2D animation camera toolbar controls, multi-camera & cut track UI,
//! shake controls, keyframe multi-select/drag/context menu, and unified Auto-Key/Dirty banner.

use egui::{Color32, CornerRadius, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, pos2, vec2};
use photocraft_doc::camera::{
    CameraPostFx, MAX_CAMERA_OFFSET, MAX_CAMERA_ROTATION, MAX_CAMERA_ZOOM, MAX_MOTION_BLUR_SAMPLES, MAX_POST_FX_BLOOM_INTENSITY,
    MAX_POST_FX_BLOOM_RADIUS_PX, MAX_POST_FX_CA_STRENGTH_PX, MAX_POST_FX_GRAIN_SIZE, MAX_POST_FX_LETTERBOX_PCT, MAX_SHUTTER_ANGLE,
    MIN_CAMERA_ZOOM, MIN_MOTION_BLUR_SAMPLES, MIN_POST_FX_BLOOM_RADIUS_PX, MIN_POST_FX_GRAIN_SIZE,
};
use photocraft_doc::{CameraAspectPreset, CameraInterp, CameraPose, CameraTrack, Document, HandheldPreset, Layer, LayerContent, MAX_GROUP_DEPTH, Timeline};
use photocraft_engine::CameraChannelLocks;
use serde_json::{Value, json};

use crate::panels::layer_motion_panel::{ChannelKeyState, channel_field_style};
use crate::panels::timeline_camera_graph::CameraGraphState;
use crate::panels::timeline_ui::TimelineSelection;
use crate::theme::Tokens;

/// Height of the optional on-demand 2D Camera keyframe track row (0 when absent).
pub(crate) const CAMERA_ROW_H: f32 = 22.0;
/// Height of the on-demand Camera Cut Track row.
pub(crate) const CUTS_ROW_H: f32 = 20.0;
const EDGE_HIT_PX: f32 = 5.0;

/// Dynamically inferred motion or hold clip span on a `CameraTrack` row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CameraClipSpan {
    pub start_frame: u32,
    pub end_frame: u32,
    pub is_hold: bool,
    pub label: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CameraTrackDragMode {
    MoveKeys,
    MoveClip { start_frame: u32, end_frame: u32 },
    ResizeLeft { start_frame: u32, end_frame: u32, new_start: u32 },
    ResizeRight { start_frame: u32, end_frame: u32, new_end: u32 },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CameraKeyDragState {
    pub camera_id: u64,
    pub mode: CameraTrackDragMode,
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
    pub set_depth_free_preview: Option<(u64, usize, photocraft_doc::CameraDepthPose)>,
    pub discard_depth_free_preview: bool,
    pub fit_frame_range: Option<(usize, usize)>,
    pub scrubbed_frame: Option<usize>,
    pub scrub_is_drag: bool,
    pub camera_quick_cmd: Option<bool>,
    pub set_ghost_frames: Option<bool>,
    pub set_drag_to_frame: Option<bool>,
    pub set_pip_monitor: Option<bool>,
    pub copy_pose: Option<CameraPose>,
    pub set_stretch_factor: Option<f32>,
    pub save_clip_as_preset: Option<(u32, u32, String)>,
    pub set_layer_auto_key: Option<bool>,
    pub set_layer_motion_preview: Option<Option<crate::panels::layer_motion_panel::LayerMotionLivePreview>>,
    pub set_puppet_live_preview: Option<Option<crate::panels::layer_motion_panel::PuppetLivePreview>>,
    pub set_post_fx_preview: Option<Option<crate::canvas::camera_overlay::CameraPostFxLivePreview>>,
    pub set_camera_fx_preview: Option<Option<crate::canvas::camera_overlay::CameraFxLivePreview>>,
    pub open_camera_fx_graph: Option<(u64, photocraft_doc::CameraFxChannelId)>,
    pub open_camera_channel_graph: Option<(u64, photocraft_doc::CameraTransformChannelId)>,
}

pub(crate) struct CameraDropdownState<'a> {
    pub doc: Option<&'a Document>,
    pub tl: &'a Timeline,
    pub locks: CameraChannelLocks,
    pub camera_view_active: bool,
    pub camera_overlay_visible: bool,
    pub camera_edit_on_canvas: bool,
    pub camera_auto_key: bool,
    pub default_tangent: CameraInterp,
    pub free_preview: Option<(u64, usize, CameraPose)>,
    pub camera_popup_open: bool,
    pub active_layer: Option<(u64, bool, Option<photocraft_geom::Rect>)>,
    pub selected_frame_range: Option<(usize, usize)>,
    pub pose_clipboard: Option<CameraPose>,
    pub ghost_frames: bool,
    pub drag_to_frame: bool,
    pub pip_monitor: bool,
    pub stretch_factor: f32,
    pub post_fx_live_preview: Option<&'a crate::canvas::camera_overlay::CameraPostFxLivePreview>,
    pub camera_fx_live_preview: Option<&'a crate::canvas::camera_overlay::CameraFxLivePreview>,
}

fn layer_content_bounds_rec(layer: &Layer, depth: usize) -> Option<photocraft_geom::Rect> {
    if depth > MAX_GROUP_DEPTH {
        return None;
    }
    match &layer.content {
        LayerContent::Raster(s) => {
            let r = s.content_bounds();
            (!r.is_empty()).then_some(r)
        }
        LayerContent::Text(t) => t.cache.as_ref().map(|s| s.content_bounds()).filter(|r| !r.is_empty()),
        LayerContent::Shape(sh) => sh.cache.as_ref().map(|s| s.content_bounds()).filter(|r| !r.is_empty()),
        LayerContent::Smart(sm) => sm.cache.as_ref().map(|s| s.content_bounds()).filter(|r| !r.is_empty()),
        LayerContent::Group(g) => {
            let mut acc = photocraft_geom::Rect::EMPTY;
            for child in &g.children {
                if let Some(r) = layer_content_bounds_rec(child, depth + 1) {
                    acc = acc.union(&r);
                }
            }
            (!acc.is_empty()).then_some(acc)
        }
        LayerContent::Adjustment(_) | LayerContent::Fill(_) => None,
    }
}

/// Computes the non-empty document-space content bounds of `layer`, recursing into groups up to `MAX_GROUP_DEPTH`.
pub(crate) fn active_layer_content_bounds(layer: &Layer) -> Option<photocraft_geom::Rect> {
    layer_content_bounds_rec(layer, 0)
}

/// Computes a camera pose that frames `target = [x0, y0, x1, y1]` with padding `pad_mul`,
/// honoring `locks` and preserving `current.rotation`.
pub(crate) fn pose_to_frame_doc_rect(
    doc_size: photocraft_geom::Size,
    preset: CameraAspectPreset,
    target: [f64; 4],
    pad_mul: f64,
    current: CameraPose,
    locks: CameraChannelLocks,
) -> Option<CameraPose> {
    if doc_size.width == 0 || doc_size.height == 0 || !pad_mul.is_finite() || !target.iter().all(|v| v.is_finite()) {
        return None;
    }
    let x0 = target[0].min(target[2]);
    let x1 = target[0].max(target[2]);
    let y0 = target[1].min(target[3]);
    let y1 = target[1].max(target[3]);
    let w = x1 - x0;
    let h = y1 - y0;
    if w <= 1e-3 || h <= 1e-3 {
        return None;
    }
    let (ap_w, ap_h) = preset.aperture_size_in_doc(doc_size);
    let pad = pad_mul.max(1.0);
    let tw = w * pad;
    let th = h * pad;
    let dw = f64::from(doc_size.width);
    let dh = f64::from(doc_size.height);
    let cx = (x0 + x1) * 0.5;
    let cy = (y0 + y1) * 0.5;
    let x_f = cx - dw * 0.5;
    let y_f = cy - dh * 0.5;
    let zoom_f = (ap_w / tw).min(ap_h / th);
    if !x_f.is_finite() || !y_f.is_finite() || !zoom_f.is_finite() {
        return None;
    }
    let x = (x_f as f32).clamp(-MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET);
    let y = (y_f as f32).clamp(-MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET);
    let zoom = (zoom_f as f32).clamp(MIN_CAMERA_ZOOM, MAX_CAMERA_ZOOM);
    Some(CameraPose {
        x: if locks.x { current.x } else { x },
        y: if locks.y { current.y } else { y },
        zoom: if locks.zoom { current.zoom } else { zoom },
        rotation: current.rotation,
    })
}

/// Returns `true` if any camera viewport corner lies outside `[0..dw, 0..dh]` beyond `0.5 px`.
pub(crate) fn pose_outside_canvas(pose: CameraPose, doc_size: photocraft_geom::Size, preset: CameraAspectPreset) -> bool {
    let dw = f64::from(doc_size.width.max(1));
    let dh = f64::from(doc_size.height.max(1));
    let out_size = preset.output_size(doc_size);
    let corners = pose.viewport_corners_for_output(doc_size, out_size);
    const TOL: f64 = 0.5;
    corners
        .iter()
        .any(|&[x, y]| !(-TOL..=dw + TOL).contains(&x) || !(-TOL..=dh + TOL).contains(&y))
}

/// Returns a closed-form clamped pose keeping the rotated camera viewport inside `[0..dw, 0..dh]`,
/// respecting per-channel locks.
pub(crate) fn clamp_pose_inside_canvas(
    pose: CameraPose,
    doc_size: photocraft_geom::Size,
    preset: CameraAspectPreset,
    locks: CameraChannelLocks,
) -> CameraPose {
    let dw = f64::from(doc_size.width.max(1));
    let dh = f64::from(doc_size.height.max(1));
    let (ap_w0, ap_h0) = preset.aperture_size_in_doc(doc_size);
    let out_size = preset.output_size(doc_size);
    let ow = f64::from(out_size.width.max(1));
    let oh = f64::from(out_size.height.max(1));
    let iso1 = (dw / ow).min(dh / oh);
    let ap_w = ap_w0.max(ow * iso1);
    let ap_h = ap_h0.max(oh * iso1);

    let rot = if pose.rotation.is_finite() {
        pose.rotation.clamp(-MAX_CAMERA_ROTATION, MAX_CAMERA_ROTATION)
    } else {
        0.0
    };
    let rad = f64::from(rot).to_radians();
    let sin_a = rad.sin().abs();
    let cos_a = rad.cos().abs();
    let bb_w1 = ap_w * cos_a + ap_h * sin_a;
    let bb_h1 = ap_w * sin_a + ap_h * cos_a;
    let min_zoom = (bb_w1 / dw).max(bb_h1 / dh);

    let mut zoom = if pose.zoom.is_finite() {
        pose.zoom.clamp(MIN_CAMERA_ZOOM, MAX_CAMERA_ZOOM)
    } else {
        1.0
    };
    if !locks.zoom && min_zoom.is_finite() && f64::from(zoom) < min_zoom {
        zoom = ((min_zoom * (1.0 + 1e-5)) as f32).clamp(MIN_CAMERA_ZOOM, MAX_CAMERA_ZOOM);
    }

    let z = f64::from(zoom);
    let max_ox = ((dw - bb_w1 / z) * 0.5).max(0.0) as f32;
    let max_oy = ((dh - bb_h1 / z) * 0.5).max(0.0) as f32;

    let raw_x = if pose.x.is_finite() { pose.x } else { 0.0 };
    let raw_y = if pose.y.is_finite() { pose.y } else { 0.0 };
    let x = if locks.x {
        pose.x
    } else {
        raw_x.clamp(-max_ox, max_ox).clamp(-MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET)
    };
    let y = if locks.y {
        pose.y
    } else {
        raw_y.clamp(-max_oy, max_oy).clamp(-MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET)
    };
    CameraPose { x, y, zoom, rotation: rot }
}

pub(crate) fn interp_key_str(interp: CameraInterp) -> &'static str {
    match interp {
        CameraInterp::Auto => "auto",
        CameraInterp::Hold => "hold",
        CameraInterp::Linear => "linear",
        CameraInterp::EaseIn => "easeIn",
        CameraInterp::EaseOut => "easeOut",
        CameraInterp::EaseInOut => "easeInOut",
        CameraInterp::Bezier { .. } => "bezier",
    }
}

/// Encodes [`CameraInterp`] in the JSON schema accepted by `animation.camera.*` commands.
pub(crate) fn camera_interp_json(interp: CameraInterp) -> Value {
    match interp.sanitized() {
        CameraInterp::Bezier { cp1, cp2 } => json!({ "bezier": { "cp1": cp1, "cp2": cp2 } }),
        other => json!(interp_key_str(other)),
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
            "interp": camera_interp_json(val),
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

/// Returns the subset of `[X, Y, Zoom, Rotation]` channels that differ between `prev` and `next`.
pub(crate) fn changed_pose_channels(prev: CameraPose, next: CameraPose) -> Vec<(photocraft_doc::CameraTransformChannelId, f32)> {
    use photocraft_doc::CameraTransformChannelId as Ch;
    let mut out = Vec::with_capacity(4);
    if (next.x - prev.x).abs() > 1e-4 {
        out.push((Ch::X, next.x));
    }
    if (next.y - prev.y).abs() > 1e-4 {
        out.push((Ch::Y, next.y));
    }
    if (next.zoom - prev.zoom).abs() > 1e-4 {
        out.push((Ch::Zoom, next.zoom));
    }
    if (next.rotation - prev.rotation).abs() > 1e-4 {
        out.push((Ch::Rotation, next.rotation));
    }
    out
}

/// Unified pose-update path shared by canvas gizmos and numeric controls.
pub(crate) fn apply_pose_update_action(
    cam: &CameraTrack,
    cur: usize,
    fps: f32,
    auto_key: bool,
    default_tangent: CameraInterp,
    pose: CameraPose,
) -> Result<(&'static str, Value), (u64, usize, CameraPose)> {
    let committed = cam.eval_base_at(cur, fps);
    let changed = changed_pose_channels(committed, pose);
    if changed.is_empty() {
        return Err((cam.id.0, cur, pose));
    }
    let all_keyed = changed.iter().all(|&(ch, _)| camera_channel_key_state(cam, ch, cur) == ChannelKeyState::Keyed);
    if auto_key || all_keyed {
        let mut ch_map = serde_json::Map::new();
        for &(ch, v) in &changed {
            ch_map.insert(ch.id().to_owned(), json!(v));
        }
        return Ok((
            "animation.camera.setChannelKey",
            json!({
                "cameraId": cam.id.0,
                "frame": cur as u32,
                "channels": ch_map,
                "interp": camera_interp_json(default_tangent),
                "interpNewOnly": true,
            }),
        ));
    }
    let all_static = changed.iter().all(|&(ch, _)| camera_channel_key_state(cam, ch, cur) == ChannelKeyState::Static);
    if all_static {
        let mut obj = serde_json::Map::new();
        obj.insert("cameraId".into(), json!(cam.id.0));
        for &(ch, v) in &changed {
            obj.insert(ch.id().to_owned(), json!(v));
        }
        return Ok(("animation.camera.setStaticPose", Value::Object(obj)));
    }
    Err((cam.id.0, cur, pose))
}

fn push_pose_update(
    cam: &CameraTrack,
    cur: usize,
    fps: f32,
    auto_key: bool,
    default_tangent: CameraInterp,
    pose: CameraPose,
    res: &mut CameraMenuResult,
) {
    res.stop = true;
    if changed_pose_channels(cam.eval_base_at(cur, fps), pose).is_empty() {
        res.discard_free_preview = true;
        return;
    }
    match apply_pose_update_action(cam, cur, fps, auto_key, default_tangent, pose) {
        Ok(action) => {
            res.discard_free_preview = true;
            res.actions.push(action);
        }
        Err(fp) => res.set_free_preview = Some(fp),
    }
}

/// Renders an inline Dirty Warning banner with 1-click `Key Now` / `Update Key Now` and `Discard`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn paint_camera_dirty_banner(
    ui: &mut egui::Ui,
    t: &Tokens,
    cam: &CameraTrack,
    cur: usize,
    fps: f32,
    auto_key: bool,
    default_tangent: CameraInterp,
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
    let has_key = cam.has_any_key_at(cur as u32);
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
                    let mut changed = changed_pose_channels(cam.eval_base_at(cur, fps), pose);
                    if changed.is_empty() {
                        use photocraft_doc::CameraTransformChannelId as Ch;
                        changed = vec![(Ch::X, pose.x), (Ch::Y, pose.y), (Ch::Zoom, pose.zoom), (Ch::Rotation, pose.rotation)];
                    }
                    let mut ch_map = serde_json::Map::new();
                    for (ch, v) in changed {
                        ch_map.insert(ch.id().to_owned(), json!(v));
                    }
                    res.actions.push((
                        "animation.camera.setChannelKey",
                        json!({
                            "cameraId": cam.id.0,
                            "frame": cur as u32,
                            "channels": ch_map,
                            "interp": camera_interp_json(default_tangent),
                            "interpNewOnly": true,
                        }),
                    ));
                }
                if ui.small_button("Discard").clicked() {
                    res.discard_free_preview = true;
                }
            });
        });
}

fn paint_camera_status_bar(
    ui: &mut egui::Ui,
    t: &Tokens,
    cam: &CameraTrack,
    cur: usize,
    selected_range: Option<(usize, usize)>,
) {
    let key_state = if cam.has_any_key_at(cur as u32) { "Keyed" } else if cam.has_any_transform_keys() { "Interp" } else { "Static" };
    let key_count = cam.all_transform_key_frames().len();
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new(format!("F{} | {key_state} | {key_count} Keys", cur + 1)).small().monospace().color(t.text_dim));
        if cam.locked {
            egui::Frame::NONE
                .fill(t.warning.gamma_multiply(0.18))
                .stroke(Stroke::new(1.0, t.warning))
                .corner_radius(CornerRadius::from(3.0))
                .inner_margin(egui::Margin::symmetric(4, 1))
                .show(ui, |ui| {
                    ui.label(RichText::new("LOCKED").small().strong().color(t.warning));
                });
        }
        if let Some((a, b)) = selected_range {
            egui::Frame::NONE
                .fill(t.accent_soft)
                .stroke(Stroke::new(1.0, t.accent))
                .corner_radius(CornerRadius::from(3.0))
                .inner_margin(egui::Margin::symmetric(4, 1))
                .show(ui, |ui| {
                    ui.label(RichText::new(format!("Sel F{}..F{}", a + 1, b + 1)).small().monospace().color(t.accent_text));
                });
        }
    });
}

fn paint_camera_rig_actions(
    ui: &mut egui::Ui,
    t: &Tokens,
    state: &CameraDropdownState<'_>,
    cam: &CameraTrack,
    cur: usize,
    res: &mut CameraMenuResult,
) {
    if ui.small_button("Dup").on_hover_text("Duplicate active 2D Camera").clicked() {
        res.stop = true;
        res.actions.push(("animation.camera.duplicate", json!({ "cameraId": cam.id.0, "select": true })));
    }
    let lock_tip = if cam.locked { "Unlock Camera Track" } else { "Lock Camera Track" };
    if lock_icon_button(ui, t, lock_tip, cam.locked) {
        res.stop = true;
        res.actions.push(("animation.camera.setSettings", json!({ "cameraId": cam.id.0, "locked": !cam.locked })));
    }
    let (has_layer, layer_pinned, layer_id) = match state.active_layer {
        Some((lid, pinned, _)) => (true, pinned, lid),
        None => (false, false, 0),
    };
    let pin_tip = if !has_layer {
        "Select a layer to pin it to the screen (ignore camera)"
    } else if layer_pinned {
        "Unpin active layer from screen (follow camera)"
    } else {
        "Pin active layer to screen (ignore camera)"
    };
    let pin_resp = ui
        .add_enabled_ui(has_layer, |ui| ui.selectable_label(layer_pinned, "Pin Layer"))
        .inner
        .on_hover_text(pin_tip);
    if pin_resp.clicked() && has_layer {
        res.stop = true;
        res.actions.push(("layer.setIgnoreCamera", json!({ "layer": layer_id, "ignoreCamera": !layer_pinned })));
    }
    if ui.small_button("Cut Here").on_hover_text("Insert Camera Cut to active camera at Playhead").clicked() {
        res.stop = true;
        res.actions.push(("animation.camera.cut.add", json!({ "frame": cur, "cameraId": cam.id.0 })));
    }
}

/// Renders Multi-Camera switcher (`Active Camera`, `Add Camera`, `Dup`, `Rename`, `Lock`, `Pin Layer`, `Cut Here`).
pub(crate) fn paint_camera_rig_switcher(
    ui: &mut egui::Ui,
    t: &Tokens,
    state: &CameraDropdownState<'_>,
    cam: &CameraTrack,
    rename_buf: &mut Option<(u64, String)>,
    compact: bool,
    res: &mut CameraMenuResult,
) {
    let cur = state.tl.current.min(state.tl.duration.saturating_sub(1));
    let tracks: Vec<&CameraTrack> = state
        .doc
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

        paint_camera_rig_actions(ui, t, state, cam, cur, res);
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
    let mut ghosts = state.ghost_frames;
    if ui
        .checkbox(&mut ghosts, tl!("Ghost Frames"))
        .on_hover_text("Show previous and next keyframe camera outlines on canvas")
        .clicked()
    {
        res.set_ghost_frames = Some(ghosts);
    }
    let mut pip = state.pip_monitor;
    if ui
        .checkbox(&mut pip, tl!("PiP Monitor"))
        .on_hover_text(tl!("Show floating live GPU 2D Camera PiP monitor on canvas"))
        .clicked()
    {
        res.set_pip_monitor = Some(pip);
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
    state: &CameraDropdownState<'_>,
    res: &mut CameraMenuResult,
) {
    let fps = state.tl.fps;
    let auto_key = state.camera_auto_key;
    let def_t = state.default_tangent;
    ui.horizontal_wrapped(|ui| {
        if ui.add_enabled(!(locks.x && locks.y), egui::Button::new(tl!("Reset Pos"))).clicked() {
            let mut next = pose;
            if !locks.x {
                next.x = 0.0;
            }
            if !locks.y {
                next.y = 0.0;
            }
            push_pose_update(cam, cur, fps, auto_key, def_t, next, res);
        }
        if ui.add_enabled(!locks.zoom, egui::Button::new(tl!("Reset Zoom"))).clicked() {
            push_pose_update(cam, cur, fps, auto_key, def_t, CameraPose { zoom: 1.0, ..pose }, res);
        }
        if ui.add_enabled(!locks.rotation, egui::Button::new(tl!("Reset Rot"))).clicked() {
            push_pose_update(cam, cur, fps, auto_key, def_t, CameraPose { rotation: 0.0, ..pose }, res);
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
            push_pose_update(cam, cur, fps, auto_key, def_t, next, res);
        }
    });
}

struct PoseChannelSpec {
    ch: photocraft_doc::CameraTransformChannelId,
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

fn camera_channel_key_state(cam: &CameraTrack, ch: photocraft_doc::CameraTransformChannelId, cur: usize) -> ChannelKeyState {
    let Some(tr) = cam.channel_track(ch) else {
        return ChannelKeyState::Static;
    };
    if tr.key_at(cur as u32).is_some() {
        ChannelKeyState::Keyed
    } else {
        ChannelKeyState::InBetween
    }
}

fn pose_channel_diamond_tooltip(ch: photocraft_doc::CameraTransformChannelId, state: ChannelKeyState, cur: usize) -> String {
    match state {
        ChannelKeyState::Static => format!("{} static - Click to set key at F{}", ch.label(), cur + 1),
        ChannelKeyState::InBetween => format!("{} interpolated at F{} - Click to set key here", ch.label(), cur + 1),
        ChannelKeyState::Keyed => format!("{} keyed at F{} - Click to delete key", ch.label(), cur + 1),
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_camera_channel_context_menu(
    resp: &egui::Response,
    cam: &CameraTrack,
    ch: photocraft_doc::CameraTransformChannelId,
    cur: usize,
    cur_val: f32,
    locked: bool,
    default_tangent: CameraInterp,
    res: &mut CameraMenuResult,
) {
    let tr = cam.channel_track(ch);
    let key = tr.and_then(|t| t.key_at(cur as u32)).copied();
    let has_track = tr.is_some();
    let has_key = key.is_some();
    let prev_key = tr.and_then(|t| t.prev_key_frame(cur as u32));
    let next_key = tr.and_then(|t| t.next_key_frame(cur as u32));
    let editable = !cam.locked && !locked;
    resp.context_menu(|ui| {
        ui.label(RichText::new(ch.label()).small().strong());
        ui.separator();
        if ui.add_enabled(editable, egui::Button::new(tl!("Set Key"))).clicked() {
            res.stop = true;
            res.discard_free_preview = true;
            let mut m = serde_json::Map::new();
            m.insert("cameraId".into(), json!(cam.id.0));
            m.insert("frame".into(), json!(cur as u32));
            m.insert("channel".into(), json!(ch.id()));
            m.insert("value".into(), json!(cur_val));
            if !has_key {
                m.insert("interp".into(), camera_interp_json(default_tangent));
            }
            res.actions.push(("animation.camera.setChannelKey", Value::Object(m)));
            ui.close();
        }
        if ui.add_enabled(editable && has_track && !has_key, egui::Button::new(tl!("Insert Key (Preserve Curve)"))).clicked() {
            res.stop = true;
            res.discard_free_preview = true;
            res.actions.push((
                "animation.camera.insertChannelKey",
                json!({ "cameraId": cam.id.0, "channel": ch.id(), "frame": cur as u32, "defaultInterp": camera_interp_json(default_tangent) }),
            ));
            ui.close();
        }
        if ui.add_enabled(editable && has_key, egui::Button::new(tl!("Delete Key"))).clicked() {
            res.stop = true;
            res.actions.push((
                "animation.camera.deleteChannelKeys",
                json!({ "cameraId": cam.id.0, "items": [{ "channel": ch.id(), "frames": [cur as u32] }] }),
            ));
            ui.close();
        }
        ui.add_enabled_ui(editable && has_key, |ui| {
            ui.menu_button(tl!("Interpolation"), |ui| {
                for (interp, key_str, label) in [
                    (CameraInterp::Auto, "auto", "Auto"),
                    (CameraInterp::Hold, "hold", "Hold"),
                    (CameraInterp::Linear, "linear", "Linear"),
                    (CameraInterp::EaseIn, "easeIn", "Ease In"),
                    (CameraInterp::EaseOut, "easeOut", "Ease Out"),
                    (CameraInterp::EaseInOut, "easeInOut", "Ease In-Out"),
                ] {
                    if ui.selectable_label(key.is_some_and(|k| k.interp == interp), label).clicked() {
                        res.stop = true;
                        res.actions.push((
                            "animation.camera.setChannelKey",
                            json!({ "cameraId": cam.id.0, "frame": cur as u32, "channel": ch.id(), "interp": key_str }),
                        ));
                        ui.close();
                    }
                }
            });
            let is_bd = key.is_some_and(|k| k.breakdown);
            if ui.selectable_label(is_bd, tl!("Toggle Breakdown")).clicked() {
                res.stop = true;
                res.actions.push((
                    "animation.camera.setChannelKey",
                    json!({ "cameraId": cam.id.0, "frame": cur as u32, "channel": ch.id(), "breakdown": !is_bd }),
                ));
                ui.close();
            }
        });
        ui.separator();
        if ui.add_enabled(prev_key.is_some(), egui::Button::new(tl!("Prev Key"))).clicked()
            && let Some(pf) = prev_key
        {
            res.stop = true;
            res.actions.push(("timeline.setFrame", json!({ "frame": pf })));
            ui.close();
        }
        if ui.add_enabled(next_key.is_some(), egui::Button::new(tl!("Next Key"))).clicked()
            && let Some(nf) = next_key
        {
            res.stop = true;
            res.actions.push(("timeline.setFrame", json!({ "frame": nf })));
            ui.close();
        }
        ui.separator();
        if ui.add_enabled(!cam.locked && has_track, egui::Button::new(tl!("Clear Channel"))).clicked() {
            res.stop = true;
            res.actions.push(("animation.camera.clearChannel", json!({ "cameraId": cam.id.0, "channel": ch.id() })));
            ui.close();
        }
        if ui.add_enabled(has_track, egui::Button::new(tl!("Open in Graph Editor"))).clicked() {
            res.open_camera_channel_graph = Some((cam.id.0, ch));
            ui.close();
        }
        if ui.add_enabled(editable, egui::Button::new(tl!("Reset Value"))).clicked() {
            let def = ch.bounds().0;
            res.stop = true;
            res.discard_free_preview = true;
            if has_track {
                let mut m = serde_json::Map::new();
                m.insert("cameraId".into(), json!(cam.id.0));
                m.insert("frame".into(), json!(cur as u32));
                m.insert("channel".into(), json!(ch.id()));
                m.insert("value".into(), json!(def));
                if !has_key {
                    m.insert("interp".into(), camera_interp_json(default_tangent));
                }
                res.actions.push(("animation.camera.setChannelKey", Value::Object(m)));
            } else {
                res.actions.push((
                    "animation.camera.setStaticPose",
                    json!({ "cameraId": cam.id.0, ch.id(): def }),
                ));
            }
            ui.close();
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn paint_pose_channel_field(
    ui: &mut egui::Ui,
    t: &Tokens,
    scope_id: egui::Id,
    cam: &CameraTrack,
    cur: usize,
    spec: PoseChannelSpec,
    default_tangent: CameraInterp,
    res: &mut CameraMenuResult,
) -> (f32, DragAction<f32>, bool) {
    let key_state = camera_channel_key_state(cam, spec.ch, cur);
    if lock_icon_button(ui, t, spec.lock_label, spec.locked) {
        res.actions.push(("animation.camera.setLocks", json!({ "cameraId": cam.id.0, spec.lock_field: !spec.locked })));
    }
    ui.label(RichText::new(spec.label).color(t.text_dim));
    let draft_id = egui::Id::unique(("cam-pose-dv", scope_id, cam.id.0, cur, spec.salt));
    let style = channel_field_style(t, key_state);
    let mut w_resp: Option<egui::Response> = None;
    let (val, action) = drag_value_step(
        ui,
        draft_id,
        spec.stored,
        !spec.locked && !cam.locked,
        |a, b| (a - b).abs() > 1e-4,
        |ui, v| {
            ui.scope(|ui| {
                let w = &mut ui.visuals_mut().widgets;
                w.inactive.bg_fill = style.0;
                w.inactive.weak_bg_fill = style.0;
                w.inactive.bg_stroke = style.1;
                w.hovered.bg_fill = style.0;
                w.hovered.weak_bg_fill = style.0;
                w.hovered.bg_stroke = style.1;
                w.active.bg_stroke = style.1;
                let r = ui.add(egui::DragValue::new(v).speed(spec.speed).range(spec.range).suffix(spec.suffix));
                w_resp = Some(r.clone());
                r
            })
            .inner
        },
    );
    if let Some(resp) = &w_resp {
        paint_camera_channel_context_menu(resp, cam, spec.ch, cur, val, spec.locked, default_tangent, res);
    }
    let d_clicked = crate::panels::layer_motion_panel::paint_key_diamond_button(
        ui,
        t,
        key_state,
        16.0,
        !spec.locked && !cam.locked,
        format!("Key {}", spec.ch.label()),
        pose_channel_diamond_tooltip(spec.ch, key_state, cur),
    )
    .clicked();
    (val, action, d_clicked)
}

fn paint_pose_interp_row(ui: &mut egui::Ui, t: &Tokens, cam: &CameraTrack, cur: usize, existing: Option<&photocraft_doc::CameraKey>, res: &mut CameraMenuResult) {
    let uniform = uniform_key_interp(existing);
    let has_key = existing.is_some();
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
            (CameraInterp::Auto, "Auto"),
            (CameraInterp::Hold, "Hold"),
            (CameraInterp::Linear, "Linear"),
            (CameraInterp::EaseIn, "Ease In"),
            (CameraInterp::EaseOut, "Ease Out"),
            (CameraInterp::EaseInOut, "Ease In/Out"),
        ] {
            if ui.selectable_label(has_key && uniform == Some(val), label).clicked() {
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
    default_tangent: CameraInterp,
    res: &mut CameraMenuResult,
) {
    ui.horizontal_wrapped(|ui| {
        if ui.button(tl!("Key All")).clicked() {
            res.stop = true;
            res.discard_free_preview = true;
            let mut m = serde_json::Map::new();
            m.insert("cameraId".into(), json!(cam.id.0));
            m.insert("frame".into(), json!(cur));
            m.insert("x".into(), json!(pose.x));
            m.insert("y".into(), json!(pose.y));
            m.insert("zoom".into(), json!(pose.zoom));
            m.insert("rotation".into(), json!(pose.rotation));
            if !has_existing {
                m.insert("interp".into(), camera_interp_json(default_tangent));
            }
            res.actions.push(("animation.camera.setKey", Value::Object(m)));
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
    default_tangent: CameraInterp,
    stored_pose: CameraPose,
    next_pose: CameraPose,
    actions: [DragAction<f32>; 4],
    diamond_clicks: [bool; 4],
    res: &mut CameraMenuResult,
) {
    use photocraft_doc::CameraTransformChannelId as Ch;
    let channels = [Ch::X, Ch::Y, Ch::Zoom, Ch::Rotation];
    let vals = [next_pose.x, next_pose.y, next_pose.zoom, next_pose.rotation];

    // Handle per-channel diamond clicks first.
    let mut handled_diamond = false;
    for idx in 0..4 {
        if !diamond_clicks[idx] {
            continue;
        }
        handled_diamond = true;
        let ch = channels[idx];
        let kstate = camera_channel_key_state(cam, ch, cur);
        res.stop = true;
        res.discard_free_preview = true;
        if kstate == ChannelKeyState::Keyed {
            res.actions.push((
                "animation.camera.deleteChannelKeys",
                json!({ "cameraId": cam.id.0, "items": [{ "channel": ch.id(), "frames": [cur as u32] }] }),
            ));
        } else {
            res.actions.push((
                "animation.camera.setChannelKey",
                json!({
                    "cameraId": cam.id.0,
                    "frame": cur as u32,
                    "channel": ch.id(),
                    "value": vals[idx],
                    "interp": camera_interp_json(default_tangent),
                }),
            ));
        }
    }
    if handled_diamond {
        ctx.data_mut(|d| d.remove::<PoseDraftAnchor>(anchor_id));
        return;
    }

    let any_committed = actions.iter().any(|a| matches!(a, DragAction::Committed(_)));
    let any_drafting = actions.iter().any(|a| matches!(a, DragAction::Drafting(_)));
    let any_cancelled = actions.iter().any(|a| matches!(a, DragAction::Cancelled));

    if any_committed {
        ctx.data_mut(|d| d.remove::<PoseDraftAnchor>(anchor_id));
        let mut need_preview = false;
        for idx in 0..4 {
            let DragAction::Committed(v) = actions[idx] else { continue };
            let ch = channels[idx];
            let kstate = camera_channel_key_state(cam, ch, cur);
            if auto_key || kstate == ChannelKeyState::Keyed {
                res.stop = true;
                res.discard_free_preview = true;
                let mut m = serde_json::Map::new();
                m.insert("cameraId".into(), json!(cam.id.0));
                m.insert("frame".into(), json!(cur as u32));
                m.insert("channel".into(), json!(ch.id()));
                m.insert("value".into(), json!(v));
                if kstate != ChannelKeyState::Keyed {
                    m.insert("interp".into(), camera_interp_json(default_tangent));
                }
                res.actions.push(("animation.camera.setChannelKey", Value::Object(m)));
            } else if kstate == ChannelKeyState::Static {
                res.stop = true;
                res.discard_free_preview = true;
                res.actions.push(("animation.camera.setStaticPose", json!({ "cameraId": cam.id.0, ch.id(): v })));
            } else {
                need_preview = true;
            }
        }
        if need_preview {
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
        ch: photocraft_doc::CameraTransformChannelId::X,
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
        ch: photocraft_doc::CameraTransformChannelId::Y,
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
        ch: photocraft_doc::CameraTransformChannelId::Zoom,
        salt: "zoom",
        lock_field: "lockZoom",
        lock_label: tl!("Lock Zoom"),
        label: "Zoom",
        locked: locks.zoom,
        stored: stored_pose.zoom,
        speed: 0.02,
        range: MIN_CAMERA_ZOOM..=MAX_CAMERA_ZOOM,
        suffix: "x",
    };
    let r_spec = PoseChannelSpec {
        ch: photocraft_doc::CameraTransformChannelId::Rotation,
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

    let def_t = state.default_tangent;
    let ((x, ax, dx), (y, ay, dy), (zoom, az, dz), (rot, ar, dr)) = if narrow {
        let rx = ui.horizontal(|ui| paint_pose_channel_field(ui, t, scope_id, cam, cur, x_spec, def_t, res)).inner;
        let ry = ui.horizontal(|ui| paint_pose_channel_field(ui, t, scope_id, cam, cur, y_spec, def_t, res)).inner;
        let rz = ui.horizontal(|ui| paint_pose_channel_field(ui, t, scope_id, cam, cur, z_spec, def_t, res)).inner;
        let rr = ui.horizontal(|ui| paint_pose_channel_field(ui, t, scope_id, cam, cur, r_spec, def_t, res)).inner;
        (rx, ry, rz, rr)
    } else {
        let (rx, ry) = ui
            .horizontal(|ui| {
                let rx = paint_pose_channel_field(ui, t, scope_id, cam, cur, x_spec, def_t, res);
                let ry = paint_pose_channel_field(ui, t, scope_id, cam, cur, y_spec, def_t, res);
                (rx, ry)
            })
            .inner;
        let (rz, rr) = ui
            .horizontal(|ui| {
                let rz = paint_pose_channel_field(ui, t, scope_id, cam, cur, z_spec, def_t, res);
                let rr = paint_pose_channel_field(ui, t, scope_id, cam, cur, r_spec, def_t, res);
                (rz, rr)
            })
            .inner;
        (rx, ry, rz, rr)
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
        def_t,
        stored_pose,
        next_pose,
        [ax, ay, az, ar],
        [dx, dy, dz, dr],
        res,
    );

    camera_reset_buttons(ui, cam, cur, current_pose, locks, state, res);
    paint_pose_framing_tools(ui, cam, cur, current_pose, state, res);
    paint_outside_canvas_warning(ui, t, cam, cur, current_pose, state, res);

    let existing = cam.synthesized_key_at(cur as u32);
    paint_pose_interp_row(ui, t, cam, cur, existing.as_ref(), res);
    paint_pose_key_buttons(ui, cam, cur, current_pose, existing.is_some(), def_t, res);
    paint_camera_range_ops(ui, t, cam, current_pose, state, res);
}

fn paint_pose_framing_tools(
    ui: &mut egui::Ui,
    cam: &CameraTrack,
    cur: usize,
    current_pose: CameraPose,
    state: &CameraDropdownState<'_>,
    res: &mut CameraMenuResult,
) {
    let layer_bounds = state.active_layer.and_then(|(_, _, r)| r);
    let can_paste = state.pose_clipboard.is_some() && !cam.locked;
    let can_frame = layer_bounds.is_some() && state.doc.is_some() && !cam.locked;
    ui.horizontal_wrapped(|ui| {
        if ui.small_button("Copy Pose").on_hover_text("Copy current camera pose").clicked() {
            res.copy_pose = Some(current_pose);
        }
        if ui
            .add_enabled(can_paste, egui::Button::new("Paste Pose").small())
            .on_hover_text("Paste copied pose to unlocked channels")
            .clicked()
            && let Some(cb) = state.pose_clipboard
        {
            let next = CameraPose {
                x: if state.locks.x { current_pose.x } else { cb.x },
                y: if state.locks.y { current_pose.y } else { cb.y },
                zoom: if state.locks.zoom { current_pose.zoom } else { cb.zoom },
                rotation: if state.locks.rotation { current_pose.rotation } else { cb.rotation },
            };
            push_pose_update(cam, cur, state.tl.fps, state.camera_auto_key, state.default_tangent, next, res);
        }
        if ui
            .add_enabled(can_frame, egui::Button::new("Frame Layer").small())
            .on_hover_text("Frame active layer content with 12% padding")
            .clicked()
            && let (Some(doc), Some(r)) = (state.doc, layer_bounds)
            && let Some(framed) = pose_to_frame_doc_rect(
                doc.size,
                cam.aspect_preset,
                [f64::from(r.x0), f64::from(r.y0), f64::from(r.x1), f64::from(r.y1)],
                1.12,
                current_pose,
                state.locks,
            )
        {
            push_pose_update(cam, cur, state.tl.fps, state.camera_auto_key, state.default_tangent, framed, res);
        }
        let dtf_resp = ui
            .add_enabled_ui(!cam.locked, |ui| ui.selectable_label(state.drag_to_frame, "Drag-to-Frame"))
            .inner
            .on_hover_text("Draw a box directly on canvas to frame the camera");
        if dtf_resp.clicked() && !cam.locked {
            res.set_drag_to_frame = Some(!state.drag_to_frame);
        }
        let can_follow = state.active_layer.is_some() && !cam.locked;
        if ui
            .add_enabled(can_follow, egui::Button::new("Auto-Follow Layer").small())
            .on_hover_text("Automatically track the active layer across the active frame range")
            .clicked()
            && let Some((layer_id, _, _)) = state.active_layer
        {
            let max_f = state.tl.duration.saturating_sub(1);
            let (sf, ef) = state
                .selected_frame_range
                .or_else(|| {
                    let ws = state.tl.work_start.min(max_f);
                    let we = state.tl.work_end.min(state.tl.duration);
                    (we > ws.saturating_add(1)).then_some((ws, we.saturating_sub(1)))
                })
                .unwrap_or((0, max_f));
            res.stop = true;
            res.discard_free_preview = true;
            res.actions.push((
                "animation.camera.followLayer",
                json!({
                    "cameraId": cam.id.0,
                    "layer": layer_id,
                    "startFrame": sf,
                    "endFrame": ef,
                    "step": state.tl.step.clamp(1, photocraft_doc::video::MAX_STEP),
                    "smoothing": 0.45,
                    "padding": 1.20,
                    "trackZoom": false,
                    "replaceRange": true,
                }),
            ));
        }
    });
}

fn paint_outside_canvas_warning(
    ui: &mut egui::Ui,
    t: &Tokens,
    cam: &CameraTrack,
    cur: usize,
    current_pose: CameraPose,
    state: &CameraDropdownState<'_>,
    res: &mut CameraMenuResult,
) {
    let Some(doc) = state.doc else { return };
    if !pose_outside_canvas(current_pose, doc.size, cam.aspect_preset) {
        return;
    }
    egui::Frame::NONE
        .fill(t.warning.gamma_multiply(0.16))
        .stroke(Stroke::new(1.0, t.warning))
        .corner_radius(CornerRadius::from(3.0))
        .inner_margin(egui::Margin::symmetric(6, 2))
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Outside Canvas").small().strong().color(t.warning));
                if ui
                    .add_enabled(!cam.locked, egui::Button::new("Keep Inside").small())
                    .on_hover_text("Clamp zoom and pan so all camera corners stay inside the canvas")
                    .clicked()
                {
                    let clamped = clamp_pose_inside_canvas(current_pose, doc.size, cam.aspect_preset, state.locks);
                    push_pose_update(cam, cur, state.tl.fps, state.camera_auto_key, state.default_tangent, clamped, res);
                }
            });
        });
}

fn paint_camera_range_ops(
    ui: &mut egui::Ui,
    t: &Tokens,
    cam: &CameraTrack,
    current_pose: CameraPose,
    state: &CameraDropdownState<'_>,
    res: &mut CameraMenuResult,
) {
    let target_range = state.selected_frame_range.or_else(|| {
        let ws = state.tl.work_start.min(state.tl.duration.saturating_sub(1));
        let we = state.tl.work_end.min(state.tl.duration);
        (we > ws.saturating_add(1)).then_some((ws, we.saturating_sub(1)))
    });
    let Some((sf, ef)) = target_range else { return };
    let range_frames: Vec<u32> = cam.all_transform_key_frames().into_iter().filter(|f| (sf as u32..=ef as u32).contains(f)).collect();
    let unlocked = !cam.locked;
    let has_two = unlocked && range_frames.len() >= 2 && ef > sf;

    ui.add_space(2.0);
    ui.label(RichText::new(format!("Range F{}..F{}", sf + 1, ef + 1)).small().color(t.text_dim));
    ui.horizontal_wrapped(|ui| {
        if ui
            .add_enabled(unlocked, egui::Button::new("Hold Range").small())
            .on_hover_text("Hold current camera pose across range in one Undo step")
            .clicked()
        {
            res.stop = true;
            res.discard_free_preview = true;
            res.actions.push((
                "animation.camera.holdPose",
                json!({
                    "cameraId": cam.id.0,
                    "startFrame": sf,
                    "endFrame": ef,
                    "x": current_pose.x,
                    "y": current_pose.y,
                    "zoom": current_pose.zoom,
                    "rotation": current_pose.rotation,
                    "clearInterior": true,
                }),
            ));
        }
        if ui
            .add_enabled(unlocked && !range_frames.is_empty(), egui::Button::new("Clear Range").small())
            .on_hover_text("Delete all camera keyframes inside range")
            .clicked()
        {
            res.stop = true;
            res.actions.push(("animation.camera.deleteKeys", json!({ "cameraId": cam.id.0, "frames": range_frames })));
        }
        if ui
            .add_enabled(has_two, egui::Button::new("Reverse").small())
            .on_hover_text("Reverse camera keyframes inside range")
            .clicked()
        {
            res.stop = true;
            res.actions.push(("animation.camera.reverseKeys", json!({ "cameraId": cam.id.0, "startFrame": sf, "endFrame": ef })));
        }
    });
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new("Stretch").small().color(t.text_dim));
        let mut factor = state.stretch_factor.clamp(0.1, 10.0);
        if ui
            .add_enabled(unlocked, egui::DragValue::new(&mut factor).speed(0.05).range(0.1..=10.0).suffix("x"))
            .changed()
        {
            res.set_stretch_factor = Some(factor);
        }
        if ui
            .add_enabled(has_two, egui::Button::new("Apply").small())
            .on_hover_text("Time-stretch camera keyframes inside range")
            .clicked()
        {
            res.stop = true;
            res.actions.push((
                "animation.camera.stretchKeys",
                json!({ "cameraId": cam.id.0, "startFrame": sf, "endFrame": ef, "factor": factor }),
            ));
        }
    });
}

fn camera_aspect_controls(ui: &mut egui::Ui, t: &Tokens, doc: Option<&Document>, cam: &CameraTrack, res: &mut CameraMenuResult) {
    ui.label(RichText::new(tl!("Aspect Ratio")).small().color(t.text_dim));
    let presets = [
        (CameraAspectPreset::MatchCanvas, "matchCanvas", tl!("Doc Native")),
        (CameraAspectPreset::Widescreen16x9, "16:9", "16:9"),
        (CameraAspectPreset::Vertical9x16, "9:16", "9:16"),
        (CameraAspectPreset::Square1x1, "1:1", "1:1"),
        (CameraAspectPreset::Classic4x3, "4:3", "4:3"),
        (CameraAspectPreset::Cinema239, "2.39:1", "2.39:1"),
    ];
    let is_custom = matches!(cam.aspect_preset, CameraAspectPreset::Custom { .. });
    ui.horizontal_wrapped(|ui| {
        for (preset, key, label) in presets {
            if ui.selectable_label(cam.aspect_preset == preset, label).clicked() {
                res.actions.push(("animation.camera.setSettings", json!({ "cameraId": cam.id.0, "aspectPreset": key })));
            }
        }
        if ui.selectable_label(is_custom, "Custom").clicked() && !is_custom {
            let (w, h) = doc.map_or((1920, 1080), |d| (d.size.width.clamp(16, 32_768), d.size.height.clamp(16, 32_768)));
            res.actions.push((
                "animation.camera.setSettings",
                json!({ "cameraId": cam.id.0, "aspectPreset": { "width": w, "height": h } }),
            ));
        }
    });
    if let CameraAspectPreset::Custom { width, height } = cam.aspect_preset {
        let scope_id = ui.scope_id();
        let (a_w, a_h) = ui
            .horizontal_wrapped(|ui| {
                ui.label(RichText::new("W").small().color(t.text_dim));
                let a_w = drag_value_step(
                    ui,
                    egui::Id::unique(("cam-aspect-w", scope_id, cam.id.0)),
                    width.clamp(16, 32_768),
                    true,
                    |a, b| a != b,
                    |ui, v| ui.add(egui::DragValue::new(v).speed(1.0).range(16..=32_768)),
                )
                .1;
                ui.label(RichText::new("H").small().color(t.text_dim));
                let a_h = drag_value_step(
                    ui,
                    egui::Id::unique(("cam-aspect-h", scope_id, cam.id.0)),
                    height.clamp(16, 32_768),
                    true,
                    |a, b| a != b,
                    |ui, v| ui.add(egui::DragValue::new(v).speed(1.0).range(16..=32_768)),
                )
                .1;
                (a_w, a_h)
            })
            .inner;
        let mut next_w = width;
        let mut next_h = height;
        let mut commit = false;
        if let DragAction::Committed(w) = a_w {
            next_w = w.clamp(16, 32_768);
            commit = true;
        }
        if let DragAction::Committed(h) = a_h {
            next_h = h.clamp(16, 32_768);
            commit = true;
        }
        if commit {
            res.actions.push((
                "animation.camera.setSettings",
                json!({ "cameraId": cam.id.0, "aspectPreset": { "width": next_w, "height": next_h } }),
            ));
        }
    }
}

fn paint_camera_cuts_section(ui: &mut egui::Ui, t: &Tokens, doc: Option<&Document>, res: &mut CameraMenuResult) {
    let rig = doc.and_then(|d| d.cameras.as_ref());
    let cuts = rig.map(|r| r.cuts.cuts.as_slice()).unwrap_or(&[]);
    egui::CollapsingHeader::new(format!("Camera Cuts ({})", cuts.len()))
        .id_salt(egui::Id::unique(("cam-cuts-collapse", ui.scope_id())))
        .show(ui, |ui| {
            if cuts.is_empty() {
                ui.weak("No cuts yet. Use Cut Here to insert one.");
                return;
            }
            for cut in cuts {
                let cam_name = rig.and_then(|r| r.camera(cut.camera_id)).map_or("Camera", |c| c.name.as_str());
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .small_button(format!("F{} -> {cam_name}", cut.frame + 1))
                        .on_hover_text("Jump playhead to cut and select its camera")
                        .clicked()
                    {
                        res.stop = true;
                        res.scrubbed_frame = Some(cut.frame as usize);
                        res.actions.push(("timeline.setFrame", json!({ "frame": cut.frame })));
                        res.actions.push(("animation.camera.select", json!({ "cameraId": cut.camera_id.0 })));
                    }
                    let tip = format!("Remove cut at F{}", cut.frame + 1);
                    if crate::icons::button(ui, "trash", 16.0, false, &tip).clicked() {
                        res.stop = true;
                        res.actions.push(("animation.camera.cut.remove", json!({ "frame": cut.frame })));
                    }
                });
            }
            ui.add_space(2.0);
            if ui
                .add(egui::Button::new(RichText::new("Clear All").small().color(t.warning)).small())
                .on_hover_text("Remove all camera cuts")
                .clicked()
            {
                res.stop = true;
                res.actions.push(("animation.camera.cut.clear", json!({})));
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

fn paint_handheld_rot_field(ui: &mut egui::Ui, t: &Tokens, scope_id: egui::Id, cam_id: u64, enabled: bool, stored: f32) -> DragAction<f32> {
    ui.label(RichText::new("Rot").small().color(t.text_dim));
    let id = egui::Id::unique(("cam-hh-rot", scope_id, cam_id));
    drag_value_step(ui, id, stored, enabled, |a, b| (a - b).abs() > 1e-4, |ui, v| {
        ui.add(egui::DragValue::new(v).speed(0.1).range(0.0..=90.0).suffix(" deg"))
    })
    .1
}

fn paint_handheld_smooth_field(ui: &mut egui::Ui, t: &Tokens, scope_id: egui::Id, cam_id: u64, enabled: bool, stored: f32) -> DragAction<f32> {
    ui.label(RichText::new("Smooth").small().color(t.text_dim));
    let id = egui::Id::unique(("cam-hh-smooth", scope_id, cam_id));
    drag_value_step(ui, id, stored, enabled, |a, b| (a - b).abs() > 1e-4, |ui, v| {
        ui.add(egui::DragValue::new(v).speed(0.02).range(0.0..=1.0))
    })
    .1
}

fn handheld_preset_key(p: HandheldPreset) -> &'static str {
    match p {
        HandheldPreset::Subtle => "subtle",
        HandheldPreset::Documentary => "medium",
        HandheldPreset::Action => "strong",
        HandheldPreset::Custom => "custom",
    }
}

struct HandheldFieldActions {
    x_amp: DragAction<f32>,
    toggle_link: bool,
    y_amp: DragAction<f32>,
    freq: DragAction<f32>,
    rot: DragAction<f32>,
    smooth: DragAction<f32>,
    seed: DragAction<u64>,
}

fn paint_handheld_link_button(ui: &mut egui::Ui, enabled: bool, link_xy: bool) -> bool {
    ui.add_enabled_ui(enabled, |ui| {
        crate::icons::button_with_icon_size(
            ui,
            if link_xy { "link" } else { "unlink" },
            18.0,
            11.0,
            enabled && link_xy,
            tl!("Link Handheld X and Y Amplitude"),
        )
    })
    .inner
    .clicked()
}

struct HandheldKeyableUi<'a> {
    cam: &'a CameraTrack,
    fx_ctx: FxUiCtx,
    link_xy: bool,
}

#[allow(clippy::too_many_arguments)]
fn apply_handheld_keyable_axis(
    ui: &mut egui::Ui,
    t: &Tokens,
    scope_id: egui::Id,
    hk: &HandheldKeyableUi<'_>,
    ch: photocraft_doc::CameraFxChannelId,
    label: &str,
    stored: f32,
    enabled: bool,
    res: &mut CameraMenuResult,
) -> DragAction<f32> {
    use crate::panels::layer_motion_panel::ChannelKeyState;
    let cam = hk.cam;
    let fx_ctx = hk.fx_ctx;
    let kstate = camera_fx_key_state(cam, ch, fx_ctx.cur as u32);
    let (bg, stroke) = crate::panels::layer_motion_panel::channel_field_style(t, kstate);
    let cur_val = fx_ctx.override_val(cam.id.0, ch, stored);
    ui.label(RichText::new(label).small().color(t.text_dim));
    let id = egui::Id::unique(("cam-hh-amp", scope_id, cam.id.0, ch.id()));
    let mut w_resp: Option<egui::Response> = None;
    let (_, action) = ui
        .scope(|ui| {
            ui.visuals_mut().widgets.inactive.weak_bg_fill = bg;
            ui.visuals_mut().widgets.inactive.bg_fill = bg;
            ui.visuals_mut().widgets.inactive.bg_stroke = stroke;
            drag_value_step(ui, id, cur_val, enabled, |a, b| (a - b).abs() > 1e-4, |ui, v| {
                let r = ui.add(egui::DragValue::new(v).speed(0.5).range(0.0..=2_000.0).suffix(" px"));
                w_resp = Some(r.clone());
                r
            })
        })
        .inner;
    let d_clicked = crate::panels::layer_motion_panel::paint_key_diamond_button(
        ui,
        t,
        kstate,
        16.0,
        enabled && !cam.locked,
        format!("Key {}", ch.label()),
        fx_diamond_tooltip(ch, kstate, fx_ctx.cur),
    )
    .clicked();
    let field_key = if ch == photocraft_doc::CameraFxChannelId::HandheldXAmp { "xAmp" } else { "yAmp" };
    let mspec = build_fx_menu_spec(
        cam,
        ch,
        fx_ctx.cur,
        cur_val,
        ch.bounds().0,
        fx_ctx.default_tangent,
        Some(("animation.camera.shake.setHandheld", json!({ "cameraId": cam.id.0, field_key: ch.bounds().0 }))),
    );
    let mut mact = FxChannelMenuActions::default();
    if let Some(resp) = &w_resp {
        paint_camera_fx_context_menu(resp, &mspec, &mut mact);
    }
    res.actions.extend(mact.cmds);
    if let Some(g) = mact.open_graph {
        res.open_camera_fx_graph = Some(g);
    }
    if d_clicked {
        res.set_camera_fx_preview = Some(None);
        if let DragAction::Committed(v) = action {
            let mut m = serde_json::Map::new();
            m.insert("cameraId".into(), json!(cam.id.0));
            m.insert("frame".into(), json!(fx_ctx.cur));
            m.insert("channel".into(), json!(ch.id()));
            m.insert("value".into(), json!(v));
            if kstate != ChannelKeyState::Keyed {
                m.insert("interp".into(), camera_interp_json(fx_ctx.default_tangent));
            }
            res.actions.push(("animation.camera.fx.setKey", Value::Object(m)));
            return DragAction::Idle;
        }
        if kstate == ChannelKeyState::Keyed {
            res.actions.push((
                "animation.camera.fx.deleteKey",
                json!({ "cameraId": cam.id.0, "frame": fx_ctx.cur, "channel": ch.id() }),
            ));
        } else {
            res.actions.push((
                "animation.camera.fx.setKey",
                json!({
                    "cameraId": cam.id.0,
                    "frame": fx_ctx.cur,
                    "channel": ch.id(),
                    "value": cur_val,
                    "interp": camera_interp_json(fx_ctx.default_tangent),
                }),
            ));
        }
        return DragAction::Idle;
    }
    action
}

fn paint_handheld_fields(
    ui: &mut egui::Ui,
    t: &Tokens,
    scope_id: egui::Id,
    hk: &HandheldKeyableUi<'_>,
    hh: &photocraft_doc::HandheldShake,
    res: &mut CameraMenuResult,
) -> HandheldFieldActions {
    let cam_id = hk.cam.id.0;
    let link_xy = hk.link_xy;
    let xch = photocraft_doc::CameraFxChannelId::HandheldXAmp;
    let ych = photocraft_doc::CameraFxChannelId::HandheldYAmp;
    if ui.available_width() < 260.0 {
        let (x_amp, toggle_link) = ui
            .horizontal(|ui| {
                let x = apply_handheld_keyable_axis(ui, t, scope_id, hk, xch, "X Amp", hh.x_amp, hh.enabled, res);
                let link = paint_handheld_link_button(ui, hh.enabled, link_xy);
                (x, link)
            })
            .inner;
        let y_amp = ui.horizontal(|ui| apply_handheld_keyable_axis(ui, t, scope_id, hk, ych, "Y Amp", hh.y_amp, hh.enabled, res)).inner;
        let freq = ui.horizontal(|ui| paint_handheld_freq_field(ui, t, scope_id, cam_id, hh.enabled, hh.freq)).inner;
        let rot = ui.horizontal(|ui| paint_handheld_rot_field(ui, t, scope_id, cam_id, hh.enabled, hh.rot_amp)).inner;
        let smooth = ui.horizontal(|ui| paint_handheld_smooth_field(ui, t, scope_id, cam_id, hh.enabled, hh.smoothing)).inner;
        let seed = ui.horizontal(|ui| paint_handheld_seed_field(ui, t, scope_id, cam_id, hh.enabled, hh.seed)).inner;
        return HandheldFieldActions { x_amp, toggle_link, y_amp, freq, rot, smooth, seed };
    }
    ui.horizontal_wrapped(|ui| HandheldFieldActions {
        x_amp: apply_handheld_keyable_axis(ui, t, scope_id, hk, xch, "X Amp", hh.x_amp, hh.enabled, res),
        toggle_link: paint_handheld_link_button(ui, hh.enabled, link_xy),
        y_amp: apply_handheld_keyable_axis(ui, t, scope_id, hk, ych, "Y Amp", hh.y_amp, hh.enabled, res),
        freq: paint_handheld_freq_field(ui, t, scope_id, cam_id, hh.enabled, hh.freq),
        rot: paint_handheld_rot_field(ui, t, scope_id, cam_id, hh.enabled, hh.rot_amp),
        smooth: paint_handheld_smooth_field(ui, t, scope_id, cam_id, hh.enabled, hh.smoothing),
        seed: paint_handheld_seed_field(ui, t, scope_id, cam_id, hh.enabled, hh.seed),
    })
    .inner
}

/// Links Handheld X/Y amplitudes while preserving the baseline ratio, mirroring when a baseline
/// is near zero, and clamping both axes to the valid `0..=2_000 px` range.
pub(crate) fn apply_handheld_xy_link(base_x: f32, base_y: f32, new_x: f32, new_y: f32, linked: bool) -> (f32, f32) {
    const MAX_AMP: f32 = 2_000.0;
    let clamp_amp = |v: f32| if v.is_finite() { v.clamp(0.0, MAX_AMP) } else { 0.0 };
    let base_x = clamp_amp(base_x);
    let base_y = clamp_amp(base_y);
    let new_x = clamp_amp(new_x);
    let new_y = clamp_amp(new_y);
    if !linked {
        return (new_x, new_y);
    }
    let x_delta = (new_x - base_x).abs();
    let y_delta = (new_y - base_y).abs();
    let (x, y) = if x_delta >= y_delta {
        let linked_y = if base_x > 1e-4 { new_x * base_y / base_x } else { new_x };
        (new_x, linked_y)
    } else {
        let linked_x = if base_y > 1e-4 { new_y * base_x / base_y } else { new_y };
        (linked_x, new_y)
    };
    (clamp_amp(x), clamp_amp(y))
}

fn commit_handheld_axis_value(
    cam: &CameraTrack,
    fx_ctx: FxUiCtx,
    ch: photocraft_doc::CameraFxChannelId,
    val: f32,
    draft_static: &mut photocraft_doc::HandheldShake,
    res: &mut CameraMenuResult,
    wrote_resting_preview: &mut bool,
) -> bool {
    use crate::panels::layer_motion_panel::ChannelKeyState;
    let st = camera_fx_key_state(cam, ch, fx_ctx.cur as u32);
    let v = val.clamp(0.0, 2_000.0);
    if st == ChannelKeyState::Static {
        if ch == photocraft_doc::CameraFxChannelId::HandheldXAmp {
            draft_static.x_amp = v;
        } else {
            draft_static.y_amp = v;
        }
        draft_static.preset = HandheldPreset::Custom;
        return true;
    }
    if fx_ctx.auto_key || st == ChannelKeyState::Keyed {
        if !*wrote_resting_preview {
            res.set_camera_fx_preview = Some(None);
        }
        let mut m = serde_json::Map::new();
        m.insert("cameraId".into(), json!(cam.id.0));
        m.insert("frame".into(), json!(fx_ctx.cur));
        m.insert("channel".into(), json!(ch.id()));
        m.insert("value".into(), json!(v));
        if st != ChannelKeyState::Keyed {
            m.insert("interp".into(), camera_interp_json(fx_ctx.default_tangent));
        }
        res.actions.push(("animation.camera.fx.setKey", Value::Object(m)));
    } else {
        *wrote_resting_preview = true;
        res.set_camera_fx_preview = Some(Some(crate::canvas::camera_overlay::CameraFxLivePreview {
            camera_id: cam.id.0,
            frame: fx_ctx.cur,
            channel: ch,
            value: v,
            dragging: false,
        }));
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn apply_handheld_xy_actions(
    cam: &CameraTrack,
    fx_ctx: FxUiCtx,
    eval_hh: &photocraft_doc::HandheldShake,
    draft_static: &mut photocraft_doc::HandheldShake,
    act_x: DragAction<f32>,
    act_y: DragAction<f32>,
    link_xy: bool,
    res: &mut CameraMenuResult,
) -> bool {
    use crate::panels::layer_motion_panel::ChannelKeyState;
    let xch = photocraft_doc::CameraFxChannelId::HandheldXAmp;
    let ych = photocraft_doc::CameraFxChannelId::HandheldYAmp;
    let base_x = fx_ctx.override_val(cam.id.0, xch, eval_hh.x_amp);
    let base_y = fx_ctx.override_val(cam.id.0, ych, eval_hh.y_amp);
    let x_st = camera_fx_key_state(cam, xch, fx_ctx.cur as u32);
    let y_st = camera_fx_key_state(cam, ych, fx_ctx.cur as u32);

    if matches!(act_x, DragAction::Cancelled) || matches!(act_y, DragAction::Cancelled) {
        if x_st != ChannelKeyState::Static || y_st != ChannelKeyState::Static {
            res.set_camera_fx_preview = Some(None);
        }
        return false;
    }

    let x_commit = match act_x { DragAction::Committed(v) => Some(v), _ => None };
    let y_commit = match act_y { DragAction::Committed(v) => Some(v), _ => None };
    if x_commit.is_some() || y_commit.is_some() {
        let (nx, ny) = apply_handheld_xy_link(
            base_x,
            base_y,
            x_commit.unwrap_or(base_x),
            y_commit.unwrap_or(base_y),
            link_xy,
        );
        let mut wrote_resting = false;
        let mut dirty = false;
        if x_commit.is_some() || (y_commit.is_some() && link_xy) {
            dirty |= commit_handheld_axis_value(cam, fx_ctx, xch, nx, draft_static, res, &mut wrote_resting);
        }
        if y_commit.is_some() || (x_commit.is_some() && link_xy) {
            dirty |= commit_handheld_axis_value(cam, fx_ctx, ych, ny, draft_static, res, &mut wrote_resting);
        }
        return dirty;
    }

    let x_draft = match act_x { DragAction::Drafting(v) => Some(v), _ => None };
    let y_draft = match act_y { DragAction::Drafting(v) => Some(v), _ => None };
    if x_draft.is_some() || y_draft.is_some() {
        let (nx, ny) = apply_handheld_xy_link(
            base_x,
            base_y,
            x_draft.unwrap_or(base_x),
            y_draft.unwrap_or(base_y),
            link_xy,
        );
        let preview = if (x_draft.is_some() || (link_xy && y_draft.is_some())) && x_st != ChannelKeyState::Static {
            Some((xch, nx))
        } else if (y_draft.is_some() || (link_xy && x_draft.is_some())) && y_st != ChannelKeyState::Static {
            Some((ych, ny))
        } else {
            None
        };
        if let Some((ch, value)) = preview {
            res.set_camera_fx_preview = Some(Some(crate::canvas::camera_overlay::CameraFxLivePreview {
                camera_id: cam.id.0,
                frame: fx_ctx.cur,
                channel: ch,
                value,
                dragging: true,
            }));
        }
    }
    false
}

fn apply_handheld_field_commits(hh: &mut photocraft_doc::HandheldShake, act: &HandheldFieldActions) -> bool {
    let mut commit = false;
    if let DragAction::Committed(freq) = act.freq {
        hh.freq = freq;
        hh.preset = HandheldPreset::Custom;
        commit = true;
    }
    if let DragAction::Committed(rot) = act.rot {
        hh.rot_amp = rot;
        hh.preset = HandheldPreset::Custom;
        commit = true;
    }
    if let DragAction::Committed(sm) = act.smooth {
        hh.smoothing = sm;
        hh.preset = HandheldPreset::Custom;
        commit = true;
    }
    if let DragAction::Committed(seed) = act.seed {
        hh.seed = seed;
        commit = true;
    }
    commit
}

fn camera_handheld_shake_controls(ui: &mut egui::Ui, t: &Tokens, cam: &CameraTrack, fx_ctx: FxUiCtx, res: &mut CameraMenuResult) {
    let mut static_hh = cam.handheld;
    let eval_hh = cam.eval_handheld_at_f64(fx_ctx.cur as f64);
    let link_id = egui::Id::unique(("cam-hh-link-xy", cam.id.0));
    let mut link_xy = ui.ctx().data(|d| d.get_temp::<bool>(link_id)).unwrap_or(false);
    let mut commit = ui.checkbox(&mut static_hh.enabled, tl!("Handheld Shake")).changed();
    ui.horizontal_wrapped(|ui| {
        for (preset, key, label) in [
            (HandheldPreset::Subtle, "subtle", "Subtle"),
            (HandheldPreset::Documentary, "medium", "Medium"),
            (HandheldPreset::Action, "strong", "Strong"),
            (HandheldPreset::Custom, "custom", "Custom"),
        ] {
            if ui.selectable_label(static_hh.enabled && static_hh.preset == preset, label).clicked() {
                res.actions.push(("animation.camera.shake.setHandheld", json!({ "cameraId": cam.id.0, "preset": key, "enabled": true })));
            }
        }
    });
    let mut display_hh = eval_hh;
    display_hh.enabled = static_hh.enabled;
    let scope_id = ui.scope_id();
    let hk = HandheldKeyableUi { cam, fx_ctx, link_xy };
    let act = paint_handheld_fields(ui, t, scope_id, &hk, &display_hh, res);
    if static_hh.enabled && act.toggle_link {
        link_xy = !link_xy;
        ui.ctx().data_mut(|d| d.insert_temp(link_id, link_xy));
    }
    commit |= apply_handheld_xy_actions(cam, fx_ctx, &eval_hh, &mut static_hh, act.x_amp, act.y_amp, link_xy, res);
    commit |= apply_handheld_field_commits(&mut static_hh, &act);
    if commit {
        res.actions.push((
            "animation.camera.shake.setHandheld",
            json!({
                "cameraId": cam.id.0,
                "enabled": static_hh.enabled,
                "preset": handheld_preset_key(static_hh.preset),
                "xAmp": static_hh.x_amp,
                "yAmp": static_hh.y_amp,
                "rotAmp": static_hh.rot_amp,
                "freq": static_hh.freq,
                "smoothing": static_hh.smoothing,
                "seed": static_hh.seed,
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
    let active = cam_opt.is_some_and(|c| c.enabled);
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

fn post_fx_rgb_button(ui: &mut egui::Ui, label: &str, rgb: &mut [f32; 3]) -> bool {
    let t = Tokens::get(ui.ctx());
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new(label).small().color(t.text_dim));
        let changed = ui.color_edit_button_rgb(rgb).changed();
        if changed {
            for ch in rgb.iter_mut() {
                *ch = if ch.is_finite() { ch.clamp(0.0, 1.0) } else { 0.0 };
            }
        }
        changed
    })
    .inner
}

fn post_fx_sub_toggle_payload(cam_id: u64, master_enabled: bool, section_key: &str, next_on: bool) -> Value {
    if next_on && !master_enabled {
        json!({ "cameraId": cam_id, "enabled": true, section_key: { "enabled": true } })
    } else {
        json!({ "cameraId": cam_id, section_key: { "enabled": next_on } })
    }
}

fn push_post_fx_live_or_commit<T: Copy>(
    cam_id: u64,
    eff_pf: CameraPostFx,
    action: DragAction<T>,
    apply_draft: impl FnOnce(&mut CameraPostFx, T),
    commit_payload: impl FnOnce(T) -> Value,
    res: &mut CameraMenuResult,
) {
    match action {
        DragAction::Idle => {}
        DragAction::Drafting(v) => {
            let mut draft = eff_pf;
            apply_draft(&mut draft, v);
            res.set_post_fx_preview = Some(Some(crate::canvas::camera_overlay::CameraPostFxLivePreview {
                camera_id: cam_id,
                post_fx: draft,
            }));
        }
        DragAction::Cancelled => {
            res.set_post_fx_preview = Some(None);
        }
        DragAction::Committed(v) => {
            res.set_post_fx_preview = Some(None);
            res.actions.push(("animation.camera.setPostFx", commit_payload(v)));
        }
    }
}

struct PostFxF32Spec {
    salt: &'static str,
    label: &'static str,
    stored: f32,
    speed: f64,
    range: std::ops::RangeInclusive<f32>,
    suffix: &'static str,
}

pub(crate) fn camera_fx_key_state(
    cam: &CameraTrack,
    ch: photocraft_doc::CameraFxChannelId,
    frame: u32,
) -> crate::panels::layer_motion_panel::ChannelKeyState {
    use crate::panels::layer_motion_panel::ChannelKeyState;
    match cam.fx_track(ch) {
        None => ChannelKeyState::Static,
        Some(tr) if tr.key_at(frame).is_some() => ChannelKeyState::Keyed,
        Some(_) => ChannelKeyState::InBetween,
    }
}

pub(crate) struct FxChannelMenuSpec {
    pub cam_id: u64,
    pub ch: photocraft_doc::CameraFxChannelId,
    pub frame: u32,
    pub cur_value: f32,
    pub has_track: bool,
    pub has_key: bool,
    pub cur_interp: Option<CameraInterp>,
    pub prev_key: Option<u32>,
    pub next_key: Option<u32>,
    pub locked: bool,
    pub default_tangent: CameraInterp,
    pub reset_static: Option<(&'static str, Value)>,
    pub default_value: f32,
}

#[derive(Default)]
pub(crate) struct FxChannelMenuActions {
    pub cmds: Vec<(&'static str, Value)>,
    pub open_graph: Option<(u64, photocraft_doc::CameraFxChannelId)>,
}

pub(crate) fn build_fx_menu_spec(
    cam: &CameraTrack,
    ch: photocraft_doc::CameraFxChannelId,
    frame: usize,
    cur_value: f32,
    default_value: f32,
    default_tangent: CameraInterp,
    reset_static: Option<(&'static str, Value)>,
) -> FxChannelMenuSpec {
    let f = frame as u32;
    let tr = cam.fx_track(ch);
    let key = tr.and_then(|t| t.key_at(f));
    FxChannelMenuSpec {
        cam_id: cam.id.0,
        ch,
        frame: f,
        cur_value,
        has_track: tr.is_some(),
        has_key: key.is_some(),
        cur_interp: key.map(|k| k.interp),
        prev_key: tr.and_then(|t| t.prev_key_frame(f)),
        next_key: tr.and_then(|t| t.next_key_frame(f)),
        locked: cam.locked,
        default_tangent,
        reset_static,
        default_value,
    }
}

pub(crate) fn paint_camera_fx_context_menu(
    resp: &egui::Response,
    spec: &FxChannelMenuSpec,
    out: &mut FxChannelMenuActions,
) {
    resp.context_menu(|ui| {
        ui.label(RichText::new(spec.ch.label()).small().strong());
        ui.separator();
        if ui.add_enabled(!spec.locked, egui::Button::new(tl!("Set Key"))).clicked() {
            let mut m = serde_json::Map::new();
            m.insert("cameraId".into(), json!(spec.cam_id));
            m.insert("frame".into(), json!(spec.frame));
            m.insert("channel".into(), json!(spec.ch.id()));
            m.insert("value".into(), json!(spec.cur_value));
            if !spec.has_key {
                m.insert("interp".into(), camera_interp_json(spec.default_tangent));
            }
            out.cmds.push(("animation.camera.fx.setKey", Value::Object(m)));
            ui.close();
        }
        if ui
            .add_enabled(!spec.locked && spec.has_track && !spec.has_key, egui::Button::new(tl!("Insert Key (Preserve Curve)")))
            .clicked()
        {
            out.cmds.push((
                "animation.camera.fx.insertKey",
                json!({
                    "cameraId": spec.cam_id,
                    "frame": spec.frame,
                    "channel": spec.ch.id(),
                    "defaultInterp": camera_interp_json(spec.default_tangent),
                }),
            ));
            ui.close();
        }
        if ui.add_enabled(!spec.locked && spec.has_key, egui::Button::new(tl!("Delete Key"))).clicked() {
            out.cmds.push((
                "animation.camera.fx.deleteKey",
                json!({ "cameraId": spec.cam_id, "frame": spec.frame, "channel": spec.ch.id() }),
            ));
            ui.close();
        }
        ui.add_enabled_ui(!spec.locked && spec.has_key, |ui| {
            ui.menu_button(tl!("Interpolation"), |ui| {
                for (interp, key, label) in [
                    (CameraInterp::Auto, "auto", "Auto"),
                    (CameraInterp::Hold, "hold", "Hold"),
                    (CameraInterp::Linear, "linear", "Linear"),
                    (CameraInterp::EaseIn, "easeIn", "Ease In"),
                    (CameraInterp::EaseOut, "easeOut", "Ease Out"),
                    (CameraInterp::EaseInOut, "easeInOut", "Ease In-Out"),
                ] {
                    let selected = spec.cur_interp == Some(interp);
                    if ui.selectable_label(selected, label).clicked() {
                        out.cmds.push((
                            "animation.camera.fx.setKey",
                            json!({ "cameraId": spec.cam_id, "frame": spec.frame, "channel": spec.ch.id(), "interp": key }),
                        ));
                        ui.close();
                    }
                }
            });
        });
        ui.separator();
        if ui.add_enabled(spec.prev_key.is_some(), egui::Button::new(tl!("Prev Key"))).clicked()
            && let Some(pf) = spec.prev_key
        {
            out.cmds.push(("timeline.setFrame", json!({ "frame": pf })));
            ui.close();
        }
        if ui.add_enabled(spec.next_key.is_some(), egui::Button::new(tl!("Next Key"))).clicked()
            && let Some(nf) = spec.next_key
        {
            out.cmds.push(("timeline.setFrame", json!({ "frame": nf })));
            ui.close();
        }
        ui.separator();
        if ui.add_enabled(!spec.locked && spec.has_track, egui::Button::new(tl!("Clear Channel"))).clicked() {
            out.cmds.push((
                "animation.camera.fx.clearChannel",
                json!({ "cameraId": spec.cam_id, "channel": spec.ch.id() }),
            ));
            ui.close();
        }
        if ui.add_enabled(spec.has_track, egui::Button::new(tl!("Open in Graph Editor"))).clicked() {
            out.open_graph = Some((spec.cam_id, spec.ch));
            ui.close();
        }
        if ui.add_enabled(!spec.locked, egui::Button::new(tl!("Reset Value"))).clicked() {
            if spec.has_track {
                let mut m = serde_json::Map::new();
                m.insert("cameraId".into(), json!(spec.cam_id));
                m.insert("frame".into(), json!(spec.frame));
                m.insert("channel".into(), json!(spec.ch.id()));
                m.insert("value".into(), json!(spec.default_value));
                if !spec.has_key {
                    m.insert("interp".into(), camera_interp_json(spec.default_tangent));
                }
                out.cmds.push(("animation.camera.fx.setKey", Value::Object(m)));
            } else if let Some((cmd, payload)) = &spec.reset_static {
                out.cmds.push((*cmd, payload.clone()));
            }
            ui.close();
        }
    });
}

fn fx_diamond_tooltip(
    ch: photocraft_doc::CameraFxChannelId,
    state: crate::panels::layer_motion_panel::ChannelKeyState,
    frame: usize,
) -> String {
    use crate::panels::layer_motion_panel::ChannelKeyState;
    match state {
        ChannelKeyState::Static => format!("{} static - Click to set key at F{}", ch.label(), frame + 1),
        ChannelKeyState::InBetween => format!("{} interpolated at F{} - Click to set key here", ch.label(), frame + 1),
        ChannelKeyState::Keyed => format!("{} keyed at F{} - Click to delete key", ch.label(), frame + 1),
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_fx_diamond_and_action(
    cam: &CameraTrack,
    fx_ctx: FxUiCtx,
    ch: photocraft_doc::CameraFxChannelId,
    cur_val: f32,
    action: DragAction<f32>,
    diamond_clicked: bool,
    apply_static: impl FnOnce(&mut CameraPostFx, f32),
    static_commit: impl FnOnce(f32) -> Value,
    res: &mut CameraMenuResult,
) {
    use crate::panels::layer_motion_panel::ChannelKeyState;
    let key_state = camera_fx_key_state(cam, ch, fx_ctx.cur as u32);
    let eff_val = fx_ctx.override_val(cam.id.0, ch, cur_val);
    if diamond_clicked {
        if let DragAction::Committed(v) = action {
            res.set_camera_fx_preview = Some(None);
            res.set_post_fx_preview = Some(None);
            let mut m = serde_json::Map::new();
            m.insert("cameraId".into(), json!(cam.id.0));
            m.insert("frame".into(), json!(fx_ctx.cur));
            m.insert("channel".into(), json!(ch.id()));
            m.insert("value".into(), json!(v));
            if key_state != ChannelKeyState::Keyed {
                m.insert("interp".into(), camera_interp_json(fx_ctx.default_tangent));
            }
            res.actions.push(("animation.camera.fx.setKey", Value::Object(m)));
            return;
        }
        res.set_camera_fx_preview = Some(None);
        if key_state == ChannelKeyState::Keyed {
            res.actions.push((
                "animation.camera.fx.deleteKey",
                json!({ "cameraId": cam.id.0, "frame": fx_ctx.cur, "channel": ch.id() }),
            ));
        } else {
            res.actions.push((
                "animation.camera.fx.setKey",
                json!({
                    "cameraId": cam.id.0,
                    "frame": fx_ctx.cur,
                    "channel": ch.id(),
                    "value": eff_val,
                    "interp": camera_interp_json(fx_ctx.default_tangent),
                }),
            ));
        }
        return;
    }
    if key_state == ChannelKeyState::Static {
        push_post_fx_live_or_commit(cam.id.0, cam.eval_post_fx_at(fx_ctx.cur), action, apply_static, static_commit, res);
        return;
    }
    match action {
        DragAction::Idle => {}
        DragAction::Drafting(v) => {
            res.set_camera_fx_preview = Some(Some(crate::canvas::camera_overlay::CameraFxLivePreview {
                camera_id: cam.id.0,
                frame: fx_ctx.cur,
                channel: ch,
                value: v,
                dragging: true,
            }));
        }
        DragAction::Cancelled => {
            res.set_camera_fx_preview = Some(None);
        }
        DragAction::Committed(v) => {
            if fx_ctx.auto_key || key_state == ChannelKeyState::Keyed {
                res.set_camera_fx_preview = Some(None);
                let mut m = serde_json::Map::new();
                m.insert("cameraId".into(), json!(cam.id.0));
                m.insert("frame".into(), json!(fx_ctx.cur));
                m.insert("channel".into(), json!(ch.id()));
                m.insert("value".into(), json!(v));
                if key_state != ChannelKeyState::Keyed {
                    m.insert("interp".into(), camera_interp_json(fx_ctx.default_tangent));
                }
                res.actions.push(("animation.camera.fx.setKey", Value::Object(m)));
            } else {
                res.set_camera_fx_preview = Some(Some(crate::canvas::camera_overlay::CameraFxLivePreview {
                    camera_id: cam.id.0,
                    frame: fx_ctx.cur,
                    channel: ch,
                    value: v,
                    dragging: false,
                }));
            }
        }
    }
}

#[derive(Clone, Copy)]
struct FxUiCtx {
    cur: usize,
    auto_key: bool,
    pub default_tangent: CameraInterp,
    fx_live: Option<crate::canvas::camera_overlay::CameraFxLivePreview>,
}

impl FxUiCtx {
    fn from_state(state: &CameraDropdownState<'_>, cur: usize) -> Self {
        Self {
            cur,
            auto_key: state.camera_auto_key,
            default_tangent: state.default_tangent,
            fx_live: state.camera_fx_live_preview.copied(),
        }
    }

    fn override_val(self, cam_id: u64, ch: photocraft_doc::CameraFxChannelId, fallback: f32) -> f32 {
        self.fx_live
            .filter(|p| p.camera_id == cam_id && p.frame == self.cur && p.channel == ch)
            .map_or(fallback, |p| p.value)
    }
}

#[derive(Clone, Copy)]
struct KeyableFieldUi {
    scope_id: egui::Id,
    fx_ctx: FxUiCtx,
    enabled: bool,
}

#[allow(clippy::too_many_arguments)]
fn post_fx_keyable_f32_field(
    ui: &mut egui::Ui,
    t: &Tokens,
    cam: &CameraTrack,
    fui: KeyableFieldUi,
    ch: photocraft_doc::CameraFxChannelId,
    spec: PostFxF32Spec,
    static_reset: Value,
    res: &mut CameraMenuResult,
) -> (DragAction<f32>, bool) {
    let fx_ctx = fui.fx_ctx;
    let enabled = fui.enabled;
    let scope_id = fui.scope_id;
    let kstate = camera_fx_key_state(cam, ch, fx_ctx.cur as u32);
    let (bg, stroke) = crate::panels::layer_motion_panel::channel_field_style(t, kstate);
    let cur_val = fx_ctx.override_val(cam.id.0, ch, spec.stored);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 3.0;
        ui.label(RichText::new(spec.label).small().color(t.text_dim));
        let id = egui::Id::unique(("cam-pfx-dv", scope_id, cam.id.0, spec.salt));
        let mut w_resp: Option<egui::Response> = None;
        let (_, action) = ui
            .scope(|ui| {
                ui.visuals_mut().widgets.inactive.weak_bg_fill = bg;
                ui.visuals_mut().widgets.inactive.bg_fill = bg;
                ui.visuals_mut().widgets.inactive.bg_stroke = stroke;
                drag_value_step(ui, id, cur_val, enabled, |a, b| (a - b).abs() > 1e-4, |ui, v| {
                    let mut dv = egui::DragValue::new(v).speed(spec.speed).range(spec.range);
                    if !spec.suffix.is_empty() {
                        dv = dv.suffix(spec.suffix);
                    }
                    let r = ui.add(dv);
                    w_resp = Some(r.clone());
                    r
                })
            })
            .inner;
        let diamond_clicked = crate::panels::layer_motion_panel::paint_key_diamond_button(
            ui,
            t,
            kstate,
            16.0,
            enabled && !cam.locked,
            format!("Key {}", ch.label()),
            fx_diamond_tooltip(ch, kstate, fx_ctx.cur),
        )
        .clicked();
        let mspec = build_fx_menu_spec(
            cam,
            ch,
            fx_ctx.cur,
            cur_val,
            ch.bounds().0,
            fx_ctx.default_tangent,
            Some(("animation.camera.setPostFx", static_reset)),
        );
        let mut mact = FxChannelMenuActions::default();
        if let Some(resp) = &w_resp {
            paint_camera_fx_context_menu(resp, &mspec, &mut mact);
        }
        res.actions.extend(mact.cmds);
        if let Some(g) = mact.open_graph {
            res.open_camera_fx_graph = Some(g);
        }
        (action, diamond_clicked)
    })
    .inner
}

fn post_fx_f32_field(
    ui: &mut egui::Ui,
    t: &Tokens,
    scope_id: egui::Id,
    cam_id: u64,
    enabled: bool,
    spec: PostFxF32Spec,
) -> DragAction<f32> {
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new(spec.label).small().color(t.text_dim));
        let id = egui::Id::unique(("cam-pfx-dv", scope_id, cam_id, spec.salt));
        drag_value_step(ui, id, spec.stored, enabled, |a, b| (a - b).abs() > 1e-4, |ui, v| {
            let mut dv = egui::DragValue::new(v).speed(spec.speed).range(spec.range);
            if !spec.suffix.is_empty() {
                dv = dv.suffix(spec.suffix);
            }
            ui.add(dv)
        })
        .1
    })
    .inner
}

fn post_fx_seed_field(
    ui: &mut egui::Ui,
    t: &Tokens,
    scope_id: egui::Id,
    cam_id: u64,
    enabled: bool,
    stored: u64,
) -> DragAction<u64> {
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new("Seed").small().color(t.text_dim));
        let id = egui::Id::unique(("cam-pfx-dv", scope_id, cam_id, "grain-seed"));
        drag_value_step(ui, id, stored, enabled, |a, b| a != b, |ui, v| {
            ui.add(egui::DragValue::new(v).speed(1.0).range(0..=999_999))
        })
        .1
    })
    .inner
}

fn paint_post_fx_master_and_presets(
    ui: &mut egui::Ui,
    t: &Tokens,
    cam_id: u64,
    eff_pf: CameraPostFx,
    res: &mut CameraMenuResult,
) {
    ui.horizontal_wrapped(|ui| {
        let mut enabled = eff_pf.enabled;
        if ui.checkbox(&mut enabled, tl!("Enable Post-FX")).changed() {
            res.set_post_fx_preview = Some(None);
            res.actions.push(("animation.camera.setPostFx", json!({ "cameraId": cam_id, "enabled": enabled })));
        }
        if ui.add_enabled(!eff_pf.is_default(), egui::Button::new(tl!("Reset")).small()).clicked() {
            res.set_post_fx_preview = Some(None);
            res.actions.push(("animation.camera.setPostFx", json!({ "cameraId": cam_id, "reset": true })));
        }
    });
    ui.label(RichText::new(tl!("Presets")).small().color(t.text_dim));
    ui.horizontal_wrapped(|ui| {
        for (key, label) in [
            ("clean", "Clean"),
            ("animeGlow", "Anime Glow"),
            ("cinematic35mm", "35mm"),
            ("retroVhs", "Retro VHS"),
            ("dramaticNoir", "Noir"),
        ] {
            if ui.small_button(label).clicked() {
                res.set_post_fx_preview = Some(None);
                res.actions.push(("animation.camera.setPostFx", json!({ "cameraId": cam_id, "preset": key })));
            }
        }
    });
}

fn paint_post_fx_bloom_section(
    ui: &mut egui::Ui,
    t: &Tokens,
    cam: &CameraTrack,
    eff_pf: CameraPostFx,
    fx_ctx: FxUiCtx,
    res: &mut CameraMenuResult,
) {
    let scope_id = ui.scope_id();
    egui::CollapsingHeader::new("Anime HDR Bloom")
        .id_salt(egui::Id::unique(("cam-pfx-bloom", scope_id, cam.id.0)))
        .default_open(true)
        .show(ui, |ui| {
            let mut on = eff_pf.bloom.enabled;
            if ui.checkbox(&mut on, "Enabled").changed() {
                res.set_post_fx_preview = Some(None);
                res.actions.push((
                    "animation.camera.setPostFx",
                    post_fx_sub_toggle_payload(cam.id.0, eff_pf.enabled, "bloom", on),
                ));
            }
            let cid = cam.id.0;
            let fui = KeyableFieldUi { scope_id, fx_ctx, enabled: eff_pf.bloom.enabled };
            let ch_thr = photocraft_doc::CameraFxChannelId::BloomThreshold;
            let (a_thr, d_thr) = post_fx_keyable_f32_field(ui, t, cam, fui, ch_thr, PostFxF32Spec {
                salt: "bloom-thr",
                label: "Threshold",
                stored: eff_pf.bloom.threshold,
                speed: 0.01,
                range: 0.0..=1.0,
                suffix: "",
            }, json!({ "cameraId": cid, "bloom": { "threshold": ch_thr.bounds().0 } }), res);
            apply_fx_diamond_and_action(cam, fx_ctx, ch_thr, eff_pf.bloom.threshold, a_thr, d_thr, |pf, v| pf.bloom.threshold = v, |v| json!({ "cameraId": cid, "bloom": { "threshold": v } }), res);

            let a_knee = post_fx_f32_field(ui, t, scope_id, cid, eff_pf.bloom.enabled, PostFxF32Spec {
                salt: "bloom-knee",
                label: "Soft Knee",
                stored: cam.post_fx.bloom.soft_knee,
                speed: 0.01,
                range: 0.0..=1.0,
                suffix: "",
            });
            push_post_fx_live_or_commit(cid, eff_pf, a_knee, |pf, v| pf.bloom.soft_knee = v, |v| json!({ "cameraId": cid, "bloom": { "softKnee": v } }), res);

            let ch_int = photocraft_doc::CameraFxChannelId::BloomIntensity;
            let (a_int, d_int) = post_fx_keyable_f32_field(ui, t, cam, fui, ch_int, PostFxF32Spec {
                salt: "bloom-int",
                label: "Intensity",
                stored: eff_pf.bloom.intensity,
                speed: 0.02,
                range: 0.0..=MAX_POST_FX_BLOOM_INTENSITY,
                suffix: "",
            }, json!({ "cameraId": cid, "bloom": { "intensity": ch_int.bounds().0 } }), res);
            apply_fx_diamond_and_action(cam, fx_ctx, ch_int, eff_pf.bloom.intensity, a_int, d_int, |pf, v| pf.bloom.intensity = v, |v| json!({ "cameraId": cid, "bloom": { "intensity": v } }), res);

            let ch_rad = photocraft_doc::CameraFxChannelId::BloomRadius;
            let (a_rad, d_rad) = post_fx_keyable_f32_field(ui, t, cam, fui, ch_rad, PostFxF32Spec {
                salt: "bloom-rad",
                label: "Radius",
                stored: eff_pf.bloom.radius_px,
                speed: 0.5,
                range: MIN_POST_FX_BLOOM_RADIUS_PX..=MAX_POST_FX_BLOOM_RADIUS_PX,
                suffix: " px",
            }, json!({ "cameraId": cid, "bloom": { "radiusPx": ch_rad.bounds().0 } }), res);
            apply_fx_diamond_and_action(cam, fx_ctx, ch_rad, eff_pf.bloom.radius_px, a_rad, d_rad, |pf, v| pf.bloom.radius_px = v, |v| json!({ "cameraId": cid, "bloom": { "radiusPx": v } }), res);

            let mut tint = eff_pf.bloom.tint_rgb;
            if ui.add_enabled_ui(eff_pf.bloom.enabled, |ui| post_fx_rgb_button(ui, "Tint", &mut tint)).inner {
                res.set_post_fx_preview = Some(None);
                res.actions.push(("animation.camera.setPostFx", json!({ "cameraId": cid, "bloom": { "tintRgb": tint } })));
            }
        });
}

fn paint_post_fx_ca_section(
    ui: &mut egui::Ui,
    t: &Tokens,
    cam: &CameraTrack,
    eff_pf: CameraPostFx,
    fx_ctx: FxUiCtx,
    res: &mut CameraMenuResult,
) {
    let scope_id = ui.scope_id();
    egui::CollapsingHeader::new("Chromatic Aberration")
        .id_salt(egui::Id::unique(("cam-pfx-ca", scope_id, cam.id.0)))
        .default_open(false)
        .show(ui, |ui| {
            let mut on = eff_pf.chromatic_aberration.enabled;
            if ui.checkbox(&mut on, "Enabled").changed() {
                res.set_post_fx_preview = Some(None);
                res.actions.push((
                    "animation.camera.setPostFx",
                    post_fx_sub_toggle_payload(cam.id.0, eff_pf.enabled, "chromaticAberration", on),
                ));
            }
            let cid = cam.id.0;
            let fui = KeyableFieldUi { scope_id, fx_ctx, enabled: eff_pf.chromatic_aberration.enabled };
            let ch_ca = photocraft_doc::CameraFxChannelId::CaStrength;
            let (a_str, d_str) = post_fx_keyable_f32_field(ui, t, cam, fui, ch_ca, PostFxF32Spec {
                salt: "ca-str",
                label: "Strength",
                stored: eff_pf.chromatic_aberration.strength_px,
                speed: 0.1,
                range: 0.0..=MAX_POST_FX_CA_STRENGTH_PX,
                suffix: " px",
            }, json!({ "cameraId": cid, "chromaticAberration": { "strengthPx": ch_ca.bounds().0 } }), res);
            apply_fx_diamond_and_action(
                cam,
                fx_ctx,
                ch_ca,
                eff_pf.chromatic_aberration.strength_px,
                a_str,
                d_str,
                |pf, v| pf.chromatic_aberration.strength_px = v,
                |v| json!({ "cameraId": cid, "chromaticAberration": { "strengthPx": v } }),
                res,
            );
            let mut radial = eff_pf.chromatic_aberration.radial;
            if ui
                .add_enabled_ui(eff_pf.chromatic_aberration.enabled, |ui| ui.checkbox(&mut radial, "Radial"))
                .inner
                .changed()
            {
                res.set_post_fx_preview = Some(None);
                res.actions.push((
                    "animation.camera.setPostFx",
                    json!({ "cameraId": cid, "chromaticAberration": { "radial": radial } }),
                ));
            }
        });
}

fn paint_post_fx_vignette_section(
    ui: &mut egui::Ui,
    t: &Tokens,
    cam: &CameraTrack,
    eff_pf: CameraPostFx,
    fx_ctx: FxUiCtx,
    res: &mut CameraMenuResult,
) {
    let scope_id = ui.scope_id();
    egui::CollapsingHeader::new("Vignette")
        .id_salt(egui::Id::unique(("cam-pfx-vignette", scope_id, cam.id.0)))
        .default_open(false)
        .show(ui, |ui| {
            let mut on = eff_pf.vignette.enabled;
            if ui.checkbox(&mut on, "Enabled").changed() {
                res.set_post_fx_preview = Some(None);
                res.actions.push((
                    "animation.camera.setPostFx",
                    post_fx_sub_toggle_payload(cam.id.0, eff_pf.enabled, "vignette", on),
                ));
            }
            let cid = cam.id.0;
            let fui = KeyableFieldUi { scope_id, fx_ctx, enabled: eff_pf.vignette.enabled };
            let ch_vi = photocraft_doc::CameraFxChannelId::VignetteIntensity;
            let (a_int, d_int) = post_fx_keyable_f32_field(ui, t, cam, fui, ch_vi, PostFxF32Spec {
                salt: "vig-int",
                label: "Intensity",
                stored: eff_pf.vignette.intensity,
                speed: 0.01,
                range: 0.0..=1.0,
                suffix: "",
            }, json!({ "cameraId": cid, "vignette": { "intensity": ch_vi.bounds().0 } }), res);
            apply_fx_diamond_and_action(cam, fx_ctx, ch_vi, eff_pf.vignette.intensity, a_int, d_int, |pf, v| pf.vignette.intensity = v, |v| json!({ "cameraId": cid, "vignette": { "intensity": v } }), res);

            let a_rnd = post_fx_f32_field(ui, t, scope_id, cid, eff_pf.vignette.enabled, PostFxF32Spec {
                salt: "vig-rnd",
                label: "Roundness",
                stored: cam.post_fx.vignette.roundness,
                speed: 0.01,
                range: 0.0..=1.0,
                suffix: "",
            });
            push_post_fx_live_or_commit(cid, eff_pf, a_rnd, |pf, v| pf.vignette.roundness = v, |v| json!({ "cameraId": cid, "vignette": { "roundness": v } }), res);

            let a_fea = post_fx_f32_field(ui, t, scope_id, cid, eff_pf.vignette.enabled, PostFxF32Spec {
                salt: "vig-fea",
                label: "Feather",
                stored: cam.post_fx.vignette.feather,
                speed: 0.01,
                range: 0.05..=1.0,
                suffix: "",
            });
            push_post_fx_live_or_commit(cid, eff_pf, a_fea, |pf, v| pf.vignette.feather = v, |v| json!({ "cameraId": cid, "vignette": { "feather": v } }), res);

            let mut col = eff_pf.vignette.color_rgb;
            if ui.add_enabled_ui(eff_pf.vignette.enabled, |ui| post_fx_rgb_button(ui, "Color", &mut col)).inner {
                res.set_post_fx_preview = Some(None);
                res.actions.push(("animation.camera.setPostFx", json!({ "cameraId": cid, "vignette": { "colorRgb": col } })));
            }
        });
}

fn paint_post_fx_grain_section(
    ui: &mut egui::Ui,
    t: &Tokens,
    cam: &CameraTrack,
    eff_pf: CameraPostFx,
    fx_ctx: FxUiCtx,
    res: &mut CameraMenuResult,
) {
    let scope_id = ui.scope_id();
    egui::CollapsingHeader::new("Film Grain (35mm)")
        .id_salt(egui::Id::unique(("cam-pfx-grain", scope_id, cam.id.0)))
        .default_open(false)
        .show(ui, |ui| {
            let mut on = eff_pf.film_grain.enabled;
            if ui.checkbox(&mut on, "Enabled").changed() {
                res.set_post_fx_preview = Some(None);
                res.actions.push((
                    "animation.camera.setPostFx",
                    post_fx_sub_toggle_payload(cam.id.0, eff_pf.enabled, "filmGrain", on),
                ));
            }
            let cid = cam.id.0;
            let fui = KeyableFieldUi { scope_id, fx_ctx, enabled: eff_pf.film_grain.enabled };
            let ch_gr = photocraft_doc::CameraFxChannelId::GrainAmount;
            let (a_amt, d_amt) = post_fx_keyable_f32_field(ui, t, cam, fui, ch_gr, PostFxF32Spec {
                salt: "grain-amt",
                label: "Amount",
                stored: eff_pf.film_grain.amount,
                speed: 0.01,
                range: 0.0..=1.0,
                suffix: "",
            }, json!({ "cameraId": cid, "filmGrain": { "amount": ch_gr.bounds().0 } }), res);
            apply_fx_diamond_and_action(cam, fx_ctx, ch_gr, eff_pf.film_grain.amount, a_amt, d_amt, |pf, v| pf.film_grain.amount = v, |v| json!({ "cameraId": cid, "filmGrain": { "amount": v } }), res);

            let a_sz = post_fx_f32_field(ui, t, scope_id, cid, eff_pf.film_grain.enabled, PostFxF32Spec {
                salt: "grain-sz",
                label: "Size",
                stored: cam.post_fx.film_grain.size,
                speed: 0.05,
                range: MIN_POST_FX_GRAIN_SIZE..=MAX_POST_FX_GRAIN_SIZE,
                suffix: "x",
            });
            push_post_fx_live_or_commit(cid, eff_pf, a_sz, |pf, v| pf.film_grain.size = v, |v| json!({ "cameraId": cid, "filmGrain": { "size": v } }), res);

            ui.horizontal_wrapped(|ui| {
                let mut colored = eff_pf.film_grain.colored;
                if ui
                    .add_enabled_ui(eff_pf.film_grain.enabled, |ui| ui.checkbox(&mut colored, "Colored"))
                    .inner
                    .changed()
                {
                    res.set_post_fx_preview = Some(None);
                    res.actions.push(("animation.camera.setPostFx", json!({ "cameraId": cid, "filmGrain": { "colored": colored } })));
                }
                let mut animated = eff_pf.film_grain.animated;
                if ui
                    .add_enabled_ui(eff_pf.film_grain.enabled, |ui| ui.checkbox(&mut animated, "Animated"))
                    .inner
                    .changed()
                {
                    res.set_post_fx_preview = Some(None);
                    res.actions.push(("animation.camera.setPostFx", json!({ "cameraId": cid, "filmGrain": { "animated": animated } })));
                }
            });

            let a_seed = post_fx_seed_field(ui, t, scope_id, cid, eff_pf.film_grain.enabled, cam.post_fx.film_grain.seed);
            push_post_fx_live_or_commit(cid, eff_pf, a_seed, |pf, v| pf.film_grain.seed = v, |v| json!({ "cameraId": cid, "filmGrain": { "seed": v } }), res);
        });
}

fn paint_post_fx_letterbox_section(
    ui: &mut egui::Ui,
    t: &Tokens,
    cam: &CameraTrack,
    eff_pf: CameraPostFx,
    fx_ctx: FxUiCtx,
    res: &mut CameraMenuResult,
) {
    let scope_id = ui.scope_id();
    egui::CollapsingHeader::new("Cinema Letterbox")
        .id_salt(egui::Id::unique(("cam-pfx-letterbox", scope_id, cam.id.0)))
        .default_open(false)
        .show(ui, |ui| {
            let mut on = eff_pf.letterbox.enabled;
            if ui.checkbox(&mut on, "Enabled").changed() {
                res.set_post_fx_preview = Some(None);
                res.actions.push((
                    "animation.camera.setPostFx",
                    post_fx_sub_toggle_payload(cam.id.0, eff_pf.enabled, "letterbox", on),
                ));
            }
            let cid = cam.id.0;
            let fui = KeyableFieldUi { scope_id, fx_ctx, enabled: eff_pf.letterbox.enabled };
            let ch_lb = photocraft_doc::CameraFxChannelId::LetterboxHeight;
            let (a_h, d_h) = post_fx_keyable_f32_field(ui, t, cam, fui, ch_lb, PostFxF32Spec {
                salt: "lb-h",
                label: "Height",
                stored: eff_pf.letterbox.height_pct,
                speed: 0.2,
                range: 0.0..=MAX_POST_FX_LETTERBOX_PCT,
                suffix: "%",
            }, json!({ "cameraId": cid, "letterbox": { "heightPct": ch_lb.bounds().0 } }), res);
            apply_fx_diamond_and_action(cam, fx_ctx, ch_lb, eff_pf.letterbox.height_pct, a_h, d_h, |pf, v| pf.letterbox.height_pct = v, |v| json!({ "cameraId": cid, "letterbox": { "heightPct": v } }), res);

            let a_op = post_fx_f32_field(ui, t, scope_id, cid, eff_pf.letterbox.enabled, PostFxF32Spec {
                salt: "lb-op",
                label: "Opacity",
                stored: cam.post_fx.letterbox.opacity,
                speed: 0.01,
                range: 0.0..=1.0,
                suffix: "",
            });
            push_post_fx_live_or_commit(cid, eff_pf, a_op, |pf, v| pf.letterbox.opacity = v, |v| json!({ "cameraId": cid, "letterbox": { "opacity": v } }), res);

            let mut col = eff_pf.letterbox.color_rgb;
            if ui.add_enabled_ui(eff_pf.letterbox.enabled, |ui| post_fx_rgb_button(ui, "Color", &mut col)).inner {
                res.set_post_fx_preview = Some(None);
                res.actions.push(("animation.camera.setPostFx", json!({ "cameraId": cid, "letterbox": { "colorRgb": col } })));
            }
        });
}

fn paint_camera_post_fx_controls(
    ui: &mut egui::Ui,
    t: &Tokens,
    cam: &CameraTrack,
    live_preview: Option<&crate::canvas::camera_overlay::CameraPostFxLivePreview>,
    fx_ctx: FxUiCtx,
    res: &mut CameraMenuResult,
) {
    let eff_pf = live_preview
        .filter(|p| p.camera_id == cam.id.0)
        .map_or_else(|| cam.eval_post_fx_at(fx_ctx.cur), |p| p.post_fx);
    paint_post_fx_master_and_presets(ui, t, cam.id.0, eff_pf, res);
    ui.add_space(4.0);
    paint_post_fx_bloom_section(ui, t, cam, eff_pf, fx_ctx, res);
    paint_post_fx_ca_section(ui, t, cam, eff_pf, fx_ctx, res);
    paint_post_fx_vignette_section(ui, t, cam, eff_pf, fx_ctx, res);
    paint_post_fx_grain_section(ui, t, cam, eff_pf, fx_ctx, res);
    paint_post_fx_letterbox_section(ui, t, cam, eff_pf, fx_ctx, res);
}

#[allow(clippy::too_many_arguments)]
fn paint_camera_framing_and_shake_col(
    ui: &mut egui::Ui,
    t: &Tokens,
    doc: Option<&Document>,
    cam: &CameraTrack,
    cur: usize,
    post_fx_live_preview: Option<&crate::canvas::camera_overlay::CameraPostFxLivePreview>,
    fx_ctx: FxUiCtx,
    res: &mut CameraMenuResult,
) {
    camera_aspect_controls(ui, t, doc, cam, res);
    ui.separator();
    camera_guides_controls(ui, t, cam, res);
    ui.separator();
    camera_motion_blur_controls(ui, t, cam, res);
    ui.separator();
    paint_camera_cuts_section(ui, t, doc, res);
    ui.separator();
    egui::CollapsingHeader::new("Shake (Handheld & Impact)")
        .id_salt(egui::Id::unique("cam-quick-shake-collapse"))
        .show(ui, |ui| {
            camera_handheld_shake_controls(ui, t, cam, fx_ctx, res);
            ui.separator();
            camera_impact_shake_controls(ui, t, cam, cur, res);
        });
    ui.separator();
    egui::CollapsingHeader::new("Post-FX")
        .id_salt(egui::Id::unique(("cam-quick-post-fx-collapse", ui.scope_id())))
        .default_open(false)
        .show(ui, |ui| {
            paint_camera_post_fx_controls(ui, t, cam, post_fx_live_preview, fx_ctx, res);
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
            paint_camera_rig_switcher(ui, t, state, cam, rename_buf, false, res);
            paint_camera_status_bar(ui, t, cam, cur, state.selected_frame_range);
            paint_camera_dirty_banner(ui, t, cam, cur, state.tl.fps, state.camera_auto_key, state.default_tangent, state.free_preview, res);
            ui.separator();

            let fx_ctx = FxUiCtx::from_state(state, cur);
            let avail_w = ui.available_width();
            if avail_w >= 740.0 {
                ui.columns(3, |cols| {
                    camera_mode_toggles(&mut cols[0], cam, state, res);
                    cols[0].add_space(4.0);
                    paint_camera_remove_button(&mut cols[0], cam, res);
                    camera_pose_controls(&mut cols[1], t, cam, cur, state, res);
                    paint_camera_framing_and_shake_col(&mut cols[2], t, state.doc, cam, cur, state.post_fx_live_preview, fx_ctx, res);
                });
            } else if avail_w >= 500.0 {
                ui.columns(2, |cols| {
                    camera_mode_toggles(&mut cols[0], cam, state, res);
                    cols[0].add_space(4.0);
                    paint_camera_remove_button(&mut cols[0], cam, res);
                    cols[0].separator();
                    camera_pose_controls(&mut cols[0], t, cam, cur, state, res);
                    paint_camera_framing_and_shake_col(&mut cols[1], t, state.doc, cam, cur, state.post_fx_live_preview, fx_ctx, res);
                });
            } else {
                camera_mode_toggles(ui, cam, state, res);
                ui.add_space(4.0);
                paint_camera_remove_button(ui, cam, res);
                ui.separator();
                camera_pose_controls(ui, t, cam, cur, state, res);
                ui.separator();
                paint_camera_framing_and_shake_col(ui, t, state.doc, cam, cur, state.post_fx_live_preview, fx_ctx, res);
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
    paint_camera_rig_switcher(ui, t, state, cam, rename_buf, false, res);
    paint_camera_status_bar(ui, t, cam, cur, state.selected_frame_range);
    paint_camera_dirty_banner(ui, t, cam, cur, state.tl.fps, state.camera_auto_key, state.default_tangent, state.free_preview, res);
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
    paint_camera_rig_switcher(ui, t, state, cam, rename_buf, false, res);
    paint_camera_status_bar(ui, t, cam, cur, state.selected_frame_range);
    ui.separator();
    camera_aspect_controls(ui, t, state.doc, cam, res);
    ui.separator();
    camera_guides_controls(ui, t, cam, res);
    ui.separator();
    camera_motion_blur_controls(ui, t, cam, res);
    ui.separator();
    paint_camera_cuts_section(ui, t, state.doc, res);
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
    paint_camera_rig_switcher(ui, t, state, cam, rename_buf, false, res);
    paint_camera_status_bar(ui, t, cam, cur, state.selected_frame_range);
    ui.separator();
    camera_handheld_shake_controls(ui, t, cam, FxUiCtx::from_state(state, cur), res);
    ui.separator();
    camera_impact_shake_controls(ui, t, cam, cur, res);
}

pub(crate) fn paint_camera_post_fx_tab(
    ui: &mut egui::Ui,
    t: &Tokens,
    state: &CameraDropdownState<'_>,
    rename_buf: &mut Option<(u64, String)>,
    res: &mut CameraMenuResult,
) {
    let Some(cam) = resolve_active_camera(ui, state, res) else { return };
    let cur = state.tl.current.min(state.tl.duration.saturating_sub(1));
    paint_camera_rig_switcher(ui, t, state, cam, rename_buf, false, res);
    paint_camera_status_bar(ui, t, cam, cur, state.selected_frame_range);
    ui.separator();
    paint_camera_post_fx_controls(ui, t, cam, state.post_fx_live_preview, FxUiCtx::from_state(state, cur), res);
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

fn segment_is_hold(a: &photocraft_doc::CameraKey, b: &photocraft_doc::CameraKey) -> bool {
    let all_hold = a.effective_interp_x() == CameraInterp::Hold
        && a.effective_interp_y() == CameraInterp::Hold
        && a.effective_interp_zoom() == CameraInterp::Hold
        && a.effective_interp_rot() == CameraInterp::Hold;
    if all_hold {
        return true;
    }
    (b.x - a.x).abs() <= 1e-3
        && (b.y - a.y).abs() <= 1e-3
        && (b.zoom - a.zoom).abs() <= 1e-3
        && (b.rotation - a.rotation).abs() <= 1e-3
}

fn clip_auto_label(keys: &[photocraft_doc::CameraKey], is_hold: bool) -> String {
    if is_hold {
        return "Hold".to_owned();
    }
    let (Some(first), Some(last)) = (keys.first(), keys.last()) else {
        return "Move".to_owned();
    };
    let dx = last.x - first.x;
    let dy = last.y - first.y;
    let drot = last.rotation - first.rotation;
    let mut max_dx = 0.0_f32;
    let mut max_dy = 0.0_f32;
    let mut max_drot = 0.0_f32;
    let mut min_z = first.zoom.max(MIN_CAMERA_ZOOM);
    let mut max_z = min_z;
    for k in keys {
        max_dx = max_dx.max((k.x - first.x).abs());
        max_dy = max_dy.max((k.y - first.y).abs());
        max_drot = max_drot.max((k.rotation - first.rotation).abs());
        let z = k.zoom.max(MIN_CAMERA_ZOOM);
        min_z = min_z.min(z);
        max_z = max_z.max(z);
    }
    let moved_x = max_dx > 1.0;
    let moved_y = max_dy > 1.0;
    let moved_z = (max_z / min_z - 1.0).abs() > 0.03;
    let moved_r = max_drot > 0.5;
    if moved_r && !moved_x && !moved_y && !moved_z {
        let deg = if drot.abs() >= 1.0 { drot.round() as i32 } else { max_drot.round() as i32 };
        return format!("Roll {deg}");
    }
    if moved_z && !moved_x && !moved_y && !moved_r {
        return format!("Zoom {:.1}x", last.zoom);
    }
    if moved_x && !moved_y && !moved_z && !moved_r {
        let px = dx.round() as i32;
        return if px >= 0 { format!("Pan +{px}") } else { format!("Pan {px}") };
    }
    if moved_y && !moved_x && !moved_z && !moved_r {
        let py = dy.round() as i32;
        return if py == 0 {
            "Tilt".to_owned()
        } else if py > 0 {
            format!("Tilt +{py}")
        } else {
            format!("Tilt {py}")
        };
    }
    "Move".to_owned()
}

/// Dynamically groups adjacent camera keyframes into contiguous motion clips and hold spans.
pub(crate) fn extract_camera_clips(cam: &CameraTrack) -> Vec<CameraClipSpan> {
    let synth: Vec<photocraft_doc::CameraKey> = cam
        .all_transform_key_frames()
        .into_iter()
        .filter_map(|f| cam.synthesized_key_at(f))
        .collect();
    if synth.len() < 2 {
        return Vec::new();
    }
    let mut spans: Vec<(usize, usize, bool)> = Vec::new();
    for i in 0..synth.len() - 1 {
        let is_hold = segment_is_hold(&synth[i], &synth[i + 1]);
        if let Some(last) = spans.last_mut()
            && last.2 == is_hold
        {
            last.1 = i + 1;
        } else {
            spans.push((i, i + 1, is_hold));
        }
    }
    spans
        .into_iter()
        .filter_map(|(i0, i1, is_hold)| {
            let slice = synth.get(i0..=i1)?;
            let first = slice.first()?;
            let last = slice.last()?;
            Some(CameraClipSpan {
                start_frame: first.frame,
                end_frame: last.frame,
                is_hold,
                label: clip_auto_label(slice, is_hold),
            })
        })
        .collect()
}

#[derive(Clone, Copy)]
struct TrackGeom {
    track_rect: Rect,
    content_x0: f32,
    p: f32,
    first_vis: usize,
    last_vis: usize,
    len: usize,
    cur: usize,
}

fn clip_bar_rect(clip: &CameraClipSpan, geom: TrackGeom) -> Rect {
    let (x0, x1) = if clip.is_hold {
        (
            geom.content_x0 + (clip.start_frame as f32 + 0.5) * geom.p,
            geom.content_x0 + (clip.end_frame as f32 + 0.5) * geom.p,
        )
    } else {
        (
            geom.content_x0 + clip.start_frame as f32 * geom.p + 1.0,
            geom.content_x0 + (clip.end_frame as f32 + 1.0) * geom.p - 1.0,
        )
    };
    Rect::from_min_max(
        pos2(x0, geom.track_rect.top() + 2.0),
        pos2(x1.max(x0 + 2.0), geom.track_rect.bottom() - 2.0),
    )
}

fn diamond_points(center: Pos2, r: f32) -> Vec<Pos2> {
    vec![pos2(center.x, center.y - r), pos2(center.x + r, center.y), pos2(center.x, center.y + r), pos2(center.x - r, center.y)]
}

fn hit_key_at_pointer(cam: &CameraTrack, content_x0: f32, p: f32, pos: Pos2) -> Option<usize> {
    let hit_r = (p * 0.30).clamp(4.5, 6.5);
    let mut best: Option<(usize, f32)> = None;
    for f in cam.all_transform_key_frames() {
        let cx = content_x0 + (f as f32 + 0.5) * p;
        let d = (pos.x - cx).abs();
        if d <= hit_r && best.is_none_or(|(_, bd)| d < bd) {
            best = Some((f as usize, d));
        }
    }
    best.map(|(f, _)| f)
}

fn hit_clip_edge(clips: &[CameraClipSpan], geom: TrackGeom, pos: Pos2) -> Option<(usize, bool)> {
    for want_hold in [false, true] {
        for (idx, clip) in clips.iter().enumerate() {
            if clip.is_hold != want_hold {
                continue;
            }
            let r = clip_bar_rect(clip, geom);
            if !((r.top() - 2.0)..=(r.bottom() + 2.0)).contains(&pos.y) {
                continue;
            }
            if (pos.x - r.left()).abs() <= EDGE_HIT_PX {
                return Some((idx, true));
            }
            if (pos.x - r.right()).abs() <= EDGE_HIT_PX {
                return Some((idx, false));
            }
        }
    }
    None
}

fn hit_clip_body(clips: &[CameraClipSpan], geom: TrackGeom, pos: Pos2) -> Option<usize> {
    for want_hold in [false, true] {
        for (idx, clip) in clips.iter().enumerate() {
            if clip.is_hold != want_hold {
                continue;
            }
            let r = clip_bar_rect(clip, geom);
            if r.contains(pos) {
                return Some(idx);
            }
        }
    }
    None
}

fn clip_at_frame(clips: &[CameraClipSpan], frame: u32) -> Option<&CameraClipSpan> {
    clips
        .iter()
        .find(|c| !c.is_hold && (c.start_frame..=c.end_frame).contains(&frame))
        .or_else(|| clips.iter().find(|c| c.is_hold && (c.start_frame..=c.end_frame).contains(&frame)))
}

fn clip_key_frames(cam: &CameraTrack, start_frame: u32, end_frame: u32) -> Vec<usize> {
    cam.all_transform_key_frames()
        .into_iter()
        .filter(|f| (start_frame..=end_frame).contains(f))
        .map(|f| f as usize)
        .collect()
}

fn paint_camera_clips(
    painter: &egui::Painter,
    t: &Tokens,
    cam: &CameraTrack,
    clips: &[CameraClipSpan],
    geom: TrackGeom,
    selection: &TimelineSelection,
) {
    for want_hold in [true, false] {
        for clip in clips {
            if clip.is_hold != want_hold {
                continue;
            }
            if (clip.end_frame as usize) < geom.first_vis || (clip.start_frame as usize) > geom.last_vis {
                continue;
            }
            let r = clip_bar_rect(clip, geom);
            let any_sel = cam
                .all_transform_key_frames()
                .into_iter()
                .any(|f| (clip.start_frame..=clip.end_frame).contains(&f) && selection.contains_camera_frame(f as usize));
            let (fill, stroke, text_col) = if clip.is_hold {
                (t.field.gamma_multiply(0.75), Stroke::new(1.0, t.field_border), t.text_dim)
            } else if cam.enabled {
                (
                    t.accent.gamma_multiply(if any_sel { 0.30 } else { 0.20 }),
                    Stroke::new(1.0, if any_sel { t.warning } else { t.accent }),
                    t.accent_text,
                )
            } else {
                (t.text_dim.gamma_multiply(0.14), Stroke::new(1.0, t.card_border), t.text_dim)
            };
            painter.rect_filled(r, CornerRadius::from(3.0), fill);
            painter.rect_stroke(r, CornerRadius::from(3.0), stroke, StrokeKind::Inside);

            if !clip.is_hold && !cam.locked && r.width() >= 18.0 {
                let grip_col = stroke.color.gamma_multiply(0.75);
                let y0 = r.top() + 4.0;
                let y1 = r.bottom() - 4.0;
                painter.line_segment([pos2(r.left() + 2.5, y0), pos2(r.left() + 2.5, y1)], Stroke::new(1.2, grip_col));
                painter.line_segment([pos2(r.right() - 2.5, y0), pos2(r.right() - 2.5, y1)], Stroke::new(1.2, grip_col));
            }
            if r.width() >= 34.0 {
                let text_clip = r.shrink2(vec2(7.0, 1.0));
                if text_clip.width() > 6.0 {
                    painter.with_clip_rect(text_clip).text(
                        pos2(text_clip.center().x, text_clip.center().y),
                        egui::Align2::CENTER_CENTER,
                        &clip.label,
                        egui::FontId::monospace(8.5),
                        text_col,
                    );
                }
            }
        }
    }
}

fn paint_camera_drag_ghost(painter: &egui::Painter, t: &Tokens, geom: TrackGeom, drag: &CameraKeyDragState) {
    let span_y = geom.track_rect.center().y;
    let max_f = geom.len.saturating_sub(1);
    match drag.mode {
        CameraTrackDragMode::MoveKeys => {
            if drag.delta == 0 {
                return;
            }
            for &src in &drag.frames {
                let dst = (src as isize + drag.delta as isize).clamp(0, max_f as isize) as usize;
                if (geom.first_vis..=geom.last_vis).contains(&dst) {
                    let gx = geom.content_x0 + (dst as f32 + 0.5) * geom.p;
                    painter.add(egui::Shape::convex_polygon(
                        diamond_points(pos2(gx, span_y), 5.0),
                        t.warning.gamma_multiply(0.35),
                        Stroke::new(1.4, t.warning),
                    ));
                }
            }
            let anchor_dst = (drag.origin_frame as isize + drag.delta as isize).clamp(0, max_f as isize) as usize;
            let gx = geom.content_x0 + (anchor_dst as f32 + 0.5) * geom.p;
            let sign = if drag.delta > 0 { "+" } else { "" };
            painter.text(pos2(gx + 8.0, span_y), egui::Align2::LEFT_CENTER, format!("{sign}{}f", drag.delta), egui::FontId::monospace(9.5), t.warning);
        }
        CameraTrackDragMode::MoveClip { start_frame, end_frame } => {
            if drag.delta == 0 {
                return;
            }
            let ns = (start_frame as isize + drag.delta as isize).clamp(0, max_f as isize) as u32;
            let ne = (end_frame as isize + drag.delta as isize).clamp(0, max_f as isize) as u32;
            let x0 = geom.content_x0 + ns as f32 * geom.p + 1.0;
            let x1 = geom.content_x0 + (ne as f32 + 1.0) * geom.p - 1.0;
            let gr = Rect::from_min_max(pos2(x0, geom.track_rect.top() + 2.0), pos2(x1.max(x0 + 4.0), geom.track_rect.bottom() - 2.0));
            painter.rect_filled(gr, CornerRadius::from(3.0), t.warning.gamma_multiply(0.22));
            painter.rect_stroke(gr, CornerRadius::from(3.0), Stroke::new(1.4, t.warning), StrokeKind::Inside);
            let sign = if drag.delta > 0 { "+" } else { "" };
            let tag = format!("F{}..F{} ({sign}{}f)", ns + 1, ne + 1, drag.delta);
            painter.text(pos2(gr.center().x, span_y), egui::Align2::CENTER_CENTER, tag, egui::FontId::monospace(9.0), t.warning);
        }
        CameraTrackDragMode::ResizeLeft { end_frame, new_start, .. } => {
            let x0 = geom.content_x0 + new_start as f32 * geom.p + 1.0;
            let x1 = geom.content_x0 + (end_frame as f32 + 1.0) * geom.p - 1.0;
            let gr = Rect::from_min_max(pos2(x0, geom.track_rect.top() + 2.0), pos2(x1.max(x0 + 4.0), geom.track_rect.bottom() - 2.0));
            painter.rect_filled(gr, CornerRadius::from(3.0), t.warning.gamma_multiply(0.22));
            painter.rect_stroke(gr, CornerRadius::from(3.0), Stroke::new(1.5, t.warning), StrokeKind::Inside);
            let dur = end_frame.saturating_sub(new_start).saturating_add(1);
            let tag = format!("F{}..F{} ({dur}f)", new_start + 1, end_frame + 1);
            painter.text(pos2(gr.center().x, span_y), egui::Align2::CENTER_CENTER, tag, egui::FontId::monospace(9.0), t.warning);
        }
        CameraTrackDragMode::ResizeRight { start_frame, new_end, .. } => {
            let x0 = geom.content_x0 + start_frame as f32 * geom.p + 1.0;
            let x1 = geom.content_x0 + (new_end as f32 + 1.0) * geom.p - 1.0;
            let gr = Rect::from_min_max(pos2(x0, geom.track_rect.top() + 2.0), pos2(x1.max(x0 + 4.0), geom.track_rect.bottom() - 2.0));
            painter.rect_filled(gr, CornerRadius::from(3.0), t.warning.gamma_multiply(0.22));
            painter.rect_stroke(gr, CornerRadius::from(3.0), Stroke::new(1.5, t.warning), StrokeKind::Inside);
            let dur = new_end.saturating_sub(start_frame).saturating_add(1);
            let tag = format!("F{}..F{} ({dur}f)", start_frame + 1, new_end + 1);
            painter.text(pos2(gr.center().x, span_y), egui::Align2::CENTER_CENTER, tag, egui::FontId::monospace(9.0), t.warning);
        }
    }
}

fn paint_camera_keys_and_ghosts(
    painter: &egui::Painter,
    t: &Tokens,
    cam: &CameraTrack,
    clips: &[CameraClipSpan],
    geom: TrackGeom,
    selection: &TimelineSelection,
    key_drag: Option<&CameraKeyDragState>,
) {
    let span_y = geom.track_rect.center().y;
    paint_camera_clips(painter, t, cam, clips, geom, selection);

    if (geom.first_vis..=geom.last_vis).contains(&geom.cur) {
        let cur_rect = Rect::from_min_size(pos2(geom.content_x0 + geom.cur as f32 * geom.p, geom.track_rect.top()), vec2(geom.p, CAMERA_ROW_H))
            .shrink2(vec2(0.5, 1.0));
        painter.rect_filled(cur_rect, CornerRadius::from(2.0), t.accent_soft);
    }

    for f in cam.all_transform_key_frames() {
        let kf = f as usize;
        if !(geom.first_vis..=geom.last_vis).contains(&kf) {
            continue;
        }
        let cx = geom.content_x0 + (kf as f32 + 0.5) * geom.p;
        let selected = selection.contains_camera_frame(kf);
        let fill = if selected {
            t.warning
        } else if kf == geom.cur {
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
    {
        paint_camera_drag_ghost(painter, t, geom, drag);
    }
}

fn paint_clip_context_actions(
    ui: &mut egui::Ui,
    cam: &CameraTrack,
    clip: &CameraClipSpan,
    res: &mut CameraMenuResult,
) {
    let clip_frames: Vec<u32> = cam
        .all_transform_key_frames()
        .into_iter()
        .filter(|f| (clip.start_frame..=clip.end_frame).contains(f))
        .collect();
    let unlocked = !cam.locked;
    let can_rev = unlocked && clip_frames.len() >= 2 && clip.end_frame > clip.start_frame;
    ui.label(RichText::new(format!("Clip: {} (F{}..F{})", clip.label, clip.start_frame + 1, clip.end_frame + 1)).small());
    if ui.add_enabled(unlocked && !clip_frames.is_empty(), egui::Button::new("Duplicate Clip")).clicked() {
        res.stop = true;
        res.actions.push(("animation.camera.duplicateKeys", json!({ "cameraId": cam.id.0, "frames": clip_frames })));
        ui.close();
    }
    if ui.add_enabled(can_rev, egui::Button::new("Reverse Clip")).clicked() {
        res.stop = true;
        res.actions.push((
            "animation.camera.reverseKeys",
            json!({ "cameraId": cam.id.0, "startFrame": clip.start_frame, "endFrame": clip.end_frame }),
        ));
        ui.close();
    }
    if ui.add_enabled(unlocked && !clip_frames.is_empty(), egui::Button::new("Delete Clip")).clicked() {
        res.stop = true;
        res.actions.push(("animation.camera.deleteKeys", json!({ "cameraId": cam.id.0, "frames": clip_frames })));
        ui.close();
    }
    if ui.button("Save Clip as Preset").clicked() {
        res.save_clip_as_preset = Some((clip.start_frame, clip.end_frame, clip.label.clone()));
        ui.close();
    }
    ui.separator();
}

struct CameraContextMenuArgs<'a> {
    cam: &'a CameraTrack,
    clips: &'a [CameraClipSpan],
    ctx_frame: usize,
    selection: &'a TimelineSelection,
    has_clipboard: bool,
}

fn camera_track_context_menu(
    ui: &mut egui::Ui,
    t: &Tokens,
    args: &CameraContextMenuArgs<'_>,
    stretch_factor: &mut f32,
    res: &mut CameraMenuResult,
) {
    let cam = args.cam;
    let ctx_frame = args.ctx_frame;
    let has_here = cam.has_any_key_at(ctx_frame as u32);
    let sel_frames: Vec<usize> = args.selection.camera_frames().map(|s| s.iter().copied().collect()).unwrap_or_default();
    let active_frames: Vec<usize> = if !sel_frames.is_empty() {
        sel_frames.clone()
    } else if has_here {
        vec![ctx_frame]
    } else {
        Vec::new()
    };
    let all_tf = cam.all_transform_key_frames();
    let range_opt = if sel_frames.len() >= 2 {
        Some((sel_frames[0] as u32, sel_frames[sel_frames.len() - 1] as u32))
    } else if let (Some(&first), Some(&last)) = (all_tf.first(), all_tf.last())
        && all_tf.len() >= 2
    {
        Some((first, last))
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
    if ui.add_enabled(!cam.locked, egui::Button::new("Split Move Here")).clicked() {
        res.stop = true;
        res.actions.push(("animation.camera.splitAt", json!({ "cameraId": cam.id.0, "frame": ctx_frame })));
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
    if let Some(clip) = clip_at_frame(args.clips, ctx_frame as u32) {
        paint_clip_context_actions(ui, cam, clip, res);
    }
    if ui.add_enabled(!active_frames.is_empty(), egui::Button::new("Copy Keys")).clicked() {
        res.actions.push(("animation.camera.copyKeys", json!({ "cameraId": cam.id.0, "frames": active_frames })));
        ui.close();
    }
    if ui.add_enabled(!active_frames.is_empty(), egui::Button::new("Cut Keys")).clicked() {
        res.stop = true;
        res.actions.push(("animation.camera.cutKeys", json!({ "cameraId": cam.id.0, "frames": active_frames })));
        ui.close();
    }
    if ui.add_enabled(args.has_clipboard, egui::Button::new("Paste Keys at Frame")).clicked() {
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

fn hit_outer_motion_clip_edge(clips: &[CameraClipSpan], geom: TrackGeom, pos: Pos2) -> Option<(usize, bool)> {
    if geom.p > 14.0 {
        return None;
    }
    let (clip_idx, is_left) = hit_clip_edge(clips, geom, pos)?;
    let clip = clips.get(clip_idx)?;
    if clip.is_hold || clip.end_frame <= clip.start_frame {
        return None;
    }
    let r = clip_bar_rect(clip, geom);
    let first_cx = geom.content_x0 + (clip.start_frame as f32 + 0.5) * geom.p;
    let last_cx = geom.content_x0 + (clip.end_frame as f32 + 0.5) * geom.p;
    if is_left && pos.x < first_cx && (pos.x - r.left()).abs() <= (pos.x - first_cx).abs() {
        return Some((clip_idx, true));
    }
    if !is_left && pos.x > last_cx && (pos.x - r.right()).abs() <= (pos.x - last_cx).abs() {
        return Some((clip_idx, false));
    }
    None
}

fn try_start_clip_edge_drag(
    cam: &CameraTrack,
    clip: &CameraClipSpan,
    is_left: bool,
    selection: &mut TimelineSelection,
    cam_ui: &mut CameraUiState<'_>,
) -> bool {
    if clip.end_frame <= clip.start_frame {
        return false;
    }
    let frames = clip_key_frames(cam, clip.start_frame, clip.end_frame);
    if frames.len() < 2 {
        return false;
    }
    selection.set_camera_frames(frames.iter().copied());
    *cam_ui.key_anchor = Some(clip.start_frame as usize);
    let mode = if is_left {
        CameraTrackDragMode::ResizeLeft { start_frame: clip.start_frame, end_frame: clip.end_frame, new_start: clip.start_frame }
    } else {
        CameraTrackDragMode::ResizeRight { start_frame: clip.start_frame, end_frame: clip.end_frame, new_end: clip.end_frame }
    };
    *cam_ui.key_drag = Some(CameraKeyDragState {
        camera_id: cam.id.0,
        mode,
        frames,
        origin_frame: if is_left { clip.start_frame as usize } else { clip.end_frame as usize },
        delta: 0,
        moved: false,
    });
    true
}

fn start_camera_track_drag(
    cam: &CameraTrack,
    clips: &[CameraClipSpan],
    geom: TrackGeom,
    start_pos: Pos2,
    selection: &mut TimelineSelection,
    cam_ui: &mut CameraUiState<'_>,
) {
    // At narrow zoom (p <= 14), prioritize outer motion-clip resize handles over edge diamonds.
    if let Some((clip_idx, is_left)) = hit_outer_motion_clip_edge(clips, geom, start_pos)
        && let Some(clip) = clips.get(clip_idx)
        && try_start_clip_edge_drag(cam, clip, is_left, selection, cam_ui)
    {
        return;
    }
    // Hit Priority: 1. Keyframe diamond -> 2. Clip edge resize handle -> 3. Clip body move -> 4. Empty space (scrub).
    if let Some(hit_kf) = hit_key_at_pointer(cam, geom.content_x0, geom.p, start_pos) {
        let drag_frames: Vec<usize> = if selection.contains_camera_frame(hit_kf) {
            selection.camera_frames().map(|s| s.iter().copied().collect()).unwrap_or_else(|| vec![hit_kf])
        } else {
            selection.select_camera_frame(hit_kf, false);
            *cam_ui.key_anchor = Some(hit_kf);
            vec![hit_kf]
        };
        *cam_ui.key_drag = Some(CameraKeyDragState {
            camera_id: cam.id.0,
            mode: CameraTrackDragMode::MoveKeys,
            frames: drag_frames,
            origin_frame: hit_kf,
            delta: 0,
            moved: false,
        });
        return;
    }
    if let Some((clip_idx, is_left)) = hit_clip_edge(clips, geom, start_pos)
        && let Some(clip) = clips.get(clip_idx)
        && try_start_clip_edge_drag(cam, clip, is_left, selection, cam_ui)
    {
        return;
    }
    if let Some(clip_idx) = hit_clip_body(clips, geom, start_pos)
        && let Some(clip) = clips.get(clip_idx)
    {
        let frames = clip_key_frames(cam, clip.start_frame, clip.end_frame);
        if !frames.is_empty() {
            selection.set_camera_frames(frames.iter().copied());
            *cam_ui.key_anchor = Some(clip.start_frame as usize);
            let origin = (((start_pos.x - geom.content_x0) / geom.p).floor() as isize).clamp(0, geom.len.saturating_sub(1) as isize) as usize;
            *cam_ui.key_drag = Some(CameraKeyDragState {
                camera_id: cam.id.0,
                mode: CameraTrackDragMode::MoveClip { start_frame: clip.start_frame, end_frame: clip.end_frame },
                frames,
                origin_frame: origin,
                delta: 0,
                moved: false,
            });
        }
    }
}

fn update_camera_track_drag(drag: &mut CameraKeyDragState, hf: usize, len: usize) {
    let max_f = len.saturating_sub(1) as u32;
    match &mut drag.mode {
        CameraTrackDragMode::MoveKeys | CameraTrackDragMode::MoveClip { .. } => {
            drag.delta = hf as i32 - drag.origin_frame as i32;
            drag.moved = drag.delta != 0;
        }
        CameraTrackDragMode::ResizeLeft { start_frame, end_frame, new_start } => {
            let cand = (hf as u32).min(end_frame.saturating_sub(1));
            *new_start = cand;
            drag.moved = cand != *start_frame;
        }
        CameraTrackDragMode::ResizeRight { start_frame, end_frame, new_end } => {
            let cand = (hf as u32).clamp(start_frame.saturating_add(1).min(max_f), max_f);
            *new_end = cand;
            drag.moved = cand != *end_frame;
        }
    }
}

fn finish_camera_track_drag(cam_id: u64, drag: CameraKeyDragState, res: &mut CameraMenuResult) {
    if drag.camera_id != cam_id || !drag.moved {
        return;
    }
    match drag.mode {
        CameraTrackDragMode::MoveKeys | CameraTrackDragMode::MoveClip { .. } if drag.delta != 0 => {
            res.stop = true;
            res.actions.push(("animation.camera.moveKeys", json!({ "cameraId": cam_id, "frames": drag.frames, "delta": drag.delta })));
        }
        CameraTrackDragMode::ResizeLeft { start_frame, end_frame, new_start } if new_start != start_frame && new_start < end_frame => {
            res.stop = true;
            res.actions.push((
                "animation.camera.trimSpan",
                json!({
                    "cameraId": cam_id,
                    "startFrame": start_frame,
                    "endFrame": end_frame,
                    "newStartFrame": new_start,
                    "newEndFrame": end_frame,
                }),
            ));
        }
        CameraTrackDragMode::ResizeRight { start_frame, end_frame, new_end } if new_end != end_frame && start_frame < new_end => {
            res.stop = true;
            res.actions.push((
                "animation.camera.trimSpan",
                json!({
                    "cameraId": cam_id,
                    "startFrame": start_frame,
                    "endFrame": end_frame,
                    "newStartFrame": start_frame,
                    "newEndFrame": new_end,
                }),
            ));
        }
        _ => {}
    }
}

fn update_camera_track_cursor(
    ctx: &egui::Context,
    cam: &CameraTrack,
    clips: &[CameraClipSpan],
    geom: TrackGeom,
    pointer_pos: Option<Pos2>,
    key_drag: Option<&CameraKeyDragState>,
) {
    if cam.locked {
        return;
    }
    if let Some(drag) = key_drag
        && drag.camera_id == cam.id.0
    {
        let icon = match drag.mode {
            CameraTrackDragMode::ResizeLeft { .. } | CameraTrackDragMode::ResizeRight { .. } => egui::CursorIcon::ResizeHorizontal,
            CameraTrackDragMode::MoveKeys | CameraTrackDragMode::MoveClip { .. } => egui::CursorIcon::Grabbing,
        };
        ctx.set_cursor_icon(icon);
        return;
    }
    let Some(pos) = pointer_pos.filter(|p| geom.track_rect.contains(*p)) else {
        return;
    };
    if hit_outer_motion_clip_edge(clips, geom, pos).is_some() {
        ctx.set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
    } else if hit_key_at_pointer(cam, geom.content_x0, geom.p, pos).is_some() {
        ctx.set_cursor_icon(egui::CursorIcon::Grab);
    } else if hit_clip_edge(clips, geom, pos).is_some() {
        ctx.set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
    } else if hit_clip_body(clips, geom, pos).is_some() {
        ctx.set_cursor_icon(egui::CursorIcon::Grab);
    }
}

struct TrackClickCtx<'a> {
    cam: &'a CameraTrack,
    clips: &'a [CameraClipSpan],
    geom: TrackGeom,
    pos: Pos2,
    hovered_frame: Option<usize>,
}

fn handle_camera_track_click(
    ui: &egui::Ui,
    click: &TrackClickCtx<'_>,
    selection: &mut TimelineSelection,
    key_anchor: &mut Option<usize>,
    res: &mut CameraMenuResult,
) {
    if let Some(hit_kf) = hit_key_at_pointer(click.cam, click.geom.content_x0, click.geom.p, click.pos) {
        let ctrl = ui.input(|i| i.modifiers.ctrl || i.modifiers.command);
        if ui.input(|i| i.modifiers.shift) {
            let anchor = key_anchor.unwrap_or(hit_kf);
            let all_frames: Vec<usize> = click.cam.all_transform_key_frames().into_iter().map(|f| f as usize).collect();
            selection.select_camera_range(&all_frames, anchor, hit_kf, ctrl);
        } else {
            selection.select_camera_frame(hit_kf, ctrl);
            *key_anchor = Some(hit_kf);
        }
        if hit_kf != click.geom.cur {
            res.stop = true;
            res.scrubbed_frame = Some(hit_kf);
            res.actions.push(("timeline.setFrame", json!({ "frame": hit_kf })));
        }
    } else if let Some(clip_idx) = hit_clip_body(click.clips, click.geom, click.pos)
        && let Some(clip) = click.clips.get(clip_idx)
    {
        let frames = clip_key_frames(click.cam, clip.start_frame, clip.end_frame);
        selection.set_camera_frames(frames);
        *key_anchor = Some(clip.start_frame as usize);
        if let Some(target) = click.hovered_frame
            && target != click.geom.cur
        {
            res.stop = true;
            res.scrubbed_frame = Some(target);
            res.actions.push(("timeline.setFrame", json!({ "frame": target })));
        }
    } else if let Some(target) = click.hovered_frame {
        if !ui.input(|i| i.modifiers.ctrl || i.modifiers.command) {
            selection.clear();
        }
        if target != click.geom.cur {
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
    let geom = TrackGeom { track_rect, content_x0, p, first_vis, last_vis, len, cur };
    let clips = extract_camera_clips(cam);
    let painter = ui.painter().with_clip_rect(track_rect);
    painter.rect_filled(track_rect, CornerRadius::ZERO, t.chrome);
    painter.line_segment([track_rect.left_bottom(), track_rect.right_bottom()], Stroke::new(1.0, t.card_border));

    paint_camera_keys_and_ghosts(&painter, t, cam, &clips, geom, selection, cam_ui.key_drag.as_ref());

    let resp = ui.interact(track_rect, ui.make_persistent_id(("tl-cam-track", id_salt)), Sense::click_and_drag());
    let pointer_pos = ui.input(|i| i.pointer.interact_pos().or_else(|| i.pointer.hover_pos()));
    let hovered_frame = pointer_pos.map(|pos| (((pos.x - content_x0) / p).floor() as isize).clamp(0, (len.saturating_sub(1)) as isize) as usize);

    if resp.drag_started_by(egui::PointerButton::Primary)
        && !cam.locked
        && let Some(start_pos) = ui.input(|i| i.pointer.press_origin()).or(pointer_pos)
    {
        start_camera_track_drag(cam, &clips, geom, start_pos, selection, cam_ui);
    }

    if resp.dragged_by(egui::PointerButton::Primary) {
        if let Some(drag) = cam_ui.key_drag.as_mut()
            && drag.camera_id == cam.id.0
        {
            if let Some(hf) = hovered_frame {
                update_camera_track_drag(drag, hf, len);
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
    {
        finish_camera_track_drag(cam.id.0, drag, res);
    }

    if resp.clicked()
        && let Some(pos) = pointer_pos
    {
        let click = TrackClickCtx { cam, clips: &clips, geom, pos, hovered_frame };
        handle_camera_track_click(ui, &click, selection, cam_ui.key_anchor, res);
    }

    update_camera_track_cursor(ui.ctx(), cam, &clips, geom, pointer_pos, cam_ui.key_drag.as_ref());

    let ctx_frame = hovered_frame.unwrap_or(cur);
    let menu_args = CameraContextMenuArgs {
        cam,
        clips: &clips,
        ctx_frame,
        selection,
        has_clipboard: cam_ui.has_clipboard,
    };
    resp.context_menu(|ui| {
        camera_track_context_menu(ui, t, &menu_args, cam_ui.stretch_factor, res);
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
        assert_eq!(uniform_key_interp(cam.synthesized_key_at(0).as_ref()), None);

        cam.set_key(CameraKey {
            frame: 2,
            interp: CameraInterp::EaseOut,
            ..CameraKey::default()
        });
        assert_eq!(uniform_key_interp(cam.synthesized_key_at(2).as_ref()), Some(CameraInterp::EaseOut));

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
                        active_layer: None,
                        selected_frame_range: None,
                        pose_clipboard: None,
                        ghost_frames: false,
                        drag_to_frame: false,
                        pip_monitor: false,
                        stretch_factor: 1.5,
                        post_fx_live_preview: None,
                        camera_fx_live_preview: None,
                        default_tangent: CameraInterp::Auto,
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

    #[test]
    fn framing_and_keep_inside_canvas_math() {
        let doc_size = photocraft_geom::Size::new(1280, 720);
        let preset = CameraAspectPreset::Widescreen16x9;
        let current = CameraPose { x: 10.0, y: -5.0, zoom: 1.0, rotation: 15.0 };

        // Frame a 320x180 rect centered at (800, 400) with 1.0 padding -> zoom = 4.0, center offset = (160, 40), rot preserved.
        let framed = pose_to_frame_doc_rect(doc_size, preset, [640.0, 310.0, 960.0, 490.0], 1.0, current, CameraChannelLocks::default())
            .expect("valid target rect produces pose");
        assert!((framed.x - 160.0).abs() < 1e-3);
        assert!((framed.y - 40.0).abs() < 1e-3);
        assert!((framed.zoom - 4.0).abs() < 1e-3);
        assert!((framed.rotation - 15.0).abs() < 1e-3);

        // Channel locks prevent locked channels from changing during framing.
        let locked = CameraChannelLocks { x: true, zoom: true, ..CameraChannelLocks::default() };
        let framed_locked = pose_to_frame_doc_rect(doc_size, preset, [640.0, 310.0, 960.0, 490.0], 1.12, current, locked)
            .expect("locked framing succeeds");
        assert!((framed_locked.x - current.x).abs() < 1e-4);
        assert!((framed_locked.zoom - current.zoom).abs() < 1e-4);
        assert!((framed_locked.y - 40.0).abs() < 1e-3);

        // Degenerate target rect returns None.
        assert!(pose_to_frame_doc_rect(doc_size, preset, [100.0, 100.0, 100.0, 200.0], 1.0, current, CameraChannelLocks::default()).is_none());

        // Normal (0 deg) off-canvas pose -> detected as outside, clamped fully inside with zero NaN.
        let outside_flat = CameraPose { x: 400.0, y: -250.0, zoom: 1.5, rotation: 0.0 };
        assert!(pose_outside_canvas(outside_flat, doc_size, preset));
        let inside_flat = clamp_pose_inside_canvas(outside_flat, doc_size, preset, CameraChannelLocks::default());
        assert!(inside_flat.x.is_finite() && inside_flat.y.is_finite() && inside_flat.zoom.is_finite() && inside_flat.rotation.is_finite());
        assert!(!pose_outside_canvas(inside_flat, doc_size, preset));

        // Tilted (30 deg) 16:9 pose at zoom=1.0 -> corners protrude outside canvas; clamping raises zoom and centers inside.
        let outside_tilted = CameraPose { x: 220.0, y: 140.0, zoom: 1.0, rotation: 30.0 };
        assert!(pose_outside_canvas(outside_tilted, doc_size, preset));
        let inside_tilted = clamp_pose_inside_canvas(outside_tilted, doc_size, preset, CameraChannelLocks::default());
        assert!(inside_tilted.x.is_finite() && inside_tilted.y.is_finite() && inside_tilted.zoom.is_finite() && inside_tilted.rotation.is_finite());
        assert!(inside_tilted.zoom > 1.0);
        assert!(!pose_outside_canvas(inside_tilted, doc_size, preset));
        let corners = inside_tilted.viewport_corners_for_output(doc_size, preset.output_size(doc_size));
        for [cx, cy] in corners {
            assert!(cx.is_finite() && cy.is_finite());
            assert!((-0.5..=1280.5).contains(&cx) && (-0.5..=720.5).contains(&cy), "corner out of canvas: ({cx}, {cy})");
        }
    }

    #[test]
    fn camera_clips_extraction_groups_motion_and_hold_spans() {
        let mut cam = CameraTrack { enabled: true, ..CameraTrack::default() };
        assert!(extract_camera_clips(&cam).is_empty());

        // Motion clip 1 (Pan +220 across F0 -> F5 -> F10)
        cam.set_key(CameraKey { frame: 0, x: 0.0, interp: CameraInterp::EaseInOut, ..CameraKey::default() });
        cam.set_key(CameraKey { frame: 5, x: 110.0, interp: CameraInterp::EaseOut, ..CameraKey::default() });
        cam.set_key(CameraKey { frame: 10, x: 220.0, interp: CameraInterp::Hold, ..CameraKey::default() });
        // Hold clip (F10 -> F18 via Hold, then F18 -> F22 identical values -> merged into F10..=F22 Hold)
        cam.set_key(CameraKey { frame: 18, x: 220.0, interp: CameraInterp::Linear, ..CameraKey::default() });
        cam.set_key(CameraKey { frame: 22, x: 220.0, interp: CameraInterp::EaseInOut, ..CameraKey::default() });
        // Motion clip 2 (Zoom 1.8x across F22 -> F30)
        cam.set_key(CameraKey { frame: 30, x: 220.0, zoom: 1.8, interp: CameraInterp::Hold, ..CameraKey::default() });
        // Hold clip (F30 -> F34)
        cam.set_key(CameraKey { frame: 34, x: 220.0, zoom: 1.8, interp: CameraInterp::Linear, ..CameraKey::default() });
        // Motion clip 3 (Roll 360 across F34 -> F42)
        cam.set_key(CameraKey { frame: 42, x: 220.0, zoom: 1.8, rotation: 360.0, interp: CameraInterp::Linear, ..CameraKey::default() });
        cam.normalize();

        let clips = extract_camera_clips(&cam);
        assert_eq!(clips.len(), 5, "expected [Pan, Hold, Zoom, Hold, Roll], got {clips:?}");
        assert_eq!(clips[0], CameraClipSpan { start_frame: 0, end_frame: 10, is_hold: false, label: "Pan +220".into() });
        assert_eq!(clips[1], CameraClipSpan { start_frame: 10, end_frame: 22, is_hold: true, label: "Hold".into() });
        assert_eq!(clips[2], CameraClipSpan { start_frame: 22, end_frame: 30, is_hold: false, label: "Zoom 1.8x".into() });
        assert_eq!(clips[3], CameraClipSpan { start_frame: 30, end_frame: 34, is_hold: true, label: "Hold".into() });
        assert_eq!(clips[4], CameraClipSpan { start_frame: 34, end_frame: 42, is_hold: false, label: "Roll 360".into() });
    }

    #[test]
    fn post_fx_tab_docking_presets_auto_master_enable_and_220px_render() {
        // 1. Docking lifecycle: cameraSettings opens all 4 tabs including cameraPostFx, and cameraPostFx opens/toggles/closes cleanly.
        let mut app = crate::PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.last_canvas_rect = Rect::from_min_size(pos2(0.0, 24.0), vec2(1200.0, 720.0));

        app.run("window.panel.cameraSettings", json!({ "show": true })).unwrap();
        assert_eq!(crate::panel_docking::checked(&app, "window.panel.cameraSettings"), Some(true));
        for panel_id in ["cameraTransform", "cameraFraming", "cameraShake", "cameraPostFx"] {
            assert_eq!(
                crate::panel_docking::checked(&app, &format!("window.panel.{panel_id}")),
                Some(true),
                "expected {panel_id} to be open when cameraSettings opens"
            );
        }

        app.run("window.panel.cameraSettings", json!({ "show": false })).unwrap();
        assert_eq!(crate::panel_docking::checked(&app, "window.panel.cameraPostFx"), Some(false));

        app.run("window.panel.cameraPostFx", json!({ "show": true })).unwrap();
        assert_eq!(crate::panel_docking::checked(&app, "window.panel.cameraPostFx"), Some(true));
        assert!(crate::panel_docking::is_visible(&app, "window.panel.cameraPostFx"));

        app.run("window.panel.cameraPostFx", json!({})).unwrap();
        assert_eq!(crate::panel_docking::checked(&app, "window.panel.cameraPostFx"), Some(false));

        app.run("window.panel.cameraPostFx", json!({})).unwrap();
        assert_eq!(crate::panel_docking::checked(&app, "window.panel.cameraPostFx"), Some(true));

        app.run("window.panel.cameraPostFx", json!({ "show": false })).unwrap();
        assert_eq!(crate::panel_docking::checked(&app, "window.panel.cameraPostFx"), Some(false));

        // 2. Render paint_camera_post_fx_tab at 220px width and verify preset + Bloom auto-master enable payloads.
        let cam = CameraTrack { enabled: true, ..CameraTrack::default() };
        let tl = Timeline { duration: 12, fps: 24.0, current: 0, camera: Some(cam), ..Timeline::default() };

        struct HarnessState {
            tl: Timeline,
            rename_buf: Option<(u64, String)>,
            captured: Vec<(&'static str, Value)>,
        }

        let mut h = Harness::builder()
            .with_size(vec2(220.0, 560.0))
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
                        active_layer: None,
                        selected_frame_range: None,
                        pose_clipboard: None,
                        ghost_frames: false,
                        drag_to_frame: false,
                        pip_monitor: false,
                        stretch_factor: 1.5,
                        post_fx_live_preview: None,
                        camera_fx_live_preview: None,
                        default_tangent: CameraInterp::Auto,
                    };
                    let mut res = CameraMenuResult::default();
                    paint_camera_post_fx_tab(ui, &t, &state, &mut st.rename_buf, &mut res);
                    st.captured.extend(res.actions);
                },
                HarnessState { tl, rename_buf: None, captured: Vec::new() },
            );
        crate::PhotocraftApp::setup_context(&h.ctx, crate::theme::ThemeKind::ALL[0]);
        h.run_steps(2);

        h.get_by_label("Anime Glow").click();
        h.run_steps(1);
        let (_, preset_params) = h
            .state()
            .captured
            .iter()
            .find(|(cmd, _)| *cmd == "animation.camera.setPostFx")
            .expect("clicking Anime Glow should queue animation.camera.setPostFx");
        assert_eq!(preset_params.get("preset").and_then(Value::as_str), Some("animeGlow"));

        h.state_mut().captured.clear();
        h.get_by_label("Enabled").click();
        h.run_steps(1);
        let (_, bloom_params) = h
            .state()
            .captured
            .iter()
            .find(|(cmd, _)| *cmd == "animation.camera.setPostFx")
            .expect("clicking Bloom Enabled should queue animation.camera.setPostFx");
        assert_eq!(bloom_params.get("enabled").and_then(Value::as_bool), Some(true));
        assert_eq!(
            bloom_params.get("bloom").and_then(|b| b.get("enabled")).and_then(Value::as_bool),
            Some(true)
        );
    }

    #[test]
    fn handheld_xy_link_math_and_clamping() {
        // Ratio preserved when X changes.
        let (x, y) = apply_handheld_xy_link(100.0, 50.0, 200.0, 50.0, true);
        assert!((x - 200.0).abs() < 1e-4 && (y - 100.0).abs() < 1e-4, "got ({x}, {y})");

        // Ratio preserved when Y changes.
        let (x, y) = apply_handheld_xy_link(100.0, 50.0, 100.0, 25.0, true);
        assert!((x - 50.0).abs() < 1e-4 && (y - 25.0).abs() < 1e-4, "got ({x}, {y})");

        // Zero baseline mirrors the edited axis.
        let (x, y) = apply_handheld_xy_link(0.0, 0.0, 30.0, 0.0, true);
        assert!((x - 30.0).abs() < 1e-4 && (y - 30.0).abs() < 1e-4, "got ({x}, {y})");
        let (x, y) = apply_handheld_xy_link(0.0, 0.0, 0.0, 45.0, true);
        assert!((x - 45.0).abs() < 1e-4 && (y - 45.0).abs() < 1e-4, "got ({x}, {y})");

        // Clamping edited values to 0..=2000 before applying the linked ratio keeps it exact.
        let (x, y) = apply_handheld_xy_link(100.0, 50.0, 3_000.0, 50.0, true);
        assert!((x - 2_000.0).abs() < 1e-4 && (y - 1_000.0).abs() < 1e-4, "got ({x}, {y})");
        let (x, y) = apply_handheld_xy_link(100.0, 50.0, -50.0, 50.0, true);
        assert!(x.abs() < 1e-4 && y.abs() < 1e-4, "got ({x}, {y})");

        // Non-finite inputs clamp safely to 0.0 without producing NaN.
        for (bx, by, nx, ny, linked) in [
            (f32::NAN, 50.0, 100.0, 50.0, true),
            (100.0, f32::INFINITY, 100.0, 50.0, true),
            (100.0, 50.0, f32::NAN, f32::INFINITY, true),
            (100.0, 50.0, f32::NAN, f32::INFINITY, false),
        ] {
            let (x, y) = apply_handheld_xy_link(bx, by, nx, ny, linked);
            assert!(x.is_finite() && y.is_finite(), "non-finite output ({x}, {y})");
            assert!((0.0..=2_000.0).contains(&x) && (0.0..=2_000.0).contains(&y), "out of range ({x}, {y})");
        }

        // Unlinked channels clamp independently.
        let (x, y) = apply_handheld_xy_link(100.0, 50.0, -10.0, 3_000.0, false);
        assert!(x.abs() < 1e-4 && (y - 2_000.0).abs() < 1e-4, "got ({x}, {y})");
    }

    #[test]
    fn post_fx_diamond_keys_resting_preview_and_handheld_preserves_static_xy() {
        use photocraft_doc::motion::ScalarKey;
        use photocraft_doc::CameraFxChannelId;

        let mut cam = CameraTrack { id: photocraft_doc::CameraId(11), ..Default::default() };
        cam.post_fx.enabled = true;
        cam.post_fx.bloom.enabled = true;
        cam.set_fx_key(CameraFxChannelId::BloomIntensity, ScalarKey { frame: 0, value: 0.2, ..ScalarKey::default() });
        cam.set_fx_key(CameraFxChannelId::BloomIntensity, ScalarKey { frame: 10, value: 0.8, ..ScalarKey::default() });

        let fx_ctx = FxUiCtx {
            cur: 5,
            auto_key: false,
            default_tangent: CameraInterp::Auto,
            fx_live: Some(crate::canvas::camera_overlay::CameraFxLivePreview {
                camera_id: cam.id.0,
                frame: 5,
                channel: CameraFxChannelId::BloomIntensity,
                value: 2.25,
                dragging: false,
            }),
        };
        let mut res = CameraMenuResult::default();
        apply_fx_diamond_and_action(
            &cam,
            fx_ctx,
            CameraFxChannelId::BloomIntensity,
            0.5,
            DragAction::Idle,
            true,
            |pf, v| pf.bloom.intensity = v,
            |v| json!({ "cameraId": cam.id.0, "bloom": { "intensity": v } }),
            &mut res,
        );
        assert_eq!(res.actions.len(), 1);
        assert_eq!(res.actions[0].0, "animation.camera.fx.setKey");
        assert!((res.actions[0].1["value"].as_f64().unwrap() - 2.25).abs() < 1e-4);

        // Editing Handheld freq while HandheldXAmp is keyed must not overwrite static x_amp/y_amp.
        let mut hh_cam = CameraTrack { id: photocraft_doc::CameraId(12), ..Default::default() };
        hh_cam.handheld.enabled = true;
        hh_cam.handheld.x_amp = 10.0;
        hh_cam.handheld.y_amp = 20.0;
        hh_cam.handheld.freq = 2.0;
        hh_cam.set_fx_key(CameraFxChannelId::HandheldXAmp, ScalarKey { frame: 0, value: 40.0, ..ScalarKey::default() });

        let eval_hh = hh_cam.eval_handheld_at_f64(0.0);
        let mut draft_static = hh_cam.handheld;
        let act_freq = HandheldFieldActions {
            x_amp: DragAction::Idle,
            toggle_link: false,
            y_amp: DragAction::Idle,
            freq: DragAction::Committed(4.5),
            rot: DragAction::Idle,
            smooth: DragAction::Idle,
            seed: DragAction::Idle,
        };
        let hh_ctx = FxUiCtx { cur: 0, auto_key: true, default_tangent: CameraInterp::Auto, fx_live: None };
        let mut hh_res = CameraMenuResult::default();
        assert!(!apply_handheld_xy_actions(&hh_cam, hh_ctx, &eval_hh, &mut draft_static, act_freq.x_amp, act_freq.y_amp, false, &mut hh_res));
        assert!(apply_handheld_field_commits(&mut draft_static, &act_freq));
        assert!((draft_static.x_amp - 10.0).abs() < 1e-4, "static x_amp must be preserved");
        assert!((draft_static.y_amp - 20.0).abs() < 1e-4, "static y_amp must be preserved");
        assert!((draft_static.freq - 4.5).abs() < 1e-4);

        // Link X/Y across keyed X (40) and static Y (20): editing X to 80 keys X=80 and updates static Y=40.
        let mut link_static = hh_cam.handheld;
        let mut link_res = CameraMenuResult::default();
        let dirty = apply_handheld_xy_actions(
            &hh_cam,
            hh_ctx,
            &eval_hh,
            &mut link_static,
            DragAction::Committed(80.0),
            DragAction::Idle,
            true,
            &mut link_res,
        );
        assert!(dirty, "static Y must be marked dirty for setHandheld commit");
        assert!((link_static.x_amp - 10.0).abs() < 1e-4, "static X must remain untouched while keyed");
        assert!((link_static.y_amp - 40.0).abs() < 1e-4, "linked static Y must scale to 40.0");
        assert_eq!(link_res.actions.len(), 1);
        assert_eq!(link_res.actions[0].0, "animation.camera.fx.setKey");
        assert_eq!(link_res.actions[0].1["channel"], "handheldXAmp");
        assert!((link_res.actions[0].1["value"].as_f64().unwrap() - 80.0).abs() < 1e-4);
    }

    #[test]
    fn static_camera_and_flat_default_tangent_update_only_changed_channels() {
        let flat = CameraInterp::Bezier { cp1: [0.33, 0.0], cp2: [0.67, 1.0] };
        let flat_json = camera_interp_json(flat);
        assert_eq!(flat_json, json!({ "bezier": { "cp1": [0.33_f32, 0.0_f32], "cp2": [0.67_f32, 1.0_f32] } }));

        let mut app = crate::PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({ "width": 320, "height": 180 })).expect("new doc");
        app.run("timeline.create", json!({ "duration": 24, "fps": 24.0 })).expect("timeline");
        app.run("animation.camera.enable", json!({ "enabled": true })).expect("camera");

        let static_cam = app.session.active().unwrap().doc.active_camera().unwrap().clone();

        // (b) Static camera + Auto-Key OFF: changed X/Y routes to animation.camera.setStaticPose (not Err preview).
        let pan_pose = CameraPose { x: 25.0, y: -15.0, zoom: 1.0, rotation: 0.0 };
        let (cmd_static, params_static) =
            apply_pose_update_action(&static_cam, 0, 24.0, false, flat, pan_pose).expect("static camera must update base pose");
        assert_eq!(cmd_static, "animation.camera.setStaticPose");
        let obj_s = params_static.as_object().expect("object");
        assert!(obj_s.contains_key("x") && obj_s.contains_key("y"));
        assert!(!obj_s.contains_key("zoom") && !obj_s.contains_key("rotation"));
        app.run(cmd_static, params_static).expect("setStaticPose executes cleanly");

        // (c) Auto-Key ON: changed Zoom ONLY routes to animation.camera.setChannelKey with channels:{zoom} + Flat Bezier.
        let cam_after_pan = app.session.active().unwrap().doc.active_camera().unwrap().clone();
        let zoom_pose = CameraPose { zoom: 1.75, ..pan_pose };
        let (cmd_key, params_key) =
            apply_pose_update_action(&cam_after_pan, 3, 24.0, true, flat, zoom_pose).expect("auto-key must emit setChannelKey");
        assert_eq!(cmd_key, "animation.camera.setChannelKey");
        let chs = params_key["channels"].as_object().expect("channels map");
        assert_eq!(chs.len(), 1);
        assert!(chs.contains_key("zoom"));
        assert_eq!(params_key["interp"], flat_json);
        assert_eq!(params_key["interpNewOnly"], true);

        // (a) Execute through engine and verify Flat Bezier is stored on Zoom only without touching X/Y/Rotation.
        app.run(cmd_key, params_key).expect("setChannelKey accepts Flat Bezier JSON");
        let cam_final = app.session.active().unwrap().doc.active_camera().unwrap();
        let kz = cam_final
            .channel_track(photocraft_doc::CameraTransformChannelId::Zoom)
            .expect("zoom track")
            .key_at(3)
            .copied()
            .expect("zoom key at F3");
        assert!((kz.value - 1.75).abs() < 1e-4);
        assert_eq!(kz.interp, flat);
        assert!(cam_final.channel_track(photocraft_doc::CameraTransformChannelId::X).is_none());
        assert!(cam_final.channel_track(photocraft_doc::CameraTransformChannelId::Y).is_none());
        assert!(cam_final.channel_track(photocraft_doc::CameraTransformChannelId::Rotation).is_none());
    }
}
