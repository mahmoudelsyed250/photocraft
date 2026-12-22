//! Dockable and floating 2D/2.5D Camera Monitor panel with live composed preview,
//! Pick Focus depth eyedropper, Value Check, Flip H, safe guides, and mini transport.

use egui::{Color32, CornerRadius, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, pos2, vec2};
use photocraft_doc::{CameraDepthPose, CameraId, CameraPose, CameraSafeGuides, CameraTrack, Document, Layer, LayerContent};
use photocraft_geom::{Point, Size};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::PhotocraftApp;
use crate::canvas::camera_overlay::{
    self, CameraPreviewRequest, MAX_LIVE_PREVIEW_SIDE_PAUSED, MAX_LIVE_PREVIEW_SIDE_PLAYING,
};
use crate::theme::Tokens;

const TRANSPORT_BAR_H: f32 = 26.0;
const MIN_MONITOR_ZOOM: f32 = 0.05;
const MAX_MONITOR_ZOOM: f32 = 16.0;
const MAX_PAN_PTS: f32 = 4000.0;

/// Render resolution mode for the Camera Monitor preview texture.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum CameraMonitorResMode {
    #[default]
    Auto,
    Half,
    Full,
}

impl CameraMonitorResMode {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Half => "1/2",
            Self::Full => "Full",
        }
    }
}

/// Independent viewport zoom mode for the Camera Monitor (never mutates camera keyframes).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum CameraMonitorZoomMode {
    #[default]
    Fit,
    Percent100,
    Custom(f32),
}

fn default_true() -> bool {
    true
}

/// Persistent UI state for the dockable/floating Camera Monitor panel.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct CameraMonitorUiState {
    pub pinned_camera_id: Option<u64>,
    pub pick_focus_active: bool,
    pub value_check: bool,
    pub flip_h: bool,
    #[serde(default = "default_true")]
    pub show_guides: bool,
    pub res_mode: CameraMonitorResMode,
    pub zoom_mode: CameraMonitorZoomMode,
    pub pan_pts: [f32; 2],
}

impl Default for CameraMonitorUiState {
    fn default() -> Self {
        Self {
            pinned_camera_id: None,
            pick_focus_active: false,
            value_check: false,
            flip_h: false,
            show_guides: true,
            res_mode: CameraMonitorResMode::Auto,
            zoom_mode: CameraMonitorZoomMode::Fit,
            pan_pts: [0.0, 0.0],
        }
    }
}

#[derive(Default)]
struct CameraMonitorCollect {
    set_pinned_camera: Option<Option<u64>>,
    toggle_pin_current: bool,
    toggle_pick_focus: bool,
    cancel_pick_focus: bool,
    toggle_value_check: bool,
    toggle_flip_h: bool,
    toggle_guides: bool,
    set_res_mode: Option<CameraMonitorResMode>,
    set_zoom_mode: Option<CameraMonitorZoomMode>,
    zoom_step: Option<f32>,
    reset_view: bool,
    pan_delta: Option<[f32; 2]>,
    picked_focus_z: Option<(u64, usize, f32)>,
    prev_frame: bool,
    toggle_play: bool,
    next_frame: bool,
}

struct MonitorSnapshot {
    idx: usize,
    cam_id: CameraId,
    cam_name: String,
    out_spec: Size,
    multiplane_enabled: bool,
    dof_enabled: bool,
    safe_guides: CameraSafeGuides,
    depth_pose: CameraDepthPose,
    frame: usize,
    duration: usize,
    fps: f32,
    tracks: Vec<(u64, String)>,
    playing: bool,
    stale_pin: bool,
}

struct DisplayLayout {
    display_rect: Rect,
    zoom_factor: f32,
    zoomed_past_fit: bool,
}

/// Computes target preview pixel dimensions respecting resolution mode, playback caps, and aspect ratio.
#[cfg(test)]
pub(crate) fn compute_monitor_render_size(
    out_spec: Size,
    display_rect: Rect,
    ppp: f32,
    res_mode: CameraMonitorResMode,
    playing: bool,
) -> (u32, u32) {
    compute_monitor_render_size_with_divisor(out_spec, display_rect, ppp, res_mode, playing, 1)
}

/// Computes target preview pixel dimensions, also scaling `Auto` and `Half` modes by `preview_divisor`
/// during active motion (playback or scrubbing) while keeping `Full` mode at the full cap.
pub(crate) fn compute_monitor_render_size_with_divisor(
    out_spec: Size,
    display_rect: Rect,
    ppp: f32,
    res_mode: CameraMonitorResMode,
    active_motion: bool,
    preview_divisor: u8,
) -> (u32, u32) {
    let spec_w = out_spec.width.max(1);
    let spec_h = out_spec.height.max(1);
    let max_side = if active_motion { MAX_LIVE_PREVIEW_SIDE_PLAYING } else { MAX_LIVE_PREVIEW_SIDE_PAUSED };
    let cap_scale = (f64::from(max_side) / f64::from(spec_w.max(spec_h))).min(1.0);

    let auto_dims = || -> (u32, u32) {
        let safe_ppp = if ppp.is_finite() && ppp > 0.0 { ppp } else { 1.0 };
        let disp_w = f64::from((display_rect.width().max(1.0) * safe_ppp).round().max(16.0));
        let disp_h = f64::from((display_rect.height().max(1.0) * safe_ppp).round().max(16.0));
        let fit_scale = (disp_w / f64::from(spec_w)).min(disp_h / f64::from(spec_h)).min(1.0);
        let s = fit_scale.min(cap_scale);
        let w = ((f64::from(spec_w) * s).round() as u32).clamp(16, max_side);
        let h = ((f64::from(spec_h) * s).round() as u32).clamp(16, max_side);
        (w, h)
    };

    let (w, h) = match res_mode {
        CameraMonitorResMode::Auto => auto_dims(),
        CameraMonitorResMode::Half => {
            let (aw, ah) = auto_dims();
            let hw = ((f64::from(aw) * 0.5).round() as u32).max(16);
            let hh = ((f64::from(ah) * 0.5).round() as u32).max(16);
            (hw, hh)
        }
        CameraMonitorResMode::Full => {
            let w = ((f64::from(spec_w) * cap_scale).round() as u32).clamp(16, max_side);
            let h = ((f64::from(spec_h) * cap_scale).round() as u32).clamp(16, max_side);
            (w, h)
        }
    };
    if active_motion && preview_divisor > 1 && res_mode != CameraMonitorResMode::Full {
        let div = u32::from(photocraft_engine::linked_seq_cache::normalize_divisor(preview_divisor));
        ((w / div).max(16), (h / div).max(16))
    } else {
        (w, h)
    }
}

/// Converts a pointer position inside `rect` into normalized `(u, v)` in `[0.0, 1.0]`, accounting for `flip_h`.
pub(crate) fn normalized_uv_in_rect(rect: Rect, pos: Pos2, flip_h: bool) -> (f32, f32) {
    let raw_u = ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0);
    let u = if flip_h { 1.0 - raw_u } else { raw_u };
    let v = ((pos.y - rect.top()) / rect.height().max(1.0)).clamp(0.0, 1.0);
    (u, v)
}

struct FocusPickCtx<'a> {
    doc: &'a Document,
    cam: &'a CameraTrack,
    base_pose: CameraPose,
    depth_pose: CameraDepthPose,
    out_size: Size,
    vp_pt: Point,
}

fn layer_hit_at_doc_pixel(doc: &Document, layer: &Layer, lx: i32, ly: i32) -> bool {
    match &layer.content {
        LayerContent::Raster(surf) => {
            let in_doc = (0..doc.size.width as i32).contains(&lx) && (0..doc.size.height as i32).contains(&ly);
            in_doc && surf.rgba(lx, ly)[3] > 0.01
        }
        LayerContent::Fill(_) => (0..doc.size.width as i32).contains(&lx) && (0..doc.size.height as i32).contains(&ly),
        LayerContent::Text(_) | LayerContent::Shape(_) | LayerContent::Smart(_) => {
            if let Some(surf) = layer.surface() {
                photocraft_compose::bounds::content_bounds(surf).contains(lx, ly)
            } else {
                photocraft_engine::transform_cmds::transform_frame(doc, layer).contains(lx, ly)
            }
        }
        LayerContent::Group(_) | LayerContent::Adjustment(_) => false,
    }
}

fn collect_focus_candidates<'a>(
    layers: &'a [Layer],
    parent_opacity: f32,
    depth: usize,
    next_order: &mut usize,
    out: &mut Vec<(&'a Layer, usize)>,
) {
    if depth > photocraft_doc::MAX_GROUP_DEPTH {
        return;
    }
    for layer in layers.iter().rev() {
        let eff_opacity = parent_opacity * layer.opacity;
        if !layer.visible || layer.ignore_camera || eff_opacity <= 0.001 {
            continue;
        }
        match &layer.content {
            LayerContent::Group(group) => {
                collect_focus_candidates(&group.children, eff_opacity, depth + 1, next_order, out);
            }
            LayerContent::Adjustment(_) => {}
            _ => {
                let order = *next_order;
                *next_order += 1;
                out.push((layer, order));
            }
        }
    }
}

fn walk_layers_for_focus_z(layers: &[Layer], ctx: &FocusPickCtx<'_>) -> Option<f32> {
    let mut candidates: Vec<(&Layer, usize)> = Vec::new();
    let mut next_order = 0usize;
    collect_focus_candidates(layers, 1.0, 0, &mut next_order, &mut candidates);
    candidates.sort_by(|a, b| a.0.z_depth.total_cmp(&b.0.z_depth).then_with(|| a.1.cmp(&b.1)));

    let doc_w = ctx.doc.size.width as f32;
    for (layer, _) in candidates {
        let proj = ctx.cam.multiplane.project_layer(doc_w, layer.z_depth, layer.maintain_size, ctx.depth_pose);
        if !proj.visible || proj.scale <= 1e-4 {
            continue;
        }
        let scale_safe = proj.scale.max(1e-4);
        let pan_ratio = proj.parallax_factor / scale_safe;
        let eff_zoom = (ctx.base_pose.zoom * proj.scale).clamp(1e-4, 200.0);
        let effective_pose = CameraPose {
            x: ctx.base_pose.x * pan_ratio,
            y: ctx.base_pose.y * pan_ratio,
            zoom: eff_zoom,
            rotation: ctx.base_pose.rotation,
        };
        let doc_pt = effective_pose.doc_from_viewport_affine(ctx.doc.size, ctx.out_size).apply(ctx.vp_pt);
        if !doc_pt.x.is_finite() || !doc_pt.y.is_finite() {
            continue;
        }
        let lx = doc_pt.x.floor() as i32;
        let ly = doc_pt.y.floor() as i32;
        if layer_hit_at_doc_pixel(ctx.doc, layer, lx, ly) {
            return Some(layer.z_depth);
        }
    }
    None
}

/// Picks the `z_depth` of the nearest visible non-HUD layer hit at normalized monitor UV `(u, v)`,
/// honoring an optional live `depth_override`.
pub(crate) fn pick_focus_z_at_uv_with_depth(
    doc: &Document,
    cam: &CameraTrack,
    frame: usize,
    fps: f32,
    u: f32,
    v: f32,
    depth_override: Option<CameraDepthPose>,
) -> Option<f32> {
    if !u.is_finite() || !v.is_finite() {
        return None;
    }
    let resolved = doc.frame_at(frame);
    let frame_doc = resolved.doc();
    let out_size = cam.output_size(frame_doc.size);
    let base_pose = if cam.enabled { cam.eval_final_at(frame, fps) } else { CameraPose::default() };
    let depth_pose = depth_override.unwrap_or_else(|| cam.multiplane.eval_depth_at(frame));
    let vp_pt = Point::new(
        f64::from(u.clamp(0.0, 1.0)) * f64::from(out_size.width.max(1)),
        f64::from(v.clamp(0.0, 1.0)) * f64::from(out_size.height.max(1)),
    );
    let ctx = FocusPickCtx { doc: frame_doc, cam, base_pose, depth_pose, out_size, vp_pt };
    walk_layers_for_focus_z(&frame_doc.layers, &ctx)
}

/// Picks the `z_depth` of the nearest visible non-HUD layer hit at normalized monitor UV `(u, v)`.
#[cfg(test)]
pub(crate) fn pick_focus_z_at_uv(
    doc: &Document,
    cam: &CameraTrack,
    frame: usize,
    fps: f32,
    u: f32,
    v: f32,
) -> Option<f32> {
    pick_focus_z_at_uv_with_depth(doc, cam, frame, fps, u, v, None)
}

fn build_monitor_snapshot(app: &PhotocraftApp, ctx: &egui::Context) -> Result<MonitorSnapshot, &'static str> {
    let idx = app.session.active_index().ok_or("No document")?;
    let st = app.session.documents().get(idx).ok_or("No document")?;
    let doc = &st.doc;
    let tl = doc.timeline.as_ref().ok_or("Create a timeline to use Camera Monitor.")?;
    let frame = tl.current;

    let mut tracks: Vec<(u64, String)> = Vec::new();
    if let Some(rig) = &doc.cameras {
        for tr in &rig.tracks {
            tracks.push((tr.id.0, tr.name.clone()));
        }
    } else if let Some(cam) = &tl.camera {
        tracks.push((cam.id.0, cam.name.clone()));
    }

    let pinned_id = app.ui.timeline.camera_monitor_ui.pinned_camera_id;
    let pinned_cam = pinned_id.and_then(|pid| {
        doc.cameras
            .as_ref()
            .and_then(|r| r.camera(CameraId(pid)))
            .or_else(|| tl.camera.as_ref().filter(|c| c.id.0 == pid))
    });
    let stale_pin = pinned_id.is_some() && pinned_cam.is_none();
    let cam = pinned_cam
        .or_else(|| camera_overlay::active_camera_for_preview(doc, frame))
        .or_else(|| doc.cameras.as_ref().and_then(|r| r.tracks.first()))
        .ok_or("Add a 2D Camera to preview in Camera Monitor.")?;

    let mut safe_guides = cam.safe_guides;
    safe_guides.matte_opacity = crate::panels::timeline_camera::effective_matte_opacity(ctx, cam);

    Ok(MonitorSnapshot {
        idx,
        cam_id: cam.id,
        cam_name: cam.name.clone(),
        out_spec: cam.output_size(doc.size),
        multiplane_enabled: cam.multiplane.enabled,
        dof_enabled: cam.multiplane.dof.enabled,
        safe_guides,
        depth_pose: camera_overlay::effective_depth_pose(app, cam, frame),
        frame,
        duration: tl.duration,
        fps: tl.fps,
        tracks,
        playing: app.ui.timeline.playing,
        stale_pin,
    })
}

fn compute_display_layout(
    viewport_rect: Rect,
    out_spec: Size,
    ppp: f32,
    zoom_mode: CameraMonitorZoomMode,
    pan_pts: [f32; 2],
) -> DisplayLayout {
    let ow = out_spec.width.max(1) as f32;
    let oh = out_spec.height.max(1) as f32;
    let safe_ppp = if ppp.is_finite() && ppp > 0.0 { ppp } else { 1.0 };
    let fit_pts_per_px = (viewport_rect.width() / ow).min(viewport_rect.height() / oh).max(1e-4);
    let fit_zoom = (fit_pts_per_px * safe_ppp).clamp(MIN_MONITOR_ZOOM, MAX_MONITOR_ZOOM);

    let zoom_factor = match zoom_mode {
        CameraMonitorZoomMode::Fit => fit_zoom,
        CameraMonitorZoomMode::Percent100 => 1.0,
        CameraMonitorZoomMode::Custom(z) => {
            if z.is_finite() {
                z.clamp(MIN_MONITOR_ZOOM, MAX_MONITOR_ZOOM)
            } else {
                fit_zoom
            }
        }
    };
    let pts_per_px = zoom_factor / safe_ppp;
    let disp_size = vec2((ow * pts_per_px).max(4.0), (oh * pts_per_px).max(4.0));
    let pan = if matches!(zoom_mode, CameraMonitorZoomMode::Fit) {
        egui::Vec2::ZERO
    } else {
        let px = if pan_pts[0].is_finite() { pan_pts[0].clamp(-MAX_PAN_PTS, MAX_PAN_PTS) } else { 0.0 };
        let py = if pan_pts[1].is_finite() { pan_pts[1].clamp(-MAX_PAN_PTS, MAX_PAN_PTS) } else { 0.0 };
        vec2(px, py)
    };
    let display_rect = Rect::from_center_size(viewport_rect.center() + pan, disp_size);
    let zoomed_past_fit = disp_size.x > viewport_rect.width() + 1.0 || disp_size.y > viewport_rect.height() + 1.0;
    DisplayLayout { display_rect, zoom_factor, zoomed_past_fit }
}

fn paint_source_and_tools_row(
    ui: &mut egui::Ui,
    snap: &MonitorSnapshot,
    state: &CameraMonitorUiState,
    out: &mut CameraMonitorCollect,
) {
    let selected_label = match state.pinned_camera_id {
        None => tl!("Active Cut").to_string(),
        Some(_) => snap.cam_name.clone(),
    };
    craft_ui::ComboBox::from_id_salt(egui::Id::unique("cam-monitor-source"))
        .width(92.0)
        .selected_text(selected_label)
        .show_ui(ui, |ui| {
            if ui.selectable_label(state.pinned_camera_id.is_none(), tl!("Active Cut")).clicked() {
                out.set_pinned_camera = Some(None);
            }
            for (tid, tname) in &snap.tracks {
                if ui.selectable_label(state.pinned_camera_id == Some(*tid), tname).clicked() {
                    out.set_pinned_camera = Some(Some(*tid));
                }
            }
        });

    let pinned = state.pinned_camera_id.is_some();
    let pin_label = if pinned { tl!("Unpin camera") } else { tl!("Pin active camera") };
    if crate::icons::button(ui, "pin", 20.0, pinned, pin_label).clicked() {
        out.toggle_pin_current = true;
    }

    let can_pick = snap.multiplane_enabled && snap.dof_enabled;
    let pick_on = can_pick && state.pick_focus_active;
    let pick_resp = ui
        .add_enabled_ui(can_pick, |ui| crate::icons::button(ui, "pipette", 20.0, pick_on, tl!("Pick Focus depth")))
        .inner;
    if pick_resp.clicked() {
        out.toggle_pick_focus = true;
    }
    if !can_pick {
        pick_resp.on_disabled_hover_text(tl!("Enable Multiplane 2.5D and Depth of Field to pick focus depth"));
    }

    if crate::icons::button(ui, "contrast", 20.0, state.value_check, tl!("Value Check grayscale")).clicked() {
        out.toggle_value_check = true;
    }
    if crate::icons::button(ui, "arrow-left-right", 20.0, state.flip_h, tl!("Flip monitor horizontally")).clicked() {
        out.toggle_flip_h = true;
    }
    if crate::icons::button(ui, "grid-3x3", 20.0, state.show_guides, tl!("Toggle camera safe guides")).clicked() {
        out.toggle_guides = true;
    }
}

fn paint_res_and_zoom_row(
    ui: &mut egui::Ui,
    t: &Tokens,
    state: &CameraMonitorUiState,
    zoom_pct: f32,
    out: &mut CameraMonitorCollect,
) {
    craft_ui::ComboBox::from_id_salt(egui::Id::unique("cam-monitor-res"))
        .width(50.0)
        .selected_text(state.res_mode.label())
        .show_ui(ui, |ui| {
            for mode in [CameraMonitorResMode::Auto, CameraMonitorResMode::Half, CameraMonitorResMode::Full] {
                if ui.selectable_label(state.res_mode == mode, mode.label()).clicked() {
                    out.set_res_mode = Some(mode);
                }
            }
        });

    if crate::icons::button(ui, "zoom-out", 20.0, false, tl!("Monitor Zoom Out")).clicked() {
        out.zoom_step = Some(1.0 / 1.25);
    }
    let fit_active = matches!(state.zoom_mode, CameraMonitorZoomMode::Fit);
    if crate::icons::button(ui, "maximize-2", 20.0, fit_active, tl!("Fit camera monitor")).clicked() {
        out.set_zoom_mode = Some(CameraMonitorZoomMode::Fit);
    }
    let p100_active = matches!(state.zoom_mode, CameraMonitorZoomMode::Percent100);
    let p100_btn = egui::Button::new(RichText::new("100%").size(10.0).color(if p100_active { t.primary_text } else { t.text }))
        .fill(if p100_active { t.accent } else { t.field })
        .corner_radius(CornerRadius::from(3.0))
        .min_size(vec2(34.0, 20.0));
    let p100_resp = ui.add(p100_btn);
    p100_resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, tl!("Monitor 100% zoom")));
    if p100_resp.on_hover_text(tl!("Set monitor zoom to 100%")).clicked() {
        out.set_zoom_mode = Some(CameraMonitorZoomMode::Percent100);
    }
    if crate::icons::button(ui, "zoom-in", 20.0, false, tl!("Monitor Zoom In")).clicked() {
        out.zoom_step = Some(1.25);
    }
    ui.label(RichText::new(format!("{:.0}%", zoom_pct.round())).size(10.0).monospace().color(t.text_dim));
}

fn paint_monitor_toolbar(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &MonitorSnapshot,
    state: &CameraMonitorUiState,
    zoom_pct: f32,
    out: &mut CameraMonitorCollect,
) {
    ui.scope(|ui| {
        ui.spacing_mut().item_spacing = vec2(3.0, 3.0);
        ui.horizontal_wrapped(|ui| {
            paint_source_and_tools_row(ui, snap, state, out);
            paint_res_and_zoom_row(ui, t, state, zoom_pct, out);
        });
    });
}

fn paint_monitor_transport(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &MonitorSnapshot,
    preview_src: Option<camera_overlay::CameraPreviewSource>,
    out: &mut CameraMonitorCollect,
) {
    ui.scope(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 2.0);
        ui.horizontal_wrapped(|ui| {
            if crate::icons::button(ui, "chevron-left", 20.0, false, tl!("Monitor previous frame")).clicked() {
                out.prev_frame = true;
            }
            let (play_icon, play_lbl) = if snap.playing {
                ("pause", tl!("Monitor pause"))
            } else {
                ("play", tl!("Monitor play"))
            };
            if crate::icons::button(ui, play_icon, 20.0, snap.playing, play_lbl).clicked() {
                out.toggle_play = true;
            }
            if crate::icons::button(ui, "chevron-right", 20.0, false, tl!("Monitor next frame")).clicked() {
                out.next_frame = true;
            }
            let total = snap.duration.max(1);
            ui.label(
                RichText::new(format!("F {}/{}", snap.frame + 1, total))
                    .size(10.5)
                    .monospace()
                    .color(t.text),
            );
            if snap.multiplane_enabled {
                ui.label(
                    RichText::new(format!("Z {:.0} | F {:.0}", snap.depth_pose.cam_z, snap.depth_pose.focus_z))
                        .size(10.0)
                        .monospace()
                        .color(t.text_dim),
                );
            }
            if let Some(src) = preview_src {
                let (label, color) = match src {
                    camera_overlay::CameraPreviewSource::GpuCached => ("GPU CACHE", t.accent_text),
                    camera_overlay::CameraPreviewSource::GpuLive => ("GPU", t.accent_text),
                    camera_overlay::CameraPreviewSource::Cpu => ("CPU", t.warning),
                };
                ui.label(RichText::new(label).size(9.5).monospace().color(color));
            }
        });
    });
}

fn handle_viewport_interactions(
    app: &PhotocraftApp,
    ui: &egui::Ui,
    resp: &egui::Response,
    layout: &DisplayLayout,
    snap: &MonitorSnapshot,
    state: &CameraMonitorUiState,
    out: &mut CameraMonitorCollect,
) {
    let pick_active = snap.multiplane_enabled && snap.dof_enabled && state.pick_focus_active;
    if pick_active && (resp.hovered() || resp.has_focus()) && ui.ctx().input(|i| i.key_pressed(egui::Key::Escape)) {
        out.cancel_pick_focus = true;
    }
    if resp.hovered() {
        let zoom_delta = ui.ctx().input(|i| i.zoom_delta());
        if zoom_delta.is_finite() && (zoom_delta - 1.0).abs() > 1e-4 {
            out.zoom_step = Some(zoom_delta);
        }
    }
    if resp.double_clicked() {
        out.reset_view = true;
    }
    let middle_pan = resp.dragged_by(egui::PointerButton::Middle);
    let primary_pan = !pick_active && layout.zoomed_past_fit && resp.dragged_by(egui::PointerButton::Primary);
    if middle_pan || primary_pan {
        let delta = resp.drag_delta();
        if delta.length_sq() > 0.0 {
            out.pan_delta = Some([delta.x, delta.y]);
        }
        ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
    } else if pick_active && resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
    }

    if pick_active
        && resp.clicked_by(egui::PointerButton::Primary)
        && let Some(pos) = resp.interact_pointer_pos()
        && layout.display_rect.contains(pos)
        && let Some(st) = app.session.documents().get(snap.idx)
        && let Some(cam) = st
            .doc
            .cameras
            .as_ref()
            .and_then(|r| r.camera(snap.cam_id))
            .or_else(|| camera_overlay::active_camera_for_preview(&st.doc, snap.frame))
    {
        let (u, v) = normalized_uv_in_rect(layout.display_rect, pos, state.flip_h);
        let live_depth = camera_overlay::effective_depth_pose(app, cam, snap.frame);
        if let Some(picked_z) = pick_focus_z_at_uv_with_depth(&st.doc, cam, snap.frame, snap.fps, u, v, Some(live_depth)) {
            out.picked_focus_z = Some((snap.cam_id.0, snap.frame, picked_z));
        }
    }
}

fn apply_monitor_ui_updates(
    ui_state: &mut CameraMonitorUiState,
    collect: &CameraMonitorCollect,
    active_cam_id: u64,
    current_zoom_factor: f32,
) {
    if let Some(pinned) = collect.set_pinned_camera {
        ui_state.pinned_camera_id = pinned;
    }
    if collect.toggle_pin_current {
        ui_state.pinned_camera_id = if ui_state.pinned_camera_id.is_some() { None } else { Some(active_cam_id) };
    }
    if collect.toggle_pick_focus {
        ui_state.pick_focus_active = !ui_state.pick_focus_active;
    }
    if collect.cancel_pick_focus {
        ui_state.pick_focus_active = false;
    }
    if collect.toggle_value_check {
        ui_state.value_check = !ui_state.value_check;
    }
    if collect.toggle_flip_h {
        ui_state.flip_h = !ui_state.flip_h;
    }
    if collect.toggle_guides {
        ui_state.show_guides = !ui_state.show_guides;
    }
    if let Some(res_mode) = collect.set_res_mode {
        ui_state.res_mode = res_mode;
    }
    if let Some(zoom_mode) = collect.set_zoom_mode {
        ui_state.zoom_mode = zoom_mode;
        if matches!(zoom_mode, CameraMonitorZoomMode::Fit) {
            ui_state.pan_pts = [0.0, 0.0];
        }
    }
    if let Some(mul) = collect.zoom_step {
        let next = (current_zoom_factor * mul).clamp(MIN_MONITOR_ZOOM, MAX_MONITOR_ZOOM);
        if next.is_finite() {
            ui_state.zoom_mode = CameraMonitorZoomMode::Custom(next);
        }
    }
    if collect.reset_view {
        ui_state.zoom_mode = CameraMonitorZoomMode::Fit;
        ui_state.pan_pts = [0.0, 0.0];
    }
    if let Some([dx, dy]) = collect.pan_delta {
        ui_state.pan_pts = [
            (ui_state.pan_pts[0] + dx).clamp(-MAX_PAN_PTS, MAX_PAN_PTS),
            (ui_state.pan_pts[1] + dy).clamp(-MAX_PAN_PTS, MAX_PAN_PTS),
        ];
    }
}

fn apply_monitor_collect(
    app: &mut PhotocraftApp,
    ctx: &egui::Context,
    collect: CameraMonitorCollect,
    active_cam_id: u64,
    current_zoom_factor: f32,
) {
    apply_monitor_ui_updates(&mut app.ui.timeline.camera_monitor_ui, &collect, active_cam_id, current_zoom_factor);

    if let Some((cam_id, frame, focus_z)) = collect.picked_focus_z {
        app.ui.timeline.camera_monitor_ui.pick_focus_active = false;
        if let Err(err) = app.run(
            "animation.camera.setDepthKey",
            json!({ "cameraId": cam_id, "frame": frame, "focusZ": focus_z }),
        ) {
            app.ui.status = err;
            app.ui.status_error = true;
        }
    }
    if collect.prev_frame {
        crate::panels::timeline_ui::apply_playback_toggle(app, ctx, true, false, false);
        let _ = app.run("timeline.previousFrame", json!({}));
    }
    if collect.next_frame {
        crate::panels::timeline_ui::apply_playback_toggle(app, ctx, true, false, false);
        let _ = app.run("timeline.nextFrame", json!({}));
    }
    if collect.toggle_play {
        crate::panels::timeline_ui::toggle_playback(app, ctx);
    }
}

/// Dockable and floating Camera Monitor panel body.
pub fn camera_monitor_panel_body(app: &mut PhotocraftApp, ui: &mut egui::Ui) {
    let ctx = ui.ctx().clone();
    let t = Tokens::get(&ctx);
    let snap = match build_monitor_snapshot(app, &ctx) {
        Ok(s) => s,
        Err(msg) => {
            ui.add_space(6.0);
            ui.label(RichText::new(tl!(msg)).color(t.text_dim));
            return;
        }
    };

    if snap.stale_pin {
        app.ui.timeline.camera_monitor_ui.pinned_camera_id = None;
    }
    let can_pick = snap.multiplane_enabled && snap.dof_enabled;
    if !can_pick && app.ui.timeline.camera_monitor_ui.pick_focus_active {
        app.ui.timeline.camera_monitor_ui.pick_focus_active = false;
    }

    let state = app.ui.timeline.camera_monitor_ui.clone();
    let ppp = ctx.pixels_per_point().max(1.0);
    let mut collect = CameraMonitorCollect::default();
    let panel_rect = ui.max_rect();
    if state.pick_focus_active
        && can_pick
        && ui.rect_contains_pointer(panel_rect)
        && ctx.input(|i| i.key_pressed(egui::Key::Escape))
    {
        collect.cancel_pick_focus = true;
    }

    let est_vp_w = ui.available_width().max(8.0);
    let est_vp_h = (ui.available_height() - 56.0).max(8.0);
    let est_layout = compute_display_layout(
        Rect::from_min_size(Pos2::ZERO, vec2(est_vp_w, est_vp_h)),
        snap.out_spec,
        ppp,
        state.zoom_mode,
        state.pan_pts,
    );
    paint_monitor_toolbar(ui, &t, &snap, &state, est_layout.zoom_factor * 100.0, &mut collect);
    ui.add_space(2.0);

    let viewport_h = (ui.available_height() - TRANSPORT_BAR_H - 4.0).max(0.0);
    let (viewport_rect, resp) = ui.allocate_exact_size(vec2(ui.available_width().max(0.0), viewport_h), Sense::click_and_drag());
    if !ui.is_rect_visible(viewport_rect) || viewport_rect.width() < 8.0 || viewport_rect.height() < 8.0 {
        apply_monitor_collect(app, &ctx, collect, snap.cam_id.0, est_layout.zoom_factor);
        return;
    }

    let layout = compute_display_layout(viewport_rect, snap.out_spec, ppp, state.zoom_mode, state.pan_pts);
    handle_viewport_interactions(app, ui, &resp, &layout, &snap, &state, &mut collect);

    let active_motion = snap.playing || camera_overlay::is_camera_scrubbing(app);
    let div = photocraft_engine::linked_seq_cache::preview_divisor();
    let (req_w, req_h) = compute_monitor_render_size_with_divisor(snap.out_spec, layout.display_rect, ppp, state.res_mode, active_motion, div);
    let preview = camera_overlay::ensure_camera_preview_texture_with_source(
        app,
        &CameraPreviewRequest {
            ctx: &ctx,
            idx: snap.idx,
            cam_id: snap.cam_id,
            frame: snap.frame,
            req_w,
            req_h,
            value_check: state.value_check,
            throttle_stroke: true,
        },
    );
    let (tex_id, preview_src) = match preview {
        Some((id, src)) => (Some(id), Some(src)),
        None => (None, None),
    };

    let painter = ui.painter_at(viewport_rect);
    painter.rect_filled(viewport_rect, CornerRadius::from(3.0), t.canvas);
    painter.rect_filled(layout.display_rect, CornerRadius::ZERO, t.card);
    if let Some(tid) = tex_id {
        let uv = if state.flip_h {
            Rect::from_min_max(pos2(1.0, 0.0), pos2(0.0, 1.0))
        } else {
            Rect::from_min_max(Pos2::ZERO, pos2(1.0, 1.0))
        };
        painter.image(tid, layout.display_rect, uv, Color32::WHITE);
    }
    if state.show_guides {
        camera_overlay::paint_axis_aligned_safe_guides(&painter, layout.display_rect, snap.safe_guides, &t);
    }
    painter.rect_stroke(layout.display_rect, CornerRadius::ZERO, Stroke::new(1.0, t.card_border), StrokeKind::Inside);
    let frame_border = if can_pick && state.pick_focus_active { t.accent } else { t.card_border };
    painter.rect_stroke(viewport_rect, CornerRadius::from(3.0), Stroke::new(1.0, frame_border), StrokeKind::Inside);

    ui.add_space(2.0);
    paint_monitor_transport(ui, &t, &snap, preview_src, &mut collect);

    apply_monitor_collect(app, &ctx, collect, snap.cam_id.0, layout.zoom_factor);
}

#[cfg(test)]
mod tests {
    use super::*;
    use photocraft_doc::{ColorMode, Layer, SampleType};
    use photocraft_raster::Surface;

    #[test]
    fn compute_monitor_render_size_respects_modes_caps_and_aspect() {
        let hd = Size::new(1920, 1080);
        let disp = Rect::from_min_size(Pos2::ZERO, vec2(800.0, 450.0));

        // Auto matches display * ppp when under caps and out_spec.
        assert_eq!(compute_monitor_render_size(hd, disp, 1.0, CameraMonitorResMode::Auto, false), (800, 450));
        // Half is 50% of Auto target (min 16).
        assert_eq!(compute_monitor_render_size(hd, disp, 1.0, CameraMonitorResMode::Half, false), (400, 225));
        // Full clamps 1920x1080 to paused cap (1600x900) and playing cap (960x540), preserving 16:9 aspect.
        let (fw, fh) = compute_monitor_render_size(hd, disp, 1.0, CameraMonitorResMode::Full, false);
        assert_eq!((fw, fh), (1600, 900));
        let (pw, ph) = compute_monitor_render_size(hd, disp, 1.0, CameraMonitorResMode::Full, true);
        assert_eq!((pw, ph), (960, 540));

        // Auto never exceeds out_spec even with large display and HiDPI ppp.
        let small = Size::new(320, 180);
        assert_eq!(compute_monitor_render_size(small, disp, 2.0, CameraMonitorResMode::Auto, false), (320, 180));

        // Tiny display enforces min 16 on Half mode.
        let tiny = Rect::from_min_size(Pos2::ZERO, vec2(20.0, 20.0));
        let (tw, th) = compute_monitor_render_size(hd, tiny, 1.0, CameraMonitorResMode::Half, false);
        assert!(tw >= 16 && th >= 16);
    }

    #[test]
    fn compute_monitor_render_size_with_divisor_scales_auto_and_half_keeps_full() {
        let hd = Size::new(1920, 1080);
        let disp = Rect::from_min_size(Pos2::ZERO, vec2(800.0, 450.0));

        // Active motion scales Auto and Half by 1/2 and 1/4.
        assert_eq!(compute_monitor_render_size_with_divisor(hd, disp, 1.0, CameraMonitorResMode::Auto, true, 2), (400, 225));
        assert_eq!(compute_monitor_render_size_with_divisor(hd, disp, 1.0, CameraMonitorResMode::Auto, true, 4), (200, 112));
        assert_eq!(compute_monitor_render_size_with_divisor(hd, disp, 1.0, CameraMonitorResMode::Half, true, 2), (200, 112));
        assert_eq!(compute_monitor_render_size_with_divisor(hd, disp, 1.0, CameraMonitorResMode::Half, true, 4), (100, 56));

        // Full mode retains the full motion cap regardless of divisor.
        assert_eq!(compute_monitor_render_size_with_divisor(hd, disp, 1.0, CameraMonitorResMode::Full, true, 2), (960, 540));
        assert_eq!(compute_monitor_render_size_with_divisor(hd, disp, 1.0, CameraMonitorResMode::Full, true, 4), (960, 540));

        // Paused state ignores preview_divisor across all modes.
        assert_eq!(compute_monitor_render_size_with_divisor(hd, disp, 1.0, CameraMonitorResMode::Auto, false, 4), (800, 450));
        assert_eq!(compute_monitor_render_size_with_divisor(hd, disp, 1.0, CameraMonitorResMode::Half, false, 4), (400, 225));
        assert_eq!(compute_monitor_render_size_with_divisor(hd, disp, 1.0, CameraMonitorResMode::Full, false, 4), (1600, 900));
    }

    fn opaque_rect_layer(name: &str, fmt: photocraft_color::PixelFormat, rect: photocraft_geom::Rect, z_depth: f32) -> Layer {
        let mut surf = Surface::new(fmt);
        surf.fill_rect(rect, &[1.0, 0.2, 0.1, 1.0]);
        let mut layer = Layer::new(name, LayerContent::Raster(surf));
        layer.z_depth = z_depth;
        layer
    }

    #[test]
    fn pick_focus_z_at_uv_selects_topmost_opaque_respects_depth_scale_and_flip_h() {
        let size = Size::new(200, 100);
        let mut doc = Document::new("pick-test", size, ColorMode::Rgb, SampleType::U8);
        let fmt = doc.pixel_format();
        doc.layers.clear();
        // Background layer at z = +200 covering entire canvas.
        let bg = opaque_rect_layer("BG", fmt, photocraft_geom::Rect::from_xywh(0, 0, 200, 100), 200.0);
        // Foreground layer at z = -100 covering doc x=[80..120], y=[30..70] (width 40 centered at 100).
        let fg = opaque_rect_layer("FG", fmt, photocraft_geom::Rect::from_xywh(80, 30, 40, 40), -100.0);
        // Left-side accent layer at z = -50 covering doc x=[10..40], y=[20..80].
        let left_obj = opaque_rect_layer("LeftObj", fmt, photocraft_geom::Rect::from_xywh(10, 20, 30, 60), -50.0);
        doc.layers.push(bg);
        doc.layers.push(fg);
        doc.layers.push(left_obj);

        let cam = CameraTrack {
            enabled: true,
            multiplane: photocraft_doc::CameraMultiplane {
                enabled: true,
                focal_length_mm: 35.0,
                ..Default::default()
            },
            ..Default::default()
        };

        // Center (0.5, 0.5) hits topmost FG at z = -100 (left_obj doesn't cover center).
        assert_eq!(pick_focus_z_at_uv(&doc, &cam, 0, 24.0, 0.5, 0.5), Some(-100.0));

        // Verify depth projection scale: FG at z = -100 is closer to camera -> proj.scale > 1.0,
        // so its screen footprint extends past its unprojected doc edge (u = 120/200 = 0.60).
        let depth_pose = cam.multiplane.eval_depth_at(0);
        let fg_proj = cam.multiplane.project_layer(size.width as f32, -100.0, false, depth_pose);
        assert!(fg_proj.scale > 1.2, "expected foreground perspective enlargement, got {}", fg_proj.scale);
        let expanded_u = 0.5 + (20.0 / 200.0) * (fg_proj.scale * 0.9);
        assert!(expanded_u > 0.605, "test point must lie outside unprojected FG edge");
        assert_eq!(pick_focus_z_at_uv(&doc, &cam, 0, 24.0, expanded_u, 0.5), Some(-100.0));

        // Far right side misses FG and hits BG at z = +200.
        assert_eq!(pick_focus_z_at_uv(&doc, &cam, 0, 24.0, 0.9, 0.5), Some(200.0));

        // With flip_h = true, clicking the RIGHT side of the display rect maps to the LEFT side of the doc
        // and hits LeftObj (z = -50).
        let disp = Rect::from_min_size(pos2(0.0, 0.0), vec2(200.0, 100.0));
        let (u_flip, v_flip) = normalized_uv_in_rect(disp, pos2(175.0, 50.0), true);
        assert_eq!(pick_focus_z_at_uv(&doc, &cam, 0, 24.0, u_flip, v_flip), Some(-50.0));
    }

    #[test]
    fn camera_monitor_ui_state_defaults_and_serde_round_trip() {
        let def = CameraMonitorUiState::default();
        assert_eq!(def.pinned_camera_id, None);
        assert!(!def.pick_focus_active);
        assert!(!def.value_check);
        assert!(!def.flip_h);
        assert!(def.show_guides);
        assert_eq!(def.res_mode, CameraMonitorResMode::Auto);
        assert_eq!(def.zoom_mode, CameraMonitorZoomMode::Fit);
        assert_eq!(def.pan_pts, [0.0, 0.0]);

        let from_empty: CameraMonitorUiState = serde_json::from_str("{}").expect("empty object uses defaults");
        assert_eq!(from_empty, def);

        let custom = CameraMonitorUiState {
            pinned_camera_id: Some(7),
            pick_focus_active: true,
            value_check: true,
            flip_h: true,
            show_guides: false,
            res_mode: CameraMonitorResMode::Half,
            zoom_mode: CameraMonitorZoomMode::Custom(1.5),
            pan_pts: [24.0, -12.5],
        };
        let encoded = serde_json::to_string(&custom).expect("serialize monitor state");
        let decoded: CameraMonitorUiState = serde_json::from_str(&encoded).expect("deserialize monitor state");
        assert_eq!(decoded, custom);
    }

    #[test]
    fn pick_focus_z_at_uv_no_parallax_squaring_and_z_order() {
        let size = Size::new(200, 100);
        let mut doc = Document::new("pick-parallax-z", size, ColorMode::Rgb, SampleType::U8);
        let fmt = doc.pixel_format();
        doc.layers.clear();

        // (a) maintain_size = false near layer with pan uses parallax_factor / scale (no squaring).
        // With doc_w = 200 and focal = 36mm, ref_d = 200. At z = -100, scale = 2.0 and parallax_factor = 2.0.
        // With camera pan x = +20, pan_ratio = 2.0 / 2.0 = 1.0 -> viewport center (0.5, 0.5) maps to doc x = 120
        // (old buggy squaring mapped it to doc x = 140).
        let mut near_panned = opaque_rect_layer("NearPanned", fmt, photocraft_geom::Rect::from_xywh(115, 40, 10, 20), -100.0);
        near_panned.maintain_size = false;
        let bg = opaque_rect_layer("BG", fmt, photocraft_geom::Rect::from_xywh(0, 0, 200, 100), 200.0);
        // Place NearPanned LOWER in doc.layers than BG to also exercise front-to-back Z sorting.
        doc.layers.push(near_panned);
        doc.layers.push(bg);

        let cam = CameraTrack {
            enabled: true,
            keys: vec![photocraft_doc::CameraKey {
                frame: 0,
                x: 20.0,
                y: 0.0,
                zoom: 1.0,
                rotation: 0.0,
                ..photocraft_doc::CameraKey::default()
            }],
            multiplane: photocraft_doc::CameraMultiplane {
                enabled: true,
                focal_length_mm: 36.0,
                ..Default::default()
            },
            ..Default::default()
        };

        // Viewport center must hit NearPanned (-100) rather than missing it due to 4x parallax squaring
        // and rather than being occluded by BG (+200) which sits higher in doc.layers.
        assert_eq!(pick_focus_z_at_uv(&doc, &cam, 0, 24.0, 0.5, 0.5), Some(-100.0));

        // (b) Explicit Z-order check without pan: closer negative-Z layer lower in doc.layers beats farther positive-Z layer higher in doc.layers.
        let mut doc_z = Document::new("pick-z-order", size, ColorMode::Rgb, SampleType::U8);
        doc_z.layers.clear();
        let closer_lower = opaque_rect_layer("CloserLower", fmt, photocraft_geom::Rect::from_xywh(50, 20, 100, 60), -120.0);
        let farther_higher = opaque_rect_layer("FartherHigher", fmt, photocraft_geom::Rect::from_xywh(0, 0, 200, 100), 250.0);
        doc_z.layers.push(closer_lower);
        doc_z.layers.push(farther_higher);
        let cam_neutral = CameraTrack {
            enabled: true,
            multiplane: photocraft_doc::CameraMultiplane { enabled: true, focal_length_mm: 36.0, ..Default::default() },
            ..Default::default()
        };
        assert_eq!(pick_focus_z_at_uv(&doc_z, &cam_neutral, 0, 24.0, 0.5, 0.5), Some(-120.0));
    }
}
