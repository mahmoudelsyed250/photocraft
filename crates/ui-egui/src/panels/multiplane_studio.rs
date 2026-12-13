//! Independent dockable/floating 2.5D Multiplane Studio panel:
//! Stage & Lens controls, Depth of Field & Atmospheric Haze controls,
//! and an interactive top-down Overhead Stage Map.

use egui::{Align2, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, pos2, vec2};
use photocraft_doc::camera::{
    CameraDepthPose, CameraMultiplane, DEFAULT_FOCAL_LENGTH_MM, DEFAULT_NEAR_CLIP, FULL_FRAME_SENSOR_MM, MAX_DEPTH_Z,
    MAX_DOF_APERTURE, MAX_DOF_BLUR_RADIUS, MAX_FOCAL_LENGTH_MM, MAX_NEAR_CLIP, MIN_FOCAL_LENGTH_MM, MIN_NEAR_CLIP,
};
use photocraft_doc::{Document, Layer, LayerId};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::canvas::camera_overlay;
use crate::theme::Tokens;

const OVERHEAD_MIN_SPAN: f32 = 200.0;
const OVERHEAD_MIN_PAD: f32 = 120.0;
const OVERHEAD_DEFAULT_MIN_Z: f32 = -500.0;
const OVERHEAD_DEFAULT_MAX_Z: f32 = 900.0;
const OVERHEAD_HIT_HALF_H: f32 = 9.0;
const OVERHEAD_CAM_HIT_R: f32 = 14.0;
const FOCUS_BAND_UI_MAX: f32 = 10_000.0;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MultiplaneUiState {
    pub dist_start_z: f32,
    pub dist_end_z: f32,
    pub dist_selected_only: bool,
    pub dist_maintain_size: bool,
    #[serde(skip)]
    pub overhead_drag_layer: Option<(u64, f32, f32)>,
    #[serde(skip)]
    pub overhead_drag_cam: Option<(f32, f32)>,
    #[serde(skip)]
    pub highlighted_layer_id: Option<u64>,
}

impl Default for MultiplaneUiState {
    fn default() -> Self {
        Self {
            dist_start_z: -400.0,
            dist_end_z: 800.0,
            dist_selected_only: false,
            dist_maintain_size: true,
            overhead_drag_layer: None,
            overhead_drag_cam: None,
            highlighted_layer_id: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct OverheadDepthRange {
    pub min_z: f32,
    pub max_z: f32,
}

impl OverheadDepthRange {
    pub(crate) fn from_samples(samples: &[f32]) -> Self {
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for &v in samples {
            if v.is_finite() {
                let c = v.clamp(-MAX_DEPTH_Z, MAX_DEPTH_Z);
                lo = lo.min(c);
                hi = hi.max(c);
            }
        }
        if !lo.is_finite() || !hi.is_finite() {
            lo = OVERHEAD_DEFAULT_MIN_Z;
            hi = OVERHEAD_DEFAULT_MAX_Z;
        }
        if hi - lo < OVERHEAD_MIN_SPAN {
            let mid = (lo + hi) * 0.5;
            lo = mid - OVERHEAD_MIN_SPAN * 0.5;
            hi = mid + OVERHEAD_MIN_SPAN * 0.5;
        }
        let pad = ((hi - lo) * 0.15).max(OVERHEAD_MIN_PAD);
        let min_z = (lo - pad).clamp(-MAX_DEPTH_Z, MAX_DEPTH_Z - 2.0);
        let max_z = (hi + pad).clamp(min_z + 2.0, MAX_DEPTH_Z);
        Self { min_z, max_z }
    }
}

/// Projects stage Z coordinate to vertical screen Y in `rect` (Near/Camera at bottom, Far at top).
pub(crate) fn overhead_z_to_y(z: f32, range: OverheadDepthRange, rect: Rect) -> f32 {
    let span = range.max_z - range.min_z;
    if !z.is_finite() || !span.is_finite() || span <= 1e-4 || !rect.height().is_finite() || rect.height() <= 1e-4 {
        return rect.center().y;
    }
    let t = (z - range.min_z) / span;
    rect.bottom() - t * rect.height()
}

/// Inverse projection from screen Y in `rect` back to stage Z coordinate.
pub(crate) fn overhead_y_to_z(y: f32, range: OverheadDepthRange, rect: Rect) -> f32 {
    let h = rect.height();
    let span = range.max_z - range.min_z;
    if !y.is_finite() || !h.is_finite() || h <= 1e-4 || !span.is_finite() || span <= 1e-4 {
        return (range.min_z + range.max_z) * 0.5;
    }
    let t = (rect.bottom() - y) / h;
    (range.min_z + t * span).clamp(-MAX_DEPTH_Z, MAX_DEPTH_Z)
}

/// Computes the physical camera lens apex Z (`cam_z - ref_d`) and near-clip plane Z
/// (`cam_lens_z + near_clip`) for the top-down Overhead Stage Map.
pub(crate) fn overhead_lens_and_near_clip_z(mp: &CameraMultiplane, doc_w: f32, cam_z: f32) -> (f32, f32) {
    let ref_d = mp.reference_distance(doc_w.max(1.0));
    let cam_lens_z = cam_z - ref_d;
    let near_clip_z = cam_lens_z + mp.near_clip;
    (cam_lens_z, near_clip_z)
}

/// Computes horizontal frustum half-width at `dist_px` along the optical axis for `focal_length_mm`.
pub(crate) fn frustum_half_width(focal_length_mm: f32, dist_px: f32) -> f32 {
    let focal = if focal_length_mm.is_finite() {
        focal_length_mm.clamp(MIN_FOCAL_LENGTH_MM, MAX_FOCAL_LENGTH_MM)
    } else {
        DEFAULT_FOCAL_LENGTH_MM
    };
    let dist = if dist_px.is_finite() { dist_px.max(0.0) } else { 0.0 };
    dist * ((FULL_FRAME_SENSOR_MM * 0.5) / focal)
}

#[derive(Clone, Debug)]
struct ActiveLayerDepthSnap {
    id: u64,
    name: String,
    z_depth: f32,
    maintain_size: bool,
}

#[derive(Clone, Debug)]
struct OverheadLayerEntry {
    id: u64,
    name: String,
    z_depth: f32,
    maintain_size: bool,
    is_active: bool,
}

struct MultiplaneSnapshot {
    cam_id: u64,
    cam_name: String,
    has_camera: bool,
    frame: usize,
    doc_size: photocraft_geom::Size,
    auto_key: bool,
    multiplane: CameraMultiplane,
    depth_pose: CameraDepthPose,
    has_depth_keys: bool,
    has_depth_key_at_frame: bool,
    active_layer: Option<ActiveLayerDepthSnap>,
    visible_layers: Vec<OverheadLayerEntry>,
    selected_layer_ids: Vec<u64>,
}

#[derive(Default)]
struct MultiplaneCollect {
    set_dist_start_z: Option<f32>,
    set_dist_end_z: Option<f32>,
    set_dist_selected_only: Option<bool>,
    set_dist_maintain_size: Option<bool>,
    set_overhead_drag_layer: Option<Option<(u64, f32, f32)>>,
    set_overhead_drag_cam: Option<Option<(f32, f32)>>,
    set_highlighted_layer: Option<Option<u64>>,
    set_depth_preview: Option<Option<(u64, usize, CameraDepthPose)>>,
    set_mp_live_preview: Option<Option<camera_overlay::MultiplaneLivePreview>>,
    open_camera_monitor: bool,
    enable_pick_focus: bool,
    commands: Vec<(&'static str, Value)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DepthSliderChannel {
    CamZ,
    FocusZ,
}

fn commit_depth_slider_value(
    snap: &MultiplaneSnapshot,
    channel: DepthSliderChannel,
    value: f32,
    out: &mut MultiplaneCollect,
) {
    if snap.has_depth_keys {
        if snap.auto_key || snap.has_depth_key_at_frame {
            out.set_depth_preview = Some(None);
            let mut m = serde_json::Map::new();
            m.insert("frame".into(), json!(snap.frame));
            match channel {
                DepthSliderChannel::CamZ => {
                    m.insert("camZ".into(), json!(value));
                }
                DepthSliderChannel::FocusZ => {
                    m.insert("focusZ".into(), json!(value));
                }
            }
            out.commands.push(("animation.camera.setDepthKey", cam_payload(snap, m)));
        } else {
            let preview = match channel {
                DepthSliderChannel::CamZ => CameraDepthPose { cam_z: value, focus_z: snap.depth_pose.focus_z },
                DepthSliderChannel::FocusZ => CameraDepthPose { cam_z: snap.depth_pose.cam_z, focus_z: value },
            };
            out.set_depth_preview = Some(Some((snap.cam_id, snap.frame, preview)));
        }
    } else {
        out.set_depth_preview = Some(None);
        let mut m = serde_json::Map::new();
        match channel {
            DepthSliderChannel::CamZ => {
                m.insert("camZ".into(), json!(value));
            }
            DepthSliderChannel::FocusZ => {
                m.insert("dof".into(), json!({ "focusZ": value }));
            }
        }
        out.commands.push(("animation.camera.setMultiplane", cam_payload(snap, m)));
    }
}

fn collect_visible_stage_layers(
    layers: &[Layer],
    active_id: Option<LayerId>,
    out: &mut Vec<OverheadLayerEntry>,
    depth: usize,
) {
    if depth > photocraft_doc::MAX_GROUP_DEPTH {
        return;
    }
    for layer in layers.iter().rev() {
        if !layer.visible || layer.ignore_camera {
            continue;
        }
        if let Some(children) = layer.children() {
            collect_visible_stage_layers(children, active_id, out, depth + 1);
        } else {
            out.push(OverheadLayerEntry {
                id: layer.id.0,
                name: layer.name.clone(),
                z_depth: layer.z_depth,
                maintain_size: layer.maintain_size,
                is_active: active_id == Some(layer.id),
            });
        }
    }
}

fn collect_selected_stage_ids(doc: &Document, selected: &[LayerId]) -> Vec<u64> {
    let mut ordered = Vec::with_capacity(selected.len());
    for (_, _, layer) in doc.walk().into_iter().rev() {
        if selected.contains(&layer.id) {
            ordered.push(layer.id.0);
        }
    }
    ordered
}

fn build_snapshot(app: &PhotocraftApp) -> Option<MultiplaneSnapshot> {
    let st = app.session.active()?;
    let tl = st.doc.timeline.as_ref()?;
    let frame = tl.current;
    let cam_opt = camera_overlay::active_camera_for_edit(&st.doc);
    let (cam_id, cam_name, has_camera, multiplane, depth_pose) = match cam_opt {
        Some(cam) => (
            cam.id.0,
            if cam.name.trim().is_empty() { "Camera".to_owned() } else { cam.name.clone() },
            true,
            cam.multiplane.clone(),
            camera_overlay::effective_depth_pose(app, cam, frame),
        ),
        None => (0, "Camera".to_owned(), false, CameraMultiplane::default(), CameraDepthPose::default()),
    };
    let has_depth_keys = !multiplane.depth_keys.is_empty();
    let has_depth_key_at_frame = multiplane.depth_keys.iter().any(|k| k.frame == frame);
    let active_layer = st.active_layer.and_then(|lid| {
        st.doc.layer(lid).map(|l| ActiveLayerDepthSnap {
            id: lid.0,
            name: l.name.clone(),
            z_depth: l.z_depth,
            maintain_size: l.maintain_size,
        })
    });
    let mut visible_layers = Vec::new();
    collect_visible_stage_layers(&st.doc.layers, st.active_layer, &mut visible_layers, 0);
    let selected = st.selected_layers();
    let selected_layer_ids = collect_selected_stage_ids(&st.doc, &selected);
    Some(MultiplaneSnapshot {
        cam_id,
        cam_name,
        has_camera,
        frame,
        doc_size: st.doc.size,
        auto_key: app.ui.timeline.camera_auto_key,
        multiplane,
        depth_pose,
        has_depth_keys,
        has_depth_key_at_frame,
        active_layer,
        visible_layers,
        selected_layer_ids,
    })
}

fn cam_payload(snap: &MultiplaneSnapshot, mut map: serde_json::Map<String, Value>) -> Value {
    if snap.has_camera {
        map.insert("cameraId".into(), json!(snap.cam_id));
    }
    Value::Object(map)
}

fn sanitize_ascii_truncated_or(raw: &str, max_chars: usize, fallback: &str) -> String {
    let mut out = String::new();
    for ch in raw.chars() {
        if ch.is_ascii() && !ch.is_ascii_control() {
            out.push(ch);
        } else {
            out.push('?');
        }
    }
    let trimmed = out.trim();
    if trimmed.is_empty() {
        return fallback.to_owned();
    }
    if trimmed.len() <= max_chars || max_chars <= 2 {
        return trimmed.to_owned();
    }
    let mut cut = trimmed.chars().take(max_chars - 2).collect::<String>();
    cut.push_str("..");
    cut
}

fn sanitize_ascii_truncated(raw: &str, max_chars: usize) -> String {
    sanitize_ascii_truncated_or(raw, max_chars, "Layer")
}

fn rgb_f32_to_u8(rgb: [f32; 3]) -> [u8; 3] {
    [
        (rgb[0].clamp(0.0, 1.0) * 255.0).round() as u8,
        (rgb[1].clamp(0.0, 1.0) * 255.0).round() as u8,
        (rgb[2].clamp(0.0, 1.0) * 255.0).round() as u8,
    ]
}

fn rgb_u8_to_f32(rgb: [u8; 3]) -> [f32; 3] {
    [f32::from(rgb[0]) / 255.0, f32::from(rgb[1]) / 255.0, f32::from(rgb[2]) / 255.0]
}

#[derive(Clone, Copy)]
struct DragF32Draft {
    baseline: f32,
    value: f32,
}

struct DragF32Result {
    value: f32,
    dragging: bool,
    cancelled: bool,
    committed: Option<f32>,
}

fn drag_f32_control(
    ui: &mut egui::Ui,
    id: egui::Id,
    stored: f32,
    speed: f32,
    range: std::ops::RangeInclusive<f32>,
    suffix: &str,
) -> DragF32Result {
    let existing = ui.ctx().data(|d| d.get_temp::<DragF32Draft>(id));
    let baseline = existing.map_or(stored, |draft| draft.baseline);
    let mut val = existing.map_or(stored, |draft| draft.value);
    let resp = ui.add(
        egui::DragValue::new(&mut val)
            .speed(speed)
            .range(range)
            .fixed_decimals(1)
            .suffix(suffix),
    );
    let esc = ui.ctx().input(|i| i.key_pressed(egui::Key::Escape));
    if resp.dragged() {
        if esc {
            ui.ctx().data_mut(|d| d.remove::<DragF32Draft>(id));
            return DragF32Result { value: baseline, dragging: false, cancelled: true, committed: None };
        }
        ui.ctx().data_mut(|d| d.insert_temp(id, DragF32Draft { baseline, value: val }));
        return DragF32Result { value: val, dragging: true, cancelled: false, committed: None };
    }
    if resp.drag_stopped() {
        ui.ctx().data_mut(|d| d.remove::<DragF32Draft>(id));
        let committed = (!esc && (val - baseline).abs() > 1e-4).then_some(val);
        return DragF32Result { value: if esc { baseline } else { val }, dragging: false, cancelled: esc, committed };
    }
    if resp.lost_focus() {
        ui.ctx().data_mut(|d| d.remove::<DragF32Draft>(id));
        let committed = (!esc && (val - baseline).abs() > 1e-4).then_some(val);
        return DragF32Result { value: if esc { baseline } else { val }, dragging: false, cancelled: esc, committed };
    }
    if esc && resp.has_focus() {
        ui.ctx().data_mut(|d| d.remove::<DragF32Draft>(id));
        return DragF32Result { value: baseline, dragging: false, cancelled: true, committed: None };
    }
    if resp.changed() {
        ui.ctx().data_mut(|d| d.insert_temp(id, DragF32Draft { baseline, value: val }));
        return DragF32Result { value: val, dragging: false, cancelled: false, committed: None };
    }
    if !resp.has_focus() && !resp.dragged() {
        ui.ctx().data_mut(|d| d.remove::<DragF32Draft>(id));
    }
    DragF32Result { value: val, dragging: false, cancelled: false, committed: None }
}

fn apply_mp_drag_result(
    snap: &MultiplaneSnapshot,
    res: &DragF32Result,
    out: &mut MultiplaneCollect,
    preview_fn: impl FnOnce(&mut CameraMultiplane, f32),
    commit_fn: impl FnOnce(f32) -> (&'static str, Value),
) {
    if res.dragging {
        let mut mp = snap.multiplane.clone();
        preview_fn(&mut mp, res.value);
        out.set_mp_live_preview = Some(Some(camera_overlay::MultiplaneLivePreview {
            camera_id: snap.cam_id,
            multiplane: mp,
            layer_z_override: None,
        }));
    } else if res.cancelled {
        out.set_mp_live_preview = Some(None);
    } else if let Some(v) = res.committed {
        out.set_mp_live_preview = Some(None);
        out.commands.push(commit_fn(v));
    }
}

fn section_header(ui: &mut egui::Ui, t: &Tokens, icon: &str, title: &str) {
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        let (icon_rect, _) = ui.allocate_exact_size(vec2(14.0, 14.0), Sense::hover());
        crate::icons::paint(ui, icon_rect, icon, 12.0, t.accent_text);
        ui.label(RichText::new(tl!(title)).size(11.0).strong().color(t.text));
    });
    ui.add_space(2.0);
}

fn draw_header_bar(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &MultiplaneSnapshot,
    out: &mut MultiplaneCollect,
) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 2.0);
        let mut enabled = snap.multiplane.enabled;
        if ui.checkbox(&mut enabled, RichText::new(tl!("Multiplane 2.5D")).size(11.0).strong()).changed() {
            let mut m = serde_json::Map::new();
            m.insert("enabled".into(), json!(enabled));
            out.commands.push(("animation.camera.setMultiplane", cam_payload(snap, m)));
        }
        let cam_label = sanitize_ascii_truncated_or(&snap.cam_name, 14, "Camera");
        ui.label(RichText::new(cam_label).size(10.0).color(t.text_dim));
        let mon_resp = crate::icons::button_with_icon_size(ui, "maximize-2", 20.0, 12.0, false, tl!("Open Camera Monitor"));
        if mon_resp.clicked() {
            out.open_camera_monitor = true;
        }
    });
    ui.separator();
}

fn draw_lens_section(ui: &mut egui::Ui, t: &Tokens, snap: &MultiplaneSnapshot, out: &mut MultiplaneCollect) {
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        let (icon_rect, _) = ui.allocate_exact_size(vec2(14.0, 14.0), Sense::hover());
        crate::icons::paint(ui, icon_rect, "sliders-horizontal", 12.0, t.accent_text);
        ui.label(RichText::new(tl!("Lens & Camera Z")).size(11.0).strong().color(t.text));
        if crate::icons::button_with_icon_size(ui, "rotate-cw", 18.0, 11.0, false, tl!("Reset Lens"))
            .on_hover_text(tl!("Reset Lens (50mm, Near Clip 80, Cam Z 0)"))
            .clicked()
        {
            out.set_depth_preview = Some(None);
            let mut m = serde_json::Map::new();
            m.insert("focalLengthMm".into(), json!(DEFAULT_FOCAL_LENGTH_MM));
            m.insert("nearClip".into(), json!(DEFAULT_NEAR_CLIP));
            m.insert("camZ".into(), json!(0.0_f32));
            out.commands.push(("animation.camera.setMultiplane", cam_payload(snap, m)));
        }
    });
    ui.add_space(2.0);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
        ui.label(RichText::new(tl!("Focal")).size(10.5).color(t.text_dim));
        let fl = drag_f32_control(
            ui,
            egui::Id::unique(("mp-focal", snap.cam_id)),
            snap.multiplane.focal_length_mm,
            0.5,
            MIN_FOCAL_LENGTH_MM..=MAX_FOCAL_LENGTH_MM,
            " mm",
        );
        apply_mp_drag_result(
            snap,
            &fl,
            out,
            |mp, v| mp.focal_length_mm = v,
            |v| {
                let mut m = serde_json::Map::new();
                m.insert("focalLengthMm".into(), json!(v));
                ("animation.camera.setMultiplane", cam_payload(snap, m))
            },
        );
        ui.label(RichText::new(tl!("Near Clip")).size(10.5).color(t.text_dim));
        let nc = drag_f32_control(
            ui,
            egui::Id::unique(("mp-near-clip", snap.cam_id)),
            snap.multiplane.near_clip,
            2.0,
            MIN_NEAR_CLIP..=MAX_NEAR_CLIP,
            "",
        );
        apply_mp_drag_result(
            snap,
            &nc,
            out,
            |mp, v| mp.near_clip = v,
            |v| {
                let mut m = serde_json::Map::new();
                m.insert("nearClip".into(), json!(v));
                ("animation.camera.setMultiplane", cam_payload(snap, m))
            },
        );
    });

    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
        ui.label(RichText::new(tl!("Camera Z")).size(10.5).color(t.text_dim));
        let cz = drag_f32_control(
            ui,
            egui::Id::unique(("mp-cam-z", snap.cam_id)),
            snap.depth_pose.cam_z,
            4.0,
            -MAX_DEPTH_Z..=MAX_DEPTH_Z,
            "",
        );
        if cz.dragging {
            let preview = CameraDepthPose { cam_z: cz.value, focus_z: snap.depth_pose.focus_z };
            out.set_depth_preview = Some(Some((snap.cam_id, snap.frame, preview)));
        } else if cz.cancelled {
            out.set_depth_preview = Some(None);
        } else if let Some(v) = cz.committed {
            commit_depth_slider_value(snap, DepthSliderChannel::CamZ, v, out);
        }

        let key_active = snap.has_depth_key_at_frame;
        let key_btn = egui::Button::new(RichText::new(tl!("Key Z")).size(10.0).color(if key_active { t.accent_text } else { t.text }))
            .fill(if key_active { t.accent_soft } else { t.field })
            .stroke(Stroke::new(1.0, if key_active { t.accent } else { t.field_border }))
            .corner_radius(CornerRadius::from(t.radius_sm));
        if ui.add(key_btn).on_hover_text(tl!("Set Camera Z keyframe at current frame")).clicked() {
            let mut m = serde_json::Map::new();
            m.insert("frame".into(), json!(snap.frame));
            m.insert("camZ".into(), json!(snap.depth_pose.cam_z));
            out.commands.push(("animation.camera.setDepthKey", cam_payload(snap, m)));
        }
    });
}

fn draw_active_layer_depth_section(ui: &mut egui::Ui, t: &Tokens, snap: &MultiplaneSnapshot, out: &mut MultiplaneCollect) {
    section_header(ui, t, "layers", "Active Layer Depth");
    let Some(layer) = &snap.active_layer else {
        ui.label(RichText::new(tl!("Select a layer to edit its Z depth.")).size(10.5).color(t.text_dim));
        return;
    };
    let display_name = sanitize_ascii_truncated(&layer.name, 26);
    ui.label(RichText::new(display_name).size(10.5).color(t.text));
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
        ui.label(RichText::new(tl!("Z Depth")).size(10.5).color(t.text_dim));
        let lz = drag_f32_control(
            ui,
            egui::Id::unique(("mp-layer-z", layer.id)),
            layer.z_depth,
            4.0,
            -MAX_DEPTH_Z..=MAX_DEPTH_Z,
            "",
        );
        if lz.dragging {
            out.set_mp_live_preview = Some(Some(camera_overlay::MultiplaneLivePreview {
                camera_id: snap.cam_id,
                multiplane: snap.multiplane.clone(),
                layer_z_override: Some((layer.id, lz.value)),
            }));
        } else if lz.cancelled {
            out.set_mp_live_preview = Some(None);
        } else if let Some(v) = lz.committed {
            out.set_mp_live_preview = Some(None);
            out.commands.push(("layer.setDepth", json!({ "layer": layer.id, "zDepth": v })));
        }
        let mut ms = layer.maintain_size;
        if ui
            .checkbox(&mut ms, RichText::new(tl!("Maintain Size")).size(10.5))
            .on_hover_text(tl!("Compensate scale at neutral camera Z so layer keeps original size"))
            .changed()
        {
            out.commands.push(("layer.setDepth", json!({ "layer": layer.id, "maintainSize": ms })));
        }
    });
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(3.0, 3.0);
        for (lbl, z_val) in [("-300 FG", -300.0_f32), ("0 Mid", 0.0_f32), ("+500 BG", 500.0_f32)] {
            let active = (layer.z_depth - z_val).abs() < 0.5;
            let btn = egui::Button::new(RichText::new(lbl).size(10.0).color(if active { t.accent_text } else { t.text }))
                .fill(if active { t.accent_soft } else { t.field })
                .stroke(Stroke::new(1.0, if active { t.accent } else { t.field_border }))
                .corner_radius(CornerRadius::from(t.radius_sm));
            if ui.add(btn).clicked() {
                out.commands.push(("layer.setDepth", json!({ "layer": layer.id, "zDepth": z_val })));
            }
        }
    });
}

fn draw_distribute_z_section(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &MultiplaneSnapshot,
    state: &MultiplaneUiState,
    out: &mut MultiplaneCollect,
) {
    section_header(ui, t, "perspective-crop", "Distribute Z");
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
        let mut start_z = state.dist_start_z;
        ui.label(RichText::new(tl!("Start Z")).size(10.5).color(t.text_dim));
        if ui
            .add(egui::DragValue::new(&mut start_z).speed(4.0).range(-MAX_DEPTH_Z..=MAX_DEPTH_Z).fixed_decimals(1))
            .changed()
        {
            out.set_dist_start_z = Some(start_z);
        }
        let mut end_z = state.dist_end_z;
        ui.label(RichText::new(tl!("End Z")).size(10.5).color(t.text_dim));
        if ui
            .add(egui::DragValue::new(&mut end_z).speed(4.0).range(-MAX_DEPTH_Z..=MAX_DEPTH_Z).fixed_decimals(1))
            .changed()
        {
            out.set_dist_end_z = Some(end_z);
        }
    });

    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
        let mut ms = state.dist_maintain_size;
        if ui.checkbox(&mut ms, RichText::new(tl!("Maintain Size")).size(10.5)).changed() {
            out.set_dist_maintain_size = Some(ms);
        }
        for (lbl, sel_only) in [("All Visible", false), ("Selected Only", true)] {
            let active = state.dist_selected_only == sel_only;
            let btn = egui::Button::new(RichText::new(tl!(lbl)).size(10.0).color(if active { t.accent_text } else { t.text }))
                .fill(if active { t.accent_soft } else { t.field })
                .stroke(Stroke::new(1.0, if active { t.accent } else { t.field_border }))
                .corner_radius(CornerRadius::from(t.radius_sm));
            if ui.add(btn).clicked() {
                out.set_dist_selected_only = Some(sel_only);
            }
        }
    });

    let target_ids: Vec<u64> = if state.dist_selected_only {
        snap.selected_layer_ids.clone()
    } else {
        snap.visible_layers.iter().map(|l| l.id).collect()
    };
    let can_dist = target_ids.len() >= 2;
    ui.horizontal_wrapped(|ui| {
        let btn = egui::Button::new(RichText::new(tl!("Distribute Z")).size(10.5).color(if can_dist { t.primary_text } else { t.text_dim }))
            .fill(if can_dist { t.accent } else { t.field })
            .stroke(Stroke::new(1.0, if can_dist { t.accent } else { t.field_border }))
            .corner_radius(CornerRadius::from(t.radius_sm));
        let tip = if can_dist {
            format!("Evenly spread {} layers from {:.0} to {:.0} (1 Undo)", target_ids.len(), state.dist_start_z, state.dist_end_z)
        } else {
            tl!("At least 2 layers are required to distribute Z depth").to_owned()
        };
        if ui.add_enabled(can_dist, btn).on_hover_text(tip).clicked() {
            out.commands.push((
                "layer.distributeZ",
                json!({
                    "layers": target_ids,
                    "startZ": state.dist_start_z,
                    "endZ": state.dist_end_z,
                    "maintainSize": state.dist_maintain_size,
                    "selectedOnly": state.dist_selected_only,
                }),
            ));
        }
        ui.label(RichText::new(format!("({} layers)", target_ids.len())).size(10.0).color(t.text_dim));
    });
}

fn draw_stage_layer_row(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &MultiplaneSnapshot,
    layer: &OverheadLayerEntry,
    out: &mut MultiplaneCollect,
) {
    ui.push_id(layer.id, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(4.0, 2.0);
            let (dot_rect, _) = ui.allocate_exact_size(vec2(8.0, 14.0), Sense::hover());
            ui.painter().circle_filled(dot_rect.center(), 3.5, layer_bar_color(layer.z_depth, t));

            let name = sanitize_ascii_truncated(&layer.name, 14);
            let lbl = RichText::new(name).size(10.5).color(if layer.is_active { t.accent_text } else { t.text });
            if ui.selectable_label(layer.is_active, lbl).clicked() {
                out.commands.push(("layer.select", json!({ "layer": layer.id, "mode": "replace" })));
            }

            let lz = drag_f32_control(
                ui,
                egui::Id::unique(("mp-stage-layer-z", layer.id)),
                layer.z_depth,
                4.0,
                -MAX_DEPTH_Z..=MAX_DEPTH_Z,
                "",
            );
            if lz.dragging {
                out.set_mp_live_preview = Some(Some(camera_overlay::MultiplaneLivePreview {
                    camera_id: snap.cam_id,
                    multiplane: snap.multiplane.clone(),
                    layer_z_override: Some((layer.id, lz.value)),
                }));
            } else if lz.cancelled {
                out.set_mp_live_preview = Some(None);
            } else if let Some(v) = lz.committed {
                out.set_mp_live_preview = Some(None);
                out.commands.push(("layer.setDepth", json!({ "layer": layer.id, "zDepth": v })));
            }

            let mut ms = layer.maintain_size;
            if ui
                .checkbox(&mut ms, RichText::new("MS").size(10.0).color(t.text_dim))
                .on_hover_text(tl!("Maintain Size (compensate scale at neutral camera Z)"))
                .changed()
            {
                out.commands.push(("layer.setDepth", json!({ "layer": layer.id, "maintainSize": ms })));
            }
        });
    });
}

fn draw_stage_layers_section(ui: &mut egui::Ui, t: &Tokens, snap: &MultiplaneSnapshot, out: &mut MultiplaneCollect) {
    section_header(ui, t, "layers", "Stage Layers");
    if snap.visible_layers.is_empty() {
        ui.label(RichText::new(tl!("No visible stage layers.")).size(10.5).color(t.text_dim));
        return;
    }
    egui::ScrollArea::vertical()
        .id_salt(egui::Id::unique("mp-stage-layers-list"))
        .max_height(180.0)
        .auto_shrink([false, true])
        .show(ui, |ui| {
            for layer in &snap.visible_layers {
                draw_stage_layer_row(ui, t, snap, layer, out);
            }
        });
}

fn draw_stage_and_lens_tab(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &MultiplaneSnapshot,
    state: &MultiplaneUiState,
    out: &mut MultiplaneCollect,
) {
    draw_lens_section(ui, t, snap, out);
    ui.separator();
    draw_active_layer_depth_section(ui, t, snap, out);
    ui.separator();
    draw_stage_layers_section(ui, t, snap, out);
    ui.separator();
    draw_distribute_z_section(ui, t, snap, state, out);
}

fn draw_dof_section(ui: &mut egui::Ui, t: &Tokens, snap: &MultiplaneSnapshot, out: &mut MultiplaneCollect) {
    section_header(ui, t, "eye", "Depth of Field");
    let dof = snap.multiplane.dof;
    let mut enabled = dof.enabled;
    if ui.checkbox(&mut enabled, RichText::new(tl!("DoF Enabled")).size(10.5)).changed() {
        let mut m = serde_json::Map::new();
        m.insert("dof".into(), json!({ "enabled": enabled }));
        out.commands.push(("animation.camera.setMultiplane", cam_payload(snap, m)));
    }

    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
        ui.label(RichText::new(tl!("Focus Z")).size(10.5).color(t.text_dim));
        let fz = drag_f32_control(
            ui,
            egui::Id::unique(("mp-focus-z", snap.cam_id)),
            snap.depth_pose.focus_z,
            4.0,
            -MAX_DEPTH_Z..=MAX_DEPTH_Z,
            "",
        );
        if fz.dragging {
            let preview = CameraDepthPose { cam_z: snap.depth_pose.cam_z, focus_z: fz.value };
            out.set_depth_preview = Some(Some((snap.cam_id, snap.frame, preview)));
        } else if fz.cancelled {
            out.set_depth_preview = Some(None);
        } else if let Some(v) = fz.committed {
            commit_depth_slider_value(snap, DepthSliderChannel::FocusZ, v, out);
        }

        let key_active = snap.has_depth_key_at_frame;
        let key_btn = egui::Button::new(RichText::new(tl!("Key Focus")).size(10.0).color(if key_active { t.accent_text } else { t.text }))
            .fill(if key_active { t.accent_soft } else { t.field })
            .stroke(Stroke::new(1.0, if key_active { t.accent } else { t.field_border }))
            .corner_radius(CornerRadius::from(t.radius_sm));
        if ui.add(key_btn).on_hover_text(tl!("Set Focus Z keyframe at current frame")).clicked() {
            let mut m = serde_json::Map::new();
            m.insert("frame".into(), json!(snap.frame));
            m.insert("focusZ".into(), json!(snap.depth_pose.focus_z));
            out.commands.push(("animation.camera.setDepthKey", cam_payload(snap, m)));
        }

        if crate::icons::button_with_icon_size(ui, "pipette", 20.0, 12.0, false, tl!("Pick Focus"))
            .on_hover_text(tl!("Open Camera Monitor and pick focus depth from rendered scene"))
            .clicked()
        {
            out.open_camera_monitor = true;
            out.enable_pick_focus = true;
        }
    });

    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
        ui.label(RichText::new(tl!("Focus Band")).size(10.5).color(t.text_dim));
        let band = drag_f32_control(
            ui,
            egui::Id::unique(("mp-focus-band", snap.cam_id)),
            dof.focus_band,
            2.0,
            0.0..=FOCUS_BAND_UI_MAX,
            "",
        );
        apply_mp_drag_result(
            snap,
            &band,
            out,
            |mp, v| mp.dof.focus_band = v,
            |v| {
                let mut m = serde_json::Map::new();
                m.insert("dof".into(), json!({ "focusBand": v }));
                ("animation.camera.setMultiplane", cam_payload(snap, m))
            },
        );

        ui.label(RichText::new(tl!("Aperture")).size(10.5).color(t.text_dim));
        let ap = drag_f32_control(
            ui,
            egui::Id::unique(("mp-dof-aperture", snap.cam_id)),
            dof.aperture,
            0.5,
            0.0..=MAX_DOF_APERTURE,
            "",
        );
        apply_mp_drag_result(
            snap,
            &ap,
            out,
            |mp, v| mp.dof.aperture = v,
            |v| {
                let mut m = serde_json::Map::new();
                m.insert("dof".into(), json!({ "aperture": v }));
                ("animation.camera.setMultiplane", cam_payload(snap, m))
            },
        );

        ui.label(RichText::new(tl!("Max Blur")).size(10.5).color(t.text_dim));
        let mb = drag_f32_control(
            ui,
            egui::Id::unique(("mp-dof-blur", snap.cam_id)),
            dof.max_blur_radius,
            0.5,
            0.0..=MAX_DOF_BLUR_RADIUS,
            " px",
        );
        apply_mp_drag_result(
            snap,
            &mb,
            out,
            |mp, v| mp.dof.max_blur_radius = v,
            |v| {
                let mut m = serde_json::Map::new();
                m.insert("dof".into(), json!({ "maxBlurRadius": v }));
                ("animation.camera.setMultiplane", cam_payload(snap, m))
            },
        );
    });
}

fn draw_haze_section(ui: &mut egui::Ui, t: &Tokens, snap: &MultiplaneSnapshot, out: &mut MultiplaneCollect) {
    let haze = snap.multiplane.haze;
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(6.0, 3.0);
        let mut enabled = haze.enabled;
        if ui.checkbox(&mut enabled, RichText::new(tl!("Haze Enabled")).size(10.5)).changed() {
            let mut m = serde_json::Map::new();
            m.insert("haze".into(), json!({ "enabled": enabled }));
            out.commands.push(("animation.camera.setMultiplane", cam_payload(snap, m)));
        }
        let (sun_r, _) = ui.allocate_exact_size(vec2(14.0, 14.0), Sense::hover());
        crate::icons::paint(ui, sun_r, "sun", 12.0, t.text_dim);
        let mut rgb = rgb_f32_to_u8(haze.color_rgb);
        if crate::widgets::color_edit_button_srgb(ui, &mut rgb, tl!("Haze Color")).changed() {
            let mut m = serde_json::Map::new();
            m.insert("haze".into(), json!({ "colorRgb": rgb_u8_to_f32(rgb) }));
            out.commands.push(("animation.camera.setMultiplane", cam_payload(snap, m)));
        }
    });

    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
        ui.label(RichText::new(tl!("Start Z")).size(10.5).color(t.text_dim));
        let sz = drag_f32_control(
            ui,
            egui::Id::unique(("mp-haze-start", snap.cam_id)),
            haze.start_z,
            4.0,
            -MAX_DEPTH_Z..=MAX_DEPTH_Z,
            "",
        );
        apply_mp_drag_result(
            snap,
            &sz,
            out,
            |mp, v| mp.haze.start_z = v,
            |v| {
                let mut m = serde_json::Map::new();
                m.insert("haze".into(), json!({ "startZ": v }));
                ("animation.camera.setMultiplane", cam_payload(snap, m))
            },
        );

        ui.label(RichText::new(tl!("End Z")).size(10.5).color(t.text_dim));
        let ez = drag_f32_control(
            ui,
            egui::Id::unique(("mp-haze-end", snap.cam_id)),
            haze.end_z,
            4.0,
            -MAX_DEPTH_Z..=MAX_DEPTH_Z,
            "",
        );
        apply_mp_drag_result(
            snap,
            &ez,
            out,
            |mp, v| mp.haze.end_z = v,
            |v| {
                let mut m = serde_json::Map::new();
                m.insert("haze".into(), json!({ "endZ": v }));
                ("animation.camera.setMultiplane", cam_payload(snap, m))
            },
        );

        ui.label(RichText::new(tl!("Density")).size(10.5).color(t.text_dim));
        let dn = drag_f32_control(
            ui,
            egui::Id::unique(("mp-haze-density", snap.cam_id)),
            haze.density,
            0.01,
            0.0..=1.0,
            "",
        );
        apply_mp_drag_result(
            snap,
            &dn,
            out,
            |mp, v| mp.haze.density = v,
            |v| {
                let mut m = serde_json::Map::new();
                m.insert("haze".into(), json!({ "density": v }));
                ("animation.camera.setMultiplane", cam_payload(snap, m))
            },
        );
    });
}

fn draw_focus_and_haze_tab(ui: &mut egui::Ui, t: &Tokens, snap: &MultiplaneSnapshot, out: &mut MultiplaneCollect) {
    draw_dof_section(ui, t, snap, out);
    ui.separator();
    egui::CollapsingHeader::new(RichText::new(tl!("Atmospheric Depth Haze")).size(11.0).strong().color(t.text))
        .id_salt(egui::Id::unique(("mp-haze-collapse", snap.cam_id)))
        .default_open(snap.multiplane.haze.enabled)
        .show(ui, |ui| draw_haze_section(ui, t, snap, out));
}

fn compute_overhead_range(snap: &MultiplaneSnapshot, state: &MultiplaneUiState) -> OverheadDepthRange {
    let doc_w = snap.doc_size.width.max(1) as f32;
    let (cam_lens_z, near_clip_z) = overhead_lens_and_near_clip_z(&snap.multiplane, doc_w, snap.depth_pose.cam_z);
    let mut samples = Vec::with_capacity(snap.visible_layers.len() + 8);
    samples.push(0.0);
    samples.push(cam_lens_z);
    samples.push(near_clip_z);
    samples.push(snap.depth_pose.focus_z);
    if snap.multiplane.haze.enabled {
        samples.push(snap.multiplane.haze.start_z);
        samples.push(snap.multiplane.haze.end_z);
    }
    for layer in &snap.visible_layers {
        let z = match state.overhead_drag_layer {
            Some((lid, _, cur_z)) if lid == layer.id => cur_z,
            _ => layer.z_depth,
        };
        samples.push(z);
    }
    if let Some((_, cur_cam_z)) = state.overhead_drag_cam {
        let (drag_lens_z, drag_near_z) = overhead_lens_and_near_clip_z(&snap.multiplane, doc_w, cur_cam_z);
        samples.push(drag_lens_z);
        samples.push(drag_near_z);
    }
    OverheadDepthRange::from_samples(&samples)
}

fn paint_dashed_h_line(painter: &egui::Painter, x0: f32, x1: f32, y: f32, stroke: Stroke) {
    let mut x = x0.min(x1);
    let end = x0.max(x1);
    while x < end {
        let seg_end = (x + 5.0).min(end);
        painter.line_segment([pos2(x, y), pos2(seg_end, y)], stroke);
        x += 9.0;
    }
}

fn layer_bar_color(z: f32, t: &Tokens) -> Color32 {
    if z < -0.5 {
        t.warning
    } else if z > 0.5 {
        t.accent
    } else {
        t.text_dim
    }
}

fn paint_overhead_guides(
    painter: &egui::Painter,
    t: &Tokens,
    plot: Rect,
    range: OverheadDepthRange,
    snap: &MultiplaneSnapshot,
    cam_z: f32,
) {
    let cx = plot.center().x;

    // Neutral Z=0 reference line.
    let y_zero = overhead_z_to_y(0.0, range, plot);
    if plot.y_range().contains(y_zero) {
        paint_dashed_h_line(painter, plot.left(), plot.right(), y_zero, Stroke::new(1.0, t.card_border));
        painter.text(pos2(plot.left() + 4.0, y_zero - 2.0), Align2::LEFT_BOTTOM, "Z=0", FontId::proportional(9.0), t.text_dim);
    }

    // Atmospheric Haze tinted band.
    if snap.multiplane.haze.enabled {
        let y_start = overhead_z_to_y(snap.multiplane.haze.start_z, range, plot);
        let y_end = overhead_z_to_y(snap.multiplane.haze.end_z, range, plot);
        let band = Rect::from_min_max(pos2(plot.left(), y_end.min(y_start)), pos2(plot.right(), y_end.max(y_start))).intersect(plot);
        if band.is_positive() {
            let [r, g, b] = rgb_f32_to_u8(snap.multiplane.haze.color_rgb);
            let alpha = ((snap.multiplane.haze.density * 80.0).clamp(18.0, 90.0)) as u8;
            painter.rect_filled(band, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(r, g, b, alpha));
        }
    }

    // Focus Band and Focus Plane line when DoF is enabled.
    if snap.multiplane.dof.enabled {
        let fz = snap.depth_pose.focus_z;
        let band_hw = snap.multiplane.dof.focus_band.max(0.0);
        let y_hi = overhead_z_to_y(fz + band_hw, range, plot);
        let y_lo = overhead_z_to_y(fz - band_hw, range, plot);
        let focus_band = Rect::from_min_max(pos2(plot.left(), y_hi.min(y_lo)), pos2(plot.right(), y_hi.max(y_lo))).intersect(plot);
        if focus_band.is_positive() {
            painter.rect_filled(focus_band, CornerRadius::ZERO, t.accent.gamma_multiply(0.14));
        }
        let y_focus = overhead_z_to_y(fz, range, plot);
        if plot.y_range().contains(y_focus) {
            painter.line_segment([pos2(plot.left(), y_focus), pos2(plot.right(), y_focus)], Stroke::new(1.5, t.accent));
            painter.text(
                pos2(plot.right() - 4.0, y_focus - 2.0),
                Align2::RIGHT_BOTTOM,
                format!("Focus {:.0}", fz),
                FontId::proportional(9.0),
                t.accent_text,
            );
        }
    }

    // Camera Frustum cone rays originating at physical lens apex (cam_z - ref_d).
    let doc_w = snap.doc_size.width.max(1) as f32;
    let (cam_lens_z, near_clip_z) = overhead_lens_and_near_clip_z(&snap.multiplane, doc_w, cam_z);
    let y_cam = overhead_z_to_y(cam_lens_z, range, plot).clamp(plot.top() + 8.0, plot.bottom() - 8.0);
    let dist_top = (y_cam - plot.top()).max(0.0);
    let half_w = frustum_half_width(snap.multiplane.focal_length_mm, dist_top).min(plot.width() * 0.48);
    let apex = pos2(cx, y_cam);
    let left_top = pos2(cx - half_w, plot.top());
    let right_top = pos2(cx + half_w, plot.top());
    painter.add(egui::Shape::convex_polygon(
        vec![apex, left_top, right_top],
        t.accent_soft.gamma_multiply(0.28),
        Stroke::NONE,
    ));
    let ray_stroke = Stroke::new(1.1, t.accent_text.gamma_multiply(0.60));
    painter.line_segment([apex, left_top], ray_stroke);
    painter.line_segment([apex, right_top], ray_stroke);

    // Near Clip horizontal dashed line at cam_lens_z + near_clip.
    let y_near = overhead_z_to_y(near_clip_z, range, plot);
    if y_near < y_cam && plot.y_range().contains(y_near) {
        let nc_hw = frustum_half_width(snap.multiplane.focal_length_mm, y_cam - y_near).min(plot.width() * 0.48).max(16.0);
        paint_dashed_h_line(painter, cx - nc_hw, cx + nc_hw, y_near, Stroke::new(1.1, t.warning.gamma_multiply(0.80)));
    }
}

fn layer_bar_rect(plot: Rect, y: f32) -> Rect {
    let margin_x = (plot.width() * 0.14).clamp(12.0, 42.0);
    Rect::from_min_max(pos2(plot.left() + margin_x, y - 6.0), pos2(plot.right() - margin_x, y + 6.0))
}

fn paint_overhead_layers_and_cam(
    painter: &egui::Painter,
    t: &Tokens,
    plot: Rect,
    range: OverheadDepthRange,
    snap: &MultiplaneSnapshot,
    state: &MultiplaneUiState,
    cam_z: f32,
) {
    let drag_lid = state.overhead_drag_layer.map(|(lid, _, _)| lid);
    for layer in &snap.visible_layers {
        let z = match state.overhead_drag_layer {
            Some((lid, _, cur_z)) if lid == layer.id => cur_z,
            _ => layer.z_depth,
        };
        let y = overhead_z_to_y(z, range, plot);
        if y < plot.top() - 8.0 || y > plot.bottom() + 8.0 {
            continue;
        }
        let bar = layer_bar_rect(plot, y);
        let base_col = layer_bar_color(z, t);
        let highlighted = layer.is_active || state.highlighted_layer_id == Some(layer.id) || drag_lid == Some(layer.id);
        let stroke = if highlighted { Stroke::new(1.8, t.accent) } else { Stroke::new(1.0, base_col) };
        painter.rect_filled(bar, CornerRadius::from(3.0), base_col.gamma_multiply(0.28));
        painter.rect_stroke(bar, CornerRadius::from(3.0), stroke, StrokeKind::Inside);

        let name = sanitize_ascii_truncated(&layer.name, 14);
        let lbl = format!("{name} ({z:.0})");
        painter.text(pos2(bar.left() + 4.0, bar.center().y), Align2::LEFT_CENTER, lbl, FontId::proportional(9.5), t.text);
    }

    let doc_w = snap.doc_size.width.max(1) as f32;
    let (cam_lens_z, _) = overhead_lens_and_near_clip_z(&snap.multiplane, doc_w, cam_z);
    let y_cam = overhead_z_to_y(cam_lens_z, range, plot).clamp(plot.top() + 8.0, plot.bottom() - 8.0);
    let cam_pos = pos2(plot.center().x, y_cam);
    let tri = vec![
        pos2(cam_pos.x, cam_pos.y - 7.0),
        pos2(cam_pos.x - 8.0, cam_pos.y + 6.0),
        pos2(cam_pos.x + 8.0, cam_pos.y + 6.0),
    ];
    let cam_fill = if state.overhead_drag_cam.is_some() { t.warning } else { t.accent };
    painter.add(egui::Shape::convex_polygon(tri, cam_fill, Stroke::new(1.2, t.primary_text)));
    painter.text(
        pos2(cam_pos.x + 12.0, cam_pos.y),
        Align2::LEFT_CENTER,
        format!("CAM {:.0}", cam_z),
        FontId::proportional(9.5),
        t.accent_text,
    );
}

fn hit_test_overhead_layer<'a>(
    pos: Pos2,
    plot: Rect,
    range: OverheadDepthRange,
    snap: &'a MultiplaneSnapshot,
    state: &MultiplaneUiState,
) -> Option<&'a OverheadLayerEntry> {
    let mut best: Option<(&OverheadLayerEntry, f32)> = None;
    for layer in &snap.visible_layers {
        let z = match state.overhead_drag_layer {
            Some((lid, _, cur_z)) if lid == layer.id => cur_z,
            _ => layer.z_depth,
        };
        let y = overhead_z_to_y(z, range, plot);
        let bar = layer_bar_rect(plot, y);
        let dy = (pos.y - y).abs();
        if dy <= OVERHEAD_HIT_HALF_H && pos.x >= bar.left() - 6.0 && pos.x <= bar.right() + 6.0 {
            let bias = if layer.is_active { -1.5 } else { 0.0 };
            let score = dy + bias;
            if best.is_none_or(|(_, best_score)| score < best_score) {
                best = Some((layer, score));
            }
        }
    }
    best.map(|(l, _)| l)
}

fn handle_overhead_drag_release(
    snap: &MultiplaneSnapshot,
    state: &MultiplaneUiState,
    out: &mut MultiplaneCollect,
) {
    if let Some((start_z, cur_z)) = state.overhead_drag_cam {
        out.set_overhead_drag_cam = Some(None);
        if (cur_z - start_z).abs() > 1e-3 {
            if snap.auto_key || snap.has_depth_key_at_frame {
                out.set_depth_preview = Some(None);
                let mut m = serde_json::Map::new();
                m.insert("frame".into(), json!(snap.frame));
                m.insert("camZ".into(), json!(cur_z));
                out.commands.push(("animation.camera.setDepthKey", cam_payload(snap, m)));
            } else {
                let preview = CameraDepthPose { cam_z: cur_z, focus_z: snap.depth_pose.focus_z };
                out.set_depth_preview = Some(Some((snap.cam_id, snap.frame, preview)));
            }
        } else if snap.auto_key || snap.has_depth_key_at_frame {
            out.set_depth_preview = Some(None);
        }
    }
    if let Some((lid, start_z, cur_z)) = state.overhead_drag_layer {
        out.set_overhead_drag_layer = Some(None);
        out.set_mp_live_preview = Some(None);
        if (cur_z - start_z).abs() > 1e-3 {
            let maintain = snap.visible_layers.iter().find(|l| l.id == lid).is_some_and(|l| l.maintain_size);
            out.commands.push(("layer.setDepth", json!({ "layer": lid, "zDepth": cur_z, "maintainSize": maintain })));
        }
    }
}

#[derive(Clone, Copy)]
struct OverheadMapGeom {
    plot: Rect,
    range: OverheadDepthRange,
    cam_pos: Pos2,
}

fn handle_overhead_hover(
    ui: &egui::Ui,
    hover_pos: Option<Pos2>,
    geom: OverheadMapGeom,
    snap: &MultiplaneSnapshot,
    state: &MultiplaneUiState,
    out: &mut MultiplaneCollect,
) {
    let Some(pos) = hover_pos else {
        if state.highlighted_layer_id.is_some() {
            out.set_highlighted_layer = Some(None);
        }
        return;
    };
    if pos.distance(geom.cam_pos) <= OVERHEAD_CAM_HIT_R {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeVertical);
        out.set_highlighted_layer = Some(None);
    } else if let Some(layer) = hit_test_overhead_layer(pos, geom.plot, geom.range, snap, state) {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeVertical);
        out.set_highlighted_layer = Some(Some(layer.id));
    } else if state.highlighted_layer_id.is_some() {
        out.set_highlighted_layer = Some(None);
    }
}

fn handle_overhead_interactions(
    ui: &egui::Ui,
    resp: &egui::Response,
    plot: Rect,
    range: OverheadDepthRange,
    snap: &MultiplaneSnapshot,
    state: &MultiplaneUiState,
    out: &mut MultiplaneCollect,
) {
    let range_lock_id = egui::Id::unique(("mp-overhead-range-lock", snap.cam_id));
    let doc_w = snap.doc_size.width.max(1) as f32;
    let ref_d = snap.multiplane.reference_distance(doc_w);
    let cam_z = state.overhead_drag_cam.map_or(snap.depth_pose.cam_z, |(_, cur)| cur);
    let (cam_lens_z, _) = overhead_lens_and_near_clip_z(&snap.multiplane, doc_w, cam_z);
    let y_cam = overhead_z_to_y(cam_lens_z, range, plot).clamp(plot.top() + 8.0, plot.bottom() - 8.0);
    let cam_pos = pos2(plot.center().x, y_cam);

    let esc = ui.ctx().input(|i| i.key_pressed(egui::Key::Escape));
    if esc && (state.overhead_drag_cam.is_some() || state.overhead_drag_layer.is_some()) {
        ui.ctx().data_mut(|d| d.remove::<OverheadDepthRange>(range_lock_id));
        out.set_overhead_drag_cam = Some(None);
        out.set_overhead_drag_layer = Some(None);
        out.set_depth_preview = Some(None);
        out.set_mp_live_preview = Some(None);
        return;
    }

    if resp.drag_started_by(egui::PointerButton::Primary)
        && let Some(pos) = resp.interact_pointer_pos()
    {
        if pos.distance(cam_pos) <= OVERHEAD_CAM_HIT_R {
            ui.ctx().data_mut(|d| d.insert_temp(range_lock_id, range));
            out.set_overhead_drag_cam = Some(Some((snap.depth_pose.cam_z, snap.depth_pose.cam_z)));
            out.set_depth_preview = Some(Some((snap.cam_id, snap.frame, snap.depth_pose)));
        } else if let Some(layer) = hit_test_overhead_layer(pos, plot, range, snap, state) {
            ui.ctx().data_mut(|d| d.insert_temp(range_lock_id, range));
            out.set_overhead_drag_layer = Some(Some((layer.id, layer.z_depth, layer.z_depth)));
            out.set_highlighted_layer = Some(Some(layer.id));
            out.set_mp_live_preview = Some(Some(camera_overlay::MultiplaneLivePreview {
                camera_id: snap.cam_id,
                multiplane: snap.multiplane.clone(),
                layer_z_override: Some((layer.id, layer.z_depth)),
            }));
        }
    }

    if resp.dragged_by(egui::PointerButton::Primary)
        && let Some(pos) = resp.interact_pointer_pos()
    {
        if let Some((start_z, _)) = state.overhead_drag_cam {
            let new_lens_z = overhead_y_to_z(pos.y, range, plot);
            let new_cam_z = photocraft_doc::camera::clamp_depth_z((new_lens_z + ref_d).round());
            out.set_overhead_drag_cam = Some(Some((start_z, new_cam_z)));
            let preview = CameraDepthPose { cam_z: new_cam_z, focus_z: snap.depth_pose.focus_z };
            out.set_depth_preview = Some(Some((snap.cam_id, snap.frame, preview)));
            ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeVertical);
        } else if let Some((lid, start_z, _)) = state.overhead_drag_layer {
            let new_z = overhead_y_to_z(pos.y, range, plot).round();
            out.set_overhead_drag_layer = Some(Some((lid, start_z, new_z)));
            out.set_highlighted_layer = Some(Some(lid));
            out.set_mp_live_preview = Some(Some(camera_overlay::MultiplaneLivePreview {
                camera_id: snap.cam_id,
                multiplane: snap.multiplane.clone(),
                layer_z_override: Some((lid, new_z)),
            }));
            ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeVertical);
        }
    }

    if resp.drag_stopped() {
        ui.ctx().data_mut(|d| d.remove::<OverheadDepthRange>(range_lock_id));
        handle_overhead_drag_release(snap, state, out);
    } else if resp.clicked()
        && let Some(pos) = resp.interact_pointer_pos()
        && let Some(layer) = hit_test_overhead_layer(pos, plot, range, snap, state)
    {
        out.set_highlighted_layer = Some(Some(layer.id));
        out.commands.push(("layer.select", json!({ "layer": layer.id, "mode": "replace" })));
    } else if state.overhead_drag_cam.is_none() && state.overhead_drag_layer.is_none() {
        let geom = OverheadMapGeom { plot, range, cam_pos };
        handle_overhead_hover(ui, resp.hover_pos(), geom, snap, state, out);
    }
}

fn draw_overhead_map_tab(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &MultiplaneSnapshot,
    state: &MultiplaneUiState,
    out: &mut MultiplaneCollect,
) {
    let range_lock_id = egui::Id::unique(("mp-overhead-range-lock", snap.cam_id));
    let is_dragging = state.overhead_drag_cam.is_some() || state.overhead_drag_layer.is_some();
    let range = if is_dragging {
        ui.ctx().data(|d| d.get_temp::<OverheadDepthRange>(range_lock_id)).unwrap_or_else(|| compute_overhead_range(snap, state))
    } else {
        ui.ctx().data_mut(|d| d.remove::<OverheadDepthRange>(range_lock_id));
        compute_overhead_range(snap, state)
    };

    let cam_z = state.overhead_drag_cam.map_or(snap.depth_pose.cam_z, |(_, cur)| cur);
    let map_h = (ui.available_height() - 22.0).max(160.0);
    let map_w = ui.available_width().max(160.0);
    let (map_rect, resp) = ui.allocate_exact_size(vec2(map_w, map_h), Sense::click_and_drag());
    let painter = ui.painter_at(map_rect);
    painter.rect_filled(map_rect, CornerRadius::from(t.radius_sm), t.card);
    painter.rect_stroke(map_rect, CornerRadius::from(t.radius_sm), Stroke::new(1.0, t.card_border), StrokeKind::Inside);

    let plot = map_rect.shrink2(vec2(8.0, 14.0));
    if plot.is_positive() {
        painter.text(pos2(plot.left() + 2.0, map_rect.top() + 2.0), Align2::LEFT_TOP, "FAR (+Z)", FontId::proportional(9.0), t.text_dim);
        painter.text(
            pos2(plot.left() + 2.0, map_rect.bottom() - 2.0),
            Align2::LEFT_BOTTOM,
            "NEAR / CAM (-Z)",
            FontId::proportional(9.0),
            t.text_dim,
        );
        paint_overhead_guides(&painter, t, plot, range, snap, cam_z);
        paint_overhead_layers_and_cam(&painter, t, plot, range, snap, state, cam_z);
        handle_overhead_interactions(ui, &resp, plot, range, snap, state, out);
    }

    ui.add_space(2.0);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(6.0, 2.0);
        ui.label(
            RichText::new(format!("Cam Z {:.0} | Focus Z {:.0}", cam_z, snap.depth_pose.focus_z))
                .size(9.5)
                .color(t.accent_text),
        );
        ui.label(RichText::new(tl!("Drag Z | Esc cancels")).size(9.5).color(t.text_dim));
    });
}

fn apply_multiplane_collect(app: &mut PhotocraftApp, ctx: &egui::Context, collect: MultiplaneCollect) {
    let ui_state = &mut app.ui.timeline.multiplane_ui;
    if let Some(v) = collect.set_dist_start_z {
        ui_state.dist_start_z = v.clamp(-MAX_DEPTH_Z, MAX_DEPTH_Z);
    }
    if let Some(v) = collect.set_dist_end_z {
        ui_state.dist_end_z = v.clamp(-MAX_DEPTH_Z, MAX_DEPTH_Z);
    }
    if let Some(v) = collect.set_dist_selected_only {
        ui_state.dist_selected_only = v;
    }
    if let Some(v) = collect.set_dist_maintain_size {
        ui_state.dist_maintain_size = v;
    }
    if let Some(drag) = collect.set_overhead_drag_layer {
        ui_state.overhead_drag_layer = drag;
    }
    if let Some(drag) = collect.set_overhead_drag_cam {
        ui_state.overhead_drag_cam = drag;
    }
    if let Some(hl) = collect.set_highlighted_layer {
        ui_state.highlighted_layer_id = hl;
    }
    if let Some(preview) = collect.set_depth_preview {
        app.ui.timeline.camera_depth_free_preview = preview;
        ctx.request_repaint();
    }
    if let Some(mp_prev) = collect.set_mp_live_preview {
        app.ui.timeline.multiplane_live_preview = mp_prev;
        ctx.request_repaint();
    }
    if collect.enable_pick_focus {
        app.ui.timeline.camera_monitor_ui.pick_focus_active = true;
    }
    if collect.open_camera_monitor {
        crate::panels::timeline_ui::queue_panel_cmd(ctx, "window.panel.cameraMonitor", true);
    }
    for (cmd, params) in collect.commands {
        if let Err(err) = app.run(cmd, params) {
            app.ui.status = err;
            app.ui.status_error = true;
        }
    }
}

/// Dockable and floating 2.5D Multiplane Studio tab body (`0`: Stage & Lens, `1`: Focus & Haze, `_`: Overhead Map).
pub fn multiplane_tab_body(app: &mut PhotocraftApp, ui: &mut egui::Ui, tab: usize) {
    let ctx = ui.ctx().clone();
    let t = Tokens::get(&ctx);
    let Some(snap) = build_snapshot(app) else {
        ui.add_space(6.0);
        ui.label(RichText::new(tl!("Create a timeline to use Multiplane Studio.")).color(t.text_dim));
        return;
    };

    let state = app.ui.timeline.multiplane_ui.clone();
    let mut collect = MultiplaneCollect::default();
    egui::Frame::NONE.inner_margin(egui::Margin::same(6)).show(ui, |ui| {
        draw_header_bar(ui, &t, &snap, &mut collect);
        match tab {
            0 => {
                egui::ScrollArea::vertical()
                    .id_salt(egui::Id::unique("mp-stage-lens-scroll"))
                    .auto_shrink([false, false])
                    .show(ui, |ui| draw_stage_and_lens_tab(ui, &t, &snap, &state, &mut collect));
            }
            1 => {
                egui::ScrollArea::vertical()
                    .id_salt(egui::Id::unique("mp-focus-haze-scroll"))
                    .auto_shrink([false, false])
                    .show(ui, |ui| draw_focus_and_haze_tab(ui, &t, &snap, &mut collect));
            }
            _ => {
                draw_overhead_map_tab(ui, &t, &snap, &state, &mut collect);
            }
        }
    });
    apply_multiplane_collect(app, &ctx, collect);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overhead_map_z_y_projection_round_trip_and_degenerate_safety() {
        let range = OverheadDepthRange::from_samples(&[-400.0, 0.0, 800.0]);
        assert!(range.min_z < -400.0);
        assert!(range.max_z > 800.0);

        let rect = Rect::from_min_max(pos2(10.0, 20.0), pos2(210.0, 320.0));
        for z in [-400.0_f32, -125.5, 0.0, 250.0, 800.0] {
            let y = overhead_z_to_y(z, range, rect);
            assert!(y.is_finite() && (rect.top()..=rect.bottom()).contains(&y));
            let back = overhead_y_to_z(y, range, rect);
            assert!((back - z).abs() < 1e-2, "round-trip mismatch for z={z}: got {back}");
        }
        // Near/lower Z sits closer to bottom (larger Y); Far/higher Z sits closer to top (smaller Y).
        assert!(overhead_z_to_y(-400.0, range, rect) > overhead_z_to_y(800.0, range, rect));

        // Empty or degenerate sample lists must produce valid finite ranges without panicking.
        let empty = OverheadDepthRange::from_samples(&[]);
        assert!(empty.max_z - empty.min_z >= OVERHEAD_MIN_SPAN);
        let single = OverheadDepthRange::from_samples(&[0.0, f32::NAN, f32::INFINITY]);
        assert!(single.min_z.is_finite() && single.max_z.is_finite() && single.max_z > single.min_z);

        let zero_rect = Rect::from_min_size(pos2(0.0, 0.0), vec2(0.0, 0.0));
        assert!(overhead_z_to_y(100.0, single, zero_rect).is_finite());
        assert!(overhead_y_to_z(50.0, single, zero_rect).is_finite());
    }

    #[test]
    fn frustum_half_width_scales_inversely_with_focal_length() {
        let wide = frustum_half_width(18.0, 120.0);
        let standard = frustum_half_width(50.0, 120.0);
        let tele = frustum_half_width(135.0, 120.0);
        assert!(wide > standard && standard > tele && tele > 0.0, "expected 18mm ({wide}) > 50mm ({standard}) > 135mm ({tele})");
        assert!(frustum_half_width(f32::NAN, 100.0).is_finite());
        assert_eq!(frustum_half_width(50.0, -10.0), 0.0);
    }

    #[test]
    fn multiplane_ui_state_defaults_and_serde_round_trip() {
        let def = MultiplaneUiState::default();
        assert!((def.dist_start_z - (-400.0)).abs() < 1e-4);
        assert!((def.dist_end_z - 800.0).abs() < 1e-4);
        assert!(!def.dist_selected_only);
        assert!(def.dist_maintain_size);
        assert!(def.overhead_drag_layer.is_none());
        assert!(def.overhead_drag_cam.is_none());
        assert!(def.highlighted_layer_id.is_none());

        let from_empty: MultiplaneUiState = serde_json::from_str("{}").expect("empty object defaults");
        assert_eq!(from_empty, def);

        // Legacy saved prefs containing "active_tab" must still deserialize cleanly.
        let legacy_json = r#"{"active_tab":"OverheadMap","dist_start_z":-150.0,"dist_end_z":600.0}"#;
        let from_legacy: MultiplaneUiState = serde_json::from_str(legacy_json).expect("legacy active_tab JSON deserializes");
        assert!((from_legacy.dist_start_z - (-150.0)).abs() < 1e-4);
        assert!((from_legacy.dist_end_z - 600.0).abs() < 1e-4);
        assert!(!from_legacy.dist_selected_only);
        assert!(from_legacy.dist_maintain_size);

        let custom = MultiplaneUiState {
            dist_start_z: -250.0,
            dist_end_z: 1200.0,
            dist_selected_only: true,
            dist_maintain_size: false,
            overhead_drag_layer: Some((9, 0.0, 150.0)),
            overhead_drag_cam: Some((0.0, 300.0)),
            highlighted_layer_id: Some(9),
        };
        let json = serde_json::to_string(&custom).expect("serialize");
        let restored: MultiplaneUiState = serde_json::from_str(&json).expect("deserialize");
        assert!((restored.dist_start_z - (-250.0)).abs() < 1e-4);
        assert!((restored.dist_end_z - 1200.0).abs() < 1e-4);
        assert!(restored.dist_selected_only);
        assert!(!restored.dist_maintain_size);
        // Transient drag / highlight fields must be skipped on serde round-trip.
        assert!(restored.overhead_drag_layer.is_none());
        assert!(restored.overhead_drag_cam.is_none());
        assert!(restored.highlighted_layer_id.is_none());
    }

    fn test_snapshot(auto_key: bool, has_depth_keys: bool, has_depth_key_at_frame: bool) -> MultiplaneSnapshot {
        MultiplaneSnapshot {
            cam_id: 7,
            cam_name: "Camera 1".to_owned(),
            has_camera: true,
            frame: 12,
            doc_size: photocraft_geom::Size { width: 1920, height: 1080 },
            auto_key,
            multiplane: CameraMultiplane { enabled: true, ..Default::default() },
            depth_pose: CameraDepthPose { cam_z: 100.0, focus_z: 200.0 },
            has_depth_keys,
            has_depth_key_at_frame,
            active_layer: None,
            visible_layers: Vec::new(),
            selected_layer_ids: Vec::new(),
        }
    }

    #[test]
    fn depth_slider_respects_auto_key_off_and_zero_delta_overhead_release_preserves_preview() {
        // Auto-Key OFF on an unkeyed frame with existing depth keys -> preview only, no setDepthKey command.
        let snap_preview = test_snapshot(false, true, false);
        let mut out_cam = MultiplaneCollect::default();
        commit_depth_slider_value(&snap_preview, DepthSliderChannel::CamZ, 240.0, &mut out_cam);
        assert!(out_cam.commands.is_empty(), "CamZ must not emit setDepthKey when Auto-Key is OFF on an unkeyed frame");
        assert_eq!(out_cam.set_depth_preview, Some(Some((7, 12, CameraDepthPose { cam_z: 240.0, focus_z: 200.0 }))));

        let mut out_focus = MultiplaneCollect::default();
        commit_depth_slider_value(&snap_preview, DepthSliderChannel::FocusZ, 360.0, &mut out_focus);
        assert!(out_focus.commands.is_empty(), "FocusZ must not emit setDepthKey when Auto-Key is OFF on an unkeyed frame");
        assert_eq!(out_focus.set_depth_preview, Some(Some((7, 12, CameraDepthPose { cam_z: 100.0, focus_z: 360.0 }))));

        // Auto-Key ON -> emits setDepthKey and clears preview.
        let snap_autokey = test_snapshot(true, true, false);
        let mut out_ak_cam = MultiplaneCollect::default();
        commit_depth_slider_value(&snap_autokey, DepthSliderChannel::CamZ, 240.0, &mut out_ak_cam);
        assert_eq!(out_ak_cam.commands.len(), 1);
        assert_eq!(out_ak_cam.commands[0].0, "animation.camera.setDepthKey");
        assert_eq!(out_ak_cam.set_depth_preview, Some(None));

        let mut out_ak_focus = MultiplaneCollect::default();
        commit_depth_slider_value(&snap_autokey, DepthSliderChannel::FocusZ, 360.0, &mut out_ak_focus);
        assert_eq!(out_ak_focus.commands.len(), 1);
        assert_eq!(out_ak_focus.commands[0].0, "animation.camera.setDepthKey");
        assert_eq!(out_ak_focus.set_depth_preview, Some(None));

        // Existing depth key at current frame (even with Auto-Key OFF) -> updates keyframe via setDepthKey.
        let snap_keyed = test_snapshot(false, true, true);
        let mut out_kf = MultiplaneCollect::default();
        commit_depth_slider_value(&snap_keyed, DepthSliderChannel::CamZ, 180.0, &mut out_kf);
        assert_eq!(out_kf.commands.len(), 1);
        assert_eq!(out_kf.commands[0].0, "animation.camera.setDepthKey");
        assert_eq!(out_kf.set_depth_preview, Some(None));

        // Zero-delta Overhead Map camera release with Auto-Key OFF preserves any active unkeyed preview.
        let state_zero_drag = MultiplaneUiState {
            overhead_drag_cam: Some((100.0, 100.0)),
            ..Default::default()
        };
        let mut out_release = MultiplaneCollect::default();
        handle_overhead_drag_release(&snap_preview, &state_zero_drag, &mut out_release);
        assert_eq!(out_release.set_overhead_drag_cam, Some(None));
        assert!(out_release.set_depth_preview.is_none(), "zero-delta release with Auto-Key OFF must not wipe unkeyed preview");
        assert!(out_release.commands.is_empty());
    }

    #[test]
    fn overhead_map_places_lens_at_cam_z_minus_ref_d_and_near_clip_ahead() {
        let mp = CameraMultiplane {
            enabled: true,
            focal_length_mm: 36.0,
            near_clip: 120.0,
            ..Default::default()
        };
        let doc_w = 1920.0_f32;
        let ref_d = mp.reference_distance(doc_w);
        assert!((ref_d - 1920.0).abs() < 1e-2, "expected ref_d == doc_w at 36mm, got {ref_d}");

        let cam_z = 250.0_f32;
        let (cam_lens_z, near_clip_z) = overhead_lens_and_near_clip_z(&mp, doc_w, cam_z);
        assert!((cam_lens_z - (cam_z - ref_d)).abs() < 1e-3);
        assert!((near_clip_z - (cam_lens_z + mp.near_clip)).abs() < 1e-3);
        assert!(near_clip_z > cam_lens_z, "near clip plane must sit ahead of lens apex");

        // Round-trip drag inverse recovers exact cam_z without jumping by -ref_d.
        let range = OverheadDepthRange::from_samples(&[cam_lens_z, near_clip_z, 0.0, 500.0]);
        let plot = Rect::from_min_max(pos2(10.0, 20.0), pos2(210.0, 320.0));
        let y_lens = overhead_z_to_y(cam_lens_z, range, plot);
        let recovered_lens_z = overhead_y_to_z(y_lens, range, plot);
        let recovered_cam_z = photocraft_doc::camera::clamp_depth_z((recovered_lens_z + ref_d).round());
        assert!((recovered_cam_z - cam_z).abs() < 1e-3, "expected {cam_z}, got {recovered_cam_z}");
    }
}
