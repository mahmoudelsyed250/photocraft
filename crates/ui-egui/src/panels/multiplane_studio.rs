//! Independent dockable/floating 2.5D Multiplane Studio panel:
//! Stage & Lens controls, Depth of Field & Atmospheric Haze controls,
//! an interactive top-down Overhead Stage Map, and 2.5D Particles controls.

use egui::{Align2, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, pos2, vec2};
use photocraft_doc::camera::{
    CameraDepthPose, CameraFxChannelId, CameraMultiplane, CameraParticles, CameraTrack, DEFAULT_FOCAL_LENGTH_MM, DEFAULT_NEAR_CLIP,
    FULL_FRAME_SENSOR_MM, MAX_DEPTH_Z, MAX_DOF_APERTURE, MAX_DOF_BLUR_RADIUS, MAX_FOCAL_LENGTH_MM, MAX_NEAR_CLIP, MAX_PARTICLE_COUNT,
    MAX_PARTICLE_LAYERS, MAX_PARTICLE_SIZE_PX, MAX_PARTICLE_SPEED_PX_S, MAX_PARTICLE_TURBULENCE_PX, MIN_FOCAL_LENGTH_MM, MIN_NEAR_CLIP,
    MIN_PARTICLE_SIZE_PX, ParticleKind, ParticleLayerSlot, clamp_depth_z,
};
use photocraft_doc::motion::{AnimChannelId, LayerMotion, ScalarTrack};
use photocraft_doc::{Document, Layer, LayerId};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::canvas::camera_overlay;
use crate::panels::layer_motion_panel::{
    ChannelKeyState, LayerMotionLivePreview, MayaChannelMenuCtx, MayaChannelMenuOut, channel_field_style, channel_key_state,
    paint_key_diamond_button, preview_motion_with_channels, show_maya_channel_context_menu,
};
use crate::panels::timeline_camera::{FxChannelMenuActions, FxChannelMenuSpec, paint_camera_fx_context_menu};
use crate::theme::Tokens;

const OVERHEAD_MIN_SPAN: f32 = 200.0;
const OVERHEAD_MIN_PAD: f32 = 120.0;
const OVERHEAD_DEFAULT_MIN_Z: f32 = -500.0;
const OVERHEAD_DEFAULT_MAX_Z: f32 = 900.0;
const OVERHEAD_CAM_HIT_R: f32 = 10.0;
const FOCUS_BAND_UI_MAX: f32 = MAX_DEPTH_Z;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MultiplaneUiState {
    pub dist_start_z: f32,
    pub dist_end_z: f32,
    pub dist_selected_only: bool,
    pub dist_maintain_size: bool,
    #[serde(default)]
    pub active_particle_layer: usize,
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
            active_particle_layer: 0,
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
    display_z_depth: f32,
    maintain_size: bool,
    locked: bool,
    committed_motion: LayerMotion,
    effective_motion: LayerMotion,
}

#[derive(Clone, Debug)]
struct OverheadLayerEntry {
    id: u64,
    name: String,
    z_depth: f32,
    display_z_depth: f32,
    maintain_size: bool,
    is_active: bool,
    locked: bool,
    committed_motion: LayerMotion,
    effective_motion: LayerMotion,
}

struct MultiplaneSnapshot {
    doc_id: u64,
    cam_id: u64,
    cam_name: String,
    has_camera: bool,
    camera_enabled: bool,
    cam_locked: bool,
    frame: usize,
    doc_size: photocraft_geom::Size,
    auto_key: bool,
    layer_auto_key: bool,
    multiplane: CameraMultiplane,
    effective_haze: photocraft_doc::CameraHaze,
    active_particle_layer: usize,
    particles: CameraParticles,
    effective_particles: CameraParticles,
    particle_layers: Vec<CameraParticles>,
    eval_particle_layers: Vec<CameraParticles>,
    fx_tracks: std::collections::BTreeMap<CameraFxChannelId, ScalarTrack>,
    depth_pose: CameraDepthPose,
    cam_z_state: ChannelKeyState,
    focus_z_state: ChannelKeyState,
    default_tangent: photocraft_doc::CameraInterp,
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
    set_particles_live_preview: Option<Option<camera_overlay::CameraParticlesLivePreview>>,
    set_camera_fx_preview: Option<Option<camera_overlay::CameraFxLivePreview>>,
    set_active_particle_layer: Option<usize>,
    set_motion_live_preview: Option<Option<LayerMotionLivePreview>>,
    open_camera_monitor: bool,
    open_graph: Option<(LayerId, AnimChannelId)>,
    open_camera_fx_graph: Option<(u64, CameraFxChannelId)>,
    open_camera_channel_graph: Option<(u64, photocraft_doc::CameraTransformChannelId)>,
    enable_pick_focus: bool,
    commands: Vec<(&'static str, Value)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DepthSliderChannel {
    CamZ,
    FocusZ,
}

impl DepthSliderChannel {
    fn channel_id(self) -> photocraft_doc::CameraTransformChannelId {
        match self {
            Self::CamZ => photocraft_doc::CameraTransformChannelId::CamZ,
            Self::FocusZ => photocraft_doc::CameraTransformChannelId::FocusZ,
        }
    }
}

fn camera_depth_channel_state(snap: &MultiplaneSnapshot, channel: DepthSliderChannel) -> ChannelKeyState {
    match channel {
        DepthSliderChannel::CamZ => snap.cam_z_state,
        DepthSliderChannel::FocusZ => snap.focus_z_state,
    }
}

fn depth_diamond_tooltip(state: ChannelKeyState, frame: usize) -> String {
    match state {
        ChannelKeyState::Static => format!("Keyable (Static across frames) - Click to set key at F{}", frame + 1),
        ChannelKeyState::InBetween => format!("Keyed on other frames (Interpolated at F{}) - Click to set key here", frame + 1),
        ChannelKeyState::Keyed => format!("Keyed at F{} - Click to delete key", frame + 1),
    }
}

fn camera_depth_diamond_tooltip(channel: DepthSliderChannel, state: ChannelKeyState, frame: usize) -> String {
    let lbl = channel.channel_id().label();
    match state {
        ChannelKeyState::Static => format!("{lbl} static - Click to set key at F{}", frame + 1),
        ChannelKeyState::InBetween => format!("{lbl} interpolated at F{} - Click to set key here", frame + 1),
        ChannelKeyState::Keyed => format!("{lbl} keyed at F{} - Click to delete key", frame + 1),
    }
}

fn depth_channel_key_payload(snap: &MultiplaneSnapshot, channel: DepthSliderChannel, value: f32, include_interp: bool) -> Value {
    let mut m = serde_json::Map::new();
    m.insert("frame".into(), json!(snap.frame as u32));
    m.insert("channel".into(), json!(channel.channel_id().id()));
    m.insert("value".into(), json!(value));
    if include_interp {
        m.insert("interp".into(), crate::panels::timeline_camera::camera_interp_json(snap.default_tangent));
    }
    cam_payload(snap, m)
}

fn depth_multiplane_payload(snap: &MultiplaneSnapshot, channel: DepthSliderChannel, value: f32) -> Value {
    let mut m = serde_json::Map::new();
    match channel {
        DepthSliderChannel::CamZ => {
            m.insert("camZ".into(), json!(value));
        }
        DepthSliderChannel::FocusZ => {
            m.insert("dof".into(), json!({ "focusZ": value }));
        }
    }
    cam_payload(snap, m)
}

fn apply_camera_depth_diamond_click(
    snap: &MultiplaneSnapshot,
    channel: DepthSliderChannel,
    key_state: ChannelKeyState,
    committed_value: Option<f32>,
    out: &mut MultiplaneCollect,
) {
    if let Some(v) = committed_value {
        match key_state {
            ChannelKeyState::Static => {
                let expected_mp = depth_multiplane_payload(snap, channel, v);
                out.commands.retain(|(cmd, p)| !(*cmd == "animation.camera.setMultiplane" && *p == expected_mp));
                out.set_depth_preview = Some(None);
                out.commands
                    .push(("animation.camera.setChannelKey", depth_channel_key_payload(snap, channel, v, true)));
            }
            ChannelKeyState::InBetween => {
                if !snap.auto_key {
                    let key_payload = depth_channel_key_payload(snap, channel, v, true);
                    let already_queued = out
                        .commands
                        .iter()
                        .any(|(cmd, p)| *cmd == "animation.camera.setChannelKey" && *p == key_payload);
                    if !already_queued {
                        out.set_depth_preview = Some(None);
                        out.commands.push(("animation.camera.setChannelKey", key_payload));
                    }
                }
            }
            ChannelKeyState::Keyed => {}
        }
        return;
    }
    out.set_depth_preview = Some(None);
    if key_state == ChannelKeyState::Keyed {
        let mut m = serde_json::Map::new();
        m.insert("items".into(), json!([{ "channel": channel.channel_id().id(), "frames": [snap.frame as u32] }]));
        out.commands.push(("animation.camera.deleteChannelKeys", cam_payload(snap, m)));
        return;
    }
    let val = match channel {
        DepthSliderChannel::CamZ => snap.depth_pose.cam_z,
        DepthSliderChannel::FocusZ => snap.depth_pose.focus_z,
    };
    out.commands
        .push(("animation.camera.setChannelKey", depth_channel_key_payload(snap, channel, val, true)));
}

fn commit_depth_slider_value(
    snap: &MultiplaneSnapshot,
    channel: DepthSliderChannel,
    value: f32,
    out: &mut MultiplaneCollect,
) {
    let kstate = camera_depth_channel_state(snap, channel);
    if kstate != ChannelKeyState::Static {
        if snap.auto_key || kstate == ChannelKeyState::Keyed {
            out.set_depth_preview = Some(None);
            out.commands.push((
                "animation.camera.setChannelKey",
                depth_channel_key_payload(snap, channel, value, kstate != ChannelKeyState::Keyed),
            ));
        } else {
            let preview = match channel {
                DepthSliderChannel::CamZ => CameraDepthPose { cam_z: value, focus_z: snap.depth_pose.focus_z },
                DepthSliderChannel::FocusZ => CameraDepthPose { cam_z: snap.depth_pose.cam_z, focus_z: value },
            };
            out.set_depth_preview = Some(Some((snap.cam_id, snap.frame, preview)));
        }
    } else {
        out.set_depth_preview = Some(None);
        out.commands
            .push(("animation.camera.setMultiplane", depth_multiplane_payload(snap, channel, value)));
    }
}

fn paint_depth_channel_context_menu(
    resp: &egui::Response,
    snap: &MultiplaneSnapshot,
    channel: DepthSliderChannel,
    cur_val: f32,
    out: &mut MultiplaneCollect,
) {
    let ch = channel.channel_id();
    let tr = match channel {
        DepthSliderChannel::CamZ => (!snap.multiplane.cam_z_track.is_empty()).then_some(&snap.multiplane.cam_z_track),
        DepthSliderChannel::FocusZ => (!snap.multiplane.focus_z_track.is_empty()).then_some(&snap.multiplane.focus_z_track),
    };
    let f = snap.frame as u32;
    let key = tr.and_then(|t| t.key_at(f)).copied();
    let has_track = tr.is_some();
    let has_key = key.is_some();
    let prev_key = tr.and_then(|t| t.prev_key_frame(f));
    let next_key = tr.and_then(|t| t.next_key_frame(f));
    let editable = !snap.cam_locked;
    let def_t_val = crate::panels::timeline_camera::camera_interp_json(snap.default_tangent);
    resp.context_menu(|ui| {
        ui.label(RichText::new(ch.label()).small().strong());
        ui.separator();
        if ui.add_enabled(editable, egui::Button::new(tl!("Set Key"))).clicked() {
            out.set_depth_preview = Some(None);
            out.commands
                .push(("animation.camera.setChannelKey", depth_channel_key_payload(snap, channel, cur_val, !has_key)));
            ui.close();
        }
        if ui.add_enabled(editable && has_track && !has_key, egui::Button::new(tl!("Insert Key (Preserve Curve)"))).clicked() {
            out.set_depth_preview = Some(None);
            let mut m = serde_json::Map::new();
            m.insert("channel".into(), json!(ch.id()));
            m.insert("frame".into(), json!(f));
            m.insert("defaultInterp".into(), def_t_val.clone());
            out.commands.push(("animation.camera.insertChannelKey", cam_payload(snap, m)));
            ui.close();
        }
        if ui.add_enabled(editable && has_key, egui::Button::new(tl!("Delete Key"))).clicked() {
            out.set_depth_preview = Some(None);
            let mut m = serde_json::Map::new();
            m.insert("items".into(), json!([{ "channel": ch.id(), "frames": [f] }]));
            out.commands.push(("animation.camera.deleteChannelKeys", cam_payload(snap, m)));
            ui.close();
        }
        ui.add_enabled_ui(editable && has_key, |ui| {
            ui.menu_button(tl!("Interpolation"), |ui| {
                for (interp, key_str, label) in [
                    (photocraft_doc::CameraInterp::Auto, "auto", "Auto"),
                    (photocraft_doc::CameraInterp::Hold, "hold", "Hold"),
                    (photocraft_doc::CameraInterp::Linear, "linear", "Linear"),
                    (photocraft_doc::CameraInterp::EaseIn, "easeIn", "Ease In"),
                    (photocraft_doc::CameraInterp::EaseOut, "easeOut", "Ease Out"),
                    (photocraft_doc::CameraInterp::EaseInOut, "easeInOut", "Ease In-Out"),
                ] {
                    if ui.selectable_label(key.is_some_and(|k| k.interp == interp), label).clicked() {
                        let mut m = serde_json::Map::new();
                        m.insert("frame".into(), json!(f));
                        m.insert("channel".into(), json!(ch.id()));
                        m.insert("interp".into(), json!(key_str));
                        out.commands.push(("animation.camera.setChannelKey", cam_payload(snap, m)));
                        ui.close();
                    }
                }
            });
        });
        ui.separator();
        if ui.add_enabled(prev_key.is_some(), egui::Button::new(tl!("Prev Key"))).clicked()
            && let Some(pf) = prev_key
        {
            out.commands.push(("timeline.setFrame", json!({ "frame": pf })));
            ui.close();
        }
        if ui.add_enabled(next_key.is_some(), egui::Button::new(tl!("Next Key"))).clicked()
            && let Some(nf) = next_key
        {
            out.commands.push(("timeline.setFrame", json!({ "frame": nf })));
            ui.close();
        }
        ui.separator();
        if ui.add_enabled(editable && has_track, egui::Button::new(tl!("Clear Channel"))).clicked() {
            let mut m = serde_json::Map::new();
            m.insert("channel".into(), json!(ch.id()));
            out.commands.push(("animation.camera.clearChannel", cam_payload(snap, m)));
            ui.close();
        }
        if ui.add_enabled(has_track, egui::Button::new(tl!("Open in Graph Editor"))).clicked() {
            out.open_camera_channel_graph = Some((snap.cam_id, ch));
            ui.close();
        }
        if ui.add_enabled(editable, egui::Button::new(tl!("Reset Value"))).clicked() {
            out.set_depth_preview = Some(None);
            if has_track {
                out.commands
                    .push(("animation.camera.setChannelKey", depth_channel_key_payload(snap, channel, 0.0, !has_key)));
            } else {
                out.commands
                    .push(("animation.camera.setMultiplane", depth_multiplane_payload(snap, channel, 0.0)));
            }
            ui.close();
        }
    });
}

fn layer_motion_depth_state(
    doc: &Document,
    layer: &Layer,
    frame: usize,
    live_preview: Option<&LayerMotionLivePreview>,
) -> (bool, LayerMotion, LayerMotion, f32) {
    let locks = doc.effective_locks(layer.id);
    let locked = locks.all || locks.pixels;
    let committed_motion = layer.anim_motion.as_deref().cloned().unwrap_or_default();
    let effective_motion = live_preview
        .filter(|p| p.doc_id == doc.id.0 && p.layer_id == layer.id.0 && p.frame == frame)
        .map_or_else(|| committed_motion.clone(), |p| p.motion.clone());
    let display_z_depth = effective_motion
        .eval_transform_at(frame, layer.z_depth)
        .depth_z
        .unwrap_or(layer.z_depth);
    (locked, committed_motion, effective_motion, display_z_depth)
}

fn collect_visible_stage_layers(
    doc: &Document,
    layers: &[Layer],
    active_id: Option<LayerId>,
    frame: usize,
    live_preview: Option<&LayerMotionLivePreview>,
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
            collect_visible_stage_layers(doc, children, active_id, frame, live_preview, out, depth + 1);
        } else {
            let (locked, committed_motion, effective_motion, display_z_depth) =
                layer_motion_depth_state(doc, layer, frame, live_preview);
            out.push(OverheadLayerEntry {
                id: layer.id.0,
                name: layer.name.clone(),
                z_depth: layer.z_depth,
                display_z_depth,
                maintain_size: layer.maintain_size,
                is_active: active_id == Some(layer.id),
                locked,
                committed_motion,
                effective_motion,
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
    let def_cam = CameraTrack::default();
    let (cam_id, cam_name, has_camera, camera_enabled, cam_locked, cam_ref) = match cam_opt {
        Some(cam) => (
            cam.id.0,
            if cam.name.trim().is_empty() { "Camera".to_owned() } else { cam.name.clone() },
            true,
            cam.enabled,
            cam.locked,
            cam,
        ),
        None => (0, "Camera".to_owned(), false, false, false, &def_cam),
    };
    let multiplane = cam_ref.multiplane.clone();
    let depth_pose = if has_camera { camera_overlay::effective_depth_pose(app, cam_ref, frame) } else { CameraDepthPose::default() };
    let particle_layers = cam_ref.all_particle_layers();
    let active_particle_layer = app
        .ui
        .timeline
        .multiplane_ui
        .active_particle_layer
        .min(particle_layers.len().saturating_sub(1));
    let fx_live = app
        .ui
        .timeline
        .camera_fx_live_preview
        .filter(|p| p.camera_id == cam_id && p.frame == frame);
    let mut eval_cam = cam_ref.clone();
    if let Some(fx) = fx_live {
        let interp = eval_cam
            .fx_track(fx.channel)
            .and_then(|t| t.key_at(frame as u32))
            .map_or(photocraft_doc::CameraInterp::Linear, |k| k.interp);
        eval_cam.set_fx_key(fx.channel, photocraft_doc::motion::ScalarKey { frame: frame as u32, value: fx.value, interp, breakdown: false });
    }
    let effective_haze = eval_cam.eval_haze_at(frame);
    let mut eval_particle_layers: Vec<CameraParticles> = (0..eval_cam.particle_layer_count())
        .filter_map(|i| eval_cam.eval_particle_layer_at(i, frame))
        .collect();
    if let Some(pt_prev) = app.ui.timeline.particles_live_preview.filter(|p| p.camera_id == cam_id)
        && let Some(slot) = eval_particle_layers.get_mut(pt_prev.layer_index)
    {
        *slot = pt_prev.particles;
    }
    let particles = particle_layers.get(active_particle_layer).copied().unwrap_or_default();
    let effective_particles = eval_particle_layers.get(active_particle_layer).copied().unwrap_or(particles);
    let fx_tracks = cam_ref.fx_tracks.clone();
    let f_u32 = frame as u32;
    let cam_z_state = if multiplane.cam_z_track.is_empty() {
        ChannelKeyState::Static
    } else if multiplane.cam_z_track.key_at(f_u32).is_some() {
        ChannelKeyState::Keyed
    } else {
        ChannelKeyState::InBetween
    };
    let focus_z_state = if multiplane.focus_z_track.is_empty() {
        ChannelKeyState::Static
    } else if multiplane.focus_z_track.key_at(f_u32).is_some() {
        ChannelKeyState::Keyed
    } else {
        ChannelKeyState::InBetween
    };
    let motion_preview = app.ui.timeline.layer_motion_live_preview.as_ref();
    let active_layer = st.active_layer.and_then(|lid| {
        st.doc.layer(lid).map(|l| {
            let (locked, committed_motion, effective_motion, display_z_depth) =
                layer_motion_depth_state(&st.doc, l, frame, motion_preview);
            ActiveLayerDepthSnap {
                id: lid.0,
                name: l.name.clone(),
                z_depth: l.z_depth,
                display_z_depth,
                maintain_size: l.maintain_size,
                locked,
                committed_motion,
                effective_motion,
            }
        })
    });
    let mut visible_layers = Vec::new();
    collect_visible_stage_layers(
        &st.doc,
        &st.doc.layers,
        st.active_layer,
        frame,
        motion_preview,
        &mut visible_layers,
        0,
    );
    let selected = st.selected_layers();
    let selected_layer_ids = collect_selected_stage_ids(&st.doc, &selected);
    Some(MultiplaneSnapshot {
        doc_id: st.doc.id.0,
        cam_id,
        cam_name,
        has_camera,
        camera_enabled,
        cam_locked,
        frame,
        doc_size: st.doc.size,
        auto_key: app.ui.timeline.camera_auto_key,
        layer_auto_key: app.ui.timeline.layer_motion_ui.auto_key,
        multiplane,
        effective_haze,
        active_particle_layer,
        particles,
        effective_particles,
        particle_layers,
        eval_particle_layers,
        fx_tracks,
        depth_pose,
        cam_z_state,
        focus_z_state,
        default_tangent: app.ui.timeline.camera_graph.default_tangent,
        active_layer,
        visible_layers,
        selected_layer_ids,
    })
}

fn particles_layer_payload(snap: &MultiplaneSnapshot, mut map: serde_json::Map<String, Value>) -> Value {
    map.insert("layerIndex".into(), json!(snap.active_particle_layer));
    cam_payload(snap, map)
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

struct DragF32Cfg<'a> {
    id: egui::Id,
    stored: f32,
    speed: f32,
    range: std::ops::RangeInclusive<f32>,
    decimals: usize,
    suffix: &'a str,
    width: Option<f32>,
}

fn add_drag_f32_widget(ui: &mut egui::Ui, val: &mut f32, cfg: &DragF32Cfg<'_>) -> egui::Response {
    let dv = egui::DragValue::new(val)
        .speed(cfg.speed)
        .range(cfg.range.clone())
        .fixed_decimals(cfg.decimals)
        .suffix(cfg.suffix);
    if let Some(w) = cfg.width {
        ui.add_sized(vec2(w, 18.0), dv)
    } else {
        ui.add(dv)
    }
}

fn drag_f32_inner(
    ui: &mut egui::Ui,
    cfg: DragF32Cfg<'_>,
    style: Option<(Color32, Stroke)>,
    enabled: bool,
) -> (DragF32Result, egui::Response) {
    let existing = ui.ctx().data(|d| d.get_temp::<DragF32Draft>(cfg.id));
    let baseline = existing.map_or(cfg.stored, |draft| draft.baseline);
    let mut val = existing.map_or(cfg.stored, |draft| draft.value);
    let resp = ui
        .add_enabled_ui(enabled, |ui| {
            if let Some((fill, stroke)) = style {
                ui.scope(|ui| {
                    let w = &mut ui.visuals_mut().widgets;
                    w.inactive.bg_fill = fill;
                    w.inactive.weak_bg_fill = fill;
                    w.inactive.bg_stroke = stroke;
                    w.hovered.bg_fill = fill;
                    w.hovered.weak_bg_fill = fill;
                    w.hovered.bg_stroke = stroke;
                    w.active.bg_stroke = stroke;
                    add_drag_f32_widget(ui, &mut val, &cfg)
                })
                .inner
            } else {
                add_drag_f32_widget(ui, &mut val, &cfg)
            }
        })
        .inner;
    let esc = ui.ctx().input(|i| i.key_pressed(egui::Key::Escape));
    let res = if resp.dragged() {
        if esc {
            ui.ctx().data_mut(|d| d.remove::<DragF32Draft>(cfg.id));
            DragF32Result { value: baseline, dragging: false, cancelled: true, committed: None }
        } else {
            ui.ctx().data_mut(|d| d.insert_temp(cfg.id, DragF32Draft { baseline, value: val }));
            DragF32Result { value: val, dragging: true, cancelled: false, committed: None }
        }
    } else if resp.drag_stopped() || resp.lost_focus() {
        ui.ctx().data_mut(|d| d.remove::<DragF32Draft>(cfg.id));
        let committed = (!esc && (val - baseline).abs() > 1e-4).then_some(val);
        DragF32Result { value: if esc { baseline } else { val }, dragging: false, cancelled: esc, committed }
    } else if esc && resp.has_focus() {
        ui.ctx().data_mut(|d| d.remove::<DragF32Draft>(cfg.id));
        DragF32Result { value: baseline, dragging: false, cancelled: true, committed: None }
    } else if resp.changed() {
        ui.ctx().data_mut(|d| d.insert_temp(cfg.id, DragF32Draft { baseline, value: val }));
        DragF32Result { value: val, dragging: false, cancelled: false, committed: None }
    } else {
        if !resp.has_focus() && !resp.dragged() {
            ui.ctx().data_mut(|d| d.remove::<DragF32Draft>(cfg.id));
        }
        DragF32Result { value: val, dragging: false, cancelled: false, committed: None }
    };
    (res, resp)
}

fn drag_f32_control(
    ui: &mut egui::Ui,
    id: egui::Id,
    stored: f32,
    speed: f32,
    range: std::ops::RangeInclusive<f32>,
    suffix: &str,
) -> DragF32Result {
    let (res, resp) = drag_f32_inner(ui, DragF32Cfg { id, stored, speed, range, decimals: 1, suffix, width: None }, None, true);
    let _ = resp.on_hover_text(tl!("Global camera parameter (applies across all frames)"));
    res
}

#[derive(Clone, Copy)]
struct DragU64Draft {
    baseline: u64,
    value: u64,
}

struct DragU64Result {
    value: u64,
    dragging: bool,
    cancelled: bool,
    committed: Option<u64>,
}

fn drag_u64_inner(
    ui: &mut egui::Ui,
    id: egui::Id,
    stored: u64,
    speed: f64,
    range: std::ops::RangeInclusive<u64>,
    style: Option<(Color32, Stroke)>,
    width: Option<f32>,
) -> (DragU64Result, egui::Response) {
    let existing = ui.ctx().data(|d| d.get_temp::<DragU64Draft>(id));
    let baseline = existing.map_or(stored, |draft| draft.baseline);
    let mut val = existing.map_or(stored, |draft| draft.value);
    let resp = ui
        .scope(|ui| {
            if let Some((bg, stroke)) = style {
                ui.visuals_mut().widgets.inactive.weak_bg_fill = bg;
                ui.visuals_mut().widgets.inactive.bg_fill = bg;
                ui.visuals_mut().widgets.inactive.bg_stroke = stroke;
            }
            let dv = egui::DragValue::new(&mut val).speed(speed).range(range);
            if let Some(w) = width {
                ui.add_sized(vec2(w, 18.0), dv)
            } else {
                ui.add(dv)
            }
        })
        .inner;
    let esc = ui.ctx().input(|i| i.key_pressed(egui::Key::Escape));
    let result = if resp.dragged() {
        if esc {
            ui.ctx().data_mut(|d| d.remove::<DragU64Draft>(id));
            DragU64Result { value: baseline, dragging: false, cancelled: true, committed: None }
        } else {
            ui.ctx().data_mut(|d| d.insert_temp(id, DragU64Draft { baseline, value: val }));
            DragU64Result { value: val, dragging: true, cancelled: false, committed: None }
        }
    } else if resp.drag_stopped() || resp.lost_focus() {
        ui.ctx().data_mut(|d| d.remove::<DragU64Draft>(id));
        let committed = (!esc && val != baseline).then_some(val);
        DragU64Result { value: if esc { baseline } else { val }, dragging: false, cancelled: esc, committed }
    } else if esc && resp.has_focus() {
        ui.ctx().data_mut(|d| d.remove::<DragU64Draft>(id));
        DragU64Result { value: baseline, dragging: false, cancelled: true, committed: None }
    } else if resp.changed() {
        ui.ctx().data_mut(|d| d.insert_temp(id, DragU64Draft { baseline, value: val }));
        DragU64Result { value: val, dragging: false, cancelled: false, committed: None }
    } else {
        if !resp.has_focus() && !resp.dragged() {
            ui.ctx().data_mut(|d| d.remove::<DragU64Draft>(id));
        }
        DragU64Result { value: val, dragging: false, cancelled: false, committed: None }
    };
    (result, resp)
}

fn drag_u64_control(
    ui: &mut egui::Ui,
    id: egui::Id,
    stored: u64,
    speed: f64,
    range: std::ops::RangeInclusive<u64>,
) -> DragU64Result {
    let (res, resp) = drag_u64_inner(ui, id, stored, speed, range, None, None);
    let _ = resp.on_hover_text(tl!("Global camera parameter (applies across all frames)"));
    res
}

fn particles_z_bounds(stored_min: f32, stored_max: f32, editing_min: bool, value: f32) -> (f32, f32) {
    let clamped = clamp_depth_z(value);
    let s_min = clamp_depth_z(stored_min);
    let s_max = clamp_depth_z(stored_max).max(s_min);
    if editing_min {
        (clamped, s_max.max(clamped))
    } else {
        (s_min.min(clamped), clamped)
    }
}

fn particles_z_commit_payload(snap: &MultiplaneSnapshot, editing_min: bool, value: f32) -> Value {
    let (z_min, z_max) = particles_z_bounds(snap.particles.z_min, snap.particles.z_max, editing_min, value);
    let mut m = serde_json::Map::new();
    m.insert("zMin".into(), json!(z_min));
    m.insert("zMax".into(), json!(z_max));
    particles_layer_payload(snap, m)
}

fn next_particle_seed(seed: u64) -> u64 {
    let mut z = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    let next = (z % 999_999) + 1;
    if next == seed { (next % 999_999) + 1 } else { next }
}

struct LayerZTarget<'a> {
    id: u64,
    z_depth: f32,
    display_z_depth: f32,
    locked: bool,
    committed_motion: &'a LayerMotion,
    effective_motion: &'a LayerMotion,
}

fn apply_keyable_layer_z_drag_result(
    snap: &MultiplaneSnapshot,
    target: &LayerZTarget<'_>,
    res: &DragF32Result,
    out: &mut MultiplaneCollect,
) {
    let key_state = channel_key_state(target.committed_motion, AnimChannelId::DepthZ, snap.frame as u32);
    if key_state == ChannelKeyState::Static {
        if res.dragging {
            out.set_mp_live_preview = Some(Some(camera_overlay::MultiplaneLivePreview {
                camera_id: snap.cam_id,
                multiplane: snap.multiplane.clone(),
                layer_z_override: Some((target.id, res.value)),
            }));
        } else if res.cancelled {
            out.set_mp_live_preview = Some(None);
        } else if let Some(v) = res.committed {
            out.set_mp_live_preview = Some(None);
            out.commands.push(("layer.setDepth", json!({ "layer": target.id, "zDepth": v })));
        }
        return;
    }
    if res.dragging {
        out.set_motion_live_preview = Some(Some(preview_motion_with_channels(
            snap.doc_id,
            target.id,
            snap.frame,
            target.effective_motion,
            &[(AnimChannelId::DepthZ, res.value)],
            true,
        )));
    } else if res.cancelled {
        out.set_motion_live_preview = Some(None);
    } else if let Some(v) = res.committed {
        if snap.layer_auto_key || key_state == ChannelKeyState::Keyed {
            out.set_motion_live_preview = Some(None);
            let mut m = serde_json::Map::new();
            m.insert("layer".into(), json!(target.id));
            m.insert("frame".into(), json!(snap.frame as u32));
            m.insert("channel".into(), json!(AnimChannelId::DepthZ.id()));
            m.insert("value".into(), json!(v));
            if key_state != ChannelKeyState::Keyed {
                m.insert(
                    "interp".into(),
                    crate::panels::timeline_layer_graph::motion_interp_json_val(snap.default_tangent),
                );
            }
            out.commands.push(("animation.motion.setKey", Value::Object(m)));
        } else {
            out.set_motion_live_preview = Some(Some(preview_motion_with_channels(
                snap.doc_id,
                target.id,
                snap.frame,
                target.effective_motion,
                &[(AnimChannelId::DepthZ, v)],
                false,
            )));
        }
    }
}

fn apply_layer_z_diamond_click(
    snap: &MultiplaneSnapshot,
    target: &LayerZTarget<'_>,
    key_state: ChannelKeyState,
    effective_z: f32,
    just_committed: bool,
    out: &mut MultiplaneCollect,
) {
    if target.locked {
        return;
    }
    let frame_u32 = snap.frame as u32;
    if just_committed {
        match key_state {
            ChannelKeyState::Static => {
                let committed_cmd = ("layer.setDepth", json!({ "layer": target.id, "zDepth": effective_z }));
                out.commands.retain(|(cmd, p)| !(*cmd == committed_cmd.0 && *p == committed_cmd.1));
                out.set_mp_live_preview = Some(None);
                out.set_motion_live_preview = Some(None);
                out.commands.push((
                    "animation.motion.setKey",
                    json!({
                        "layer": target.id,
                        "frame": frame_u32,
                        "channel": AnimChannelId::DepthZ.id(),
                        "value": effective_z,
                        "interp": crate::panels::timeline_layer_graph::motion_interp_json_val(snap.default_tangent),
                    }),
                ));
            }
            ChannelKeyState::InBetween => {
                if !snap.layer_auto_key {
                    let already_queued = out.commands.iter().any(|(cmd, p)| {
                        *cmd == "animation.motion.setKey"
                            && p.get("layer").and_then(Value::as_u64) == Some(target.id)
                            && p.get("frame").and_then(Value::as_u64) == Some(u64::from(frame_u32))
                            && (p.get("channel").and_then(Value::as_str) == Some(AnimChannelId::DepthZ.id())
                                || p.get("channels")
                                    .and_then(Value::as_object)
                                    .is_some_and(|m| m.contains_key(AnimChannelId::DepthZ.id())))
                    });
                    if !already_queued {
                        out.set_motion_live_preview = Some(None);
                        out.commands.push((
                            "animation.motion.setKey",
                            json!({
                                "layer": target.id,
                                "frame": frame_u32,
                                "channel": AnimChannelId::DepthZ.id(),
                                "value": effective_z,
                                "interp": crate::panels::timeline_layer_graph::motion_interp_json_val(snap.default_tangent),
                            }),
                        ));
                    }
                }
            }
            ChannelKeyState::Keyed => {}
        }
        return;
    }
    out.set_mp_live_preview = Some(None);
    out.set_motion_live_preview = Some(None);
    if key_state == ChannelKeyState::Keyed {
        out.commands.push((
            "animation.motion.deleteKey",
            json!({ "layer": target.id, "frame": frame_u32, "channel": AnimChannelId::DepthZ.id() }),
        ));
    } else {
        out.commands.push((
            "animation.motion.setKey",
            json!({
                "layer": target.id,
                "frame": frame_u32,
                "channel": AnimChannelId::DepthZ.id(),
                "value": effective_z,
                "interp": crate::panels::timeline_layer_graph::motion_interp_json_val(snap.default_tangent),
            }),
        ));
    }
}

fn apply_layer_z_quick_preset(
    snap: &MultiplaneSnapshot,
    target: &LayerZTarget<'_>,
    z_val: f32,
    out: &mut MultiplaneCollect,
) {
    let key_state = channel_key_state(target.committed_motion, AnimChannelId::DepthZ, snap.frame as u32);
    if key_state == ChannelKeyState::Static {
        out.set_mp_live_preview = Some(None);
        out.commands.push(("layer.setDepth", json!({ "layer": target.id, "zDepth": z_val })));
        return;
    }
    if target.locked {
        return;
    }
    if snap.layer_auto_key || key_state == ChannelKeyState::Keyed {
        out.set_motion_live_preview = Some(None);
        let mut m = serde_json::Map::new();
        m.insert("layer".into(), json!(target.id));
        m.insert("frame".into(), json!(snap.frame as u32));
        m.insert("channel".into(), json!(AnimChannelId::DepthZ.id()));
        m.insert("value".into(), json!(z_val));
        if key_state != ChannelKeyState::Keyed {
            m.insert(
                "interp".into(),
                crate::panels::timeline_layer_graph::motion_interp_json_val(snap.default_tangent),
            );
        }
        out.commands.push(("animation.motion.setKey", Value::Object(m)));
    } else {
        out.set_motion_live_preview = Some(Some(preview_motion_with_channels(
            snap.doc_id,
            target.id,
            snap.frame,
            target.effective_motion,
            &[(AnimChannelId::DepthZ, z_val)],
            false,
        )));
    }
}

fn keyable_layer_z_drag_control(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &MultiplaneSnapshot,
    id: egui::Id,
    diamond_label: String,
    target: &LayerZTarget<'_>,
    out: &mut MultiplaneCollect,
) {
    let key_state = channel_key_state(target.committed_motion, AnimChannelId::DepthZ, snap.frame as u32);
    let style = channel_field_style(t, key_state);
    let enabled = !(key_state != ChannelKeyState::Static && target.locked);
    let (res, resp) = drag_f32_inner(
        ui,
        DragF32Cfg {
            id,
            stored: target.display_z_depth,
            speed: 4.0,
            range: -MAX_DEPTH_Z..=MAX_DEPTH_Z,
            decimals: 1,
            suffix: "",
            width: None,
        },
        Some(style),
        enabled,
    );
    apply_keyable_layer_z_drag_result(snap, target, &res, out);
    let effective_z = res.committed.unwrap_or(target.display_z_depth);
    let diamond_enabled = !target.locked;
    let diamond_tip = if target.locked {
        tl!("Layer locked").to_owned()
    } else {
        depth_diamond_tooltip(key_state, snap.frame)
    };
    let diamond = paint_key_diamond_button(ui, t, key_state, 16.0, diamond_enabled, diamond_label, diamond_tip);
    if diamond_enabled && diamond.clicked() {
        apply_layer_z_diamond_click(snap, target, key_state, effective_z, res.committed.is_some(), out);
    }
    let reset_raw = if key_state == ChannelKeyState::Static { 0.0 } else { target.z_depth };
    let menu_ctx = MayaChannelMenuCtx {
        doc_id: snap.doc_id,
        layer_id: LayerId(target.id),
        frame: snap.frame,
        has_timeline: true,
        locked: target.locked,
        auto_key: snap.layer_auto_key,
        default_tangent: snap.default_tangent,
        committed: target.committed_motion,
        effective: target.effective_motion,
        ch: AnimChannelId::DepthZ,
        current_raw: target.display_z_depth,
        reset_raw,
    };
    let mut menu_out = MayaChannelMenuOut::default();
    show_maya_channel_context_menu(&resp, &menu_ctx, &mut menu_out);
    if let Some(prev) = menu_out.set_live_preview {
        out.set_motion_live_preview = Some(prev);
    }
    if menu_out.open_graph {
        out.open_graph = Some((LayerId(target.id), AnimChannelId::DepthZ));
    }
    out.commands.extend(menu_out.commands);
    if menu_out.reset_static {
        out.set_mp_live_preview = Some(None);
        out.commands.push(("layer.setDepth", json!({ "layer": target.id, "zDepth": 0.0_f32 })));
    }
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

fn mp_fx_key_state(snap: &MultiplaneSnapshot, ch: CameraFxChannelId) -> ChannelKeyState {
    match snap.fx_tracks.get(&ch).filter(|tr| !tr.is_empty()) {
        None => ChannelKeyState::Static,
        Some(tr) if tr.key_at(snap.frame as u32).is_some() => ChannelKeyState::Keyed,
        Some(_) => ChannelKeyState::InBetween,
    }
}

fn mp_fx_menu_spec(
    snap: &MultiplaneSnapshot,
    ch: CameraFxChannelId,
    cur_value: f32,
    reset_static: Option<(&'static str, Value)>,
) -> FxChannelMenuSpec {
    let f = snap.frame as u32;
    let tr = snap.fx_tracks.get(&ch).filter(|t| !t.is_empty());
    let key = tr.and_then(|t| t.key_at(f));
    FxChannelMenuSpec {
        cam_id: snap.cam_id,
        ch,
        frame: f,
        cur_value,
        has_track: tr.is_some(),
        has_key: key.is_some(),
        cur_interp: key.map(|k| k.interp),
        prev_key: tr.and_then(|t| t.prev_key_frame(f)),
        next_key: tr.and_then(|t| t.next_key_frame(f)),
        locked: snap.cam_locked,
        default_tangent: snap.default_tangent,
        reset_static,
        default_value: ch.bounds().0,
    }
}

fn apply_mp_fx_menu(resp: &egui::Response, spec: &FxChannelMenuSpec, out: &mut MultiplaneCollect) {
    let mut act = FxChannelMenuActions::default();
    paint_camera_fx_context_menu(resp, spec, &mut act);
    out.commands.extend(act.cmds);
    if let Some(g) = act.open_graph {
        out.open_camera_fx_graph = Some(g);
    }
}

fn mp_fx_diamond_and_tooltip(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &MultiplaneSnapshot,
    ch: CameraFxChannelId,
    kstate: ChannelKeyState,
) -> bool {
    let tip = match kstate {
        ChannelKeyState::Static => format!("{} static - Click to set key at F{}", ch.label(), snap.frame + 1),
        ChannelKeyState::InBetween => format!("{} interpolated at F{} - Click to set key here", ch.label(), snap.frame + 1),
        ChannelKeyState::Keyed => format!("{} keyed at F{} - Click to delete key", ch.label(), snap.frame + 1),
    };
    paint_key_diamond_button(ui, t, kstate, 15.0, !snap.cam_locked, format!("Key {}", ch.label()), tip).clicked()
}

fn handle_mp_fx_diamond_click(
    snap: &MultiplaneSnapshot,
    ch: CameraFxChannelId,
    kstate: ChannelKeyState,
    cur_val: f32,
    committed: Option<f32>,
    out: &mut MultiplaneCollect,
) {
    out.set_camera_fx_preview = Some(None);
    if let Some(v) = committed {
        let mut m = serde_json::Map::new();
        m.insert("frame".into(), json!(snap.frame));
        m.insert("channel".into(), json!(ch.id()));
        m.insert("value".into(), json!(v));
        if kstate != ChannelKeyState::Keyed {
            m.insert("interp".into(), crate::panels::timeline_camera::camera_interp_json(snap.default_tangent));
        }
        out.commands.push(("animation.camera.fx.setKey", cam_payload(snap, m)));
        return;
    }
    if kstate == ChannelKeyState::Keyed {
        let mut m = serde_json::Map::new();
        m.insert("frame".into(), json!(snap.frame));
        m.insert("channel".into(), json!(ch.id()));
        out.commands.push(("animation.camera.fx.deleteKey", cam_payload(snap, m)));
    } else {
        let mut m = serde_json::Map::new();
        m.insert("frame".into(), json!(snap.frame));
        m.insert("channel".into(), json!(ch.id()));
        m.insert("value".into(), json!(cur_val));
        m.insert("interp".into(), crate::panels::timeline_camera::camera_interp_json(snap.default_tangent));
        out.commands.push(("animation.camera.fx.setKey", cam_payload(snap, m)));
    }
}

fn handle_mp_fx_keyed_drag(
    snap: &MultiplaneSnapshot,
    ch: CameraFxChannelId,
    kstate: ChannelKeyState,
    res: &DragF32Result,
    out: &mut MultiplaneCollect,
) {
    if res.dragging {
        out.set_camera_fx_preview = Some(Some(camera_overlay::CameraFxLivePreview {
            camera_id: snap.cam_id,
            frame: snap.frame,
            channel: ch,
            value: res.value,
            dragging: true,
        }));
    } else if res.cancelled {
        out.set_camera_fx_preview = Some(None);
    } else if let Some(v) = res.committed {
        if snap.auto_key || kstate == ChannelKeyState::Keyed {
            out.set_camera_fx_preview = Some(None);
            let mut m = serde_json::Map::new();
            m.insert("frame".into(), json!(snap.frame));
            m.insert("channel".into(), json!(ch.id()));
            m.insert("value".into(), json!(v));
            if kstate != ChannelKeyState::Keyed {
                m.insert("interp".into(), crate::panels::timeline_camera::camera_interp_json(snap.default_tangent));
            }
            out.commands.push(("animation.camera.fx.setKey", cam_payload(snap, m)));
        } else {
            out.set_camera_fx_preview = Some(Some(camera_overlay::CameraFxLivePreview {
                camera_id: snap.cam_id,
                frame: snap.frame,
                channel: ch,
                value: v,
                dragging: false,
            }));
        }
    }
}

fn apply_particles_drag_result(
    snap: &MultiplaneSnapshot,
    res: &DragF32Result,
    out: &mut MultiplaneCollect,
    preview_fn: impl FnOnce(&mut CameraParticles, f32),
    commit_fn: impl FnOnce(f32) -> Value,
) {
    if res.dragging {
        let mut pt = snap.effective_particles;
        preview_fn(&mut pt, res.value);
        pt.sanitize();
        out.set_particles_live_preview = Some(Some(camera_overlay::CameraParticlesLivePreview {
            camera_id: snap.cam_id,
            layer_index: snap.active_particle_layer,
            particles: pt,
        }));
    } else if res.cancelled {
        out.set_particles_live_preview = Some(None);
    } else if let Some(v) = res.committed {
        out.set_particles_live_preview = Some(None);
        out.commands.push(("animation.camera.setParticles", commit_fn(v)));
    }
}

fn apply_particles_u64_drag_result(
    snap: &MultiplaneSnapshot,
    res: &DragU64Result,
    out: &mut MultiplaneCollect,
    preview_fn: impl FnOnce(&mut CameraParticles, u64),
    commit_fn: impl FnOnce(u64) -> Value,
) {
    if res.dragging {
        let mut pt = snap.effective_particles;
        preview_fn(&mut pt, res.value);
        pt.sanitize();
        out.set_particles_live_preview = Some(Some(camera_overlay::CameraParticlesLivePreview {
            camera_id: snap.cam_id,
            layer_index: snap.active_particle_layer,
            particles: pt,
        }));
    } else if res.cancelled {
        out.set_particles_live_preview = Some(None);
    } else if let Some(v) = res.committed {
        out.set_particles_live_preview = Some(None);
        out.commands.push(("animation.camera.setParticles", commit_fn(v)));
    }
}

struct KeyableFxFieldSpec<'a> {
    ch: CameraFxChannelId,
    label: &'a str,
    field_key: &'static str,
    cell_w: f32,
    label_w: f32,
}

fn keyable_particle_f32_field(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &MultiplaneSnapshot,
    spec: KeyableFxFieldSpec<'_>,
    mut cfg: DragF32Cfg<'_>,
    apply_pt: impl FnOnce(&mut CameraParticles, f32),
    out: &mut MultiplaneCollect,
) {
    let kstate = mp_fx_key_state(snap, spec.ch);
    let style = channel_field_style(t, kstate);
    let stored = cfg.stored;
    let enabled = !(kstate != ChannelKeyState::Static && snap.cam_locked);
    let field_w = (spec.cell_w - spec.label_w - 15.0 - 6.0).clamp(44.0, 120.0);
    cfg.width = Some(field_w);
    let ((res, resp), d_clicked) = ui
        .allocate_ui_with_layout(
            vec2(spec.cell_w, 20.0),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.spacing_mut().item_spacing.x = 3.0;
                ui.add_sized(
                    vec2(spec.label_w, 18.0),
                    egui::Label::new(RichText::new(tl!(spec.label)).size(10.5).color(t.text_dim)).truncate(),
                );
                let drag = drag_f32_inner(ui, cfg, Some(style), enabled);
                let clicked = mp_fx_diamond_and_tooltip(ui, t, snap, spec.ch, kstate);
                (drag, clicked)
            },
        )
        .inner;
    let mut reset_m = serde_json::Map::new();
    reset_m.insert(spec.field_key.into(), json!(spec.ch.bounds().0));
    let mspec = mp_fx_menu_spec(snap, spec.ch, stored, Some(("animation.camera.setParticles", particles_layer_payload(snap, reset_m))));
    apply_mp_fx_menu(&resp, &mspec, out);
    if d_clicked {
        handle_mp_fx_diamond_click(snap, spec.ch, kstate, stored, res.committed, out);
    } else if kstate == ChannelKeyState::Static {
        apply_particles_drag_result(snap, &res, out, apply_pt, |v| {
            let mut m = serde_json::Map::new();
            m.insert(spec.field_key.into(), json!(v));
            particles_layer_payload(snap, m)
        });
    } else {
        handle_mp_fx_keyed_drag(snap, spec.ch, kstate, &res, out);
    }
}

fn keyable_haze_f32_field(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &MultiplaneSnapshot,
    spec: KeyableFxFieldSpec<'_>,
    mut cfg: DragF32Cfg<'_>,
    apply_mp: impl FnOnce(&mut CameraMultiplane, f32),
    out: &mut MultiplaneCollect,
) {
    let kstate = mp_fx_key_state(snap, spec.ch);
    let style = channel_field_style(t, kstate);
    let stored = cfg.stored;
    let enabled = !(kstate != ChannelKeyState::Static && snap.cam_locked);
    let field_w = (spec.cell_w - spec.label_w - 15.0 - 6.0).clamp(44.0, 120.0);
    cfg.width = Some(field_w);
    let ((res, resp), d_clicked) = ui
        .allocate_ui_with_layout(
            vec2(spec.cell_w, 20.0),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.spacing_mut().item_spacing.x = 3.0;
                ui.add_sized(
                    vec2(spec.label_w, 18.0),
                    egui::Label::new(RichText::new(tl!(spec.label)).size(10.5).color(t.text_dim)).truncate(),
                );
                let drag = drag_f32_inner(ui, cfg, Some(style), enabled);
                let clicked = mp_fx_diamond_and_tooltip(ui, t, snap, spec.ch, kstate);
                (drag, clicked)
            },
        )
        .inner;
    let mut reset_m = serde_json::Map::new();
    reset_m.insert("haze".into(), json!({ spec.field_key: spec.ch.bounds().0 }));
    let mspec = mp_fx_menu_spec(snap, spec.ch, stored, Some(("animation.camera.setMultiplane", cam_payload(snap, reset_m))));
    apply_mp_fx_menu(&resp, &mspec, out);
    if d_clicked {
        handle_mp_fx_diamond_click(snap, spec.ch, kstate, stored, res.committed, out);
    } else if kstate == ChannelKeyState::Static {
        apply_mp_drag_result(snap, &res, out, apply_mp, |v| {
            let mut m = serde_json::Map::new();
            m.insert("haze".into(), json!({ spec.field_key: v }));
            ("animation.camera.setMultiplane", cam_payload(snap, m))
        });
    } else {
        handle_mp_fx_keyed_drag(snap, spec.ch, kstate, &res, out);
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
        let depth_state = camera_depth_channel_state(snap, DepthSliderChannel::CamZ);
        let (cz, cz_resp) = drag_f32_inner(
            ui,
            DragF32Cfg {
                id: egui::Id::unique(("mp-cam-z", snap.cam_id)),
                stored: snap.depth_pose.cam_z,
                speed: 4.0,
                range: -MAX_DEPTH_Z..=MAX_DEPTH_Z,
                decimals: 1,
                suffix: "",
                width: None,
            },
            Some(channel_field_style(t, depth_state)),
            true,
        );
        paint_depth_channel_context_menu(&cz_resp, snap, DepthSliderChannel::CamZ, snap.depth_pose.cam_z, out);
        if cz.dragging {
            let preview = CameraDepthPose { cam_z: cz.value, focus_z: snap.depth_pose.focus_z };
            out.set_depth_preview = Some(Some((snap.cam_id, snap.frame, preview)));
        } else if cz.cancelled {
            out.set_depth_preview = Some(None);
        } else if let Some(v) = cz.committed {
            commit_depth_slider_value(snap, DepthSliderChannel::CamZ, v, out);
        }

        let diamond_tip = camera_depth_diamond_tooltip(DepthSliderChannel::CamZ, depth_state, snap.frame);
        let diamond = paint_key_diamond_button(
            ui,
            t,
            depth_state,
            16.0,
            true,
            tl!("Toggle Camera Z Key").to_owned(),
            diamond_tip,
        );
        if diamond.clicked() {
            apply_camera_depth_diamond_click(snap, DepthSliderChannel::CamZ, depth_state, cz.committed, out);
        }
    });
}

fn draw_active_layer_depth_section(ui: &mut egui::Ui, t: &Tokens, snap: &MultiplaneSnapshot, out: &mut MultiplaneCollect) {
    section_header(ui, t, "layers", "Active Layer Depth");
    let Some(layer) = &snap.active_layer else {
        ui.label(RichText::new(tl!("Select a layer to edit its Z depth.")).size(10.5).color(t.text_dim));
        return;
    };
    let target = LayerZTarget {
        id: layer.id,
        z_depth: layer.z_depth,
        display_z_depth: layer.display_z_depth,
        locked: layer.locked,
        committed_motion: &layer.committed_motion,
        effective_motion: &layer.effective_motion,
    };
    let display_name = sanitize_ascii_truncated(&layer.name, 26);
    ui.label(RichText::new(display_name).size(10.5).color(t.text));
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
        ui.label(RichText::new(tl!("Z Depth")).size(10.5).color(t.text_dim));
        keyable_layer_z_drag_control(
            ui,
            t,
            snap,
            egui::Id::unique(("mp-layer-z", layer.id)),
            format!("Toggle key {}", AnimChannelId::DepthZ.label()),
            &target,
            out,
        );
        let mut ms = layer.maintain_size;
        if ui
            .checkbox(&mut ms, RichText::new(tl!("Maintain Size")).size(10.5))
            .on_hover_text(tl!("Compensate scale at neutral camera Z so layer keeps original size"))
            .changed()
        {
            out.commands.push(("layer.setDepth", json!({ "layer": layer.id, "maintainSize": ms })));
        }
    });
    let key_state = channel_key_state(&layer.committed_motion, AnimChannelId::DepthZ, snap.frame as u32);
    let quick_enabled = !(key_state != ChannelKeyState::Static && layer.locked);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(3.0, 3.0);
        for (lbl, z_val) in [("-300 FG", -300.0_f32), ("0 Mid", 0.0_f32), ("+500 BG", 500.0_f32)] {
            let active = snap.multiplane.enabled && (layer.display_z_depth - z_val).abs() < 0.5;
            let btn = egui::Button::new(RichText::new(lbl).size(10.0).color(if active { t.accent_text } else { t.text }))
                .fill(if active { t.accent_soft } else { t.field })
                .stroke(Stroke::new(1.0, if active { t.accent } else { t.field_border }))
                .corner_radius(CornerRadius::from(t.radius_sm));
            if ui.add_enabled(quick_enabled, btn).clicked() {
                apply_layer_z_quick_preset(snap, &target, z_val, out);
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
        let btn = egui::Button::new(RichText::new(tl!("Distribute Z")).size(10.5).color(if can_dist { t.text } else { t.text_faint }))
            .fill(t.field)
            .stroke(Stroke::new(1.0, t.field_border))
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
    let target = LayerZTarget {
        id: layer.id,
        z_depth: layer.z_depth,
        display_z_depth: layer.display_z_depth,
        locked: layer.locked,
        committed_motion: &layer.committed_motion,
        effective_motion: &layer.effective_motion,
    };
    ui.push_id(layer.id, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(4.0, 2.0);
            let (dot_rect, _) = ui.allocate_exact_size(vec2(8.0, 14.0), Sense::hover());
            ui.painter().circle_filled(dot_rect.center(), 3.5, layer_bar_color(layer.display_z_depth, t));

            let name = sanitize_ascii_truncated(&layer.name, 14);
            let lbl = RichText::new(name).size(10.5).color(if layer.is_active { t.accent_text } else { t.text });
            if ui.selectable_label(layer.is_active, lbl).clicked() {
                out.commands.push(("layer.select", json!({ "layer": layer.id, "mode": "replace" })));
            }

            keyable_layer_z_drag_control(
                ui,
                t,
                snap,
                egui::Id::unique(("mp-stage-layer-z", layer.id)),
                format!("Toggle key {} ({})", AnimChannelId::DepthZ.label(), layer.id),
                &target,
                out,
            );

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
        let depth_state = camera_depth_channel_state(snap, DepthSliderChannel::FocusZ);
        let (fz, fz_resp) = drag_f32_inner(
            ui,
            DragF32Cfg {
                id: egui::Id::unique(("mp-focus-z", snap.cam_id)),
                stored: snap.depth_pose.focus_z,
                speed: 4.0,
                range: -MAX_DEPTH_Z..=MAX_DEPTH_Z,
                decimals: 1,
                suffix: "",
                width: None,
            },
            Some(channel_field_style(t, depth_state)),
            true,
        );
        paint_depth_channel_context_menu(&fz_resp, snap, DepthSliderChannel::FocusZ, snap.depth_pose.focus_z, out);
        if fz.dragging {
            let preview = CameraDepthPose { cam_z: snap.depth_pose.cam_z, focus_z: fz.value };
            out.set_depth_preview = Some(Some((snap.cam_id, snap.frame, preview)));
        } else if fz.cancelled {
            out.set_depth_preview = Some(None);
        } else if let Some(v) = fz.committed {
            commit_depth_slider_value(snap, DepthSliderChannel::FocusZ, v, out);
        }

        let diamond_tip = camera_depth_diamond_tooltip(DepthSliderChannel::FocusZ, depth_state, snap.frame);
        let diamond = paint_key_diamond_button(
            ui,
            t,
            depth_state,
            16.0,
            true,
            tl!("Toggle Focus Z Key").to_owned(),
            diamond_tip,
        );
        if diamond.clicked() {
            apply_camera_depth_diamond_click(snap, DepthSliderChannel::FocusZ, depth_state, fz.committed, out);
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

fn draw_haze_start_z(ui: &mut egui::Ui, t: &Tokens, snap: &MultiplaneSnapshot, cell_w: f32, out: &mut MultiplaneCollect) {
    keyable_haze_f32_field(
        ui,
        t,
        snap,
        KeyableFxFieldSpec { ch: CameraFxChannelId::HazeStartZ, label: "Start Z", field_key: "startZ", cell_w, label_w: 50.0 },
        DragF32Cfg {
            id: egui::Id::unique(("mp-haze-start", snap.cam_id)),
            stored: snap.effective_haze.start_z,
            speed: 4.0,
            range: -MAX_DEPTH_Z..=MAX_DEPTH_Z,
            decimals: 1,
            suffix: "",
            width: None,
        },
        |mp, v| mp.haze.start_z = v,
        out,
    );
}

fn draw_haze_end_z(ui: &mut egui::Ui, t: &Tokens, snap: &MultiplaneSnapshot, cell_w: f32, out: &mut MultiplaneCollect) {
    keyable_haze_f32_field(
        ui,
        t,
        snap,
        KeyableFxFieldSpec { ch: CameraFxChannelId::HazeEndZ, label: "End Z", field_key: "endZ", cell_w, label_w: 50.0 },
        DragF32Cfg {
            id: egui::Id::unique(("mp-haze-end", snap.cam_id)),
            stored: snap.effective_haze.end_z,
            speed: 4.0,
            range: -MAX_DEPTH_Z..=MAX_DEPTH_Z,
            decimals: 1,
            suffix: "",
            width: None,
        },
        |mp, v| mp.haze.end_z = v,
        out,
    );
}

fn draw_haze_density(ui: &mut egui::Ui, t: &Tokens, snap: &MultiplaneSnapshot, cell_w: f32, out: &mut MultiplaneCollect) {
    keyable_haze_f32_field(
        ui,
        t,
        snap,
        KeyableFxFieldSpec { ch: CameraFxChannelId::HazeDensity, label: "Density", field_key: "density", cell_w, label_w: 50.0 },
        DragF32Cfg {
            id: egui::Id::unique(("mp-haze-density", snap.cam_id)),
            stored: snap.effective_haze.density,
            speed: 0.01,
            range: 0.0..=1.0,
            decimals: 2,
            suffix: "",
            width: None,
        },
        |mp, v| mp.haze.density = v,
        out,
    );
}

fn draw_haze_section(ui: &mut egui::Ui, t: &Tokens, snap: &MultiplaneSnapshot, out: &mut MultiplaneCollect) {
    let haze = snap.effective_haze;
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

    let avail = ui.available_width();
    if avail < 300.0 {
        draw_haze_start_z(ui, t, snap, avail, out);
        draw_haze_end_z(ui, t, snap, avail, out);
        draw_haze_density(ui, t, snap, avail, out);
    } else {
        let col_w = ((avail - 6.0) * 0.5).max(140.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            draw_haze_start_z(ui, t, snap, col_w, out);
            draw_haze_end_z(ui, t, snap, col_w, out);
        });
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            draw_haze_density(ui, t, snap, col_w, out);
        });
    }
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
    if snap.effective_haze.enabled {
        samples.push(snap.effective_haze.start_z);
        samples.push(snap.effective_haze.end_z);
    }
    for layer in &snap.eval_particle_layers {
        if layer.enabled {
            samples.push(layer.z_min);
            samples.push(layer.z_max);
        }
    }
    for layer in &snap.visible_layers {
        let z = match state.overhead_drag_layer {
            Some((lid, _, cur_z)) if lid == layer.id => cur_z,
            _ => layer.display_z_depth,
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

fn paint_overhead_particles_band(
    painter: &egui::Painter,
    plot: Rect,
    range: OverheadDepthRange,
    particles: &CameraParticles,
    label: &str,
) {
    if !particles.enabled {
        return;
    }
    let y_min = overhead_z_to_y(particles.z_min, range, plot);
    let y_max = overhead_z_to_y(particles.z_max, range, plot);
    let top = y_min.min(y_max);
    let bottom = y_min.max(y_max);
    let band = Rect::from_min_max(pos2(plot.left(), top), pos2(plot.right(), bottom)).intersect(plot);
    let [r, g, b] = rgb_f32_to_u8(particles.color_rgb);
    if band.is_positive() {
        painter.rect_filled(band, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(r, g, b, 26));
    }
    let edge_stroke = Stroke::new(1.0, Color32::from_rgba_unmultiplied(r, g, b, 140));
    if plot.y_range().contains(top) {
        paint_dashed_h_line(painter, plot.left(), plot.right(), top, edge_stroke);
    }
    if plot.y_range().contains(bottom) {
        paint_dashed_h_line(painter, plot.left(), plot.right(), bottom, edge_stroke);
    }
    if band.height() >= 11.0 {
        painter.text(
            pos2(band.right() - 4.0, band.top() + 2.0),
            Align2::RIGHT_TOP,
            label,
            FontId::proportional(9.0),
            Color32::from_rgba_unmultiplied(r, g, b, 210),
        );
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
    if snap.effective_haze.enabled {
        let y_start = overhead_z_to_y(snap.effective_haze.start_z, range, plot);
        let y_end = overhead_z_to_y(snap.effective_haze.end_z, range, plot);
        let band = Rect::from_min_max(pos2(plot.left(), y_end.min(y_start)), pos2(plot.right(), y_end.max(y_start))).intersect(plot);
        if band.is_positive() {
            let [r, g, b] = rgb_f32_to_u8(snap.effective_haze.color_rgb);
            let alpha = ((snap.effective_haze.density * 80.0).clamp(18.0, 90.0)) as u8;
            painter.rect_filled(band, CornerRadius::ZERO, Color32::from_rgba_unmultiplied(r, g, b, alpha));
        }
    }

    // Active 2.5D Particles depth volume bands (L1..L4).
    for (idx, layer) in snap.eval_particle_layers.iter().enumerate() {
        let label = ParticleLayerSlot::from_index(idx).map_or("P", ParticleLayerSlot::label);
        paint_overhead_particles_band(painter, plot, range, layer, label);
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

struct OverheadLayerPill<'a> {
    layer: &'a OverheadLayerEntry,
    z: f32,
    y: f32,
    rect: Rect,
}

fn compute_overhead_layer_pills<'a>(
    plot: Rect,
    range: OverheadDepthRange,
    snap: &'a MultiplaneSnapshot,
    state: &MultiplaneUiState,
) -> Vec<OverheadLayerPill<'a>> {
    let drag_lid = state.overhead_drag_layer.map(|(lid, _, _)| lid);
    let mut stationary: Vec<(usize, &'a OverheadLayerEntry, f32, f32)> = Vec::with_capacity(snap.visible_layers.len());
    let mut dragged_item: Option<(&'a OverheadLayerEntry, f32, f32)> = None;
    let y_lo = plot.top() - 8.0;
    let y_hi = plot.bottom() + 8.0;
    for (orig_idx, layer) in snap.visible_layers.iter().enumerate() {
        if drag_lid == Some(layer.id) {
            let z = state.overhead_drag_layer.map_or(layer.display_z_depth, |(_, _, cur_z)| cur_z);
            let y = overhead_z_to_y(z, range, plot);
            if (y_lo..=y_hi).contains(&y) {
                dragged_item = Some((layer, z, y));
            }
        } else {
            let z = layer.display_z_depth;
            let y = overhead_z_to_y(z, range, plot);
            if (y_lo..=y_hi).contains(&y) {
                stationary.push((orig_idx, layer, z, y));
            }
        }
    }
    stationary.sort_by(|a, b| a.3.total_cmp(&b.3).then_with(|| a.0.cmp(&b.0)));

    let margin_x = (plot.width() * 0.14).clamp(12.0, 42.0);
    let mut pills = Vec::with_capacity(stationary.len() + usize::from(dragged_item.is_some()));
    let mut i = 0;
    while i < stationary.len() {
        let start = i;
        let anchor_y = stationary[start].3;
        i += 1;
        while i < stationary.len() && (stationary[i].3 - anchor_y).abs() <= 14.0 {
            i += 1;
        }
        let cluster = &mut stationary[start..i];
        if cluster.len() == 1 {
            let (_, layer, z, y) = cluster[0];
            let rect = Rect::from_min_max(pos2(plot.left() + margin_x, y - 7.0), pos2(plot.right() - margin_x, y + 7.0));
            pills.push(OverheadLayerPill { layer, z, y, rect });
        } else {
            cluster.sort_by_key(|a| a.0);
            let inner_left = plot.left() + 8.0;
            let inner_right = plot.right() - 8.0;
            let inner_w = (inner_right - inner_left).max(40.0);
            let gap = 3.0_f32;
            let pill_h = 14.0_f32;
            let cols = cluster.len().min(((inner_w + gap) / 48.0).floor().max(1.0) as usize);
            let col_w = ((inner_w - gap * (cols.saturating_sub(1) as f32)) / cols as f32).max(36.0);
            for (idx, &(_, layer, z, y)) in cluster.iter().enumerate() {
                let col = idx % cols;
                let sub_row = idx / cols;
                let x0 = inner_left + col as f32 * (col_w + gap);
                let x1 = (x0 + col_w).min(inner_right);
                let py = (y + sub_row as f32 * (pill_h + 2.0)).clamp(plot.top() + 7.0, plot.bottom() - 7.0);
                let rect = Rect::from_min_max(pos2(x0, py - 7.0), pos2(x1, py + 7.0));
                pills.push(OverheadLayerPill { layer, z, y, rect });
            }
        }
    }
    if let Some((layer, z, y)) = dragged_item {
        let rect = Rect::from_min_max(pos2(plot.left() + margin_x, y - 7.0), pos2(plot.right() - margin_x, y + 7.0));
        pills.push(OverheadLayerPill { layer, z, y, rect });
    }
    pills
}

fn paint_overhead_pill(
    painter: &egui::Painter,
    t: &Tokens,
    plot: Rect,
    pill: &OverheadLayerPill<'_>,
    highlighted: bool,
    show_ref_line: bool,
) {
    if show_ref_line {
        paint_dashed_h_line(
            painter,
            plot.left(),
            plot.right(),
            pill.y,
            Stroke::new(1.0, t.accent.gamma_multiply(0.75)),
        );
        painter.text(
            pos2(plot.right() - 2.0, pill.y - 2.0),
            Align2::RIGHT_BOTTOM,
            format!("Z {:.0}", pill.z),
            FontId::proportional(9.0),
            t.accent_text,
        );
    }
    let base_col = layer_bar_color(pill.z, t);
    let stroke = if highlighted { Stroke::new(1.8, t.accent) } else { Stroke::new(1.0, base_col) };
    painter.rect_filled(pill.rect, CornerRadius::from(3.0), base_col.gamma_multiply(if highlighted { 0.36 } else { 0.28 }));
    painter.rect_stroke(pill.rect, CornerRadius::from(3.0), stroke, StrokeKind::Inside);

    let text_clip = pill.rect.shrink2(vec2(3.0, 0.0));
    if text_clip.is_positive() {
        let name = sanitize_ascii_truncated(&pill.layer.name, 14);
        let lbl = if pill.rect.width() >= 76.0 {
            format!("{name} ({:.0})", pill.z)
        } else {
            name
        };
        let clipped = painter.with_clip_rect(text_clip.intersect(painter.clip_rect()));
        clipped.text(
            pos2(text_clip.left(), pill.rect.center().y),
            Align2::LEFT_CENTER,
            lbl,
            FontId::proportional(9.5),
            t.text,
        );
    }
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
    let pills = compute_overhead_layer_pills(plot, range, snap, state);
    let is_highlighted = |pill: &OverheadLayerPill<'_>| -> bool {
        pill.layer.is_active || state.highlighted_layer_id == Some(pill.layer.id) || drag_lid == Some(pill.layer.id)
    };
    for pill in &pills {
        if !is_highlighted(pill) {
            paint_overhead_pill(painter, t, plot, pill, false, false);
        }
    }
    for pill in &pills {
        if is_highlighted(pill) {
            let show_ref_line = state.highlighted_layer_id == Some(pill.layer.id) || drag_lid == Some(pill.layer.id);
            paint_overhead_pill(painter, t, plot, pill, true, show_ref_line);
        }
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
    let drag_lid = state.overhead_drag_layer.map(|(lid, _, _)| lid);
    let pills = compute_overhead_layer_pills(plot, range, snap, state);
    let mut strict_best: Option<(&OverheadLayerEntry, u8, f32)> = None;
    for pill in &pills {
        if !pill.rect.contains(pos) {
            continue;
        }
        let priority = if drag_lid == Some(pill.layer.id) {
            0
        } else if pill.layer.is_active {
            1
        } else {
            2
        };
        let dist = pos.distance(pill.rect.center());
        if strict_best.is_none_or(|(_, best_prio, best_dist)| priority < best_prio || (priority == best_prio && dist < best_dist)) {
            strict_best = Some((pill.layer, priority, dist));
        }
    }
    if let Some((layer, _, _)) = strict_best {
        return Some(layer);
    }
    let mut margin_best: Option<(&OverheadLayerEntry, f32, bool)> = None;
    for pill in &pills {
        if !pill.rect.expand2(vec2(2.0, 2.0)).contains(pos) {
            continue;
        }
        let dist = pos.distance(pill.rect.center());
        let active = pill.layer.is_active;
        if margin_best.is_none_or(|(_, best_dist, best_active)| {
            dist < best_dist - 1e-4 || ((dist - best_dist).abs() <= 1e-4 && active && !best_active)
        }) {
            margin_best = Some((pill.layer, dist, active));
        }
    }
    margin_best.map(|(l, _, _)| l)
}

fn release_overhead_layer_drag(
    snap: &MultiplaneSnapshot,
    lid: u64,
    start_z: f32,
    cur_z: f32,
    out: &mut MultiplaneCollect,
) {
    let layer_opt = snap.visible_layers.iter().find(|l| l.id == lid);
    let key_state = layer_opt.map_or(ChannelKeyState::Static, |l| {
        channel_key_state(&l.committed_motion, AnimChannelId::DepthZ, snap.frame as u32)
    });
    if key_state == ChannelKeyState::Static {
        out.set_mp_live_preview = Some(None);
        if (cur_z - start_z).abs() > 1e-3 {
            let maintain = layer_opt.is_some_and(|l| l.maintain_size);
            out.commands.push(("layer.setDepth", json!({ "layer": lid, "zDepth": cur_z, "maintainSize": maintain })));
        }
        return;
    }
    let Some(layer) = layer_opt else {
        out.set_motion_live_preview = Some(None);
        return;
    };
    if layer.locked {
        out.set_motion_live_preview = Some(None);
        return;
    }
    let moved = (cur_z - start_z).abs() > 1e-3;
    if moved && (snap.layer_auto_key || key_state == ChannelKeyState::Keyed) {
        out.set_motion_live_preview = Some(None);
        let mut m = serde_json::Map::new();
        m.insert("layer".into(), json!(lid));
        m.insert("frame".into(), json!(snap.frame as u32));
        m.insert("channel".into(), json!(AnimChannelId::DepthZ.id()));
        m.insert("value".into(), json!(cur_z));
        if key_state != ChannelKeyState::Keyed {
            m.insert(
                "interp".into(),
                crate::panels::timeline_layer_graph::motion_interp_json_val(snap.default_tangent),
            );
        }
        out.commands.push(("animation.motion.setKey", Value::Object(m)));
    } else if snap.layer_auto_key || key_state == ChannelKeyState::Keyed {
        out.set_motion_live_preview = Some(None);
    } else {
        let committed_z = layer
            .committed_motion
            .eval_transform_at(snap.frame, layer.z_depth)
            .depth_z
            .unwrap_or(layer.z_depth);
        if !moved && (cur_z - committed_z).abs() <= 1e-3 {
            out.set_motion_live_preview = Some(None);
        } else {
            out.set_motion_live_preview = Some(Some(preview_motion_with_channels(
                snap.doc_id,
                lid,
                snap.frame,
                &layer.effective_motion,
                &[(AnimChannelId::DepthZ, cur_z)],
                false,
            )));
        }
    }
}

fn handle_overhead_drag_release(
    snap: &MultiplaneSnapshot,
    state: &MultiplaneUiState,
    out: &mut MultiplaneCollect,
) {
    if let Some((start_z, cur_z)) = state.overhead_drag_cam {
        out.set_overhead_drag_cam = Some(None);
        let cz_keyed = snap.cam_z_state == ChannelKeyState::Keyed;
        if (cur_z - start_z).abs() > 1e-3 {
            if snap.auto_key || cz_keyed {
                out.set_depth_preview = Some(None);
                out.commands.push((
                    "animation.camera.setChannelKey",
                    depth_channel_key_payload(snap, DepthSliderChannel::CamZ, cur_z, !cz_keyed),
                ));
            } else if snap.cam_z_state == ChannelKeyState::Static {
                out.set_depth_preview = Some(None);
                out.commands
                    .push(("animation.camera.setMultiplane", depth_multiplane_payload(snap, DepthSliderChannel::CamZ, cur_z)));
            } else {
                let preview = CameraDepthPose { cam_z: cur_z, focus_z: snap.depth_pose.focus_z };
                out.set_depth_preview = Some(Some((snap.cam_id, snap.frame, preview)));
            }
        } else if snap.auto_key || cz_keyed {
            out.set_depth_preview = Some(None);
        }
    }
    if let Some((lid, start_z, cur_z)) = state.overhead_drag_layer {
        out.set_overhead_drag_layer = Some(None);
        release_overhead_layer_drag(snap, lid, start_z, cur_z, out);
    }
}

#[derive(Clone, Copy)]
struct OverheadMapGeom {
    plot: Rect,
    range: OverheadDepthRange,
    cam_pos: Pos2,
    cam_z: f32,
    ref_d: f32,
}

fn handle_overhead_hover(
    ui: &egui::Ui,
    resp: &egui::Response,
    geom: OverheadMapGeom,
    snap: &MultiplaneSnapshot,
    state: &MultiplaneUiState,
    out: &mut MultiplaneCollect,
) {
    let Some(pos) = resp.hover_pos() else {
        if state.highlighted_layer_id.is_some() {
            out.set_highlighted_layer = Some(None);
        }
        return;
    };
    if pos.distance(geom.cam_pos) <= OVERHEAD_CAM_HIT_R {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeVertical);
        out.set_highlighted_layer = Some(None);
        let _ = resp.clone().on_hover_text(format!("{} | Cam Z: {:.1}", snap.cam_name, geom.cam_z));
    } else if let Some(layer) = hit_test_overhead_layer(pos, geom.plot, geom.range, snap, state) {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeVertical);
        out.set_highlighted_layer = Some(Some(layer.id));
        let key_state = channel_key_state(&layer.committed_motion, AnimChannelId::DepthZ, snap.frame as u32);
        let state_tag = match key_state {
            ChannelKeyState::Keyed => "Keyed",
            ChannelKeyState::InBetween => "Animated",
            ChannelKeyState::Static => "Static",
        };
        let _ = resp
            .clone()
            .on_hover_text(format!("{}\nZ: {:.1} ({})", layer.name, layer.display_z_depth, state_tag));
    } else if state.highlighted_layer_id.is_some() {
        out.set_highlighted_layer = Some(None);
    }
}

fn preview_overhead_layer_drag(
    snap: &MultiplaneSnapshot,
    layer: &OverheadLayerEntry,
    z_val: f32,
    out: &mut MultiplaneCollect,
) {
    let key_state = channel_key_state(&layer.committed_motion, AnimChannelId::DepthZ, snap.frame as u32);
    if key_state != ChannelKeyState::Static {
        out.set_motion_live_preview = Some(Some(preview_motion_with_channels(
            snap.doc_id,
            layer.id,
            snap.frame,
            &layer.effective_motion,
            &[(AnimChannelId::DepthZ, z_val)],
            true,
        )));
    } else {
        out.set_mp_live_preview = Some(Some(camera_overlay::MultiplaneLivePreview {
            camera_id: snap.cam_id,
            multiplane: snap.multiplane.clone(),
            layer_z_override: Some((layer.id, z_val)),
        }));
    }
}

fn handle_overhead_drag_start(
    ui: &egui::Ui,
    pos: Pos2,
    geom: OverheadMapGeom,
    snap: &MultiplaneSnapshot,
    state: &MultiplaneUiState,
    out: &mut MultiplaneCollect,
) {
    let range_lock_id = egui::Id::unique(("mp-overhead-range-lock", snap.cam_id));
    let grab_offset_id = egui::Id::unique(("mp-overhead-grab-offset", snap.cam_id));
    if pos.distance(geom.cam_pos) <= OVERHEAD_CAM_HIT_R {
        let grab_offset_z = snap.depth_pose.cam_z - (overhead_y_to_z(pos.y, geom.range, geom.plot) + geom.ref_d);
        ui.ctx().data_mut(|d| {
            d.insert_temp(range_lock_id, geom.range);
            d.insert_temp(grab_offset_id, grab_offset_z);
        });
        out.set_overhead_drag_cam = Some(Some((snap.depth_pose.cam_z, snap.depth_pose.cam_z)));
        out.set_depth_preview = Some(Some((snap.cam_id, snap.frame, snap.depth_pose)));
    } else if let Some(layer) = hit_test_overhead_layer(pos, geom.plot, geom.range, snap, state) {
        let key_state = channel_key_state(&layer.committed_motion, AnimChannelId::DepthZ, snap.frame as u32);
        if key_state != ChannelKeyState::Static && layer.locked {
            return;
        }
        let grab_offset_z = layer.display_z_depth - overhead_y_to_z(pos.y, geom.range, geom.plot);
        ui.ctx().data_mut(|d| {
            d.insert_temp(range_lock_id, geom.range);
            d.insert_temp(grab_offset_id, grab_offset_z);
        });
        let start_z = layer.display_z_depth;
        out.set_overhead_drag_layer = Some(Some((layer.id, start_z, start_z)));
        out.set_highlighted_layer = Some(Some(layer.id));
        if !layer.is_active {
            out.commands.push(("layer.select", json!({ "layer": layer.id, "mode": "replace" })));
        }
        preview_overhead_layer_drag(snap, layer, start_z, out);
    }
}

fn handle_overhead_dragging(
    ui: &egui::Ui,
    pos: Pos2,
    geom: OverheadMapGeom,
    snap: &MultiplaneSnapshot,
    state: &MultiplaneUiState,
    out: &mut MultiplaneCollect,
) {
    let grab_offset_id = egui::Id::unique(("mp-overhead-grab-offset", snap.cam_id));
    let grab_offset_z = ui.ctx().data(|d| d.get_temp::<f32>(grab_offset_id)).unwrap_or(0.0);
    if let Some((start_z, _)) = state.overhead_drag_cam {
        let new_cam_z = clamp_depth_z((overhead_y_to_z(pos.y, geom.range, geom.plot) + geom.ref_d + grab_offset_z).round());
        out.set_overhead_drag_cam = Some(Some((start_z, new_cam_z)));
        let preview = CameraDepthPose { cam_z: new_cam_z, focus_z: snap.depth_pose.focus_z };
        out.set_depth_preview = Some(Some((snap.cam_id, snap.frame, preview)));
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeVertical);
    } else if let Some((lid, start_z, _)) = state.overhead_drag_layer {
        let new_z = clamp_depth_z((overhead_y_to_z(pos.y, geom.range, geom.plot) + grab_offset_z).round());
        out.set_overhead_drag_layer = Some(Some((lid, start_z, new_z)));
        out.set_highlighted_layer = Some(Some(lid));
        if let Some(layer) = snap.visible_layers.iter().find(|l| l.id == lid) {
            preview_overhead_layer_drag(snap, layer, new_z, out);
        } else {
            out.set_mp_live_preview = Some(Some(camera_overlay::MultiplaneLivePreview {
                camera_id: snap.cam_id,
                multiplane: snap.multiplane.clone(),
                layer_z_override: Some((lid, new_z)),
            }));
        }
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeVertical);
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
    let grab_offset_id = egui::Id::unique(("mp-overhead-grab-offset", snap.cam_id));
    let doc_w = snap.doc_size.width.max(1) as f32;
    let ref_d = snap.multiplane.reference_distance(doc_w);
    let cam_z = state.overhead_drag_cam.map_or(snap.depth_pose.cam_z, |(_, cur)| cur);
    let (cam_lens_z, _) = overhead_lens_and_near_clip_z(&snap.multiplane, doc_w, cam_z);
    let y_cam = overhead_z_to_y(cam_lens_z, range, plot).clamp(plot.top() + 8.0, plot.bottom() - 8.0);
    let geom = OverheadMapGeom { plot, range, cam_pos: pos2(plot.center().x, y_cam), cam_z, ref_d };

    let esc = ui.ctx().input(|i| i.key_pressed(egui::Key::Escape));
    if esc && (state.overhead_drag_cam.is_some() || state.overhead_drag_layer.is_some()) {
        ui.ctx().data_mut(|d| {
            d.remove::<OverheadDepthRange>(range_lock_id);
            d.remove::<f32>(grab_offset_id);
        });
        out.set_overhead_drag_cam = Some(None);
        out.set_overhead_drag_layer = Some(None);
        out.set_depth_preview = Some(None);
        out.set_mp_live_preview = Some(None);
        out.set_motion_live_preview = Some(None);
        return;
    }

    if resp.drag_started_by(egui::PointerButton::Primary) {
        let press_pos = ui.input(|i| i.pointer.press_origin()).or_else(|| resp.interact_pointer_pos());
        if let Some(pos) = press_pos {
            handle_overhead_drag_start(ui, pos, geom, snap, state, out);
        }
    }

    if resp.dragged_by(egui::PointerButton::Primary)
        && let Some(pos) = resp.interact_pointer_pos()
    {
        handle_overhead_dragging(ui, pos, geom, snap, state, out);
    }

    if resp.drag_stopped() {
        ui.ctx().data_mut(|d| {
            d.remove::<OverheadDepthRange>(range_lock_id);
            d.remove::<f32>(grab_offset_id);
        });
        handle_overhead_drag_release(snap, state, out);
    } else if resp.clicked()
        && let Some(pos) = resp.interact_pointer_pos()
        && let Some(layer) = hit_test_overhead_layer(pos, plot, range, snap, state)
    {
        out.set_highlighted_layer = Some(Some(layer.id));
        out.commands.push(("layer.select", json!({ "layer": layer.id, "mode": "replace" })));
    } else if state.overhead_drag_cam.is_none() && state.overhead_drag_layer.is_none() {
        handle_overhead_hover(ui, resp, geom, snap, state, out);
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
    let grab_offset_id = egui::Id::unique(("mp-overhead-grab-offset", snap.cam_id));
    let is_dragging = state.overhead_drag_cam.is_some() || state.overhead_drag_layer.is_some();
    let range = if is_dragging {
        ui.ctx().data(|d| d.get_temp::<OverheadDepthRange>(range_lock_id)).unwrap_or_else(|| compute_overhead_range(snap, state))
    } else {
        ui.ctx().data_mut(|d| {
            d.remove::<OverheadDepthRange>(range_lock_id);
            d.remove::<f32>(grab_offset_id);
        });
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

fn draw_particles_camera_hint(ui: &mut egui::Ui, t: &Tokens, snap: &MultiplaneSnapshot, out: &mut MultiplaneCollect) {
    if !snap.has_camera || snap.camera_enabled {
        return;
    }
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(6.0, 3.0);
        ui.label(RichText::new(tl!("2D Camera is disabled")).size(10.0).color(t.warning));
        let btn = egui::Button::new(RichText::new(tl!("Enable")).size(10.0).color(t.text))
            .fill(t.field)
            .stroke(Stroke::new(1.0, t.warning))
            .corner_radius(CornerRadius::from(t.radius_sm));
        if ui.add(btn).clicked() {
            out.commands.push(("animation.camera.enable", json!({ "cameraId": snap.cam_id, "enabled": true })));
        }
    });
    ui.add_space(2.0);
}

fn draw_particles_layer_bar(ui: &mut egui::Ui, t: &Tokens, snap: &MultiplaneSnapshot, out: &mut MultiplaneCollect) {
    let count = snap.particle_layers.len().max(1);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(3.0, 3.0);
        for (idx, layer) in snap.particle_layers.iter().enumerate() {
            let slot_label = ParticleLayerSlot::from_index(idx).map_or("L1", ParticleLayerSlot::label);
            let active = idx == snap.active_particle_layer;
            let btn = egui::Button::new(RichText::new(slot_label).size(10.0).color(if active { t.accent_text } else { t.text }))
                .fill(if active { t.accent_soft } else { t.field })
                .stroke(Stroke::new(1.0, if active { t.accent } else { t.field_border }))
                .corner_radius(CornerRadius::from(t.radius_sm));
            let resp = ui.add(btn);
            resp.widget_info(|| egui::WidgetInfo::selected(egui::Role::Button, true, active, format!("Particle Layer {slot_label}")));
            if resp.clicked() {
                out.set_particles_live_preview = Some(None);
                out.set_camera_fx_preview = Some(None);
                out.set_active_particle_layer = Some(idx);
            }
            let eye_icon = if layer.enabled { "eye" } else { "eye-off" };
            if crate::icons::button_with_icon_size(ui, eye_icon, 16.0, 10.0, layer.enabled, &format!("Toggle {slot_label}")).clicked() {
                let mut m = serde_json::Map::new();
                m.insert("layerIndex".into(), json!(idx));
                m.insert("enabled".into(), json!(!layer.enabled));
                out.set_particles_live_preview = Some(None);
                out.set_camera_fx_preview = Some(None);
                out.commands.push(("animation.camera.setParticles", cam_payload(snap, m)));
            }
        }
        ui.add_enabled_ui(count < MAX_PARTICLE_LAYERS, |ui| {
            if crate::icons::button_with_icon_size(ui, "plus", 16.0, 10.0, false, tl!("Add Particle Layer")).clicked() {
                let mut m = serde_json::Map::new();
                out.set_particles_live_preview = Some(None);
                out.set_camera_fx_preview = Some(None);
                out.set_active_particle_layer = Some(count.min(MAX_PARTICLE_LAYERS - 1));
                m.insert("preset".into(), json!("snow"));
                out.commands.push(("animation.camera.particles.addLayer", cam_payload(snap, m)));
            }
            if crate::icons::button_with_icon_size(ui, "copy", 16.0, 10.0, false, tl!("Duplicate Particle Layer")).clicked() {
                let mut m = serde_json::Map::new();
                m.insert("layerIndex".into(), json!(snap.active_particle_layer));
                out.set_particles_live_preview = Some(None);
                out.set_camera_fx_preview = Some(None);
                out.set_active_particle_layer = Some(count.min(MAX_PARTICLE_LAYERS - 1));
                out.commands.push(("animation.camera.particles.duplicateLayer", cam_payload(snap, m)));
            }
        });
        ui.add_enabled_ui(count > 1, |ui| {
            if crate::icons::button_with_icon_size(ui, "trash", 16.0, 10.0, false, tl!("Delete Particle Layer")).clicked() {
                let mut m = serde_json::Map::new();
                m.insert("layerIndex".into(), json!(snap.active_particle_layer));
                out.set_particles_live_preview = Some(None);
                out.set_camera_fx_preview = Some(None);
                out.set_active_particle_layer = Some(snap.active_particle_layer.min(count.saturating_sub(2)));
                out.commands.push(("animation.camera.particles.deleteLayer", cam_payload(snap, m)));
            }
        });
    });
}

fn draw_particles_header_section(ui: &mut egui::Ui, t: &Tokens, snap: &MultiplaneSnapshot, out: &mut MultiplaneCollect) {
    section_header(ui, t, "cloud", "2.5D Particles");
    draw_particles_layer_bar(ui, t, snap, out);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(6.0, 3.0);
        let mut enabled = snap.effective_particles.enabled;
        if ui.checkbox(&mut enabled, RichText::new(tl!("Particles Enabled")).size(10.5)).changed() {
            let mut m = serde_json::Map::new();
            m.insert("enabled".into(), json!(enabled));
            out.set_particles_live_preview = Some(None);
            out.set_camera_fx_preview = Some(None);
            out.commands.push(("animation.camera.setParticles", particles_layer_payload(snap, m)));
        }
        let can_reset = !snap.particles.is_default() || !snap.effective_particles.is_default();
        ui.add_enabled_ui(can_reset, |ui| {
            if crate::icons::button_with_icon_size(ui, "rotate-cw", 18.0, 11.0, false, tl!("Reset Particles")).clicked() {
                let mut m = serde_json::Map::new();
                m.insert("reset".into(), json!(true));
                out.set_particles_live_preview = Some(None);
                out.set_camera_fx_preview = Some(None);
                out.commands.push(("animation.camera.setParticles", particles_layer_payload(snap, m)));
            }
        });
    });
}

fn draw_particles_presets_row(ui: &mut egui::Ui, t: &Tokens, snap: &MultiplaneSnapshot, out: &mut MultiplaneCollect) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(3.0, 3.0);
        for (key, label) in [
            ("rain", "Rain"),
            ("snow", "Snow"),
            ("blizzard", "Blizzard"),
            ("blizzardStorm", "Blizzard Storm"),
            ("sakura", "Sakura"),
            ("dust", "Dust"),
            ("embers", "Embers"),
            ("heavyStorm", "Storm"),
        ] {
            let btn = egui::Button::new(RichText::new(tl!(label)).size(10.0).color(t.text))
                .fill(t.field)
                .stroke(Stroke::new(1.0, t.field_border))
                .corner_radius(CornerRadius::from(t.radius_sm));
            if ui.add(btn).clicked() {
                let mut m = serde_json::Map::new();
                m.insert("preset".into(), json!(key));
                out.set_particles_live_preview = Some(None);
                out.set_camera_fx_preview = Some(None);
                if key == "blizzardStorm" {
                    out.set_active_particle_layer = Some(0);
                    out.commands.push(("animation.camera.setParticles", cam_payload(snap, m)));
                } else {
                    out.commands.push(("animation.camera.setParticles", particles_layer_payload(snap, m)));
                }
            }
        }
    });
}

fn draw_particles_style_section(ui: &mut egui::Ui, t: &Tokens, snap: &MultiplaneSnapshot, out: &mut MultiplaneCollect) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(3.0, 3.0);
        ui.label(RichText::new(tl!("Style")).size(10.5).color(t.text_dim));
        for (kind, key, label) in [
            (ParticleKind::Rain, "rain", "Rain"),
            (ParticleKind::Snow, "snow", "Snow"),
            (ParticleKind::Dust, "dust", "Dust"),
            (ParticleKind::Sakura, "sakura", "Sakura"),
            (ParticleKind::Embers, "embers", "Embers"),
            (ParticleKind::WindMist, "windMist", "Wind Mist"),
        ] {
            let active = snap.effective_particles.enabled && snap.effective_particles.kind == kind;
            let btn = egui::Button::new(RichText::new(tl!(label)).size(10.0).color(if active { t.accent_text } else { t.text }))
                .fill(if active { t.accent_soft } else { t.field })
                .stroke(Stroke::new(1.0, if active { t.accent } else { t.field_border }))
                .corner_radius(CornerRadius::from(t.radius_sm));
            let resp = ui.add(btn);
            let acc_label = format!("Style {}", tl!(label));
            resp.widget_info(|| egui::WidgetInfo::selected(egui::Role::Button, ui.is_enabled(), active, acc_label.clone()));
            if resp.clicked() {
                let mut m = serde_json::Map::new();
                m.insert("kind".into(), json!(key));
                out.set_particles_live_preview = Some(None);
                out.set_camera_fx_preview = Some(None);
                out.commands.push(("animation.camera.setParticles", particles_layer_payload(snap, m)));
            }
        }
    });
    ui.horizontal_wrapped(|ui| {
        let mut additive = snap.effective_particles.additive;
        if ui.checkbox(&mut additive, RichText::new(tl!("Additive Glow")).size(10.5)).changed() {
            let mut m = serde_json::Map::new();
            m.insert("additive".into(), json!(additive));
            out.set_particles_live_preview = Some(None);
            out.set_camera_fx_preview = Some(None);
            out.commands.push(("animation.camera.setParticles", particles_layer_payload(snap, m)));
        }
    });
}

fn draw_particle_count_cell(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &MultiplaneSnapshot,
    slot: ParticleLayerSlot,
    cell_w: f32,
    out: &mut MultiplaneCollect,
) {
    let pt = snap.effective_particles;
    let ch_cnt = CameraFxChannelId::ParticleCount(slot);
    let kstate = mp_fx_key_state(snap, ch_cnt);
    let cnt_enabled = !(kstate != ChannelKeyState::Static && snap.cam_locked);
    let label_w = 48.0;
    let field_w = (cell_w - label_w - 15.0 - 6.0).clamp(44.0, 120.0);
    let ((cnt, cnt_resp), d_cnt) = ui
        .allocate_ui_with_layout(
            vec2(cell_w, 20.0),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.spacing_mut().item_spacing.x = 3.0;
                ui.add_sized(
                    vec2(label_w, 18.0),
                    egui::Label::new(RichText::new(tl!("Count")).size(10.5).color(t.text_dim)).truncate(),
                );
                let drag = ui
                    .add_enabled_ui(cnt_enabled, |ui| {
                        drag_u64_inner(
                            ui,
                            egui::Id::unique(("mp-pt-count", snap.cam_id, snap.active_particle_layer)),
                            u64::from(pt.count),
                            2.0,
                            0..=u64::from(MAX_PARTICLE_COUNT),
                            Some(channel_field_style(t, kstate)),
                            Some(field_w),
                        )
                    })
                    .inner;
                let clicked = mp_fx_diamond_and_tooltip(ui, t, snap, ch_cnt, kstate);
                (drag, clicked)
            },
        )
        .inner;
    let mut reset_m = serde_json::Map::new();
    reset_m.insert("count".into(), json!(ch_cnt.bounds().0.round() as u16));
    let mspec = mp_fx_menu_spec(
        snap,
        ch_cnt,
        f32::from(pt.count),
        Some(("animation.camera.setParticles", particles_layer_payload(snap, reset_m))),
    );
    apply_mp_fx_menu(&cnt_resp, &mspec, out);
    if d_cnt {
        handle_mp_fx_diamond_click(snap, ch_cnt, kstate, f32::from(pt.count), cnt.committed.map(|v| v as f32), out);
    } else if kstate == ChannelKeyState::Static {
        apply_particles_u64_drag_result(
            snap,
            &cnt,
            out,
            |p, v| p.count = (v as u16).min(MAX_PARTICLE_COUNT),
            |v| {
                let mut m = serde_json::Map::new();
                m.insert("count".into(), json!(v));
                particles_layer_payload(snap, m)
            },
        );
    } else {
        let f_res = DragF32Result {
            value: cnt.value as f32,
            dragging: cnt.dragging,
            cancelled: cnt.cancelled,
            committed: cnt.committed.map(|v| v as f32),
        };
        handle_mp_fx_keyed_drag(snap, ch_cnt, kstate, &f_res, out);
    }
}

fn draw_particle_size_cell(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &MultiplaneSnapshot,
    cell_w: f32,
    out: &mut MultiplaneCollect,
) {
    let pt = snap.effective_particles;
    let label_w = 48.0;
    let field_w = (cell_w - label_w - 15.0 - 6.0).clamp(44.0, 120.0);
    let sz = ui
        .allocate_ui_with_layout(
            vec2(cell_w, 20.0),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.spacing_mut().item_spacing.x = 3.0;
                ui.add_sized(
                    vec2(label_w, 18.0),
                    egui::Label::new(RichText::new(tl!("Size")).size(10.5).color(t.text_dim)).truncate(),
                );
                let (res, resp) = drag_f32_inner(
                    ui,
                    DragF32Cfg {
                        id: egui::Id::unique(("mp-pt-size", snap.cam_id, snap.active_particle_layer)),
                        stored: pt.size_px,
                        speed: 0.1,
                        range: MIN_PARTICLE_SIZE_PX..=MAX_PARTICLE_SIZE_PX,
                        decimals: 1,
                        suffix: " px",
                        width: Some(field_w),
                    },
                    None,
                    true,
                );
                let _ = resp.on_hover_text(tl!("Global camera parameter (applies across all frames)"));
                res
            },
        )
        .inner;
    apply_particles_drag_result(snap, &sz, out, |p, v| p.size_px = v, |v| {
        let mut m = serde_json::Map::new();
        m.insert("sizePx".into(), json!(v));
        particles_layer_payload(snap, m)
    });
}

fn draw_particle_opacity_cell(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &MultiplaneSnapshot,
    slot: ParticleLayerSlot,
    cell_w: f32,
    out: &mut MultiplaneCollect,
) {
    keyable_particle_f32_field(
        ui,
        t,
        snap,
        KeyableFxFieldSpec {
            ch: CameraFxChannelId::ParticleOpacity(slot),
            label: "Opacity",
            field_key: "opacity",
            cell_w,
            label_w: 48.0,
        },
        DragF32Cfg {
            id: egui::Id::unique(("mp-pt-opacity", snap.cam_id, snap.active_particle_layer)),
            stored: snap.effective_particles.opacity,
            speed: 0.01,
            range: 0.0..=1.0,
            decimals: 2,
            suffix: "",
            width: None,
        },
        |p, v| p.opacity = v,
        out,
    );
}

fn draw_particles_appearance_section(ui: &mut egui::Ui, t: &Tokens, snap: &MultiplaneSnapshot, out: &mut MultiplaneCollect) {
    section_header(ui, t, "sliders-horizontal", "Appearance");
    let pt = snap.effective_particles;
    let slot = ParticleLayerSlot::from_index(snap.active_particle_layer).unwrap_or(ParticleLayerSlot::L1);
    let avail = ui.available_width();
    if avail < 300.0 {
        draw_particle_count_cell(ui, t, snap, slot, avail, out);
        draw_particle_size_cell(ui, t, snap, avail, out);
        draw_particle_opacity_cell(ui, t, snap, slot, avail, out);
    } else {
        let col_w = ((avail - 6.0) * 0.5).max(140.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            draw_particle_count_cell(ui, t, snap, slot, col_w, out);
            draw_particle_size_cell(ui, t, snap, col_w, out);
        });
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            draw_particle_opacity_cell(ui, t, snap, slot, col_w, out);
        });
    }

    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(6.0, 3.0);
        ui.label(RichText::new(tl!("Primary")).size(10.5).color(t.text_dim));
        let mut primary = rgb_f32_to_u8(pt.color_rgb);
        if crate::widgets::color_edit_button_srgb(ui, &mut primary, tl!("Primary Particle Color")).changed() {
            let mut m = serde_json::Map::new();
            m.insert("colorRgb".into(), json!(rgb_u8_to_f32(primary)));
            out.set_particles_live_preview = Some(None);
            out.commands.push(("animation.camera.setParticles", particles_layer_payload(snap, m)));
        }

        ui.label(RichText::new(tl!("Secondary")).size(10.5).color(t.text_dim));
        let mut secondary = rgb_f32_to_u8(pt.secondary_color_rgb);
        if crate::widgets::color_edit_button_srgb(ui, &mut secondary, tl!("Secondary Particle Color")).changed() {
            let mut m = serde_json::Map::new();
            m.insert("secondaryColorRgb".into(), json!(rgb_u8_to_f32(secondary)));
            out.set_particles_live_preview = Some(None);
            out.commands.push(("animation.camera.setParticles", particles_layer_payload(snap, m)));
        }
    });
}

fn draw_particle_speed_cell(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &MultiplaneSnapshot,
    slot: ParticleLayerSlot,
    cell_w: f32,
    out: &mut MultiplaneCollect,
) {
    keyable_particle_f32_field(
        ui,
        t,
        snap,
        KeyableFxFieldSpec {
            ch: CameraFxChannelId::ParticleSpeed(slot),
            label: "Fall / Rise",
            field_key: "speedPxS",
            cell_w,
            label_w: 56.0,
        },
        DragF32Cfg {
            id: egui::Id::unique(("mp-pt-speed", snap.cam_id, snap.active_particle_layer)),
            stored: snap.effective_particles.speed_px_s,
            speed: 5.0,
            range: -MAX_PARTICLE_SPEED_PX_S..=MAX_PARTICLE_SPEED_PX_S,
            decimals: 1,
            suffix: " px/s",
            width: None,
        },
        |p, v| p.speed_px_s = v,
        out,
    );
}

fn draw_particle_wind_cell(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &MultiplaneSnapshot,
    slot: ParticleLayerSlot,
    cell_w: f32,
    out: &mut MultiplaneCollect,
) {
    keyable_particle_f32_field(
        ui,
        t,
        snap,
        KeyableFxFieldSpec {
            ch: CameraFxChannelId::ParticleWind(slot),
            label: "Wind",
            field_key: "windPxS",
            cell_w,
            label_w: 56.0,
        },
        DragF32Cfg {
            id: egui::Id::unique(("mp-pt-wind", snap.cam_id, snap.active_particle_layer)),
            stored: snap.effective_particles.wind_px_s,
            speed: 5.0,
            range: -MAX_PARTICLE_SPEED_PX_S..=MAX_PARTICLE_SPEED_PX_S,
            decimals: 1,
            suffix: " px/s",
            width: None,
        },
        |p, v| p.wind_px_s = v,
        out,
    );
}

fn draw_particle_sway_cell(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &MultiplaneSnapshot,
    slot: ParticleLayerSlot,
    cell_w: f32,
    out: &mut MultiplaneCollect,
) {
    keyable_particle_f32_field(
        ui,
        t,
        snap,
        KeyableFxFieldSpec {
            ch: CameraFxChannelId::ParticleTurbulence(slot),
            label: "Sway",
            field_key: "turbulencePx",
            cell_w,
            label_w: 56.0,
        },
        DragF32Cfg {
            id: egui::Id::unique(("mp-pt-sway", snap.cam_id, snap.active_particle_layer)),
            stored: snap.effective_particles.turbulence_px,
            speed: 1.0,
            range: 0.0..=MAX_PARTICLE_TURBULENCE_PX,
            decimals: 1,
            suffix: " px",
            width: None,
        },
        |p, v| p.turbulence_px = v,
        out,
    );
}

fn draw_particle_gusts_cell(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &MultiplaneSnapshot,
    slot: ParticleLayerSlot,
    cell_w: f32,
    out: &mut MultiplaneCollect,
) {
    keyable_particle_f32_field(
        ui,
        t,
        snap,
        KeyableFxFieldSpec {
            ch: CameraFxChannelId::ParticleGust(slot),
            label: "Gusts",
            field_key: "gustStrength",
            cell_w,
            label_w: 56.0,
        },
        DragF32Cfg {
            id: egui::Id::unique(("mp-pt-gusts", snap.cam_id, snap.active_particle_layer)),
            stored: snap.effective_particles.gust_strength,
            speed: 0.01,
            range: 0.0..=1.0,
            decimals: 2,
            suffix: "",
            width: None,
        },
        |p, v| p.gust_strength = v,
        out,
    );
}

fn draw_particle_swirl_cell(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &MultiplaneSnapshot,
    slot: ParticleLayerSlot,
    cell_w: f32,
    out: &mut MultiplaneCollect,
) {
    keyable_particle_f32_field(
        ui,
        t,
        snap,
        KeyableFxFieldSpec {
            ch: CameraFxChannelId::ParticleSwirl(slot),
            label: "Swirl",
            field_key: "swirlStrength",
            cell_w,
            label_w: 56.0,
        },
        DragF32Cfg {
            id: egui::Id::unique(("mp-pt-swirl", snap.cam_id, snap.active_particle_layer)),
            stored: snap.effective_particles.swirl_strength,
            speed: 0.01,
            range: 0.0..=1.0,
            decimals: 2,
            suffix: "",
            width: None,
        },
        |p, v| p.swirl_strength = v,
        out,
    );
}

fn draw_particles_motion_section(ui: &mut egui::Ui, t: &Tokens, snap: &MultiplaneSnapshot, out: &mut MultiplaneCollect) {
    let slot = ParticleLayerSlot::from_index(snap.active_particle_layer).unwrap_or(ParticleLayerSlot::L1);
    let avail = ui.available_width();
    if avail < 300.0 {
        draw_particle_speed_cell(ui, t, snap, slot, avail, out);
        draw_particle_wind_cell(ui, t, snap, slot, avail, out);
        draw_particle_sway_cell(ui, t, snap, slot, avail, out);
        draw_particle_gusts_cell(ui, t, snap, slot, avail, out);
        draw_particle_swirl_cell(ui, t, snap, slot, avail, out);
    } else {
        let col_w = ((avail - 6.0) * 0.5).max(140.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            draw_particle_speed_cell(ui, t, snap, slot, col_w, out);
            draw_particle_wind_cell(ui, t, snap, slot, col_w, out);
        });
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            draw_particle_sway_cell(ui, t, snap, slot, col_w, out);
            draw_particle_gusts_cell(ui, t, snap, slot, col_w, out);
        });
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            draw_particle_swirl_cell(ui, t, snap, slot, col_w, out);
        });
    }
}

fn draw_particles_depth_and_seed_section(ui: &mut egui::Ui, t: &Tokens, snap: &MultiplaneSnapshot, out: &mut MultiplaneCollect) {
    section_header(ui, t, "layers", "Depth Volume & Seed");
    let pt = snap.effective_particles;
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
        ui.label(RichText::new(tl!("Z Min")).size(10.5).color(t.text_dim));
        let zmin = drag_f32_control(
            ui,
            egui::Id::unique(("mp-pt-zmin", snap.cam_id, snap.active_particle_layer)),
            pt.z_min,
            4.0,
            -MAX_DEPTH_Z..=MAX_DEPTH_Z,
            "",
        );
        apply_particles_drag_result(
            snap,
            &zmin,
            out,
            |p, v| {
                let (lo, hi) = particles_z_bounds(snap.particles.z_min, snap.particles.z_max, true, v);
                p.z_min = lo;
                p.z_max = hi;
            },
            |v| particles_z_commit_payload(snap, true, v),
        );

        ui.label(RichText::new(tl!("Z Max")).size(10.5).color(t.text_dim));
        let zmax = drag_f32_control(
            ui,
            egui::Id::unique(("mp-pt-zmax", snap.cam_id, snap.active_particle_layer)),
            pt.z_max,
            4.0,
            -MAX_DEPTH_Z..=MAX_DEPTH_Z,
            "",
        );
        apply_particles_drag_result(
            snap,
            &zmax,
            out,
            |p, v| {
                let (lo, hi) = particles_z_bounds(snap.particles.z_min, snap.particles.z_max, false, v);
                p.z_min = lo;
                p.z_max = hi;
            },
            |v| particles_z_commit_payload(snap, false, v),
        );
    });

    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(3.0, 3.0);
        for (label, lo, hi) in [("Front", -300.0_f32, 0.0_f32), ("Stage", -300.0_f32, 500.0_f32), ("Back", 100.0_f32, 600.0_f32)] {
            let active = pt.enabled && (pt.z_min - lo).abs() < 0.5 && (pt.z_max - hi).abs() < 0.5;
            let btn = egui::Button::new(RichText::new(tl!(label)).size(10.0).color(if active { t.accent_text } else { t.text }))
                .fill(if active { t.accent_soft } else { t.field })
                .stroke(Stroke::new(1.0, if active { t.accent } else { t.field_border }))
                .corner_radius(CornerRadius::from(t.radius_sm));
            if ui.add(btn).clicked() {
                let mut m = serde_json::Map::new();
                m.insert("zMin".into(), json!(lo));
                m.insert("zMax".into(), json!(hi));
                out.set_particles_live_preview = Some(None);
                out.set_camera_fx_preview = Some(None);
                out.commands.push(("animation.camera.setParticles", particles_layer_payload(snap, m)));
            }
        }
    });

    if !snap.multiplane.enabled {
        ui.label(
            RichText::new(tl!("Enable Multiplane 2.5D for layer Z-interleaving, DoF & haze."))
                .size(10.0)
                .color(t.text_dim),
        );
    }

    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
        ui.label(RichText::new(tl!("Seed")).size(10.5).color(t.text_dim));
        let sd = drag_u64_control(ui, egui::Id::unique(("mp-pt-seed", snap.cam_id, snap.active_particle_layer)), pt.seed, 1.0, 0..=999_999);
        apply_particles_u64_drag_result(snap, &sd, out, |p, v| p.seed = v, |v| {
            let mut m = serde_json::Map::new();
            m.insert("seed".into(), json!(v));
            particles_layer_payload(snap, m)
        });
        if crate::icons::button_with_icon_size(ui, "sparkles", 18.0, 11.0, false, tl!("Randomize Seed")).clicked() {
            let next = next_particle_seed(pt.seed);
            let mut m = serde_json::Map::new();
            m.insert("seed".into(), json!(next));
            out.set_particles_live_preview = Some(None);
            out.set_camera_fx_preview = Some(None);
            out.commands.push(("animation.camera.setParticles", particles_layer_payload(snap, m)));
        }
    });
}

fn draw_particles_tab(ui: &mut egui::Ui, t: &Tokens, snap: &MultiplaneSnapshot, out: &mut MultiplaneCollect) {
    draw_particles_camera_hint(ui, t, snap, out);
    draw_particles_header_section(ui, t, snap, out);
    ui.add_space(2.0);
    draw_particles_presets_row(ui, t, snap, out);
    ui.separator();
    draw_particles_style_section(ui, t, snap, out);
    ui.separator();
    draw_particles_appearance_section(ui, t, snap, out);
    ui.separator();
    draw_particles_motion_section(ui, t, snap, out);
    ui.separator();
    draw_particles_depth_and_seed_section(ui, t, snap, out);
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
    if let Some(idx) = collect.set_active_particle_layer {
        ui_state.active_particle_layer = idx.min(MAX_PARTICLE_LAYERS - 1);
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
    let has_particles_cmd = collect.commands.iter().any(|(cmd, _)| *cmd == "animation.camera.setParticles");
    if has_particles_cmd && collect.set_particles_live_preview.is_none() {
        app.ui.timeline.particles_live_preview = None;
    }
    if let Some(pt_prev) = collect.set_particles_live_preview {
        app.ui.timeline.particles_live_preview = pt_prev;
        ctx.request_repaint();
    }
    if let Some(fx_prev) = collect.set_camera_fx_preview {
        app.ui.timeline.camera_fx_live_preview = fx_prev;
        ctx.request_repaint();
    }
    if let Some((cid, ch)) = collect.open_camera_fx_graph {
        crate::panels::timeline_ui::focus_camera_fx_graph(app, ctx, cid, ch);
    }
    if let Some((cid, ch)) = collect.open_camera_channel_graph {
        crate::panels::timeline_ui::focus_camera_channel_graph(app, ctx, cid, ch);
    }
    let has_motion_cmd = collect.commands.iter().any(|(cmd, _)| cmd.starts_with("animation.motion."));
    if has_motion_cmd && collect.set_motion_live_preview.is_none() {
        app.ui.timeline.layer_motion_live_preview = None;
    }
    if let Some(prev) = collect.set_motion_live_preview {
        app.ui.timeline.layer_motion_live_preview = prev;
        ctx.request_repaint();
    }
    if collect.enable_pick_focus {
        app.ui.timeline.camera_monitor_ui.pick_focus_active = true;
    }
    if collect.open_camera_monitor {
        crate::panels::timeline_ui::queue_panel_cmd(ctx, "window.panel.cameraMonitor", true);
    }
    if let Some((lid, ch)) = collect.open_graph {
        crate::panels::timeline_ui::focus_layer_graph(app, ctx, lid, Some(ch));
    }
    for (cmd, params) in collect.commands {
        if let Err(err) = app.run(cmd, params) {
            app.ui.status = err;
            app.ui.status_error = true;
        }
    }
}

/// Dockable and floating 2.5D Multiplane Studio tab body (`0`: Stage & Lens, `1`: Focus & Haze, `2`: Overhead Map, `_`: Particles).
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
            2 => {
                draw_overhead_map_tab(ui, &t, &snap, &state, &mut collect);
            }
            _ => {
                egui::ScrollArea::vertical()
                    .id_salt(egui::Id::unique("mp-particles-scroll"))
                    .auto_shrink([false, false])
                    .show(ui, |ui| draw_particles_tab(ui, &t, &snap, &mut collect));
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
            active_particle_layer: 0,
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
        let depth_state = if !has_depth_keys {
            ChannelKeyState::Static
        } else if has_depth_key_at_frame {
            ChannelKeyState::Keyed
        } else {
            ChannelKeyState::InBetween
        };
        MultiplaneSnapshot {
            doc_id: 1,
            cam_id: 7,
            cam_name: "Camera 1".to_owned(),
            has_camera: true,
            camera_enabled: true,
            cam_locked: false,
            frame: 12,
            doc_size: photocraft_geom::Size { width: 1920, height: 1080 },
            auto_key,
            layer_auto_key: auto_key,
            multiplane: CameraMultiplane { enabled: true, ..Default::default() },
            effective_haze: photocraft_doc::CameraHaze::default(),
            active_particle_layer: 0,
            particles: CameraParticles::default(),
            effective_particles: CameraParticles::default(),
            particle_layers: vec![CameraParticles::default()],
            eval_particle_layers: vec![CameraParticles::default()],
            fx_tracks: std::collections::BTreeMap::new(),
            depth_pose: CameraDepthPose { cam_z: 100.0, focus_z: 200.0 },
            cam_z_state: depth_state,
            focus_z_state: depth_state,
            default_tangent: photocraft_doc::CameraInterp::Auto,
            active_layer: None,
            visible_layers: Vec::new(),
            selected_layer_ids: Vec::new(),
        }
    }

    #[test]
    fn depth_slider_respects_auto_key_off_and_zero_delta_overhead_release_preserves_preview() {
        // Auto-Key OFF on an unkeyed frame with existing depth keys -> preview only, no setChannelKey command.
        let snap_preview = test_snapshot(false, true, false);
        let mut out_cam = MultiplaneCollect::default();
        commit_depth_slider_value(&snap_preview, DepthSliderChannel::CamZ, 240.0, &mut out_cam);
        assert!(out_cam.commands.is_empty(), "CamZ must not emit setChannelKey when Auto-Key is OFF on an unkeyed frame");
        assert_eq!(out_cam.set_depth_preview, Some(Some((7, 12, CameraDepthPose { cam_z: 240.0, focus_z: 200.0 }))));

        let mut out_focus = MultiplaneCollect::default();
        commit_depth_slider_value(&snap_preview, DepthSliderChannel::FocusZ, 360.0, &mut out_focus);
        assert!(out_focus.commands.is_empty(), "FocusZ must not emit setChannelKey when Auto-Key is OFF on an unkeyed frame");
        assert_eq!(out_focus.set_depth_preview, Some(Some((7, 12, CameraDepthPose { cam_z: 100.0, focus_z: 360.0 }))));

        // Auto-Key ON -> emits setChannelKey and clears preview.
        let snap_autokey = test_snapshot(true, true, false);
        let mut out_ak_cam = MultiplaneCollect::default();
        commit_depth_slider_value(&snap_autokey, DepthSliderChannel::CamZ, 240.0, &mut out_ak_cam);
        assert_eq!(out_ak_cam.commands.len(), 1);
        assert_eq!(out_ak_cam.commands[0].0, "animation.camera.setChannelKey");
        assert_eq!(out_ak_cam.set_depth_preview, Some(None));

        let mut out_ak_focus = MultiplaneCollect::default();
        commit_depth_slider_value(&snap_autokey, DepthSliderChannel::FocusZ, 360.0, &mut out_ak_focus);
        assert_eq!(out_ak_focus.commands.len(), 1);
        assert_eq!(out_ak_focus.commands[0].0, "animation.camera.setChannelKey");
        assert_eq!(out_ak_focus.set_depth_preview, Some(None));

        // Existing depth key at current frame (even with Auto-Key OFF) -> updates keyframe via setChannelKey.
        let snap_keyed = test_snapshot(false, true, true);
        let mut out_kf = MultiplaneCollect::default();
        commit_depth_slider_value(&snap_keyed, DepthSliderChannel::CamZ, 180.0, &mut out_kf);
        assert_eq!(out_kf.commands.len(), 1);
        assert_eq!(out_kf.commands[0].0, "animation.camera.setChannelKey");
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

    #[test]
    fn multiplane_layer_z_evaluates_keyed_depth_and_routes_keyed_vs_static_commits() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({ "width": 128, "height": 128 })).expect("new doc");
        app.run("timeline.create", json!({ "duration": 24, "fps": 24.0 })).expect("timeline");
        let lid = app.session.active().expect("doc").active_layer.expect("layer");
        app.run("layer.setDepth", json!({ "layer": lid.0, "zDepth": 100.0 })).expect("static depth");

        // Static DepthZ -> routes drag commit to layer.setDepth.
        let snap_static = build_snapshot(&app).expect("static snap");
        let layer_static = snap_static.active_layer.as_ref().expect("active layer");
        assert!((layer_static.display_z_depth - 100.0).abs() < 1e-4);
        assert_eq!(
            channel_key_state(&layer_static.committed_motion, AnimChannelId::DepthZ, 0),
            ChannelKeyState::Static
        );
        let static_target = LayerZTarget {
            id: layer_static.id,
            z_depth: layer_static.z_depth,
            display_z_depth: layer_static.display_z_depth,
            locked: layer_static.locked,
            committed_motion: &layer_static.committed_motion,
            effective_motion: &layer_static.effective_motion,
        };
        let mut out_static = MultiplaneCollect::default();
        let drag_commit = DragF32Result { value: 250.0, dragging: false, cancelled: false, committed: Some(250.0) };
        apply_keyable_layer_z_drag_result(&snap_static, &static_target, &drag_commit, &mut out_static);
        assert_eq!(out_static.commands.len(), 1);
        assert_eq!(out_static.commands[0].0, "layer.setDepth");
        assert!(out_static.set_motion_live_preview.is_none());

        // Key DepthZ at F0 (-200.0) and F10 (+200.0), seek to F5 -> display_z_depth == 0.0 (InBetween).
        app.run("animation.motion.setKey", json!({ "layer": lid.0, "frame": 0, "channel": "depthZ", "value": -200.0 }))
            .expect("key F0");
        app.run("animation.motion.setKey", json!({ "layer": lid.0, "frame": 10, "channel": "depthZ", "value": 200.0 }))
            .expect("key F10");
        app.run("timeline.setFrame", json!({ "frame": 5 })).expect("seek F5");

        let snap5 = build_snapshot(&app).expect("snap F5");
        let layer5 = snap5.active_layer.as_ref().expect("layer F5");
        assert!((layer5.display_z_depth - 0.0).abs() < 1e-4);
        assert_eq!(channel_key_state(&layer5.committed_motion, AnimChannelId::DepthZ, 5), ChannelKeyState::InBetween);
        let target5 = LayerZTarget {
            id: layer5.id,
            z_depth: layer5.z_depth,
            display_z_depth: layer5.display_z_depth,
            locked: layer5.locked,
            committed_motion: &layer5.committed_motion,
            effective_motion: &layer5.effective_motion,
        };

        // Auto-Key ON on in-between frame -> commits animation.motion.setKey (depthZ).
        let mut out_ak_on = MultiplaneCollect::default();
        apply_keyable_layer_z_drag_result(&snap5, &target5, &drag_commit, &mut out_ak_on);
        assert_eq!(out_ak_on.commands.len(), 1);
        assert_eq!(out_ak_on.commands[0].0, "animation.motion.setKey");
        assert_eq!(out_ak_on.commands[0].1["channel"], "depthZ");
        assert_eq!(out_ak_on.commands[0].1["frame"], 5);
        assert_eq!(out_ak_on.set_motion_live_preview, Some(None));

        // Auto-Key OFF on in-between frame -> resting LayerMotionLivePreview { dragging: false }, 0 commands.
        app.ui.timeline.layer_motion_ui.auto_key = false;
        let snap5_off = build_snapshot(&app).expect("snap F5 off");
        let layer5_off = snap5_off.active_layer.as_ref().expect("layer F5 off");
        let target5_off = LayerZTarget {
            id: layer5_off.id,
            z_depth: layer5_off.z_depth,
            display_z_depth: layer5_off.display_z_depth,
            locked: layer5_off.locked,
            committed_motion: &layer5_off.committed_motion,
            effective_motion: &layer5_off.effective_motion,
        };
        let mut out_ak_off = MultiplaneCollect::default();
        apply_keyable_layer_z_drag_result(&snap5_off, &target5_off, &drag_commit, &mut out_ak_off);
        assert!(out_ak_off.commands.is_empty());
        let prev = out_ak_off
            .set_motion_live_preview
            .expect("must set preview")
            .expect("must be Some(preview)");
        assert!(!prev.dragging);
        assert_eq!(prev.motion.eval_transform_at(5, 100.0).depth_z, Some(250.0));

        // Auto-Key OFF on keyed frame F0 -> still commits animation.motion.setKey (depthZ).
        app.run("timeline.setFrame", json!({ "frame": 0 })).expect("seek F0");
        let snap0_off = build_snapshot(&app).expect("snap F0 off");
        let layer0_off = snap0_off.active_layer.as_ref().expect("layer F0 off");
        assert!((layer0_off.display_z_depth - (-200.0)).abs() < 1e-4);
        assert_eq!(channel_key_state(&layer0_off.committed_motion, AnimChannelId::DepthZ, 0), ChannelKeyState::Keyed);
        let target0_off = LayerZTarget {
            id: layer0_off.id,
            z_depth: layer0_off.z_depth,
            display_z_depth: layer0_off.display_z_depth,
            locked: layer0_off.locked,
            committed_motion: &layer0_off.committed_motion,
            effective_motion: &layer0_off.effective_motion,
        };
        let mut out_keyed = MultiplaneCollect::default();
        apply_layer_z_quick_preset(&snap0_off, &target0_off, -300.0, &mut out_keyed);
        assert_eq!(out_keyed.commands.len(), 1);
        assert_eq!(out_keyed.commands[0].0, "animation.motion.setKey");
        assert_eq!(out_keyed.commands[0].1["channel"], "depthZ");
        assert_eq!(out_keyed.commands[0].1["value"], -300.0);
    }

    #[test]
    fn overhead_map_uses_display_z_depth_and_routes_keyed_layer_drag_to_motion_key() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({ "width": 128, "height": 128 })).expect("new doc");
        app.run("timeline.create", json!({ "duration": 24, "fps": 24.0 })).expect("timeline");
        let lid = app.session.active().expect("doc").active_layer.expect("layer");
        // Static z_depth is 0, keyed DepthZ evaluates to 1800 at F5 (well above default range).
        app.run("animation.motion.setKey", json!({ "layer": lid.0, "frame": 0, "channel": "depthZ", "value": 1600.0 }))
            .expect("key F0");
        app.run("animation.motion.setKey", json!({ "layer": lid.0, "frame": 10, "channel": "depthZ", "value": 2000.0 }))
            .expect("key F10");
        app.run("timeline.setFrame", json!({ "frame": 5 })).expect("seek F5");

        let snap_on = build_snapshot(&app).expect("snap F5 ak on");
        let idle_state = MultiplaneUiState::default();
        let range = compute_overhead_range(&snap_on, &idle_state);
        assert!(range.max_z > 1800.0, "compute_overhead_range must include evaluated display_z_depth (1800), got max_z={}", range.max_z);

        // Dragging keyed DepthZ layer with Auto-Key ON routes release to animation.motion.setKey (depthZ).
        let drag_state = MultiplaneUiState {
            overhead_drag_layer: Some((lid.0, 1800.0, 2100.0)),
            ..Default::default()
        };
        let mut out_on = MultiplaneCollect::default();
        handle_overhead_drag_release(&snap_on, &drag_state, &mut out_on);
        assert_eq!(out_on.commands.len(), 1);
        assert_eq!(out_on.commands[0].0, "animation.motion.setKey");
        assert_eq!(out_on.commands[0].1["layer"], lid.0);
        assert_eq!(out_on.commands[0].1["frame"], 5);
        assert_eq!(out_on.commands[0].1["channel"], "depthZ");
        assert_eq!(out_on.commands[0].1["value"], 2100.0);
        assert_eq!(out_on.set_motion_live_preview, Some(None));

        // Dragging keyed DepthZ layer on unkeyed F5 with Auto-Key OFF -> resting LayerMotionLivePreview { dragging: false }.
        app.ui.timeline.layer_motion_ui.auto_key = false;
        let snap_off = build_snapshot(&app).expect("snap F5 ak off");
        let mut out_off = MultiplaneCollect::default();
        handle_overhead_drag_release(&snap_off, &drag_state, &mut out_off);
        assert!(out_off.commands.is_empty(), "Auto-Key OFF on unkeyed frame must not emit layer.setDepth or setKey");
        let prev = out_off
            .set_motion_live_preview
            .expect("must set resting preview")
            .expect("must be Some(preview)");
        assert!(!prev.dragging);
        assert_eq!(prev.motion.eval_transform_at(5, 0.0).depth_z, Some(2100.0));

        // Zero-delta release at committed depth (1800.0) with Auto-Key OFF clears preview instead of leaving a phantom resting preview.
        let zero_committed_drag = MultiplaneUiState {
            overhead_drag_layer: Some((lid.0, 1800.0, 1800.0)),
            ..Default::default()
        };
        let mut out_zero = MultiplaneCollect::default();
        handle_overhead_drag_release(&snap_off, &zero_committed_drag, &mut out_zero);
        assert!(out_zero.commands.is_empty());
        assert_eq!(
            out_zero.set_motion_live_preview,
            Some(None),
            "zero-delta release at committed depth with Auto-Key OFF must clear live preview"
        );

        // Zero-delta release while holding a prior resting preview (2100.0 != committed 1800.0) keeps the resting preview.
        let zero_previewed_drag = MultiplaneUiState {
            overhead_drag_layer: Some((lid.0, 2100.0, 2100.0)),
            ..Default::default()
        };
        let mut out_keep = MultiplaneCollect::default();
        handle_overhead_drag_release(&snap_off, &zero_previewed_drag, &mut out_keep);
        assert!(out_keep.commands.is_empty());
        let kept = out_keep
            .set_motion_live_preview
            .expect("must keep resting preview")
            .expect("must be Some(preview)");
        assert!(!kept.dragging);
        assert_eq!(kept.motion.eval_transform_at(5, 0.0).depth_z, Some(2100.0));
    }

    fn assert_camera_depth_diamond_none_clicks() {
        let snap_static = test_snapshot(false, false, false);
        assert_eq!(camera_depth_channel_state(&snap_static, DepthSliderChannel::CamZ), ChannelKeyState::Static);
        let mut out = MultiplaneCollect::default();
        apply_camera_depth_diamond_click(&snap_static, DepthSliderChannel::CamZ, ChannelKeyState::Static, None, &mut out);
        assert_eq!(out.set_depth_preview, Some(None));
        assert_eq!(out.commands.len(), 1);
        assert_eq!(out.commands[0].0, "animation.camera.setChannelKey");
        assert_eq!(out.commands[0].1["cameraId"], 7);
        assert_eq!(out.commands[0].1["frame"], 12);
        assert_eq!(out.commands[0].1["channel"], "camZ");
        assert_eq!(out.commands[0].1["value"], 100.0);

        let mut out_focus = MultiplaneCollect::default();
        apply_camera_depth_diamond_click(&snap_static, DepthSliderChannel::FocusZ, ChannelKeyState::Static, None, &mut out_focus);
        assert_eq!(out_focus.commands.len(), 1);
        assert_eq!(out_focus.commands[0].0, "animation.camera.setChannelKey");
        assert_eq!(out_focus.commands[0].1["channel"], "focusZ");
        assert_eq!(out_focus.commands[0].1["value"], 200.0);

        let snap_between = test_snapshot(false, true, false);
        assert_eq!(camera_depth_channel_state(&snap_between, DepthSliderChannel::CamZ), ChannelKeyState::InBetween);
        let mut out_between = MultiplaneCollect::default();
        apply_camera_depth_diamond_click(&snap_between, DepthSliderChannel::CamZ, ChannelKeyState::InBetween, None, &mut out_between);
        assert_eq!(out_between.commands.len(), 1);
        assert_eq!(out_between.commands[0].0, "animation.camera.setChannelKey");

        let snap_keyed = test_snapshot(false, true, true);
        assert_eq!(camera_depth_channel_state(&snap_keyed, DepthSliderChannel::CamZ), ChannelKeyState::Keyed);
        let mut out_keyed = MultiplaneCollect::default();
        apply_camera_depth_diamond_click(&snap_keyed, DepthSliderChannel::CamZ, ChannelKeyState::Keyed, None, &mut out_keyed);
        assert_eq!(out_keyed.set_depth_preview, Some(None));
        assert_eq!(out_keyed.commands.len(), 1);
        assert_eq!(out_keyed.commands[0].0, "animation.camera.deleteChannelKeys");
        assert_eq!(out_keyed.commands[0].1["items"][0]["channel"], "camZ");
        assert_eq!(out_keyed.commands[0].1["items"][0]["frames"], json!([12]));
    }

    fn assert_camera_depth_diamond_same_frame_commits() {
        let snap_static = test_snapshot(false, false, false);
        let mut out_static_cz = MultiplaneCollect::default();
        commit_depth_slider_value(&snap_static, DepthSliderChannel::CamZ, 250.0, &mut out_static_cz);
        apply_camera_depth_diamond_click(&snap_static, DepthSliderChannel::CamZ, ChannelKeyState::Static, Some(250.0), &mut out_static_cz);
        assert_eq!(out_static_cz.set_depth_preview, Some(None));
        assert_eq!(out_static_cz.commands.len(), 1, "Static CamZ commit + diamond must replace setMultiplane");
        assert_eq!(out_static_cz.commands[0].0, "animation.camera.setChannelKey");
        assert_eq!(out_static_cz.commands[0].1["frame"], 12);
        assert_eq!(out_static_cz.commands[0].1["channel"], "camZ");
        assert_eq!(out_static_cz.commands[0].1["value"], 250.0);

        let mut out_static_fz = MultiplaneCollect::default();
        commit_depth_slider_value(&snap_static, DepthSliderChannel::FocusZ, 350.0, &mut out_static_fz);
        apply_camera_depth_diamond_click(&snap_static, DepthSliderChannel::FocusZ, ChannelKeyState::Static, Some(350.0), &mut out_static_fz);
        assert_eq!(out_static_fz.set_depth_preview, Some(None));
        assert_eq!(out_static_fz.commands.len(), 1, "Static FocusZ commit + diamond must replace setMultiplane");
        assert_eq!(out_static_fz.commands[0].0, "animation.camera.setChannelKey");
        assert_eq!(out_static_fz.commands[0].1["frame"], 12);
        assert_eq!(out_static_fz.commands[0].1["channel"], "focusZ");
        assert_eq!(out_static_fz.commands[0].1["value"], 350.0);

        let snap_between = test_snapshot(false, true, false);
        let mut out_between_commit = MultiplaneCollect::default();
        commit_depth_slider_value(&snap_between, DepthSliderChannel::CamZ, 275.0, &mut out_between_commit);
        assert!(out_between_commit.commands.is_empty());
        apply_camera_depth_diamond_click(
            &snap_between,
            DepthSliderChannel::CamZ,
            ChannelKeyState::InBetween,
            Some(275.0),
            &mut out_between_commit,
        );
        assert_eq!(out_between_commit.set_depth_preview, Some(None));
        assert_eq!(out_between_commit.commands.len(), 1);
        assert_eq!(out_between_commit.commands[0].0, "animation.camera.setChannelKey");
        assert_eq!(out_between_commit.commands[0].1["value"], 275.0);
        // Repeating with an identical setChannelKey already queued must not duplicate it.
        apply_camera_depth_diamond_click(
            &snap_between,
            DepthSliderChannel::CamZ,
            ChannelKeyState::InBetween,
            Some(275.0),
            &mut out_between_commit,
        );
        assert_eq!(out_between_commit.commands.len(), 1);

        let snap_between_ak = test_snapshot(true, true, false);
        let mut out_between_ak = MultiplaneCollect::default();
        commit_depth_slider_value(&snap_between_ak, DepthSliderChannel::FocusZ, 410.0, &mut out_between_ak);
        apply_camera_depth_diamond_click(
            &snap_between_ak,
            DepthSliderChannel::FocusZ,
            ChannelKeyState::InBetween,
            Some(410.0),
            &mut out_between_ak,
        );
        assert_eq!(out_between_ak.commands.len(), 1);
        assert_eq!(out_between_ak.commands[0].0, "animation.camera.setChannelKey");
        assert_eq!(out_between_ak.commands[0].1["value"], 410.0);

        let snap_keyed = test_snapshot(false, true, true);
        let mut out_keyed_commit = MultiplaneCollect::default();
        commit_depth_slider_value(&snap_keyed, DepthSliderChannel::FocusZ, 320.0, &mut out_keyed_commit);
        apply_camera_depth_diamond_click(
            &snap_keyed,
            DepthSliderChannel::FocusZ,
            ChannelKeyState::Keyed,
            Some(320.0),
            &mut out_keyed_commit,
        );
        assert_eq!(out_keyed_commit.commands.len(), 1);
        assert_eq!(out_keyed_commit.commands[0].0, "animation.camera.setChannelKey");
        assert_eq!(out_keyed_commit.commands[0].1["value"], 320.0);
    }

    fn assert_layer_z_diamond_clicks() {
        let snap_static = test_snapshot(false, false, false);
        let motion = LayerMotion::default();
        let target = LayerZTarget {
            id: 5,
            z_depth: 0.0,
            display_z_depth: 125.0,
            locked: false,
            committed_motion: &motion,
            effective_motion: &motion,
        };
        let mut out_z_set = MultiplaneCollect::default();
        apply_layer_z_diamond_click(&snap_static, &target, ChannelKeyState::Static, 125.0, false, &mut out_z_set);
        assert_eq!(out_z_set.commands.len(), 1);
        assert_eq!(out_z_set.commands[0].0, "animation.motion.setKey");
        assert_eq!(out_z_set.commands[0].1["channel"], "depthZ");
        assert_eq!(out_z_set.commands[0].1["value"], 125.0);

        let mut out_z_del = MultiplaneCollect::default();
        apply_layer_z_diamond_click(&snap_static, &target, ChannelKeyState::Keyed, 125.0, false, &mut out_z_del);
        assert_eq!(out_z_del.commands.len(), 1);
        assert_eq!(out_z_del.commands[0].0, "animation.motion.deleteKey");
        assert_eq!(out_z_del.commands[0].1["channel"], "depthZ");

        let mut out_z_commit = MultiplaneCollect::default();
        out_z_commit.commands.push(("layer.setDepth", json!({ "layer": 5, "zDepth": 175.0 })));
        apply_layer_z_diamond_click(&snap_static, &target, ChannelKeyState::Static, 175.0, true, &mut out_z_commit);
        assert_eq!(out_z_commit.commands.len(), 1, "same-frame static commit + diamond must replace duplicate layer.setDepth");
        assert_eq!(out_z_commit.commands[0].0, "animation.motion.setKey");

        let locked_target = LayerZTarget {
            id: 5,
            z_depth: 0.0,
            display_z_depth: 125.0,
            locked: true,
            committed_motion: &motion,
            effective_motion: &motion,
        };
        let mut out_locked = MultiplaneCollect::default();
        apply_layer_z_diamond_click(&snap_static, &locked_target, ChannelKeyState::Static, 125.0, false, &mut out_locked);
        assert!(out_locked.commands.is_empty(), "locked layer must not emit layer Z key commands");
    }

    fn assert_220px_depth_diamonds_toggle_in_harness() {
        use egui_kittest::kittest::Queryable;

        struct DiamondHarness {
            app: PhotocraftApp,
            tab: usize,
        }
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({ "width": 128, "height": 128 })).expect("new doc");
        app.run("timeline.create", json!({ "duration": 24, "fps": 24.0 })).expect("timeline");
        app.run("animation.camera.enable", json!({ "enabled": true })).expect("enable camera");
        let lid = app.session.active().expect("doc").active_layer.expect("layer");

        let mut h = egui_kittest::Harness::builder().with_size(vec2(220.0, 620.0)).build_ui_state(
            |ui, st: &mut DiamondHarness| {
                if ui.ctx().fonts(|f| f.families().contains(&egui::FontFamily::Name("medium".into()))) {
                    multiplane_tab_body(&mut st.app, ui, st.tab);
                }
            },
            DiamondHarness { app, tab: 0 },
        );
        PhotocraftApp::setup_context(&h.ctx, crate::theme::ThemeKind::ALL[0]);
        h.run_steps(3);

        let stage_label = format!("Toggle key {} ({})", AnimChannelId::DepthZ.label(), lid.0);
        let _ = h.get_by_label(&stage_label);

        let assert_layer_keyed = |app: &PhotocraftApp, expected: bool| {
            let doc = &app.session.active().expect("doc").doc;
            let is_keyed = doc
                .layer(lid)
                .and_then(|l| l.anim_motion.as_deref())
                .is_some_and(|m| channel_key_state(m, AnimChannelId::DepthZ, 0) == ChannelKeyState::Keyed);
            assert_eq!(is_keyed, expected);
        };
        let assert_cam_depth_tracks = |app: &PhotocraftApp, expect_cam_z: bool, expect_focus_z: bool| {
            let doc = &app.session.active().expect("doc").doc;
            let cam = camera_overlay::active_camera_for_edit(doc).expect("camera");
            assert_eq!(cam.multiplane.cam_z_track.key_at(0).is_some(), expect_cam_z);
            assert_eq!(cam.multiplane.focus_z_track.key_at(0).is_some(), expect_focus_z);
        };

        h.get_by_label("Toggle key Depth Z").click();
        h.run_steps(2);
        assert_layer_keyed(&h.state().app, true);
        h.get_by_label("Toggle key Depth Z").click();
        h.run_steps(2);
        assert_layer_keyed(&h.state().app, false);

        h.get_by_label("Toggle Camera Z Key").click();
        h.run_steps(2);
        assert_cam_depth_tracks(&h.state().app, true, false);
        h.get_by_label("Toggle Camera Z Key").click();
        h.run_steps(2);
        assert_cam_depth_tracks(&h.state().app, false, false);

        h.state_mut().tab = 1;
        h.run_steps(3);
        h.get_by_label("Toggle Focus Z Key").click();
        h.run_steps(2);
        assert_cam_depth_tracks(&h.state().app, false, true);
        h.get_by_label("Toggle Focus Z Key").click();
        h.run_steps(2);
        assert_cam_depth_tracks(&h.state().app, false, false);
    }

    #[test]
    fn depth_diamonds_toggle_camera_depth_and_layer_z_keys() {
        assert_camera_depth_diamond_none_clicks();
        assert_camera_depth_diamond_same_frame_commits();
        assert_layer_z_diamond_clicks();
        assert_220px_depth_diamonds_toggle_in_harness();
    }

    #[test]
    fn particles_tab_docking_presets_z_clamp_overhead_and_220px_render() {
        use egui_kittest::kittest::Queryable;

        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({ "width": 128, "height": 128 })).expect("new doc");
        app.run("timeline.create", json!({ "duration": 24, "fps": 24.0 })).expect("timeline");
        app.run("animation.camera.enable", json!({ "enabled": true })).expect("enable camera");

        // Open window.panel.multiplane and assert all 4 tabs including multiplaneParticles are present.
        app.run("window.panel.multiplane", json!({ "show": true })).expect("open multiplane");
        for panel_id in ["multiplaneStage", "multiplaneFocus", "multiplaneOverhead", "multiplaneParticles"] {
            assert_eq!(
                crate::panel_docking::checked(&app, &format!("window.panel.{panel_id}")),
                Some(true),
                "{panel_id} must be open after window.panel.multiplane"
            );
        }
        app.run("window.panel.multiplaneParticles", json!({ "show": false })).expect("close multiplaneParticles");
        assert_eq!(crate::panel_docking::checked(&app, "window.panel.multiplaneParticles"), Some(false));
        app.run("window.panel.multiplaneParticles", json!({ "show": true })).expect("reopen multiplaneParticles");
        assert_eq!(crate::panel_docking::checked(&app, "window.panel.multiplaneParticles"), Some(true));

        // Render Particles tab at 220x560; click Sakura preset, then Reset Particles.
        let mut h = egui_kittest::Harness::builder().with_size(vec2(220.0, 560.0)).build_ui_state(
            |ui, app: &mut PhotocraftApp| {
                if ui.ctx().fonts(|f| f.families().contains(&egui::FontFamily::Name("medium".into()))) {
                    multiplane_tab_body(app, ui, 3);
                }
            },
            app,
        );
        PhotocraftApp::setup_context(&h.ctx, crate::theme::ThemeKind::ALL[0]);
        h.run_steps(3);
        h.get_by_label("Sakura").click();
        h.run_steps(3);
        {
            let doc = &h.state().session.active().expect("doc").doc;
            let cam = camera_overlay::active_camera_for_edit(doc).expect("camera");
            assert!(cam.particles.enabled && cam.particles.kind == ParticleKind::Sakura);
        }
        h.get_by_label("Reset Particles").click();
        h.run_steps(3);
        {
            let doc = &h.state().session.active().expect("doc").doc;
            let cam = camera_overlay::active_camera_for_edit(doc).expect("camera");
            assert!(cam.particles.is_default());
        }

        // particles_z_commit_payload must never emit zMin > zMax.
        let mut snap = test_snapshot(true, false, false);
        snap.particles.z_min = -200.0;
        snap.particles.z_max = 300.0;

        let pushed_min = particles_z_commit_payload(&snap, true, 550.0);
        let z_min_a = pushed_min["zMin"].as_f64().expect("zMin") as f32;
        let z_max_a = pushed_min["zMax"].as_f64().expect("zMax") as f32;
        assert!(z_min_a <= z_max_a);
        assert!((z_min_a - 550.0).abs() < 1e-3 && (z_max_a - 550.0).abs() < 1e-3);

        let pushed_max = particles_z_commit_payload(&snap, false, -450.0);
        let z_min_b = pushed_max["zMin"].as_f64().expect("zMin") as f32;
        let z_max_b = pushed_max["zMax"].as_f64().expect("zMax") as f32;
        assert!(z_min_b <= z_max_b);
        assert!((z_min_b - (-450.0)).abs() < 1e-3 && (z_max_b - (-450.0)).abs() < 1e-3);

        // compute_overhead_range expands to include active eval_particle_layers z_min..z_max.
        snap.effective_particles.enabled = true;
        snap.effective_particles.z_min = -1800.0;
        snap.effective_particles.z_max = 2400.0;
        snap.eval_particle_layers = vec![snap.effective_particles];
        let range = compute_overhead_range(&snap, &MultiplaneUiState::default());
        assert!(range.min_z <= -1800.0, "expected min_z <= -1800, got {}", range.min_z);
        assert!(range.max_z >= 2400.0, "expected max_z >= 2400, got {}", range.max_z);
    }

    #[test]
    fn multi_layer_particles_ui_diamonds_and_overhead_bands_at_220px() {
        use egui_kittest::kittest::Queryable;
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({ "width": 320, "height": 180 })).expect("new doc");
        app.run("timeline.create", json!({ "duration": 24, "fps": 24.0 })).expect("timeline");
        app.run("animation.camera.add", json!({})).expect("camera");
        app.run("animation.camera.setMultiplane", json!({ "enabled": true, "haze": { "enabled": true, "density": 0.4 } })).expect("mp");

        let mut h = egui_kittest::Harness::builder()
            .with_size(vec2(220.0, 760.0))
            .with_step_dt(0.016)
            .build_ui_state(
                |ui, app: &mut PhotocraftApp| {
                    if !ui.ctx().fonts(|f| f.families().contains(&egui::FontFamily::Name("medium".into()))) {
                        return;
                    }
                    multiplane_tab_body(app, ui, 3);
                },
                app,
            );
        PhotocraftApp::setup_context(&h.ctx, crate::theme::ThemeKind::ALL[0]);
        h.run_steps(3);

        h.get_by_label("Add Particle Layer").click();
        h.run_steps(2);
        assert_eq!(
            camera_overlay::active_camera_for_edit(&h.state().session.active().expect("doc").doc).expect("cam").particle_layer_count(),
            2
        );

        h.get_by_label("Blizzard Storm").click();
        h.run_steps(2);
        assert_eq!(
            camera_overlay::active_camera_for_edit(&h.state().session.active().expect("doc").doc).expect("cam").particle_layer_count(),
            3
        );

        h.get_by_label("Key P1 Wind").click();
        h.run_steps(2);
        {
            let cam = camera_overlay::active_camera_for_edit(&h.state().session.active().expect("doc").doc).expect("cam");
            assert!(cam.fx_track(CameraFxChannelId::ParticleWind(ParticleLayerSlot::L1)).is_some());
        }

        // Verify Haze tab diamond keys Haze Density and Overhead Map range expands across all 3 layers.
        let mut app_haze = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app_haze.run("file.new", json!({ "width": 320, "height": 180 })).expect("new doc");
        app_haze.run("timeline.create", json!({ "duration": 24, "fps": 24.0 })).expect("timeline");
        app_haze.run("animation.camera.add", json!({})).expect("camera");
        app_haze.run("animation.camera.setMultiplane", json!({ "enabled": true, "haze": { "enabled": true, "density": 0.4 } })).expect("mp");
        app_haze.run("animation.camera.setParticles", json!({ "preset": "blizzardStorm" })).expect("blizzard storm");
        let mut h2 = egui_kittest::Harness::builder()
            .with_size(vec2(220.0, 560.0))
            .with_step_dt(0.016)
            .build_ui_state(
                |ui, app: &mut PhotocraftApp| {
                    if !ui.ctx().fonts(|f| f.families().contains(&egui::FontFamily::Name("medium".into()))) {
                        return;
                    }
                    multiplane_tab_body(app, ui, 1);
                },
                app_haze,
            );
        PhotocraftApp::setup_context(&h2.ctx, crate::theme::ThemeKind::ALL[0]);
        h2.run_steps(3);
        h2.get_by_label("Key Haze Density").click();
        h2.run_steps(2);
        let snap = build_snapshot(h2.state()).expect("snap");
        assert!(snap.fx_tracks.contains_key(&CameraFxChannelId::HazeDensity));
        let range = compute_overhead_range(&snap, &h2.state().ui.timeline.multiplane_ui);
        assert!(range.min_z <= -550.0 && range.max_z >= 1200.0, "range={range:?}");
    }

    #[test]
    fn overhead_map_staggers_overlapping_z_layers_into_distinct_clickable_pills() {
        let mut snap = test_snapshot(false, false, false);
        snap.visible_layers = (1..=4_u64)
            .map(|id| OverheadLayerEntry {
                id,
                name: format!("Layer {id}"),
                z_depth: 0.0,
                display_z_depth: 0.0,
                maintain_size: false,
                is_active: id == 1,
                locked: false,
                committed_motion: LayerMotion::default(),
                effective_motion: LayerMotion::default(),
            })
            .collect();
        let state = MultiplaneUiState::default();
        let plot = Rect::from_min_max(pos2(0.0, 0.0), pos2(240.0, 240.0));
        let range = compute_overhead_range(&snap, &state);
        let pills = compute_overhead_layer_pills(plot, range, &snap, &state);
        assert_eq!(pills.len(), 4, "expected 4 pills for 4 visible layers");

        for i in 0..pills.len() {
            for j in (i + 1)..pills.len() {
                let a = pills[i].rect;
                let b = pills[j].rect;
                assert!(
                    a.right() <= b.left() || b.right() <= a.left(),
                    "overlapping X intervals between pill {} ({:?}) and pill {} ({:?})",
                    pills[i].layer.id,
                    a,
                    pills[j].layer.id,
                    b
                );
            }
        }

        for pill in &pills {
            let hit = hit_test_overhead_layer(pill.rect.center(), plot, range, &snap, &state)
                .expect("pill center must hit a layer");
            assert_eq!(
                hit.id, pill.layer.id,
                "hit_test_overhead_layer at pill {} center returned layer {}",
                pill.layer.id, hit.id
            );
        }
    }

    #[test]
    fn haze_and_particles_diamonds_stay_within_220px() {
        use egui_kittest::kittest::Queryable;

        let make_app = || {
            let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
            app.run("file.new", json!({ "width": 320, "height": 180 })).expect("new doc");
            app.run("timeline.create", json!({ "duration": 24, "fps": 24.0 })).expect("timeline");
            app.run("animation.camera.add", json!({})).expect("camera");
            app.run(
                "animation.camera.setMultiplane",
                json!({ "enabled": true, "haze": { "enabled": true, "density": 0.4 } }),
            )
            .expect("mp");
            app
        };

        let mut h_haze = egui_kittest::Harness::builder()
            .with_size(vec2(220.0, 760.0))
            .with_step_dt(0.016)
            .build_ui_state(
                |ui, app: &mut PhotocraftApp| {
                    if !ui.ctx().fonts(|f| f.families().contains(&egui::FontFamily::Name("medium".into()))) {
                        return;
                    }
                    multiplane_tab_body(app, ui, 1);
                },
                make_app(),
            );
        PhotocraftApp::setup_context(&h_haze.ctx, crate::theme::ThemeKind::ALL[0]);
        h_haze.run_steps(3);
        for lbl in ["Key Haze Start Z", "Key Haze End Z", "Key Haze Density"] {
            let r = h_haze.get_by_label(lbl).rect();
            assert!(r.right() <= 220.0, "{lbl} diamond clipped past 220px: max_x={}", r.right());
        }

        let mut h_pt = egui_kittest::Harness::builder()
            .with_size(vec2(220.0, 760.0))
            .with_step_dt(0.016)
            .build_ui_state(
                |ui, app: &mut PhotocraftApp| {
                    if !ui.ctx().fonts(|f| f.families().contains(&egui::FontFamily::Name("medium".into()))) {
                        return;
                    }
                    multiplane_tab_body(app, ui, 3);
                },
                make_app(),
            );
        PhotocraftApp::setup_context(&h_pt.ctx, crate::theme::ThemeKind::ALL[0]);
        h_pt.run_steps(3);
        for lbl in [
            "Key P1 Count",
            "Key P1 Opacity",
            "Key P1 Speed",
            "Key P1 Wind",
            "Key P1 Sway",
            "Key P1 Gusts",
            "Key P1 Swirl",
        ] {
            let r = h_pt.get_by_label(lbl).rect();
            assert!(r.right() <= 220.0, "{lbl} diamond clipped past 220px: max_x={}", r.right());
        }
    }

    #[test]
    fn overhead_map_drag_preserves_stationary_lanes_and_strict_interior_hit() {
        let mut snap = test_snapshot(false, false, false);
        snap.visible_layers = (1..=4_u64)
            .map(|id| OverheadLayerEntry {
                id,
                name: format!("Layer {id}"),
                z_depth: 0.0,
                display_z_depth: 0.0,
                maintain_size: false,
                is_active: id == 1,
                locked: false,
                committed_motion: LayerMotion::default(),
                effective_motion: LayerMotion::default(),
            })
            .collect();
        let plot = Rect::from_min_max(pos2(0.0, 0.0), pos2(240.0, 240.0));
        let idle = MultiplaneUiState::default();
        let range = compute_overhead_range(&snap, &idle);
        let pills = compute_overhead_layer_pills(plot, range, &snap, &idle);
        let p2 = pills.iter().find(|p| p.layer.id == 2).expect("pill 2");

        // (a) Clicking 1.0px inside layer 2's left interior edge must hit layer 2, not active layer 1.
        let click_pos = pos2(p2.rect.left() + 1.0, p2.rect.center().y);
        let hit = hit_test_overhead_layer(click_pos, plot, range, &snap, &idle).expect("interior hit");
        assert_eq!(hit.id, 2, "strict interior click on layer 2 was stolen by layer {}", hit.id);

        // (b) Dragging layer 2 leaves stationary layers 1, 3, 4 in strictly ascending X order.
        let dragging = MultiplaneUiState {
            overhead_drag_layer: Some((2, 0.0, -5.0)),
            ..MultiplaneUiState::default()
        };
        let drag_pills = compute_overhead_layer_pills(plot, range, &snap, &dragging);
        let x_of = |id: u64| drag_pills.iter().find(|p| p.layer.id == id).expect("pill").rect.left();
        let x1 = x_of(1);
        let x3 = x_of(3);
        let x4 = x_of(4);
        assert!(
            x1 < x3 && x3 < x4,
            "stationary layers 1, 3, 4 swapped lanes during drag: x1={x1}, x3={x3}, x4={x4}"
        );
    }
}
