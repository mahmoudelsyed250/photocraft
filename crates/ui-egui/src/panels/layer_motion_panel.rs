//! Independent dockable/floating Layer Motion panel (`window.panel.layerMotion`):
//! Inspects and edits per-layer transform keyframes (`Pos X`, `Pos Y`, `Depth Z`, `Scale X/Y`,
//! `Rotate`, `Opacity`), Pivot / Joint, keyed Anim FX scalar channels, live drag previews, and
//! temporary non-destructive Rest Pose painting.

use std::hash::{Hash, Hasher};

use egui::{CornerRadius, RichText, Sense, Stroke, vec2};
use photocraft_doc::camera::{CameraInterp, MAX_DEPTH_Z};
use photocraft_doc::motion::{
    AnimChannelId, LayerMotion, MAX_MOTION_OFFSET_PX, MAX_MOTION_ROTATION_DEG, MAX_MOTION_SCALE, MIN_MOTION_SCALE, ScalarKey, ScalarTrack,
};
use photocraft_doc::puppet::{
    AnimPuppetDensity, AnimPuppetMode, LayerPuppet, MAX_PUPPET_COORD_PX, MAX_PUPPET_DEPTH, MAX_PUPPET_EXPANSION_PX,
    MAX_PUPPET_INFLUENCE_RADIUS_PX, MAX_PUPPET_ROTATION_DEG, PuppetPinId, PuppetPinTrack,
};
use photocraft_doc::{Layer, LayerContent, LayerId};
use photocraft_geom::Rect as DRect;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::theme::Tokens;

const INTERP_CHOICES: [(CameraInterp, &str, &str); 6] = [
    (CameraInterp::Auto, "Auto", "auto"),
    (CameraInterp::Hold, "Hold", "hold"),
    (CameraInterp::Linear, "Linear", "linear"),
    (CameraInterp::EaseIn, "Ease In", "easeIn"),
    (CameraInterp::EaseOut, "Ease Out", "easeOut"),
    (CameraInterp::EaseInOut, "Ease In-Out", "easeInOut"),
];

fn default_true() -> bool {
    true
}

fn canon_bits(v: f32) -> u32 {
    if v.is_nan() || v == 0.0 { 0.0f32.to_bits() } else { v.to_bits() }
}

/// Frame range window displayed by the on-canvas Layer Motion Path overlay.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum MotionPathRange {
    #[default]
    Window30,
    WorkArea,
    AllKeys,
}

/// Captured puppet pin pose snapshot `(pin_id, dx, dy, rotate)` for Copy/Paste Pose.
pub type PuppetPoseClip = Vec<(u32, f32, f32, f32)>;

/// Persistent + transient UI state for the Layer Motion panel.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LayerMotionUiState {
    #[serde(default = "default_true")]
    pub auto_key: bool,
    #[serde(default = "default_true")]
    pub scale_linked: bool,
    #[serde(default)]
    pub show_motion_path: bool,
    #[serde(default)]
    pub motion_path_range: MotionPathRange,
    #[serde(default, skip)]
    pub selected_path_key_frame: Option<u32>,
    #[serde(default, skip)]
    pub rest_pose: bool,
    #[serde(default, skip)]
    pub edit_on_canvas: bool,
    #[serde(default, skip)]
    pub puppet_edit_on_canvas: bool,
    #[serde(default, skip)]
    pub selected_puppet_pin: Option<u32>,
    #[serde(default)]
    pub puppet_auto_chain: bool,
    #[serde(default, skip)]
    pub copied_puppet_pose: Option<Vec<(u32, f32, f32, f32)>>,
}

impl Default for LayerMotionUiState {
    fn default() -> Self {
        Self {
            auto_key: true,
            scale_linked: true,
            show_motion_path: false,
            motion_path_range: MotionPathRange::Window30,
            selected_path_key_frame: None,
            rest_pose: false,
            edit_on_canvas: false,
            puppet_edit_on_canvas: false,
            selected_puppet_pin: None,
            puppet_auto_chain: false,
            copied_puppet_pose: None,
        }
    }
}

/// Live transient Animated Puppet Warp drag/unkeyed preview on a layer without creating Undo spam.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PuppetLivePreview {
    pub doc_id: u64,
    pub layer_id: u64,
    pub frame: usize,
    pub puppet: LayerPuppet,
    pub dragging: bool,
}

impl PuppetLivePreview {
    pub(crate) fn preview_hash(&self, revision: u64) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        revision.hash(&mut h);
        self.doc_id.hash(&mut h);
        self.layer_id.hash(&mut h);
        self.frame.hash(&mut h);
        self.puppet.hash_at(self.frame, &mut h);
        h.finish()
    }
}

/// Pure helper returning a sanitized [`PuppetLivePreview`] with updated `dx`, `dy`, and/or `rotate`
/// key(s) on `pin_id` at `frame` while preserving any existing interpolation/breakdown flags.
#[allow(clippy::too_many_arguments)]
pub(crate) fn preview_puppet_with_pin_keys(
    doc_id: u64,
    layer_id: u64,
    frame: usize,
    base: &LayerPuppet,
    pin_id: PuppetPinId,
    dx: Option<f32>,
    dy: Option<f32>,
    rotate: Option<f32>,
    dragging: bool,
) -> PuppetLivePreview {
    let mut puppet = base.clone();
    let f = frame as u32;
    if let Some(pin) = puppet.pin_mut(pin_id) {
        let apply = |track: &mut ScalarTrack, val: f32, lo: f32, hi: f32| {
            let existing = track.key_at(f).copied();
            let (interp, breakdown) = existing.map_or((CameraInterp::Linear, false), |k| (k.interp, k.breakdown));
            track.set_key(ScalarKey { frame: f, value: val, interp, breakdown }, 0.0, lo, hi);
        };
        if let Some(v) = dx {
            apply(&mut pin.dx, v, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
        }
        if let Some(v) = dy {
            apply(&mut pin.dy, v, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
        }
        if let Some(v) = rotate {
            apply(&mut pin.rotate, v, -MAX_PUPPET_ROTATION_DEG, MAX_PUPPET_ROTATION_DEG);
        }
    }
    puppet.sanitize();
    PuppetLivePreview {
        doc_id,
        layer_id,
        frame,
        puppet,
        dragging,
    }
}

/// Live transient Layer Motion drag/unkeyed preview on a layer without creating Undo spam.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct LayerMotionLivePreview {
    pub doc_id: u64,
    pub layer_id: u64,
    pub frame: usize,
    pub motion: LayerMotion,
    pub dragging: bool,
}

impl LayerMotionLivePreview {
    pub(crate) fn preview_hash(&self, revision: u64) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        revision.hash(&mut h);
        self.doc_id.hash(&mut h);
        self.layer_id.hash(&mut h);
        self.frame.hash(&mut h);
        self.motion.enabled.hash(&mut h);
        match self.motion.pivot {
            Some([px, py]) => {
                true.hash(&mut h);
                canon_bits(px).hash(&mut h);
                canon_bits(py).hash(&mut h);
            }
            None => false.hash(&mut h),
        }
        self.motion.hash_at(self.frame, 0.0, &mut h);
        h.finish()
    }
}

/// Computes the paired scale axis when aspect-ratio linking is enabled, preserving the drag-start
/// ratio and clamping cleanly to `MIN_MOTION_SCALE..=MAX_MOTION_SCALE`.
pub(crate) fn compute_linked_scale(base_edited: f32, new_edited: f32, base_other: f32) -> f32 {
    let clamped_new = if new_edited.is_finite() {
        new_edited.clamp(MIN_MOTION_SCALE, MAX_MOTION_SCALE)
    } else {
        1.0
    };
    let safe_other = if base_other.is_finite() {
        base_other.clamp(MIN_MOTION_SCALE, MAX_MOTION_SCALE)
    } else {
        1.0
    };
    if !base_edited.is_finite() || base_edited.abs() <= 1e-4 {
        return clamped_new;
    }
    let scaled = safe_other * (clamped_new / base_edited);
    if scaled.is_finite() {
        scaled.clamp(MIN_MOTION_SCALE, MAX_MOTION_SCALE)
    } else {
        safe_other
    }
}

#[derive(Clone, Debug)]
struct ActiveLayerMotionSnap {
    id: LayerId,
    name: String,
    locked: bool,
    is_surface_backed: bool,
    is_raster: bool,
    z_depth: f32,
    rest_bounds: DRect,
    canvas_bounds: DRect,
    default_pivot: [f64; 2],
    has_motion: bool,
    committed: LayerMotion,
    effective: LayerMotion,
    has_active_self: bool,
    has_ancestor_motion: bool,
    has_active_warp_fx: bool,
    has_puppet: bool,
    has_active_puppet: bool,
    committed_puppet: Option<LayerPuppet>,
    effective_puppet: Option<LayerPuppet>,
    empty_video_frame: bool,
    holdable_prev_tail: Option<usize>,
    video_frame_at: usize,
}

impl ActiveLayerMotionSnap {
    fn can_rest_pose(&self) -> bool {
        self.has_active_self || self.has_ancestor_motion || self.has_active_warp_fx || self.has_active_puppet
    }
}

struct LayerMotionSnapshot {
    doc_id: u64,
    frame: usize,
    has_timeline: bool,
    camera_view_active: bool,
    default_tangent: CameraInterp,
    active_layer: Option<ActiveLayerMotionSnap>,
}

#[derive(Default)]
struct LayerMotionCollect {
    set_auto_key: Option<bool>,
    set_scale_linked: Option<bool>,
    set_show_motion_path: Option<bool>,
    set_motion_path_range: Option<MotionPathRange>,
    set_rest_pose: Option<bool>,
    set_edit_on_canvas: Option<bool>,
    set_live_preview: Option<Option<LayerMotionLivePreview>>,
    set_puppet_edit_on_canvas: Option<bool>,
    set_selected_puppet_pin: Option<Option<u32>>,
    set_puppet_live_preview: Option<Option<PuppetLivePreview>>,
    set_puppet_auto_chain: Option<bool>,
    set_copied_puppet_pose: Option<Option<PuppetPoseClip>>,
    open_graph: Option<(LayerId, Option<AnimChannelId>)>,
    key_all_requested: bool,
    committed_transform_values: Vec<(AnimChannelId, f32)>,
    commands: Vec<(&'static str, Value)>,
}

fn detect_empty_video_frame(layer: &Layer, frame: usize) -> (bool, Option<usize>, usize) {
    let Some(v) = &layer.video else {
        return (false, None, frame);
    };
    if v.is_empty() {
        return (false, None, frame);
    }
    let at = frame.min(v.len().saturating_sub(1));
    let cur_cid = v.effective_cel_at(at).unwrap_or(photocraft_doc::VideoData::EMPTY);
    if crate::panels::timeline_ui::is_drawn_cel(Some(v), cur_cid) {
        return (false, None, at);
    }
    let holdable_prev_tail = if at > 0 {
        (0..at).rev().find(|&prev| {
            v.cel_at(prev)
                .is_some_and(|cid| crate::panels::timeline_ui::is_drawn_cel(Some(v), cid))
                && ((prev + 1)..=at).all(|f| v.cel_at(f) == Some(photocraft_doc::VideoData::EMPTY))
        })
    } else {
        None
    };
    (true, holdable_prev_tail, at)
}

fn ancestor_has_active_motion(doc: &photocraft_doc::Document, layer_id: LayerId) -> bool {
    let Some(path) = doc.path_of(layer_id) else {
        return false;
    };
    for len in 1..path.len() {
        if let Some(prefix) = path.get(..len)
            && doc.layer_at(prefix).is_some_and(Layer::has_active_anim_motion)
        {
            return true;
        }
    }
    false
}

fn build_snapshot(app: &PhotocraftApp) -> Option<LayerMotionSnapshot> {
    let st = app.session.active()?;
    let doc = &st.doc;
    let has_timeline = doc.timeline.is_some();
    let frame = doc.timeline.as_ref().map_or(0, |t| t.current);
    let canvas_bounds = doc.bounds();
    let active_layer = st.active_layer.and_then(|id| {
        let layer = doc.layer(id)?;
        let locks = doc.effective_locks(id);
        let locked = locks.all || locks.pixels;
        let is_surface_backed = layer.surface().is_some();
        let is_raster = matches!(layer.content, LayerContent::Raster(_));
        let has_motion = layer.anim_motion.is_some();
        let committed = layer.anim_motion.as_deref().cloned().unwrap_or_default();
        let preview = app
            .ui
            .timeline
            .layer_motion_live_preview
            .as_ref()
            .filter(|p| p.doc_id == doc.id.0 && p.layer_id == id.0 && p.frame == frame);
        let effective = preview.map_or_else(|| committed.clone(), |p| p.motion.clone());
        let committed_puppet = layer.anim_puppet.as_deref().filter(|p| !p.is_empty()).cloned();
        let has_puppet = committed_puppet.is_some();
        let has_active_puppet = layer.has_active_anim_puppet();
        let puppet_preview = app
            .ui
            .timeline
            .puppet_live_preview
            .as_ref()
            .filter(|p| p.doc_id == doc.id.0 && p.layer_id == id.0 && p.frame == frame);
        let effective_puppet = puppet_preview.map(|p| p.puppet.clone()).or_else(|| committed_puppet.clone());
        let rest_bounds = photocraft_compose::layer_bounds(layer, canvas_bounds);
        let default_pivot = photocraft_compose::default_layer_pivot(layer, canvas_bounds);
        let has_active_self = layer.has_active_anim_motion();
        let has_ancestor_motion = ancestor_has_active_motion(doc, id);
        let has_active_warp_fx = crate::canvas::display::layer_has_active_warp_fx(layer);
        let (empty_video_frame, holdable_prev_tail, video_frame_at) = detect_empty_video_frame(layer, frame);
        Some(ActiveLayerMotionSnap {
            id,
            name: layer.name.clone(),
            locked,
            is_surface_backed,
            is_raster,
            z_depth: layer.z_depth,
            rest_bounds,
            canvas_bounds,
            default_pivot,
            has_motion,
            committed,
            effective,
            has_active_self,
            has_ancestor_motion,
            has_active_warp_fx,
            has_puppet,
            has_active_puppet,
            committed_puppet,
            effective_puppet,
            empty_video_frame,
            holdable_prev_tail,
            video_frame_at,
        })
    });
    Some(LayerMotionSnapshot {
        doc_id: doc.id.0,
        frame,
        has_timeline,
        camera_view_active: app.ui.timeline.camera_view_active,
        default_tangent: app.ui.timeline.camera_graph.default_tangent,
        active_layer,
    })
}

pub(crate) fn sanitize_ascii_truncated(raw: &str, max_chars: usize) -> String {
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
        return "Layer".to_owned();
    }
    if trimmed.len() <= max_chars || max_chars <= 2 {
        return trimmed.to_owned();
    }
    let mut cut = trimmed.chars().take(max_chars - 2).collect::<String>();
    cut.push_str("..");
    cut
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ChannelKeyState {
    Static,
    InBetween,
    Keyed,
}

pub(crate) fn channel_key_state(motion: &LayerMotion, ch: AnimChannelId, frame: u32) -> ChannelKeyState {
    match motion.track(ch) {
        Some(track) if track.key_at(frame).is_some() => ChannelKeyState::Keyed,
        Some(track) if !track.is_empty() => ChannelKeyState::InBetween,
        _ => ChannelKeyState::Static,
    }
}

pub(crate) fn channel_field_style(t: &Tokens, state: ChannelKeyState) -> (egui::Color32, Stroke) {
    match state {
        ChannelKeyState::Keyed => (t.field, Stroke::new(1.0, t.warning)),
        ChannelKeyState::InBetween => (t.accent_soft, Stroke::new(1.0, t.accent_border)),
        ChannelKeyState::Static => (t.field, Stroke::new(1.0, t.field_border)),
    }
}

#[derive(Clone, Copy)]
struct DragF32Draft {
    baseline: f32,
    other_baseline: f32,
    value: f32,
}

struct DragF32Result {
    value: f32,
    baseline: f32,
    other_baseline: f32,
    dragging: bool,
    cancelled: bool,
    committed: Option<f32>,
    response: egui::Response,
}

struct DragFieldSpec<'a> {
    id: egui::Id,
    stored: f32,
    other_stored: f32,
    speed: f32,
    range: std::ops::RangeInclusive<f32>,
    decimals: usize,
    suffix: &'a str,
    width: f32,
    state: ChannelKeyState,
    enabled: bool,
}

fn drag_f32_control(ui: &mut egui::Ui, t: &Tokens, spec: DragFieldSpec<'_>) -> DragF32Result {
    let existing = ui.ctx().data(|d| d.get_temp::<DragF32Draft>(spec.id));
    let baseline = existing.map_or(spec.stored, |draft| draft.baseline);
    let other_baseline = existing.map_or(spec.other_stored, |draft| draft.other_baseline);
    let mut val = existing.map_or(spec.stored, |draft| draft.value);

    let (fill, stroke) = channel_field_style(t, spec.state);
    let resp = ui
        .add_enabled_ui(spec.enabled, |ui| {
            ui.scope(|ui| {
                let w = &mut ui.visuals_mut().widgets;
                w.inactive.bg_fill = fill;
                w.inactive.weak_bg_fill = fill;
                w.inactive.bg_stroke = stroke;
                w.hovered.bg_fill = fill;
                w.hovered.weak_bg_fill = fill;
                w.hovered.bg_stroke = stroke;
                w.active.bg_stroke = stroke;
                ui.add_sized(
                    vec2(spec.width, 20.0),
                    egui::DragValue::new(&mut val)
                        .speed(spec.speed)
                        .range(spec.range)
                        .fixed_decimals(spec.decimals)
                        .suffix(spec.suffix),
                )
            })
            .inner
        })
        .inner;

    let esc = ui.ctx().input(|i| i.key_pressed(egui::Key::Escape));
    if resp.dragged() {
        if esc {
            ui.ctx().data_mut(|d| d.remove::<DragF32Draft>(spec.id));
            return DragF32Result {
                value: baseline,
                baseline,
                other_baseline,
                dragging: false,
                cancelled: true,
                committed: None,
                response: resp,
            };
        }
        ui.ctx().data_mut(|d| d.insert_temp(spec.id, DragF32Draft { baseline, other_baseline, value: val }));
        return DragF32Result {
            value: val,
            baseline,
            other_baseline,
            dragging: true,
            cancelled: false,
            committed: None,
            response: resp,
        };
    }
    if resp.drag_stopped() || resp.lost_focus() {
        ui.ctx().data_mut(|d| d.remove::<DragF32Draft>(spec.id));
        let committed = (!esc && (val - baseline).abs() > 1e-4).then_some(val);
        return DragF32Result {
            value: if esc { baseline } else { val },
            baseline,
            other_baseline,
            dragging: false,
            cancelled: esc,
            committed,
            response: resp,
        };
    }
    if esc && resp.has_focus() {
        ui.ctx().data_mut(|d| d.remove::<DragF32Draft>(spec.id));
        return DragF32Result {
            value: baseline,
            baseline,
            other_baseline,
            dragging: false,
            cancelled: true,
            committed: None,
            response: resp,
        };
    }
    if resp.changed() {
        ui.ctx().data_mut(|d| d.insert_temp(spec.id, DragF32Draft { baseline, other_baseline, value: val }));
        return DragF32Result {
            value: val,
            baseline,
            other_baseline,
            dragging: false,
            cancelled: false,
            committed: None,
            response: resp,
        };
    }
    if !resp.has_focus() {
        ui.ctx().data_mut(|d| d.remove::<DragF32Draft>(spec.id));
    }
    DragF32Result {
        value: val,
        baseline,
        other_baseline,
        dragging: false,
        cancelled: false,
        committed: None,
        response: resp,
    }
}

#[allow(clippy::too_many_arguments)]
fn compact_pill_button_sized(
    ui: &mut egui::Ui,
    t: &Tokens,
    text: &str,
    active: bool,
    warn: bool,
    enabled: bool,
    tip: &str,
    min_size: egui::Vec2,
) -> egui::Response {
    let (fill, stroke, fg) = if !enabled {
        (t.field, Stroke::new(1.0, t.field_border), t.text_faint)
    } else if active && warn {
        (t.accent_soft, Stroke::new(1.0, t.warning), t.warning)
    } else if active {
        (t.accent_soft, Stroke::new(1.0, t.accent_border), t.accent_text)
    } else {
        (t.field, Stroke::new(1.0, t.field_border), t.text)
    };
    ui.add_enabled_ui(enabled, |ui| {
        ui.spacing_mut().button_padding = vec2(6.0, 2.0);
        ui.add(
            egui::Button::new(RichText::new(text).size(10.5).color(fg))
                .wrap_mode(egui::TextWrapMode::Extend)
                .fill(fill)
                .stroke(stroke)
                .corner_radius(CornerRadius::from(t.radius_sm))
                .min_size(min_size),
        )
    })
    .inner
    .on_hover_text(tip)
}

fn compact_pill_button(
    ui: &mut egui::Ui,
    t: &Tokens,
    text: &str,
    active: bool,
    warn: bool,
    enabled: bool,
    tip: &str,
) -> egui::Response {
    compact_pill_button_sized(ui, t, text, active, warn, enabled, tip, vec2(0.0, 20.0))
}

fn compact_icon_pill_button(
    ui: &mut egui::Ui,
    t: &Tokens,
    icon: &str,
    text: &str,
    active: bool,
    enabled: bool,
    tip: &str,
) -> egui::Response {
    let (base_fill, stroke, fg) = if !enabled {
        (t.field, Stroke::new(1.0, t.field_border), t.text_faint)
    } else if active {
        (t.accent_soft, Stroke::new(1.0, t.accent_border), t.accent_text)
    } else {
        (t.field, Stroke::new(1.0, t.field_border), t.text)
    };
    let galley = ui.painter().layout_no_wrap(text.to_owned(), egui::FontId::proportional(10.5), fg);
    let w = (5.0 + 12.0 + 4.0 + galley.size().x + 6.0).ceil();
    let (rect, resp) = ui.allocate_exact_size(vec2(w, 20.0), if enabled { Sense::click() } else { Sense::hover() });
    let fill = if enabled && resp.hovered() && !active { t.hover } else { base_fill };
    ui.painter().rect_filled(rect, CornerRadius::from(t.radius_sm), fill);
    ui.painter().rect_stroke(rect, CornerRadius::from(t.radius_sm), stroke, egui::StrokeKind::Inside);
    let icon_rect = egui::Rect::from_min_size(egui::pos2(rect.left() + 5.0, rect.center().y - 6.0), vec2(12.0, 12.0));
    crate::icons::paint(ui, icon_rect, icon, 11.5, fg);
    ui.painter().galley(egui::pos2(icon_rect.right() + 4.0, rect.center().y - galley.size().y * 0.5), galley, fg);
    let label_owned = text.to_owned();
    resp.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Button, enabled, label_owned.clone()));
    resp.on_hover_text(tip)
}

fn render_header_bar(ui: &mut egui::Ui, t: &Tokens, layer: &ActiveLayerMotionSnap, out: &mut LayerMotionCollect) {
    let avail = ui.available_width();
    let lock_w = if layer.locked { 18.0 } else { 0.0 };
    let status_w = if layer.has_motion { 68.0 } else { 76.0 };
    let trash_w = 24.0;
    let name_w = (avail - lock_w - status_w - trash_w - 4.0).max(40.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        let name = sanitize_ascii_truncated(&layer.name, 18);
        ui.add_sized(
            vec2(name_w, 18.0),
            egui::Label::new(RichText::new(name).size(11.5).strong().color(t.text)).truncate(),
        )
        .on_hover_text(&layer.name);
        if layer.locked {
            let (rect, resp) = ui.allocate_exact_size(vec2(14.0, 14.0), Sense::hover());
            crate::icons::paint(ui, rect, "lock", 12.0, t.warning);
            let _ = resp.on_hover_text(tl!("Layer pixels are locked"));
        }
        if layer.has_motion {
            let mut enabled = layer.committed.enabled;
            if ui
                .add_enabled_ui(!layer.locked, |ui| crate::widgets::checkbox(ui, &mut enabled, tl!("Enabled")))
                .inner
                .changed()
            {
                out.set_live_preview = Some(None);
                out.commands.push((
                    "animation.motion.setEnabled",
                    json!({ "layer": layer.id.0, "enabled": enabled }),
                ));
            }
        } else {
            ui.label(RichText::new(tl!("(No keys yet)")).size(10.5).color(t.text_dim));
        }
        let can_clear = layer.has_motion && !layer.locked;
        let clear_resp = ui
            .add_enabled_ui(can_clear, |ui| {
                crate::icons::button_with_icon_size(ui, "trash", 20.0, 12.0, false, tl!("Clear Layer Motion"))
            })
            .inner
            .on_hover_text(tl!("Clear all Layer Motion keys and pivot"));
        if clear_resp.clicked() {
            out.set_live_preview = Some(None);
            out.commands.push((
                "animation.motion.clearTrack",
                json!({ "layer": layer.id.0, "scope": "all" }),
            ));
        }
    });
}

fn key_all_payload(layer: &ActiveLayerMotionSnap, frame: usize) -> Value {
    let pose = layer.effective.eval_transform_at(frame, layer.z_depth);
    let depth_z = pose.depth_z.unwrap_or(layer.z_depth);
    json!({
        "layer": layer.id.0,
        "frame": frame as u32,
        "channels": {
            "posX": pose.pos_x,
            "posY": pose.pos_y,
            "depthZ": depth_z,
            "scaleX": pose.scale_x,
            "scaleY": pose.scale_y,
            "rotation": pose.rotation,
            "opacity": pose.opacity,
        }
    })
}

struct KeyStepperState {
    prev_key: Option<u32>,
    next_key: Option<u32>,
    has_cur_key: bool,
    edit_enabled: bool,
    rest_enabled: bool,
}

fn render_key_stepper_nav(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &LayerMotionSnapshot,
    ks: &KeyStepperState,
    btn_size: f32,
    out: &mut LayerMotionCollect,
) {
    let prev_btn = ui
        .add_enabled_ui(snap.has_timeline && ks.prev_key.is_some(), |ui| {
            crate::icons::button_with_icon_size(ui, "chevron-left", btn_size, 12.0, false, tl!("Previous Motion Key"))
        })
        .inner
        .on_hover_text(tl!("Previous motion keyframe"));
    if prev_btn.clicked()
        && let Some(pf) = ks.prev_key
    {
        out.set_live_preview = Some(None);
        out.commands.push(("timeline.setFrame", json!({ "frame": pf })));
    }

    let badge_fill = if ks.has_cur_key { t.accent_soft } else { t.field };
    let badge_stroke = Stroke::new(1.0, if ks.has_cur_key { t.accent_border } else { t.field_border });
    egui::Frame::NONE
        .fill(badge_fill)
        .stroke(badge_stroke)
        .corner_radius(CornerRadius::from(t.radius_sm))
        .inner_margin(egui::Margin::symmetric(5, 2))
        .show(ui, |ui| {
            ui.label(RichText::new(format!("F{}", snap.frame + 1)).size(10.5).monospace().color(t.text));
        });

    let next_btn = ui
        .add_enabled_ui(snap.has_timeline && ks.next_key.is_some(), |ui| {
            crate::icons::button_with_icon_size(ui, "chevron-right", btn_size, 12.0, false, tl!("Next Motion Key"))
        })
        .inner
        .on_hover_text(tl!("Next motion keyframe"));
    if next_btn.clicked()
        && let Some(nf) = ks.next_key
    {
        out.set_live_preview = Some(None);
        out.commands.push(("timeline.setFrame", json!({ "frame": nf })));
    }
}

fn render_stepper_auto_key(
    ui: &mut egui::Ui,
    t: &Tokens,
    state: &LayerMotionUiState,
    min_size: egui::Vec2,
    out: &mut LayerMotionCollect,
) {
    if compact_pill_button_sized(
        ui,
        t,
        tl!("Auto-Key"),
        state.auto_key,
        false,
        true,
        tl!("Automatically create/update keyframes when editing values"),
        min_size,
    )
    .clicked()
    {
        out.set_auto_key = Some(!state.auto_key);
    }
}

fn render_stepper_edit_canvas(
    ui: &mut egui::Ui,
    t: &Tokens,
    state: &LayerMotionUiState,
    enabled: bool,
    min_size: egui::Vec2,
    out: &mut LayerMotionCollect,
) {
    if compact_pill_button_sized(
        ui,
        t,
        tl!("Edit on Canvas"),
        state.edit_on_canvas,
        false,
        enabled,
        tl!("Manipulate layer transform and pivot directly on the canvas (Esc to exit)"),
        min_size,
    )
    .clicked()
    {
        out.set_edit_on_canvas = Some(!state.edit_on_canvas);
    }
}

fn render_stepper_rest_pose(
    ui: &mut egui::Ui,
    t: &Tokens,
    state: &LayerMotionUiState,
    enabled: bool,
    min_size: egui::Vec2,
    out: &mut LayerMotionCollect,
) {
    if compact_pill_button_sized(
        ui,
        t,
        tl!("Rest Pose"),
        state.rest_pose,
        true,
        enabled,
        tl!("Temporarily view and paint the active layer in flat Rest Pose (Esc to exit)"),
        min_size,
    )
    .clicked()
    {
        out.set_rest_pose = Some(!state.rest_pose);
    }
}

fn render_stepper_key_all_and_graph(ui: &mut egui::Ui, t: &Tokens, layer: &ActiveLayerMotionSnap, out: &mut LayerMotionCollect) {
    if compact_pill_button(
        ui,
        t,
        tl!("Key All"),
        false,
        false,
        !layer.locked,
        tl!("Key all 7 transform channels at the current frame"),
    )
    .clicked()
    {
        out.key_all_requested = true;
    }

    let graph_btn = crate::icons::button_with_icon_size(ui, "spline", 20.0, 12.0, false, tl!("Graph"))
        .on_hover_text(tl!("Open Graph Editor (Camera & Graph)"));
    if graph_btn.clicked() {
        out.open_graph = Some((layer.id, None));
    }
}

fn render_key_stepper_bar(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &LayerMotionSnapshot,
    layer: &ActiveLayerMotionSnap,
    state: &LayerMotionUiState,
    out: &mut LayerMotionCollect,
) {
    let cur = snap.frame as u32;
    let keys = layer.committed.all_key_frames();
    let ks = KeyStepperState {
        prev_key: keys.iter().copied().rfind(|&f| f < cur),
        next_key: keys.iter().copied().find(|&f| f > cur),
        has_cur_key: keys.binary_search(&cur).is_ok(),
        edit_enabled: !layer.locked && !(layer.has_motion && !layer.committed.enabled) && !snap.camera_view_active,
        rest_enabled: layer.can_rest_pose() || state.rest_pose,
    };

    let avail = ui.available_width();
    let natural = vec2(0.0, 20.0);
    if avail >= 430.0 {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            render_key_stepper_nav(ui, t, snap, &ks, 20.0, out);
            render_stepper_auto_key(ui, t, state, natural, out);
            render_stepper_edit_canvas(ui, t, state, ks.edit_enabled, natural, out);
            render_stepper_rest_pose(ui, t, state, ks.rest_enabled, natural, out);
            render_stepper_key_all_and_graph(ui, t, layer, out);
        });
    } else if avail >= 275.0 {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            render_key_stepper_nav(ui, t, snap, &ks, 18.0, out);
            render_stepper_auto_key(ui, t, state, natural, out);
            render_stepper_key_all_and_graph(ui, t, layer, out);
        });
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            let half = vec2(((avail - 4.0) * 0.5).max(76.0), 20.0);
            render_stepper_edit_canvas(ui, t, state, ks.edit_enabled, half, out);
            render_stepper_rest_pose(ui, t, state, ks.rest_enabled, half, out);
        });
    } else {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            render_key_stepper_nav(ui, t, snap, &ks, 18.0, out);
            render_stepper_key_all_and_graph(ui, t, layer, out);
        });
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            let half = vec2(((avail - 3.0) * 0.5).max(72.0), 20.0);
            render_stepper_auto_key(ui, t, state, half, out);
            render_stepper_rest_pose(ui, t, state, ks.rest_enabled, half, out);
        });
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            render_stepper_edit_canvas(ui, t, state, ks.edit_enabled, vec2(avail.max(120.0), 20.0), out);
        });
    }
}

fn render_auto_orient_offset_field(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &LayerMotionSnapshot,
    layer: &ActiveLayerMotionSnap,
    out: &mut LayerMotionCollect,
) {
    ui.label(RichText::new(tl!("Offset")).size(10.5).color(t.text_dim));
    let id = egui::Id::unique(("layer-motion-auto-orient-offset", snap.doc_id, layer.id.0));
    let res = drag_f32_control(
        ui,
        t,
        DragFieldSpec {
            id,
            stored: layer.effective.auto_orient_offset_deg,
            other_stored: 0.0,
            speed: 0.5,
            range: -360.0..=360.0,
            decimals: 1,
            suffix: "°",
            width: 62.0,
            state: ChannelKeyState::Static,
            enabled: !layer.locked,
        },
    );
    if res.dragging {
        let mut next = layer.effective.clone();
        next.auto_orient_offset_deg = res.value.clamp(-360.0, 360.0);
        next.sanitize();
        out.set_live_preview = Some(Some(LayerMotionLivePreview {
            doc_id: snap.doc_id,
            layer_id: layer.id.0,
            frame: snap.frame,
            motion: next,
            dragging: true,
        }));
    } else if res.cancelled {
        out.set_live_preview = Some(None);
    } else if let Some(v) = res.committed {
        let clamped = v.clamp(-360.0, 360.0);
        out.set_live_preview = Some(None);
        out.commands.push((
            "animation.motion.setAutoOrient",
            json!({ "layer": layer.id.0, "offsetDeg": clamped }),
        ));
    }
}

fn render_motion_path_and_orient_bar(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &LayerMotionSnapshot,
    layer: &ActiveLayerMotionSnap,
    state: &LayerMotionUiState,
    out: &mut LayerMotionCollect,
) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(3.0, 3.0);
        let path_enabled = !state.rest_pose;
        if compact_icon_pill_button(
            ui,
            t,
            "spline",
            tl!("Show Path"),
            state.show_motion_path,
            path_enabled,
            tl!("Show and edit spatial motion path on canvas"),
        )
        .clicked()
        {
            out.set_show_motion_path = Some(!state.show_motion_path);
        }
        if state.show_motion_path {
            for (range, lbl, tip) in [
                (MotionPathRange::Window30, "±30f", tl!("Show +/-30 frames around playhead")),
                (MotionPathRange::WorkArea, "Work", tl!("Show path within timeline Work Area")),
                (MotionPathRange::AllKeys, "All", tl!("Show full path across all position keyframes")),
            ] {
                if compact_pill_button(ui, t, tl!(lbl), state.motion_path_range == range, false, true, tip).clicked()
                    && state.motion_path_range != range
                {
                    out.set_motion_path_range = Some(range);
                }
            }
        }
        let auto_orient = layer.effective.auto_orient;
        if compact_icon_pill_button(
            ui,
            t,
            "compass",
            tl!("Auto-Orient"),
            auto_orient,
            !layer.locked,
            tl!("Automatically orient layer rotation along its motion path tangent"),
        )
        .clicked()
        {
            out.set_live_preview = Some(None);
            out.commands.push((
                "animation.motion.setAutoOrient",
                json!({ "layer": layer.id.0, "enabled": !auto_orient }),
            ));
        }
        if auto_orient {
            render_auto_orient_offset_field(ui, t, snap, layer, out);
        }
    });
}

pub(crate) fn preview_motion_with_channels(
    doc_id: u64,
    layer_id: u64,
    frame: usize,
    base: &LayerMotion,
    entries: &[(AnimChannelId, f32)],
    dragging: bool,
) -> LayerMotionLivePreview {
    let mut motion = base.clone();
    let f = frame as u32;
    for &(ch, value) in entries {
        let existing = motion.track(ch).and_then(|tr| tr.key_at(f)).copied();
        let (interp, breakdown) = existing.map_or((CameraInterp::Linear, false), |k| (k.interp, k.breakdown));
        motion.set_key(ch, ScalarKey { frame: f, value, interp, breakdown });
    }
    motion.sanitize();
    LayerMotionLivePreview {
        doc_id,
        layer_id,
        frame,
        motion,
        dragging,
    }
}

fn preview_with_channel(
    snap: &LayerMotionSnapshot,
    layer: &ActiveLayerMotionSnap,
    entries: &[(AnimChannelId, f32)],
    dragging: bool,
) -> LayerMotionLivePreview {
    preview_motion_with_channels(snap.doc_id, layer.id.0, snap.frame, &layer.effective, entries, dragging)
}

pub(crate) struct MayaChannelMenuCtx<'a> {
    pub doc_id: u64,
    pub layer_id: LayerId,
    pub frame: usize,
    pub has_timeline: bool,
    pub locked: bool,
    pub auto_key: bool,
    pub default_tangent: CameraInterp,
    pub committed: &'a LayerMotion,
    pub effective: &'a LayerMotion,
    pub ch: AnimChannelId,
    pub current_raw: f32,
    pub reset_raw: f32,
}

#[derive(Default)]
pub(crate) struct MayaChannelMenuOut {
    pub set_live_preview: Option<Option<LayerMotionLivePreview>>,
    pub open_graph: bool,
    pub reset_static: bool,
    pub commands: Vec<(&'static str, Value)>,
}

fn maya_menu_key_items(
    ui: &mut egui::Ui,
    ctx: &MayaChannelMenuCtx<'_>,
    existing_key: Option<ScalarKey>,
    out: &mut MayaChannelMenuOut,
) {
    let frame = ctx.frame as u32;
    let ch = ctx.ch;
    let can_edit = !ctx.locked;
    if ui.add_enabled(can_edit, egui::Button::new(tl!("Set Key"))).clicked() {
        out.set_live_preview = Some(None);
        let mut m = serde_json::Map::new();
        m.insert("layer".into(), json!(ctx.layer_id.0));
        m.insert("frame".into(), json!(frame));
        m.insert("channel".into(), json!(ch.id()));
        m.insert("value".into(), json!(ctx.current_raw));
        if existing_key.is_none() {
            m.insert(
                "interp".into(),
                crate::panels::timeline_layer_graph::motion_interp_json_val(ctx.default_tangent),
            );
        }
        out.commands.push(("animation.motion.setKey", Value::Object(m)));
        ui.close();
    }
    let Some(key) = existing_key else {
        return;
    };
    if ui.add_enabled(can_edit, egui::Button::new(tl!("Delete Key"))).clicked() {
        out.set_live_preview = Some(None);
        out.commands.push((
            "animation.motion.deleteKey",
            json!({ "layer": ctx.layer_id.0, "frame": frame, "channel": ch.id() }),
        ));
        ui.close();
    }
    ui.add_enabled_ui(can_edit, |ui| {
        ui.menu_button(tl!("Interpolation"), |ui| {
            for &(mode, label, mode_id) in &INTERP_CHOICES {
                if ui.selectable_label(key.interp == mode, tl!(label)).clicked() {
                    out.set_live_preview = Some(None);
                    out.commands.push((
                        "animation.motion.setInterp",
                        json!({ "layer": ctx.layer_id.0, "frame": frame, "channel": ch.id(), "interp": mode_id }),
                    ));
                    ui.close();
                }
            }
        });
    });
    let bd_label = if key.breakdown { tl!("Unmark Breakdown") } else { tl!("Toggle Breakdown") };
    if ui.add_enabled(can_edit, egui::Button::new(bd_label)).clicked() {
        out.set_live_preview = Some(None);
        out.commands.push((
            "animation.motion.setInterp",
            json!({ "layer": ctx.layer_id.0, "frame": frame, "channel": ch.id(), "breakdown": !key.breakdown }),
        ));
        ui.close();
    }
}

fn maya_menu_nav_and_track_items(
    ui: &mut egui::Ui,
    ctx: &MayaChannelMenuCtx<'_>,
    has_keys: bool,
    prev_f: Option<u32>,
    next_f: Option<u32>,
    out: &mut MayaChannelMenuOut,
) {
    let can_edit = !ctx.locked;
    if ctx.has_timeline && (prev_f.is_some() || next_f.is_some()) {
        ui.separator();
        if let Some(pf) = prev_f
            && ui.button(tl!("Prev Key")).clicked()
        {
            out.set_live_preview = Some(None);
            out.commands.push(("timeline.setFrame", json!({ "frame": pf })));
            ui.close();
        }
        if let Some(nf) = next_f
            && ui.button(tl!("Next Key")).clicked()
        {
            out.set_live_preview = Some(None);
            out.commands.push(("timeline.setFrame", json!({ "frame": nf })));
            ui.close();
        }
    }
    if has_keys {
        ui.separator();
        if ui.add_enabled(can_edit, egui::Button::new(tl!("Clear Channel"))).clicked() {
            out.set_live_preview = Some(None);
            out.commands.push((
                "animation.motion.clearTrack",
                json!({ "layer": ctx.layer_id.0, "channel": ctx.ch.id() }),
            ));
            ui.close();
        }
        if ui.button(tl!("Open in Graph Editor")).clicked() {
            out.open_graph = true;
            ui.close();
        }
    }
}

fn maya_menu_reset_item(
    ui: &mut egui::Ui,
    ctx: &MayaChannelMenuCtx<'_>,
    key_state: ChannelKeyState,
    existing_key: Option<ScalarKey>,
    out: &mut MayaChannelMenuOut,
) {
    ui.separator();
    if ui.add_enabled(!ctx.locked, egui::Button::new(tl!("Reset Value"))).clicked() {
        if key_state == ChannelKeyState::Static {
            out.reset_static = true;
        } else if ctx.auto_key || existing_key.is_some() {
            out.set_live_preview = Some(None);
            let mut m = serde_json::Map::new();
            m.insert("layer".into(), json!(ctx.layer_id.0));
            m.insert("frame".into(), json!(ctx.frame as u32));
            m.insert("channel".into(), json!(ctx.ch.id()));
            m.insert("value".into(), json!(ctx.reset_raw));
            if existing_key.is_none() {
                m.insert(
                    "interp".into(),
                    crate::panels::timeline_layer_graph::motion_interp_json_val(ctx.default_tangent),
                );
            }
            out.commands.push(("animation.motion.setKey", Value::Object(m)));
        } else {
            out.set_live_preview = Some(Some(preview_motion_with_channels(
                ctx.doc_id,
                ctx.layer_id.0,
                ctx.frame,
                ctx.effective,
                &[(ctx.ch, ctx.reset_raw)],
                false,
            )));
        }
        ui.close();
    }
}

pub(crate) fn show_maya_channel_context_menu(
    resp: &egui::Response,
    ctx: &MayaChannelMenuCtx<'_>,
    out: &mut MayaChannelMenuOut,
) {
    let frame = ctx.frame as u32;
    let track = ctx.committed.track(ctx.ch);
    let existing_key = track.and_then(|tr| tr.key_at(frame)).copied();
    let has_keys = track.is_some_and(|tr| !tr.is_empty());
    let key_state = channel_key_state(ctx.committed, ctx.ch, frame);
    let prev_f = track.and_then(|tr| tr.prev_key_frame(frame));
    let next_f = track.and_then(|tr| tr.next_key_frame(frame));

    resp.context_menu(|ui| {
        maya_menu_key_items(ui, ctx, existing_key, out);
        maya_menu_nav_and_track_items(ui, ctx, has_keys, prev_f, next_f, out);
        maya_menu_reset_item(ui, ctx, key_state, existing_key, out);
    });
}

struct ChannelMenuSpec {
    ch: AnimChannelId,
    current_raw: f32,
    reset_raw: f32,
    auto_key: bool,
}

fn render_channel_context_menu(
    resp: &egui::Response,
    snap: &LayerMotionSnapshot,
    layer: &ActiveLayerMotionSnap,
    spec: ChannelMenuSpec,
    out: &mut LayerMotionCollect,
) {
    let ctx = MayaChannelMenuCtx {
        doc_id: snap.doc_id,
        layer_id: layer.id,
        frame: snap.frame,
        has_timeline: snap.has_timeline,
        locked: layer.locked,
        auto_key: spec.auto_key,
        default_tangent: snap.default_tangent,
        committed: &layer.committed,
        effective: &layer.effective,
        ch: spec.ch,
        current_raw: spec.current_raw,
        reset_raw: spec.reset_raw,
    };
    let mut menu_out = MayaChannelMenuOut::default();
    show_maya_channel_context_menu(resp, &ctx, &mut menu_out);
    if let Some(prev) = menu_out.set_live_preview {
        out.set_live_preview = Some(prev);
    }
    if menu_out.open_graph {
        out.open_graph = Some((layer.id, Some(spec.ch)));
    }
    out.commands.extend(menu_out.commands);
    if menu_out.reset_static {
        if spec.auto_key {
            out.set_live_preview = Some(None);
            out.commands.push((
                "animation.motion.setKey",
                json!({
                    "layer": layer.id.0,
                    "frame": snap.frame as u32,
                    "channel": spec.ch.id(),
                    "value": spec.reset_raw,
                    "interp": crate::panels::timeline_layer_graph::motion_interp_json_val(snap.default_tangent),
                }),
            ));
        } else {
            out.set_live_preview = Some(Some(preview_with_channel(snap, layer, &[(spec.ch, spec.reset_raw)], false)));
        }
    }
}

fn render_empty_video_frame_notice(
    ui: &mut egui::Ui,
    t: &Tokens,
    layer: &ActiveLayerMotionSnap,
    out: &mut LayerMotionCollect,
) {
    if !layer.empty_video_frame {
        return;
    }
    egui::Frame::NONE
        .fill(t.card)
        .stroke(Stroke::new(1.0, t.warning))
        .corner_radius(CornerRadius::from(t.radius_sm))
        .inner_margin(egui::Margin::symmetric(5, 4))
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
                ui.label(RichText::new(tl!("Empty frame - no drawing here.")).size(10.0).color(t.warning));
                if let Some(prev_tail) = layer.holdable_prev_tail {
                    let target_f = layer.video_frame_at;
                    let delta = target_f.saturating_sub(prev_tail);
                    if delta > 0 {
                        let btn_label = format!("Hold F{} -> F{}", prev_tail + 1, target_f + 1);
                        if compact_pill_button(
                            ui,
                            t,
                            &btn_label,
                            true,
                            true,
                            !layer.locked,
                            tl!("Extend previous drawing across empty frames in-place"),
                        )
                        .clicked()
                        {
                            out.set_live_preview = Some(None);
                            out.commands.push((
                                "animation.cel.stretch",
                                json!({ "frame": prev_tail, "delta": delta as i64 }),
                            ));
                        }
                    }
                }
            });
        });
}

fn is_same_frame_transform_set_key(cmd: &str, params: &Value, layer_id: u64, frame: u32) -> bool {
    if cmd != "animation.motion.setKey"
        || params.get("layer").and_then(Value::as_u64) != Some(layer_id)
        || params.get("frame").and_then(Value::as_u64) != Some(u64::from(frame))
    {
        return false;
    }
    if let Some(ch_id) = params.get("channel").and_then(Value::as_str) {
        return AnimChannelId::from_id(ch_id).is_some_and(|ch| !ch.is_fx());
    }
    params
        .get("channels")
        .and_then(Value::as_object)
        .is_some_and(|m| !m.is_empty() && m.keys().all(|k| AnimChannelId::from_id(k).is_some_and(|ch| !ch.is_fx())))
}

fn finalize_key_all_request(snap: &LayerMotionSnapshot, layer: &ActiveLayerMotionSnap, out: &mut LayerMotionCollect) {
    if !out.key_all_requested {
        return;
    }
    let mut payload = key_all_payload(layer, snap.frame);
    if let Some(ch_map) = payload.get_mut("channels").and_then(Value::as_object_mut) {
        for &(ch, val) in &out.committed_transform_values {
            ch_map.insert(ch.id().to_owned(), json!(val));
        }
    }
    if let Some(obj) = payload.as_object_mut()
        && !layer.committed.all_key_frames().contains(&(snap.frame as u32))
    {
        obj.insert(
            "interp".into(),
            crate::panels::timeline_layer_graph::motion_interp_json_val(snap.default_tangent),
        );
    }
    let frame_u32 = snap.frame as u32;
    out.commands.retain(|(cmd, p)| !is_same_frame_transform_set_key(cmd, p, layer.id.0, frame_u32));
    out.set_live_preview = Some(None);
    out.commands.push(("animation.motion.setKey", payload));
}

fn apply_diamond_key_click(
    snap: &LayerMotionSnapshot,
    layer: &ActiveLayerMotionSnap,
    ch: AnimChannelId,
    effective_raw: f32,
    just_committed: bool,
    auto_key: bool,
    out: &mut LayerMotionCollect,
) {
    let frame_u32 = snap.frame as u32;
    let state = channel_key_state(&layer.committed, ch, frame_u32);
    if just_committed {
        let already_queued = out.commands.iter().any(|(cmd, p)| {
            *cmd == "animation.motion.setKey"
                && p.get("layer").and_then(Value::as_u64) == Some(layer.id.0)
                && p.get("frame").and_then(Value::as_u64) == Some(u64::from(frame_u32))
                && (p.get("channel").and_then(Value::as_str) == Some(ch.id())
                    || p.get("channels").and_then(Value::as_object).is_some_and(|m| m.contains_key(ch.id())))
        });
        if !auto_key && state != ChannelKeyState::Keyed && !already_queued {
            out.set_live_preview = Some(None);
            out.commands.push((
                "animation.motion.setKey",
                json!({
                    "layer": layer.id.0,
                    "frame": frame_u32,
                    "channel": ch.id(),
                    "value": effective_raw,
                    "interp": crate::panels::timeline_layer_graph::motion_interp_json_val(snap.default_tangent),
                }),
            ));
        }
        return;
    }
    out.set_live_preview = Some(None);
    if state == ChannelKeyState::Keyed {
        out.commands.push((
            "animation.motion.deleteKey",
            json!({ "layer": layer.id.0, "frame": frame_u32, "channel": ch.id() }),
        ));
    } else {
        out.commands.push((
            "animation.motion.setKey",
            json!({
                "layer": layer.id.0,
                "frame": frame_u32,
                "channel": ch.id(),
                "value": effective_raw,
                "interp": crate::panels::timeline_layer_graph::motion_interp_json_val(snap.default_tangent),
            }),
        ));
    }
}

struct DiamondKeySpec {
    ch: AnimChannelId,
    effective_raw: f32,
    just_committed: bool,
    auto_key: bool,
}

pub(crate) fn paint_key_diamond_button(
    ui: &mut egui::Ui,
    t: &Tokens,
    state: ChannelKeyState,
    size: f32,
    enabled: bool,
    acc_label: String,
    tip: String,
) -> egui::Response {
    let color = match state {
        ChannelKeyState::Keyed => t.warning,
        ChannelKeyState::InBetween => t.accent,
        ChannelKeyState::Static => t.text_faint,
    };
    let (rect, resp) = ui.allocate_exact_size(vec2(size, size), Sense::click());
    if resp.hovered() && enabled {
        ui.painter().rect_filled(rect, CornerRadius::from(t.radius_sm), t.hover);
    }
    let icon_size = if (size - 18.0).abs() < 0.01 { 11.0 } else { size * 11.0 / 18.0 };
    crate::icons::paint(ui, rect, "diamond", icon_size, if enabled { color } else { t.text_faint });
    let resp = resp.on_hover_text(tip);
    resp.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Button, enabled, acc_label.clone()));
    resp
}

fn render_diamond_key_button(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &LayerMotionSnapshot,
    layer: &ActiveLayerMotionSnap,
    spec: DiamondKeySpec,
    out: &mut LayerMotionCollect,
) {
    let state = channel_key_state(&layer.committed, spec.ch, snap.frame as u32);
    let tip = if state == ChannelKeyState::Keyed {
        tl!("Delete keyframe at current frame")
    } else {
        tl!("Set keyframe at current frame")
    };
    let label = format!("Toggle key {}", spec.ch.label());
    let resp = paint_key_diamond_button(ui, t, state, 18.0, !layer.locked, label, tip.to_owned());
    if !layer.locked && resp.clicked() {
        apply_diamond_key_click(snap, layer, spec.ch, spec.effective_raw, spec.just_committed, spec.auto_key, out);
    }
}

struct TransformRowCfg<'a> {
    ch: AnimChannelId,
    label: &'a str,
    stored_raw: f32,
    reset_raw: f32,
    display_scale: f32,
    speed: f32,
    display_range: std::ops::RangeInclusive<f32>,
    decimals: usize,
    suffix: &'a str,
    paired_scale: Option<(AnimChannelId, f32)>,
    show_link_toggle: bool,
}

fn handle_transform_drag_result(
    snap: &LayerMotionSnapshot,
    layer: &ActiveLayerMotionSnap,
    cfg: &TransformRowCfg<'_>,
    res: &DragF32Result,
    state: &LayerMotionUiState,
    key_state: ChannelKeyState,
    out: &mut LayerMotionCollect,
) {
    let to_raw = |disp: f32| -> f32 {
        let (_, lo, hi) = cfg.ch.bounds();
        (disp / cfg.display_scale).clamp(lo, hi)
    };
    let linked_pair = cfg.paired_scale.filter(|_| state.scale_linked);
    if res.dragging {
        let raw_val = to_raw(res.value);
        if let Some((other_ch, _)) = linked_pair {
            let other_val = compute_linked_scale(to_raw(res.baseline), raw_val, res.other_baseline);
            out.set_live_preview = Some(Some(preview_with_channel(
                snap,
                layer,
                &[(cfg.ch, raw_val), (other_ch, other_val)],
                true,
            )));
        } else {
            out.set_live_preview = Some(Some(preview_with_channel(snap, layer, &[(cfg.ch, raw_val)], true)));
        }
    } else if res.cancelled {
        out.set_live_preview = Some(None);
    } else if let Some(disp_v) = res.committed {
        let raw_val = to_raw(disp_v);
        let frame = snap.frame as u32;
        out.committed_transform_values.push((cfg.ch, raw_val));
        if let Some((other_ch, _)) = linked_pair {
            let other_val = compute_linked_scale(to_raw(res.baseline), raw_val, res.other_baseline);
            out.committed_transform_values.push((other_ch, other_val));
            let other_keyed = channel_key_state(&layer.committed, other_ch, frame) == ChannelKeyState::Keyed;
            if state.auto_key || key_state == ChannelKeyState::Keyed || other_keyed {
                out.set_live_preview = Some(None);
                let mut map = serde_json::Map::new();
                map.insert(cfg.ch.id().to_owned(), json!(raw_val));
                map.insert(other_ch.id().to_owned(), json!(other_val));
                let mut body = serde_json::Map::new();
                body.insert("layer".into(), json!(layer.id.0));
                body.insert("frame".into(), json!(frame));
                body.insert("channels".into(), Value::Object(map));
                if key_state != ChannelKeyState::Keyed && !other_keyed {
                    body.insert(
                        "interp".into(),
                        crate::panels::timeline_layer_graph::motion_interp_json_val(snap.default_tangent),
                    );
                }
                out.commands.push(("animation.motion.setKey", Value::Object(body)));
            } else {
                out.set_live_preview = Some(Some(preview_with_channel(
                    snap,
                    layer,
                    &[(cfg.ch, raw_val), (other_ch, other_val)],
                    false,
                )));
            }
        } else if state.auto_key || key_state == ChannelKeyState::Keyed {
            out.set_live_preview = Some(None);
            let mut body = serde_json::Map::new();
            body.insert("layer".into(), json!(layer.id.0));
            body.insert("frame".into(), json!(frame));
            body.insert("channel".into(), json!(cfg.ch.id()));
            body.insert("value".into(), json!(raw_val));
            if key_state != ChannelKeyState::Keyed {
                body.insert(
                    "interp".into(),
                    crate::panels::timeline_layer_graph::motion_interp_json_val(snap.default_tangent),
                );
            }
            out.commands.push(("animation.motion.setKey", Value::Object(body)));
        } else {
            out.set_live_preview = Some(Some(preview_with_channel(snap, layer, &[(cfg.ch, raw_val)], false)));
        }
    }
}

#[derive(Clone, Copy)]
struct TransformCellLayout {
    cell_w: f32,
    label_w: f32,
    reserve_link_slot: bool,
}

#[derive(Clone, Copy)]
struct TransformRowCtx<'a> {
    snap: &'a LayerMotionSnapshot,
    layer: &'a ActiveLayerMotionSnap,
    state: &'a LayerMotionUiState,
}

fn render_transform_row(
    ui: &mut egui::Ui,
    t: &Tokens,
    ctx: TransformRowCtx<'_>,
    cfg: TransformRowCfg<'_>,
    layout: TransformCellLayout,
    out: &mut LayerMotionCollect,
) {
    let TransformRowCtx { snap, layer, state } = ctx;
    let frame = snap.frame as u32;
    let key_state = channel_key_state(&layer.committed, cfg.ch, frame);
    let link_slot = if layout.reserve_link_slot { 21.0 } else { 0.0 };
    let field_w = (layout.cell_w - layout.label_w - 18.0 - link_slot - 6.0).clamp(48.0, 140.0);
    ui.allocate_ui_with_layout(
        vec2(layout.cell_w, 20.0),
        egui::Layout::left_to_right(egui::Align::Center),
        |ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            ui.add_sized(
                vec2(layout.label_w, 20.0),
                egui::Label::new(RichText::new(tl!(cfg.label)).size(11.0).color(t.text_dim)).truncate(),
            );
            let id = egui::Id::unique(("layer-motion-ch", snap.doc_id, layer.id.0, snap.frame, cfg.ch));
            let res = drag_f32_control(
                ui,
                t,
                DragFieldSpec {
                    id,
                    stored: cfg.stored_raw * cfg.display_scale,
                    other_stored: cfg.paired_scale.map_or(0.0, |(_, v)| v),
                    speed: cfg.speed,
                    range: cfg.display_range.clone(),
                    decimals: cfg.decimals,
                    suffix: cfg.suffix,
                    width: field_w,
                    state: key_state,
                    enabled: !layer.locked,
                },
            );
            handle_transform_drag_result(snap, layer, &cfg, &res, state, key_state, out);
            let (_, lo, hi) = cfg.ch.bounds();
            let effective_raw = res
                .committed
                .map_or(cfg.stored_raw, |disp_v| (disp_v / cfg.display_scale).clamp(lo, hi));
            render_channel_context_menu(
                &res.response,
                snap,
                layer,
                ChannelMenuSpec {
                    ch: cfg.ch,
                    current_raw: effective_raw,
                    reset_raw: cfg.reset_raw,
                    auto_key: state.auto_key,
                },
                out,
            );
            render_diamond_key_button(
                ui,
                t,
                snap,
                layer,
                DiamondKeySpec {
                    ch: cfg.ch,
                    effective_raw,
                    just_committed: res.committed.is_some(),
                    auto_key: state.auto_key,
                },
                out,
            );
            if cfg.show_link_toggle {
                let icon = if state.scale_linked { "link" } else { "unlink" };
                let link_btn = crate::icons::button_with_icon_size(
                    ui,
                    icon,
                    18.0,
                    11.0,
                    state.scale_linked,
                    tl!("Link Scale X and Y"),
                )
                .on_hover_text(tl!("Link Scale X and Y aspect ratio"));
                if link_btn.clicked() {
                    out.set_scale_linked = Some(!state.scale_linked);
                }
            }
        },
    );
}

fn render_transform_rows(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &LayerMotionSnapshot,
    layer: &ActiveLayerMotionSnap,
    state: &LayerMotionUiState,
    out: &mut LayerMotionCollect,
) {
    let pose = layer.effective.eval_transform_at(snap.frame, layer.z_depth);
    let depth_z = pose.depth_z.unwrap_or(layer.z_depth);
    let ctx = TransformRowCtx { snap, layer, state };
    let [pos_x, pos_y, depth_z_cfg, scale_x, scale_y, rotate, opacity] = [
        TransformRowCfg {
            ch: AnimChannelId::PosX,
            label: "Pos X",
            stored_raw: pose.pos_x,
            reset_raw: 0.0,
            display_scale: 1.0,
            speed: 1.0,
            display_range: -MAX_MOTION_OFFSET_PX..=MAX_MOTION_OFFSET_PX,
            decimals: 1,
            suffix: " px",
            paired_scale: None,
            show_link_toggle: false,
        },
        TransformRowCfg {
            ch: AnimChannelId::PosY,
            label: "Pos Y",
            stored_raw: pose.pos_y,
            reset_raw: 0.0,
            display_scale: 1.0,
            speed: 1.0,
            display_range: -MAX_MOTION_OFFSET_PX..=MAX_MOTION_OFFSET_PX,
            decimals: 1,
            suffix: " px",
            paired_scale: None,
            show_link_toggle: false,
        },
        TransformRowCfg {
            ch: AnimChannelId::DepthZ,
            label: "Depth Z",
            stored_raw: depth_z,
            reset_raw: layer.z_depth,
            display_scale: 1.0,
            speed: 1.0,
            display_range: -MAX_DEPTH_Z..=MAX_DEPTH_Z,
            decimals: 1,
            suffix: "",
            paired_scale: None,
            show_link_toggle: false,
        },
        TransformRowCfg {
            ch: AnimChannelId::ScaleX,
            label: "Scale X",
            stored_raw: pose.scale_x,
            reset_raw: 1.0,
            display_scale: 100.0,
            speed: 0.5,
            display_range: (MIN_MOTION_SCALE * 100.0)..=(MAX_MOTION_SCALE * 100.0),
            decimals: 1,
            suffix: "%",
            paired_scale: Some((AnimChannelId::ScaleY, pose.scale_y)),
            show_link_toggle: true,
        },
        TransformRowCfg {
            ch: AnimChannelId::ScaleY,
            label: "Scale Y",
            stored_raw: pose.scale_y,
            reset_raw: 1.0,
            display_scale: 100.0,
            speed: 0.5,
            display_range: (MIN_MOTION_SCALE * 100.0)..=(MAX_MOTION_SCALE * 100.0),
            decimals: 1,
            suffix: "%",
            paired_scale: Some((AnimChannelId::ScaleX, pose.scale_x)),
            show_link_toggle: false,
        },
        TransformRowCfg {
            ch: AnimChannelId::Rotation,
            label: "Rotate",
            stored_raw: pose.rotation,
            reset_raw: 0.0,
            display_scale: 1.0,
            speed: 0.5,
            display_range: -MAX_MOTION_ROTATION_DEG..=MAX_MOTION_ROTATION_DEG,
            decimals: 1,
            suffix: " deg",
            paired_scale: None,
            show_link_toggle: false,
        },
        TransformRowCfg {
            ch: AnimChannelId::Opacity,
            label: "Opacity",
            stored_raw: pose.opacity,
            reset_raw: 1.0,
            display_scale: 100.0,
            speed: 0.5,
            display_range: 0.0..=100.0,
            decimals: 1,
            suffix: "%",
            paired_scale: None,
            show_link_toggle: false,
        },
    ];

    let avail = ui.available_width();
    if avail < 300.0 {
        let single = TransformCellLayout { cell_w: avail, label_w: 46.0, reserve_link_slot: true };
        for cfg in [pos_x, pos_y, depth_z_cfg, scale_x, scale_y, rotate, opacity] {
            render_transform_row(ui, t, ctx, cfg, single, out);
        }
    } else {
        let col_w = ((avail - 6.0) * 0.5).max(140.0);
        let left_layout = TransformCellLayout { cell_w: col_w, label_w: 44.0, reserve_link_slot: true };
        let right_layout = TransformCellLayout { cell_w: col_w, label_w: 44.0, reserve_link_slot: false };
        for (l_cfg, r_cfg) in [(pos_x, pos_y), (scale_x, scale_y), (depth_z_cfg, rotate)] {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                render_transform_row(ui, t, ctx, l_cfg, left_layout, out);
                render_transform_row(ui, t, ctx, r_cfg, right_layout, out);
            });
        }
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            render_transform_row(ui, t, ctx, opacity, left_layout, out);
        });
    }
}

fn apply_pivot_drag_result(
    snap: &LayerMotionSnapshot,
    layer: &ActiveLayerMotionSnap,
    res: &DragF32Result,
    is_x: bool,
    current_pivot: [f32; 2],
    out: &mut LayerMotionCollect,
) {
    let next_pt = |v: f32| -> [f32; 2] {
        let c = v.clamp(-MAX_MOTION_OFFSET_PX, MAX_MOTION_OFFSET_PX);
        if is_x { [c, current_pivot[1]] } else { [current_pivot[0], c] }
    };
    if res.dragging {
        let mut motion = layer.effective.clone();
        motion.pivot = Some(next_pt(res.value));
        motion.sanitize();
        out.set_live_preview = Some(Some(LayerMotionLivePreview {
            doc_id: snap.doc_id,
            layer_id: layer.id.0,
            frame: snap.frame,
            motion,
            dragging: true,
        }));
    } else if res.cancelled {
        out.set_live_preview = Some(None);
    } else if let Some(v) = res.committed {
        let pt = next_pt(v);
        out.set_live_preview = Some(None);
        out.commands.push((
            "animation.motion.setPivot",
            json!({ "layer": layer.id.0, "pivot": [pt[0], pt[1]] }),
        ));
    }
}

struct PivotFieldSpec<'a> {
    is_x: bool,
    label: &'a str,
    val: f32,
    salt: &'static str,
    cur_pivot: [f32; 2],
    cell_w: f32,
    label_w: f32,
    field_w: f32,
}

fn render_pivot_field(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &LayerMotionSnapshot,
    layer: &ActiveLayerMotionSnap,
    spec: PivotFieldSpec<'_>,
    out: &mut LayerMotionCollect,
) {
    ui.allocate_ui_with_layout(
        vec2(spec.cell_w, 20.0),
        egui::Layout::left_to_right(egui::Align::Center),
        |ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            ui.add_sized(
                vec2(spec.label_w, 20.0),
                egui::Label::new(RichText::new(tl!(spec.label)).size(11.0).color(t.text_dim)).truncate(),
            );
            let id = egui::Id::unique(("layer-motion", spec.salt, snap.doc_id, layer.id.0, snap.frame));
            let res = drag_f32_control(
                ui,
                t,
                DragFieldSpec {
                    id,
                    stored: spec.val,
                    other_stored: 0.0,
                    speed: 1.0,
                    range: -MAX_MOTION_OFFSET_PX..=MAX_MOTION_OFFSET_PX,
                    decimals: 1,
                    suffix: " px",
                    width: spec.field_w,
                    state: ChannelKeyState::Static,
                    enabled: !layer.locked,
                },
            );
            apply_pivot_drag_result(snap, layer, &res, spec.is_x, spec.cur_pivot, out);
        },
    );
}

fn render_pivot_section(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &LayerMotionSnapshot,
    layer: &ActiveLayerMotionSnap,
    out: &mut LayerMotionCollect,
) {
    egui::CollapsingHeader::new(RichText::new(tl!("Pivot / Joint")).size(11.0).strong().color(t.text))
        .id_salt(egui::Id::unique("layer-motion-pivot-section"))
        .default_open(false)
        .show(ui, |ui| {
            let auto_pivot = [layer.default_pivot[0] as f32, layer.default_pivot[1] as f32];
            let cur_pivot = layer.effective.pivot.unwrap_or(auto_pivot);
            let is_auto = layer.effective.pivot.is_none();
            if is_auto {
                ui.label(RichText::new(tl!("(Auto)")).size(10.0).color(t.text_dim));
            }
            let avail = ui.available_width();
            if avail >= 300.0 {
                let col_w = ((avail - 6.0) * 0.5).max(130.0);
                let field_w = (col_w - 50.0).clamp(48.0, 120.0);
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    render_pivot_field(
                        ui,
                        t,
                        snap,
                        layer,
                        PivotFieldSpec { is_x: true, label: "Pivot X", val: cur_pivot[0], salt: "pivot-x", cur_pivot, cell_w: col_w, label_w: 46.0, field_w },
                        out,
                    );
                    render_pivot_field(
                        ui,
                        t,
                        snap,
                        layer,
                        PivotFieldSpec { is_x: false, label: "Pivot Y", val: cur_pivot[1], salt: "pivot-y", cur_pivot, cell_w: col_w, label_w: 46.0, field_w },
                        out,
                    );
                });
            } else {
                let field_w = (avail - 58.0).clamp(58.0, 140.0);
                for (is_x, label, val, salt) in [
                    (true, "Pivot X", cur_pivot[0], "pivot-x"),
                    (false, "Pivot Y", cur_pivot[1], "pivot-y"),
                ] {
                    render_pivot_field(
                        ui,
                        t,
                        snap,
                        layer,
                        PivotFieldSpec { is_x, label, val, salt, cur_pivot, cell_w: avail, label_w: 54.0, field_w },
                        out,
                    );
                }
            }
            let r = if layer.rest_bounds.is_empty() { layer.canvas_bounds } else { layer.rest_bounds };
            let cx = (f64::from(r.x0) + f64::from(r.x1)) * 0.5;
            let cy = (f64::from(r.y0) + f64::from(r.y1)) * 0.5;
            let presets: [(&str, [f32; 2]); 5] = [
                ("Center", [cx as f32, cy as f32]),
                ("Top", [cx as f32, r.y0 as f32]),
                ("Bottom", [cx as f32, r.y1 as f32]),
                ("Left", [r.x0 as f32, cy as f32]),
                ("Right", [r.x1 as f32, cy as f32]),
            ];
            ui.add_space(2.0);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = vec2(3.0, 3.0);
                for (name, pt) in presets {
                    if compact_pill_button(ui, t, tl!(name), false, false, !layer.locked, tl!("Snap pivot to anchor")).clicked() {
                        out.set_live_preview = Some(None);
                        out.commands.push((
                            "animation.motion.setPivot",
                            json!({ "layer": layer.id.0, "pivot": [pt[0], pt[1]] }),
                        ));
                    }
                }
                let can_reset = !layer.locked && (layer.committed.pivot.is_some() || layer.effective.pivot.is_some());
                if compact_pill_button(
                    ui,
                    t,
                    tl!("Reset Auto"),
                    false,
                    false,
                    can_reset,
                    tl!("Reset pivot to automatic bounds center"),
                )
                .clicked()
                {
                    out.set_live_preview = Some(None);
                    out.commands.push((
                        "animation.motion.setPivot",
                        json!({ "layer": layer.id.0, "pivot": Value::Null }),
                    ));
                }
            });
        });
}

fn render_keyed_fx_row(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &LayerMotionSnapshot,
    layer: &ActiveLayerMotionSnap,
    state: &LayerMotionUiState,
    ch: AnimChannelId,
    out: &mut LayerMotionCollect,
) {
    let (def, min, max) = ch.bounds();
    let val = layer
        .effective
        .track(ch)
        .map_or(def, |tr| tr.eval_at(snap.frame, def, min, max));
    let frame = snap.frame as u32;
    let key_state = channel_key_state(&layer.committed, ch, frame);
    let speed = ((max - min) * 0.005).clamp(0.01, 2.0);
    let avail = ui.available_width();
    let field_w = (avail - 68.0 - 18.0 - 6.0).clamp(48.0, 130.0);
    let lbl = sanitize_ascii_truncated(ch.label(), 12);

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 3.0;
        ui.add_sized(
            vec2(68.0, 20.0),
            egui::Label::new(RichText::new(lbl).size(10.5).color(t.text_dim)).truncate(),
        )
        .on_hover_text(tl!(ch.label()));
        let id = egui::Id::unique(("layer-motion-fx-ch", snap.doc_id, layer.id.0, snap.frame, ch));
        let res = drag_f32_control(
            ui,
            t,
            DragFieldSpec {
                id,
                stored: val,
                other_stored: 0.0,
                speed,
                range: min..=max,
                decimals: 2,
                suffix: "",
                width: field_w,
                state: key_state,
                enabled: !layer.locked,
            },
        );
        if res.dragging {
            out.set_live_preview = Some(Some(preview_with_channel(snap, layer, &[(ch, res.value)], true)));
        } else if res.cancelled {
            out.set_live_preview = Some(None);
        } else if let Some(v) = res.committed {
            if state.auto_key || key_state == ChannelKeyState::Keyed {
                out.set_live_preview = Some(None);
                let mut body = serde_json::Map::new();
                body.insert("layer".into(), json!(layer.id.0));
                body.insert("frame".into(), json!(frame));
                body.insert("channel".into(), json!(ch.id()));
                body.insert("value".into(), json!(v));
                if key_state != ChannelKeyState::Keyed {
                    body.insert(
                        "interp".into(),
                        crate::panels::timeline_layer_graph::motion_interp_json_val(snap.default_tangent),
                    );
                }
                out.commands.push(("animation.motion.setKey", Value::Object(body)));
            } else {
                out.set_live_preview = Some(Some(preview_with_channel(snap, layer, &[(ch, v)], false)));
            }
        }
        let effective_raw = res.committed.unwrap_or(val);
        render_channel_context_menu(
            &res.response,
            snap,
            layer,
            ChannelMenuSpec {
                ch,
                current_raw: effective_raw,
                reset_raw: def,
                auto_key: state.auto_key,
            },
            out,
        );
        render_diamond_key_button(
            ui,
            t,
            snap,
            layer,
            DiamondKeySpec {
                ch,
                effective_raw,
                just_committed: res.committed.is_some(),
                auto_key: state.auto_key,
            },
            out,
        );
    });
}

fn render_keyed_fx_section(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &LayerMotionSnapshot,
    layer: &ActiveLayerMotionSnap,
    state: &LayerMotionUiState,
    out: &mut LayerMotionCollect,
) {
    if !layer.effective.has_fx_keys() {
        return;
    }
    let channels: Vec<AnimChannelId> = layer
        .effective
        .tracks
        .iter()
        .filter(|(ch, tr)| ch.is_fx() && !tr.is_empty())
        .map(|(&ch, _)| ch)
        .collect();
    if channels.is_empty() {
        return;
    }
    egui::CollapsingHeader::new(RichText::new(tl!("Keyed FX")).size(11.0).strong().color(t.text))
        .id_salt(egui::Id::unique("layer-motion-keyed-fx-section"))
        .default_open(true)
        .show(ui, |ui| {
            for ch in channels {
                render_keyed_fx_row(ui, t, snap, layer, state, ch, out);
            }
            ui.add_space(2.0);
            if compact_pill_button(
                ui,
                t,
                tl!("Clear FX Keys"),
                false,
                false,
                !layer.locked,
                tl!("Clear all keyed Anim FX channels on this layer"),
            )
            .clicked()
            {
                out.set_live_preview = Some(None);
                out.commands.push((
                    "animation.motion.clearTrack",
                    json!({ "layer": layer.id.0, "scope": "fx" }),
                ));
            }
        });
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PuppetPinCh {
    Dx,
    Dy,
    Rotate,
}

impl PuppetPinCh {
    fn id(self) -> &'static str {
        match self {
            Self::Dx => "dx",
            Self::Dy => "dy",
            Self::Rotate => "rotate",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Dx => "dX",
            Self::Dy => "dY",
            Self::Rotate => "Rotate",
        }
    }

    fn track(self, pin: &PuppetPinTrack) -> &ScalarTrack {
        match self {
            Self::Dx => &pin.dx,
            Self::Dy => &pin.dy,
            Self::Rotate => &pin.rotate,
        }
    }

    fn bounds(self) -> (f32, f32) {
        match self {
            Self::Dx | Self::Dy => (-MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX),
            Self::Rotate => (-MAX_PUPPET_ROTATION_DEG, MAX_PUPPET_ROTATION_DEG),
        }
    }
}

fn puppet_track_key_state(track: &ScalarTrack, frame: u32) -> ChannelKeyState {
    if track.key_at(frame).is_some() {
        ChannelKeyState::Keyed
    } else if !track.is_empty() {
        ChannelKeyState::InBetween
    } else {
        ChannelKeyState::Static
    }
}

fn preview_puppet_pin_ch(
    snap: &LayerMotionSnapshot,
    layer_id: LayerId,
    base: &LayerPuppet,
    pin_id: PuppetPinId,
    ch: PuppetPinCh,
    val: f32,
    dragging: bool,
) -> PuppetLivePreview {
    let (dx, dy, rotate) = match ch {
        PuppetPinCh::Dx => (Some(val), None, None),
        PuppetPinCh::Dy => (None, Some(val), None),
        PuppetPinCh::Rotate => (None, None, Some(val)),
    };
    preview_puppet_with_pin_keys(snap.doc_id, layer_id.0, snap.frame, base, pin_id, dx, dy, rotate, dragging)
}

fn puppet_key_pins_payload(layer_id: LayerId, frame: usize, puppet: &LayerPuppet) -> Value {
    let f = frame as f64;
    let pins: Vec<Value> = puppet
        .pins
        .iter()
        .map(|pin| {
            let dx = pin.dx.eval_at_f64(f, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
            let dy = pin.dy.eval_at_f64(f, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
            let mut obj = serde_json::Map::new();
            obj.insert("pinId".to_owned(), json!(pin.id.0));
            obj.insert("dx".to_owned(), json!(dx));
            obj.insert("dy".to_owned(), json!(dy));
            if pin.fixed_rotate || pin.keep_world_angle {
                let rot = pin.rotate.eval_at_f64(f, 0.0, -MAX_PUPPET_ROTATION_DEG, MAX_PUPPET_ROTATION_DEG);
                obj.insert("rotate".to_owned(), json!(rot));
            }
            Value::Object(obj)
        })
        .collect();
    json!({
        "layer": layer_id.0,
        "frame": frame as u32,
        "pins": pins,
    })
}

fn puppet_reset_pose_payload(layer_id: LayerId, frame: usize, eff: &LayerPuppet) -> Value {
    let pins: Vec<Value> = eff
        .pins
        .iter()
        .map(|pin| {
            let mut obj = serde_json::Map::new();
            obj.insert("pinId".to_owned(), json!(pin.id.0));
            obj.insert("dx".to_owned(), json!(0.0));
            obj.insert("dy".to_owned(), json!(0.0));
            if pin.fixed_rotate || pin.keep_world_angle || pin.parent_id.is_some() || !pin.rotate.is_empty() {
                obj.insert("rotate".to_owned(), json!(0.0));
            }
            Value::Object(obj)
        })
        .collect();
    json!({
        "layer": layer_id.0,
        "frame": frame as u32,
        "pins": pins,
    })
}

fn puppet_paste_pose_payload(layer_id: LayerId, frame: usize, eff: &LayerPuppet, pose: &[(u32, f32, f32, f32)]) -> Option<Value> {
    let pins: Vec<Value> = pose
        .iter()
        .filter_map(|&(raw_id, dx, dy, rot)| {
            let pin = eff.pin(PuppetPinId(raw_id))?;
            let mut obj = serde_json::Map::new();
            obj.insert("pinId".to_owned(), json!(pin.id.0));
            obj.insert("dx".to_owned(), json!(dx));
            obj.insert("dy".to_owned(), json!(dy));
            if pin.fixed_rotate || pin.keep_world_angle || pin.parent_id.is_some() || rot.abs() > 1e-4 {
                obj.insert("rotate".to_owned(), json!(rot));
            }
            Some(Value::Object(obj))
        })
        .collect();
    if pins.is_empty() {
        return None;
    }
    Some(json!({
        "layer": layer_id.0,
        "frame": frame as u32,
        "pins": pins,
    }))
}

fn capture_puppet_pose(eff: &LayerPuppet, frame: usize) -> Vec<(u32, f32, f32, f32)> {
    let f = frame as f64;
    eff.pins
        .iter()
        .map(|pin| {
            let dx = pin.dx.eval_at_f64(f, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
            let dy = pin.dy.eval_at_f64(f, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
            let rot = pin.rotate.eval_at_f64(f, 0.0, -MAX_PUPPET_ROTATION_DEG, MAX_PUPPET_ROTATION_DEG);
            (pin.id.0, dx, dy, rot)
        })
        .collect()
}

fn render_puppet_pose_row(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &LayerMotionSnapshot,
    layer: &ActiveLayerMotionSnap,
    state: &LayerMotionUiState,
    out: &mut LayerMotionCollect,
) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(3.0, 3.0);
        if compact_icon_pill_button(
            ui,
            t,
            "link",
            tl!("Auto-Chain"),
            state.puppet_auto_chain,
            !layer.locked,
            tl!("Automatically parent each new canvas pin to the currently selected pin"),
        )
        .clicked()
        {
            out.set_puppet_auto_chain = Some(!state.puppet_auto_chain);
        }

        if compact_pill_button(
            ui,
            t,
            tl!("Copy Pose"),
            false,
            false,
            layer.has_puppet,
            tl!("Copy current puppet pin offsets and rotations"),
        )
        .clicked()
            && let Some(eff) = layer.effective_puppet.as_ref()
        {
            out.set_copied_puppet_pose = Some(Some(capture_puppet_pose(eff, snap.frame)));
        }

        let can_paste = !layer.locked
            && layer.effective_puppet.as_ref().is_some_and(|eff| {
                state
                    .copied_puppet_pose
                    .as_ref()
                    .is_some_and(|pose| pose.iter().any(|&(pid, ..)| eff.pin(PuppetPinId(pid)).is_some()))
            });
        if compact_pill_button(
            ui,
            t,
            tl!("Paste Pose"),
            false,
            false,
            can_paste,
            tl!("Paste copied puppet pose onto matching pins at current frame"),
        )
        .clicked()
            && let (Some(eff), Some(pose)) = (layer.effective_puppet.as_ref(), state.copied_puppet_pose.as_ref())
            && let Some(payload) = puppet_paste_pose_payload(layer.id, snap.frame, eff, pose)
        {
            out.set_puppet_live_preview = Some(None);
            out.commands.push(("animation.puppet.setKey", payload));
        }

        if compact_pill_button(
            ui,
            t,
            tl!("Reset Pose"),
            false,
            false,
            layer.has_puppet && !layer.locked,
            tl!("Reset all puppet pins to neutral rest pose at current frame"),
        )
        .clicked()
            && let Some(eff) = layer.effective_puppet.as_ref()
        {
            out.set_puppet_live_preview = Some(None);
            out.commands.push(("animation.puppet.setKey", puppet_reset_pose_payload(layer.id, snap.frame, eff)));
        }
    });
}

fn render_puppet_action_row(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &LayerMotionSnapshot,
    layer: &ActiveLayerMotionSnap,
    state: &LayerMotionUiState,
    out: &mut LayerMotionCollect,
) {
    let cur = snap.frame as u32;
    let keys = layer.committed_puppet.as_ref().map_or_else(Vec::new, LayerPuppet::all_key_frames);
    let prev_key = keys.iter().copied().rfind(|&f| f < cur);
    let next_key = keys.iter().copied().find(|&f| f > cur);
    let rig_enabled = layer.committed_puppet.as_ref().is_none_or(|p| p.enabled);

    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(3.0, 3.0);
        let edit_enabled = !layer.locked && !snap.camera_view_active && (rig_enabled || state.puppet_edit_on_canvas);
        if compact_pill_button(
            ui,
            t,
            tl!("Edit Pins"),
            state.puppet_edit_on_canvas,
            false,
            edit_enabled,
            tl!("Place, move, and rotate puppet pins directly on the canvas (Esc to exit)"),
        )
        .clicked()
        {
            out.set_puppet_edit_on_canvas = Some(!state.puppet_edit_on_canvas);
        }

        if let Some(committed) = layer.committed_puppet.as_ref() {
            let mut enabled = committed.enabled;
            if ui
                .add_enabled_ui(!layer.locked, |ui| crate::widgets::checkbox(ui, &mut enabled, tl!("Enabled")))
                .inner
                .changed()
            {
                out.set_puppet_live_preview = Some(None);
                out.commands.push((
                    "animation.puppet.setSettings",
                    json!({ "layer": layer.id.0, "enabled": enabled }),
                ));
            }
        }

        let prev_btn = ui
            .add_enabled_ui(snap.has_timeline && prev_key.is_some(), |ui| {
                crate::icons::button_with_icon_size(ui, "chevron-left", 20.0, 12.0, false, tl!("Previous Puppet Key"))
            })
            .inner
            .on_hover_text(tl!("Previous puppet keyframe"));
        if prev_btn.clicked()
            && let Some(pf) = prev_key
        {
            out.set_puppet_live_preview = Some(None);
            out.commands.push(("timeline.setFrame", json!({ "frame": pf })));
        }

        let next_btn = ui
            .add_enabled_ui(snap.has_timeline && next_key.is_some(), |ui| {
                crate::icons::button_with_icon_size(ui, "chevron-right", 20.0, 12.0, false, tl!("Next Puppet Key"))
            })
            .inner
            .on_hover_text(tl!("Next puppet keyframe"));
        if next_btn.clicked()
            && let Some(nf) = next_key
        {
            out.set_puppet_live_preview = Some(None);
            out.commands.push(("timeline.setFrame", json!({ "frame": nf })));
        }

        if compact_pill_button(
            ui,
            t,
            tl!("Key Pins"),
            false,
            false,
            layer.has_puppet && !layer.locked,
            tl!("Key every puppet pin at the current frame"),
        )
        .clicked()
            && let Some(eff) = layer.effective_puppet.as_ref()
        {
            out.set_puppet_live_preview = Some(None);
            out.commands.push(("animation.puppet.setKey", puppet_key_pins_payload(layer.id, snap.frame, eff)));
        }

        let clear_btn = ui
            .add_enabled_ui(layer.has_puppet && !layer.locked, |ui| {
                crate::icons::button_with_icon_size(ui, "trash", 20.0, 12.0, false, tl!("Clear Puppet"))
            })
            .inner
            .on_hover_text(tl!("Clear Puppet Warp rig and all pins"));
        if clear_btn.clicked() {
            out.set_puppet_live_preview = Some(None);
            out.set_selected_puppet_pin = Some(None);
            out.commands.push((
                "animation.puppet.clear",
                json!({ "layer": layer.id.0, "scope": "all" }),
            ));
        }
    });
    render_puppet_pose_row(ui, t, snap, layer, state, out);
}

fn render_puppet_rig_settings(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &LayerMotionSnapshot,
    layer: &ActiveLayerMotionSnap,
    eff: &LayerPuppet,
    out: &mut LayerMotionCollect,
) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(3.0, 3.0);
        ui.label(RichText::new(tl!("Mode")).size(10.5).color(t.text_dim));
        for (mode, label) in [
            (AnimPuppetMode::Rigid, "Rigid"),
            (AnimPuppetMode::Normal, "Normal"),
            (AnimPuppetMode::Distort, "Distort"),
        ] {
            if compact_pill_button(ui, t, tl!(label), eff.enabled && eff.mode == mode, false, !layer.locked, tl!("Puppet warp stiffness mode")).clicked()
                && eff.mode != mode
            {
                out.set_puppet_live_preview = Some(None);
                out.commands.push((
                    "animation.puppet.setSettings",
                    json!({ "layer": layer.id.0, "mode": mode.id() }),
                ));
            }
        }
    });

    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(3.0, 3.0);
        ui.label(RichText::new(tl!("Mesh")).size(10.5).color(t.text_dim));
        for (density, label) in [
            (AnimPuppetDensity::Fewer, "Fewer"),
            (AnimPuppetDensity::Normal, "Normal"),
            (AnimPuppetDensity::More, "More"),
        ] {
            if compact_pill_button(ui, t, tl!(label), eff.enabled && eff.density == density, false, !layer.locked, tl!("Puppet triangle mesh density")).clicked()
                && eff.density != density
            {
                out.set_puppet_live_preview = Some(None);
                out.commands.push((
                    "animation.puppet.setSettings",
                    json!({ "layer": layer.id.0, "density": density.id() }),
                ));
            }
        }
    });

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        ui.add_sized(
            vec2(54.0, 20.0),
            egui::Label::new(RichText::new(tl!("Expand")).size(11.0).color(t.text_dim)),
        );
        let field_w = (ui.available_width() - 72.0).clamp(58.0, 96.0);
        let id = egui::Id::unique(("layer-motion-puppet-expand", snap.doc_id, layer.id.0, snap.frame));
        let res = drag_f32_control(
            ui,
            t,
            DragFieldSpec {
                id,
                stored: eff.expansion,
                other_stored: 0.0,
                speed: 0.5,
                range: -MAX_PUPPET_EXPANSION_PX..=MAX_PUPPET_EXPANSION_PX,
                decimals: 1,
                suffix: " px",
                width: field_w,
                state: ChannelKeyState::Static,
                enabled: !layer.locked,
            },
        );
        if res.dragging {
            let mut next = eff.clone();
            next.expansion = res.value.clamp(-MAX_PUPPET_EXPANSION_PX, MAX_PUPPET_EXPANSION_PX);
            next.sanitize();
            out.set_puppet_live_preview = Some(Some(PuppetLivePreview {
                doc_id: snap.doc_id,
                layer_id: layer.id.0,
                frame: snap.frame,
                puppet: next,
                dragging: true,
            }));
        } else if res.cancelled {
            out.set_puppet_live_preview = Some(None);
        } else if let Some(v) = res.committed {
            let clamped = v.clamp(-MAX_PUPPET_EXPANSION_PX, MAX_PUPPET_EXPANSION_PX);
            out.set_puppet_live_preview = Some(None);
            out.commands.push((
                "animation.puppet.setSettings",
                json!({ "layer": layer.id.0, "expansion": clamped }),
            ));
        }
    });
}

fn render_puppet_pin_selector(
    ui: &mut egui::Ui,
    t: &Tokens,
    layer: &ActiveLayerMotionSnap,
    eff: &LayerPuppet,
    selected_id: PuppetPinId,
    out: &mut LayerMotionCollect,
) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(3.0, 3.0);
        let (icon_r, _) = ui.allocate_exact_size(vec2(14.0, 18.0), Sense::hover());
        crate::icons::paint(ui, icon_r, "pin", 11.0, t.text_dim);
        for pin in &eff.pins {
            let label = sanitize_ascii_truncated(&pin.name, 10);
            let active = pin.id == selected_id;
            if compact_pill_button(ui, t, &label, active, false, true, tl!("Select puppet pin")).clicked() && !active {
                out.set_selected_puppet_pin = Some(Some(pin.id.0));
            }
        }
        let rm_btn = ui
            .add_enabled_ui(!layer.locked, |ui| {
                crate::icons::button_with_icon_size(ui, "trash", 20.0, 12.0, false, tl!("Remove Puppet Pin"))
            })
            .inner
            .on_hover_text(tl!("Remove selected puppet pin"));
        if rm_btn.clicked() {
            out.set_puppet_live_preview = Some(None);
            out.set_selected_puppet_pin = Some(None);
            out.commands.push((
                "animation.puppet.removePin",
                json!({ "layer": layer.id.0, "pinId": selected_id.0 }),
            ));
        }
    });
}

struct PuppetChMenuSpec<'a> {
    ch: PuppetPinCh,
    pin_id: PuppetPinId,
    eff_puppet: &'a LayerPuppet,
    committed_track: Option<&'a ScalarTrack>,
    effective_val: f32,
    auto_key: bool,
}

fn render_puppet_channel_context_menu(
    resp: &egui::Response,
    snap: &LayerMotionSnapshot,
    layer: &ActiveLayerMotionSnap,
    spec: &PuppetChMenuSpec<'_>,
    out: &mut LayerMotionCollect,
) {
    let frame = snap.frame as u32;
    let existing = spec.committed_track.and_then(|tr| tr.key_at(frame)).copied();
    let can_edit = !layer.locked;

    resp.context_menu(|ui| {
        if ui.add_enabled(can_edit, egui::Button::new(tl!("Set Key"))).clicked() {
            out.set_puppet_live_preview = Some(None);
            out.commands.push((
                "animation.puppet.setKey",
                json!({ "layer": layer.id.0, "frame": frame, "pinId": spec.pin_id.0, spec.ch.id(): spec.effective_val }),
            ));
            ui.close();
        }
        if let Some(key) = existing {
            if ui.add_enabled(can_edit, egui::Button::new(tl!("Delete Key"))).clicked() {
                out.set_puppet_live_preview = Some(None);
                out.commands.push((
                    "animation.puppet.deleteKey",
                    json!({ "layer": layer.id.0, "frame": frame, "pinId": spec.pin_id.0, "channel": spec.ch.id() }),
                ));
                ui.close();
            }
            ui.add_enabled_ui(can_edit, |ui| {
                ui.menu_button(tl!("Interpolation"), |ui| {
                    for &(mode, label, mode_id) in &INTERP_CHOICES {
                        if ui.selectable_label(key.interp == mode, tl!(label)).clicked() {
                            out.set_puppet_live_preview = Some(None);
                            out.commands.push((
                                "animation.puppet.setInterp",
                                json!({ "layer": layer.id.0, "frame": frame, "pinId": spec.pin_id.0, "channel": spec.ch.id(), "interp": mode_id }),
                            ));
                            ui.close();
                        }
                    }
                });
            });
            let bd_label = if key.breakdown { tl!("Unmark Breakdown") } else { tl!("Toggle Breakdown") };
            if ui.add_enabled(can_edit, egui::Button::new(bd_label)).clicked() {
                out.set_puppet_live_preview = Some(None);
                out.commands.push((
                    "animation.puppet.setInterp",
                    json!({ "layer": layer.id.0, "frame": frame, "pinId": spec.pin_id.0, "channel": spec.ch.id(), "breakdown": !key.breakdown }),
                ));
                ui.close();
            }
        }
        ui.separator();
        if ui.add_enabled(can_edit, egui::Button::new(tl!("Reset to 0"))).clicked() {
            if spec.auto_key || existing.is_some() {
                out.set_puppet_live_preview = Some(None);
                out.commands.push((
                    "animation.puppet.setKey",
                    json!({ "layer": layer.id.0, "frame": frame, "pinId": spec.pin_id.0, spec.ch.id(): 0.0 }),
                ));
            } else {
                out.set_puppet_live_preview = Some(Some(preview_puppet_pin_ch(
                    snap,
                    layer.id,
                    spec.eff_puppet,
                    spec.pin_id,
                    spec.ch,
                    0.0,
                    false,
                )));
            }
            ui.close();
        }
    });
}

struct PuppetDiamondSpec {
    pin_id: PuppetPinId,
    ch: PuppetPinCh,
    key_state: ChannelKeyState,
    effective_val: f32,
    just_committed: bool,
    auto_key: bool,
}

fn render_puppet_diamond_button(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &LayerMotionSnapshot,
    layer: &ActiveLayerMotionSnap,
    spec: PuppetDiamondSpec,
    out: &mut LayerMotionCollect,
) {
    let tip = if spec.key_state == ChannelKeyState::Keyed {
        tl!("Delete puppet keyframe at current frame")
    } else {
        tl!("Set puppet keyframe at current frame")
    };
    let label = format!("Toggle puppet key {}", spec.ch.label());
    let resp = paint_key_diamond_button(ui, t, spec.key_state, 18.0, !layer.locked, label, tip.to_owned());
    if layer.locked || !resp.clicked() {
        return;
    }
    let frame = snap.frame as u32;
    if spec.just_committed {
        if !spec.auto_key && spec.key_state != ChannelKeyState::Keyed {
            out.set_puppet_live_preview = Some(None);
            out.commands.push((
                "animation.puppet.setKey",
                json!({ "layer": layer.id.0, "frame": frame, "pinId": spec.pin_id.0, spec.ch.id(): spec.effective_val }),
            ));
        }
        return;
    }
    out.set_puppet_live_preview = Some(None);
    if spec.key_state == ChannelKeyState::Keyed {
        out.commands.push((
            "animation.puppet.deleteKey",
            json!({ "layer": layer.id.0, "frame": frame, "pinId": spec.pin_id.0, "channel": spec.ch.id() }),
        ));
    } else {
        out.commands.push((
            "animation.puppet.setKey",
            json!({ "layer": layer.id.0, "frame": frame, "pinId": spec.pin_id.0, spec.ch.id(): spec.effective_val }),
        ));
    }
}

struct PuppetChRowCfg<'a> {
    ch: PuppetPinCh,
    speed: f32,
    suffix: &'a str,
    pin_id: PuppetPinId,
    eff_puppet: &'a LayerPuppet,
    committed_track: Option<&'a ScalarTrack>,
    stored: f32,
}

fn render_puppet_channel_row(
    ui: &mut egui::Ui,
    t: &Tokens,
    ctx: TransformRowCtx<'_>,
    cfg: PuppetChRowCfg<'_>,
    cell_w: f32,
    out: &mut LayerMotionCollect,
) {
    let TransformRowCtx { snap, layer, state } = ctx;
    let frame = snap.frame as u32;
    let key_state = cfg.committed_track.map_or(ChannelKeyState::Static, |tr| puppet_track_key_state(tr, frame));
    let (lo, hi) = cfg.ch.bounds();
    let field_w = (cell_w - 44.0 - 18.0 - 6.0).clamp(48.0, 130.0);

    ui.allocate_ui_with_layout(
        vec2(cell_w, 20.0),
        egui::Layout::left_to_right(egui::Align::Center),
        |ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            ui.add_sized(
                vec2(44.0, 20.0),
                egui::Label::new(RichText::new(tl!(cfg.ch.label())).size(11.0).color(t.text_dim)).truncate(),
            );
            let id = egui::Id::unique(("layer-motion-puppet-ch", snap.doc_id, layer.id.0, snap.frame, cfg.pin_id.0, cfg.ch.id()));
            let res = drag_f32_control(
                ui,
                t,
                DragFieldSpec {
                    id,
                    stored: cfg.stored,
                    other_stored: 0.0,
                    speed: cfg.speed,
                    range: lo..=hi,
                    decimals: 1,
                    suffix: cfg.suffix,
                    width: field_w,
                    state: key_state,
                    enabled: !layer.locked,
                },
            );
            if res.dragging {
                let v = res.value.clamp(lo, hi);
                out.set_puppet_live_preview = Some(Some(preview_puppet_pin_ch(snap, layer.id, cfg.eff_puppet, cfg.pin_id, cfg.ch, v, true)));
            } else if res.cancelled {
                out.set_puppet_live_preview = Some(None);
            } else if let Some(v) = res.committed {
                let clamped = v.clamp(lo, hi);
                if state.auto_key || key_state == ChannelKeyState::Keyed {
                    out.set_puppet_live_preview = Some(None);
                    out.commands.push((
                        "animation.puppet.setKey",
                        json!({ "layer": layer.id.0, "frame": frame, "pinId": cfg.pin_id.0, cfg.ch.id(): clamped }),
                    ));
                } else {
                    out.set_puppet_live_preview = Some(Some(preview_puppet_pin_ch(snap, layer.id, cfg.eff_puppet, cfg.pin_id, cfg.ch, clamped, false)));
                }
            }
            let effective_val = res.committed.map_or(cfg.stored, |v| v.clamp(lo, hi));
            render_puppet_channel_context_menu(
                &res.response,
                snap,
                layer,
                &PuppetChMenuSpec {
                    ch: cfg.ch,
                    pin_id: cfg.pin_id,
                    eff_puppet: cfg.eff_puppet,
                    committed_track: cfg.committed_track,
                    effective_val,
                    auto_key: state.auto_key,
                },
                out,
            );
            render_puppet_diamond_button(
                ui,
                t,
                snap,
                layer,
                PuppetDiamondSpec {
                    pin_id: cfg.pin_id,
                    ch: cfg.ch,
                    key_state,
                    effective_val,
                    just_committed: res.committed.is_some(),
                    auto_key: state.auto_key,
                },
                out,
            );
        },
    );
}

fn puppet_ik_available(eff: &LayerPuppet, pin: &PuppetPinTrack) -> bool {
    let Some((_, mid, _)) = eff.ik_chain(pin.id) else {
        return false;
    };
    !eff.pins
        .iter()
        .any(|o| o.id != pin.id && o.ik_enabled && eff.ik_chain(o.id).is_some_and(|(_, m, _)| m == mid))
}

fn render_puppet_pin_rig_controls(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &LayerMotionSnapshot,
    layer: &ActiveLayerMotionSnap,
    eff: &LayerPuppet,
    pin: &PuppetPinTrack,
    out: &mut LayerMotionCollect,
) {
    let parent_name = pin
        .parent_id
        .and_then(|pid| eff.pin(pid))
        .map_or_else(|| tl!("None").to_owned(), |p| sanitize_ascii_truncated(&p.name, 14));
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        ui.add_sized(
            vec2(54.0, 20.0),
            egui::Label::new(RichText::new(tl!("Parent")).size(11.0).color(t.text_dim)),
        );
        let combo_w = (ui.available_width() - 4.0).clamp(80.0, 160.0);
        ui.add_enabled_ui(!layer.locked, |ui| {
            craft_ui::ComboBox::from_id_salt(egui::Id::unique(("layer-motion-puppet-parent", snap.doc_id, layer.id.0, pin.id.0)))
                .width(combo_w)
                .selected_text(parent_name)
                .show_ui(ui, |ui| {
                    if ui.selectable_label(pin.parent_id.is_none(), tl!("None")).clicked() && pin.parent_id.is_some() {
                        out.set_puppet_live_preview = Some(None);
                        out.commands.push((
                            "animation.puppet.setPinProps",
                            json!({ "layer": layer.id.0, "pinId": pin.id.0, "parentId": Value::Null }),
                        ));
                    }
                    for cand in &eff.pins {
                        if cand.id == pin.id || eff.is_descendant(cand.id, pin.id) {
                            continue;
                        }
                        let label = sanitize_ascii_truncated(&cand.name, 16);
                        if ui.selectable_label(pin.parent_id == Some(cand.id), label).clicked() && pin.parent_id != Some(cand.id) {
                            out.set_puppet_live_preview = Some(None);
                            out.commands.push((
                                "animation.puppet.setPinProps",
                                json!({ "layer": layer.id.0, "pinId": pin.id.0, "parentId": cand.id.0 }),
                            ));
                        }
                    }
                });
        });
    });

    let has_parent = pin.parent_id.is_some();
    let can_ik = pin.ik_enabled || puppet_ik_available(eff, pin);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(3.0, 3.0);
        if compact_pill_button(
            ui,
            t,
            tl!("Rigid Bone"),
            has_parent && pin.rigid_bone,
            false,
            !layer.locked && has_parent,
            tl!("Keep mesh corridor rigid along the bone between parent and this pin"),
        )
        .clicked()
        {
            out.set_puppet_live_preview = Some(None);
            out.commands.push((
                "animation.puppet.setPinProps",
                json!({ "layer": layer.id.0, "pinId": pin.id.0, "rigidBone": !pin.rigid_bone }),
            ));
        }

        if compact_pill_button(
            ui,
            t,
            tl!("2-Bone IK"),
            pin.ik_enabled,
            true,
            !layer.locked && can_ik,
            tl!("Toggle analytical 2-Bone IK (disabling bakes current pose to FK)"),
        )
        .clicked()
        {
            out.set_puppet_live_preview = Some(None);
            let mut body = serde_json::Map::new();
            body.insert("layer".to_owned(), json!(layer.id.0));
            body.insert("pinId".to_owned(), json!(pin.id.0));
            body.insert("ikEnabled".to_owned(), json!(!pin.ik_enabled));
            if pin.ik_enabled {
                body.insert("bakeFrame".to_owned(), json!(snap.frame as u32));
            }
            out.commands.push(("animation.puppet.setPinProps", Value::Object(body)));
        }

        if pin.ik_enabled
            && compact_pill_button(
                ui,
                t,
                tl!("Flip Bend"),
                pin.ik_flip_bend,
                false,
                !layer.locked,
                tl!("Mirror 2-Bone IK elbow bend across the root-to-tip line"),
            )
            .clicked()
        {
            out.set_puppet_live_preview = Some(None);
            out.commands.push((
                "animation.puppet.setPinProps",
                json!({ "layer": layer.id.0, "pinId": pin.id.0, "ikFlipBend": !pin.ik_flip_bend }),
            ));
        }

        if compact_pill_button(
            ui,
            t,
            tl!("Keep Angle"),
            has_parent && pin.keep_world_angle,
            false,
            !layer.locked && has_parent,
            tl!("Hold this pin's world rotation fixed when parent bones rotate"),
        )
        .clicked()
        {
            out.set_puppet_live_preview = Some(None);
            out.commands.push((
                "animation.puppet.setPinProps",
                json!({ "layer": layer.id.0, "pinId": pin.id.0, "keepWorldAngle": !pin.keep_world_angle }),
            ));
        }
    });
}

fn render_puppet_pin_stiffness_controls(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &LayerMotionSnapshot,
    layer: &ActiveLayerMotionSnap,
    eff: &LayerPuppet,
    pin: &PuppetPinTrack,
    out: &mut LayerMotionCollect,
) {
    let field_w = (ui.available_width() - 64.0).clamp(58.0, 110.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        ui.add_sized(
            vec2(54.0, 20.0),
            egui::Label::new(RichText::new(tl!("Radius")).size(11.0).color(t.text_dim)),
        );
        let id = egui::Id::unique(("layer-motion-puppet-radius", snap.doc_id, layer.id.0, pin.id.0));
        let res = drag_f32_control(
            ui,
            t,
            DragFieldSpec {
                id,
                stored: pin.influence_radius,
                other_stored: 0.0,
                speed: 1.0,
                range: 0.0..=MAX_PUPPET_INFLUENCE_RADIUS_PX,
                decimals: 1,
                suffix: " px",
                width: field_w,
                state: ChannelKeyState::Static,
                enabled: !layer.locked,
            },
        );
        if res.dragging {
            let mut next = eff.clone();
            if let Some(p) = next.pin_mut(pin.id) {
                p.influence_radius = res.value.clamp(0.0, MAX_PUPPET_INFLUENCE_RADIUS_PX);
            }
            next.sanitize();
            out.set_puppet_live_preview = Some(Some(PuppetLivePreview {
                doc_id: snap.doc_id,
                layer_id: layer.id.0,
                frame: snap.frame,
                puppet: next,
                dragging: true,
            }));
        } else if res.cancelled {
            out.set_puppet_live_preview = Some(None);
        } else if let Some(v) = res.committed {
            out.set_puppet_live_preview = Some(None);
            out.commands.push((
                "animation.puppet.setPinProps",
                json!({ "layer": layer.id.0, "pinId": pin.id.0, "influenceRadius": v.clamp(0.0, MAX_PUPPET_INFLUENCE_RADIUS_PX) }),
            ));
        }
    });

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        ui.add_sized(
            vec2(54.0, 20.0),
            egui::Label::new(RichText::new(tl!("Softness")).size(11.0).color(t.text_dim)),
        );
        let id = egui::Id::unique(("layer-motion-puppet-softness", snap.doc_id, layer.id.0, pin.id.0));
        let res = drag_f32_control(
            ui,
            t,
            DragFieldSpec {
                id,
                stored: (pin.joint_softness * 100.0).clamp(0.0, 100.0),
                other_stored: 0.0,
                speed: 1.0,
                range: 0.0..=100.0,
                decimals: 0,
                suffix: " %",
                width: field_w,
                state: ChannelKeyState::Static,
                enabled: !layer.locked,
            },
        );
        if res.dragging {
            let mut next = eff.clone();
            if let Some(p) = next.pin_mut(pin.id) {
                p.joint_softness = (res.value / 100.0).clamp(0.0, 1.0);
            }
            next.sanitize();
            out.set_puppet_live_preview = Some(Some(PuppetLivePreview {
                doc_id: snap.doc_id,
                layer_id: layer.id.0,
                frame: snap.frame,
                puppet: next,
                dragging: true,
            }));
        } else if res.cancelled {
            out.set_puppet_live_preview = Some(None);
        } else if let Some(v) = res.committed {
            out.set_puppet_live_preview = Some(None);
            out.commands.push((
                "animation.puppet.setPinProps",
                json!({ "layer": layer.id.0, "pinId": pin.id.0, "jointSoftness": (v / 100.0).clamp(0.0, 1.0) }),
            ));
        }
    });

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        ui.add_sized(
            vec2(54.0, 20.0),
            egui::Label::new(RichText::new(tl!("Stiff")).size(11.0).color(t.text_dim)),
        )
        .on_hover_text(tl!("Freeze / stiffen triangles around this pin to resist warping (0% = soft, 100% = rigid)"));
        let id = egui::Id::unique(("layer-motion-puppet-stiffness", snap.doc_id, layer.id.0, pin.id.0));
        let res = drag_f32_control(
            ui,
            t,
            DragFieldSpec {
                id,
                stored: (pin.stiffness * 100.0).clamp(0.0, 100.0),
                other_stored: 0.0,
                speed: 1.0,
                range: 0.0..=100.0,
                decimals: 0,
                suffix: " %",
                width: field_w,
                state: ChannelKeyState::Static,
                enabled: !layer.locked,
            },
        );
        if res.dragging {
            let mut next = eff.clone();
            if let Some(p) = next.pin_mut(pin.id) {
                p.stiffness = (res.value / 100.0).clamp(0.0, 1.0);
            }
            next.sanitize();
            out.set_puppet_live_preview = Some(Some(PuppetLivePreview {
                doc_id: snap.doc_id,
                layer_id: layer.id.0,
                frame: snap.frame,
                puppet: next,
                dragging: true,
            }));
        } else if res.cancelled {
            out.set_puppet_live_preview = Some(None);
        } else if let Some(v) = res.committed {
            out.set_puppet_live_preview = Some(None);
            out.commands.push((
                "animation.puppet.setPinProps",
                json!({ "layer": layer.id.0, "pinId": pin.id.0, "stiffness": (v / 100.0).clamp(0.0, 1.0) }),
            ));
        }
    });
}

fn render_puppet_pin_inspector(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &LayerMotionSnapshot,
    layer: &ActiveLayerMotionSnap,
    state: &LayerMotionUiState,
    selected_id: PuppetPinId,
    out: &mut LayerMotionCollect,
) {
    let Some(eff) = layer.effective_puppet.as_ref() else {
        return;
    };
    let Some(pin) = eff.pin(selected_id) else {
        return;
    };
    let committed_pin = layer.committed_puppet.as_ref().and_then(|p| p.pin(pin.id));
    let f = snap.frame as f64;
    let dx = pin.dx.eval_at_f64(f, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
    let dy = pin.dy.eval_at_f64(f, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
    let rot = pin.rotate.eval_at_f64(f, 0.0, -MAX_PUPPET_ROTATION_DEG, MAX_PUPPET_ROTATION_DEG);
    let ctx = TransformRowCtx { snap, layer, state };
    let dx_cfg = PuppetChRowCfg {
        ch: PuppetPinCh::Dx,
        speed: 1.0,
        suffix: " px",
        pin_id: pin.id,
        eff_puppet: eff,
        committed_track: committed_pin.map(|p| PuppetPinCh::Dx.track(p)),
        stored: dx,
    };
    let dy_cfg = PuppetChRowCfg {
        ch: PuppetPinCh::Dy,
        speed: 1.0,
        suffix: " px",
        pin_id: pin.id,
        eff_puppet: eff,
        committed_track: committed_pin.map(|p| PuppetPinCh::Dy.track(p)),
        stored: dy,
    };

    let avail = ui.available_width();
    if avail >= 300.0 {
        let col_w = ((avail - 6.0) * 0.5).max(120.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            render_puppet_channel_row(ui, t, ctx, dx_cfg, col_w, out);
            render_puppet_channel_row(ui, t, ctx, dy_cfg, col_w, out);
        });
    } else {
        render_puppet_channel_row(ui, t, ctx, dx_cfg, avail, out);
        render_puppet_channel_row(ui, t, ctx, dy_cfg, avail, out);
    }

    render_puppet_pin_rig_controls(ui, t, snap, layer, eff, pin, out);

    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 2.0);
        let (icon_r, _) = ui.allocate_exact_size(vec2(14.0, 18.0), Sense::hover());
        crate::icons::paint(ui, icon_r, "rotate-cw", 11.0, t.text_dim);
        let mut fixed_rot = pin.fixed_rotate;
        if ui
            .add_enabled_ui(!layer.locked, |ui| crate::widgets::checkbox(ui, &mut fixed_rot, tl!("Fixed Rotate")))
            .inner
            .changed()
        {
            out.set_puppet_live_preview = Some(None);
            out.commands.push((
                "animation.puppet.setPinProps",
                json!({ "layer": layer.id.0, "pinId": pin.id.0, "fixedRotate": fixed_rot }),
            ));
        }
    });

    if pin.fixed_rotate || pin.keep_world_angle {
        render_puppet_channel_row(
            ui,
            t,
            ctx,
            PuppetChRowCfg {
                ch: PuppetPinCh::Rotate,
                speed: 0.5,
                suffix: " deg",
                pin_id: pin.id,
                eff_puppet: eff,
                committed_track: committed_pin.map(|p| PuppetPinCh::Rotate.track(p)),
                stored: rot,
            },
            avail,
            out,
        );
    }

    render_puppet_pin_stiffness_controls(ui, t, snap, layer, eff, pin, out);

    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
        ui.add_sized(
            vec2(54.0, 20.0),
            egui::Label::new(RichText::new(tl!("Depth")).size(11.0).color(t.text_dim)),
        );
        let dec_btn = ui
            .add_enabled_ui(!layer.locked && pin.depth > -MAX_PUPPET_DEPTH, |ui| {
                crate::icons::button_with_icon_size(ui, "minus", 20.0, 11.0, false, tl!("Decrease Puppet Pin Depth"))
            })
            .inner
            .on_hover_text(tl!("Send pin mesh behind (-1 depth)"));
        if dec_btn.clicked() {
            let next_depth = pin.depth.saturating_sub(1).clamp(-MAX_PUPPET_DEPTH, MAX_PUPPET_DEPTH);
            out.set_puppet_live_preview = Some(None);
            out.commands.push((
                "animation.puppet.setPinProps",
                json!({ "layer": layer.id.0, "pinId": pin.id.0, "depth": next_depth }),
            ));
        }
        ui.label(RichText::new(format!("{}", pin.depth)).size(11.0).monospace().color(t.text));
        let inc_btn = ui
            .add_enabled_ui(!layer.locked && pin.depth < MAX_PUPPET_DEPTH, |ui| {
                crate::icons::button_with_icon_size(ui, "plus", 20.0, 11.0, false, tl!("Increase Puppet Pin Depth"))
            })
            .inner
            .on_hover_text(tl!("Bring pin mesh forward (+1 depth)"));
        if inc_btn.clicked() {
            let next_depth = pin.depth.saturating_add(1).clamp(-MAX_PUPPET_DEPTH, MAX_PUPPET_DEPTH);
            out.set_puppet_live_preview = Some(None);
            out.commands.push((
                "animation.puppet.setPinProps",
                json!({ "layer": layer.id.0, "pinId": pin.id.0, "depth": next_depth }),
            ));
        }
        let has_keys = layer.committed_puppet.as_ref().is_some_and(LayerPuppet::has_any_keys);
        if compact_pill_button(
            ui,
            t,
            tl!("Reset Keys"),
            false,
            false,
            !layer.locked && has_keys,
            tl!("Clear all puppet animation keys while keeping rest pins"),
        )
        .clicked()
        {
            out.set_puppet_live_preview = Some(None);
            out.commands.push((
                "animation.puppet.clear",
                json!({ "layer": layer.id.0, "scope": "keys" }),
            ));
        }
    });
}

fn render_puppet_bake_row(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &LayerMotionSnapshot,
    layer: &ActiveLayerMotionSnap,
    out: &mut LayerMotionCollect,
) {
    if !layer.is_raster {
        return;
    }
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
        let can_bake = !layer.locked && layer.has_active_puppet;
        if compact_pill_button(
            ui,
            t,
            tl!("Bake Frame"),
            false,
            false,
            can_bake,
            tl!("Bake current frame's Puppet Warp into layer pixels"),
        )
        .clicked()
        {
            out.set_puppet_live_preview = Some(None);
            out.commands.push((
                "animation.puppet.bake",
                json!({ "layer": layer.id.0, "allFrames": false }),
            ));
        }
        if compact_pill_button(
            ui,
            t,
            tl!("Bake All"),
            false,
            false,
            can_bake && snap.has_timeline,
            tl!("Bake Puppet Warp across all timeline frames (deduplicating holds)"),
        )
        .clicked()
        {
            out.set_puppet_live_preview = Some(None);
            out.commands.push((
                "animation.puppet.bake",
                json!({ "layer": layer.id.0, "allFrames": true }),
            ));
        }
    });
}

fn render_puppet_section(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &LayerMotionSnapshot,
    layer: &ActiveLayerMotionSnap,
    state: &LayerMotionUiState,
    out: &mut LayerMotionCollect,
) {
    let pin_count = layer.effective_puppet.as_ref().map_or(0, |p| p.pins.len());
    let title = if pin_count > 0 {
        format!("{} ({pin_count})", tl!("Puppet Warp"))
    } else {
        tl!("Puppet Warp").to_owned()
    };
    egui::CollapsingHeader::new(RichText::new(title).size(11.0).strong().color(t.text))
        .id_salt(egui::Id::unique("layer-motion-puppet-section"))
        .default_open(layer.has_puppet || state.puppet_edit_on_canvas)
        .show(ui, |ui| {
            if !layer.is_surface_backed {
                ui.label(RichText::new(tl!("Puppet Warp requires a raster/image layer.")).size(10.5).color(t.text_dim));
                return;
            }
            render_puppet_action_row(ui, t, snap, layer, state, out);
            let Some(eff) = layer.effective_puppet.as_ref().filter(|p| !p.pins.is_empty()) else {
                return;
            };
            ui.add_space(2.0);
            render_puppet_rig_settings(ui, t, snap, layer, eff, out);
            ui.add_space(2.0);
            let selected_pin = state
                .selected_puppet_pin
                .and_then(|raw| eff.pin(PuppetPinId(raw)))
                .or_else(|| eff.pins.first());
            if let Some(pin) = selected_pin {
                let pin_id = pin.id;
                render_puppet_pin_selector(ui, t, layer, eff, pin_id, out);
                render_puppet_pin_inspector(ui, t, snap, layer, state, pin_id, out);
            }
            ui.add_space(2.0);
            render_puppet_bake_row(ui, t, snap, layer, out);
        });
}

pub(crate) fn set_puppet_edit_on_canvas(app: &mut PhotocraftApp, enabled: bool) {
    if enabled {
        let tl = &mut app.ui.timeline;
        tl.layer_motion_ui.puppet_edit_on_canvas = true;
        tl.layer_motion_ui.edit_on_canvas = false;
        tl.layer_motion_gizmo_drag = None;
        tl.motion_path_drag = None;
        tl.layer_motion_banner_rect = None;
        tl.camera_edit_on_canvas = false;
        tl.camera_drag = None;
        tl.camera_drag_to_frame = false;
        tl.camera_frame_box_drag = None;
        tl.anim_fx_ui.pin_brush_active = false;
        tl.anim_fx_pin_stroke = None;
        tl.anim_fx_gizmo_drag = None;
        tl.onion.shift_trace_editing = false;
    } else {
        app.ui.timeline.layer_motion_ui.puppet_edit_on_canvas = false;
        app.ui.timeline.puppet_pin_drag = None;
        app.ui.timeline.puppet_banner_rect = None;
    }
}

pub(crate) fn set_edit_on_canvas(app: &mut PhotocraftApp, enabled: bool) {
    if enabled {
        let tl = &mut app.ui.timeline;
        tl.layer_motion_ui.edit_on_canvas = true;
        tl.layer_motion_ui.puppet_edit_on_canvas = false;
        tl.puppet_pin_drag = None;
        tl.puppet_banner_rect = None;
        tl.layer_motion_ui.rest_pose = false;
        tl.camera_edit_on_canvas = false;
        tl.camera_drag = None;
        tl.camera_drag_to_frame = false;
        tl.camera_frame_box_drag = None;
        tl.anim_fx_ui.pin_brush_active = false;
        tl.anim_fx_pin_stroke = None;
        tl.anim_fx_gizmo_drag = None;
        tl.onion.shift_trace_editing = false;
    } else {
        app.ui.timeline.layer_motion_ui.edit_on_canvas = false;
        app.ui.timeline.layer_motion_gizmo_drag = None;
        app.ui.timeline.layer_motion_banner_rect = None;
    }
}

pub(crate) fn set_rest_pose(app: &mut PhotocraftApp, enabled: bool) {
    app.ui.timeline.layer_motion_ui.rest_pose = enabled;
    if enabled {
        app.ui.timeline.layer_motion_ui.edit_on_canvas = false;
        app.ui.timeline.layer_motion_gizmo_drag = None;
        app.ui.timeline.motion_path_drag = None;
        app.ui.timeline.layer_motion_banner_rect = None;
        app.ui.timeline.puppet_pin_drag = None;
    }
}

fn apply_collect(app: &mut PhotocraftApp, ctx: &egui::Context, out: LayerMotionCollect) {
    let any_applied = out.set_auto_key.is_some()
        || out.set_scale_linked.is_some()
        || out.set_show_motion_path.is_some()
        || out.set_motion_path_range.is_some()
        || out.set_edit_on_canvas.is_some()
        || out.set_rest_pose.is_some()
        || out.set_live_preview.is_some()
        || out.set_puppet_edit_on_canvas.is_some()
        || out.set_selected_puppet_pin.is_some()
        || out.set_puppet_live_preview.is_some()
        || out.set_puppet_auto_chain.is_some()
        || out.set_copied_puppet_pose.is_some()
        || out.open_graph.is_some()
        || !out.commands.is_empty();
    if let Some(v) = out.set_puppet_auto_chain {
        app.ui.timeline.layer_motion_ui.puppet_auto_chain = v;
    }
    if let Some(pose) = out.set_copied_puppet_pose {
        app.ui.timeline.layer_motion_ui.copied_puppet_pose = pose;
    }
    if let Some(v) = out.set_auto_key {
        app.ui.timeline.layer_motion_ui.auto_key = v;
        if v {
            app.ui.timeline.layer_motion_live_preview = None;
            app.ui.timeline.puppet_live_preview = None;
        }
    }
    if let Some(v) = out.set_scale_linked {
        app.ui.timeline.layer_motion_ui.scale_linked = v;
    }
    if let Some(v) = out.set_show_motion_path {
        app.ui.timeline.layer_motion_ui.show_motion_path = v;
        if !v {
            app.ui.timeline.motion_path_drag = None;
            app.ui.timeline.layer_motion_ui.selected_path_key_frame = None;
        }
    }
    if let Some(r) = out.set_motion_path_range {
        app.ui.timeline.layer_motion_ui.motion_path_range = r;
    }
    if let Some(v) = out.set_edit_on_canvas {
        set_edit_on_canvas(app, v);
    }
    if let Some(v) = out.set_rest_pose {
        set_rest_pose(app, v);
    }
    if let Some(v) = out.set_puppet_edit_on_canvas {
        set_puppet_edit_on_canvas(app, v);
    }
    if let Some(pin) = out.set_selected_puppet_pin {
        app.ui.timeline.layer_motion_ui.selected_puppet_pin = pin;
    }
    if let Some(preview) = out.set_live_preview {
        app.ui.timeline.layer_motion_live_preview = preview;
    }
    let has_puppet_cmd = out.commands.iter().any(|(cmd, _)| cmd.starts_with("animation.puppet."));
    if has_puppet_cmd && out.set_puppet_live_preview.is_none() {
        app.ui.timeline.puppet_live_preview = None;
    }
    if let Some(preview) = out.set_puppet_live_preview {
        app.ui.timeline.puppet_live_preview = preview;
    }
    if let Some((lid, ch)) = out.open_graph {
        crate::panels::timeline_ui::focus_layer_graph(app, ctx, lid, ch);
    }
    for (cmd, params) in out.commands {
        if let Err(err) = app.run(cmd, params) {
            app.ui.status = err;
            app.ui.status_error = true;
        }
    }
    if any_applied {
        ctx.request_repaint();
    }
}

/// Renders the dockable/floatable `Layer Motion` panel body (`window.panel.layerMotion`).
pub(crate) fn layer_motion_panel_body(app: &mut PhotocraftApp, ui: &mut egui::Ui) {
    let t = Tokens::get(ui.ctx());
    let snap = build_snapshot(app);
    let ui_state = app.ui.timeline.layer_motion_ui.clone();
    let mut out = LayerMotionCollect::default();

    egui::Frame::NONE.inner_margin(egui::Margin::same(6)).show(ui, |ui| {
        egui::ScrollArea::vertical()
            .id_salt(egui::Id::unique("layer-motion-scroll"))
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 4.0;
                let Some(snap) = snap.as_ref() else {
                    ui.label(RichText::new(tl!("No open document.")).size(11.0).color(t.text_dim));
                    return;
                };
                let Some(layer) = snap.active_layer.as_ref() else {
                    ui.label(RichText::new(tl!("Select a layer to edit Layer Motion.")).size(11.0).color(t.text_dim));
                    return;
                };
                render_header_bar(ui, &t, layer, &mut out);
                ui.separator();
                render_key_stepper_bar(ui, &t, snap, layer, &ui_state, &mut out);
                render_motion_path_and_orient_bar(ui, &t, snap, layer, &ui_state, &mut out);
                if layer.empty_video_frame {
                    render_empty_video_frame_notice(ui, &t, layer, &mut out);
                }
                ui.separator();
                render_transform_rows(ui, &t, snap, layer, &ui_state, &mut out);
                finalize_key_all_request(snap, layer, &mut out);
                ui.separator();
                render_pivot_section(ui, &t, snap, layer, &mut out);
                ui.separator();
                render_puppet_section(ui, &t, snap, layer, &ui_state, &mut out);
                if layer.effective.has_fx_keys() {
                    ui.separator();
                    render_keyed_fx_section(ui, &t, snap, layer, &ui_state, &mut out);
                }
            });
    });

    apply_collect(app, ui.ctx(), out);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer_motion_ui_state_defaults_and_serde_round_trip() {
        let def = LayerMotionUiState::default();
        assert!(def.auto_key);
        assert!(def.scale_linked);
        assert!(!def.show_motion_path);
        assert_eq!(def.motion_path_range, MotionPathRange::Window30);
        assert_eq!(def.selected_path_key_frame, None);
        assert!(!def.rest_pose);
        assert!(!def.edit_on_canvas);
        assert!(!def.puppet_edit_on_canvas);
        assert_eq!(def.selected_puppet_pin, None);

        let from_empty: LayerMotionUiState = serde_json::from_str("{}").expect("empty JSON defaults");
        assert_eq!(from_empty, def);

        let modified = LayerMotionUiState {
            auto_key: false,
            scale_linked: false,
            show_motion_path: true,
            motion_path_range: MotionPathRange::WorkArea,
            selected_path_key_frame: Some(12),
            rest_pose: true,
            edit_on_canvas: true,
            puppet_edit_on_canvas: true,
            selected_puppet_pin: Some(3),
            puppet_auto_chain: true,
            copied_puppet_pose: Some(vec![(1, 5.0, -3.0, 15.0)]),
        };
        let encoded = serde_json::to_string(&modified).expect("serialize LayerMotionUiState");
        let decoded: LayerMotionUiState = serde_json::from_str(&encoded).expect("deserialize LayerMotionUiState");
        assert!(!decoded.auto_key);
        assert!(!decoded.scale_linked);
        assert!(decoded.show_motion_path);
        assert_eq!(decoded.motion_path_range, MotionPathRange::WorkArea);
        assert_eq!(decoded.selected_path_key_frame, None, "transient selected_path_key_frame must not persist");
        assert!(!decoded.rest_pose, "transient rest_pose must not persist across serde round-trip");
        assert!(!decoded.edit_on_canvas, "transient edit_on_canvas must not persist across serde round-trip");
        assert!(!decoded.puppet_edit_on_canvas, "transient puppet_edit_on_canvas must not persist across serde round-trip");
        assert_eq!(decoded.selected_puppet_pin, None, "transient selected_puppet_pin must not persist across serde round-trip");
    }

    #[test]
    fn layer_motion_docking_opens_toggles_and_closes() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        assert!(!app.ui.panels.layer_motion);

        let _ = crate::panel_docking::command(&mut app, "window.panel.layerMotion", &json!({})).expect("open Layer Motion");
        assert!(app.ui.panels.layer_motion);
        assert_eq!(crate::panel_docking::checked(&app, "window.panel.layerMotion"), Some(true));

        let _ = crate::panel_docking::command(&mut app, "window.panel.layerMotion", &json!({})).expect("toggle close Layer Motion");
        assert!(!app.ui.panels.layer_motion);
        assert_eq!(crate::panel_docking::checked(&app, "window.panel.layerMotion"), Some(false));

        let _ = crate::panel_docking::command(&mut app, "window.panel.layerMotion", &json!({ "show": true })).expect("re-open Layer Motion");
        assert!(app.ui.panels.layer_motion);
        assert_eq!(crate::panel_docking::checked(&app, "window.panel.layerMotion"), Some(true));

        let _ = crate::panel_docking::command(&mut app, "window.panel.layerMotion", &json!({ "show": false })).expect("close Layer Motion");
        assert!(!app.ui.panels.layer_motion);
        assert_eq!(crate::panel_docking::checked(&app, "window.panel.layerMotion"), Some(false));
    }

    #[test]
    fn layer_motion_live_preview_and_rest_pose_apply_in_display_doc_and_clear_on_escape() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({ "width": 64, "height": 64 })).expect("new doc");
        let _ = crate::panel_docking::command(&mut app, "window.panel.layerMotion", &json!({ "show": true })).expect("open Layer Motion");

        let (doc_id, layer_id, committed_arc, undo_before) = {
            let st = app.session.active().expect("active doc");
            let lid = st.active_layer.expect("active layer");
            (st.doc.id.0, lid.0, st.doc.clone(), st.history.entries().len())
        };

        let mut motion = LayerMotion::default();
        motion.set_key(
            AnimChannelId::PosX,
            ScalarKey { frame: 0, value: 42.0, interp: CameraInterp::Linear, breakdown: false },
        );
        app.ui.timeline.layer_motion_live_preview = Some(LayerMotionLivePreview {
            doc_id,
            layer_id,
            frame: 0,
            motion,
            dragging: false,
        });

        let (preview_doc, preview_key) = crate::canvas::display_doc(&mut app, 0);
        assert_ne!(preview_key, 0, "live motion preview must produce a non-zero preview key");
        let preview_pose = preview_doc
            .layer(LayerId(layer_id))
            .expect("layer in preview")
            .anim_motion
            .as_deref()
            .expect("anim_motion in preview")
            .eval_transform_at(0, 0.0);
        assert!((preview_pose.pos_x - 42.0).abs() < 1e-4);

        let st_after = app.session.active().expect("active doc");
        assert!(st_after.doc.layer(LayerId(layer_id)).expect("layer").anim_motion.is_none());
        assert_eq!(st_after.history.entries().len(), undo_before);

        let ctx = egui::Context::default();
        PhotocraftApp::setup_context(&ctx, crate::theme::ThemeKind::ALL[0]);
        let esc_event = egui::Event::Key {
            key: egui::Key::Escape,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        };
        let mut escaped = false;
        let _ = ctx.run_ui(egui::RawInput { events: vec![esc_event.clone()], ..Default::default() }, |_| {
            escaped = crate::panels::timeline_ui::handle_timeline_escape(&mut app, &ctx);
        });
        assert!(escaped, "Escape must cancel active layer_motion_live_preview");
        assert!(app.ui.timeline.layer_motion_live_preview.is_none());

        let (restored_doc, restored_key) = crate::canvas::display_doc(&mut app, 0);
        assert_eq!(restored_key, 0);
        assert!(std::sync::Arc::ptr_eq(&restored_doc, &committed_arc));

        // Now commit a real motion key and verify Rest Pose flattens display_doc and paint xform, then clears on Esc.
        app.run("animation.motion.setKey", json!({ "layer": layer_id, "frame": 0, "channel": "posX", "value": 30.0 }))
            .expect("commit posX key");
        let target = json!("pixels");
        assert!(
            crate::canvas::anim_fx_overlay::test_active_layer_paint_xform(&app, &target).is_some(),
            "committed motion should produce a non-identity paint xform"
        );

        app.ui.timeline.layer_motion_ui.rest_pose = true;
        let (rest_doc, rest_key) = crate::canvas::display_doc(&mut app, 0);
        assert_ne!(rest_key, 0, "Rest Pose must produce a non-zero preview key");
        assert!(
            !rest_doc
                .layer(LayerId(layer_id))
                .expect("layer in rest_doc")
                .anim_motion
                .as_deref()
                .expect("motion in rest_doc")
                .enabled,
            "Rest Pose must disable anim_motion.enabled in display_doc"
        );
        assert!(
            crate::canvas::anim_fx_overlay::test_active_layer_paint_xform(&app, &target).is_none(),
            "Rest Pose must make active_layer_paint_xform return None"
        );

        let mut rest_escaped = false;
        let _ = ctx.run_ui(egui::RawInput { events: vec![esc_event], ..Default::default() }, |_| {
            rest_escaped = crate::panels::timeline_ui::handle_timeline_escape(&mut app, &ctx);
        });
        assert!(rest_escaped, "Escape must turn off Rest Pose");
        assert!(!app.ui.timeline.layer_motion_ui.rest_pose);
    }

    #[test]
    fn layer_motion_key_all_and_linked_scale_commit_atomically() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({ "width": 64, "height": 64 })).expect("new doc");
        app.run("timeline.create", json!({ "duration": 12, "fps": 24.0 })).expect("timeline");
        app.run("timeline.setFrame", json!({ "frame": 3 })).expect("seek frame 3");

        let undo_before = app.session.active().expect("doc").history.entries().len();
        let snap = build_snapshot(&app).expect("snap");
        let layer = snap.active_layer.expect("active layer");
        app.run("animation.motion.setKey", key_all_payload(&layer, snap.frame)).expect("key all");

        let st = app.session.active().expect("doc");
        assert_eq!(st.history.entries().len(), undo_before + 1, "Key All must create exactly 1 Undo step");
        let motion = st.doc.layer(layer.id).expect("layer").anim_motion.as_deref().expect("motion");
        for ch in AnimChannelId::TRANSFORM_CHANNELS {
            assert!(
                motion.track(ch).and_then(|tr| tr.key_at(3)).is_some(),
                "Key All must author channel {} on frame 3",
                ch.id()
            );
        }

        // Verify linked scale preserves aspect ratio and clamps safely within bounds.
        assert!((compute_linked_scale(1.0, 2.0, 0.5) - 1.0).abs() < 1e-5);
        assert!((compute_linked_scale(2.0, 1.0, 4.0) - 2.0).abs() < 1e-5);
        assert_eq!(compute_linked_scale(1.0, MAX_MOTION_SCALE, 2.0), MAX_MOTION_SCALE);
        assert_eq!(compute_linked_scale(1.0, MIN_MOTION_SCALE, 0.5), MIN_MOTION_SCALE);
        assert_eq!(compute_linked_scale(0.0, 1.5, 2.0), 1.5);
    }

    fn collect_rendered_texts(ctx: &egui::Context, app: &mut PhotocraftApp) -> Vec<String> {
        let mut texts = Vec::new();
        let out = ctx.run_ui(egui::RawInput::default(), |ui| {
            egui::CentralPanel::default().show(ui, |ui| {
                layer_motion_panel_body(app, ui);
            });
        });
        fn gather(shape: &egui::Shape, out: &mut Vec<String>) {
            match shape {
                egui::Shape::Text(t) => out.push(t.galley.text().to_owned()),
                egui::Shape::Vec(v) => {
                    for s in v {
                        gather(s, out);
                    }
                }
                _ => {}
            }
        }
        for clipped in &out.shapes {
            gather(&clipped.shape, &mut texts);
        }
        texts
    }

    fn pos_x_row_cfg(stored_raw: f32) -> TransformRowCfg<'static> {
        TransformRowCfg {
            ch: AnimChannelId::PosX,
            label: "Pos X",
            stored_raw,
            reset_raw: 0.0,
            display_scale: 1.0,
            speed: 1.0,
            display_range: -MAX_MOTION_OFFSET_PX..=MAX_MOTION_OFFSET_PX,
            decimals: 1,
            suffix: " px",
            paired_scale: None,
            show_link_toggle: false,
        }
    }

    fn fake_committed_drag(ctx: &egui::Context, baseline: f32, committed: f32) -> DragF32Result {
        let mut resp = None;
        let _ = ctx.run_ui(egui::RawInput::default(), |ui| {
            egui::CentralPanel::default().show(ui, |ui| {
                resp = Some(ui.allocate_response(vec2(10.0, 10.0), Sense::click()));
            });
        });
        DragF32Result {
            value: committed,
            baseline,
            other_baseline: 0.0,
            dragging: false,
            cancelled: false,
            committed: Some(committed),
            response: resp.expect("response"),
        }
    }

    #[test]
    fn typing_value_then_clicking_diamond_or_key_all_commits_new_value_atomically() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({ "width": 64, "height": 64, "background": "transparent" })).expect("new doc");
        app.run("timeline.create", json!({ "duration": 20, "fps": 24.0 })).expect("timeline");
        let lid = LayerId(
            app.run("layer.videoLayers.newBlankVideoLayer", json!({}))
                .expect("video layer")["layer"]
                .as_u64()
                .expect("layer id"),
        );

        // Paint on F1 (frame 0) so F1 is drawn and F2..F20 are empty slots.
        app.run("select.rect", json!({ "x": 8, "y": 8, "width": 16, "height": 16 })).expect("select");
        app.run("edit.fill", json!({ "color": "#ff0000" })).expect("fill");
        app.run("select.deselect", json!({})).expect("deselect");

        let ctx = egui::Context::default();
        PhotocraftApp::setup_context(&ctx, crate::theme::ThemeKind::ALL[0]);

        // Before first key: renders "(No keys yet)" instead of disabled Enabled checkbox.
        let texts_before = collect_rendered_texts(&ctx, &mut app);
        assert!(
            texts_before.iter().any(|s| s.contains("(No keys yet)")),
            "panel must show (No keys yet) before first key; got {texts_before:?}"
        );
        assert!(
            !texts_before.iter().any(|s| s == "Enabled"),
            "Enabled checkbox must be hidden before first key"
        );

        // Case 1: Auto-Key OFF + type new Pos X (45.0) + click Pos X Diamond in same frame -> commits 45.0 in 1 Undo step.
        app.ui.timeline.layer_motion_ui.auto_key = false;
        let undo_before_1 = app.session.active().expect("doc").history.entries().len();
        let snap1 = build_snapshot(&app).expect("snap1");
        let layer1 = snap1.active_layer.as_ref().expect("layer1");
        let mut out1 = LayerMotionCollect::default();
        let res1 = fake_committed_drag(&ctx, 0.0, 45.0);
        handle_transform_drag_result(&snap1, layer1, &pos_x_row_cfg(0.0), &res1, &app.ui.timeline.layer_motion_ui, ChannelKeyState::Static, &mut out1);
        apply_diamond_key_click(&snap1, layer1, AnimChannelId::PosX, 45.0, true, false, &mut out1);
        apply_collect(&mut app, &ctx, out1);

        let st1 = app.session.active().expect("doc");
        assert_eq!(st1.history.entries().len(), undo_before_1 + 1, "Case 1 must commit 1 Undo step");
        assert!(app.ui.timeline.layer_motion_live_preview.is_none(), "Case 1 must clear live preview");
        let key1 = st1.doc.layer(lid).expect("layer").anim_motion.as_deref().expect("motion").track(AnimChannelId::PosX).expect("track").key_at(0).expect("key at F1");
        assert!((key1.value - 45.0).abs() < 1e-4, "Case 1 must commit new value 45.0, got {}", key1.value);

        // Case 2: Auto-Key ON on already-keyed F1 + type new Pos X (88.0) + click Diamond -> updates to 88.0, does NOT delete key.
        app.ui.timeline.layer_motion_ui.auto_key = true;
        let undo_before_2 = app.session.active().expect("doc").history.entries().len();
        let snap2 = build_snapshot(&app).expect("snap2");
        let layer2 = snap2.active_layer.as_ref().expect("layer2");
        let mut out2 = LayerMotionCollect::default();
        let res2 = fake_committed_drag(&ctx, 45.0, 88.0);
        handle_transform_drag_result(&snap2, layer2, &pos_x_row_cfg(45.0), &res2, &app.ui.timeline.layer_motion_ui, ChannelKeyState::Keyed, &mut out2);
        apply_diamond_key_click(&snap2, layer2, AnimChannelId::PosX, 88.0, true, true, &mut out2);
        apply_collect(&mut app, &ctx, out2);

        let st2 = app.session.active().expect("doc");
        assert_eq!(st2.history.entries().len(), undo_before_2 + 1, "Case 2 must commit 1 Undo step");
        let key2 = st2.doc.layer(lid).expect("layer").anim_motion.as_deref().expect("motion").track(AnimChannelId::PosX).expect("track").key_at(0).expect("key must not be deleted");
        assert!((key2.value - 88.0).abs() < 1e-4, "Case 2 must update key to 88.0, got {}", key2.value);

        // Case 3: Same-frame typed Pos X (120.0) + Key All -> commits all 7 channels with posX == 120.0 in 1 Undo step.
        app.run("timeline.setFrame", json!({ "frame": 19 })).expect("jump to F20");
        let undo_before_3 = app.session.active().expect("doc").history.entries().len();
        let snap3 = build_snapshot(&app).expect("snap3");
        let layer3 = snap3.active_layer.as_ref().expect("layer3");
        let mut out3 = LayerMotionCollect { key_all_requested: true, ..Default::default() };
        let res3 = fake_committed_drag(&ctx, 88.0, 120.0);
        handle_transform_drag_result(&snap3, layer3, &pos_x_row_cfg(88.0), &res3, &app.ui.timeline.layer_motion_ui, ChannelKeyState::InBetween, &mut out3);
        finalize_key_all_request(&snap3, layer3, &mut out3);
        apply_collect(&mut app, &ctx, out3);

        let st3 = app.session.active().expect("doc");
        assert_eq!(st3.history.entries().len(), undo_before_3 + 1, "Case 3 Key All + typed value must commit in 1 Undo step");
        let motion3 = st3.doc.layer(lid).expect("layer").anim_motion.as_deref().expect("motion");
        for ch in AnimChannelId::TRANSFORM_CHANNELS {
            assert!(motion3.track(ch).and_then(|tr| tr.key_at(19)).is_some(), "Key All must author {} at F20", ch.id());
        }
        let pos_x_f20 = motion3.track(AnimChannelId::PosX).expect("posX").key_at(19).expect("F20 key").value;
        assert!((pos_x_f20 - 120.0).abs() < 1e-4, "Key All must include same-frame typed posX 120.0, got {pos_x_f20}");

        // Empty video frame detection on F20 + Hold F1 -> F20 extends in-place without growing timeline duration.
        let snap_empty = build_snapshot(&app).expect("snap_empty");
        let layer_empty = snap_empty.active_layer.as_ref().expect("layer_empty");
        assert!(layer_empty.empty_video_frame, "F20 must be detected as an empty video frame");
        assert_eq!(layer_empty.holdable_prev_tail, Some(0), "F1 (index 0) must be the holdable previous cel tail");
        let texts_empty = collect_rendered_texts(&ctx, &mut app);
        assert!(
            texts_empty.iter().any(|s| s.contains("Hold F1 -> F20")),
            "empty video frame notice must offer Hold F1 -> F20; got {texts_empty:?}"
        );

        let dur_before = app.session.active().expect("doc").doc.timeline.as_ref().expect("tl").duration;
        let undo_before_hold = app.session.active().expect("doc").history.entries().len();
        app.run("animation.cel.stretch", json!({ "frame": 0, "delta": 19 })).expect("stretch F1 -> F20");

        let st_held = app.session.active().expect("doc");
        assert_eq!(st_held.history.entries().len(), undo_before_hold + 1, "Hold F1 -> F20 must be 1 atomic Undo step");
        assert_eq!(st_held.doc.timeline.as_ref().expect("tl").duration, dur_before, "in-place Hold must not grow timeline duration");
        let v_held = st_held.doc.layer(lid).expect("layer").video.as_ref().expect("video");
        assert_eq!(v_held.len(), dur_before, "in-place Hold must not grow video exposure length");
        assert_eq!(v_held.cel_at(0), v_held.cel_at(19), "F20 must now hold F1's drawing");
        let snap_after_hold = build_snapshot(&app).expect("snap_after_hold");
        assert!(!snap_after_hold.active_layer.expect("layer").empty_video_frame, "F20 must no longer report empty after Hold");
    }

    #[test]
    fn puppet_warp_section_renders_at_220px_and_commits_settings_keys_and_bake() {
        use egui_kittest::kittest::Queryable;

        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({ "width": 96, "height": 64, "background": "transparent" })).expect("new doc");
        app.run("timeline.create", json!({ "duration": 6, "fps": 12.0 })).expect("timeline");
        let lid = app.session.active().expect("doc").active_layer.expect("layer");

        // Paint a bar and attach an animated puppet rig (no anim_motion / no anim_fx).
        app.run("select.rect", json!({ "x": 16, "y": 24, "width": 60, "height": 16 })).expect("select");
        app.run("edit.fill", json!({ "color": "#ff0000" })).expect("fill");
        app.run("select.deselect", json!({})).expect("deselect");
        app.run("animation.puppet.addPin", json!({ "layer": lid.0, "x": 22.0, "y": 32.0, "name": "Root" })).expect("pin 1");
        app.run("animation.puppet.addPin", json!({ "layer": lid.0, "x": 70.0, "y": 32.0, "name": "Tip", "fixedRotate": true }))
            .expect("pin 2");

        let snap = build_snapshot(&app).expect("snap");
        let layer_snap = snap.active_layer.as_ref().expect("layer snap");
        assert!(!layer_snap.has_active_self && !layer_snap.has_ancestor_motion && !layer_snap.has_active_warp_fx);
        assert!(layer_snap.has_active_puppet, "active puppet rig must be detected");
        assert!(layer_snap.can_rest_pose(), "can_rest_pose() must be true when only anim_puppet is active");

        // Render layer_motion_panel_body at 220x640 via egui_kittest::Harness.
        let mut h = egui_kittest::Harness::builder().with_size(vec2(220.0, 640.0)).build_ui_state(
            |ui, app: &mut PhotocraftApp| {
                if ui.ctx().fonts(|f| f.families().contains(&egui::FontFamily::Name("medium".into()))) {
                    layer_motion_panel_body(app, ui);
                }
            },
            app,
        );
        PhotocraftApp::setup_context(&h.ctx, crate::theme::ThemeKind::ALL[0]);
        h.run_steps(3);

        assert!(h.query_by_label_contains("Puppet Warp").is_some(), "Puppet Warp header must render at 220px");
        assert!(h.query_by_label("Edit Pins").is_some(), "Edit Pins pill must render at 220px");
        assert!(h.query_by_label("Key Pins").is_some(), "Key Pins pill must render at 220px");
        assert!(h.query_by_label("Rigid").is_some(), "Rigid mode chip must render at 220px");
        assert!(h.query_by_label("Bake Frame").is_some(), "Bake Frame button must render at 220px");
        assert!(h.query_by_label("Bake All").is_some(), "Bake All button must render at 220px");

        // Verify settings, batch Key Pins, and Bake Frame / Bake All commit cleanly.
        let ctx = h.ctx.clone();
        let app = h.state_mut();
        let mut out = LayerMotionCollect::default();
        out.commands.push(("animation.puppet.setSettings", json!({ "layer": lid.0, "mode": "rigid" })));
        let eff = build_snapshot(app).expect("snap").active_layer.expect("layer").effective_puppet.expect("eff");
        out.commands.push(("animation.puppet.setKey", puppet_key_pins_payload(lid, 0, &eff)));
        apply_collect(app, &ctx, out);

        let rig = app.session.active().expect("doc").doc.layer(lid).expect("layer").anim_puppet.as_deref().expect("rig");
        assert_eq!(rig.mode, AnimPuppetMode::Rigid);
        assert!(rig.pin(PuppetPinId(1)).expect("p1").dx.key_at(0).is_some());
        assert!(rig.pin(PuppetPinId(2)).expect("p2").rotate.key_at(0).is_some());

        app.run("animation.puppet.bake", json!({ "layer": lid.0, "allFrames": false })).expect("bake frame");
        assert!(app.session.active().expect("doc").doc.layer(lid).expect("layer").anim_puppet.is_none());
        app.run("edit.undo", json!({})).expect("undo bake frame");
        app.run("animation.puppet.bake", json!({ "layer": lid.0, "allFrames": true })).expect("bake all");
        assert!(app.session.active().expect("doc").doc.layer(lid).expect("layer").video.is_some());
    }

    #[test]
    fn layer_motion_responsive_layout_never_wraps_rest_pose_or_clips_diamonds() {
        use egui_kittest::kittest::Queryable;

        let make_app = || {
            let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
            app.run("file.new", json!({ "width": 64, "height": 64 })).expect("new doc");
            app.run("timeline.create", json!({ "duration": 12, "fps": 24.0 })).expect("timeline");
            app
        };

        let mut narrow = egui_kittest::Harness::builder().with_size(vec2(205.0, 640.0)).build_ui_state(
            |ui, app: &mut PhotocraftApp| {
                if ui.ctx().fonts(|f| f.families().contains(&egui::FontFamily::Name("medium".into()))) {
                    layer_motion_panel_body(app, ui);
                }
            },
            make_app(),
        );
        PhotocraftApp::setup_context(&narrow.ctx, crate::theme::ThemeKind::ALL[0]);
        narrow.run_steps(3);

        let rest_rect = narrow.get_by_label("Rest Pose").rect();
        assert!(
            rest_rect.height() <= 28.0,
            "Rest Pose pill must not wrap vertically at 205px, got height {}",
            rest_rect.height()
        );
        for ch in AnimChannelId::TRANSFORM_CHANNELS {
            let label = format!("Toggle key {}", ch.label());
            let d_rect = narrow.get_by_label(&label).rect();
            assert!(
                d_rect.right() <= 205.0,
                "{label} diamond must not clip past 205px, got max_x={}",
                d_rect.right()
            );
        }

        let mut wide = egui_kittest::Harness::builder().with_size(vec2(380.0, 640.0)).build_ui_state(
            |ui, app: &mut PhotocraftApp| {
                if ui.ctx().fonts(|f| f.families().contains(&egui::FontFamily::Name("medium".into()))) {
                    layer_motion_panel_body(app, ui);
                }
            },
            make_app(),
        );
        PhotocraftApp::setup_context(&wide.ctx, crate::theme::ThemeKind::ALL[0]);
        wide.run_steps(3);

        let pos_x_cy = wide.get_by_label("Toggle key Pos X").rect().center().y;
        let pos_y_cy = wide.get_by_label("Toggle key Pos Y").rect().center().y;
        assert!(
            (pos_x_cy - pos_y_cy).abs() <= 4.0,
            "Pos X and Pos Y diamonds must share a horizontal row at 380px (pos_x_cy={pos_x_cy}, pos_y_cy={pos_y_cy})"
        );
    }

    #[test]
    fn layer_motion_header_and_large_frame_stepper_never_clip() {
        use egui_kittest::kittest::Queryable;

        let make_app = || {
            let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
            app.run("file.new", json!({ "width": 64, "height": 64 })).expect("new doc");
            app.run("layer.add", json!({ "name": "VeryLongCharacterArmLayerName_01" })).expect("named layer");
            app.run("timeline.create", json!({ "duration": 36600, "fps": 24.0 })).expect("timeline");
            app.run("timeline.setFrame", json!({ "frame": 36503 })).expect("seek frame 36503");
            app
        };

        let mut narrow = egui_kittest::Harness::builder().with_size(vec2(205.0, 640.0)).build_ui_state(
            |ui, app: &mut PhotocraftApp| {
                if ui.ctx().fonts(|f| f.families().contains(&egui::FontFamily::Name("medium".into()))) {
                    layer_motion_panel_body(app, ui);
                }
            },
            make_app(),
        );
        PhotocraftApp::setup_context(&narrow.ctx, crate::theme::ThemeKind::ALL[0]);
        narrow.run_steps(3);

        let trash_rect = narrow.get_by_label("Clear Layer Motion").rect();
        assert!(
            trash_rect.right() <= 205.0,
            "Clear Layer Motion trash button must not clip past 205px, got max_x={}",
            trash_rect.right()
        );

        let mut mid = egui_kittest::Harness::builder().with_size(vec2(390.0, 640.0)).build_ui_state(
            |ui, app: &mut PhotocraftApp| {
                if ui.ctx().fonts(|f| f.families().contains(&egui::FontFamily::Name("medium".into()))) {
                    layer_motion_panel_body(app, ui);
                }
            },
            make_app(),
        );
        PhotocraftApp::setup_context(&mid.ctx, crate::theme::ThemeKind::ALL[0]);
        mid.run_steps(3);

        let graph_rect = mid.get_by_label("Graph").rect();
        assert!(
            graph_rect.right() <= 390.0,
            "Graph button must not clip past 390px at F36504, got max_x={}",
            graph_rect.right()
        );
    }

    #[test]
    fn flat_default_tangent_commits_valid_bezier_in_motion_set_key() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({ "width": 64, "height": 64 })).expect("new doc");
        app.run("timeline.create", json!({ "duration": 24, "fps": 24.0 })).expect("timeline");
        let flat = CameraInterp::Bezier { cp1: [0.33, 0.0], cp2: [0.67, 1.0] };
        app.ui.timeline.camera_graph.default_tangent = flat;
        app.ui.timeline.layer_motion_ui.auto_key = true;

        let snap = build_snapshot(&app).expect("snapshot");
        let layer = snap.active_layer.as_ref().expect("active layer");
        let lid = layer.id;

        // 1) Diamond click queues animation.motion.setKey with valid Bezier array JSON.
        let mut out_d = LayerMotionCollect::default();
        apply_diamond_key_click(&snap, layer, AnimChannelId::PosX, 24.0, false, true, &mut out_d);
        assert_eq!(out_d.commands.len(), 1);
        assert_eq!(out_d.commands[0].0, "animation.motion.setKey");
        app.run(out_d.commands[0].0, out_d.commands[0].1.clone())
            .expect("diamond setKey with Flat Bezier must succeed");

        // 2) Transform drag commit with Auto-Key ON queues animation.motion.setKey with Flat Bezier.
        let mut out_t = LayerMotionCollect::default();
        let cfg = TransformRowCfg {
            ch: AnimChannelId::PosY,
            label: "Y",
            stored_raw: 0.0,
            reset_raw: 0.0,
            display_scale: 1.0,
            speed: 1.0,
            display_range: -1000.0..=1000.0,
            decimals: 1,
            suffix: " px",
            paired_scale: None,
            show_link_toggle: false,
        };
        let drag_res = DragF32Result {
            value: -18.0,
            baseline: 0.0,
            other_baseline: 0.0,
            dragging: false,
            committed: Some(-18.0),
            cancelled: false,
            response: {
                let ctx = egui::Context::default();
                let mut r_opt = None;
                let _ = ctx.run_ui(egui::RawInput::default(), |ui| {
                    r_opt = Some(ui.allocate_response(vec2(10.0, 10.0), Sense::hover()));
                });
                r_opt.expect("response")
            },
        };
        handle_transform_drag_result(
            &snap,
            layer,
            &cfg,
            &drag_res,
            &app.ui.timeline.layer_motion_ui,
            ChannelKeyState::Static,
            &mut out_t,
        );
        assert_eq!(out_t.commands.len(), 1);
        assert_eq!(out_t.commands[0].0, "animation.motion.setKey");
        app.run(out_t.commands[0].0, out_t.commands[0].1.clone())
            .expect("transform drag setKey with Flat Bezier must succeed");

        let doc = &app.session.active().expect("doc").doc;
        let motion = doc.layer(lid).and_then(|l| l.anim_motion.as_deref()).expect("layer motion");
        assert_eq!(motion.track(AnimChannelId::PosX).unwrap().key_at(0).unwrap().interp, flat);
        assert_eq!(motion.track(AnimChannelId::PosY).unwrap().key_at(0).unwrap().interp, flat);
    }

    #[test]
    fn puppet_autochain_rest_pose_keep_angle_and_continuous_stiffness_compat() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({ "width": 96, "height": 64, "background": "transparent" })).unwrap();
        app.run("timeline.create", json!({ "duration": 6, "fps": 12.0 })).unwrap();
        let lid = app.session.active().unwrap().active_layer.unwrap();
        app.run("animation.puppet.addPin", json!({ "layer": lid.0, "x": 20.0, "y": 32.0, "name": "Root" })).unwrap();
        app.run(
            "animation.puppet.addPin",
            json!({ "layer": lid.0, "x": 60.0, "y": 32.0, "name": "Child", "parentId": 1, "keepWorldAngle": true }),
        )
        .unwrap();

        // Rest Pose must keep Edit Pins active (decoupled).
        set_puppet_edit_on_canvas(&mut app, true);
        set_rest_pose(&mut app, true);
        assert!(app.ui.timeline.layer_motion_ui.rest_pose);
        assert!(app.ui.timeline.layer_motion_ui.puppet_edit_on_canvas, "Rest Pose must not disable Edit Pins");
        set_puppet_edit_on_canvas(&mut app, true);
        assert!(app.ui.timeline.layer_motion_ui.rest_pose, "Enabling Edit Pins must not disable Rest Pose");

        // Key Pins payload includes rotate for keep_world_angle pins even when fixed_rotate is false.
        let eff = build_snapshot(&app).unwrap().active_layer.unwrap().effective_puppet.unwrap();
        let payload = puppet_key_pins_payload(lid, 0, &eff);
        let pins = payload["pins"].as_array().unwrap();
        let child = pins.iter().find(|p| p["pinId"] == 2).expect("child pin in Key Pins payload");
        assert!(child.get("rotate").is_some(), "Key Pins must key rotation for keep_world_angle pins");
    }

    #[test]
    fn motion_path_in_camera_view_and_live_loop_echo_not_empty() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({ "width": 64, "height": 64, "background": "transparent" })).unwrap();
        app.run("timeline.create", json!({ "duration": 8, "fps": 12.0 })).unwrap();
        let lid = LayerId(app.run("layer.videoLayers.newBlankVideoLayer", json!({})).unwrap()["layer"].as_u64().unwrap());

        // Paint frame 0 & 1 and enable Live Loop across 0..=1.
        app.run("select.rect", json!({ "x": 4, "y": 4, "width": 8, "height": 8 })).unwrap();
        app.run("edit.fill", json!({ "color": "#ff0000" })).unwrap();
        app.run("select.deselect", json!({})).unwrap();
        app.run("animation.loop.set", json!({ "mode": "loop", "from": 0, "to": 1 })).unwrap();

        // Echoed frame 4 must NOT be detected as an empty video frame.
        let doc = &app.session.active().unwrap().doc;
        let layer = doc.layer(lid).unwrap();
        let (is_empty, _, _) = detect_empty_video_frame(layer, 4);
        assert!(!is_empty, "Live Loop echoed frame must not report Empty frame");

        // Motion Path remains enabled/active when Look Through Camera is active.
        app.run("animation.motion.setKey", json!({ "layer": lid.0, "frame": 0, "channel": "posX", "value": 0.0 })).unwrap();
        app.run("animation.motion.setKey", json!({ "layer": lid.0, "frame": 4, "channel": "posX", "value": 24.0 })).unwrap();
        app.ui.timeline.layer_motion_ui.show_motion_path = true;
        app.ui.timeline.camera_view_active = true;
        assert!(
            crate::canvas::layer_motion_overlay::motion_path_display_target(&app).is_some(),
            "Show Path must stay active when camera_view_active == true"
        );
    }
}
