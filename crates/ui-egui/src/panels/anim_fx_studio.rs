//! Independent dockable/floating Anim FX Studio panel:
//! Motion (Wave / Wind Sway, Swirl & Turbulence, Motion Pin Mask),
//! Volumetric Light Rays, Water Reflection, and Auto Cel-Shading & Rim-Light,
//! plus shared Timing & Seamless Loop.

use std::hash::{Hash, Hasher};

use egui::{CornerRadius, RichText, Sense, Stroke, StrokeKind, pos2, vec2};
use photocraft_doc::anim_fx::{
    AnimFxMask, LayerAnimFx, MAX_ANIM_FX_AMPLITUDE_PX, MAX_ANIM_FX_FADE_FRAMES, MAX_ANIM_FX_FREQ_HZ, MAX_ANIM_FX_LOOP_FRAMES,
    MAX_ANIM_FX_PHASE_OFFSET, MAX_ANIM_FX_RANGE_FRAME, MAX_ANIM_FX_SPEED, MAX_ANIM_FX_STEP_FRAMES, MAX_CAMERA_WIND_RESPONSE,
    MAX_CEL_RIM_INTENSITY, MAX_CEL_RIM_WIDTH_PX, MAX_CEL_SHADOW_WIDTH_PX, MAX_DRIFT_SPEED_PX_S, MAX_LIGHT_RAYS_SAMPLES,
    MAX_LINE_BOIL_AMPLITUDE_PX, MAX_LINE_BOIL_HOLD_FRAMES, MAX_LINE_BOIL_LOOP_STEPS, MAX_LINE_BOIL_SCALE_PX, MAX_MASK_FEATHER_PX,
    MAX_TURBULENCE_OCTAVES, MAX_WATER_AMP_PX, MAX_WAVELENGTH_PX, MIN_LIGHT_RAYS_SAMPLES, MIN_LINE_BOIL_SCALE_PX, MIN_TURBULENCE_OCTAVES,
    MIN_WAVELENGTH_PX, MotionAnchorMode, eval_camera_wind_from_track,
};
use photocraft_doc::motion::{AnimChannelId, LayerMotion};
use photocraft_doc::{Document, Layer, LayerContent, LayerId, MAX_GROUP_DEPTH};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::panels::layer_motion_panel::{
    ChannelKeyState, LayerMotionLivePreview, MayaChannelMenuCtx, MayaChannelMenuOut, channel_field_style, channel_key_state,
    paint_key_diamond_button, preview_motion_with_channels, show_maya_channel_context_menu,
};
use crate::theme::Tokens;

const PRESETS: [(&str, &str); 11] = [
    ("gentleBreeze", "Gentle Breeze"),
    ("strongWind", "Strong Wind"),
    ("underwaterSwirl", "Underwater Swirl"),
    ("sunbeams", "Sunbeams"),
    ("lakeReflection", "Lake Reflection"),
    ("flagFlutter", "Flag Flutter"),
    ("animeCelDay", "Anime Cel Day"),
    ("dramaticRim", "Dramatic Rim"),
    ("lineBoil", "Line Boil"),
    ("heavyBoil", "Heavy Boil"),
    ("scrollingClouds", "Scrolling Clouds"),
];

const ANCHOR_MODES: [(MotionAnchorMode, &str, &str); 6] = [
    (MotionAnchorMode::None, "None", "none"),
    (MotionAnchorMode::Bottom, "Bottom", "bottom"),
    (MotionAnchorMode::Top, "Top", "top"),
    (MotionAnchorMode::Left, "Left", "left"),
    (MotionAnchorMode::Right, "Right", "right"),
    (MotionAnchorMode::Center, "Center", "center"),
];

fn default_true() -> bool {
    true
}

fn default_pin_radius() -> f32 {
    32.0
}

fn default_pin_hardness() -> f32 {
    0.5
}

fn default_pin_strength() -> f32 {
    1.0
}

fn default_quick_range_from() -> u32 {
    1
}

fn default_quick_range_to() -> u32 {
    24
}

pub(crate) fn sanitize_pin_radius(v: f32) -> f32 {
    if v.is_finite() { v.clamp(1.0, 1_500.0) } else { default_pin_radius() }
}

pub(crate) fn sanitize_pin_hardness(v: f32) -> f32 {
    if v.is_finite() { v.clamp(0.0, 1.0) } else { default_pin_hardness() }
}

pub(crate) fn sanitize_pin_strength(v: f32) -> f32 {
    if v.is_finite() { v.clamp(0.01, 1.0) } else { default_pin_strength() }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AnimFxUiState {
    pub reset_mask_on_preset: bool,
    #[serde(default = "default_true")]
    pub pin_selection_mode: bool,
    #[serde(default, skip)]
    pub pin_brush_active: bool,
    #[serde(default = "default_true")]
    pub pin_brush_mode_pin: bool,
    #[serde(default = "default_pin_radius")]
    pub pin_brush_radius: f32,
    #[serde(default = "default_pin_hardness")]
    pub pin_brush_hardness: f32,
    #[serde(default = "default_pin_strength")]
    pub pin_brush_strength: f32,
    #[serde(default = "default_true")]
    pub show_mask_overlay: bool,
    #[serde(default = "default_true")]
    pub show_canvas_gizmos: bool,
    #[serde(default = "default_quick_range_from", skip)]
    pub quick_range_from: u32,
    #[serde(default = "default_quick_range_to", skip)]
    pub quick_range_to: u32,
}

impl Default for AnimFxUiState {
    fn default() -> Self {
        Self {
            reset_mask_on_preset: false,
            pin_selection_mode: true,
            pin_brush_active: false,
            pin_brush_mode_pin: true,
            pin_brush_radius: default_pin_radius(),
            pin_brush_hardness: default_pin_hardness(),
            pin_brush_strength: default_pin_strength(),
            show_mask_overlay: true,
            show_canvas_gizmos: true,
            quick_range_from: default_quick_range_from(),
            quick_range_to: default_quick_range_to(),
        }
    }
}

impl AnimFxUiState {
    pub(crate) fn sanitized_pin_brush(&self) -> (f32, f32, f32) {
        (
            sanitize_pin_radius(self.pin_brush_radius),
            sanitize_pin_hardness(self.pin_brush_hardness),
            sanitize_pin_strength(self.pin_brush_strength),
        )
    }
}

/// Live transient Anim FX slider drag preview on a layer without creating Undo spam.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct AnimFxLivePreview {
    pub doc_id: u64,
    pub layer_id: u64,
    pub fx: LayerAnimFx,
}

impl AnimFxLivePreview {
    pub(crate) fn preview_hash(&self, revision: u64) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        revision.hash(&mut h);
        self.doc_id.hash(&mut h);
        self.layer_id.hash(&mut h);
        self.fx.hash_scalars_into(&mut h);
        h.finish()
    }
}

#[derive(Clone, Debug)]
struct ActiveLayerFxSnap {
    id: LayerId,
    name: String,
    fx: LayerAnimFx,
    display_fx: LayerAnimFx,
    committed_motion: LayerMotion,
    effective_motion: LayerMotion,
    has_fx: bool,
    locked: bool,
    is_video: bool,
    video_len: usize,
    frame_override: Option<bool>,
    effective_fx_enabled: bool,
}

struct AnimFxSnapshot {
    doc_id: u64,
    active_layer: Option<ActiveLayerFxSnap>,
    layer_choices: Vec<(LayerId, String)>,
    camera_wind_px_s: Option<f32>,
    has_selection: bool,
    frame: usize,
    has_timeline: bool,
    scene_duration: usize,
    timeline_step: u32,
    auto_key: bool,
    default_tangent: photocraft_doc::CameraInterp,
    high_step_hold_confirmed: bool,
}

#[derive(Default)]
struct AnimFxCollect {
    set_reset_mask_on_preset: Option<bool>,
    set_pin_selection_mode: Option<bool>,
    set_pin_brush_active: Option<bool>,
    set_pin_brush_mode_pin: Option<bool>,
    set_pin_brush_radius: Option<f32>,
    set_pin_brush_hardness: Option<f32>,
    set_pin_brush_strength: Option<f32>,
    set_show_mask_overlay: Option<bool>,
    set_show_canvas_gizmos: Option<bool>,
    set_live_preview: Option<Option<AnimFxLivePreview>>,
    set_motion_live_preview: Option<Option<LayerMotionLivePreview>>,
    open_graph: Option<(LayerId, AnimChannelId)>,
    pending_high_step: Option<crate::panels::timeline_ui::PendingHighStepConfirm>,
    commands: Vec<(&'static str, Value)>,
}

fn build_snapshot(app: &PhotocraftApp) -> Option<AnimFxSnapshot> {
    let st = app.session.active()?;
    let doc = &st.doc;
    let has_timeline = doc.timeline.is_some();
    let frame = doc.timeline.as_ref().map_or(0, |t| t.current);
    let scene_duration = doc.timeline.as_ref().map_or(24, |t| t.duration.max(1));
    let timeline_step = doc.timeline.as_ref().map_or(1, |t| t.step.max(1));
    let active_layer = st.active_layer.and_then(|id| {
        let layer = doc.layer(id)?;
        let locks = doc.effective_locks(id);
        let locked = locks.all || locks.pixels;
        let has_fx = layer.anim_fx.is_some();
        let fx = layer.anim_fx.as_deref().cloned().unwrap_or_default();
        let committed_motion = layer.anim_motion.as_deref().cloned().unwrap_or_default();
        let motion_preview = app
            .ui
            .timeline
            .layer_motion_live_preview
            .as_ref()
            .filter(|p| p.doc_id == doc.id.0 && p.layer_id == id.0 && p.frame == frame);
        let effective_motion = motion_preview.map_or_else(|| committed_motion.clone(), |p| p.motion.clone());
        let display_fx = if effective_motion.enabled && effective_motion.has_fx_keys() {
            effective_motion.eval_fx_at(&fx, frame)
        } else {
            fx.clone()
        };
        let is_video = layer.video.is_some();
        let video_len = layer.video.as_ref().map_or(0, |v| v.len());
        let frame_override = layer.video.as_ref().and_then(|v| {
            if v.is_empty() {
                None
            } else {
                v.overrides.at(frame.min(v.len().saturating_sub(1))).and_then(|o| o.fx_enabled)
            }
        });
        let effective_fx_enabled = doc.props_at(layer, frame).fx_enabled;
        Some(ActiveLayerFxSnap {
            id,
            name: layer.name.clone(),
            fx,
            display_fx,
            committed_motion,
            effective_motion,
            has_fx,
            locked,
            is_video,
            video_len,
            frame_override,
            effective_fx_enabled,
        })
    });
    let fps = doc.timeline.as_ref().map_or(24.0, |t| t.fps);
    let layer_choices: Vec<(LayerId, String)> = doc
        .walk()
        .into_iter()
        .rev()
        .filter(|(_, _, l)| Some(l.id) != st.active_layer && !matches!(l.content, LayerContent::Adjustment(_)))
        .map(|(_, _, l)| (l.id, format_layer_choice_name(l.id, &l.name, 20)))
        .collect();
    let camera_wind_px_s = active_layer.as_ref().and_then(|al| {
        let layer = doc.layer(al.id)?;
        let layer_z = if al.effective_motion.enabled {
            al.effective_motion.eval_transform_at(frame, layer.z_depth).depth_z.unwrap_or(layer.z_depth)
        } else {
            layer.z_depth
        };
        let q_frame = al.display_fx.timing.effective_step_frame(frame, timeline_step);
        eval_live_camera_wind_px_s(app, doc, layer_z, frame, q_frame, fps)
    });
    Some(AnimFxSnapshot {
        doc_id: doc.id.0,
        active_layer,
        layer_choices,
        camera_wind_px_s,
        has_selection: doc.selection.is_some(),
        frame,
        has_timeline,
        scene_duration,
        timeline_step,
        auto_key: app.ui.timeline.layer_motion_ui.auto_key,
        default_tangent: app.ui.timeline.camera_graph.default_tangent,
        high_step_hold_confirmed: app.ui.timeline.high_step_hold_confirmed,
    })
}

fn eval_live_camera_wind_px_s(
    app: &PhotocraftApp,
    doc: &Document,
    layer_z: f32,
    frame: usize,
    q_frame: usize,
    fps: f32,
) -> Option<f32> {
    let cam = doc.active_camera_at(frame).filter(|c| c.enabled)?;
    let pt_live = app.ui.timeline.particles_live_preview.filter(|p| p.camera_id == cam.id.0);
    let fx_live = app.ui.timeline.camera_fx_live_preview.filter(|p| p.camera_id == cam.id.0 && p.frame == frame);
    if pt_live.is_none() && fx_live.is_none() {
        return eval_camera_wind_from_track(cam, layer_z, q_frame, fps).map(|w| w.total_wind_x);
    }
    let mut temp = cam.clone();
    if let Some(pt) = pt_live
        && let Some(slot) = temp.particle_layer_mut(pt.layer_index)
    {
        *slot = pt.particles;
    }
    if let Some(fx) = fx_live {
        let interp = temp
            .fx_track(fx.channel)
            .and_then(|t| t.key_at(q_frame as u32))
            .map_or(photocraft_doc::CameraInterp::Linear, |k| k.interp);
        temp.set_fx_key(
            fx.channel,
            photocraft_doc::motion::ScalarKey { frame: q_frame as u32, value: fx.value, interp, breakdown: false },
        );
    }
    eval_camera_wind_from_track(&temp, layer_z, q_frame, fps).map(|w| w.total_wind_x)
}

fn format_layer_choice_name(id: LayerId, raw: &str, max_chars: usize) -> String {
    let has_non_ascii = !raw.is_ascii();
    let has_ascii_alnum = raw.chars().any(|ch| ch.is_ascii_alphanumeric());
    if has_non_ascii && !has_ascii_alnum {
        format!("Layer #{}", id.0)
    } else {
        sanitize_ascii_truncated(raw, max_chars)
    }
}

fn sanitize_ascii_truncated(raw: &str, max_chars: usize) -> String {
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
}

fn drag_f32_inner(
    ui: &mut egui::Ui,
    cfg: DragF32Cfg<'_>,
    style: Option<(egui::Color32, Stroke)>,
) -> (DragF32Result, egui::Response) {
    let existing = ui.ctx().data(|d| d.get_temp::<DragF32Draft>(cfg.id));
    let baseline = existing.map_or(cfg.stored, |draft| draft.baseline);
    let mut val = existing.map_or(cfg.stored, |draft| draft.value);
    let resp = if let Some((fill, stroke)) = style {
        ui.scope(|ui| {
            let w = &mut ui.visuals_mut().widgets;
            w.inactive.bg_fill = fill;
            w.inactive.weak_bg_fill = fill;
            w.inactive.bg_stroke = stroke;
            w.hovered.bg_fill = fill;
            w.hovered.weak_bg_fill = fill;
            w.hovered.bg_stroke = stroke;
            w.active.bg_stroke = stroke;
            ui.add(
                egui::DragValue::new(&mut val)
                    .speed(cfg.speed)
                    .range(cfg.range)
                    .fixed_decimals(cfg.decimals)
                    .suffix(cfg.suffix),
            )
        })
        .inner
    } else {
        ui.add(
            egui::DragValue::new(&mut val)
                .speed(cfg.speed)
                .range(cfg.range)
                .fixed_decimals(cfg.decimals)
                .suffix(cfg.suffix),
        )
    };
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
        if !resp.has_focus() {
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
    decimals: usize,
    suffix: &str,
) -> DragF32Result {
    let (res, resp) = drag_f32_inner(ui, DragF32Cfg { id, stored, speed, range, decimals, suffix }, None);
    let _ = resp.on_hover_text(tl!("Global layer parameter (applies across all frames)"));
    res
}

#[derive(Clone, Copy)]
struct DragU32Draft {
    baseline: u32,
    value: u32,
}

struct DragU32Result {
    value: u32,
    dragging: bool,
    cancelled: bool,
    committed: Option<u32>,
}

fn drag_u32_control(
    ui: &mut egui::Ui,
    id: egui::Id,
    stored: u32,
    speed: f64,
    range: std::ops::RangeInclusive<u32>,
    suffix: &str,
) -> DragU32Result {
    let existing = ui.ctx().data(|d| d.get_temp::<DragU32Draft>(id));
    let baseline = existing.map_or(stored, |draft| draft.baseline);
    let mut val = existing.map_or(stored, |draft| draft.value);
    let resp = ui
        .add(egui::DragValue::new(&mut val).speed(speed).range(range).suffix(suffix))
        .on_hover_text(tl!("Global layer parameter (applies across all frames)"));
    let esc = ui.ctx().input(|i| i.key_pressed(egui::Key::Escape));
    if resp.dragged() {
        if esc {
            ui.ctx().data_mut(|d| d.remove::<DragU32Draft>(id));
            return DragU32Result { value: baseline, dragging: false, cancelled: true, committed: None };
        }
        ui.ctx().data_mut(|d| d.insert_temp(id, DragU32Draft { baseline, value: val }));
        return DragU32Result { value: val, dragging: true, cancelled: false, committed: None };
    }
    if resp.drag_stopped() || resp.lost_focus() {
        ui.ctx().data_mut(|d| d.remove::<DragU32Draft>(id));
        let committed = (!esc && val != baseline).then_some(val);
        return DragU32Result { value: if esc { baseline } else { val }, dragging: false, cancelled: esc, committed };
    }
    if esc && resp.has_focus() {
        ui.ctx().data_mut(|d| d.remove::<DragU32Draft>(id));
        return DragU32Result { value: baseline, dragging: false, cancelled: true, committed: None };
    }
    if resp.changed() {
        ui.ctx().data_mut(|d| d.insert_temp(id, DragU32Draft { baseline, value: val }));
        return DragU32Result { value: val, dragging: false, cancelled: false, committed: None };
    }
    if !resp.has_focus() {
        ui.ctx().data_mut(|d| d.remove::<DragU32Draft>(id));
    }
    DragU32Result { value: val, dragging: false, cancelled: false, committed: None }
}

fn apply_fx_drag_result(
    snap: &AnimFxSnapshot,
    layer: &ActiveLayerFxSnap,
    res: &DragF32Result,
    out: &mut AnimFxCollect,
    preview_fn: impl FnOnce(&mut LayerAnimFx, f32),
    commit_fn: impl FnOnce(f32) -> (&'static str, Value),
) {
    if res.dragging {
        let mut fx = layer.fx.clone();
        preview_fn(&mut fx, res.value);
        fx.sanitize();
        out.set_live_preview = Some(Some(AnimFxLivePreview {
            doc_id: snap.doc_id,
            layer_id: layer.id.0,
            fx,
        }));
    } else if res.cancelled {
        out.set_live_preview = Some(None);
    } else if let Some(v) = res.committed {
        out.set_live_preview = Some(None);
        out.commands.push(commit_fn(v));
    }
}

fn apply_keyable_fx_drag_result(
    snap: &AnimFxSnapshot,
    layer: &ActiveLayerFxSnap,
    ch: AnimChannelId,
    res: &DragF32Result,
    out: &mut AnimFxCollect,
    preview_fn: impl FnOnce(&mut LayerAnimFx, f32),
    commit_fn: impl FnOnce(f32) -> (&'static str, Value),
) {
    let key_state = channel_key_state(&layer.committed_motion, ch, snap.frame as u32);
    if key_state == ChannelKeyState::Static {
        apply_fx_drag_result(snap, layer, res, out, preview_fn, commit_fn);
        return;
    }
    if res.dragging {
        out.set_motion_live_preview = Some(Some(preview_motion_with_channels(
            snap.doc_id,
            layer.id.0,
            snap.frame,
            &layer.effective_motion,
            &[(ch, res.value)],
            true,
        )));
    } else if res.cancelled {
        out.set_motion_live_preview = Some(None);
    } else if let Some(v) = res.committed {
        if snap.auto_key || key_state == ChannelKeyState::Keyed {
            out.set_motion_live_preview = Some(None);
            let mut m = serde_json::Map::new();
            m.insert("layer".into(), json!(layer.id.0));
            m.insert("frame".into(), json!(snap.frame as u32));
            m.insert("channel".into(), json!(ch.id()));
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
                layer.id.0,
                snap.frame,
                &layer.effective_motion,
                &[(ch, v)],
                false,
            )));
        }
    }
}

struct FxControlCtx<'a> {
    t: &'a Tokens,
    snap: &'a AnimFxSnapshot,
    layer: &'a ActiveLayerFxSnap,
}

struct KeyableFxFieldSpec<'a> {
    id: egui::Id,
    ch: AnimChannelId,
    stored: f32,
    speed: f32,
    range: std::ops::RangeInclusive<f32>,
    decimals: usize,
    suffix: &'a str,
}

fn keyable_fx_drag_control(
    ui: &mut egui::Ui,
    ctx: &FxControlCtx<'_>,
    spec: KeyableFxFieldSpec<'_>,
    out: &mut AnimFxCollect,
    preview_fn: impl FnOnce(&mut LayerAnimFx, f32),
    commit_fn: impl Fn(f32) -> (&'static str, Value),
) {
    let frame_u32 = ctx.snap.frame as u32;
    let key_state = channel_key_state(&ctx.layer.committed_motion, spec.ch, frame_u32);
    let style = channel_field_style(ctx.t, key_state);
    let (res, resp) = drag_f32_inner(
        ui,
        DragF32Cfg {
            id: spec.id,
            stored: spec.stored,
            speed: spec.speed,
            range: spec.range,
            decimals: spec.decimals,
            suffix: spec.suffix,
        },
        Some(style),
    );
    apply_keyable_fx_drag_result(ctx.snap, ctx.layer, spec.ch, &res, out, preview_fn, &commit_fn);
    let reset_raw = spec.ch.bounds().0;
    let menu_ctx = MayaChannelMenuCtx {
        doc_id: ctx.snap.doc_id,
        layer_id: ctx.layer.id,
        frame: ctx.snap.frame,
        has_timeline: ctx.snap.has_timeline,
        locked: ctx.layer.locked,
        auto_key: ctx.snap.auto_key,
        default_tangent: ctx.snap.default_tangent,
        committed: &ctx.layer.committed_motion,
        effective: &ctx.layer.effective_motion,
        ch: spec.ch,
        current_raw: spec.stored,
        reset_raw,
    };
    let mut menu_out = MayaChannelMenuOut::default();
    show_maya_channel_context_menu(&resp, &menu_ctx, &mut menu_out);
    if let Some(prev) = menu_out.set_live_preview {
        out.set_motion_live_preview = Some(prev);
    }
    if menu_out.open_graph {
        out.open_graph = Some((ctx.layer.id, spec.ch));
    }
    out.commands.extend(menu_out.commands);
    if menu_out.reset_static {
        out.set_live_preview = Some(None);
        out.commands.push(commit_fn(reset_raw));
    }

    let diamond_enabled = ctx.snap.has_timeline && !ctx.layer.locked;
    let tip = if !ctx.snap.has_timeline {
        tl!("Create a timeline to keyframe this parameter").to_owned()
    } else if ctx.layer.locked {
        tl!("Layer locked").to_owned()
    } else {
        match key_state {
            ChannelKeyState::Static => format!("Keyable (Static across frames) - Click to set key at F{}", frame_u32 + 1),
            ChannelKeyState::InBetween => {
                format!("Keyed on other frames (Interpolated at F{}) - Click to set key here", frame_u32 + 1)
            }
            ChannelKeyState::Keyed => format!("Keyed at F{} - Click to delete key", frame_u32 + 1),
        }
    };
    let acc_label = format!("Toggle key {}", spec.ch.label());
    let diamond = paint_key_diamond_button(ui, ctx.t, key_state, 16.0, diamond_enabled, acc_label, tip);
    if !diamond_enabled || !diamond.clicked() {
        return;
    }
    let effective_raw = res.committed.unwrap_or(spec.stored);
    if res.committed.is_some() {
        match key_state {
            ChannelKeyState::Static => {
                let committed_cmd = commit_fn(effective_raw);
                out.commands.retain(|(cmd, p)| !(*cmd == committed_cmd.0 && *p == committed_cmd.1));
                out.set_motion_live_preview = Some(None);
                out.commands.push((
                    "animation.motion.setKey",
                    json!({
                        "layer": ctx.layer.id.0,
                        "frame": frame_u32,
                        "channel": spec.ch.id(),
                        "value": effective_raw,
                        "interp": crate::panels::timeline_layer_graph::motion_interp_json_val(ctx.snap.default_tangent),
                    }),
                ));
            }
            ChannelKeyState::InBetween => {
                if !ctx.snap.auto_key {
                    let already_queued = out.commands.iter().any(|(cmd, p)| {
                        *cmd == "animation.motion.setKey"
                            && p.get("layer").and_then(Value::as_u64) == Some(ctx.layer.id.0)
                            && p.get("frame").and_then(Value::as_u64) == Some(u64::from(frame_u32))
                            && (p.get("channel").and_then(Value::as_str) == Some(spec.ch.id())
                                || p.get("channels").and_then(Value::as_object).is_some_and(|m| m.contains_key(spec.ch.id())))
                    });
                    if !already_queued {
                        out.set_motion_live_preview = Some(None);
                        out.commands.push((
                            "animation.motion.setKey",
                            json!({
                                "layer": ctx.layer.id.0,
                                "frame": frame_u32,
                                "channel": spec.ch.id(),
                                "value": effective_raw,
                                "interp": crate::panels::timeline_layer_graph::motion_interp_json_val(ctx.snap.default_tangent),
                            }),
                        ));
                    }
                }
            }
            ChannelKeyState::Keyed => {}
        }
        return;
    }
    out.set_motion_live_preview = Some(None);
    if key_state == ChannelKeyState::Keyed {
        out.commands.push((
            "animation.motion.deleteKey",
            json!({ "layer": ctx.layer.id.0, "frame": frame_u32, "channel": spec.ch.id() }),
        ));
    } else {
        out.commands.push((
            "animation.motion.setKey",
            json!({
                "layer": ctx.layer.id.0,
                "frame": frame_u32,
                "channel": spec.ch.id(),
                "value": effective_raw,
                "interp": crate::panels::timeline_layer_graph::motion_interp_json_val(ctx.snap.default_tangent),
            }),
        ));
    }
}

fn apply_fx_u32_drag_result(
    snap: &AnimFxSnapshot,
    layer: &ActiveLayerFxSnap,
    res: &DragU32Result,
    out: &mut AnimFxCollect,
    preview_fn: impl FnOnce(&mut LayerAnimFx, u32),
    commit_fn: impl FnOnce(u32) -> (&'static str, Value),
) {
    if res.dragging {
        let mut fx = layer.fx.clone();
        preview_fn(&mut fx, res.value);
        fx.sanitize();
        out.set_live_preview = Some(Some(AnimFxLivePreview {
            doc_id: snap.doc_id,
            layer_id: layer.id.0,
            fx,
        }));
    } else if res.cancelled {
        out.set_live_preview = Some(None);
    } else if let Some(v) = res.committed {
        out.set_live_preview = Some(None);
        out.commands.push(commit_fn(v));
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_fx_step_hold_drag_result(
    snap: &AnimFxSnapshot,
    layer: &ActiveLayerFxSnap,
    label: &str,
    res: &DragU32Result,
    out: &mut AnimFxCollect,
    preview_fn: impl FnOnce(&mut LayerAnimFx, u32),
    commit_fn: impl FnOnce(u32) -> (&'static str, Value),
) {
    if res.dragging {
        let preview_v = if snap.high_step_hold_confirmed {
            res.value
        } else {
            res.value.min(crate::panels::timeline_ui::HIGH_STEP_HOLD_WARN_THRESHOLD)
        };
        let mut fx = layer.fx.clone();
        preview_fn(&mut fx, preview_v);
        fx.sanitize();
        out.set_live_preview = Some(Some(AnimFxLivePreview {
            doc_id: snap.doc_id,
            layer_id: layer.id.0,
            fx,
        }));
    } else if res.cancelled {
        out.set_live_preview = Some(None);
    } else if let Some(v) = res.committed {
        out.set_live_preview = Some(None);
        let (command, params) = commit_fn(v);
        if v > crate::panels::timeline_ui::HIGH_STEP_HOLD_WARN_THRESHOLD && !snap.high_step_hold_confirmed {
            out.pending_high_step = Some(crate::panels::timeline_ui::PendingHighStepConfirm {
                label: label.to_owned(),
                value: v,
                command,
                params,
            });
        } else {
            out.commands.push((command, params));
        }
    }
}

fn anchor_mode_label(mode: MotionAnchorMode) -> &'static str {
    ANCHOR_MODES.iter().find(|(m, _, _)| *m == mode).map_or("None", |(_, lbl, _)| *lbl)
}

fn section_header_with_reset(
    ui: &mut egui::Ui,
    t: &Tokens,
    icon: &str,
    title: &str,
    reset_label: &str,
    reset_tip: &str,
    can_reset: bool,
) -> bool {
    let mut reset_clicked = false;
    ui.add_space(4.0);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 2.0);
        let (icon_rect, _) = ui.allocate_exact_size(vec2(14.0, 14.0), Sense::hover());
        crate::icons::paint(ui, icon_rect, icon, 12.0, t.accent_text);
        ui.label(RichText::new(tl!(title)).size(11.0).strong().color(t.text));
        ui.add_enabled_ui(can_reset, |ui| {
            if crate::icons::button_with_icon_size(ui, "rotate-cw", 18.0, 11.0, false, tl!(reset_label))
                .on_hover_text(tl!(reset_tip))
                .clicked()
            {
                reset_clicked = true;
            }
        });
    });
    ui.add_space(2.0);
    reset_clicked
}

fn compact_pill_button(ui: &mut egui::Ui, t: &Tokens, label: &str, active: bool) -> egui::Response {
    let btn = egui::Button::new(RichText::new(label).size(10.0).color(if active { t.accent_text } else { t.text }))
        .fill(if active { t.accent_soft } else { t.field })
        .stroke(Stroke::new(1.0, if active { t.accent } else { t.field_border }))
        .corner_radius(CornerRadius::from(t.radius_sm));
    ui.add(btn)
}

fn compact_icon_pill_button(ui: &mut egui::Ui, t: &Tokens, icon: &str, label: &str, active: bool) -> egui::Response {
    let galley = ui.painter().layout_no_wrap(
        label.to_owned(),
        egui::FontId::proportional(10.0),
        if active { t.accent_text } else { t.text },
    );
    let desired = vec2((galley.size().x + 26.0).max(52.0), 20.0);
    let (rect, resp) = ui.allocate_exact_size(desired, Sense::click());
    let enabled = ui.is_enabled();
    let (fill, border, fg) = if !enabled {
        (t.field, t.field_border, t.text_faint)
    } else if active {
        (t.accent_soft, t.accent, t.accent_text)
    } else if resp.hovered() {
        (t.hover, t.field_border, t.text)
    } else {
        (t.field, t.field_border, t.text)
    };
    let p = ui.painter();
    p.rect_filled(rect, CornerRadius::from(t.radius_sm), fill);
    p.rect_stroke(rect, CornerRadius::from(t.radius_sm), Stroke::new(1.0, border), egui::StrokeKind::Inside);
    let icon_rect = egui::Rect::from_min_size(egui::pos2(rect.left() + 4.0, rect.center().y - 6.0), vec2(12.0, 12.0));
    crate::icons::paint(ui, icon_rect, icon, 11.0, fg);
    p.galley(egui::pos2(icon_rect.right() + 4.0, rect.center().y - galley.size().y * 0.5), galley, fg);
    let accessible = label.to_owned();
    resp.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Button, enabled, accessible.clone()));
    resp
}

fn draw_presets_menu_button(
    ui: &mut egui::Ui,
    t: &Tokens,
    layer: &ActiveLayerFxSnap,
    state: &AnimFxUiState,
    out: &mut AnimFxCollect,
) {
    let resp = crate::icons::button_with_icon_size(ui, "sparkles", 20.0, 12.0, false, tl!("Anim FX Presets"))
        .on_hover_text(tl!("Apply Anim FX Preset"));
    egui::Popup::menu(&resp).show(|ui| {
        ui.set_min_width(170.0);
        for (preset_id, label) in PRESETS {
            if ui.button(RichText::new(tl!(label)).size(10.5).color(t.text)).clicked() {
                out.commands.push((
                    "animation.fx.applyPreset",
                    json!({
                        "layer": layer.id.0,
                        "preset": preset_id,
                        "resetMask": state.reset_mask_on_preset,
                    }),
                ));
                ui.close();
            }
        }
        ui.separator();
        let mut reset_mask = state.reset_mask_on_preset;
        if ui
            .checkbox(&mut reset_mask, RichText::new(tl!("Reset Motion Mask on Preset")).size(10.0))
            .changed()
        {
            out.set_reset_mask_on_preset = Some(reset_mask);
        }
    });
}

fn draw_frame_fx_button(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &AnimFxSnapshot,
    layer: &ActiveLayerFxSnap,
    out: &mut AnimFxCollect,
) {
    if !layer.is_video || !snap.has_timeline || snap.frame >= layer.video_len {
        return;
    }
    let (label, active, tip) = match layer.frame_override {
        Some(true) => ("Frame FX: On*", true, "Per-frame override ON (Left-click: Toggle | Right-click: Clear override)"),
        Some(false) => ("Frame FX: Off*", false, "Per-frame override OFF (Left-click: Toggle | Right-click: Clear override)"),
        None if layer.effective_fx_enabled => ("Frame FX: On", true, "Frame Anim FX active (Left-click: Toggle override)"),
        None => ("Frame FX: Off", false, "Frame Anim FX off (Left-click: Toggle override)"),
    };
    let stroke_col = if layer.frame_override.is_some() {
        t.warning
    } else if active {
        t.accent
    } else {
        t.field_border
    };
    let btn = egui::Button::new(RichText::new(label).size(10.0).color(if active { t.accent_text } else { t.text_dim }))
        .fill(if active { t.accent_soft } else { t.field })
        .stroke(Stroke::new(1.0, stroke_col))
        .corner_radius(CornerRadius::from(t.radius_sm));
    let resp = ui.add(btn).on_hover_text(tl!(tip));
    if resp.clicked() {
        out.commands.push(("animation.fx.frame.setEnabled", json!({ "layer": layer.id.0, "frame": snap.frame })));
    } else if resp.secondary_clicked() && layer.frame_override.is_some() {
        out.commands.push((
            "animation.fx.frame.setEnabled",
            json!({ "layer": layer.id.0, "frame": snap.frame, "enabled": Value::Null }),
        ));
    }
}

fn draw_header_bar(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &AnimFxSnapshot,
    layer: &ActiveLayerFxSnap,
    state: &AnimFxUiState,
    out: &mut AnimFxCollect,
) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 2.0);
        let name = sanitize_ascii_truncated(&layer.name, 16);
        ui.label(RichText::new(name).size(10.5).strong().color(t.text));
        if layer.locked {
            let (lock_rect, _) = ui.allocate_exact_size(vec2(14.0, 14.0), Sense::hover());
            crate::icons::paint(ui, lock_rect, "lock", 11.0, t.warning);
        }
        ui.add_enabled_ui(!layer.locked, |ui| {
            let mut enabled = layer.fx.enabled;
            if ui.checkbox(&mut enabled, RichText::new(tl!("Anim FX")).size(10.5).strong()).changed() {
                out.commands.push(("animation.fx.set", json!({ "layer": layer.id.0, "enabled": enabled })));
            }
            draw_presets_menu_button(ui, t, layer, state, out);
            draw_frame_fx_button(ui, t, snap, layer, out);
            if crate::icons::button_with_icon_size(
                ui,
                "move",
                20.0,
                12.0,
                state.show_canvas_gizmos && layer.fx.is_active(),
                tl!("Toggle Anim FX Canvas Gizmos"),
            )
            .on_hover_text(tl!("Toggle Anim FX canvas gizmos (Light Rays, Water horizon, Cel Light)"))
            .clicked()
            {
                out.set_show_canvas_gizmos = Some(!state.show_canvas_gizmos);
            }
            ui.add_enabled_ui(layer.has_fx, |ui| {
                if crate::icons::button_with_icon_size(ui, "trash", 20.0, 12.0, false, tl!("Clear All Anim FX"))
                    .on_hover_text(tl!("Clear all Anim FX from this layer"))
                    .clicked()
                {
                    out.commands.push(("animation.fx.clear", json!({ "layer": layer.id.0 })));
                }
            });
        });
    });
    if layer.locked {
        ui.add_space(2.0);
        ui.label(RichText::new(tl!("Layer pixels locked. Unlock layer to edit Anim FX.")).size(10.0).color(t.warning));
    }
    ui.separator();
}

fn draw_wave_sliders(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &AnimFxSnapshot,
    layer: &ActiveLayerFxSnap,
    out: &mut AnimFxCollect,
) {
    let lid = layer.id.0;
    let w = layer.display_fx.wave;
    let fctx = FxControlCtx { t, snap, layer };
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
        ui.label(RichText::new(tl!("Amplitude")).size(10.5).color(t.text_dim));
        keyable_fx_drag_control(
            ui,
            &fctx,
            KeyableFxFieldSpec {
                id: egui::Id::unique(("afx-wave-amp", lid)),
                ch: AnimChannelId::FxWaveAmplitude,
                stored: w.amplitude_px,
                speed: 0.5,
                range: 0.0..=MAX_ANIM_FX_AMPLITUDE_PX,
                decimals: 1,
                suffix: " px",
            },
            out,
            |fx, v| fx.wave.amplitude_px = v,
            |v| ("animation.fx.set", json!({ "layer": lid, "wave": { "amplitudePx": v } })),
        );
        ui.label(RichText::new(tl!("Wavelength")).size(10.5).color(t.text_dim));
        keyable_fx_drag_control(
            ui,
            &fctx,
            KeyableFxFieldSpec {
                id: egui::Id::unique(("afx-wave-len", lid)),
                ch: AnimChannelId::FxWaveWavelength,
                stored: w.wavelength_px,
                speed: 2.0,
                range: MIN_WAVELENGTH_PX..=MAX_WAVELENGTH_PX,
                decimals: 1,
                suffix: " px",
            },
            out,
            |fx, v| fx.wave.wavelength_px = v,
            |v| ("animation.fx.set", json!({ "layer": lid, "wave": { "wavelengthPx": v } })),
        );
    });
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
        ui.label(RichText::new(tl!("Freq")).size(10.5).color(t.text_dim));
        keyable_fx_drag_control(
            ui,
            &fctx,
            KeyableFxFieldSpec {
                id: egui::Id::unique(("afx-wave-freq", lid)),
                ch: AnimChannelId::FxWaveFrequency,
                stored: w.frequency_hz,
                speed: 0.02,
                range: 0.0..=MAX_ANIM_FX_FREQ_HZ,
                decimals: 2,
                suffix: " Hz",
            },
            out,
            |fx, v| fx.wave.frequency_hz = v,
            |v| ("animation.fx.set", json!({ "layer": lid, "wave": { "frequencyHz": v } })),
        );
        ui.label(RichText::new(tl!("Angle")).size(10.5).color(t.text_dim));
        keyable_fx_drag_control(
            ui,
            &fctx,
            KeyableFxFieldSpec {
                id: egui::Id::unique(("afx-wave-angle", lid)),
                ch: AnimChannelId::FxWaveAngle,
                stored: w.angle_deg,
                speed: 1.0,
                range: 0.0..=360.0,
                decimals: 1,
                suffix: " deg",
            },
            out,
            |fx, v| fx.wave.angle_deg = v,
            |v| ("animation.fx.set", json!({ "layer": lid, "wave": { "angleDeg": v } })),
        );
        ui.label(RichText::new(tl!("Sway Bias")).size(10.5).color(t.text_dim));
        keyable_fx_drag_control(
            ui,
            &fctx,
            KeyableFxFieldSpec {
                id: egui::Id::unique(("afx-wave-bias", lid)),
                ch: AnimChannelId::FxWaveSwayBias,
                stored: w.sway_bias,
                speed: 0.02,
                range: -3.0..=3.0,
                decimals: 2,
                suffix: "",
            },
            out,
            |fx, v| fx.wave.sway_bias = v,
            |v| ("animation.fx.set", json!({ "layer": lid, "wave": { "swayBias": v } })),
        );
    });
}

fn draw_wave_anchor_row(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &AnimFxSnapshot,
    layer: &ActiveLayerFxSnap,
    out: &mut AnimFxCollect,
) {
    let lid = layer.id.0;
    let w = layer.fx.wave;
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
        ui.label(RichText::new(tl!("Anchor")).size(10.5).color(t.text_dim));
        craft_ui::ComboBox::from_id_salt(egui::Id::unique(("afx-wave-anchor", lid)))
            .width(74.0)
            .selected_text(tl!(anchor_mode_label(w.anchor_mode)))
            .show_ui(ui, |ui| {
                for (mode, label, key) in ANCHOR_MODES {
                    if ui.selectable_label(w.anchor_mode == mode, tl!(label)).clicked() {
                        out.commands.push(("animation.fx.set", json!({ "layer": lid, "wave": { "anchorMode": key } })));
                    }
                }
            });
        ui.add_enabled_ui(w.anchor_mode != MotionAnchorMode::None, |ui| {
            ui.label(RichText::new(tl!("Softness")).size(10.5).color(t.text_dim));
            let soft = drag_f32_control(ui, egui::Id::unique(("afx-wave-soft", lid)), w.anchor_softness, 0.02, 0.0..=1.0, 2, "");
            apply_fx_drag_result(snap, layer, &soft, out, |fx, v| fx.wave.anchor_softness = v, |v| {
                ("animation.fx.set", json!({ "layer": lid, "wave": { "anchorSoftness": v } }))
            });
        });
    });
}

fn draw_wave_camera_wind_row(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &AnimFxSnapshot,
    layer: &ActiveLayerFxSnap,
    out: &mut AnimFxCollect,
) {
    let lid = layer.id.0;
    let w = layer.fx.wave;
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
        if w.sync_camera_wind {
            let (icon_rect, _) = ui.allocate_exact_size(vec2(13.0, 13.0), Sense::hover());
            crate::icons::paint(ui, icon_rect, "link", 11.0, t.accent_text);
        }
        let mut sync = w.sync_camera_wind;
        if ui.checkbox(&mut sync, RichText::new(tl!("Sync Camera Wind")).size(10.5)).changed() {
            let rem = w.angle_deg.rem_euclid(180.0);
            let auto_angle = sync && rem.min(180.0 - rem) < 1.0 && !matches!(w.anchor_mode, MotionAnchorMode::Left | MotionAnchorMode::Right);
            let wave_patch = if auto_angle {
                json!({ "syncCameraWind": true, "angleDeg": 90.0 })
            } else {
                json!({ "syncCameraWind": sync })
            };
            out.commands.push(("animation.fx.set", json!({ "layer": lid, "wave": wave_patch })));
        }
    });
    if w.sync_camera_wind {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
            ui.label(RichText::new(tl!("Response")).size(10.5).color(t.text_dim));
            let resp = drag_f32_control(
                ui,
                egui::Id::unique(("afx-wave-wind-resp", lid)),
                w.camera_wind_response,
                0.05,
                0.0..=MAX_CAMERA_WIND_RESPONSE,
                2,
                "x",
            );
            apply_fx_drag_result(snap, layer, &resp, out, |fx, v| fx.wave.camera_wind_response = v, |v| {
                ("animation.fx.set", json!({ "layer": lid, "wave": { "cameraWindResponse": v } }))
            });
            let readout = match snap.camera_wind_px_s {
                Some(v) => format!("Cam: {v:+.0} px/s"),
                None => tl!("No active camera").to_owned(),
            };
            ui.label(RichText::new(readout).size(9.5).color(t.text_dim));
        });
    }
}

fn draw_wave_section(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &AnimFxSnapshot,
    layer: &ActiveLayerFxSnap,
    out: &mut AnimFxCollect,
) {
    let lid = layer.id.0;
    if section_header_with_reset(ui, t, "spline", "Wave / Wind Sway", "Reset Wave", "Reset Wave parameters", !layer.locked) {
        out.commands.push(("animation.fx.clear", json!({ "layer": lid, "effect": "wave" })));
    }
    ui.add_enabled_ui(!layer.locked, |ui| {
        let mut enabled = layer.fx.wave.enabled;
        if ui.checkbox(&mut enabled, RichText::new(tl!("Enabled")).size(10.5)).changed() {
            out.commands.push(("animation.fx.set", json!({ "layer": lid, "wave": { "enabled": enabled } })));
        }
        draw_wave_sliders(ui, t, snap, layer, out);
        draw_wave_anchor_row(ui, t, snap, layer, out);
        draw_wave_camera_wind_row(ui, t, snap, layer, out);
    });
}

fn draw_turbulence_section(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &AnimFxSnapshot,
    layer: &ActiveLayerFxSnap,
    out: &mut AnimFxCollect,
) {
    let lid = layer.id.0;
    let tu = layer.display_fx.turbulence;
    let fctx = FxControlCtx { t, snap, layer };
    if section_header_with_reset(ui, t, "wand", "Swirl & Turbulence", "Reset Turbulence", "Reset Turbulence parameters", !layer.locked) {
        out.commands.push(("animation.fx.clear", json!({ "layer": lid, "effect": "turbulence" })));
    }
    ui.add_enabled_ui(!layer.locked, |ui| {
        let mut enabled = tu.enabled;
        if ui.checkbox(&mut enabled, RichText::new(tl!("Enabled")).size(10.5)).changed() {
            out.commands.push(("animation.fx.set", json!({ "layer": lid, "turbulence": { "enabled": enabled } })));
        }
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
            ui.label(RichText::new(tl!("Strength")).size(10.5).color(t.text_dim));
            keyable_fx_drag_control(
                ui,
                &fctx,
                KeyableFxFieldSpec {
                    id: egui::Id::unique(("afx-turb-str", lid)),
                    ch: AnimChannelId::FxTurbStrength,
                    stored: tu.strength_px,
                    speed: 0.5,
                    range: 0.0..=MAX_ANIM_FX_AMPLITUDE_PX,
                    decimals: 1,
                    suffix: " px",
                },
                out,
                |fx, v| fx.turbulence.strength_px = v,
                |v| ("animation.fx.set", json!({ "layer": lid, "turbulence": { "strengthPx": v } })),
            );
            ui.label(RichText::new(tl!("Scale")).size(10.5).color(t.text_dim));
            keyable_fx_drag_control(
                ui,
                &fctx,
                KeyableFxFieldSpec {
                    id: egui::Id::unique(("afx-turb-scale", lid)),
                    ch: AnimChannelId::FxTurbScale,
                    stored: tu.scale_px,
                    speed: 2.0,
                    range: MIN_WAVELENGTH_PX..=MAX_WAVELENGTH_PX,
                    decimals: 1,
                    suffix: " px",
                },
                out,
                |fx, v| fx.turbulence.scale_px = v,
                |v| ("animation.fx.set", json!({ "layer": lid, "turbulence": { "scalePx": v } })),
            );
        });
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
            ui.label(RichText::new(tl!("Speed")).size(10.5).color(t.text_dim));
            keyable_fx_drag_control(
                ui,
                &fctx,
                KeyableFxFieldSpec {
                    id: egui::Id::unique(("afx-turb-spd", lid)),
                    ch: AnimChannelId::FxTurbSpeed,
                    stored: tu.speed_hz,
                    speed: 0.02,
                    range: 0.0..=MAX_ANIM_FX_FREQ_HZ,
                    decimals: 2,
                    suffix: " Hz",
                },
                out,
                |fx, v| fx.turbulence.speed_hz = v,
                |v| ("animation.fx.set", json!({ "layer": lid, "turbulence": { "speedHz": v } })),
            );
            ui.label(RichText::new(tl!("Octaves")).size(10.5).color(t.text_dim));
            let oct = drag_u32_control(
                ui,
                egui::Id::unique(("afx-turb-oct", lid)),
                u32::from(tu.octaves),
                0.08,
                u32::from(MIN_TURBULENCE_OCTAVES)..=u32::from(MAX_TURBULENCE_OCTAVES),
                "",
            );
            apply_fx_u32_drag_result(snap, layer, &oct, out, |fx, v| fx.turbulence.octaves = v as u8, |v| {
                ("animation.fx.set", json!({ "layer": lid, "turbulence": { "octaves": v } }))
            });
        });
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
            ui.label(RichText::new(tl!("Swirl")).size(10.5).color(t.text_dim));
            keyable_fx_drag_control(
                ui,
                &fctx,
                KeyableFxFieldSpec {
                    id: egui::Id::unique(("afx-turb-swirl", lid)),
                    ch: AnimChannelId::FxTurbSwirl,
                    stored: tu.swirl_amount,
                    speed: 0.02,
                    range: -1.0..=1.0,
                    decimals: 2,
                    suffix: "",
                },
                out,
                |fx, v| fx.turbulence.swirl_amount = v,
                |v| ("animation.fx.set", json!({ "layer": lid, "turbulence": { "swirlAmount": v } })),
            );
            ui.label(RichText::new(tl!("Seed")).size(10.5).color(t.text_dim));
            let sd = drag_u32_control(ui, egui::Id::unique(("afx-turb-seed", lid)), tu.seed, 1.0, 0..=u32::MAX, "");
            apply_fx_u32_drag_result(snap, layer, &sd, out, |fx, v| fx.turbulence.seed = v, |v| {
                ("animation.fx.set", json!({ "layer": lid, "turbulence": { "seed": v } }))
            });
            if compact_pill_button(ui, t, "+1", false).on_hover_text(tl!("Next turbulence seed")).clicked() {
                let next_seed = tu.seed.wrapping_add(1);
                out.commands.push(("animation.fx.set", json!({ "layer": lid, "turbulence": { "seed": next_seed } })));
            }
        });
    });
}

fn draw_line_boil_master_row(
    ui: &mut egui::Ui,
    t: &Tokens,
    layer: &ActiveLayerFxSnap,
    state: &AnimFxUiState,
    out: &mut AnimFxCollect,
) {
    let lid = layer.id.0;
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
        let (icon_rect, _) = ui.allocate_exact_size(vec2(14.0, 14.0), Sense::hover());
        crate::icons::paint(ui, icon_rect, "pencil", 12.0, t.accent_text);
        let mut enabled = layer.fx.line_boil.enabled;
        if ui.checkbox(&mut enabled, RichText::new(tl!("Boil Enabled")).size(10.5)).changed() {
            out.commands.push(("animation.fx.set", json!({ "layer": lid, "lineBoil": { "enabled": enabled } })));
        }
        for (lbl, preset_id) in [("Boil 2s", "lineBoil"), ("Heavy 4s", "heavyBoil")] {
            if compact_pill_button(ui, t, tl!(lbl), false).clicked() {
                out.commands.push((
                    "animation.fx.applyPreset",
                    json!({
                        "layer": lid,
                        "preset": preset_id,
                        "resetMask": state.reset_mask_on_preset,
                    }),
                ));
            }
        }
        if crate::icons::button_with_icon_size(ui, "rotate-cw", 18.0, 11.0, false, tl!("Reset Line Boil"))
            .on_hover_text(tl!("Reset Line Boil parameters"))
            .clicked()
        {
            out.commands.push(("animation.fx.clear", json!({ "layer": lid, "effect": "lineBoil" })));
        }
    });
}

fn draw_line_boil_displacement_row(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &AnimFxSnapshot,
    layer: &ActiveLayerFxSnap,
    out: &mut AnimFxCollect,
) {
    let lid = layer.id.0;
    let lb = layer.display_fx.line_boil;
    let fctx = FxControlCtx { t, snap, layer };
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
        ui.label(RichText::new(tl!("Amp")).size(10.5).color(t.text_dim));
        keyable_fx_drag_control(
            ui,
            &fctx,
            KeyableFxFieldSpec {
                id: egui::Id::unique(("afx-boil-amp", lid)),
                ch: AnimChannelId::FxLineBoilAmplitude,
                stored: lb.amplitude_px,
                speed: 0.2,
                range: 0.0..=MAX_LINE_BOIL_AMPLITUDE_PX,
                decimals: 1,
                suffix: " px",
            },
            out,
            |fx, v| fx.line_boil.amplitude_px = v,
            |v| ("animation.fx.set", json!({ "layer": lid, "lineBoil": { "amplitudePx": v } })),
        );
        ui.label(RichText::new(tl!("Scale")).size(10.5).color(t.text_dim));
        keyable_fx_drag_control(
            ui,
            &fctx,
            KeyableFxFieldSpec {
                id: egui::Id::unique(("afx-boil-scale", lid)),
                ch: AnimChannelId::FxLineBoilScale,
                stored: lb.scale_px,
                speed: 1.0,
                range: MIN_LINE_BOIL_SCALE_PX..=MAX_LINE_BOIL_SCALE_PX,
                decimals: 1,
                suffix: " px",
            },
            out,
            |fx, v| fx.line_boil.scale_px = v,
            |v| ("animation.fx.set", json!({ "layer": lid, "lineBoil": { "scalePx": v } })),
        );
    });
}

fn draw_line_boil_hold_row(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &AnimFxSnapshot,
    layer: &ActiveLayerFxSnap,
    out: &mut AnimFxCollect,
) {
    let lid = layer.id.0;
    let lb = layer.fx.line_boil;
    let fx_active = layer.fx.enabled && layer.fx.line_boil.enabled;
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
        ui.label(RichText::new(tl!("Hold")).size(10.5).color(t.text_dim));
        let match_tip = format!("Match Timeline Step ({})", snap.timeline_step);
        if compact_pill_button(ui, t, tl!("Match"), fx_active && lb.hold_frames == 0)
            .on_hover_text(match_tip)
            .clicked()
        {
            out.commands.push(("animation.fx.set", json!({ "layer": lid, "lineBoil": { "holdFrames": 0u32 } })));
        }
        for (lbl, h) in [("1s", 1u32), ("2s", 2u32), ("3s", 3u32), ("4s", 4u32)] {
            if compact_pill_button(ui, t, lbl, fx_active && lb.hold_frames == h).clicked() {
                out.commands.push(("animation.fx.set", json!({ "layer": lid, "lineBoil": { "holdFrames": h } })));
            }
        }
        let hold = drag_u32_control(
            ui,
            egui::Id::unique(("afx-boil-hold", lid)),
            lb.hold_frames,
            0.1,
            0..=MAX_LINE_BOIL_HOLD_FRAMES,
            " f",
        );
        apply_fx_step_hold_drag_result(snap, layer, "Line Boil Hold", &hold, out, |fx, v| fx.line_boil.hold_frames = v, |v| {
            ("animation.fx.set", json!({ "layer": lid, "lineBoil": { "holdFrames": v } }))
        });
    });
}

fn draw_line_boil_cycle_seed_row(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &AnimFxSnapshot,
    layer: &ActiveLayerFxSnap,
    out: &mut AnimFxCollect,
) {
    let lid = layer.id.0;
    let lb = layer.fx.line_boil;
    let fx_active = layer.fx.enabled && layer.fx.line_boil.enabled;
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
        ui.label(RichText::new(tl!("Cycle")).size(10.5).color(t.text_dim));
        for (lbl, s) in [("Free", 0u8), ("3-Step", 3u8), ("4-Step", 4u8)] {
            if compact_pill_button(ui, t, tl!(lbl), fx_active && lb.loop_steps == s).clicked() {
                out.commands.push(("animation.fx.set", json!({ "layer": lid, "lineBoil": { "loopSteps": s } })));
            }
        }
        let lp = drag_u32_control(
            ui,
            egui::Id::unique(("afx-boil-loop", lid)),
            u32::from(lb.loop_steps),
            0.1,
            0..=u32::from(MAX_LINE_BOIL_LOOP_STEPS),
            "",
        );
        apply_fx_u32_drag_result(snap, layer, &lp, out, |fx, v| fx.line_boil.loop_steps = v as u8, |v| {
            ("animation.fx.set", json!({ "layer": lid, "lineBoil": { "loopSteps": v } }))
        });
        ui.label(RichText::new(tl!("Seed")).size(10.5).color(t.text_dim));
        let sd = drag_u32_control(ui, egui::Id::unique(("afx-boil-seed", lid)), lb.seed, 1.0, 0..=u32::MAX, "");
        apply_fx_u32_drag_result(snap, layer, &sd, out, |fx, v| fx.line_boil.seed = v, |v| {
            ("animation.fx.set", json!({ "layer": lid, "lineBoil": { "seed": v } }))
        });
        if compact_pill_button(ui, t, "+1", false).on_hover_text(tl!("Next line boil seed")).clicked() {
            let next_seed = lb.seed.wrapping_add(1);
            out.commands.push(("animation.fx.set", json!({ "layer": lid, "lineBoil": { "seed": next_seed } })));
        }
    });
}

fn draw_line_boil_section(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &AnimFxSnapshot,
    layer: &ActiveLayerFxSnap,
    state: &AnimFxUiState,
    out: &mut AnimFxCollect,
) {
    let lid = layer.id.0;
    let title = if layer.fx.line_boil.enabled {
        tl!("Stepped Line Boil (ON)")
    } else {
        tl!("Stepped Line Boil")
    };
    egui::CollapsingHeader::new(RichText::new(title).size(11.0).strong().color(t.text))
        .id_salt(egui::Id::unique(("afx-boil-collapse", lid)))
        .default_open(layer.fx.line_boil.enabled)
        .show(ui, |ui| {
            ui.add_enabled_ui(!layer.locked, |ui| {
                draw_line_boil_master_row(ui, t, layer, state, out);
                draw_line_boil_displacement_row(ui, t, snap, layer, out);
                draw_line_boil_hold_row(ui, t, snap, layer, out);
                draw_line_boil_cycle_seed_row(ui, t, snap, layer, out);
            });
        });
}

fn draw_drift_master_row(
    ui: &mut egui::Ui,
    t: &Tokens,
    layer: &ActiveLayerFxSnap,
    state: &AnimFxUiState,
    out: &mut AnimFxCollect,
) {
    let lid = layer.id.0;
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
        let (icon_rect, _) = ui.allocate_exact_size(vec2(14.0, 14.0), Sense::hover());
        crate::icons::paint(ui, icon_rect, "arrow-left-right", 12.0, t.accent_text);
        let mut enabled = layer.fx.drift.enabled;
        if ui.checkbox(&mut enabled, RichText::new(tl!("Drift Enabled")).size(10.5)).changed() {
            out.commands.push(("animation.fx.set", json!({ "layer": lid, "drift": { "enabled": enabled } })));
        }
        if compact_pill_button(ui, t, tl!("Clouds"), false).clicked() {
            out.commands.push((
                "animation.fx.applyPreset",
                json!({
                    "layer": lid,
                    "preset": "scrollingClouds",
                    "resetMask": state.reset_mask_on_preset,
                }),
            ));
        }
        if crate::icons::button_with_icon_size(ui, "rotate-cw", 18.0, 11.0, false, tl!("Reset Drift"))
            .on_hover_text(tl!("Reset Drift parameters"))
            .clicked()
        {
            out.commands.push(("animation.fx.clear", json!({ "layer": lid, "effect": "drift" })));
        }
    });
}

fn draw_drift_speed_row(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &AnimFxSnapshot,
    layer: &ActiveLayerFxSnap,
    out: &mut AnimFxCollect,
) {
    let lid = layer.id.0;
    let dr = layer.display_fx.drift;
    let fctx = FxControlCtx { t, snap, layer };
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
        ui.label(RichText::new(tl!("Speed X")).size(10.5).color(t.text_dim));
        keyable_fx_drag_control(
            ui,
            &fctx,
            KeyableFxFieldSpec {
                id: egui::Id::unique(("afx-drift-sx", lid)),
                ch: AnimChannelId::FxDriftSpeedX,
                stored: dr.speed_x_px_s,
                speed: 2.0,
                range: -MAX_DRIFT_SPEED_PX_S..=MAX_DRIFT_SPEED_PX_S,
                decimals: 1,
                suffix: " px/s",
            },
            out,
            |fx, v| fx.drift.speed_x_px_s = v,
            |v| ("animation.fx.set", json!({ "layer": lid, "drift": { "speedXPxS": v } })),
        );
        ui.label(RichText::new(tl!("Speed Y")).size(10.5).color(t.text_dim));
        keyable_fx_drag_control(
            ui,
            &fctx,
            KeyableFxFieldSpec {
                id: egui::Id::unique(("afx-drift-sy", lid)),
                ch: AnimChannelId::FxDriftSpeedY,
                stored: dr.speed_y_px_s,
                speed: 2.0,
                range: -MAX_DRIFT_SPEED_PX_S..=MAX_DRIFT_SPEED_PX_S,
                decimals: 1,
                suffix: " px/s",
            },
            out,
            |fx, v| fx.drift.speed_y_px_s = v,
            |v| ("animation.fx.set", json!({ "layer": lid, "drift": { "speedYPxS": v } })),
        );
    });
}

fn draw_drift_wrap_row(ui: &mut egui::Ui, t: &Tokens, layer: &ActiveLayerFxSnap, out: &mut AnimFxCollect) {
    let lid = layer.id.0;
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(6.0, 3.0);
        let mut wrap_x = layer.fx.drift.wrap_x;
        if ui.checkbox(&mut wrap_x, RichText::new(tl!("Wrap X")).size(10.5)).changed() {
            out.commands.push(("animation.fx.set", json!({ "layer": lid, "drift": { "wrapX": wrap_x } })));
        }
        let mut wrap_y = layer.fx.drift.wrap_y;
        if ui.checkbox(&mut wrap_y, RichText::new(tl!("Wrap Y")).size(10.5)).changed() {
            out.commands.push(("animation.fx.set", json!({ "layer": lid, "drift": { "wrapY": wrap_y } })));
        }
    });
    if layer.fx.drift.enabled && (layer.fx.drift.wrap_x || layer.fx.drift.wrap_y) && layer.fx.timing.seamless_loop {
        ui.label(
            RichText::new(tl!("Seamless Loop snaps wrapped scroll to whole canvas wraps per cycle."))
                .size(9.5)
                .color(t.text_dim),
        );
    }
}

fn draw_drift_section(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &AnimFxSnapshot,
    layer: &ActiveLayerFxSnap,
    state: &AnimFxUiState,
    out: &mut AnimFxCollect,
) {
    let lid = layer.id.0;
    let title = if layer.fx.drift.enabled {
        tl!("Seamless Drift / Scroll (ON)")
    } else {
        tl!("Seamless Drift / Scroll")
    };
    egui::CollapsingHeader::new(RichText::new(title).size(11.0).strong().color(t.text))
        .id_salt(egui::Id::unique(("afx-drift-collapse", lid)))
        .default_open(layer.fx.drift.enabled)
        .show(ui, |ui| {
            ui.add_enabled_ui(!layer.locked, |ui| {
                draw_drift_master_row(ui, t, layer, state, out);
                draw_drift_speed_row(ui, t, snap, layer, out);
                draw_drift_wrap_row(ui, t, layer, out);
            });
        });
}

fn draw_pin_brush_controls(
    ui: &mut egui::Ui,
    t: &Tokens,
    locked: bool,
    has_mask: bool,
    state: &AnimFxUiState,
    out: &mut AnimFxCollect,
) {
    let (mut radius, mut hardness, mut strength) = state.sanitized_pin_brush();
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
        ui.add_enabled_ui(!locked, |ui| {
            if compact_icon_pill_button(ui, t, "brush", tl!("Pin Brush"), state.pin_brush_active)
                .on_hover_text(tl!("Paint Motion Pin Mask directly on canvas (Alt flips Pin/Move, Esc exits)"))
                .clicked()
            {
                out.set_pin_brush_active = Some(!state.pin_brush_active);
            }
            if compact_pill_button(ui, t, tl!("Pin"), state.pin_brush_active && state.pin_brush_mode_pin)
                .on_hover_text(tl!("Pin pixels in place (0.0 motion)"))
                .clicked()
                && !state.pin_brush_mode_pin
            {
                out.set_pin_brush_mode_pin = Some(true);
            }
            if compact_pill_button(ui, t, tl!("Move"), state.pin_brush_active && !state.pin_brush_mode_pin)
                .on_hover_text(tl!("Allow pixels to move (1.0 motion)"))
                .clicked()
                && state.pin_brush_mode_pin
            {
                out.set_pin_brush_mode_pin = Some(false);
            }
        });
        let mask_visible = has_mask && state.show_mask_overlay;
        let eye_icon = if mask_visible { "eye" } else { "eye-off" };
        ui.add_enabled_ui(has_mask, |ui| {
            if compact_icon_pill_button(ui, t, eye_icon, tl!("Show Mask"), mask_visible)
                .on_hover_text(tl!("Toggle translucent rubylith Motion Pin Mask overlay on canvas"))
                .clicked()
            {
                out.set_show_mask_overlay = Some(!state.show_mask_overlay);
            }
        });
    });
    ui.add_enabled_ui(!locked, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
            ui.label(RichText::new(tl!("Size")).size(10.0).color(t.text_dim));
            if ui
                .add(egui::DragValue::new(&mut radius).speed(1.0).range(1.0..=1_500.0).fixed_decimals(0).suffix(" px"))
                .changed()
            {
                out.set_pin_brush_radius = Some(sanitize_pin_radius(radius));
            }
            ui.label(RichText::new(tl!("Hardness")).size(10.0).color(t.text_dim));
            if ui
                .add(egui::DragValue::new(&mut hardness).speed(0.02).range(0.0..=1.0).fixed_decimals(2))
                .changed()
            {
                out.set_pin_brush_hardness = Some(sanitize_pin_hardness(hardness));
            }
            ui.label(RichText::new(tl!("Strength")).size(10.0).color(t.text_dim));
            if ui
                .add(egui::DragValue::new(&mut strength).speed(0.02).range(0.01..=1.0).fixed_decimals(2))
                .changed()
            {
                out.set_pin_brush_strength = Some(sanitize_pin_strength(strength));
            }
        });
    });
}

fn draw_motion_mask_matte_row(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &AnimFxSnapshot,
    layer: &ActiveLayerFxSnap,
    out: &mut AnimFxCollect,
) {
    let lid = layer.id.0;
    let cur_matte = layer.fx.motion_mask.as_ref().and_then(|m| m.matte_layer);
    let pins_motion = layer.fx.motion_mask.as_ref().is_none_or(|m| m.matte_pins_motion);
    let selected_label = match cur_matte {
        None => tl!("None (Painted)").to_owned(),
        Some(mid) => snap
            .layer_choices
            .iter()
            .find(|(id, _)| *id == mid)
            .map_or_else(|| format!("Layer {}", mid.0), |(_, name)| name.clone()),
    };
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
        ui.label(RichText::new(tl!("Matte Layer")).size(10.5).color(t.text_dim));
        craft_ui::ComboBox::from_id_salt(egui::Id::unique(("afx-mask-matte", lid)))
            .width(110.0)
            .selected_text(selected_label)
            .show_ui(ui, |ui| {
                if ui.selectable_label(cur_matte.is_none(), tl!("None (Painted)")).clicked() {
                    out.commands.push(("animation.fx.mask.edit", json!({ "layer": lid, "matteLayer": Value::Null })));
                }
                for (cid, cname) in &snap.layer_choices {
                    if ui.selectable_label(cur_matte == Some(*cid), cname.as_str()).clicked() {
                        let params = if layer.fx.motion_mask.as_ref().is_some_and(|m| !m.enabled) {
                                json!({ "layer": lid, "matteLayer": cid.0, "enabled": true })
                            } else {
                                json!({ "layer": lid, "matteLayer": cid.0 })
                            };
                            out.commands.push(("animation.fx.mask.edit", params));
                    }
                }
            });
    });
    if cur_matte.is_some() {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(3.0, 3.0);
            if compact_pill_button(ui, t, tl!("Pin Matte"), pins_motion).clicked() {
                out.commands.push(("animation.fx.mask.edit", json!({ "layer": lid, "mattePinsMotion": true })));
            }
            if compact_pill_button(ui, t, tl!("Move Inside"), !pins_motion).clicked() {
                out.commands.push(("animation.fx.mask.edit", json!({ "layer": lid, "mattePinsMotion": false })));
            }
        });
    }
}

fn draw_motion_mask_section(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &AnimFxSnapshot,
    layer: &ActiveLayerFxSnap,
    state: &AnimFxUiState,
    out: &mut AnimFxCollect,
) {
    let lid = layer.id.0;
    let has_mask = layer.fx.motion_mask.is_some();
    egui::CollapsingHeader::new(RichText::new(tl!("Motion Pin Mask")).size(11.0).strong().color(t.text))
        .id_salt(egui::Id::unique(("afx-mask-collapse", lid)))
        .default_open(has_mask)
        .show(ui, |ui| {
            let mask_enabled = layer.fx.motion_mask.as_ref().is_none_or(|m| m.enabled);
            let mask_invert = layer.fx.motion_mask.as_ref().is_some_and(|m| m.invert);
            let mask_feather = layer.fx.motion_mask.as_ref().map_or(0.0, |m| m.feather_px);
            draw_pin_brush_controls(ui, t, layer.locked, has_mask, state, out);
            ui.add_space(2.0);
            ui.add_enabled_ui(!layer.locked, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = vec2(6.0, 3.0);
                    let mut en = mask_enabled;
                    if ui.checkbox(&mut en, RichText::new(tl!("Mask Enabled")).size(10.5)).changed() {
                        out.commands.push(("animation.fx.mask.edit", json!({ "layer": lid, "enabled": en })));
                    }
                    let mut inv = mask_invert;
                    if ui.checkbox(&mut inv, RichText::new(tl!("Invert Display")).size(10.5)).changed() {
                        out.commands.push(("animation.fx.mask.edit", json!({ "layer": lid, "invertFlag": inv })));
                    }
                });
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
                    ui.label(RichText::new(tl!("Feather")).size(10.5).color(t.text_dim));
                    let fth = drag_f32_control(ui, egui::Id::unique(("afx-mask-feather", lid)), mask_feather, 0.5, 0.0..=MAX_MASK_FEATHER_PX, 1, " px");
                    apply_fx_drag_result(
                        snap,
                        layer,
                        &fth,
                        out,
                        |fx, v| {
                            let m = fx.motion_mask.get_or_insert_with(AnimFxMask::full_motion);
                            m.feather_px = v;
                        },
                        |v| ("animation.fx.mask.edit", json!({ "layer": lid, "featherPx": v })),
                    );
                });
                draw_motion_mask_matte_row(ui, t, snap, layer, out);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = vec2(3.0, 3.0);
                    for (lbl, op) in [("Pin All", "pinAll"), ("Move All", "moveAll"), ("Invert", "invert")] {
                        if compact_pill_button(ui, t, tl!(lbl), false).clicked() {
                            out.commands.push(("animation.fx.mask.edit", json!({ "layer": lid, "op": op })));
                        }
                    }
                    ui.add_enabled_ui(snap.has_selection, |ui| {
                        if compact_pill_button(ui, t, tl!("From Sel"), false)
                            .on_hover_text(tl!("Build motion mask from active selection"))
                            .clicked()
                        {
                            out.commands.push((
                                "animation.fx.mask.edit",
                                json!({ "layer": lid, "op": "fromSelection", "pinSelection": state.pin_selection_mode }),
                            ));
                        }
                    });
                    let mode_lbl = if state.pin_selection_mode { tl!("Pin Sel") } else { tl!("Move Sel") };
                    if compact_pill_button(ui, t, mode_lbl, false)
                        .on_hover_text(tl!("Toggle whether From Sel pins or moves the selected pixels"))
                        .clicked()
                    {
                        out.set_pin_selection_mode = Some(!state.pin_selection_mode);
                    }
                    ui.add_enabled_ui(has_mask, |ui| {
                        if compact_pill_button(ui, t, tl!("Clear Mask"), false).clicked() {
                            out.commands.push(("animation.fx.mask.edit", json!({ "layer": lid, "op": "clear" })));
                        }
                    });
                });
            });
        });
}

fn apply_light_rays_origin_preset(
    snap: &AnimFxSnapshot,
    layer: &ActiveLayerFxSnap,
    ox: f32,
    oy: f32,
    out: &mut AnimFxCollect,
) {
    let lid = layer.id.0;
    let frame = snap.frame as u32;
    let sx_state = channel_key_state(&layer.committed_motion, AnimChannelId::FxLightRaysSourceX, frame);
    let sy_state = channel_key_state(&layer.committed_motion, AnimChannelId::FxLightRaysSourceY, frame);
    if sx_state == ChannelKeyState::Static && sy_state == ChannelKeyState::Static {
        out.commands.push(("animation.fx.set", json!({ "layer": lid, "lightRays": { "sourceX": ox, "sourceY": oy } })));
        return;
    }
    if layer.locked {
        return;
    }
    if sx_state == ChannelKeyState::Static {
        out.commands.push(("animation.fx.set", json!({ "layer": lid, "lightRays": { "sourceX": ox } })));
    }
    if sy_state == ChannelKeyState::Static {
        out.commands.push(("animation.fx.set", json!({ "layer": lid, "lightRays": { "sourceY": oy } })));
    }
    let mut non_static = Vec::with_capacity(2);
    if sx_state != ChannelKeyState::Static {
        non_static.push((AnimChannelId::FxLightRaysSourceX, ox));
    }
    if sy_state != ChannelKeyState::Static {
        non_static.push((AnimChannelId::FxLightRaysSourceY, oy));
    }
    let any_keyed = sx_state == ChannelKeyState::Keyed || sy_state == ChannelKeyState::Keyed;
    if snap.auto_key || any_keyed {
        out.set_motion_live_preview = Some(None);
        let mut channels = serde_json::Map::new();
        for &(ch, val) in &non_static {
            channels.insert(ch.id().to_owned(), json!(val));
        }
        let mut body = serde_json::Map::new();
        body.insert("layer".into(), json!(lid));
        body.insert("frame".into(), json!(frame));
        body.insert("channels".into(), Value::Object(channels));
        if !any_keyed {
            body.insert(
                "interp".into(),
                crate::panels::timeline_layer_graph::motion_interp_json_val(snap.default_tangent),
            );
        }
        out.commands.push(("animation.motion.setKey", Value::Object(body)));
    } else {
        out.set_motion_live_preview = Some(Some(preview_motion_with_channels(
            snap.doc_id,
            lid,
            snap.frame,
            &layer.effective_motion,
            &non_static,
            false,
        )));
    }
}

fn draw_light_rays_origin_row(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &AnimFxSnapshot,
    layer: &ActiveLayerFxSnap,
    out: &mut AnimFxCollect,
) {
    let lid = layer.id.0;
    let lr = layer.display_fx.light_rays;
    let fctx = FxControlCtx { t, snap, layer };
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
        ui.label(RichText::new(tl!("Source X")).size(10.5).color(t.text_dim));
        keyable_fx_drag_control(
            ui,
            &fctx,
            KeyableFxFieldSpec {
                id: egui::Id::unique(("afx-lr-sx", lid)),
                ch: AnimChannelId::FxLightRaysSourceX,
                stored: lr.source_x,
                speed: 0.01,
                range: -1.0..=2.0,
                decimals: 2,
                suffix: "",
            },
            out,
            |fx, v| fx.light_rays.source_x = v,
            |v| ("animation.fx.set", json!({ "layer": lid, "lightRays": { "sourceX": v } })),
        );
        ui.label(RichText::new(tl!("Source Y")).size(10.5).color(t.text_dim));
        keyable_fx_drag_control(
            ui,
            &fctx,
            KeyableFxFieldSpec {
                id: egui::Id::unique(("afx-lr-sy", lid)),
                ch: AnimChannelId::FxLightRaysSourceY,
                stored: lr.source_y,
                speed: 0.01,
                range: -1.0..=2.0,
                decimals: 2,
                suffix: "",
            },
            out,
            |fx, v| fx.light_rays.source_y = v,
            |v| ("animation.fx.set", json!({ "layer": lid, "lightRays": { "sourceY": v } })),
        );
    });
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(3.0, 3.0);
        let fx_active = layer.fx.enabled && layer.fx.light_rays.enabled;
        for (lbl, ox, oy) in [("Top", 0.5_f32, 0.0_f32), ("TL", 0.0, 0.0), ("TR", 1.0, 0.0), ("Center", 0.5, 0.5)] {
            let active = fx_active && (lr.source_x - ox).abs() < 0.01 && (lr.source_y - oy).abs() < 0.01;
            if compact_pill_button(ui, t, lbl, active).clicked() {
                apply_light_rays_origin_preset(snap, layer, ox, oy, out);
            }
        }
    });
}

fn draw_light_rays_params(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &AnimFxSnapshot,
    layer: &ActiveLayerFxSnap,
    out: &mut AnimFxCollect,
) {
    let lid = layer.id.0;
    let lr = layer.display_fx.light_rays;
    let fctx = FxControlCtx { t, snap, layer };
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
        ui.label(RichText::new(tl!("Intensity")).size(10.5).color(t.text_dim));
        keyable_fx_drag_control(
            ui,
            &fctx,
            KeyableFxFieldSpec {
                id: egui::Id::unique(("afx-lr-int", lid)),
                ch: AnimChannelId::FxLightRaysIntensity,
                stored: lr.intensity,
                speed: 0.02,
                range: 0.0..=3.0,
                decimals: 2,
                suffix: "",
            },
            out,
            |fx, v| fx.light_rays.intensity = v,
            |v| ("animation.fx.set", json!({ "layer": lid, "lightRays": { "intensity": v } })),
        );
        ui.label(RichText::new(tl!("Length")).size(10.5).color(t.text_dim));
        keyable_fx_drag_control(
            ui,
            &fctx,
            KeyableFxFieldSpec {
                id: egui::Id::unique(("afx-lr-len", lid)),
                ch: AnimChannelId::FxLightRaysLength,
                stored: lr.length,
                speed: 0.02,
                range: 0.05..=2.0,
                decimals: 2,
                suffix: "",
            },
            out,
            |fx, v| fx.light_rays.length = v,
            |v| ("animation.fx.set", json!({ "layer": lid, "lightRays": { "length": v } })),
        );
    });
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
        ui.label(RichText::new(tl!("Threshold")).size(10.5).color(t.text_dim));
        keyable_fx_drag_control(
            ui,
            &fctx,
            KeyableFxFieldSpec {
                id: egui::Id::unique(("afx-lr-thr", lid)),
                ch: AnimChannelId::FxLightRaysThreshold,
                stored: lr.threshold,
                speed: 0.01,
                range: 0.0..=1.0,
                decimals: 2,
                suffix: "",
            },
            out,
            |fx, v| fx.light_rays.threshold = v,
            |v| ("animation.fx.set", json!({ "layer": lid, "lightRays": { "threshold": v } })),
        );
        ui.label(RichText::new(tl!("Samples")).size(10.5).color(t.text_dim));
        let smp = drag_u32_control(
            ui,
            egui::Id::unique(("afx-lr-smp", lid)),
            u32::from(lr.samples),
            0.25,
            u32::from(MIN_LIGHT_RAYS_SAMPLES)..=u32::from(MAX_LIGHT_RAYS_SAMPLES),
            "",
        );
        apply_fx_u32_drag_result(snap, layer, &smp, out, |fx, v| fx.light_rays.samples = v as u8, |v| {
            ("animation.fx.set", json!({ "layer": lid, "lightRays": { "samples": v } }))
        });
    });
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
        ui.label(RichText::new(tl!("Shimmer")).size(10.5).color(t.text_dim));
        keyable_fx_drag_control(
            ui,
            &fctx,
            KeyableFxFieldSpec {
                id: egui::Id::unique(("afx-lr-sh", lid)),
                ch: AnimChannelId::FxLightRaysShimmer,
                stored: lr.shimmer_amount,
                speed: 0.01,
                range: 0.0..=1.0,
                decimals: 2,
                suffix: "",
            },
            out,
            |fx, v| fx.light_rays.shimmer_amount = v,
            |v| ("animation.fx.set", json!({ "layer": lid, "lightRays": { "shimmerAmount": v } })),
        );
        ui.label(RichText::new(tl!("Shimmer Speed")).size(10.5).color(t.text_dim));
        let sp = drag_f32_control(ui, egui::Id::unique(("afx-lr-shspd", lid)), lr.shimmer_speed, 0.02, 0.0..=MAX_ANIM_FX_FREQ_HZ, 2, " Hz");
        apply_fx_drag_result(snap, layer, &sp, out, |fx, v| fx.light_rays.shimmer_speed = v, |v| {
            ("animation.fx.set", json!({ "layer": lid, "lightRays": { "shimmerSpeed": v } }))
        });
    });
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(6.0, 3.0);
        ui.label(RichText::new(tl!("Color")).size(10.5).color(t.text_dim));
        let mut rgb = rgb_f32_to_u8(lr.color_rgb);
        if crate::widgets::color_edit_button_srgb(ui, &mut rgb, tl!("Light Rays Color")).changed() {
            out.commands.push(("animation.fx.set", json!({ "layer": lid, "lightRays": { "colorRgb": rgb_u8_to_f32(rgb) } })));
        }
        let mut add = lr.blend_additive;
        if ui.checkbox(&mut add, RichText::new(tl!("Additive Blend")).size(10.5)).changed() {
            out.commands.push(("animation.fx.set", json!({ "layer": lid, "lightRays": { "blendAdditive": add } })));
        }
    });
}

fn draw_light_rays_occluder_row(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &AnimFxSnapshot,
    layer: &ActiveLayerFxSnap,
    out: &mut AnimFxCollect,
) {
    let lid = layer.id.0;
    let lr = layer.fx.light_rays;
    let selected_label = match lr.occluder_layer {
        None => tl!("None").to_owned(),
        Some(oid) => snap
            .layer_choices
            .iter()
            .find(|(id, _)| *id == oid)
            .map_or_else(|| format!("Layer {}", oid.0), |(_, name)| name.clone()),
    };
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
        ui.label(RichText::new(tl!("Occluder")).size(10.5).color(t.text_dim));
        craft_ui::ComboBox::from_id_salt(egui::Id::unique(("afx-lr-occluder", lid)))
            .width(110.0)
            .selected_text(selected_label)
            .show_ui(ui, |ui| {
                if ui.selectable_label(lr.occluder_layer.is_none(), tl!("None")).clicked() {
                    out.commands.push(("animation.fx.set", json!({ "layer": lid, "lightRays": { "occluderLayer": Value::Null } })));
                }
                for (cid, cname) in &snap.layer_choices {
                    if ui.selectable_label(lr.occluder_layer == Some(*cid), cname.as_str()).clicked() {
                        out.commands.push(("animation.fx.set", json!({ "layer": lid, "lightRays": { "occluderLayer": cid.0 } })));
                    }
                }
            });
    });
    if lr.occluder_layer.is_some() {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
            ui.label(RichText::new(tl!("Strength")).size(10.5).color(t.text_dim));
            let st = drag_f32_control(ui, egui::Id::unique(("afx-lr-occ-str", lid)), lr.occluder_strength, 0.02, 0.0..=1.0, 2, "");
            apply_fx_drag_result(snap, layer, &st, out, |fx, v| fx.light_rays.occluder_strength = v, |v| {
                ("animation.fx.set", json!({ "layer": lid, "lightRays": { "occluderStrength": v } }))
            });
            let mut inv = lr.occluder_invert;
            if ui.checkbox(&mut inv, RichText::new(tl!("Invert (Window)")).size(10.5)).changed() {
                out.commands.push(("animation.fx.set", json!({ "layer": lid, "lightRays": { "occluderInvert": inv } })));
            }
        });
    }
}

fn draw_light_rays_section(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &AnimFxSnapshot,
    layer: &ActiveLayerFxSnap,
    out: &mut AnimFxCollect,
) {
    let lid = layer.id.0;
    if section_header_with_reset(ui, t, "sun", "Volumetric Light Rays", "Reset Light Rays", "Reset Light Rays parameters", !layer.locked) {
        out.commands.push(("animation.fx.clear", json!({ "layer": lid, "effect": "lightRays" })));
    }
    ui.add_enabled_ui(!layer.locked, |ui| {
        let mut enabled = layer.fx.light_rays.enabled;
        if ui.checkbox(&mut enabled, RichText::new(tl!("Enabled")).size(10.5)).changed() {
            out.commands.push(("animation.fx.set", json!({ "layer": lid, "lightRays": { "enabled": enabled } })));
        }
        draw_light_rays_origin_row(ui, t, snap, layer, out);
        draw_light_rays_params(ui, t, snap, layer, out);
        draw_light_rays_occluder_row(ui, t, snap, layer, out);
    });
}

fn draw_water_ripple_params(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &AnimFxSnapshot,
    layer: &ActiveLayerFxSnap,
    out: &mut AnimFxCollect,
) {
    let lid = layer.id.0;
    let wa = layer.display_fx.water;
    let fctx = FxControlCtx { t, snap, layer };
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
        ui.label(RichText::new(tl!("Horizon Y")).size(10.5).color(t.text_dim));
        keyable_fx_drag_control(
            ui,
            &fctx,
            KeyableFxFieldSpec {
                id: egui::Id::unique(("afx-wa-hy", lid)),
                ch: AnimChannelId::FxWaterHorizonY,
                stored: wa.horizon_y,
                speed: 0.01,
                range: 0.0..=1.0,
                decimals: 2,
                suffix: "",
            },
            out,
            |fx, v| fx.water.horizon_y = v,
            |v| ("animation.fx.set", json!({ "layer": lid, "water": { "horizonY": v } })),
        );
        ui.label(RichText::new(tl!("Ripple Amp")).size(10.5).color(t.text_dim));
        keyable_fx_drag_control(
            ui,
            &fctx,
            KeyableFxFieldSpec {
                id: egui::Id::unique(("afx-wa-amp", lid)),
                ch: AnimChannelId::FxWaterAmplitude,
                stored: wa.wave_amplitude_px,
                speed: 0.5,
                range: 0.0..=MAX_WATER_AMP_PX,
                decimals: 1,
                suffix: " px",
            },
            out,
            |fx, v| fx.water.wave_amplitude_px = v,
            |v| ("animation.fx.set", json!({ "layer": lid, "water": { "waveAmplitudePx": v } })),
        );
    });
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
        ui.label(RichText::new(tl!("Ripple Freq")).size(10.5).color(t.text_dim));
        keyable_fx_drag_control(
            ui,
            &fctx,
            KeyableFxFieldSpec {
                id: egui::Id::unique(("afx-wa-freq", lid)),
                ch: AnimChannelId::FxWaterFrequency,
                stored: wa.wave_frequency,
                speed: 0.5,
                range: 1.0..=80.0,
                decimals: 1,
                suffix: "",
            },
            out,
            |fx, v| fx.water.wave_frequency = v,
            |v| ("animation.fx.set", json!({ "layer": lid, "water": { "waveFrequency": v } })),
        );
        ui.label(RichText::new(tl!("Perspective")).size(10.5).color(t.text_dim));
        let per = drag_f32_control(ui, egui::Id::unique(("afx-wa-persp", lid)), wa.perspective_scale, 0.05, 0.0..=4.0, 2, "");
        apply_fx_drag_result(snap, layer, &per, out, |fx, v| fx.water.perspective_scale = v, |v| {
            ("animation.fx.set", json!({ "layer": lid, "water": { "perspectiveScale": v } }))
        });
        ui.label(RichText::new(tl!("Speed")).size(10.5).color(t.text_dim));
        keyable_fx_drag_control(
            ui,
            &fctx,
            KeyableFxFieldSpec {
                id: egui::Id::unique(("afx-wa-spd", lid)),
                ch: AnimChannelId::FxWaterSpeed,
                stored: wa.speed_hz,
                speed: 0.02,
                range: 0.0..=MAX_ANIM_FX_FREQ_HZ,
                decimals: 2,
                suffix: " Hz",
            },
            out,
            |fx, v| fx.water.speed_hz = v,
            |v| ("animation.fx.set", json!({ "layer": lid, "water": { "speedHz": v } })),
        );
    });
}

fn draw_water_appearance_params(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &AnimFxSnapshot,
    layer: &ActiveLayerFxSnap,
    out: &mut AnimFxCollect,
) {
    let lid = layer.id.0;
    let wa = layer.display_fx.water;
    let fctx = FxControlCtx { t, snap, layer };
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
        ui.label(RichText::new(tl!("Shimmer")).size(10.5).color(t.text_dim));
        keyable_fx_drag_control(
            ui,
            &fctx,
            KeyableFxFieldSpec {
                id: egui::Id::unique(("afx-wa-sh", lid)),
                ch: AnimChannelId::FxWaterShimmer,
                stored: wa.shimmer_strength,
                speed: 0.01,
                range: 0.0..=1.0,
                decimals: 2,
                suffix: "",
            },
            out,
            |fx, v| fx.water.shimmer_strength = v,
            |v| ("animation.fx.set", json!({ "layer": lid, "water": { "shimmerStrength": v } })),
        );
        ui.label(RichText::new(tl!("Reflection")).size(10.5).color(t.text_dim));
        keyable_fx_drag_control(
            ui,
            &fctx,
            KeyableFxFieldSpec {
                id: egui::Id::unique(("afx-wa-refl", lid)),
                ch: AnimChannelId::FxWaterReflectionOpacity,
                stored: wa.reflection_opacity,
                speed: 0.01,
                range: 0.0..=1.0,
                decimals: 2,
                suffix: "",
            },
            out,
            |fx, v| fx.water.reflection_opacity = v,
            |v| ("animation.fx.set", json!({ "layer": lid, "water": { "reflectionOpacity": v } })),
        );
        ui.label(RichText::new(tl!("Fade Depth")).size(10.5).color(t.text_dim));
        let fd = drag_f32_control(ui, egui::Id::unique(("afx-wa-fade", lid)), wa.fade_depth, 0.01, 0.0..=1.0, 2, "");
        apply_fx_drag_result(snap, layer, &fd, out, |fx, v| fx.water.fade_depth = v, |v| {
            ("animation.fx.set", json!({ "layer": lid, "water": { "fadeDepth": v } }))
        });
    });
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(6.0, 3.0);
        ui.label(RichText::new(tl!("Tint")).size(10.5).color(t.text_dim));
        let mut rgb = rgb_f32_to_u8(wa.tint_rgb);
        if crate::widgets::color_edit_button_srgb(ui, &mut rgb, tl!("Water Tint Color")).changed() {
            out.commands.push(("animation.fx.set", json!({ "layer": lid, "water": { "tintRgb": rgb_u8_to_f32(rgb) } })));
        }
        ui.label(RichText::new(tl!("Tint Opacity")).size(10.5).color(t.text_dim));
        let to = drag_f32_control(ui, egui::Id::unique(("afx-wa-tint-op", lid)), wa.tint_opacity, 0.01, 0.0..=1.0, 2, "");
        apply_fx_drag_result(snap, layer, &to, out, |fx, v| fx.water.tint_opacity = v, |v| {
            ("animation.fx.set", json!({ "layer": lid, "water": { "tintOpacity": v } }))
        });
    });
}

fn draw_water_section(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &AnimFxSnapshot,
    layer: &ActiveLayerFxSnap,
    out: &mut AnimFxCollect,
) {
    let lid = layer.id.0;
    if section_header_with_reset(ui, t, "droplet", "Water Reflection", "Reset Water", "Reset Water Reflection parameters", !layer.locked) {
        out.commands.push(("animation.fx.clear", json!({ "layer": lid, "effect": "water" })));
    }
    ui.add_enabled_ui(!layer.locked, |ui| {
        let mut enabled = layer.fx.water.enabled;
        if ui.checkbox(&mut enabled, RichText::new(tl!("Enabled")).size(10.5)).changed() {
            out.commands.push(("animation.fx.set", json!({ "layer": lid, "water": { "enabled": enabled } })));
        }
        draw_water_ripple_params(ui, t, snap, layer, out);
        draw_water_appearance_params(ui, t, snap, layer, out);
    });
}

#[derive(Clone, Copy)]
struct CelDialDraft {
    baseline: f32,
    angle: f32,
}

fn cel_dial_angle_deg(center: egui::Pos2, ptr: egui::Pos2, snap_shift: bool) -> f32 {
    let d = ptr - center;
    if d.length_sq() <= 1e-4 {
        return 0.0;
    }
    let raw = d.y.atan2(d.x).to_degrees().rem_euclid(360.0);
    if snap_shift {
        ((raw / 15.0).round() * 15.0).rem_euclid(360.0)
    } else {
        raw
    }
}

fn apply_cel_light_angle_preset(
    snap: &AnimFxSnapshot,
    layer: &ActiveLayerFxSnap,
    angle_deg: f32,
    out: &mut AnimFxCollect,
) {
    let lid = layer.id.0;
    let frame = snap.frame as u32;
    let angle = angle_deg.rem_euclid(360.0);
    let key_state = channel_key_state(&layer.committed_motion, AnimChannelId::FxCelLightAngle, frame);
    if key_state == ChannelKeyState::Static {
        out.set_live_preview = Some(None);
        out.commands.push(("animation.fx.set", json!({ "layer": lid, "celShading": { "lightAngleDeg": angle } })));
        return;
    }
    if layer.locked {
        return;
    }
    if snap.auto_key || key_state == ChannelKeyState::Keyed {
        out.set_motion_live_preview = Some(None);
        let mut body = serde_json::Map::new();
        body.insert("layer".into(), json!(lid));
        body.insert("frame".into(), json!(frame));
        body.insert("channel".into(), json!(AnimChannelId::FxCelLightAngle.id()));
        body.insert("value".into(), json!(angle));
        if key_state != ChannelKeyState::Keyed {
            body.insert(
                "interp".into(),
                crate::panels::timeline_layer_graph::motion_interp_json_val(snap.default_tangent),
            );
        }
        out.commands.push(("animation.motion.setKey", Value::Object(body)));
    } else {
        out.set_motion_live_preview = Some(Some(preview_motion_with_channels(
            snap.doc_id,
            lid,
            snap.frame,
            &layer.effective_motion,
            &[(AnimChannelId::FxCelLightAngle, angle)],
            false,
        )));
    }
}

fn apply_cel_light_angle_drag(
    snap: &AnimFxSnapshot,
    layer: &ActiveLayerFxSnap,
    angle_deg: f32,
    dragging: bool,
    cancelled: bool,
    committed: Option<f32>,
    out: &mut AnimFxCollect,
) {
    let lid = layer.id.0;
    let frame = snap.frame as u32;
    let key_state = channel_key_state(&layer.committed_motion, AnimChannelId::FxCelLightAngle, frame);
    if key_state == ChannelKeyState::Static {
        if dragging {
            let mut fx = layer.fx.clone();
            fx.cel_shading.light_angle_deg = angle_deg.rem_euclid(360.0);
            fx.sanitize();
            out.set_live_preview = Some(Some(AnimFxLivePreview { doc_id: snap.doc_id, layer_id: lid, fx }));
        } else if cancelled {
            out.set_live_preview = Some(None);
        } else if let Some(v) = committed {
            out.set_live_preview = Some(None);
            out.commands.push(("animation.fx.set", json!({ "layer": lid, "celShading": { "lightAngleDeg": v.rem_euclid(360.0) } })));
        }
        return;
    }
    if layer.locked {
        return;
    }
    if dragging {
        out.set_motion_live_preview = Some(Some(preview_motion_with_channels(
            snap.doc_id,
            lid,
            snap.frame,
            &layer.effective_motion,
            &[(AnimChannelId::FxCelLightAngle, angle_deg.rem_euclid(360.0))],
            true,
        )));
    } else if cancelled {
        out.set_motion_live_preview = Some(None);
    } else if let Some(v) = committed {
        let angle = v.rem_euclid(360.0);
        if snap.auto_key || key_state == ChannelKeyState::Keyed {
            out.set_motion_live_preview = Some(None);
            let mut body = serde_json::Map::new();
            body.insert("layer".into(), json!(lid));
            body.insert("frame".into(), json!(frame));
            body.insert("channel".into(), json!(AnimChannelId::FxCelLightAngle.id()));
            body.insert("value".into(), json!(angle));
            if key_state != ChannelKeyState::Keyed {
                body.insert(
                    "interp".into(),
                    crate::panels::timeline_layer_graph::motion_interp_json_val(snap.default_tangent),
                );
            }
            out.commands.push(("animation.motion.setKey", Value::Object(body)));
        } else {
            out.set_motion_live_preview = Some(Some(preview_motion_with_channels(
                snap.doc_id,
                lid,
                snap.frame,
                &layer.effective_motion,
                &[(AnimChannelId::FxCelLightAngle, angle)],
                false,
            )));
        }
    }
}

fn paint_cel_light_dial(ui: &egui::Ui, t: &Tokens, rect: egui::Rect, angle_deg: f32, highlighted: bool, enabled: bool) {
    let p = ui.painter();
    let center = rect.center();
    let radius = 17.0_f32;
    let ring_col = if enabled && highlighted { t.accent } else { t.field_border };
    p.circle_filled(center, radius, t.field);
    p.circle_stroke(center, radius, Stroke::new(1.2, ring_col));

    let rad = angle_deg.to_radians();
    let dir = vec2(rad.cos(), rad.sin());

    // Muted opposite-side shadow arc.
    let shadow_mid = rad + std::f32::consts::PI;
    let arc_pts: Vec<egui::Pos2> = (0..=8)
        .map(|i| {
            let a = shadow_mid - 0.72 + 1.44 * (i as f32 / 8.0);
            center + vec2(a.cos(), a.sin()) * (radius - 2.0)
        })
        .collect();
    p.add(egui::Shape::line(arc_pts, Stroke::new(2.2, t.text_dim.gamma_multiply(0.45))));

    // Directional arrow from sun handle toward center.
    let sun_pos = center + dir * radius;
    let arrow_start = sun_pos - dir * 4.5;
    let arrow_tip = center + dir * 2.5;
    let perp = vec2(-dir.y, dir.x);
    let arrow_col = if enabled { t.text_dim } else { t.text_faint };
    p.line_segment([arrow_start, arrow_tip], Stroke::new(1.2, arrow_col));
    p.line_segment([arrow_tip, arrow_tip + dir * 4.0 + perp * 2.5], Stroke::new(1.2, arrow_col));
    p.line_segment([arrow_tip, arrow_tip + dir * 4.0 - perp * 2.5], Stroke::new(1.2, arrow_col));
    p.circle_filled(center, 1.8, arrow_col);

    // Golden sun handle dot.
    let sun_col = if enabled {
        egui::Color32::from_rgb(255, 214, 96)
    } else {
        t.text_faint
    };
    p.circle_filled(sun_pos, 4.6, egui::Color32::from_black_alpha(180));
    p.circle_filled(sun_pos, 3.6, sun_col);
}

fn draw_cel_light_dial(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &AnimFxSnapshot,
    layer: &ActiveLayerFxSnap,
    out: &mut AnimFxCollect,
) {
    let dial_id = egui::Id::unique(("afx-cel-dial", layer.id.0));
    let (rect, resp) = ui.allocate_exact_size(vec2(44.0, 44.0), Sense::click_and_drag());
    let enabled = ui.is_enabled();
    let resp = resp.on_hover_text(tl!("Light Direction Dial (Drag/Click, Shift: 15-deg snap, Esc: Cancel)"));
    resp.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Button, enabled, tl!("Cel Light Direction Dial").to_owned()));

    let existing = ui.ctx().data(|d| d.get_temp::<CelDialDraft>(dial_id));
    let stored = layer.display_fx.cel_shading.light_angle_deg.rem_euclid(360.0);
    let baseline = existing.map_or(stored, |dr| dr.baseline);
    let mut display_angle = existing.map_or(stored, |dr| dr.angle);

    if enabled {
        let (esc, shift) = ui.ctx().input(|i| (i.key_pressed(egui::Key::Escape), i.modifiers.shift));
        if resp.dragged() {
            if esc {
                ui.ctx().data_mut(|d| d.remove::<CelDialDraft>(dial_id));
                display_angle = baseline;
                apply_cel_light_angle_drag(snap, layer, baseline, false, true, None, out);
            } else if let Some(ptr) = resp.interact_pointer_pos() {
                let ang = cel_dial_angle_deg(rect.center(), ptr, shift);
                display_angle = ang;
                ui.ctx().data_mut(|d| d.insert_temp(dial_id, CelDialDraft { baseline, angle: ang }));
                apply_cel_light_angle_drag(snap, layer, ang, true, false, None, out);
            }
        } else if resp.drag_stopped() {
            ui.ctx().data_mut(|d| d.remove::<CelDialDraft>(dial_id));
            if esc {
                display_angle = baseline;
                apply_cel_light_angle_drag(snap, layer, baseline, false, true, None, out);
            } else {
                let final_ang = resp.interact_pointer_pos().map_or(display_angle, |ptr| cel_dial_angle_deg(rect.center(), ptr, shift));
                display_angle = final_ang;
                let diff = ((final_ang - baseline + 180.0).rem_euclid(360.0) - 180.0).abs();
                let changed = diff > 1e-3;
                apply_cel_light_angle_drag(
                    snap,
                    layer,
                    final_ang,
                    false,
                    !changed && existing.is_some(),
                    changed.then_some(final_ang),
                    out,
                );
            }
        } else if resp.clicked() && !esc {
            ui.ctx().data_mut(|d| d.remove::<CelDialDraft>(dial_id));
            if let Some(ptr) = resp.interact_pointer_pos() {
                let ang = cel_dial_angle_deg(rect.center(), ptr, shift);
                display_angle = ang;
                apply_cel_light_angle_preset(snap, layer, ang, out);
            }
        } else if existing.is_some() {
            ui.ctx().data_mut(|d| d.remove::<CelDialDraft>(dial_id));
        }
    } else if existing.is_some() {
        ui.ctx().data_mut(|d| d.remove::<CelDialDraft>(dial_id));
    }

    paint_cel_light_dial(ui, t, rect, display_angle, resp.hovered() || resp.dragged(), enabled);
}

fn draw_cel_light_direction_row(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &AnimFxSnapshot,
    layer: &ActiveLayerFxSnap,
    out: &mut AnimFxCollect,
) {
    let lid = layer.id.0;
    let cs = layer.display_fx.cel_shading;
    let fctx = FxControlCtx { t, snap, layer };
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(6.0, 3.0);
        draw_cel_light_dial(ui, t, snap, layer, out);
        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
                ui.label(RichText::new(tl!("Light")).size(10.5).color(t.text_dim));
                keyable_fx_drag_control(
                    ui,
                    &fctx,
                    KeyableFxFieldSpec {
                        id: egui::Id::unique(("afx-cel-ang", lid)),
                        ch: AnimChannelId::FxCelLightAngle,
                        stored: cs.light_angle_deg.rem_euclid(360.0),
                        speed: 1.0,
                        range: 0.0..=360.0,
                        decimals: 1,
                        suffix: " deg",
                    },
                    out,
                    |fx, v| fx.cel_shading.light_angle_deg = v,
                    |v| ("animation.fx.set", json!({ "layer": lid, "celShading": { "lightAngleDeg": v } })),
                );
            });
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = vec2(3.0, 3.0);
                let cur_ang = cs.light_angle_deg.rem_euclid(360.0);
                let fx_active = layer.fx.enabled && layer.fx.cel_shading.enabled;
                for (lbl, deg) in [("TL", 225.0_f32), ("Top", 270.0), ("TR", 315.0), ("L", 180.0), ("R", 0.0)] {
                    let active = fx_active && ((cur_ang - deg + 180.0).rem_euclid(360.0) - 180.0).abs() < 1.0;
                    if compact_pill_button(ui, t, lbl, active).clicked() {
                        apply_cel_light_angle_preset(snap, layer, deg, out);
                    }
                }
            });
        });
    });
}

fn draw_cel_shadow_rows(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &AnimFxSnapshot,
    layer: &ActiveLayerFxSnap,
    out: &mut AnimFxCollect,
) {
    let lid = layer.id.0;
    let cs = layer.display_fx.cel_shading;
    let fctx = FxControlCtx { t, snap, layer };
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
        ui.label(RichText::new(tl!("Width")).size(10.5).color(t.text_dim));
        keyable_fx_drag_control(
            ui,
            &fctx,
            KeyableFxFieldSpec {
                id: egui::Id::unique(("afx-cel-shw", lid)),
                ch: AnimChannelId::FxCelShadowWidth,
                stored: cs.shadow_width_px,
                speed: 0.5,
                range: 0.0..=MAX_CEL_SHADOW_WIDTH_PX,
                decimals: 1,
                suffix: " px",
            },
            out,
            |fx, v| fx.cel_shading.shadow_width_px = v,
            |v| ("animation.fx.set", json!({ "layer": lid, "celShading": { "shadowWidthPx": v } })),
        );
        ui.label(RichText::new(tl!("Softness")).size(10.5).color(t.text_dim));
        keyable_fx_drag_control(
            ui,
            &fctx,
            KeyableFxFieldSpec {
                id: egui::Id::unique(("afx-cel-shs", lid)),
                ch: AnimChannelId::FxCelShadowSoftness,
                stored: cs.shadow_softness,
                speed: 0.01,
                range: 0.0..=1.0,
                decimals: 2,
                suffix: "",
            },
            out,
            |fx, v| fx.cel_shading.shadow_softness = v,
            |v| ("animation.fx.set", json!({ "layer": lid, "celShading": { "shadowSoftness": v } })),
        );
        ui.label(RichText::new(tl!("Opacity")).size(10.5).color(t.text_dim));
        keyable_fx_drag_control(
            ui,
            &fctx,
            KeyableFxFieldSpec {
                id: egui::Id::unique(("afx-cel-sho", lid)),
                ch: AnimChannelId::FxCelShadowOpacity,
                stored: cs.shadow_opacity,
                speed: 0.01,
                range: 0.0..=1.0,
                decimals: 2,
                suffix: "",
            },
            out,
            |fx, v| fx.cel_shading.shadow_opacity = v,
            |v| ("animation.fx.set", json!({ "layer": lid, "celShading": { "shadowOpacity": v } })),
        );
    });
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(6.0, 3.0);
        ui.label(RichText::new(tl!("Shadow")).size(10.5).color(t.text_dim));
        let mut rgb = rgb_f32_to_u8(cs.shadow_color_rgb);
        if crate::widgets::color_edit_button_srgb(ui, &mut rgb, tl!("Cel Shadow Color")).changed() {
            out.commands.push(("animation.fx.set", json!({ "layer": lid, "celShading": { "shadowColorRgb": rgb_u8_to_f32(rgb) } })));
        }
        let mut mul = cs.shadow_multiply;
        if ui.checkbox(&mut mul, RichText::new(tl!("Multiply")).size(10.5)).changed() {
            out.commands.push(("animation.fx.set", json!({ "layer": lid, "celShading": { "shadowMultiply": mul } })));
        }
        ui.label(RichText::new(tl!("Preserve Ink")).size(10.5).color(t.text_dim));
        let ink = drag_f32_control(ui, egui::Id::unique(("afx-cel-ink", lid)), cs.preserve_lineart, 0.01, 0.0..=1.0, 2, "");
        apply_fx_drag_result(snap, layer, &ink, out, |fx, v| fx.cel_shading.preserve_lineart = v, |v| {
            ("animation.fx.set", json!({ "layer": lid, "celShading": { "preserveLineart": v } }))
        });
    });
}

fn draw_cel_shading_section(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &AnimFxSnapshot,
    layer: &ActiveLayerFxSnap,
    state: &AnimFxUiState,
    out: &mut AnimFxCollect,
) {
    let lid = layer.id.0;
    if section_header_with_reset(ui, t, "sun", "Auto Cel-Shading", "Reset Cel Shading", "Reset Cel Shading parameters", !layer.locked) {
        out.commands.push(("animation.fx.clear", json!({ "layer": lid, "effect": "celShading" })));
    }
    ui.add_enabled_ui(!layer.locked, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
            let mut enabled = layer.fx.cel_shading.enabled;
            if ui.checkbox(&mut enabled, RichText::new(tl!("Enabled")).size(10.5)).changed() {
                out.commands.push(("animation.fx.set", json!({ "layer": lid, "celShading": { "enabled": enabled } })));
            }
            for (lbl, preset_id) in [("Anime Day", "animeCelDay"), ("Dramatic Rim", "dramaticRim")] {
                if compact_pill_button(ui, t, tl!(lbl), false).clicked() {
                    out.commands.push((
                        "animation.fx.applyPreset",
                        json!({
                            "layer": lid,
                            "preset": preset_id,
                            "resetMask": state.reset_mask_on_preset,
                        }),
                    ));
                }
            }
        });
        draw_cel_light_direction_row(ui, t, snap, layer, out);
        draw_cel_shadow_rows(ui, t, snap, layer, out);
    });
}

fn draw_cel_rim_section(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &AnimFxSnapshot,
    layer: &ActiveLayerFxSnap,
    out: &mut AnimFxCollect,
) {
    let lid = layer.id.0;
    let cs = layer.display_fx.cel_shading;
    let fctx = FxControlCtx { t, snap, layer };
    ui.separator();
    ui.add_enabled_ui(!layer.locked, |ui| {
        let mut rim_en = cs.rim_enabled;
        if ui.checkbox(&mut rim_en, RichText::new(tl!("Rim Light")).size(10.5).strong()).changed() {
            out.commands.push(("animation.fx.set", json!({ "layer": lid, "celShading": { "rimEnabled": rim_en } })));
        }
        ui.add_enabled_ui(cs.rim_enabled, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
                ui.label(RichText::new(tl!("Width")).size(10.5).color(t.text_dim));
                keyable_fx_drag_control(
                    ui,
                    &fctx,
                    KeyableFxFieldSpec {
                        id: egui::Id::unique(("afx-cel-rimw", lid)),
                        ch: AnimChannelId::FxCelRimWidth,
                        stored: cs.rim_width_px,
                        speed: 0.5,
                        range: 0.0..=MAX_CEL_RIM_WIDTH_PX,
                        decimals: 1,
                        suffix: " px",
                    },
                    out,
                    |fx, v| fx.cel_shading.rim_width_px = v,
                    |v| ("animation.fx.set", json!({ "layer": lid, "celShading": { "rimWidthPx": v } })),
                );
                ui.label(RichText::new(tl!("Intensity")).size(10.5).color(t.text_dim));
                keyable_fx_drag_control(
                    ui,
                    &fctx,
                    KeyableFxFieldSpec {
                        id: egui::Id::unique(("afx-cel-rimi", lid)),
                        ch: AnimChannelId::FxCelRimIntensity,
                        stored: cs.rim_intensity,
                        speed: 0.02,
                        range: 0.0..=MAX_CEL_RIM_INTENSITY,
                        decimals: 2,
                        suffix: "",
                    },
                    out,
                    |fx, v| fx.cel_shading.rim_intensity = v,
                    |v| ("animation.fx.set", json!({ "layer": lid, "celShading": { "rimIntensity": v } })),
                );
            });
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = vec2(6.0, 3.0);
                ui.label(RichText::new(tl!("Softness")).size(10.5).color(t.text_dim));
                let rsoft = drag_f32_control(ui, egui::Id::unique(("afx-cel-rims", lid)), cs.rim_softness, 0.01, 0.0..=1.0, 2, "");
                apply_fx_drag_result(snap, layer, &rsoft, out, |fx, v| fx.cel_shading.rim_softness = v, |v| {
                    ("animation.fx.set", json!({ "layer": lid, "celShading": { "rimSoftness": v } }))
                });
                ui.label(RichText::new(tl!("Rim Color")).size(10.5).color(t.text_dim));
                let mut rgb = rgb_f32_to_u8(cs.rim_color_rgb);
                if crate::widgets::color_edit_button_srgb(ui, &mut rgb, tl!("Cel Rim Color")).changed() {
                    out.commands.push(("animation.fx.set", json!({ "layer": lid, "celShading": { "rimColorRgb": rgb_u8_to_f32(rgb) } })));
                }
                let mut add = cs.rim_additive;
                if ui.checkbox(&mut add, RichText::new(tl!("Additive")).size(10.5)).changed() {
                    out.commands.push(("animation.fx.set", json!({ "layer": lid, "celShading": { "rimAdditive": add } })));
                }
            });
        });
    });
}

fn draw_timing_step_row(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &AnimFxSnapshot,
    layer: &ActiveLayerFxSnap,
    tab: usize,
    out: &mut AnimFxCollect,
) {
    let lid = layer.id.0;
    let step_frames = layer.fx.timing.step_frames;
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(3.0, 3.0);
        ui.label(RichText::new(tl!("Step")).size(10.5).color(t.text_dim));
        let match_tip = format!("Match Timeline Step ({})", snap.timeline_step);
        if compact_pill_button(ui, t, tl!("Match"), step_frames == 0).on_hover_text(match_tip).clicked() {
            out.commands.push(("animation.fx.set", json!({ "layer": lid, "timing": { "stepFrames": 0u32 } })));
        }
        for (lbl, st) in [("1s", 1u32), ("2s", 2u32), ("3s", 3u32), ("4s", 4u32)] {
            if compact_pill_button(ui, t, lbl, step_frames == st).clicked() {
                out.commands.push(("animation.fx.set", json!({ "layer": lid, "timing": { "stepFrames": st } })));
            }
        }
        let drag = drag_u32_control(
            ui,
            egui::Id::unique(("afx-tm-step", tab, lid)),
            step_frames,
            0.1,
            0..=MAX_ANIM_FX_STEP_FRAMES,
            " f",
        );
        apply_fx_step_hold_drag_result(snap, layer, "Anim FX Step", &drag, out, |fx, v| fx.timing.step_frames = v, |v| {
            ("animation.fx.set", json!({ "layer": lid, "timing": { "stepFrames": v } }))
        });
    });
}

fn draw_timing_loop_row(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &AnimFxSnapshot,
    layer: &ActiveLayerFxSnap,
    tab: usize,
    out: &mut AnimFxCollect,
) {
    let lid = layer.id.0;
    let tm = layer.display_fx.timing;
    let fctx = FxControlCtx { t, snap, layer };
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
        ui.label(RichText::new(tl!("Speed")).size(10.5).color(t.text_dim));
        keyable_fx_drag_control(
            ui,
            &fctx,
            KeyableFxFieldSpec {
                id: egui::Id::unique(("afx-tm-spd", tab, lid)),
                ch: AnimChannelId::FxTimingSpeed,
                stored: tm.speed,
                speed: 0.02,
                range: 0.0..=MAX_ANIM_FX_SPEED,
                decimals: 2,
                suffix: "",
            },
            out,
            |fx, v| fx.timing.speed = v,
            |v| ("animation.fx.set", json!({ "layer": lid, "timing": { "speed": v } })),
        );
        ui.label(RichText::new(tl!("Phase")).size(10.5).color(t.text_dim));
        let ph = drag_f32_control(
            ui,
            egui::Id::unique(("afx-tm-phase", tab, lid)),
            tm.phase_offset,
            0.02,
            -MAX_ANIM_FX_PHASE_OFFSET..=MAX_ANIM_FX_PHASE_OFFSET,
            2,
            "",
        );
        apply_fx_drag_result(snap, layer, &ph, out, |fx, v| fx.timing.phase_offset = v, |v| {
            ("animation.fx.set", json!({ "layer": lid, "timing": { "phaseOffset": v } }))
        });
    });
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
        let mut seamless = tm.seamless_loop;
        if ui.checkbox(&mut seamless, RichText::new(tl!("Seamless Loop")).size(10.5)).changed() {
            out.commands.push(("animation.fx.set", json!({ "layer": lid, "timing": { "seamlessLoop": seamless } })));
        }
        ui.label(RichText::new(tl!("Loop Frames")).size(10.5).color(t.text_dim));
        let lf = drag_u32_control(ui, egui::Id::unique(("afx-tm-loop", tab, lid)), tm.loop_frames, 1.0, 0..=MAX_ANIM_FX_LOOP_FRAMES, "");
        apply_fx_u32_drag_result(snap, layer, &lf, out, |fx, v| fx.timing.loop_frames = v, |v| {
            ("animation.fx.set", json!({ "layer": lid, "timing": { "loopFrames": v } }))
        });
        ui.label(RichText::new(tl!("0 = Scene")).size(9.5).color(t.text_dim));
    });
    draw_timing_step_row(ui, t, snap, layer, tab, out);
}

fn draw_timing_range_row(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &AnimFxSnapshot,
    layer: &ActiveLayerFxSnap,
    tab: usize,
    out: &mut AnimFxCollect,
) {
    let lid = layer.id.0;
    let tm = layer.fx.timing;
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
        ui.label(RichText::new(tl!("Start Frame")).size(10.5).color(t.text_dim));
        let sf = drag_u32_control(ui, egui::Id::unique(("afx-tm-start", tab, lid)), tm.start_frame, 1.0, 0..=MAX_ANIM_FX_RANGE_FRAME, "");
        apply_fx_u32_drag_result(snap, layer, &sf, out, |fx, v| fx.timing.start_frame = v, |v| {
            ("animation.fx.set", json!({ "layer": lid, "timing": { "startFrame": v } }))
        });
        let mut has_end = tm.end_frame.is_some();
        if ui.checkbox(&mut has_end, RichText::new(tl!("End Frame")).size(10.5)).changed() {
            let end_val = if has_end {
                let fallback = u32::try_from(snap.scene_duration.saturating_sub(1)).unwrap_or(MAX_ANIM_FX_RANGE_FRAME);
                json!(fallback.max(tm.start_frame).min(MAX_ANIM_FX_RANGE_FRAME))
            } else {
                Value::Null
            };
            out.commands.push(("animation.fx.set", json!({ "layer": lid, "timing": { "endFrame": end_val } })));
        }
        if let Some(end_f) = tm.end_frame {
            let ef = drag_u32_control(
                ui,
                egui::Id::unique(("afx-tm-end", tab, lid)),
                end_f.max(tm.start_frame),
                1.0,
                tm.start_frame..=MAX_ANIM_FX_RANGE_FRAME,
                "",
            );
            apply_fx_u32_drag_result(snap, layer, &ef, out, |fx, v| fx.timing.end_frame = Some(v.max(fx.timing.start_frame)), |v| {
                ("animation.fx.set", json!({ "layer": lid, "timing": { "endFrame": v } }))
            });
        }
    });
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
        ui.label(RichText::new(tl!("Fade In")).size(10.5).color(t.text_dim));
        let fi = drag_u32_control(ui, egui::Id::unique(("afx-tm-fi", tab, lid)), tm.fade_in_frames, 1.0, 0..=MAX_ANIM_FX_FADE_FRAMES, "");
        apply_fx_u32_drag_result(snap, layer, &fi, out, |fx, v| fx.timing.fade_in_frames = v, |v| {
            ("animation.fx.set", json!({ "layer": lid, "timing": { "fadeInFrames": v } }))
        });
        ui.add_enabled_ui(tm.end_frame.is_some(), |ui| {
            ui.label(RichText::new(tl!("Fade Out")).size(10.5).color(t.text_dim));
            let fo = drag_u32_control(ui, egui::Id::unique(("afx-tm-fo", tab, lid)), tm.fade_out_frames, 1.0, 0..=MAX_ANIM_FX_FADE_FRAMES, "");
            apply_fx_u32_drag_result(snap, layer, &fo, out, |fx, v| fx.timing.fade_out_frames = v, |v| {
                ("animation.fx.set", json!({ "layer": lid, "timing": { "fadeOutFrames": v } }))
            });
        });
    });
}

fn draw_timing_section(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &AnimFxSnapshot,
    layer: &ActiveLayerFxSnap,
    tab: usize,
    out: &mut AnimFxCollect,
) {
    ui.separator();
    egui::CollapsingHeader::new(RichText::new(tl!("Timing & Seamless Loop")).size(11.0).strong().color(t.text))
        .id_salt(egui::Id::unique(("afx-timing-collapse", tab, layer.id.0)))
        .default_open(false)
        .show(ui, |ui| {
            ui.add_enabled_ui(!layer.locked, |ui| {
                draw_timing_loop_row(ui, t, snap, layer, tab, out);
                draw_timing_range_row(ui, t, snap, layer, tab, out);
            });
        });
}

fn draw_motion_tab(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &AnimFxSnapshot,
    layer: &ActiveLayerFxSnap,
    state: &AnimFxUiState,
    out: &mut AnimFxCollect,
) {
    draw_wave_section(ui, t, snap, layer, out);
    ui.separator();
    draw_turbulence_section(ui, t, snap, layer, out);
    ui.separator();
    draw_line_boil_section(ui, t, snap, layer, state, out);
    ui.separator();
    draw_drift_section(ui, t, snap, layer, state, out);
    ui.separator();
    draw_motion_mask_section(ui, t, snap, layer, state, out);
    draw_timing_section(ui, t, snap, layer, 0, out);
}

fn draw_light_rays_tab(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &AnimFxSnapshot,
    layer: &ActiveLayerFxSnap,
    out: &mut AnimFxCollect,
) {
    draw_light_rays_section(ui, t, snap, layer, out);
    draw_timing_section(ui, t, snap, layer, 1, out);
}

fn draw_water_tab(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &AnimFxSnapshot,
    layer: &ActiveLayerFxSnap,
    out: &mut AnimFxCollect,
) {
    draw_water_section(ui, t, snap, layer, out);
    draw_timing_section(ui, t, snap, layer, 2, out);
}

fn draw_cel_shading_tab(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &AnimFxSnapshot,
    layer: &ActiveLayerFxSnap,
    state: &AnimFxUiState,
    out: &mut AnimFxCollect,
) {
    draw_cel_shading_section(ui, t, snap, layer, state, out);
    draw_cel_rim_section(ui, t, snap, layer, out);
    draw_timing_section(ui, t, snap, layer, 3, out);
}

fn apply_anim_fx_collect(app: &mut PhotocraftApp, ctx: &egui::Context, collect: AnimFxCollect) {
    let mut repaint = false;
    let ui_state = &mut app.ui.timeline.anim_fx_ui;
    if let Some(v) = collect.set_reset_mask_on_preset {
        ui_state.reset_mask_on_preset = v;
    }
    if let Some(v) = collect.set_pin_selection_mode {
        ui_state.pin_selection_mode = v;
    }
    if let Some(v) = collect.set_pin_brush_active {
        ui_state.pin_brush_active = v;
        if v {
            app.ui.timeline.anim_fx_gizmo_drag = None;
            app.ui.timeline.layer_motion_ui.edit_on_canvas = false;
            app.ui.timeline.layer_motion_gizmo_drag = None;
            app.ui.timeline.layer_motion_banner_rect = None;
            app.ui.timeline.layer_motion_ui.puppet_edit_on_canvas = false;
            app.ui.timeline.puppet_pin_drag = None;
            app.ui.timeline.puppet_banner_rect = None;
        } else {
            app.ui.timeline.anim_fx_pin_stroke = None;
        }
        repaint = true;
    }
    if let Some(v) = collect.set_pin_brush_mode_pin {
        app.ui.timeline.anim_fx_ui.pin_brush_mode_pin = v;
        repaint = true;
    }
    if let Some(v) = collect.set_pin_brush_radius {
        app.ui.timeline.anim_fx_ui.pin_brush_radius = sanitize_pin_radius(v);
        repaint = true;
    }
    if let Some(v) = collect.set_pin_brush_hardness {
        app.ui.timeline.anim_fx_ui.pin_brush_hardness = sanitize_pin_hardness(v);
    }
    if let Some(v) = collect.set_pin_brush_strength {
        app.ui.timeline.anim_fx_ui.pin_brush_strength = sanitize_pin_strength(v);
    }
    if let Some(v) = collect.set_show_mask_overlay {
        app.ui.timeline.anim_fx_ui.show_mask_overlay = v;
        repaint = true;
    }
    if let Some(v) = collect.set_show_canvas_gizmos {
        app.ui.timeline.anim_fx_ui.show_canvas_gizmos = v;
        if !v {
            app.ui.timeline.anim_fx_gizmo_drag = None;
        }
        repaint = true;
    }
    if !collect.commands.is_empty() && collect.set_live_preview.is_none() {
        app.ui.timeline.anim_fx_live_preview = None;
    }
    if let Some(prev) = collect.set_live_preview {
        app.ui.timeline.anim_fx_live_preview = prev;
        repaint = true;
    }
    let has_motion_cmd = collect.commands.iter().any(|(cmd, _)| cmd.starts_with("animation.motion."));
    if has_motion_cmd && collect.set_motion_live_preview.is_none() {
        app.ui.timeline.layer_motion_live_preview = None;
    }
    if let Some(prev) = collect.set_motion_live_preview {
        app.ui.timeline.layer_motion_live_preview = prev;
        repaint = true;
    }
    if let Some((lid, ch)) = collect.open_graph {
        crate::panels::timeline_ui::focus_layer_graph(app, ctx, lid, Some(ch));
    }
    if let Some(req) = collect.pending_high_step {
        crate::panels::timeline_ui::request_or_run_step_hold(app, &req.label, req.value, req.command, req.params);
        repaint = true;
    }
    if repaint {
        ctx.request_repaint();
    }
    for (cmd, params) in collect.commands {
        if let Err(err) = app.run(cmd, params) {
            app.ui.status = err;
            app.ui.status_error = true;
        }
    }
}

/// Dockable and floating Anim FX Studio tab body (`0`: Motion, `1`: Light Rays, `2`: Water, `_`: Cel Shading).
pub fn anim_fx_tab_body(app: &mut PhotocraftApp, ui: &mut egui::Ui, tab: usize) {
    let ctx = ui.ctx().clone();
    let t = Tokens::get(&ctx);
    let Some(snap) = build_snapshot(app) else {
        ui.add_space(6.0);
        ui.label(RichText::new(tl!("Open a document to use Anim FX Studio.")).color(t.text_dim));
        return;
    };
    let Some(layer) = snap.active_layer.as_ref() else {
        ui.add_space(6.0);
        ui.label(RichText::new(tl!("Select a layer to edit Anim FX.")).color(t.text_dim));
        return;
    };

    let state = app.ui.timeline.anim_fx_ui.clone();
    let mut collect = AnimFxCollect::default();
    egui::Frame::NONE.inner_margin(egui::Margin::same(6)).show(ui, |ui| {
        draw_header_bar(ui, &t, &snap, layer, &state, &mut collect);
        match tab {
            0 => {
                egui::ScrollArea::vertical()
                    .id_salt(egui::Id::unique("afx-motion-scroll"))
                    .auto_shrink([false, false])
                    .show(ui, |ui| draw_motion_tab(ui, &t, &snap, layer, &state, &mut collect));
            }
            1 => {
                egui::ScrollArea::vertical()
                    .id_salt(egui::Id::unique("afx-light-rays-scroll"))
                    .auto_shrink([false, false])
                    .show(ui, |ui| draw_light_rays_tab(ui, &t, &snap, layer, &mut collect));
            }
            2 => {
                egui::ScrollArea::vertical()
                    .id_salt(egui::Id::unique("afx-water-scroll"))
                    .auto_shrink([false, false])
                    .show(ui, |ui| draw_water_tab(ui, &t, &snap, layer, &mut collect));
            }
            _ => {
                egui::ScrollArea::vertical()
                    .id_salt(egui::Id::unique("afx-cel-shading-scroll"))
                    .auto_shrink([false, false])
                    .show(ui, |ui| draw_cel_shading_tab(ui, &t, &snap, layer, &state, &mut collect));
            }
        }
    });
    apply_anim_fx_collect(app, &ctx, collect);
}

// ---------- Compact Timeline Row 3 Quick Anim FX Split-Button ----------

#[derive(Default)]
pub(crate) struct AnimFxQuickMenuResult {
    pub actions: Vec<(&'static str, Value)>,
    pub open_studio: bool,
    pub set_quick_range: Option<(u32, u32)>,
}

struct QuickActiveLayer {
    id: LayerId,
    name: String,
    locked: bool,
    has_any_effect: bool,
    fx_enabled: bool,
    effective_fx_enabled: bool,
    frame_override: Option<bool>,
    is_video: bool,
    video_len: usize,
}

#[derive(Default)]
struct SceneFxCounts {
    total_unlocked: usize,
    active_at_frame: usize,
    total: usize,
}

#[derive(Default)]
struct SelectedFxTargets {
    targets: Vec<(LayerId, Vec<usize>)>,
    cell_count: usize,
    any_override: bool,
}

struct QuickToolbarSnap {
    cur_frame: usize,
    scene_duration: usize,
    active: Option<QuickActiveLayer>,
    scene: SceneFxCounts,
    selected: SelectedFxTargets,
}

fn collect_scene_fx_counts(doc: &Document, layers: &[Layer], cur_frame: usize, depth: usize, counts: &mut SceneFxCounts) {
    if depth > MAX_GROUP_DEPTH {
        return;
    }
    for layer in layers {
        if layer.anim_fx.as_deref().is_some_and(LayerAnimFx::has_any_effect) {
            counts.total += 1;
            let locks = doc.effective_locks(layer.id);
            if !(locks.all || locks.pixels) {
                counts.total_unlocked += 1;
            }
            if doc.props_at(layer, cur_frame).fx_enabled {
                counts.active_at_frame += 1;
            }
        }
        if let LayerContent::Group(g) = &layer.content {
            collect_scene_fx_counts(doc, &g.children, cur_frame, depth + 1, counts);
        }
    }
}

fn collect_selected_fx_targets(doc: &Document, selection: &crate::panels::timeline_ui::TimelineSelection) -> SelectedFxTargets {
    let mut out = SelectedFxTargets::default();
    let crate::panels::timeline_ui::TimelineSelection::Drawing(map) = selection else {
        return out;
    };
    for (&lid, frames) in map {
        let Some(layer) = doc.layer(lid) else { continue };
        let locks = doc.effective_locks(lid);
        if locks.all || locks.pixels {
            continue;
        }
        if !layer.anim_fx.as_deref().is_some_and(LayerAnimFx::has_any_effect) {
            continue;
        }
        let Some(v) = layer.video.as_ref() else { continue };
        let valid: Vec<usize> = frames.iter().copied().filter(|&f| f < v.len()).collect();
        if valid.is_empty() {
            continue;
        }
        if valid.iter().any(|&f| v.overrides.at(f).and_then(|o| o.fx_enabled).is_some()) {
            out.any_override = true;
        }
        out.cell_count += valid.len();
        out.targets.push((lid, valid));
    }
    out
}

fn build_quick_active_layer(doc: &Document, id: LayerId, cur_frame: usize) -> Option<QuickActiveLayer> {
    let layer = doc.layer(id)?;
    let locks = doc.effective_locks(id);
    let locked = locks.all || locks.pixels;
    let has_any_effect = layer.anim_fx.as_deref().is_some_and(LayerAnimFx::has_any_effect);
    let fx_enabled = layer.anim_fx.as_deref().is_some_and(|fx| fx.enabled);
    let effective_fx_enabled = has_any_effect && doc.props_at(layer, cur_frame).fx_enabled;
    let is_video = layer.video.is_some();
    let video_len = layer.video.as_ref().map_or(0, |v| v.len());
    let frame_override = layer
        .video
        .as_ref()
        .filter(|v| cur_frame < v.len())
        .and_then(|v| v.overrides.at(cur_frame).and_then(|o| o.fx_enabled));
    Some(QuickActiveLayer {
        id,
        name: layer.name.clone(),
        locked,
        has_any_effect,
        fx_enabled,
        effective_fx_enabled,
        frame_override,
        is_video,
        video_len,
    })
}

fn build_quick_toolbar_snap(app: &PhotocraftApp, selection: &crate::panels::timeline_ui::TimelineSelection) -> QuickToolbarSnap {
    let Some(st) = app.session.active() else {
        return QuickToolbarSnap {
            cur_frame: 0,
            scene_duration: 24,
            active: None,
            scene: SceneFxCounts::default(),
            selected: SelectedFxTargets::default(),
        };
    };
    let doc = &st.doc;
    let cur_frame = doc.timeline.as_ref().map_or(0, |tl| tl.current);
    let scene_duration = doc.timeline.as_ref().map_or(24, |tl| tl.duration.max(1));
    let active = st.active_layer.and_then(|id| build_quick_active_layer(doc, id, cur_frame));
    let mut scene = SceneFxCounts::default();
    collect_scene_fx_counts(doc, &doc.layers, cur_frame, 0, &mut scene);
    let selected = collect_selected_fx_targets(doc, selection);
    QuickToolbarSnap { cur_frame, scene_duration, active, scene, selected }
}

fn collect_quick_icon_click(
    active: Option<&QuickActiveLayer>,
    cur_frame: usize,
    left_clicked: bool,
    right_clicked: bool,
    out: &mut AnimFxQuickMenuResult,
) {
    if left_clicked {
        match active {
            Some(layer) if layer.has_any_effect => {
                if !layer.locked {
                    out.actions.push((
                        "animation.fx.setEnabled",
                        json!({ "enabled": true, "scope": "layer", "layer": layer.id.0, "clearFrame": cur_frame }),
                    ));
                }
            }
            _ => {
                out.open_studio = true;
            }
        }
    } else if right_clicked
        && let Some(layer) = active
        && layer.has_any_effect
        && !layer.locked
    {
        out.actions.push((
            "animation.fx.setEnabled",
            json!({ "enabled": false, "scope": "layer", "layer": layer.id.0, "clearFrame": cur_frame }),
        ));
    }
}

fn quick_toolbar_visual_style(t: &Tokens, active: Option<&QuickActiveLayer>, hovered: bool) -> (egui::Color32, Stroke, egui::Color32) {
    match active {
        Some(layer) if layer.has_any_effect && layer.effective_fx_enabled => (t.accent_soft, Stroke::new(1.0, t.accent), t.accent_text),
        Some(layer) if layer.has_any_effect => (t.field, Stroke::new(1.0, t.warning), t.warning),
        _ if hovered => (t.hover, Stroke::new(1.0, t.field_border), t.text),
        _ => (t.field, Stroke::new(1.0, t.field_border), t.icon),
    }
}

fn quick_toolbar_icon_tooltip(active: Option<&QuickActiveLayer>) -> &'static str {
    match active {
        Some(layer) if layer.has_any_effect && layer.locked => tl!("Anim FX: Active layer is locked"),
        Some(layer) if layer.has_any_effect => tl!("Anim FX (Left-click: Enable | Right-click: Mute)"),
        _ => tl!("Anim FX (Left-click: Open Anim FX Studio)"),
    }
}

fn quick_status_badge(t: &Tokens, active: Option<&QuickActiveLayer>) -> (&'static str, egui::Color32) {
    match active {
        Some(layer) if !layer.has_any_effect => (tl!("No FX"), t.text_dim),
        Some(layer) if layer.frame_override == Some(false) => (tl!("Frame OFF*"), t.warning),
        Some(layer) if layer.effective_fx_enabled => (tl!("ON"), t.accent_text),
        Some(_) => (tl!("OFF"), t.warning),
        None => (tl!("No FX"), t.text_dim),
    }
}

fn draw_quick_popup_header(ui: &mut egui::Ui, t: &Tokens, active: Option<&QuickActiveLayer>, out: &mut AnimFxQuickMenuResult) {
    let name = active.map_or_else(|| tl!("No Layer").to_owned(), |l| sanitize_ascii_truncated(&l.name, 20));
    let (badge, badge_color) = quick_status_badge(t, active);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing = vec2(6.0, 2.0);
        ui.label(RichText::new(name).size(11.0).strong().color(t.text));
        ui.label(RichText::new(badge).size(10.0).strong().color(badge_color));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if compact_pill_button(ui, t, tl!("Studio"), false).clicked() {
                out.open_studio = true;
                ui.close();
            }
        });
    });
    if active.is_some_and(|l| l.locked) {
        ui.label(RichText::new(tl!("Layer locked")).size(10.0).color(t.warning));
    }
}

fn draw_quick_popup_selected_row(ui: &mut egui::Ui, t: &Tokens, selected: &SelectedFxTargets, out: &mut AnimFxQuickMenuResult) {
    let targets_json: Vec<Value> = selected
        .targets
        .iter()
        .map(|(lid, frames)| json!({ "layer": lid.0, "frames": frames }))
        .collect();
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 2.0);
        ui.label(RichText::new(format!("Selected ({}f)", selected.cell_count)).size(10.5).color(t.text_dim));
        if compact_pill_button(ui, t, tl!("ON"), false).clicked() {
            out.actions.push(("animation.fx.frame.setEnabled", json!({ "targets": targets_json, "enabled": true })));
            ui.close();
        }
        if compact_pill_button(ui, t, tl!("OFF"), false).clicked() {
            out.actions.push(("animation.fx.frame.setEnabled", json!({ "targets": targets_json, "enabled": false })));
            ui.close();
        }
        ui.add_enabled_ui(selected.any_override, |ui| {
            if compact_pill_button(ui, t, tl!("Clear"), false).clicked() {
                out.actions.push(("animation.fx.frame.setEnabled", json!({ "targets": targets_json, "enabled": Value::Null })));
                ui.close();
            }
        });
    });
}

fn draw_quick_popup_playhead_row(
    ui: &mut egui::Ui,
    t: &Tokens,
    cur_frame: usize,
    layer: &QuickActiveLayer,
    out: &mut AnimFxQuickMenuResult,
) {
    ui.add_enabled_ui(!layer.locked, |ui| {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing = vec2(4.0, 2.0);
            ui.label(RichText::new(format!("Frame F{}", cur_frame + 1)).size(10.5).color(t.text_dim));
            if compact_pill_button(ui, t, tl!("ON"), layer.frame_override == Some(true)).clicked() {
                out.actions.push((
                    "animation.fx.frame.setEnabled",
                    json!({ "layer": layer.id.0, "frame": cur_frame, "enabled": true }),
                ));
                ui.close();
            }
            if compact_pill_button(ui, t, tl!("OFF"), layer.frame_override == Some(false)).clicked() {
                out.actions.push((
                    "animation.fx.frame.setEnabled",
                    json!({ "layer": layer.id.0, "frame": cur_frame, "enabled": false }),
                ));
                ui.close();
            }
            ui.add_enabled_ui(layer.frame_override.is_some(), |ui| {
                if compact_pill_button(ui, t, tl!("Clear*"), false).clicked() {
                    out.actions.push((
                        "animation.fx.frame.setEnabled",
                        json!({ "layer": layer.id.0, "frame": cur_frame, "enabled": Value::Null }),
                    ));
                    ui.close();
                }
            });
        });
    });
}

fn draw_quick_popup_range_section(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &QuickToolbarSnap,
    layer: &QuickActiveLayer,
    ui_state: &AnimFxUiState,
    out: &mut AnimFxQuickMenuResult,
) {
    let max_f = if layer.is_video { layer.video_len.max(1) } else { snap.scene_duration.max(1) } as u32;
    let mut from = ui_state.quick_range_from.clamp(1, max_f);
    let mut to = ui_state.quick_range_to.clamp(1, max_f);
    ui.add_enabled_ui(!layer.locked, |ui| {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing = vec2(4.0, 2.0);
            ui.label(RichText::new(tl!("Range")).size(10.5).color(t.text_dim));
            let r_from = ui.add(egui::DragValue::new(&mut from).range(1..=max_f).prefix("F").speed(0.2));
            ui.label(RichText::new("-").size(10.5).color(t.text_dim));
            let r_to = ui.add(egui::DragValue::new(&mut to).range(1..=max_f).prefix("F").speed(0.2));
            if r_from.changed() || r_to.changed() {
                out.set_quick_range = Some((from, to));
            }
            let (lo, hi) = (from.min(to), from.max(to));
            let (f0, f1) = ((lo - 1) as usize, (hi - 1) as usize);
            if compact_pill_button(ui, t, tl!("ON"), false).clicked() {
                if layer.is_video {
                    let frames: Vec<usize> = (f0..=f1).collect();
                    out.actions.push(("animation.fx.frame.setEnabled", json!({ "layer": layer.id.0, "frames": frames, "enabled": true })));
                } else {
                    out.actions.push((
                        "animation.fx.set",
                        json!({ "layer": layer.id.0, "enabled": true, "timing": { "startFrame": f0 as u32, "endFrame": f1 as u32 } }),
                    ));
                }
                ui.close();
            }
            if layer.is_video {
                if compact_pill_button(ui, t, tl!("OFF"), false).clicked() {
                    let frames: Vec<usize> = (f0..=f1).collect();
                    out.actions.push(("animation.fx.frame.setEnabled", json!({ "layer": layer.id.0, "frames": frames, "enabled": false })));
                    ui.close();
                }
            } else {
                let off_btn = egui::Button::new(RichText::new(tl!("OFF")).size(10.0).color(t.text_faint))
                    .fill(t.field)
                    .stroke(Stroke::new(1.0, t.field_border))
                    .corner_radius(CornerRadius::from(t.radius_sm));
                ui.add_enabled(false, off_btn)
                    .on_disabled_hover_text(tl!("Per-frame range mute requires an ANIM layer (STATIC layers use Start/End active range)"));
            }
        });
    });
}

fn draw_quick_popup_active_layer_section(ui: &mut egui::Ui, t: &Tokens, layer: &QuickActiveLayer, out: &mut AnimFxQuickMenuResult) {
    ui.add_enabled_ui(!layer.locked, |ui| {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing = vec2(4.0, 2.0);
            ui.label(RichText::new(tl!("Active Layer")).size(10.5).color(t.text_dim));
            if compact_pill_button(ui, t, tl!("All ON"), layer.fx_enabled).clicked() {
                out.actions.push((
                    "animation.fx.setEnabled",
                    json!({
                        "enabled": true,
                        "scope": "layer",
                        "layer": layer.id.0,
                        "clearAllOverrides": true,
                        "resetTimingRange": true
                    }),
                ));
                ui.close();
            }
            if compact_pill_button(ui, t, tl!("All OFF"), !layer.fx_enabled).clicked() {
                out.actions.push((
                    "animation.fx.setEnabled",
                    json!({
                        "enabled": false,
                        "scope": "layer",
                        "layer": layer.id.0,
                        "clearAllOverrides": true
                    }),
                ));
                ui.close();
            }
        });
    });
}

fn draw_quick_popup_scene_section(ui: &mut egui::Ui, t: &Tokens, scene: &SceneFxCounts, out: &mut AnimFxQuickMenuResult) {
    ui.separator();
    let label = if scene.total == 0 {
        tl!("No Anim FX in scene").to_owned()
    } else {
        format!("Scene ({}/{} ON)", scene.active_at_frame, scene.total)
    };
    ui.label(RichText::new(label).size(10.5).color(t.text_dim));
    ui.add_enabled_ui(scene.total_unlocked > 0, |ui| {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing = vec2(4.0, 2.0);
            if compact_pill_button(ui, t, tl!("All Layers ON"), false).clicked() {
                out.actions.push((
                    "animation.fx.setEnabled",
                    json!({
                        "enabled": true,
                        "scope": "allLayers",
                        "clearAllOverrides": true,
                        "resetTimingRange": true
                    }),
                ));
                ui.close();
            }
            if compact_pill_button(ui, t, tl!("All Layers OFF"), false).clicked() {
                out.actions.push((
                    "animation.fx.setEnabled",
                    json!({
                        "enabled": false,
                        "scope": "allLayers",
                        "clearAllOverrides": true
                    }),
                ));
                ui.close();
            }
        });
    });
}

fn draw_quick_popup_body(
    ui: &mut egui::Ui,
    t: &Tokens,
    snap: &QuickToolbarSnap,
    ui_state: &AnimFxUiState,
    out: &mut AnimFxQuickMenuResult,
) {
    ui.spacing_mut().item_spacing = vec2(4.0, 5.0);
    draw_quick_popup_header(ui, t, snap.active.as_ref(), out);
    if let Some(layer) = snap.active.as_ref().filter(|l| l.has_any_effect) {
        ui.separator();
        if snap.selected.cell_count > 0 {
            draw_quick_popup_selected_row(ui, t, &snap.selected, out);
        } else if layer.is_video && snap.cur_frame < layer.video_len {
            draw_quick_popup_playhead_row(ui, t, snap.cur_frame, layer, out);
        }
        draw_quick_popup_range_section(ui, t, snap, layer, ui_state, out);
        draw_quick_popup_active_layer_section(ui, t, layer, out);
    }
    draw_quick_popup_scene_section(ui, t, &snap.scene, out);
}

pub(crate) fn anim_fx_toolbar_dropdown(
    app: &PhotocraftApp,
    ui: &mut egui::Ui,
    t: &Tokens,
    selection: &crate::panels::timeline_ui::TimelineSelection,
    out: &mut AnimFxQuickMenuResult,
) {
    let snap = build_quick_toolbar_snap(app, selection);
    let (rect, _) = ui.allocate_exact_size(vec2(38.0, 22.0), Sense::hover());
    let icon_rect = egui::Rect::from_min_max(rect.min, pos2(rect.left() + 23.0, rect.bottom()));
    let arrow_rect = egui::Rect::from_min_max(pos2(rect.left() + 23.0, rect.top()), rect.max);

    let icon_tip = quick_toolbar_icon_tooltip(snap.active.as_ref());
    let icon_resp = ui
        .interact(icon_rect, egui::Id::unique("afx-quick-icon-toggle"), Sense::click())
        .on_hover_text(icon_tip);
    icon_resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, tl!("Quick Anim FX Toggle")));

    let arrow_resp = ui
        .interact(arrow_rect, egui::Id::unique("afx-quick-menu-open"), Sense::click())
        .on_hover_text(tl!("Anim FX Quick Scope Menu"));
    arrow_resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, tl!("Anim FX Quick Scope Menu")));

    let hovered = icon_resp.hovered() || arrow_resp.hovered();
    let (fill, stroke, icon_tint) = quick_toolbar_visual_style(t, snap.active.as_ref(), hovered);
    ui.painter().rect_filled(rect, CornerRadius::from(t.radius_sm), fill);
    ui.painter().rect_stroke(rect, CornerRadius::from(t.radius_sm), stroke, StrokeKind::Inside);
    ui.painter().line_segment(
        [pos2(icon_rect.right(), rect.top() + 3.0), pos2(icon_rect.right(), rect.bottom() - 3.0)],
        Stroke::new(1.0, t.field_border),
    );
    crate::icons::paint(ui, icon_rect, "wand-sparkles", 12.0, icon_tint);
    crate::icons::paint(ui, arrow_rect, "chevron-down", 9.0, icon_tint);

    collect_quick_icon_click(snap.active.as_ref(), snap.cur_frame, icon_resp.clicked(), icon_resp.secondary_clicked(), out);

    egui::Popup::menu(&arrow_resp)
        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
        .show(|ui| {
            ui.set_min_width(220.0);
            draw_quick_popup_body(ui, t, &snap, &app.ui.timeline.anim_fx_ui, out);
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anim_fx_ui_state_defaults_and_serde_round_trip() {
        let def = AnimFxUiState::default();
        assert!(!def.reset_mask_on_preset);
        assert!(def.pin_selection_mode);
        assert!(!def.pin_brush_active);
        assert!(def.pin_brush_mode_pin);
        assert!((def.pin_brush_radius - 32.0).abs() < 1e-4);
        assert!((def.pin_brush_hardness - 0.5).abs() < 1e-4);
        assert!((def.pin_brush_strength - 1.0).abs() < 1e-4);
        assert!(def.show_mask_overlay);
        assert!(def.show_canvas_gizmos);
        assert_eq!(def.quick_range_from, 1);
        assert_eq!(def.quick_range_to, 24);

        let from_empty: AnimFxUiState = serde_json::from_str("{}").expect("empty object defaults");
        assert_eq!(from_empty, def);

        let custom = AnimFxUiState {
            reset_mask_on_preset: true,
            pin_selection_mode: false,
            pin_brush_active: true,
            pin_brush_mode_pin: false,
            pin_brush_radius: 64.0,
            pin_brush_hardness: 0.25,
            pin_brush_strength: 0.75,
            show_mask_overlay: false,
            show_canvas_gizmos: false,
            quick_range_from: 5,
            quick_range_to: 12,
        };
        let encoded = serde_json::to_string(&custom).expect("serialize");
        let restored: AnimFxUiState = serde_json::from_str(&encoded).expect("deserialize");
        assert!(!restored.pin_brush_active, "transient pin_brush_active must not persist across launches");
        assert_eq!(restored.quick_range_from, 1, "transient quick_range_from must reset to default");
        assert_eq!(restored.quick_range_to, 24, "transient quick_range_to must reset to default");
        let expected = AnimFxUiState { pin_brush_active: false, quick_range_from: 1, quick_range_to: 24, ..custom };
        assert_eq!(restored, expected);
    }

    #[test]
    fn anim_fx_docking_group_opens_four_tabs_toggles_and_closes() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        assert!(!app.ui.panels.anim_fx);

        let all_tabs = [
            "window.panel.animFxMotion",
            "window.panel.animFxLightRays",
            "window.panel.animFxWater",
            "window.panel.animFxCelShading",
        ];

        let _ = crate::panel_docking::command(&mut app, "window.panel.animFx", &json!({})).expect("open Anim FX group");
        assert!(app.ui.panels.anim_fx);
        assert_eq!(crate::panel_docking::checked(&app, "window.panel.animFx"), Some(true));
        for tab_cmd in all_tabs {
            assert_eq!(crate::panel_docking::checked(&app, tab_cmd), Some(true), "{tab_cmd} should be open");
        }

        let _ = crate::panel_docking::command(&mut app, "window.panel.animFxWater", &json!({ "show": true })).expect("activate Water tab");
        assert_eq!(app.ui.dock_tabs.anim_fx, 2);
        assert!(crate::panel_docking::is_visible(&app, "window.panel.animFxWater"));

        let _ = crate::panel_docking::command(&mut app, "window.panel.animFxCelShading", &json!({ "show": true })).expect("activate Cel Shading tab");
        assert_eq!(app.ui.dock_tabs.anim_fx, 3);
        assert!(crate::panel_docking::is_visible(&app, "window.panel.animFxCelShading"));

        let _ = crate::panel_docking::command(&mut app, "window.panel.animFx", &json!({ "show": false })).expect("close Anim FX group");
        assert!(!app.ui.panels.anim_fx);
        assert_eq!(crate::panel_docking::checked(&app, "window.panel.animFx"), Some(false));
        for tab_cmd in all_tabs {
            assert_eq!(crate::panel_docking::checked(&app, tab_cmd), Some(false), "{tab_cmd} should be closed");
        }
    }

    #[test]
    fn anim_fx_live_preview_applies_in_display_doc_and_clears_on_escape() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({ "width": 64, "height": 64 })).expect("new doc");
        let _ = crate::panel_docking::command(&mut app, "window.panel.animFx", &json!({ "show": true })).expect("open Anim FX");

        let (doc_id, layer_id, committed_arc, undo_before) = {
            let st = app.session.active().expect("active doc");
            let lid = st.active_layer.expect("active layer");
            (st.doc.id.0, lid.0, st.doc.clone(), st.history.entries().len())
        };

        let mut fx = LayerAnimFx::default();
        fx.wave.enabled = true;
        fx.wave.amplitude_px = 18.0;
        app.ui.timeline.anim_fx_live_preview = Some(AnimFxLivePreview { doc_id, layer_id, fx });

        let (preview_doc, preview_key) = crate::canvas::display_doc(&mut app, 0);
        assert_ne!(preview_key, 0, "live preview must produce a non-zero preview key");
        let preview_layer = preview_doc.layer(LayerId(layer_id)).expect("layer in preview");
        let preview_fx = preview_layer.anim_fx.as_deref().expect("anim_fx in preview");
        assert!(preview_fx.wave.enabled);
        assert!((preview_fx.wave.amplitude_px - 18.0).abs() < 1e-4);

        // Committed session doc and Undo stack remain untouched (0 Undo steps).
        let st_after = app.session.active().expect("active doc");
        assert!(st_after.doc.layer(LayerId(layer_id)).expect("layer").anim_fx.is_none());
        assert_eq!(st_after.history.entries().len(), undo_before);

        // Escape cancels the live preview cleanly.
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
        let _ = ctx.run_ui(egui::RawInput { events: vec![esc_event], ..Default::default() }, |_| {
            escaped = crate::panels::timeline_ui::handle_timeline_escape(&mut app, &ctx);
        });
        assert!(escaped, "Escape should cancel active anim_fx_live_preview");
        assert!(app.ui.timeline.anim_fx_live_preview.is_none());

        let (restored_doc, restored_key) = crate::canvas::display_doc(&mut app, 0);
        assert_eq!(restored_key, 0);
        assert!(std::sync::Arc::ptr_eq(&restored_doc, &committed_arc));
    }

    #[test]
    fn anim_fx_snapshot_allows_background_layer_and_blocks_pixel_locked_layer() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({ "width": 64, "height": 64, "background": "white" })).expect("new doc");

        let snap = build_snapshot(&app).expect("snapshot");
        let bg = snap.active_layer.expect("background layer");
        assert!(!bg.locked, "Background layer (position-locked only) must remain editable for Anim FX");

        let lid = bg.id;
        {
            let st = app.session.active_mut().expect("active doc");
            let doc = std::sync::Arc::make_mut(&mut st.doc);
            doc.layer_mut(lid).expect("layer").locks.pixels = true;
        }
        let locked_snap = build_snapshot(&app).expect("snapshot after pixel lock");
        let locked_layer = locked_snap.active_layer.expect("active layer");
        assert!(locked_layer.locked, "Pixel-locked layer must be reported locked in Anim FX snapshot");
    }

    fn assert_quick_click_without_fx(app: &PhotocraftApp) {
        let snap = build_quick_toolbar_snap(app, &crate::panels::timeline_ui::TimelineSelection::None);
        assert!(!snap.active.as_ref().expect("active layer").has_any_effect);
        assert_eq!(snap.scene.total, 0);

        let mut left = AnimFxQuickMenuResult::default();
        collect_quick_icon_click(snap.active.as_ref(), snap.cur_frame, true, false, &mut left);
        assert!(left.open_studio);
        assert!(left.actions.is_empty());

        let mut right = AnimFxQuickMenuResult::default();
        collect_quick_icon_click(snap.active.as_ref(), snap.cur_frame, false, true, &mut right);
        assert!(!right.open_studio);
        assert!(right.actions.is_empty());
    }

    fn assert_quick_click_with_fx(app: &mut PhotocraftApp) {
        app.run("animation.fx.set", json!({ "wave": { "enabled": true } })).expect("set wave");
        let lid = app.session.active().expect("active doc").active_layer.expect("active layer");
        let snap = build_quick_toolbar_snap(app, &crate::panels::timeline_ui::TimelineSelection::None);
        let active = snap.active.as_ref().expect("active layer");
        assert!(active.has_any_effect && active.effective_fx_enabled);
        assert_eq!((snap.cur_frame, snap.scene.total, snap.scene.active_at_frame), (3, 1, 1));

        let mut left = AnimFxQuickMenuResult::default();
        collect_quick_icon_click(snap.active.as_ref(), snap.cur_frame, true, false, &mut left);
        assert!(!left.open_studio);
        assert_eq!(
            left.actions,
            vec![("animation.fx.setEnabled", json!({ "enabled": true, "scope": "layer", "layer": lid.0, "clearFrame": 3 }))]
        );

        let mut right = AnimFxQuickMenuResult::default();
        collect_quick_icon_click(snap.active.as_ref(), snap.cur_frame, false, true, &mut right);
        assert!(!right.open_studio);
        assert_eq!(
            right.actions,
            vec![("animation.fx.setEnabled", json!({ "enabled": false, "scope": "layer", "layer": lid.0, "clearFrame": 3 }))]
        );

        app.run("layer.setProps", json!({ "layer": lid.0, "locks": { "pixels": true } })).expect("lock pixels");
        let snap_locked = build_quick_toolbar_snap(app, &crate::panels::timeline_ui::TimelineSelection::None);
        assert!(snap_locked.active.as_ref().expect("active").locked);
        let mut locked_out = AnimFxQuickMenuResult::default();
        collect_quick_icon_click(snap_locked.active.as_ref(), snap_locked.cur_frame, true, false, &mut locked_out);
        collect_quick_icon_click(snap_locked.active.as_ref(), snap_locked.cur_frame, false, true, &mut locked_out);
        assert!(!locked_out.open_studio && locked_out.actions.is_empty());
    }

    #[test]
    fn quick_toolbar_click_collects_atomic_enable_disable_or_opens_studio() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({ "width": 64, "height": 64 })).expect("new doc");
        app.run("timeline.create", json!({ "duration": 24, "fps": 24.0 })).expect("timeline");
        app.run("timeline.goToFrame", json!({ "frame": 3 })).expect("seek frame 3");
        assert_quick_click_without_fx(&app);
        assert_quick_click_with_fx(&mut app);
    }

    #[test]
    fn anim_fx_snapshot_evaluates_keyed_fx_and_routes_keyed_vs_static_commits() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({ "width": 64, "height": 64 })).expect("new doc");
        app.run("timeline.create", json!({ "duration": 24, "fps": 24.0 })).expect("timeline");
        app.run("animation.fx.set", json!({ "wave": { "enabled": true, "amplitudePx": 10.0, "wavelengthPx": 120.0 } }))
            .expect("enable wave");
        let lid = app.session.active().expect("doc").active_layer.expect("layer");

        // Author keyed FxWaveAmplitude at F0 (10.0) and F10 (30.0); FxWaveWavelength stays Static.
        app.run("animation.motion.setKey", json!({ "layer": lid.0, "frame": 0, "channel": "fxWaveAmplitude", "value": 10.0 }))
            .expect("key F0");
        app.run("animation.motion.setKey", json!({ "layer": lid.0, "frame": 10, "channel": "fxWaveAmplitude", "value": 30.0 }))
            .expect("key F10");

        // At F0 -> Keyed; at F5 -> InBetween (display_fx.wave.amplitude_px == 20.0).
        app.run("timeline.setFrame", json!({ "frame": 0 })).expect("seek F0");
        let snap0 = build_snapshot(&app).expect("snap F0");
        let layer0 = snap0.active_layer.as_ref().expect("layer F0");
        assert_eq!(channel_key_state(&layer0.committed_motion, AnimChannelId::FxWaveAmplitude, 0), ChannelKeyState::Keyed);
        assert_eq!(channel_key_state(&layer0.committed_motion, AnimChannelId::FxWaveWavelength, 0), ChannelKeyState::Static);
        assert!((layer0.display_fx.wave.amplitude_px - 10.0).abs() < 1e-4);

        app.run("timeline.setFrame", json!({ "frame": 5 })).expect("seek F5");
        let snap5 = build_snapshot(&app).expect("snap F5");
        let layer5 = snap5.active_layer.as_ref().expect("layer F5");
        assert_eq!(channel_key_state(&layer5.committed_motion, AnimChannelId::FxWaveAmplitude, 5), ChannelKeyState::InBetween);
        assert!((layer5.display_fx.wave.amplitude_px - 20.0).abs() < 1e-4);

        // Live preview overrides display_fx at F5.
        app.ui.timeline.layer_motion_live_preview = Some(preview_motion_with_channels(
            snap5.doc_id,
            lid.0,
            5,
            &layer5.committed_motion,
            &[(AnimChannelId::FxWaveAmplitude, 26.0)],
            false,
        ));
        let snap5_prev = build_snapshot(&app).expect("snap F5 preview");
        assert!((snap5_prev.active_layer.as_ref().expect("layer").display_fx.wave.amplitude_px - 26.0).abs() < 1e-4);
        app.ui.timeline.layer_motion_live_preview = None;

        // Static channel (FxWaveWavelength) routes commit to animation.fx.set.
        let commit_res = DragF32Result { value: 200.0, dragging: false, cancelled: false, committed: Some(200.0) };
        let mut out_static = AnimFxCollect::default();
        apply_keyable_fx_drag_result(
            &snap5,
            layer5,
            AnimChannelId::FxWaveWavelength,
            &commit_res,
            &mut out_static,
            |fx, v| fx.wave.wavelength_px = v,
            |v| ("animation.fx.set", json!({ "layer": lid.0, "wave": { "wavelengthPx": v } })),
        );
        assert_eq!(out_static.commands.len(), 1);
        assert_eq!(out_static.commands[0].0, "animation.fx.set");
        assert!(out_static.set_motion_live_preview.is_none());

        // Keyed channel at in-between F5 with Auto-Key ON -> commits animation.motion.setKey.
        let mut out_ak_on = AnimFxCollect::default();
        let amp_commit = DragF32Result { value: 24.0, dragging: false, cancelled: false, committed: Some(24.0) };
        apply_keyable_fx_drag_result(
            &snap5,
            layer5,
            AnimChannelId::FxWaveAmplitude,
            &amp_commit,
            &mut out_ak_on,
            |fx, v| fx.wave.amplitude_px = v,
            |v| ("animation.fx.set", json!({ "layer": lid.0, "wave": { "amplitudePx": v } })),
        );
        assert_eq!(out_ak_on.commands.len(), 1);
        assert_eq!(out_ak_on.commands[0].0, "animation.motion.setKey");
        assert_eq!(out_ak_on.commands[0].1["channel"], "fxWaveAmplitude");
        assert_eq!(out_ak_on.commands[0].1["frame"], 5);
        assert_eq!(out_ak_on.set_motion_live_preview, Some(None));

        // Keyed channel at in-between F5 with Auto-Key OFF -> resting LayerMotionLivePreview { dragging: false }, 0 commands.
        app.ui.timeline.layer_motion_ui.auto_key = false;
        let snap5_off = build_snapshot(&app).expect("snap F5 auto_key off");
        let layer5_off = snap5_off.active_layer.as_ref().expect("layer F5 off");
        let mut out_ak_off = AnimFxCollect::default();
        apply_keyable_fx_drag_result(
            &snap5_off,
            layer5_off,
            AnimChannelId::FxWaveAmplitude,
            &amp_commit,
            &mut out_ak_off,
            |fx, v| fx.wave.amplitude_px = v,
            |v| ("animation.fx.set", json!({ "layer": lid.0, "wave": { "amplitudePx": v } })),
        );
        assert!(out_ak_off.commands.is_empty(), "Auto-Key OFF on in-between frame must not commit setKey");
        let preview = out_ak_off
            .set_motion_live_preview
            .expect("must set live preview")
            .expect("must be Some(preview)");
        assert!(!preview.dragging, "resting preview must have dragging == false");
        assert!((preview.motion.eval_fx_at(&layer5_off.fx, 5).wave.amplitude_px - 24.0).abs() < 1e-4);
    }

    #[test]
    fn light_rays_origin_preset_respects_keyed_vs_static_source_channels() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({ "width": 64, "height": 64 })).expect("new doc");
        app.run("timeline.create", json!({ "duration": 24, "fps": 24.0 })).expect("timeline");
        app.run("animation.fx.set", json!({ "lightRays": { "enabled": true } })).expect("enable light rays");
        let lid = app.session.active().expect("doc").active_layer.expect("layer");

        // Both SourceX/Y static -> emits animation.fx.set.
        let snap_static = build_snapshot(&app).expect("static snap");
        let layer_static = snap_static.active_layer.as_ref().expect("layer");
        let mut out_static = AnimFxCollect::default();
        apply_light_rays_origin_preset(&snap_static, layer_static, 0.5, 0.5, &mut out_static);
        assert_eq!(out_static.commands.len(), 1);
        assert_eq!(out_static.commands[0].0, "animation.fx.set");
        assert_eq!(out_static.commands[0].1["lightRays"]["sourceX"], 0.5);
        assert_eq!(out_static.commands[0].1["lightRays"]["sourceY"], 0.5);

        // Key both SourceX/Y at F0 and F10, seek to F5 (InBetween).
        app.run(
            "animation.motion.setKey",
            json!({ "layer": lid.0, "frame": 0, "channels": { "fxLightRaysSourceX": 0.0, "fxLightRaysSourceY": 0.0 } }),
        )
        .expect("key F0");
        app.run(
            "animation.motion.setKey",
            json!({ "layer": lid.0, "frame": 10, "channels": { "fxLightRaysSourceX": 1.0, "fxLightRaysSourceY": 1.0 } }),
        )
        .expect("key F10");
        app.run("timeline.setFrame", json!({ "frame": 5 })).expect("seek F5");

        // Auto-Key ON -> 1 atomic animation.motion.setKey with both channels.
        app.ui.timeline.layer_motion_ui.auto_key = true;
        let snap_ak_on = build_snapshot(&app).expect("snap ak on");
        let layer_ak_on = snap_ak_on.active_layer.as_ref().expect("layer");
        let mut out_ak_on = AnimFxCollect::default();
        apply_light_rays_origin_preset(&snap_ak_on, layer_ak_on, 0.5, 0.0, &mut out_ak_on);
        assert_eq!(out_ak_on.commands.len(), 1);
        assert_eq!(out_ak_on.commands[0].0, "animation.motion.setKey");
        assert_eq!(out_ak_on.commands[0].1["frame"], 5);
        assert_eq!(out_ak_on.commands[0].1["channels"]["fxLightRaysSourceX"], 0.5);
        assert_eq!(out_ak_on.commands[0].1["channels"]["fxLightRaysSourceY"], 0.0);
        assert_eq!(out_ak_on.set_motion_live_preview, Some(None));

        // Auto-Key OFF on in-between F5 -> resting LayerMotionLivePreview { dragging: false }, 0 commands.
        app.ui.timeline.layer_motion_ui.auto_key = false;
        let snap_ak_off = build_snapshot(&app).expect("snap ak off");
        let layer_ak_off = snap_ak_off.active_layer.as_ref().expect("layer");
        let mut out_ak_off = AnimFxCollect::default();
        apply_light_rays_origin_preset(&snap_ak_off, layer_ak_off, 0.5, 0.5, &mut out_ak_off);
        assert!(out_ak_off.commands.is_empty());
        let prev = out_ak_off
            .set_motion_live_preview
            .expect("must set preview")
            .expect("must be Some(preview)");
        assert!(!prev.dragging);
        let eval_fx = prev.motion.eval_fx_at(&layer_ak_off.fx, 5);
        assert!((eval_fx.light_rays.source_x - 0.5).abs() < 1e-4);
        assert!((eval_fx.light_rays.source_y - 0.5).abs() < 1e-4);
    }

    #[test]
    fn cel_shading_tab_presets_and_light_angle_respect_keyed_vs_static_routing() {
        use egui_kittest::kittest::Queryable;

        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({ "width": 64, "height": 64 })).expect("new doc");
        app.run("timeline.create", json!({ "duration": 24, "fps": 24.0 })).expect("timeline");
        app.run("animation.fx.set", json!({ "celShading": { "enabled": true, "lightAngleDeg": 225.0 } }))
            .expect("enable cel shading");
        let lid = app.session.active().expect("doc").active_layer.expect("layer");

        // (a) Render Cel Shading tab cleanly at 220px width in a headless egui_kittest::Harness.
        let mut h = egui_kittest::Harness::builder().with_size(vec2(220.0, 520.0)).build_ui_state(
            |ui, app: &mut PhotocraftApp| {
                if ui.ctx().fonts(|f| f.families().contains(&egui::FontFamily::Name("medium".into()))) {
                    anim_fx_tab_body(app, ui, 3);
                }
            },
            app,
        );
        PhotocraftApp::setup_context(&h.ctx, crate::theme::ThemeKind::ALL[0]);
        h.run_steps(3);
        assert!(h.query_by_label("Anime Day").is_some(), "Anime Day quick preset pill must render at 220px width");
        assert!(h.query_by_label("Dramatic Rim").is_some(), "Dramatic Rim quick preset pill must render at 220px width");
        assert!(h.query_by_label("Cel Light Direction Dial").is_some(), "Light Compass Dial must render at 220px width");

        // (b) apply_cel_light_angle_preset routes to animation.fx.set when FxCelLightAngle is static.
        let app = h.state_mut();
        let snap_static = build_snapshot(app).expect("static snap");
        let layer_static = snap_static.active_layer.as_ref().expect("layer");
        let mut out_static = AnimFxCollect::default();
        apply_cel_light_angle_preset(&snap_static, layer_static, 315.0, &mut out_static);
        assert_eq!(out_static.commands.len(), 1);
        assert_eq!(out_static.commands[0].0, "animation.fx.set");
        assert_eq!(out_static.commands[0].1["celShading"]["lightAngleDeg"], 315.0);

        // Key FxCelLightAngle at F0 (180) and F10 (300), seek to F5 (InBetween).
        app.run(
            "animation.motion.setKey",
            json!({ "layer": lid.0, "frame": 0, "channel": "fxCelLightAngle", "value": 180.0 }),
        )
        .expect("key F0");
        app.run(
            "animation.motion.setKey",
            json!({ "layer": lid.0, "frame": 10, "channel": "fxCelLightAngle", "value": 300.0 }),
        )
        .expect("key F10");
        app.run("timeline.setFrame", json!({ "frame": 5 })).expect("seek F5");

        // Auto-Key ON on in-between F5 -> commits animation.motion.setKey.
        app.ui.timeline.layer_motion_ui.auto_key = true;
        let snap_ak_on = build_snapshot(app).expect("snap ak on");
        let layer_ak_on = snap_ak_on.active_layer.as_ref().expect("layer");
        let mut out_ak_on = AnimFxCollect::default();
        apply_cel_light_angle_preset(&snap_ak_on, layer_ak_on, 270.0, &mut out_ak_on);
        assert_eq!(out_ak_on.commands.len(), 1);
        assert_eq!(out_ak_on.commands[0].0, "animation.motion.setKey");
        assert_eq!(out_ak_on.commands[0].1["channel"], "fxCelLightAngle");
        assert_eq!(out_ak_on.commands[0].1["frame"], 5);
        assert_eq!(out_ak_on.commands[0].1["value"], 270.0);
        assert_eq!(out_ak_on.set_motion_live_preview, Some(None));

        // Auto-Key OFF on in-between F5 -> resting LayerMotionLivePreview { dragging: false }, 0 commands.
        app.ui.timeline.layer_motion_ui.auto_key = false;
        let snap_ak_off = build_snapshot(app).expect("snap ak off");
        let layer_ak_off = snap_ak_off.active_layer.as_ref().expect("layer");
        let mut out_ak_off = AnimFxCollect::default();
        apply_cel_light_angle_preset(&snap_ak_off, layer_ak_off, 180.0, &mut out_ak_off);
        assert!(out_ak_off.commands.is_empty(), "Auto-Key OFF on in-between frame must not commit setKey");
        let prev = out_ak_off
            .set_motion_live_preview
            .expect("must set live preview")
            .expect("must be Some(preview)");
        assert!(!prev.dragging, "resting preview must have dragging == false");
        let eval_fx = prev.motion.eval_fx_at(&layer_ak_off.fx, 5);
        assert!((eval_fx.cel_shading.light_angle_deg - 180.0).abs() < 1e-4);
    }

    fn scroll_label_into_view(h: &mut egui_kittest::Harness<'_, PhotocraftApp>, label: &str) {
        use egui_kittest::kittest::Queryable;

        let bottom = h.get_by_label(label).rect().max.y;
        if bottom > 600.0 {
            h.hover_at(pos2(110.0, 320.0));
            h.event(egui::Event::MouseWheel {
                source: egui::MouseWheelSource::Unknown,
                unit: egui::MouseWheelUnit::Point,
                delta: vec2(0.0, -(bottom - 480.0)),
                phase: egui::TouchPhase::Move,
                modifiers: egui::Modifiers::NONE,
            });
            h.run_steps(4);
        }
    }

    fn assert_keyable_boil_and_drift_channel_routing(
        app: &mut PhotocraftApp,
        lid: LayerId,
        ch: AnimChannelId,
        ch_id: &str,
        (v0, v10, v_commit): (f32, f32, f32),
    ) {
        app.run("timeline.setFrame", json!({ "frame": 5 })).expect("seek F5");
        let snap_static = build_snapshot(app).expect("static snap");
        let layer_static = snap_static.active_layer.as_ref().expect("layer");
        let res = DragF32Result { value: v_commit, dragging: false, cancelled: false, committed: Some(v_commit) };
        let mut out_static = AnimFxCollect::default();
        apply_keyable_fx_drag_result(
            &snap_static,
            layer_static,
            ch,
            &res,
            &mut out_static,
            |fx, v| match ch {
                AnimChannelId::FxLineBoilAmplitude => fx.line_boil.amplitude_px = v,
                _ => fx.drift.speed_x_px_s = v,
            },
            |v| match ch {
                AnimChannelId::FxLineBoilAmplitude => ("animation.fx.set", json!({ "layer": lid.0, "lineBoil": { "amplitudePx": v } })),
                _ => ("animation.fx.set", json!({ "layer": lid.0, "drift": { "speedXPxS": v } })),
            },
        );
        assert_eq!(out_static.commands.len(), 1);
        assert_eq!(out_static.commands[0].0, "animation.fx.set");
        assert!(out_static.set_motion_live_preview.is_none());

        app.run("animation.motion.setKey", json!({ "layer": lid.0, "frame": 0, "channel": ch_id, "value": v0 }))
            .expect("key F0");
        app.run("animation.motion.setKey", json!({ "layer": lid.0, "frame": 10, "channel": ch_id, "value": v10 }))
            .expect("key F10");

        app.ui.timeline.layer_motion_ui.auto_key = true;
        let snap_on = build_snapshot(app).expect("snap ak on");
        let layer_on = snap_on.active_layer.as_ref().expect("layer");
        let mut out_on = AnimFxCollect::default();
        apply_keyable_fx_drag_result(
            &snap_on,
            layer_on,
            ch,
            &res,
            &mut out_on,
            |fx, v| fx.line_boil.amplitude_px = v,
            |v| ("animation.fx.set", json!({ "layer": lid.0, "lineBoil": { "amplitudePx": v } })),
        );
        assert_eq!(out_on.commands.len(), 1);
        assert_eq!(out_on.commands[0].0, "animation.motion.setKey");
        assert_eq!(out_on.commands[0].1["channel"], ch_id);
        assert_eq!(out_on.commands[0].1["frame"], 5);
        assert_eq!(out_on.set_motion_live_preview, Some(None));

        app.ui.timeline.layer_motion_ui.auto_key = false;
        let snap_off = build_snapshot(app).expect("snap ak off");
        let layer_off = snap_off.active_layer.as_ref().expect("layer");
        let mut out_off = AnimFxCollect::default();
        apply_keyable_fx_drag_result(
            &snap_off,
            layer_off,
            ch,
            &res,
            &mut out_off,
            |fx, v| fx.line_boil.amplitude_px = v,
            |v| ("animation.fx.set", json!({ "layer": lid.0, "lineBoil": { "amplitudePx": v } })),
        );
        assert!(out_off.commands.is_empty(), "Auto-Key OFF on in-between frame must not commit setKey");
        let preview = out_off
            .set_motion_live_preview
            .expect("must set live preview")
            .expect("must be Some(preview)");
        assert!(!preview.dragging, "resting preview must have dragging == false");
    }

    fn assert_line_boil_and_drift_rest_pose(app: &mut PhotocraftApp, lid: LayerId) {
        app.ui.timeline.layer_motion_live_preview = None;
        app.ui.timeline.anim_fx_live_preview = None;
        app.run("animation.fx.clear", json!({ "layer": lid.0 })).expect("clear fx");

        app.run("animation.fx.set", json!({ "layer": lid.0, "lineBoil": { "enabled": true } }))
            .expect("enable only lineBoil");
        {
            let doc = &app.session.active().expect("doc").doc;
            let layer = doc.layer(lid).expect("layer");
            assert!(
                crate::canvas::display::layer_has_active_warp_fx(layer),
                "layer with only line_boil enabled must report active warp fx"
            );
        }

        app.run("animation.fx.clear", json!({ "layer": lid.0 })).expect("clear fx");
        app.run("animation.fx.set", json!({ "layer": lid.0, "drift": { "enabled": true } }))
            .expect("enable only drift");
        {
            let doc = &app.session.active().expect("doc").doc;
            let layer = doc.layer(lid).expect("layer");
            assert!(
                crate::canvas::display::layer_has_active_warp_fx(layer),
                "layer with only drift enabled must report active warp fx"
            );
        }

        app.run("animation.fx.set", json!({ "layer": lid.0, "lineBoil": { "enabled": true }, "drift": { "enabled": true } }))
            .expect("enable both lineBoil and drift");
        app.ui.timeline.layer_motion_ui.rest_pose = true;
        let (rest_doc, rest_key) = crate::canvas::display_doc(app, 0);
        assert_ne!(rest_key, 0, "rest pose must produce a non-zero preview key");
        let rest_fx = rest_doc.layer(lid).expect("layer").anim_fx.as_deref().expect("anim_fx");
        assert!(!rest_fx.line_boil.enabled, "Rest Pose must disable line_boil.enabled");
        assert!(!rest_fx.drift.enabled, "Rest Pose must disable drift.enabled");
        app.ui.timeline.layer_motion_ui.rest_pose = false;
    }

    #[test]
    fn motion_tab_line_boil_and_drift_controls_presets_keying_and_rest_pose_at_220px() {
        use egui_kittest::kittest::Queryable;

        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({ "width": 64, "height": 64 })).expect("new doc");
        app.run("timeline.create", json!({ "duration": 24, "fps": 24.0 })).expect("timeline");
        let lid = app.session.active().expect("doc").active_layer.expect("layer");
        app.run(
            "animation.fx.set",
            json!({
                "layer": lid.0,
                "lineBoil": { "enabled": true, "amplitudePx": 2.5, "scalePx": 20.0, "holdFrames": 2, "loopSteps": 3 },
                "drift": { "enabled": true, "speedXPxS": 80.0, "wrapX": true, "wrapY": false }
            }),
        )
        .expect("enable lineBoil and drift");

        let mut h = egui_kittest::Harness::builder().with_size(vec2(220.0, 640.0)).build_ui_state(
            |ui, app: &mut PhotocraftApp| {
                if ui.ctx().fonts(|f| f.families().contains(&egui::FontFamily::Name("medium".into()))) {
                    anim_fx_tab_body(app, ui, 0);
                }
            },
            app,
        );
        PhotocraftApp::setup_context(&h.ctx, crate::theme::ThemeKind::ALL[0]);
        h.run_steps(3);

        for lbl in ["Boil Enabled", "Boil 2s", "Heavy 4s", "Drift Enabled", "Clouds", "Wrap X", "Wrap Y"] {
            assert!(h.query_by_label(lbl).is_some(), "{lbl} must render cleanly at 220px width");
        }

        scroll_label_into_view(&mut h, "Clouds");
        h.get_by_label("Clouds").click();
        h.run_steps(3);
        {
            let doc = &h.state().session.active().expect("doc").doc;
            let fx = doc.layer(lid).expect("layer").anim_fx.as_deref().expect("anim_fx");
            assert!(fx.drift.enabled, "Clouds preset must enable drift");
            assert!((fx.drift.speed_x_px_s - 45.0).abs() < 1e-4, "Clouds preset must set speed_x_px_s == 45.0");
        }

        scroll_label_into_view(&mut h, "Reset Drift");
        h.get_by_label("Reset Drift").click();
        h.run_steps(3);
        {
            let doc = &h.state().session.active().expect("doc").doc;
            let fx = doc.layer(lid).expect("layer").anim_fx.as_deref().expect("anim_fx");
            assert_eq!(fx.drift, photocraft_doc::anim_fx::AnimFxDrift::default(), "Reset Drift must restore default drift");
        }

        let app = h.state_mut();
        assert_keyable_boil_and_drift_channel_routing(app, lid, AnimChannelId::FxLineBoilAmplitude, "fxLineBoilAmplitude", (1.0, 5.0, 3.5));
        assert_keyable_boil_and_drift_channel_routing(app, lid, AnimChannelId::FxDriftSpeedX, "fxDriftSpeedX", (10.0, 90.0, 55.0));
        assert_line_boil_and_drift_rest_pose(app, lid);
    }

    #[test]
    fn keyable_fx_diamond_toggles_set_and_delete_key_at_220px() {
        use egui_kittest::kittest::Queryable;

        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({ "width": 64, "height": 64 })).expect("new doc");
        app.run("timeline.create", json!({ "duration": 24, "fps": 24.0 })).expect("timeline");
        let lid = app.session.active().expect("doc").active_layer.expect("layer");
        app.run(
            "animation.fx.set",
            json!({ "layer": lid.0, "wave": { "enabled": true, "amplitudePx": 18.0 } }),
        )
        .expect("enable wave");

        let mut h = egui_kittest::Harness::builder().with_size(vec2(220.0, 640.0)).build_ui_state(
            |ui, app: &mut PhotocraftApp| {
                if ui.ctx().fonts(|f| f.families().contains(&egui::FontFamily::Name("medium".into()))) {
                    anim_fx_tab_body(app, ui, 0);
                }
            },
            app,
        );
        PhotocraftApp::setup_context(&h.ctx, crate::theme::ThemeKind::ALL[0]);
        h.run_steps(3);

        let label = "Toggle key Wave Amplitude";
        scroll_label_into_view(&mut h, label);
        h.get_by_label(label).click();
        h.run_steps(3);
        {
            let doc = &h.state().session.active().expect("doc").doc;
            let motion = doc.layer(lid).expect("layer").anim_motion.as_deref().expect("motion");
            let track = motion.track(AnimChannelId::FxWaveAmplitude).expect("wave amplitude track");
            assert!(track.key_at(0).is_some(), "clicking static diamond at F0 must set a key");
        }

        h.state_mut().run("timeline.setFrame", json!({ "frame": 5 })).expect("seek F5");
        h.run_steps(3);
        scroll_label_into_view(&mut h, label);
        h.get_by_label(label).click();
        h.run_steps(3);
        {
            let doc = &h.state().session.active().expect("doc").doc;
            let motion = doc.layer(lid).expect("layer").anim_motion.as_deref().expect("motion");
            let track = motion.track(AnimChannelId::FxWaveAmplitude).expect("wave amplitude track");
            assert!(track.key_at(5).is_some(), "clicking in-between diamond at F5 must set a key");
        }

        scroll_label_into_view(&mut h, label);
        h.get_by_label(label).click();
        h.run_steps(3);
        {
            let doc = &h.state().session.active().expect("doc").doc;
            let motion = doc.layer(lid).expect("layer").anim_motion.as_deref().expect("motion");
            let track = motion.track(AnimChannelId::FxWaveAmplitude).expect("wave amplitude track");
            assert!(track.key_at(5).is_none(), "clicking keyed diamond at F5 must delete the key");
            assert!(track.key_at(0).is_some(), "deleting F5 key must preserve F0 key");
        }
    }

    #[test]
    fn anim_fx_studio_renders_wind_sync_step_timing_matte_and_occluder_at_220px() {
        use egui_kittest::kittest::Queryable;

        fn build_app() -> (PhotocraftApp, LayerId, LayerId) {
            let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
            app.run("file.new", json!({ "width": 64, "height": 64 })).expect("new doc");
            app.run("timeline.create", json!({ "duration": 24, "fps": 24.0 })).expect("timeline");
            let ref_id = app
                .session
                .edit("Add TrunkRef", |doc, active| {
                    let l = Layer::raster("TrunkRef", doc.pixel_format());
                    let lid = l.id;
                    doc.layers.push(l);
                    *active = Some(lid);
                    Ok(lid)
                })
                .expect("ref layer");
            let hero_id = app
                .session
                .edit("Add HeroFx", |doc, active| {
                    let l = Layer::raster("HeroFx", doc.pixel_format());
                    let lid = l.id;
                    doc.layers.push(l);
                    *active = Some(lid);
                    Ok(lid)
                })
                .expect("hero layer");
            app.run(
                "animation.fx.set",
                json!({
                    "layer": hero_id.0,
                    "wave": { "enabled": true, "syncCameraWind": true, "cameraWindResponse": 1.2 },
                    "lightRays": { "enabled": true, "occluderLayer": ref_id.0, "occluderStrength": 0.9 },
                    "motionMask": { "enabled": true, "matteLayer": ref_id.0, "mattePinsMotion": true },
                }),
            )
            .expect("configure fx");
            (app, ref_id, hero_id)
        }

        let (app, _ref_id, hero_id) = build_app();

        // 1) Motion tab at 220px width: wind sync, matte controls, and step timing pills.
        let mut h = egui_kittest::Harness::builder().with_size(vec2(220.0, 680.0)).build_ui_state(
            |ui, app: &mut PhotocraftApp| {
                if ui.ctx().fonts(|f| f.families().contains(&egui::FontFamily::Name("medium".into()))) {
                    anim_fx_tab_body(app, ui, 0);
                }
            },
            app,
        );
        PhotocraftApp::setup_context(&h.ctx, crate::theme::ThemeKind::ALL[0]);
        h.run_steps(3);
        for lbl in ["Sync Camera Wind", "Response", "No active camera", "Matte Layer", "Pin Matte", "Move Inside"] {
            assert!(h.query_by_label(lbl).is_some(), "motion tab must render {lbl} at 220px");
        }
        scroll_label_into_view(&mut h, "Move Inside");
        h.get_by_label("Move Inside").click();
        h.run_steps(3);
        {
            let doc = &h.state().session.active().expect("doc").doc;
            let mask = doc.layer(hero_id).expect("hero").anim_fx.as_deref().expect("fx").motion_mask.as_ref().expect("mask");
            assert!(!mask.matte_pins_motion, "Move Inside pill must set matte_pins_motion = false");
        }

        // Expand Timing & Seamless Loop and click "2s" step pill (line boil stays collapsed so labels are unique).
        scroll_label_into_view(&mut h, "Timing & Seamless Loop");
        h.get_by_label("Timing & Seamless Loop").click();
        h.run_steps(3);
        for lbl in ["Step", "Match", "1s", "2s", "3s", "4s"] {
            assert!(h.query_by_label(lbl).is_some(), "timing section must render {lbl} at 220px");
        }
        scroll_label_into_view(&mut h, "2s");
        h.get_by_label("2s").click();
        h.run_steps(3);
        {
            let doc = &h.state().session.active().expect("doc").doc;
            assert_eq!(doc.layer(hero_id).expect("hero").anim_fx.as_deref().expect("fx").timing.step_frames, 2);
        }

        // 2) Light Rays tab at 220px width: Occluder combo, Strength drag, and Invert (Window) checkbox.
        let (app2, _ref_id2, hero_id2) = build_app();
        let mut h_lr = egui_kittest::Harness::builder().with_size(vec2(220.0, 560.0)).build_ui_state(
            |ui, app: &mut PhotocraftApp| {
                if ui.ctx().fonts(|f| f.families().contains(&egui::FontFamily::Name("medium".into()))) {
                    anim_fx_tab_body(app, ui, 1);
                }
            },
            app2,
        );
        PhotocraftApp::setup_context(&h_lr.ctx, crate::theme::ThemeKind::ALL[0]);
        h_lr.run_steps(3);
        for lbl in ["Occluder", "Strength", "Invert (Window)"] {
            assert!(h_lr.query_by_label(lbl).is_some(), "light rays tab must render {lbl} at 220px");
        }
        scroll_label_into_view(&mut h_lr, "Invert (Window)");
        h_lr.get_by_label("Invert (Window)").click();
        h_lr.run_steps(3);
        {
            let doc = &h_lr.state().session.active().expect("doc").doc;
            assert!(doc.layer(hero_id2).expect("hero").anim_fx.as_deref().expect("fx").light_rays.occluder_invert);
        }
    }

    #[test]
    fn wind_sync_auto_angle_matte_auto_enable_and_non_ascii_layer_choice_labels() {
        use egui_kittest::kittest::Queryable;

        assert_eq!(format_layer_choice_name(LayerId(7), "\u{0637}\u{0628}\u{0642}\u{0629}", 20), "Layer #7");
        assert_eq!(format_layer_choice_name(LayerId(8), "TreeTrunk", 20), "TreeTrunk");

        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({ "width": 64, "height": 64 })).expect("new doc");
        app.run("timeline.create", json!({ "duration": 24, "fps": 24.0 })).expect("timeline");
        let lid = app.session.active().expect("doc").active_layer.expect("layer");
        app.run("animation.fx.set", json!({ "layer": lid.0, "wave": { "enabled": true, "angleDeg": 0.0, "anchorMode": "bottom" } }))
            .expect("setup wave");

        let mut h = egui_kittest::Harness::builder().with_size(vec2(220.0, 680.0)).build_ui_state(
            |ui, app: &mut PhotocraftApp| {
                if ui.ctx().fonts(|f| f.families().contains(&egui::FontFamily::Name("medium".into()))) {
                    anim_fx_tab_body(app, ui, 0);
                }
            },
            app,
        );
        PhotocraftApp::setup_context(&h.ctx, crate::theme::ThemeKind::ALL[0]);
        h.run_steps(3);
        scroll_label_into_view(&mut h, "Sync Camera Wind");
        h.get_by_label("Sync Camera Wind").click();
        h.run_steps(3);
        {
            let doc = &h.state().session.active().expect("doc").doc;
            let wave = doc.layer(lid).expect("layer").anim_fx.as_deref().expect("fx").wave;
            assert!(wave.sync_camera_wind);
            assert!((wave.angle_deg - 90.0).abs() < 1e-4, "expected auto angle 90.0, got {}", wave.angle_deg);
        }

        h.state_mut()
            .run(
                "animation.fx.set",
                json!({ "layer": lid.0, "wave": { "syncCameraWind": false, "angleDeg": 0.0, "anchorMode": "left" } }),
            )
            .expect("setup left anchor");
        h.run_steps(3);
        scroll_label_into_view(&mut h, "Sync Camera Wind");
        h.get_by_label("Sync Camera Wind").click();
        h.run_steps(3);
        {
            let doc = &h.state().session.active().expect("doc").doc;
            let wave = doc.layer(lid).expect("layer").anim_fx.as_deref().expect("fx").wave;
            assert!(wave.sync_camera_wind);
            assert!(wave.angle_deg.abs() < 1e-4, "Left anchor must keep angle 0.0, got {}", wave.angle_deg);
        }
    }

    #[test]
    fn anim_fx_step_hold_drag_clamps_unconfirmed_preview_at_100_and_defers_commit_until_confirmed() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({ "width": 32, "height": 32 })).expect("new doc");
        app.run("timeline.create", json!({ "duration": 24, "fps": 24.0 })).expect("timeline");
        let snap = build_snapshot(&app).expect("snap");
        let layer = snap.active_layer.as_ref().expect("layer");

        // Dragging above 100 before session confirmation clamps live preview to 100.
        let mut out = AnimFxCollect::default();
        let drag = DragU32Result { value: 320, dragging: true, cancelled: false, committed: None };
        apply_fx_step_hold_drag_result(&snap, layer, "Anim FX Step", &drag, &mut out, |fx, v| fx.timing.step_frames = v, |v| {
            ("animation.fx.set", json!({ "layer": layer.id.0, "timing": { "stepFrames": v } }))
        });
        let preview = out.set_live_preview.flatten().expect("preview set");
        assert_eq!(preview.fx.timing.step_frames, 100);
        assert!(out.commands.is_empty());

        // Committing > 100 before session confirmation defers via pending_high_step instead of sending command.
        let mut out_commit = AnimFxCollect::default();
        let commit = DragU32Result { value: 320, dragging: false, cancelled: false, committed: Some(320) };
        apply_fx_step_hold_drag_result(&snap, layer, "Line Boil Hold", &commit, &mut out_commit, |fx, v| fx.line_boil.hold_frames = v, |v| {
            ("animation.fx.set", json!({ "layer": layer.id.0, "lineBoil": { "holdFrames": v } }))
        });
        assert!(out_commit.commands.is_empty());
        let pending = out_commit.pending_high_step.expect("pending confirmation");
        assert_eq!(pending.value, 320);

        // Once confirmed for the session, dragging previews full 450 and committing pushes the command directly.
        app.ui.timeline.high_step_hold_confirmed = true;
        let snap_ok = build_snapshot(&app).expect("snap ok");
        let layer_ok = snap_ok.active_layer.as_ref().expect("layer ok");
        let mut out_ok = AnimFxCollect::default();
        let drag_ok = DragU32Result { value: 450, dragging: true, cancelled: false, committed: None };
        apply_fx_step_hold_drag_result(&snap_ok, layer_ok, "Anim FX Step", &drag_ok, &mut out_ok, |fx, v| fx.timing.step_frames = v, |v| {
            ("animation.fx.set", json!({ "layer": layer_ok.id.0, "timing": { "stepFrames": v } }))
        });
        assert_eq!(out_ok.set_live_preview.flatten().expect("preview").fx.timing.step_frames, 450);

        let mut out_commit_ok = AnimFxCollect::default();
        let commit_ok = DragU32Result { value: 500, dragging: false, cancelled: false, committed: Some(500) };
        apply_fx_step_hold_drag_result(&snap_ok, layer_ok, "Line Boil Hold", &commit_ok, &mut out_commit_ok, |fx, v| fx.line_boil.hold_frames = v, |v| {
            ("animation.fx.set", json!({ "layer": layer_ok.id.0, "lineBoil": { "holdFrames": v } }))
        });
        assert!(out_commit_ok.pending_high_step.is_none());
        assert_eq!(out_commit_ok.commands.len(), 1);
        assert_eq!(out_commit_ok.commands[0].1["lineBoil"]["holdFrames"], 500);
    }
}
