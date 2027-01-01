//! Unified Layer Motion Curve Editor hosted inside Camera & Graph Studio:
//! - Maya-style LAYERS Outliner (only layers with `LayerMotion` keys and only keyed `AnimChannelId` tracks)
//! - Full curve editing: Frame/Value DragValues, Fit All/Sel, Maya tangents (Auto/Flat/Linear/Stepped/Spline),
//!   All visible channels vs active channel, Weighted/Unified Bezier handles, Breakdown toggle + proportional slide,
//!   direct key drag with Shift axis lock and live canvas/Camera Monitor preview, Box Select, Delete/Backspace,
//!   and Esc drag cancel — committing atomically via `animation.motion.editKeys` / `setKey` / `deleteKey`.

use std::collections::{BTreeMap, BTreeSet};

use egui::{Align2, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, pos2, vec2};
use photocraft_doc::camera::{CameraInterp, MAX_BEZIER_Y};
use photocraft_doc::motion::{AnimChannelId, InfinityMode, LayerMotion, ScalarKey, ScalarTrack};
use photocraft_doc::puppet::{LayerPuppet, MAX_PUPPET_COORD_PX, MAX_PUPPET_ROTATION_DEG, PuppetPinId, PuppetPinTrack};
use photocraft_doc::{Document, Layer, LayerId, Timeline};
use serde_json::{Value, json};

use crate::panels::layer_motion_panel::{LayerMotionLivePreview, PuppetLivePreview, sanitize_ascii_truncated};
use crate::panels::timeline_camera::{CameraMenuResult, interp_key_str};
use crate::panels::timeline_camera_graph::{
    BREAKDOWN_GREEN, BezierHandleVisual, CURVE_SUBSTEPS, CameraGraphParams, CameraGraphState, ChannelPoint, ChannelScale,
    GRAPH_PAD_Y, GraphFitRequest, GraphRulerScroll, HANDLE_HIT_PX, KEY_HIT_PX, KeyDragAxisLock,
    PLAYHEAD_HIT_PX, PLAYHEAD_YELLOW, QUICK_EASE_PRESETS, RetimeBoxDrag, RetimePreviewCtx,
    compute_retime_frame, compute_retime_val, extend_extrema_with_bezier_handles, format_graph_axis_val,
    hit_test_retime_box_edge, paint_bezier_handles, paint_default_tangent_combo, paint_infinity_dashed_preview,
    paint_key_marker, paint_retime_box_overlay, resolve_segment_bezier_cps,
};
#[cfg(test)]
use crate::panels::timeline_camera_graph::{GraphChannel, compute_auto_tangent_points};
use crate::panels::timeline_ruler;
use crate::theme::Tokens;

/// Active curve editing domain inside Camera & Graph Studio.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum GraphTargetMode {
    #[default]
    Camera,
    Layer,
}

/// Puppet pin sub-channel editable in Graph Studio.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum PuppetGraphPinCh {
    Dx,
    Dy,
    Rotate,
}

impl PuppetGraphPinCh {
    pub(crate) const ALL: [Self; 3] = [Self::Dx, Self::Dy, Self::Rotate];

    pub(crate) fn id(self) -> &'static str {
        match self {
            Self::Dx => "dx",
            Self::Dy => "dy",
            Self::Rotate => "rotate",
        }
    }

    pub(crate) fn short_label(self) -> &'static str {
        match self {
            Self::Dx => "dX",
            Self::Dy => "dY",
            Self::Rotate => "Rot",
        }
    }

    pub(crate) fn bounds(self) -> (f32, f32, f32) {
        match self {
            Self::Dx | Self::Dy => (0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX),
            Self::Rotate => (0.0, -MAX_PUPPET_ROTATION_DEG, MAX_PUPPET_ROTATION_DEG),
        }
    }

    pub(crate) fn track(self, pin: &PuppetPinTrack) -> &ScalarTrack {
        match self {
            Self::Dx => &pin.dx,
            Self::Dy => &pin.dy,
            Self::Rotate => &pin.rotate,
        }
    }

    pub(crate) fn track_mut(self, pin: &mut PuppetPinTrack) -> &mut ScalarTrack {
        match self {
            Self::Dx => &mut pin.dx,
            Self::Dy => &mut pin.dy,
            Self::Rotate => &mut pin.rotate,
        }
    }
}

/// Unified layer curve channel in Camera & Graph Studio (Layer Motion or Puppet Warp pin track).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum LayerGraphChannel {
    Motion(AnimChannelId),
    Puppet { pin_id: PuppetPinId, ch: PuppetGraphPinCh },
}

impl LayerGraphChannel {
    pub(crate) fn y_view_suffix(self) -> String {
        match self {
            Self::Motion(ch) => ch.id().to_owned(),
            Self::Puppet { pin_id, ch } => format!("puppet:{}:{}", pin_id.0, ch.id()),
        }
    }

    pub(crate) fn bounds(self) -> (f32, f32, f32) {
        match self {
            Self::Motion(ch) => ch.bounds(),
            Self::Puppet { ch, .. } => ch.bounds(),
        }
    }

    pub(crate) fn unit(self) -> &'static str {
        match self {
            Self::Motion(ch) => layer_channel_unit(ch),
            Self::Puppet { ch: PuppetGraphPinCh::Rotate, .. } => "deg",
            Self::Puppet { .. } => "px",
        }
    }

    pub(crate) fn decimals(self) -> usize {
        match self {
            Self::Motion(ch) => layer_channel_decimals(ch),
            Self::Puppet { .. } => 1,
        }
    }

    pub(crate) fn drag_speed(self) -> f64 {
        match self {
            Self::Motion(ch) => layer_channel_drag_speed(ch),
            Self::Puppet { ch: PuppetGraphPinCh::Rotate, .. } => 0.25,
            Self::Puppet { .. } => 0.5,
        }
    }

    pub(crate) fn default_half_span(self) -> f32 {
        match self {
            Self::Motion(ch) => layer_channel_default_half_span(ch),
            Self::Puppet { ch: PuppetGraphPinCh::Rotate, .. } => 15.0,
            Self::Puppet { .. } => 60.0,
        }
    }

    pub(crate) fn color(self) -> Color32 {
        match self {
            Self::Motion(ch) => layer_channel_color(ch),
            Self::Puppet { ch: PuppetGraphPinCh::Dx, .. } => Color32::from_rgb(245, 130, 82),
            Self::Puppet { ch: PuppetGraphPinCh::Dy, .. } => Color32::from_rgb(72, 212, 188),
            Self::Puppet { ch: PuppetGraphPinCh::Rotate, .. } => Color32::from_rgb(248, 198, 76),
        }
    }

    pub(crate) fn group_label(self) -> &'static str {
        match self {
            Self::Motion(ch) => layer_channel_group(ch),
            Self::Puppet { .. } => "Puppet",
        }
    }

    pub(crate) fn display_label(self, puppet: Option<&LayerPuppet>) -> String {
        match self {
            Self::Motion(ch) => ch.label().to_owned(),
            Self::Puppet { pin_id, ch } => {
                let pin_name = puppet
                    .and_then(|p| p.pin(pin_id))
                    .map(|p| sanitize_ascii_truncated(&p.name, 14))
                    .unwrap_or_else(|| format!("Pin {}", pin_id.0));
                format!("{pin_name} {}", ch.short_label())
            }
        }
    }

    pub(crate) fn track_on_layer(self, layer: &Layer) -> Option<&ScalarTrack> {
        match self {
            Self::Motion(ch) => layer.anim_motion.as_deref().and_then(|m| m.track(ch)),
            Self::Puppet { pin_id, ch } => layer.anim_puppet.as_deref().and_then(|p| p.pin(pin_id)).map(|pin| ch.track(pin)),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct LayerGraphKeyDrag {
    pub layer_id: LayerId,
    pub channel: LayerGraphChannel,
    pub grab_frame: u32,
    pub items: Vec<(LayerGraphChannel, u32)>,
    pub start_pos: Pos2,
    pub start_val: f32,
    pub locked_scale: (f32, f32),
    pub frame_delta: i32,
    pub value_delta: f32,
    pub axis_lock: KeyDragAxisLock,
    pub moved: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LayerBezierHandleDrag {
    pub layer_id: LayerId,
    pub key_frame: u32,
    pub channel: LayerGraphChannel,
    pub handle_idx: u8,
    pub cp1: [f32; 2],
    pub cp2: [f32; 2],
    pub paired_key_frame: Option<u32>,
    pub paired_cp1: [f32; 2],
    pub paired_cp2: [f32; 2],
}

#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct LayerGraphState {
    pub active_layer: Option<LayerId>,
    pub active_channel: Option<LayerGraphChannel>,
    pub visible_channels: BTreeSet<LayerGraphChannel>,
    pub outliner_anchor: Option<LayerGraphChannel>,
    pub collapsed_layers: BTreeSet<u64>,
    pub selected_keys: BTreeSet<(LayerGraphChannel, u32)>,
    pub key_anchor: Option<(LayerGraphChannel, u32)>,
    pub key_drag: Option<LayerGraphKeyDrag>,
    pub bezier_drag: Option<LayerBezierHandleDrag>,
    pub box_select: Option<(Pos2, Pos2)>,
}

impl LayerGraphState {
    pub(crate) fn has_active_drag(&self) -> bool {
        self.key_drag.is_some() || self.bezier_drag.is_some() || self.box_select.is_some()
    }

    pub(crate) fn cancel_drag(&mut self) {
        self.key_drag = None;
        self.bezier_drag = None;
        self.box_select = None;
    }

    pub(crate) fn focus(&mut self, layer_id: LayerId, ch: Option<AnimChannelId>) {
        let target = ch.map(LayerGraphChannel::Motion);
        let layer_changed = self.active_layer != Some(layer_id);
        let ch_changed = target.is_some() && self.active_channel != target;
        if layer_changed || ch_changed {
            self.selected_keys.clear();
            self.key_anchor = None;
            self.cancel_drag();
        }
        self.active_layer = Some(layer_id);
        self.collapsed_layers.remove(&layer_id.0);
        if let Some(target_ch) = target {
            self.active_channel = Some(target_ch);
            self.visible_channels.clear();
            self.visible_channels.insert(target_ch);
            self.outliner_anchor = Some(target_ch);
        } else {
            self.visible_channels.clear();
            if layer_changed {
                self.active_channel = None;
                self.outliner_anchor = None;
            }
        }
    }
}

/// Summary of one document layer that carries at least one `LayerMotion` or `LayerPuppet` keyframe.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct KeyedLayerSummary {
    pub id: LayerId,
    pub name: String,
    pub enabled: bool,
    pub locked: bool,
    pub channels: Vec<LayerGraphChannel>,
}

/// Encodes [`CameraInterp`] in the exact JSON schema expected by `animation.motion.editKeys`,
/// `animation.motion.setKey`, and `animation.motion.setInterp` (`{"bezier": [x1, y1, x2, y2]}`).
pub(crate) fn motion_interp_json_val(interp: CameraInterp) -> Value {
    match interp.sanitized() {
        CameraInterp::Bezier { cp1, cp2 } => json!({ "bezier": [cp1[0], cp1[1], cp2[0], cp2[1]] }),
        other => json!(interp_key_str(other)),
    }
}

/// Category label for a layer motion channel in Graph Studio.
pub(crate) fn layer_channel_group(ch: AnimChannelId) -> &'static str {
    if ch.is_transform() {
        "Transform"
    } else if ch.is_adjustment() {
        "Adjustment"
    } else {
        "Anim FX"
    }
}

pub(crate) fn layer_channel_color(ch: AnimChannelId) -> Color32 {
    match ch {
        AnimChannelId::PosX => Color32::from_rgb(235, 92, 92),
        AnimChannelId::PosY => Color32::from_rgb(86, 200, 120),
        AnimChannelId::DepthZ => Color32::from_rgb(78, 205, 196),
        AnimChannelId::ScaleX => Color32::from_rgb(88, 166, 255),
        AnimChannelId::ScaleY => Color32::from_rgb(130, 196, 255),
        AnimChannelId::Rotation => Color32::from_rgb(236, 178, 72),
        AnimChannelId::Opacity => Color32::from_rgb(186, 132, 245),
        AnimChannelId::FxTimingSpeed => Color32::from_rgb(245, 158, 11),
        AnimChannelId::FxWaveAmplitude => Color32::from_rgb(64, 212, 160),
        AnimChannelId::FxWaveWavelength => Color32::from_rgb(52, 184, 152),
        AnimChannelId::FxWaveFrequency => Color32::from_rgb(96, 224, 180),
        AnimChannelId::FxWaveAngle => Color32::from_rgb(124, 208, 130),
        AnimChannelId::FxWaveSwayBias => Color32::from_rgb(152, 220, 148),
        AnimChannelId::FxTurbStrength => Color32::from_rgb(232, 114, 196),
        AnimChannelId::FxTurbScale => Color32::from_rgb(204, 102, 224),
        AnimChannelId::FxTurbSpeed => Color32::from_rgb(240, 140, 176),
        AnimChannelId::FxTurbSwirl => Color32::from_rgb(180, 120, 240),
        AnimChannelId::FxLightRaysSourceX => Color32::from_rgb(250, 204, 72),
        AnimChannelId::FxLightRaysSourceY => Color32::from_rgb(245, 172, 64),
        AnimChannelId::FxLightRaysIntensity => Color32::from_rgb(255, 224, 102),
        AnimChannelId::FxLightRaysLength => Color32::from_rgb(240, 150, 80),
        AnimChannelId::FxLightRaysThreshold => Color32::from_rgb(230, 184, 110),
        AnimChannelId::FxLightRaysShimmer => Color32::from_rgb(255, 196, 128),
        AnimChannelId::FxWaterHorizonY => Color32::from_rgb(72, 188, 240),
        AnimChannelId::FxWaterAmplitude => Color32::from_rgb(56, 160, 232),
        AnimChannelId::FxWaterFrequency => Color32::from_rgb(92, 210, 245),
        AnimChannelId::FxWaterSpeed => Color32::from_rgb(64, 140, 220),
        AnimChannelId::FxWaterShimmer => Color32::from_rgb(124, 224, 250),
        AnimChannelId::FxWaterReflectionOpacity => Color32::from_rgb(104, 176, 240),
        AnimChannelId::FxCelLightAngle => Color32::from_rgb(255, 214, 112),
        AnimChannelId::FxCelShadowWidth => Color32::from_rgb(138, 122, 224),
        AnimChannelId::FxCelShadowSoftness => Color32::from_rgb(164, 148, 232),
        AnimChannelId::FxCelShadowOpacity => Color32::from_rgb(118, 102, 208),
        AnimChannelId::FxCelRimWidth => Color32::from_rgb(255, 236, 158),
        AnimChannelId::FxCelRimIntensity => Color32::from_rgb(255, 200, 110),
        AnimChannelId::FxLineBoilAmplitude => Color32::from_rgb(244, 148, 92),
        AnimChannelId::FxLineBoilScale => Color32::from_rgb(228, 124, 112),
        AnimChannelId::FxDriftSpeedX => Color32::from_rgb(88, 206, 232),
        AnimChannelId::FxDriftSpeedY => Color32::from_rgb(112, 184, 240),
        AnimChannelId::AdjExposure => Color32::from_rgb(255, 210, 96),
        AnimChannelId::AdjExposureOffset => Color32::from_rgb(230, 182, 118),
        AnimChannelId::AdjExposureGamma => Color32::from_rgb(255, 166, 92),
        AnimChannelId::AdjHue => Color32::from_rgb(242, 112, 218),
        AnimChannelId::AdjSaturation => Color32::from_rgb(255, 124, 148),
        AnimChannelId::AdjLightness => Color32::from_rgb(224, 232, 244),
        AnimChannelId::AdjBrightness => Color32::from_rgb(252, 224, 130),
        AnimChannelId::AdjContrast => Color32::from_rgb(172, 194, 230),
        AnimChannelId::AdjCbShadowsR => Color32::from_rgb(214, 78, 86),
        AnimChannelId::AdjCbShadowsG => Color32::from_rgb(76, 186, 112),
        AnimChannelId::AdjCbShadowsB => Color32::from_rgb(84, 132, 224),
        AnimChannelId::AdjCbMidtonesR => Color32::from_rgb(238, 102, 108),
        AnimChannelId::AdjCbMidtonesG => Color32::from_rgb(104, 214, 138),
        AnimChannelId::AdjCbMidtonesB => Color32::from_rgb(112, 162, 246),
        AnimChannelId::AdjCbHighlightsR => Color32::from_rgb(255, 140, 144),
        AnimChannelId::AdjCbHighlightsG => Color32::from_rgb(144, 236, 170),
        AnimChannelId::AdjCbHighlightsB => Color32::from_rgb(150, 194, 255),
        AnimChannelId::AdjVibrance => Color32::from_rgb(255, 138, 92),
        AnimChannelId::AdjVibranceSat => Color32::from_rgb(244, 106, 164),
        AnimChannelId::AdjPhotoFilterDensity => Color32::from_rgb(242, 164, 72),
        AnimChannelId::AdjThresholdLevel => Color32::from_rgb(196, 204, 216),
        AnimChannelId::AdjPosterizeLevels => Color32::from_rgb(152, 218, 210),
    }
}

pub(crate) fn layer_channel_unit(ch: AnimChannelId) -> &'static str {
    match ch {
        AnimChannelId::PosX
        | AnimChannelId::PosY
        | AnimChannelId::FxWaveAmplitude
        | AnimChannelId::FxWaveWavelength
        | AnimChannelId::FxTurbStrength
        | AnimChannelId::FxTurbScale
        | AnimChannelId::FxWaterAmplitude
        | AnimChannelId::FxCelShadowWidth
        | AnimChannelId::FxCelRimWidth
        | AnimChannelId::FxLineBoilAmplitude
        | AnimChannelId::FxLineBoilScale => "px",
        AnimChannelId::FxDriftSpeedX | AnimChannelId::FxDriftSpeedY => "px/s",
        AnimChannelId::DepthZ => "z",
        AnimChannelId::ScaleX | AnimChannelId::ScaleY | AnimChannelId::FxTimingSpeed => "x",
        AnimChannelId::Rotation | AnimChannelId::FxWaveAngle | AnimChannelId::FxCelLightAngle | AnimChannelId::AdjHue => "deg",
        AnimChannelId::FxWaveFrequency | AnimChannelId::FxTurbSpeed | AnimChannelId::FxWaterSpeed => "Hz",
        AnimChannelId::AdjExposure => "EV",
        AnimChannelId::AdjSaturation
        | AnimChannelId::AdjLightness
        | AnimChannelId::AdjVibrance
        | AnimChannelId::AdjVibranceSat
        | AnimChannelId::AdjPhotoFilterDensity => "%",
        AnimChannelId::Opacity
        | AnimChannelId::FxWaveSwayBias
        | AnimChannelId::FxTurbSwirl
        | AnimChannelId::FxLightRaysSourceX
        | AnimChannelId::FxLightRaysSourceY
        | AnimChannelId::FxLightRaysIntensity
        | AnimChannelId::FxLightRaysLength
        | AnimChannelId::FxLightRaysThreshold
        | AnimChannelId::FxLightRaysShimmer
        | AnimChannelId::FxWaterHorizonY
        | AnimChannelId::FxWaterFrequency
        | AnimChannelId::FxWaterShimmer
        | AnimChannelId::FxWaterReflectionOpacity
        | AnimChannelId::FxCelShadowSoftness
        | AnimChannelId::FxCelShadowOpacity
        | AnimChannelId::FxCelRimIntensity
        | AnimChannelId::AdjExposureOffset
        | AnimChannelId::AdjExposureGamma
        | AnimChannelId::AdjBrightness
        | AnimChannelId::AdjContrast
        | AnimChannelId::AdjCbShadowsR
        | AnimChannelId::AdjCbShadowsG
        | AnimChannelId::AdjCbShadowsB
        | AnimChannelId::AdjCbMidtonesR
        | AnimChannelId::AdjCbMidtonesG
        | AnimChannelId::AdjCbMidtonesB
        | AnimChannelId::AdjCbHighlightsR
        | AnimChannelId::AdjCbHighlightsG
        | AnimChannelId::AdjCbHighlightsB
        | AnimChannelId::AdjThresholdLevel
        | AnimChannelId::AdjPosterizeLevels => "",
    }
}

pub(crate) fn layer_channel_decimals(ch: AnimChannelId) -> usize {
    match ch {
        AnimChannelId::AdjThresholdLevel | AnimChannelId::AdjPosterizeLevels => 0,
        AnimChannelId::PosX
        | AnimChannelId::PosY
        | AnimChannelId::DepthZ
        | AnimChannelId::Rotation
        | AnimChannelId::FxWaveAmplitude
        | AnimChannelId::FxWaveWavelength
        | AnimChannelId::FxWaveAngle
        | AnimChannelId::FxTurbStrength
        | AnimChannelId::FxTurbScale
        | AnimChannelId::FxWaterAmplitude
        | AnimChannelId::FxWaterFrequency
        | AnimChannelId::FxCelLightAngle
        | AnimChannelId::FxCelShadowWidth
        | AnimChannelId::FxCelRimWidth
        | AnimChannelId::FxLineBoilAmplitude
        | AnimChannelId::FxLineBoilScale
        | AnimChannelId::FxDriftSpeedX
        | AnimChannelId::FxDriftSpeedY
        | AnimChannelId::AdjHue
        | AnimChannelId::AdjSaturation
        | AnimChannelId::AdjLightness
        | AnimChannelId::AdjBrightness
        | AnimChannelId::AdjContrast
        | AnimChannelId::AdjCbShadowsR
        | AnimChannelId::AdjCbShadowsG
        | AnimChannelId::AdjCbShadowsB
        | AnimChannelId::AdjCbMidtonesR
        | AnimChannelId::AdjCbMidtonesG
        | AnimChannelId::AdjCbMidtonesB
        | AnimChannelId::AdjCbHighlightsR
        | AnimChannelId::AdjCbHighlightsG
        | AnimChannelId::AdjCbHighlightsB
        | AnimChannelId::AdjVibrance
        | AnimChannelId::AdjVibranceSat
        | AnimChannelId::AdjPhotoFilterDensity => 1,
        AnimChannelId::AdjExposureOffset => 4,
        AnimChannelId::ScaleX
        | AnimChannelId::ScaleY
        | AnimChannelId::Opacity
        | AnimChannelId::FxTimingSpeed
        | AnimChannelId::FxWaveFrequency
        | AnimChannelId::FxWaveSwayBias
        | AnimChannelId::FxTurbSpeed
        | AnimChannelId::FxTurbSwirl
        | AnimChannelId::FxLightRaysSourceX
        | AnimChannelId::FxLightRaysSourceY
        | AnimChannelId::FxLightRaysIntensity
        | AnimChannelId::FxLightRaysLength
        | AnimChannelId::FxLightRaysThreshold
        | AnimChannelId::FxLightRaysShimmer
        | AnimChannelId::FxWaterHorizonY
        | AnimChannelId::FxWaterSpeed
        | AnimChannelId::FxWaterShimmer
        | AnimChannelId::FxWaterReflectionOpacity
        | AnimChannelId::FxCelShadowSoftness
        | AnimChannelId::FxCelShadowOpacity
        | AnimChannelId::FxCelRimIntensity
        | AnimChannelId::AdjExposure
        | AnimChannelId::AdjExposureGamma => 2,
    }
}

pub(crate) fn layer_channel_drag_speed(ch: AnimChannelId) -> f64 {
    match ch {
        AnimChannelId::PosX
        | AnimChannelId::PosY
        | AnimChannelId::FxWaveAmplitude
        | AnimChannelId::FxTurbStrength
        | AnimChannelId::FxWaterAmplitude
        | AnimChannelId::FxWaterFrequency
        | AnimChannelId::FxCelShadowWidth
        | AnimChannelId::FxCelRimWidth => 0.5,
        AnimChannelId::FxLineBoilAmplitude => 0.2,
        AnimChannelId::DepthZ
        | AnimChannelId::FxLineBoilScale
        | AnimChannelId::AdjHue
        | AnimChannelId::AdjSaturation
        | AnimChannelId::AdjLightness
        | AnimChannelId::AdjBrightness
        | AnimChannelId::AdjContrast
        | AnimChannelId::AdjCbShadowsR
        | AnimChannelId::AdjCbShadowsG
        | AnimChannelId::AdjCbShadowsB
        | AnimChannelId::AdjCbMidtonesR
        | AnimChannelId::AdjCbMidtonesG
        | AnimChannelId::AdjCbMidtonesB
        | AnimChannelId::AdjCbHighlightsR
        | AnimChannelId::AdjCbHighlightsG
        | AnimChannelId::AdjCbHighlightsB
        | AnimChannelId::AdjVibrance
        | AnimChannelId::AdjVibranceSat
        | AnimChannelId::AdjPhotoFilterDensity
        | AnimChannelId::AdjThresholdLevel
        | AnimChannelId::AdjPosterizeLevels => 1.0,
        AnimChannelId::FxWaveWavelength
        | AnimChannelId::FxTurbScale
        | AnimChannelId::FxDriftSpeedX
        | AnimChannelId::FxDriftSpeedY => 2.0,
        AnimChannelId::Rotation | AnimChannelId::FxWaveAngle | AnimChannelId::FxCelLightAngle => 0.25,
        AnimChannelId::AdjExposure | AnimChannelId::AdjExposureGamma => 0.05,
        AnimChannelId::AdjExposureOffset => 0.005,
        AnimChannelId::FxTimingSpeed
        | AnimChannelId::FxWaveFrequency
        | AnimChannelId::FxWaveSwayBias
        | AnimChannelId::FxTurbSpeed
        | AnimChannelId::FxTurbSwirl
        | AnimChannelId::FxLightRaysIntensity
        | AnimChannelId::FxLightRaysLength
        | AnimChannelId::FxCelRimIntensity => 0.02,
        AnimChannelId::ScaleX
        | AnimChannelId::ScaleY
        | AnimChannelId::Opacity
        | AnimChannelId::FxLightRaysSourceX
        | AnimChannelId::FxLightRaysSourceY
        | AnimChannelId::FxLightRaysThreshold
        | AnimChannelId::FxLightRaysShimmer
        | AnimChannelId::FxWaterHorizonY
        | AnimChannelId::FxWaterSpeed
        | AnimChannelId::FxWaterShimmer
        | AnimChannelId::FxWaterReflectionOpacity
        | AnimChannelId::FxCelShadowSoftness
        | AnimChannelId::FxCelShadowOpacity => 0.01,
    }
}

pub(crate) fn layer_channel_default_half_span(ch: AnimChannelId) -> f32 {
    match ch {
        AnimChannelId::PosX | AnimChannelId::PosY | AnimChannelId::FxDriftSpeedX | AnimChannelId::FxDriftSpeedY => 60.0,
        AnimChannelId::DepthZ => 300.0,
        AnimChannelId::FxLineBoilAmplitude => 4.0,
        AnimChannelId::FxLineBoilScale => 16.0,
        AnimChannelId::AdjExposure | AnimChannelId::AdjExposureGamma => 2.0,
        AnimChannelId::AdjExposureOffset => 0.15,
        AnimChannelId::AdjHue => 45.0,
        AnimChannelId::AdjSaturation
        | AnimChannelId::AdjLightness
        | AnimChannelId::AdjBrightness
        | AnimChannelId::AdjContrast
        | AnimChannelId::AdjCbShadowsR
        | AnimChannelId::AdjCbShadowsG
        | AnimChannelId::AdjCbShadowsB
        | AnimChannelId::AdjCbMidtonesR
        | AnimChannelId::AdjCbMidtonesG
        | AnimChannelId::AdjCbMidtonesB
        | AnimChannelId::AdjCbHighlightsR
        | AnimChannelId::AdjCbHighlightsG
        | AnimChannelId::AdjCbHighlightsB
        | AnimChannelId::AdjVibrance
        | AnimChannelId::AdjVibranceSat
        | AnimChannelId::AdjPhotoFilterDensity => 30.0,
        AnimChannelId::AdjThresholdLevel | AnimChannelId::AdjPosterizeLevels => 32.0,
        AnimChannelId::ScaleX
        | AnimChannelId::ScaleY
        | AnimChannelId::FxTimingSpeed
        | AnimChannelId::FxWaveFrequency
        | AnimChannelId::FxTurbSpeed
        | AnimChannelId::FxWaterSpeed
        | AnimChannelId::FxLightRaysIntensity
        | AnimChannelId::FxLightRaysLength
        | AnimChannelId::FxCelRimIntensity => 0.5,
        AnimChannelId::Rotation | AnimChannelId::FxWaveAngle | AnimChannelId::FxCelLightAngle => 15.0,
        AnimChannelId::FxWaveAmplitude
        | AnimChannelId::FxTurbStrength
        | AnimChannelId::FxWaterAmplitude
        | AnimChannelId::FxWaterFrequency
        | AnimChannelId::FxCelShadowWidth
        | AnimChannelId::FxCelRimWidth => 10.0,
        AnimChannelId::FxWaveWavelength | AnimChannelId::FxTurbScale => 40.0,
        AnimChannelId::Opacity
        | AnimChannelId::FxWaveSwayBias
        | AnimChannelId::FxTurbSwirl
        | AnimChannelId::FxLightRaysSourceX
        | AnimChannelId::FxLightRaysSourceY
        | AnimChannelId::FxLightRaysThreshold
        | AnimChannelId::FxLightRaysShimmer
        | AnimChannelId::FxWaterHorizonY
        | AnimChannelId::FxWaterShimmer
        | AnimChannelId::FxWaterReflectionOpacity
        | AnimChannelId::FxCelShadowSoftness
        | AnimChannelId::FxCelShadowOpacity => 0.25,
    }
}

fn clamp_channel_val(ch: LayerGraphChannel, v: f32) -> f32 {
    let (def, lo, hi) = ch.bounds();
    if v.is_finite() { v.clamp(lo, hi) } else { def }
}

/// Collects ONLY layers in top-to-bottom order that have at least one `LayerMotion` or
/// `LayerPuppet` keyframe, listing keyed Motion channels followed by keyed Puppet pin channels.
pub(crate) fn collect_keyed_motion_layers(doc: &Document) -> Vec<KeyedLayerSummary> {
    let mut out = Vec::new();
    for (_, _, layer) in doc.walk().into_iter().rev() {
        let motion = layer.anim_motion.as_deref().filter(|m| m.has_any_keys());
        let puppet = layer.anim_puppet.as_deref().filter(|p| p.has_any_keys());
        if motion.is_none() && puppet.is_none() {
            continue;
        }
        let mut channels = Vec::new();
        if let Some(m) = motion {
            for (&ch, tr) in &m.tracks {
                if !tr.is_empty() {
                    channels.push(LayerGraphChannel::Motion(ch));
                }
            }
        }
        if let Some(p) = puppet {
            for pin in &p.pins {
                for pch in PuppetGraphPinCh::ALL {
                    if !pch.track(pin).is_empty() {
                        channels.push(LayerGraphChannel::Puppet { pin_id: pin.id, ch: pch });
                    }
                }
            }
        }
        if channels.is_empty() {
            continue;
        }
        let enabled = motion.is_some_and(|m| m.enabled) || puppet.is_some_and(|p| p.enabled);
        let locks = doc.effective_locks(layer.id);
        out.push(KeyedLayerSummary {
            id: layer.id,
            name: layer.name.clone(),
            enabled,
            locked: locks.all || locks.pixels,
            channels,
        });
    }
    out
}

fn clear_layer_graph_selection(lg: &mut LayerGraphState) {
    lg.active_layer = None;
    lg.active_channel = None;
    lg.visible_channels.clear();
    lg.outliner_anchor = None;
    lg.selected_keys.clear();
    lg.key_anchor = None;
    lg.cancel_drag();
}

/// Sanitizes `graph.layer_graph` and `graph.target_mode` against the current document and camera presence.
pub(crate) fn sanitize_layer_graph_state(doc: Option<&Document>, has_cam: bool, graph: &mut CameraGraphState) {
    let Some(doc) = doc else {
        graph.layer_graph.collapsed_layers.clear();
        clear_layer_graph_selection(&mut graph.layer_graph);
        if has_cam {
            graph.target_mode = GraphTargetMode::Camera;
        }
        return;
    };
    let keyed = collect_keyed_motion_layers(doc);
    graph
        .layer_graph
        .collapsed_layers
        .retain(|id| keyed.iter().any(|s| s.id.0 == *id));

    if keyed.is_empty() {
        clear_layer_graph_selection(&mut graph.layer_graph);
        if graph.target_mode == GraphTargetMode::Layer && has_cam {
            graph.target_mode = GraphTargetMode::Camera;
        }
        return;
    }

    if !has_cam {
        graph.target_mode = GraphTargetMode::Layer;
    }

    let lg = &mut graph.layer_graph;
    let cur_summary = lg
        .active_layer
        .and_then(|lid| keyed.iter().find(|s| s.id == lid))
        .unwrap_or(&keyed[0]);
    if lg.active_layer != Some(cur_summary.id) {
        lg.active_layer = Some(cur_summary.id);
        lg.visible_channels.clear();
        lg.selected_keys.clear();
        lg.key_anchor = None;
        lg.cancel_drag();
    }

    lg.visible_channels.retain(|ch| cur_summary.channels.contains(ch));
    if lg.visible_channels.is_empty() {
        lg.visible_channels.extend(cur_summary.channels.iter().copied());
    }

    let prev_ch = lg.active_channel;
    if !prev_ch.is_some_and(|ch| cur_summary.channels.contains(&ch)) {
        lg.active_channel = lg
            .visible_channels
            .iter()
            .next()
            .copied()
            .or_else(|| cur_summary.channels.first().copied());
        if lg.active_channel != prev_ch {
            lg.selected_keys.clear();
            lg.key_anchor = None;
            lg.cancel_drag();
        }
    }
    if let Some(anc) = lg.outliner_anchor
        && !cur_summary.channels.contains(&anc)
    {
        lg.outliner_anchor = lg.active_channel;
    }

    if let Some(lid) = lg.active_layer
        && let Some(layer) = doc.layer(lid)
    {
        lg.selected_keys
            .retain(|&(ch, f)| ch.track_on_layer(layer).is_some_and(|tr| tr.key_at(f).is_some()));
        if let Some((ach, af)) = lg.key_anchor
            && !ach.track_on_layer(layer).is_some_and(|tr| tr.key_at(af).is_some())
        {
            lg.key_anchor = None;
        }
    } else {
        lg.selected_keys.clear();
        lg.key_anchor = None;
    }

    if let Some(kd) = &lg.key_drag
        && (kd.layer_id != cur_summary.id || !cur_summary.channels.contains(&kd.channel))
    {
        lg.key_drag = None;
    }
    if let Some(bd) = &lg.bezier_drag
        && (bd.layer_id != cur_summary.id || !cur_summary.channels.contains(&bd.channel))
    {
        lg.bezier_drag = None;
    }
}

/// Applies Maya Outliner channel rules on a layer's keyed channels:
/// Click isolates, Ctrl+Click toggles, Shift+Click ranges (Ctrl+Shift additive).
pub(crate) fn apply_layer_outliner_channel_click(
    graph: &mut CameraGraphState,
    layer_id: LayerId,
    keyed_channels: &[LayerGraphChannel],
    ch: LayerGraphChannel,
    ctrl: bool,
    shift: bool,
) {
    graph.target_mode = GraphTargetMode::Layer;
    let lg = &mut graph.layer_graph;
    let prev_layer = lg.active_layer;
    let prev_ch = lg.active_channel;
    if prev_layer != Some(layer_id) {
        lg.active_layer = Some(layer_id);
        lg.visible_channels.clear();
        lg.outliner_anchor = None;
        lg.selected_keys.clear();
        lg.key_anchor = None;
        lg.cancel_drag();
    }

    if shift {
        let anchor_ch = lg.outliner_anchor.or(lg.active_channel).unwrap_or(ch);
        let a_idx = keyed_channels.iter().position(|&c| c == anchor_ch).unwrap_or(0);
        let b_idx = keyed_channels.iter().position(|&c| c == ch).unwrap_or(a_idx);
        let (lo, hi) = (a_idx.min(b_idx), a_idx.max(b_idx));
        if !ctrl {
            lg.visible_channels.clear();
        }
        for &c in keyed_channels.get(lo..=hi).unwrap_or(&[]) {
            lg.visible_channels.insert(c);
        }
        lg.visible_channels.insert(ch);
        lg.active_channel = Some(ch);
    } else if ctrl {
        if lg.visible_channels.contains(&ch) {
            lg.visible_channels.remove(&ch);
            if lg.active_channel == Some(ch)
                && let Some(next_vis) = keyed_channels.iter().copied().find(|c| lg.visible_channels.contains(c))
            {
                lg.active_channel = Some(next_vis);
            }
        } else {
            lg.visible_channels.insert(ch);
            lg.active_channel = Some(ch);
            lg.outliner_anchor = Some(ch);
        }
    } else {
        lg.visible_channels.clear();
        lg.visible_channels.insert(ch);
        lg.active_channel = Some(ch);
        lg.outliner_anchor = Some(ch);
    }

    if lg.active_channel != prev_ch {
        lg.selected_keys.retain(|&(c, _)| lg.visible_channels.contains(&c));
        lg.cancel_drag();
        if graph.auto_fit_on_select
            && let Some(ach) = lg.active_channel
        {
            let key = CameraGraphState::layer_y_view_key(layer_id.0, ach);
            graph.reset_y_view(&key);
            graph.y_frame_selected = false;
        }
    }
}

/// Clicking a parent layer in the LAYERS Outliner switches to Layer mode and restores all its keyed channels.
pub(crate) fn apply_layer_outliner_layer_click(
    graph: &mut CameraGraphState,
    layer_id: LayerId,
    keyed_channels: &[LayerGraphChannel],
) {
    graph.target_mode = GraphTargetMode::Layer;
    let lg = &mut graph.layer_graph;
    let layer_changed = lg.active_layer != Some(layer_id);
    lg.active_layer = Some(layer_id);
    lg.visible_channels = keyed_channels.iter().copied().collect();
    if layer_changed {
        lg.selected_keys.clear();
        lg.key_anchor = None;
        lg.cancel_drag();
    }
    let prev_ch = lg.active_channel;
    if !prev_ch.is_some_and(|c| keyed_channels.contains(&c)) {
        lg.active_channel = keyed_channels.first().copied();
        if lg.active_channel != prev_ch {
            lg.selected_keys.clear();
            lg.key_anchor = None;
            lg.cancel_drag();
        }
    }
    lg.outliner_anchor = lg.active_channel;
}

/// Fritsch-Carlson zero-overshoot auto tangent over `ScalarKey` segments.
#[cfg(test)]
pub(crate) fn compute_auto_tangent_scalar_track(keys: &[ScalarKey], seg_idx: usize) -> CameraInterp {
    let pts: Vec<ChannelPoint> = keys
        .iter()
        .map(|k| ChannelPoint {
            frame: k.frame,
            val: k.value,
            interp: k.interp,
            breakdown: k.breakdown,
        })
        .collect();
    compute_auto_tangent_points(&pts, seg_idx, GraphChannel::X)
}

// ---------- Outliner rendering ----------

#[allow(clippy::too_many_arguments)]
fn paint_outliner_layer_row(
    ui: &mut egui::Ui,
    t: &Tokens,
    doc: &Document,
    summary: &KeyedLayerSummary,
    is_active_layer: bool,
    collapsed: bool,
    graph: &mut CameraGraphState,
    res: &mut CameraMenuResult,
) {
    let row_h = 20.0;
    let (row_rect, _) = ui.allocate_exact_size(vec2(ui.available_width().max(40.0), row_h), Sense::hover());
    if is_active_layer {
        ui.painter().rect_filled(row_rect, CornerRadius::from(2.0), t.accent_soft.gamma_multiply(0.5));
    }
    let cy = row_rect.center().y;
    let chev_rect = Rect::from_min_size(pos2(row_rect.left() + 2.0, cy - 7.0), vec2(14.0, 14.0));
    let chev_resp = ui.interact(chev_rect, egui::Id::unique(("lg-out-col", summary.id.0)), Sense::click());
    crate::icons::paint(ui, chev_rect, if collapsed { "chevron-right" } else { "chevron-down" }, 11.0, t.text_dim);
    let col_label = format!("Collapse layer {}", summary.name);
    chev_resp.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Button, true, col_label.clone()));
    if chev_resp.clicked() {
        if collapsed {
            graph.layer_graph.collapsed_layers.remove(&summary.id.0);
        } else {
            graph.layer_graph.collapsed_layers.insert(summary.id.0);
        }
    }

    let eye_rect = Rect::from_min_size(pos2(row_rect.right() - 18.0, cy - 7.0), vec2(15.0, 14.0));
    let eye_resp = ui.interact(eye_rect, egui::Id::unique(("lg-out-eye", summary.id.0)), Sense::click());
    let eye_col = if summary.locked {
        t.text_faint
    } else if summary.enabled {
        t.text
    } else {
        t.text_dim
    };
    crate::icons::paint(ui, eye_rect, if summary.enabled { "eye" } else { "eye-off" }, 11.0, eye_col);
    let eye_label = format!("Toggle motion {}", summary.name);
    eye_resp.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Button, !summary.locked, eye_label.clone()));
    if !summary.locked && eye_resp.clicked() {
        res.stop = true;
        let has_motion = summary.channels.iter().any(|c| matches!(c, LayerGraphChannel::Motion(_)));
        let has_puppet = summary.channels.iter().any(|c| matches!(c, LayerGraphChannel::Puppet { .. }));
        if has_motion {
            res.actions.push((
                "animation.motion.setEnabled",
                json!({ "layer": summary.id.0, "enabled": !summary.enabled }),
            ));
        }
        if has_puppet {
            res.actions.push((
                "animation.puppet.setSettings",
                json!({ "layer": summary.id.0, "enabled": !summary.enabled }),
            ));
        }
    }

    let name_rect = Rect::from_min_max(
        pos2(chev_rect.right() + 2.0, row_rect.top() + 1.0),
        pos2((eye_rect.left() - 2.0).max(chev_rect.right() + 12.0), row_rect.bottom() - 1.0),
    );
    let name_resp = ui.interact(name_rect, egui::Id::unique(("lg-out-layer", summary.id.0)), Sense::click());
    let layer_access = format!("Layer {}", summary.name);
    name_resp.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Button, true, layer_access.clone()));
    let dot_x = name_rect.left() + 4.0;
    if is_active_layer {
        ui.painter().circle_filled(pos2(dot_x, cy), 2.5, t.accent);
    }
    let tx = if is_active_layer { dot_x + 6.0 } else { name_rect.left() + 2.0 };
    let text_rect = Rect::from_min_max(pos2(tx, name_rect.top()), name_rect.max);
    let disp_name = sanitize_ascii_truncated(&summary.name, 16);
    ui.painter().with_clip_rect(text_rect).text(
        pos2(tx, cy),
        Align2::LEFT_CENTER,
        disp_name,
        FontId::proportional(10.5),
        if is_active_layer { t.text } else { t.text_dim },
    );
    if name_resp.clicked() {
        apply_layer_outliner_layer_click(graph, summary.id, &summary.channels);
        res.actions.push(("layer.select", json!({ "layer": summary.id.0 })));
    }
    name_resp.context_menu(|ui| {
        if ui.button("Select All Layer Keys").clicked() {
            apply_layer_outliner_layer_click(graph, summary.id, &summary.channels);
            graph.layer_graph.selected_keys.clear();
            if let Some(layer) = doc.layer(summary.id) {
                for &ch in &summary.channels {
                    if let Some(tr) = ch.track_on_layer(layer) {
                        for k in &tr.keys {
                            graph.layer_graph.selected_keys.insert((ch, k.frame));
                        }
                    }
                }
            }
            graph.layer_graph.key_anchor = graph.layer_graph.selected_keys.iter().next_back().copied();
            ui.close();
        }
        if ui.add_enabled(!summary.locked, egui::Button::new("Clear All Layer Keys")).clicked() {
            res.stop = true;
            if summary.channels.iter().any(|c| matches!(c, LayerGraphChannel::Motion(_))) {
                res.set_layer_motion_preview = Some(None);
                res.actions.push(("animation.motion.clearTrack", json!({ "layer": summary.id.0, "scope": "all" })));
            }
            if summary.channels.iter().any(|c| matches!(c, LayerGraphChannel::Puppet { .. })) {
                res.set_puppet_live_preview = Some(None);
                res.actions.push(("animation.puppet.clear", json!({ "layer": summary.id.0, "scope": "keys" })));
            }
            ui.close();
        }
    });
}

fn emit_outliner_channel_clear(doc: &Document, layer_id: LayerId, ch: LayerGraphChannel, res: &mut CameraMenuResult) {
    res.stop = true;
    match ch {
        LayerGraphChannel::Motion(mch) => {
            res.set_layer_motion_preview = Some(None);
            res.actions.push(("animation.motion.clearTrack", json!({ "layer": layer_id.0, "channel": mch.id() })));
        }
        LayerGraphChannel::Puppet { pin_id, ch: pch } => {
            res.set_puppet_live_preview = Some(None);
            let frames: Vec<u32> = doc
                .layer(layer_id)
                .and_then(|l| ch.track_on_layer(l))
                .map(|tr| tr.keys.iter().map(|k| k.frame).collect())
                .unwrap_or_default();
            if !frames.is_empty() {
                res.actions.push((
                    "animation.puppet.deleteKey",
                    json!({ "layer": layer_id.0, "pinId": pin_id.0, "channel": pch.id(), "frames": frames }),
                ));
            }
        }
    }
}

fn emit_outliner_channel_infinity(layer_id: LayerId, ch: LayerGraphChannel, is_pre: bool, mode: InfinityMode, res: &mut CameraMenuResult) {
    let key = if is_pre { "pre" } else { "post" };
    res.stop = true;
    match ch {
        LayerGraphChannel::Motion(mch) => {
            res.actions.push(("animation.motion.setInfinity", json!({ "layer": layer_id.0, "channel": mch.id(), key: mode.id() })));
        }
        LayerGraphChannel::Puppet { pin_id, ch: pch } => {
            res.actions.push((
                "animation.puppet.setInfinity",
                json!({ "layer": layer_id.0, "pinId": pin_id.0, "channel": pch.id(), key: mode.id() }),
            ));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_outliner_layer_channel_row(
    ui: &mut egui::Ui,
    t: &Tokens,
    doc: &Document,
    summary: &KeyedLayerSummary,
    ch: LayerGraphChannel,
    cur: u32,
    is_active_layer: bool,
    graph: &mut CameraGraphState,
    res: &mut CameraMenuResult,
) {
    let row_h = 18.0;
    let (row_rect, _) = ui.allocate_exact_size(vec2(ui.available_width().max(40.0), row_h), Sense::hover());
    let vis = is_active_layer && graph.layer_graph.visible_channels.contains(&ch);
    let is_cur = is_active_layer && graph.layer_graph.active_channel == Some(ch);
    if is_cur {
        ui.painter().rect_filled(row_rect, CornerRadius::from(2.0), t.accent_soft.gamma_multiply(0.35));
    }
    let cy = row_rect.center().y;
    let hit_rect = Rect::from_min_max(pos2(row_rect.left() + 14.0, row_rect.top()), row_rect.max);
    let puppet = doc.layer(summary.id).and_then(|l| l.anim_puppet.as_deref());
    let ch_lbl = ch.display_label(puppet);
    let tip = format!(
        "{ch_lbl} [{}] - Click: Isolate | Ctrl+Click: Toggle | Shift+Click: Range | Right-click: Menu",
        ch.group_label()
    );
    let resp = ui
        .interact(hit_rect, egui::Id::unique(("lg-ch-row", summary.id.0, ch)), Sense::click())
        .on_hover_text(tip);
    let ch_access = format!("{} - {ch_lbl}", summary.name);
    resp.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Button, true, ch_access.clone()));
    let col = ch.color();
    let dot_col = if vis { col } else { col.gamma_multiply(0.45) };
    ui.painter().circle_filled(pos2(hit_rect.left() + 4.0, cy), 3.0, dot_col);
    ui.painter().with_clip_rect(hit_rect).text(
        pos2(hit_rect.left() + 11.0, cy),
        Align2::LEFT_CENTER,
        ch_lbl,
        FontId::proportional(10.0),
        if vis { t.text } else { t.text_dim },
    );
    if resp.clicked() {
        let (ctrl, shift) = ui.input(|i| (i.modifiers.ctrl || i.modifiers.command, i.modifiers.shift));
        apply_layer_outliner_channel_click(graph, summary.id, &summary.channels, ch, ctrl, shift);
        res.actions.push(("layer.select", json!({ "layer": summary.id.0 })));
    }
    resp.context_menu(|ui| {
        if ui.button("Select All Keys").clicked() {
            apply_layer_outliner_channel_click(graph, summary.id, &summary.channels, ch, false, false);
            graph.layer_graph.selected_keys.clear();
            if let Some(tr) = doc.layer(summary.id).and_then(|l| ch.track_on_layer(l)) {
                for k in &tr.keys {
                    graph.layer_graph.selected_keys.insert((ch, k.frame));
                }
            }
            graph.layer_graph.key_anchor = graph.layer_graph.selected_keys.iter().next_back().copied();
            ui.close();
        }
        if ui.add_enabled(!summary.locked, egui::Button::new("Insert Key at Playhead")).clicked() {
            emit_insert_key_for_channel(doc, summary.id, ch, cur, graph.default_tangent, res);
            ui.close();
        }
        if ui.add_enabled(!summary.locked, egui::Button::new("Clear Channel")).clicked() {
            emit_outliner_channel_clear(doc, summary.id, ch, res);
            ui.close();
        }
        ui.separator();
        let (pre_inf, post_inf) = doc
            .layer(summary.id)
            .and_then(|l| ch.track_on_layer(l))
            .map_or((InfinityMode::Constant, InfinityMode::Constant), |tr| (tr.pre_infinity, tr.post_infinity));
        ui.menu_button("Pre-Infinity", |ui| {
            for mode in InfinityMode::ALL {
                if ui.selectable_label(pre_inf == mode, mode.label()).clicked() && !summary.locked {
                    emit_outliner_channel_infinity(summary.id, ch, true, mode, res);
                    ui.close();
                }
            }
        });
        ui.menu_button("Post-Infinity", |ui| {
            for mode in InfinityMode::ALL {
                if ui.selectable_label(post_inf == mode, mode.label()).clicked() && !summary.locked {
                    emit_outliner_channel_infinity(summary.id, ch, false, mode, res);
                    ui.close();
                }
            }
        });
    });
}

/// Renders the compact `LAYERS` section inside the shared Graph Outliner scroll area.
pub(crate) fn paint_layers_outliner_section(
    ui: &mut egui::Ui,
    t: &Tokens,
    doc: Option<&Document>,
    cur: u32,
    graph: &mut CameraGraphState,
    res: &mut CameraMenuResult,
) -> bool {
    let Some(doc) = doc else {
        return false;
    };
    let keyed = collect_keyed_motion_layers(doc);
    if keyed.is_empty() {
        return false;
    }
    ui.add_space(3.0);
    ui.label(RichText::new("LAYERS").size(9.5).strong().monospace().color(t.text_dim));
    let in_layer_mode = graph.target_mode == GraphTargetMode::Layer;
    for summary in &keyed {
        let is_active = in_layer_mode && graph.layer_graph.active_layer == Some(summary.id);
        let collapsed = graph.layer_graph.collapsed_layers.contains(&summary.id.0);
        paint_outliner_layer_row(ui, t, doc, summary, is_active, collapsed, graph, res);
        if !collapsed {
            for &ch in &summary.channels {
                paint_outliner_layer_channel_row(ui, t, doc, summary, ch, cur, is_active, graph, res);
            }
        }
    }
    true
}

// ---------- Active layer lookup & fit bounds ----------

struct ActiveLayerContext<'a> {
    doc_id: u64,
    layer_id: LayerId,
    locked: bool,
    z_depth: f32,
    motion: Option<&'a LayerMotion>,
    puppet: Option<&'a LayerPuppet>,
    channel: LayerGraphChannel,
}

impl<'a> ActiveLayerContext<'a> {
    fn track(&self, ch: LayerGraphChannel) -> Option<&'a ScalarTrack> {
        match ch {
            LayerGraphChannel::Motion(mch) => self.motion.and_then(|m| m.track(mch)),
            LayerGraphChannel::Puppet { pin_id, ch: pch } => self.puppet.and_then(|p| p.pin(pin_id)).map(|pin| pch.track(pin)),
        }
    }

    fn eval_at_frame(&self, ch: LayerGraphChannel, frame: usize) -> f32 {
        let (def, min, max) = ch.bounds();
        let fallback = if ch == LayerGraphChannel::Motion(AnimChannelId::DepthZ) { self.z_depth } else { def };
        self.track(ch).map_or(fallback, |tr| tr.eval_at(frame, fallback, min, max))
    }

    fn all_key_frames(&self) -> Vec<u32> {
        let mut frames = Vec::new();
        if let Some(m) = self.motion {
            frames.extend(m.all_key_frames());
        }
        if let Some(p) = self.puppet {
            frames.extend(p.all_key_frames());
        }
        frames.sort_unstable();
        frames.dedup();
        frames
    }
}

fn active_layer_context<'a>(doc: Option<&'a Document>, graph: &CameraGraphState) -> Option<ActiveLayerContext<'a>> {
    let doc = doc?;
    let lid = graph.layer_graph.active_layer?;
    let ch = graph.layer_graph.active_channel?;
    let layer = doc.layer(lid)?;
    let motion = layer.anim_motion.as_deref();
    let puppet = layer.anim_puppet.as_deref();
    if motion.is_none() && puppet.is_none() {
        return None;
    }
    let locks = doc.effective_locks(lid);
    Some(ActiveLayerContext {
        doc_id: doc.id.0,
        layer_id: lid,
        locked: locks.all || locks.pixels,
        z_depth: layer.z_depth,
        motion,
        puppet,
        channel: ch,
    })
}

fn primary_selected_scalar_key(
    keys: &[ScalarKey],
    ch: LayerGraphChannel,
    cur: u32,
    selected: &BTreeSet<(LayerGraphChannel, u32)>,
) -> Option<ScalarKey> {
    if let Some(&(_, last_f)) = selected.iter().rev().find(|&&(c, _)| c == ch)
        && let Some(k) = keys.iter().find(|k| k.frame == last_f)
    {
        return Some(*k);
    }
    keys.iter().find(|k| k.frame == cur).copied()
}

fn collect_layer_tangent_targets(
    ctx: &ActiveLayerContext<'_>,
    cur: u32,
    graph: &CameraGraphState,
) -> BTreeMap<LayerGraphChannel, Vec<u32>> {
    let mut by_ch: BTreeMap<LayerGraphChannel, Vec<u32>> = BTreeMap::new();
    if !graph.layer_graph.selected_keys.is_empty() {
        for &(ch, f) in &graph.layer_graph.selected_keys {
            if ctx.track(ch).is_some_and(|tr| tr.key_at(f).is_some()) {
                by_ch.entry(ch).or_default().push(f);
            }
        }
        return by_ch;
    }
    for &ch in &graph.layer_graph.visible_channels {
        if let Some(tr) = ctx.track(ch)
            && tr.key_at(cur).is_some()
        {
            by_ch.entry(ch).or_default().push(cur);
        }
    }
    if by_ch.is_empty()
        && let Some(tr) = ctx.track(ctx.channel)
        && let Some(k) = tr.keys.iter().rfind(|k| k.frame <= cur).or_else(|| tr.keys.first())
    {
        by_ch.entry(ctx.channel).or_default().push(k.frame);
    }
    by_ch
}

fn emit_insert_key_for_channel(
    doc: &Document,
    layer_id: LayerId,
    ch: LayerGraphChannel,
    frame: u32,
    default_tangent: CameraInterp,
    res: &mut CameraMenuResult,
) {
    res.stop = true;
    match ch {
        LayerGraphChannel::Motion(mch) => {
            res.set_layer_motion_preview = Some(None);
            res.actions.push((
                "animation.motion.insertKey",
                json!({
                    "layer": layer_id.0,
                    "channel": mch.id(),
                    "frame": frame,
                    "defaultInterp": motion_interp_json_val(default_tangent),
                }),
            ));
        }
        LayerGraphChannel::Puppet { pin_id, ch: pch } => {
            let (def, lo, hi) = pch.bounds();
            let val = doc
                .layer(layer_id)
                .and_then(|l| ch.track_on_layer(l))
                .map_or(def, |tr| tr.eval_at(frame as usize, def, lo, hi));
            res.set_puppet_live_preview = Some(None);
            res.actions.push((
                "animation.puppet.setKey",
                json!({
                    "layer": layer_id.0,
                    "pinId": pin_id.0,
                    "frame": frame,
                    pch.id(): val,
                    "interp": motion_interp_json_val(default_tangent),
                }),
            ));
        }
    }
}

pub(crate) fn emit_layer_insert_key_at(
    doc: Option<&Document>,
    frame: u32,
    graph: &CameraGraphState,
    res: &mut CameraMenuResult,
) {
    let Some(doc) = doc else { return };
    let Some(ctx) = active_layer_context(Some(doc), graph) else { return };
    if ctx.locked {
        return;
    }
    emit_insert_key_for_channel(doc, ctx.layer_id, ctx.channel, frame, graph.default_tangent, res);
}

fn emit_delete_selected_layer_keys(ctx: &ActiveLayerContext<'_>, lg: &mut LayerGraphState, res: &mut CameraMenuResult) {
    if ctx.locked || lg.selected_keys.is_empty() {
        return;
    }
    let mut motion_by_ch: BTreeMap<AnimChannelId, Vec<u32>> = BTreeMap::new();
    let mut puppet_by_ch: BTreeMap<(PuppetPinId, PuppetGraphPinCh), Vec<u32>> = BTreeMap::new();
    for &(ch, f) in &lg.selected_keys {
        if !ctx.track(ch).is_some_and(|tr| tr.key_at(f).is_some()) {
            continue;
        }
        match ch {
            LayerGraphChannel::Motion(mch) => motion_by_ch.entry(mch).or_default().push(f),
            LayerGraphChannel::Puppet { pin_id, ch: pch } => puppet_by_ch.entry((pin_id, pch)).or_default().push(f),
        }
    }
    if motion_by_ch.is_empty() && puppet_by_ch.is_empty() {
        return;
    }
    lg.selected_keys.clear();
    lg.key_anchor = None;
    res.stop = true;
    if !motion_by_ch.is_empty() {
        res.set_layer_motion_preview = Some(None);
        let items: Vec<Value> = motion_by_ch
            .into_iter()
            .map(|(ch, frames)| json!({ "channel": ch.id(), "frames": frames }))
            .collect();
        res.actions.push(("animation.motion.batchDeleteKeys", json!({ "layer": ctx.layer_id.0, "items": items })));
    }
    if !puppet_by_ch.is_empty() {
        res.set_puppet_live_preview = Some(None);
        for ((pin_id, pch), frames) in puppet_by_ch {
            res.actions.push((
                "animation.puppet.deleteKey",
                json!({ "layer": ctx.layer_id.0, "pinId": pin_id.0, "channel": pch.id(), "frames": frames }),
            ));
        }
    }
}

pub(crate) fn emit_layer_batch_delete_from_doc(
    doc: Option<&Document>,
    graph: &mut CameraGraphState,
    res: &mut CameraMenuResult,
) {
    let Some(ctx) = active_layer_context(doc, graph) else { return };
    emit_delete_selected_layer_keys(&ctx, &mut graph.layer_graph, res);
}

fn build_layer_motion_preview(
    doc_id: u64,
    layer_id: LayerId,
    frame: usize,
    base: &LayerMotion,
    ch: AnimChannelId,
    keys: &[ScalarKey],
    dragging: bool,
) -> LayerMotionLivePreview {
    let mut motion = base.clone();
    let (def, min, max) = ch.bounds();
    let track = motion.tracks.entry(ch).or_default();
    track.keys = keys.to_vec();
    track.normalize(def, min, max);
    motion.sanitize();
    LayerMotionLivePreview {
        doc_id,
        layer_id: layer_id.0,
        frame,
        motion,
        dragging,
    }
}

#[allow(clippy::too_many_arguments)]
fn build_puppet_channel_preview(
    doc_id: u64,
    layer_id: LayerId,
    frame: usize,
    base: &LayerPuppet,
    pin_id: PuppetPinId,
    ch: PuppetGraphPinCh,
    keys: &[ScalarKey],
    dragging: bool,
) -> PuppetLivePreview {
    let mut puppet = base.clone();
    let (def, min, max) = ch.bounds();
    if let Some(pin) = puppet.pin_mut(pin_id) {
        let tr = ch.track_mut(pin);
        tr.keys = keys.to_vec();
        tr.normalize(def, min, max);
    }
    puppet.sanitize();
    PuppetLivePreview {
        doc_id,
        layer_id: layer_id.0,
        frame,
        puppet,
        dragging,
    }
}

/// Computes frame bounds for `Fit All` / `Fit Sel` / `F` in Layer mode.
pub(crate) fn compute_layer_fit_bounds(
    doc: Option<&Document>,
    tl: &Timeline,
    graph: &CameraGraphState,
    use_sel: bool,
) -> Option<(usize, usize)> {
    let len = tl.duration.max(1);
    if use_sel
        && let (Some(a), Some(b)) = (
            graph.layer_graph.selected_keys.iter().map(|&(_, f)| f).min(),
            graph.layer_graph.selected_keys.iter().map(|&(_, f)| f).max(),
        )
    {
        return Some((a as usize, (b as usize).max(a as usize + 1)));
    }
    if let Some(ctx) = active_layer_context(doc, graph) {
        let mut lo = usize::MAX;
        let mut hi = 0usize;
        for &ch in &graph.layer_graph.visible_channels {
            if let Some(tr) = ctx.track(ch)
                && let (Some(a), Some(b)) = (tr.keys.first(), tr.keys.last())
            {
                lo = lo.min(a.frame as usize);
                hi = hi.max(b.frame as usize);
            }
        }
        if lo != usize::MAX {
            return Some((lo, hi.max(lo + 1)));
        }
        let all = ctx.all_key_frames();
        if let (Some(&a), Some(&b)) = (all.first(), all.last()) {
            return Some((a as usize, (b as usize).max(a as usize + 1)));
        }
    }
    Some((0, len.saturating_sub(1)))
}

// ---------- Toolbar ----------

#[derive(Clone, Copy)]
enum LayerTangentPreset {
    Auto,
    Flat,
    Linear,
    Stepped,
    Spline,
}

fn preset_interp_val(preset: LayerTangentPreset) -> CameraInterp {
    match preset {
        LayerTangentPreset::Auto => CameraInterp::Auto,
        LayerTangentPreset::Flat => CameraInterp::Bezier { cp1: [0.33, 0.0], cp2: [0.67, 1.0] },
        LayerTangentPreset::Linear => CameraInterp::Linear,
        LayerTangentPreset::Stepped => CameraInterp::Hold,
        LayerTangentPreset::Spline => CameraInterp::EaseInOut,
    }
}

fn emit_tangent_or_breakdown(
    ctx: &ActiveLayerContext<'_>,
    by_ch: BTreeMap<LayerGraphChannel, Vec<u32>>,
    interp: Option<CameraInterp>,
    breakdown: Option<bool>,
    res: &mut CameraMenuResult,
) {
    let iv = interp.map(motion_interp_json_val);
    let mut motion_items = Vec::new();
    let mut puppet_groups: Vec<(PuppetPinId, PuppetGraphPinCh, Vec<u32>)> = Vec::new();
    for (ch, frames) in by_ch {
        match ch {
            LayerGraphChannel::Motion(mch) => {
                let edits: Vec<Value> = frames
                    .into_iter()
                    .map(|f| {
                        let mut obj = serde_json::Map::new();
                        obj.insert("origFrame".into(), json!(f));
                        obj.insert("newFrame".into(), json!(f));
                        if let Some(ref v) = iv {
                            obj.insert("interp".into(), v.clone());
                        }
                        if let Some(bd) = breakdown {
                            obj.insert("breakdown".into(), json!(bd));
                        }
                        Value::Object(obj)
                    })
                    .collect();
                motion_items.push(json!({ "channel": mch.id(), "edits": edits }));
            }
            LayerGraphChannel::Puppet { pin_id, ch: pch } => {
                puppet_groups.push((pin_id, pch, frames));
            }
        }
    }
    if !motion_items.is_empty() {
        res.stop = true;
        res.set_layer_motion_preview = Some(None);
        res.actions.push(("animation.motion.batchEditKeys", json!({ "layer": ctx.layer_id.0, "items": motion_items })));
    }
    if puppet_groups.len() == 1
        && let Some((pin_id, pch, frames)) = puppet_groups.pop()
    {
        res.stop = true;
        res.set_puppet_live_preview = Some(None);
        let mut body = serde_json::Map::new();
        body.insert("layer".into(), json!(ctx.layer_id.0));
        body.insert("pinId".into(), json!(pin_id.0));
        body.insert("channel".into(), json!(pch.id()));
        body.insert("frames".into(), json!(frames));
        if let Some(v) = iv {
            body.insert("interp".into(), v);
        }
        if let Some(bd) = breakdown {
            body.insert("breakdown".into(), json!(bd));
        }
        res.actions.push(("animation.puppet.setInterp", Value::Object(body)));
    } else if !puppet_groups.is_empty() {
        let mut edits = Vec::new();
        for (pin_id, pch, frames) in puppet_groups {
            for f in frames {
                let mut obj = serde_json::Map::new();
                obj.insert("pinId".into(), json!(pin_id.0));
                obj.insert("channel".into(), json!(pch.id()));
                obj.insert("oldFrame".into(), json!(f));
                obj.insert("newFrame".into(), json!(f));
                if let Some(ref v) = iv {
                    obj.insert("interp".into(), v.clone());
                }
                if let Some(bd) = breakdown {
                    obj.insert("breakdown".into(), json!(bd));
                }
                edits.push(Value::Object(obj));
            }
        }
        res.stop = true;
        res.set_puppet_live_preview = Some(None);
        res.actions.push(("animation.puppet.editKeys", json!({ "layer": ctx.layer_id.0, "edits": edits })));
    }
}

fn apply_layer_interp_to_targets(
    ctx: &ActiveLayerContext<'_>,
    cur: u32,
    graph: &CameraGraphState,
    interp: CameraInterp,
    res: &mut CameraMenuResult,
) {
    if ctx.locked {
        return;
    }
    let by_ch = collect_layer_tangent_targets(ctx, cur, graph);
    if !by_ch.is_empty() {
        emit_tangent_or_breakdown(ctx, by_ch, Some(interp), None, res);
    }
}

fn apply_layer_tangent_preset(
    ctx: &ActiveLayerContext<'_>,
    cur: u32,
    graph: &CameraGraphState,
    preset: LayerTangentPreset,
    res: &mut CameraMenuResult,
) {
    apply_layer_interp_to_targets(ctx, cur, graph, preset_interp_val(preset), res);
}

fn toggle_layer_breakdown(ctx: &ActiveLayerContext<'_>, cur: u32, graph: &CameraGraphState, next_bd: bool, res: &mut CameraMenuResult) {
    if ctx.locked {
        return;
    }
    let by_ch = collect_layer_tangent_targets(ctx, cur, graph);
    if !by_ch.is_empty() {
        emit_tangent_or_breakdown(ctx, by_ch, None, Some(next_bd), res);
    }
}

#[derive(Clone, Copy)]
struct LayerValDraft {
    baseline: f32,
    value: f32,
}

fn preview_keys_with_value(keys: &[ScalarKey], frame: u32, val: f32) -> Vec<ScalarKey> {
    let mut preview_keys = keys.to_vec();
    if let Some(k) = preview_keys.iter_mut().find(|k| k.frame == frame) {
        k.value = val;
    } else {
        preview_keys.push(ScalarKey { frame, value: val, interp: CameraInterp::Linear, breakdown: false });
    }
    preview_keys
}

#[allow(clippy::too_many_arguments)]
fn paint_layer_frame_field(
    ui: &mut egui::Ui,
    t: &Tokens,
    ctx: &ActiveLayerContext<'_>,
    tl: &Timeline,
    orig_frame: u32,
    has_key: bool,
    esc_pressed: bool,
    graph: &mut CameraGraphState,
    res: &mut CameraMenuResult,
) {
    let ch = ctx.channel;
    let f_draft_id = egui::Id::unique(("lg-frame-draft", ctx.layer_id.0, ch));
    let mut f_1based = ui.ctx().data(|d| d.get_temp::<u32>(f_draft_id)).unwrap_or(orig_frame + 1);

    ui.label(RichText::new("F").small().color(t.text_dim));
    let f_resp = ui
        .add_enabled_ui(has_key && !ctx.locked, |ui| {
            ui.add_sized(
                vec2(46.0, 20.0),
                egui::DragValue::new(&mut f_1based).range(1..=(tl.duration.max(1) as u32)).speed(0.25),
            )
        })
        .inner;
    if f_resp.changed() {
        ui.ctx().data_mut(|d| d.insert_temp(f_draft_id, f_1based));
    }
    let f_commit = (f_resp.drag_stopped() || f_resp.lost_focus()) && !esc_pressed && f_1based.saturating_sub(1) != orig_frame;
    if f_commit && has_key && !ctx.locked {
        let nf = f_1based.saturating_sub(1).min((tl.duration.max(1) - 1) as u32);
        res.stop = true;
        match ch {
            LayerGraphChannel::Motion(mch) => {
                res.set_layer_motion_preview = Some(None);
                res.actions.push((
                    "animation.motion.editKeys",
                    json!({
                        "layer": ctx.layer_id.0,
                        "channel": mch.id(),
                        "edits": [{ "origFrame": orig_frame, "newFrame": nf }],
                        "slideBreakdowns": true,
                    }),
                ));
            }
            LayerGraphChannel::Puppet { pin_id, ch: pch } => {
                res.set_puppet_live_preview = Some(None);
                res.actions.push((
                    "animation.puppet.editKeys",
                    json!({
                        "layer": ctx.layer_id.0,
                        "edits": [{ "pinId": pin_id.0, "channel": pch.id(), "oldFrame": orig_frame, "newFrame": nf }],
                    }),
                ));
            }
        }
        graph.layer_graph.selected_keys.clear();
        graph.layer_graph.selected_keys.insert((ch, nf));
        graph.layer_graph.key_anchor = Some((ch, nf));
        ui.ctx().data_mut(|d| d.remove::<u32>(f_draft_id));
    } else if !f_resp.has_focus() && !f_resp.dragged() {
        ui.ctx().data_mut(|d| d.remove::<u32>(f_draft_id));
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_single_channel_preview(
    ctx: &ActiveLayerContext<'_>,
    effective_motion: Option<&LayerMotion>,
    effective_puppet: Option<&LayerPuppet>,
    cur: usize,
    ch: LayerGraphChannel,
    preview_keys: &[ScalarKey],
    dragging: bool,
    res: &mut CameraMenuResult,
) {
    match ch {
        LayerGraphChannel::Motion(mch) => {
            if let Some(m) = effective_motion {
                res.set_layer_motion_preview = Some(Some(build_layer_motion_preview(
                    ctx.doc_id,
                    ctx.layer_id,
                    cur,
                    m,
                    mch,
                    preview_keys,
                    dragging,
                )));
            }
        }
        LayerGraphChannel::Puppet { pin_id, ch: pch } => {
            if let Some(p) = effective_puppet {
                res.set_puppet_live_preview = Some(Some(build_puppet_channel_preview(
                    ctx.doc_id,
                    ctx.layer_id,
                    cur,
                    p,
                    pin_id,
                    pch,
                    preview_keys,
                    dragging,
                )));
            }
        }
    }
}

fn commit_toolbar_layer_value(
    ctx: &ActiveLayerContext<'_>,
    ch: LayerGraphChannel,
    orig_frame: u32,
    has_key: bool,
    clean: f32,
    default_tangent: CameraInterp,
    res: &mut CameraMenuResult,
) {
    res.stop = true;
    match ch {
        LayerGraphChannel::Motion(mch) => {
            res.set_layer_motion_preview = Some(None);
            if has_key {
                res.actions.push((
                    "animation.motion.editKeys",
                    json!({
                        "layer": ctx.layer_id.0,
                        "channel": mch.id(),
                        "edits": [{ "origFrame": orig_frame, "newFrame": orig_frame, "value": clean }],
                    }),
                ));
            } else {
                res.actions.push((
                    "animation.motion.setKey",
                    json!({
                        "layer": ctx.layer_id.0,
                        "frame": orig_frame,
                        "channel": mch.id(),
                        "value": clean,
                        "interp": motion_interp_json_val(default_tangent),
                    }),
                ));
            }
        }
        LayerGraphChannel::Puppet { pin_id, ch: pch } => {
            res.set_puppet_live_preview = Some(None);
            if has_key {
                res.actions.push((
                    "animation.puppet.editKeys",
                    json!({
                        "layer": ctx.layer_id.0,
                        "edits": [{ "pinId": pin_id.0, "channel": pch.id(), "oldFrame": orig_frame, "newFrame": orig_frame, "value": clean }],
                    }),
                ));
            } else {
                res.actions.push((
                    "animation.puppet.setKey",
                    json!({
                        "layer": ctx.layer_id.0,
                        "frame": orig_frame,
                        "pinId": pin_id.0,
                        pch.id(): clean,
                        "interp": motion_interp_json_val(default_tangent),
                    }),
                ));
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_layer_value_field(
    ui: &mut egui::Ui,
    ctx: &ActiveLayerContext<'_>,
    params: &CameraGraphParams<'_>,
    keys: &[ScalarKey],
    effective_motion: Option<&LayerMotion>,
    effective_puppet: Option<&LayerPuppet>,
    cur: u32,
    orig_frame: u32,
    has_key: bool,
    base_val: f32,
    default_tangent: CameraInterp,
    esc_pressed: bool,
    res: &mut CameraMenuResult,
) {
    let ch = ctx.channel;
    let v_draft_id = egui::Id::unique(("lg-val-draft", ctx.layer_id.0, ch));
    let draft = ui.ctx().data(|d| d.get_temp::<LayerValDraft>(v_draft_id));
    let baseline = draft.map_or(base_val, |dr| dr.baseline);
    let mut val_edit = draft.map_or(base_val, |dr| dr.value);

    let (_, v_min, v_max) = ch.bounds();
    ui.label(RichText::new(ch.display_label(ctx.puppet)).small().color(ch.color()));
    let v_resp = ui
        .add_enabled_ui(!ctx.locked, |ui| {
            ui.add_sized(
                vec2(72.0, 20.0),
                egui::DragValue::new(&mut val_edit)
                    .range(v_min..=v_max)
                    .speed(ch.drag_speed())
                    .fixed_decimals(ch.decimals())
                    .suffix(ch.unit()),
            )
        })
        .inner;
    if v_resp.changed() {
        ui.ctx().data_mut(|d| d.insert_temp(v_draft_id, LayerValDraft { baseline, value: val_edit }));
        if v_resp.dragged() {
            let clean = clamp_channel_val(ch, val_edit);
            let preview_keys = preview_keys_with_value(keys, orig_frame, clean);
            emit_single_channel_preview(ctx, effective_motion, effective_puppet, cur as usize, ch, &preview_keys, true, res);
        }
    }
    let v_commit = (v_resp.drag_stopped() || v_resp.lost_focus()) && !esc_pressed && (val_edit - baseline).abs() > 1e-4;
    if v_commit && !ctx.locked {
        let clean = clamp_channel_val(ch, val_edit);
        if has_key || params.layer_auto_key {
            commit_toolbar_layer_value(ctx, ch, orig_frame, has_key, clean, default_tangent, res);
        } else {
            let preview_keys = preview_keys_with_value(keys, orig_frame, clean);
            emit_single_channel_preview(ctx, effective_motion, effective_puppet, cur as usize, ch, &preview_keys, false, res);
        }
        ui.ctx().data_mut(|d| d.remove::<LayerValDraft>(v_draft_id));
    } else if v_resp.drag_stopped() {
        if params.layer_motion_live_preview.is_some_and(|p| p.dragging) {
            res.set_layer_motion_preview = Some(None);
        }
        if params.puppet_live_preview.is_some_and(|p| p.dragging) {
            res.set_puppet_live_preview = Some(None);
        }
        ui.ctx().data_mut(|d| d.remove::<LayerValDraft>(v_draft_id));
    } else if esc_pressed && (v_resp.dragged() || v_resp.has_focus() || v_resp.lost_focus()) {
        res.set_layer_motion_preview = Some(None);
        res.set_puppet_live_preview = Some(None);
        ui.ctx().data_mut(|d| d.remove::<LayerValDraft>(v_draft_id));
    } else if !v_resp.has_focus() && !v_resp.dragged() {
        ui.ctx().data_mut(|d| d.remove::<LayerValDraft>(v_draft_id));
    }
}

fn paint_layer_frame_value_fields(
    ui: &mut egui::Ui,
    t: &Tokens,
    ctx: &ActiveLayerContext<'_>,
    params: &CameraGraphParams<'_>,
    graph: &mut CameraGraphState,
    res: &mut CameraMenuResult,
) {
    let tl = params.tl;
    let cur = tl.current.min(tl.duration.max(1) - 1) as u32;
    let ch = ctx.channel;
    let keys = ctx.track(ch).map_or(&[][..], |tr| tr.keys.as_slice());
    let sel_key = primary_selected_scalar_key(keys, ch, cur, &graph.layer_graph.selected_keys);
    let has_key = sel_key.is_some();
    let orig_frame = sel_key.map_or(cur, |k| k.frame);
    let active_motion_preview = params
        .layer_motion_live_preview
        .filter(|p| p.doc_id == ctx.doc_id && p.layer_id == ctx.layer_id.0 && p.frame == cur as usize);
    let active_puppet_preview = params
        .puppet_live_preview
        .filter(|p| p.doc_id == ctx.doc_id && p.layer_id == ctx.layer_id.0 && p.frame == cur as usize);
    let effective_motion = active_motion_preview.map(|p| &p.motion).or(ctx.motion);
    let effective_puppet = active_puppet_preview.map(|p| &p.puppet).or(ctx.puppet);
    let base_val = if orig_frame == cur {
        let (def, min, max) = ch.bounds();
        match ch {
            LayerGraphChannel::Motion(mch) if active_motion_preview.is_some() => {
                let fb = if mch == AnimChannelId::DepthZ { ctx.z_depth } else { def };
                effective_motion
                    .and_then(|m| m.track(mch))
                    .map_or(fb, |tr| tr.eval_at(orig_frame as usize, fb, min, max))
            }
            LayerGraphChannel::Puppet { pin_id, ch: pch } if active_puppet_preview.is_some() => effective_puppet
                .and_then(|p| p.pin(pin_id))
                .map_or(def, |pin| pch.track(pin).eval_at(orig_frame as usize, def, min, max)),
            _ => sel_key.map_or_else(|| ctx.eval_at_frame(ch, orig_frame as usize), |k| k.value),
        }
    } else if let Some(k) = sel_key {
        k.value
    } else {
        ctx.eval_at_frame(ch, orig_frame as usize)
    };
    let esc_pressed = ui.input(|i| i.key_pressed(egui::Key::Escape));

    paint_layer_frame_field(ui, t, ctx, tl, orig_frame, has_key, esc_pressed, graph, res);
    paint_layer_value_field(
        ui,
        ctx,
        params,
        keys,
        effective_motion,
        effective_puppet,
        cur,
        orig_frame,
        has_key,
        base_val,
        graph.default_tangent,
        esc_pressed,
        res,
    );
}

fn paint_layer_tangent_buttons(
    ui: &mut egui::Ui,
    ctx: &ActiveLayerContext<'_>,
    cur: u32,
    graph: &mut CameraGraphState,
    res: &mut CameraMenuResult,
) {
    ui.add_enabled_ui(!ctx.locked, |ui| {
        for (preset, lbl, tip) in [
            (LayerTangentPreset::Auto, "Auto", "Live Auto tangent (smooth, flat peaks/valleys, zero overshoot)"),
            (LayerTangentPreset::Flat, "Flat", "Flat horizontal tangent"),
            (LayerTangentPreset::Linear, "Linear", "Linear interpolation"),
            (LayerTangentPreset::Stepped, "Stepped", "Stepped / Hold interpolation"),
            (LayerTangentPreset::Spline, "Spline", "Smooth ease-in-out spline"),
        ] {
            if ui.small_button(lbl).on_hover_text(tip).clicked() {
                apply_layer_tangent_preset(ctx, cur, graph, preset, res);
            }
        }
        ui.menu_button(RichText::new("Ease").small(), |ui| {
            for (lbl, cp1, cp2) in QUICK_EASE_PRESETS {
                if ui.button(lbl).clicked() {
                    apply_layer_interp_to_targets(ctx, cur, graph, CameraInterp::Bezier { cp1, cp2 }, res);
                    ui.close();
                }
            }
        });
    });
    ui.separator();
    ui.toggle_value(&mut graph.weighted_tangents, RichText::new("Weighted").small())
        .on_hover_text("Weighted tangents allow free handle length; off keeps 0.33/0.67 weight");
    ui.toggle_value(&mut graph.unified_tangents, RichText::new("Unified").small())
        .on_hover_text("Unified tangents mirror slope across opposite handles of a key");
    let keys = ctx.track(ctx.channel).map_or(&[][..], |tr| tr.keys.as_slice());
    let sel_is_bd = primary_selected_scalar_key(keys, ctx.channel, cur, &graph.layer_graph.selected_keys).is_some_and(|k| k.breakdown);
    let bd_btn = egui::Button::new(RichText::new("Breakdown").small().color(if sel_is_bd { Color32::BLACK } else { BREAKDOWN_GREEN }))
        .fill(if sel_is_bd { BREAKDOWN_GREEN } else { Color32::TRANSPARENT })
        .stroke(Stroke::new(1.0, BREAKDOWN_GREEN.gamma_multiply(0.7)));
    if ui
        .add_enabled(!ctx.locked && !keys.is_empty(), bd_btn)
        .on_hover_text("Toggle Maya Breakdown keyframe (slides proportionally with neighbors)")
        .clicked()
    {
        toggle_layer_breakdown(ctx, cur, graph, !sel_is_bd, res);
    }
}

pub(crate) fn paint_layer_toolbar_primary_row(
    ui: &mut egui::Ui,
    t: &Tokens,
    params: &CameraGraphParams<'_>,
    graph: &mut CameraGraphState,
    res: &mut CameraMenuResult,
) {
    let cur = params.tl.current.min(params.tl.duration.max(1) - 1) as u32;
    let has_sel = !graph.layer_graph.selected_keys.is_empty();
    let Some(ctx) = active_layer_context(params.doc, graph) else {
        ui.weak("Key a layer transform, adjustment, or FX channel to edit curves.");
        return;
    };
    paint_layer_frame_value_fields(ui, t, &ctx, params, graph, res);
    ui.separator();
    if ui.small_button("Fit All").on_hover_text("Fit all layer keys (F when none selected)").clicked() {
        graph.pending_fit = Some(GraphFitRequest::All);
    }
    if ui
        .add_enabled(has_sel, egui::Button::new(RichText::new("Fit Sel").small()))
        .on_hover_text("Fit selected layer keys (F)")
        .clicked()
    {
        graph.pending_fit = Some(GraphFitRequest::Selected);
    }
    ui.toggle_value(&mut graph.auto_fit_on_select, RichText::new("Auto-Fit").small())
        .on_hover_text("Auto-fit vertical view when isolating or switching channels");
    ui.separator();
    paint_layer_tangent_buttons(ui, &ctx, cur, graph, res);
}

pub(crate) fn paint_layer_toolbar_secondary_row(
    ui: &mut egui::Ui,
    t: &Tokens,
    params: &CameraGraphParams<'_>,
    graph: &mut CameraGraphState,
    res: &mut CameraMenuResult,
) {
    let cur = params.tl.current.min(params.tl.duration.max(1) - 1) as u32;
    if let Some(ctx) = active_layer_context(params.doc, graph) {
        let track = ctx.track(ctx.channel);
        let prev_f = track.and_then(|tr| tr.prev_key_frame(cur));
        let next_f = track.and_then(|tr| tr.next_key_frame(cur));
        if ui
            .add_enabled(prev_f.is_some(), egui::Button::new(RichText::new("< Key").small()))
            .on_hover_text("Previous keyframe on active channel")
            .clicked()
            && let Some(pf) = prev_f
        {
            res.stop = true;
            res.actions.push(("timeline.setFrame", json!({ "frame": pf })));
        }
        if ui
            .add_enabled(next_f.is_some(), egui::Button::new(RichText::new("Key >").small()))
            .on_hover_text("Next keyframe on active channel")
            .clicked()
            && let Some(nf) = next_f
        {
            res.stop = true;
            res.actions.push(("timeline.setFrame", json!({ "frame": nf })));
        }
        if ui
            .add_enabled(!ctx.locked, egui::Button::new(RichText::new("Key Now").small()))
            .on_hover_text("Set keyframe on active channel at current frame")
            .clicked()
        {
            let val = ctx.eval_at_frame(ctx.channel, cur as usize);
            let is_new = track.is_none_or(|tr| tr.key_at(cur).is_none());
            res.stop = true;
            match ctx.channel {
                LayerGraphChannel::Motion(mch) => {
                    res.set_layer_motion_preview = Some(None);
                    let mut obj = serde_json::Map::new();
                    obj.insert("layer".into(), json!(ctx.layer_id.0));
                    obj.insert("frame".into(), json!(cur));
                    obj.insert("channel".into(), json!(mch.id()));
                    obj.insert("value".into(), json!(val));
                    if is_new {
                        obj.insert("interp".into(), motion_interp_json_val(graph.default_tangent));
                    }
                    res.actions.push(("animation.motion.setKey", Value::Object(obj)));
                }
                LayerGraphChannel::Puppet { pin_id, ch: pch } => {
                    res.set_puppet_live_preview = Some(None);
                    let mut obj = serde_json::Map::new();
                    obj.insert("layer".into(), json!(ctx.layer_id.0));
                    obj.insert("frame".into(), json!(cur));
                    obj.insert("pinId".into(), json!(pin_id.0));
                    obj.insert(pch.id().to_owned(), json!(val));
                    if is_new {
                        obj.insert("interp".into(), motion_interp_json_val(graph.default_tangent));
                    }
                    res.actions.push(("animation.puppet.setKey", Value::Object(obj)));
                }
            }
        }
        if ui
            .add_enabled(!ctx.locked, egui::Button::new(RichText::new("Ins Key").small()))
            .on_hover_text("Insert Key at Playhead preserving curve shape (I or Alt+Click on curve)")
            .clicked()
        {
            emit_layer_insert_key_at(params.doc, cur, graph, res);
        }
        let can_del = !ctx.locked && !graph.layer_graph.selected_keys.is_empty();
        let del_resp = ui
            .add_enabled_ui(can_del, |ui| crate::icons::button(ui, "trash", 20.0, false, "Delete selected keys (Del / Backspace)"))
            .inner;
        if can_del && del_resp.clicked() {
            emit_layer_batch_delete_from_doc(params.doc, graph, res);
        }
        paint_default_tangent_combo(ui, t, graph);
        let mut ak = params.layer_auto_key;
        if ui
            .checkbox(&mut ak, RichText::new("Auto-Key").small())
            .on_hover_text("Automatically create/update Layer Motion keyframes when editing")
            .clicked()
        {
            res.set_layer_auto_key = Some(ak);
        }
        ui.separator();
    }
}

// ---------- Plot rendering & interaction ----------

fn unique_drag_frames(items: &[(LayerGraphChannel, u32)]) -> Vec<u32> {
    let set: BTreeSet<u32> = items.iter().map(|&(_, f)| f).collect();
    set.into_iter().collect()
}

fn build_preview_scalar_keys(
    base_keys: &[ScalarKey],
    layer_id: LayerId,
    ch: LayerGraphChannel,
    drag: Option<&LayerGraphKeyDrag>,
    retime: Option<(&RetimePreviewCtx<'_>, &BTreeSet<(LayerGraphChannel, u32)>)>,
    len: usize,
) -> Vec<ScalarKey> {
    let mut out = base_keys.to_vec();
    let max_f = (len.max(1) - 1) as u32;
    if let Some(kd) = drag.filter(|d| d.layer_id == layer_id && (d.frame_delta != 0 || d.value_delta.abs() > 1e-5)) {
        if !kd.items.iter().any(|&(ich, _)| ich == ch) {
            return out;
        }
        let all_frames = unique_drag_frames(&kd.items);
        let clamped_delta = crate::panels::timeline_motion_row::clamp_motion_drag_delta(&all_frames, kd.frame_delta, max_f);
        for k in &mut out {
            if !kd.items.contains(&(ch, k.frame)) {
                continue;
            }
            k.frame = (i64::from(k.frame) + i64::from(clamped_delta)).clamp(0, i64::from(max_f)) as u32;
            if kd.channel == ch {
                k.value = clamp_channel_val(ch, k.value + kd.value_delta);
            }
        }
        out.sort_by_key(|k| k.frame);
        return out;
    }
    if let Some((rctx, selected)) = retime
        && !rctx.locked
    {
        let (_, lo, hi) = ch.bounds();
        for k in &mut out {
            if selected.contains(&(ch, k.frame)) {
                k.frame = compute_retime_frame(k.frame, rctx.drag, rctx.content_x0, rctx.p, max_f);
                if rctx.drag.single_channel {
                    k.value = compute_retime_val(k.value, rctx.drag, rctx.scale, lo, hi);
                }
            }
        }
        out.sort_by_key(|k| k.frame);
    }
    out
}

fn channel_points_from_scalar(keys: &[ScalarKey]) -> Vec<ChannelPoint> {
    keys.iter()
        .map(|k| ChannelPoint {
            frame: k.frame,
            val: k.value,
            interp: k.interp,
            breakdown: k.breakdown,
        })
        .collect()
}

fn layer_channel_scale(
    layer_id: LayerId,
    ch: LayerGraphChannel,
    pts: &[ChannelPoint],
    graph: &CameraGraphState,
    rect: Rect,
) -> ChannelScale {
    if let Some(kd) = &graph.layer_graph.key_drag
        && kd.channel == ch
    {
        return ChannelScale { min_v: kd.locked_scale.0, max_v: kd.locked_scale.1, rect };
    }
    if let Some(rb) = &graph.retime_box_drag
        && rb.single_channel
        && let Some((min_v, max_v)) = rb.locked_scale
        && graph.layer_graph.selected_keys.iter().any(|&(c, _)| c == ch)
    {
        return ChannelScale { min_v, max_v, rect };
    }
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    let has_sel_for_ch = graph.layer_graph.selected_keys.iter().any(|&(c, _)| c == ch);
    let use_sel = graph.y_frame_selected && has_sel_for_ch;
    for pt in pts {
        if use_sel && !graph.layer_graph.selected_keys.contains(&(ch, pt.frame)) {
            continue;
        }
        lo = lo.min(pt.val);
        hi = hi.max(pt.val);
    }
    if !lo.is_finite() || !hi.is_finite() {
        for pt in pts {
            lo = lo.min(pt.val);
            hi = hi.max(pt.val);
        }
    }
    if lo.is_finite() && hi.is_finite() && !graph.y_frame_selected {
        extend_extrema_with_bezier_handles(pts, false, &mut lo, &mut hi);
    }
    let (base_lo, base_hi) = if !lo.is_finite() || !hi.is_finite() {
        let half = ch.default_half_span();
        let center = ch.bounds().0;
        (center - half, center + half)
    } else if (hi - lo) < 1e-3 {
        let half = ch.default_half_span();
        (lo - half, hi + half)
    } else {
        let pad = (hi - lo) * 0.18;
        (lo - pad, hi + pad)
    };
    let view_key = CameraGraphState::layer_y_view_key(layer_id.0, ch);
    let (yz_raw, yp) = graph.y_view_for(&view_key);
    let yz = yz_raw.clamp(0.1, 20.0);
    let mid = 0.5 * (base_lo + base_hi) + yp * (base_hi - base_lo);
    let half_scaled = 0.5 * (base_hi - base_lo) / yz;
    ChannelScale { min_v: mid - half_scaled, max_v: mid + half_scaled, rect }
}

fn effective_layer_point_interp(
    layer_id: LayerId,
    pt: ChannelPoint,
    ch: LayerGraphChannel,
    drag: Option<LayerBezierHandleDrag>,
) -> CameraInterp {
    if let Some(d) = drag
        && d.layer_id == layer_id
        && d.channel == ch
    {
        if d.key_frame == pt.frame {
            return CameraInterp::Bezier { cp1: d.cp1, cp2: d.cp2 }.sanitized();
        }
        if d.paired_key_frame == Some(pt.frame) {
            return CameraInterp::Bezier { cp1: d.paired_cp1, cp2: d.paired_cp2 }.sanitized();
        }
    }
    pt.interp
}

fn is_layer_key_selected(kf: u32, ch: LayerGraphChannel, cctx: &LayerCurvePaintCtx<'_>) -> bool {
    let max_f = (cctx.len.max(1) - 1) as u32;
    if let Some(rb) = cctx.retime_drag.filter(|_| !cctx.locked) {
        return cctx
            .lg
            .selected_keys
            .iter()
            .any(|&(c, orig)| c == ch && compute_retime_frame(orig, rb, cctx.content_x0, cctx.p, max_f) == kf);
    }
    if let Some(kd) = cctx.lg.key_drag.as_ref().filter(|d| d.layer_id == cctx.layer_id && d.frame_delta != 0) {
        let all_frames = unique_drag_frames(&kd.items);
        let clamped_delta = crate::panels::timeline_motion_row::clamp_motion_drag_delta(&all_frames, kd.frame_delta, max_f);
        if kd.items.iter().any(|&(ich, orig)| {
            ich == ch && (i64::from(orig) + i64::from(clamped_delta)).clamp(0, i64::from(max_f)) as u32 == kf
        }) {
            return true;
        }
    }
    cctx.lg.selected_keys.contains(&(ch, kf))
}

#[allow(clippy::too_many_arguments)]
fn paint_layer_grid_and_axes(
    painter: &egui::Painter,
    t: &Tokens,
    plot_rect: Rect,
    scale: ChannelScale,
    ch: LayerGraphChannel,
    content_x0: f32,
    p: f32,
    fps: f32,
    len: usize,
    cur: usize,
) {
    painter.rect_filled(plot_rect, CornerRadius::ZERO, t.chrome);
    let grid_stroke = Stroke::new(1.0, t.card_border.gamma_multiply(0.55));
    let unit = ch.unit();
    let step_val = (scale.max_v - scale.min_v).abs() * 0.25;
    for step in 0..=4 {
        let frac = step as f32 / 4.0;
        let y = plot_rect.top() + GRAPH_PAD_Y + frac * (plot_rect.height() - 2.0 * GRAPH_PAD_Y).max(1.0);
        painter.line_segment([pos2(plot_rect.left(), y), pos2(plot_rect.right(), y)], grid_stroke);
        let val = scale.val_of(y);
        let txt = format_graph_axis_val(val, step_val, unit);
        painter.text(pos2(plot_rect.left() + 4.0, y - 2.0), Align2::LEFT_BOTTOM, txt, FontId::monospace(9.0), t.text_dim);
    }
    timeline_ruler::paint_adaptive_grid(painter, t, plot_rect, content_x0, p, fps, 0..=len.saturating_sub(1));
    let ph_x = content_x0 + (cur as f32 + 0.5) * p;
    if (plot_rect.left()..=plot_rect.right()).contains(&ph_x) {
        painter.line_segment([pos2(ph_x, plot_rect.top()), pos2(ph_x, plot_rect.bottom())], Stroke::new(1.6, PLAYHEAD_YELLOW));
    }
}

struct LayerCurvePaintCtx<'a> {
    t: &'a Tokens,
    layer_id: LayerId,
    locked: bool,
    motion: Option<&'a LayerMotion>,
    puppet: Option<&'a LayerPuppet>,
    content_x0: f32,
    p: f32,
    first_vis: usize,
    last_vis: usize,
    len: usize,
    lg: &'a LayerGraphState,
    retime_drag: Option<&'a RetimeBoxDrag>,
}

impl<'a> LayerCurvePaintCtx<'a> {
    fn track(&self, ch: LayerGraphChannel) -> Option<&'a ScalarTrack> {
        match ch {
            LayerGraphChannel::Motion(mch) => self.motion.and_then(|m| m.track(mch)),
            LayerGraphChannel::Puppet { pin_id, ch: pch } => self.puppet.and_then(|p| p.pin(pin_id)).map(|pin| pch.track(pin)),
        }
    }
}

fn paint_layer_channel_curve(
    painter: &egui::Painter,
    pts: &[ChannelPoint],
    ch: LayerGraphChannel,
    scale: ChannelScale,
    cctx: &LayerCurvePaintCtx<'_>,
    active: bool,
    pts_scratch: &mut Vec<Pos2>,
) {
    let base_col = ch.color();
    let col = if active { base_col } else { base_col.gamma_multiply(0.58) };
    let width = if active { 2.0 } else { 1.35 };
    if let Some(tr) = cctx.track(ch) {
        paint_infinity_dashed_preview(
            painter,
            tr,
            scale,
            cctx.content_x0,
            cctx.p,
            cctx.first_vis,
            cctx.last_vis,
            ch.bounds(),
            false,
            col,
        );
    }
    for (seg_idx, win) in pts.windows(2).enumerate() {
        let [a, b] = [win[0], win[1]];
        if (b.frame as usize) < cctx.first_vis || (a.frame as usize) > cctx.last_vis {
            continue;
        }
        let x0 = cctx.content_x0 + (a.frame as f32 + 0.5) * cctx.p;
        let x1 = cctx.content_x0 + (b.frame as f32 + 0.5) * cctx.p;
        let interp = effective_layer_point_interp(cctx.layer_id, a, ch, cctx.lg.bezier_drag);
        if interp == CameraInterp::Hold {
            let ya = scale.y_of(a.val);
            let yb = scale.y_of(b.val);
            painter.line_segment([pos2(x0, ya), pos2(x1, ya)], Stroke::new(width, col));
            painter.line_segment([pos2(x1, ya), pos2(x1, yb)], Stroke::new(1.0, col.gamma_multiply(0.65)));
            continue;
        }
        let eval_interp = if interp == CameraInterp::Auto {
            resolve_segment_bezier_cps(pts, seg_idx, interp, false)
                .map_or(CameraInterp::EaseInOut, |(cp1, cp2)| CameraInterp::Bezier { cp1, cp2 })
        } else {
            interp
        };
        pts_scratch.clear();
        for s in 0..=CURVE_SUBSTEPS {
            let t_norm = s as f64 / CURVE_SUBSTEPS as f64;
            let u = eval_interp.eval_f64(t_norm);
            let val = (f64::from(a.val) + (f64::from(b.val) - f64::from(a.val)) * u) as f32;
            pts_scratch.push(pos2(x0 + (x1 - x0) * (t_norm as f32), scale.y_of(val)));
        }
        painter.add(egui::Shape::line(pts_scratch.clone(), Stroke::new(width, col)));
    }
    for pt in pts {
        let kf = pt.frame as usize;
        if !(cctx.first_vis..=cctx.last_vis).contains(&kf) {
            continue;
        }
        let center = pos2(cctx.content_x0 + (kf as f32 + 0.5) * cctx.p, scale.y_of(pt.val));
        let sel = is_layer_key_selected(pt.frame, ch, cctx);
        paint_key_marker(painter, cctx.t, center, sel, active, pt.breakdown, col);
    }
}

fn collect_layer_bezier_handles(
    pts: &[ChannelPoint],
    ctx: &ActiveLayerContext<'_>,
    scale: ChannelScale,
    content_x0: f32,
    p: f32,
    cur: usize,
    lg: &LayerGraphState,
) -> Vec<BezierHandleVisual> {
    let layer_id = ctx.layer_id;
    let ch = ctx.channel;
    let mut out = Vec::new();
    let has_sel = lg.selected_keys.iter().any(|&(c, _)| c == ch);
    for (seg_idx, win) in pts.windows(2).enumerate() {
        let [a, b] = [win[0], win[1]];
        let show = if has_sel {
            lg.selected_keys.contains(&(ch, a.frame)) || lg.selected_keys.contains(&(ch, b.frame))
        } else {
            (a.frame as usize..=b.frame as usize).contains(&cur)
        };
        let dragged = lg
            .bezier_drag
            .is_some_and(|d| d.layer_id == layer_id && d.channel == ch && (d.key_frame == a.frame || d.paired_key_frame == Some(a.frame)));
        if !show && !dragged {
            continue;
        }
        let interp = effective_layer_point_interp(layer_id, a, ch, lg.bezier_drag);
        let Some((cp1, cp2)) = resolve_segment_bezier_cps(pts, seg_idx, interp, false) else { continue };
        let x0 = content_x0 + (a.frame as f32 + 0.5) * p;
        let x1 = content_x0 + (b.frame as f32 + 0.5) * p;
        let y0 = scale.y_of(a.val);
        let y1 = scale.y_of(b.val);
        let p0 = pos2(x0, y0);
        let p1 = pos2(x1, y1);
        let (h1, h2) = if (y1 - y0).abs() < 2.0 {
            (pos2(x0 + (x1 - x0) * cp1[0], y0), pos2(x0 + (x1 - x0) * cp2[0], y0))
        } else {
            (
                pos2(x0 + (x1 - x0) * cp1[0], y0 + (y1 - y0) * cp1[1]),
                pos2(x0 + (x1 - x0) * cp2[0], y0 + (y1 - y0) * cp2[1]),
            )
        };
        out.push(BezierHandleVisual { seg_idx, key_frame: a.frame, cp1, cp2, p0, p1, h1, h2 });
    }
    out
}

fn build_layer_bezier_drag(
    layer_id: LayerId,
    pts: &[ChannelPoint],
    ch: LayerGraphChannel,
    hv: &BezierHandleVisual,
    handle_idx: u8,
) -> LayerBezierHandleDrag {
    let paired = if handle_idx == 1 && hv.seg_idx > 0 {
        pts.get(hv.seg_idx - 1).and_then(|prev| {
            resolve_segment_bezier_cps(pts, hv.seg_idx - 1, prev.interp, false)
                .map(|(cp1, cp2)| (prev.frame, cp1, cp2))
        })
    } else if handle_idx == 2 && hv.seg_idx + 2 < pts.len() {
        pts.get(hv.seg_idx + 1).and_then(|next_k| {
            resolve_segment_bezier_cps(pts, hv.seg_idx + 1, next_k.interp, false)
                .map(|(cp1, cp2)| (next_k.frame, cp1, cp2))
        })
    } else {
        None
    };
    LayerBezierHandleDrag {
        layer_id,
        key_frame: hv.key_frame,
        channel: ch,
        handle_idx,
        cp1: hv.cp1,
        cp2: hv.cp2,
        paired_key_frame: paired.map(|p| p.0),
        paired_cp1: paired.map_or([0.33, 0.33], |p| p.1),
        paired_cp2: paired.map_or([0.67, 0.67], |p| p.2),
    }
}

fn paired_layer_segment_endpoints(
    pf: u32,
    handles: &[BezierHandleVisual],
    pts: &[ChannelPoint],
    scale: ChannelScale,
    content_x0: f32,
    p: f32,
) -> Option<(Pos2, Pos2)> {
    if let Some(phv) = handles.iter().find(|h| h.key_frame == pf) {
        return Some((phv.p0, phv.p1));
    }
    let idx = pts.iter().position(|k| k.frame == pf)?;
    let a = pts.get(idx)?;
    let b = pts.get(idx + 1)?;
    let x0 = content_x0 + (a.frame as f32 + 0.5) * p;
    let x1 = content_x0 + (b.frame as f32 + 0.5) * p;
    let y0 = scale.y_of(a.val);
    let y1 = scale.y_of(b.val);
    Some((pos2(x0, y0), pos2(x1, y1)))
}

fn update_layer_bezier_drag(
    pos: Pos2,
    handles: &[BezierHandleVisual],
    pts: &[ChannelPoint],
    scale: ChannelScale,
    content_x0: f32,
    p: f32,
    graph: &mut CameraGraphState,
) {
    let Some(mut bd) = graph.layer_graph.bezier_drag else { return };
    let Some(hv) = handles.iter().find(|h| h.key_frame == bd.key_frame) else { return };
    let dx = (hv.p1.x - hv.p0.x).max(1.0);
    let is_flat = (hv.p1.y - hv.p0.y).abs() < 2.0;
    let mut nx = ((pos.x - hv.p0.x) / dx).clamp(0.0, 1.0);
    if !graph.weighted_tangents {
        nx = if bd.handle_idx == 1 { 0.33 } else { 0.67 };
    }
    if is_flat {
        if bd.handle_idx == 1 {
            bd.cp1[0] = nx;
        } else {
            bd.cp2[0] = nx;
        }
        graph.layer_graph.bezier_drag = Some(bd);
        return;
    }
    let dy = hv.p1.y - hv.p0.y;
    let ny = ((pos.y - hv.p0.y) / dy).clamp(-MAX_BEZIER_Y, MAX_BEZIER_Y);
    if bd.handle_idx == 1 {
        bd.cp1 = [nx, ny];
    } else {
        bd.cp2 = [nx, ny];
    }
    if graph.unified_tangents
        && let Some(pf) = bd.paired_key_frame
        && let Some((pp0, pp1)) = paired_layer_segment_endpoints(pf, handles, pts, scale, content_x0, p)
        && (pp1.y - pp0.y).abs() >= 2.0
    {
        let p_dx = (pp1.x - pp0.x).max(1.0);
        let p_dy = pp1.y - pp0.y;
        if bd.handle_idx == 1 {
            let hx = hv.p0.x + dx * bd.cp1[0];
            let hy = hv.p0.y + dy * bd.cp1[1];
            let vx = (hx - hv.p0.x).max(1.0);
            let slope = (hy - hv.p0.y) / vx;
            let opp_y = hv.p0.y - slope * ((1.0 - bd.paired_cp2[0]) * p_dx);
            bd.paired_cp2[1] = ((opp_y - pp0.y) / p_dy).clamp(-MAX_BEZIER_Y, MAX_BEZIER_Y);
        } else {
            let hx = hv.p0.x + dx * bd.cp2[0];
            let hy = hv.p0.y + dy * bd.cp2[1];
            let vx = (hv.p1.x - hx).max(1.0);
            let slope = (hv.p1.y - hy) / vx;
            let opp_y = hv.p1.y + slope * (bd.paired_cp1[0] * p_dx);
            bd.paired_cp1[1] = ((opp_y - pp0.y) / p_dy).clamp(-MAX_BEZIER_Y, MAX_BEZIER_Y);
        }
    }
    graph.layer_graph.bezier_drag = Some(bd);
}

fn find_hit_layer_key(
    pos: Pos2,
    ctx: &ActiveLayerContext<'_>,
    scales: &BTreeMap<LayerGraphChannel, ChannelScale>,
    content_x0: f32,
    p: f32,
    lg: &LayerGraphState,
) -> Option<(u32, LayerGraphChannel)> {
    let ordered = std::iter::once(ctx.channel).chain(lg.visible_channels.iter().copied().filter(|&c| c != ctx.channel));
    for ch in ordered {
        if !lg.visible_channels.contains(&ch) {
            continue;
        }
        let Some(&scale) = scales.get(&ch) else { continue };
        let Some(track) = ctx.track(ch) else { continue };
        if let Some(k) = track.keys.iter().find(|k| {
            let pt = pos2(content_x0 + (k.frame as f32 + 0.5) * p, scale.y_of(k.value));
            pos.distance(pt) <= KEY_HIT_PX
        }) {
            return Some((k.frame, ch));
        }
    }
    None
}

struct LayerPlotInteractCtx<'a> {
    plot_rect: Rect,
    ctx: &'a ActiveLayerContext<'a>,
    content_x0: f32,
    p: f32,
    len: usize,
    cur: usize,
    scales: &'a BTreeMap<LayerGraphChannel, ChannelScale>,
    handles: &'a [BezierHandleVisual],
    active_pts: &'a [ChannelPoint],
    sel_box: Option<(Rect, bool, f32, f32, f32, f32)>,
}

fn layer_selection_screen_box(
    ctx: &ActiveLayerContext<'_>,
    scales: &BTreeMap<LayerGraphChannel, ChannelScale>,
    content_x0: f32,
    p: f32,
    lg: &LayerGraphState,
) -> Option<(Rect, bool, f32, f32, f32, f32)> {
    if lg.selected_keys.len() < 2 {
        return None;
    }
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut min_f = f32::INFINITY;
    let mut max_f = f32::NEG_INFINITY;
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    let mut chs = BTreeSet::new();
    for &(ch, f) in &lg.selected_keys {
        let Some(&sc) = scales.get(&ch) else { continue };
        let Some(k) = ctx.track(ch).and_then(|tr| tr.key_at(f)) else { continue };
        let x = content_x0 + (f as f32 + 0.5) * p;
        let y = sc.y_of(k.value);
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
        min_f = min_f.min(f as f32);
        max_f = max_f.max(f as f32);
        min_v = min_v.min(k.value);
        max_v = max_v.max(k.value);
        chs.insert(ch);
    }
    if !min_x.is_finite() {
        return None;
    }
    let r = Rect::from_min_max(pos2(min_x - 6.0, min_y - 6.0), pos2(max_x + 6.0, max_y + 6.0));
    Some((r, chs.len() == 1, min_f, max_f, min_v, max_v))
}

fn commit_layer_retime_box(
    drag: RetimeBoxDrag,
    ictx: &LayerPlotInteractCtx<'_>,
    lg: &mut LayerGraphState,
    res: &mut CameraMenuResult,
) {
    if ictx.ctx.locked {
        return;
    }
    let max_f = ictx.len.saturating_sub(1) as u32;
    let mut motion_by_ch: BTreeMap<AnimChannelId, Vec<Value>> = BTreeMap::new();
    let mut puppet_edits: Vec<Value> = Vec::new();
    let mut new_sel = BTreeSet::new();
    for &(ch, f) in &lg.selected_keys {
        let Some(k) = ictx.ctx.track(ch).and_then(|tr| tr.key_at(f)) else { continue };
        let nf = compute_retime_frame(f, &drag, ictx.content_x0, ictx.p, max_f);
        let (_, lo, hi) = ch.bounds();
        let nv = if drag.single_channel
            && let Some(&sc) = ictx.scales.get(&ch)
        {
            compute_retime_val(k.value, &drag, sc, lo, hi)
        } else {
            k.value
        };
        new_sel.insert((ch, nf));
        match ch {
            LayerGraphChannel::Motion(mch) => {
                motion_by_ch.entry(mch).or_default().push(json!({ "origFrame": f, "newFrame": nf, "value": nv }));
            }
            LayerGraphChannel::Puppet { pin_id, ch: pch } => {
                puppet_edits.push(json!({ "pinId": pin_id.0, "channel": pch.id(), "oldFrame": f, "newFrame": nf, "value": nv }));
            }
        }
    }
    if motion_by_ch.is_empty() && puppet_edits.is_empty() {
        return;
    }
    res.stop = true;
    lg.selected_keys = new_sel;
    lg.key_anchor = lg.selected_keys.iter().next_back().copied();
    if !motion_by_ch.is_empty() {
        res.set_layer_motion_preview = Some(None);
        let items: Vec<Value> = motion_by_ch.into_iter().map(|(c, edits)| json!({ "channel": c.id(), "edits": edits })).collect();
        res.actions.push((
            "animation.motion.batchEditKeys",
            json!({ "layer": ictx.ctx.layer_id.0, "items": items, "slideBreakdowns": true }),
        ));
    }
    if !puppet_edits.is_empty() {
        res.set_puppet_live_preview = Some(None);
        res.actions.push((
            "animation.puppet.editKeys",
            json!({ "layer": ictx.ctx.layer_id.0, "edits": puppet_edits }),
        ));
    }
}

fn handle_layer_drag_start(
    ui: &egui::Ui,
    pos: Pos2,
    ictx: &LayerPlotInteractCtx<'_>,
    graph: &mut CameraGraphState,
) {
    if !ictx.ctx.locked {
        for hv in ictx.handles {
            if pos.distance(hv.h1) <= HANDLE_HIT_PX {
                graph.layer_graph.bezier_drag = Some(build_layer_bezier_drag(
                    ictx.ctx.layer_id,
                    ictx.active_pts,
                    ictx.ctx.channel,
                    hv,
                    1,
                ));
                graph.layer_graph.box_select = None;
                return;
            }
            if pos.distance(hv.h2) <= HANDLE_HIT_PX {
                graph.layer_graph.bezier_drag = Some(build_layer_bezier_drag(
                    ictx.ctx.layer_id,
                    ictx.active_pts,
                    ictx.ctx.channel,
                    hv,
                    2,
                ));
                graph.layer_graph.box_select = None;
                return;
            }
        }
        if let Some((kf, ch)) = find_hit_layer_key(pos, ictx.ctx, ictx.scales, ictx.content_x0, ictx.p, &graph.layer_graph) {
            graph.layer_graph.active_channel = Some(ch);
            let ctrl = ui.input(|i| i.modifiers.ctrl || i.modifiers.command);
            if !graph.layer_graph.selected_keys.contains(&(ch, kf)) {
                if !ctrl {
                    graph.layer_graph.selected_keys.clear();
                }
                graph.layer_graph.selected_keys.insert((ch, kf));
                graph.layer_graph.key_anchor = Some((ch, kf));
            }
            let items: Vec<(LayerGraphChannel, u32)> = graph
                .layer_graph
                .selected_keys
                .iter()
                .copied()
                .filter(|&(c, f)| ictx.ctx.track(c).is_some_and(|t| t.key_at(f).is_some()))
                .collect();
            let items = if items.is_empty() { vec![(ch, kf)] } else { items };
            let start_val = ictx.ctx.track(ch).and_then(|t| t.key_at(kf)).map_or(0.0, |k| k.value);
            let ch_scale = ictx.scales.get(&ch).copied().unwrap_or(ChannelScale {
                min_v: -1.0,
                max_v: 1.0,
                rect: ictx.plot_rect,
            });
            graph.layer_graph.key_drag = Some(LayerGraphKeyDrag {
                layer_id: ictx.ctx.layer_id,
                channel: ch,
                grab_frame: kf,
                items,
                start_pos: pos,
                start_val,
                locked_scale: (ch_scale.min_v, ch_scale.max_v),
                frame_delta: 0,
                value_delta: 0.0,
                axis_lock: KeyDragAxisLock::Free,
                moved: false,
            });
            graph.layer_graph.box_select = None;
            return;
        }
        if let Some((sr, single, min_f, max_f, min_v, max_v)) = ictx.sel_box
            && let Some(edge) = hit_test_retime_box_edge(pos, sr, single)
        {
            let locked_scale = single.then(|| {
                let target_ch = graph
                    .layer_graph
                    .selected_keys
                    .iter()
                    .next()
                    .map_or(ictx.ctx.channel, |&(c, _)| c);
                let sc = ictx.scales.get(&target_ch).copied().unwrap_or(ChannelScale {
                    min_v: -1.0,
                    max_v: 1.0,
                    rect: ictx.plot_rect,
                });
                (sc.min_v, sc.max_v)
            });
            graph.retime_box_drag = Some(RetimeBoxDrag {
                edge,
                start_pos: pos,
                orig_rect: sr,
                orig_min_f: min_f,
                orig_max_f: max_f,
                orig_min_v: min_v,
                orig_max_v: max_v,
                current_pos: pos,
                single_channel: single,
                locked_scale,
            });
            graph.layer_graph.box_select = None;
            return;
        }
    }
    let ph_x = ictx.content_x0 + (ictx.cur as f32 + 0.5) * ictx.p;
    if (pos.x - ph_x).abs() <= PLAYHEAD_HIT_PX {
        graph.playhead_drag = true;
        graph.layer_graph.box_select = None;
        return;
    }
    graph.layer_graph.box_select = Some((pos, pos));
}

fn emit_multi_channel_drag_previews(
    ctx: &ActiveLayerContext<'_>,
    frame: usize,
    kd: &LayerGraphKeyDrag,
    len: usize,
    res: &mut CameraMenuResult,
) {
    let channels: BTreeSet<LayerGraphChannel> = kd.items.iter().map(|&(c, _)| c).collect();
    let has_motion = channels.iter().any(|c| matches!(c, LayerGraphChannel::Motion(_)));
    let has_puppet = channels.iter().any(|c| matches!(c, LayerGraphChannel::Puppet { .. }));
    if has_motion && let Some(base) = ctx.motion {
        let mut motion = base.clone();
        for &ch in &channels {
            if let LayerGraphChannel::Motion(mch) = ch
                && let Some(base_tr) = base.track(mch)
            {
                let preview_keys = build_preview_scalar_keys(&base_tr.keys, kd.layer_id, ch, Some(kd), None, len);
                let (def, min, max) = mch.bounds();
                let track = motion.tracks.entry(mch).or_default();
                track.keys = preview_keys;
                track.normalize(def, min, max);
            }
        }
        motion.sanitize();
        res.set_layer_motion_preview = Some(Some(LayerMotionLivePreview {
            doc_id: ctx.doc_id,
            layer_id: kd.layer_id.0,
            frame,
            motion,
            dragging: true,
        }));
    }
    if has_puppet && let Some(base) = ctx.puppet {
        let mut puppet = base.clone();
        for &ch in &channels {
            if let LayerGraphChannel::Puppet { pin_id, ch: pch } = ch
                && let Some(base_pin) = base.pin(pin_id)
                && let Some(mut_pin) = puppet.pin_mut(pin_id)
            {
                let preview_keys = build_preview_scalar_keys(&pch.track(base_pin).keys, kd.layer_id, ch, Some(kd), None, len);
                let (def, min, max) = pch.bounds();
                let tr = pch.track_mut(mut_pin);
                tr.keys = preview_keys;
                tr.normalize(def, min, max);
            }
        }
        puppet.sanitize();
        res.set_puppet_live_preview = Some(Some(PuppetLivePreview {
            doc_id: ctx.doc_id,
            layer_id: kd.layer_id.0,
            frame,
            puppet,
            dragging: true,
        }));
    }
}

fn update_layer_key_drag(
    ui: &egui::Ui,
    pos: Pos2,
    ictx: &LayerPlotInteractCtx<'_>,
    graph: &mut CameraGraphState,
    res: &mut CameraMenuResult,
) {
    let Some(mut kd) = graph.layer_graph.key_drag.take() else { return };
    let delta = pos - kd.start_pos;
    if ui.input(|i| i.modifiers.shift) {
        if kd.axis_lock == KeyDragAxisLock::Free && delta.length() > 4.0 {
            kd.axis_lock = if delta.x.abs() >= delta.y.abs() { KeyDragAxisLock::Horizontal } else { KeyDragAxisLock::Vertical };
        }
    } else {
        kd.axis_lock = KeyDragAxisLock::Free;
    }
    let max_f = (ictx.len.max(1) - 1) as u32;
    let all_frames = unique_drag_frames(&kd.items);
    kd.frame_delta = if kd.axis_lock == KeyDragAxisLock::Vertical {
        0
    } else {
        let raw_delta = (delta.x / ictx.p).round() as i32;
        crate::panels::timeline_motion_row::clamp_motion_drag_delta(&all_frames, raw_delta, max_f)
    };
    let scale = ChannelScale { min_v: kd.locked_scale.0, max_v: kd.locked_scale.1, rect: ictx.plot_rect };
    let plot_h = (scale.rect.height() - 2.0 * GRAPH_PAD_Y).max(1.0);
    kd.value_delta = if kd.axis_lock == KeyDragAxisLock::Horizontal {
        0.0
    } else {
        -(delta.y / plot_h) * scale.span()
    };
    if kd.frame_delta != 0 || kd.value_delta.abs() > 1e-4 {
        kd.moved = true;
    }
    let target_frame = (i64::from(kd.grab_frame) + i64::from(kd.frame_delta)).clamp(0, i64::from(max_f)) as usize;
    let show_v = clamp_channel_val(kd.channel, kd.start_val + kd.value_delta);
    let dec = kd.channel.decimals();
    let unit = kd.channel.unit();
    let badge = format!("F{} | {}: {show_v:.dec$}{unit}", target_frame + 1, kd.channel.display_label(ictx.ctx.puppet));
    ui.painter().text(
        pos2(pos.x + 12.0, pos.y - 12.0),
        Align2::LEFT_BOTTOM,
        badge,
        FontId::monospace(10.0),
        PLAYHEAD_YELLOW,
    );

    if !kd.items.is_empty() {
        emit_multi_channel_drag_previews(ictx.ctx, ictx.cur, &kd, ictx.len, res);
    }
    graph.layer_graph.key_drag = Some(kd);
}

fn commit_layer_key_drag(
    kd: LayerGraphKeyDrag,
    ctx: &ActiveLayerContext<'_>,
    len: usize,
    lg: &mut LayerGraphState,
    res: &mut CameraMenuResult,
) {
    res.set_layer_motion_preview = Some(None);
    res.set_puppet_live_preview = Some(None);
    if !kd.moved || ctx.locked || kd.items.is_empty() {
        return;
    }
    let max_f = (len.max(1) - 1) as u32;
    let all_frames = unique_drag_frames(&kd.items);
    let clamped_delta = crate::panels::timeline_motion_row::clamp_motion_drag_delta(&all_frames, kd.frame_delta, max_f);
    if clamped_delta == 0 && kd.value_delta.abs() <= 1e-5 {
        return;
    }
    let mut motion_by_ch: BTreeMap<AnimChannelId, Vec<Value>> = BTreeMap::new();
    let mut puppet_edits: Vec<Value> = Vec::new();
    let mut new_sel = BTreeSet::new();
    for (ich, orig_f) in kd.items {
        let Some(src) = ctx.track(ich).and_then(|tr| tr.key_at(orig_f)) else { continue };
        let nf = (i64::from(orig_f) + i64::from(clamped_delta)).clamp(0, i64::from(max_f)) as u32;
        let val_opt = (ich == kd.channel && kd.value_delta.abs() > 1e-5).then(|| clamp_channel_val(ich, src.value + kd.value_delta));
        match ich {
            LayerGraphChannel::Motion(mch) => {
                let mut obj = serde_json::Map::new();
                obj.insert("origFrame".into(), json!(orig_f));
                obj.insert("newFrame".into(), json!(nf));
                if let Some(nv) = val_opt {
                    obj.insert("value".into(), json!(nv));
                }
                motion_by_ch.entry(mch).or_default().push(Value::Object(obj));
            }
            LayerGraphChannel::Puppet { pin_id, ch: pch } => {
                let mut obj = serde_json::Map::new();
                obj.insert("pinId".into(), json!(pin_id.0));
                obj.insert("channel".into(), json!(pch.id()));
                obj.insert("oldFrame".into(), json!(orig_f));
                obj.insert("newFrame".into(), json!(nf));
                obj.insert("value".into(), json!(val_opt.unwrap_or(src.value)));
                puppet_edits.push(Value::Object(obj));
            }
        }
        new_sel.insert((ich, nf));
    }
    if motion_by_ch.is_empty() && puppet_edits.is_empty() {
        return;
    }
    res.stop = true;
    if motion_by_ch.len() == 1 {
        if let Some((mch, edits)) = motion_by_ch.into_iter().next() {
            res.actions.push((
                "animation.motion.editKeys",
                json!({
                    "layer": kd.layer_id.0,
                    "channel": mch.id(),
                    "edits": edits,
                    "slideBreakdowns": true,
                }),
            ));
        }
    } else if !motion_by_ch.is_empty() {
        let items: Vec<Value> = motion_by_ch
            .into_iter()
            .map(|(mch, edits)| json!({ "channel": mch.id(), "edits": edits }))
            .collect();
        res.actions.push((
            "animation.motion.batchEditKeys",
            json!({
                "layer": kd.layer_id.0,
                "items": items,
                "slideBreakdowns": true,
            }),
        ));
    }
    if !puppet_edits.is_empty() {
        res.actions.push((
            "animation.puppet.editKeys",
            json!({ "layer": kd.layer_id.0, "edits": puppet_edits }),
        ));
    }
    lg.selected_keys = new_sel;
    lg.key_anchor = lg.selected_keys.iter().next_back().copied();
}

fn apply_layer_box_select(
    ui: &egui::Ui,
    box_rect: Rect,
    ictx: &LayerPlotInteractCtx<'_>,
    lg: &mut LayerGraphState,
) {
    let mut hit_keys = BTreeSet::new();
    for &ch in &lg.visible_channels {
        if let (Some(&scale), Some(track)) = (ictx.scales.get(&ch), ictx.ctx.track(ch)) {
            for k in &track.keys {
                let pt = pos2(ictx.content_x0 + (k.frame as f32 + 0.5) * ictx.p, scale.y_of(k.value));
                if box_rect.contains(pt) {
                    hit_keys.insert((ch, k.frame));
                }
            }
        }
    }
    let (ctrl, shift) = ui.input(|i| (i.modifiers.ctrl || i.modifiers.command, i.modifiers.shift));
    if shift {
        lg.selected_keys.extend(hit_keys);
    } else if ctrl {
        for item in hit_keys {
            if !lg.selected_keys.remove(&item) {
                lg.selected_keys.insert(item);
            }
        }
    } else {
        lg.selected_keys = hit_keys;
    }
    lg.key_anchor = lg.selected_keys.iter().next_back().copied();
}

fn handle_layer_drag_stop(
    ui: &egui::Ui,
    ictx: &LayerPlotInteractCtx<'_>,
    graph: &mut CameraGraphState,
    res: &mut CameraMenuResult,
) {
    if let Some(rb) = graph.retime_box_drag.take() {
        commit_layer_retime_box(rb, ictx, &mut graph.layer_graph, res);
    } else if let Some(kd) = graph.layer_graph.key_drag.take() {
        commit_layer_key_drag(kd, ictx.ctx, ictx.len, &mut graph.layer_graph, res);
    } else if let Some(bd) = graph.layer_graph.bezier_drag.take() {
        res.set_layer_motion_preview = Some(None);
        res.set_puppet_live_preview = Some(None);
        if ictx.ctx.locked {
            return;
        }
        res.stop = true;
        match bd.channel {
            LayerGraphChannel::Motion(mch) => {
                let mut edits = vec![json!({
                    "origFrame": bd.key_frame,
                    "newFrame": bd.key_frame,
                    "interp": motion_interp_json_val(CameraInterp::Bezier { cp1: bd.cp1, cp2: bd.cp2 }),
                })];
                if graph.unified_tangents
                    && let Some(pf) = bd.paired_key_frame
                {
                    edits.push(json!({
                        "origFrame": pf,
                        "newFrame": pf,
                        "interp": motion_interp_json_val(CameraInterp::Bezier { cp1: bd.paired_cp1, cp2: bd.paired_cp2 }),
                    }));
                }
                res.actions.push((
                    "animation.motion.editKeys",
                    json!({ "layer": bd.layer_id.0, "channel": mch.id(), "edits": edits }),
                ));
            }
            LayerGraphChannel::Puppet { pin_id, ch: pch } => {
                let mut edits = vec![json!({
                    "pinId": pin_id.0,
                    "channel": pch.id(),
                    "oldFrame": bd.key_frame,
                    "newFrame": bd.key_frame,
                    "interp": motion_interp_json_val(CameraInterp::Bezier { cp1: bd.cp1, cp2: bd.cp2 }),
                })];
                if graph.unified_tangents
                    && let Some(pf) = bd.paired_key_frame
                {
                    edits.push(json!({
                        "pinId": pin_id.0,
                        "channel": pch.id(),
                        "oldFrame": pf,
                        "newFrame": pf,
                        "interp": motion_interp_json_val(CameraInterp::Bezier { cp1: bd.paired_cp1, cp2: bd.paired_cp2 }),
                    }));
                }
                res.actions.push((
                    "animation.puppet.editKeys",
                    json!({ "layer": bd.layer_id.0, "edits": edits }),
                ));
            }
        }
    } else if graph.playhead_drag {
        graph.playhead_drag = false;
    } else if let Some((a, b)) = graph.layer_graph.box_select.take() {
        apply_layer_box_select(ui, Rect::from_two_pos(a, b), ictx, &mut graph.layer_graph);
    }
}

fn emit_plot_insert_key(ctx: &ActiveLayerContext<'_>, frame: u32, default_tangent: CameraInterp, res: &mut CameraMenuResult) {
    res.stop = true;
    match ctx.channel {
        LayerGraphChannel::Motion(mch) => {
            res.set_layer_motion_preview = Some(None);
            res.actions.push((
                "animation.motion.insertKey",
                json!({
                    "layer": ctx.layer_id.0,
                    "channel": mch.id(),
                    "frame": frame,
                    "defaultInterp": motion_interp_json_val(default_tangent),
                }),
            ));
        }
        LayerGraphChannel::Puppet { pin_id, ch: pch } => {
            let val = ctx.eval_at_frame(ctx.channel, frame as usize);
            res.set_puppet_live_preview = Some(None);
            res.actions.push((
                "animation.puppet.setKey",
                json!({
                    "layer": ctx.layer_id.0,
                    "pinId": pin_id.0,
                    "frame": frame,
                    pch.id(): val,
                    "interp": motion_interp_json_val(default_tangent),
                }),
            ));
        }
    }
}

fn handle_layer_click(
    ui: &egui::Ui,
    pos: Pos2,
    ictx: &LayerPlotInteractCtx<'_>,
    graph: &mut CameraGraphState,
    res: &mut CameraMenuResult,
) {
    if ui.input(|i| i.modifiers.alt) {
        if !ictx.ctx.locked {
            let f = ((pos.x - ictx.content_x0) / ictx.p.max(1.0) - 0.5)
                .round()
                .clamp(0.0, ictx.len.saturating_sub(1) as f32) as u32;
            emit_plot_insert_key(ictx.ctx, f, graph.default_tangent, res);
        }
        return;
    }
    let lg = &mut graph.layer_graph;
    let (ctrl, shift) = ui.input(|i| (i.modifiers.ctrl || i.modifiers.command, i.modifiers.shift));
    let Some((kf, ch)) = find_hit_layer_key(pos, ictx.ctx, ictx.scales, ictx.content_x0, ictx.p, lg) else {
        if !ctrl {
            lg.selected_keys.clear();
            lg.key_anchor = None;
        }
        return;
    };
    lg.active_channel = Some(ch);
    if shift {
        let anchor = lg.key_anchor.filter(|&(c, _)| c == ch).map_or(kf, |(_, f)| f);
        let (lo, hi) = (anchor.min(kf), anchor.max(kf));
        if !ctrl {
            lg.selected_keys.clear();
        }
        if let Some(track) = ictx.ctx.track(ch) {
            for k in &track.keys {
                if (lo..=hi).contains(&k.frame) {
                    lg.selected_keys.insert((ch, k.frame));
                }
            }
        }
        lg.selected_keys.insert((ch, kf));
    } else if ctrl {
        if !lg.selected_keys.remove(&(ch, kf)) {
            lg.selected_keys.insert((ch, kf));
        }
        lg.key_anchor = Some((ch, kf));
    } else {
        lg.selected_keys.clear();
        lg.selected_keys.insert((ch, kf));
        lg.key_anchor = Some((ch, kf));
    }
}

fn handle_layer_delete_key(
    ui: &egui::Ui,
    resp: &egui::Response,
    ctx: &ActiveLayerContext<'_>,
    graph: &mut CameraGraphState,
    res: &mut CameraMenuResult,
) {
    let text_focus = crate::shortcut_dispatch::Focus::of(ui.ctx()) == crate::shortcut_dispatch::Focus::Text;
    if ctx.locked || text_focus || !(resp.hovered() || resp.has_focus() || graph.has_focus) || graph.layer_graph.selected_keys.is_empty() {
        return;
    }
    if !ui.input(|i| i.key_pressed(egui::Key::Delete) || i.key_pressed(egui::Key::Backspace)) {
        return;
    }
    emit_delete_selected_layer_keys(ctx, &mut graph.layer_graph, res);
}

fn build_preview_bezier_keys(
    base_keys: &[ScalarKey],
    bd: LayerBezierHandleDrag,
    unified_tangents: bool,
) -> Vec<ScalarKey> {
    let mut preview_keys = base_keys.to_vec();
    if let Some(k) = preview_keys.iter_mut().find(|k| k.frame == bd.key_frame) {
        k.interp = CameraInterp::Bezier { cp1: bd.cp1, cp2: bd.cp2 }.sanitized();
    }
    if unified_tangents
        && let Some(pf) = bd.paired_key_frame
        && let Some(k) = preview_keys.iter_mut().find(|k| k.frame == pf)
    {
        k.interp = CameraInterp::Bezier { cp1: bd.paired_cp1, cp2: bd.paired_cp2 }.sanitized();
    }
    preview_keys
}

fn emit_layer_bezier_drag_preview(
    ictx: &LayerPlotInteractCtx<'_>,
    graph: &CameraGraphState,
    res: &mut CameraMenuResult,
) {
    if let Some(bd) = graph.layer_graph.bezier_drag
        && let Some(track) = ictx.ctx.track(bd.channel)
    {
        let preview_keys = build_preview_bezier_keys(&track.keys, bd, graph.unified_tangents);
        emit_single_channel_preview(ictx.ctx, ictx.ctx.motion, ictx.ctx.puppet, ictx.cur, bd.channel, &preview_keys, true, res);
    }
}

fn handle_layer_plot_interaction(
    ui: &mut egui::Ui,
    t: &Tokens,
    ictx: &LayerPlotInteractCtx<'_>,
    scroll: &mut GraphRulerScroll<'_>,
    graph: &mut CameraGraphState,
    res: &mut CameraMenuResult,
) {
    if (graph.layer_graph.has_active_drag() || graph.playhead_drag || graph.retime_box_drag.is_some())
        && ui.ctx().input(|i| i.key_pressed(egui::Key::Escape))
    {
        graph.layer_graph.cancel_drag();
        graph.retime_box_drag = None;
        graph.playhead_drag = false;
        res.set_layer_motion_preview = Some(None);
        res.set_puppet_live_preview = Some(None);
        return;
    }
    let cur_sx = timeline_ruler::clamp_render_scroll_x(*scroll.scroll_x, scroll.max_sx);
    let resp = ui.interact(ictx.plot_rect, egui::Id::unique("tl-layer-graph-plot"), Sense::click_and_drag());
    let ph_x = ictx.content_x0 + (ictx.cur as f32 + 0.5) * ictx.p;
    if graph.playhead_drag
        || (!graph.layer_graph.has_active_drag()
            && graph.retime_box_drag.is_none()
            && resp.hover_pos().is_some_and(|hp| (hp.x - ph_x).abs() <= PLAYHEAD_HIT_PX))
    {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
    }
    let pointer = resp
        .interact_pointer_pos()
        .or_else(|| ui.input(|i| i.pointer.interact_pos().or_else(|| i.pointer.latest_pos())));
    if resp.drag_started_by(egui::PointerButton::Primary)
        && let Some(pos) = ui.input(|i| i.pointer.press_origin()).or(pointer)
    {
        handle_layer_drag_start(ui, pos, ictx, graph);
    }
    if resp.dragged_by(egui::PointerButton::Primary)
        && let Some(pos) = pointer
    {
        if let Some(rb) = &mut graph.retime_box_drag {
            rb.current_pos = pos;
        } else if graph.layer_graph.bezier_drag.is_some() {
            if let Some(&active_scale) = ictx.scales.get(&ictx.ctx.channel) {
                update_layer_bezier_drag(pos, ictx.handles, ictx.active_pts, active_scale, ictx.content_x0, ictx.p, graph);
                emit_layer_bezier_drag_preview(ictx, graph, res);
            }
        } else if graph.layer_graph.key_drag.is_some() {
            update_layer_key_drag(ui, pos, ictx, graph, res);
        } else if graph.playhead_drag {
            let dt = ui.input(|i| i.unstable_dt);
            let (target, edge_sx) = timeline_ruler::scrub_frame_with_edge_scroll(timeline_ruler::ScrubEdgeParams {
                pointer_x: pos.x,
                vis_left: ictx.plot_rect.left(),
                vis_right: ictx.plot_rect.right(),
                scroll_x: cur_sx,
                max_scroll_x: scroll.max_sx,
                pitch: ictx.p,
                duration: ictx.len,
                dt,
            });
            res.stop = true;
            if let Some(new_sx) = edge_sx {
                *scroll.scroll_x = new_sx;
                *scroll.zoom_scroll_changed = true;
                ui.ctx().request_repaint();
            }
            if target != ictx.cur {
                res.scrubbed_frame = Some(target);
                res.scrub_is_drag = true;
                res.actions.push(("timeline.setFrame", json!({ "frame": target })));
            }
        } else if let Some((start, _)) = graph.layer_graph.box_select {
            graph.layer_graph.box_select = Some((start, pos));
        }
    }
    if let Some((a, b)) = graph.layer_graph.box_select {
        let box_rect = Rect::from_two_pos(a, b);
        ui.painter()
            .with_clip_rect(ictx.plot_rect)
            .rect_filled(box_rect, CornerRadius::ZERO, t.accent_soft.gamma_multiply(0.35));
        ui.painter()
            .with_clip_rect(ictx.plot_rect)
            .rect_stroke(box_rect, CornerRadius::ZERO, Stroke::new(1.0, t.accent), StrokeKind::Inside);
    }
    if resp.drag_stopped() {
        handle_layer_drag_stop(ui, ictx, graph, res);
    }
    if resp.clicked()
        && let Some(pos) = pointer
    {
        handle_layer_click(ui, pos, ictx, graph, res);
    }
    let ctx_f_id = egui::Id::unique("lg-plot-ctx-frame");
    if resp.secondary_clicked()
        && let Some(pos) = pointer
    {
        let f = ((pos.x - ictx.content_x0) / ictx.p.max(1.0) - 0.5)
            .round()
            .clamp(0.0, ictx.len.saturating_sub(1) as f32) as u32;
        ui.ctx().data_mut(|d| d.insert_temp(ctx_f_id, f));
    }
    resp.context_menu(|ui| {
        let ctx_f = ui.ctx().data(|d| d.get_temp::<u32>(ctx_f_id)).unwrap_or(ictx.cur as u32);
        if ui.add_enabled(!ictx.ctx.locked, egui::Button::new("Insert Key Here")).clicked() {
            emit_plot_insert_key(ictx.ctx, ctx_f, graph.default_tangent, res);
            ui.close();
        }
        if ui.add_enabled(!ictx.ctx.locked && !graph.layer_graph.selected_keys.is_empty(), egui::Button::new("Delete Selected Key(s)")).clicked() {
            emit_delete_selected_layer_keys(ictx.ctx, &mut graph.layer_graph, res);
            ui.close();
        }
        ui.separator();
        ui.menu_button("Tangent", |ui| {
            for (lbl, preset) in [
                ("Auto", LayerTangentPreset::Auto),
                ("Flat", LayerTangentPreset::Flat),
                ("Linear", LayerTangentPreset::Linear),
                ("Stepped", LayerTangentPreset::Stepped),
                ("Spline", LayerTangentPreset::Spline),
            ] {
                if ui.button(lbl).clicked() {
                    apply_layer_tangent_preset(ictx.ctx, ictx.cur as u32, graph, preset, res);
                    ui.close();
                }
            }
        });
        ui.menu_button("Quick Ease", |ui| {
            for (lbl, cp1, cp2) in QUICK_EASE_PRESETS {
                if ui.button(lbl).clicked() {
                    apply_layer_interp_to_targets(ictx.ctx, ictx.cur as u32, graph, CameraInterp::Bezier { cp1, cp2 }, res);
                    ui.close();
                }
            }
        });
    });
    handle_layer_delete_key(ui, &resp, ictx.ctx, graph, res);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn paint_and_interact_layer_graph_plot(
    ui: &mut egui::Ui,
    t: &Tokens,
    plot_rect: Rect,
    params: &mut CameraGraphParams<'_>,
    content_x0: f32,
    p: f32,
    render_max_sx: f32,
    graph: &mut CameraGraphState,
    res: &mut CameraMenuResult,
) {
    let len = params.tl.duration.max(1);
    let cur = params.tl.current.min(len - 1);
    let first_vis = (((plot_rect.left() - content_x0) / p).floor().max(0.0) as usize).min(len - 1);
    let last_vis = (((plot_rect.right() - content_x0) / p).ceil().max(0.0) as usize).min(len - 1);
    let painter = ui.painter().with_clip_rect(plot_rect);

    let Some(ctx) = active_layer_context(params.doc, graph) else {
        painter.rect_filled(plot_rect, CornerRadius::ZERO, t.chrome);
        timeline_ruler::paint_adaptive_grid(&painter, t, plot_rect, content_x0, p, params.tl.fps, 0..=len.saturating_sub(1));
        return;
    };

    let active_ch = ctx.channel;
    let preview_motion = params
        .layer_motion_live_preview
        .filter(|lp| lp.doc_id == ctx.doc_id && lp.layer_id == ctx.layer_id.0 && graph.layer_graph.key_drag.is_none())
        .map(|lp| &lp.motion);
    let preview_puppet = params
        .puppet_live_preview
        .filter(|lp| lp.doc_id == ctx.doc_id && lp.layer_id == ctx.layer_id.0 && graph.layer_graph.key_drag.is_none())
        .map(|lp| &lp.puppet);

    let mut preview_pts: BTreeMap<LayerGraphChannel, Vec<ChannelPoint>> = BTreeMap::new();
    let mut scales: BTreeMap<LayerGraphChannel, ChannelScale> = BTreeMap::new();
    for &ch in &graph.layer_graph.visible_channels {
        let base_keys = match ch {
            LayerGraphChannel::Motion(mch) => preview_motion
                .and_then(|m| m.track(mch))
                .or_else(|| ctx.track(ch)),
            LayerGraphChannel::Puppet { pin_id, ch: pch } => preview_puppet
                .and_then(|p| p.pin(pin_id))
                .map(|pin| pch.track(pin))
                .or_else(|| ctx.track(ch)),
        }
        .map_or(&[][..], |tr| tr.keys.as_slice());
        let base_pts = channel_points_from_scalar(base_keys);
        let sc = layer_channel_scale(ctx.layer_id, ch, &base_pts, graph, plot_rect);
        let rctx = graph.retime_box_drag.as_ref().map(|drag| RetimePreviewCtx {
            drag,
            scale: sc,
            content_x0,
            p,
            locked: ctx.locked,
        });
        let pkeys = build_preview_scalar_keys(
            base_keys,
            ctx.layer_id,
            ch,
            graph.layer_graph.key_drag.as_ref(),
            rctx.as_ref().map(|r| (r, &graph.layer_graph.selected_keys)),
            len,
        );
        scales.insert(ch, sc);
        preview_pts.insert(ch, channel_points_from_scalar(&pkeys));
    }
    let active_scale = scales
        .get(&active_ch)
        .copied()
        .unwrap_or_else(|| layer_channel_scale(ctx.layer_id, active_ch, &[], graph, plot_rect));

    paint_layer_grid_and_axes(&painter, t, plot_rect, active_scale, active_ch, content_x0, p, params.tl.fps, len, cur);

    let mut pts_scratch = std::mem::take(&mut graph.curve_pts_scratch);
    let curve_ctx = LayerCurvePaintCtx {
        t,
        layer_id: ctx.layer_id,
        locked: ctx.locked,
        motion: preview_motion.or(ctx.motion),
        puppet: preview_puppet.or(ctx.puppet),
        content_x0,
        p,
        first_vis,
        last_vis,
        len,
        lg: &graph.layer_graph,
        retime_drag: graph.retime_box_drag.as_ref(),
    };
    for (&ch, pts) in &preview_pts {
        if ch == active_ch {
            continue;
        }
        if let Some(&sc) = scales.get(&ch) {
            paint_layer_channel_curve(&painter, pts, ch, sc, &curve_ctx, false, &mut pts_scratch);
        }
    }
    let active_pts = preview_pts.get(&active_ch).cloned().unwrap_or_default();
    if graph.layer_graph.visible_channels.contains(&active_ch) {
        paint_layer_channel_curve(&painter, &active_pts, active_ch, active_scale, &curve_ctx, true, &mut pts_scratch);
    }
    graph.curve_pts_scratch = pts_scratch;

    let handles = if graph.layer_graph.visible_channels.contains(&active_ch) {
        collect_layer_bezier_handles(&active_pts, &ctx, active_scale, content_x0, p, cur, &graph.layer_graph)
    } else {
        Vec::new()
    };
    paint_bezier_handles(&painter, t, active_ch.color(), &handles);

    let sel_box = layer_selection_screen_box(&ctx, &scales, content_x0, p, &graph.layer_graph);
    if let Some((sr, single, _, _, _, _)) = sel_box {
        paint_retime_box_overlay(&painter, t, sr, single, graph.retime_box_drag.as_ref());
    }

    let ictx = LayerPlotInteractCtx {
        plot_rect,
        ctx: &ctx,
        content_x0,
        p,
        len,
        cur,
        scales: &scales,
        handles: &handles,
        active_pts: &active_pts,
        sel_box,
    };
    let mut interact_scroll = GraphRulerScroll {
        scroll_x: params.scroll_x,
        max_sx: render_max_sx,
        zoom_scroll_changed: params.zoom_scroll_changed,
    };
    handle_layer_plot_interaction(ui, t, &ictx, &mut interact_scroll, graph, res);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PhotocraftApp;

    #[test]
    fn motion_interp_json_val_matches_engine_bezier_array_schema_and_auto_tangent_zero_overshoot() {
        let bez = CameraInterp::Bezier { cp1: [0.25, 0.1], cp2: [0.75, 0.9] };
        let val = motion_interp_json_val(bez);
        assert_eq!(val, json!({ "bezier": [0.25_f32, 0.1_f32, 0.75_f32, 0.9_f32] }));
        assert_eq!(motion_interp_json_val(CameraInterp::Hold), json!("hold"));
        assert_eq!(motion_interp_json_val(CameraInterp::Linear), json!("linear"));
        assert_eq!(motion_interp_json_val(CameraInterp::EaseInOut), json!("easeInOut"));

        // Verify engine accepts motion_interp_json_val directly in animation.motion.editKeys.
        let mut session = photocraft_engine::Session::new();
        session.execute("file.new", json!({ "width": 64, "height": 64 })).expect("new doc");
        session.execute("timeline.create", json!({ "duration": 24, "fps": 24.0 })).expect("timeline");
        let lid = session.active().expect("doc").active_layer.expect("layer");
        session
            .execute("animation.motion.setKey", json!({ "layer": lid.0, "frame": 0, "channel": "posX", "value": 0.0 }))
            .expect("key F0");
        session
            .execute("animation.motion.setKey", json!({ "layer": lid.0, "frame": 10, "channel": "posX", "value": 100.0 }))
            .expect("key F10");
        session
            .execute(
                "animation.motion.editKeys",
                json!({
                    "layer": lid.0,
                    "channel": "posX",
                    "edits": [{ "origFrame": 0, "newFrame": 0, "interp": val }],
                }),
            )
            .expect("editKeys must accept 4-element bezier array");
        let stored = session
            .active()
            .expect("doc")
            .doc
            .layer(lid)
            .expect("layer")
            .anim_motion
            .as_deref()
            .expect("motion")
            .track(AnimChannelId::PosX)
            .expect("posX track")
            .key_at(0)
            .expect("key 0")
            .interp;
        assert_eq!(stored, bez);

        // Verify compute_auto_tangent_scalar_track has zero overshoot on peaks, valleys, and monotonic ramps.
        let keys = vec![
            ScalarKey { frame: 0, value: 0.0, ..ScalarKey::default() },
            ScalarKey { frame: 10, value: 100.0, ..ScalarKey::default() },
            ScalarKey { frame: 20, value: 0.0, ..ScalarKey::default() },
            ScalarKey { frame: 30, value: 50.0, ..ScalarKey::default() },
            ScalarKey { frame: 40, value: 100.0, ..ScalarKey::default() },
        ];
        for seg_idx in 0..4 {
            let interp = compute_auto_tangent_scalar_track(&keys, seg_idx);
            for s in 0..=20 {
                let u = interp.eval_f64(s as f64 / 20.0);
                assert!((-1e-5..=1.0 + 1e-5).contains(&u), "overshoot at seg {seg_idx}: u={u}");
            }
        }
        assert_eq!(
            compute_auto_tangent_scalar_track(&keys, 0),
            CameraInterp::Bezier { cp1: [0.33, 0.0], cp2: [0.67, 1.0] }
        );
    }

    #[test]
    fn layer_outliner_filters_keyed_layers_isolates_channels_and_works_without_camera() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({ "width": 64, "height": 64 })).expect("new doc");
        app.run("timeline.create", json!({ "duration": 24, "fps": 24.0 })).expect("timeline");
        let unkeyed_lid = app.session.active().expect("doc").active_layer.expect("bg layer");
        app.run("layer.new.layer", json!({ "name": "Hero" })).expect("hero layer");
        let hero_lid = app.session.active().expect("doc").active_layer.expect("hero layer");
        app.run(
            "animation.motion.setKey",
            json!({
                "layer": hero_lid.0,
                "frame": 0,
                "channels": { "posX": 0.0, "posY": 10.0, "fxWaveAmplitude": 5.0 }
            }),
        )
        .expect("key hero");

        let doc = &app.session.active().expect("doc").doc;
        assert!(doc.cameras.is_none());
        let summaries = collect_keyed_motion_layers(doc);
        assert_eq!(summaries.len(), 1);
        assert_eq!(summaries[0].id, hero_lid);
        assert_ne!(summaries[0].id, unkeyed_lid);
        assert_eq!(
            summaries[0].channels,
            vec![
                LayerGraphChannel::Motion(AnimChannelId::PosX),
                LayerGraphChannel::Motion(AnimChannelId::PosY),
                LayerGraphChannel::Motion(AnimChannelId::FxWaveAmplitude),
            ]
        );

        // Auto-switches to GraphTargetMode::Layer when 0 cameras and >=1 keyed layer exist.
        let mut graph = CameraGraphState::default();
        assert_eq!(graph.target_mode, GraphTargetMode::Camera);
        sanitize_layer_graph_state(Some(doc), false, &mut graph);
        assert_eq!(graph.target_mode, GraphTargetMode::Layer);
        assert_eq!(graph.layer_graph.active_layer, Some(hero_lid));
        assert_eq!(graph.layer_graph.active_channel, Some(LayerGraphChannel::Motion(AnimChannelId::PosX)));
        assert_eq!(graph.layer_graph.visible_channels.len(), 3);

        // Plain click isolates PosY.
        let chs = &summaries[0].channels;
        let m_x = LayerGraphChannel::Motion(AnimChannelId::PosX);
        let m_y = LayerGraphChannel::Motion(AnimChannelId::PosY);
        let m_w = LayerGraphChannel::Motion(AnimChannelId::FxWaveAmplitude);
        apply_layer_outliner_channel_click(&mut graph, hero_lid, chs, m_y, false, false);
        assert_eq!(graph.layer_graph.visible_channels.iter().copied().collect::<Vec<_>>(), vec![m_y]);
        assert_eq!(graph.layer_graph.active_channel, Some(m_y));

        // Ctrl+Click toggles FxWaveAmplitude on, then off.
        apply_layer_outliner_channel_click(&mut graph, hero_lid, chs, m_w, true, false);
        assert!(graph.layer_graph.visible_channels.contains(&m_y));
        assert!(graph.layer_graph.visible_channels.contains(&m_w));
        assert_eq!(graph.layer_graph.active_channel, Some(m_w));

        apply_layer_outliner_channel_click(&mut graph, hero_lid, chs, m_w, true, false);
        assert_eq!(graph.layer_graph.visible_channels.iter().copied().collect::<Vec<_>>(), vec![m_y]);
        assert_eq!(graph.layer_graph.active_channel, Some(m_y));

        // Shift+Click range from PosX to FxWaveAmplitude selects all 3.
        apply_layer_outliner_channel_click(&mut graph, hero_lid, chs, m_x, false, false);
        apply_layer_outliner_channel_click(&mut graph, hero_lid, chs, m_w, false, true);
        assert_eq!(graph.layer_graph.visible_channels.len(), 3);

        // Isolate one, then clicking parent layer restores all keyed channels.
        apply_layer_outliner_channel_click(&mut graph, hero_lid, chs, m_x, false, false);
        assert_eq!(graph.layer_graph.visible_channels.len(), 1);
        apply_layer_outliner_layer_click(&mut graph, hero_lid, chs);
        assert_eq!(graph.layer_graph.visible_channels.len(), 3);

        // focus_layer_graph focuses a specific (LayerId, Some(ch)) and queues Camera Studio.
        let ctx = egui::Context::default();
        crate::panels::timeline_ui::focus_layer_graph(&mut app, &ctx, hero_lid, Some(AnimChannelId::FxWaveAmplitude));
        assert_eq!(app.ui.timeline.camera_graph.target_mode, GraphTargetMode::Layer);
        assert_eq!(app.ui.timeline.camera_graph.layer_graph.active_layer, Some(hero_lid));
        assert_eq!(app.ui.timeline.camera_graph.layer_graph.active_channel, Some(m_w));
        assert_eq!(
            app.ui.timeline.camera_graph.layer_graph.visible_channels.iter().copied().collect::<Vec<_>>(),
            vec![m_w]
        );
    }

    #[test]
    fn layer_graph_renders_without_camera_and_edits_commit_atomically() {
        use egui_kittest::kittest::Queryable;

        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({ "width": 64, "height": 64 })).expect("new doc");
        app.run("timeline.create", json!({ "duration": 24, "fps": 24.0 })).expect("timeline");
        app.run("layer.new.layer", json!({ "name": "Hero" })).expect("hero layer");
        let hero_lid = app.session.active().expect("doc").active_layer.expect("hero");
        app.run(
            "animation.motion.setKey",
            json!({ "layer": hero_lid.0, "frame": 0, "channels": { "posX": 0.0, "fxWaveAmplitude": 4.0 } }),
        )
        .expect("key F0");
        app.run(
            "animation.motion.setKey",
            json!({ "layer": hero_lid.0, "frame": 10, "channels": { "posX": 80.0, "fxWaveAmplitude": 18.0 } }),
        )
        .expect("key F10");
        app.ui.timeline.camera_graph.layer_graph.selected_keys.insert((LayerGraphChannel::Motion(AnimChannelId::PosX), 0));

        let mut h = egui_kittest::Harness::builder()
            .with_size(vec2(1080.0, 420.0))
            .build_ui_state(
                |ui, app: &mut PhotocraftApp| {
                    if ui.ctx().fonts(|f| !f.families().contains(&egui::FontFamily::Name("medium".into()))) {
                        return;
                    }
                    crate::panels::timeline_ui::camera_studio_panel_body(app, ui);
                },
                app,
            );
        PhotocraftApp::setup_context(&h.ctx, crate::theme::ThemeKind::ALL[0]);
        h.run_steps(4);

        assert_eq!(h.state().ui.timeline.camera_graph.target_mode, GraphTargetMode::Layer);
        assert!(h.query_by_label("Layer Hero").is_some(), "Hero layer must appear in Outliner");
        assert!(h.query_by_label("Hero - Position X").is_some(), "keyed PosX must appear in Outliner");
        assert!(h.query_by_label("Hero - Wave Amplitude").is_some(), "keyed FxWaveAmplitude must appear in Outliner");
        assert!(h.query_by_label("Hero - Rotation").is_none(), "unkeyed Rotation must be excluded");

        let undo_before = h.state().session.active().expect("doc").history.entries().len();
        h.get_by_label("Flat").click();
        h.run_steps(2);
        let st_after = h.state().session.active().expect("doc");
        assert_eq!(st_after.history.entries().len(), undo_before + 1, "Flat preset must commit in 1 atomic Undo step");
        let interp0 = st_after
            .doc
            .layer(hero_lid)
            .expect("hero")
            .anim_motion
            .as_deref()
            .expect("motion")
            .track(AnimChannelId::PosX)
            .expect("posX")
            .key_at(0)
            .expect("key 0")
            .interp;
        assert_eq!(interp0, CameraInterp::Bezier { cp1: [0.33, 0.0], cp2: [0.67, 1.0] });

        // Esc cancels an active layer_graph.key_drag without mutating keys.
        let keys_before = st_after
            .doc
            .layer(hero_lid)
            .expect("hero")
            .anim_motion
            .as_deref()
            .expect("motion")
            .track(AnimChannelId::PosX)
            .expect("posX")
            .keys
            .clone();
        h.state_mut().ui.timeline.camera_graph.layer_graph.key_drag = Some(LayerGraphKeyDrag {
            layer_id: hero_lid,
            channel: LayerGraphChannel::Motion(AnimChannelId::PosX),
            grab_frame: 0,
            items: vec![(LayerGraphChannel::Motion(AnimChannelId::PosX), 0)],
            start_pos: pos2(200.0, 200.0),
            start_val: 0.0,
            locked_scale: (-10.0, 100.0),
            frame_delta: 4,
            value_delta: 25.0,
            axis_lock: KeyDragAxisLock::Free,
            moved: true,
        });
        h.key_press(egui::Key::Escape);
        h.run_steps(2);
        assert!(h.state().ui.timeline.camera_graph.layer_graph.key_drag.is_none(), "Esc must cancel active layer key_drag");
        let keys_after = h
            .state()
            .session
            .active()
            .expect("doc")
            .doc
            .layer(hero_lid)
            .expect("hero")
            .anim_motion
            .as_deref()
            .expect("motion")
            .track(AnimChannelId::PosX)
            .expect("posX")
            .keys
            .clone();
        assert_eq!(keys_after, keys_before, "cancelled drag must not mutate keys");
    }

    #[test]
    fn multi_key_drag_clamps_rigid_group_and_bezier_drag_emits_live_preview() {
        let lid = LayerId(7);
        let ch = AnimChannelId::PosX;
        let gch = LayerGraphChannel::Motion(ch);
        let keys_0_10 = vec![
            ScalarKey { frame: 0, value: 10.0, interp: CameraInterp::Linear, breakdown: false },
            ScalarKey { frame: 10, value: 100.0, interp: CameraInterp::Linear, breakdown: false },
        ];
        let drag_at_zero = LayerGraphKeyDrag {
            layer_id: lid,
            channel: gch,
            grab_frame: 10,
            items: vec![(gch, 0), (gch, 10)],
            start_pos: pos2(100.0, 100.0),
            start_val: 100.0,
            locked_scale: (0.0, 120.0),
            frame_delta: -5,
            value_delta: 0.0,
            axis_lock: KeyDragAxisLock::Horizontal,
            moved: true,
        };
        // Dragging [0, 10] left by -5 clamps rigidly to delta 0 -> spacing [0, 10] preserved and no key deleted.
        let preview_0_10 = build_preview_scalar_keys(&keys_0_10, lid, gch, Some(&drag_at_zero), None, 24);
        assert_eq!(preview_0_10.iter().map(|k| k.frame).collect::<Vec<_>>(), vec![0, 10]);

        let mut motion_0_10 = LayerMotion::default();
        for &k in &keys_0_10 {
            motion_0_10.set_key(ch, k);
        }
        let ctx_0_10 = ActiveLayerContext {
            doc_id: 1,
            layer_id: lid,
            locked: false,
            z_depth: 0.0,
            motion: Some(&motion_0_10),
            puppet: None,
            channel: gch,
        };
        let mut lg_0_10 = LayerGraphState::default();
        let mut res_0_10 = CameraMenuResult::default();
        commit_layer_key_drag(drag_at_zero, &ctx_0_10, 24, &mut lg_0_10, &mut res_0_10);
        assert!(res_0_10.actions.is_empty(), "clamped 0-delta drag must not emit destructive editKeys");

        // Dragging [5, 10] left by -10 clamps rigidly to delta -5 -> shifts to [0, 5] preserving 5-frame gap.
        let keys_5_10 = vec![
            ScalarKey { frame: 5, value: 10.0, interp: CameraInterp::Linear, breakdown: false },
            ScalarKey { frame: 10, value: 100.0, interp: CameraInterp::Linear, breakdown: false },
        ];
        let drag_5_10 = LayerGraphKeyDrag {
            layer_id: lid,
            channel: gch,
            grab_frame: 10,
            items: vec![(gch, 5), (gch, 10)],
            start_pos: pos2(100.0, 100.0),
            start_val: 100.0,
            locked_scale: (0.0, 120.0),
            frame_delta: -10,
            value_delta: 0.0,
            axis_lock: KeyDragAxisLock::Horizontal,
            moved: true,
        };
        let preview_5_10 = build_preview_scalar_keys(&keys_5_10, lid, gch, Some(&drag_5_10), None, 24);
        assert_eq!(preview_5_10.iter().map(|k| k.frame).collect::<Vec<_>>(), vec![0, 5]);

        let mut motion_5_10 = LayerMotion::default();
        for &k in &keys_5_10 {
            motion_5_10.set_key(ch, k);
        }
        let ctx_5_10 = ActiveLayerContext {
            doc_id: 1,
            layer_id: lid,
            locked: false,
            z_depth: 0.0,
            motion: Some(&motion_5_10),
            puppet: None,
            channel: gch,
        };
        let mut lg_5_10 = LayerGraphState::default();
        let mut res_5_10 = CameraMenuResult::default();
        commit_layer_key_drag(drag_5_10, &ctx_5_10, 24, &mut lg_5_10, &mut res_5_10);
        assert_eq!(res_5_10.actions.len(), 1);
        assert_eq!(res_5_10.actions[0].0, "animation.motion.editKeys");
        assert_eq!(res_5_10.actions[0].1["edits"][0]["origFrame"], 5);
        assert_eq!(res_5_10.actions[0].1["edits"][0]["newFrame"], 0);
        assert_eq!(res_5_10.actions[0].1["edits"][1]["origFrame"], 10);
        assert_eq!(res_5_10.actions[0].1["edits"][1]["newFrame"], 5);

        // Bezier handle drag emits a live LayerMotionLivePreview with dragging: true and updated tangents.
        let mut bez_motion = LayerMotion::default();
        bez_motion.set_key(ch, ScalarKey { frame: 0, value: 0.0, interp: CameraInterp::EaseInOut, breakdown: false });
        bez_motion.set_key(ch, ScalarKey { frame: 10, value: 100.0, interp: CameraInterp::EaseInOut, breakdown: false });
        bez_motion.set_key(ch, ScalarKey { frame: 20, value: 0.0, interp: CameraInterp::Linear, breakdown: false });
        let bez_ctx = ActiveLayerContext {
            doc_id: 9,
            layer_id: lid,
            locked: false,
            z_depth: 0.0,
            motion: Some(&bez_motion),
            puppet: None,
            channel: gch,
        };
        let mut graph = CameraGraphState { unified_tangents: true, ..Default::default() };
        graph.layer_graph.bezier_drag = Some(LayerBezierHandleDrag {
            layer_id: lid,
            key_frame: 10,
            channel: gch,
            handle_idx: 1,
            cp1: [0.33, 0.85],
            cp2: [0.67, 1.0],
            paired_key_frame: Some(0),
            paired_cp1: [0.33, 0.0],
            paired_cp2: [0.67, 0.15],
        });
        let scales = BTreeMap::new();
        let ictx = LayerPlotInteractCtx {
            plot_rect: Rect::from_min_max(pos2(0.0, 0.0), pos2(300.0, 200.0)),
            ctx: &bez_ctx,
            content_x0: 0.0,
            p: 10.0,
            len: 24,
            cur: 15,
            scales: &scales,
            handles: &[],
            active_pts: &[],
            sel_box: None,
        };
        let mut bez_res = CameraMenuResult::default();
        emit_layer_bezier_drag_preview(&ictx, &graph, &mut bez_res);
        let lp = bez_res
            .set_layer_motion_preview
            .expect("bezier drag must emit live preview")
            .expect("live preview must be Some");
        assert!(lp.dragging);
        assert_eq!(lp.doc_id, 9);
        assert_eq!(lp.layer_id, lid.0);
        assert_eq!(lp.frame, 15);
        assert_eq!(
            lp.motion.track(ch).expect("track").key_at(10).expect("F10").interp,
            CameraInterp::Bezier { cp1: [0.33, 0.85], cp2: [0.67, 1.0] }
        );
        assert_eq!(
            lp.motion.track(ch).expect("track").key_at(0).expect("F0").interp,
            CameraInterp::Bezier { cp1: [0.33, 0.0], cp2: [0.67, 0.15] }
        );

        // Verify all 6 FxCel* channels return valid colors, units, decimals, speeds, and default half spans.
        for cel_ch in [
            AnimChannelId::FxCelLightAngle,
            AnimChannelId::FxCelShadowWidth,
            AnimChannelId::FxCelShadowSoftness,
            AnimChannelId::FxCelShadowOpacity,
            AnimChannelId::FxCelRimWidth,
            AnimChannelId::FxCelRimIntensity,
        ] {
            assert_ne!(layer_channel_color(cel_ch), Color32::TRANSPARENT);
            assert!(layer_channel_drag_speed(cel_ch) > 0.0);
            assert!(layer_channel_default_half_span(cel_ch) > 0.0);
            assert!(layer_channel_decimals(cel_ch) <= 2);
            let _unit = layer_channel_unit(cel_ch);
        }
        assert_eq!(layer_channel_unit(AnimChannelId::FxCelLightAngle), "deg");
        assert_eq!(layer_channel_unit(AnimChannelId::FxCelShadowWidth), "px");
        assert_eq!(layer_channel_unit(AnimChannelId::FxCelRimWidth), "px");
    }

    #[test]
    fn line_boil_and_drift_channels_have_valid_graph_metadata() {
        for ch in [
            AnimChannelId::FxLineBoilAmplitude,
            AnimChannelId::FxLineBoilScale,
            AnimChannelId::FxDriftSpeedX,
            AnimChannelId::FxDriftSpeedY,
        ] {
            assert_ne!(layer_channel_color(ch), Color32::TRANSPARENT);
            assert_eq!(layer_channel_decimals(ch), 1);
            assert!(layer_channel_drag_speed(ch) > 0.0);
            assert!(layer_channel_default_half_span(ch) > 0.0);
        }
        assert_eq!(layer_channel_unit(AnimChannelId::FxLineBoilAmplitude), "px");
        assert_eq!(layer_channel_unit(AnimChannelId::FxLineBoilScale), "px");
        assert_eq!(layer_channel_unit(AnimChannelId::FxDriftSpeedX), "px/s");
        assert_eq!(layer_channel_unit(AnimChannelId::FxDriftSpeedY), "px/s");
    }

    #[test]
    fn layer_graph_multi_channel_key_drag_and_retime_box_live_preview() {
        let lid = LayerId(12);
        let mut motion = LayerMotion::default();
        motion.set_key(AnimChannelId::PosX, ScalarKey { frame: 0, value: 10.0, interp: CameraInterp::Linear, breakdown: false });
        motion.set_key(AnimChannelId::PosX, ScalarKey { frame: 10, value: 110.0, interp: CameraInterp::Linear, breakdown: false });
        motion.set_key(AnimChannelId::PosY, ScalarKey { frame: 0, value: -5.0, interp: CameraInterp::Linear, breakdown: false });
        motion.set_key(AnimChannelId::PosY, ScalarKey { frame: 10, value: 45.0, interp: CameraInterp::Linear, breakdown: false });

        let mx = LayerGraphChannel::Motion(AnimChannelId::PosX);
        let my = LayerGraphChannel::Motion(AnimChannelId::PosY);
        let ctx = ActiveLayerContext {
            doc_id: 1,
            layer_id: lid,
            locked: false,
            z_depth: 0.0,
            motion: Some(&motion),
            puppet: None,
            channel: mx,
        };
        let mut lg = LayerGraphState::default();
        lg.selected_keys.insert((mx, 0));
        lg.selected_keys.insert((my, 0));

        let drag = LayerGraphKeyDrag {
            layer_id: lid,
            channel: mx,
            grab_frame: 0,
            items: vec![(mx, 0), (my, 0)],
            start_pos: pos2(100.0, 100.0),
            start_val: 10.0,
            locked_scale: (0.0, 120.0),
            frame_delta: 4,
            value_delta: 0.0,
            axis_lock: KeyDragAxisLock::Horizontal,
            moved: true,
        };

        // Preview shifts both PosX and PosY live before commit.
        let px_prev = build_preview_scalar_keys(&motion.track(AnimChannelId::PosX).unwrap().keys, lid, mx, Some(&drag), None, 24);
        let py_prev = build_preview_scalar_keys(&motion.track(AnimChannelId::PosY).unwrap().keys, lid, my, Some(&drag), None, 24);
        assert_eq!(px_prev.iter().map(|k| k.frame).collect::<Vec<_>>(), [4, 10]);
        assert_eq!(py_prev.iter().map(|k| k.frame).collect::<Vec<_>>(), [4, 10]);

        let mut res = CameraMenuResult::default();
        commit_layer_key_drag(drag, &ctx, 24, &mut lg, &mut res);
        assert_eq!(res.actions.len(), 1);
        assert_eq!(res.actions[0].0, "animation.motion.batchEditKeys");
        let items = res.actions[0].1["items"].as_array().expect("items array");
        assert_eq!(items.len(), 2);
        let ch_names: BTreeSet<&str> = items.iter().filter_map(|it| it["channel"].as_str()).collect();
        assert!(ch_names.contains("posX") && ch_names.contains("posY"));
        for it in items {
            assert_eq!(it["edits"][0]["origFrame"], 0);
            assert_eq!(it["edits"][0]["newFrame"], 4);
        }
        assert!(lg.selected_keys.contains(&(mx, 4)));
        assert!(lg.selected_keys.contains(&(my, 4)));

        // Active RetimeBoxDrag shifts preview key frames live before release.
        let scale = ChannelScale {
            min_v: 0.0,
            max_v: 120.0,
            rect: Rect::from_min_max(pos2(0.0, 0.0), pos2(240.0, 120.0)),
        };
        let p = 10.0_f32;
        let content_x0 = 0.0_f32;
        let retime_drag = RetimeBoxDrag {
            edge: crate::panels::timeline_camera_graph::RetimeBoxEdge::Right,
            start_pos: pos2(105.0, 50.0),
            orig_rect: Rect::from_min_max(pos2(5.0, 10.0), pos2(105.0, 110.0)),
            orig_min_f: 0.0,
            orig_max_f: 10.0,
            orig_min_v: 10.0,
            orig_max_v: 110.0,
            current_pos: pos2(205.0, 50.0), // frame 20
            single_channel: true,
            locked_scale: Some((0.0, 120.0)),
        };
        let rctx = RetimePreviewCtx { drag: &retime_drag, scale, content_x0, p, locked: false };
        let sel: BTreeSet<(LayerGraphChannel, u32)> = [(mx, 0), (mx, 10)].into_iter().collect();
        let retimed = build_preview_scalar_keys(
            &motion.track(AnimChannelId::PosX).unwrap().keys,
            lid,
            mx,
            None,
            Some((&rctx, &sel)),
            24,
        );
        assert_eq!(retimed.iter().map(|k| k.frame).collect::<Vec<_>>(), [0, 20]);
    }

    #[test]
    fn layer_graph_collects_and_edits_keyed_puppet_pin_channels() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({ "width": 64, "height": 64 })).expect("new doc");
        app.run("timeline.create", json!({ "duration": 24, "fps": 24.0 })).expect("timeline");
        app.run("layer.new.layer", json!({ "name": "PuppetArm" })).expect("puppet layer");
        let arm_lid = app.session.active().expect("doc").active_layer.expect("arm layer");
        app.run("animation.puppet.addPin", json!({ "layer": arm_lid.0, "x": 20.0, "y": 20.0, "name": "Hand" })).expect("add pin");
        app.run("animation.puppet.setKey", json!({ "layer": arm_lid.0, "pinId": 1, "frame": 0, "dx": 0.0, "dy": 0.0 })).expect("key F0");
        app.run("animation.puppet.setKey", json!({ "layer": arm_lid.0, "pinId": 1, "frame": 10, "dx": 25.0, "dy": -10.0 })).expect("key F10");

        let p_dx = LayerGraphChannel::Puppet { pin_id: PuppetPinId(1), ch: PuppetGraphPinCh::Dx };
        let p_dy = LayerGraphChannel::Puppet { pin_id: PuppetPinId(1), ch: PuppetGraphPinCh::Dy };

        let doc = &app.session.active().expect("doc").doc;
        let summaries = collect_keyed_motion_layers(doc);
        assert_eq!(summaries.len(), 1, "layer with only Puppet pin keys must appear in collect_keyed_motion_layers");
        assert_eq!(summaries[0].id, arm_lid);
        assert_eq!(summaries[0].channels, vec![p_dx, p_dy]);

        let mut graph = CameraGraphState::default();
        sanitize_layer_graph_state(Some(doc), false, &mut graph);
        assert_eq!(graph.target_mode, GraphTargetMode::Layer);
        assert_eq!(graph.layer_graph.active_layer, Some(arm_lid));
        assert_eq!(graph.layer_graph.active_channel, Some(p_dx));

        // Channel selection isolates Hand dY.
        apply_layer_outliner_channel_click(&mut graph, arm_lid, &summaries[0].channels, p_dy, false, false);
        assert_eq!(graph.layer_graph.active_channel, Some(p_dy));
        assert_eq!(graph.layer_graph.visible_channels.iter().copied().collect::<Vec<_>>(), vec![p_dy]);

        // Tangent preset on selected puppet key dispatches animation.puppet.setInterp.
        graph.layer_graph.selected_keys.insert((p_dy, 0));
        let ctx = active_layer_context(Some(doc), &graph).expect("active layer context for puppet-only layer");
        let mut res_interp = CameraMenuResult::default();
        apply_layer_tangent_preset(&ctx, 0, &graph, LayerTangentPreset::Flat, &mut res_interp);
        assert_eq!(res_interp.actions.len(), 1);
        assert_eq!(res_interp.actions[0].0, "animation.puppet.setInterp");
        assert_eq!(res_interp.actions[0].1["pinId"], 1);
        assert_eq!(res_interp.actions[0].1["channel"], "dy");

        // Key drag commit dispatches animation.puppet.editKeys.
        let drag = LayerGraphKeyDrag {
            layer_id: arm_lid,
            channel: p_dy,
            grab_frame: 10,
            items: vec![(p_dy, 10)],
            start_pos: pos2(100.0, 100.0),
            start_val: -10.0,
            locked_scale: (-50.0, 50.0),
            frame_delta: 2,
            value_delta: 5.0,
            axis_lock: KeyDragAxisLock::Free,
            moved: true,
        };
        let mut res_edit = CameraMenuResult::default();
        commit_layer_key_drag(drag, &ctx, 24, &mut graph.layer_graph, &mut res_edit);
        assert_eq!(res_edit.actions.len(), 1);
        assert_eq!(res_edit.actions[0].0, "animation.puppet.editKeys");
        assert_eq!(res_edit.actions[0].1["edits"][0]["oldFrame"], 10);
        assert_eq!(res_edit.actions[0].1["edits"][0]["newFrame"], 12);

        // Delete selected key dispatches animation.puppet.deleteKey.
        graph.layer_graph.selected_keys.clear();
        graph.layer_graph.selected_keys.insert((p_dy, 10));
        let mut res_del = CameraMenuResult::default();
        emit_layer_batch_delete_from_doc(Some(doc), &mut graph, &mut res_del);
        assert_eq!(res_del.actions.len(), 1);
        assert_eq!(res_del.actions[0].0, "animation.puppet.deleteKey");
        assert_eq!(res_del.actions[0].1["pinId"], 1);
        assert_eq!(res_del.actions[0].1["channel"], "dy");
        assert_eq!(res_del.actions[0].1["frames"], json!([10]));
    }
}
