//! Maya-Style 2D Camera Graph Editor:
//! - Independent top toolbar (Frame/Value DragValues, Fit All/Sel, Maya tangents, Weighted/Unified, Breakdown, Zoom)
//! - Left Maya Multi-Camera Tree Outliner (all cameras, Isolate/Ctrl+Toggle/Shift+Range, Lock)
//! - Adaptive Time Ruler + draggable yellow Playhead (with WASAPI audio scrub support)
//! - Direct keyframe dragging (Live Preview, Shift axis lock, cursor badge, atomic Undo + Breakdown slide)
//! - Advanced Bezier handles (Weighted/Non-Weighted, Unified/Broken) + Ctrl/Alt+Wheel & Middle-Drag pan + Box Select.

use std::collections::{BTreeMap, BTreeSet};

use egui::{Align2, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, Vec2, pos2, vec2};
use photocraft_doc::camera::{
    CameraTransformChannelId, MAX_BEZIER_Y, MAX_CAMERA_OFFSET, MAX_CAMERA_ROTATION, MAX_CAMERA_ZOOM, MAX_DEPTH_Z,
    MIN_CAMERA_ZOOM, compute_auto_bezier_cps,
};
use photocraft_doc::motion::{InfinityMode, ScalarKey, ScalarTrack};
use photocraft_doc::{CameraDepthKey, CameraDepthPose, CameraFxChannelId, CameraInterp, CameraKey, CameraPose, CameraTrack, Document, Timeline};
use photocraft_engine::CameraChannelLocks;
use serde_json::{Value, json};

use crate::panels::timeline_camera::{CameraMenuResult, CameraUiState, interp_key_str, paint_camera_dirty_banner};
use crate::panels::timeline_layer_graph::{self, GraphTargetMode, LayerGraphState};
use crate::panels::timeline_ruler;
use crate::panels::timeline_ui::TimelineSelection;
use crate::theme::Tokens;

pub(super) const CURVE_SUBSTEPS: usize = 20;
pub(super) const GRAPH_PAD_Y: f32 = 12.0;
pub(super) const HANDLE_HIT_PX: f32 = 9.0;
pub(super) const KEY_HIT_PX: f32 = 8.0;
pub(super) const PLAYHEAD_HIT_PX: f32 = 6.0;
pub(super) const RETIME_EDGE_HIT_PX: f32 = 6.0;
const RULER_H: f32 = 22.0;
const OUTLINER_W: f32 = 156.0;
pub(super) const PLAYHEAD_YELLOW: Color32 = Color32::from_rgb(245, 200, 66);
pub(super) const BREAKDOWN_GREEN: Color32 = Color32::from_rgb(92, 224, 146);

pub(super) const QUICK_EASE_PRESETS: [(&str, [f32; 2], [f32; 2]); 6] = [
    ("Smooth", [0.42, 0.0], [0.58, 1.0]),
    ("Snappy", [0.15, 0.85], [0.25, 1.0]),
    ("Slow-In", [0.65, 0.0], [1.0, 1.0]),
    ("Slow-Out", [0.0, 0.0], [0.35, 1.0]),
    ("Overshoot", [0.30, 0.0], [0.50, 1.35]),
    ("Anticipation", [0.50, -0.35], [0.70, 1.0]),
];

pub(super) fn format_graph_axis_val(val: f32, step: f32, unit: &str) -> String {
    let clean = if !val.is_finite() || val.abs() < 1e-6 { 0.0 } else { val };
    let s = step.abs();
    let dec = if s < 0.05 {
        3
    } else if s < 0.5 {
        2
    } else if s < 5.0 {
        1
    } else {
        0
    };
    let formatted = format!("{clean:.dec$}");
    let trimmed = if let Some(rest) = formatted.strip_prefix('-')
        && rest.bytes().all(|b| b == b'0' || b == b'.')
    {
        rest
    } else {
        formatted.as_str()
    };
    format!("{trimmed}{unit}")
}

pub(super) fn paint_dashed_polyline(painter: &egui::Painter, pts: &[Pos2], stroke: Stroke, dash_len: f32, gap_len: f32) {
    if pts.len() < 2 {
        return;
    }
    let period = (dash_len + gap_len).max(1.0);
    let mut dist = 0.0_f32;
    for win in pts.windows(2) {
        let a = win[0];
        let b = win[1];
        let seg_len = a.distance(b);
        if seg_len < 1e-3 {
            continue;
        }
        let dir = (b - a) / seg_len;
        let mut t = 0.0_f32;
        while t < seg_len {
            let phase = (dist + t) % period;
            if phase < dash_len {
                let take = (dash_len - phase).min(seg_len - t);
                painter.line_segment([a + dir * t, a + dir * (t + take)], stroke);
                t += take;
            } else {
                t += (period - phase).min(seg_len - t);
            }
        }
        dist += seg_len;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum GraphChannel {
    X = 0,
    Y = 1,
    Zoom = 2,
    Rotation = 3,
    CamZ = 4,
    FocusZ = 5,
}

impl GraphChannel {
    pub const ALL: [Self; 6] = [Self::X, Self::Y, Self::Zoom, Self::Rotation, Self::CamZ, Self::FocusZ];
    #[cfg(test)]
    pub const DEPTH: [Self; 2] = [Self::CamZ, Self::FocusZ];

    pub fn is_depth(self) -> bool {
        matches!(self, Self::CamZ | Self::FocusZ)
    }

    pub fn is_log_space(self) -> bool {
        self == Self::Zoom
    }

    pub fn to_transform_channel(self) -> CameraTransformChannelId {
        match self {
            Self::X => CameraTransformChannelId::X,
            Self::Y => CameraTransformChannelId::Y,
            Self::Zoom => CameraTransformChannelId::Zoom,
            Self::Rotation => CameraTransformChannelId::Rotation,
            Self::CamZ => CameraTransformChannelId::CamZ,
            Self::FocusZ => CameraTransformChannelId::FocusZ,
        }
    }

    pub fn from_transform_channel(ch: CameraTransformChannelId) -> Self {
        match ch {
            CameraTransformChannelId::X => Self::X,
            CameraTransformChannelId::Y => Self::Y,
            CameraTransformChannelId::Zoom => Self::Zoom,
            CameraTransformChannelId::Rotation => Self::Rotation,
            CameraTransformChannelId::CamZ => Self::CamZ,
            CameraTransformChannelId::FocusZ => Self::FocusZ,
        }
    }

    pub fn channel_id_str(self) -> &'static str {
        self.to_transform_channel().id()
    }

    pub fn bounds(self) -> (f32, f32, f32) {
        self.to_transform_channel().bounds()
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::X => "X",
            Self::Y => "Y",
            Self::Zoom => "Zoom",
            Self::Rotation => "Rot",
            Self::CamZ => "Cam Z",
            Self::FocusZ => "Focus Z",
        }
    }

    pub fn outliner_label(self) -> &'static str {
        match self {
            Self::X => "Translate X",
            Self::Y => "Translate Y",
            Self::Zoom => "Zoom",
            Self::Rotation => "Rotate",
            Self::CamZ => "Camera Z",
            Self::FocusZ => "Focus Z",
        }
    }

    pub fn unit(self) -> &'static str {
        match self {
            Self::X | Self::Y => "px",
            Self::Zoom => "x",
            Self::Rotation => "deg",
            Self::CamZ | Self::FocusZ => "z",
        }
    }

    pub fn color(self) -> Color32 {
        match self {
            Self::X => Color32::from_rgb(235, 92, 92),
            Self::Y => Color32::from_rgb(86, 200, 120),
            Self::Zoom => Color32::from_rgb(88, 166, 255),
            Self::Rotation => Color32::from_rgb(236, 178, 72),
            Self::CamZ => Color32::from_rgb(78, 205, 196),
            Self::FocusZ => Color32::from_rgb(186, 132, 245),
        }
    }

    #[cfg(test)]
    pub fn json_value_field(self) -> &'static str {
        match self {
            Self::X => "x",
            Self::Y => "y",
            Self::Zoom => "zoom",
            Self::Rotation => "rotation",
            Self::CamZ => "camZ",
            Self::FocusZ => "focusZ",
        }
    }

    #[cfg(test)]
    pub fn json_interp_field(self) -> &'static str {
        match self {
            Self::X => "interpX",
            Self::Y => "interpY",
            Self::Zoom => "interpZoom",
            Self::Rotation => "interpRot",
            Self::CamZ => "interpCamZ",
            Self::FocusZ => "interpFocusZ",
        }
    }

    pub fn json_lock_field(self) -> &'static str {
        match self {
            Self::X => "lockX",
            Self::Y => "lockY",
            Self::Zoom => "lockZoom",
            Self::Rotation => "lockRot",
            Self::CamZ => "lockCamZ",
            Self::FocusZ => "lockFocusZ",
        }
    }

    pub fn is_locked(self, locks: CameraChannelLocks) -> bool {
        match self {
            Self::X => locks.x,
            Self::Y => locks.y,
            Self::Zoom => locks.zoom,
            Self::Rotation => locks.rotation,
            Self::CamZ => locks.cam_z,
            Self::FocusZ => locks.focus_z,
        }
    }

    pub fn key_val(self, k: &CameraKey) -> f32 {
        match self {
            Self::X => k.x,
            Self::Y => k.y,
            Self::Zoom => k.zoom,
            Self::Rotation => k.rotation,
            Self::CamZ | Self::FocusZ => 0.0,
        }
    }

    pub fn depth_key_val(self, k: &CameraDepthKey) -> f32 {
        match self {
            Self::CamZ => k.cam_z,
            Self::FocusZ => k.focus_z,
            _ => 0.0,
        }
    }

    pub fn clamp_val(self, v: f32) -> f32 {
        if !v.is_finite() {
            return if self == Self::Zoom { 1.0 } else { 0.0 };
        }
        match self {
            Self::X | Self::Y => v.clamp(-MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET),
            Self::Zoom => v.clamp(MIN_CAMERA_ZOOM, MAX_CAMERA_ZOOM),
            Self::Rotation => v.clamp(-MAX_CAMERA_ROTATION, MAX_CAMERA_ROTATION),
            Self::CamZ | Self::FocusZ => v.clamp(-MAX_DEPTH_Z, MAX_DEPTH_Z),
        }
    }

    pub fn key_interp(self, k: &CameraKey) -> CameraInterp {
        match self {
            Self::X => k.effective_interp_x(),
            Self::Y => k.effective_interp_y(),
            Self::Zoom => k.effective_interp_zoom(),
            Self::Rotation => k.effective_interp_rot(),
            Self::CamZ | Self::FocusZ => CameraInterp::Linear,
        }
    }

    pub fn depth_key_interp(self, k: &CameraDepthKey) -> CameraInterp {
        match self {
            Self::CamZ => k.effective_interp_cam_z(),
            Self::FocusZ => k.effective_interp_focus_z(),
            _ => CameraInterp::Linear,
        }
    }

    pub fn default_half_span(self) -> f32 {
        match self {
            Self::X | Self::Y => 60.0,
            Self::Zoom => 0.5,
            Self::Rotation => 15.0,
            Self::CamZ | Self::FocusZ => 300.0,
        }
    }

    pub fn eval_segment(self, a_val: f32, b_val: f32, u: f64) -> f32 {
        match self {
            Self::Zoom => {
                let za = f64::from(a_val.max(0.05)).ln();
                let zb = f64::from(b_val.max(0.05)).ln();
                (za + (zb - za) * u).exp() as f32
            }
            _ => (f64::from(a_val) + (f64::from(b_val) - f64::from(a_val)) * u) as f32,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GraphFitRequest {
    All,
    Selected,
    Auto,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KeyDragAxisLock {
    Free,
    Horizontal,
    Vertical,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RetimeBoxEdge {
    Left,
    Right,
    Top,
    Bottom,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct RetimeBoxDrag {
    pub edge: RetimeBoxEdge,
    pub start_pos: Pos2,
    pub orig_rect: Rect,
    pub orig_min_f: f32,
    pub orig_max_f: f32,
    pub orig_min_v: f32,
    pub orig_max_v: f32,
    pub current_pos: Pos2,
    pub single_channel: bool,
    pub locked_scale: Option<(f32, f32)>,
}

pub(super) struct RetimePreviewCtx<'a> {
    pub(super) drag: &'a RetimeBoxDrag,
    pub(super) scale: ChannelScale,
    pub(super) content_x0: f32,
    pub(super) p: f32,
    pub(super) locked: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct GraphKeyDrag {
    pub camera_id: u64,
    pub channel: GraphChannel,
    pub grab_frame: u32,
    pub items: Vec<(GraphChannel, u32)>,
    pub start_pos: Pos2,
    pub start_val: f32,
    pub locked_scale: (f32, f32),
    pub frame_delta: i32,
    pub value_delta: f32,
    pub axis_lock: KeyDragAxisLock,
    pub moved: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct BezierHandleDrag {
    pub camera_id: u64,
    pub key_frame: u32,
    pub channel: GraphChannel,
    pub handle_idx: u8,
    pub cp1: [f32; 2],
    pub cp2: [f32; 2],
    pub paired_key_frame: Option<u32>,
    pub paired_cp1: [f32; 2],
    pub paired_cp2: [f32; 2],
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct FxGraphKeyDrag {
    pub cam_id: u64,
    pub channel: CameraFxChannelId,
    pub grab_frame: u32,
    pub items: Vec<(CameraFxChannelId, u32)>,
    pub start_pos: Pos2,
    pub start_val: f32,
    pub locked_scale: (f32, f32),
    pub frame_delta: i32,
    pub value_delta: f32,
    pub axis_lock: KeyDragAxisLock,
    pub moved: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct FxBezierHandleDrag {
    pub cam_id: u64,
    pub key_frame: u32,
    pub channel: CameraFxChannelId,
    pub handle_idx: u8,
    pub cp1: [f32; 2],
    pub cp2: [f32; 2],
    pub paired_key_frame: Option<u32>,
    pub paired_cp1: [f32; 2],
    pub paired_cp2: [f32; 2],
}

#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct CameraFxGraphState {
    pub active_channel: Option<CameraFxChannelId>,
    pub visible_channels: BTreeSet<CameraFxChannelId>,
    pub outliner_anchor: Option<CameraFxChannelId>,
    pub selected_keys: BTreeSet<(CameraFxChannelId, u32)>,
    pub key_anchor: Option<(CameraFxChannelId, u32)>,
    pub key_drag: Option<FxGraphKeyDrag>,
    pub bezier_drag: Option<FxBezierHandleDrag>,
    pub box_select: Option<(Pos2, Pos2)>,
}

impl CameraFxGraphState {
    pub(crate) fn has_active_drag(&self) -> bool {
        self.key_drag.is_some() || self.bezier_drag.is_some() || self.box_select.is_some()
    }

    pub(crate) fn cancel_drag(&mut self) {
        self.key_drag = None;
        self.bezier_drag = None;
        self.box_select = None;
    }

    pub(crate) fn focus(&mut self, ch: CameraFxChannelId) {
        if self.active_channel != Some(ch) {
            self.selected_keys.clear();
            self.key_anchor = None;
            self.cancel_drag();
        }
        self.active_channel = Some(ch);
        self.visible_channels.clear();
        self.visible_channels.insert(ch);
        self.outliner_anchor = Some(ch);
    }

    pub(crate) fn clear_active(&mut self) {
        self.active_channel = None;
        self.cancel_drag();
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct CameraGraphState {
    pub visible: [bool; 6],
    pub active_channel: GraphChannel,
    pub outliner_anchor_channel: Option<GraphChannel>,
    pub collapsed_cameras: BTreeSet<u64>,
    pub default_tangent: CameraInterp,
    pub auto_fit_on_select: bool,
    pub y_views: BTreeMap<String, (f32, f32)>,
    pub selected_cam_keys: BTreeSet<(CameraTransformChannelId, u32)>,
    pub has_focus: bool,
    pub retime_box_drag: Option<RetimeBoxDrag>,
    pub weighted_tangents: bool,
    pub unified_tangents: bool,
    pub y_frame_selected: bool,
    pub y_zoom: f32,
    pub y_pan: f32,
    pub box_select: Option<(Pos2, Pos2)>,
    pub bezier_drag: Option<BezierHandleDrag>,
    pub key_drag: Option<GraphKeyDrag>,
    pub playhead_drag: bool,
    pub pending_fit: Option<GraphFitRequest>,
    pub last_plot_rect: Option<Rect>,
    pub curve_pts_scratch: Vec<Pos2>,
    pub target_mode: GraphTargetMode,
    pub layer_graph: LayerGraphState,
    pub fx_graph: CameraFxGraphState,
}

impl Default for CameraGraphState {
    fn default() -> Self {
        Self {
            visible: [true; 6],
            active_channel: GraphChannel::X,
            outliner_anchor_channel: Some(GraphChannel::X),
            collapsed_cameras: BTreeSet::new(),
            default_tangent: CameraInterp::Auto,
            auto_fit_on_select: true,
            y_views: BTreeMap::new(),
            selected_cam_keys: BTreeSet::new(),
            has_focus: false,
            retime_box_drag: None,
            weighted_tangents: false,
            unified_tangents: true,
            y_frame_selected: false,
            y_zoom: 1.0,
            y_pan: 0.0,
            box_select: None,
            bezier_drag: None,
            key_drag: None,
            playhead_drag: false,
            pending_fit: None,
            last_plot_rect: None,
            curve_pts_scratch: Vec::with_capacity(CURVE_SUBSTEPS + 2),
            target_mode: GraphTargetMode::Camera,
            layer_graph: LayerGraphState::default(),
            fx_graph: CameraFxGraphState::default(),
        }
    }
}

impl CameraGraphState {
    pub(crate) fn cam_y_view_key(cam_id: u64, ch: GraphChannel) -> String {
        format!("cam:{cam_id}:{}", ch.channel_id_str())
    }

    pub(crate) fn fx_y_view_key(cam_id: u64, ch: CameraFxChannelId) -> String {
        format!("fx:{cam_id}:{}", ch.id())
    }

    pub(crate) fn layer_y_view_key(layer_id: u64, ch: timeline_layer_graph::LayerGraphChannel) -> String {
        format!("layer:{layer_id}:{}", ch.y_view_suffix())
    }

    pub(crate) fn y_view_for(&self, key: &str) -> (f32, f32) {
        self.y_views.get(key).copied().unwrap_or((1.0, 0.0))
    }

    pub(crate) fn set_y_view(&mut self, key: String, y_zoom: f32, y_pan: f32) {
        let z = y_zoom.clamp(0.1, 20.0);
        let p = y_pan.clamp(-25.0, 25.0);
        self.y_views.insert(key, (z, p));
        self.y_zoom = z;
        self.y_pan = p;
    }

    pub(crate) fn reset_y_view(&mut self, key: &str) {
        self.y_views.insert(key.to_owned(), (1.0, 0.0));
        self.y_zoom = 1.0;
        self.y_pan = 0.0;
    }

    pub(crate) fn active_y_view_key(&self, cam_id: Option<u64>) -> Option<String> {
        if self.target_mode == GraphTargetMode::Layer {
            let lid = self.layer_graph.active_layer?;
            let ch = self.layer_graph.active_channel?;
            return Some(Self::layer_y_view_key(lid.0, ch));
        }
        let cid = cam_id?;
        if let Some(fx_ch) = self.fx_graph.active_channel {
            return Some(Self::fx_y_view_key(cid, fx_ch));
        }
        Some(Self::cam_y_view_key(cid, self.active_channel))
    }
}

pub(crate) struct CameraGraphParams<'a> {
    pub doc: Option<&'a Document>,
    pub tl: &'a Timeline,
    pub cam: Option<&'a CameraTrack>,
    pub full_rect: Rect,
    pub scroll_x: &'a mut f32,
    pub pitch: &'a mut f32,
    pub max_pitch: f32,
    pub outliner_w_override: Option<f32>,
    pub show_ruler: bool,
    pub show_settings_btn: bool,
    pub settings_open: bool,
    pub settings_id: egui::Id,
    pub auto_key: bool,
    pub free_preview: Option<(u64, usize, CameraPose)>,
    pub depth_free_preview: Option<(u64, usize, CameraDepthPose)>,
    pub locks_by_cam: &'a [(u64, CameraChannelLocks)],
    pub sync_zoom_scroll: &'a mut bool,
    pub zoom_scroll_changed: &'a mut bool,
    pub sync_reenabled: &'a mut bool,
    pub layer_auto_key: bool,
    pub layer_motion_live_preview: Option<&'a crate::panels::layer_motion_panel::LayerMotionLivePreview>,
    pub puppet_live_preview: Option<&'a crate::panels::layer_motion_panel::PuppetLivePreview>,
}

fn camera_rename_pass_id() -> egui::Id {
    egui::Id::unique("pc-tl-camera-rename-pass")
}

pub(crate) fn mark_camera_rename_active(ctx: &egui::Context) {
    let pass = ctx.cumulative_pass_nr();
    ctx.data_mut(|d| d.insert_temp(camera_rename_pass_id(), pass));
}

pub(crate) fn camera_rename_active(ctx: &egui::Context) -> bool {
    let current_pass = ctx.cumulative_pass_nr();
    ctx.data(|d| d.get_temp::<u64>(camera_rename_pass_id()))
        .is_some_and(|pass| pass.saturating_add(1) >= current_pass)
}

fn locks_for_cam(locks_by_cam: &[(u64, CameraChannelLocks)], cam_id: u64) -> CameraChannelLocks {
    locks_by_cam.iter().find(|(id, _)| *id == cam_id).map_or_else(CameraChannelLocks::default, |(_, l)| *l)
}

#[derive(Clone, Copy)]
pub(super) struct ChannelScale {
    pub(super) min_v: f32,
    pub(super) max_v: f32,
    pub(super) rect: Rect,
}

impl ChannelScale {
    pub(super) fn y_of(self, val: f32) -> f32 {
        let span = (self.max_v - self.min_v).max(1e-4);
        let norm = ((val - self.min_v) / span).clamp(-2.0, 3.0);
        let top = self.rect.top() + GRAPH_PAD_Y;
        let bot = self.rect.bottom() - GRAPH_PAD_Y;
        bot - norm * (bot - top).max(1.0)
    }

    pub(super) fn val_of(self, y: f32) -> f32 {
        let top = self.rect.top() + GRAPH_PAD_Y;
        let bot = self.rect.bottom() - GRAPH_PAD_Y;
        let norm = (bot - y) / (bot - top).max(1.0);
        self.min_v + norm * (self.max_v - self.min_v)
    }

    pub(super) fn span(self) -> f32 {
        (self.max_v - self.min_v).max(1e-4)
    }
}

#[derive(Clone, Copy)]
pub(super) struct ChannelPoint {
    pub(super) frame: u32,
    pub(super) val: f32,
    pub(super) interp: CameraInterp,
    pub(super) breakdown: bool,
}

#[cfg(test)]
fn channel_points_from_keys(keys: &[CameraKey], ch: GraphChannel) -> Vec<ChannelPoint> {
    keys.iter()
        .map(|k| ChannelPoint {
            frame: k.frame,
            val: ch.key_val(k),
            interp: ch.key_interp(k),
            breakdown: k.breakdown,
        })
        .collect()
}

#[cfg(test)]
fn channel_points_from_depth_keys(keys: &[CameraDepthKey], ch: GraphChannel) -> Vec<ChannelPoint> {
    keys.iter()
        .map(|k| ChannelPoint {
            frame: k.frame as u32,
            val: ch.depth_key_val(k),
            interp: ch.depth_key_interp(k),
            breakdown: false,
        })
        .collect()
}

fn cam_channel_track(cam: &CameraTrack, ch: GraphChannel) -> Option<ScalarTrack> {
    let tid = ch.to_transform_channel();
    if let Some(tr) = cam.channel_track(tid) {
        return Some(tr.clone());
    }
    if ch.is_depth() {
        if !cam.multiplane.depth_keys.is_empty() {
            let keys = cam
                .multiplane
                .depth_keys
                .iter()
                .map(|k| ScalarKey {
                    frame: k.frame as u32,
                    value: ch.depth_key_val(k),
                    interp: ch.depth_key_interp(k),
                    breakdown: false,
                })
                .collect();
            return Some(ScalarTrack::from_keys(keys));
        }
        return None;
    }
    if !cam.keys.is_empty() {
        let keys = cam
            .keys
            .iter()
            .map(|k| ScalarKey {
                frame: k.frame,
                value: ch.key_val(k),
                interp: ch.key_interp(k),
                breakdown: k.breakdown,
            })
            .collect();
        return Some(ScalarTrack::from_keys(keys));
    }
    None
}

fn channel_points_from_track(tr: Option<&ScalarTrack>) -> Vec<ChannelPoint> {
    let Some(tr) = tr else { return Vec::new() };
    tr.keys
        .iter()
        .map(|k| ChannelPoint {
            frame: k.frame,
            val: k.value,
            interp: k.interp,
            breakdown: k.breakdown,
        })
        .collect()
}

pub(super) fn resolve_segment_bezier_cps(
    pts: &[ChannelPoint],
    seg_idx: usize,
    interp: CameraInterp,
    log_space: bool,
) -> Option<([f32; 2], [f32; 2])> {
    match interp.sanitized() {
        CameraInterp::Hold => None,
        CameraInterp::Linear => Some(([0.33, 0.33], [0.67, 0.67])),
        CameraInterp::EaseIn => Some(([0.42, 0.0], [1.0, 1.0])),
        CameraInterp::EaseOut => Some(([0.0, 0.0], [0.58, 1.0])),
        CameraInterp::EaseInOut => Some(([1.0 / 3.0, 0.0], [2.0 / 3.0, 1.0])),
        CameraInterp::Bezier { cp1, cp2 } => Some((cp1, cp2)),
        CameraInterp::Auto => {
            let a = pts.get(seg_idx)?;
            let b = pts.get(seg_idx + 1)?;
            let map_v = |v: f32| {
                if log_space {
                    f64::from(v.max(MIN_CAMERA_ZOOM)).ln()
                } else {
                    f64::from(v)
                }
            };
            let prev = seg_idx.checked_sub(1).and_then(|i| pts.get(i)).map(|p| (f64::from(p.frame), map_v(p.val)));
            let cur = (f64::from(a.frame), map_v(a.val));
            let next = (f64::from(b.frame), map_v(b.val));
            let next2 = pts.get(seg_idx + 2).map(|n| (f64::from(n.frame), map_v(n.val)));
            Some(compute_auto_bezier_cps(prev, cur, next, next2))
        }
    }
}

pub(super) fn extend_extrema_with_bezier_handles(pts: &[ChannelPoint], log_space: bool, lo: &mut f32, hi: &mut f32) {
    for (seg_idx, win) in pts.windows(2).enumerate() {
        let [a, b] = [win[0], win[1]];
        let Some((cp1, cp2)) = resolve_segment_bezier_cps(pts, seg_idx, a.interp, log_space) else {
            continue;
        };
        for y_norm in [cp1[1], cp2[1]] {
            if !(0.0..=1.0).contains(&y_norm) {
                let v = if log_space {
                    let za = f64::from(a.val.max(MIN_CAMERA_ZOOM)).ln();
                    let zb = f64::from(b.val.max(MIN_CAMERA_ZOOM)).ln();
                    (za + (zb - za) * f64::from(y_norm)).exp() as f32
                } else {
                    a.val + (b.val - a.val) * y_norm
                };
                if v.is_finite() {
                    *lo = lo.min(v);
                    *hi = hi.max(v);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn paint_infinity_dashed_preview(
    painter: &egui::Painter,
    track: &ScalarTrack,
    scale: ChannelScale,
    content_x0: f32,
    p: f32,
    first_vis: usize,
    last_vis: usize,
    bounds: (f32, f32, f32),
    log_space: bool,
    col: Color32,
) {
    if track.keys.len() < 2 {
        return;
    }
    let (Some(first_k), Some(last_k)) = (track.keys.first(), track.keys.last()) else {
        return;
    };
    if first_k.frame == last_k.frame {
        return;
    }
    let (def, min_v, max_v) = bounds;
    let stroke = Stroke::new(1.2, col.gamma_multiply(0.55));
    let sample_val = |frame_f64: f64| {
        if log_space {
            track.eval_log_at_f64(frame_f64, def, min_v, max_v)
        } else {
            track.eval_at_f64(frame_f64, def, min_v, max_v)
        }
    };
    if track.pre_infinity != InfinityMode::Constant && first_vis < first_k.frame as usize {
        let start_f = first_vis as f64;
        let end_f = f64::from(first_k.frame);
        let steps = (((end_f - start_f) * 3.0).ceil() as usize).clamp(8, 240);
        let mut pts = Vec::with_capacity(steps + 1);
        for s in 0..=steps {
            let f = start_f + (end_f - start_f) * (s as f64 / steps as f64);
            let x = content_x0 + (f as f32 + 0.5) * p;
            pts.push(pos2(x, scale.y_of(sample_val(f))));
        }
        paint_dashed_polyline(painter, &pts, stroke, 5.0, 4.0);
    }
    if track.post_infinity != InfinityMode::Constant && last_vis > last_k.frame as usize {
        let start_f = f64::from(last_k.frame);
        let end_f = last_vis as f64;
        let steps = (((end_f - start_f) * 3.0).ceil() as usize).clamp(8, 240);
        let mut pts = Vec::with_capacity(steps + 1);
        for s in 0..=steps {
            let f = start_f + (end_f - start_f) * (s as f64 / steps as f64);
            let x = content_x0 + (f as f32 + 0.5) * p;
            pts.push(pos2(x, scale.y_of(sample_val(f))));
        }
        paint_dashed_polyline(painter, &pts, stroke, 5.0, 4.0);
    }
}

pub(super) fn paint_retime_box_overlay(
    painter: &egui::Painter,
    t: &Tokens,
    sel_rect: Rect,
    single_channel: bool,
    drag: Option<&RetimeBoxDrag>,
) {
    let rect = if let Some(d) = drag {
        let mut r = d.orig_rect;
        match d.edge {
            RetimeBoxEdge::Left => r.min.x = d.current_pos.x.min(r.max.x - 4.0),
            RetimeBoxEdge::Right => r.max.x = d.current_pos.x.max(r.min.x + 4.0),
            RetimeBoxEdge::Top => r.min.y = d.current_pos.y.min(r.max.y - 4.0),
            RetimeBoxEdge::Bottom => r.max.y = d.current_pos.y.max(r.min.y + 4.0),
        }
        r
    } else {
        sel_rect
    };
    let col = if drag.is_some() { PLAYHEAD_YELLOW } else { t.accent.gamma_multiply(0.75) };
    let corners = [rect.left_top(), rect.right_top(), rect.right_bottom(), rect.left_bottom(), rect.left_top()];
    paint_dashed_polyline(painter, &corners, Stroke::new(1.0, col), 4.0, 3.0);
    let cy = rect.center().y;
    for x in [rect.left(), rect.right()] {
        painter.rect_filled(Rect::from_center_size(pos2(x, cy), vec2(4.0, 12.0)), CornerRadius::from(1.0), col);
    }
    if single_channel {
        let cx = rect.center().x;
        for y in [rect.top(), rect.bottom()] {
            painter.rect_filled(Rect::from_center_size(pos2(cx, y), vec2(12.0, 4.0)), CornerRadius::from(1.0), col);
        }
    }
    if let Some(d) = drag {
        let lbl = match d.edge {
            RetimeBoxEdge::Left | RetimeBoxEdge::Right => {
                let ow = d.orig_rect.width().max(1.0);
                let nw = rect.width().max(1.0);
                format!("Retime {:.2}x", nw / ow)
            }
            RetimeBoxEdge::Top | RetimeBoxEdge::Bottom => {
                let oh = d.orig_rect.height().max(1.0);
                let nh = rect.height().max(1.0);
                format!("Scale {:.2}x", nh / oh)
            }
        };
        painter.text(pos2(d.current_pos.x + 10.0, d.current_pos.y - 10.0), Align2::LEFT_BOTTOM, lbl, FontId::monospace(10.0), PLAYHEAD_YELLOW);
    }
}

pub(super) fn hit_test_retime_box_edge(pos: Pos2, sel_rect: Rect, single_channel: bool) -> Option<RetimeBoxEdge> {
    let within_y = pos.y >= sel_rect.top() - RETIME_EDGE_HIT_PX && pos.y <= sel_rect.bottom() + RETIME_EDGE_HIT_PX;
    let within_x = pos.x >= sel_rect.left() - RETIME_EDGE_HIT_PX && pos.x <= sel_rect.right() + RETIME_EDGE_HIT_PX;
    if within_y && (pos.x - sel_rect.left()).abs() <= RETIME_EDGE_HIT_PX {
        return Some(RetimeBoxEdge::Left);
    }
    if within_y && (pos.x - sel_rect.right()).abs() <= RETIME_EDGE_HIT_PX {
        return Some(RetimeBoxEdge::Right);
    }
    if single_channel && within_x && (pos.y - sel_rect.top()).abs() <= RETIME_EDGE_HIT_PX {
        return Some(RetimeBoxEdge::Top);
    }
    if single_channel && within_x && (pos.y - sel_rect.bottom()).abs() <= RETIME_EDGE_HIT_PX {
        return Some(RetimeBoxEdge::Bottom);
    }
    None
}

pub(super) fn compute_retime_frame(orig_f: u32, drag: &RetimeBoxDrag, content_x0: f32, p: f32, max_f: u32) -> u32 {
    let span = (drag.orig_max_f - drag.orig_min_f).max(1.0);
    let cur_f = ((drag.current_pos.x - content_x0) / p.max(1.0) - 0.5).clamp(0.0, max_f as f32);
    let mapped = match drag.edge {
        RetimeBoxEdge::Right => {
            let anchor = drag.orig_min_f;
            let new_span = (cur_f - anchor).max(1.0);
            anchor + ((orig_f as f32 - anchor) / span) * new_span
        }
        RetimeBoxEdge::Left => {
            let anchor = drag.orig_max_f;
            let new_span = (anchor - cur_f).max(1.0);
            anchor - ((anchor - orig_f as f32) / span) * new_span
        }
        RetimeBoxEdge::Top | RetimeBoxEdge::Bottom => orig_f as f32,
    };
    mapped.round().clamp(0.0, max_f as f32) as u32
}

pub(super) fn compute_retime_val(orig_v: f32, drag: &RetimeBoxDrag, scale: ChannelScale, lo: f32, hi: f32) -> f32 {
    let span = (drag.orig_max_v - drag.orig_min_v).max(1e-4);
    let cur_v = scale.val_of(drag.current_pos.y);
    let mapped = match drag.edge {
        RetimeBoxEdge::Top => {
            let anchor = drag.orig_min_v;
            let factor = (cur_v - anchor) / span;
            anchor + (orig_v - anchor) * factor
        }
        RetimeBoxEdge::Bottom => {
            let anchor = drag.orig_max_v;
            let factor = (anchor - cur_v) / span;
            anchor - (anchor - orig_v) * factor
        }
        RetimeBoxEdge::Left | RetimeBoxEdge::Right => orig_v,
    };
    if mapped.is_finite() { mapped.clamp(lo, hi) } else { orig_v }
}

fn channel_scale_points(
    cam_id: u64,
    ch: GraphChannel,
    pts: &[ChannelPoint],
    graph: &CameraGraphState,
    rect: Rect,
) -> ChannelScale {
    let tid = ch.to_transform_channel();
    if let Some(rb) = &graph.retime_box_drag
        && rb.single_channel
        && let Some((min_v, max_v)) = rb.locked_scale
        && graph.selected_cam_keys.iter().any(|&(c, _)| c == tid)
    {
        return ChannelScale { min_v, max_v, rect };
    }
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    let has_sel_for_ch = graph.selected_cam_keys.iter().any(|&(c, _)| c == tid);
    for pt in pts {
        if graph.y_frame_selected && has_sel_for_ch && !graph.selected_cam_keys.contains(&(tid, pt.frame)) {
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
        extend_extrema_with_bezier_handles(pts, ch.is_log_space(), &mut lo, &mut hi);
    }
    let (base_lo, base_hi) = if !lo.is_finite() || !hi.is_finite() {
        let half = ch.default_half_span();
        let center = if ch == GraphChannel::Zoom { 1.0 } else { 0.0 };
        (center - half, center + half)
    } else if (hi - lo) < 1e-3 {
        let half = ch.default_half_span();
        (lo - half, hi + half)
    } else {
        let pad = (hi - lo) * 0.18;
        (lo - pad, hi + pad)
    };
    let view_key = CameraGraphState::cam_y_view_key(cam_id, ch);
    let (yz_raw, yp) = graph.y_view_for(&view_key);
    let yz = yz_raw.clamp(0.1, 20.0);
    let mid = 0.5 * (base_lo + base_hi) + yp * (base_hi - base_lo);
    let half_scaled = 0.5 * (base_hi - base_lo) / yz;
    ChannelScale { min_v: mid - half_scaled, max_v: mid + half_scaled, rect }
}

#[cfg(test)]
fn interp_space_val(ch: GraphChannel, val: f32) -> f64 {
    match ch {
        GraphChannel::Zoom => f64::from(val.max(MIN_CAMERA_ZOOM)).ln(),
        _ => f64::from(val),
    }
}

#[cfg(test)]
pub(super) fn compute_auto_tangent_points(pts: &[ChannelPoint], seg_idx: usize, ch: GraphChannel) -> CameraInterp {
    let (Some(a), Some(b)) = (pts.get(seg_idx), pts.get(seg_idx + 1)) else {
        return CameraInterp::Linear;
    };
    let va = interp_space_val(ch, a.val);
    let vb = interp_space_val(ch, b.val);
    let dv = vb - va;
    if dv.abs() < 1e-6 {
        return CameraInterp::Bezier { cp1: [0.33, 0.0], cp2: [0.67, 1.0] };
    }
    let dt = f64::from(b.frame.saturating_sub(a.frame).max(1));
    let s_seg = dv / dt;

    let slope_a = if seg_idx == 0 {
        0.0
    } else if let Some(p) = pts.get(seg_idx - 1) {
        let s_left = (va - interp_space_val(ch, p.val)) / f64::from(a.frame.saturating_sub(p.frame).max(1));
        if s_left * s_seg <= 0.0 {
            0.0
        } else {
            let cat = (vb - interp_space_val(ch, p.val)) / f64::from(b.frame.saturating_sub(p.frame).max(1));
            let cap = 3.0 * s_left.abs().min(s_seg.abs());
            cat.signum() * cat.abs().min(cap)
        }
    } else {
        0.0
    };

    let slope_b = if let Some(n) = pts.get(seg_idx + 2) {
        let s_right = (interp_space_val(ch, n.val) - vb) / f64::from(n.frame.saturating_sub(b.frame).max(1));
        if s_seg * s_right <= 0.0 {
            0.0
        } else {
            let cat = (interp_space_val(ch, n.val) - va) / f64::from(n.frame.saturating_sub(a.frame).max(1));
            let cap = 3.0 * s_seg.abs().min(s_right.abs());
            cat.signum() * cat.abs().min(cap)
        }
    } else {
        0.0
    };

    let lim = f64::from(MAX_BEZIER_Y);
    let y1 = ((slope_a * dt / 3.0) / dv).clamp(-lim, lim) as f32;
    let y2 = (1.0 - (slope_b * dt / 3.0) / dv).clamp(-lim, lim) as f32;
    CameraInterp::Bezier { cp1: [0.33, y1], cp2: [0.67, y2] }.sanitized()
}

/// Computes Maya-style Auto tangent Bezier control points for segment `seg_idx` (`keys[seg_idx] -> keys[seg_idx + 1]`).
/// Flattens slopes at endpoints, peaks, and valleys and applies Fritsch-Carlson clamping so curves never overshoot.
#[cfg(test)]
pub(crate) fn compute_auto_tangent_bezier(keys: &[CameraKey], seg_idx: usize, ch: GraphChannel) -> CameraInterp {
    let pts = channel_points_from_keys(keys, ch);
    compute_auto_tangent_points(&pts, seg_idx, ch)
}

#[cfg(test)]
fn compute_auto_tangent_depth(keys: &[CameraDepthKey], seg_idx: usize, ch: GraphChannel) -> CameraInterp {
    let pts = channel_points_from_depth_keys(keys, ch);
    compute_auto_tangent_points(&pts, seg_idx, ch)
}

/// Applies Maya Outliner channel selection rules: Click isolates, Ctrl+Click toggles, Shift+Click ranges.
pub(crate) fn apply_outliner_channel_click(graph: &mut CameraGraphState, ch: GraphChannel, ctrl: bool, shift: bool) {
    graph.target_mode = GraphTargetMode::Camera;
    graph.fx_graph.clear_active();
    let idx = ch as usize;
    if shift {
        let anchor = graph.outliner_anchor_channel.unwrap_or(graph.active_channel) as usize;
        let (lo, hi) = (anchor.min(idx), anchor.max(idx));
        if !ctrl {
            graph.visible = [false; 6];
        }
        for i in lo..=hi {
            graph.visible[i] = true;
        }
        graph.active_channel = ch;
    } else if ctrl {
        graph.visible[idx] = !graph.visible[idx];
        if graph.visible[idx] {
            graph.active_channel = ch;
            graph.outliner_anchor_channel = Some(ch);
        } else if graph.active_channel == ch
            && let Some(next_vis) = GraphChannel::ALL.into_iter().find(|c| graph.visible[*c as usize])
        {
            graph.active_channel = next_vis;
        }
    } else {
        graph.visible = [false; 6];
        graph.visible[idx] = true;
        graph.active_channel = ch;
        graph.outliner_anchor_channel = Some(ch);
    }
}

fn reset_cam_channel_y_view_if_autofit(graph: &mut CameraGraphState, cam_id: u64, ch: GraphChannel) {
    if graph.auto_fit_on_select {
        let key = CameraGraphState::cam_y_view_key(cam_id, ch);
        graph.reset_y_view(&key);
        graph.y_frame_selected = false;
    }
}

/// Clicking a parent camera in the Maya Outliner restores all channels visible together.
pub(crate) fn apply_outliner_camera_click(graph: &mut CameraGraphState) {
    graph.target_mode = GraphTargetMode::Camera;
    graph.fx_graph.clear_active();
    graph.visible = [true; 6];
}

pub(crate) fn select_all_visible_graph_keys(
    doc: Option<&Document>,
    cam: Option<&CameraTrack>,
    graph: &mut CameraGraphState,
    selection: &mut TimelineSelection,
) {
    if graph.target_mode == GraphTargetMode::Layer {
        if let Some(doc) = doc
            && let Some(lid) = graph.layer_graph.active_layer
            && let Some(layer) = doc.layer(lid)
        {
            graph.layer_graph.selected_keys.clear();
            for &ch in &graph.layer_graph.visible_channels {
                if let Some(tr) = ch.track_on_layer(layer) {
                    for k in &tr.keys {
                        graph.layer_graph.selected_keys.insert((ch, k.frame));
                    }
                }
            }
            graph.layer_graph.key_anchor = graph.layer_graph.selected_keys.iter().next_back().copied();
        }
        return;
    }
    let Some(c) = cam else { return };
    if graph.fx_graph.active_channel.is_some() {
        graph.fx_graph.selected_keys.clear();
        for &ch in &graph.fx_graph.visible_channels {
            if let Some(tr) = c.fx_track(ch) {
                for k in &tr.keys {
                    graph.fx_graph.selected_keys.insert((ch, k.frame));
                }
            }
        }
        graph.fx_graph.key_anchor = graph.fx_graph.selected_keys.iter().next_back().copied();
        return;
    }
    graph.selected_cam_keys.clear();
    let mut frames = BTreeSet::new();
    for ch in GraphChannel::ALL {
        if !graph.visible[ch as usize] {
            continue;
        }
        if let Some(tr) = cam_channel_track(c, ch) {
            let tid = ch.to_transform_channel();
            for k in &tr.keys {
                graph.selected_cam_keys.insert((tid, k.frame));
                frames.insert(k.frame as usize);
            }
        }
    }
    if frames.is_empty() {
        selection.clear();
    } else {
        selection.set_camera_frames(frames);
    }
}

fn mirror_cam_selection_to_timeline(graph: &CameraGraphState, selection: &mut TimelineSelection) {
    if graph.selected_cam_keys.is_empty() {
        if matches!(selection, TimelineSelection::Camera(_)) {
            selection.clear();
        }
    } else {
        let frames: BTreeSet<usize> = graph.selected_cam_keys.iter().map(|&(_, f)| f as usize).collect();
        selection.set_camera_frames(frames);
    }
}

fn sanitize_cam_selection(cam: Option<&CameraTrack>, graph: &mut CameraGraphState, selection: &TimelineSelection) {
    let Some(c) = cam else {
        graph.selected_cam_keys.clear();
        return;
    };
    graph.selected_cam_keys.retain(|&(tid, f)| {
        let gch = GraphChannel::from_transform_channel(tid);
        cam_channel_track(c, gch).is_some_and(|tr| tr.key_at(f).is_some())
    });
    if graph.selected_cam_keys.is_empty()
        && let Some(tl_frames) = selection.camera_frames()
        && !tl_frames.is_empty()
    {
        for ch in GraphChannel::ALL {
            if !graph.visible[ch as usize] {
                continue;
            }
            if let Some(tr) = cam_channel_track(c, ch) {
                let tid = ch.to_transform_channel();
                for &f in tl_frames {
                    if tr.key_at(f as u32).is_some() {
                        graph.selected_cam_keys.insert((tid, f as u32));
                    }
                }
            }
        }
    }
}

fn effective_point_interp(
    cam_id: u64,
    pt: ChannelPoint,
    ch: GraphChannel,
    drag: Option<BezierHandleDrag>,
) -> CameraInterp {
    if let Some(d) = drag
        && d.camera_id == cam_id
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

fn interp_json_val(interp: CameraInterp) -> Value {
    match interp.sanitized() {
        CameraInterp::Bezier { cp1, cp2 } => json!({ "bezier": { "cp1": cp1, "cp2": cp2 } }),
        other => json!(interp_key_str(other)),
    }
}

#[derive(Clone, Copy)]
enum MayaTangentPreset {
    Auto,
    Flat,
    Linear,
    Stepped,
    Spline,
}

fn preset_interp_val(preset: MayaTangentPreset) -> CameraInterp {
    match preset {
        MayaTangentPreset::Auto => CameraInterp::Auto,
        MayaTangentPreset::Flat => CameraInterp::Bezier { cp1: [0.33, 0.0], cp2: [0.67, 1.0] },
        MayaTangentPreset::Linear => CameraInterp::Linear,
        MayaTangentPreset::Stepped => CameraInterp::Hold,
        MayaTangentPreset::Spline => CameraInterp::EaseInOut,
    }
}

fn default_tangent_label(interp: CameraInterp) -> &'static str {
    match interp.sanitized() {
        CameraInterp::Auto => "Auto",
        CameraInterp::Linear => "Linear",
        CameraInterp::Hold => "Stepped",
        CameraInterp::EaseInOut => "Spline",
        CameraInterp::Bezier { cp1, cp2 }
            if (cp1[1]).abs() < 1e-3 && (cp2[1] - 1.0).abs() < 1e-3 =>
        {
            "Flat"
        }
        _ => "Auto",
    }
}

pub(super) fn paint_default_tangent_combo(ui: &mut egui::Ui, t: &Tokens, graph: &mut CameraGraphState) {
    ui.label(RichText::new("New Key:").small().color(t.text_dim));
    let choices: [(&str, CameraInterp); 5] = [
        ("Auto", CameraInterp::Auto),
        ("Linear", CameraInterp::Linear),
        ("Flat", CameraInterp::Bezier { cp1: [0.33, 0.0], cp2: [0.67, 1.0] }),
        ("Stepped", CameraInterp::Hold),
        ("Spline", CameraInterp::EaseInOut),
    ];
    let cur_lbl = default_tangent_label(graph.default_tangent);
    craft_ui::ComboBox::from_id_salt(egui::Id::unique("cg-default-tangent"))
        .width(68.0)
        .selected_text(cur_lbl)
        .show_ui(ui, |ui| {
            for (lbl, interp) in choices {
                ui.selectable_value(&mut graph.default_tangent, interp, lbl);
            }
        });
}

fn collect_cam_tangent_targets(
    cam: &CameraTrack,
    cur: usize,
    graph: &CameraGraphState,
) -> BTreeMap<CameraTransformChannelId, Vec<u32>> {
    let mut by_ch: BTreeMap<CameraTransformChannelId, Vec<u32>> = BTreeMap::new();
    if !graph.selected_cam_keys.is_empty() {
        for &(ch, f) in &graph.selected_cam_keys {
            by_ch.entry(ch).or_default().push(f);
        }
        return by_ch;
    }
    for gch in GraphChannel::ALL {
        if !graph.visible[gch as usize] {
            continue;
        }
        if let Some(tr) = cam_channel_track(cam, gch)
            && tr.key_at(cur as u32).is_some()
        {
            by_ch.entry(gch.to_transform_channel()).or_default().push(cur as u32);
        }
    }
    if by_ch.is_empty()
        && let Some(tr) = cam_channel_track(cam, graph.active_channel)
        && let Some(k) = tr
            .keys
            .iter()
            .rfind(|k| (k.frame as usize) <= cur)
            .or_else(|| tr.keys.first())
    {
        by_ch.entry(graph.active_channel.to_transform_channel()).or_default().push(k.frame);
    }
    by_ch
}

fn apply_cam_interp_to_targets(
    cam: &CameraTrack,
    cur: usize,
    graph: &CameraGraphState,
    interp: CameraInterp,
    res: &mut CameraMenuResult,
) {
    if cam.locked {
        return;
    }
    let by_ch = collect_cam_tangent_targets(cam, cur, graph);
    if by_ch.is_empty() {
        return;
    }
    let iv = interp_json_val(interp);
    let items: Vec<Value> = by_ch
        .into_iter()
        .map(|(ch, frames)| {
            let edits: Vec<Value> = frames
                .into_iter()
                .map(|f| json!({ "origFrame": f, "newFrame": f, "interp": iv }))
                .collect();
            json!({ "channel": ch.id(), "edits": edits })
        })
        .collect();
    res.stop = true;
    res.actions.push(("animation.camera.batchEditChannels", json!({ "cameraId": cam.id.0, "items": items })));
}

fn apply_maya_tangent_preset(
    cam: &CameraTrack,
    cur: usize,
    graph: &CameraGraphState,
    preset: MayaTangentPreset,
    res: &mut CameraMenuResult,
) {
    apply_cam_interp_to_targets(cam, cur, graph, preset_interp_val(preset), res);
}

fn emit_cam_batch_delete(
    cam: &CameraTrack,
    graph: &mut CameraGraphState,
    selection: &mut TimelineSelection,
    res: &mut CameraMenuResult,
) {
    if cam.locked || graph.selected_cam_keys.is_empty() {
        return;
    }
    let mut by_ch: BTreeMap<CameraTransformChannelId, Vec<u32>> = BTreeMap::new();
    for &(ch, f) in &graph.selected_cam_keys {
        by_ch.entry(ch).or_default().push(f);
    }
    let items: Vec<Value> = by_ch
        .into_iter()
        .map(|(ch, frames)| json!({ "channel": ch.id(), "frames": frames }))
        .collect();
    if items.is_empty() {
        return;
    }
    graph.selected_cam_keys.clear();
    mirror_cam_selection_to_timeline(graph, selection);
    res.stop = true;
    res.discard_depth_free_preview = true;
    res.actions.push(("animation.camera.deleteChannelKeys", json!({ "cameraId": cam.id.0, "items": items })));
}

fn emit_cam_insert_key(cam: &CameraTrack, ch: GraphChannel, frame: u32, graph: &CameraGraphState, res: &mut CameraMenuResult) {
    if cam.locked {
        return;
    }
    res.stop = true;
    res.actions.push((
        "animation.camera.insertChannelKey",
        json!({
            "cameraId": cam.id.0,
            "channel": ch.channel_id_str(),
            "frame": frame,
            "defaultInterp": interp_json_val(graph.default_tangent),
        }),
    ));
}

fn toggle_selected_breakdown(cam: &CameraTrack, cur: usize, graph: &CameraGraphState, next_bd: bool, res: &mut CameraMenuResult) {
    if cam.locked {
        return;
    }
    let by_ch = collect_cam_tangent_targets(cam, cur, graph);
    let items: Vec<Value> = by_ch
        .into_iter()
        .map(|(ch, frames)| {
            let edits: Vec<Value> = frames
                .into_iter()
                .map(|f| json!({ "origFrame": f, "newFrame": f, "breakdown": next_bd }))
                .collect();
            json!({ "channel": ch.id(), "edits": edits })
        })
        .collect();
    if !items.is_empty() {
        res.stop = true;
        res.actions.push(("animation.camera.batchEditChannels", json!({ "cameraId": cam.id.0, "items": items })));
    }
}

fn primary_selected_cam_scalar_key(cam: &CameraTrack, ch: GraphChannel, cur: usize, graph: &CameraGraphState) -> Option<ScalarKey> {
    let tr = cam_channel_track(cam, ch)?;
    let tid = ch.to_transform_channel();
    if let Some(&(_, last_f)) = graph.selected_cam_keys.iter().rev().find(|&&(c, _)| c == tid)
        && let Some(k) = tr.key_at(last_f)
    {
        return Some(*k);
    }
    tr.key_at(cur as u32).copied()
}

fn channel_drag_spec(ch: GraphChannel) -> (f32, f32, f64, usize) {
    match ch {
        GraphChannel::X | GraphChannel::Y => (-MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET, 0.5, 1),
        GraphChannel::Zoom => (MIN_CAMERA_ZOOM, MAX_CAMERA_ZOOM, 0.01, 2),
        GraphChannel::Rotation => (-MAX_CAMERA_ROTATION, MAX_CAMERA_ROTATION, 0.25, 1),
        GraphChannel::CamZ | GraphChannel::FocusZ => (-MAX_DEPTH_Z, MAX_DEPTH_Z, 1.0, 1),
    }
}

fn resolve_frame_value_source(
    cam: &CameraTrack,
    params: &CameraGraphParams<'_>,
    graph: &CameraGraphState,
    ch: GraphChannel,
    cur: usize,
) -> (bool, u32, f32) {
    let sel_k = primary_selected_cam_scalar_key(cam, ch, cur, graph);
    let orig_frame = sel_k.map_or(cur as u32, |k| k.frame);
    if ch.is_depth()
        && let Some((_, _, dp)) = params.depth_free_preview.filter(|(cid, f, _)| *cid == cam.id.0 && *f == orig_frame as usize)
    {
        let v = if ch == GraphChannel::CamZ { dp.cam_z } else { dp.focus_z };
        return (sel_k.is_some(), orig_frame, v);
    }
    let base_val = sel_k.map_or_else(|| cam.eval_channel_at_f64(ch.to_transform_channel(), orig_frame as f64), |k| k.value);
    (sel_k.is_some(), orig_frame, base_val)
}

fn commit_toolbar_value_edit(
    cam: &CameraTrack,
    ch: GraphChannel,
    has_key: bool,
    orig_frame: u32,
    clean: f32,
    default_tangent: CameraInterp,
    res: &mut CameraMenuResult,
) {
    res.stop = true;
    if ch.is_depth() {
        res.discard_depth_free_preview = true;
    }
    if has_key {
        res.actions.push((
            "animation.camera.batchEditChannels",
            json!({
                "cameraId": cam.id.0,
                "items": [{ "channel": ch.channel_id_str(), "edits": [{ "origFrame": orig_frame, "newFrame": orig_frame, "value": clean }] }],
            }),
        ));
    } else {
        res.actions.push((
            "animation.camera.setChannelKey",
            json!({
                "cameraId": cam.id.0,
                "frame": orig_frame,
                "channel": ch.channel_id_str(),
                "value": clean,
                "interp": interp_json_val(default_tangent),
            }),
        ));
    }
}

fn paint_frame_value_fields(
    ui: &mut egui::Ui,
    t: &Tokens,
    cam: &CameraTrack,
    params: &CameraGraphParams<'_>,
    selection: &mut TimelineSelection,
    graph: &mut CameraGraphState,
    res: &mut CameraMenuResult,
) {
    let tl = params.tl;
    let locks = locks_for_cam(params.locks_by_cam, cam.id.0);
    let cur = tl.current.min(tl.duration.max(1) - 1);
    let ch = graph.active_channel;
    let (has_key, orig_frame, base_val) = resolve_frame_value_source(cam, params, graph, ch, cur);

    let f_draft_id = egui::Id::unique(("cg-frame-draft", cam.id.0, ch as u8));
    let v_draft_id = egui::Id::unique(("cg-val-draft", cam.id.0, ch as u8));
    let mut f_1based = ui.ctx().data(|d| d.get_temp::<u32>(f_draft_id)).unwrap_or(orig_frame + 1);
    let mut val_edit = ui.ctx().data(|d| d.get_temp::<f32>(v_draft_id)).unwrap_or(base_val);

    ui.label(RichText::new("F").small().color(t.text_dim));
    let f_resp = ui
        .add_enabled_ui(has_key && !cam.locked, |ui| {
            ui.add_sized(
                vec2(46.0, 20.0),
                egui::DragValue::new(&mut f_1based).range(1..=(tl.duration.max(1) as u32)).speed(0.25),
            )
        })
        .inner;
    if f_resp.changed() {
        ui.ctx().data_mut(|d| d.insert_temp(f_draft_id, f_1based));
    }
    let esc_pressed = ui.input(|i| i.key_pressed(egui::Key::Escape));
    let f_commit = (f_resp.drag_stopped() || (f_resp.lost_focus() && !esc_pressed)) && f_1based.saturating_sub(1) != orig_frame;
    if f_commit && has_key {
        let nf = f_1based.saturating_sub(1).min((tl.duration.max(1) - 1) as u32);
        let tid = ch.to_transform_channel();
        res.stop = true;
        res.actions.push((
            "animation.camera.batchEditChannels",
            json!({
                "cameraId": cam.id.0,
                "items": [{ "channel": ch.channel_id_str(), "edits": [{ "origFrame": orig_frame, "newFrame": nf }] }],
                "slideBreakdowns": true,
            }),
        ));
        graph.selected_cam_keys.remove(&(tid, orig_frame));
        graph.selected_cam_keys.insert((tid, nf));
        mirror_cam_selection_to_timeline(graph, selection);
        ui.ctx().data_mut(|d| d.remove::<u32>(f_draft_id));
    } else if !f_resp.has_focus() && !f_resp.dragged() {
        ui.ctx().data_mut(|d| d.remove::<u32>(f_draft_id));
    }

    ui.label(RichText::new(ch.label()).small().color(ch.color()));
    let (v_min, v_max, spd, dec) = channel_drag_spec(ch);
    let v_resp = ui
        .add_enabled_ui(!cam.locked && !ch.is_locked(locks), |ui| {
            ui.add_sized(
                vec2(72.0, 20.0),
                egui::DragValue::new(&mut val_edit).range(v_min..=v_max).speed(spd).fixed_decimals(dec).suffix(ch.unit()),
            )
        })
        .inner;
    if v_resp.changed() {
        ui.ctx().data_mut(|d| d.insert_temp(v_draft_id, val_edit));
        if ch.is_depth() && v_resp.dragged() {
            let mut dp = cam.multiplane.eval_depth_at(orig_frame as usize);
            let clean = ch.clamp_val(val_edit);
            if ch == GraphChannel::CamZ {
                dp.cam_z = clean;
            } else {
                dp.focus_z = clean;
            }
            res.set_depth_free_preview = Some((cam.id.0, orig_frame as usize, dp));
        }
    }
    let v_commit = (v_resp.drag_stopped() || (v_resp.lost_focus() && !esc_pressed)) && (val_edit - base_val).abs() > 1e-4;
    if v_commit {
        commit_toolbar_value_edit(cam, ch, has_key, orig_frame, ch.clamp_val(val_edit), graph.default_tangent, res);
        ui.ctx().data_mut(|d| d.remove::<f32>(v_draft_id));
    } else if esc_pressed && ch.is_depth() && (v_resp.dragged() || v_resp.has_focus() || v_resp.lost_focus()) {
        res.discard_depth_free_preview = true;
        ui.ctx().data_mut(|d| d.remove::<f32>(v_draft_id));
    } else if !v_resp.has_focus() && !v_resp.dragged() {
        ui.ctx().data_mut(|d| d.remove::<f32>(v_draft_id));
    }
}

fn paint_tangent_and_mode_buttons(
    ui: &mut egui::Ui,
    cam: &CameraTrack,
    cur: usize,
    graph: &mut CameraGraphState,
    res: &mut CameraMenuResult,
) {
    for (preset, lbl, tip) in [
        (MayaTangentPreset::Auto, "Auto", "Live Auto tangent (smooth, flat peaks/valleys, zero overshoot)"),
        (MayaTangentPreset::Flat, "Flat", "Flat horizontal tangent"),
        (MayaTangentPreset::Linear, "Linear", "Linear interpolation"),
        (MayaTangentPreset::Stepped, "Stepped", "Stepped / Hold interpolation"),
        (MayaTangentPreset::Spline, "Spline", "Smooth ease-in-out spline"),
    ] {
        if ui.add_enabled(!cam.locked, egui::Button::new(RichText::new(lbl).small())).on_hover_text(tip).clicked() {
            apply_maya_tangent_preset(cam, cur, graph, preset, res);
        }
    }
    ui.add_enabled_ui(!cam.locked, |ui| {
        ui.menu_button(RichText::new("Ease").small(), |ui| {
            for (lbl, cp1, cp2) in QUICK_EASE_PRESETS {
                if ui.button(lbl).clicked() {
                    apply_cam_interp_to_targets(cam, cur, graph, CameraInterp::Bezier { cp1, cp2 }, res);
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
    let sel_is_bd = primary_selected_cam_scalar_key(cam, graph.active_channel, cur, graph).is_some_and(|k| k.breakdown);
    let bd_btn = egui::Button::new(RichText::new("Breakdown").small().color(if sel_is_bd { Color32::BLACK } else { BREAKDOWN_GREEN }))
        .fill(if sel_is_bd { BREAKDOWN_GREEN } else { Color32::TRANSPARENT })
        .stroke(Stroke::new(1.0, BREAKDOWN_GREEN.gamma_multiply(0.7)));
    if ui
        .add_enabled(!cam.locked, bd_btn)
        .on_hover_text("Toggle Maya Breakdown keyframe (slides proportionally with neighbors)")
        .clicked()
    {
        toggle_selected_breakdown(cam, cur, graph, !sel_is_bd, res);
    }
}

fn paint_toolbar_primary_row(
    ui: &mut egui::Ui,
    t: &Tokens,
    params: &mut CameraGraphParams<'_>,
    selection: &mut TimelineSelection,
    graph: &mut CameraGraphState,
    res: &mut CameraMenuResult,
) {
    let cur = params.tl.current.min(params.tl.duration.max(1) - 1);
    let has_sel = !graph.selected_cam_keys.is_empty();
    if let Some(c) = params.cam {
        paint_frame_value_fields(ui, t, c, params, selection, graph, res);
        ui.separator();
        if ui.small_button("Fit All").on_hover_text("Fit all camera keys (F when none selected)").clicked() {
            graph.pending_fit = Some(GraphFitRequest::All);
        }
        if ui.add_enabled(has_sel, egui::Button::new(RichText::new("Fit Sel").small())).on_hover_text("Fit selected camera keys (F)").clicked() {
            graph.pending_fit = Some(GraphFitRequest::Selected);
        }
        ui.toggle_value(&mut graph.auto_fit_on_select, RichText::new("Auto-Fit").small())
            .on_hover_text("Auto-fit vertical view when isolating or switching channels");
        ui.separator();
        paint_tangent_and_mode_buttons(ui, c, cur, graph, res);
    } else {
        ui.weak("Enable 2D Camera to edit speed curves.");
        if crate::widgets::secondary_button(ui, "Add 2D Camera", 0.0).clicked() {
            res.stop = true;
            res.actions.push(("animation.camera.enable", json!({ "enabled": true })));
        }
    }
}

fn paint_shared_zoom_and_settings(ui: &mut egui::Ui, t: &Tokens, params: &mut CameraGraphParams<'_>) {
    let was_linked = *params.sync_zoom_scroll;
    let link_resp = timeline_ruler::paint_zoom_link_button(ui, params.sync_zoom_scroll);
    if link_resp.clicked() && !was_linked && *params.sync_zoom_scroll {
        *params.sync_reenabled = true;
    }
    ui.label(RichText::new("Zoom").small().color(t.text_dim));
    let z_resp = timeline_ruler::paint_log_zoom_slider(ui, params.pitch, timeline_ruler::MIN_TIMELINE_PITCH, params.max_pitch, Some(82.0));
    if z_resp.changed() {
        *params.zoom_scroll_changed = true;
    }
    let _ = z_resp.on_hover_text(format!("Graph Zoom: {}", timeline_ruler::format_pitch(*params.pitch)));
    if params.show_settings_btn {
        let btn = crate::icons::button(
            ui,
            "sliders-horizontal",
            20.0,
            params.settings_open,
            tl!("Camera Settings Panel (Left-click: Open/Focus | Right-click: Close)"),
        );
        if btn.clicked() {
            ui.ctx().data_mut(|d| d.insert_temp::<Option<bool>>(params.settings_id, Some(true)));
        } else if btn.secondary_clicked() {
            ui.ctx().data_mut(|d| d.insert_temp::<Option<bool>>(params.settings_id, Some(false)));
        }
    }
}

fn paint_toolbar_secondary_row(
    ui: &mut egui::Ui,
    t: &Tokens,
    params: &mut CameraGraphParams<'_>,
    selection: &mut TimelineSelection,
    graph: &mut CameraGraphState,
    res: &mut CameraMenuResult,
) {
    let cur = params.tl.current.min(params.tl.duration.max(1) - 1);
    if let Some(c) = params.cam {
        if ui.small_button("+ Cam").on_hover_text("Add a new 2D Camera").clicked() {
            res.stop = true;
            res.actions.push(("animation.camera.add", json!({ "select": true })));
        }
        if ui.small_button("Cut Here").on_hover_text("Insert Camera Cut to active camera at Playhead").clicked() {
            res.stop = true;
            res.actions.push(("animation.camera.cut.add", json!({ "frame": cur, "cameraId": c.id.0 })));
        }
        if ui.small_button("< Key").on_hover_text("Previous Camera Keyframe (Ctrl+Alt+Left)").clicked() {
            res.stop = true;
            res.actions.push(("animation.camera.prevKey", json!({ "cameraId": c.id.0 })));
        }
        if ui.small_button("Key >").on_hover_text("Next Camera Keyframe (Ctrl+Alt+Right)").clicked() {
            res.stop = true;
            res.actions.push(("animation.camera.nextKey", json!({ "cameraId": c.id.0 })));
        }
        if ui
            .add_enabled(!c.locked, egui::Button::new(RichText::new("Ins Key").small()))
            .on_hover_text("Insert Key at Playhead preserving curve shape (I or Alt+Click on curve)")
            .clicked()
        {
            emit_cam_insert_key(c, graph.active_channel, cur as u32, graph, res);
        }
        let can_del = !c.locked && !graph.selected_cam_keys.is_empty();
        let del_resp = ui
            .add_enabled_ui(can_del, |ui| crate::icons::button(ui, "trash", 20.0, false, "Delete selected keys (Del / Backspace)"))
            .inner;
        if can_del && del_resp.clicked() {
            emit_cam_batch_delete(c, graph, selection, res);
        }
        paint_default_tangent_combo(ui, t, graph);
        let mut ak = params.auto_key;
        if ui.checkbox(&mut ak, RichText::new("Auto-Key").small()).clicked() {
            res.set_auto_key = Some(ak);
        }
        paint_camera_dirty_banner(ui, t, c, cur, params.tl.fps, params.auto_key, graph.default_tangent, params.free_preview, res);
        ui.separator();
    }
    paint_shared_zoom_and_settings(ui, t, params);
}

fn fx_channel_color(ch: CameraFxChannelId) -> Color32 {
    match ch {
        CameraFxChannelId::ParticleWind(_)
        | CameraFxChannelId::ParticleSpeed(_)
        | CameraFxChannelId::ParticleGust(_)
        | CameraFxChannelId::ParticleSwirl(_)
        | CameraFxChannelId::ParticleOpacity(_)
        | CameraFxChannelId::ParticleTurbulence(_)
        | CameraFxChannelId::ParticleCount(_) => Color32::from_rgb(78, 205, 196),
        CameraFxChannelId::HazeDensity | CameraFxChannelId::HazeStartZ | CameraFxChannelId::HazeEndZ => Color32::from_rgb(138, 180, 248),
        CameraFxChannelId::BloomIntensity
        | CameraFxChannelId::BloomThreshold
        | CameraFxChannelId::BloomRadius
        | CameraFxChannelId::CaStrength
        | CameraFxChannelId::VignetteIntensity
        | CameraFxChannelId::GrainAmount
        | CameraFxChannelId::LetterboxHeight => Color32::from_rgb(208, 146, 250),
        CameraFxChannelId::HandheldXAmp | CameraFxChannelId::HandheldYAmp => Color32::from_rgb(245, 186, 86),
    }
}

fn keyed_fx_channels(tr: &CameraTrack) -> Vec<CameraFxChannelId> {
    tr.fx_tracks
        .iter()
        .filter(|(_, track)| !track.is_empty())
        .map(|(&ch, _)| ch)
        .collect()
}

fn apply_outliner_fx_click(
    graph: &mut CameraGraphState,
    ordered_keyed: &[CameraFxChannelId],
    ch: CameraFxChannelId,
    ctrl: bool,
    shift: bool,
) {
    graph.target_mode = GraphTargetMode::Camera;
    if shift {
        let anchor = graph.fx_graph.outliner_anchor.unwrap_or(ch);
        let a = ordered_keyed.iter().position(|&x| x == anchor).unwrap_or(0);
        let b = ordered_keyed.iter().position(|&x| x == ch).unwrap_or(a);
        let (lo, hi) = (a.min(b), a.max(b));
        graph.fx_graph.visible_channels.clear();
        for &item in ordered_keyed.iter().take(hi + 1).skip(lo) {
            graph.fx_graph.visible_channels.insert(item);
        }
        graph.fx_graph.active_channel = Some(ch);
        graph.fx_graph.selected_keys.clear();
        return;
    }
    if ctrl {
        if graph.fx_graph.visible_channels.contains(&ch) && graph.fx_graph.visible_channels.len() > 1 {
            graph.fx_graph.visible_channels.remove(&ch);
            if graph.fx_graph.active_channel == Some(ch) {
                graph.fx_graph.active_channel = graph.fx_graph.visible_channels.iter().next().copied();
            }
        } else {
            graph.fx_graph.visible_channels.insert(ch);
            graph.fx_graph.active_channel = Some(ch);
        }
        graph.fx_graph.outliner_anchor = Some(ch);
        graph.fx_graph.selected_keys.clear();
        return;
    }
    graph.fx_graph.focus(ch);
}

#[allow(clippy::too_many_arguments)]
fn paint_outliner_fx_channel_row(
    ui: &mut egui::Ui,
    t: &Tokens,
    tr: &CameraTrack,
    cur: usize,
    is_active_cam: bool,
    ch: CameraFxChannelId,
    ordered_keyed: &[CameraFxChannelId],
    graph: &mut CameraGraphState,
    res: &mut CameraMenuResult,
) {
    let row_h = 18.0;
    let (row_rect, _) = ui.allocate_exact_size(vec2(ui.available_width().max(40.0), row_h), Sense::hover());
    let in_fx_mode = graph.target_mode == GraphTargetMode::Camera && graph.fx_graph.active_channel.is_some();
    let vis = in_fx_mode && is_active_cam && graph.fx_graph.visible_channels.contains(&ch);
    let is_cur = in_fx_mode && is_active_cam && graph.fx_graph.active_channel == Some(ch);
    if is_cur {
        ui.painter().rect_filled(row_rect, CornerRadius::from(2.0), t.accent_soft.gamma_multiply(0.35));
    }
    let cy = row_rect.center().y;
    let hit_rect = Rect::from_min_max(pos2(row_rect.left() + 14.0, row_rect.top()), row_rect.max);
    let resp = ui
        .interact(hit_rect, egui::Id::unique(("cg-fx-row", tr.id.0, ch.id())), Sense::click())
        .on_hover_text("Click: Isolate | Ctrl+Click: Toggle | Shift+Click: Range | Right-click: Menu");
    let col = fx_channel_color(ch);
    ui.painter().circle_filled(pos2(hit_rect.left() + 4.0, cy), 3.0, if vis { col } else { col.gamma_multiply(0.45) });
    ui.painter().with_clip_rect(hit_rect).text(
        pos2(hit_rect.left() + 11.0, cy),
        Align2::LEFT_CENTER,
        ch.label(),
        FontId::proportional(10.0),
        if vis { t.text } else { t.text_dim },
    );
    resp.widget_info(|| egui::WidgetInfo::selected(egui::Role::Button, true, is_cur, ch.label().to_owned()));
    if resp.clicked() {
        let (ctrl, shift) = ui.input(|i| (i.modifiers.ctrl || i.modifiers.command, i.modifiers.shift));
        if !is_active_cam {
            res.stop = true;
            res.actions.push(("animation.camera.select", json!({ "cameraId": tr.id.0 })));
        }
        apply_outliner_fx_click(graph, ordered_keyed, ch, ctrl, shift);
        if graph.auto_fit_on_select {
            let key = CameraGraphState::fx_y_view_key(tr.id.0, ch);
            graph.reset_y_view(&key);
            graph.y_frame_selected = false;
        }
    }
    resp.context_menu(|ui| {
        if ui.button("Select All Keys").clicked() {
            graph.target_mode = GraphTargetMode::Camera;
            graph.fx_graph.focus(ch);
            if let Some(track) = tr.fx_track(ch) {
                for k in &track.keys {
                    graph.fx_graph.selected_keys.insert((ch, k.frame));
                }
            }
            ui.close();
        }
        if ui.add_enabled(!tr.locked, egui::Button::new("Insert Key at Playhead")).clicked() {
            res.stop = true;
            res.actions.push((
                "animation.camera.fx.insertKey",
                json!({ "cameraId": tr.id.0, "channel": ch.id(), "frame": cur, "defaultInterp": interp_json_val(graph.default_tangent) }),
            ));
            ui.close();
        }
        if ui.add_enabled(!tr.locked, egui::Button::new("Clear Channel")).clicked() {
            res.stop = true;
            res.actions.push(("animation.camera.fx.clearChannel", json!({ "cameraId": tr.id.0, "channel": ch.id() })));
            ui.close();
        }
        ui.separator();
        let (pre_inf, post_inf) = tr.fx_track(ch).map_or((InfinityMode::Constant, InfinityMode::Constant), |tk| (tk.pre_infinity, tk.post_infinity));
        ui.menu_button("Pre-Infinity", |ui| {
            for mode in InfinityMode::ALL {
                if ui.selectable_label(pre_inf == mode, mode.label()).clicked() && !tr.locked {
                    res.stop = true;
                    res.actions.push(("animation.camera.fx.setInfinity", json!({ "cameraId": tr.id.0, "channel": ch.id(), "pre": mode.id() })));
                    ui.close();
                }
            }
        });
        ui.menu_button("Post-Infinity", |ui| {
            for mode in InfinityMode::ALL {
                if ui.selectable_label(post_inf == mode, mode.label()).clicked() && !tr.locked {
                    res.stop = true;
                    res.actions.push(("animation.camera.fx.setInfinity", json!({ "cameraId": tr.id.0, "channel": ch.id(), "post": mode.id() })));
                    ui.close();
                }
            }
        });
    });
}

fn sanitize_fx_graph_state(cam: Option<&CameraTrack>, graph: &mut CameraGraphState) {
    let Some(c) = cam else {
        graph.fx_graph.clear_active();
        return;
    };
    graph.fx_graph.visible_channels.retain(|ch| c.fx_track(*ch).is_some());
    if let Some(active) = graph.fx_graph.active_channel
        && c.fx_track(active).is_none()
    {
        graph.fx_graph.active_channel = graph.fx_graph.visible_channels.iter().next().copied();
        graph.fx_graph.selected_keys.clear();
        graph.fx_graph.cancel_drag();
    }
    graph.fx_graph.selected_keys.retain(|&(ch, f)| c.fx_track(ch).is_some_and(|tr| tr.key_at(f).is_some()));
}

fn fx_scale_for_channel(
    cam: &CameraTrack,
    ch: CameraFxChannelId,
    graph: &CameraGraphState,
    rect: Rect,
) -> ChannelScale {
    if let Some(kd) = &graph.fx_graph.key_drag
        && kd.channel == ch
    {
        return ChannelScale { min_v: kd.locked_scale.0, max_v: kd.locked_scale.1, rect };
    }
    if let Some(rb) = &graph.retime_box_drag
        && rb.single_channel
        && let Some((min_v, max_v)) = rb.locked_scale
        && graph.fx_graph.selected_keys.iter().any(|&(c, _)| c == ch)
    {
        return ChannelScale { min_v, max_v, rect };
    }
    let (def, lo_bound, hi_bound) = ch.bounds();
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    if let Some(tr) = cam.fx_track(ch) {
        let has_sel = graph.fx_graph.selected_keys.iter().any(|&(c, _)| c == ch);
        for k in &tr.keys {
            if !graph.y_frame_selected || !has_sel || graph.fx_graph.selected_keys.contains(&(ch, k.frame)) {
                lo = lo.min(k.value);
                hi = hi.max(k.value);
            }
        }
        if !lo.is_finite() || !hi.is_finite() {
            for k in &tr.keys {
                lo = lo.min(k.value);
                hi = hi.max(k.value);
            }
        }
        if lo.is_finite() && hi.is_finite() && !graph.y_frame_selected {
            let pts = channel_points_from_track(Some(tr));
            extend_extrema_with_bezier_handles(&pts, false, &mut lo, &mut hi);
        }
    }
    let (base_lo, base_hi) = if !lo.is_finite() || !hi.is_finite() {
        let span = (hi_bound - lo_bound).clamp(0.5, 10.0);
        (def - span * 0.5, def + span * 0.5)
    } else if (hi - lo) < 1e-3 {
        let pad = ((hi_bound - lo_bound) * 0.1).clamp(0.2, 50.0);
        (lo - pad, hi + pad)
    } else {
        let pad = (hi - lo) * 0.18;
        (lo - pad, hi + pad)
    };
    let view_key = CameraGraphState::fx_y_view_key(cam.id.0, ch);
    let (yz_raw, yp) = graph.y_view_for(&view_key);
    let yz = yz_raw.clamp(0.1, 20.0);
    let mid = 0.5 * (base_lo + base_hi) + yp * (base_hi - base_lo);
    let half_scaled = 0.5 * (base_hi - base_lo) / yz;
    ChannelScale { min_v: mid - half_scaled, max_v: mid + half_scaled, rect }
}

fn fx_preview_keys(
    cam: &CameraTrack,
    ch: CameraFxChannelId,
    drag: Option<&FxGraphKeyDrag>,
    retime: Option<(&RetimePreviewCtx<'_>, &BTreeSet<(CameraFxChannelId, u32)>)>,
    len: usize,
) -> Vec<ScalarKey> {
    let mut keys: Vec<ScalarKey> = cam.fx_track(ch).map(|t| t.keys.clone()).unwrap_or_default();
    let (_, lo, hi) = ch.bounds();
    let max_f = len.saturating_sub(1) as u32;
    if let Some(kd) = drag.filter(|d| d.cam_id == cam.id.0 && d.moved) {
        for k in &mut keys {
            if kd.items.contains(&(ch, k.frame)) {
                let nf = (k.frame as i64 + i64::from(kd.frame_delta)).clamp(0, i64::from(max_f)) as u32;
                k.frame = nf;
                if kd.channel == ch {
                    k.value = (k.value + kd.value_delta).clamp(lo, hi);
                }
            }
        }
        keys.sort_by_key(|k| k.frame);
        return keys;
    }
    if let Some((rctx, selected)) = retime
        && !rctx.locked
    {
        for k in &mut keys {
            if selected.contains(&(ch, k.frame)) {
                k.frame = compute_retime_frame(k.frame, rctx.drag, rctx.content_x0, rctx.p, max_f);
                if rctx.drag.single_channel {
                    k.value = compute_retime_val(k.value, rctx.drag, rctx.scale, lo, hi);
                }
            }
        }
        keys.sort_by_key(|k| k.frame);
    }
    keys
}

fn fx_effective_interp(cam_id: u64, key: ScalarKey, ch: CameraFxChannelId, drag: Option<FxBezierHandleDrag>) -> CameraInterp {
    if let Some(bd) = drag
        && bd.cam_id == cam_id
        && bd.channel == ch
    {
        if bd.key_frame == key.frame {
            return CameraInterp::Bezier { cp1: bd.cp1, cp2: bd.cp2 }.sanitized();
        }
        if bd.paired_key_frame == Some(key.frame) {
            return CameraInterp::Bezier { cp1: bd.paired_cp1, cp2: bd.paired_cp2 }.sanitized();
        }
    }
    key.interp.sanitized()
}

fn emit_fx_batch_delete(cam: &CameraTrack, graph: &mut CameraGraphState, res: &mut CameraMenuResult) {
    if cam.locked || graph.fx_graph.selected_keys.is_empty() {
        return;
    }
    let mut by_ch: BTreeMap<CameraFxChannelId, Vec<u32>> = BTreeMap::new();
    for &(ch, f) in &graph.fx_graph.selected_keys {
        by_ch.entry(ch).or_default().push(f);
    }
    let items: Vec<Value> = by_ch
        .into_iter()
        .map(|(ch, frames)| json!({ "channel": ch.id(), "frames": frames }))
        .collect();
    if items.is_empty() {
        return;
    }
    graph.fx_graph.selected_keys.clear();
    graph.fx_graph.key_anchor = None;
    res.stop = true;
    res.set_camera_fx_preview = Some(None);
    res.actions.push(("animation.camera.fx.batchDeleteKeys", json!({ "cameraId": cam.id.0, "items": items })));
}

fn emit_fx_insert_key(cam: &CameraTrack, ch: CameraFxChannelId, frame: u32, graph: &CameraGraphState, res: &mut CameraMenuResult) {
    if cam.locked {
        return;
    }
    res.stop = true;
    res.actions.push((
        "animation.camera.fx.insertKey",
        json!({ "cameraId": cam.id.0, "channel": ch.id(), "frame": frame, "defaultInterp": interp_json_val(graph.default_tangent) }),
    ));
}

fn push_fx_tangent_edits(
    cam: &CameraTrack,
    cur: usize,
    graph: &CameraGraphState,
    interp: CameraInterp,
    res: &mut CameraMenuResult,
) {
    if cam.locked {
        return;
    }
    let mut by_ch: BTreeMap<CameraFxChannelId, Vec<u32>> = BTreeMap::new();
    if !graph.fx_graph.selected_keys.is_empty() {
        for &(ch, f) in &graph.fx_graph.selected_keys {
            by_ch.entry(ch).or_default().push(f);
        }
    } else {
        for &ch in &graph.fx_graph.visible_channels {
            if let Some(tr) = cam.fx_track(ch)
                && tr.key_at(cur as u32).is_some()
            {
                by_ch.entry(ch).or_default().push(cur as u32);
            }
        }
        if by_ch.is_empty()
            && let Some(ch) = graph.fx_graph.active_channel
            && let Some(tr) = cam.fx_track(ch)
            && let Some(k) = tr.keys.iter().rfind(|k| (k.frame as usize) <= cur).or_else(|| tr.keys.first())
        {
            by_ch.entry(ch).or_default().push(k.frame);
        }
    }
    if by_ch.is_empty() {
        return;
    }
    let iv = interp_json_val(interp);
    let items: Vec<Value> = by_ch
        .into_iter()
        .map(|(ch, frames)| {
            let edits: Vec<Value> = frames
                .into_iter()
                .map(|f| json!({ "origFrame": f, "newFrame": f, "interp": iv }))
                .collect();
            json!({ "channel": ch.id(), "edits": edits })
        })
        .collect();
    res.stop = true;
    res.actions.push(("animation.camera.fx.batchEdit", json!({ "cameraId": cam.id.0, "items": items })));
}

fn paint_fx_toolbar_key_fields(
    ui: &mut egui::Ui,
    t: &Tokens,
    cam: &CameraTrack,
    ch: CameraFxChannelId,
    max_f: u32,
    graph: &mut CameraGraphState,
    res: &mut CameraMenuResult,
) {
    let first_sel = graph.fx_graph.selected_keys.iter().rev().find(|&&(c, _)| c == ch).map(|&(_, f)| f);
    let Some(k) = first_sel.and_then(|f| cam.fx_track(ch).and_then(|tr| tr.key_at(f))).copied() else {
        return;
    };
    let f_draft_id = egui::Id::unique(("cg-fx-frame-draft", cam.id.0, ch.id()));
    let v_draft_id = egui::Id::unique(("cg-fx-val-draft", cam.id.0, ch.id()));
    let mut f_1based = ui.ctx().data(|d| d.get_temp::<u32>(f_draft_id)).unwrap_or(k.frame + 1);
    let mut v_edit = ui.ctx().data(|d| d.get_temp::<f32>(v_draft_id)).unwrap_or(k.value);
    let esc_pressed = ui.input(|i| i.key_pressed(egui::Key::Escape));

    ui.label(RichText::new("F").size(9.5).color(t.text_dim));
    let fr = ui
        .add_enabled_ui(!cam.locked, |ui| {
            ui.add_sized(
                vec2(46.0, 20.0),
                egui::DragValue::new(&mut f_1based).speed(0.25).range(1..=(max_f + 1)),
            )
        })
        .inner;
    if fr.changed() {
        ui.ctx().data_mut(|d| d.insert_temp(f_draft_id, f_1based));
    }
    let f_commit = (fr.drag_stopped() || (fr.lost_focus() && !esc_pressed)) && f_1based.saturating_sub(1) != k.frame;
    if f_commit && !cam.locked {
        let nf = f_1based.saturating_sub(1).min(max_f);
        res.stop = true;
        res.actions.push((
            "animation.camera.fx.editKeys",
            json!({ "cameraId": cam.id.0, "channel": ch.id(), "edits": [{ "origFrame": k.frame, "newFrame": nf }] }),
        ));
        graph.fx_graph.selected_keys.remove(&(ch, k.frame));
        graph.fx_graph.selected_keys.insert((ch, nf));
        if graph.fx_graph.key_anchor == Some((ch, k.frame)) {
            graph.fx_graph.key_anchor = Some((ch, nf));
        }
        ui.ctx().data_mut(|d| d.remove::<u32>(f_draft_id));
    } else if (!fr.has_focus() && !fr.dragged()) || (esc_pressed && (fr.has_focus() || fr.lost_focus())) {
        ui.ctx().data_mut(|d| d.remove::<u32>(f_draft_id));
    }

    let (_, lo, hi) = ch.bounds();
    ui.label(RichText::new("V").size(9.5).color(t.text_dim));
    let vr = ui
        .add_enabled_ui(!cam.locked, |ui| {
            ui.add_sized(
                vec2(72.0, 20.0),
                egui::DragValue::new(&mut v_edit).speed(((hi - lo) * 0.005).max(0.01)).range(lo..=hi),
            )
        })
        .inner;
    if vr.changed() {
        ui.ctx().data_mut(|d| d.insert_temp(v_draft_id, v_edit));
    }
    let v_commit = (vr.drag_stopped() || (vr.lost_focus() && !esc_pressed)) && (v_edit - k.value).abs() > 1e-4;
    if v_commit && !cam.locked {
        res.stop = true;
        res.actions.push((
            "animation.camera.fx.editKeys",
            json!({ "cameraId": cam.id.0, "channel": ch.id(), "edits": [{ "origFrame": k.frame, "value": v_edit.clamp(lo, hi) }] }),
        ));
        ui.ctx().data_mut(|d| d.remove::<f32>(v_draft_id));
    } else if (!vr.has_focus() && !vr.dragged()) || (esc_pressed && (vr.has_focus() || vr.lost_focus())) {
        ui.ctx().data_mut(|d| d.remove::<f32>(v_draft_id));
    }

    let bkd_clicked = ui.add_enabled_ui(!cam.locked, |ui| ui.selectable_label(k.breakdown, "Bkd")).inner.clicked();
    if bkd_clicked && !cam.locked {
        let next_bkd = !k.breakdown;
        let mut by_ch: BTreeMap<CameraFxChannelId, Vec<Value>> = BTreeMap::new();
        for &(c, f) in &graph.fx_graph.selected_keys {
            by_ch.entry(c).or_default().push(json!({ "origFrame": f, "breakdown": next_bkd }));
        }
        let items: Vec<Value> = by_ch.into_iter().map(|(c, edits)| json!({ "channel": c.id(), "edits": edits })).collect();
        if !items.is_empty() {
            res.stop = true;
            res.actions.push(("animation.camera.fx.batchEdit", json!({ "cameraId": cam.id.0, "items": items })));
        }
    }
}

fn paint_fx_toolbar_primary_row(
    ui: &mut egui::Ui,
    t: &Tokens,
    params: &CameraGraphParams<'_>,
    graph: &mut CameraGraphState,
    res: &mut CameraMenuResult,
) {
    let (Some(cam), Some(ch)) = (params.cam, graph.fx_graph.active_channel) else {
        return;
    };
    let cur = params.tl.current.min(params.tl.duration.max(1) - 1);
    ui.label(RichText::new(ch.label()).size(10.0).strong().color(fx_channel_color(ch)));
    let max_f = params.tl.duration.saturating_sub(1) as u32;
    paint_fx_toolbar_key_fields(ui, t, cam, ch, max_f, graph, res);
    if ui.small_button("Fit All").clicked() {
        graph.pending_fit = Some(GraphFitRequest::All);
    }
    if ui.add_enabled(!graph.fx_graph.selected_keys.is_empty(), egui::Button::new("Fit Sel").small()).clicked() {
        graph.pending_fit = Some(GraphFitRequest::Selected);
    }
    ui.toggle_value(&mut graph.auto_fit_on_select, RichText::new("Auto-Fit").small())
        .on_hover_text("Auto-fit vertical view when isolating or switching channels");
    ui.toggle_value(&mut graph.weighted_tangents, RichText::new("Weighted").small())
        .on_hover_text("Weighted tangents allow free handle length; off keeps 0.33/0.67 weight");
    ui.toggle_value(&mut graph.unified_tangents, RichText::new("Unified").small())
        .on_hover_text("Unified tangents mirror slope across opposite handles of a key");
    if !cam.locked {
        for (lbl, preset) in [
            ("Auto", MayaTangentPreset::Auto),
            ("Flat", MayaTangentPreset::Flat),
            ("Linear", MayaTangentPreset::Linear),
            ("Stepped", MayaTangentPreset::Stepped),
            ("Spline", MayaTangentPreset::Spline),
        ] {
            if ui.small_button(lbl).clicked() {
                push_fx_tangent_edits(cam, cur, graph, preset_interp_val(preset), res);
            }
        }
        ui.menu_button(RichText::new("Ease").small(), |ui| {
            for (lbl, cp1, cp2) in QUICK_EASE_PRESETS {
                if ui.button(lbl).clicked() {
                    push_fx_tangent_edits(cam, cur, graph, CameraInterp::Bezier { cp1, cp2 }, res);
                    ui.close();
                }
            }
        });
    }
}

fn paint_fx_toolbar_secondary_row(
    ui: &mut egui::Ui,
    t: &Tokens,
    params: &mut CameraGraphParams<'_>,
    graph: &mut CameraGraphState,
    res: &mut CameraMenuResult,
) {
    let cur = params.tl.current.min(params.tl.duration.max(1) - 1);
    if let (Some(c), Some(ch)) = (params.cam, graph.fx_graph.active_channel) {
        if ui
            .add_enabled(!c.locked, egui::Button::new(RichText::new("Ins Key").small()))
            .on_hover_text("Insert Key at Playhead preserving curve shape (I or Alt+Click on curve)")
            .clicked()
        {
            emit_fx_insert_key(c, ch, cur as u32, graph, res);
        }
        let can_del = !c.locked && !graph.fx_graph.selected_keys.is_empty();
        let del_resp = ui
            .add_enabled_ui(can_del, |ui| crate::icons::button(ui, "trash", 20.0, false, "Delete selected keys (Del / Backspace)"))
            .inner;
        if can_del && del_resp.clicked() {
            emit_fx_batch_delete(c, graph, res);
        }
        paint_default_tangent_combo(ui, t, graph);
        ui.separator();
    }
    paint_shared_zoom_and_settings(ui, t, params);
}

#[allow(clippy::too_many_arguments)]
fn paint_fx_curve_series(
    painter: &egui::Painter,
    t: &Tokens,
    cam: &CameraTrack,
    ch: CameraFxChannelId,
    scale: ChannelScale,
    active: bool,
    content_x0: f32,
    p: f32,
    first_vis: usize,
    last_vis: usize,
    len: usize,
    graph: &CameraGraphState,
    pts_scratch: &mut Vec<Pos2>,
) {
    let rctx = graph.retime_box_drag.as_ref().map(|drag| RetimePreviewCtx {
        drag,
        scale,
        content_x0,
        p,
        locked: cam.locked,
    });
    let keys = fx_preview_keys(
        cam,
        ch,
        graph.fx_graph.key_drag.as_ref(),
        rctx.as_ref().map(|r| (r, &graph.fx_graph.selected_keys)),
        len,
    );
    let col = if active { fx_channel_color(ch) } else { fx_channel_color(ch).gamma_multiply(0.58) };
    let width = if active { 2.0 } else { 1.2 };
    if let Some(tr) = cam.fx_track(ch) {
        paint_infinity_dashed_preview(painter, tr, scale, content_x0, p, first_vis, last_vis, ch.bounds(), false, col);
    }
    let pts: Vec<ChannelPoint> = keys
        .iter()
        .map(|k| ChannelPoint { frame: k.frame, val: k.value, interp: k.interp, breakdown: k.breakdown })
        .collect();
    for (seg_idx, win) in keys.windows(2).enumerate() {
        let [a, b] = [win[0], win[1]];
        let interp = fx_effective_interp(cam.id.0, a, ch, graph.fx_graph.bezier_drag);
        let x0 = content_x0 + (a.frame as f32 + 0.5) * p;
        let x1 = content_x0 + (b.frame as f32 + 0.5) * p;
        let y0 = scale.y_of(a.value);
        let y1 = scale.y_of(b.value);
        pts_scratch.clear();
        if matches!(interp, CameraInterp::Hold) {
            pts_scratch.push(pos2(x0, y0));
            pts_scratch.push(pos2(x1, y0));
            pts_scratch.push(pos2(x1, y1));
        } else {
            let eval_interp = if interp == CameraInterp::Auto {
                resolve_segment_bezier_cps(&pts, seg_idx, interp, false)
                    .map_or(CameraInterp::EaseInOut, |(cp1, cp2)| CameraInterp::Bezier { cp1, cp2 })
            } else {
                interp
            };
            for s in 0..=CURVE_SUBSTEPS {
                let u = s as f64 / CURVE_SUBSTEPS as f64;
                let e = eval_interp.eval_f64(u) as f32;
                pts_scratch.push(pos2(x0 + (x1 - x0) * u as f32, scale.y_of(a.value + (b.value - a.value) * e)));
            }
        }
        painter.add(egui::Shape::line(pts_scratch.clone(), Stroke::new(width, col)));
    }
    let max_f = len.saturating_sub(1) as u32;
    for k in &keys {
        let center = pos2(content_x0 + (k.frame as f32 + 0.5) * p, scale.y_of(k.value));
        let sel = if let Some(rb) = graph.retime_box_drag.as_ref().filter(|_| !cam.locked) {
            graph
                .fx_graph
                .selected_keys
                .iter()
                .any(|&(c, orig)| c == ch && compute_retime_frame(orig, rb, content_x0, p, max_f) == k.frame)
        } else if let Some(kd) = graph.fx_graph.key_drag.as_ref().filter(|d| d.cam_id == cam.id.0 && d.moved) {
            kd.items.iter().any(|&(c, orig)| {
                c == ch && (orig as i64 + i64::from(kd.frame_delta)).clamp(0, i64::from(max_f)) as u32 == k.frame
            })
        } else {
            graph.fx_graph.selected_keys.contains(&(ch, k.frame))
        };
        paint_key_marker(painter, t, center, sel, active, k.breakdown, col);
    }
}

fn collect_fx_bezier_handles(
    cam: &CameraTrack,
    ch: CameraFxChannelId,
    scale: ChannelScale,
    content_x0: f32,
    p: f32,
    cur: usize,
    graph: &CameraGraphState,
) -> Vec<BezierHandleVisual> {
    let mut out = Vec::new();
    let Some(tr) = cam.fx_track(ch) else { return out };
    let pts = channel_points_from_track(Some(tr));
    let sel = &graph.fx_graph.selected_keys;
    let has_sel = sel.iter().any(|&(c, _)| c == ch);
    for (seg_idx, win) in tr.keys.windows(2).enumerate() {
        let [a, b] = [win[0], win[1]];
        let show = if has_sel {
            sel.contains(&(ch, a.frame)) || sel.contains(&(ch, b.frame))
        } else {
            (a.frame as usize..=b.frame as usize).contains(&cur)
        };
        if !show && !graph.fx_graph.bezier_drag.is_some_and(|d| d.key_frame == a.frame || d.paired_key_frame == Some(a.frame)) {
            continue;
        }
        let interp = fx_effective_interp(cam.id.0, a, ch, graph.fx_graph.bezier_drag);
        let Some((cp1, cp2)) = resolve_segment_bezier_cps(&pts, seg_idx, interp, false) else { continue };
        let x0 = content_x0 + (a.frame as f32 + 0.5) * p;
        let x1 = content_x0 + (b.frame as f32 + 0.5) * p;
        let y0 = scale.y_of(a.value);
        let y1 = scale.y_of(b.value);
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

#[allow(clippy::too_many_arguments)]
fn paint_fx_grid(
    painter: &egui::Painter,
    t: &Tokens,
    plot_rect: Rect,
    scale: ChannelScale,
    ch: CameraFxChannelId,
    content_x0: f32,
    p: f32,
    fps: f32,
    len: usize,
    cur: usize,
) {
    painter.rect_filled(plot_rect, CornerRadius::ZERO, t.chrome);
    let grid_stroke = Stroke::new(1.0, t.card_border.gamma_multiply(0.55));
    let step_val = (scale.max_v - scale.min_v).abs() * 0.25;
    for i in 0..=4 {
        let u = i as f32 / 4.0;
        let y = plot_rect.top() + GRAPH_PAD_Y + u * (plot_rect.height() - 2.0 * GRAPH_PAD_Y).max(1.0);
        let val = scale.max_v + (scale.min_v - scale.max_v) * u;
        painter.line_segment([pos2(plot_rect.left(), y), pos2(plot_rect.right(), y)], grid_stroke);
        let txt = format_graph_axis_val(val, step_val, ch.unit());
        painter.text(pos2(plot_rect.left() + 4.0, y - 2.0), Align2::LEFT_BOTTOM, txt, FontId::monospace(9.0), t.text_dim);
    }
    timeline_ruler::paint_adaptive_grid(painter, t, plot_rect, content_x0, p, fps, 0..=len.saturating_sub(1));
    let play_x = content_x0 + (cur.min(len.saturating_sub(1)) as f32 + 0.5) * p;
    if (plot_rect.left() - 2.0..=plot_rect.right() + 2.0).contains(&play_x) {
        painter.line_segment([pos2(play_x, plot_rect.top()), pos2(play_x, plot_rect.bottom())], Stroke::new(1.6, PLAYHEAD_YELLOW));
    }
}

fn find_hit_fx_key(
    pos: Pos2,
    cam: &CameraTrack,
    active_ch: CameraFxChannelId,
    plot_rect: Rect,
    content_x0: f32,
    p: f32,
    graph: &CameraGraphState,
) -> Option<(u32, CameraFxChannelId, ChannelScale)> {
    let iter = std::iter::once(active_ch)
        .chain(graph.fx_graph.visible_channels.iter().copied().filter(|&c| c != active_ch));
    for ch in iter {
        let Some(tr) = cam.fx_track(ch) else { continue };
        let sc = fx_scale_for_channel(cam, ch, graph, plot_rect);
        if let Some(k) = tr.keys.iter().find(|k| {
            let center = pos2(content_x0 + (k.frame as f32 + 0.5) * p, sc.y_of(k.value));
            pos.distance(center) <= KEY_HIT_PX
        }) {
            return Some((k.frame, ch, sc));
        }
    }
    None
}

fn fx_paired_segment_endpoints(
    pf: u32,
    handles: &[BezierHandleVisual],
    keys: &[ScalarKey],
    scale: ChannelScale,
    content_x0: f32,
    p: f32,
) -> Option<(Pos2, Pos2)> {
    if let Some(phv) = handles.iter().find(|h| h.key_frame == pf) {
        return Some((phv.p0, phv.p1));
    }
    let idx = keys.iter().position(|k| k.frame == pf)?;
    let a = keys.get(idx)?;
    let b = keys.get(idx + 1)?;
    let x0 = content_x0 + (a.frame as f32 + 0.5) * p;
    let x1 = content_x0 + (b.frame as f32 + 0.5) * p;
    let y0 = scale.y_of(a.value);
    let y1 = scale.y_of(b.value);
    Some((pos2(x0, y0), pos2(x1, y1)))
}

fn update_fx_bezier_drag(
    pos: Pos2,
    handles: &[BezierHandleVisual],
    keys: &[ScalarKey],
    scale: ChannelScale,
    content_x0: f32,
    p: f32,
    graph: &mut CameraGraphState,
) {
    let Some(mut bd) = graph.fx_graph.bezier_drag else { return };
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
        graph.fx_graph.bezier_drag = Some(bd);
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
        && let Some((pp0, pp1)) = fx_paired_segment_endpoints(pf, handles, keys, scale, content_x0, p)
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
    graph.fx_graph.bezier_drag = Some(bd);
}

#[allow(clippy::too_many_arguments)]
fn update_fx_key_drag(
    ui: &egui::Ui,
    pos: Pos2,
    shift: bool,
    cam: &CameraTrack,
    plot_rect: Rect,
    p: f32,
    len: usize,
    cur: usize,
    graph: &mut CameraGraphState,
    res: &mut CameraMenuResult,
) {
    let Some(mut kd) = graph.fx_graph.key_drag.take() else { return };
    let delta = pos - kd.start_pos;
    if delta.length() > 1.5 {
        kd.moved = true;
    }
    if !shift {
        kd.axis_lock = KeyDragAxisLock::Free;
    } else if kd.axis_lock == KeyDragAxisLock::Free && delta.length() > 3.0 {
        kd.axis_lock = if delta.x.abs() >= delta.y.abs() { KeyDragAxisLock::Horizontal } else { KeyDragAxisLock::Vertical };
    }
    let scale = ChannelScale { min_v: kd.locked_scale.0, max_v: kd.locked_scale.1, rect: plot_rect };
    let usable_h = (plot_rect.height() - 2.0 * GRAPH_PAD_Y).max(1.0);
    kd.frame_delta = if kd.axis_lock == KeyDragAxisLock::Vertical { 0 } else { (delta.x / p.max(1.0)).round() as i32 };
    kd.value_delta = if kd.axis_lock == KeyDragAxisLock::Horizontal { 0.0 } else { -(delta.y / usable_h) * (scale.max_v - scale.min_v) };
    let ch = kd.channel;
    let (def, lo, hi) = ch.bounds();
    let max_f = len.saturating_sub(1) as i64;
    let target_f = (i64::from(kd.grab_frame) + i64::from(kd.frame_delta)).clamp(0, max_f) as usize;
    let show_f = target_f + 1;
    let show_v = (kd.start_val + kd.value_delta).clamp(lo, hi);
    let badge = format!("F{show_f} | {}: {show_v:.2}{}", ch.label(), ch.unit());
    ui.painter().text(pos2(pos.x + 12.0, pos.y - 12.0), Align2::LEFT_BOTTOM, badge, FontId::monospace(10.0), PLAYHEAD_YELLOW);
    graph.fx_graph.key_drag = Some(kd);
    let pkeys = fx_preview_keys(cam, ch, graph.fx_graph.key_drag.as_ref(), None, len);
    let eval_at_cur = ScalarTrack::from_keys(pkeys).eval_at_f64(cur as f64, def, lo, hi);
    res.set_camera_fx_preview = Some(Some(crate::canvas::camera_overlay::CameraFxLivePreview {
        camera_id: cam.id.0,
        frame: cur,
        channel: ch,
        value: eval_at_cur,
        dragging: true,
    }));
}

#[allow(clippy::too_many_arguments)]
fn handle_fx_playhead_scrub(
    ui: &egui::Ui,
    pos_x: f32,
    plot_rect: Rect,
    p: f32,
    len: usize,
    cur: usize,
    scroll: &mut GraphRulerScroll<'_>,
    res: &mut CameraMenuResult,
) {
    let cur_sx = timeline_ruler::clamp_render_scroll_x(*scroll.scroll_x, scroll.max_sx);
    let dt = ui.input(|i| i.unstable_dt);
    let (target, edge_sx) = timeline_ruler::scrub_frame_with_edge_scroll(timeline_ruler::ScrubEdgeParams {
        pointer_x: pos_x,
        vis_left: plot_rect.left(),
        vis_right: plot_rect.right(),
        scroll_x: cur_sx,
        max_scroll_x: scroll.max_sx,
        pitch: p,
        duration: len,
        dt,
    });
    res.stop = true;
    if let Some(new_sx) = edge_sx {
        *scroll.scroll_x = new_sx;
        *scroll.zoom_scroll_changed = true;
        ui.ctx().request_repaint();
    }
    if target != cur {
        res.scrubbed_frame = Some(target);
        res.scrub_is_drag = true;
        res.actions.push(("timeline.setFrame", json!({ "frame": target })));
    }
}

fn fx_selection_screen_box(
    cam: &CameraTrack,
    plot_rect: Rect,
    content_x0: f32,
    p: f32,
    graph: &CameraGraphState,
) -> Option<(Rect, bool, f32, f32, f32, f32)> {
    if graph.fx_graph.selected_keys.len() < 2 {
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
    for &(ch, f) in &graph.fx_graph.selected_keys {
        let Some(k) = cam.fx_track(ch).and_then(|tr| tr.key_at(f)) else { continue };
        let sc = fx_scale_for_channel(cam, ch, graph, plot_rect);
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

#[allow(clippy::too_many_arguments)]
fn commit_fx_retime_box(
    drag: RetimeBoxDrag,
    cam: &CameraTrack,
    plot_rect: Rect,
    content_x0: f32,
    p: f32,
    len: usize,
    graph: &mut CameraGraphState,
    res: &mut CameraMenuResult,
) {
    if cam.locked {
        return;
    }
    let max_f = len.saturating_sub(1) as u32;
    let mut by_ch: BTreeMap<CameraFxChannelId, Vec<Value>> = BTreeMap::new();
    let mut new_sel = BTreeSet::new();
    for &(ch, f) in &graph.fx_graph.selected_keys {
        let Some(k) = cam.fx_track(ch).and_then(|tr| tr.key_at(f)) else { continue };
        let (_, lo, hi) = ch.bounds();
        let sc = drag
            .locked_scale
            .filter(|_| drag.single_channel)
            .map(|(min_v, max_v)| ChannelScale { min_v, max_v, rect: plot_rect })
            .unwrap_or_else(|| fx_scale_for_channel(cam, ch, graph, plot_rect));
        let nf = compute_retime_frame(f, &drag, content_x0, p, max_f);
        let nv = if drag.single_channel {
            compute_retime_val(k.value, &drag, sc, lo, hi)
        } else {
            k.value
        };
        new_sel.insert((ch, nf));
        by_ch.entry(ch).or_default().push(json!({ "origFrame": f, "newFrame": nf, "value": nv }));
    }
    let items: Vec<Value> = by_ch.into_iter().map(|(c, edits)| json!({ "channel": c.id(), "edits": edits })).collect();
    if !items.is_empty() {
        res.stop = true;
        graph.fx_graph.selected_keys = new_sel;
        res.actions.push(("animation.camera.fx.batchEdit", json!({ "cameraId": cam.id.0, "items": items })));
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_and_interact_fx_graph_plot(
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
    let (Some(cam), Some(active_ch)) = (params.cam, graph.fx_graph.active_channel) else { return };
    let len = params.tl.duration.max(1);
    let cur = params.tl.current.min(len - 1);
    let fps = params.tl.fps;
    let first_vis = (((plot_rect.left() - content_x0) / p).floor().max(0.0) as usize).min(len - 1);
    let last_vis = (((plot_rect.right() - content_x0) / p).ceil().max(0.0) as usize).min(len - 1);
    let active_scale = fx_scale_for_channel(cam, active_ch, graph, plot_rect);
    let painter = ui.painter().with_clip_rect(plot_rect);
    paint_fx_grid(&painter, t, plot_rect, active_scale, active_ch, content_x0, p, fps, len, cur);
    let mut pts_scratch = std::mem::take(&mut graph.curve_pts_scratch);
    for &ch in &graph.fx_graph.visible_channels {
        if ch != active_ch && cam.fx_track(ch).is_some() {
            let sc = fx_scale_for_channel(cam, ch, graph, plot_rect);
            paint_fx_curve_series(&painter, t, cam, ch, sc, false, content_x0, p, first_vis, last_vis, len, graph, &mut pts_scratch);
        }
    }
    paint_fx_curve_series(&painter, t, cam, active_ch, active_scale, true, content_x0, p, first_vis, last_vis, len, graph, &mut pts_scratch);
    graph.curve_pts_scratch = pts_scratch;
    let handles = collect_fx_bezier_handles(cam, active_ch, active_scale, content_x0, p, cur, graph);
    paint_bezier_handles(&painter, t, fx_channel_color(active_ch), &handles);

    let sel_box = fx_selection_screen_box(cam, plot_rect, content_x0, p, graph);
    if let Some((sr, single, _, _, _, _)) = sel_box {
        paint_retime_box_overlay(&painter, t, sr, single, graph.retime_box_drag.as_ref());
    }

    if (graph.fx_graph.has_active_drag() || graph.playhead_drag || graph.retime_box_drag.is_some())
        && ui.ctx().input(|i| i.key_pressed(egui::Key::Escape))
    {
        graph.fx_graph.cancel_drag();
        graph.retime_box_drag = None;
        graph.playhead_drag = false;
        res.set_camera_fx_preview = Some(None);
        return;
    }

    let resp = ui.interact(plot_rect, egui::Id::unique("cg-fx-plot"), Sense::click_and_drag());
    let ph_x = content_x0 + (cur as f32 + 0.5) * p;
    if graph.playhead_drag || (!graph.fx_graph.has_active_drag() && resp.hover_pos().is_some_and(|hp| (hp.x - ph_x).abs() <= PLAYHEAD_HIT_PX)) {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
    }
    let pointer = resp.interact_pointer_pos();
    if resp.drag_started_by(egui::PointerButton::Primary)
        && let Some(pos) = pointer
    {
        handle_fx_drag_start(pos, cam, active_ch, plot_rect, content_x0, p, cur, &handles, sel_box, graph);
    }
    if resp.dragged_by(egui::PointerButton::Primary)
        && let Some(pos) = pointer
    {
        if let Some(rb) = &mut graph.retime_box_drag {
            rb.current_pos = pos;
        } else {
            let shift = ui.input(|i| i.modifiers.shift);
            let mut scroll = GraphRulerScroll {
                scroll_x: params.scroll_x,
                max_sx: render_max_sx,
                zoom_scroll_changed: params.zoom_scroll_changed,
            };
            handle_fx_drag_update(ui, pos, shift, cam, active_ch, active_scale, plot_rect, content_x0, p, len, cur, &handles, &mut scroll, graph, res);
        }
    }
    if let Some((a, b)) = graph.fx_graph.box_select {
        let br = Rect::from_two_pos(a, b);
        painter.rect_filled(br, CornerRadius::ZERO, t.accent_soft.gamma_multiply(0.35));
        painter.rect_stroke(br, CornerRadius::ZERO, Stroke::new(1.0, t.accent), StrokeKind::Inside);
    }
    if resp.drag_stopped() {
        if let Some(rb) = graph.retime_box_drag.take() {
            commit_fx_retime_box(rb, cam, plot_rect, content_x0, p, len, graph, res);
        } else {
            handle_fx_drag_stop(cam, plot_rect, content_x0, p, len, graph, res);
        }
    }
    if resp.clicked()
        && let Some(pos) = pointer
    {
        if ui.input(|i| i.modifiers.alt) {
            let f = ((pos.x - content_x0) / p.max(1.0) - 0.5).round().clamp(0.0, len.saturating_sub(1) as f32) as u32;
            emit_fx_insert_key(cam, active_ch, f, graph, res);
        } else {
            handle_fx_click(pos, cam, active_ch, plot_rect, content_x0, p, ui.input(|i| i.modifiers.shift || i.modifiers.ctrl || i.modifiers.command), graph);
        }
    }
    let ctx_f_id = egui::Id::unique("cg-fx-ctx-frame");
    if resp.secondary_clicked()
        && let Some(pos) = pointer
    {
        let f = ((pos.x - content_x0) / p.max(1.0) - 0.5).round().clamp(0.0, len.saturating_sub(1) as f32) as u32;
        ui.ctx().data_mut(|d| d.insert_temp(ctx_f_id, f));
    }
    resp.context_menu(|ui| {
        let ctx_f = ui.ctx().data(|d| d.get_temp::<u32>(ctx_f_id)).unwrap_or(cur as u32);
        if ui.add_enabled(!cam.locked, egui::Button::new("Insert Key Here")).clicked() {
            emit_fx_insert_key(cam, active_ch, ctx_f, graph, res);
            ui.close();
        }
        if ui.add_enabled(!cam.locked && !graph.fx_graph.selected_keys.is_empty(), egui::Button::new("Delete Selected Key(s)")).clicked() {
            emit_fx_batch_delete(cam, graph, res);
            ui.close();
        }
        ui.separator();
        ui.menu_button("Tangent", |ui| {
            for (lbl, preset) in [
                ("Auto", MayaTangentPreset::Auto),
                ("Flat", MayaTangentPreset::Flat),
                ("Linear", MayaTangentPreset::Linear),
                ("Stepped", MayaTangentPreset::Stepped),
                ("Spline", MayaTangentPreset::Spline),
            ] {
                if ui.button(lbl).clicked() {
                    push_fx_tangent_edits(cam, cur, graph, preset_interp_val(preset), res);
                    ui.close();
                }
            }
        });
        ui.menu_button("Quick Ease", |ui| {
            for (lbl, cp1, cp2) in QUICK_EASE_PRESETS {
                if ui.button(lbl).clicked() {
                    push_fx_tangent_edits(cam, cur, graph, CameraInterp::Bezier { cp1, cp2 }, res);
                    ui.close();
                }
            }
        });
    });
    let text_focus = crate::shortcut_dispatch::Focus::of(ui.ctx()) == crate::shortcut_dispatch::Focus::Text;
    if !text_focus
        && !cam.locked
        && (resp.hovered() || resp.has_focus() || graph.has_focus)
        && !graph.fx_graph.selected_keys.is_empty()
        && ui.input(|i| i.key_pressed(egui::Key::Delete) || i.key_pressed(egui::Key::Backspace))
    {
        emit_fx_batch_delete(cam, graph, res);
    }
}

fn try_start_fx_bezier_drag(
    pos: Pos2,
    cam: &CameraTrack,
    ch: CameraFxChannelId,
    handles: &[BezierHandleVisual],
    graph: &mut CameraGraphState,
) -> bool {
    let pts = channel_points_from_track(cam.fx_track(ch));
    for hv in handles {
        let hit = if pos.distance(hv.h1) <= HANDLE_HIT_PX {
            Some(1u8)
        } else if pos.distance(hv.h2) <= HANDLE_HIT_PX {
            Some(2u8)
        } else {
            None
        };
        let Some(handle_idx) = hit else { continue };
        let (paired_key_frame, paired_cp1, paired_cp2) = cam
            .fx_track(ch)
            .and_then(|tr| {
                let pair_idx = if handle_idx == 1 { hv.seg_idx.checked_sub(1) } else { Some(hv.seg_idx + 1) }?;
                let pk = tr.keys.get(pair_idx)?;
                if pair_idx + 1 >= tr.keys.len() {
                    return None;
                }
                let (p1, p2) = resolve_segment_bezier_cps(&pts, pair_idx, pk.interp, false)?;
                Some((Some(pk.frame), p1, p2))
            })
            .unwrap_or((None, [0.33, 0.33], [0.67, 0.67]));
        graph.fx_graph.bezier_drag = Some(FxBezierHandleDrag {
            cam_id: cam.id.0,
            key_frame: hv.key_frame,
            channel: ch,
            handle_idx,
            cp1: hv.cp1,
            cp2: hv.cp2,
            paired_key_frame,
            paired_cp1,
            paired_cp2,
        });
        return true;
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn handle_fx_drag_start(
    pos: Pos2,
    cam: &CameraTrack,
    ch: CameraFxChannelId,
    plot_rect: Rect,
    content_x0: f32,
    p: f32,
    cur: usize,
    handles: &[BezierHandleVisual],
    sel_box: Option<(Rect, bool, f32, f32, f32, f32)>,
    graph: &mut CameraGraphState,
) {
    if !cam.locked {
        if try_start_fx_bezier_drag(pos, cam, ch, handles, graph) {
            return;
        }
        if let Some((kf, hit_ch, hit_scale)) = find_hit_fx_key(pos, cam, ch, plot_rect, content_x0, p, graph)
            && let Some(k) = cam.fx_track(hit_ch).and_then(|tr| tr.key_at(kf))
        {
            graph.fx_graph.active_channel = Some(hit_ch);
            if !graph.fx_graph.selected_keys.contains(&(hit_ch, kf)) {
                graph.fx_graph.selected_keys.clear();
                graph.fx_graph.selected_keys.insert((hit_ch, kf));
                graph.fx_graph.key_anchor = Some((hit_ch, kf));
            }
            let items: Vec<(CameraFxChannelId, u32)> = graph.fx_graph.selected_keys.iter().copied().collect();
            graph.fx_graph.key_drag = Some(FxGraphKeyDrag {
                cam_id: cam.id.0,
                channel: hit_ch,
                grab_frame: kf,
                items,
                start_pos: pos,
                start_val: k.value,
                locked_scale: (hit_scale.min_v, hit_scale.max_v),
                frame_delta: 0,
                value_delta: 0.0,
                axis_lock: KeyDragAxisLock::Free,
                moved: false,
            });
            return;
        }
        if let Some((sr, single, min_f, max_f, min_v, max_v)) = sel_box
            && let Some(edge) = hit_test_retime_box_edge(pos, sr, single)
        {
            let locked_scale = single.then(|| {
                let target_ch = graph.fx_graph.selected_keys.iter().next().map_or(ch, |&(c, _)| c);
                let sc = fx_scale_for_channel(cam, target_ch, graph, plot_rect);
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
            return;
        }
    }
    let play_x = content_x0 + (cur as f32 + 0.5) * p;
    if (pos.x - play_x).abs() <= PLAYHEAD_HIT_PX {
        graph.playhead_drag = true;
    } else {
        graph.fx_graph.box_select = Some((pos, pos));
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_fx_drag_update(
    ui: &egui::Ui,
    pos: Pos2,
    shift: bool,
    cam: &CameraTrack,
    ch: CameraFxChannelId,
    scale: ChannelScale,
    plot_rect: Rect,
    content_x0: f32,
    p: f32,
    len: usize,
    cur: usize,
    handles: &[BezierHandleVisual],
    scroll: &mut GraphRulerScroll<'_>,
    graph: &mut CameraGraphState,
    res: &mut CameraMenuResult,
) {
    if graph.fx_graph.bezier_drag.is_some() {
        let keys = cam.fx_track(ch).map(|tr| tr.keys.as_slice()).unwrap_or(&[]);
        update_fx_bezier_drag(pos, handles, keys, scale, content_x0, p, graph);
        return;
    }
    if graph.fx_graph.key_drag.is_some() {
        update_fx_key_drag(ui, pos, shift, cam, plot_rect, p, len, cur, graph, res);
        return;
    }
    if graph.playhead_drag {
        handle_fx_playhead_scrub(ui, pos.x, plot_rect, p, len, cur, scroll, res);
    } else if let Some((start, _)) = graph.fx_graph.box_select {
        graph.fx_graph.box_select = Some((start, pos));
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_fx_drag_stop(
    cam: &CameraTrack,
    plot_rect: Rect,
    content_x0: f32,
    p: f32,
    len: usize,
    graph: &mut CameraGraphState,
    res: &mut CameraMenuResult,
) {
    if let Some(bd) = graph.fx_graph.bezier_drag.take() {
        let interp = CameraInterp::Bezier { cp1: bd.cp1, cp2: bd.cp2 }.sanitized();
        let mut edits = vec![json!({ "origFrame": bd.key_frame, "interp": interp_json_val(interp) })];
        if graph.unified_tangents
            && let Some(pf) = bd.paired_key_frame
        {
            let p_interp = CameraInterp::Bezier { cp1: bd.paired_cp1, cp2: bd.paired_cp2 }.sanitized();
            edits.push(json!({ "origFrame": pf, "interp": interp_json_val(p_interp) }));
        }
        res.stop = true;
        res.actions.push(("animation.camera.fx.editKeys", json!({ "cameraId": cam.id.0, "channel": bd.channel.id(), "edits": edits })));
        return;
    }
    if let Some(kd) = graph.fx_graph.key_drag.take() {
        res.set_camera_fx_preview = Some(None);
        if kd.moved {
            let max_f = len.saturating_sub(1) as u32;
            let mut by_ch: BTreeMap<CameraFxChannelId, Vec<Value>> = BTreeMap::new();
            let mut new_sel = BTreeSet::new();
            for &(ich, f) in &kd.items {
                let Some(k) = cam.fx_track(ich).and_then(|tr| tr.key_at(f)) else { continue };
                let (_, lo, hi) = ich.bounds();
                let nf = (f as i64 + i64::from(kd.frame_delta)).clamp(0, i64::from(max_f)) as u32;
                let nv = if ich == kd.channel { (k.value + kd.value_delta).clamp(lo, hi) } else { k.value };
                new_sel.insert((ich, nf));
                by_ch.entry(ich).or_default().push(json!({ "origFrame": f, "newFrame": nf, "value": nv }));
            }
            let items: Vec<Value> = by_ch.into_iter().map(|(c, edits)| json!({ "channel": c.id(), "edits": edits })).collect();
            if !items.is_empty() {
                res.stop = true;
                graph.fx_graph.selected_keys = new_sel;
                res.actions.push(("animation.camera.fx.batchEdit", json!({ "cameraId": cam.id.0, "items": items })));
            }
        }
        return;
    }
    if graph.playhead_drag {
        graph.playhead_drag = false;
        return;
    }
    if let Some((a, b)) = graph.fx_graph.box_select.take() {
        let br = Rect::from_two_pos(a, b);
        graph.fx_graph.selected_keys.clear();
        for &vch in &graph.fx_graph.visible_channels {
            let Some(tr) = cam.fx_track(vch) else { continue };
            let sc = fx_scale_for_channel(cam, vch, graph, plot_rect);
            for k in &tr.keys {
                let center = pos2(content_x0 + (k.frame as f32 + 0.5) * p, sc.y_of(k.value));
                if br.contains(center) {
                    graph.fx_graph.selected_keys.insert((vch, k.frame));
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_fx_click(
    pos: Pos2,
    cam: &CameraTrack,
    ch: CameraFxChannelId,
    plot_rect: Rect,
    content_x0: f32,
    p: f32,
    additive: bool,
    graph: &mut CameraGraphState,
) {
    if let Some((kf, hit_ch, _)) = find_hit_fx_key(pos, cam, ch, plot_rect, content_x0, p, graph) {
        graph.fx_graph.active_channel = Some(hit_ch);
        if additive {
            if !graph.fx_graph.selected_keys.remove(&(hit_ch, kf)) {
                graph.fx_graph.selected_keys.insert((hit_ch, kf));
            }
        } else {
            graph.fx_graph.selected_keys.clear();
            graph.fx_graph.selected_keys.insert((hit_ch, kf));
        }
        graph.fx_graph.key_anchor = Some((hit_ch, kf));
    } else if !additive {
        graph.fx_graph.selected_keys.clear();
    }
}

fn paint_dispatch_toolbar_primary(
    ui: &mut egui::Ui,
    t: &Tokens,
    params: &mut CameraGraphParams<'_>,
    selection: &mut TimelineSelection,
    graph: &mut CameraGraphState,
    res: &mut CameraMenuResult,
) {
    if graph.target_mode == GraphTargetMode::Layer {
        timeline_layer_graph::paint_layer_toolbar_primary_row(ui, t, params, graph, res);
    } else if graph.fx_graph.active_channel.is_some() {
        paint_fx_toolbar_primary_row(ui, t, params, graph, res);
    } else {
        paint_toolbar_primary_row(ui, t, params, selection, graph, res);
    }
}

fn paint_dispatch_toolbar_secondary(
    ui: &mut egui::Ui,
    t: &Tokens,
    params: &mut CameraGraphParams<'_>,
    selection: &mut TimelineSelection,
    graph: &mut CameraGraphState,
    res: &mut CameraMenuResult,
) {
    if graph.target_mode == GraphTargetMode::Layer {
        timeline_layer_graph::paint_layer_toolbar_secondary_row(ui, t, params, graph, res);
        paint_shared_zoom_and_settings(ui, t, params);
    } else if graph.fx_graph.active_channel.is_some() {
        paint_fx_toolbar_secondary_row(ui, t, params, graph, res);
    } else {
        paint_toolbar_secondary_row(ui, t, params, selection, graph, res);
    }
}

fn paint_top_toolbar(
    ui: &mut egui::Ui,
    t: &Tokens,
    params: &mut CameraGraphParams<'_>,
    selection: &mut TimelineSelection,
    graph: &mut CameraGraphState,
    res: &mut CameraMenuResult,
) {
    if params.full_rect.width() >= 980.0 {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing = vec2(4.0, 2.0);
            paint_dispatch_toolbar_primary(ui, t, params, selection, graph, res);
            ui.separator();
            paint_dispatch_toolbar_secondary(ui, t, params, selection, graph, res);
        });
    } else {
        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing = vec2(4.0, 2.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing = vec2(4.0, 2.0);
                paint_dispatch_toolbar_primary(ui, t, params, selection, graph, res);
            });
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing = vec2(4.0, 2.0);
                paint_dispatch_toolbar_secondary(ui, t, params, selection, graph, res);
            });
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_outliner_camera_row(
    ui: &mut egui::Ui,
    t: &Tokens,
    tr: &CameraTrack,
    cur: usize,
    is_active: bool,
    collapsed: bool,
    cam_ui: &mut CameraUiState<'_>,
    res: &mut CameraMenuResult,
) {
    let row_h = 20.0;
    let (row_rect, _) = ui.allocate_exact_size(vec2(ui.available_width().max(40.0), row_h), Sense::hover());
    let highlighted = is_active && cam_ui.graph.target_mode == GraphTargetMode::Camera;
    if highlighted {
        ui.painter().rect_filled(row_rect, CornerRadius::from(2.0), t.accent_soft.gamma_multiply(0.5));
    }
    let cy = row_rect.center().y;
    let chev_rect = Rect::from_min_size(pos2(row_rect.left() + 2.0, cy - 7.0), vec2(14.0, 14.0));
    let chev_resp = ui.interact(chev_rect, egui::Id::unique(("cg-out-col", tr.id.0)), Sense::click());
    crate::icons::paint(ui, chev_rect, if collapsed { "chevron-right" } else { "chevron-down" }, 11.0, t.text_dim);
    chev_resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, format!("Collapse {}", tr.name)));
    if chev_resp.clicked() {
        if collapsed {
            cam_ui.graph.collapsed_cameras.remove(&tr.id.0);
        } else {
            cam_ui.graph.collapsed_cameras.insert(tr.id.0);
        }
    }

    let eye_rect = Rect::from_min_size(pos2(row_rect.right() - 18.0, cy - 7.0), vec2(15.0, 14.0));
    let eye_resp = ui.interact(eye_rect, egui::Id::unique(("cg-out-eye", tr.id.0)), Sense::click());
    crate::icons::paint(ui, eye_rect, if tr.enabled { "eye" } else { "eye-off" }, 11.0, if tr.enabled { t.text } else { t.text_dim });
    eye_resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, format!("Toggle camera {}", tr.name)));
    if eye_resp.clicked() {
        res.stop = true;
        res.actions.push(("animation.camera.enable", json!({ "cameraId": tr.id.0, "enabled": !tr.enabled })));
    }

    let name_rect = Rect::from_min_max(pos2(chev_rect.right() + 2.0, row_rect.top() + 1.0), pos2((eye_rect.left() - 2.0).max(chev_rect.right() + 12.0), row_rect.bottom() - 1.0));
    let renaming = cam_ui.rename_buf.as_ref().is_some_and(|(id, _)| *id == tr.id.0);
    if renaming {
        mark_camera_rename_active(ui.ctx());
        if let Some((_, buf)) = cam_ui.rename_buf {
            let edit_id = egui::Id::unique(("cg-cam-rename", tr.id.0));
            let resp = ui.scope_builder(egui::UiBuilder::new().max_rect(name_rect), |ui| {
                ui.add(egui::TextEdit::singleline(buf).id(edit_id).desired_width(name_rect.width().max(24.0)))
            }).inner;
            if resp.has_focus() && ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                *cam_ui.rename_buf = None;
            } else if (resp.has_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter))) || resp.lost_focus() {
                let trimmed = buf.trim().to_string();
                if !trimmed.is_empty() && trimmed != tr.name {
                    res.actions.push(("animation.camera.rename", json!({ "cameraId": tr.id.0, "name": trimmed })));
                }
                *cam_ui.rename_buf = None;
            }
        }
        return;
    }

    let name_resp = ui.interact(name_rect, egui::Id::unique(("cg-out-cam", tr.id.0)), Sense::click());
    let dot_x = name_rect.left() + 4.0;
    if highlighted {
        ui.painter().circle_filled(pos2(dot_x, cy), 2.5, t.accent);
    }
    let tx = if highlighted { dot_x + 6.0 } else { name_rect.left() + 2.0 };
    let text_rect = Rect::from_min_max(pos2(tx, name_rect.top()), name_rect.max);
    ui.painter().with_clip_rect(text_rect).text(
        pos2(tx, cy),
        Align2::LEFT_CENTER,
        &tr.name,
        FontId::proportional(10.5),
        if highlighted { t.text } else { t.text_dim },
    );
    if name_resp.double_clicked() {
        *cam_ui.rename_buf = Some((tr.id.0, tr.name.clone()));
        ui.ctx().memory_mut(|m| m.request_focus(egui::Id::unique(("cg-cam-rename", tr.id.0))));
    } else if name_resp.clicked() {
        apply_outliner_camera_click(cam_ui.graph);
        if !is_active {
            res.stop = true;
            res.actions.push(("animation.camera.select", json!({ "cameraId": tr.id.0 })));
        }
    }
    let def_t = interp_json_val(cam_ui.graph.default_tangent);
    name_resp.context_menu(|ui| {
        ui.menu_button("Key Channel", |ui| {
            for ch in CameraTransformChannelId::ALL {
                if ui.add_enabled(!tr.locked, egui::Button::new(ch.label())).clicked() {
                    res.stop = true;
                    res.actions.push((
                        "animation.camera.setChannelKey",
                        json!({ "cameraId": tr.id.0, "frame": cur, "channel": ch.id(), "interp": def_t }),
                    ));
                    ui.close();
                }
            }
        });
        if ui.add_enabled(!tr.locked, egui::Button::new("Key All Transform")).clicked() {
            res.stop = true;
            res.actions.push(("animation.camera.setKey", json!({ "cameraId": tr.id.0, "frame": cur, "interp": def_t })));
            ui.close();
        }
        if ui.button("Duplicate Camera").clicked() {
            res.stop = true;
            res.actions.push(("animation.camera.duplicate", json!({ "cameraId": tr.id.0 })));
            ui.close();
        }
        if ui.add_enabled(!tr.locked, egui::Button::new("Clear All Keys")).clicked() {
            res.stop = true;
            res.actions.push(("animation.camera.clearChannel", json!({ "cameraId": tr.id.0, "scope": "all" })));
            ui.close();
        }
        ui.separator();
        if ui.button("Delete Camera").clicked() {
            res.stop = true;
            res.actions.push(("animation.camera.remove", json!({ "cameraId": tr.id.0 })));
            ui.close();
        }
    });
}

struct OutlinerCam<'a> {
    tr: &'a CameraTrack,
    cur: usize,
    is_active: bool,
    locks: CameraChannelLocks,
}

fn paint_outliner_channel_row(
    ui: &mut egui::Ui,
    t: &Tokens,
    cam: OutlinerCam<'_>,
    ch: GraphChannel,
    selection: &mut TimelineSelection,
    graph: &mut CameraGraphState,
    res: &mut CameraMenuResult,
) {
    let tr = cam.tr;
    let is_active_cam = cam.is_active;
    let locks = cam.locks;
    let row_h = 18.0;
    let (row_rect, _) = ui.allocate_exact_size(vec2(ui.available_width().max(40.0), row_h), Sense::hover());
    let idx = ch as usize;
    let in_cam_mode = graph.target_mode == GraphTargetMode::Camera && graph.fx_graph.active_channel.is_none();
    let vis = in_cam_mode && is_active_cam && graph.visible[idx];
    let is_cur = in_cam_mode && is_active_cam && graph.active_channel == ch;
    if is_cur {
        ui.painter().rect_filled(row_rect, CornerRadius::from(2.0), t.accent_soft.gamma_multiply(0.35));
    }
    let cy = row_rect.center().y;
    let locked = ch.is_locked(locks);
    let lock_rect = Rect::from_min_size(pos2(row_rect.right() - 17.0, cy - 6.5), vec2(14.0, 13.0));
    let lock_resp = ui.interact(lock_rect, egui::Id::unique(("cg-ch-lock", tr.id.0, idx as u8)), Sense::click());
    crate::icons::paint(ui, lock_rect, if locked { "lock" } else { "lock-open" }, 10.0, if locked { t.warning } else { t.text_dim });
    lock_resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, format!("Lock {} {}", tr.name, ch.outliner_label())));
    if lock_resp.clicked() {
        res.actions.push(("animation.camera.setLocks", json!({ "cameraId": tr.id.0, ch.json_lock_field(): !locked })));
    }

    let hit_rect = Rect::from_min_max(pos2(row_rect.left() + 14.0, row_rect.top()), pos2((lock_rect.left() - 2.0).max(row_rect.left() + 24.0), row_rect.bottom()));
    let resp = ui.interact(hit_rect, egui::Id::unique(("cg-ch-row", tr.id.0, idx as u8)), Sense::click())
        .on_hover_text("Click: Isolate | Ctrl+Click: Toggle | Shift+Click: Range | Right-click: Menu");
    let dot_col = if vis { ch.color() } else { ch.color().gamma_multiply(0.45) };
    ui.painter().circle_filled(pos2(hit_rect.left() + 4.0, cy), 3.0, dot_col);
    ui.painter().with_clip_rect(hit_rect).text(
        pos2(hit_rect.left() + 11.0, cy),
        Align2::LEFT_CENTER,
        ch.outliner_label(),
        FontId::proportional(10.0),
        if vis { t.text } else { t.text_dim },
    );
    let ch_lbl = ch.outliner_label().to_owned();
    resp.widget_info(move || egui::WidgetInfo::selected(egui::Role::Button, true, is_cur, ch_lbl.clone()));
    if resp.clicked() {
        let (ctrl, shift) = ui.input(|i| (i.modifiers.ctrl || i.modifiers.command, i.modifiers.shift));
        if !is_active_cam {
            res.stop = true;
            res.actions.push(("animation.camera.select", json!({ "cameraId": tr.id.0 })));
        }
        apply_outliner_channel_click(graph, ch, ctrl, shift);
        reset_cam_channel_y_view_if_autofit(graph, tr.id.0, ch);
    }
    resp.context_menu(|ui| {
        if ui.button("Select All Keys").clicked() {
            graph.target_mode = GraphTargetMode::Camera;
            graph.fx_graph.clear_active();
            graph.visible[idx] = true;
            graph.active_channel = ch;
            graph.selected_cam_keys.clear();
            let tid = ch.to_transform_channel();
            if let Some(track) = cam_channel_track(tr, ch) {
                for k in &track.keys {
                    graph.selected_cam_keys.insert((tid, k.frame));
                }
            }
            mirror_cam_selection_to_timeline(graph, selection);
            ui.close();
        }
        if ui.add_enabled(!tr.locked && !locked, egui::Button::new("Insert Key at Playhead")).clicked() {
            emit_cam_insert_key(tr, ch, cam.cur as u32, graph, res);
            ui.close();
        }
        if ui.add_enabled(!tr.locked && !locked, egui::Button::new("Clear Channel")).clicked() {
            res.stop = true;
            res.actions.push(("animation.camera.clearChannel", json!({ "cameraId": tr.id.0, "channel": ch.channel_id_str() })));
            ui.close();
        }
        ui.separator();
        let (pre_inf, post_inf) = tr
            .channel_track(ch.to_transform_channel())
            .map_or((InfinityMode::Constant, InfinityMode::Constant), |tk| (tk.pre_infinity, tk.post_infinity));
        ui.menu_button("Pre-Infinity", |ui| {
            for mode in InfinityMode::ALL {
                if ui.selectable_label(pre_inf == mode, mode.label()).clicked() && !tr.locked {
                    res.stop = true;
                    res.actions.push((
                        "animation.camera.setChannelInfinity",
                        json!({ "cameraId": tr.id.0, "channel": ch.channel_id_str(), "pre": mode.id() }),
                    ));
                    ui.close();
                }
            }
        });
        ui.menu_button("Post-Infinity", |ui| {
            for mode in InfinityMode::ALL {
                if ui.selectable_label(post_inf == mode, mode.label()).clicked() && !tr.locked {
                    res.stop = true;
                    res.actions.push((
                        "animation.camera.setChannelInfinity",
                        json!({ "cameraId": tr.id.0, "channel": ch.channel_id_str(), "post": mode.id() }),
                    ));
                    ui.close();
                }
            }
        });
    });
}

fn paint_maya_outliner(
    ui: &mut egui::Ui,
    t: &Tokens,
    outliner_rect: Rect,
    params: &CameraGraphParams<'_>,
    selection: &mut TimelineSelection,
    cam_ui: &mut CameraUiState<'_>,
    res: &mut CameraMenuResult,
) {
    ui.painter().rect_filled(outliner_rect, CornerRadius::ZERO, t.card);
    ui.painter().line_segment([outliner_rect.right_top(), outliner_rect.right_bottom()], Stroke::new(1.0, t.card_border));

    let cur = params.tl.current.min(params.tl.duration.max(1) - 1);
    let tracks: Vec<&CameraTrack> = params
        .doc
        .and_then(|d| d.cameras.as_ref())
        .map(|r| r.tracks.iter().collect())
        .filter(|v: &Vec<&CameraTrack>| !v.is_empty())
        .or_else(|| params.cam.map(|c| vec![c]))
        .unwrap_or_default();

    ui.scope_builder(egui::UiBuilder::new().max_rect(outliner_rect.shrink2(vec2(3.0, 2.0))), |ui| {
        egui::ScrollArea::vertical().id_salt(egui::Id::unique("cg-maya-outliner")).auto_shrink([false, false]).show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 1.0;
            let has_cams = !tracks.is_empty();
            if has_cams {
                ui.label(RichText::new("CAMERA").size(9.5).strong().monospace().color(t.text_dim));
                let active_id = params.cam.map(|c| c.id);
                for tr in tracks {
                    let is_act = active_id == Some(tr.id);
                    let collapsed = cam_ui.graph.collapsed_cameras.contains(&tr.id.0);
                    paint_outliner_camera_row(ui, t, tr, cur, is_act, collapsed, cam_ui, res);
                    if !collapsed {
                        let locks = locks_for_cam(params.locks_by_cam, tr.id.0);
                        for ch in GraphChannel::ALL {
                            if tr.channel_track(ch.to_transform_channel()).is_none() {
                                continue;
                            }
                            paint_outliner_channel_row(
                                ui,
                                t,
                                OutlinerCam { tr, cur, is_active: is_act, locks },
                                ch,
                                selection,
                                cam_ui.graph,
                                res,
                            );
                        }
                        let fx_keyed = keyed_fx_channels(tr);
                        for &fx_ch in &fx_keyed {
                            paint_outliner_fx_channel_row(ui, t, tr, cur, is_act, fx_ch, &fx_keyed, cam_ui.graph, res);
                        }
                    }
                }
            }
            let has_layers = timeline_layer_graph::paint_layers_outliner_section(ui, t, params.doc, cur as u32, cam_ui.graph, res);
            if !has_cams && !has_layers {
                ui.weak("No cameras");
            }
        });
    });
}

fn paint_yellow_playhead_head(painter: &egui::Painter, ruler_rect: Rect, cur_x: f32, p: f32) {
    if !(ruler_rect.left() - 6.0..=ruler_rect.right() + 6.0).contains(&cur_x) {
        return;
    }
    let half_w = 5.5_f32.min(p.max(9.0) * 0.45).max(3.5);
    let top_y = (ruler_rect.bottom() - 8.0).max(ruler_rect.top() + 2.0);
    painter.with_clip_rect(ruler_rect).add(egui::Shape::convex_polygon(
        vec![pos2(cur_x - half_w, top_y), pos2(cur_x + half_w, top_y), pos2(cur_x, ruler_rect.bottom())],
        PLAYHEAD_YELLOW,
        Stroke::NONE,
    ));
}

pub(super) struct GraphRulerScroll<'a> {
    pub(super) scroll_x: &'a mut f32,
    pub(super) max_sx: f32,
    pub(super) zoom_scroll_changed: &'a mut bool,
}

fn paint_graph_ruler(
    ui: &mut egui::Ui,
    t: &Tokens,
    tl: &Timeline,
    ruler_rect: Rect,
    scroll: &mut GraphRulerScroll<'_>,
    p: f32,
    res: &mut CameraMenuResult,
) {
    let len = tl.duration.max(1);
    let cur = tl.current.min(len - 1);
    let cur_sx = timeline_ruler::clamp_render_scroll_x(*scroll.scroll_x, scroll.max_sx);
    let content_x0 = ruler_rect.left() - cur_sx;
    timeline_ruler::paint_adaptive_ruler(
        ui.painter(),
        t,
        &timeline_ruler::RulerPaintParams {
            ruler_rect,
            content_x0,
            p,
            fps: tl.fps,
            len,
            cur,
            work_start: tl.work_start,
            work_end: tl.work_end,
            draw_playhead_head: false,
        },
    );
    let cur_x = content_x0 + (cur as f32 + 0.5) * p;
    paint_yellow_playhead_head(ui.painter(), ruler_rect, cur_x, p);

    let resp = ui.interact(ruler_rect, egui::Id::unique("cg-adaptive-ruler"), Sense::click_and_drag());
    if resp.hovered() || resp.dragged() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
    }
    if resp.is_pointer_button_down_on() || resp.clicked() || resp.dragged() {
        res.stop = true;
        if let Some(pos) = resp.interact_pointer_pos().or_else(|| ui.input(|i| i.pointer.interact_pos().or_else(|| i.pointer.latest_pos()))) {
            let is_drag = resp.dragged() && !resp.clicked();
            let dt = ui.input(|i| i.unstable_dt);
            let (target, edge_sx) = timeline_ruler::scrub_frame_with_edge_scroll(timeline_ruler::ScrubEdgeParams {
                pointer_x: pos.x,
                vis_left: ruler_rect.left(),
                vis_right: ruler_rect.right(),
                scroll_x: cur_sx,
                max_scroll_x: scroll.max_sx,
                pitch: p,
                duration: len,
                dt,
            });
            if is_drag && let Some(new_sx) = edge_sx {
                *scroll.scroll_x = new_sx;
                *scroll.zoom_scroll_changed = true;
                ui.ctx().request_repaint();
            }
            if target != cur || resp.clicked() || resp.drag_started() {
                res.scrubbed_frame = Some(target);
                res.scrub_is_drag = is_drag;
            }
            if target != cur {
                res.actions.push(("timeline.setFrame", json!({ "frame": target })));
            }
        }
    }
}

fn apply_pending_fit(
    params: &mut CameraGraphParams<'_>,
    plot_rect: Rect,
    graph: &mut CameraGraphState,
) {
    let Some(req) = graph.pending_fit.take() else { return };
    let len = params.tl.duration.max(1);
    let is_layer = graph.target_mode == GraphTargetMode::Layer;
    let is_fx = !is_layer && graph.fx_graph.active_channel.is_some();
    let has_sel = if is_layer {
        !graph.layer_graph.selected_keys.is_empty()
    } else if is_fx {
        !graph.fx_graph.selected_keys.is_empty()
    } else {
        !graph.selected_cam_keys.is_empty()
    };
    let use_sel = match req {
        GraphFitRequest::All => false,
        GraphFitRequest::Selected | GraphFitRequest::Auto => has_sel,
    };
    graph.y_frame_selected = use_sel;
    if let Some(key) = graph.active_y_view_key(params.cam.map(|c| c.id.0)) {
        graph.reset_y_view(&key);
    } else {
        graph.y_zoom = 1.0;
        graph.y_pan = 0.0;
    }
    let bounds = if is_layer {
        timeline_layer_graph::compute_layer_fit_bounds(params.doc, params.tl, graph, use_sel)
    } else if is_fx {
        params.cam.and_then(|c| {
            if use_sel {
                let a = graph.fx_graph.selected_keys.iter().map(|&(_, f)| f).min()? as usize;
                let b = graph.fx_graph.selected_keys.iter().map(|&(_, f)| f).max()? as usize;
                Some((a, b.max(a + 1)))
            } else {
                let mut lo = usize::MAX;
                let mut hi = 0usize;
                for &ch in &graph.fx_graph.visible_channels {
                    if let Some(tr) = c.fx_track(ch)
                        && let (Some(f0), Some(f1)) = (tr.keys.first(), tr.keys.last())
                    {
                        lo = lo.min(f0.frame as usize);
                        hi = hi.max(f1.frame as usize);
                    }
                }
                (lo != usize::MAX).then_some((lo, hi.max(lo + 1)))
            }
        })
    } else if use_sel {
        let lo = graph.selected_cam_keys.iter().map(|&(_, f)| f as usize).min();
        let hi = graph.selected_cam_keys.iter().map(|&(_, f)| f as usize).max();
        lo.zip(hi).map(|(a, b)| (a, b.max(a + 1)))
    } else if let Some(c) = params.cam {
        let mut lo = usize::MAX;
        let mut hi = 0usize;
        for ch in GraphChannel::ALL {
            if !graph.visible[ch as usize] {
                continue;
            }
            if let Some(tr) = cam_channel_track(c, ch)
                && let (Some(f0), Some(f1)) = (tr.keys.first(), tr.keys.last())
            {
                lo = lo.min(f0.frame as usize);
                hi = hi.max(f1.frame as usize);
            }
        }
        if lo != usize::MAX {
            Some((lo, hi.max(lo + 1)))
        } else {
            Some((0, len.saturating_sub(1)))
        }
    } else {
        Some((0, len.saturating_sub(1)))
    };
    if let Some((a, b)) = bounds {
        let span = (b.saturating_sub(a) + 2).max(4) as f32;
        let fitted = timeline_ruler::clamp_pitch_range((plot_rect.width() * 0.88) / span, timeline_ruler::MIN_TIMELINE_PITCH, params.max_pitch, *params.pitch);
        *params.pitch = fitted;
        let left_pad = plot_rect.width() * 0.06;
        *params.scroll_x = ((a as f32 * fitted) - left_pad).max(0.0);
        *params.zoom_scroll_changed = true;
    }
}

struct GraphNavCtx<'a> {
    pitch: &'a mut f32,
    max_pitch: f32,
    scroll_x: &'a mut f32,
    max_sx: f32,
    zoom_scroll_changed: &'a mut bool,
    cam_id: Option<u64>,
}

fn consume_alt_wheel_y(ui: &egui::Ui) -> f32 {
    ui.input_mut(|i| {
        let mut dy = 0.0_f32;
        i.events.retain(|ev| match ev {
            egui::Event::MouseWheel { unit, delta, .. } => {
                let scale = match unit {
                    egui::MouseWheelUnit::Line => 1.0,
                    egui::MouseWheelUnit::Page => 4.0,
                    egui::MouseWheelUnit::Point => 0.04,
                };
                dy += (delta.y + delta.x) * scale;
                false
            }
            _ => true,
        });
        i.smooth_scroll_delta = Vec2::ZERO;
        dy
    })
}

fn handle_graph_navigation(
    ui: &egui::Ui,
    plot_rect: Rect,
    nav: &mut GraphNavCtx<'_>,
    graph: &mut CameraGraphState,
) {
    let hover = ui.input(|i| i.pointer.hover_pos());
    if !hover.is_some_and(|p| plot_rect.contains(p)) {
        return;
    }
    let cur_sx = timeline_ruler::clamp_render_scroll_x(*nav.scroll_x, nav.max_sx);
    if let Some((factor, pointer)) = timeline_ruler::consume_ctrl_zoom_factor(ui, plot_rect) {
        if (factor - 1.0).abs() > 1e-4 {
            let old_p = *nav.pitch;
            let new_p = timeline_ruler::clamp_pitch_range(old_p * factor, timeline_ruler::MIN_TIMELINE_PITCH, nav.max_pitch, old_p);
            if (new_p - old_p).abs() > 1e-4 {
                *nav.pitch = new_p;
                *nav.scroll_x = timeline_ruler::zoom_around_x(old_p, new_p, cur_sx, pointer.x - plot_rect.left());
                *nav.zoom_scroll_changed = true;
            }
        }
    } else if ui.input(|i| i.modifiers.shift && !i.modifiers.ctrl && !i.modifiers.command && !i.modifiers.alt) {
        let dx = timeline_ruler::consume_shift_wheel_x(ui);
        if dx.abs() > 0.01 {
            *nav.scroll_x = (cur_sx - dx).max(0.0);
            *nav.zoom_scroll_changed = true;
        }
    } else if ui.input(|i| i.modifiers.alt && !i.modifiers.ctrl && !i.modifiers.command) {
        let dy = consume_alt_wheel_y(ui);
        if dy.abs() > 1e-3 {
            let factor = 1.15_f32.powf(dy.clamp(-6.0, 6.0));
            if let Some(key) = graph.active_y_view_key(nav.cam_id) {
                let (yz, yp) = graph.y_view_for(&key);
                graph.set_y_view(key, yz * factor, yp);
            } else {
                graph.y_zoom = (graph.y_zoom * factor).clamp(0.1, 20.0);
            }
        }
    }
    let (mid_down, delta) = ui.input(|i| (i.pointer.button_down(egui::PointerButton::Middle), i.pointer.delta()));
    if mid_down && (delta.x.abs() > 0.0 || delta.y.abs() > 0.0) {
        if delta.x.abs() > 0.0 {
            *nav.scroll_x = (cur_sx - delta.x).max(0.0);
            *nav.zoom_scroll_changed = true;
        }
        let h = (plot_rect.height() - 2.0 * GRAPH_PAD_Y).max(1.0);
        if let Some(key) = graph.active_y_view_key(nav.cam_id) {
            let (yz, yp) = graph.y_view_for(&key);
            graph.set_y_view(key, yz, yp + (delta.y / h) / yz.max(0.1));
        } else {
            graph.y_pan = (graph.y_pan + (delta.y / h) / graph.y_zoom.max(0.1)).clamp(-25.0, 25.0);
        }
        ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
    }
}

fn build_preview_channel_points(
    cam: &CameraTrack,
    ch: GraphChannel,
    drag: Option<&GraphKeyDrag>,
    retime: Option<(&RetimePreviewCtx<'_>, &BTreeSet<(CameraTransformChannelId, u32)>)>,
    len: usize,
) -> Vec<ChannelPoint> {
    let mut pts = channel_points_from_track(cam_channel_track(cam, ch).as_ref());
    if let Some(kd) = drag.filter(|d| d.camera_id == cam.id.0 && (d.frame_delta != 0 || d.value_delta.abs() > 1e-5)) {
        let max_f = (len.max(1) - 1) as i64;
        for pt in &mut pts {
            if !kd.items.contains(&(ch, pt.frame)) {
                continue;
            }
            pt.frame = (i64::from(pt.frame) + i64::from(kd.frame_delta)).clamp(0, max_f) as u32;
            if kd.channel == ch {
                pt.val = ch.clamp_val(pt.val + kd.value_delta);
            }
        }
        pts.sort_by_key(|p| p.frame);
        return pts;
    }
    if let Some((rctx, selected)) = retime
        && !cam.locked
    {
        let tid = ch.to_transform_channel();
        let max_f = len.saturating_sub(1) as u32;
        let (_, lo, hi) = ch.bounds();
        for pt in &mut pts {
            if selected.contains(&(tid, pt.frame)) {
                pt.frame = compute_retime_frame(pt.frame, rctx.drag, rctx.content_x0, rctx.p, max_f);
                if rctx.drag.single_channel && !rctx.locked {
                    pt.val = compute_retime_val(pt.val, rctx.drag, rctx.scale, lo, hi);
                }
            }
        }
        pts.sort_by_key(|p| p.frame);
    }
    pts
}

#[allow(clippy::too_many_arguments)]
fn paint_graph_grid_and_axes(
    painter: &egui::Painter,
    t: &Tokens,
    plot_rect: Rect,
    scale: ChannelScale,
    ch: GraphChannel,
    content_x0: f32,
    p: f32,
    fps: f32,
    len: usize,
    cur: usize,
) {
    painter.rect_filled(plot_rect, CornerRadius::ZERO, t.chrome);
    let grid_stroke = Stroke::new(1.0, t.card_border.gamma_multiply(0.55));
    let step_val = (scale.max_v - scale.min_v).abs() * 0.25;
    for step in 0..=4 {
        let frac = step as f32 / 4.0;
        let y = plot_rect.top() + GRAPH_PAD_Y + frac * (plot_rect.height() - 2.0 * GRAPH_PAD_Y).max(1.0);
        painter.line_segment([pos2(plot_rect.left(), y), pos2(plot_rect.right(), y)], grid_stroke);
        let val = scale.val_of(y);
        let txt = format_graph_axis_val(val, step_val, ch.unit());
        painter.text(pos2(plot_rect.left() + 4.0, y - 2.0), Align2::LEFT_BOTTOM, txt, FontId::monospace(9.0), t.text_dim);
    }
    timeline_ruler::paint_adaptive_grid(painter, t, plot_rect, content_x0, p, fps, 0..=len.saturating_sub(1));
    let ph_x = content_x0 + (cur as f32 + 0.5) * p;
    if (plot_rect.left()..=plot_rect.right()).contains(&ph_x) {
        painter.line_segment([pos2(ph_x, plot_rect.top()), pos2(ph_x, plot_rect.bottom())], Stroke::new(1.6, PLAYHEAD_YELLOW));
    }
}

pub(super) fn paint_key_marker(painter: &egui::Painter, t: &Tokens, center: Pos2, sel: bool, active: bool, breakdown: bool, col: Color32) {
    let fill = if sel { t.accent_text } else if breakdown { BREAKDOWN_GREEN } else { col };
    let r = if sel { 5.2 } else if active { 4.2 } else { 3.2 };
    if breakdown {
        let pts = vec![
            pos2(center.x, center.y - r),
            pos2(center.x + r, center.y),
            pos2(center.x, center.y + r),
            pos2(center.x - r, center.y),
        ];
        painter.add(egui::Shape::convex_polygon(pts, fill, Stroke::new(1.0, t.card)));
    } else {
        painter.circle_filled(center, r, fill);
        painter.circle_stroke(center, r, Stroke::new(1.0, t.card));
    }
}

fn is_preview_key_selected(kf: u32, ch: GraphChannel, cctx: &CurvePaintCtx<'_>) -> bool {
    if let Some(rb) = cctx.retime_drag.filter(|_| !cctx.cam.locked) {
        let tid = ch.to_transform_channel();
        let max_f = cctx.len.saturating_sub(1) as u32;
        return cctx
            .selected_cam_keys
            .iter()
            .any(|&(c, orig)| c == tid && compute_retime_frame(orig, rb, cctx.content_x0, cctx.p, max_f) == kf);
    }
    if let Some(kd) = cctx.key_drag.filter(|d| d.camera_id == cctx.cam.id.0 && d.frame_delta != 0) {
        let max_f = (cctx.len.max(1) - 1) as i64;
        if kd.items.iter().any(|&(ich, orig)| ich == ch && (i64::from(orig) + i64::from(kd.frame_delta)).clamp(0, max_f) as u32 == kf) {
            return true;
        }
    }
    cctx.selected_cam_keys.contains(&(ch.to_transform_channel(), kf))
}

struct CurvePaintCtx<'a> {
    t: &'a Tokens,
    cam: &'a CameraTrack,
    content_x0: f32,
    p: f32,
    first_vis: usize,
    last_vis: usize,
    len: usize,
    selected_cam_keys: &'a BTreeSet<(CameraTransformChannelId, u32)>,
    key_drag: Option<&'a GraphKeyDrag>,
    retime_drag: Option<&'a RetimeBoxDrag>,
    bezier_drag: Option<BezierHandleDrag>,
}

fn paint_channel_curves(
    painter: &egui::Painter,
    pts: &[ChannelPoint],
    ch: GraphChannel,
    scale: ChannelScale,
    cctx: &CurvePaintCtx<'_>,
    active: bool,
    pts_scratch: &mut Vec<Pos2>,
) {
    let col = if active { ch.color() } else { ch.color().gamma_multiply(0.58) };
    let width = if active { 2.0 } else { 1.35 };
    if let Some(tr) = cam_channel_track(cctx.cam, ch) {
        paint_infinity_dashed_preview(
            painter,
            &tr,
            scale,
            cctx.content_x0,
            cctx.p,
            cctx.first_vis,
            cctx.last_vis,
            ch.bounds(),
            ch.is_log_space(),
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
        let interp = effective_point_interp(cctx.cam.id.0, a, ch, cctx.bezier_drag);
        if interp == CameraInterp::Hold {
            let ya = scale.y_of(a.val);
            let yb = scale.y_of(b.val);
            painter.line_segment([pos2(x0, ya), pos2(x1, ya)], Stroke::new(width, col));
            painter.line_segment([pos2(x1, ya), pos2(x1, yb)], Stroke::new(1.0, col.gamma_multiply(0.65)));
            continue;
        }
        let eval_interp = if interp == CameraInterp::Auto {
            resolve_segment_bezier_cps(pts, seg_idx, interp, ch.is_log_space())
                .map_or(CameraInterp::EaseInOut, |(cp1, cp2)| CameraInterp::Bezier { cp1, cp2 })
        } else {
            interp
        };
        pts_scratch.clear();
        for s in 0..=CURVE_SUBSTEPS {
            let t_norm = s as f64 / CURVE_SUBSTEPS as f64;
            let u = eval_interp.eval_f64(t_norm);
            let val = ch.eval_segment(a.val, b.val, u);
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
        let sel = is_preview_key_selected(pt.frame, ch, cctx);
        paint_key_marker(painter, cctx.t, center, sel, active, pt.breakdown, col);
    }
}

#[derive(Clone, Copy)]
pub(super) struct BezierHandleVisual {
    pub(super) seg_idx: usize,
    pub(super) key_frame: u32,
    pub(super) cp1: [f32; 2],
    pub(super) cp2: [f32; 2],
    pub(super) p0: Pos2,
    pub(super) p1: Pos2,
    pub(super) h1: Pos2,
    pub(super) h2: Pos2,
}

struct HandleCollectCtx<'a> {
    cam_id: u64,
    content_x0: f32,
    p: f32,
    cur: usize,
    selected_cam_keys: &'a BTreeSet<(CameraTransformChannelId, u32)>,
    bezier_drag: Option<BezierHandleDrag>,
}

fn collect_active_bezier_handles(
    pts: &[ChannelPoint],
    ch: GraphChannel,
    scale: ChannelScale,
    hctx: &HandleCollectCtx<'_>,
) -> Vec<BezierHandleVisual> {
    let mut out = Vec::new();
    let tid = ch.to_transform_channel();
    let has_sel = hctx.selected_cam_keys.iter().any(|&(c, _)| c == tid);
    for (seg_idx, win) in pts.windows(2).enumerate() {
        let [a, b] = [win[0], win[1]];
        let show = if has_sel {
            hctx.selected_cam_keys.contains(&(tid, a.frame)) || hctx.selected_cam_keys.contains(&(tid, b.frame))
        } else {
            (a.frame as usize..=b.frame as usize).contains(&hctx.cur)
        };
        let dragged = hctx.bezier_drag.is_some_and(|d| d.key_frame == a.frame || d.paired_key_frame == Some(a.frame));
        if !show && !dragged {
            continue;
        }
        let interp = effective_point_interp(hctx.cam_id, a, ch, hctx.bezier_drag);
        let Some((cp1, cp2)) = resolve_segment_bezier_cps(pts, seg_idx, interp, ch.is_log_space()) else { continue };
        let x0 = hctx.content_x0 + (a.frame as f32 + 0.5) * hctx.p;
        let x1 = hctx.content_x0 + (b.frame as f32 + 0.5) * hctx.p;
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

pub(super) fn paint_bezier_handles(painter: &egui::Painter, t: &Tokens, col: Color32, handles: &[BezierHandleVisual]) {
    for hv in handles {
        painter.line_segment([hv.p0, hv.h1], Stroke::new(1.1, col.gamma_multiply(0.8)));
        painter.line_segment([hv.p1, hv.h2], Stroke::new(1.1, col.gamma_multiply(0.8)));
        for hp in [hv.h1, hv.h2] {
            painter.circle_filled(hp, 4.0, t.card);
            painter.circle_stroke(hp, 4.0, Stroke::new(1.4, col));
        }
    }
}

fn build_paired_bezier_drag(
    cam_id: u64,
    pts: &[ChannelPoint],
    ch: GraphChannel,
    hv: &BezierHandleVisual,
    handle_idx: u8,
) -> BezierHandleDrag {
    let paired = if handle_idx == 1 && hv.seg_idx > 0 {
        pts.get(hv.seg_idx - 1).and_then(|prev| {
            resolve_segment_bezier_cps(pts, hv.seg_idx - 1, prev.interp, ch.is_log_space())
                .map(|(cp1, cp2)| (prev.frame, cp1, cp2))
        })
    } else if handle_idx == 2 && hv.seg_idx + 2 < pts.len() {
        pts.get(hv.seg_idx + 1).and_then(|next_k| {
            resolve_segment_bezier_cps(pts, hv.seg_idx + 1, next_k.interp, ch.is_log_space())
                .map(|(cp1, cp2)| (next_k.frame, cp1, cp2))
        })
    } else {
        None
    };
    BezierHandleDrag {
        camera_id: cam_id,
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

fn paired_segment_endpoints(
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

fn update_bezier_drag(
    pos: Pos2,
    handles: &[BezierHandleVisual],
    pts: &[ChannelPoint],
    scale: ChannelScale,
    content_x0: f32,
    p: f32,
    graph: &mut CameraGraphState,
) {
    let Some(mut bd) = graph.bezier_drag else { return };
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
        graph.bezier_drag = Some(bd);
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
        && let Some((pp0, pp1)) = paired_segment_endpoints(pf, handles, pts, scale, content_x0, p)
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
    graph.bezier_drag = Some(bd);
}

fn find_hit_key(
    pos: Pos2,
    cam: &CameraTrack,
    content_x0: f32,
    p: f32,
    scales: &[ChannelScale; 6],
    graph: &CameraGraphState,
) -> Option<(u32, GraphChannel)> {
    let active = graph.active_channel;
    for ch in std::iter::once(active).chain(GraphChannel::ALL.into_iter().filter(|&c| c != active)) {
        let idx = ch as usize;
        if !graph.visible[idx] {
            continue;
        }
        let Some(tr) = cam_channel_track(cam, ch) else { continue };
        if let Some(k) = tr.keys.iter().find(|k| {
            let pt = pos2(content_x0 + (k.frame as f32 + 0.5) * p, scales[idx].y_of(k.value));
            pos.distance(pt) <= KEY_HIT_PX
        }) {
            return Some((k.frame, ch));
        }
    }
    None
}

fn cam_selection_screen_box(
    cam: &CameraTrack,
    scales: &[ChannelScale; 6],
    content_x0: f32,
    p: f32,
    graph: &CameraGraphState,
) -> Option<(Rect, bool, f32, f32, f32, f32)> {
    if graph.selected_cam_keys.len() < 2 {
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
    for &(tid, f) in &graph.selected_cam_keys {
        let gch = GraphChannel::from_transform_channel(tid);
        let Some(k) = cam_channel_track(cam, gch).and_then(|tr| tr.key_at(f).copied()) else { continue };
        let x = content_x0 + (f as f32 + 0.5) * p;
        let y = scales[gch as usize].y_of(k.value);
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
        min_f = min_f.min(f as f32);
        max_f = max_f.max(f as f32);
        min_v = min_v.min(k.value);
        max_v = max_v.max(k.value);
        chs.insert(tid);
    }
    if !min_x.is_finite() {
        return None;
    }
    let r = Rect::from_min_max(pos2(min_x - 6.0, min_y - 6.0), pos2(max_x + 6.0, max_y + 6.0));
    Some((r, chs.len() == 1, min_f, max_f, min_v, max_v))
}

fn commit_cam_retime_box(
    drag: RetimeBoxDrag,
    ictx: &GraphInteractCtx<'_>,
    selection: &mut TimelineSelection,
    graph: &mut CameraGraphState,
    res: &mut CameraMenuResult,
) {
    if ictx.cam.locked {
        return;
    }
    let max_f = ictx.len.saturating_sub(1) as u32;
    let mut by_ch: BTreeMap<CameraTransformChannelId, Vec<Value>> = BTreeMap::new();
    let mut new_sel = BTreeSet::new();
    for &(tid, f) in &graph.selected_cam_keys {
        let gch = GraphChannel::from_transform_channel(tid);
        let Some(k) = cam_channel_track(ictx.cam, gch).and_then(|tr| tr.key_at(f).copied()) else { continue };
        let nf = compute_retime_frame(f, &drag, ictx.content_x0, ictx.p, max_f);
        let (_, lo, hi) = gch.bounds();
        let nv = if drag.single_channel && !gch.is_locked(ictx.locks) {
            compute_retime_val(k.value, &drag, ictx.scales[gch as usize], lo, hi)
        } else {
            k.value
        };
        new_sel.insert((tid, nf));
        by_ch.entry(tid).or_default().push(json!({ "origFrame": f, "newFrame": nf, "value": nv }));
    }
    let items: Vec<Value> = by_ch.into_iter().map(|(c, edits)| json!({ "channel": c.id(), "edits": edits })).collect();
    if !items.is_empty() {
        res.stop = true;
        graph.selected_cam_keys = new_sel;
        mirror_cam_selection_to_timeline(graph, selection);
        res.actions.push(("animation.camera.batchEditChannels", json!({ "cameraId": ictx.cam.id.0, "items": items, "slideBreakdowns": true })));
    }
}

struct GraphInteractCtx<'a> {
    plot_rect: Rect,
    cam: &'a CameraTrack,
    content_x0: f32,
    p: f32,
    len: usize,
    cur: usize,
    scales: &'a [ChannelScale; 6],
    handles: &'a [BezierHandleVisual],
    active_pts: &'a [ChannelPoint],
    locks: CameraChannelLocks,
    sel_box: Option<(Rect, bool, f32, f32, f32, f32)>,
}

fn handle_graph_drag_start(
    ui: &egui::Ui,
    pos: Pos2,
    ictx: &GraphInteractCtx<'_>,
    selection: &mut TimelineSelection,
    cam_ui: &mut CameraUiState<'_>,
) {
    let cam = ictx.cam;
    for hv in ictx.handles {
        if pos.distance(hv.h1) <= HANDLE_HIT_PX {
            cam_ui.graph.bezier_drag = Some(build_paired_bezier_drag(cam.id.0, ictx.active_pts, cam_ui.graph.active_channel, hv, 1));
            cam_ui.graph.box_select = None;
            return;
        }
        if pos.distance(hv.h2) <= HANDLE_HIT_PX {
            cam_ui.graph.bezier_drag = Some(build_paired_bezier_drag(cam.id.0, ictx.active_pts, cam_ui.graph.active_channel, hv, 2));
            cam_ui.graph.box_select = None;
            return;
        }
    }
    if !cam.locked && let Some((kf, ch)) = find_hit_key(pos, cam, ictx.content_x0, ictx.p, ictx.scales, cam_ui.graph) {
        cam_ui.graph.active_channel = ch;
        let tid = ch.to_transform_channel();
        let ctrl = ui.input(|i| i.modifiers.ctrl || i.modifiers.command);
        if !cam_ui.graph.selected_cam_keys.contains(&(tid, kf)) {
            if !ctrl {
                cam_ui.graph.selected_cam_keys.clear();
            }
            cam_ui.graph.selected_cam_keys.insert((tid, kf));
            *cam_ui.key_anchor = Some(kf as usize);
            mirror_cam_selection_to_timeline(cam_ui.graph, selection);
        }
        let items: Vec<(GraphChannel, u32)> = cam_ui
            .graph
            .selected_cam_keys
            .iter()
            .map(|&(c, f)| (GraphChannel::from_transform_channel(c), f))
            .collect();
        let start_val = cam_channel_track(cam, ch).and_then(|tr| tr.key_at(kf).map(|k| k.value)).unwrap_or(0.0);
        let ch_scale = ictx.scales[ch as usize];
        cam_ui.graph.key_drag = Some(GraphKeyDrag {
            camera_id: cam.id.0,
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
        cam_ui.graph.box_select = None;
        return;
    }
    if !cam.locked
        && let Some((sr, single, min_f, max_f, min_v, max_v)) = ictx.sel_box
        && let Some(edge) = hit_test_retime_box_edge(pos, sr, single)
    {
        let locked_scale = single.then(|| {
            let target_ch = cam_ui
                .graph
                .selected_cam_keys
                .iter()
                .next()
                .map(|&(tid, _)| GraphChannel::from_transform_channel(tid))
                .unwrap_or(cam_ui.graph.active_channel);
            let sc = ictx.scales[target_ch as usize];
            (sc.min_v, sc.max_v)
        });
        cam_ui.graph.retime_box_drag = Some(RetimeBoxDrag {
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
        cam_ui.graph.box_select = None;
        return;
    }
    let ph_x = ictx.content_x0 + (ictx.cur as f32 + 0.5) * ictx.p;
    if (pos.x - ph_x).abs() <= PLAYHEAD_HIT_PX {
        cam_ui.graph.playhead_drag = true;
        cam_ui.graph.box_select = None;
        return;
    }
    cam_ui.graph.box_select = Some((pos, pos));
}

fn update_key_drag(
    ui: &egui::Ui,
    pos: Pos2,
    ictx: &GraphInteractCtx<'_>,
    graph: &mut CameraGraphState,
    res: &mut CameraMenuResult,
) {
    let Some(mut kd) = graph.key_drag.take() else { return };
    let delta = pos - kd.start_pos;
    if ui.input(|i| i.modifiers.shift) {
        if kd.axis_lock == KeyDragAxisLock::Free && delta.length() > 4.0 {
            kd.axis_lock = if delta.x.abs() >= delta.y.abs() { KeyDragAxisLock::Horizontal } else { KeyDragAxisLock::Vertical };
        }
    } else {
        kd.axis_lock = KeyDragAxisLock::Free;
    }
    kd.frame_delta = if kd.axis_lock == KeyDragAxisLock::Vertical { 0 } else { (delta.x / ictx.p).round() as i32 };
    let scale = ChannelScale {
        min_v: kd.locked_scale.0,
        max_v: kd.locked_scale.1,
        rect: ictx.scales[kd.channel as usize].rect,
    };
    let val_span = scale.span();
    let plot_h = (scale.rect.height() - 2.0 * GRAPH_PAD_Y).max(1.0);
    kd.value_delta = if kd.axis_lock == KeyDragAxisLock::Horizontal || kd.channel.is_locked(ictx.locks) {
        0.0
    } else {
        -(delta.y / plot_h) * val_span
    };
    if kd.frame_delta != 0 || kd.value_delta.abs() > 1e-4 {
        kd.moved = true;
    }
    let max_f = (ictx.len.max(1) - 1) as i64;
    let target_frame = (i64::from(kd.grab_frame) + i64::from(kd.frame_delta)).clamp(0, max_f) as usize;
    let show_f = target_frame + 1;
    let show_v = kd.channel.clamp_val(kd.start_val + kd.value_delta);
    if kd.channel.is_depth() {
        let mut dp = ictx.cam.multiplane.eval_depth_at(kd.grab_frame as usize);
        match kd.channel {
            GraphChannel::CamZ => dp.cam_z = show_v,
            GraphChannel::FocusZ => dp.focus_z = show_v,
            _ => {}
        }
        res.set_depth_free_preview = Some((ictx.cam.id.0, target_frame, dp));
    }
    let badge = if kd.channel == GraphChannel::Zoom {
        format!("F{show_f} | {}: {show_v:.2}{}", kd.channel.label(), kd.channel.unit())
    } else {
        format!("F{show_f} | {}: {show_v:.1}{}", kd.channel.label(), kd.channel.unit())
    };
    ui.painter().text(
        pos2(pos.x + 12.0, pos.y - 12.0),
        Align2::LEFT_BOTTOM,
        badge,
        FontId::monospace(10.0),
        PLAYHEAD_YELLOW,
    );
    graph.key_drag = Some(kd);
}

fn commit_key_drag(
    kd: GraphKeyDrag,
    cam: &CameraTrack,
    len: usize,
    locks: CameraChannelLocks,
    selection: &mut TimelineSelection,
    graph: &mut CameraGraphState,
    res: &mut CameraMenuResult,
) {
    if kd.channel.is_depth() {
        res.discard_depth_free_preview = true;
    }
    if !kd.moved {
        return;
    }
    let max_f = (len.max(1) - 1) as i64;
    let mut by_ch: BTreeMap<CameraTransformChannelId, Vec<Value>> = BTreeMap::new();
    let mut new_sel = BTreeSet::new();
    for (gch, orig_f) in kd.items {
        let Some(src) = cam_channel_track(cam, gch).and_then(|tr| tr.key_at(orig_f).copied()) else { continue };
        let nf = (i64::from(orig_f) + i64::from(kd.frame_delta)).clamp(0, max_f) as u32;
        let mut obj = serde_json::Map::new();
        obj.insert("origFrame".into(), json!(orig_f));
        obj.insert("newFrame".into(), json!(nf));
        if gch == kd.channel && !gch.is_locked(locks) && kd.value_delta.abs() > 1e-5 {
            let nv = gch.clamp_val(src.value + kd.value_delta);
            obj.insert("value".into(), json!(nv));
        }
        let tid = gch.to_transform_channel();
        by_ch.entry(tid).or_default().push(Value::Object(obj));
        new_sel.insert((tid, nf));
    }
    let items: Vec<Value> = by_ch.into_iter().map(|(c, edits)| json!({ "channel": c.id(), "edits": edits })).collect();
    if !items.is_empty() {
        res.stop = true;
        graph.selected_cam_keys = new_sel;
        mirror_cam_selection_to_timeline(graph, selection);
        res.actions.push(("animation.camera.batchEditChannels", json!({ "cameraId": cam.id.0, "items": items, "slideBreakdowns": true })));
    }
}

fn apply_graph_box_select(
    ui: &egui::Ui,
    box_rect: Rect,
    ictx: &GraphInteractCtx<'_>,
    graph: &mut CameraGraphState,
    selection: &mut TimelineSelection,
) {
    let mut hit_keys = BTreeSet::new();
    for ch in GraphChannel::ALL {
        let idx = ch as usize;
        if !graph.visible[idx] {
            continue;
        }
        let Some(tr) = cam_channel_track(ictx.cam, ch) else { continue };
        let tid = ch.to_transform_channel();
        for k in &tr.keys {
            let x = ictx.content_x0 + (k.frame as f32 + 0.5) * ictx.p;
            if box_rect.contains(pos2(x, ictx.scales[idx].y_of(k.value))) {
                hit_keys.insert((tid, k.frame));
            }
        }
    }
    let (ctrl, shift) = ui.input(|i| (i.modifiers.ctrl || i.modifiers.command, i.modifiers.shift));
    if shift {
        graph.selected_cam_keys.extend(hit_keys);
    } else if ctrl {
        for item in hit_keys {
            if !graph.selected_cam_keys.remove(&item) {
                graph.selected_cam_keys.insert(item);
            }
        }
    } else {
        graph.selected_cam_keys = hit_keys;
    }
    mirror_cam_selection_to_timeline(graph, selection);
}

fn handle_graph_drag_stop(
    ui: &egui::Ui,
    ictx: &GraphInteractCtx<'_>,
    selection: &mut TimelineSelection,
    graph: &mut CameraGraphState,
    res: &mut CameraMenuResult,
) {
    if let Some(rb) = graph.retime_box_drag.take() {
        commit_cam_retime_box(rb, ictx, selection, graph, res);
    } else if let Some(kd) = graph.key_drag.take() {
        commit_key_drag(kd, ictx.cam, ictx.len, ictx.locks, selection, graph, res);
    } else if let Some(bd) = graph.bezier_drag.take() {
        let mut edits = vec![json!({
            "origFrame": bd.key_frame,
            "newFrame": bd.key_frame,
            "interp": { "bezier": { "cp1": bd.cp1, "cp2": bd.cp2 } },
        })];
        if graph.unified_tangents && let Some(pf) = bd.paired_key_frame {
            edits.push(json!({
                "origFrame": pf,
                "newFrame": pf,
                "interp": { "bezier": { "cp1": bd.paired_cp1, "cp2": bd.paired_cp2 } },
            }));
        }
        res.stop = true;
        res.actions.push((
            "animation.camera.batchEditChannels",
            json!({ "cameraId": bd.camera_id, "items": [{ "channel": bd.channel.channel_id_str(), "edits": edits }] }),
        ));
    } else if graph.playhead_drag {
        graph.playhead_drag = false;
    } else if let Some((a, b)) = graph.box_select.take() {
        apply_graph_box_select(ui, Rect::from_two_pos(a, b), ictx, graph, selection);
    }
}

fn handle_graph_click(
    ui: &egui::Ui,
    pos: Pos2,
    ictx: &GraphInteractCtx<'_>,
    selection: &mut TimelineSelection,
    cam_ui: &mut CameraUiState<'_>,
    res: &mut CameraMenuResult,
) {
    if ui.input(|i| i.modifiers.alt) {
        let f = ((pos.x - ictx.content_x0) / ictx.p.max(1.0) - 0.5)
            .round()
            .clamp(0.0, ictx.len.saturating_sub(1) as f32) as u32;
        emit_cam_insert_key(ictx.cam, cam_ui.graph.active_channel, f, cam_ui.graph, res);
        return;
    }
    if let Some((kf, ch)) = find_hit_key(pos, ictx.cam, ictx.content_x0, ictx.p, ictx.scales, cam_ui.graph) {
        cam_ui.graph.active_channel = ch;
        let tid = ch.to_transform_channel();
        let ctrl = ui.input(|i| i.modifiers.ctrl || i.modifiers.command);
        if ui.input(|i| i.modifiers.shift) {
            let anchor = cam_ui.key_anchor.unwrap_or(kf as usize) as u32;
            let (lo, hi) = (anchor.min(kf), anchor.max(kf));
            if !ctrl {
                cam_ui.graph.selected_cam_keys.clear();
            }
            if let Some(tr) = cam_channel_track(ictx.cam, ch) {
                for k in &tr.keys {
                    if (lo..=hi).contains(&k.frame) {
                        cam_ui.graph.selected_cam_keys.insert((tid, k.frame));
                    }
                }
            }
            cam_ui.graph.selected_cam_keys.insert((tid, kf));
        } else if ctrl {
            if !cam_ui.graph.selected_cam_keys.remove(&(tid, kf)) {
                cam_ui.graph.selected_cam_keys.insert((tid, kf));
            }
            *cam_ui.key_anchor = Some(kf as usize);
        } else {
            cam_ui.graph.selected_cam_keys.clear();
            cam_ui.graph.selected_cam_keys.insert((tid, kf));
            *cam_ui.key_anchor = Some(kf as usize);
        }
        mirror_cam_selection_to_timeline(cam_ui.graph, selection);
    } else if !ui.input(|i| i.modifiers.ctrl || i.modifiers.command) {
        cam_ui.graph.selected_cam_keys.clear();
        mirror_cam_selection_to_timeline(cam_ui.graph, selection);
    }
}

fn handle_global_graph_shortcuts(
    ui: &egui::Ui,
    full: Rect,
    params: &CameraGraphParams<'_>,
    selection: &mut TimelineSelection,
    graph: &mut CameraGraphState,
    res: &mut CameraMenuResult,
) {
    let any_click = ui.input(|i| i.pointer.primary_pressed() || i.pointer.secondary_pressed());
    if any_click {
        let pos = ui.input(|i| i.pointer.interact_pos().or_else(|| i.pointer.latest_pos()));
        graph.has_focus = pos.is_some_and(|p| full.contains(p));
    }
    let full_hovered = ui.input(|i| i.pointer.hover_pos().is_some_and(|p| full.contains(p)));
    let text_focus = crate::shortcut_dispatch::Focus::of(ui.ctx()) == crate::shortcut_dispatch::Focus::Text;
    if text_focus || !(full_hovered || graph.has_focus) {
        return;
    }
    if ui.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::A)) {
        select_all_visible_graph_keys(params.doc, params.cam, graph, selection);
        return;
    }
    let cur = params.tl.current.min(params.tl.duration.max(1) - 1) as u32;
    if !ui.input(|i| i.modifiers.any()) && ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::I)) {
        if graph.target_mode == GraphTargetMode::Layer {
            timeline_layer_graph::emit_layer_insert_key_at(params.doc, cur, graph, res);
        } else if let Some(c) = params.cam {
            if let Some(fx_ch) = graph.fx_graph.active_channel {
                emit_fx_insert_key(c, fx_ch, cur, graph, res);
            } else {
                emit_cam_insert_key(c, graph.active_channel, cur, graph, res);
            }
        }
        return;
    }
    if ui.input(|i| i.key_pressed(egui::Key::Delete) || i.key_pressed(egui::Key::Backspace)) {
        if graph.target_mode == GraphTargetMode::Layer {
            timeline_layer_graph::emit_layer_batch_delete_from_doc(params.doc, graph, res);
        } else if let Some(c) = params.cam {
            if graph.fx_graph.active_channel.is_some() {
                emit_fx_batch_delete(c, graph, res);
            } else {
                emit_cam_batch_delete(c, graph, selection, res);
            }
        }
    }
}

fn apply_graph_playhead_follow(
    ui: &egui::Ui,
    params: &mut CameraGraphParams<'_>,
    plot_rect: Rect,
    graph: &CameraGraphState,
) {
    let len = params.tl.duration.max(1);
    let cur = params.tl.current.min(len - 1);
    let last_cur_id = egui::Id::unique(("cg-last-cur", params.show_ruler));
    let prev_cur = ui.ctx().data(|d| d.get_temp::<usize>(last_cur_id));
    ui.ctx().data_mut(|d| d.insert_temp(last_cur_id, cur));
    let any_drag = graph.playhead_drag
        || graph.key_drag.is_some()
        || graph.bezier_drag.is_some()
        || graph.retime_box_drag.is_some()
        || graph.layer_graph.has_active_drag()
        || graph.fx_graph.has_active_drag()
        || ui.input(|i| i.pointer.primary_down());
    if prev_cur.is_some_and(|p_cur| p_cur != cur) && !any_drag {
        let max_sx = ((len as f32 * *params.pitch) - plot_rect.width().max(1.0)).max(0.0);
        let cur_sx = timeline_ruler::clamp_render_scroll_x(*params.scroll_x, max_sx);
        if let Some(fx) = timeline_ruler::compute_follow_scroll_x(cur, *params.pitch, cur_sx, plot_rect.width(), max_sx) {
            *params.scroll_x = fx;
            *params.zoom_scroll_changed = true;
        }
    }
}

fn handle_graph_interaction(
    ui: &mut egui::Ui,
    t: &Tokens,
    ictx: &GraphInteractCtx<'_>,
    scroll: &mut GraphRulerScroll<'_>,
    selection: &mut TimelineSelection,
    cam_ui: &mut CameraUiState<'_>,
    res: &mut CameraMenuResult,
) {
    let any_active_drag = cam_ui.graph.key_drag.is_some()
        || cam_ui.graph.bezier_drag.is_some()
        || cam_ui.graph.box_select.is_some()
        || cam_ui.graph.retime_box_drag.is_some()
        || cam_ui.graph.playhead_drag;
    if any_active_drag && ui.ctx().input(|i| i.key_pressed(egui::Key::Escape)) {
        cam_ui.graph.key_drag = None;
        cam_ui.graph.bezier_drag = None;
        cam_ui.graph.box_select = None;
        cam_ui.graph.retime_box_drag = None;
        cam_ui.graph.playhead_drag = false;
        res.discard_depth_free_preview = true;
        return;
    }
    let cur_sx = timeline_ruler::clamp_render_scroll_x(*scroll.scroll_x, scroll.max_sx);
    let resp = ui.interact(ictx.plot_rect, egui::Id::unique("tl-cam-graph-plot"), Sense::click_and_drag());
    let ph_x = ictx.content_x0 + (ictx.cur as f32 + 0.5) * ictx.p;
    let no_other_drag = cam_ui.graph.key_drag.is_none()
        && cam_ui.graph.bezier_drag.is_none()
        && cam_ui.graph.box_select.is_none()
        && cam_ui.graph.retime_box_drag.is_none();
    if cam_ui.graph.playhead_drag
        || (no_other_drag && resp.hover_pos().is_some_and(|hp| (hp.x - ph_x).abs() <= PLAYHEAD_HIT_PX))
    {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
    }
    let pointer = resp
        .interact_pointer_pos()
        .or_else(|| ui.input(|i| i.pointer.interact_pos().or_else(|| i.pointer.latest_pos())));
    if resp.drag_started_by(egui::PointerButton::Primary)
        && let Some(pos) = ui.input(|i| i.pointer.press_origin()).or(pointer)
    {
        handle_graph_drag_start(ui, pos, ictx, selection, cam_ui);
    }
    if resp.dragged_by(egui::PointerButton::Primary)
        && let Some(pos) = pointer
    {
        if let Some(rb) = &mut cam_ui.graph.retime_box_drag {
            rb.current_pos = pos;
        } else if cam_ui.graph.bezier_drag.is_some() {
            let active_scale = ictx.scales[cam_ui.graph.active_channel as usize];
            update_bezier_drag(pos, ictx.handles, ictx.active_pts, active_scale, ictx.content_x0, ictx.p, cam_ui.graph);
        } else if cam_ui.graph.key_drag.is_some() {
            update_key_drag(ui, pos, ictx, cam_ui.graph, res);
        } else if cam_ui.graph.playhead_drag {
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
        } else if let Some((start, _)) = cam_ui.graph.box_select {
            cam_ui.graph.box_select = Some((start, pos));
        }
    }
    if let Some((a, b)) = cam_ui.graph.box_select {
        let box_rect = Rect::from_two_pos(a, b);
        ui.painter().with_clip_rect(ictx.plot_rect).rect_filled(box_rect, CornerRadius::ZERO, t.accent_soft.gamma_multiply(0.35));
        ui.painter().with_clip_rect(ictx.plot_rect).rect_stroke(box_rect, CornerRadius::ZERO, Stroke::new(1.0, t.accent), StrokeKind::Inside);
    }
    if resp.drag_stopped() {
        handle_graph_drag_stop(ui, ictx, selection, cam_ui.graph, res);
    }
    if resp.clicked() && let Some(pos) = pointer {
        handle_graph_click(ui, pos, ictx, selection, cam_ui, res);
    }
    let ctx_f_id = egui::Id::unique("cg-plot-ctx-frame");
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
        if ui.add_enabled(!ictx.cam.locked, egui::Button::new("Insert Key Here")).clicked() {
            emit_cam_insert_key(ictx.cam, cam_ui.graph.active_channel, ctx_f, cam_ui.graph, res);
            ui.close();
        }
        if ui.add_enabled(!ictx.cam.locked && !cam_ui.graph.selected_cam_keys.is_empty(), egui::Button::new("Delete Selected Key(s)")).clicked() {
            emit_cam_batch_delete(ictx.cam, cam_ui.graph, selection, res);
            ui.close();
        }
        ui.separator();
        ui.menu_button("Tangent", |ui| {
            for (lbl, preset) in [
                ("Auto", MayaTangentPreset::Auto),
                ("Flat", MayaTangentPreset::Flat),
                ("Linear", MayaTangentPreset::Linear),
                ("Stepped", MayaTangentPreset::Stepped),
                ("Spline", MayaTangentPreset::Spline),
            ] {
                if ui.button(lbl).clicked() {
                    apply_maya_tangent_preset(ictx.cam, ictx.cur, cam_ui.graph, preset, res);
                    ui.close();
                }
            }
        });
        ui.menu_button("Quick Ease", |ui| {
            for (lbl, cp1, cp2) in QUICK_EASE_PRESETS {
                if ui.button(lbl).clicked() {
                    apply_cam_interp_to_targets(ictx.cam, ictx.cur, cam_ui.graph, CameraInterp::Bezier { cp1, cp2 }, res);
                    ui.close();
                }
            }
        });
    });
}

fn ensure_valid_active_channel(cam: Option<&CameraTrack>, graph: &mut CameraGraphState) {
    let Some(c) = cam else { return };
    if cam_channel_track(c, graph.active_channel).is_none()
        && let Some(first_keyed) = GraphChannel::ALL.into_iter().find(|&ch| cam_channel_track(c, ch).is_some())
    {
        graph.active_channel = first_keyed;
        if !graph.visible[first_keyed as usize] {
            graph.visible[first_keyed as usize] = true;
        }
    }
}

fn build_all_channel_scales(
    cam: Option<&CameraTrack>,
    graph: &CameraGraphState,
    plot_rect: Rect,
) -> [ChannelScale; 6] {
    let cam_id = cam.map_or(0, |c| c.id.0);
    let mut scales = [
        channel_scale_points(cam_id, GraphChannel::X, &cam.map_or_else(Vec::new, |c| channel_points_from_track(cam_channel_track(c, GraphChannel::X).as_ref())), graph, plot_rect),
        channel_scale_points(cam_id, GraphChannel::Y, &cam.map_or_else(Vec::new, |c| channel_points_from_track(cam_channel_track(c, GraphChannel::Y).as_ref())), graph, plot_rect),
        channel_scale_points(cam_id, GraphChannel::Zoom, &cam.map_or_else(Vec::new, |c| channel_points_from_track(cam_channel_track(c, GraphChannel::Zoom).as_ref())), graph, plot_rect),
        channel_scale_points(cam_id, GraphChannel::Rotation, &cam.map_or_else(Vec::new, |c| channel_points_from_track(cam_channel_track(c, GraphChannel::Rotation).as_ref())), graph, plot_rect),
        channel_scale_points(cam_id, GraphChannel::CamZ, &cam.map_or_else(Vec::new, |c| channel_points_from_track(cam_channel_track(c, GraphChannel::CamZ).as_ref())), graph, plot_rect),
        channel_scale_points(cam_id, GraphChannel::FocusZ, &cam.map_or_else(Vec::new, |c| channel_points_from_track(cam_channel_track(c, GraphChannel::FocusZ).as_ref())), graph, plot_rect),
    ];
    if let Some(kd) = &graph.key_drag {
        scales[kd.channel as usize] = ChannelScale {
            min_v: kd.locked_scale.0,
            max_v: kd.locked_scale.1,
            rect: plot_rect,
        };
    }
    scales
}

pub(crate) fn paint_camera_graph_editor(
    ui: &mut egui::Ui,
    t: &Tokens,
    params: &mut CameraGraphParams<'_>,
    selection: &mut TimelineSelection,
    cam_ui: &mut CameraUiState<'_>,
    res: &mut CameraMenuResult,
) {
    let full = params.full_rect;
    if full.width() < 40.0 || full.height() < 40.0 {
        return;
    }
    timeline_layer_graph::sanitize_layer_graph_state(params.doc, params.cam.is_some(), cam_ui.graph);
    sanitize_fx_graph_state(params.cam, cam_ui.graph);
    ensure_valid_active_channel(params.cam, cam_ui.graph);
    sanitize_cam_selection(params.cam, cam_ui.graph, selection);
    handle_global_graph_shortcuts(ui, full, params, selection, cam_ui.graph, res);

    ui.set_clip_rect(full.intersect(ui.clip_rect()));
    let toolbar_h = if full.width() >= 980.0 { 26.0 } else { 50.0 };
    let toolbar_rect = Rect::from_min_max(full.min, pos2(full.right(), (full.top() + toolbar_h).min(full.bottom())));
    ui.scope_builder(egui::UiBuilder::new().max_rect(toolbar_rect), |ui| {
        ui.set_clip_rect(toolbar_rect.intersect(ui.clip_rect()));
        paint_top_toolbar(ui, t, params, selection, cam_ui.graph, res);
    });
    let bar_bottom = toolbar_rect.bottom();
    ui.painter().line_segment([pos2(full.left(), bar_bottom), pos2(full.right(), bar_bottom)], Stroke::new(1.0, t.card_border));

    let body_rect = Rect::from_min_max(pos2(full.left(), bar_bottom + 1.0), full.max);
    if body_rect.height() < 24.0 || body_rect.width() < 40.0 {
        return;
    }
    let outliner_w = params.outliner_w_override.unwrap_or(OUTLINER_W).min(body_rect.width() * 0.42);
    let outliner_rect = Rect::from_min_max(body_rect.min, pos2(body_rect.left() + outliner_w, body_rect.bottom()));
    let right_rect = Rect::from_min_max(pos2(outliner_rect.right(), body_rect.top()), body_rect.max);

    let (ruler_rect_opt, plot_rect) = if params.show_ruler {
        let rr = Rect::from_min_max(right_rect.min, pos2(right_rect.right(), (right_rect.top() + RULER_H).min(right_rect.bottom())));
        let pr = Rect::from_min_max(pos2(right_rect.left(), rr.bottom()), right_rect.max);
        (Some(rr), pr)
    } else {
        (None, right_rect)
    };
    let outliner_hdr_h = if params.show_ruler { RULER_H } else { 0.0 };
    if outliner_hdr_h > 0.0 {
        let hdr = Rect::from_min_size(outliner_rect.min, vec2(outliner_rect.width(), outliner_hdr_h));
        ui.painter().rect_filled(hdr, CornerRadius::ZERO, t.chrome);
        ui.painter().line_segment([hdr.left_bottom(), hdr.right_bottom()], Stroke::new(1.0, t.card_border));
        ui.painter().line_segment([hdr.right_top(), hdr.right_bottom()], Stroke::new(1.0, t.card_border));
        ui.painter().text(pos2(hdr.left() + 6.0, hdr.center().y), Align2::LEFT_CENTER, "GRAPH OUTLINER", FontId::monospace(9.5), t.text_dim);
    }
    let tree_rect = Rect::from_min_max(pos2(outliner_rect.left(), outliner_rect.top() + outliner_hdr_h), outliner_rect.max);
    paint_maya_outliner(ui, t, tree_rect, params, selection, cam_ui, res);
    ensure_valid_active_channel(params.cam, cam_ui.graph);

    let len = params.tl.duration.max(1);
    let cur = params.tl.current.min(len - 1);
    if plot_rect.height() >= 16.0 && plot_rect.width() >= 16.0 {
        cam_ui.graph.last_plot_rect = Some(plot_rect);
        apply_pending_fit(params, plot_rect, cam_ui.graph);
        let max_sx_before = ((len as f32 * *params.pitch) - plot_rect.width()).max(0.0);
        let mut nav = GraphNavCtx {
            pitch: params.pitch,
            max_pitch: params.max_pitch,
            scroll_x: params.scroll_x,
            max_sx: max_sx_before,
            zoom_scroll_changed: params.zoom_scroll_changed,
            cam_id: params.cam.map(|c| c.id.0),
        };
        handle_graph_navigation(ui, plot_rect, &mut nav, cam_ui.graph);
        apply_graph_playhead_follow(ui, params, plot_rect, cam_ui.graph);
    }
    let p = *params.pitch;
    let render_max_sx = ((len as f32 * p) - plot_rect.width().max(1.0)).max(0.0);
    if let Some(rr) = ruler_rect_opt {
        let mut ruler_scroll = GraphRulerScroll {
            scroll_x: params.scroll_x,
            max_sx: render_max_sx,
            zoom_scroll_changed: params.zoom_scroll_changed,
        };
        paint_graph_ruler(ui, t, params.tl, rr, &mut ruler_scroll, p, res);
    }
    let render_scroll_x = timeline_ruler::clamp_render_scroll_x(*params.scroll_x, render_max_sx);
    if plot_rect.height() < 16.0 || plot_rect.width() < 16.0 {
        return;
    }
    let content_x0 = plot_rect.left() - render_scroll_x;
    if cam_ui.graph.target_mode == GraphTargetMode::Layer {
        timeline_layer_graph::paint_and_interact_layer_graph_plot(
            ui,
            t,
            plot_rect,
            params,
            content_x0,
            p,
            render_max_sx,
            cam_ui.graph,
            res,
        );
        return;
    }
    if cam_ui.graph.fx_graph.active_channel.is_some() {
        paint_and_interact_fx_graph_plot(ui, t, plot_rect, params, content_x0, p, render_max_sx, cam_ui.graph, res);
        return;
    }
    let first_vis = (((plot_rect.left() - content_x0) / p).floor().max(0.0) as usize).min(len - 1);
    let last_vis = (((plot_rect.right() - content_x0) / p).ceil().max(0.0) as usize).min(len - 1);

    let scales = build_all_channel_scales(params.cam, cam_ui.graph, plot_rect);
    let active_ch = cam_ui.graph.active_channel;
    let painter = ui.painter().with_clip_rect(plot_rect);
    paint_graph_grid_and_axes(&painter, t, plot_rect, scales[active_ch as usize], active_ch, content_x0, p, params.tl.fps, len, cur);

    let Some(c) = params.cam else { return };
    let locks = locks_for_cam(params.locks_by_cam, c.id.0);
    let mut pts_scratch = std::mem::take(&mut cam_ui.graph.curve_pts_scratch);
    let curve_ctx = CurvePaintCtx {
        t,
        cam: c,
        content_x0,
        p,
        first_vis,
        last_vis,
        len,
        selected_cam_keys: &cam_ui.graph.selected_cam_keys,
        key_drag: cam_ui.graph.key_drag.as_ref(),
        retime_drag: cam_ui.graph.retime_box_drag.as_ref(),
        bezier_drag: cam_ui.graph.bezier_drag,
    };
    for ch in GraphChannel::ALL {
        let idx = ch as usize;
        if !cam_ui.graph.visible[idx] || ch == active_ch {
            continue;
        }
        let rctx = cam_ui.graph.retime_box_drag.as_ref().map(|drag| RetimePreviewCtx {
            drag,
            scale: scales[idx],
            content_x0,
            p,
            locked: ch.is_locked(locks),
        });
        let pts = build_preview_channel_points(
            c,
            ch,
            cam_ui.graph.key_drag.as_ref(),
            rctx.as_ref().map(|r| (r, &cam_ui.graph.selected_cam_keys)),
            len,
        );
        if !pts.is_empty() {
            paint_channel_curves(&painter, &pts, ch, scales[idx], &curve_ctx, false, &mut pts_scratch);
        }
    }
    let active_rctx = cam_ui.graph.retime_box_drag.as_ref().map(|drag| RetimePreviewCtx {
        drag,
        scale: scales[active_ch as usize],
        content_x0,
        p,
        locked: active_ch.is_locked(locks),
    });
    let active_pts = build_preview_channel_points(
        c,
        active_ch,
        cam_ui.graph.key_drag.as_ref(),
        active_rctx.as_ref().map(|r| (r, &cam_ui.graph.selected_cam_keys)),
        len,
    );
    if cam_ui.graph.visible[active_ch as usize] && !active_pts.is_empty() {
        paint_channel_curves(&painter, &active_pts, active_ch, scales[active_ch as usize], &curve_ctx, true, &mut pts_scratch);
    }
    cam_ui.graph.curve_pts_scratch = pts_scratch;

    let handles = if cam_ui.graph.visible[active_ch as usize] && !active_pts.is_empty() {
        let hctx = HandleCollectCtx {
            cam_id: c.id.0,
            content_x0,
            p,
            cur,
            selected_cam_keys: &cam_ui.graph.selected_cam_keys,
            bezier_drag: cam_ui.graph.bezier_drag,
        };
        collect_active_bezier_handles(&active_pts, active_ch, scales[active_ch as usize], &hctx)
    } else {
        Vec::new()
    };
    paint_bezier_handles(&painter, t, active_ch.color(), &handles);

    let sel_box = cam_selection_screen_box(c, &scales, content_x0, p, cam_ui.graph);
    if let Some((sr, single, _, _, _, _)) = sel_box {
        paint_retime_box_overlay(&painter, t, sr, single, cam_ui.graph.retime_box_drag.as_ref());
    }

    let locks = locks_for_cam(params.locks_by_cam, c.id.0);
    let ictx = GraphInteractCtx {
        plot_rect,
        cam: c,
        content_x0,
        p,
        len,
        cur,
        scales: &scales,
        handles: &handles,
        active_pts: &active_pts,
        locks,
        sel_box,
    };
    let mut interact_scroll = GraphRulerScroll {
        scroll_x: params.scroll_x,
        max_sx: render_max_sx,
        zoom_scroll_changed: params.zoom_scroll_changed,
    };
    handle_graph_interaction(ui, t, &ictx, &mut interact_scroll, selection, cam_ui, res);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_tangent_zero_overshoot_at_peaks_valleys_and_monotonic() {
        let keys = vec![
            CameraKey { frame: 0, x: 0.0, ..CameraKey::default() },
            CameraKey { frame: 10, x: 100.0, ..CameraKey::default() },
            CameraKey { frame: 20, x: 0.0, ..CameraKey::default() },
            CameraKey { frame: 30, x: 50.0, ..CameraKey::default() },
            CameraKey { frame: 40, x: 100.0, ..CameraKey::default() },
        ];
        // Peak at 10: seg 0->10 has flat start and flat peak end, never exceeding [0, 100].
        let seg0 = compute_auto_tangent_bezier(&keys, 0, GraphChannel::X);
        let seg1 = compute_auto_tangent_bezier(&keys, 1, GraphChannel::X);
        for seg in [seg0, seg1] {
            for s in 0..=20 {
                let u = seg.eval_f64(s as f64 / 20.0);
                assert!((-1e-5..=1.0 + 1e-5).contains(&u), "overshoot u={u}");
            }
        }
        // Valley at 20 -> monotonic climb 20->30->40: zero overshoot and smooth slope at 30.
        let seg2 = compute_auto_tangent_bezier(&keys, 2, GraphChannel::X);
        for s in 0..=20 {
            let u = seg2.eval_f64(s as f64 / 20.0);
            assert!((-1e-5..=1.0 + 1e-5).contains(&u), "overshoot u={u}");
        }
        assert_eq!(seg0, CameraInterp::Bezier { cp1: [0.33, 0.0], cp2: [0.67, 1.0] });
    }

    #[test]
    fn outliner_channel_isolation_ctrl_shift_and_parent_restore() {
        let mut g = CameraGraphState::default();
        assert_eq!(g.visible, [true; 6]);

        // Plain click isolates Y.
        apply_outliner_channel_click(&mut g, GraphChannel::Y, false, false);
        assert_eq!(g.visible, [false, true, false, false, false, false]);
        assert_eq!(g.active_channel, GraphChannel::Y);

        // Ctrl+Click adds FocusZ without hiding Y.
        apply_outliner_channel_click(&mut g, GraphChannel::FocusZ, true, false);
        assert_eq!(g.visible, [false, true, false, false, false, true]);
        assert_eq!(g.active_channel, GraphChannel::FocusZ);

        // Ctrl+Click toggles FocusZ off again.
        apply_outliner_channel_click(&mut g, GraphChannel::FocusZ, true, false);
        assert_eq!(g.visible, [false, true, false, false, false, false]);
        assert_eq!(g.active_channel, GraphChannel::Y);

        // Shift+Click from Y to CamZ selects [Y, Zoom, Rotation, CamZ].
        apply_outliner_channel_click(&mut g, GraphChannel::Y, false, false);
        apply_outliner_channel_click(&mut g, GraphChannel::CamZ, false, true);
        assert_eq!(g.visible, [false, true, true, true, true, false]);

        // Clicking parent camera restores all 6 channels.
        apply_outliner_camera_click(&mut g);
        assert_eq!(g.visible, [true; 6]);
    }

    #[test]
    fn depth_channels_metadata_and_json_fields() {
        assert!(GraphChannel::CamZ.is_depth());
        assert!(GraphChannel::FocusZ.is_depth());
        assert!(!GraphChannel::X.is_depth());
        assert!(!GraphChannel::Rotation.is_depth());

        assert_eq!(GraphChannel::CamZ.label(), "Cam Z");
        assert_eq!(GraphChannel::CamZ.outliner_label(), "Camera Z");
        assert_eq!(GraphChannel::CamZ.unit(), "z");
        assert_eq!(GraphChannel::CamZ.json_value_field(), "camZ");
        assert_eq!(GraphChannel::CamZ.json_interp_field(), "interpCamZ");
        assert_eq!(GraphChannel::CamZ.json_lock_field(), "lockCamZ");
        assert_eq!(GraphChannel::CamZ.default_half_span(), 300.0);

        assert_eq!(GraphChannel::FocusZ.label(), "Focus Z");
        assert_eq!(GraphChannel::FocusZ.outliner_label(), "Focus Z");
        assert_eq!(GraphChannel::FocusZ.unit(), "z");
        assert_eq!(GraphChannel::FocusZ.json_value_field(), "focusZ");
        assert_eq!(GraphChannel::FocusZ.json_interp_field(), "interpFocusZ");
        assert_eq!(GraphChannel::FocusZ.json_lock_field(), "lockFocusZ");
        assert_eq!(GraphChannel::FocusZ.default_half_span(), 300.0);
    }

    #[test]
    fn depth_channels_clamping_locks_and_auto_tangent() {
        // Clamping respects [-MAX_DEPTH_Z, MAX_DEPTH_Z] and maps non-finite to 0.0.
        for ch in GraphChannel::DEPTH {
            assert_eq!(ch.clamp_val(MAX_DEPTH_Z + 500.0), MAX_DEPTH_Z);
            assert_eq!(ch.clamp_val(-MAX_DEPTH_Z - 500.0), -MAX_DEPTH_Z);
            assert_eq!(ch.clamp_val(125.0), 125.0);
            assert_eq!(ch.clamp_val(f32::NAN), 0.0);
            assert_eq!(ch.clamp_val(f32::INFINITY), 0.0);
        }

        // Lock mapping isolates cam_z and focus_z accurately.
        let cam_z_lock = CameraChannelLocks { cam_z: true, ..CameraChannelLocks::default() };
        assert!(GraphChannel::CamZ.is_locked(cam_z_lock));
        assert!(!GraphChannel::FocusZ.is_locked(cam_z_lock));
        assert!(!GraphChannel::X.is_locked(cam_z_lock));

        let focus_z_lock = CameraChannelLocks { focus_z: true, ..CameraChannelLocks::default() };
        assert!(!GraphChannel::CamZ.is_locked(focus_z_lock));
        assert!(GraphChannel::FocusZ.is_locked(focus_z_lock));

        // Depth auto-tangent produces smooth, zero-overshoot curves on CamZ/FocusZ.
        let dkeys = vec![
            CameraDepthKey { frame: 0, cam_z: 0.0, focus_z: 100.0, ..CameraDepthKey::default() },
            CameraDepthKey { frame: 10, cam_z: 400.0, focus_z: 500.0, ..CameraDepthKey::default() },
            CameraDepthKey { frame: 20, cam_z: 0.0, focus_z: 200.0, ..CameraDepthKey::default() },
        ];
        for ch in GraphChannel::DEPTH {
            let seg = compute_auto_tangent_depth(&dkeys, 0, ch);
            for s in 0..=20 {
                let u = seg.eval_f64(s as f64 / 20.0);
                assert!((-1e-5..=1.0 + 1e-5).contains(&u), "depth overshoot u={u}");
            }
        }
    }

    #[test]
    fn mark_camera_rename_active_sets_active_without_deadlock() {
        let ctx = egui::Context::default();
        mark_camera_rename_active(&ctx);
        assert!(camera_rename_active(&ctx));
    }

    #[test]
    fn camera_graph_outliner_shows_only_keyed_fx_channels_and_edits_curve() {
        let mut cam = CameraTrack::default();
        cam.set_fx_key(CameraFxChannelId::BloomIntensity, ScalarKey { frame: 0, value: 0.5, ..ScalarKey::default() });
        cam.set_fx_key(CameraFxChannelId::BloomIntensity, ScalarKey { frame: 10, value: 2.0, ..ScalarKey::default() });
        let keyed = keyed_fx_channels(&cam);
        assert_eq!(keyed, vec![CameraFxChannelId::BloomIntensity], "only keyed FX channels must appear in outliner");

        let mut tl = Timeline::new(24, 24.0);
        tl.camera = Some(cam.clone());
        let mut graph = CameraGraphState::default();
        let mut selection = TimelineSelection::default();
        let mut key_anchor = None;
        let mut key_drag = None;
        let mut rename_buf = None;
        let mut stretch_factor = 1.0;
        let mut scroll_x = 0.0;
        let mut pitch = 24.0;
        let mut sync_zoom = false;
        let mut zoom_changed = false;
        let mut sync_re = false;
        let mut res = CameraMenuResult::default();
        let ctx = egui::Context::default();
        crate::PhotocraftApp::setup_context(&ctx, crate::theme::ThemeKind::ALL[0]);

        let out_input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(900.0, 320.0))),
            ..Default::default()
        };
        let mut saw_bloom = false;
        let mut saw_haze = false;
        let _ = ctx.run_ui(out_input, |ui| {
            let t = Tokens::get(ui.ctx());
            let mut cam_ui = CameraUiState {
                key_anchor: &mut key_anchor,
                key_drag: &mut key_drag,
                graph: &mut graph,
                rename_buf: &mut rename_buf,
                stretch_factor: &mut stretch_factor,
                has_clipboard: false,
            };
            let mut params = CameraGraphParams {
                doc: None,
                tl: &tl,
                cam: Some(&cam),
                full_rect: Rect::from_min_size(Pos2::ZERO, vec2(900.0, 320.0)),
                scroll_x: &mut scroll_x,
                pitch: &mut pitch,
                max_pitch: 96.0,
                outliner_w_override: None,
                show_ruler: true,
                show_settings_btn: false,
                settings_open: false,
                settings_id: egui::Id::unique("test-fx-settings"),
                auto_key: true,
                free_preview: None,
                depth_free_preview: None,
                locks_by_cam: &[],
                sync_zoom_scroll: &mut sync_zoom,
                zoom_scroll_changed: &mut zoom_changed,
                sync_reenabled: &mut sync_re,
                layer_auto_key: false,
                layer_motion_live_preview: None,
                puppet_live_preview: None,
            };
            paint_camera_graph_editor(ui, &t, &mut params, &mut selection, &mut cam_ui, &mut res);
        });
        assert!(!keyed.contains(&CameraFxChannelId::HazeDensity));
        saw_bloom |= keyed.contains(&CameraFxChannelId::BloomIntensity);
        saw_haze |= keyed.contains(&CameraFxChannelId::HazeDensity);
        assert!(saw_bloom && !saw_haze);

        // Selecting BloomIntensity and triggering tangent edit emits animation.camera.fx.batchEdit.
        apply_outliner_fx_click(&mut graph, &keyed, CameraFxChannelId::BloomIntensity, false, false);
        assert_eq!(graph.fx_graph.active_channel, Some(CameraFxChannelId::BloomIntensity));
        graph.fx_graph.selected_keys.insert((CameraFxChannelId::BloomIntensity, 0));
        let mut edit_res = CameraMenuResult::default();
        push_fx_tangent_edits(&cam, 0, &graph, CameraInterp::Hold, &mut edit_res);
        assert_eq!(edit_res.actions.len(), 1);
        assert_eq!(edit_res.actions[0].0, "animation.camera.fx.batchEdit");
        assert_eq!(edit_res.actions[0].1["items"][0]["channel"], "bloomIntensity");
        assert_eq!(edit_res.actions[0].1["items"][0]["edits"][0]["interp"], "hold");
    }

    #[test]
    fn fx_graph_flat_bezier_handles_and_batch_delete_keys() {
        let mut cam = CameraTrack { id: photocraft_doc::CameraId(5), ..Default::default() };
        let ch = CameraFxChannelId::BloomIntensity;
        let bez = CameraInterp::Bezier { cp1: [0.33, 0.33], cp2: [0.67, 0.67] };
        cam.set_fx_key(ch, ScalarKey { frame: 0, value: 1.0, interp: bez, breakdown: false });
        cam.set_fx_key(ch, ScalarKey { frame: 10, value: 1.0, interp: bez, breakdown: false });

        let plot_rect = Rect::from_min_size(Pos2::ZERO, vec2(400.0, 200.0));
        let scale = ChannelScale { min_v: 0.0, max_v: 2.0, rect: plot_rect };
        let mut graph = CameraGraphState::default();
        graph.fx_graph.focus(ch);
        let handles = collect_fx_bezier_handles(&cam, ch, scale, 0.0, 10.0, 5, &graph);
        assert_eq!(handles.len(), 1);
        assert!(
            (handles[0].p1.y - handles[0].p0.y).abs() < 1e-3,
            "flat-segment handle p1.y must anchor at p0.y: p0.y={} p1.y={}",
            handles[0].p0.y,
            handles[0].p1.y,
        );
        assert!((handles[0].h1.y - handles[0].p0.y).abs() < 1e-3);
        assert!((handles[0].h2.y - handles[0].p0.y).abs() < 1e-3);

        graph.fx_graph.selected_keys.insert((ch, 0));
        graph.fx_graph.selected_keys.insert((ch, 10));
        let tl = photocraft_doc::Timeline::new(24, 24.0);
        let mut scroll_x = 0.0f32;
        let mut pitch = 10.0f32;
        let mut sync_zoom = false;
        let mut zoom_changed = false;
        let mut sync_re = false;
        let ctx = egui::Context::default();
        crate::PhotocraftApp::setup_context(&ctx, crate::theme::ThemeKind::ALL[0]);

        let hover_in = egui::RawInput {
            screen_rect: Some(plot_rect),
            events: vec![egui::Event::PointerMoved(plot_rect.center())],
            ..Default::default()
        };
        let mut res = CameraMenuResult::default();
        let mut run_step = |input: egui::RawInput, graph: &mut CameraGraphState, res: &mut CameraMenuResult| {
            let _ = ctx.run_ui(input, |ui| {
                let t = Tokens::get(ui.ctx());
                let mut params = CameraGraphParams {
                    doc: None,
                    tl: &tl,
                    cam: Some(&cam),
                    full_rect: plot_rect,
                    scroll_x: &mut scroll_x,
                    pitch: &mut pitch,
                    max_pitch: 96.0,
                    outliner_w_override: None,
                    show_ruler: false,
                    show_settings_btn: false,
                    settings_open: false,
                    settings_id: egui::Id::unique("test-fx-del"),
                    auto_key: true,
                    free_preview: None,
                    depth_free_preview: None,
                    locks_by_cam: &[],
                    sync_zoom_scroll: &mut sync_zoom,
                    zoom_scroll_changed: &mut zoom_changed,
                    sync_reenabled: &mut sync_re,
                    layer_auto_key: false,
                    layer_motion_live_preview: None,
                    puppet_live_preview: None,
                };
                paint_and_interact_fx_graph_plot(ui, &t, plot_rect, &mut params, 0.0, 10.0, 0.0, graph, res);
            });
        };
        run_step(hover_in, &mut graph, &mut res);

        let del_in = egui::RawInput {
            screen_rect: Some(plot_rect),
            events: vec![
                egui::Event::PointerMoved(plot_rect.center()),
                egui::Event::Key {
                    key: egui::Key::Delete,
                    physical_key: None,
                    pressed: true,
                    repeat: false,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
            ..Default::default()
        };
        run_step(del_in, &mut graph, &mut res);
        assert_eq!(res.actions.len(), 1, "multi-key FX delete must emit 1 atomic batch command");
        assert_eq!(res.actions[0].0, "animation.camera.fx.batchDeleteKeys");
        assert_eq!(res.actions[0].1["items"][0]["channel"], "bloomIntensity");
        assert_eq!(res.actions[0].1["items"][0]["frames"], json!([0, 10]));
        assert!(res.stop);
        assert!(graph.fx_graph.selected_keys.is_empty());
    }

    #[test]
    fn graph_editor_ctrl_a_multi_channel_auto_delete_flat_handles_and_axis_format() {
        use egui_kittest::kittest::Queryable;

        // (a) Flat-segment camera handles anchor strictly at p0.y == p1.y (no -24.0 detachment).
        let flat_pts = vec![
            ChannelPoint { frame: 0, val: 50.0, interp: CameraInterp::Linear, breakdown: false },
            ChannelPoint { frame: 10, val: 50.0, interp: CameraInterp::Linear, breakdown: false },
        ];
        let plot_rect = Rect::from_min_size(Pos2::ZERO, vec2(400.0, 200.0));
        let scale = ChannelScale { min_v: 0.0, max_v: 100.0, rect: plot_rect };
        let empty_sel = BTreeSet::new();
        let hctx = HandleCollectCtx {
            cam_id: 1,
            content_x0: 0.0,
            p: 10.0,
            cur: 5,
            selected_cam_keys: &empty_sel,
            bezier_drag: None,
        };
        let handles = collect_active_bezier_handles(&flat_pts, GraphChannel::X, scale, &hctx);
        assert_eq!(handles.len(), 1);
        assert!((handles[0].p0.y - handles[0].p1.y).abs() < 1e-3, "flat handles must anchor at p0.y == p1.y");
        assert!((handles[0].h1.y - handles[0].p0.y).abs() < 1e-3);
        assert!((handles[0].h2.y - handles[0].p0.y).abs() < 1e-3);

        // (b) format_graph_axis_val never produces "-0px" / "-0.0px".
        assert_eq!(format_graph_axis_val(-0.0, 10.0, "px"), "0px");
        assert_eq!(format_graph_axis_val(-1e-8, 10.0, "px"), "0px");
        assert_eq!(format_graph_axis_val(-0.0001, 10.0, "px"), "0px");
        assert_eq!(format_graph_axis_val(-0.00001, 0.2, "x"), "0.00x");

        // Build a camera with ONLY X and Zoom keyed (Y, Rotation, CamZ, FocusZ unkeyed).
        let mut cam = CameraTrack { id: photocraft_doc::CameraId(1), enabled: true, ..Default::default() };
        cam.set_channel_key(CameraTransformChannelId::X, ScalarKey { frame: 0, value: 0.0, interp: CameraInterp::Linear, breakdown: false });
        cam.set_channel_key(CameraTransformChannelId::X, ScalarKey { frame: 10, value: 120.0, interp: CameraInterp::Linear, breakdown: false });
        cam.set_channel_key(CameraTransformChannelId::Zoom, ScalarKey { frame: 0, value: 1.0, interp: CameraInterp::Linear, breakdown: false });
        cam.set_channel_key(CameraTransformChannelId::Zoom, ScalarKey { frame: 10, value: 2.0, interp: CameraInterp::Linear, breakdown: false });

        let mut tl = Timeline::new(24, 24.0);
        tl.camera = Some(cam.clone());

        struct TestState {
            tl: Timeline,
            cam: CameraTrack,
            graph: CameraGraphState,
            selection: TimelineSelection,
            key_anchor: Option<usize>,
            key_drag: Option<crate::panels::timeline_camera::CameraKeyDragState>,
            rename_buf: Option<(u64, String)>,
            stretch_factor: f32,
            scroll_x: f32,
            pitch: f32,
            sync_zoom: bool,
            zoom_changed: bool,
            sync_re: bool,
            captured: Vec<(&'static str, Value)>,
        }

        let mut h = egui_kittest::Harness::builder()
            .with_size(vec2(1040.0, 340.0))
            .build_ui_state(
                |ui, st: &mut TestState| {
                    if ui.ctx().fonts(|f| !f.families().contains(&egui::FontFamily::Name("medium".into()))) {
                        return;
                    }
                    let t = Tokens::get(ui.ctx());
                    let mut res = CameraMenuResult::default();
                    let mut cam_ui = CameraUiState {
                        key_anchor: &mut st.key_anchor,
                        key_drag: &mut st.key_drag,
                        graph: &mut st.graph,
                        rename_buf: &mut st.rename_buf,
                        stretch_factor: &mut st.stretch_factor,
                        has_clipboard: false,
                    };
                    let mut params = CameraGraphParams {
                        doc: None,
                        tl: &st.tl,
                        cam: Some(&st.cam),
                        full_rect: Rect::from_min_size(Pos2::ZERO, vec2(1040.0, 340.0)),
                        scroll_x: &mut st.scroll_x,
                        pitch: &mut st.pitch,
                        max_pitch: 96.0,
                        outliner_w_override: None,
                        show_ruler: true,
                        show_settings_btn: false,
                        settings_open: false,
                        settings_id: egui::Id::unique("test-cg-full"),
                        auto_key: true,
                        free_preview: None,
                        depth_free_preview: None,
                        locks_by_cam: &[],
                        sync_zoom_scroll: &mut st.sync_zoom,
                        zoom_scroll_changed: &mut st.zoom_changed,
                        sync_reenabled: &mut st.sync_re,
                        layer_auto_key: false,
                        layer_motion_live_preview: None,
                        puppet_live_preview: None,
                    };
                    paint_camera_graph_editor(ui, &t, &mut params, &mut st.selection, &mut cam_ui, &mut res);
                    st.captured.extend(res.actions);
                },
                TestState {
                    tl,
                    cam,
                    graph: CameraGraphState::default(),
                    selection: TimelineSelection::default(),
                    key_anchor: None,
                    key_drag: None,
                    rename_buf: None,
                    stretch_factor: 1.0,
                    scroll_x: 0.0,
                    pitch: 24.0,
                    sync_zoom: false,
                    zoom_changed: false,
                    sync_re: false,
                    captured: Vec::new(),
                },
            );
        crate::PhotocraftApp::setup_context(&h.ctx, crate::theme::ThemeKind::ALL[0]);
        h.run_steps(2);

        // (f) Outliner hides unkeyed camera/depth channels, showing only Translate X and Zoom.
        assert!(h.query_by_label("Translate X").is_some());
        assert!(h.query_by_label("Zoom").is_some());
        assert!(h.query_by_label("Translate Y").is_none());
        assert!(h.query_by_label("Rotate").is_none());
        assert!(h.query_by_label("Camera Z").is_none());
        assert!(h.query_by_label("Focus Z").is_none());

        // (c) Ctrl+A selects keys across ALL visible channels (X:0, X:10, Zoom:0, Zoom:10).
        h.state_mut().graph.has_focus = true;
        h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::A);
        h.run_steps(1);
        let sel = &h.state().graph.selected_cam_keys;
        assert_eq!(sel.len(), 4, "Ctrl+A must select all 4 keys across X and Zoom: {sel:?}");
        assert!(sel.contains(&(CameraTransformChannelId::X, 0)));
        assert!(sel.contains(&(CameraTransformChannelId::X, 10)));
        assert!(sel.contains(&(CameraTransformChannelId::Zoom, 0)));
        assert!(sel.contains(&(CameraTransformChannelId::Zoom, 10)));

        // (d) Clicking Auto applies CameraInterp::Auto to ALL selected channels including the last key in 1 batch action.
        h.state_mut().captured.clear();
        h.get_by_label("Auto").click();
        h.run_steps(1);
        let auto_actions: Vec<&(&'static str, Value)> = h
            .state()
            .captured
            .iter()
            .filter(|(cmd, _)| *cmd == "animation.camera.batchEditChannels")
            .collect();
        assert_eq!(auto_actions.len(), 1, "Auto must emit 1 atomic batchEditChannels action");
        let items = auto_actions[0].1["items"].as_array().expect("items array");
        assert_eq!(items.len(), 2, "Auto must update both X and Zoom channels");
        for item in items {
            let edits = item["edits"].as_array().expect("edits array");
            assert_eq!(edits.len(), 2, "Auto must update both F0 and last key F10");
            for ed in edits {
                assert_eq!(ed["interp"], "auto");
            }
        }

        // (e) Delete works on Camera 2D keys even when pointer is outside plot_rect (e.g. over toolbar/outliner).
        h.state_mut().captured.clear();
        h.state_mut().graph.has_focus = true;
        h.input_mut().events.push(egui::Event::PointerMoved(pos2(10.0, 10.0)));
        h.key_press(egui::Key::Delete);
        h.run_steps(1);
        let del_actions: Vec<&(&'static str, Value)> = h
            .state()
            .captured
            .iter()
            .filter(|(cmd, _)| *cmd == "animation.camera.deleteChannelKeys")
            .collect();
        assert_eq!(del_actions.len(), 1, "Delete must emit 1 atomic deleteChannelKeys action on Camera 2D keys");
        assert_eq!(del_actions[0].1["items"].as_array().map(Vec::len), Some(2));
        assert!(h.state().graph.selected_cam_keys.is_empty());
    }
}
