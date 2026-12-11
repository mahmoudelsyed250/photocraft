//! Maya-Style 2D Camera Graph Editor:
//! - Independent top toolbar (Frame/Value DragValues, Fit All/Sel, Maya tangents, Weighted/Unified, Breakdown, Zoom)
//! - Left Maya Multi-Camera Tree Outliner (all cameras, Isolate/Ctrl+Toggle/Shift+Range, Lock)
//! - Adaptive Time Ruler + draggable yellow Playhead (with WASAPI audio scrub support)
//! - Direct keyframe dragging (Live Preview, Shift axis lock, cursor badge, atomic Undo + Breakdown slide)
//! - Advanced Bezier handles (Weighted/Non-Weighted, Unified/Broken) + Ctrl/Alt+Wheel & Middle-Drag pan + Box Select.

use std::collections::BTreeSet;

use egui::{Align2, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, Vec2, pos2, vec2};
use photocraft_doc::camera::{MAX_BEZIER_Y, MAX_CAMERA_OFFSET, MAX_CAMERA_ROTATION, MAX_CAMERA_ZOOM, MIN_CAMERA_ZOOM};
use photocraft_doc::{CameraInterp, CameraKey, CameraPose, CameraTrack, Document, Timeline};
use photocraft_engine::CameraChannelLocks;
use serde_json::{Value, json};

use crate::panels::timeline_camera::{CameraMenuResult, CameraUiState, interp_key_str, paint_camera_dirty_banner};
use crate::panels::timeline_ruler;
use crate::panels::timeline_ui::TimelineSelection;
use crate::theme::Tokens;

const CURVE_SUBSTEPS: usize = 20;
const GRAPH_PAD_Y: f32 = 12.0;
const HANDLE_HIT_PX: f32 = 8.0;
const KEY_HIT_PX: f32 = 8.0;
const PLAYHEAD_HIT_PX: f32 = 6.0;
const RULER_H: f32 = 22.0;
const OUTLINER_W: f32 = 156.0;
const PLAYHEAD_YELLOW: Color32 = Color32::from_rgb(245, 200, 66);
const BREAKDOWN_GREEN: Color32 = Color32::from_rgb(92, 224, 146);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GraphChannel {
    X = 0,
    Y = 1,
    Zoom = 2,
    Rotation = 3,
}

impl GraphChannel {
    pub const ALL: [Self; 4] = [Self::X, Self::Y, Self::Zoom, Self::Rotation];

    pub fn label(self) -> &'static str {
        match self {
            Self::X => "X",
            Self::Y => "Y",
            Self::Zoom => "Zoom",
            Self::Rotation => "Rot",
        }
    }

    pub fn outliner_label(self) -> &'static str {
        match self {
            Self::X => "Translate X",
            Self::Y => "Translate Y",
            Self::Zoom => "Zoom",
            Self::Rotation => "Rotate",
        }
    }

    pub fn unit(self) -> &'static str {
        match self {
            Self::X | Self::Y => "px",
            Self::Zoom => "x",
            Self::Rotation => "deg",
        }
    }

    pub fn color(self) -> Color32 {
        match self {
            Self::X => Color32::from_rgb(235, 92, 92),
            Self::Y => Color32::from_rgb(86, 200, 120),
            Self::Zoom => Color32::from_rgb(88, 166, 255),
            Self::Rotation => Color32::from_rgb(236, 178, 72),
        }
    }

    pub fn json_value_field(self) -> &'static str {
        match self {
            Self::X => "x",
            Self::Y => "y",
            Self::Zoom => "zoom",
            Self::Rotation => "rotation",
        }
    }

    pub fn json_interp_field(self) -> &'static str {
        match self {
            Self::X => "interpX",
            Self::Y => "interpY",
            Self::Zoom => "interpZoom",
            Self::Rotation => "interpRot",
        }
    }

    pub fn json_lock_field(self) -> &'static str {
        match self {
            Self::X => "lockX",
            Self::Y => "lockY",
            Self::Zoom => "lockZoom",
            Self::Rotation => "lockRot",
        }
    }

    pub fn is_locked(self, locks: CameraChannelLocks) -> bool {
        match self {
            Self::X => locks.x,
            Self::Y => locks.y,
            Self::Zoom => locks.zoom,
            Self::Rotation => locks.rotation,
        }
    }

    pub fn key_val(self, k: &CameraKey) -> f32 {
        match self {
            Self::X => k.x,
            Self::Y => k.y,
            Self::Zoom => k.zoom,
            Self::Rotation => k.rotation,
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
        }
    }

    pub fn key_interp(self, k: &CameraKey) -> CameraInterp {
        match self {
            Self::X => k.effective_interp_x(),
            Self::Y => k.effective_interp_y(),
            Self::Zoom => k.effective_interp_zoom(),
            Self::Rotation => k.effective_interp_rot(),
        }
    }

    pub fn default_half_span(self) -> f32 {
        match self {
            Self::X | Self::Y => 60.0,
            Self::Zoom => 0.5,
            Self::Rotation => 15.0,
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

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct GraphKeyDrag {
    pub camera_id: u64,
    pub channel: GraphChannel,
    pub grab_frame: u32,
    pub frames: Vec<u32>,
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
pub(crate) struct CameraGraphState {
    pub visible: [bool; 4],
    pub active_channel: GraphChannel,
    pub outliner_anchor_channel: Option<GraphChannel>,
    pub collapsed_cameras: BTreeSet<u64>,
    pub apply_all_channels: bool,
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
}

impl Default for CameraGraphState {
    fn default() -> Self {
        Self {
            visible: [true; 4],
            active_channel: GraphChannel::X,
            outliner_anchor_channel: Some(GraphChannel::X),
            collapsed_cameras: BTreeSet::new(),
            apply_all_channels: false,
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
        }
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
    pub locks_by_cam: &'a [(u64, CameraChannelLocks)],
    pub sync_zoom_scroll: &'a mut bool,
    pub zoom_scroll_changed: &'a mut bool,
    pub sync_reenabled: &'a mut bool,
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
struct ChannelScale {
    min_v: f32,
    max_v: f32,
    rect: Rect,
}

impl ChannelScale {
    fn y_of(self, val: f32) -> f32 {
        let span = (self.max_v - self.min_v).max(1e-4);
        let norm = ((val - self.min_v) / span).clamp(-2.0, 3.0);
        let top = self.rect.top() + GRAPH_PAD_Y;
        let bot = self.rect.bottom() - GRAPH_PAD_Y;
        bot - norm * (bot - top).max(1.0)
    }

    fn val_of(self, y: f32) -> f32 {
        let top = self.rect.top() + GRAPH_PAD_Y;
        let bot = self.rect.bottom() - GRAPH_PAD_Y;
        let norm = (bot - y) / (bot - top).max(1.0);
        self.min_v + norm * (self.max_v - self.min_v)
    }

    fn span(self) -> f32 {
        (self.max_v - self.min_v).max(1e-4)
    }
}

fn channel_scale(ch: GraphChannel, keys: &[CameraKey], selection: &TimelineSelection, graph: &CameraGraphState, rect: Rect) -> ChannelScale {
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    let sel = selection.camera_frames();
    for k in keys {
        if graph.y_frame_selected && let Some(s) = sel && !s.contains(&(k.frame as usize)) {
            continue;
        }
        let v = ch.key_val(k);
        lo = lo.min(v);
        hi = hi.max(v);
    }
    if !lo.is_finite() || !hi.is_finite() {
        for k in keys {
            let v = ch.key_val(k);
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    let (base_lo, base_hi) = if !lo.is_finite() || !hi.is_finite() {
        let half = ch.default_half_span();
        let center = if ch == GraphChannel::Zoom { 1.0 } else { 0.0 };
        (center - half, center + half)
    } else if (hi - lo) < 1e-3 {
        let half = ch.default_half_span();
        (lo - half, hi + half)
    } else {
        let pad = (hi - lo) * 0.16;
        (lo - pad, hi + pad)
    };
    let yz = graph.y_zoom.clamp(0.1, 20.0);
    let mid = 0.5 * (base_lo + base_hi) + graph.y_pan * (base_hi - base_lo);
    let half_scaled = 0.5 * (base_hi - base_lo) / yz;
    ChannelScale { min_v: mid - half_scaled, max_v: mid + half_scaled, rect }
}

fn canonical_bezier_cps(interp: CameraInterp) -> Option<([f32; 2], [f32; 2])> {
    match interp.sanitized() {
        CameraInterp::Hold => None,
        CameraInterp::Linear => Some(([0.33, 0.33], [0.67, 0.67])),
        CameraInterp::EaseIn => Some(([0.42, 0.0], [1.0, 1.0])),
        CameraInterp::EaseOut => Some(([0.0, 0.0], [0.58, 1.0])),
        CameraInterp::EaseInOut => Some(([0.42, 0.0], [0.58, 1.0])),
        CameraInterp::Bezier { cp1, cp2 } => Some((cp1, cp2)),
    }
}

fn interp_space_val(ch: GraphChannel, k: &CameraKey) -> f64 {
    match ch {
        GraphChannel::Zoom => f64::from(k.zoom.max(MIN_CAMERA_ZOOM)).ln(),
        _ => f64::from(ch.key_val(k)),
    }
}

/// Computes Maya-style Auto tangent Bezier control points for segment `seg_idx` (`keys[seg_idx] -> keys[seg_idx + 1]`).
/// Flattens slopes at endpoints, peaks, and valleys and applies Fritsch-Carlson clamping so curves never overshoot.
pub(crate) fn compute_auto_tangent_bezier(keys: &[CameraKey], seg_idx: usize, ch: GraphChannel) -> CameraInterp {
    let (Some(a), Some(b)) = (keys.get(seg_idx), keys.get(seg_idx + 1)) else {
        return CameraInterp::Linear;
    };
    let va = interp_space_val(ch, a);
    let vb = interp_space_val(ch, b);
    let dv = vb - va;
    if dv.abs() < 1e-6 {
        return CameraInterp::Bezier { cp1: [0.33, 0.0], cp2: [0.67, 1.0] };
    }
    let dt = f64::from(b.frame.saturating_sub(a.frame).max(1));
    let s_seg = dv / dt;

    let slope_a = if seg_idx == 0 {
        0.0
    } else {
        let p = &keys[seg_idx - 1];
        let s_left = (va - interp_space_val(ch, p)) / f64::from(a.frame.saturating_sub(p.frame).max(1));
        if s_left * s_seg <= 0.0 {
            0.0
        } else {
            let cat = (vb - interp_space_val(ch, p)) / f64::from(b.frame.saturating_sub(p.frame).max(1));
            let cap = 3.0 * s_left.abs().min(s_seg.abs());
            cat.signum() * cat.abs().min(cap)
        }
    };

    let slope_b = if seg_idx + 2 >= keys.len() {
        0.0
    } else {
        let n = &keys[seg_idx + 2];
        let s_right = (interp_space_val(ch, n) - vb) / f64::from(n.frame.saturating_sub(b.frame).max(1));
        if s_seg * s_right <= 0.0 {
            0.0
        } else {
            let cat = (interp_space_val(ch, n) - va) / f64::from(n.frame.saturating_sub(a.frame).max(1));
            let cap = 3.0 * s_seg.abs().min(s_right.abs());
            cat.signum() * cat.abs().min(cap)
        }
    };

    let lim = f64::from(MAX_BEZIER_Y);
    let y1 = ((slope_a * dt / 3.0) / dv).clamp(-lim, lim) as f32;
    let y2 = (1.0 - (slope_b * dt / 3.0) / dv).clamp(-lim, lim) as f32;
    CameraInterp::Bezier { cp1: [0.33, y1], cp2: [0.67, y2] }.sanitized()
}

/// Applies Maya Outliner channel selection rules: Click isolates, Ctrl+Click toggles, Shift+Click ranges.
pub(crate) fn apply_outliner_channel_click(graph: &mut CameraGraphState, ch: GraphChannel, ctrl: bool, shift: bool) {
    let idx = ch as usize;
    if shift {
        let anchor = graph.outliner_anchor_channel.unwrap_or(graph.active_channel) as usize;
        let (lo, hi) = (anchor.min(idx), anchor.max(idx));
        if !ctrl {
            graph.visible = [false; 4];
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
        graph.visible = [false; 4];
        graph.visible[idx] = true;
        graph.active_channel = ch;
        graph.outliner_anchor_channel = Some(ch);
    }
}

/// Clicking a parent camera in the Maya Outliner restores all 4 channels visible together.
pub(crate) fn apply_outliner_camera_click(graph: &mut CameraGraphState) {
    graph.visible = [true; 4];
}

fn effective_segment_interp(cam_id: u64, k: &CameraKey, ch: GraphChannel, drag: Option<BezierHandleDrag>) -> CameraInterp {
    if let Some(d) = drag
        && d.camera_id == cam_id
        && d.channel == ch
    {
        if d.key_frame == k.frame {
            return CameraInterp::Bezier { cp1: d.cp1, cp2: d.cp2 }.sanitized();
        }
        if d.paired_key_frame == Some(k.frame) {
            return CameraInterp::Bezier { cp1: d.paired_cp1, cp2: d.paired_cp2 }.sanitized();
        }
    }
    ch.key_interp(k)
}

fn interp_json_val(interp: CameraInterp) -> Value {
    match interp.sanitized() {
        CameraInterp::Bezier { cp1, cp2 } => json!({ "bezier": { "cp1": cp1, "cp2": cp2 } }),
        other => json!(interp_key_str(other)),
    }
}

fn target_frames_for_toolbar(cam: &CameraTrack, cur: usize, selection: &TimelineSelection) -> Vec<u32> {
    let mut frames: Vec<u32> = selection
        .camera_frames()
        .map(|s| s.iter().filter_map(|&f| cam.key_at(f as u32).map(|k| k.frame)).collect())
        .unwrap_or_default();
    if frames.is_empty() {
        if let Some(k) = cam.key_at(cur as u32).or_else(|| cam.keys.iter().rfind(|k| (k.frame as usize) <= cur)).or_else(|| cam.keys.first()) {
            frames.push(k.frame);
        } else {
            frames.push(cur as u32);
        }
    }
    frames
}

#[derive(Clone, Copy)]
enum MayaTangentPreset {
    Auto,
    Flat,
    Linear,
    Stepped,
    Spline,
}

fn apply_maya_tangent_preset(
    cam: &CameraTrack,
    cur: usize,
    selection: &TimelineSelection,
    graph: &CameraGraphState,
    preset: MayaTangentPreset,
    res: &mut CameraMenuResult,
) {
    let frames = target_frames_for_toolbar(cam, cur, selection);
    let mut edits = Vec::with_capacity(frames.len());
    for f in frames {
        let mut obj = serde_json::Map::new();
        obj.insert("origFrame".into(), json!(f));
        obj.insert("newFrame".into(), json!(f));
        let channels: &[GraphChannel] = if graph.apply_all_channels { &GraphChannel::ALL } else { std::slice::from_ref(&graph.active_channel) };
        let seg_idx = cam.keys.iter().position(|k| k.frame == f);
        for &ch in channels {
            let interp = match preset {
                MayaTangentPreset::Auto => seg_idx.map_or(CameraInterp::EaseInOut, |idx| compute_auto_tangent_bezier(&cam.keys, idx, ch)),
                MayaTangentPreset::Flat => CameraInterp::Bezier { cp1: [0.33, 0.0], cp2: [0.67, 1.0] },
                MayaTangentPreset::Linear => CameraInterp::Linear,
                MayaTangentPreset::Stepped => CameraInterp::Hold,
                MayaTangentPreset::Spline => CameraInterp::EaseInOut,
            };
            obj.insert(ch.json_interp_field().into(), interp_json_val(interp));
        }
        edits.push(Value::Object(obj));
    }
    res.stop = true;
    res.actions.push(("animation.camera.editKeys", json!({ "cameraId": cam.id.0, "edits": edits })));
}

fn toggle_selected_breakdown(cam: &CameraTrack, cur: usize, selection: &TimelineSelection, next_bd: bool, res: &mut CameraMenuResult) {
    let frames = target_frames_for_toolbar(cam, cur, selection);
    let edits: Vec<Value> = frames
        .into_iter()
        .map(|f| json!({ "origFrame": f, "newFrame": f, "breakdown": next_bd }))
        .collect();
    res.stop = true;
    res.actions.push(("animation.camera.editKeys", json!({ "cameraId": cam.id.0, "edits": edits })));
}

fn primary_selected_key<'a>(cam: &'a CameraTrack, cur: usize, selection: &TimelineSelection) -> Option<&'a CameraKey> {
    if let Some(last_f) = selection.camera_frames().and_then(|s| s.iter().next_back().copied())
        && let Some(k) = cam.key_at(last_f as u32)
    {
        return Some(k);
    }
    cam.key_at(cur as u32)
}

fn paint_frame_value_fields(
    ui: &mut egui::Ui,
    t: &Tokens,
    cam: &CameraTrack,
    params: &CameraGraphParams<'_>,
    selection: &mut TimelineSelection,
    graph: &CameraGraphState,
    res: &mut CameraMenuResult,
) {
    let tl = params.tl;
    let locks = locks_for_cam(params.locks_by_cam, cam.id.0);
    let cur = tl.current.min(tl.duration.max(1) - 1);
    let ch = graph.active_channel;
    let sel_key = primary_selected_key(cam, cur, selection);
    let orig_frame = sel_key.map_or(cur as u32, |k| k.frame);
    let base_val = sel_key.map_or_else(|| ch.key_val(&CameraKey {
        x: cam.eval_base_at(cur, tl.fps).x,
        y: cam.eval_base_at(cur, tl.fps).y,
        zoom: cam.eval_base_at(cur, tl.fps).zoom,
        rotation: cam.eval_base_at(cur, tl.fps).rotation,
        ..CameraKey::default()
    }), |k| ch.key_val(k));

    let f_draft_id = egui::Id::unique(("cg-frame-draft", cam.id.0));
    let v_draft_id = egui::Id::unique(("cg-val-draft", cam.id.0, ch as u8));
    let mut f_1based = ui.ctx().data(|d| d.get_temp::<u32>(f_draft_id)).unwrap_or(orig_frame + 1);
    let mut val_edit = ui.ctx().data(|d| d.get_temp::<f32>(v_draft_id)).unwrap_or(base_val);

    ui.label(RichText::new("F").small().color(t.text_dim));
    let f_resp = ui
        .add_enabled_ui(sel_key.is_some() && !cam.locked, |ui| {
            ui.add_sized(
                vec2(46.0, 20.0),
                egui::DragValue::new(&mut f_1based).range(1..=(tl.duration.max(1) as u32)).speed(0.25),
            )
        })
        .inner;
    if f_resp.changed() {
        ui.ctx().data_mut(|d| d.insert_temp(f_draft_id, f_1based));
    }
    let f_commit = (f_resp.drag_stopped() || (f_resp.lost_focus() && !ui.input(|i| i.key_pressed(egui::Key::Escape)))) && f_1based.saturating_sub(1) != orig_frame;
    if f_commit && sel_key.is_some() {
        let nf = f_1based.saturating_sub(1).min((tl.duration.max(1) - 1) as u32);
        res.stop = true;
        res.actions.push(("animation.camera.editKeys", json!({ "cameraId": cam.id.0, "edits": [{ "origFrame": orig_frame, "newFrame": nf }] })));
        selection.set_camera_frames([nf as usize]);
        ui.ctx().data_mut(|d| d.remove::<u32>(f_draft_id));
    } else if !f_resp.has_focus() && !f_resp.dragged() {
        ui.ctx().data_mut(|d| d.remove::<u32>(f_draft_id));
    }

    ui.label(RichText::new(ch.label()).small().color(ch.color()));
    let (v_min, v_max, spd, dec) = match ch {
        GraphChannel::X | GraphChannel::Y => (-MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET, 0.5, 1),
        GraphChannel::Zoom => (MIN_CAMERA_ZOOM, MAX_CAMERA_ZOOM, 0.01, 2),
        GraphChannel::Rotation => (-MAX_CAMERA_ROTATION, MAX_CAMERA_ROTATION, 0.25, 1),
    };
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
    }
    let v_commit = (v_resp.drag_stopped() || (v_resp.lost_focus() && !ui.input(|i| i.key_pressed(egui::Key::Escape)))) && (val_edit - base_val).abs() > 1e-4;
    if v_commit {
        let clean = ch.clamp_val(val_edit);
        let mut edit_obj = serde_json::Map::new();
        edit_obj.insert("origFrame".into(), json!(orig_frame));
        edit_obj.insert("newFrame".into(), json!(orig_frame));
        edit_obj.insert(ch.json_value_field().into(), json!(clean));
        res.stop = true;
        res.actions.push(("animation.camera.editKeys", json!({ "cameraId": cam.id.0, "edits": [Value::Object(edit_obj)] })));
        ui.ctx().data_mut(|d| d.remove::<f32>(v_draft_id));
    } else if !v_resp.has_focus() && !v_resp.dragged() {
        ui.ctx().data_mut(|d| d.remove::<f32>(v_draft_id));
    }
}

fn paint_tangent_and_mode_buttons(
    ui: &mut egui::Ui,
    cam: &CameraTrack,
    cur: usize,
    selection: &TimelineSelection,
    graph: &mut CameraGraphState,
    res: &mut CameraMenuResult,
) {
    ui.checkbox(&mut graph.apply_all_channels, RichText::new("All").small())
        .on_hover_text("Apply tangent preset to all 4 channels or active channel only");
    for (preset, lbl, tip) in [
        (MayaTangentPreset::Auto, "Auto", "Auto tangent (smooth, flat peaks/valleys, zero overshoot)"),
        (MayaTangentPreset::Flat, "Flat", "Flat horizontal tangent"),
        (MayaTangentPreset::Linear, "Linear", "Linear interpolation"),
        (MayaTangentPreset::Stepped, "Stepped", "Stepped / Hold interpolation"),
        (MayaTangentPreset::Spline, "Spline", "Smooth ease-in-out spline"),
    ] {
        if ui.small_button(lbl).on_hover_text(tip).clicked() {
            apply_maya_tangent_preset(cam, cur, selection, graph, preset, res);
        }
    }
    ui.separator();
    ui.toggle_value(&mut graph.weighted_tangents, RichText::new("Weighted").small())
        .on_hover_text("Weighted tangents allow free handle length; off keeps 0.33/0.67 weight");
    ui.toggle_value(&mut graph.unified_tangents, RichText::new("Unified").small())
        .on_hover_text("Unified tangents mirror slope across opposite handles of a key");
    let sel_is_bd = primary_selected_key(cam, cur, selection).is_some_and(|k| k.breakdown);
    let bd_btn = egui::Button::new(RichText::new("Breakdown").small().color(if sel_is_bd { Color32::BLACK } else { BREAKDOWN_GREEN }))
        .fill(if sel_is_bd { BREAKDOWN_GREEN } else { Color32::TRANSPARENT })
        .stroke(Stroke::new(1.0, BREAKDOWN_GREEN.gamma_multiply(0.7)));
    if ui.add(bd_btn).on_hover_text("Toggle Maya Breakdown keyframe (slides proportionally with neighbors)").clicked() {
        toggle_selected_breakdown(cam, cur, selection, !sel_is_bd, res);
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
    let has_sel = selection.camera_frames().is_some_and(|s| !s.is_empty());
    if let Some(c) = params.cam {
        paint_frame_value_fields(ui, t, c, params, selection, graph, res);
        ui.separator();
        if ui.small_button("Fit All").on_hover_text("Fit all camera keys (F when none selected)").clicked() {
            graph.pending_fit = Some(GraphFitRequest::All);
        }
        if ui.add_enabled(has_sel, egui::Button::new(RichText::new("Fit Sel").small())).on_hover_text("Fit selected camera keys (F)").clicked() {
            graph.pending_fit = Some(GraphFitRequest::Selected);
        }
        ui.separator();
        paint_tangent_and_mode_buttons(ui, c, cur, selection, graph, res);
    } else {
        ui.weak("Enable 2D Camera to edit speed curves.");
        if crate::widgets::secondary_button(ui, "Add 2D Camera", 0.0).clicked() {
            res.stop = true;
            res.actions.push(("animation.camera.enable", json!({ "enabled": true })));
        }
    }
}

fn paint_toolbar_secondary_row(
    ui: &mut egui::Ui,
    t: &Tokens,
    params: &mut CameraGraphParams<'_>,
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
        let mut ak = params.auto_key;
        if ui.checkbox(&mut ak, RichText::new("Auto-Key").small()).clicked() {
            res.set_auto_key = Some(ak);
        }
        paint_camera_dirty_banner(ui, t, c, cur, params.auto_key, params.free_preview, res);
        ui.separator();
    }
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
            paint_toolbar_primary_row(ui, t, params, selection, graph, res);
            ui.separator();
            paint_toolbar_secondary_row(ui, t, params, res);
        });
    } else {
        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing = vec2(4.0, 2.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing = vec2(4.0, 2.0);
                paint_toolbar_primary_row(ui, t, params, selection, graph, res);
            });
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing = vec2(4.0, 2.0);
                paint_toolbar_secondary_row(ui, t, params, res);
            });
        });
    }
}

fn paint_outliner_camera_row(
    ui: &mut egui::Ui,
    t: &Tokens,
    tr: &CameraTrack,
    is_active: bool,
    collapsed: bool,
    cam_ui: &mut CameraUiState<'_>,
    res: &mut CameraMenuResult,
) {
    let row_h = 20.0;
    let (row_rect, _) = ui.allocate_exact_size(vec2(ui.available_width().max(40.0), row_h), Sense::hover());
    if is_active {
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
    if is_active {
        ui.painter().circle_filled(pos2(dot_x, cy), 2.5, t.accent);
    }
    let tx = if is_active { dot_x + 6.0 } else { name_rect.left() + 2.0 };
    let text_rect = Rect::from_min_max(pos2(tx, name_rect.top()), name_rect.max);
    ui.painter().with_clip_rect(text_rect).text(
        pos2(tx, cy),
        Align2::LEFT_CENTER,
        &tr.name,
        FontId::proportional(10.5),
        if is_active { t.text } else { t.text_dim },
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
}

struct OutlinerCam<'a> {
    tr: &'a CameraTrack,
    is_active: bool,
    locks: CameraChannelLocks,
}

fn paint_outliner_channel_row(
    ui: &mut egui::Ui,
    t: &Tokens,
    cam: OutlinerCam<'_>,
    ch: GraphChannel,
    graph: &mut CameraGraphState,
    res: &mut CameraMenuResult,
) {
    let tr = cam.tr;
    let is_active_cam = cam.is_active;
    let locks = cam.locks;
    let row_h = 18.0;
    let (row_rect, _) = ui.allocate_exact_size(vec2(ui.available_width().max(40.0), row_h), Sense::hover());
    let idx = ch as usize;
    let vis = is_active_cam && graph.visible[idx];
    let is_cur = is_active_cam && graph.active_channel == ch;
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
        .on_hover_text("Click: Isolate | Ctrl+Click: Toggle | Shift+Click: Range");
    let dot_col = if vis { ch.color() } else { ch.color().gamma_multiply(0.45) };
    ui.painter().circle_filled(pos2(hit_rect.left() + 4.0, cy), 3.0, dot_col);
    ui.painter().with_clip_rect(hit_rect).text(
        pos2(hit_rect.left() + 11.0, cy),
        Align2::LEFT_CENTER,
        ch.outliner_label(),
        FontId::proportional(10.0),
        if vis { t.text } else { t.text_dim },
    );
    if resp.clicked() {
        let (ctrl, shift) = ui.input(|i| (i.modifiers.ctrl || i.modifiers.command, i.modifiers.shift));
        if !is_active_cam {
            res.stop = true;
            res.actions.push(("animation.camera.select", json!({ "cameraId": tr.id.0 })));
        }
        apply_outliner_channel_click(graph, ch, ctrl, shift);
    }
}

fn paint_maya_outliner(
    ui: &mut egui::Ui,
    t: &Tokens,
    outliner_rect: Rect,
    params: &CameraGraphParams<'_>,
    cam_ui: &mut CameraUiState<'_>,
    res: &mut CameraMenuResult,
) {
    ui.painter().rect_filled(outliner_rect, CornerRadius::ZERO, t.card);
    ui.painter().line_segment([outliner_rect.right_top(), outliner_rect.right_bottom()], Stroke::new(1.0, t.card_border));

    let tracks: Vec<&CameraTrack> = params
        .doc
        .and_then(|d| d.cameras.as_ref())
        .map(|r| r.tracks.iter().collect())
        .filter(|v: &Vec<&CameraTrack>| !v.is_empty())
        .or_else(|| params.cam.map(|c| vec![c]))
        .unwrap_or_default();

    ui.scope_builder(egui::UiBuilder::new().max_rect(outliner_rect.shrink2(vec2(3.0, 2.0))), |ui| {
        if tracks.is_empty() {
            ui.weak("No cameras");
            return;
        }
        egui::ScrollArea::vertical().id_salt(egui::Id::unique("cg-maya-outliner")).auto_shrink([false, false]).show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 1.0;
            let active_id = params.cam.map(|c| c.id);
            for tr in tracks {
                let is_act = active_id == Some(tr.id);
                let collapsed = cam_ui.graph.collapsed_cameras.contains(&tr.id.0);
                paint_outliner_camera_row(ui, t, tr, is_act, collapsed, cam_ui, res);
                if !collapsed {
                    let locks = locks_for_cam(params.locks_by_cam, tr.id.0);
                    let ocam = OutlinerCam { tr, is_active: is_act, locks };
                    for ch in GraphChannel::ALL {
                        paint_outliner_channel_row(ui, t, OutlinerCam { tr: ocam.tr, is_active: ocam.is_active, locks: ocam.locks }, ch, cam_ui.graph, res);
                    }
                }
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

struct GraphRulerScroll<'a> {
    scroll_x: &'a mut f32,
    max_sx: f32,
    zoom_scroll_changed: &'a mut bool,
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
    selection: &TimelineSelection,
    graph: &mut CameraGraphState,
) {
    let Some(req) = graph.pending_fit.take() else { return };
    let len = params.tl.duration.max(1);
    let has_sel = selection.camera_frames().is_some_and(|s| !s.is_empty());
    let use_sel = match req {
        GraphFitRequest::All => false,
        GraphFitRequest::Selected => has_sel,
        GraphFitRequest::Auto => has_sel,
    };
    graph.y_frame_selected = use_sel;
    graph.y_zoom = 1.0;
    graph.y_pan = 0.0;
    let bounds = if use_sel {
        selection.frame_bounds()
    } else if let Some(c) = params.cam
        && let (Some(a), Some(b)) = (c.keys.first(), c.keys.last())
    {
        Some((a.frame as usize, (b.frame as usize).max(a.frame as usize + 1)))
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
            graph.y_zoom = (graph.y_zoom * factor).clamp(0.1, 20.0);
        }
    }
    let (mid_down, delta) = ui.input(|i| (i.pointer.button_down(egui::PointerButton::Middle), i.pointer.delta()));
    if mid_down && (delta.x.abs() > 0.0 || delta.y.abs() > 0.0) {
        if delta.x.abs() > 0.0 {
            *nav.scroll_x = (cur_sx - delta.x).max(0.0);
            *nav.zoom_scroll_changed = true;
        }
        let h = (plot_rect.height() - 2.0 * GRAPH_PAD_Y).max(1.0);
        graph.y_pan = (graph.y_pan + (delta.y / h) / graph.y_zoom.max(0.1)).clamp(-25.0, 25.0);
        ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
    }
}

fn build_preview_keys(cam: &CameraTrack, drag: Option<&GraphKeyDrag>, len: usize, out: &mut Vec<CameraKey>) {
    out.clear();
    out.extend(cam.keys.iter().cloned());
    let Some(kd) = drag.filter(|d| d.camera_id == cam.id.0 && (d.frame_delta != 0 || d.value_delta.abs() > 1e-5)) else {
        return;
    };
    let max_f = (len.max(1) - 1) as i64;
    for k in out.iter_mut() {
        if !kd.frames.contains(&k.frame) {
            continue;
        }
        k.frame = (i64::from(k.frame) + i64::from(kd.frame_delta)).clamp(0, max_f) as u32;
        let next_v = kd.channel.clamp_val(kd.channel.key_val(k) + kd.value_delta);
        match kd.channel {
            GraphChannel::X => k.x = next_v,
            GraphChannel::Y => k.y = next_v,
            GraphChannel::Zoom => k.zoom = next_v,
            GraphChannel::Rotation => k.rotation = next_v,
        }
    }
    out.sort_by_key(|k| k.frame);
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
    for step in 0..=4 {
        let frac = step as f32 / 4.0;
        let y = plot_rect.top() + GRAPH_PAD_Y + frac * (plot_rect.height() - 2.0 * GRAPH_PAD_Y).max(1.0);
        painter.line_segment([pos2(plot_rect.left(), y), pos2(plot_rect.right(), y)], grid_stroke);
        let val = scale.val_of(y);
        let txt = if ch == GraphChannel::Zoom { format!("{val:.2}{}", ch.unit()) } else { format!("{val:.0}{}", ch.unit()) };
        painter.text(pos2(plot_rect.left() + 4.0, y - 2.0), Align2::LEFT_BOTTOM, txt, FontId::monospace(9.0), t.text_dim);
    }
    timeline_ruler::paint_adaptive_grid(painter, t, plot_rect, content_x0, p, fps, 0..=len.saturating_sub(1));
    let ph_x = content_x0 + (cur as f32 + 0.5) * p;
    if (plot_rect.left()..=plot_rect.right()).contains(&ph_x) {
        painter.line_segment([pos2(ph_x, plot_rect.top()), pos2(ph_x, plot_rect.bottom())], Stroke::new(1.6, PLAYHEAD_YELLOW));
    }
}

fn paint_key_marker(painter: &egui::Painter, t: &Tokens, center: Pos2, sel: bool, active: bool, breakdown: bool, col: Color32) {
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

fn is_preview_key_selected(
    kf: usize,
    cam_id: u64,
    len: usize,
    selection: &TimelineSelection,
    key_drag: Option<&GraphKeyDrag>,
) -> bool {
    if let Some(kd) = key_drag.filter(|d| d.camera_id == cam_id && d.frame_delta != 0) {
        let max_f = (len.max(1) - 1) as i64;
        if kd.frames.iter().any(|&orig| (i64::from(orig) + i64::from(kd.frame_delta)).clamp(0, max_f) as usize == kf) {
            return true;
        }
    }
    selection.contains_camera_frame(kf)
}

#[allow(clippy::too_many_arguments)]
fn paint_channel_curves(
    painter: &egui::Painter,
    t: &Tokens,
    cam_id: u64,
    keys: &[CameraKey],
    ch: GraphChannel,
    scale: ChannelScale,
    content_x0: f32,
    p: f32,
    first_vis: usize,
    last_vis: usize,
    len: usize,
    selection: &TimelineSelection,
    key_drag: Option<&GraphKeyDrag>,
    bezier_drag: Option<BezierHandleDrag>,
    active: bool,
    pts_scratch: &mut Vec<Pos2>,
) {
    let col = if active { ch.color() } else { ch.color().gamma_multiply(0.58) };
    let width = if active { 2.0 } else { 1.35 };
    for win in keys.windows(2) {
        let [a, b] = [&win[0], &win[1]];
        if (b.frame as usize) < first_vis || (a.frame as usize) > last_vis {
            continue;
        }
        let x0 = content_x0 + (a.frame as f32 + 0.5) * p;
        let x1 = content_x0 + (b.frame as f32 + 0.5) * p;
        let va = ch.key_val(a);
        let vb = ch.key_val(b);
        let interp = effective_segment_interp(cam_id, a, ch, bezier_drag);
        if interp == CameraInterp::Hold {
            let ya = scale.y_of(va);
            let yb = scale.y_of(vb);
            painter.line_segment([pos2(x0, ya), pos2(x1, ya)], Stroke::new(width, col));
            painter.line_segment([pos2(x1, ya), pos2(x1, yb)], Stroke::new(1.0, col.gamma_multiply(0.65)));
            continue;
        }
        pts_scratch.clear();
        for s in 0..=CURVE_SUBSTEPS {
            let t_norm = s as f64 / CURVE_SUBSTEPS as f64;
            let u = interp.eval_f64(t_norm);
            let val = ch.eval_segment(va, vb, u);
            pts_scratch.push(pos2(x0 + (x1 - x0) * (t_norm as f32), scale.y_of(val)));
        }
        painter.add(egui::Shape::line(pts_scratch.clone(), Stroke::new(width, col)));
    }
    for k in keys {
        let kf = k.frame as usize;
        if !(first_vis..=last_vis).contains(&kf) {
            continue;
        }
        let center = pos2(content_x0 + (kf as f32 + 0.5) * p, scale.y_of(ch.key_val(k)));
        let sel = is_preview_key_selected(kf, cam_id, len, selection, key_drag);
        paint_key_marker(painter, t, center, sel, active, k.breakdown, col);
    }
}

#[derive(Clone, Copy)]
struct BezierHandleVisual {
    seg_idx: usize,
    key_frame: u32,
    cp1: [f32; 2],
    cp2: [f32; 2],
    p0: Pos2,
    p1: Pos2,
    h1: Pos2,
    h2: Pos2,
}

#[allow(clippy::too_many_arguments)]
fn collect_active_bezier_handles(
    cam_id: u64,
    keys: &[CameraKey],
    ch: GraphChannel,
    scale: ChannelScale,
    content_x0: f32,
    p: f32,
    cur: usize,
    selection: &TimelineSelection,
    bezier_drag: Option<BezierHandleDrag>,
) -> Vec<BezierHandleVisual> {
    let mut out = Vec::new();
    let sel = selection.camera_frames();
    let has_sel = sel.is_some_and(|s| !s.is_empty());
    for (seg_idx, win) in keys.windows(2).enumerate() {
        let [a, b] = [&win[0], &win[1]];
        let show = if has_sel {
            sel.is_some_and(|s| s.contains(&(a.frame as usize)) || s.contains(&(b.frame as usize)))
        } else {
            (a.frame as usize..=b.frame as usize).contains(&cur)
        };
        let dragged = bezier_drag.is_some_and(|d| d.key_frame == a.frame || d.paired_key_frame == Some(a.frame));
        if !show && !dragged {
            continue;
        }
        let interp = effective_segment_interp(cam_id, a, ch, bezier_drag);
        let Some((cp1, cp2)) = canonical_bezier_cps(interp) else { continue };
        let x0 = content_x0 + (a.frame as f32 + 0.5) * p;
        let x1 = content_x0 + (b.frame as f32 + 0.5) * p;
        let y0 = scale.y_of(ch.key_val(a));
        let mut y1 = scale.y_of(ch.key_val(b));
        if (y1 - y0).abs() < 2.0 {
            y1 = y0 - 24.0;
        }
        let p0 = pos2(x0, y0);
        let p1 = pos2(x1, y1);
        let h1 = pos2(x0 + (x1 - x0) * cp1[0], y0 + (y1 - y0) * cp1[1]);
        let h2 = pos2(x0 + (x1 - x0) * cp2[0], y0 + (y1 - y0) * cp2[1]);
        out.push(BezierHandleVisual { seg_idx, key_frame: a.frame, cp1, cp2, p0, p1, h1, h2 });
    }
    out
}

fn paint_bezier_handles(painter: &egui::Painter, t: &Tokens, ch: GraphChannel, handles: &[BezierHandleVisual]) {
    let col = ch.color();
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
    keys: &[CameraKey],
    ch: GraphChannel,
    hv: &BezierHandleVisual,
    handle_idx: u8,
) -> BezierHandleDrag {
    let paired = if handle_idx == 1 && hv.seg_idx > 0 {
        let prev = &keys[hv.seg_idx - 1];
        canonical_bezier_cps(ch.key_interp(prev)).map(|(cp1, cp2)| (prev.frame, cp1, cp2))
    } else if handle_idx == 2 && hv.seg_idx + 2 < keys.len() {
        let next_k = &keys[hv.seg_idx + 1];
        canonical_bezier_cps(ch.key_interp(next_k)).map(|(cp1, cp2)| (next_k.frame, cp1, cp2))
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

#[allow(clippy::too_many_arguments)]
fn paired_segment_endpoints(
    pf: u32,
    handles: &[BezierHandleVisual],
    keys: &[CameraKey],
    ch: GraphChannel,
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
    let y0 = scale.y_of(ch.key_val(a));
    let mut y1 = scale.y_of(ch.key_val(b));
    if (y1 - y0).abs() < 2.0 {
        y1 = y0 - 24.0;
    }
    Some((pos2(x0, y0), pos2(x1, y1)))
}

#[allow(clippy::too_many_arguments)]
fn update_bezier_drag(
    pos: Pos2,
    handles: &[BezierHandleVisual],
    keys: &[CameraKey],
    scale: ChannelScale,
    content_x0: f32,
    p: f32,
    graph: &mut CameraGraphState,
) {
    let Some(mut bd) = graph.bezier_drag else { return };
    let Some(hv) = handles.iter().find(|h| h.key_frame == bd.key_frame) else { return };
    let dx = (hv.p1.x - hv.p0.x).max(1.0);
    let dy = if (hv.p1.y - hv.p0.y).abs() < 2.0 { -24.0 } else { hv.p1.y - hv.p0.y };
    let mut nx = ((pos.x - hv.p0.x) / dx).clamp(0.0, 1.0);
    if !graph.weighted_tangents {
        nx = if bd.handle_idx == 1 { 0.33 } else { 0.67 };
    }
    let ny = ((pos.y - hv.p0.y) / dy).clamp(-MAX_BEZIER_Y, MAX_BEZIER_Y);
    if bd.handle_idx == 1 {
        bd.cp1 = [nx, ny];
    } else {
        bd.cp2 = [nx, ny];
    }
    if graph.unified_tangents
        && let Some(pf) = bd.paired_key_frame
        && let Some((pp0, pp1)) = paired_segment_endpoints(pf, handles, keys, bd.channel, scale, content_x0, p)
    {
        let p_dx = (pp1.x - pp0.x).max(1.0);
        let p_dy = if (pp1.y - pp0.y).abs() < 2.0 { -24.0 } else { pp1.y - pp0.y };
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

#[allow(clippy::too_many_arguments)]
fn find_hit_key(
    pos: Pos2,
    cam: &CameraTrack,
    content_x0: f32,
    p: f32,
    scales: &[ChannelScale; 4],
    graph: &CameraGraphState,
) -> Option<(u32, GraphChannel)> {
    let active = graph.active_channel;
    for ch in std::iter::once(active).chain(GraphChannel::ALL.into_iter().filter(|&c| c != active)) {
        let idx = ch as usize;
        if !graph.visible[idx] {
            continue;
        }
        if let Some(k) = cam.keys.iter().find(|k| {
            let pt = pos2(content_x0 + (k.frame as f32 + 0.5) * p, scales[idx].y_of(ch.key_val(k)));
            pos.distance(pt) <= KEY_HIT_PX
        }) {
            return Some((k.frame, ch));
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn handle_graph_drag_start(
    ui: &egui::Ui,
    pos: Pos2,
    cam: &CameraTrack,
    content_x0: f32,
    p: f32,
    cur: usize,
    scales: &[ChannelScale; 4],
    handles: &[BezierHandleVisual],
    selection: &mut TimelineSelection,
    cam_ui: &mut CameraUiState<'_>,
) {
    for hv in handles {
        if pos.distance(hv.h1) <= HANDLE_HIT_PX {
            cam_ui.graph.bezier_drag = Some(build_paired_bezier_drag(cam.id.0, &cam.keys, cam_ui.graph.active_channel, hv, 1));
            cam_ui.graph.box_select = None;
            return;
        }
        if pos.distance(hv.h2) <= HANDLE_HIT_PX {
            cam_ui.graph.bezier_drag = Some(build_paired_bezier_drag(cam.id.0, &cam.keys, cam_ui.graph.active_channel, hv, 2));
            cam_ui.graph.box_select = None;
            return;
        }
    }
    if !cam.locked && let Some((kf, ch)) = find_hit_key(pos, cam, content_x0, p, scales, cam_ui.graph) {
        cam_ui.graph.active_channel = ch;
        let ctrl = ui.input(|i| i.modifiers.ctrl || i.modifiers.command);
        if !selection.contains_camera_frame(kf as usize) {
            selection.select_camera_frame(kf as usize, ctrl);
            *cam_ui.key_anchor = Some(kf as usize);
        }
        let frames: Vec<u32> = selection
            .camera_frames()
            .map(|s| s.iter().filter_map(|&f| cam.key_at(f as u32).map(|k| k.frame)).collect())
            .filter(|v: &Vec<u32>| !v.is_empty())
            .unwrap_or_else(|| vec![kf]);
        let start_val = cam.key_at(kf).map_or(0.0, |k| ch.key_val(k));
        let ch_scale = scales[ch as usize];
        cam_ui.graph.key_drag = Some(GraphKeyDrag {
            camera_id: cam.id.0,
            channel: ch,
            grab_frame: kf,
            frames,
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
    let ph_x = content_x0 + (cur as f32 + 0.5) * p;
    if (pos.x - ph_x).abs() <= PLAYHEAD_HIT_PX {
        cam_ui.graph.playhead_drag = true;
        cam_ui.graph.box_select = None;
        return;
    }
    cam_ui.graph.box_select = Some((pos, pos));
}

#[allow(clippy::too_many_arguments)]
fn update_key_drag(
    ui: &egui::Ui,
    pos: Pos2,
    p: f32,
    scales: &[ChannelScale; 4],
    locks: CameraChannelLocks,
    graph: &mut CameraGraphState,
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
    kd.frame_delta = if kd.axis_lock == KeyDragAxisLock::Vertical { 0 } else { (delta.x / p).round() as i32 };
    let scale = ChannelScale {
        min_v: kd.locked_scale.0,
        max_v: kd.locked_scale.1,
        rect: scales[kd.channel as usize].rect,
    };
    let val_span = scale.span();
    let plot_h = (scale.rect.height() - 2.0 * GRAPH_PAD_Y).max(1.0);
    kd.value_delta = if kd.axis_lock == KeyDragAxisLock::Horizontal || kd.channel.is_locked(locks) {
        0.0
    } else {
        -(delta.y / plot_h) * val_span
    };
    if kd.frame_delta != 0 || kd.value_delta.abs() > 1e-4 {
        kd.moved = true;
    }
    let show_f = (i64::from(kd.grab_frame) + i64::from(kd.frame_delta)).max(0) + 1;
    let show_v = kd.channel.clamp_val(kd.start_val + kd.value_delta);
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

#[allow(clippy::too_many_arguments)]
fn commit_key_drag(
    kd: GraphKeyDrag,
    cam: &CameraTrack,
    len: usize,
    locks: CameraChannelLocks,
    selection: &mut TimelineSelection,
    res: &mut CameraMenuResult,
) {
    if !kd.moved {
        return;
    }
    let max_f = (len.max(1) - 1) as i64;
    let mut edits = Vec::with_capacity(kd.frames.len());
    let mut new_sel = Vec::with_capacity(kd.frames.len());
    for orig_f in kd.frames {
        let Some(src) = cam.key_at(orig_f) else { continue };
        let nf = (i64::from(orig_f) + i64::from(kd.frame_delta)).clamp(0, max_f) as u32;
        let mut obj = serde_json::Map::new();
        obj.insert("origFrame".into(), json!(orig_f));
        obj.insert("newFrame".into(), json!(nf));
        if !kd.channel.is_locked(locks) && kd.value_delta.abs() > 1e-5 {
            let nv = kd.channel.clamp_val(kd.channel.key_val(src) + kd.value_delta);
            obj.insert(kd.channel.json_value_field().into(), json!(nv));
        }
        edits.push(Value::Object(obj));
        new_sel.push(nf as usize);
    }
    if !edits.is_empty() {
        res.stop = true;
        res.actions.push(("animation.camera.editKeys", json!({ "cameraId": cam.id.0, "edits": edits, "slideBreakdowns": true })));
        selection.set_camera_frames(new_sel);
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_graph_drag_stop(
    ui: &egui::Ui,
    cam: &CameraTrack,
    content_x0: f32,
    p: f32,
    len: usize,
    scales: &[ChannelScale; 4],
    locks: CameraChannelLocks,
    selection: &mut TimelineSelection,
    graph: &mut CameraGraphState,
    res: &mut CameraMenuResult,
) {
    if let Some(kd) = graph.key_drag.take() {
        commit_key_drag(kd, cam, len, locks, selection, res);
    } else if let Some(bd) = graph.bezier_drag.take() {
        let field = bd.channel.json_interp_field();
        let mut edits = vec![json!({
            "origFrame": bd.key_frame,
            "newFrame": bd.key_frame,
            field: { "bezier": { "cp1": bd.cp1, "cp2": bd.cp2 } },
        })];
        if graph.unified_tangents && let Some(pf) = bd.paired_key_frame {
            edits.push(json!({
                "origFrame": pf,
                "newFrame": pf,
                field: { "bezier": { "cp1": bd.paired_cp1, "cp2": bd.paired_cp2 } },
            }));
        }
        res.stop = true;
        res.actions.push(("animation.camera.editKeys", json!({ "cameraId": bd.camera_id, "edits": edits })));
    } else if graph.playhead_drag {
        graph.playhead_drag = false;
    } else if let Some((a, b)) = graph.box_select.take() {
        let box_rect = Rect::from_two_pos(a, b);
        let mut hit_frames = BTreeSet::new();
        for k in &cam.keys {
            let x = content_x0 + (k.frame as f32 + 0.5) * p;
            if GraphChannel::ALL.iter().any(|&ch| graph.visible[ch as usize] && box_rect.contains(pos2(x, scales[ch as usize].y_of(ch.key_val(k))))) {
                hit_frames.insert(k.frame as usize);
            }
        }
        let (ctrl, shift) = ui.input(|i| (i.modifiers.ctrl || i.modifiers.command, i.modifiers.shift));
        if shift {
            let mut merged = selection.camera_frames().cloned().unwrap_or_default();
            merged.extend(hit_frames);
            selection.set_camera_frames(merged);
        } else if ctrl {
            let mut merged = selection.camera_frames().cloned().unwrap_or_default();
            for f in hit_frames {
                if !merged.remove(&f) {
                    merged.insert(f);
                }
            }
            selection.set_camera_frames(merged);
        } else if !hit_frames.is_empty() {
            selection.set_camera_frames(hit_frames);
        } else {
            selection.clear();
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_graph_click(
    ui: &egui::Ui,
    pos: Pos2,
    cam: &CameraTrack,
    content_x0: f32,
    p: f32,
    scales: &[ChannelScale; 4],
    selection: &mut TimelineSelection,
    cam_ui: &mut CameraUiState<'_>,
) {
    if let Some((kf, ch)) = find_hit_key(pos, cam, content_x0, p, scales, cam_ui.graph) {
        cam_ui.graph.active_channel = ch;
        let ctrl = ui.input(|i| i.modifiers.ctrl || i.modifiers.command);
        if ui.input(|i| i.modifiers.shift) {
            let anchor = cam_ui.key_anchor.unwrap_or(kf as usize);
            let all_frames: Vec<usize> = cam.keys.iter().map(|k| k.frame as usize).collect();
            selection.select_camera_range(&all_frames, anchor, kf as usize, ctrl);
        } else {
            selection.select_camera_frame(kf as usize, ctrl);
            *cam_ui.key_anchor = Some(kf as usize);
        }
    } else if !ui.input(|i| i.modifiers.ctrl || i.modifiers.command) {
        selection.clear();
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

#[allow(clippy::too_many_arguments)]
fn handle_graph_interaction(
    ui: &mut egui::Ui,
    t: &Tokens,
    plot_rect: Rect,
    cam: &CameraTrack,
    scroll: &mut GraphRulerScroll<'_>,
    p: f32,
    len: usize,
    cur: usize,
    scales: &[ChannelScale; 4],
    handles: &[BezierHandleVisual],
    locks: CameraChannelLocks,
    selection: &mut TimelineSelection,
    cam_ui: &mut CameraUiState<'_>,
    res: &mut CameraMenuResult,
) {
    let cur_sx = timeline_ruler::clamp_render_scroll_x(*scroll.scroll_x, scroll.max_sx);
    let content_x0 = plot_rect.left() - cur_sx;
    let resp = ui.interact(plot_rect, egui::Id::unique("tl-cam-graph-plot"), Sense::click_and_drag());
    let ph_x = content_x0 + (cur as f32 + 0.5) * p;
    let no_other_drag = cam_ui.graph.key_drag.is_none() && cam_ui.graph.bezier_drag.is_none() && cam_ui.graph.box_select.is_none();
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
        handle_graph_drag_start(ui, pos, cam, content_x0, p, cur, scales, handles, selection, cam_ui);
    }
    if resp.dragged_by(egui::PointerButton::Primary)
        && let Some(pos) = pointer
    {
        if cam_ui.graph.bezier_drag.is_some() {
            let active_scale = scales[cam_ui.graph.active_channel as usize];
            update_bezier_drag(pos, handles, &cam.keys, active_scale, content_x0, p, cam_ui.graph);
        } else if cam_ui.graph.key_drag.is_some() {
            update_key_drag(ui, pos, p, scales, locks, cam_ui.graph);
        } else if cam_ui.graph.playhead_drag {
            let dt = ui.input(|i| i.unstable_dt);
            let (target, edge_sx) = timeline_ruler::scrub_frame_with_edge_scroll(timeline_ruler::ScrubEdgeParams {
                pointer_x: pos.x,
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
        } else if let Some((start, _)) = cam_ui.graph.box_select {
            cam_ui.graph.box_select = Some((start, pos));
        }
    }
    if let Some((a, b)) = cam_ui.graph.box_select {
        let box_rect = Rect::from_two_pos(a, b);
        ui.painter().with_clip_rect(plot_rect).rect_filled(box_rect, CornerRadius::ZERO, t.accent_soft.gamma_multiply(0.35));
        ui.painter().with_clip_rect(plot_rect).rect_stroke(box_rect, CornerRadius::ZERO, Stroke::new(1.0, t.accent), StrokeKind::Inside);
    }
    if resp.drag_stopped() {
        handle_graph_drag_stop(ui, cam, content_x0, p, len, scales, locks, selection, cam_ui.graph, res);
    }
    if resp.clicked() && let Some(pos) = pointer {
        handle_graph_click(ui, pos, cam, content_x0, p, scales, selection, cam_ui);
    }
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
        ui.painter().text(pos2(hdr.left() + 6.0, hdr.center().y), Align2::LEFT_CENTER, "CAMERA OUTLINER", FontId::monospace(9.5), t.text_dim);
    }
    let tree_rect = Rect::from_min_max(pos2(outliner_rect.left(), outliner_rect.top() + outliner_hdr_h), outliner_rect.max);
    paint_maya_outliner(ui, t, tree_rect, params, cam_ui, res);

    let len = params.tl.duration.max(1);
    let cur = params.tl.current.min(len - 1);
    if plot_rect.height() >= 16.0 && plot_rect.width() >= 16.0 {
        cam_ui.graph.last_plot_rect = Some(plot_rect);
        apply_pending_fit(params, plot_rect, selection, cam_ui.graph);
        let max_sx_before = ((len as f32 * *params.pitch) - plot_rect.width()).max(0.0);
        let mut nav = GraphNavCtx {
            pitch: params.pitch,
            max_pitch: params.max_pitch,
            scroll_x: params.scroll_x,
            max_sx: max_sx_before,
            zoom_scroll_changed: params.zoom_scroll_changed,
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
    let first_vis = (((plot_rect.left() - content_x0) / p).floor().max(0.0) as usize).min(len - 1);
    let last_vis = (((plot_rect.right() - content_x0) / p).ceil().max(0.0) as usize).min(len - 1);

    let mut preview_keys = Vec::new();
    if let Some(c) = params.cam {
        build_preview_keys(c, cam_ui.graph.key_drag.as_ref(), len, &mut preview_keys);
    }
    let scale_keys: &[CameraKey] = if cam_ui.graph.key_drag.is_some() {
        params.cam.map_or(&preview_keys[..], |c| c.keys.as_slice())
    } else {
        &preview_keys[..]
    };
    let mut scales = [
        channel_scale(GraphChannel::X, scale_keys, selection, cam_ui.graph, plot_rect),
        channel_scale(GraphChannel::Y, scale_keys, selection, cam_ui.graph, plot_rect),
        channel_scale(GraphChannel::Zoom, scale_keys, selection, cam_ui.graph, plot_rect),
        channel_scale(GraphChannel::Rotation, scale_keys, selection, cam_ui.graph, plot_rect),
    ];
    if let Some(kd) = &cam_ui.graph.key_drag {
        scales[kd.channel as usize] = ChannelScale {
            min_v: kd.locked_scale.0,
            max_v: kd.locked_scale.1,
            rect: plot_rect,
        };
    }

    let active_ch = cam_ui.graph.active_channel;
    let painter = ui.painter().with_clip_rect(plot_rect);
    paint_graph_grid_and_axes(&painter, t, plot_rect, scales[active_ch as usize], active_ch, content_x0, p, params.tl.fps, len, cur);

    let Some(c) = params.cam else { return };
    let mut pts_scratch = std::mem::take(&mut cam_ui.graph.curve_pts_scratch);
    for ch in GraphChannel::ALL {
        let idx = ch as usize;
        if cam_ui.graph.visible[idx] && ch != active_ch {
            paint_channel_curves(&painter, t, c.id.0, &preview_keys, ch, scales[idx], content_x0, p, first_vis, last_vis, len, selection, cam_ui.graph.key_drag.as_ref(), cam_ui.graph.bezier_drag, false, &mut pts_scratch);
        }
    }
    if cam_ui.graph.visible[active_ch as usize] {
        paint_channel_curves(&painter, t, c.id.0, &preview_keys, active_ch, scales[active_ch as usize], content_x0, p, first_vis, last_vis, len, selection, cam_ui.graph.key_drag.as_ref(), cam_ui.graph.bezier_drag, true, &mut pts_scratch);
    }
    cam_ui.graph.curve_pts_scratch = pts_scratch;

    let handles = if cam_ui.graph.visible[active_ch as usize] {
        collect_active_bezier_handles(c.id.0, &preview_keys, active_ch, scales[active_ch as usize], content_x0, p, cur, selection, cam_ui.graph.bezier_drag)
    } else {
        Vec::new()
    };
    paint_bezier_handles(&painter, t, active_ch, &handles);

    let locks = locks_for_cam(params.locks_by_cam, c.id.0);
    let mut interact_scroll = GraphRulerScroll {
        scroll_x: params.scroll_x,
        max_sx: render_max_sx,
        zoom_scroll_changed: params.zoom_scroll_changed,
    };
    handle_graph_interaction(ui, t, plot_rect, c, &mut interact_scroll, p, len, cur, &scales, &handles, locks, selection, cam_ui, res);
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
        assert_eq!(g.visible, [true; 4]);

        // Plain click isolates Y.
        apply_outliner_channel_click(&mut g, GraphChannel::Y, false, false);
        assert_eq!(g.visible, [false, true, false, false]);
        assert_eq!(g.active_channel, GraphChannel::Y);

        // Ctrl+Click adds Rotation without hiding Y.
        apply_outliner_channel_click(&mut g, GraphChannel::Rotation, true, false);
        assert_eq!(g.visible, [false, true, false, true]);
        assert_eq!(g.active_channel, GraphChannel::Rotation);

        // Ctrl+Click toggles Rotation off again.
        apply_outliner_channel_click(&mut g, GraphChannel::Rotation, true, false);
        assert_eq!(g.visible, [false, true, false, false]);
        assert_eq!(g.active_channel, GraphChannel::Y);

        // Shift+Click from Y to Rotation selects [Y, Zoom, Rotation].
        apply_outliner_channel_click(&mut g, GraphChannel::Y, false, false);
        apply_outliner_channel_click(&mut g, GraphChannel::Rotation, false, true);
        assert_eq!(g.visible, [false, true, true, true]);

        // Clicking parent camera restores all 4 channels.
        apply_outliner_camera_click(&mut g);
        assert_eq!(g.visible, [true; 4]);
    }

    #[test]
    fn mark_camera_rename_active_sets_active_without_deadlock() {
        let ctx = egui::Context::default();
        mark_camera_rename_active(&ctx);
        assert!(camera_rename_active(&ctx));
    }
}
