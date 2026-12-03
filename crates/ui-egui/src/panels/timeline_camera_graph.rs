//! Interactive 2D Camera Graph Editor with per-channel `[0, 1]` speed curves, Bezier handles,
//! auto-fit Y-scale, Frame All/Selected, box selection, and compact Camera/Graph toolbar.

use egui::{Color32, CornerRadius, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, pos2, vec2};
use photocraft_doc::camera::MAX_BEZIER_Y;
use photocraft_doc::{CameraInterp, CameraKey, CameraPose, CameraTrack, Document};
use serde_json::{Value, json};

use crate::panels::timeline_camera::{
    CameraMenuResult, CameraUiState, interp_key_str, paint_camera_dirty_banner, paint_camera_rig_switcher,
};
use crate::panels::timeline_ui::TimelineSelection;
use crate::theme::Tokens;

const CURVE_SUBSTEPS: usize = 20;
const GRAPH_PAD_Y: f32 = 10.0;
const HANDLE_HIT_PX: f32 = 9.0;
const KEY_HIT_PX: f32 = 8.0;
const TOOLBAR_H: f32 = 24.0;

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

    pub fn json_interp_field(self) -> &'static str {
        match self {
            Self::X => "interpX",
            Self::Y => "interpY",
            Self::Zoom => "interpZoom",
            Self::Rotation => "interpRot",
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

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct BezierHandleDrag {
    pub camera_id: u64,
    pub key_frame: u32,
    pub channel: GraphChannel,
    pub handle_idx: u8,
    pub cp1: [f32; 2],
    pub cp2: [f32; 2],
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct CameraGraphState {
    pub visible: [bool; 4],
    pub active_channel: GraphChannel,
    pub apply_all_channels: bool,
    pub y_frame_selected: bool,
    pub box_select: Option<(Pos2, Pos2)>,
    pub bezier_drag: Option<BezierHandleDrag>,
}

impl Default for CameraGraphState {
    fn default() -> Self {
        Self {
            visible: [true; 4],
            active_channel: GraphChannel::X,
            apply_all_channels: false,
            y_frame_selected: false,
            box_select: None,
            bezier_drag: None,
        }
    }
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
        let norm = ((val - self.min_v) / span).clamp(-0.25, 1.25);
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
}

fn channel_scale(ch: GraphChannel, keys: &[CameraKey], selection: &TimelineSelection, frame_selected: bool, rect: Rect) -> ChannelScale {
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    let sel = selection.camera_frames();
    for k in keys {
        if frame_selected && let Some(s) = sel && !s.contains(&(k.frame as usize)) {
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
    if !lo.is_finite() || !hi.is_finite() {
        let half = ch.default_half_span();
        let center = if ch == GraphChannel::Zoom { 1.0 } else { 0.0 };
        return ChannelScale { min_v: center - half, max_v: center + half, rect };
    }
    let span = hi - lo;
    if span < 1e-3 {
        let half = ch.default_half_span();
        ChannelScale { min_v: lo - half, max_v: hi + half, rect }
    } else {
        let pad = span * 0.16;
        ChannelScale { min_v: lo - pad, max_v: hi + pad, rect }
    }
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

fn effective_segment_interp(cam_id: u64, k: &CameraKey, ch: GraphChannel, drag: Option<BezierHandleDrag>) -> CameraInterp {
    if let Some(d) = drag
        && d.camera_id == cam_id
        && d.key_frame == k.frame
        && d.channel == ch
    {
        return CameraInterp::Bezier { cp1: d.cp1, cp2: d.cp2 }.sanitized();
    }
    ch.key_interp(k)
}

fn preset_json_value(interp: CameraInterp) -> Value {
    json!(interp_key_str(interp))
}

fn apply_interp_to_targets(
    cam: &CameraTrack,
    cur: usize,
    selection: &TimelineSelection,
    graph: &CameraGraphState,
    interp: CameraInterp,
    res: &mut CameraMenuResult,
) {
    let mut frames: Vec<u32> = selection
        .camera_frames()
        .map(|s| s.iter().filter_map(|&f| cam.key_at(f as u32).map(|k| k.frame)).collect())
        .unwrap_or_default();
    if frames.is_empty() {
        if let Some(k) = cam.keys.iter().rfind(|k| (k.frame as usize) <= cur).or_else(|| cam.keys.first()) {
            frames.push(k.frame);
        } else {
            frames.push(cur as u32);
        }
    }
    res.stop = true;
    for f in frames {
        let payload = if graph.apply_all_channels {
            json!({
                "cameraId": cam.id.0,
                "frame": f,
                "interp": preset_json_value(interp),
                "clearChannelInterps": true,
            })
        } else {
            json!({
                "cameraId": cam.id.0,
                "frame": f,
                graph.active_channel.json_interp_field(): preset_json_value(interp),
            })
        };
        res.actions.push(("animation.camera.setKey", payload));
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_graph_left_controls(
    ui: &mut egui::Ui,
    t: &Tokens,
    left_rect: Rect,
    cam: Option<&CameraTrack>,
    cur: usize,
    len: usize,
    selection: &TimelineSelection,
    graph: &mut CameraGraphState,
    res: &mut CameraMenuResult,
) {
    ui.painter().rect_filled(left_rect, CornerRadius::ZERO, t.card);
    ui.painter().line_segment([left_rect.right_top(), left_rect.right_bottom()], Stroke::new(1.0, t.card_border));

    ui.scope_builder(egui::UiBuilder::new().max_rect(left_rect.shrink(4.0)), |ui| {
        ui.label(RichText::new("Channels").small().strong().color(t.text_dim));
        ui.horizontal_wrapped(|ui| {
            for ch in GraphChannel::ALL {
                let idx = ch as usize;
                let vis = graph.visible[idx];
                let active = graph.active_channel == ch;
                let col = ch.color();
                let label = RichText::new(ch.label()).small().color(if vis { col } else { t.text_dim });
                let btn = egui::Button::new(label)
                    .fill(if active { t.accent_soft } else if vis { t.field } else { t.chrome })
                    .stroke(Stroke::new(if active { 1.4 } else { 1.0 }, if active { col } else { t.field_border }))
                    .min_size(vec2(30.0, 18.0));
                let resp = ui.add(btn).on_hover_text("Click: activate channel | Ctrl+Click: show/hide");
                if resp.clicked() {
                    if ui.input(|i| i.modifiers.ctrl || i.modifiers.command) {
                        graph.visible[idx] = !graph.visible[idx];
                    } else {
                        graph.visible[idx] = true;
                        graph.active_channel = ch;
                    }
                }
            }
        });
        ui.add_space(3.0);
        ui.horizontal_wrapped(|ui| {
            if ui.add(egui::Button::new(RichText::new("Fit All").small()).min_size(vec2(46.0, 18.0))).clicked() {
                graph.y_frame_selected = false;
                if let Some(c) = cam
                    && let (Some(a), Some(b)) = (c.keys.first(), c.keys.last())
                {
                    res.fit_frame_range = Some((a.frame as usize, (b.frame as usize).max(a.frame as usize + 1)));
                } else {
                    res.fit_frame_range = Some((0, len.saturating_sub(1)));
                }
            }
            let has_sel = selection.camera_frames().is_some_and(|s| !s.is_empty());
            if ui
                .add_enabled(has_sel, egui::Button::new(RichText::new("Fit Sel").small()).min_size(vec2(46.0, 18.0)))
                .clicked()
            {
                graph.y_frame_selected = true;
                if let Some((a, b)) = selection.frame_bounds() {
                    res.fit_frame_range = Some((a, b.max(a + 1)));
                }
            }
        });
        ui.add_space(3.0);
        ui.horizontal(|ui| {
            ui.label(RichText::new("Curve").small().color(t.text_dim));
            ui.checkbox(&mut graph.apply_all_channels, RichText::new("All").small());
        });
        if let Some(c) = cam {
            ui.horizontal_wrapped(|ui| {
                for (val, lbl) in [
                    (CameraInterp::Linear, "Lin"),
                    (CameraInterp::EaseIn, "In"),
                    (CameraInterp::EaseOut, "Out"),
                    (CameraInterp::EaseInOut, "InOut"),
                    (CameraInterp::Hold, "Hold"),
                ] {
                    if ui.add(egui::Button::new(RichText::new(lbl).small()).min_size(vec2(28.0, 17.0))).clicked() {
                        apply_interp_to_targets(c, cur, selection, graph, val, res);
                    }
                }
            });
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn paint_graph_top_toolbar(
    ui: &mut egui::Ui,
    t: &Tokens,
    doc: Option<&Document>,
    cam: Option<&CameraTrack>,
    cur: usize,
    auto_key: bool,
    free_preview: Option<(u64, usize, CameraPose)>,
    cam_ui: &mut CameraUiState<'_>,
    res: &mut CameraMenuResult,
) {
    ui.horizontal(|ui| {
        if let Some(c) = cam {
            paint_camera_rig_switcher(ui, t, doc, c, cur, cam_ui.rename_buf, true, res);
            ui.separator();
            if ui.small_button("< Key").on_hover_text("Previous Camera Keyframe (Ctrl+Alt+Left)").clicked() {
                res.stop = true;
                res.actions.push(("animation.camera.prevKey", json!({ "cameraId": c.id.0 })));
            }
            if ui.small_button("Key >").on_hover_text("Next Camera Keyframe (Ctrl+Alt+Right)").clicked() {
                res.stop = true;
                res.actions.push(("animation.camera.nextKey", json!({ "cameraId": c.id.0 })));
            }
            let mut ak = auto_key;
            if ui.checkbox(&mut ak, RichText::new("Auto-Key").small()).clicked() {
                res.set_auto_key = Some(ak);
            }
            paint_camera_dirty_banner(ui, t, c, cur, auto_key, free_preview, res);
        } else {
            ui.weak("Enable 2D Camera to edit speed curves.");
            if crate::widgets::secondary_button(ui, "Add 2D Camera", 0.0).clicked() {
                res.stop = true;
                res.actions.push(("animation.camera.enable", json!({ "enabled": true })));
            }
        }
    });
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
    first_vis: usize,
    last_vis: usize,
    cur: usize,
) {
    painter.rect_filled(plot_rect, CornerRadius::ZERO, t.chrome);
    let grid_stroke = Stroke::new(1.0, t.card_border.gamma_multiply(0.55));
    for step in 0..=4 {
        let frac = step as f32 / 4.0;
        let y = plot_rect.top() + GRAPH_PAD_Y + frac * (plot_rect.height() - 2.0 * GRAPH_PAD_Y).max(1.0);
        painter.line_segment([pos2(plot_rect.left(), y), pos2(plot_rect.right(), y)], grid_stroke);
        let val = scale.val_of(y);
        let txt = if ch == GraphChannel::Zoom {
            format!("{val:.2}{}", ch.unit())
        } else {
            format!("{val:.0}{}", ch.unit())
        };
        painter.text(pos2(plot_rect.left() + 4.0, y - 2.0), egui::Align2::LEFT_BOTTOM, txt, egui::FontId::monospace(9.0), t.text_dim);
    }

    let frame_step = if p < 8.0 { 10 } else if p < 14.0 { 5 } else { 1 };
    for f in first_vis..=last_vis {
        if !f.is_multiple_of(frame_step) {
            continue;
        }
        let x = content_x0 + (f as f32 + 0.5) * p;
        painter.line_segment([pos2(x, plot_rect.top()), pos2(x, plot_rect.bottom())], Stroke::new(1.0, t.card_border.gamma_multiply(0.35)));
    }
    let ph_x = content_x0 + (cur as f32 + 0.5) * p;
    if (plot_rect.left()..=plot_rect.right()).contains(&ph_x) {
        painter.line_segment([pos2(ph_x, plot_rect.top()), pos2(ph_x, plot_rect.bottom())], Stroke::new(1.5, t.accent));
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_channel_curves(
    painter: &egui::Painter,
    t: &Tokens,
    cam: &CameraTrack,
    ch: GraphChannel,
    scale: ChannelScale,
    content_x0: f32,
    p: f32,
    first_vis: usize,
    last_vis: usize,
    selection: &TimelineSelection,
    bezier_drag: Option<BezierHandleDrag>,
    active: bool,
) {
    let col = if active { ch.color() } else { ch.color().gamma_multiply(0.6) };
    let width = if active { 2.0 } else { 1.35 };
    for win in cam.keys.windows(2) {
        let [a, b] = [&win[0], &win[1]];
        if (b.frame as usize) < first_vis || (a.frame as usize) > last_vis {
            continue;
        }
        let x0 = content_x0 + (a.frame as f32 + 0.5) * p;
        let x1 = content_x0 + (b.frame as f32 + 0.5) * p;
        let va = ch.key_val(a);
        let vb = ch.key_val(b);
        let interp = effective_segment_interp(cam.id.0, a, ch, bezier_drag);
        if interp == CameraInterp::Hold {
            let ya = scale.y_of(va);
            let yb = scale.y_of(vb);
            painter.line_segment([pos2(x0, ya), pos2(x1, ya)], Stroke::new(width, col));
            painter.line_segment([pos2(x1, ya), pos2(x1, yb)], Stroke::new(1.0, col.gamma_multiply(0.65)));
            continue;
        }
        let mut pts = Vec::with_capacity(CURVE_SUBSTEPS + 1);
        for s in 0..=CURVE_SUBSTEPS {
            let t_norm = s as f64 / CURVE_SUBSTEPS as f64;
            let u = interp.eval_f64(t_norm);
            let val = ch.eval_segment(va, vb, u);
            let px = x0 + (x1 - x0) * (t_norm as f32);
            pts.push(pos2(px, scale.y_of(val)));
        }
        painter.add(egui::Shape::line(pts, Stroke::new(width, col)));
    }

    for k in &cam.keys {
        let kf = k.frame as usize;
        if !(first_vis..=last_vis).contains(&kf) {
            continue;
        }
        let cx = content_x0 + (kf as f32 + 0.5) * p;
        let cy = scale.y_of(ch.key_val(k));
        let sel = selection.contains_camera_frame(kf);
        let r = if sel { 4.8 } else if active { 4.0 } else { 3.0 };
        painter.circle_filled(pos2(cx, cy), r, if sel { t.accent_text } else { col });
        painter.circle_stroke(pos2(cx, cy), r, Stroke::new(1.0, t.card));
    }
}

struct BezierHandleVisual {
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
    cam: &CameraTrack,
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
    for win in cam.keys.windows(2) {
        let [a, b] = [&win[0], &win[1]];
        let show = if has_sel {
            sel.is_some_and(|s| s.contains(&(a.frame as usize)))
        } else {
            (a.frame as usize..=b.frame as usize).contains(&cur)
        };
        if !show && bezier_drag.is_none_or(|d| d.key_frame != a.frame) {
            continue;
        }
        let interp = effective_segment_interp(cam.id.0, a, ch, bezier_drag);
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
        out.push(BezierHandleVisual { key_frame: a.frame, cp1, cp2, p0, p1, h1, h2 });
    }
    out
}

fn paint_bezier_handles(painter: &egui::Painter, t: &Tokens, ch: GraphChannel, handles: &[BezierHandleVisual]) {
    let col = ch.color();
    for hv in handles {
        painter.line_segment([hv.p0, hv.h1], Stroke::new(1.1, col.gamma_multiply(0.8)));
        painter.line_segment([hv.p1, hv.h2], Stroke::new(1.1, col.gamma_multiply(0.8)));
        for hp in [hv.h1, hv.h2] {
            painter.circle_filled(hp, 4.2, t.card);
            painter.circle_stroke(hp, 4.2, Stroke::new(1.4, col));
        }
    }
}

fn handle_graph_drag_start(
    pos: Pos2,
    cam: &CameraTrack,
    handles: &[BezierHandleVisual],
    graph: &mut CameraGraphState,
) {
    for hv in handles {
        if pos.distance(hv.h1) <= HANDLE_HIT_PX {
            graph.bezier_drag = Some(BezierHandleDrag {
                camera_id: cam.id.0,
                key_frame: hv.key_frame,
                channel: graph.active_channel,
                handle_idx: 1,
                cp1: hv.cp1,
                cp2: hv.cp2,
            });
            graph.box_select = None;
            return;
        }
        if pos.distance(hv.h2) <= HANDLE_HIT_PX {
            graph.bezier_drag = Some(BezierHandleDrag {
                camera_id: cam.id.0,
                key_frame: hv.key_frame,
                channel: graph.active_channel,
                handle_idx: 2,
                cp1: hv.cp1,
                cp2: hv.cp2,
            });
            graph.box_select = None;
            return;
        }
    }
    graph.box_select = Some((pos, pos));
}

#[allow(clippy::too_many_arguments)]
fn handle_graph_drag_stop(
    ui: &egui::Ui,
    cam: &CameraTrack,
    content_x0: f32,
    p: f32,
    scales: &[ChannelScale; 4],
    selection: &mut TimelineSelection,
    graph: &mut CameraGraphState,
    res: &mut CameraMenuResult,
) {
    if let Some(bd) = graph.bezier_drag.take() {
        res.stop = true;
        res.actions.push((
            "animation.camera.setKey",
            json!({
                "cameraId": bd.camera_id,
                "frame": bd.key_frame,
                bd.channel.json_interp_field(): { "bezier": { "cp1": bd.cp1, "cp2": bd.cp2 } },
            }),
        ));
    } else if let Some((a, b)) = graph.box_select.take() {
        let box_rect = Rect::from_two_pos(a, b);
        let mut hit_frames = Vec::new();
        for k in &cam.keys {
            let x = content_x0 + (k.frame as f32 + 0.5) * p;
            if GraphChannel::ALL.iter().any(|&ch| {
                let idx = ch as usize;
                graph.visible[idx] && box_rect.contains(pos2(x, scales[idx].y_of(ch.key_val(k))))
            }) {
                hit_frames.push(k.frame as usize);
            }
        }
        if !hit_frames.is_empty() {
            selection.set_camera_frames(hit_frames);
        } else if !ui.input(|i| i.modifiers.ctrl || i.modifiers.command) {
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
    let mut clicked_key: Option<(usize, GraphChannel)> = None;
    for ch in GraphChannel::ALL {
        let idx = ch as usize;
        if !cam_ui.graph.visible[idx] {
            continue;
        }
        if let Some(k) = cam.keys.iter().find(|k| {
            let pt = pos2(content_x0 + (k.frame as f32 + 0.5) * p, scales[idx].y_of(ch.key_val(k)));
            pos.distance(pt) <= KEY_HIT_PX
        }) {
            clicked_key = Some((k.frame as usize, ch));
            break;
        }
    }
    if let Some((kf, ch)) = clicked_key {
        cam_ui.graph.active_channel = ch;
        let ctrl = ui.input(|i| i.modifiers.ctrl || i.modifiers.command);
        if ui.input(|i| i.modifiers.shift) {
            let anchor = cam_ui.key_anchor.unwrap_or(kf);
            let all_frames: Vec<usize> = cam.keys.iter().map(|k| k.frame as usize).collect();
            selection.select_camera_range(&all_frames, anchor, kf, ctrl);
        } else {
            selection.select_camera_frame(kf, ctrl);
            *cam_ui.key_anchor = Some(kf);
        }
    } else if !ui.input(|i| i.modifiers.ctrl || i.modifiers.command) {
        selection.clear();
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_graph_interaction(
    ui: &mut egui::Ui,
    t: &Tokens,
    plot_rect: Rect,
    cam: &CameraTrack,
    content_x0: f32,
    p: f32,
    scales: &[ChannelScale; 4],
    handles: &[BezierHandleVisual],
    selection: &mut TimelineSelection,
    cam_ui: &mut CameraUiState<'_>,
    res: &mut CameraMenuResult,
) {
    let resp = ui.interact(plot_rect, ui.make_persistent_id("tl-cam-graph-plot"), Sense::click_and_drag());
    let pointer = resp.interact_pointer_pos().or(resp.hover_pos());

    if resp.drag_started_by(egui::PointerButton::Primary)
        && let Some(pos) = ui.input(|i| i.pointer.press_origin()).or(pointer)
    {
        handle_graph_drag_start(pos, cam, handles, cam_ui.graph);
    }

    if resp.dragged_by(egui::PointerButton::Primary)
        && let Some(pos) = pointer
    {
        if let Some(mut bd) = cam_ui.graph.bezier_drag
            && let Some(hv) = handles.iter().find(|h| h.key_frame == bd.key_frame)
        {
            let dx = (hv.p1.x - hv.p0.x).max(1.0);
            let dy = if (hv.p1.y - hv.p0.y).abs() < 2.0 { -24.0 } else { hv.p1.y - hv.p0.y };
            let nx = ((pos.x - hv.p0.x) / dx).clamp(0.0, 1.0);
            let ny = ((pos.y - hv.p0.y) / dy).clamp(-MAX_BEZIER_Y, MAX_BEZIER_Y);
            if bd.handle_idx == 1 {
                bd.cp1 = [nx, ny];
            } else {
                bd.cp2 = [nx, ny];
            }
            cam_ui.graph.bezier_drag = Some(bd);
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
        handle_graph_drag_stop(ui, cam, content_x0, p, scales, selection, cam_ui.graph, res);
    }
    if resp.clicked()
        && let Some(pos) = pointer
    {
        handle_graph_click(ui, pos, cam, content_x0, p, scales, selection, cam_ui);
    }
}

/// Renders the `Camera/Graph` left controls, top toolbar, and synchronized `[0, 1]` speed curve editor.
#[allow(clippy::too_many_arguments)]
pub(crate) fn paint_camera_graph_editor(
    ui: &mut egui::Ui,
    t: &Tokens,
    doc: Option<&Document>,
    cam: Option<&CameraTrack>,
    left_rect: Rect,
    grid_rect: Rect,
    scroll_x: f32,
    p: f32,
    len: usize,
    cur: usize,
    auto_key: bool,
    free_preview: Option<(u64, usize, CameraPose)>,
    selection: &mut TimelineSelection,
    cam_ui: &mut CameraUiState<'_>,
    res: &mut CameraMenuResult,
) {
    paint_graph_left_controls(ui, t, left_rect, cam, cur, len, selection, cam_ui.graph, res);

    let bar_rect = Rect::from_min_max(grid_rect.min, pos2(grid_rect.right(), (grid_rect.top() + TOOLBAR_H).min(grid_rect.bottom())));
    let plot_rect = Rect::from_min_max(pos2(grid_rect.left(), bar_rect.bottom()), grid_rect.max);

    ui.scope_builder(egui::UiBuilder::new().max_rect(bar_rect.shrink2(vec2(4.0, 2.0))), |ui| {
        paint_graph_top_toolbar(ui, t, doc, cam, cur, auto_key, free_preview, cam_ui, res);
    });

    if plot_rect.height() < 16.0 || plot_rect.width() < 16.0 {
        return;
    }

    let content_x0 = plot_rect.left() - scroll_x;
    let first_vis = (((plot_rect.left() - content_x0) / p).floor().max(0.0) as usize).min(len.saturating_sub(1));
    let last_vis = (((plot_rect.right() - content_x0) / p).ceil().max(0.0) as usize).min(len.saturating_sub(1));

    let keys: &[CameraKey] = cam.map_or(&[], |c| c.keys.as_slice());
    let scales = [
        channel_scale(GraphChannel::X, keys, selection, cam_ui.graph.y_frame_selected, plot_rect),
        channel_scale(GraphChannel::Y, keys, selection, cam_ui.graph.y_frame_selected, plot_rect),
        channel_scale(GraphChannel::Zoom, keys, selection, cam_ui.graph.y_frame_selected, plot_rect),
        channel_scale(GraphChannel::Rotation, keys, selection, cam_ui.graph.y_frame_selected, plot_rect),
    ];

    let active_ch = cam_ui.graph.active_channel;
    let painter = ui.painter().with_clip_rect(plot_rect);
    paint_graph_grid_and_axes(&painter, t, plot_rect, scales[active_ch as usize], active_ch, content_x0, p, first_vis, last_vis, cur);

    let Some(c) = cam else { return };
    for ch in GraphChannel::ALL {
        let idx = ch as usize;
        if cam_ui.graph.visible[idx] && ch != active_ch {
            paint_channel_curves(&painter, t, c, ch, scales[idx], content_x0, p, first_vis, last_vis, selection, cam_ui.graph.bezier_drag, false);
        }
    }
    if cam_ui.graph.visible[active_ch as usize] {
        paint_channel_curves(
            &painter,
            t,
            c,
            active_ch,
            scales[active_ch as usize],
            content_x0,
            p,
            first_vis,
            last_vis,
            selection,
            cam_ui.graph.bezier_drag,
            true,
        );
    }

    let handles = if cam_ui.graph.visible[active_ch as usize] {
        collect_active_bezier_handles(
            c,
            active_ch,
            scales[active_ch as usize],
            content_x0,
            p,
            cur,
            selection,
            cam_ui.graph.bezier_drag,
        )
    } else {
        Vec::new()
    };
    paint_bezier_handles(&painter, t, active_ch, &handles);
    handle_graph_interaction(ui, t, plot_rect, c, content_x0, p, &scales, &handles, selection, cam_ui, res);
}
