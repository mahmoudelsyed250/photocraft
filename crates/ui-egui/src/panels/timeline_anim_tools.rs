//! Compact icon-first Stage 3A animator tools for the Timeline toolbar:
//! - Non-Destructive One-Click Clean-Up (`animation.cleanup.toggle`)
//! - Animator Coloring Suite (`animation.fill.*`: Smart Bucket, Enclose & Fill, Range Fill, Swatches)
//! - Motion Guides & View Inspector (Silhouette, Black-Light Gaps, Spacing Arc, Arc Tracker Pins, Hold-to-Flip `Alt+Q`)

use std::collections::BTreeMap;
use std::time::Duration;

use egui::{Color32, CornerRadius, Key, RichText, Sense, Stroke, StrokeKind, vec2};
use photocraft_algo::anim_fill::RegionSignature;
use photocraft_doc::{BlendMode, Document, Effect, Layer, Timeline};
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::input::shortcut_dispatch::Focus;
use crate::theme::Tokens;

fn default_true() -> bool {
    true
}

fn default_gap() -> u8 {
    2
}

fn default_expand() -> u8 {
    1
}

fn default_steps() -> u8 {
    8
}

fn default_replace_src() -> [u8; 3] {
    [255, 64, 32]
}

fn default_replace_dst() -> [u8; 3] {
    [32, 160, 255]
}

fn default_replace_tol() -> u8 {
    40
}

fn default_inspector_sensitivity() -> u8 {
    50
}

fn default_tolerance() -> f32 {
    0.12
}

fn default_min_area_ratio() -> f32 {
    0.12
}

fn default_one() -> u8 {
    1
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum EncloseShapeTool {
    #[default]
    Freehand,
    Polygonal,
    Rectangle,
    Ellipse,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum FillPaintModeUi {
    #[default]
    Normal,
    Behind,
    Repaint,
}

impl FillPaintModeUi {
    pub fn as_param(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Behind => "behind",
            Self::Repaint => "repaint",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum AutoNextStepMode {
    #[default]
    NextDrawing,
    NextFrame,
    TimelineStep,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum AnimColorMode {
    #[default]
    Off,
    SmartBucket,
    EncloseFill,
    RangeFill,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum EncloseSubMode {
    FreehandFill,
    FreehandErase,
    #[default]
    EncloseLineart,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum FillLineSource {
    CurrentLayer,
    #[default]
    AllVisible,
    RefLayer,
}

impl FillLineSource {
    pub fn as_param(self) -> &'static str {
        match self {
            Self::CurrentLayer => "current",
            Self::AllVisible => "allVisible",
            Self::RefLayer => "ref",
        }
    }

    pub fn as_u8(self) -> u8 {
        match self {
            Self::CurrentLayer => 0,
            Self::AllVisible => 1,
            Self::RefLayer => 2,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct RangePreviewEntry {
    pub seed: Option<[i32; 2]>,
    pub signature: Option<RegionSignature>,
    pub score: f32,
    pub leaked: bool,
    pub manual: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RangeFillPreview {
    pub from: usize,
    pub to: usize,
    pub entries: BTreeMap<usize, RangePreviewEntry>,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct AnimColorUiState {
    #[serde(default)]
    pub mode: AnimColorMode,
    #[serde(default)]
    pub enclose_mode: EncloseSubMode,
    #[serde(default)]
    pub enclose_shape: EncloseShapeTool,
    #[serde(default)]
    pub paint_mode: FillPaintModeUi,
    #[serde(default)]
    pub line_source: FillLineSource,
    #[serde(default = "default_true")]
    pub gap_preview: bool,
    #[serde(default = "default_gap")]
    pub gap_radius: u8,
    #[serde(default = "default_expand")]
    pub area_scale: u8,
    #[serde(default = "default_tolerance")]
    pub tolerance: f32,
    #[serde(default = "default_min_area_ratio")]
    pub min_area_ratio: f32,
    #[serde(default)]
    pub anti_alias: bool,
    #[serde(default)]
    pub bucket_apply_selected: bool,
    #[serde(default = "default_true")]
    pub fill_tiny_gaps: bool,
    #[serde(default)]
    pub auto_next: bool,
    #[serde(default = "default_one")]
    pub auto_next_strokes: u8,
    #[serde(default)]
    pub auto_next_step: AutoNextStepMode,
    #[serde(default)]
    pub auto_next_reverse: bool,
    #[serde(default = "default_replace_src")]
    pub replace_src: [u8; 3],
    #[serde(default = "default_replace_dst")]
    pub replace_dst: [u8; 3],
    #[serde(default = "default_replace_tol")]
    pub replace_tolerance: u8,
    #[serde(default)]
    pub line_layer_id: Option<u64>,
    #[serde(default)]
    pub swatches: Vec<String>,
    #[serde(default, skip)]
    pub auto_next_counter: u8,
    #[serde(default, skip)]
    pub auto_next_last_frame: Option<usize>,
    #[serde(default, skip)]
    pub lasso_pts: Vec<[f64; 2]>,
    #[serde(default, skip)]
    pub lasso_erasing: bool,
    #[serde(default, skip)]
    pub bucket_drag_pts: Vec<[f64; 2]>,
    #[serde(default, skip)]
    pub bucket_drag_erasing: bool,
    #[serde(default, skip)]
    pub bucket_dragging: bool,
    #[serde(default, skip)]
    pub shape_drag_origin: Option<[f64; 2]>,
    #[serde(default, skip)]
    pub shape_drag_current: Option<[f64; 2]>,
    #[serde(default, skip)]
    pub shape_shift: bool,
    #[serde(default, skip)]
    pub shape_alt_center: bool,
    #[serde(default, skip)]
    pub hover_doc_pos: Option<[f32; 2]>,
    #[serde(default, skip)]
    pub range_start: Option<(usize, [f64; 2])>,
    #[serde(default, skip)]
    pub range_end: Option<(usize, [f64; 2])>,
    #[serde(default, skip)]
    pub range_waypoints: BTreeMap<usize, [f64; 2]>,
    #[serde(default, skip)]
    pub range_waypoint_order: Vec<usize>,
    #[serde(default, skip)]
    pub range_overrides: BTreeMap<usize, [i32; 2]>,
    #[serde(default, skip)]
    pub range_preview: Option<RangeFillPreview>,
}

impl Default for AnimColorUiState {
    fn default() -> Self {
        Self {
            mode: AnimColorMode::Off,
            enclose_mode: EncloseSubMode::EncloseLineart,
            enclose_shape: EncloseShapeTool::Freehand,
            paint_mode: FillPaintModeUi::Normal,
            line_source: FillLineSource::AllVisible,
            gap_preview: true,
            gap_radius: default_gap(),
            area_scale: default_expand(),
            tolerance: default_tolerance(),
            min_area_ratio: default_min_area_ratio(),
            anti_alias: false,
            bucket_apply_selected: false,
            fill_tiny_gaps: true,
            auto_next: false,
            auto_next_strokes: default_one(),
            auto_next_step: AutoNextStepMode::NextDrawing,
            auto_next_reverse: false,
            replace_src: default_replace_src(),
            replace_dst: default_replace_dst(),
            replace_tolerance: default_replace_tol(),
            line_layer_id: None,
            swatches: Vec::new(),
            auto_next_counter: 0,
            auto_next_last_frame: None,
            lasso_pts: Vec::new(),
            lasso_erasing: false,
            bucket_drag_pts: Vec::new(),
            bucket_drag_erasing: false,
            bucket_dragging: false,
            shape_drag_origin: None,
            shape_drag_current: None,
            shape_shift: false,
            shape_alt_center: false,
            hover_doc_pos: None,
            range_start: None,
            range_end: None,
            range_waypoints: BTreeMap::new(),
            range_waypoint_order: Vec::new(),
            range_overrides: BTreeMap::new(),
            range_preview: None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum CanvasInspectorMode {
    #[default]
    Off,
    Silhouette,
    BlackLight,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SpacingArcState {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_steps")]
    pub steps: u8,
    #[serde(default = "default_true")]
    pub ease_in: bool,
    #[serde(default = "default_true")]
    pub ease_out: bool,
    #[serde(default)]
    pub p0: [f32; 2],
    #[serde(default)]
    pub ctrl: [f32; 2],
    #[serde(default)]
    pub p1: [f32; 2],
    #[serde(default)]
    pub pts_initialized: bool,
    #[serde(default, skip)]
    pub drag_handle: Option<u8>,
    #[serde(default, skip)]
    pub hover_handle: Option<u8>,
}

impl Default for SpacingArcState {
    fn default() -> Self {
        Self {
            enabled: false,
            steps: default_steps(),
            ease_in: true,
            ease_out: true,
            p0: [0.0, 0.0],
            ctrl: [0.0, 0.0],
            p1: [0.0, 0.0],
            pts_initialized: false,
            drag_handle: None,
            hover_handle: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ArcPin {
    pub frame: usize,
    pub pos: [f32; 2],
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct AnimGuidesUiState {
    #[serde(default)]
    pub inspector: CanvasInspectorMode,
    #[serde(default = "default_inspector_sensitivity")]
    pub inspector_sensitivity: u8,
    #[serde(default)]
    pub arc: SpacingArcState,
    #[serde(default)]
    pub track_pins_enabled: bool,
    #[serde(default)]
    pub track_pins: Vec<ArcPin>,
    #[serde(default, skip)]
    pub hold_flip_active: bool,
    #[serde(default, skip)]
    pub hold_flip_frame: Option<usize>,
    #[serde(default, skip)]
    pub hold_flip_last_step: f64,
}

impl Default for AnimGuidesUiState {
    fn default() -> Self {
        Self {
            inspector: CanvasInspectorMode::Off,
            inspector_sensitivity: default_inspector_sensitivity(),
            arc: SpacingArcState::default(),
            track_pins_enabled: false,
            track_pins: Vec::new(),
            hold_flip_active: false,
            hold_flip_frame: None,
            hold_flip_last_step: 0.0,
        }
    }
}

#[derive(Default)]
pub(crate) struct AnimToolsCollect {
    pub actions: Vec<(&'static str, Value)>,
    pub stop: bool,
    pub set_color_mode: Option<AnimColorMode>,
    pub set_enclose_mode: Option<EncloseSubMode>,
    pub set_enclose_shape: Option<EncloseShapeTool>,
    pub set_paint_mode: Option<FillPaintModeUi>,
    pub set_line_source: Option<FillLineSource>,
    pub set_gap_preview: Option<bool>,
    pub set_gap_radius: Option<u8>,
    pub set_area_scale: Option<u8>,
    pub set_tolerance: Option<f32>,
    pub set_min_area_ratio: Option<f32>,
    pub set_anti_alias: Option<bool>,
    pub set_bucket_apply_selected: Option<bool>,
    pub set_fill_tiny_gaps: Option<bool>,
    pub set_auto_next: Option<bool>,
    pub set_auto_next_strokes: Option<u8>,
    pub set_auto_next_step: Option<AutoNextStepMode>,
    pub set_auto_next_reverse: Option<bool>,
    pub reset_auto_next_counter: bool,
    pub set_replace_src: Option<[u8; 3]>,
    pub set_replace_dst: Option<[u8; 3]>,
    pub set_replace_tolerance: Option<u8>,
    pub pick_replace_src_fg: bool,
    pub pick_replace_dst_fg: bool,
    pub run_replace_color_range: bool,
    pub set_line_layer: Option<Option<u64>>,
    pub preview_range: bool,
    pub commit_range: bool,
    pub clear_range: bool,
    pub undo_range_waypoint: bool,
    pub auto_track_dir: Option<&'static str>,
    pub extract_swatches: bool,
    pub set_inspector: Option<CanvasInspectorMode>,
    pub set_inspector_sensitivity: Option<u8>,
    pub set_arc_enabled: Option<bool>,
    pub set_arc_steps: Option<u8>,
    pub set_arc_ease_in: Option<bool>,
    pub set_arc_ease_out: Option<bool>,
    pub reset_arc: bool,
    pub set_track_pins_enabled: Option<bool>,
    pub pin_current: bool,
    pub clear_pins: bool,
}

pub(crate) fn upsert_arc_pin(pins: &mut Vec<ArcPin>, frame: usize, pos: [f32; 2]) {
    if let Some(existing) = pins.iter_mut().find(|p| p.frame == frame) {
        existing.pos = pos;
    } else {
        pins.push(ArcPin { frame, pos });
        pins.sort_by_key(|p| p.frame);
    }
}

pub(crate) fn is_cleanup_layer(layer: &Layer) -> bool {
    layer.effects.enabled
        && (layer.locks.pixels || layer.locks.all)
        && layer.opacity <= 0.55
        && layer.effects.items.iter().any(|e| matches!(e, Effect::ColorOverlay { common, .. } if common.enabled && common.blend == BlendMode::Normal))
}

fn parse_hex_color32(s: &str) -> Option<Color32> {
    let hex = s.trim().strip_prefix('#').unwrap_or(s.trim());
    if hex.len() != 6 {
        return None;
    }
    let r = u8::from_str_radix(hex.get(0..2)?, 16).ok()?;
    let g = u8::from_str_radix(hex.get(2..4)?, 16).ok()?;
    let b = u8::from_str_radix(hex.get(4..6)?, 16).ok()?;
    Some(Color32::from_rgb(r, g, b))
}

pub(crate) fn cleanup_toolbar_button(ui: &mut egui::Ui, t: &Tokens, active_cleanup: bool, out: &mut AnimToolsCollect) {
    let tip = tl!("Clean-Up Layer: Tint sketch to 35% Non-Photo Blue, lock it, and create an Ink layer (click again to restore)");
    let (rect, resp) = ui.allocate_exact_size(vec2(22.0, 22.0), Sense::click());
    let (fill, stroke, tint) = if active_cleanup {
        (t.accent_soft, Stroke::new(1.0, t.accent), t.accent_text)
    } else if resp.hovered() {
        (t.hover, Stroke::new(1.0, t.field_border), t.text)
    } else {
        (t.field, Stroke::new(1.0, t.field_border), t.icon)
    };
    ui.painter().rect_filled(rect, CornerRadius::from(t.radius_sm), fill);
    ui.painter().rect_stroke(rect, CornerRadius::from(t.radius_sm), stroke, StrokeKind::Inside);
    crate::icons::paint(ui, rect, "brush-cleaning", 13.5, tint);
    let resp = resp.on_hover_text(tip);
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, tl!("Clean-Up Layer")));
    if resp.clicked() {
        out.stop = true;
        out.actions.push(("animation.cleanup.toggle", json!({})));
    }
}

fn color_mode_pills(ui: &mut egui::Ui, cur: AnimColorMode, out: &mut AnimToolsCollect) {
    ui.horizontal_wrapped(|ui| {
        for (mode, label) in [
            (AnimColorMode::Off, "Off"),
            (AnimColorMode::SmartBucket, "Bucket"),
            (AnimColorMode::EncloseFill, "Enclose"),
            (AnimColorMode::RangeFill, "Range"),
        ] {
            if ui.selectable_label(cur == mode, label).clicked() {
                out.set_color_mode = Some(mode);
            }
        }
    });
}

fn enclose_mode_pills(ui: &mut egui::Ui, cur: EncloseSubMode, out: &mut AnimToolsCollect) {
    ui.horizontal_wrapped(|ui| {
        for (mode, label) in [
            (EncloseSubMode::FreehandFill, tl!("Freehand Fill")),
            (EncloseSubMode::FreehandErase, tl!("Freehand Erase")),
            (EncloseSubMode::EncloseLineart, tl!("Enclose Lineart")),
        ] {
            if ui.selectable_label(cur == mode, label).clicked() {
                out.set_enclose_mode = Some(mode);
            }
        }
    });
}

fn enclose_shape_row(ui: &mut egui::Ui, cur: EncloseShapeTool, out: &mut AnimToolsCollect) {
    ui.horizontal_wrapped(|ui| {
        ui.label(tl!("Shape:"));
        for (shape, label) in [
            (EncloseShapeTool::Freehand, tl!("Freehand")),
            (EncloseShapeTool::Polygonal, tl!("Poly")),
            (EncloseShapeTool::Rectangle, tl!("Rect")),
            (EncloseShapeTool::Ellipse, tl!("Ellipse")),
        ] {
            if ui.selectable_label(cur == shape, label).clicked() {
                out.set_enclose_shape = Some(shape);
            }
        }
    });
}

fn paint_mode_row(ui: &mut egui::Ui, cur: FillPaintModeUi, out: &mut AnimToolsCollect) {
    ui.horizontal_wrapped(|ui| {
        ui.label(tl!("Paint:"));
        for (pm, label, tip) in [
            (FillPaintModeUi::Normal, tl!("Normal"), tl!("Paint normally over target layer")),
            (FillPaintModeUi::Behind, tl!("Behind"), tl!("Behind: transparent only")),
            (FillPaintModeUi::Repaint, tl!("Repaint"), tl!("Repaint: inside painted color only")),
        ] {
            if ui.selectable_label(cur == pm, label).on_hover_text(tip).clicked() {
                out.set_paint_mode = Some(pm);
            }
        }
    });
}

fn ref_layer_combo(ui: &mut egui::Ui, doc: Option<&Document>, cur: Option<u64>, out: &mut AnimToolsCollect) {
    let selected_name = cur
        .and_then(|id| doc.and_then(|d| d.layer(photocraft_doc::LayerId(id))).map(|l| l.name.clone()))
        .unwrap_or_else(|| tl!("Pick layer...").to_string());
    ui.horizontal(|ui| {
        ui.label(tl!("Ref:"));
        craft_ui::ComboBox::from_id_salt(egui::Id::unique("pc-anim-ref-layer-combo")).selected_text(selected_name).show_ui(ui, |ui| {
            if ui.selectable_label(cur.is_none(), tl!("None")).clicked() {
                out.set_line_layer = Some(None);
            }
            if let Some(d) = doc {
                for (_, _, l) in d.walk().into_iter().rev() {
                    if !l.is_group() && ui.selectable_label(cur == Some(l.id.0), &l.name).clicked() {
                        out.set_line_layer = Some(Some(l.id.0));
                    }
                }
            }
        });
    });
}

fn line_source_buttons(ui: &mut egui::Ui, doc: Option<&Document>, state: &AnimColorUiState, out: &mut AnimToolsCollect) {
    ui.horizontal_wrapped(|ui| {
        ui.label(tl!("Source:"));
        for (src, label) in [
            (FillLineSource::CurrentLayer, tl!("Current Layer")),
            (FillLineSource::AllVisible, tl!("All Visible")),
            (FillLineSource::RefLayer, tl!("Ref Layer")),
        ] {
            if ui.selectable_label(state.line_source == src, label).clicked() {
                out.set_line_source = Some(src);
            }
        }
    });
    if state.line_source == FillLineSource::RefLayer {
        ref_layer_combo(ui, doc, state.line_layer_id, out);
    }
}

fn color_mode_hint(state: &AnimColorUiState) -> &'static str {
    match state.mode {
        AnimColorMode::Off => "Choose Bucket, Enclose lasso, or Frame Range fill.",
        AnimColorMode::SmartBucket => "Drag: Continuous Fill | Alt: Unpaint Pocket",
        AnimColorMode::EncloseFill => match state.enclose_mode {
            EncloseSubMode::FreehandFill => "Draw shape to fill interior (Alt: Unpaint).",
            EncloseSubMode::FreehandErase => "Draw shape to erase interior pixels.",
            EncloseSubMode::EncloseLineart => "Enclose lineart pockets (Alt+Drag: Unpaint Pocket).",
        },
        AnimColorMode::RangeFill => "Click frames for Waypoints (1 pt: Auto-Track, 2+ pts: Preview/Fill Range).",
    }
}

pub(crate) fn sync_range_endpoints(ac: &mut AnimColorUiState) {
    ac.range_start = ac.range_waypoints.first_key_value().map(|(&f, &p)| (f, p));
    ac.range_end = if ac.range_waypoints.len() >= 2 {
        ac.range_waypoints.last_key_value().map(|(&f, &p)| (f, p))
    } else {
        None
    };
}

pub(crate) fn clear_range_state(ac: &mut AnimColorUiState) {
    ac.range_start = None;
    ac.range_end = None;
    ac.range_waypoints.clear();
    ac.range_waypoint_order.clear();
    ac.range_overrides.clear();
    ac.range_preview = None;
}

fn format_waypoints_summary(wps: &BTreeMap<usize, [f64; 2]>) -> String {
    let n = wps.len();
    if n == 0 {
        return "Points: 0".to_string();
    }
    let frames: Vec<String> = wps.keys().map(|f| format!("F{}", f + 1)).collect();
    if frames.len() <= 4 {
        format!("Points: {n} ({})", frames.join(" -> "))
    } else {
        format!("Points: {n} ({} -> ... -> {})", frames[0], frames[frames.len() - 1])
    }
}

fn range_fill_controls(ui: &mut egui::Ui, t: &Tokens, state: &AnimColorUiState, out: &mut AnimToolsCollect) {
    ui.separator();
    let wp_count = state.range_waypoints.len();
    let has_any = wp_count > 0 || state.range_start.is_some() || state.range_preview.is_some();
    let can_track = wp_count >= 1 || state.range_start.is_some();
    let can_range = wp_count >= 2 || (state.range_start.is_some() && state.range_end.is_some());

    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new(format_waypoints_summary(&state.range_waypoints)).monospace().color(t.text_dim));
        if ui.add_enabled(wp_count > 0, egui::Button::new(tl!("Undo Pt")).small()).clicked() {
            out.undo_range_waypoint = true;
        }
        if has_any && ui.small_button(tl!("Clear")).clicked() {
            out.clear_range = true;
        }
    });

    ui.horizontal_wrapped(|ui| {
        ui.label(tl!("Auto-Track:"));
        if ui
            .add_enabled(can_track, egui::Button::new(tl!("< Track Back")).small())
            .on_hover_text(tl!("Auto-track backward from current waypoint"))
            .clicked()
        {
            out.stop = true;
            out.auto_track_dir = Some("backward");
        }
        if ui
            .add_enabled(can_track, egui::Button::new(tl!("Track Fwd >")).small())
            .on_hover_text(tl!("Auto-track forward from current waypoint"))
            .clicked()
        {
            out.stop = true;
            out.auto_track_dir = Some("forward");
        }
    });

    ui.horizontal_wrapped(|ui| {
        if ui.add_enabled(can_range, egui::Button::new(tl!("Preview Range"))).clicked() {
            out.preview_range = true;
        }
        if ui.add_enabled(can_range, egui::Button::new(tl!("Fill Range"))).clicked() {
            out.stop = true;
            out.commit_range = true;
        }
    });

    let mut ratio = state.min_area_ratio.clamp(0.02, 0.50);
    if ui
        .add(egui::Slider::new(&mut ratio, 0.02..=0.50).fixed_decimals(2).text(tl!("Size Flex (Min Area)")))
        .on_hover_text(tl!("Lower values allow matching stronger squash and stretch"))
        .changed()
    {
        out.set_min_area_ratio = Some(ratio);
    }

    if let Some(prev) = &state.range_preview {
        let total = prev.entries.len();
        let matched = prev.entries.values().filter(|e| e.signature.is_some()).count();
        let leaked = prev.entries.values().filter(|e| e.leaked).count();
        let summary = if leaked > 0 {
            format!("Matched {matched}/{total} ({leaked} leaked). Click canvas on frame to fix.")
        } else {
            format!("Matched {matched}/{total}. Click canvas on any frame in range to fix.")
        };
        ui.weak(summary);
    }
}

fn replace_color_section(
    ui: &mut egui::Ui,
    t: &Tokens,
    doc: Option<&Document>,
    state: &AnimColorUiState,
    selected_frame_count: usize,
    out: &mut AnimToolsCollect,
) {
    if doc.is_none() {
        return;
    }
    ui.separator();
    ui.label(RichText::new(tl!("Replace Color on Range")).color(t.text_dim));
    ui.horizontal(|ui| {
        ui.label(tl!("A:"));
        let mut src = state.replace_src;
        if crate::widgets::color_edit_button_srgb(ui, &mut src, tl!("Source Color A")).changed() {
            out.set_replace_src = Some(src);
        }
        if ui
            .small_button(tl!("A<-FG"))
            .on_hover_text(tl!("Sample Source A from Foreground"))
            .clicked()
        {
            out.pick_replace_src_fg = true;
        }
        ui.label("-> B:");
        let mut dst = state.replace_dst;
        if crate::widgets::color_edit_button_srgb(ui, &mut dst, tl!("Target Color B")).changed() {
            out.set_replace_dst = Some(dst);
        }
        if ui
            .small_button(tl!("B<-FG"))
            .on_hover_text(tl!("Sample Target B from Foreground"))
            .clicked()
        {
            out.pick_replace_dst_fg = true;
        }
    });
    let mut tol = state.replace_tolerance;
    if ui.add(egui::Slider::new(&mut tol, 0..=200).text(tl!("Tolerance"))).changed() {
        out.set_replace_tolerance = Some(tol);
    }
    let btn_label = if selected_frame_count > 1 {
        format!("Replace Color ({selected_frame_count} Frames)")
    } else {
        tl!("Replace Color (All Frames)").to_string()
    };
    if ui.button(btn_label).clicked() {
        out.stop = true;
        out.run_replace_color_range = true;
    }
}

fn auto_next_section(ui: &mut egui::Ui, t: &Tokens, state: &AnimColorUiState, out: &mut AnimToolsCollect) {
    let eligible = matches!(state.mode, AnimColorMode::SmartBucket | AnimColorMode::EncloseFill);
    if !eligible {
        return;
    }
    ui.horizontal_wrapped(|ui| {
        let mut auto_next = state.auto_next;
        if ui
            .checkbox(&mut auto_next, tl!("Auto-Next"))
            .on_hover_text(tl!("Automatically advance playhead after completing strokes"))
            .changed()
        {
            out.set_auto_next = Some(auto_next);
        }
        if state.auto_next {
            ui.label(tl!("Every"));
            let mut strokes = state.auto_next_strokes.clamp(1, 16);
            if ui.add(egui::DragValue::new(&mut strokes).range(1..=16).speed(0.1)).changed() {
                out.set_auto_next_strokes = Some(strokes);
            }
            let badge = format!("{}/{}", state.auto_next_counter.min(strokes), strokes);
            ui.label(RichText::new(badge).monospace().color(t.accent_text));
            if strokes > 1
                && ui.small_button(tl!("Zero")).on_hover_text(tl!("Reset stroke counter")).clicked()
            {
                out.reset_auto_next_counter = true;
            }
        }
    });
    if !state.auto_next {
        return;
    }
    ui.horizontal_wrapped(|ui| {
        for (step, label) in [
            (AutoNextStepMode::NextDrawing, tl!("Drawing")),
            (AutoNextStepMode::NextFrame, tl!("+1f")),
            (AutoNextStepMode::TimelineStep, tl!("Step")),
        ] {
            if ui.selectable_label(state.auto_next_step == step, label).clicked() {
                out.set_auto_next_step = Some(step);
            }
        }
        ui.separator();
        if ui.selectable_label(!state.auto_next_reverse, tl!("Fwd")).clicked() {
            out.set_auto_next_reverse = Some(false);
        }
        if ui.selectable_label(state.auto_next_reverse, tl!("Rev")).clicked() {
            out.set_auto_next_reverse = Some(true);
        }
    });
}

fn smart_bucket_options(ui: &mut egui::Ui, t: &Tokens, state: &AnimColorUiState, selected_frame_count: usize, out: &mut AnimToolsCollect) {
    let mut tol = state.tolerance.clamp(0.0, 1.0);
    if ui.add(egui::Slider::new(&mut tol, 0.0..=1.0).fixed_decimals(2).text(tl!("Tolerance"))).changed() {
        out.set_tolerance = Some(tol);
    }
    let mut tiny = state.fill_tiny_gaps;
    if ui.checkbox(&mut tiny, tl!("Fill tiny unfilled corners")).changed() {
        out.set_fill_tiny_gaps = Some(tiny);
    }
    let mut preview = state.gap_preview;
    if ui.checkbox(&mut preview, tl!("Gap Preview")).changed() {
        out.set_gap_preview = Some(preview);
    }
    if selected_frame_count > 1 {
        let mut apply_sel = state.bucket_apply_selected;
        let label = format!("Apply to Selected Frames ({selected_frame_count})");
        if ui.checkbox(&mut apply_sel, RichText::new(label).color(t.accent_text)).changed() {
            out.set_bucket_apply_selected = Some(apply_sel);
        }
    }
}

fn swatch_strip(ui: &mut egui::Ui, t: &Tokens, swatches: &[String], out: &mut AnimToolsCollect) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(tl!("Swatches")).color(t.text_dim));
        if ui.small_button(tl!("Extract")).on_hover_text(tl!("Extract top colors from current frame")).clicked() {
            out.extract_swatches = true;
        }
    });
    if swatches.is_empty() {
        ui.weak(tl!("Click Extract to sample character palette."));
        return;
    }
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 4.0);
        for hex in swatches {
            let Some(col) = parse_hex_color32(hex) else { continue };
            let (rect, resp) = ui.allocate_exact_size(vec2(16.0, 16.0), Sense::click());
            ui.painter().rect_filled(rect, CornerRadius::from(3.0), col);
            ui.painter().rect_stroke(rect, CornerRadius::from(3.0), Stroke::new(1.0, t.field_border), StrokeKind::Inside);
            if resp.on_hover_text(hex).clicked() {
                out.actions.push(("tools.setColors", json!({ "foreground": hex })));
            }
        }
    });
}

pub(crate) fn color_suite_panel_ui(
    ui: &mut egui::Ui,
    t: &Tokens,
    doc: Option<&Document>,
    state: &AnimColorUiState,
    selected_frame_count: usize,
    out: &mut AnimToolsCollect,
) {
    color_mode_pills(ui, state.mode, out);
    if state.mode == AnimColorMode::EncloseFill {
        enclose_mode_pills(ui, state.enclose_mode, out);
        enclose_shape_row(ui, state.enclose_shape, out);
    }
    if matches!(state.mode, AnimColorMode::SmartBucket | AnimColorMode::RangeFill)
        || (state.mode == AnimColorMode::EncloseFill && state.enclose_mode != EncloseSubMode::FreehandErase)
    {
        paint_mode_row(ui, state.paint_mode, out);
    }
    ui.weak(tl!(color_mode_hint(state)));
    auto_next_section(ui, t, state, out);

    if state.mode == AnimColorMode::EncloseFill && state.enclose_mode != EncloseSubMode::EncloseLineart {
        let mut aa = state.anti_alias;
        if ui.checkbox(&mut aa, tl!("Anti-Alias")).changed() {
            out.set_anti_alias = Some(aa);
        }
    }

    let uses_lineart = state.mode != AnimColorMode::EncloseFill || state.enclose_mode == EncloseSubMode::EncloseLineart;
    if uses_lineart {
        ui.separator();
        let mut gap = state.gap_radius;
        if ui.add(egui::Slider::new(&mut gap, 0..=15).text(tl!("Gap Closing (px)"))).changed() {
            out.set_gap_radius = Some(gap);
        }
        let mut scale = state.area_scale;
        if ui.add(egui::Slider::new(&mut scale, 0..=3).text(tl!("Expand under line (px)"))).changed() {
            out.set_area_scale = Some(scale);
        }
        if state.mode == AnimColorMode::SmartBucket {
            smart_bucket_options(ui, t, state, selected_frame_count, out);
        } else if matches!(state.mode, AnimColorMode::EncloseFill | AnimColorMode::RangeFill) {
            let mut tiny = state.fill_tiny_gaps;
            if ui.checkbox(&mut tiny, tl!("Fill tiny unfilled corners")).changed() {
                out.set_fill_tiny_gaps = Some(tiny);
            }
        }
        line_source_buttons(ui, doc, state, out);
    }

    if state.mode == AnimColorMode::RangeFill {
        range_fill_controls(ui, t, state, out);
    }
    replace_color_section(ui, t, doc, state, selected_frame_count, out);
    ui.separator();
    swatch_strip(ui, t, &state.swatches, out);
}

pub(crate) fn motion_guides_panel_ui(ui: &mut egui::Ui, t: &Tokens, tl: Option<&Timeline>, guides: &AnimGuidesUiState, out: &mut AnimToolsCollect) {
    ui.label(RichText::new(tl!("View Inspector")).color(t.text_dim));
    ui.horizontal_wrapped(|ui| {
        for (mode, label) in [
            (CanvasInspectorMode::Off, "Off"),
            (CanvasInspectorMode::Silhouette, "Silhouette"),
            (CanvasInspectorMode::BlackLight, "Black Light"),
        ] {
            if ui.selectable_label(guides.inspector == mode, label).clicked() {
                out.set_inspector = Some(mode);
            }
        }
    });
    if guides.inspector != CanvasInspectorMode::Off {
        let mut sens = guides.inspector_sensitivity;
        if ui.add(egui::Slider::new(&mut sens, 0..=100).text(tl!("Sensitivity"))).changed() {
            out.set_inspector_sensitivity = Some(sens);
        }
    }
    ui.separator();

    let mut arc_on = guides.arc.enabled;
    if ui.checkbox(&mut arc_on, tl!("Spacing Arc Ruler")).changed() {
        out.set_arc_enabled = Some(arc_on);
    }
    if guides.arc.enabled {
        let mut steps = guides.arc.steps;
        if ui.add(egui::Slider::new(&mut steps, 3..=24).text(tl!("Steps"))).changed() {
            out.set_arc_steps = Some(steps);
        }
        ui.horizontal_wrapped(|ui| {
            let mut ein = guides.arc.ease_in;
            if ui.checkbox(&mut ein, tl!("Ease In")).changed() {
                out.set_arc_ease_in = Some(ein);
            }
            let mut eout = guides.arc.ease_out;
            if ui.checkbox(&mut eout, tl!("Ease Out")).changed() {
                out.set_arc_ease_out = Some(eout);
            }
            if ui.small_button(tl!("Reset")).clicked() {
                out.reset_arc = true;
            }
        });
    }
    ui.separator();

    let mut pins_on = guides.track_pins_enabled;
    if ui.checkbox(&mut pins_on, format!("Arc Tracker Pins ({})", guides.track_pins.len())).changed() {
        out.set_track_pins_enabled = Some(pins_on);
    }
    let cur_frame = tl.map_or(0, |timeline| timeline.current);
    ui.horizontal_wrapped(|ui| {
        if ui.add_enabled(tl.is_some(), egui::Button::new(format!("Pin F{}", cur_frame + 1)).small()).clicked() {
            out.pin_current = true;
        }
        if !guides.track_pins.is_empty() && ui.small_button(tl!("Clear Pins")).clicked() {
            out.clear_pins = true;
        }
    });
    ui.separator();
    ui.weak(tl!("Hold Alt+Q on canvas to Flip-Book prev/cur/next frames."));
}

fn clear_transient_color_gestures(ac: &mut AnimColorUiState) {
    ac.lasso_pts.clear();
    ac.lasso_erasing = false;
    ac.bucket_drag_pts.clear();
    ac.bucket_drag_erasing = false;
    ac.bucket_dragging = false;
    ac.shape_drag_origin = None;
    ac.shape_drag_current = None;
    ac.shape_shift = false;
    ac.shape_alt_center = false;
    ac.hover_doc_pos = None;
}

fn undo_last_range_waypoint(ac: &mut AnimColorUiState) {
    let removed = loop {
        match ac.range_waypoint_order.pop() {
            Some(f) => {
                if ac.range_waypoints.remove(&f).is_some() {
                    break Some(f);
                }
            }
            None => break ac.range_waypoints.pop_last().map(|(f, _)| f),
        }
    };
    if let Some(f) = removed {
        ac.range_overrides.remove(&f);
    }
    sync_range_endpoints(ac);
    ac.range_preview = None;
}

fn apply_color_collect(app: &mut PhotocraftApp, c: &AnimToolsCollect) {
    let ac = &mut app.ui.timeline.anim_color;
    if let Some(m) = c.set_color_mode {
        ac.mode = m;
        ac.auto_next_counter = 0;
        clear_transient_color_gestures(ac);
        if m != AnimColorMode::RangeFill {
            clear_range_state(ac);
        }
    }
    if let Some(em) = c.set_enclose_mode {
        ac.enclose_mode = em;
        ac.auto_next_counter = 0;
        clear_transient_color_gestures(ac);
    }
    if let Some(shape) = c.set_enclose_shape {
        ac.enclose_shape = shape;
        clear_transient_color_gestures(ac);
    }
    if let Some(pm) = c.set_paint_mode {
        ac.paint_mode = pm;
    }
    if let Some(src) = c.set_line_source {
        ac.line_source = src;
        ac.range_preview = None;
    }
    if let Some(gp) = c.set_gap_preview {
        ac.gap_preview = gp;
    }
    if let Some(g) = c.set_gap_radius {
        ac.gap_radius = g.min(15);
        ac.range_preview = None;
    }
    if let Some(s) = c.set_area_scale {
        ac.area_scale = s.min(3);
        ac.range_preview = None;
    }
    if let Some(tol) = c.set_tolerance {
        ac.tolerance = tol.clamp(0.0, 1.0);
    }
    if let Some(ratio) = c.set_min_area_ratio {
        ac.min_area_ratio = ratio.clamp(0.02, 0.50);
        ac.range_preview = None;
    }
    if let Some(aa) = c.set_anti_alias {
        ac.anti_alias = aa;
    }
    if let Some(sel) = c.set_bucket_apply_selected {
        ac.bucket_apply_selected = sel;
    }
    if let Some(b) = c.set_fill_tiny_gaps {
        ac.fill_tiny_gaps = b;
        ac.range_preview = None;
    }
    if let Some(b) = c.set_auto_next {
        ac.auto_next = b;
        ac.auto_next_counter = 0;
    }
    if let Some(n) = c.set_auto_next_strokes {
        ac.auto_next_strokes = n.clamp(1, 16);
        ac.auto_next_counter = 0;
    }
    if let Some(step) = c.set_auto_next_step {
        ac.auto_next_step = step;
    }
    if let Some(rev) = c.set_auto_next_reverse {
        ac.auto_next_reverse = rev;
    }
    if c.reset_auto_next_counter {
        ac.auto_next_counter = 0;
    }
    if let Some(src) = c.set_replace_src {
        ac.replace_src = src;
    }
    if let Some(dst) = c.set_replace_dst {
        ac.replace_dst = dst;
    }
    if let Some(tol) = c.set_replace_tolerance {
        ac.replace_tolerance = tol.min(200);
    }
    if let Some(lid) = c.set_line_layer {
        ac.line_layer_id = lid;
        ac.range_preview = None;
    }
    if c.undo_range_waypoint {
        undo_last_range_waypoint(ac);
    }
    if c.clear_range {
        clear_range_state(ac);
    }
}

fn apply_guides_collect(app: &mut PhotocraftApp, c: &AnimToolsCollect) {
    let g = &mut app.ui.timeline.guides;
    if let Some(m) = c.set_inspector {
        g.inspector = m;
    }
    if let Some(s) = c.set_inspector_sensitivity {
        g.inspector_sensitivity = s.min(100);
    }
    if let Some(b) = c.set_arc_enabled {
        g.arc.enabled = b;
        if !b {
            g.arc.drag_handle = None;
            g.arc.hover_handle = None;
        }
    }
    if let Some(s) = c.set_arc_steps {
        g.arc.steps = s.clamp(3, 24);
    }
    if let Some(b) = c.set_arc_ease_in {
        g.arc.ease_in = b;
    }
    if let Some(b) = c.set_arc_ease_out {
        g.arc.ease_out = b;
    }
    if c.reset_arc {
        g.arc.pts_initialized = false;
        g.arc.drag_handle = None;
        g.arc.hover_handle = None;
    }
    if let Some(b) = c.set_track_pins_enabled {
        g.track_pins_enabled = b;
    }
    if c.clear_pins {
        g.track_pins.clear();
    }
}

fn fg_to_srgb_u8(fg: [f32; 4]) -> [u8; 3] {
    [
        (fg[0].clamp(0.0, 1.0) * 255.0).round() as u8,
        (fg[1].clamp(0.0, 1.0) * 255.0).round() as u8,
        (fg[2].clamp(0.0, 1.0) * 255.0).round() as u8,
    ]
}

fn commit_range_fill_action(app: &mut PhotocraftApp) {
    let ac = &app.ui.timeline.anim_color;
    let wps: Vec<(usize, [f64; 2])> = if ac.range_waypoints.len() >= 2 {
        ac.range_waypoints.iter().map(|(&f, &p)| (f, p)).collect()
    } else if let Some(((f0, p0), (f1, p1))) = ac.range_start.zip(ac.range_end) {
        if f0 <= f1 { vec![(f0, p0), (f1, p1)] } else { vec![(f1, p1), (f0, p0)] }
    } else {
        return;
    };
    let (from, pa) = wps[0];
    let (to, pb) = wps[wps.len() - 1];
    let wp_json: Vec<Value> = wps.iter().map(|&(f, p)| json!({ "frame": f, "x": p[0], "y": p[1] })).collect();
    let overrides: Vec<Value> = ac
        .range_overrides
        .iter()
        .filter(|&(&f, _)| (from..=to).contains(&f))
        .map(|(&f, &[x, y])| json!({ "frame": f, "x": x, "y": y }))
        .collect();
    let mut params = json!({
        "x0": pa[0], "y0": pa[1],
        "x1": pb[0], "y1": pb[1],
        "fromFrame": from, "toFrame": to,
        "waypoints": wp_json,
        "paintMode": ac.paint_mode.as_param(),
        "minAreaRatio": ac.min_area_ratio.clamp(0.02, 0.50),
        "fillTinyGaps": ac.fill_tiny_gaps,
        "gapRadius": ac.gap_radius,
        "areaScale": ac.area_scale,
        "lineSource": ac.line_source.as_param()
    });
    if !overrides.is_empty() {
        params["overrides"] = json!(overrides);
    }
    if ac.line_source == FillLineSource::RefLayer
        && let Some(lid) = ac.line_layer_id
    {
        params["lineLayer"] = json!(lid);
    }
    match app.run("animation.fill.multiFrame", params) {
        Err(e) => app.ui.status = e.to_string(),
        Ok(val) => {
            if !val.get("pending").and_then(Value::as_bool).unwrap_or(false) {
                let updated = val.get("updated").and_then(Value::as_u64).unwrap_or(0);
                app.ui.status = format!("Range Fill: filled {updated} frames");
                app.ui.status_error = false;
            }
            clear_range_state(&mut app.ui.timeline.anim_color);
        }
    }
}

fn run_auto_track_action(app: &mut PhotocraftApp, dir: &str) {
    let cur_frame = app.session.active().and_then(|st| st.doc.timeline.as_ref()).map_or(0, |tl| tl.current);
    let ac = &app.ui.timeline.anim_color;
    let start = ac
        .range_waypoints
        .get(&cur_frame)
        .map(|&p| (cur_frame, p))
        .or_else(|| ac.range_waypoint_order.last().and_then(|&f| ac.range_waypoints.get(&f).map(|&p| (f, p))))
        .or_else(|| ac.range_waypoints.iter().next().map(|(&f, &p)| (f, p)))
        .or(ac.range_start);
    let Some((from, pt)) = start else {
        return;
    };
    let mut params = json!({
        "fromFrame": from,
        "x0": pt[0],
        "y0": pt[1],
        "autoTrack": dir,
        "paintMode": ac.paint_mode.as_param(),
        "minAreaRatio": ac.min_area_ratio.clamp(0.02, 0.50),
        "fillTinyGaps": ac.fill_tiny_gaps,
        "gapRadius": ac.gap_radius,
        "areaScale": ac.area_scale,
        "lineSource": ac.line_source.as_param()
    });
    if ac.line_source == FillLineSource::RefLayer
        && let Some(lid) = ac.line_layer_id
    {
        params["lineLayer"] = json!(lid);
    }
    match app.run("animation.fill.multiFrame", params) {
        Err(e) => app.ui.status = e.to_string(),
        Ok(val) => {
            if !val.get("pending").and_then(Value::as_bool).unwrap_or(false) {
                let updated = val.get("updated").and_then(Value::as_u64).unwrap_or(0);
                app.ui.status = if let Some(stopped) = val.get("stoppedAt").and_then(Value::as_u64) {
                    format!("Range Fill: filled {updated} frames (stopped at F{})", stopped + 1)
                } else {
                    format!("Range Fill: filled {updated} frames")
                };
                app.ui.status_error = false;
            }
            clear_range_state(&mut app.ui.timeline.anim_color);
        }
    }
}

fn run_replace_color_range_action(app: &mut PhotocraftApp) {
    let ac = &app.ui.timeline.anim_color;
    let src_hex = format!("#{:02x}{:02x}{:02x}", ac.replace_src[0], ac.replace_src[1], ac.replace_src[2]);
    let dst_hex = format!("#{:02x}{:02x}{:02x}", ac.replace_dst[0], ac.replace_dst[1], ac.replace_dst[2]);
    let tol = f64::from(ac.replace_tolerance);
    let active_id = app.session.active().and_then(|st| st.active_layer);
    let selected_frames: Vec<usize> = app.ui.timeline.selection.active_layer_frames(active_id).into_iter().collect();
    let mut params = json!({
        "sourceColor": src_hex,
        "targetColor": dst_hex,
        "tolerance": tol,
    });
    if selected_frames.len() > 1 {
        params["frames"] = json!(selected_frames);
    }
    if let Err(e) = app.run("animation.fill.replaceColorRange", params) {
        app.ui.status = e.to_string();
    }
}

pub(crate) fn apply_anim_tools_collect(app: &mut PhotocraftApp, c: AnimToolsCollect) {
    apply_color_collect(app, &c);
    apply_guides_collect(app, &c);

    if c.pick_replace_src_fg {
        app.ui.timeline.anim_color.replace_src = fg_to_srgb_u8(app.session.tools.foreground);
    }
    if c.pick_replace_dst_fg {
        app.ui.timeline.anim_color.replace_dst = fg_to_srgb_u8(app.session.tools.foreground);
    }
    if let Some(dir) = c.auto_track_dir {
        run_auto_track_action(app, dir);
    }
    if c.preview_range {
        crate::canvas::anim_inspect_overlay::recompute_range_preview(app);
    }
    if c.commit_range {
        commit_range_fill_action(app);
    }
    if c.run_replace_color_range {
        run_replace_color_range_action(app);
    }
    if c.pin_current
        && let Some(st) = app.session.active()
        && let Some(tl) = &st.doc.timeline
    {
        let center = [st.doc.size.width as f32 * 0.5, st.doc.size.height as f32 * 0.5];
        upsert_arc_pin(&mut app.ui.timeline.guides.track_pins, tl.current, center);
    }
    for (cmd, params) in c.actions {
        if let Err(e) = app.run(cmd, params) {
            app.ui.status = e.to_string();
        }
    }
    if c.extract_swatches
        && let Ok(val) = app.run("animation.fill.extractSwatches", json!({ "max": 8 }))
        && let Some(arr) = val.get("swatches").and_then(|v| v.as_array())
    {
        app.ui.timeline.anim_color.swatches = arr.iter().filter_map(|v| v.as_str().map(str::to_string)).collect();
    }
}

/// Runs transient `Alt+Q` Hold-to-Flip over prev -> current -> next frames while Q is held,
/// restoring the original frame on release.
pub(crate) fn tick_hold_to_flip(app: &mut PhotocraftApp, ctx: &egui::Context) {
    let held = Focus::of(ctx) == Focus::None
        && !app.ui.timeline.playing
        && ctx.input(|i| i.modifiers.alt && !i.modifiers.command && !i.modifiers.ctrl && !i.modifiers.shift && i.key_down(Key::Q));

    let Some((cur, dur)) = app.session.active().and_then(|st| st.doc.timeline.as_ref().map(|tl| (tl.current, tl.duration))) else {
        app.ui.timeline.guides.hold_flip_active = false;
        app.ui.timeline.guides.hold_flip_frame = None;
        return;
    };
    if dur <= 1 {
        return;
    }

    if !held {
        if app.ui.timeline.guides.hold_flip_active {
            let restore = app.ui.timeline.guides.hold_flip_frame.take();
            app.ui.timeline.guides.hold_flip_active = false;
            if let Some(orig) = restore {
                let _ = app.run("timeline.setFrame", json!({ "frame": orig as u64 }));
            }
        }
        return;
    }

    let now = ctx.input(|i| i.time);
    let anchor = if !app.ui.timeline.guides.hold_flip_active {
        app.ui.timeline.guides.hold_flip_active = true;
        app.ui.timeline.guides.hold_flip_frame = Some(cur);
        app.ui.timeline.guides.hold_flip_last_step = now;
        cur
    } else {
        app.ui.timeline.guides.hold_flip_frame.unwrap_or(cur)
    };

    ctx.request_repaint_after(Duration::from_millis(60));
    if now - app.ui.timeline.guides.hold_flip_last_step < 0.16 {
        return;
    }
    app.ui.timeline.guides.hold_flip_last_step = now;
    let prev = anchor.saturating_sub(1);
    let next = (anchor + 1).min(dur - 1);
    let target = if cur == prev {
        anchor
    } else if cur == anchor && next != anchor {
        next
    } else {
        prev
    };
    let _ = app.run("timeline.setFrame", json!({ "frame": target as u64 }));
}
