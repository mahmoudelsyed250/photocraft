//! Compact icon-first Stage 3A animator tools for the Timeline toolbar:
//! - Non-Destructive One-Click Clean-Up (`animation.cleanup.toggle`)
//! - Animator Coloring Suite (`animation.fill.*`: Smart Bucket, Enclose & Fill, Range Fill, Swatches)
//! - Motion Guides & View Inspector (Silhouette, Black-Light Gaps, Spacing Arc, Arc Tracker Pins, Hold-to-Flip `Alt+Q`)

use std::collections::BTreeMap;
use std::time::Duration;

use egui::{Color32, CornerRadius, Key, Rect, RichText, Sense, Stroke, StrokeKind, pos2, vec2};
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
    pub line_source: FillLineSource,
    #[serde(default = "default_true")]
    pub gap_preview: bool,
    #[serde(default = "default_gap")]
    pub gap_radius: u8,
    #[serde(default = "default_expand")]
    pub area_scale: u8,
    #[serde(default = "default_true")]
    pub fill_tiny_gaps: bool,
    #[serde(default)]
    pub auto_next: bool,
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
    pub lasso_pts: Vec<[f64; 2]>,
    #[serde(default, skip)]
    pub lasso_erasing: bool,
    #[serde(default, skip)]
    pub hover_doc_pos: Option<[f32; 2]>,
    #[serde(default, skip)]
    pub range_start: Option<(usize, [f64; 2])>,
    #[serde(default, skip)]
    pub range_end: Option<(usize, [f64; 2])>,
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
            line_source: FillLineSource::AllVisible,
            gap_preview: true,
            gap_radius: default_gap(),
            area_scale: default_expand(),
            fill_tiny_gaps: true,
            auto_next: false,
            replace_src: default_replace_src(),
            replace_dst: default_replace_dst(),
            replace_tolerance: default_replace_tol(),
            line_layer_id: None,
            swatches: Vec::new(),
            lasso_pts: Vec::new(),
            lasso_erasing: false,
            hover_doc_pos: None,
            range_start: None,
            range_end: None,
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
    pub set_line_source: Option<FillLineSource>,
    pub set_gap_preview: Option<bool>,
    pub set_gap_radius: Option<u8>,
    pub set_area_scale: Option<u8>,
    pub set_fill_tiny_gaps: Option<bool>,
    pub set_auto_next: Option<bool>,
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

fn compact_dropdown_chrome(ui: &mut egui::Ui, t: &Tokens, icon: &str, active: bool, tip: &str, label: &str) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(vec2(34.0, 22.0), Sense::click());
    let open = egui::Popup::is_id_open(ui.ctx(), egui::Popup::default_response_id(&resp));
    let (fill, stroke, tint) = if active || open {
        (t.accent_soft, Stroke::new(1.0, t.accent), t.accent_text)
    } else if resp.hovered() {
        (t.hover, Stroke::new(1.0, t.field_border), t.text)
    } else {
        (t.field, Stroke::new(1.0, t.field_border), t.icon)
    };
    ui.painter().rect_filled(rect, CornerRadius::from(t.radius_sm), fill);
    ui.painter().rect_stroke(rect, CornerRadius::from(t.radius_sm), stroke, StrokeKind::Inside);
    let icon_rect = Rect::from_min_max(rect.min + vec2(3.0, 0.0), pos2(rect.left() + 19.0, rect.bottom()));
    let arrow_rect = Rect::from_min_max(pos2(rect.right() - 13.0, rect.top()), rect.max - vec2(2.0, 0.0));
    crate::icons::paint(ui, icon_rect, icon, 13.0, tint);
    crate::icons::paint(ui, arrow_rect, "chevron-down", 10.0, tint);
    let resp = resp.on_hover_text(tip);
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, label));
    resp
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
    crate::icons::paint(ui, rect, "wand-sparkles", 13.5, tint);
    let resp = resp.on_hover_text(tip);
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, tl!("Clean-Up Layer")));
    if resp.clicked() {
        out.stop = true;
        out.actions.push(("animation.cleanup.toggle", json!({})));
    }
}

fn color_mode_pills(ui: &mut egui::Ui, cur: AnimColorMode, out: &mut AnimToolsCollect) {
    ui.horizontal(|ui| {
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
    ui.horizontal(|ui| {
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
    ui.horizontal(|ui| {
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
        AnimColorMode::SmartBucket => "Click inside closed lineart on canvas to fill.",
        AnimColorMode::EncloseFill => match state.enclose_mode {
            EncloseSubMode::FreehandFill => "Drag lasso to fill interior immediately (Alt+Drag erases).",
            EncloseSubMode::FreehandErase => "Drag lasso to erase interior pixels.",
            EncloseSubMode::EncloseLineart => "Drag lasso around lineart pockets to enclose & fill.",
        },
        AnimColorMode::RangeFill => "Click region at Frame A, scrub to Frame B & click, then Fill.",
    }
}

fn range_fill_controls(ui: &mut egui::Ui, t: &Tokens, state: &AnimColorUiState, out: &mut AnimToolsCollect) {
    ui.separator();
    let a_txt = state.range_start.map_or("--".into(), |(f, _)| format!("F{}", f + 1));
    let b_txt = state.range_end.map_or("--".into(), |(f, _)| format!("F{}", f + 1));
    let ready = state.range_start.is_some() && state.range_end.is_some();
    ui.horizontal(|ui| {
        ui.label(RichText::new(format!("A: {a_txt}  B: {b_txt}")).monospace().color(t.text_dim));
        if ui.add_enabled(ready, egui::Button::new(tl!("Preview"))).clicked() {
            out.preview_range = true;
        }
        if ui.add_enabled(ready, egui::Button::new(tl!("Apply Range"))).clicked() {
            out.stop = true;
            out.commit_range = true;
        }
        if (state.range_start.is_some() || state.range_end.is_some() || state.range_preview.is_some())
            && ui.small_button(tl!("Clear")).clicked()
        {
            out.clear_range = true;
        }
    });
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

fn auto_next_checkbox(ui: &mut egui::Ui, state: &AnimColorUiState, out: &mut AnimToolsCollect) {
    let eligible = state.mode == AnimColorMode::SmartBucket
        || (state.mode == AnimColorMode::EncloseFill && state.enclose_mode != EncloseSubMode::FreehandErase);
    if !eligible {
        return;
    }
    let mut auto_next = state.auto_next;
    if ui
        .checkbox(&mut auto_next, tl!("Auto-Next Drawing"))
        .on_hover_text(tl!("Automatically advance playhead to next drawing after fill, skipping Holds"))
        .changed()
    {
        out.set_auto_next = Some(auto_next);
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

pub(crate) fn color_suite_toolbar_dropdown(
    ui: &mut egui::Ui,
    t: &Tokens,
    doc: Option<&Document>,
    state: &AnimColorUiState,
    selected_frame_count: usize,
    out: &mut AnimToolsCollect,
) {
    let active = state.mode != AnimColorMode::Off;
    let tip = tl!("Animator Coloring Suite: Smart Gap-Closing Bucket, Enclose & Fill, Range Fill, Replace Color, and Swatches");
    let resp = compact_dropdown_chrome(ui, t, "paint-bucket", active, tip, tl!("Animator Coloring"));

    egui::Popup::menu(&resp).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside).show(|ui| {
        ui.set_min_width(284.0);
        color_mode_pills(ui, state.mode, out);
        if state.mode == AnimColorMode::EncloseFill {
            enclose_mode_pills(ui, state.enclose_mode, out);
        }
        ui.weak(tl!(color_mode_hint(state)));
        auto_next_checkbox(ui, state, out);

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
                let mut preview = state.gap_preview;
                if ui.checkbox(&mut preview, tl!("Gap Preview")).changed() {
                    out.set_gap_preview = Some(preview);
                }
            }
            if state.mode == AnimColorMode::EncloseFill {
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
    });
}

pub(crate) fn inspector_toolbar_dropdown(ui: &mut egui::Ui, t: &Tokens, tl: &Timeline, guides: &AnimGuidesUiState, out: &mut AnimToolsCollect) {
    let active = guides.inspector != CanvasInspectorMode::Off || guides.arc.enabled || guides.track_pins_enabled || !guides.track_pins.is_empty();
    let tip = tl!("Motion Guides & View Inspector: Silhouette, Black-Light gap finder, Spacing Arc, Arc Pins, Hold-to-Flip (Alt+Q)");
    let resp = compact_dropdown_chrome(ui, t, "compass", active, tip, tl!("Motion Guides and Inspector"));

    egui::Popup::menu(&resp).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside).show(|ui| {
        ui.set_min_width(248.0);
        ui.label(RichText::new(tl!("View Inspector")).color(t.text_dim));
        ui.horizontal(|ui| {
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
            ui.horizontal(|ui| {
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
        ui.horizontal(|ui| {
            if ui.small_button(format!("Pin F{}", tl.current + 1)).clicked() {
                out.pin_current = true;
            }
            if !guides.track_pins.is_empty() && ui.small_button(tl!("Clear Pins")).clicked() {
                out.clear_pins = true;
            }
        });
        ui.separator();
        ui.weak(tl!("Hold Alt+Q on canvas to Flip-Book prev/cur/next frames."));
    });
}

fn apply_color_collect(app: &mut PhotocraftApp, c: &AnimToolsCollect) {
    let ac = &mut app.ui.timeline.anim_color;
    if let Some(m) = c.set_color_mode {
        ac.mode = m;
        ac.lasso_pts.clear();
        ac.lasso_erasing = false;
        ac.hover_doc_pos = None;
        if m != AnimColorMode::RangeFill {
            ac.range_start = None;
            ac.range_end = None;
            ac.range_overrides.clear();
            ac.range_preview = None;
        }
    }
    if let Some(em) = c.set_enclose_mode {
        ac.enclose_mode = em;
        ac.lasso_pts.clear();
        ac.lasso_erasing = false;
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
    if let Some(b) = c.set_fill_tiny_gaps {
        ac.fill_tiny_gaps = b;
    }
    if let Some(b) = c.set_auto_next {
        ac.auto_next = b;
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
    if c.clear_range {
        ac.range_start = None;
        ac.range_end = None;
        ac.range_overrides.clear();
        ac.range_preview = None;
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
    let Some(((f0, p0), (f1, p1))) = ac.range_start.zip(ac.range_end) else {
        return;
    };
    let ((from, pa), (to, pb)) = if f0 <= f1 { ((f0, p0), (f1, p1)) } else { ((f1, p1), (f0, p0)) };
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
    if let Err(e) = app.run("animation.fill.multiFrame", params) {
        app.ui.status = e.to_string();
    } else {
        app.ui.timeline.anim_color.range_start = None;
        app.ui.timeline.anim_color.range_end = None;
        app.ui.timeline.anim_color.range_overrides.clear();
        app.ui.timeline.anim_color.range_preview = None;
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
