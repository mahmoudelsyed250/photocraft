//! Layers panel row: the right-hand indicators and the name between them and the thumbnails
//! (#144).
//!
//! The indicators (lock, fx badge with its effects triangle, link, the blend-mode label) are
//! laid out first, from the row's right edge inward; the name gets the width that is left and
//! is cut with an ellipsis, so a long name never runs under an indicator at any panel width or
//! UI scale. The blend-mode label is optional: it is dropped before the name gets too narrow.
//! The rects drawn each frame are recorded ([`recorded`]) for tests and automation.

use egui::{Align2, FontId, Galley, Painter, Pos2, Rect, Sense, Shape, Stroke, pos2, vec2};
use photocraft_color::BlendMode;
use photocraft_doc::{Adjustment, Layer, LayerContent};
use serde_json::{Value, json};
use std::sync::Arc;

use crate::icons;
use crate::theme::{self, Tokens};

/// Space kept free at a row's right edge: the overlay scrollbar sits there.
pub const RIGHT_PAD: f32 = 10.0;
/// Gap between indicators, and between the name and the first indicator.
const GAP: f32 = 4.0;
/// Width of an icon indicator (lock, link).
const ICON_W: f32 = 14.0;
/// Width of the effects triangle beside the fx badge.
const TRIANGLE_W: f32 = 10.0;
/// Width of the timeline-only ANIM / STATIC pill badge.
const ANIM_BADGE_W: f32 = 44.0;
/// The blend-mode label is shown only while the name keeps at least this much room.
pub const MIN_NAME_W: f32 = 64.0;

/// A right-hand row indicator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Indicator {
    /// An adjustment PhotoCraft keeps as imported but cannot render (#6541).
    Unsupported,
    Lock,
    FxTriangle,
    Fx,
    SmartFilters,
    Link,
    IgnoreCamera,
    RefLayer,
    TrackMatte,
    MatteSource,
    AnimFx,
    LayerMotion,
    AnimBadge,
    Blend,
}

/// Track Matte indicator summary for one Layers panel row.
#[derive(Clone, Debug, Default)]
pub struct RowMatteInfo {
    /// Display name of the matte source layer when this row has a Track Matte.
    pub source_name: Option<String>,
    /// Target layers referencing this row as their matte source.
    pub target_ids: Vec<photocraft_doc::LayerId>,
}

/// Where one row's name and indicators went this frame (screen points).
#[derive(Clone, Debug)]
pub struct RowRects {
    pub layer: u64,
    pub row: Rect,
    /// Visible layer thumbnail; None when thumbnails are disabled.
    pub thumbnail: Option<Rect>,
    /// The name as painted (after truncation); `None` when there was no room for it.
    pub name: Option<Rect>,
    pub indicators: Vec<(Indicator, Rect)>,
}

/// Lay out `items` (right to left, with their widths; `Blend` is optional) inside `row`,
/// leaving the name the span from `name_left`. Returns the indicator rects and the name's
/// right limit.
pub fn layout(row: Rect, name_left: f32, items: &[(Indicator, f32)]) -> (Vec<(Indicator, Rect)>, f32) {
    let mut right = row.right() - RIGHT_PAD;
    let mut out = Vec::with_capacity(items.len());
    for &(kind, w) in items {
        let w = w.max(0.0);
        // The fx badge hugs its triangle; everything else keeps a gap.
        let gap = if kind == Indicator::Fx && out.last().is_some_and(|(k, _)| *k == Indicator::FxTriangle) { 1.0 } else { GAP };
        let left = right - w;
        if kind == Indicator::Blend && left - GAP - name_left < MIN_NAME_W {
            continue;
        }
        out.push((kind, Rect::from_min_max(pos2(left, row.top()), pos2(right, row.bottom()))));
        right = left - gap;
    }
    let name_right = out.last().map_or(right, |(_, r)| r.left() - GAP);
    (out, name_right)
}

/// The PSD key of the adjustment `l` holds when PhotoCraft keeps it as imported but cannot
/// render it.
pub fn unsupported_key(l: &Layer) -> Option<&str> {
    match &l.content {
        LayerContent::Adjustment(Adjustment::Unsupported { psd_key, .. }) => Some(psd_key),
        _ => None,
    }
}

/// Whether `l` shows the `ANIM` / `STATIC` badge (only in documents with a timeline, on raster
/// non-frame layers).
pub fn shows_anim_badge(l: &Layer, has_timeline: bool) -> bool {
    has_timeline && matches!(l.content, LayerContent::Raster(_)) && l.frame.is_none()
}

/// Whether `l` shows the `Ignore Camera` screen-pin icon (timeline documents with `ignore_camera`).
pub fn shows_ignore_camera_badge(l: &Layer, has_timeline: bool) -> bool {
    has_timeline && l.ignore_camera
}

/// Whether `l` shows the Anim FX clickable icon badge (only when at least one Anim FX effect is enabled).
pub fn shows_anim_fx_badge(l: &Layer) -> bool {
    l.anim_fx.as_deref().is_some_and(photocraft_doc::LayerAnimFx::has_any_effect)
}

/// Whether `l` shows the Layer Motion clickable diamond badge (only when at least one motion key exists).
pub fn shows_layer_motion_badge(l: &Layer) -> bool {
    l.anim_motion.as_deref().is_some_and(photocraft_doc::LayerMotion::has_any_keys)
}

/// Whether `l` shows the Track Matte icon badge.
pub fn shows_track_matte_badge(l: &Layer) -> bool {
    l.track_matte.is_some_and(|tm| tm.mode != photocraft_doc::TrackMatteMode::None)
}

/// Width the always-shown indicators of `l` take at the row's right (blend label excluded).
pub fn reserved_width(l: &Layer) -> f32 {
    reserved_width_in(l, false)
}

/// [`reserved_width`] with timeline-aware indicators included when `has_timeline` is true.
pub fn reserved_width_in(l: &Layer, has_timeline: bool) -> f32 {
    reserved_width_with_ref(l, has_timeline, false)
}

/// [`reserved_width_in`] including the Reference Layer pin indicator when `is_ref_layer` is true.
pub fn reserved_width_with_ref(l: &Layer, has_timeline: bool, is_ref_layer: bool) -> f32 {
    reserved_width_with_matte(l, has_timeline, is_ref_layer, false)
}

/// [`reserved_width_with_ref`] including the Matte Source indicator when `is_matte_source` is true.
pub fn reserved_width_with_matte(l: &Layer, has_timeline: bool, is_ref_layer: bool, is_matte_source: bool) -> f32 {
    let mut w = RIGHT_PAD;
    if unsupported_key(l).is_some() {
        w += ICON_W + GAP;
    }
    if l.locks.any() {
        w += ICON_W + GAP;
    }
    let smart = crate::smart_ui::has_filters(l);
    if !l.effects.items.is_empty() || smart {
        w += TRIANGLE_W + GAP;
    }
    if !l.effects.items.is_empty() {
        w += 13.0 + GAP;
    }
    if smart {
        w += ICON_W + GAP;
    }
    if l.link_group.is_some() {
        w += ICON_W + GAP;
    }
    if is_ref_layer {
        w += ICON_W + GAP;
    }
    if shows_track_matte_badge(l) {
        w += ICON_W + GAP;
    }
    if is_matte_source {
        w += ICON_W + GAP;
    }
    if shows_ignore_camera_badge(l, has_timeline) {
        w += ICON_W + GAP;
    }
    if shows_anim_fx_badge(l) {
        w += ICON_W + GAP;
    }
    if shows_layer_motion_badge(l) {
        w += ICON_W + GAP;
    }
    if shows_anim_badge(l, has_timeline) {
        w += ANIM_BADGE_W + GAP;
    }
    w
}

/// Group indentation for a row at `depth`: 14 pt a level, squeezed when the panel is so narrow
/// that it would leave the name less than [`MIN_NAME_W`] (`fixed` = everything else in the row).
pub fn indent(depth: usize, row_width: f32, fixed: f32) -> f32 {
    (depth as f32 * 14.0).min((row_width - fixed - MIN_NAME_W).max(0.0))
}

/// A single-line galley cut with "…" to `max_width` (nothing when there's no room).
pub fn truncated(painter: &Painter, text: &str, font: FontId, color: egui::Color32, italics: bool, max_width: f32) -> Option<Arc<Galley>> {
    if max_width < 8.0 {
        return None;
    }
    let format = egui::text::TextFormat { font_id: font, color, italics, ..Default::default() };
    let layout = |s: &str, wrap: bool| {
        let mut job = egui::text::LayoutJob::default();
        job.append(s, 0.0, format.clone());
        if wrap {
            job.wrap = egui::text::TextWrapping { max_width, max_rows: 1, break_anywhere: true, overflow_character: Some('…') };
        }
        painter.layout_job(job)
    };
    // A right-to-left name (Arabic, Hebrew) too long for the row is cut at its logical end, so its
    // start stays and "…" is at the left (`bidi_text::elide`).
    if let Some(shown) = crate::bidi_text::elide(text, |s| layout(s, false).size().x <= max_width) {
        return Some(layout(&shown, false));
    }
    // egui puts a right-to-left name into display order itself; left-to-right names are cut at
    // their right end by egui.
    Some(layout(text, true))
}

/// Paint `l`'s right-hand indicators in `row` and handle interactive badges. Returns the
/// name's right limit, the indicator rects, and whether an interactive indicator was clicked this
/// frame (so the row doesn't also treat the click as a selection).
#[allow(clippy::too_many_arguments)]
pub fn indicators(
    ui: &egui::Ui,
    painter: &Painter,
    row: Rect,
    name_left: f32,
    l: &Layer,
    fx_open: bool,
    has_timeline: bool,
    actions: &mut Vec<(String, Value)>,
) -> (f32, Vec<(Indicator, Rect)>, bool) {
    indicators_with_ref(ui, painter, row, name_left, l, fx_open, has_timeline, false, actions)
}

fn paint_anim_fx_indicator(
    ui: &egui::Ui,
    t: &Tokens,
    r: Rect,
    l: &Layer,
    actions: &mut Vec<(String, Value)>,
) -> bool {
    let color = if l.has_active_anim_fx() { t.accent } else { t.text_faint };
    icons::paint(ui, Rect::from_center_size(r.center(), vec2(ICON_W, ICON_W)), "wand-sparkles", 12.0, color);
    let resp = ui.interact(r, ui.scope_id().with(("row-anim-fx", l.id.0)), Sense::click());
    let clicked = resp.clicked();
    if clicked {
        actions.push(("layer.select".into(), json!({"layer": l.id.0, "mode": "replace"})));
        actions.push(("ui.openAnimFx".into(), Value::Null));
    }
    let name = l.name.clone();
    let resp = resp.on_hover_text(tl!("Anim FX — click to open Anim FX Studio"));
    resp.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Button, true, format!("Anim FX {name}")));
    clicked
}

fn paint_layer_motion_indicator(
    ui: &egui::Ui,
    t: &Tokens,
    r: Rect,
    l: &Layer,
    actions: &mut Vec<(String, Value)>,
) -> bool {
    let color = if l.has_active_anim_motion() { t.accent } else { t.text_faint };
    icons::paint(ui, Rect::from_center_size(r.center(), vec2(ICON_W, ICON_W)), "diamond", 12.0, color);
    let resp = ui.interact(r, ui.scope_id().with(("row-layer-motion", l.id.0)), Sense::click());
    let clicked = resp.clicked();
    let is_adj = matches!(l.content, LayerContent::Adjustment(_));
    if clicked {
        actions.push(("layer.select".into(), json!({"layer": l.id.0, "mode": "replace"})));
        if is_adj {
            actions.push(("ui.properties".into(), json!(true)));
            let first_ch = l.anim_motion.as_deref().and_then(|m| {
                m.tracks
                    .iter()
                    .find(|(ch, tr)| ch.is_adjustment() && !tr.is_empty())
                    .or_else(|| m.tracks.iter().find(|(_, tr)| !tr.is_empty()))
                    .map(|(&ch, _)| ch.id())
            });
            actions.push(("ui.openAdjGraph".into(), json!({"layer": l.id.0, "channel": first_ch})));
        } else {
            actions.push(("ui.openLayerMotion".into(), Value::Null));
        }
    }
    let tip = if is_adj {
        tl!("Animated Adjustment - click to open Properties and Graph Studio")
    } else {
        tl!("Layer Motion - click to open Layer Motion panel")
    };
    let name = l.name.clone();
    let resp = resp.on_hover_text(tip);
    resp.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Button, true, format!("Layer Motion {name}")));
    clicked
}

fn paint_anim_badge_indicator(
    ui: &egui::Ui,
    painter: &Painter,
    t: &Tokens,
    r: Rect,
    l: &Layer,
    actions: &mut Vec<(String, Value)>,
) -> bool {
    let is_anim = l.video.is_some();
    let pill = Rect::from_center_size(r.center(), vec2(r.width(), 16.0));
    let resp = ui.interact(pill, ui.scope_id().with(("row-anim-badge", l.id.0)), Sense::click());
    let (fill, border, fg) = if is_anim {
        if resp.hovered() {
            (t.accent, t.accent, t.primary_text)
        } else {
            (t.accent_soft, t.accent_border, t.accent_text)
        }
    } else if resp.hovered() {
        (t.hover, t.field_border, t.text)
    } else {
        (t.field, t.field_border, t.text_dim)
    };
    painter.rect_filled(pill, egui::CornerRadius::from(t.radius_sm), fill);
    painter.rect_stroke(pill, egui::CornerRadius::from(t.radius_sm), Stroke::new(1.0, border), egui::StrokeKind::Inside);
    let text = if is_anim { "ANIM" } else { "STATIC" };
    let g = painter.layout_no_wrap(text.into(), theme::semibold(9.0), fg);
    painter.galley(pos2(pill.center().x - g.size().x / 2.0, pill.center().y - g.size().y / 2.0), g, fg);
    let clicked = resp.clicked();
    if clicked {
        actions.push(("animation.layer.toggleKind".into(), json!({"layer": l.id.0})));
    }
    let tip = if is_anim {
        tl!("Animation layer — click to convert or safely extract a static copy")
    } else {
        tl!("Static layer — click to convert to an animation layer at the current frame")
    };
    let resp = resp.on_hover_text(tip);
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, format!("{text} {}", l.name)));
    clicked
}

fn paint_track_matte_indicator(
    ui: &egui::Ui,
    t: &Tokens,
    r: Rect,
    l: &Layer,
    matte_info: &RowMatteInfo,
    actions: &mut Vec<(String, Value)>,
) -> bool {
    let Some(tm) = l.track_matte.filter(|tm| tm.mode != photocraft_doc::TrackMatteMode::None) else {
        return false;
    };
    let color = if tm.enabled { t.accent } else { t.text_faint };
    icons::paint(ui, Rect::from_center_size(r.center(), vec2(ICON_W, ICON_W)), "layer-mask", 12.0, color);
    let resp = ui.interact(r, ui.scope_id().with(("row-track-matte", l.id.0)), Sense::click());
    let clicked = resp.clicked();
    if clicked {
        if ui.input(|i| i.modifiers.shift) {
            actions.push(("layer.setTrackMatte".into(), json!({"layer": l.id.0, "enabled": !tm.enabled})));
        } else {
            actions.push(("layer.select".into(), json!({"layer": tm.source.0, "mode": "replace"})));
        }
    }
    let src_name = matte_info.source_name.as_deref().unwrap_or("Unknown");
    let tip = format!("{}: {} — {}", tl!(tm.mode.label()), src_name, tl!("Click to select source, Shift+Click to toggle bypass"));
    let name = l.name.clone();
    let resp = resp.on_hover_text(tip);
    resp.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Button, true, format!("Track Matte {name}")));
    clicked
}

fn paint_matte_source_indicator(
    ui: &egui::Ui,
    t: &Tokens,
    r: Rect,
    l: &Layer,
    matte_info: &RowMatteInfo,
    actions: &mut Vec<(String, Value)>,
) -> bool {
    let color = if l.matte_hidden { t.text_faint } else { t.accent_text };
    icons::paint(ui, Rect::from_center_size(r.center(), vec2(ICON_W, ICON_W)), "contrast", 12.0, color);
    let resp = ui.interact(r, ui.scope_id().with(("row-matte-source", l.id.0)), Sense::click());
    let clicked = resp.clicked();
    if clicked
        && let Some(&first_target) = matte_info.target_ids.first()
    {
        actions.push(("layer.select".into(), json!({"layer": first_target.0, "mode": "replace"})));
    }
    let count = matte_info.target_ids.len();
    let tip = format!("{} ({count} {}) — {}", tl!("Track Matte Source"), tl!("linked"), tl!("Click to select target"));
    let name = l.name.clone();
    let resp = resp.on_hover_text(tip);
    resp.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Button, true, format!("Track Matte Source {name}")));
    clicked
}

#[allow(clippy::too_many_arguments)]
pub fn indicators_with_ref(
    ui: &egui::Ui,
    painter: &Painter,
    row: Rect,
    name_left: f32,
    l: &Layer,
    fx_open: bool,
    has_timeline: bool,
    is_ref_layer: bool,
    actions: &mut Vec<(String, Value)>,
) -> (f32, Vec<(Indicator, Rect)>, bool) {
    indicators_with_matte(ui, painter, row, name_left, l, fx_open, has_timeline, is_ref_layer, &RowMatteInfo::default(), actions)
}

#[allow(clippy::too_many_arguments)]
fn collect_indicator_items(
    l: &Layer,
    has_fx: bool,
    has_smart: bool,
    has_timeline: bool,
    is_ref_layer: bool,
    has_matte_targets: bool,
    fx_galley: Option<&Arc<Galley>>,
    blend_galley: Option<&Arc<Galley>>,
) -> Vec<(Indicator, f32)> {
    let mut items = Vec::new();
    if unsupported_key(l).is_some() {
        items.push((Indicator::Unsupported, ICON_W));
    }
    if l.locks.any() {
        items.push((Indicator::Lock, ICON_W));
    }
    if has_fx || has_smart {
        items.push((Indicator::FxTriangle, TRIANGLE_W));
    }
    if has_smart {
        items.push((Indicator::SmartFilters, ICON_W));
    }
    if let Some(g) = fx_galley {
        items.push((Indicator::Fx, g.size().x));
    }
    if l.link_group.is_some() {
        items.push((Indicator::Link, ICON_W));
    }
    if is_ref_layer {
        items.push((Indicator::RefLayer, ICON_W));
    }
    if shows_track_matte_badge(l) {
        items.push((Indicator::TrackMatte, ICON_W));
    }
    if has_matte_targets {
        items.push((Indicator::MatteSource, ICON_W));
    }
    if shows_ignore_camera_badge(l, has_timeline) {
        items.push((Indicator::IgnoreCamera, ICON_W));
    }
    if shows_anim_fx_badge(l) {
        items.push((Indicator::AnimFx, ICON_W));
    }
    if shows_layer_motion_badge(l) {
        items.push((Indicator::LayerMotion, ICON_W));
    }
    if shows_anim_badge(l, has_timeline) {
        items.push((Indicator::AnimBadge, ANIM_BADGE_W));
    }
    if let Some(g) = blend_galley {
        items.push((Indicator::Blend, g.size().x));
    }
    items
}

#[allow(clippy::too_many_arguments)]
fn paint_fx_triangle_indicator(
    ui: &egui::Ui,
    painter: &Painter,
    t: &Tokens,
    r: Rect,
    l: &Layer,
    fx_open: bool,
    has_smart: bool,
    actions: &mut Vec<(String, Value)>,
) -> bool {
    let resp = ui.interact(r, ui.scope_id().with(("fx-disclosure", l.id.0)), Sense::click());
    paint_triangle(painter, r.center(), fx_open, if resp.hovered() { t.text } else { t.icon });
    let clicked = resp.clicked();
    if clicked {
        let all = ui.input(|i| i.modifiers.alt);
        actions.push(("layer.setEffectsExpanded".into(), json!({"layer": l.id.0, "expanded": !fx_open, "all": all})));
    }
    let (verb, name) = (if fx_open { tl!("Collapse") } else { tl!("Expand") }, l.name.clone());
    let tip = match (has_smart, fx_open) {
        (true, true) => tl!("Hide the layer's effects and Smart Filters  ({key}-click: all layers)"),
        (true, false) => tl!("Show the layer's effects and Smart Filters  ({key}-click: all layers)"),
        (false, true) => tl!("Hide the layer's effects  ({key}-click: all layers)"),
        (false, false) => tl!("Show the layer's effects  ({key}-click: all layers)"),
    };
    let resp = resp.on_hover_text(crate::i18n::fmt(tip, &[("key", &crate::shortcuts::pretty("Alt"))]));
    resp.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Button, true, format!("{verb} effects {name}")));
    clicked
}

#[allow(clippy::too_many_arguments)]
pub fn indicators_with_matte(
    ui: &egui::Ui,
    painter: &Painter,
    row: Rect,
    name_left: f32,
    l: &Layer,
    fx_open: bool,
    has_timeline: bool,
    is_ref_layer: bool,
    matte_info: &RowMatteInfo,
    actions: &mut Vec<(String, Value)>,
) -> (f32, Vec<(Indicator, Rect)>, bool) {
    let t = Tokens::get(ui.ctx());
    let has_fx = !l.effects.items.is_empty();
    let has_smart = crate::smart_ui::has_filters(l);
    let show_blend = l.blend != BlendMode::Normal && l.blend != BlendMode::PassThrough;
    let fx_galley = has_fx.then(|| painter.layout_no_wrap("fx".into(), theme::semibold(11.0), t.text_dim));
    let blend_galley = show_blend.then(|| painter.layout_no_wrap(tl!(l.blend.label()).into(), FontId::proportional(10.5), t.text_faint));
    let unsupported = unsupported_key(l);
    let items = collect_indicator_items(
        l,
        has_fx,
        has_smart,
        has_timeline,
        is_ref_layer,
        !matte_info.target_ids.is_empty(),
        fx_galley.as_ref(),
        blend_galley.as_ref(),
    );
    let (rects, name_right) = layout(row, name_left, &items);
    let mut clicked = false;
    let cy = row.center().y;
    for &(kind, r) in &rects {
        match kind {
            Indicator::Unsupported => {
                icons::paint(ui, Rect::from_center_size(r.center(), vec2(ICON_W, ICON_W)), "triangle-alert", 12.0, t.warning);
                let key = unsupported.unwrap_or_default();
                let tip = crate::i18n::fmt(tl!("Not rendered: this adjustment ({key}) is kept as imported."), &[("key", key)]);
                ui.interact(r, ui.scope_id().with(("row-unsupported", l.id.0)), Sense::hover()).on_hover_text(tip);
            }
            Indicator::Lock => icons::paint(ui, Rect::from_center_size(r.center(), vec2(ICON_W, ICON_W)), "lock", 12.0, t.text_faint),
            Indicator::Link => icons::paint(ui, Rect::from_center_size(r.center(), vec2(ICON_W, ICON_W)), "link-2", 12.0, t.text_faint),
            Indicator::IgnoreCamera => {
                icons::paint(ui, Rect::from_center_size(r.center(), vec2(ICON_W, ICON_W)), "monitor", 12.0, t.accent);
                ui.interact(r, ui.scope_id().with(("row-ignore-camera", l.id.0)), Sense::hover())
                    .on_hover_text(tl!("Pinned to Screen (Ignore Camera)"));
            }
            Indicator::RefLayer => {
                icons::paint(ui, Rect::from_center_size(r.center(), vec2(ICON_W, ICON_W)), "pin", 12.0, t.accent_text);
                ui.interact(r, ui.scope_id().with(("row-ref-layer", l.id.0)), Sense::hover())
                    .on_hover_text(tl!("Reference Layer for Smart Fill"));
            }
            Indicator::TrackMatte => clicked |= paint_track_matte_indicator(ui, &t, r, l, matte_info, actions),
            Indicator::MatteSource => clicked |= paint_matte_source_indicator(ui, &t, r, l, matte_info, actions),
            Indicator::AnimFx => clicked |= paint_anim_fx_indicator(ui, &t, r, l, actions),
            Indicator::LayerMotion => clicked |= paint_layer_motion_indicator(ui, &t, r, l, actions),
            Indicator::AnimBadge => clicked |= paint_anim_badge_indicator(ui, painter, &t, r, l, actions),
            Indicator::Fx => {
                if let Some(g) = fx_galley.clone() {
                    painter.galley(pos2(r.left(), cy - g.size().y / 2.0), g, t.text_dim);
                }
            }
            Indicator::Blend => {
                if let Some(g) = blend_galley.clone() {
                    painter.galley(pos2(r.left(), cy - g.size().y / 2.0), g, t.text_faint);
                }
            }
            Indicator::SmartFilters => {
                let enabled = matches!(&l.content, photocraft_doc::LayerContent::Smart(sm) if sm.filters_enabled);
                crate::smart_ui::paint_badge(painter, r.center(), if enabled { t.icon } else { t.text_faint });
                ui.interact(r, ui.scope_id().with(("smart-filters-badge", l.id.0)), Sense::hover()).on_hover_text(tl!("Smart Filters"));
            }
            Indicator::FxTriangle => clicked |= paint_fx_triangle_indicator(ui, painter, &t, r, l, fx_open, has_smart, actions),
        }
    }
    (name_right, rects, clicked)
}

/// A small disclosure triangle: pointing down when open, right when closed.
pub fn paint_triangle(painter: &Painter, c: Pos2, open: bool, color: egui::Color32) {
    let s = 3.0;
    let pts = if open {
        vec![pos2(c.x - s, c.y - s * 0.6), pos2(c.x + s, c.y - s * 0.6), pos2(c.x, c.y + s * 0.6)]
    } else {
        vec![pos2(c.x - s * 0.6, c.y - s), pos2(c.x + s * 0.6, c.y), pos2(c.x - s * 0.6, c.y + s)]
    };
    painter.add(Shape::convex_polygon(pts, color, Stroke::NONE));
}

/// Paint `text` left-aligned at `x`, vertically centred on `cy`, cut to end before `right`.
/// Returns the painted rect.
pub fn label(painter: &Painter, x: f32, cy: f32, right: f32, text: &str, font: FontId, color: egui::Color32) -> Option<Rect> {
    let g = truncated(painter, text, font, color, false, right - x)?;
    let r = Align2::LEFT_CENTER.anchor_size(pos2(x, cy), g.size());
    painter.galley(r.min, g, color);
    Some(r)
}

/// Photoshop-style Layers flyout commands. The dock owns tab-group controls, not this menu.
pub fn panel_menu(app: &mut crate::PhotocraftApp, ui: &mut egui::Ui) {
    use crate::layers_panel_ui::run_menu_command;
    use crate::state::LayersPanelDialog;

    let has_doc = app.session.active().is_some();
    if ui.add_enabled(has_doc, egui::Button::new(tl!("New Layer…"))).clicked() {
        app.ui.layers_panel_dialog = Some(LayersPanelDialog::NewLayer(String::new()));
        ui.close();
    }
    // New Group… and New Group from Layers… open the New Group dialog, like their Layer › New twins.
    for (label, id) in [(tl!("New Group…"), crate::new_group_ui::NEW_GROUP), (tl!("New Group from Layers…"), crate::new_group_ui::FROM_LAYERS)] {
        if ui.add_enabled(crate::menus::is_enabled(app, id), egui::Button::new(label)).clicked() {
            let ctx = ui.ctx().clone();
            if let Err(e) = crate::menus::invoke(app, &ctx, id, json!({})) {
                app.ui.status = e;
                app.ui.status_error = true;
            }
            ui.close();
        }
    }
    ui.separator();
    run_menu_command(app, ui, tl!("Flatten Image"), "layer.flattenImage", Some(json!({})));
    ui.separator();
    let mut lock_layers = egui::Button::new(tl!("Lock Layers…"));
    if let Some(key) = crate::shortcuts::shortcut_label(app, "layer.lockLayers") {
        lock_layers = lock_layers.shortcut_text(key);
    }
    if ui.add_enabled(app.session.is_enabled("layer.lockLayers"), lock_layers).clicked() {
        app.ui.layers_panel_dialog = Some(LayersPanelDialog::LockLayers { transparency: false, pixels: false, position: false, artboard: false, all: true });
        ui.close();
    }
    run_menu_command(app, ui, tl!("Rename Layer…"), "layer.renameLayer", Some(json!({})));
    let any_hidden = app.session.active().is_some_and(|st| st.selected_layers().iter().any(|id| st.doc.layer(*id).is_some_and(|l| !l.visible)));
    if any_hidden {
        run_menu_command(app, ui, tl!("Show Layers"), "layer.showLayers", Some(json!({})));
    } else {
        run_menu_command(app, ui, tl!("Hide Layers"), "layer.hideLayers", Some(json!({})));
    }
    ui.separator();
    run_menu_command(app, ui, tl!("New Artboard…"), "layer.new.artboard", Some(json!({})));
    ui.separator();
    ui.menu_button(tl!("Filter Options"), |ui| {
        let mut show = app.ui.layers_panel_options.show_filters;
        if ui.checkbox(&mut show, tl!("Show")).changed() {
            app.ui.layers_panel_options.show_filters = show;
            crate::layers_panel_ui::persist_options(app);
            ui.close();
        }
    });
    // Animation Options control Photoshop's frame-unification buttons. PhotoCraft's Layers
    // panel does not expose those buttons; do not offer nonfunctional toggles.
    ui.add_enabled_ui(false, |ui| {
        ui.menu_button(tl!("Animation Options"), |_ui| {});
    });
    if ui.button(tl!("Panel Options…")).clicked() {
        let mut options = app.ui.layers_panel_options.clone();
        options.thumbnail_contents = crate::layers_panel_ui::thumbnail_contents(app);
        app.ui.layers_panel_dialog = Some(LayersPanelDialog::PanelOptions(options));
        ui.close();
    }
    ui.separator();
    // Preserve PhotoCraft's existing group disclosure action when expanding the flyout.
    let can_collapse = app.session.is_enabled("layer.setExpanded");
    if ui.add_enabled(can_collapse, egui::Button::new(tl!("Collapse All Groups"))).clicked() {
        if let Err(e) = app.run("layer.setExpanded", json!({"all": true, "expanded": false})) {
            app.ui.status = e;
            app.ui.status_error = true;
        }
        ui.close();
    }
    ui.separator();
    // Photoshop's Clip Thumbnails to Layer Bounds: frame each layer's pixels, not the canvas (#4281).
    let mut clip = app.session.prefs().interface.clip_thumbnails_to_layer_bounds;
    if crate::widgets::checkbox(ui, &mut clip, tl!("Clip Thumbnails to Layer Bounds")).changed() {
        if let Err(e) = app.run("prefs.set", json!({"path": "interface.clipThumbnailsToLayerBounds", "value": clip})) {
            app.ui.status = e;
            app.ui.status_error = true;
        }
        ui.close();
    }
}

fn rects_id() -> egui::Id {
    egui::Id::unique("layer-row-rects")
}

/// Start a frame's record (the Layers panel calls it before drawing its rows).
pub fn begin(ctx: &egui::Context) {
    ctx.data_mut(|d| d.insert_temp(rects_id(), Vec::<RowRects>::new()));
}

pub fn record(ctx: &egui::Context, r: RowRects) {
    ctx.data_mut(|d| d.get_temp_mut_or_default::<Vec<RowRects>>(rects_id()).push(r));
}

/// The rows the Layers panel drew last frame.
pub fn recorded(ctx: &egui::Context) -> Vec<RowRects> {
    ctx.data(|d| d.get_temp::<Vec<RowRects>>(rects_id())).unwrap_or_default()
}

// ------------------------------------------------------------------ in-place rename (#314)

/// The Layers panel's in-place rename. One at a time, like Photoshop: Enter, Tab or a click
/// anywhere else commits it, Esc cancels it, and starting another rename commits this one.
#[derive(Clone, Debug, PartialEq)]
pub struct Rename {
    pub layer: u64,
    /// The name when the rename started (unchanged text renames nothing).
    pub original: String,
    pub text: String,
    /// Focus was given to the field (only once: asking every frame kept it from ever losing focus).
    pub focused: bool,
    /// The pass its field was last drawn in.
    pub pass: u64,
}

impl Rename {
    /// The command that applies it, if it changes the name.
    pub fn commit_action(&self) -> Option<(String, Value)> {
        let name = self.text.trim();
        (!name.is_empty() && name != self.original).then(|| ("layer.setProps".to_string(), json!({"layer": self.layer, "name": name})))
    }
}

fn rename_id() -> egui::Id {
    egui::Id::unique("layer-rename")
}

/// The rename in progress, if any.
pub fn rename(ctx: &egui::Context) -> Option<Rename> {
    ctx.data(|d| d.get_temp::<Rename>(rename_id()))
}

/// The layer being renamed, if any.
pub fn renaming(ctx: &egui::Context) -> Option<u64> {
    rename(ctx).map(|r| r.layer)
}

/// Is a rename field on screen (drawn this pass or the last)? It owns the keyboard meanwhile.
pub fn rename_active(ctx: &egui::Context) -> bool {
    rename(ctx).is_some_and(|r| r.pass + 1 >= ctx.cumulative_pass_nr())
}

fn store(ctx: &egui::Context, r: Option<Rename>) {
    ctx.data_mut(|d| match r {
        Some(r) => {
            d.insert_temp(rename_id(), r);
        }
        None => {
            d.remove::<Rename>(rename_id());
        }
    });
}

/// Start renaming `layer` (now called `name`). A rename open on another layer is committed: its
/// command is returned for the caller to run.
pub fn start_rename(ctx: &egui::Context, layer: u64, name: &str) -> Option<(String, Value)> {
    let previous = rename(ctx);
    if previous.as_ref().is_some_and(|r| r.layer == layer) {
        return None;
    }
    store(ctx, Some(Rename { layer, original: name.to_string(), text: name.to_string(), focused: false, pass: ctx.cumulative_pass_nr() }));
    previous.and_then(|r| r.commit_action())
}

/// End the rename in progress: commit it (its command is returned) or cancel it.
pub fn end_rename(ctx: &egui::Context, commit: bool) -> Option<(String, Value)> {
    let r = rename(ctx)?;
    store(ctx, None);
    if commit { r.commit_action() } else { None }
}

/// Where Tab or ⇧Tab sends a rename: the layer it left and whether the next one is above.
fn next_rename_id() -> egui::Id {
    egui::Id::unique("layer-rename-next")
}

/// The rename that Tab (`up` false) or ⇧Tab (`up` true) just left on `layer`, for the Layers panel
/// to continue on the layer below or above, as Photoshop does. Taken once.
pub fn take_next_rename(ctx: &egui::Context) -> Option<(u64, bool)> {
    ctx.data_mut(|d| d.remove_temp::<(u64, bool)>(next_rename_id()))
}

/// Draw the rename field of `layer` in `rect` when it is the one being renamed, and handle its
/// keys and focus. Returns the rename command when it was committed this frame. Tab and ⇧Tab
/// commit too and ask for the next rename ([`take_next_rename`]).
pub fn rename_field(ui: &mut egui::Ui, layer: u64, rect: Rect) -> Option<(String, Value)> {
    let ctx = ui.ctx().clone();
    let mut r = rename(&ctx).filter(|r| r.layer == layer)?;
    let id = egui::Id::unique(("layer-rename-field", layer));
    let te = ui.put(rect, egui::TextEdit::singleline(&mut r.text).id(id).font(FontId::proportional(12.5))).accessible_name(tl!("Name"));
    r.pass = ctx.cumulative_pass_nr();
    if !r.focused {
        te.request_focus();
        // Photoshop selects the whole name, so typing replaces it.
        if let Some(mut state) = egui::TextEdit::load_state(&ctx, id) {
            let all = egui::text::CCursorRange::two(egui::text::CCursor::new(0), egui::text::CCursor::new(r.text.chars().count()));
            state.cursor.set_char_range(Some(all));
            state.store(&ctx, id);
        }
        r.focused = true;
        store(&ctx, Some(r));
        return None;
    }
    let (enter, tab, esc) = ctx.input(|i| (i.key_pressed(egui::Key::Enter), i.key_pressed(egui::Key::Tab), i.key_pressed(egui::Key::Escape)));
    if tab {
        let up = ctx.input(|i| i.modifiers.shift);
        ctx.data_mut(|d| d.insert_temp(next_rename_id(), (layer, up)));
    }
    if esc {
        store(&ctx, None);
        None
    } else if enter || tab || te.lost_focus() || !te.has_focus() {
        store(&ctx, None);
        r.commit_action()
    } else {
        store(&ctx, Some(r));
        None
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod rename_tests;

#[cfg(test)]
mod edit_tests;

#[cfg(test)]
mod anim_fx_tests {
    use super::*;

    #[test]
    fn anim_fx_layer_indicator_only_shown_when_layer_has_effects() {
        let mut session = photocraft_engine::Session::new();
        session.execute("file.new", json!({ "width": 64, "height": 64 })).expect("new doc");
        let st = session.active().expect("active doc");
        let lid = st.active_layer.expect("active layer");
        let mut layer = st.doc.layer(lid).expect("layer").clone();

        let base_width = reserved_width_with_ref(&layer, false, false);
        assert!(!shows_anim_fx_badge(&layer), "default layer without anim_fx must not show badge");

        layer.anim_fx = Some(Box::new(photocraft_doc::LayerAnimFx::default()));
        assert!(!shows_anim_fx_badge(&layer), "default LayerAnimFx with no enabled effects must not show badge");
        assert!(
            (reserved_width_with_ref(&layer, false, false) - base_width).abs() < 1e-4,
            "reserved_width_with_ref must stay unchanged when no Anim FX effect is enabled"
        );

        let mut enabled_fx = photocraft_doc::LayerAnimFx::default();
        enabled_fx.wave.enabled = true;
        layer.anim_fx = Some(Box::new(enabled_fx));
        assert!(shows_anim_fx_badge(&layer), "layer with enabled Anim FX effect must show badge");
        assert!(
            (reserved_width_with_ref(&layer, false, false) - (base_width + ICON_W + GAP)).abs() < 1e-4,
            "reserved_width_with_ref must account for AnimFx icon width + gap when shown"
        );
    }

    #[test]
    fn layer_motion_indicator_only_shown_when_layer_has_keys() {
        let mut session = photocraft_engine::Session::new();
        session.execute("file.new", json!({ "width": 64, "height": 64 })).expect("new doc");
        let st = session.active().expect("active doc");
        let lid = st.active_layer.expect("active layer");
        let mut layer = st.doc.layer(lid).expect("layer").clone();

        let base_width = reserved_width_with_ref(&layer, false, false);
        assert!(!shows_layer_motion_badge(&layer), "default layer without anim_motion must not show badge");

        layer.anim_motion = Some(Box::new(photocraft_doc::LayerMotion::default()));
        assert!(!shows_layer_motion_badge(&layer), "default LayerMotion with no keys must not show badge");
        assert!(
            (reserved_width_with_ref(&layer, false, false) - base_width).abs() < 1e-4,
            "reserved_width_with_ref must stay unchanged when layer has no motion keys"
        );

        let mut keyed = photocraft_doc::LayerMotion::default();
        keyed.set_key(
            photocraft_doc::AnimChannelId::PosX,
            photocraft_doc::ScalarKey {
                frame: 0,
                value: 25.0,
                interp: photocraft_doc::camera::CameraInterp::Linear,
                breakdown: false,
            },
        );
        layer.anim_motion = Some(Box::new(keyed));
        assert!(shows_layer_motion_badge(&layer), "layer with motion keys must show badge");
        assert!(
            (reserved_width_with_ref(&layer, false, false) - (base_width + ICON_W + GAP)).abs() < 1e-4,
            "reserved_width_with_ref must account for LayerMotion icon width + gap when shown"
        );
    }

    #[test]
    fn track_matte_badges_fit_220px_without_overlap() {
        let mut session = photocraft_engine::Session::new();
        session.execute("file.new", json!({ "width": 64, "height": 64 })).expect("new doc");
        let st = session.active().expect("active doc");
        let lid = st.active_layer.expect("active layer");
        let mut layer = st.doc.layer(lid).expect("layer").clone();
        let src_id = photocraft_doc::LayerId::fresh();

        let base_w = reserved_width_with_matte(&layer, false, false, false);
        layer.track_matte = Some(photocraft_doc::TrackMatte::new(photocraft_doc::TrackMatteMode::Alpha, src_id));
        assert!(shows_track_matte_badge(&layer));
        assert!(
            (reserved_width_with_matte(&layer, false, false, false) - (base_w + ICON_W + GAP)).abs() < 1e-4,
            "TrackMatte indicator must reserve ICON_W + GAP"
        );
        assert!(
            (reserved_width_with_matte(&layer, false, false, true) - (base_w + 2.0 * (ICON_W + GAP))).abs() < 1e-4,
            "TrackMatte + MatteSource indicators must reserve 2 * (ICON_W + GAP)"
        );

        // Layout at 220px row width with name starting at x=76 (eye + thumb) and both 14px badges.
        let row = Rect::from_min_size(pos2(0.0, 0.0), vec2(220.0, 32.0));
        let name_left = 76.0;
        let items = [(Indicator::TrackMatte, ICON_W), (Indicator::MatteSource, ICON_W)];
        let (rects, name_right) = layout(row, name_left, &items);
        assert_eq!(rects.len(), 2);
        assert_eq!(rects[0].0, Indicator::TrackMatte);
        assert_eq!(rects[1].0, Indicator::MatteSource);
        assert!((rects[0].1.width() - ICON_W).abs() < 1e-4);
        assert!((rects[1].1.width() - ICON_W).abs() < 1e-4);
        // No overlap between indicators, and name stays strictly to the left of both with room >= MIN_NAME_W.
        assert!(rects[1].1.right() <= rects[0].1.left(), "MatteSource must not overlap TrackMatte");
        assert!(name_right <= rects[1].1.left(), "layer name right limit must stay left of badges");
        assert!(name_right - name_left >= MIN_NAME_W, "220px row must retain at least MIN_NAME_W ({MIN_NAME_W}px) for layer name");
    }
}
