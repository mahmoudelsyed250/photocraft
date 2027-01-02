//! Hybrid multi-layer timeline helpers: compact single-row stack badges (`3L`/`20L`), Frame
//! Cross-Section Popover, hierarchical Layer Folders (`F.1`), optional pinned 2D Camera row (`F.2`),
//! and On-Demand Multi-Track Stack View (`All` / `At Current Frame`) with 2D sticky headers and
//! 2D virtualization.

use std::collections::BTreeSet;

use egui::{Rect, RichText, Sense, Stroke, StrokeKind, pos2, vec2};
use photocraft_doc::{CelId, CelKind, Document, Layer, LayerContent, LayerId, MAX_GROUP_DEPTH, Timeline, VideoData};
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::panels::timeline_audio::{
    AUDIO_DROP_ZONE_H, AUDIO_ROW_H, AudioClipDrag, AudioMenuResult, AudioUiState, audio_scroll_frames,
    audio_track_live_height_preview, effective_audio_track_height, paint_audio_drag_overlay,
    paint_audio_stack_header, paint_audio_track_row, paint_new_track_drop_zone,
};
use crate::panels::timeline_camera::{
    CAMERA_ROW_H, CUTS_ROW_H, CameraMenuResult, CameraUiState, paint_camera_cuts_stack_header, paint_camera_cuts_track_row,
    paint_camera_stack_header, paint_camera_track_row,
};
use crate::panels::timeline_motion_row::{
    MOTION_ROW_H, MotionRowUiState, MotionTrackRowParams, paint_and_interact_motion_row, paint_motion_key_micro_dots,
    paint_motion_stack_left_header,
};
use crate::panels::timeline_ruler;
use crate::theme::Tokens;
use crate::timeline_ui::{
    CELL_H, ScrubDragState, SelectionAnchor, StackColumnState, StackLayerDrag, StripActions, StripDrag, TimelineFilterTab, TimelineSelection,
    TimelineViewMode, clamp_pitch, consume_ctrl_wheel_zoom, direct_cel_run_tail, empty_slot_fill, expand_draw_bounds, is_contiguous, is_drawn_cel, kind_fill,
    live_loop_echo_tooltip, live_loop_summary, paint_coalesced_cel_blocks, paint_fx_override_badge, paint_hidden_frame_badge,
    paint_loop_echo_cell, paint_move_ghosts, paint_selection_runs, playhead_color, selection_multi_layer_range, selection_targets_value,
    shift_selection_frames, show_cell_context_menu, show_live_loop_submenu, start_cell_drag, update_cell_drag,
};

const RULER_H: f32 = 18.0;
const ROW_H: f32 = 26.0;
const HEADER_W_FULL: f32 = 136.0;
const HEADER_W_AUDIO: f32 = 172.0;
const HEADER_W_MINI: f32 = 28.0;
const PLAYHEAD_HIT_PX: f32 = 4.0;

fn is_near_stack_playhead(pos: egui::Pos2, grid_origin_x: f32, p: f32, cur: usize) -> bool {
    let ph_x = grid_origin_x + (cur as f32 + 0.5) * p;
    (pos.x - ph_x).abs() <= PLAYHEAD_HIT_PX
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DrawnLayerInfo {
    pub id: LayerId,
    pub name: String,
    pub visible: bool,
    pub kind: CelKind,
    pub cel_id: CelId,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StackRowInfo {
    pub id: LayerId,
    pub name: String,
    pub visible: bool,
    pub is_video: bool,
    pub is_precomp: bool,
    pub is_group: bool,
    pub has_anim_fx: bool,
    pub has_motion_keys: bool,
    pub has_puppet_keys: bool,
    pub motion_enabled: bool,
    pub depth: usize,
    pub collapsed: bool,
    pub descendant_video_ids: Vec<LayerId>,
}

impl StackRowInfo {
    /// True for non-video, non-Pre-Comp, non-group layers carrying Motion, Puppet, or Anim FX.
    pub(crate) fn is_keyframed_row(&self) -> bool {
        !self.is_video && !self.is_precomp && !self.is_group && (self.has_motion_keys || self.has_puppet_keys || self.has_anim_fx)
    }

    /// True when this row supports frame-cell range selection and multi-frame timeline commands.
    pub(crate) fn is_selectable_frame_row(&self) -> bool {
        self.is_video || self.is_keyframed_row()
    }
}

/// Distinguishes a standard 26px layer row from its optional expanded 20px Motion Keys sub-row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StackVisualRowKind {
    Layer(usize),
    MotionSubRow(usize),
}

/// One variable-height visual row entry in Multi-Track Stack View.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct StackVisualRow {
    pub kind: StackVisualRowKind,
    pub y_top: f32,
    pub height: f32,
}

/// Builds the ordered variable-height visual rows (26px layers + 20px expanded motion sub-rows)
/// and returns `(visual_rows, total_height)`.
pub(crate) fn build_stack_visual_rows(
    rows: &[StackRowInfo],
    expanded_motion_layers: &BTreeSet<u64>,
) -> (Vec<StackVisualRow>, f32) {
    let mut out = Vec::with_capacity(rows.len());
    let mut y = 0.0f32;
    for (idx, row) in rows.iter().enumerate() {
        out.push(StackVisualRow {
            kind: StackVisualRowKind::Layer(idx),
            y_top: y,
            height: ROW_H,
        });
        y += ROW_H;
        if row.has_motion_keys && expanded_motion_layers.contains(&row.id.0) {
            out.push(StackVisualRow {
                kind: StackVisualRowKind::MotionSubRow(idx),
                y_top: y,
                height: MOTION_ROW_H,
            });
            y += MOTION_ROW_H;
        }
    }
    (out, y)
}

/// Returns the inclusive `(first, last)` indices of visual rows intersecting `[vis_top, vis_bottom)`
/// in `O(log N)` via `partition_point`.
pub(crate) fn visible_visual_row_range(
    vrows: &[StackVisualRow],
    vis_top: f32,
    vis_bottom: f32,
) -> Option<(usize, usize)> {
    if vrows.is_empty() || !vis_top.is_finite() || !vis_bottom.is_finite() || vis_bottom <= vis_top {
        return None;
    }
    let first = vrows.partition_point(|vr| vr.y_top + vr.height <= vis_top);
    if first >= vrows.len() {
        return None;
    }
    let after_last = vrows.partition_point(|vr| vr.y_top < vis_bottom);
    if after_last <= first {
        return None;
    }
    Some((first, after_last - 1))
}

/// Returns the visual row index containing `rel_y` (relative to the top of the layers stack).
pub(crate) fn visual_row_at_y(vrows: &[StackVisualRow], rel_y: f32) -> Option<usize> {
    if vrows.is_empty() || !rel_y.is_finite() || rel_y < 0.0 {
        return None;
    }
    let idx = vrows.partition_point(|vr| vr.y_top + vr.height <= rel_y);
    vrows.get(idx).and_then(|vr| (rel_y >= vr.y_top && rel_y < vr.y_top + vr.height).then_some(idx))
}

fn layer_idx_at_clamped_y(vrows: &[StackVisualRow], rel_y: f32) -> Option<usize> {
    if vrows.is_empty() {
        return None;
    }
    let vr_idx = if !rel_y.is_finite() || rel_y < 0.0 {
        0
    } else {
        visual_row_at_y(vrows, rel_y).unwrap_or(vrows.len() - 1)
    };
    vrows.get(vr_idx).map(|vr| match vr.kind {
        StackVisualRowKind::Layer(idx) | StackVisualRowKind::MotionSubRow(idx) => idx,
    })
}

/// Lists layers (top-to-bottom matching Layers panel) that hold a non-empty cel at `frame`.
pub(crate) fn drawn_layers_at_frame(doc: &Document, frame: usize) -> Vec<DrawnLayerInfo> {
    let mut out = Vec::new();
    for (_, _, layer) in doc.walk().into_iter().rev() {
        let Some(video) = &layer.video else { continue };
        let Some(cid) = video.effective_cel_at(frame).filter(|c| !c.is_empty()) else { continue };
        let kind = video.cel(cid).map_or(CelKind::Key, |c| c.kind);
        out.push(DrawnLayerInfo {
            id: layer.id,
            name: layer.name.clone(),
            visible: layer.visible,
            kind,
            cel_id: cid,
        });
    }
    out
}

/// Collects all descendant animation layer IDs inside `group_id` (bounded by `MAX_GROUP_DEPTH`).
pub(crate) fn group_descendant_video_ids(doc: &Document, group_id: LayerId) -> Vec<LayerId> {
    let mut out = Vec::new();
    let Some(root) = doc.layer(group_id) else { return out };
    let LayerContent::Group(g) = &root.content else { return out };
    let mut stack: Vec<(&Layer, usize)> = g.children.iter().rev().map(|c| (c, 0usize)).collect();
    while let Some((layer, depth)) = stack.pop() {
        if layer.video.is_some() {
            out.push(layer.id);
        }
        if depth < MAX_GROUP_DEPTH
            && let LayerContent::Group(child_group) = &layer.content
        {
            for child in child_group.children.iter().rev() {
                stack.push((child, depth + 1));
            }
        }
    }
    out
}

/// Counts how many video layers in `video_ids` hold a non-empty cel at `frame`.
pub(crate) fn group_drawn_count_at(doc: &Document, video_ids: &[LayerId], frame: usize) -> usize {
    let mut count = 0usize;
    for &vid in video_ids {
        if doc
            .layer(vid)
            .and_then(|l| l.video.as_ref())
            .and_then(|v| v.effective_cel_at(frame))
            .is_some_and(|c| !c.is_empty())
        {
            count += 1;
        }
    }
    count
}

fn layer_drawn_at(doc: &Document, id: LayerId, frame: usize) -> bool {
    doc.layer(id)
        .and_then(|l| l.video.as_ref())
        .and_then(|v| v.effective_cel_at(frame))
        .is_some_and(|c| !c.is_empty())
}

fn group_has_visible_precomp(
    doc: &Document,
    group_id: LayerId,
    active_layer: Option<LayerId>,
    cur_frame: usize,
    fps: f32,
    mode: TimelineViewMode,
) -> bool {
    let Some(root) = doc.layer(group_id) else { return false };
    let LayerContent::Group(g) = &root.content else { return false };
    let mut stack: Vec<(&Layer, usize)> = g.children.iter().map(|c| (c, 0usize)).collect();
    while let Some((layer, depth)) = stack.pop() {
        match &layer.content {
            LayerContent::Smart(sm) if sm.precomp.is_some() => {
                if let Some(pc) = sm.precomp {
                    let visible = match mode {
                        TimelineViewMode::SingleRow | TimelineViewMode::StackAll => true,
                        TimelineViewMode::StackAtFrame => pc.resolve_child_frame(cur_frame, fps).is_some() || active_layer == Some(layer.id),
                    };
                    if visible {
                        return true;
                    }
                }
            }
            LayerContent::Group(child_group) if depth < MAX_GROUP_DEPTH => {
                for child in &child_group.children {
                    stack.push((child, depth + 1));
                }
            }
            _ => {}
        }
    }
    false
}

fn group_has_keyframed_descendant(doc: &Document, group_id: LayerId) -> bool {
    let Some(root) = doc.layer(group_id) else { return false };
    let LayerContent::Group(g) = &root.content else { return false };
    let mut stack: Vec<(&Layer, usize)> = g.children.iter().map(|c| (c, 0usize)).collect();
    while let Some((layer, depth)) = stack.pop() {
        if crate::panels::timeline_ui::layer_is_keyframed_non_video(layer) {
            return true;
        }
        if depth < MAX_GROUP_DEPTH
            && let LayerContent::Group(child_group) = &layer.content
        {
            for child in &child_group.children {
                stack.push((child, depth + 1));
            }
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn collect_tree_rows(
    doc: &Document,
    layers: &[Layer],
    depth: usize,
    active_layer: Option<LayerId>,
    cur_frame: usize,
    mode: TimelineViewMode,
    include_static: bool,
    collapsed_groups: &BTreeSet<u64>,
    out: &mut Vec<StackRowInfo>,
) {
    if depth > MAX_GROUP_DEPTH {
        return;
    }
    let fps = doc.timeline.as_ref().map_or(24.0, |t| t.fps);
    for layer in layers.iter().rev() {
        if let LayerContent::Group(g) = &layer.content {
            let desc_videos = group_descendant_video_ids(doc, layer.id);
            let has_precomp = group_has_visible_precomp(doc, layer.id, active_layer, cur_frame, fps, mode);
            let has_keyed_desc = group_has_keyframed_descendant(doc, layer.id);
            let keep = match mode {
                TimelineViewMode::SingleRow | TimelineViewMode::StackAll => {
                    !desc_videos.is_empty() || has_precomp || has_keyed_desc || include_static || active_layer == Some(layer.id)
                }
                TimelineViewMode::StackAtFrame => {
                    active_layer == Some(layer.id)
                        || has_precomp
                        || has_keyed_desc
                        || desc_videos.iter().any(|&vid| active_layer == Some(vid) || layer_drawn_at(doc, vid, cur_frame))
                }
            };
            if !keep {
                continue;
            }
            let collapsed = collapsed_groups.contains(&layer.id.0);
            let has_motion_keys = layer.anim_motion.as_deref().is_some_and(photocraft_doc::motion::LayerMotion::has_any_keys);
            let has_puppet_keys = layer.anim_puppet.as_deref().is_some_and(photocraft_doc::LayerPuppet::has_any_keys);
            let motion_enabled = layer.anim_motion.as_deref().is_some_and(|m| m.enabled);
            out.push(StackRowInfo {
                id: layer.id,
                name: layer.name.clone(),
                visible: layer.visible,
                is_video: false,
                is_precomp: false,
                is_group: true,
                has_anim_fx: layer.anim_fx.is_some(),
                has_motion_keys,
                has_puppet_keys,
                motion_enabled,
                depth,
                collapsed,
                descendant_video_ids: desc_videos,
            });
            if !collapsed {
                collect_tree_rows(doc, &g.children, depth + 1, active_layer, cur_frame, mode, include_static, collapsed_groups, out);
            }
            continue;
        }

        let has_motion_keys = layer.anim_motion.as_deref().is_some_and(photocraft_doc::motion::LayerMotion::has_any_keys);
        let has_puppet_keys = layer.anim_puppet.as_deref().is_some_and(photocraft_doc::LayerPuppet::has_any_keys);
        let motion_enabled = layer.anim_motion.as_deref().is_some_and(|m| m.enabled);
        if let LayerContent::Smart(sm) = &layer.content
            && let Some(pc) = sm.precomp
        {
            let keep = match mode {
                TimelineViewMode::SingleRow | TimelineViewMode::StackAll => true,
                TimelineViewMode::StackAtFrame => pc.resolve_child_frame(cur_frame, fps).is_some() || active_layer == Some(layer.id),
            };
            if keep {
                out.push(StackRowInfo {
                    id: layer.id,
                    name: layer.name.clone(),
                    visible: layer.visible,
                    is_video: false,
                    is_precomp: true,
                    is_group: false,
                    has_anim_fx: layer.anim_fx.is_some(),
                    has_motion_keys,
                    has_puppet_keys,
                    motion_enabled,
                    depth,
                    collapsed: false,
                    descendant_video_ids: Vec::new(),
                });
            }
            continue;
        }
        let Some(video) = &layer.video else {
            let is_keyed = has_motion_keys || has_puppet_keys || layer.anim_fx.is_some();
            if is_keyed || include_static || active_layer == Some(layer.id) {
                out.push(StackRowInfo {
                    id: layer.id,
                    name: layer.name.clone(),
                    visible: layer.visible,
                    is_video: false,
                    is_precomp: false,
                    is_group: false,
                    has_anim_fx: layer.anim_fx.is_some(),
                    has_motion_keys,
                    has_puppet_keys,
                    motion_enabled,
                    depth,
                    collapsed: false,
                    descendant_video_ids: Vec::new(),
                });
            }
            continue;
        };
        let keep = match mode {
            TimelineViewMode::SingleRow | TimelineViewMode::StackAll => true,
            TimelineViewMode::StackAtFrame => video.effective_cel_at(cur_frame).is_some_and(|c| !c.is_empty()) || active_layer == Some(layer.id),
        };
        if keep {
            out.push(StackRowInfo {
                id: layer.id,
                name: layer.name.clone(),
                visible: layer.visible,
                is_video: true,
                is_precomp: false,
                is_group: false,
                has_anim_fx: layer.anim_fx.is_some(),
                has_motion_keys,
                has_puppet_keys,
                motion_enabled,
                depth,
                collapsed: false,
                descendant_video_ids: Vec::new(),
            });
        }
    }
}

/// Computes the hierarchical ordered rows visible in `StackAll` or `StackAtFrame` view modes.
pub(crate) fn stack_visible_layers(
    doc: &Document,
    active_layer: Option<LayerId>,
    cur_frame: usize,
    mode: TimelineViewMode,
    include_static: bool,
    collapsed_groups: &BTreeSet<u64>,
) -> Vec<StackRowInfo> {
    let mut out = Vec::new();
    collect_tree_rows(doc, &doc.layers, 0, active_layer, cur_frame, mode, include_static, collapsed_groups, &mut out);
    out
}

/// Formats a compact hover summary of layers drawn on `frame`.
pub(crate) fn stack_tooltip_summary(doc: &Document, frame: usize) -> Option<String> {
    let drawn = drawn_layers_at_frame(doc, frame);
    if drawn.len() < 2 {
        return None;
    }
    let names: Vec<String> = drawn.iter().take(5).map(|d| d.name.clone()).collect();
    let extra = if drawn.len() > 5 { format!(" +{} more", drawn.len() - 5) } else { String::new() };
    Some(format!("{} layers: {}{}", drawn.len(), names.join(", "), extra))
}

/// Paints constant-size stack indicators (`2px` bottom bar + `3L`/`20L` pill) ONLY for visible
/// cells in Single-Row mode, and opens the Cross-Section Popover when clicked.
#[allow(clippy::too_many_arguments)]
pub(crate) fn paint_single_row_stack_badges(
    ui: &mut egui::Ui,
    t: &Tokens,
    doc: &Document,
    strip_rect: Rect,
    p: f32,
    first_vis: usize,
    last_vis: usize,
    out: &mut StripActions,
) {
    for at in first_vis..=last_vis {
        let drawn = drawn_layers_at_frame(doc, at);
        if drawn.len() < 2 {
            continue;
        }
        let cell_rect = Rect::from_min_size(pos2(strip_rect.left() + at as f32 * p, strip_rect.top()), vec2(p, CELL_H));
        let bar = Rect::from_min_max(pos2(cell_rect.left() + 2.0, cell_rect.bottom() - 3.5), pos2(cell_rect.right() - 2.0, cell_rect.bottom() - 1.5));
        ui.painter().rect_filled(bar, egui::CornerRadius::from(1.0), t.accent_text);

        let badge_text = format!("{}L", drawn.len());
        let badge_w = (badge_text.len() as f32 * 5.8 + 5.0).clamp(16.0, (p - 2.0).max(16.0));
        let badge_rect = Rect::from_min_size(pos2(cell_rect.right() - badge_w - 1.0, cell_rect.top() + 14.5), vec2(badge_w, 11.5));
        let resp = ui.interact(badge_rect, ui.make_persistent_id(("tl-stack-pill", at)), Sense::click());
        let fill = if resp.hovered() { t.accent_soft } else { t.card };
        ui.painter().rect_filled(badge_rect, egui::CornerRadius::from(2.0), fill);
        ui.painter().rect_stroke(badge_rect, egui::CornerRadius::from(2.0), Stroke::new(1.0, t.accent_border), StrokeKind::Inside);
        ui.painter().text(badge_rect.center(), egui::Align2::CENTER_CENTER, &badge_text, egui::FontId::monospace(8.5), t.accent_text);
        if let Some(summary) = stack_tooltip_summary(doc, at) {
            let resp = resp.on_hover_text(format!("{summary} (click to inspect & switch layer)"));
            resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, format!("Inspect frame {} stack", at + 1)));
            if resp.clicked() {
                out.stop = true;
                out.open_popover = Some(Some(at));
            }
        }
    }
}

/// Lightweight scrollable popover listing only layers drawn at `TimelineUi::popover_frame`.
pub(crate) fn cross_section_popover(app: &mut PhotocraftApp, ctx: &egui::Context) {
    if !app.ui.timeline.open || app.ui.timeline.view_mode != TimelineViewMode::SingleRow {
        return;
    }
    let Some(frame) = app.ui.timeline.popover_frame else { return };
    let Some((drawn, active_id, cur_frame)) = app.session.active().and_then(|st| {
        let t = st.doc.timeline.as_ref()?;
        let clamped = frame.min(t.duration.saturating_sub(1));
        Some((drawn_layers_at_frame(&st.doc, clamped), st.active_layer, clamped))
    }) else {
        app.ui.timeline.popover_frame = None;
        return;
    };

    let t = Tokens::get(ctx);
    let mut actions: Vec<(&'static str, Value)> = Vec::new();
    let mut close = false;
    let frame_chrome = egui::Frame::NONE
        .fill(t.card)
        .stroke(Stroke::new(1.0, t.accent_border))
        .corner_radius(egui::CornerRadius::same(t.radius_lg as u8))
        .shadow(egui::Shadow { offset: [0, 8], blur: 22, spread: 0, color: t.shadow })
        .inner_margin(egui::Margin::same(8));
    let default_anchor = app
        .ui
        .timeline
        .last_strip_rect
        .map_or_else(|| pos2(80.0, 220.0), |r| pos2(r.left() + 24.0, (r.top() - 180.0).max(24.0)));

    egui::Window::new(format!("Frame {} Layers", cur_frame + 1))
        .id(egui::Id::unique("timeline-cross-section"))
        .title_bar(false)
        .collapsible(false)
        .resizable(false)
        .frame(frame_chrome)
        .default_pos(default_anchor)
        .show(ctx, |ui| {
            ui.set_width(240.0);
            ui.horizontal(|ui| {
                ui.label(RichText::new(format!("Frame {} Layers ({})", cur_frame + 1, drawn.len())).strong().color(t.text));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if crate::icons::button(ui, "x", 18.0, false, tl!("Close Frame Layers")).clicked() {
                        close = true;
                    }
                });
            });
            ui.separator();
            if drawn.is_empty() {
                ui.weak(tl!("No drawn cels on this frame."));
            } else {
                egui::ScrollArea::vertical().id_salt("timeline-cross-section-scroll").max_height(210.0).show(ui, |ui| {
                    for item in &drawn {
                        cross_section_row(ui, &t, item, active_id == Some(item.id), cur_frame, &mut actions, &mut close);
                    }
                });
            }
        });

    if !actions.is_empty() {
        app.ui.timeline.playing = false;
        for (cmd, params) in actions {
            let _ = app.run(cmd, params);
        }
    }
    if close {
        app.ui.timeline.popover_frame = None;
    }
}

fn cross_section_row(
    ui: &mut egui::Ui,
    t: &Tokens,
    item: &DrawnLayerInfo,
    is_active: bool,
    cur_frame: usize,
    actions: &mut Vec<(&'static str, Value)>,
    close: &mut bool,
) {
    ui.horizontal(|ui| {
        let eye_icon = if item.visible { "eye" } else { "eye-off" };
        let eye_label = format!("Toggle visibility {}", item.name);
        if crate::icons::button(ui, eye_icon, 18.0, item.visible, &eye_label).clicked() {
            actions.push(("layer.setProps", json!({ "layer": item.id.0, "visible": !item.visible })));
        }
        let kind_tag = match item.kind {
            CelKind::Key => "K",
            CelKind::Breakdown => "B",
            CelKind::InBetween => "I",
        };
        let label = format!("{} [{kind_tag}]", item.name);
        let fill = if is_active { t.accent_soft } else { t.field };
        let stroke = if is_active { Stroke::new(1.0, t.accent) } else { Stroke::new(1.0, t.field_border) };
        let btn = egui::Button::new(RichText::new(label).color(if is_active { t.accent_text } else { t.text }))
            .fill(fill)
            .stroke(stroke)
            .min_size(vec2(ui.available_width().max(60.0), 20.0));
        if ui.add(btn).clicked() {
            actions.push(("timeline.setFrame", json!({ "frame": cur_frame })));
            actions.push(("layer.select", json!({ "layer": item.id.0 })));
            *close = true;
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn paint_group_summary_zoomed_out(
    painter: &egui::Painter,
    t: &Tokens,
    doc: &Document,
    row_rect: Rect,
    p: f32,
    video_ids: &[LayerId],
    collapsed: bool,
    is_active: bool,
    first_vis: usize,
    last_vis: usize,
) {
    let x0 = row_rect.left() + first_vis as f32 * p;
    let x1 = (row_rect.left() + (last_vis + 1) as f32 * p).max(x0 + 1.0);
    let bg_rect = Rect::from_min_max(pos2(x0, row_rect.top() + 2.5), pos2(x1, row_rect.bottom() - 2.5));
    painter.rect_filled(bg_rect, egui::CornerRadius::from(2.0), t.chrome);
    if video_ids.is_empty() {
        return;
    }
    let fill = if collapsed || is_active { t.accent_soft } else { t.card };
    let step = (1.5 / p.max(1e-4)).floor().max(1.0) as usize;
    let mut pending: Option<(f32, f32)> = None;
    let mut f = first_vis;
    while f <= last_vis {
        if group_drawn_count_at(doc, video_ids, f) > 0 {
            let bx0 = row_rect.left() + f as f32 * p;
            let bx1 = (bx0 + (step as f32 * p).max(1.0)).min(x1);
            match pending {
                Some((px0, px1)) if bx0 - px1 < 1.0 => pending = Some((px0, px1.max(bx1))),
                Some((px0, px1)) => {
                    let r = Rect::from_min_max(pos2(px0, bg_rect.top()), pos2(px1.max(px0 + 1.0), bg_rect.bottom()));
                    painter.rect_filled(r, egui::CornerRadius::from(1.0), fill);
                    pending = Some((bx0, bx1));
                }
                None => pending = Some((bx0, bx1)),
            }
        }
        f = f.saturating_add(step);
    }
    if let Some((px0, px1)) = pending {
        let r = Rect::from_min_max(pos2(px0, bg_rect.top()), pos2(px1.max(px0 + 1.0), bg_rect.bottom()));
        painter.rect_filled(r, egui::CornerRadius::from(1.0), fill);
    }
}

/// Paints the virtualized summary exposure cells for a folder row over `first_vis..=last_vis`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn paint_group_summary_cells(
    painter: &egui::Painter,
    t: &Tokens,
    doc: &Document,
    row_rect: Rect,
    p: f32,
    video_ids: &[LayerId],
    collapsed: bool,
    is_active: bool,
    first_vis: usize,
    last_vis: usize,
    _cur: usize,
) {
    if p < 4.0 {
        paint_group_summary_zoomed_out(painter, t, doc, row_rect, p, video_ids, collapsed, is_active, first_vis, last_vis);
        return;
    }
    let row_h = row_rect.height();
    for f in first_vis..=last_vis {
        let count = group_drawn_count_at(doc, video_ids, f);
        let slot_rect = Rect::from_min_size(pos2(row_rect.left() + f as f32 * p, row_rect.top()), vec2(p, row_h)).shrink2(vec2(1.0, 2.5));
        if count == 0 {
            painter.rect_filled(slot_rect, egui::CornerRadius::from(2.0), t.chrome);
        } else {
            let fill = if collapsed || is_active { t.accent_soft } else { t.card };
            let stroke = if is_active { t.accent } else { t.accent_border };
            painter.rect_filled(slot_rect, egui::CornerRadius::from(t.radius_sm), fill);
            painter.rect_stroke(slot_rect, egui::CornerRadius::from(t.radius_sm), Stroke::new(1.0, stroke), StrokeKind::Inside);
            if p >= 16.0 && collapsed {
                painter.text(slot_rect.center(), egui::Align2::CENTER_CENTER, count.to_string(), egui::FontId::monospace(9.0), t.accent_text);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_stack_row_zoomed_out(
    painter: &egui::Painter,
    t: &Tokens,
    row: &StackRowInfo,
    row_rect: Rect,
    p: f32,
    fps: f32,
    v: &VideoData,
    first_vis: usize,
    last_vis: usize,
    draw_start: usize,
    draw_end: usize,
    is_active_row: bool,
    selection: &TimelineSelection,
) {
    let x0 = row_rect.left() + first_vis as f32 * p;
    let x1 = (row_rect.left() + (last_vis + 1) as f32 * p).max(x0 + 1.0);
    let bg_rect = Rect::from_min_max(pos2(x0, row_rect.top() + 2.0), pos2(x1, row_rect.bottom() - 2.0));
    painter.rect_filled(bg_rect, egui::CornerRadius::from(2.0), empty_slot_fill(t));
    painter.rect_stroke(bg_rect, egui::CornerRadius::from(2.0), Stroke::new(0.5, t.field_border), StrokeKind::Inside);
    timeline_ruler::paint_adaptive_grid(painter, t, bg_rect, row_rect.left(), p, fps, first_vis..=last_vis);
    paint_coalesced_cel_blocks(painter, t, row_rect.left(), bg_rect.top(), bg_rect.bottom(), p, v, draw_start, draw_end, is_active_row);
    if let Some(row_sel) = selection.layer_frames(row.id) {
        paint_selection_runs(painter, t, row_rect.left(), row_rect.top() + 1.5, row_rect.bottom() - 1.5, p, draw_start, draw_end, row_sel);
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_precomp_row_bar(
    painter: &egui::Painter,
    t: &Tokens,
    doc: &Document,
    row: &StackRowInfo,
    row_rect: Rect,
    p: f32,
    fps: f32,
    len: usize,
    first_vis: usize,
    last_vis: usize,
    is_active_row: bool,
    active_precomp_drag: Option<(LayerId, i32)>,
) {
    let Some(pc) = doc.layer(row.id).and_then(|l| match &l.content {
        LayerContent::Smart(sm) => sm.precomp,
        _ => None,
    }) else {
        return;
    };
    let eff_offset = match active_precomp_drag {
        Some((id, off)) if id == row.id => off,
        _ => pc.start_offset,
    };
    let preview_pc = photocraft_doc::PreCompTiming { start_offset: eff_offset, ..pc };
    let vis_x0 = row_rect.left() + first_vis as f32 * p;
    let vis_x1 = (row_rect.left() + (last_vis + 1) as f32 * p).max(vis_x0 + 1.0);
    let bg_rect = Rect::from_min_max(pos2(vis_x0, row_rect.top() + 2.0), pos2(vis_x1, row_rect.bottom() - 2.0));
    painter.rect_filled(bg_rect, egui::CornerRadius::from(2.0), empty_slot_fill(t));

    let len_i64 = len as i64;
    let (body_start, body_end, tail_range) = match preview_pc.mode {
        photocraft_doc::PreCompTimeMode::HoldFrame => {
            let s = i64::from(eff_offset).clamp(0, len_i64);
            (s, len_i64, None)
        }
        photocraft_doc::PreCompTimeMode::Loop | photocraft_doc::PreCompTimeMode::PingPong => {
            let s = i64::from(eff_offset).clamp(0, len_i64);
            (s, len_i64, None)
        }
        photocraft_doc::PreCompTimeMode::Play => {
            let fps_ratio = if fps.is_finite() && fps > 1e-3 && pc.source_fps.is_finite() && pc.source_fps > 1e-3 {
                pc.source_fps / fps
            } else {
                1.0
            };
            let speed = if pc.speed.is_finite() { pc.speed.clamp(0.05, 8.0) } else { 1.0 };
            let span = ((pc.source_frames.max(1) as f64) / (f64::from(speed) * f64::from(fps_ratio))).ceil().max(1.0) as i64;
            let raw_start = i64::from(eff_offset);
            let raw_end = raw_start.saturating_add(span);
            let s = raw_start.clamp(0, len_i64);
            let e = raw_end.clamp(s, len_i64);
            let tail = (preview_pc.play_after_end == photocraft_doc::PreCompAfterEnd::HoldLast && e < len_i64).then_some((e, len_i64));
            (s, e, tail)
        }
    };

    if let Some((ts, te)) = tail_range
        && te > ts
    {
        let tx0 = row_rect.left() + ts as f32 * p;
        let tx1 = (row_rect.left() + te as f32 * p).max(tx0 + 1.0);
        let tail_rect = Rect::from_min_max(pos2(tx0, row_rect.top() + 3.0), pos2(tx1, row_rect.bottom() - 3.0));
        painter.rect_filled(tail_rect, egui::CornerRadius::from(t.radius_sm), t.accent_soft.gamma_multiply(0.45));
        painter.rect_stroke(tail_rect, egui::CornerRadius::from(t.radius_sm), Stroke::new(1.0, t.accent_border.gamma_multiply(0.55)), StrokeKind::Inside);
    }

    if body_end > body_start {
        let bx0 = row_rect.left() + body_start as f32 * p;
        let bx1 = (row_rect.left() + body_end as f32 * p).max(bx0 + 2.0);
        let bar_rect = Rect::from_min_max(pos2(bx0, row_rect.top() + 2.0), pos2(bx1, row_rect.bottom() - 2.0));
        let fill = if is_active_row { t.accent_soft } else { t.accent_soft.gamma_multiply(0.75) };
        let stroke = if is_active_row { t.accent } else { t.accent_border };
        painter.rect_filled(bar_rect, egui::CornerRadius::from(t.radius_sm), fill);
        painter.rect_stroke(bar_rect, egui::CornerRadius::from(t.radius_sm), Stroke::new(1.0, stroke), StrokeKind::Inside);

        let mut last_div_x: Option<f32> = None;
        for f in first_vis..=last_vis {
            if preview_pc.is_cycle_start(f, fps) {
                let cx = row_rect.left() + f as f32 * p + 0.75;
                if cx > bar_rect.left() + 1.0 && cx < bar_rect.right() - 1.0 && last_div_x.is_none_or(|px| cx - px >= 3.0) {
                    painter.line_segment([pos2(cx, bar_rect.top() + 1.0), pos2(cx, bar_rect.bottom() - 1.0)], Stroke::new(1.5, t.accent));
                    last_div_x = Some(cx);
                }
            }
        }

        if bar_rect.width() >= 28.0 {
            let label = format!("PRE-COMP \u{00B7} {} \u{00B7} {}f", preview_pc.mode.label(), preview_pc.source_frames);
            let clip = bar_rect.shrink2(vec2(6.0, 1.0));
            painter.with_clip_rect(clip).text(
                pos2(clip.left(), clip.center().y),
                egui::Align2::LEFT_CENTER,
                label,
                egui::FontId::monospace(9.5),
                t.accent_text,
            );
        }

        if matches!(active_precomp_drag, Some((id, _)) if id == row.id) {
            paint_precomp_offset_pill(painter, t, bg_rect, bar_rect, eff_offset);
        }
    }
}

fn paint_precomp_offset_pill(painter: &egui::Painter, t: &Tokens, bg_rect: Rect, bar_rect: Rect, eff_offset: i32) {
    let text = if eff_offset >= 0 {
        format!("Offset: +{eff_offset}f")
    } else {
        format!("Offset: {eff_offset}f")
    };
    let font = egui::FontId::monospace(9.5);
    let galley = painter.layout_no_wrap(text, font, t.primary_text);
    let pill_w = galley.size().x + 10.0;
    let pill_h = (bar_rect.height() - 4.0).clamp(14.0, 18.0);
    let anchor_x = bar_rect.left().clamp(bg_rect.left() + 2.0, (bg_rect.right() - pill_w - 2.0).max(bg_rect.left() + 2.0));
    let pill_rect = Rect::from_min_size(pos2(anchor_x, bar_rect.center().y - pill_h * 0.5), vec2(pill_w, pill_h));
    painter.rect_filled(pill_rect, egui::CornerRadius::from(3.0), t.primary_bg);
    painter.rect_stroke(pill_rect, egui::CornerRadius::from(3.0), Stroke::new(1.0, t.accent), StrokeKind::Inside);
    painter.galley(pos2(pill_rect.left() + 5.0, pill_rect.center().y - galley.size().y * 0.5), galley, t.primary_text);
}

#[allow(clippy::too_many_arguments)]
fn paint_keyed_row_cells(
    painter: &egui::Painter,
    t: &Tokens,
    doc: &Document,
    row: &StackRowInfo,
    row_rect: Rect,
    p: f32,
    fps: f32,
    first_vis: usize,
    last_vis: usize,
    draw_start: usize,
    draw_end: usize,
    is_active_row: bool,
    selection: &TimelineSelection,
) {
    let bg_fill = if is_active_row {
        t.accent_soft.gamma_multiply(0.35)
    } else {
        t.accent_soft.gamma_multiply(0.18)
    };
    if p < 4.0 {
        let vis_x0 = row_rect.left() + first_vis as f32 * p;
        let vis_x1 = (row_rect.left() + (last_vis + 1) as f32 * p).max(vis_x0 + 1.0);
        let bg_rect = Rect::from_min_max(pos2(vis_x0, row_rect.top() + 2.0), pos2(vis_x1, row_rect.bottom() - 2.0));
        painter.rect_filled(bg_rect, egui::CornerRadius::from(2.0), bg_fill);
        painter.rect_stroke(bg_rect, egui::CornerRadius::from(2.0), Stroke::new(0.5, t.accent_border.gamma_multiply(0.5)), StrokeKind::Inside);
        timeline_ruler::paint_adaptive_grid(painter, t, bg_rect, row_rect.left(), p, fps, first_vis..=last_vis);
    } else {
        for i in draw_start..=draw_end {
            let slot_rect = Rect::from_min_size(pos2(row_rect.left() + i as f32 * p, row_rect.top()), vec2(p, ROW_H)).shrink2(vec2(1.0, 2.0));
            painter.rect_filled(slot_rect, egui::CornerRadius::from(2.0), bg_fill);
            painter.rect_stroke(slot_rect, egui::CornerRadius::from(2.0), Stroke::new(0.5, t.accent_border.gamma_multiply(0.45)), StrokeKind::Inside);
        }
    }
    if let Some(row_sel) = selection.layer_frames(row.id) {
        paint_selection_runs(painter, t, row_rect.left(), row_rect.top() + 1.5, row_rect.bottom() - 1.5, p, draw_start, draw_end, row_sel);
    }
    if let Some(layer) = doc.layer(row.id) {
        if let Some(motion) = layer.anim_motion.as_deref().filter(|m| m.has_any_keys()) {
            crate::panels::timeline_motion_row::paint_motion_key_micro_dots(painter, t, motion, row_rect.left(), row_rect.bottom(), p, first_vis, last_vis);
        }
        if let Some(puppet) = layer.anim_puppet.as_deref().filter(|pp| pp.has_any_keys()) {
            let mut frames = BTreeSet::new();
            for pin in &puppet.pins {
                for k in &pin.dx.keys {
                    frames.insert(k.frame as usize);
                }
                for k in &pin.dy.keys {
                    frames.insert(k.frame as usize);
                }
                for k in &pin.rotate.keys {
                    frames.insert(k.frame as usize);
                }
            }
            for f in frames {
                if (first_vis..=last_vis).contains(&f) {
                    let cx = row_rect.left() + (f as f32 + 0.5) * p;
                    let cy = row_rect.bottom() - 5.0;
                    painter.circle_filled(pos2(cx, cy), 2.2, t.warning);
                }
            }
        }
    }
    let badge_rect = Rect::from_min_size(pos2(row_rect.left() + first_vis as f32 * p + 4.0, row_rect.top() + 4.0), vec2(40.0, 12.0));
    painter.rect_filled(badge_rect, egui::CornerRadius::from(2.0), t.accent_soft);
    painter.rect_stroke(badge_rect, egui::CornerRadius::from(2.0), Stroke::new(0.8, t.accent_border), StrokeKind::Inside);
    painter.text(badge_rect.center(), egui::Align2::CENTER_CENTER, "KEYED", egui::FontId::monospace(8.5), t.accent_text);
}

#[allow(clippy::too_many_arguments)]
fn paint_stack_row_cells_body(
    painter: &egui::Painter,
    t: &Tokens,
    doc: &Document,
    row: &StackRowInfo,
    row_rect: Rect,
    p: f32,
    fps: f32,
    len: usize,
    video: Option<&VideoData>,
    first_vis: usize,
    last_vis: usize,
    draw_start: usize,
    draw_end: usize,
    cur: usize,
    is_active_row: bool,
    selection: &TimelineSelection,
    active_stretch: Option<(usize, i32)>,
    active_precomp_drag: Option<(LayerId, i32)>,
) {
    if row.is_group {
        paint_group_summary_cells(
            painter,
            t,
            doc,
            row_rect,
            p,
            &row.descendant_video_ids,
            row.collapsed,
            is_active_row,
            first_vis,
            last_vis,
            cur,
        );
        return;
    }
    if row.is_precomp {
        paint_precomp_row_bar(painter, t, doc, row, row_rect, p, fps, len, first_vis, last_vis, is_active_row, active_precomp_drag);
        return;
    }
    let Some(v) = video else {
        if row.is_keyframed_row() {
            paint_keyed_row_cells(painter, t, doc, row, row_rect, p, fps, first_vis, last_vis, draw_start, draw_end, is_active_row, selection);
        } else {
            let bar = row_rect.shrink2(vec2(2.0, 4.0));
            painter.rect_filled(bar, egui::CornerRadius::from(t.radius_sm), t.card_border);
            painter.text(bar.left_center() + vec2(6.0, 0.0), egui::Align2::LEFT_CENTER, "STATIC", egui::FontId::monospace(9.5), t.text_dim);
        }
        return;
    };
    if p < 4.0 {
        paint_stack_row_zoomed_out(painter, t, row, row_rect, p, fps, v, first_vis, last_vis, draw_start, draw_end, is_active_row, selection);
        return;
    }
    let row_sel = selection.layer_frames(row.id);
    let loop_active = v.live_loop.is_active();
    let mut visual_sel = BTreeSet::new();
    let mut i = draw_start;
    while i <= draw_end {
        if loop_active {
            let resolved = v.resolve_frame(i);
            if !matches!(resolved, photocraft_doc::ResolvedVideoFrame::Direct(_)) {
                let cell_x0 = row_rect.left() + i as f32 * p;
                let slot_rect = Rect::from_min_size(pos2(cell_x0, row_rect.top()), vec2(p, ROW_H)).shrink2(vec2(1.0, 2.0));
                paint_loop_echo_cell(painter, t, v, slot_rect, cell_x0, p, resolved, is_active_row);
                if row_sel.is_some_and(|s| s.contains(&i)) {
                    visual_sel.insert(i);
                }
                i += 1;
                continue;
            }
        }
        let src_idx = if loop_active
            && let photocraft_doc::ResolvedVideoFrame::Direct(s) = v.resolve_frame(i)
        {
            s
        } else {
            i
        };
        let cid = v.cel_at(src_idx).unwrap_or(CelId::EMPTY);
        if cid.is_empty() {
            let slot_rect = Rect::from_min_size(pos2(row_rect.left() + i as f32 * p, row_rect.top()), vec2(p, ROW_H)).shrink2(vec2(1.0, 2.0));
            painter.rect_filled(slot_rect, egui::CornerRadius::from(2.0), empty_slot_fill(t));
            painter.rect_stroke(slot_rect, egui::CornerRadius::from(2.0), Stroke::new(0.5, t.field_border), StrokeKind::Inside);
            let ov = v.overrides.at(src_idx);
            if ov.and_then(|o| o.visible) == Some(false) {
                paint_hidden_frame_badge(painter, t, slot_rect);
            }
            if let Some(fx_on) = ov.and_then(|o| o.fx_enabled) {
                paint_fx_override_badge(painter, t, slot_rect, fx_on);
            }
            if row_sel.is_some_and(|s| s.contains(&i)) {
                visual_sel.insert(i);
            }
            i += 1;
        } else {
            let head = i;
            let tail = direct_cel_run_tail(v, cid, i, draw_end, loop_active);
            let span = tail - head + 1;
            let preview_span = match active_stretch {
                Some((h, delta)) if is_active_row && h == head => (span as i32 + delta).max(1) as usize,
                _ => span,
            };
            let bx0 = row_rect.left() + head as f32 * p;
            let bw = preview_span as f32 * p;
            let body_rect = Rect::from_min_size(pos2(bx0, row_rect.top()), vec2(bw, ROW_H)).shrink2(vec2(1.0, 2.0));
            let kind = v.cel(cid).map_or(CelKind::Key, |c| c.kind);
            let has_drawing = is_drawn_cel(Some(v), cid);
            let (fill, fg_col, border_col) = if has_drawing {
                let base = kind_fill(t, kind);
                let fill = if is_active_row { base } else { base.gamma_multiply(0.68) };
                (fill, t.primary_text, if is_active_row { t.accent } else { t.card_border })
            } else {
                (empty_slot_fill(t), t.text_dim, t.field_border)
            };
            painter.rect_filled(body_rect, egui::CornerRadius::from(t.radius_sm), fill);
            painter.rect_stroke(body_rect, egui::CornerRadius::from(t.radius_sm), Stroke::new(1.0, border_col), StrokeKind::Inside);
            for f in head..=tail {
                let ov = v.resolved_source_frame(f).and_then(|s| v.overrides.at(s));
                let is_hidden = ov.and_then(|o| o.visible) == Some(false);
                let fx_ov = ov.and_then(|o| o.fx_enabled);
                if is_hidden || fx_ov.is_some() {
                    let slot_rect = Rect::from_min_max(
                        pos2(row_rect.left() + f as f32 * p + 1.0, body_rect.top()),
                        pos2(row_rect.left() + (f + 1) as f32 * p - 1.0, body_rect.bottom()),
                    );
                    if is_hidden {
                        paint_hidden_frame_badge(painter, t, slot_rect);
                    }
                    if let Some(fx_on) = fx_ov {
                        paint_fx_override_badge(painter, t, slot_rect, fx_on);
                    }
                }
            }

            if row_sel.is_some_and(|s| (head..=tail).any(|f| s.contains(&f))) {
                visual_sel.extend(head..=tail);
            }
            if body_rect.width() >= 14.0 {
                let text = if preview_span > 1 && body_rect.width() >= 38.0 {
                    format!("#{} ({}f)", cid.0, preview_span)
                } else {
                    format!("#{}", cid.0)
                };
                let clip = body_rect.shrink2(vec2(4.0, 1.0));
                painter.with_clip_rect(clip).text(pos2(clip.left(), clip.center().y), egui::Align2::LEFT_CENTER, text, egui::FontId::monospace(9.5), fg_col);
            }
            if is_active_row && p >= 14.0 && body_rect.width() >= 12.0 {
                let gx1 = body_rect.right() - 2.0;
                let gx0 = (gx1 - 6.0).max(body_rect.left() + 2.0);
                let gy1 = body_rect.bottom() - 2.0;
                let gy0 = (gy1 - 6.0).max(body_rect.top() + 2.0);
                painter.add(egui::Shape::convex_polygon(vec![pos2(gx1, gy0), pos2(gx1, gy1), pos2(gx0, gy1)], fg_col, Stroke::NONE));
            }
            i = tail + 1;
        }
    }
    paint_selection_runs(painter, t, row_rect.left(), row_rect.top() + 1.5, row_rect.bottom() - 1.5, p, draw_start, draw_end, &visual_sel);
}

#[allow(clippy::too_many_arguments)]
fn paint_stack_row_cells(
    painter: &egui::Painter,
    t: &Tokens,
    doc: &Document,
    row: &StackRowInfo,
    row_rect: Rect,
    p: f32,
    fps: f32,
    len: usize,
    video: Option<&VideoData>,
    first_vis: usize,
    last_vis: usize,
    draw_start: usize,
    draw_end: usize,
    cur: usize,
    is_active_row: bool,
    selection: &TimelineSelection,
    active_stretch: Option<(usize, i32)>,
    active_precomp_drag: Option<(LayerId, i32)>,
) {
    paint_stack_row_cells_body(
        painter, t, doc, row, row_rect, p, fps, len, video, first_vis, last_vis, draw_start, draw_end, cur, is_active_row, selection, active_stretch, active_precomp_drag,
    );
    if row.has_motion_keys
        && let Some(motion) = doc.layer(row.id).and_then(|l| l.anim_motion.as_deref())
    {
        paint_motion_key_micro_dots(painter, t, motion, row_rect.left(), row_rect.bottom(), p, first_vis, last_vis);
    }
}

struct StackRulerScroll<'a> {
    scroll_x: &'a mut f32,
    max_sx: f32,
}

struct StackScrubArgs {
    vis_rect: Rect,
    pos: egui::Pos2,
    p: f32,
    len: usize,
    allow_edge_scroll: bool,
}

fn stack_scrub_with_edge(
    ui: &egui::Ui,
    args: StackScrubArgs,
    scroll: &mut StackRulerScroll<'_>,
    out: &mut StripActions,
) -> usize {
    let cur_sx = timeline_ruler::clamp_render_scroll_x(*scroll.scroll_x, scroll.max_sx);
    let dt = ui.input(|i| i.unstable_dt);
    let (target, edge_sx) = timeline_ruler::scrub_frame_with_edge_scroll(timeline_ruler::ScrubEdgeParams {
        pointer_x: args.pos.x,
        vis_left: args.vis_rect.left(),
        vis_right: args.vis_rect.right(),
        scroll_x: cur_sx,
        max_scroll_x: scroll.max_sx,
        pitch: args.p,
        duration: args.len,
        dt,
    });
    if args.allow_edge_scroll && let Some(new_sx) = edge_sx {
        *scroll.scroll_x = new_sx;
        out.scroll_changed_by_user = true;
        ui.ctx().data_mut(|d| d.insert_temp(egui::Id::unique("tl-stack-edge-sx"), new_sx));
        ui.ctx().request_repaint();
    }
    target
}

#[allow(clippy::too_many_arguments)]
fn paint_sticky_top_ruler(
    ui: &mut egui::Ui,
    t: &Tokens,
    tl: &Timeline,
    audio: Option<&photocraft_doc::AudioTimeline>,
    ruler_rect: Rect,
    ruler_scroll: &mut StackRulerScroll<'_>,
    p: f32,
    len: usize,
    vis_len: usize,
    cur: usize,
    playing: bool,
    cache_runs: &[timeline_ruler::CacheBarRun],
    strip_drag: &mut Option<StripDrag>,
    out: &mut StripActions,
) {
    let cur_sx = timeline_ruler::clamp_render_scroll_x(*ruler_scroll.scroll_x, ruler_scroll.max_sx);
    let content_x0 = ruler_rect.left() - cur_sx;
    let vis_len = vis_len.max(len).max(1);
    let first = (((ruler_rect.left() - content_x0) / p).floor().max(0.0) as usize).min(vis_len - 1);
    let last = (((ruler_rect.right() - content_x0) / p).ceil().max(0.0) as usize).min(vis_len - 1);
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
    timeline_ruler::paint_ruler_cache_bar(ui.painter(), ruler_rect, content_x0, p, cache_runs);
    timeline_ruler::paint_ruler_playhead_head(ui.painter(), t, ruler_rect, content_x0, p, cur);

    let resp = ui.interact(ruler_rect, ui.make_persistent_id("tl-stack-ruler"), Sense::click_and_drag());
    let mut marker_out = AudioMenuResult::default();
    let hit_marker = crate::panels::timeline_audio::paint_ruler_markers(ui, t, audio, ruler_rect, content_x0, p, first, last, "stack", &mut marker_out);
    if marker_out.stop {
        out.stop = true;
    }
    if let Some(jf) = marker_out.jump_to_frame {
        out.scrubbed_frame = Some(jf);
        out.scrub_is_drag = false;
    }
    if marker_out.open_marker_editor.is_some() {
        out.open_marker_editor = marker_out.open_marker_editor;
    }
    out.actions.extend(marker_out.actions);

    if hit_marker {
        return;
    }
    if resp.drag_started() || resp.dragged() {
        *strip_drag = Some(StripDrag::Scrub);
    }
    if resp.is_pointer_button_down_on() || resp.clicked() || resp.dragged() {
        if playing {
            out.stop = true;
        }
        if let Some(pos) = resp.interact_pointer_pos().or_else(|| ui.input(|i| i.pointer.interact_pos().or_else(|| i.pointer.latest_pos()))) {
            let is_drag = resp.dragged() || !resp.clicked();
            let target = stack_scrub_with_edge(
                ui,
                StackScrubArgs { vis_rect: ruler_rect, pos, p, len, allow_edge_scroll: is_drag },
                ruler_scroll,
                out,
            );
            if target != cur {
                out.scrubbed_frame = Some(target);
                out.scrub_is_drag = is_drag;
                out.actions.push(("timeline.setFrame", json!({ "frame": target })));
            } else if resp.clicked() {
                out.scrubbed_frame = Some(target);
                out.scrub_is_drag = false;
            }
        }
    }
    if resp.drag_stopped() {
        if matches!(*strip_drag, Some(StripDrag::Scrub)) {
            *strip_drag = None;
        }
        let target = resp
            .interact_pointer_pos()
            .or_else(|| ui.input(|i| i.pointer.interact_pos().or_else(|| i.pointer.latest_pos())))
            .map_or(cur, |pos| {
                stack_scrub_with_edge(
                    ui,
                    StackScrubArgs { vis_rect: ruler_rect, pos, p, len, allow_edge_scroll: false },
                    ruler_scroll,
                    out,
                )
            });
        if playing {
            out.stop = true;
        }
        out.scrubbed_frame = Some(target);
        out.scrub_is_drag = false;
        if target != cur {
            out.actions.push(("timeline.setFrame", json!({ "frame": target })));
        }
    }
}

fn stack_rename_pass_id() -> egui::Id {
    egui::Id::unique("pc-tl-stack-rename-pass")
}

pub(crate) fn stack_rename_active(ctx: &egui::Context) -> bool {
    ctx.data(|d| d.get_temp::<u64>(stack_rename_pass_id()))
        .is_some_and(|pass| pass + 1 >= ctx.cumulative_pass_nr())
}

fn render_inline_rename(ui: &mut egui::Ui, row: &StackRowInfo, body_rect: Rect, stack_col: &mut StackColumnState, out: &mut StripActions) -> bool {
    let Some((rename_id, buf)) = &mut stack_col.rename else { return false };
    if *rename_id != row.id {
        return false;
    }
    let pass = ui.ctx().cumulative_pass_nr();
    ui.ctx().data_mut(|d| d.insert_temp(stack_rename_pass_id(), pass));
    let edit_id = egui::Id::unique(("tl-row-rename", row.id.0));
    let mut should_clear = false;
    let resp = ui
        .scope_builder(egui::UiBuilder::new().max_rect(body_rect.shrink2(vec2(2.0, 2.0))), |ui| {
            ui.add(egui::TextEdit::singleline(buf).id(edit_id).desired_width(body_rect.width().max(24.0) - 4.0))
        })
        .inner;
    let esc = ui.input(|i| i.key_pressed(egui::Key::Escape));
    let enter = resp.has_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
    if esc {
        should_clear = true;
    } else if enter || resp.lost_focus() {
        let trimmed = buf.trim().to_string();
        if !trimmed.is_empty() && trimmed != row.name {
            out.actions.push(("layer.setProps", json!({ "layer": row.id.0, "name": trimmed })));
        }
        should_clear = true;
    }
    if should_clear {
        stack_col.rename = None;
    }
    true
}

fn show_precomp_context_items(ui: &mut egui::Ui, layer_id: LayerId, pc: photocraft_doc::PreCompTiming, out: &mut StripActions) {
    if ui.button(tl!("Edit Pre-Comp")).clicked() {
        out.stop = true;
        out.actions.push(("layer.smartObjects.editContents", json!({ "layer": layer_id.0 })));
        ui.close();
    }
    ui.menu_button(tl!("Time Mode"), |ui| {
        for m in [
            photocraft_doc::PreCompTimeMode::Play,
            photocraft_doc::PreCompTimeMode::Loop,
            photocraft_doc::PreCompTimeMode::PingPong,
            photocraft_doc::PreCompTimeMode::HoldFrame,
        ] {
            if ui.selectable_label(pc.mode == m, tl!(m.label())).clicked() {
                out.stop = true;
                out.actions.push(("layer.smartObjects.setPreCompTiming", json!({ "layer": layer_id.0, "mode": m.id() })));
                ui.close();
            }
        }
    });
    if ui.button(tl!("Make Unique")).clicked() {
        out.stop = true;
        out.actions.push(("layer.smartObjects.newSmartObjectViaCopy", json!({ "layer": layer_id.0 })));
        ui.close();
    }
    if ui.button(tl!("Unpack to Group")).clicked() {
        out.stop = true;
        out.actions.push(("layer.smartObjects.convertToLayers", json!({ "layer": layer_id.0 })));
        ui.close();
    }
}

#[allow(clippy::too_many_arguments)]
fn show_stack_layer_context_menu(
    resp: &egui::Response,
    ctx: &egui::Context,
    row: &StackRowInfo,
    layer: Option<&Layer>,
    locked: bool,
    video: Option<&VideoData>,
    precomp: Option<photocraft_doc::PreCompTiming>,
    selected_range: Option<(usize, usize)>,
    merge_ids: &[u64],
    multi_layer_merge: Option<(Vec<u64>, Vec<usize>)>,
    stack_col: &mut StackColumnState,
    out: &mut StripActions,
) {
    resp.context_menu(|ui| {
        ui.set_min_width(215.0);
        if let Some(pc) = precomp {
            show_precomp_context_items(ui, row.id, pc, out);
            ui.separator();
        }
        if ui.button(tl!("Rename")).clicked() {
            stack_col.rename = Some((row.id, row.name.clone()));
            ctx.memory_mut(|m| m.request_focus(egui::Id::unique(("tl-row-rename", row.id.0))));
            ui.close();
        }
        if ui.button(tl!("Duplicate Layer")).clicked() {
            out.stop = true;
            out.actions.push(("layer.duplicate", json!({ "layer": row.id.0 })));
            ui.close();
        }
        if ui.button(tl!("Delete Layer")).clicked() {
            out.stop = true;
            out.actions.push(("layer.delete", json!({ "layer": row.id.0 })));
            ui.close();
        }
        if ui.button(tl!("New Layer Above")).clicked() {
            out.stop = true;
            out.actions.push(("layer.select", json!({ "layer": row.id.0 })));
            out.actions.push(("layer.new.layer", json!({})));
            ui.close();
        }
        if let Some(vid) = video {
            ui.separator();
            show_live_loop_submenu(ui, row.id, vid, selected_range, out);
        }
        if let Some(l) = layer
            && (row.has_motion_keys || row.has_puppet_keys)
        {
            ui.separator();
            crate::panels::timeline_motion_row::show_repeat_keyframes_submenu(ui, l, locked, out);
        }
        ui.separator();
        let can_merge = merge_ids.len() >= 2;
        if ui.add_enabled(can_merge, egui::Button::new(tl!("Merge Animation Layers"))).clicked() {
            out.stop = true;
            out.actions.push(("animation.layers.merge", json!({ "layers": merge_ids, "keepOriginals": false })));
            ui.close();
        }
        if ui.add_enabled(can_merge, egui::Button::new(tl!("Merge Animation Layers (Keep Originals)"))).clicked() {
            out.stop = true;
            out.actions.push(("animation.layers.merge", json!({ "layers": merge_ids, "keepOriginals": true })));
            ui.close();
        }
        if ui
            .add_enabled(multi_layer_merge.is_some(), egui::Button::new(tl!("Merge Selected Range")))
            .clicked()
            && let Some((layers, frames)) = &multi_layer_merge
        {
            out.stop = true;
            out.actions.push(("animation.layers.merge", json!({ "layers": layers, "frames": frames, "keepOriginals": false })));
            ui.close();
        }
    });
}

fn select_stack_row_range(rows: &[StackRowInfo], anchor: LayerId, target: LayerId, selected: &mut BTreeSet<LayerId>) {
    let (Some(ia), Some(ib)) = (rows.iter().position(|r| r.id == anchor), rows.iter().position(|r| r.id == target)) else {
        selected.clear();
        selected.insert(target);
        return;
    };
    let (lo, hi) = (ia.min(ib), ia.max(ib));
    selected.clear();
    for r in &rows[lo..=hi] {
        selected.insert(r.id);
    }
}

#[allow(clippy::too_many_arguments)]
fn render_left_header_eye(
    ui: &mut egui::Ui,
    t: &Tokens,
    app: &PhotocraftApp,
    eye_rect: Rect,
    row: &StackRowInfo,
    cur: usize,
    selection: &TimelineSelection,
    out: &mut StripActions,
) {
    let frame_hidden = app
        .session
        .active()
        .and_then(|st| st.doc.layer(row.id))
        .and_then(|l| l.video.as_ref())
        .and_then(|v| v.overrides.at(cur))
        .and_then(|o| o.visible)
        == Some(false);
    let eye_icon = if row.visible && !frame_hidden { "eye" } else { "eye-off" };
    let eye_tint = if frame_hidden {
        t.warning
    } else if row.visible {
        t.icon
    } else {
        t.text_dim
    };
    let eye_resp = ui.interact(eye_rect, ui.make_persistent_id(("tl-row-eye", row.id.0)), Sense::click());
    crate::icons::paint(ui, eye_rect, eye_icon, 12.0, eye_tint);
    let eye_tip = if row.is_video {
        format!("Toggle visibility: {} (Alt+Click: hide/unhide current/selected frame(s))", row.name)
    } else {
        format!("Toggle visibility: {}", row.name)
    };
    let eye_resp = eye_resp.on_hover_text(eye_tip);
    eye_resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, format!("Toggle visibility {}", row.name)));
    if eye_resp.clicked() {
        if ui.input(|i| i.modifiers.alt) && row.is_video {
            let frames: Vec<usize> = selection.layer_frames(row.id).filter(|s| !s.is_empty()).map_or_else(|| vec![cur], |s| s.iter().copied().collect());
            out.actions.push(("animation.frame.toggleVisible", json!({ "layer": row.id.0, "frames": frames })));
        } else {
            out.actions.push(("layer.setProps", json!({ "layer": row.id.0, "visible": !row.visible })));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_left_header_collapsed(
    ui: &mut egui::Ui,
    t: &Tokens,
    app: &PhotocraftApp,
    row_rect: Rect,
    row: &StackRowInfo,
    cur: usize,
    selection: &TimelineSelection,
    out: &mut StripActions,
) {
    if row.is_group {
        let tog_rect = Rect::from_min_size(pos2(row_rect.left() + 5.0, row_rect.top() + 3.0), vec2(18.0, 20.0));
        let tog_resp = ui.interact(tog_rect, ui.make_persistent_id(("tl-row-fold-mini", row.id.0)), Sense::click());
        let icon = if row.collapsed { "chevron-right" } else { "chevron-down" };
        crate::icons::paint(ui, tog_rect, icon, 12.0, t.icon);
        let tog_resp = tog_resp.on_hover_text(if row.collapsed { tl!("Expand folder") } else { tl!("Collapse folder") });
        tog_resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, format!("Toggle folder {}", row.name)));
        if tog_resp.clicked() {
            out.toggle_group_collapse = Some(row.id.0);
        }
        return;
    }
    let eye_rect = Rect::from_min_size(pos2(row_rect.left() + 5.0, row_rect.top() + 3.0), vec2(18.0, 20.0));
    render_left_header_eye(ui, t, app, eye_rect, row, cur, selection, out);
}

fn render_left_header_badges(ui: &mut egui::Ui, app: &PhotocraftApp, t: &Tokens, row_rect: Rect, row: &StackRowInfo, mut text_left: f32, out: &mut StripActions) -> f32 {
    if row.is_group {
        if !row.descendant_video_ids.is_empty() {
            let all_muted = row.descendant_video_ids.iter().all(|id| app.ui.timeline.onion.muted_layers.contains(&id.0));
            let dot_rect = Rect::from_min_size(pos2(text_left, row_rect.top() + 5.0), vec2(11.0, 16.0));
            let dot_resp = ui.interact(dot_rect, ui.make_persistent_id(("tl-row-onion-grp", row.id.0)), Sense::click());
            ui.painter().circle_filled(dot_rect.center(), 3.8, if all_muted { t.card_border } else { t.accent });
            dot_resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, format!("Toggle folder onion skin {}", row.name)));
            if dot_resp.clicked() {
                out.toggle_group_onion_mute = Some(row.descendant_video_ids.iter().map(|id| id.0).collect());
            }
            text_left = dot_rect.right() + 2.0;
        }
        let fold_rect = Rect::from_min_size(pos2(text_left, row_rect.top() + 4.0), vec2(14.0, 18.0));
        let fold_resp = ui.interact(fold_rect, ui.make_persistent_id(("tl-row-fold", row.id.0)), Sense::click());
        crate::icons::paint(ui, fold_rect, if row.collapsed { "chevron-right" } else { "chevron-down" }, 11.0, t.icon);
        fold_resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, format!("Toggle folder {}", row.name)));
        if fold_resp.clicked() {
            out.toggle_group_collapse = Some(row.id.0);
        }
        let ficon_rect = Rect::from_min_size(pos2(fold_rect.right() + 1.0, row_rect.top() + 4.0), vec2(14.0, 18.0));
        crate::icons::paint(ui, ficon_rect, if row.collapsed { "folder" } else { "folder-open" }, 11.5, t.accent_text);
        return ficon_rect.right() + 3.0;
    }
    if row.is_precomp {
        let icon_rect = Rect::from_min_size(pos2(text_left, row_rect.top() + 4.0), vec2(14.0, 18.0));
        crate::icons::paint(ui, icon_rect, "layers", 11.5, t.accent);
        return icon_rect.right() + 3.0;
    }
    if row.is_video {
        let muted = app.ui.timeline.onion.muted_layers.contains(&row.id.0);
        let dot_rect = Rect::from_min_size(pos2(text_left, row_rect.top() + 5.0), vec2(11.0, 16.0));
        let dot_resp = ui.interact(dot_rect, ui.make_persistent_id(("tl-row-onion", row.id.0)), Sense::click());
        ui.painter().circle_filled(dot_rect.center(), 3.8, if muted { t.card_border } else { t.accent });
        let dot_resp = dot_resp.on_hover_text(if muted { tl!("Enable onion skin on this layer") } else { tl!("Mute onion skin on this layer") });
        dot_resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, format!("Toggle onion skin {}", row.name)));
        if dot_resp.clicked() {
            out.toggle_onion_mute = Some(row.id.0);
        }
        return dot_rect.right() + 3.0;
    }
    if row.is_keyframed_row() {
        let pill_rect = Rect::from_min_size(pos2(text_left, row_rect.center().y - 6.0), vec2(34.0, 12.0));
        ui.painter().rect_filled(pill_rect, egui::CornerRadius::from(2.0), t.accent_soft);
        ui.painter().rect_stroke(pill_rect, egui::CornerRadius::from(2.0), Stroke::new(0.8, t.accent_border), StrokeKind::Inside);
        ui.painter().text(pill_rect.center(), egui::Align2::CENTER_CENTER, "KEYED", egui::FontId::monospace(7.5), t.accent_text);
        return pill_rect.right() + 3.0;
    }
    text_left
}

#[allow(clippy::too_many_arguments)]
fn render_left_header_body(
    ui: &mut egui::Ui,
    app: &PhotocraftApp,
    t: &Tokens,
    rows: &[StackRowInfo],
    body_rect: Rect,
    row: &StackRowInfo,
    is_active: bool,
    selection: &TimelineSelection,
    stack_col: &mut StackColumnState,
    out: &mut StripActions,
) {
    if render_inline_rename(ui, row, body_rect, stack_col, out) {
        return;
    }
    let sel_resp = ui.interact(body_rect, ui.make_persistent_id(("tl-row-sel", row.id.0)), Sense::click_and_drag());
    let name_col = if is_active { t.accent_text } else if row.visible { t.text } else { t.text_dim };
    ui.painter().with_clip_rect(body_rect.shrink2(vec2(2.0, 0.0))).text(
        pos2(body_rect.left() + 2.0, body_rect.center().y),
        egui::Align2::LEFT_CENTER,
        &row.name,
        egui::FontId::proportional(11.5),
        name_col,
    );
    sel_resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, format!("Select track {}", row.name)));
    if sel_resp.double_clicked() {
        stack_col.rename = Some((row.id, row.name.clone()));
        ui.ctx().memory_mut(|m| m.request_focus(egui::Id::unique(("tl-row-rename", row.id.0))));
    } else if sel_resp.clicked() {
        let mods = ui.input(|i| i.modifiers);
        if mods.ctrl || mods.command {
            if !stack_col.selected_layers.remove(&row.id) {
                stack_col.selected_layers.insert(row.id);
            }
            stack_col.layer_anchor = Some(row.id);
        } else if mods.shift {
            let anchor = stack_col.layer_anchor.or(app.session.active().and_then(|s| s.active_layer)).unwrap_or(row.id);
            stack_col.layer_anchor = Some(anchor);
            select_stack_row_range(rows, anchor, row.id, &mut stack_col.selected_layers);
        } else {
            stack_col.selected_layers.clear();
            stack_col.selected_layers.insert(row.id);
            stack_col.layer_anchor = Some(row.id);
            if !is_active {
                out.actions.push(("layer.select", json!({ "layer": row.id.0 })));
            }
        }
    }
    if sel_resp.drag_started() {
        stack_col.layer_drag = Some(StackLayerDrag { drag_id: row.id, target: None });
    }
    let merge_ids: Vec<u64> = if stack_col.selected_layers.len() >= 2 && stack_col.selected_layers.contains(&row.id) {
        stack_col.selected_layers.iter().map(|l| l.0).collect()
    } else {
        app.session
            .active()
            .map(|st| st.selected_layers().into_iter().map(|l| l.0).collect())
            .filter(|v: &Vec<u64>| v.len() >= 2)
            .unwrap_or_default()
    };
    let multi_merge = selection_multi_layer_range(selection);
    let layer_ref = app.session.active().and_then(|st| st.doc.layer(row.id));
    let layer_locked = app.session.active().is_some_and(|st| {
        let locks = st.doc.effective_locks(row.id);
        locks.all || locks.pixels
    });
    let layer_video = layer_ref.and_then(|l| l.video.as_ref());
    let layer_precomp = layer_ref.and_then(|l| match &l.content {
        LayerContent::Smart(sm) => sm.precomp,
        _ => None,
    });
    let sel_range = selection
        .layer_frames(row.id)
        .filter(|s| s.len() >= 2)
        .and_then(|s| Some((*s.first()?, *s.last()?)));
    show_stack_layer_context_menu(&sel_resp, ui.ctx(), row, layer_ref, layer_locked, layer_video, layer_precomp, sel_range, &merge_ids, multi_merge, stack_col, out);
}

#[allow(clippy::too_many_arguments)]
fn render_left_header_row(
    ui: &mut egui::Ui,
    app: &PhotocraftApp,
    t: &Tokens,
    rows: &[StackRowInfo],
    row_rect: Rect,
    row: &StackRowInfo,
    is_active: bool,
    cur: usize,
    names_collapsed: bool,
    selection: &TimelineSelection,
    stack_col: &mut StackColumnState,
    motion_ui: &MotionRowUiState<'_>,
    out: &mut StripActions,
) {
    let row_multi_sel = stack_col.selected_layers.contains(&row.id);
    let bg = if is_active {
        t.accent_soft
    } else if row_multi_sel {
        t.row_selected
    } else {
        t.card
    };
    ui.painter().rect_filled(row_rect.shrink2(vec2(0.0, 0.5)), egui::CornerRadius::ZERO, bg);
    if is_active {
        ui.painter().rect_filled(Rect::from_min_size(row_rect.min, vec2(3.0, ROW_H)), egui::CornerRadius::ZERO, t.accent);
    }
    if names_collapsed {
        render_left_header_collapsed(ui, t, app, row_rect, row, cur, selection, out);
        return;
    }
    let eye_rect = Rect::from_min_size(pos2(row_rect.left() + 5.0, row_rect.top() + 3.0), vec2(16.0, 20.0));
    render_left_header_eye(ui, t, app, eye_rect, row, cur, selection, out);
    let indent = (row.depth.min(4) as f32) * 10.0;
    let text_left = render_left_header_badges(ui, app, t, row_rect, row, eye_rect.right() + 3.0 + indent, out);
    let mut body_max_x = row_rect.right();
    if row.has_motion_keys {
        let expanded = motion_ui.expanded_layers.contains(&row.id.0);
        let tog_rect = Rect::from_min_max(pos2(row_rect.right() - 16.0, row_rect.top() + 3.0), pos2(row_rect.right() - 1.0, row_rect.bottom() - 3.0));
        let tog_resp = ui.interact(tog_rect, ui.make_persistent_id(("tl-row-motion-tog", row.id.0)), Sense::click());
        let tint = if expanded {
            t.warning
        } else if row.motion_enabled {
            t.accent_text
        } else {
            t.text_dim
        };
        crate::icons::paint(ui, tog_rect, "diamond", 10.5, tint);
        let tip = if expanded { tl!("Collapse motion keys row") } else { tl!("Expand motion keys row") };
        let tog_resp = tog_resp.on_hover_text(tip);
        let access = format!("Toggle motion row {}", row.name);
        tog_resp.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Button, true, access.clone()));
        if tog_resp.clicked() {
            out.toggle_motion_expand = Some(row.id.0);
        }
        body_max_x -= 16.0;
    }
    if row.is_video
        && let Some(lp) = app
            .session
            .active()
            .and_then(|st| st.doc.layer(row.id))
            .and_then(|l| l.video.as_ref())
            .map(|v| &v.live_loop)
            .filter(|lp| lp.is_active())
    {
        let lp_rect = Rect::from_min_max(pos2(body_max_x - 16.0, row_rect.top() + 3.0), pos2(body_max_x - 1.0, row_rect.bottom() - 3.0));
        let lp_resp = ui.interact(lp_rect, ui.make_persistent_id(("tl-row-live-loop", row.id.0)), Sense::click());
        crate::icons::paint(ui, lp_rect, "rotate-cw", 12.0, t.accent);
        let tip = live_loop_summary(lp);
        let lp_resp = lp_resp.on_hover_text(tip);
        let access = format!("Configure Live Loop {}", row.name);
        lp_resp.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Button, true, access.clone()));
        if lp_resp.clicked() {
            out.stop = true;
            out.open_live_loop_editor = Some(row.id);
        }
        body_max_x -= 16.0;
    }
    let body_rect = Rect::from_min_max(pos2(text_left.min(body_max_x - 12.0), row_rect.top()), pos2(body_max_x, row_rect.bottom()));
    render_left_header_body(ui, app, t, rows, body_rect, row, is_active, selection, stack_col, out);
}

#[allow(clippy::too_many_arguments)]
fn render_sticky_left_headers(
    ui: &mut egui::Ui,
    app: &PhotocraftApp,
    t: &Tokens,
    left_rect: Rect,
    scroll_y: f32,
    rows: &[StackRowInfo],
    vrows: &[StackVisualRow],
    vis_vrows: Option<(usize, usize)>,
    active_layer: Option<LayerId>,
    cur: usize,
    names_collapsed: bool,
    selection: &TimelineSelection,
    stack_col: &mut StackColumnState,
    motion_ui: &MotionRowUiState<'_>,
    out: &mut StripActions,
) {
    ui.painter().rect_filled(left_rect, egui::CornerRadius::ZERO, t.chrome);
    let content_y0 = left_rect.top() - scroll_y;
    if let Some((first_vr, last_vr)) = vis_vrows {
        for vr_idx in first_vr..=last_vr {
            let Some(vr) = vrows.get(vr_idx) else { continue };
            let row_rect = Rect::from_min_size(pos2(left_rect.left(), content_y0 + vr.y_top), vec2(left_rect.width(), vr.height));
            if !row_rect.intersects(left_rect) {
                continue;
            }
            match vr.kind {
                StackVisualRowKind::Layer(row_idx) => {
                    let Some(row) = rows.get(row_idx) else { continue };
                    render_left_header_row(
                        ui,
                        app,
                        t,
                        rows,
                        row_rect,
                        row,
                        active_layer == Some(row.id),
                        cur,
                        names_collapsed,
                        selection,
                        stack_col,
                        motion_ui,
                        out,
                    );
                }
                StackVisualRowKind::MotionSubRow(row_idx) => {
                    let Some(row) = rows.get(row_idx) else { continue };
                    let locked = app.session.active().is_some_and(|st| {
                        let locks = st.doc.effective_locks(row.id);
                        locks.all || locks.pixels
                    });
                    paint_motion_stack_left_header(ui, t, row_rect, row.id, &row.name, row.motion_enabled, locked, names_collapsed, out);
                }
            }
        }
    }

    if let Some(drag) = stack_col.layer_drag {
        let down = ui.input(|i| i.pointer.primary_down());
        let pos_opt = ui.input(|i| i.pointer.interact_pos().or_else(|| i.pointer.latest_pos()));
        if down {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
            if let Some(pos) = pos_opt
                && left_rect.contains(pos)
                && !vrows.is_empty()
            {
                let rel_y = pos.y - content_y0;
                let vr_idx = if rel_y < 0.0 {
                    0
                } else {
                    visual_row_at_y(vrows, rel_y).unwrap_or(vrows.len() - 1)
                };
                if let Some(vr) = vrows.get(vr_idx) {
                    let (layer_idx, above, line_y) = match vr.kind {
                        StackVisualRowKind::Layer(li) => {
                            let top = content_y0 + vr.y_top;
                            let bot = top + vr.height;
                            let ab = pos.y < (top + bot) * 0.5;
                            (li, ab, if ab { top } else { bot })
                        }
                        StackVisualRowKind::MotionSubRow(li) => {
                            let bot = content_y0 + vr.y_top + vr.height;
                            (li, false, bot)
                        }
                    };
                    if let Some(target_row) = rows.get(layer_idx) {
                        stack_col.layer_drag = Some(StackLayerDrag { drag_id: drag.drag_id, target: Some((target_row.id, above)) });
                        ui.painter().line_segment([pos2(left_rect.left(), line_y), pos2(left_rect.right(), line_y)], Stroke::new(2.0, t.accent));
                    }
                }
            }
        } else if let Some(StackLayerDrag { drag_id, target: Some((target_id, above)) }) = stack_col.layer_drag.take()
            && drag_id != target_id
        {
            out.stop = true;
            let position = if above { "above" } else { "below" };
            out.actions.push(("layer.moveTo", json!({ "layer": drag_id.0, "target": target_id.0, "position": position })));
        } else {
            stack_col.layer_drag = None;
        }
    }

    ui.painter().line_segment([left_rect.right_top(), left_rect.right_bottom()], Stroke::new(1.0, t.card_border));
}

#[allow(clippy::too_many_arguments)]
fn interact_group_summary_row(
    ui: &mut egui::Ui,
    row: &StackRowInfo,
    row_rect: Rect,
    grid_origin_x: f32,
    p: f32,
    len: usize,
    cur: usize,
    active_layer: Option<LayerId>,
    strip_drag: &mut Option<StripDrag>,
    scrub: &mut ScrubDragState,
    out: &mut StripActions,
) {
    let resp = ui.interact(row_rect, ui.make_persistent_id(("tl-stack-group-row", row.id.0)), Sense::click_and_drag());
    if resp.hovered() && ui.input(|i| i.pointer.hover_pos().is_some_and(|pos| is_near_stack_playhead(pos, grid_origin_x, p, cur))) {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
    }
    let clamped_frame_at = |pos: egui::Pos2| {
        let cx = pos.x.clamp(scrub.vis_left, scrub.vis_right);
        (((cx - grid_origin_x) / p).floor() as isize).clamp(0, (len.saturating_sub(1)) as isize) as usize
    };
    if resp.drag_started() {
        *strip_drag = Some(StripDrag::Scrub);
    }
    if resp.dragged()
        && let Some(pos) = resp.interact_pointer_pos().or_else(|| ui.input(|i| i.pointer.interact_pos().or_else(|| i.pointer.latest_pos())))
    {
        out.stop = true;
        let scroll_x = (scrub.vis_left - grid_origin_x).max(0.0);
        let dt = ui.input(|i| i.unstable_dt);
        let (target, edge_sx) = timeline_ruler::scrub_frame_with_edge_scroll(timeline_ruler::ScrubEdgeParams {
            pointer_x: pos.x,
            vis_left: scrub.vis_left,
            vis_right: scrub.vis_right,
            scroll_x,
            max_scroll_x: scrub.max_scroll_x,
            pitch: p,
            duration: len,
            dt,
        });
        scrub.target = Some(target);
        if let Some(esx) = edge_sx {
            scrub.edge_scroll_x = Some(esx);
        }
    }
    if resp.drag_stopped() {
        if matches!(*strip_drag, Some(StripDrag::Scrub)) {
            *strip_drag = None;
        }
        if let Some(pos) = resp.interact_pointer_pos().or_else(|| ui.input(|i| i.pointer.interact_pos().or_else(|| i.pointer.latest_pos()))) {
            let target = clamped_frame_at(pos);
            out.stop = true;
            out.scrubbed_frame = Some(target);
            out.scrub_is_drag = false;
            if target != cur {
                out.actions.push(("timeline.setFrame", json!({ "frame": target })));
            }
        }
    }
    if resp.clicked()
        && let Some(pos) = resp.interact_pointer_pos().or_else(|| ui.input(|i| i.pointer.interact_pos().or_else(|| i.pointer.hover_pos())))
    {
        let target = clamped_frame_at(pos);
        out.stop = true;
        out.scrubbed_frame = Some(target);
        out.scrub_is_drag = false;
        if target != cur {
            out.actions.push(("timeline.setFrame", json!({ "frame": target })));
        }
        if active_layer != Some(row.id) {
            out.actions.push(("layer.select", json!({ "layer": row.id.0 })));
        }
    }
}

fn stack_video_layers_between(rows: &[StackRowInfo], a: LayerId, b: LayerId) -> Vec<LayerId> {
    let idx_a = rows.iter().position(|r| r.id == a);
    let idx_b = rows.iter().position(|r| r.id == b);
    let (Some(ia), Some(ib)) = (idx_a, idx_b) else {
        return rows.iter().filter(|r| r.id == b && r.is_selectable_frame_row()).map(|r| r.id).collect();
    };
    let (lo, hi) = (ia.min(ib), ia.max(ib));
    rows[lo..=hi].iter().filter(|r| r.is_selectable_frame_row()).map(|r| r.id).collect()
}

#[allow(clippy::too_many_arguments)]
fn handle_stack_cell_drag(
    ui: &egui::Ui,
    resp: &egui::Response,
    rows: &[StackRowInfo],
    vrows: &[StackVisualRow],
    row: &StackRowInfo,
    row_rect: Rect,
    cell_rect: Rect,
    grip_rect: Rect,
    grid_origin_x: f32,
    canvas_top: f32,
    p: f32,
    len: usize,
    at: usize,
    cur: usize,
    is_active_row: bool,
    v: Option<&VideoData>,
    selection: &mut TimelineSelection,
    selection_anchor: &mut Option<SelectionAnchor>,
    drag_base: &mut Option<TimelineSelection>,
    strip_drag: &mut Option<StripDrag>,
    scrub: &mut ScrubDragState,
    link_tracks: bool,
    out: &mut StripActions,
) {
    let cid = v.and_then(|video| video.cel_at(at)).unwrap_or(CelId::EMPTY);
    let is_block_tail = is_active_row && !cid.is_empty() && v.is_some_and(|video| at + 1 >= video.len() || video.cel_at(at + 1) != Some(cid));

    if is_block_tail && p >= 14.0 && resp.hovered() && ui.input(|i| i.pointer.hover_pos().is_some_and(|pos| grip_rect.contains(pos))) {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
    }
    if resp.drag_started() {
        let (mods, middle_down, press_pos) = ui.input(|i| {
            (
                i.modifiers,
                i.pointer.button_down(egui::PointerButton::Middle),
                i.pointer.press_origin().or_else(|| i.pointer.interact_pos()),
            )
        });
        let near_ph = press_pos.is_some_and(|pos| is_near_stack_playhead(pos, grid_origin_x, p, cur));
        if near_ph && !mods.shift && !middle_down {
            *strip_drag = Some(StripDrag::Scrub);
        } else if mods.shift && !middle_down {
            let anchor = selection_anchor.unwrap_or(SelectionAnchor { layer: row.id, frame: cur });
            *selection_anchor = Some(anchor);
            let additive = mods.ctrl || mods.command;
            *drag_base = additive.then(|| selection.clone());
            *strip_drag = Some(StripDrag::RangeSelect { anchor_layer: anchor.layer, anchor_frame: anchor.frame, additive });
        } else if is_active_row || middle_down || selection.contains_drawing(row.id, at) {
            start_cell_drag(
                ui,
                cell_rect,
                grip_rect,
                p,
                row.id,
                at,
                cur,
                cid,
                v,
                is_block_tail,
                false,
                selection,
                selection_anchor,
                drag_base,
                strip_drag,
            );
        } else {
            *strip_drag = Some(StripDrag::Scrub);
        }
    }
    if resp.dragged() {
        if let Some(StripDrag::RangeSelect { anchor_layer, anchor_frame, additive }) = *strip_drag {
            let pos = ui.input(|i| i.pointer.interact_pos().or_else(|| i.pointer.latest_pos())).unwrap_or(cell_rect.center());
            let hovered_f = (((pos.x - grid_origin_x) / p).floor() as isize).clamp(0, (len - 1) as isize) as usize;
            let hovered_r = layer_idx_at_clamped_y(vrows, pos.y - canvas_top);
            let target_layer = hovered_r
                .and_then(|idx| rows.get(idx))
                .filter(|r| r.is_selectable_frame_row())
                .map_or(row.id, |r| r.id);
            let layers = stack_video_layers_between(rows, anchor_layer, target_layer);
            let (lo, hi) = (anchor_frame.min(hovered_f), anchor_frame.max(hovered_f));
            if additive {
                if let Some(base) = drag_base.as_ref() {
                    *selection = base.clone();
                }
                selection.add_drawing_range(&layers, lo, hi);
            } else {
                selection.set_drawing_range(&layers, lo, hi);
            }
        } else if let Some(StripDrag::MoveSelection { grab_layer, grab_frame, delta, target_layer }) = strip_drag {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
            let pos = ui.input(|i| i.pointer.interact_pos().or_else(|| i.pointer.latest_pos())).unwrap_or(cell_rect.center());
            let hovered_f = (((pos.x - grid_origin_x) / p).floor() as isize).clamp(0, (len - 1) as isize) as usize;
            let min_f = selection.frame_bounds().map_or(*grab_frame, |(lo, _)| lo);
            let raw = hovered_f as i32 - *grab_frame as i32;
            *delta = raw.max(-(min_f as i32));
            let hovered_r = layer_idx_at_clamped_y(vrows, pos.y - canvas_top);
            let single_layer = match selection {
                TimelineSelection::Drawing(m) => m.len() <= 1,
                _ => true,
            };
            *target_layer = if single_layer {
                hovered_r
                    .and_then(|idx| rows.get(idx))
                    .filter(|r| r.is_video && !r.is_group && r.id != *grab_layer)
                    .map(|r| r.id)
            } else {
                None
            };
        } else {
            update_cell_drag(ui, cell_rect, row_rect, p, len, row.id, selection, drag_base.as_ref(), strip_drag, scrub);
        }
    }
    if resp.drag_stopped() {
        *drag_base = None;
        if let Some(finished) = strip_drag.take() {
            match finished {
                StripDrag::Scrub => {
                    let target = resp
                        .interact_pointer_pos()
                        .or_else(|| ui.input(|i| i.pointer.interact_pos().or_else(|| i.pointer.latest_pos())))
                        .map_or(cur, |pos| {
                            let cx = pos.x.clamp(scrub.vis_left, scrub.vis_right);
                            (((cx - grid_origin_x) / p).floor() as isize).clamp(0, (len.saturating_sub(1)) as isize) as usize
                        });
                    out.scrubbed_frame = Some(target);
                    out.scrub_is_drag = false;
                    if target != cur {
                        out.actions.push(("timeline.setFrame", json!({ "frame": target })));
                    }
                }
                StripDrag::Stretch { head, delta, .. } if delta != 0 => {
                    let clear_only = ui.input(|i| i.modifiers.alt);
                    out.stop = true;
                    out.actions.push(("animation.cel.stretch", json!({ "frame": head, "delta": delta, "clearOnly": clear_only, "linked": link_tracks })));
                }
                StripDrag::MoveSelection { grab_layer, delta, target_layer, .. }
                    if delta != 0 || target_layer.is_some_and(|tl_id| tl_id != grab_layer) =>
                {
                    out.stop = true;
                    let mode = if ui.input(|i| i.modifiers.alt) { "swap" } else { "insert" };
                    let targets = selection_targets_value(selection, Some(row.id), at);
                    let mut payload = json!({ "targets": targets, "delta": delta, "mode": mode });
                    if let Some(dst_id) = target_layer.filter(|&id| id != grab_layer) {
                        payload["targetLayer"] = json!(dst_id.0);
                        let new_frames: Vec<usize> = selection
                            .layer_frames(grab_layer)
                            .map(|fs| fs.iter().map(|&f| (f as i32 + delta).max(0) as usize).collect())
                            .unwrap_or_else(|| vec![(at as i32 + delta).max(0) as usize]);
                        selection.clear();
                        for nf in new_frames {
                            selection.add_drawing_range(&[dst_id], nf, nf);
                        }
                        out.actions.push(("animation.range.move", payload));
                        out.actions.push(("layer.select", json!({ "layer": dst_id.0 })));
                    } else {
                        shift_selection_frames(selection, delta);
                        out.actions.push(("animation.range.move", payload));
                    }
                }
                _ => {}
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_stack_cell_click(
    ui: &egui::Ui,
    resp: &egui::Response,
    rows: &[StackRowInfo],
    row: &StackRowInfo,
    at: usize,
    cur: usize,
    is_active_row: bool,
    selection: &mut TimelineSelection,
    selection_anchor: &mut Option<SelectionAnchor>,
    context_frame: &mut Option<usize>,
    motion_ui: &mut MotionRowUiState<'_>,
    out: &mut StripActions,
) {
    if resp.clicked() {
        *motion_ui.selected_keys = None;
        let mods = ui.input(|i| i.modifiers);
        if mods.shift && (mods.command || mods.ctrl) {
            let anchor = selection_anchor.unwrap_or(SelectionAnchor { layer: row.id, frame: cur });
            *selection_anchor = Some(anchor);
            let layers = stack_video_layers_between(rows, anchor.layer, row.id);
            selection.add_drawing_range(&layers, anchor.frame.min(at), anchor.frame.max(at));
        } else if mods.shift {
            let anchor = selection_anchor.unwrap_or(SelectionAnchor { layer: row.id, frame: cur });
            *selection_anchor = Some(anchor);
            let layers = stack_video_layers_between(rows, anchor.layer, row.id);
            selection.set_drawing_range(&layers, anchor.frame.min(at), anchor.frame.max(at));
        } else if mods.command || mods.ctrl {
            selection.toggle_drawing(row.id, at);
            *selection_anchor = Some(SelectionAnchor { layer: row.id, frame: at });
        } else {
            selection.set_single_drawing(row.id, at);
            *selection_anchor = Some(SelectionAnchor { layer: row.id, frame: at });
            out.stop = true;
            if at != cur {
                out.scrubbed_frame = Some(at);
                out.actions.push(("timeline.setFrame", json!({ "frame": at })));
            }
            if !is_active_row {
                out.actions.push(("layer.select", json!({ "layer": row.id.0 })));
            }
        }
    }
    if resp.secondary_clicked() {
        if !selection.contains_drawing(row.id, at) {
            selection.set_single_drawing(row.id, at);
            *selection_anchor = Some(SelectionAnchor { layer: row.id, frame: at });
        }
        *context_frame = Some(at);
        if !is_active_row {
            out.actions.push(("layer.select", json!({ "layer": row.id.0 })));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn interact_stack_static_row(
    ui: &mut egui::Ui,
    row: &StackRowInfo,
    vis_rect: Rect,
    grid_origin_x: f32,
    p: f32,
    len: usize,
    cur: usize,
    is_active_row: bool,
    strip_drag: &mut Option<StripDrag>,
    scrub: &mut ScrubDragState,
    out: &mut StripActions,
) {
    let resp = ui.interact(vis_rect, ui.make_persistent_id(("tl-stack-static-row", row.id.0)), Sense::click_and_drag());
    if resp.hovered() && ui.input(|i| i.pointer.hover_pos().is_some_and(|pos| is_near_stack_playhead(pos, grid_origin_x, p, cur))) {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
    }
    let clamped_frame_at = |pos: egui::Pos2| {
        let cx = pos.x.clamp(scrub.vis_left, scrub.vis_right);
        (((cx - grid_origin_x) / p).floor() as isize).clamp(0, (len.saturating_sub(1)) as isize) as usize
    };
    if resp.drag_started() {
        *strip_drag = Some(StripDrag::Scrub);
    }
    if resp.dragged()
        && let Some(pos) = resp.interact_pointer_pos().or_else(|| ui.input(|i| i.pointer.interact_pos().or_else(|| i.pointer.latest_pos())))
    {
        out.stop = true;
        let scroll_x = (scrub.vis_left - grid_origin_x).max(0.0);
        let dt = ui.input(|i| i.unstable_dt);
        let (target, edge_sx) = timeline_ruler::scrub_frame_with_edge_scroll(timeline_ruler::ScrubEdgeParams {
            pointer_x: pos.x,
            vis_left: scrub.vis_left,
            vis_right: scrub.vis_right,
            scroll_x,
            max_scroll_x: scrub.max_scroll_x,
            pitch: p,
            duration: len,
            dt,
        });
        scrub.target = Some(target);
        if let Some(esx) = edge_sx {
            scrub.edge_scroll_x = Some(esx);
        }
    }
    if resp.drag_stopped() {
        if matches!(*strip_drag, Some(StripDrag::Scrub)) {
            *strip_drag = None;
        }
        if let Some(pos) = resp.interact_pointer_pos().or_else(|| ui.input(|i| i.pointer.interact_pos().or_else(|| i.pointer.latest_pos()))) {
            let target = clamped_frame_at(pos);
            out.stop = true;
            out.scrubbed_frame = Some(target);
            out.scrub_is_drag = false;
            if target != cur {
                out.actions.push(("timeline.setFrame", json!({ "frame": target })));
            }
        }
    }
    if resp.clicked()
        && let Some(pos) = resp.interact_pointer_pos().or_else(|| ui.input(|i| i.pointer.interact_pos()))
    {
        let target = clamped_frame_at(pos);
        out.stop = true;
        out.scrubbed_frame = Some(target);
        out.scrub_is_drag = false;
        if target != cur {
            out.actions.push(("timeline.setFrame", json!({ "frame": target })));
        }
        if !is_active_row {
            out.actions.push(("layer.select", json!({ "layer": row.id.0 })));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn interact_stack_row_zoomed_out(
    ui: &mut egui::Ui,
    rows: &[StackRowInfo],
    vrows: &[StackVisualRow],
    row: &StackRowInfo,
    row_rect: Rect,
    vis_rect: Rect,
    grid_origin_x: f32,
    canvas_top: f32,
    p: f32,
    len: usize,
    cur: usize,
    is_active_row: bool,
    layer: Option<&Layer>,
    layer_locked: bool,
    v: Option<&VideoData>,
    work_cropped: bool,
    has_clip: bool,
    link_tracks: bool,
    selection: &mut TimelineSelection,
    selection_anchor: &mut Option<SelectionAnchor>,
    drag_base: &mut Option<TimelineSelection>,
    strip_drag: &mut Option<StripDrag>,
    context_frame: &mut Option<usize>,
    scrub: &mut ScrubDragState,
    motion_ui: &mut MotionRowUiState<'_>,
    out: &mut StripActions,
) {
    if vis_rect.width() <= 0.0 {
        return;
    }
    let resp = ui.interact(vis_rect, ui.make_persistent_id(("tl-stack-row-zo", row.id.0)), Sense::click_and_drag());
    if resp.hovered() && ui.input(|i| i.pointer.hover_pos().is_some_and(|pos| is_near_stack_playhead(pos, grid_origin_x, p, cur))) {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
    }
    let ptr = resp
        .interact_pointer_pos()
        .or_else(|| ui.input(|i| i.pointer.press_origin().or_else(|| i.pointer.interact_pos().or_else(|| i.pointer.latest_pos()))));
    let frame_at = |pos: egui::Pos2| (((pos.x - grid_origin_x) / p).floor() as isize).clamp(0, (len - 1) as isize) as usize;
    let at = ptr.map_or(cur, frame_at);
    let cell_rect = Rect::from_min_size(pos2(grid_origin_x + at as f32 * p, row_rect.top()), vec2(p.max(1.0), ROW_H));
    handle_stack_cell_drag(
        ui,
        &resp,
        rows,
        vrows,
        row,
        row_rect,
        cell_rect,
        cell_rect,
        grid_origin_x,
        canvas_top,
        p,
        len,
        at,
        cur,
        is_active_row,
        v,
        selection,
        selection_anchor,
        drag_base,
        strip_drag,
        scrub,
        link_tracks,
        out,
    );
    handle_stack_cell_click(ui, &resp, rows, row, at, cur, is_active_row, selection, selection_anchor, context_frame, motion_ui, out);
    if v.is_some() || row.is_keyframed_row() {
        let row_sel = selection.active_layer_frames(Some(row.id));
        let sel_sorted: Vec<usize> = row_sel.iter().copied().collect();
        let ctx_at = context_frame.unwrap_or(at);
        show_cell_context_menu(
            &resp,
            len,
            ctx_at,
            work_cropped,
            selection,
            Some(row.id),
            layer,
            layer_locked,
            v,
            &sel_sorted,
            has_clip,
            is_contiguous(&row_sel) && row_sel.len() >= 2,
            row_sel.first().copied().unwrap_or(ctx_at),
            row_sel.last().copied().unwrap_or(ctx_at),
            link_tracks,
            row.has_anim_fx,
            out,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn update_stack_row_hover_cursor(
    ui: &egui::Ui,
    vis_row_rect: Rect,
    row_top: f32,
    grid_origin_x: f32,
    p: f32,
    len: usize,
    cur: usize,
    is_active_row: bool,
    v: Option<&VideoData>,
    hovered: bool,
    strip_drag: Option<StripDrag>,
) {
    if strip_drag.is_some() {
        return;
    }
    let Some(hp) = ui.input(|i| i.pointer.hover_pos()) else {
        return;
    };
    if vis_row_rect.contains(hp) && is_near_stack_playhead(hp, grid_origin_x, p, cur) {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
        return;
    }
    if hovered && is_active_row && p >= 14.0 {
        let hat = (((hp.x - grid_origin_x) / p).floor() as isize).clamp(0, (len.saturating_sub(1)) as isize) as usize;
        let hcid = v.and_then(|video| video.cel_at(hat)).unwrap_or(CelId::EMPTY);
        let h_is_tail = !hcid.is_empty() && v.is_some_and(|video| hat + 1 >= video.len() || video.cel_at(hat + 1) != Some(hcid));
        let h_cell = Rect::from_min_size(pos2(grid_origin_x + hat as f32 * p, row_top), vec2(p, ROW_H));
        let h_grip = Rect::from_min_max(pos2((h_cell.right() - 6.0).max(h_cell.left()), h_cell.top() + 2.0), h_cell.max);
        if h_is_tail && h_grip.contains(hp) {
            ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn interact_precomp_row(
    ui: &mut egui::Ui,
    row: &StackRowInfo,
    pc: photocraft_doc::PreCompTiming,
    vis_rect: Rect,
    grid_origin_x: f32,
    p: f32,
    len: usize,
    cur: usize,
    is_active_row: bool,
    strip_drag: &mut Option<StripDrag>,
    scrub: &mut ScrubDragState,
    out: &mut StripActions,
) {
    let resp = ui.interact(vis_rect, ui.make_persistent_id(("tl-stack-precomp-row", row.id.0)), Sense::click_and_drag());
    if resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
    }
    if let Some(StripDrag::PreCompOffset { layer_id, mutated, .. }) = *strip_drag
        && layer_id == row.id
        && ui.input(|i| i.key_pressed(egui::Key::Escape))
    {
        if mutated {
            out.actions.push(("edit.undo", json!({})));
        }
        *strip_drag = None;
    }
    let clamped_frame_at = |pos: egui::Pos2| {
        let cx = pos.x.clamp(scrub.vis_left, scrub.vis_right);
        (((cx - grid_origin_x) / p).floor() as isize).clamp(0, (len.saturating_sub(1)) as isize) as usize
    };
    if resp.drag_started() {
        let press_pos = ui.input(|i| i.pointer.press_origin().or_else(|| i.pointer.interact_pos()));
        if press_pos.is_some_and(|pos| is_near_stack_playhead(pos, grid_origin_x, p, cur)) {
            *strip_drag = Some(StripDrag::Scrub);
        } else {
            let start_x = press_pos.map_or(vis_rect.left(), |pos| pos.x);
            *strip_drag = Some(StripDrag::PreCompOffset {
                layer_id: row.id,
                orig_offset: pc.start_offset,
                start_x,
                delta_frames: 0,
                last_applied_delta: 0,
                mutated: false,
            });
            out.stop = true;
        }
    }
    if resp.dragged() {
        let pos_opt = resp.interact_pointer_pos().or_else(|| ui.input(|i| i.pointer.interact_pos().or_else(|| i.pointer.latest_pos())));
        match strip_drag {
            Some(StripDrag::PreCompOffset { layer_id, orig_offset, start_x, delta_frames, last_applied_delta, mutated }) if *layer_id == row.id => {
                ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
                if let Some(pos) = pos_opt {
                    let new_delta = ((pos.x - *start_x) / p.max(1e-3)).round() as i32;
                    *delta_frames = new_delta;
                    if new_delta != *last_applied_delta {
                        *last_applied_delta = new_delta;
                        *mutated = true;
                        let new_offset = orig_offset.saturating_add(new_delta).clamp(-100_000, 100_000);
                        out.stop = true;
                        out.actions.push((
                            "layer.smartObjects.setPreCompTiming",
                            json!({ "layer": layer_id.0, "startOffset": new_offset, "coalesce": true }),
                        ));
                    }
                }
            }
            Some(StripDrag::Scrub) => {
                if let Some(pos) = pos_opt {
                    out.stop = true;
                    let scroll_x = (scrub.vis_left - grid_origin_x).max(0.0);
                    let dt = ui.input(|i| i.unstable_dt);
                    let (target, edge_sx) = timeline_ruler::scrub_frame_with_edge_scroll(timeline_ruler::ScrubEdgeParams {
                        pointer_x: pos.x,
                        vis_left: scrub.vis_left,
                        vis_right: scrub.vis_right,
                        scroll_x,
                        max_scroll_x: scrub.max_scroll_x,
                        pitch: p,
                        duration: len,
                        dt,
                    });
                    scrub.target = Some(target);
                    if let Some(esx) = edge_sx {
                        scrub.edge_scroll_x = Some(esx);
                    }
                }
            }
            _ => {}
        }
    }
    if resp.drag_stopped() {
        match strip_drag.take() {
            Some(StripDrag::PreCompOffset { layer_id, orig_offset, delta_frames, last_applied_delta, .. })
                if layer_id == row.id && delta_frames != last_applied_delta =>
            {
                let new_offset = orig_offset.saturating_add(delta_frames).clamp(-100_000, 100_000);
                out.stop = true;
                out.actions.push((
                    "layer.smartObjects.setPreCompTiming",
                    json!({ "layer": layer_id.0, "startOffset": new_offset, "coalesce": true }),
                ));
            }
            Some(StripDrag::Scrub) => {
                if let Some(pos) = resp.interact_pointer_pos().or_else(|| ui.input(|i| i.pointer.interact_pos().or_else(|| i.pointer.latest_pos()))) {
                    let target = clamped_frame_at(pos);
                    out.stop = true;
                    out.scrubbed_frame = Some(target);
                    out.scrub_is_drag = false;
                    if target != cur {
                        out.actions.push(("timeline.setFrame", json!({ "frame": target })));
                    }
                }
            }
            _ => {}
        }
    }
    if resp.clicked()
        && let Some(pos) = resp.interact_pointer_pos().or_else(|| ui.input(|i| i.pointer.interact_pos()))
    {
        let target = clamped_frame_at(pos);
        out.stop = true;
        out.scrubbed_frame = Some(target);
        out.scrub_is_drag = false;
        if target != cur {
            out.actions.push(("timeline.setFrame", json!({ "frame": target })));
        }
        if !is_active_row {
            out.actions.push(("layer.select", json!({ "layer": row.id.0 })));
        }
    }
    resp.context_menu(|ui| {
        ui.set_min_width(185.0);
        show_precomp_context_items(ui, row.id, pc, out);
    });
}

#[allow(clippy::too_many_arguments)]
fn interact_stack_row(
    ui: &mut egui::Ui,
    rows: &[StackRowInfo],
    vrows: &[StackVisualRow],
    row: &StackRowInfo,
    row_rect: Rect,
    grid_origin_x: f32,
    canvas_top: f32,
    p: f32,
    len: usize,
    cur: usize,
    first_vis: usize,
    last_vis: usize,
    active_layer: Option<LayerId>,
    layer: Option<&Layer>,
    layer_locked: bool,
    v: Option<&VideoData>,
    precomp: Option<photocraft_doc::PreCompTiming>,
    work_cropped: bool,
    has_clip: bool,
    link_tracks: bool,
    selection: &mut TimelineSelection,
    selection_anchor: &mut Option<SelectionAnchor>,
    drag_base: &mut Option<TimelineSelection>,
    strip_drag: &mut Option<StripDrag>,
    context_frame: &mut Option<usize>,
    scrub: &mut ScrubDragState,
    motion_ui: &mut MotionRowUiState<'_>,
    out: &mut StripActions,
) {
    if row.is_group {
        interact_group_summary_row(ui, row, row_rect, grid_origin_x, p, len, cur, active_layer, strip_drag, scrub, out);
        return;
    }
    let is_active_row = active_layer == Some(row.id);
    let vis_x0 = grid_origin_x + first_vis as f32 * p;
    let vis_x1 = (grid_origin_x + (last_vis + 1) as f32 * p).max(vis_x0 + 1.0);
    let vis_row_rect = Rect::from_min_max(pos2(vis_x0, row_rect.top()), pos2(vis_x1, row_rect.bottom()));

    if let Some(pc) = precomp.filter(|_| row.is_precomp) {
        interact_precomp_row(ui, row, pc, vis_row_rect, grid_origin_x, p, len, cur, is_active_row, strip_drag, scrub, out);
        return;
    }
    if !row.is_selectable_frame_row() {
        interact_stack_static_row(ui, row, vis_row_rect, grid_origin_x, p, len, cur, is_active_row, strip_drag, scrub, out);
        return;
    }
    if p < 4.0 {
        interact_stack_row_zoomed_out(
            ui, rows, vrows, row, row_rect, vis_row_rect, grid_origin_x, canvas_top, p, len, cur, is_active_row, layer, layer_locked, v,
            work_cropped, has_clip, link_tracks, selection, selection_anchor, drag_base, strip_drag, context_frame, scrub, motion_ui, out,
        );
        return;
    }

    let resp = ui.interact(vis_row_rect, ui.make_persistent_id(("tl-stack-row", row.id.0)), Sense::click_and_drag());
    update_stack_row_hover_cursor(ui, vis_row_rect, row_rect.top(), grid_origin_x, p, len, cur, is_active_row, v, resp.hovered(), *strip_drag);

    let frame_at_x = |x: f32| (((x - grid_origin_x) / p).floor() as isize).clamp(0, (len.saturating_sub(1)) as isize) as usize;
    let ptr = ui
        .input(|i| i.pointer.press_origin())
        .or_else(|| resp.interact_pointer_pos())
        .or_else(|| ui.input(|i| i.pointer.interact_pos().or_else(|| i.pointer.latest_pos())));
    let at = ptr.map_or(cur, |pos| frame_at_x(pos.x));
    let cell_rect = Rect::from_min_size(pos2(grid_origin_x + at as f32 * p, row_rect.top()), vec2(p, ROW_H));
    let grip_rect = if p >= 14.0 {
        Rect::from_min_max(pos2((cell_rect.right() - 6.0).max(cell_rect.left()), cell_rect.top() + 2.0), cell_rect.max)
    } else {
        cell_rect
    };
    let row_name = row.name.clone();
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, format!("{row_name} frame {}", at + 1)));
    let resp = if resp.hovered()
        && let Some(hp) = ui.input(|i| i.pointer.hover_pos())
        && let Some(echo_tip) = v.and_then(|video| live_loop_echo_tooltip(video, frame_at_x(hp.x)))
    {
        resp.on_hover_text(echo_tip)
    } else {
        resp
    };

    handle_stack_cell_drag(
        ui,
        &resp,
        rows,
        vrows,
        row,
        row_rect,
        cell_rect,
        grip_rect,
        grid_origin_x,
        canvas_top,
        p,
        len,
        at,
        cur,
        is_active_row,
        v,
        selection,
        selection_anchor,
        drag_base,
        strip_drag,
        scrub,
        link_tracks,
        out,
    );
    handle_stack_cell_click(ui, &resp, rows, row, at, cur, is_active_row, selection, selection_anchor, context_frame, motion_ui, out);

    if v.is_some() || row.is_keyframed_row() {
        let row_sel = selection.active_layer_frames(Some(row.id));
        let sel_sorted: Vec<usize> = row_sel.iter().copied().collect();
        let ctx_at = context_frame.unwrap_or(at);
        show_cell_context_menu(
            &resp,
            len,
            ctx_at,
            work_cropped,
            selection,
            Some(row.id),
            layer,
            layer_locked,
            v,
            &sel_sorted,
            has_clip,
            is_contiguous(&row_sel) && row_sel.len() >= 2,
            row_sel.first().copied().unwrap_or(ctx_at),
            row_sel.last().copied().unwrap_or(ctx_at),
            link_tracks,
            row.has_anim_fx,
            out,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_stack_wheel(
    ui: &mut egui::Ui,
    outer_rect: Rect,
    ruler_rect: Rect,
    body_rect: Rect,
    grid_w: f32,
    body_h: f32,
    len: usize,
    total_tracks_h: f32,
    pitch: &mut f32,
    stack_scroll: egui::Vec2,
    allow_vertical: bool,
    out: &mut StripActions,
) -> (Option<f32>, Option<f32>) {
    let max_sx = ((len as f32 * *pitch) - grid_w).max(0.0);
    let cur_sx = timeline_ruler::clamp_render_scroll_x(stack_scroll.x, max_sx);
    let (zoom_consumed, zoom_sx) = consume_ctrl_wheel_zoom(ui, outer_rect, pitch, cur_sx, ruler_rect.left());
    if zoom_consumed {
        if let Some(new_sx) = zoom_sx {
            out.zoom_scroll_applied = true;
            out.scroll_changed_by_user = true;
            let new_max_sx = ((len as f32 * *pitch) - grid_w).max(0.0);
            return (Some(new_sx.clamp(0.0, new_max_sx)), None);
        }
        return (None, None);
    }
    let Some(pos) = ui.input(|i| i.pointer.hover_pos()) else {
        return (None, None);
    };
    if !outer_rect.contains(pos) {
        return (None, None);
    }
    let shift_or_alt = ui.input(|i| i.modifiers.shift || i.modifiers.alt);
    let over_ruler = ruler_rect.contains(pos);
    let over_body = body_rect.contains(pos);

    if (shift_or_alt || over_ruler) && (allow_vertical || !ui.input(|i| i.modifiers.alt && !i.modifiers.shift)) {
        let wheel = ui.input_mut(|i| {
            let mut total = 0.0f32;
            for ev in &i.events {
                if let egui::Event::MouseWheel { unit, delta, .. } = ev {
                    let scale = match unit {
                        egui::MouseWheelUnit::Line => 120.0,
                        egui::MouseWheelUnit::Page => 480.0,
                        egui::MouseWheelUnit::Point => 2.5,
                    };
                    total += (delta.y + delta.x) * scale;
                }
            }
            if total.abs() > 0.0 {
                i.smooth_scroll_delta = egui::Vec2::ZERO;
            }
            total
        });
        if wheel.abs() > 0.0 {
            out.scroll_changed_by_user = true;
            return (Some((cur_sx - wheel).clamp(0.0, max_sx)), None);
        }
        return (None, None);
    }

    if !allow_vertical || !over_body {
        return (None, None);
    }

    let (wx, wy) = ui.input_mut(|i| {
        let mut dx = 0.0f32;
        let mut dy = 0.0f32;
        for ev in &i.events {
            if let egui::Event::MouseWheel { unit, delta, .. } = ev {
                let scale_x = match unit {
                    egui::MouseWheelUnit::Line => 120.0,
                    egui::MouseWheelUnit::Page => 480.0,
                    egui::MouseWheelUnit::Point => 2.5,
                };
                let scale_y = match unit {
                    egui::MouseWheelUnit::Line => 48.0,
                    egui::MouseWheelUnit::Page => body_h.max(120.0),
                    egui::MouseWheelUnit::Point => 1.5,
                };
                dx += delta.x * scale_x;
                dy += delta.y * scale_y;
            }
        }
        if dx.abs() > 0.0 || dy.abs() > 0.0 {
            i.smooth_scroll_delta = egui::Vec2::ZERO;
        }
        (dx, dy)
    });
    let max_sy = (total_tracks_h - body_h).max(0.0);
    let hx = (wx.abs() > 0.0).then(|| (cur_sx - wx).clamp(0.0, max_sx));
    if hx.is_some() {
        out.scroll_changed_by_user = true;
    }
    let vy = (wy.abs() > 0.0).then(|| (stack_scroll.y - wy).clamp(0.0, max_sy));
    (hx, vy)
}

fn render_stack_corner(ui: &mut egui::Ui, t: &Tokens, corner_rect: Rect, names_collapsed: bool, count: usize, out: &mut StripActions) {
    ui.painter().rect_filled(corner_rect, egui::CornerRadius::ZERO, t.chrome);
    let collapse_tip = if names_collapsed { tl!("Expand track names") } else { tl!("Collapse track names") };
    let btn_rect = Rect::from_min_size(corner_rect.min + vec2(3.0, 1.0), vec2(20.0, RULER_H - 2.0));
    let resp = ui.interact(btn_rect, ui.make_persistent_id("tl-stack-collapse"), Sense::click()).on_hover_text(collapse_tip);
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, tl!("Toggle track names")));
    crate::icons::paint(ui, btn_rect, "panel-left", 11.0, if resp.hovered() { t.text } else { t.icon });
    if resp.clicked() {
        out.toggle_names_collapsed = true;
    }
    if !names_collapsed {
        ui.painter().text(
            pos2(corner_rect.right() - 6.0, corner_rect.center().y),
            egui::Align2::RIGHT_CENTER,
            format!("{count}L"),
            egui::FontId::monospace(9.5),
            t.text_dim,
        );
    }
    ui.painter().line_segment([corner_rect.left_bottom(), corner_rect.right_bottom()], Stroke::new(1.0, t.card_border));
}

#[allow(clippy::too_many_arguments)]
fn handle_stack_empty_bg_click(
    ui: &egui::Ui,
    canvas_rect: Rect,
    used_w: f32,
    used_h: f32,
    selection: &mut TimelineSelection,
    selection_anchor: &mut Option<SelectionAnchor>,
    drag_base: &mut Option<TimelineSelection>,
    motion_ui: &mut MotionRowUiState<'_>,
) {
    if canvas_rect.width() > used_w + 1.0 {
        let bg_right = Rect::from_min_max(
            pos2(canvas_rect.left() + used_w, canvas_rect.top()),
            pos2(canvas_rect.right(), canvas_rect.top() + used_h.min(canvas_rect.height())),
        );
        if bg_right.height() > 0.0 && ui.interact(bg_right, ui.make_persistent_id("tl-stack-empty-right"), Sense::click()).clicked() {
            selection.clear();
            *selection_anchor = None;
            *drag_base = None;
            *motion_ui.selected_keys = None;
        }
    }
    if canvas_rect.height() > used_h + 1.0 {
        let bg_bottom = Rect::from_min_max(pos2(canvas_rect.left(), canvas_rect.top() + used_h), canvas_rect.max);
        if ui.interact(bg_bottom, ui.make_persistent_id("tl-stack-empty-bottom"), Sense::click()).clicked() {
            selection.clear();
            *selection_anchor = None;
            *drag_base = None;
            *motion_ui.selected_keys = None;
        }
    }
}

fn resolve_pinned_active_layer(doc: &Document, active_layer: Option<LayerId>) -> Option<StackRowInfo> {
    let pick = active_layer
        .and_then(|id| doc.layer(id))
        .filter(|l| l.video.is_some())
        .or_else(|| doc.walk().into_iter().rev().find(|(_, _, l)| l.video.is_some()).map(|(_, _, l)| l))?;
    let has_motion_keys = pick.anim_motion.as_deref().is_some_and(photocraft_doc::motion::LayerMotion::has_any_keys);
    let has_puppet_keys = pick.anim_puppet.as_deref().is_some_and(photocraft_doc::LayerPuppet::has_any_keys);
    let motion_enabled = pick.anim_motion.as_deref().is_some_and(|m| m.enabled);
    Some(StackRowInfo {
        id: pick.id,
        name: pick.name.clone(),
        visible: pick.visible,
        is_video: true,
        is_precomp: false,
        is_group: false,
        has_anim_fx: pick.anim_fx.is_some(),
        has_motion_keys,
        has_puppet_keys,
        motion_enabled,
        depth: 0,
        collapsed: false,
        descendant_video_ids: Vec::new(),
    })
}

#[allow(clippy::too_many_arguments)]
fn render_pinned_active_layer_strip(
    app: &PhotocraftApp,
    ui: &mut egui::Ui,
    t: &Tokens,
    doc: &Document,
    row: &StackRowInfo,
    left_rect: Rect,
    track_rect: Rect,
    ruler_scroll: &mut StackRulerScroll<'_>,
    p: f32,
    fps: f32,
    len: usize,
    cur: usize,
    first_vis: usize,
    last_vis: usize,
    names_collapsed: bool,
    selection: &TimelineSelection,
    strip_drag: &mut Option<StripDrag>,
    out: &mut StripActions,
) {
    ui.scope_builder(egui::UiBuilder::new().max_rect(left_rect), |ui| {
        ui.painter().rect_filled(left_rect.shrink2(vec2(0.0, 0.5)), egui::CornerRadius::ZERO, t.accent_soft);
        ui.painter().rect_filled(Rect::from_min_size(left_rect.min, vec2(3.0, ROW_H)), egui::CornerRadius::ZERO, t.accent);
        ui.painter().line_segment([left_rect.left_bottom(), left_rect.right_bottom()], Stroke::new(1.0, t.card_border));
        let pin_rect = Rect::from_min_size(pos2(left_rect.left() + 5.0, left_rect.top() + 3.0), vec2(14.0, 20.0));
        crate::icons::paint(ui, pin_rect, "pin", 11.0, t.accent);
        if !names_collapsed {
            let eye_rect = Rect::from_min_size(pos2(pin_rect.right() + 2.0, left_rect.top() + 3.0), vec2(16.0, 20.0));
            render_left_header_eye(ui, t, app, eye_rect, row, cur, selection, out);
            let txt_rect = Rect::from_min_max(pos2(eye_rect.right() + 3.0, left_rect.top()), pos2(left_rect.right() - 4.0, left_rect.bottom()));
            ui.painter().with_clip_rect(txt_rect).text(
                pos2(txt_rect.left(), left_rect.center().y),
                egui::Align2::LEFT_CENTER,
                &row.name,
                egui::FontId::proportional(11.0),
                t.accent_text,
            );
        }
    });

    ui.scope_builder(egui::UiBuilder::new().max_rect(track_rect), |ui| {
        let cur_sx = timeline_ruler::clamp_render_scroll_x(*ruler_scroll.scroll_x, ruler_scroll.max_sx);
        let content_x0 = track_rect.left() - cur_sx;
        let full_row_rect = Rect::from_min_size(pos2(content_x0, track_rect.top()), vec2(len as f32 * p, ROW_H));
        let v = doc.layer(row.id).and_then(|l| l.video.as_ref());
        let (d_start, d_end) = expand_draw_bounds(v, first_vis, last_vis, len);
        let clipped = ui.painter().with_clip_rect(track_rect);
        clipped.rect_filled(track_rect, egui::CornerRadius::ZERO, t.chrome);
        paint_stack_row_cells(&clipped, t, doc, row, full_row_rect, p, fps, len, v, first_vis, last_vis, d_start, d_end, cur, true, selection, None, None);
        clipped.line_segment([track_rect.left_bottom(), track_rect.right_bottom()], Stroke::new(1.0, t.card_border));
        if (first_vis..=last_vis).contains(&cur) {
            let ph_x = content_x0 + (cur as f32 + 0.5) * p;
            clipped.line_segment([pos2(ph_x, track_rect.top()), pos2(ph_x, track_rect.bottom())], Stroke::new(1.5, playhead_color(t)));
        }
        let resp = ui.interact(track_rect, ui.make_persistent_id(("tl-pinned-active", row.id.0)), Sense::click_and_drag());
        if resp.drag_started() || resp.dragged() {
            *strip_drag = Some(StripDrag::Scrub);
        }
        if (resp.is_pointer_button_down_on() || resp.clicked() || resp.dragged())
            && let Some(pos) = resp.interact_pointer_pos().or_else(|| ui.input(|i| i.pointer.interact_pos().or_else(|| i.pointer.latest_pos())))
        {
            if app.ui.timeline.playing {
                out.stop = true;
            }
            let is_drag = resp.dragged() || !resp.clicked();
            let target = stack_scrub_with_edge(
                ui,
                StackScrubArgs { vis_rect: track_rect, pos, p, len, allow_edge_scroll: is_drag },
                ruler_scroll,
                out,
            );
            if target != cur {
                out.scrubbed_frame = Some(target);
                out.scrub_is_drag = is_drag;
                out.actions.push(("timeline.setFrame", json!({ "frame": target })));
            } else if resp.clicked() {
                out.scrubbed_frame = Some(target);
                out.scrub_is_drag = false;
            }
        }
        if resp.drag_stopped() {
            if matches!(*strip_drag, Some(StripDrag::Scrub)) {
                *strip_drag = None;
            }
            let target = resp
                .interact_pointer_pos()
                .or_else(|| ui.input(|i| i.pointer.interact_pos().or_else(|| i.pointer.latest_pos())))
                .map_or(cur, |pos| {
                    stack_scrub_with_edge(
                        ui,
                        StackScrubArgs { vis_rect: track_rect, pos, p, len, allow_edge_scroll: false },
                        ruler_scroll,
                        out,
                    )
                });
            if app.ui.timeline.playing {
                out.stop = true;
            }
            out.scrubbed_frame = Some(target);
            out.scrub_is_drag = false;
            if target != cur {
                out.actions.push(("timeline.setFrame", json!({ "frame": target })));
            }
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn render_camera_section(
    ui: &mut egui::Ui,
    t: &Tokens,
    doc: &Document,
    tl: &Timeline,
    left_rect: Rect,
    track_rect: Rect,
    scroll_x: f32,
    p: f32,
    visible_frames: (usize, usize),
    len: usize,
    cur: usize,
    names_collapsed: bool,
    selection: &mut TimelineSelection,
    cam_ui: &mut CameraUiState<'_>,
    out: &mut StripActions,
) {
    if let Some(cam) = crate::canvas::camera_overlay::active_camera_for_edit(doc).or(tl.camera.as_ref()) {
        let mut cam_res = CameraMenuResult::default();
        ui.scope_builder(egui::UiBuilder::new().max_rect(left_rect), |ui| {
            paint_camera_stack_header(ui, t, left_rect, cam, names_collapsed, &mut cam_res);
        });
        ui.scope_builder(egui::UiBuilder::new().max_rect(track_rect), |ui| {
            let content_x0 = track_rect.left() - scroll_x;
            paint_camera_track_row(
                ui,
                t,
                cam,
                track_rect,
                content_x0,
                p,
                visible_frames.0,
                visible_frames.1,
                len,
                cur,
                "stack",
                selection,
                cam_ui,
                &mut cam_res,
            );
            if (visible_frames.0..=visible_frames.1).contains(&cur) {
                let ph_x = content_x0 + (cur as f32 + 0.5) * p;
                ui.painter().with_clip_rect(track_rect).line_segment([pos2(ph_x, track_rect.top()), pos2(ph_x, track_rect.bottom())], Stroke::new(1.5, playhead_color(t)));
            }
        });
        out.merge_camera(cam_res);
    } else {
        ui.scope_builder(egui::UiBuilder::new().max_rect(left_rect.union(track_rect)), |ui| {
            ui.horizontal(|ui| {
                ui.add_space(8.0);
                ui.weak("2D Camera is not enabled yet.");
                if crate::widgets::secondary_button(ui, "Enable 2D Camera", 0.0).clicked() {
                    out.stop = true;
                    out.actions.push(("animation.camera.enable", json!({ "enabled": true })));
                }
            });
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn render_audio_tracks_section(
    ui: &mut egui::Ui,
    t: &Tokens,
    tl: &Timeline,
    audio_opt: Option<&photocraft_doc::AudioTimeline>,
    tracks: &[&photocraft_doc::AudioTrack],
    header_w: f32,
    outer_rect: Rect,
    top_y: f32,
    scroll_x: f32,
    p: f32,
    len: usize,
    cur: usize,
    visible_frames: (usize, usize),
    names_collapsed: bool,
    audio_ui: &mut AudioUiState<'_>,
    selection: &mut TimelineSelection,
    out: &mut StripActions,
) {
    audio_ui.track_rects.clear();
    audio_ui.new_track_drop_rect = None;
    let Some(audio) = audio_opt.filter(|_| !tracks.is_empty()) else {
        let row_rect = Rect::from_min_size(pos2(outer_rect.left(), top_y), vec2(outer_rect.width(), AUDIO_ROW_H));
        ui.scope_builder(egui::UiBuilder::new().max_rect(row_rect), |ui| {
            ui.horizontal(|ui| {
                ui.add_space(8.0);
                ui.weak("No audio imported yet.");
                if crate::widgets::secondary_button(ui, "Import Audio...", 0.0).clicked() {
                    out.stop = true;
                    out.open_audio_import = true;
                }
            });
        });
        return;
    };

    let mut aud_res = AudioMenuResult::default();
    let live_h = audio_track_live_height_preview(ui.ctx(), audio_ui.source);
    let mut tracks_union: Option<Rect> = None;
    let mut lane_rects: Vec<(usize, Rect, Rect)> = Vec::with_capacity(tracks.len());
    let mut y_acc = top_y;
    for (idx, track) in tracks.iter().enumerate() {
        let row_h = effective_audio_track_height(track, live_h, None);
        let left_rect = Rect::from_min_size(pos2(outer_rect.left(), y_acc), vec2(header_w, row_h));
        let track_rect = Rect::from_min_size(pos2(outer_rect.left() + header_w, y_acc), vec2((outer_rect.width() - header_w).max(1.0), row_h));
        audio_ui.track_rects.push((track.id, track_rect));
        tracks_union = Some(match tracks_union {
            Some(r) => r.union(track_rect),
            None => track_rect,
        });
        lane_rects.push((idx, left_rect, track_rect));
        y_acc += row_h;
    }
    let show_drop_zone = audio_ui
        .clip_drag
        .as_ref()
        .is_some_and(|d| d.source() == audio_ui.source && matches!(d, AudioClipDrag::Move { .. }));
    let drop_left_rect = if show_drop_zone {
        let drop_y = y_acc;
        let dl = Rect::from_min_size(pos2(outer_rect.left(), drop_y), vec2(header_w, AUDIO_DROP_ZONE_H));
        let dr = Rect::from_min_size(pos2(outer_rect.left() + header_w, drop_y), vec2((outer_rect.width() - header_w).max(1.0), AUDIO_DROP_ZONE_H));
        audio_ui.new_track_drop_rect = Some(dr);
        tracks_union = Some(match tracks_union {
            Some(r) => r.union(dr),
            None => dr,
        });
        Some((dl, dr))
    } else {
        None
    };
    for (idx, left_rect, track_rect) in lane_rects {
        let track = tracks[idx];
        ui.scope_builder(egui::UiBuilder::new().max_rect(left_rect), |ui| {
            paint_audio_stack_header(ui, t, left_rect, track, audio, names_collapsed, audio_ui, &mut aud_res);
        });
        ui.scope_builder(egui::UiBuilder::new().max_rect(track_rect), |ui| {
            let content_x0 = track_rect.left() - scroll_x;
            paint_audio_track_row(ui, t, tl, audio, track, track_rect, content_x0, p, len, cur, "stack", audio_ui, selection, false, &mut aud_res);
            if (visible_frames.0..=visible_frames.1).contains(&cur) {
                let ph_x = content_x0 + (cur as f32 + 0.5) * p;
                ui.painter().with_clip_rect(track_rect).line_segment([pos2(ph_x, track_rect.top()), pos2(ph_x, track_rect.bottom())], Stroke::new(1.5, playhead_color(t)));
            }
        });
    }
    if let Some((dl, dr)) = drop_left_rect {
        let active = audio_ui
            .clip_drag
            .as_ref()
            .is_some_and(|d| d.source() == audio_ui.source && matches!(d, AudioClipDrag::Move { create_new_track: true, .. }));
        ui.painter().rect_filled(dl, egui::CornerRadius::ZERO, t.chrome.gamma_multiply(0.85));
        ui.painter().line_segment([dl.left_bottom(), dl.right_bottom()], Stroke::new(1.0, t.card_border));
        paint_new_track_drop_zone(ui.painter(), t, dr, active);
    }
    if let Some(bounds) = tracks_union {
        let content_x0 = outer_rect.left() + header_w - scroll_x;
        let px_per_sec = f64::from(tl.fps.max(1e-3)) * f64::from(p);
        paint_audio_drag_overlay(ui.painter(), t, audio_ui, content_x0, px_per_sec, bounds);
    }
    if aud_res.stop {
        out.stop = true;
    }
    if let Some(sf) = aud_res.scrubbed_frame {
        out.scrubbed_frame = Some(sf);
        out.scrub_is_drag = aud_res.scrub_is_drag;
    }
    if aud_res.open_import_dialog {
        out.open_audio_import = true;
    }
    if aud_res.open_add_track_dialog {
        out.open_audio_add_track = true;
    }
    if aud_res.open_import_on_track.is_some() {
        out.open_audio_import_on_track = aud_res.open_import_on_track;
    }
    if aud_res.move_clips_to_new_track.is_some() {
        out.move_clips_to_new_track = aud_res.move_clips_to_new_track;
    }
    out.actions.extend(aud_res.actions);
}

#[allow(clippy::too_many_arguments)]
fn paint_stack_move_selection_ghosts(
    painter: &egui::Painter,
    t: &Tokens,
    rows: &[StackRowInfo],
    vrows: &[StackVisualRow],
    vis_vrows: Option<(usize, usize)>,
    canvas_rect: Rect,
    p: f32,
    selection: &TimelineSelection,
    strip_drag: Option<StripDrag>,
) {
    let Some(StripDrag::MoveSelection { grab_layer, delta, target_layer, .. }) = strip_drag else {
        return;
    };
    let Some((first_vr, last_vr)) = vis_vrows else {
        return;
    };
    if let Some(dst_id) = target_layer.filter(|&id| id != grab_layer) {
        if let Some(src_frames) = selection.layer_frames(grab_layer) {
            for vr_idx in first_vr..=last_vr {
                let Some(vr) = vrows.get(vr_idx) else { continue };
                let StackVisualRowKind::Layer(r_idx) = vr.kind else { continue };
                if rows.get(r_idx).is_some_and(|r| r.id == dst_id) {
                    let y0 = canvas_rect.top() + vr.y_top;
                    paint_move_ghosts(painter, t, canvas_rect.left(), [y0 + 1.5, y0 + vr.height - 1.5], p, src_frames, delta);
                    break;
                }
            }
        }
    } else {
        for vr_idx in first_vr..=last_vr {
            let Some(vr) = vrows.get(vr_idx) else { continue };
            let StackVisualRowKind::Layer(r_idx) = vr.kind else { continue };
            let Some(row) = rows.get(r_idx) else { continue };
            let Some(row_frames) = selection.layer_frames(row.id) else { continue };
            let y0 = canvas_rect.top() + vr.y_top;
            paint_move_ghosts(painter, t, canvas_rect.left(), [y0 + 1.5, y0 + vr.height - 1.5], p, row_frames, delta);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_stack_grid_rows(
    ui: &mut egui::Ui,
    t: &Tokens,
    doc: &Document,
    tl: &Timeline,
    rows: &[StackRowInfo],
    vrows: &[StackVisualRow],
    vis_vrows: Option<(usize, usize)>,
    total_layers_h: f32,
    canvas_rect: Rect,
    vis_x_range: (f32, f32),
    content_w: f32,
    p: f32,
    len: usize,
    cur: usize,
    first_vis: usize,
    last_vis: usize,
    active_layer: Option<LayerId>,
    has_clip: bool,
    link_tracks: bool,
    active_stretch: Option<(usize, i32)>,
    selection: &mut TimelineSelection,
    selection_anchor: &mut Option<SelectionAnchor>,
    drag_base: &mut Option<TimelineSelection>,
    strip_drag: &mut Option<StripDrag>,
    context_frame: &mut Option<usize>,
    scrub: &mut ScrubDragState,
    motion_ui: &mut MotionRowUiState<'_>,
    out: &mut StripActions,
) {
    let active_precomp_drag = match *strip_drag {
        Some(StripDrag::PreCompOffset { layer_id, orig_offset, delta_frames, .. }) => {
            Some((layer_id, orig_offset.saturating_add(delta_frames)))
        }
        _ => None,
    };
    if let Some((first_vr, last_vr)) = vis_vrows {
        for vr_idx in first_vr..=last_vr {
            let Some(vr) = vrows.get(vr_idx) else { continue };
            let row_rect = Rect::from_min_size(pos2(canvas_rect.left(), canvas_rect.top() + vr.y_top), vec2(content_w, vr.height));
            match vr.kind {
                StackVisualRowKind::Layer(r_idx) => {
                    let Some(row) = rows.get(r_idx) else { continue };
                    let layer = doc.layer(row.id);
                    let locks = doc.effective_locks(row.id);
                    let layer_locked = locks.all || locks.pixels;
                    let v = layer.and_then(|l| l.video.as_ref());
                    let precomp = layer.and_then(|l| match &l.content {
                        LayerContent::Smart(sm) => sm.precomp,
                        _ => None,
                    });
                    let (d_start, d_end) = expand_draw_bounds(v, first_vis, last_vis, len);
                    let is_active_row = active_layer == Some(row.id);
                    paint_stack_row_cells(ui.painter(), t, doc, row, row_rect, p, tl.fps, len, v, first_vis, last_vis, d_start, d_end, cur, is_active_row, selection, active_stretch, active_precomp_drag);
                    interact_stack_row(
                        ui,
                        rows,
                        vrows,
                        row,
                        row_rect,
                        canvas_rect.left(),
                        canvas_rect.top(),
                        p,
                        len,
                        cur,
                        first_vis,
                        last_vis,
                        active_layer,
                        layer,
                        layer_locked,
                        v,
                        precomp,
                        tl.work_start > 0 || tl.work_end < tl.duration,
                        has_clip,
                        link_tracks,
                        selection,
                        selection_anchor,
                        drag_base,
                        strip_drag,
                        context_frame,
                        scrub,
                        motion_ui,
                        out,
                    );
                }
                StackVisualRowKind::MotionSubRow(r_idx) => {
                    let Some(row) = rows.get(r_idx) else { continue };
                    let Some(layer) = doc.layer(row.id) else { continue };
                    let Some(motion) = layer.anim_motion.as_deref() else { continue };
                    let vx0 = vis_x_range.0.max(canvas_rect.left());
                    let vx1 = vis_x_range.1.min(canvas_rect.right());
                    if vx1 <= vx0 {
                        continue;
                    }
                    let vis_row_rect = Rect::from_min_max(pos2(vx0, row_rect.top()), pos2(vx1, row_rect.bottom()));
                    let locks = doc.effective_locks(row.id);
                    let mparams = MotionTrackRowParams {
                        layer,
                        motion,
                        locked: locks.all || locks.pixels,
                        is_active_layer: active_layer == Some(row.id),
                        row_rect: vis_row_rect,
                        origin_x: canvas_rect.left(),
                        p,
                        len,
                        cur,
                        first_vis,
                        last_vis,
                        id_scope: "stack",
                    };
                    paint_and_interact_motion_row(ui, t, &mparams, selection, motion_ui, out);
                }
            }
        }
    }

    handle_stack_empty_bg_click(ui, canvas_rect, len as f32 * p, total_layers_h, selection, selection_anchor, drag_base, motion_ui);

    if (first_vis..=last_vis).contains(&cur) {
        let ph_x = canvas_rect.left() + (cur as f32 + 0.5) * p;
        let rows_bottom = (canvas_rect.top() + total_layers_h.max(ROW_H)).min(canvas_rect.bottom());
        ui.painter().line_segment([pos2(ph_x, canvas_rect.top()), pos2(ph_x, rows_bottom)], Stroke::new(1.5, playhead_color(t)));
    }
    paint_stack_move_selection_ghosts(ui.painter(), t, rows, vrows, vis_vrows, canvas_rect, p, selection, *strip_drag);
}

struct StackCamGraphCtx<'a> {
    app: &'a PhotocraftApp,
    t: &'a Tokens,
    doc: &'a Document,
    tl: &'a Timeline,
    body_rect: Rect,
    header_w: f32,
}

fn render_stack_cam_graph_body(
    ui: &mut egui::Ui,
    ctx: &StackCamGraphCtx<'_>,
    pitch: &mut f32,
    stack_scroll: &mut egui::Vec2,
    selection: &mut TimelineSelection,
    cam_ui: &mut CameraUiState<'_>,
    out: &mut StripActions,
) {
    let cam = crate::canvas::camera_overlay::active_camera_for_edit(ctx.doc).or(ctx.tl.camera.as_ref());
    let locks_by_cam = crate::timeline_ui::collect_camera_locks(ctx.app, ctx.doc);
    let mut graph_res = CameraMenuResult::default();
    let mut graph_sx = stack_scroll.x;
    let old_p = *pitch;
    let mut sync_zoom_scroll = ctx.app.ui.timeline.sync_zoom_scroll;
    let was_linked = sync_zoom_scroll;
    let mut graph_nav_changed = false;
    let mut graph_sync_reenabled = false;
    let mut graph_params = crate::panels::timeline_camera_graph::CameraGraphParams {
        doc: Some(ctx.doc),
        tl: ctx.tl,
        cam,
        full_rect: ctx.body_rect,
        scroll_x: &mut graph_sx,
        pitch,
        max_pitch: crate::timeline_ui::MAX_CELL_PITCH,
        outliner_w_override: Some(ctx.header_w),
        show_ruler: false,
        show_settings_btn: false,
        settings_open: false,
        settings_id: egui::Id::unique("tl-stack-cam-settings-unused"),
        auto_key: ctx.app.ui.timeline.camera_auto_key,
        free_preview: ctx.app.ui.timeline.camera_free_preview,
        depth_free_preview: ctx.app.ui.timeline.camera_depth_free_preview,
        locks_by_cam: &locks_by_cam,
        sync_zoom_scroll: &mut sync_zoom_scroll,
        zoom_scroll_changed: &mut graph_nav_changed,
        sync_reenabled: &mut graph_sync_reenabled,
        layer_auto_key: ctx.app.ui.timeline.layer_motion_ui.auto_key,
        layer_motion_live_preview: ctx.app.ui.timeline.layer_motion_live_preview.as_ref(),
        puppet_live_preview: ctx.app.ui.timeline.puppet_live_preview.as_ref(),
    };
    crate::panels::timeline_camera_graph::paint_camera_graph_editor(
        ui,
        ctx.t,
        &mut graph_params,
        selection,
        cam_ui,
        &mut graph_res,
    );
    if sync_zoom_scroll != was_linked {
        out.set_sync_zoom_scroll = Some(sync_zoom_scroll);
    }
    if graph_sync_reenabled {
        out.sync_zoom_reenabled = true;
    }
    if graph_nav_changed || (*pitch - old_p).abs() > 1e-4 {
        stack_scroll.x = graph_sx.max(0.0);
        out.zoom_scroll_applied = true;
        out.scroll_changed_by_user = true;
    }
    out.merge_camera(graph_res);
}

struct StackScrollQuery {
    grid_w: f32,
    scroll_len: usize,
    p: f32,
    cur: usize,
    horiz_override: Option<f32>,
    has_strip_drag: bool,
}

struct StackScrollSetup {
    prev_applied_x: f32,
    edge_override: Option<f32>,
    est_vis_w: f32,
    est_max_sx: f32,
    follow_sx: Option<f32>,
}

fn resolve_stack_scroll_setup(
    ui: &egui::Ui,
    q: StackScrollQuery,
    last_scrolled_frame: &mut Option<usize>,
    stack_scroll: &mut egui::Vec2,
    out: &mut StripActions,
) -> StackScrollSetup {
    let last_sx_id = egui::Id::unique("tl-stack-last-sx");
    let vis_w_id = egui::Id::unique("tl-stack-last-vis-w");
    let edge_sx_id = egui::Id::unique("tl-stack-edge-sx");
    let prev_applied_x = ui.ctx().data(|d| d.get_temp::<f32>(last_sx_id)).unwrap_or(0.0);
    let edge_override = ui.ctx().data_mut(|d| {
        let val = d.get_temp::<f32>(edge_sx_id);
        if val.is_some() {
            d.remove::<f32>(edge_sx_id);
        }
        val
    });
    let saved_vis_w = ui.ctx().data(|d| d.get_temp::<f32>(vis_w_id));
    let est_vis_w = saved_vis_w
        .filter(|w| (*w - q.grid_w).abs() < 32.0)
        .unwrap_or(q.grid_w)
        .max(1.0);
    let est_max_sx = ((q.scroll_len as f32 * q.p) - est_vis_w).max(0.0);
    let mut follow_sx: Option<f32> = None;
    if *last_scrolled_frame != Some(q.cur) && !q.has_strip_drag {
        let cur_clamped = timeline_ruler::clamp_render_scroll_x(q.horiz_override.unwrap_or(stack_scroll.x), est_max_sx);
        if let Some(fx) = timeline_ruler::compute_follow_scroll_x(q.cur, q.p, cur_clamped, est_vis_w, est_max_sx) {
            stack_scroll.x = fx;
            out.scroll_changed_by_user = true;
            follow_sx = Some(fx);
        }
        *last_scrolled_frame = Some(q.cur);
    }
    StackScrollSetup {
        prev_applied_x,
        edge_override,
        est_vis_w,
        est_max_sx,
        follow_sx,
    }
}

struct StackScrollCommit {
    prev_applied_x: f32,
    actual_max_sx: f32,
    inner_w: f32,
    external_override: bool,
    edge_scroll_x: Option<f32>,
    horiz_override: Option<f32>,
    scroll_now_x: f32,
}

fn commit_stack_scroll_x(
    ui: &egui::Ui,
    c: StackScrollCommit,
    stack_scroll: &mut egui::Vec2,
    out: &mut StripActions,
) {
    let last_sx_id = egui::Id::unique("tl-stack-last-sx");
    let vis_w_id = egui::Id::unique("tl-stack-last-vis-w");
    let edge_sx_id = egui::Id::unique("tl-stack-edge-sx");
    if let Some(esx) = c.edge_scroll_x {
        stack_scroll.x = esx.max(0.0);
        out.scroll_changed_by_user = true;
        ui.ctx().data_mut(|d| d.insert_temp(edge_sx_id, stack_scroll.x));
        ui.ctx().request_repaint();
    } else if !c.external_override && timeline_ruler::scroll_offset_changed_by_user(c.scroll_now_x, c.prev_applied_x, c.actual_max_sx) {
        stack_scroll.x = c.scroll_now_x.max(0.0);
        out.scroll_changed_by_user = true;
    } else if let Some(hx) = c.horiz_override {
        stack_scroll.x = hx.max(0.0);
        out.scroll_changed_by_user = true;
    }
    ui.ctx().data_mut(|d| {
        d.insert_temp(last_sx_id, c.scroll_now_x);
        d.insert_temp(vis_w_id, c.inner_w);
    });
}

struct StackOverlayCtx<'a> {
    t: &'a Tokens,
    doc: &'a Document,
    tl: &'a Timeline,
    outer_rect: Rect,
    body_rect: Rect,
    header_w: f32,
    scroll_now: egui::Vec2,
    p: f32,
    len: usize,
    scroll_len: usize,
    cur: usize,
    visible_frames: (usize, usize),
    names_collapsed: bool,
    is_cam_graph: bool,
    show_camera: bool,
    show_cuts: bool,
    show_audio_empty: bool,
    cam_h: f32,
    cuts_h: f32,
    pinned_h: f32,
    body_top: f32,
    visible_audio_tracks: &'a [&'a photocraft_doc::AudioTrack],
}

fn render_stack_tracks_overlay(
    ui: &mut egui::Ui,
    ctx: &StackOverlayCtx<'_>,
    selection: &mut TimelineSelection,
    audio_ui: &mut AudioUiState<'_>,
    cam_ui: &mut CameraUiState<'_>,
    out: &mut StripActions,
) {
    let cam_top = if ctx.is_cam_graph { ctx.outer_rect.top() + RULER_H + ctx.pinned_h } else { ctx.body_top - ctx.scroll_now.y };
    let cam_left_rect = Rect::from_min_size(pos2(ctx.outer_rect.left(), cam_top), vec2(ctx.header_w, ctx.cam_h));
    let cam_track_rect = Rect::from_min_size(
        pos2(ctx.outer_rect.left() + ctx.header_w, cam_top),
        vec2((ctx.outer_rect.width() - ctx.header_w).max(1.0), ctx.cam_h),
    );
    let cuts_top = cam_top + ctx.cam_h;
    let cuts_left_rect = Rect::from_min_size(pos2(ctx.outer_rect.left(), cuts_top), vec2(ctx.header_w, ctx.cuts_h));
    let cuts_track_rect = Rect::from_min_size(
        pos2(ctx.outer_rect.left() + ctx.header_w, cuts_top),
        vec2((ctx.outer_rect.width() - ctx.header_w).max(1.0), ctx.cuts_h),
    );
    let aud_top = cuts_top + ctx.cuts_h;
    let tracks_clip = if ctx.is_cam_graph { ctx.outer_rect } else { ctx.body_rect };
    let tracks_clip_rect = tracks_clip.intersect(ui.clip_rect());

    ui.scope_builder(egui::UiBuilder::new().max_rect(tracks_clip), |ui| {
        ui.set_clip_rect(tracks_clip_rect);
        if ctx.show_camera {
            render_camera_section(
                ui, ctx.t, ctx.doc, ctx.tl, cam_left_rect, cam_track_rect, ctx.scroll_now.x, ctx.p, ctx.visible_frames,
                ctx.len, ctx.cur, ctx.names_collapsed, selection, cam_ui, out,
            );
        }
        if ctx.show_cuts {
            let mut cuts_res = CameraMenuResult::default();
            let active_cam = crate::canvas::camera_overlay::active_camera_for_edit(ctx.doc).or(ctx.tl.camera.as_ref());
            ui.scope_builder(egui::UiBuilder::new().max_rect(cuts_left_rect), |ui| {
                ui.set_clip_rect(cuts_left_rect.intersect(tracks_clip_rect));
                paint_camera_cuts_stack_header(ui, ctx.t, cuts_left_rect, active_cam, ctx.cur, ctx.names_collapsed, &mut cuts_res);
            });
            ui.scope_builder(egui::UiBuilder::new().max_rect(cuts_track_rect), |ui| {
                ui.set_clip_rect(cuts_track_rect.intersect(tracks_clip_rect));
                let content_x0 = cuts_track_rect.left() - ctx.scroll_now.x;
                paint_camera_cuts_track_row(ui, ctx.t, ctx.doc, cuts_track_rect, content_x0, ctx.p, ctx.len, ctx.cur, &mut cuts_res);
            });
            out.merge_camera(cuts_res);
        }
        if ctx.show_audio_empty || !ctx.visible_audio_tracks.is_empty() {
            render_audio_tracks_section(
                ui,
                ctx.t,
                ctx.tl,
                ctx.doc.audio.as_ref(),
                ctx.visible_audio_tracks,
                ctx.header_w,
                ctx.outer_rect,
                aud_top,
                ctx.scroll_now.x,
                ctx.p,
                ctx.scroll_len,
                ctx.cur,
                ctx.visible_frames,
                ctx.names_collapsed,
                audio_ui,
                selection,
                out,
            );
        } else {
            audio_ui.track_rects.clear();
            audio_ui.new_track_drop_rect = None;
        }
    });
}

/// Renders the On-Demand 2D Virtualized Multi-Track Stack View (`StackAll` / `StackAtFrame`)
/// with a single pinned top frame ruler, tab filtering, and pinned active drawing layer strip.
#[allow(clippy::too_many_arguments)]
pub(crate) fn multi_track_stack_view(
    app: &PhotocraftApp,
    ui: &mut egui::Ui,
    t: &Tokens,
    tl: &Timeline,
    pitch: &mut f32,
    selection: &mut TimelineSelection,
    selection_anchor: &mut Option<SelectionAnchor>,
    drag_base: &mut Option<TimelineSelection>,
    strip_drag: &mut Option<StripDrag>,
    context_frame: &mut Option<usize>,
    last_strip_rect: &mut Option<Rect>,
    last_scrolled_frame: &mut Option<usize>,
    stack_scroll: &mut egui::Vec2,
    stack_col: &mut StackColumnState,
    audio_ui: &mut AudioUiState<'_>,
    cam_ui: &mut CameraUiState<'_>,
    motion_ui: &mut MotionRowUiState<'_>,
    out: &mut StripActions,
) {
    let Some(st) = app.session.active() else { return };
    let doc = &st.doc;
    let len = tl.duration.max(1);
    let cur = tl.current.min(len - 1);
    *pitch = clamp_pitch(*pitch);
    let has_clip = app.session.frame_clipboard.is_some();
    let filter_tab = app.ui.timeline.filter_tab;
    let show_layer_rows = matches!(filter_tab, TimelineFilterTab::All | TimelineFilterTab::Layers);

    let rows = if show_layer_rows {
        stack_visible_layers(
            doc,
            st.active_layer,
            cur,
            app.ui.timeline.view_mode,
            app.ui.timeline.stack_include_static,
            &app.ui.timeline.collapsed_groups,
        )
    } else {
        Vec::new()
    };
    let pinned_layer = matches!(filter_tab, TimelineFilterTab::Audio | TimelineFilterTab::CameraGraph)
        .then(|| resolve_pinned_active_layer(doc, st.active_layer))
        .flatten();
    let pinned_h = if pinned_layer.is_some() { ROW_H } else { 0.0 };

    let show_camera = false;
    let cam_h = if show_camera { CAMERA_ROW_H } else { 0.0 };
    let show_cuts = show_camera
        && (filter_tab == TimelineFilterTab::CameraGraph
            || doc.cameras.as_ref().is_some_and(|r| r.tracks.len() > 1 || !r.cuts.cuts.is_empty()));
    let cuts_h = if show_cuts { CUTS_ROW_H } else { 0.0 };

    let visible_audio_tracks: Vec<&photocraft_doc::AudioTrack> = match filter_tab {
        TimelineFilterTab::Audio => doc.audio.as_ref().map_or(Vec::new(), |a| a.tracks.iter().filter(|tr| tr.visible).collect()),
        TimelineFilterTab::All if app.ui.timeline.audio_slip_open => doc.audio.as_ref().map_or(Vec::new(), |a| a.tracks.iter().filter(|tr| tr.visible).collect()),
        _ => Vec::new(),
    };
    let show_audio_empty = filter_tab == TimelineFilterTab::Audio && visible_audio_tracks.is_empty();
    let show_new_audio_drop = !visible_audio_tracks.is_empty()
        && audio_ui
            .clip_drag
            .as_ref()
            .is_some_and(|d| d.source() == audio_ui.source && matches!(d, AudioClipDrag::Move { .. }));
    let live_audio_h = audio_track_live_height_preview(ui.ctx(), audio_ui.source);
    let audio_h = if show_audio_empty {
        AUDIO_ROW_H
    } else {
        visible_audio_tracks
            .iter()
            .map(|tr| effective_audio_track_height(tr, live_audio_h, None))
            .sum::<f32>()
            + if show_new_audio_drop { AUDIO_DROP_ZONE_H } else { 0.0 }
    };
    let scroll_len = audio_scroll_frames(len, doc.audio.as_ref(), tl.fps);

    let (vrows, total_layers_h) = build_stack_visual_rows(&rows, motion_ui.expanded_layers);
    let avail = ui.available_size();
    let is_cam_graph = filter_tab == TimelineFilterTab::CameraGraph;
    let tracks_above_layers_h = if is_cam_graph { 0.0 } else { cam_h + cuts_h + audio_h };
    let layers_h = if show_layer_rows { total_layers_h.max(ROW_H) } else { 0.0 };
    let total_tracks_h = if is_cam_graph {
        168.0
    } else {
        (tracks_above_layers_h + layers_h).max(ROW_H)
    };
    let min_h = if is_cam_graph {
        RULER_H + pinned_h + cam_h + cuts_h + audio_h + 168.0
    } else {
        RULER_H + pinned_h + ROW_H
    };
    let alloc_h = avail.y.max(min_h);
    let (outer_rect, _) = ui.allocate_exact_size(vec2(avail.x.max(220.0), alloc_h), Sense::hover());

    let names_collapsed = app.ui.timeline.stack_names_collapsed;
    let wants_audio_header = filter_tab == TimelineFilterTab::Audio || !visible_audio_tracks.is_empty();
    let full_header_w = if wants_audio_header { HEADER_W_AUDIO } else { HEADER_W_FULL };
    let header_w = (if names_collapsed { HEADER_W_MINI } else { full_header_w }).min(outer_rect.width() * 0.42);
    let corner_rect = Rect::from_min_size(outer_rect.min, vec2(header_w, RULER_H));
    let ruler_rect = Rect::from_min_max(pos2(outer_rect.left() + header_w, outer_rect.top()), pos2(outer_rect.right(), outer_rect.top() + RULER_H));

    let pinned_left_rect = Rect::from_min_size(pos2(outer_rect.left(), outer_rect.top() + RULER_H), vec2(header_w, pinned_h));
    let pinned_track_rect = Rect::from_min_size(
        pos2(outer_rect.left() + header_w, outer_rect.top() + RULER_H),
        vec2((outer_rect.width() - header_w).max(1.0), pinned_h),
    );
    let body_top = if is_cam_graph {
        outer_rect.top() + RULER_H + pinned_h + cam_h + cuts_h + audio_h
    } else {
        outer_rect.top() + RULER_H + pinned_h
    };
    let body_rect = Rect::from_min_max(pos2(outer_rect.left(), body_top), outer_rect.max);
    let left_rect = Rect::from_min_max(pos2(outer_rect.left(), body_top), pos2(outer_rect.left() + header_w, outer_rect.bottom()));
    let grid_rect = Rect::from_min_max(pos2(outer_rect.left() + header_w, body_top), outer_rect.max);
    let frame_strip_rect = Rect::from_min_max(pos2(outer_rect.left() + header_w, outer_rect.top()), outer_rect.max);
    *last_strip_rect = Some(frame_strip_rect);

    let (horiz_override, vert_override) = handle_stack_wheel(
        ui,
        outer_rect,
        ruler_rect,
        body_rect,
        grid_rect.width(),
        grid_rect.height(),
        scroll_len,
        total_tracks_h,
        pitch,
        *stack_scroll,
        !is_cam_graph,
        out,
    );
    let p = *pitch;
    let mut visible_vrows: Option<(usize, usize)> = (!vrows.is_empty()).then_some((0, vrows.len().saturating_sub(1)));
    let mut visible_frames = (0usize, (len - 1).min(64));
    let mut scroll_now = *stack_scroll;
    let active_stretch = match *strip_drag {
        Some(StripDrag::Stretch { head, delta, .. }) => Some((head, delta)),
        _ => None,
    };

    let setup = resolve_stack_scroll_setup(
        ui,
        StackScrollQuery {
            grid_w: grid_rect.width(),
            scroll_len,
            p,
            cur,
            horiz_override,
            has_strip_drag: strip_drag.is_some(),
        },
        last_scrolled_frame,
        stack_scroll,
        out,
    );
    let est_max_sx = setup.est_max_sx;

    let mut scrub = ScrubDragState {
        vis_left: grid_rect.left(),
        vis_right: grid_rect.right(),
        max_scroll_x: est_max_sx,
        target: None,
        edge_scroll_x: None,
    };

    if !is_cam_graph {
        let desired_x = timeline_ruler::clamp_render_scroll_x(
            setup.follow_sx.or(horiz_override).or(setup.edge_override).unwrap_or(stack_scroll.x),
            est_max_sx,
        );
        let external_override = setup.follow_sx.is_some()
            || horiz_override.is_some()
            || setup.edge_override.is_some()
            || (desired_x - setup.prev_applied_x).abs() > 0.5;
        let mut actual_max_sx = est_max_sx;
        let mut inner_w = setup.est_vis_w;
        ui.scope_builder(egui::UiBuilder::new().max_rect(grid_rect), |ui| {
            let mut area = egui::ScrollArea::both()
                .id_salt("timeline-stack-grid")
                .scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::AlwaysVisible)
                .auto_shrink([false, false]);
            if external_override {
                area = area.horizontal_scroll_offset(desired_x);
            }
            if let Some(vy) = vert_override {
                area = area.vertical_scroll_offset(vy);
            }
            let scroll_out = area.show(ui, |ui| {
                let vis = ui.clip_rect();
                let content_w = (scroll_len as f32 * p).max(grid_rect.width().max(1.0));
                let content_h = total_tracks_h.max(grid_rect.height().max(ROW_H));
                let (canvas_rect, _) = ui.allocate_exact_size(vec2(content_w, content_h), Sense::hover());
                out.strip_content_x0 = Some(canvas_rect.left());
                scrub.vis_left = vis.left();
                scrub.vis_right = vis.right();
                scrub.max_scroll_x = (content_w - vis.width()).max(0.0);
                if let Some(pos) = ui.ctx().input(|i| i.pointer.hover_pos())
                    && frame_strip_rect.contains(pos)
                {
                    let max_f = photocraft_doc::video::MAX_FRAMES.saturating_sub(1);
                    out.hovered_frame = Some((((pos.x - canvas_rect.left()) / p).floor().max(0.0) as usize).min(max_f));
                }

                let clipped = vis.intersect(canvas_rect);
                let (first_vis, last_vis) = if clipped.width() > 0.0 {
                    (
                        (((clipped.left() - canvas_rect.left()) / p).floor().max(0.0) as usize).min(len - 1),
                        (((clipped.right() - canvas_rect.left()) / p).ceil().max(0.0) as usize).min(len - 1),
                    )
                } else {
                    (0, (len - 1).min(64))
                };
                visible_frames = (first_vis, last_vis);
                if !show_layer_rows {
                    return;
                }

                let layers_canvas_rect = Rect::from_min_max(pos2(canvas_rect.left(), canvas_rect.top() + tracks_above_layers_h), canvas_rect.max);
                let vis_vrows = if clipped.height() > 0.0 {
                    visible_visual_row_range(
                        &vrows,
                        clipped.top() - layers_canvas_rect.top(),
                        clipped.bottom() - layers_canvas_rect.top(),
                    )
                } else {
                    (!vrows.is_empty()).then_some((0, vrows.len().saturating_sub(1).min(16)))
                };
                visible_vrows = vis_vrows;
                render_stack_grid_rows(
                    ui,
                    t,
                    doc,
                    tl,
                    &rows,
                    &vrows,
                    vis_vrows,
                    total_layers_h,
                    layers_canvas_rect,
                    (vis.left(), vis.right()),
                    content_w,
                    p,
                    len,
                    cur,
                    first_vis,
                    last_vis,
                    st.active_layer,
                    has_clip,
                    app.ui.timeline.link_tracks,
                    active_stretch,
                    selection,
                    selection_anchor,
                    drag_base,
                    strip_drag,
                    context_frame,
                    &mut scrub,
                    motion_ui,
                    out,
                );
            });
            actual_max_sx = (scroll_out.content_size.x - scroll_out.inner_rect.width()).max(0.0);
            inner_w = scroll_out.inner_rect.width().max(1.0);
            scroll_now = scroll_out.state.clamped_offset();
        });
        stack_scroll.y = scroll_now.y;
        commit_stack_scroll_x(
            ui,
            StackScrollCommit {
                prev_applied_x: setup.prev_applied_x,
                actual_max_sx,
                inner_w,
                external_override,
                edge_scroll_x: scrub.edge_scroll_x,
                horiz_override,
                scroll_now_x: scroll_now.x,
            },
            stack_scroll,
            out,
        );
    } else {
        if let Some(hx) = horiz_override {
            stack_scroll.x = hx.max(0.0);
            out.scroll_changed_by_user = true;
        }
        scroll_now.x = timeline_ruler::clamp_render_scroll_x(stack_scroll.x, est_max_sx);
        let cam_x0 = ruler_rect.left() - scroll_now.x;
        out.strip_content_x0 = Some(cam_x0);
        if let Some(pos) = ui.ctx().input(|i| i.pointer.hover_pos())
            && frame_strip_rect.contains(pos)
        {
            let max_f = photocraft_doc::video::MAX_FRAMES.saturating_sub(1);
            out.hovered_frame = Some((((pos.x - cam_x0) / p).floor().max(0.0) as usize).min(max_f));
        }
    }

    ui.scope_builder(egui::UiBuilder::new().max_rect(corner_rect), |ui| {
        render_stack_corner(ui, t, corner_rect, names_collapsed, rows.len(), out);
    });
    let ruler_sx = timeline_ruler::clamp_render_scroll_x(stack_scroll.x, est_max_sx);
    let ruler_x0 = ruler_rect.left() - ruler_sx;
    let ruler_vis_len = scroll_len.max(len).max(1);
    let ruler_first = (((ruler_rect.left() - ruler_x0) / p).floor().max(0.0) as usize).min(ruler_vis_len - 1);
    let ruler_last = (((ruler_rect.right() - ruler_x0) / p).ceil().max(0.0) as usize).min(ruler_vis_len - 1);
    let show_cache_bar = crate::canvas::playback_cache::playback_cache_enabled(app)
        && app.ui.timeline.cache_bar_visibility == crate::panels::timeline_ui::CacheBarVisibility::TimelineAndAudioStudio;
    let cache_runs = if show_cache_bar {
        crate::canvas::playback_cache::collect_ruler_cache_runs(
            app,
            doc,
            st.content_revision(),
            ruler_first,
            ruler_last,
            p,
            ui.ctx().pixels_per_point().max(1.0),
        )
    } else {
        Vec::new()
    };
    ui.scope_builder(egui::UiBuilder::new().max_rect(ruler_rect), |ui| {
        let mut ruler_scroll = StackRulerScroll { scroll_x: &mut stack_scroll.x, max_sx: est_max_sx };
        paint_sticky_top_ruler(ui, t, tl, doc.audio.as_ref(), ruler_rect, &mut ruler_scroll, p, len, scroll_len, cur, app.ui.timeline.playing, &cache_runs, strip_drag, out);
    });
    if let Some(p_row) = pinned_layer.as_ref() {
        let mut pinned_scroll = StackRulerScroll { scroll_x: &mut stack_scroll.x, max_sx: est_max_sx };
        render_pinned_active_layer_strip(
            app,
            ui,
            t,
            doc,
            p_row,
            pinned_left_rect,
            pinned_track_rect,
            &mut pinned_scroll,
            p,
            tl.fps,
            len,
            cur,
            visible_frames.0,
            visible_frames.1,
            names_collapsed,
            selection,
            strip_drag,
            out,
        );
    }
    if show_layer_rows {
        let left_clip = left_rect.intersect(ui.clip_rect());
        ui.scope_builder(egui::UiBuilder::new().max_rect(left_rect), |ui| {
            ui.set_clip_rect(left_clip);
            render_sticky_left_headers(
                ui,
                app,
                t,
                left_rect,
                scroll_now.y - tracks_above_layers_h,
                &rows,
                &vrows,
                visible_vrows,
                st.active_layer,
                cur,
                names_collapsed,
                selection,
                stack_col,
                motion_ui,
                out,
            );
        });
    }

    render_stack_tracks_overlay(
        ui,
        &StackOverlayCtx {
            t,
            doc,
            tl,
            outer_rect,
            body_rect,
            header_w,
            scroll_now,
            p,
            len,
            scroll_len,
            cur,
            visible_frames,
            names_collapsed,
            is_cam_graph,
            show_camera,
            show_cuts,
            show_audio_empty,
            cam_h,
            cuts_h,
            pinned_h,
            body_top,
            visible_audio_tracks: &visible_audio_tracks,
        },
        selection,
        audio_ui,
        cam_ui,
        out,
    );

    if is_cam_graph {
        let graph_ctx = StackCamGraphCtx { app, t, doc, tl, body_rect, header_w };
        render_stack_cam_graph_body(ui, &graph_ctx, pitch, stack_scroll, selection, cam_ui, out);
    }

    if let Some(target) = scrub.target
        && target != cur
        && out.actions.is_empty()
    {
        if app.ui.timeline.playing {
            out.stop = true;
        }
        out.scrubbed_frame = Some(target);
        out.scrub_is_drag = true;
        out.actions.push(("timeline.setFrame", json!({ "frame": target })));
    }
}

#[cfg(test)]
mod live_loop_stack_tests {
    use super::*;
    use photocraft_color::{ColorMode, PixelFormat, SampleType};
    use photocraft_doc::{Cel, VideoLoop, VideoLoopAfterEnd, VideoLoopMode};
    use photocraft_geom::Size;
    use photocraft_raster::Surface;

    #[test]
    fn live_loop_layers_remain_visible_in_at_current_frame_and_group_counts() {
        let fmt = PixelFormat::RGBA8;
        let mut s0 = Surface::new(fmt);
        s0.write_pixel(0, 0, &[1.0, 0.0, 0.0, 1.0]);
        let mut s1 = Surface::new(fmt);
        s1.write_pixel(1, 1, &[0.0, 0.0, 1.0, 1.0]);

        let mut video = VideoData::from_cels(
            vec![Cel::blank(fmt), Cel::from_surface(s0), Cel::from_surface(s1)],
            vec![CelId(1), CelId(2), CelId::EMPTY, CelId::EMPTY, CelId::EMPTY, CelId::EMPTY],
            24.0,
        );
        video.live_loop = VideoLoop {
            mode: VideoLoopMode::Loop,
            from: 0,
            to: 1,
            repeats: None,
            start_offset: 2,
            after_end: VideoLoopAfterEnd::Blank,
        };
        let mut anim_layer = Layer::raster("Walk", fmt);
        anim_layer.video = Some(video);
        let anim_id = anim_layer.id;
        let group = Layer::group("Character", vec![anim_layer]);
        let group_id = group.id;

        let mut doc = Document::new("loop-vis", Size::new(8, 8), ColorMode::Rgb, SampleType::U8);
        doc.timeline = Some(Timeline::new(8, 24.0));
        doc.layers.push(group);

        let desc = group_descendant_video_ids(&doc, group_id);
        assert_eq!(desc, [anim_id]);

        // Frame 0 & 1 are before start_offset (= Blank): not drawn anywhere.
        assert!(!layer_drawn_at(&doc, anim_id, 0));
        assert!(drawn_layers_at_frame(&doc, 0).is_empty());
        assert_eq!(group_drawn_count_at(&doc, &desc, 0), 0);

        // Frame 2 (start of cycle 0) and Frame 5 (echo frame beyond raw drawn cels) are both active!
        for f in [2usize, 5] {
            assert!(layer_drawn_at(&doc, anim_id, f), "frame {f} must report drawn via Live Loop");
            let drawn = drawn_layers_at_frame(&doc, f);
            assert_eq!(drawn.len(), 1);
            assert_eq!(drawn[0].id, anim_id);
            assert_eq!(group_drawn_count_at(&doc, &desc, f), 1);

            let rows = stack_visible_layers(&doc, None, f, TimelineViewMode::StackAtFrame, false, &BTreeSet::new());
            let ids: Vec<LayerId> = rows.iter().map(|r| r.id).collect();
            assert_eq!(ids, [group_id, anim_id], "StackAtFrame must keep group & looped layer visible at frame {f}");
        }
    }

    #[test]
    fn keyframed_adjustment_layer_classified_keyed_selected_and_synced_across_cycle_reverse_and_link_tracks() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({ "width": 32, "height": 32, "background": "transparent" })).unwrap();
        app.run("timeline.create", json!({ "duration": 6, "fps": 12.0 })).unwrap();
        let vid_id = LayerId(app.run("layer.videoLayers.newBlankVideoLayer", json!({})).unwrap()["layer"].as_u64().unwrap());
        let adj_id = LayerId(app.run("layer.newAdjustmentLayer.exposure", json!({})).unwrap()["layer"].as_u64().unwrap());
        app.run(
            "animation.motion.setKey",
            json!({ "layer": adj_id.0, "frame": 0, "channel": "adjExposure", "value": 0.5 }),
        )
        .unwrap();

        {
            let doc = &app.session.active().unwrap().doc;
            let rows = stack_visible_layers(doc, Some(adj_id), 0, TimelineViewMode::StackAll, false, &BTreeSet::new());
            let adj_row = rows.iter().find(|r| r.id == adj_id).expect("keyed Adjustment must be visible with include_static=false");
            assert!(adj_row.is_keyframed_row(), "keyed Adjustment must be classified KEYED");
            assert!(adj_row.is_selectable_frame_row(), "keyed Adjustment must be selectable");
            assert!(rows.iter().any(|r| r.id == vid_id));
        }

        // Ctrl+Shift+A selects all visible video + keyed non-video layers.
        let ctx = egui::Context::default();
        assert!(crate::input::shortcut_dispatch::dispatch_timeline_select_all(&mut app, &ctx, true));
        let TimelineSelection::Drawing(map) = &app.ui.timeline.selection else {
            panic!("expected Drawing selection after Ctrl+Shift+A");
        };
        assert!(map.contains_key(&vid_id), "Ctrl+Shift+A must include video layer");
        assert!(map.contains_key(&adj_id), "Ctrl+Shift+A must include keyframed Adjustment layer");
        assert_eq!(map[&adj_id].len(), 6);
    }
}
