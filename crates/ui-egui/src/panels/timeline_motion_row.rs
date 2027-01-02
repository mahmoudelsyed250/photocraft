//! On-demand Layer Motion keyframe sub-row for Single-Row and Multi-Track Stack View.
//!
//! Layers with zero [`LayerMotion`] keyframes add zero extra rows, zero icons, and zero vertical
//! height. Layers with keyframes display subtle micro-dots on keyed frame slots and an optional
//! collapsible 20px Motion Keys sub-row with diamond markers, segment spans, multi-key selection,
//! horizontal drag-to-retime (1 atomic `animation.motion.moveKeys` Undo step), and context menu.

use std::collections::BTreeSet;

use egui::{Align2, CornerRadius, FontId, Pos2, Rect, Sense, Shape, Stroke, StrokeKind, pos2, vec2};
use photocraft_doc::camera::CameraInterp;
use photocraft_doc::motion::{AnimChannelId, LayerMotion};
use photocraft_doc::{Layer, LayerId};
use serde_json::json;

use crate::theme::Tokens;
use crate::timeline_ui::{StripActions, TimelineSelection, playhead_color};

/// Height of an expanded Motion Keys sub-row in Single-Row and Stack View.
pub(crate) const MOTION_ROW_H: f32 = 20.0;
/// Height of the collapsed Motion Keys toggle bar in Single-Row View.
pub(crate) const MOTION_COLLAPSED_BAR_H: f32 = 14.0;

const INTERP_MENU_CHOICES: [(CameraInterp, &str, &str); 6] = [
    (CameraInterp::Auto, "Auto", "auto"),
    (CameraInterp::Hold, "Hold", "hold"),
    (CameraInterp::Linear, "Linear", "linear"),
    (CameraInterp::EaseIn, "Ease In", "easeIn"),
    (CameraInterp::EaseOut, "Ease Out", "easeOut"),
    (CameraInterp::EaseInOut, "Ease In-Out", "easeInOut"),
];

/// Active horizontal drag-to-retime state on a Motion Keys sub-row.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct MotionKeyDragState {
    pub layer_id: LayerId,
    pub grab_frame: u32,
    pub frames: Vec<u32>,
    pub start_x: f32,
    pub delta: i32,
}

/// Borrowed per-frame UI state for Motion Keys rows across Single-Row and Stack View.
pub(crate) struct MotionRowUiState<'a> {
    pub expanded_layers: &'a BTreeSet<u64>,
    pub single_row_collapsed: bool,
    pub selected_keys: &'a mut Option<(LayerId, BTreeSet<u32>)>,
    pub key_anchor: &'a mut Option<(LayerId, u32)>,
    pub key_drag: &'a mut Option<MotionKeyDragState>,
}

/// Parameters for painting and interacting with a single 20px Motion Keys track row.
pub(crate) struct MotionTrackRowParams<'a> {
    pub layer: &'a Layer,
    pub motion: &'a LayerMotion,
    pub locked: bool,
    pub is_active_layer: bool,
    pub row_rect: Rect,
    pub origin_x: f32,
    pub p: f32,
    pub len: usize,
    pub cur: usize,
    pub first_vis: usize,
    pub last_vis: usize,
    pub id_scope: &'static str,
}

/// Clamps a horizontal drag delta so every shifted frame in `frames` stays within `0..=max_frame`
/// without integer underflow or overflow.
pub(crate) fn clamp_motion_drag_delta(frames: &[u32], raw_delta: i32, max_frame: u32) -> i32 {
    if frames.is_empty() || raw_delta == 0 {
        return 0;
    }
    let mut min_f = u32::MAX;
    let mut max_f = 0u32;
    for &f in frames {
        min_f = min_f.min(f);
        max_f = max_f.max(f);
    }
    let lo = -i64::from(min_f);
    let hi = (i64::from(max_frame) - i64::from(max_f)).max(lo);
    i64::from(raw_delta).clamp(lo, hi).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
}

/// Selects all keyframes in `all_keys` between `anchor` and `clicked` (inclusive), always
/// including `clicked`, optionally preserving `existing` when `additive` is true.
pub(crate) fn select_motion_key_range(
    all_keys: &[u32],
    anchor: u32,
    clicked: u32,
    existing: Option<&BTreeSet<u32>>,
    additive: bool,
) -> BTreeSet<u32> {
    let mut out = if additive { existing.cloned().unwrap_or_default() } else { BTreeSet::new() };
    let lo = anchor.min(clicked);
    let hi = anchor.max(clicked);
    for &kf in all_keys {
        if (lo..=hi).contains(&kf) {
            out.insert(kf);
        }
    }
    out.insert(clicked);
    out
}

/// Shifts the selected motion keyframe set for `layer_id` by `delta` after a drag commit.
pub(crate) fn shift_selected_motion_keys(sel: &mut Option<(LayerId, BTreeSet<u32>)>, layer_id: LayerId, delta: i32) {
    if delta == 0 {
        return;
    }
    let Some((sel_lid, frames)) = sel.as_mut() else {
        return;
    };
    if *sel_lid != layer_id {
        return;
    }
    let shifted: BTreeSet<u32> = frames
        .iter()
        .filter_map(|&f| {
            let nf = i64::from(f).checked_add(i64::from(delta))?;
            u32::try_from(nf).ok()
        })
        .collect();
    if shifted.is_empty() {
        *sel = None;
    } else {
        *frames = shifted;
    }
}

/// Returns `(keyed_channels_at_frame, all_breakdown, all_hold)` for `motion` at `frame`.
pub(crate) fn summarize_motion_keys_at(motion: &LayerMotion, frame: u32) -> (Vec<AnimChannelId>, bool, bool) {
    let mut channels = Vec::new();
    let mut all_breakdown = true;
    let mut all_hold = true;
    for (&ch, track) in &motion.tracks {
        if let Some(key) = track.key_at(frame) {
            channels.push(ch);
            all_breakdown &= key.breakdown;
            all_hold &= key.interp == CameraInterp::Hold;
        }
    }
    if channels.is_empty() {
        (channels, false, false)
    } else {
        (channels, all_breakdown, all_hold)
    }
}

fn uniform_interp_at(motion: &LayerMotion, frame: u32) -> Option<CameraInterp> {
    let mut found: Option<CameraInterp> = None;
    for track in motion.tracks.values() {
        if let Some(key) = track.key_at(frame) {
            match found {
                None => found = Some(key.interp),
                Some(prev) if prev != key.interp => return None,
                Some(_) => {}
            }
        }
    }
    found
}

fn interp_label(interp: CameraInterp) -> &'static str {
    match interp {
        CameraInterp::Auto => "Auto",
        CameraInterp::Hold => "Hold",
        CameraInterp::Linear => "Linear",
        CameraInterp::EaseIn => "Ease In",
        CameraInterp::EaseOut => "Ease Out",
        CameraInterp::EaseInOut => "Ease In-Out",
        CameraInterp::Bezier { .. } => "Bezier",
    }
}

fn visible_key_slice(all_keys: &[u32], first_vis: usize, last_vis: usize) -> &[u32] {
    if all_keys.is_empty() || first_vis > last_vis {
        return &[];
    }
    let lo = first_vis.min(u32::MAX as usize) as u32;
    let hi = last_vis.min(u32::MAX as usize) as u32;
    let start = all_keys.partition_point(|&f| f < lo);
    let end = all_keys.partition_point(|&f| f <= hi);
    all_keys.get(start..end).unwrap_or(&[])
}

fn diamond_points(center: Pos2, radius: f32) -> Vec<Pos2> {
    vec![
        pos2(center.x, center.y - radius),
        pos2(center.x + radius, center.y),
        pos2(center.x, center.y + radius),
        pos2(center.x - radius, center.y),
    ]
}

/// Paints subtle 2.0px radius micro-dots along the bottom edge of keyed frame slots so animators
/// can spot Layer Motion keys even when the Motion sub-row is collapsed.
#[allow(clippy::too_many_arguments)]
pub(crate) fn paint_motion_key_micro_dots(
    painter: &egui::Painter,
    t: &Tokens,
    motion: &LayerMotion,
    origin_x: f32,
    row_bottom: f32,
    p: f32,
    first_vis: usize,
    last_vis: usize,
) {
    let keys = motion.all_key_frames();
    let vis_keys = visible_key_slice(&keys, first_vis, last_vis);
    if vis_keys.is_empty() {
        return;
    }
    let col = if motion.enabled { t.warning } else { t.text_dim };
    let y = row_bottom - 3.0;
    let coalesce = p < 4.0;
    let mut last_painted_x = f32::NEG_INFINITY;
    for &f in vis_keys {
        let cx = origin_x + (f as f32 + 0.5) * p;
        if coalesce && cx - last_painted_x < 4.0 {
            continue;
        }
        painter.circle_filled(pos2(cx, y), 2.0, col);
        last_painted_x = cx;
    }
}

/// Paints the indented 20px left-header sub-row for an expanded Motion Keys row in Stack View.
#[allow(clippy::too_many_arguments)]
pub(crate) fn paint_motion_stack_left_header(
    ui: &mut egui::Ui,
    t: &Tokens,
    row_rect: Rect,
    layer_id: LayerId,
    layer_name: &str,
    motion_enabled: bool,
    locked: bool,
    names_collapsed: bool,
    out: &mut StripActions,
) {
    ui.painter().rect_filled(row_rect, CornerRadius::ZERO, t.chrome);
    ui.painter().line_segment([row_rect.left_bottom(), row_rect.right_bottom()], Stroke::new(1.0, t.card_border));

    let tint = if motion_enabled { t.warning } else { t.text_dim };
    if names_collapsed {
        let resp = ui.interact(row_rect, ui.make_persistent_id(("tl-motion-hdr-mini", layer_id.0)), Sense::click());
        if resp.hovered() {
            ui.painter().rect_filled(row_rect.shrink(1.0), CornerRadius::from(2.0), t.hover);
        }
        ui.painter().text(row_rect.center(), Align2::CENTER_CENTER, "M", FontId::monospace(10.0), tint);
        let resp = resp.on_hover_text(format!("Open Layer Motion ({layer_name})"));
        let access = format!("Open Layer Motion {}", layer_name);
        resp.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Button, true, access.clone()));
        if resp.clicked() {
            out.actions.push(("layer.select", json!({ "layer": layer_id.0 })));
            out.open_panel_cmds.push(("window.panel.layerMotion", true));
        }
        return;
    }

    let indent_x = (row_rect.left() + 18.0).min(row_rect.right() - 24.0);
    let dot_rect = Rect::from_min_size(pos2(indent_x, row_rect.top() + 2.0), vec2(12.0, MOTION_ROW_H - 4.0));
    let dot_resp = ui.interact(dot_rect, ui.make_persistent_id(("tl-motion-hdr-en", layer_id.0)), Sense::click());
    let dot_col = if locked {
        t.text_faint
    } else if motion_enabled {
        t.warning
    } else {
        t.card_border
    };
    ui.painter().circle_filled(dot_rect.center(), 3.4, dot_col);
    let dot_tip = if locked {
        tl!("Layer is locked")
    } else if motion_enabled {
        tl!("Disable Layer Motion")
    } else {
        tl!("Enable Layer Motion")
    };
    let dot_resp = dot_resp.on_hover_text(dot_tip);
    let dot_access = format!("Toggle motion enabled {}", layer_name);
    dot_resp.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Button, !locked, dot_access.clone()));
    if !locked && dot_resp.clicked() {
        out.stop = true;
        out.actions.push(("animation.motion.setEnabled", json!({ "layer": layer_id.0, "enabled": !motion_enabled })));
    }

    let body_rect = Rect::from_min_max(pos2((dot_rect.right() + 2.0).min(row_rect.right() - 4.0), row_rect.top()), row_rect.max);
    let body_resp = ui.interact(body_rect, ui.make_persistent_id(("tl-motion-hdr-open", layer_id.0)), Sense::click());
    if body_resp.hovered() {
        ui.painter().rect_filled(body_rect.shrink2(vec2(1.0, 1.5)), CornerRadius::from(2.0), t.hover);
    }
    let icon_rect = Rect::from_min_size(pos2(body_rect.left() + 2.0, body_rect.top() + 2.0), vec2(12.0, MOTION_ROW_H - 4.0));
    crate::icons::paint(ui, icon_rect, "diamond", 9.5, tint);
    let text_rect = Rect::from_min_max(pos2((icon_rect.right() + 3.0).min(body_rect.right()), body_rect.top()), body_rect.max);
    ui.painter().with_clip_rect(text_rect).text(
        pos2(text_rect.left(), body_rect.center().y),
        Align2::LEFT_CENTER,
        tl!("Motion"),
        FontId::proportional(10.5),
        if motion_enabled { t.text_dim } else { t.text_faint },
    );
    let body_resp = body_resp.on_hover_text(format!("Open Layer Motion ({layer_name})"));
    let open_access = format!("Open Layer Motion {}", layer_name);
    body_resp.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Button, true, open_access.clone()));
    if body_resp.clicked() {
        out.actions.push(("layer.select", json!({ "layer": layer_id.0 })));
        out.open_panel_cmds.push(("window.panel.layerMotion", true));
    }
}

fn hit_test_motion_key(all_keys: &[u32], first_vis: usize, last_vis: usize, origin_x: f32, p: f32, pointer_x: f32) -> Option<u32> {
    let vis_keys = visible_key_slice(all_keys, first_vis, last_vis);
    let tol = (p * 0.5).clamp(6.0, 10.0);
    let mut best: Option<(u32, f32)> = None;
    for &kf in vis_keys {
        let cx = origin_x + (kf as f32 + 0.5) * p;
        let dist = (pointer_x - cx).abs();
        if dist <= tol && best.is_none_or(|(_, bd)| dist < bd) {
            best = Some((kf, dist));
        }
    }
    best.map(|(kf, _)| kf)
}

fn format_key_tooltip(motion: &LayerMotion, frame: u32) -> String {
    let (channels, all_breakdown, _) = summarize_motion_keys_at(motion, frame);
    let mut labels: Vec<&'static str> = channels.iter().take(4).map(|ch| ch.label()).collect();
    let ch_summary = if channels.len() > 4 {
        labels.push("...");
        format!("{} (+{})", labels.join(", "), channels.len() - 4)
    } else if labels.is_empty() {
        "Motion".to_owned()
    } else {
        labels.join(", ")
    };
    let ease = uniform_interp_at(motion, frame).map_or("Mixed", interp_label);
    let bd = if all_breakdown { " [Breakdown]" } else { "" };
    format!("F{}: {} ({}){}", frame.saturating_add(1), ch_summary, ease, bd)
}

fn paint_motion_segments_and_diamonds(
    painter: &egui::Painter,
    t: &Tokens,
    params: &MotionTrackRowParams<'_>,
    all_keys: &[u32],
    selected_keys: Option<&BTreeSet<u32>>,
    active_drag: Option<&MotionKeyDragState>,
) {
    let cy = params.row_rect.center().y;
    for pair in all_keys.windows(2) {
        let (Some(&k0), Some(&k1)) = (pair.first(), pair.get(1)) else { continue };
        if (k1 as usize) < params.first_vis || (k0 as usize) > params.last_vis {
            continue;
        }
        let (_, _, all_hold) = summarize_motion_keys_at(params.motion, k0);
        let x0 = params.origin_x + (k0 as f32 + 0.5) * params.p;
        let x1 = params.origin_x + (k1 as f32 + 0.5) * params.p;
        let stroke = if !params.motion.enabled || all_hold {
            Stroke::new(1.5, t.card_border)
        } else {
            Stroke::new(2.0, t.accent.gamma_multiply(0.55))
        };
        painter.line_segment([pos2(x0, cy), pos2(x1, cy)], stroke);
    }

    let vis_keys = visible_key_slice(all_keys, params.first_vis, params.last_vis);
    let mut last_tick_x = f32::NEG_INFINITY;
    for &kf in vis_keys {
        let cx = params.origin_x + (kf as f32 + 0.5) * params.p;
        let is_sel = selected_keys.is_some_and(|s| s.contains(&kf));
        let (_, all_breakdown, _) = summarize_motion_keys_at(params.motion, kf);
        let (fill, stroke) = if is_sel {
            (t.accent, Stroke::new(1.2, t.text))
        } else if all_breakdown {
            (t.accent_soft, Stroke::new(1.2, t.accent_text))
        } else if params.motion.enabled {
            (t.warning, Stroke::new(0.8, t.card_border))
        } else {
            (t.text_dim, Stroke::new(0.8, t.card_border))
        };
        if params.p < 4.0 {
            if !is_sel && cx - last_tick_x < 2.0 {
                continue;
            }
            painter.line_segment([pos2(cx, cy - 5.0), pos2(cx, cy + 5.0)], Stroke::new(1.5, fill));
            last_tick_x = cx;
        } else {
            painter.add(Shape::convex_polygon(diamond_points(pos2(cx, cy), 4.2), fill, stroke));
        }
    }

    if let Some(drag) = active_drag
        && drag.delta != 0
    {
        let ghost_fill = t.accent.gamma_multiply(0.25);
        let ghost_stroke = Stroke::new(1.3, t.accent_text);
        for &kf in &drag.frames {
            let dest = i64::from(kf) + i64::from(drag.delta);
            if dest < 0 {
                continue;
            }
            let gx = params.origin_x + (dest as f32 + 0.5) * params.p;
            if params.p < 4.0 {
                painter.line_segment([pos2(gx, cy - 5.5), pos2(gx, cy + 5.5)], ghost_stroke);
            } else {
                painter.add(Shape::convex_polygon(diamond_points(pos2(gx, cy), 4.2), ghost_fill, ghost_stroke));
            }
        }
        let anchor_dest = (i64::from(drag.grab_frame) + i64::from(drag.delta)).max(0);
        let label_x = params.origin_x + (anchor_dest as f32 + 0.5) * params.p + 8.0;
        let offset_txt = if drag.delta > 0 { format!("+{}f", drag.delta) } else { format!("{}f", drag.delta) };
        painter.text(pos2(label_x, cy), Align2::LEFT_CENTER, offset_txt, FontId::monospace(9.5), t.accent_text);
    }
}

fn handle_motion_row_click(
    ui: &egui::Ui,
    params: &MotionTrackRowParams<'_>,
    all_keys: &[u32],
    pos: Pos2,
    selection: &mut TimelineSelection,
    motion_ui: &mut MotionRowUiState<'_>,
    out: &mut StripActions,
) {
    let lid = params.layer.id;
    let max_idx = params.len.saturating_sub(1);
    if let Some(kf) = hit_test_motion_key(all_keys, params.first_vis, params.last_vis, params.origin_x, params.p, pos.x) {
        let mods = ui.input(|i| i.modifiers);
        if mods.shift {
            let anchor = motion_ui.key_anchor.filter(|(alid, _)| *alid == lid).map_or(kf, |(_, f)| f);
            let existing = motion_ui.selected_keys.as_ref().filter(|(slid, _)| *slid == lid).map(|(_, s)| s);
            let additive = mods.ctrl || mods.command;
            let set = select_motion_key_range(all_keys, anchor, kf, existing, additive);
            *motion_ui.selected_keys = Some((lid, set));
            *motion_ui.key_anchor = Some((lid, anchor));
        } else if mods.ctrl || mods.command {
            let mut set = motion_ui
                .selected_keys
                .as_ref()
                .filter(|(slid, _)| *slid == lid)
                .map(|(_, s)| s.clone())
                .unwrap_or_default();
            if !set.remove(&kf) {
                set.insert(kf);
            }
            *motion_ui.selected_keys = (!set.is_empty()).then_some((lid, set));
            *motion_ui.key_anchor = Some((lid, kf));
        } else {
            let mut set = BTreeSet::new();
            set.insert(kf);
            *motion_ui.selected_keys = Some((lid, set));
            *motion_ui.key_anchor = Some((lid, kf));
        }
        selection.clear();
        let target = (kf as usize).min(max_idx);
        out.stop = true;
        out.scrubbed_frame = Some(target);
        out.scrub_is_drag = false;
        if target != params.cur {
            out.actions.push(("timeline.setFrame", json!({ "frame": target })));
        }
        if !params.is_active_layer {
            out.actions.push(("layer.select", json!({ "layer": lid.0 })));
        }
    } else {
        *motion_ui.selected_keys = None;
        let target = (((pos.x - params.origin_x) / params.p).floor() as isize).clamp(0, max_idx as isize) as usize;
        out.stop = true;
        out.scrubbed_frame = Some(target);
        out.scrub_is_drag = false;
        if target != params.cur {
            out.actions.push(("timeline.setFrame", json!({ "frame": target })));
        }
        if !params.is_active_layer {
            out.actions.push(("layer.select", json!({ "layer": lid.0 })));
        }
    }
}

fn handle_motion_row_drag(
    ui: &egui::Ui,
    resp: &egui::Response,
    params: &MotionTrackRowParams<'_>,
    all_keys: &[u32],
    selection: &mut TimelineSelection,
    motion_ui: &mut MotionRowUiState<'_>,
    out: &mut StripActions,
) {
    let lid = params.layer.id;
    if resp.drag_started()
        && !params.locked
        && !ui.input(|i| i.pointer.secondary_down() || i.pointer.middle_down())
        && let Some(pos) = ui.input(|i| i.pointer.press_origin().or_else(|| i.pointer.interact_pos()))
        && let Some(kf) = hit_test_motion_key(all_keys, params.first_vis, params.last_vis, params.origin_x, params.p, pos.x)
    {
        let frames: Vec<u32> = match motion_ui.selected_keys.as_ref() {
            Some((slid, set)) if *slid == lid && set.contains(&kf) => set.iter().copied().collect(),
            _ => {
                let mut set = BTreeSet::new();
                set.insert(kf);
                *motion_ui.selected_keys = Some((lid, set));
                *motion_ui.key_anchor = Some((lid, kf));
                vec![kf]
            }
        };
        selection.clear();
        *motion_ui.key_drag = Some(MotionKeyDragState {
            layer_id: lid,
            grab_frame: kf,
            frames,
            start_x: pos.x,
            delta: 0,
        });
    }
    if resp.dragged()
        && let Some(drag) = motion_ui.key_drag.as_mut()
        && drag.layer_id == lid
    {
        ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
        if let Some(pos) = resp.interact_pointer_pos().or_else(|| ui.input(|i| i.pointer.interact_pos().or_else(|| i.pointer.latest_pos()))) {
            let raw_delta = ((pos.x - drag.start_x) / params.p).round() as i32;
            let max_frame = params.len.saturating_sub(1).min(u32::MAX as usize) as u32;
            drag.delta = clamp_motion_drag_delta(&drag.frames, raw_delta, max_frame);
        }
    }
    if resp.drag_stopped()
        && motion_ui.key_drag.as_ref().is_some_and(|d| d.layer_id == lid)
        && let Some(drag) = motion_ui.key_drag.take()
        && drag.delta != 0
        && !drag.frames.is_empty()
    {
        out.stop = true;
        out.actions.push((
            "animation.motion.moveKeys",
            json!({ "layer": lid.0, "frames": drag.frames, "delta": drag.delta }),
        ));
        shift_selected_motion_keys(motion_ui.selected_keys, lid, drag.delta);
        if let Some((alid, af)) = *motion_ui.key_anchor
            && alid == lid
            && let Some(nf) = i64::from(af).checked_add(i64::from(drag.delta)).and_then(|v| u32::try_from(v).ok())
        {
            *motion_ui.key_anchor = Some((lid, nf));
        }
    }
}

fn show_motion_key_context_menu(
    resp: &egui::Response,
    ctx_id: egui::Id,
    params: &MotionTrackRowParams<'_>,
    all_keys: &[u32],
    selected_keys: Option<&BTreeSet<u32>>,
    out: &mut StripActions,
) {
    let lid = params.layer.id;
    let locked = params.locked;
    resp.context_menu(|ui| {
        ui.set_min_width(210.0);
        let ctx_frame = ui.ctx().data(|d| d.get_temp::<u32>(ctx_id)).unwrap_or(params.cur as u32);
        let has_key = all_keys.binary_search(&ctx_frame).is_ok();
        if has_key {
            let target_frames: Vec<u32> = match selected_keys {
                Some(set) if set.contains(&ctx_frame) => set.iter().copied().collect(),
                _ => vec![ctx_frame],
            };
            let all_breakdown = !target_frames.is_empty()
                && target_frames.iter().all(|&tf| summarize_motion_keys_at(params.motion, tf).1);
            let cur_interp = (target_frames.len() == 1).then(|| uniform_interp_at(params.motion, ctx_frame)).flatten();
            ui.add_enabled_ui(!locked, |ui| {
                ui.menu_button(tl!("Interpolation"), |ui| {
                    for &(mode, label, mode_id) in &INTERP_MENU_CHOICES {
                        if ui.selectable_label(cur_interp == Some(mode), tl!(label)).clicked() {
                            out.stop = true;
                            out.actions.push((
                                "animation.motion.setInterp",
                                json!({ "layer": lid.0, "frames": target_frames, "interp": mode_id }),
                            ));
                            ui.close();
                        }
                    }
                });
            });
            let bd_label = if all_breakdown { tl!("Unmark Breakdown") } else { tl!("Toggle Breakdown") };
            if ui.add_enabled(!locked, egui::Button::new(bd_label)).clicked() {
                out.stop = true;
                out.actions.push((
                    "animation.motion.setInterp",
                    json!({ "layer": lid.0, "frames": target_frames, "breakdown": !all_breakdown }),
                ));
                ui.close();
            }
            if ui.add_enabled(!locked, egui::Button::new(tl!("Delete Keyframe(s)"))).clicked() {
                out.stop = true;
                out.actions.push((
                    "animation.motion.deleteKey",
                    json!({ "layer": lid.0, "frames": target_frames }),
                ));
                ui.close();
            }
            ui.separator();
            show_repeat_keyframes_submenu(ui, params.layer, locked, out);
            ui.separator();
            open_motion_panel_menu_items(ui, lid, params.is_active_layer, out);
        } else {
            if ui.add_enabled(!locked, egui::Button::new(tl!("Key All Transform Channels Here"))).clicked() {
                let pose = params.motion.eval_transform_at(ctx_frame as usize, params.layer.z_depth);
                let depth_z = pose.depth_z.unwrap_or(params.layer.z_depth);
                out.stop = true;
                out.actions.push((
                    "animation.motion.setKey",
                    json!({
                        "layer": lid.0,
                        "frame": ctx_frame,
                        "channels": {
                            "posX": pose.pos_x,
                            "posY": pose.pos_y,
                            "depthZ": depth_z,
                            "scaleX": pose.scale_x,
                            "scaleY": pose.scale_y,
                            "rotation": pose.rotation,
                            "opacity": pose.opacity,
                        }
                    }),
                ));
                ui.close();
            }
            show_repeat_keyframes_submenu(ui, params.layer, locked, out);
            open_motion_panel_menu_items(ui, lid, params.is_active_layer, out);
            ui.separator();
            if ui.add_enabled(!locked, egui::Button::new(tl!("Clear All Motion Keys"))).clicked() {
                out.stop = true;
                out.actions.push((
                    "animation.motion.clearTrack",
                    json!({ "layer": lid.0, "scope": "all" }),
                ));
                ui.close();
            }
        }
    });
}

/// Shared Repeat Keyframes (post-infinity) submenu for Motion sub-rows and KEYED layer menus.
pub(crate) fn show_repeat_keyframes_submenu(ui: &mut egui::Ui, layer: &Layer, locked: bool, out: &mut StripActions) {
    let motion_channels: Vec<photocraft_doc::AnimChannelId> = layer
        .anim_motion
        .as_deref()
        .map(|m| m.tracks.iter().filter(|(_, tr)| !tr.is_empty()).map(|(&ch, _)| ch).collect())
        .unwrap_or_default();
    let mut puppet_channels: Vec<(u32, &'static str)> = Vec::new();
    if let Some(p) = layer.anim_puppet.as_deref() {
        for pin in &p.pins {
            if !pin.dx.is_empty() {
                puppet_channels.push((pin.id.0, "dx"));
            }
            if !pin.dy.is_empty() {
                puppet_channels.push((pin.id.0, "dy"));
            }
            if !pin.rotate.is_empty() {
                puppet_channels.push((pin.id.0, "rotate"));
            }
        }
    }
    if motion_channels.is_empty() && puppet_channels.is_empty() {
        return;
    }
    let cur_mode = layer
        .anim_motion
        .as_deref()
        .and_then(|m| m.tracks.values().find(|tr| !tr.is_empty()).map(|tr| tr.post_infinity))
        .or_else(|| {
            layer.anim_puppet.as_deref().and_then(|p| {
                p.pins.iter().find_map(|pin| {
                    if !pin.dx.is_empty() {
                        Some(pin.dx.post_infinity)
                    } else if !pin.dy.is_empty() {
                        Some(pin.dy.post_infinity)
                    } else if !pin.rotate.is_empty() {
                        Some(pin.rotate.post_infinity)
                    } else {
                        None
                    }
                })
            })
        });
    let choices = [
        (photocraft_doc::InfinityMode::Constant, "Off (Constant)", "constant"),
        (photocraft_doc::InfinityMode::Cycle, "Loop (Cycle)", "cycle"),
        (photocraft_doc::InfinityMode::Oscillate, "Ping-Pong (Oscillate)", "oscillate"),
    ];
    ui.add_enabled_ui(!locked, |ui| {
        ui.menu_button(tl!("Repeat Keyframes"), |ui| {
            for (mode, label, mode_id) in choices {
                if ui.selectable_label(cur_mode == Some(mode), tl!(label)).clicked() {
                    out.stop = true;
                    for &ch in &motion_channels {
                        out.actions.push((
                            "animation.motion.setInfinity",
                            json!({ "layer": layer.id.0, "channel": ch.id(), "post": mode_id }),
                        ));
                    }
                    for &(pin_id, ch_name) in &puppet_channels {
                        out.actions.push((
                            "animation.puppet.setInfinity",
                            json!({ "layer": layer.id.0, "pinId": pin_id, "channel": ch_name, "post": mode_id }),
                        ));
                    }
                    ui.close();
                }
            }
        });
    });
}

fn open_motion_panel_menu_items(ui: &mut egui::Ui, lid: LayerId, is_active_layer: bool, out: &mut StripActions) {
    if ui.button(tl!("Open Layer Motion")).clicked() {
        if !is_active_layer {
            out.actions.push(("layer.select", json!({ "layer": lid.0 })));
        }
        out.open_panel_cmds.push(("window.panel.layerMotion", true));
        ui.close();
    }
    if ui.button(tl!("Open Graph Editor")).clicked() {
        if !is_active_layer {
            out.actions.push(("layer.select", json!({ "layer": lid.0 })));
        }
        out.open_layer_graph = Some(lid);
        ui.close();
    }
}

/// Renders and handles all pointer interactions on a single 20px Motion Keys track row
/// (shared between Multi-Track Stack View and Single-Row View).
pub(crate) fn paint_and_interact_motion_row(
    ui: &mut egui::Ui,
    t: &Tokens,
    params: &MotionTrackRowParams<'_>,
    selection: &mut TimelineSelection,
    motion_ui: &mut MotionRowUiState<'_>,
    out: &mut StripActions,
) {
    if params.row_rect.width() <= 0.0 || params.row_rect.height() <= 0.0 {
        return;
    }
    let lid = params.layer.id;
    let all_keys = params.motion.all_key_frames();
    let painter = ui.painter().with_clip_rect(params.row_rect);
    painter.rect_filled(params.row_rect, CornerRadius::ZERO, t.chrome);
    painter.line_segment(
        [params.row_rect.left_bottom(), params.row_rect.right_bottom()],
        Stroke::new(1.0, t.card_border),
    );

    let sel_for_layer = motion_ui.selected_keys.as_ref().filter(|(slid, _)| *slid == lid).map(|(_, s)| s);
    let drag_for_layer = motion_ui.key_drag.as_ref().filter(|d| d.layer_id == lid);
    paint_motion_segments_and_diamonds(&painter, t, params, &all_keys, sel_for_layer, drag_for_layer);

    if (params.first_vis..=params.last_vis).contains(&params.cur) {
        let ph_x = params.origin_x + (params.cur as f32 + 0.5) * params.p;
        painter.line_segment(
            [pos2(ph_x, params.row_rect.top()), pos2(ph_x, params.row_rect.bottom())],
            Stroke::new(1.5, playhead_color(t)),
        );
    }

    let mut resp = ui.interact(
        params.row_rect,
        ui.make_persistent_id(("tl-motion-row", params.id_scope, lid.0)),
        Sense::click_and_drag(),
    );
    let access_name = format!("Motion keys {}", params.layer.name);
    resp.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Group, true, access_name.clone()));

    if resp.hovered()
        && let Some(hpos) = ui.input(|i| i.pointer.hover_pos())
        && let Some(kf) = hit_test_motion_key(&all_keys, params.first_vis, params.last_vis, params.origin_x, params.p, hpos.x)
    {
        if !params.locked {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
        }
        resp = resp.on_hover_text(format_key_tooltip(params.motion, kf));
    }

    handle_motion_row_drag(ui, &resp, params, &all_keys, selection, motion_ui, out);

    if resp.clicked()
        && let Some(pos) = resp.interact_pointer_pos().or_else(|| ui.input(|i| i.pointer.interact_pos()))
    {
        handle_motion_row_click(ui, params, &all_keys, pos, selection, motion_ui, out);
    }

    let ctx_id = egui::Id::unique(("tl-motion-ctx-frame", params.id_scope, lid.0));
    if resp.secondary_clicked()
        && let Some(pos) = resp.interact_pointer_pos().or_else(|| ui.input(|i| i.pointer.interact_pos()))
    {
        let max_idx = params.len.saturating_sub(1);
        let frame_at = hit_test_motion_key(&all_keys, params.first_vis, params.last_vis, params.origin_x, params.p, pos.x)
            .unwrap_or_else(|| (((pos.x - params.origin_x) / params.p).floor() as isize).clamp(0, max_idx as isize) as u32);
        ui.ctx().data_mut(|d| d.insert_temp(ctx_id, frame_at));
    }

    let sel_snapshot = motion_ui.selected_keys.as_ref().filter(|(slid, _)| *slid == lid).map(|(_, s)| s);
    show_motion_key_context_menu(&resp, ctx_id, params, &all_keys, sel_snapshot, out);
}

/// Parameters for the collapsible Single-Row Motion Keys strip rendered below the frame strip.
pub(crate) struct SingleRowMotionStripParams<'a> {
    pub layer: &'a Layer,
    pub motion: &'a LayerMotion,
    pub locked: bool,
    pub total_w: f32,
    pub vis: Rect,
    pub origin_x: f32,
    pub p: f32,
    pub len: usize,
    pub cur: usize,
    pub first_vis: usize,
    pub last_vis: usize,
}

/// Renders the collapsible Single-Row Motion strip directly below `strip_rect` when the active
/// layer has LayerMotion keys. Allocates zero height when there are no keys.
pub(crate) fn paint_single_row_motion_strip(
    ui: &mut egui::Ui,
    t: &Tokens,
    params: &SingleRowMotionStripParams<'_>,
    selection: &mut TimelineSelection,
    motion_ui: &mut MotionRowUiState<'_>,
    out: &mut StripActions,
) {
    let key_count = params.motion.all_key_frames().len();
    if key_count == 0 {
        return;
    }
    let collapsed = motion_ui.single_row_collapsed;
    let h = if collapsed { MOTION_COLLAPSED_BAR_H } else { MOTION_ROW_H };
    let (full_rect, _) = ui.allocate_exact_size(vec2(params.total_w, h), Sense::hover());

    let vis_row = Rect::from_min_max(
        pos2(params.vis.left(), full_rect.top()),
        pos2(params.vis.right().max(params.vis.left() + 1.0), full_rect.bottom()),
    );
    ui.painter().with_clip_rect(vis_row).rect_filled(vis_row, CornerRadius::ZERO, t.chrome);
    ui.painter().with_clip_rect(vis_row).line_segment(
        [vis_row.left_bottom(), vis_row.right_bottom()],
        Stroke::new(1.0, t.card_border),
    );

    let pill_label = format!("Motion ({key_count})");
    let pill_w = (pill_label.len() as f32 * 6.0 + 22.0).clamp(72.0, (params.vis.width() - 6.0).max(72.0));
    let pill_h = (h - 2.0).max(10.0);
    let pill_rect = Rect::from_min_size(pos2(params.vis.left() + 2.0, full_rect.top() + (h - pill_h) * 0.5), vec2(pill_w, pill_h));

    if !collapsed {
        let track_left = (pill_rect.right() + 2.0).min(vis_row.right());
        let track_rect = Rect::from_min_max(pos2(track_left, full_rect.top()), pos2(vis_row.right(), full_rect.bottom()));
        if track_rect.width() > 2.0 {
            let row_params = MotionTrackRowParams {
                layer: params.layer,
                motion: params.motion,
                locked: params.locked,
                is_active_layer: true,
                row_rect: track_rect,
                origin_x: params.origin_x,
                p: params.p,
                len: params.len,
                cur: params.cur,
                first_vis: params.first_vis,
                last_vis: params.last_vis,
                id_scope: "single",
            };
            paint_and_interact_motion_row(ui, t, &row_params, selection, motion_ui, out);
        }
    }

    let pill_resp = ui.interact(pill_rect, ui.make_persistent_id("tl-single-motion-pill"), Sense::click());
    let fill = if pill_resp.hovered() { t.hover } else { t.card };
    ui.painter().rect_filled(pill_rect, CornerRadius::from(3.0), fill);
    ui.painter().rect_stroke(pill_rect, CornerRadius::from(3.0), Stroke::new(1.0, t.card_border), StrokeKind::Inside);
    let chev_rect = Rect::from_min_size(pos2(pill_rect.left() + 2.0, pill_rect.top()), vec2(12.0, pill_rect.height()));
    let chev_icon = if collapsed { "chevron-right" } else { "chevron-down" };
    let tint = if params.motion.enabled { t.warning } else { t.text_dim };
    crate::icons::paint(ui, chev_rect, chev_icon, 9.5, tint);
    let txt_rect = Rect::from_min_max(pos2(chev_rect.right() + 1.0, pill_rect.top()), pos2(pill_rect.right() - 2.0, pill_rect.bottom()));
    ui.painter().with_clip_rect(txt_rect).text(
        pos2(txt_rect.left(), pill_rect.center().y),
        Align2::LEFT_CENTER,
        &pill_label,
        FontId::proportional(9.5),
        t.text,
    );
    let tip = if collapsed { tl!("Expand Layer Motion keys strip") } else { tl!("Collapse Layer Motion keys strip") };
    let pill_resp = pill_resp.on_hover_text(tip);
    let access = format!("Toggle motion strip {}", params.layer.name);
    pill_resp.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Button, true, access.clone()));
    if pill_resp.clicked() {
        out.toggle_single_row_motion_collapsed = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PhotocraftApp;
    use crate::panels::timeline_stack::{
        StackRowInfo, StackVisualRowKind, build_stack_visual_rows, visible_visual_row_range, visual_row_at_y,
    };
    use crate::panels::timeline_ui::{TimelineViewMode, docked_panel, handle_timeline_escape, windows};
    use egui_kittest::{Harness, kittest::Queryable};

    fn make_row(id: u64, name: &str, has_motion_keys: bool, motion_enabled: bool) -> StackRowInfo {
        StackRowInfo {
            id: LayerId(id),
            name: name.to_owned(),
            visible: true,
            is_video: true,
            is_precomp: false,
            is_group: false,
            has_anim_fx: false,
            has_motion_keys,
            has_puppet_keys: false,
            motion_enabled,
            depth: 0,
            collapsed: false,
            descendant_video_ids: Vec::new(),
        }
    }

    #[test]
    fn motion_drag_delta_clamp_and_range_selection_respect_bounds() {
        // Clamp prevents negative frames and upper overflow.
        let frames = vec![4, 8, 12];
        assert_eq!(clamp_motion_drag_delta(&frames, -10, 20), -4);
        assert_eq!(clamp_motion_drag_delta(&frames, -4, 20), -4);
        assert_eq!(clamp_motion_drag_delta(&frames, 15, 20), 8);
        assert_eq!(clamp_motion_drag_delta(&frames, 3, 20), 3);
        assert_eq!(clamp_motion_drag_delta(&[], 5, 20), 0);

        // Range selection selects exact keyframe interval (replace and additive).
        let all_keys = vec![0, 3, 6, 9, 15];
        let rep = select_motion_key_range(&all_keys, 3, 9, None, false);
        assert_eq!(rep, BTreeSet::from([3, 6, 9]));
        let rev = select_motion_key_range(&all_keys, 9, 3, None, false);
        assert_eq!(rev, BTreeSet::from([3, 6, 9]));
        let existing = BTreeSet::from([0]);
        let add = select_motion_key_range(&all_keys, 6, 15, Some(&existing), true);
        assert_eq!(add, BTreeSet::from([0, 6, 9, 15]));

        // Shift selected motion keys cleanly for matching layer only.
        let mut sel = Some((LayerId(7), BTreeSet::from([3, 6, 9])));
        shift_selected_motion_keys(&mut sel, LayerId(99), 2);
        assert_eq!(sel, Some((LayerId(7), BTreeSet::from([3, 6, 9]))));
        shift_selected_motion_keys(&mut sel, LayerId(7), 2);
        assert_eq!(sel, Some((LayerId(7), BTreeSet::from([5, 8, 11]))));
        shift_selected_motion_keys(&mut sel, LayerId(7), -5);
        assert_eq!(sel, Some((LayerId(7), BTreeSet::from([0, 3, 6]))));
    }

    #[test]
    fn stack_visual_rows_handle_mixed_heights_virtualization_and_y_hit_test() {
        let rows = vec![
            make_row(1, "Keyed Expanded", true, true),
            make_row(2, "Unkeyed", false, false),
            make_row(3, "Keyed Collapsed", true, true),
            make_row(4, "Keyed Expanded 2", true, false),
        ];
        // Even if an unkeyed layer id is in expanded_layers, it must add 0 motion sub-rows.
        let expanded = BTreeSet::from([1u64, 2u64, 4u64]);
        let (vrows, total_h) = build_stack_visual_rows(&rows, &expanded);

        assert_eq!(vrows.len(), 6);
        assert_eq!(vrows[0].kind, StackVisualRowKind::Layer(0));
        assert_eq!((vrows[0].y_top, vrows[0].height), (0.0, 26.0));
        assert_eq!(vrows[1].kind, StackVisualRowKind::MotionSubRow(0));
        assert_eq!((vrows[1].y_top, vrows[1].height), (26.0, MOTION_ROW_H));
        assert_eq!(vrows[2].kind, StackVisualRowKind::Layer(1));
        assert_eq!((vrows[2].y_top, vrows[2].height), (46.0, 26.0));
        assert_eq!(vrows[3].kind, StackVisualRowKind::Layer(2));
        assert_eq!((vrows[3].y_top, vrows[3].height), (72.0, 26.0));
        assert_eq!(vrows[4].kind, StackVisualRowKind::Layer(3));
        assert_eq!((vrows[4].y_top, vrows[4].height), (98.0, 26.0));
        assert_eq!(vrows[5].kind, StackVisualRowKind::MotionSubRow(3));
        assert_eq!((vrows[5].y_top, vrows[5].height), (124.0, MOTION_ROW_H));
        assert_eq!(total_h, 144.0);

        // Y hit-testing across mixed 26px / 20px rows.
        assert_eq!(visual_row_at_y(&vrows, -1.0), None);
        assert_eq!(visual_row_at_y(&vrows, 0.0), Some(0));
        assert_eq!(visual_row_at_y(&vrows, 25.5), Some(0));
        assert_eq!(visual_row_at_y(&vrows, 26.0), Some(1));
        assert_eq!(visual_row_at_y(&vrows, 45.9), Some(1));
        assert_eq!(visual_row_at_y(&vrows, 46.0), Some(2));
        assert_eq!(visual_row_at_y(&vrows, 124.0), Some(5));
        assert_eq!(visual_row_at_y(&vrows, 144.0), None);

        // Virtualized range slicing.
        assert_eq!(visible_visual_row_range(&vrows, 0.0, 46.0), Some((0, 1)));
        assert_eq!(visible_visual_row_range(&vrows, 26.0, 72.0), Some((1, 2)));
        assert_eq!(visible_visual_row_range(&vrows, 50.0, 130.0), Some((2, 5)));
        assert_eq!(visible_visual_row_range(&vrows, 144.0, 200.0), None);
    }

    fn timeline_harness(mut app: PhotocraftApp) -> Harness<'static, PhotocraftApp> {
        app.ui.timeline.open = true;
        app.ui.timeline.docked_bottom = true;
        app.last_canvas_rect = Rect::from_min_size(Pos2::ZERO, vec2(1000.0, 700.0));
        let mut h = Harness::builder().with_size(vec2(1000.0, 700.0)).with_step_dt(0.01).build_ui_state(
            |ui, app| {
                if !ui.ctx().fonts(|f| f.families().contains(&egui::FontFamily::Name("medium".into()))) {
                    return;
                }
                docked_panel(app, ui);
                windows(app, ui.ctx());
            },
            app,
        );
        PhotocraftApp::setup_context(&h.ctx, crate::theme::ThemeKind::ALL[0]);
        h.run_steps(2);
        h
    }

    #[test]
    fn motion_row_renders_in_single_row_and_stack_view_and_escape_cancels_drag_and_selection() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({ "width": 128, "height": 72 })).expect("new doc");
        app.run("timeline.create", json!({ "duration": 12, "fps": 24.0 })).expect("timeline");
        app.run("layer.new.layer", json!({})).expect("anim layer");

        let (layer_id, layer_name) = {
            let st = app.session.active().expect("active doc");
            let lid = st.active_layer.expect("active layer");
            let name = st.doc.layer(lid).expect("layer").name.clone();
            (lid, name)
        };
        let single_pill_label = format!("Toggle motion strip {layer_name}");
        let stack_tog_label = format!("Toggle motion row {layer_name}");
        let motion_row_label = format!("Motion keys {layer_name}");

        let mut h = timeline_harness(app);

        // (a) Layer without motion keys adds 0 motion strip/toggle/sub-row in Single-Row & Stack View.
        assert!(h.query_by_label(&single_pill_label).is_none());
        assert!(h.query_by_label(&motion_row_label).is_none());
        h.state_mut().ui.timeline.view_mode = TimelineViewMode::StackAll;
        h.run_steps(2);
        assert!(h.query_by_label(&stack_tog_label).is_none());
        assert!(h.query_by_label(&motion_row_label).is_none());

        // (b) After animation.motion.setKey, Single-Row strip and Stack View toggle appear and expand a 20px sub-row.
        h.state_mut()
            .run("animation.motion.setKey", json!({ "layer": layer_id.0, "frame": 2, "channel": "posX", "value": 24.0 }))
            .expect("set posX key");
        h.state_mut()
            .run("animation.motion.setKey", json!({ "layer": layer_id.0, "frame": 6, "channel": "posX", "value": 80.0 }))
            .expect("set second posX key");

        h.state_mut().ui.timeline.view_mode = TimelineViewMode::SingleRow;
        h.run_steps(2);
        assert!(h.query_by_label(&single_pill_label).is_some(), "Single-Row motion pill should appear");
        assert!(h.query_by_label(&motion_row_label).is_some(), "Expanded Single-Row motion track should appear");

        h.state_mut().ui.timeline.view_mode = TimelineViewMode::StackAll;
        h.run_steps(2);
        assert!(h.query_by_label(&stack_tog_label).is_some(), "Stack View motion row toggle should appear");
        assert!(h.query_by_label(&motion_row_label).is_none(), "Stack View motion sub-row starts collapsed");

        h.get_by_label(&stack_tog_label).click();
        h.run_steps(2);
        assert!(h.state().ui.timeline.expanded_motion_layers.contains(&layer_id.0));
        assert!(h.query_by_label(&motion_row_label).is_some(), "Clicking toggle expands the 20px motion sub-row");

        // (c) Esc cancels active motion_key_drag without mutating keys, and subsequent Esc clears motion_key_selection.
        {
            let tl = &mut h.state_mut().ui.timeline;
            tl.motion_key_selection = Some((layer_id, BTreeSet::from([2u32, 6u32])));
            tl.motion_key_anchor = Some((layer_id, 2u32));
            tl.motion_key_drag = Some(MotionKeyDragState {
                layer_id,
                grab_frame: 2,
                frames: vec![2, 6],
                start_x: 100.0,
                delta: 3,
            });
        }
        let esc_ctx = egui::Context::default();
        PhotocraftApp::setup_context(&esc_ctx, crate::theme::ThemeKind::ALL[0]);
        let esc_event = egui::Event::Key {
            key: egui::Key::Escape,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        };

        let mut esc1 = false;
        let _ = esc_ctx.run_ui(egui::RawInput { events: vec![esc_event.clone()], ..Default::default() }, |_| {
            esc1 = handle_timeline_escape(h.state_mut(), &esc_ctx);
        });
        assert!(esc1, "First Esc must cancel active motion_key_drag");
        assert!(h.state().ui.timeline.motion_key_drag.is_none());
        assert!(h.state().ui.timeline.motion_key_selection.is_some(), "Selection remains after cancelling drag");
        let keys_after_esc1 = h
            .state()
            .session
            .active()
            .expect("doc")
            .doc
            .layer(layer_id)
            .expect("layer")
            .anim_motion
            .as_deref()
            .expect("motion")
            .all_key_frames();
        assert_eq!(keys_after_esc1, vec![2, 6], "Cancelling drag must not mutate document keys");

        let mut esc2 = false;
        let _ = esc_ctx.run_ui(egui::RawInput { events: vec![esc_event], ..Default::default() }, |_| {
            esc2 = handle_timeline_escape(h.state_mut(), &esc_ctx);
        });
        assert!(esc2, "Second Esc must clear motion_key_selection");
        assert!(h.state().ui.timeline.motion_key_selection.is_none());
        assert!(h.state().ui.timeline.motion_key_anchor.is_none());
    }
}
