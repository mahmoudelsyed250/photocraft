//! Dedicated multi-track DAW-style Audio Studio panel:
//! - Single-row toolbar (+Import, +Track, Split, Play/Stop, Speed, Frame/Time, Fit All/Clip, Follow, 1x/1.5x/2x, Zoom, Scrub Settings)
//! - Pinned time ruler with work-area bar, interactive audio markers, and WASAPI playhead scrubbing
//! - Collapsible multi-track headers with Flat DAW Volume Bar (1 Undo per drag), M/S/L/W, Pan, WF Gain
//! - Reuses `timeline_audio::paint_audio_track_row` for full clip editing + Ctrl+Wheel / Shift+Wheel / Middle-Drag nav.

use std::collections::BTreeSet;

use egui::{Align2, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, Vec2, pos2, vec2};
use photocraft_doc::{AudioTimeline, AudioTrack, AudioTrackId, Timeline};
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::panels::timeline_audio::{
    AUDIO_COLOR_PRESETS, AUDIO_DROP_ZONE_H, AUDIO_ROW_H, AudioClipDrag, AudioMenuResult, AudioPanelSource,
    AudioToolbarOpts, AudioUiState, PLAYBACK_SPEEDS, ScrubOptions, audio_scrub_settings_ui, audio_scroll_frames,
    audio_track_live_height_preview, audio_tracks_hit_envelope, db_to_volume, effective_audio_track_height,
    format_db, paint_audio_drag_overlay, paint_audio_track_height_handle, paint_audio_track_row, paint_ms_toggle,
    paint_new_track_drop_zone, paint_pan_drag_pill, paint_ruler_markers, paint_track_add_button,
    paint_track_menu_button, paint_wf_gain_pill, render_audio_inline_rename, volume_to_db,
};
use crate::panels::timeline_ruler;
use crate::theme::Tokens;
use crate::timeline_ui::{
    AudioImportMode, TimelineSelection, apply_move_clips_to_new_track, apply_playback_toggle, clamp_pitch,
    playhead_color, select_audio_clips_from_reply, start_audio_import_dialog, start_playback_audio_at_current,
    sync_timeline_selection_from_app,
};

const RULER_H: f32 = 22.0;
const COLLAPSED_ROW_H: f32 = 24.0;
const MIN_STUDIO_PITCH: f32 = timeline_ruler::MIN_TIMELINE_PITCH;
const MAX_STUDIO_PITCH: f32 = timeline_ruler::MAX_TIMELINE_PITCH;

#[derive(Clone, Copy)]
enum StudioWorkDrag {
    NewRegion { anchor: usize, cur: usize },
    MoveStart { cur: usize, end: usize },
    MoveEnd { start: usize, cur: usize },
}

impl StudioWorkDrag {
    fn range(self, len: usize) -> (usize, usize) {
        let safe_len = len.max(1);
        match self {
            Self::NewRegion { anchor, cur } => {
                let lo = anchor.min(cur).min(safe_len.saturating_sub(1));
                let hi = (anchor.max(cur) + 1).max(lo + 2).min(safe_len).max(lo + 1);
                (lo, hi)
            }
            Self::MoveStart { cur, end } => {
                let hi = end.clamp(1, safe_len);
                let lo = cur.min(hi.saturating_sub(1));
                (lo, hi.max(lo + 1))
            }
            Self::MoveEnd { start, cur } => {
                let lo = start.min(safe_len.saturating_sub(1));
                let hi = cur.saturating_add(1).clamp(lo + 1, safe_len);
                (lo, hi)
            }
        }
    }
}

#[derive(Default)]
struct StudioCollect {
    actions: Vec<(&'static str, Value)>,
    stop_play: bool,
    toggle_play: bool,
    set_playback_speed: Option<f32>,
    scrubbed_frame: Option<usize>,
    scrub_is_drag: bool,
    open_import_dialog: bool,
    open_add_track_dialog: bool,
    open_import_on_track: Option<AudioTrackId>,
    move_clips_to_new_track: Option<Vec<(u64, f64)>>,
    open_marker_editor: Option<Option<u64>>,
    set_scrub_enabled: Option<bool>,
    set_scrub_exact_frame: Option<bool>,
    set_scrub_mute_backward: Option<bool>,
    set_scrub_volume: Option<f32>,
    set_scrub_window_ms: Option<f32>,
    fit_all: bool,
    fit_clip: bool,
    status_msg: Option<&'static str>,
}

impl StudioCollect {
    fn merge_audio(&mut self, a: AudioMenuResult) {
        if a.stop {
            self.stop_play = true;
        }
        self.actions.extend(a.actions);
        if a.open_import_dialog {
            self.open_import_dialog = true;
        }
        if a.open_add_track_dialog {
            self.open_add_track_dialog = true;
        }
        if a.open_import_on_track.is_some() {
            self.open_import_on_track = a.open_import_on_track;
        }
        if a.move_clips_to_new_track.is_some() {
            self.move_clips_to_new_track = a.move_clips_to_new_track;
        }
        if a.open_marker_editor.is_some() {
            self.open_marker_editor = a.open_marker_editor;
        }
        if let Some(jf) = a.jump_to_frame {
            self.scrubbed_frame = Some(jf);
            self.scrub_is_drag = false;
        }
        if let Some(sf) = a.scrubbed_frame {
            self.scrubbed_frame = Some(sf);
            self.scrub_is_drag = a.scrub_is_drag;
        }
        if a.set_scrub_enabled.is_some() {
            self.set_scrub_enabled = a.set_scrub_enabled;
        }
        if a.set_scrub_exact_frame.is_some() {
            self.set_scrub_exact_frame = a.set_scrub_exact_frame;
        }
        if a.set_scrub_mute_backward.is_some() {
            self.set_scrub_mute_backward = a.set_scrub_mute_backward;
        }
        if a.set_scrub_volume.is_some() {
            self.set_scrub_volume = a.set_scrub_volume;
        }
        if a.set_scrub_window_ms.is_some() {
            self.set_scrub_window_ms = a.set_scrub_window_ms;
        }
    }
}

fn clamp_studio_pitch(p: f32) -> f32 {
    if p.is_finite() { p.clamp(MIN_STUDIO_PITCH, MAX_STUDIO_PITCH) } else { clamp_pitch(24.0) }
}

fn row_height_for_scale(scale: f32) -> f32 {
    if scale <= 1.25 {
        AUDIO_ROW_H
    } else if scale <= 1.75 {
        80.0
    } else {
        120.0
    }
}

fn resolve_studio_split_targets(
    audio: Option<&AudioTimeline>,
    tl: &Timeline,
    selection: &TimelineSelection,
) -> Option<(Vec<u64>, f64)> {
    let audio = audio.filter(|a| !a.is_empty())?;
    let at_sec = tl.current as f64 / f64::from(tl.fps.max(1e-3));
    let can_split = |c: &photocraft_doc::AudioClip| at_sec > c.timeline_start_sec + 0.005 && at_sec < c.timeline_end_sec() - 0.005;
    let sel_ids = selection.selected_audio_clips();
    if !sel_ids.is_empty() {
        let mut from_sel = Vec::new();
        for tr in &audio.tracks {
            if tr.locked {
                continue;
            }
            for c in &tr.clips {
                if sel_ids.contains(&c.id) && can_split(c) {
                    from_sel.push(c.id.0);
                }
            }
        }
        if !from_sel.is_empty() {
            return Some((from_sel, at_sec));
        }
    }
    for tr in &audio.tracks {
        if tr.locked {
            continue;
        }
        if let Some(c) = tr.clips.iter().find(|c| can_split(c)) {
            return Some((vec![c.id.0], at_sec));
        }
    }
    None
}

fn selected_audio_frame_bounds(
    audio: Option<&AudioTimeline>,
    selection: &TimelineSelection,
    fps: f32,
    len: usize,
) -> Option<(usize, usize)> {
    let audio = audio?;
    let sel = selection.selected_audio_clips();
    if sel.is_empty() {
        return None;
    }
    let mut min_s = f64::INFINITY;
    let mut max_e = 0.0_f64;
    for tr in &audio.tracks {
        for c in &tr.clips {
            if sel.contains(&c.id) {
                min_s = min_s.min(c.timeline_start_sec);
                max_e = max_e.max(c.timeline_end_sec());
            }
        }
    }
    if !min_s.is_finite() || max_e <= min_s {
        return None;
    }
    let fps_f = f64::from(fps.max(1e-3));
    let start = ((min_s * fps_f).floor().max(0.0) as usize).min(len.saturating_sub(1));
    let end = ((max_e * fps_f).ceil().max(0.0) as usize).max(start + 1).min(len.max(1));
    Some((start, end))
}

struct ToolbarLeftCtx<'a> {
    t: &'a Tokens,
    tl: &'a Timeline,
    audio: Option<&'a AudioTimeline>,
    playing: bool,
    speed: f32,
    selection: &'a TimelineSelection,
    scrub_opts: AudioToolbarOpts,
    scrub_slider_w: f32,
}

fn paint_left_loop_button(ui: &mut egui::Ui, ctx: &ToolbarLeftCtx<'_>, out: &mut StudioCollect) {
    let len = ctx.tl.duration.max(1);
    let ws = ctx.tl.work_start.min(len.saturating_sub(1));
    let we = ctx.tl.work_end.clamp(ws + 1, len);
    let work_cropped = ws > 0 || we < len;
    let sel_bounds = selected_audio_frame_bounds(ctx.audio, ctx.selection, ctx.tl.fps, len);
    let loop_tip = if let Some((s0, s1)) = sel_bounds {
        if ws != s0 || we != s1 {
            format!("Loop Selected Clip(s) ({}..{})", s0 + 1, s1)
        } else {
            format!("Looping {}..{} - Click to reset full scene loop", ws + 1, we)
        }
    } else if work_cropped {
        format!("Looping {}..{} - Click to reset full scene loop", ws + 1, we)
    } else {
        "Loop Region (Select clip or Shift+Drag ruler)".to_string()
    };
    if crate::icons::button(ui, "rotate-cw", 22.0, work_cropped, &loop_tip).clicked() {
        if let Some((s0, s1)) = sel_bounds && (ws != s0 || we != s1) {
            out.actions.push(("timeline.setProps", json!({ "workStart": s0, "workEnd": s1 })));
            if ctx.tl.current < s0 || ctx.tl.current >= s1 {
                out.actions.push(("timeline.setFrame", json!({ "frame": s0 })));
            }
        } else if work_cropped {
            out.actions.push(("timeline.setProps", json!({ "workStart": 0, "workEnd": len })));
        } else {
            out.status_msg = Some("Select an audio clip or Shift+Drag the ruler to loop a region.");
        }
    }
}

fn paint_scrub_window_inline(ui: &mut egui::Ui, t: &Tokens, opts: AudioToolbarOpts, slider_w: f32, out: &mut StudioCollect) {
    let enabled = opts.scrub_enabled && !opts.scrub_exact_frame;
    let mut win_ms = opts.scrub_window_ms.round().clamp(20.0, 180.0) as i32;
    ui.add_enabled_ui(enabled, |ui| {
        ui.label(RichText::new(tl!("Scrub")).size(10.0).color(t.text_dim));
        ui.spacing_mut().slider_width = slider_w;
        let resp = ui
            .add(egui::Slider::new(&mut win_ms, 20..=180).suffix(" ms"))
            .on_hover_text(tl!("Audio Scrub Window (20..180 ms)"))
            .on_disabled_hover_text(tl!("Enable Audio Scrub and disable Exact 1-Frame Scrub to adjust window"));
        if resp.changed() {
            out.set_scrub_window_ms = Some(win_ms.clamp(20, 180) as f32);
        }
    });
}

fn paint_toolbar_left(ui: &mut egui::Ui, ctx: &ToolbarLeftCtx<'_>, out: &mut StudioCollect) {
    if crate::widgets::secondary_button(ui, tl!("+ Import Audio..."), 0.0).clicked() {
        out.stop_play = true;
        out.open_add_track_dialog = true;
    }
    if crate::widgets::secondary_button(ui, tl!("+ Track"), 0.0).clicked() {
        out.actions.push(("animation.audio.addTrack", json!({})));
    }
    let split_targets = resolve_studio_split_targets(ctx.audio, ctx.tl, ctx.selection);
    let split_resp = ui.add_enabled_ui(split_targets.is_some(), |ui| {
        crate::icons::button(ui, "scissors", 22.0, false, tl!("Split Audio at Playhead (S)"))
    });
    if split_resp.inner.clicked()
        && let Some((clip_ids, at_sec)) = split_targets
    {
        out.stop_play = true;
        out.actions.push(("animation.audio.split", json!({ "clipIds": clip_ids, "atSec": at_sec })));
    }
    ui.separator();
    let play_ic = if ctx.playing { "pause" } else { "play" };
    let play_tip = if ctx.playing { tl!("Pause (Space)") } else { tl!("Play (Space)") };
    if crate::icons::button(ui, play_ic, 22.0, ctx.playing, play_tip).clicked() {
        out.toggle_play = true;
    }
    if crate::icons::button(ui, "square", 22.0, false, tl!("Stop")).clicked() {
        if !ctx.playing {
            out.actions.push(("timeline.setFrame", json!({ "frame": 0 })));
        }
        out.stop_play = true;
    }
    paint_left_loop_button(ui, ctx, out);
    let spd_lbl = format!("{:.2}x", ctx.speed).replace(".00x", "x").replace(".50x", ".5x");
    let spd_resp = ui.add(egui::Button::new(RichText::new(&spd_lbl).monospace().size(10.5)));
    spd_resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, "Audio Studio playback speed"));
    egui::Popup::menu(&spd_resp).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside).show(|ui| {
        for s in PLAYBACK_SPEEDS {
            let lbl = format!("{s}x");
            if ui.selectable_label((ctx.speed - s).abs() < 1e-3, lbl).clicked() {
                out.set_playback_speed = Some(s);
                ui.close();
            }
        }
    });
    ui.separator();
    let len = ctx.tl.duration.max(1);
    let cur = ctx.tl.current.min(len - 1);
    let sec = cur as f64 / f64::from(ctx.tl.fps.max(1e-3));
    ui.label(
        RichText::new(format!("F {}/{} | {:.2}s", cur + 1, len, sec))
            .monospace()
            .size(10.5)
            .color(ctx.t.text_dim),
    );
    paint_scrub_window_inline(ui, ctx.t, ctx.scrub_opts, ctx.scrub_slider_w, out);
}

struct ToolbarRightCtx<'a> {
    t: &'a Tokens,
    has_selection: bool,
    pitch: &'a mut f32,
    row_scale: &'a mut f32,
    follow: &'a mut bool,
    sync_zoom_scroll: &'a mut bool,
    zoom_changed: &'a mut bool,
    sync_reenabled: &'a mut bool,
    zoom_slider_w: f32,
    scrub_opts: AudioToolbarOpts,
}

fn paint_right_fit_follow(ui: &mut egui::Ui, ctx: &mut ToolbarRightCtx<'_>, out: &mut StudioCollect, rtl: bool) {
    if rtl {
        let flw = ui.selectable_label(*ctx.follow, RichText::new(tl!("Follow")).size(10.0));
        if flw.on_hover_text(tl!("Auto-scroll horizontally to follow playhead")).clicked() {
            *ctx.follow = !*ctx.follow;
        }
        if ui.add_enabled(ctx.has_selection, egui::Button::new(RichText::new(tl!("Fit Clip")).size(10.0))).clicked() {
            out.fit_clip = true;
        }
        if ui.add(egui::Button::new(RichText::new(tl!("Fit All")).size(10.0))).clicked() {
            out.fit_all = true;
        }
    } else {
        if ui.add(egui::Button::new(RichText::new(tl!("Fit All")).size(10.0))).clicked() {
            out.fit_all = true;
        }
        if ui.add_enabled(ctx.has_selection, egui::Button::new(RichText::new(tl!("Fit Clip")).size(10.0))).clicked() {
            out.fit_clip = true;
        }
        let flw = ui.selectable_label(*ctx.follow, RichText::new(tl!("Follow")).size(10.0));
        if flw.on_hover_text(tl!("Auto-scroll horizontally to follow playhead")).clicked() {
            *ctx.follow = !*ctx.follow;
        }
    }
}

fn paint_right_heights(ui: &mut egui::Ui, row_scale: &mut f32, rtl: bool) {
    let items: [(f32, &str); 3] = if rtl {
        [(2.0_f32, "2x"), (1.5_f32, "1.5x"), (1.0_f32, "1x")]
    } else {
        [(1.0_f32, "1x"), (1.5_f32, "1.5x"), (2.0_f32, "2x")]
    };
    for (scale, lbl) in items {
        let active = (*row_scale - scale).abs() < 0.1;
        let btn = ui.selectable_label(active, RichText::new(lbl).monospace().size(10.0));
        btn.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, format!("Audio Studio height {lbl}")));
        if btn.clicked() {
            *row_scale = scale;
        }
    }
}

fn paint_right_zoom(ui: &mut egui::Ui, ctx: &mut ToolbarRightCtx<'_>, rtl: bool) {
    let mut draw_link = |ui: &mut egui::Ui| {
        let was_linked = *ctx.sync_zoom_scroll;
        let resp = timeline_ruler::paint_zoom_link_button(ui, ctx.sync_zoom_scroll);
        if resp.clicked() && !was_linked && *ctx.sync_zoom_scroll {
            *ctx.sync_reenabled = true;
        }
    };
    let mut draw_slider = |ui: &mut egui::Ui| {
        let z_resp = timeline_ruler::paint_log_zoom_slider(ui, ctx.pitch, MIN_STUDIO_PITCH, MAX_STUDIO_PITCH, Some(ctx.zoom_slider_w));
        if z_resp.changed() {
            *ctx.zoom_changed = true;
        }
        let _ = z_resp.on_hover_text(format!("Audio Studio Zoom: {}", timeline_ruler::format_pitch(*ctx.pitch)));
    };
    if rtl {
        draw_slider(ui);
        ui.label(RichText::new(tl!("Zoom")).size(10.0).color(ctx.t.text_dim));
        draw_link(ui);
    } else {
        draw_link(ui);
        ui.label(RichText::new(tl!("Zoom")).size(10.0).color(ctx.t.text_dim));
        draw_slider(ui);
    }
}

fn paint_right_scrub_settings(ui: &mut egui::Ui, t: &Tokens, scrub_opts: AudioToolbarOpts, out: &mut StudioCollect) {
    let scrub_resp = crate::icons::button(ui, "sliders-horizontal", 22.0, false, tl!("Audio Scrub Settings"));
    egui::Popup::menu(&scrub_resp).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside).show(|ui| {
        ui.set_min_width(240.0);
        let mut aud_res = AudioMenuResult::default();
        audio_scrub_settings_ui(ui, t, scrub_opts, &mut aud_res);
        out.merge_audio(aud_res);
    });
}

fn paint_toolbar_right(ui: &mut egui::Ui, ctx: &mut ToolbarRightCtx<'_>, out: &mut StudioCollect, rtl: bool) {
    if rtl {
        paint_right_scrub_settings(ui, ctx.t, ctx.scrub_opts, out);
        ui.separator();
        paint_right_zoom(ui, ctx, true);
        ui.separator();
        paint_right_heights(ui, ctx.row_scale, true);
        ui.separator();
        paint_right_fit_follow(ui, ctx, out, true);
    } else {
        paint_right_fit_follow(ui, ctx, out, false);
        ui.separator();
        paint_right_heights(ui, ctx.row_scale, false);
        ui.separator();
        paint_right_zoom(ui, ctx, false);
        ui.separator();
        paint_right_scrub_settings(ui, ctx.t, ctx.scrub_opts, out);
    }
}

fn work_drag_id() -> egui::Id {
    egui::Id::unique("as-work-drag")
}

struct RulerInteractionCtx<'a> {
    t: &'a Tokens,
    tl: &'a Timeline,
    ruler_rect: Rect,
    content_x0: f32,
    p: f32,
    len: usize,
    cur: usize,
    playing: bool,
    scroll_x: &'a mut f32,
    max_sx: f32,
    ruler_scrolled: &'a mut bool,
}

fn paint_ruler_drag_preview(painter: &egui::Painter, t: &Tokens, ctx: &RulerInteractionCtx<'_>, range: (usize, usize)) {
    let x0 = (ctx.content_x0 + range.0 as f32 * ctx.p).max(ctx.ruler_rect.left());
    let x1 = (ctx.content_x0 + range.1 as f32 * ctx.p).min(ctx.ruler_rect.right());
    if x1 > x0 {
        let preview = Rect::from_min_max(pos2(x0, ctx.ruler_rect.top()), pos2(x1, ctx.ruler_rect.bottom()));
        painter.rect_filled(preview, CornerRadius::ZERO, t.accent_soft.gamma_multiply(0.45));
        let top_bar = Rect::from_min_max(pos2(x0, ctx.ruler_rect.top()), pos2(x1, ctx.ruler_rect.top() + 2.5));
        painter.rect_filled(top_bar, CornerRadius::ZERO, t.accent);
    }
    for edge_x in [ctx.content_x0 + range.0 as f32 * ctx.p, ctx.content_x0 + range.1 as f32 * ctx.p] {
        if (ctx.ruler_rect.left()..=ctx.ruler_rect.right()).contains(&edge_x) {
            painter.line_segment(
                [pos2(edge_x, ctx.ruler_rect.top()), pos2(edge_x, ctx.ruler_rect.bottom())],
                Stroke::new(1.5, t.accent_border),
            );
        }
    }
}

fn update_ruler_work_drag(
    ui: &egui::Ui,
    resp: &egui::Response,
    ctx: &RulerInteractionCtx<'_>,
    out: &mut StudioCollect,
) -> (Option<(usize, usize)>, bool) {
    let len = ctx.len.max(1);
    let ws = ctx.tl.work_start.min(len.saturating_sub(1));
    let we = ctx.tl.work_end.clamp(ws + 1, len);
    let cropped = ws > 0 || we < len;
    if resp.double_clicked() && cropped {
        ui.ctx().data_mut(|d| d.remove::<StudioWorkDrag>(work_drag_id()));
        out.actions.push(("timeline.setProps", json!({ "workStart": 0, "workEnd": len })));
        return (None, true);
    }
    let wx0 = ctx.content_x0 + ws as f32 * ctx.p;
    let wx1 = ctx.content_x0 + we as f32 * ctx.p;
    let shift_down = ui.input(|i| i.modifiers.shift);
    let edge_hit = |x: f32| -> Option<bool> {
        if !cropped || shift_down {
            return None;
        }
        let d0 = (x - wx0).abs();
        let d1 = (x - wx1).abs();
        if d0 <= 6.0 && d0 <= d1 {
            Some(true)
        } else if d1 <= 6.0 {
            Some(false)
        } else {
            None
        }
    };
    if let Some(hover) = resp.hover_pos() && edge_hit(hover.x).is_some() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
    }
    let frame_at = |pos: Pos2| (((pos.x - ctx.content_x0) / ctx.p).floor() as isize).clamp(0, (len.saturating_sub(1)) as isize) as usize;
    let mut drag = ui.ctx().data(|d| d.get_temp::<StudioWorkDrag>(work_drag_id()));
    if drag.is_none() && resp.drag_started_by(egui::PointerButton::Primary) {
        let origin = ui.input(|i| i.pointer.press_origin()).or_else(|| resp.interact_pointer_pos());
        if let Some(pos) = origin {
            let f = frame_at(pos);
            drag = if shift_down {
                Some(StudioWorkDrag::NewRegion { anchor: f, cur: f })
            } else {
                match edge_hit(pos.x) {
                    Some(true) => Some(StudioWorkDrag::MoveStart { cur: f, end: we }),
                    Some(false) => Some(StudioWorkDrag::MoveEnd { start: ws, cur: f }),
                    None => None,
                }
            };
        }
    }
    let Some(mut d) = drag else {
        let block_scrub = resp.is_pointer_button_down_on()
            && ui.input(|i| i.pointer.press_origin()).is_some_and(|p| shift_down || edge_hit(p.x).is_some());
        return (None, block_scrub);
    };
    if resp.dragged() && let Some(pos) = resp.interact_pointer_pos() {
        let f = frame_at(pos);
        match &mut d {
            StudioWorkDrag::NewRegion { cur, .. }
            | StudioWorkDrag::MoveStart { cur, .. }
            | StudioWorkDrag::MoveEnd { cur, .. } => *cur = f,
        }
    }
    let range = d.range(len);
    if resp.drag_stopped() || !ui.input(|i| i.pointer.primary_down()) {
        ui.ctx().data_mut(|data| data.remove::<StudioWorkDrag>(work_drag_id()));
        out.actions.push(("timeline.setProps", json!({ "workStart": range.0, "workEnd": range.1 })));
        return (None, true);
    }
    ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
    ui.ctx().data_mut(|data| data.insert_temp(work_drag_id(), d));
    paint_ruler_drag_preview(&ui.painter().with_clip_rect(ctx.ruler_rect), ctx.t, ctx, range);
    (Some(range), true)
}

fn paint_pinned_ruler(
    ui: &mut egui::Ui,
    ctx: &mut RulerInteractionCtx<'_>,
    audio: Option<&AudioTimeline>,
    vis_len: usize,
    cache_runs: &[timeline_ruler::CacheBarRun],
    out: &mut StudioCollect,
) -> Option<(usize, usize)> {
    let vis_len = vis_len.max(ctx.len).max(1);
    let first = (((ctx.ruler_rect.left() - ctx.content_x0) / ctx.p).floor().max(0.0) as usize).min(vis_len - 1);
    let last = (((ctx.ruler_rect.right() - ctx.content_x0) / ctx.p).ceil().max(0.0) as usize).min(vis_len - 1);
    timeline_ruler::paint_adaptive_ruler(
        ui.painter(),
        ctx.t,
        &timeline_ruler::RulerPaintParams {
            ruler_rect: ctx.ruler_rect,
            content_x0: ctx.content_x0,
            p: ctx.p,
            fps: ctx.tl.fps,
            len: ctx.len,
            cur: ctx.cur,
            work_start: ctx.tl.work_start,
            work_end: ctx.tl.work_end,
            draw_playhead_head: false,
        },
    );
    timeline_ruler::paint_ruler_cache_bar(ui.painter(), ctx.ruler_rect, ctx.content_x0, ctx.p, cache_runs);
    timeline_ruler::paint_ruler_playhead_head(ui.painter(), ctx.t, ctx.ruler_rect, ctx.content_x0, ctx.p, ctx.cur);

    let resp = ui.interact(ctx.ruler_rect, ui.make_persistent_id("audio-studio-ruler"), Sense::click_and_drag());
    let mut marker_out = AudioMenuResult::default();
    let hit_marker = paint_ruler_markers(ui, ctx.t, audio, ctx.ruler_rect, ctx.content_x0, ctx.p, first, last, "studio", &mut marker_out);
    out.merge_audio(marker_out);
    if hit_marker {
        ui.ctx().data_mut(|d| d.remove::<StudioWorkDrag>(work_drag_id()));
        return None;
    }
    let (preview_work, block_scrub) = update_ruler_work_drag(ui, &resp, ctx, out);
    if block_scrub {
        return preview_work;
    }
    if (resp.is_pointer_button_down_on() || resp.clicked() || resp.dragged())
        && let Some(pos) = resp.interact_pointer_pos().or_else(|| ui.input(|i| i.pointer.interact_pos().or_else(|| i.pointer.latest_pos())))
    {
        if ctx.playing {
            out.stop_play = true;
        }
        let is_drag = resp.dragged() || !resp.clicked();
        if is_drag {
            ui.ctx().data_mut(|d| d.insert_temp(egui::Id::unique("as-scrubbing"), true));
        }
        let cur_sx = timeline_ruler::clamp_render_scroll_x(*ctx.scroll_x, ctx.max_sx);
        let dt = ui.input(|i| i.unstable_dt);
        let (target, edge_sx) = timeline_ruler::scrub_frame_with_edge_scroll(timeline_ruler::ScrubEdgeParams {
            pointer_x: pos.x,
            vis_left: ctx.ruler_rect.left(),
            vis_right: ctx.ruler_rect.right(),
            scroll_x: cur_sx,
            max_scroll_x: ctx.max_sx,
            pitch: ctx.p,
            duration: ctx.len,
            dt,
        });
        if is_drag && let Some(new_sx) = edge_sx {
            *ctx.scroll_x = new_sx;
            *ctx.ruler_scrolled = true;
            ui.ctx().request_repaint();
        }
        if target != ctx.cur {
            out.scrubbed_frame = Some(target);
            out.scrub_is_drag = is_drag;
            out.actions.push(("timeline.setFrame", json!({ "frame": target })));
        } else if resp.clicked() {
            out.scrubbed_frame = Some(target);
            out.scrub_is_drag = false;
        }
    }
    preview_work
}

fn paint_flat_volume_bar(ui: &mut egui::Ui, t: &Tokens, rect: Rect, track: &AudioTrack, out: &mut AudioMenuResult) {
    let resp = ui.interact(rect, ui.make_persistent_id(("as-vol", track.id.0)), Sense::click_and_drag());
    let temp_id = egui::Id::unique(("as-vol-live", track.id.0));
    let mut live_vol = ui.ctx().data(|d| d.get_temp::<f32>(temp_id)).unwrap_or(track.volume);
    if resp.drag_started() {
        live_vol = track.volume;
        ui.ctx().data_mut(|d| d.insert_temp(temp_id, live_vol));
    }
    if resp.dragged()
        && let Some(pos) = resp.interact_pointer_pos()
    {
        let frac = ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0);
        let db = -60.0 + frac * 66.02;
        live_vol = db_to_volume(db);
        ui.ctx().data_mut(|d| d.insert_temp(temp_id, live_vol));
    }
    if resp.drag_stopped() {
        ui.ctx().data_mut(|d| d.remove::<f32>(temp_id));
        if (live_vol - track.volume).abs() > 1e-4 {
            out.stop = true;
            out.actions.push(("animation.audio.setProps", json!({ "trackId": track.id.0, "volume": live_vol })));
        }
    }
    if resp.double_clicked() {
        ui.ctx().data_mut(|d| d.remove::<f32>(temp_id));
        out.stop = true;
        out.actions.push(("animation.audio.setProps", json!({ "trackId": track.id.0, "volume": 1.0 })));
    }
    if resp.hovered() || resp.dragged() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
    }
    let frac = ((volume_to_db(live_vol) + 60.0) / 66.02).clamp(0.0, 1.0);
    let tr_col = Color32::from_rgba_unmultiplied(track.color[0], track.color[1], track.color[2], 210);
    ui.painter().rect_filled(rect, CornerRadius::from(2.0), t.field);
    if frac > 0.005 {
        let fill_w = (rect.width() * frac).clamp(2.0, rect.width());
        let fill_rect = Rect::from_min_size(rect.min, vec2(fill_w, rect.height()));
        ui.painter().rect_filled(fill_rect, CornerRadius::from(2.0), tr_col.gamma_multiply(0.55));
    }
    let zero_x = rect.left() + rect.width() * (60.0 / 66.02);
    ui.painter().line_segment([pos2(zero_x, rect.top() + 1.0), pos2(zero_x, rect.bottom() - 1.0)], Stroke::new(1.0, t.text_dim.gamma_multiply(0.5)));
    let border = if resp.hovered() || resp.dragged() { t.accent_border } else { t.field_border };
    ui.painter().rect_stroke(rect, CornerRadius::from(2.0), Stroke::new(1.0, border), StrokeKind::Inside);
    ui.painter().text(rect.center(), Align2::CENTER_CENTER, format_db(live_vol), FontId::monospace(8.5), t.text);
    let _ = resp.on_hover_text(tl!("Track Volume (dB) - Drag to adjust, double-click for 0dB"));
}

#[allow(clippy::too_many_arguments)]
fn paint_color_swatch(ui: &mut egui::Ui, t: &Tokens, col_rect: Rect, track: &AudioTrack, out: &mut AudioMenuResult) {
    let tr_col = Color32::from_rgba_unmultiplied(track.color[0], track.color[1], track.color[2], 255);
    let col_resp = ui.interact(col_rect, ui.make_persistent_id(("as-col", track.id.0)), Sense::click());
    ui.painter().rect_filled(col_rect, CornerRadius::from(2.0), tr_col);
    let _ = col_resp.clone().on_hover_text(tl!("Track Color"));
    col_resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, format!("Studio color {}", track.name)));
    egui::Popup::menu(&col_resp).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside).show(|ui| {
        ui.label(RichText::new(tl!("Track Color")).strong().color(t.text));
        ui.horizontal(|ui| {
            for (i, &rgba) in AUDIO_COLOR_PRESETS.iter().enumerate() {
                let sw_col = Color32::from_rgba_unmultiplied(rgba[0], rgba[1], rgba[2], rgba[3]);
                let (r, sw_resp) = ui.allocate_exact_size(vec2(16.0, 16.0), Sense::click());
                ui.painter().rect_filled(r, CornerRadius::from(3.0), sw_col);
                if track.color == rgba {
                    ui.painter().rect_stroke(r, CornerRadius::from(3.0), Stroke::new(1.5, t.accent_text), StrokeKind::Inside);
                }
                sw_resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, format!("Studio preset {} {}", track.id.0, i)));
                if sw_resp.clicked() {
                    out.actions.push(("animation.audio.setProps", json!({ "trackId": track.id.0, "color": rgba })));
                    ui.close();
                }
            }
        });
    });
}

#[allow(clippy::too_many_arguments)]
fn paint_studio_header(
    ui: &mut egui::Ui,
    t: &Tokens,
    row_rect: Rect,
    track: &AudioTrack,
    audible: bool,
    collapsed: bool,
    collapsed_set: &mut BTreeSet<AudioTrackId>,
    audio_ui: &mut AudioUiState<'_>,
    out: &mut AudioMenuResult,
) {
    ui.painter().rect_filled(row_rect.shrink2(vec2(0.0, 0.5)), CornerRadius::ZERO, t.card);
    ui.painter().line_segment([row_rect.left_bottom(), row_rect.right_bottom()], Stroke::new(1.0, t.card_border));

    let top_h = if collapsed { row_rect.height() } else { 24.0 };
    let top_row = Rect::from_min_max(row_rect.min, pos2(row_rect.right(), row_rect.top() + top_h));
    let cy = top_row.center().y;

    let chev_rect = Rect::from_min_size(pos2(top_row.left() + 2.0, cy - 7.0), vec2(14.0, 14.0));
    let chev_resp = ui.interact(chev_rect, ui.make_persistent_id(("as-collapse", track.id.0)), Sense::click());
    let chev_ic = if collapsed { "chevron-right" } else { "chevron-down" };
    crate::icons::paint(ui, chev_rect, chev_ic, 11.0, if chev_resp.hovered() { t.text } else { t.text_dim });
    chev_resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, format!("Collapse {}", track.name)));
    if chev_resp.clicked() {
        if collapsed {
            collapsed_set.remove(&track.id);
        } else {
            collapsed_set.insert(track.id);
        }
    }

    let col_rect = Rect::from_min_size(pos2(chev_rect.right() + 2.0, cy - 6.5), vec2(7.0, 13.0));
    paint_color_swatch(ui, t, col_rect, track, out);

    let btn_y = cy - 7.5;
    let mut right_edge = top_row.right() - 3.0;
    if !collapsed {
        let w_rect = Rect::from_min_size(pos2(right_edge - 15.0, btn_y), vec2(15.0, 15.0));
        right_edge = w_rect.left() - 2.0;
        paint_ms_toggle(ui, t, w_rect, "W", track.waveform_visible, t.accent_text, ("as-wave", track.id.0), &format!("Studio Waveform {}", track.name), || {
            out.actions.push(("animation.audio.setProps", json!({ "trackId": track.id.0, "waveformVisible": !track.waveform_visible })));
        });
    }
    let l_rect = Rect::from_min_size(pos2(right_edge - 15.0, btn_y), vec2(15.0, 15.0));
    let s_rect = Rect::from_min_size(pos2(l_rect.left() - 17.0, btn_y), vec2(15.0, 15.0));
    let m_rect = Rect::from_min_size(pos2(s_rect.left() - 17.0, btn_y), vec2(15.0, 15.0));
    paint_ms_toggle(ui, t, m_rect, "M", track.mute, t.warning, ("as-mute", track.id.0), &format!("Studio Mute {}", track.name), || {
        out.stop = true;
        out.actions.push(("animation.audio.setProps", json!({ "trackId": track.id.0, "muted": !track.mute })));
    });
    paint_ms_toggle(ui, t, s_rect, "S", track.solo, t.accent, ("as-solo", track.id.0), &format!("Studio Solo {}", track.name), || {
        out.stop = true;
        out.actions.push(("animation.audio.setProps", json!({ "trackId": track.id.0, "solo": !track.solo })));
    });
    paint_ms_toggle(ui, t, l_rect, "L", track.locked, t.danger, ("as-lock", track.id.0), &format!("Studio Lock {}", track.name), || {
        out.actions.push(("animation.audio.setProps", json!({ "trackId": track.id.0, "locked": !track.locked })));
    });

    let name_rect = Rect::from_min_max(pos2(col_rect.right() + 4.0, top_row.top() + 2.0), pos2((m_rect.left() - 3.0).max(col_rect.right() + 12.0), top_row.bottom() - 2.0));
    if !render_audio_inline_rename(ui, track, name_rect, AudioPanelSource::AudioStudio, audio_ui.rename, out) {
        let name_resp = ui.interact(name_rect, ui.make_persistent_id(("as-name", track.id.0)), Sense::click());
        ui.painter().with_clip_rect(name_rect).text(
            pos2(name_rect.left(), cy),
            Align2::LEFT_CENTER,
            &track.name,
            FontId::proportional(10.5),
            if audible { t.text } else { t.text_dim },
        );
        if name_resp.double_clicked() {
            *audio_ui.rename = Some((track.id, track.name.clone(), AudioPanelSource::AudioStudio));
            ui.ctx()
                .memory_mut(|m| m.request_focus(egui::Id::unique(("tl-aud-rename", AudioPanelSource::AudioStudio.salt(), track.id.0))));
        }
    }

    if collapsed {
        return;
    }
    if row_rect.height() >= 38.0 {
        let bot_row = Rect::from_min_max(pos2(row_rect.left(), row_rect.top() + 24.0), pos2(row_rect.right(), (row_rect.top() + 46.0).min(row_rect.bottom() - 2.0)));
        let by = bot_row.center().y - 8.0;
        let menu_rect = Rect::from_min_size(pos2(bot_row.right() - 18.0, by), vec2(15.0, 16.0));
        let add_rect = Rect::from_min_size(pos2(menu_rect.left() - 17.0, by), vec2(15.0, 16.0));
        let avail_left = bot_row.left() + 4.0;
        let avail_right = (add_rect.left() - 3.0).max(avail_left + 40.0);
        let span = (avail_right - avail_left).max(40.0);
        let vol_w = (span * 0.48).max(40.0);
        let pan_w = (span * 0.25).max(22.0);
        let wf_w = (span - vol_w - pan_w - 4.0).max(20.0);

        let vol_rect = Rect::from_min_size(pos2(avail_left, by), vec2(vol_w, 16.0));
        let pan_rect = Rect::from_min_size(pos2(vol_rect.right() + 2.0, by), vec2(pan_w, 16.0));
        let wf_rect = Rect::from_min_size(pos2(pan_rect.right() + 2.0, by), vec2(wf_w, 16.0));

        paint_flat_volume_bar(ui, t, vol_rect, track, out);
        paint_pan_drag_pill(ui, t, pan_rect, track, out);
        paint_wf_gain_pill(ui, t, wf_rect, track.id, audio_ui.waveform_gain);
        paint_track_add_button(ui, t, add_rect, track, out);
        paint_track_menu_button(ui, t, menu_rect, track, AudioPanelSource::AudioStudio, audio_ui.rename, out);
    }
    paint_audio_track_height_handle(ui, t, row_rect, track, row_rect.height(), audio_ui.source, out);
}

fn handle_studio_nav(
    ui: &egui::Ui,
    nav_rect: Rect,
    lane_left: f32,
    max_sx: f32,
    pitch: &mut f32,
    scroll: &mut Vec2,
) -> (bool, bool) {
    let hover = ui.input(|i| i.pointer.hover_pos());
    if !hover.is_some_and(|p| nav_rect.contains(p)) {
        return (false, false);
    }
    let cur_sx = timeline_ruler::clamp_render_scroll_x(scroll.x, max_sx);
    let mut x_changed = false;
    let mut y_changed = false;
    if let Some((factor, pointer)) = timeline_ruler::consume_ctrl_zoom_factor(ui, nav_rect) {
        if (factor - 1.0).abs() > 1e-4 {
            let old_p = *pitch;
            let new_p = clamp_studio_pitch(old_p * factor);
            if (new_p - old_p).abs() > 1e-4 {
                *pitch = new_p;
                scroll.x = timeline_ruler::zoom_around_x(old_p, new_p, cur_sx, pointer.x - lane_left);
                x_changed = true;
            }
        }
    } else if ui.input(|i| i.modifiers.shift) {
        let dx = timeline_ruler::consume_shift_wheel_x(ui);
        if dx.abs() > 0.01 {
            scroll.x = (cur_sx - dx).max(0.0);
            x_changed = true;
        }
    }
    let (mid_down, delta) = ui.input(|i| (i.pointer.button_down(egui::PointerButton::Middle), i.pointer.delta()));
    if mid_down && (delta.x.abs() > 0.0 || delta.y.abs() > 0.0) {
        if delta.x.abs() > 0.0 {
            scroll.x = (cur_sx - delta.x).max(0.0);
            x_changed = true;
        }
        if delta.y.abs() > 0.0 {
            scroll.y = (scroll.y - delta.y).max(0.0);
            y_changed = true;
        }
        ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
    }
    (x_changed, y_changed)
}

fn render_empty_studio(ui: &mut egui::Ui, t: &Tokens, out: &mut StudioCollect) {
    ui.centered_and_justified(|ui| {
        ui.vertical_centered(|ui| {
            ui.add_space(16.0);
            ui.label(RichText::new(tl!("No audio tracks yet.")).strong().color(t.text_dim));
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                if crate::widgets::secondary_button(ui, tl!("+ Import Audio..."), 0.0).clicked() {
                    out.stop_play = true;
                    out.open_add_track_dialog = true;
                }
                if crate::widgets::secondary_button(ui, tl!("+ Add Empty Track"), 0.0).clicked() {
                    out.actions.push(("animation.audio.addTrack", json!({})));
                }
            });
        });
    });
}

struct TracksBodyCtx<'a> {
    t: &'a Tokens,
    tl: &'a Timeline,
    audio: &'a AudioTimeline,
    body_rect: Rect,
    header_w: f32,
    pitch: f32,
    row_h: f32,
    len: usize,
    vis_len: usize,
    cur: usize,
    playing: bool,
    preview_work: Option<(usize, usize)>,
    x_external: bool,
    y_external: bool,
}

struct TracksBodyResult {
    scroll_changed: bool,
    lane_rect: Rect,
    content_x0: f32,
}

fn paint_lane_work_area_shading(
    painter: &egui::Painter,
    ctx: &TracksBodyCtx<'_>,
    lane_rect: Rect,
    content_x0: f32,
) {
    let safe_len = ctx.len.max(1);
    let (ws, we) = ctx.preview_work.unwrap_or_else(|| {
        let s = ctx.tl.work_start.min(safe_len.saturating_sub(1));
        let e = ctx.tl.work_end.clamp(s + 1, safe_len);
        (s, e)
    });
    if ctx.preview_work.is_none() && ws == 0 && we >= safe_len {
        return;
    }
    let wx0 = content_x0 + ws as f32 * ctx.pitch;
    let wx1 = content_x0 + we as f32 * ctx.pitch;
    let left_dim_end = wx0.clamp(lane_rect.left(), lane_rect.right());
    if left_dim_end > lane_rect.left() {
        let r = Rect::from_min_max(lane_rect.min, pos2(left_dim_end, lane_rect.bottom()));
        painter.rect_filled(r, CornerRadius::ZERO, ctx.t.chrome.gamma_multiply(0.26));
    }
    let right_dim_start = wx1.clamp(lane_rect.left(), lane_rect.right());
    if lane_rect.right() > right_dim_start {
        let r = Rect::from_min_max(pos2(right_dim_start, lane_rect.top()), lane_rect.max);
        painter.rect_filled(r, CornerRadius::ZERO, ctx.t.chrome.gamma_multiply(0.26));
    }
    let in_x0 = wx0.max(lane_rect.left());
    let in_x1 = wx1.min(lane_rect.right());
    if in_x1 > in_x0 {
        let r = Rect::from_min_max(pos2(in_x0, lane_rect.top()), pos2(in_x1, lane_rect.bottom()));
        painter.rect_filled(r, CornerRadius::ZERO, ctx.t.accent_soft.gamma_multiply(0.10));
    }
    let edge_stroke = Stroke::new(1.0, ctx.t.accent_border.gamma_multiply(0.60));
    for ex in [wx0, wx1] {
        if (lane_rect.left()..=lane_rect.right()).contains(&ex) {
            painter.line_segment([pos2(ex, lane_rect.top()), pos2(ex, lane_rect.bottom())], edge_stroke);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_empty_canvas_scrub(
    ui: &egui::Ui,
    bg_resp: &egui::Response,
    ctx: &TracksBodyCtx<'_>,
    lane_rect: Rect,
    content_x0: f32,
    max_sx: f32,
    has_clip_drag: bool,
    selection: &mut TimelineSelection,
    out: &mut StudioCollect,
) -> Option<f32> {
    if has_clip_drag {
        return None;
    }
    let mid_or_sec = ui.input(|i| i.pointer.button_down(egui::PointerButton::Middle) || i.pointer.button_down(egui::PointerButton::Secondary));
    if mid_or_sec {
        return None;
    }
    if bg_resp.clicked_by(egui::PointerButton::Primary) {
        let (ctrl, shift) = ui.input(|i| (i.modifiers.ctrl || i.modifiers.command, i.modifiers.shift));
        if !ctrl && !shift {
            selection.clear();
        }
    }
    let primary_active = bg_resp.clicked_by(egui::PointerButton::Primary)
        || bg_resp.dragged_by(egui::PointerButton::Primary)
        || (bg_resp.is_pointer_button_down_on() && ui.input(|i| i.pointer.primary_down()));
    if primary_active
        && let Some(pos) = bg_resp.interact_pointer_pos().or_else(|| ui.input(|i| i.pointer.interact_pos().or_else(|| i.pointer.latest_pos())))
    {
        if ctx.playing {
            out.stop_play = true;
        }
        let is_drag = bg_resp.dragged() || !bg_resp.clicked();
        if is_drag {
            ui.ctx().data_mut(|d| d.insert_temp(egui::Id::unique("as-scrubbing"), true));
        }
        let cur_sx = (lane_rect.left() - content_x0).max(0.0);
        let dt = ui.input(|i| i.unstable_dt);
        let (target, edge_sx) = timeline_ruler::scrub_frame_with_edge_scroll(timeline_ruler::ScrubEdgeParams {
            pointer_x: pos.x,
            vis_left: lane_rect.left(),
            vis_right: lane_rect.right(),
            scroll_x: cur_sx,
            max_scroll_x: max_sx,
            pitch: ctx.pitch,
            duration: ctx.len,
            dt,
        });
        if target != ctx.cur {
            out.scrubbed_frame = Some(target);
            out.scrub_is_drag = is_drag;
            out.actions.push(("timeline.setFrame", json!({ "frame": target })));
        } else if bg_resp.clicked_by(egui::PointerButton::Primary) {
            out.scrubbed_frame = Some(target);
            out.scrub_is_drag = false;
        }
        return if is_drag { edge_sx } else { None };
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn paint_and_drag_shared_playhead(
    ui: &mut egui::Ui,
    ctx: &TracksBodyCtx<'_>,
    lane_rect: Rect,
    content_x0: f32,
    max_sx: f32,
    has_clip_drag: bool,
    track_rects: &[(AudioTrackId, Rect)],
    out: &mut StudioCollect,
) -> Option<f32> {
    let ph_x = content_x0 + (ctx.cur as f32 + 0.5) * ctx.pitch;
    ui.painter()
        .with_clip_rect(lane_rect)
        .line_segment([pos2(ph_x, lane_rect.top()), pos2(ph_x, lane_rect.bottom())], Stroke::new(1.5, playhead_color(ctx.t)));
    if has_clip_drag || !(lane_rect.left() - 5.0..=lane_rect.right() + 5.0).contains(&ph_x) {
        return None;
    }
    let px_per_sec = f64::from(ctx.tl.fps.max(1e-3)) * f64::from(ctx.pitch);
    let ptr_pos = ui.input(|i| i.pointer.press_origin().or_else(|| i.pointer.hover_pos()).or_else(|| i.pointer.interact_pos()));
    let is_scrubbing_ph = ui.ctx().data(|d| d.get_temp::<bool>(egui::Id::unique("as-scrubbing"))).unwrap_or(false);
    if !is_scrubbing_ph
        && ptr_pos.is_some_and(|pos| audio_tracks_hit_envelope(ctx.audio, track_rects, content_x0, px_per_sec, pos))
    {
        return None;
    }
    let hit_bottom = (lane_rect.bottom() - 12.0).max(lane_rect.top());
    let hit = Rect::from_min_max(
        pos2((ph_x - 5.0).max(lane_rect.left()), lane_rect.top()),
        pos2((ph_x + 5.0).min(lane_rect.right()), hit_bottom),
    );
    if hit.width() <= 0.0 || hit.height() <= 0.0 {
        return None;
    }
    let ph_resp = ui.interact(hit, egui::Id::unique("as-shared-playhead"), Sense::drag());
    if ph_resp.hovered() || ph_resp.dragged() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
    }
    if ph_resp.dragged_by(egui::PointerButton::Primary)
        && let Some(pos) = ph_resp.interact_pointer_pos().or_else(|| ui.input(|i| i.pointer.interact_pos().or_else(|| i.pointer.latest_pos())))
    {
        if ctx.playing {
            out.stop_play = true;
        }
        ui.ctx().data_mut(|d| d.insert_temp(egui::Id::unique("as-scrubbing"), true));
        let cur_sx = (lane_rect.left() - content_x0).max(0.0);
        let dt = ui.input(|i| i.unstable_dt);
        let (target, edge_sx) = timeline_ruler::scrub_frame_with_edge_scroll(timeline_ruler::ScrubEdgeParams {
            pointer_x: pos.x,
            vis_left: lane_rect.left(),
            vis_right: lane_rect.right(),
            scroll_x: cur_sx,
            max_scroll_x: max_sx,
            pitch: ctx.pitch,
            duration: ctx.len,
            dt,
        });
        if target != ctx.cur {
            out.scrubbed_frame = Some(target);
            out.scrub_is_drag = true;
            out.actions.push(("timeline.setFrame", json!({ "frame": target })));
        }
        return edge_sx;
    }
    None
}

struct HeadersColLayout<'a> {
    header_rect: Rect,
    row_offsets: &'a [(&'a AudioTrack, f32, f32, bool)],
    scroll_y: f32,
    show_drop_zone: bool,
    drop_y_local: f32,
}

fn render_studio_headers_col(
    ui: &mut egui::Ui,
    ctx: &TracksBodyCtx<'_>,
    layout: &HeadersColLayout<'_>,
    collapsed_set: &mut BTreeSet<AudioTrackId>,
    audio_ui: &mut AudioUiState<'_>,
    aud_res: &mut AudioMenuResult,
) {
    let header_rect = layout.header_rect;
    ui.scope_builder(egui::UiBuilder::new().max_rect(header_rect), |ui| {
        ui.set_clip_rect(header_rect);
        ui.painter().rect_filled(header_rect, CornerRadius::ZERO, ctx.t.card);
        for &(tr, ry, rh, is_col) in layout.row_offsets {
            let hr = Rect::from_min_size(pos2(header_rect.left(), header_rect.top() + ry - layout.scroll_y), vec2(ctx.header_w, rh));
            if hr.bottom() < header_rect.top() || hr.top() > header_rect.bottom() {
                continue;
            }
            let audible = ctx.audio.track_is_audible(tr);
            paint_studio_header(ui, ctx.t, hr, tr, audible, is_col, collapsed_set, audio_ui, aud_res);
        }
        if layout.show_drop_zone {
            let dl = Rect::from_min_size(pos2(header_rect.left(), header_rect.top() + layout.drop_y_local - layout.scroll_y), vec2(ctx.header_w, AUDIO_DROP_ZONE_H));
            ui.painter().rect_filled(dl, CornerRadius::ZERO, ctx.t.chrome.gamma_multiply(0.85));
            ui.painter().line_segment([dl.left_bottom(), dl.right_bottom()], Stroke::new(1.0, ctx.t.card_border));
        }
        ui.painter().line_segment([header_rect.right_top(), header_rect.right_bottom()], Stroke::new(1.0, ctx.t.card_border));
    });
}

fn render_tracks_body(
    ui: &mut egui::Ui,
    ctx: &TracksBodyCtx<'_>,
    scroll: &mut Vec2,
    collapsed_set: &mut BTreeSet<AudioTrackId>,
    audio_ui: &mut AudioUiState<'_>,
    selection: &mut TimelineSelection,
    out: &mut StudioCollect,
) -> TracksBodyResult {
    let header_rect = Rect::from_min_max(ctx.body_rect.min, pos2(ctx.body_rect.left() + ctx.header_w, ctx.body_rect.bottom()));
    let lane_rect = Rect::from_min_max(pos2(ctx.body_rect.left() + ctx.header_w, ctx.body_rect.top()), ctx.body_rect.max);
    let lane_w = lane_rect.width().max(60.0);
    let content_w = (ctx.vis_len as f32 * ctx.pitch).max(lane_w);
    let visible_tracks: Vec<&AudioTrack> = ctx.audio.tracks.iter().filter(|tr| tr.visible).collect();
    let show_drop_zone = audio_ui
        .clip_drag
        .as_ref()
        .is_some_and(|d| d.source() == audio_ui.source && matches!(d, AudioClipDrag::Move { .. }));

    let live_h = audio_track_live_height_preview(ui.ctx(), audio_ui.source);
    let mut row_offsets: Vec<(&AudioTrack, f32, f32, bool)> = Vec::with_capacity(visible_tracks.len());
    let mut y_acc = 0.0_f32;
    for tr in &visible_tracks {
        let is_col = collapsed_set.contains(&tr.id);
        let h = if is_col {
            COLLAPSED_ROW_H
        } else {
            effective_audio_track_height(tr, live_h, Some(ctx.row_h))
        };
        row_offsets.push((tr, y_acc, h, is_col));
        y_acc += h;
    }
    let drop_y_local = y_acc;
    let total_h = (y_acc + if show_drop_zone { AUDIO_DROP_ZONE_H } else { 0.0 } + 24.0).max(ctx.body_rect.height());
    let last_sx_id = egui::Id::unique("as-last-sx");
    let vis_w_id = egui::Id::unique("as-last-vis-w");
    let edge_sx_id = egui::Id::unique("as-edge-sx");
    let prev_applied_x = ui.ctx().data(|d| d.get_temp::<f32>(last_sx_id)).unwrap_or(0.0);
    let edge_override = ui.ctx().data_mut(|d| {
        let val = d.get_temp::<f32>(edge_sx_id);
        if val.is_some() {
            d.remove::<f32>(edge_sx_id);
        }
        val
    });
    let eff_lane_w = ui
        .ctx()
        .data(|d| d.get_temp::<f32>(vis_w_id))
        .filter(|w| (*w - lane_w).abs() < 32.0)
        .unwrap_or(lane_w)
        .max(1.0);
    let max_sx = (content_w - eff_lane_w).max(0.0);
    let max_sy = (total_h - ctx.body_rect.height()).max(0.0);
    let desired_x = timeline_ruler::clamp_render_scroll_x(edge_override.unwrap_or(scroll.x), max_sx);
    let external_x_override = ctx.x_external || edge_override.is_some() || (desired_x - prev_applied_x).abs() > 0.5;
    scroll.y = scroll.y.clamp(0.0, max_sy);

    let mut aud_res = AudioMenuResult::default();
    audio_ui.track_rects.clear();
    audio_ui.new_track_drop_rect = None;

    let mut scroll_out_offset = vec2(desired_x, scroll.y);
    let mut actual_max_sx = max_sx;
    let mut inner_w = eff_lane_w;
    let mut final_content_x0 = lane_rect.left() - desired_x;
    let mut body_edge_sx: Option<f32> = None;
    ui.scope_builder(egui::UiBuilder::new().max_rect(lane_rect), |ui| {
        let mut area = egui::ScrollArea::both()
            .id_salt("audio-studio-lanes")
            .auto_shrink([false, false]);
        if external_x_override {
            area = area.horizontal_scroll_offset(desired_x);
        }
        if ctx.y_external {
            area = area.vertical_scroll_offset(scroll.y);
        }
        let sa = area.show(ui, |ui| {
            let (canvas_rect, bg_resp) = ui.allocate_exact_size(vec2(content_w, total_h), Sense::click_and_drag());
            ui.painter().rect_filled(canvas_rect, CornerRadius::ZERO, ctx.t.chrome);
            let content_x0 = canvas_rect.left();
            final_content_x0 = content_x0;
            let mut tracks_union: Option<Rect> = None;

            // Pass 1: register all track lane rects and new-track drop zone before handling clip drag.
            let mut row_rects: Vec<(&AudioTrack, Rect)> = Vec::with_capacity(row_offsets.len());
            for &(tr, ry, rh, _) in &row_offsets {
                let tr_rect = Rect::from_min_size(pos2(lane_rect.left(), canvas_rect.top() + ry), vec2(lane_w, rh));
                audio_ui.track_rects.push((tr.id, tr_rect));
                tracks_union = Some(tracks_union.map_or(tr_rect, |u| u.union(tr_rect)));
                row_rects.push((tr, tr_rect));
            }
            let drop_rect = if show_drop_zone {
                let dr = Rect::from_min_size(pos2(lane_rect.left(), canvas_rect.top() + drop_y_local), vec2(lane_w, AUDIO_DROP_ZONE_H));
                audio_ui.new_track_drop_rect = Some(dr);
                tracks_union = Some(tracks_union.map_or(dr, |u| u.union(dr)));
                Some(dr)
            } else {
                None
            };

            // Pass 2: draw visible tracks, clips, drop zone, and drag overlay.
            for (tr, tr_rect) in row_rects {
                if tr_rect.bottom() >= lane_rect.top() && tr_rect.top() <= lane_rect.bottom() {
                    paint_audio_track_row(ui, ctx.t, ctx.tl, ctx.audio, tr, tr_rect, content_x0, ctx.pitch, ctx.vis_len, ctx.cur, "studio", audio_ui, selection, false, &mut aud_res);
                }
            }
            if let Some(dr) = drop_rect {
                let active = audio_ui
                    .clip_drag
                    .as_ref()
                    .is_some_and(|d| d.source() == audio_ui.source && matches!(d, AudioClipDrag::Move { create_new_track: true, .. }));
                paint_new_track_drop_zone(ui.painter(), ctx.t, dr, active);
            }
            if let Some(bounds) = tracks_union {
                let px_per_sec = f64::from(ctx.tl.fps.max(1e-3)) * f64::from(ctx.pitch);
                paint_audio_drag_overlay(ui.painter(), ctx.t, audio_ui, content_x0, px_per_sec, bounds);
            }
            body_edge_sx = handle_empty_canvas_scrub(ui, &bg_resp, ctx, lane_rect, content_x0, max_sx, audio_ui.clip_drag.is_some(), selection, out);
        });
        actual_max_sx = (sa.content_size.x - sa.inner_rect.width()).max(0.0);
        inner_w = sa.inner_rect.width().max(1.0);
        scroll_out_offset = sa.state.clamped_offset();
    });

    let mut ph_edge_sx = None;
    ui.scope_builder(egui::UiBuilder::new().max_rect(lane_rect), |ui| {
        paint_lane_work_area_shading(&ui.painter().with_clip_rect(lane_rect), ctx, lane_rect, final_content_x0);
        ph_edge_sx = paint_and_drag_shared_playhead(
            ui,
            ctx,
            lane_rect,
            final_content_x0,
            actual_max_sx,
            audio_ui.clip_drag.is_some(),
            audio_ui.track_rects,
            out,
        );
    });

    let mut scroll_changed = false;
    if let Some(esx) = body_edge_sx.or(ph_edge_sx) {
        scroll.x = esx.max(0.0);
        scroll_changed = true;
        ui.ctx().data_mut(|d| d.insert_temp(edge_sx_id, scroll.x));
        ui.ctx().request_repaint();
    } else if !external_x_override && timeline_ruler::scroll_offset_changed_by_user(scroll_out_offset.x, prev_applied_x, actual_max_sx) {
        scroll.x = scroll_out_offset.x.max(0.0);
        scroll_changed = true;
    }
    scroll.y = scroll_out_offset.y.clamp(0.0, max_sy);
    ui.ctx().data_mut(|d| {
        d.insert_temp(last_sx_id, scroll_out_offset.x);
        d.insert_temp(vis_w_id, inner_w);
    });

    let headers_layout = HeadersColLayout {
        header_rect,
        row_offsets: &row_offsets,
        scroll_y: scroll.y,
        show_drop_zone,
        drop_y_local,
    };
    render_studio_headers_col(ui, ctx, &headers_layout, collapsed_set, audio_ui, &mut aud_res);
    out.merge_audio(aud_res);
    TracksBodyResult {
        scroll_changed,
        lane_rect,
        content_x0: final_content_x0,
    }
}

fn apply_fit_requests(app: &mut PhotocraftApp, lane_w: f32, fit_all: bool, fit_clip: bool) {
    let fitted: Option<(f32, f32)> = app.session.active().and_then(|st| {
        let tl = st.doc.timeline.as_ref()?;
        let audio = st.doc.audio.as_ref();
        if fit_all {
            let total = audio_scroll_frames(tl.duration.max(1), audio, tl.fps).max(4);
            let new_p = clamp_studio_pitch((lane_w - 16.0).max(40.0) / total as f32);
            return Some((new_p, 0.0));
        }
        if fit_clip && let Some(audio) = audio {
            let sel = app.ui.timeline.selection.selected_audio_clips();
            let mut min_s = f64::INFINITY;
            let mut max_s = 0.0_f64;
            for tr in &audio.tracks {
                for c in &tr.clips {
                    if sel.contains(&c.id) {
                        min_s = min_s.min(c.timeline_start_sec);
                        max_s = max_s.max(c.timeline_end_sec());
                    }
                }
            }
            if min_s.is_finite() && max_s > min_s {
                let fps = f64::from(tl.fps.max(1e-3));
                let span_frames = ((max_s - min_s) * fps).max(2.0) as f32;
                let new_p = clamp_studio_pitch((lane_w * 0.85) / span_frames);
                let new_sx = ((min_s * fps) as f32 * new_p - lane_w * 0.075).max(0.0);
                return Some((new_p, new_sx));
            }
        }
        None
    });
    if let Some((new_p, new_sx)) = fitted {
        if app.ui.timeline.sync_zoom_scroll {
            app.ui.timeline.broadcast_zoom_scroll(new_p, new_sx);
        } else {
            app.ui.timeline.audio_studio_pitch = new_p;
            app.ui.timeline.audio_studio_scroll.x = new_sx;
        }
    }
}

fn apply_studio_collect(app: &mut PhotocraftApp, ctx: &egui::Context, c: StudioCollect) {
    if let Some(msg) = c.status_msg {
        app.ui.status = msg.to_owned();
        app.ui.status_error = false;
    }
    if let Some(v) = c.set_scrub_enabled {
        app.ui.timeline.audio_scrub_enabled = v;
    }
    if let Some(v) = c.set_scrub_exact_frame {
        app.ui.timeline.audio_scrub_exact_frame = v;
    }
    if let Some(v) = c.set_scrub_mute_backward {
        app.ui.timeline.audio_scrub_mute_backward = v;
    }
    if let Some(v) = c.set_scrub_volume {
        app.ui.timeline.audio_scrub_volume = v.clamp(0.0, 2.0);
    }
    if let Some(v) = c.set_scrub_window_ms {
        app.ui.timeline.audio_scrub_window_ms = v.clamp(20.0, 180.0);
    }
    apply_playback_toggle(app, ctx, c.stop_play, c.toggle_play, c.scrubbed_frame.is_some());
    if let Some(spd) = c.set_playback_speed {
        app.ui.timeline.playback_speed = spd.clamp(0.25, 2.0);
        if app.ui.timeline.playing {
            let now = ctx.input(|i| i.time);
            start_playback_audio_at_current(app, now);
        }
    }
    for (cmd, p) in c.actions {
        match app.run(cmd, p) {
            Ok(reply) => select_audio_clips_from_reply(app, cmd, &reply),
            Err(e) => {
                app.ui.status = e;
                app.ui.status_error = true;
            }
        }
    }
    if let Some(items) = c.move_clips_to_new_track {
        apply_move_clips_to_new_track(app, items);
    }
    if let Some(marker_id_opt) = c.open_marker_editor
        && let Some(st) = app.session.active()
        && let Some(t) = st.doc.timeline.as_ref()
    {
        let existing = match marker_id_opt {
            Some(mid) => st.doc.audio.as_ref().and_then(|a| a.markers.iter().find(|m| m.id.0 == mid)),
            None => st.doc.audio.as_ref().and_then(|a| a.markers.iter().find(|m| m.frame == t.current)),
        };
        app.ui.timeline.marker_editor = Some(match existing {
            Some(m) => crate::panels::timeline_audio::MarkerEditorState::from_marker(m),
            None => crate::panels::timeline_audio::MarkerEditorState::for_new(t.current),
        });
    }
    if let Some(target) = c.scrubbed_frame
        && !app.ui.timeline.playing
        && app.ui.timeline.audio_scrub_enabled
        && (!c.scrub_is_drag || app.ui.timeline.last_scrub_audio_frame != Some(target))
        && let Some(st) = app.session.active()
        && let (Some(audio), Some(t)) = (st.doc.audio.as_ref(), st.doc.timeline.as_ref())
        && app.audio_player.play_scrub_frame(
            audio,
            t,
            target,
            ScrubOptions {
                exact_frame: app.ui.timeline.audio_scrub_exact_frame,
                window_ms: app.ui.timeline.audio_scrub_window_ms,
                volume: app.ui.timeline.audio_scrub_volume,
                is_drag: c.scrub_is_drag,
                mute_backward_drag: app.ui.timeline.audio_scrub_mute_backward,
            },
        )
    {
        app.ui.timeline.last_scrub_audio_frame = Some(target);
    }
    if let Some(tid) = c.open_import_on_track {
        start_audio_import_dialog(app, AudioImportMode::OnTrack(tid));
    } else if c.open_add_track_dialog {
        start_audio_import_dialog(app, AudioImportMode::AddTrack);
    } else if c.open_import_dialog {
        start_audio_import_dialog(app, AudioImportMode::Replace);
    }
    sync_timeline_selection_from_app(app);
}

fn paint_studio_corner(ui: &mut egui::Ui, t: &Tokens, corner_rect: Rect, track_cnt: usize) {
    ui.painter().rect_filled(corner_rect, CornerRadius::ZERO, t.chrome);
    ui.painter().line_segment([corner_rect.left_bottom(), corner_rect.right_bottom()], Stroke::new(1.0, t.card_border));
    ui.painter().line_segment([corner_rect.right_top(), corner_rect.right_bottom()], Stroke::new(1.0, t.card_border));
    ui.painter().text(
        pos2(corner_rect.left() + 8.0, corner_rect.center().y),
        Align2::LEFT_CENTER,
        format!("TRACKS ({track_cnt})"),
        FontId::monospace(9.5),
        t.text_dim,
    );
}

/// Main entry point for the dockable/floating Audio Studio panel.
pub(crate) fn panel_body(app: &mut PhotocraftApp, ui: &mut egui::Ui) {
    let frame_nr = ui.ctx().cumulative_frame_nr();
    app.ui.timeline.last_audio_studio_rect = Some(ui.clip_rect());
    app.ui.timeline.last_audio_studio_layer = Some(ui.layer_id());
    app.ui.timeline.last_audio_studio_frame = frame_nr;
    let Some((doc, content_rev)) = app.session.active().map(|st| (st.doc.clone(), st.content_revision())) else {
        app.ui.timeline.audio_studio_lane_rect = None;
        app.ui.timeline.audio_studio_content_x0 = None;
        ui.weak(tl!("Open a document to use Audio Studio."));
        return;
    };
    let Some(tl) = doc.timeline.as_ref() else {
        app.ui.timeline.audio_studio_lane_rect = None;
        app.ui.timeline.audio_studio_content_x0 = None;
        ui.weak(tl!("Create a timeline to use Audio Studio."));
        return;
    };
    let t = Tokens::get(ui.ctx());
    let audio_opt = doc.audio.as_ref();
    let len = tl.duration.max(1);
    let cur = tl.current.min(len - 1);
    let vis_len = audio_scroll_frames(len, audio_opt, tl.fps).max(len);
    let playing = app.ui.timeline.playing;
    let speed = app.ui.timeline.playback_speed;
    let scrub_opts = AudioToolbarOpts {
        in_frames: app.ui.timeline.audio_waveform_in_frames,
        slip_open: app.ui.timeline.audio_slip_open,
        scrub_enabled: app.ui.timeline.audio_scrub_enabled,
        scrub_exact_frame: app.ui.timeline.audio_scrub_exact_frame,
        scrub_mute_backward: app.ui.timeline.audio_scrub_mute_backward,
        scrub_volume: app.ui.timeline.audio_scrub_volume,
        scrub_window_ms: app.ui.timeline.audio_scrub_window_ms,
    };

    let mut pitch = clamp_studio_pitch(app.ui.timeline.audio_studio_pitch);
    let mut scroll = app.ui.timeline.audio_studio_scroll;
    let mut row_scale = app.ui.timeline.audio_studio_row_scale;
    let mut follow = app.ui.timeline.audio_studio_follow;
    let mut sync_zoom_scroll = app.ui.timeline.sync_zoom_scroll;
    let mut collapsed = std::mem::take(&mut app.ui.timeline.audio_studio_collapsed_tracks);
    let mut selection = app.ui.timeline.selection.clone();
    let mut clip_drag = app.ui.timeline.audio_clip_drag.clone();
    let mut selected_vol_point = app.ui.timeline.selected_audio_vol_point;
    let mut rename = app.ui.timeline.audio_rename.clone();
    let mut wf_gain = app.ui.timeline.audio_waveform_gain;
    let mut quick_duck_ramp = app.ui.timeline.audio_quick_duck_ramp_sec;
    let mut track_rects = std::mem::take(&mut app.ui.timeline.audio_studio_track_rects);
    let has_cb = app.session.audio_clipboard.as_ref().is_some_and(|c| !c.entries.is_empty());
    let mut audio_ui = AudioUiState {
        source: AudioPanelSource::AudioStudio,
        clip_drag: &mut clip_drag,
        selected_vol_point: &mut selected_vol_point,
        rename: &mut rename,
        waveform_gain: &mut wf_gain,
        quick_duck_ramp_sec: &mut quick_duck_ramp,
        track_rects: &mut track_rects,
        new_track_drop_rect: None,
        has_clipboard: has_cb,
    };
    let mut out = StudioCollect::default();
    let mut last_lane_w = 400.0_f32;
    let mut nav_changed = false;
    let mut y_nav_changed = false;
    let mut toolbar_zoom_changed = false;
    let mut sync_reenabled = false;
    let mut body_scroll_changed = false;
    let mut ruler_scrolled = false;
    let mut studio_lane_rect: Option<Rect> = None;
    let mut studio_content_x0: Option<f32> = None;

    let scrubbing_id = egui::Id::unique("as-scrubbing");
    if !ui.input(|i| i.pointer.primary_down()) {
        ui.ctx().data_mut(|d| d.remove::<bool>(scrubbing_id));
    }
    let as_scrubbing = ui.ctx().data(|d| d.get_temp::<bool>(scrubbing_id)).unwrap_or(false);

    let last_cur_id = egui::Id::unique("as-last-cur");
    let prev_cur = ui.ctx().data(|d| d.get_temp::<usize>(last_cur_id));
    let cur_changed = prev_cur.is_some_and(|prev| prev != cur);
    ui.ctx().data_mut(|d| d.insert_temp(last_cur_id, cur));

    egui::Frame::NONE.inner_margin(egui::Margin::same(4)).show(ui, |ui| {
        let panel_rect = ui.max_rect();
        ui.set_clip_rect(panel_rect.intersect(ui.clip_rect()));
        let panel_w = panel_rect.width();
        let scrub_slider_w = ((panel_w - 640.0) * 0.055 + 46.0).clamp(46.0, 64.0);
        let zoom_slider_w = ((panel_w - 520.0) * 0.08 + 56.0).clamp(56.0, 88.0);
        let has_sel = !selection.selected_audio_clips().is_empty();
        let left_ctx = ToolbarLeftCtx {
            t: &t,
            tl,
            audio: audio_opt,
            playing,
            speed,
            selection: &selection,
            scrub_opts,
            scrub_slider_w,
        };
        let mut right_ctx = ToolbarRightCtx {
            t: &t,
            has_selection: has_sel,
            pitch: &mut pitch,
            row_scale: &mut row_scale,
            follow: &mut follow,
            sync_zoom_scroll: &mut sync_zoom_scroll,
            zoom_changed: &mut toolbar_zoom_changed,
            sync_reenabled: &mut sync_reenabled,
            zoom_slider_w,
            scrub_opts,
        };
        if panel_w >= 1080.0 {
            ui.horizontal(|ui| {
                paint_toolbar_left(ui, &left_ctx, &mut out);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    paint_toolbar_right(ui, &mut right_ctx, &mut out, true);
                });
            });
        } else {
            ui.horizontal(|ui| paint_toolbar_left(ui, &left_ctx, &mut out));
            ui.horizontal(|ui| paint_toolbar_right(ui, &mut right_ctx, &mut out, false));
        }
        ui.separator();

        let outer = ui.available_rect_before_wrap().intersect(panel_rect);
        if outer.height() < RULER_H + 16.0 || outer.width() < 160.0 {
            return;
        }
        let header_w = 216.0_f32.min((outer.width() * 0.36).max(140.0));
        let lane_w = (outer.width() - header_w).max(60.0);
        last_lane_w = lane_w;

        let nav_rect = Rect::from_min_max(pos2(outer.left() + header_w, outer.top()), outer.max);
        let vis_w_id = egui::Id::unique("as-last-vis-w");
        let eff_lane_w = ui
            .ctx()
            .data(|d| d.get_temp::<f32>(vis_w_id))
            .filter(|w| (*w - lane_w).abs() < 32.0)
            .unwrap_or(lane_w)
            .max(1.0);
        let max_sx_nav = ((vis_len as f32 * pitch) - eff_lane_w).max(0.0);
        (nav_changed, y_nav_changed) = handle_studio_nav(ui, nav_rect, nav_rect.left(), max_sx_nav, &mut pitch, &mut scroll);

        let max_sx_now = ((vis_len as f32 * pitch) - eff_lane_w).max(0.0);
        if follow && (playing || (cur_changed && !as_scrubbing)) {
            let cur_sx = timeline_ruler::clamp_render_scroll_x(scroll.x, max_sx_now);
            if let Some(fx) = timeline_ruler::compute_follow_scroll_x(cur, pitch, cur_sx, eff_lane_w, max_sx_now) {
                scroll.x = fx;
                nav_changed = true;
            }
        }

        let render_scroll_x = timeline_ruler::clamp_render_scroll_x(scroll.x, max_sx_now);
        let corner_rect = Rect::from_min_size(outer.min, vec2(header_w, RULER_H));
        let ruler_rect = Rect::from_min_size(pos2(outer.left() + header_w, outer.top()), vec2(lane_w, RULER_H));
        paint_studio_corner(ui, &t, corner_rect, audio_opt.map_or(0, |a| a.tracks.len()));

        let ruler_content_x0 = ruler_rect.left() - render_scroll_x;
        let show_cache_bar = crate::canvas::playback_cache::playback_cache_enabled(app)
            && matches!(
                app.ui.timeline.cache_bar_visibility,
                crate::panels::timeline_ui::CacheBarVisibility::AudioStudioOnly
                    | crate::panels::timeline_ui::CacheBarVisibility::TimelineAndAudioStudio
            );
        let cache_runs = if show_cache_bar {
            let vis_max = vis_len.max(len).max(1);
            let first = (((ruler_rect.left() - ruler_content_x0) / pitch).floor().max(0.0) as usize).min(vis_max - 1);
            let last = (((ruler_rect.right() - ruler_content_x0) / pitch).ceil().max(0.0) as usize).min(vis_max - 1);
            crate::canvas::playback_cache::collect_ruler_cache_runs(
                app,
                &doc,
                content_rev,
                first,
                last,
                pitch,
                ui.ctx().pixels_per_point().max(1.0),
            )
        } else {
            Vec::new()
        };
        let mut ruler_ctx = RulerInteractionCtx {
            t: &t,
            tl,
            ruler_rect,
            content_x0: ruler_content_x0,
            p: pitch,
            len,
            cur,
            playing,
            scroll_x: &mut scroll.x,
            max_sx: max_sx_now,
            ruler_scrolled: &mut ruler_scrolled,
        };
        let preview_work = paint_pinned_ruler(ui, &mut ruler_ctx, audio_opt, vis_len, &cache_runs, &mut out);
        if ruler_scrolled {
            nav_changed = true;
        }

        let body_rect = Rect::from_min_max(pos2(outer.left(), outer.top() + RULER_H), outer.max);
        if let Some(audio) = audio_opt.filter(|a| !a.tracks.is_empty()) {
            let body_ctx = TracksBodyCtx {
                t: &t,
                tl,
                audio,
                body_rect,
                header_w,
                pitch,
                row_h: row_height_for_scale(row_scale),
                len,
                vis_len,
                cur,
                playing,
                preview_work,
                x_external: nav_changed || toolbar_zoom_changed,
                y_external: y_nav_changed,
            };
            let body_res = render_tracks_body(ui, &body_ctx, &mut scroll, &mut collapsed, &mut audio_ui, &mut selection, &mut out);
            body_scroll_changed = body_res.scroll_changed;
            studio_lane_rect = Some(body_res.lane_rect);
            studio_content_x0 = Some(body_res.content_x0);
        } else {
            audio_ui.track_rects.clear();
            studio_lane_rect = Some(nav_rect);
            studio_content_x0 = Some(nav_rect.left() - render_scroll_x);
            ui.scope_builder(egui::UiBuilder::new().max_rect(body_rect), |ui| {
                render_empty_studio(ui, &t, &mut out);
            });
        }
    });

    app.ui.timeline.audio_studio_lane_rect = studio_lane_rect;
    app.ui.timeline.audio_studio_content_x0 = studio_content_x0;

    app.ui.timeline.sync_zoom_scroll = sync_zoom_scroll;
    if sync_reenabled || (sync_zoom_scroll && (nav_changed || toolbar_zoom_changed || body_scroll_changed)) {
        app.ui.timeline.broadcast_zoom_scroll(pitch, scroll.x);
        app.ui.timeline.audio_studio_scroll.y = scroll.y;
    } else if !sync_zoom_scroll {
        app.ui.timeline.audio_studio_pitch = pitch;
        app.ui.timeline.audio_studio_scroll = scroll;
    } else {
        app.ui.timeline.audio_studio_scroll.y = scroll.y;
    }
    app.ui.timeline.audio_studio_row_scale = row_scale;
    app.ui.timeline.audio_studio_follow = follow;
    app.ui.timeline.audio_studio_collapsed_tracks = collapsed;
    app.ui.timeline.selection = selection;
    app.ui.timeline.audio_clip_drag = clip_drag;
    app.ui.timeline.selected_audio_vol_point = selected_vol_point;
    app.ui.timeline.audio_rename = rename;
    app.ui.timeline.audio_waveform_gain = wf_gain.clamp(0.25, 4.0);
    app.ui.timeline.audio_quick_duck_ramp_sec = quick_duck_ramp.clamp(0.02, 2.0);
    app.ui.timeline.audio_studio_track_rects = track_rects;
    app.ui.timeline.audio_studio_track_rects_frame = frame_nr;

    let fit_all = out.fit_all;
    let fit_clip = out.fit_clip;
    let ctx = ui.ctx().clone();
    drop(doc);
    apply_studio_collect(app, &ctx, out);
    if fit_all || fit_clip {
        apply_fit_requests(app, last_lane_w, fit_all, fit_clip);
    }
}