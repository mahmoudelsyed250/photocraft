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
    db_to_volume, format_db, paint_audio_drag_overlay, paint_audio_track_row, paint_ms_toggle,
    paint_new_track_drop_zone, paint_pan_drag_pill, paint_ruler_markers, paint_track_add_button,
    paint_track_menu_button, paint_wf_gain_pill, render_audio_inline_rename, volume_to_db,
};
use crate::theme::Tokens;
use crate::timeline_ui::{
    AudioImportMode, TimelineSelection, apply_move_clips_to_new_track, apply_playback_toggle, clamp_pitch,
    playhead_color, select_audio_clips_from_reply, start_audio_import_dialog, start_playback_audio_at_current,
    sync_timeline_selection_from_app,
};

const RULER_H: f32 = 22.0;
const COLLAPSED_ROW_H: f32 = 24.0;
const MIN_STUDIO_PITCH: f32 = 4.0;
const MAX_STUDIO_PITCH: f32 = 96.0;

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

fn should_paint_ruler_label(f: usize, cur: usize, p: f32, len: usize) -> bool {
    if f == cur || f == 0 || f + 1 == len {
        return true;
    }
    let step = if p >= 26.0 {
        1
    } else if p >= 14.0 {
        2
    } else if p >= 8.0 {
        5
    } else {
        10
    };
    (f + 1).is_multiple_of(step)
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

#[allow(clippy::too_many_arguments)]
fn paint_toolbar_left(
    ui: &mut egui::Ui,
    t: &Tokens,
    tl: &Timeline,
    audio: Option<&AudioTimeline>,
    playing: bool,
    speed: f32,
    selection: &TimelineSelection,
    out: &mut StudioCollect,
) {
    if crate::widgets::secondary_button(ui, tl!("+ Import Audio..."), 0.0).clicked() {
        out.stop_play = true;
        out.open_add_track_dialog = true;
    }
    if crate::widgets::secondary_button(ui, tl!("+ Track"), 0.0).clicked() {
        out.actions.push(("animation.audio.addTrack", json!({})));
    }
    let split_targets = resolve_studio_split_targets(audio, tl, selection);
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
    let play_ic = if playing { "pause" } else { "play" };
    let play_tip = if playing { tl!("Pause (Space)") } else { tl!("Play (Space)") };
    if crate::icons::button(ui, play_ic, 22.0, playing, play_tip).clicked() {
        out.toggle_play = true;
    }
    if crate::icons::button(ui, "square", 22.0, false, tl!("Stop")).clicked() {
        if !playing {
            out.actions.push(("timeline.setFrame", json!({ "frame": 0 })));
        }
        out.stop_play = true;
    }
    let spd_lbl = format!("{speed:.2}x").replace(".00x", "x").replace(".50x", ".5x");
    let spd_resp = ui.add(egui::Button::new(RichText::new(&spd_lbl).monospace().size(10.5)));
    spd_resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, "Audio Studio playback speed"));
    egui::Popup::menu(&spd_resp).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside).show(|ui| {
        for s in PLAYBACK_SPEEDS {
            let lbl = format!("{s}x");
            if ui.selectable_label((speed - s).abs() < 1e-3, lbl).clicked() {
                out.set_playback_speed = Some(s);
                ui.close();
            }
        }
    });
    ui.separator();
    let len = tl.duration.max(1);
    let cur = tl.current.min(len - 1);
    let sec = cur as f64 / f64::from(tl.fps.max(1e-3));
    ui.label(
        RichText::new(format!("F {}/{} | {:.2}s", cur + 1, len, sec))
            .monospace()
            .size(10.5)
            .color(t.text_dim),
    );
}

#[allow(clippy::too_many_arguments)]
fn paint_toolbar_right(
    ui: &mut egui::Ui,
    t: &Tokens,
    has_selection: bool,
    pitch: &mut f32,
    row_scale: &mut f32,
    follow: &mut bool,
    scrub_opts: AudioToolbarOpts,
    out: &mut StudioCollect,
) {
    let scrub_resp = crate::icons::button(ui, "sliders-horizontal", 22.0, false, tl!("Audio Scrub Settings"));
    egui::Popup::menu(&scrub_resp).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside).show(|ui| {
        ui.set_min_width(240.0);
        let mut aud_res = AudioMenuResult::default();
        audio_scrub_settings_ui(ui, t, scrub_opts, &mut aud_res);
        out.merge_audio(aud_res);
    });
    ui.separator();
    let mut z = *pitch;
    ui.add(egui::Slider::new(&mut z, MIN_STUDIO_PITCH..=MAX_STUDIO_PITCH).show_value(false).custom_formatter(|v, _| format!("{v:.0}px")));
    if (z - *pitch).abs() > 1e-3 {
        *pitch = clamp_studio_pitch(z);
    }
    ui.label(RichText::new(tl!("Zoom")).size(10.0).color(t.text_dim));
    ui.separator();
    for (scale, lbl) in [(2.0_f32, "2x"), (1.5_f32, "1.5x"), (1.0_f32, "1x")] {
        let active = (*row_scale - scale).abs() < 0.1;
        let btn = ui.selectable_label(active, RichText::new(lbl).monospace().size(10.0));
        btn.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, format!("Audio Studio height {lbl}")));
        if btn.clicked() {
            *row_scale = scale;
        }
    }
    ui.separator();
    let flw = ui.selectable_label(*follow, RichText::new(tl!("Follow")).size(10.0));
    if flw.on_hover_text(tl!("Auto-scroll horizontally to follow playhead during playback")).clicked() {
        *follow = !*follow;
    }
    if ui.add_enabled(has_selection, egui::Button::new(RichText::new(tl!("Fit Clip")).size(10.0))).clicked() {
        out.fit_clip = true;
    }
    if ui.add(egui::Button::new(RichText::new(tl!("Fit All")).size(10.0))).clicked() {
        out.fit_all = true;
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_pinned_ruler(
    ui: &mut egui::Ui,
    t: &Tokens,
    tl: &Timeline,
    audio: Option<&AudioTimeline>,
    ruler_rect: Rect,
    scroll_x: f32,
    p: f32,
    len: usize,
    vis_len: usize,
    cur: usize,
    playing: bool,
    out: &mut StudioCollect,
) {
    ui.painter().rect_filled(ruler_rect, CornerRadius::ZERO, t.chrome);
    let clipped = ui.painter().with_clip_rect(ruler_rect);
    let content_x0 = ruler_rect.left() - scroll_x;
    let vis_len = vis_len.max(len).max(1);
    let first = (((ruler_rect.left() - content_x0) / p).floor().max(0.0) as usize).min(vis_len - 1);
    let last = (((ruler_rect.right() - content_x0) / p).ceil().max(0.0) as usize).min(vis_len - 1);
    let work_start = tl.work_start.min(len.saturating_sub(1));
    let work_end = tl.work_end.clamp(work_start + 1, len.max(1));

    for f in first..=last {
        let cell = Rect::from_min_size(pos2(content_x0 + f as f32 * p, ruler_rect.top()), vec2(p, RULER_H)).shrink2(vec2(0.5, 0.5));
        let in_work = (work_start..work_end).contains(&f);
        let fill = if f == cur { t.accent_soft } else if in_work { t.card } else { t.chrome };
        clipped.rect_filled(cell, CornerRadius::ZERO, fill);
        if should_paint_ruler_label(f, cur, p, vis_len) {
            let fg = if f == cur { t.accent_text } else { t.text_dim };
            clipped.text(cell.center(), Align2::CENTER_CENTER, (f + 1).to_string(), FontId::monospace(9.5), fg);
        }
    }
    if work_start > 0 || work_end < len {
        let wx0 = content_x0 + work_start as f32 * p;
        let wx1 = content_x0 + work_end as f32 * p;
        clipped.rect_filled(Rect::from_min_max(pos2(wx0, ruler_rect.top()), pos2(wx1, ruler_rect.top() + 2.0)), CornerRadius::ZERO, t.accent_border);
    }
    if (first..=last).contains(&cur) {
        let ph_x = content_x0 + (cur as f32 + 0.5) * p;
        let half_w = 5.0_f32.min(p * 0.45).max(3.0);
        let top_y = (ruler_rect.bottom() - 6.0).max(ruler_rect.top() + 2.0);
        clipped.add(egui::Shape::convex_polygon(
            vec![pos2(ph_x - half_w, top_y), pos2(ph_x + half_w, top_y), pos2(ph_x, ruler_rect.bottom())],
            playhead_color(t),
            Stroke::NONE,
        ));
    }
    ui.painter().line_segment([ruler_rect.left_bottom(), ruler_rect.right_bottom()], Stroke::new(1.0, t.card_border));

    let resp = ui.interact(ruler_rect, ui.make_persistent_id("audio-studio-ruler"), Sense::click_and_drag());
    let mut marker_out = AudioMenuResult::default();
    let hit_marker = paint_ruler_markers(ui, t, audio, ruler_rect, content_x0, p, first, last, "studio", &mut marker_out);
    out.merge_audio(marker_out);
    if hit_marker {
        return;
    }
    let frame_at = |pos: Pos2| (((pos.x - content_x0) / p).floor() as isize).clamp(0, (len.saturating_sub(1)) as isize) as usize;
    if resp.is_pointer_button_down_on() || resp.clicked() || resp.dragged() {
        if playing {
            out.stop_play = true;
        }
        if let Some(pos) = resp.interact_pointer_pos().or_else(|| ui.input(|i| i.pointer.interact_pos().or_else(|| i.pointer.latest_pos()))) {
            let target = frame_at(pos);
            if target != cur {
                out.scrubbed_frame = Some(target);
                out.scrub_is_drag = resp.dragged() || !resp.clicked();
                out.actions.push(("timeline.setFrame", json!({ "frame": target })));
            } else if resp.clicked() {
                out.scrubbed_frame = Some(target);
                out.scrub_is_drag = false;
            }
        }
    }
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
        ui.ctx().data_mut(|d| d.remove_temp::<f32>(temp_id));
        if (live_vol - track.volume).abs() > 1e-4 {
            out.stop = true;
            out.actions.push(("animation.audio.setProps", json!({ "trackId": track.id.0, "volume": live_vol })));
        }
    }
    if resp.double_clicked() {
        ui.ctx().data_mut(|d| d.remove_temp::<f32>(temp_id));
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
    let bot_row = Rect::from_min_max(pos2(row_rect.left(), row_rect.top() + 24.0), pos2(row_rect.right(), (row_rect.top() + 48.0).min(row_rect.bottom())));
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

fn consume_studio_ctrl_zoom(ui: &egui::Ui) -> f32 {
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
            egui::Event::Zoom(z) => {
                if z.is_finite() && *z > 0.0 {
                    dy += (*z - 1.0) * 8.0;
                }
                false
            }
            _ => true,
        });
        i.smooth_scroll_delta = Vec2::ZERO;
        dy
    })
}

fn consume_studio_shift_wheel_x(ui: &egui::Ui) -> f32 {
    ui.input_mut(|i| {
        let dx = if i.smooth_scroll_delta.x.abs() > 0.01 {
            i.smooth_scroll_delta.x
        } else {
            i.smooth_scroll_delta.y
        };
        i.events.retain(|ev| !matches!(ev, egui::Event::MouseWheel { .. }));
        i.smooth_scroll_delta = Vec2::ZERO;
        dx
    })
}

#[allow(clippy::too_many_arguments)]
fn handle_studio_nav(
    ui: &egui::Ui,
    nav_rect: Rect,
    lane_left: f32,
    pitch: &mut f32,
    scroll: &mut Vec2,
) {
    let hover = ui.input(|i| i.pointer.hover_pos());
    let over = hover.is_some_and(|p| nav_rect.contains(p));
    if !over {
        return;
    }
    let (ctrl, shift, mid_down, delta) = ui.input(|i| {
        (
            i.modifiers.ctrl || i.modifiers.command,
            i.modifiers.shift,
            i.pointer.button_down(egui::PointerButton::Middle),
            i.pointer.delta(),
        )
    });
    if ctrl {
        let dy = consume_studio_ctrl_zoom(ui);
        if dy.abs() > 0.01 {
            let old_p = *pitch;
            let factor = 1.12_f32.powf(dy.clamp(-6.0, 6.0));
            let new_p = clamp_studio_pitch(old_p * factor);
            if (new_p - old_p).abs() > 1e-3 {
                let anchor_x = hover.map_or(lane_left, |p| p.x) - lane_left;
                let frame_under = (scroll.x + anchor_x) / old_p.max(1e-3);
                *pitch = new_p;
                scroll.x = (frame_under * new_p - anchor_x).max(0.0);
            }
        }
    } else if shift {
        let dx = consume_studio_shift_wheel_x(ui);
        if dx.abs() > 0.01 {
            scroll.x = (scroll.x - dx).max(0.0);
        }
    }
    if mid_down && (delta.x.abs() > 0.0 || delta.y.abs() > 0.0) {
        scroll.x = (scroll.x - delta.x).max(0.0);
        scroll.y = (scroll.y - delta.y).max(0.0);
        ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
    }
}

#[allow(clippy::too_many_arguments)]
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

#[allow(clippy::too_many_arguments)]
fn render_tracks_body(
    ui: &mut egui::Ui,
    t: &Tokens,
    tl: &Timeline,
    audio: &AudioTimeline,
    body_rect: Rect,
    header_w: f32,
    scroll: &mut Vec2,
    pitch: f32,
    row_h: f32,
    vis_len: usize,
    cur: usize,
    collapsed_set: &mut BTreeSet<AudioTrackId>,
    audio_ui: &mut AudioUiState<'_>,
    selection: &mut TimelineSelection,
    out: &mut StudioCollect,
) {
    let header_rect = Rect::from_min_max(body_rect.min, pos2(body_rect.left() + header_w, body_rect.bottom()));
    let lane_rect = Rect::from_min_max(pos2(body_rect.left() + header_w, body_rect.top()), body_rect.max);
    let lane_w = lane_rect.width().max(60.0);
    let content_w = (vis_len as f32 * pitch).max(lane_w);
    let visible_tracks: Vec<&AudioTrack> = audio.tracks.iter().filter(|tr| tr.visible).collect();
    let show_drop_zone = audio_ui
        .clip_drag
        .as_ref()
        .is_some_and(|d| d.source() == audio_ui.source && matches!(d, AudioClipDrag::Move { .. }));

    let mut row_offsets: Vec<(&AudioTrack, f32, f32, bool)> = Vec::with_capacity(visible_tracks.len());
    let mut y_acc = 0.0_f32;
    for tr in &visible_tracks {
        let is_col = collapsed_set.contains(&tr.id);
        let h = if is_col { COLLAPSED_ROW_H } else { row_h };
        row_offsets.push((tr, y_acc, h, is_col));
        y_acc += h;
    }
    let drop_y_local = y_acc;
    let total_h = (y_acc + if show_drop_zone { AUDIO_DROP_ZONE_H } else { 0.0 } + 24.0).max(body_rect.height());
    let max_sx = (content_w - lane_w).max(0.0);
    let max_sy = (total_h - body_rect.height()).max(0.0);
    scroll.x = scroll.x.clamp(0.0, max_sx);
    scroll.y = scroll.y.clamp(0.0, max_sy);

    let mut aud_res = AudioMenuResult::default();
    audio_ui.track_rects.clear();
    audio_ui.new_track_drop_rect = None;

    let mut scroll_out_offset = *scroll;
    ui.scope_builder(egui::UiBuilder::new().max_rect(lane_rect), |ui| {
        let sa = egui::ScrollArea::both()
            .id_salt("audio-studio-lanes")
            .scroll_offset(*scroll)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                let (canvas_rect, bg_resp) = ui.allocate_exact_size(vec2(content_w, total_h), Sense::click());
                ui.painter().rect_filled(canvas_rect, CornerRadius::ZERO, t.chrome);
                let content_x0 = canvas_rect.left();
                let mut tracks_union: Option<Rect> = None;

                for &(tr, ry, rh, _) in &row_offsets {
                    let tr_rect = Rect::from_min_size(pos2(lane_rect.left(), canvas_rect.top() + ry), vec2(lane_w, rh));
                    audio_ui.track_rects.push((tr.id, tr_rect));
                    tracks_union = Some(tracks_union.map_or(tr_rect, |u| u.union(tr_rect)));
                }
                if show_drop_zone {
                    let dr = Rect::from_min_size(pos2(lane_rect.left(), canvas_rect.top() + drop_y_local), vec2(lane_w, AUDIO_DROP_ZONE_H));
                    audio_ui.new_track_drop_rect = Some(dr);
                    tracks_union = Some(tracks_union.map_or(dr, |u| u.union(dr)));
                }

                let ph_x = content_x0 + (cur as f32 + 0.5) * pitch;
                for &(tr, ry, rh, _) in &row_offsets {
                    let tr_rect = Rect::from_min_size(pos2(lane_rect.left(), canvas_rect.top() + ry), vec2(lane_w, rh));
                    if tr_rect.bottom() < lane_rect.top() || tr_rect.top() > lane_rect.bottom() {
                        continue;
                    }
                    paint_audio_track_row(ui, t, tl, audio, tr, tr_rect, content_x0, pitch, vis_len, cur, "studio", audio_ui, selection, false, &mut aud_res);
                    if (tr_rect.left()..=tr_rect.right()).contains(&ph_x) {
                        ui.painter()
                            .with_clip_rect(tr_rect)
                            .line_segment([pos2(ph_x, tr_rect.top()), pos2(ph_x, tr_rect.bottom())], Stroke::new(1.5, playhead_color(t)));
                    }
                }
                if let Some(dr) = audio_ui.new_track_drop_rect {
                    let active = audio_ui
                        .clip_drag
                        .as_ref()
                        .is_some_and(|d| d.source() == audio_ui.source && matches!(d, AudioClipDrag::Move { create_new_track: true, .. }));
                    paint_new_track_drop_zone(ui.painter(), t, dr, active);
                }
                if let Some(bounds) = tracks_union {
                    let px_per_sec = f64::from(tl.fps.max(1e-3)) * f64::from(pitch);
                    paint_audio_drag_overlay(ui.painter(), t, audio_ui, content_x0, px_per_sec, bounds);
                }
                if bg_resp.clicked() && audio_ui.clip_drag.is_none() {
                    let (ctrl, shift) = ui.input(|i| (i.modifiers.ctrl || i.modifiers.command, i.modifiers.shift));
                    if !ctrl && !shift {
                        selection.clear();
                    }
                }
            });
        scroll_out_offset = sa.state.clamped_offset();
    });
    scroll.x = scroll_out_offset.x.clamp(0.0, max_sx);
    scroll.y = scroll_out_offset.y.clamp(0.0, max_sy);

    ui.scope_builder(egui::UiBuilder::new().max_rect(header_rect), |ui| {
        ui.set_clip_rect(header_rect);
        ui.painter().rect_filled(header_rect, CornerRadius::ZERO, t.card);
        for &(tr, ry, rh, is_col) in &row_offsets {
            let hr = Rect::from_min_size(pos2(header_rect.left(), header_rect.top() + ry - scroll.y), vec2(header_w, rh));
            if hr.bottom() < header_rect.top() || hr.top() > header_rect.bottom() {
                continue;
            }
            let audible = audio.track_is_audible(tr);
            paint_studio_header(ui, t, hr, tr, audible, is_col, collapsed_set, audio_ui, &mut aud_res);
        }
        if show_drop_zone {
            let dl = Rect::from_min_size(pos2(header_rect.left(), header_rect.top() + drop_y_local - scroll.y), vec2(header_w, AUDIO_DROP_ZONE_H));
            ui.painter().rect_filled(dl, CornerRadius::ZERO, t.chrome.gamma_multiply(0.85));
            ui.painter().line_segment([dl.left_bottom(), dl.right_bottom()], Stroke::new(1.0, t.card_border));
        }
        ui.painter().line_segment([header_rect.right_top(), header_rect.right_bottom()], Stroke::new(1.0, t.card_border));
    });

    out.merge_audio(aud_res);
}

fn apply_fit_requests(
    app: &mut PhotocraftApp,
    tl: &Timeline,
    audio: Option<&AudioTimeline>,
    lane_w: f32,
    fit_all: bool,
    fit_clip: bool,
) {
    if fit_all {
        let total = audio_scroll_frames(tl.duration.max(1), audio, tl.fps).max(4);
        app.ui.timeline.audio_studio_pitch = clamp_studio_pitch((lane_w - 16.0).max(40.0) / total as f32);
        app.ui.timeline.audio_studio_scroll.x = 0.0;
    } else if fit_clip
        && let Some(audio) = audio
    {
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
            app.ui.timeline.audio_studio_pitch = new_p;
            app.ui.timeline.audio_studio_scroll.x = ((min_s * fps) as f32 * new_p - lane_w * 0.075).max(0.0);
        }
    }
}

fn apply_studio_collect(app: &mut PhotocraftApp, ctx: &egui::Context, c: StudioCollect) {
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

/// Main entry point for the dockable/floating Audio Studio panel.
pub(crate) fn panel_body(app: &mut PhotocraftApp, ui: &mut egui::Ui) {
    let frame_nr = ui.ctx().cumulative_frame_nr();
    app.ui.timeline.last_audio_studio_rect = Some(ui.clip_rect());
    app.ui.timeline.last_audio_studio_frame = frame_nr;
    let Some(doc) = app.session.active().map(|st| st.doc.clone()) else {
        ui.weak(tl!("Open a document to use Audio Studio."));
        return;
    };
    let Some(tl) = doc.timeline.as_ref() else {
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
    let mut collapsed = std::mem::take(&mut app.ui.timeline.audio_studio_collapsed_tracks);
    let mut selection = app.ui.timeline.selection.clone();
    let mut clip_drag = app.ui.timeline.audio_clip_drag.clone();
    let mut rename = app.ui.timeline.audio_rename.clone();
    let mut wf_gain = app.ui.timeline.audio_waveform_gain;
    let mut track_rects = std::mem::take(&mut app.ui.timeline.audio_studio_track_rects);
    let has_cb = app.session.audio_clipboard.as_ref().is_some_and(|c| !c.entries.is_empty());
    let mut audio_ui = AudioUiState {
        source: AudioPanelSource::AudioStudio,
        clip_drag: &mut clip_drag,
        rename: &mut rename,
        waveform_gain: &mut wf_gain,
        track_rects: &mut track_rects,
        new_track_drop_rect: None,
        has_clipboard: has_cb,
    };
    let mut out = StudioCollect::default();
    let mut last_lane_w = 400.0_f32;

    egui::Frame::NONE.inner_margin(egui::Margin::same(4)).show(ui, |ui| {
        ui.horizontal(|ui| {
            paint_toolbar_left(ui, &t, tl, audio_opt, playing, speed, &selection, &mut out);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let has_sel = !selection.selected_audio_clips().is_empty();
                paint_toolbar_right(ui, &t, has_sel, &mut pitch, &mut row_scale, &mut follow, scrub_opts, &mut out);
            });
        });
        ui.separator();

        let outer = ui.available_rect_before_wrap();
        if outer.height() < RULER_H + 16.0 || outer.width() < 160.0 {
            return;
        }
        let header_w = 216.0_f32.min((outer.width() * 0.36).max(140.0));
        let lane_w = (outer.width() - header_w).max(60.0);
        last_lane_w = lane_w;

        let nav_rect = Rect::from_min_max(pos2(outer.left() + header_w, outer.top()), outer.max);
        handle_studio_nav(ui, nav_rect, nav_rect.left(), &mut pitch, &mut scroll);

        if playing && follow {
            let ph_x = (cur as f32 + 0.5) * pitch;
            if ph_x < scroll.x + 24.0 || ph_x > scroll.x + lane_w - 24.0 {
                scroll.x = (ph_x - lane_w * 0.25).max(0.0);
            }
        }

        let corner_rect = Rect::from_min_size(outer.min, vec2(header_w, RULER_H));
        let ruler_rect = Rect::from_min_size(pos2(outer.left() + header_w, outer.top()), vec2(lane_w, RULER_H));
        ui.painter().rect_filled(corner_rect, CornerRadius::ZERO, t.chrome);
        ui.painter().line_segment([corner_rect.left_bottom(), corner_rect.right_bottom()], Stroke::new(1.0, t.card_border));
        ui.painter().line_segment([corner_rect.right_top(), corner_rect.right_bottom()], Stroke::new(1.0, t.card_border));
        let track_cnt = audio_opt.map_or(0, |a| a.tracks.len());
        ui.painter().text(
            pos2(corner_rect.left() + 8.0, corner_rect.center().y),
            Align2::LEFT_CENTER,
            format!("TRACKS ({track_cnt})"),
            FontId::monospace(9.5),
            t.text_dim,
        );
        paint_pinned_ruler(ui, &t, tl, audio_opt, ruler_rect, scroll.x, pitch, len, vis_len, cur, playing, &mut out);

        let body_rect = Rect::from_min_max(pos2(outer.left(), outer.top() + RULER_H), outer.max);
        if let Some(audio) = audio_opt.filter(|a| !a.tracks.is_empty()) {
            let row_h = row_height_for_scale(row_scale);
            render_tracks_body(
                ui, &t, tl, audio, body_rect, header_w, &mut scroll, pitch, row_h, vis_len, cur,
                &mut collapsed, &mut audio_ui, &mut selection, &mut out,
            );
        } else {
            audio_ui.track_rects.clear();
            ui.scope_builder(egui::UiBuilder::new().max_rect(body_rect), |ui| {
                render_empty_studio(ui, &t, &mut out);
            });
        }
    });

    app.ui.timeline.audio_studio_pitch = pitch;
    app.ui.timeline.audio_studio_scroll = scroll;
    app.ui.timeline.audio_studio_row_scale = row_scale;
    app.ui.timeline.audio_studio_follow = follow;
    app.ui.timeline.audio_studio_collapsed_tracks = collapsed;
    app.ui.timeline.selection = selection;
    app.ui.timeline.audio_clip_drag = clip_drag;
    app.ui.timeline.audio_rename = rename;
    app.ui.timeline.audio_waveform_gain = wf_gain.clamp(0.25, 4.0);
    app.ui.timeline.audio_studio_track_rects = track_rects;
    app.ui.timeline.audio_studio_track_rects_frame = frame_nr;

    let fit_all = out.fit_all;
    let fit_clip = out.fit_clip;
    let ctx = ui.ctx().clone();
    apply_studio_collect(app, &ctx, out);
    if fit_all || fit_clip {
        apply_fit_requests(app, tl, audio_opt, last_lane_w, fit_all, fit_clip);
    }
}