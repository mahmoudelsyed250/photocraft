//! On-demand interactive audio engine (`AudioPlayer`) and compact Timeline audio UI helpers:
//! - In-Frame Waveform Overlay (renders peaks directly inside `exposure_strip` cells with 0 extra height)
//! - Multi-track bipolar waveform rows with seconds-only (`f64`) clip positioning and drag-slip
//! - Click-free fade-enveloped WAV playback and scrubbing via `winsafe::PlaySound` on Windows desktop.

use std::path::PathBuf;

use egui::{Rect, RichText, Sense, Stroke, StrokeKind, pos2, vec2};
use photocraft_doc::{AudioTimeline, AudioTrack, AudioTrackId, Timeline};
use serde_json::{Value, json};

use crate::theme::Tokens;

/// Height of a frame-aligned Audio Waveform Track row.
pub(crate) const AUDIO_ROW_H: f32 = 32.0;

type AudioCacheKey = (u64, u32, usize, usize);

/// Desktop audio playback & scrubbing controller (clean-room safe wrapper around Windows `winmm`).
#[derive(Default)]
pub struct AudioPlayer {
    active_paths: Vec<PathBuf>,
    cached_loop: Option<(AudioCacheKey, PathBuf)>,
    is_looping_key: Option<AudioCacheKey>,
    seq: u64,
}

impl Drop for AudioPlayer {
    fn drop(&mut self) {
        self.stop();
        if let Some((_, p)) = self.cached_loop.take() {
            let _ = std::fs::remove_file(p);
        }
        for p in self.active_paths.drain(..) {
            let _ = std::fs::remove_file(p);
        }
    }
}

impl AudioPlayer {
    /// Plays `audio` aligned to `from_frame..end_frame` in true wall-clock seconds.
    pub fn play_from(&mut self, audio: &AudioTimeline, tl: &Timeline, from_frame: usize, end_frame: usize) {
        self.is_looping_key = None;
        let fps = f64::from(tl.fps.max(1e-3));
        let start_sec = from_frame as f64 / fps;
        let frames = end_frame.saturating_sub(from_frame).max(1);
        let dur_sec = frames as f64 / fps;
        if let Some(wav) = audio.extract_wav_slice(start_sec, dur_sec, 4.0) {
            self.play_wav_bytes(&wav, false);
        } else {
            self.stop();
        }
    }

    /// Plays and loops `audio` continuously across `start_frame..end_frame` using a cached WAV slice.
    pub fn play_loop(&mut self, audio: &AudioTimeline, tl: &Timeline, start_frame: usize, end_frame: usize) {
        let key: AudioCacheKey = (audio.identity_hash(), tl.fps.to_bits(), start_frame, end_frame);
        if self.is_looping_key == Some(key) {
            return;
        }
        if let Some((cached_key, path)) = &self.cached_loop
            && *cached_key == key
            && path.exists()
        {
            self.play_wav_file(path, true);
            self.is_looping_key = Some(key);
            return;
        }
        let fps = f64::from(tl.fps.max(1e-3));
        let start_sec = start_frame as f64 / fps;
        let frames = end_frame.saturating_sub(start_frame).max(1);
        let dur_sec = frames as f64 / fps;
        if let Some(wav) = audio.extract_wav_slice(start_sec, dur_sec, 2.0) {
            #[cfg(target_os = "windows")]
            {
                self.seq = self.seq.saturating_add(1);
                let path = std::env::temp_dir().join(format!("photocraft_audio_loop_{}_{}.wav", std::process::id(), self.seq));
                if std::fs::write(&path, &wav).is_ok() {
                    if let Some((_, old)) = self.cached_loop.replace((key, path.clone())) {
                        let _ = std::fs::remove_file(old);
                    }
                    self.play_wav_file(&path, true);
                    self.is_looping_key = Some(key);
                    return;
                }
            }
            #[cfg(not(target_os = "windows"))]
            let _ = wav;
            self.is_looping_key = Some(key);
        } else {
            self.stop();
        }
    }

    /// Plays a short click-free (`4 ms` fade-in/out) audio slice for the scrubbed `frame`.
    pub fn play_scrub_frame(&mut self, audio: &AudioTimeline, tl: &Timeline, frame: usize) {
        self.is_looping_key = None;
        let fps = f64::from(tl.fps.max(1e-3));
        let start_sec = frame as f64 / fps;
        let dur_sec = (1.0 / fps).clamp(0.04, 0.10);
        if let Some(wav) = audio.extract_wav_slice(start_sec, dur_sec, 4.0) {
            self.play_wav_bytes(&wav, false);
        }
    }

    /// Stops any active asynchronous audio playback.
    pub fn stop(&mut self) {
        self.is_looping_key = None;
        #[cfg(target_os = "windows")]
        {
            let _ = winsafe::PlaySound(winsafe::Snd::Stop);
        }
    }

    fn play_wav_file(&self, path: &std::path::Path, loops: bool) {
        #[cfg(target_os = "windows")]
        {
            let path_str = path.to_string_lossy().into_owned();
            let _ = winsafe::PlaySound(winsafe::Snd::FileAsync {
                path: &path_str,
                default: false,
                stop: true,
                sentry: false,
                loops,
            });
        }
        #[cfg(not(target_os = "windows"))]
        let _ = (path, loops);
    }

    fn play_wav_bytes(&mut self, wav: &[u8], loops: bool) {
        #[cfg(target_os = "windows")]
        {
            self.seq = self.seq.saturating_add(1);
            let path = std::env::temp_dir().join(format!("photocraft_audio_{}_{}.wav", std::process::id(), self.seq));
            if std::fs::write(&path, wav).is_ok() {
                self.play_wav_file(&path, loops);
                self.active_paths.push(path);
                while self.active_paths.len() > 2 {
                    let old = self.active_paths.remove(0);
                    let _ = std::fs::remove_file(old);
                }
            }
        }
        #[cfg(not(target_os = "windows"))]
        let _ = (wav, loops);
    }
}

#[derive(Default)]
pub(crate) struct AudioMenuResult {
    pub actions: Vec<(&'static str, Value)>,
    pub stop: bool,
    pub open_import_dialog: bool,
    pub open_add_track_dialog: bool,
    pub set_in_frames: Option<bool>,
    pub set_slip_open: Option<bool>,
    pub set_scrub_enabled: Option<bool>,
}

/// Paints translucent audio waveform bars inside visible strip cell bodies (`0` extra vertical rows).
#[allow(clippy::too_many_arguments)]
pub(crate) fn paint_in_frame_waveform(
    painter: &egui::Painter,
    t: &Tokens,
    strip_rect: Rect,
    top_inset: f32,
    cell_h: f32,
    p: f32,
    first_vis: usize,
    last_vis: usize,
    fps: f32,
    audio: &AudioTimeline,
) {
    if audio.is_empty() {
        return;
    }
    let fps_f = f64::from(fps.max(1e-3));
    let color = t.accent_text.gamma_multiply(0.32);
    let body_h = (cell_h - top_inset - 4.0).max(4.0);
    let baseline_y = strip_rect.top() + cell_h - 3.0;
    let bar_w = (p - 2.0).max(2.0);
    for f in first_vis..=last_vis {
        let t0 = f as f64 / fps_f;
        let t1 = (f + 1) as f64 / fps_f;
        let amp = audio.peak_for_time_range(t0, t1);
        if amp <= 0.01 {
            continue;
        }
        let h = (amp * body_h).clamp(2.0, body_h);
        let x0 = strip_rect.left() + f as f32 * p + 1.0;
        let rect = Rect::from_min_max(pos2(x0, baseline_y - h), pos2(x0 + bar_w, baseline_y));
        painter.rect_filled(rect, egui::CornerRadius::from(1.0), color);
    }
}

/// Paints the pinned audio track header cell (Mute `M`, Solo `S`, and track name) in the left header column.
pub(crate) fn paint_audio_stack_header(
    ui: &mut egui::Ui,
    t: &Tokens,
    row_rect: Rect,
    track: &AudioTrack,
    audio: &AudioTimeline,
    names_collapsed: bool,
    out: &mut AudioMenuResult,
) {
    ui.painter().rect_filled(row_rect.shrink2(vec2(0.0, 0.5)), egui::CornerRadius::ZERO, t.card);
    ui.painter().line_segment([row_rect.left_bottom(), row_rect.right_bottom()], Stroke::new(1.0, t.card_border));

    let audible = audio.track_is_audible(track);
    let icon_rect = Rect::from_min_size(pos2(row_rect.left() + 4.0, row_rect.top() + 6.0), vec2(16.0, row_rect.height() - 12.0));
    crate::icons::paint(ui, icon_rect, "audio-wave", 12.0, if audible { t.accent } else { t.text_dim });

    if names_collapsed {
        let m_resp = ui.interact(icon_rect, ui.make_persistent_id(("tl-aud-mute", track.id.0)), Sense::click());
        let tip = format!("{} — Click to {}", track.name, if track.mute { "Unmute" } else { "Mute" });
        let m_resp = m_resp.on_hover_text(tip);
        m_resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, format!("Mute {}", track.name)));
        if m_resp.clicked() {
            out.stop = true;
            out.actions.push(("animation.audio.setProps", json!({ "trackId": track.id.0, "muted": !track.mute })));
        }
        return;
    }

    let btn_y = row_rect.center().y - 8.0;
    let solo_rect = Rect::from_min_size(pos2(row_rect.right() - 20.0, btn_y), vec2(15.0, 16.0));
    let mute_rect = Rect::from_min_size(pos2(solo_rect.left() - 17.0, btn_y), vec2(15.0, 16.0));

    paint_ms_toggle(ui, t, mute_rect, "M", track.mute, t.warning, ("tl-aud-mute", track.id.0), &format!("Mute {}", track.name), || {
        out.stop = true;
        out.actions.push(("animation.audio.setProps", json!({ "trackId": track.id.0, "muted": !track.mute })));
    });
    paint_ms_toggle(ui, t, solo_rect, "S", track.solo, t.accent, ("tl-aud-solo", track.id.0), &format!("Solo {}", track.name), || {
        out.stop = true;
        out.actions.push(("animation.audio.setProps", json!({ "trackId": track.id.0, "solo": !track.solo })));
    });

    let text_rect = Rect::from_min_max(pos2(icon_rect.right() + 3.0, row_rect.top()), pos2((mute_rect.left() - 3.0).max(icon_rect.right() + 6.0), row_rect.bottom()));
    let clipped = ui.painter().with_clip_rect(text_rect);
    clipped.text(
        pos2(text_rect.left(), row_rect.center().y),
        egui::Align2::LEFT_CENTER,
        &track.name,
        egui::FontId::proportional(10.5),
        if audible { t.text } else { t.text_dim },
    );
}

#[allow(clippy::too_many_arguments)]
fn paint_ms_toggle(
    ui: &mut egui::Ui,
    t: &Tokens,
    rect: Rect,
    letter: &str,
    active: bool,
    active_col: egui::Color32,
    id_salt: (&str, u64),
    label: &str,
    on_click: impl FnOnce(),
) {
    let resp = ui.interact(rect, ui.make_persistent_id(id_salt), Sense::click());
    let fill = if active {
        active_col.gamma_multiply(0.32)
    } else if resp.hovered() {
        t.hover
    } else {
        t.field
    };
    let border = if active { active_col } else { t.field_border };
    ui.painter().rect_filled(rect, egui::CornerRadius::from(2.0), fill);
    ui.painter().rect_stroke(rect, egui::CornerRadius::from(2.0), Stroke::new(1.0, border), StrokeKind::Inside);
    ui.painter().text(
        rect.center(),
        egui::Align2::CENTER_CENTER,
        letter,
        egui::FontId::monospace(9.0),
        if active { t.primary_text } else { t.text_dim },
    );
    let label_owned = label.to_string();
    let resp = resp.on_hover_text(label);
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, label_owned.as_str()));
    if resp.clicked() {
        on_click();
    }
}

/// Renders a frame-aligned bipolar waveform track for one [`AudioTrack`] with seconds-only
/// clip positioning and horizontal drag-to-slip (`startSec`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn paint_audio_track_row(
    ui: &mut egui::Ui,
    t: &Tokens,
    tl: &Timeline,
    audio: &AudioTimeline,
    track: &AudioTrack,
    track_rect: Rect,
    content_x0: f32,
    p: f32,
    len: usize,
    cur: usize,
    id_salt: &str,
    slip_drag: &mut Option<(AudioTrackId, f32, f64)>,
    show_inline_badge: bool,
    out: &mut AudioMenuResult,
) {
    let resp = ui.interact(track_rect, ui.make_persistent_id(("tl-aud-track", id_salt, track.id.0)), Sense::click_and_drag());
    let drag_delta_sec = match *slip_drag {
        Some((tid, _, d)) if tid == track.id => d,
        _ => 0.0,
    };
    let first_start = track.clips.first().map_or(0.0, |c| c.timeline_start_sec) + drag_delta_sec;
    let tip = format!("{} (start {:.2}s) — Drag horizontally to shift in seconds", track.name, first_start);
    let resp = resp.on_hover_text(tip);
    let access_name = if id_salt == "single" {
        tl!("Audio slip ribbon").to_string()
    } else {
        format!("Audio track {}", track.name)
    };
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Slider, true, access_name.as_str()));

    let clipped = ui.painter().with_clip_rect(track_rect);
    clipped.rect_filled(track_rect, egui::CornerRadius::ZERO, t.chrome);
    clipped.line_segment([track_rect.left_bottom(), track_rect.right_bottom()], Stroke::new(1.0, t.card_border));

    let first = (((track_rect.left() - content_x0) / p).floor().max(0.0) as usize).min(len.saturating_sub(1));
    let last = (((track_rect.right() - content_x0) / p).ceil().max(0.0) as usize).min(len.saturating_sub(1));
    let grid_col = t.card_border.gamma_multiply(0.45);
    for f in first..=last {
        let x = content_x0 + f as f32 * p;
        clipped.line_segment([pos2(x, track_rect.top()), pos2(x, track_rect.bottom())], Stroke::new(1.0, grid_col));
    }
    if (first..=last).contains(&cur) {
        let cur_rect = Rect::from_min_size(pos2(content_x0 + cur as f32 * p, track_rect.top()), vec2(p, track_rect.height())).shrink2(vec2(0.5, 1.0));
        clipped.rect_filled(cur_rect, egui::CornerRadius::from(2.0), t.accent_soft);
    }

    let fps_f = f64::from(tl.fps.max(1e-3));
    let audible = audio.track_is_audible(track);
    let track_col = egui::Color32::from_rgba_unmultiplied(track.color[0], track.color[1], track.color[2], 230);
    let wave_col = if audible { track_col } else { t.text_dim };
    let clip_bg = if audible { track_col.gamma_multiply(0.14) } else { t.card.gamma_multiply(0.4) };

    for clip in &track.clips {
        let Some(asset) = audio.assets.get(&clip.asset_id) else {
            continue;
        };
        let c_start = clip.timeline_start_sec + drag_delta_sec;
        let c_end = c_start + clip.duration_sec.max(0.0);
        let x0 = content_x0 + (c_start * fps_f * f64::from(p)) as f32;
        let x1 = content_x0 + (c_end * fps_f * f64::from(p)) as f32;
        if x1 < track_rect.left() || x0 > track_rect.right() {
            continue;
        }
        let vis_x0 = x0.max(track_rect.left());
        let vis_x1 = x1.min(track_rect.right());
        let clip_rect = Rect::from_min_max(pos2(vis_x0, track_rect.top() + 1.5), pos2(vis_x1.max(vis_x0 + 2.0), track_rect.bottom() - 1.5));
        clipped.rect_filled(clip_rect, egui::CornerRadius::from(3.0), clip_bg);
        clipped.rect_stroke(clip_rect, egui::CornerRadius::from(3.0), Stroke::new(1.0, wave_col.gamma_multiply(0.55)), StrokeKind::Inside);

        paint_bipolar_clip_waveform(&clipped, track_rect, clip_rect, content_x0, p, fps_f, c_start, clip, asset, track.volume, wave_col);
    }

    for marker in &audio.markers {
        if (first..=last).contains(&marker.frame) {
            let mx = content_x0 + (marker.frame as f32 + 0.5) * p;
            let mc = egui::Color32::from_rgba_unmultiplied(marker.color[0], marker.color[1], marker.color[2], 220);
            clipped.line_segment([pos2(mx, track_rect.top()), pos2(mx, track_rect.bottom())], Stroke::new(1.5, mc));
        }
    }

    if show_inline_badge && track_rect.width() >= 110.0 {
        let label = format!("{} ({:+.2}s)", track.name, first_start);
        let bw = (label.len() as f32 * 5.6 + 8.0).min(150.0);
        let badge = Rect::from_min_size(pos2(track_rect.left() + 4.0, track_rect.top() + 2.0), vec2(bw, 13.0));
        clipped.rect_filled(badge, egui::CornerRadius::from(2.0), egui::Color32::from_black_alpha(155));
        clipped.text(badge.center(), egui::Align2::CENTER_CENTER, label, egui::FontId::monospace(9.0), t.text);
    }

    handle_audio_track_interaction(ui, t, &resp, track, fps_f, p, slip_drag, out);
}

#[allow(clippy::too_many_arguments)]
fn paint_bipolar_clip_waveform(
    clipped: &egui::Painter,
    track_rect: Rect,
    clip_rect: Rect,
    content_x0: f32,
    p: f32,
    fps_f: f64,
    clip_start_sec: f64,
    clip: &photocraft_doc::AudioClip,
    asset: &photocraft_doc::AudioAsset,
    track_volume: f32,
    wave_col: egui::Color32,
) {
    let mid_y = track_rect.center().y;
    let max_half = ((track_rect.height() - 6.0) * 0.5).max(2.0);
    let step_px = 2.0f32;
    let bar_w = 1.5f32;
    let rate = f64::from(clip.playback_rate.clamp(0.25, 4.0));
    let scale = (track_volume.clamp(0.0, 2.0) * clip.gain.clamp(0.0, 2.0)).min(2.0);
    let col = wave_col.gamma_multiply(0.9);
    let mut x = (clip_rect.left() / step_px).floor() * step_px;
    while x < clip_rect.right() {
        let t0 = ((x - content_x0) as f64 / f64::from(p)) / fps_f;
        let t1 = ((x + step_px - content_x0) as f64 / f64::from(p)) / fps_f;
        let s0 = clip.source_offset_sec + (t0 - clip_start_sec) * rate;
        let s1 = clip.source_offset_sec + (t1 - clip_start_sec) * rate;
        let (lo, hi) = asset.min_max_for_time_range(s0, s1);
        let y_top = (mid_y - (hi * scale).clamp(-1.0, 1.0) * max_half).min(mid_y - 0.6);
        let y_bot = (mid_y - (lo * scale).clamp(-1.0, 1.0) * max_half).max(mid_y + 0.6);
        clipped.rect_filled(Rect::from_min_max(pos2(x, y_top), pos2(x + bar_w, y_bot)), egui::CornerRadius::ZERO, col);
        x += step_px;
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_audio_track_interaction(
    ui: &egui::Ui,
    t: &Tokens,
    resp: &egui::Response,
    track: &AudioTrack,
    fps_f: f64,
    p: f32,
    slip_drag: &mut Option<(AudioTrackId, f32, f64)>,
    out: &mut AudioMenuResult,
) {
    let dragging_this = matches!(*slip_drag, Some((tid, _, _)) if tid == track.id);
    if (resp.hovered() || dragging_this) && !track.locked {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
    }
    if !track.locked {
        if resp.drag_started()
            && let Some(pos) = ui.input(|i| i.pointer.press_origin().or_else(|| i.pointer.interact_pos()))
        {
            *slip_drag = Some((track.id, pos.x, 0.0));
        }
        if resp.dragged()
            && let Some((tid, start_x, delta_sec)) = slip_drag.as_mut()
            && *tid == track.id
            && let Some(pos) = ui.input(|i| i.pointer.interact_pos().or_else(|| i.pointer.latest_pos()))
        {
            *delta_sec = ((pos.x - *start_x) as f64 / f64::from(p)) / fps_f;
        }
        if resp.drag_stopped()
            && matches!(*slip_drag, Some((tid, _, _)) if tid == track.id)
            && let Some((_, _, delta_sec)) = slip_drag.take()
            && delta_sec.abs() > 1e-4
            && let Some(clip) = track.clips.first()
        {
            let next_start = (clip.timeline_start_sec + delta_sec).clamp(-36_000.0, 36_000.0);
            out.stop = true;
            out.actions.push(("animation.audio.setProps", json!({ "trackId": track.id.0, "clipId": clip.id.0, "startSec": next_start })));
        }
    }

    resp.context_menu(|ui| {
        ui.label(RichText::new(&track.name).strong().color(t.text));
        ui.separator();
        if ui.button(if track.mute { "Unmute Track" } else { "Mute Track" }).clicked() {
            out.stop = true;
            out.actions.push(("animation.audio.setProps", json!({ "trackId": track.id.0, "muted": !track.mute })));
            ui.close();
        }
        if ui.button(if track.solo { "Unsolo Track" } else { "Solo Track" }).clicked() {
            out.stop = true;
            out.actions.push(("animation.audio.setProps", json!({ "trackId": track.id.0, "solo": !track.solo })));
            ui.close();
        }
        if let Some(clip) = track.clips.first()
            && clip.timeline_start_sec.abs() > 1e-4
            && ui.button("Reset Clip Start to 0.00s").clicked()
        {
            out.stop = true;
            out.actions.push(("animation.audio.setProps", json!({ "trackId": track.id.0, "clipId": clip.id.0, "startSec": 0.0 })));
            ui.close();
        }
        ui.separator();
        if ui.button("Remove Track").clicked() {
            out.stop = true;
            out.actions.push(("animation.audio.remove", json!({ "trackId": track.id.0 })));
            ui.close();
        }
    });
}

/// Renders the optional Audio Slip Ribbon(s) in SingleRow mode aligned to `scroll_x`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn audio_slip_ribbon(
    ui: &mut egui::Ui,
    t: &Tokens,
    tl: &Timeline,
    audio: &AudioTimeline,
    p: f32,
    len: usize,
    scroll_x: f32,
    slip_drag: &mut Option<(AudioTrackId, f32, f64)>,
    out: &mut AudioMenuResult,
) {
    let width = ui.available_width().max(60.0);
    let cur = tl.current.min(len.saturating_sub(1));
    for track in &audio.tracks {
        if !track.visible {
            continue;
        }
        let (track_rect, _) = ui.allocate_exact_size(vec2(width, AUDIO_ROW_H), Sense::hover());
        let content_x0 = track_rect.left() - scroll_x;
        paint_audio_track_row(ui, t, tl, audio, track, track_rect, content_x0, p, len, cur, "single", slip_drag, true, out);
    }
}

#[allow(clippy::too_many_arguments)]
fn audio_loaded_dropdown_menu(
    ui: &mut egui::Ui,
    t: &Tokens,
    a: &AudioTimeline,
    primary: &AudioTrack,
    in_frames: bool,
    slip_open: bool,
    scrub_enabled: bool,
    out: &mut AudioMenuResult,
) {
    let sr = a.output_sample_rate();
    ui.label(RichText::new(format!("{} ({:.2}s, {} Hz)", primary.name, a.total_duration_seconds(), sr)).strong().color(t.text));
    ui.separator();
    let mut muted = primary.mute;
    if ui.checkbox(&mut muted, tl!("Mute Audio")).changed() {
        out.stop = true;
        out.actions.push(("animation.audio.setProps", json!({ "trackId": primary.id.0, "muted": muted })));
    }
    let mut vol = (primary.volume * 100.0).round() as i32;
    ui.horizontal(|ui| {
        ui.label(RichText::new(tl!("Volume")).color(t.text_dim));
        if ui.add(egui::Slider::new(&mut vol, 0..=200).suffix("%")).drag_stopped() {
            out.actions.push(("animation.audio.setProps", json!({ "trackId": primary.id.0, "volume": vol.clamp(0, 200) as f32 / 100.0 })));
        }
    });
    ui.separator();
    let mut wf = in_frames;
    if ui.checkbox(&mut wf, tl!("Waveform Inside Frame Cells")).changed() {
        out.set_in_frames = Some(wf);
    }
    let mut slip = slip_open;
    if ui.checkbox(&mut slip, tl!("Show Audio Slip Ribbon")).changed() {
        out.set_slip_open = Some(slip);
    }
    let mut scrub = scrub_enabled;
    if ui.checkbox(&mut scrub, tl!("Scrub Audio While Dragging")).changed() {
        out.set_scrub_enabled = Some(scrub);
    }
    if let Some(clip) = primary.clips.first()
        && clip.timeline_start_sec.abs() > 1e-4
        && ui.button(tl!("Reset Audio Start to 0s")).clicked()
    {
        out.stop = true;
        out.actions.push(("animation.audio.setProps", json!({ "trackId": primary.id.0, "clipId": clip.id.0, "startSec": 0.0 })));
        ui.close();
    }
    ui.separator();
    if ui.button(tl!("Add Audio Track...")).clicked() {
        out.stop = true;
        out.open_add_track_dialog = true;
        ui.close();
    }
    if ui.button(tl!("Replace Audio...")).clicked() {
        out.stop = true;
        out.open_import_dialog = true;
        ui.close();
    }
    if ui.button(tl!("Remove Audio")).clicked() {
        out.stop = true;
        out.actions.push(("animation.audio.remove", json!({})));
        ui.close();
    }
}

/// Compact Timeline audio icon dropdown (`"audio-wave"` + `"chevron-down"`): shows import when empty
/// and multi-track/volume/mute/solo/slip/scrub controls when audio is attached.
#[allow(clippy::too_many_arguments)]
pub(crate) fn audio_toolbar_dropdown(
    ui: &mut egui::Ui,
    t: &Tokens,
    audio: Option<&AudioTimeline>,
    _tl: &Timeline,
    in_frames: bool,
    slip_open: bool,
    scrub_enabled: bool,
    out: &mut AudioMenuResult,
) {
    let tip = match audio.filter(|a| !a.is_empty()) {
        Some(a) => {
            let sr = a.output_sample_rate();
            let start_s = a.primary_clip().map_or(0.0, |c| c.timeline_start_sec);
            format!("Audio: {} track(s) ({:.2}s @ {} Hz, start {:+.2}s)", a.tracks.len(), a.total_duration_seconds(), sr, start_s)
        }
        None => tl!("Audio Track: Import WAV/MP3/FLAC/OGG/M4A for timing & scrubbing").to_string(),
    };
    let resp = crate::timeline_ui::compact_dropdown_button(ui, t, "audio-wave", &tip, tl!("Timeline audio"));
    egui::Popup::menu(&resp).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside).show(|ui| {
        ui.set_min_width(245.0);
        if let Some(a) = audio.filter(|a| !a.is_empty())
            && let Some(primary) = a.primary_track()
        {
            audio_loaded_dropdown_menu(ui, t, a, primary, in_frames, slip_open, scrub_enabled, out);
        } else {
            ui.weak(tl!("No audio loaded (0 timeline rows used)."));
            ui.separator();
            if ui.button(tl!("Import Audio (WAV/MP3/FLAC/OGG/M4A)...")).clicked() {
                out.stop = true;
                out.open_import_dialog = true;
                ui.close();
            }
        }
    });
}
