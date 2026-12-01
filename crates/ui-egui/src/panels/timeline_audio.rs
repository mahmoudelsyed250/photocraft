//! On-demand interactive audio engine (`AudioPlayer`) and compact Timeline audio UI helpers:
//! - In-Frame Waveform Overlay (renders peaks directly inside `exposure_strip` cells with 0 extra height)
//! - Collapsible Audio Slip Ribbon (shown only while opened by the user for mouse-drag `audio_offset` slipping)
//! - Click-free fade-enveloped WAV playback and scrubbing via `winsafe::PlaySound` on Windows desktop.

use std::path::PathBuf;

use egui::{Rect, RichText, Sense, Stroke, pos2, vec2};
use photocraft_doc::{AudioTrack, Timeline};
use serde_json::{Value, json};

use crate::theme::Tokens;

/// Height of the compact frame-aligned Audio Waveform Track row.
pub(crate) const AUDIO_ROW_H: f32 = 28.0;

type AudioCacheKey = (u64, u32, i32, usize, usize);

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
    /// Plays `audio` aligned to `from_frame..end_frame` once (or delegates to hardware loop when starting at `from_frame`).
    pub fn play_from(&mut self, audio: &AudioTrack, tl: &Timeline, from_frame: usize, end_frame: usize) {
        self.is_looping_key = None;
        let fps = f64::from(tl.fps.max(1.0));
        let start_sec = (from_frame as f64 - f64::from(tl.audio_offset)) / fps;
        let frames = end_frame.saturating_sub(from_frame).max(1);
        let dur_sec = frames as f64 / fps;
        if let Some(wav) = audio.extract_wav_slice(start_sec, dur_sec, 4.0) {
            self.play_wav_bytes(&wav, false);
        } else {
            self.stop();
        }
    }

    /// Plays and loops `audio` continuously across `start_frame..end_frame` using a cached WAV slice
    /// so repeated timeline loops do zero disk writes or UI thread resampling and never clip loop starts.
    pub fn play_loop(&mut self, audio: &AudioTrack, tl: &Timeline, start_frame: usize, end_frame: usize) {
        let key: AudioCacheKey = (audio.identity_hash(), tl.fps.to_bits(), tl.audio_offset, start_frame, end_frame);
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
        let fps = f64::from(tl.fps.max(1.0));
        let start_sec = (start_frame as f64 - f64::from(tl.audio_offset)) / fps;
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
    pub fn play_scrub_frame(&mut self, audio: &AudioTrack, tl: &Timeline, frame: usize) {
        self.is_looping_key = None;
        let fps = f64::from(tl.fps.max(1.0));
        let start_sec = (frame as f64 - f64::from(tl.audio_offset)) / fps;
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
    offset_frames: i32,
    audio: &AudioTrack,
) {
    if audio.muted {
        return;
    }
    let fps_f = f64::from(fps.max(1.0));
    let color = t.accent_text.gamma_multiply(0.32);
    let body_h = (cell_h - top_inset - 4.0).max(4.0);
    let baseline_y = strip_rect.top() + cell_h - 3.0;
    let bar_w = (p - 2.0).max(2.0);
    for f in first_vis..=last_vis {
        let t0 = (f as f64 - f64::from(offset_frames)) / fps_f;
        let t1 = ((f + 1) as f64 - f64::from(offset_frames)) / fps_f;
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

/// Paints the pinned `"AUD"` label + mute cell in the Multi-Track Stack left header column.
pub(crate) fn paint_audio_stack_header(
    ui: &mut egui::Ui,
    t: &Tokens,
    row_rect: Rect,
    audio: &AudioTrack,
    tl: &Timeline,
    names_collapsed: bool,
    out: &mut AudioMenuResult,
) {
    ui.painter().rect_filled(row_rect.shrink2(vec2(0.0, 0.5)), egui::CornerRadius::ZERO, t.card);
    ui.painter().line_segment([row_rect.left_bottom(), row_rect.right_bottom()], Stroke::new(1.0, t.card_border));
    let dot_rect = Rect::from_min_size(pos2(row_rect.left() + 6.0, row_rect.top() + 5.0), vec2(16.0, AUDIO_ROW_H - 10.0));
    let dot_resp = ui.interact(dot_rect, ui.make_persistent_id("tl-aud-mute"), Sense::click());
    crate::icons::paint(ui, dot_rect, "audio-wave", 12.0, if audio.muted { t.text_dim } else { t.accent });
    let tip = format!("{} ({:.1}s, offset {}f) — Click to {}", audio.name, audio.duration_seconds(), tl.audio_offset, if audio.muted { "Unmute" } else { "Mute" });
    let dot_resp = dot_resp.on_hover_text(tip);
    dot_resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, tl!("Toggle Audio Mute")));
    if dot_resp.clicked() {
        out.stop = true;
        out.actions.push(("animation.audio.setProps", json!({ "muted": !audio.muted })));
    }
    if !names_collapsed {
        let off_txt = if tl.audio_offset == 0 {
            "AUD".to_string()
        } else {
            format!("AUD {:+}f", tl.audio_offset)
        };
        ui.painter().text(
            pos2(dot_rect.right() + 4.0, row_rect.center().y),
            egui::Align2::LEFT_CENTER,
            off_txt,
            egui::FontId::monospace(10.0),
            if audio.muted { t.text_dim } else { t.accent_text },
        );
    }
}

/// Renders a high-resolution, frame-aligned waveform track aligned directly with `content_x0 + frame * p`,
/// supporting smooth horizontal drag to slip `Timeline.audio_offset`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn paint_audio_track_row(
    ui: &mut egui::Ui,
    t: &Tokens,
    tl: &Timeline,
    audio: &AudioTrack,
    track_rect: Rect,
    content_x0: f32,
    p: f32,
    len: usize,
    cur: usize,
    id_salt: &str,
    slip_drag: &mut Option<(f32, i32)>,
    show_inline_badge: bool,
    out: &mut AudioMenuResult,
) {
    let resp = ui.interact(track_rect, ui.make_persistent_id(("tl-aud-track", id_salt)), Sense::click_and_drag());
    let drag_delta_frames = slip_drag.map_or(0, |(_, d)| d);
    let effective_offset = tl.audio_offset.saturating_add(drag_delta_frames);
    let tip = format!("Audio: {} ({:.2}s, offset {}f) — Drag to slip sync", audio.name, audio.duration_seconds(), effective_offset);
    let resp = resp.on_hover_text(tip);
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Slider, true, tl!("Audio slip ribbon")));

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

    let fps_f = f64::from(tl.fps.max(1.0));
    let bar_col = if audio.muted { t.text_dim } else { t.accent };
    let mid_y = track_rect.center().y;
    let max_half = ((track_rect.height() - 6.0) * 0.5).max(2.0);
    let aud_dur = audio.duration_seconds();
    let step_px = 2.5f32;
    let bar_w = 1.8f32;
    let min_vis_x = track_rect.left().max(content_x0 + (f64::from(effective_offset) * p as f64) as f32 - step_px);
    let max_vis_x = track_rect.right().min(content_x0 + ((aud_dur * fps_f + f64::from(effective_offset)) * p as f64) as f32 + step_px);
    let mut x = (min_vis_x / step_px).floor() * step_px;
    while x < max_vis_x {
        let f0 = ((x - content_x0) / p) as f64;
        let f1 = ((x + step_px - content_x0) / p) as f64;
        let t0 = (f0 - f64::from(effective_offset)) / fps_f;
        let t1 = (f1 - f64::from(effective_offset)) / fps_f;
        if t1 > 0.0 && t0 < aud_dur {
            let amp = audio.peak_for_time_range(t0, t1);
            let half = (amp * max_half).max(0.75);
            let bar = Rect::from_min_max(pos2(x, mid_y - half), pos2(x + bar_w, mid_y + half));
            clipped.rect_filled(bar, egui::CornerRadius::from(0.5), bar_col.gamma_multiply(0.88));
        }
        x += step_px;
    }

    if show_inline_badge && track_rect.width() >= 110.0 {
        let label = if effective_offset == 0 {
            "Audio".to_string()
        } else {
            format!("Audio {:+}f", effective_offset)
        };
        let badge = Rect::from_min_size(pos2(track_rect.left() + 4.0, track_rect.top() + 2.0), vec2((label.len() as f32 * 5.8 + 8.0).min(110.0), 13.0));
        clipped.rect_filled(badge, egui::CornerRadius::from(2.0), egui::Color32::from_black_alpha(155));
        clipped.text(badge.center(), egui::Align2::CENTER_CENTER, label, egui::FontId::monospace(9.0), t.text);
    }

    if resp.hovered() || slip_drag.is_some() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
    }
    if resp.drag_started()
        && let Some(pos) = ui.input(|i| i.pointer.press_origin().or_else(|| i.pointer.interact_pos()))
    {
        *slip_drag = Some((pos.x, 0));
    }
    if resp.dragged()
        && let Some((start_x, delta)) = slip_drag.as_mut()
        && let Some(pos) = ui.input(|i| i.pointer.interact_pos().or_else(|| i.pointer.latest_pos()))
    {
        *delta = ((pos.x - *start_x) / p).round() as i32;
    }
    if resp.drag_stopped()
        && let Some((_, delta)) = slip_drag.take()
        && delta != 0
    {
        let next_off = tl.audio_offset.saturating_add(delta).clamp(-100_000, 100_000);
        out.stop = true;
        out.actions.push(("animation.audio.setProps", json!({ "offset": next_off })));
    }
}

/// Renders the optional Audio Slip Ribbon in SingleRow mode with exact `content_x0` alignment to the frame strip above it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn audio_slip_ribbon(
    ui: &mut egui::Ui,
    t: &Tokens,
    tl: &Timeline,
    audio: &AudioTrack,
    p: f32,
    len: usize,
    scroll_x: f32,
    slip_drag: &mut Option<(f32, i32)>,
    out: &mut AudioMenuResult,
) {
    let width = ui.available_width().max(60.0);
    let (track_rect, _) = ui.allocate_exact_size(vec2(width, AUDIO_ROW_H), Sense::hover());
    let content_x0 = track_rect.left() - scroll_x;
    let cur = tl.current.min(len.saturating_sub(1));
    paint_audio_track_row(ui, t, tl, audio, track_rect, content_x0, p, len, cur, "single", slip_drag, true, out);
}

/// Compact Timeline audio icon dropdown (`"audio-wave"` + `"chevron-down"`): shows import when empty
/// and on-demand waveform/slip/volume/mute/scrub controls when audio is attached.
#[allow(clippy::too_many_arguments)]
pub(crate) fn audio_toolbar_dropdown(
    ui: &mut egui::Ui,
    t: &Tokens,
    audio: Option<&AudioTrack>,
    tl: &Timeline,
    in_frames: bool,
    slip_open: bool,
    scrub_enabled: bool,
    out: &mut AudioMenuResult,
) {
    let tip = match audio {
        Some(a) => format!("Audio: {} ({:.1}s, offset {}f)", a.name, a.duration_seconds(), tl.audio_offset),
        None => tl!("Audio Track: Import WAV for timing & audio scrubbing").to_string(),
    };
    let resp = crate::timeline_ui::compact_dropdown_button(ui, t, "audio-wave", &tip, tl!("Timeline audio"));
    egui::Popup::menu(&resp).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside).show(|ui| {
        ui.set_min_width(230.0);
        if let Some(a) = audio {
            ui.label(RichText::new(format!("{} ({:.2}s)", a.name, a.duration_seconds())).strong().color(t.text));
            ui.separator();
            let mut muted = a.muted;
            if ui.checkbox(&mut muted, tl!("Mute Audio")).changed() {
                out.stop = true;
                out.actions.push(("animation.audio.setProps", json!({ "muted": muted })));
            }
            let mut vol = (a.volume * 100.0).round() as i32;
            ui.horizontal(|ui| {
                ui.label(RichText::new(tl!("Volume")).color(t.text_dim));
                if ui.add(egui::Slider::new(&mut vol, 0..=200).suffix("%")).drag_stopped() {
                    out.actions.push(("animation.audio.setProps", json!({ "volume": vol.clamp(0, 200) as f32 / 100.0 })));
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
            if tl.audio_offset != 0 && ui.button(tl!("Reset Audio Offset to 0")).clicked() {
                out.stop = true;
                out.actions.push(("animation.audio.setProps", json!({ "offset": 0 })));
                ui.close();
            }
            ui.separator();
            if ui.button(tl!("Replace Audio (WAV)...")).clicked() {
                out.stop = true;
                out.open_import_dialog = true;
                ui.close();
            }
            if ui.button(tl!("Remove Audio")).clicked() {
                out.stop = true;
                out.actions.push(("animation.audio.remove", json!({})));
                ui.close();
            }
        } else {
            ui.weak(tl!("No audio loaded (0 timeline rows used)."));
            ui.separator();
            if ui.button(tl!("Import Audio (WAV)...")).clicked() {
                out.stop = true;
                out.open_import_dialog = true;
                ui.close();
            }
        }
    });
}
