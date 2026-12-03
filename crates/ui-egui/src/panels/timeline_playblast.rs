//! Production Playblast export dialog, live progress & Cancel control, and clean
//! `PNG Sequence + WAV` fallback notice when `ffmpeg` is not installed.

use egui::{Color32, RichText, Sense, vec2};
use photocraft_engine::jobs::{JobId, JobInfo};
use photocraft_engine::playblast_cmds::{
    PlayblastQuality, build_ffmpeg_fallback_command, playblast_output_dimensions, rational_fps, resolve_ffmpeg_path,
};
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::file_dialog::{FileDialogAnswer, FileDialogRequest};
use crate::theme::Tokens;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PlayblastFormatChoice {
    #[default]
    Mp4,
    Mov,
    Gif,
    PngSequence,
}

impl PlayblastFormatChoice {
    const ALL: [Self; 4] = [Self::Mp4, Self::Mov, Self::Gif, Self::PngSequence];

    fn label(self) -> &'static str {
        match self {
            Self::Mp4 => "MP4 (H.264 + Audio)",
            Self::Mov => "MOV (H.264 + Audio)",
            Self::Gif => "Animated GIF",
            Self::PngSequence => "PNG Sequence (+ WAV)",
        }
    }

    fn api_format(self) -> &'static str {
        match self {
            Self::Mp4 => "mp4",
            Self::Mov => "mov",
            Self::Gif => "gif",
            Self::PngSequence => "png",
        }
    }

    fn is_video(self) -> bool {
        matches!(self, Self::Mp4 | Self::Mov)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PlayblastQualityChoice {
    #[default]
    Draft720p,
    Full,
    Half50,
    Quarter25,
}

impl PlayblastQualityChoice {
    const ALL: [Self; 4] = [Self::Draft720p, Self::Full, Self::Half50, Self::Quarter25];

    fn label(self) -> &'static str {
        match self {
            Self::Draft720p => "Draft 720p (Bilinear)",
            Self::Full => "Full Resolution (Bicubic)",
            Self::Half50 => "Half (50%)",
            Self::Quarter25 => "Quarter (25%)",
        }
    }

    fn to_engine_quality(self) -> PlayblastQuality {
        match self {
            Self::Draft720p => PlayblastQuality::Draft720p,
            Self::Full => PlayblastQuality::Full,
            Self::Half50 => PlayblastQuality::Scale(0.5),
            Self::Quarter25 => PlayblastQuality::Scale(0.25),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PlayblastRangeChoice {
    #[default]
    WorkArea,
    FullScene,
}

impl PlayblastRangeChoice {
    const ALL: [Self; 2] = [Self::WorkArea, Self::FullScene];

    fn label(self) -> &'static str {
        match self {
            Self::WorkArea => "Work Area",
            Self::FullScene => "Full Scene",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlayblastDialogState {
    pub open: bool,
    pub format: PlayblastFormatChoice,
    pub quality: PlayblastQualityChoice,
    pub range: PlayblastRangeChoice,
    pub use_camera: bool,
    pub include_audio: bool,
    pub transparent_bg: bool,
    pub ffmpeg_input: String,
    pub cached_ffmpeg: Option<Option<String>>,
}

impl Default for PlayblastDialogState {
    fn default() -> Self {
        Self {
            open: false,
            format: PlayblastFormatChoice::Mp4,
            quality: PlayblastQualityChoice::Draft720p,
            range: PlayblastRangeChoice::WorkArea,
            use_camera: true,
            include_audio: true,
            transparent_bg: false,
            ffmpeg_input: String::new(),
            cached_ffmpeg: None,
        }
    }
}

impl PlayblastDialogState {
    pub fn open_and_sync(&mut self, configured_ffmpeg: &str) {
        self.open = true;
        self.ffmpeg_input = configured_ffmpeg.to_string();
        self.refresh_ffmpeg_cache(configured_ffmpeg);
    }

    pub fn refresh_ffmpeg_cache(&mut self, configured_ffmpeg: &str) {
        let resolved = resolve_ffmpeg_path(configured_ffmpeg).map(|p| p.to_string_lossy().into_owned());
        self.cached_ffmpeg = Some(resolved);
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlayblastFallbackNotice {
    pub dir: String,
    pub audio_path: Option<String>,
    pub ffmpeg_command: String,
    pub frames: u64,
    pub copied: bool,
}

struct ExportPreviewInfo {
    doc_id: Option<photocraft_doc::DocId>,
    stem: String,
    has_doc: bool,
    has_audio: bool,
    from: usize,
    to: usize,
    out_w: u32,
    out_h: u32,
    fps_num: u32,
    fps_den: u32,
    running_job: Option<JobInfo>,
    configured_ffmpeg: String,
}

#[derive(Default)]
struct DialogActions {
    close: bool,
    start_export: bool,
    apply_ffmpeg: Option<String>,
    browse_ffmpeg: bool,
    cancel_job: Option<JobId>,
}

fn gather_preview_info(app: &PhotocraftApp, dlg: &PlayblastDialogState) -> ExportPreviewInfo {
    let running_job = app.session.jobs().into_iter().find(|j| j.command == "file.export.playblast");
    let configured_ffmpeg = app.session.prefs().export.ffmpeg_path.clone();
    let Some(st) = app.session.active() else {
        return ExportPreviewInfo {
            doc_id: None,
            stem: "playblast".into(),
            has_doc: false,
            has_audio: false,
            from: 0,
            to: 0,
            out_w: 0,
            out_h: 0,
            fps_num: 24,
            fps_den: 1,
            running_job,
            configured_ffmpeg,
        };
    };
    let doc = &st.doc;
    let stem = std::path::Path::new(&doc.name)
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("playblast")
        .to_string();
    let duration = doc.timeline.as_ref().map_or(1, |t| t.duration).max(1);
    let max_idx = duration - 1;
    let (from, to) = match dlg.range {
        PlayblastRangeChoice::WorkArea => {
            let ws = doc.timeline.as_ref().map_or(0, |t| t.work_start.min(max_idx));
            let we = doc.timeline.as_ref().map_or(max_idx, |t| t.work_end.saturating_sub(1).clamp(ws, max_idx));
            (ws, we)
        }
        PlayblastRangeChoice::FullScene => (0, max_idx),
    };
    let (out_w, out_h) = playblast_output_dimensions(doc, from, dlg.use_camera, dlg.quality.to_engine_quality(), dlg.format.is_video());
    let fps = doc.timeline.as_ref().map(|t| t.fps).filter(|f| f.is_finite() && *f > 0.0).unwrap_or(24.0);
    let (fps_num, fps_den) = rational_fps(fps);
    let has_audio = doc.audio.as_ref().is_some_and(|a| !a.is_empty());
    ExportPreviewInfo {
        doc_id: Some(doc.id),
        stem,
        has_doc: true,
        has_audio,
        from,
        to,
        out_w,
        out_h,
        fps_num,
        fps_den,
        running_job,
        configured_ffmpeg,
    }
}

fn draw_dropdown_row(ui: &mut egui::Ui, t: &Tokens, dlg: &mut PlayblastDialogState, info: &ExportPreviewInfo) {
    egui::Grid::new(egui::Id::unique("playblast-settings-grid"))
        .num_columns(2)
        .spacing([10.0, 6.0])
        .show(ui, |ui| {
            ui.label(RichText::new(tl!("Format")).color(t.text_dim));
            craft_ui::ComboBox::from_id_salt(egui::Id::unique("playblast-format"))
                .selected_text(tl!(dlg.format.label()))
                .width(240.0)
                .show_ui(ui, |ui| {
                    for fmt in PlayblastFormatChoice::ALL {
                        ui.selectable_value(&mut dlg.format, fmt, tl!(fmt.label()));
                    }
                });
            ui.end_row();

            ui.label(RichText::new(tl!("Quality")).color(t.text_dim));
            craft_ui::ComboBox::from_id_salt(egui::Id::unique("playblast-quality"))
                .selected_text(tl!(dlg.quality.label()))
                .width(240.0)
                .show_ui(ui, |ui| {
                    for q in PlayblastQualityChoice::ALL {
                        ui.selectable_value(&mut dlg.quality, q, tl!(q.label()));
                    }
                });
            ui.end_row();

            ui.label(RichText::new(tl!("Range")).color(t.text_dim));
            craft_ui::ComboBox::from_id_salt(egui::Id::unique("playblast-range"))
                .selected_text(tl!(dlg.range.label()))
                .width(240.0)
                .show_ui(ui, |ui| {
                    for r in PlayblastRangeChoice::ALL {
                        ui.selectable_value(&mut dlg.range, r, tl!(r.label()));
                    }
                });
            ui.end_row();
        });

    let frames = info.to.saturating_sub(info.from) + 1;
    let fps_str = if info.fps_den == 1 {
        format!("{} fps", info.fps_num)
    } else {
        format!("{:.3} fps ({}/{})", f64::from(info.fps_num) / f64::from(info.fps_den), info.fps_num, info.fps_den)
    };
    ui.add_space(4.0);
    ui.label(
        RichText::new(format!("Frames {}..={} ({frames} frames) | {} x {} px | {fps_str}", info.from, info.to, info.out_w, info.out_h))
            .size(11.5)
            .color(t.text_faint),
    );
}

fn draw_options_section(ui: &mut egui::Ui, t: &Tokens, dlg: &mut PlayblastDialogState, info: &ExportPreviewInfo) {
    ui.checkbox(&mut dlg.use_camera, tl!("Use 2D Camera (Cuts, Shake, Motion Blur)"));
    ui.horizontal(|ui| {
        ui.checkbox(&mut dlg.include_audio, tl!("Include Audio"));
        if !info.has_audio {
            ui.label(RichText::new(tl!("(no audio tracks)")).size(11.0).color(t.text_faint));
        }
    });
    let allow_alpha = !dlg.format.is_video();
    ui.add_enabled(allow_alpha, egui::Checkbox::new(&mut dlg.transparent_bg, tl!("Transparent Background")))
        .on_disabled_hover_text(tl!("Transparent background is available for GIF and PNG Sequence only"));
}

fn draw_ffmpeg_section(ui: &mut egui::Ui, t: &Tokens, dlg: &mut PlayblastDialogState, resolved: Option<&str>, actions: &mut DialogActions) {
    ui.separator();
    match resolved {
        Some(path) => {
            ui.label(RichText::new(format!("FFmpeg: {path}")).size(11.5).color(t.text_dim));
        }
        None => {
            ui.label(
                RichText::new(tl!("FFmpeg not found: export will fall back cleanly to PNG Sequence + WAV."))
                    .size(11.5)
                    .color(t.warning),
            );
        }
    }
    ui.add_space(3.0);
    ui.horizontal(|ui| {
        let lbl = ui.label(RichText::new(tl!("FFmpeg Path:")).color(t.text_dim));
        let edit = egui::TextEdit::singleline(&mut dlg.ffmpeg_input)
            .id(egui::Id::unique("playblast-ffmpeg-path"))
            .desired_width(185.0)
            .hint_text(tl!("Optional path to ffmpeg"));
        ui.add(edit).labelled_by(lbl.id);
        if ui.button(tl!("Apply")).clicked() {
            actions.apply_ffmpeg = Some(dlg.ffmpeg_input.clone());
        }
        if ui.button(tl!("Browse...")).clicked() {
            actions.browse_ffmpeg = true;
        }
    });
}

fn draw_progress_section(ui: &mut egui::Ui, t: &Tokens, job: &JobInfo, actions: &mut DialogActions) {
    ui.separator();
    let msg = if job.message.is_empty() { tl!("Exporting Playblast...").to_string() } else { job.message.clone() };
    ui.label(RichText::new(msg).color(t.text_dim).size(11.5));
    ui.add_space(4.0);
    let (bar_rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 8.0), Sense::hover());
    crate::jobs_ui::bar(ui, bar_rect, Some(job.progress.clamp(0.0, 1.0)), t);
    ui.add_space(6.0);
    ui.horizontal(|ui| {
        ui.label(RichText::new(format!("{}%", (job.progress.clamp(0.0, 1.0) * 100.0).round() as u32)).size(11.5).color(t.text_faint));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if crate::widgets::secondary_button(ui, tl!("Cancel Export"), 110.0).clicked() {
                actions.cancel_job = Some(job.id);
            }
        });
    });
}

fn draw_dialog_contents(
    ui: &mut egui::Ui,
    t: &Tokens,
    dlg: &mut PlayblastDialogState,
    info: &ExportPreviewInfo,
    resolved_ffmpeg: Option<&str>,
    actions: &mut DialogActions,
) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(tl!("Export Playblast")).strong().color(t.text));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if crate::icons::button(ui, "x", 20.0, false, tl!("Dismiss")).clicked() {
                actions.close = true;
            }
        });
    });
    crate::widgets::hairline(ui);
    ui.add_space(6.0);

    draw_dropdown_row(ui, t, dlg, info);
    ui.add_space(6.0);
    draw_options_section(ui, t, dlg, info);

    if dlg.format.is_video() {
        draw_ffmpeg_section(ui, t, dlg, resolved_ffmpeg, actions);
    }
    if let Some(job) = info.running_job.as_ref() {
        draw_progress_section(ui, t, job, actions);
    }

    ui.add_space(10.0);
    ui.horizontal(|ui| {
        let can_export = info.has_doc && info.running_job.is_none();
        let export_label = if dlg.format.is_video() && resolved_ffmpeg.is_none() {
            tl!("Export PNG + WAV...")
        } else {
            tl!("Export...")
        };
        if ui
            .add_enabled_ui(can_export, |ui| crate::widgets::primary_button(ui, export_label, 145.0))
            .inner
            .clicked()
            && can_export
        {
            actions.start_export = true;
        }
        if crate::widgets::secondary_button(ui, tl!("Close"), 90.0).clicked() {
            actions.close = true;
        }
    });
}

/// Handles a completed `file.export.playblast` response (from background job or inline run).
pub fn handle_playblast_result(app: &mut PhotocraftApp, v: &Value) {
    app.ui.timeline.playblast_dialog.open = false;
    let frames = v.get("frames").and_then(Value::as_u64).unwrap_or(0);
    let out_path = v.get("path").and_then(Value::as_str).unwrap_or_default().to_string();
    if v.get("fallback").and_then(Value::as_bool) == Some(true) {
        let audio_path = v.get("audioPath").and_then(Value::as_str).map(str::to_string);
        let cmd = v
            .get("ffmpegCommand")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| {
                build_ffmpeg_fallback_command(std::path::Path::new(&out_path), "playblast", 0, 24, 1, audio_path.as_deref(), "playblast.mp4")
            });
        app.ui.timeline.playblast_fallback = Some(PlayblastFallbackNotice {
            dir: out_path.clone(),
            audio_path,
            ffmpeg_command: cmd,
            frames,
            copied: false,
        });
        app.ui.status = format!("FFmpeg not found: exported {frames} PNG frames + WAV to {out_path}");
    } else {
        app.ui.status = format!("Exported playblast ({frames} frames) to {out_path}");
    }
    app.ui.status_error = false;
}

fn execute_playblast_command(app: &mut PhotocraftApp, doc_id: Option<photocraft_doc::DocId>, params: Value) -> Result<Value, String> {
    let r = match doc_id {
        Some(id) => app.with_document(id, |app| app.run("file.export.playblast", params)),
        None => app.run("file.export.playblast", params),
    }?;
    if r.get("pending").and_then(Value::as_bool) != Some(true) {
        handle_playblast_result(app, &r);
    }
    Ok(r)
}

fn launch_export_picker(app: &mut PhotocraftApp, dlg: &PlayblastDialogState, info: &ExportPreviewInfo, has_ffmpeg: bool) {
    let quality = match dlg.quality {
        PlayblastQualityChoice::Draft720p => json!("draft720p"),
        PlayblastQualityChoice::Full => json!("full"),
        PlayblastQualityChoice::Half50 | PlayblastQualityChoice::Quarter25 => Value::Null,
    };
    let scale = match dlg.quality {
        PlayblastQualityChoice::Half50 => 0.5,
        PlayblastQualityChoice::Quarter25 => 0.25,
        _ => 1.0,
    };
    let fmt = dlg.format.api_format();
    let from = info.from;
    let to = info.to;
    let use_camera = dlg.use_camera;
    let include_audio = dlg.include_audio;
    let transparent_bg = dlg.transparent_bg && !dlg.format.is_video();
    let ffmpeg_path = dlg.ffmpeg_input.trim().to_string();
    let doc_id = info.doc_id;
    let build_params = move |path: String| {
        let mut obj = json!({
            "path": path,
            "format": fmt,
            "from": from,
            "to": to,
            "scale": scale,
            "useCamera": use_camera,
            "includeAudio": include_audio,
            "transparentBackground": transparent_bg,
        });
        if !quality.is_null() {
            obj["quality"] = quality;
        }
        if !ffmpeg_path.is_empty() {
            obj["ffmpegPath"] = Value::String(ffmpeg_path);
        }
        obj
    };

    let res = if dlg.format == PlayblastFormatChoice::Gif || (dlg.format.is_video() && has_ffmpeg) {
        let suggested = format!("{}_playblast.{fmt}", info.stem);
        app.pick_export(&suggested, move |app, path| execute_playblast_command(app, doc_id, build_params(path)))
    } else {
        app.ask_folder(move |app, dir| execute_playblast_command(app, doc_id, build_params(dir)))
    };
    if let Err(e) = res
        && e != crate::file_dialog::CANCELLED
    {
        crate::notices::error(app, e);
    }
}

fn launch_ffmpeg_browser(app: &mut PhotocraftApp) {
    let initial_dir = crate::file_dialog::last_used_dir(&app.ui.recent_files);
    let extensions = if cfg!(windows) { Some(vec!["exe".into()]) } else { None };
    let res = app.ask_file(FileDialogRequest::Open { multiple: false, initial_dir, extensions }, |app, ans| {
        let FileDialogAnswer::Paths(paths) = ans else {
            return Ok(Value::Null);
        };
        let Some(chosen) = paths.into_iter().next() else {
            return Ok(Value::Null);
        };
        let _ = app.run("prefs.set", json!({ "path": "export.ffmpegPath", "value": chosen }));
        let saved = app.session.prefs().export.ffmpeg_path.clone();
        app.ui.timeline.playblast_dialog.ffmpeg_input = saved.clone();
        app.ui.timeline.playblast_dialog.refresh_ffmpeg_cache(&saved);
        Ok(Value::Null)
    });
    if let Err(e) = res
        && e != crate::file_dialog::CANCELLED
    {
        crate::notices::error(app, e);
    }
}

fn show_fallback_modal(app: &mut PhotocraftApp, ctx: &egui::Context, t: &Tokens) {
    let Some(mut notice) = app.ui.timeline.playblast_fallback.clone() else {
        return;
    };
    let mut copy_clicked = false;
    let mut close_clicked = false;
    egui::Modal::new(egui::Id::unique("playblast-fallback-notice"))
        .backdrop_color(Color32::from_black_alpha(36))
        .show(ctx, |ui| {
            ui.set_width(480.0);
            ui.label(RichText::new(tl!("FFmpeg Not Found - Exported PNG Sequence + WAV")).font(crate::theme::semibold(15.0)));
            ui.add_space(6.0);
            crate::widgets::hairline(ui);
            ui.add_space(8.0);
            ui.label(
                RichText::new(format!(
                    "Exported {} PNG frame(s) cleanly to:\n{}",
                    notice.frames, notice.dir
                ))
                .color(t.text_dim),
            );
            if let Some(wav) = notice.audio_path.as_deref() {
                ui.add_space(4.0);
                ui.label(RichText::new(format!("Audio WAV: {wav}")).size(11.5).color(t.text_dim));
            }
            ui.add_space(8.0);
            let lbl = ui.label(RichText::new(tl!("Run this ffmpeg command to mux into MP4/MOV:")).color(t.text_dim));
            let mut cmd_view = notice.ffmpeg_command.clone();
            ui.add(
                egui::TextEdit::multiline(&mut cmd_view)
                    .id(egui::Id::unique("playblast-fallback-cmd"))
                    .desired_rows(3)
                    .desired_width(f32::INFINITY),
            )
            .labelled_by(lbl.id);
            ui.add_space(10.0);
            ui.horizontal(|ui| {
                let copy_txt = if notice.copied { tl!("Copied!") } else { tl!("Copy ffmpeg Command") };
                if crate::widgets::primary_button(ui, copy_txt, 175.0).clicked() {
                    copy_clicked = true;
                }
                if crate::widgets::secondary_button(ui, tl!("Close"), 90.0).clicked() {
                    close_clicked = true;
                }
            });
        });
    if copy_clicked {
        ctx.copy_text(notice.ffmpeg_command.clone());
        notice.copied = true;
    }
    app.ui.timeline.playblast_fallback = if close_clicked { None } else { Some(notice) };
}

/// Renders the Playblast export dialog and fallback notice modal when open.
pub fn show_dialogs(app: &mut PhotocraftApp, ctx: &egui::Context) {
    let t = Tokens::get(ctx);
    if app.ui.timeline.playblast_dialog.open {
        let mut dlg = app.ui.timeline.playblast_dialog.clone();
        let info = gather_preview_info(app, &dlg);
        if dlg.cached_ffmpeg.is_none() {
            dlg.refresh_ffmpeg_cache(&info.configured_ffmpeg);
        }
        let resolved_ffmpeg = dlg.cached_ffmpeg.as_ref().and_then(|c| c.as_deref()).map(str::to_string);
        let mut actions = DialogActions::default();

        crate::analysis_ui::panel_window(app, ctx, "timeline-playblast", tl!("Export Playblast"), vec2(0.0, 220.0), 430.0, |ui| {
            draw_dialog_contents(ui, &t, &mut dlg, &info, resolved_ffmpeg.as_deref(), &mut actions);
        });

        if actions.close {
            dlg.open = false;
        }
        app.ui.timeline.playblast_dialog = dlg;

        if let Some(new_path) = actions.apply_ffmpeg {
            let trimmed = new_path.trim().to_string();
            let _ = app.run("prefs.set", json!({ "path": "export.ffmpegPath", "value": trimmed }));
            let saved = app.session.prefs().export.ffmpeg_path.clone();
            app.ui.timeline.playblast_dialog.ffmpeg_input = saved.clone();
            app.ui.timeline.playblast_dialog.refresh_ffmpeg_cache(&saved);
        }
        if actions.browse_ffmpeg {
            launch_ffmpeg_browser(app);
        }
        if let Some(job_id) = actions.cancel_job {
            crate::jobs_ui::cancel(app, job_id);
        }
        if actions.start_export {
            let dlg_now = app.ui.timeline.playblast_dialog.clone();
            let has_ffmpeg = dlg_now.cached_ffmpeg.as_ref().is_some_and(Option::is_some);
            launch_export_picker(app, &dlg_now, &info, has_ffmpeg);
        }
    }
    show_fallback_modal(app, ctx, &t);
}
