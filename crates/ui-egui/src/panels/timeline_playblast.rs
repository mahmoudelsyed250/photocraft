//! Production Playblast export dialog, live progress & Cancel control, and clean
//! `PNG Sequence + WAV` fallback notice when `ffmpeg` is not installed.

use egui::{Color32, RichText, Sense, vec2};
use photocraft_engine::jobs::{JobId, JobInfo};
use photocraft_engine::playblast_cmds::{
    BurnInConfig, BurnInFrameMeta, BurnInPlacement, BurnInPreset, BurnInSize, BurnInSlot, PlayblastQuality,
    ResumablePlayblastInfo, SpriteSheetConfig, SpriteSheetJsonFormat, SpriteSheetLayout, SpriteSheetPivotPreset,
    SpriteSheetPreview, build_ffmpeg_fallback_command, burn_in_output_dimensions, discard_resumable_export,
    estimate_sprite_sheet_preview, format_slot_text, inspect_resumable_export, playblast_output_dimensions,
    rational_fps, resolve_ffmpeg_path, today_date_string,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::file_dialog::{FileDialogAnswer, FileDialogRequest};
use crate::theme::Tokens;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlayblastFormatChoice {
    #[default]
    Mp4,
    Mov,
    MovProRes4444,
    WebmVp9Alpha,
    Gif,
    PngSequence,
    SpriteSheet,
}

impl PlayblastFormatChoice {
    const ALL: [Self; 7] = [
        Self::Mp4,
        Self::Mov,
        Self::MovProRes4444,
        Self::WebmVp9Alpha,
        Self::Gif,
        Self::PngSequence,
        Self::SpriteSheet,
    ];

    fn label(self) -> &'static str {
        match self {
            Self::Mp4 => "MP4 (H.264 + Audio)",
            Self::Mov => "MOV (H.264 + Audio)",
            Self::MovProRes4444 => "MOV (ProRes 4444 + Alpha)",
            Self::WebmVp9Alpha => "WebM (VP9 + Alpha)",
            Self::Gif => "Animated GIF",
            Self::PngSequence => "PNG Sequence (+ WAV)",
            Self::SpriteSheet => "Sprite Sheet (PNG + JSON)",
        }
    }

    fn api_format(self) -> &'static str {
        match self {
            Self::Mp4 => "mp4",
            Self::Mov => "mov",
            Self::MovProRes4444 => "mov_prores4444",
            Self::WebmVp9Alpha => "webm_vp9",
            Self::Gif => "gif",
            Self::PngSequence => "png",
            Self::SpriteSheet => "spritesheet",
        }
    }

    fn is_h264_video(self) -> bool {
        matches!(self, Self::Mp4 | Self::Mov)
    }

    fn is_alpha_video(self) -> bool {
        matches!(self, Self::MovProRes4444 | Self::WebmVp9Alpha)
    }

    fn is_video(self) -> bool {
        self.is_h264_video() || self.is_alpha_video()
    }

    fn is_sprite_sheet(self) -> bool {
        self == Self::SpriteSheet
    }

    fn allows_transparent_bg(self) -> bool {
        !self.is_h264_video()
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlayblastQualityChoice {
    #[default]
    #[serde(alias = "Full")]
    Original,
    Hd1080p,
    #[serde(alias = "Draft720p")]
    Hd720p,
    Half50,
    Quarter25,
}

impl PlayblastQualityChoice {
    const ALL: [Self; 5] = [Self::Original, Self::Hd1080p, Self::Hd720p, Self::Half50, Self::Quarter25];

    fn label(self) -> &'static str {
        match self {
            Self::Original => "Original (100%)",
            Self::Hd1080p => "1080p (Fit)",
            Self::Hd720p => "720p (Fit)",
            Self::Half50 => "Half (50%)",
            Self::Quarter25 => "Quarter (25%)",
        }
    }

    fn to_engine_quality(self) -> PlayblastQuality {
        match self {
            Self::Original => PlayblastQuality::Full,
            Self::Hd1080p => PlayblastQuality::Fit1080p,
            Self::Hd720p => PlayblastQuality::Draft720p,
            Self::Half50 => PlayblastQuality::Scale(0.5),
            Self::Quarter25 => PlayblastQuality::Scale(0.25),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlayblastVideoPresetChoice {
    Fast,
    #[default]
    Balanced,
    High,
}

impl PlayblastVideoPresetChoice {
    const ALL: [Self; 3] = [Self::Fast, Self::Balanced, Self::High];

    fn label(self) -> &'static str {
        match self {
            Self::Fast => "Fast",
            Self::Balanced => "Balanced",
            Self::High => "High",
        }
    }

    fn api_preset(self) -> &'static str {
        match self {
            Self::Fast => "fast",
            Self::Balanced => "balanced",
            Self::High => "high",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlayblastEncoderChoice {
    #[default]
    Auto,
    Cpu,
    Nvenc,
    Amf,
    Qsv,
    MediaFoundation,
    VideoToolbox,
}

impl PlayblastEncoderChoice {
    fn visible_choices() -> &'static [Self] {
        if cfg!(windows) {
            &[Self::Auto, Self::Cpu, Self::Nvenc, Self::Amf, Self::Qsv, Self::MediaFoundation]
        } else if cfg!(target_os = "macos") {
            &[Self::Auto, Self::Cpu, Self::VideoToolbox]
        } else {
            &[Self::Auto, Self::Cpu, Self::Nvenc, Self::Qsv]
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto (GPU if available)",
            Self::Cpu => "CPU (libx264)",
            Self::Nvenc => "NVIDIA NVENC",
            Self::Amf => "AMD AMF",
            Self::Qsv => "Intel QSV",
            Self::MediaFoundation => "Windows Media Foundation (GPU)",
            Self::VideoToolbox => "Apple VideoToolbox",
        }
    }

    fn api_encoder(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Cpu => "cpu",
            Self::Nvenc => "nvenc",
            Self::Amf => "amf",
            Self::Qsv => "qsv",
            Self::MediaFoundation => "mf",
            Self::VideoToolbox => "videotoolbox",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlayblastRangeChoice {
    #[default]
    WorkArea,
    SelectedFrames,
    CustomRange,
    FullScene,
}

impl PlayblastRangeChoice {
    const ALL: [Self; 4] = [Self::WorkArea, Self::SelectedFrames, Self::CustomRange, Self::FullScene];

    fn label(self) -> &'static str {
        match self {
            Self::WorkArea => "Work Area",
            Self::SelectedFrames => "Selected Frames",
            Self::CustomRange => "Custom Range",
            Self::FullScene => "Full Scene",
        }
    }
}

fn default_one_usize() -> usize {
    1
}

#[derive(Clone, Debug, PartialEq)]
pub struct SpritePreviewCacheKey {
    pub doc_id: photocraft_doc::DocId,
    pub revision: u64,
    pub from: usize,
    pub to: usize,
    pub content_w: u32,
    pub content_h: u32,
    pub config: SpriteSheetConfig,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PlayblastDialogState {
    #[serde(default, skip)]
    pub open: bool,
    pub format: PlayblastFormatChoice,
    pub quality: PlayblastQualityChoice,
    pub video_preset: PlayblastVideoPresetChoice,
    pub encoder: PlayblastEncoderChoice,
    pub range: PlayblastRangeChoice,
    #[serde(skip, default = "default_one_usize")]
    pub custom_from_1: usize,
    #[serde(skip, default = "default_one_usize")]
    pub custom_to_1: usize,
    pub use_camera: bool,
    pub include_audio: bool,
    pub transparent_bg: bool,
    #[serde(default)]
    pub burn_in: BurnInConfig,
    #[serde(default, skip)]
    pub burn_in_modal_open: bool,
    #[serde(default)]
    pub sprite_sheet: SpriteSheetConfig,
    #[serde(default, skip)]
    pub sprite_preview_cache: Option<(SpritePreviewCacheKey, SpriteSheetPreview)>,
    #[serde(default)]
    pub last_export_path: Option<String>,
    #[serde(default, skip)]
    pub ffmpeg_input: String,
    #[serde(default, skip)]
    pub cached_ffmpeg: Option<Option<String>>,
    #[serde(default, skip)]
    pub resumable_cache: Option<Option<ResumablePlayblastInfo>>,
    #[serde(default, skip)]
    pub resumable_cache_doc: Option<photocraft_doc::DocId>,
    #[serde(default, skip)]
    pub last_export_by_doc: std::collections::HashMap<photocraft_doc::DocId, String>,
}

impl Default for PlayblastDialogState {
    fn default() -> Self {
        Self {
            open: false,
            format: PlayblastFormatChoice::Mp4,
            quality: PlayblastQualityChoice::Original,
            video_preset: PlayblastVideoPresetChoice::Balanced,
            encoder: PlayblastEncoderChoice::Auto,
            range: PlayblastRangeChoice::WorkArea,
            custom_from_1: 1,
            custom_to_1: 1,
            use_camera: true,
            include_audio: true,
            transparent_bg: false,
            burn_in: BurnInConfig::default(),
            burn_in_modal_open: false,
            sprite_sheet: SpriteSheetConfig::default(),
            sprite_preview_cache: None,
            last_export_path: None,
            ffmpeg_input: String::new(),
            cached_ffmpeg: None,
            resumable_cache: None,
            resumable_cache_doc: None,
            last_export_by_doc: std::collections::HashMap::new(),
        }
    }
}

impl PlayblastDialogState {
    pub fn open_and_sync(&mut self, configured_ffmpeg: &str) {
        self.open = true;
        self.ffmpeg_input = configured_ffmpeg.to_string();
        self.refresh_ffmpeg_cache(configured_ffmpeg);
        self.resumable_cache = None;
    }

    pub fn refresh_resumable_cache(&mut self, doc_id: Option<photocraft_doc::DocId>, doc_stem: &str) {
        self.resumable_cache_doc = doc_id;
        let path = doc_id
            .and_then(|id| self.last_export_by_doc.get(&id).map(String::as_str))
            .or(self.last_export_path.as_deref());
        let found = path.and_then(|p| inspect_resumable_export(std::path::Path::new(p), doc_stem));
        self.resumable_cache = Some(found);
    }

    pub fn open_for_selection(&mut self, configured_ffmpeg: &str, from_0: usize, to_0: usize) {
        let lo = from_0.min(to_0);
        let hi = from_0.max(to_0);
        self.range = PlayblastRangeChoice::SelectedFrames;
        self.custom_from_1 = lo + 1;
        self.custom_to_1 = hi + 1;
        self.open_and_sync(configured_ffmpeg);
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
    camera_name: String,
    has_doc: bool,
    has_audio: bool,
    has_camera: bool,
    duration: usize,
    from: usize,
    to: usize,
    effective_range: PlayblastRangeChoice,
    selection_missing: bool,
    work_cropped: bool,
    content_w: u32,
    content_h: u32,
    out_w: u32,
    out_h: u32,
    fps: f32,
    fps_num: u32,
    fps_den: u32,
    sprite_preview: Option<SpriteSheetPreview>,
    running_job: Option<JobInfo>,
    configured_ffmpeg: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RangeResolveInput {
    duration: usize,
    work_start: usize,
    work_end: usize,
    selection_bounds: Option<(usize, usize)>,
    custom_from_1: usize,
    custom_to_1: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ResolvedPlayblastRange {
    from: usize,
    to: usize,
    effective: PlayblastRangeChoice,
    selection_missing: bool,
    work_cropped: bool,
}

fn resolve_playblast_range(choice: PlayblastRangeChoice, input: RangeResolveInput) -> ResolvedPlayblastRange {
    let dur = input.duration.max(1);
    let max_idx = dur - 1;
    let ws = input.work_start.min(max_idx);
    let we = input.work_end.saturating_sub(1).clamp(ws, max_idx);
    let work_cropped = ws > 0 || we < max_idx;

    match choice {
        PlayblastRangeChoice::WorkArea => ResolvedPlayblastRange {
            from: ws,
            to: we,
            effective: PlayblastRangeChoice::WorkArea,
            selection_missing: false,
            work_cropped,
        },
        PlayblastRangeChoice::SelectedFrames => match input.selection_bounds {
            Some((s0, s1)) => {
                let lo = s0.min(s1).min(max_idx);
                let hi = s0.max(s1).clamp(lo, max_idx);
                ResolvedPlayblastRange {
                    from: lo,
                    to: hi,
                    effective: PlayblastRangeChoice::SelectedFrames,
                    selection_missing: false,
                    work_cropped,
                }
            }
            None => ResolvedPlayblastRange {
                from: ws,
                to: we,
                effective: PlayblastRangeChoice::WorkArea,
                selection_missing: true,
                work_cropped,
            },
        },
        PlayblastRangeChoice::CustomRange => {
            let lo_1 = input.custom_from_1.clamp(1, dur);
            let hi_1 = input.custom_to_1.clamp(lo_1, dur);
            ResolvedPlayblastRange {
                from: lo_1 - 1,
                to: hi_1 - 1,
                effective: PlayblastRangeChoice::CustomRange,
                selection_missing: false,
                work_cropped,
            }
        }
        PlayblastRangeChoice::FullScene => ResolvedPlayblastRange {
            from: 0,
            to: max_idx,
            effective: PlayblastRangeChoice::FullScene,
            selection_missing: false,
            work_cropped,
        },
    }
}

fn format_frames_summary(from: usize, to: usize, effective: PlayblastRangeChoice, work_cropped: bool) -> String {
    let frames = to.saturating_sub(from) + 1;
    let badge = match effective {
        PlayblastRangeChoice::SelectedFrames => " [Selected Frames]",
        PlayblastRangeChoice::WorkArea if work_cropped => " [Work Area]",
        _ => "",
    };
    format!("Frames {}..={} ({frames} frames){badge}", from + 1, to + 1)
}

#[derive(Default)]
struct DialogActions {
    close: bool,
    start_export: bool,
    resume_export: Option<ResumablePlayblastInfo>,
    discard_resumable: Option<String>,
    apply_ffmpeg: Option<String>,
    browse_ffmpeg: bool,
    cancel_job: Option<JobId>,
}

fn gather_preview_info(app: &PhotocraftApp, dlg: &mut PlayblastDialogState) -> ExportPreviewInfo {
    let running_job = app.session.jobs().into_iter().find(|j| j.command == "file.export.playblast");
    let configured_ffmpeg = app.session.prefs().export.ffmpeg_path.clone();
    let Some(st) = app.session.active() else {
        dlg.sprite_preview_cache = None;
        return ExportPreviewInfo {
            doc_id: None,
            stem: "playblast".into(),
            camera_name: "No Camera".into(),
            has_doc: false,
            has_audio: false,
            has_camera: false,
            duration: 1,
            from: 0,
            to: 0,
            effective_range: dlg.range,
            selection_missing: false,
            work_cropped: false,
            content_w: 0,
            content_h: 0,
            out_w: 0,
            out_h: 0,
            fps: 24.0,
            fps_num: 24,
            fps_den: 1,
            sprite_preview: None,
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
    let work_start = doc.timeline.as_ref().map_or(0, |t| t.work_start);
    let work_end = doc.timeline.as_ref().map_or(duration, |t| t.work_end);
    let selection_bounds = app.ui.timeline.selection.frame_bounds();
    let resolved = resolve_playblast_range(
        dlg.range,
        RangeResolveInput {
            duration,
            work_start,
            work_end,
            selection_bounds,
            custom_from_1: dlg.custom_from_1,
            custom_to_1: dlg.custom_to_1,
        },
    );
    let (content_w, content_h) = playblast_output_dimensions(doc, resolved.from, dlg.use_camera, dlg.quality.to_engine_quality(), dlg.format.is_video());
    let (out_w, out_h) = if dlg.format.is_sprite_sheet() {
        (content_w, content_h)
    } else {
        burn_in_output_dimensions(content_w, content_h, &dlg.burn_in, dlg.format.is_video())
    };
    let fps = doc.timeline.as_ref().map(|t| t.fps).filter(|f| f.is_finite() && *f > 0.0).unwrap_or(24.0);
    let (fps_num, fps_den) = rational_fps(fps);
    let has_audio = doc.audio.as_ref().is_some_and(|a| !a.is_empty());
    let active_cam = doc.active_camera_at(resolved.from).filter(|c| c.enabled);
    let camera_name = if dlg.use_camera {
        active_cam.map_or_else(|| "No Camera".into(), |c| c.name.clone())
    } else {
        "Canvas".into()
    };
    let has_camera = active_cam.is_some()
        || doc.cameras.as_ref().is_some_and(|rig| rig.tracks.iter().any(|c| c.enabled));
    let sprite_preview = if dlg.format.is_sprite_sheet() {
        let key = SpritePreviewCacheKey {
            doc_id: doc.id,
            revision: st.revision,
            from: resolved.from,
            to: resolved.to,
            content_w,
            content_h,
            config: dlg.sprite_sheet.clone(),
        };
        if let Some((cached_key, cached_pv)) = &dlg.sprite_preview_cache
            && *cached_key == key
        {
            Some(*cached_pv)
        } else {
            let pv = estimate_sprite_sheet_preview(doc, resolved.from, resolved.to, content_w, content_h, &dlg.sprite_sheet);
            dlg.sprite_preview_cache = Some((key, pv));
            Some(pv)
        }
    } else {
        None
    };
    ExportPreviewInfo {
        doc_id: Some(doc.id),
        stem,
        camera_name,
        has_doc: true,
        has_audio,
        has_camera,
        duration,
        from: resolved.from,
        to: resolved.to,
        effective_range: resolved.effective,
        selection_missing: resolved.selection_missing,
        work_cropped: resolved.work_cropped,
        content_w,
        content_h,
        out_w,
        out_h,
        fps,
        fps_num,
        fps_den,
        sprite_preview,
        running_job,
        configured_ffmpeg,
    }
}

fn draw_custom_range_controls(ui: &mut egui::Ui, t: &Tokens, dlg: &mut PlayblastDialogState, duration: usize) {
    let max_dur = duration.max(1);
    dlg.custom_from_1 = dlg.custom_from_1.clamp(1, max_dur);
    dlg.custom_to_1 = dlg.custom_to_1.clamp(dlg.custom_from_1, max_dur);
    ui.horizontal(|ui| {
        let from_lbl = ui.label(RichText::new(tl!("From")).size(11.5).color(t.text_dim));
        let from_resp = ui
            .add(egui::DragValue::new(&mut dlg.custom_from_1).range(1..=max_dur).speed(0.25))
            .labelled_by(from_lbl.id);
        let to_lbl = ui.label(RichText::new(tl!("To")).size(11.5).color(t.text_dim));
        let to_resp = ui
            .add(egui::DragValue::new(&mut dlg.custom_to_1).range(1..=max_dur).speed(0.25))
            .labelled_by(to_lbl.id);
        if from_resp.changed() && dlg.custom_from_1 > dlg.custom_to_1 {
            dlg.custom_to_1 = dlg.custom_from_1;
        }
        if to_resp.changed() && dlg.custom_to_1 < dlg.custom_from_1 {
            dlg.custom_from_1 = dlg.custom_to_1;
        }
    });
}

fn draw_range_selector_row(ui: &mut egui::Ui, t: &Tokens, dlg: &mut PlayblastDialogState, info: &ExportPreviewInfo) {
    let prev_range = dlg.range;
    ui.horizontal(|ui| {
        craft_ui::ComboBox::from_id_salt(egui::Id::unique("playblast-range"))
            .selected_text(tl!(dlg.range.label()))
            .width(175.0)
            .show_ui(ui, |ui| {
                for r in PlayblastRangeChoice::ALL {
                    ui.selectable_value(&mut dlg.range, r, tl!(r.label()));
                }
            });
        if dlg.range == PlayblastRangeChoice::SelectedFrames && info.selection_missing {
            ui.label(RichText::new(tl!("(no selection; using Work Area)")).size(11.0).color(t.text_faint));
        }
    });
    if prev_range != PlayblastRangeChoice::CustomRange && dlg.range == PlayblastRangeChoice::CustomRange {
        dlg.custom_from_1 = info.from + 1;
        dlg.custom_to_1 = info.to + 1;
    }
}

fn draw_video_dropdown_rows(ui: &mut egui::Ui, t: &Tokens, dlg: &mut PlayblastDialogState) {
    if dlg.format.is_h264_video() || dlg.format == PlayblastFormatChoice::WebmVp9Alpha {
        ui.label(RichText::new(tl!("Video Quality")).color(t.text_dim));
        craft_ui::ComboBox::from_id_salt(egui::Id::unique("playblast-video-preset"))
            .selected_text(tl!(dlg.video_preset.label()))
            .width(240.0)
            .show_ui(ui, |ui| {
                for preset in PlayblastVideoPresetChoice::ALL {
                    ui.selectable_value(&mut dlg.video_preset, preset, tl!(preset.label()));
                }
            });
        ui.end_row();
    }

    if dlg.format.is_h264_video() {
        ui.label(RichText::new(tl!("Encoder")).color(t.text_dim));
        craft_ui::ComboBox::from_id_salt(egui::Id::unique("playblast-encoder"))
            .selected_text(tl!(dlg.encoder.label()))
            .width(240.0)
            .show_ui(ui, |ui| {
                for &enc in PlayblastEncoderChoice::visible_choices() {
                    ui.selectable_value(&mut dlg.encoder, enc, tl!(enc.label()));
                }
            });
        ui.end_row();
    } else if dlg.format.is_alpha_video() {
        ui.label(RichText::new(tl!("Encoder")).color(t.text_dim));
        let note = match dlg.format {
            PlayblastFormatChoice::MovProRes4444 => tl!("CPU Alpha Encoder (ProRes 4444)"),
            _ => tl!("CPU Alpha Encoder (VP9 Alpha)"),
        };
        ui.label(RichText::new(note).size(11.5).color(t.text_faint));
        ui.end_row();
    }
}

fn sprite_layout_label(layout: SpriteSheetLayout) -> &'static str {
    match layout {
        SpriteSheetLayout::AutoGrid => "Auto Grid",
        SpriteSheetLayout::HorizontalStrip => "Horizontal Strip",
        SpriteSheetLayout::FixedColumns(_) => "Fixed Columns",
        SpriteSheetLayout::Packed => "Packed",
    }
}

fn draw_sprite_sheet_section(ui: &mut egui::Ui, t: &Tokens, dlg: &mut PlayblastDialogState, info: &ExportPreviewInfo) {
    ui.add_space(4.0);
    ui.separator();
    ui.add_space(4.0);
    egui::Grid::new(egui::Id::unique("playblast-spritesheet-grid"))
        .num_columns(2)
        .spacing([10.0, 6.0])
        .show(ui, |ui| {
            ui.label(RichText::new(tl!("Layout")).color(t.text_dim));
            ui.horizontal(|ui| {
                let fixed_cols = match dlg.sprite_sheet.layout {
                    SpriteSheetLayout::FixedColumns(c) => c.clamp(1, 256),
                    _ => 8,
                };
                craft_ui::ComboBox::from_id_salt(egui::Id::unique("playblast-ss-layout"))
                    .selected_text(tl!(sprite_layout_label(dlg.sprite_sheet.layout)))
                    .width(150.0)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut dlg.sprite_sheet.layout, SpriteSheetLayout::AutoGrid, tl!("Auto Grid"));
                        ui.selectable_value(
                            &mut dlg.sprite_sheet.layout,
                            SpriteSheetLayout::HorizontalStrip,
                            tl!("Horizontal Strip"),
                        );
                        ui.selectable_value(
                            &mut dlg.sprite_sheet.layout,
                            SpriteSheetLayout::FixedColumns(fixed_cols),
                            tl!("Fixed Columns"),
                        );
                        ui.selectable_value(&mut dlg.sprite_sheet.layout, SpriteSheetLayout::Packed, tl!("Packed"));
                    });
                if let SpriteSheetLayout::FixedColumns(ref mut cols) = dlg.sprite_sheet.layout {
                    let lbl = ui.label(RichText::new(tl!("Cols")).size(11.5).color(t.text_dim));
                    ui.add(egui::DragValue::new(cols).range(1..=256).speed(0.25))
                        .labelled_by(lbl.id);
                }
            });
            ui.end_row();

            ui.label(RichText::new(tl!("JSON Format")).color(t.text_dim));
            craft_ui::ComboBox::from_id_salt(egui::Id::unique("playblast-ss-json-fmt"))
                .selected_text(tl!(dlg.sprite_sheet.json_format.label()))
                .width(240.0)
                .show_ui(ui, |ui| {
                    for fmt in SpriteSheetJsonFormat::ALL {
                        ui.selectable_value(&mut dlg.sprite_sheet.json_format, fmt, tl!(fmt.label()));
                    }
                });
            ui.end_row();

            ui.label(RichText::new(tl!("Pivot")).color(t.text_dim));
            ui.horizontal(|ui| {
                let custom_xy = match dlg.sprite_sheet.pivot {
                    SpriteSheetPivotPreset::Custom(xy) => xy,
                    other => other.coords(),
                };
                craft_ui::ComboBox::from_id_salt(egui::Id::unique("playblast-ss-pivot"))
                    .selected_text(tl!(dlg.sprite_sheet.pivot.label()))
                    .width(if matches!(dlg.sprite_sheet.pivot, SpriteSheetPivotPreset::Custom(_)) { 115.0 } else { 240.0 })
                    .show_ui(ui, |ui| {
                        for pv in [
                            SpriteSheetPivotPreset::Center,
                            SpriteSheetPivotPreset::BottomCenter,
                            SpriteSheetPivotPreset::TopLeft,
                        ] {
                            ui.selectable_value(&mut dlg.sprite_sheet.pivot, pv, tl!(pv.label()));
                        }
                        let is_custom = matches!(dlg.sprite_sheet.pivot, SpriteSheetPivotPreset::Custom(_));
                        if ui.selectable_label(is_custom, tl!("Custom")).clicked() && !is_custom {
                            dlg.sprite_sheet.pivot = SpriteSheetPivotPreset::Custom(custom_xy);
                        }
                    });
                if let SpriteSheetPivotPreset::Custom(ref mut xy) = dlg.sprite_sheet.pivot {
                    let lx = ui.label(RichText::new("X").size(11.0).color(t.text_dim));
                    ui.add(egui::DragValue::new(&mut xy[0]).range(0.0..=1.0).speed(0.01).fixed_decimals(2))
                        .labelled_by(lx.id);
                    let ly = ui.label(RichText::new("Y").size(11.0).color(t.text_dim));
                    ui.add(egui::DragValue::new(&mut xy[1]).range(0.0..=1.0).speed(0.01).fixed_decimals(2))
                        .labelled_by(ly.id);
                }
            });
            ui.end_row();
        });

    ui.add_space(4.0);
    ui.horizontal_wrapped(|ui| {
        ui.checkbox(&mut dlg.sprite_sheet.trim_transparent, tl!("Trim Transparent"));
        ui.checkbox(&mut dlg.sprite_sheet.deduplicate, tl!("Deduplicate Frames"));
        ui.checkbox(&mut dlg.sprite_sheet.merge_holds, tl!("Merge Holds into Duration"));
        let pad_lbl = ui.label(RichText::new(tl!("Padding")).size(11.5).color(t.text_dim));
        ui.add(egui::DragValue::new(&mut dlg.sprite_sheet.padding_px).range(0..=64).suffix(" px"))
            .labelled_by(pad_lbl.id);
    });

    if let Some(pv) = info.sprite_preview {
        let trim_note = if pv.is_upper_bound { " (~max before trim)" } else { "" };
        ui.add_space(4.0);
        ui.label(
            RichText::new(format!(
                "Sheet: {} x {} px ({} unique / {} frames){trim_note}",
                pv.est_width, pv.est_height, pv.unique_frames, pv.total_frames
            ))
            .size(11.5)
            .color(t.text_dim),
        );
        if pv.exceeds_8192 {
            ui.label(
                RichText::new(tl!("> 8192px: exceeds standard game-engine atlas size"))
                    .size(11.5)
                    .color(t.warning),
            );
        } else if pv.exceeds_4096 {
            ui.label(
                RichText::new(tl!("> 4096px: may exceed mobile GPU texture limit"))
                    .size(11.5)
                    .color(t.warning),
            );
        }
    }
}

fn draw_dropdown_row(ui: &mut egui::Ui, t: &Tokens, dlg: &mut PlayblastDialogState, info: &ExportPreviewInfo) {
    let prev_format = dlg.format;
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

            ui.label(RichText::new(tl!("Resolution")).color(t.text_dim));
            craft_ui::ComboBox::from_id_salt(egui::Id::unique("playblast-quality"))
                .selected_text(tl!(dlg.quality.label()))
                .width(240.0)
                .show_ui(ui, |ui| {
                    for q in PlayblastQualityChoice::ALL {
                        ui.selectable_value(&mut dlg.quality, q, tl!(q.label()));
                    }
                });
            ui.end_row();

            if dlg.format.is_video() {
                draw_video_dropdown_rows(ui, t, dlg);
            }

            ui.label(RichText::new(tl!("Range")).color(t.text_dim));
            draw_range_selector_row(ui, t, dlg, info);
            ui.end_row();

            if dlg.range == PlayblastRangeChoice::CustomRange {
                ui.label(RichText::new(tl!("Custom Frames")).color(t.text_dim));
                draw_custom_range_controls(ui, t, dlg, info.duration);
                ui.end_row();
            }
        });

    if dlg.format != prev_format && (dlg.format.is_alpha_video() || dlg.format.is_sprite_sheet()) {
        dlg.transparent_bg = true;
    }

    let fps_str = if info.fps_den == 1 {
        format!("{} fps", info.fps_num)
    } else {
        format!("{:.3} fps ({}/{})", f64::from(info.fps_num) / f64::from(info.fps_den), info.fps_num, info.fps_den)
    };
    let summary = format_frames_summary(info.from, info.to, info.effective_range, info.work_cropped);
    ui.add_space(4.0);
    ui.label(
        RichText::new(format!("{summary} | {} x {} px | {fps_str}", info.out_w, info.out_h))
            .size(11.5)
            .color(t.text_faint),
    );

    if dlg.format.is_sprite_sheet() {
        draw_sprite_sheet_section(ui, t, dlg, info);
    }
}

fn draw_options_section(ui: &mut egui::Ui, t: &Tokens, dlg: &mut PlayblastDialogState, info: &ExportPreviewInfo) {
    ui.horizontal(|ui| {
        ui.checkbox(&mut dlg.use_camera, tl!("Use 2D Camera (Cuts, Shake, Motion Blur)"));
        if !info.has_camera {
            ui.label(RichText::new(tl!("(no active camera)")).size(11.0).color(t.text_faint));
        }
    });
    if !dlg.format.is_sprite_sheet() {
        ui.horizontal(|ui| {
            ui.checkbox(&mut dlg.include_audio, tl!("Include Audio"));
            if !info.has_audio {
                ui.label(RichText::new(tl!("(no audio tracks)")).size(11.0).color(t.text_faint));
            }
        });
    }
    let allow_alpha = dlg.format.allows_transparent_bg();
    ui.add_enabled(allow_alpha, egui::Checkbox::new(&mut dlg.transparent_bg, tl!("Transparent Background")))
        .on_disabled_hover_text(tl!("Transparent background is unavailable for opaque H.264 MP4/MOV"));

    if !dlg.format.is_sprite_sheet() {
        ui.horizontal(|ui| {
            ui.checkbox(&mut dlg.burn_in.enabled, tl!("Burn-In Overlay"));
            if ui.button(tl!("Configure...")).clicked() {
                dlg.burn_in_modal_open = true;
            }
        });
    }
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

fn draw_resumable_banner(
    ui: &mut egui::Ui,
    t: &Tokens,
    info: &ResumablePlayblastInfo,
    actions: &mut DialogActions,
) {
    ui.separator();
    let unit = if info.is_sequence { "frames" } else { "chunks" };
    let name = std::path::Path::new(&info.path)
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| info.path.clone());
    egui::Frame::NONE
        .fill(t.accent_soft.gamma_multiply(0.14))
        .stroke(egui::Stroke::new(1.0, t.accent))
        .corner_radius(egui::CornerRadius::from(4.0))
        .inner_margin(egui::Margin::same(8))
        .show(ui, |ui| {
            ui.label(
                RichText::new(format!(
                    "Unfinished export saved: {} / {} {unit} ({name})",
                    info.completed, info.total
                ))
                .size(11.5)
                .strong()
                .color(t.text),
            );
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                if crate::widgets::primary_button(ui, tl!("Resume Export"), 130.0).clicked() {
                    actions.resume_export = Some(info.clone());
                }
                if crate::widgets::secondary_button(ui, tl!("Discard Saved"), 115.0).clicked() {
                    actions.discard_resumable = Some(info.path.clone());
                }
            });
        });
}

fn draw_progress_section(ui: &mut egui::Ui, t: &Tokens, dlg: &PlayblastDialogState, job: &JobInfo, actions: &mut DialogActions) {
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
            let stop_label = if dlg.format == PlayblastFormatChoice::Gif {
                tl!("Cancel Export")
            } else {
                tl!("Stop (Keep Progress)")
            };
            if crate::widgets::secondary_button(ui, stop_label, 145.0).clicked() {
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
        draw_progress_section(ui, t, dlg, job, actions);
    } else if let Some(Some(resumable)) = dlg.resumable_cache.as_ref() {
        draw_resumable_banner(ui, t, resumable, actions);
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

fn format_resumed_chunks_tag(v: &Value) -> Option<String> {
    if let Some(resumed) = v.get("resumedChunks").and_then(Value::as_u64).filter(|&n| n > 0) {
        return match v.get("totalChunks").and_then(Value::as_u64).filter(|&t| t >= resumed) {
            Some(total) => Some(format!("resumed {resumed}/{total} chunks")),
            None => Some(format!("resumed {resumed} chunks")),
        };
    }
    let resumed_frames = v.get("resumedFrames").and_then(Value::as_u64).filter(|&n| n > 0)?;
    match v.get("frames").and_then(Value::as_u64).filter(|&t| t >= resumed_frames) {
        Some(total) => Some(format!("resumed {resumed_frames}/{total} frames")),
        None => Some(format!("resumed {resumed_frames} frames")),
    }
}

fn format_playblast_status(v: &Value, frames: u64, out_path: &str) -> String {
    let mut details = vec![format!("{frames} frames")];
    if let Some(enc) = v.get("encoderUsed").and_then(Value::as_str).filter(|s| !s.is_empty()) {
        if let Some(note) = v.get("encoderNote").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()) {
            details.push(format!("{enc} - {note}"));
        } else {
            details.push(enc.to_string());
        }
    }
    if let Some(resumed_tag) = format_resumed_chunks_tag(v) {
        details.push(resumed_tag);
    }
    format!("Exported playblast ({}) to {out_path}", details.join(", "))
}

/// Handles a completed `file.export.playblast` response (from background job or inline run).
pub fn handle_playblast_result(app: &mut PhotocraftApp, v: &Value) {
    app.ui.timeline.playblast_dialog.open = false;
    app.ui.timeline.playblast_dialog.resumable_cache = None;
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
        app.ui.status = format_playblast_status(v, frames, &out_path);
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

fn build_playblast_params(dlg: &PlayblastDialogState, from: usize, to: usize, path: String) -> Value {
    let quality = match dlg.quality {
        PlayblastQualityChoice::Original => json!("full"),
        PlayblastQualityChoice::Hd1080p => json!("1080p"),
        PlayblastQualityChoice::Hd720p => json!("draft720p"),
        PlayblastQualityChoice::Half50 | PlayblastQualityChoice::Quarter25 => Value::Null,
    };
    let scale = match dlg.quality {
        PlayblastQualityChoice::Half50 => 0.5,
        PlayblastQualityChoice::Quarter25 => 0.25,
        _ => 1.0,
    };
    let fmt = dlg.format.api_format();
    let ffmpeg_path = dlg.ffmpeg_input.trim();
    let mut obj = json!({
        "path": path,
        "format": fmt,
        "from": from,
        "to": to,
        "scale": scale,
        "useCamera": dlg.use_camera,
        "includeAudio": dlg.include_audio && !dlg.format.is_sprite_sheet(),
        "transparentBackground": dlg.transparent_bg && dlg.format.allows_transparent_bg(),
        "fresh": false,
    });
    if !quality.is_null() {
        obj["quality"] = quality;
    }
    if dlg.format.is_h264_video() {
        obj["videoPreset"] = json!(dlg.video_preset.api_preset());
        obj["encoder"] = json!(dlg.encoder.api_encoder());
    } else if dlg.format == PlayblastFormatChoice::WebmVp9Alpha {
        obj["videoPreset"] = json!(dlg.video_preset.api_preset());
    }
    if !ffmpeg_path.is_empty() && dlg.format.is_video() {
        obj["ffmpegPath"] = Value::String(ffmpeg_path.to_string());
    }
    if dlg.burn_in.enabled && !dlg.format.is_sprite_sheet()
        && let Ok(val) = serde_json::to_value(dlg.burn_in.sanitized())
    {
        obj["burnIn"] = val;
    }
    if dlg.format.is_sprite_sheet()
        && let Ok(val) = serde_json::to_value(dlg.sprite_sheet.sanitized())
    {
        obj["spriteSheet"] = val;
    }
    obj
}

fn launch_export_picker(app: &mut PhotocraftApp, dlg: &PlayblastDialogState, info: &ExportPreviewInfo, has_ffmpeg: bool) {
    let dlg_snap = dlg.clone();
    let from = info.from;
    let to = info.to;
    let doc_id = info.doc_id;
    let run_at = move |app: &mut PhotocraftApp, path: String| {
        if let Some(id) = doc_id {
            app.ui.timeline.playblast_dialog.last_export_by_doc.insert(id, path.clone());
        }
        app.ui.timeline.playblast_dialog.last_export_path = Some(path.clone());
        app.ui.timeline.playblast_dialog.resumable_cache = None;
        let params = build_playblast_params(&dlg_snap, from, to, path);
        execute_playblast_command(app, doc_id, params)
    };

    let res = match dlg.format {
        PlayblastFormatChoice::SpriteSheet => {
            app.pick_export(&format!("{}_sheet.png", info.stem), run_at)
        }
        PlayblastFormatChoice::MovProRes4444 if has_ffmpeg => {
            app.pick_export(&format!("{}_alpha.mov", info.stem), run_at)
        }
        PlayblastFormatChoice::WebmVp9Alpha if has_ffmpeg => {
            app.pick_export(&format!("{}_alpha.webm", info.stem), run_at)
        }
        PlayblastFormatChoice::Gif => {
            app.pick_export(&format!("{}_playblast.gif", info.stem), run_at)
        }
        PlayblastFormatChoice::Mp4 | PlayblastFormatChoice::Mov if has_ffmpeg => {
            app.pick_export(&format!("{}_playblast.{}", info.stem, dlg.format.api_format()), run_at)
        }
        _ => app.ask_folder(run_at),
    };
    if let Err(e) = res
        && e != crate::file_dialog::CANCELLED
    {
        crate::notices::error(app, e);
    }
}

fn apply_resumable_settings(dlg: &mut PlayblastDialogState, resumable: &ResumablePlayblastInfo) {
    dlg.format = match (resumable.format.as_str(), resumable.encoder.as_deref()) {
        ("mov", Some("prores_ks")) => PlayblastFormatChoice::MovProRes4444,
        ("mov", _) => PlayblastFormatChoice::Mov,
        ("webm", _) => PlayblastFormatChoice::WebmVp9Alpha,
        ("png", _) => PlayblastFormatChoice::PngSequence,
        ("gif", _) => PlayblastFormatChoice::Gif,
        _ => PlayblastFormatChoice::Mp4,
    };
    if let Some(q) = resumable.quality.as_deref() {
        dlg.quality = match q.to_ascii_lowercase().as_str() {
            "draft720p" | "draft" | "720p" => PlayblastQualityChoice::Hd720p,
            "1080p" | "hd1080p" | "fit1080p" => PlayblastQualityChoice::Hd1080p,
            _ => PlayblastQualityChoice::Original,
        };
    } else if let Some(milli) = resumable.scale_milli {
        dlg.quality = if milli <= 300 {
            PlayblastQualityChoice::Quarter25
        } else if milli <= 600 {
            PlayblastQualityChoice::Half50
        } else {
            PlayblastQualityChoice::Original
        };
    }
    if let Some(preset) = resumable.video_preset.as_deref() {
        dlg.video_preset = match preset.to_ascii_lowercase().as_str() {
            "fast" => PlayblastVideoPresetChoice::Fast,
            "high" => PlayblastVideoPresetChoice::High,
            _ => PlayblastVideoPresetChoice::Balanced,
        };
    }
    if let Some(enc) = resumable.encoder.as_deref() {
        dlg.encoder = match enc {
            "libx264" => PlayblastEncoderChoice::Cpu,
            "h264_nvenc" => PlayblastEncoderChoice::Nvenc,
            "h264_amf" => PlayblastEncoderChoice::Amf,
            "h264_qsv" => PlayblastEncoderChoice::Qsv,
            "h264_mf" => PlayblastEncoderChoice::MediaFoundation,
            "h264_videotoolbox" => PlayblastEncoderChoice::VideoToolbox,
            _ => PlayblastEncoderChoice::Auto,
        };
    }
    if let Some(use_camera) = resumable.use_camera {
        dlg.use_camera = use_camera;
    }
    if let Some(include_audio) = resumable.include_audio {
        dlg.include_audio = include_audio;
    }
    if let Some(transparent_bg) = resumable.transparent_bg {
        dlg.transparent_bg = transparent_bg;
    }
}

fn resume_saved_export(app: &mut PhotocraftApp, info: &ExportPreviewInfo, resumable: ResumablePlayblastInfo) {
    let mut dlg = app.ui.timeline.playblast_dialog.clone();
    apply_resumable_settings(&mut dlg, &resumable);
    if let Some(id) = info.doc_id {
        dlg.last_export_by_doc.insert(id, resumable.path.clone());
    }
    dlg.last_export_path = Some(resumable.path.clone());
    dlg.resumable_cache = None;
    dlg.resumable_cache_doc = info.doc_id;
    app.ui.timeline.playblast_dialog = dlg.clone();
    let params = build_playblast_params(&dlg, resumable.from, resumable.to, resumable.path);
    if let Err(e) = execute_playblast_command(app, info.doc_id, params) {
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

fn paint_preview_checkerboard(painter: &egui::Painter, rect: egui::Rect, t: &Tokens) {
    let c0 = t.canvas;
    let c1 = t.card;
    painter.rect_filled(rect, 0.0, c0);
    let cell = 10.0_f32;
    let cols = (rect.width() / cell).ceil() as usize;
    let rows = (rect.height() / cell).ceil() as usize;
    for r in 0..rows {
        for c in 0..cols {
            if (r + c).is_multiple_of(2) {
                continue;
            }
            let x0 = rect.left() + (c as f32) * cell;
            let y0 = rect.top() + (r as f32) * cell;
            let sub = egui::Rect::from_min_max(
                egui::pos2(x0, y0),
                egui::pos2((x0 + cell).min(rect.right()), (y0 + cell).min(rect.bottom())),
            );
            painter.rect_filled(sub, 0.0, c1);
        }
    }
}

fn paint_preview_slot_row(
    painter: &egui::Painter,
    row_rect: egui::Rect,
    slots: [BurnInSlot; 3],
    cfg: &BurnInConfig,
    meta: &BurnInFrameMeta<'_>,
    draw_pills: bool,
    font_size: f32,
) {
    let font = egui::FontId::monospace(font_size);
    let pill_alpha = (cfg.bg_opacity.clamp(0.0, 1.0) * 255.0).round() as u8;
    let pill_bg = Color32::from_black_alpha(pill_alpha);
    let margin_x = 6.0_f32;
    let alignments = [egui::Align2::LEFT_CENTER, egui::Align2::CENTER_CENTER, egui::Align2::RIGHT_CENTER];
    let xs = [row_rect.left() + margin_x, row_rect.center().x, row_rect.right() - margin_x];

    for ((slot, align), x) in slots.into_iter().zip(alignments).zip(xs) {
        let Some(txt) = format_slot_text(slot, cfg, meta) else {
            continue;
        };
        let galley = painter.layout_no_wrap(txt, font.clone(), Color32::WHITE);
        let pos = egui::pos2(x, row_rect.center().y);
        let text_rect = align.anchor_size(pos, galley.size());
        if draw_pills {
            let pill_rect = text_rect.expand2(vec2(5.0, 2.5));
            painter.rect_filled(pill_rect, 3.0, pill_bg);
        }
        painter.galley(text_rect.min, galley, Color32::WHITE);
    }
}

fn draw_burn_in_preview(ui: &mut egui::Ui, t: &Tokens, cfg: &BurnInConfig, info: &ExportPreviewInfo) {
    let cw = info.content_w.max(1) as f32;
    let ch = info.content_h.max(1) as f32;
    let aspect = (cw / ch).clamp(0.5, 2.6);
    let max_w = 340.0_f32;
    let max_h = 180.0_f32;
    let (frame_w, frame_h) = if max_w / aspect <= max_h {
        (max_w, max_w / aspect)
    } else {
        (max_h * aspect, max_h)
    };
    let bar_h = match cfg.size {
        BurnInSize::Small => 18.0_f32,
        BurnInSize::Medium => 22.0_f32,
        BurnInSize::Large => 26.0_f32,
    };
    let font_size = match cfg.size {
        BurnInSize::Small => 9.5_f32,
        BurnInSize::Medium => 10.5_f32,
        BurnInSize::Large => 11.5_f32,
    };
    let has_top = cfg.top_left != BurnInSlot::Off || cfg.top_center != BurnInSlot::Off || cfg.top_right != BurnInSlot::Off;
    let has_bot = cfg.bottom_left != BurnInSlot::Off || cfg.bottom_center != BurnInSlot::Off || cfg.bottom_right != BurnInSlot::Off;
    let is_outside = cfg.placement == BurnInPlacement::OutsideFrame;
    let top_h = if is_outside && has_top { bar_h } else { 0.0 };
    let bot_h = if is_outside && has_bot { bar_h } else { 0.0 };
    let total_h = (frame_h + top_h + bot_h).min(230.0);
    let content_h = (total_h - top_h - bot_h).max(40.0);

    let (outer_rect, _) = ui.allocate_exact_size(vec2(frame_w, total_h), Sense::hover());
    let painter = ui.painter_at(outer_rect);
    let art_rect = egui::Rect::from_min_max(
        egui::pos2(outer_rect.left(), outer_rect.top() + top_h),
        egui::pos2(outer_rect.right(), outer_rect.top() + top_h + content_h),
    );
    paint_preview_checkerboard(&painter, art_rect, t);

    let date_str = today_date_string();
    let meta = BurnInFrameMeta {
        scene_name: &info.stem,
        camera_name: &info.camera_name,
        frame_1based: info.from + 1,
        total_frames: info.duration.max(info.to + 1),
        fps: info.fps,
        content_w: info.content_w.max(1),
        content_h: info.content_h.max(1),
        date_str: &date_str,
    };
    let top_slots = [cfg.top_left, cfg.top_center, cfg.top_right];
    let bot_slots = [cfg.bottom_left, cfg.bottom_center, cfg.bottom_right];

    if is_outside {
        if top_h > 0.0 {
            let top_rect = egui::Rect::from_min_max(outer_rect.min, egui::pos2(outer_rect.right(), art_rect.top()));
            painter.rect_filled(top_rect, 0.0, Color32::BLACK);
            paint_preview_slot_row(&painter, top_rect, top_slots, cfg, &meta, false, font_size);
        }
        if bot_h > 0.0 {
            let bot_rect = egui::Rect::from_min_max(egui::pos2(outer_rect.left(), art_rect.bottom()), outer_rect.max);
            painter.rect_filled(bot_rect, 0.0, Color32::BLACK);
            paint_preview_slot_row(&painter, bot_rect, bot_slots, cfg, &meta, false, font_size);
        }
    } else {
        if has_top {
            let top_rect = egui::Rect::from_min_size(art_rect.min + vec2(0.0, 4.0), vec2(art_rect.width(), bar_h));
            paint_preview_slot_row(&painter, top_rect, top_slots, cfg, &meta, true, font_size);
        }
        if has_bot {
            let bot_rect = egui::Rect::from_min_size(
                egui::pos2(art_rect.left(), art_rect.bottom() - bar_h - 4.0),
                vec2(art_rect.width(), bar_h),
            );
            paint_preview_slot_row(&painter, bot_rect, bot_slots, cfg, &meta, true, font_size);
        }
    }
    painter.rect_stroke(outer_rect, 2.0, egui::Stroke::new(1.0, t.card_border), egui::StrokeKind::Inside);
}

fn draw_burn_in_slot_combo(ui: &mut egui::Ui, id_salt: &str, slot: &mut BurnInSlot) {
    craft_ui::ComboBox::from_id_salt(egui::Id::unique(id_salt))
        .selected_text(tl!(slot.label()))
        .width(125.0)
        .show_ui(ui, |ui| {
            for s in BurnInSlot::ALL {
                ui.selectable_value(slot, s, tl!(s.label()));
            }
        });
}

fn draw_burn_in_slots_grid(ui: &mut egui::Ui, t: &Tokens, cfg: &mut BurnInConfig) {
    egui::Grid::new(egui::Id::unique("playblast-burnin-slots"))
        .num_columns(3)
        .spacing([8.0, 4.0])
        .show(ui, |ui| {
            ui.label(RichText::new(tl!("Top-Left")).size(11.0).color(t.text_dim));
            ui.label(RichText::new(tl!("Top-Center")).size(11.0).color(t.text_dim));
            ui.label(RichText::new(tl!("Top-Right")).size(11.0).color(t.text_dim));
            ui.end_row();
            draw_burn_in_slot_combo(ui, "burnin-tl", &mut cfg.top_left);
            draw_burn_in_slot_combo(ui, "burnin-tc", &mut cfg.top_center);
            draw_burn_in_slot_combo(ui, "burnin-tr", &mut cfg.top_right);
            ui.end_row();

            ui.label(RichText::new(tl!("Bottom-Left")).size(11.0).color(t.text_dim));
            ui.label(RichText::new(tl!("Bottom-Center")).size(11.0).color(t.text_dim));
            ui.label(RichText::new(tl!("Bottom-Right")).size(11.0).color(t.text_dim));
            ui.end_row();
            draw_burn_in_slot_combo(ui, "burnin-bl", &mut cfg.bottom_left);
            draw_burn_in_slot_combo(ui, "burnin-bc", &mut cfg.bottom_center);
            draw_burn_in_slot_combo(ui, "burnin-br", &mut cfg.bottom_right);
            ui.end_row();
        });
}

fn show_burn_in_modal(ctx: &egui::Context, t: &Tokens, dlg: &mut PlayblastDialogState, info: &ExportPreviewInfo) {
    if !dlg.burn_in_modal_open {
        return;
    }
    if ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape)) {
        dlg.burn_in_modal_open = false;
        return;
    }
    let mut done_clicked = false;
    egui::Modal::new(egui::Id::unique("playblast-burn-in-modal"))
        .backdrop_color(Color32::from_black_alpha(48))
        .show(ctx, |ui| {
            ui.set_width(430.0);
            ui.label(RichText::new(tl!("Configure Burn-In Overlay")).font(crate::theme::semibold(15.0)));
            ui.add_space(6.0);
            crate::widgets::hairline(ui);
            ui.add_space(6.0);

            ui.horizontal(|ui| {
                ui.label(RichText::new(tl!("Presets:")).size(11.5).color(t.text_dim));
                for (lbl, preset) in [
                    ("Studio Review", BurnInPreset::StudioReview),
                    ("Client Clean", BurnInPreset::ClientClean),
                    ("Frame Counter Only", BurnInPreset::FrameCounterOnly),
                ] {
                    if ui.button(tl!(lbl)).clicked() {
                        let prev_note = dlg.burn_in.custom_note.clone();
                        dlg.burn_in = BurnInConfig::from_preset(preset);
                        dlg.burn_in.custom_note = prev_note;
                    }
                }
            });

            ui.add_space(6.0);
            ui.vertical_centered(|ui| {
                draw_burn_in_preview(ui, t, &dlg.burn_in, info);
            });
            ui.add_space(8.0);

            egui::Grid::new(egui::Id::unique("playblast-burnin-opts"))
                .num_columns(2)
                .spacing([10.0, 6.0])
                .show(ui, |ui| {
                    ui.label(RichText::new(tl!("Placement")).color(t.text_dim));
                    ui.horizontal(|ui| {
                        ui.selectable_value(
                            &mut dlg.burn_in.placement,
                            BurnInPlacement::OutsideFrame,
                            tl!(BurnInPlacement::OutsideFrame.label()),
                        );
                        ui.selectable_value(
                            &mut dlg.burn_in.placement,
                            BurnInPlacement::Overlay,
                            tl!(BurnInPlacement::Overlay.label()),
                        );
                    });
                    ui.end_row();

                    ui.label(RichText::new(tl!("Size")).color(t.text_dim));
                    ui.horizontal(|ui| {
                        for sz in BurnInSize::ALL {
                            ui.selectable_value(&mut dlg.burn_in.size, sz, tl!(sz.label()));
                        }
                    });
                    ui.end_row();

                    let op_lbl = ui.label(RichText::new(tl!("Backdrop Opacity")).color(t.text_dim));
                    let mut pct = (dlg.burn_in.bg_opacity.clamp(0.0, 1.0) * 100.0).round();
                    let resp = ui
                        .add(egui::Slider::new(&mut pct, 0.0..=100.0).suffix("%"))
                        .labelled_by(op_lbl.id);
                    if resp.changed() {
                        dlg.burn_in.bg_opacity = (pct / 100.0).clamp(0.0, 1.0);
                    }
                    ui.end_row();

                    let note_lbl = ui.label(RichText::new(tl!("Custom Note")).color(t.text_dim));
                    ui.add(
                        egui::TextEdit::singleline(&mut dlg.burn_in.custom_note)
                            .id(egui::Id::unique("playblast-burnin-note"))
                            .desired_width(250.0)
                            .char_limit(96)
                            .hint_text(tl!("Optional note (blank = FPS)")),
                    )
                    .labelled_by(note_lbl.id);
                    ui.end_row();
                });

            ui.add_space(8.0);
            draw_burn_in_slots_grid(ui, t, &mut dlg.burn_in);
            ui.add_space(10.0);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if crate::widgets::primary_button(ui, tl!("Done"), 95.0).clicked() {
                    done_clicked = true;
                }
            });
        });
    if done_clicked {
        dlg.burn_in_modal_open = false;
    }
}

/// Renders the Playblast export dialog and fallback notice modal when open.
pub fn show_dialogs(app: &mut PhotocraftApp, ctx: &egui::Context) {
    let t = Tokens::get(ctx);
    if app.ui.timeline.playblast_dialog.open {
        let mut dlg = app.ui.timeline.playblast_dialog.clone();
        let info = gather_preview_info(app, &mut dlg);
        if dlg.cached_ffmpeg.is_none() {
            dlg.refresh_ffmpeg_cache(&info.configured_ffmpeg);
        }
        if dlg.resumable_cache_doc != info.doc_id {
            dlg.resumable_cache = None;
            dlg.resumable_cache_doc = info.doc_id;
        }
        if info.running_job.is_none() && dlg.resumable_cache.is_none() {
            dlg.refresh_resumable_cache(info.doc_id, &info.stem);
        }
        let resolved_ffmpeg = dlg.cached_ffmpeg.as_ref().and_then(|c| c.as_deref()).map(str::to_string);
        let mut actions = DialogActions::default();

        crate::analysis_ui::panel_window(app, ctx, "timeline-playblast", tl!("Export Playblast"), vec2(0.0, 220.0), 440.0, |ui| {
            draw_dialog_contents(ui, &t, &mut dlg, &info, resolved_ffmpeg.as_deref(), &mut actions);
        });

        show_burn_in_modal(ctx, &t, &mut dlg, &info);

        if actions.close {
            dlg.open = false;
            dlg.burn_in_modal_open = false;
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
            app.ui.timeline.playblast_dialog.resumable_cache = None;
        }
        if let Some(discard_path) = actions.discard_resumable {
            discard_resumable_export(std::path::Path::new(&discard_path), &info.stem);
            app.ui.timeline.playblast_dialog.resumable_cache = Some(None);
        }
        if let Some(resumable) = actions.resume_export {
            resume_saved_export(app, &info, resumable);
        }
        if actions.start_export {
            let dlg_now = app.ui.timeline.playblast_dialog.clone();
            let has_ffmpeg = dlg_now.cached_ffmpeg.as_ref().is_some_and(Option::is_some);
            launch_export_picker(app, &dlg_now, &info, has_ffmpeg);
        }
    }
    show_fallback_modal(app, ctx, &t);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_all_four_playblast_ranges_and_selection_fallback() {
        let base = RangeResolveInput {
            duration: 48,
            work_start: 10,
            work_end: 30,
            selection_bounds: Some((14, 23)),
            custom_from_1: 5,
            custom_to_1: 12,
        };

        let wa = resolve_playblast_range(PlayblastRangeChoice::WorkArea, base);
        assert_eq!((wa.from, wa.to), (10, 29));
        assert!(wa.work_cropped);
        assert!(!wa.selection_missing);

        let sel = resolve_playblast_range(PlayblastRangeChoice::SelectedFrames, base);
        assert_eq!((sel.from, sel.to), (14, 23));
        assert_eq!(sel.effective, PlayblastRangeChoice::SelectedFrames);
        assert!(!sel.selection_missing);

        let no_sel = resolve_playblast_range(PlayblastRangeChoice::SelectedFrames, RangeResolveInput { selection_bounds: None, ..base });
        assert_eq!((no_sel.from, no_sel.to), (10, 29));
        assert_eq!(no_sel.effective, PlayblastRangeChoice::WorkArea);
        assert!(no_sel.selection_missing);

        let custom = resolve_playblast_range(
            PlayblastRangeChoice::CustomRange,
            RangeResolveInput { custom_from_1: 40, custom_to_1: 12, ..base },
        );
        assert_eq!((custom.from, custom.to), (39, 39));

        let full = resolve_playblast_range(PlayblastRangeChoice::FullScene, base);
        assert_eq!((full.from, full.to), (0, 47));
    }

    #[test]
    fn summary_uses_1_based_frame_numbers_and_open_for_selection_sets_bounds() {
        assert_eq!(
            format_frames_summary(0, 23, PlayblastRangeChoice::FullScene, false),
            "Frames 1..=24 (24 frames)"
        );
        assert_eq!(
            format_frames_summary(9, 19, PlayblastRangeChoice::WorkArea, true),
            "Frames 10..=20 (11 frames) [Work Area]"
        );
        assert_eq!(
            format_frames_summary(14, 43, PlayblastRangeChoice::SelectedFrames, false),
            "Frames 15..=44 (30 frames) [Selected Frames]"
        );

        let mut dlg = PlayblastDialogState::default();
        dlg.open_for_selection("", 4, 15);
        assert!(dlg.open);
        assert_eq!(dlg.range, PlayblastRangeChoice::SelectedFrames);
        assert_eq!((dlg.custom_from_1, dlg.custom_to_1), (5, 16));
    }

    #[test]
    fn playblast_dialog_state_persists_user_choices_and_skips_transient_fields() {
        let mut dlg = PlayblastDialogState {
            open: true,
            format: PlayblastFormatChoice::Mov,
            quality: PlayblastQualityChoice::Hd1080p,
            video_preset: PlayblastVideoPresetChoice::High,
            encoder: PlayblastEncoderChoice::Nvenc,
            range: PlayblastRangeChoice::CustomRange,
            custom_from_1: 12,
            custom_to_1: 24,
            use_camera: false,
            include_audio: false,
            transparent_bg: true,
            burn_in: BurnInConfig::default(),
            burn_in_modal_open: true,
            sprite_sheet: SpriteSheetConfig::default(),
            sprite_preview_cache: None,
            last_export_path: Some("C:/renders/shot01.mp4".into()),
            ffmpeg_input: "C:/ffmpeg/bin/ffmpeg.exe".into(),
            cached_ffmpeg: Some(Some("C:/ffmpeg/bin/ffmpeg.exe".into())),
            resumable_cache: Some(None),
            resumable_cache_doc: Some(photocraft_doc::DocId(7)),
            last_export_by_doc: std::collections::HashMap::from([(photocraft_doc::DocId(7), "C:/renders/shot01.mp4".into())]),
        };
        let raw = serde_json::to_string(&dlg).unwrap();
        let restored: PlayblastDialogState = serde_json::from_str(&raw).unwrap();
        assert_eq!(restored.format, PlayblastFormatChoice::Mov);
        assert_eq!(restored.quality, PlayblastQualityChoice::Hd1080p);
        assert_eq!(restored.video_preset, PlayblastVideoPresetChoice::High);
        assert_eq!(restored.encoder, PlayblastEncoderChoice::Nvenc);
        assert_eq!(restored.range, PlayblastRangeChoice::CustomRange);
        assert!(!restored.use_camera);
        assert!(!restored.include_audio);
        assert!(restored.transparent_bg);
        assert_eq!(restored.last_export_path.as_deref(), Some("C:/renders/shot01.mp4"));
        assert!(!restored.open);
        assert!(restored.ffmpeg_input.is_empty());
        assert!(restored.cached_ffmpeg.is_none());
        assert!(restored.resumable_cache.is_none());
        assert!(restored.resumable_cache_doc.is_none());
        assert!(restored.last_export_by_doc.is_empty());
        assert_eq!((restored.custom_from_1, restored.custom_to_1), (1, 1));
        dlg.open = false;

        for enc in [PlayblastEncoderChoice::MediaFoundation, PlayblastEncoderChoice::VideoToolbox] {
            let enc_json = serde_json::to_string(&enc).unwrap();
            let back: PlayblastEncoderChoice = serde_json::from_str(&enc_json).unwrap();
            assert_eq!(back, enc);
        }
    }

    #[test]
    fn playblast_status_shows_resumed_chunks_when_nonzero() {
        let resumed = json!({
            "encoderUsed": "h264_nvenc",
            "chunked": true,
            "resumedChunks": 3,
            "totalChunks": 10
        });
        assert_eq!(
            format_playblast_status(&resumed, 2500, "shot.mp4"),
            "Exported playblast (2500 frames, h264_nvenc, resumed 3/10 chunks) to shot.mp4"
        );

        let fresh = json!({
            "encoderUsed": "libx264",
            "chunked": true,
            "resumedChunks": 0,
            "totalChunks": 4
        });
        assert_eq!(
            format_playblast_status(&fresh, 1000, "shot.mp4"),
            "Exported playblast (1000 frames, libx264) to shot.mp4"
        );
    }

    #[test]
    fn playblast_dialog_state_round_trips_burn_in_alpha_and_sprite_sheet_options() {
        let mut burn_in = BurnInConfig::from_preset(BurnInPreset::StudioReview);
        burn_in.custom_note = "Client Pass 03".into();
        let dlg = PlayblastDialogState {
            format: PlayblastFormatChoice::MovProRes4444,
            transparent_bg: true,
            burn_in,
            burn_in_modal_open: true,
            sprite_sheet: SpriteSheetConfig {
                layout: SpriteSheetLayout::FixedColumns(6),
                trim_transparent: true,
                padding_px: 4,
                deduplicate: true,
                merge_holds: true,
                json_format: SpriteSheetJsonFormat::Unity,
                pivot: SpriteSheetPivotPreset::BottomCenter,
            },
            ..PlayblastDialogState::default()
        };

        let raw = serde_json::to_string(&dlg).expect("serialize");
        let restored: PlayblastDialogState = serde_json::from_str(&raw).expect("deserialize");
        assert_eq!(restored.format, PlayblastFormatChoice::MovProRes4444);
        assert!(restored.transparent_bg);
        assert!(restored.burn_in.enabled);
        assert_eq!(restored.burn_in.custom_note, "Client Pass 03");
        assert!(!restored.burn_in_modal_open, "transient modal flag must be skipped on serde");
        assert_eq!(restored.sprite_sheet.layout, SpriteSheetLayout::FixedColumns(6));
        assert_eq!(restored.sprite_sheet.json_format, SpriteSheetJsonFormat::Unity);
        assert_eq!(restored.sprite_sheet.pivot, SpriteSheetPivotPreset::BottomCenter);

        // 1. MovProRes4444 + Burn-In payload
        let prores_params = build_playblast_params(&restored, 0, 23, "shot_alpha.mov".into());
        assert_eq!(prores_params["format"], "mov_prores4444");
        assert_eq!(prores_params["transparentBackground"], true);
        assert!(prores_params.get("encoder").is_none());
        assert_eq!(prores_params["burnIn"]["enabled"], true);
        assert_eq!(prores_params["burnIn"]["customNote"], "Client Pass 03");
        assert!(prores_params.get("spriteSheet").is_none());

        // 2. WebmVp9Alpha payload keeps videoPreset and transparentBackground
        let mut webm_dlg = restored.clone();
        webm_dlg.format = PlayblastFormatChoice::WebmVp9Alpha;
        webm_dlg.video_preset = PlayblastVideoPresetChoice::High;
        let webm_params = build_playblast_params(&webm_dlg, 0, 11, "shot_alpha.webm".into());
        assert_eq!(webm_params["format"], "webm_vp9");
        assert_eq!(webm_params["transparentBackground"], true);
        assert_eq!(webm_params["videoPreset"], "high");
        assert!(webm_params.get("encoder").is_none());
        assert_eq!(webm_params["burnIn"]["enabled"], true);

        // 3. SpriteSheet payload omits burnIn and audio, includes spriteSheet config
        let mut ss_dlg = restored;
        ss_dlg.format = PlayblastFormatChoice::SpriteSheet;
        let ss_params = build_playblast_params(&ss_dlg, 0, 23, "hero_sheet.png".into());
        assert_eq!(ss_params["format"], "spritesheet");
        assert_eq!(ss_params["includeAudio"], false);
        assert_eq!(ss_params["transparentBackground"], true);
        assert!(ss_params.get("burnIn").is_none());
        assert_eq!(ss_params["spriteSheet"]["jsonFormat"], "unity");
        assert_eq!(ss_params["spriteSheet"]["paddingPx"], 4);
    }

    #[test]
    fn sprite_preview_cache_hits_on_unchanged_revision_and_invalidates_on_change() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        let mut dlg = PlayblastDialogState {
            format: PlayblastFormatChoice::SpriteSheet,
            range: PlayblastRangeChoice::FullScene,
            ..PlayblastDialogState::default()
        };

        // No active doc -> cache stays empty.
        let no_doc_info = gather_preview_info(&app, &mut dlg);
        assert!(no_doc_info.sprite_preview.is_none());
        assert!(dlg.sprite_preview_cache.is_none());

        app.session.execute("file.new", json!({"width": 32, "height": 32, "background": "transparent"})).unwrap();
        app.session.execute("timeline.create", json!({"duration": 4, "fps": 24.0})).unwrap();
        app.session.execute("layer.videoLayers.newBlankVideoLayer", json!({})).unwrap();

        let info1 = gather_preview_info(&app, &mut dlg);
        let pv1 = info1.sprite_preview.expect("sprite preview");
        assert!(dlg.sprite_preview_cache.is_some());
        let first_key = dlg.sprite_preview_cache.as_ref().unwrap().0.clone();

        // Inject a sentinel preview under the same key to prove O(1) cache hit without recomputing.
        let sentinel = SpriteSheetPreview { est_width: 7777, ..pv1 };
        dlg.sprite_preview_cache = Some((first_key.clone(), sentinel));
        let info2 = gather_preview_info(&app, &mut dlg);
        assert_eq!(info2.sprite_preview, Some(sentinel), "unchanged key must reuse cached SpriteSheetPreview");

        // Changing sprite_sheet config invalidates the cache and recomputes.
        dlg.sprite_sheet.padding_px = 8;
        let info3 = gather_preview_info(&app, &mut dlg);
        assert_ne!(info3.sprite_preview, Some(sentinel), "config change must invalidate cache");
        assert_eq!(dlg.sprite_preview_cache.as_ref().unwrap().0.config.padding_px, 8);

        // Bumping document revision invalidates the cache and recomputes.
        let key_after_cfg = dlg.sprite_preview_cache.as_ref().unwrap().0.clone();
        dlg.sprite_preview_cache = Some((key_after_cfg, sentinel));
        app.session.execute("animation.insertCel", json!({"frame": 1})).unwrap();
        let info4 = gather_preview_info(&app, &mut dlg);
        assert_ne!(info4.sprite_preview, Some(sentinel), "revision change must invalidate cache");
        assert_eq!(dlg.sprite_preview_cache.as_ref().unwrap().0.revision, app.session.active().unwrap().revision);
    }

    #[test]
    fn sprite_sheet_merge_holds_duration_custom_pivot_and_burn_in_preview_dims() {
        // 1) Custom pivot + merge_holds round-trip cleanly in PlayblastDialogState and params.
        let dlg = PlayblastDialogState {
            format: PlayblastFormatChoice::SpriteSheet,
            sprite_sheet: SpriteSheetConfig {
                merge_holds: true,
                pivot: SpriteSheetPivotPreset::Custom([0.25, 0.75]),
                ..SpriteSheetConfig::default()
            },
            ..PlayblastDialogState::default()
        };
        let encoded = serde_json::to_string(&dlg).expect("serialize");
        let restored: PlayblastDialogState = serde_json::from_str(&encoded).expect("deserialize");
        assert!(restored.sprite_sheet.merge_holds);
        assert_eq!(restored.sprite_sheet.pivot, SpriteSheetPivotPreset::Custom([0.25, 0.75]));
        let params = build_playblast_params(&restored, 0, 5, "sheet.png".into());
        assert_eq!(params["spriteSheet"]["mergeHolds"], true);
        assert_eq!(params["spriteSheet"]["pivot"], json!({ "custom": [0.25, 0.75] }));

        // 2) Burn-In preview preserves 512x512 and 1280x720 without clamping up to 1920x1080.
        for (w, h, expected_label) in [(512u32, 512u32, "512x512"), (1280u32, 720u32, "1280x720")] {
            let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
            app.session.execute("file.new", json!({"width": w, "height": h, "background": "transparent"})).unwrap();
            app.session.execute("timeline.create", json!({"duration": 4, "fps": 24.0})).unwrap();
            let mut bdlg = PlayblastDialogState {
                format: PlayblastFormatChoice::PngSequence,
                quality: PlayblastQualityChoice::Original,
                burn_in: BurnInConfig {
                    enabled: true,
                    top_left: BurnInSlot::Resolution,
                    ..BurnInConfig::default()
                },
                ..PlayblastDialogState::default()
            };
            let info = gather_preview_info(&app, &mut bdlg);
            assert_eq!((info.content_w, info.content_h), (w, h));

            let ctx = egui::Context::default();
            PhotocraftApp::setup_context(&ctx, crate::theme::ThemeKind::ALL[0]);
            let t = Tokens::get(&ctx);
            let out = ctx.run_ui(egui::RawInput::default(), |ui| {
                egui::CentralPanel::default().show(ui, |ui| {
                    draw_burn_in_preview(ui, &t, &bdlg.burn_in, &info);
                });
            });
            let mut texts = Vec::new();
            fn collect_text(shape: &egui::Shape, out: &mut Vec<String>) {
                match shape {
                    egui::Shape::Text(t) => out.push(t.galley.text().to_owned()),
                    egui::Shape::Vec(v) => v.iter().for_each(|s| collect_text(s, out)),
                    _ => {}
                }
            }
            for c in &out.shapes {
                collect_text(&c.shape, &mut texts);
            }
            assert!(
                texts.iter().any(|s| s.contains(expected_label)),
                "Burn-In preview must render actual resolution {expected_label}, got {texts:?}"
            );
        }
    }
}
