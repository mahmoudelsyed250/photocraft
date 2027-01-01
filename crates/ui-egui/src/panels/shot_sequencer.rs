//! Shot Sequencer: Multi-shot `.pcseq` assembly window with live disk-proxy playback,
//! FPS normalization, non-destructive trim/hold/transitions, storyboard strip, and drag-and-drop.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};

use egui::{Color32, CornerRadius, Rect, RichText, Sense, Stroke, StrokeKind, TextureOptions, pos2, vec2};
use photocraft_doc::{AudioAsset, AudioTimeline, LabelColor};
use photocraft_engine::jobs::JobCtx;
use photocraft_engine::playblast_cmds::{BurnInPlacement, PlayblastVideoPreset, VideoEncoderChoice};
use photocraft_engine::shot_sequencer::{
    FadeKind, MasterAudioSpec, SequenceFrameEval, SequencerHistory, SequencerProxyManager, ShotClip,
    ShotFileFingerprint, ShotOutputSpan, ShotProxyEvent, ShotProxyStatus, ShotSequenceProject, ShotTransition,
    blend_transition_rgba8, compute_proxy_dims, compute_shot_spans, create_blank_shot_file,
    evaluate_sequence_frame, format_timecode, load_proxy_frame_rgba8, load_proxy_thumb_rgba8,
    natural_sort_paths, stat_shot_file, total_output_frames,
};
use photocraft_engine::shot_sequencer_export::{
    SequenceExportConfig, SequenceExportMode, SequenceExportProgress, SequenceExportResult,
    SequenceVideoFormat, build_sequence_audio_timeline, decode_master_audio_file, run_sequence_export,
};
use serde_json::json;

use crate::PhotocraftApp;
use crate::file_dialog::{FileDialogAnswer, FileDialogRequest};
use crate::theme::Tokens;

const FRAME_LRU_CAP: usize = 24;
const CARD_W: f32 = 136.0;
const CARD_H: f32 = 94.0;
const EDGE_HANDLE_W: f32 = 8.0;
const POLL_INTERVAL_SEC: f64 = 1.5;

type FrameCacheEntry = (PathBuf, usize, u32, u32, Vec<u8>);
type PreviewUploadKey = (Option<PathBuf>, usize, Option<PathBuf>, usize, u16, u8, u16);
type MasterAudioLoadResult = Result<(PathBuf, Arc<AudioAsset>), String>;
type SequenceAudioMixKey = (u64, usize, u64);

enum SequenceExportMsg {
    Progress(SequenceExportProgress),
    Finished(Result<SequenceExportResult, String>),
}

struct SequenceExportWorker {
    cancel: Arc<AtomicBool>,
    job_ctx: JobCtx,
    rx: mpsc::Receiver<SequenceExportMsg>,
    progress: SequenceExportProgress,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ClockTick {
    None,
    StoppedAtEnd,
    WrappedToStart,
}

/// Transient non-serializable runtime caches and background proxy worker handle.
struct SequencerRuntime {
    proxy_mgr: Option<SequencerProxyManager>,
    frame_lru: VecDeque<FrameCacheEntry>,
    preview_tex: Option<egui::TextureHandle>,
    last_preview_key: Option<PreviewUploadKey>,
    thumb_tex: HashMap<u64, (PathBuf, egui::TextureHandle)>,
    master_audio_asset: Option<(PathBuf, Arc<AudioAsset>)>,
    master_audio_loading: Option<mpsc::Receiver<MasterAudioLoadResult>>,
    shot_audios: HashMap<u64, (ShotFileFingerprint, Arc<AudioTimeline>)>,
    shot_has_audio: HashMap<u64, bool>,
    shot_audio_epoch: u64,
    cached_mix: Option<(SequenceAudioMixKey, Arc<AudioTimeline>)>,
    export_worker: Option<SequenceExportWorker>,
}

impl Default for SequencerRuntime {
    fn default() -> Self {
        Self {
            proxy_mgr: None,
            frame_lru: VecDeque::with_capacity(FRAME_LRU_CAP),
            preview_tex: None,
            last_preview_key: None,
            thumb_tex: HashMap::new(),
            master_audio_asset: None,
            master_audio_loading: None,
            shot_audios: HashMap::new(),
            shot_has_audio: HashMap::new(),
            shot_audio_epoch: 0,
            cached_mix: None,
            export_worker: None,
        }
    }
}

impl Clone for SequencerRuntime {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl std::fmt::Debug for SequencerRuntime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SequencerRuntime")
            .field("frame_lru_len", &self.frame_lru.len())
            .field("thumb_tex_len", &self.thumb_tex.len())
            .finish()
    }
}

impl PartialEq for SequencerRuntime {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct TrimEdgeDrag {
    clip_id: u64,
    is_left: bool,
    orig_in: usize,
    orig_out: usize,
    start_x: f32,
    cur_in: usize,
    cur_out: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ReorderCardDrag {
    clip_id: u64,
    from_idx: usize,
    target_idx: usize,
}

/// Persistent UI state for the Shot Sequencer window stored on [`crate::timeline_ui::TimelineUi`].
#[derive(Clone, Debug, PartialEq)]
pub struct ShotSequencerUiState {
    pub open: bool,
    pub project: ShotSequenceProject,
    pub history: SequencerHistory,
    pub seq_path: Option<PathBuf>,
    pub selected_clip_id: Option<u64>,
    pub playhead_frame: usize,
    pub playing: bool,
    pub loop_playback: bool,
    pub play_accum_sec: f64,
    pub status_hint: Option<(String, bool)>,
    pub proxy_status: HashMap<u64, ShotProxyStatus>,
    pub last_fingerprints: HashMap<u64, ShotFileFingerprint>,
    pub last_poll_time: f64,
    pub last_sequencer_rect: Option<Rect>,
    pub last_sequencer_layer: Option<egui::LayerId>,
    pub last_sequencer_frame: u64,
    pub export_modal_open: bool,
    pub export_cfg: SequenceExportConfig,
    pub export_summary: Option<(String, bool)>,
    trim_drag: Option<TrimEdgeDrag>,
    reorder_drag: Option<ReorderCardDrag>,
    runtime: SequencerRuntime,
}

impl Default for ShotSequencerUiState {
    fn default() -> Self {
        Self {
            open: false,
            project: ShotSequenceProject::default(),
            history: SequencerHistory::new(),
            seq_path: None,
            selected_clip_id: None,
            playhead_frame: 0,
            playing: false,
            loop_playback: true,
            play_accum_sec: 0.0,
            status_hint: None,
            proxy_status: HashMap::new(),
            last_fingerprints: HashMap::new(),
            last_poll_time: 0.0,
            last_sequencer_rect: None,
            last_sequencer_layer: None,
            last_sequencer_frame: 0,
            export_modal_open: false,
            export_cfg: SequenceExportConfig::default(),
            export_summary: None,
            trim_drag: None,
            reorder_drag: None,
            runtime: SequencerRuntime::default(),
        }
    }
}

impl ShotSequencerUiState {
    /// Total output frames of the current sequence.
    pub fn total_frames(&self) -> usize {
        total_output_frames(&self.project)
    }

    /// Formats `MM:SS.FF · N frames @ FPS` readout for the top bar.
    pub fn formatted_total_duration(&self) -> String {
        let total = self.total_frames();
        let fps = self.project.output_fps;
        let tc = format_timecode(total, fps);
        let fps_txt = format_fps_compact(fps);
        format!("{tc} \u{00B7} {total} frames @ {fps_txt}fps")
    }

    /// Clamps `playhead_frame` into `0..total_frames()`, stopping playback if empty.
    pub fn clamp_playhead(&mut self) {
        let total = self.total_frames();
        if total == 0 {
            self.playhead_frame = 0;
            self.playing = false;
            self.play_accum_sec = 0.0;
        } else if self.playhead_frame >= total {
            self.playhead_frame = total - 1;
        }
    }

    /// Returns the last painted window rect when rendered within the last 2 frames.
    pub fn fresh_sequencer_rect(&self, cur_frame: u64) -> Option<Rect> {
        (self.open && cur_frame.saturating_sub(self.last_sequencer_frame) <= 2)
            .then_some(self.last_sequencer_rect)
            .flatten()
    }

    /// Display title for the top bar (`Untitled.pcseq*` or `<file.pcseq>*`).
    pub fn title_label(&self) -> String {
        let name = self
            .seq_path
            .as_deref()
            .and_then(Path::file_name)
            .map(|n| n.to_string_lossy().into_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "Untitled.pcseq".into());
        if self.history.is_dirty() { format!("{name}*") } else { name }
    }

    /// Returns `true` when at least one background proxy job is queued or rendering.
    pub fn has_active_proxy_jobs(&self) -> bool {
        self.proxy_status
            .values()
            .any(|s| matches!(s, ShotProxyStatus::Queued | ShotProxyStatus::Building { .. }))
    }

    /// Returns `true` when any background task (proxy, master audio decode, or export) is active.
    pub fn has_active_background_work(&self) -> bool {
        self.has_active_proxy_jobs()
            || self.runtime.master_audio_loading.is_some()
            || self.runtime.export_worker.is_some()
    }

    /// Returns `true` if `clip_id` has been probed as containing audible audio tracks.
    pub fn shot_has_audio(&self, clip_id: u64) -> bool {
        self.runtime.shot_has_audio.get(&clip_id).copied().unwrap_or(false)
            || self.runtime.shot_audios.contains_key(&clip_id)
    }

    fn ensure_proxy_mgr(&mut self) -> &SequencerProxyManager {
        self.runtime.proxy_mgr.get_or_insert_with(SequencerProxyManager::new)
    }

    /// Rebuilds or reuses the cached composite [`AudioTimeline`] for live synchronized playback.
    pub fn ensure_cached_audio_mix(&mut self) -> Arc<AudioTimeline> {
        let master_ptr = self
            .runtime
            .master_audio_asset
            .as_ref()
            .map_or(0usize, |(_, a)| Arc::as_ptr(a) as usize);
        let key: SequenceAudioMixKey = (self.history.revision, master_ptr, self.runtime.shot_audio_epoch);
        if let Some((cached_key, mix)) = &self.runtime.cached_mix
            && *cached_key == key
        {
            return Arc::clone(mix);
        }
        let shot_map: HashMap<u64, Arc<AudioTimeline>> = self
            .runtime
            .shot_audios
            .iter()
            .map(|(&id, (_, tl))| (id, Arc::clone(tl)))
            .collect();
        let master_ref = self.runtime.master_audio_asset.as_ref().map(|(_, a)| a);
        let mix = Arc::new(build_sequence_audio_timeline(&self.project, master_ref, &shot_map));
        self.runtime.cached_mix = Some((key, Arc::clone(&mix)));
        mix
    }

    fn sync_master_audio_runtime(&mut self) {
        let Some(ma) = self.project.master_audio.as_ref().filter(|m| !m.path.is_empty()) else {
            self.runtime.master_audio_asset = None;
            self.runtime.master_audio_loading = None;
            self.runtime.cached_mix = None;
            return;
        };
        let abs = self.project.resolve_shot_path(self.seq_path.as_deref(), &ma.path);
        if self.runtime.master_audio_asset.as_ref().is_some_and(|(p, _)| *p == abs) {
            return;
        }
        if abs.is_file() {
            self.start_loading_master_audio(abs);
        } else {
            self.runtime.master_audio_asset = None;
            self.runtime.master_audio_loading = None;
            self.runtime.cached_mix = None;
        }
    }

    fn start_loading_master_audio(&mut self, abs_path: PathBuf) {
        self.runtime.master_audio_asset = None;
        self.runtime.cached_mix = None;
        let (tx, rx) = mpsc::channel::<MasterAudioLoadResult>();
        let spawn_path = abs_path.clone();
        let _ = std::thread::Builder::new().name("pc-seq-master-audio".into()).spawn(move || {
            let res = decode_master_audio_file(&spawn_path)
                .map(|asset| (spawn_path, asset))
                .map_err(|e| e.to_string());
            let _ = tx.send(res);
        });
        self.runtime.master_audio_loading = Some(rx);
    }

    fn drain_master_audio_load(&mut self) -> bool {
        let msg = match &self.runtime.master_audio_loading {
            Some(rx) => match rx.try_recv() {
                Ok(res) => Some(res),
                Err(mpsc::TryRecvError::Empty) => None,
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.runtime.master_audio_loading = None;
                    None
                }
            },
            None => None,
        };
        let Some(res) = msg else { return false };
        self.runtime.master_audio_loading = None;
        match res {
            Ok((path, asset)) => {
                let name = asset.name.clone();
                self.runtime.master_audio_asset = Some((path, asset));
                self.runtime.cached_mix = None;
                self.status_hint = Some((format!("Loaded master audio: {name}"), false));
                true
            }
            Err(err) => {
                self.status_hint = Some((err, true));
                false
            }
        }
    }

    fn drain_export_worker(&mut self) {
        let mut finished: Option<Result<SequenceExportResult, String>> = None;
        if let Some(worker) = &mut self.runtime.export_worker {
            while let Ok(msg) = worker.rx.try_recv() {
                match msg {
                    SequenceExportMsg::Progress(p) => worker.progress = p,
                    SequenceExportMsg::Finished(res) => finished = Some(res),
                }
            }
            let ctx_frac = worker.job_ctx.fraction();
            if ctx_frac > worker.progress.fraction {
                worker.progress.fraction = ctx_frac;
                let msg = worker.job_ctx.message();
                if !msg.is_empty() {
                    worker.progress.stage = msg;
                }
            }
        }
        let Some(res) = finished else { return };
        self.runtime.export_worker = None;
        match res {
            Ok(done) => {
                let target_name = done
                    .outputs
                    .first()
                    .and_then(|p| {
                        if done.outputs.len() > 1 {
                            p.parent().and_then(Path::file_name)
                        } else {
                            p.file_name()
                        }
                    })
                    .map(|n| n.to_string_lossy().into_owned())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| "output".into());
                let total_shots = done.shots_rendered.saturating_add(done.shots_reused_from_cache);
                let msg = format!(
                    "Exported {total_shots} shots ({} cached, {} rendered) -> {target_name}",
                    done.shots_reused_from_cache, done.shots_rendered
                );
                self.export_summary = Some((msg.clone(), false));
                self.status_hint = Some((msg, false));
            }
            Err(err) => {
                self.export_summary = Some((err.clone(), true));
                self.status_hint = Some((err, true));
            }
        }
    }

    /// Resets to an empty sequence project.
    pub fn reset_new(&mut self) {
        self.project = ShotSequenceProject::default();
        self.history.clear();
        self.seq_path = None;
        self.selected_clip_id = None;
        self.playhead_frame = 0;
        self.playing = false;
        self.play_accum_sec = 0.0;
        self.proxy_status.clear();
        self.last_fingerprints.clear();
        self.trim_drag = None;
        self.reorder_drag = None;
        self.export_summary = None;
        self.runtime.frame_lru.clear();
        self.runtime.last_preview_key = None;
        self.runtime.thumb_tex.clear();
        self.runtime.master_audio_asset = None;
        self.runtime.master_audio_loading = None;
        self.runtime.shot_audios.clear();
        self.runtime.shot_has_audio.clear();
        self.runtime.shot_audio_epoch = 0;
        self.runtime.cached_mix = None;
        self.status_hint = None;
    }

    /// Loads a `.pcseq` sequence from disk and enqueues proxies for all existing shots.
    pub fn load_sequence_path(&mut self, path: &Path) -> Result<(), String> {
        let loaded = ShotSequenceProject::load_from_path(path).map_err(|e| e.to_string())?;
        self.project = loaded;
        self.history.clear();
        self.seq_path = Some(path.to_path_buf());
        self.selected_clip_id = self.project.shots.first().map(|s| s.id);
        self.playhead_frame = 0;
        self.playing = false;
        self.play_accum_sec = 0.0;
        self.proxy_status.clear();
        self.last_fingerprints.clear();
        self.export_summary = None;
        self.runtime.frame_lru.clear();
        self.runtime.last_preview_key = None;
        self.runtime.thumb_tex.clear();
        self.runtime.master_audio_asset = None;
        self.runtime.master_audio_loading = None;
        self.runtime.shot_audios.clear();
        self.runtime.shot_has_audio.clear();
        self.runtime.shot_audio_epoch = 0;
        self.runtime.cached_mix = None;
        self.status_hint = Some((format!("Loaded {}", path.file_name().map_or_else(|| "sequence".into(), |n| n.to_string_lossy().into_owned())), false));
        if let Some(ma) = &self.project.master_audio
            && !ma.path.is_empty()
        {
            let abs_audio = self.project.resolve_shot_path(self.seq_path.as_deref(), &ma.path);
            if abs_audio.is_file() {
                self.start_loading_master_audio(abs_audio);
            }
        }
        self.enqueue_all_shots();
        self.clamp_playhead();
        Ok(())
    }

    /// Saves the sequence to `path` and updates `seq_path` + `saved_revision`.
    pub fn save_sequence_to(&mut self, path: &Path) -> Result<(), String> {
        self.project.save_to_path(path).map_err(|e| e.to_string())?;
        self.seq_path = Some(path.to_path_buf());
        self.history.mark_saved();
        self.status_hint = Some((format!("Saved {}", path.file_name().map_or_else(|| "sequence".into(), |n| n.to_string_lossy().into_owned())), false));
        Ok(())
    }

    /// Natural-sorts `paths` and appends each `.pcraft` file as a shot in 1 Undo step.
    pub fn append_shot_paths(&mut self, paths: &[PathBuf]) -> usize {
        let mut sorted: Vec<PathBuf> = paths.to_vec();
        natural_sort_paths(&mut sorted);
        if sorted.is_empty() {
            return 0;
        }
        let before = self.project.clone();
        let mut added_ids = Vec::with_capacity(sorted.len());
        let out_w = self.project.output_width;
        let out_h = self.project.output_height;
        let out_fps = self.project.output_fps;
        for p in &sorted {
            let id = self.project.alloc_clip_id();
            let clip = ShotClip::from_path(id, p, 24, out_fps, out_w, out_h);
            self.project.shots.push(clip);
            added_ids.push(id);
        }
        self.history.record_edit(before);
        if let Some(&first_id) = added_ids.first() {
            self.selected_clip_id = Some(first_id);
        }
        for id in added_ids {
            self.enqueue_clip(id);
        }
        self.clamp_playhead();
        sorted.len()
    }

    /// Enqueues proxy build / reuse for one clip id.
    pub fn enqueue_clip(&mut self, clip_id: u64) {
        let Some(shot) = self.project.shots.iter().find(|s| s.id == clip_id) else {
            return;
        };
        let abs = self.project.resolve_shot_path(self.seq_path.as_deref(), &shot.path);
        let Some(fp) = stat_shot_file(&abs) else {
            self.proxy_status.insert(clip_id, ShotProxyStatus::Missing);
            self.last_fingerprints.remove(&clip_id);
            return;
        };
        let (pw, ph) = compute_proxy_dims(self.project.output_width, self.project.output_height);
        let need_audio = !self
            .runtime
            .shot_audios
            .get(&clip_id)
            .is_some_and(|(cached_fp, _)| *cached_fp == fp);
        self.last_fingerprints.insert(clip_id, fp);
        self.proxy_status.insert(clip_id, ShotProxyStatus::Queued);
        self.ensure_proxy_mgr().enqueue_with_audio(clip_id, abs, fp, pw, ph, need_audio);
    }

    /// Enqueues proxy checks/builds for every shot in the sequence.
    pub fn enqueue_all_shots(&mut self) {
        let ids: Vec<u64> = self.project.shots.iter().map(|s| s.id).collect();
        for id in ids {
            self.enqueue_clip(id);
        }
    }

    /// Re-stats all shots and automatically rebuilds only modified or newly present files.
    pub fn poll_modified_shots(&mut self, force_missing_recheck: bool) {
        let ids: Vec<u64> = self.project.shots.iter().map(|s| s.id).collect();
        for clip_id in ids {
            let Some(shot) = self.project.shots.iter().find(|s| s.id == clip_id) else {
                continue;
            };
            let abs = self.project.resolve_shot_path(self.seq_path.as_deref(), &shot.path);
            let cur_fp = stat_shot_file(&abs);
            let prev_fp = self.last_fingerprints.get(&clip_id).copied();
            match cur_fp {
                None => {
                    self.proxy_status.insert(clip_id, ShotProxyStatus::Missing);
                    self.last_fingerprints.remove(&clip_id);
                }
                Some(fp) => {
                    let needs_rebuild = prev_fp != Some(fp)
                        || (force_missing_recheck
                            && matches!(
                                self.proxy_status.get(&clip_id),
                                None | Some(ShotProxyStatus::Missing | ShotProxyStatus::Modified | ShotProxyStatus::Error(_))
                            ));
                    if needs_rebuild {
                        self.proxy_status.insert(clip_id, ShotProxyStatus::Modified);
                        self.enqueue_clip(clip_id);
                    }
                }
            }
        }
    }

    /// Drains background proxy worker events and updates clip metadata + proxy status.
    fn drain_proxy_events(&mut self) -> bool {
        let events = match &self.runtime.proxy_mgr {
            Some(mgr) => mgr.poll_events(),
            None => return false,
        };
        let mut audio_changed = false;
        for evt in events {
            match evt {
                ShotProxyEvent::Probed {
                    clip_id,
                    source_frames,
                    source_fps,
                    source_width,
                    source_height,
                    has_audio,
                    audio,
                } => {
                    if let Some(shot) = self.project.shots.iter_mut().find(|s| s.id == clip_id) {
                        shot.apply_probed_metadata(source_frames, source_fps, source_width, source_height);
                    }
                    self.runtime.shot_has_audio.insert(clip_id, has_audio);
                    if !has_audio {
                        if self.runtime.shot_audios.remove(&clip_id).is_some() {
                            self.runtime.shot_audio_epoch = self.runtime.shot_audio_epoch.saturating_add(1);
                            self.runtime.cached_mix = None;
                            audio_changed = true;
                        }
                    } else if let Some(tl) = audio {
                        let fp = self.last_fingerprints.get(&clip_id).copied().unwrap_or(ShotFileFingerprint {
                            mtime_secs: 0,
                            mtime_nanos: 0,
                            file_len: 0,
                        });
                        self.runtime.shot_audios.insert(clip_id, (fp, tl));
                        self.runtime.shot_audio_epoch = self.runtime.shot_audio_epoch.saturating_add(1);
                        self.runtime.cached_mix = None;
                        audio_changed = true;
                    }
                    self.clamp_playhead();
                }
                ShotProxyEvent::Progress { clip_id, done, total } => {
                    self.proxy_status.insert(clip_id, ShotProxyStatus::Building { done, total });
                }
                ShotProxyEvent::Ready {
                    clip_id,
                    cache_dir,
                    proxy_w,
                    proxy_h,
                } => {
                    self.proxy_status.insert(clip_id, ShotProxyStatus::UpToDate { cache_dir, proxy_w, proxy_h });
                    self.runtime.last_preview_key = None;
                }
                ShotProxyEvent::Error { clip_id, message } => {
                    self.proxy_status.insert(clip_id, ShotProxyStatus::Error(message));
                }
            }
        }
        audio_changed
    }

    fn fetch_cached_frame(&mut self, cache_dir: &Path, source_frame: usize) -> Option<(u32, u32, Vec<u8>)> {
        if let Some(pos) = self
            .runtime
            .frame_lru
            .iter()
            .position(|(d, f, _, _, _)| *f == source_frame && d == cache_dir)
            && let Some(entry) = self.runtime.frame_lru.remove(pos)
        {
            let res = (entry.2, entry.3, entry.4.clone());
            self.runtime.frame_lru.push_back(entry);
            return Some(res);
        }
        let (w, h, rgba) = load_proxy_frame_rgba8(cache_dir, source_frame)?;
        if self.runtime.frame_lru.len() >= FRAME_LRU_CAP {
            self.runtime.frame_lru.pop_front();
        }
        self.runtime.frame_lru.push_back((cache_dir.to_path_buf(), source_frame, w, h, rgba.clone()));
        Some((w, h, rgba))
    }

    fn ensure_thumb_texture(&mut self, ctx: &egui::Context, clip_id: u64, cache_dir: &Path) -> Option<egui::TextureId> {
        if let Some((dir, tex)) = self.runtime.thumb_tex.get(&clip_id)
            && dir == cache_dir
        {
            return Some(tex.id());
        }
        let (w, h, rgba) = load_proxy_thumb_rgba8(cache_dir)?;
        let img = egui::ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &rgba);
        let tex = ctx.load_texture(format!("seq-thumb-{clip_id}"), img, TextureOptions::LINEAR);
        let id = tex.id();
        self.runtime.thumb_tex.insert(clip_id, (cache_dir.to_path_buf(), tex));
        Some(id)
    }
}

#[derive(Default)]
struct SequencerCollect {
    new_seq: bool,
    open_seq_dialog: bool,
    save_seq: bool,
    save_seq_as: bool,
    undo: bool,
    redo: bool,
    add_current_doc: bool,
    add_shots_dialog: bool,
    new_shot_dialog: bool,
    refresh_modified: bool,
    open_export_modal: bool,
    close_export_modal: bool,
    trigger_export_picker: bool,
    cancel_export: bool,
    set_export_mode: Option<SequenceExportMode>,
    set_export_format: Option<SequenceVideoFormat>,
    set_export_preset: Option<PlayblastVideoPreset>,
    set_export_encoder: Option<VideoEncoderChoice>,
    set_export_burn_in: Option<bool>,
    set_export_burn_in_placement: Option<BurnInPlacement>,
    set_export_burn_in_note: Option<String>,
    set_output_dims: Option<(u32, u32)>,
    set_output_dims_coalesced: Option<(u32, u32)>,
    set_output_fps: Option<f32>,
    toggle_play: bool,
    set_loop: Option<bool>,
    jump_frame: Option<usize>,
    prev_shot: bool,
    next_shot: bool,
    select_clip: Option<u64>,
    open_clip_tab: Option<u64>,
    duplicate_clip: Option<u64>,
    toggle_enable_clip: Option<u64>,
    relink_clip: Option<u64>,
    remove_clip: Option<u64>,
    set_trim: Option<(u64, usize, usize)>,
    set_trim_coalesced: Option<(u64, usize, usize)>,
    set_hold_end_coalesced: Option<(u64, usize)>,
    set_transition: Option<(u64, ShotTransition)>,
    set_transition_frames_coalesced: Option<(u64, usize)>,
    set_label_color: Option<(u64, LabelColor)>,
    set_note_coalesced: Option<(u64, String)>,
    toggle_shot_audio_mute: Option<u64>,
    set_shot_audio_gain_coalesced: Option<(u64, f32)>,
    load_master_audio_dialog: bool,
    toggle_master_audio_mute: bool,
    set_master_audio_gain_coalesced: Option<f32>,
    set_master_audio_offset_coalesced: Option<f64>,
    clear_master_audio: bool,
    reorder_clip: Option<(usize, usize)>,
    set_trim_drag: Option<Option<TrimEdgeDrag>>,
    set_reorder_drag: Option<Option<ReorderCardDrag>>,
}

/// Renders the floating Shot Sequencer window and executes collected intents outside all closures.
pub(crate) fn window(app: &mut PhotocraftApp, ctx: &egui::Context) {
    if !app.ui.timeline.shot_sequencer.open {
        return;
    }

    // Drain background proxy/audio/export events and run 1.5s modification poll while open.
    let now = ctx.input(|i| i.time);
    let (clock_tick, bg_audio_updated) = {
        let seq = &mut app.ui.timeline.shot_sequencer;
        let proxy_audio = seq.drain_proxy_events();
        let master_audio = seq.drain_master_audio_load();
        seq.drain_export_worker();
        if now - seq.last_poll_time >= POLL_INTERVAL_SEC {
            seq.poll_modified_shots(false);
            seq.last_poll_time = now;
        }
        let tick = advance_playback_clock(seq, ctx);
        refresh_preview_texture(seq, ctx);
        refresh_visible_thumbs(seq, ctx);
        (tick, proxy_audio || master_audio)
    };
    match clock_tick {
        ClockTick::StoppedAtEnd => app.audio_player.stop_external(),
        ClockTick::WrappedToStart => sync_start_sequencer_audio(app),
        ClockTick::None if bg_audio_updated && app.ui.timeline.shot_sequencer.playing => {
            sync_start_sequencer_audio(app);
        }
        ClockTick::None => {}
    }

    let t = Tokens::get(ctx);
    let mut win_open = app.ui.timeline.shot_sequencer.open;
    let mut collect = SequencerCollect::default();
    let title = tl!("Shot Sequencer");

    let win_resp = egui::Window::new(title)
        .id(egui::Id::unique("shot-sequencer-window"))
        .open(&mut win_open)
        .default_size(vec2(900.0, 620.0))
        .min_size(vec2(580.0, 440.0))
        .resizable(true)
        .collapsible(false)
        .show(ctx, |ui| {
            let seq = &app.ui.timeline.shot_sequencer;
            draw_top_bar(ui, &t, seq, &mut collect);
            ui.separator();
            let avail_h = ui.available_height();
            let master_h = 42.0;
            let strip_h = 128.0f32.min(((avail_h - master_h) * 0.34).max(108.0));
            let mid_h = (avail_h - strip_h - master_h - 18.0).max(160.0);
            draw_middle_area(ui, &t, seq, mid_h, &mut collect);
            ui.separator();
            draw_storyboard_strip(ui, &t, seq, strip_h, &mut collect);
            ui.separator();
            draw_master_audio_strip(ui, &t, seq, master_h, &mut collect);
        });

    if let Some(inner) = win_resp {
        let seq = &mut app.ui.timeline.shot_sequencer;
        seq.last_sequencer_rect = Some(inner.response.rect);
        seq.last_sequencer_layer = Some(inner.response.layer_id);
        seq.last_sequencer_frame = ctx.cumulative_frame_nr();

        let win_focused = ctx.top_layer_id() == Some(inner.response.layer_id);
        if win_focused {
            handle_sequencer_shortcuts(ctx, &mut collect);
        }
    }

    if app.ui.timeline.shot_sequencer.export_modal_open {
        draw_export_modal(ctx, &t, &app.ui.timeline.shot_sequencer, &mut collect);
    }

    app.ui.timeline.shot_sequencer.open = win_open;
    if !win_open {
        app.ui.timeline.shot_sequencer.playing = false;
        app.ui.timeline.shot_sequencer.export_modal_open = false;
        app.audio_player.stop_external();
    }

    apply_sequencer_collect(app, ctx, collect);

    let seq = &app.ui.timeline.shot_sequencer;
    if seq.open && (seq.playing || seq.has_active_background_work()) {
        ctx.request_repaint();
    }
}

fn handle_sequencer_shortcuts(ctx: &egui::Context, collect: &mut SequencerCollect) {
    let save_sc = egui::KeyboardShortcut::new(egui::Modifiers::COMMAND, egui::Key::S);
    if ctx.input_mut(|i| i.consume_shortcut(&save_sc)) {
        collect.save_seq = true;
    }
    if ctx.egui_wants_keyboard_input() {
        return;
    }
    let redo_shift_z = egui::KeyboardShortcut::new(egui::Modifiers::COMMAND | egui::Modifiers::SHIFT, egui::Key::Z);
    let redo_ctrl_y = egui::KeyboardShortcut::new(egui::Modifiers::CTRL, egui::Key::Y);
    let undo_z = egui::KeyboardShortcut::new(egui::Modifiers::COMMAND, egui::Key::Z);
    if ctx.input_mut(|i| i.consume_shortcut(&redo_shift_z) || i.consume_shortcut(&redo_ctrl_y)) {
        collect.redo = true;
    } else if ctx.input_mut(|i| i.consume_shortcut(&undo_z)) {
        collect.undo = true;
    }
    if ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Space)) {
        collect.toggle_play = true;
    }
}

fn sync_start_sequencer_audio(app: &mut PhotocraftApp) {
    app.ui.timeline.playing = false;
    let total = app.ui.timeline.shot_sequencer.total_frames();
    if total == 0 {
        app.ui.timeline.shot_sequencer.playing = false;
        app.audio_player.stop_external();
        return;
    }
    let fps = f64::from(app.ui.timeline.shot_sequencer.project.output_fps.clamp(1.0, 120.0));
    let start_frame = app.ui.timeline.shot_sequencer.playhead_frame;
    let start_sec = start_frame as f64 / fps;
    let end_sec = total as f64 / fps;
    let is_loop = start_frame == 0 && app.ui.timeline.shot_sequencer.loop_playback;
    let mix = app.ui.timeline.shot_sequencer.ensure_cached_audio_mix();
    app.audio_player.play_external_timeline(&mix, start_sec, end_sec, is_loop);
}

fn advance_playback_clock(seq: &mut ShotSequencerUiState, ctx: &egui::Context) -> ClockTick {
    if !seq.playing {
        return ClockTick::None;
    }
    let total = seq.total_frames();
    if total == 0 {
        seq.playing = false;
        seq.playhead_frame = 0;
        return ClockTick::StoppedAtEnd;
    }
    let dt = f64::from(ctx.input(|i| i.unstable_dt).clamp(0.0, 0.25));
    let fps = f64::from(seq.project.output_fps.clamp(1.0, 120.0));
    let frame_dur = 1.0 / fps;
    seq.play_accum_sec += dt;
    let steps = (seq.play_accum_sec / frame_dur).floor() as usize;
    if steps == 0 {
        return ClockTick::None;
    }
    seq.play_accum_sec -= (steps as f64) * frame_dur;
    let next = seq.playhead_frame.saturating_add(steps);
    if next >= total {
        if seq.loop_playback {
            seq.playhead_frame = next % total;
            ClockTick::WrappedToStart
        } else {
            seq.playhead_frame = total - 1;
            seq.playing = false;
            seq.play_accum_sec = 0.0;
            ClockTick::StoppedAtEnd
        }
    } else {
        seq.playhead_frame = next;
        ClockTick::None
    }
}

fn clip_cache_dir(seq: &ShotSequencerUiState, shot_idx: usize) -> Option<PathBuf> {
    let shot = seq.project.shots.get(shot_idx)?;
    match seq.proxy_status.get(&shot.id) {
        Some(ShotProxyStatus::UpToDate { cache_dir, .. }) => Some(cache_dir.clone()),
        _ => None,
    }
}

fn preview_key_for_eval(seq: &ShotSequencerUiState, eval: SequenceFrameEval) -> PreviewUploadKey {
    match eval {
        SequenceFrameEval::Empty => (None, 0, None, 0, 0, 0, 0),
        SequenceFrameEval::Single { shot_idx, source_frame, fade } => {
            let dir = clip_cache_dir(seq, shot_idx);
            let (fk, fa) = match fade {
                None => (0u8, 0u16),
                Some((FadeKind::Black, a)) => (1u8, (a.clamp(0.0, 1.0) * 1000.0).round() as u16),
                Some((FadeKind::White, a)) => (2u8, (a.clamp(0.0, 1.0) * 1000.0).round() as u16),
            };
            (dir, source_frame, None, 0, 0, fk, fa)
        }
        SequenceFrameEval::Dissolve { shot_a, src_a, shot_b, src_b, mix } => {
            let da = clip_cache_dir(seq, shot_a);
            let db = clip_cache_dir(seq, shot_b);
            let mq = (mix.clamp(0.0, 1.0) * 1000.0).round() as u16;
            (da, src_a, db, src_b, mq, 0, 0)
        }
    }
}

fn refresh_preview_texture(seq: &mut ShotSequencerUiState, ctx: &egui::Context) {
    let eval = evaluate_sequence_frame(&seq.project, seq.playhead_frame);
    let key = preview_key_for_eval(seq, eval);
    if seq.runtime.last_preview_key.as_ref() == Some(&key) {
        return;
    }
    let decoded: Option<(u32, u32, Vec<u8>)> = match eval {
        SequenceFrameEval::Empty => None,
        SequenceFrameEval::Single { shot_idx, source_frame, .. } => {
            let dir = clip_cache_dir(seq, shot_idx);
            dir.and_then(|d| seq.fetch_cached_frame(&d, source_frame)).map(|(w, h, rgba)| {
                let blended = blend_transition_rgba8(&rgba, None, eval);
                (w, h, blended)
            })
        }
        SequenceFrameEval::Dissolve { shot_a, src_a, shot_b, src_b, .. } => {
            let da = clip_cache_dir(seq, shot_a);
            let db = clip_cache_dir(seq, shot_b);
            da.and_then(|d| seq.fetch_cached_frame(&d, src_a)).map(|(w, h, rgba_a)| {
                let rgba_b = db.and_then(|d| seq.fetch_cached_frame(&d, src_b)).map(|(_, _, b)| b);
                let blended = blend_transition_rgba8(&rgba_a, rgba_b.as_deref(), eval);
                (w, h, blended)
            })
        }
    };
    seq.runtime.last_preview_key = Some(key);
    let Some((w, h, rgba)) = decoded else {
        seq.runtime.preview_tex = None;
        return;
    };
    let color_img = egui::ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &rgba);
    if let Some(tex) = &mut seq.runtime.preview_tex {
        tex.set(color_img, TextureOptions::LINEAR);
    } else {
        seq.runtime.preview_tex = Some(ctx.load_texture("shot-seq-preview", color_img, TextureOptions::LINEAR));
    }
}

fn refresh_visible_thumbs(seq: &mut ShotSequencerUiState, ctx: &egui::Context) {
    let ready: Vec<(u64, PathBuf)> = seq
        .project
        .shots
        .iter()
        .filter_map(|s| match seq.proxy_status.get(&s.id) {
            Some(ShotProxyStatus::UpToDate { cache_dir, .. }) => Some((s.id, cache_dir.clone())),
            _ => None,
        })
        .collect();
    for (id, dir) in ready {
        let _ = seq.ensure_thumb_texture(ctx, id, &dir);
    }
}

fn draw_top_bar(ui: &mut egui::Ui, t: &Tokens, seq: &ShotSequencerUiState, c: &mut SequencerCollect) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        if ui.button(tl!("New")).clicked() {
            c.new_seq = true;
        }
        if ui.button(tl!("Open...")).clicked() {
            c.open_seq_dialog = true;
        }
        if ui.button(tl!("Save")).clicked() {
            c.save_seq = true;
        }
        if ui.button(tl!("Save As...")).clicked() {
            c.save_seq_as = true;
        }
        ui.separator();
        if ui.add_enabled(seq.history.can_undo(), egui::Button::new(tl!("Undo"))).clicked() {
            c.undo = true;
        }
        if ui.add_enabled(seq.history.can_redo(), egui::Button::new(tl!("Redo"))).clicked() {
            c.redo = true;
        }
        ui.separator();
        if ui.add_enabled(seq.total_frames() > 0, egui::Button::new(tl!("Export..."))).clicked() {
            c.open_export_modal = true;
        }
        ui.separator();
        ui.label(RichText::new(seq.title_label()).strong().color(t.text));
    });

    ui.add_space(2.0);
    draw_output_and_add_bar(ui, t, seq, c);

    if let Some((msg, is_err)) = &seq.status_hint {
        ui.add_space(2.0);
        let col = if *is_err { t.warning } else { t.text_dim };
        ui.label(RichText::new(msg).small().color(col));
    }
}

fn draw_output_and_add_bar(ui: &mut egui::Ui, t: &Tokens, seq: &ShotSequencerUiState, c: &mut SequencerCollect) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        let cur_dims = (seq.project.output_width, seq.project.output_height);
        let preset_label = match cur_dims {
            (1920, 1080) => "1920x1080",
            (1280, 720) => "1280x720",
            (3840, 2160) => "3840x2160",
            _ => "Custom",
        };
        craft_ui::ComboBox::from_id_salt(egui::Id::unique("seq-res-preset"))
            .selected_text(preset_label)
            .width(96.0)
            .show_ui(ui, |ui| {
                for (w, h, lbl) in [(1920, 1080, "1920x1080"), (1280, 720, "1280x720"), (3840, 2160, "3840x2160")] {
                    if ui.selectable_label(cur_dims == (w, h), lbl).clicked() && cur_dims != (w, h) {
                        c.set_output_dims = Some((w, h));
                    }
                }
                if ui.selectable_label(preset_label == "Custom", tl!("Custom")).clicked() && preset_label != "Custom" {
                    c.set_output_dims = Some((1600, 900));
                }
            });
        if preset_label == "Custom" {
            let mut w = cur_dims.0;
            let mut h = cur_dims.1;
            let w_r = ui.add(egui::DragValue::new(&mut w).range(16..=8192).prefix("W "));
            let h_r = ui.add(egui::DragValue::new(&mut h).range(16..=8192).prefix("H "));
            if (w_r.changed() || h_r.changed()) && (w, h) != cur_dims {
                c.set_output_dims_coalesced = Some((w, h));
            }
        }

        let cur_fps = seq.project.output_fps;
        craft_ui::ComboBox::from_id_salt(egui::Id::unique("seq-fps-preset"))
            .selected_text(format!("{} fps", format_fps_compact(cur_fps)))
            .width(72.0)
            .show_ui(ui, |ui| {
                for fps in [12.0f32, 24.0, 30.0, 60.0] {
                    let active = (cur_fps - fps).abs() < 0.05;
                    if ui.selectable_label(active, format!("{} fps", fps as u32)).clicked() && !active {
                        c.set_output_fps = Some(fps);
                    }
                }
            });

        ui.label(RichText::new(seq.formatted_total_duration()).monospace().small().color(t.text_dim));
        ui.separator();

        if ui.button(tl!("+ Add Current")).clicked() {
            c.add_current_doc = true;
        }
        if ui.button(tl!("+ Add Shots...")).clicked() {
            c.add_shots_dialog = true;
        }
        if ui.button(tl!("+ New Shot...")).clicked() {
            c.new_shot_dialog = true;
        }
        if ui.button(tl!("Refresh Modified")).clicked() {
            c.refresh_modified = true;
        }
    });
}

fn draw_middle_area(ui: &mut egui::Ui, t: &Tokens, seq: &ShotSequencerUiState, height: f32, c: &mut SequencerCollect) {
    let total_w = ui.available_width();
    let insp_w = (total_w * 0.35).clamp(210.0, 340.0);
    let mon_w = (total_w - insp_w - 10.0).max(260.0);
    ui.horizontal_top(|ui| {
        ui.allocate_ui_with_layout(vec2(mon_w, height), egui::Layout::top_down(egui::Align::Min), |ui| {
            draw_preview_monitor(ui, t, seq, height, c);
        });
        ui.separator();
        ui.allocate_ui_with_layout(vec2(insp_w, height), egui::Layout::top_down(egui::Align::Min), |ui| {
            draw_shot_inspector(ui, t, seq, height, c);
        });
    });
}

fn draw_preview_monitor(ui: &mut egui::Ui, t: &Tokens, seq: &ShotSequencerUiState, height: f32, c: &mut SequencerCollect) {
    let transport_h = 52.0;
    let canvas_h = (height - transport_h - 6.0).max(120.0);
    let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), canvas_h), Sense::hover());
    ui.painter().rect_filled(rect, CornerRadius::same(t.radius_sm as u8), t.canvas);
    ui.painter().rect_stroke(rect, CornerRadius::same(t.radius_sm as u8), Stroke::new(1.0, t.card_border), StrokeKind::Inside);

    if let Some(tex) = &seq.runtime.preview_tex {
        let size = tex.size_vec2();
        if size.x > 0.0 && size.y > 0.0 {
            let inner = rect.shrink(4.0);
            let scale = (inner.width() / size.x).min(inner.height() / size.y);
            let draw_size = size * scale;
            let draw_rect = Rect::from_center_size(inner.center(), draw_size);
            ui.painter().image(tex.id(), draw_rect, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);
        }
    } else {
        let placeholder = if seq.project.shots.is_empty() {
            tl!("Drop .pcraft shots here or click + Add Shots...")
        } else if seq.has_active_proxy_jobs() {
            tl!("Building disk proxy preview...")
        } else {
            tl!("No preview frame available")
        };
        ui.painter().text(rect.center(), egui::Align2::CENTER_CENTER, placeholder, egui::FontId::proportional(13.0), t.text_dim);
    }

    // Top-left HUD pill: "Shot_04 · F12/24" or "Empty Sequence"
    let hud_text = preview_hud_text(seq);
    let galley = ui.painter().layout_no_wrap(hud_text, egui::FontId::monospace(11.0), t.text);
    let pill = Rect::from_min_size(pos2(rect.left() + 8.0, rect.top() + 8.0), vec2(galley.size().x + 12.0, galley.size().y + 6.0));
    ui.painter().rect_filled(pill, CornerRadius::same(4), t.card.gamma_multiply(0.9));
    ui.painter().rect_stroke(pill, CornerRadius::same(4), Stroke::new(1.0, t.card_border), StrokeKind::Inside);
    ui.painter().galley(pos2(pill.left() + 6.0, pill.top() + 3.0), galley, t.text);

    ui.add_space(4.0);
    draw_transport_and_scrubber(ui, t, seq, c);
}

fn preview_hud_text(seq: &ShotSequencerUiState) -> String {
    let eval = evaluate_sequence_frame(&seq.project, seq.playhead_frame);
    match eval {
        SequenceFrameEval::Empty => tl!("Empty Sequence").to_string(),
        SequenceFrameEval::Single { shot_idx, source_frame, .. } => {
            if let Some(shot) = seq.project.shots.get(shot_idx) {
                format!("{} \u{00B7} F{}/{}", shot.name, source_frame + 1, shot.source_frames)
            } else {
                tl!("Empty Sequence").to_string()
            }
        }
        SequenceFrameEval::Dissolve { shot_a, shot_b, mix, .. } => {
            let a = seq.project.shots.get(shot_a).map_or("Shot A", |s| s.name.as_str());
            let b = seq.project.shots.get(shot_b).map_or("Shot B", |s| s.name.as_str());
            format!("{a} -> {b} ({:.0}%)", mix * 100.0)
        }
    }
}

fn draw_transport_and_scrubber(ui: &mut egui::Ui, t: &Tokens, seq: &ShotSequencerUiState, c: &mut SequencerCollect) {
    let total = seq.total_frames();
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        if crate::icons::button(ui, "chevrons-left", 22.0, false, tl!("Jump to First Frame")).clicked() {
            c.jump_frame = Some(0);
        }
        if crate::icons::button(ui, "chevron-left", 22.0, false, tl!("Previous Shot Start")).clicked() {
            c.prev_shot = true;
        }
        let play_icon = if seq.playing { "pause" } else { "play" };
        let play_tip = if seq.playing { tl!("Pause (Space)") } else { tl!("Play (Space)") };
        if crate::icons::button(ui, play_icon, 24.0, seq.playing, play_tip).clicked() {
            c.toggle_play = true;
        }
        if crate::icons::button(ui, "chevron-right", 22.0, false, tl!("Next Shot Start")).clicked() {
            c.next_shot = true;
        }
        if crate::icons::button(ui, "rotate-cw", 22.0, seq.loop_playback, tl!("Loop Playback")).clicked() {
            c.set_loop = Some(!seq.loop_playback);
        }
        ui.add_space(6.0);
        let tc = format_timecode(seq.playhead_frame, seq.project.output_fps);
        let cur_disp = if total == 0 { 0 } else { seq.playhead_frame + 1 };
        ui.label(RichText::new(format!("{tc} ({cur_disp}/{total})")).monospace().small().color(t.text_dim));
    });

    ui.add_space(3.0);
    let (scrub_rect, resp) = ui.allocate_exact_size(vec2(ui.available_width(), 16.0), Sense::click_and_drag());
    ui.painter().rect_filled(scrub_rect, CornerRadius::same(3), t.field);
    ui.painter().rect_stroke(scrub_rect, CornerRadius::same(3), Stroke::new(1.0, t.field_border), StrokeKind::Inside);

    if total > 0 {
        let spans = compute_shot_spans(&seq.project);
        let denom = total as f32;
        for span in &spans {
            if span.start_out > 0 {
                let cx = scrub_rect.left() + (span.start_out as f32 / denom) * scrub_rect.width();
                ui.painter().line_segment([pos2(cx, scrub_rect.top() + 1.0), pos2(cx, scrub_rect.bottom() - 1.0)], Stroke::new(1.5, t.accent_border));
            }
        }
        let frac = if total <= 1 { 0.0 } else { seq.playhead_frame as f32 / (total - 1) as f32 };
        let px = scrub_rect.left() + frac.clamp(0.0, 1.0) * scrub_rect.width();
        ui.painter().line_segment([pos2(px, scrub_rect.top()), pos2(px, scrub_rect.bottom())], Stroke::new(2.0, t.accent));
        ui.painter().circle_filled(pos2(px, scrub_rect.center().y), 4.0, t.accent);

        if (resp.clicked() || resp.dragged())
            && let Some(pos) = resp.interact_pointer_pos()
        {
            let norm = ((pos.x - scrub_rect.left()) / scrub_rect.width().max(1.0)).clamp(0.0, 1.0);
            let target = (norm * (total.saturating_sub(1) as f32)).round() as usize;
            c.jump_frame = Some(target);
        }
    }
}

fn draw_shot_inspector(ui: &mut egui::Ui, t: &Tokens, seq: &ShotSequencerUiState, height: f32, c: &mut SequencerCollect) {
    let Some(clip_id) = seq.selected_clip_id else {
        ui.label(RichText::new(tl!("Select a shot to inspect.")).color(t.text_dim));
        return;
    };
    let Some(shot) = seq.project.shots.iter().find(|s| s.id == clip_id) else {
        ui.label(RichText::new(tl!("Select a shot to inspect.")).color(t.text_dim));
        return;
    };
    let status = seq.proxy_status.get(&clip_id);

    egui::ScrollArea::vertical().id_salt("seq-inspector-scroll").max_height(height).show(ui, |ui| {
        ui.label(RichText::new(&shot.name).strong().color(t.text));
        let meta = format!(
            "{}f @ {}fps \u{00B7} {}x{}",
            shot.source_frames,
            format_fps_compact(shot.source_fps),
            shot.source_width,
            shot.source_height
        );
        ui.label(RichText::new(meta).small().monospace().color(t.text_dim));

        let fps_diff = (shot.source_fps - seq.project.output_fps).abs() > 0.05;
        let dim_diff = shot.source_width != seq.project.output_width || shot.source_height != seq.project.output_height;
        if fps_diff || dim_diff {
            let warn = match (fps_diff, dim_diff) {
                (true, true) => tl!("FPS & Resolution differ from output (auto-normalized)"),
                (true, false) => tl!("FPS differs from output (auto-normalized)"),
                (false, true) => tl!("Resolution differs from output (letterboxed)"),
                (false, false) => "",
            };
            ui.label(RichText::new(warn).small().color(t.warning));
        }

        ui.add_space(6.0);
        draw_inspector_timing(ui, shot, c);
        ui.add_space(6.0);
        draw_inspector_transition(ui, shot, c);
        ui.add_space(6.0);
        draw_inspector_audio(ui, t, shot, seq.shot_has_audio(shot.id), c);
        ui.add_space(6.0);
        draw_inspector_color_and_note(ui, t, shot, c);
        ui.add_space(8.0);
        draw_inspector_actions(ui, t, shot, status, c);
    });
}

fn draw_inspector_timing(ui: &mut egui::Ui, shot: &ShotClip, c: &mut SequencerCollect) {
    let mut in_1 = shot.trim_in + 1;
    let mut out_1 = shot.trim_out;
    let mut hold = shot.hold_end;
    let max_f = shot.source_frames.max(1);

    ui.horizontal(|ui| {
        ui.label(tl!("Trim In"));
        let r1 = ui.add(egui::DragValue::new(&mut in_1).range(1..=out_1.max(1)));
        ui.label(tl!("Out"));
        let r2 = ui.add(egui::DragValue::new(&mut out_1).range(in_1..=max_f));
        if r1.changed() || r2.changed() {
            let new_in = in_1.saturating_sub(1).min(max_f.saturating_sub(1));
            let new_out = out_1.clamp(new_in + 1, max_f);
            if new_in != shot.trim_in || new_out != shot.trim_out {
                c.set_trim_coalesced = Some((shot.id, new_in, new_out));
            }
        }
    });
    ui.horizontal(|ui| {
        ui.label(tl!("Hold End"));
        let rh = ui.add(egui::DragValue::new(&mut hold).range(0..=10_000).prefix("+").suffix("f"));
        if rh.changed() && hold != shot.hold_end {
            c.set_hold_end_coalesced = Some((shot.id, hold));
        }
    });
}

fn draw_inspector_transition(ui: &mut egui::Ui, shot: &ShotClip, c: &mut SequencerCollect) {
    let cur = shot.transition_out;
    ui.horizontal(|ui| {
        ui.label(tl!("Transition Out"));
        craft_ui::ComboBox::from_id_salt(egui::Id::unique(("seq-insp-tr", shot.id)))
            .selected_text(cur.label())
            .width(120.0)
            .show_ui(ui, |ui| {
                let opts = [
                    ShotTransition::Cut,
                    ShotTransition::CrossDissolve { frames: cur.frames().clamp(1, 240).max(8) },
                    ShotTransition::FadeToBlack { frames: cur.frames().clamp(1, 240).max(6) },
                    ShotTransition::FadeToWhite { frames: cur.frames().clamp(1, 240).max(6) },
                ];
                for opt in opts {
                    let same_kind = std::mem::discriminant(&cur) == std::mem::discriminant(&opt);
                    if ui.selectable_label(same_kind, opt.label()).clicked() && !same_kind {
                        c.set_transition = Some((shot.id, opt));
                    }
                }
            });
    });
    if !cur.is_cut() {
        let mut frames = cur.frames().max(1);
        ui.horizontal(|ui| {
            ui.label(tl!("Frames"));
            if ui.add(egui::DragValue::new(&mut frames).range(1..=240).suffix("f")).changed() {
                c.set_transition_frames_coalesced = Some((shot.id, frames));
            }
        });
    }
}

fn draw_inspector_audio(
    ui: &mut egui::Ui,
    t: &Tokens,
    shot: &ShotClip,
    has_audio: bool,
    c: &mut SequencerCollect,
) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        ui.label(tl!("Shot Audio"));
        let mute_lbl = if shot.audio_muted { tl!("Muted") } else { tl!("Mute") };
        let mute_btn = if shot.audio_muted {
            egui::Button::new(RichText::new(mute_lbl).small().color(t.primary_text)).fill(t.warning)
        } else {
            egui::Button::new(RichText::new(mute_lbl).small())
        };
        if ui.add(mute_btn).clicked() {
            c.toggle_shot_audio_mute = Some(shot.id);
        }
        let mut gain_pct = (shot.audio_gain.clamp(0.0, 2.0) * 100.0).round() as i32;
        if ui.add(egui::DragValue::new(&mut gain_pct).range(0..=200).suffix("%")).changed() {
            c.set_shot_audio_gain_coalesced = Some((shot.id, (gain_pct as f32 / 100.0).clamp(0.0, 2.0)));
        }
        let (badge_txt, badge_col) = if has_audio {
            (tl!("Has Audio"), t.accent_text)
        } else {
            (tl!("Silent"), t.text_dim)
        };
        ui.label(RichText::new(badge_txt).small().color(badge_col));
    });
}

fn draw_inspector_color_and_note(ui: &mut egui::Ui, t: &Tokens, shot: &ShotClip, c: &mut SequencerCollect) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 4.0);
        for color in LabelColor::ALL {
            let (rect, resp) = ui.allocate_exact_size(vec2(14.0, 14.0), Sense::click());
            let selected = shot.label_color == color;
            if let Some((swatch, _)) = t.layer_label_colors(color) {
                ui.painter().circle_filled(rect.center(), 5.5, swatch);
            } else {
                ui.painter().circle_stroke(rect.center(), 5.5, Stroke::new(1.0, t.text_dim));
            }
            if selected {
                ui.painter().circle_stroke(rect.center(), 6.8, Stroke::new(1.5, t.accent));
            }
            let lbl = format!("Shot color {}", color.label());
            resp.widget_info(|| egui::WidgetInfo::selected(egui::Role::Button, true, selected, lbl.clone()));
            if resp.on_hover_text(color.label()).clicked() && !selected {
                c.set_label_color = Some((shot.id, color));
            }
        }
    });
    ui.add_space(4.0);
    let note_lbl = ui.label(tl!("Note"));
    let mut note = shot.note.clone();
    let edit_resp = ui
        .add(
            egui::TextEdit::singleline(&mut note)
                .desired_width(ui.available_width())
                .char_limit(240)
                .hint_text(tl!("Shot note...")),
        )
        .labelled_by(note_lbl.id);
    if edit_resp.changed() && note != shot.note {
        c.set_note_coalesced = Some((shot.id, note));
    }
}

fn draw_inspector_actions(
    ui: &mut egui::Ui,
    t: &Tokens,
    shot: &ShotClip,
    status: Option<&ShotProxyStatus>,
    c: &mut SequencerCollect,
) {
    let is_missing = matches!(status, Some(ShotProxyStatus::Missing));
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(6.0, 6.0);
        if ui.button(tl!("Open Tab")).clicked() {
            c.open_clip_tab = Some(shot.id);
        }
        if ui.button(tl!("Duplicate")).clicked() {
            c.duplicate_clip = Some(shot.id);
        }
        let en_lbl = if shot.enabled { tl!("Disable") } else { tl!("Enable") };
        if ui.button(en_lbl).clicked() {
            c.toggle_enable_clip = Some(shot.id);
        }
        let relink_btn = if is_missing {
            egui::Button::new(RichText::new(tl!("Relink...")).color(t.primary_text)).fill(t.warning)
        } else {
            egui::Button::new(tl!("Relink..."))
        };
        if ui.add(relink_btn).clicked() {
            c.relink_clip = Some(shot.id);
        }
        if ui.button(tl!("Remove")).clicked() {
            c.remove_clip = Some(shot.id);
        }
    });
}

fn draw_storyboard_strip(ui: &mut egui::Ui, t: &Tokens, seq: &ShotSequencerUiState, height: f32, c: &mut SequencerCollect) {
    if seq.project.shots.is_empty() {
        ui.centered_and_justified(|ui| {
            ui.label(RichText::new(tl!("Storyboard strip is empty. Add or drop .pcraft shots to begin.")).color(t.text_dim));
        });
        return;
    }
    let spans = compute_shot_spans(&seq.project);
    let mut card_rects: Vec<(usize, Rect)> = Vec::with_capacity(seq.project.shots.len());

    egui::ScrollArea::horizontal()
        .id_salt("seq-storyboard-scroll")
        .max_height(height)
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                for (idx, shot) in seq.project.shots.iter().enumerate() {
                    let span = spans.iter().find(|s| s.shot_idx == idx).copied();
                    let rect = draw_shot_card(ui, t, seq, idx, shot, span, c);
                    card_rects.push((idx, rect));
                    if idx + 1 < seq.project.shots.len() {
                        draw_transition_junction(ui, t, idx, shot, c);
                    }
                }
            });

            if let Some(drag) = seq.reorder_drag {
                paint_reorder_insertion_bar(ui, t, &card_rects, drag.target_idx);
            }
        });

    update_reorder_target_from_pointer(ui, seq, &card_rects, c);
}

#[allow(clippy::too_many_arguments)]
fn draw_shot_card(
    ui: &mut egui::Ui,
    t: &Tokens,
    seq: &ShotSequencerUiState,
    idx: usize,
    shot: &ShotClip,
    span: Option<ShotOutputSpan>,
    c: &mut SequencerCollect,
) -> Rect {
    let (rect, resp) = ui.allocate_exact_size(vec2(CARD_W, CARD_H), Sense::click_and_drag());
    let selected = seq.selected_clip_id == Some(shot.id);
    let alpha = if shot.enabled { 1.0 } else { 0.45 };
    paint_card_chrome(ui, t, seq, idx, shot, span, rect, selected, alpha);
    interact_card_trim_handles(ui, t, seq, shot, rect, c);
    interact_card_body(ui, t, seq, idx, shot, span, rect, &resp, c);
    rect
}

#[allow(clippy::too_many_arguments)]
fn paint_card_chrome(
    ui: &mut egui::Ui,
    t: &Tokens,
    seq: &ShotSequencerUiState,
    idx: usize,
    shot: &ShotClip,
    span: Option<ShotOutputSpan>,
    rect: Rect,
    selected: bool,
    alpha: f32,
) {
    let bg = if selected { t.accent_soft } else { t.card };
    let border = if selected { Stroke::new(1.5, t.accent) } else { Stroke::new(1.0, t.card_border) };

    ui.painter().rect_filled(rect, CornerRadius::same(t.radius_sm as u8), bg.gamma_multiply(alpha));
    ui.painter().rect_stroke(rect, CornerRadius::same(t.radius_sm as u8), border, StrokeKind::Inside);

    if let Some((swatch, _)) = t.layer_label_colors(shot.label_color) {
        let bar = Rect::from_min_max(pos2(rect.left() + 2.0, rect.top() + 1.0), pos2(rect.right() - 2.0, rect.top() + 5.0));
        ui.painter().rect_filled(bar, CornerRadius::same(2), swatch.gamma_multiply(alpha));
    }

    let thumb_rect = Rect::from_min_max(pos2(rect.left() + 6.0, rect.top() + 7.0), pos2(rect.right() - 6.0, rect.top() + 56.0));
    ui.painter().rect_filled(thumb_rect, CornerRadius::same(2), t.canvas);
    if let Some((_, tex)) = seq.runtime.thumb_tex.get(&shot.id) {
        let tint = if shot.enabled { Color32::WHITE } else { Color32::from_white_alpha(110) };
        ui.painter().image(tex.id(), thumb_rect, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), tint);
    }

    paint_card_status(ui, t, thumb_rect, seq.proxy_status.get(&shot.id));

    if let Some(sp) = span
        && (sp.start_out..sp.end_out).contains(&seq.playhead_frame)
    {
        let len = sp.end_out.saturating_sub(sp.start_out).max(1) as f32;
        let local = (seq.playhead_frame.saturating_sub(sp.start_out)) as f32;
        let x = rect.left() + ((local + 0.5) / len).clamp(0.0, 1.0) * rect.width();
        ui.painter().line_segment([pos2(x, rect.top() + 2.0), pos2(x, rect.bottom() - 2.0)], Stroke::new(2.0, t.accent));
    }

    let title = format!("#{} {}", idx + 1, shot.name);
    let clip_title = Rect::from_min_max(pos2(rect.left() + 6.0, rect.top() + 58.0), pos2(rect.right() - 26.0, rect.top() + 74.0));
    ui.painter().with_clip_rect(clip_title).text(
        pos2(clip_title.left(), clip_title.center().y),
        egui::Align2::LEFT_CENTER,
        title,
        egui::FontId::proportional(11.0),
        t.text.gamma_multiply(alpha),
    );

    let (eff_in, eff_out) = match seq.trim_drag {
        Some(td) if td.clip_id == shot.id => (td.cur_in, td.cur_out),
        _ => (shot.trim_in, shot.trim_out),
    };
    let trimmed = eff_out.saturating_sub(eff_in);
    let hold_str = if shot.hold_end > 0 { format!(" +{}f", shot.hold_end) } else { String::new() };
    let dur_txt = format!("{trimmed}f / {}f{hold_str}", shot.source_frames);
    ui.painter().text(
        pos2(rect.left() + 6.0, rect.bottom() - 10.0),
        egui::Align2::LEFT_CENTER,
        dur_txt,
        egui::FontId::monospace(9.5),
        t.text_dim.gamma_multiply(alpha),
    );
}

#[allow(clippy::too_many_arguments)]
fn interact_card_body(
    ui: &mut egui::Ui,
    t: &Tokens,
    seq: &ShotSequencerUiState,
    idx: usize,
    shot: &ShotClip,
    span: Option<ShotOutputSpan>,
    rect: Rect,
    resp: &egui::Response,
    c: &mut SequencerCollect,
) {
    let eye_rect = Rect::from_min_size(pos2(rect.right() - 22.0, rect.top() + 58.0), vec2(18.0, 18.0));
    let eye_resp = ui.interact(eye_rect, egui::Id::unique(("seq-card-eye", shot.id)), Sense::click());
    let eye_icon = if shot.enabled { "eye" } else { "eye-off" };
    crate::icons::paint(ui, eye_rect, eye_icon, 12.0, if shot.enabled { t.icon } else { t.text_faint });
    let eye_lbl = format!("Toggle shot {} enabled", idx + 1);
    eye_resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, eye_lbl.clone()));
    if eye_resp.clicked() {
        c.toggle_enable_clip = Some(shot.id);
    }

    if resp.double_clicked() {
        c.open_clip_tab = Some(shot.id);
    } else if resp.clicked() {
        c.select_clip = Some(shot.id);
        if let Some(sp) = span {
            c.jump_frame = Some(sp.start_out);
        }
    }
    if resp.drag_started() && seq.trim_drag.is_none() {
        c.set_reorder_drag = Some(Some(ReorderCardDrag {
            clip_id: shot.id,
            from_idx: idx,
            target_idx: idx,
        }));
    }
    if resp.drag_stopped()
        && let Some(drag) = seq.reorder_drag
        && drag.clip_id == shot.id
    {
        if drag.target_idx != drag.from_idx {
            c.reorder_clip = Some((drag.from_idx, drag.target_idx));
        }
        c.set_reorder_drag = Some(None);
    }
}

fn paint_card_status(ui: &egui::Ui, t: &Tokens, thumb_rect: Rect, status: Option<&ShotProxyStatus>) {
    match status {
        Some(ShotProxyStatus::UpToDate { .. }) => {
            ui.painter().circle_filled(pos2(thumb_rect.right() - 6.0, thumb_rect.top() + 6.0), 4.0, Color32::from_rgb(66, 200, 110));
        }
        Some(ShotProxyStatus::Modified | ShotProxyStatus::Queued) => {
            ui.painter().circle_filled(pos2(thumb_rect.right() - 6.0, thumb_rect.top() + 6.0), 4.0, Color32::from_rgb(240, 195, 55));
        }
        Some(ShotProxyStatus::Building { done, total }) => {
            let frac = if *total == 0 { 0.0 } else { (*done as f32 / *total as f32).clamp(0.0, 1.0) };
            let bar_bg = Rect::from_min_max(pos2(thumb_rect.left() + 2.0, thumb_rect.bottom() - 6.0), pos2(thumb_rect.right() - 2.0, thumb_rect.bottom() - 2.0));
            ui.painter().rect_filled(bar_bg, CornerRadius::same(2), t.field);
            let fill = Rect::from_min_max(bar_bg.min, pos2(bar_bg.left() + bar_bg.width() * frac, bar_bg.bottom()));
            ui.painter().rect_filled(fill, CornerRadius::same(2), t.accent);
        }
        Some(ShotProxyStatus::Missing | ShotProxyStatus::Error(_)) => {
            ui.painter().circle_filled(pos2(thumb_rect.right() - 6.0, thumb_rect.top() + 6.0), 4.0, Color32::from_rgb(230, 75, 70));
        }
        None => {}
    }
}

fn interact_card_trim_handles(
    ui: &egui::Ui,
    t: &Tokens,
    seq: &ShotSequencerUiState,
    shot: &ShotClip,
    rect: Rect,
    c: &mut SequencerCollect,
) {
    let left_r = Rect::from_min_max(rect.left_top(), pos2(rect.left() + EDGE_HANDLE_W, rect.bottom()));
    let right_r = Rect::from_min_max(pos2(rect.right() - EDGE_HANDLE_W, rect.top()), rect.right_bottom());

    for (is_left, hrect, salt) in [(true, left_r, "L"), (false, right_r, "R")] {
        let hresp = ui.interact(hrect, egui::Id::unique(("seq-trim", shot.id, salt)), Sense::drag());
        if hresp.hovered() || hresp.dragged() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
            ui.painter().rect_filled(hrect, CornerRadius::same(2), t.accent.gamma_multiply(0.35));
        }
        if hresp.drag_started() {
            let sx = hresp.interact_pointer_pos().map_or(hrect.center().x, |p| p.x);
            c.set_trim_drag = Some(Some(TrimEdgeDrag {
                clip_id: shot.id,
                is_left,
                orig_in: shot.trim_in,
                orig_out: shot.trim_out,
                start_x: sx,
                cur_in: shot.trim_in,
                cur_out: shot.trim_out,
            }));
        }
        if hresp.dragged()
            && let Some(mut td) = seq.trim_drag
            && td.clip_id == shot.id
            && td.is_left == is_left
        {
            if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                c.set_trim_drag = Some(None);
            } else if let Some(pos) = hresp.interact_pointer_pos() {
                let delta = ((pos.x - td.start_x) / 6.0).round() as isize;
                if is_left {
                    let ni = (td.orig_in as isize + delta).clamp(0, (td.orig_out.saturating_sub(1)) as isize) as usize;
                    td.cur_in = ni;
                } else {
                    let no = (td.orig_out as isize + delta).clamp((td.orig_in + 1) as isize, shot.source_frames as isize) as usize;
                    td.cur_out = no;
                }
                paint_trim_badge(ui, t, rect, td);
                c.set_trim_drag = Some(Some(td));
            }
        }
        if hresp.drag_stopped()
            && let Some(td) = seq.trim_drag
            && td.clip_id == shot.id
            && td.is_left == is_left
        {
            if td.cur_in != td.orig_in || td.cur_out != td.orig_out {
                c.set_trim = Some((shot.id, td.cur_in, td.cur_out));
            }
            c.set_trim_drag = Some(None);
        }
    }
}

fn paint_trim_badge(ui: &egui::Ui, t: &Tokens, rect: Rect, td: TrimEdgeDrag) {
    let text = if td.is_left {
        format!("In: F{}", td.cur_in + 1)
    } else {
        format!("Out: F{}", td.cur_out)
    };
    let galley = ui.painter().layout_no_wrap(text, egui::FontId::monospace(10.0), t.primary_text);
    let badge = Rect::from_center_size(pos2(rect.center().x, rect.top() + 14.0), vec2(galley.size().x + 10.0, 16.0));
    ui.painter().rect_filled(badge, CornerRadius::same(3), t.primary_bg);
    ui.painter().galley(pos2(badge.left() + 5.0, badge.center().y - galley.size().y * 0.5), galley, t.primary_text);
}

fn draw_transition_junction(
    ui: &mut egui::Ui,
    t: &Tokens,
    idx: usize,
    shot: &ShotClip,
    c: &mut SequencerCollect,
) {
    let badge = shot.transition_out.short_badge();
    let active = !shot.transition_out.is_cut();
    let fill = if active { t.accent_soft } else { t.field };
    let stroke = if active { Stroke::new(1.0, t.accent) } else { Stroke::new(1.0, t.field_border) };
    let btn = egui::Button::new(RichText::new(badge).monospace().small().color(if active { t.accent_text } else { t.text_dim }))
        .fill(fill)
        .stroke(stroke)
        .min_size(vec2(52.0, 22.0));
    let resp = ui.add(btn).on_hover_text(tl!("Left-click: cycle transition | Right-click: edit"));
    let access_name = format!("Transition after shot {}", idx + 1);
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, access_name.clone()));
    if resp.clicked() {
        c.set_transition = Some((shot.id, shot.transition_out.next_cycle()));
    }
    resp.context_menu(|ui| {
        let cur = shot.transition_out;
        for opt in [
            ShotTransition::Cut,
            ShotTransition::CrossDissolve { frames: cur.frames().clamp(1, 240).max(8) },
            ShotTransition::FadeToBlack { frames: cur.frames().clamp(1, 240).max(6) },
            ShotTransition::FadeToWhite { frames: cur.frames().clamp(1, 240).max(6) },
        ] {
            if ui.button(opt.label()).clicked() {
                c.set_transition = Some((shot.id, opt));
                ui.close();
            }
        }
    });
}

fn draw_master_audio_strip(
    ui: &mut egui::Ui,
    t: &Tokens,
    seq: &ShotSequencerUiState,
    height: f32,
    c: &mut SequencerCollect,
) {
    ui.allocate_ui_with_layout(vec2(ui.available_width(), height), egui::Layout::left_to_right(egui::Align::Center), |ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        let (icon_rect, _) = ui.allocate_exact_size(vec2(16.0, 16.0), Sense::hover());
        crate::icons::paint(ui, icon_rect, "audio-wave", 14.0, t.accent);
        ui.label(RichText::new(tl!("Master Audio")).strong().small().color(t.text));
        if ui.button(tl!("Load...")).clicked() {
            c.load_master_audio_dialog = true;
        }
        if let Some(ma) = &seq.project.master_audio {
            draw_master_audio_controls(ui, t, ma, c);
        }
        let wf_w = ui.available_width().max(80.0);
        draw_master_audio_waveform(ui, t, seq, vec2(wf_w, (height - 8.0).max(24.0)), c);
    });
}

fn draw_master_audio_controls(ui: &mut egui::Ui, t: &Tokens, ma: &MasterAudioSpec, c: &mut SequencerCollect) {
    let fname = Path::new(&ma.path)
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "audio".into());
    let short_name = if fname.chars().count() > 16 {
        let head: String = fname.chars().take(13).collect();
        format!("{head}...")
    } else {
        fname
    };
    ui.label(RichText::new(short_name).small().color(t.text_dim));

    let mute_btn = if ma.muted {
        egui::Button::new(RichText::new("M").small().color(t.primary_text)).fill(t.warning)
    } else {
        egui::Button::new(RichText::new("M").small())
    };
    let mute_resp = ui.add(mute_btn).on_hover_text(tl!("Mute Master Audio"));
    mute_resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, "Mute Master Audio"));
    if mute_resp.clicked() {
        c.toggle_master_audio_mute = true;
    }

    let mut gain_pct = (ma.gain.clamp(0.0, 2.0) * 100.0).round() as i32;
    if ui.add(egui::DragValue::new(&mut gain_pct).range(0..=200).prefix("Vol ").suffix("%")).changed() {
        c.set_master_audio_gain_coalesced = Some((gain_pct as f32 / 100.0).clamp(0.0, 2.0));
    }

    let mut offset = ma.offset_sec.clamp(-600.0, 600.0);
    if ui.add(egui::DragValue::new(&mut offset).range(-600.0..=600.0).speed(0.1).prefix("Off ").suffix("s")).changed() {
        c.set_master_audio_offset_coalesced = Some(offset);
    }

    if crate::icons::button(ui, "x", 18.0, false, tl!("Clear Master Audio")).clicked() {
        c.clear_master_audio = true;
    }
}

fn draw_master_audio_waveform(
    ui: &mut egui::Ui,
    t: &Tokens,
    seq: &ShotSequencerUiState,
    size: egui::Vec2,
    c: &mut SequencerCollect,
) {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click_and_drag());
    ui.painter().rect_filled(rect, CornerRadius::same(3), t.field);
    ui.painter().rect_stroke(rect, CornerRadius::same(3), Stroke::new(1.0, t.field_border), StrokeKind::Inside);

    let total = seq.total_frames();
    if let (Some(ma), Some((_, asset))) = (&seq.project.master_audio, &seq.runtime.master_audio_asset) {
        let fps = f64::from(seq.project.output_fps.clamp(1.0, 120.0));
        let total_sec = if total > 0 { total as f64 / fps } else { asset.duration_seconds().max(0.1) };
        let cols = (rect.width().floor() as usize).clamp(16, 360);
        let step_sec = total_sec / cols as f64;
        let start_src_sec = -ma.offset_sec;
        let mut peaks = Vec::with_capacity(cols);
        asset.query_min_max_uniform(start_src_sec, step_sec, cols, &mut peaks);

        let mid_y = rect.center().y;
        let half_h = (rect.height() * 0.44).max(2.0);
        let wf_col = if ma.muted { t.text_dim.gamma_multiply(0.35) } else { t.accent.gamma_multiply(0.85) };
        let col_w = rect.width() / cols as f32;
        for (i, &(lo, hi)) in peaks.iter().enumerate() {
            let amp_lo = (lo.clamp(-1.0, 0.0).abs() * half_h).max(0.5);
            let amp_hi = (hi.clamp(0.0, 1.0) * half_h).max(0.5);
            if lo == 0.0 && hi == 0.0 {
                continue;
            }
            let x = rect.left() + (i as f32 + 0.5) * col_w;
            ui.painter().line_segment([pos2(x, mid_y - amp_hi), pos2(x, mid_y + amp_lo)], Stroke::new(1.0, wf_col));
        }
    } else if seq.runtime.master_audio_loading.is_some() {
        ui.painter().text(rect.center(), egui::Align2::CENTER_CENTER, tl!("Decoding master audio..."), egui::FontId::proportional(11.0), t.text_dim);
    } else {
        ui.painter().text(rect.center(), egui::Align2::CENTER_CENTER, tl!("No master audio loaded"), egui::FontId::proportional(11.0), t.text_dim);
    }

    if total > 0 {
        let frac = if total <= 1 { 0.0 } else { seq.playhead_frame as f32 / (total - 1) as f32 };
        let px = rect.left() + frac.clamp(0.0, 1.0) * rect.width();
        ui.painter().line_segment([pos2(px, rect.top() + 1.0), pos2(px, rect.bottom() - 1.0)], Stroke::new(1.5, t.accent));
        if (resp.clicked() || resp.dragged())
            && let Some(pos) = resp.interact_pointer_pos()
        {
            let norm = ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0);
            let target = (norm * (total.saturating_sub(1) as f32)).round() as usize;
            c.jump_frame = Some(target);
        }
    }
}

fn platform_encoder_choices() -> &'static [VideoEncoderChoice] {
    if cfg!(windows) {
        &[
            VideoEncoderChoice::Auto,
            VideoEncoderChoice::Cpu,
            VideoEncoderChoice::Nvenc,
            VideoEncoderChoice::Amf,
            VideoEncoderChoice::Qsv,
            VideoEncoderChoice::MediaFoundation,
        ]
    } else if cfg!(target_os = "macos") {
        &[VideoEncoderChoice::Auto, VideoEncoderChoice::Cpu, VideoEncoderChoice::VideoToolbox]
    } else {
        &[VideoEncoderChoice::Auto, VideoEncoderChoice::Cpu, VideoEncoderChoice::Nvenc, VideoEncoderChoice::Qsv]
    }
}

fn encoder_choice_label(enc: VideoEncoderChoice) -> &'static str {
    match enc {
        VideoEncoderChoice::Auto => "Auto (GPU -> CPU)",
        VideoEncoderChoice::Cpu => "CPU (libx264)",
        VideoEncoderChoice::Nvenc => "NVIDIA NVENC",
        VideoEncoderChoice::Amf => "AMD AMF",
        VideoEncoderChoice::Qsv => "Intel QSV",
        VideoEncoderChoice::MediaFoundation => "Windows Media Foundation (GPU)",
        VideoEncoderChoice::VideoToolbox => "Apple VideoToolbox",
    }
}

fn video_preset_label(p: PlayblastVideoPreset) -> &'static str {
    match p {
        PlayblastVideoPreset::Fast => "Fast",
        PlayblastVideoPreset::Balanced => "Balanced",
        PlayblastVideoPreset::High => "High",
    }
}

fn draw_export_modal(ctx: &egui::Context, t: &Tokens, seq: &ShotSequencerUiState, c: &mut SequencerCollect) {
    let mut open = seq.export_modal_open;
    let running = seq.runtime.export_worker.is_some();
    egui::Window::new(tl!("Export Sequence"))
        .id(egui::Id::unique("shot-seq-export-modal"))
        .open(&mut open)
        .collapsible(false)
        .resizable(false)
        .default_width(380.0)
        .show(ctx, |ui| {
            draw_export_modal_options(ui, seq, running, c);
            ui.separator();
            draw_export_modal_footer(ui, t, seq, c);
        });
    if !open && !running {
        c.close_export_modal = true;
    }
}

fn draw_export_modal_options(ui: &mut egui::Ui, seq: &ShotSequencerUiState, running: bool, c: &mut SequencerCollect) {
    let cfg = &seq.export_cfg;
    ui.add_enabled_ui(!running, |ui| {
        ui.horizontal(|ui| {
            ui.label(tl!("Mode"));
            for mode in [SequenceExportMode::FullFilm, SequenceExportMode::BatchShots] {
                if ui.selectable_label(cfg.mode == mode, mode.label()).clicked() && cfg.mode != mode {
                    c.set_export_mode = Some(mode);
                }
            }
        });
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(tl!("Format"));
            craft_ui::ComboBox::from_id_salt(egui::Id::unique("seq-exp-format"))
                .selected_text(cfg.format.label())
                .width(140.0)
                .show_ui(ui, |ui| {
                    for fmt in [SequenceVideoFormat::Mp4, SequenceVideoFormat::Mov] {
                        if ui.selectable_label(cfg.format == fmt, fmt.label()).clicked() && cfg.format != fmt {
                            c.set_export_format = Some(fmt);
                        }
                    }
                });
            ui.label(tl!("Preset"));
            craft_ui::ComboBox::from_id_salt(egui::Id::unique("seq-exp-preset"))
                .selected_text(video_preset_label(cfg.video_preset))
                .width(96.0)
                .show_ui(ui, |ui| {
                    for preset in [PlayblastVideoPreset::Fast, PlayblastVideoPreset::Balanced, PlayblastVideoPreset::High] {
                        if ui.selectable_label(cfg.video_preset == preset, video_preset_label(preset)).clicked()
                            && cfg.video_preset != preset
                        {
                            c.set_export_preset = Some(preset);
                        }
                    }
                });
        });
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(tl!("Encoder"));
            craft_ui::ComboBox::from_id_salt(egui::Id::unique("seq-exp-encoder"))
                .selected_text(encoder_choice_label(cfg.encoder))
                .width(220.0)
                .show_ui(ui, |ui| {
                    for &enc in platform_encoder_choices() {
                        if ui.selectable_label(cfg.encoder == enc, encoder_choice_label(enc)).clicked() && cfg.encoder != enc {
                            c.set_export_encoder = Some(enc);
                        }
                    }
                });
        });
        ui.add_space(6.0);
        let mut burn_en = cfg.burn_in_enabled;
        if ui.checkbox(&mut burn_en, tl!("Film Burn-In Overlay")).changed() {
            c.set_export_burn_in = Some(burn_en);
        }
        if cfg.burn_in_enabled {
            ui.horizontal(|ui| {
                ui.label(tl!("Placement"));
                craft_ui::ComboBox::from_id_salt(egui::Id::unique("seq-exp-burn-place"))
                    .selected_text(cfg.burn_in_placement.label())
                    .width(210.0)
                    .show_ui(ui, |ui| {
                        for pl in [BurnInPlacement::OutsideFrame, BurnInPlacement::Overlay] {
                            if ui.selectable_label(cfg.burn_in_placement == pl, pl.label()).clicked()
                                && cfg.burn_in_placement != pl
                            {
                                c.set_export_burn_in_placement = Some(pl);
                            }
                        }
                    });
            });
            ui.horizontal(|ui| {
                let lbl = ui.label(tl!("Custom Note"));
                let mut note = cfg.burn_in_note.clone();
                if ui
                    .add(egui::TextEdit::singleline(&mut note).desired_width(220.0).char_limit(96))
                    .labelled_by(lbl.id)
                    .changed()
                {
                    c.set_export_burn_in_note = Some(note);
                }
            });
        }
    });
}

fn draw_export_modal_footer(ui: &mut egui::Ui, t: &Tokens, seq: &ShotSequencerUiState, c: &mut SequencerCollect) {
    if let Some(worker) = &seq.runtime.export_worker {
        ui.add(egui::ProgressBar::new(worker.progress.fraction.clamp(0.0, 1.0)).show_percentage());
        ui.label(RichText::new(&worker.progress.stage).small().color(t.text_dim));
        ui.add_space(4.0);
        if ui.button(tl!("Cancel")).clicked() {
            c.cancel_export = true;
        }
        return;
    }
    if let Some((msg, is_err)) = &seq.export_summary {
        let col = if *is_err { t.warning } else { t.accent_text };
        ui.label(RichText::new(msg).small().color(col));
        ui.add_space(4.0);
    }
    ui.horizontal(|ui| {
        let btn_lbl = match seq.export_cfg.mode {
            SequenceExportMode::FullFilm => tl!("Export Film..."),
            SequenceExportMode::BatchShots => tl!("Choose Folder & Export..."),
        };
        let can_export = seq.total_frames() > 0;
        let primary = egui::Button::new(RichText::new(btn_lbl).color(t.primary_text)).fill(t.primary_bg);
        if ui.add_enabled(can_export, primary).clicked() {
            c.trigger_export_picker = true;
        }
        if ui.button(tl!("Close")).clicked() {
            c.close_export_modal = true;
        }
    });
}

fn update_reorder_target_from_pointer(
    ui: &egui::Ui,
    seq: &ShotSequencerUiState,
    card_rects: &[(usize, Rect)],
    c: &mut SequencerCollect,
) {
    let Some(mut drag) = seq.reorder_drag else {
        return;
    };
    if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
        c.set_reorder_drag = Some(None);
        return;
    }
    let Some(pos) = ui.input(|i| i.pointer.interact_pos().or_else(|| i.pointer.latest_pos())) else {
        return;
    };
    let target = card_rects
        .iter()
        .find(|(_, r)| pos.x < r.center().x)
        .map_or(card_rects.len().saturating_sub(1), |(i, _)| *i);
    if target != drag.target_idx {
        drag.target_idx = target;
        c.set_reorder_drag = Some(Some(drag));
    }
}

fn paint_reorder_insertion_bar(ui: &egui::Ui, t: &Tokens, card_rects: &[(usize, Rect)], target_idx: usize) {
    let Some((_, r)) = card_rects.get(target_idx).or_else(|| card_rects.last()) else {
        return;
    };
    let x = if target_idx < card_rects.len() { r.left() - 2.0 } else { r.right() + 2.0 };
    ui.painter().line_segment([pos2(x, r.top()), pos2(x, r.bottom())], Stroke::new(2.5, t.accent));
}

fn apply_sequencer_collect(app: &mut PhotocraftApp, ctx: &egui::Context, c: SequencerCollect) {
    apply_sequencer_drag_and_nav(app, &c);
    let audio_edited = apply_sequencer_project_edits(app, &c);
    apply_sequencer_export_modal_actions(app, &c);
    apply_sequencer_file_actions(app, ctx, &c);
    if audio_edited && app.ui.timeline.shot_sequencer.playing {
        sync_start_sequencer_audio(app);
    }
}

fn apply_sequencer_drag_and_nav(app: &mut PhotocraftApp, c: &SequencerCollect) {
    let mut start_audio = false;
    let mut stop_audio = false;
    {
        let seq = &mut app.ui.timeline.shot_sequencer;
        if let Some(td) = c.set_trim_drag {
            seq.trim_drag = td;
        }
        if let Some(rd) = c.set_reorder_drag {
            seq.reorder_drag = rd;
        }
        if let Some(id) = c.select_clip {
            seq.selected_clip_id = Some(id);
        }
        if let Some(lp) = c.set_loop {
            seq.loop_playback = lp;
            if seq.playing {
                start_audio = true;
            }
        }
        if c.toggle_play {
            if seq.total_frames() > 0 {
                seq.playing = !seq.playing;
                seq.play_accum_sec = 0.0;
                if seq.playing {
                    start_audio = true;
                } else {
                    stop_audio = true;
                }
            } else {
                seq.playing = false;
                stop_audio = true;
            }
        }
        if let Some(frame) = c.jump_frame {
            seq.playing = false;
            seq.playhead_frame = frame;
            seq.clamp_playhead();
            stop_audio = true;
        }
        if c.prev_shot || c.next_shot {
            seq.playing = false;
            let spans = compute_shot_spans(&seq.project);
            let cur = seq.playhead_frame;
            if c.prev_shot {
                if let Some(prev) = spans.iter().rev().find(|s| s.start_out < cur) {
                    seq.playhead_frame = prev.start_out;
                } else {
                    seq.playhead_frame = 0;
                }
            } else if let Some(next) = spans.iter().find(|s| s.start_out > cur) {
                seq.playhead_frame = next.start_out;
            }
            seq.clamp_playhead();
            stop_audio = true;
        }
    }
    if stop_audio {
        app.audio_player.stop_external();
    } else if start_audio {
        sync_start_sequencer_audio(app);
    }
}

fn apply_sequencer_project_edits(app: &mut PhotocraftApp, c: &SequencerCollect) -> bool {
    let seq = &mut app.ui.timeline.shot_sequencer;
    let mut audio_edited = false;
    if c.undo && seq.history.undo(&mut seq.project) {
        seq.clamp_playhead();
        seq.enqueue_all_shots();
        seq.sync_master_audio_runtime();
        audio_edited = true;
    }
    if c.redo && seq.history.redo(&mut seq.project) {
        seq.clamp_playhead();
        seq.enqueue_all_shots();
        seq.sync_master_audio_runtime();
        audio_edited = true;
    }
    if let Some((w, h)) = c.set_output_dims {
        let before = seq.project.clone();
        seq.project.output_width = w.clamp(16, 8192);
        seq.project.output_height = h.clamp(16, 8192);
        seq.history.record_edit(before);
        seq.runtime.frame_lru.clear();
        seq.runtime.last_preview_key = None;
        seq.enqueue_all_shots();
    }
    if let Some((w, h)) = c.set_output_dims_coalesced {
        let before = seq.project.clone();
        seq.project.output_width = w.clamp(16, 8192);
        seq.project.output_height = h.clamp(16, 8192);
        seq.history.record_edit_coalesced("output_dims", before);
        seq.runtime.frame_lru.clear();
        seq.runtime.last_preview_key = None;
        seq.enqueue_all_shots();
    }
    if let Some(fps) = c.set_output_fps {
        let before = seq.project.clone();
        seq.project.output_fps = fps.clamp(1.0, 120.0);
        seq.history.record_edit(before);
        seq.clamp_playhead();
        audio_edited = true;
    }
    audio_edited |= apply_sequencer_clip_prop_edits(seq, c);
    audio_edited |= apply_sequencer_master_audio_edits(seq, c);
    audio_edited |= apply_sequencer_clip_list_edits(seq, c);
    if c.refresh_modified {
        seq.poll_modified_shots(true);
    }
    audio_edited
}

fn apply_sequencer_clip_prop_edits(seq: &mut ShotSequencerUiState, c: &SequencerCollect) -> bool {
    let mut audio_edited = false;
    if let Some((id, tin, tout)) = c.set_trim {
        let before = seq.project.clone();
        if let Some(shot) = seq.project.shots.iter_mut().find(|s| s.id == id) {
            shot.trim_in = tin;
            shot.trim_out = tout;
            shot.sanitize();
            seq.history.record_edit(before);
            seq.clamp_playhead();
            audio_edited = true;
        }
    }
    if let Some((id, tin, tout)) = c.set_trim_coalesced {
        let before = seq.project.clone();
        if let Some(shot) = seq.project.shots.iter_mut().find(|s| s.id == id) {
            shot.trim_in = tin;
            shot.trim_out = tout;
            shot.sanitize();
            seq.history.record_edit_coalesced(&format!("trim:{id}"), before);
            seq.clamp_playhead();
            audio_edited = true;
        }
    }
    if let Some((id, hold)) = c.set_hold_end_coalesced {
        let before = seq.project.clone();
        if let Some(shot) = seq.project.shots.iter_mut().find(|s| s.id == id) {
            shot.hold_end = hold;
            shot.sanitize();
            seq.history.record_edit_coalesced(&format!("hold:{id}"), before);
            seq.clamp_playhead();
            audio_edited = true;
        }
    }
    if let Some((id, tr)) = c.set_transition {
        let before = seq.project.clone();
        if let Some(shot) = seq.project.shots.iter_mut().find(|s| s.id == id) {
            shot.transition_out = tr.sanitized();
            seq.history.record_edit(before);
            seq.clamp_playhead();
            audio_edited = true;
        }
    }
    if let Some((id, frames)) = c.set_transition_frames_coalesced {
        let before = seq.project.clone();
        if let Some(shot) = seq.project.shots.iter_mut().find(|s| s.id == id) {
            shot.transition_out = shot.transition_out.with_frames(frames).sanitized();
            seq.history.record_edit_coalesced(&format!("tr_frames:{id}"), before);
            seq.clamp_playhead();
            audio_edited = true;
        }
    }
    if let Some((id, color)) = c.set_label_color {
        let before = seq.project.clone();
        if let Some(shot) = seq.project.shots.iter_mut().find(|s| s.id == id) {
            shot.label_color = color;
            seq.history.record_edit(before);
        }
    }
    if let Some((id, note)) = &c.set_note_coalesced {
        let before = seq.project.clone();
        if let Some(shot) = seq.project.shots.iter_mut().find(|s| s.id == *id) {
            shot.note = note.clone();
            shot.sanitize();
            seq.history.record_edit_coalesced(&format!("note:{id}"), before);
        }
    }
    if let Some(id) = c.toggle_shot_audio_mute {
        let before = seq.project.clone();
        if let Some(shot) = seq.project.shots.iter_mut().find(|s| s.id == id) {
            shot.audio_muted = !shot.audio_muted;
            seq.history.record_edit(before);
            audio_edited = true;
        }
    }
    if let Some((id, gain)) = c.set_shot_audio_gain_coalesced {
        let before = seq.project.clone();
        if let Some(shot) = seq.project.shots.iter_mut().find(|s| s.id == id) {
            shot.audio_gain = gain.clamp(0.0, 2.0);
            seq.history.record_edit_coalesced(&format!("shot_audio_gain:{id}"), before);
            audio_edited = true;
        }
    }
    audio_edited
}

fn apply_sequencer_master_audio_edits(seq: &mut ShotSequencerUiState, c: &SequencerCollect) -> bool {
    let mut edited = false;
    if c.toggle_master_audio_mute
        && seq.project.master_audio.is_some()
    {
        let before = seq.project.clone();
        if let Some(ma) = &mut seq.project.master_audio {
            ma.muted = !ma.muted;
        }
        seq.history.record_edit(before);
        edited = true;
    }
    if let Some(gain) = c.set_master_audio_gain_coalesced
        && seq.project.master_audio.is_some()
    {
        let before = seq.project.clone();
        if let Some(ma) = &mut seq.project.master_audio {
            ma.gain = gain.clamp(0.0, 2.0);
        }
        seq.history.record_edit_coalesced("master_audio_gain", before);
        edited = true;
    }
    if let Some(offset) = c.set_master_audio_offset_coalesced
        && seq.project.master_audio.is_some()
    {
        let before = seq.project.clone();
        if let Some(ma) = &mut seq.project.master_audio {
            ma.offset_sec = offset.clamp(-600.0, 600.0);
        }
        seq.history.record_edit_coalesced("master_audio_offset", before);
        edited = true;
    }
    if c.clear_master_audio && seq.project.master_audio.is_some() {
        let before = seq.project.clone();
        seq.project.master_audio = None;
        seq.runtime.master_audio_asset = None;
        seq.runtime.master_audio_loading = None;
        seq.runtime.cached_mix = None;
        seq.history.record_edit(before);
        edited = true;
    }
    edited
}

fn apply_sequencer_clip_list_edits(seq: &mut ShotSequencerUiState, c: &SequencerCollect) -> bool {
    let mut audio_edited = false;
    if let Some(id) = c.toggle_enable_clip {
        let before = seq.project.clone();
        if let Some(shot) = seq.project.shots.iter_mut().find(|s| s.id == id) {
            shot.enabled = !shot.enabled;
            seq.history.record_edit(before);
            seq.clamp_playhead();
            audio_edited = true;
        }
    }
    if let Some(id) = c.duplicate_clip
        && let Some(pos) = seq.project.shots.iter().position(|s| s.id == id)
    {
        let before = seq.project.clone();
        let mut dup = seq.project.shots[pos].clone();
        dup.id = seq.project.alloc_clip_id();
        dup.name = format!("{} Copy", dup.name);
        let new_id = dup.id;
        seq.project.shots.insert(pos + 1, dup);
        seq.history.record_edit(before);
        seq.selected_clip_id = Some(new_id);
        seq.enqueue_clip(new_id);
        seq.clamp_playhead();
        audio_edited = true;
    }
    if let Some(id) = c.remove_clip
        && let Some(pos) = seq.project.shots.iter().position(|s| s.id == id)
    {
        let before = seq.project.clone();
        seq.project.shots.remove(pos);
        seq.proxy_status.remove(&id);
        seq.last_fingerprints.remove(&id);
        seq.runtime.thumb_tex.remove(&id);
        seq.runtime.shot_audios.remove(&id);
        seq.runtime.shot_has_audio.remove(&id);
        seq.runtime.shot_audio_epoch = seq.runtime.shot_audio_epoch.saturating_add(1);
        seq.runtime.cached_mix = None;
        seq.history.record_edit(before);
        seq.selected_clip_id = seq.project.shots.get(pos.min(seq.project.shots.len().saturating_sub(1))).map(|s| s.id);
        seq.clamp_playhead();
        audio_edited = true;
    }
    if let Some((from, to)) = c.reorder_clip
        && from < seq.project.shots.len()
        && to < seq.project.shots.len()
        && from != to
    {
        let before = seq.project.clone();
        let moved = seq.project.shots.remove(from);
        seq.project.shots.insert(to, moved);
        seq.history.record_edit(before);
        seq.clamp_playhead();
        audio_edited = true;
    }
    audio_edited
}

fn apply_sequencer_export_modal_actions(app: &mut PhotocraftApp, c: &SequencerCollect) {
    let seq = &mut app.ui.timeline.shot_sequencer;
    if c.open_export_modal {
        seq.export_modal_open = true;
        seq.export_summary = None;
    }
    if c.close_export_modal && seq.runtime.export_worker.is_none() {
        seq.export_modal_open = false;
    }
    if let Some(mode) = c.set_export_mode {
        seq.export_cfg.mode = mode;
    }
    if let Some(fmt) = c.set_export_format {
        seq.export_cfg.format = fmt;
    }
    if let Some(preset) = c.set_export_preset {
        seq.export_cfg.video_preset = preset;
    }
    if let Some(enc) = c.set_export_encoder {
        seq.export_cfg.encoder = enc;
    }
    if let Some(en) = c.set_export_burn_in {
        seq.export_cfg.burn_in_enabled = en;
    }
    if let Some(pl) = c.set_export_burn_in_placement {
        seq.export_cfg.burn_in_placement = pl;
    }
    if let Some(note) = &c.set_export_burn_in_note {
        seq.export_cfg.burn_in_note = note.clone();
    }
    if c.cancel_export
        && let Some(worker) = &seq.runtime.export_worker
    {
        worker.cancel.store(true, Ordering::Release);
        worker.job_ctx.cancel();
    }
    if c.trigger_export_picker {
        trigger_export_dialog(app);
    }
}

fn apply_sequencer_file_actions(app: &mut PhotocraftApp, _ctx: &egui::Context, c: &SequencerCollect) {
    if c.new_seq {
        app.ui.timeline.shot_sequencer.reset_new();
        app.audio_player.stop_external();
    }
    if c.save_seq {
        if let Some(path) = app.ui.timeline.shot_sequencer.seq_path.clone() {
            if let Err(e) = app.ui.timeline.shot_sequencer.save_sequence_to(&path) {
                app.ui.timeline.shot_sequencer.status_hint = Some((e, true));
            }
        } else {
            trigger_save_as_dialog(app);
        }
    }
    if c.save_seq_as {
        trigger_save_as_dialog(app);
    }
    if c.open_seq_dialog {
        trigger_open_seq_dialog(app);
    }
    if c.add_current_doc {
        add_current_document_to_sequencer(app);
    }
    if c.add_shots_dialog {
        trigger_add_shots_dialog(app);
    }
    if c.new_shot_dialog {
        trigger_new_shot_dialog(app);
    }
    if c.load_master_audio_dialog {
        trigger_load_master_audio_dialog(app);
    }
    if let Some(clip_id) = c.open_clip_tab {
        open_clip_in_tab(app, clip_id);
    }
    if let Some(clip_id) = c.relink_clip {
        trigger_relink_dialog(app, clip_id);
    }
}

fn initial_seq_dir(app: &PhotocraftApp) -> Option<String> {
    app.ui
        .timeline
        .shot_sequencer
        .seq_path
        .as_deref()
        .and_then(Path::parent)
        .filter(|p| !p.as_os_str().is_empty())
        .map(|p| p.to_string_lossy().into_owned())
}

fn trigger_open_seq_dialog(app: &mut PhotocraftApp) {
    let initial_dir = initial_seq_dir(app);
    let _ = app.ask_file(
        FileDialogRequest::Open {
            multiple: false,
            initial_dir,
            extensions: Some(vec!["pcseq".into()]),
        },
        |app, answer| {
            if let FileDialogAnswer::Paths(paths) = answer
                && let Some(first) = paths.first()
            {
                app.audio_player.stop_external();
                if let Err(e) = app.ui.timeline.shot_sequencer.load_sequence_path(Path::new(first)) {
                    app.ui.timeline.shot_sequencer.status_hint = Some((e, true));
                }
            }
            Ok(json!({}))
        },
    );
}

fn trigger_load_master_audio_dialog(app: &mut PhotocraftApp) {
    let initial_dir = initial_seq_dir(app);
    let _ = app.ask_file(
        FileDialogRequest::Open {
            multiple: false,
            initial_dir,
            extensions: Some(vec!["wav".into(), "mp3".into(), "ogg".into(), "flac".into()]),
        },
        |app, answer| {
            if let FileDialogAnswer::Paths(paths) = answer
                && let Some(first) = paths.first()
            {
                let path = PathBuf::from(first);
                let seq = &mut app.ui.timeline.shot_sequencer;
                let before = seq.project.clone();
                seq.project.master_audio = Some(MasterAudioSpec {
                    path: first.replace('\\', "/"),
                    offset_sec: 0.0,
                    gain: 1.0,
                    muted: false,
                });
                seq.history.record_edit(before);
                seq.start_loading_master_audio(path);
            }
            Ok(json!({}))
        },
    );
}

fn trigger_export_dialog(app: &mut PhotocraftApp) {
    let (mode, ext, stem) = {
        let seq = &app.ui.timeline.shot_sequencer;
        let stem = seq
            .seq_path
            .as_deref()
            .and_then(Path::file_stem)
            .map(|s| s.to_string_lossy().into_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "Sequence".into());
        (seq.export_cfg.mode, seq.export_cfg.format.ext(), stem)
    };
    match mode {
        SequenceExportMode::FullFilm => {
            let suggested = format!("{stem}.{ext}");
            let _ = app.pick_export(&suggested, |app, path| {
                start_sequence_export_worker(app, PathBuf::from(path));
                Ok(json!({}))
            });
        }
        SequenceExportMode::BatchShots => {
            let _ = app.ask_folder(|app, folder| {
                start_sequence_export_worker(app, PathBuf::from(folder));
                Ok(json!({}))
            });
        }
    }
}

fn start_sequence_export_worker(app: &mut PhotocraftApp, out_path: PathBuf) {
    app.ui.timeline.shot_sequencer.playing = false;
    app.audio_player.stop_external();

    let configured_ffmpeg = app.session.prefs().export.ffmpeg_path.clone();
    let seq = &mut app.ui.timeline.shot_sequencer;
    if seq.runtime.export_worker.is_some() {
        return;
    }
    let mut cfg = seq.export_cfg.clone();
    cfg.configured_ffmpeg = configured_ffmpeg;
    cfg.out_path = out_path;

    let project = seq.project.clone();
    let seq_path = seq.seq_path.clone();
    let master_asset = seq.runtime.master_audio_asset.as_ref().map(|(_, a)| Arc::clone(a));
    let shot_audios: HashMap<u64, Arc<AudioTimeline>> = seq
        .runtime
        .shot_audios
        .iter()
        .map(|(&id, (_, tl))| (id, Arc::clone(tl)))
        .collect();

    let cancel = Arc::new(AtomicBool::new(false));
    let job_ctx = JobCtx::new();
    let (tx, rx) = mpsc::channel::<SequenceExportMsg>();
    let bg_cancel = Arc::clone(&cancel);
    let bg_ctx = job_ctx.clone();

    let spawned = std::thread::Builder::new().name("pc-seq-export".into()).spawn(move || {
        let mut on_progress = |p: SequenceExportProgress| {
            if bg_cancel.load(Ordering::Acquire) {
                bg_ctx.cancel();
            }
            let _ = tx.send(SequenceExportMsg::Progress(p));
        };
        let res = run_sequence_export(
            &project,
            seq_path.as_deref(),
            master_asset.as_ref(),
            &shot_audios,
            &cfg,
            &bg_ctx,
            &mut on_progress,
        )
        .map_err(|e| e.to_string());
        let _ = tx.send(SequenceExportMsg::Finished(res));
    });

    match spawned {
        Ok(_) => {
            seq.export_summary = None;
            seq.runtime.export_worker = Some(SequenceExportWorker {
                cancel,
                job_ctx,
                rx,
                progress: SequenceExportProgress { fraction: 0.0, stage: "Starting export...".into() },
            });
        }
        Err(e) => {
            let msg = format!("Failed to start export worker: {e}");
            seq.export_summary = Some((msg.clone(), true));
            seq.status_hint = Some((msg, true));
        }
    }
}

fn trigger_save_as_dialog(app: &mut PhotocraftApp) {
    let suggested = app
        .ui
        .timeline
        .shot_sequencer
        .seq_path
        .as_ref()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|| "Sequence.pcseq".into());
    let _ = app.pick_save(&suggested, |app, path| {
        if let Err(e) = app.ui.timeline.shot_sequencer.save_sequence_to(Path::new(&path)) {
            app.ui.timeline.shot_sequencer.status_hint = Some((e, true));
        }
        Ok(json!({}))
    });
}

fn trigger_add_shots_dialog(app: &mut PhotocraftApp) {
    let initial_dir = initial_seq_dir(app);
    let _ = app.ask_file(
        FileDialogRequest::Open {
            multiple: true,
            initial_dir,
            extensions: Some(vec!["pcraft".into()]),
        },
        |app, answer| {
            if let FileDialogAnswer::Paths(paths) = answer {
                let bufs: Vec<PathBuf> = paths.into_iter().map(PathBuf::from).collect();
                let count = app.ui.timeline.shot_sequencer.append_shot_paths(&bufs);
                if count > 0 {
                    app.ui.timeline.shot_sequencer.status_hint = Some((format!("Added {count} shot(s)"), false));
                }
            }
            Ok(json!({}))
        },
    );
}

fn trigger_new_shot_dialog(app: &mut PhotocraftApp) {
    let next_n = app.ui.timeline.shot_sequencer.project.shots.len() + 1;
    let suggested = format!("Shot_{next_n:02}.pcraft");
    let _ = app.pick_save(&suggested, |app, path| {
        let (w, h, fps) = {
            let p = &app.ui.timeline.shot_sequencer.project;
            (p.output_width, p.output_height, p.output_fps)
        };
        let target = PathBuf::from(&path);
        match create_blank_shot_file(&target, w, h, fps, 24) {
            Ok(()) => {
                app.ui.timeline.shot_sequencer.append_shot_paths(std::slice::from_ref(&target));
                app.ui.timeline.shot_sequencer.status_hint = Some((format!("Created {}", target.file_name().map_or_else(|| "shot".into(), |n| n.to_string_lossy().into_owned())), false));
                if let Err(e) = app.open_path(&path) {
                    app.open_failed(&crate::file_open::display_name(&path), &e);
                }
            }
            Err(e) => {
                app.ui.timeline.shot_sequencer.status_hint = Some((e.to_string(), true));
            }
        }
        Ok(json!({}))
    });
}

fn trigger_relink_dialog(app: &mut PhotocraftApp, clip_id: u64) {
    let initial_dir = initial_seq_dir(app);
    let _ = app.ask_file(
        FileDialogRequest::Open {
            multiple: false,
            initial_dir,
            extensions: Some(vec!["pcraft".into()]),
        },
        move |app, answer| {
            if let FileDialogAnswer::Paths(paths) = answer
                && let Some(first) = paths.first()
            {
                let seq = &mut app.ui.timeline.shot_sequencer;
                let before = seq.project.clone();
                let count = seq.project.relink_shot_and_siblings(seq.seq_path.as_deref(), clip_id, Path::new(first));
                if count > 0 {
                    seq.history.record_edit(before);
                    seq.enqueue_all_shots();
                    seq.status_hint = Some((format!("Relinked {count} shot(s)"), false));
                }
            }
            Ok(json!({}))
        },
    );
}

fn add_current_document_to_sequencer(app: &mut PhotocraftApp) {
    let active_info = app.session.active().map(|st| {
        let frames = st.doc.timeline.as_ref().map_or(1, |t| t.duration.max(1));
        let fps = st.doc.timeline.as_ref().map_or(24.0, |t| t.fps);
        (st.path.clone(), frames, fps, st.doc.size.width, st.doc.size.height)
    });
    let Some((Some(path_str), frames, fps, w, h)) = active_info else {
        app.ui.timeline.shot_sequencer.status_hint = Some((
            tl!("Save current document first to add it to Shot Sequencer").to_string(),
            true,
        ));
        return;
    };
    let seq = &mut app.ui.timeline.shot_sequencer;
    let before = seq.project.clone();
    let id = seq.project.alloc_clip_id();
    let clip = ShotClip::from_path(id, Path::new(&path_str), frames, fps, w, h);
    seq.project.shots.push(clip);
    seq.history.record_edit(before);
    seq.selected_clip_id = Some(id);
    seq.enqueue_clip(id);
    seq.clamp_playhead();
    seq.status_hint = Some((tl!("Added current document to Shot Sequencer").to_string(), false));
}

fn open_clip_in_tab(app: &mut PhotocraftApp, clip_id: u64) {
    let abs = {
        let seq = &app.ui.timeline.shot_sequencer;
        seq.project
            .shots
            .iter()
            .find(|s| s.id == clip_id)
            .map(|s| seq.project.resolve_shot_path(seq.seq_path.as_deref(), &s.path))
    };
    let Some(path) = abs else { return };
    if !path.is_file() {
        app.ui.timeline.shot_sequencer.status_hint = Some((format!("Shot file missing: {}", path.display()), true));
        return;
    }
    let target_canon = std::fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
    if let Some(idx) = app.session.documents().iter().position(|st| {
        st.path.as_deref().is_some_and(|p| {
            let doc_path = Path::new(p);
            std::fs::canonicalize(doc_path).unwrap_or_else(|_| doc_path.to_path_buf()) == target_canon
        })
    }) {
        app.session.set_active(idx);
        return;
    }
    let path_str = path.to_string_lossy().into_owned();
    if let Err(e) = app.open_path(&path_str) {
        app.open_failed(&crate::file_open::display_name(&path_str), &e);
    }
}

/// Handles files dropped onto the uncovered Shot Sequencer window from `file_open.rs`.
pub(crate) fn handle_dropped_files(app: &mut PhotocraftApp, files: &[egui::DroppedFileHandle]) {
    let mut seq_file: Option<PathBuf> = None;
    let mut pcraft_files: Vec<PathBuf> = Vec::new();
    for f in files {
        let path = f.path();
        if !path.is_absolute() {
            continue;
        }
        let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
            continue;
        };
        if ext.eq_ignore_ascii_case("pcseq") && seq_file.is_none() {
            seq_file = Some(path.to_path_buf());
        } else if ext.eq_ignore_ascii_case("pcraft") {
            pcraft_files.push(path.to_path_buf());
        }
    }
    if let Some(sp) = seq_file {
        if let Err(e) = app.ui.timeline.shot_sequencer.load_sequence_path(&sp) {
            app.ui.timeline.shot_sequencer.status_hint = Some((e, true));
        }
        return;
    }
    if !pcraft_files.is_empty() {
        let count = app.ui.timeline.shot_sequencer.append_shot_paths(&pcraft_files);
        app.ui.timeline.shot_sequencer.status_hint = Some((format!("Added {count} dropped shot(s)"), false));
        return;
    }
    app.ui.timeline.shot_sequencer.status_hint = Some((
        tl!("Shot Sequencer accepts .pcseq or .pcraft files.").to_string(),
        true,
    ));
}

fn format_fps_compact(fps: f32) -> String {
    if (fps.fract()).abs() < 0.01 {
        format!("{}", fps.round() as i32)
    } else {
        format!("{fps:.2}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sequencer_ui_state_tracks_total_duration_and_playhead_clamping() {
        let mut ui = ShotSequencerUiState::default();
        ui.project.output_fps = 24.0;
        let id1 = ui.project.alloc_clip_id();
        let id2 = ui.project.alloc_clip_id();
        ui.project.shots.push(ShotClip {
            id: id1,
            name: "Shot_01".into(),
            source_frames: 24,
            source_fps: 24.0,
            trim_in: 0,
            trim_out: 24,
            ..Default::default()
        });
        ui.project.shots.push(ShotClip {
            id: id2,
            name: "Shot_02".into(),
            source_frames: 24,
            source_fps: 24.0,
            trim_in: 0,
            trim_out: 24,
            ..Default::default()
        });

        assert_eq!(ui.total_frames(), 48);
        assert_eq!(ui.formatted_total_duration(), "00:02.00 \u{00B7} 48 frames @ 24fps");

        // Park playhead near the end, then trim Shot_02 down to 6 frames -> total 30 -> clamps to 29.
        ui.playhead_frame = 45;
        ui.project.shots[1].trim_out = 6;
        ui.clamp_playhead();
        assert_eq!(ui.total_frames(), 30);
        assert_eq!(ui.playhead_frame, 29);
        assert_eq!(ui.formatted_total_duration(), "00:01.06 \u{00B7} 30 frames @ 24fps");

        // Disable Shot_02 -> total 24 -> playhead clamps to 23.
        ui.project.shots[1].enabled = false;
        ui.clamp_playhead();
        assert_eq!(ui.total_frames(), 24);
        assert_eq!(ui.playhead_frame, 23);

        // Remove all shots -> total 0, playhead resets to 0 and playback stops.
        ui.playing = true;
        ui.project.shots.clear();
        ui.clamp_playhead();
        assert_eq!(ui.total_frames(), 0);
        assert_eq!(ui.playhead_frame, 0);
        assert!(!ui.playing);
    }

    #[test]
    fn sequencer_master_audio_and_export_modal_defaults_validate_cleanly() {
        let mut ui = ShotSequencerUiState::default();
        assert_eq!(ui.export_cfg.mode, SequenceExportMode::FullFilm);
        assert_eq!(ui.export_cfg.format, SequenceVideoFormat::Mp4);
        assert_eq!(ui.export_cfg.video_preset, PlayblastVideoPreset::Balanced);
        assert_eq!(ui.export_cfg.encoder, VideoEncoderChoice::Auto);
        assert!(!ui.export_cfg.burn_in_enabled);
        assert_eq!(ui.export_cfg.burn_in_placement, BurnInPlacement::OutsideFrame);
        assert!(!ui.export_modal_open);
        assert!(!ui.has_active_background_work());

        // Populate master audio + one shot with audio and verify cached audio mix + reset_new invariants.
        let id1 = ui.project.alloc_clip_id();
        ui.project.shots.push(ShotClip {
            id: id1,
            name: "Shot_01".into(),
            source_frames: 24,
            source_fps: 24.0,
            trim_in: 0,
            trim_out: 24,
            ..Default::default()
        });
        let master = Arc::new(AudioAsset::from_f32_mono(
            photocraft_doc::AudioAssetId::fresh(),
            "master.wav",
            &[0.25f32; 800],
            8_000,
        ).unwrap());
        ui.project.master_audio = Some(MasterAudioSpec {
            path: "master.wav".into(),
            offset_sec: 0.0,
            gain: 1.0,
            muted: false,
        });
        ui.runtime.master_audio_asset = Some((PathBuf::from("master.wav"), master));
        ui.runtime.shot_has_audio.insert(id1, true);
        assert!(ui.shot_has_audio(id1));

        let mix1 = ui.ensure_cached_audio_mix();
        let mix2 = ui.ensure_cached_audio_mix();
        assert!(Arc::ptr_eq(&mix1, &mix2), "unchanged revision must reuse cached AudioTimeline");
        assert_eq!(mix1.tracks.len(), 1);

        // Resetting sequence clears master audio, shot audio cache, playhead, and stops playback.
        ui.playing = true;
        ui.playhead_frame = 12;
        ui.export_summary = Some(("Done".into(), false));
        ui.reset_new();
        assert!(ui.project.master_audio.is_none());
        assert!(ui.runtime.master_audio_asset.is_none());
        assert!(ui.runtime.shot_audios.is_empty());
        assert!(!ui.shot_has_audio(id1));
        assert!(ui.export_summary.is_none());
        assert!(!ui.playing);
        assert_eq!(ui.playhead_frame, 0);
    }
}
