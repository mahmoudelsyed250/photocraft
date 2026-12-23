//! Opt-in, zero-disk-I/O session diagnostics and rolling hitch recorder.
//!
//! When both recording and the live perf HUD are off, every per-frame hook returns in O(1) with
//! zero allocations. Samples stay in fixed-capacity in-memory ring buffers (< 1 MiB) and plain
//! text formatting runs only on `Save Report…` or `Copy Report`.

use std::collections::VecDeque;

use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::panels::timeline_ui::TimelineViewMode;
use crate::theme::Tokens;

pub(crate) const MENU_ID: &str = "help.sessionDiagnostics";
const OPTIONS_PREF: &str = "sessionDiagnostics";
const REPORT_FILENAME: &str = "photocraft-session-trace.txt";

const MAX_RECENT_FRAMES: usize = 90;
const MAX_EVENTS: usize = 1_500;
const MAX_HITCHES: usize = 400;
const MAX_PLAYBACK_SUMMARIES: usize = 600;
const MAX_MARKS: usize = 32;
const MAX_PLAYBACK_SAMPLES: usize = 240;
const IDLE_GAP_MS: f64 = 2_000.0;
const MAX_ERROR_CHARS: usize = 120;

/// Persisted preferences stored under `prefs.dialogs["sessionDiagnostics"]`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub(crate) struct DiagnosticsOptions {
    pub auto_record_on_launch: bool,
    pub show_hud: bool,
}

/// Camera preview source captured per frame, distinguishing CPU cache hits from live CPU renders.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum CameraFrameSourceKind {
    #[default]
    None,
    GpuCached,
    GpuLive,
    CpuCached,
    CpuLive,
}

impl CameraFrameSourceKind {
    fn rank(self) -> u8 {
        match self {
            Self::None => 0,
            Self::GpuCached => 1,
            Self::GpuLive => 2,
            Self::CpuCached => 3,
            Self::CpuLive => 4,
        }
    }

    /// Combines multiple camera viewport calls in the same frame by keeping the heaviest source.
    fn merge(self, other: Self) -> Self {
        if other.rank() > self.rank() { other } else { self }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::GpuCached => "gpu-cached",
            Self::GpuLive => "gpu-live",
            Self::CpuCached => "cpu-cached",
            Self::CpuLive => "cpu-live",
        }
    }

    fn is_cpu(self) -> bool {
        matches!(self, Self::CpuCached | Self::CpuLive)
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct FrameSample {
    rel_ms: f64,
    frame_ms: f64,
    interval_ms: f64,
    ui_ms: f64,
    input_ms: f64,
    command_ms: f64,
    damage_ms: f64,
    composite_ms: f64,
    upload_ms: f64,
    gpu_ms: Option<f64>,
    present_ms: Option<f64>,
    cam_ms: f64,
    cam_source: CameraFrameSourceKind,
    path: &'static str,
    refresh: &'static str,
    refresh_px: u64,
    playing: bool,
    doc_id: u64,
    timeline_frame: usize,
    is_hitch: bool,
}

#[derive(Clone, Debug)]
struct DiagEvent {
    rel_ms: f64,
    tag: &'static str,
    detail: String,
}

#[derive(Clone, Debug)]
struct HitchSample {
    sample: FrameSample,
    reason: &'static str,
    command: String,
}

#[derive(Clone, Copy, Debug)]
struct PlaybackSecondSummary {
    rel_ms: f64,
    frames: u32,
    elapsed_ms: f64,
    avg_ms: f64,
    p95_ms: f64,
    max_ms: f64,
    hitches: u32,
    gpu_cached: u32,
    gpu_live: u32,
    cpu_hits: u32,
    idle_repaints: u32,
    cam_gpu_cached: u32,
    cam_gpu_live: u32,
    cam_cpu_cached: u32,
    cam_cpu_live: u32,
    cache_mb: f64,
    cache_frames: usize,
}

struct PlaybackAccumulator {
    start_ms: f64,
    frames: u32,
    total_ms: f64,
    max_ms: f64,
    hitches: u32,
    gpu_cached: u32,
    gpu_live: u32,
    cpu_hits: u32,
    idle_repaints: u32,
    cam_gpu_cached: u32,
    cam_gpu_live: u32,
    cam_cpu_cached: u32,
    cam_cpu_live: u32,
    samples: [f64; MAX_PLAYBACK_SAMPLES],
    sample_len: usize,
}

impl PlaybackAccumulator {
    fn new(start_ms: f64) -> Self {
        Self {
            start_ms,
            frames: 0,
            total_ms: 0.0,
            max_ms: 0.0,
            hitches: 0,
            gpu_cached: 0,
            gpu_live: 0,
            cpu_hits: 0,
            idle_repaints: 0,
            cam_gpu_cached: 0,
            cam_gpu_live: 0,
            cam_cpu_cached: 0,
            cam_cpu_live: 0,
            samples: [0.0; MAX_PLAYBACK_SAMPLES],
            sample_len: 0,
        }
    }

    fn record(&mut self, s: &FrameSample) {
        self.frames = self.frames.saturating_add(1);
        self.total_ms += s.frame_ms;
        if s.frame_ms > self.max_ms {
            self.max_ms = s.frame_ms;
        }
        if s.is_hitch {
            self.hitches = self.hitches.saturating_add(1);
        }
        if let Some(slot) = self.samples.get_mut(self.sample_len) {
            *slot = s.frame_ms;
            self.sample_len += 1;
        }
        match s.cam_source {
            CameraFrameSourceKind::GpuCached => self.cam_gpu_cached += 1,
            CameraFrameSourceKind::GpuLive => self.cam_gpu_live += 1,
            CameraFrameSourceKind::CpuCached => self.cam_cpu_cached += 1,
            CameraFrameSourceKind::CpuLive => self.cam_cpu_live += 1,
            CameraFrameSourceKind::None => {}
        }
        if s.path == "cpu" || s.cam_source.is_cpu() {
            self.cpu_hits += 1;
        } else if s.refresh.contains("cache") || s.cam_source == CameraFrameSourceKind::GpuCached {
            self.gpu_cached += 1;
        } else if !s.refresh.is_empty() || s.cam_source == CameraFrameSourceKind::GpuLive {
            self.gpu_live += 1;
        } else {
            self.idle_repaints += 1;
        }
    }

    fn flush(&mut self, now_ms: f64, rel_ms: f64, cache_mb: f64, cache_frames: usize) -> Option<PlaybackSecondSummary> {
        if self.frames == 0 {
            return None;
        }
        let elapsed_ms = (now_ms - self.start_ms).max(1.0);
        let avg_ms = self.total_ms / f64::from(self.frames);
        let p95_ms = self.compute_p95();
        Some(PlaybackSecondSummary {
            rel_ms,
            frames: self.frames,
            elapsed_ms,
            avg_ms,
            p95_ms,
            max_ms: self.max_ms,
            hitches: self.hitches,
            gpu_cached: self.gpu_cached,
            gpu_live: self.gpu_live,
            cpu_hits: self.cpu_hits,
            idle_repaints: self.idle_repaints,
            cam_gpu_cached: self.cam_gpu_cached,
            cam_gpu_live: self.cam_gpu_live,
            cam_cpu_cached: self.cam_cpu_cached,
            cam_cpu_live: self.cam_cpu_live,
            cache_mb,
            cache_frames,
        })
    }

    fn compute_p95(&mut self) -> f64 {
        let len = self.sample_len;
        if len == 0 {
            return 0.0;
        }
        let slice = &mut self.samples[..len];
        slice.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let idx = ((len.saturating_sub(1)) * 95) / 100;
        slice.get(idx).copied().unwrap_or(0.0)
    }
}

#[derive(Clone, Debug)]
struct UserMark {
    number: u64,
    rel_ms: f64,
    context: String,
    frames: Vec<FrameSample>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct TrackedDoc {
    doc_id: u64,
    content_revision: u64,
}

type PolicyCacheKey = (u64, u64, bool, crate::panels::timeline_ui::PlaybackCacheMode, Option<bool>);

#[derive(Clone, Debug, Default)]
struct ObservedSessionState {
    initialized: bool,
    docs: Vec<TrackedDoc>,
    active_index: Option<usize>,
    bg_opens: usize,
    timeline_open: bool,
    view_mode: TimelineViewMode,
    camera_view_active: bool,
    preview_divisor: u8,
    cache_mode: crate::panels::timeline_ui::PlaybackCacheMode,
    auto_cache_eff: Option<bool>,
    disk_spill_raw: Option<bool>,
    disk_spill_eff: Option<bool>,
    policy_cache_key: Option<PolicyCacheKey>,
    playing: bool,
    prerender_idle: bool,
    prerender_work_area_total: Option<usize>,
    render_path_kind: Option<&'static str>,
}

#[derive(Clone, Copy, Debug, Default)]
struct HudSnapshot {
    fps: f32,
    frame_ms: f64,
    source: &'static str,
    l0_len: usize,
    l1_len: usize,
    l2_len: usize,
    hitch_count: u64,
}

#[derive(Clone, Copy, Debug, Default)]
struct CacheStats {
    l0_bytes: u64,
    l0_len: usize,
    l1_bytes: u64,
    l1_len: usize,
    l2_bytes: u64,
    l2_len: usize,
    cpu_cam_bytes: u64,
    cpu_cam_len: usize,
}

impl CacheStats {
    fn total_bytes(self) -> u64 {
        self.l0_bytes
            .saturating_add(self.l1_bytes)
            .saturating_add(self.l2_bytes)
            .saturating_add(self.cpu_cam_bytes)
    }

    fn total_frames(self) -> usize {
        self.l0_len
            .saturating_add(self.l1_len)
            .saturating_add(self.l2_len)
            .saturating_add(self.cpu_cam_len)
    }

    fn total_mb(self) -> f64 {
        self.total_bytes() as f64 / (1024.0 * 1024.0)
    }
}

/// In-memory session diagnostics recorder and floating window state.
pub(crate) struct SessionDiagnostics {
    pub(crate) window_open: bool,
    pub(crate) recording: bool,
    pub(crate) options: DiagnosticsOptions,
    session_start_ms: f64,
    stopped_elapsed_ms: Option<f64>,
    prev_frame_t_ms: Option<f64>,
    total_frames: u64,
    hitch_count: u64,
    worst_frame_ms: f64,
    dropped_events: u64,
    dropped_hitches: u64,
    mark_counter: u64,
    play_frames: u64,
    current_frame_cam_ms: f64,
    current_frame_cam_source: CameraFrameSourceKind,
    recent_frames: VecDeque<FrameSample>,
    events: VecDeque<DiagEvent>,
    hitches: VecDeque<HitchSample>,
    playback_summaries: VecDeque<PlaybackSecondSummary>,
    marks: VecDeque<UserMark>,
    play_accum: Option<PlaybackAccumulator>,
    last_state: ObservedSessionState,
    last_hud: HudSnapshot,
}

impl Default for SessionDiagnostics {
    fn default() -> Self {
        Self {
            window_open: false,
            recording: false,
            options: DiagnosticsOptions::default(),
            session_start_ms: 0.0,
            stopped_elapsed_ms: None,
            prev_frame_t_ms: None,
            total_frames: 0,
            hitch_count: 0,
            worst_frame_ms: 0.0,
            dropped_events: 0,
            dropped_hitches: 0,
            mark_counter: 0,
            play_frames: 0,
            current_frame_cam_ms: 0.0,
            current_frame_cam_source: CameraFrameSourceKind::None,
            recent_frames: VecDeque::with_capacity(MAX_RECENT_FRAMES),
            events: VecDeque::new(),
            hitches: VecDeque::new(),
            playback_summaries: VecDeque::new(),
            marks: VecDeque::new(),
            play_accum: None,
            last_state: ObservedSessionState::default(),
            last_hud: HudSnapshot::default(),
        }
    }
}

impl SessionDiagnostics {
    #[inline]
    pub(crate) fn is_tracking_camera(&self) -> bool {
        self.recording || self.options.show_hud
    }

    fn rel_ms(&self, now_ms: f64) -> f64 {
        (now_ms - self.session_start_ms).max(0.0)
    }

    fn elapsed_ms(&self, now_ms: f64) -> f64 {
        if self.recording {
            self.rel_ms(now_ms)
        } else {
            self.stopped_elapsed_ms.unwrap_or(0.0)
        }
    }

    fn push_event(&mut self, rel_ms: f64, tag: &'static str, detail: String) {
        if self.events.len() == MAX_EVENTS {
            self.events.pop_front();
            self.dropped_events = self.dropped_events.saturating_add(1);
        }
        self.events.push_back(DiagEvent { rel_ms, tag, detail });
    }

    fn push_hitch(&mut self, hitch: HitchSample) {
        if self.hitches.len() == MAX_HITCHES {
            self.hitches.pop_front();
            self.dropped_hitches = self.dropped_hitches.saturating_add(1);
        }
        self.hitches.push_back(hitch);
    }

    fn push_playback_summary(&mut self, summary: PlaybackSecondSummary) {
        if self.playback_summaries.len() == MAX_PLAYBACK_SUMMARIES {
            self.playback_summaries.pop_front();
        }
        self.playback_summaries.push_back(summary);
    }
}

/// Persists diagnostics options under `prefs.dialogs["sessionDiagnostics"]`.
pub(crate) fn persist_options(app: &mut PhotocraftApp) {
    if let Ok(value) = serde_json::to_value(app.session_diag.options) {
        if app.session.prefs().dialogs.get(OPTIONS_PREF) == Some(&value) {
            return;
        }
        app.session.prefs.edit(|p| {
            p.dialogs.insert(OPTIONS_PREF.into(), value);
        });
    }
}

/// Restores diagnostics options and starts recording immediately if `auto_record_on_launch` is set.
pub(crate) fn restore_options(app: &mut PhotocraftApp) {
    if let Some(v) = app.session.prefs().dialogs.get(OPTIONS_PREF)
        && let Ok(options) = serde_json::from_value::<DiagnosticsOptions>(v.clone())
    {
        app.session_diag.options = options;
    }
    if app.session_diag.options.auto_record_on_launch && !app.session_diag.recording {
        start_recording(app, true);
    }
}

/// Whether `id` belongs to Session Diagnostics.
pub(crate) fn handles(id: &str) -> bool {
    id == MENU_ID
}

/// Menu checkmark for `Help › Session Diagnostics…`.
pub(crate) fn checked(app: &PhotocraftApp, id: &str) -> Option<bool> {
    (id == MENU_ID).then_some(app.session_diag.window_open)
}

/// Handles `Help › Session Diagnostics…`, toggling or setting `window_open`.
pub(crate) fn menu(app: &mut PhotocraftApp, id: &str, params: &Value) -> Option<Result<Value, String>> {
    if id != MENU_ID {
        return None;
    }
    app.session_diag.window_open = match params.get("open").and_then(Value::as_bool) {
        Some(open) => open,
        None => !app.session_diag.window_open,
    };
    Some(Ok(json!({
        "open": app.session_diag.window_open,
        "recording": app.session_diag.recording,
    })))
}

fn start_recording(app: &mut PhotocraftApp, auto_record: bool) {
    let now_ms = crate::gpu_canvas::now_ms();
    let empty = app.session_diag.events.is_empty() && app.session_diag.total_frames == 0;
    if empty {
        app.session_diag.stopped_elapsed_ms = None;
        app.session_diag.session_start_ms = now_ms;
    } else if let Some(prev_elapsed) = app.session_diag.stopped_elapsed_ms.take() {
        app.session_diag.session_start_ms = now_ms - prev_elapsed;
    } else if app.session_diag.session_start_ms == 0.0 {
        app.session_diag.session_start_ms = now_ms;
    }
    app.session_diag.recording = true;
    app.session_diag.prev_frame_t_ms = None;
    app.session_diag.play_accum = None;
    app.session_diag.play_frames = 0;
    app.session_diag.last_state = ObservedSessionState::default();
    let rel_ms = app.session_diag.rel_ms(now_ms);
    let tabs = app.session.documents().len();
    let detail = format!("auto_record={auto_record} tabs={tabs}");
    app.session_diag.push_event(rel_ms, "SESSION_START", detail);
}

fn stop_recording(app: &mut PhotocraftApp) {
    if !app.session_diag.recording {
        return;
    }
    let now_ms = crate::gpu_canvas::now_ms();
    flush_playback_accumulator(app, now_ms);
    app.session_diag.recording = false;
    app.session_diag.prev_frame_t_ms = None;
    app.session_diag.play_frames = 0;
    let rel_ms = app.session_diag.rel_ms(now_ms);
    app.session_diag.stopped_elapsed_ms = Some(rel_ms);
    let detail = format!(
        "frames={} hitches={} worst_ms={:.1}",
        app.session_diag.total_frames, app.session_diag.hitch_count, app.session_diag.worst_frame_ms
    );
    app.session_diag.push_event(rel_ms, "SESSION_STOP", detail);
}

fn clear_data(app: &mut PhotocraftApp) {
    let was_recording = app.session_diag.recording;
    let now_ms = crate::gpu_canvas::now_ms();
    let diag = &mut app.session_diag;
    diag.stopped_elapsed_ms = None;
    diag.prev_frame_t_ms = None;
    diag.total_frames = 0;
    diag.hitch_count = 0;
    diag.worst_frame_ms = 0.0;
    diag.dropped_events = 0;
    diag.dropped_hitches = 0;
    diag.mark_counter = 0;
    diag.play_frames = 0;
    diag.current_frame_cam_ms = 0.0;
    diag.current_frame_cam_source = CameraFrameSourceKind::None;
    diag.recent_frames.clear();
    diag.events.clear();
    diag.hitches.clear();
    diag.playback_summaries.clear();
    diag.marks.clear();
    diag.play_accum = None;
    diag.last_state = ObservedSessionState::default();
    diag.last_hud.hitch_count = 0;
    if was_recording {
        diag.session_start_ms = now_ms;
        let tabs = app.session.documents().len();
        app.session_diag.push_event(0.0, "SESSION_START", format!("cleared=true tabs={tabs}"));
    } else {
        diag.session_start_ms = 0.0;
    }
    app.ui.status = "Session Diagnostics: Cleared".into();
    app.ui.status_error = false;
}

/// Records camera preview timing and source for the current frame.
pub(crate) fn note_camera_preview(app: &mut PhotocraftApp, elapsed_ms: f64, source: CameraFrameSourceKind) {
    if !app.session_diag.is_tracking_camera() {
        return;
    }
    if elapsed_ms.is_finite() && elapsed_ms >= 0.0 {
        app.session_diag.current_frame_cam_ms += elapsed_ms;
    }
    app.session_diag.current_frame_cam_source = app.session_diag.current_frame_cam_source.merge(source);
}

/// Records an OS file drop event with hover lag and processing duration.
pub(crate) fn record_file_drop(app: &mut PhotocraftApp, count: usize, hover_lag_ms: f64, elapsed_ms: f64) {
    if !app.session_diag.recording {
        return;
    }
    let rel_ms = app.session_diag.rel_ms(crate::gpu_canvas::now_ms());
    let doc_id = app.session.active().map_or(0, |st| st.doc.id.0);
    let detail = format!("doc={doc_id} count={count} hover_lag_ms={hover_lag_ms:.1} elapsed_ms={elapsed_ms:.1}");
    app.session_diag.push_event(rel_ms, "DROP", detail);
}

/// Records an outermost command execution, skipping fast per-tick frame-step commands.
pub(crate) fn record_command(app: &mut PhotocraftApp, id: &str, ms: f64, ok: bool, err: Option<&str>) {
    if !app.session_diag.recording {
        return;
    }
    let is_frame_step = matches!(id, "timeline.nextFrame" | "timeline.previousFrame" | "timeline.setFrame");
    if is_frame_step && ok && ms < 8.0 {
        return;
    }
    let rel_ms = app.session_diag.rel_ms(crate::gpu_canvas::now_ms());
    let doc_id = app.session.active().map_or(0, |st| st.doc.id.0);
    let detail = if ok {
        format!("doc={doc_id} id={id} ms={ms:.2} ok=true")
    } else {
        let short_err = err.unwrap_or("error").chars().take(MAX_ERROR_CHARS).collect::<String>();
        let clean_err = short_err.replace(['\r', '\n'], " ");
        format!("doc={doc_id} id={id} ms={ms:.2} ok=false err={clean_err}")
    };
    app.session_diag.push_event(rel_ms, "CMD", detail);
}

fn collect_cache_stats(app: &PhotocraftApp) -> CacheStats {
    let l1_bytes = app.playback_cache.total_bytes() as u64;
    let l1_len = app.playback_cache.len();
    let (l2_bytes, l2_len) = app.playback_cache.disk_bytes_and_len();
    let (l0_bytes, l0_len) = app.gpu.as_ref().map_or((0, 0), |g| g.playback_cache_stats());
    let (cpu_cam_bytes, cpu_cam_len) = crate::canvas::camera_overlay::camera_frame_cache_stats_live();
    CacheStats {
        l0_bytes,
        l0_len,
        l1_bytes,
        l1_len,
        l2_bytes,
        l2_len,
        cpu_cam_bytes: cpu_cam_bytes as u64,
        cpu_cam_len,
    }
}

fn hud_source_label(stages: &crate::frame_stages::FrameStages, cam_src: CameraFrameSourceKind) -> &'static str {
    if cam_src != CameraFrameSourceKind::None {
        cam_src.as_str()
    } else if !stages.refresh.is_empty() {
        stages.refresh
    } else if !stages.path.is_empty() {
        stages.path
    } else {
        "idle"
    }
}

fn view_mode_label(mode: TimelineViewMode) -> &'static str {
    match mode {
        TimelineViewMode::SingleRow => "SingleRow",
        TimelineViewMode::StackAll => "StackAll",
        TimelineViewMode::StackAtFrame => "StackAtFrame",
    }
}

fn cache_mode_label(mode: crate::panels::timeline_ui::PlaybackCacheMode, eff: Option<bool>) -> &'static str {
    use crate::panels::timeline_ui::PlaybackCacheMode;
    match (mode, eff) {
        (PlaybackCacheMode::Off, _) => "off",
        (PlaybackCacheMode::Manual, _) => "manual",
        (PlaybackCacheMode::Auto, Some(true)) => "auto(on)",
        (PlaybackCacheMode::Auto, Some(false)) => "auto(off)",
        (PlaybackCacheMode::Auto, None) => "auto(-)",
        (PlaybackCacheMode::On, _) => "on",
    }
}

fn opt_policy_label(raw: Option<bool>, eff: Option<bool>) -> &'static str {
    match (raw, eff) {
        (None, Some(true)) => "auto(on)",
        (None, Some(false)) => "auto(off)",
        (None, None) => "auto(-)",
        (Some(true), _) => "on",
        (Some(false), _) => "off",
    }
}

fn doc_has_multiplane(doc: &photocraft_doc::Document) -> bool {
    doc.cameras.as_ref().is_some_and(|r| r.tracks.iter().any(|c| c.multiplane.enabled))
        || doc.timeline.as_ref().and_then(|t| t.camera.as_ref()).is_some_and(|c| c.multiplane.enabled)
}

fn doc_feature_summary(doc: &photocraft_doc::Document) -> String {
    let linked = photocraft_engine::video_cmds::doc_has_linked_video(doc);
    let anim_fx = doc.has_active_anim_fx();
    let motion = doc.has_active_anim_motion();
    let puppet = doc.has_active_anim_puppet();
    let multiplane = doc_has_multiplane(doc);
    let tl = match doc.timeline.as_ref() {
        Some(t) => format!("{}f@{:.2}fps cur={} wa={}..{}", t.duration, t.fps, t.current, t.work_start, t.work_end),
        None => "none".to_string(),
    };
    format!(
        "{}x{} layers={} tl=[{tl}] linked={linked} anim_fx={anim_fx} motion={motion} puppet={puppet} multiplane={multiplane}",
        doc.size.width,
        doc.size.height,
        doc.layer_count(),
    )
}

fn observe_tab_transitions(app: &mut PhotocraftApp, rel_ms: f64) {
    let docs = app.session.documents();
    let active_idx = app.session.active_index();
    let bg_opens = app.jobs.opens.len();

    let docs_same = app.session_diag.last_state.initialized
        && app.session_diag.last_state.docs.len() == docs.len()
        && app
            .session_diag
            .last_state
            .docs
            .iter()
            .zip(docs)
            .all(|(old, cur)| old.doc_id == cur.doc.id.0 && old.content_revision == cur.content_revision());
    let active_same = app.session_diag.last_state.initialized && app.session_diag.last_state.active_index == active_idx;
    let bg_same = app.session_diag.last_state.initialized && app.session_diag.last_state.bg_opens == bg_opens;
    if docs_same && active_same && bg_same {
        return;
    }

    if !app.session_diag.last_state.initialized {
        app.session_diag.last_state.docs.clear();
        for st in docs {
            app.session_diag
                .last_state
                .docs
                .push(TrackedDoc { doc_id: st.doc.id.0, content_revision: st.content_revision() });
            let summary = doc_feature_summary(&st.doc);
            app.session_diag.push_event(rel_ms, "TAB_OPEN", format!("doc={} name=\"{}\" {summary}", st.doc.id.0, st.doc.name));
        }
        if let Some(idx) = active_idx
            && let Some(st) = docs.get(idx)
        {
            app.session_diag.push_event(rel_ms, "TAB_SWITCH", format!("index={idx} doc={} name=\"{}\"", st.doc.id.0, st.doc.name));
        }
        app.session_diag.last_state.active_index = active_idx;
        app.session_diag.last_state.bg_opens = bg_opens;
        return;
    }

    let prev_docs = std::mem::take(&mut app.session_diag.last_state.docs);
    for old in &prev_docs {
        if !docs.iter().any(|cur| cur.doc.id.0 == old.doc_id) {
            app.session_diag.push_event(rel_ms, "TAB_CLOSE", format!("doc={}", old.doc_id));
        }
    }
    let mut new_tracked = Vec::with_capacity(docs.len());
    for st in docs {
        let id = st.doc.id.0;
        let content_rev = st.content_revision();
        match prev_docs.iter().find(|old| old.doc_id == id) {
            None => {
                let summary = doc_feature_summary(&st.doc);
                app.session_diag.push_event(rel_ms, "TAB_OPEN", format!("doc={id} name=\"{}\" {summary}", st.doc.name));
            }
            Some(old) if old.content_revision != content_rev => {
                let summary = doc_feature_summary(&st.doc);
                app.session_diag.push_event(rel_ms, "DOC_CHANGE", format!("doc={id} edit_rev={content_rev} {summary}"));
            }
            Some(_) => {}
        }
        new_tracked.push(TrackedDoc { doc_id: id, content_revision: content_rev });
    }
    app.session_diag.last_state.docs = new_tracked;

    if !active_same {
        let detail = match active_idx.and_then(|idx| docs.get(idx).map(|st| (idx, st))) {
            Some((idx, st)) => format!("index={idx} doc={} name=\"{}\"", st.doc.id.0, st.doc.name),
            None => "index=none".to_string(),
        };
        app.session_diag.push_event(rel_ms, "TAB_SWITCH", detail);
        app.session_diag.last_state.active_index = active_idx;
    }
    if !bg_same {
        app.session_diag.push_event(rel_ms, "BG_OPEN", format!("jobs={bg_opens}"));
        app.session_diag.last_state.bg_opens = bg_opens;
    }
}

fn observe_mode_transitions(app: &mut PhotocraftApp, rel_ms: f64) {
    let timeline_open = app.ui.timeline.open;
    let view_mode = app.ui.timeline.view_mode;
    let camera_view_active = app.ui.timeline.camera_view_active;
    let preview_divisor = photocraft_engine::linked_seq_cache::preview_divisor();
    let cache_mode = app.ui.timeline.cache_mode;
    let disk_spill_raw = app.ui.timeline.cache_disk_spill;
    let (active_doc_id, cur_policy_key) = {
        let active_st = app.session.active();
        let id = active_st.map_or(0, |st| st.doc.id.0);
        let rev = active_st.map_or(0, |st| st.content_revision());
        (id, (id, rev, camera_view_active, cache_mode, disk_spill_raw))
    };
    let (auto_cache_eff, disk_spill_eff) =
        if !app.session_diag.last_state.initialized || app.session_diag.last_state.policy_cache_key != Some(cur_policy_key) {
            let active_doc = app.session.active().map(|st| &st.doc);
            (
                active_doc.map(|d| crate::canvas::playback_cache::doc_effective_auto_cache_idle(app, d)),
                active_doc.map(|d| crate::canvas::playback_cache::doc_effective_disk_spill(app, d)),
            )
        } else {
            (app.session_diag.last_state.auto_cache_eff, app.session_diag.last_state.disk_spill_eff)
        };
    let playing = app.ui.timeline.playing;
    let prerender_idle = app.playback_prerender.is_idle_running();
    let prerender_work_area_total = app.playback_prerender.is_work_area_running().map(|(_, total)| total);
    let render_path_kind = app.render_path.current(active_doc_id).map(|r| r.kind());

    let prev = &app.session_diag.last_state;
    if !prev.initialized {
        let diag = &mut app.session_diag;
        diag.last_state.timeline_open = timeline_open;
        diag.last_state.view_mode = view_mode;
        diag.last_state.camera_view_active = camera_view_active;
        diag.last_state.preview_divisor = preview_divisor;
        diag.last_state.cache_mode = cache_mode;
        diag.last_state.auto_cache_eff = auto_cache_eff;
        diag.last_state.disk_spill_raw = disk_spill_raw;
        diag.last_state.disk_spill_eff = disk_spill_eff;
        diag.last_state.policy_cache_key = Some(cur_policy_key);
        diag.last_state.playing = playing;
        diag.last_state.prerender_idle = prerender_idle;
        diag.last_state.prerender_work_area_total = prerender_work_area_total;
        diag.last_state.render_path_kind = render_path_kind;
        diag.last_state.initialized = true;
        return;
    }

    let mode_changed = prev.timeline_open != timeline_open
        || prev.view_mode != view_mode
        || prev.camera_view_active != camera_view_active
        || prev.preview_divisor != preview_divisor
        || prev.cache_mode != cache_mode
        || prev.auto_cache_eff != auto_cache_eff
        || prev.disk_spill_raw != disk_spill_raw
        || prev.disk_spill_eff != disk_spill_eff
        || prev.playing != playing
        || prev.prerender_idle != prerender_idle
        || prev.prerender_work_area_total != prerender_work_area_total;
    let render_changed = prev.render_path_kind != render_path_kind;

    if mode_changed {
        let div_label = match preview_divisor {
            2 => "1/2",
            4 => "1/4",
            _ => "Full",
        };
        let wa_label = match prerender_work_area_total {
            Some(total) => format!("active(total={total})"),
            None => "off".to_string(),
        };
        let detail = format!(
            "tl_open={timeline_open} view={} look_cam={camera_view_active} div={div_label} cache_mode={} disk_spill={} playing={playing} prerender_idle={prerender_idle} prerender_wa={wa_label}",
            view_mode_label(view_mode),
            cache_mode_label(cache_mode, auto_cache_eff),
            opt_policy_label(disk_spill_raw, disk_spill_eff),
        );
        app.session_diag.push_event(rel_ms, "MODE", detail);
        let st = &mut app.session_diag.last_state;
        st.timeline_open = timeline_open;
        st.view_mode = view_mode;
        st.camera_view_active = camera_view_active;
        st.preview_divisor = preview_divisor;
        st.cache_mode = cache_mode;
        st.auto_cache_eff = auto_cache_eff;
        st.disk_spill_raw = disk_spill_raw;
        st.disk_spill_eff = disk_spill_eff;
        st.playing = playing;
        st.prerender_idle = prerender_idle;
        st.prerender_work_area_total = prerender_work_area_total;
    }
    app.session_diag.last_state.policy_cache_key = Some(cur_policy_key);

    if render_changed {
        let label = render_path_kind.unwrap_or("gpu");
        app.session_diag.push_event(rel_ms, "RENDER_PATH", format!("doc={active_doc_id} path={label}"));
        app.session_diag.last_state.render_path_kind = render_path_kind;
    }
}

fn observe_state_transitions(app: &mut PhotocraftApp, now_ms: f64) {
    let rel_ms = app.session_diag.rel_ms(now_ms);
    observe_tab_transitions(app, rel_ms);
    observe_mode_transitions(app, rel_ms);
}

fn classify_hitch(
    stages: &crate::frame_stages::FrameStages,
    interval_ms: f64,
    is_idle_gap: bool,
    playing: bool,
    play_frames: u64,
    active_fps: f64,
) -> Option<&'static str> {
    if playing {
        let budget_ms = 1000.0 / active_fps.clamp(1.0, 120.0);
        if stages.frame_ms > (budget_ms * 0.85).min(33.0) {
            return Some("playback-frame-over-budget");
        }
        if play_frames > 2 && !is_idle_gap && interval_ms > budget_ms * 1.45 {
            return Some("playback-interval-spike");
        }
        return None;
    }
    if stages.frame_ms >= 33.0 {
        return Some("frame>=33ms");
    }
    if stages.command_ms >= 25.0 {
        return Some("command>=25ms");
    }
    None
}

fn flush_playback_accumulator(app: &mut PhotocraftApp, now_ms: f64) {
    let Some(mut accum) = app.session_diag.play_accum.take() else { return };
    let rel_ms = app.session_diag.rel_ms(now_ms);
    let stats = collect_cache_stats(app);
    if let Some(summary) = accum.flush(now_ms, rel_ms, stats.total_mb(), stats.total_frames()) {
        app.session_diag.push_playback_summary(summary);
    }
}

fn update_playback_accumulator(app: &mut PhotocraftApp, sample: &FrameSample, now_ms: f64) {
    if !sample.playing {
        flush_playback_accumulator(app, now_ms);
        return;
    }
    let needs_flush = {
        let accum = app.session_diag.play_accum.get_or_insert_with(|| PlaybackAccumulator::new(now_ms));
        accum.record(sample);
        now_ms - accum.start_ms >= 1_000.0
    };
    if needs_flush {
        flush_playback_accumulator(app, now_ms);
        app.session_diag.play_accum = Some(PlaybackAccumulator::new(now_ms));
    }
}

/// Closes the current frame inside `PhotocraftApp::finish_frame`.
///
/// Consumes per-frame camera timing unconditionally so stale values never leak into later frames.
/// Returns immediately with zero allocations when both recording and the live HUD are off.
pub(crate) fn record_frame(app: &mut PhotocraftApp, stages: &crate::frame_stages::FrameStages) {
    let cam_ms = std::mem::take(&mut app.session_diag.current_frame_cam_ms);
    let cam_src = std::mem::take(&mut app.session_diag.current_frame_cam_source);

    if !app.session_diag.recording && !app.session_diag.options.show_hud {
        return;
    }

    if app.session_diag.options.show_hud {
        let cache = collect_cache_stats(app);
        app.session_diag.last_hud = HudSnapshot {
            fps: app.fps,
            frame_ms: stages.frame_ms,
            source: hud_source_label(stages, cam_src),
            l0_len: cache.l0_len,
            l1_len: cache.l1_len,
            l2_len: cache.l2_len,
            hitch_count: app.session_diag.hitch_count,
        };
    }

    if !app.session_diag.recording {
        return;
    }

    observe_state_transitions(app, stages.t);

    let interval_ms = app.session_diag.prev_frame_t_ms.map_or(0.0, |prev| (stages.t - prev).max(0.0));
    let is_idle_gap = interval_ms > IDLE_GAP_MS;
    app.session_diag.prev_frame_t_ms = Some(stages.t);

    let playing = app.ui.timeline.playing;
    if playing {
        app.session_diag.play_frames = app.session_diag.play_frames.saturating_add(1);
    } else {
        app.session_diag.play_frames = 0;
    }
    let active_st = app.session.active();
    let doc_id = active_st.map_or(0, |st| st.doc.id.0);
    let (timeline_frame, active_fps) = active_st
        .and_then(|st| st.doc.timeline.as_ref())
        .map_or((0, 24.0), |tl| (tl.current, f64::from(tl.fps)));

    let hitch_reason = classify_hitch(stages, interval_ms, is_idle_gap, playing, app.session_diag.play_frames, active_fps);
    let rel_ms = app.session_diag.rel_ms(stages.t);
    let sample = FrameSample {
        rel_ms,
        frame_ms: stages.frame_ms,
        interval_ms: if is_idle_gap { 0.0 } else { interval_ms },
        ui_ms: stages.ui_ms,
        input_ms: stages.input_ms,
        command_ms: stages.command_ms,
        damage_ms: stages.damage_ms,
        composite_ms: stages.composite_ms,
        upload_ms: stages.upload_ms,
        gpu_ms: stages.gpu_ms,
        present_ms: stages.present_ms,
        cam_ms,
        cam_source: cam_src,
        path: stages.path,
        refresh: stages.refresh,
        refresh_px: stages.refresh_px,
        playing,
        doc_id,
        timeline_frame,
        is_hitch: hitch_reason.is_some(),
    };

    app.session_diag.total_frames = app.session_diag.total_frames.saturating_add(1);
    if stages.frame_ms > app.session_diag.worst_frame_ms {
        app.session_diag.worst_frame_ms = stages.frame_ms;
    }
    if app.session_diag.recent_frames.len() == MAX_RECENT_FRAMES {
        app.session_diag.recent_frames.pop_front();
    }
    app.session_diag.recent_frames.push_back(sample);

    if let Some(reason) = hitch_reason {
        app.session_diag.hitch_count = app.session_diag.hitch_count.saturating_add(1);
        app.session_diag.last_hud.hitch_count = app.session_diag.hitch_count;
        app.session_diag.push_hitch(HitchSample { sample, reason, command: stages.command.clone() });
    }

    update_playback_accumulator(app, &sample, stages.t);
}

/// Captures a manual issue mark with open tabs, active modes/cache stats, and the last 90 frames.
pub(crate) fn mark_issue(app: &mut PhotocraftApp) {
    if !app.session_diag.recording {
        return;
    }
    let now_ms = crate::gpu_canvas::now_ms();
    let rel_ms = app.session_diag.rel_ms(now_ms);
    app.session_diag.mark_counter = app.session_diag.mark_counter.saturating_add(1);
    let number = app.session_diag.mark_counter;
    let cache = collect_cache_stats(app);
    let active_idx = app.session.active_index();
    let active_doc = app.session.active();
    let active_desc = match active_doc {
        Some(st) => {
            let f = st.doc.timeline.as_ref().map_or(0, |t| t.current);
            format!("doc={} name=\"{}\" frame={f}", st.doc.id.0, st.doc.name)
        }
        None => "none".to_string(),
    };
    let div = photocraft_engine::linked_seq_cache::preview_divisor();
    let auto_eff = active_doc.map(|st| crate::canvas::playback_cache::doc_effective_auto_cache_idle(app, &st.doc));
    let spill_eff = active_doc.map(|st| crate::canvas::playback_cache::doc_effective_disk_spill(app, &st.doc));
    let context = format!(
        "tabs={} active_idx={active_idx:?} active=[{active_desc}] view={} look_cam={} div={div} cache_mode={} disk_spill={} playing={} L0={} L1={} L2={} CPU_CAM={} cache_mb={:.1}",
        app.session.documents().len(),
        view_mode_label(app.ui.timeline.view_mode),
        app.ui.timeline.camera_view_active,
        cache_mode_label(app.ui.timeline.cache_mode, auto_eff),
        opt_policy_label(app.ui.timeline.cache_disk_spill, spill_eff),
        app.ui.timeline.playing,
        cache.l0_len,
        cache.l1_len,
        cache.l2_len,
        cache.cpu_cam_len,
        cache.total_mb(),
    );
    let frames: Vec<FrameSample> = app.session_diag.recent_frames.iter().copied().collect();
    if app.session_diag.marks.len() == MAX_MARKS {
        app.session_diag.marks.pop_front();
    }
    app.session_diag.marks.push_back(UserMark { number, rel_ms, context, frames });
    app.session_diag.push_event(rel_ms, "USER_MARK", format!("mark=#{number}"));
    app.ui.status = format!("Session Diagnostics: Marked issue #{number}");
    app.ui.status_error = false;
}

/// Consumes `Ctrl+Shift+F12` / `Cmd+Shift+F12` while recording to drop a dashcam issue mark.
pub(crate) fn handle_shortcut(app: &mut PhotocraftApp, ctx: &egui::Context) {
    if !app.session_diag.recording || ctx.text_edit_focused() || app.ui.text_edit.is_some() {
        return;
    }
    let sc = egui::KeyboardShortcut::new(egui::Modifiers::COMMAND | egui::Modifiers::SHIFT, egui::Key::F12);
    if crate::shortcuts::consume(ctx, &sc) {
        mark_issue(app);
        ctx.request_repaint();
    }
}

fn fmt_rel_ms(rel_ms: f64) -> String {
    let total_ms = rel_ms.max(0.0) as u64;
    let mins = total_ms / 60_000;
    let secs = (total_ms / 1_000) % 60;
    let ms = total_ms % 1_000;
    format!("+{mins:02}:{secs:02}.{ms:03}")
}

fn fmt_opt_ms(v: Option<f64>) -> String {
    v.map_or_else(|| "-".to_string(), |m| format!("{m:.1}"))
}

fn write_frame_row(out: &mut String, s: &FrameSample, extra: &str) {
    use std::fmt::Write as _;
    let _ = writeln!(
        out,
        "{} doc={} f={} play={} path={} refresh={} px={} cam_src={} frame={:.1} int={:.1} ui={:.1} in={:.1} cmd={:.1} dmg={:.1} comp={:.1} up={:.1} gpu={} pres={} cam={:.1}{extra}",
        fmt_rel_ms(s.rel_ms),
        s.doc_id,
        s.timeline_frame,
        s.playing,
        if s.path.is_empty() { "-" } else { s.path },
        if s.refresh.is_empty() { "-" } else { s.refresh },
        s.refresh_px,
        s.cam_source.as_str(),
        s.frame_ms,
        s.interval_ms,
        s.ui_ms,
        s.input_ms,
        s.command_ms,
        s.damage_ms,
        s.composite_ms,
        s.upload_ms,
        fmt_opt_ms(s.gpu_ms),
        fmt_opt_ms(s.present_ms),
        s.cam_ms,
    );
}

fn write_tabs_snapshot(app: &PhotocraftApp, out: &mut String) {
    use std::fmt::Write as _;
    out.push_str("\n=== OPEN TABS SNAPSHOT ===\n");
    let docs = app.session.documents();
    if docs.is_empty() {
        out.push_str("(no open documents)\n");
        return;
    }
    let active_idx = app.session.active_index();
    for (idx, st) in docs.iter().enumerate() {
        let mark = if active_idx == Some(idx) { "*" } else { " " };
        let path_label = app.render_path.current(st.doc.id.0).map_or("gpu", |r| r.kind());
        let summary = doc_feature_summary(&st.doc);
        let _ = writeln!(
            out,
            "[{mark}] tab={idx} doc={} name=\"{}\" mode={:?}/{:?} render={path_label} {summary}",
            st.doc.id.0, st.doc.name, st.doc.mode, st.doc.depth
        );
    }
}

fn write_session_summary(app: &PhotocraftApp, out: &mut String) {
    use std::fmt::Write as _;
    let diag = &app.session_diag;
    let cache = collect_cache_stats(app);
    out.push_str("\n=== SESSION SUMMARY ===\n");
    let _ = writeln!(
        out,
        "recording={} frames={} hitches={} worst_frame_ms={:.2} marks={} dropped_events={} dropped_hitches={}",
        diag.recording, diag.total_frames, diag.hitch_count, diag.worst_frame_ms, diag.marks.len(), diag.dropped_events, diag.dropped_hitches
    );
    let _ = writeln!(
        out,
        "cache_total_mb={:.2} total_frames={} L0_vram=({} frames, {:.2} MB) L1_ram=({} frames, {:.2} MB) L2_disk=({} frames, {:.2} MB) cpu_cam=({} frames, {:.2} MB)",
        cache.total_mb(),
        cache.total_frames(),
        cache.l0_len,
        cache.l0_bytes as f64 / (1024.0 * 1024.0),
        cache.l1_len,
        cache.l1_bytes as f64 / (1024.0 * 1024.0),
        cache.l2_len,
        cache.l2_bytes as f64 / (1024.0 * 1024.0),
        cache.cpu_cam_len,
        cache.cpu_cam_bytes as f64 / (1024.0 * 1024.0),
    );
}

/// Formats the complete ASCII-safe plain-text session diagnostics report.
pub(crate) fn format_report(app: &PhotocraftApp) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(4096);
    let diag = &app.session_diag;
    let elapsed_sec = diag.elapsed_ms(crate::gpu_canvas::now_ms()) / 1000.0;
    out.push_str("=== PHOTOCRAFT SESSION DIAGNOSTICS ===\n");
    let _ = writeln!(out, "generated_utc={}", chrono::Utc::now().to_rfc3339());
    let _ = writeln!(out, "elapsed_sec={elapsed_sec:.2}");
    for line in crate::gpu_status::system_info(app) {
        let _ = writeln!(out, "{line}");
    }

    write_tabs_snapshot(app, &mut out);
    write_session_summary(app, &mut out);

    out.push_str("\n=== USER ISSUE MARKS ===\n");
    if diag.marks.is_empty() {
        out.push_str("(none)\n");
    } else {
        for mark in &diag.marks {
            let _ = writeln!(out, "--- MARK #{} {} {} (preceding {} frames) ---", mark.number, fmt_rel_ms(mark.rel_ms), mark.context, mark.frames.len());
            for frame in &mark.frames {
                write_frame_row(&mut out, frame, "");
            }
        }
    }

    out.push_str("\n=== TIMELINE OF EVENTS ===\n");
    if diag.events.is_empty() {
        out.push_str("(none)\n");
    } else {
        for ev in &diag.events {
            let _ = writeln!(out, "{} [{}] {}", fmt_rel_ms(ev.rel_ms), ev.tag, ev.detail);
        }
    }

    out.push_str("\n=== PLAYBACK 1s SUMMARIES ===\n");
    if diag.playback_summaries.is_empty() {
        out.push_str("(none)\n");
    } else {
        for ps in &diag.playback_summaries {
            let fps = f64::from(ps.frames) * 1000.0 / ps.elapsed_ms.max(1.0);
            let _ = writeln!(
                out,
                "{} fps={fps:.1} frames={} avg={:.1} p95={:.1} max={:.1} hitches={} mix=(gpu_c:{} gpu_l:{} cpu:{} idle:{}) cam=(gpu_c:{} gpu_l:{} cpu_c:{} cpu_l:{}) cache={:.1}MB/{}f",
                fmt_rel_ms(ps.rel_ms),
                ps.frames,
                ps.avg_ms,
                ps.p95_ms,
                ps.max_ms,
                ps.hitches,
                ps.gpu_cached,
                ps.gpu_live,
                ps.cpu_hits,
                ps.idle_repaints,
                ps.cam_gpu_cached,
                ps.cam_gpu_live,
                ps.cam_cpu_cached,
                ps.cam_cpu_live,
                ps.cache_mb,
                ps.cache_frames,
            );
        }
    }

    out.push_str("\n=== DETECTED HITCHES ===\n");
    if diag.hitches.is_empty() {
        out.push_str("(none)\n");
    } else {
        for hitch in &diag.hitches {
            let cmd = if hitch.command.is_empty() { String::new() } else { format!(" cmd_id={}", hitch.command) };
            let extra = format!(" reason={}{cmd}", hitch.reason);
            write_frame_row(&mut out, &hitch.sample, &extra);
        }
    }

    out
}

#[derive(Default)]
struct SessionDiagCollect {
    toggle_record: bool,
    mark_issue: bool,
    save_report: bool,
    copy_report: bool,
    clear: bool,
    auto_record: Option<bool>,
    show_hud: Option<bool>,
}

#[derive(Clone, Copy)]
struct WindowHeaderState {
    recording: bool,
    elapsed_sec: f64,
    tabs: usize,
    events: usize,
    hitches: usize,
    marks: usize,
}

fn draw_window_header(ui: &mut egui::Ui, t: &Tokens, h: WindowHeaderState) {
    let (status_label, status_color) = if h.recording { (tl!("Recording"), t.warning) } else { (tl!("Idle"), t.text_dim) };
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new(status_label).color(status_color).strong());
        ui.label(egui::RichText::new(format!("{:.1}s | tabs: {}", h.elapsed_sec, h.tabs)).color(t.text_dim));
    });
    ui.label(egui::RichText::new(format!("Events: {} | Hitches: {} | Marks: {}", h.events, h.hitches, h.marks)).small().color(t.text_dim));
    ui.separator();
}

fn draw_window_controls(ui: &mut egui::Ui, t: &Tokens, recording: bool, collected: &mut SessionDiagCollect) {
    ui.horizontal_wrapped(|ui| {
        let (rec_icon, rec_label, rec_tint) = if recording {
            ("square", tl!("Stop Recording"), t.warning)
        } else {
            ("circle-dot", tl!("Start Recording"), t.accent)
        };
        if ui.add(egui::Button::image_and_text(crate::icons::image(rec_icon, 14.0, rec_tint), rec_label)).clicked() {
            collected.toggle_record = true;
        }
        if ui
            .add_enabled(
                recording,
                egui::Button::image_and_text(crate::icons::image("pin", 14.0, t.text), tl!("Mark Issue (Ctrl+Shift+F12)")),
            )
            .clicked()
        {
            collected.mark_issue = true;
        }
    });
    ui.horizontal_wrapped(|ui| {
        if ui.button(tl!("Save Report…")).clicked() {
            collected.save_report = true;
        }
        if ui.add(egui::Button::image_and_text(crate::icons::image("copy", 14.0, t.text), tl!("Copy Report"))).clicked() {
            collected.copy_report = true;
        }
        if ui.add(egui::Button::image_and_text(crate::icons::image("trash", 14.0, t.text), tl!("Clear"))).clicked() {
            collected.clear = true;
        }
    });
}

fn draw_window_options(ui: &mut egui::Ui, options: DiagnosticsOptions, collected: &mut SessionDiagCollect) {
    ui.separator();
    let mut auto_record = options.auto_record_on_launch;
    if ui.checkbox(&mut auto_record, tl!("Auto-Record on Launch")).changed() {
        collected.auto_record = Some(auto_record);
    }
    let mut show_hud = options.show_hud;
    if ui.checkbox(&mut show_hud, tl!("Show Live Perf HUD")).changed() {
        collected.show_hud = Some(show_hud);
    }
}

fn apply_collected(app: &mut PhotocraftApp, ctx: &egui::Context, collected: SessionDiagCollect) {
    if let Some(val) = collected.auto_record {
        app.session_diag.options.auto_record_on_launch = val;
        persist_options(app);
    }
    if let Some(val) = collected.show_hud {
        app.session_diag.options.show_hud = val;
        persist_options(app);
    }
    if collected.toggle_record {
        if app.session_diag.recording {
            stop_recording(app);
        } else {
            start_recording(app, false);
        }
    }
    if collected.mark_issue {
        mark_issue(app);
    }
    if collected.clear {
        clear_data(app);
    }
    if collected.copy_report {
        ctx.copy_text(format_report(app));
        app.ui.status = "Session Diagnostics: Report copied to clipboard".into();
        app.ui.status_error = false;
    }
    if collected.save_report {
        save_report_dialog(app);
    }
}

fn save_report_dialog(app: &mut PhotocraftApp) {
    let report = format_report(app);
    let res = app.pick_save(REPORT_FILENAME, move |app, path| {
        if let Some(write) = app.services.write.as_mut() {
            write(&path, report.as_bytes())?;
        } else {
            #[cfg(not(target_arch = "wasm32"))]
            std::fs::write(&path, report.as_bytes()).map_err(|e| format!("Could not write {path}: {e}"))?;
            #[cfg(target_arch = "wasm32")]
            return Err("Saving files directly is unavailable on the web".into());
        }
        app.ui.status = format!("Session Diagnostics: Saved report to {path}");
        app.ui.status_error = false;
        Ok(json!({"saved": path}))
    });
    if let Err(err) = res {
        app.ui.status = err;
        app.ui.status_error = true;
    }
}

fn draw_live_hud(app: &mut PhotocraftApp, ctx: &egui::Context) {
    if !app.session_diag.options.show_hud || app.home_screen_up() || !app.last_canvas_rect.is_positive() {
        return;
    }
    let t = Tokens::get(ctx);
    let rect = app.last_canvas_rect;
    let recording = app.session_diag.recording;
    let hud = app.session_diag.last_hud;
    let pos = egui::pos2(rect.right() - 8.0, rect.top() + 8.0);
    egui::Area::new(egui::Id::unique("session-diag-hud"))
        .order(egui::Order::Foreground)
        .interactable(false)
        .pivot(egui::Align2::RIGHT_TOP)
        .fixed_pos(pos)
        .show(ctx, |ui| {
            egui::Frame::new()
                .fill(t.card)
                .stroke(egui::Stroke::new(1.0, t.card_border))
                .corner_radius(4.0)
                .inner_margin(egui::Margin::symmetric(8, 5))
                .show(ui, |ui| {
                    let (badge, color) = if recording { ("REC", t.warning) } else { ("IDLE", t.text) };
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new(badge).small().strong().color(color));
                        ui.label(egui::RichText::new(format!("{:.1} fps | {:.1} ms", hud.fps, hud.frame_ms)).small().color(t.text));
                    });
                    ui.label(
                        egui::RichText::new(format!(
                            "src: {} | L0:{} L1:{} L2:{} | hitches: {}",
                            hud.source, hud.l0_len, hud.l1_len, hud.l2_len, hud.hitch_count
                        ))
                        .small()
                        .color(t.text),
                    );
                });
        });
}

/// Renders the optional floating Session Diagnostics window and top-right live perf HUD.
pub(crate) fn show_ui(app: &mut PhotocraftApp, ctx: &egui::Context) {
    if !app.session_diag.window_open && !app.session_diag.options.show_hud {
        return;
    }
    if app.session_diag.window_open {
        let mut open = app.session_diag.window_open;
        let recording = app.session_diag.recording;
        let options = app.session_diag.options;
        let elapsed_sec = app.session_diag.elapsed_ms(crate::gpu_canvas::now_ms()) / 1000.0;
        let tabs = app.session.documents().len();
        let events = app.session_diag.events.len();
        let hitches = app.session_diag.hitch_count as usize;
        let marks = app.session_diag.marks.len();
        let t = Tokens::get(ctx);
        let mut collected = SessionDiagCollect::default();
        let header = WindowHeaderState { recording, elapsed_sec, tabs, events, hitches, marks };
        egui::Window::new(tl!("Session Diagnostics"))
            .id(egui::Id::unique("session-diagnostics-window"))
            .open(&mut open)
            .default_width(340.0)
            .min_width(220.0)
            .resizable(true)
            .show(ctx, |ui| {
                draw_window_header(ui, &t, header);
                draw_window_controls(ui, &t, recording, &mut collected);
                draw_window_options(ui, options, &mut collected);
            });
        app.session_diag.window_open = open;
        apply_collected(app, ctx, collected);
    }
    draw_live_hud(app, ctx);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame_stages::FrameStages;

    fn sample_stage(t: f64, frame_ms: f64, command_ms: f64) -> FrameStages {
        let mut s = FrameStages::default();
        s.start(t, 0);
        s.frame_ms = frame_ms;
        s.command_ms = command_ms;
        s.path = "gpu";
        s.refresh = "gpu-full";
        s
    }

    #[test]
    fn recording_off_by_default_and_multi_tab_transitions_logged() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        assert!(!app.session_diag.recording);
        assert!(!app.session_diag.options.auto_record_on_launch);
        assert!(!app.session_diag.options.show_hud);

        record_frame(&mut app, &sample_stage(100.0, 12.0, 0.0));
        assert_eq!(app.session_diag.total_frames, 0);
        assert!(app.session_diag.events.is_empty());

        start_recording(&mut app, false);
        app.run("file.new", json!({"width": 64, "height": 64})).unwrap();
        record_frame(&mut app, &sample_stage(200.0, 8.0, 0.0));
        app.run("file.new", json!({"width": 128, "height": 96})).unwrap();
        record_frame(&mut app, &sample_stage(220.0, 8.0, 0.0));
        app.run("file.new", json!({"width": 256, "height": 128})).unwrap();
        if let Some(st) = app.session.active_mut() {
            let doc = std::sync::Arc::make_mut(&mut st.doc);
            doc.timeline = Some(photocraft_doc::Timeline {
                fps: 24.0,
                duration: 12,
                current: 0,
                work_start: 0,
                work_end: 12,
                step: 1,
                markers: Vec::new(),
                audio_offset: 0,
                camera: None,
            });
            let mut cam = photocraft_doc::CameraTrack::default();
            cam.multiplane.enabled = true;
            doc.cameras = Some(photocraft_doc::CameraRig::from_single(cam));
        }
        record_frame(&mut app, &sample_stage(240.0, 8.0, 0.0));

        let id0 = app.session.documents()[0].doc.id.0;
        let name0 = app.session.documents()[0].doc.name.clone();
        let name2 = app.session.documents()[2].doc.name.clone();
        app.session.set_active(0);
        record_frame(&mut app, &sample_stage(260.0, 8.0, 0.0));

        app.run("file.close", json!({})).unwrap();
        record_frame(&mut app, &sample_stage(280.0, 8.0, 0.0));

        let report = format_report(&app);
        assert!(report.contains("[TAB_OPEN]"), "{report}");
        assert!(report.contains("[TAB_SWITCH]"), "{report}");
        assert!(report.contains("[TAB_CLOSE]"), "{report}");
        assert!(report.contains(&format!("doc={id0}")), "{report}");
        let snap = report.split("=== OPEN TABS SNAPSHOT ===").nth(1).and_then(|s| s.split("=== SESSION SUMMARY ===").next()).unwrap_or_default();
        assert!(!snap.contains(&format!("name=\"{name0}\"")), "closed tab should not remain: {snap}");
        assert!(snap.contains(&format!("name=\"{name2}\"")), "timeline tab should remain: {snap}");
        assert!(snap.contains("multiplane=true"), "{snap}");
        assert_eq!(app.session.documents().len(), 2);
    }

    #[test]
    fn adaptive_hitch_detection_and_user_mark_captures_rolling_frames() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 64, "height": 64})).unwrap();
        if let Some(st) = app.session.active_mut() {
            let doc = std::sync::Arc::make_mut(&mut st.doc);
            doc.timeline = Some(photocraft_doc::Timeline {
                fps: 24.0,
                duration: 24,
                current: 0,
                work_start: 0,
                work_end: 24,
                step: 1,
                markers: Vec::new(),
                audio_offset: 0,
                camera: None,
            });
        }
        start_recording(&mut app, false);

        for i in 0..100u64 {
            let t = 1_000.0 + (i as f64) * 16.0;
            note_camera_preview(&mut app, 2.0, CameraFrameSourceKind::CpuLive);
            note_camera_preview(&mut app, 1.5, CameraFrameSourceKind::GpuCached);
            record_frame(&mut app, &sample_stage(t, 8.0, 0.0));
        }
        assert_eq!(app.session_diag.hitch_count, 0);
        assert_eq!(app.session_diag.recent_frames.len(), MAX_RECENT_FRAMES);
        assert_eq!(app.session_diag.recent_frames.back().unwrap().cam_source, CameraFrameSourceKind::CpuLive);

        // Non-playback hitch.
        record_frame(&mut app, &sample_stage(2_700.0, 40.0, 0.0));
        assert_eq!(app.session_diag.hitch_count, 1);

        // Playback frames: fast warm-up then interval spike after > 2 frames.
        app.ui.timeline.playing = true;
        record_frame(&mut app, &sample_stage(2_716.0, 10.0, 0.0));
        record_frame(&mut app, &sample_stage(2_758.0, 10.0, 0.0));
        record_frame(&mut app, &sample_stage(2_850.0, 10.0, 0.0));
        assert!(app.session_diag.hitch_count >= 2, "expected playback interval spike hitch");

        mark_issue(&mut app);
        assert_eq!(app.session_diag.marks.len(), 1);
        assert_eq!(app.session_diag.marks[0].frames.len(), MAX_RECENT_FRAMES);
        assert!(app.session_diag.recent_frames.len() <= MAX_RECENT_FRAMES);

        let report = format_report(&app);
        assert!(report.contains("=== USER ISSUE MARKS ==="), "{report}");
        assert!(report.contains("MARK #1"), "{report}");
        assert!(report.contains("preceding 90 frames"), "{report}");
        assert!(report.contains("=== DETECTED HITCHES ==="), "{report}");
        assert!(report.contains("playback-interval-spike"), "{report}");
        assert!(report.contains("cpu-live"), "{report}");
    }

    #[test]
    fn options_persist_and_restore_auto_record_on_launch() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.session_diag.options.auto_record_on_launch = true;
        app.session_diag.options.show_hud = true;
        persist_options(&mut app);

        let prefs_json = serde_json::to_value(app.session.prefs()).unwrap();
        let restored_prefs: photocraft_engine::prefs::Preferences = serde_json::from_value(prefs_json).unwrap();
        let mut session = photocraft_engine::Session::new();
        session.prefs.edit(|p| *p = restored_prefs);
        let fresh = PhotocraftApp::new(session, crate::Services::default());

        assert!(fresh.session_diag.options.auto_record_on_launch);
        assert!(fresh.session_diag.options.show_hud);
        assert!(fresh.session_diag.recording);
        assert!(fresh.session_diag.events.iter().any(|e| e.tag == "SESSION_START" && e.detail.contains("auto_record=true")));
    }

    #[test]
    fn help_menu_exposes_and_toggles_session_diagnostics() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        let ctx = egui::Context::default();
        let item = crate::menus::menu_items(&app)
            .into_iter()
            .find(|i| i.id == MENU_ID)
            .expect("help.sessionDiagnostics menu item should exist");
        assert_eq!(item.path, ["Help"]);
        assert!(item.enabled);
        assert_eq!(item.checked, Some(false));

        let res = crate::menus::invoke(&mut app, &ctx, MENU_ID, json!({})).unwrap();
        assert_eq!(res["open"], true);
        assert!(app.session_diag.window_open);
        let item = crate::menus::menu_items(&app).into_iter().find(|i| i.id == MENU_ID).unwrap();
        assert_eq!(item.checked, Some(true));

        let res = crate::menus::invoke(&mut app, &ctx, MENU_ID, json!({})).unwrap();
        assert_eq!(res["open"], false);
        assert!(!app.session_diag.window_open);
    }

    #[test]
    fn playhead_stepping_does_not_flood_doc_change_events() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 64, "height": 64})).unwrap();
        if let Some(st) = app.session.active_mut() {
            let doc = std::sync::Arc::make_mut(&mut st.doc);
            doc.timeline = Some(photocraft_doc::Timeline {
                fps: 24.0,
                duration: 24,
                current: 0,
                work_start: 0,
                work_end: 24,
                step: 1,
                markers: Vec::new(),
                audio_offset: 0,
                camera: None,
            });
        }
        start_recording(&mut app, false);
        record_frame(&mut app, &sample_stage(1_000.0, 8.0, 0.0));

        for i in 1..=10u64 {
            if let Some(st) = app.session.active_mut() {
                st.bump_non_edit_revision();
                if let Some(tl) = std::sync::Arc::make_mut(&mut st.doc).timeline.as_mut() {
                    tl.current = (i as usize) % 24;
                }
            }
            record_frame(&mut app, &sample_stage(1_000.0 + (i as f64) * 16.0, 8.0, 0.0));
        }
        assert_eq!(app.session_diag.events.iter().filter(|e| e.tag == "DOC_CHANGE").count(), 0);

        app.run("layer.new.layer", json!({})).unwrap();
        record_frame(&mut app, &sample_stage(1_200.0, 8.0, 0.0));
        let doc_changes: Vec<_> = app.session_diag.events.iter().filter(|e| e.tag == "DOC_CHANGE").collect();
        assert_eq!(doc_changes.len(), 1, "expected exactly one DOC_CHANGE event");
        assert!(doc_changes[0].detail.contains("edit_rev="), "{}", doc_changes[0].detail);
    }

    #[test]
    fn playback_summary_separates_idle_repaints_from_gpu_live() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 64, "height": 64})).unwrap();
        start_recording(&mut app, false);
        app.ui.timeline.playing = true;

        let mut idle = sample_stage(1_000.0, 8.0, 0.0);
        idle.refresh = "";
        record_frame(&mut app, &idle);

        let mut cache_hit = sample_stage(1_100.0, 6.0, 0.0);
        cache_hit.refresh = "cache";
        record_frame(&mut app, &cache_hit);

        let mut gpu_live = sample_stage(1_200.0, 12.0, 0.0);
        gpu_live.refresh = "gpu-full";
        record_frame(&mut app, &gpu_live);

        let mut cpu = sample_stage(1_300.0, 18.0, 0.0);
        cpu.path = "cpu";
        cpu.refresh = "cpu-full";
        record_frame(&mut app, &cpu);

        let mut idle_flush = sample_stage(2_050.0, 8.0, 0.0);
        idle_flush.refresh = "";
        record_frame(&mut app, &idle_flush);

        let report = format_report(&app);
        assert!(report.contains("mix=(gpu_c:1 gpu_l:1 cpu:1 idle:2)"), "{report}");
    }

    #[test]
    fn stop_recording_freezes_elapsed_time_and_resume_continues() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        start_recording(&mut app, false);
        let t_before_stop = crate::gpu_canvas::now_ms();
        app.session_diag.session_start_ms = t_before_stop - 5_000.0;

        stop_recording(&mut app);
        let frozen = app.session_diag.elapsed_ms(t_before_stop + 10_000.0);
        assert!((frozen - 5_000.0).abs() < 250.0, "expected frozen ~5000ms, got {frozen}");
        assert_eq!(app.session_diag.elapsed_ms(t_before_stop + 60_000.0), frozen);
        let report = format_report(&app);
        let elapsed_line = report.lines().find(|l| l.starts_with("elapsed_sec=")).expect("elapsed_sec line missing");
        let parsed: f64 = elapsed_line.trim_start_matches("elapsed_sec=").parse().unwrap();
        assert!((parsed - 5.0).abs() < 0.25, "expected report elapsed_sec ~5.0, got {elapsed_line}");

        start_recording(&mut app, false);
        let resumed_now = crate::gpu_canvas::now_ms();
        let resumed = app.session_diag.elapsed_ms(resumed_now);
        assert!((resumed - frozen).abs() < 250.0, "expected resumed ~{frozen}ms, got {resumed}");
        let advanced = app.session_diag.elapsed_ms(resumed_now + 2_000.0);
        assert!((advanced - (resumed + 2_000.0)).abs() < 1.0, "expected advancing elapsed, got {advanced}");
    }
}
