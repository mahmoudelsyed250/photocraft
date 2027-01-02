//! Window › Timeline: a flexible panel (docked bottom or resizable floating) that creates and
//! drives the document timeline. All actions run engine `timeline.*` or `animation.*` commands so
//! the control channel and UI share one implementation.

use std::collections::{BTreeMap, BTreeSet};

use egui::{Rect, RichText, Sense, Stroke, StrokeKind, pos2, vec2};
use photocraft_doc::{AudioClipId, AudioTrackId, CelId, CelKind, Document, LayerId, VideoData};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::file_dialog::{FileDialogAnswer, FileDialogRequest};
use crate::panels::timeline_audio::{AudioClipDrag, AudioPanelSource, AudioUiState};
use crate::theme::Tokens;

/// Unified frame block height and split zones, in points.
pub(crate) const CELL_H: f32 = 38.0;
pub(crate) const SUBHEADER_H: f32 = 14.0;
pub(crate) const MIN_CELL_PITCH: f32 = crate::panels::timeline_ruler::MIN_TIMELINE_PITCH;
pub(crate) const MAX_CELL_PITCH: f32 = crate::panels::timeline_ruler::MAX_TIMELINE_PITCH;
const DEFAULT_CELL_PITCH: f32 = 18.0;
const DEFAULT_DOCKED_HEIGHT: f32 = 250.0;
const DEFAULT_FLOAT_SIZE: [f32; 2] = [820.0, 290.0];
const FLOAT_MIN_W: f32 = 460.0;
const FLOAT_MAX_W: f32 = 1600.0;
const FLOAT_MIN_H: f32 = 140.0;
const FLOAT_MAX_H: f32 = 520.0;
const DEFAULT_BEFORE_OPACITY: [f32; 10] = [0.45, 0.28, 0.18, 0.14, 0.11, 0.09, 0.07, 0.06, 0.05, 0.04];
const DEFAULT_AFTER_OPACITY: [f32; 10] = [0.40, 0.25, 0.15, 0.12, 0.10, 0.08, 0.06, 0.05, 0.04, 0.03];
const DEFAULT_COLOR_BEFORE: [u8; 3] = [235, 65, 55];
const DEFAULT_COLOR_AFTER: [u8; 3] = [55, 145, 245];
pub const SHIFT_OFFSET_MAX: f32 = 100_000.0;
pub const SHIFT_SCALE_MIN: f32 = 0.05;
pub const SHIFT_SCALE_MAX: f32 = 20.0;
pub const MAX_ONION_PINNED_FRAMES: usize = 3;

pub fn sanitize_shift_offset(v: f32) -> f32 {
    if v.is_finite() { v.clamp(-SHIFT_OFFSET_MAX, SHIFT_OFFSET_MAX) } else { 0.0 }
}

pub fn sanitize_shift_scale(v: f32) -> f32 {
    if v.is_finite() { v.clamp(SHIFT_SCALE_MIN, SHIFT_SCALE_MAX) } else { 1.0 }
}

pub fn sanitize_master_opacity(v: f32) -> f32 {
    if v.is_finite() { v.clamp(0.0, 1.0) } else { 1.0 }
}

fn default_shift_scale() -> f32 {
    1.0
}

fn default_docked_height() -> f32 {
    DEFAULT_DOCKED_HEIGHT
}

fn default_float_size() -> [f32; 2] {
    DEFAULT_FLOAT_SIZE
}

fn default_cell_pitch() -> f32 {
    DEFAULT_CELL_PITCH
}

fn default_true() -> bool {
    true
}

fn default_stretch_factor() -> f32 {
    1.5
}

pub const MIN_CACHE_RAM_LIMIT_MB: u32 = 512;
pub const MAX_CACHE_RAM_LIMIT_MB: u32 = 4096;
pub const DEFAULT_CACHE_RAM_LIMIT_MB: u32 = 1024;

fn default_cache_ram_limit_mb() -> u32 {
    DEFAULT_CACHE_RAM_LIMIT_MB
}

fn default_cache_disk_limit_gb() -> u32 {
    crate::canvas::playback_cache_disk::DEFAULT_DISK_LIMIT_GB
}

/// User-selectable playback caching mode controlling idle auto-caching and manual cache access.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PlaybackCacheMode {
    Off,
    Manual,
    #[default]
    Auto,
    On,
}

/// Controls where the green/teal ruler playback cache bar is painted.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CacheBarVisibility {
    #[default]
    Hidden,
    AudioStudioOnly,
    TimelineAndAudioStudio,
}

/// Frame range targeted by idle auto-caching when enabled.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PlaybackCacheAutoRange {
    #[default]
    NearPlayhead,
    WorkArea,
}

fn default_pip_width() -> f32 {
    240.0
}

fn default_before_on() -> [bool; 10] {
    [true, true, false, false, false, false, false, false, false, false]
}

fn default_after_on() -> [bool; 10] {
    [true, false, false, false, false, false, false, false, false, false]
}

fn default_before_opacity() -> [f32; 10] {
    DEFAULT_BEFORE_OPACITY
}

fn default_after_opacity() -> [f32; 10] {
    DEFAULT_AFTER_OPACITY
}

fn default_color_before() -> [u8; 3] {
    DEFAULT_COLOR_BEFORE
}

fn default_color_after() -> [u8; 3] {
    DEFAULT_COLOR_AFTER
}

/// Stepping rule used by the Light Table (Onion Skin) to locate before/after cels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OnionStepMode {
    #[default]
    Instances,
    Frames,
    KeysOnly,
}

/// Color rendering mode used by the Light Table (Onion Skin) for neighbor and pinned cels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OnionDisplayMode {
    #[default]
    SmartTint,
    Original,
    DropWhite,
}

/// Persistent Light Table reference frame pinned independently of the playhead.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct OnionPinnedFrame {
    pub frame: usize,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

/// Persistent Light Table (10..1 | 0 | 1..10 Onion Skin) & Shift & Trace state.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OnionSkinSettings {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub popup_open: bool,
    #[serde(default = "default_before_on")]
    pub before_on: [bool; 10],
    #[serde(default = "default_before_opacity")]
    pub before_opacity: [f32; 10],
    #[serde(default = "default_after_on")]
    pub after_on: [bool; 10],
    #[serde(default = "default_after_opacity")]
    pub after_opacity: [f32; 10],
    #[serde(default = "default_color_before")]
    pub color_before: [u8; 3],
    #[serde(default = "default_color_after")]
    pub color_after: [u8; 3],
    #[serde(default)]
    pub mode: OnionStepMode,
    #[serde(default)]
    pub display_mode: OnionDisplayMode,
    #[serde(default = "default_true")]
    pub hide_on_play: bool,
    #[serde(default = "default_one_f32")]
    pub master_opacity: f32,
    #[serde(default)]
    pub active_layer_only: bool,
    #[serde(default)]
    pub pinned_frames: Vec<OnionPinnedFrame>,
    #[serde(default)]
    pub muted_layers: BTreeSet<u64>,
    #[serde(default)]
    pub shift_trace_enabled: bool,
    #[serde(default, skip)]
    pub shift_trace_editing: bool,
    #[serde(default, skip)]
    pub shift_trace_open: bool,
    #[serde(default, skip)]
    pub layers_section_open: bool,
    #[serde(default)]
    pub shift_offset: [f32; 2],
    #[serde(default)]
    pub shift_rotation_deg: f32,
    #[serde(default)]
    pub pinned: bool,
    #[serde(default = "default_shift_scale")]
    pub shift_scale: f32,
    #[serde(default)]
    pub shift_flip_h: bool,
    #[serde(default)]
    pub shift_flip_v: bool,
}

impl Default for OnionSkinSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            popup_open: false,
            before_on: default_before_on(),
            before_opacity: default_before_opacity(),
            after_on: default_after_on(),
            after_opacity: default_after_opacity(),
            color_before: default_color_before(),
            color_after: default_color_after(),
            mode: OnionStepMode::Instances,
            display_mode: OnionDisplayMode::SmartTint,
            hide_on_play: true,
            master_opacity: 1.0,
            active_layer_only: false,
            pinned_frames: Vec::new(),
            muted_layers: BTreeSet::new(),
            shift_trace_enabled: false,
            shift_trace_editing: false,
            shift_trace_open: false,
            layers_section_open: false,
            shift_offset: [0.0, 0.0],
            shift_rotation_deg: 0.0,
            pinned: false,
            shift_scale: 1.0,
            shift_flip_h: false,
            shift_flip_v: false,
        }
    }
}

impl OnionSkinSettings {
    /// Restores the default smooth stepped opacity curve across all 20 before/after slots.
    pub fn apply_auto_falloff(&mut self) {
        self.before_opacity = DEFAULT_BEFORE_OPACITY;
        self.after_opacity = DEFAULT_AFTER_OPACITY;
    }

    /// Resets Shift & Trace translation offset, rotation, scale, and flips without touching pixels.
    pub fn reset_shift_trace(&mut self) {
        self.shift_offset = [0.0, 0.0];
        self.shift_rotation_deg = 0.0;
        self.shift_scale = 1.0;
        self.shift_flip_h = false;
        self.shift_flip_v = false;
    }

    /// Toggles `frame` in `pinned_frames` (toggles `enabled` if already pinned; otherwise inserts up to 3 unique pins).
    pub fn toggle_pin_frame(&mut self, frame: usize) {
        if let Some(existing) = self.pinned_frames.iter_mut().find(|p| p.frame == frame) {
            existing.enabled = !existing.enabled;
            return;
        }
        if self.pinned_frames.len() < MAX_ONION_PINNED_FRAMES {
            self.pinned_frames.push(OnionPinnedFrame { frame, enabled: true });
        }
    }

    /// Removes `frame` from `pinned_frames` if present.
    pub fn remove_pin_frame(&mut self, frame: usize) {
        self.pinned_frames.retain(|p| p.frame != frame);
    }

    /// Prunes out-of-range or duplicate pinned frames and caps to `MAX_ONION_PINNED_FRAMES`.
    pub(crate) fn prune_pinned_frames(&mut self, duration: usize) {
        let mut seen = BTreeSet::new();
        self.pinned_frames.retain(|p| p.frame < duration && seen.insert(p.frame));
        self.pinned_frames.truncate(MAX_ONION_PINNED_FRAMES);
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StripDrag {
    Scrub,
    Stretch { head: usize, start_x: f32, delta: i32 },
    RangeSelect { anchor_layer: LayerId, anchor_frame: usize, additive: bool },
    MoveSelection { grab_layer: LayerId, grab_frame: usize, delta: i32, target_layer: Option<LayerId> },
    PreCompOffset {
        layer_id: LayerId,
        orig_offset: i32,
        start_x: f32,
        delta_frames: i32,
        last_applied_delta: i32,
        mutated: bool,
    },
}

/// Anchor cell `(layer, frame)` for Shift+Click / Ctrl+Shift+Click range selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SelectionAnchor {
    pub layer: LayerId,
    pub frame: usize,
}

/// Active vertical drag & drop layer reorder state in Stack View.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StackLayerDrag {
    pub drag_id: LayerId,
    pub target: Option<(LayerId, bool)>,
}

/// Active left-column interaction state for Multi-Track Stack View.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct StackColumnState {
    pub selected_layers: BTreeSet<LayerId>,
    pub layer_anchor: Option<LayerId>,
    pub rename: Option<(LayerId, String)>,
    pub layer_drag: Option<StackLayerDrag>,
}

/// Active multi-edge resize state for the floating Timeline window.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FloatResizeState {
    pub edges: u8,
    pub start_pos: [f32; 2],
    pub start_rect: Rect,
}

/// Unified typed Timeline selection across 1D single-row, 2D multi-track layers, Audio, and Camera.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum TimelineSelection {
    #[default]
    None,
    Drawing(BTreeMap<LayerId, BTreeSet<usize>>),
    Audio {
        start: usize,
        end: usize,
        clips: BTreeSet<AudioClipId>,
        anchor: Option<AudioClipId>,
    },
    Camera(BTreeSet<usize>),
}

impl TimelineSelection {
    pub fn is_empty(&self) -> bool {
        match self {
            Self::None => true,
            Self::Drawing(map) => map.values().all(BTreeSet::is_empty),
            Self::Audio { .. } => false,
            Self::Camera(frames) => frames.is_empty(),
        }
    }

    pub fn clear(&mut self) {
        *self = Self::None;
    }

    pub fn total_cells(&self) -> usize {
        match self {
            Self::None => 0,
            Self::Drawing(map) => map.values().map(BTreeSet::len).sum(),
            Self::Audio { start, end, clips, .. } => {
                if clips.is_empty() {
                    end.saturating_sub(*start).saturating_add(1)
                } else {
                    clips.len()
                }
            }
            Self::Camera(frames) => frames.len(),
        }
    }

    pub fn is_multi(&self) -> bool {
        self.total_cells() > 1
    }

    pub fn contains_drawing(&self, layer: LayerId, frame: usize) -> bool {
        match self {
            Self::Drawing(map) => map.get(&layer).is_some_and(|s| s.contains(&frame)),
            _ => false,
        }
    }

    pub fn layer_frames(&self, layer: LayerId) -> Option<&BTreeSet<usize>> {
        match self {
            Self::Drawing(map) => map.get(&layer),
            _ => None,
        }
    }

    pub fn active_layer_frames(&self, active: Option<LayerId>) -> BTreeSet<usize> {
        let Some(lid) = active else { return BTreeSet::new() };
        self.layer_frames(lid).cloned().unwrap_or_default()
    }

    pub fn frame_bounds(&self) -> Option<(usize, usize)> {
        match self {
            Self::None => None,
            Self::Drawing(map) => {
                let mut lo = usize::MAX;
                let mut hi = 0usize;
                let mut any = false;
                for frames in map.values() {
                    if let (Some(&f), Some(&l)) = (frames.first(), frames.last()) {
                        lo = lo.min(f);
                        hi = hi.max(l);
                        any = true;
                    }
                }
                any.then_some((lo, hi))
            }
            Self::Audio { start, end, .. } => Some((*start, *end)),
            Self::Camera(frames) => Some((*frames.first()?, *frames.last()?)),
        }
    }

    pub fn set_single_drawing(&mut self, layer: LayerId, frame: usize) {
        let mut map = BTreeMap::new();
        let mut set = BTreeSet::new();
        set.insert(frame);
        map.insert(layer, set);
        *self = Self::Drawing(map);
    }

    pub fn toggle_drawing(&mut self, layer: LayerId, frame: usize) {
        let mut map = match std::mem::take(self) {
            Self::Drawing(m) => m,
            _ => BTreeMap::new(),
        };
        let entry = map.entry(layer).or_default();
        if !entry.remove(&frame) {
            entry.insert(frame);
        }
        map.retain(|_, s| !s.is_empty());
        *self = if map.is_empty() { Self::None } else { Self::Drawing(map) };
    }

    pub fn set_drawing_range(&mut self, layers: &[LayerId], lo: usize, hi: usize) {
        let mut map = BTreeMap::new();
        let (a, b) = (lo.min(hi), lo.max(hi));
        for &lid in layers {
            map.insert(lid, (a..=b).collect());
        }
        *self = if map.is_empty() { Self::None } else { Self::Drawing(map) };
    }

    pub fn add_drawing_range(&mut self, layers: &[LayerId], lo: usize, hi: usize) {
        let mut map = match std::mem::take(self) {
            Self::Drawing(m) => m,
            _ => BTreeMap::new(),
        };
        let (a, b) = (lo.min(hi), lo.max(hi));
        for &lid in layers {
            map.entry(lid).or_default().extend(a..=b);
        }
        map.retain(|_, s| !s.is_empty());
        *self = if map.is_empty() { Self::None } else { Self::Drawing(map) };
    }

    pub fn select_audio(&mut self, start: usize, end: usize) {
        *self = Self::Audio {
            start: start.min(end),
            end: start.max(end),
            clips: BTreeSet::new(),
            anchor: None,
        };
    }

    pub fn select_audio_clip(&mut self, clip: AudioClipId, start: usize, end: usize) {
        let mut clips = BTreeSet::new();
        clips.insert(clip);
        *self = Self::Audio {
            start: start.min(end),
            end: start.max(end),
            clips,
            anchor: Some(clip),
        };
    }

    pub fn toggle_audio_clip(&mut self, clip: AudioClipId, start: usize, end: usize) {
        let mut clips = match std::mem::take(self) {
            Self::Audio { clips, .. } => clips,
            _ => BTreeSet::new(),
        };
        if !clips.remove(&clip) {
            clips.insert(clip);
        }
        if clips.is_empty() {
            *self = Self::None;
        } else {
            let anchor = clips.contains(&clip).then_some(clip).or_else(|| clips.iter().next().copied());
            *self = Self::Audio {
                start: start.min(end),
                end: start.max(end),
                clips,
                anchor,
            };
        }
    }

    pub fn select_audio_clip_range(&mut self, ordered: &[AudioClipId], clicked: AudioClipId, start: usize, end: usize, additive: bool) {
        let (mut clips, anchor_opt) = match self {
            Self::Audio { clips, anchor, .. } => (if additive { clips.clone() } else { BTreeSet::new() }, *anchor),
            _ => (BTreeSet::new(), None),
        };
        let anchor_id = anchor_opt.filter(|a| ordered.contains(a)).unwrap_or(clicked);
        if let (Some(i0), Some(i1)) = (ordered.iter().position(|c| *c == anchor_id), ordered.iter().position(|c| *c == clicked)) {
            let (lo, hi) = (i0.min(i1), i0.max(i1));
            for &cid in &ordered[lo..=hi] {
                clips.insert(cid);
            }
        } else {
            clips.insert(clicked);
        }
        *self = Self::Audio {
            start: start.min(end),
            end: start.max(end),
            clips,
            anchor: Some(anchor_id),
        };
    }

    pub fn set_audio_clips(&mut self, new_clips: impl IntoIterator<Item = AudioClipId>, start: usize, end: usize) {
        let clips: BTreeSet<AudioClipId> = new_clips.into_iter().collect();
        if clips.is_empty() {
            *self = Self::None;
        } else {
            let anchor = clips.iter().next().copied();
            *self = Self::Audio {
                start: start.min(end),
                end: start.max(end),
                clips,
                anchor,
            };
        }
    }

    pub fn selected_audio_clips(&self) -> Vec<AudioClipId> {
        match self {
            Self::Audio { clips, .. } => clips.iter().copied().collect(),
            _ => Vec::new(),
        }
    }

    pub fn contains_audio_clip(&self, clip: AudioClipId) -> bool {
        match self {
            Self::Audio { clips, .. } => clips.contains(&clip),
            _ => false,
        }
    }

    pub fn select_camera_frame(&mut self, frame: usize, additive: bool) {
        if additive {
            let mut frames = match std::mem::take(self) {
                Self::Camera(f) => f,
                _ => BTreeSet::new(),
            };
            if !frames.remove(&frame) {
                frames.insert(frame);
            }
            *self = if frames.is_empty() { Self::None } else { Self::Camera(frames) };
        } else {
            let mut frames = BTreeSet::new();
            frames.insert(frame);
            *self = Self::Camera(frames);
        }
    }

    pub fn camera_frames(&self) -> Option<&BTreeSet<usize>> {
        match self {
            Self::Camera(f) => Some(f),
            _ => None,
        }
    }

    pub fn contains_camera_frame(&self, frame: usize) -> bool {
        match self {
            Self::Camera(f) => f.contains(&frame),
            _ => false,
        }
    }

    pub fn set_camera_frames(&mut self, frames: impl IntoIterator<Item = usize>) {
        let set: BTreeSet<usize> = frames.into_iter().collect();
        *self = if set.is_empty() { Self::None } else { Self::Camera(set) };
    }

    pub fn select_camera_range(&mut self, all_key_frames: &[usize], anchor: usize, clicked: usize, additive: bool) {
        let mut frames = if additive {
            match self {
                Self::Camera(f) => f.clone(),
                _ => BTreeSet::new(),
            }
        } else {
            BTreeSet::new()
        };
        let lo = anchor.min(clicked);
        let hi = anchor.max(clicked);
        for &kf in all_key_frames {
            if (lo..=hi).contains(&kf) {
                frames.insert(kf);
            }
        }
        frames.insert(clicked);
        *self = if frames.is_empty() { Self::None } else { Self::Camera(frames) };
    }

    /// Prunes missing layers and out-of-range frames after Undo, layer deletion, or duration shrink.
    pub fn sanitize(&mut self, doc: &Document) {
        let len = doc.timeline.as_ref().map_or(0, |t| t.duration);
        if len == 0 {
            self.clear();
            return;
        }
        match self {
            Self::None => {}
            Self::Drawing(map) => {
                map.retain(|lid, frames| {
                    let Some(layer) = doc.layer(*lid) else { return false };
                    let max_f = layer.video.as_ref().map_or(len, |v| v.len().min(len));
                    frames.retain(|&f| f < max_f);
                    !frames.is_empty()
                });
                if map.is_empty() {
                    *self = Self::None;
                }
            }
            Self::Audio { start, end, clips, anchor } => {
                let Some(audio) = doc.audio.as_ref().filter(|a| !a.is_empty()) else {
                    *self = Self::None;
                    return;
                };
                if !clips.is_empty() {
                    clips.retain(|cid| audio.tracks.iter().any(|t| t.clips.iter().any(|c| c.id == *cid)));
                    if clips.is_empty() {
                        *self = Self::None;
                        return;
                    }
                    if let Some(a) = *anchor
                        && !clips.contains(&a)
                    {
                        *anchor = clips.iter().next().copied();
                    }
                } else if *start >= len {
                    *self = Self::None;
                    return;
                }
                *start = (*start).min(len - 1);
                *end = (*end).min(len - 1).max(*start);
            }
            Self::Camera(frames) => {
                let has_cam = doc.cameras.as_ref().is_some_and(|r| !r.tracks.is_empty())
                    || doc.timeline.as_ref().and_then(|t| t.camera.as_ref()).is_some();
                if !has_cam {
                    *self = Self::None;
                } else {
                    frames.retain(|&f| f < len);
                    if frames.is_empty() {
                        *self = Self::None;
                    }
                }
            }
        }
    }
}

/// Timeline strip layout: compact single row, full multi-track stack, or filtered to current frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum TimelineViewMode {
    #[default]
    SingleRow,
    StackAll,
    StackAtFrame,
}

/// Top-level timeline content filter tabs: `Layers | Audio | Camera/Graph | All`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum TimelineFilterTab {
    #[default]
    All,
    Layers,
    Audio,
    CameraGraph,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SequenceImportTarget {
    FolderLinked,
    NewLayer,
    CurrentInsert,
    CurrentReplace,
}

/// Pending multi-file audio drop awaiting the user's Parallel vs Sequential placement choice.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PendingAudioDrop {
    pub paths: Vec<String>,
    pub target_frame: usize,
    pub target_track_id: Option<AudioTrackId>,
}

fn default_one_f32() -> f32 {
    1.0
}

fn default_scrub_window_ms() -> f32 {
    crate::panels::timeline_audio::DEFAULT_SCRUB_WINDOW_MS
}

/// Timeline panel view state.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TimelineUi {
    pub open: bool,
    /// Playing back (auto-advancing the playhead at the frame rate).
    #[serde(default)]
    pub playing: bool,
    /// egui time (seconds) of the last auto-advance.
    #[serde(default, skip)]
    pub last_time: f64,
    /// The scene settings window: the scene's length and frame rate.
    #[serde(default)]
    pub scene: SceneSettings,
    /// Hide source layers after Record Visible into Frame / Layer from Visible.
    #[serde(default)]
    pub hide_sources: bool,
    /// Scoped shape tool mode while an animation layer is active (None = automatic "pixels").
    #[serde(default, skip)]
    pub anim_shape_mode: Option<String>,
    /// Scoped pen tool mode while an animation layer is active (None = automatic "pixels").
    #[serde(default, skip)]
    pub anim_vector_mode: Option<String>,
    /// Scoped Gradient tool override while an animation layer is active (`false` = rasterize into cels).
    #[serde(default, skip)]
    pub anim_gradient_fill_layer: bool,
    /// Whether the Timeline is docked at the bottom edge above the status bar.
    #[serde(default)]
    pub docked_bottom: bool,
    /// Saved height when docked at the bottom.
    #[serde(default = "default_docked_height")]
    pub docked_height: f32,
    /// Saved size when floating.
    #[serde(default = "default_float_size")]
    pub float_size: [f32; 2],
    /// Width of one frame column in the exposure strip (`10.0..=48.0`).
    #[serde(default = "default_cell_pitch")]
    pub cell_pitch: f32,
    /// Hold imported sequence images by `Timeline.step` instead of 1 frame per image.
    #[serde(default)]
    pub import_use_step: bool,
    /// Opt-in: merge consecutive identical images into held cels during menu sequence import.
    #[serde(default)]
    pub import_auto_hold_duplicates: bool,
    /// Opt-in: downscale imported sequence images to 50% during menu sequence import.
    #[serde(default)]
    pub import_half_scale: bool,
    /// Use zero-RAM linked streaming when importing image sequences.
    #[serde(default = "default_true")]
    pub import_linked: bool,
    /// Last drawn panel/window rectangle for safe sequence Drag-and-Drop routing.
    #[serde(default, skip)]
    pub last_rect: Option<Rect>,
    /// Last drawn floating header rectangle so dragging cells never drags the window.
    #[serde(default, skip)]
    pub last_header_rect: Option<Rect>,
    /// Last drawn strip viewport rectangle for Ctrl+Wheel zoom targeting.
    #[serde(default, skip)]
    pub last_strip_rect: Option<Rect>,
    /// Screen-space X of frame 0 inside the strip/stack scroll canvas.
    #[serde(default, skip)]
    pub last_strip_content_x0: Option<f32>,
    /// Latest hovered 0-based frame index inside the exposure strip or stack grid.
    #[serde(default, skip)]
    pub hovered_frame: Option<usize>,
    /// Per-drag O(1) cache for OS hovered-file classification (zero repeated `is_dir()` syscalls).
    #[serde(default, skip)]
    pub(crate) hover_drop_cache: Option<crate::file_open::HoveredDropCache>,
    /// Accurate OS hovered-file count recorded in `raw_input_hook` before truncation.
    #[serde(default, skip)]
    pub(crate) hover_files_count: usize,
    /// Last cursor position observed while OS-dragged files hovered over the window.
    #[serde(default, skip)]
    pub(crate) last_drag_hover_pos: Option<egui::Pos2>,
    /// Monotonic timestamp (ms) when `last_drag_hover_pos` was last updated.
    #[serde(default, skip)]
    pub(crate) last_drag_hover_ms: f64,
    /// egui layer ID of Audio Studio when last rendered (for drop occlusion checks).
    #[serde(default, skip)]
    pub(crate) last_audio_studio_layer: Option<egui::LayerId>,
    /// Screen rectangle of the Light Table split toolbar button for click-outside guards.
    #[serde(default, skip)]
    pub light_table_btn_rect: Option<Rect>,
    /// egui pass counter when Light Table popover was opened, preventing same-click auto-close.
    #[serde(default, skip)]
    pub light_table_opened_pass: u64,
    /// egui frame counter when Light Table popover was opened, preventing same-click auto-close.
    #[serde(default, skip)]
    pub light_table_opened_frame: u64,
    /// Unified pinnable quick-popup state for Camera, Cel Kind, and Capture toolbar buttons.
    #[serde(default, skip)]
    pub camera_popup: crate::panels::timeline_popup::PinnablePopupState,
    #[serde(default, skip)]
    pub cel_kind_popup: crate::panels::timeline_popup::PinnablePopupState,
    #[serde(default, skip)]
    pub capture_popup: crate::panels::timeline_popup::PinnablePopupState,
    /// Last `(doc_id, frame)` sent to the background spill pre-fetch worker.
    #[serde(default, skip)]
    pub last_prefetch_key: Option<(photocraft_doc::DocId, usize)>,
    /// Last `(doc_id, frame, playing, preview_divisor, onion_sig)` dispatched to the linked sequence streamer.
    #[serde(default, skip)]
    pub last_linked_prefetch_key: Option<(photocraft_doc::DocId, usize, bool, u8, u64)>,
    /// Whether `linked_seq_cache::set_repaint_notifier` has been registered with the egui context.
    #[serde(default, skip)]
    pub linked_notifier_registered: bool,
    /// Last playhead frame that triggered auto-scroll.
    #[serde(default, skip)]
    pub last_scrolled_frame: Option<usize>,
    /// Persistent text buffer while typing into the direct Frame jump field.
    #[serde(default, skip)]
    pub frame_input: String,
    /// Persistent text buffer while typing into the direct Step field.
    #[serde(default, skip)]
    pub step_input: String,
    /// Multi-frame selection on the exposure strip (0-based frame indices).
    #[serde(default, skip)]
    pub selected_frames: BTreeSet<usize>,
    /// Anchor frame for Shift+Click / Shift+Drag selection.
    #[serde(default, skip)]
    pub selection_anchor: Option<usize>,
    /// Typed unified selection across Drawing (1D/2D), Audio, and Camera tracks.
    #[serde(default, skip)]
    pub selection: TimelineSelection,
    /// Anchor `(layer, frame)` for Windows-style Shift / Ctrl+Shift selection.
    #[serde(default, skip)]
    pub selection_cell_anchor: Option<SelectionAnchor>,
    /// Snapshot of `selection` before an additive Ctrl+Shift+Drag started.
    #[serde(default, skip)]
    pub drag_base_selection: Option<TimelineSelection>,
    /// Saved top-left position `[x, y]` when floating.
    #[serde(default, skip)]
    pub float_pos: Option<[f32; 2]>,
    /// Active multi-edge resize drag on the floating Timeline window.
    #[serde(default, skip)]
    pub float_resize: Option<FloatResizeState>,
    /// LayerId of the floating Timeline window for safe edge hit-testing.
    #[serde(default, skip)]
    pub last_win_layer: Option<egui::LayerId>,
    /// Active drag state inside the exposure strip.
    #[serde(default, skip)]
    pub strip_drag: Option<StripDrag>,
    /// Frame index targeted by the strip context menu.
    #[serde(default, skip)]
    pub context_frame: Option<usize>,
    /// Light Table (10..1 | 0 | 1..10 Onion Skin) & Shift & Trace settings.
    #[serde(default)]
    pub onion: OnionSkinSettings,
    /// Last equalizer column painted during a continuous horizontal swipe.
    #[serde(default, skip)]
    pub eq_last_col: Option<usize>,
    /// Strip display mode: single compact row, all animation tracks, or tracks drawn at current frame.
    #[serde(default)]
    pub view_mode: TimelineViewMode,
    /// Active header filter tab (`Layers | Audio | Camera/Graph | All`).
    #[serde(default)]
    pub filter_tab: TimelineFilterTab,
    /// Collapse the left layer-name column in Multi-Track Stack View to maximize horizontal frame space.
    #[serde(default)]
    pub stack_names_collapsed: bool,
    /// Optionally show static non-video layers as timeline bars in Multi-Track Stack View.
    #[serde(default)]
    pub stack_include_static: bool,
    /// Link retiming actions (`H`, `R`, stretch, insert/delete frame) across all unlocked animation layers.
    #[serde(default)]
    pub link_tracks: bool,
    /// Frame currently inspected in the Single-Row Frame Cross-Section Popover.
    #[serde(default, skip)]
    pub popover_frame: Option<usize>,
    /// Shared 2D scroll offset for Multi-Track Stack View.
    #[serde(default, skip)]
    pub stack_scroll: egui::Vec2,
    /// Synchronize horizontal zoom & scroll across Timeline, Audio Studio, and Camera & Graph.
    #[serde(default = "default_true")]
    pub sync_zoom_scroll: bool,
    /// Shared horizontal scroll offset for Timeline (SingleRow and Stack).
    #[serde(default, skip)]
    pub timeline_scroll_x: f32,
    /// Render audio waveform bars inside unified frame cell bodies (0 extra rows).
    #[serde(default = "default_true")]
    pub audio_waveform_in_frames: bool,
    /// Show the collapsible Audio Slip Ribbon below the strip for dragging `audio_offset`.
    #[serde(default)]
    pub audio_slip_open: bool,
    /// Play a click-free short audio slice when scrubbing/clicking frames.
    #[serde(default = "default_true")]
    pub audio_scrub_enabled: bool,
    /// Match scrub slice duration to exactly 1 timeline frame instead of the custom Scrub Window.
    #[serde(default)]
    pub audio_scrub_exact_frame: bool,
    /// Mute audio while dragging the playhead backward; uncheck for throttled clean slices.
    #[serde(default = "default_true")]
    pub audio_scrub_mute_backward: bool,
    /// Independent gain multiplier for audio scrubbing (`0.0..=2.0`, default `1.0`).
    #[serde(default = "default_one_f32")]
    pub audio_scrub_volume: f32,
    /// Adjustable scrub slice window in milliseconds (`30.0..=180.0`, default `75.0`).
    #[serde(default = "default_scrub_window_ms")]
    pub audio_scrub_window_ms: f32,
    /// Review playback speed multiplier (`0.25`, `0.5`, `0.75`, `1.0`, `1.5`, `2.0`).
    #[serde(default = "default_one_f32")]
    pub playback_speed: f32,
    /// Active floating editor for creating or modifying an audio/dialogue marker.
    #[serde(default, skip)]
    pub marker_editor: Option<crate::panels::timeline_audio::MarkerEditorState>,
    /// Visual-only waveform display zoom (`0.25..=4.0`, never modifies PCM or mix gain).
    #[serde(default = "default_one_f32")]
    pub audio_waveform_gain: f32,
    /// Configurable Quick Duck ramp duration in seconds (`0.02..=2.0`, default `0.25`).
    #[serde(default, skip)]
    pub audio_quick_duck_ramp_sec: f64,
    /// Live mouse-drag state on an audio clip (Move, Trim, Fade, Slip).
    #[serde(default, skip)]
    pub audio_clip_drag: Option<AudioClipDrag>,
    /// Currently selected volume envelope point `(track_id, clip_id, point_idx)`.
    #[serde(default, skip)]
    pub selected_audio_vol_point: Option<(AudioTrackId, AudioClipId, usize)>,
    /// Active double-click inline rename on an audio track header `(track_id, edit_buffer, source)`.
    #[serde(default, skip)]
    pub audio_rename: Option<(AudioTrackId, String, AudioPanelSource)>,
    /// Screen rectangles of visible audio track lanes for cross-track DnD and clip drag targeting.
    #[serde(default, skip)]
    pub audio_track_rects: Vec<(AudioTrackId, Rect)>,
    #[serde(default, skip)]
    pub audio_track_rects_frame: u64,
    /// Screen rectangles of visible audio track lanes inside Audio Studio.
    #[serde(default, skip)]
    pub audio_studio_track_rects: Vec<(AudioTrackId, Rect)>,
    #[serde(default, skip)]
    pub audio_studio_track_rects_frame: u64,
    #[serde(default, skip)]
    pub audio_studio_lane_rect: Option<Rect>,
    #[serde(default, skip)]
    pub audio_studio_content_x0: Option<f32>,
    /// Independent horizontal frame pitch (zoom) for Audio Studio.
    #[serde(default, skip)]
    pub audio_studio_pitch: f32,
    /// Independent 2D scroll offset for Audio Studio.
    #[serde(default, skip)]
    pub audio_studio_scroll: egui::Vec2,
    /// Track height multiplier in Audio Studio (1.0 = 48px, 1.5 = 80px, 2.0 = 120px).
    #[serde(default, skip)]
    pub audio_studio_row_scale: f32,
    /// Auto-scroll Audio Studio horizontally to follow the playhead during playback.
    #[serde(default, skip)]
    pub audio_studio_follow: bool,
    /// Tracks visually collapsed to a slim 24px row in Audio Studio (never mutes audio).
    #[serde(default, skip)]
    pub audio_studio_collapsed_tracks: BTreeSet<AudioTrackId>,
    /// Pending multi-file audio drop awaiting Parallel vs Sequential placement choice.
    #[serde(default, skip)]
    pub pending_audio_drop: Option<PendingAudioDrop>,
    /// Clock anchor timestamp (seconds) for drift-free playback.
    #[serde(default, skip)]
    pub play_anchor_time: f64,
    /// Frame index at `play_anchor_time`.
    #[serde(default, skip)]
    pub play_anchor_frame: usize,
    /// Elapsed steps already applied since `play_anchor_time`.
    #[serde(default, skip)]
    pub play_last_steps: usize,
    /// Timestamp (seconds) when silent playback began waiting for an active linked-frame decode.
    #[serde(default, skip)]
    pub linked_wait_since: Option<f64>,
    /// Last frame that triggered an audio scrub slice to avoid repeating on steady pointer.
    #[serde(default, skip)]
    pub last_scrub_audio_frame: Option<usize>,
    /// Tracks playing->stopped transitions across external shortcuts to stop audio cleanly.
    #[serde(default, skip)]
    pub was_playing: bool,
    /// Folder IDs collapsed inside the Timeline stack (independent of the Layers panel).
    #[serde(default)]
    pub collapsed_groups: BTreeSet<u64>,
    /// Live Camera View preview on canvas matching active 2D Camera keyframes.
    #[serde(default)]
    pub camera_view_active: bool,
    /// Show the 2D Camera Viewfinder frame overlay on canvas when Camera View is off.
    #[serde(default = "default_true")]
    pub camera_overlay_visible: bool,
    /// Interactive Camera Edit Mode on canvas (gizmos + pivot anchor).
    #[serde(default, skip)]
    pub camera_edit_on_canvas: bool,
    /// When true (default), gizmo/numeric edits in Camera Edit Mode create/update keyframes.
    #[serde(default = "default_true")]
    pub camera_auto_key: bool,
    /// Optional document-space pivot anchor for 2D Camera zoom/rotate (`None` = camera center).
    #[serde(default, skip)]
    pub camera_pivot_doc: Option<[f64; 2]>,
    /// Active drag snapshot on 2D Camera canvas gizmo (recomputed purely from drag start).
    #[serde(default, skip)]
    pub(crate) camera_drag: Option<crate::canvas::camera_overlay::CameraDragSnapshot>,
    /// Unkeyed live preview pose when `camera_auto_key` is false `(camera_id, frame, pose)`.
    #[serde(default, skip)]
    pub camera_free_preview: Option<(u64, usize, photocraft_doc::CameraPose)>,
    /// Unkeyed live 2.5D depth preview `(camera_id, frame, depth_pose)`.
    #[serde(default, skip)]
    pub camera_depth_free_preview: Option<(u64, usize, photocraft_doc::CameraDepthPose)>,
    /// Live transient Multiplane Studio drag preview (settings and/or layer Z override).
    #[serde(default, skip)]
    pub(crate) multiplane_live_preview: Option<crate::canvas::camera_overlay::MultiplaneLivePreview>,
    /// Live transient Camera Post-FX slider drag preview (without Undo spam).
    #[serde(default, skip)]
    pub(crate) post_fx_live_preview: Option<crate::canvas::camera_overlay::CameraPostFxLivePreview>,
    /// Live transient Camera 2.5D Particles slider drag preview (without Undo spam).
    #[serde(default, skip)]
    pub(crate) particles_live_preview: Option<crate::canvas::camera_overlay::CameraParticlesLivePreview>,
    /// Live transient keyframed Camera FX channel drag/resting preview (without Undo spam).
    #[serde(default, skip)]
    pub(crate) camera_fx_live_preview: Option<crate::canvas::camera_overlay::CameraFxLivePreview>,
    /// Live transient Anim FX Studio slider drag preview (without Undo spam).
    #[serde(default, skip)]
    pub(crate) anim_fx_live_preview: Option<crate::panels::anim_fx_studio::AnimFxLivePreview>,
    /// Active on-canvas Anim FX Motion Pin Mask brush stroke.
    #[serde(default, skip)]
    pub(crate) anim_fx_pin_stroke: Option<crate::canvas::anim_fx_overlay::AnimFxPinStroke>,
    /// Active on-canvas Anim FX gizmo drag (Light Rays origin or Water horizon).
    #[serde(default, skip)]
    pub(crate) anim_fx_gizmo_drag: Option<crate::canvas::anim_fx_overlay::AnimFxGizmoDrag>,
    /// Deferred request to open Anim FX Studio panel outside DockArea rendering.
    #[serde(default, skip)]
    pub(crate) pending_open_anim_fx: bool,
    /// Live transient Layer Motion slider drag / unkeyed pose preview (without Undo spam).
    #[serde(default, skip)]
    pub(crate) layer_motion_live_preview: Option<crate::panels::layer_motion_panel::LayerMotionLivePreview>,
    /// Active on-canvas Layer Motion transform / pivot gizmo drag.
    #[serde(default, skip)]
    pub(crate) layer_motion_gizmo_drag: Option<crate::canvas::layer_motion_overlay::LayerMotionGizmoDrag>,
    /// Active on-canvas Layer Motion spatial path handle / keyframe / whole-path drag.
    #[serde(default, skip)]
    pub(crate) motion_path_drag: Option<crate::canvas::layer_motion_overlay::MotionPathDrag>,
    /// Screen rect of the top-center `LAYER MOTION` banner + dirty strip (blocks canvas drags on its buttons).
    #[serde(default, skip)]
    pub layer_motion_banner_rect: Option<egui::Rect>,
    /// Live transient Animated Puppet Warp drag / unkeyed pose preview (without Undo spam).
    #[serde(default, skip)]
    pub(crate) puppet_live_preview: Option<crate::panels::layer_motion_panel::PuppetLivePreview>,
    /// Active on-canvas Puppet Warp pin move / rotate drag.
    #[serde(default, skip)]
    pub(crate) puppet_pin_drag: Option<crate::canvas::puppet_overlay::PuppetPinDrag>,
    /// Screen rect of the top-center `PUPPET WARP` banner + dirty strip (blocks canvas drags on its buttons).
    #[serde(default, skip)]
    pub puppet_banner_rect: Option<egui::Rect>,
    /// Deferred request to open Layer Motion panel outside DockArea rendering.
    #[serde(default, skip)]
    pub(crate) pending_open_layer_motion: bool,
    /// Deferred request to open Camera & Graph Studio focused on a layer channel curve.
    #[serde(default, skip)]
    pub(crate) pending_focus_layer_graph: Option<(LayerId, Option<photocraft_doc::motion::AnimChannelId>)>,
    /// Layer IDs whose 20px Motion Keys sub-row is expanded in Multi-Track Stack View.
    #[serde(default)]
    pub expanded_motion_layers: BTreeSet<u64>,
    /// Collapse the Single-Row Motion Keys strip to its compact toggle bar.
    #[serde(default)]
    pub single_row_motion_collapsed: bool,
    /// Selected Layer Motion keyframe indices for one layer `(layer_id, frames)`.
    #[serde(default, skip)]
    pub motion_key_selection: Option<(LayerId, BTreeSet<u32>)>,
    /// Anchor keyframe `(layer_id, frame)` for Shift+Click motion key range selection.
    #[serde(default, skip)]
    pub motion_key_anchor: Option<(LayerId, u32)>,
    /// Active horizontal drag-to-retime state on a Layer Motion sub-row.
    #[serde(default, skip)]
    pub(crate) motion_key_drag: Option<crate::panels::timeline_motion_row::MotionKeyDragState>,
    /// Independent workspace pan/zoom inside `Look Through Camera` (never mutates camera keys).
    #[serde(default, skip)]
    pub(crate) camera_view_nav: crate::canvas::camera_overlay::CameraViewWorkspaceNav,
    /// One-shot request to fit workspace view to the active camera aperture.
    #[serde(default, skip)]
    pub camera_fit_requested: bool,
    /// Multi-slot LRU TextureHandle pool for live `render_camera_frame` previews.
    #[serde(default, skip)]
    pub(crate) camera_preview_cache: crate::canvas::camera_overlay::CameraPreviewCachePool,
    /// Screen rect of the top-center `CAMERA EDIT MODE` banner (blocks canvas drags on its buttons).
    #[serde(default, skip)]
    pub camera_banner_rect: Option<egui::Rect>,
    /// Anchor keyframe for `Shift+Click` camera multi-select.
    #[serde(default, skip)]
    pub camera_key_anchor: Option<usize>,
    /// Active horizontal keyframe drag on the camera track row.
    #[serde(default, skip)]
    pub(crate) camera_key_drag: Option<crate::panels::timeline_camera::CameraKeyDragState>,
    /// Interactive Graph Editor state in `Camera/Graph` tab.
    #[serde(default, skip)]
    pub(crate) camera_graph: crate::panels::timeline_camera_graph::CameraGraphState,
    #[serde(default, skip)]
    pub camera_studio_pitch: f32,
    #[serde(default, skip)]
    pub camera_studio_scroll_x: f32,
    #[serde(default, skip)]
    pub last_camera_studio_rect: Option<Rect>,
    #[serde(default, skip)]
    pub last_camera_studio_frame: u64,
    #[serde(default, skip)]
    pub last_audio_studio_rect: Option<Rect>,
    #[serde(default, skip)]
    pub last_audio_studio_frame: u64,
    /// Inline camera rename buffer `(camera_id, text)`.
    #[serde(default, skip)]
    pub camera_rename_buf: Option<(u64, String)>,
    /// Last Time Stretch factor used in the camera keyframe context menu.
    #[serde(default = "default_stretch_factor")]
    pub camera_stretch_factor: f32,
    /// Copied 2D camera pose for Copy/Paste Pose buttons.
    #[serde(skip)]
    pub camera_pose_clipboard: Option<photocraft_doc::CameraPose>,
    /// Show previous and next keyframe camera outlines on canvas.
    #[serde(default)]
    pub camera_ghost_frames: bool,
    /// Interactive Drag-to-Frame box tool on canvas.
    #[serde(skip)]
    pub camera_drag_to_frame: bool,
    /// Active Drag-to-Frame box corners in document space `(start_doc, cur_doc)`.
    #[serde(skip)]
    pub camera_frame_box_drag: Option<([f64; 2], [f64; 2])>,
    /// Live lightweight GPU-only camera preset preview (Hover / Select in Camera Presets panel).
    #[serde(skip)]
    pub camera_preset_preview: Option<crate::panels::timeline_camera_presets::CameraPresetPreview>,
    /// Camera Presets panel UI options, filters, and custom presets.
    #[serde(default)]
    pub camera_presets_ui: crate::panels::timeline_camera_presets::CameraPresetsUiState,
    /// Dockable/floating Camera Monitor panel UI state.
    #[serde(default)]
    pub camera_monitor_ui: crate::panels::camera_monitor::CameraMonitorUiState,
    /// Dockable/floating 2.5D Multiplane Studio panel UI state.
    #[serde(default)]
    pub multiplane_ui: crate::panels::multiplane_studio::MultiplaneUiState,
    /// Dockable/floating Anim FX Studio panel UI state.
    #[serde(default)]
    pub anim_fx_ui: crate::panels::anim_fx_studio::AnimFxUiState,
    /// Dockable/floating Layer Motion panel UI state.
    #[serde(default)]
    pub layer_motion_ui: crate::panels::layer_motion_panel::LayerMotionUiState,
    /// Floating GPU Picture-in-Picture Camera Monitor over a corner of the canvas.
    #[serde(default)]
    pub camera_pip_monitor: bool,
    /// Width of the floating PiP Camera Monitor (`150.0..=520.0`).
    #[serde(default = "default_pip_width")]
    pub camera_pip_width: f32,
    /// Offset `[dx, dy]` of the PiP Camera Monitor relative to the bottom-right corner of the canvas.
    #[serde(default)]
    pub camera_pip_offset: [f32; 2],
    /// Last drawn screen rect of the PiP Camera Monitor (blocks canvas strokes and brush cursor).
    #[serde(skip)]
    pub camera_pip_rect: Option<Rect>,
    /// Active drag state for moving or resizing the PiP Camera Monitor.
    #[serde(skip)]
    pub(crate) camera_pip_drag: Option<crate::canvas::camera_overlay::CameraPipDrag>,
    /// Stage 3A Animator Coloring Suite UI state (mode, gap closing, area scaling, swatches).
    #[serde(default)]
    pub anim_color: crate::panels::timeline_anim_tools::AnimColorUiState,
    /// Stage 3A View Inspector, Spacing Arc, Arc Pins, and Hold-to-Flip state.
    #[serde(default)]
    pub guides: crate::panels::timeline_anim_tools::AnimGuidesUiState,
    /// Stage 3B AI Motion Blueprint, Pose Bank, Lip-Sync & Impact Frame UI state.
    #[serde(default)]
    pub anim_3b: crate::panels::timeline_anim_3b::Anim3bUiState,
    /// Same-frame guard so toggling Dock -> Float never renders both docked and floating panels in one frame.
    #[serde(default, skip)]
    pub drawn_docked_this_frame: bool,
    /// True when the user last interacted inside the Timeline panel (for contextual Space / Copy / Delete).
    #[serde(default, skip)]
    pub focused: bool,
    /// Multi-selected layer rows in the Stack View left header column (`Ctrl+Click` / `Shift+Click`).
    #[serde(default, skip)]
    pub stack_selected_layers: BTreeSet<LayerId>,
    /// Anchor layer row for Shift+Click range selection in Stack View.
    #[serde(default, skip)]
    pub stack_layer_anchor: Option<LayerId>,
    /// Active double-click inline layer rename `(layer_id, edit_buffer)` in Stack View.
    #[serde(default, skip)]
    pub stack_rename: Option<(LayerId, String)>,
    /// Active vertical drag & drop layer reorder in Stack View.
    #[serde(default, skip)]
    pub(crate) stack_layer_drag: Option<StackLayerDrag>,
    /// Production Playblast export dialog state.
    #[serde(default)]
    pub playblast_dialog: crate::panels::timeline_playblast::PlayblastDialogState,
    /// Fallback PNG Sequence + WAV notice when `ffmpeg` is unavailable.
    #[serde(default, skip)]
    pub playblast_fallback: Option<crate::panels::timeline_playblast::PlayblastFallbackNotice>,
    /// Compact Live Loop configuration modal state (opened from context menu or stack layer icon).
    #[serde(default, skip)]
    pub(crate) live_loop_editor: Option<LiveLoopEditorState>,
    /// Confirmation modal visibility before deleting the document timeline.
    #[serde(default, skip)]
    pub delete_confirm_open: bool,
    /// Whether the user has already confirmed using a Step / Hold value > 100 in this session.
    #[serde(default, skip)]
    pub high_step_hold_confirmed: bool,
    /// Pending Step / Hold (> 100) command awaiting one-time per-session confirmation.
    #[serde(default, skip)]
    pub(crate) pending_high_step_confirm: Option<PendingHighStepConfirm>,
    /// Playback caching policy (`Off`, `Manual`, `Auto` default, `On`).
    #[serde(default)]
    pub cache_mode: PlaybackCacheMode,
    /// Visibility of the green/teal ruler playback cache bar (`Hidden` default).
    #[serde(default)]
    pub cache_bar_visibility: CacheBarVisibility,
    /// Frame range used by idle auto-caching (`NearPlayhead` default or `WorkArea`).
    #[serde(default)]
    pub cache_auto_range: PlaybackCacheAutoRange,
    /// Maximum L1 RAM budget in MiB for `PlaybackCache` (`512..=4096`, default `1024`).
    #[serde(default = "default_cache_ram_limit_mb")]
    pub cache_ram_limit_mb: u32,
    /// Optional user override for L2 temp disk spill (`None` = auto per scene type).
    #[serde(default)]
    pub cache_disk_spill: Option<bool>,
    /// Opt-in persistent per-project disk cache across restarts (default `false`).
    #[serde(default)]
    pub cache_keep_on_disk: bool,
    /// User-requested persistent disk cache ceiling in GiB (`1..=100`, default `8`).
    #[serde(default = "default_cache_disk_limit_gb")]
    pub cache_disk_limit_gb: u32,
    /// Optional custom root folder for persistent per-project caches.
    #[serde(default)]
    pub cache_custom_dir: Option<String>,
    /// Linked external cache folders keyed by normalized document path.
    #[serde(default)]
    pub cache_imported_folders: BTreeMap<String, String>,
    /// Editable single-line text buffer for typed disk cache limit in GiB.
    #[serde(default, skip)]
    pub cache_disk_input_buf: String,
    /// Expiry timestamp (`ctx.input.time`) for the two-click Purge All confirmation state.
    #[serde(default, skip)]
    pub cache_purge_confirm_until: f64,
    /// Most recent display scale factor observed from `egui::Context::pixels_per_point()`.
    #[serde(default, skip)]
    pub last_pixels_per_point: f32,
    /// Multi-shot `.pcseq` Shot Sequencer window state.
    #[serde(default, skip)]
    pub shot_sequencer: crate::panels::shot_sequencer::ShotSequencerUiState,
}

impl Default for TimelineUi {
    fn default() -> Self {
        Self {
            open: false,
            playing: false,
            last_time: 0.0,
            scene: SceneSettings::default(),
            hide_sources: false,
            anim_shape_mode: None,
            anim_vector_mode: None,
            anim_gradient_fill_layer: false,
            docked_bottom: false,
            docked_height: DEFAULT_DOCKED_HEIGHT,
            float_size: DEFAULT_FLOAT_SIZE,
            cell_pitch: DEFAULT_CELL_PITCH,
            import_use_step: false,
            import_auto_hold_duplicates: false,
            import_half_scale: false,
            import_linked: true,
            last_rect: None,
            last_header_rect: None,
            last_strip_rect: None,
            last_strip_content_x0: None,
            hovered_frame: None,
            hover_drop_cache: None,
            hover_files_count: 0,
            last_drag_hover_pos: None,
            last_drag_hover_ms: 0.0,
            last_audio_studio_layer: None,
            light_table_btn_rect: None,
            light_table_opened_pass: 0,
            light_table_opened_frame: 0,
            camera_popup: Default::default(),
            cel_kind_popup: Default::default(),
            capture_popup: Default::default(),
            last_prefetch_key: None,
            last_linked_prefetch_key: None,
            linked_notifier_registered: false,
            last_scrolled_frame: None,
            frame_input: String::new(),
            step_input: String::new(),
            selected_frames: BTreeSet::new(),
            selection_anchor: None,
            selection: TimelineSelection::None,
            selection_cell_anchor: None,
            drag_base_selection: None,
            float_pos: None,
            float_resize: None,
            last_win_layer: None,
            strip_drag: None,
            context_frame: None,
            onion: OnionSkinSettings::default(),
            eq_last_col: None,
            view_mode: TimelineViewMode::SingleRow,
            filter_tab: TimelineFilterTab::All,
            stack_names_collapsed: false,
            stack_include_static: false,
            link_tracks: false,
            popover_frame: None,
            stack_scroll: egui::Vec2::ZERO,
            sync_zoom_scroll: true,
            timeline_scroll_x: 0.0,
            audio_waveform_in_frames: true,
            audio_slip_open: false,
            audio_scrub_enabled: true,
            audio_scrub_exact_frame: false,
            audio_scrub_mute_backward: true,
            audio_scrub_volume: 1.0,
            audio_scrub_window_ms: crate::panels::timeline_audio::DEFAULT_SCRUB_WINDOW_MS,
            playback_speed: 1.0,
            marker_editor: None,
            audio_waveform_gain: 1.0,
            audio_quick_duck_ramp_sec: crate::panels::timeline_audio::DEFAULT_QUICK_DUCK_RAMP_SEC,
            audio_clip_drag: None,
            selected_audio_vol_point: None,
            audio_rename: None,
            audio_track_rects: Vec::new(),
            audio_track_rects_frame: 0,
            audio_studio_track_rects: Vec::new(),
            audio_studio_track_rects_frame: 0,
            audio_studio_lane_rect: None,
            audio_studio_content_x0: None,
            audio_studio_pitch: 24.0,
            audio_studio_scroll: egui::Vec2::ZERO,
            audio_studio_row_scale: 1.0,
            audio_studio_follow: true,
            audio_studio_collapsed_tracks: BTreeSet::new(),
            pending_audio_drop: None,
            play_anchor_time: 0.0,
            play_anchor_frame: 0,
            play_last_steps: 0,
            linked_wait_since: None,
            last_scrub_audio_frame: None,
            was_playing: false,
            collapsed_groups: BTreeSet::new(),
            camera_view_active: false,
            camera_overlay_visible: true,
            camera_edit_on_canvas: false,
            camera_auto_key: true,
            camera_pivot_doc: None,
            camera_drag: None,
            camera_free_preview: None,
            camera_depth_free_preview: None,
            multiplane_live_preview: None,
            post_fx_live_preview: None,
            particles_live_preview: None,
            camera_fx_live_preview: None,
            anim_fx_live_preview: None,
            anim_fx_pin_stroke: None,
            anim_fx_gizmo_drag: None,
            pending_open_anim_fx: false,
            layer_motion_live_preview: None,
            layer_motion_gizmo_drag: None,
            motion_path_drag: None,
            layer_motion_banner_rect: None,
            puppet_live_preview: None,
            puppet_pin_drag: None,
            puppet_banner_rect: None,
            pending_open_layer_motion: false,
            pending_focus_layer_graph: None,
            expanded_motion_layers: BTreeSet::new(),
            single_row_motion_collapsed: false,
            motion_key_selection: None,
            motion_key_anchor: None,
            motion_key_drag: None,
            camera_view_nav: crate::canvas::camera_overlay::CameraViewWorkspaceNav::default(),
            camera_fit_requested: false,
            camera_preview_cache: crate::canvas::camera_overlay::CameraPreviewCachePool::default(),
            camera_banner_rect: None,
            camera_key_anchor: None,
            camera_key_drag: None,
            camera_graph: crate::panels::timeline_camera_graph::CameraGraphState::default(),
            camera_studio_pitch: 24.0,
            camera_studio_scroll_x: 0.0,
            last_camera_studio_rect: None,
            last_camera_studio_frame: 0,
            last_audio_studio_rect: None,
            last_audio_studio_frame: 0,
            camera_rename_buf: None,
            camera_stretch_factor: default_stretch_factor(),
            camera_pose_clipboard: None,
            camera_ghost_frames: false,
            camera_drag_to_frame: false,
            camera_frame_box_drag: None,
            camera_preset_preview: None,
            camera_presets_ui: crate::panels::timeline_camera_presets::CameraPresetsUiState::default(),
            camera_monitor_ui: crate::panels::camera_monitor::CameraMonitorUiState::default(),
            multiplane_ui: crate::panels::multiplane_studio::MultiplaneUiState::default(),
            anim_fx_ui: crate::panels::anim_fx_studio::AnimFxUiState::default(),
            layer_motion_ui: crate::panels::layer_motion_panel::LayerMotionUiState::default(),
            camera_pip_monitor: false,
            camera_pip_width: default_pip_width(),
            camera_pip_offset: [0.0, 0.0],
            camera_pip_rect: None,
            camera_pip_drag: None,
            anim_color: crate::panels::timeline_anim_tools::AnimColorUiState::default(),
            guides: crate::panels::timeline_anim_tools::AnimGuidesUiState::default(),
            anim_3b: crate::panels::timeline_anim_3b::Anim3bUiState::default(),
            drawn_docked_this_frame: false,
            focused: false,
            stack_selected_layers: BTreeSet::new(),
            stack_layer_anchor: None,
            stack_rename: None,
            stack_layer_drag: None,
            playblast_dialog: crate::panels::timeline_playblast::PlayblastDialogState::default(),
            playblast_fallback: None,
            live_loop_editor: None,
            delete_confirm_open: false,
            high_step_hold_confirmed: false,
            pending_high_step_confirm: None,
            cache_mode: PlaybackCacheMode::Auto,
            cache_bar_visibility: CacheBarVisibility::Hidden,
            cache_auto_range: PlaybackCacheAutoRange::NearPlayhead,
            cache_ram_limit_mb: DEFAULT_CACHE_RAM_LIMIT_MB,
            cache_disk_spill: None,
            cache_keep_on_disk: false,
            cache_disk_limit_gb: default_cache_disk_limit_gb(),
            cache_custom_dir: None,
            cache_imported_folders: BTreeMap::new(),
            cache_disk_input_buf: default_cache_disk_limit_gb().to_string(),
            cache_purge_confirm_until: 0.0,
            last_pixels_per_point: 1.0,
            shot_sequencer: crate::panels::shot_sequencer::ShotSequencerUiState::default(),
        }
    }
}

impl TimelineUi {
    /// Clamped L1 RAM budget in bytes (`512 MiB..=4096 MiB`).
    pub fn cache_ram_limit_bytes(&self) -> usize {
        let mb = self.cache_ram_limit_mb.clamp(MIN_CACHE_RAM_LIMIT_MB, MAX_CACHE_RAM_LIMIT_MB);
        (mb as usize).saturating_mul(1024 * 1024)
    }

    /// Broadcasts a normalized zoom pitch (`MIN_TIMELINE_PITCH..=MAX_TIMELINE_PITCH`) and horizontal
    /// scroll offset across Timeline, Audio Studio, and Camera & Graph.
    pub(crate) fn broadcast_zoom_scroll(&mut self, pitch: f32, scroll_x: f32) {
        let p = crate::panels::timeline_ruler::clamp_pitch_range(
            pitch,
            crate::panels::timeline_ruler::MIN_TIMELINE_PITCH,
            crate::panels::timeline_ruler::MAX_TIMELINE_PITCH,
            DEFAULT_CELL_PITCH,
        );
        let sx = if scroll_x.is_finite() { scroll_x.max(0.0) } else { 0.0 };
        self.cell_pitch = p;
        self.audio_studio_pitch = p;
        self.camera_studio_pitch = p;
        self.timeline_scroll_x = sx;
        self.stack_scroll.x = sx;
        self.audio_studio_scroll.x = sx;
        self.camera_studio_scroll_x = sx;
    }

    fn sanitize_motion_row_state(&mut self, doc: &Document) {
        self.expanded_motion_layers.retain(|&id| doc.layer(LayerId(id)).is_some());
        if self.motion_key_drag.as_ref().is_some_and(|d| {
            doc.layer(d.layer_id)
                .and_then(|l| l.anim_motion.as_deref())
                .is_none_or(|m| !m.has_any_keys())
        }) {
            self.motion_key_drag = None;
        }
        if let Some((lid, ref mut frames)) = self.motion_key_selection {
            let existing: BTreeSet<u32> = doc
                .layer(lid)
                .and_then(|l| l.anim_motion.as_deref())
                .map(|m| m.all_key_frames().into_iter().collect())
                .unwrap_or_default();
            frames.retain(|f| existing.contains(f));
            if frames.is_empty() {
                self.motion_key_selection = None;
            }
        }
        if let Some((lid, af)) = self.motion_key_anchor {
            let valid = doc
                .layer(lid)
                .and_then(|l| l.anim_motion.as_deref())
                .is_some_and(|m| m.all_key_frames().binary_search(&af).is_ok());
            if !valid {
                self.motion_key_anchor = None;
            }
        }
    }

    /// Sanitizes `selection` against the current document (Undo, layer delete/reorder, duration shrink)
    /// and keeps the legacy active-layer `selected_frames` / `selection_anchor` mirror in sync.
    pub fn sanitize_and_sync_selection(&mut self, doc: Option<&Document>, active_layer: Option<LayerId>) {
        let Some(doc) = doc else {
            self.selection.clear();
            self.selection_cell_anchor = None;
            self.drag_base_selection = None;
            self.selected_frames.clear();
            self.selection_anchor = None;
            self.post_fx_live_preview = None;
            self.particles_live_preview = None;
            self.camera_fx_live_preview = None;
            self.layer_motion_live_preview = None;
            self.layer_motion_gizmo_drag = None;
            self.motion_path_drag = None;
            self.layer_motion_banner_rect = None;
            self.puppet_live_preview = None;
            self.puppet_pin_drag = None;
            self.puppet_banner_rect = None;
            self.layer_motion_ui.rest_pose = false;
            self.layer_motion_ui.edit_on_canvas = false;
            self.layer_motion_ui.puppet_edit_on_canvas = false;
            self.layer_motion_ui.selected_puppet_pin = None;
            self.layer_motion_ui.selected_path_key_frame = None;
            self.expanded_motion_layers.clear();
            self.motion_key_selection = None;
            self.motion_key_anchor = None;
            self.motion_key_drag = None;
            self.selected_audio_vol_point = None;
            crate::panels::timeline_layer_graph::sanitize_layer_graph_state(None, false, &mut self.camera_graph);
            return;
        };
        self.selection.sanitize(doc);
        if let Some((tid, cid, pt_idx)) = self.selected_audio_vol_point {
            let valid = doc
                .audio
                .as_ref()
                .and_then(|a| a.track_by_id(tid))
                .and_then(|tr| tr.clips.iter().find(|c| c.id == cid))
                .is_some_and(|c| pt_idx < c.volume_points.len());
            if !valid {
                self.selected_audio_vol_point = None;
            }
        }
        let len = doc.timeline.as_ref().map_or(0, |t| t.duration);
        if let Some(anchor) = self.selection_cell_anchor {
            let valid_layer = doc.layer(anchor.layer).is_some_and(|l| {
                l.video.as_ref().map_or(anchor.frame < len, |v| anchor.frame < v.len().min(len))
            });
            if len == 0 || !valid_layer {
                self.selection_cell_anchor = None;
            }
        }
        self.selected_frames = self.selection.active_layer_frames(active_layer);
        self.selection_anchor = self.selection_cell_anchor.map(|a| a.frame);
        self.stack_selected_layers.retain(|lid| doc.layer(*lid).is_some());
        if let Some(anchor) = self.stack_layer_anchor
            && doc.layer(anchor).is_none()
        {
            self.stack_layer_anchor = None;
        }
        if self.anim_fx_live_preview.as_ref().is_some_and(|p| p.doc_id != doc.id.0) {
            self.anim_fx_live_preview = None;
        }
        if self.post_fx_live_preview.as_ref().is_some_and(|p| {
            let cid = photocraft_doc::CameraId(p.camera_id);
            let in_rig = doc.cameras.as_ref().is_some_and(|r| r.camera(cid).is_some());
            let in_legacy = doc.timeline.as_ref().and_then(|t| t.camera.as_ref()).is_some_and(|c| c.id == cid);
            !in_rig && !in_legacy
        }) {
            self.post_fx_live_preview = None;
        }
        if self.particles_live_preview.as_ref().is_some_and(|p| {
            let cid = photocraft_doc::CameraId(p.camera_id);
            let in_rig = doc.cameras.as_ref().is_some_and(|r| r.camera(cid).is_some());
            let in_legacy = doc.timeline.as_ref().and_then(|t| t.camera.as_ref()).is_some_and(|c| c.id == cid);
            !in_rig && !in_legacy
        }) {
            self.particles_live_preview = None;
        }
        let cur_frame = doc.timeline.as_ref().map_or(0, |t| t.current);
        if self.camera_fx_live_preview.as_ref().is_some_and(|p| {
            let cid = photocraft_doc::CameraId(p.camera_id);
            let in_rig = doc.cameras.as_ref().is_some_and(|r| r.camera(cid).is_some());
            let in_legacy = doc.timeline.as_ref().and_then(|t| t.camera.as_ref()).is_some_and(|c| c.id == cid);
            (!in_rig && !in_legacy) || cur_frame != p.frame
        }) {
            self.camera_fx_live_preview = None;
        }
        if self.layer_motion_live_preview.as_ref().is_some_and(|p| {
            p.doc_id != doc.id.0 || doc.layer(LayerId(p.layer_id)).is_none() || cur_frame != p.frame
        }) {
            self.layer_motion_live_preview = None;
        }
        if self.layer_motion_gizmo_drag.as_ref().is_some_and(|d| {
            d.doc_id != doc.id.0
                || active_layer.is_none_or(|id| id.0 != d.layer_id)
                || doc.layer(LayerId(d.layer_id)).is_none()
                || cur_frame != d.frame
        }) {
            self.layer_motion_gizmo_drag = None;
        }
        if self.motion_path_drag.as_ref().is_some_and(|d| {
            !self.layer_motion_ui.show_motion_path
                || d.doc_id != doc.id.0
                || active_layer.is_none_or(|id| id.0 != d.layer_id)
                || doc.layer(LayerId(d.layer_id)).is_none()
                || cur_frame != d.frame
        }) {
            self.motion_path_drag = None;
        }
        if active_layer.and_then(|id| doc.layer(id)).is_none() {
            self.layer_motion_ui.rest_pose = false;
            self.layer_motion_ui.edit_on_canvas = false;
            self.layer_motion_gizmo_drag = None;
            self.motion_path_drag = None;
            self.layer_motion_ui.selected_path_key_frame = None;
            self.layer_motion_banner_rect = None;
        }
        self.sanitize_puppet_state(doc, active_layer, cur_frame);
        if self.anim_fx_pin_stroke.as_ref().is_some_and(|s| s.doc_id != doc.id.0) {
            self.anim_fx_pin_stroke = None;
            self.anim_fx_ui.pin_brush_active = false;
        }
        if let Some(drag) = self.anim_fx_gizmo_drag {
            let drag_doc = match drag {
                crate::canvas::anim_fx_overlay::AnimFxGizmoDrag::LightRaysOrigin { doc_id, .. }
                | crate::canvas::anim_fx_overlay::AnimFxGizmoDrag::WaterHorizon { doc_id, .. }
                | crate::canvas::anim_fx_overlay::AnimFxGizmoDrag::CelLightAngle { doc_id, .. } => doc_id,
            };
            if drag_doc != doc.id.0 {
                self.anim_fx_gizmo_drag = None;
            }
        }
        self.sanitize_motion_row_state(doc);
    }

    fn sanitize_puppet_state(&mut self, doc: &Document, active_layer: Option<LayerId>, cur_frame: usize) {
        if self.puppet_live_preview.as_ref().is_some_and(|p| {
            p.doc_id != doc.id.0 || doc.layer(LayerId(p.layer_id)).is_none() || cur_frame != p.frame
        }) {
            self.puppet_live_preview = None;
        }
        if self.puppet_pin_drag.as_ref().is_some_and(|d| {
            d.doc_id != doc.id.0
                || active_layer.is_none_or(|id| id.0 != d.layer_id)
                || doc.layer(LayerId(d.layer_id)).is_none()
                || cur_frame != d.frame
        }) {
            self.puppet_pin_drag = None;
        }
        let puppet_layer_ok = active_layer.is_some_and(|id| {
            let locks = doc.effective_locks(id);
            !locks.all && !locks.pixels && doc.layer(id).is_some_and(|l| l.surface().is_some())
        });
        if !puppet_layer_ok {
            self.layer_motion_ui.puppet_edit_on_canvas = false;
            self.puppet_pin_drag = None;
            self.puppet_banner_rect = None;
        }
        if let Some(sel_pin) = self.layer_motion_ui.selected_puppet_pin {
            let valid_pin = active_layer
                .and_then(|id| doc.layer(id))
                .and_then(|l| l.anim_puppet.as_deref())
                .is_some_and(|rig| rig.pin(photocraft_doc::puppet::PuppetPinId(sel_pin)).is_some());
            if !valid_pin {
                self.layer_motion_ui.selected_puppet_pin = None;
            }
        }
    }

    /// Returns sanitized active-layer selected frames for canvas Move tool / transforms.
    pub(crate) fn active_selected_frames(&self, doc: &Document, active_layer: Option<LayerId>) -> BTreeSet<usize> {
        let mut sel = self.selection.clone();
        sel.sanitize(doc);
        let mut frames = sel.active_layer_frames(active_layer);
        if frames.is_empty() && !self.selected_frames.is_empty() {
            let len = doc.timeline.as_ref().map_or(0, |t| t.duration);
            let max_f = active_layer
                .and_then(|id| doc.layer(id))
                .and_then(|l| l.video.as_ref())
                .map_or(len, |v| v.len().min(len));
            frames = self.selected_frames.iter().copied().filter(|&f| f < max_f).collect();
        }
        frames
    }

    /// Resolves the target 0-based frame index for a sequence drop at `at` (fallback: hovered frame,
    /// then current Playhead).
    pub fn drop_target_frame(&self, doc: &Document, at: Option<egui::Pos2>) -> usize {
        let max_f = photocraft_doc::video::MAX_FRAMES.saturating_sub(1);
        let in_audio_panel = at.is_some_and(|pos| self.last_audio_studio_rect.is_some_and(|r| r.contains(pos)));
        if let (Some(pos), Some(lane_r), Some(x0)) = (at, self.audio_studio_lane_rect, self.audio_studio_content_x0)
            && (lane_r.contains(pos) || (in_audio_panel && (lane_r.left()..=lane_r.right()).contains(&pos.x)))
        {
            let p = crate::panels::timeline_ruler::clamp_pitch_range(
                self.audio_studio_pitch,
                crate::panels::timeline_ruler::MIN_TIMELINE_PITCH,
                crate::panels::timeline_ruler::MAX_TIMELINE_PITCH,
                24.0,
            );
            return (((pos.x - x0) / p).floor().max(0.0) as usize).min(max_f);
        }
        if !in_audio_panel
            && let (Some(pos), Some(strip_r), Some(x0)) = (at, self.last_strip_rect, self.last_strip_content_x0)
            && (strip_r.contains(pos)
                || (self.last_rect.is_some_and(|r| r.contains(pos)) && (strip_r.left()..=strip_r.right()).contains(&pos.x)))
        {
            let p = clamp_pitch(self.cell_pitch);
            return (((pos.x - x0) / p).floor().max(0.0) as usize).min(max_f);
        }
        if let Some(hf) = self.hovered_frame {
            return hf.min(max_f);
        }
        doc.timeline.as_ref().map_or(0, |t| t.current).min(max_f)
    }

    /// Returns the audio track ID under screen coordinate `pos`, if any visible audio lane contains it.
    pub fn audio_track_at(&self, pos: egui::Pos2) -> Option<AudioTrackId> {
        self.audio_studio_track_rects
            .iter()
            .chain(self.audio_track_rects.iter())
            .find(|(_, r)| r.contains(pos))
            .map(|(id, _)| *id)
    }

    pub(crate) fn fresh_audio_studio_rect(&self, cur_frame: u64) -> Option<Rect> {
        self.last_audio_studio_rect
            .filter(|_| self.last_audio_studio_frame.saturating_add(1) >= cur_frame)
    }

    pub(crate) fn fresh_camera_studio_rect(&self, cur_frame: u64) -> Option<Rect> {
        self.last_camera_studio_rect
            .filter(|_| self.last_camera_studio_frame.saturating_add(1) >= cur_frame)
    }
}

/// True for non-video, non-Pre-Comp, non-group layers that carry Motion keys, Puppet keys, or Anim FX.
pub(crate) fn layer_is_keyframed_non_video(l: &photocraft_doc::Layer) -> bool {
    l.video.is_none()
        && !l.is_group()
        && !matches!(&l.content, photocraft_doc::LayerContent::Smart(sm) if sm.precomp.is_some())
        && (l.anim_motion.as_deref().is_some_and(photocraft_doc::LayerMotion::has_any_keys)
            || l.anim_puppet.as_deref().is_some_and(photocraft_doc::LayerPuppet::has_any_keys)
            || l.anim_fx.is_some())
}

/// Returns `Some(Value::Array([{"layer": id, "frames": [...]}, ...]))` when the timeline
/// Drawing selection covers 2+ cells or 2+ animation/keyframed layers.
pub(crate) fn multi_frame_targets_json(app: &PhotocraftApp) -> Option<Value> {
    let st = app.session.active()?;
    let TimelineSelection::Drawing(map) = &app.ui.timeline.selection else {
        return None;
    };
    let mut layers: Vec<Value> = Vec::new();
    let mut total_cells = 0usize;
    for (lid, frames) in map {
        if frames.is_empty()
            || st
                .doc
                .layer(*lid)
                .is_none_or(|l| l.video.is_none() && !layer_is_keyframed_non_video(l))
        {
            continue;
        }
        total_cells += frames.len();
        let fs: Vec<usize> = frames.iter().copied().collect();
        layers.push(json!({ "layer": lid.0, "frames": fs }));
    }
    (total_cells > 1 || layers.len() > 1).then_some(Value::Array(layers))
}

/// Returns all animation/keyframed `LayerId`s included in a multi-cell/multi-layer `TimelineSelection::Drawing`.
pub(crate) fn selected_drawing_video_layers(app: &PhotocraftApp) -> Vec<LayerId> {
    let Some(st) = app.session.active() else { return Vec::new() };
    let TimelineSelection::Drawing(map) = &app.ui.timeline.selection else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut total_cells = 0usize;
    for (lid, frames) in map {
        if frames.is_empty()
            || st
                .doc
                .layer(*lid)
                .is_none_or(|l| l.video.is_none() && !layer_is_keyframed_non_video(l))
        {
            continue;
        }
        total_cells += frames.len();
        out.push(*lid);
    }
    if total_cells > 1 || out.len() > 1 { out } else { Vec::new() }
}

fn default_pending_frames() -> usize {
    12
}

fn default_pending_fps() -> f32 {
    12.0
}

fn valid_ui_fps(fps: f32) -> f32 {
    if fps.is_finite() && (1.0..=1000.0).contains(&fps) { fps } else { 12.0 }
}

fn format_fps(fps: f32) -> String {
    if !fps.is_finite() || fps <= 0.0 {
        return "12".into();
    }
    if (fps - fps.round()).abs() < 1e-4 {
        format!("{:.0}", fps.round())
    } else {
        let s = format!("{fps:.2}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

/// The scene settings window's own state: whether it is open, what the user typed in it, and the
/// pending scene length / frame rate used before a timeline exists.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SceneSettings {
    /// Whether the window is open.
    pub open: bool,
    /// The frame count the user typed.
    pub frames: String,
    /// The frame rate the user typed.
    pub fps: String,
    /// Pending frame count for `Create Video Timeline` before a timeline exists.
    #[serde(default = "default_pending_frames")]
    pub pending_frames: usize,
    /// Pending frame rate for `Create Video Timeline` before a timeline exists.
    #[serde(default = "default_pending_fps")]
    pub pending_fps: f32,
    /// Optional FPS retime checkbox: resample drawings to match new FPS (OFF by default).
    #[serde(default, skip)]
    pub retime_drawings: bool,
    /// Snapshot of scene frames when Scene Settings opened (for proportional frame suggestion).
    #[serde(default, skip)]
    pub orig_frames: usize,
    /// Snapshot of scene FPS when Scene Settings opened.
    #[serde(default, skip)]
    pub orig_fps: f32,
    /// Last FPS string used to auto-suggest frames when `retime_drawings` is enabled.
    #[serde(default, skip)]
    pub last_auto_retime_fps: Option<String>,
}

impl Default for SceneSettings {
    fn default() -> Self {
        Self {
            open: false,
            frames: String::new(),
            fps: String::new(),
            pending_frames: default_pending_frames(),
            pending_fps: default_pending_fps(),
            retime_drawings: false,
            orig_frames: default_pending_frames(),
            orig_fps: default_pending_fps(),
            last_auto_retime_fps: None,
        }
    }
}

/// Menu checkmark for Window › Timeline.
pub fn checked(app: &PhotocraftApp, id: &str) -> Option<bool> {
    if id == "window.panel.timeline" {
        if let Some(c) = crate::panel_docking::checked(app, id) {
            return Some(c);
        }
        return Some(app.ui.timeline.open);
    }
    None
}

/// Ids this module owns (for parity / enablement).
pub fn handles(id: &str) -> bool {
    id == "window.panel.timeline"
}

/// Toggle the Timeline panel.
pub fn menu(app: &mut PhotocraftApp, id: &str, params: &Value) -> Option<Result<Value, String>> {
    if id == "window.panel.timeline" {
        let res = crate::panel_docking::command(app, id, params);
        app.ui.timeline.open = crate::panel_docking::checked(app, id).unwrap_or(false);
        return res;
    }
    None
}

/// The fill a drawing's cell gets by its place in the x-sheet: a key is the strongest, an in-between
/// the faintest.
pub(crate) fn kind_fill(t: &Tokens, kind: CelKind) -> egui::Color32 {
    match kind {
        CelKind::Key => t.accent,
        CelKind::Breakdown => egui::Color32::from_rgb(38, 154, 114),
        CelKind::InBetween => egui::Color32::from_rgb(120, 128, 148),
    }
}

/// Returns `true` only when `cid` points to a real, non-blank drawing with painted pixels.
pub(crate) fn is_drawn_cel(v: Option<&VideoData>, cid: CelId) -> bool {
    !cid.is_empty() && v.and_then(|video| video.cel(cid)).is_some_and(|cel| !cel.is_blank())
}

/// Neutral gray fill for empty slots and undrawn blank cels (sourced from `theme::Tokens`).
pub(crate) fn empty_slot_fill(t: &Tokens) -> egui::Color32 {
    t.field
}

/// High-contrast vertical Playhead needle and ruler triangle color from `theme::Tokens`.
pub(crate) fn playhead_color(t: &Tokens) -> egui::Color32 {
    t.danger
}

/// Translucent overlay fill for selected timeline spans from `theme::Tokens`.
pub(crate) fn selection_fill(t: &Tokens) -> egui::Color32 {
    t.accent_text.gamma_multiply(0.22)
}

/// Selection outline stroke from `theme::Tokens`.
pub(crate) fn selection_stroke(t: &Tokens) -> Stroke {
    Stroke::new(1.5, t.accent_text)
}

/// Consumes `Ctrl/Cmd + Wheel` strictly as timeline cell-width zoom (`MIN_CELL_PITCH..=MAX_CELL_PITCH`),
/// anchoring the frame under the pointer via `zoom_around_x`.
pub(crate) fn consume_ctrl_wheel_zoom(
    ui: &egui::Ui,
    target_rect: Rect,
    pitch: &mut f32,
    scroll_x: f32,
    anchor_origin_x: f32,
) -> (bool, Option<f32>) {
    let Some((factor, hover)) = crate::panels::timeline_ruler::consume_ctrl_zoom_factor(ui, target_rect) else {
        return (false, None);
    };
    if (factor - 1.0).abs() > 1e-4 {
        let old_p = *pitch;
        let new_p = clamp_pitch(old_p * factor);
        if (new_p - old_p).abs() > 1e-4 {
            *pitch = new_p;
            let new_sx = crate::panels::timeline_ruler::zoom_around_x(old_p, new_p, scroll_x, hover.x - anchor_origin_x);
            return (true, Some(new_sx));
        }
    }
    (true, None)
}

/// Paints full-span contiguous selection highlights across `[first_vis..=last_vis]` for one track row.
#[allow(clippy::too_many_arguments)]
pub(crate) fn paint_selection_runs(
    painter: &egui::Painter,
    t: &Tokens,
    origin_x: f32,
    body_top: f32,
    body_bottom: f32,
    p: f32,
    first_vis: usize,
    last_vis: usize,
    row_selected: &BTreeSet<usize>,
) {
    if row_selected.is_empty() || first_vis > last_vis {
        return;
    }
    let paint_run = |run_start: usize, run_end: usize| {
        let x0 = origin_x + run_start as f32 * p + 1.0;
        let x1 = (origin_x + (run_end + 1) as f32 * p - 1.0).max(x0 + 1.0);
        let run_rect = Rect::from_min_max(pos2(x0, body_top), pos2(x1, body_bottom));
        painter.rect_filled(run_rect, egui::CornerRadius::from(t.radius_sm), selection_fill(t));
        painter.rect_stroke(run_rect, egui::CornerRadius::from(t.radius_sm), selection_stroke(t), StrokeKind::Inside);
    };
    let mut prev_end: Option<usize> = None;
    let mut run_start = 0usize;
    for &f in row_selected.range(first_vis..=last_vis) {
        match prev_end {
            Some(pe) if f == pe + 1 => prev_end = Some(f),
            Some(pe) => {
                paint_run(run_start, pe);
                run_start = f;
                prev_end = Some(f);
            }
            None => {
                run_start = f;
                prev_end = Some(f);
            }
        }
    }
    if let Some(pe) = prev_end {
        paint_run(run_start, pe);
    }
}

/// Paints diagonal hatch lines clipped inside `rect` for Live Loop echo cells.
pub(crate) fn paint_loop_echo_hatch(painter: &egui::Painter, t: &Tokens, rect: Rect) {
    let clipped = painter.with_clip_rect(rect);
    let stroke = Stroke::new(1.0, t.accent_border.gamma_multiply(0.55));
    let step = 6.0_f32;
    let h = rect.height().max(1.0);
    let mut x = rect.left() - h;
    while x < rect.right() + h {
        clipped.line_segment([pos2(x, rect.bottom()), pos2(x + h, rect.top())], stroke);
        x += step;
    }
}

/// Paints a single Live Loop echo cell (`Looped` or `Blank`) inside `body_rect`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn paint_loop_echo_cell(
    painter: &egui::Painter,
    t: &Tokens,
    v: &VideoData,
    body_rect: Rect,
    cell_left_x: f32,
    p: f32,
    resolved: photocraft_doc::ResolvedVideoFrame,
    is_active_row: bool,
) {
    match resolved {
        photocraft_doc::ResolvedVideoFrame::Blank => {
            painter.rect_filled(body_rect, egui::CornerRadius::from(2.0), empty_slot_fill(t).gamma_multiply(0.65));
            painter.rect_stroke(body_rect, egui::CornerRadius::from(2.0), Stroke::new(0.5, t.field_border), StrokeKind::Inside);
        }
        photocraft_doc::ResolvedVideoFrame::Looped { source, is_cycle_start, .. } => {
            let src_cid = v.cel_at(source).unwrap_or(CelId::EMPTY);
            let drawn = is_drawn_cel(Some(v), src_cid);
            if drawn {
                let kind = v.cel(src_cid).map_or(CelKind::Key, |c| c.kind);
                let alpha = if is_active_row { 0.45 } else { 0.32 };
                let fill = kind_fill(t, kind).gamma_multiply(alpha);
                painter.rect_filled(body_rect, egui::CornerRadius::from(t.radius_sm), fill);
                painter.rect_stroke(body_rect, egui::CornerRadius::from(t.radius_sm), Stroke::new(1.0, t.accent_border), StrokeKind::Inside);
            } else {
                painter.rect_filled(body_rect, egui::CornerRadius::from(2.0), empty_slot_fill(t).gamma_multiply(0.75));
                painter.rect_stroke(body_rect, egui::CornerRadius::from(2.0), Stroke::new(0.5, t.field_border), StrokeKind::Inside);
            }
            if p >= 4.0 {
                paint_loop_echo_hatch(painter, t, body_rect);
            }
            if is_cycle_start {
                painter.line_segment(
                    [pos2(cell_left_x + 0.75, body_rect.top()), pos2(cell_left_x + 0.75, body_rect.bottom())],
                    Stroke::new(1.5, t.accent),
                );
            }
        }
        photocraft_doc::ResolvedVideoFrame::Direct(_) => {}
    }
}

/// Concise hover tooltip text for a Live Loop echo slot, or `None` for non-echo frames.
pub(crate) fn live_loop_echo_tooltip(v: &VideoData, frame: usize) -> Option<String> {
    if !v.live_loop.is_active() {
        return None;
    }
    match v.resolve_frame(frame) {
        photocraft_doc::ResolvedVideoFrame::Looped { source, cycle_index, .. } => Some(format!(
            "Loop echo of F{} (cycle {}) - paint edits F{}",
            source + 1,
            cycle_index + 1,
            source + 1
        )),
        _ => None,
    }
}

/// Compact summary string for a layer's active Live Loop (used in tooltips & headers).
pub(crate) fn live_loop_summary(lp: &photocraft_doc::VideoLoop) -> String {
    let mode = match lp.mode {
        photocraft_doc::VideoLoopMode::Off => "Off",
        photocraft_doc::VideoLoopMode::Loop => "Loop",
        photocraft_doc::VideoLoopMode::PingPong => "Ping-Pong",
    };
    let rep = match lp.repeats {
        None => "Forever".to_string(),
        Some(n) => format!("x{n}"),
    };
    format!("Live Loop: {mode} F{}..F{} ({rep})", lp.from + 1, lp.to + 1)
}

/// Resolves `(cid, is_echo, is_cycle_start)` at frame `i` for zoomed-out coalesced strip rendering.
fn coalesced_slot_info(v: &VideoData, i: usize, loop_on: bool) -> (CelId, bool, bool) {
    if !loop_on {
        return (v.cel_at(i).unwrap_or(CelId::EMPTY), false, false);
    }
    match v.resolve_frame(i) {
        photocraft_doc::ResolvedVideoFrame::Direct(s) => (v.cel_at(s).unwrap_or(CelId::EMPTY), false, false),
        photocraft_doc::ResolvedVideoFrame::Looped { source, is_cycle_start, .. } => {
            (v.cel_at(source).unwrap_or(CelId::EMPTY), true, is_cycle_start)
        }
        photocraft_doc::ResolvedVideoFrame::Blank => (CelId::EMPTY, true, false),
    }
}

/// Finds the inclusive end frame of a contiguous direct-exposure run for `cid` starting at `head`.
pub(crate) fn direct_cel_run_tail(v: &VideoData, cid: CelId, head: usize, draw_end: usize, loop_active: bool) -> usize {
    let mut tail = head;
    while tail < draw_end {
        let next_f = tail + 1;
        let next_src = if loop_active {
            match v.resolve_frame(next_f) {
                photocraft_doc::ResolvedVideoFrame::Direct(s) => s,
                _ => break,
            }
        } else {
            next_f
        };
        if v.cel_at(next_src) != Some(cid) {
            break;
        }
        tail = next_f;
    }
    tail
}

fn collect_live_loop_cycle_dividers(v: &VideoData, origin_x: f32, p: f32, draw_start: usize, draw_end: usize, out: &mut Vec<f32>) {
    if v.is_empty() || !v.live_loop.is_active() {
        return;
    }
    let last_idx = v.exposure.len() - 1;
    let from = v.live_loop.from.min(last_idx);
    let to = v.live_loop.to.clamp(from, last_idx);
    let span_len = to - from + 1;
    let loop_start = from.saturating_add(v.live_loop.start_offset);
    let mut push_x = |frame: usize| {
        let cx = origin_x + frame as f32 * p + 0.75;
        if out.last().is_none_or(|&prev| cx - prev >= 3.0) {
            out.push(cx);
        }
    };
    match (v.live_loop.mode, span_len) {
        (photocraft_doc::VideoLoopMode::Off, _) => {}
        (photocraft_doc::VideoLoopMode::Loop, _) | (photocraft_doc::VideoLoopMode::PingPong, 1) => {
            let step = span_len.max(1);
            let max_rel = v.live_loop.repeats.map(|n| (n.max(1) as usize).saturating_mul(step));
            let first_rel = if v.live_loop.start_offset > 0 { 0 } else { step };
            let first_f = loop_start.saturating_add(first_rel);
            let mut f = if first_f < draw_start {
                let k = (draw_start - first_f).div_ceil(step);
                first_f.saturating_add(k.saturating_mul(step))
            } else {
                first_f
            };
            while f <= draw_end {
                if max_rel.is_some_and(|mr| f.saturating_sub(loop_start) >= mr) {
                    break;
                }
                push_x(f);
                f = f.saturating_add(step);
            }
        }
        (photocraft_doc::VideoLoopMode::PingPong, _) => {
            let half = span_len - 1;
            let max_rel = v.live_loop.repeats.map(|n| 1usize.saturating_add((n.max(1) as usize).saturating_mul(half)));
            if v.live_loop.start_offset > 0 && (draw_start..=draw_end).contains(&loop_start) && max_rel.is_none_or(|mr| mr > 0) {
                push_x(loop_start);
            }
            let first_f = loop_start.saturating_add(span_len);
            let mut f = if first_f < draw_start {
                let k = (draw_start - first_f).div_ceil(half);
                first_f.saturating_add(k.saturating_mul(half))
            } else {
                first_f
            };
            while f <= draw_end {
                if max_rel.is_some_and(|mr| f.saturating_sub(loop_start) >= mr) {
                    break;
                }
                push_x(f);
                f = f.saturating_add(half);
            }
        }
    }
}

/// Paints coalesced drawn-cel blocks for zoomed-out strips (`p < 4.0`), merging gaps smaller than `1px`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn paint_coalesced_cel_blocks(
    painter: &egui::Painter,
    t: &Tokens,
    origin_x: f32,
    body_top: f32,
    body_bottom: f32,
    p: f32,
    v: &VideoData,
    draw_start: usize,
    draw_end: usize,
    is_active_row: bool,
) {
    let mut pending: Option<(f32, f32, CelKind, bool)> = None;
    let flush = |block: (f32, f32, CelKind, bool)| {
        let base = kind_fill(t, block.2);
        let alpha = match (block.3, is_active_row) {
            (true, true) => 0.45,
            (true, false) => 0.32,
            (false, true) => 1.0,
            (false, false) => 0.68,
        };
        let fill = if alpha < 0.99 { base.gamma_multiply(alpha) } else { base };
        let rect = Rect::from_min_max(pos2(block.0, body_top), pos2(block.1.max(block.0 + 1.0), body_bottom));
        painter.rect_filled(rect, egui::CornerRadius::from(1.0), fill);
    };
    let stride = if p < 1.0 { (1.0 / p.max(1e-4)).floor().max(1.0) as usize } else { 1 };
    let loop_on = v.live_loop.is_active();
    let mut dividers: Vec<f32> = Vec::new();
    let mut i = draw_start;
    while i <= draw_end {
        let (cid, is_echo, is_cycle_start) = coalesced_slot_info(v, i, loop_on);
        if stride == 1 && is_cycle_start {
            let cx = origin_x + i as f32 * p + 0.75;
            if dividers.last().is_none_or(|&prev| cx - prev >= 3.0) {
                dividers.push(cx);
            }
        }
        if !is_drawn_cel(Some(v), cid) {
            i = i.saturating_add(stride);
            continue;
        }
        let head = i;
        let tail = if stride > 1 || loop_on {
            i.saturating_add(stride - 1).min(draw_end)
        } else {
            direct_cel_run_tail(v, cid, i, draw_end, false)
        };
        let kind = v.cel(cid).map_or(CelKind::Key, |c| c.kind);
        let x0 = origin_x + head as f32 * p;
        let x1 = (origin_x + (tail + 1) as f32 * p).max(x0 + 1.0);
        match pending {
            Some((px0, px1, pkind, pecho)) if x0 - px1 < 1.0 && pkind == kind && pecho == is_echo => {
                pending = Some((px0, px1.max(x1), pkind, pecho));
            }
            Some(prev) => {
                flush(prev);
                pending = Some((x0, x1, kind, is_echo));
            }
            None => pending = Some((x0, x1, kind, is_echo)),
        }
        i = tail.saturating_add(1);
    }
    if let Some(last) = pending {
        flush(last);
    }
    if loop_on && stride > 1 {
        collect_live_loop_cycle_dividers(v, origin_x, p, draw_start, draw_end, &mut dividers);
    }
    for cx in dividers {
        painter.line_segment([pos2(cx, body_top), pos2(cx, body_bottom)], Stroke::new(1.5, t.accent));
    }
}

pub(crate) fn kind_name(kind: CelKind) -> &'static str {
    match kind {
        CelKind::Key => "Key",
        CelKind::Breakdown => "Breakdown",
        CelKind::InBetween => "In-Between",
    }
}

pub(crate) fn is_contiguous(sel: &BTreeSet<usize>) -> bool {
    let (Some(&first), Some(&last)) = (sel.first(), sel.last()) else { return false };
    last.saturating_sub(first).saturating_add(1) == sel.len()
}

pub(crate) fn clamp_pitch(pitch: f32) -> f32 {
    if pitch.is_finite() { pitch.clamp(MIN_CELL_PITCH, MAX_CELL_PITCH) } else { DEFAULT_CELL_PITCH }
}

/// Converts `TimelineSelection` (1D or 2D) into a `targets` JSON array `[{"layer": id, "frames": [...]}]`.
pub(crate) fn selection_targets_value(selection: &TimelineSelection, active_layer: Option<LayerId>, fallback_frame: usize) -> Value {
    if let TimelineSelection::Drawing(map) = selection {
        let arr: Vec<Value> = map
            .iter()
            .filter(|(_, frames)| !frames.is_empty())
            .map(|(lid, frames)| {
                let fs: Vec<usize> = frames.iter().copied().collect();
                json!({ "layer": lid.0, "frames": fs })
            })
            .collect();
        if !arr.is_empty() {
            return Value::Array(arr);
        }
    }
    let lid = active_layer.unwrap_or(LayerId(0));
    json!([{ "layer": lid.0, "frames": [fallback_frame] }])
}

/// Returns `(selected_layer_ids, sorted_union_frames)` when `selection` spans 2+ Drawing layers.
pub(crate) fn selection_multi_layer_range(selection: &TimelineSelection) -> Option<(Vec<u64>, Vec<usize>)> {
    let TimelineSelection::Drawing(map) = selection else { return None };
    let non_empty: Vec<(&LayerId, &BTreeSet<usize>)> = map.iter().filter(|(_, f)| !f.is_empty()).collect();
    if non_empty.len() < 2 {
        return None;
    }
    let layers: Vec<u64> = non_empty.iter().map(|(lid, _)| lid.0).collect();
    let mut union = BTreeSet::new();
    for (_, frames) in non_empty {
        union.extend(frames.iter().copied());
    }
    Some((layers, union.into_iter().collect()))
}

/// Shifts all selected Drawing frame indices by `delta` so moved cells remain highlighted.
pub(crate) fn shift_selection_frames(selection: &mut TimelineSelection, delta: i32) {
    if delta == 0 {
        return;
    }
    if let TimelineSelection::Drawing(map) = selection {
        for frames in map.values_mut() {
            let shifted: BTreeSet<usize> = frames
                .iter()
                .filter_map(|&f| {
                    let nf = i64::try_from(f).ok()?.checked_add(i64::from(delta))?;
                    usize::try_from(nf).ok()
                })
                .collect();
            *frames = shifted;
        }
        map.retain(|_, s| !s.is_empty());
    }
}

/// Paints a subtle geometric per-frame hidden indicator inside a cell body.
pub(crate) fn paint_hidden_frame_badge(painter: &egui::Painter, t: &Tokens, rect: Rect) {
    painter.rect_filled(rect, egui::CornerRadius::from(t.radius_sm), t.chrome.gamma_multiply(0.55));
    let pad = rect.shrink(3.0);
    if pad.width() >= 4.0 && pad.height() >= 4.0 {
        painter.line_segment([pad.left_bottom(), pad.right_top()], Stroke::new(1.2, t.text_dim));
        painter.circle_filled(pos2(rect.left() + 4.0, rect.top() + 4.0), 2.0, t.text_dim);
    }
}

/// Paints a subtle bottom-left per-frame Anim FX override bar/dot inside a cell body.
pub(crate) fn paint_fx_override_badge(painter: &egui::Painter, t: &Tokens, rect: Rect, fx_enabled: bool) {
    let color = if fx_enabled { t.accent_text } else { t.warning };
    if rect.width() >= 10.0 && rect.height() >= 8.0 {
        let bar = Rect::from_min_max(
            pos2(rect.left() + 2.0, (rect.bottom() - 4.0).max(rect.top() + 1.0)),
            pos2((rect.left() + 7.0).min(rect.right() - 2.0), rect.bottom() - 1.5),
        );
        painter.rect_filled(bar, egui::CornerRadius::from(1.0), color);
    } else if rect.width() >= 4.0 && rect.height() >= 4.0 {
        painter.circle_filled(pos2(rect.left() + 2.5, rect.bottom() - 2.5), 1.5, color);
    }
}

/// Paints translucent ghost cells for an active `MoveSelection` drag across `[first_vis..=last_vis]`.
pub(crate) fn paint_move_ghosts(
    painter: &egui::Painter,
    t: &Tokens,
    origin_x: f32,
    y_range: [f32; 2],
    p: f32,
    frames: &BTreeSet<usize>,
    delta: i32,
) {
    if delta == 0 || frames.is_empty() {
        return;
    }
    let fill = t.accent.gamma_multiply(0.32);
    let stroke = Stroke::new(1.5, t.accent_text);
    for &f in frames {
        let dest = f as i64 + i64::from(delta);
        if dest < 0 {
            continue;
        }
        let x0 = origin_x + dest as f32 * p + 1.0;
        let x1 = x0 + p - 2.0;
        if x1 > x0 {
            let rect = Rect::from_min_max(pos2(x0, y_range[0]), pos2(x1, y_range[1]));
            painter.rect_filled(rect, egui::CornerRadius::from(t.radius_sm), fill);
            painter.rect_stroke(rect, egui::CornerRadius::from(t.radius_sm), stroke, StrokeKind::Inside);
        }
    }
}

pub(crate) fn compact_dropdown_button(ui: &mut egui::Ui, t: &Tokens, icon: &str, tooltip: &str, access_label: &str) -> egui::Response {
    compact_dropdown_button_sized(ui, t, icon, tooltip, access_label, vec2(34.0, 22.0), 13.0)
}

fn compact_dropdown_button_sized(
    ui: &mut egui::Ui,
    t: &Tokens,
    icon: &str,
    tooltip: &str,
    access_label: &str,
    size: egui::Vec2,
    icon_size: f32,
) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    let open = egui::Popup::is_id_open(ui.ctx(), egui::Popup::default_response_id(&resp));
    let (fill, stroke, tint) = if open {
        (t.accent_soft, Stroke::new(1.0, t.accent_border), t.accent_text)
    } else if resp.hovered() {
        (t.hover, Stroke::new(1.0, t.field_border), t.text)
    } else {
        (t.field, Stroke::new(1.0, t.field_border), t.icon)
    };
    ui.painter().rect_filled(rect, egui::CornerRadius::from(t.radius_sm), fill);
    ui.painter().rect_stroke(rect, egui::CornerRadius::from(t.radius_sm), stroke, StrokeKind::Inside);
    let arrow_w = (size.x * 0.36).clamp(13.0, 16.0);
    let icon_rect = Rect::from_min_max(rect.min + vec2(3.0, 0.0), pos2(rect.right() - arrow_w, rect.bottom()));
    let arrow_rect = Rect::from_min_max(pos2(rect.right() - arrow_w, rect.top()), rect.max - vec2(2.0, 0.0));
    let arrow_size = (icon_size * 0.76).clamp(10.0, 12.0);
    crate::icons::paint(ui, icon_rect, icon, icon_size, tint);
    crate::icons::paint(ui, arrow_rect, "chevron-down", arrow_size, tint);
    let resp = resp.on_hover_text(tooltip);
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, ui.is_enabled(), access_label));
    resp
}

fn compact_letter_button(ui: &mut egui::Ui, t: &Tokens, letter: &str, access_label: &str, tooltip: &str) -> egui::Response {
    compact_letter_button_sized(ui, t, letter, access_label, tooltip, vec2(24.0, 22.0), 11.5)
}

fn compact_letter_button_sized(
    ui: &mut egui::Ui,
    t: &Tokens,
    letter: &str,
    access_label: &str,
    tooltip: &str,
    size: egui::Vec2,
    font_size: f32,
) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    let (fill, stroke, fg) = if resp.hovered() {
        (t.hover, Stroke::new(1.0, t.field_border), t.text)
    } else {
        (t.field, Stroke::new(1.0, t.field_border), t.text_dim)
    };
    ui.painter().rect_filled(rect, egui::CornerRadius::from(t.radius_sm), fill);
    ui.painter().rect_stroke(rect, egui::CornerRadius::from(t.radius_sm), stroke, StrokeKind::Inside);
    ui.painter().text(rect.center(), egui::Align2::CENTER_CENTER, letter, egui::FontId::proportional(font_size), fg);
    let resp = resp.on_hover_text(tooltip);
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, ui.is_enabled(), access_label));
    resp
}

fn compact_light_table_button(ui: &mut egui::Ui, t: &Tokens, enabled: bool, open: bool) -> (bool, bool, Rect) {
    let (rect, _) = ui.allocate_exact_size(vec2(38.0, 22.0), Sense::hover());
    let icon_rect = Rect::from_min_max(rect.min, pos2(rect.left() + 23.0, rect.bottom()));
    let arrow_rect = Rect::from_min_max(pos2(rect.left() + 23.0, rect.top()), rect.max);

    let icon_resp = ui
        .interact(icon_rect, ui.scope_id().with("lt-icon-toggle"), Sense::click())
        .on_hover_text(tl!("Toggle Onion Skin (Light Table) ON/OFF"));
    icon_resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, ui.is_enabled(), tl!("Toggle Light Table")));

    let arrow_resp = ui
        .interact(arrow_rect, ui.scope_id().with("lt-popover-open"), Sense::click())
        .on_hover_text(tl!("Open Light Table (Onion Skin & Shift-Trace) settings"));
    arrow_resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, ui.is_enabled(), tl!("Light Table")));

    let hovered = icon_resp.hovered() || arrow_resp.hovered();
    let (fill, stroke, icon_tint) = if enabled {
        (t.accent_soft, Stroke::new(1.0, t.accent), t.accent_text)
    } else if open || hovered {
        (t.hover, Stroke::new(1.0, t.field_border), t.text)
    } else {
        (t.field, Stroke::new(1.0, t.field_border), t.icon)
    };
    let arrow_tint = if open { t.accent_text } else { icon_tint };
    ui.painter().rect_filled(rect, egui::CornerRadius::from(t.radius_sm), fill);
    ui.painter().rect_stroke(rect, egui::CornerRadius::from(t.radius_sm), stroke, StrokeKind::Inside);
    ui.painter().line_segment(
        [pos2(arrow_rect.left(), rect.top() + 3.0), pos2(arrow_rect.left(), rect.bottom() - 3.0)],
        Stroke::new(0.75, t.card_border),
    );
    crate::icons::paint(ui, icon_rect.shrink2(vec2(2.0, 0.0)), "layers", 13.0, icon_tint);
    crate::icons::paint(ui, arrow_rect.shrink2(vec2(1.0, 0.0)), "chevron-down", 10.0, arrow_tint);
    (icon_resp.clicked(), arrow_resp.clicked(), rect)
}

fn apply_eq_column(onion: &mut OnionSkinSettings, col: usize, opacity: f32) {
    let clamped = if opacity.is_finite() { opacity.clamp(0.0, 1.0) } else { 0.0 };
    if col < 10 {
        let slot = 9 - col;
        if let (Some(op), Some(on)) = (onion.before_opacity.get_mut(slot), onion.before_on.get_mut(slot)) {
            *op = clamped;
            *on = clamped > 0.01;
        }
    } else if col > 10 {
        let slot = col - 11;
        if let (Some(op), Some(on)) = (onion.after_opacity.get_mut(slot), onion.after_on.get_mut(slot)) {
            *op = clamped;
            *on = clamped > 0.01;
        }
    }
}

struct LightTableSlotFrames {
    before: [Option<usize>; 10],
    after: [Option<usize>; 10],
    cur_frame: usize,
}

fn fill_light_table_slot_frames(
    out: &mut LightTableSlotFrames,
    video: &photocraft_doc::VideoData,
    cur: usize,
    mode: OnionStepMode,
) {
    for (slot, frame, _) in crate::canvas::onion_skin::resolve_steps_with_frames(video, cur, mode, false, 10) {
        if let Some(entry) = out.before.get_mut(slot) {
            entry.get_or_insert(frame);
        }
    }
    for (slot, frame, _) in crate::canvas::onion_skin::resolve_steps_with_frames(video, cur, mode, true, 10) {
        if let Some(entry) = out.after.get_mut(slot) {
            entry.get_or_insert(frame);
        }
    }
}

fn resolve_light_table_slot_frames(st: &photocraft_engine::DocState, cur: usize, onion: &OnionSkinSettings) -> LightTableSlotFrames {
    let mut out = LightTableSlotFrames { before: [None; 10], after: [None; 10], cur_frame: cur };
    if let Some(id) = st.active_layer
        && !onion.muted_layers.contains(&id.0)
        && st.doc.path_of(id).is_some_and(|p| st.doc.shown_at(&p))
        && let Some(video) = st.doc.layer(id).and_then(|l| l.video.as_ref()).filter(|v| !v.is_empty())
    {
        fill_light_table_slot_frames(&mut out, video, cur, onion.mode);
    }
    if onion.active_layer_only {
        return out;
    }
    for (path, _, l) in st.doc.walk() {
        if Some(l.id) == st.active_layer || onion.muted_layers.contains(&l.id.0) || !st.doc.shown_at(&path) {
            continue;
        }
        let Some(video) = l.video.as_ref().filter(|v| !v.is_empty()) else { continue };
        fill_light_table_slot_frames(&mut out, video, cur, onion.mode);
        if out.before.iter().all(Option::is_some) && out.after.iter().all(Option::is_some) {
            break;
        }
    }
    out
}

fn light_table_slot_tooltip(col: usize, onion: &OnionSkinSettings, slots: &LightTableSlotFrames) -> String {
    if col == 10 {
        return format!("0 · Frame {}", slots.cur_frame + 1);
    }
    let (sign, slot, target, opacity) = if col < 10 {
        let slot = 9 - col;
        ("-", slot, slots.before[slot], onion.before_opacity[slot])
    } else {
        let slot = col - 11;
        ("+", slot, slots.after[slot], onion.after_opacity[slot])
    };
    let pct = (opacity.clamp(0.0, 1.0) * 100.0).round() as i32;
    match target {
        Some(f) => format!("{sign}{} · Frame {} ({pct}%)", slot + 1, f + 1),
        None => format!("{sign}{} · None", slot + 1),
    }
}

fn light_table_seg_button(ui: &mut egui::Ui, t: &Tokens, selected: bool, label: &str) -> bool {
    let (fill, stroke, fg) = if selected {
        (t.accent_soft, Stroke::new(1.0, t.accent_border), t.accent_text)
    } else {
        (t.field, Stroke::new(1.0, t.field_border), t.text_dim)
    };
    ui.add(egui::Button::new(RichText::new(label).color(fg)).fill(fill).stroke(stroke)).clicked()
}

fn light_table_controls_header(ui: &mut egui::Ui, t: &Tokens, onion: &mut OnionSkinSettings) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(tl!("Step by")).color(t.text_dim));
        for (mode, label) in [
            (OnionStepMode::Instances, tl!("Instances")),
            (OnionStepMode::Frames, tl!("Frames")),
            (OnionStepMode::KeysOnly, tl!("Keys")),
        ] {
            if light_table_seg_button(ui, t, onion.mode == mode, label) {
                onion.mode = mode;
            }
        }
    });
    ui.add_space(2.0);
    ui.horizontal(|ui| {
        ui.label(RichText::new(tl!("Mode")).color(t.text_dim));
        for (dmode, label) in [
            (OnionDisplayMode::SmartTint, tl!("Smart Tint")),
            (OnionDisplayMode::Original, tl!("Original")),
            (OnionDisplayMode::DropWhite, tl!("Drop White")),
        ] {
            if light_table_seg_button(ui, t, onion.display_mode == dmode, label) {
                onion.display_mode = dmode;
            }
        }
    });
}

fn light_table_color_row(ui: &mut egui::Ui, t: &Tokens, prefix: &str, title: &str, current: &mut [u8; 3], presets: &[[u8; 3]]) {
    ui.label(RichText::new(title).color(t.text_dim));
    for (idx, &rgb) in presets.iter().enumerate() {
        let (rect, resp) = ui.allocate_exact_size(vec2(16.0, 16.0), Sense::click());
        let selected = *current == rgb;
        let fill = egui::Color32::from_rgb(rgb[0], rgb[1], rgb[2]);
        let stroke = if selected { Stroke::new(2.0, t.accent_text) } else { Stroke::new(1.0, t.card_border) };
        ui.painter().rect_filled(rect, egui::CornerRadius::from(t.radius_sm), fill);
        ui.painter().rect_stroke(rect, egui::CornerRadius::from(t.radius_sm), stroke, StrokeKind::Inside);
        resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, format!("{prefix} tint {}", idx + 1)));
        if resp.clicked() {
            *current = rgb;
        }
    }
}

fn light_table_colors(ui: &mut egui::Ui, t: &Tokens, onion: &mut OnionSkinSettings) {
    const BEFORE_PRESETS: [[u8; 3]; 4] = [[235, 65, 55], [46, 204, 113], [245, 140, 45], [235, 205, 55]];
    const AFTER_PRESETS: [[u8; 3]; 4] = [[55, 145, 245], [184, 69, 245], [45, 210, 220], [235, 85, 165]];
    ui.horizontal(|ui| {
        light_table_color_row(ui, t, "Before", tl!("Before"), &mut onion.color_before, &BEFORE_PRESETS);
        ui.add_space(10.0);
        light_table_color_row(ui, t, "After", tl!("After"), &mut onion.color_after, &AFTER_PRESETS);
    });
}

fn paint_equalizer_columns(painter: &egui::Painter, t: &Tokens, eq_rect: Rect, col_w: f32, onion: &OnionSkinSettings) {
    painter.rect_filled(eq_rect, egui::CornerRadius::from(t.radius_sm), t.field);
    for frac in [0.25_f32, 0.5, 0.75] {
        let y = eq_rect.bottom() - eq_rect.height() * frac;
        painter.line_segment([pos2(eq_rect.left(), y), pos2(eq_rect.right(), y)], Stroke::new(0.5, t.card_border));
    }
    for col in 0..21usize {
        let x0 = eq_rect.left() + col as f32 * col_w;
        let col_rect = Rect::from_min_size(pos2(x0, eq_rect.top()), vec2(col_w, eq_rect.height()));
        if col == 10 {
            let cx = col_rect.center().x;
            painter.line_segment([pos2(cx, eq_rect.top() + 2.0), pos2(cx, eq_rect.bottom() - 2.0)], Stroke::new(1.5, t.accent_text));
            continue;
        }
        let (active, opacity, rgb) = if col < 10 {
            let slot = 9 - col;
            (onion.before_on.get(slot).copied().unwrap_or(false), onion.before_opacity.get(slot).copied().unwrap_or(0.0), onion.color_before)
        } else {
            let slot = col - 11;
            (onion.after_on.get(slot).copied().unwrap_or(false), onion.after_opacity.get(slot).copied().unwrap_or(0.0), onion.color_after)
        };
        painter.line_segment([pos2(col_rect.right(), eq_rect.top()), pos2(col_rect.right(), eq_rect.bottom())], Stroke::new(0.5, t.card_border));
        let bar_h = (eq_rect.height() - 4.0) * opacity.clamp(0.0, 1.0);
        if bar_h >= 1.0 {
            let bar_rect = Rect::from_min_max(pos2(col_rect.left() + 2.0, eq_rect.bottom() - 2.0 - bar_h), pos2(col_rect.right() - 2.0, eq_rect.bottom() - 2.0));
            let fill = if active {
                egui::Color32::from_rgba_unmultiplied(rgb[0], rgb[1], rgb[2], 210)
            } else {
                t.card_border
            };
            painter.rect_filled(bar_rect, egui::CornerRadius::from(1.0), fill);
        }
    }
    painter.rect_stroke(eq_rect, egui::CornerRadius::from(t.radius_sm), Stroke::new(1.0, t.field_border), StrokeKind::Inside);
}

fn light_table_eq_toggles(
    ui: &mut egui::Ui,
    t: &Tokens,
    col_w: f32,
    onion: &mut OnionSkinSettings,
    slots: &LightTableSlotFrames,
) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 0.0;
        for col in 0..21usize {
            if col == 10 {
                let (rect, resp) = ui.allocate_exact_size(vec2(col_w, 18.0), Sense::hover());
                ui.painter().text(rect.center(), egui::Align2::CENTER_CENTER, "0", egui::FontId::monospace(10.0), t.accent_text);
                resp.on_hover_text(light_table_slot_tooltip(col, onion, slots));
                continue;
            }
            let (is_before, slot) = if col < 10 { (true, 9 - col) } else { (false, col - 11) };
            let (active, rgb) = if is_before {
                (onion.before_on.get(slot).copied().unwrap_or(false), onion.color_before)
            } else {
                (onion.after_on.get(slot).copied().unwrap_or(false), onion.color_after)
            };
            let (rect, resp) = ui.allocate_exact_size(vec2(col_w, 18.0), Sense::click());
            let fill = if active {
                egui::Color32::from_rgba_unmultiplied(rgb[0], rgb[1], rgb[2], 170)
            } else if resp.hovered() {
                t.hover
            } else {
                t.field
            };
            let fg = if active { t.primary_text } else { t.text_dim };
            ui.painter().rect_filled(rect.shrink(0.5), egui::CornerRadius::from(2.0), fill);
            ui.painter().text(rect.center(), egui::Align2::CENTER_CENTER, (slot + 1).to_string(), egui::FontId::monospace(9.5), fg);
            resp.widget_info(|| {
                let access = if is_before { format!("Before slot {}", slot + 1) } else { format!("After slot {}", slot + 1) };
                egui::WidgetInfo::labeled(egui::Role::Button, true, access)
            });
            let clicked = resp.clicked();
            resp.on_hover_text(light_table_slot_tooltip(col, onion, slots));
            if clicked {
                if is_before {
                    if let Some(flag) = onion.before_on.get_mut(slot) {
                        *flag = !*flag;
                    }
                } else if let Some(flag) = onion.after_on.get_mut(slot) {
                    *flag = !*flag;
                }
            }
        }
    });
}

fn light_table_equalizer(
    ui: &mut egui::Ui,
    t: &Tokens,
    onion: &mut OnionSkinSettings,
    eq_last_col: &mut Option<usize>,
    slots: &LightTableSlotFrames,
) {
    const COL_W: f32 = 16.0;
    const EQ_H: f32 = 72.0;
    light_table_eq_toggles(ui, t, COL_W, onion, slots);
    ui.add_space(2.0);

    // ONE shared click-and-drag rect across all 20 bars so horizontal swipe paints smoothly.
    let (eq_rect, eq_resp) = ui.allocate_exact_size(vec2(COL_W * 21.0, EQ_H), Sense::click_and_drag());
    let hover_tip = eq_resp
        .hovered()
        .then(|| ui.input(|i| i.pointer.hover_pos()))
        .flatten()
        .map_or_else(
            || tl!("Click or swipe across columns to sculpt frame opacities").to_string(),
            |pos| {
                let rel_x = (pos.x - eq_rect.left()).clamp(0.0, (eq_rect.width() - 0.01).max(0.0));
                let col = ((rel_x / COL_W) as usize).min(20);
                light_table_slot_tooltip(col, onion, slots)
            },
        );
    let eq_resp = eq_resp.on_hover_text(hover_tip);
    eq_resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Slider, true, tl!("Onion skin opacity equalizer")));
    if (eq_resp.clicked() || eq_resp.dragged())
        && let Some(pos) = ui.input(|i| i.pointer.interact_pos())
    {
        let rel_x = (pos.x - eq_rect.left()).clamp(0.0, (eq_rect.width() - 0.01).max(0.0));
        let col = ((rel_x / COL_W) as usize).min(20);
        let opacity = 1.0 - ((pos.y - eq_rect.top()) / eq_rect.height().max(1.0)).clamp(0.0, 1.0);
        let prev = eq_last_col.unwrap_or(col);
        let (lo, hi) = if prev <= col { (prev, col) } else { (col, prev) };
        for c in lo..=hi {
            apply_eq_column(onion, c, opacity);
        }
        *eq_last_col = Some(col);
    } else if !eq_resp.dragged() {
        *eq_last_col = None;
    }
    paint_equalizer_columns(ui.painter(), t, eq_rect, COL_W, onion);

    ui.add_space(4.0);
    ui.horizontal(|ui| {
        if crate::widgets::secondary_button(ui, tl!("Auto Falloff"), 0.0).clicked() {
            onion.apply_auto_falloff();
        }
        ui.add_space(4.0);
        ui.label(RichText::new(tl!("Master")).color(t.text_dim));
        let mut master_pct = sanitize_master_opacity(onion.master_opacity) * 100.0;
        let slider = ui.add(egui::Slider::new(&mut master_pct, 0.0..=100.0).fixed_decimals(0).suffix("%"));
        if slider.changed() {
            onion.master_opacity = sanitize_master_opacity(master_pct / 100.0);
        }
    });
}

fn light_table_pinned_frames(ui: &mut egui::Ui, t: &Tokens, onion: &mut OnionSkinSettings, cur_frame: usize) {
    let already_pinned = onion.pinned_frames.iter().any(|p| p.frame == cur_frame);
    let can_pin = !already_pinned && onion.pinned_frames.len() < MAX_ONION_PINNED_FRAMES;
    let mut toggle_frame: Option<usize> = None;
    let mut remove_frame: Option<usize> = None;

    ui.horizontal_wrapped(|ui| {
        let pin_fg = if can_pin { t.text } else { t.text_dim };
        let pin_btn = egui::Button::image_and_text(
            crate::icons::image("pin", 12.0, pin_fg),
            RichText::new(tl!("+ Pin Frame")).color(pin_fg),
        )
        .fill(t.field)
        .stroke(Stroke::new(1.0, t.field_border));
        if ui.add_enabled(can_pin, pin_btn).clicked() {
            onion.toggle_pin_frame(cur_frame);
        }

        for pin in &onion.pinned_frames {
            let emerald = egui::Color32::from_rgb(46, 204, 113);
            let (fill, stroke, fg) = if pin.enabled {
                (egui::Color32::from_rgba_unmultiplied(46, 204, 113, 45), Stroke::new(1.0, emerald), t.text)
            } else {
                (t.field, Stroke::new(1.0, t.field_border), t.text_dim)
            };
            let chip_label = format!("F{}", pin.frame + 1);
            let chip = egui::Button::new(RichText::new(chip_label).color(fg)).fill(fill).stroke(stroke);
            if ui.add(chip).clicked() {
                toggle_frame = Some(pin.frame);
            }
            let rm_label = format!("Unpin F{}", pin.frame + 1);
            if crate::icons::button(ui, "x", 18.0, false, &rm_label).clicked() {
                remove_frame = Some(pin.frame);
            }
        }
    });

    if let Some(frame) = remove_frame {
        onion.remove_pin_frame(frame);
    } else if let Some(frame) = toggle_frame {
        onion.toggle_pin_frame(frame);
    }
}

fn light_table_shift_trace(ui: &mut egui::Ui, t: &Tokens, onion: &mut OnionSkinSettings) {
    ui.horizontal(|ui| {
        let chevron = if onion.shift_trace_open { "chevron-down" } else { "chevron-right" };
        if crate::icons::button(ui, chevron, 18.0, false, tl!("Toggle Shift & Trace Controls")).clicked() {
            onion.shift_trace_open = !onion.shift_trace_open;
        }
        let was_enabled = onion.shift_trace_enabled;
        ui.checkbox(&mut onion.shift_trace_enabled, tl!("Shift & Trace (Out-of-Pegs)"));
        if !was_enabled && onion.shift_trace_enabled {
            onion.shift_trace_open = true;
        }
        if !onion.shift_trace_enabled {
            onion.shift_trace_editing = false;
        }
        let can_edit = onion.enabled && onion.shift_trace_enabled;
        let (fill, stroke, fg) = if onion.shift_trace_editing && can_edit {
            (t.accent_soft, Stroke::new(1.0, t.accent), t.accent_text)
        } else {
            (t.field, Stroke::new(1.0, t.field_border), t.text)
        };
        let move_btn = egui::Button::new(RichText::new(tl!("Move Ghost on Canvas")).color(fg)).fill(fill).stroke(stroke);
        let resp = ui
            .add_enabled(can_edit, move_btn)
            .on_hover_text(tl!("Drag on canvas to move onion ghost (Alt or Shift drag to rotate); turn off to paint"));
        if resp.clicked() {
            onion.shift_trace_editing = !onion.shift_trace_editing;
        }
    });
    if !onion.shift_trace_open {
        return;
    }
    ui.add_enabled_ui(onion.shift_trace_enabled, |ui| {
        ui.horizontal(|ui| {
            ui.label(RichText::new(tl!("X")).color(t.text_dim));
            ui.add(egui::DragValue::new(&mut onion.shift_offset[0]).speed(1.0).range(-SHIFT_OFFSET_MAX..=SHIFT_OFFSET_MAX).fixed_decimals(1).suffix(" px"));
            ui.label(RichText::new(tl!("Y")).color(t.text_dim));
            ui.add(egui::DragValue::new(&mut onion.shift_offset[1]).speed(1.0).range(-SHIFT_OFFSET_MAX..=SHIFT_OFFSET_MAX).fixed_decimals(1).suffix(" px"));
            ui.label(RichText::new(tl!("Scale")).color(t.text_dim));
            ui.add(egui::DragValue::new(&mut onion.shift_scale).speed(0.01).range(SHIFT_SCALE_MIN..=SHIFT_SCALE_MAX).fixed_decimals(2).suffix("x"));
        });
        ui.horizontal(|ui| {
            ui.label(RichText::new(tl!("Angle")).color(t.text_dim));
            ui.add(egui::Slider::new(&mut onion.shift_rotation_deg, -180.0..=180.0).suffix(" deg").fixed_decimals(1));
            ui.toggle_value(&mut onion.shift_flip_h, tl!("Flip H"));
            ui.toggle_value(&mut onion.shift_flip_v, tl!("Flip V"));
            if crate::widgets::secondary_button(ui, tl!("Reset Shift & Trace"), 0.0).clicked() {
                onion.reset_shift_trace();
            }
        });
    });
}

fn light_table_layer_mutes(ui: &mut egui::Ui, t: &Tokens, onion: &mut OnionSkinSettings, video_layers: &[(u64, String)]) {
    if video_layers.len() <= 1 {
        return;
    }
    ui.separator();
    ui.horizontal(|ui| {
        let chevron = if onion.layers_section_open { "chevron-down" } else { "chevron-right" };
        if crate::icons::button(ui, chevron, 18.0, false, tl!("Toggle Active Onion Layers")).clicked() {
            onion.layers_section_open = !onion.layers_section_open;
        }
        ui.label(RichText::new(tl!("Layers")).color(t.text_dim));
        if light_table_seg_button(ui, t, onion.active_layer_only, tl!("Active Only")) {
            onion.active_layer_only = !onion.active_layer_only;
        }
    });
    if !onion.layers_section_open {
        return;
    }
    ui.add_enabled_ui(!onion.active_layer_only, |ui| {
        ui.horizontal_wrapped(|ui| {
            for (layer_id, name) in video_layers {
                let mut active = !onion.muted_layers.contains(layer_id);
                if ui.checkbox(&mut active, name).clicked() {
                    if active {
                        onion.muted_layers.remove(layer_id);
                    } else {
                        onion.muted_layers.insert(*layer_id);
                    }
                }
            }
        });
    });
}

fn camera_studio_id() -> egui::Id {
    egui::Id::unique("tl-camera-studio-open")
}

fn audio_studio_id() -> egui::Id {
    egui::Id::unique("tl-audio-studio-open")
}

pub(crate) fn collect_camera_locks(app: &PhotocraftApp, doc: &Document) -> Vec<(u64, photocraft_engine::CameraChannelLocks)> {
    let mut out = Vec::new();
    if let Some(rig) = doc.cameras.as_ref() {
        for tr in &rig.tracks {
            out.push((tr.id.0, app.session.camera_channel_locks(doc.id, tr.id)));
        }
    } else if let Some(cam) = doc.timeline.as_ref().and_then(|t| t.camera.as_ref()) {
        out.push((cam.id.0, app.session.camera_channel_locks(doc.id, cam.id)));
    }
    out
}

pub(crate) fn focus_layer_graph(
    app: &mut PhotocraftApp,
    ctx: &egui::Context,
    layer_id: LayerId,
    ch: Option<photocraft_doc::motion::AnimChannelId>,
) {
    app.ui.timeline.camera_graph.target_mode = crate::panels::timeline_layer_graph::GraphTargetMode::Layer;
    app.ui.timeline.camera_graph.layer_graph.focus(layer_id, ch);
    app.ui.timeline.camera_graph.has_focus = true;
    app.ui.timeline.camera_graph.pending_fit = Some(crate::panels::timeline_camera_graph::GraphFitRequest::All);
    queue_panel_cmd(ctx, "window.panel.cameraStudio", true);
}

/// Opens Camera & Graph Studio in Layer mode focused on a specific layer channel curve.
pub(crate) fn focus_layer_channel_graph(
    app: &mut PhotocraftApp,
    ctx: &egui::Context,
    layer_id: LayerId,
    ch: Option<photocraft_doc::motion::AnimChannelId>,
) {
    focus_layer_graph(app, ctx, layer_id, ch);
}

/// Opens Camera & Graph Studio focused on a specific camera transform or depth channel curve.
pub(crate) fn focus_camera_channel_graph(
    app: &mut PhotocraftApp,
    ctx: &egui::Context,
    cam_id: u64,
    ch: photocraft_doc::CameraTransformChannelId,
) {
    let g = &mut app.ui.timeline.camera_graph;
    g.target_mode = crate::panels::timeline_layer_graph::GraphTargetMode::Camera;
    g.fx_graph.clear_active();
    g.collapsed_cameras.remove(&cam_id);
    let gch = crate::panels::timeline_camera_graph::GraphChannel::from_transform_channel(ch);
    g.visible = [false; 6];
    g.visible[gch as usize] = true;
    g.active_channel = gch;
    g.outliner_anchor_channel = Some(gch);
    if g.auto_fit_on_select {
        let key = crate::panels::timeline_camera_graph::CameraGraphState::cam_y_view_key(cam_id, gch);
        g.reset_y_view(&key);
    }
    g.has_focus = true;
    g.pending_fit = Some(crate::panels::timeline_camera_graph::GraphFitRequest::All);
    queue_panel_cmd(ctx, "window.panel.cameraStudio", true);
}

/// Opens Camera & Graph Studio focused on a specific camera FX channel curve.
pub(crate) fn focus_camera_fx_graph(
    app: &mut PhotocraftApp,
    ctx: &egui::Context,
    cam_id: u64,
    ch: photocraft_doc::CameraFxChannelId,
) {
    app.ui.timeline.camera_graph.target_mode = crate::panels::timeline_layer_graph::GraphTargetMode::Camera;
    app.ui.timeline.camera_graph.collapsed_cameras.remove(&cam_id);
    app.ui.timeline.camera_graph.fx_graph.focus(ch);
    if app.ui.timeline.camera_graph.auto_fit_on_select {
        let key = crate::panels::timeline_camera_graph::CameraGraphState::fx_y_view_key(cam_id, ch);
        app.ui.timeline.camera_graph.reset_y_view(&key);
    }
    app.ui.timeline.camera_graph.has_focus = true;
    app.ui.timeline.camera_graph.pending_fit = Some(crate::panels::timeline_camera_graph::GraphFitRequest::All);
    queue_panel_cmd(ctx, "window.panel.cameraStudio", true);
}

pub(crate) fn trigger_camera_graph_frame_fit(app: &mut PhotocraftApp, ctx: &egui::Context) {
    let has_sel = match app.ui.timeline.camera_graph.target_mode {
        crate::panels::timeline_layer_graph::GraphTargetMode::Layer => {
            !app.ui.timeline.camera_graph.layer_graph.selected_keys.is_empty()
        }
        crate::panels::timeline_layer_graph::GraphTargetMode::Camera => {
            if app.ui.timeline.camera_graph.fx_graph.active_channel.is_some() {
                !app.ui.timeline.camera_graph.fx_graph.selected_keys.is_empty()
            } else {
                !app.ui.timeline.camera_graph.selected_cam_keys.is_empty()
                    || app.ui.timeline.selection.camera_frames().is_some_and(|s| !s.is_empty())
            }
        }
    };
    let active_cam_id = app.session.active().and_then(|st| {
        crate::canvas::camera_overlay::active_camera_for_edit(&st.doc)
            .or_else(|| st.doc.timeline.as_ref().and_then(|t| t.camera.as_ref()))
            .map(|c| c.id.0)
    });
    if let Some(key) = app.ui.timeline.camera_graph.active_y_view_key(active_cam_id) {
        app.ui.timeline.camera_graph.reset_y_view(&key);
    }
    app.ui.timeline.camera_graph.pending_fit = Some(crate::panels::timeline_camera_graph::GraphFitRequest::Auto);
    app.ui.timeline.camera_graph.y_frame_selected = has_sel;
    app.ui.timeline.camera_graph.y_zoom = 1.0;
    app.ui.timeline.camera_graph.y_pan = 0.0;
    ctx.request_repaint();
}

#[derive(Default)]
struct CameraModeFlags {
    toggle_camera_view: bool,
    set_overlay_visible: Option<bool>,
    toggle_edit_on_canvas: bool,
    set_auto_key: Option<bool>,
    reset_pivot: bool,
    fit_camera_to_view: bool,
    set_free_preview: Option<(u64, usize, photocraft_doc::CameraPose)>,
    discard_free_preview: bool,
    set_depth_free_preview: Option<(u64, usize, photocraft_doc::CameraDepthPose)>,
    discard_depth_free_preview: bool,
    set_ghost_frames: Option<bool>,
    set_drag_to_frame: Option<bool>,
    set_pip_monitor: Option<bool>,
    copy_pose: Option<photocraft_doc::CameraPose>,
    set_stretch_factor: Option<f32>,
}

fn clear_puppet_canvas_edit(tl_ui: &mut TimelineUi) {
    tl_ui.layer_motion_ui.puppet_edit_on_canvas = false;
    tl_ui.puppet_pin_drag = None;
    tl_ui.puppet_banner_rect = None;
}

fn clear_layer_motion_canvas_edit(tl_ui: &mut TimelineUi) {
    tl_ui.layer_motion_ui.edit_on_canvas = false;
    tl_ui.layer_motion_gizmo_drag = None;
    tl_ui.motion_path_drag = None;
    tl_ui.layer_motion_banner_rect = None;
    clear_puppet_canvas_edit(tl_ui);
}

#[cfg(test)]
pub(crate) fn test_toggle_camera_edit_on_canvas(app: &mut PhotocraftApp) {
    apply_camera_mode_flags(app, CameraModeFlags { toggle_edit_on_canvas: true, ..Default::default() });
}

fn apply_camera_mode_flags(app: &mut PhotocraftApp, flags: CameraModeFlags) {
    if flags.toggle_camera_view {
        app.ui.timeline.camera_view_active = !app.ui.timeline.camera_view_active;
        if app.ui.timeline.camera_view_active {
            app.ui.timeline.camera_edit_on_canvas = false;
            app.ui.timeline.camera_drag = None;
            app.ui.timeline.camera_free_preview = None;
            app.ui.timeline.camera_depth_free_preview = None;
            app.ui.timeline.multiplane_live_preview = None;
            app.ui.timeline.post_fx_live_preview = None;
            app.ui.timeline.particles_live_preview = None;
            app.ui.timeline.camera_fx_live_preview = None;
            app.ui.timeline.camera_drag_to_frame = false;
            app.ui.timeline.camera_frame_box_drag = None;
            app.ui.timeline.camera_view_nav = crate::canvas::camera_overlay::CameraViewWorkspaceNav::default();
            clear_layer_motion_canvas_edit(&mut app.ui.timeline);
        }
    }
    if let Some(vis) = flags.set_overlay_visible {
        app.ui.timeline.camera_overlay_visible = vis;
    }
    if flags.toggle_edit_on_canvas {
        app.ui.timeline.camera_edit_on_canvas = !app.ui.timeline.camera_edit_on_canvas;
        if app.ui.timeline.camera_edit_on_canvas {
            app.ui.timeline.camera_view_active = false;
            app.ui.timeline.camera_overlay_visible = true;
            clear_layer_motion_canvas_edit(&mut app.ui.timeline);
        } else {
            app.ui.timeline.camera_drag = None;
            app.ui.timeline.camera_free_preview = None;
            app.ui.timeline.camera_depth_free_preview = None;
            app.ui.timeline.multiplane_live_preview = None;
            app.ui.timeline.post_fx_live_preview = None;
            app.ui.timeline.particles_live_preview = None;
            app.ui.timeline.camera_fx_live_preview = None;
            app.ui.timeline.camera_drag_to_frame = false;
            app.ui.timeline.camera_frame_box_drag = None;
        }
    }
    if let Some(dtf) = flags.set_drag_to_frame {
        if dtf {
            app.ui.timeline.camera_drag_to_frame = true;
            app.ui.timeline.camera_view_active = false;
            app.ui.timeline.camera_edit_on_canvas = true;
            app.ui.timeline.camera_overlay_visible = true;
            app.ui.timeline.camera_drag = None;
            clear_layer_motion_canvas_edit(&mut app.ui.timeline);
        } else {
            app.ui.timeline.camera_drag_to_frame = false;
            app.ui.timeline.camera_frame_box_drag = None;
        }
    }
    if let Some(ghosts) = flags.set_ghost_frames {
        app.ui.timeline.camera_ghost_frames = ghosts;
    }
    if let Some(pip) = flags.set_pip_monitor {
        app.ui.timeline.camera_pip_monitor = pip;
    }
    if let Some(pose) = flags.copy_pose {
        app.ui.timeline.camera_pose_clipboard = Some(pose);
    }
    if let Some(factor) = flags.set_stretch_factor
        && factor.is_finite()
    {
        app.ui.timeline.camera_stretch_factor = factor.clamp(0.1, 10.0);
    }
    if let Some(ak) = flags.set_auto_key {
        app.ui.timeline.camera_auto_key = ak;
        if ak {
            app.ui.timeline.camera_free_preview = None;
            app.ui.timeline.camera_depth_free_preview = None;
        }
    }
    if flags.reset_pivot {
        app.ui.timeline.camera_pivot_doc = None;
    }
    if flags.fit_camera_to_view {
        app.ui.timeline.camera_fit_requested = true;
    }
    if let Some(fp) = flags.set_free_preview {
        app.ui.timeline.camera_free_preview = Some(fp);
    }
    if flags.discard_free_preview {
        app.ui.timeline.camera_free_preview = None;
    }
    if let Some(dfp) = flags.set_depth_free_preview {
        app.ui.timeline.camera_depth_free_preview = Some(dfp);
    }
    if flags.discard_depth_free_preview {
        app.ui.timeline.camera_depth_free_preview = None;
    }
}

fn apply_save_clip_as_preset(app: &mut PhotocraftApp, ctx: &egui::Context, start_frame: u32, end_frame: u32, label: &str) {
    if let Some((doc, fps)) = app.session.active().and_then(|st| Some((st.doc.clone(), st.doc.timeline.as_ref()?.fps))) {
        crate::panels::timeline_camera_presets::save_clip_preset_for_range(
            &mut app.ui.timeline.camera_presets_ui,
            &doc,
            fps,
            start_frame,
            end_frame,
            label,
        );
    } else {
        let ui = &mut app.ui.timeline.camera_presets_ui;
        ui.range_mode = crate::panels::timeline_camera_presets::RangeTargetMode::Custom;
        ui.custom_from_1 = start_frame.saturating_add(1);
        ui.custom_to_1 = end_frame.saturating_add(1);
    }
    queue_panel_cmd(ctx, "window.panel.cameraPresets", true);
}

fn apply_camera_studio_result(app: &mut PhotocraftApp, ctx: &egui::Context, res: crate::panels::timeline_camera::CameraMenuResult) {
    apply_camera_mode_flags(
        app,
        CameraModeFlags {
            toggle_camera_view: res.toggle_camera_view,
            set_overlay_visible: res.set_overlay_visible,
            toggle_edit_on_canvas: res.toggle_edit_on_canvas,
            set_auto_key: res.set_auto_key,
            reset_pivot: res.reset_pivot,
            fit_camera_to_view: res.fit_camera_to_view,
            set_free_preview: res.set_free_preview,
            discard_free_preview: res.discard_free_preview,
            set_depth_free_preview: res.set_depth_free_preview,
            discard_depth_free_preview: res.discard_depth_free_preview,
            set_ghost_frames: res.set_ghost_frames,
            set_drag_to_frame: res.set_drag_to_frame,
            set_pip_monitor: res.set_pip_monitor,
            copy_pose: res.copy_pose,
            set_stretch_factor: res.set_stretch_factor,
        },
    );
    if let Some(ak) = res.set_layer_auto_key {
        app.ui.timeline.layer_motion_ui.auto_key = ak;
        if ak {
            app.ui.timeline.layer_motion_live_preview = None;
            app.ui.timeline.puppet_live_preview = None;
        }
    }
    if let Some(prev) = res.set_layer_motion_preview {
        app.ui.timeline.layer_motion_live_preview = prev;
        ctx.request_repaint();
    }
    if let Some(prev) = res.set_puppet_live_preview {
        app.ui.timeline.puppet_live_preview = prev;
        ctx.request_repaint();
    }
    if let Some(prev) = res.set_post_fx_preview {
        app.ui.timeline.post_fx_live_preview = prev;
        ctx.request_repaint();
    }
    if let Some(prev) = res.set_camera_fx_preview {
        app.ui.timeline.camera_fx_live_preview = prev;
        ctx.request_repaint();
    }
    if let Some((cid, ch)) = res.open_camera_channel_graph {
        focus_camera_channel_graph(app, ctx, cid, ch);
    }
    if let Some((cid, ch)) = res.open_camera_fx_graph {
        focus_camera_fx_graph(app, ctx, cid, ch);
    }
    if res.stop && app.ui.timeline.playing {
        app.ui.timeline.playing = false;
        app.audio_player.stop();
    }
    for (cmd, params) in res.actions {
        match app.run(cmd, params) {
            Ok(reply) => select_audio_clips_from_reply(app, cmd, &reply),
            Err(e) => {
                app.ui.status = e;
                app.ui.status_error = true;
            }
        }
    }
    if let Some((sf, ef, label)) = res.save_clip_as_preset {
        apply_save_clip_as_preset(app, ctx, sf, ef, &label);
    }
    if let Some(sf) = res.scrubbed_frame {
        if !app.ui.timeline.playing
            && app.ui.timeline.audio_scrub_enabled
            && (!res.scrub_is_drag || app.ui.timeline.last_scrub_audio_frame != Some(sf))
            && let Some(st) = app.session.active()
            && let (Some(audio), Some(t)) = (st.doc.audio.as_ref(), st.doc.timeline.as_ref())
            && app.audio_player.play_scrub_frame(
                audio,
                t,
                sf,
                crate::panels::timeline_audio::ScrubOptions {
                    exact_frame: app.ui.timeline.audio_scrub_exact_frame,
                    window_ms: app.ui.timeline.audio_scrub_window_ms,
                    volume: app.ui.timeline.audio_scrub_volume,
                    is_drag: res.scrub_is_drag,
                    mute_backward_drag: app.ui.timeline.audio_scrub_mute_backward,
                },
            )
        {
            app.ui.timeline.last_scrub_audio_frame = Some(sf);
        }
    } else if !ctx.input(|i| i.pointer.any_down()) {
        app.ui.timeline.last_scrub_audio_frame = None;
    }
    sync_timeline_selection_from_app(app);
}

pub fn camera_studio_panel_body(app: &mut PhotocraftApp, ui: &mut egui::Ui) {
    app.ui.timeline.last_camera_studio_rect = Some(ui.clip_rect());
    app.ui.timeline.last_camera_studio_frame = ui.ctx().cumulative_frame_nr();
    let Some((doc, tl)) = app.session.active().and_then(|st| st.doc.timeline.clone().map(|t| (st.doc.clone(), t))) else {
        ui.weak(tl!("Create a timeline to use Camera & Graph Studio."));
        return;
    };
    let t = Tokens::get(ui.ctx());
    let locks_by_cam = collect_camera_locks(app, &doc);
    let mut selection = app.ui.timeline.selection.clone();
    let mut cam_key_anchor = app.ui.timeline.camera_key_anchor;
    let mut cam_key_drag = None;
    let mut cam_graph = app.ui.timeline.camera_graph.clone();
    let mut cam_rename_buf = app.ui.timeline.camera_rename_buf.clone();
    let mut cam_stretch_factor = app.ui.timeline.camera_stretch_factor;
    let has_cam_cb = app.session.camera_clipboard.as_ref().is_some_and(|c| !c.is_empty());
    let mut res = crate::panels::timeline_camera::CameraMenuResult::default();

    let cam_opt = crate::canvas::camera_overlay::active_camera_for_edit(&doc).or(tl.camera.as_ref());
    let mut scroll_x = app.ui.timeline.camera_studio_scroll_x;
    let mut pitch = crate::panels::timeline_ruler::clamp_pitch_range(
        app.ui.timeline.camera_studio_pitch,
        crate::panels::timeline_ruler::MIN_TIMELINE_PITCH,
        crate::panels::timeline_ruler::MAX_TIMELINE_PITCH,
        24.0,
    );
    let mut sync_zoom_scroll = app.ui.timeline.sync_zoom_scroll;
    let mut zoom_scroll_changed = false;
    let mut sync_reenabled = false;
    let cam_state_auto_key = app.ui.timeline.camera_auto_key;
    let cam_state_free_preview = app.ui.timeline.camera_free_preview;
    let cam_state_depth_free_preview = app.ui.timeline.camera_depth_free_preview;
    let layer_auto_key = app.ui.timeline.layer_motion_ui.auto_key;
    let layer_motion_live_preview = app.ui.timeline.layer_motion_live_preview.clone();
    let puppet_live_preview = app.ui.timeline.puppet_live_preview.clone();
    let settings_open = crate::panel_docking::checked(app, "window.panel.cameraSettings").unwrap_or(false);

    egui::Frame::NONE.inner_margin(egui::Margin::same(6)).show(ui, |ui| {
        let win_w = ui.available_width().max(180.0);
        let win_h = ui.available_height().max(140.0);
        let (full_r, _) = ui.allocate_exact_size(vec2(win_w, win_h), Sense::hover());
        let mut cam_ui = crate::panels::timeline_camera::CameraUiState {
            key_anchor: &mut cam_key_anchor,
            key_drag: &mut cam_key_drag,
            graph: &mut cam_graph,
            rename_buf: &mut cam_rename_buf,
            stretch_factor: &mut cam_stretch_factor,
            has_clipboard: has_cam_cb,
        };
        let mut params = crate::panels::timeline_camera_graph::CameraGraphParams {
            doc: Some(&doc),
            tl: &tl,
            cam: cam_opt,
            full_rect: full_r,
            scroll_x: &mut scroll_x,
            pitch: &mut pitch,
            max_pitch: crate::panels::timeline_ruler::MAX_TIMELINE_PITCH,
            outliner_w_override: None,
            show_ruler: true,
            show_settings_btn: true,
            settings_open,
            settings_id: camera_settings_id(),
            auto_key: cam_state_auto_key,
            free_preview: cam_state_free_preview,
            depth_free_preview: cam_state_depth_free_preview,
            locks_by_cam: &locks_by_cam,
            sync_zoom_scroll: &mut sync_zoom_scroll,
            zoom_scroll_changed: &mut zoom_scroll_changed,
            sync_reenabled: &mut sync_reenabled,
            layer_auto_key,
            layer_motion_live_preview: layer_motion_live_preview.as_ref(),
            puppet_live_preview: puppet_live_preview.as_ref(),
        };
        crate::panels::timeline_camera_graph::paint_camera_graph_editor(ui, &t, &mut params, &mut selection, &mut cam_ui, &mut res);
    });

    app.ui.timeline.sync_zoom_scroll = sync_zoom_scroll;
    if sync_reenabled || (sync_zoom_scroll && zoom_scroll_changed) {
        app.ui.timeline.broadcast_zoom_scroll(pitch, scroll_x);
    } else if !sync_zoom_scroll {
        app.ui.timeline.camera_studio_scroll_x = scroll_x;
        app.ui.timeline.camera_studio_pitch = pitch;
    }
    app.ui.timeline.selection = selection;
    app.ui.timeline.camera_key_anchor = cam_key_anchor;
    app.ui.timeline.camera_graph = cam_graph;
    app.ui.timeline.camera_rename_buf = cam_rename_buf;
    app.ui.timeline.camera_stretch_factor = cam_stretch_factor;
    drop(doc);
    let ctx = ui.ctx().clone();
    apply_camera_studio_result(app, &ctx, res);
}

fn camera_settings_id() -> egui::Id {
    egui::Id::unique("pc-camera-settings-open")
}

fn pending_panel_cmds_id() -> egui::Id {
    egui::Id::unique("tl-pending-panel-cmds")
}

pub(crate) fn queue_panel_cmd(ctx: &egui::Context, cmd_id: &str, show: bool) {
    ctx.data_mut(|d| {
        d.get_temp_mut_or_default::<Vec<(String, bool)>>(pending_panel_cmds_id())
            .push((cmd_id.to_owned(), show));
    });
    ctx.request_repaint();
}

fn flush_pending_panel_cmds(app: &mut PhotocraftApp, ctx: &egui::Context) {
    let cmds: Vec<(String, bool)> = ctx.data_mut(|d| {
        let id = pending_panel_cmds_id();
        let out = d.get_temp::<Vec<(String, bool)>>(id).unwrap_or_default();
        if !out.is_empty() {
            d.insert_temp(id, Vec::<(String, bool)>::new());
        }
        out
    });
    if cmds.is_empty() {
        return;
    }
    for (cmd_id, show) in cmds {
        let _ = crate::panel_docking::command(app, &cmd_id, &json!({ "show": show }));
    }
    ctx.request_repaint();
}

fn build_camera_dropdown_state<'a>(
    app: &'a PhotocraftApp,
    doc: Option<&'a Document>,
    tl: &'a photocraft_doc::Timeline,
    locks: photocraft_engine::CameraChannelLocks,
    camera_popup_open: bool,
) -> crate::panels::timeline_camera::CameraDropdownState<'a> {
    let active_layer = app
        .session
        .active()
        .and_then(|st| st.active_layer)
        .and_then(|lid| {
            doc.and_then(|d| d.layer(lid)).map(|layer| {
                (lid.0, layer.ignore_camera, crate::panels::timeline_camera::active_layer_content_bounds(layer))
            })
        });
    let selected_frame_range = match &app.ui.timeline.selection {
        TimelineSelection::Drawing(_) | TimelineSelection::Camera(_) => {
            app.ui.timeline.selection.frame_bounds().filter(|(a, b)| b > a)
        }
        _ => None,
    };
    crate::panels::timeline_camera::CameraDropdownState {
        doc,
        tl,
        locks,
        camera_view_active: app.ui.timeline.camera_view_active,
        camera_overlay_visible: app.ui.timeline.camera_overlay_visible,
        camera_edit_on_canvas: app.ui.timeline.camera_edit_on_canvas,
        camera_auto_key: app.ui.timeline.camera_auto_key,
        free_preview: app.ui.timeline.camera_free_preview,
        camera_popup_open,
        active_layer,
        selected_frame_range,
        pose_clipboard: app.ui.timeline.camera_pose_clipboard,
        ghost_frames: app.ui.timeline.camera_ghost_frames,
        drag_to_frame: app.ui.timeline.camera_drag_to_frame,
        pip_monitor: app.ui.timeline.camera_pip_monitor,
        stretch_factor: app.ui.timeline.camera_stretch_factor,
        post_fx_live_preview: app.ui.timeline.post_fx_live_preview.as_ref(),
        camera_fx_live_preview: app.ui.timeline.camera_fx_live_preview.as_ref(),
        default_tangent: app.ui.timeline.camera_graph.default_tangent,
    }
}

pub fn camera_settings_tab_body(app: &mut PhotocraftApp, ui: &mut egui::Ui, tab: usize) {
    let Some((doc, tl, locks)) = app.session.active().and_then(|st| {
        let tl = st.doc.timeline.clone()?;
        let locks = crate::canvas::camera_overlay::active_camera_for_edit(&st.doc)
            .map(|cam| app.session.camera_channel_locks(st.doc.id, cam.id))
            .unwrap_or_default();
        Some((st.doc.clone(), tl, locks))
    }) else {
        ui.weak(tl!("Create a timeline to use Camera Settings."));
        return;
    };
    let t = Tokens::get(ui.ctx());
    let mut cam_rename_buf = app.ui.timeline.camera_rename_buf.clone();
    let mut res = crate::panels::timeline_camera::CameraMenuResult::default();
    let cam_state = build_camera_dropdown_state(app, Some(&doc), &tl, locks, false);
    egui::Frame::NONE.inner_margin(egui::Margin::same(6)).show(ui, |ui| match tab {
        0 => crate::panels::timeline_camera::paint_camera_transform_tab(ui, &t, &cam_state, &mut cam_rename_buf, &mut res),
        1 => crate::panels::timeline_camera::paint_camera_framing_tab(ui, &t, &cam_state, &mut cam_rename_buf, &mut res),
        2 => crate::panels::timeline_camera::paint_camera_shake_tab(ui, &t, &cam_state, &mut cam_rename_buf, &mut res),
        _ => crate::panels::timeline_camera::paint_camera_post_fx_tab(ui, &t, &cam_state, &mut cam_rename_buf, &mut res),
    });
    drop(doc);
    app.ui.timeline.camera_rename_buf = cam_rename_buf;
    let ctx = ui.ctx().clone();
    apply_camera_studio_result(app, &ctx, res);
}

pub fn camera_quick_panel_body(app: &mut PhotocraftApp, ui: &mut egui::Ui) {
    let Some((doc, tl, locks)) = app.session.active().and_then(|st| {
        let tl = st.doc.timeline.clone()?;
        let locks = crate::canvas::camera_overlay::active_camera_for_edit(&st.doc)
            .map(|cam| app.session.camera_channel_locks(st.doc.id, cam.id))
            .unwrap_or_default();
        Some((st.doc.clone(), tl, locks))
    }) else {
        ui.weak(tl!("Create a timeline to use 2D Camera."));
        return;
    };
    let t = Tokens::get(ui.ctx());
    let mut cam_rename_buf = app.ui.timeline.camera_rename_buf.clone();
    let mut res = crate::panels::timeline_camera::CameraMenuResult::default();
    let cam_state = build_camera_dropdown_state(app, Some(&doc), &tl, locks, true);
    egui::Frame::NONE.inner_margin(egui::Margin::same(6)).show(ui, |ui| {
        crate::panels::timeline_camera::paint_camera_full_settings(ui, &t, &cam_state, &mut cam_rename_buf, false, &mut res);
    });
    drop(doc);
    app.ui.timeline.camera_rename_buf = cam_rename_buf;
    let ctx = ui.ctx().clone();
    apply_camera_studio_result(app, &ctx, res);
}

pub fn camera_presets_panel_body(app: &mut PhotocraftApp, ui: &mut egui::Ui) {
    crate::panels::timeline_camera_presets::camera_presets_panel_body(app, ui);
}

pub fn camera_monitor_panel_body(app: &mut PhotocraftApp, ui: &mut egui::Ui) {
    crate::panels::camera_monitor::camera_monitor_panel_body(app, ui);
}

pub fn multiplane_tab_body(app: &mut PhotocraftApp, ui: &mut egui::Ui, tab: usize) {
    crate::panels::multiplane_studio::multiplane_tab_body(app, ui, tab);
}

pub fn anim_fx_tab_body(app: &mut PhotocraftApp, ui: &mut egui::Ui, tab: usize) {
    crate::panels::anim_fx_studio::anim_fx_tab_body(app, ui, tab);
}

pub fn layer_motion_panel_body(app: &mut PhotocraftApp, ui: &mut egui::Ui) {
    crate::panels::layer_motion_panel::layer_motion_panel_body(app, ui);
}

pub fn anim_color_suite_panel_body(app: &mut PhotocraftApp, ui: &mut egui::Ui) {
    let t = Tokens::get(ui.ctx());
    let (doc_cloned, active_id) = match app.session.active() {
        Some(st) => (Some(st.doc.clone()), st.active_layer),
        None => (None, None),
    };
    let selected_frame_count = app.ui.timeline.selection.active_layer_frames(active_id).len();
    let mut anim_out = crate::panels::timeline_anim_tools::AnimToolsCollect::default();
    egui::Frame::NONE.inner_margin(egui::Margin::same(6)).show(ui, |ui| {
        crate::panels::timeline_anim_tools::color_suite_panel_ui(
            ui,
            &t,
            doc_cloned.as_deref(),
            &app.ui.timeline.anim_color,
            selected_frame_count,
            &mut anim_out,
        );
    });
    if anim_out.stop {
        app.ui.timeline.playing = false;
        app.audio_player.stop();
    }
    drop(doc_cloned);
    crate::panels::timeline_anim_tools::apply_anim_tools_collect(app, anim_out);
}

pub fn anim_motion_guides_panel_body(app: &mut PhotocraftApp, ui: &mut egui::Ui) {
    let t = Tokens::get(ui.ctx());
    let tl_cloned = app.session.active().and_then(|st| st.doc.timeline.clone());
    let mut anim_out = crate::panels::timeline_anim_tools::AnimToolsCollect::default();
    egui::Frame::NONE.inner_margin(egui::Margin::same(6)).show(ui, |ui| {
        crate::panels::timeline_anim_tools::motion_guides_panel_ui(
            ui,
            &t,
            tl_cloned.as_ref(),
            &app.ui.timeline.guides,
            &mut anim_out,
        );
    });
    if anim_out.stop {
        app.ui.timeline.playing = false;
        app.audio_player.stop();
    }
    crate::panels::timeline_anim_tools::apply_anim_tools_collect(app, anim_out);
}

pub fn anim_pose_bank_panel_body(app: &mut PhotocraftApp, ui: &mut egui::Ui) {
    let ctx = ui.ctx().clone();
    let t = Tokens::get(&ctx);
    let has_audio = app.session.active().is_some_and(|st| st.doc.audio.is_some());
    let mut anim_3b_out = crate::panels::timeline_anim_3b::Anim3bCollect::default();
    egui::Frame::NONE.inner_margin(egui::Margin::same(6)).show(ui, |ui| {
        crate::panels::timeline_anim_3b::pose_bank_panel_ui(ui, &t, has_audio, &app.ui.timeline.anim_3b, &mut anim_3b_out);
    });
    if anim_3b_out.stop {
        app.ui.timeline.playing = false;
        app.audio_player.stop();
    }
    crate::panels::timeline_anim_3b::apply_anim_3b_collect(app, &ctx, anim_3b_out);
}

pub fn anim_blueprint_panel_body(app: &mut PhotocraftApp, ui: &mut egui::Ui) {
    egui::Frame::NONE.inner_margin(egui::Margin::same(6)).show(ui, |ui| {
        crate::panels::timeline_anim_3b::blueprint_panel_body(app, ui);
    });
}

pub fn audio_studio_panel_body(app: &mut PhotocraftApp, ui: &mut egui::Ui) {
    crate::panels::audio_studio::panel_body(app, ui);
}

fn camera_studio_window(app: &mut PhotocraftApp, ctx: &egui::Context) {
    if let Some(show) = ctx.data(|d| d.get_temp::<Option<bool>>(camera_studio_id()).flatten()) {
        ctx.data_mut(|d| d.insert_temp::<Option<bool>>(camera_studio_id(), None));
        let _ = crate::panel_docking::command(app, "window.panel.cameraStudio", &json!({ "show": show }));
    }
}

fn camera_settings_window(app: &mut PhotocraftApp, ctx: &egui::Context) {
    if let Some(show) = ctx.data(|d| d.get_temp::<Option<bool>>(camera_settings_id()).flatten()) {
        ctx.data_mut(|d| d.insert_temp::<Option<bool>>(camera_settings_id(), None));
        let _ = crate::panel_docking::command(app, "window.panel.cameraSettings", &json!({ "show": show }));
    }
}

fn audio_studio_window(app: &mut PhotocraftApp, ctx: &egui::Context) {
    if let Some(show) = ctx.data(|d| d.get_temp::<Option<bool>>(audio_studio_id()).flatten()) {
        ctx.data_mut(|d| d.insert_temp::<Option<bool>>(audio_studio_id(), None));
        let _ = crate::panel_docking::command(app, "window.panel.audioStudio", &json!({ "show": show }));
    }
}

fn light_table_window(app: &mut PhotocraftApp, ctx: &egui::Context) {
    if !app.ui.timeline.open || !app.ui.timeline.onion.popup_open {
        return;
    }
    let Some((video_layers, cur_frame, duration, slots)) = app.session.active().and_then(|st| {
        let tl = st.doc.timeline.as_ref()?;
        let layers: Vec<(u64, String)> = st
            .doc
            .walk()
            .into_iter()
            .filter_map(|(_, _, l)| l.video.as_ref().map(|_| (l.id.0, l.name.clone())))
            .collect();
        let slots = resolve_light_table_slot_frames(st, tl.current, &app.ui.timeline.onion);
        Some((layers, tl.current, tl.duration, slots))
    }) else {
        return;
    };

    let t = Tokens::get(ctx);
    let mut onion = app.ui.timeline.onion.clone();
    onion.prune_pinned_frames(duration);
    let was_shift_trace_editing = onion.shift_trace_editing;
    let mut eq_last_col = app.ui.timeline.eq_last_col;
    let default_anchor = app
        .ui
        .timeline
        .last_rect
        .map_or_else(|| pos2(24.0, 240.0), |r| pos2(r.left() + 16.0, (r.top() - 280.0).max(24.0)));
    let mut pop = crate::panels::timeline_popup::PinnablePopupState {
        open: onion.popup_open,
        pinned: onion.pinned,
        opened_pass: app.ui.timeline.light_table_opened_pass,
        opened_frame: app.ui.timeline.light_table_opened_frame,
        anchor_rect: app.ui.timeline.light_table_btn_rect,
    };
    let cfg = crate::panels::timeline_popup::PinnablePopupConfig {
        id_salt: "timeline-light-table",
        title: tl!("Light Table"),
        pin_label: tl!("Pin Light Table"),
        close_label: tl!("Close Light Table"),
        fallback_anchor: default_anchor,
        default_width: 364.0,
        suppress_outside_close: onion.shift_trace_editing,
    };
    let mut onion_enabled = onion.enabled;
    let mut hide_on_play = onion.hide_on_play;
    crate::panels::timeline_popup::show_pinnable_toolbar_popup(
        ctx,
        &t,
        &cfg,
        &mut pop,
        |ui| {
            ui.checkbox(&mut onion_enabled, tl!("Enable Light Table"));
            ui.checkbox(&mut hide_on_play, tl!("Hide on Play"));
        },
        |ui| {
            light_table_controls_header(ui, &t, &mut onion);
            ui.separator();
            light_table_colors(ui, &t, &mut onion);
            ui.add_space(4.0);
            light_table_equalizer(ui, &t, &mut onion, &mut eq_last_col, &slots);
            ui.add_space(4.0);
            light_table_pinned_frames(ui, &t, &mut onion, cur_frame);
            ui.separator();
            light_table_shift_trace(ui, &t, &mut onion);
            light_table_layer_mutes(ui, &t, &mut onion, &video_layers);
        },
    );
    onion.enabled = onion_enabled;
    onion.hide_on_play = hide_on_play;
    onion.master_opacity = sanitize_master_opacity(onion.master_opacity);

    onion.shift_offset[0] = sanitize_shift_offset(onion.shift_offset[0]);
    onion.shift_offset[1] = sanitize_shift_offset(onion.shift_offset[1]);
    onion.shift_scale = sanitize_shift_scale(onion.shift_scale);
    if !onion.shift_rotation_deg.is_finite() {
        onion.shift_rotation_deg = 0.0;
    }
    onion.popup_open = pop.open;
    onion.pinned = pop.pinned;
    if !onion.popup_open || !onion.enabled || !onion.shift_trace_enabled {
        onion.shift_trace_editing = false;
    }
    let entered_shift_trace_editing = !was_shift_trace_editing && onion.shift_trace_editing;
    app.ui.timeline.onion = onion;
    if entered_shift_trace_editing {
        clear_layer_motion_canvas_edit(&mut app.ui.timeline);
    }
    app.ui.timeline.eq_last_col = eq_last_col;
}

fn cel_kind_popup_window(app: &mut PhotocraftApp, ctx: &egui::Context) {
    if !app.ui.timeline.open || !app.ui.timeline.cel_kind_popup.open {
        return;
    }
    let Some((active_is_anim, cur, current_kind, targets_json, auto_classify)) = app.session.active().and_then(|st| {
        let tl = st.doc.timeline.as_ref()?;
        let v = st.active_layer.and_then(|id| st.doc.layer(id)).and_then(|l| l.video.as_ref());
        let (is_anim, cur, cur_kind) = match v {
            Some(v) if !v.is_empty() => {
                let c = tl.current.min(v.len() - 1);
                let cid = v.cel_at(c).unwrap_or(CelId::EMPTY);
                let k = (!cid.is_empty()).then(|| v.cel(cid).map_or(CelKind::Key, |cel| cel.kind));
                (true, c, k)
            }
            _ => (false, tl.current, None),
        };
        let t_json = selection_targets_value(&app.ui.timeline.selection, st.active_layer, cur);
        Some((is_anim, cur, cur_kind, t_json, app.session.auto_classify_new_cels))
    }) else {
        return;
    };

    let t = Tokens::get(ctx);
    let mut pop = app.ui.timeline.cel_kind_popup;
    let mut set_kind: Option<&'static str> = None;
    let mut set_auto_cls: Option<bool> = None;
    let mut nav_cmd: Option<&'static str> = None;
    let cfg = crate::panels::timeline_popup::PinnablePopupConfig {
        id_salt: "timeline-cel-kind-popup",
        title: tl!("Cel Kind"),
        pin_label: tl!("Pin Cel Kind"),
        close_label: tl!("Close Cel Kind"),
        fallback_anchor: pos2(180.0, 220.0),
        default_width: 228.0,
        suppress_outside_close: false,
    };
    crate::panels::timeline_popup::show_pinnable_toolbar_popup(
        ctx,
        &t,
        &cfg,
        &mut pop,
        |_| {},
        |ui| {
            ui.add_enabled_ui(active_is_anim, |ui| {
                for (label, kind_id, kind_val) in [
                    (tl!("Key"), "key", CelKind::Key),
                    (tl!("Breakdown"), "breakdown", CelKind::Breakdown),
                    (tl!("In-Between"), "inBetween", CelKind::InBetween),
                ] {
                    ui.horizontal(|ui| {
                        let (sw, _) = ui.allocate_exact_size(vec2(12.0, 12.0), Sense::hover());
                        ui.painter().rect_filled(sw, egui::CornerRadius::from(2.0), kind_fill(&t, kind_val));
                        ui.painter().rect_stroke(sw, egui::CornerRadius::from(2.0), Stroke::new(1.0, t.card_border), StrokeKind::Inside);
                        if ui.selectable_label(current_kind == Some(kind_val), label).clicked() {
                            set_kind = Some(kind_id);
                        }
                    });
                }
            });
            ui.separator();
            let mut auto_cls = auto_classify;
            if ui.checkbox(&mut auto_cls, tl!("Auto-Classify New Drawings")).clicked() {
                set_auto_cls = Some(auto_cls);
            }
            ui.separator();
            ui.horizontal(|ui| {
                if ui.add_enabled(active_is_anim, egui::Button::new(tl!("Previous Key"))).clicked() {
                    nav_cmd = Some("animation.previousKey");
                }
                if ui.add_enabled(active_is_anim, egui::Button::new(tl!("Next Key"))).clicked() {
                    nav_cmd = Some("animation.nextKey");
                }
            });
        },
    );
    let _ = cur;
    if let Some(kind_id) = set_kind {
        app.ui.timeline.playing = false;
        app.audio_player.stop();
        let _ = app.run("animation.cel.setKind", json!({ "targets": targets_json, "kind": kind_id }));
        pop.close_if_unpinned();
    }
    if let Some(enabled) = set_auto_cls {
        let _ = app.run("animation.setAutoClassify", json!({ "enabled": enabled }));
    }
    if let Some(cmd) = nav_cmd {
        app.ui.timeline.playing = false;
        app.audio_player.stop();
        let _ = app.run(cmd, json!({}));
        pop.close_if_unpinned();
    }
    app.ui.timeline.cel_kind_popup = pop;
}

fn run_smart_capture(app: &mut PhotocraftApp, with_background: bool) {
    app.ui.timeline.playing = false;
    app.audio_player.stop();
    let hide_sources = app.ui.timeline.hide_sources;
    let Some((active_is_anim, other_visible_count, other_anim_visible_count)) = app.session.active().map(|st| {
        let active_id = st.active_layer;
        let active_is_anim = active_id.and_then(|id| st.doc.layer(id)).is_some_and(|l| l.video.is_some());
        let mut other_visible = 0usize;
        let mut other_anim_visible = 0usize;
        for (_, _, l) in st.doc.walk() {
            if l.is_group() || !l.visible || Some(l.id) == active_id {
                continue;
            }
            other_visible += 1;
            if l.video.is_some() {
                other_anim_visible += 1;
            }
        }
        (active_is_anim, other_visible, other_anim_visible)
    }) else {
        return;
    };

    let cmd = if with_background {
        if active_is_anim && other_visible_count > 0 { "animation.cel.bake" } else { "animation.layer.fromVisible" }
    } else if active_is_anim && other_anim_visible_count > 0 {
        "animation.cel.bake"
    } else {
        "animation.layer.fromVisible"
    };
    if let Err(e) = app.run(cmd, json!({ "hideSources": hide_sources, "animationOnly": !with_background })) {
        app.ui.status = e;
        app.ui.status_error = true;
    }
}

fn capture_popup_window(app: &mut PhotocraftApp, ctx: &egui::Context) {
    if !app.ui.timeline.open || !app.ui.timeline.capture_popup.open {
        return;
    }
    let Some(active_is_anim) = app.session.active().and_then(|st| {
        st.doc.timeline.as_ref()?;
        Some(st.active_layer.and_then(|id| st.doc.layer(id)).is_some_and(|l| l.video.is_some()))
    }) else {
        return;
    };
    let t = Tokens::get(ctx);
    let mut pop = app.ui.timeline.capture_popup;
    let mut hide_sources = app.ui.timeline.hide_sources;
    let mut quick_cap: Option<bool> = None;
    let mut bake_cmd: Option<&'static str> = None;
    let mut open_playblast = false;
    let cfg = crate::panels::timeline_popup::PinnablePopupConfig {
        id_salt: "timeline-capture-popup",
        title: tl!("Capture"),
        pin_label: tl!("Pin Capture"),
        close_label: tl!("Close Capture"),
        fallback_anchor: pos2(240.0, 220.0),
        default_width: 260.0,
        suppress_outside_close: false,
    };
    crate::panels::timeline_popup::show_pinnable_toolbar_popup(
        ctx,
        &t,
        &cfg,
        &mut pop,
        |_| {},
        |ui| {
            ui.weak(tl!("Click icon: Animation Only (Transparent) | Ctrl+Click: With Background"));
            ui.add_space(4.0);
            if ui.button(tl!("Capture Animation Only (Transparent)")).clicked() {
                quick_cap = Some(false);
            }
            if ui.button(tl!("Capture With Background")).clicked() {
                quick_cap = Some(true);
            }
            ui.separator();
            let rec_btn = ui.add_enabled(active_is_anim, egui::Button::new(tl!("Record Visible into Frame")));
            if !active_is_anim {
                rec_btn.clone().on_disabled_hover_text(tl!("Select an animation layer first, or use Layer from Visible"));
            }
            if rec_btn.clicked() {
                bake_cmd = Some("animation.cel.bake");
            }
            ui.checkbox(&mut hide_sources, tl!("Hide Source Layers"));
            if ui.button(tl!("Layer from Visible")).clicked() {
                bake_cmd = Some("animation.layer.fromVisible");
            }
            ui.separator();
            if ui.button(tl!("Export Playblast...")).clicked() {
                open_playblast = true;
            }
        },
    );
    app.ui.timeline.hide_sources = hide_sources;
    if let Some(with_bg) = quick_cap {
        run_smart_capture(app, with_bg);
        pop.close_if_unpinned();
    } else if let Some(cmd) = bake_cmd {
        app.ui.timeline.playing = false;
        app.audio_player.stop();
        if let Err(e) = app.run(cmd, json!({ "hideSources": hide_sources })) {
            app.ui.status = e;
            app.ui.status_error = true;
        }
        pop.close_if_unpinned();
    } else if open_playblast {
        app.ui.timeline.playing = false;
        app.audio_player.stop();
        let cfg_ffmpeg = app.session.prefs().export.ffmpeg_path.clone();
        app.ui.timeline.playblast_dialog.open_and_sync(&cfg_ffmpeg);
        pop.close_if_unpinned();
    }
    app.ui.timeline.capture_popup = pop;
}

fn pending_audio_drop_window(app: &mut PhotocraftApp, ctx: &egui::Context) {
    let Some(pending) = app.ui.timeline.pending_audio_drop.clone() else { return };
    let t = Tokens::get(ctx);
    let mut choice: Option<&'static str> = None;
    let mut cancel = false;
    let frame = egui::Frame::NONE
        .fill(t.card)
        .stroke(Stroke::new(1.0, t.card_border))
        .corner_radius(egui::CornerRadius::same(t.radius_lg as u8))
        .shadow(egui::Shadow { offset: [0, 10], blur: 28, spread: 0, color: t.shadow })
        .inner_margin(egui::Margin::same(12));
    let anchor = app.ui.timeline.last_rect.map_or_else(|| pos2(180.0, 220.0), |r| pos2(r.center().x - 165.0, (r.top() - 120.0).max(24.0)));
    egui::Window::new(tl!("Drop Audio Files"))
        .id(egui::Id::unique("timeline-audio-drop-chooser"))
        .collapsible(false)
        .resizable(false)
        .frame(frame)
        .default_pos(anchor)
        .show(ctx, |ui| {
            ui.set_min_width(310.0);
            ui.label(RichText::new(format!("Place {} audio files at frame {}:", pending.paths.len(), pending.target_frame + 1)).color(t.text));
            ui.add_space(6.0);
            if crate::widgets::primary_button(ui, tl!("Parallel (separate tracks at target frame)"), 300.0).clicked() {
                choice = Some("parallel");
            }
            ui.add_space(4.0);
            if crate::widgets::secondary_button(ui, tl!("Sequential (end-to-end from target frame)"), 300.0).clicked() {
                choice = Some("sequential");
            }
            ui.add_space(4.0);
            if crate::widgets::secondary_button(ui, tl!("Cancel"), 300.0).clicked() {
                cancel = true;
            }
        });
    if cancel {
        app.ui.timeline.pending_audio_drop = None;
        return;
    }
    if let Some(mode) = choice {
        app.ui.timeline.pending_audio_drop = None;
        let params = json!({
            "paths": pending.paths,
            "mode": mode,
            "at": pending.target_frame,
            "targetTrackId": pending.target_track_id.map(|id| id.0),
        });
        match app.run("animation.audio.importBatch", params) {
            Ok(reply) => {
                if reply.get("pending") != Some(&Value::Bool(true)) {
                    app.ui.timeline.audio_slip_open = true;
                    select_audio_clips_from_reply(app, "animation.audio.importBatch", &reply);
                    sync_timeline_selection_from_app(app);
                }
            }
            Err(e) => {
                app.ui.status = e;
                app.ui.status_error = true;
            }
        }
    }
}

#[derive(Default)]
pub(crate) struct StripActions {
    pub(crate) actions: Vec<(&'static str, Value)>,
    pub(crate) stop: bool,
    pub(crate) scrubbed_frame: Option<usize>,
    pub(crate) scrub_is_drag: bool,
    pub(crate) scrub_after_actions: bool,
    pub(crate) open_marker_editor: Option<Option<u64>>,
    pub(crate) open_seq_import: Option<SequenceImportTarget>,
    pub(crate) open_popover: Option<Option<usize>>,
    pub(crate) toggle_onion_mute: Option<u64>,
    pub(crate) toggle_group_onion_mute: Option<Vec<u64>>,
    pub(crate) toggle_group_collapse: Option<u64>,
    pub(crate) toggle_motion_expand: Option<u64>,
    pub(crate) toggle_single_row_motion_collapsed: bool,
    pub(crate) open_panel_cmds: Vec<(&'static str, bool)>,
    pub(crate) toggle_names_collapsed: bool,
    pub(crate) toggle_link_tracks: bool,
    pub(crate) open_audio_import: bool,
    pub(crate) open_audio_add_track: bool,
    pub(crate) open_audio_import_on_track: Option<AudioTrackId>,
    pub(crate) move_clips_to_new_track: Option<Vec<(u64, f64)>>,
    pub(crate) strip_content_x0: Option<f32>,
    pub(crate) hovered_frame: Option<usize>,
    pub(crate) zoom_scroll_applied: bool,
    pub(crate) scroll_changed_by_user: bool,
    pub(crate) set_sync_zoom_scroll: Option<bool>,
    pub(crate) sync_zoom_reenabled: bool,
    pub(crate) set_camera_auto_key: Option<bool>,
    pub(crate) set_camera_free_preview: Option<(u64, usize, photocraft_doc::CameraPose)>,
    pub(crate) discard_camera_free_preview: bool,
    pub(crate) set_camera_depth_free_preview: Option<(u64, usize, photocraft_doc::CameraDepthPose)>,
    pub(crate) discard_camera_depth_free_preview: bool,
    pub(crate) camera_fit_range: Option<(usize, usize)>,
    pub(crate) camera_save_clip_preset: Option<(u32, u32, String)>,
    pub(crate) open_playblast_selected: Option<(usize, usize)>,
    pub(crate) set_layer_auto_key: Option<bool>,
    pub(crate) set_layer_motion_preview: Option<Option<crate::panels::layer_motion_panel::LayerMotionLivePreview>>,
    pub(crate) set_puppet_live_preview: Option<Option<crate::panels::layer_motion_panel::PuppetLivePreview>>,
    pub(crate) set_post_fx_preview: Option<Option<crate::canvas::camera_overlay::CameraPostFxLivePreview>>,
    pub(crate) open_layer_graph: Option<LayerId>,
    pub(crate) open_live_loop_editor: Option<LayerId>,
}

impl StripActions {
    pub(crate) fn merge_camera(&mut self, c: crate::panels::timeline_camera::CameraMenuResult) {
        if c.stop {
            self.stop = true;
        }
        self.actions.extend(c.actions);
        if c.set_auto_key.is_some() {
            self.set_camera_auto_key = c.set_auto_key;
        }
        if c.set_free_preview.is_some() {
            self.set_camera_free_preview = c.set_free_preview;
        }
        if c.discard_free_preview {
            self.discard_camera_free_preview = true;
        }
        if c.set_depth_free_preview.is_some() {
            self.set_camera_depth_free_preview = c.set_depth_free_preview;
        }
        if c.discard_depth_free_preview {
            self.discard_camera_depth_free_preview = true;
        }
        if c.fit_frame_range.is_some() {
            self.camera_fit_range = c.fit_frame_range;
        }
        if c.save_clip_as_preset.is_some() {
            self.camera_save_clip_preset = c.save_clip_as_preset;
        }
        if c.set_layer_auto_key.is_some() {
            self.set_layer_auto_key = c.set_layer_auto_key;
        }
        if c.set_layer_motion_preview.is_some() {
            self.set_layer_motion_preview = c.set_layer_motion_preview;
        }
        if c.set_puppet_live_preview.is_some() {
            self.set_puppet_live_preview = c.set_puppet_live_preview;
        }
        if c.set_post_fx_preview.is_some() {
            self.set_post_fx_preview = c.set_post_fx_preview;
        }
        if let Some(cf) = c.scrubbed_frame {
            self.scrubbed_frame = Some(cf);
            self.scrub_is_drag = c.scrub_is_drag;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_empty_slot(
    painter: &egui::Painter,
    t: &Tokens,
    strip_rect: Rect,
    p: f32,
    i: usize,
    hidden_override: bool,
    fx_override: Option<bool>,
) {
    let slot_rect = Rect::from_min_size(pos2(strip_rect.left() + i as f32 * p, strip_rect.top()), vec2(p, CELL_H));
    let body_rect = Rect::from_min_size(pos2(slot_rect.left(), slot_rect.top() + SUBHEADER_H), vec2(p, CELL_H - SUBHEADER_H)).shrink2(vec2(1.0, 1.5));
    painter.rect_filled(body_rect, egui::CornerRadius::from(t.radius_sm), empty_slot_fill(t));
    painter.rect_stroke(body_rect, egui::CornerRadius::from(t.radius_sm), Stroke::new(0.5, t.field_border), StrokeKind::Inside);
    if hidden_override {
        paint_hidden_frame_badge(painter, t, body_rect);
    }
    if let Some(fx_on) = fx_override {
        paint_fx_override_badge(painter, t, body_rect, fx_on);
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_drawn_block(
    painter: &egui::Painter,
    t: &Tokens,
    strip_rect: Rect,
    p: f32,
    video: Option<&VideoData>,
    cid: CelId,
    head: usize,
    tail: usize,
    selected_frames: &BTreeSet<usize>,
    active_stretch: Option<(usize, i32)>,
    visual_sel: &mut BTreeSet<usize>,
) {
    let orig_span = tail - head + 1;
    let preview_span = match active_stretch {
        Some((h, delta)) if h == head => (orig_span as i32 + delta).max(1) as usize,
        _ => orig_span,
    };
    let block_x0 = strip_rect.left() + head as f32 * p;
    let block_w = preview_span as f32 * p;
    let block_rect = Rect::from_min_size(pos2(block_x0, strip_rect.top()), vec2(block_w, CELL_H));
    let body_rect = Rect::from_min_size(pos2(block_x0, strip_rect.top() + SUBHEADER_H), vec2(block_w, CELL_H - SUBHEADER_H)).shrink2(vec2(1.0, 1.5));

    let kind = video.and_then(|v| v.cel(cid)).map_or(CelKind::Key, |c| c.kind);
    let has_drawing = is_drawn_cel(video, cid);
    if (head..=tail).any(|f| selected_frames.contains(&f)) {
        visual_sel.extend(head..=tail);
    }

    let (body_fill, fg_col, border_col) = if has_drawing {
        (kind_fill(t, kind), t.primary_text, t.card_border)
    } else {
        (empty_slot_fill(t), t.text_dim, t.field_border)
    };
    painter.rect_filled(body_rect, egui::CornerRadius::from(t.radius_sm), body_fill);
    painter.rect_stroke(body_rect, egui::CornerRadius::from(t.radius_sm), Stroke::new(1.0, border_col), StrokeKind::Inside);

    if let Some(vid) = video {
        for f in head..=tail {
            let ov = vid.overrides.at(f);
            let is_hidden = ov.and_then(|o| o.visible) == Some(false);
            let fx_ov = ov.and_then(|o| o.fx_enabled);
            if is_hidden || fx_ov.is_some() {
                let slot_body = Rect::from_min_max(
                    pos2(strip_rect.left() + f as f32 * p + 1.0, body_rect.top()),
                    pos2(strip_rect.left() + (f + 1) as f32 * p - 1.0, body_rect.bottom()),
                );
                if is_hidden {
                    paint_hidden_frame_badge(painter, t, slot_body);
                }
                if let Some(fx_on) = fx_ov {
                    paint_fx_override_badge(painter, t, slot_body, fx_on);
                }
            }
        }
    }

    if body_rect.width() >= 34.0 {
        let label_text = if preview_span > 1 && body_rect.width() >= 48.0 {
            format!("#{} ({}f)", cid.0, preview_span)
        } else {
            format!("#{}", cid.0)
        };
        let text_clip = body_rect.shrink2(vec2(4.0, 1.0));
        let clipped_painter = painter.with_clip_rect(text_clip);
        clipped_painter.text(
            pos2(text_clip.left(), text_clip.center().y),
            egui::Align2::LEFT_CENTER,
            label_text,
            egui::FontId::monospace(10.0),
            fg_col,
        );
    } else if body_rect.width() >= 8.0 {
        painter.circle_filled(body_rect.center(), 2.8, fg_col);
    }

    // Bottom-right geometric self-stretch corner grip (never Unicode glyph!).
    if p >= 14.0 && block_rect.width() >= 12.0 {
        let gx1 = body_rect.right() - 2.0;
        let gx0 = (gx1 - 6.0).max(body_rect.left() + 2.0);
        let gy1 = body_rect.bottom() - 2.0;
        let gy0 = (gy1 - 6.0).max(body_rect.top() + 2.0);
        painter.add(egui::Shape::convex_polygon(vec![pos2(gx1, gy0), pos2(gx1, gy1), pos2(gx0, gy1)], fg_col, Stroke::NONE));
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_strip_body_zoomed_out(
    painter: &egui::Painter,
    t: &Tokens,
    strip_rect: Rect,
    vis: Rect,
    p: f32,
    fps: f32,
    cur: usize,
    first_vis: usize,
    last_vis: usize,
    draw_start: usize,
    draw_end: usize,
    v: Option<&VideoData>,
    selected_frames: &BTreeSet<usize>,
    strip_drag: Option<StripDrag>,
) {
    let clipped = vis.intersect(strip_rect);
    if clipped.width() <= 0.0 {
        return;
    }
    let body_vis = Rect::from_min_max(pos2(clipped.left(), strip_rect.top() + SUBHEADER_H + 1.5), pos2(clipped.right(), strip_rect.bottom() - 1.5));
    let grid_rect = Rect::from_min_max(pos2(body_vis.left(), body_vis.top()), pos2(vis.right().max(body_vis.right()), body_vis.bottom()));
    painter.rect_filled(body_vis, egui::CornerRadius::from(t.radius_sm), empty_slot_fill(t));
    painter.rect_stroke(body_vis, egui::CornerRadius::from(t.radius_sm), Stroke::new(0.5, t.field_border), StrokeKind::Inside);
    crate::panels::timeline_ruler::paint_adaptive_grid(painter, t, grid_rect, strip_rect.left(), p, fps, first_vis..=last_vis);
    if let Some(video) = v {
        paint_coalesced_cel_blocks(painter, t, strip_rect.left(), body_vis.top(), body_vis.bottom(), p, video, draw_start, draw_end, true);
    }
    paint_selection_runs(
        painter,
        t,
        strip_rect.left(),
        body_vis.top(),
        body_vis.bottom(),
        p,
        draw_start,
        draw_end,
        selected_frames,
    );
    if (draw_start..=draw_end).contains(&cur) {
        let ph_x = strip_rect.left() + (cur as f32 + 0.5) * p;
        painter.line_segment([pos2(ph_x, strip_rect.top()), pos2(ph_x, strip_rect.bottom())], Stroke::new(1.5, playhead_color(t)));
    }
    if let Some(StripDrag::MoveSelection { delta, .. }) = strip_drag {
        paint_move_ghosts(painter, t, strip_rect.left(), [body_vis.top(), body_vis.bottom()], p, selected_frames, delta);
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_strip_visuals(
    painter: &egui::Painter,
    t: &Tokens,
    strip_rect: Rect,
    vis: Rect,
    p: f32,
    fps: f32,
    len: usize,
    cur: usize,
    work_start: usize,
    work_end: usize,
    first_vis: usize,
    last_vis: usize,
    draw_start: usize,
    draw_end: usize,
    v: Option<&VideoData>,
    selected_frames: &BTreeSet<usize>,
    strip_drag: Option<StripDrag>,
    cache_runs: &[crate::panels::timeline_ruler::CacheBarRun],
) {
    let ruler_vis_x0 = vis.left().max(strip_rect.left());
    let ruler_vis_x1 = vis.right().max(ruler_vis_x0 + 1.0);
    let ruler_rect = Rect::from_min_max(pos2(ruler_vis_x0, strip_rect.top()), pos2(ruler_vis_x1, strip_rect.top() + SUBHEADER_H));
    crate::panels::timeline_ruler::paint_adaptive_ruler(
        painter,
        t,
        &crate::panels::timeline_ruler::RulerPaintParams {
            ruler_rect,
            content_x0: strip_rect.left(),
            p,
            fps,
            len,
            cur,
            work_start,
            work_end,
            draw_playhead_head: false,
        },
    );
    crate::panels::timeline_ruler::paint_ruler_cache_bar(painter, ruler_rect, strip_rect.left(), p, cache_runs);

    if p < 4.0 {
        paint_strip_body_zoomed_out(painter, t, strip_rect, vis, p, fps, cur, first_vis, last_vis, draw_start, draw_end, v, selected_frames, strip_drag);
        return;
    }

    let active_stretch = match strip_drag {
        Some(StripDrag::Stretch { head, delta, .. }) => Some((head, delta)),
        _ => None,
    };

    let loop_active = v.is_some_and(|video| video.live_loop.is_active());
    let mut visual_sel = BTreeSet::new();
    let mut i = draw_start;
    while i <= draw_end {
        if loop_active
            && let Some(video) = v
        {
            let resolved = video.resolve_frame(i);
            if !matches!(resolved, photocraft_doc::ResolvedVideoFrame::Direct(_)) {
                let cell_x0 = strip_rect.left() + i as f32 * p;
                let body_rect = Rect::from_min_size(pos2(cell_x0, strip_rect.top() + SUBHEADER_H), vec2(p, CELL_H - SUBHEADER_H)).shrink2(vec2(1.0, 1.5));
                paint_loop_echo_cell(painter, t, video, body_rect, cell_x0, p, resolved, true);
                if selected_frames.contains(&i) {
                    visual_sel.insert(i);
                }
                i += 1;
                continue;
            }
        }
        let src_idx = if loop_active
            && let Some(video) = v
            && let photocraft_doc::ResolvedVideoFrame::Direct(s) = video.resolve_frame(i)
        {
            s
        } else {
            i
        };
        let cid = v.and_then(|video| video.cel_at(src_idx)).unwrap_or(CelId::EMPTY);
        if cid.is_empty() {
            let sel = selected_frames.contains(&i);
            let ov = v.and_then(|video| video.overrides.at(src_idx));
            let hidden = ov.and_then(|o| o.visible) == Some(false);
            let fx_ov = ov.and_then(|o| o.fx_enabled);
            paint_empty_slot(painter, t, strip_rect, p, i, hidden, fx_ov);
            if sel {
                visual_sel.insert(i);
            }
            i += 1;
        } else {
            let head = i;
            let tail = v.map_or(i, |video| direct_cel_run_tail(video, cid, i, draw_end, loop_active));
            paint_drawn_block(painter, t, strip_rect, p, v, cid, head, tail, selected_frames, active_stretch, &mut visual_sel);
            i = tail + 1;
        }
    }

    paint_selection_runs(
        painter,
        t,
        strip_rect.left(),
        strip_rect.top() + SUBHEADER_H + 1.5,
        strip_rect.bottom() - 1.5,
        p,
        draw_start,
        draw_end,
        &visual_sel,
    );

    if (draw_start..=draw_end).contains(&cur) {
        let cur_rect = Rect::from_min_size(pos2(strip_rect.left() + cur as f32 * p, strip_rect.top()), vec2(p, CELL_H)).shrink2(vec2(0.5, 0.5));
        painter.rect_stroke(cur_rect, egui::CornerRadius::from(t.radius_sm), Stroke::new(1.5, t.text), StrokeKind::Inside);
    }

    if let Some(StripDrag::MoveSelection { delta, .. }) = strip_drag {
        paint_move_ghosts(
            painter,
            t,
            strip_rect.left(),
            [strip_rect.top() + SUBHEADER_H + 1.5, strip_rect.bottom() - 1.5],
            p,
            selected_frames,
            delta,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn start_cell_drag(
    ui: &egui::Ui,
    cell_rect: Rect,
    grip_rect: Rect,
    p: f32,
    layer_id: LayerId,
    at: usize,
    cur: usize,
    cid: CelId,
    v: Option<&VideoData>,
    is_block_tail: bool,
    allow_subheader_scrub: bool,
    selection: &mut TimelineSelection,
    selection_anchor: &mut Option<SelectionAnchor>,
    drag_base: &mut Option<TimelineSelection>,
    strip_drag: &mut Option<StripDrag>,
) {
    let press_pos = ui.input(|i| i.pointer.press_origin().or_else(|| i.pointer.interact_pos())).unwrap_or(cell_rect.center());
    let (mods, middle_down) = ui.input(|i| (i.modifiers, i.pointer.button_down(egui::PointerButton::Middle)));
    if allow_subheader_scrub && press_pos.y < cell_rect.top() + SUBHEADER_H && !middle_down {
        *strip_drag = Some(StripDrag::Scrub);
    } else if is_block_tail && p >= 8.0 && grip_rect.contains(press_pos) && !middle_down {
        let mut head = at;
        if let Some(video) = v {
            while head > 0 && video.cel_at(head - 1) == Some(cid) {
                head -= 1;
            }
        }
        *strip_drag = Some(StripDrag::Stretch { head, start_x: press_pos.x, delta: 0 });
    } else if mods.shift && !middle_down {
        let anchor = selection_anchor.unwrap_or(SelectionAnchor { layer: layer_id, frame: cur });
        *selection_anchor = Some(anchor);
        let additive = mods.ctrl || mods.command;
        *drag_base = additive.then(|| selection.clone());
        *strip_drag = Some(StripDrag::RangeSelect { anchor_layer: anchor.layer, anchor_frame: anchor.frame, additive });
    } else if v.is_some() && middle_down {
        if middle_down && !selection.contains_drawing(layer_id, at) {
            selection.set_single_drawing(layer_id, at);
            *selection_anchor = Some(SelectionAnchor { layer: layer_id, frame: at });
        }
        *strip_drag = Some(StripDrag::MoveSelection { grab_layer: layer_id, grab_frame: at, delta: 0, target_layer: None });
    } else {
        *strip_drag = Some(StripDrag::Scrub);
    }
}

#[derive(Clone, Copy)]
pub(crate) struct ScrubDragState {
    pub vis_left: f32,
    pub vis_right: f32,
    pub max_scroll_x: f32,
    pub target: Option<usize>,
    pub edge_scroll_x: Option<f32>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn update_cell_drag(
    ui: &egui::Ui,
    cell_rect: Rect,
    strip_rect: Rect,
    p: f32,
    len: usize,
    layer_id: LayerId,
    selection: &mut TimelineSelection,
    drag_base: Option<&TimelineSelection>,
    strip_drag: &mut Option<StripDrag>,
    scrub: &mut ScrubDragState,
) {
    let pos = ui.input(|i| i.pointer.interact_pos().or_else(|| i.pointer.latest_pos())).unwrap_or(cell_rect.center());
    let hovered = (((pos.x - strip_rect.left()) / p).floor() as isize).clamp(0, (len - 1) as isize) as usize;
    match strip_drag {
        Some(StripDrag::Scrub) => {
            let scroll_x = (scrub.vis_left - strip_rect.left()).max(0.0);
            let dt = ui.input(|i| i.unstable_dt);
            let (target, edge_sx) = crate::panels::timeline_ruler::scrub_frame_with_edge_scroll(
                crate::panels::timeline_ruler::ScrubEdgeParams {
                    pointer_x: pos.x,
                    vis_left: scrub.vis_left,
                    vis_right: scrub.vis_right,
                    scroll_x,
                    max_scroll_x: scrub.max_scroll_x,
                    pitch: p,
                    duration: len,
                    dt,
                },
            );
            scrub.target = Some(target);
            if let Some(esx) = edge_sx {
                scrub.edge_scroll_x = Some(esx);
            }
        }
        Some(StripDrag::Stretch { start_x, delta, .. }) => {
            ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
            *delta = ((pos.x - *start_x) / p).round() as i32;
        }
        Some(StripDrag::RangeSelect { anchor_frame, additive, .. }) => {
            let lo = (*anchor_frame).min(hovered);
            let hi = (*anchor_frame).max(hovered);
            if *additive {
                if let Some(base) = drag_base {
                    *selection = base.clone();
                }
                selection.add_drawing_range(&[layer_id], lo, hi);
            } else {
                selection.set_drawing_range(&[layer_id], lo, hi);
            }
        }
        Some(StripDrag::MoveSelection { grab_frame, delta, .. }) => {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
            let min_f = selection.frame_bounds().map_or(*grab_frame, |(lo, _)| lo);
            let raw = hovered as i32 - *grab_frame as i32;
            *delta = raw.max(-(min_f as i32));
        }
        Some(StripDrag::PreCompOffset { .. }) | None => {}
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn finish_or_click_cell(
    ui: &egui::Ui,
    resp: &egui::Response,
    strip_rect: Rect,
    p: f32,
    len: usize,
    layer_id: LayerId,
    at: usize,
    cur: usize,
    selection: &mut TimelineSelection,
    selection_anchor: &mut Option<SelectionAnchor>,
    drag_base: &mut Option<TimelineSelection>,
    strip_drag: &mut Option<StripDrag>,
    context_frame: &mut Option<usize>,
    allow_alt_popover: bool,
    link_tracks: bool,
    scrub: &ScrubDragState,
    motion_ui: &mut crate::panels::timeline_motion_row::MotionRowUiState<'_>,
    out: &mut StripActions,
) {
    if resp.drag_stopped() {
        *drag_base = None;
        if let Some(finished) = strip_drag.take() {
            match finished {
                StripDrag::Scrub => {
                    let target = resp
                        .interact_pointer_pos()
                        .or_else(|| ui.input(|i| i.pointer.interact_pos().or_else(|| i.pointer.latest_pos())))
                        .map_or(cur, |pos| {
                            let clamped_x = pos.x.clamp(scrub.vis_left, scrub.vis_right);
                            (((clamped_x - strip_rect.left()) / p).floor() as isize)
                                .clamp(0, (len.saturating_sub(1)) as isize) as usize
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
                StripDrag::MoveSelection { delta, .. } if delta != 0 => {
                    out.stop = true;
                    let mode = if ui.input(|i| i.modifiers.alt) { "swap" } else { "insert" };
                    let targets = selection_targets_value(selection, Some(layer_id), at);
                    shift_selection_frames(selection, delta);
                    out.actions.push(("animation.range.move", json!({ "targets": targets, "delta": delta, "mode": mode })));
                }
                _ => {}
            }
        }
    }
    if resp.clicked() {
        *motion_ui.selected_keys = None;
        let mods = ui.input(|i| i.modifiers);
        if allow_alt_popover && mods.alt {
            out.stop = true;
            out.open_popover = Some(Some(at));
        } else if mods.shift && (mods.command || mods.ctrl) {
            let anchor = selection_anchor.unwrap_or(SelectionAnchor { layer: layer_id, frame: cur });
            *selection_anchor = Some(anchor);
            selection.add_drawing_range(&[layer_id], anchor.frame.min(at), anchor.frame.max(at));
        } else if mods.shift {
            let anchor = selection_anchor.unwrap_or(SelectionAnchor { layer: layer_id, frame: cur });
            *selection_anchor = Some(anchor);
            selection.set_drawing_range(&[layer_id], anchor.frame.min(at), anchor.frame.max(at));
        } else if mods.command || mods.ctrl {
            selection.toggle_drawing(layer_id, at);
            *selection_anchor = Some(SelectionAnchor { layer: layer_id, frame: at });
        } else {
            selection.set_single_drawing(layer_id, at);
            *selection_anchor = Some(SelectionAnchor { layer: layer_id, frame: at });
            out.stop = true;
            out.scrubbed_frame = Some(at);
            out.scrub_is_drag = false;
            out.actions.push(("timeline.setFrame", json!({ "frame": at })));
        }
    }
    if resp.secondary_clicked() {
        if !selection.contains_drawing(layer_id, at) {
            selection.set_single_drawing(layer_id, at);
            *selection_anchor = Some(SelectionAnchor { layer: layer_id, frame: at });
        }
        *context_frame = Some(at);
    }
}

fn cell_menu_clipboard_items(ui: &mut egui::Ui, ctx_at: usize, targets: &Value, has_clip: bool, out: &mut StripActions) {
    if ui.button(tl!("Copy Frames")).clicked() {
        out.actions.push(("animation.cel.copy", json!({ "targets": targets })));
        ui.close();
    }
    if ui.button(tl!("Cut Frames")).clicked() {
        out.stop = true;
        out.actions.push(("animation.cel.cut", json!({ "targets": targets })));
        ui.close();
    }
    if ui.add_enabled(has_clip, egui::Button::new(tl!("Paste Frames (Insert)"))).clicked() {
        out.stop = true;
        out.actions.push(("animation.cel.paste", json!({ "at": ctx_at, "mode": "insert" })));
        ui.close();
    }
    if ui.add_enabled(has_clip, egui::Button::new(tl!("Paste Frames (Replace)"))).clicked() {
        out.stop = true;
        out.actions.push(("animation.cel.paste", json!({ "at": ctx_at, "mode": "replace" })));
        ui.close();
    }
}

#[allow(clippy::too_many_arguments)]
fn cell_menu_timing_items(
    ui: &mut egui::Ui,
    ctx_at: usize,
    targets: &Value,
    can_range: bool,
    can_cycle: bool,
    r_from: usize,
    r_to: usize,
    link_tracks: bool,
    out: &mut StripActions,
) {
    ui.menu_button(tl!("Duplicate"), |ui| {
        if ui.button(tl!("Duplicate In-Place")).clicked() {
            out.stop = true;
            out.actions.push(("animation.duplicateCel", json!({ "targets": targets, "mode": "inPlace" })));
            ui.close();
        }
        if ui.button(tl!("Duplicate as Block")).clicked() {
            out.stop = true;
            out.actions.push(("animation.duplicateCel", json!({ "targets": targets, "mode": "block" })));
            ui.close();
        }
    });
    ui.menu_button(tl!("Set Kind"), |ui| {
        for (label, kind_id) in [(tl!("Key"), "key"), (tl!("Breakdown"), "breakdown"), (tl!("In-Between"), "inBetween")] {
            if ui.button(label).clicked() {
                out.stop = true;
                out.actions.push(("animation.cel.setKind", json!({ "targets": targets, "kind": kind_id })));
                ui.close();
            }
        }
    });
    if ui.button(tl!("Hold Selected (+Step)")).clicked() {
        out.stop = true;
        out.actions.push(("animation.hold", json!({ "targets": targets, "useStep": true, "linked": link_tracks })));
        ui.close();
    }
    if ui.button(tl!("Reduce Selected (-Step)")).clicked() {
        out.stop = true;
        out.actions.push(("animation.reduceHold", json!({ "targets": targets, "useStep": true, "linked": link_tracks })));
        ui.close();
    }
    if ui.button(tl!("Unlink Selected Cel(s)")).clicked() {
        out.stop = true;
        out.actions.push(("animation.unlinkCel", json!({ "targets": targets })));
        ui.close();
    }
    if ui.add_enabled(can_range, egui::Button::new(tl!("Reverse Selected Frames"))).clicked() {
        out.stop = true;
        out.actions.push(("animation.range.reverse", json!({ "from": r_from, "to": r_to })));
        ui.close();
    }
    ui.add_enabled_ui(can_cycle, |ui| {
        ui.menu_button(tl!("Cycle / Repeat"), |ui| {
            ui.menu_button(tl!("Selected Frames Only (No Gaps)"), |ui| {
                for count in [2usize, 3, 4] {
                    if ui.button(format!("Repeat x{count}")).clicked() {
                        out.stop = true;
                        out.actions.push(("animation.range.cycle", json!({ "targets": targets, "count": count, "mode": "selectedOnly" })));
                        ui.close();
                    }
                }
            });
            ui.menu_button(tl!("Full Range (With Gaps)"), |ui| {
                for count in [2usize, 3, 4] {
                    if ui.button(format!("Repeat x{count}")).clicked() {
                        out.stop = true;
                        out.actions.push(("animation.range.cycle", json!({ "targets": targets, "count": count, "mode": "fullRange" })));
                        ui.close();
                    }
                }
            });
        });
    });
    let _ = ctx_at;
}

/// Adds the `Live Loop` submenu for a video layer in cell or stack-layer context menus.
pub(crate) fn show_live_loop_submenu(
    ui: &mut egui::Ui,
    layer_id: LayerId,
    video: &VideoData,
    selected_range: Option<(usize, usize)>,
    out: &mut StripActions,
) {
    ui.menu_button(tl!("Live Loop"), |ui| {
        ui.set_min_width(195.0);
        if ui.button(tl!("Off")).clicked() {
            out.stop = true;
            out.actions.push(("animation.loop.set", json!({ "layer": layer_id.0, "mode": "off" })));
            ui.close();
        }
        let drawn = video.drawn_frame_span();
        if let Some((from, to)) = selected_range {
            if ui.button(tl!("Loop (Selected Range)")).clicked() {
                out.stop = true;
                out.actions.push(("animation.loop.set", json!({ "layer": layer_id.0, "mode": "loop", "from": from, "to": to })));
                ui.close();
            }
            if ui.button(tl!("Ping-Pong (Selected Range)")).clicked() {
                out.stop = true;
                out.actions.push(("animation.loop.set", json!({ "layer": layer_id.0, "mode": "pingPong", "from": from, "to": to })));
                ui.close();
            }
        }
        if ui.button(tl!("Loop (Drawn Range)")).clicked() {
            out.stop = true;
            let payload = match drawn {
                Some((df, dt)) => json!({ "layer": layer_id.0, "mode": "loop", "from": df, "to": dt }),
                None => json!({ "layer": layer_id.0, "mode": "loop" }),
            };
            out.actions.push(("animation.loop.set", payload));
            ui.close();
        }
        if ui.button(tl!("Ping-Pong (Drawn Range)")).clicked() {
            out.stop = true;
            let payload = match drawn {
                Some((df, dt)) => json!({ "layer": layer_id.0, "mode": "pingPong", "from": df, "to": dt }),
                None => json!({ "layer": layer_id.0, "mode": "pingPong" }),
            };
            out.actions.push(("animation.loop.set", payload));
            ui.close();
        }
        ui.separator();
        if ui.button(tl!("Configure Live Loop...")).clicked() {
            out.stop = true;
            out.open_live_loop_editor = Some(layer_id);
            ui.close();
        }
        if ui
            .add_enabled(video.live_loop.is_active(), egui::Button::new(tl!("Bake Loop to Frames")))
            .clicked()
        {
            out.stop = true;
            out.actions.push(("animation.loop.bake", json!({ "layer": layer_id.0 })));
            ui.close();
        }
    });
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn show_cell_context_menu(
    resp: &egui::Response,
    len: usize,
    ctx_at: usize,
    work_cropped: bool,
    selection: &TimelineSelection,
    layer_id: Option<LayerId>,
    layer: Option<&photocraft_doc::Layer>,
    layer_locked: bool,
    video: Option<&VideoData>,
    sel_sorted: &[usize],
    has_clip: bool,
    can_range: bool,
    r_from: usize,
    r_to: usize,
    link_tracks: bool,
    has_anim_fx: bool,
    out: &mut StripActions,
) {
    resp.context_menu(|ui| {
        let menu_frames = if sel_sorted.is_empty() { vec![ctx_at] } else { sel_sorted.to_vec() };
        let targets_json = selection_targets_value(selection, layer_id, ctx_at);
        let multi_layer_merge = selection_multi_layer_range(selection);
        let can_cycle = !menu_frames.is_empty();
        ui.set_min_width(225.0);
        cell_menu_clipboard_items(ui, ctx_at, &targets_json, has_clip, out);
        ui.separator();
        let loop_from = menu_frames.first().copied().unwrap_or(ctx_at);
        let loop_to = menu_frames.last().copied().unwrap_or(ctx_at);
        if ui.button(tl!("Loop Selected Frames (Set Work Area)")).clicked() {
            out.actions.push(("timeline.setProps", json!({ "workStart": loop_from, "workEnd": (loop_to + 1).min(len) })));
            ui.close();
        }
        if work_cropped && ui.button(tl!("Reset Loop Range")).clicked() {
            out.actions.push(("timeline.setProps", json!({ "workStart": 0, "workEnd": len })));
            ui.close();
        }
        if let (Some(lid), Some(vid)) = (layer_id, video) {
            let sel_range = (sel_sorted.len() >= 2).then_some((loop_from, loop_to));
            show_live_loop_submenu(ui, lid, vid, sel_range, out);
        }
        if let Some(l) = layer {
            crate::panels::timeline_motion_row::show_repeat_keyframes_submenu(ui, l, layer_locked, out);
        }
        let (sel_from, sel_to) = selection.frame_bounds().unwrap_or((loop_from, loop_to));
        if ui.button(tl!("Export Selected Frames (Playblast)...")).clicked() {
            out.stop = true;
            out.open_playblast_selected = Some((sel_from, sel_to));
            ui.close();
        }
        ui.separator();
        cell_menu_timing_items(ui, ctx_at, &targets_json, can_range, can_cycle, r_from, r_to, link_tracks, out);
        ui.separator();
        if ui.button(tl!("Hide / Unhide Selected Frame(s)")).clicked() {
            out.stop = true;
            out.actions.push(("animation.frame.toggleVisible", json!({ "targets": targets_json })));
            ui.close();
        }
        if has_anim_fx && ui.button(tl!("Toggle Anim FX on Selected Frame(s)")).clicked() {
            out.stop = true;
            out.actions.push(("animation.fx.frame.setEnabled", json!({ "targets": targets_json })));
            ui.close();
        }
        if let Some((merge_layers, merge_frames)) = &multi_layer_merge
            && ui.button(tl!("Merge Selected Range")).clicked()
        {
            out.stop = true;
            out.actions.push(("animation.layers.merge", json!({ "layers": merge_layers, "frames": merge_frames, "keepOriginals": false })));
            ui.close();
        }
        ui.separator();
        if ui.button(tl!("Insert Blank Frame After")).clicked() {
            out.stop = true;
            out.actions.push(("animation.frame.insert", json!({ "at": ctx_at, "count": 1, "before": false, "linked": link_tracks })));
            ui.close();
        }
        if ui.button(tl!("Insert Blank Frame Before")).clicked() {
            out.stop = true;
            out.actions.push(("animation.frame.insert", json!({ "at": ctx_at, "count": 1, "before": true, "linked": link_tracks })));
            ui.close();
        }
        if ui.button(tl!("Clear Cel Drawing")).clicked() {
            out.stop = true;
            out.actions.push(("animation.deleteCel", json!({ "targets": targets_json })));
            ui.close();
        }
        if ui.add_enabled(len > 1, egui::Button::new(tl!("Delete Frame Slot(s)"))).clicked() {
            out.stop = true;
            out.actions.push(("animation.frame.delete", json!({ "targets": targets_json, "linked": link_tracks })));
            ui.close();
        }
    });
}

pub(crate) fn expand_draw_bounds(v: Option<&VideoData>, first_vis: usize, last_vis: usize, len: usize) -> (usize, usize) {
    let mut draw_start = first_vis;
    if let Some(video) = v
        && let Some(cid) = video.cel_at(draw_start).filter(|c| !c.is_empty())
    {
        while draw_start > 0 && video.cel_at(draw_start - 1) == Some(cid) {
            draw_start -= 1;
        }
    }
    let mut draw_end = last_vis;
    if let Some(video) = v
        && let Some(cid) = video.cel_at(draw_end).filter(|c| !c.is_empty())
    {
        while draw_end + 1 < len && video.cel_at(draw_end + 1) == Some(cid) {
            draw_end += 1;
        }
    }
    (draw_start, draw_end)
}

fn handle_pose_bank_cell_drop(ui: &egui::Ui, t: &Tokens, cell_rect: Rect, resp: &egui::Response, at: usize, out: &mut StripActions) {
    if resp.dnd_hover_payload::<crate::panels::timeline_anim_3b::PoseBankDrag>().is_some() {
        ui.painter().rect_stroke(cell_rect.shrink(1.0), egui::CornerRadius::from(3.0), Stroke::new(2.0, t.accent), StrokeKind::Inside);
    }
    if let Some(drag) = resp.dnd_release_payload::<crate::panels::timeline_anim_3b::PoseBankDrag>() {
        out.stop = true;
        out.actions.push(("animation.bank.applySwatch", json!({ "id": drag.id, "frame": at })));
    }
}

#[allow(clippy::too_many_arguments)]
fn interact_strip_zoomed_out(
    app: &PhotocraftApp,
    ui: &mut egui::Ui,
    strip_rect: Rect,
    vis_strip: Rect,
    p: f32,
    len: usize,
    cur: usize,
    layer_id: LayerId,
    v: Option<&VideoData>,
    work_cropped: bool,
    has_clip: bool,
    row_sel: &BTreeSet<usize>,
    selection: &mut TimelineSelection,
    selection_anchor: &mut Option<SelectionAnchor>,
    drag_base: &mut Option<TimelineSelection>,
    strip_drag: &mut Option<StripDrag>,
    context_frame: &mut Option<usize>,
    scrub: &mut ScrubDragState,
    motion_ui: &mut crate::panels::timeline_motion_row::MotionRowUiState<'_>,
    out: &mut StripActions,
) {
    if vis_strip.width() <= 0.0 {
        return;
    }
    let resp = ui.interact(vis_strip, ui.make_persistent_id("tl-strip-zoomed-out"), Sense::click_and_drag());
    let ptr = resp
        .interact_pointer_pos()
        .or_else(|| ui.input(|i| i.pointer.press_origin().or_else(|| i.pointer.interact_pos().or_else(|| i.pointer.latest_pos()))));
    let frame_at = |pos: egui::Pos2| (((pos.x - strip_rect.left()) / p).floor() as isize).clamp(0, (len - 1) as isize) as usize;
    let at = ptr.map_or(cur, frame_at);
    if resp.drag_started() {
        let cell_rect = Rect::from_min_size(pos2(strip_rect.left() + at as f32 * p, strip_rect.top()), vec2(p.max(1.0), CELL_H));
        let cid = v.and_then(|video| video.cel_at(at)).unwrap_or(CelId::EMPTY);
        start_cell_drag(ui, cell_rect, cell_rect, p, layer_id, at, cur, cid, v, false, true, selection, selection_anchor, drag_base, strip_drag);
    }
    if resp.dragged() {
        if matches!(*strip_drag, Some(StripDrag::Scrub)) && app.ui.timeline.playing {
            out.stop = true;
        }
        let cell_rect = Rect::from_min_size(pos2(strip_rect.left() + at as f32 * p, strip_rect.top()), vec2(p.max(1.0), CELL_H));
        update_cell_drag(ui, cell_rect, strip_rect, p, len, layer_id, selection, drag_base.as_ref(), strip_drag, scrub);
    }
    finish_or_click_cell(
        ui,
        &resp,
        strip_rect,
        p,
        len,
        layer_id,
        at,
        cur,
        selection,
        selection_anchor,
        drag_base,
        strip_drag,
        context_frame,
        false,
        app.ui.timeline.link_tracks,
        scrub,
        motion_ui,
        out,
    );
    let layer_ref = app.session.active().and_then(|s| s.doc.layer(layer_id));
    let layer_locked = app.session.active().is_some_and(|s| {
        let locks = s.doc.effective_locks(layer_id);
        locks.all || locks.pixels
    });
    let is_keyed = layer_ref.is_some_and(layer_is_keyframed_non_video);
    if v.is_some() || is_keyed {
        let sel_sorted: Vec<usize> = row_sel.iter().copied().collect();
        let ctx_at = context_frame.unwrap_or(at);
        let has_anim_fx = layer_ref.is_some_and(|l| l.anim_fx.is_some());
        show_cell_context_menu(
            &resp,
            len,
            ctx_at,
            work_cropped,
            selection,
            Some(layer_id),
            layer_ref,
            layer_locked,
            v,
            &sel_sorted,
            has_clip,
            is_contiguous(row_sel) && row_sel.len() >= 2,
            row_sel.first().copied().unwrap_or(ctx_at),
            row_sel.last().copied().unwrap_or(ctx_at),
            app.ui.timeline.link_tracks,
            has_anim_fx,
            out,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_strip_row_hover(
    ui: &egui::Ui,
    resp: egui::Response,
    doc_opt: Option<&Document>,
    strip_rect: Rect,
    p: f32,
    len: usize,
    cur: usize,
    v: Option<&VideoData>,
) -> egui::Response {
    if !resp.hovered() {
        return resp;
    }
    let hover_pos = ui.input(|i| i.pointer.hover_pos());
    let hat = hover_pos.map_or(cur, |pos| (((pos.x - strip_rect.left()) / p).floor() as isize).clamp(0, (len.saturating_sub(1)) as isize) as usize);
    let h_cid = v.and_then(|video| video.cel_at(hat)).unwrap_or(CelId::EMPTY);
    let h_is_tail = !h_cid.is_empty() && v.is_some_and(|video| hat + 1 >= video.len() || video.cel_at(hat + 1) != Some(h_cid));
    let h_cell = Rect::from_min_size(pos2(strip_rect.left() + hat as f32 * p, strip_rect.top()), vec2(p, CELL_H));
    let h_grip = Rect::from_min_max(pos2((h_cell.right() - 6.0).max(h_cell.left()), h_cell.top() + SUBHEADER_H), h_cell.max);
    if h_is_tail && p >= 14.0 && hover_pos.is_some_and(|pos| h_grip.contains(pos)) {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
    }
    let frame_label = crate::i18n::fmt(tl!("Frame {n}"), &[("n", &(hat + 1).to_string())]);
    let mut tip = match v.and_then(|video| (!h_cid.is_empty()).then(|| video.cel(h_cid)).flatten()) {
        Some(cel) => format!("{frame_label} ({})", kind_name(cel.kind)),
        None => frame_label,
    };
    if let Some(echo_tip) = v.and_then(|video| live_loop_echo_tooltip(video, hat)) {
        tip = format!("{tip} | {echo_tip}");
    }
    if let Some(doc) = doc_opt
        && let Some(summary) = crate::panels::timeline_stack::stack_tooltip_summary(doc, hat)
    {
        tip = format!("{tip} | {summary}");
    }
    resp.on_hover_text(tip)
}

#[allow(clippy::too_many_arguments)]
fn interact_strip_cells(
    app: &PhotocraftApp,
    ui: &mut egui::Ui,
    t: &Tokens,
    doc_opt: Option<&Document>,
    strip_rect: Rect,
    p: f32,
    len: usize,
    cur: usize,
    first_vis: usize,
    last_vis: usize,
    layer_id: LayerId,
    v: Option<&VideoData>,
    work_cropped: bool,
    has_clip: bool,
    row_sel: &BTreeSet<usize>,
    selection: &mut TimelineSelection,
    selection_anchor: &mut Option<SelectionAnchor>,
    drag_base: &mut Option<TimelineSelection>,
    strip_drag: &mut Option<StripDrag>,
    context_frame: &mut Option<usize>,
    scrub: &mut ScrubDragState,
    motion_ui: &mut crate::panels::timeline_motion_row::MotionRowUiState<'_>,
    out: &mut StripActions,
) {
    let vis_x0 = strip_rect.left() + first_vis as f32 * p;
    let vis_x1 = (strip_rect.left() + (last_vis + 1) as f32 * p).max(vis_x0 + 1.0);
    let vis_row_rect = Rect::from_min_max(pos2(vis_x0, strip_rect.top()), pos2(vis_x1, strip_rect.bottom()));
    let resp = ui.interact(vis_row_rect, ui.make_persistent_id("tl-strip-cells-row"), Sense::click_and_drag());
    let resp = apply_strip_row_hover(ui, resp, doc_opt, strip_rect, p, len, cur, v);

    let frame_at_x = |x: f32| (((x - strip_rect.left()) / p).floor() as isize).clamp(0, (len.saturating_sub(1)) as isize) as usize;
    let ptr = ui
        .input(|i| i.pointer.press_origin())
        .or_else(|| resp.interact_pointer_pos())
        .or_else(|| ui.input(|i| i.pointer.interact_pos().or_else(|| i.pointer.latest_pos())));
    let at = ptr.map_or(cur, |pos| frame_at_x(pos.x));
    let cell_rect = Rect::from_min_size(pos2(strip_rect.left() + at as f32 * p, strip_rect.top()), vec2(p, CELL_H));
    let cid = v.and_then(|video| video.cel_at(at)).unwrap_or(CelId::EMPTY);
    let is_block_tail = !cid.is_empty() && v.is_some_and(|video| at + 1 >= video.len() || video.cel_at(at + 1) != Some(cid));
    let grip_rect = Rect::from_min_max(pos2((cell_rect.right() - 6.0).max(cell_rect.left()), cell_rect.top() + SUBHEADER_H), cell_rect.max);
    let link_tracks = app.ui.timeline.link_tracks;
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, crate::i18n::fmt(tl!("Frame {n}"), &[("n", &(at + 1).to_string())])));

    let dnd_pos = ui.input(|i| i.pointer.hover_pos().or_else(|| i.pointer.latest_pos()));
    let dnd_at = dnd_pos.map_or(at, |pos| frame_at_x(pos.x));
    let dnd_cell = Rect::from_min_size(pos2(strip_rect.left() + dnd_at as f32 * p, strip_rect.top()), vec2(p, CELL_H));
    handle_pose_bank_cell_drop(ui, t, dnd_cell, &resp, dnd_at, out);

    if resp.drag_started() {
        start_cell_drag(
            ui,
            cell_rect,
            grip_rect,
            p,
            layer_id,
            at,
            cur,
            cid,
            v,
            is_block_tail,
            true,
            selection,
            selection_anchor,
            drag_base,
            strip_drag,
        );
    }
    if resp.dragged() {
        if matches!(*strip_drag, Some(StripDrag::Scrub)) && app.ui.timeline.playing {
            out.stop = true;
        }
        update_cell_drag(ui, cell_rect, strip_rect, p, len, layer_id, selection, drag_base.as_ref(), strip_drag, scrub);
    }
    finish_or_click_cell(
        ui,
        &resp,
        strip_rect,
        p,
        len,
        layer_id,
        at,
        cur,
        selection,
        selection_anchor,
        drag_base,
        strip_drag,
        context_frame,
        true,
        link_tracks,
        scrub,
        motion_ui,
        out,
    );

    let layer_ref = doc_opt.and_then(|doc| doc.layer(layer_id));
    let layer_locked = doc_opt.is_some_and(|doc| {
        let locks = doc.effective_locks(layer_id);
        locks.all || locks.pixels
    });
    let is_keyed = layer_ref.is_some_and(layer_is_keyframed_non_video);
    if v.is_some() || is_keyed {
        let sel_sorted: Vec<usize> = row_sel.iter().copied().collect();
        let ctx_at = context_frame.unwrap_or(at);
        let has_anim_fx = layer_ref.is_some_and(|l| l.anim_fx.is_some());
        show_cell_context_menu(
            &resp,
            len,
            ctx_at,
            work_cropped,
            selection,
            Some(layer_id),
            layer_ref,
            layer_locked,
            v,
            &sel_sorted,
            has_clip,
            is_contiguous(row_sel) && row_sel.len() >= 2,
            row_sel.first().copied().unwrap_or(ctx_at),
            row_sel.last().copied().unwrap_or(ctx_at),
            link_tracks,
            has_anim_fx,
            out,
        );
    }
}

/// Virtualized single-row unified frame strip (`CELL_H = 38.0`): top 14px adaptive ruler for pure
/// interactive scrubbing, 24px body for merged self-stretching hold blocks, range selection/drag,
/// geometric corner stretch handle, and right-click context menu.
#[allow(clippy::too_many_arguments)]
fn unified_frame_strip(
    app: &PhotocraftApp,
    ui: &mut egui::Ui,
    t: &Tokens,
    tl: &photocraft_doc::Timeline,
    v: Option<&VideoData>,
    pitch: &mut f32,
    timeline_scroll_x: &mut f32,
    selection: &mut TimelineSelection,
    selection_anchor: &mut Option<SelectionAnchor>,
    drag_base: &mut Option<TimelineSelection>,
    strip_drag: &mut Option<StripDrag>,
    context_frame: &mut Option<usize>,
    last_strip_rect: &mut Option<Rect>,
    last_scrolled_frame: &mut Option<usize>,
    audio_ui: &mut AudioUiState<'_>,
    cam_ui: &mut crate::panels::timeline_camera::CameraUiState<'_>,
    motion_ui: &mut crate::panels::timeline_motion_row::MotionRowUiState<'_>,
    out: &mut StripActions,
) {
    let len = v.map_or(tl.duration, VideoData::len).max(1);
    let cur = tl.current.min(len - 1);
    let layer_id = app.session.active().and_then(|s| s.active_layer).unwrap_or(LayerId(0));
    *pitch = clamp_pitch(*pitch);

    let last_sx_id = egui::Id::unique("tl-strip-last-sx");
    let vis_w_id = egui::Id::unique("tl-strip-last-vis-w");
    let edge_sx_id = egui::Id::unique("tl-strip-edge-sx");
    let prev_applied_x = ui.ctx().data(|d| d.get_temp::<f32>(last_sx_id)).unwrap_or(0.0);
    let edge_override = ui.ctx().data_mut(|d| {
        let val = d.get_temp::<f32>(edge_sx_id);
        if val.is_some() {
            d.remove::<f32>(edge_sx_id);
        }
        val
    });

    let filter_tab = app.ui.timeline.filter_tab;
    let audio_opt = app.session.active().and_then(|s| s.doc.audio.as_ref()).filter(|a| !a.is_empty());
    let audio_scroll_len = crate::panels::timeline_audio::audio_scroll_frames(tl.duration.max(len), audio_opt, tl.fps);
    let est_vis_w = ui
        .ctx()
        .data(|d| d.get_temp::<f32>(vis_w_id))
        .or_else(|| last_strip_rect.map(|r| r.width()))
        .unwrap_or_else(|| ui.available_width())
        .max(1.0);
    let est_max_sx_before = ((audio_scroll_len as f32 * *pitch) - est_vis_w).max(0.0);
    let prev_sx = crate::panels::timeline_ruler::clamp_render_scroll_x(*timeline_scroll_x, est_max_sx_before);
    let zoom_sx = if let Some(prev_rect) = *last_strip_rect {
        let (consumed, new_sx) = consume_ctrl_wheel_zoom(ui, prev_rect, pitch, prev_sx, prev_rect.left());
        if consumed && let Some(sx) = new_sx {
            *timeline_scroll_x = sx.max(0.0);
            out.zoom_scroll_applied = true;
            out.scroll_changed_by_user = true;
        }
        new_sx
    } else {
        None
    };

    let p = *pitch;
    let has_clip = app.session.frame_clipboard.is_some();
    let est_max_sx = ((audio_scroll_len as f32 * p) - est_vis_w).max(0.0);
    let mut follow_sx: Option<f32> = None;
    if *last_scrolled_frame != Some(cur) && strip_drag.is_none() {
        let cur_clamped = crate::panels::timeline_ruler::clamp_render_scroll_x(
            zoom_sx.unwrap_or(*timeline_scroll_x),
            est_max_sx,
        );
        if let Some(fx) = crate::panels::timeline_ruler::compute_follow_scroll_x(cur, p, cur_clamped, est_vis_w, est_max_sx) {
            *timeline_scroll_x = fx;
            out.scroll_changed_by_user = true;
            follow_sx = Some(fx);
        }
        *last_scrolled_frame = Some(cur);
    }
    let desired_x = crate::panels::timeline_ruler::clamp_render_scroll_x(
        follow_sx.or(zoom_sx).or(edge_override).unwrap_or(*timeline_scroll_x),
        est_max_sx,
    );
    let external_override = follow_sx.is_some()
        || zoom_sx.is_some()
        || edge_override.is_some()
        || (desired_x - prev_applied_x).abs() > 0.5;

    let strip_area_h = ui.available_height().max(CELL_H + 14.0);
    let mut area = egui::ScrollArea::both()
        .id_salt("timeline-strip-scroll")
        .scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::AlwaysVisible)
        .auto_shrink([false, false])
        .min_scrolled_height(strip_area_h)
        .max_height(strip_area_h);
    if external_override {
        area = area.horizontal_scroll_offset(desired_x);
    }
    let mut scrub = ScrubDragState {
        vis_left: 0.0,
        vis_right: 0.0,
        max_scroll_x: est_max_sx,
        target: None,
        edge_scroll_x: None,
    };
    let scroll_out = area.show(ui, |ui| {
        let vis = ui.clip_rect();
        *last_strip_rect = Some(vis);

        let total_w = (audio_scroll_len as f32 * p).max(ui.available_width().max(1.0));
        let (strip_rect, _) = ui.allocate_exact_size(vec2(total_w, CELL_H), Sense::hover());
        out.strip_content_x0 = Some(strip_rect.left());
        if let Some(pos) = ui.ctx().input(|i| i.pointer.hover_pos())
            && vis.contains(pos)
        {
            let max_f = photocraft_doc::video::MAX_FRAMES.saturating_sub(1);
            out.hovered_frame = Some((((pos.x - strip_rect.left()) / p).floor().max(0.0) as usize).min(max_f));
        }

        let clipped = vis.intersect(strip_rect);
        let (first_vis, last_vis) = if clipped.width() > 0.0 {
            let first = (((clipped.left() - strip_rect.left()) / p).floor().max(0.0) as usize).min(len - 1);
            let last = (((clipped.right() - strip_rect.left()) / p).ceil().max(0.0) as usize).min(len - 1);
            (first, last)
        } else {
            (0, (len - 1).min(64))
        };
        let (draw_start, draw_end) = expand_draw_bounds(v, first_vis, last_vis, len);
        let work_start = tl.work_start.min(len - 1);
        let work_end = tl.work_end.clamp(work_start + 1, len);
        let work_cropped = tl.work_start > 0 || tl.work_end < tl.duration;
        let row_sel = selection.active_layer_frames(Some(layer_id));
        let show_cache_bar = crate::canvas::playback_cache::playback_cache_enabled(app)
            && app.ui.timeline.cache_bar_visibility == CacheBarVisibility::TimelineAndAudioStudio;
        let cache_runs = if show_cache_bar {
            app.session.active().map_or_else(Vec::new, |st| {
                crate::canvas::playback_cache::collect_ruler_cache_runs(
                    app,
                    &st.doc,
                    st.content_revision(),
                    first_vis,
                    last_vis,
                    p,
                    ui.ctx().pixels_per_point().max(1.0),
                )
            })
        } else {
            Vec::new()
        };

        paint_strip_visuals(
            ui.painter(),
            t,
            strip_rect,
            vis,
            p,
            tl.fps,
            len,
            cur,
            work_start,
            work_end,
            first_vis,
            last_vis,
            draw_start,
            draw_end,
            v,
            &row_sel,
            *strip_drag,
            &cache_runs,
        );
        if filter_tab != TimelineFilterTab::Layers
            && app.ui.timeline.audio_waveform_in_frames
            && let Some(audio) = audio_opt
        {
            crate::panels::timeline_audio::paint_in_frame_waveform(
                ui.painter(),
                t,
                strip_rect,
                SUBHEADER_H,
                CELL_H,
                p,
                first_vis,
                last_vis,
                tl.fps,
                audio,
            );
        }
        let doc_opt = app.session.active().map(|s| &*s.doc);
        let active_layer_ref = doc_opt.and_then(|d| d.layer(layer_id));
        if let Some(motion) = active_layer_ref
            .and_then(|l| l.anim_motion.as_deref())
            .filter(|m| m.has_any_keys())
        {
            crate::panels::timeline_motion_row::paint_motion_key_micro_dots(
                ui.painter(),
                t,
                motion,
                strip_rect.left(),
                strip_rect.bottom(),
                p,
                first_vis,
                last_vis,
            );
        }
        if v.is_none()
            && let Some(st) = app.session.active()
            && let Some(aid) = st.active_layer
            && st.doc.layer(aid).is_some_and(photocraft_doc::Layer::is_group)
        {
            let desc = crate::panels::timeline_stack::group_descendant_video_ids(&st.doc, aid);
            if !desc.is_empty() {
                let body_row = Rect::from_min_max(pos2(strip_rect.left(), strip_rect.top() + SUBHEADER_H), strip_rect.max);
                crate::panels::timeline_stack::paint_group_summary_cells(
                    ui.painter(),
                    t,
                    &st.doc,
                    body_row,
                    p,
                    &desc,
                    true,
                    true,
                    first_vis,
                    last_vis,
                    cur,
                );
            }
        }
        scrub.vis_left = vis.left();
        scrub.vis_right = vis.right();
        scrub.max_scroll_x = (total_w - vis.width()).max(0.0);
        if p < 4.0 {
            let vis_len_rect = Rect::from_min_max(clipped.min, pos2((strip_rect.left() + len as f32 * p).min(clipped.right()), clipped.bottom()));
            interact_strip_zoomed_out(
                app, ui, strip_rect, vis_len_rect, p, len, cur, layer_id, v, work_cropped, has_clip, &row_sel,
                selection, selection_anchor, drag_base, strip_drag, context_frame, &mut scrub, motion_ui, out,
            );
        } else {
            interact_strip_cells(
                app, ui, t, doc_opt, strip_rect, p, len, cur, first_vis, last_vis, layer_id, v, work_cropped, has_clip, &row_sel,
                selection, selection_anchor, drag_base, strip_drag, context_frame, &mut scrub, motion_ui, out,
            );
        }
        let used_w = len as f32 * p;
        if strip_rect.width() > used_w + 1.0 {
            let empty_bg = Rect::from_min_max(pos2(strip_rect.left() + used_w, strip_rect.top()), strip_rect.max);
            if ui.interact(empty_bg, ui.make_persistent_id("tl-strip-empty-bg"), Sense::click()).clicked() {
                selection.clear();
                *selection_anchor = None;
                *drag_base = None;
                *motion_ui.selected_keys = None;
            }
        }
        if p >= 4.0
            && let Some(doc) = doc_opt
        {
            crate::panels::timeline_stack::paint_single_row_stack_badges(ui, t, doc, strip_rect, p, first_vis, last_vis, out);
        }
        let mut hit_marker = false;
        if filter_tab != TimelineFilterTab::Layers
            && let Some(audio) = audio_opt
            && !audio.markers.is_empty()
        {
            let marker_band = Rect::from_min_max(strip_rect.min, pos2(strip_rect.right(), strip_rect.top() + SUBHEADER_H + 2.0));
            let mut marker_out = crate::panels::timeline_audio::AudioMenuResult::default();
            hit_marker = crate::panels::timeline_audio::paint_ruler_markers(
                ui,
                t,
                Some(audio),
                marker_band,
                strip_rect.left(),
                p,
                first_vis,
                last_vis,
                "strip",
                &mut marker_out,
            );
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
        }

        if !hit_marker
            && let Some(target) = scrub.target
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

        if let Some(doc) = doc_opt
            && let Some(layer) = active_layer_ref
            && let Some(motion) = layer.anim_motion.as_deref().filter(|m| m.has_any_keys())
        {
            let locks = doc.effective_locks(layer.id);
            let mstrip = crate::panels::timeline_motion_row::SingleRowMotionStripParams {
                layer,
                motion,
                locked: locks.all || locks.pixels,
                total_w,
                vis,
                origin_x: strip_rect.left(),
                p,
                len,
                cur,
                first_vis,
                last_vis,
            };
            crate::panels::timeline_motion_row::paint_single_row_motion_strip(ui, t, &mstrip, selection, motion_ui, out);
        }

        let slip_ctx = SingleRowSlipCtx {
            t,
            tl,
            audio: audio_opt,
            show_slip: filter_tab != TimelineFilterTab::Layers && app.ui.timeline.audio_slip_open,
            p,
            len: audio_scroll_len,
            vis_left: vis.left(),
            vis_width: vis.width(),
            content_x0: strip_rect.left(),
            total_w,
        };
        paint_single_row_audio_slip(ui, &slip_ctx, audio_ui, selection, out);
        clear_selection_on_empty_bottom(ui, vis, selection, selection_anchor, drag_base, motion_ui);
    });
    let actual_max_sx = (scroll_out.content_size.x - scroll_out.inner_rect.width()).max(0.0);
    let new_x = scroll_out.state.clamped_offset().x;
    let inner_w = scroll_out.inner_rect.width().max(1.0);
    if let Some(esx) = scrub.edge_scroll_x {
        *timeline_scroll_x = esx.max(0.0);
        out.scroll_changed_by_user = true;
        ui.ctx().data_mut(|d| d.insert_temp(edge_sx_id, *timeline_scroll_x));
        ui.ctx().request_repaint();
    } else if !external_override
        && crate::panels::timeline_ruler::scroll_offset_changed_by_user(new_x, prev_applied_x, actual_max_sx)
    {
        *timeline_scroll_x = new_x.max(0.0);
        out.scroll_changed_by_user = true;
    }
    ui.ctx().data_mut(|d| {
        d.insert_temp(last_sx_id, new_x);
        d.insert_temp(vis_w_id, inner_w);
    });

    let _ = cam_ui;
}

fn clear_selection_on_empty_bottom(
    ui: &mut egui::Ui,
    vis: Rect,
    selection: &mut TimelineSelection,
    selection_anchor: &mut Option<SelectionAnchor>,
    drag_base: &mut Option<TimelineSelection>,
    motion_ui: &mut crate::panels::timeline_motion_row::MotionRowUiState<'_>,
) {
    let top_y = ui.cursor().top();
    if vis.bottom() > top_y + 1.0 {
        let empty_bottom = Rect::from_min_max(pos2(vis.left(), top_y), vis.max);
        if ui.interact(empty_bottom, ui.make_persistent_id("tl-strip-empty-bottom"), Sense::click()).clicked() {
            selection.clear();
            *selection_anchor = None;
            *drag_base = None;
            *motion_ui.selected_keys = None;
        }
    }
}

struct SingleRowSlipCtx<'a> {
    t: &'a Tokens,
    tl: &'a photocraft_doc::Timeline,
    audio: Option<&'a photocraft_doc::AudioTimeline>,
    show_slip: bool,
    p: f32,
    len: usize,
    vis_left: f32,
    vis_width: f32,
    content_x0: f32,
    total_w: f32,
}

fn paint_single_row_audio_slip(
    ui: &mut egui::Ui,
    ctx: &SingleRowSlipCtx<'_>,
    audio_ui: &mut AudioUiState<'_>,
    selection: &mut TimelineSelection,
    out: &mut StripActions,
) {
    let Some(audio) = ctx.audio.filter(|_| ctx.show_slip) else {
        audio_ui.track_rects.clear();
        return;
    };
    let mut slip_res = crate::panels::timeline_audio::AudioMenuResult::default();
    crate::panels::timeline_audio::audio_slip_ribbon(
        ui,
        ctx.t,
        ctx.tl,
        audio,
        ctx.p,
        ctx.len,
        ctx.vis_left,
        ctx.vis_width,
        ctx.content_x0,
        ctx.total_w,
        audio_ui,
        selection,
        &mut slip_res,
    );
    if slip_res.stop {
        out.stop = true;
    }
    if let Some(sf) = slip_res.scrubbed_frame {
        out.scrubbed_frame = Some(sf);
        out.scrub_is_drag = slip_res.scrub_is_drag;
    }
    if slip_res.open_import_dialog {
        out.open_audio_import = true;
    }
    if slip_res.open_add_track_dialog {
        out.open_audio_add_track = true;
    }
    if slip_res.open_import_on_track.is_some() {
        out.open_audio_import_on_track = slip_res.open_import_on_track;
    }
    if slip_res.move_clips_to_new_track.is_some() {
        out.move_clips_to_new_track = slip_res.move_clips_to_new_track;
    }
    out.actions.extend(slip_res.actions);
}

/// The cel row and exposure strip of the active animation layer, or the pinned document strip when
/// a non-animation layer is selected.
#[allow(clippy::too_many_arguments)]
fn animation_panel(
    app: &PhotocraftApp,
    ui: &mut egui::Ui,
    t: &Tokens,
    tl: &photocraft_doc::Timeline,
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
    cam_ui: &mut crate::panels::timeline_camera::CameraUiState<'_>,
    motion_ui: &mut crate::panels::timeline_motion_row::MotionRowUiState<'_>,
    out: &mut StripActions,
) {
    let Some(st) = app.session.active() else { return };
    let v = st.active_layer.and_then(|id| st.doc.layer(id)).and_then(|l| l.video.as_ref());
    let view_mode = app.ui.timeline.view_mode;
    let filter_tab = app.ui.timeline.filter_tab;
    let use_single_row = view_mode == TimelineViewMode::SingleRow && matches!(filter_tab, TimelineFilterTab::All | TimelineFilterTab::Layers);
    let step = tl.step;
    let Some(v) = v else {
        let active_group = st.active_layer.and_then(|id| {
            let l = st.doc.layer(id)?;
            if !l.is_group() {
                return None;
            }
            let videos = crate::panels::timeline_stack::group_descendant_video_ids(&st.doc, id);
            Some((l.name.clone(), videos.len()))
        });
        ui.add_space(4.0);
        if let Some((gname, track_count)) = active_group.filter(|(_, c)| *c > 0) {
            let cur = tl.current.min(tl.duration.saturating_sub(1));
            ui.horizontal(|ui| {
                ui.label(RichText::new(format!("Folder: {gname} ({track_count} tracks)")).strong().color(t.accent_text));
                ui.separator();
                let hold_tip = format!("Hold (+{step} Frame(s)) across all unlocked tracks in this folder");
                if compact_letter_button(ui, t, "H", tl!("Hold folder"), &hold_tip).clicked() {
                    out.stop = true;
                    out.actions.push(("animation.hold", json!({ "frame": cur, "useStep": true })));
                }
                let red_tip = format!("Reduce Hold (-{step} Frame(s)) across all unlocked tracks in this folder");
                if compact_letter_button(ui, t, "R", tl!("Reduce folder"), &red_tip).clicked() {
                    out.stop = true;
                    out.actions.push(("animation.reduceHold", json!({ "frame": cur, "useStep": true })));
                }
                if ui.button(tl!("+ Frame")).clicked() {
                    out.stop = true;
                    out.actions.push(("animation.frame.insert", json!({ "at": cur, "count": 1 })));
                }
                if ui.add_enabled(tl.duration > 1, egui::Button::new(tl!("- Frame"))).clicked() {
                    out.stop = true;
                    out.actions.push(("animation.frame.delete", json!({ "at": cur, "count": 1 })));
                }
            });
        } else {
            let have_any = st.doc.has_video_layers();
            ui.weak(if have_any {
                tl!("Select an animation layer to edit its cels.")
            } else {
                tl!("This document has no animation layer yet.")
            });
        }
        ui.add_space(2.0);
        if use_single_row {
            unified_frame_strip(
                app,
                ui,
                t,
                tl,
                None,
                pitch,
                &mut stack_scroll.x,
                selection,
                selection_anchor,
                drag_base,
                strip_drag,
                context_frame,
                last_strip_rect,
                last_scrolled_frame,
                audio_ui,
                cam_ui,
                motion_ui,
                out,
            );
        } else {
            crate::panels::timeline_stack::multi_track_stack_view(
                app,
                ui,
                t,
                tl,
                pitch,
                selection,
                selection_anchor,
                drag_base,
                strip_drag,
                context_frame,
                last_strip_rect,
                last_scrolled_frame,
                stack_scroll,
                stack_col,
                audio_ui,
                cam_ui,
                motion_ui,
                out,
            );
        }
        return;
    };
    if v.is_empty() {
        return;
    }
    let cur = tl.current.min(v.len() - 1);
    let _ = cur;
    if use_single_row {
        unified_frame_strip(
            app,
            ui,
            t,
            tl,
            Some(v),
            pitch,
            &mut stack_scroll.x,
            selection,
            selection_anchor,
            drag_base,
            strip_drag,
            context_frame,
            last_strip_rect,
            last_scrolled_frame,
            audio_ui,
            cam_ui,
            motion_ui,
            out,
        );
    } else {
        crate::panels::timeline_stack::multi_track_stack_view(
            app,
            ui,
            t,
            tl,
            pitch,
            selection,
            selection_anchor,
            drag_base,
            strip_drag,
            context_frame,
            last_strip_rect,
            last_scrolled_frame,
            stack_scroll,
            stack_col,
            audio_ui,
            cam_ui,
            motion_ui,
            out,
        );
    }
}

#[derive(Clone, Copy)]
struct SeqImportUiOpts {
    use_step: bool,
    auto_hold_duplicates: bool,
    half_scale: bool,
    linked: bool,
}

#[derive(Default)]
struct TimelineFrameCollect {
    actions: Vec<(&'static str, Value)>,
    close: bool,
    toggle_play: bool,
    stop_play: bool,
    scrubbed_frame: Option<usize>,
    scrub_is_drag: bool,
    scrub_after_actions: bool,
    scene: bool,
    scene_open: bool,
    dock_toggle: bool,
    titlebar_drag_delta: egui::Vec2,
    toggle_onion_enabled: bool,
    toggle_light_table_popup: bool,
    light_table_btn_rect: Option<Rect>,
    strip_content_x0: Option<f32>,
    hovered_frame: Option<usize>,
    zoom_scroll_applied: bool,
    scroll_changed_by_user: bool,
    set_sync_zoom_scroll: Option<bool>,
    sync_zoom_reenabled: bool,
    view_mode_change: Option<TimelineViewMode>,
    include_static_toggle: Option<bool>,
    open_popover: Option<Option<usize>>,
    toggle_onion_mute: Option<u64>,
    toggle_group_onion_mute: Option<Vec<u64>>,
    toggle_group_collapse: Option<u64>,
    toggle_motion_expand: Option<u64>,
    toggle_single_row_motion_collapsed: bool,
    toggle_names_collapsed: bool,
    toggle_link_tracks: bool,
    open_seq_import: Option<SequenceImportTarget>,
    auto_unlink_toggle: Option<bool>,
    auto_classify_toggle: Option<bool>,
    open_audio_import: bool,
    open_audio_add_track: bool,
    open_audio_import_on_track: Option<AudioTrackId>,
    move_clips_to_new_track: Option<Vec<(u64, f64)>>,
    set_audio_in_frames: Option<bool>,
    set_audio_slip_open: Option<bool>,
    set_audio_scrub_enabled: Option<bool>,
    set_audio_scrub_exact_frame: Option<bool>,
    set_audio_scrub_mute_backward: Option<bool>,
    set_audio_scrub_volume: Option<f32>,
    set_audio_scrub_window_ms: Option<f32>,
    set_playback_speed: Option<f32>,
    open_marker_editor: Option<Option<u64>>,
    toggle_camera_view: bool,
    set_camera_overlay_visible: Option<bool>,
    toggle_camera_edit_on_canvas: bool,
    set_camera_auto_key: Option<bool>,
    reset_camera_pivot: bool,
    fit_camera_to_view: bool,
    set_camera_free_preview: Option<(u64, usize, photocraft_doc::CameraPose)>,
    discard_camera_free_preview: bool,
    set_camera_depth_free_preview: Option<(u64, usize, photocraft_doc::CameraDepthPose)>,
    discard_camera_depth_free_preview: bool,
    set_camera_ghost_frames: Option<bool>,
    set_camera_drag_to_frame: Option<bool>,
    set_camera_pip_monitor: Option<bool>,
    copy_camera_pose: Option<photocraft_doc::CameraPose>,
    set_camera_stretch_factor: Option<f32>,
    camera_fit_range: Option<(usize, usize)>,
    camera_save_clip_preset: Option<(u32, u32, String)>,
    set_layer_auto_key: Option<bool>,
    set_layer_motion_preview: Option<Option<crate::panels::layer_motion_panel::LayerMotionLivePreview>>,
    set_puppet_live_preview: Option<Option<crate::panels::layer_motion_panel::PuppetLivePreview>>,
    set_post_fx_preview: Option<Option<crate::canvas::camera_overlay::CameraPostFxLivePreview>>,
    open_layer_graph: Option<LayerId>,
    open_live_loop_editor: Option<LayerId>,
    open_playblast_dialog: bool,
    open_playblast_selected: Option<(usize, usize)>,
    toggle_shot_sequencer: bool,
    open_shot_sequencer: bool,
    clear_playback_cache: bool,
    cancel_prerender: bool,
    pause_prerender: bool,
    resume_prerender: bool,
    discard_paused_prerender: bool,
    start_prerender: Option<crate::canvas::playback_cache::PreRenderScope>,
    set_cache_mode: Option<PlaybackCacheMode>,
    set_cache_bar_visibility: Option<CacheBarVisibility>,
    set_cache_auto_range: Option<PlaybackCacheAutoRange>,
    set_cache_ram_limit_mb: Option<u32>,
    set_cache_disk_spill: Option<bool>,
    set_cache_keep_on_disk: Option<bool>,
    set_cache_disk_limit_gb: Option<u32>,
    pick_cache_folder: bool,
    open_cache_folder: bool,
    import_cache_folder: bool,
    unlink_imported_cache: bool,
    purge_all_disk_cache: bool,
    set_cache_purge_confirm_until: Option<f64>,
    reset_cache_policy_auto: bool,
    open_delete_confirm: bool,
    set_step_request: Option<u32>,
    toggle_cel_kind_popup: bool,
    cel_kind_btn_rect: Option<Rect>,
    toggle_capture_popup: bool,
    capture_btn_rect: Option<Rect>,
    quick_capture: Option<bool>,
    panel_commands: Vec<(&'static str, bool)>,
    force_scroll_to_playhead: bool,
    anim_tools: crate::panels::timeline_anim_tools::AnimToolsCollect,
    anim_3b: crate::panels::timeline_anim_3b::Anim3bCollect,
    anim_fx_quick: crate::panels::anim_fx_studio::AnimFxQuickMenuResult,
}

impl TimelineFrameCollect {
    fn merge_audio(&mut self, a: crate::panels::timeline_audio::AudioMenuResult) {
        if a.stop {
            self.stop_play = true;
        }
        self.actions.extend(a.actions);
        if a.open_import_dialog {
            self.open_audio_import = true;
        }
        if a.open_add_track_dialog {
            self.open_audio_add_track = true;
        }
        if a.open_import_on_track.is_some() {
            self.open_audio_import_on_track = a.open_import_on_track;
        }
        if a.set_in_frames.is_some() {
            self.set_audio_in_frames = a.set_in_frames;
        }
        if a.set_slip_open.is_some() {
            self.set_audio_slip_open = a.set_slip_open;
        }
        if a.set_scrub_enabled.is_some() {
            self.set_audio_scrub_enabled = a.set_scrub_enabled;
        }
        if a.set_scrub_exact_frame.is_some() {
            self.set_audio_scrub_exact_frame = a.set_scrub_exact_frame;
        }
        if a.set_scrub_mute_backward.is_some() {
            self.set_audio_scrub_mute_backward = a.set_scrub_mute_backward;
        }
        if a.set_scrub_volume.is_some() {
            self.set_audio_scrub_volume = a.set_scrub_volume;
        }
        if a.set_scrub_window_ms.is_some() {
            self.set_audio_scrub_window_ms = a.set_scrub_window_ms;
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
        if a.move_clips_to_new_track.is_some() {
            self.move_clips_to_new_track = a.move_clips_to_new_track;
        }
    }

    fn merge_camera(&mut self, c: crate::panels::timeline_camera::CameraMenuResult) {
        if c.stop {
            self.stop_play = true;
        }
        self.actions.extend(c.actions);
        if c.toggle_camera_view {
            self.toggle_camera_view = true;
        }
        if c.set_overlay_visible.is_some() {
            self.set_camera_overlay_visible = c.set_overlay_visible;
        }
        if c.toggle_edit_on_canvas {
            self.toggle_camera_edit_on_canvas = true;
        }
        if c.set_auto_key.is_some() {
            self.set_camera_auto_key = c.set_auto_key;
        }
        if c.reset_pivot {
            self.reset_camera_pivot = true;
        }
        if c.fit_camera_to_view {
            self.fit_camera_to_view = true;
        }
        if c.set_free_preview.is_some() {
            self.set_camera_free_preview = c.set_free_preview;
        }
        if c.discard_free_preview {
            self.discard_camera_free_preview = true;
        }
        if c.set_depth_free_preview.is_some() {
            self.set_camera_depth_free_preview = c.set_depth_free_preview;
        }
        if c.discard_depth_free_preview {
            self.discard_camera_depth_free_preview = true;
        }
        if c.set_ghost_frames.is_some() {
            self.set_camera_ghost_frames = c.set_ghost_frames;
        }
        if c.set_drag_to_frame.is_some() {
            self.set_camera_drag_to_frame = c.set_drag_to_frame;
        }
        if c.set_pip_monitor.is_some() {
            self.set_camera_pip_monitor = c.set_pip_monitor;
        }
        if c.copy_pose.is_some() {
            self.copy_camera_pose = c.copy_pose;
        }
        if c.set_layer_auto_key.is_some() {
            self.set_layer_auto_key = c.set_layer_auto_key;
        }
        if c.set_layer_motion_preview.is_some() {
            self.set_layer_motion_preview = c.set_layer_motion_preview;
        }
        if c.set_puppet_live_preview.is_some() {
            self.set_puppet_live_preview = c.set_puppet_live_preview;
        }
        if c.set_post_fx_preview.is_some() {
            self.set_post_fx_preview = c.set_post_fx_preview;
        }
        if c.set_stretch_factor.is_some() {
            self.set_camera_stretch_factor = c.set_stretch_factor;
        }
        if c.fit_frame_range.is_some() {
            self.camera_fit_range = c.fit_frame_range;
        }
        if c.save_clip_as_preset.is_some() {
            self.camera_save_clip_preset = c.save_clip_as_preset;
        }
        if let Some(show) = c.camera_quick_cmd {
            self.panel_commands.push(("window.panel.cameraQuick", show));
        }
        if let Some(cf) = c.scrubbed_frame {
            self.scrubbed_frame = Some(cf);
            self.scrub_is_drag = c.scrub_is_drag;
        }
    }

    fn merge_anim_fx_quick(&mut self, afx: crate::panels::anim_fx_studio::AnimFxQuickMenuResult) {
        if afx.open_studio {
            self.panel_commands.push(("window.panel.animFx", true));
        }
        if afx.set_quick_range.is_some() {
            self.anim_fx_quick.set_quick_range = afx.set_quick_range;
        }
        self.anim_fx_quick.actions.extend(afx.actions);
    }
}

fn view_mode_dropdown_button(ui: &mut egui::Ui, t: &Tokens, current_mode: TimelineViewMode, include_static: bool, collected: &mut TimelineFrameCollect) {
    let tip = match current_mode {
        TimelineViewMode::SingleRow => tl!("Timeline View: Single Row (click to switch to Multi-Track Stack or At Current Frame)"),
        TimelineViewMode::StackAll => tl!("Timeline View: Stack All Tracks (click to switch mode)"),
        TimelineViewMode::StackAtFrame => tl!("Timeline View: Stack At Current Frame (click to switch mode)"),
    };
    let mode_resp = compact_dropdown_button(ui, t, "panels-top-left", tip, tl!("Timeline view mode"));
    egui::Popup::menu(&mode_resp).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside).show(|ui| {
        ui.set_min_width(205.0);
        for (mode, label) in [
            (TimelineViewMode::SingleRow, tl!("Single Row (Compact)")),
            (TimelineViewMode::StackAll, tl!("Stack: All Tracks")),
            (TimelineViewMode::StackAtFrame, tl!("Stack: At Current Frame")),
        ] {
            if ui.selectable_label(current_mode == mode, label).clicked() {
                collected.view_mode_change = Some(mode);
                ui.close();
            }
        }
        ui.separator();
        let mut inc = include_static;
        if ui.checkbox(&mut inc, tl!("Include Static Layers in Stack")).clicked() {
            collected.include_static_toggle = Some(inc);
        }
    });
}

fn settings_work_area_menu_items(
    ui: &mut egui::Ui,
    tl: &photocraft_doc::Timeline,
    selection: &TimelineSelection,
    collected: &mut TimelineFrameCollect,
) {
    let bounds = selection.frame_bounds();
    let sel_label = match bounds {
        Some((ws, we)) => format!("{} ({}..{})", tl!("Set Work Area to Selection"), ws + 1, we + 1),
        None => tl!("Set Work Area to Selection").to_string(),
    };
    if ui.add_enabled(bounds.is_some(), egui::Button::new(sel_label)).clicked()
        && let Some((ws, we)) = bounds
    {
        collected.actions.push(("timeline.setProps", json!({ "workStart": ws, "workEnd": (we + 1).min(tl.duration) })));
        ui.close();
    }
    let max_end = tl.duration.max(1);
    let cur = tl.current.min(max_end - 1);
    if ui.button(tl!("Set Work Area Start at Playhead")).clicked() {
        let min_end = (cur + 1).min(max_end);
        let new_end = tl.work_end.clamp(min_end, max_end);
        collected.actions.push(("timeline.setProps", json!({ "workStart": cur, "workEnd": new_end })));
        ui.close();
    }
    if ui.button(tl!("Set Work Area End at Playhead")).clicked() {
        let new_end = (cur + 1).min(max_end);
        let new_start = tl.work_start.min(cur);
        collected.actions.push(("timeline.setProps", json!({ "workStart": new_start, "workEnd": new_end })));
        ui.close();
    }
    if ui.button(tl!("Reset Work Area to Full Scene")).clicked() {
        collected.actions.push(("timeline.setProps", json!({ "workStart": 0, "workEnd": tl.duration })));
        ui.close();
    }
}

#[allow(clippy::too_many_arguments)]
fn timeline_settings_menu(
    app: &PhotocraftApp,
    ui: &mut egui::Ui,
    t: &Tokens,
    tl: &photocraft_doc::Timeline,
    pitch: &mut f32,
    auto_unlink: bool,
    selection: &TimelineSelection,
    collected: &mut TimelineFrameCollect,
) {
    let settings_resp = compact_dropdown_button(ui, t, "settings", tl!("Timeline View, Playblast & Playback Settings"), tl!("Timeline settings"));
    egui::Popup::menu(&settings_resp).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside).show(|ui| {
        ui.set_min_width(245.0);
        ui.label(RichText::new(tl!("Timeline Zoom")).color(t.text_dim));
        crate::panels::timeline_ruler::paint_log_zoom_slider(ui, pitch, MIN_CELL_PITCH, MAX_CELL_PITCH, None);
        ui.separator();
        let mut auto_flag = auto_unlink;
        if ui.checkbox(&mut auto_flag, tl!("Auto-Unlink Held Frames on Paint")).clicked() {
            collected.auto_unlink_toggle = Some(auto_flag);
        }
        let mut auto_cls = app.session.auto_classify_new_cels;
        if ui.checkbox(&mut auto_cls, tl!("Auto-Classify New Drawings")).clicked() {
            collected.auto_classify_toggle = Some(auto_cls);
        }
        ui.separator();
        settings_work_area_menu_items(ui, tl, selection, collected);
        if app.session.active().is_some_and(|st| photocraft_engine::video_cmds::doc_has_linked_video(&st.doc)) {
            ui.separator();
            ui.label(RichText::new(tl!("Linked Preview Quality")).color(t.text_dim));
            preview_quality_menu_row(ui, t, collected);
        }
        ui.separator();
        let stats = playback_cache_stats_summary(app);
        ui.label(RichText::new(stats.format_compact()).color(t.text_dim));
        if ui.add_enabled(stats.clear_enabled, egui::Button::new(tl!("Clear Playback Cache"))).clicked() {
            collected.clear_playback_cache = true;
            ui.close();
        }
        ui.separator();
        if ui.button(tl!("Export Playblast...")).clicked() {
            collected.stop_play = true;
            collected.open_playblast_dialog = true;
            ui.close();
        }
        if ui.button(tl!("Shot Sequencer...")).clicked() {
            collected.stop_play = true;
            collected.open_shot_sequencer = true;
            ui.close();
        }
    });
}

fn preview_quality_switcher(ui: &mut egui::Ui, t: &Tokens, collected: &mut TimelineFrameCollect) {
    let cur_div = photocraft_engine::linked_seq_cache::preview_divisor();
    let choices = [
        (1u8, "Full", "full", tl!("Preview Quality: Full (1:1)")),
        (2u8, "1/2", "half", tl!("Preview Quality: Half (1/2)")),
        (4u8, "1/4", "quarter", tl!("Preview Quality: Quarter (1/4)")),
    ];
    for (div, label, quality, tip) in choices {
        let active = cur_div == div;
        let fill = if active { t.primary_bg } else { t.field };
        let fg = if active { t.primary_text } else { t.text_dim };
        let btn = egui::Button::new(RichText::new(label).small().color(fg))
            .fill(fill)
            .corner_radius(egui::CornerRadius::same(t.radius_sm as u8))
            .min_size(vec2(28.0, 20.0));
        let resp = ui.add(btn).on_hover_text(tip);
        resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, tip));
        if resp.clicked() && !active {
            collected.actions.push(("animation.setPreviewQuality", json!({ "quality": quality })));
        }
    }
}

fn preview_quality_menu_row(ui: &mut egui::Ui, t: &Tokens, collected: &mut TimelineFrameCollect) {
    let cur_div = photocraft_engine::linked_seq_cache::preview_divisor();
    ui.horizontal(|ui| {
        let choices = [
            (1u8, tl!("Full (1:1)"), "full"),
            (2u8, tl!("Half (1/2)"), "half"),
            (4u8, tl!("Quarter (1/4)"), "quarter"),
        ];
        for (div, label, quality) in choices {
            let active = cur_div == div;
            let fill = if active { t.primary_bg } else { t.field };
            let fg = if active { t.primary_text } else { t.text };
            let btn = egui::Button::new(RichText::new(label).small().color(fg)).fill(fill);
            if ui.add(btn).clicked() && !active {
                collected.actions.push(("animation.setPreviewQuality", json!({ "quality": quality })));
                ui.close();
            }
        }
    });
}

fn import_sequence_dropdown(
    ui: &mut egui::Ui,
    t: &Tokens,
    active_is_anim: bool,
    seq_opts: &mut SeqImportUiOpts,
    collected: &mut TimelineFrameCollect,
) {
    let seq_resp = compact_dropdown_button_sized(
        ui,
        t,
        "folder-open",
        tl!("Import Image Sequence into Timeline"),
        tl!("Import image sequence"),
        vec2(42.0, 26.0),
        14.5,
    );
    egui::Popup::menu(&seq_resp).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside).show(|ui| {
        ui.set_min_width(250.0);
        if ui.button(tl!("Import Folder (Linked Streaming)...")).clicked() {
            collected.stop_play = true;
            collected.open_seq_import = Some(SequenceImportTarget::FolderLinked);
            ui.close();
        }
        if ui.button(tl!("Import Sequence as New Layer...")).clicked() {
            collected.stop_play = true;
            collected.open_seq_import = Some(SequenceImportTarget::NewLayer);
            ui.close();
        }
        if ui.add_enabled(active_is_anim, egui::Button::new(tl!("Import into Current Layer (Insert)..."))).clicked() {
            collected.stop_play = true;
            collected.open_seq_import = Some(SequenceImportTarget::CurrentInsert);
            ui.close();
        }
        if ui.add_enabled(active_is_anim, egui::Button::new(tl!("Import into Current Layer (Replace)..."))).clicked() {
            collected.stop_play = true;
            collected.open_seq_import = Some(SequenceImportTarget::CurrentReplace);
            ui.close();
        }
        ui.separator();
        ui.checkbox(&mut seq_opts.linked, tl!("Linked Streaming (Instant, Low RAM)"));
        ui.checkbox(&mut seq_opts.use_step, tl!("Hold Each Image by Timeline Step"));
        ui.checkbox(&mut seq_opts.auto_hold_duplicates, tl!("Auto-Hold Exact Duplicates"));
        ui.checkbox(&mut seq_opts.half_scale, tl!("Import at 50% Scale"));
    });
}

fn playback_speed_dropdown_button(ui: &mut egui::Ui, t: &Tokens, speed: f32, collected: &mut TimelineFrameCollect) {
    let active = (speed - 1.0).abs() > 0.02;
    let label = if (speed - 0.25).abs() < 0.02 {
        "0.25x"
    } else if (speed - 0.75).abs() < 0.02 {
        "0.75x"
    } else if (speed - 0.5).abs() < 0.02 {
        "0.5x"
    } else if (speed - 1.5).abs() < 0.02 {
        "1.5x"
    } else if (speed - 2.0).abs() < 0.02 {
        "2.0x"
    } else {
        "1.0x"
    };
    let fill = if active { t.accent_soft } else { t.field };
    let stroke = Stroke::new(1.0, if active { t.accent } else { t.field_border });
    let fg = if active { t.accent_text } else { t.text_dim };
    let btn = egui::Button::new(RichText::new(label).monospace().size(10.5).color(fg))
        .fill(fill)
        .stroke(stroke)
        .corner_radius(egui::CornerRadius::from(t.radius_sm))
        .min_size(vec2(36.0, 22.0));
    let resp = ui.add(btn).on_hover_text(tl!("Review Playback Speed (0.25x .. 2.0x)"));
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, tl!("Playback speed")));
    egui::Popup::menu(&resp).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside).show(|ui| {
        ui.set_min_width(90.0);
        for &spd in &crate::panels::timeline_audio::PLAYBACK_SPEEDS {
            let text = format!("{spd:.2}x").replace(".00x", ".0x").replace(".50x", ".5x");
            if ui.selectable_label((speed - spd).abs() < 0.02, text).clicked() {
                collected.set_playback_speed = Some(spd);
                ui.close();
            }
        }
    });
}

fn marker_toolbar_buttons(
    ui: &mut egui::Ui,
    t: &Tokens,
    audio: Option<&photocraft_doc::AudioTimeline>,
    cur: usize,
    collected: &mut TimelineFrameCollect,
) {
    let has_markers = audio.is_some_and(|a| !a.markers.is_empty());
    let has_prev = audio.is_some_and(|a| a.markers.iter().any(|m| m.frame < cur));
    let has_next = audio.is_some_and(|a| a.markers.iter().any(|m| m.frame > cur));
    let at_cur = audio.and_then(|a| a.markers.iter().find(|m| m.frame == cur));

    let prev_btn = egui::Button::new(RichText::new("<M").monospace().size(10.0).color(if has_prev { t.text } else { t.text_dim }))
        .fill(t.field)
        .stroke(Stroke::new(1.0, t.field_border))
        .corner_radius(egui::CornerRadius::from(t.radius_sm))
        .min_size(vec2(24.0, 22.0));
    let prev_resp = ui
        .add_enabled(has_prev, prev_btn)
        .on_hover_text(tl!("Previous Audio Marker (Ctrl+Alt+PageUp)"))
        .on_disabled_hover_text(if has_markers { tl!("No earlier audio marker") } else { tl!("No audio markers yet") });
    prev_resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, has_prev, tl!("Previous audio marker")));
    if prev_resp.clicked() {
        collected.stop_play = true;
        collected.scrub_after_actions = true;
        collected.actions.push(("animation.audio.prevMarker", json!({})));
    }

    let pin_resp = crate::icons::button(ui, "pin", 22.0, at_cur.is_some(), tl!("Add / Edit Audio Marker at Playhead (Alt+M)"));
    pin_resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, tl!("Add or edit audio marker")));
    if pin_resp.clicked() {
        collected.stop_play = true;
        collected.open_marker_editor = Some(at_cur.map(|m| m.id.0));
    }

    let next_btn = egui::Button::new(RichText::new("M>").monospace().size(10.0).color(if has_next { t.text } else { t.text_dim }))
        .fill(t.field)
        .stroke(Stroke::new(1.0, t.field_border))
        .corner_radius(egui::CornerRadius::from(t.radius_sm))
        .min_size(vec2(24.0, 22.0));
    let next_resp = ui
        .add_enabled(has_next, next_btn)
        .on_hover_text(tl!("Next Audio Marker (Ctrl+Alt+PageDown)"))
        .on_disabled_hover_text(if has_markers { tl!("No later audio marker") } else { tl!("No audio markers yet") });
    next_resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, has_next, tl!("Next audio marker")));
    if next_resp.clicked() {
        collected.stop_play = true;
        collected.scrub_after_actions = true;
        collected.actions.push(("animation.audio.nextMarker", json!({})));
    }
}


fn render_fps_duration_readout(ui: &mut egui::Ui, app: &PhotocraftApp, t: &Tokens, tl: &photocraft_doc::Timeline) {
    let fps_f = f64::from(tl.fps.max(1e-3));
    let scene_dur = tl.duration as f64 / fps_f;
    let text = format!("{}f @ {}fps = {:.2}s", tl.duration, format_fps(tl.fps), scene_dur);
    let audio_info = app
        .session
        .active()
        .and_then(|st| st.doc.audio.as_ref())
        .filter(|a| !a.is_empty())
        .map(|a| (a.total_duration_seconds(), a.output_sample_rate()));
    let mismatch = audio_info.is_some_and(|(adur, _)| adur > scene_dur + 0.05);
    let col = if mismatch { t.warning } else { t.text_dim };
    let tip = match audio_info {
        Some((adur, sr)) if mismatch => {
            format!("Scene duration is {scene_dur:.2}s, shorter than imported audio ({adur:.2}s @ {sr} Hz). Adjust FPS or Frames in Scene Settings.")
        }
        Some((adur, sr)) => format!("Scene duration: {scene_dur:.2}s | Audio: {adur:.2}s @ {sr} Hz"),
        None => format!("Scene duration: {} frames at {} fps = {scene_dur:.2}s", tl.duration, format_fps(tl.fps)),
    };
    ui.label(RichText::new(text).color(col).monospace()).on_hover_text(tip);
}

struct HeaderRowState<'a> {
    app: &'a PhotocraftApp,
    t: &'a Tokens,
    tl: &'a photocraft_doc::Timeline,
    active_is_anim: bool,
    active_layer: Option<LayerId>,
    active_video: Option<&'a VideoData>,
    seq_opts: &'a mut SeqImportUiOpts,
    pitch: &'a mut f32,
    frame_input: &'a mut String,
    step_input: &'a mut String,
    selection: &'a TimelineSelection,
    collected: &'a mut TimelineFrameCollect,
}

/// Values up to this threshold apply immediately; values in `101..=500` ask once per session.
pub(crate) const HIGH_STEP_HOLD_WARN_THRESHOLD: u32 = 100;

/// Pending high Step / Hold (> 100) command awaiting one-time per-session user confirmation.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PendingHighStepConfirm {
    pub label: String,
    pub value: u32,
    pub command: &'static str,
    pub params: Value,
}

fn render_step_control(
    ui: &mut egui::Ui,
    t: &Tokens,
    step: u32,
    scene_open: bool,
    step_input: &mut String,
    collected: &mut TimelineFrameCollect,
) {
    let max_step = photocraft_doc::video::MAX_STEP;
    let shorter = step.saturating_sub(1).max(1);
    if shorter != step && crate::icons::button_with_icon_size(ui, "minus", 26.0, 14.5, false, tl!("Shorter drawing step")).clicked() {
        collected.set_step_request = Some(shorter);
    }
    ui.label(RichText::new(tl!("Step")).size(11.5).color(t.text_dim));
    if scene_open {
        ui.label(RichText::new(format!("{step}")).size(11.5).color(t.text).monospace());
    } else {
        let step_id = egui::Id::unique("timeline-step-input");
        if !ui.ctx().memory(|m| m.has_focus(step_id)) {
            *step_input = step.to_string();
        }
        let s_resp = ui
            .add_sized(vec2(46.0, 26.0), egui::TextEdit::singleline(step_input).id(step_id).font(egui::FontId::proportional(11.5)))
            .on_hover_text(tl!("Drawing Step (1..=500)"));
        s_resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::TextInput, true, tl!("Drawing step")));
        let esc = ui.input(|i| i.key_pressed(egui::Key::Escape));
        let enter = ui.input(|i| i.key_pressed(egui::Key::Enter));
        if esc && (s_resp.has_focus() || s_resp.lost_focus()) {
            *step_input = step.to_string();
            ui.ctx().memory_mut(|m| m.surrender_focus(step_id));
        } else if (s_resp.has_focus() && enter) || (s_resp.lost_focus() && !esc) {
            if let Ok(n) = step_input.trim().parse::<u32>() {
                let clamped = n.clamp(1, max_step);
                if clamped != step {
                    collected.set_step_request = Some(clamped);
                }
                if enter && clamped > HIGH_STEP_HOLD_WARN_THRESHOLD {
                    ui.ctx().memory_mut(|m| m.surrender_focus(step_id));
                }
                *step_input = if clamped > HIGH_STEP_HOLD_WARN_THRESHOLD {
                    step.to_string()
                } else {
                    clamped.to_string()
                };
            } else {
                *step_input = step.to_string();
            }
        }
    }
    let longer = step.saturating_add(1).min(max_step);
    if longer != step && crate::icons::button_with_icon_size(ui, "plus", 26.0, 14.5, false, tl!("Longer drawing step")).clicked() {
        collected.set_step_request = Some(longer);
    }
}

fn render_frame_jump_input(
    ui: &mut egui::Ui,
    t: &Tokens,
    tl: &photocraft_doc::Timeline,
    scene_open: bool,
    frame_input: &mut String,
    collected: &mut TimelineFrameCollect,
) {
    ui.label(RichText::new(tl!("Frame")).color(t.text_dim));
    if scene_open {
        ui.label(RichText::new(format!("{}", tl.current + 1)).color(t.text).monospace());
    } else {
        let frame_id = egui::Id::unique("timeline-frame-jump");
        if !ui.ctx().memory(|m| m.has_focus(frame_id)) {
            *frame_input = (tl.current + 1).to_string();
        }
        let f_resp = ui
            .add(egui::TextEdit::singleline(frame_input).id(frame_id).desired_width(38.0))
            .on_hover_text(tl!("Type a frame number and press Enter to jump"));
        f_resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::TextInput, true, tl!("Current frame")));
        if f_resp.changed() {
            collected.stop_play = true;
        }
        let esc = ui.input(|i| i.key_pressed(egui::Key::Escape));
        let enter = ui.input(|i| i.key_pressed(egui::Key::Enter));
        if esc && (f_resp.has_focus() || f_resp.lost_focus()) {
            *frame_input = (tl.current + 1).to_string();
            ui.ctx().memory_mut(|m| m.surrender_focus(frame_id));
        } else if (f_resp.has_focus() && enter) || (f_resp.lost_focus() && !esc) {
            if let Ok(n) = frame_input.trim().parse::<usize>() {
                let target = n.clamp(1, tl.duration.max(1)) - 1;
                if target != tl.current {
                    collected.stop_play = true;
                    collected.force_scroll_to_playhead = true;
                    collected.actions.push(("timeline.setFrame", json!({ "frame": target })));
                } else if enter {
                    collected.force_scroll_to_playhead = true;
                }
                *frame_input = (target + 1).to_string();
            } else {
                *frame_input = (tl.current + 1).to_string();
            }
            if enter {
                ui.ctx().memory_mut(|m| m.surrender_focus(frame_id));
            }
        }
    }
    ui.label(RichText::new(format!("/ {}", tl.duration)).color(t.text).monospace());
}

#[allow(clippy::too_many_arguments)]
fn render_compact_panel_icon_button(
    ui: &mut egui::Ui,
    t: &Tokens,
    icon: &str,
    access_label: &str,
    tip: &str,
    active: bool,
    cmd_id: &'static str,
    collected: &mut TimelineFrameCollect,
) {
    let (rect, resp) = ui.allocate_exact_size(vec2(22.0, 22.0), Sense::click());
    let (fill, stroke, tint) = if active {
        (t.accent_soft, Stroke::new(1.0, t.accent), t.accent_text)
    } else if resp.hovered() {
        (t.hover, Stroke::new(1.0, t.field_border), t.text)
    } else {
        (t.field, Stroke::new(1.0, t.field_border), t.icon)
    };
    ui.painter().rect_filled(rect, egui::CornerRadius::from(t.radius_sm), fill);
    ui.painter().rect_stroke(rect, egui::CornerRadius::from(t.radius_sm), stroke, StrokeKind::Inside);
    crate::icons::paint(ui, rect, icon, 13.0, tint);
    let resp = resp.on_hover_text(tip);
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, access_label));
    if resp.clicked() {
        collected.panel_commands.push((cmd_id, true));
    } else if resp.secondary_clicked() {
        collected.panel_commands.push((cmd_id, false));
    }
}

fn render_header_row1_zoom_studios(ui: &mut egui::Ui, s: &mut HeaderRowState<'_>) -> Rect {
    let header_resp = ui.horizontal(|ui| {
        let mut linked = s.app.ui.timeline.sync_zoom_scroll;
        let was_linked = linked;
        if crate::panels::timeline_ruler::paint_zoom_link_button(ui, &mut linked).clicked() {
            s.collected.set_sync_zoom_scroll = Some(linked);
            if !was_linked && linked {
                s.collected.sync_zoom_reenabled = true;
            }
        }
        ui.label(RichText::new(tl!("Zoom")).small().color(s.t.text_dim));
        let sw = (ui.available_width() - 220.0).clamp(64.0, 140.0);
        let z_resp = crate::panels::timeline_ruler::paint_log_zoom_slider(ui, s.pitch, MIN_CELL_PITCH, MAX_CELL_PITCH, Some(sw));
        let _ = z_resp.on_hover_text(format!("Timeline Zoom: {}", crate::panels::timeline_ruler::format_pitch(*s.pitch)));
        ui.label(RichText::new(crate::panels::timeline_ruler::format_pitch(*s.pitch)).small().color(s.t.text_dim).monospace());

        let (lt_toggle, lt_open, lt_rect) =
            compact_light_table_button(ui, s.t, s.app.ui.timeline.onion.enabled, s.app.ui.timeline.onion.popup_open);
        s.collected.light_table_btn_rect = Some(lt_rect);
        if lt_toggle {
            s.collected.toggle_onion_enabled = true;
        }
        if lt_open {
            s.collected.toggle_light_table_popup = true;
        }

        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            timeline_settings_menu(
                s.app,
                ui,
                s.t,
                s.tl,
                s.pitch,
                s.app.session.auto_unlink_held,
                s.selection,
                s.collected,
            );
            let cam_set_open = crate::panel_docking::checked(s.app, "window.panel.cameraSettings").unwrap_or(false);
            render_compact_panel_icon_button(
                ui,
                s.t,
                "sliders-horizontal",
                tl!("Camera Settings"),
                tl!("Camera Settings (Left-click: Open/Focus | Right-click: Close)"),
                cam_set_open,
                "window.panel.cameraSettings",
                s.collected,
            );
            let cam_open = crate::panel_docking::checked(s.app, "window.panel.cameraStudio").unwrap_or(false);
            render_compact_panel_icon_button(
                ui,
                s.t,
                "scan",
                tl!("Camera & Graph"),
                tl!("Camera & Graph Studio (Left-click: Open/Focus | Right-click: Close)"),
                cam_open,
                "window.panel.cameraStudio",
                s.collected,
            );
            let mp_lit = multiplane_btn_lit(s.app);
            render_compact_panel_icon_button(
                ui,
                s.t,
                "perspective-crop",
                tl!("Multiplane 2.5D Studio"),
                tl!("Multiplane 2.5D Studio (Left-click: Open/Focus | Right-click: Close)"),
                mp_lit,
                "window.panel.multiplane",
                s.collected,
            );
            let afx_lit = anim_fx_btn_lit(s.app);
            render_compact_panel_icon_button(
                ui,
                s.t,
                "wand-sparkles",
                tl!("Anim FX Studio"),
                tl!("Anim FX Studio (Left-click: Open/Focus | Right-click: Close)"),
                afx_lit,
                "window.panel.animFx",
                s.collected,
            );
            let aud_open = crate::panel_docking::checked(s.app, "window.panel.audioStudio").unwrap_or(false);
            render_compact_panel_icon_button(
                ui,
                s.t,
                "audio-wave",
                tl!("Audio Studio"),
                tl!("Audio Studio (Left-click: Open/Focus | Right-click: Close)"),
                aud_open,
                "window.panel.audioStudio",
                s.collected,
            );
            render_shot_sequencer_icon_button(ui, s.t, s.app.ui.timeline.shot_sequencer.open, s.collected);
            render_fps_duration_readout(ui, s.app, s.t, s.tl);
        });
    });
    header_resp.response.rect
}

fn render_shot_sequencer_icon_button(ui: &mut egui::Ui, t: &Tokens, active: bool, collected: &mut TimelineFrameCollect) {
    let (rect, resp) = ui.allocate_exact_size(vec2(22.0, 22.0), Sense::click());
    let (fill, stroke, tint) = if active {
        (t.accent_soft, Stroke::new(1.0, t.accent), t.accent_text)
    } else if resp.hovered() {
        (t.hover, Stroke::new(1.0, t.field_border), t.text)
    } else {
        (t.field, Stroke::new(1.0, t.field_border), t.icon)
    };
    ui.painter().rect_filled(rect, egui::CornerRadius::from(t.radius_sm), fill);
    ui.painter().rect_stroke(rect, egui::CornerRadius::from(t.radius_sm), stroke, StrokeKind::Inside);
    crate::icons::paint(ui, rect, "layers", 13.0, tint);
    let resp = resp.on_hover_text(tl!("Shot Sequencer (Multi-Shot Assembly)"));
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, tl!("Shot Sequencer")));
    if resp.clicked() {
        collected.toggle_shot_sequencer = true;
    }
}

fn multiplane_btn_lit(app: &PhotocraftApp) -> bool {
    crate::panel_docking::checked(app, "window.panel.multiplane").unwrap_or(false)
        || app
            .session
            .active()
            .and_then(|st| crate::canvas::camera_overlay::active_camera_for_edit(&st.doc))
            .is_some_and(|cam| cam.multiplane.enabled)
}

fn anim_fx_btn_lit(app: &PhotocraftApp) -> bool {
    crate::panel_docking::checked(app, "window.panel.animFx").unwrap_or(false)
        || app
            .session
            .active()
            .and_then(|st| st.active_layer.and_then(|id| st.doc.layer(id)))
            .is_some_and(photocraft_doc::Layer::has_active_anim_fx)
}

fn anim_tools_lit(app: &PhotocraftApp) -> bool {
    let g = &app.ui.timeline.guides;
    crate::panel_docking::checked(app, "window.panel.animTools").unwrap_or(false)
        || app.ui.timeline.anim_color.mode != crate::panels::timeline_anim_tools::AnimColorMode::Off
        || g.inspector != crate::panels::timeline_anim_tools::CanvasInspectorMode::Off
        || g.arc.enabled
        || g.track_pins_enabled
        || !g.track_pins.is_empty()
}

fn render_loop_work_area_button(ui: &mut egui::Ui, s: &mut HeaderRowState<'_>) {
    let work_cropped = s.tl.work_start > 0 || s.tl.work_end < s.tl.duration;
    let sel_bounds = s.selection.frame_bounds();
    let has_sel = sel_bounds.is_some();
    let loop_tip = if work_cropped {
        format!("Looping {}..{} - Click to reset full scene loop", s.tl.work_start + 1, s.tl.work_end)
    } else if has_sel {
        tl!("Loop Selected Frames (Set Work Area)").to_string()
    } else {
        tl!("Select frames first, then click to loop only that range").to_string()
    };
    if ui
        .add_enabled_ui(work_cropped || has_sel, |ui| {
            crate::icons::button(ui, "rotate-cw", 22.0, work_cropped, tl!("Loop Work Area")).on_hover_text(loop_tip)
        })
        .inner
        .clicked()
    {
        if work_cropped {
            s.collected.actions.push(("timeline.setProps", json!({ "workStart": 0, "workEnd": s.tl.duration })));
        } else if let Some((ws, we)) = sel_bounds {
            s.collected
                .actions
                .push(("timeline.setProps", json!({ "workStart": ws, "workEnd": (we + 1).min(s.tl.duration) })));
        }
    }
}

fn render_delete_timeline_button(ui: &mut egui::Ui, s: &mut HeaderRowState<'_>) {
    let tip = tl!("Delete Timeline (Click: Confirm | Ctrl+Click: Delete Immediately)");
    let resp = crate::icons::button_with_icon_size_tip(ui, "trash", 20.0, 10.0, false, tl!("Delete Timeline"), false)
        .on_hover_text(tip);
    if resp.clicked() {
        if ui.input(|i| i.modifiers.ctrl || i.modifiers.command) {
            s.collected.stop_play = true;
            s.collected.actions.push(("timeline.delete", json!({})));
        } else {
            s.collected.open_delete_confirm = true;
        }
    }
}

fn render_header_row2_left(ui: &mut egui::Ui, s: &mut HeaderRowState<'_>) {
    let playing = s.app.ui.timeline.playing;
    let play_icon = if playing { "pause" } else { "play" };
    if crate::icons::button(ui, play_icon, 22.0, playing, if playing { tl!("Pause") } else { tl!("Play") }).clicked() {
        s.collected.toggle_play = true;
    }
    if crate::icons::button(ui, "square", 22.0, false, tl!("Stop")).clicked() {
        if !playing {
            s.collected.actions.push(("timeline.setFrame", json!({ "frame": 0 })));
        }
        s.collected.stop_play = true;
    }
    render_loop_work_area_button(ui, s);
    playback_speed_dropdown_button(ui, s.t, s.app.ui.timeline.playback_speed, s.collected);
    if crate::icons::button(ui, "chevron-left", 22.0, false, tl!("Previous frame")).clicked() {
        s.collected.stop_play = true;
        s.collected.scrub_after_actions = true;
        s.collected.actions.push(("timeline.previousFrame", json!({})));
    }
    render_frame_jump_input(ui, s.t, s.tl, s.app.ui.timeline.scene.open, s.frame_input, s.collected);
    if crate::icons::button(ui, "chevron-right", 22.0, false, tl!("Next frame")).clicked() {
        s.collected.stop_play = true;
        s.collected.scrub_after_actions = true;
        s.collected.actions.push(("timeline.nextFrame", json!({})));
    }
    ui.label(RichText::new(format!("{:.2}s", s.tl.time())).color(s.t.text_dim).monospace());
    marker_toolbar_buttons(ui, s.t, s.app.session.active().and_then(|st| st.doc.audio.as_ref()), s.tl.current, s.collected);

    let mut anim_out = crate::panels::timeline_anim_tools::AnimToolsCollect::default();
    let active_cleanup = s
        .app
        .session
        .active()
        .and_then(|st| st.active_layer.and_then(|lid| st.doc.layer(lid)))
        .is_some_and(crate::panels::timeline_anim_tools::is_cleanup_layer);
    crate::panels::timeline_anim_tools::cleanup_toolbar_button(ui, s.t, active_cleanup, &mut anim_out);
    if anim_out.stop {
        s.collected.stop_play = true;
    }
    s.collected.anim_tools = anim_out;

    render_compact_panel_icon_button(
        ui,
        s.t,
        "palette",
        tl!("Animation Tools"),
        tl!("Animation Tools (Color Suite, Motion Guides, Pose Bank, Blueprint) - Left-click: Open/Focus | Right-click: Close"),
        anim_tools_lit(s.app),
        "window.panel.animTools",
        s.collected,
    );

    render_cache_work_area_button(ui, s);
    if s.app.session.active().is_some_and(|st| photocraft_engine::video_cmds::doc_has_linked_video(&st.doc)) {
        preview_quality_switcher(ui, s.t, s.collected);
    }
}

struct PlaybackCacheStatsBreakdown {
    ram_mb: f64,
    ram_frames: usize,
    vram_mb: f64,
    vram_frames: usize,
    disk_mb: f64,
    disk_frames: usize,
    clear_enabled: bool,
}

impl PlaybackCacheStatsBreakdown {
    fn format_compact(&self) -> String {
        if self.disk_frames > 0 {
            format!(
                "RAM: {:.1} MB ({}f) | VRAM: {:.1} MB ({}f) | Disk: {:.1} MB ({}f)",
                self.ram_mb, self.ram_frames, self.vram_mb, self.vram_frames, self.disk_mb, self.disk_frames
            )
        } else {
            format!(
                "RAM: {:.1} MB ({}f) | VRAM: {:.1} MB ({}f)",
                self.ram_mb, self.ram_frames, self.vram_mb, self.vram_frames
            )
        }
    }
}

fn playback_cache_stats_summary(app: &PhotocraftApp) -> PlaybackCacheStatsBreakdown {
    const MIB: f64 = 1024.0 * 1024.0;
    let l1_bytes = app.playback_cache.total_bytes() as u64;
    let l1_len = app.playback_cache.len();
    let (l0_bytes, l0_len) = app.gpu.as_ref().map_or((0, 0), |g| g.playback_cache_stats());
    let (cpu_cam_bytes, cpu_cam_len) = crate::canvas::camera_overlay::camera_frame_cache_stats_live();
    let ram_bytes = l1_bytes.saturating_add(cpu_cam_bytes as u64);
    let ram_frames = l1_len.saturating_add(cpu_cam_len);
    let (l2_bytes, l2_len, clear_enabled) = if app.ui.timeline.cache_keep_on_disk {
        let (eb, el) = app.playback_cache.ephemeral_disk_bytes_and_len();
        let active_has = app
            .session
            .active()
            .is_some_and(|st| app.playback_cache.active_doc_has_entries(st.doc.id));
        (eb, el, active_has || l0_len > 0 || cpu_cam_len > 0)
    } else {
        let (db, dl) = app.playback_cache.disk_bytes_and_len();
        let any = app.playback_cache.has_any_entries() || l0_len > 0 || cpu_cam_len > 0;
        (db, dl, any)
    };
    PlaybackCacheStatsBreakdown {
        ram_mb: ram_bytes as f64 / MIB,
        ram_frames,
        vram_mb: l0_bytes as f64 / MIB,
        vram_frames: l0_len,
        disk_mb: l2_bytes as f64 / MIB,
        disk_frames: l2_len,
        clear_enabled,
    }
}

fn selected_cache_frames(selection: &TimelineSelection, doc_len: usize) -> Vec<usize> {
    const MAX_SELECTED_SCAN: usize = 4_096;
    match selection {
        TimelineSelection::None => Vec::new(),
        TimelineSelection::Drawing(map) => {
            let mut set = BTreeSet::new();
            for frames in map.values() {
                for &f in frames {
                    if f < doc_len {
                        set.insert(f);
                        if set.len() >= MAX_SELECTED_SCAN {
                            return set.into_iter().collect();
                        }
                    }
                }
            }
            set.into_iter().collect()
        }
        TimelineSelection::Audio { start, end, .. } => {
            let max_idx = doc_len.saturating_sub(1);
            let hi = (*end).min(max_idx);
            let lo = (*start).min(hi);
            (lo..=hi).take(MAX_SELECTED_SCAN).collect()
        }
        TimelineSelection::Camera(frames) => frames.iter().copied().filter(|&f| f < doc_len).take(MAX_SELECTED_SCAN).collect(),
    }
}

fn cache_segmented_button(
    ui: &mut egui::Ui,
    t: &Tokens,
    label: &str,
    a11y_label: &str,
    selected: bool,
    neutral_fill: bool,
    enabled: bool,
) -> egui::Response {
    let (fill, fg, stroke) = if selected && neutral_fill {
        (t.card_border, t.text, egui::Stroke::new(1.0, t.field_border))
    } else if selected {
        (t.primary_bg, t.primary_text, egui::Stroke::NONE)
    } else {
        (t.field, t.text_dim, egui::Stroke::NONE)
    };
    let btn = egui::Button::new(RichText::new(label).small().color(fg))
        .fill(fill)
        .stroke(stroke)
        .corner_radius(egui::CornerRadius::same(t.radius_sm as u8))
        .min_size(vec2(0.0, 20.0));
    let resp = ui.add_enabled(enabled, btn);
    let accessible = a11y_label.to_string();
    resp.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Button, enabled, accessible.clone()));
    resp
}

fn cache_auto_subtitle(app: &PhotocraftApp, doc: &Document) -> &'static str {
    use crate::canvas::playback_cache::{doc_is_heavy_scene, doc_is_pure_linked_sequence};
    if doc_is_heavy_scene(app, doc) {
        tl!("Auto: Active (FX/Cam)")
    } else if doc_is_pure_linked_sequence(app, doc) {
        tl!("Auto: Standby (linked seq)")
    } else {
        tl!("Auto: Standby (light scene)")
    }
}

fn cache_status_badge(app: &PhotocraftApp, t: &Tokens, doc: &Document) -> (String, egui::Color32) {
    if app.ui.timeline.cache_mode == PlaybackCacheMode::Off {
        (tl!("Off").to_string(), t.text_dim)
    } else if let Some((done, total)) = app.playback_prerender.is_work_area_running() {
        (format!("Caching {done}/{total}"), t.accent_text)
    } else if app
        .playback_prerender
        .paused_progress(doc.id, app.ui.timeline.camera_view_active, photocraft_engine::linked_seq_cache::preview_divisor())
        .is_some()
    {
        (tl!("Paused").to_string(), t.warning)
    } else if app.playback_prerender.is_idle_running() {
        (tl!("Active").to_string(), t.accent_text)
    } else if crate::canvas::playback_cache::doc_effective_auto_cache_idle(app, doc) {
        (tl!("Active").to_string(), t.text)
    } else {
        (tl!("Standby").to_string(), t.text_dim)
    }
}

fn render_cache_popover_header(
    ui: &mut egui::Ui,
    s: &HeaderRowState<'_>,
    doc: &Document,
    summary: Option<crate::canvas::playback_cache::CacheTargetSummary>,
) {
    let quality = match photocraft_engine::linked_seq_cache::preview_divisor() {
        2 => "1/2",
        4 => "1/4",
        _ => "Full",
    };
    let target = if summary.is_some_and(|sum| sum.is_camera_mode) { "Cam" } else { "Canvas" };
    let (badge, badge_color) = cache_status_badge(s.app, s.t, doc);
    ui.horizontal(|ui| {
        ui.label(RichText::new(format!("{target} | {quality}")).color(s.t.text));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(RichText::new(badge).small().color(badge_color).monospace());
        });
    });
}

fn render_cache_mode_row(ui: &mut egui::Ui, s: &mut HeaderRowState<'_>, doc: &Document) {
    let cur = s.app.ui.timeline.cache_mode;
    let choices = [
        (PlaybackCacheMode::Off, tl!("Off"), "Cache Mode: Off", true),
        (PlaybackCacheMode::Manual, tl!("Manual"), "Cache Mode: Manual", false),
        (PlaybackCacheMode::Auto, tl!("Auto"), "Cache Mode: Auto", false),
        (PlaybackCacheMode::On, tl!("On"), "Cache Mode: On", false),
    ];
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 3.0;
        for (mode, label, a11y, neutral) in choices {
            let selected = cur == mode;
            if cache_segmented_button(ui, s.t, label, a11y, selected, neutral, true).clicked() && !selected {
                s.collected.set_cache_mode = Some(mode);
            }
        }
    });
    if cur == PlaybackCacheMode::Auto {
        ui.label(RichText::new(cache_auto_subtitle(s.app, doc)).small().color(s.t.text_dim));
    }
}

fn render_cache_job_strip(ui: &mut egui::Ui, s: &mut HeaderRowState<'_>, doc: &Document) {
    if let Some((done, total)) = s.app.playback_prerender.is_work_area_running() {
        let frac = if total > 0 { (done as f32 / total as f32).clamp(0.0, 1.0) } else { 0.0 };
        ui.add(egui::ProgressBar::new(frac).desired_height(5.0));
        ui.horizontal(|ui| {
            let pause_btn = egui::Button::image_and_text(
                crate::icons::image("pause", 12.0, s.t.text),
                RichText::new(tl!("Pause")).small().color(s.t.text),
            );
            if ui.add(pause_btn).clicked() {
                s.collected.pause_prerender = true;
            }
            let cancel_btn = egui::Button::image_and_text(
                crate::icons::image("x", 12.0, s.t.text_dim),
                RichText::new(tl!("Cancel")).small().color(s.t.text_dim),
            );
            if ui.add(cancel_btn).clicked() {
                s.collected.cancel_prerender = true;
            }
        });
    } else if let Some((done, total)) = s.app.playback_prerender.paused_progress(
        doc.id,
        s.app.ui.timeline.camera_view_active,
        photocraft_engine::linked_seq_cache::preview_divisor(),
    ) {
        let rem = total.saturating_sub(done);
        let can_resume = s.app.ui.timeline.cache_mode != PlaybackCacheMode::Off;
        let fg = if can_resume { s.t.text } else { s.t.text_dim };
        ui.horizontal(|ui| {
            let resume_btn = egui::Button::image_and_text(
                crate::icons::image("play", 12.0, fg),
                RichText::new(format!("Resume ({rem} left)")).small().color(fg),
            );
            if ui.add_enabled(can_resume, resume_btn).clicked() {
                s.collected.resume_prerender = true;
                ui.close();
            }
            if crate::icons::button(ui, "x", 20.0, false, tl!("Discard paused cache job")).clicked() {
                s.collected.discard_paused_prerender = true;
            }
        });
    }
}

fn render_cache_manual_scopes(
    ui: &mut egui::Ui,
    s: &mut HeaderRowState<'_>,
    summary: Option<crate::canvas::playback_cache::CacheTargetSummary>,
) {
    use crate::canvas::playback_cache::PreRenderScope;

    let enabled = s.app.ui.timeline.cache_mode != PlaybackCacheMode::Off && summary.is_some();
    let len = s.tl.duration.max(1);
    let has_sel = s.selection.frame_bounds().is_some();
    let sel_frames = if has_sel { selected_cache_frames(s.selection, len) } else { Vec::new() };
    let ws = s.tl.work_start.min(len - 1);
    let we = s.tl.work_end.clamp(ws + 1, len);
    let work_len = we - ws;
    let fit_tip = summary.map_or_else(
        || tl!("Cache frames starting at playhead").to_string(),
        |sum| format!("Cache up to ~{} frames from playhead (fit RAM)", sum.ram_frame_cap),
    );
    let sel_tip = match summary {
        Some(sum) if sel_frames.len() > sum.max_safe_frames => {
            format!("{} selected (capped to {})", sel_frames.len(), sum.max_safe_frames)
        }
        _ if has_sel => format!("Cache {} selected frames", sel_frames.len()),
        _ => tl!("Select timeline frames first").to_string(),
    };
    let wa_tip = match summary {
        Some(sum) if work_len > sum.max_safe_frames => {
            format!("{work_len} frames (capped to {})", sum.max_safe_frames)
        }
        _ => format!("Cache Work Area ({work_len} frames)"),
    };
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 3.0;
        if ui
            .add_enabled(enabled, egui::Button::new(RichText::new(tl!("From Playhead")).small()))
            .on_hover_text(fit_tip)
            .clicked()
        {
            s.collected.start_prerender = Some(PreRenderScope::FromPlayheadFitRam);
            ui.close();
        }
        if ui
            .add_enabled(enabled && has_sel && !sel_frames.is_empty(), egui::Button::new(RichText::new(tl!("Selected")).small()))
            .on_hover_text(sel_tip)
            .clicked()
        {
            s.collected.start_prerender = Some(PreRenderScope::SelectedFrames(sel_frames));
            ui.close();
        }
        if ui
            .add_enabled(enabled, egui::Button::new(RichText::new(tl!("Work Area")).small()))
            .on_hover_text(wa_tip)
            .clicked()
        {
            s.collected.start_prerender = Some(PreRenderScope::WorkArea);
            ui.close();
        }
    });
}

fn short_cache_folder_name(path: &std::path::Path) -> String {
    path.file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty())
        .map_or_else(|| path.to_string_lossy().into_owned(), str::to_string)
}

fn render_cache_disk_limit_row(ui: &mut egui::Ui, s: &mut HeaderRowState<'_>) {
    use crate::canvas::playback_cache_disk::{MAX_DISK_LIMIT_GB, MIN_DISK_LIMIT_GB};
    let cur_gb = s.app.ui.timeline.cache_disk_limit_gb;
    let budget = s.app.playback_cache.persistent_disk_stats(None).budget;
    ui.horizontal(|ui| {
        let lbl = ui.label(RichText::new(tl!("Disk:")).small().color(s.t.text_dim));
        for (gb, label, a11y) in [
            (4u32, "4G", "Disk Limit: 4 GB"),
            (8u32, "8G", "Disk Limit: 8 GB"),
            (16u32, "16G", "Disk Limit: 16 GB"),
            (32u32, "32G", "Disk Limit: 32 GB"),
        ] {
            if cache_segmented_button(ui, s.t, label, a11y, cur_gb == gb, false, true).clicked() && cur_gb != gb {
                s.collected.set_cache_disk_limit_gb = Some(gb);
            }
        }
        let buf_id = egui::Id::unique("pb-cache-disk-gb-buf");
        let cur_text = cur_gb.to_string();
        let mut buf = ui.ctx().data_mut(|d| d.get_temp::<String>(buf_id)).unwrap_or_else(|| {
            if s.app.ui.timeline.cache_disk_input_buf.is_empty() {
                cur_text.clone()
            } else {
                s.app.ui.timeline.cache_disk_input_buf.clone()
            }
        });
        let edit_resp = ui.add(
            egui::TextEdit::singleline(&mut buf)
                .id(egui::Id::unique("pb-cache-disk-gb-edit"))
                .desired_width(36.0)
                .font(egui::TextStyle::Small),
        ).labelled_by(lbl.id);
        let commit = edit_resp.lost_focus();
        if commit {
            if let Ok(parsed) = buf.trim().parse::<u32>() {
                let clamped = parsed.clamp(MIN_DISK_LIMIT_GB, MAX_DISK_LIMIT_GB);
                if clamped != cur_gb {
                    s.collected.set_cache_disk_limit_gb = Some(clamped);
                }
                buf = clamped.to_string();
            } else {
                buf = cur_text;
            }
        } else if !edit_resp.has_focus() && buf != cur_text {
            buf = cur_text;
        }
        ui.ctx().data_mut(|d| d.insert_temp(buf_id, buf));
    });
    let info_text = match budget.free_bytes {
        Some(free) => {
            let free_gb = free / (1024 * 1024 * 1024);
            format!("Free: {free_gb}G | Max: {}G", budget.max_allowed_gb)
        }
        None => format!("Max: {MAX_DISK_LIMIT_GB}G"),
    };
    ui.label(RichText::new(info_text).small().color(s.t.text_dim));
}

fn render_cache_folder_row(ui: &mut egui::Ui, s: &mut HeaderRowState<'_>) {
    let root = crate::canvas::playback_cache::effective_persistent_cache_root(s.app);
    let (display_name, full_path) = match root.as_deref() {
        Some(p) => (short_cache_folder_name(p), p.to_string_lossy().into_owned()),
        None => (tl!("Unavailable").to_string(), String::new()),
    };
    ui.horizontal(|ui| {
        ui.label(RichText::new(tl!("Folder:")).small().color(s.t.text_dim));
        let name_lbl = ui.label(RichText::new(display_name).small().color(s.t.text));
        if !full_path.is_empty() {
            name_lbl.on_hover_text(full_path);
        }
        if ui.small_button(tl!("Pick")).clicked() {
            s.collected.pick_cache_folder = true;
        }
        if ui.add_enabled(root.is_some(), egui::Button::new(RichText::new(tl!("Open")).small())).clicked() {
            s.collected.open_cache_folder = true;
        }
    });
}

fn render_cache_import_row(ui: &mut egui::Ui, s: &mut HeaderRowState<'_>, doc: &Document) {
    let doc_path = s
        .app
        .session
        .documents()
        .iter()
        .find(|st| st.doc.id == doc.id)
        .and_then(|st| st.path.as_deref())
        .filter(|p| !p.trim().is_empty());
    let imported_dir = doc_path.and_then(|p| {
        let norm = crate::canvas::playback_cache_disk::normalize_doc_path_key(p);
        s.app
            .ui
            .timeline
            .cache_imported_folders
            .get(&norm)
            .or_else(|| s.app.ui.timeline.cache_imported_folders.get(p))
            .map(String::as_str)
    });
    ui.horizontal(|ui| {
        let import_btn = egui::Button::new(RichText::new(tl!("Import")).small());
        let resp = ui.add_enabled(doc_path.is_some(), import_btn).on_hover_text(if doc_path.is_some() {
            tl!("Link a relocated project cache folder in place")
        } else {
            tl!("Save this document first to import a cache folder")
        });
        if resp.clicked() {
            s.collected.import_cache_folder = true;
        }
        if let Some(dir_str) = imported_dir {
            let short = short_cache_folder_name(std::path::Path::new(dir_str));
            ui.label(RichText::new(short).small().color(s.t.text_dim)).on_hover_text(dir_str);
            let unlink_btn = egui::Button::image(crate::icons::image("x", 11.0, s.t.text_dim)).frame(false);
            if ui.add(unlink_btn).on_hover_text(tl!("Unlink imported cache folder (keeps files on disk)")).clicked() {
                s.collected.unlink_imported_cache = true;
            }
        }
    });
}

fn render_cache_purge_row(ui: &mut egui::Ui, s: &mut HeaderRowState<'_>) {
    let now = ui.ctx().input(|i| i.time);
    let confirming = now < s.app.ui.timeline.cache_purge_confirm_until;
    let (label, color) = if confirming {
        (tl!("Confirm Purge?"), s.t.warning)
    } else {
        (tl!("Purge All"), s.t.text_dim)
    };
    let btn = egui::Button::new(RichText::new(label).small().color(color));
    if ui.add(btn).on_hover_text(tl!("Delete all persistent project caches")).clicked() {
        if confirming {
            s.collected.purge_all_disk_cache = true;
            s.collected.set_cache_purge_confirm_until = Some(0.0);
        } else {
            s.collected.set_cache_purge_confirm_until = Some(now + 5.0);
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn render_cache_disk_persistence_options(ui: &mut egui::Ui, s: &mut HeaderRowState<'_>, doc: &Document) {
    let mut keep_on_disk = s.app.ui.timeline.cache_keep_on_disk;
    if ui
        .checkbox(&mut keep_on_disk, tl!("Keep on Disk"))
        .on_hover_text(tl!("Persist cached frames for saved documents across restarts"))
        .changed()
    {
        s.collected.set_cache_keep_on_disk = Some(keep_on_disk);
    }
    if keep_on_disk {
        render_cache_disk_limit_row(ui, s);
        render_cache_folder_row(ui, s);
        render_cache_import_row(ui, s, doc);
        render_cache_purge_row(ui, s);
    }
}

#[cfg(target_arch = "wasm32")]
fn render_cache_disk_persistence_options(_ui: &mut egui::Ui, _s: &mut HeaderRowState<'_>, _doc: &Document) {}

fn render_cache_options_section(ui: &mut egui::Ui, s: &mut HeaderRowState<'_>, doc: &Document) {
    let tl_ui = &s.app.ui.timeline;
    let mode = tl_ui.cache_mode;
    let bar = tl_ui.cache_bar_visibility;
    let range = tl_ui.cache_auto_range;
    let ram_mb = tl_ui.cache_ram_limit_mb;
    let spill_override = tl_ui.cache_disk_spill;
    let is_custom = mode != PlaybackCacheMode::Auto
        || bar != CacheBarVisibility::Hidden
        || range != PlaybackCacheAutoRange::NearPlayhead
        || ram_mb != DEFAULT_CACHE_RAM_LIMIT_MB
        || spill_override.is_some()
        || tl_ui.cache_keep_on_disk
        || tl_ui.cache_disk_limit_gb != crate::canvas::playback_cache_disk::DEFAULT_DISK_LIMIT_GB
        || tl_ui.cache_custom_dir.is_some();
    let range_enabled = matches!(mode, PlaybackCacheMode::Auto | PlaybackCacheMode::On);
    let spill_enabled = mode != PlaybackCacheMode::Off;
    let mut disk_spill = crate::canvas::playback_cache::doc_effective_disk_spill(s.app, doc);
    let spill_label = if spill_override.is_none() {
        format!("{} (Auto)", tl!("Disk Spill (L2)"))
    } else {
        tl!("Disk Spill (L2)").to_string()
    };

    egui::CollapsingHeader::new(tl!("Options"))
        .id_salt("pb-cache-opts")
        .default_open(false)
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new(tl!("Bar:")).small().color(s.t.text_dim));
                for (vis, lbl, a11y) in [
                    (CacheBarVisibility::Hidden, tl!("Off"), "Cache Bar: Off"),
                    (CacheBarVisibility::AudioStudioOnly, tl!("Audio"), "Cache Bar: Audio Studio"),
                    (CacheBarVisibility::TimelineAndAudioStudio, tl!("Both"), "Cache Bar: Timeline and Audio Studio"),
                ] {
                    if cache_segmented_button(ui, s.t, lbl, a11y, bar == vis, false, true).clicked() && bar != vis {
                        s.collected.set_cache_bar_visibility = Some(vis);
                    }
                }
            });
            ui.horizontal(|ui| {
                ui.label(RichText::new(tl!("Auto Range:")).small().color(s.t.text_dim));
                for (r, lbl, a11y) in [
                    (PlaybackCacheAutoRange::NearPlayhead, tl!("Playhead"), "Auto Range: Playhead"),
                    (PlaybackCacheAutoRange::WorkArea, tl!("Work Area"), "Auto Range: Work Area"),
                ] {
                    if cache_segmented_button(ui, s.t, lbl, a11y, range == r, false, range_enabled).clicked() && range != r {
                        s.collected.set_cache_auto_range = Some(r);
                    }
                }
            });
            ui.horizontal(|ui| {
                ui.label(RichText::new(tl!("RAM:")).small().color(s.t.text_dim));
                for (mb, lbl, a11y) in [
                    (512u32, "512M", "RAM Limit: 512 MB"),
                    (1024u32, "1G", "RAM Limit: 1 GB"),
                    (2048u32, "2G", "RAM Limit: 2 GB"),
                    (4096u32, "4G", "RAM Limit: 4 GB"),
                ] {
                    if cache_segmented_button(ui, s.t, lbl, a11y, ram_mb == mb, false, true).clicked() && ram_mb != mb {
                        s.collected.set_cache_ram_limit_mb = Some(mb);
                    }
                }
            });
            if ui
                .add_enabled(spill_enabled, egui::Checkbox::new(&mut disk_spill, spill_label))
                .on_hover_text(tl!("Auto enables L2 spill only for heavy scenes"))
                .changed()
            {
                s.collected.set_cache_disk_spill = Some(disk_spill);
            }
            render_cache_disk_persistence_options(ui, s, doc);
            if is_custom && ui.small_button(tl!("Reset")).clicked() {
                s.collected.reset_cache_policy_auto = true;
            }
        });
}

fn render_cache_memory_section(
    ui: &mut egui::Ui,
    t: &Tokens,
    stats: &PlaybackCacheStatsBreakdown,
    summary: Option<crate::canvas::playback_cache::CacheTargetSummary>,
    persist_stats: Option<crate::canvas::playback_cache_disk::PersistentDiskStats>,
) {
    let header_mb = stats.ram_mb + stats.vram_mb + if persist_stats.is_some() { 0.0 } else { stats.disk_mb };
    egui::CollapsingHeader::new(format!("Memory | {header_mb:.1} MB"))
        .id_salt("pb-cache-mem")
        .default_open(false)
        .show(ui, |ui| {
            ui.label(RichText::new(stats.format_compact()).small().color(t.text_dim));
            if let Some(ps) = persist_stats {
                const MIB: f64 = 1024.0 * 1024.0;
                const GIB: f64 = 1024.0 * MIB;
                let proj_mb = ps.active_project_bytes as f64 / MIB;
                let tot_mb = ps.total_bytes as f64 / MIB;
                let lim_gb = ps.budget.effective_limit_bytes as f64 / GIB;
                ui.label(RichText::new(format!("Disk: {proj_mb:.0} MB proj | {tot_mb:.0} MB / {lim_gb:.1} GB")).small().color(t.text_dim));
            }
            if let Some(sum) = summary {
                let cap_text = if sum.disk_spill_active {
                    format!("Cap: ~{} RAM + L2 ({} max)", sum.ram_frame_cap, sum.max_safe_frames)
                } else {
                    format!("Cap: ~{} RAM frames", sum.ram_frame_cap)
                };
                ui.label(RichText::new(cap_text).small().color(t.text_dim));
            }
        });
}

fn render_cache_popover_contents(ui: &mut egui::Ui, s: &mut HeaderRowState<'_>, doc: &Document) {
    ui.set_min_width(240.0);
    ui.set_max_width(275.0);
    let ppp = ui.ctx().pixels_per_point().max(1.0);
    let summary = crate::canvas::playback_cache::cache_target_summary(s.app, doc, ppp);
    let stats = playback_cache_stats_summary(s.app);
    let persist_stats = s
        .app
        .ui
        .timeline
        .cache_keep_on_disk
        .then(|| s.app.playback_cache.persistent_disk_stats(Some(doc.id)));

    render_cache_popover_header(ui, s, doc, summary);
    render_cache_mode_row(ui, s, doc);
    render_cache_job_strip(ui, s, doc);
    ui.separator();
    render_cache_manual_scopes(ui, s, summary);
    ui.separator();
    render_cache_options_section(ui, s, doc);
    render_cache_memory_section(ui, s.t, &stats, summary, persist_stats);
    ui.separator();
    let clear_tint = if stats.clear_enabled { s.t.text } else { s.t.text_dim };
    let clear_btn = egui::Button::image_and_text(
        crate::icons::image("trash", 12.0, clear_tint),
        RichText::new(tl!("Clear Cache")).small().color(clear_tint),
    );
    if ui.add_enabled(stats.clear_enabled, clear_btn).clicked() {
        s.collected.clear_playback_cache = true;
        ui.close();
    }
}

fn render_cache_gauge_button(
    ui: &mut egui::Ui,
    t: &Tokens,
    selected: bool,
    dimmed: bool,
    tip: &str,
) -> egui::Response {
    let (rect, _) = ui.allocate_exact_size(egui::Vec2::splat(22.0), Sense::empty());
    let resp = ui.interact(rect, ui.make_persistent_id("tl-pb-cache-btn"), Sense::click());
    let tint = if selected {
        ui.painter().rect_filled(rect, egui::CornerRadius::from(t.radius_sm), t.accent_soft);
        ui.painter().rect_stroke(
            rect,
            egui::CornerRadius::from(t.radius_sm),
            Stroke::new(1.0, t.accent_border),
            StrokeKind::Inside,
        );
        t.accent_text
    } else if resp.hovered() {
        ui.painter().rect_filled(rect, egui::CornerRadius::from(t.radius_sm), t.hover);
        if dimmed { t.text_dim } else { t.text }
    } else if dimmed {
        t.text_dim
    } else {
        t.icon
    };
    crate::icons::paint(ui, rect, "gauge", 11.0, tint);
    let enabled = ui.is_enabled();
    let label = tip.to_string();
    resp.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Button, enabled, label.clone()));
    resp.on_hover_text(tip)
}

fn render_cache_work_area_button(ui: &mut egui::Ui, s: &mut HeaderRowState<'_>) {
    let active_doc = s.app.session.active().map(|st| st.doc.clone());
    let eligible = active_doc
        .as_ref()
        .is_some_and(|doc| crate::canvas::playback_cache::doc_can_cache_work_area(s.app, doc));
    let running = s.app.playback_prerender.is_work_area_running();
    let cur_div = photocraft_engine::linked_seq_cache::preview_divisor();
    let paused = active_doc
        .as_ref()
        .and_then(|doc| s.app.playback_prerender.paused_progress(doc.id, s.app.ui.timeline.camera_view_active, cur_div));
    let cache_off = s.app.ui.timeline.cache_mode == PlaybackCacheMode::Off;
    let tip = if cache_off {
        tl!("Playback Cache: Off (Click for options)").to_string()
    } else if running.is_some() {
        tl!("Caching frames... (Left-click: options | Right-click: pause)").to_string()
    } else if let Some((done, total)) = paused {
        format!("Cache paused {done}/{total} (Left-click: options | Right-click: resume)")
    } else {
        tl!("Playback Cache options and pre-render").to_string()
    };
    ui.add_enabled_ui(eligible || running.is_some() || paused.is_some(), |ui| {
        let btn_resp = render_cache_gauge_button(ui, s.t, running.is_some(), cache_off && running.is_none(), &tip);
        if paused.is_some() {
            let dot = pos2(btn_resp.rect.right() - 4.0, btn_resp.rect.top() + 4.0);
            ui.painter().circle_filled(dot, 2.5, s.t.warning);
        }
        if btn_resp.secondary_clicked() {
            if running.is_some() {
                s.collected.pause_prerender = true;
            } else if paused.is_some() {
                s.collected.resume_prerender = true;
            }
        }
        if let Some(doc) = active_doc.as_ref() {
            egui::Popup::menu(&btn_resp)
                .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                .show(|ui| {
                    render_cache_popover_contents(ui, s, doc);
                });
        }
        if let Some((done, total)) = running {
            ui.label(RichText::new(format!("{done}/{total}")).small().color(s.t.accent_text).monospace());
        }
    });
}

fn render_header_row2_transport_tools(ui: &mut egui::Ui, s: &mut HeaderRowState<'_>) {
    ui.horizontal(|ui| {
        render_header_row2_left(ui, s);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            render_delete_timeline_button(ui, s);
            if crate::widgets::secondary_button(ui, tl!("Scene Settings"), 0.0).clicked() {
                s.collected.scene_open = true;
            }
        });
    });
}

fn render_header_row3_layers_tracks(ui: &mut egui::Ui, s: &mut HeaderRowState<'_>) {
    ui.horizontal_wrapped(|ui| {
        if crate::widgets::secondary_button(ui, tl!("New Layer"), 0.0).clicked() {
            s.collected.stop_play = true;
            s.collected.actions.push(("layer.new.layer", json!({})));
        }
        if crate::widgets::secondary_button(ui, tl!("New Static Layer"), 0.0).clicked() {
            s.collected.stop_play = true;
            s.collected.actions.push(("layer.new.staticLayer", json!({})));
        }
        view_mode_dropdown_button(ui, s.t, s.app.ui.timeline.view_mode, s.app.ui.timeline.stack_include_static, s.collected);
        ui.add_space(32.0);

        let mut audio_out = crate::panels::timeline_audio::AudioMenuResult::default();
        crate::panels::timeline_audio::audio_toolbar_dropdown(
            ui,
            s.t,
            s.app.session.active().and_then(|st| st.doc.audio.as_ref()),
            s.tl,
            crate::panels::timeline_audio::AudioToolbarOpts {
                in_frames: s.app.ui.timeline.audio_waveform_in_frames,
                slip_open: s.app.ui.timeline.audio_slip_open,
                scrub_enabled: s.app.ui.timeline.audio_scrub_enabled,
                scrub_exact_frame: s.app.ui.timeline.audio_scrub_exact_frame,
                scrub_mute_backward: s.app.ui.timeline.audio_scrub_mute_backward,
                scrub_volume: s.app.ui.timeline.audio_scrub_volume,
                scrub_window_ms: s.app.ui.timeline.audio_scrub_window_ms,
            },
            &mut audio_out,
        );
        s.collected.merge_audio(audio_out);

        let mut cam_out = crate::panels::timeline_camera::CameraMenuResult::default();
        let doc_ref_cam = s.app.session.active().map(|st| &*st.doc);
        let cam_locks = s
            .app
            .session
            .active()
            .and_then(|st| {
                let cam = crate::canvas::camera_overlay::active_camera_for_edit(&st.doc)?;
                Some(s.app.session.camera_channel_locks(st.doc.id, cam.id))
            })
            .unwrap_or_default();
        let cam_popup_open = crate::panel_docking::checked(s.app, "window.panel.cameraQuick").unwrap_or(false);
        let cam_state = build_camera_dropdown_state(s.app, doc_ref_cam, s.tl, cam_locks, cam_popup_open);
        crate::panels::timeline_camera::camera_toolbar_dropdown(ui, s.t, &cam_state, &mut cam_out);
        s.collected.merge_camera(cam_out);

        let presets_open = crate::panel_docking::checked(s.app, "window.panel.cameraPresets").unwrap_or(false);
        render_compact_panel_icon_button(
            ui,
            s.t,
            "sparkles",
            tl!("Camera Presets"),
            tl!("Camera Presets (Left-click: Open/Focus | Right-click: Close)"),
            presets_open,
            "window.panel.cameraPresets",
            s.collected,
        );

        let mut afx_out = crate::panels::anim_fx_studio::AnimFxQuickMenuResult::default();
        crate::panels::anim_fx_studio::anim_fx_toolbar_dropdown(s.app, ui, s.t, s.selection, &mut afx_out);
        s.collected.merge_anim_fx_quick(afx_out);

        let motion_lit = crate::panel_docking::checked(s.app, "window.panel.layerMotion").unwrap_or(false)
            || s.app
                .session
                .active()
                .and_then(|st| st.active_layer.and_then(|id| st.doc.layer(id)))
                .is_some_and(photocraft_doc::Layer::has_active_anim_motion);
        render_compact_panel_icon_button(
            ui,
            s.t,
            "move",
            tl!("Layer Motion"),
            tl!("Layer Motion (Left-click: Open/Focus | Right-click: Close)"),
            motion_lit,
            "window.panel.layerMotion",
            s.collected,
        );
    });
}

fn render_duplicate_cel_button(ui: &mut egui::Ui, multi_sel: bool, cur: usize, targets_json: &Value, collected: &mut TimelineFrameCollect) {
    if multi_sel {
        let dup_resp = crate::icons::button_with_icon_size(ui, "copy", 26.0, 14.5, false, tl!("Duplicate cel"));
        egui::Popup::menu(&dup_resp).close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside).show(|ui| {
            ui.set_min_width(175.0);
            if ui.button(tl!("Duplicate In-Place")).clicked() {
                collected.stop_play = true;
                collected.actions.push(("animation.duplicateCel", json!({ "targets": targets_json, "mode": "inPlace" })));
                ui.close();
            }
            if ui.button(tl!("Duplicate as Block")).clicked() {
                collected.stop_play = true;
                collected.actions.push(("animation.duplicateCel", json!({ "targets": targets_json, "mode": "block" })));
                ui.close();
            }
        });
    } else if crate::icons::button_with_icon_size(ui, "copy", 26.0, 14.5, false, tl!("Duplicate cel")).clicked() {
        collected.stop_play = true;
        collected.actions.push(("animation.duplicateCel", json!({ "frame": cur, "after": true, "useStep": true })));
    }
}

fn render_cel_kind_controls(
    ui: &mut egui::Ui,
    t: &Tokens,
    current_kind: Option<CelKind>,
    targets_json: &Value,
    popup_open: bool,
    collected: &mut TimelineFrameCollect,
) {
    for (letter, kind_id, kind_val, access_label, tip) in [
        ("K", "key", CelKind::Key, tl!("Set Key"), tl!("Classify selected cel(s) as Key (Alt+Shift+1)")),
        ("B", "breakdown", CelKind::Breakdown, tl!("Set Breakdown"), tl!("Classify selected cel(s) as Breakdown (Alt+Shift+2)")),
        ("I", "inBetween", CelKind::InBetween, tl!("Set In-Between"), tl!("Classify selected cel(s) as In-Between (Alt+Shift+3)")),
    ] {
        let active_k = current_kind == Some(kind_val);
        let (rect, resp) = ui.allocate_exact_size(vec2(26.0, 26.0), Sense::click());
        let (fill, stroke, fg) = if active_k {
            (kind_fill(t, kind_val), Stroke::new(1.0, t.accent_border), t.primary_text)
        } else if resp.hovered() {
            (t.hover, Stroke::new(1.0, t.field_border), t.text)
        } else {
            (t.field, Stroke::new(1.0, t.field_border), t.text_dim)
        };
        ui.painter().rect_filled(rect, egui::CornerRadius::from(t.radius_sm), fill);
        ui.painter().rect_stroke(rect, egui::CornerRadius::from(t.radius_sm), stroke, StrokeKind::Inside);
        if !active_k {
            let strip = Rect::from_min_max(
                pos2(rect.left() + 3.0, rect.bottom() - 3.5),
                pos2(rect.right() - 3.0, rect.bottom() - 1.5),
            );
            ui.painter().rect_filled(strip, egui::CornerRadius::from(1.0), kind_fill(t, kind_val));
        }
        ui.painter().text(rect.center(), egui::Align2::CENTER_CENTER, letter, egui::FontId::proportional(11.5), fg);
        let resp = resp.on_hover_text(tip);
        resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, ui.is_enabled(), access_label));
        if resp.clicked() {
            collected.stop_play = true;
            collected.actions.push(("animation.cel.setKind", json!({ "targets": targets_json, "kind": kind_id })));
        }
    }
    let kind_tip = current_kind.map_or_else(|| tl!("Cel Kind & Key Navigation").to_string(), |k| format!("Cel Kind ({}) & Key Navigation", kind_name(k)));
    let (k_rect, k_resp) = ui.allocate_exact_size(vec2(42.0, 26.0), Sense::click());
    let (k_fill, k_stroke, k_tint) = if popup_open {
        (t.accent_soft, Stroke::new(1.0, t.accent_border), t.accent_text)
    } else if k_resp.hovered() {
        (t.hover, Stroke::new(1.0, t.field_border), t.text)
    } else {
        (t.field, Stroke::new(1.0, t.field_border), t.icon)
    };
    ui.painter().rect_filled(k_rect, egui::CornerRadius::from(t.radius_sm), k_fill);
    ui.painter().rect_stroke(k_rect, egui::CornerRadius::from(t.radius_sm), k_stroke, StrokeKind::Inside);
    let icon_r = Rect::from_min_max(k_rect.min + vec2(3.0, 0.0), pos2(k_rect.right() - 15.0, k_rect.bottom()));
    let arrow_r = Rect::from_min_max(pos2(k_rect.right() - 15.0, k_rect.top()), k_rect.max - vec2(2.0, 0.0));
    crate::icons::paint(ui, icon_r, "diamond", 14.5, k_tint);
    crate::icons::paint(ui, arrow_r, "chevron-down", 11.0, k_tint);
    let k_resp = k_resp.on_hover_text(kind_tip);
    k_resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, ui.is_enabled(), tl!("Cel Kind")));
    collected.cel_kind_btn_rect = Some(k_rect);
    if k_resp.clicked() {
        collected.toggle_cel_kind_popup = true;
    }
}

fn render_capture_split_button(ui: &mut egui::Ui, t: &Tokens, open: bool, collected: &mut TimelineFrameCollect) {
    let (rect, _) = ui.allocate_exact_size(vec2(42.0, 26.0), Sense::hover());
    collected.capture_btn_rect = Some(rect);
    let icon_rect = Rect::from_min_max(rect.min, pos2(rect.left() + 26.0, rect.bottom()));
    let arrow_rect = Rect::from_min_max(pos2(rect.left() + 26.0, rect.top()), rect.max);

    let icon_resp = ui
        .interact(icon_rect, ui.scope_id().with("cap-icon-run"), Sense::click())
        .on_hover_text(tl!("Click: Capture Animation Only (Transparent) | Ctrl+Click: Capture With Background"));
    icon_resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, tl!("Quick Capture")));

    let arrow_resp = ui
        .interact(arrow_rect, ui.scope_id().with("cap-popover-open"), Sense::click())
        .on_hover_text(tl!("Capture visible layers & export options"));
    arrow_resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, tl!("Capture visible layers")));

    let hovered = icon_resp.hovered() || arrow_resp.hovered();
    let (fill, stroke, icon_tint) = if open || hovered {
        (t.hover, Stroke::new(1.0, t.field_border), t.text)
    } else {
        (t.field, Stroke::new(1.0, t.field_border), t.icon)
    };
    let arrow_tint = if open { t.accent_text } else { icon_tint };
    ui.painter().rect_filled(rect, egui::CornerRadius::from(t.radius_sm), fill);
    ui.painter().rect_stroke(rect, egui::CornerRadius::from(t.radius_sm), stroke, StrokeKind::Inside);
    ui.painter().line_segment(
        [pos2(arrow_rect.left(), rect.top() + 3.0), pos2(arrow_rect.left(), rect.bottom() - 3.0)],
        Stroke::new(0.75, t.card_border),
    );
    crate::icons::paint(ui, icon_rect.shrink2(vec2(2.0, 0.0)), "stamp", 14.5, icon_tint);
    crate::icons::paint(ui, arrow_rect.shrink2(vec2(1.0, 0.0)), "chevron-down", 11.0, arrow_tint);

    let ctrl_held = ui.input(|i| i.modifiers.ctrl || i.modifiers.command);
    if icon_resp.clicked() {
        collected.quick_capture = Some(ctrl_held);
    }
    if arrow_resp.clicked() {
        collected.toggle_capture_popup = true;
    }
}

fn render_row4_cel_edit_buttons(
    ui: &mut egui::Ui,
    s: &mut HeaderRowState<'_>,
    cur: usize,
    v_len: usize,
    targets_json: &Value,
    multi_sel: bool,
) {
    let link_tracks = s.app.ui.timeline.link_tracks;
    if crate::icons::button_with_icon_size(ui, "chevron-left", 26.0, 14.5, false, tl!("Previous drawing")).clicked() {
        s.collected.stop_play = true;
        s.collected.actions.push(("animation.previousDrawing", json!({})));
    }
    if crate::icons::button_with_icon_size(ui, "chevron-right", 26.0, 14.5, false, tl!("Next drawing")).clicked() {
        s.collected.stop_play = true;
        s.collected.actions.push(("animation.nextDrawing", json!({})));
    }
    if crate::icons::button_with_icon_size(ui, "plus", 26.0, 14.5, false, tl!("New cel")).clicked() {
        s.collected.stop_play = true;
        s.collected.actions.push(("animation.insertCel", json!({ "frame": cur, "after": true, "useStep": true })));
    }
    if crate::icons::button_with_icon_size_tip(ui, "file-plus", 26.0, 14.5, false, tl!("Insert blank frame"), false)
        .on_hover_text(tl!("Insert Blank Frame Slot at Playhead"))
        .clicked()
    {
        s.collected.stop_play = true;
        s.collected.actions.push(("animation.frame.insert", json!({ "at": cur, "count": 1, "linked": link_tracks })));
    }
    render_duplicate_cel_button(ui, multi_sel, cur, targets_json, s.collected);
    if crate::icons::button_with_icon_size_tip(ui, "eraser", 26.0, 14.5, false, tl!("Delete cel"), false)
        .on_hover_text(tl!("Clear Cel Drawing: Erase the pixels inside this frame or selected frames while keeping empty slots"))
        .clicked()
    {
        s.collected.stop_play = true;
        let payload = if multi_sel { json!({ "targets": targets_json }) } else { json!({ "frame": cur }) };
        s.collected.actions.push(("animation.deleteCel", payload));
    }
    if ui
        .add_enabled_ui(v_len > 1, |ui| {
            crate::icons::button_with_icon_size_tip(ui, "trash", 26.0, 14.5, false, tl!("Delete frame"), false)
                .on_hover_text(tl!("Delete Frame Slot: Remove selected frame(s) from the timeline and shift following frames left"))
        })
        .inner
        .clicked()
        && v_len > 1
    {
        s.collected.stop_play = true;
        let payload = if !s.selection.is_empty() {
            json!({ "targets": targets_json, "linked": link_tracks })
        } else {
            json!({ "at": cur, "linked": link_tracks })
        };
        s.collected.actions.push(("animation.frame.delete", payload));
    }
}

fn render_row4_timing_buttons(
    ui: &mut egui::Ui,
    s: &mut HeaderRowState<'_>,
    cur: usize,
    targets_json: &Value,
    multi_sel: bool,
    current_kind: Option<CelKind>,
) {
    let link_tracks = s.app.ui.timeline.link_tracks;
    let step = s.tl.step;
    let hold_tip = format!("Hold Cel (+{step} Frame(s)): Extend how long selected drawing(s) stay on screen by Timeline Step ({step})");
    if compact_letter_button_sized(ui, s.t, "H", tl!("Hold"), &hold_tip, vec2(26.0, 26.0), 11.5).clicked() {
        s.collected.stop_play = true;
        let payload = if multi_sel {
            json!({ "targets": targets_json, "useStep": true, "linked": link_tracks })
        } else {
            json!({ "frame": cur, "useStep": true, "linked": link_tracks })
        };
        s.collected.actions.push(("animation.hold", payload));
    }
    let reduce_tip = format!("Reduce Hold (-{step} Frame(s)): Shorten selected held drawing(s) by Timeline Step ({step})");
    if compact_letter_button_sized(ui, s.t, "R", tl!("Reduce"), &reduce_tip, vec2(26.0, 26.0), 11.5).clicked() {
        s.collected.stop_play = true;
        let payload = if multi_sel {
            json!({ "targets": targets_json, "useStep": true, "linked": link_tracks })
        } else {
            json!({ "frame": cur, "useStep": true, "linked": link_tracks })
        };
        s.collected.actions.push(("animation.reduceHold", payload));
    }
    if crate::icons::button_with_icon_size_tip(ui, "unlink", 26.0, 14.5, false, tl!("Unlink cel"), false)
        .on_hover_text(tl!("Unlink Held Cel (Make Unique): Split selected held frame(s) into independent copies"))
        .clicked()
    {
        s.collected.stop_play = true;
        let payload = if multi_sel { json!({ "targets": targets_json }) } else { json!({ "frame": cur }) };
        s.collected.actions.push(("animation.unlinkCel", payload));
    }
    if crate::icons::button_with_icon_size_tip(ui, "link", 26.0, 14.5, link_tracks, tl!("Link tracks"), false)
        .on_hover_text(tl!("Link Tracks: Apply Hold, Reduce, Stretch, and Insert/Delete Frame across all unlocked animation layers in one Undo step"))
        .clicked()
    {
        s.collected.toggle_link_tracks = true;
    }
    render_cel_kind_controls(ui, s.t, current_kind, targets_json, s.app.ui.timeline.cel_kind_popup.open, s.collected);
}

fn render_header_row4_cels_capture(ui: &mut egui::Ui, s: &mut HeaderRowState<'_>) {
    let step = s.tl.step;
    let v_len = s.active_video.map_or(s.tl.duration, |v| v.len()).max(1);
    let cur = s.tl.current.min(v_len - 1);
    let current_cid = s.active_video.and_then(|v| v.cel_at(cur)).unwrap_or(CelId::EMPTY);
    let current_kind = (!current_cid.is_empty()).then(|| s.active_video.and_then(|v| v.cel(current_cid)).map_or(CelKind::Key, |c| c.kind));
    let targets_json = selection_targets_value(s.selection, s.active_layer, cur);
    let multi_sel = s.selection.is_multi();

    ui.horizontal_wrapped(|ui| {
        render_step_control(ui, s.t, step, s.app.ui.timeline.scene.open, s.step_input, s.collected);
        ui.separator();

        ui.add_enabled_ui(s.active_is_anim, |ui| {
            render_row4_cel_edit_buttons(ui, s, cur, v_len, &targets_json, multi_sel);
            render_row4_timing_buttons(ui, s, cur, &targets_json, multi_sel, current_kind);
        });

        render_capture_split_button(ui, s.t, s.app.ui.timeline.capture_popup.open, s.collected);
        import_sequence_dropdown(ui, s.t, s.active_is_anim, s.seq_opts, s.collected);
    });
}

fn apply_floating_titlebar_drag(
    ui: &mut egui::Ui,
    drag_rect: Rect,
    collected: &mut TimelineFrameCollect,
) {
    let drag_resp = ui.interact(drag_rect, ui.make_persistent_id("tl-float-titlebar-drag"), Sense::drag());
    if drag_resp.dragged() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
        collected.titlebar_drag_delta = drag_resp.drag_delta();
    } else if drag_resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
    }
}

fn render_legacy_timeline_titlebar(
    app: &PhotocraftApp,
    ui: &mut egui::Ui,
    t: &Tokens,
    last_header_rect: &mut Option<Rect>,
    collected: &mut TimelineFrameCollect,
) {
    let docked = app.ui.timeline.docked_bottom;
    let locked = app.session.prefs().workspace_locked;
    let header_resp = ui.horizontal(|ui| {
        ui.label(RichText::new(tl!("Timeline")).strong().color(t.text));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if crate::icons::button(ui, "x", 20.0, false, tl!("Close")).clicked() {
                collected.close = true;
            }
            let (dock_icon, dock_tip) = if docked {
                ("maximize-2", tl!("Float Timeline Window"))
            } else {
                ("pin", tl!("Dock Timeline to Bottom"))
            };
            if crate::icons::button(ui, dock_icon, 20.0, docked, dock_tip).clicked() {
                collected.dock_toggle = true;
            }
        });
    });
    let h_rect = header_resp.response.rect;
    if !docked && !locked && app.ui.timeline.float_resize.is_none() {
        let drag_rect = Rect::from_min_max(h_rect.min, pos2((h_rect.right() - 48.0).max(h_rect.left() + 20.0), h_rect.bottom()));
        apply_floating_titlebar_drag(ui, drag_rect, collected);
    }
    *last_header_rect = Some(h_rect);
    ui.separator();
}

fn render_empty_timeline_cta(app: &PhotocraftApp, ui: &mut egui::Ui, collected: &mut TimelineFrameCollect) {
    ui.add_space(8.0);
    ui.vertical_centered(|ui| {
        let row_w = 140.0 + 180.0 + ui.spacing().item_spacing.x;
        ui.horizontal(|ui| {
            let pad = ((ui.available_width() - row_w) * 0.5).max(0.0);
            ui.add_space(pad);
            if crate::widgets::secondary_button(ui, tl!("Scene Settings"), 140.0).clicked() {
                collected.scene_open = true;
            }
            if crate::widgets::primary_button(ui, tl!("Create Video Timeline"), 180.0).clicked() {
                let frames = app.ui.timeline.scene.pending_frames.clamp(1, photocraft_doc::video::MAX_FRAMES);
                let fps = valid_ui_fps(app.ui.timeline.scene.pending_fps);
                collected.scene = true;
                collected.actions.push(("timeline.create", json!({ "duration": frames, "fps": fps })));
            }
        });
        ui.add_space(4.0);
        ui.weak(tl!("The length and the frame rate are set in Scene Settings."));
    });
}

fn merge_strip_actions(collected: &mut TimelineFrameCollect, mut strip_out: StripActions) {
    collected.stop_play |= strip_out.stop;
    if strip_out.scrubbed_frame.is_some() {
        collected.scrubbed_frame = strip_out.scrubbed_frame;
        collected.scrub_is_drag = strip_out.scrub_is_drag;
    }
    collected.zoom_scroll_applied |= strip_out.zoom_scroll_applied;
    collected.scroll_changed_by_user |= strip_out.scroll_changed_by_user;
    if strip_out.set_sync_zoom_scroll.is_some() {
        collected.set_sync_zoom_scroll = strip_out.set_sync_zoom_scroll;
    }
    collected.sync_zoom_reenabled |= strip_out.sync_zoom_reenabled;
    collected.scrub_after_actions |= strip_out.scrub_after_actions;
    collected.open_marker_editor = collected.open_marker_editor.or(strip_out.open_marker_editor);
    collected.actions.extend(strip_out.actions);
    collected.set_camera_auto_key = collected.set_camera_auto_key.or(strip_out.set_camera_auto_key);
    collected.set_camera_free_preview = collected.set_camera_free_preview.or(strip_out.set_camera_free_preview);
    collected.discard_camera_free_preview |= strip_out.discard_camera_free_preview;
    collected.set_camera_depth_free_preview = collected.set_camera_depth_free_preview.or(strip_out.set_camera_depth_free_preview);
    collected.discard_camera_depth_free_preview |= strip_out.discard_camera_depth_free_preview;
    collected.camera_fit_range = collected.camera_fit_range.or(strip_out.camera_fit_range);
    collected.camera_save_clip_preset = collected.camera_save_clip_preset.take().or(strip_out.camera_save_clip_preset.take());
    collected.set_layer_auto_key = collected.set_layer_auto_key.or(strip_out.set_layer_auto_key);
    if strip_out.set_layer_motion_preview.is_some() {
        collected.set_layer_motion_preview = strip_out.set_layer_motion_preview;
    }
    if strip_out.set_puppet_live_preview.is_some() {
        collected.set_puppet_live_preview = strip_out.set_puppet_live_preview;
    }
    if strip_out.set_post_fx_preview.is_some() {
        collected.set_post_fx_preview = strip_out.set_post_fx_preview;
    }
    collected.open_layer_graph = collected.open_layer_graph.or(strip_out.open_layer_graph);
    collected.open_live_loop_editor = collected.open_live_loop_editor.or(strip_out.open_live_loop_editor);
    collected.open_playblast_selected = collected.open_playblast_selected.or(strip_out.open_playblast_selected);
    collected.open_seq_import = collected.open_seq_import.take().or(strip_out.open_seq_import);
    collected.open_popover = collected.open_popover.or(strip_out.open_popover);
    collected.toggle_onion_mute = collected.toggle_onion_mute.or(strip_out.toggle_onion_mute);
    collected.toggle_group_onion_mute = collected.toggle_group_onion_mute.take().or(strip_out.toggle_group_onion_mute.take());
    collected.toggle_group_collapse = collected.toggle_group_collapse.or(strip_out.toggle_group_collapse);
    collected.toggle_motion_expand = collected.toggle_motion_expand.or(strip_out.toggle_motion_expand);
    collected.toggle_single_row_motion_collapsed |= strip_out.toggle_single_row_motion_collapsed;
    collected.panel_commands.extend(strip_out.open_panel_cmds);
    collected.toggle_names_collapsed |= strip_out.toggle_names_collapsed;
    collected.toggle_link_tracks |= strip_out.toggle_link_tracks;
    collected.open_audio_import |= strip_out.open_audio_import;
    collected.open_audio_add_track |= strip_out.open_audio_add_track;
    collected.open_audio_import_on_track = collected.open_audio_import_on_track.or(strip_out.open_audio_import_on_track);
    collected.move_clips_to_new_track = collected.move_clips_to_new_track.take().or(strip_out.move_clips_to_new_track.take());
    collected.strip_content_x0 = strip_out.strip_content_x0;
    collected.hovered_frame = strip_out.hovered_frame;
}

#[allow(clippy::too_many_arguments)]
fn render_timeline_contents(
    app: &PhotocraftApp,
    ui: &mut egui::Ui,
    t: &Tokens,
    tl: &Option<photocraft_doc::Timeline>,
    have_doc: bool,
    _hide_sources: &mut bool,
    seq_opts: &mut SeqImportUiOpts,
    pitch: &mut f32,
    frame_input: &mut String,
    step_input: &mut String,
    selection: &mut TimelineSelection,
    selection_anchor: &mut Option<SelectionAnchor>,
    drag_base: &mut Option<TimelineSelection>,
    strip_drag: &mut Option<StripDrag>,
    context_frame: &mut Option<usize>,
    last_header_rect: &mut Option<Rect>,
    last_strip_rect: &mut Option<Rect>,
    last_scrolled_frame: &mut Option<usize>,
    stack_scroll: &mut egui::Vec2,
    stack_col: &mut StackColumnState,
    audio_ui: &mut AudioUiState<'_>,
    cam_ui: &mut crate::panels::timeline_camera::CameraUiState<'_>,
    motion_ui: &mut crate::panels::timeline_motion_row::MotionRowUiState<'_>,
    collected: &mut TimelineFrameCollect,
) {
    let active_layer = app.session.active().and_then(|st| st.active_layer);
    let active_video_ref = app.session.active().and_then(|st| st.active_layer.and_then(|id| st.doc.layer(id))).and_then(|l| l.video.as_ref());
    let active_is_anim = active_video_ref.is_some();
    let peaks_busy = app
        .session
        .active()
        .is_some_and(|st| st.doc.audio.as_ref().is_some_and(photocraft_doc::AudioTimeline::any_peaks_building));
    if peaks_busy {
        ui.ctx().request_repaint_after(std::time::Duration::from_millis(60));
    }

    if app.ui.docking.is_none() {
        render_legacy_timeline_titlebar(app, ui, t, last_header_rect, collected);
    }

    if !have_doc {
        if app.ui.docking.is_some() {
            *last_header_rect = None;
        }
        *last_strip_rect = None;
        ui.weak(tl!("Open a document to use the timeline."));
        return;
    }

    let Some(tl) = tl else {
        if app.ui.docking.is_some() {
            *last_header_rect = None;
        }
        *last_strip_rect = None;
        render_empty_timeline_cta(app, ui, collected);
        return;
    };

    let row1_rect = ui
        .scope(|ui| {
            ui.spacing_mut().item_spacing = vec2(4.0, 2.0);
            let mut hdr = HeaderRowState {
                app,
                t,
                tl,
                active_is_anim,
                active_layer,
                active_video: active_video_ref,
                seq_opts,
                pitch,
                frame_input,
                step_input,
                selection,
                collected,
            };
            let r1 = render_header_row1_zoom_studios(ui, &mut hdr);
            render_header_row2_transport_tools(ui, &mut hdr);
            render_header_row3_layers_tracks(ui, &mut hdr);
            render_header_row4_cels_capture(ui, &mut hdr);
            r1
        })
        .inner;
    if app.ui.docking.is_some() {
        *last_header_rect = Some(row1_rect);
    }
    ui.add_space(1.0);
    ui.separator();

    let mut strip_out = StripActions::default();
    animation_panel(
        app,
        ui,
        t,
        tl,
        pitch,
        selection,
        selection_anchor,
        drag_base,
        strip_drag,
        context_frame,
        last_strip_rect,
        last_scrolled_frame,
        stack_scroll,
        stack_col,
        audio_ui,
        cam_ui,
        motion_ui,
        &mut strip_out,
    );
    merge_strip_actions(collected, strip_out);
}

fn start_sequence_import_dialog(app: &mut PhotocraftApp, target: SequenceImportTarget) {
    let initial_dir = crate::file_dialog::last_used_dir(&app.ui.recent_files);
    let use_step = app.ui.timeline.import_use_step;
    let step_mode = if use_step { "timelineStep" } else { "ones" };
    let auto_hold = app.ui.timeline.import_auto_hold_duplicates;
    let scale = if app.ui.timeline.import_half_scale { 0.5 } else { 1.0 };
    let linked = app.ui.timeline.import_linked;
    let cur_frame = app.session.active().and_then(|st| st.doc.timeline.as_ref()).map_or(0, |t| t.current);
    if target == SequenceImportTarget::FolderLinked {
        let res = app.ask_folder(move |app, folder| {
            let reply = app.run(
                "animation.layer.importSequence",
                json!({
                    "folder": folder,
                    "linked": true,
                    "at": cur_frame,
                    "stepMode": step_mode,
                    "autoExtendTimeline": true,
                    "scale": scale,
                }),
            )?;
            if let Some(w) = reply.get("warning").and_then(Value::as_str) {
                app.ui.status = w.to_owned();
                crate::notices::post(app, tl!("Image Sequence Import"), vec![w.to_owned()], true, None);
            }
            Ok(reply)
        });
        if let Err(e) = res
            && e != crate::file_dialog::CANCELLED
        {
            app.ui.status = e;
        }
        return;
    }
    let extensions = Some(vec![
        "png".into(),
        "jpg".into(),
        "jpeg".into(),
        "webp".into(),
        "bmp".into(),
        "tga".into(),
        "tif".into(),
        "tiff".into(),
        "gif".into(),
    ]);
    let res = app.ask_file(FileDialogRequest::Open { multiple: true, initial_dir, extensions }, move |app, answer| match answer {
        FileDialogAnswer::Paths(paths) => {
            if paths.is_empty() {
                return Ok(Value::Null);
            }
            let reply = match target {
                SequenceImportTarget::FolderLinked => unreachable_safe_fallback(app, step_mode, scale),
                SequenceImportTarget::NewLayer => app.run(
                    "animation.layer.importSequence",
                    json!({
                        "paths": paths,
                        "linked": linked,
                        "at": cur_frame,
                        "stepMode": step_mode,
                        "autoExtendTimeline": true,
                        "autoHoldDuplicates": auto_hold,
                        "scale": scale,
                    }),
                )?,
                SequenceImportTarget::CurrentInsert => app.run(
                    "animation.cel.importSequence",
                    json!({
                        "paths": paths,
                        "mode": "insert",
                        "stepMode": step_mode,
                        "autoHoldDuplicates": auto_hold,
                        "scale": scale,
                    }),
                )?,
                SequenceImportTarget::CurrentReplace => app.run(
                    "animation.cel.importSequence",
                    json!({
                        "paths": paths,
                        "mode": "replace",
                        "stepMode": step_mode,
                        "autoHoldDuplicates": auto_hold,
                        "scale": scale,
                    }),
                )?,
            };
            if let Some(w) = reply.get("warning").and_then(Value::as_str) {
                app.ui.status = w.to_owned();
                crate::notices::post(app, tl!("Image Sequence Import"), vec![w.to_owned()], true, None);
            }
            Ok(reply)
        }
        _ => Err("sequence import requires local file paths".into()),
    });
    if let Err(e) = res
        && e != crate::file_dialog::CANCELLED
    {
        app.ui.status = e;
    }
}

fn unreachable_safe_fallback(_app: &mut PhotocraftApp, _step_mode: &str, _scale: f64) -> Value {
    Value::Null
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum AudioImportMode {
    Replace,
    AddTrack,
    OnTrack(AudioTrackId),
}

pub(crate) fn start_audio_import_dialog(app: &mut PhotocraftApp, mode: AudioImportMode) {
    let initial_dir = crate::file_dialog::last_used_dir(&app.ui.recent_files);
    let extensions = Some(vec![
        "wav".into(),
        "mp3".into(),
        "flac".into(),
        "ogg".into(),
        "m4a".into(),
        "aac".into(),
        "aif".into(),
        "aiff".into(),
    ]);
    let res = app.ask_file(FileDialogRequest::Open { multiple: false, initial_dir, extensions }, move |app, answer| match answer {
        FileDialogAnswer::Paths(paths) => {
            let Some(path) = paths.into_iter().next() else { return Ok(Value::Null) };
            let params = match mode {
                AudioImportMode::Replace => json!({ "path": path, "addTrack": false }),
                AudioImportMode::AddTrack => json!({ "path": path, "addTrack": true }),
                AudioImportMode::OnTrack(tid) => json!({ "path": path, "targetTrackId": tid.0 }),
            };
            let reply = app.run("animation.audio.import", params)?;
            if reply.get("pending") != Some(&Value::Bool(true)) {
                app.ui.timeline.audio_slip_open = true;
                select_audio_clips_from_reply(app, "animation.audio.import", &reply);
                sync_timeline_selection_from_app(app);
            }
            Ok(reply)
        }
        _ => Err("audio import requires a local audio file path".into()),
    });
    if let Err(e) = res
        && e != crate::file_dialog::CANCELLED
    {
        app.ui.status = e;
    }
}

fn apply_onion_and_stack_toggles(app: &mut PhotocraftApp, ctx: &egui::Context, c: &TimelineFrameCollect) {
    if c.toggle_onion_enabled {
        app.ui.timeline.onion.enabled = !app.ui.timeline.onion.enabled;
    }
    if c.toggle_light_table_popup {
        app.ui.timeline.onion.popup_open = !app.ui.timeline.onion.popup_open;
        if app.ui.timeline.onion.popup_open {
            app.ui.timeline.light_table_opened_pass = ctx.cumulative_pass_nr();
            app.ui.timeline.light_table_opened_frame = ctx.cumulative_frame_nr();
        } else {
            app.ui.timeline.onion.shift_trace_editing = false;
        }
    }
    if c.toggle_cel_kind_popup {
        app.ui.timeline.cel_kind_popup.toggle(ctx);
    }
    if c.toggle_capture_popup {
        app.ui.timeline.capture_popup.toggle(ctx);
    }
    if let Some(mode) = c.view_mode_change {
        app.ui.timeline.view_mode = mode;
        if mode != TimelineViewMode::SingleRow {
            app.ui.timeline.popover_frame = None;
        }
    }
    if let Some(include) = c.include_static_toggle {
        app.ui.timeline.stack_include_static = include;
    }
    if let Some(pop) = c.open_popover {
        app.ui.timeline.popover_frame = pop;
    }
    if let Some(mute_id) = c.toggle_onion_mute
        && !app.ui.timeline.onion.muted_layers.remove(&mute_id)
    {
        app.ui.timeline.onion.muted_layers.insert(mute_id);
    }
    if let Some(ids) = &c.toggle_group_onion_mute {
        let all_muted = !ids.is_empty() && ids.iter().all(|id| app.ui.timeline.onion.muted_layers.contains(id));
        for &id in ids {
            if all_muted {
                app.ui.timeline.onion.muted_layers.remove(&id);
            } else {
                app.ui.timeline.onion.muted_layers.insert(id);
            }
        }
    }
    if let Some(gid) = c.toggle_group_collapse
        && !app.ui.timeline.collapsed_groups.remove(&gid)
    {
        app.ui.timeline.collapsed_groups.insert(gid);
    }
    if let Some(mid) = c.toggle_motion_expand
        && !app.ui.timeline.expanded_motion_layers.remove(&mid)
    {
        app.ui.timeline.expanded_motion_layers.insert(mid);
    }
    if c.toggle_single_row_motion_collapsed {
        app.ui.timeline.single_row_motion_collapsed = !app.ui.timeline.single_row_motion_collapsed;
    }
}

fn start_pick_cache_folder(app: &mut PhotocraftApp) {
    let initial_dir = crate::canvas::playback_cache::effective_persistent_cache_root(app)
        .map(|p| p.to_string_lossy().into_owned());
    let _ = app.ask_file(FileDialogRequest::Folder { initial_dir }, |app, answer| match answer {
        FileDialogAnswer::FolderTo(path) => {
            #[cfg(not(target_arch = "wasm32"))]
            if let Err(e) = crate::canvas::playback_cache_disk::verify_writable_dir(std::path::Path::new(&path)) {
                crate::session_diagnostics::record_cache_op(app, "pick_folder_err", || {
                    format!("err={}", e.replace(['\r', '\n'], " "))
                });
                app.ui.status = format!("Playback Cache: {e}");
                app.ui.status_error = true;
                return Err(e);
            }
            app.ui.timeline.cache_custom_dir = Some(path.clone());
            crate::canvas::playback_cache::sync_persistent_cache(app);
            crate::canvas::playback_cache::persist_cache_options(app);
            crate::session_diagnostics::record_cache_op(app, "pick_folder", String::new);
            app.ui.status = format!("Playback Cache: folder set to {path}");
            app.ui.status_error = false;
            Ok(json!({ "cacheFolder": path }))
        }
        _ => Err("unexpected folder dialog answer".into()),
    });
}

fn start_import_cache_folder(app: &mut PhotocraftApp) {
    let Some((doc_id, doc_path)) = app.session.active().and_then(|st| {
        st.path.clone().filter(|p| !p.trim().is_empty()).map(|p| (st.doc.id, p))
    }) else {
        app.ui.status = "Playback Cache: save this document first before importing a cache folder".into();
        app.ui.status_error = true;
        return;
    };
    let initial_dir = std::path::Path::new(&doc_path)
        .parent()
        .map(std::path::Path::to_path_buf)
        .or_else(|| crate::canvas::playback_cache::effective_persistent_cache_root(app))
        .map(|p| p.to_string_lossy().into_owned());
    let _ = app.ask_file(FileDialogRequest::Folder { initial_dir }, move |app, answer| match answer {
        FileDialogAnswer::FolderTo(picked) => {
            let Some(doc) = app.session.documents().iter().find(|s| s.doc.id == doc_id).map(|s| s.doc.clone()) else {
                return Err("document was closed".into());
            };
            match crate::canvas::playback_cache_disk::validate_import_folder(std::path::Path::new(&picked), &doc) {
                Ok(info) => {
                    let norm = crate::canvas::playback_cache_disk::normalize_doc_path_key(&doc_path);
                    app.ui.timeline.cache_imported_folders.insert(norm, picked.clone());
                    crate::canvas::playback_cache::sync_persistent_cache(app);
                    crate::canvas::playback_cache::persist_cache_options(app);
                    let entries = info.entry_count;
                    let mismatch = info.name_mismatch;
                    crate::session_diagnostics::record_cache_op(app, "import_folder", || {
                        format!("entries={entries} mismatch={mismatch}")
                    });
                    app.ui.status = if info.name_mismatch {
                        format!(
                            "Playback Cache: linked {} frames from '{}' (name differs from document)",
                            info.entry_count, info.project_name
                        )
                    } else {
                        format!("Playback Cache: linked {} frames from '{}'", info.entry_count, info.project_name)
                    };
                    app.ui.status_error = false;
                    Ok(json!({ "importedCache": picked, "entries": info.entry_count }))
                }
                Err(err) => {
                    crate::session_diagnostics::record_cache_op(app, "import_folder_err", || {
                        format!("err={}", err.replace(['\r', '\n'], " "))
                    });
                    app.ui.status = format!("Playback Cache import failed: {err}");
                    app.ui.status_error = true;
                    Err(err)
                }
            }
        }
        _ => Err("unexpected folder dialog answer".into()),
    });
}

fn apply_cache_disk_limit(app: &mut PhotocraftApp, req_gb: u32) {
    let clamped_req = req_gb.clamp(
        crate::canvas::playback_cache_disk::MIN_DISK_LIMIT_GB,
        crate::canvas::playback_cache_disk::MAX_DISK_LIMIT_GB,
    );
    let stats = app.playback_cache.persistent_disk_stats(None);
    let budget = if stats.budget.free_bytes.is_some() {
        stats.budget
    } else if let Some(root) = crate::canvas::playback_cache::effective_persistent_cache_root(app) {
        crate::canvas::playback_cache_disk::measure_volume_disk_budget(&root, clamped_req, stats.budget.existing_cache_bytes)
    } else {
        stats.budget
    };
    let safe_max = budget.max_allowed_gb.clamp(
        crate::canvas::playback_cache_disk::MIN_DISK_LIMIT_GB,
        crate::canvas::playback_cache_disk::MAX_DISK_LIMIT_GB,
    );
    let final_gb = clamped_req.min(safe_max);
    app.ui.timeline.cache_disk_limit_gb = final_gb;
    app.ui.timeline.cache_disk_input_buf = final_gb.to_string();
    if final_gb < clamped_req {
        crate::session_diagnostics::record_cache_op(app, "disk_limit_clamped", || {
            format!("req_gb={clamped_req} final_gb={final_gb}")
        });
        app.ui.status = format!("Playback Cache: disk limit clamped to {final_gb} GB to preserve safe free space");
        app.ui.status_error = false;
    }
    crate::canvas::playback_cache::sync_persistent_cache(app);
}

fn apply_cache_disk_actions(app: &mut PhotocraftApp, ctx: &egui::Context, c: &TimelineFrameCollect) -> bool {
    let mut options_changed = false;
    if let Some(until) = c.set_cache_purge_confirm_until {
        app.ui.timeline.cache_purge_confirm_until = until;
    }
    if let Some(keep) = c.set_cache_keep_on_disk {
        app.ui.timeline.cache_keep_on_disk = keep;
        crate::canvas::playback_cache::sync_persistent_cache(app);
        options_changed = true;
    }
    if let Some(req_gb) = c.set_cache_disk_limit_gb {
        apply_cache_disk_limit(app, req_gb);
        options_changed = true;
    }
    if c.pick_cache_folder {
        start_pick_cache_folder(app);
    }
    if c.open_cache_folder
        && let Some(dir) = crate::canvas::playback_cache::effective_persistent_cache_root(app)
    {
        let _ = std::fs::create_dir_all(&dir);
        let path_str = dir.to_string_lossy().into_owned();
        if let Some(open) = app.services.open_url.as_ref() {
            if let Err(e) = open(&path_str) {
                app.ui.status = format!("Playback Cache: failed to open folder ({e})");
                app.ui.status_error = true;
            }
        } else {
            ctx.open_url(egui::OpenUrl::new_tab(path_str));
        }
    }
    if c.import_cache_folder {
        start_import_cache_folder(app);
    }
    if c.unlink_imported_cache
        && let Some(doc_path) = app.session.active().and_then(|st| st.path.clone()).filter(|p| !p.trim().is_empty())
    {
        let norm = crate::canvas::playback_cache_disk::normalize_doc_path_key(&doc_path);
        let removed = app.ui.timeline.cache_imported_folders.remove(&norm).is_some()
            | app.ui.timeline.cache_imported_folders.remove(&doc_path).is_some();
        if removed {
            crate::canvas::playback_cache::sync_persistent_cache(app);
            crate::session_diagnostics::record_cache_op(app, "unlink_import", String::new);
            options_changed = true;
            app.ui.status = "Playback Cache: unlinked imported cache folder (files kept on disk)".into();
            app.ui.status_error = false;
        }
    }
    if c.purge_all_disk_cache {
        let kept_external = app.playback_cache.has_external_imported_persistent();
        app.playback_cache.purge_all_persistent();
        app.playback_prerender.cancel();
        if let Some(gpu) = app.gpu.as_ref() {
            gpu.clear_playback_caches();
        }
        crate::canvas::camera_overlay::clear_camera_frame_cache();
        crate::session_diagnostics::record_cache_op(app, "purge_all", || {
            format!("kept_external={kept_external}")
        });
        app.ui.status = if kept_external {
            "Playback Cache: purged managed project caches (external imported folders kept)".into()
        } else {
            "Playback Cache: purged all persistent project caches".into()
        };
        app.ui.status_error = false;
    }
    options_changed
}

fn apply_prerender_trigger(app: &mut PhotocraftApp, ctx: &egui::Context, c: &TimelineFrameCollect) {
    if let Some(scope) = c.start_prerender.as_ref() {
        let mut prerender = std::mem::take(&mut app.playback_prerender);
        let scope_label = match scope {
            crate::canvas::playback_cache::PreRenderScope::FromPlayheadFitRam => {
                prerender.start_from_playhead_fit_ram(app, ctx);
                "playhead"
            }
            crate::canvas::playback_cache::PreRenderScope::SelectedFrames(frames) => {
                prerender.start_selected_frames(app, ctx, frames.clone());
                "selected"
            }
            crate::canvas::playback_cache::PreRenderScope::WorkArea => {
                prerender.start_work_area(app, ctx);
                "work_area"
            }
        };
        let total = prerender.is_work_area_running().map_or(0, |(_, t)| t);
        app.playback_prerender = prerender;
        crate::session_diagnostics::record_cache_op(app, "prerender_start", || {
            format!("scope={scope_label} total={total}")
        });
    } else if c.resume_prerender {
        let mut prerender = std::mem::take(&mut app.playback_prerender);
        prerender.resume(app, ctx);
        let progress = prerender.is_work_area_running();
        app.playback_prerender = prerender;
        crate::session_diagnostics::record_cache_op(app, "prerender_resume", || match progress {
            Some((done, total)) => format!("done={done} total={total}"),
            None => "noop".to_string(),
        });
    }
}

fn apply_playback_cache_toggles(app: &mut PhotocraftApp, ctx: &egui::Context, c: &TimelineFrameCollect) {
    let mut options_changed = false;
    if c.clear_playback_cache {
        let scope = if app.ui.timeline.cache_keep_on_disk
            && let Some(active_id) = app.session.active().map(|st| st.doc.id)
        {
            app.playback_cache.clear_doc(active_id);
            "active_doc"
        } else {
            app.playback_cache.clear();
            "all_session"
        };
        app.playback_prerender.cancel();
        if let Some(gpu) = app.gpu.as_ref() {
            gpu.clear_playback_caches();
        }
        crate::canvas::camera_overlay::clear_camera_frame_cache();
        crate::session_diagnostics::record_cache_op(app, "clear", || format!("scope={scope}"));
    }
    if c.cancel_prerender {
        app.playback_prerender.cancel();
        crate::session_diagnostics::record_cache_op(app, "prerender_cancel", String::new);
    }
    if c.pause_prerender {
        let progress = app.playback_prerender.is_work_area_running();
        app.playback_prerender.pause();
        crate::session_diagnostics::record_cache_op(app, "prerender_pause", || match progress {
            Some((done, total)) => format!("done={done} total={total}"),
            None => String::new(),
        });
    }
    if c.discard_paused_prerender {
        app.playback_prerender.discard_paused();
        crate::session_diagnostics::record_cache_op(app, "prerender_discard_paused", String::new);
    }
    if let Some(mode) = c.set_cache_mode {
        app.ui.timeline.cache_mode = mode;
        options_changed = true;
        match mode {
            PlaybackCacheMode::Off => app.playback_prerender.cancel_active(),
            PlaybackCacheMode::Manual => app.playback_prerender.cancel_idle(),
            PlaybackCacheMode::Auto | PlaybackCacheMode::On => {}
        }
    }
    if let Some(vis) = c.set_cache_bar_visibility {
        app.ui.timeline.cache_bar_visibility = vis;
        options_changed = true;
    }
    if let Some(range) = c.set_cache_auto_range {
        app.ui.timeline.cache_auto_range = range;
        options_changed = true;
    }
    if let Some(v) = c.set_cache_disk_spill {
        app.ui.timeline.cache_disk_spill = Some(v);
        options_changed = true;
    }
    if let Some(mb) = c.set_cache_ram_limit_mb {
        app.ui.timeline.cache_ram_limit_mb = mb.clamp(MIN_CACHE_RAM_LIMIT_MB, MAX_CACHE_RAM_LIMIT_MB);
        let allow_spill = app
            .session
            .active()
            .is_some_and(|st| crate::canvas::playback_cache::doc_effective_disk_spill(app, &st.doc));
        app.playback_cache.set_max_bytes(app.ui.timeline.cache_ram_limit_bytes(), allow_spill);
        options_changed = true;
    }
    options_changed |= apply_cache_disk_actions(app, ctx, c);
    if c.reset_cache_policy_auto {
        app.ui.timeline.cache_mode = PlaybackCacheMode::Auto;
        app.ui.timeline.cache_bar_visibility = CacheBarVisibility::Hidden;
        app.ui.timeline.cache_auto_range = PlaybackCacheAutoRange::NearPlayhead;
        app.ui.timeline.cache_ram_limit_mb = DEFAULT_CACHE_RAM_LIMIT_MB;
        app.ui.timeline.cache_disk_spill = None;
        app.ui.timeline.cache_keep_on_disk = false;
        app.ui.timeline.cache_disk_limit_gb = default_cache_disk_limit_gb();
        app.ui.timeline.cache_disk_input_buf = default_cache_disk_limit_gb().to_string();
        app.ui.timeline.cache_custom_dir = None;
        crate::canvas::playback_cache::sync_persistent_cache(app);
        let allow_spill = app
            .session
            .active()
            .is_some_and(|st| crate::canvas::playback_cache::doc_effective_disk_spill(app, &st.doc));
        app.playback_cache.set_max_bytes(app.ui.timeline.cache_ram_limit_bytes(), allow_spill);
        let auto_on = app
            .session
            .active()
            .is_some_and(|st| crate::canvas::playback_cache::doc_effective_auto_cache_idle(app, &st.doc));
        if !auto_on {
            app.playback_prerender.cancel_idle();
        }
        crate::session_diagnostics::record_cache_op(app, "reset_options", String::new);
        options_changed = true;
    }
    if options_changed {
        crate::canvas::playback_cache::persist_cache_options(app);
    }
    apply_prerender_trigger(app, ctx, c);
}

fn apply_audio_ui_toggles(app: &mut PhotocraftApp, c: &TimelineFrameCollect) {
    if let Some(in_frames) = c.set_audio_in_frames {
        app.ui.timeline.audio_waveform_in_frames = in_frames;
    }
    if let Some(slip_open) = c.set_audio_slip_open {
        app.ui.timeline.audio_slip_open = slip_open;
    }
    if let Some(scrub_en) = c.set_audio_scrub_enabled {
        app.ui.timeline.audio_scrub_enabled = scrub_en;
    }
    if let Some(exact) = c.set_audio_scrub_exact_frame {
        app.ui.timeline.audio_scrub_exact_frame = exact;
    }
    if let Some(mute_back) = c.set_audio_scrub_mute_backward {
        app.ui.timeline.audio_scrub_mute_backward = mute_back;
    }
    if let Some(vol) = c.set_audio_scrub_volume {
        app.ui.timeline.audio_scrub_volume = vol.clamp(0.0, 2.0);
    }
    if let Some(win_ms) = c.set_audio_scrub_window_ms {
        app.ui.timeline.audio_scrub_window_ms = win_ms.clamp(
            crate::panels::timeline_audio::MIN_SCRUB_WINDOW_MS,
            crate::panels::timeline_audio::MAX_SCRUB_WINDOW_MS,
        );
    }
}

fn apply_timeline_toggles(app: &mut PhotocraftApp, ctx: &egui::Context, tl: &Option<photocraft_doc::Timeline>, c: &TimelineFrameCollect) {
    if c.light_table_btn_rect.is_some() {
        app.ui.timeline.light_table_btn_rect = c.light_table_btn_rect;
    }
    if c.cel_kind_btn_rect.is_some() {
        app.ui.timeline.cel_kind_popup.anchor_rect = c.cel_kind_btn_rect;
    }
    if c.capture_btn_rect.is_some() {
        app.ui.timeline.capture_popup.anchor_rect = c.capture_btn_rect;
    }
    app.ui.timeline.last_strip_content_x0 = c.strip_content_x0;
    app.ui.timeline.hovered_frame = c.hovered_frame;
    if c.dock_toggle {
        app.ui.timeline.docked_bottom = !app.ui.timeline.docked_bottom;
    }
    apply_playback_cache_toggles(app, ctx, c);
    if let Some((from_0, to_0)) = c.open_playblast_selected {
        app.ui.timeline.playing = false;
        app.audio_player.stop();
        let cfg_ffmpeg = app.session.prefs().export.ffmpeg_path.clone();
        app.ui.timeline.playblast_dialog.open_for_selection(&cfg_ffmpeg, from_0, to_0);
    } else if c.open_playblast_dialog {
        let cfg_ffmpeg = app.session.prefs().export.ffmpeg_path.clone();
        app.ui.timeline.playblast_dialog.open_and_sync(&cfg_ffmpeg);
    }
    if c.toggle_shot_sequencer {
        app.ui.timeline.shot_sequencer.open = !app.ui.timeline.shot_sequencer.open;
    } else if c.open_shot_sequencer {
        app.ui.timeline.shot_sequencer.open = true;
    }
    apply_audio_ui_toggles(app, c);
    if let Some(enabled) = c.auto_unlink_toggle {
        let _ = app.run("animation.setAutoUnlink", json!({ "enabled": enabled }));
    }
    if let Some(enabled) = c.auto_classify_toggle {
        let _ = app.run("animation.setAutoClassify", json!({ "enabled": enabled }));
    }
    if c.scene_open && !app.ui.timeline.scene.open {
        app.ui.timeline.scene.open = true;
        let (frames, fps) = match tl {
            Some(t) => (t.duration.clamp(1, photocraft_doc::video::MAX_FRAMES), valid_ui_fps(t.fps)),
            None => (
                app.ui.timeline.scene.pending_frames.clamp(1, photocraft_doc::video::MAX_FRAMES),
                valid_ui_fps(app.ui.timeline.scene.pending_fps),
            ),
        };
        app.ui.timeline.scene.frames = frames.to_string();
        app.ui.timeline.scene.fps = format_fps(fps);
        app.ui.timeline.scene.retime_drawings = false;
        app.ui.timeline.scene.orig_frames = frames;
        app.ui.timeline.scene.orig_fps = fps;
        app.ui.timeline.scene.last_auto_retime_fps = None;
    }
    if c.open_delete_confirm {
        app.ui.timeline.delete_confirm_open = true;
    }
    if c.close {
        app.ui.timeline.open = false;
        app.ui.timeline.playing = false;
        app.audio_player.stop();
        app.ui.timeline.scene.open = false;
        app.ui.timeline.delete_confirm_open = false;
        app.ui.timeline.onion.popup_open = false;
        app.ui.timeline.onion.shift_trace_editing = false;
        app.ui.timeline.camera_popup.open = false;
        app.ui.timeline.cel_kind_popup.open = false;
        app.ui.timeline.capture_popup.open = false;
        app.ui.timeline.camera_edit_on_canvas = false;
        app.ui.timeline.camera_drag = None;
        app.ui.timeline.camera_free_preview = None;
        app.ui.timeline.camera_depth_free_preview = None;
        app.ui.timeline.multiplane_live_preview = None;
        app.ui.timeline.post_fx_live_preview = None;
        app.ui.timeline.particles_live_preview = None;
        app.ui.timeline.camera_fx_live_preview = None;
        app.ui.timeline.anim_fx_live_preview = None;
        app.ui.timeline.anim_fx_pin_stroke = None;
        app.ui.timeline.anim_fx_gizmo_drag = None;
        app.ui.timeline.anim_fx_ui.pin_brush_active = false;
        app.ui.timeline.layer_motion_live_preview = None;
        app.ui.timeline.puppet_live_preview = None;
        app.ui.timeline.layer_motion_ui.rest_pose = false;
        clear_layer_motion_canvas_edit(&mut app.ui.timeline);
        app.ui.timeline.motion_key_drag = None;
        app.ui.timeline.motion_key_selection = None;
        app.ui.timeline.motion_key_anchor = None;
        app.ui.timeline.selected_audio_vol_point = None;
        app.ui.timeline.camera_drag_to_frame = false;
        app.ui.timeline.camera_frame_box_drag = None;
        app.ui.timeline.popover_frame = None;
    }
    apply_onion_and_stack_toggles(app, ctx, c);
    apply_camera_mode_flags(
        app,
        CameraModeFlags {
            toggle_camera_view: c.toggle_camera_view,
            set_overlay_visible: c.set_camera_overlay_visible,
            toggle_edit_on_canvas: c.toggle_camera_edit_on_canvas,
            set_auto_key: c.set_camera_auto_key,
            reset_pivot: c.reset_camera_pivot,
            fit_camera_to_view: c.fit_camera_to_view,
            set_free_preview: c.set_camera_free_preview,
            discard_free_preview: c.discard_camera_free_preview,
            set_depth_free_preview: c.set_camera_depth_free_preview,
            discard_depth_free_preview: c.discard_camera_depth_free_preview,
            set_ghost_frames: c.set_camera_ghost_frames,
            set_drag_to_frame: c.set_camera_drag_to_frame,
            set_pip_monitor: c.set_camera_pip_monitor,
            copy_pose: c.copy_camera_pose,
            set_stretch_factor: c.set_camera_stretch_factor,
        },
    );
    if let Some((a, b)) = c.camera_fit_range {
        let span = (b.saturating_sub(a) + 2).max(4) as f32;
        let strip_w = app.ui.timeline.last_strip_rect.map_or(420.0, |r| r.width().max(160.0));
        let fitted = clamp_pitch(strip_w / span);
        let target_sx = (a as f32 * fitted).max(0.0);
        if app.ui.timeline.sync_zoom_scroll {
            app.ui.timeline.broadcast_zoom_scroll(fitted, target_sx);
        } else {
            app.ui.timeline.cell_pitch = fitted;
            app.ui.timeline.timeline_scroll_x = target_sx;
            app.ui.timeline.stack_scroll.x = target_sx;
        }
    }
    if c.toggle_names_collapsed {
        app.ui.timeline.stack_names_collapsed = !app.ui.timeline.stack_names_collapsed;
    }
    if c.toggle_link_tracks {
        app.ui.timeline.link_tracks = !app.ui.timeline.link_tracks;
    }
    if c.force_scroll_to_playhead {
        app.ui.timeline.last_scrolled_frame = None;
        ctx.request_repaint();
    }
}

pub(crate) fn start_playback_audio_at_current(app: &mut PhotocraftApp, now: f64) {
    app.ui.timeline.shot_sequencer.playing = false;
    let speed = app.ui.timeline.playback_speed.clamp(0.25, 2.0);
    if let Some(st) = app.session.active()
        && let Some(t) = st.doc.timeline.as_ref()
    {
        let start = t.work_start.min(t.duration.saturating_sub(1));
        let end = t.work_end.clamp(start + 1, t.duration);
        let cur = if t.current < start || t.current >= end { start } else { t.current };
        app.ui.timeline.play_anchor_time = now;
        app.ui.timeline.play_anchor_frame = cur;
        app.ui.timeline.play_last_steps = 0;
        if let Some(audio) = st.doc.audio.as_ref() {
            if cur == start {
                app.audio_player.play_loop(audio, t, start, end, speed);
            } else {
                app.audio_player.play_from(audio, t, cur, end, speed);
            }
        }
    }
}

pub(crate) fn apply_playback_toggle(app: &mut PhotocraftApp, ctx: &egui::Context, stop_play: bool, toggle_play: bool, scrubbing: bool) {
    if stop_play {
        let was_playing = app.ui.timeline.playing;
        app.ui.timeline.playing = false;
        app.ui.timeline.linked_wait_since = None;
        let in_scrub_drag = matches!(app.ui.timeline.strip_drag, Some(StripDrag::Scrub));
        if was_playing || (!scrubbing && !in_scrub_drag) {
            app.audio_player.stop();
        }
        return;
    }
    if !toggle_play {
        return;
    }
    app.ui.timeline.playing = !app.ui.timeline.playing;
    let now = ctx.input(|i| i.time);
    app.ui.timeline.last_time = now;
    app.ui.timeline.linked_wait_since = None;
    if app.ui.timeline.playing {
        app.ui.timeline.shot_sequencer.playing = false;
        app.ui.timeline.layer_motion_gizmo_drag = None;
        app.ui.timeline.motion_path_drag = None;
        app.ui.timeline.puppet_pin_drag = None;
        start_playback_audio_at_current(app, now);
    } else {
        app.audio_player.stop();
    }
}

fn clear_camera_only_modes(tl_ui: &mut TimelineUi) {
    tl_ui.camera_view_active = false;
    tl_ui.camera_edit_on_canvas = false;
    tl_ui.camera_drag = None;
    tl_ui.camera_free_preview = None;
    tl_ui.camera_depth_free_preview = None;
    tl_ui.multiplane_live_preview = None;
    tl_ui.post_fx_live_preview = None;
    tl_ui.particles_live_preview = None;
    tl_ui.camera_fx_live_preview = None;
    tl_ui.multiplane_ui.overhead_drag_layer = None;
    tl_ui.multiplane_ui.overhead_drag_cam = None;
    tl_ui.camera_drag_to_frame = false;
    tl_ui.camera_frame_box_drag = None;
    tl_ui.camera_pip_drag = None;
    tl_ui.camera_pip_rect = None;
}

pub(crate) fn clear_camera_interaction_modes(tl_ui: &mut TimelineUi) {
    clear_camera_only_modes(tl_ui);
    tl_ui.anim_fx_live_preview = None;
    tl_ui.anim_fx_pin_stroke = None;
    tl_ui.anim_fx_gizmo_drag = None;
    tl_ui.anim_fx_ui.pin_brush_active = false;
    tl_ui.layer_motion_live_preview = None;
    tl_ui.puppet_live_preview = None;
    tl_ui.layer_motion_ui.rest_pose = false;
    clear_layer_motion_canvas_edit(tl_ui);
    tl_ui.motion_key_drag = None;
    tl_ui.motion_key_selection = None;
    tl_ui.motion_key_anchor = None;
}

fn sync_camera_modes_with_doc(app: &mut PhotocraftApp, doc_opt: Option<&Document>) {
    match doc_opt {
        None => clear_camera_interaction_modes(&mut app.ui.timeline),
        Some(doc) => match crate::canvas::camera_overlay::active_camera_for_edit(doc) {
            None => clear_camera_only_modes(&mut app.ui.timeline),
            Some(cam) if !cam.enabled => {
                app.ui.timeline.camera_view_active = false;
            }
            Some(_) => {}
        },
    }
}

/// Auto-updates `TimelineSelection::Audio` / `TimelineSelection::Camera` from engine command replies.
pub(crate) fn select_audio_clips_from_reply(app: &mut PhotocraftApp, cmd: &str, reply: &Value) {
    if reply.get("pending") == Some(&Value::Bool(true)) {
        return;
    }
    if cmd == "animation.setPreviewQuality" {
        app.ui.timeline.last_linked_prefetch_key = None;
        return;
    }
    if cmd == "animation.camera.remove" {
        clear_camera_interaction_modes(&mut app.ui.timeline);
        return;
    }
    if cmd == "animation.camera.enable" && reply.get("enabled") == Some(&Value::Bool(false)) {
        clear_camera_interaction_modes(&mut app.ui.timeline);
        return;
    }
    if cmd == "animation.camera.setKey" {
        app.ui.timeline.camera_free_preview = None;
        return;
    }
    if matches!(
        cmd,
        "animation.camera.setDepthKey"
            | "animation.camera.editDepthKeys"
            | "animation.camera.deleteDepthKeys"
            | "animation.camera.setMultiplane"
            | "animation.camera.setDof"
    ) {
        app.ui.timeline.camera_depth_free_preview = None;
        app.ui.timeline.multiplane_live_preview = None;
        return;
    }
    if cmd == "animation.camera.setPostFx" {
        app.ui.timeline.post_fx_live_preview = None;
        return;
    }
    if cmd == "animation.camera.setParticles" || cmd.starts_with("animation.camera.particles.") {
        app.ui.timeline.particles_live_preview = None;
        return;
    }
    if cmd.starts_with("animation.camera.fx.") {
        app.ui.timeline.camera_fx_live_preview = None;
        return;
    }
    if matches!(
        cmd,
        "animation.fx.set" | "animation.fx.clear" | "animation.fx.applyPreset" | "animation.fx.mask.edit" | "animation.fx.mask.paint"
    ) {
        app.ui.timeline.anim_fx_live_preview = None;
        return;
    }
    if matches!(
        cmd,
        "animation.motion.setKey"
            | "animation.motion.deleteKey"
            | "animation.motion.moveKeys"
            | "animation.motion.setInterp"
            | "animation.motion.editKeys"
            | "animation.motion.setPivot"
            | "animation.motion.setEnabled"
            | "animation.motion.clearTrack"
    ) {
        app.ui.timeline.layer_motion_live_preview = None;
        return;
    }
    if cmd.starts_with("animation.puppet.") {
        app.ui.timeline.puppet_live_preview = None;
        return;
    }
    if matches!(cmd, "animation.camera.moveKeys" | "animation.camera.pasteKeys" | "animation.camera.duplicateKeys") {
        app.ui.timeline.camera_free_preview = None;
        if let Some(arr) = reply.get("frames").and_then(Value::as_array) {
            let frames: Vec<usize> = arr.iter().filter_map(|v| v.as_u64().map(|n| n as usize)).collect();
            if !frames.is_empty() {
                app.ui.timeline.selection.set_camera_frames(frames);
            }
        }
        return;
    }
    if !matches!(
        cmd,
        "animation.audio.import"
            | "animation.audio.importBatch"
            | "animation.audio.duplicateTrack"
            | "animation.audio.split"
            | "animation.audio.paste"
            | "animation.audio.duplicate"
            | "animation.audio.join"
    ) {
        return;
    }
    let len = app.session.active().and_then(|s| s.doc.timeline.as_ref()).map_or(1, |t| t.duration.max(1));
    let mut ids: Vec<AudioClipId> = Vec::new();
    if let Some(arr) = reply.get("createdClipIds").and_then(Value::as_array) {
        for v in arr {
            if let Some(id) = v.as_u64() {
                ids.push(AudioClipId(id));
            }
        }
    } else if let Some(id) = reply.get("clipId").and_then(Value::as_u64) {
        ids.push(AudioClipId(id));
    }
    if ids.is_empty() {
        return;
    }
    if cmd == "animation.audio.split"
        && let TimelineSelection::Audio { clips, .. } = &app.ui.timeline.selection
    {
        for &existing in clips {
            if !ids.contains(&existing) {
                ids.push(existing);
            }
        }
    }
    app.ui.timeline.selection.set_audio_clips(ids, 0, len.saturating_sub(1));
}

/// Public entry point for contextual Spacebar Play/Pause playback toggle.
pub(crate) fn toggle_playback(app: &mut PhotocraftApp, ctx: &egui::Context) {
    apply_playback_toggle(app, ctx, false, true, false);
}

pub(crate) fn apply_move_clips_to_new_track(app: &mut PhotocraftApp, items: Vec<(u64, f64)>) {
    if items.is_empty() {
        return;
    }
    let payload: Vec<Value> = items
        .into_iter()
        .map(|(cid, start_sec)| json!({ "clipId": cid, "startSec": start_sec }))
        .collect();
    if let Err(e) = app.run("animation.audio.moveClips", json!({ "createNewTrack": true, "clips": payload })) {
        app.ui.status = e;
        app.ui.status_error = true;
    }
}

fn apply_anim_fx_quick(app: &mut PhotocraftApp, afx: crate::panels::anim_fx_studio::AnimFxQuickMenuResult) {
    if let Some((from, to)) = afx.set_quick_range {
        app.ui.timeline.anim_fx_ui.quick_range_from = from;
        app.ui.timeline.anim_fx_ui.quick_range_to = to;
    }
    if !afx.actions.is_empty() {
        app.ui.timeline.anim_fx_live_preview = None;
        for (cmd, params) in afx.actions {
            if let Err(e) = app.run(cmd, params) {
                app.ui.status = e;
                app.ui.status_error = true;
            }
        }
    }
}

fn apply_live_preview_toggles(app: &mut PhotocraftApp, ctx: &egui::Context, c: &TimelineFrameCollect) {
    if let Some(ak) = c.set_layer_auto_key {
        app.ui.timeline.layer_motion_ui.auto_key = ak;
        if ak {
            app.ui.timeline.layer_motion_live_preview = None;
            app.ui.timeline.puppet_live_preview = None;
        }
    }
    if let Some(prev) = c.set_layer_motion_preview.clone() {
        app.ui.timeline.layer_motion_live_preview = prev;
        ctx.request_repaint();
    }
    if let Some(prev) = c.set_puppet_live_preview.clone() {
        app.ui.timeline.puppet_live_preview = prev;
        ctx.request_repaint();
    }
    if let Some(prev) = c.set_post_fx_preview {
        app.ui.timeline.post_fx_live_preview = prev;
        ctx.request_repaint();
    }
}

/// Executes a Step / Hold command immediately when `value <= 100` or the user has already
/// confirmed high values in this session; otherwise opens the one-time per-session modal.
pub(crate) fn request_or_run_step_hold(
    app: &mut PhotocraftApp,
    label: &str,
    value: u32,
    command: &'static str,
    params: Value,
) {
    if value <= HIGH_STEP_HOLD_WARN_THRESHOLD || app.ui.timeline.high_step_hold_confirmed {
        app.ui.timeline.pending_high_step_confirm = None;
        if let Err(e) = app.run(command, params) {
            app.ui.status = e;
            app.ui.status_error = true;
        }
        return;
    }
    app.ui.timeline.anim_fx_live_preview = None;
    app.ui.timeline.pending_high_step_confirm = Some(PendingHighStepConfirm {
        label: label.to_owned(),
        value,
        command,
        params,
    });
}

fn apply_step_request(app: &mut PhotocraftApp, ctx: &egui::Context, tl: &Option<photocraft_doc::Timeline>, req: Option<u32>) {
    let Some(target_step) = req else { return };
    request_or_run_step_hold(
        app,
        "Timeline Step",
        target_step,
        "animation.setStep",
        json!({ "step": target_step }),
    );
    if app.ui.timeline.pending_high_step_confirm.is_some() {
        app.ui.timeline.step_input = tl.as_ref().map_or(1, |t| t.step).to_string();
        ctx.request_repaint();
    }
}

fn apply_collected(app: &mut PhotocraftApp, ctx: &egui::Context, tl: &Option<photocraft_doc::Timeline>, c: TimelineFrameCollect) {
    apply_timeline_toggles(app, ctx, tl, &c);
    apply_live_preview_toggles(app, ctx, &c);
    apply_playback_toggle(app, ctx, c.stop_play, c.toggle_play, c.scrubbed_frame.is_some());
    apply_step_request(app, ctx, tl, c.set_step_request);
    if let Some(spd) = c.set_playback_speed {
        app.ui.timeline.playback_speed = spd.clamp(0.25, 2.0);
        if app.ui.timeline.playing {
            let now = ctx.input(|i| i.time);
            start_playback_audio_at_current(app, now);
        }
    }
    for (cmd, p) in c.actions {
        let chain_layer = c.scene && cmd == "timeline.create";
        let result = app.run(cmd, p);
        match &result {
            Ok(reply) => select_audio_clips_from_reply(app, cmd, reply),
            Err(e) => {
                app.ui.status = e.clone();
                app.ui.status_error = true;
            }
        }
        if cmd == "animation.cel.paste"
            && let Ok(reply) = &result
        {
            let converted = reply.get("converted").and_then(Value::as_bool).unwrap_or(false);
            let recentered = reply.get("recentered").and_then(Value::as_bool).unwrap_or(false);
            if converted || recentered {
                app.ui.status = match (converted, recentered) {
                    (true, true) => tl!("Pasted frames converted to document color format and centered.").into(),
                    (true, false) => tl!("Pasted frames converted to document color format.").into(),
                    (false, true) => tl!("Pasted frames centered to match canvas size.").into(),
                    (false, false) => app.ui.status.clone(),
                };
            }
        }
        if chain_layer && result.is_ok() {
            let _ = app.run("layer.new.layer", json!({}));
        }
    }
    if let Some(items) = c.move_clips_to_new_track {
        apply_move_clips_to_new_track(app, items);
    }
    if let Some(with_bg) = c.quick_capture {
        run_smart_capture(app, with_bg);
    }
    if let Some((sf, ef, label)) = c.camera_save_clip_preset {
        apply_save_clip_as_preset(app, ctx, sf, ef, &label);
    }
    for (cmd_id, show) in c.panel_commands {
        queue_panel_cmd(ctx, cmd_id, show);
    }
    if let Some(lid) = c.open_layer_graph {
        focus_layer_graph(app, ctx, lid, None);
    }
    if let Some(lid) = c.open_live_loop_editor
        && let Some(st) = app.session.active()
        && let Some(v) = st.doc.layer(lid).and_then(|l| l.video.as_ref())
    {
        app.ui.timeline.live_loop_editor = Some(LiveLoopEditorState::from_video(lid, v));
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
    let scrub_req = c.scrubbed_frame.map(|f| (f, c.scrub_is_drag)).or_else(|| {
        if c.scrub_after_actions {
            app.session.active().and_then(|st| st.doc.timeline.as_ref()).map(|t| (t.current, false))
        } else {
            None
        }
    });
    if let Some((target, is_drag)) = scrub_req {
        if !app.ui.timeline.playing
            && app.ui.timeline.audio_scrub_enabled
            && (!is_drag || app.ui.timeline.last_scrub_audio_frame != Some(target))
            && let Some(st) = app.session.active()
            && let (Some(audio), Some(t)) = (st.doc.audio.as_ref(), st.doc.timeline.as_ref())
            && app.audio_player.play_scrub_frame(
                audio,
                t,
                target,
                crate::panels::timeline_audio::ScrubOptions {
                    exact_frame: app.ui.timeline.audio_scrub_exact_frame,
                    window_ms: app.ui.timeline.audio_scrub_window_ms,
                    volume: app.ui.timeline.audio_scrub_volume,
                    is_drag,
                    mute_backward_drag: app.ui.timeline.audio_scrub_mute_backward,
                },
            )
        {
            app.ui.timeline.last_scrub_audio_frame = Some(target);
        }
    } else if !ctx.input(|i| i.pointer.any_down()) {
        app.ui.timeline.last_scrub_audio_frame = None;
    }
    if let Some(target) = c.open_seq_import {
        start_sequence_import_dialog(app, target);
    }
    if let Some(tid) = c.open_audio_import_on_track {
        start_audio_import_dialog(app, AudioImportMode::OnTrack(tid));
    } else if c.open_audio_add_track {
        start_audio_import_dialog(app, AudioImportMode::AddTrack);
    } else if c.open_audio_import {
        start_audio_import_dialog(app, AudioImportMode::Replace);
    }
    crate::panels::timeline_anim_tools::apply_anim_tools_collect(app, c.anim_tools);
    crate::panels::timeline_anim_3b::apply_anim_3b_collect(app, ctx, c.anim_3b);
    apply_anim_fx_quick(app, c.anim_fx_quick);
    let (doc_cloned, active_layer) = match app.session.active() {
        Some(st) => {
            if let Some((_, fp_frame, _)) = app.ui.timeline.camera_free_preview
                && let Some(t) = st.doc.timeline.as_ref()
                && t.current != fp_frame
            {
                app.ui.timeline.camera_free_preview = None;
            }
            if let Some((_, dfp_frame, _)) = app.ui.timeline.camera_depth_free_preview
                && let Some(t) = st.doc.timeline.as_ref()
                && t.current != dfp_frame
            {
                app.ui.timeline.camera_depth_free_preview = None;
            }
            (Some(st.doc.clone()), st.active_layer)
        }
        None => (None, None),
    };
    app.ui.timeline.sanitize_and_sync_selection(doc_cloned.as_deref(), active_layer);
    sync_camera_modes_with_doc(app, doc_cloned.as_deref());
}

pub(crate) fn sync_timeline_selection_from_app(app: &mut PhotocraftApp) {
    let (doc_cloned, active_layer) = match app.session.active() {
        Some(st) => (Some(st.doc.clone()), st.active_layer),
        None => (None, None),
    };
    app.ui.timeline.sanitize_and_sync_selection(doc_cloned.as_deref(), active_layer);
    sync_camera_modes_with_doc(app, doc_cloned.as_deref());
}

fn detect_float_edges(rect: Rect, pos: egui::Pos2) -> u8 {
    let outer = rect.expand(3.0);
    if !outer.contains(pos) {
        return 0;
    }
    let mut edges = 0u8;
    if pos.x <= rect.left() + 6.0 {
        edges |= 1;
    } else if pos.x >= rect.right() - 6.0 {
        edges |= 2;
    }
    if pos.y <= rect.top() + 6.0 {
        edges |= 4;
    } else if pos.y >= rect.bottom() - 6.0 {
        edges |= 8;
    }
    edges
}

fn edge_cursor(edges: u8) -> egui::CursorIcon {
    match edges {
        1 | 2 => egui::CursorIcon::ResizeHorizontal,
        4 | 8 => egui::CursorIcon::ResizeVertical,
        5 | 10 => egui::CursorIcon::ResizeNwSe,
        6 | 9 => egui::CursorIcon::ResizeNeSw,
        _ => egui::CursorIcon::Default,
    }
}

fn clamp_float_pos(ctx: &egui::Context, pos: [f32; 2], size: [f32; 2]) -> [f32; 2] {
    let screen = ctx.content_rect();
    let min_y = screen.top() + 56.0;
    let max_x = (screen.right() - size[0]).max(screen.left());
    let max_y = (screen.bottom() - size[1]).max(min_y);
    [pos[0].clamp(screen.left(), max_x), pos[1].clamp(min_y, max_y)]
}

pub(crate) fn blocks_canvas_pointer(app: &PhotocraftApp, ctx: &egui::Context) -> bool {
    if !app.ui.timeline.open || app.ui.timeline.docked_bottom {
        return false;
    }
    if app.ui.timeline.float_resize.is_some() {
        return true;
    }
    let Some(lr) = app.ui.timeline.last_rect else {
        return false;
    };
    let expanded = lr.expand(8.0);
    ctx.input(|i| i.pointer.hover_pos().or_else(|| i.pointer.interact_pos()))
        .is_some_and(|p| expanded.contains(p))
}

fn apply_resize_delta(start: Rect, edges: u8, dx: f32, dy: f32) -> ([f32; 2], [f32; 2]) {
    let mut left = start.left();
    let mut right = start.right();
    let mut top = start.top();
    let mut bottom = start.bottom();
    if edges & 1 != 0 {
        left = (start.left() + dx).clamp(right - FLOAT_MAX_W, right - FLOAT_MIN_W);
    } else if edges & 2 != 0 {
        right = (start.right() + dx).clamp(left + FLOAT_MIN_W, left + FLOAT_MAX_W);
    }
    if edges & 4 != 0 {
        top = (start.top() + dy).clamp(bottom - FLOAT_MAX_H, bottom - FLOAT_MIN_H);
    } else if edges & 8 != 0 {
        bottom = (start.bottom() + dy).clamp(top + FLOAT_MIN_H, top + FLOAT_MAX_H);
    }
    ([left, top], [(right - left).clamp(FLOAT_MIN_W, FLOAT_MAX_W), (bottom - top).clamp(FLOAT_MIN_H, FLOAT_MAX_H)])
}

fn update_float_resize(ctx: &egui::Context, app: &mut PhotocraftApp, locked: bool) {
    if locked || app.ui.timeline.strip_drag.is_some() || app.ui.timeline.audio_clip_drag.is_some() || app.ui.timeline.motion_key_drag.is_some() {
        app.ui.timeline.float_resize = None;
        return;
    }
    let pointer_down = ctx.input(|i| i.pointer.primary_down());
    if !pointer_down {
        app.ui.timeline.float_resize = None;
    }
    if let Some(rs) = app.ui.timeline.float_resize {
        ctx.set_cursor_icon(edge_cursor(rs.edges));
        if let Some(pos) = ctx.input(|i| i.pointer.latest_pos()) {
            let (new_pos, new_size) = apply_resize_delta(rs.start_rect, rs.edges, pos.x - rs.start_pos[0], pos.y - rs.start_pos[1]);
            app.ui.timeline.float_pos = Some(clamp_float_pos(ctx, new_pos, new_size));
            app.ui.timeline.float_size = new_size;
        }
        return;
    }
    let Some(lr) = app.ui.timeline.last_rect else { return };
    let Some(hover) = ctx.input(|i| i.pointer.hover_pos()) else { return };
    if ctx.any_popup_open() {
        return;
    }
    let over_other_win = ctx.layer_id_at(hover).is_some_and(|l| {
        app.ui.timeline.last_win_layer.is_some_and(|wl| l != wl && l.order == egui::Order::Middle)
    });
    if over_other_win {
        return;
    }
    let edges = detect_float_edges(lr, hover);
    if edges != 0 {
        ctx.set_cursor_icon(edge_cursor(edges));
        if ctx.input(|i| i.pointer.primary_pressed()) {
            app.ui.timeline.float_resize = Some(FloatResizeState { edges, start_pos: [hover.x, hover.y], start_rect: lr });
        }
    }
}

fn timeline_escape_blocked(app: &PhotocraftApp, ctx: &egui::Context) -> bool {
    let any_panel_vis = app.ui.timeline.open
        || crate::panel_docking::is_visible(app, "window.panel.audioStudio")
        || crate::panel_docking::is_visible(app, "window.panel.cameraStudio")
        || crate::panel_docking::is_visible(app, "window.panel.cameraPresets")
        || crate::panel_docking::is_visible(app, "window.panel.multiplane")
        || crate::panel_docking::is_visible(app, "window.panel.animFx")
        || crate::panel_docking::is_visible(app, "window.panel.layerMotion")
        || app.ui.timeline.anim_fx_ui.pin_brush_active
        || app.ui.timeline.anim_fx_pin_stroke.is_some()
        || app.ui.timeline.anim_fx_gizmo_drag.is_some()
        || app.ui.timeline.post_fx_live_preview.is_some()
        || app.ui.timeline.particles_live_preview.is_some()
        || app.ui.timeline.camera_fx_live_preview.is_some()
        || app.ui.timeline.layer_motion_live_preview.is_some()
        || app.ui.timeline.layer_motion_gizmo_drag.is_some()
        || app.ui.timeline.motion_path_drag.is_some()
        || app.ui.timeline.layer_motion_ui.edit_on_canvas
        || app.ui.timeline.layer_motion_ui.rest_pose
        || app.ui.timeline.puppet_live_preview.is_some()
        || app.ui.timeline.puppet_pin_drag.is_some()
        || app.ui.timeline.layer_motion_ui.puppet_edit_on_canvas
        || app.ui.timeline.motion_key_drag.is_some()
        || app.ui.timeline.motion_key_selection.is_some();
    !any_panel_vis
        || crate::shortcut_dispatch::Focus::of(ctx) == crate::shortcut_dispatch::Focus::Text
        || app.drag.is_some()
        || app.ui.transform.is_some()
        || crate::lasso_ui::active(app)
        || crate::canvas::anim_inspect_overlay::anim_polygonal_active(app)
        || app.ui.crop_rect.is_some()
        || ctx.any_popup_open()
        || egui::Popup::is_any_open(ctx)
}

fn cancel_active_timeline_drag(tl_ui: &mut TimelineUi) {
    tl_ui.strip_drag = None;
    tl_ui.drag_base_selection = None;
    tl_ui.audio_clip_drag = None;
    tl_ui.audio_rename = None;
    tl_ui.camera_drag = None;
    tl_ui.camera_key_drag = None;
    tl_ui.camera_free_preview = None;
    tl_ui.camera_depth_free_preview = None;
    tl_ui.multiplane_live_preview = None;
    tl_ui.post_fx_live_preview = None;
    tl_ui.particles_live_preview = None;
    tl_ui.camera_fx_live_preview = None;
    tl_ui.anim_fx_live_preview = None;
    tl_ui.anim_fx_pin_stroke = None;
    tl_ui.anim_fx_gizmo_drag = None;
    tl_ui.anim_fx_ui.pin_brush_active = false;
    tl_ui.layer_motion_live_preview = None;
    tl_ui.puppet_live_preview = None;
    tl_ui.layer_motion_ui.rest_pose = false;
    clear_layer_motion_canvas_edit(tl_ui);
    tl_ui.motion_key_drag = None;
    tl_ui.motion_key_selection = None;
    tl_ui.motion_key_anchor = None;
    tl_ui.multiplane_ui.overhead_drag_layer = None;
    tl_ui.multiplane_ui.overhead_drag_cam = None;
    tl_ui.camera_drag_to_frame = false;
    tl_ui.camera_frame_box_drag = None;
    crate::canvas::camera_overlay::cancel_pip_drag(tl_ui);
    tl_ui.camera_graph.key_drag = None;
    tl_ui.camera_graph.bezier_drag = None;
    tl_ui.camera_graph.box_select = None;
    tl_ui.camera_graph.playhead_drag = false;
    tl_ui.camera_graph.layer_graph.cancel_drag();
    tl_ui.float_resize = None;
    tl_ui.stack_layer_drag = None;
    tl_ui.stack_rename = None;
    tl_ui.onion.shift_trace_editing = false;
    tl_ui.camera_edit_on_canvas = false;
}

fn close_top_timeline_popover(tl_ui: &mut TimelineUi) {
    if tl_ui.pending_audio_drop.is_some() {
        tl_ui.pending_audio_drop = None;
    } else if tl_ui.popover_frame.is_some() {
        tl_ui.popover_frame = None;
    } else if (tl_ui.onion.popup_open && !tl_ui.onion.pinned)
        || (tl_ui.camera_popup.open && !tl_ui.camera_popup.pinned)
        || (tl_ui.cel_kind_popup.open && !tl_ui.cel_kind_popup.pinned)
        || (tl_ui.capture_popup.open && !tl_ui.capture_popup.pinned)
    {
        if !tl_ui.onion.pinned {
            tl_ui.onion.popup_open = false;
        }
        if !tl_ui.camera_popup.pinned {
            tl_ui.camera_popup.open = false;
        }
        if !tl_ui.cel_kind_popup.pinned {
            tl_ui.cel_kind_popup.open = false;
        }
        if !tl_ui.capture_popup.pinned {
            tl_ui.capture_popup.open = false;
        }
    } else if tl_ui.scene.open {
        tl_ui.scene.open = false;
    }
}

fn cancel_top_drag_on_escape(tl_ui: &mut TimelineUi) {
    if tl_ui.motion_key_drag.is_some() {
        tl_ui.motion_key_drag = None;
    } else if tl_ui.anim_fx_pin_stroke.is_some() || tl_ui.anim_fx_gizmo_drag.is_some() {
        tl_ui.anim_fx_pin_stroke = None;
        tl_ui.anim_fx_gizmo_drag = None;
        tl_ui.anim_fx_live_preview = None;
        if tl_ui.layer_motion_live_preview.as_ref().is_some_and(|p| p.dragging) {
            tl_ui.layer_motion_live_preview = None;
        }
    } else if tl_ui.anim_fx_ui.pin_brush_active {
        tl_ui.anim_fx_ui.pin_brush_active = false;
        tl_ui.anim_fx_live_preview = None;
    } else if let Some(drag) = tl_ui.puppet_pin_drag.take() {
        tl_ui.puppet_live_preview = drag.pre_drag_preview;
    } else if let Some(drag) = tl_ui.motion_path_drag.take() {
        tl_ui.layer_motion_live_preview = drag.pre_drag_preview;
    } else if let Some(drag) = tl_ui.layer_motion_gizmo_drag.take() {
        tl_ui.layer_motion_live_preview = drag.pre_drag_preview;
    } else if tl_ui.camera_graph.layer_graph.has_active_drag() {
        tl_ui.camera_graph.layer_graph.cancel_drag();
        tl_ui.layer_motion_live_preview = None;
        tl_ui.puppet_live_preview = None;
    } else if tl_ui.puppet_live_preview.is_some() {
        tl_ui.puppet_live_preview = None;
    } else if tl_ui.layer_motion_live_preview.is_some() {
        tl_ui.layer_motion_live_preview = None;
    } else if tl_ui.post_fx_live_preview.is_some() {
        tl_ui.post_fx_live_preview = None;
    } else if tl_ui.camera_graph.fx_graph.has_active_drag() {
        tl_ui.camera_graph.fx_graph.cancel_drag();
        tl_ui.camera_fx_live_preview = None;
    } else if tl_ui.camera_fx_live_preview.is_some() {
        tl_ui.camera_fx_live_preview = None;
    } else if tl_ui.particles_live_preview.is_some() {
        tl_ui.particles_live_preview = None;
    } else if tl_ui.layer_motion_ui.puppet_edit_on_canvas {
        tl_ui.layer_motion_ui.puppet_edit_on_canvas = false;
        tl_ui.puppet_banner_rect = None;
    } else if tl_ui.layer_motion_ui.edit_on_canvas {
        tl_ui.layer_motion_ui.edit_on_canvas = false;
        tl_ui.layer_motion_banner_rect = None;
    } else if tl_ui.layer_motion_ui.rest_pose {
        tl_ui.layer_motion_ui.rest_pose = false;
    } else if tl_ui.camera_drag_to_frame {
        tl_ui.camera_drag_to_frame = false;
        tl_ui.camera_frame_box_drag = None;
    } else {
        cancel_active_timeline_drag(tl_ui);
    }
}

/// Enforces strict Esc priority: active drag/edit -> open popover/modal -> clear multi-selection.
pub(crate) fn handle_timeline_escape(app: &mut PhotocraftApp, ctx: &egui::Context) -> bool {
    if timeline_escape_blocked(app, ctx) {
        return false;
    }
    let tl_ui = &app.ui.timeline;
    let has_drag = tl_ui.strip_drag.is_some()
        || tl_ui.audio_clip_drag.is_some()
        || tl_ui.audio_rename.is_some()
        || tl_ui.camera_drag.is_some()
        || tl_ui.camera_key_drag.is_some()
        || tl_ui.camera_graph.key_drag.is_some()
        || tl_ui.camera_graph.bezier_drag.is_some()
        || tl_ui.camera_graph.box_select.is_some()
        || tl_ui.camera_graph.playhead_drag
        || tl_ui.camera_graph.layer_graph.has_active_drag()
        || tl_ui.camera_graph.fx_graph.has_active_drag()
        || tl_ui.float_resize.is_some()
        || tl_ui.stack_layer_drag.is_some()
        || tl_ui.stack_rename.is_some()
        || tl_ui.onion.shift_trace_editing
        || tl_ui.camera_drag_to_frame
        || tl_ui.camera_pip_drag.is_some()
        || tl_ui.multiplane_ui.overhead_drag_layer.is_some()
        || tl_ui.multiplane_ui.overhead_drag_cam.is_some()
        || tl_ui.anim_fx_live_preview.is_some()
        || tl_ui.anim_fx_pin_stroke.is_some()
        || tl_ui.anim_fx_gizmo_drag.is_some()
        || tl_ui.anim_fx_ui.pin_brush_active
        || tl_ui.post_fx_live_preview.is_some()
        || tl_ui.particles_live_preview.is_some()
        || tl_ui.camera_fx_live_preview.is_some()
        || tl_ui.layer_motion_live_preview.is_some()
        || tl_ui.layer_motion_gizmo_drag.is_some()
        || tl_ui.motion_path_drag.is_some()
        || tl_ui.layer_motion_ui.edit_on_canvas
        || tl_ui.layer_motion_ui.rest_pose
        || tl_ui.puppet_live_preview.is_some()
        || tl_ui.puppet_pin_drag.is_some()
        || tl_ui.layer_motion_ui.puppet_edit_on_canvas
        || tl_ui.motion_key_drag.is_some()
        || tl_ui.camera_edit_on_canvas;
    let has_popover = tl_ui.pending_audio_drop.is_some()
        || tl_ui.popover_frame.is_some()
        || (tl_ui.capture_popup.open && !tl_ui.capture_popup.pinned)
        || (tl_ui.cel_kind_popup.open && !tl_ui.cel_kind_popup.pinned)
        || (tl_ui.camera_popup.open && !tl_ui.camera_popup.pinned)
        || (tl_ui.onion.popup_open && !tl_ui.onion.pinned)
        || tl_ui.scene.open;
    let has_preset_preview = tl_ui.camera_preset_preview.is_some() || tl_ui.camera_presets_ui.preview_pinned;
    let can_clear_sel = tl_ui.motion_key_selection.is_some()
        || tl_ui.selected_audio_vol_point.is_some()
        || tl_ui.selection.is_multi()
        || (!tl_ui.selection.is_empty()
            && app.ui.view.screen_mode == "standard"
            && app.session.active().is_none_or(|st| st.doc.selection.is_none()));
    if !has_drag && !has_popover && !has_preset_preview && !can_clear_sel {
        return false;
    }
    if !ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape)) {
        return false;
    }
    if has_preset_preview {
        crate::panels::timeline_camera_presets::clear_preset_preview_state(&mut app.ui.timeline);
    } else if has_drag {
        cancel_top_drag_on_escape(&mut app.ui.timeline);
    } else if has_popover {
        close_top_timeline_popover(&mut app.ui.timeline);
    } else {
        app.ui.timeline.selection.clear();
        app.ui.timeline.selection_cell_anchor = None;
        app.ui.timeline.drag_base_selection = None;
        app.ui.timeline.selected_frames.clear();
        app.ui.timeline.selection_anchor = None;
        app.ui.timeline.motion_key_selection = None;
        app.ui.timeline.motion_key_anchor = None;
        app.ui.timeline.selected_audio_vol_point = None;
    }
    true
}

/// Render the Timeline docked at the bottom edge of the workspace (must run before `CentralPanel`).
pub fn panel_body(app: &mut PhotocraftApp, ui: &mut egui::Ui) {
    app.ui.timeline.open = true;
    app.ui.timeline.docked_bottom = true;
    render_timeline_panel(app, ui, false);
}

pub fn docked_panel(app: &mut PhotocraftApp, ui: &mut egui::Ui) {
    if app.ui.docking.is_some() {
        return;
    }
    render_timeline_panel(app, ui, true);
}

fn commit_timeline_zoom_scroll(
    app: &mut PhotocraftApp,
    tl: &Option<photocraft_doc::Timeline>,
    pitch: f32,
    mut stack_scroll: egui::Vec2,
    collected: &TimelineFrameCollect,
) {
    let old_pitch = app.ui.timeline.cell_pitch;
    let zoom_changed = (pitch - old_pitch).abs() > 1e-4;
    if !collected.zoom_scroll_applied
        && zoom_changed
        && let Some(tl_cur) = tl.as_ref()
    {
        stack_scroll.x = (stack_scroll.x + tl_cur.current as f32 * (pitch - old_pitch)).max(0.0);
    }
    if let Some(linked) = collected.set_sync_zoom_scroll {
        app.ui.timeline.sync_zoom_scroll = linked;
    }
    app.ui.timeline.stack_scroll.y = stack_scroll.y;
    let should_broadcast = collected.sync_zoom_reenabled
        || (app.ui.timeline.sync_zoom_scroll
            && (zoom_changed || collected.zoom_scroll_applied || collected.scroll_changed_by_user));
    if should_broadcast {
        app.ui.timeline.broadcast_zoom_scroll(pitch, stack_scroll.x);
    } else if !app.ui.timeline.sync_zoom_scroll {
        app.ui.timeline.cell_pitch = pitch;
        app.ui.timeline.timeline_scroll_x = stack_scroll.x.max(0.0);
        app.ui.timeline.stack_scroll.x = stack_scroll.x.max(0.0);
    }
}

fn render_timeline_panel(app: &mut PhotocraftApp, ui: &mut egui::Ui, wrap_panel: bool) {
    if !app.ui.timeline.open || !app.ui.timeline.docked_bottom {
        return;
    }
    app.ui.timeline.drawn_docked_this_frame = true;
    sync_timeline_selection_from_app(app);
    let tl = app.session.active().and_then(|d| d.doc.timeline.clone());
    let have_doc = app.session.active().is_some();
    let t = Tokens::get(ui.ctx());
    let locked = app.session.prefs().workspace_locked;

    let mut hide_sources = app.ui.timeline.hide_sources;
    let mut seq_opts = SeqImportUiOpts {
        use_step: app.ui.timeline.import_use_step,
        auto_hold_duplicates: app.ui.timeline.import_auto_hold_duplicates,
        half_scale: app.ui.timeline.import_half_scale,
        linked: app.ui.timeline.import_linked,
    };
    let mut pitch = app.ui.timeline.cell_pitch;
    let mut frame_input = app.ui.timeline.frame_input.clone();
    let mut step_input = app.ui.timeline.step_input.clone();
    let mut selection = app.ui.timeline.selection.clone();
    let mut selection_anchor = app.ui.timeline.selection_cell_anchor;
    let mut drag_base = app.ui.timeline.drag_base_selection.clone();
    let mut strip_drag = app.ui.timeline.strip_drag;
    let mut context_frame = app.ui.timeline.context_frame;
    let mut last_header_rect = app.ui.timeline.last_header_rect;
    let mut last_strip_rect = app.ui.timeline.last_strip_rect;
    let mut last_scrolled_frame = app.ui.timeline.last_scrolled_frame;
    let mut stack_scroll = app.ui.timeline.stack_scroll;
    stack_scroll.x = app.ui.timeline.timeline_scroll_x;
    let mut stack_col = StackColumnState {
        selected_layers: app.ui.timeline.stack_selected_layers.clone(),
        layer_anchor: app.ui.timeline.stack_layer_anchor,
        rename: app.ui.timeline.stack_rename.clone(),
        layer_drag: app.ui.timeline.stack_layer_drag,
    };
    let mut audio_clip_drag = app.ui.timeline.audio_clip_drag.clone();
    let mut selected_audio_vol_point = app.ui.timeline.selected_audio_vol_point;
    let mut audio_rename = app.ui.timeline.audio_rename.clone();
    let mut audio_wf_gain = app.ui.timeline.audio_waveform_gain;
    let mut audio_quick_duck_ramp = app.ui.timeline.audio_quick_duck_ramp_sec;
    let mut audio_track_rects = std::mem::take(&mut app.ui.timeline.audio_track_rects);
    let has_audio_cb = app.session.audio_clipboard.as_ref().is_some_and(|c| !c.entries.is_empty());
    let mut audio_ui = AudioUiState {
        source: AudioPanelSource::Timeline,
        clip_drag: &mut audio_clip_drag,
        selected_vol_point: &mut selected_audio_vol_point,
        rename: &mut audio_rename,
        waveform_gain: &mut audio_wf_gain,
        quick_duck_ramp_sec: &mut audio_quick_duck_ramp,
        track_rects: &mut audio_track_rects,
        new_track_drop_rect: None,
        has_clipboard: has_audio_cb,
    };
    let mut cam_key_anchor = app.ui.timeline.camera_key_anchor;
    let mut cam_key_drag = app.ui.timeline.camera_key_drag.clone();
    let mut cam_graph = app.ui.timeline.camera_graph.clone();
    let mut cam_rename_buf = app.ui.timeline.camera_rename_buf.clone();
    let mut cam_stretch_factor = app.ui.timeline.camera_stretch_factor;
    let has_cam_cb = app.session.camera_clipboard.as_ref().is_some_and(|c| !c.is_empty());
    let mut cam_ui = crate::panels::timeline_camera::CameraUiState {
        key_anchor: &mut cam_key_anchor,
        key_drag: &mut cam_key_drag,
        graph: &mut cam_graph,
        rename_buf: &mut cam_rename_buf,
        stretch_factor: &mut cam_stretch_factor,
        has_clipboard: has_cam_cb,
    };
    let expanded_motion_layers = app.ui.timeline.expanded_motion_layers.clone();
    let single_row_motion_collapsed = app.ui.timeline.single_row_motion_collapsed;
    let mut motion_key_selection = app.ui.timeline.motion_key_selection.clone();
    let mut motion_key_anchor = app.ui.timeline.motion_key_anchor;
    let mut motion_key_drag = app.ui.timeline.motion_key_drag.clone();
    let mut motion_ui = crate::panels::timeline_motion_row::MotionRowUiState {
        expanded_layers: &expanded_motion_layers,
        single_row_collapsed: single_row_motion_collapsed,
        selected_keys: &mut motion_key_selection,
        key_anchor: &mut motion_key_anchor,
        key_drag: &mut motion_key_drag,
    };
    let mut collected = TimelineFrameCollect::default();

    let draw_body = |ui: &mut egui::Ui| {
        render_timeline_contents(
            app,
            ui,
            &t,
            &tl,
            have_doc,
            &mut hide_sources,
            &mut seq_opts,
            &mut pitch,
            &mut frame_input,
            &mut step_input,
            &mut selection,
            &mut selection_anchor,
            &mut drag_base,
            &mut strip_drag,
            &mut context_frame,
            &mut last_header_rect,
            &mut last_strip_rect,
            &mut last_scrolled_frame,
            &mut stack_scroll,
            &mut stack_col,
            &mut audio_ui,
            &mut cam_ui,
            &mut motion_ui,
            &mut collected,
        );
    };
    let (panel_rect, panel_layer) = if wrap_panel {
        let resp = egui::Panel::bottom("timeline_dock_bottom")
            .resizable(!locked)
            .size_range(130.0..=720.0)
            .default_size(app.ui.timeline.docked_height.clamp(130.0, 720.0))
            .frame(egui::Frame::NONE.fill(t.card).stroke(Stroke::new(1.0, t.card_border)).inner_margin(egui::Margin::same(8)))
            .show(ui, draw_body)
            .response;
        (resp.rect, resp.layer_id)
    } else {
        let resp = egui::Frame::NONE
            .inner_margin(egui::Margin::same(6))
            .show(ui, draw_body)
            .response;
        (resp.rect, resp.layer_id)
    };

    app.ui.timeline.docked_height = panel_rect.height().clamp(130.0, 720.0);
    app.ui.timeline.last_rect = Some(panel_rect);
    app.ui.timeline.last_win_layer = Some(panel_layer);
    app.ui.timeline.hide_sources = hide_sources;
    app.ui.timeline.import_use_step = seq_opts.use_step;
    app.ui.timeline.import_auto_hold_duplicates = seq_opts.auto_hold_duplicates;
    app.ui.timeline.import_half_scale = seq_opts.half_scale;
    app.ui.timeline.import_linked = seq_opts.linked;
    commit_timeline_zoom_scroll(app, &tl, pitch, stack_scroll, &collected);
    app.ui.timeline.frame_input = frame_input;
    app.ui.timeline.step_input = step_input;
    app.ui.timeline.selection = selection;
    app.ui.timeline.selection_cell_anchor = selection_anchor;
    app.ui.timeline.drag_base_selection = drag_base;
    app.ui.timeline.strip_drag = strip_drag;
    app.ui.timeline.context_frame = context_frame;
    app.ui.timeline.last_header_rect = last_header_rect;
    app.ui.timeline.last_strip_rect = last_strip_rect;
    app.ui.timeline.last_scrolled_frame = last_scrolled_frame;
    app.ui.timeline.stack_selected_layers = stack_col.selected_layers;
    app.ui.timeline.stack_layer_anchor = stack_col.layer_anchor;
    app.ui.timeline.stack_rename = stack_col.rename;
    app.ui.timeline.stack_layer_drag = stack_col.layer_drag;
    app.ui.timeline.audio_clip_drag = audio_clip_drag;
    app.ui.timeline.selected_audio_vol_point = selected_audio_vol_point;
    app.ui.timeline.audio_rename = audio_rename;
    app.ui.timeline.audio_waveform_gain = audio_wf_gain.clamp(0.25, 4.0);
    app.ui.timeline.audio_quick_duck_ramp_sec = audio_quick_duck_ramp.clamp(0.02, 2.0);
    app.ui.timeline.audio_track_rects = audio_track_rects;
    app.ui.timeline.audio_track_rects_frame = ui.ctx().cumulative_frame_nr();
    app.ui.timeline.camera_key_anchor = cam_key_anchor;
    app.ui.timeline.camera_key_drag = cam_key_drag;
    app.ui.timeline.camera_graph = cam_graph;
    app.ui.timeline.camera_rename_buf = cam_rename_buf;
    app.ui.timeline.camera_stretch_factor = cam_stretch_factor.clamp(0.1, 10.0);
    app.ui.timeline.motion_key_selection = motion_key_selection;
    app.ui.timeline.motion_key_anchor = motion_key_anchor;
    app.ui.timeline.motion_key_drag = motion_key_drag;

    let ctx = ui.ctx().clone();
    apply_collected(app, &ctx, &tl, collected);
}

fn clear_stale_studio_rects(app: &mut PhotocraftApp, cur_frame: u64) {
    if !app.ui.timeline.open {
        app.ui.timeline.last_rect = None;
        app.ui.timeline.last_win_layer = None;
        app.ui.timeline.float_resize = None;
        app.ui.timeline.audio_track_rects.clear();
    } else if app.ui.timeline.audio_track_rects_frame.saturating_add(1) < cur_frame {
        app.ui.timeline.audio_track_rects.clear();
    }
    if !crate::panel_docking::is_visible(app, "window.panel.audioStudio")
        || app.ui.timeline.last_audio_studio_frame.saturating_add(1) < cur_frame
    {
        app.ui.timeline.last_audio_studio_rect = None;
        app.ui.timeline.last_audio_studio_layer = None;
        app.ui.timeline.audio_studio_lane_rect = None;
        app.ui.timeline.audio_studio_content_x0 = None;
        app.ui.timeline.audio_studio_track_rects.clear();
    } else if app.ui.timeline.audio_studio_track_rects_frame.saturating_add(1) < cur_frame {
        app.ui.timeline.audio_studio_track_rects.clear();
    }
    if !crate::panel_docking::is_visible(app, "window.panel.cameraStudio")
        || app.ui.timeline.last_camera_studio_frame.saturating_add(1) < cur_frame
    {
        app.ui.timeline.last_camera_studio_rect = None;
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LiveLoopEditorState {
    pub layer_id: LayerId,
    pub mode: photocraft_doc::VideoLoopMode,
    pub from_1: usize,
    pub to_1: usize,
    pub forever: bool,
    pub repeats: u32,
    pub start_offset: usize,
    pub after_end: photocraft_doc::VideoLoopAfterEnd,
}

impl LiveLoopEditorState {
    pub(crate) fn from_video(layer_id: LayerId, v: &VideoData) -> Self {
        let max_idx = v.len().saturating_sub(1);
        let (from_0, to_0) = if v.live_loop.is_active() {
            (v.live_loop.from.min(max_idx), v.live_loop.to.clamp(v.live_loop.from.min(max_idx), max_idx))
        } else {
            v.drawn_frame_span().unwrap_or((0, max_idx))
        };
        Self {
            layer_id,
            mode: if v.live_loop.is_active() { v.live_loop.mode } else { photocraft_doc::VideoLoopMode::Loop },
            from_1: from_0 + 1,
            to_1: to_0 + 1,
            forever: v.live_loop.repeats.is_none(),
            repeats: v.live_loop.repeats.unwrap_or(2).max(1),
            start_offset: v.live_loop.start_offset,
            after_end: v.live_loop.after_end,
        }
    }
}

fn live_loop_mode_label(mode: photocraft_doc::VideoLoopMode) -> &'static str {
    match mode {
        photocraft_doc::VideoLoopMode::Off => "Off",
        photocraft_doc::VideoLoopMode::Loop => "Loop",
        photocraft_doc::VideoLoopMode::PingPong => "Ping-Pong",
    }
}

fn live_loop_mode_api(mode: photocraft_doc::VideoLoopMode) -> &'static str {
    match mode {
        photocraft_doc::VideoLoopMode::Off => "off",
        photocraft_doc::VideoLoopMode::Loop => "loop",
        photocraft_doc::VideoLoopMode::PingPong => "pingPong",
    }
}

fn live_loop_after_end_label(ae: photocraft_doc::VideoLoopAfterEnd) -> &'static str {
    match ae {
        photocraft_doc::VideoLoopAfterEnd::HoldLast => "Hold Last",
        photocraft_doc::VideoLoopAfterEnd::Blank => "Blank",
        photocraft_doc::VideoLoopAfterEnd::Continue => "Continue",
    }
}

fn live_loop_after_end_api(ae: photocraft_doc::VideoLoopAfterEnd) -> &'static str {
    match ae {
        photocraft_doc::VideoLoopAfterEnd::HoldLast => "holdLast",
        photocraft_doc::VideoLoopAfterEnd::Blank => "blank",
        photocraft_doc::VideoLoopAfterEnd::Continue => "continue",
    }
}

fn draw_live_loop_modal_fields(ui: &mut egui::Ui, t: &Tokens, ed: &mut LiveLoopEditorState, max_frames: usize) {
    ed.from_1 = ed.from_1.clamp(1, max_frames);
    ed.to_1 = ed.to_1.clamp(ed.from_1, max_frames);
    egui::Grid::new(egui::Id::unique("live-loop-editor-grid"))
        .num_columns(2)
        .spacing([10.0, 6.0])
        .show(ui, |ui| {
            ui.label(RichText::new(tl!("Mode")).color(t.text_dim));
            craft_ui::ComboBox::from_id_salt(egui::Id::unique("live-loop-mode"))
                .selected_text(tl!(live_loop_mode_label(ed.mode)))
                .width(160.0)
                .show_ui(ui, |ui| {
                    for m in [
                        photocraft_doc::VideoLoopMode::Off,
                        photocraft_doc::VideoLoopMode::Loop,
                        photocraft_doc::VideoLoopMode::PingPong,
                    ] {
                        ui.selectable_value(&mut ed.mode, m, tl!(live_loop_mode_label(m)));
                    }
                });
            ui.end_row();

            let from_lbl = ui.label(RichText::new(tl!("From")).color(t.text_dim));
            let from_resp = ui
                .add(egui::DragValue::new(&mut ed.from_1).range(1..=max_frames).speed(0.25))
                .labelled_by(from_lbl.id);
            if from_resp.changed() && ed.from_1 > ed.to_1 {
                ed.to_1 = ed.from_1;
            }
            ui.end_row();

            let to_lbl = ui.label(RichText::new(tl!("To")).color(t.text_dim));
            let to_resp = ui
                .add(egui::DragValue::new(&mut ed.to_1).range(1..=max_frames).speed(0.25))
                .labelled_by(to_lbl.id);
            if to_resp.changed() && ed.to_1 < ed.from_1 {
                ed.from_1 = ed.to_1;
            }
            ui.end_row();

            ui.label(RichText::new(tl!("Repeats")).color(t.text_dim));
            ui.horizontal(|ui| {
                ui.checkbox(&mut ed.forever, tl!("Forever"));
                if !ed.forever {
                    let rep_lbl = ui.label(RichText::new(tl!("Count")).size(11.0).color(t.text_dim));
                    ui.add(egui::DragValue::new(&mut ed.repeats).range(1..=9999).speed(0.2))
                        .labelled_by(rep_lbl.id);
                }
            });
            ui.end_row();

            let off_lbl = ui.label(RichText::new(tl!("Start Offset")).color(t.text_dim));
            ui.add(egui::DragValue::new(&mut ed.start_offset).range(0..=9999).speed(0.25))
                .labelled_by(off_lbl.id);
            ui.end_row();

            ui.label(RichText::new(tl!("After End")).color(t.text_dim));
            ui.add_enabled_ui(!ed.forever, |ui| {
                craft_ui::ComboBox::from_id_salt(egui::Id::unique("live-loop-after-end"))
                    .selected_text(tl!(live_loop_after_end_label(ed.after_end)))
                    .width(160.0)
                    .show_ui(ui, |ui| {
                        for ae in [
                            photocraft_doc::VideoLoopAfterEnd::HoldLast,
                            photocraft_doc::VideoLoopAfterEnd::Blank,
                            photocraft_doc::VideoLoopAfterEnd::Continue,
                        ] {
                            ui.selectable_value(&mut ed.after_end, ae, tl!(live_loop_after_end_label(ae)));
                        }
                    });
            });
            ui.end_row();
        });
}

fn show_live_loop_modal(app: &mut PhotocraftApp, ctx: &egui::Context, t: &Tokens) {
    let Some(mut ed) = app.ui.timeline.live_loop_editor.clone() else {
        return;
    };
    let Some((layer_name, max_frames, is_currently_active)) = app.session.active().and_then(|st| {
        let l = st.doc.layer(ed.layer_id)?;
        let v = l.video.as_ref()?;
        Some((l.name.clone(), v.len().max(1), v.live_loop.is_active()))
    }) else {
        app.ui.timeline.live_loop_editor = None;
        return;
    };

    if ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape)) {
        app.ui.timeline.live_loop_editor = None;
        return;
    }

    let mut close = false;
    let mut pending_cmd: Option<(&'static str, Value)> = None;

    egui::Modal::new(egui::Id::unique("timeline-live-loop-modal"))
        .backdrop_color(egui::Color32::from_black_alpha(48))
        .show(ctx, |ui| {
            ui.set_width(290.0);
            ui.label(RichText::new(format!("Live Loop - {layer_name}")).font(crate::theme::semibold(14.5)));
            ui.add_space(6.0);
            crate::widgets::hairline(ui);
            ui.add_space(8.0);

            draw_live_loop_modal_fields(ui, t, &mut ed, max_frames);

            ui.add_space(10.0);
            if ui
                .add_enabled(is_currently_active, egui::Button::new(tl!("Bake Loop to Frames")))
                .clicked()
            {
                pending_cmd = Some(("animation.loop.bake", json!({ "layer": ed.layer_id.0 })));
                close = true;
            }
            ui.add_space(8.0);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if crate::widgets::primary_button(ui, tl!("Apply"), 80.0).clicked() {
                    let repeats_val = if ed.forever { Value::Null } else { json!(ed.repeats.max(1)) };
                    pending_cmd = Some((
                        "animation.loop.set",
                        json!({
                            "layer": ed.layer_id.0,
                            "mode": live_loop_mode_api(ed.mode),
                            "from": ed.from_1.saturating_sub(1),
                            "to": ed.to_1.saturating_sub(1),
                            "repeats": repeats_val,
                            "startOffset": ed.start_offset,
                            "afterEnd": live_loop_after_end_api(ed.after_end),
                        }),
                    ));
                    close = true;
                }
                if crate::widgets::secondary_button(ui, tl!("Cancel"), 80.0).clicked() {
                    close = true;
                }
            });
        });

    app.ui.timeline.live_loop_editor = if close { None } else { Some(ed) };
    if let Some((cmd, params)) = pending_cmd {
        app.ui.timeline.playing = false;
        let _ = app.run(cmd, params);
    }
}

fn update_timeline_focus_on_press(app: &mut PhotocraftApp, ctx: &egui::Context, any_studio_open: bool) {
    if !any_studio_open {
        app.ui.timeline.focused = false;
        return;
    }
    if ctx.input(|i| i.pointer.any_pressed()) {
        let cur_frame = ctx.cumulative_frame_nr();
        let hit = ctx.input(|i| i.pointer.interact_pos()).is_some_and(|p| {
            (app.ui.timeline.open && app.ui.timeline.last_rect.is_some_and(|r| r.contains(p)))
                || app.ui.timeline.fresh_audio_studio_rect(cur_frame).is_some_and(|r| r.contains(p))
                || app.ui.timeline.fresh_camera_studio_rect(cur_frame).is_some_and(|r| r.contains(p))
        });
        app.ui.timeline.focused = hit;
    }
}

fn render_floating_timeline_window(
    app: &mut PhotocraftApp,
    ctx: &egui::Context,
    t: &Tokens,
    tl: &Option<photocraft_doc::Timeline>,
    have_doc: bool,
) {
    let drew_docked = std::mem::take(&mut app.ui.timeline.drawn_docked_this_frame);
    if !app.ui.timeline.docked_bottom && drew_docked {
        ctx.request_repaint();
    }
    if app.ui.docking.is_some() || app.ui.timeline.docked_bottom || drew_docked {
        return;
    }

    let locked = app.session.prefs().workspace_locked;
    update_float_resize(ctx, app, locked);
    let float_w = app.ui.timeline.float_size[0].clamp(FLOAT_MIN_W, FLOAT_MAX_W);
    let float_h = app.ui.timeline.float_size[1].clamp(FLOAT_MIN_H, FLOAT_MAX_H);
    let canvas = app.last_canvas_rect;
    let raw_fp = *app.ui.timeline.float_pos.get_or_insert_with(|| {
        [(canvas.right() - float_w - 16.0).max(canvas.left() + 8.0), canvas.top() + 120.0]
    });
    let fp = clamp_float_pos(ctx, raw_fp, [float_w, float_h]);
    app.ui.timeline.float_pos = Some(fp);

    let mut hide_sources = app.ui.timeline.hide_sources;
    let mut seq_opts = SeqImportUiOpts {
        use_step: app.ui.timeline.import_use_step,
        auto_hold_duplicates: app.ui.timeline.import_auto_hold_duplicates,
        half_scale: app.ui.timeline.import_half_scale,
        linked: app.ui.timeline.import_linked,
    };
    let mut pitch = app.ui.timeline.cell_pitch;
    let mut frame_input = app.ui.timeline.frame_input.clone();
    let mut step_input = app.ui.timeline.step_input.clone();
    let mut selection = app.ui.timeline.selection.clone();
    let mut selection_anchor = app.ui.timeline.selection_cell_anchor;
    let mut drag_base = app.ui.timeline.drag_base_selection.clone();
    let mut strip_drag = app.ui.timeline.strip_drag;
    let mut context_frame = app.ui.timeline.context_frame;
    let mut last_header_rect = app.ui.timeline.last_header_rect;
    let mut last_strip_rect = app.ui.timeline.last_strip_rect;
    let mut last_scrolled_frame = app.ui.timeline.last_scrolled_frame;
    let mut stack_scroll = app.ui.timeline.stack_scroll;
    stack_scroll.x = app.ui.timeline.timeline_scroll_x;
    let mut stack_col = StackColumnState {
        selected_layers: app.ui.timeline.stack_selected_layers.clone(),
        layer_anchor: app.ui.timeline.stack_layer_anchor,
        rename: app.ui.timeline.stack_rename.clone(),
        layer_drag: app.ui.timeline.stack_layer_drag,
    };
    let mut audio_clip_drag = app.ui.timeline.audio_clip_drag.clone();
    let mut selected_audio_vol_point = app.ui.timeline.selected_audio_vol_point;
    let mut audio_rename = app.ui.timeline.audio_rename.clone();
    let mut audio_wf_gain = app.ui.timeline.audio_waveform_gain;
    let mut audio_quick_duck_ramp = app.ui.timeline.audio_quick_duck_ramp_sec;
    let mut audio_track_rects = std::mem::take(&mut app.ui.timeline.audio_track_rects);
    let has_audio_cb = app.session.audio_clipboard.as_ref().is_some_and(|c| !c.entries.is_empty());
    let mut audio_ui = AudioUiState {
        source: AudioPanelSource::Timeline,
        clip_drag: &mut audio_clip_drag,
        selected_vol_point: &mut selected_audio_vol_point,
        rename: &mut audio_rename,
        waveform_gain: &mut audio_wf_gain,
        quick_duck_ramp_sec: &mut audio_quick_duck_ramp,
        track_rects: &mut audio_track_rects,
        new_track_drop_rect: None,
        has_clipboard: has_audio_cb,
    };
    let mut cam_key_anchor = app.ui.timeline.camera_key_anchor;
    let mut cam_key_drag = app.ui.timeline.camera_key_drag.clone();
    let mut cam_graph = app.ui.timeline.camera_graph.clone();
    let mut cam_rename_buf = app.ui.timeline.camera_rename_buf.clone();
    let mut cam_stretch_factor = app.ui.timeline.camera_stretch_factor;
    let has_cam_cb = app.session.camera_clipboard.as_ref().is_some_and(|c| !c.is_empty());
    let mut cam_ui = crate::panels::timeline_camera::CameraUiState {
        key_anchor: &mut cam_key_anchor,
        key_drag: &mut cam_key_drag,
        graph: &mut cam_graph,
        rename_buf: &mut cam_rename_buf,
        stretch_factor: &mut cam_stretch_factor,
        has_clipboard: has_cam_cb,
    };
    let expanded_motion_layers = app.ui.timeline.expanded_motion_layers.clone();
    let single_row_motion_collapsed = app.ui.timeline.single_row_motion_collapsed;
    let mut motion_key_selection = app.ui.timeline.motion_key_selection.clone();
    let mut motion_key_anchor = app.ui.timeline.motion_key_anchor;
    let mut motion_key_drag = app.ui.timeline.motion_key_drag.clone();
    let mut motion_ui = crate::panels::timeline_motion_row::MotionRowUiState {
        expanded_layers: &expanded_motion_layers,
        single_row_collapsed: single_row_motion_collapsed,
        selected_keys: &mut motion_key_selection,
        key_anchor: &mut motion_key_anchor,
        key_drag: &mut motion_key_drag,
    };
    let mut collected = TimelineFrameCollect::default();

    let frame = egui::Frame::NONE
        .fill(t.card)
        .stroke(Stroke::new(1.0, t.card_border))
        .corner_radius(egui::CornerRadius::same(t.radius_lg as u8))
        .shadow(egui::Shadow { offset: [0, 10], blur: 30, spread: 0, color: t.shadow })
        .inner_margin(egui::Margin::same(8));

    let win_resp = egui::Window::new(tl!("Timeline"))
        .id(egui::Id::unique("photo-panel-timeline"))
        .title_bar(false)
        .collapsible(false)
        .resizable(false)
        .movable(false)
        .constrain(true)
        .frame(frame)
        .current_pos(pos2(fp[0], fp[1]))
        .fixed_size([float_w, float_h])
        .show(ctx, |ui| {
            render_timeline_contents(
                app,
                ui,
                t,
                tl,
                have_doc,
                &mut hide_sources,
                &mut seq_opts,
                &mut pitch,
                &mut frame_input,
                &mut step_input,
                &mut selection,
                &mut selection_anchor,
                &mut drag_base,
                &mut strip_drag,
                &mut context_frame,
                &mut last_header_rect,
                &mut last_strip_rect,
                &mut last_scrolled_frame,
                &mut stack_scroll,
                &mut stack_col,
                &mut audio_ui,
                &mut cam_ui,
                &mut motion_ui,
                &mut collected,
            );
        });

    if let Some(ir) = win_resp {
        app.ui.timeline.last_rect = Some(ir.response.rect);
        app.ui.timeline.last_win_layer = Some(ir.response.layer_id);
    }
    if collected.titlebar_drag_delta != egui::Vec2::ZERO
        && let Some(cur_pos) = app.ui.timeline.float_pos
    {
        let moved = [cur_pos[0] + collected.titlebar_drag_delta.x, cur_pos[1] + collected.titlebar_drag_delta.y];
        app.ui.timeline.float_pos = Some(clamp_float_pos(ctx, moved, [float_w, float_h]));
    }
    app.ui.timeline.hide_sources = hide_sources;
    app.ui.timeline.import_use_step = seq_opts.use_step;
    app.ui.timeline.import_auto_hold_duplicates = seq_opts.auto_hold_duplicates;
    app.ui.timeline.import_half_scale = seq_opts.half_scale;
    app.ui.timeline.import_linked = seq_opts.linked;
    commit_timeline_zoom_scroll(app, tl, pitch, stack_scroll, &collected);
    app.ui.timeline.frame_input = frame_input;
    app.ui.timeline.step_input = step_input;
    app.ui.timeline.selection = selection;
    app.ui.timeline.selection_cell_anchor = selection_anchor;
    app.ui.timeline.drag_base_selection = drag_base;
    app.ui.timeline.strip_drag = strip_drag;
    app.ui.timeline.context_frame = context_frame;
    app.ui.timeline.last_header_rect = last_header_rect;
    app.ui.timeline.last_strip_rect = last_strip_rect;
    app.ui.timeline.last_scrolled_frame = last_scrolled_frame;
    app.ui.timeline.stack_selected_layers = stack_col.selected_layers;
    app.ui.timeline.stack_layer_anchor = stack_col.layer_anchor;
    app.ui.timeline.stack_rename = stack_col.rename;
    app.ui.timeline.stack_layer_drag = stack_col.layer_drag;
    app.ui.timeline.audio_clip_drag = audio_clip_drag;
    app.ui.timeline.selected_audio_vol_point = selected_audio_vol_point;
    app.ui.timeline.audio_rename = audio_rename;
    app.ui.timeline.audio_waveform_gain = audio_wf_gain.clamp(0.25, 4.0);
    app.ui.timeline.audio_quick_duck_ramp_sec = audio_quick_duck_ramp.clamp(0.02, 2.0);
    app.ui.timeline.audio_track_rects = audio_track_rects;
    app.ui.timeline.audio_track_rects_frame = ctx.cumulative_frame_nr();
    app.ui.timeline.camera_key_anchor = cam_key_anchor;
    app.ui.timeline.camera_key_drag = cam_key_drag;
    app.ui.timeline.camera_graph = cam_graph;
    app.ui.timeline.camera_rename_buf = cam_rename_buf;
    app.ui.timeline.camera_stretch_factor = cam_stretch_factor.clamp(0.1, 10.0);
    app.ui.timeline.motion_key_selection = motion_key_selection;
    app.ui.timeline.motion_key_anchor = motion_key_anchor;
    app.ui.timeline.motion_key_drag = motion_key_drag;

    apply_collected(app, ctx, tl, collected);
}

fn render_scene_settings_window(
    app: &mut PhotocraftApp,
    ctx: &egui::Context,
    t: &Tokens,
    tl: &Option<photocraft_doc::Timeline>,
) {
    if !app.ui.timeline.scene.open {
        return;
    }
    let mut scene_apply = false;
    let mut scene_cancel = false;
    let mut scene_frames = app.ui.timeline.scene.frames.clone();
    let mut scene_fps = app.ui.timeline.scene.fps.clone();
    let mut scene_retime = app.ui.timeline.scene.retime_drawings;
    let orig_frames = app.ui.timeline.scene.orig_frames.max(1);
    let orig_fps = app.ui.timeline.scene.orig_fps.max(1e-3);
    let mut last_auto_fps = app.ui.timeline.scene.last_auto_retime_fps.clone();
    let max_frames = photocraft_doc::video::MAX_FRAMES;
    crate::analysis_ui::panel_window(app, ctx, "timeline-scene", tl!("Scene Settings"), vec2(0.0, 300.0), 340.0, |ui| {
        ui.horizontal(|ui| {
            ui.label(RichText::new(tl!("Scene Settings")).strong().color(t.text));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if crate::icons::button(ui, "x", 20.0, false, tl!("Close")).clicked() {
                    scene_cancel = true;
                }
            });
        });
        ui.separator();
        let frames_label = ui.label(RichText::new(tl!("Frames")).color(t.text_dim));
        ui.horizontal(|ui| {
            ui.add(egui::TextEdit::singleline(&mut scene_frames).desired_width(70.0)).labelled_by(frames_label.id);
            for n in [12u32, 24, 48, 72] {
                let tip = format!("{n} frames");
                let resp = crate::widgets::secondary_button(ui, &n.to_string(), 34.0).on_hover_text(&tip);
                resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, &tip));
                if resp.clicked() {
                    scene_frames = n.to_string();
                }
            }
        });
        let fps_label = ui.label(RichText::new(tl!("Frame rate")).color(t.text_dim));
        ui.horizontal(|ui| {
            ui.add(egui::TextEdit::singleline(&mut scene_fps).desired_width(70.0)).labelled_by(fps_label.id);
            for n in [12u32, 24, 30] {
                let tip = format!("{n} fps");
                let resp = crate::widgets::secondary_button(ui, &n.to_string(), 34.0).on_hover_text(&tip);
                resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, &tip));
                if resp.clicked() {
                    scene_fps = n.to_string();
                }
            }
        });
        let retime_resp = ui.checkbox(&mut scene_retime, tl!("Retime Drawings to Match New FPS")).on_hover_text(tl!(
            "Audio clips stay fixed in real seconds and audio markers follow audio time. Enable only to resample drawings to the new FPS."
        ));
        if retime_resp.changed() && !scene_retime {
            last_auto_fps = None;
        }
        if scene_retime
            && let Some(new_f) = scene_fps.trim().parse::<f32>().ok().filter(|f| f.is_finite() && (1.0..=1000.0).contains(f))
            && last_auto_fps.as_deref() != Some(scene_fps.trim())
        {
            let suggested = ((orig_frames as f64) * (f64::from(new_f) / f64::from(orig_fps)))
                .round()
                .clamp(1.0, max_frames as f64) as usize;
            scene_frames = suggested.to_string();
            last_auto_fps = Some(scene_fps.trim().to_string());
        }
        let frames = scene_frames.trim().parse::<usize>().ok().filter(|n| (1..=max_frames).contains(n));
        let fps = scene_fps.trim().parse::<f32>().ok().filter(|f| f.is_finite() && (1.0..=1000.0).contains(f));
        let bad = (!scene_frames.trim().is_empty() && frames.is_none()) || (!scene_fps.trim().is_empty() && fps.is_none());
        if bad {
            ui.colored_label(t.warning, tl!("Frames must be 1..100000 and frame rate 1..1000."));
        }
        let valid = frames.is_some() && fps.is_some();
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            if ui.add_enabled_ui(valid, |ui| crate::widgets::primary_button(ui, tl!("OK"), 120.0)).inner.clicked() && valid {
                scene_apply = true;
            }
            if crate::widgets::secondary_button(ui, tl!("Cancel"), 120.0).clicked() {
                scene_cancel = true;
            }
        });
    });
    app.ui.timeline.scene.frames = scene_frames;
    app.ui.timeline.scene.fps = scene_fps;
    app.ui.timeline.scene.retime_drawings = scene_retime;
    app.ui.timeline.scene.last_auto_retime_fps = last_auto_fps;

    if scene_apply {
        if let (Some(n), Some(f)) = (
            app.ui.timeline.scene.frames.trim().parse::<usize>().ok().filter(|n| (1..=max_frames).contains(n)),
            app.ui.timeline.scene.fps.trim().parse::<f32>().ok().filter(|f| f.is_finite() && (1.0..=1000.0).contains(f)),
        ) {
            app.ui.timeline.scene.pending_frames = n;
            app.ui.timeline.scene.pending_fps = f;
            if tl.is_some() {
                let retime = app.ui.timeline.scene.retime_drawings;
                let _ = app.run("timeline.setScene", json!({ "frames": n, "fps": f, "retimeDrawings": retime }));
                sync_timeline_selection_from_app(app);
            }
            app.ui.timeline.scene.open = false;
        }
    } else if scene_cancel {
        app.ui.timeline.scene.open = false;
    }
}

fn render_delete_confirm_modal(app: &mut PhotocraftApp, ctx: &egui::Context, t: &Tokens, has_timeline: bool) {
    if !app.ui.timeline.delete_confirm_open {
        return;
    }
    if !has_timeline {
        app.ui.timeline.delete_confirm_open = false;
        return;
    }
    let mut confirm = false;
    let mut cancel = false;
    let modal = egui::Modal::new(egui::Id::unique("timeline-delete-confirm")).show(ctx, |ui| {
        ui.set_max_width(380.0);
        ui.label(RichText::new(tl!("Delete Timeline?")).font(crate::theme::semibold(15.0)));
        ui.add_space(4.0);
        crate::widgets::hairline(ui);
        ui.add_space(8.0);
        ui.label(tl!("Deleting the timeline will remove the animation sequence from this document."));
        ui.add_space(4.0);
        ui.label(RichText::new(tl!("Tip: Ctrl+Click deletes immediately")).small().color(t.text_dim));
        ui.add_space(12.0);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.spacing_mut().item_spacing.x = 8.0;
            let del_btn = egui::Button::new(RichText::new(tl!("Delete")).color(t.primary_text))
                .fill(t.danger)
                .corner_radius(egui::CornerRadius::from(t.radius_sm))
                .min_size(vec2(84.0, 28.0));
            if ui.add(del_btn).clicked() {
                confirm = true;
            }
            if crate::widgets::secondary_button(ui, tl!("Cancel"), 84.0).clicked() {
                cancel = true;
            }
        });
    });
    if modal.should_close() || ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape)) {
        cancel = true;
    }
    if confirm {
        app.ui.timeline.delete_confirm_open = false;
        if app.ui.timeline.playing {
            app.ui.timeline.playing = false;
            app.audio_player.stop();
        }
        if let Err(e) = app.run("timeline.delete", json!({})) {
            app.ui.status = e;
            app.ui.status_error = true;
        }
        sync_timeline_selection_from_app(app);
    } else if cancel {
        app.ui.timeline.delete_confirm_open = false;
    }
}

pub(crate) fn render_high_step_confirm_modal(app: &mut PhotocraftApp, ctx: &egui::Context, t: &Tokens) {
    let Some(pending) = app.ui.timeline.pending_high_step_confirm.clone() else {
        return;
    };
    if app.session.active().is_none() {
        app.ui.timeline.pending_high_step_confirm = None;
        return;
    }
    let mut confirm = false;
    let mut cancel = false;
    let modal = egui::Modal::new(egui::Id::unique("high-step-hold-confirm")).show(ctx, |ui| {
        ui.set_max_width(390.0);
        ui.label(RichText::new(tl!("High Step / Hold Value")).font(crate::theme::semibold(15.0)));
        ui.add_space(4.0);
        crate::widgets::hairline(ui);
        ui.add_space(8.0);
        ui.label(format!(
            "Set {} to {} frames (above {})?",
            pending.label, pending.value, HIGH_STEP_HOLD_WARN_THRESHOLD
        ));
        ui.add_space(4.0);
        ui.label(
            RichText::new(tl!("Values up to 500 are supported. This prompt is shown once per session."))
                .small()
                .color(t.text_dim),
        );
        ui.add_space(12.0);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.spacing_mut().item_spacing.x = 8.0;
            let ok_btn = egui::Button::new(RichText::new(tl!("Confirm")).color(t.primary_text))
                .fill(t.accent)
                .corner_radius(egui::CornerRadius::from(t.radius_sm))
                .min_size(vec2(84.0, 28.0));
            if ui.add(ok_btn).clicked() {
                confirm = true;
            }
            if crate::widgets::secondary_button(ui, tl!("Cancel"), 84.0).clicked() {
                cancel = true;
            }
        });
    });
    if modal.should_close() || ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape)) {
        cancel = true;
    }
    if confirm {
        app.ui.timeline.high_step_hold_confirmed = true;
        app.ui.timeline.pending_high_step_confirm = None;
        app.ui.timeline.anim_fx_live_preview = None;
        if let Err(e) = app.run(pending.command, pending.params) {
            app.ui.status = e;
            app.ui.status_error = true;
        }
        if let Some(step) = app.session.active().and_then(|st| st.doc.timeline.as_ref()).map(|tl| tl.step) {
            app.ui.timeline.step_input = step.to_string();
        }
        ctx.request_repaint();
    } else if cancel {
        app.ui.timeline.pending_high_step_confirm = None;
        app.ui.timeline.anim_fx_live_preview = None;
        if let Some(step) = app.session.active().and_then(|st| st.doc.timeline.as_ref()).map(|tl| tl.step) {
            app.ui.timeline.step_input = step.to_string();
        }
        ctx.request_repaint();
    }
}

fn sync_anim_fx_window_state(app: &mut PhotocraftApp) {
    if app.ui.timeline.pending_open_anim_fx {
        app.ui.timeline.pending_open_anim_fx = false;
        let _ = crate::panel_docking::command(app, "window.panel.animFx", &json!({ "show": true }));
    }
    if app.ui.timeline.pending_open_layer_motion {
        app.ui.timeline.pending_open_layer_motion = false;
        let _ = crate::panel_docking::command(app, "window.panel.layerMotion", &json!({ "show": true }));
    }
    if app.ui.timeline.anim_fx_live_preview.is_some()
        && app.ui.timeline.anim_fx_gizmo_drag.is_none()
        && !crate::panel_docking::is_visible(app, "window.panel.animFx")
    {
        app.ui.timeline.anim_fx_live_preview = None;
    }
    if app.ui.timeline.post_fx_live_preview.is_some()
        && !crate::panel_docking::is_visible(app, "window.panel.cameraSettings")
        && !crate::panel_docking::is_visible(app, "window.panel.cameraQuick")
    {
        app.ui.timeline.post_fx_live_preview = None;
    }
    if app.ui.timeline.particles_live_preview.is_some()
        && !crate::panel_docking::is_visible(app, "window.panel.multiplane")
    {
        app.ui.timeline.particles_live_preview = None;
    }
    if app.ui.timeline.camera_fx_live_preview.is_some()
        && !crate::panel_docking::is_visible(app, "window.panel.multiplane")
        && !crate::panel_docking::is_visible(app, "window.panel.cameraSettings")
        && !crate::panel_docking::is_visible(app, "window.panel.cameraQuick")
        && !crate::panel_docking::is_visible(app, "window.panel.cameraStudio")
    {
        app.ui.timeline.camera_fx_live_preview = None;
    }
    let stack_graph_visible = app.ui.timeline.open
        && app.ui.timeline.filter_tab == TimelineFilterTab::CameraGraph;
    if app.ui.timeline.layer_motion_live_preview.is_some()
        && !crate::panel_docking::is_visible(app, "window.panel.layerMotion")
        && !crate::panel_docking::is_visible(app, "window.panel.animFx")
        && !crate::panel_docking::is_visible(app, "window.panel.multiplane")
        && !crate::panel_docking::is_visible(app, "window.panel.cameraStudio")
        && !stack_graph_visible
        && !app.ui.timeline.layer_motion_ui.edit_on_canvas
        && app.ui.timeline.layer_motion_gizmo_drag.is_none()
        && app.ui.timeline.motion_path_drag.is_none()
    {
        app.ui.timeline.layer_motion_live_preview = None;
    }
    if app.ui.timeline.puppet_live_preview.is_some()
        && !crate::panel_docking::is_visible(app, "window.panel.layerMotion")
        && !app.ui.timeline.layer_motion_ui.puppet_edit_on_canvas
        && app.ui.timeline.puppet_pin_drag.is_none()
    {
        app.ui.timeline.puppet_live_preview = None;
    }
    if app.ui.timeline.playing && app.ui.timeline.layer_motion_ui.rest_pose {
        app.ui.timeline.layer_motion_ui.rest_pose = false;
    }
    if app.ui.timeline.anim_fx_ui.pin_brush_active
        && crate::canvas::anim_fx_overlay::anim_fx_pin_brush_ready(app).is_none()
    {
        app.ui.timeline.anim_fx_ui.pin_brush_active = false;
        app.ui.timeline.anim_fx_pin_stroke = None;
    }
}

/// Render the floating Timeline window (when not docked bottom), Scene Settings, Studio windows, and playback tick.
pub fn windows(app: &mut PhotocraftApp, ctx: &egui::Context) {
    app.ui.timeline.last_pixels_per_point = ctx.pixels_per_point().max(1.0);
    if let Some((layer_id, ch)) = app.ui.timeline.pending_focus_layer_graph.take() {
        focus_layer_channel_graph(app, ctx, layer_id, ch);
    }
    flush_pending_panel_cmds(app, ctx);
    sync_anim_fx_window_state(app);
    if app.ui.docking.is_some() {
        app.ui.timeline.open = crate::panel_docking::checked(app, "window.panel.timeline").unwrap_or(false);
    }
    clear_stale_studio_rects(app, ctx.cumulative_frame_nr());

    let presets_visible = crate::panel_docking::is_visible(app, "window.panel.cameraPresets");
    if !presets_visible || app.ui.timeline.playing {
        let _ = crate::panels::timeline_camera_presets::clear_preset_preview_and_repaint(&mut app.ui.timeline, ctx);
    } else {
        let _ = crate::panels::timeline_camera_presets::expire_unrendered_preset_preview_after_panels(app, ctx);
    }

    let any_studio_open = app.ui.timeline.open
        || crate::panel_docking::checked(app, "window.panel.audioStudio").unwrap_or(false)
        || crate::panel_docking::checked(app, "window.panel.cameraStudio").unwrap_or(false)
        || crate::panel_docking::checked(app, "window.panel.cameraSettings").unwrap_or(false)
        || crate::panel_docking::checked(app, "window.panel.cameraQuick").unwrap_or(false)
        || crate::panel_docking::checked(app, "window.panel.cameraPresets").unwrap_or(false)
        || crate::panel_docking::checked(app, "window.panel.multiplane").unwrap_or(false)
        || crate::panel_docking::checked(app, "window.panel.animFx").unwrap_or(false)
        || crate::panel_docking::checked(app, "window.panel.animTools").unwrap_or(false)
        || crate::panel_docking::checked(app, "window.panel.layerMotion").unwrap_or(false);

    if any_studio_open {
        sync_timeline_selection_from_app(app);
    }

    let t = Tokens::get(ctx);
    if app.ui.timeline.open {
        let tl = app.session.active().and_then(|d| d.doc.timeline.clone());
        let have_doc = app.session.active().is_some();
        render_floating_timeline_window(app, ctx, &t, &tl, have_doc);
        render_scene_settings_window(app, ctx, &t, &tl);
        render_delete_confirm_modal(app, ctx, &t, tl.is_some());
        light_table_window(app, ctx);
        cel_kind_popup_window(app, ctx);
        capture_popup_window(app, ctx);
    }
    render_high_step_confirm_modal(app, ctx, &t);

    camera_studio_window(app, ctx);
    camera_settings_window(app, ctx);
    audio_studio_window(app, ctx);
    crate::panels::shot_sequencer::window(app, ctx);
    update_timeline_focus_on_press(app, ctx, any_studio_open);

    if any_studio_open
        || app.ui.timeline.pending_audio_drop.is_some()
        || app.ui.timeline.marker_editor.is_some()
        || app.ui.timeline.live_loop_editor.is_some()
        || app.ui.timeline.anim_fx_ui.pin_brush_active
        || app.ui.timeline.anim_fx_pin_stroke.is_some()
        || app.ui.timeline.anim_fx_gizmo_drag.is_some()
        || app.ui.timeline.layer_motion_ui.rest_pose
        || app.ui.timeline.layer_motion_ui.edit_on_canvas
        || app.ui.timeline.layer_motion_gizmo_drag.is_some()
        || app.ui.timeline.motion_path_drag.is_some()
        || app.ui.timeline.layer_motion_live_preview.is_some()
        || app.ui.timeline.layer_motion_ui.puppet_edit_on_canvas
        || app.ui.timeline.puppet_pin_drag.is_some()
        || app.ui.timeline.puppet_live_preview.is_some()
        || app.ui.timeline.post_fx_live_preview.is_some()
        || app.ui.timeline.particles_live_preview.is_some()
        || app.ui.timeline.camera_fx_live_preview.is_some()
    {
        pending_audio_drop_window(app, ctx);
        let mut marker_out = crate::panels::timeline_audio::AudioMenuResult::default();
        crate::panels::timeline_audio::marker_editor_window(ctx, &t, &mut app.ui.timeline.marker_editor, &mut marker_out);
        if marker_out.stop {
            app.ui.timeline.playing = false;
            app.ui.timeline.linked_wait_since = None;
            app.audio_player.stop();
        }
        for (cmd, p) in marker_out.actions {
            let _ = app.run(cmd, p);
        }
        show_live_loop_modal(app, ctx, &t);
        crate::panels::timeline_stack::cross_section_popover(app, ctx);
        let _ = handle_timeline_escape(app, ctx);
    }

    // Stop audio immediately whenever playback transitions from playing -> stopped (including shortcuts),
    // and resync linked layers after direct reduced-resolution playback so the stopped frame renders immediately.
    let stopped_now = app.ui.timeline.was_playing && !app.ui.timeline.playing;
    if stopped_now {
        app.ui.timeline.linked_wait_since = None;
        app.audio_player.stop();
    }
    app.ui.timeline.was_playing = app.ui.timeline.playing;

    let div = photocraft_engine::linked_seq_cache::preview_divisor();
    let direct_reduced_ok = app.gpu.as_ref().is_some_and(|gpu| {
        crate::gpu_canvas::gpu_view_ok(app.ui.view.flip_horizontal, 0.0, app.ui.view.display_aspect())
            && app.session.active().is_some_and(|st| {
                let (disp, _) = crate::canvas::canvas_display(app, &st.doc, None);
                if !disp.as_deref().is_none_or(|d| d.is_identity()) {
                    return false;
                }
                if div > 1 {
                    let (pw, ph) = crate::canvas::playback_cache::linked_playback_target_size(
                        &st.doc,
                        st.doc.size.width,
                        st.doc.size.height,
                        true,
                    );
                    u64::from(pw).saturating_mul(u64::from(ph)) <= 9_000_000
                        && gpu.format_for(st.doc.depth, [pw, ph]) == eframe::wgpu::TextureFormat::Rgba8Unorm
                } else {
                    true
                }
            })
    });
    let was_allowed = photocraft_engine::linked_seq_cache::is_direct_reduced_allowed();
    photocraft_engine::linked_seq_cache::set_direct_reduced_allowed(direct_reduced_ok);
    photocraft_engine::linked_seq_cache::set_playback_active(app.ui.timeline.playing);
    if let Some(gpu) = app.gpu.as_ref() {
        gpu.set_defer_mips(app.ui.timeline.playing || crate::canvas::camera_overlay::is_camera_scrubbing(app));
    }
    if (stopped_now || (app.ui.timeline.playing && was_allowed && !direct_reduced_ok))
        && photocraft_engine::linked_seq_cache::preview_divisor() > 1
    {
        photocraft_engine::video_cmds::resync_linked_after_quality_change(&mut app.session);
        ctx.request_repaint();
    }
    if app.ui.timeline.playing {
        tick_playback(app, ctx);
    } else {
        app.ui.timeline.linked_wait_since = None;
        photocraft_engine::linked_seq_cache::set_suppress_async_decode(false);
    }
    poll_linked_sequence_updates(app, ctx);
    if any_studio_open {
        maybe_prefetch_upcoming_frames(app);
        crate::panels::timeline_anim_tools::tick_hold_to_flip(app, ctx);
        crate::panels::timeline_anim_3b::paint_pose_bank_drag_ghost(ctx);
    }
    crate::panels::timeline_playblast::show_dialogs(app, ctx);
    paint_drop_overlay(app, ctx);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DropOverlayPanel {
    Timeline,
    AudioStudio,
}

#[derive(Debug, PartialEq)]
struct DropOverlayPlan {
    panel: DropOverlayPanel,
    highlight_rect: Rect,
    insertion_line: Option<(f32, f32, f32)>,
    track_rect: Option<Rect>,
    badge: String,
    rejected: bool,
}

fn format_drop_overlay_badge(
    panel: DropOverlayPanel,
    kind: crate::file_open::HoveredDropKind,
    target_frame_1based: usize,
    linked_hint: bool,
) -> Option<(String, bool)> {
    use crate::file_open::HoveredDropKind;
    match panel {
        DropOverlayPanel::AudioStudio => match kind {
            HoveredDropKind::Audio(1) | HoveredDropKind::Generic(1) => {
                Some((format!("Drop 1 audio file at Frame {target_frame_1based}"), false))
            }
            HoveredDropKind::Audio(n) | HoveredDropKind::Generic(n) => {
                Some((format!("Drop {n} audio files at Frame {target_frame_1based}"), false))
            }
            _ => Some((tl!("Audio Studio accepts audio files only.").to_string(), true)),
        },
        DropOverlayPanel::Timeline => match kind {
            HoveredDropKind::Images(1) => Some((format!("Drop 1 image at Frame {target_frame_1based}"), false)),
            HoveredDropKind::Images(n) if n > 64 && linked_hint => {
                Some((format!("Drop {n} images at Frame {target_frame_1based} (Linked)"), false))
            }
            HoveredDropKind::Images(n) => Some((format!("Drop {n} images at Frame {target_frame_1based}"), false)),
            HoveredDropKind::Folder(_) => Some((format!("Drop folder sequence at Frame {target_frame_1based} (Linked)"), false)),
            HoveredDropKind::Audio(1) => Some((format!("Drop 1 audio file at Frame {target_frame_1based}"), false)),
            HoveredDropKind::Audio(n) => Some((format!("Drop {n} audio files at Frame {target_frame_1based}"), false)),
            HoveredDropKind::Mixed(n) | HoveredDropKind::Generic(n) => {
                Some((format!("Drop {n} items at Frame {target_frame_1based}"), false))
            }
            HoveredDropKind::Unsupported => None,
        },
    }
}

fn resolve_drop_overlay_panel(
    tl_ui: &TimelineUi,
    ctx: Option<&egui::Context>,
    pos: egui::Pos2,
    cur_frame: u64,
    kind: crate::file_open::HoveredDropKind,
) -> Option<(DropOverlayPanel, Rect)> {
    use crate::file_open::HoveredDropKind;
    let audio_layer = tl_ui.last_audio_studio_layer;
    let audio_docked = audio_layer.is_none_or(|l| l.order == egui::Order::Background);
    if let Some(audio_rect) = tl_ui.fresh_audio_studio_rect(cur_frame)
        && audio_rect.contains(pos)
        && crate::file_open::is_panel_drop_uncovered(ctx, pos, audio_layer, audio_docked)
    {
        return Some((DropOverlayPanel::AudioStudio, audio_rect));
    }
    if kind == HoveredDropKind::Unsupported {
        return None;
    }
    let tl_docked = tl_ui.last_win_layer.is_none_or(|l| l.order == egui::Order::Background);
    if tl_ui.open
        && let Some(tl_rect) = tl_ui.last_rect
        && tl_rect.contains(pos)
        && crate::file_open::is_panel_drop_uncovered(ctx, pos, tl_ui.last_win_layer, tl_docked)
    {
        return Some((DropOverlayPanel::Timeline, tl_rect));
    }
    None
}

fn overlay_insertion_line(
    tl_ui: &TimelineUi,
    doc: &Document,
    panel: DropOverlayPanel,
    target_frame: usize,
) -> Option<(f32, f32, f32)> {
    match panel {
        DropOverlayPanel::AudioStudio => {
            let lane_r = tl_ui.audio_studio_lane_rect?;
            let x0 = tl_ui.audio_studio_content_x0?;
            let p = crate::panels::timeline_ruler::clamp_pitch_range(
                tl_ui.audio_studio_pitch,
                crate::panels::timeline_ruler::MIN_TIMELINE_PITCH,
                crate::panels::timeline_ruler::MAX_TIMELINE_PITCH,
                24.0,
            );
            let x = (x0 + target_frame as f32 * p).clamp(lane_r.left(), lane_r.right());
            Some((x, lane_r.top(), lane_r.bottom()))
        }
        DropOverlayPanel::Timeline => {
            doc.timeline.as_ref()?;
            let strip_r = tl_ui.last_strip_rect?;
            let x0 = tl_ui.last_strip_content_x0?;
            let p = clamp_pitch(tl_ui.cell_pitch);
            let x = (x0 + target_frame as f32 * p).clamp(strip_r.left(), strip_r.right());
            Some((x, strip_r.top(), strip_r.bottom()))
        }
    }
}

fn overlay_audio_track_rect(
    tl_ui: &TimelineUi,
    panel: DropOverlayPanel,
    kind: crate::file_open::HoveredDropKind,
    pos: egui::Pos2,
) -> Option<Rect> {
    use crate::file_open::HoveredDropKind;
    if !matches!(kind, HoveredDropKind::Audio(_) | HoveredDropKind::Mixed(_) | HoveredDropKind::Generic(_)) {
        return None;
    }
    let tid = tl_ui.audio_track_at(pos)?;
    let rects = match panel {
        DropOverlayPanel::AudioStudio => &tl_ui.audio_studio_track_rects,
        DropOverlayPanel::Timeline => &tl_ui.audio_track_rects,
    };
    rects.iter().find(|(id, _)| *id == tid).map(|(_, r)| *r)
}

#[cfg(test)]
fn compute_drop_overlay_plan(
    tl_ui: &TimelineUi,
    doc: &Document,
    pos: egui::Pos2,
    cur_frame: u64,
    kind: crate::file_open::HoveredDropKind,
) -> Option<DropOverlayPlan> {
    compute_drop_overlay_plan_with_ctx(tl_ui, None, doc, pos, cur_frame, kind)
}

fn compute_drop_overlay_plan_with_ctx(
    tl_ui: &TimelineUi,
    ctx: Option<&egui::Context>,
    doc: &Document,
    pos: egui::Pos2,
    cur_frame: u64,
    kind: crate::file_open::HoveredDropKind,
) -> Option<DropOverlayPlan> {
    let (panel, panel_rect) = resolve_drop_overlay_panel(tl_ui, ctx, pos, cur_frame, kind)?;
    let raw_highlight = match panel {
        DropOverlayPanel::Timeline => tl_ui.last_strip_rect,
        DropOverlayPanel::AudioStudio => tl_ui.audio_studio_lane_rect,
    };
    let highlight_rect = raw_highlight
        .map(|r| r.intersect(panel_rect))
        .filter(|r| r.is_positive())
        .unwrap_or(panel_rect);
    let target_frame = tl_ui.drop_target_frame(doc, Some(pos));
    let (badge, rejected) = format_drop_overlay_badge(panel, kind, target_frame.saturating_add(1), tl_ui.import_linked)?;
    let insertion_line = (!rejected).then(|| overlay_insertion_line(tl_ui, doc, panel, target_frame)).flatten();
    let track_rect = (!rejected).then(|| overlay_audio_track_rect(tl_ui, panel, kind, pos)).flatten();
    Some(DropOverlayPlan { panel, highlight_rect, insertion_line, track_rect, badge, rejected })
}

fn paint_drop_overlay(app: &mut PhotocraftApp, ctx: &egui::Context) {
    if crate::file_open::drop_blocked_by_modal(app) {
        app.ui.timeline.hover_drop_cache = None;
        return;
    }
    let hover_total = app.ui.timeline.hover_files_count;
    let (has_hover, kind) = ctx.input(|i| {
        let has = !i.raw.hovered_files.is_empty();
        let kind = crate::file_open::classify_hovered_drop_cached_with_count(
            &mut app.ui.timeline.hover_drop_cache,
            &i.raw.hovered_files,
            hover_total,
        );
        (has, kind)
    });
    if !has_hover {
        return;
    }
    let Some(pos) = app.cursor_pos(ctx) else {
        return;
    };
    let cur_frame = ctx.cumulative_frame_nr();
    let Some(plan) = app
        .session
        .active()
        .and_then(|st| compute_drop_overlay_plan_with_ctx(&app.ui.timeline, Some(ctx), &st.doc, pos, cur_frame, kind))
    else {
        return;
    };

    let t = Tokens::get(ctx);
    let painter = ctx.layer_painter(egui::LayerId::new(egui::Order::Tooltip, egui::Id::unique("timeline-drop-overlay")));
    let r = plan.highlight_rect;
    let stroke_col = if plan.rejected { t.danger } else { t.accent };
    let fill_col = if plan.rejected { t.danger.gamma_multiply(0.14) } else { t.accent_soft.gamma_multiply(0.14) };
    painter.rect_filled(r, egui::CornerRadius::from(4.0), fill_col);
    painter.rect_stroke(r, egui::CornerRadius::from(4.0), Stroke::new(1.5, stroke_col), StrokeKind::Inside);
    if let Some(track_r) = plan.track_rect {
        painter.rect_stroke(track_r, egui::CornerRadius::from(2.0), Stroke::new(2.0, stroke_col), StrokeKind::Inside);
    }
    if let Some((x, top, bottom)) = plan.insertion_line {
        painter.line_segment([pos2(x, top), pos2(x, bottom)], Stroke::new(2.0, stroke_col));
    }
    let text_col = if plan.rejected { t.danger } else { t.text };
    let galley = painter.layout_no_wrap(plan.badge, egui::FontId::proportional(12.0), text_col);
    let pill_size = galley.size() + vec2(16.0, 8.0);
    let anchor_x = plan.insertion_line.map_or(pos.x, |(x, _, _)| x) - pill_size.x * 0.5;
    let min_x = r.left() + 6.0;
    let max_x = (r.right() - pill_size.x - 6.0).max(min_x);
    let min_y = r.top() + 6.0;
    let max_y = (r.bottom() - pill_size.y - 6.0).max(min_y);
    let pill_min = pos2(anchor_x.clamp(min_x, max_x), min_y.min(max_y));
    let pill = Rect::from_min_size(pill_min, pill_size);
    painter.rect_filled(pill, egui::CornerRadius::from(6.0), t.card);
    painter.rect_stroke(pill, egui::CornerRadius::from(6.0), Stroke::new(1.5, stroke_col), StrokeKind::Inside);
    painter.galley(pill.min + vec2(8.0, 4.0), galley, text_col);
}

pub(crate) fn poll_linked_sequence_updates_for_canvas(app: &mut PhotocraftApp, ctx: &egui::Context) {
    if app
        .session
        .active()
        .is_some_and(|st| photocraft_engine::video_cmds::doc_has_linked_video(&st.doc))
    {
        poll_linked_sequence_updates(app, ctx);
    }
}

fn poll_linked_sequence_updates(app: &mut PhotocraftApp, ctx: &egui::Context) {
    if !app.ui.timeline.linked_notifier_registered {
        app.ui.timeline.linked_notifier_registered = true;
        let repaint_ctx = ctx.clone();
        photocraft_engine::linked_seq_cache::set_repaint_notifier(std::sync::Arc::new(move || {
            repaint_ctx.request_repaint();
        }));
    }
    if photocraft_engine::linked_seq_cache::poll_completed() {
        let refreshed = photocraft_engine::video_cmds::refresh_ready_linked_frames(&mut app.session);
        if refreshed || app.ui.timeline.onion.enabled {
            ctx.request_repaint();
        }
    }
    let waiting_current = app
        .session
        .active()
        .is_some_and(|st| photocraft_engine::video_cmds::has_uncached_current_linked_frame(&st.doc));
    if waiting_current && photocraft_engine::linked_seq_cache::is_busy() {
        ctx.request_repaint_after(std::time::Duration::from_millis(16));
    }
}

#[cfg(target_arch = "wasm32")]
fn maybe_prefetch_upcoming_frames(_app: &mut PhotocraftApp) {}

#[cfg(not(target_arch = "wasm32"))]
struct LinkedPrefetchCtx<'a> {
    app: &'a PhotocraftApp,
    doc: &'a Document,
    tl: &'a photocraft_doc::Timeline,
    active_layer: Option<LayerId>,
    target_fmt: photocraft_color::PixelFormat,
    div: u8,
    playing: bool,
}

#[cfg(not(target_arch = "wasm32"))]
fn onion_prefetch_signature(app: &PhotocraftApp, active_layer: Option<LayerId>, playing: bool) -> u64 {
    use std::hash::{Hash, Hasher};

    let onion = &app.ui.timeline.onion;
    if playing || !onion.enabled {
        return 0;
    }
    let mut h = std::collections::hash_map::DefaultHasher::new();
    onion.before_on.hash(&mut h);
    onion.after_on.hash(&mut h);
    onion.mode.hash(&mut h);
    onion.active_layer_only.hash(&mut h);
    onion.muted_layers.hash(&mut h);
    onion.pinned_frames.hash(&mut h);
    active_layer.map(|id| id.0).hash(&mut h);
    h.finish() | 1
}

#[cfg(not(target_arch = "wasm32"))]
fn append_onion_linked_indices(
    ctx: &LinkedPrefetchCtx<'_>,
    layer_id: LayerId,
    v: &photocraft_doc::VideoData,
    seen: &mut BTreeSet<u32>,
    lookahead: &mut Vec<u32>,
) {
    const MAX_ONION_INDICES: usize = 23;
    let onion = &ctx.app.ui.timeline.onion;
    if ctx.playing
        || !onion.enabled
        || onion.muted_layers.contains(&layer_id.0)
        || (onion.active_layer_only && ctx.active_layer != Some(layer_id))
    {
        return;
    }
    let cur = ctx.tl.current.min(v.len().saturating_sub(1));
    let mut added = 0usize;
    for (forward, flags) in [(false, &onion.before_on), (true, &onion.after_on)] {
        for (slot, _, cid) in crate::canvas::onion_skin::resolve_steps_with_frames(v, cur, onion.mode, forward, 10) {
            if added >= MAX_ONION_INDICES {
                return;
            }
            if !flags.get(slot).copied().unwrap_or(false) {
                continue;
            }
            if let Some(idx) = v.cel(cid).and_then(|c| c.linked_index)
                && seen.insert(idx)
            {
                lookahead.push(idx);
                added += 1;
            }
        }
    }
    for pin in &onion.pinned_frames {
        if added >= MAX_ONION_INDICES {
            return;
        }
        if !pin.enabled || pin.frame >= v.len() {
            continue;
        }
        if let Some(idx) = v.cel_at(pin.frame).and_then(|cid| v.cel(cid)).and_then(|c| c.linked_index)
            && seen.insert(idx)
        {
            lookahead.push(idx);
            added += 1;
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn collect_linked_lookahead_indices(
    ctx: &LinkedPrefetchCtx<'_>,
    layer_id: LayerId,
    v: &photocraft_doc::VideoData,
    seen: &mut BTreeSet<u32>,
) -> Vec<u32> {
    let start = ctx.tl.work_start.min(ctx.tl.duration.saturating_sub(1));
    let end = ctx.tl.work_end.clamp(start + 1, ctx.tl.duration);
    let work_len = (end - start).max(1);
    let mut lookahead = Vec::with_capacity(if ctx.playing { 24 } else { 8 });
    if ctx.playing {
        for step in 1..=24usize {
            let target_f = start + ((ctx.tl.current.saturating_sub(start) + step) % work_len);
            if target_f >= v.len() || crate::canvas::playback_cache::is_frame_in_playback_cache(ctx.app, ctx.doc, target_f) {
                continue;
            }
            if let Some(idx) = v.cel_at(target_f).and_then(|cid| v.cel(cid)).and_then(|c| c.linked_index)
                && seen.insert(idx)
            {
                lookahead.push(idx);
            }
        }
    } else {
        for &off in &[1isize, -1, 2, -2, 3, 4, 5, 6] {
            let next = ctx.tl.current as isize + off;
            let Some(target_f) = usize::try_from(next).ok().filter(|&u| u < v.len()) else {
                continue;
            };
            if let Some(idx) = v.cel_at(target_f).and_then(|cid| v.cel(cid)).and_then(|c| c.linked_index)
                && seen.insert(idx)
            {
                lookahead.push(idx);
            }
        }
        append_onion_linked_indices(ctx, layer_id, v, seen, &mut lookahead);
    }
    lookahead
}

#[cfg(not(target_arch = "wasm32"))]
fn collect_linked_prefetch_target(
    ctx: &LinkedPrefetchCtx<'_>,
    layer: &photocraft_doc::Layer,
) -> Option<photocraft_engine::linked_seq_cache::LinkedPrefetchTarget> {
    let v = layer.video.as_ref()?;
    let seq = v.linked.as_ref()?;
    if !layer.visible || v.is_empty() {
        return None;
    }
    let cur = ctx.tl.current.min(v.len().saturating_sub(1));
    let raw_primary = v.cel_at(cur).and_then(|cid| v.cel(cid)).and_then(|c| c.linked_index);
    let mut seen = BTreeSet::new();
    if let Some(p) = raw_primary {
        seen.insert(p);
    }
    let primary_index = if ctx.playing && crate::canvas::playback_cache::is_frame_in_playback_cache(ctx.app, ctx.doc, ctx.tl.current) {
        None
    } else {
        raw_primary
    };
    let lookahead_indices = collect_linked_lookahead_indices(ctx, layer.id, v, &mut seen);
    if primary_index.is_none() && lookahead_indices.is_empty() {
        return None;
    }
    Some(photocraft_engine::linked_seq_cache::LinkedPrefetchTarget {
        seq: std::sync::Arc::clone(seq),
        primary_index,
        lookahead_indices,
        doc_size: ctx.doc.size,
        target_fmt: ctx.target_fmt,
        preview_divisor: ctx.div,
        doc_is_srgb: photocraft_engine::linked_seq_cache::doc_is_srgb(ctx.doc),
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn maybe_prefetch_linked_frames(app: &mut PhotocraftApp) {
    let playing = app.ui.timeline.playing;
    let div = photocraft_engine::linked_seq_cache::preview_divisor();
    let key = {
        let Some(st) = app.session.active() else { return };
        if !photocraft_engine::video_cmds::doc_has_linked_video(&st.doc) {
            return;
        }
        let Some(tl) = &st.doc.timeline else { return };
        let onion_sig = onion_prefetch_signature(app, st.active_layer, playing);
        (st.doc.id, tl.current, playing, div, onion_sig)
    };
    if app.ui.timeline.last_linked_prefetch_key == Some(key) {
        return;
    }
    app.ui.timeline.last_linked_prefetch_key = Some(key);

    let Some(st) = app.session.active() else { return };
    let Some(tl) = &st.doc.timeline else { return };
    let f = st.doc.pixel_format();
    let ctx = LinkedPrefetchCtx {
        app,
        doc: &st.doc,
        tl,
        active_layer: st.active_layer,
        target_fmt: photocraft_color::PixelFormat::new(f.mode, f.sample, true),
        div,
        playing,
    };
    let targets: Vec<_> = st
        .doc
        .walk()
        .into_iter()
        .filter_map(|(_, _, layer)| collect_linked_prefetch_target(&ctx, layer))
        .collect();
    if !targets.is_empty() {
        photocraft_engine::linked_seq_cache::request_lookahead_batch(targets, playing);
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn maybe_prefetch_upcoming_frames(app: &mut PhotocraftApp) {
    use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError};

    maybe_prefetch_linked_frames(app);
    if !photocraft_raster::spill::enabled() {
        return;
    }
    let Some(st) = app.session.active() else { return };
    let Some(tl) = &st.doc.timeline else { return };
    let key = (st.doc.id, tl.current);
    if app.ui.timeline.last_prefetch_key == Some(key) {
        return;
    }
    app.ui.timeline.last_prefetch_key = Some(key);

    const LOOKAHEAD: usize = 6;
    const MAX_PREFETCH_TILES: usize = 256;
    let start = tl.work_start.min(tl.duration.saturating_sub(1));
    let end = tl.work_end.clamp(start + 1, tl.duration);
    let work_len = (end - start).max(1);
    let mut tiles: Vec<Arc<photocraft_raster::Tile>> = Vec::new();
    let mut seen_ptrs: std::collections::HashSet<usize> = std::collections::HashSet::new();

    for (_, _, layer) in st.doc.walk() {
        let Some(v) = &layer.video else { continue };
        if !layer.visible || v.is_empty() {
            continue;
        }
        let mut seen_cels = std::collections::HashSet::new();
        for offset in 1..=LOOKAHEAD {
            let f = if app.ui.timeline.playing {
                start + ((tl.current.saturating_sub(start) + offset) % work_len)
            } else {
                let next = tl.current.saturating_add(offset);
                if next >= v.len() {
                    break;
                }
                next
            };
            let Some(cid) = v.cel_at(f).filter(|c| !c.is_empty()) else { continue };
            if !seen_cels.insert(cid) {
                continue;
            }
            let Some(cel) = v.cel(cid) else { continue };
            for (_, tile) in cel.surface.tiles() {
                if seen_ptrs.insert(Arc::as_ptr(tile) as usize) {
                    tiles.push(Arc::clone(tile));
                    if tiles.len() >= MAX_PREFETCH_TILES {
                        break;
                    }
                }
            }
            if tiles.len() >= MAX_PREFETCH_TILES {
                break;
            }
        }
        if tiles.len() >= MAX_PREFETCH_TILES {
            break;
        }
    }
    if tiles.is_empty() {
        return;
    }

    type QueueSlot = Arc<(Mutex<Option<Vec<Arc<photocraft_raster::Tile>>>>, Condvar)>;
    static WORKER: OnceLock<QueueSlot> = OnceLock::new();
    let slot = WORKER.get_or_init(|| {
        let q: QueueSlot = Arc::new((Mutex::new(None), Condvar::new()));
        let bg = Arc::clone(&q);
        let _ = std::thread::Builder::new().name("pc-seq-prefetch".into()).spawn(move || {
            loop {
                let batch = {
                    let mut guard = bg.0.lock().unwrap_or_else(PoisonError::into_inner);
                    while guard.is_none() {
                        guard = bg.1.wait(guard).unwrap_or_else(PoisonError::into_inner);
                    }
                    guard.take()
                };
                if let Some(tiles) = batch {
                    for tile in tiles {
                        let _ = tile.bytes();
                    }
                }
            }
        });
        q
    });
    let mut guard = slot.0.lock().unwrap_or_else(PoisonError::into_inner);
    *guard = Some(tiles);
    slot.1.notify_one();
}

fn set_frame_during_playback(app: &mut PhotocraftApp, next_frame: usize) {
    let cached = app
        .session
        .active()
        .is_some_and(|st| crate::canvas::playback_cache::is_frame_in_playback_cache(app, &st.doc, next_frame));
    if cached {
        photocraft_engine::linked_seq_cache::set_suppress_async_decode(true);
    }
    let _ = app.run("timeline.setFrame", json!({ "frame": next_frame as u64 }));
    if cached {
        photocraft_engine::linked_seq_cache::set_suppress_async_decode(false);
    }
}

fn tick_audio_master_playback(app: &mut PhotocraftApp, t: &photocraft_doc::Timeline, now: f64) -> bool {
    use crate::panels::timeline_audio::PlaybackClockSample;

    let fps = f64::from(t.fps.max(1.0));
    let speed = app.ui.timeline.playback_speed.clamp(0.25, 2.0);
    let start = t.work_start.min(t.duration.saturating_sub(1));
    let end = t.work_end.clamp(start + 1, t.duration);
    let work_len = (end - start).max(1);

    match app.audio_player.sample_clock() {
        PlaybackClockSample::Pending => true,
        PlaybackClockSample::Running { timeline_sec, wrapped_end } => {
            if wrapped_end {
                app.ui.timeline.play_anchor_time = now;
                app.ui.timeline.play_anchor_frame = start;
                app.ui.timeline.play_last_steps = 0;
                if let Some(audio) = app.session.active().and_then(|d| d.doc.audio.clone()).filter(|a| !a.is_empty()) {
                    app.audio_player.play_loop(&audio, t, start, end, speed);
                }
                if start != t.current {
                    set_frame_during_playback(app, start);
                }
            } else {
                let abs_frame = (timeline_sec * fps + 1e-6).floor().max(0.0) as usize;
                let next = start + (abs_frame.saturating_sub(start) % work_len);
                app.ui.timeline.last_time = now;
                if next != t.current {
                    set_frame_during_playback(app, next);
                }
            }
            true
        }
        PlaybackClockSample::Stopped => false,
    }
}

fn should_wait_for_linked_frame(app: &mut PhotocraftApp, frame: usize, now: f64) -> bool {
    let waiting = photocraft_engine::linked_seq_cache::is_busy()
        && app.session.active().is_some_and(|st| {
            photocraft_engine::video_cmds::doc_has_linked_video(&st.doc)
                && !crate::canvas::playback_cache::is_frame_in_playback_cache(app, &st.doc, frame)
                && !photocraft_engine::video_cmds::all_visible_linked_layers_synced(&st.doc, frame)
        });
    if waiting {
        let start = *app.ui.timeline.linked_wait_since.get_or_insert(now);
        if (now - start) < 0.35 {
            app.ui.timeline.play_anchor_time = now;
            app.ui.timeline.play_anchor_frame = frame;
            app.ui.timeline.play_last_steps = 0;
            return true;
        }
    }
    app.ui.timeline.linked_wait_since = None;
    false
}

fn tick_playback(app: &mut PhotocraftApp, ctx: &egui::Context) {
    let Some((t, has_audio)) = app
        .session
        .active()
        .and_then(|d| d.doc.timeline.clone().map(|t| (t, d.doc.audio.as_ref().is_some_and(|a| !a.is_empty()))))
    else {
        app.ui.timeline.playing = false;
        app.ui.timeline.linked_wait_since = None;
        photocraft_engine::linked_seq_cache::set_suppress_async_decode(false);
        app.audio_player.stop();
        return;
    };
    let now = ctx.input(|i| i.time);
    if has_audio && tick_audio_master_playback(app, &t, now) {
        ctx.request_repaint();
        return;
    }

    let speed = f64::from(app.ui.timeline.playback_speed.clamp(0.25, 2.0));
    let fps = f64::from(t.fps.max(1.0)) * speed;
    let elapsed = (now - app.ui.timeline.play_anchor_time).max(0.0);
    let steps = (elapsed * fps + 1e-6).floor() as usize;
    if steps > app.ui.timeline.play_last_steps {
        if should_wait_for_linked_frame(app, t.current, now) {
            ctx.request_repaint();
            return;
        }
        app.ui.timeline.play_last_steps = steps;
        app.ui.timeline.last_time = now;
        let start = t.work_start.min(t.duration.saturating_sub(1));
        let end = t.work_end.clamp(start + 1, t.duration);
        let work_len = (end - start).max(1);
        let base_rel = app.ui.timeline.play_anchor_frame.clamp(start, end - 1) - start;
        let total_rel = base_rel.saturating_add(steps);
        let wrapped = total_rel >= work_len;
        let next = start + (total_rel % work_len);
        if wrapped {
            app.ui.timeline.play_anchor_time = now;
            app.ui.timeline.play_anchor_frame = next;
            app.ui.timeline.play_last_steps = 0;
            if has_audio && let Some(audio) = app.session.active().and_then(|d| d.doc.audio.clone()).filter(|a| !a.is_empty()) {
                app.audio_player.play_loop(&audio, &t, start, end, speed as f32);
            }
        }
        if next != t.current {
            set_frame_during_playback(app, next);
        }
    }
    ctx.request_repaint();
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui_kittest::{
        Harness,
        kittest::{NodeT, Queryable},
    };

    fn harness(mut app: PhotocraftApp) -> Harness<'static, PhotocraftApp> {
        app.ui.timeline.open = true;
        app.last_canvas_rect = egui::Rect::from_min_size(egui::Pos2::ZERO, vec2(1000.0, 700.0));
        let mut h = Harness::builder().with_size(vec2(1000.0, 700.0)).with_step_dt(0.001).build_ui_state(
            |ui, app| {
                if !ui.ctx().fonts(|f| f.families().contains(&egui::FontFamily::Name("medium".into()))) {
                    return;
                }
                if app.ui.docking.is_some() {
                    crate::panels::dock_area(app, ui);
                } else {
                    docked_panel(app, ui);
                }
                windows(app, ui.ctx());
            },
            app,
        );
        PhotocraftApp::setup_context(&h.ctx, crate::theme::ThemeKind::ALL[0]);
        h.run_steps(2);
        h
    }

    #[test]
    fn stop_step_and_scrub_pause_playback_and_second_stop_rewinds() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 100, "height": 80})).unwrap();
        app.run("timeline.create", json!({"duration": 10, "fps": 30.0})).unwrap();
        let mut h = harness(app);

        // Start playback via Play button.
        h.get_by_label("Play").click();
        h.run_steps(2);
        assert!(h.state().ui.timeline.playing);

        // Move to frame 5 while playing; first Stop pauses at the current frame without rewinding.
        h.state_mut().run("timeline.setFrame", json!({"frame": 5})).unwrap();
        h.get_by_label("Stop").click();
        h.run_steps(2);
        assert!(!h.state().ui.timeline.playing, "first Stop pauses playback");
        assert_eq!(h.state().session.active().unwrap().doc.timeline.as_ref().unwrap().current, 5);

        // Second Stop while already paused rewinds to frame 0.
        h.get_by_label("Stop").click();
        h.run_steps(2);
        assert!(!h.state().ui.timeline.playing);
        assert_eq!(h.state().session.active().unwrap().doc.timeline.as_ref().unwrap().current, 0);

        // Next frame and Previous frame pause playback.
        h.state_mut().ui.timeline.playing = true;
        h.run_steps(1);
        h.get_by_label("Next frame").click();
        h.run_steps(2);
        assert!(!h.state().ui.timeline.playing, "Next frame pauses playback");
        assert_eq!(h.state().session.active().unwrap().doc.timeline.as_ref().unwrap().current, 1);

        h.state_mut().ui.timeline.playing = true;
        h.run_steps(1);
        h.get_by_label("Previous frame").click();
        h.run_steps(2);
        assert!(!h.state().ui.timeline.playing, "Previous frame pauses playback");
        assert_eq!(h.state().session.active().unwrap().doc.timeline.as_ref().unwrap().current, 0);

        // Clicking a frame cell pauses playback and updates the current frame.
        h.state_mut().ui.timeline.playing = true;
        h.run_steps(2);
        h.get_by_label("Frame 4").click();
        h.run_steps(2);
        assert!(!h.state().ui.timeline.playing, "scrubbing pauses playback");
        assert_eq!(h.state().session.active().unwrap().doc.timeline.as_ref().unwrap().current, 3);
    }

    /// The exposure strip and its cel row: a click on a cell scrubs, and every button runs the
    /// engine command of the same name (M3a).
    #[test]
    fn the_exposure_strip_and_its_buttons_drive_the_animation_commands() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 64, "height": 64})).unwrap();
        app.run("timeline.create", json!({"duration": 6, "fps": 12.0})).unwrap();
        app.run("layer.videoLayers.newBlankVideoLayer", json!({})).unwrap();
        let mut h = harness(app);

        // One cell per exposed frame, named by its frame number.
        h.get_by_label("Frame 3").click();
        h.run_steps(2);
        assert_eq!(
            h.state().session.active().unwrap().doc.timeline.as_ref().unwrap().current,
            2,
            "clicking a cell moves the playhead to that frame"
        );

        let layer = h.state().session.active().unwrap().active_layer.unwrap();
        let frames = |h: &Harness<'_, PhotocraftApp>| h.state().session.active().unwrap().doc.layer(layer).unwrap().video.as_ref().unwrap().len();
        let start = frames(&h);

        h.get_by_label("Duplicate cel").click();
        h.run_steps(2);
        assert_eq!(frames(&h), start + 1, "Duplicate cel adds a drawing");

        h.get_by_label("Hold").click();
        h.run_steps(2);
        assert_eq!(frames(&h), start + 2, "Hold exposes the drawing one frame longer");

        h.get_by_label("Reduce").click();
        h.run_steps(2);
        assert_eq!(frames(&h), start + 1, "Reduce shortens the hold again");

        h.get_by_label("New cel").click();
        h.run_steps(2);
        assert_eq!(frames(&h), start + 2, "New cel inserts a cel");

        h.get_by_label("Delete cel").click();
        h.run_steps(2);
        assert_eq!(frames(&h), start + 2, "Delete cel clears the slot and keeps its frame");

        h.get_by_label("Longer drawing step").click();
        h.run_steps(2);
        assert_eq!(h.state().session.active().unwrap().doc.timeline.as_ref().unwrap().step, 2);
        h.get_by_label("Shorter drawing step").click();
        h.run_steps(2);
        assert_eq!(h.state().session.active().unwrap().doc.timeline.as_ref().unwrap().step, 1);

        // Navigation keeps the playhead inside the track.
        h.get_by_label("Next drawing").click();
        h.run_steps(2);
        assert!(h.state().session.active().unwrap().doc.timeline.as_ref().unwrap().current < frames(&h));
        h.get_by_label("Previous drawing").click();
        h.run_steps(2);
        assert!(h.state().session.active().unwrap().doc.timeline.as_ref().unwrap().current < frames(&h));
    }

    /// A document with no timeline reaches a unified drawing scene in one click with 12 frames at
    /// 12 fps, creates a transparent animation layer, and keeps New Layer / New Static Layer /
    /// Scene Settings visible regardless of the active layer kind.
    #[test]
    fn the_panel_makes_a_scene_when_the_document_has_no_timeline() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 64, "height": 64})).unwrap();
        let mut h = harness(app);
        assert!(h.state().session.active().unwrap().doc.timeline.is_none());

        // Unified start screen: Scene Settings + Create Video Timeline.
        let _ = h.get_by_label("Scene Settings");
        h.get_by_label("Create Video Timeline").click();
        h.run_steps(4);

        {
            let st = h.state().session.active().unwrap();
            let timeline = st.doc.timeline.as_ref().expect("the click makes the timeline");
            assert_eq!(timeline.duration, 12);
            assert_eq!(timeline.fps, 12.0);
            let layer_id = st.active_layer.expect("the click makes the animation layer active");
            let layer = st.doc.layer(layer_id).unwrap();
            let v = layer.video.as_ref().expect("the active layer is an animation layer");
            assert_eq!(v.len(), 12);
            assert!(v.frame(0).unwrap().content_bounds().is_empty(), "new animation layer starts transparent");
            assert!(layer.surface().unwrap().content_bounds().is_empty(), "mirrored surface starts transparent");
        }

        // New Layer, New Static Layer, and Scene Settings are all visible.
        let _ = h.get_by_label("New Layer");
        let _ = h.get_by_label("New Static Layer");
        let _ = h.get_by_label("Scene Settings");

        // The strip is live: clicking a cell moves the playhead.
        h.get_by_label("Frame 7").click();
        h.run_steps(2);
        assert_eq!(h.state().session.active().unwrap().doc.timeline.as_ref().unwrap().current, 6);

        // Switching to a new static layer keeps all three buttons visible.
        h.get_by_label("New Static Layer").click();
        h.run_steps(2);
        let st = h.state().session.active().unwrap();
        let active = st.doc.layer(st.active_layer.unwrap()).unwrap();
        assert!(active.video.is_none(), "New Static Layer creates a plain static layer");
        let _ = h.get_by_label("New Layer");
        let _ = h.get_by_label("New Static Layer");
        let _ = h.get_by_label("Scene Settings");
    }

    #[test]
    fn scene_settings_applies_before_and_after_timeline_creation() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 64, "height": 64})).unwrap();
        let mut h = harness(app);

        // 1) Configure Scene Settings before creating the timeline via quick-pick buttons.
        h.get_by_label("Scene Settings").click();
        h.run_steps(2);
        h.get_by_label("48 frames").click();
        h.run_steps(2);
        h.get_by_label("24 fps").click();
        h.run_steps(2);
        assert_eq!(h.state().ui.timeline.scene.frames, "48");
        assert_eq!(h.state().ui.timeline.scene.fps, "24");
        h.get_by_label("OK").click();
        h.run_steps(2);
        assert!(!h.state().ui.timeline.scene.open);

        h.get_by_label("Create Video Timeline").click();
        h.run_steps(4);
        {
            let st = h.state().session.active().unwrap();
            let tl = st.doc.timeline.as_ref().unwrap();
            assert_eq!(tl.duration, 48);
            assert_eq!(tl.fps, 24.0);
            let layer = st.doc.layer(st.active_layer.unwrap()).unwrap();
            assert_eq!(layer.video.as_ref().unwrap().len(), 48);
        }

        // 2) Update an existing timeline by typing into Frames and Frame rate fields.
        h.get_by_label("Scene Settings").click();
        h.run_steps(2);
        h.query_all_by_role(egui::accesskit::Role::TextInput).next().expect("Frames input").click();
        h.run_steps(1);
        h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::A);
        h.event(egui::Event::Text("72".into()));
        h.run_steps(2);
        h.query_all_by_role(egui::accesskit::Role::TextInput).nth(1).expect("Frame rate input").click();
        h.run_steps(1);
        h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::A);
        h.event(egui::Event::Text("30".into()));
        h.run_steps(2);
        assert_eq!(h.state().ui.timeline.scene.frames, "72");
        assert_eq!(h.state().ui.timeline.scene.fps, "30");

        h.get_by_label("OK").click();
        h.run_steps(4);
        {
            let st = h.state().session.active().unwrap();
            let tl = st.doc.timeline.as_ref().unwrap();
            assert_eq!(tl.duration, 72);
            assert_eq!(tl.fps, 30.0);
            let layer = st.doc.layer(st.active_layer.unwrap()).unwrap();
            assert_eq!(layer.video.as_ref().unwrap().len(), 72);
        }

        // 3) Invalid >100_000 frame count disables OK and leaves timeline unchanged.
        h.get_by_label("Scene Settings").click();
        h.run_steps(2);
        h.query_all_by_role(egui::accesskit::Role::TextInput).next().expect("Frames input").click();
        h.run_steps(1);
        h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::A);
        h.event(egui::Event::Text("100001".into()));
        h.run_steps(2);
        h.get_by_label("OK").click();
        h.run_steps(2);
        assert!(h.state().ui.timeline.scene.open, "OK must not apply out-of-range frames");
        assert_eq!(h.state().session.active().unwrap().doc.timeline.as_ref().unwrap().duration, 72);
        h.get_by_label("Cancel").click();
        h.run_steps(2);
        assert!(!h.state().ui.timeline.scene.open);
    }

    #[test]
    fn capture_popup_bakes_visible_and_creates_layer_with_persistent_hide_sources() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 40, "height": 40, "background": "transparent"})).unwrap();
        let bg = app.session.active().unwrap().doc.layers[0].id;
        app.run("edit.fill", json!({"color": "#ff0000"})).unwrap();
        app.run("timeline.create", json!({"duration": 6, "fps": 12.0})).unwrap();
        app.run("layer.new.staticLayer", json!({"name": "Sketch"})).unwrap();
        let sketch = app.session.active().unwrap().active_layer.unwrap();
        app.run("select.rect", json!({"x": 4, "y": 4, "width": 16, "height": 16})).unwrap();
        app.run("edit.fill", json!({"color": "#0000ff"})).unwrap();
        app.run("select.deselect", json!({})).unwrap();

        let mut h = harness(app);
        // Compact Capture button opens popup; Record Visible is disabled on a static layer.
        h.get_by_label("Capture visible layers").click();
        h.run_steps(2);
        assert!(h.get_by_label("Record Visible into Frame").accesskit_node().is_disabled());
        h.get_by_label("Hide Source Layers").click();
        h.run_steps(2);
        assert!(h.state().ui.timeline.hide_sources);

        // Layer from Visible creates an animation layer with baked pixels and hides sources.
        h.get_by_label("Layer from Visible").click();
        h.run_steps(3);
        let baked_layer = {
            let st = h.state().session.active().unwrap();
            let id = st.active_layer.unwrap();
            assert_ne!(id, sketch);
            let l = st.doc.layer(id).unwrap();
            assert!(l.video.is_some());
            assert!(l.surface().unwrap().rgba(10, 10)[2] > 0.99);
            assert!(!st.doc.layer(sketch).unwrap().visible);
            assert!(!st.doc.layer(bg).unwrap().visible);
            id
        };

        // Re-show sources, add a fresh animation layer, move to frame 2, uncheck Hide Source Layers, and bake into frame.
        h.state_mut().run("layer.setProps", json!({"layer": bg.0, "visible": true})).unwrap();
        h.state_mut().run("layer.setProps", json!({"layer": sketch.0, "visible": true})).unwrap();
        h.state_mut().run("layer.setProps", json!({"layer": baked_layer.0, "visible": false})).unwrap();
        h.state_mut().run("layer.new.layer", json!({"name": "AnimTarget"})).unwrap();
        let anim_target = h.state().session.active().unwrap().active_layer.unwrap();
        h.state_mut().run("timeline.setFrame", json!({"frame": 2})).unwrap();
        h.run_steps(2);

        h.get_by_label("Capture visible layers").click();
        h.run_steps(2);
        assert!(!h.get_by_label("Record Visible into Frame").accesskit_node().is_disabled());
        h.get_by_label("Hide Source Layers").click();
        h.run_steps(2);
        assert!(!h.state().ui.timeline.hide_sources);
        h.get_by_label("Record Visible into Frame").click();
        h.run_steps(3);

        let st = h.state().session.active().unwrap();
        let v = st.doc.layer(anim_target).unwrap().video.as_ref().unwrap();
        assert_ne!(v.cel_at(2), Some(photocraft_doc::CelId::EMPTY));
        assert!(st.doc.layer(sketch).unwrap().visible, "sources remain visible when unchecked");
    }

    #[test]
    fn timeline_strip_stays_pinned_and_clickable_on_static_and_shape_layers() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 64, "height": 64})).unwrap();
        app.run("timeline.create", json!({"duration": 8, "fps": 12.0})).unwrap();
        app.run("shape.create", json!({"kind": "rect", "rect": [8, 8, 24, 24]})).unwrap();
        let mut h = harness(app);

        // Even with a Shape layer active, the frame strip stays visible and navigates frames.
        h.get_by_label("Frame 4").click();
        h.run_steps(2);
        assert_eq!(h.state().session.active().unwrap().doc.timeline.as_ref().unwrap().current, 3);

        // Switching to a static pixel layer also keeps the strip live.
        let bg = h.state().session.active().unwrap().doc.layers[0].id;
        h.state_mut().run("layer.select", json!({"layer": bg.0})).unwrap();
        h.run_steps(2);
        h.get_by_label("Frame 2").click();
        h.run_steps(2);
        assert_eq!(h.state().session.active().unwrap().doc.timeline.as_ref().unwrap().current, 1);
    }

    #[test]
    fn quick_frame_flipping_shortcuts_step_frames_and_respect_text_focus() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 32, "height": 32, "background": "transparent"})).unwrap();
        app.run("timeline.create", json!({"duration": 6, "fps": 12.0})).unwrap();
        app.run("layer.new.layer", json!({"name": "Anim"})).unwrap();
        // Paint a drawing at frame 0 held for 3 frames (0..=2), and a second drawing at frame 3.
        app.run("select.rect", json!({"x": 2, "y": 2, "width": 6, "height": 6})).unwrap();
        app.run("edit.fill", json!({"color": "#ff0000"})).unwrap();
        app.run("animation.hold", json!({"frame": 0, "by": 2})).unwrap();
        app.run("timeline.setFrame", json!({"frame": 3})).unwrap();
        app.run("edit.fill", json!({"color": "#00ff00"})).unwrap();
        app.run("select.deselect", json!({})).unwrap();
        app.run("timeline.setFrame", json!({"frame": 0})).unwrap();

        let bindings = crate::shortcut_dispatch::bindings(&app);
        for (id, key) in [
            ("timeline.nextFrame", "Alt+PageDown"),
            ("timeline.previousFrame", "Alt+PageUp"),
            ("animation.nextDrawing", "Alt+Shift+PageDown"),
            ("animation.previousDrawing", "Alt+Shift+PageUp"),
        ] {
            let parsed = crate::shortcuts::parse(key).unwrap();
            assert!(
                bindings.iter().any(|(bid, sc)| bid == id && *sc == parsed),
                "{id} must bind to {key}"
            );
        }

        let mut h = harness(app);
        let send_key = |h: &mut Harness<'_, PhotocraftApp>, key: egui::Key, modifiers: egui::Modifiers| {
            let ctx = h.ctx.clone();
            let raw = egui::RawInput {
                events: vec![
                    egui::Event::ModifiersChanged(modifiers),
                    egui::Event::Key { key, physical_key: None, pressed: true, repeat: false, modifiers },
                ],
                ..Default::default()
            };
            ctx.begin_pass(raw);
            crate::shortcuts::handle(h.state_mut(), &ctx);
            ctx.end_pass().textures_delta.clear();
        };

        h.state_mut().ui.timeline.playing = true;
        send_key(&mut h, egui::Key::PageDown, egui::Modifiers::ALT);
        assert_eq!(h.state().session.active().unwrap().doc.timeline.as_ref().unwrap().current, 1);
        assert!(!h.state().ui.timeline.playing, "frame flip pauses playback");

        send_key(&mut h, egui::Key::PageUp, egui::Modifiers::ALT);
        assert_eq!(h.state().session.active().unwrap().doc.timeline.as_ref().unwrap().current, 0);

        send_key(&mut h, egui::Key::PageDown, egui::Modifiers::ALT | egui::Modifiers::SHIFT);
        assert_eq!(h.state().session.active().unwrap().doc.timeline.as_ref().unwrap().current, 3);

        send_key(&mut h, egui::Key::PageUp, egui::Modifiers::ALT | egui::Modifiers::SHIFT);
        assert_eq!(h.state().session.active().unwrap().doc.timeline.as_ref().unwrap().current, 2);
        h.state_mut().run("timeline.setFrame", json!({"frame": 0})).unwrap();

        // Open Scene Settings and focus a TextEdit: flipping keys must NOT navigate frames while typing.
        h.get_by_label("Scene Settings").click();
        h.run_steps(2);
        h.query_all_by_role(egui::accesskit::Role::TextInput).next().expect("Frames input").click();
        h.run_steps(2);
        assert!(h.ctx.text_edit_focused(), "TextEdit holds focus");
        assert_eq!(crate::shortcut_dispatch::Focus::of(&h.ctx), crate::shortcut_dispatch::Focus::Text);
        h.key_press_modifiers(egui::Modifiers::ALT, egui::Key::PageDown);
        h.run_steps(2);
        assert_eq!(h.state().session.active().unwrap().doc.timeline.as_ref().unwrap().current, 0, "text focus blocks Alt+PageDown");
        h.key_press_modifiers(egui::Modifiers::ALT | egui::Modifiers::SHIFT, egui::Key::PageDown);
        h.run_steps(2);
        assert_eq!(h.state().session.active().unwrap().doc.timeline.as_ref().unwrap().current, 0, "text focus blocks Alt+Shift+PageDown");
    }

    #[test]
    fn dock_toggle_direct_frame_jump_and_work_area_loop_work() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 32, "height": 32, "background": "transparent"})).unwrap();
        app.run("timeline.create", json!({"duration": 10, "fps": 12.0})).unwrap();
        app.run("layer.new.layer", json!({})).unwrap();
        app.run("timeline.setProps", json!({"workStart": 2, "workEnd": 5})).unwrap();
        let mut h = harness(app);

        // Toggle Dock to Bottom and back.
        h.get_by_label("Dock Timeline to Bottom").click();
        h.run_steps(3);
        assert!(h.state().ui.timeline.docked_bottom);
        h.get_by_label("Float Timeline Window").click();
        h.run_steps(3);
        assert!(!h.state().ui.timeline.docked_bottom);

        // Direct frame jump field jumps on Enter.
        h.get_by_label("Current frame").click();
        h.run_steps(1);
        h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::A);
        h.event(egui::Event::Text("4".into()));
        h.key_press(egui::Key::Enter);
        h.run_steps(2);
        assert_eq!(h.state().session.active().unwrap().doc.timeline.as_ref().unwrap().current, 3);

        // Playback loops strictly within work_start..work_end (2..5 -> frame 4 wraps back to 2).
        h.state_mut().run("timeline.setFrame", json!({"frame": 4})).unwrap();
        let now = h.ctx.input(|i| i.time);
        {
            let tl_ui = &mut h.state_mut().ui.timeline;
            tl_ui.playing = true;
            tl_ui.play_anchor_frame = 4;
            tl_ui.play_anchor_time = now - (1.0 / 12.0);
            tl_ui.play_last_steps = 0;
        }
        h.run_steps(1);
        assert_eq!(h.state().session.active().unwrap().doc.timeline.as_ref().unwrap().current, 2);
    }

    #[test]
    fn light_table_window_opens_and_resets_shift_trace() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 32, "height": 32, "background": "transparent"})).unwrap();
        app.run("timeline.create", json!({"duration": 6, "fps": 12.0})).unwrap();
        app.run("layer.new.layer", json!({})).unwrap();
        let mut h = harness(app);

        // Open the Light Table window via the compact Timeline toolbar button.
        h.get_by_label("Light Table").click();
        h.run_steps(2);
        assert!(h.state().ui.timeline.onion.popup_open);

        // Enable Light Table & Shift & Trace, move ghost, then reset cleanly.
        h.get_by_label("Enable Light Table").click();
        h.get_by_label("Shift & Trace (Out-of-Pegs)").click();
        h.run_steps(2);
        assert!(h.state().ui.timeline.onion.enabled);
        assert!(h.state().ui.timeline.onion.shift_trace_enabled);

        h.state_mut().ui.timeline.onion.shift_offset = [24.0, -12.0];
        h.state_mut().ui.timeline.onion.shift_rotation_deg = 15.0;
        h.state_mut().ui.timeline.onion.before_opacity[0] = 0.99;

        h.get_by_label("Auto Falloff").click();
        h.get_by_label("Reset Shift & Trace").click();
        h.run_steps(2);

        let onion = &h.state().ui.timeline.onion;
        assert!((onion.before_opacity[0] - DEFAULT_BEFORE_OPACITY[0]).abs() < 1e-5);
        assert_eq!(onion.shift_offset, [0.0, 0.0]);
        assert_eq!(onion.shift_rotation_deg, 0.0);

        // Closing Light Table turns off Move Ghost edit lock immediately so the pen can draw.
        h.state_mut().ui.timeline.onion.shift_trace_editing = true;
        h.get_by_label("Close Light Table").click();
        h.run_steps(2);
        assert!(!h.state().ui.timeline.onion.popup_open);
        assert!(!h.state().ui.timeline.onion.shift_trace_editing);
    }

    #[test]
    fn light_table_new_controls_display_mode_master_opacity_pins_and_collapsible_sections() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 32, "height": 32, "background": "transparent"})).unwrap();
        app.run("timeline.create", json!({"duration": 6, "fps": 12.0})).unwrap();
        app.run("layer.new.layer", json!({"name": "AnimA"})).unwrap();
        app.run("layer.new.layer", json!({"name": "AnimB"})).unwrap();
        let mut h = harness(app);

        h.get_by_label("Light Table").click();
        h.run_steps(2);
        assert!(h.state().ui.timeline.onion.popup_open);
        assert_eq!(h.state().ui.timeline.onion.display_mode, OnionDisplayMode::SmartTint);
        assert!(h.state().ui.timeline.onion.hide_on_play);
        assert!(!h.state().ui.timeline.onion.shift_trace_open);

        // Switch Display Mode across Original, Drop White, and Smart Tint.
        h.get_by_label("Original").click();
        h.run_steps(2);
        assert_eq!(h.state().ui.timeline.onion.display_mode, OnionDisplayMode::Original);
        h.get_by_label("Drop White").click();
        h.run_steps(2);
        assert_eq!(h.state().ui.timeline.onion.display_mode, OnionDisplayMode::DropWhite);
        h.get_by_label("Smart Tint").click();
        h.run_steps(2);
        assert_eq!(h.state().ui.timeline.onion.display_mode, OnionDisplayMode::SmartTint);

        // Toggle Hide on Play and Active Only.
        h.get_by_label("Hide on Play").click();
        h.run_steps(2);
        assert!(!h.state().ui.timeline.onion.hide_on_play);
        h.get_by_label("Active Only").click();
        h.run_steps(2);
        assert!(h.state().ui.timeline.onion.active_layer_only);

        // Pin current frame, toggle chip, then remove it.
        h.get_by_label("+ Pin Frame").click();
        h.run_steps(2);
        assert_eq!(h.state().ui.timeline.onion.pinned_frames, [OnionPinnedFrame { frame: 0, enabled: true }]);
        h.get_by_label("F1").click();
        h.run_steps(2);
        assert_eq!(h.state().ui.timeline.onion.pinned_frames, [OnionPinnedFrame { frame: 0, enabled: false }]);
        h.get_by_label("Unpin F1").click();
        h.run_steps(2);
        assert!(h.state().ui.timeline.onion.pinned_frames.is_empty());

        // Checking Shift & Trace auto-expands the collapsible section and Reset clears offsets.
        h.get_by_label("Shift & Trace (Out-of-Pegs)").click();
        h.run_steps(2);
        assert!(h.state().ui.timeline.onion.shift_trace_enabled);
        assert!(h.state().ui.timeline.onion.shift_trace_open);

        h.state_mut().ui.timeline.onion.shift_offset = [18.0, -9.0];
        h.get_by_label("Reset Shift & Trace").click();
        h.run_steps(2);
        assert_eq!(h.state().ui.timeline.onion.shift_offset, [0.0, 0.0]);
    }

    #[test]
    fn stack_badges_and_cross_section_popover_handle_twenty_layers() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 32, "height": 32, "background": "transparent"})).unwrap();
        app.run("timeline.create", json!({"duration": 6, "fps": 12.0})).unwrap();

        // Create 20 animation layers and draw on frame 2 (0-based) in every one of them.
        let mut created = Vec::new();
        for idx in 0..20 {
            let lid = photocraft_doc::LayerId(
                app.run("layer.new.layer", json!({"name": format!("StackL{}", idx + 1)}))
                    .unwrap()["layer"]
                    .as_u64()
                    .unwrap(),
            );
            created.push(lid);
            app.run("timeline.setFrame", json!({"frame": 2})).unwrap();
            app.run("select.rect", json!({"x": 1, "y": 1, "width": 4, "height": 4})).unwrap();
            app.run("edit.fill", json!({"color": "#ff0000"})).unwrap();
        }
        app.run("select.deselect", json!({})).unwrap();
        app.run("timeline.setFrame", json!({"frame": 0})).unwrap();

        let doc = &app.session.active().unwrap().doc;
        assert_eq!(crate::panels::timeline_stack::drawn_layers_at_frame(doc, 2).len(), 20);
        assert!(crate::panels::timeline_stack::drawn_layers_at_frame(doc, 0).is_empty());

        let mut h = harness(app);
        h.get_by_label("Inspect frame 3 stack").click();
        h.run_steps(2);
        assert_eq!(h.state().ui.timeline.popover_frame, Some(2));

        // Clicking StackL20 (top visible row inside the 210px scroll area) selects it at frame 2 and closes popover.
        h.get_by_label("StackL20 [K]").click();
        h.run_steps(2);
        assert_eq!(h.state().ui.timeline.popover_frame, None);
        assert_eq!(h.state().session.active().unwrap().active_layer, Some(created[19]));
        assert_eq!(h.state().session.active().unwrap().doc.timeline.as_ref().unwrap().current, 2);
    }

    #[test]
    fn stack_view_all_vs_at_frame_and_direct_cell_jump_work() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 32, "height": 32, "background": "transparent"})).unwrap();
        app.run("timeline.create", json!({"duration": 6, "fps": 12.0})).unwrap();
        let l1 = photocraft_doc::LayerId(app.run("layer.new.layer", json!({"name": "Body"})).unwrap()["layer"].as_u64().unwrap());
        app.run("timeline.setFrame", json!({"frame": 1})).unwrap();
        app.run("select.rect", json!({"x": 1, "y": 1, "width": 4, "height": 4})).unwrap();
        app.run("edit.fill", json!({"color": "#ff0000"})).unwrap();

        let l2 = photocraft_doc::LayerId(app.run("layer.new.layer", json!({"name": "Spark"})).unwrap()["layer"].as_u64().unwrap());
        app.run("timeline.setFrame", json!({"frame": 4})).unwrap();
        app.run("edit.fill", json!({"color": "#00ff00"})).unwrap();
        app.run("select.deselect", json!({})).unwrap();
        app.run("layer.select", json!({"layer": l1.0})).unwrap();
        app.run("timeline.setFrame", json!({"frame": 1})).unwrap();

        let doc = &app.session.active().unwrap().doc;
        let empty = BTreeSet::new();
        assert_eq!(
            crate::panels::timeline_stack::stack_visible_layers(doc, Some(l1), 1, TimelineViewMode::StackAll, false, &empty).len(),
            2
        );
        // At frame 1, Spark (only drawn on frame 4) is hidden in StackAtFrame when Body is active.
        assert_eq!(
            crate::panels::timeline_stack::stack_visible_layers(doc, Some(l1), 1, TimelineViewMode::StackAtFrame, false, &empty).len(),
            1
        );

        let mut h = harness(app);
        h.get_by_label("Timeline view mode").click();
        h.run_steps(2);
        h.get_by_label("Stack: All Tracks").click();
        h.run_steps(2);
        assert_eq!(h.state().ui.timeline.view_mode, TimelineViewMode::StackAll);

        // One-click on cell (Spark, frame 5 -> 0-based 4) switches BOTH active layer and frame.
        h.get_by_label("Spark frame 5").click();
        h.run_steps(2);
        let st = h.state().session.active().unwrap();
        assert_eq!(st.active_layer, Some(l2));
        assert_eq!(st.doc.timeline.as_ref().unwrap().current, 4);

        // Collapse left track names toggle works cleanly.
        h.get_by_label("Toggle track names").click();
        h.run_steps(2);
        assert!(h.state().ui.timeline.stack_names_collapsed);
    }

    #[test]
    fn on_demand_audio_hides_when_absent_and_shows_controls_when_loaded() {
        let dir = tempfile::tempdir().expect("tempdir");
        let wav_path = dir.path().join("tone.wav");
        let mut wav = Vec::new();
        let samples = 800u32;
        let data_len = samples * 2;
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_len).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&8000u32.to_le_bytes());
        wav.extend_from_slice(&16000u32.to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_len.to_le_bytes());
        for _ in 0..samples {
            wav.extend_from_slice(&4000i16.to_le_bytes());
        }
        std::fs::write(&wav_path, wav).expect("write wav");

        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 24, "height": 24})).unwrap();
        app.run("timeline.create", json!({"duration": 8, "fps": 12.0})).unwrap();
        // Even if the toggle is true, zero slip ribbon appears until audio is actually loaded.
        app.ui.timeline.audio_slip_open = true;
        let mut h = harness(app);
        assert!(h.query_by_label("Audio slip ribbon").is_none(), "no audio row shown without audio");

        h.state_mut().run("animation.audio.import", json!({"path": wav_path.to_string_lossy()})).unwrap();
        h.run_steps(2);
        assert!(h.query_by_label("Audio slip ribbon").is_some(), "collapsible audio slip ribbon appears on demand");

        h.get_by_label("Timeline audio").click();
        h.run_steps(2);
        assert!(h.query_by_label("Scrub Audio").is_some());
        h.get_by_label("Remove All Audio").click();
        h.run_steps(2);
        assert!(h.query_by_label("Audio slip ribbon").is_none());
    }

    #[test]
    fn clock_driven_playback_advances_without_drift_within_work_area() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 16, "height": 16})).unwrap();
        app.run("timeline.create", json!({"duration": 10, "fps": 10.0})).unwrap();
        app.run("timeline.setProps", json!({"workStart": 2, "workEnd": 5})).unwrap();
        app.run("timeline.setFrame", json!({"frame": 2})).unwrap();

        let mut h = Harness::builder().with_size(vec2(900.0, 600.0)).with_step_dt(0.1).build_ui_state(
            |ui, app| {
                if !ui.ctx().fonts(|f| f.families().contains(&egui::FontFamily::Name("medium".into()))) {
                    return;
                }
                windows(app, ui.ctx());
            },
            app,
        );
        PhotocraftApp::setup_context(&h.ctx, crate::theme::ThemeKind::ALL[0]);
        h.state_mut().ui.timeline.open = true;
        h.run_steps(2);

        h.get_by_label("Play").click();
        h.run_steps(2); // step 1 latches play anchor, step 2 (dt = 0.1s at 10 fps) advances cleanly to frame 3
        let f1 = h.state().session.active().unwrap().doc.timeline.as_ref().unwrap().current;
        assert!((3..5).contains(&f1), "expected playhead inside work area 2..5, got {f1}");
        h.run_steps(3);
        let f2 = h.state().session.active().unwrap().doc.timeline.as_ref().unwrap().current;
        assert!((2..5).contains(&f2), "work area wraps inside 2..5, got {f2}");
    }

    #[test]
    fn layer_folders_tree_collapse_and_stack_at_frame_filtering() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 32, "height": 32, "background": "transparent"})).unwrap();
        app.run("timeline.create", json!({"duration": 6, "fps": 12.0})).unwrap();

        let line = photocraft_doc::LayerId(app.run("layer.new.layer", json!({"name": "Line"})).unwrap()["layer"].as_u64().unwrap());
        app.run("timeline.setFrame", json!({"frame": 2})).unwrap();
        app.run("select.rect", json!({"x": 1, "y": 1, "width": 4, "height": 4})).unwrap();
        app.run("edit.fill", json!({"color": "#ff0000"})).unwrap();
        app.run("select.deselect", json!({})).unwrap();

        let shadow = photocraft_doc::LayerId(app.run("layer.new.layer", json!({"name": "Shadow"})).unwrap()["layer"].as_u64().unwrap());
        app.run("layer.select", json!({"layer": line.0})).unwrap();
        app.run("layer.select", json!({"layer": shadow.0, "mode": "add"})).unwrap();
        let hero = photocraft_doc::LayerId(app.run("layer.groupLayers", json!({"name": "Hero"})).unwrap()["layer"].as_u64().unwrap());

        let unused_child = photocraft_doc::LayerId(app.run("layer.new.layer", json!({"name": "IdleProp"})).unwrap()["layer"].as_u64().unwrap());
        app.run("layer.select", json!({"layer": unused_child.0})).unwrap();
        let unused = photocraft_doc::LayerId(app.run("layer.groupLayers", json!({"name": "Unused"})).unwrap()["layer"].as_u64().unwrap());

        let doc = &app.session.active().unwrap().doc;
        let open = BTreeSet::new();
        let all_rows = crate::panels::timeline_stack::stack_visible_layers(doc, Some(line), 2, TimelineViewMode::StackAll, false, &open);
        assert_eq!(all_rows.iter().map(|r| r.id).collect::<Vec<_>>(), vec![unused, unused_child, hero, shadow, line]);

        let mut collapsed = BTreeSet::new();
        collapsed.insert(hero.0);
        let collapsed_rows = crate::panels::timeline_stack::stack_visible_layers(doc, Some(line), 2, TimelineViewMode::StackAll, false, &collapsed);
        assert_eq!(collapsed_rows.iter().map(|r| r.id).collect::<Vec<_>>(), vec![unused, unused_child, hero]);

        // StackAtFrame hides both `Unused` folder and `Shadow` (empty at frame 2), while keeping `Hero` and `Line`.
        let at_frame = crate::panels::timeline_stack::stack_visible_layers(doc, Some(line), 2, TimelineViewMode::StackAtFrame, false, &open);
        assert_eq!(at_frame.iter().map(|r| r.id).collect::<Vec<_>>(), vec![hero, line]);
    }

    #[test]
    fn camera_track_on_demand_appears_and_removes_cleanly() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 32, "height": 32})).unwrap();
        app.run("timeline.create", json!({"duration": 8, "fps": 12.0})).unwrap();
        let mut h = harness(app);
        assert!(h.query_by_label("Toggle 2D Camera").is_none());

        h.get_by_label("Timeline camera").click();
        h.run_steps(2);
        h.get_by_label("Add 2D Camera Track").click();
        h.run_steps(2);
        assert!(h.state().session.active().unwrap().doc.timeline.as_ref().unwrap().camera.is_some());

        h.get_by_label("Timeline camera").click();
        h.run_steps(2);
        h.get_by_label("Look Through Camera").click();
        h.run_steps(2);
        assert!(h.state().ui.timeline.camera_view_active);
        h.get_by_label("Remove Camera Track").click();
        h.run_steps(2);
        assert!(h.state().session.active().unwrap().doc.timeline.as_ref().unwrap().camera.is_none());
    }

    #[test]
    fn cleanup_toggle_and_coloring_toolbar_menus_render_and_dispatch() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 32, "height": 32, "background": "transparent"})).unwrap();
        app.run("timeline.create", json!({"duration": 6, "fps": 12.0})).unwrap();
        let sketch = app.run("layer.new.layer", json!({"name": "Rough"})).unwrap()["layer"].as_u64().unwrap();
        let _ = crate::panel_docking::command(&mut app, "window.panel.timeline", &json!({ "show": true }));
        let mut h = harness(app);

        h.get_by_label("Clean-Up Layer").click();
        h.run_steps(2);
        let st = h.state().session.active().unwrap();
        assert!(crate::panels::timeline_anim_tools::is_cleanup_layer(st.doc.layer(photocraft_doc::LayerId(sketch)).unwrap()));

        h.get_by_label("Animation Tools").click();
        h.run_steps(2);
        h.get_by_label("Enclose").click();
        h.run_steps(2);
        assert_eq!(
            h.state().ui.timeline.anim_color.mode,
            crate::panels::timeline_anim_tools::AnimColorMode::EncloseFill
        );
    }

    #[test]
    fn inspector_dropdown_toggles_silhouette_black_light_and_spacing_arc() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 32, "height": 32})).unwrap();
        app.run("timeline.create", json!({"duration": 6, "fps": 12.0})).unwrap();
        let _ = crate::panel_docking::command(&mut app, "window.panel.timeline", &json!({ "show": true }));
        let mut h = harness(app);

        h.get_by_label("Animation Tools").click();
        h.run_steps(2);
        h.get_by_label("Motion Guides").click();
        h.run_steps(2);
        h.get_by_label("Silhouette").click();
        h.run_steps(2);
        assert_eq!(
            h.state().ui.timeline.guides.inspector,
            crate::panels::timeline_anim_tools::CanvasInspectorMode::Silhouette
        );

        h.get_by_label("Black Light").click();
        h.run_steps(2);
        assert_eq!(
            h.state().ui.timeline.guides.inspector,
            crate::panels::timeline_anim_tools::CanvasInspectorMode::BlackLight
        );

        h.get_by_label("Spacing Arc Ruler").click();
        h.run_steps(2);
        assert!(h.state().ui.timeline.guides.arc.enabled);
    }

    #[test]
    fn blueprint_window_opens_loads_sample_and_builds_animation_layer() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 64, "height": 64, "background": "transparent"})).unwrap();
        app.run("timeline.create", json!({"duration": 6, "fps": 12.0})).unwrap();
        let _ = crate::panel_docking::command(&mut app, "window.panel.timeline", &json!({ "show": true }));
        let mut h = harness(app);

        h.get_by_label("Animation Tools").click();
        h.run_steps(2);
        h.get_by_label("Motion Blueprint").click();
        h.run_steps(2);
        assert!(crate::panel_docking::checked(h.state(), "window.panel.animBlueprint").unwrap_or(false));
        h.get_by_label("Load Sample").click();
        h.run_steps(2);
        h.get_by_label("Build Blueprint").click();
        h.run_steps(2);
        let st = h.state().session.active().unwrap();
        assert_eq!(st.doc.timeline.as_ref().unwrap().duration, 12);
        assert!(st.doc.layer(st.active_layer.unwrap()).unwrap().video.is_some());
    }

    #[test]
    fn pose_bank_and_impact_dropdown_tabs_render_and_insert_impact_frame() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 32, "height": 32, "background": "transparent"})).unwrap();
        app.run("timeline.create", json!({"duration": 6, "fps": 12.0})).unwrap();
        app.run("layer.new.layer", json!({"name": "Action"})).unwrap();
        let _ = crate::panel_docking::command(&mut app, "window.panel.timeline", &json!({ "show": true }));
        let mut h = harness(app);

        h.get_by_label("Animation Tools").click();
        h.run_steps(2);
        h.get_by_label("Pose Bank").click();
        h.run_steps(2);
        h.get_by_label("Impact").click();
        h.run_steps(2);
        h.get_by_label("Insert Impact Frame").click();
        h.run_steps(2);
        let tl = h.state().session.active().unwrap().doc.timeline.as_ref().unwrap();
        assert!(tl.duration >= 8);
        assert!(tl.camera.as_ref().is_some_and(|c| !c.keys.is_empty()));
    }

    #[test]
    fn timeline_selection_windows_multiselect_2d_and_sanitization() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 32, "height": 32, "background": "transparent"})).unwrap();
        app.run("timeline.create", json!({"duration": 8, "fps": 12.0})).unwrap();
        let l1 = LayerId(app.run("layer.new.layer", json!({"name": "L1"})).unwrap()["layer"].as_u64().unwrap());
        let l2 = LayerId(app.run("layer.new.layer", json!({"name": "L2"})).unwrap()["layer"].as_u64().unwrap());

        let mut sel = TimelineSelection::default();
        sel.set_single_drawing(l1, 1);
        assert_eq!(sel.active_layer_frames(Some(l1)), [1].into_iter().collect());

        // Shift range on L1
        sel.set_drawing_range(&[l1], 1, 3);
        assert_eq!(sel.active_layer_frames(Some(l1)), [1, 2, 3].into_iter().collect());

        // Ctrl+Click toggle disjoint cell
        sel.toggle_drawing(l1, 6);
        assert_eq!(sel.active_layer_frames(Some(l1)), [1, 2, 3, 6].into_iter().collect());

        // Ctrl+Shift+Click additive 2D range across L1 and L2
        sel.add_drawing_range(&[l1, l2], 4, 5);
        assert_eq!(sel.active_layer_frames(Some(l1)), [1, 2, 3, 4, 5, 6].into_iter().collect());
        assert_eq!(sel.active_layer_frames(Some(l2)), [4, 5].into_iter().collect());

        // Audio and Camera variants
        let mut aud = TimelineSelection::default();
        aud.select_audio(2, 6);
        assert_eq!(aud.frame_bounds(), Some((2, 6)));

        let mut cam = TimelineSelection::default();
        cam.select_camera_frame(1, false);
        cam.select_camera_frame(4, true);
        assert_eq!(cam.frame_bounds(), Some((1, 4)));

        // Sanitization after deleting L2 and shrinking timeline to 4 frames
        app.run("layer.delete", json!({"layer": l2.0})).unwrap();
        app.run("timeline.setScene", json!({"frames": 4, "fps": 12.0})).unwrap();
        let doc = &app.session.active().unwrap().doc;
        sel.sanitize(doc);
        assert!(sel.layer_frames(l2).is_none());
        assert_eq!(sel.active_layer_frames(Some(l1)), [1, 2, 3].into_iter().collect());
        cam.sanitize(doc);
        assert!(cam.is_empty(), "camera track absent -> Camera selection cleared");
    }

    #[test]
    fn timeline_escape_priority_drag_then_popover_then_selection() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 32, "height": 32, "background": "transparent"})).unwrap();
        app.run("timeline.create", json!({"duration": 6, "fps": 12.0})).unwrap();
        let l1 = LayerId(app.run("layer.new.layer", json!({"name": "L1"})).unwrap()["layer"].as_u64().unwrap());

        app.ui.timeline.open = true;
        app.ui.timeline.strip_drag = Some(StripDrag::Scrub);
        app.ui.timeline.popover_frame = Some(2);
        app.ui.timeline.selection.set_drawing_range(&[l1], 0, 3);
        app.ui.timeline.selected_frames = [0, 1, 2, 3].into_iter().collect();

        let mut h = harness(app);
        // 1st Esc: cancels active drag ONLY
        h.key_press(egui::Key::Escape);
        h.run_steps(1);
        assert!(h.state().ui.timeline.strip_drag.is_none());
        assert_eq!(h.state().ui.timeline.popover_frame, Some(2), "popover must survive drag cancel");
        assert!(h.state().ui.timeline.selection.is_multi(), "selection must survive drag cancel");

        // 2nd Esc: closes popover ONLY
        h.key_press(egui::Key::Escape);
        h.run_steps(1);
        assert!(h.state().ui.timeline.popover_frame.is_none());
        assert!(h.state().ui.timeline.selection.is_multi(), "selection must survive popover close");

        // 3rd Esc: clears multi-selection last
        h.key_press(egui::Key::Escape);
        h.run_steps(1);
        assert!(h.state().ui.timeline.selection.is_empty());
        assert!(h.state().ui.timeline.selected_frames.is_empty());
    }

    #[test]
    fn timeline_empty_and_blank_cels_not_drawn() {
        let mut s = photocraft_engine::Session::new();
        s.execute("file.new", json!({"width": 16, "height": 16, "background": "transparent"})).unwrap();
        s.execute("timeline.create", json!({"duration": 4, "fps": 12.0})).unwrap();
        let lid = LayerId(s.execute("layer.new.layer", json!({"name": "Anim"})).unwrap()["layer"].as_u64().unwrap());
        s.execute("animation.insertCel", json!({"frame": 0, "after": true})).unwrap();
        {
            let doc = &s.active().unwrap().doc;
            let v = doc.layer(lid).unwrap().video.as_ref().unwrap();
            assert!(!is_drawn_cel(Some(v), CelId::EMPTY));
            let blank_cid = v.cel_at(1).unwrap();
            assert!(!blank_cid.is_empty());
            assert!(!is_drawn_cel(Some(v), blank_cid), "undrawn New Cel must render neutral gray");
        }
        s.execute("timeline.setFrame", json!({"frame": 1})).unwrap();
        s.execute("select.rect", json!({"x": 0, "y": 0, "width": 4, "height": 4})).unwrap();
        s.execute("edit.fill", json!({"color": "#0088ff"})).unwrap();
        s.execute("select.deselect", json!({})).unwrap();
        let doc = &s.active().unwrap().doc;
        let v = doc.layer(lid).unwrap().video.as_ref().unwrap();
        assert!(is_drawn_cel(Some(v), v.cel_at(1).unwrap()), "painted cel must render kind_fill");
    }

    #[test]
    fn light_table_split_button_pin_escape_and_shift_trace_guardrails() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 32, "height": 32, "background": "transparent"})).unwrap();
        app.run("timeline.create", json!({"duration": 6, "fps": 12.0})).unwrap();
        app.run("layer.new.layer", json!({})).unwrap();
        app.ui.timeline.onion.shift_trace_enabled = true;
        let mut h = harness(app);

        // Left-clicking icon toggles Onion Skin directly without opening popover or turning Shift & Trace off.
        h.get_by_label("Toggle Light Table").click();
        h.run_steps(2);
        assert!(h.state().ui.timeline.onion.enabled);
        assert!(!h.state().ui.timeline.onion.popup_open);
        assert!(h.state().ui.timeline.onion.shift_trace_enabled);

        // Clicking chevron opens popover without turning Onion Skin off.
        h.get_by_label("Light Table").click();
        h.run_steps(2);
        assert!(h.state().ui.timeline.onion.popup_open);
        assert!(h.state().ui.timeline.onion.enabled);

        // Pressing Esc closes unpinned popover WITHOUT disabling Onion Skin.
        h.key_press(egui::Key::Escape);
        h.run_steps(2);
        assert!(!h.state().ui.timeline.onion.popup_open);
        assert!(h.state().ui.timeline.onion.enabled, "closing popover must leave Onion Skin ON");

        // Re-open and Pin: Esc and click-outside keep it open.
        h.get_by_label("Light Table").click();
        h.run_steps(2);
        h.get_by_label("Pin Light Table").click();
        h.run_steps(2);
        assert!(h.state().ui.timeline.onion.pinned);
        h.key_press(egui::Key::Escape);
        h.run_steps(2);
        assert!(h.state().ui.timeline.onion.popup_open, "pinned popover stays open on Esc");

        // Guardrails sanitize NaN/Inf/out-of-range Shift & Trace values.
        assert_eq!(sanitize_shift_offset(f32::NAN), 0.0);
        assert_eq!(sanitize_shift_offset(250_000.0), SHIFT_OFFSET_MAX);
        assert_eq!(sanitize_shift_offset(-250_000.0), -SHIFT_OFFSET_MAX);
        assert_eq!(sanitize_shift_scale(f32::NAN), 1.0);
        assert_eq!(sanitize_shift_scale(0.0), SHIFT_SCALE_MIN);
        assert_eq!(sanitize_shift_scale(100.0), SHIFT_SCALE_MAX);
    }

    #[test]
    fn drop_target_frame_uses_cursor_hover_then_playhead() {
        let mut s = photocraft_engine::Session::new();
        s.execute("file.new", json!({"width": 16, "height": 16})).unwrap();
        s.execute("timeline.create", json!({"duration": 30, "fps": 12.0})).unwrap();
        s.execute("timeline.setFrame", json!({"frame": 7})).unwrap();
        let doc = &s.active().unwrap().doc;

        let mut tl_ui = TimelineUi {
            cell_pitch: 20.0,
            last_strip_rect: Some(Rect::from_min_size(pos2(100.0, 10.0), vec2(400.0, 40.0))),
            last_strip_content_x0: Some(100.0),
            hovered_frame: Some(11),
            ..Default::default()
        };

        // Cursor directly inside strip at x=405 -> (405 - 100) / 20 = 15.25 -> frame 15.
        assert_eq!(tl_ui.drop_target_frame(doc, Some(pos2(405.0, 20.0))), 15);
        // Drop elsewhere on panel -> falls back to hovered_frame (11).
        assert_eq!(tl_ui.drop_target_frame(doc, Some(pos2(50.0, 5.0))), 11);
        // No hovered_frame -> falls back to Playhead (7).
        tl_ui.hovered_frame = None;
        assert_eq!(tl_ui.drop_target_frame(doc, None), 7);
    }

    #[test]
    fn drop_target_frame_uses_audio_studio_lane_rect() {
        let mut s = photocraft_engine::Session::new();
        s.execute("file.new", json!({"width": 16, "height": 16})).unwrap();
        s.execute("timeline.create", json!({"duration": 60, "fps": 24.0})).unwrap();
        s.execute("timeline.setFrame", json!({"frame": 2})).unwrap();
        let doc = &s.active().unwrap().doc;

        let tl_ui = TimelineUi {
            cell_pitch: 20.0,
            last_strip_rect: Some(Rect::from_min_size(pos2(100.0, 10.0), vec2(400.0, 40.0))),
            last_strip_content_x0: Some(100.0),
            audio_studio_pitch: 10.0,
            audio_studio_lane_rect: Some(Rect::from_min_size(pos2(200.0, 200.0), vec2(500.0, 120.0))),
            audio_studio_content_x0: Some(150.0),
            ..Default::default()
        };

        // Drop at x=305, y=240 inside audio_studio_lane_rect -> (305 - 150) / 10 = 15.5 -> frame 15.
        assert_eq!(tl_ui.drop_target_frame(doc, Some(pos2(305.0, 240.0))), 15);
        // Drop inside strip rect instead -> (145 - 100) / 20 = 2.25 -> frame 2.
        assert_eq!(tl_ui.drop_target_frame(doc, Some(pos2(145.0, 25.0))), 2);
        // Drop outside both -> falls back to Playhead (2).
        assert_eq!(tl_ui.drop_target_frame(doc, Some(pos2(50.0, 50.0))), 2);
    }

    #[test]
    fn multi_frame_targets_json_collects_2d_drawing_selection() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 16, "height": 16})).unwrap();
        app.run("timeline.create", json!({"duration": 6, "fps": 12.0})).unwrap();
        let l1 = LayerId(app.run("layer.new.layer", json!({"name": "L1"})).unwrap()["layer"].as_u64().unwrap());
        let l2 = LayerId(app.run("layer.new.layer", json!({"name": "L2"})).unwrap()["layer"].as_u64().unwrap());

        app.ui.timeline.selection.set_single_drawing(l1, 2);
        assert!(multi_frame_targets_json(&app).is_none(), "single cell uses regular single-frame path");

        app.ui.timeline.selection.set_drawing_range(&[l1, l2], 1, 3);
        let ft = multi_frame_targets_json(&app).expect("2D selection yields frameTargets");
        let arr = ft.as_array().unwrap();
        assert_eq!(arr.len(), 2);
        assert_eq!(arr[0]["frames"], json!([1, 2, 3]));
        assert_eq!(arr[1]["frames"], json!([1, 2, 3]));
    }

    #[test]
    fn timeline_defaults_to_all_and_shows_duration_readout() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 24, "height": 24})).unwrap();
        app.run("timeline.create", json!({"duration": 24, "fps": 24.0})).unwrap();
        app.run("layer.new.layer", json!({"name": "Hero"})).unwrap();

        let h = harness(app);
        assert_eq!(h.state().ui.timeline.filter_tab, TimelineFilterTab::All);
        assert!(h.query_by_label("24f @ 24fps = 1.00s").is_some(), "shows frame count, fps, and seconds duration");
        assert!(h.query_by_label("Timeline view mode").is_some(), "shows stack/single-row view mode selector");
    }

    #[test]
    fn audio_clip_multi_select_range_and_track_hit_test() {
        let mut sel = TimelineSelection::default();
        let (c1, c2, c3) = (AudioClipId(10), AudioClipId(20), AudioClipId(30));
        let ordered = [c1, c2, c3];

        sel.select_audio_clip(c1, 0, 23);
        assert_eq!(sel.selected_audio_clips(), vec![c1]);

        // Shift+Click selects contiguous range c1..=c3
        sel.select_audio_clip_range(&ordered, c3, 0, 23, false);
        assert_eq!(sel.selected_audio_clips(), vec![c1, c2, c3]);

        // Ctrl+Click toggles middle clip off
        sel.toggle_audio_clip(c2, 0, 23);
        assert_eq!(sel.selected_audio_clips(), vec![c1, c3]);

        // audio_track_at finds the lane containing the pointer
        let tl_ui = TimelineUi {
            audio_track_rects: vec![
                (AudioTrackId(1), Rect::from_min_size(pos2(0.0, 100.0), vec2(300.0, 48.0))),
                (AudioTrackId(2), Rect::from_min_size(pos2(0.0, 148.0), vec2(300.0, 48.0))),
            ],
            ..Default::default()
        };
        assert_eq!(tl_ui.audio_track_at(pos2(50.0, 120.0)), Some(AudioTrackId(1)));
        assert_eq!(tl_ui.audio_track_at(pos2(50.0, 170.0)), Some(AudioTrackId(2)));
        assert_eq!(tl_ui.audio_track_at(pos2(50.0, 220.0)), None);
    }

    #[test]
    fn playback_speed_markers_and_scene_retime_ui() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 32, "height": 32})).unwrap();
        app.run("timeline.create", json!({"duration": 24, "fps": 24.0})).unwrap();
        app.run("animation.audio.addMarker", json!({"frame": 6, "label": "ضربة"})).unwrap();
        app.run("animation.audio.addMarker", json!({"frame": 18, "label": "كلمة"})).unwrap();

        let mut h = harness(app);
        h.get_by_label("Playback speed").click();
        h.run_steps(2);
        h.get_by_label("0.5x").click();
        h.run_steps(2);
        assert!((h.state().ui.timeline.playback_speed - 0.5).abs() < 1e-4);

        h.get_by_label("Next audio marker").click();
        h.run_steps(2);
        assert_eq!(h.state().session.active().unwrap().doc.timeline.as_ref().unwrap().current, 6);
        h.get_by_label("Next audio marker").click();
        h.run_steps(2);
        assert_eq!(h.state().session.active().unwrap().doc.timeline.as_ref().unwrap().current, 18);
        h.get_by_label("Previous audio marker").click();
        h.run_steps(2);
        assert_eq!(h.state().session.active().unwrap().doc.timeline.as_ref().unwrap().current, 6);

        // Open Scene Settings -> change FPS to 12 -> check Retime Drawings -> frames suggested = 12.
        h.get_by_label("Scene Settings").click();
        h.run_steps(2);
        assert!(!h.state().ui.timeline.scene.retime_drawings);
        h.get_by_label("12 fps").click();
        h.run_steps(2);
        assert_eq!(h.state().ui.timeline.scene.frames, "24", "OFF by default keeps frame count 24");
        h.get_by_label("Retime Drawings to Match New FPS").click();
        h.run_steps(2);
        assert!(h.state().ui.timeline.scene.retime_drawings);
        assert_eq!(h.state().ui.timeline.scene.frames, "12", "suggests proportional frame count");
    }

    #[test]
    fn broadcast_zoom_scroll_syncs_and_clamps_across_three_panels() {
        assert_eq!(MAX_CELL_PITCH, crate::panels::timeline_ruler::MAX_TIMELINE_PITCH);
        let mut tl_ui = TimelineUi::default();
        assert!(tl_ui.sync_zoom_scroll);

        tl_ui.broadcast_zoom_scroll(72.5, 420.0);
        assert_eq!(tl_ui.cell_pitch, 72.5);
        assert_eq!(tl_ui.audio_studio_pitch, 72.5);
        assert_eq!(tl_ui.camera_studio_pitch, 72.5);
        assert_eq!(tl_ui.timeline_scroll_x, 420.0);
        assert_eq!(tl_ui.stack_scroll.x, 420.0);
        assert_eq!(tl_ui.audio_studio_scroll.x, 420.0);
        assert_eq!(tl_ui.camera_studio_scroll_x, 420.0);

        tl_ui.broadcast_zoom_scroll(999.0, -50.0);
        assert_eq!(tl_ui.cell_pitch, 96.0);
        assert_eq!(tl_ui.audio_studio_pitch, 96.0);
        assert_eq!(tl_ui.camera_studio_pitch, 96.0);
        assert_eq!(tl_ui.timeline_scroll_x, 0.0);

        tl_ui.broadcast_zoom_scroll(0.0001, 150.0);
        assert_eq!(tl_ui.cell_pitch, 0.002);
        assert_eq!(tl_ui.audio_studio_pitch, 0.002);
        assert_eq!(tl_ui.camera_studio_pitch, 0.002);
        assert_eq!(tl_ui.timeline_scroll_x, 150.0);
    }

    #[test]
    fn reenable_sync_from_audio_studio_broadcasts_and_narrow_clamp_preserves_shared_scroll() {
        let mut tl_ui = TimelineUi {
            sync_zoom_scroll: false,
            cell_pitch: 10.0,
            timeline_scroll_x: 40.0,
            camera_studio_pitch: 12.0,
            camera_studio_scroll_x: 80.0,
            audio_studio_pitch: 48.0,
            audio_studio_scroll: egui::vec2(640.0, 0.0),
            ..Default::default()
        };

        // Re-enabling sync from Audio Studio broadcasts Audio Studio's pitch & scroll to all 3 panels.
        tl_ui.sync_zoom_scroll = true;
        tl_ui.broadcast_zoom_scroll(tl_ui.audio_studio_pitch, tl_ui.audio_studio_scroll.x);
        assert_eq!(tl_ui.cell_pitch, 48.0);
        assert_eq!(tl_ui.camera_studio_pitch, 48.0);
        assert_eq!(tl_ui.timeline_scroll_x, 640.0);
        assert_eq!(tl_ui.camera_studio_scroll_x, 640.0);

        // Local render clamping on a narrower panel (max_sx = 220.0) does not overwrite shared scroll_x
        // and is not falsely detected as a user scroll change.
        let render_sx = crate::panels::timeline_ruler::clamp_render_scroll_x(tl_ui.timeline_scroll_x, 220.0);
        assert_eq!(render_sx, 220.0);
        assert!(!crate::panels::timeline_ruler::scroll_offset_changed_by_user(220.0, render_sx, 220.0));
        assert_eq!(tl_ui.timeline_scroll_x, 640.0);
        assert!(crate::panels::timeline_ruler::scroll_offset_changed_by_user(180.0, render_sx, 220.0));
    }

    #[test]
    fn camera_studio_result_enforces_mode_mutual_exclusion_and_clears_free_preview() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 128, "height": 72})).unwrap();
        app.run("timeline.create", json!({"duration": 12, "fps": 24.0})).unwrap();
        app.run("animation.camera.enable", json!({"enabled": true})).unwrap();
        let cam_id = crate::canvas::camera_overlay::active_camera_for_edit(&app.session.active().unwrap().doc)
            .unwrap()
            .id
            .0;
        let ctx = egui::Context::default();
        let preview = Some((cam_id, 0usize, photocraft_doc::CameraPose { x: 42.0, y: -15.0, zoom: 1.5, rotation: 10.0 }));

        // Entering Camera Edit Mode disables Look Through Camera and turns on Viewfinder overlay.
        app.ui.timeline.camera_view_active = true;
        app.ui.timeline.camera_overlay_visible = false;
        app.ui.timeline.camera_free_preview = preview;
        apply_camera_studio_result(
            &mut app,
            &ctx,
            crate::panels::timeline_camera::CameraMenuResult {
                toggle_edit_on_canvas: true,
                ..Default::default()
            },
        );
        assert!(app.ui.timeline.camera_edit_on_canvas);
        assert!(!app.ui.timeline.camera_view_active);
        assert!(app.ui.timeline.camera_overlay_visible);

        // Exiting Camera Edit Mode clears camera_drag and camera_free_preview.
        apply_camera_studio_result(
            &mut app,
            &ctx,
            crate::panels::timeline_camera::CameraMenuResult {
                toggle_edit_on_canvas: true,
                ..Default::default()
            },
        );
        assert!(!app.ui.timeline.camera_edit_on_canvas);
        assert!(app.ui.timeline.camera_drag.is_none());
        assert!(app.ui.timeline.camera_free_preview.is_none());

        // Entering Look Through Camera disables Camera Edit Mode, clears preview/drag, and resets nav.
        app.ui.timeline.camera_edit_on_canvas = true;
        app.ui.timeline.camera_free_preview = preview;
        app.ui.timeline.camera_view_nav = crate::canvas::camera_overlay::CameraViewWorkspaceNav { zoom_mul: 2.0, pan_pts: [30.0, -20.0] };
        apply_camera_studio_result(
            &mut app,
            &ctx,
            crate::panels::timeline_camera::CameraMenuResult {
                toggle_camera_view: true,
                ..Default::default()
            },
        );
        assert!(app.ui.timeline.camera_view_active);
        assert!(!app.ui.timeline.camera_edit_on_canvas);
        assert!(app.ui.timeline.camera_drag.is_none());
        assert!(app.ui.timeline.camera_free_preview.is_none());
        assert_eq!(app.ui.timeline.camera_view_nav, crate::canvas::camera_overlay::CameraViewWorkspaceNav::default());

        // Enabling Auto-Key clears any lingering camera_free_preview.
        app.ui.timeline.camera_free_preview = preview;
        apply_camera_studio_result(
            &mut app,
            &ctx,
            crate::panels::timeline_camera::CameraMenuResult {
                set_auto_key: Some(true),
                ..Default::default()
            },
        );
        assert!(app.ui.timeline.camera_auto_key);
        assert!(app.ui.timeline.camera_free_preview.is_none());

        // Running animation.camera.setKey via res.actions clears camera_free_preview via reply handler.
        app.ui.timeline.camera_free_preview = preview;
        apply_camera_studio_result(
            &mut app,
            &ctx,
            crate::panels::timeline_camera::CameraMenuResult {
                actions: vec![("animation.camera.setKey", json!({ "cameraId": cam_id, "frame": 0, "x": 42.0 }))],
                ..Default::default()
            },
        );
        assert!(app.ui.timeline.camera_free_preview.is_none());
    }

    #[test]
    fn camera_disable_and_remove_clear_view_and_edit_modes_cleanly() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 128, "height": 72})).unwrap();
        app.run("timeline.create", json!({"duration": 12, "fps": 24.0})).unwrap();
        app.run("animation.camera.enable", json!({"enabled": true})).unwrap();
        let cam_id = crate::canvas::camera_overlay::active_camera_for_edit(&app.session.active().unwrap().doc)
            .unwrap()
            .id
            .0;

        app.ui.timeline.camera_view_active = true;
        app.ui.timeline.camera_edit_on_canvas = true;
        let disable_reply = app
            .run("animation.camera.enable", json!({"cameraId": cam_id, "enabled": false}))
            .unwrap();
        select_audio_clips_from_reply(&mut app, "animation.camera.enable", &disable_reply);
        sync_timeline_selection_from_app(&mut app);
        assert!(!app.ui.timeline.camera_view_active);
        assert!(!app.ui.timeline.camera_edit_on_canvas);

        app.run("animation.camera.enable", json!({"cameraId": cam_id, "enabled": true})).unwrap();
        app.ui.timeline.camera_view_active = true;
        app.ui.timeline.camera_edit_on_canvas = true;
        let remove_reply = app.run("animation.camera.remove", json!({"cameraId": cam_id})).unwrap();
        select_audio_clips_from_reply(&mut app, "animation.camera.remove", &remove_reply);
        sync_timeline_selection_from_app(&mut app);
        assert!(!app.ui.timeline.camera_view_active);
        assert!(!app.ui.timeline.camera_edit_on_canvas);
    }

    #[test]
    fn app_run_timeline_set_frame_keeps_unique_doc_and_zero_clone_video_ptrs() {
        use std::sync::Arc;

        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 16, "height": 16})).unwrap();
        app.run("timeline.create", json!({"duration": 64, "fps": 24.0})).unwrap();
        app.run("layer.videoLayers.newBlankVideoLayer", json!({})).unwrap();
        let lid = app.session.active().unwrap().active_layer.unwrap();

        // First step detaches from history snapshot so Arc::strong_count == 1.
        app.run("timeline.setFrame", json!({"frame": 1})).unwrap();
        let (cels_ptr, exposure_ptr) = {
            let st = app.session.active().unwrap();
            assert_eq!(Arc::strong_count(&st.doc), 1);
            let v = st.doc.layer(lid).unwrap().video.as_ref().unwrap();
            (v.cels.as_ptr(), v.exposure.as_ptr())
        };

        for f in 2..=6u64 {
            app.run("timeline.setFrame", json!({"frame": f})).unwrap();
            let st = app.session.active().unwrap();
            assert_eq!(Arc::strong_count(&st.doc), 1, "frame {f} must stay uniquely owned");
            let v = st.doc.layer(lid).unwrap().video.as_ref().unwrap();
            assert_eq!(v.cels.as_ptr(), cels_ptr, "frame {f} must not clone cels Vec");
            assert_eq!(v.exposure.as_ptr(), exposure_ptr, "frame {f} must not clone exposure Vec");
        }
    }

    #[test]
    fn hovered_drop_classifier_and_overlay_plan_handle_timeline_audio_studio_and_10k_files() {
        use crate::file_open::{HoveredDropKind, classify_hovered_drop};
        use std::path::PathBuf;

        let dir = std::env::temp_dir().join(format!("photocraft-hover-drop-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mk = |p: PathBuf| egui::HoveredFile { path: Some(p), ..Default::default() };

        assert_eq!(classify_hovered_drop(&[]), HoveredDropKind::Unsupported);
        assert_eq!(classify_hovered_drop(&[mk(PathBuf::from("frame_01.PNG"))]), HoveredDropKind::Images(1));
        assert_eq!(classify_hovered_drop(&[mk(PathBuf::from("track.WAV"))]), HoveredDropKind::Audio(1));
        assert_eq!(classify_hovered_drop(&[mk(dir.clone())]), HoveredDropKind::Folder(1));
        assert_eq!(
            classify_hovered_drop(&[mk(PathBuf::from("a.png")), mk(PathBuf::from("b.mp3"))]),
            HoveredDropKind::Mixed(2)
        );
        assert_eq!(classify_hovered_drop(&[mk(PathBuf::from("readme.txt"))]), HoveredDropKind::Unsupported);
        assert_eq!(
            classify_hovered_drop(&[egui::HoveredFile { path: None, ..Default::default() }]),
            HoveredDropKind::Generic(1)
        );

        // 10,000 hovered files stay O(1): only the first 4 entries are sampled.
        let mut huge: Vec<egui::HoveredFile> = (0..10_000)
            .map(|i| mk(PathBuf::from(format!("C:\\seq\\frame_{i:05}.png"))))
            .collect();
        // Put a non-image past index 4 to prove sampling stays strictly O(1).
        huge[9_999] = mk(PathBuf::from("C:\\seq\\ignored_tail.txt"));
        assert_eq!(classify_hovered_drop(&huge), HoveredDropKind::Images(10_000));

        // Overlay plan checks: Timeline vs Audio Studio acceptance and linked badge hint.
        let mut s = photocraft_engine::Session::new();
        s.execute("file.new", json!({"width": 16, "height": 16})).unwrap();
        s.execute("timeline.create", json!({"duration": 60, "fps": 24.0})).unwrap();
        let doc = &s.active().unwrap().doc;

        let tl_rect = Rect::from_min_size(pos2(0.0, 400.0), vec2(800.0, 200.0));
        let strip_rect = Rect::from_min_size(pos2(100.0, 430.0), vec2(600.0, 38.0));
        let audio_rect = Rect::from_min_size(pos2(100.0, 100.0), vec2(600.0, 220.0));
        let audio_lane = Rect::from_min_size(pos2(150.0, 140.0), vec2(500.0, 120.0));
        let tl_ui = TimelineUi {
            open: true,
            import_linked: true,
            last_rect: Some(tl_rect),
            last_strip_rect: Some(strip_rect),
            last_strip_content_x0: Some(100.0),
            cell_pitch: 20.0,
            last_audio_studio_rect: Some(audio_rect),
            last_audio_studio_frame: 10,
            audio_studio_lane_rect: Some(audio_lane),
            audio_studio_content_x0: Some(150.0),
            audio_studio_pitch: 10.0,
            ..Default::default()
        };

        // >64 images on Timeline -> Linked badge + vertical insertion line at frame 3 (1-based 4).
        let plan_imgs = compute_drop_overlay_plan(&tl_ui, doc, pos2(165.0, 445.0), 10, HoveredDropKind::Images(100))
            .expect("timeline accepts image sequence hover");
        assert_eq!(plan_imgs.panel, DropOverlayPanel::Timeline);
        assert_eq!(plan_imgs.badge, "Drop 100 images at Frame 4 (Linked)");
        assert!(plan_imgs.insertion_line.is_some());

        // Audio Studio shows a rejection warning overlay for images and folders (no insertion line).
        let rej_imgs = compute_drop_overlay_plan(&tl_ui, doc, pos2(200.0, 180.0), 10, HoveredDropKind::Images(10))
            .expect("audio studio shows rejection warning for images");
        assert_eq!(rej_imgs.panel, DropOverlayPanel::AudioStudio);
        assert!(rej_imgs.rejected);
        assert!(rej_imgs.insertion_line.is_none());
        let rej_dir = compute_drop_overlay_plan(&tl_ui, doc, pos2(200.0, 180.0), 10, HoveredDropKind::Folder(1))
            .expect("audio studio shows rejection warning for folders");
        assert_eq!(rej_dir.panel, DropOverlayPanel::AudioStudio);
        assert!(rej_dir.rejected);
        assert!(rej_dir.insertion_line.is_none());

        // Audio Studio accepts audio hover and computes insertion line on Audio Studio lane.
        let plan_audio = compute_drop_overlay_plan(&tl_ui, doc, pos2(205.0, 180.0), 10, HoveredDropKind::Audio(2))
            .expect("audio studio accepts audio hover");
        assert_eq!(plan_audio.panel, DropOverlayPanel::AudioStudio);
        assert_eq!(plan_audio.badge, "Drop 2 audio files at Frame 6");
        assert!(plan_audio.insertion_line.is_some());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn drop_target_frame_projects_panel_x_and_overlay_highlights_strip_only() {
        use crate::file_open::HoveredDropKind;

        let mut s = photocraft_engine::Session::new();
        s.execute("file.new", json!({"width": 16, "height": 16})).unwrap();
        s.execute("timeline.create", json!({"duration": 60, "fps": 24.0})).unwrap();
        s.execute("timeline.setFrame", json!({"frame": 9})).unwrap();
        let doc = &s.active().unwrap().doc;

        let tl_rect = Rect::from_min_size(pos2(0.0, 400.0), vec2(800.0, 220.0));
        let strip_rect = Rect::from_min_size(pos2(180.0, 470.0), vec2(620.0, 140.0));
        let audio_rect = Rect::from_min_size(pos2(50.0, 220.0), vec2(650.0, 260.0));
        let audio_lane = Rect::from_min_size(pos2(260.0, 270.0), vec2(440.0, 200.0));
        let tl_ui = TimelineUi {
            open: true,
            import_linked: true,
            last_rect: Some(tl_rect),
            last_strip_rect: Some(strip_rect),
            last_strip_content_x0: Some(180.0),
            cell_pitch: 20.0,
            last_audio_studio_rect: Some(audio_rect),
            last_audio_studio_frame: 12,
            audio_studio_lane_rect: Some(audio_lane),
            audio_studio_content_x0: Some(260.0),
            audio_studio_pitch: 10.0,
            hovered_frame: None,
            ..Default::default()
        };

        // Inside Timeline panel vertically outside last_strip_rect (toolbar area, outside Audio Studio)
        // projects pos.x horizontally onto last_strip_rect: (725 - 180) / 20 = 27.25 -> frame 27.
        assert_eq!(tl_ui.drop_target_frame(doc, Some(pos2(725.0, 420.0))), 27);

        // Inside Timeline panel to the left of last_strip_rect (Stack header column) falls back to Playhead (9).
        assert_eq!(tl_ui.drop_target_frame(doc, Some(pos2(40.0, 520.0))), 9);

        // Inside Audio Studio toolbar (above audio_lane, x inside lane) projects onto Audio Studio lane:
        // (315 - 260) / 10 = 5.5 -> frame 5.
        assert_eq!(tl_ui.drop_target_frame(doc, Some(pos2(315.0, 240.0))), 5);

        // Inside Audio Studio left track-name column overlapping Timeline's strip must NOT leak Timeline coords.
        assert_eq!(tl_ui.drop_target_frame(doc, Some(pos2(210.0, 475.0))), 9);

        // Overlay highlights only last_strip_rect for Timeline and audio_studio_lane_rect for Audio Studio.
        let plan_tl = compute_drop_overlay_plan(&tl_ui, doc, pos2(725.0, 420.0), 12, HoveredDropKind::Images(4))
            .expect("timeline overlay plan");
        assert_eq!(plan_tl.panel, DropOverlayPanel::Timeline);
        assert_eq!(plan_tl.highlight_rect, strip_rect);

        let plan_audio = compute_drop_overlay_plan(&tl_ui, doc, pos2(315.0, 240.0), 12, HoveredDropKind::Audio(2))
            .expect("audio studio overlay plan");
        assert_eq!(plan_audio.panel, DropOverlayPanel::AudioStudio);
        assert_eq!(plan_audio.highlight_rect, audio_lane);
    }

    #[test]
    fn app_run_set_preview_quality_keeps_unique_doc_and_zero_clone_video_ptrs() {
        use std::sync::Arc;

        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 16, "height": 16})).unwrap();
        app.run("timeline.create", json!({"duration": 8, "fps": 24.0})).unwrap();
        app.run("layer.videoLayers.newBlankVideoLayer", json!({})).unwrap();
        let lid = app.session.active().unwrap().active_layer.unwrap();
        {
            let st = app.session.active_mut().unwrap();
            let mut doc = (*st.doc).clone();
            let layer = doc.layers.iter_mut().find(|l| l.id == lid).unwrap();
            let v = layer.video.as_mut().unwrap();
            v.linked = Some(Arc::new(photocraft_doc::LinkedSequence {
                base_dir: format!("__test_ui_preview_quality_{}", std::process::id()),
                files: vec!["f0.png".into(), "f1.png".into()],
                ..Default::default()
            }));
            if let Some(c) = v.cels.first_mut() {
                c.linked_index = Some(0);
            }
            st.doc = Arc::new(doc);
        }

        // Detach from history snapshot via one timeline.setFrame so Arc::strong_count == 1.
        app.run("timeline.setFrame", json!({"frame": 1})).unwrap();
        let (cels_ptr, exposure_ptr) = {
            let st = app.session.active().unwrap();
            assert_eq!(Arc::strong_count(&st.doc), 1);
            let v = st.doc.layer(lid).unwrap().video.as_ref().unwrap();
            (v.cels.as_ptr(), v.exposure.as_ptr())
        };

        for quality in ["half", "quarter", "full"] {
            app.run("animation.setPreviewQuality", json!({"quality": quality})).unwrap();
            let st = app.session.active().unwrap();
            assert_eq!(Arc::strong_count(&st.doc), 1, "quality `{quality}` must keep unique doc");
            let v = st.doc.layer(lid).unwrap().video.as_ref().unwrap();
            assert_eq!(v.cels.as_ptr(), cels_ptr, "quality `{quality}` must not clone cels Vec");
            assert_eq!(v.exposure.as_ptr(), exposure_ptr, "quality `{quality}` must not clone exposure Vec");
        }
    }

    #[test]
    fn cache_bar_visibility_defaults_hidden_and_routes_independently() {
        let defaults = TimelineUi::default();
        assert_eq!(defaults.cache_mode, PlaybackCacheMode::Auto);
        assert_eq!(defaults.cache_bar_visibility, CacheBarVisibility::Hidden);
        assert_eq!(defaults.cache_auto_range, PlaybackCacheAutoRange::NearPlayhead);
        assert_eq!(defaults.cache_ram_limit_mb, 1024);

        for mode in [
            CacheBarVisibility::Hidden,
            CacheBarVisibility::AudioStudioOnly,
            CacheBarVisibility::TimelineAndAudioStudio,
        ] {
            let encoded = serde_json::to_string(&mode).expect("serialize CacheBarVisibility");
            let decoded: CacheBarVisibility = serde_json::from_str(&encoded).expect("deserialize CacheBarVisibility");
            assert_eq!(decoded, mode);
        }
    }

    #[test]
    fn high_step_hold_confirmation_is_once_per_session_and_cancel_reverts() {
        use egui_kittest::kittest::Queryable;

        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 32, "height": 32})).expect("new doc");
        app.run("timeline.create", json!({"duration": 24, "fps": 24.0})).expect("timeline");
        app.run("layer.videoLayers.newBlankVideoLayer", json!({})).expect("video layer");
        let lid = app.session.active().expect("doc").active_layer.expect("layer");

        // Values <= 100 apply immediately without opening any confirmation modal.
        request_or_run_step_hold(&mut app, "Timeline Step", 100, "animation.setStep", json!({ "step": 100 }));
        assert_eq!(app.session.active().unwrap().doc.timeline.as_ref().unwrap().step, 100);
        assert!(!app.ui.timeline.high_step_hold_confirmed);
        assert!(app.ui.timeline.pending_high_step_confirm.is_none());

        // First request > 100 queues confirmation without mutating the document.
        request_or_run_step_hold(&mut app, "Timeline Step", 300, "animation.setStep", json!({ "step": 300 }));
        assert_eq!(app.session.active().unwrap().doc.timeline.as_ref().unwrap().step, 100);
        assert!(app.ui.timeline.pending_high_step_confirm.is_some());

        let mut h = egui_kittest::Harness::builder().with_size(vec2(640.0, 420.0)).build_ui_state(
            |ui, app: &mut PhotocraftApp| {
                if ui.ctx().fonts(|f| f.families().contains(&egui::FontFamily::Name("medium".into()))) {
                    let t = Tokens::get(ui.ctx());
                    render_high_step_confirm_modal(app, ui.ctx(), &t);
                }
            },
            app,
        );
        PhotocraftApp::setup_context(&h.ctx, crate::theme::ThemeKind::ALL[0]);
        h.run_steps(3);

        // Cancel leaves high_step_hold_confirmed = false and keeps step at 100.
        h.get_by_label("Cancel").click();
        h.run_steps(3);
        assert!(!h.state().ui.timeline.high_step_hold_confirmed);
        assert!(h.state().ui.timeline.pending_high_step_confirm.is_none());
        assert_eq!(h.state().session.active().unwrap().doc.timeline.as_ref().unwrap().step, 100);

        // Requesting > 100 again prompts again; Confirm applies 300 and unlocks the rest of the session.
        request_or_run_step_hold(h.state_mut(), "Timeline Step", 300, "animation.setStep", json!({ "step": 300 }));
        assert!(h.state().ui.timeline.pending_high_step_confirm.is_some());
        h.run_steps(3);
        h.get_by_label("Confirm").click();
        h.run_steps(3);
        assert!(h.state().ui.timeline.high_step_hold_confirmed);
        assert!(h.state().ui.timeline.pending_high_step_confirm.is_none());
        assert_eq!(h.state().session.active().unwrap().doc.timeline.as_ref().unwrap().step, 300);

        // Subsequent values > 100 (up to 500) in Timeline or Anim FX apply immediately without prompting.
        request_or_run_step_hold(h.state_mut(), "Timeline Step", 500, "animation.setStep", json!({ "step": 500 }));
        assert!(h.state().ui.timeline.pending_high_step_confirm.is_none());
        assert_eq!(h.state().session.active().unwrap().doc.timeline.as_ref().unwrap().step, 500);

        request_or_run_step_hold(
            h.state_mut(),
            "Anim FX Timing Step",
            250,
            "animation.fx.set",
            json!({ "layer": lid.0, "timing": { "stepFrames": 250 }, "lineBoil": { "enabled": true, "holdFrames": 400 } }),
        );
        assert!(h.state().ui.timeline.pending_high_step_confirm.is_none());
        let fx = h.state().session.active().unwrap().doc.layer(lid).unwrap().anim_fx.as_deref().unwrap();
        assert_eq!(fx.timing.step_frames, 250);
        assert_eq!(fx.line_boil.hold_frames, 400);
    }

    #[test]
    fn light_table_slot_frames_falls_back_to_visible_unmuted_layer_and_respects_active_only_and_mute() {
        use photocraft_color::{ColorMode, PixelFormat, SampleType};
        use photocraft_doc::{Cel, CelId, Document, Layer, Surface, Timeline, VideoData};

        let mut doc = Document::new("lt-slots", photocraft_geom::Size::new(32, 32), ColorMode::Rgb, SampleType::U8);
        doc.timeline = Some(Timeline { fps: 12.0, duration: 3, current: 1, work_start: 0, work_end: 3, ..Default::default() });

        let mut lower = Layer::raster("LowerAnim", PixelFormat::RGBA8);
        lower.video = Some(VideoData::new(
            vec![Surface::new(PixelFormat::RGBA8), Surface::new(PixelFormat::RGBA8), Surface::new(PixelFormat::RGBA8)],
            12.0,
        ));
        let lower_id = lower.id;

        let mut upper_empty = Layer::raster("EmptyActiveAnim", PixelFormat::RGBA8);
        upper_empty.video = Some(VideoData::from_cels(vec![Cel::blank(PixelFormat::RGBA8)], vec![CelId::EMPTY; 3], 12.0));
        let upper_id = upper_empty.id;

        doc.layers.push(lower);
        doc.layers.push(upper_empty);

        let mut session = photocraft_engine::Session::new();
        session.open_document(doc, None);
        session.active_mut().expect("active doc").active_layer = Some(upper_id);
        let st = session.active().expect("active doc");

        let mut onion = OnionSkinSettings { active_layer_only: false, ..Default::default() };
        let slots = resolve_light_table_slot_frames(st, 1, &onion);
        assert_eq!(slots.before[0], Some(0));
        assert_eq!(slots.after[0], Some(2));

        onion.active_layer_only = true;
        let active_only_slots = resolve_light_table_slot_frames(st, 1, &onion);
        assert_eq!(active_only_slots.before, [None; 10]);
        assert_eq!(active_only_slots.after, [None; 10]);

        onion.active_layer_only = false;
        onion.muted_layers.insert(lower_id.0);
        let muted_slots = resolve_light_table_slot_frames(st, 1, &onion);
        assert_eq!(muted_slots.before, [None; 10]);
        assert_eq!(muted_slots.after, [None; 10]);
    }

    #[test]
    fn cel_kind_fills_are_distinct_across_all_themes() {
        let rgb_dist = |a: egui::Color32, b: egui::Color32| -> f32 {
            let dr = f32::from(a.r()) - f32::from(b.r());
            let dg = f32::from(a.g()) - f32::from(b.g());
            let db = f32::from(a.b()) - f32::from(b.b());
            (dr * dr + dg * dg + db * db).sqrt()
        };
        for theme in crate::theme::ThemeKind::ALL {
            let t = Tokens::for_kind(theme);
            let k = kind_fill(&t, CelKind::Key);
            let b = kind_fill(&t, CelKind::Breakdown);
            let i = kind_fill(&t, CelKind::InBetween);
            assert!(
                rgb_dist(k, b) >= 60.0,
                "Theme {:?}: Key vs Breakdown RGB distance too small ({})",
                theme,
                rgb_dist(k, b)
            );
            assert!(
                rgb_dist(k, i) >= 60.0,
                "Theme {:?}: Key vs InBetween RGB distance too small ({})",
                theme,
                rgb_dist(k, i)
            );
            assert!(
                rgb_dist(b, i) >= 60.0,
                "Theme {:?}: Breakdown vs InBetween RGB distance too small ({})",
                theme,
                rgb_dist(b, i)
            );
        }
    }
}
