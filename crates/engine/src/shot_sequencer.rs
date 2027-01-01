//! Multi-shot assembly engine core: `.pcseq` project format, FPS-normalized timeline & transition
//! evaluation, bounded Undo/Redo history, and background disk proxy cache rendering.

use std::cmp::Ordering;
use std::collections::{HashSet, VecDeque};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use photocraft_color::{ColorMode, PixelFormat, SampleType};
use photocraft_doc::{Cel, Document, LabelColor, Layer, Size, Timeline, VideoData};
use serde::{Deserialize, Serialize};

use crate::{EngineError, Result};

/// Current `.pcseq` schema version.
pub const PCSEQ_VERSION: u32 = 1;
/// Maximum allowed transition duration in output frames.
pub const MAX_TRANSITION_FRAMES: usize = 240;
/// Maximum allowed end hold frames per shot.
pub const MAX_HOLD_END: usize = 10_000;
/// Maximum allowed characters in a shot note.
pub const MAX_NOTE_CHARS: usize = 240;
/// Maximum bounded undo snapshots stored by [`SequencerHistory`].
pub const SEQUENCER_HISTORY_CAP: usize = 64;
/// Maximum proxy preview bounding box width.
pub const PROXY_MAX_W: u32 = 640;
/// Maximum proxy preview bounding box height.
pub const PROXY_MAX_H: u32 = 360;
/// Card thumbnail width written as `thumb.jpg`.
pub const THUMB_W: u32 = 160;
/// Card thumbnail height written as `thumb.jpg`.
pub const THUMB_H: u32 = 90;

fn default_version() -> u32 {
    PCSEQ_VERSION
}

fn default_output_width() -> u32 {
    1920
}

fn default_output_height() -> u32 {
    1080
}

fn default_fps() -> f32 {
    24.0
}

fn default_one_u64() -> u64 {
    1
}

fn default_one_usize() -> usize {
    1
}

fn default_one_f32() -> f32 {
    1.0
}

fn default_true() -> bool {
    true
}

/// Outgoing transition between a shot and the next enabled shot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum ShotTransition {
    #[default]
    Cut,
    CrossDissolve { frames: usize },
    FadeToBlack { frames: usize },
    FadeToWhite { frames: usize },
}

impl ShotTransition {
    /// Transition duration in output frames (`0` for [`Self::Cut`]).
    pub fn frames(self) -> usize {
        match self {
            Self::Cut => 0,
            Self::CrossDissolve { frames } | Self::FadeToBlack { frames } | Self::FadeToWhite { frames } => frames,
        }
    }

    /// Returns `true` when this transition is a hard cut.
    pub fn is_cut(self) -> bool {
        matches!(self, Self::Cut)
    }

    /// Human-readable display label.
    pub fn label(self) -> &'static str {
        match self {
            Self::Cut => "Cut",
            Self::CrossDissolve { .. } => "Cross Dissolve",
            Self::FadeToBlack { .. } => "Fade to Black",
            Self::FadeToWhite { .. } => "Fade to White",
        }
    }

    /// Compact junction badge text shown between storyboard cards.
    pub fn short_badge(self) -> String {
        match self {
            Self::Cut => "Cut".into(),
            Self::CrossDissolve { frames } => format!("Diss {frames}f"),
            Self::FadeToBlack { frames } => format!("FadeB {frames}f"),
            Self::FadeToWhite { frames } => format!("FadeW {frames}f"),
        }
    }

    /// Clamps transition frames into `0..=MAX_TRANSITION_FRAMES`.
    pub fn sanitized(self) -> Self {
        match self {
            Self::Cut => Self::Cut,
            Self::CrossDissolve { frames } => Self::CrossDissolve { frames: frames.min(MAX_TRANSITION_FRAMES) },
            Self::FadeToBlack { frames } => Self::FadeToBlack { frames: frames.min(MAX_TRANSITION_FRAMES) },
            Self::FadeToWhite { frames } => Self::FadeToWhite { frames: frames.min(MAX_TRANSITION_FRAMES) },
        }
    }

    /// Updates frame count while preserving transition kind (no-op for [`Self::Cut`]).
    pub fn with_frames(self, frames: usize) -> Self {
        let clamped = frames.clamp(1, MAX_TRANSITION_FRAMES);
        match self {
            Self::Cut => Self::Cut,
            Self::CrossDissolve { .. } => Self::CrossDissolve { frames: clamped },
            Self::FadeToBlack { .. } => Self::FadeToBlack { frames: clamped },
            Self::FadeToWhite { .. } => Self::FadeToWhite { frames: clamped },
        }
    }

    /// Cycles Cut -> CrossDissolve(8f) -> FadeToBlack(6f) -> FadeToWhite(6f) -> Cut.
    pub fn next_cycle(self) -> Self {
        match self {
            Self::Cut => Self::CrossDissolve { frames: 8 },
            Self::CrossDissolve { .. } => Self::FadeToBlack { frames: 6 },
            Self::FadeToBlack { .. } => Self::FadeToWhite { frames: 6 },
            Self::FadeToWhite { .. } => Self::Cut,
        }
    }
}

/// Optional master audio track specification persisted in `.pcseq` for schema stability.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct MasterAudioSpec {
    pub path: String,
    pub offset_sec: f64,
    #[serde(default = "default_one_f32")]
    pub gain: f32,
    pub muted: bool,
}

impl Default for MasterAudioSpec {
    fn default() -> Self {
        Self {
            path: String::new(),
            offset_sec: 0.0,
            gain: 1.0,
            muted: false,
        }
    }
}

/// One `.pcraft` shot entry in a [`ShotSequenceProject`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ShotClip {
    pub id: u64,
    pub path: String,
    pub name: String,
    #[serde(default = "default_one_usize")]
    pub source_frames: usize,
    #[serde(default = "default_fps")]
    pub source_fps: f32,
    #[serde(default = "default_output_width")]
    pub source_width: u32,
    #[serde(default = "default_output_height")]
    pub source_height: u32,
    pub trim_in: usize,
    #[serde(default = "default_one_usize")]
    pub trim_out: usize,
    pub hold_end: usize,
    #[serde(default = "default_true")]
    pub enabled: bool,
    pub label_color: LabelColor,
    pub note: String,
    pub transition_out: ShotTransition,
    pub audio_muted: bool,
    #[serde(default = "default_one_f32")]
    pub audio_gain: f32,
}

impl Default for ShotClip {
    fn default() -> Self {
        Self {
            id: 0,
            path: String::new(),
            name: String::new(),
            source_frames: 1,
            source_fps: 24.0,
            source_width: 1920,
            source_height: 1080,
            trim_in: 0,
            trim_out: 1,
            hold_end: 0,
            enabled: true,
            label_color: LabelColor::None,
            note: String::new(),
            transition_out: ShotTransition::Cut,
            audio_muted: false,
            audio_gain: 1.0,
        }
    }
}

impl ShotClip {
    /// Creates a new shot entry with default untrimmed bounds for `path`.
    pub fn from_path(id: u64, path: &Path, source_frames: usize, source_fps: f32, source_width: u32, source_height: u32) -> Self {
        let name = path
            .file_stem()
            .or_else(|| path.file_name())
            .map(|s| s.to_string_lossy().into_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("Shot_{id:02}"));
        let frames = source_frames.clamp(1, photocraft_doc::video::MAX_FRAMES);
        let mut clip = Self {
            id,
            path: normalize_slashes(&path.to_string_lossy()),
            name,
            source_frames: frames,
            source_fps,
            source_width: source_width.max(1),
            source_height: source_height.max(1),
            trim_in: 0,
            trim_out: frames,
            ..Self::default()
        };
        clip.sanitize();
        clip
    }

    /// Clamps every field of this shot into safe invariants.
    pub fn sanitize(&mut self) {
        self.source_frames = self.source_frames.clamp(1, photocraft_doc::video::MAX_FRAMES);
        self.source_fps = if self.source_fps.is_finite() { self.source_fps.clamp(1.0, 120.0) } else { 24.0 };
        self.source_width = self.source_width.clamp(1, 300_000);
        self.source_height = self.source_height.clamp(1, 300_000);
        self.trim_in = self.trim_in.min(self.source_frames.saturating_sub(1));
        self.trim_out = self.trim_out.clamp(self.trim_in.saturating_add(1), self.source_frames);
        self.hold_end = self.hold_end.min(MAX_HOLD_END);
        self.transition_out = self.transition_out.sanitized();
        if self.note.chars().count() > MAX_NOTE_CHARS {
            self.note = self.note.chars().take(MAX_NOTE_CHARS).collect();
        }
        self.audio_gain = if self.audio_gain.is_finite() { self.audio_gain.clamp(0.0, 2.0) } else { 1.0 };
    }

    /// Updates probed source metadata, adjusting trim bounds only when untrimmed or out of range.
    pub fn apply_probed_metadata(&mut self, source_frames: usize, source_fps: f32, source_width: u32, source_height: u32) {
        let was_full = self.trim_in == 0 && self.trim_out >= self.source_frames;
        self.source_frames = source_frames.clamp(1, photocraft_doc::video::MAX_FRAMES);
        self.source_fps = if source_fps.is_finite() { source_fps.clamp(1.0, 120.0) } else { 24.0 };
        self.source_width = source_width.clamp(1, 300_000);
        self.source_height = source_height.clamp(1, 300_000);
        if was_full {
            self.trim_in = 0;
            self.trim_out = self.source_frames;
        }
        self.sanitize();
    }
}

/// Serializable `.pcseq` multi-shot sequence assembly project.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ShotSequenceProject {
    #[serde(default = "default_version")]
    pub version: u32,
    #[serde(default = "default_output_width")]
    pub output_width: u32,
    #[serde(default = "default_output_height")]
    pub output_height: u32,
    #[serde(default = "default_fps")]
    pub output_fps: f32,
    #[serde(default = "default_one_u64")]
    pub next_clip_id: u64,
    pub shots: Vec<ShotClip>,
    pub master_audio: Option<MasterAudioSpec>,
}

impl Default for ShotSequenceProject {
    fn default() -> Self {
        Self {
            version: PCSEQ_VERSION,
            output_width: 1920,
            output_height: 1080,
            output_fps: 24.0,
            next_clip_id: 1,
            shots: Vec::new(),
            master_audio: None,
        }
    }
}

impl ShotSequenceProject {
    /// Allocates a unique non-zero clip id.
    pub fn alloc_clip_id(&mut self) -> u64 {
        let mut id = self.next_clip_id.max(1);
        while self.shots.iter().any(|s| s.id == id) {
            id = id.saturating_add(1);
        }
        self.next_clip_id = id.saturating_add(1);
        id
    }

    /// Clamps output settings, sanitizes all shots, and enforces unique non-zero clip ids.
    pub fn sanitize(&mut self) {
        self.version = PCSEQ_VERSION;
        self.output_width = self.output_width.clamp(16, 8192);
        self.output_height = self.output_height.clamp(16, 8192);
        self.output_fps = if self.output_fps.is_finite() { self.output_fps.clamp(1.0, 120.0) } else { 24.0 };
        if let Some(audio) = &mut self.master_audio {
            if !audio.offset_sec.is_finite() {
                audio.offset_sec = 0.0;
            }
            audio.gain = if audio.gain.is_finite() { audio.gain.clamp(0.0, 2.0) } else { 1.0 };
        }
        let mut used = HashSet::with_capacity(self.shots.len());
        let mut max_id = 0u64;
        for shot in &mut self.shots {
            shot.sanitize();
            if shot.id == 0 || !used.insert(shot.id) {
                let mut candidate = max_id.saturating_add(1).max(self.next_clip_id).max(1);
                while !used.insert(candidate) {
                    candidate = candidate.saturating_add(1);
                }
                shot.id = candidate;
            }
            max_id = max_id.max(shot.id);
        }
        self.next_clip_id = max_id.saturating_add(1).max(self.next_clip_id).max(1);
    }

    /// Resolves a stored shot path relative to `seq_path`'s parent directory when relative.
    pub fn resolve_shot_path(&self, seq_path: Option<&Path>, shot_path: &str) -> PathBuf {
        let raw = PathBuf::from(shot_path);
        if raw.is_absolute() {
            return normalize_lexical_path(&raw);
        }
        if let Some(parent) = seq_path.and_then(Path::parent)
            && !parent.as_os_str().is_empty()
        {
            return normalize_lexical_path(&parent.join(raw));
        }
        normalize_lexical_path(&raw)
    }

    /// Saves this sequence to `seq_path` as pretty JSON atomically, storing shot paths relative
    /// to `seq_path.parent()` with forward slashes whenever possible.
    pub fn save_to_path(&self, seq_path: &Path) -> Result<()> {
        let mut to_save = self.clone();
        to_save.sanitize();
        let base_dir = seq_path.parent().filter(|p| !p.as_os_str().is_empty());
        if let Some(base) = base_dir {
            for shot in &mut to_save.shots {
                let abs = self.resolve_shot_path(Some(seq_path), &shot.path);
                shot.path = store_shot_path(Some(base), &abs);
            }
            if let Some(audio) = &mut to_save.master_audio
                && !audio.path.is_empty()
            {
                let abs = self.resolve_shot_path(Some(seq_path), &audio.path);
                audio.path = store_shot_path(Some(base), &abs);
            }
        }
        let json = serde_json::to_string_pretty(&to_save).map_err(|e| EngineError::Other(format!("failed to serialize .pcseq: {e}")))?;
        atomic_write_bytes(seq_path, json.as_bytes())
    }

    /// Reads and validates a `.pcseq` JSON file from `seq_path`.
    pub fn load_from_path(seq_path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(seq_path).map_err(|e| EngineError::Other(format!("failed to read {}: {e}", seq_path.display())))?;
        let mut project: Self = serde_json::from_str(&raw).map_err(|e| EngineError::Other(format!("invalid .pcseq file: {e}")))?;
        if project.version > PCSEQ_VERSION {
            return Err(EngineError::Other(format!(
                "unsupported .pcseq version {} (max supported is {PCSEQ_VERSION})",
                project.version
            )));
        }
        project.sanitize();
        Ok(project)
    }

    /// Relinks `shot_id` to `new_abs_path` and automatically relinks any other missing shots whose
    /// filename exists in `new_abs_path.parent()`. Returns the total count of shots relinked.
    pub fn relink_shot_and_siblings(&mut self, seq_path: Option<&Path>, shot_id: u64, new_abs_path: &Path) -> usize {
        let Some(target_idx) = self.shots.iter().position(|s| s.id == shot_id) else {
            return 0;
        };
        let base_dir = seq_path.and_then(Path::parent).filter(|p| !p.as_os_str().is_empty());
        let mut relinked = 1usize;
        if let Some(target) = self.shots.get_mut(target_idx) {
            target.path = store_shot_path(base_dir, new_abs_path);
        }
        let Some(folder) = new_abs_path.parent().filter(|p| !p.as_os_str().is_empty()) else {
            return relinked;
        };
        let mut updates: Vec<(usize, String)> = Vec::new();
        for (idx, shot) in self.shots.iter().enumerate() {
            if idx == target_idx {
                continue;
            }
            let current_abs = self.resolve_shot_path(seq_path, &shot.path);
            if current_abs.is_file() {
                continue;
            }
            let Some(file_name) = path_file_name_str(&shot.path) else {
                continue;
            };
            let candidate = folder.join(file_name);
            if candidate.is_file() {
                updates.push((idx, store_shot_path(base_dir, &candidate)));
            }
        }
        for (idx, new_stored) in updates {
            if let Some(shot) = self.shots.get_mut(idx) {
                shot.path = new_stored;
                relinked += 1;
            }
        }
        relinked
    }
}

/// Bounded Undo / Redo history stack for [`ShotSequenceProject`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SequencerHistory {
    past: VecDeque<ShotSequenceProject>,
    future: Vec<ShotSequenceProject>,
    pub revision: u64,
    pub saved_revision: u64,
    last_coalesce_tag: Option<String>,
}

impl SequencerHistory {
    /// Creates an empty clean history.
    pub fn new() -> Self {
        Self::default()
    }

    /// Records the project state immediately preceding an edit.
    pub fn record_edit(&mut self, before: ShotSequenceProject) {
        if self.past.len() >= SEQUENCER_HISTORY_CAP {
            self.past.pop_front();
        }
        self.past.push_back(before);
        self.future.clear();
        self.last_coalesce_tag = None;
        self.revision = self.revision.saturating_add(1);
    }

    /// Records a coalesced edit keyed by `tag`: consecutive edits sharing the same `tag`
    /// advance `revision` without pushing redundant snapshots onto `past`.
    pub fn record_edit_coalesced(&mut self, tag: &str, before: ShotSequenceProject) {
        if self.last_coalesce_tag.as_deref() == Some(tag) && !self.past.is_empty() {
            self.future.clear();
            self.revision = self.revision.saturating_add(1);
            return;
        }
        if self.past.len() >= SEQUENCER_HISTORY_CAP {
            self.past.pop_front();
        }
        self.past.push_back(before);
        self.future.clear();
        self.last_coalesce_tag = Some(tag.to_string());
        self.revision = self.revision.saturating_add(1);
    }

    /// Steps backward one edit, returning `true` if state changed.
    pub fn undo(&mut self, current: &mut ShotSequenceProject) -> bool {
        let Some(prev) = self.past.pop_back() else {
            return false;
        };
        let cur = std::mem::replace(current, prev);
        self.future.push(cur);
        self.last_coalesce_tag = None;
        self.revision = self.revision.saturating_add(1);
        true
    }

    /// Steps forward one edit, returning `true` if state changed.
    pub fn redo(&mut self, current: &mut ShotSequenceProject) -> bool {
        let Some(next) = self.future.pop() else {
            return false;
        };
        if self.past.len() >= SEQUENCER_HISTORY_CAP {
            self.past.pop_front();
        }
        let cur = std::mem::replace(current, next);
        self.past.push_back(cur);
        self.last_coalesce_tag = None;
        self.revision = self.revision.saturating_add(1);
        true
    }

    pub fn can_undo(&self) -> bool {
        !self.past.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.future.is_empty()
    }

    pub fn is_dirty(&self) -> bool {
        self.revision != self.saved_revision
    }

    pub fn mark_saved(&mut self) {
        self.saved_revision = self.revision;
    }

    pub fn clear(&mut self) {
        self.past.clear();
        self.future.clear();
        self.last_coalesce_tag = None;
        self.revision = 0;
        self.saved_revision = 0;
    }
}

/// ASCII case-insensitive natural numeric path sorting (`Shot_2.pcraft` before `Shot_10.pcraft`).
pub fn natural_sort_paths(paths: &mut [PathBuf]) {
    paths.sort_by(|a, b| {
        let sa = a.to_string_lossy();
        let sb = b.to_string_lossy();
        natural_cmp_ascii(&sa, &sb)
    });
}

/// ASCII case-insensitive natural numeric string comparator.
pub fn natural_cmp_ascii(a: &str, b: &str) -> Ordering {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    let (mut i, mut j) = (0usize, 0usize);
    while i < ab.len() && j < bb.len() {
        let ca = ab[i];
        let cb = bb[j];
        if ca.is_ascii_digit() && cb.is_ascii_digit() {
            let (i0, j0) = (i, j);
            while i < ab.len() && ab[i].is_ascii_digit() {
                i += 1;
            }
            while j < bb.len() && bb[j].is_ascii_digit() {
                j += 1;
            }
            let num_a = trim_leading_zeros(&ab[i0..i]);
            let num_b = trim_leading_zeros(&bb[j0..j]);
            match num_a.len().cmp(&num_b.len()).then_with(|| num_a.cmp(num_b)) {
                Ordering::Equal => continue,
                ord => return ord,
            }
        }
        let la = ca.to_ascii_lowercase();
        let lb = cb.to_ascii_lowercase();
        match la.cmp(&lb) {
            Ordering::Equal => {
                i += 1;
                j += 1;
            }
            ord => return ord,
        }
    }
    ab.len().cmp(&bb.len()).then_with(|| a.cmp(b))
}

fn trim_leading_zeros(digits: &[u8]) -> &[u8] {
    let first_nz = digits.iter().position(|&b| b != b'0').unwrap_or(digits.len());
    &digits[first_nz..]
}

fn normalize_slashes(s: &str) -> String {
    s.replace('\\', "/")
}

fn path_file_name_str(path: &str) -> Option<&str> {
    path.rsplit(['/', '\\']).find(|seg| !seg.is_empty())
}

fn normalize_lexical_path(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    out.push(comp.as_os_str());
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn make_relative_path(base_dir: &Path, target: &Path) -> Option<PathBuf> {
    let base_norm = normalize_lexical_path(base_dir);
    let target_norm = normalize_lexical_path(target);
    let base_comps: Vec<Component<'_>> = base_norm.components().collect();
    let target_comps: Vec<Component<'_>> = target_norm.components().collect();
    let (Some(b0), Some(t0)) = (base_comps.first(), target_comps.first()) else {
        return None;
    };
    if !components_equal_path(b0, t0) {
        return None;
    }
    let mut common = 0usize;
    while common < base_comps.len()
        && common < target_comps.len()
        && components_equal_path(&base_comps[common], &target_comps[common])
    {
        common += 1;
    }
    let mut rel = PathBuf::new();
    for _ in common..base_comps.len() {
        rel.push("..");
    }
    for comp in &target_comps[common..] {
        rel.push(comp.as_os_str());
    }
    Some(rel)
}

fn components_equal_path(a: &Component<'_>, b: &Component<'_>) -> bool {
    if cfg!(windows) {
        a.as_os_str().to_string_lossy().eq_ignore_ascii_case(&b.as_os_str().to_string_lossy())
    } else {
        a == b
    }
}

fn store_shot_path(base_dir: Option<&Path>, abs_path: &Path) -> String {
    if let Some(base) = base_dir
        && let Some(rel) = make_relative_path(base, abs_path)
    {
        return normalize_slashes(&rel.to_string_lossy());
    }
    normalize_slashes(&normalize_lexical_path(abs_path).to_string_lossy())
}

pub(crate) fn atomic_write_bytes(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| EngineError::Other(format!("failed to create directory {}: {e}", parent.display())))?;
    }
    let file_name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "file".into());
    let tmp = path.with_file_name(format!(".{file_name}.tmp.{}", std::process::id()));
    std::fs::write(&tmp, bytes).map_err(|e| EngineError::Other(format!("failed to write {}: {e}", tmp.display())))?;
    if let Err(rename_err) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        std::fs::write(path, bytes)
            .map_err(|e| EngineError::Other(format!("failed to save {} ({rename_err}; fallback: {e})", path.display())))?;
    }
    Ok(())
}

// ---------- FPS-Normalized Timeline & Transition Evaluator ----------

/// Output frame count for the active (non-held) portion of `shot` at `output_fps`.
pub fn shot_active_out_frames(shot: &ShotClip, output_fps: f32) -> usize {
    let trimmed_src = shot.trim_out.saturating_sub(shot.trim_in).max(1);
    let out_fps = if output_fps.is_finite() { output_fps.clamp(1.0, 120.0) } else { 24.0 };
    let src_fps = if shot.source_fps.is_finite() { shot.source_fps.max(1e-3) } else { 24.0 };
    ((trimmed_src as f64) * f64::from(out_fps) / f64::from(src_fps)).round().max(1.0) as usize
}

/// Total output frame count for `shot` (active duration plus `hold_end`).
pub fn shot_total_out_frames(shot: &ShotClip, output_fps: f32) -> usize {
    shot_active_out_frames(shot, output_fps).saturating_add(shot.hold_end.min(MAX_HOLD_END))
}

/// Maps a shot-local output frame index `local_out` to its 0-based source `.pcraft` frame index.
pub fn map_local_out_to_source(shot: &ShotClip, output_fps: f32, local_out: usize) -> usize {
    let active_out = shot_active_out_frames(shot, output_fps);
    let last_src = shot.trim_out.saturating_sub(1).max(shot.trim_in);
    if local_out >= active_out {
        return last_src;
    }
    let out_fps = if output_fps.is_finite() { output_fps.clamp(1.0, 120.0) } else { 24.0 };
    let src_fps = if shot.source_fps.is_finite() { shot.source_fps.max(1e-3) } else { 24.0 };
    let offset = ((local_out as f64) * f64::from(src_fps) / f64::from(out_fps)).floor().max(0.0) as usize;
    shot.trim_in.saturating_add(offset).clamp(shot.trim_in, last_src)
}

/// Output timeline span of one enabled shot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShotOutputSpan {
    pub shot_idx: usize,
    pub clip_id: u64,
    pub start_out: usize,
    pub end_out: usize,
    pub overlap_in: usize,
    pub overlap_out: usize,
}

/// Fade target color for [`ShotTransition::FadeToBlack`] / [`ShotTransition::FadeToWhite`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FadeKind {
    Black,
    White,
}

/// Evaluated sequence frame recipe at one output frame index.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SequenceFrameEval {
    Empty,
    Single {
        shot_idx: usize,
        source_frame: usize,
        fade: Option<(FadeKind, f32)>,
    },
    Dissolve {
        shot_a: usize,
        src_a: usize,
        shot_b: usize,
        src_b: usize,
        mix: f32,
    },
}

/// Computes the ordered output timeline spans for all enabled shots in `project`.
pub fn compute_shot_spans(project: &ShotSequenceProject) -> Vec<ShotOutputSpan> {
    let mut spans: Vec<ShotOutputSpan> = Vec::new();
    for (shot_idx, shot) in project.shots.iter().enumerate() {
        if !shot.enabled {
            continue;
        }
        let len_b = shot_total_out_frames(shot, project.output_fps);
        if let Some(prev) = spans.last_mut() {
            let prev_shot = project.shots.get(prev.shot_idx);
            let len_a = prev.end_out.saturating_sub(prev.start_out);
            let ov = match prev_shot.map(|s| s.transition_out) {
                Some(ShotTransition::CrossDissolve { frames: d }) => d.min(MAX_TRANSITION_FRAMES).min(len_a / 2).min(len_b / 2),
                _ => 0,
            };
            prev.overlap_out = ov;
            let start_out = prev.end_out.saturating_sub(ov);
            let end_out = start_out.saturating_add(len_b);
            spans.push(ShotOutputSpan {
                shot_idx,
                clip_id: shot.id,
                start_out,
                end_out,
                overlap_in: ov,
                overlap_out: 0,
            });
        } else {
            spans.push(ShotOutputSpan {
                shot_idx,
                clip_id: shot.id,
                start_out: 0,
                end_out: len_b,
                overlap_in: 0,
                overlap_out: 0,
            });
        }
    }
    spans
}

/// Total sequence duration in output frames across all enabled shots.
pub fn total_output_frames(project: &ShotSequenceProject) -> usize {
    compute_shot_spans(project).last().map_or(0, |s| s.end_out)
}

fn fade_spec(tr: ShotTransition) -> Option<(FadeKind, usize)> {
    match tr {
        ShotTransition::FadeToBlack { frames } if frames > 0 => Some((FadeKind::Black, frames.min(MAX_TRANSITION_FRAMES))),
        ShotTransition::FadeToWhite { frames } if frames > 0 => Some((FadeKind::White, frames.min(MAX_TRANSITION_FRAMES))),
        _ => None,
    }
}

fn eval_span_fade(project: &ShotSequenceProject, spans: &[ShotOutputSpan], span_pos: usize, local_out: usize, len: usize) -> Option<(FadeKind, f32)> {
    let mut best: Option<(FadeKind, f32)> = None;
    let cur_shot = project.shots.get(spans[span_pos].shot_idx)?;
    if let Some((kind, d)) = fade_spec(cur_shot.transition_out) {
        let half = (d / 2).min(len);
        if half > 0 && local_out >= len.saturating_sub(half) {
            let k = local_out.saturating_sub(len.saturating_sub(half));
            let amt = ((k + 1) as f32 / half as f32).clamp(0.0, 1.0);
            best = Some((kind, amt));
        }
    }
    if span_pos > 0
        && let Some(prev_shot) = project.shots.get(spans[span_pos - 1].shot_idx)
        && let Some((kind, d)) = fade_spec(prev_shot.transition_out)
    {
        let in_half = d.saturating_sub(d / 2).min(len);
        if in_half > 0 && local_out < in_half {
            let amt = ((in_half - local_out) as f32 / in_half as f32).clamp(0.0, 1.0);
            if best.is_none_or(|(_, cur_amt)| amt > cur_amt) {
                best = Some((kind, amt));
            }
        }
    }
    best
}

/// Evaluates which shot(s), source frame(s), and transition blend apply at `out_frame`.
pub fn evaluate_sequence_frame(project: &ShotSequenceProject, out_frame: usize) -> SequenceFrameEval {
    let spans = compute_shot_spans(project);
    if spans.is_empty() || spans.last().is_none_or(|s| out_frame >= s.end_out) {
        return SequenceFrameEval::Empty;
    }
    for pair in spans.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        if a.overlap_out > 0 && (b.start_out..a.end_out).contains(&out_frame) {
            let (Some(shot_a), Some(shot_b)) = (project.shots.get(a.shot_idx), project.shots.get(b.shot_idx)) else {
                return SequenceFrameEval::Empty;
            };
            let pos = out_frame.saturating_sub(b.start_out);
            let mix = ((pos + 1) as f32 / (a.overlap_out + 1) as f32).clamp(0.0, 1.0);
            let src_a = map_local_out_to_source(shot_a, project.output_fps, out_frame.saturating_sub(a.start_out));
            let src_b = map_local_out_to_source(shot_b, project.output_fps, out_frame.saturating_sub(b.start_out));
            return SequenceFrameEval::Dissolve {
                shot_a: a.shot_idx,
                src_a,
                shot_b: b.shot_idx,
                src_b,
                mix,
            };
        }
    }
    for (idx, span) in spans.iter().enumerate() {
        if (span.start_out..span.end_out).contains(&out_frame) {
            let Some(shot) = project.shots.get(span.shot_idx) else {
                return SequenceFrameEval::Empty;
            };
            let local_out = out_frame.saturating_sub(span.start_out);
            let len = span.end_out.saturating_sub(span.start_out);
            let source_frame = map_local_out_to_source(shot, project.output_fps, local_out);
            let fade = eval_span_fade(project, &spans, idx, local_out, len);
            return SequenceFrameEval::Single {
                shot_idx: span.shot_idx,
                source_frame,
                fade,
            };
        }
    }
    SequenceFrameEval::Empty
}

/// Formats `frame` at `fps` as `MM:SS.FF`.
pub fn format_timecode(frame: usize, fps: f32) -> String {
    let fps_int = if fps.is_finite() { fps.round().clamp(1.0, 120.0) as usize } else { 24 };
    let total_secs = frame / fps_int;
    let ff = frame % fps_int;
    let mins = total_secs / 60;
    let secs = total_secs % 60;
    format!("{mins:02}:{secs:02}.{ff:02}")
}

/// Fast CPU RGBA8 transition blender for `<= 640x360` preview frames.
pub fn blend_transition_rgba8(frame_a: &[u8], frame_b: Option<&[u8]>, eval: SequenceFrameEval) -> Vec<u8> {
    match eval {
        SequenceFrameEval::Empty => Vec::new(),
        SequenceFrameEval::Single { fade: None, .. } => frame_a.to_vec(),
        SequenceFrameEval::Single { fade: Some((kind, amount)), .. } => {
            let target = match kind {
                FadeKind::Black => 0.0f32,
                FadeKind::White => 255.0f32,
            };
            let a = amount.clamp(0.0, 1.0);
            let inv = 1.0 - a;
            let mut out = Vec::with_capacity(frame_a.len());
            for &[r, g, b, alpha] in frame_a.as_chunks::<4>().0 {
                out.push((f32::from(r) * inv + target * a + 0.5) as u8);
                out.push((f32::from(g) * inv + target * a + 0.5) as u8);
                out.push((f32::from(b) * inv + target * a + 0.5) as u8);
                out.push(alpha);
            }
            out
        }
        SequenceFrameEval::Dissolve { mix, .. } => {
            let Some(fb) = frame_b.filter(|b| b.len() == frame_a.len()) else {
                return frame_a.to_vec();
            };
            let m = mix.clamp(0.0, 1.0);
            let inv = 1.0 - m;
            let mut out = Vec::with_capacity(frame_a.len());
            for (&[r0, g0, b0, a0], &[r1, g1, b1, a1]) in frame_a.as_chunks::<4>().0.iter().zip(fb.as_chunks::<4>().0.iter()) {
                out.push((f32::from(r0) * inv + f32::from(r1) * m + 0.5) as u8);
                out.push((f32::from(g0) * inv + f32::from(g1) * m + 0.5) as u8);
                out.push((f32::from(b0) * inv + f32::from(b1) * m + 0.5) as u8);
                out.push((f32::from(a0) * inv + f32::from(a1) * m + 0.5) as u8);
            }
            out
        }
    }
}

/// Computes even proxy dimensions fitting `(output_width, output_height)` inside `640x360`
/// preserving aspect ratio with minimum `64x36`.
pub fn compute_proxy_dims(output_width: u32, output_height: u32) -> (u32, u32) {
    let ow = output_width.max(1) as f64;
    let oh = output_height.max(1) as f64;
    let scale = (f64::from(PROXY_MAX_W) / ow).min(f64::from(PROXY_MAX_H) / oh).min(1.0);
    let raw_w = ((ow * scale).round() as u32).clamp(64, PROXY_MAX_W);
    let raw_h = ((oh * scale).round() as u32).clamp(36, PROXY_MAX_H);
    let even_w = (raw_w & !1).max(64);
    let even_h = (raw_h & !1).max(36);
    (even_w, even_h)
}

/// File modification fingerprint used to invalidate disk proxies cleanly.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ShotFileFingerprint {
    pub mtime_secs: u64,
    pub mtime_nanos: u32,
    pub file_len: u64,
}

/// Current proxy cache build state for one shot clip.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ShotProxyStatus {
    Missing,
    Modified,
    Queued,
    Building { done: usize, total: usize },
    UpToDate { cache_dir: PathBuf, proxy_w: u32, proxy_h: u32 },
    Error(String),
}

/// Events streamed back from [`SequencerProxyManager`]'s background worker thread.
#[derive(Clone, Debug, PartialEq)]
pub enum ShotProxyEvent {
    Probed {
        clip_id: u64,
        source_frames: usize,
        source_fps: f32,
        source_width: u32,
        source_height: u32,
        has_audio: bool,
        audio: Option<Arc<photocraft_doc::AudioTimeline>>,
    },
    Progress {
        clip_id: u64,
        done: usize,
        total: usize,
    },
    Ready {
        clip_id: u64,
        cache_dir: PathBuf,
        proxy_w: u32,
        proxy_h: u32,
    },
    Error {
        clip_id: u64,
        message: String,
    },
}

/// Creates and saves a fresh `.pcraft` file with a blank video layer and `Timeline::new(duration, fps)`.
pub fn create_blank_shot_file(path: &Path, width: u32, height: u32, fps: f32, duration: usize) -> Result<()> {
    let w = width.clamp(16, 8192);
    let h = height.clamp(16, 8192);
    let clean_fps = if fps.is_finite() { fps.clamp(1.0, 120.0) } else { 24.0 };
    let clean_dur = duration.clamp(1, photocraft_doc::video::MAX_FRAMES);
    let doc_name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "Shot.pcraft".into());
    let mut doc = Document::new(doc_name, Size::new(w, h), ColorMode::Rgb, SampleType::U8);
    let fmt = PixelFormat::RGBA8;
    let video = VideoData::from_cels(vec![Cel::blank(fmt)], vec![VideoData::EMPTY; clean_dur], clean_fps);
    let mut layer = Layer::raster("Video Layer 1", fmt);
    layer.video = Some(video);
    doc.layers.push(layer);
    doc.timeline = Some(Timeline::new(clean_dur, clean_fps));
    crate::video_cmds::sync(&mut doc);
    let bytes = photocraft_format::save_to_bytes(&doc, &photocraft_format::SaveOptions::default())
        .map_err(|e| EngineError::Other(format!("failed to encode .pcraft: {e}")))?;
    atomic_write_bytes(path, &bytes)
}

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use std::collections::HashMap;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::sync::mpsc::{self, Receiver, Sender};
    use std::thread::JoinHandle;
    use std::time::UNIX_EPOCH;

    use photocraft_codecs::{ChannelLayout, DecodeOptions, EncodeOptions, Format, Image, SampleType as CodecSample};
    use photocraft_compose::Buffer;
    use photocraft_doc::AudioTimeline;
    use serde::{Deserialize, Serialize};

    use super::{
        ShotFileFingerprint, ShotProxyEvent, THUMB_H, THUMB_W, atomic_write_bytes,
    };

    const JPEG_QUALITY: u8 = 85;
    const THUMB_QUALITY: u8 = 80;
    const STAMP_CACHE_CAP: usize = 256;
    const AUDIO_CACHE_CAP: usize = 32;

    #[derive(Clone, Debug, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct ProxyMeta {
        complete: bool,
        fingerprint: ShotFileFingerprint,
        proxy_w: u32,
        proxy_h: u32,
        source_frames: usize,
        source_fps: f32,
        source_width: u32,
        source_height: u32,
        #[serde(default)]
        has_audio: bool,
    }

    struct ProxyJob {
        clip_id: u64,
        abs_path: PathBuf,
        fingerprint: ShotFileFingerprint,
        proxy_w: u32,
        proxy_h: u32,
        need_audio: bool,
    }

    enum WorkerMsg {
        Build(ProxyJob),
        Shutdown,
    }

    /// Lazily loads only the [`AudioTimeline`] from a `.pcraft` shot file, returning `None`
    /// if the file cannot be read or contains no audio tracks/clips.
    pub fn load_shot_audio_from_pcraft(abs_path: &Path) -> Option<Arc<AudioTimeline>> {
        let doc = photocraft_format::load_path(abs_path).ok()?;
        doc.audio.filter(|a| !a.is_empty()).map(Arc::new)
    }

    /// Root temporary folder holding per-shot JPEG proxy caches.
    pub fn proxy_cache_root() -> PathBuf {
        std::env::temp_dir().join("photocraft_seq_cache")
    }

    /// Reads file modification timestamp and byte length via `std::fs::metadata`.
    pub fn stat_shot_file(path: &Path) -> Option<ShotFileFingerprint> {
        let meta = std::fs::metadata(path).ok()?;
        if !meta.is_file() {
            return None;
        }
        let dur = meta.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).unwrap_or_default();
        Some(ShotFileFingerprint {
            mtime_secs: dur.as_secs(),
            mtime_nanos: dur.subsec_nanos(),
            file_len: meta.len(),
        })
    }

    /// Deterministic cache directory path keyed by BLAKE3 prefix (16 bytes / 32 hex chars).
    pub fn proxy_cache_dir(abs_path: &Path, fp: ShotFileFingerprint, proxy_w: u32, proxy_h: u32) -> PathBuf {
        let canon = std::fs::canonicalize(abs_path).unwrap_or_else(|_| abs_path.to_path_buf());
        let mut hasher = blake3::Hasher::new();
        hasher.update(canon.to_string_lossy().as_bytes());
        hasher.update(&fp.mtime_secs.to_le_bytes());
        hasher.update(&fp.mtime_nanos.to_le_bytes());
        hasher.update(&fp.file_len.to_le_bytes());
        hasher.update(&proxy_w.to_le_bytes());
        hasher.update(&proxy_h.to_le_bytes());
        let hash = hasher.finalize();
        let bytes = hash.as_bytes();
        let mut hex = String::with_capacity(32);
        for &b in bytes.iter().take(16) {
            let hi = char::from_digit(u32::from(b >> 4), 16).unwrap_or('0');
            let lo = char::from_digit(u32::from(b & 0x0f), 16).unwrap_or('0');
            hex.push(hi);
            hex.push(lo);
        }
        proxy_cache_root().join(hex)
    }

    /// Single-worker background disk proxy cache builder for Shot Sequencer.
    pub struct SequencerProxyManager {
        tx: Option<Sender<WorkerMsg>>,
        rx: Receiver<ShotProxyEvent>,
        worker: Option<JoinHandle<()>>,
    }

    impl Default for SequencerProxyManager {
        fn default() -> Self {
            Self::new()
        }
    }

    impl SequencerProxyManager {
        /// Spawns one dedicated background worker thread for proxy rendering.
        pub fn new() -> Self {
            let (job_tx, job_rx) = mpsc::channel::<WorkerMsg>();
            let (evt_tx, evt_rx) = mpsc::channel::<ShotProxyEvent>();
            let worker = std::thread::Builder::new()
                .name("pc-seq-proxy".into())
                .spawn(move || worker_loop(job_rx, evt_tx))
                .ok();
            Self {
                tx: Some(job_tx),
                rx: evt_rx,
                worker,
            }
        }

        /// Queues one shot for disk proxy inspection / rendering (including audio extraction).
        pub fn enqueue(&self, clip_id: u64, abs_path: PathBuf, fingerprint: ShotFileFingerprint, proxy_w: u32, proxy_h: u32) {
            self.enqueue_with_audio(clip_id, abs_path, fingerprint, proxy_w, proxy_h, true);
        }

        /// Queues one shot for disk proxy inspection / rendering, loading audio on cache reuse
        /// only when `need_audio` is `true`.
        pub fn enqueue_with_audio(
            &self,
            clip_id: u64,
            abs_path: PathBuf,
            fingerprint: ShotFileFingerprint,
            proxy_w: u32,
            proxy_h: u32,
            need_audio: bool,
        ) {
            if let Some(tx) = &self.tx {
                let _ = tx.send(WorkerMsg::Build(ProxyJob {
                    clip_id,
                    abs_path,
                    fingerprint,
                    proxy_w,
                    proxy_h,
                    need_audio,
                }));
            }
        }

        /// Drains all available events without blocking.
        pub fn poll_events(&self) -> Vec<ShotProxyEvent> {
            let mut out = Vec::new();
            while let Ok(evt) = self.rx.try_recv() {
                out.push(evt);
            }
            out
        }
    }

    impl Drop for SequencerProxyManager {
        fn drop(&mut self) {
            if let Some(tx) = self.tx.take() {
                let _ = tx.send(WorkerMsg::Shutdown);
            }
            if let Some(handle) = self.worker.take() {
                let _ = handle.join();
            }
        }
    }

    fn worker_loop(rx: Receiver<WorkerMsg>, tx: Sender<ShotProxyEvent>) {
        let mut audio_cache: HashMap<PathBuf, Arc<AudioTimeline>> = HashMap::new();
        while let Ok(msg) = rx.recv() {
            match msg {
                WorkerMsg::Shutdown => break,
                WorkerMsg::Build(job) => process_proxy_job(job, &tx, &mut audio_cache),
            }
        }
    }

    fn try_reuse_existing_cache(cache_dir: &Path, job: &ProxyJob) -> Option<ProxyMeta> {
        let meta_raw = std::fs::read_to_string(cache_dir.join("meta.json")).ok()?;
        let meta: ProxyMeta = serde_json::from_str(&meta_raw).ok()?;
        if !meta.complete
            || meta.fingerprint != job.fingerprint
            || meta.proxy_w != job.proxy_w
            || meta.proxy_h != job.proxy_h
            || !cache_dir.join("f_00000.jpg").is_file()
        {
            return None;
        }
        Some(meta)
    }

    fn cache_shot_audio(audio_cache: &mut HashMap<PathBuf, Arc<AudioTimeline>>, key: &Path, audio: &Arc<AudioTimeline>) {
        if audio_cache.len() >= AUDIO_CACHE_CAP {
            audio_cache.clear();
        }
        audio_cache.insert(key.to_path_buf(), Arc::clone(audio));
    }

    fn process_proxy_job(
        job: ProxyJob,
        tx: &Sender<ShotProxyEvent>,
        audio_cache: &mut HashMap<PathBuf, Arc<AudioTimeline>>,
    ) {
        let cache_dir = proxy_cache_dir(&job.abs_path, job.fingerprint, job.proxy_w, job.proxy_h);
        if let Some(meta) = try_reuse_existing_cache(&cache_dir, &job) {
            let audio = if meta.has_audio && job.need_audio {
                if let Some(cached) = audio_cache.get(&cache_dir) {
                    Some(Arc::clone(cached))
                } else {
                    let loaded = load_shot_audio_from_pcraft(&job.abs_path);
                    if let Some(ref a) = loaded {
                        cache_shot_audio(audio_cache, &cache_dir, a);
                    }
                    loaded
                }
            } else {
                None
            };
            let _ = tx.send(ShotProxyEvent::Probed {
                clip_id: job.clip_id,
                source_frames: meta.source_frames,
                source_fps: meta.source_fps,
                source_width: meta.source_width,
                source_height: meta.source_height,
                has_audio: meta.has_audio,
                audio,
            });
            let _ = tx.send(ShotProxyEvent::Ready {
                clip_id: job.clip_id,
                cache_dir,
                proxy_w: meta.proxy_w,
                proxy_h: meta.proxy_h,
            });
            return;
        }

        let doc = match photocraft_format::load_path(&job.abs_path) {
            Ok(d) => d,
            Err(e) => {
                let _ = tx.send(ShotProxyEvent::Error {
                    clip_id: job.clip_id,
                    message: format!("Failed to open {}: {e}", job.abs_path.display()),
                });
                return;
            }
        };

        let source_frames = doc.timeline.as_ref().map_or(1, |t| t.duration.max(1));
        let source_fps = doc.timeline.as_ref().map_or(24.0, |t| t.fps);
        let source_width = doc.size.width.max(1);
        let source_height = doc.size.height.max(1);
        let shot_audio = doc.audio.as_ref().filter(|a| !a.is_empty()).map(|a| Arc::new(a.clone()));
        let has_audio = shot_audio.is_some();
        if let Some(ref a) = shot_audio {
            cache_shot_audio(audio_cache, &cache_dir, a);
        }
        let _ = tx.send(ShotProxyEvent::Probed {
            clip_id: job.clip_id,
            source_frames,
            source_fps,
            source_width,
            source_height,
            has_audio,
            audio: shot_audio,
        });

        if let Err(e) = std::fs::create_dir_all(&cache_dir) {
            let _ = tx.send(ShotProxyEvent::Error {
                clip_id: job.clip_id,
                message: format!("Failed to create cache dir: {e}"),
            });
            return;
        }

        if let Err(msg) = render_all_proxy_frames(&doc, &job, &cache_dir, source_frames, source_width, source_height, tx) {
            let _ = tx.send(ShotProxyEvent::Error {
                clip_id: job.clip_id,
                message: msg,
            });
            return;
        }
        drop(doc);

        let meta = ProxyMeta {
            complete: true,
            fingerprint: job.fingerprint,
            proxy_w: job.proxy_w,
            proxy_h: job.proxy_h,
            source_frames,
            source_fps,
            source_width,
            source_height,
            has_audio,
        };
        if let Ok(meta_json) = serde_json::to_string_pretty(&meta)
            && atomic_write_bytes(&cache_dir.join("meta.json"), meta_json.as_bytes()).is_ok()
        {
            let _ = tx.send(ShotProxyEvent::Ready {
                clip_id: job.clip_id,
                cache_dir,
                proxy_w: job.proxy_w,
                proxy_h: job.proxy_h,
            });
        } else {
            let _ = tx.send(ShotProxyEvent::Error {
                clip_id: job.clip_id,
                message: "Failed to write proxy meta.json".into(),
            });
        }
    }

    fn render_all_proxy_frames(
        doc: &photocraft_doc::Document,
        job: &ProxyJob,
        cache_dir: &Path,
        source_frames: usize,
        _source_width: u32,
        _source_height: u32,
        tx: &Sender<ShotProxyEvent>,
    ) -> std::result::Result<(), String> {
        let mut stamp_cache: HashMap<u64, Vec<u8>> = HashMap::new();

        for f in 0..source_frames {
            let frame_path = cache_dir.join(format!("f_{f:05}.jpg"));
            let stamp = crate::playblast_cmds::playblast_frame_stamp(doc, f);
            if let Some(cached_jpg) = stamp_cache.get(&stamp) {
                std::fs::write(&frame_path, cached_jpg).map_err(|e| format!("write frame {f}: {e}"))?;
            } else {
                let src_sz = doc
                    .active_camera_at(f)
                    .filter(|c| c.enabled)
                    .map_or(doc.size, |c| c.aspect_preset.output_size(doc.size));
                let sw = f64::from(src_sz.width.max(1));
                let sh = f64::from(src_sz.height.max(1));
                let scale = (f64::from(job.proxy_w) / sw).min(f64::from(job.proxy_h) / sh);
                let fit_w = ((sw * scale).round() as u32).clamp(1, job.proxy_w);
                let fit_h = ((sh * scale).round() as u32).clamp(1, job.proxy_h);
                let rgb = render_letterboxed_rgb(doc, f, fit_w, fit_h, job.proxy_w, job.proxy_h);
                let jpg = encode_rgb_jpeg(&rgb, job.proxy_w, job.proxy_h, JPEG_QUALITY)?;
                std::fs::write(&frame_path, &jpg).map_err(|e| format!("write frame {f}: {e}"))?;
                if f == 0 {
                    let thumb_rgb = downscale_rgb_box(&rgb, job.proxy_w, job.proxy_h, THUMB_W, THUMB_H);
                    if let Ok(thumb_jpg) = encode_rgb_jpeg(&thumb_rgb, THUMB_W, THUMB_H, THUMB_QUALITY) {
                        let _ = std::fs::write(cache_dir.join("thumb.jpg"), thumb_jpg);
                    }
                }
                if stamp_cache.len() >= STAMP_CACHE_CAP {
                    stamp_cache.clear();
                }
                stamp_cache.insert(stamp, jpg);
            }
            let _ = tx.send(ShotProxyEvent::Progress {
                clip_id: job.clip_id,
                done: f + 1,
                total: source_frames,
            });
        }
        Ok(())
    }

    fn render_letterboxed_rgb(doc: &photocraft_doc::Document, frame: usize, fit_w: u32, fit_h: u32, dst_w: u32, dst_h: u32) -> Vec<u8> {
        let buf = crate::playblast_cmds::render_doc_frame_for_sequencer(doc, frame, fit_w, fit_h, true, false);
        letterbox_buffer_to_rgb24(&buf, fit_w, fit_h, dst_w, dst_h)
    }

    fn letterbox_buffer_to_rgb24(buf: &Buffer, fit_w: u32, fit_h: u32, dst_w: u32, dst_h: u32) -> Vec<u8> {
        let dw = dst_w as usize;
        let dh = dst_h as usize;
        let mut out = vec![0u8; dw.saturating_mul(dh).saturating_mul(3)];
        let sw = buf.rect.width() as usize;
        let sh = buf.rect.height() as usize;
        if sw == 0 || sh == 0 || fit_w == 0 || fit_h == 0 {
            return out;
        }
        let fw = (fit_w as usize).min(dw);
        let fh = (fit_h as usize).min(dh);
        let ox = (dw.saturating_sub(fw)) / 2;
        let oy = (dh.saturating_sub(fh)) / 2;
        for y in 0..fh {
            let sy = (y * sh / fh).min(sh.saturating_sub(1));
            for x in 0..fw {
                let sx = (x * sw / fw).min(sw.saturating_sub(1));
                let Some(px) = buf.px.get(sy * sw + sx) else { continue };
                let a = px[3].clamp(0.0, 1.0);
                let inv = 1.0 - a;
                let r = ((px[0].clamp(0.0, 1.0) * a + inv) * 255.0 + 0.5) as u8;
                let g = ((px[1].clamp(0.0, 1.0) * a + inv) * 255.0 + 0.5) as u8;
                let b = ((px[2].clamp(0.0, 1.0) * a + inv) * 255.0 + 0.5) as u8;
                let dst_idx = ((oy + y) * dw + (ox + x)) * 3;
                if let Some(slot) = out.get_mut(dst_idx..dst_idx + 3) {
                    slot[0] = r;
                    slot[1] = g;
                    slot[2] = b;
                }
            }
        }
        out
    }

    fn downscale_rgb_box(src: &[u8], sw: u32, sh: u32, dw: u32, dh: u32) -> Vec<u8> {
        let (sw, sh, dw, dh) = (sw as usize, sh as usize, dw as usize, dh as usize);
        let mut out = vec![0u8; dw.saturating_mul(dh).saturating_mul(3)];
        if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
            return out;
        }
        for y in 0..dh {
            let sy = (y * sh / dh).min(sh - 1);
            for x in 0..dw {
                let sx = (x * sw / dw).min(sw - 1);
                let s_idx = (sy * sw + sx) * 3;
                let d_idx = (y * dw + x) * 3;
                if let (Some(sp), Some(dp)) = (src.get(s_idx..s_idx + 3), out.get_mut(d_idx..d_idx + 3)) {
                    dp.copy_from_slice(sp);
                }
            }
        }
        out
    }

    fn encode_rgb_jpeg(rgb: &[u8], w: u32, h: u32, quality: u8) -> std::result::Result<Vec<u8>, String> {
        let img = Image::from_u8(w, h, ChannelLayout::Rgb, rgb.to_vec()).map_err(|e| e.to_string())?;
        let opts = EncodeOptions {
            jpeg_quality: quality,
            embed_icc: false,
            embed_metadata: false,
            ..EncodeOptions::default()
        };
        photocraft_codecs::encode(&img, Format::Jpeg, &opts).map_err(|e| e.to_string())
    }

    fn decode_jpeg_path_rgba8(path: &Path) -> Option<(u32, u32, Vec<u8>)> {
        let bytes = std::fs::read(path).ok()?;
        let img = photocraft_codecs::decode_with(&bytes, &DecodeOptions::default()).ok()?;
        let conv = img.convert(ChannelLayout::Rgba, CodecSample::U8);
        let (w, h) = conv.dimensions();
        let expected = (w as usize).checked_mul(h as usize)?.checked_mul(4)?;
        let data = conv.data();
        (data.len() == expected).then(|| (w, h, data.to_vec()))
    }

    /// Loads one cached JPEG proxy frame from `cache_dir` as RGBA8 pixels.
    pub fn load_proxy_frame_rgba8(cache_dir: &Path, source_frame: usize) -> Option<(u32, u32, Vec<u8>)> {
        decode_jpeg_path_rgba8(&cache_dir.join(format!("f_{source_frame:05}.jpg")))
    }

    /// Loads `thumb.jpg` from `cache_dir` as RGBA8 pixels.
    pub fn load_proxy_thumb_rgba8(cache_dir: &Path) -> Option<(u32, u32, Vec<u8>)> {
        decode_jpeg_path_rgba8(&cache_dir.join("thumb.jpg"))
    }
}

#[cfg(target_arch = "wasm32")]
mod native {
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    use photocraft_doc::AudioTimeline;

    use super::{ShotFileFingerprint, ShotProxyEvent};

    pub fn load_shot_audio_from_pcraft(_abs_path: &Path) -> Option<Arc<AudioTimeline>> {
        None
    }

    pub fn proxy_cache_root() -> PathBuf {
        PathBuf::from("photocraft_seq_cache")
    }

    pub fn stat_shot_file(_path: &Path) -> Option<ShotFileFingerprint> {
        None
    }

    pub fn proxy_cache_dir(_abs_path: &Path, _fp: ShotFileFingerprint, _proxy_w: u32, _proxy_h: u32) -> PathBuf {
        proxy_cache_root()
    }

    #[derive(Default)]
    pub struct SequencerProxyManager;

    impl SequencerProxyManager {
        pub fn new() -> Self {
            Self
        }

        pub fn enqueue(&self, _clip_id: u64, _abs_path: PathBuf, _fingerprint: ShotFileFingerprint, _proxy_w: u32, _proxy_h: u32) {}

        pub fn enqueue_with_audio(
            &self,
            _clip_id: u64,
            _abs_path: PathBuf,
            _fingerprint: ShotFileFingerprint,
            _proxy_w: u32,
            _proxy_h: u32,
            _need_audio: bool,
        ) {
        }

        pub fn poll_events(&self) -> Vec<ShotProxyEvent> {
            Vec::new()
        }
    }

    pub fn load_proxy_frame_rgba8(_cache_dir: &Path, _source_frame: usize) -> Option<(u32, u32, Vec<u8>)> {
        None
    }

    pub fn load_proxy_thumb_rgba8(_cache_dir: &Path) -> Option<(u32, u32, Vec<u8>)> {
        None
    }
}

pub use native::{
    SequencerProxyManager, load_proxy_frame_rgba8, load_proxy_thumb_rgba8, load_shot_audio_from_pcraft,
    proxy_cache_dir, proxy_cache_root, stat_shot_file,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_test_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("pc_seq_test_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn pcseq_round_trip_relative_paths_natural_sort_and_smart_relink() {
        let root = temp_test_dir("roundtrip");
        let shots_dir = root.join("shots");
        let moved_dir = root.join("moved_shots");
        std::fs::create_dir_all(&shots_dir).unwrap();
        std::fs::create_dir_all(&moved_dir).unwrap();

        let p10 = shots_dir.join("Shot_10.pcraft");
        let p2 = shots_dir.join("Shot_2.pcraft");
        let p1 = shots_dir.join("shot_1.pcraft");
        let mut paths = [p10.clone(), p2.clone(), p1.clone()];
        natural_sort_paths(&mut paths);
        assert_eq!(paths, [p1.clone(), p2.clone(), p10.clone()]);

        std::fs::write(&p1, b"dummy1").unwrap();
        std::fs::write(&p2, b"dummy2").unwrap();
        std::fs::write(&p10, b"dummy10").unwrap();

        let mut proj = ShotSequenceProject::default();
        for p in &paths {
            let id = proj.alloc_clip_id();
            proj.shots.push(ShotClip::from_path(id, p, 24, 24.0, 1920, 1080));
        }
        let seq_path = root.join("film.pcseq");
        proj.save_to_path(&seq_path).unwrap();

        let saved_raw = std::fs::read_to_string(&seq_path).unwrap();
        assert!(saved_raw.contains("shots/shot_1.pcraft"), "relative forward-slash path: {saved_raw}");
        assert!(saved_raw.contains("shots/Shot_2.pcraft"));
        assert!(saved_raw.contains("shots/Shot_10.pcraft"));

        let mut loaded = ShotSequenceProject::load_from_path(&seq_path).unwrap();
        assert_eq!(loaded.shots.len(), 3);
        assert_eq!(loaded.shots[0].path, "shots/shot_1.pcraft");
        assert_eq!(loaded.resolve_shot_path(Some(&seq_path), &loaded.shots[0].path), p1);

        // Move all 3 shot files to moved_dir, then relink only shot #1 -> siblings auto-relink too.
        let m1 = moved_dir.join("shot_1.pcraft");
        let m2 = moved_dir.join("Shot_2.pcraft");
        let m10 = moved_dir.join("Shot_10.pcraft");
        std::fs::rename(&p1, &m1).unwrap();
        std::fs::rename(&p2, &m2).unwrap();
        std::fs::rename(&p10, &m10).unwrap();

        let count = loaded.relink_shot_and_siblings(Some(&seq_path), loaded.shots[0].id, &m1);
        assert_eq!(count, 3, "relinking shot 1 must auto-relink both missing sibling shots");
        assert_eq!(loaded.shots[0].path, "moved_shots/shot_1.pcraft");
        assert_eq!(loaded.shots[1].path, "moved_shots/Shot_2.pcraft");
        assert_eq!(loaded.shots[2].path, "moved_shots/Shot_10.pcraft");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn sequencer_fps_normalization_trim_hold_end_transitions_and_undo_redo() {
        let mut proj = ShotSequenceProject {
            output_fps: 24.0,
            ..Default::default()
        };
        // Shot 0: 12fps, 10 source frames, trim 2..6 (4 src frames @ 12fps = 8 out frames @ 24fps) + hold_end 2 = 10 out frames.
        let mut s0 = ShotClip {
            id: proj.alloc_clip_id(),
            name: "S0".into(),
            source_frames: 10,
            source_fps: 12.0,
            trim_in: 2,
            trim_out: 6,
            hold_end: 2,
            transition_out: ShotTransition::CrossDissolve { frames: 4 },
            ..Default::default()
        };
        s0.sanitize();
        // Shot 1: Disabled shot must be skipped entirely.
        let s_disabled = ShotClip {
            id: proj.alloc_clip_id(),
            name: "Skip".into(),
            source_frames: 12,
            source_fps: 24.0,
            trim_in: 0,
            trim_out: 12,
            enabled: false,
            ..Default::default()
        };
        // Shot 2: 24fps, 10 frames, FadeToBlack 4f into Shot 3.
        let s2 = ShotClip {
            id: proj.alloc_clip_id(),
            name: "S2".into(),
            source_frames: 10,
            source_fps: 24.0,
            trim_in: 0,
            trim_out: 10,
            transition_out: ShotTransition::FadeToBlack { frames: 4 },
            ..Default::default()
        };
        // Shot 3: 24fps, 8 frames, FadeToWhite 4f out.
        let s3 = ShotClip {
            id: proj.alloc_clip_id(),
            name: "S3".into(),
            source_frames: 8,
            source_fps: 24.0,
            trim_in: 0,
            trim_out: 8,
            transition_out: ShotTransition::FadeToWhite { frames: 4 },
            ..Default::default()
        };
        proj.shots = vec![s0, s_disabled, s2, s3];

        let spans = compute_shot_spans(&proj);
        assert_eq!(spans.len(), 3, "disabled shot must be excluded");
        // S0: 0..10 (overlap_out=4)
        // S2: 6..16 (overlap_in=4, overlap_out=0)
        // S3: 16..24 (non-overlapping FadeToBlack)
        assert_eq!((spans[0].start_out, spans[0].end_out, spans[0].overlap_out), (0, 10, 4));
        assert_eq!((spans[1].start_out, spans[1].end_out, spans[1].overlap_in, spans[1].overlap_out), (6, 16, 4, 0));
        assert_eq!((spans[2].start_out, spans[2].end_out, spans[2].overlap_in), (16, 24, 0));
        assert_eq!(total_output_frames(&proj), 24);

        // Verify 12fps -> 24fps mapping & hold_end on S0:
        assert_eq!(map_local_out_to_source(&proj.shots[0], 24.0, 0), 2);
        assert_eq!(map_local_out_to_source(&proj.shots[0], 24.0, 1), 2);
        assert_eq!(map_local_out_to_source(&proj.shots[0], 24.0, 2), 3);
        assert_eq!(map_local_out_to_source(&proj.shots[0], 24.0, 7), 5);
        assert_eq!(map_local_out_to_source(&proj.shots[0], 24.0, 8), 5, "hold_end repeats last trimmed frame");
        assert_eq!(map_local_out_to_source(&proj.shots[0], 24.0, 9), 5);

        // Verify CrossDissolve overlap at out frames 6..10:
        match evaluate_sequence_frame(&proj, 6) {
            SequenceFrameEval::Dissolve { shot_a, src_a, shot_b, src_b, mix } => {
                assert_eq!((shot_a, src_a, shot_b, src_b), (0, 5, 2, 0));
                assert!((mix - 0.2).abs() < 1e-4, "first dissolve frame mix={mix}");
            }
            other => panic!("expected Dissolve at frame 6, got {other:?}"),
        }
        match evaluate_sequence_frame(&proj, 9) {
            SequenceFrameEval::Dissolve { mix, .. } => {
                assert!((mix - 0.8).abs() < 1e-4, "last dissolve frame mix={mix}");
            }
            other => panic!("expected Dissolve at frame 9, got {other:?}"),
        }

        // Verify FadeToBlack (non-overlapping): last 2 frames of S2 (14, 15) fade out; first 2 frames of S3 (16, 17) fade in.
        assert_eq!(
            evaluate_sequence_frame(&proj, 14),
            SequenceFrameEval::Single { shot_idx: 2, source_frame: 8, fade: Some((FadeKind::Black, 0.5)) }
        );
        assert_eq!(
            evaluate_sequence_frame(&proj, 15),
            SequenceFrameEval::Single { shot_idx: 2, source_frame: 9, fade: Some((FadeKind::Black, 1.0)) }
        );
        assert_eq!(
            evaluate_sequence_frame(&proj, 16),
            SequenceFrameEval::Single { shot_idx: 3, source_frame: 0, fade: Some((FadeKind::Black, 1.0)) }
        );
        assert_eq!(
            evaluate_sequence_frame(&proj, 17),
            SequenceFrameEval::Single { shot_idx: 3, source_frame: 1, fade: Some((FadeKind::Black, 0.5)) }
        );
        // Verify FadeToWhite at end of S3 (22, 23):
        assert_eq!(
            evaluate_sequence_frame(&proj, 23),
            SequenceFrameEval::Single { shot_idx: 3, source_frame: 7, fade: Some((FadeKind::White, 1.0)) }
        );
        assert_eq!(evaluate_sequence_frame(&proj, 24), SequenceFrameEval::Empty);

        // Verify SequencerHistory undo / redo & dirty flag:
        let mut hist = SequencerHistory::new();
        assert!(!hist.is_dirty());
        let before = proj.clone();
        proj.shots[0].hold_end = 5;
        hist.record_edit(before);
        assert!(hist.is_dirty());
        assert!(hist.undo(&mut proj));
        assert_eq!(proj.shots[0].hold_end, 2);
        assert!(hist.redo(&mut proj));
        assert_eq!(proj.shots[0].hold_end, 5);
        hist.mark_saved();
        assert!(!hist.is_dirty());
    }

    #[test]
    fn sequencer_proxy_cache_renders_and_reuses_up_to_date_shot() {
        let root = temp_test_dir("proxy");
        let shot_path = root.join("Shot_01.pcraft");
        create_blank_shot_file(&shot_path, 128, 72, 24.0, 4).unwrap();
        let fp1 = stat_shot_file(&shot_path).expect("stat created shot");
        let (pw, ph) = compute_proxy_dims(128, 72);

        let mgr = SequencerProxyManager::new();
        mgr.enqueue(1, shot_path.clone(), fp1, pw, ph);

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
        let mut ready_dir = None;
        let mut saw_probed = false;
        while std::time::Instant::now() < deadline {
            for evt in mgr.poll_events() {
                match evt {
                    ShotProxyEvent::Probed { source_frames, source_width, source_height, .. } => {
                        assert_eq!((source_frames, source_width, source_height), (4, 128, 72));
                        saw_probed = true;
                    }
                    ShotProxyEvent::Ready { cache_dir, proxy_w, proxy_h, .. } => {
                        assert_eq!((proxy_w, proxy_h), (pw, ph));
                        ready_dir = Some(cache_dir);
                    }
                    ShotProxyEvent::Error { message, .. } => panic!("proxy error: {message}"),
                    ShotProxyEvent::Progress { .. } => {}
                }
            }
            if ready_dir.is_some() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        let cache_dir = ready_dir.expect("proxy build should finish");
        assert!(saw_probed);
        assert!(cache_dir.join("meta.json").is_file());
        assert!(cache_dir.join("thumb.jpg").is_file());
        for f in 0..4usize {
            assert!(cache_dir.join(format!("f_{f:05}.jpg")).is_file());
        }
        // Held frames deduplicate to identical JPEG bytes.
        let b0 = std::fs::read(cache_dir.join("f_00000.jpg")).unwrap();
        let b3 = std::fs::read(cache_dir.join("f_00003.jpg")).unwrap();
        assert_eq!(b0, b3, "identical held frames must copy cached JPEG bytes");
        let (dw, dh, rgba) = load_proxy_frame_rgba8(&cache_dir, 0).expect("decode proxy frame 0");
        assert_eq!((dw, dh, rgba.len()), (pw, ph, (pw as usize) * (ph as usize) * 4));

        // Second enqueue with same fingerprint immediately reuses up-to-date cache.
        mgr.enqueue(1, shot_path.clone(), fp1, pw, ph);
        let mut reused = false;
        let deadline2 = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while std::time::Instant::now() < deadline2 {
            for evt in mgr.poll_events() {
                if matches!(evt, ShotProxyEvent::Ready { cache_dir: ref d, .. } if *d == cache_dir) {
                    reused = true;
                }
            }
            if reused {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(reused, "second enqueue must reuse cached proxy");

        // Modifying the .pcraft file changes its fingerprint and maps to a distinct cache dir.
        create_blank_shot_file(&shot_path, 128, 72, 24.0, 6).unwrap();
        let fp2 = stat_shot_file(&shot_path).expect("stat modified shot");
        assert_ne!(fp1.file_len, fp2.file_len);
        assert_ne!(proxy_cache_dir(&shot_path, fp1, pw, ph), proxy_cache_dir(&shot_path, fp2, pw, ph));

        drop(mgr);
        let _ = std::fs::remove_dir_all(&cache_dir);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn sequencer_history_coalesces_tagged_edits_into_single_undo_step() {
        let mut proj = ShotSequenceProject::default();
        let id = proj.alloc_clip_id();
        proj.shots.push(ShotClip {
            id,
            name: "Shot_01".into(),
            source_frames: 24,
            trim_in: 0,
            trim_out: 24,
            note: String::new(),
            hold_end: 0,
            ..Default::default()
        });
        let mut hist = SequencerHistory::new();

        // Simulate typing 5 consecutive characters into the note field under the same tag.
        for ch in ['H', 'e', 'l', 'l', 'o'] {
            let before = proj.clone();
            proj.shots[0].note.push(ch);
            hist.record_edit_coalesced("note:1", before);
        }
        assert_eq!(proj.shots[0].note, "Hello");
        assert_eq!(hist.revision, 5);

        // Editing a different tag (hold_end) starts a second distinct Undo step.
        for h in [1usize, 2, 3] {
            let before = proj.clone();
            proj.shots[0].hold_end = h;
            hist.record_edit_coalesced("hold:1", before);
        }
        assert_eq!(proj.shots[0].hold_end, 3);
        assert_eq!(hist.revision, 8);

        // First Undo reverts the entire coalesced hold_end drag in 1 step.
        assert!(hist.undo(&mut proj));
        assert_eq!(proj.shots[0].hold_end, 0);
        assert_eq!(proj.shots[0].note, "Hello");

        // Second Undo reverts the entire coalesced note typing burst in 1 step.
        assert!(hist.undo(&mut proj));
        assert_eq!(proj.shots[0].note, "");
        assert!(!hist.can_undo());

        // Redo restores both coalesced steps cleanly.
        assert!(hist.redo(&mut proj));
        assert_eq!(proj.shots[0].note, "Hello");
        assert_eq!(proj.shots[0].hold_end, 0);
        assert!(hist.redo(&mut proj));
        assert_eq!(proj.shots[0].hold_end, 3);
    }

    #[test]
    fn sequencer_proxy_respects_active_2d_camera_crop() {
        use photocraft_doc::{CameraId, CameraPose, CameraRig, CameraTrack};

        let root = temp_test_dir("cam_crop");
        let shot_path = root.join("CamShot.pcraft");

        // Create a 128x64 document: left half solid red, right half solid blue.
        let mut doc = Document::new("CamShot.pcraft", Size::new(128, 64), ColorMode::Rgb, SampleType::U8);
        let fmt = PixelFormat::RGBA8;
        let mut surf = photocraft_raster::Surface::new(fmt);
        let mut row = vec![0u8; 128 * 4];
        for x in 0..128usize {
            let px = if x < 64 { [240u8, 20, 20, 255] } else { [20u8, 40, 240, 255] };
            row[x * 4..x * 4 + 4].copy_from_slice(&px);
        }
        let mut pixels = Vec::with_capacity(128 * 64 * 4);
        for _ in 0..64 {
            pixels.extend_from_slice(&row);
        }
        surf.write_interleaved(photocraft_geom::Rect::from_size(Size::new(128, 64)), &pixels);
        let mut layer = Layer::raster("Art", fmt);
        layer.content = photocraft_doc::LayerContent::Raster(surf);
        doc.layers.push(layer);
        doc.timeline = Some(Timeline::new(2, 24.0));

        // Attach an enabled 2D Camera zoomed 2x onto the right (blue) half (center x = +32px).
        let mut cam = CameraTrack::new(CameraId(1), "Cam 1");
        cam.enabled = true;
        cam.base_pose = CameraPose { x: 32.0, y: 0.0, zoom: 2.0, rotation: 0.0 };
        doc.cameras = Some(CameraRig {
            tracks: vec![cam],
            active_camera_id: Some(CameraId(1)),
            ..CameraRig::default()
        });

        let bytes = photocraft_format::save_to_bytes(&doc, &photocraft_format::SaveOptions::default()).unwrap();
        atomic_write_bytes(&shot_path, &bytes).unwrap();

        let fp = stat_shot_file(&shot_path).expect("stat camera shot");
        let (pw, ph) = compute_proxy_dims(128, 64);
        let mgr = SequencerProxyManager::new();
        mgr.enqueue(1, shot_path.clone(), fp, pw, ph);

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
        let mut ready_dir = None;
        while std::time::Instant::now() < deadline {
            for evt in mgr.poll_events() {
                match evt {
                    ShotProxyEvent::Ready { cache_dir, .. } => ready_dir = Some(cache_dir),
                    ShotProxyEvent::Error { message, .. } => panic!("camera proxy error: {message}"),
                    _ => {}
                }
            }
            if ready_dir.is_some() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        let cache_dir = ready_dir.expect("camera proxy should finish");
        let (dw, dh, rgba) = load_proxy_frame_rgba8(&cache_dir, 0).expect("decode camera proxy frame 0");
        assert_eq!((dw, dh), (pw, ph));

        // Left-side pixel (x = dw/4, y = dh/2) would be red without the camera,
        // but must be strongly blue with the 2x camera panned onto the right half.
        let sample_x = (dw as usize) / 4;
        let sample_y = (dh as usize) / 2;
        let idx = (sample_y * (dw as usize) + sample_x) * 4;
        let r = rgba[idx];
        let b = rgba[idx + 2];
        assert!(b > 180 && r < 80, "expected camera-cropped blue pixel at ({sample_x},{sample_y}), got R={r} B={b}");

        drop(mgr);
        let _ = std::fs::remove_dir_all(&cache_dir);
        let _ = std::fs::remove_dir_all(&root);
    }
}
