//! Window â€” Timeline. A document-level playhead over a fixed number of frames at a frame rate.
//! Video layers (Layer â€” Video Layers), and 2D animation tracks built on the same type, show their
//! content for the current frame; this type is the shared clock.
//!
//! ## Cels and exposure
//!
//! A track (`Layer` with `video: Some(VideoData)`) is a list of **cels** â€” one reusable drawing each
//! â€” plus an **exposure**: `exposure[frame]` names the cel shown there. A drawing held over several
//! frames is the same `CelId` repeated, so editing one drawing changes every frame of the hold, and
//! an empty frame costs one `u32` instead of a surface.
//!
//! `VideoData::EMPTY` (`CelId(0)`, `cels[0]`) is one shared blank drawing: every empty slot points
//! at it, so a 1440-frame empty scene holds one surface. Drawing on an empty slot must fork a new
//! cel for that slot (`store_cel` in the engine) rather than paint the shared one.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use photocraft_raster::Surface;

use crate::{BlendMode, LabelColor, PixelFormat};

/// Where a video layer's footage came from.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum VideoSource {
    /// Created blank (Layer â€” Video Layers â€” New Blank Video Layer).
    Blank,
    /// Loaded from a file or image sequence.
    File { path: String },
}

/// Index into [`VideoData::cels`]. It never outlives that vector: [`VideoData::compact`] renumbers,
/// and rewrites `exposure` and every override in the same pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct CelId(pub u32);

impl CelId {
    /// The one shared blank drawing every empty slot points at (`cels[0]`).
    pub const EMPTY: CelId = CelId(0);
    /// Whether this is the shared blank drawing.
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

/// Where a drawing sits in the animation: a key, a breakdown, or an in-between. The colour in
/// [`Cel::label`] is appearance; this is logic (flipping to the next key, onion-skin weighting).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum CelKind {
    #[default]
    Key,
    Breakdown,
    InBetween,
}

/// External image sequence metadata with non-destructive placement transform.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct LinkedSequence {
    pub base_dir: String,
    pub files: Vec<String>,
    pub center_align: bool,
    pub scale: f64,
    /// 2D affine matrix `[a, b, c, d, e, f]` (default identity `[1, 0, 0, 1, 0, 0]`).
    pub transform: [f64; 6],
}

impl Default for LinkedSequence {
    fn default() -> Self {
        Self {
            base_dir: String::new(),
            files: Vec::new(),
            center_align: false,
            scale: 1.0,
            transform: Self::IDENTITY_TRANSFORM,
        }
    }
}

impl LinkedSequence {
    pub const IDENTITY_TRANSFORM: [f64; 6] = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];

    /// Clamps `scale` to `0.05..=1.0` and replaces non-finite transform elements with identity entries.
    pub fn sanitize(&mut self) {
        self.scale = if self.scale.is_finite() { self.scale.clamp(0.05, 1.0) } else { 1.0 };
        for (i, v) in self.transform.iter_mut().enumerate() {
            if !v.is_finite() {
                *v = Self::IDENTITY_TRANSFORM[i];
            }
        }
    }
}

/// One drawing: pixels plus how the x-sheet shows it.
#[derive(Clone, Debug)]
pub struct Cel {
    pub surface: Surface,
    pub label: LabelColor,
    pub kind: CelKind,
    pub linked_index: Option<u32>,
}

impl Cel {
    pub fn from_surface(surface: Surface) -> Self {
        Cel { surface, label: LabelColor::None, kind: CelKind::Key, linked_index: None }
    }

    pub fn blank(format: PixelFormat) -> Self {
        Cel::from_surface(Surface::new(format))
    }

    pub fn is_blank(&self) -> bool {
        self.linked_index.is_none() && self.surface.content_bounds().is_empty()
    }
}

/// Per-frame override of a layer's properties. `None` means "use the layer's own value", so the
/// common case costs nothing and a frame that only changes opacity stores one small value.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct FrameOverride {
    pub visible: Option<bool>,
    /// Clamped to `0..=1` on insert; a NaN is refused.
    pub opacity: Option<f32>,
    pub blend: Option<BlendMode>,
    /// Turns the layer's procedural Anim FX on (`Some(true)`) or off (`Some(false)`) on this frame.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fx_enabled: Option<bool>,
}

impl FrameOverride {
    /// Whether every field is unset, i.e. the override changes nothing.
    pub fn is_noop(&self) -> bool {
        self.visible.is_none() && self.opacity.is_none() && self.blend.is_none() && self.fx_enabled.is_none()
    }
}

/// Sparse per-frame overrides, keyed by frame index. A `BTreeMap` keeps the file deterministic and
/// the order stable for the x-sheet.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct FrameOverrides {
    pub frames: BTreeMap<u32, FrameOverride>,
}

impl FrameOverrides {
    pub fn at(&self, frame: usize) -> Option<&FrameOverride> {
        // No `as`: a frame index that does not fit `u32` simply has no override.
        self.frames.get(&u32::try_from(frame).ok()?)
    }

    /// Store `o` for `frame`; an all-`None` override is dropped instead of stored.
    pub fn set(&mut self, frame: usize, mut o: FrameOverride) {
        let Ok(key) = u32::try_from(frame) else { return };
        if let Some(opacity) = o.opacity {
            o.opacity = if opacity.is_finite() { Some(opacity.clamp(0.0, 1.0)) } else { None };
        }
        if o.is_noop() {
            self.frames.remove(&key);
        } else {
            self.frames.insert(key, o);
        }
    }

    pub fn clear(&mut self, frame: usize) -> bool {
        let Some(key) = u32::try_from(frame).ok() else { return false };
        self.frames.remove(&key).is_some()
    }

    /// Move every override at or after `from` by `delta`, dropping what leaves `0..duration`.
    pub fn shift_from(&mut self, from: usize, delta: i64, duration: usize) {
        let Ok(from) = u32::try_from(from) else { return };
        let old = std::mem::take(&mut self.frames);
        for (frame, o) in old {
            if frame < from {
                self.frames.insert(frame, o);
                continue;
            }
            let moved = i64::from(frame).saturating_add(delta);
            if moved < 0 || usize::try_from(moved).is_err() || moved as usize >= duration {
                continue;
            }
            if let Ok(key) = u32::try_from(moved) {
                self.frames.insert(key, o);
            }
        }
    }

    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    pub fn len(&self) -> usize {
        self.frames.len()
    }
}

/// Counts used by memory accounting, `inspect` and the playback cache.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VideoStats {
    /// Drawings held, including the shared blank one.
    pub cels: usize,
    /// Drawings the exposure actually shows.
    pub referenced_cels: usize,
    /// Distinct tiles across those drawings (`Arc` identity, so a hold counts once).
    pub unique_tiles: usize,
    /// Tile references, i.e. what a naive frame-by-frame copy would have cost.
    pub tile_refs: usize,
    pub frames: usize,
}

/// How a video layer repeats a frame span non-destructively across the timeline.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum VideoLoopMode {
    #[default]
    Off,
    Loop,
    PingPong,
}

/// What a video layer shows after a finite [`VideoLoop`] completes its last cycle.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum VideoLoopAfterEnd {
    #[default]
    HoldLast,
    Blank,
    Continue,
}

/// Non-destructive live loop / cycle configuration stored per video layer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct VideoLoop {
    pub mode: VideoLoopMode,
    /// First source frame of the looped span (0-based, inclusive).
    pub from: usize,
    /// Last source frame of the looped span (0-based, inclusive).
    pub to: usize,
    /// `None` = repeat forever; `Some(n)` = total cycles played (clamped `>= 1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repeats: Option<u32>,
    /// Delay frames before cycle 0 starts (default `0`).
    pub start_offset: usize,
    /// Behavior after finite repeats end.
    pub after_end: VideoLoopAfterEnd,
}

impl VideoLoop {
    pub const fn is_active(&self) -> bool {
        !matches!(self.mode, VideoLoopMode::Off)
    }

    pub const fn is_off(&self) -> bool {
        !self.is_active()
    }

    /// Clamps loop bounds, start offset, and finite repeat counts to valid ranges for `exposure_len`.
    pub fn sanitize(&mut self, exposure_len: usize) {
        self.repeats = self.repeats.map(|n| n.clamp(1, MAX_FRAMES as u32));
        if exposure_len == 0 {
            self.mode = VideoLoopMode::Off;
            self.from = 0;
            self.to = 0;
            self.start_offset = 0;
            return;
        }
        let last = exposure_len - 1;
        self.from = self.from.min(last);
        self.to = self.to.clamp(self.from, last);
        self.start_offset = self.start_offset.min(MAX_FRAMES);
    }
}

/// Result of resolving a timeline frame index against a track's exposure and [`VideoLoop`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResolvedVideoFrame {
    /// Native non-looped exposure frame index.
    Direct(usize),
    /// Virtually mapped source frame inside an active loop.
    Looped { source: usize, cycle_index: usize, is_cycle_start: bool },
    /// Intentionally blank slot (before `start_offset` or after finite repeats with [`VideoLoopAfterEnd::Blank`]).
    Blank,
}

/// A track's drawings and timing.
///
/// The layer's displayed content surface is a cache of `frame(timeline.current)`, which the engine
/// keeps in sync as the playhead moves; every other reader (render, export, inspect) goes through
/// [`VideoData::frame`] / `Document::frame_at` so a stale cache can never leak into a file.
#[derive(Clone, Debug)]
pub struct VideoData {
    /// Drawings. `cels[0]` is the shared blank cel ([`CelId::EMPTY`]) and never holds pixels.
    pub cels: Vec<Cel>,
    /// `exposure[frame]` = the drawing shown on that frame; `len()` frames.
    pub exposure: Vec<CelId>,
    /// Immutable original footage of a file-backed sequence. COW surfaces share unchanged pixel
    /// tiles with edited cels; blank video layers have no original source.
    pub original_frames: Option<Vec<Surface>>,
    pub source: VideoSource,
    pub fps: f32,
    /// Show the altered (painted) drawings rather than the original footage.
    pub show_altered: bool,
    /// Per-frame visible/opacity/blend overrides (2D animation), applied once in
    /// `Document::frame_at`.
    pub overrides: FrameOverrides,
    /// Optional non-destructive external image sequence backing linked cels.
    pub linked: Option<Arc<LinkedSequence>>,
    /// Non-destructive live loop / cycle configuration for this track.
    pub live_loop: VideoLoop,
    /// Bumped by every cel/exposure/override mutation. Not serialised and not part of `PartialEq`;
    /// it feeds damage detection and the playback cache key.
    #[doc(hidden)]
    pub epoch: u64,
}

impl VideoData {
    /// The one shared blank drawing (`cels[0]`).
    pub const EMPTY: CelId = CelId::EMPTY;

    /// One cel per frame, the shape footage import produces.
    pub fn new(frames: Vec<Surface>, fps: f32) -> Self {
        let format = frames.first().map(Surface::format).unwrap_or(PixelFormat::RGBA8);
        let mut cels = Vec::with_capacity(frames.len().saturating_add(1));
        cels.push(Cel::blank(format));
        let mut exposure = Vec::with_capacity(frames.len());
        for surface in frames {
            cels.push(Cel::from_surface(surface));
            exposure.push(CelId(u32::try_from(cels.len() - 1).unwrap_or(u32::MAX)));
        }
        VideoData {
            cels,
            exposure,
            original_frames: None,
            source: VideoSource::Blank,
            fps,
            show_altered: true,
            overrides: FrameOverrides::default(),
            linked: None,
            live_loop: VideoLoop::default(),
            epoch: 0,
        }
    }

    /// A track from an explicit drawing list and exposure.
    pub fn from_cels(cels: Vec<Cel>, exposure: Vec<CelId>, fps: f32) -> Self {
        VideoData {
            cels,
            exposure,
            original_frames: None,
            source: VideoSource::Blank,
            fps,
            show_altered: true,
            overrides: FrameOverrides::default(),
            linked: None,
            live_loop: VideoLoop::default(),
            epoch: 0,
        }
    }

    /// First and last frame index in `exposure` whose `CelId` is non-empty and whose cel is not blank.
    pub fn drawn_frame_span(&self) -> Option<(usize, usize)> {
        let mut first = None;
        let mut last = 0usize;
        for (idx, &cid) in self.exposure.iter().enumerate() {
            if !cid.is_empty() && self.cel(cid).is_some_and(|c| !c.is_blank()) {
                if first.is_none() {
                    first = Some(idx);
                }
                last = idx;
            }
        }
        first.map(|f| (f, last))
    }

    /// Resolves timeline `frame` against this track's exposure length and [`Self::live_loop`].
    pub fn resolve_frame(&self, frame: usize) -> ResolvedVideoFrame {
        if self.exposure.is_empty() {
            return ResolvedVideoFrame::Blank;
        }
        let last_idx = self.exposure.len() - 1;
        if !self.live_loop.is_active() {
            return ResolvedVideoFrame::Direct(frame.min(last_idx));
        }
        let from = self.live_loop.from.min(last_idx);
        let to = self.live_loop.to.clamp(from, last_idx);
        let span_len = to - from + 1;
        let loop_start = from.saturating_add(self.live_loop.start_offset);
        if frame < loop_start {
            return if self.live_loop.start_offset > 0 {
                ResolvedVideoFrame::Blank
            } else {
                ResolvedVideoFrame::Direct(frame)
            };
        }
        let rel = frame - loop_start;
        match self.live_loop.mode {
            VideoLoopMode::Off => ResolvedVideoFrame::Direct(frame.min(last_idx)),
            VideoLoopMode::Loop => self.resolve_loop_frame(from, to, span_len, last_idx, rel),
            VideoLoopMode::PingPong => {
                if span_len == 1 {
                    self.resolve_loop_frame(from, to, 1, last_idx, rel)
                } else {
                    self.resolve_ping_pong_frame(from, to, span_len, last_idx, rel)
                }
            }
        }
    }

    fn resolve_loop_frame(&self, from: usize, to: usize, span_len: usize, last_idx: usize, rel: usize) -> ResolvedVideoFrame {
        if let Some(n) = self.live_loop.repeats {
            let repeats_n = n.max(1) as usize;
            let total_loop_frames = repeats_n.saturating_mul(span_len);
            if rel >= total_loop_frames {
                return match self.live_loop.after_end {
                    VideoLoopAfterEnd::HoldLast => ResolvedVideoFrame::Looped { source: to, cycle_index: repeats_n, is_cycle_start: false },
                    VideoLoopAfterEnd::Blank => ResolvedVideoFrame::Blank,
                    VideoLoopAfterEnd::Continue => {
                        let post = to.saturating_add(1).saturating_add(rel - total_loop_frames);
                        ResolvedVideoFrame::Direct(post.min(last_idx))
                    }
                };
            }
        }
        let cycle_index = rel / span_len;
        let in_cycle = rel % span_len;
        if self.live_loop.start_offset == 0 && cycle_index == 0 {
            ResolvedVideoFrame::Direct(from + in_cycle)
        } else {
            ResolvedVideoFrame::Looped { source: from + in_cycle, cycle_index, is_cycle_start: in_cycle == 0 }
        }
    }

    fn resolve_ping_pong_frame(&self, from: usize, to: usize, span_len: usize, last_idx: usize, rel: usize) -> ResolvedVideoFrame {
        let half = span_len - 1;
        let period = half.saturating_mul(2);
        if let Some(n) = self.live_loop.repeats {
            let repeats_n = n.max(1) as usize;
            let total_loop_frames = 1usize.saturating_add(repeats_n.saturating_mul(half));
            if rel >= total_loop_frames {
                return match self.live_loop.after_end {
                    VideoLoopAfterEnd::HoldLast => {
                        let end_src = if repeats_n.is_multiple_of(2) { from } else { to };
                        ResolvedVideoFrame::Looped { source: end_src, cycle_index: repeats_n, is_cycle_start: false }
                    }
                    VideoLoopAfterEnd::Blank => ResolvedVideoFrame::Blank,
                    VideoLoopAfterEnd::Continue => {
                        let post = to.saturating_add(1).saturating_add(rel - total_loop_frames);
                        ResolvedVideoFrame::Direct(post.min(last_idx))
                    }
                };
            }
        }
        let pos_in_period = rel % period;
        let source = if pos_in_period <= half { from + pos_in_period } else { from + (period - pos_in_period) };
        let cycle_index = if rel < span_len { 0 } else { 1 + (rel - span_len) / half };
        let is_cycle_start = (rel >= span_len && (rel - span_len).is_multiple_of(half)) || (rel == 0 && self.live_loop.start_offset > 0);
        if self.live_loop.start_offset == 0 && rel < span_len {
            ResolvedVideoFrame::Direct(source)
        } else {
            ResolvedVideoFrame::Looped { source, cycle_index, is_cycle_start }
        }
    }

    /// Source exposure index shown at `frame`, or `None` for intentionally blank loop slots.
    pub fn resolved_source_frame(&self, frame: usize) -> Option<usize> {
        match self.resolve_frame(frame) {
            ResolvedVideoFrame::Direct(s) | ResolvedVideoFrame::Looped { source: s, .. } => Some(s),
            ResolvedVideoFrame::Blank => None,
        }
    }

    /// Effective `CelId` shown at `frame`, honoring [`Self::live_loop`].
    pub fn effective_cel_at(&self, frame: usize) -> Option<CelId> {
        match self.resolved_source_frame(frame) {
            Some(s) => self.cel_at(s),
            None => Some(CelId::EMPTY),
        }
    }

    pub fn len(&self) -> usize {
        self.exposure.len()
    }

    pub fn is_empty(&self) -> bool {
        self.exposure.is_empty()
    }

    pub fn cel(&self, id: CelId) -> Option<&Cel> {
        self.cels.get(usize::try_from(id.0).ok()?)
    }

    pub fn cel_mut(&mut self, id: CelId) -> Option<&mut Cel> {
        let index = usize::try_from(id.0).ok()?;
        self.cels.get_mut(index)
    }

    pub fn cel_at(&self, frame: usize) -> Option<CelId> {
        self.exposure.get(frame).copied()
    }

    /// The drawing shown at `frame` â€” the accessor every renderer and exporter uses.
    pub fn frame(&self, frame: usize) -> Option<&Surface> {
        let id = self.cel_at(frame)?;
        self.cel(id).map(|c| &c.surface)
    }

    /// The drawing shown at `frame`, for painting. Callers that must not change a held drawing
    /// fork it first (see `unlink_at`).
    pub fn frame_mut(&mut self, frame: usize) -> Option<&mut Surface> {
        let id = self.cel_at(frame)?;
        self.cel_mut(id).map(|c| &mut c.surface)
    }

    /// Every drawn slot: `(first frame of the hold, cel id, cel)`.
    pub fn drawings(&self) -> impl Iterator<Item = (usize, CelId, &Cel)> + '_ {
        let mut previous: Option<CelId> = None;
        self.exposure.iter().enumerate().filter_map(move |(frame, id)| {
            if previous == Some(*id) {
                return None;
            }
            previous = Some(*id);
            self.cel(*id).map(|cel| (frame, *id, cel))
        })
    }

    pub fn cels_mut(&mut self) -> impl Iterator<Item = &mut Cel> + '_ {
        self.cels.iter_mut()
    }

    pub fn push_cel(&mut self, cel: Cel) -> CelId {
        let id = CelId(u32::try_from(self.cels.len()).unwrap_or(u32::MAX));
        self.cels.push(cel);
        self.touch();
        id
    }

    /// Insert a blank drawing at `frame`, pushing the rest later. `None` past the end.
    pub fn insert_blank_at(&mut self, frame: usize, format: PixelFormat) -> Option<CelId> {
        if frame > self.exposure.len() {
            return None;
        }
        let id = self.push_cel(Cel::blank(format));
        self.exposure.insert(frame, id);
        Some(id)
    }

    /// Copy the drawing at `frame` into a new cel and show the copy there, leaving any other frame
    /// that held the original untouched.
    pub fn duplicate_cel_at(&mut self, frame: usize) -> Option<CelId> {
        let source = self.cel(self.cel_at(frame)?)?.clone();
        let id = self.push_cel(source);
        *self.exposure.get_mut(frame)? = id;
        Some(id)
    }

    /// Clear `frame` to the shared blank drawing. The drawing itself stays for `compact`.
    pub fn delete_cel_at(&mut self, frame: usize) -> bool {
        let Some(slot) = self.exposure.get_mut(frame) else { return false };
        *slot = Self::EMPTY;
        self.touch();
        true
    }

    /// Fork a held drawing so only `frame` shows the new copy (the x-sheet's `K`).
    pub fn unlink_at(&mut self, frame: usize) -> Option<CelId> {
        let id = self.cel_at(frame)?;
        if id.is_empty() {
            return None;
        }
        self.duplicate_cel_at(frame)
    }

    /// Fork a held drawing from `frame` through the rest of its contiguous hold so later held
    /// frames keep the forked copy (`[A, A, A, A]` split at `2` becomes `[A, A, B, B]`).
    pub fn split_hold_at(&mut self, frame: usize) -> Option<CelId> {
        let id = self.cel_at(frame)?;
        if id.is_empty() {
            return None;
        }
        let source = self.cel(id)?.clone();
        let fork = self.push_cel(source);
        let mut i = frame;
        while self.exposure.get(i) == Some(&id) {
            if let Some(slot) = self.exposure.get_mut(i) {
                *slot = fork;
            }
            i += 1;
        }
        self.touch();
        Some(fork)
    }

    /// Hold `frame`'s drawing one frame longer, pushing the rest later (`+`).
    pub fn extend_hold(&mut self, frame: usize) -> Option<CelId> {
        let id = self.cel_at(frame)?;
        if frame + 1 >= self.exposure.len() {
            self.exposure.push(id);
        } else {
            self.exposure.insert(frame + 1, id);
        }
        self.touch();
        Some(id)
    }

    pub fn extend_hold_by(&mut self, frame: usize, n: usize) -> Option<CelId> {
        if n == 0 {
            return self.cel_at(frame);
        }
        let mut id = self.cel_at(frame)?;
        for _ in 0..n.min(MAX_HOLD) {
            id = self.extend_hold(frame)?;
        }
        Some(id)
    }

    /// Shorten `frame`'s hold by one frame, removing either a matching held frame at `frame` or the
    /// following held frame when standing on the head of a hold (`-`).
    pub fn reduce_hold(&mut self, frame: usize) -> bool {
        if frame >= self.exposure.len() {
            return false;
        }
        if frame > 0 && self.exposure[frame] == self.exposure[frame - 1] {
            self.exposure.remove(frame);
            self.touch();
            return true;
        }
        if frame + 1 < self.exposure.len() && self.exposure[frame + 1] == self.exposure[frame] {
            self.exposure.remove(frame + 1);
            self.touch();
            return true;
        }
        false
    }

    pub fn reduce_hold_by(&mut self, frame: usize, n: usize) -> bool {
        let mut changed = false;
        for _ in 0..n.min(MAX_HOLD) {
            if !self.reduce_hold(frame) {
                break;
            }
            changed = true;
        }
        changed
    }

    /// The first frame after `frame` that shows a different drawing.
    pub fn next_drawing(&self, frame: usize) -> Option<usize> {
        let id = self.cel_at(frame)?;
        self.exposure
            .iter()
            .enumerate()
            .skip(frame.saturating_add(1))
            .find(|(_, other)| **other != id)
            .map(|(i, _)| i)
    }

    /// The first frame before `frame` that shows a different drawing.
    pub fn prev_drawing(&self, frame: usize) -> Option<usize> {
        let id = self.cel_at(frame)?;
        self.exposure
            .iter()
            .enumerate()
            .take(frame)
            .rev()
            .find(|(_, other)| **other != id)
            .map(|(i, _)| i)
    }

    /// The first frame after `frame` whose drawing is of `kind` (flipping to the next key).
    pub fn next_of_kind(&self, frame: usize, kind: CelKind) -> Option<usize> {
        (frame.saturating_add(1)..self.exposure.len()).find(|&i| {
            self.cel(self.exposure[i]).is_some_and(|cel| cel.kind == kind)
        })
    }

    pub fn prev_of_kind(&self, frame: usize, kind: CelKind) -> Option<usize> {
        (0..frame.min(self.exposure.len())).rev().find(|&i| {
            self.cel(self.exposure[i]).is_some_and(|cel| cel.kind == kind)
        })
    }

    /// Insert `n` empty frames at `frame`, pushing the rest later.
    pub fn insert_frames_at(&mut self, frame: usize, n: usize, format: PixelFormat) {
        let n = n.min(MAX_INSERTED_FRAMES);
        if n == 0 {
            return;
        }
        self.ensure_blank(format);
        let at = frame.min(self.exposure.len());
        self.exposure.splice(at..at, std::iter::repeat_n(Self::EMPTY, n));
        self.touch();
    }

    /// Remove `n` frames at `frame`, shortening the track.
    ///
    /// A drawing no remaining frame shows is dropped in the same step (via [`Self::compact`]), so
    /// deleting a frame frees its memory instead of leaving it to the undo states to release.
    pub fn remove_frames_at(&mut self, frame: usize, n: usize) {
        let end = frame.saturating_add(n).min(self.exposure.len());
        let start = frame.min(end);
        if start == end {
            return;
        }
        self.exposure.drain(start..end);
        self.compact();
        self.touch();
    }

    /// Repeat the drawing at `from` `count` times across `from..=to` (a cycle of `count` drawings).
    /// Returns whether the range was valid.
    pub fn cycle(&mut self, from: usize, to: usize, count: usize, format: PixelFormat) -> bool {
        if from > to || to >= self.exposure.len() || count == 0 {
            return false;
        }
        let count = count.min(MAX_INSERTED_FRAMES);
        let Some(source) = self.cel(self.exposure[from]).cloned() else { return false };
        let mut ids = Vec::with_capacity(count);
        for _ in 0..count {
            ids.push(self.push_cel(source.clone()));
        }
        self.exposure.splice(from..=to, ids.iter().copied());
        // Keep the shared blank drawing blank: `push_cel` appends, never touches `cels[0]`.
        self.ensure_blank(format);
        self.touch();
        true
    }

    /// Reverse the drawings in `from..=to`.
    pub fn reverse(&mut self, from: usize, to: usize) -> bool {
        if from > to || to >= self.exposure.len() {
            return false;
        }
        self.exposure[from..=to].reverse();
        self.touch();
        true
    }

    /// Shift the whole exposure by `frames` (positive = later), wrapping around.
    pub fn slip(&mut self, frames: i64) {
        let n = self.exposure.len();
        if n < 2 {
            return;
        }
        let Ok(n_i64) = i64::try_from(n) else { return };
        let by = frames.rem_euclid(n_i64);
        if by == 0 {
            return;
        }
        let Ok(by) = usize::try_from(by) else { return };
        self.exposure.rotate_right(by);
        self.touch();
    }

    /// Drop drawings the exposure no longer shows and renumber the rest. Rewrites `exposure` in the
    /// same pass, so no `CelId` outside this type can go stale without `validate` noticing.
    pub fn compact(&mut self) {
        let Some(blank) = self.cels.first().cloned() else { return };
        let referenced: BTreeSet<u32> = self.exposure.iter().map(|id| id.0).collect();
        if referenced.iter().all(|id| usize::try_from(*id).is_ok_and(|i| i < self.cels.len()))
            && referenced.len() == self.cels.len().saturating_sub(1)
        {
            // Nothing unreferenced: keep the cel order (and so every id) as it is.
            return;
        }
        let mut renumber: BTreeMap<u32, u32> = BTreeMap::new();
        let mut cels = Vec::with_capacity(referenced.len().saturating_add(1));
        cels.push(blank);
        renumber.insert(0, 0);
        for old in referenced {
            if old == 0 {
                continue;
            }
            let Some(cel) = usize::try_from(old).ok().and_then(|i| self.cels.get(i)).cloned() else {
                continue;
            };
            let new = u32::try_from(cels.len()).unwrap_or(u32::MAX);
            renumber.insert(old, new);
            cels.push(cel);
        }
        for slot in &mut self.exposure {
            *slot = CelId(*renumber.get(&slot.0).unwrap_or(&0));
        }
        self.cels = cels;
        self.touch();
    }

    /// Grow or shrink the track to `frames`, keeping the exposure it has. A shrink drops drawings
    /// nothing shows any more, so the memory they held is free again.
    pub fn resize(&mut self, frames: usize, format: PixelFormat) {
        let frames = frames.min(MAX_FRAMES);
        self.ensure_blank(format);
        self.exposure.resize(frames, Self::EMPTY);
        self.overrides.frames.retain(|frame, _| (*frame as usize) < frames);
        self.live_loop.sanitize(self.exposure.len());
        self.compact();
        self.touch();
    }

    /// Make sure `cels[0]` exists (`EMPTY` is always valid afterwards).
    fn ensure_blank(&mut self, format: PixelFormat) {
        if self.cels.is_empty() {
            self.cels.push(Cel::blank(format));
        }
        if self.cels.len() > 1 && !self.cels[0].is_blank() {
            // A wrongly painted blank cel would be shared by every empty frame; make it blank again.
            self.cels[0] = Cel::blank(self.cels[0].surface.format());
        }
    }

    /// Bump the epoch: the cache and damage detector's signal that the track changed.
    pub fn touch(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
    }

    /// Every exposure id must name a cel. A loaded file that fails this is a `FormatError`, never a
    /// panic and never a silently dropped drawing.
    pub fn validate(&self) -> Result<(), String> {
        if self.cels.is_empty() {
            return Err("a track has no drawings at all".to_string());
        }
        if self.exposure.len() > MAX_FRAMES {
            return Err(format!("{} frames is more than the {} allowed", self.exposure.len(), MAX_FRAMES));
        }
        if let Some(bad) = self
            .exposure
            .iter()
            .find(|id| usize::try_from(id.0).map_or(true, |i| i >= self.cels.len()))
        {
            return Err(format!(
                "exposure names drawing {} but the track holds {}",
                bad.0,
                self.cels.len()
            ));
        }
        if let Some(linked) = &self.linked {
            for (cel_idx, cel) in self.cels.iter().enumerate() {
                if let Some(idx) = cel.linked_index
                    && !usize::try_from(idx).is_ok_and(|n| n < linked.files.len())
                {
                    return Err(format!(
                        "cel {cel_idx} references linked frame {idx} but sequence holds {} files",
                        linked.files.len()
                    ));
                }
            }
        }
        Ok(())
    }

    pub fn stats(&self) -> VideoStats {
        let referenced: BTreeSet<u32> = self.exposure.iter().map(|id| id.0).collect();
        let mut tiles = BTreeSet::new();
        let mut tile_refs = 0usize;
        for id in &referenced {
            let Some(cel) = usize::try_from(*id).ok().and_then(|i| self.cels.get(i)) else { continue };
            for (_, tile) in cel.surface.tiles() {
                tile_refs = tile_refs.saturating_add(1);
                tiles.insert(std::sync::Arc::as_ptr(tile) as usize);
            }
        }
        VideoStats {
            cels: self.cels.len(),
            referenced_cels: referenced.len(),
            unique_tiles: tiles.len(),
            tile_refs,
            frames: self.exposure.len(),
        }
    }
}

/// Most frames a track may hold (a 10-minute film at 24 fps is 14 400).
pub const MAX_FRAMES: usize = 100_000;
/// Most frames one command may insert at once.
pub const MAX_INSERTED_FRAMES: usize = 10_000;
/// Most frames one hold command may add.
const MAX_HOLD: usize = 10_000;

// Surfaces aren't `PartialEq` (and pixel comparison would be pointless here), so compare the stack
// by shape, not contents â€” enough for change detection. `epoch` is excluded on purpose: it is a
// change counter, and comparing it would make two equal tracks differ after a no-op edit.
impl PartialEq for VideoData {
    fn eq(&self, o: &Self) -> bool {
        self.cels.len() == o.cels.len()
            && self.cels.iter().zip(&o.cels).all(|(a, b)| a.linked_index == b.linked_index)
            && self.exposure == o.exposure
            && self.original_frames.as_ref().map(Vec::len) == o.original_frames.as_ref().map(Vec::len)
            && self.source == o.source
            && self.fps == o.fps
            && self.show_altered == o.show_altered
            && self.overrides == o.overrides
            && self.linked == o.linked
            && self.live_loop == o.live_loop
    }
}

/// The document timeline.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Timeline {
    /// Frames per second.
    pub fps: f32,
    /// Total number of frames (>= 1).
    pub duration: usize,
    /// The playhead (0-based frame index).
    pub current: usize,
    /// Work-area start frame (inclusive).
    pub work_start: usize,
    /// Work-area end frame (exclusive).
    pub work_end: usize,
    /// Drawing step ("on 2s"/"on 3s"): how many frames one new drawing covers. 1..=24.
    pub step: u32,
    /// Timing notes and beats shown on the x-sheet.
    pub markers: Vec<Marker>,
    /// Frames the audio clips are shifted by (2D animation lip-sync).
    pub audio_offset: i32,
    /// Optional 2D animated camera keyframes (on-demand; `None` until enabled).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera: Option<crate::camera::CameraTrack>,
}

impl Timeline {
    pub fn new(duration: usize, fps: f32) -> Self {
        let d = duration.max(1);
        Timeline {
            fps: valid_fps(fps),
            duration: d,
            current: 0,
            work_start: 0,
            work_end: d,
            step: 1,
            markers: Vec::new(),
            audio_offset: 0,
            camera: None,
        }
    }

    /// Keep every index inside `0..duration`, the work area non-empty, the step in `1..=24`, and
    /// the markers sorted, unique and inside the timeline.
    pub fn clamp(&mut self) {
        self.duration = self.duration.max(1);
        self.fps = valid_fps(self.fps);
        self.current = self.current.min(self.duration - 1);
        self.work_start = self.work_start.min(self.duration - 1);
        self.work_end = self.work_end.clamp(self.work_start + 1, self.duration);
        self.step = self.step.clamp(1, MAX_STEP);
        self.markers.retain(|m| (m.frame as usize) < self.duration);
        self.markers.sort_by_key(|m| m.frame);
        self.markers.dedup_by_key(|m| m.frame);
        if let Some(cam) = &mut self.camera {
            cam.normalize();
        }
    }

    /// Move the playhead `delta` frames, stopping at the first and last frame. Saturating, so it's
    /// safe on any stored timeline, even one loaded with `duration` 0 or `usize::MAX` (#1009).
    pub fn step(&mut self, delta: i64) {
        let n = usize::try_from(delta.unsigned_abs()).unwrap_or(usize::MAX);
        let moved = if delta < 0 { self.current.saturating_sub(n) } else { self.current.saturating_add(n) };
        self.current = moved.min(self.duration.saturating_sub(1));
    }

    /// Step by one drawing (`dir` -1 or 1) at the timeline's current [`Timeline::step`].
    pub fn step_by(&mut self, dir: i32) {
        let delta = i64::from(self.step).saturating_mul(i64::from(dir.signum()));
        self.step(delta);
    }

    /// Playhead time in seconds.
    pub fn time(&self) -> f32 {
        self.current as f32 / self.fps.max(1e-3)
    }

    /// Where the audio clips start, in seconds (`audio_offset` is in frames).
    pub fn audio_start(&self) -> f64 {
        self.audio_offset as f64 / f64::from(self.fps.max(1e-3))
    }
}

impl Default for Timeline {
    fn default() -> Self {
        Timeline::new(1, 30.0)
    }
}

/// Largest drawing step the x-sheet accepts ("on 500s").
pub const MAX_STEP: u32 = 500;

/// A timing note on the x-sheet: a comment, a beat, a cut, or a user marker.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Marker {
    pub frame: u32,
    pub label: String,
    pub color: LabelColor,
    pub kind: MarkerKind,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum MarkerKind {
    #[default]
    Note,
    Beat,
    Cut,
    Custom,
}

/// A usable frame rate: positive and finite, else the 30 fps default.
fn valid_fps(fps: f32) -> f32 {
    if fps.is_finite() && fps > 0.0 { fps } else { 30.0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PixelFormat;

    fn track(frames: usize) -> VideoData {
        let surfaces: Vec<Surface> = (0..frames).map(|_| Surface::new(PixelFormat::RGBA8)).collect();
        VideoData::new(surfaces, 24.0)
    }

    #[test]
    fn new_and_clamp() {
        let t = Timeline::new(0, 0.0);
        assert_eq!(t.duration, 1);
        assert_eq!(t.fps, 30.0);
        assert_eq!(t.step, 1);
        let mut t = Timeline::new(24, 24.0);
        t.current = 100;
        t.work_end = 999;
        t.step = 0;
        t.clamp();
        assert_eq!(t.current, 23);
        assert_eq!(t.work_end, 24);
        assert_eq!(t.step, 1);
        t.step = 300;
        t.clamp();
        assert_eq!(t.step, 300);
        t.step = 500;
        t.clamp();
        assert_eq!(t.step, 500);
        t.step = 501;
        t.clamp();
        assert_eq!(t.step, MAX_STEP);
        assert!((t.time() - 23.0 / 24.0).abs() < 1e-6);
    }

    /// #1009: stepping never panics or leaves the timeline, whatever was stored.
    #[test]
    fn step_saturates_at_both_ends() {
        let mut t = Timeline::new(3, 24.0);
        t.step(-1);
        assert_eq!(t.current, 0);
        t.step(1);
        t.step(i64::MAX);
        assert_eq!(t.current, 2);
        t.step(i64::MIN);
        assert_eq!(t.current, 0);
        for duration in [0, usize::MAX] {
            let mut t = Timeline { fps: f32::INFINITY, duration, current: usize::MAX, ..Default::default() };
            t.step(1);
            assert_eq!(t.current, duration.saturating_sub(1));
            t.clamp();
            assert_eq!(t.fps, 30.0);
            assert!(t.current < t.duration);
        }
    }

    #[test]
    fn round_trips() {
        let mut t = Timeline::new(48, 25.0);
        t.step = 2;
        t.markers.push(Marker { frame: 4, label: "boom".into(), color: LabelColor::Red, kind: MarkerKind::Beat });
        t.clamp();
        let j = serde_json::to_string(&t).expect("timeline serialises");
        let back: Timeline = serde_json::from_str(&j).expect("timeline deserialises");
        assert_eq!(back, t);
    }

    #[test]
    fn older_timeline_without_new_fields_loads() {
        let t: Timeline = serde_json::from_str(r#"{"fps":24.0,"duration":12,"current":3,"workStart":0,"workEnd":12}"#)
            .expect("old timeline loads");
        assert_eq!(t.step, 1);
        assert!(t.markers.is_empty());
        assert_eq!(t.audio_offset, 0);
    }

    #[test]
    fn every_empty_frame_shares_one_blank_cel() {
        let mut v = VideoData::from_cels(vec![Cel::blank(PixelFormat::RGBA8)], Vec::new(), 24.0);
        v.resize(1440, PixelFormat::RGBA8);
        assert_eq!(v.cels.len(), 1);
        assert!(v.exposure.iter().all(|id| *id == VideoData::EMPTY));
        let stats = v.stats();
        assert_eq!(stats.cels, 1);
        assert_eq!(stats.referenced_cels, 1);
        assert_eq!(v.frame(1440 - 1).map(Surface::tile_count), Some(0));
    }

    #[test]
    fn drawing_on_an_empty_slot_forks_a_drawing() {
        let mut v = track(1);
        v.resize(4, PixelFormat::RGBA8);
        let forked = v.unlink_at(2);
        assert!(forked.is_none(), "the shared blank cel is not forked by unlinking");
        let id = v.insert_blank_at(2, PixelFormat::RGBA8).expect("slot exists");
        assert_eq!(v.cel_at(2), Some(id));
        assert_eq!(v.cel_at(1), Some(VideoData::EMPTY));
        assert_ne!(v.cel_at(3), Some(id));
    }

    #[test]
    fn a_hold_is_one_drawing_shown_twice() {
        let mut v = track(2);
        let id = v.cel_at(0).expect("frame 0");
        assert!(v.extend_hold(0).is_some());
        assert_eq!(v.exposure[..2], [id, id]);
        assert_eq!(v.exposure.len(), 3);
        assert!(v.reduce_hold(1));
        assert_eq!(v.exposure.len(), 2);
        assert!(!v.reduce_hold(1), "frame 1 no longer holds frame 0");
    }

    #[test]
    fn unlink_forks_only_the_named_frame() {
        let mut v = track(2);
        assert!(v.extend_hold(0).is_some());
        let held = v.cel_at(0).expect("frame 0");
        assert_eq!(v.cel_at(1), Some(held));
        let forked = v.unlink_at(1).expect("a real drawing forks");
        assert_ne!(v.cel_at(0), Some(forked));
        assert_eq!(v.cel_at(1), Some(forked));
        assert_eq!(v.cel_at(0), Some(held));
    }

    #[test]
    fn compact_keeps_referenced_drawings_and_renumbers() {
        let mut v = track(4);
        v.delete_cel_at(1);
        v.delete_cel_at(2);
        let kept = v.cel_at(0).expect("frame 0");
        v.compact();
        assert!(v.validate().is_ok());
        assert_eq!(v.cel_at(0).map(|id| id.is_empty()), Some(kept.is_empty()));
        assert_eq!(v.cels.len(), 3, "the blank cel and the two drawings still shown");
        assert_eq!(v.stats().cels, 3);
        assert_eq!(v.stats().referenced_cels, 3);
    }

    #[test]
    fn hostile_exposure_is_a_validation_error_not_a_panic() {
        let v = VideoData::from_cels(vec![Cel::blank(PixelFormat::RGBA8)], vec![CelId(7)], 24.0);
        let err = v.validate().expect_err("id past the last drawing");
        assert!(err.contains('7'), "the message names the bad id: {err}");
        assert!(v.frame(0).is_none());
        assert!(v.frame(usize::MAX).is_none());
    }

    #[test]
    fn overrides_are_clamped_and_dropped_when_empty() {
        let mut o = FrameOverrides::default();
        o.set(3, FrameOverride { opacity: Some(f32::NAN), ..Default::default() });
        assert!(o.at(3).is_none(), "NaN opacity is refused, so nothing is stored");
        o.set(3, FrameOverride { opacity: Some(2.0), ..Default::default() });
        assert_eq!(o.at(3).and_then(|f| f.opacity), Some(1.0));
        o.set(4, FrameOverride { visible: Some(false), ..Default::default() });
        o.shift_from(3, 1, 10);
        assert!(o.at(3).is_none());
        assert!(o.at(5).is_some());
        assert!(o.clear(4));
        assert!(!o.clear(4));
    }

    #[test]
    fn slip_rotates_and_reverse_reverses() {
        let mut v = track(3);
        let ids: Vec<CelId> = v.exposure.clone();
        v.reverse(0, 2);
        assert_eq!(v.exposure, vec![ids[2], ids[1], ids[0]]);
        v.slip(1);
        assert_eq!(v.exposure, vec![ids[0], ids[2], ids[1]]);
        v.slip(-1);
        assert_eq!(v.exposure, vec![ids[2], ids[1], ids[0]]);
    }

    #[test]
    fn commands_refuse_bad_ranges() {
        let mut v = track(2);
        assert!(!v.reverse(1, 0));
        assert!(!v.reverse(0, 5));
        assert!(!v.cycle(1, 0, 2, PixelFormat::RGBA8));
        assert!(!v.cycle(0, 9, 2, PixelFormat::RGBA8));
        assert!(!v.cycle(0, 1, 0, PixelFormat::RGBA8));
        assert!(v.insert_blank_at(9, PixelFormat::RGBA8).is_none());
        assert!(!v.delete_cel_at(9));
        assert!(v.next_drawing(1).is_none());
        assert_eq!(v.next_of_kind(0, CelKind::Breakdown), None);
    }

    #[test]
    fn epoch_ticks_on_change_and_stays_out_of_equality() {
        let mut a = track(2);
        let b = a.clone();
        assert_eq!(a, b);
        a.touch();
        assert_eq!(a, b, "the epoch is a counter, not state");
        assert_ne!(a.epoch, b.epoch);
    }

    #[test]
    fn reduce_hold_works_from_head_and_split_hold_forks_tail() {
        let mut v = track(2);
        let a = v.cel_at(0).expect("frame 0");
        let b = v.cel_at(1).expect("frame 1");
        assert!(v.extend_hold(0).is_some());
        assert_eq!(v.exposure, vec![a, a, b]);
        assert!(v.reduce_hold(0), "head of hold reduces the following held frame");
        assert_eq!(v.exposure, vec![a, b]);
        assert!(!v.reduce_hold(0), "single frame no longer has a hold to reduce");

        let mut h = track(1);
        let orig = h.cel_at(0).expect("frame 0");
        assert!(h.extend_hold_by(0, 3).is_some());
        assert_eq!(h.exposure, vec![orig, orig, orig, orig]);
        let forked = h.split_hold_at(2).expect("split hold at 2");
        assert_ne!(forked, orig);
        assert_eq!(h.exposure, vec![orig, orig, forked, forked]);
    }

    #[test]
    fn linked_sequence_serde_sanitize_and_validation() {
        let mut seq: LinkedSequence = serde_json::from_str(r#"{"baseDir":"frames","files":["a.png","b.png"]}"#).expect("deserialize");
        assert_eq!(seq.scale, 1.0);
        assert_eq!(seq.transform, LinkedSequence::IDENTITY_TRANSFORM);
        assert!(!seq.center_align);

        seq.scale = 5.0;
        seq.transform[0] = f64::NAN;
        seq.sanitize();
        assert_eq!(seq.scale, 1.0);
        assert_eq!(seq.transform[0], 1.0);

        seq.scale = 0.001;
        seq.sanitize();
        assert_eq!(seq.scale, 0.05);

        let mut linked_cel = Cel::blank(PixelFormat::RGBA8);
        assert!(linked_cel.is_blank());
        linked_cel.linked_index = Some(1);
        assert!(!linked_cel.is_blank(), "a linked cel is not blank even before rasterizing");

        let mut v = VideoData::from_cels(vec![Cel::blank(PixelFormat::RGBA8), linked_cel], vec![CelId(1)], 24.0);
        v.linked = Some(Arc::new(seq.clone()));
        assert!(v.validate().is_ok());

        let v2 = v.clone();
        assert_eq!(v, v2);
        let mut modified_seq = seq;
        modified_seq.center_align = true;
        v.linked = Some(Arc::new(modified_seq));
        assert_ne!(v, v2);

        v.cels[1].linked_index = Some(99);
        assert!(v.validate().is_err());
    }

    fn assert_loop_mode_and_after_end(v: &mut VideoData) {
        v.live_loop = VideoLoop {
            mode: VideoLoopMode::Loop,
            from: 2,
            to: 4,
            repeats: None,
            start_offset: 0,
            after_end: VideoLoopAfterEnd::HoldLast,
        };
        let forever: Vec<_> = (0..=8).map(|f| v.resolve_frame(f)).collect();
        assert_eq!(
            forever,
            [
                ResolvedVideoFrame::Direct(0),
                ResolvedVideoFrame::Direct(1),
                ResolvedVideoFrame::Direct(2),
                ResolvedVideoFrame::Direct(3),
                ResolvedVideoFrame::Direct(4),
                ResolvedVideoFrame::Looped { source: 2, cycle_index: 1, is_cycle_start: true },
                ResolvedVideoFrame::Looped { source: 3, cycle_index: 1, is_cycle_start: false },
                ResolvedVideoFrame::Looped { source: 4, cycle_index: 1, is_cycle_start: false },
                ResolvedVideoFrame::Looped { source: 2, cycle_index: 2, is_cycle_start: true },
            ]
        );

        v.live_loop.repeats = Some(2);
        v.live_loop.after_end = VideoLoopAfterEnd::HoldLast;
        assert_eq!(v.resolve_frame(8), ResolvedVideoFrame::Looped { source: 4, cycle_index: 2, is_cycle_start: false });
        v.live_loop.after_end = VideoLoopAfterEnd::Blank;
        assert_eq!((v.resolve_frame(8), v.resolved_source_frame(8), v.effective_cel_at(8)), (ResolvedVideoFrame::Blank, None, Some(CelId::EMPTY)));
        v.live_loop.after_end = VideoLoopAfterEnd::Continue;
        assert_eq!((v.resolve_frame(8), v.resolve_frame(9)), (ResolvedVideoFrame::Direct(5), ResolvedVideoFrame::Direct(6)));

        v.live_loop.start_offset = 2;
        v.live_loop.repeats = None;
        assert_eq!(
            [v.resolve_frame(0), v.resolve_frame(3), v.resolve_frame(4), v.resolve_frame(5)],
            [
                ResolvedVideoFrame::Blank,
                ResolvedVideoFrame::Blank,
                ResolvedVideoFrame::Looped { source: 2, cycle_index: 0, is_cycle_start: true },
                ResolvedVideoFrame::Looped { source: 3, cycle_index: 0, is_cycle_start: false },
            ]
        );
    }

    fn assert_ping_pong_and_sanitize(v: &mut VideoData) {
        v.live_loop = VideoLoop {
            mode: VideoLoopMode::PingPong,
            from: 2,
            to: 4,
            repeats: None,
            start_offset: 0,
            after_end: VideoLoopAfterEnd::HoldLast,
        };
        let pp: Vec<_> = (2..=8).map(|f| v.resolve_frame(f)).collect();
        assert_eq!(
            pp,
            [
                ResolvedVideoFrame::Direct(2),
                ResolvedVideoFrame::Direct(3),
                ResolvedVideoFrame::Direct(4),
                ResolvedVideoFrame::Looped { source: 3, cycle_index: 1, is_cycle_start: true },
                ResolvedVideoFrame::Looped { source: 2, cycle_index: 1, is_cycle_start: false },
                ResolvedVideoFrame::Looped { source: 3, cycle_index: 2, is_cycle_start: true },
                ResolvedVideoFrame::Looped { source: 4, cycle_index: 2, is_cycle_start: false },
            ]
        );

        v.live_loop.repeats = Some(1);
        assert_eq!(
            (v.resolve_frame(4), v.resolve_frame(5)),
            (ResolvedVideoFrame::Direct(4), ResolvedVideoFrame::Looped { source: 4, cycle_index: 1, is_cycle_start: false })
        );
        v.live_loop.repeats = Some(2);
        assert_eq!(
            (v.resolve_frame(6), v.resolve_frame(7)),
            (
                ResolvedVideoFrame::Looped { source: 2, cycle_index: 1, is_cycle_start: false },
                ResolvedVideoFrame::Looped { source: 2, cycle_index: 2, is_cycle_start: false },
            )
        );
        v.live_loop.after_end = VideoLoopAfterEnd::Blank;
        assert_eq!(v.resolve_frame(7), ResolvedVideoFrame::Blank);
        v.live_loop.after_end = VideoLoopAfterEnd::Continue;
        assert_eq!(v.resolve_frame(7), ResolvedVideoFrame::Direct(5));

        v.live_loop.repeats = Some(0);
        v.resize(4, PixelFormat::RGBA8);
        assert_eq!((v.live_loop.from, v.live_loop.to, v.live_loop.repeats), (2, 3, Some(1)));
        v.resize(0, PixelFormat::RGBA8);
        assert_eq!((v.live_loop.mode, v.live_loop.from, v.live_loop.to, v.live_loop.start_offset), (VideoLoopMode::Off, 0, 0, 0));
    }

    #[test]
    fn video_live_loop_resolves_loop_ping_pong_offset_and_after_end() {
        let mut v = track(12);
        for f in 2..=4 {
            v.frame_mut(f).unwrap().write_pixel(0, 0, &[1.0, 0.0, 0.0, 1.0]);
        }
        assert_eq!(v.drawn_frame_span(), Some((2, 4)));
        assert_eq!(
            [v.resolve_frame(0), v.resolve_frame(5), v.resolve_frame(99)],
            [ResolvedVideoFrame::Direct(0), ResolvedVideoFrame::Direct(5), ResolvedVideoFrame::Direct(11)]
        );
        assert_loop_mode_and_after_end(&mut v);
        assert_ping_pong_and_sanitize(&mut v);
    }
}
