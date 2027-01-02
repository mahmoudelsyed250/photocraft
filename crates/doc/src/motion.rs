//! Unified scalar keyframe curve model for per-layer animated transforms (Position X/Y, Depth Z,
//! Scale X/Y, Rotation, Opacity, Pivot) and keyable [`LayerAnimFx`] scalar channels.
//!
//! Pure data and deterministic evaluation; rendering lives in the compositors and editing commands
//! live in `photocraft-engine`.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};

use photocraft_geom::Affine;
use serde::{Deserialize, Serialize};

use crate::adjust::Adjustment;
use crate::anim_fx::{
    LayerAnimFx, MAX_ANIM_FX_AMPLITUDE_PX, MAX_ANIM_FX_FREQ_HZ, MAX_ANIM_FX_SPEED, MAX_CEL_RIM_INTENSITY, MAX_CEL_RIM_WIDTH_PX,
    MAX_CEL_SHADOW_WIDTH_PX, MAX_DRIFT_SPEED_PX_S, MAX_LINE_BOIL_AMPLITUDE_PX, MAX_LINE_BOIL_SCALE_PX, MAX_WATER_AMP_PX, MAX_WAVELENGTH_PX,
    MIN_LINE_BOIL_SCALE_PX, MIN_WAVELENGTH_PX,
};
use crate::camera::{CameraInterp, MAX_DEPTH_Z, clamp_depth_z};

/// Upper bound on keyframes stored in a single [`ScalarTrack`].
pub const MAX_SCALAR_KEYS: usize = 50_000;
/// Upper bound on keyable channels stored in a single [`LayerMotion`].
pub const MAX_MOTION_CHANNELS: usize = 64;
/// Maximum absolute position / pivot offset in document pixels along each axis.
pub const MAX_MOTION_OFFSET_PX: f32 = 100_000.0;
/// Minimum allowed per-axis layer scale factor.
pub const MIN_MOTION_SCALE: f32 = 0.01;
/// Maximum allowed per-axis layer scale factor.
pub const MAX_MOTION_SCALE: f32 = 100.0;
/// Maximum absolute unwrapped rotation angle in degrees.
pub const MAX_MOTION_ROTATION_DEG: f32 = 36_000.0;
/// Maximum valid frame index for scalar keyframe tracks (`0..=MAX_KEY_FRAME`).
pub const MAX_KEY_FRAME: u32 = crate::video::MAX_FRAMES.saturating_sub(1) as u32;

/// Extracted relative-frame slice of a [`ScalarTrack`] for copy/paste/duplicate/cycle operations.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ScalarTrackClip {
    pub keys: Vec<ScalarKey>,
}

/// Extracted relative-frame slice of a [`LayerMotion`] (all channels + spatial path handles).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct LayerMotionClip {
    pub tracks: BTreeMap<AnimChannelId, ScalarTrackClip>,
    pub spatial_handles: BTreeMap<u32, SpatialPathHandle>,
}

impl LayerMotionClip {
    pub fn is_empty(&self) -> bool {
        self.tracks.values().all(|t| t.keys.is_empty()) && self.spatial_handles.is_empty()
    }
}

fn finite_clamp(v: f32, fallback: f32, min: f32, max: f32) -> f32 {
    let base = if v.is_finite() {
        v
    } else if fallback.is_finite() {
        fallback
    } else {
        0.0
    };
    if !min.is_finite() || !max.is_finite() {
        return base;
    }
    let (lo, hi) = if min <= max { (min, max) } else { (max, min) };
    base.clamp(lo, hi)
}

fn canon_bits(v: f32) -> u32 {
    if v.is_nan() || v == 0.0 { 0.0f32.to_bits() } else { v.to_bits() }
}

fn default_true() -> bool {
    true
}

fn is_zero_f32(v: &f32) -> bool {
    *v == 0.0
}

/// Spatial cubic Bezier tangent offsets (in parent-local pixels) attached to a position keyframe.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct SpatialPathHandle {
    pub in_tan: [f32; 2],
    pub out_tan: [f32; 2],
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub broken: bool,
}

impl SpatialPathHandle {
    /// True when both incoming and outgoing spatial tangent offsets are effectively zero.
    pub fn is_zero(&self) -> bool {
        self.in_tan[0].abs() < 1e-4
            && self.in_tan[1].abs() < 1e-4
            && self.out_tan[0].abs() < 1e-4
            && self.out_tan[1].abs() < 1e-4
    }

    /// Replaces non-finite tangent components with `0.0` and clamps finite values to `±MAX_MOTION_OFFSET_PX`.
    pub fn sanitize(&mut self) {
        self.in_tan[0] = finite_clamp(self.in_tan[0], 0.0, -MAX_MOTION_OFFSET_PX, MAX_MOTION_OFFSET_PX);
        self.in_tan[1] = finite_clamp(self.in_tan[1], 0.0, -MAX_MOTION_OFFSET_PX, MAX_MOTION_OFFSET_PX);
        self.out_tan[0] = finite_clamp(self.out_tan[0], 0.0, -MAX_MOTION_OFFSET_PX, MAX_MOTION_OFFSET_PX);
        self.out_tan[1] = finite_clamp(self.out_tan[1], 0.0, -MAX_MOTION_OFFSET_PX, MAX_MOTION_OFFSET_PX);
    }
}

/// One scalar keyframe at 0-based `frame`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ScalarKey {
    pub frame: u32,
    pub value: f32,
    pub interp: CameraInterp,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub breakdown: bool,
}

impl Default for ScalarKey {
    fn default() -> Self {
        Self { frame: 0, value: 0.0, interp: CameraInterp::Linear, breakdown: false }
    }
}

impl ScalarKey {
    /// Replaces non-finite values with `default`, clamps to `min..=max`, and sanitizes `interp`.
    pub fn sanitize_with(&mut self, default: f32, min: f32, max: f32) {
        self.value = finite_clamp(self.value, default, min, max);
        self.interp = self.interp.sanitized();
    }

    /// Feeds canonicalized fields into a hasher (treating `-0.0` and `NaN` as `0.0`).
    pub fn hash_into(&self, h: &mut impl Hasher) {
        self.frame.hash(h);
        canon_bits(self.value).hash(h);
        self.interp.hash(h);
        self.breakdown.hash(h);
    }
}

/// Curve extrapolation mode before the first key or after the last key.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum InfinityMode {
    #[default]
    Constant,
    Cycle,
    CycleOffset,
    Oscillate,
}

impl InfinityMode {
    pub const ALL: [Self; 4] = [Self::Constant, Self::Cycle, Self::CycleOffset, Self::Oscillate];

    pub const fn is_constant(&self) -> bool {
        matches!(self, Self::Constant)
    }

    pub const fn id(self) -> &'static str {
        match self {
            Self::Constant => "constant",
            Self::Cycle => "cycle",
            Self::CycleOffset => "cycleOffset",
            Self::Oscillate => "oscillate",
        }
    }

    pub fn from_id(s: &str) -> Option<Self> {
        match s {
            "constant" | "Constant" => Some(Self::Constant),
            "cycle" | "Cycle" => Some(Self::Cycle),
            "cycleOffset" | "cycle_offset" | "CycleOffset" => Some(Self::CycleOffset),
            "oscillate" | "Oscillate" => Some(Self::Oscillate),
            _ => None,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Constant => "Constant",
            Self::Cycle => "Cycle",
            Self::CycleOffset => "Cycle + Offset",
            Self::Oscillate => "Oscillate",
        }
    }
}

/// Chronologically ordered list of [`ScalarKey`] entries for one animated scalar channel.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ScalarTrack {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub keys: Vec<ScalarKey>,
    #[serde(default, skip_serializing_if = "InfinityMode::is_constant")]
    pub pre_infinity: InfinityMode,
    #[serde(default, skip_serializing_if = "InfinityMode::is_constant")]
    pub post_infinity: InfinityMode,
}

impl ScalarTrack {
    pub fn from_keys(keys: Vec<ScalarKey>) -> Self {
        Self { keys, ..Self::default() }
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    pub fn len(&self) -> usize {
        self.keys.len()
    }

    /// Sanitizes every keyframe, sorts by `frame`, deduplicates same-frame entries keeping the
    /// last occurrence, and caps the track at [`MAX_SCALAR_KEYS`].
    pub fn normalize(&mut self, default: f32, min: f32, max: f32) {
        for key in &mut self.keys {
            key.sanitize_with(default, min, max);
        }
        self.keys.sort_by_key(|k| k.frame);
        let mut deduped: Vec<ScalarKey> = Vec::with_capacity(self.keys.len().min(MAX_SCALAR_KEYS));
        for key in self.keys.drain(..) {
            if let Some(last) = deduped.last_mut()
                && last.frame == key.frame
            {
                *last = key;
            } else if deduped.len() < MAX_SCALAR_KEYS {
                deduped.push(key);
            }
        }
        self.keys = deduped;
    }

    /// Inserts or replaces the keyframe at `key.frame`, keeping keys sorted and sanitized.
    pub fn set_key(&mut self, mut key: ScalarKey, default: f32, min: f32, max: f32) {
        key.sanitize_with(default, min, max);
        let pos = self.keys.partition_point(|k| k.frame < key.frame);
        if let Some(existing) = self.keys.get_mut(pos)
            && existing.frame == key.frame
        {
            *existing = key;
        } else if self.keys.len() < MAX_SCALAR_KEYS {
            self.keys.insert(pos, key);
        }
    }

    /// Removes the keyframe at `frame`, returning `true` when one was present.
    pub fn delete_key(&mut self, frame: u32) -> bool {
        let before = self.keys.len();
        self.keys.retain(|k| k.frame != frame);
        self.keys.len() != before
    }

    /// Returns the keyframe authored directly on `frame`, if any.
    pub fn key_at(&self, frame: u32) -> Option<&ScalarKey> {
        self.keys.binary_search_by_key(&frame, |k| k.frame).ok().and_then(|i| self.keys.get(i))
    }

    /// Returns a mutable reference to the keyframe authored directly on `frame`, if any.
    pub fn key_at_mut(&mut self, frame: u32) -> Option<&mut ScalarKey> {
        self.keys.binary_search_by_key(&frame, |k| k.frame).ok().and_then(|i| self.keys.get_mut(i))
    }

    /// Latest keyframe strictly before `frame`, if any.
    pub fn prev_key_frame(&self, frame: u32) -> Option<u32> {
        let idx = self.keys.partition_point(|k| k.frame < frame);
        idx.checked_sub(1).and_then(|i| self.keys.get(i)).map(|k| k.frame)
    }

    /// Earliest keyframe strictly after `frame`, if any.
    pub fn next_key_frame(&self, frame: u32) -> Option<u32> {
        let idx = self.keys.partition_point(|k| k.frame <= frame);
        self.keys.get(idx).map(|k| k.frame)
    }

    /// Evaluates one interior segment `[first..=last]` in linear or `ln(v)` space, resolving
    /// [`CameraInterp::Auto`] dynamically from adjacent keys.
    fn eval_in_range_space(&self, f: f64, fallback: f32, min: f32, max: f32, log_space: bool) -> f64 {
        let to_space = |v: f32| -> f64 {
            let c = finite_clamp(v, fallback, min, max);
            if log_space { f64::from(c.max(1e-6)).ln() } else { f64::from(c) }
        };
        let idx = self.keys.partition_point(|k| f64::from(k.frame) <= f);
        if idx == 0 {
            return self.keys.first().map_or_else(|| to_space(fallback), |k| to_space(k.value));
        }
        if idx >= self.keys.len() {
            return self.keys.last().map_or_else(|| to_space(fallback), |k| to_space(k.value));
        }
        let (Some(a), Some(b)) = (self.keys.get(idx - 1), self.keys.get(idx)) else {
            return to_space(fallback);
        };
        let va = to_space(a.value);
        let vb = to_space(b.value);
        let span = b.frame.saturating_sub(a.frame);
        if span == 0 {
            return va;
        }
        let raw_t = ((f - f64::from(a.frame)) / f64::from(span)).clamp(0.0, 1.0);
        let u = if a.interp == CameraInterp::Auto {
            let prev = idx.checked_sub(2).and_then(|p| self.keys.get(p)).map(|k| (f64::from(k.frame), to_space(k.value)));
            let next2 = self.keys.get(idx + 1).map(|k| (f64::from(k.frame), to_space(k.value)));
            let (cp1, cp2) = crate::camera::compute_auto_bezier_cps(
                prev,
                (f64::from(a.frame), va),
                (f64::from(b.frame), vb),
                next2,
            );
            CameraInterp::Bezier { cp1, cp2 }.eval_f64(raw_t)
        } else {
            a.interp.eval_f64(raw_t)
        };
        va + (vb - va) * u
    }

    fn eval_internal(&self, frame: f64, fallback: f32, min: f32, max: f32, log_space: bool) -> f32 {
        if self.keys.is_empty() {
            return finite_clamp(fallback, fallback, min, max);
        }
        let (Some(first), Some(last)) = (self.keys.first(), self.keys.last()) else {
            return finite_clamp(fallback, fallback, min, max);
        };
        let f = if frame.is_finite() { frame } else { 0.0 };
        let f_first = f64::from(first.frame);
        let f_last = f64::from(last.frame);
        let span = f_last - f_first;

        let space_val = if self.keys.len() == 1 || span <= 0.0 {
            let v = finite_clamp(first.value, fallback, min, max);
            if log_space { f64::from(v.max(1e-6)).ln() } else { f64::from(v) }
        } else if f < f_first {
            match self.pre_infinity {
                InfinityMode::Constant => self.eval_in_range_space(f_first, fallback, min, max, log_space),
                InfinityMode::Cycle => {
                    let wrapped = (f - f_first).rem_euclid(span);
                    self.eval_in_range_space(f_first + wrapped, fallback, min, max, log_space)
                }
                InfinityMode::CycleOffset => {
                    let cycles = ((f - f_first) / span).floor();
                    let wrapped = (f - f_first).rem_euclid(span);
                    let v0 = self.eval_in_range_space(f_first, fallback, min, max, log_space);
                    let v1 = self.eval_in_range_space(f_last, fallback, min, max, log_space);
                    self.eval_in_range_space(f_first + wrapped, fallback, min, max, log_space) + cycles * (v1 - v0)
                }
                InfinityMode::Oscillate => {
                    let period = 2.0 * span;
                    let phase = (f - f_first).rem_euclid(period);
                    let folded = if phase <= span { phase } else { period - phase };
                    self.eval_in_range_space(f_first + folded, fallback, min, max, log_space)
                }
            }
        } else if f > f_last {
            match self.post_infinity {
                InfinityMode::Constant => self.eval_in_range_space(f_last, fallback, min, max, log_space),
                InfinityMode::Cycle => {
                    let wrapped = (f - f_first).rem_euclid(span);
                    self.eval_in_range_space(f_first + wrapped, fallback, min, max, log_space)
                }
                InfinityMode::CycleOffset => {
                    let cycles = ((f - f_first) / span).floor();
                    let wrapped = (f - f_first).rem_euclid(span);
                    let v0 = self.eval_in_range_space(f_first, fallback, min, max, log_space);
                    let v1 = self.eval_in_range_space(f_last, fallback, min, max, log_space);
                    self.eval_in_range_space(f_first + wrapped, fallback, min, max, log_space) + cycles * (v1 - v0)
                }
                InfinityMode::Oscillate => {
                    let period = 2.0 * span;
                    let phase = (f - f_first).rem_euclid(period);
                    let folded = if phase <= span { phase } else { period - phase };
                    self.eval_in_range_space(f_first + folded, fallback, min, max, log_space)
                }
            }
        } else {
            self.eval_in_range_space(f, fallback, min, max, log_space)
        };

        let out = if log_space { space_val.exp() } else { space_val };
        finite_clamp(out as f32, fallback, min, max)
    }

    /// Evaluates the curve at fractional `frame`, honoring [`InfinityMode`] and clamping to `min..=max`.
    pub fn eval_at_f64(&self, frame: f64, fallback: f32, min: f32, max: f32) -> f32 {
        self.eval_internal(frame, fallback, min, max, false)
    }

    /// Evaluates the curve in log space (`ln(v)` / `exp(...)`), used for perceptually uniform Zoom.
    pub fn eval_log_at_f64(&self, frame: f64, fallback: f32, min: f32, max: f32) -> f32 {
        self.eval_internal(frame, fallback, min, max, true)
    }

    /// Evaluates the curve at integer `frame`.
    pub fn eval_at(&self, frame: usize, fallback: f32, min: f32, max: f32) -> f32 {
        self.eval_at_f64(frame as f64, fallback, min, max)
    }

    /// Resolves a live [`CameraInterp::Auto`] segment `(seg_idx -> seg_idx + 1)` into its exact
    /// pre-mutation [`CameraInterp::Bezier`] control points using adjacent keyframes.
    fn auto_segment_bezier(&self, seg_idx: usize, to_space: &impl Fn(f32) -> f64) -> Option<CameraInterp> {
        let cur = self.keys.get(seg_idx)?;
        let next = self.keys.get(seg_idx + 1)?;
        let prev = seg_idx.checked_sub(1).and_then(|p| self.keys.get(p)).map(|k| (f64::from(k.frame), to_space(k.value)));
        let next2 = self.keys.get(seg_idx + 2).map(|k| (f64::from(k.frame), to_space(k.value)));
        let (cp1, cp2) = crate::camera::compute_auto_bezier_cps(
            prev,
            (f64::from(cur.frame), to_space(cur.value)),
            (f64::from(next.frame), to_space(next.value)),
            next2,
        );
        Some(CameraInterp::Bezier { cp1, cp2 })
    }

    /// Inserts a key at `frame` preserving the exact curve shape via De Casteljau subdivision.
    /// Returns `false` if a key already exists at `frame` or the track is at capacity.
    #[allow(clippy::too_many_arguments)]
    pub fn insert_key_preserving_curve(
        &mut self,
        frame: u32,
        fallback: f32,
        default: f32,
        min: f32,
        max: f32,
        log_space: bool,
        default_interp: CameraInterp,
    ) -> bool {
        if self.key_at(frame).is_some() || self.keys.len() >= MAX_SCALAR_KEYS {
            return false;
        }
        let val = self.eval_internal(f64::from(frame), fallback, min, max, log_space);
        let pos = self.keys.partition_point(|k| k.frame < frame);
        if pos > 0 && pos < self.keys.len() {
            let (Some(a), Some(b)) = (self.keys.get(pos - 1).copied(), self.keys.get(pos).copied()) else {
                return false;
            };
            let span = b.frame.saturating_sub(a.frame);
            if span > 0 {
                let raw_t = (f64::from(frame - a.frame) / f64::from(span)).clamp(0.0, 1.0);
                let to_space = |v: f32| -> f64 {
                    let c = finite_clamp(v, fallback, min, max);
                    if log_space { f64::from(c.max(1e-6)).ln() } else { f64::from(c) }
                };
                let prev_frozen = pos
                    .checked_sub(2)
                    .filter(|&i| self.keys.get(i).is_some_and(|k| k.interp == CameraInterp::Auto))
                    .and_then(|i| self.auto_segment_bezier(i, &to_space));
                let next_frozen = (pos + 1 < self.keys.len())
                    .then_some(pos)
                    .filter(|&i| self.keys.get(i).is_some_and(|k| k.interp == CameraInterp::Auto))
                    .and_then(|i| self.auto_segment_bezier(i, &to_space));
                let effective = if a.interp == CameraInterp::Auto {
                    self.auto_segment_bezier(pos - 1, &to_space).unwrap_or(a.interp)
                } else {
                    a.interp
                };
                let (left_interp, right_interp) = effective.split_at(raw_t);
                if let Some((interp, prev2_mut)) = prev_frozen.zip(pos.checked_sub(2).and_then(|i| self.keys.get_mut(i))) {
                    prev2_mut.interp = interp;
                }
                if let Some(prev_mut) = self.keys.get_mut(pos - 1) {
                    prev_mut.interp = left_interp;
                }
                if let Some((interp, next_mut)) = next_frozen.zip(self.keys.get_mut(pos)) {
                    next_mut.interp = interp;
                }
                let mut new_key = ScalarKey { frame, value: val, interp: right_interp, breakdown: false };
                new_key.sanitize_with(default, min, max);
                self.keys.insert(pos, new_key);
                return true;
            }
        }
        self.set_key(ScalarKey { frame, value: val, interp: default_interp, breakdown: false }, default, min, max);
        true
    }

    /// Reverses keyframes inside `start_frame..=end_frame`, inverting segment interpolation curves
    /// via [`CameraInterp::reversed`]. Returns the number of reversed keys.
    pub fn reverse_range(&mut self, start_frame: u32, end_frame: u32) -> usize {
        if end_frame <= start_frame {
            return 0;
        }
        let inside: Vec<ScalarKey> = self.keys.iter().copied().filter(|k| (start_frame..=end_frame).contains(&k.frame)).collect();
        if inside.len() < 2 {
            return 0;
        }
        let n = inside.len();
        let mut new_keys = Vec::with_capacity(n);
        for i in 0..n {
            let Some(&src) = inside.get(n - 1 - i) else {
                continue;
            };
            let mut k = src;
            k.frame = start_frame.saturating_add(end_frame.saturating_sub(src.frame));
            if i + 1 < n {
                if let Some(seg_src) = inside.get(n - 2 - i) {
                    k.interp = seg_src.interp.reversed();
                }
            } else if let Some(last_orig) = inside.last() {
                k.interp = last_orig.interp;
            }
            new_keys.push(k);
        }
        self.keys.retain(|k| !(start_frame..=end_frame).contains(&k.frame));
        let count = new_keys.len();
        for k in new_keys {
            let pos = self.keys.partition_point(|existing| existing.frame < k.frame);
            if let Some(existing) = self.keys.get_mut(pos)
                && existing.frame == k.frame
            {
                *existing = k;
            } else if self.keys.len() < MAX_SCALAR_KEYS {
                self.keys.insert(pos, k);
            }
        }
        count
    }

    /// Extracts keyframes in `from..=to` rebased to relative offsets `0..=(to - from)`,
    /// preserving `CameraInterp`, Bezier handles, and breakdown flags.
    pub fn extract_range(&self, from: u32, to: u32) -> ScalarTrackClip {
        if to < from {
            return ScalarTrackClip::default();
        }
        let keys = self
            .keys
            .iter()
            .copied()
            .filter(|k| (from..=to).contains(&k.frame))
            .map(|mut k| {
                k.frame = k.frame.saturating_sub(from);
                k
            })
            .collect();
        ScalarTrackClip { keys }
    }

    /// Shifts all keyframes at `frame >= at` forward by `count`, clamping to `0..=MAX_KEY_FRAME`.
    pub fn ripple_insert(&mut self, at: u32, count: u32) {
        if count == 0 || self.keys.is_empty() {
            return;
        }
        for k in &mut self.keys {
            if k.frame >= at {
                k.frame = k.frame.saturating_add(count).min(MAX_KEY_FRAME);
            }
        }
        self.keys.sort_by_key(|k| k.frame);
        let mut deduped: Vec<ScalarKey> = Vec::with_capacity(self.keys.len());
        for k in self.keys.drain(..) {
            if let Some(last) = deduped.last_mut()
                && last.frame == k.frame
            {
                *last = k;
            } else {
                deduped.push(k);
            }
        }
        self.keys = deduped;
    }

    /// Removes keyframes in `from..=to` and shifts all keyframes at `frame > to` left by `to - from + 1`.
    pub fn ripple_delete(&mut self, from: u32, to: u32) {
        if to < from || self.keys.is_empty() {
            return;
        }
        let span = to.saturating_sub(from).saturating_add(1);
        self.keys.retain(|k| !(from..=to).contains(&k.frame));
        for k in &mut self.keys {
            if k.frame > to {
                k.frame = k.frame.saturating_sub(span);
            }
        }
    }

    /// Pastes a [`ScalarTrackClip`] at `at` covering `span` frames.
    ///
    /// When `insert` is true, downstream keys `>= at` ripple right by `span`. When `insert` is
    /// false, existing keys in `at..at+span` are replaced.
    #[allow(clippy::too_many_arguments)]
    pub fn paste_range(&mut self, at: u32, clip: &ScalarTrackClip, insert: bool, span: u32, default: f32, min: f32, max: f32) {
        if insert {
            self.ripple_insert(at, span);
        } else if span > 0 {
            let end_incl = at.saturating_add(span.saturating_sub(1));
            self.keys.retain(|k| !(at..=end_incl).contains(&k.frame));
        }
        for &(mut k) in &clip.keys {
            k.frame = at.saturating_add(k.frame).min(MAX_KEY_FRAME);
            self.set_key(k, default, min, max);
        }
    }

    /// Duplicates keyframes inside `from..=to` immediately after `to` (`to + 1`).
    pub fn duplicate_range(&mut self, from: u32, to: u32, insert: bool, default: f32, min: f32, max: f32) {
        if to < from {
            return;
        }
        let span = to.saturating_sub(from).saturating_add(1);
        let clip = self.extract_range(from, to);
        self.paste_range(to.saturating_add(1), &clip, insert, span, default, min, max);
    }

    /// Repeats keyframes inside `from..=to` `repeats` additional times right after `to` with
    /// downstream ripple, optionally alternating reversed copies when `ping_pong` is true.
    #[allow(clippy::too_many_arguments)]
    pub fn cycle_range(&mut self, from: u32, to: u32, repeats: usize, ping_pong: bool, default: f32, min: f32, max: f32) {
        if to < from || repeats == 0 {
            return;
        }
        let span = to.saturating_sub(from).saturating_add(1);
        let total_extra = span.saturating_mul(u32::try_from(repeats).unwrap_or(u32::MAX));
        let clip = self.extract_range(from, to);
        let rev_clip = if ping_pong {
            let mut tmp = ScalarTrack { keys: clip.keys.clone(), ..ScalarTrack::default() };
            if span > 1 {
                tmp.reverse_range(0, span.saturating_sub(1));
            }
            ScalarTrackClip { keys: tmp.keys }
        } else {
            clip.clone()
        };
        let insert_at = to.saturating_add(1);
        self.ripple_insert(insert_at, total_extra);
        for r in 0..repeats {
            let dst = insert_at.saturating_add(span.saturating_mul(r as u32));
            let chosen = if ping_pong && r.is_multiple_of(2) { &rev_clip } else { &clip };
            self.paste_range(dst, chosen, false, span, default, min, max);
        }
    }

    /// Feeds the entire track into a hasher.
    pub fn hash_into(&self, h: &mut impl Hasher) {
        self.pre_infinity.hash(h);
        self.post_infinity.hash(h);
        self.keys.len().hash(h);
        for k in &self.keys {
            k.hash_into(h);
        }
    }
}

/// Identifier of an animatable scalar channel on a layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum AnimChannelId {
    PosX,
    PosY,
    DepthZ,
    ScaleX,
    ScaleY,
    Rotation,
    Opacity,
    FxTimingSpeed,
    FxWaveAmplitude,
    FxWaveWavelength,
    FxWaveFrequency,
    FxWaveAngle,
    FxWaveSwayBias,
    FxTurbStrength,
    FxTurbScale,
    FxTurbSpeed,
    FxTurbSwirl,
    FxLightRaysSourceX,
    FxLightRaysSourceY,
    FxLightRaysIntensity,
    FxLightRaysLength,
    FxLightRaysThreshold,
    FxLightRaysShimmer,
    FxWaterHorizonY,
    FxWaterAmplitude,
    FxWaterFrequency,
    FxWaterSpeed,
    FxWaterShimmer,
    FxWaterReflectionOpacity,
    FxCelLightAngle,
    FxCelShadowWidth,
    FxCelShadowSoftness,
    FxCelShadowOpacity,
    FxCelRimWidth,
    FxCelRimIntensity,
    FxLineBoilAmplitude,
    FxLineBoilScale,
    FxDriftSpeedX,
    FxDriftSpeedY,
    AdjExposure,
    AdjExposureOffset,
    AdjExposureGamma,
    AdjHue,
    AdjSaturation,
    AdjLightness,
    AdjBrightness,
    AdjContrast,
    AdjCbShadowsR,
    AdjCbShadowsG,
    AdjCbShadowsB,
    AdjCbMidtonesR,
    AdjCbMidtonesG,
    AdjCbMidtonesB,
    AdjCbHighlightsR,
    AdjCbHighlightsG,
    AdjCbHighlightsB,
    AdjVibrance,
    AdjVibranceSat,
    AdjPhotoFilterDensity,
    AdjThresholdLevel,
    AdjPosterizeLevels,
}

impl AnimChannelId {
    /// Transform scalar channels evaluated into [`LayerTransformPose`].
    pub const TRANSFORM_CHANNELS: [Self; 7] = [Self::PosX, Self::PosY, Self::DepthZ, Self::ScaleX, Self::ScaleY, Self::Rotation, Self::Opacity];

    /// Every supported channel in canonical display order.
    pub const ALL: &'static [Self] = &[
        Self::PosX,
        Self::PosY,
        Self::DepthZ,
        Self::ScaleX,
        Self::ScaleY,
        Self::Rotation,
        Self::Opacity,
        Self::FxTimingSpeed,
        Self::FxWaveAmplitude,
        Self::FxWaveWavelength,
        Self::FxWaveFrequency,
        Self::FxWaveAngle,
        Self::FxWaveSwayBias,
        Self::FxTurbStrength,
        Self::FxTurbScale,
        Self::FxTurbSpeed,
        Self::FxTurbSwirl,
        Self::FxLightRaysSourceX,
        Self::FxLightRaysSourceY,
        Self::FxLightRaysIntensity,
        Self::FxLightRaysLength,
        Self::FxLightRaysThreshold,
        Self::FxLightRaysShimmer,
        Self::FxWaterHorizonY,
        Self::FxWaterAmplitude,
        Self::FxWaterFrequency,
        Self::FxWaterSpeed,
        Self::FxWaterShimmer,
        Self::FxWaterReflectionOpacity,
        Self::FxCelLightAngle,
        Self::FxCelShadowWidth,
        Self::FxCelShadowSoftness,
        Self::FxCelShadowOpacity,
        Self::FxCelRimWidth,
        Self::FxCelRimIntensity,
        Self::FxLineBoilAmplitude,
        Self::FxLineBoilScale,
        Self::FxDriftSpeedX,
        Self::FxDriftSpeedY,
        Self::AdjExposure,
        Self::AdjExposureOffset,
        Self::AdjExposureGamma,
        Self::AdjHue,
        Self::AdjSaturation,
        Self::AdjLightness,
        Self::AdjBrightness,
        Self::AdjContrast,
        Self::AdjCbShadowsR,
        Self::AdjCbShadowsG,
        Self::AdjCbShadowsB,
        Self::AdjCbMidtonesR,
        Self::AdjCbMidtonesG,
        Self::AdjCbMidtonesB,
        Self::AdjCbHighlightsR,
        Self::AdjCbHighlightsG,
        Self::AdjCbHighlightsB,
        Self::AdjVibrance,
        Self::AdjVibranceSat,
        Self::AdjPhotoFilterDensity,
        Self::AdjThresholdLevel,
        Self::AdjPosterizeLevels,
    ];

    /// Stable camelCase identifier matching serde serialization.
    pub fn id(self) -> &'static str {
        match self {
            Self::PosX => "posX",
            Self::PosY => "posY",
            Self::DepthZ => "depthZ",
            Self::ScaleX => "scaleX",
            Self::ScaleY => "scaleY",
            Self::Rotation => "rotation",
            Self::Opacity => "opacity",
            Self::FxTimingSpeed => "fxTimingSpeed",
            Self::FxWaveAmplitude => "fxWaveAmplitude",
            Self::FxWaveWavelength => "fxWaveWavelength",
            Self::FxWaveFrequency => "fxWaveFrequency",
            Self::FxWaveAngle => "fxWaveAngle",
            Self::FxWaveSwayBias => "fxWaveSwayBias",
            Self::FxTurbStrength => "fxTurbStrength",
            Self::FxTurbScale => "fxTurbScale",
            Self::FxTurbSpeed => "fxTurbSpeed",
            Self::FxTurbSwirl => "fxTurbSwirl",
            Self::FxLightRaysSourceX => "fxLightRaysSourceX",
            Self::FxLightRaysSourceY => "fxLightRaysSourceY",
            Self::FxLightRaysIntensity => "fxLightRaysIntensity",
            Self::FxLightRaysLength => "fxLightRaysLength",
            Self::FxLightRaysThreshold => "fxLightRaysThreshold",
            Self::FxLightRaysShimmer => "fxLightRaysShimmer",
            Self::FxWaterHorizonY => "fxWaterHorizonY",
            Self::FxWaterAmplitude => "fxWaterAmplitude",
            Self::FxWaterFrequency => "fxWaterFrequency",
            Self::FxWaterSpeed => "fxWaterSpeed",
            Self::FxWaterShimmer => "fxWaterShimmer",
            Self::FxWaterReflectionOpacity => "fxWaterReflectionOpacity",
            Self::FxCelLightAngle => "fxCelLightAngle",
            Self::FxCelShadowWidth => "fxCelShadowWidth",
            Self::FxCelShadowSoftness => "fxCelShadowSoftness",
            Self::FxCelShadowOpacity => "fxCelShadowOpacity",
            Self::FxCelRimWidth => "fxCelRimWidth",
            Self::FxCelRimIntensity => "fxCelRimIntensity",
            Self::FxLineBoilAmplitude => "fxLineBoilAmplitude",
            Self::FxLineBoilScale => "fxLineBoilScale",
            Self::FxDriftSpeedX => "fxDriftSpeedX",
            Self::FxDriftSpeedY => "fxDriftSpeedY",
            Self::AdjExposure => "adjExposure",
            Self::AdjExposureOffset => "adjExposureOffset",
            Self::AdjExposureGamma => "adjExposureGamma",
            Self::AdjHue => "adjHue",
            Self::AdjSaturation => "adjSaturation",
            Self::AdjLightness => "adjLightness",
            Self::AdjBrightness => "adjBrightness",
            Self::AdjContrast => "adjContrast",
            Self::AdjCbShadowsR => "adjCbShadowsR",
            Self::AdjCbShadowsG => "adjCbShadowsG",
            Self::AdjCbShadowsB => "adjCbShadowsB",
            Self::AdjCbMidtonesR => "adjCbMidtonesR",
            Self::AdjCbMidtonesG => "adjCbMidtonesG",
            Self::AdjCbMidtonesB => "adjCbMidtonesB",
            Self::AdjCbHighlightsR => "adjCbHighlightsR",
            Self::AdjCbHighlightsG => "adjCbHighlightsG",
            Self::AdjCbHighlightsB => "adjCbHighlightsB",
            Self::AdjVibrance => "adjVibrance",
            Self::AdjVibranceSat => "adjVibranceSat",
            Self::AdjPhotoFilterDensity => "adjPhotoFilterDensity",
            Self::AdjThresholdLevel => "adjThresholdLevel",
            Self::AdjPosterizeLevels => "adjPosterizeLevels",
        }
    }

    /// Parses a channel from its stable [`Self::id`] string.
    pub fn from_id(s: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|ch| ch.id() == s)
    }

    /// Human-readable English label for UI and diagnostics.
    pub fn label(self) -> &'static str {
        match self {
            Self::PosX => "Position X",
            Self::PosY => "Position Y",
            Self::DepthZ => "Depth Z",
            Self::ScaleX => "Scale X",
            Self::ScaleY => "Scale Y",
            Self::Rotation => "Rotation",
            Self::Opacity => "Opacity",
            Self::FxTimingSpeed => "FX Timing Speed",
            Self::FxWaveAmplitude => "Wave Amplitude",
            Self::FxWaveWavelength => "Wave Wavelength",
            Self::FxWaveFrequency => "Wave Frequency",
            Self::FxWaveAngle => "Wave Angle",
            Self::FxWaveSwayBias => "Wave Sway Bias",
            Self::FxTurbStrength => "Turbulence Strength",
            Self::FxTurbScale => "Turbulence Scale",
            Self::FxTurbSpeed => "Turbulence Speed",
            Self::FxTurbSwirl => "Turbulence Swirl",
            Self::FxLightRaysSourceX => "Light Rays Source X",
            Self::FxLightRaysSourceY => "Light Rays Source Y",
            Self::FxLightRaysIntensity => "Light Rays Intensity",
            Self::FxLightRaysLength => "Light Rays Length",
            Self::FxLightRaysThreshold => "Light Rays Threshold",
            Self::FxLightRaysShimmer => "Light Rays Shimmer",
            Self::FxWaterHorizonY => "Water Horizon Y",
            Self::FxWaterAmplitude => "Water Amplitude",
            Self::FxWaterFrequency => "Water Frequency",
            Self::FxWaterSpeed => "Water Speed",
            Self::FxWaterShimmer => "Water Shimmer",
            Self::FxWaterReflectionOpacity => "Water Reflection Opacity",
            Self::FxCelLightAngle => "Cel Light Angle",
            Self::FxCelShadowWidth => "Cel Shadow Width",
            Self::FxCelShadowSoftness => "Cel Shadow Softness",
            Self::FxCelShadowOpacity => "Cel Shadow Opacity",
            Self::FxCelRimWidth => "Cel Rim Width",
            Self::FxCelRimIntensity => "Cel Rim Intensity",
            Self::FxLineBoilAmplitude => "Line Boil Amplitude",
            Self::FxLineBoilScale => "Line Boil Scale",
            Self::FxDriftSpeedX => "Drift Speed X",
            Self::FxDriftSpeedY => "Drift Speed Y",
            Self::AdjExposure => "Exposure",
            Self::AdjExposureOffset => "Exposure Offset",
            Self::AdjExposureGamma => "Exposure Gamma",
            Self::AdjHue => "Hue",
            Self::AdjSaturation => "Saturation",
            Self::AdjLightness => "Lightness",
            Self::AdjBrightness => "Brightness",
            Self::AdjContrast => "Contrast",
            Self::AdjCbShadowsR => "Shadows Cyan-Red",
            Self::AdjCbShadowsG => "Shadows Magenta-Green",
            Self::AdjCbShadowsB => "Shadows Yellow-Blue",
            Self::AdjCbMidtonesR => "Midtones Cyan-Red",
            Self::AdjCbMidtonesG => "Midtones Magenta-Green",
            Self::AdjCbMidtonesB => "Midtones Yellow-Blue",
            Self::AdjCbHighlightsR => "Highlights Cyan-Red",
            Self::AdjCbHighlightsG => "Highlights Magenta-Green",
            Self::AdjCbHighlightsB => "Highlights Yellow-Blue",
            Self::AdjVibrance => "Vibrance",
            Self::AdjVibranceSat => "Vibrance Saturation",
            Self::AdjPhotoFilterDensity => "Photo Filter Density",
            Self::AdjThresholdLevel => "Threshold Level",
            Self::AdjPosterizeLevels => "Posterize Levels",
        }
    }

    /// True when this channel belongs to layer transform animation.
    pub fn is_transform(self) -> bool {
        matches!(self, Self::PosX | Self::PosY | Self::DepthZ | Self::ScaleX | Self::ScaleY | Self::Rotation | Self::Opacity)
    }

    /// True when this channel drives a keyframed numeric [`Adjustment`] parameter.
    pub fn is_adjustment(self) -> bool {
        matches!(
            self,
            Self::AdjExposure
                | Self::AdjExposureOffset
                | Self::AdjExposureGamma
                | Self::AdjHue
                | Self::AdjSaturation
                | Self::AdjLightness
                | Self::AdjBrightness
                | Self::AdjContrast
                | Self::AdjCbShadowsR
                | Self::AdjCbShadowsG
                | Self::AdjCbShadowsB
                | Self::AdjCbMidtonesR
                | Self::AdjCbMidtonesG
                | Self::AdjCbMidtonesB
                | Self::AdjCbHighlightsR
                | Self::AdjCbHighlightsG
                | Self::AdjCbHighlightsB
                | Self::AdjVibrance
                | Self::AdjVibranceSat
                | Self::AdjPhotoFilterDensity
                | Self::AdjThresholdLevel
                | Self::AdjPosterizeLevels
        )
    }

    /// Keyable adjustment scalar channels for `adj` (empty for non-numeric / complex adjustments).
    pub fn adjustment_channels_for(adj: &Adjustment) -> &'static [Self] {
        match adj {
            Adjustment::Exposure { .. } => &[Self::AdjExposure, Self::AdjExposureOffset, Self::AdjExposureGamma],
            Adjustment::HueSaturation { .. } => &[Self::AdjHue, Self::AdjSaturation, Self::AdjLightness],
            Adjustment::BrightnessContrast { .. } => &[Self::AdjBrightness, Self::AdjContrast],
            Adjustment::ColorBalance { .. } => &[
                Self::AdjCbShadowsR,
                Self::AdjCbShadowsG,
                Self::AdjCbShadowsB,
                Self::AdjCbMidtonesR,
                Self::AdjCbMidtonesG,
                Self::AdjCbMidtonesB,
                Self::AdjCbHighlightsR,
                Self::AdjCbHighlightsG,
                Self::AdjCbHighlightsB,
            ],
            Adjustment::Vibrance { .. } => &[Self::AdjVibrance, Self::AdjVibranceSat],
            Adjustment::PhotoFilter { .. } => &[Self::AdjPhotoFilterDensity],
            Adjustment::Threshold { .. } => &[Self::AdjThresholdLevel],
            Adjustment::Posterize { .. } => &[Self::AdjPosterizeLevels],
            _ => &[],
        }
    }

    /// True when this channel drives a [`LayerAnimFx`] scalar parameter.
    pub fn is_fx(self) -> bool {
        !self.is_transform() && !self.is_adjustment()
    }

    /// `(default, min, max)` bounds matching [`crate::anim_fx`] and [`crate::camera::MAX_DEPTH_Z`].
    /// `FxWaveAngle` uses `-MAX_MOTION_ROTATION_DEG..=MAX_MOTION_ROTATION_DEG` so multi-turn angle
    /// curves unwrap cleanly before `AnimFxWave::sanitize` wraps into `0..360`.
    pub fn bounds(self) -> (f32, f32, f32) {
        match self {
            Self::PosX | Self::PosY => (0.0, -MAX_MOTION_OFFSET_PX, MAX_MOTION_OFFSET_PX),
            Self::DepthZ => (0.0, -MAX_DEPTH_Z, MAX_DEPTH_Z),
            Self::ScaleX | Self::ScaleY => (1.0, MIN_MOTION_SCALE, MAX_MOTION_SCALE),
            Self::Rotation => (0.0, -MAX_MOTION_ROTATION_DEG, MAX_MOTION_ROTATION_DEG),
            Self::Opacity => (1.0, 0.0, 1.0),
            Self::FxTimingSpeed => (1.0, 0.0, MAX_ANIM_FX_SPEED),
            Self::FxWaveAmplitude => (10.0, 0.0, MAX_ANIM_FX_AMPLITUDE_PX),
            Self::FxWaveWavelength => (160.0, MIN_WAVELENGTH_PX, MAX_WAVELENGTH_PX),
            Self::FxWaveFrequency => (0.6, 0.0, MAX_ANIM_FX_FREQ_HZ),
            Self::FxWaveAngle => (0.0, -MAX_MOTION_ROTATION_DEG, MAX_MOTION_ROTATION_DEG),
            Self::FxWaveSwayBias => (0.0, -3.0, 3.0),
            Self::FxTurbStrength => (8.0, 0.0, MAX_ANIM_FX_AMPLITUDE_PX),
            Self::FxTurbScale => (140.0, MIN_WAVELENGTH_PX, MAX_WAVELENGTH_PX),
            Self::FxTurbSpeed => (0.4, 0.0, MAX_ANIM_FX_FREQ_HZ),
            Self::FxTurbSwirl => (0.35, -1.0, 1.0),
            Self::FxLightRaysSourceX => (0.5, -1.0, 2.0),
            Self::FxLightRaysSourceY => (0.0, -1.0, 2.0),
            Self::FxLightRaysIntensity => (0.65, 0.0, 3.0),
            Self::FxLightRaysLength => (0.65, 0.05, 2.0),
            Self::FxLightRaysThreshold => (0.35, 0.0, 1.0),
            Self::FxLightRaysShimmer => (0.25, 0.0, 1.0),
            Self::FxWaterHorizonY => (0.62, 0.0, 1.0),
            Self::FxWaterAmplitude => (12.0, 0.0, MAX_WATER_AMP_PX),
            Self::FxWaterFrequency => (16.0, 1.0, 80.0),
            Self::FxWaterSpeed => (0.8, 0.0, MAX_ANIM_FX_FREQ_HZ),
            Self::FxWaterShimmer => (0.25, 0.0, 1.0),
            Self::FxWaterReflectionOpacity => (0.85, 0.0, 1.0),
            Self::FxCelLightAngle => (225.0, -MAX_MOTION_ROTATION_DEG, MAX_MOTION_ROTATION_DEG),
            Self::FxCelShadowWidth => (16.0, 0.0, MAX_CEL_SHADOW_WIDTH_PX),
            Self::FxCelShadowSoftness => (0.08, 0.0, 1.0),
            Self::FxCelShadowOpacity => (0.45, 0.0, 1.0),
            Self::FxCelRimWidth => (5.0, 0.0, MAX_CEL_RIM_WIDTH_PX),
            Self::FxCelRimIntensity => (0.75, 0.0, MAX_CEL_RIM_INTENSITY),
            Self::FxLineBoilAmplitude => (2.0, 0.0, MAX_LINE_BOIL_AMPLITUDE_PX),
            Self::FxLineBoilScale => (24.0, MIN_LINE_BOIL_SCALE_PX, MAX_LINE_BOIL_SCALE_PX),
            Self::FxDriftSpeedX => (60.0, -MAX_DRIFT_SPEED_PX_S, MAX_DRIFT_SPEED_PX_S),
            Self::FxDriftSpeedY => (0.0, -MAX_DRIFT_SPEED_PX_S, MAX_DRIFT_SPEED_PX_S),
            Self::AdjExposure => (0.0, -20.0, 20.0),
            Self::AdjExposureOffset => (0.0, -0.5, 0.5),
            Self::AdjExposureGamma => (1.0, 0.01, 9.99),
            Self::AdjHue => (0.0, -180.0, 360.0),
            Self::AdjSaturation | Self::AdjLightness => (0.0, -100.0, 100.0),
            Self::AdjBrightness => (0.0, -150.0, 150.0),
            Self::AdjContrast => (0.0, -100.0, 100.0),
            Self::AdjCbShadowsR
            | Self::AdjCbShadowsG
            | Self::AdjCbShadowsB
            | Self::AdjCbMidtonesR
            | Self::AdjCbMidtonesG
            | Self::AdjCbMidtonesB
            | Self::AdjCbHighlightsR
            | Self::AdjCbHighlightsG
            | Self::AdjCbHighlightsB => (0.0, -100.0, 100.0),
            Self::AdjVibrance | Self::AdjVibranceSat => (0.0, -100.0, 100.0),
            Self::AdjPhotoFilterDensity => (25.0, 0.0, 100.0),
            Self::AdjThresholdLevel => (128.0, 1.0, 255.0),
            Self::AdjPosterizeLevels => (4.0, 2.0, 255.0),
        }
    }
}

/// Evaluated per-layer transform pose on one frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayerTransformPose {
    pub pos_x: f32,
    pub pos_y: f32,
    pub depth_z: Option<f32>,
    pub scale_x: f32,
    pub scale_y: f32,
    pub rotation: f32,
    pub opacity: f32,
    pub pivot: Option<[f32; 2]>,
}

impl Default for LayerTransformPose {
    fn default() -> Self {
        Self { pos_x: 0.0, pos_y: 0.0, depth_z: None, scale_x: 1.0, scale_y: 1.0, rotation: 0.0, opacity: 1.0, pivot: None }
    }
}

impl LayerTransformPose {
    /// True when position, scale, and rotation are neutral within numerical tolerance.
    pub fn is_identity_spatial(self) -> bool {
        self.pos_x.abs() < 1e-4
            && self.pos_y.abs() < 1e-4
            && (self.scale_x - 1.0).abs() < 1e-4
            && (self.scale_y - 1.0).abs() < 1e-4
            && self.rotation.abs() < 1e-4
    }

    /// True when spatial transform, opacity, and depth override are all neutral.
    pub fn is_identity(self) -> bool {
        self.is_identity_spatial() && (self.opacity - 1.0).abs() < 1e-4 && self.depth_z.is_none()
    }

    /// Builds `T(-pivot) -> S(scale_x, scale_y) -> R(rotation.to_radians()) -> T(pivot + (pos_x, pos_y))`.
    pub fn to_affine(self, fallback_pivot: [f64; 2]) -> Affine {
        let [px, py] = match self.pivot {
            Some([x, y]) if x.is_finite() && y.is_finite() => [
                f64::from(x.clamp(-MAX_MOTION_OFFSET_PX, MAX_MOTION_OFFSET_PX)),
                f64::from(y.clamp(-MAX_MOTION_OFFSET_PX, MAX_MOTION_OFFSET_PX)),
            ],
            _ => [
                if fallback_pivot[0].is_finite() { fallback_pivot[0] } else { 0.0 },
                if fallback_pivot[1].is_finite() { fallback_pivot[1] } else { 0.0 },
            ],
        };
        let tx = f64::from(finite_clamp(self.pos_x, 0.0, -MAX_MOTION_OFFSET_PX, MAX_MOTION_OFFSET_PX));
        let ty = f64::from(finite_clamp(self.pos_y, 0.0, -MAX_MOTION_OFFSET_PX, MAX_MOTION_OFFSET_PX));
        let sx = f64::from(finite_clamp(self.scale_x, 1.0, MIN_MOTION_SCALE, MAX_MOTION_SCALE));
        let sy = f64::from(finite_clamp(self.scale_y, 1.0, MIN_MOTION_SCALE, MAX_MOTION_SCALE));
        let rot = f64::from(finite_clamp(self.rotation, 0.0, -MAX_MOTION_ROTATION_DEG, MAX_MOTION_ROTATION_DEG)).to_radians();

        let to_origin = Affine::translate(-px, -py);
        let scale = Affine { m: [sx, 0.0, 0.0, sy, 0.0, 0.0] };
        let rotate = Affine::rotate(rot);
        let to_dest = Affine::translate(px + tx, py + ty);
        to_origin.then(&scale).then(&rotate).then(&to_dest)
    }

    /// Feeds canonicalized pose fields into a content stamp hasher.
    pub fn hash_into(&self, h: &mut impl Hasher) {
        canon_bits(self.pos_x).hash(h);
        canon_bits(self.pos_y).hash(h);
        match self.depth_z {
            Some(z) => {
                true.hash(h);
                canon_bits(z).hash(h);
            }
            None => false.hash(h),
        }
        canon_bits(self.scale_x).hash(h);
        canon_bits(self.scale_y).hash(h);
        canon_bits(self.rotation).hash(h);
        canon_bits(self.opacity).hash(h);
        match self.pivot {
            Some([px, py]) => {
                true.hash(h);
                canon_bits(px).hash(h);
                canon_bits(py).hash(h);
            }
            None => false.hash(h),
        }
    }
}

/// Keyframed transform and Anim FX scalar curves attached to a [`crate::Layer`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct LayerMotion {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pivot: Option<[f32; 2]>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub tracks: BTreeMap<AnimChannelId, ScalarTrack>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub spatial_handles: BTreeMap<u32, SpatialPathHandle>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub auto_orient: bool,
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub auto_orient_offset_deg: f32,
}

impl Default for LayerMotion {
    fn default() -> Self {
        Self {
            enabled: true,
            pivot: None,
            tracks: BTreeMap::new(),
            spatial_handles: BTreeMap::new(),
            auto_orient: false,
            auto_orient_offset_deg: 0.0,
        }
    }
}

impl LayerMotion {
    /// True when neither a pivot, keyframes, spatial handles, nor auto-orient settings are stored.
    pub fn is_empty(&self) -> bool {
        self.pivot.is_none()
            && !self.has_any_keys()
            && self.spatial_handles.is_empty()
            && !self.auto_orient
            && self.auto_orient_offset_deg.abs() < 1e-4
    }

    /// True when at least one channel holds a keyframe.
    pub fn has_any_keys(&self) -> bool {
        self.tracks.values().any(|t| !t.is_empty())
    }

    /// True when at least one transform channel holds a keyframe.
    pub fn has_transform_keys(&self) -> bool {
        self.tracks.iter().any(|(ch, t)| ch.is_transform() && !t.is_empty())
    }

    /// True when at least one `LayerAnimFx` scalar channel holds a keyframe.
    pub fn has_fx_keys(&self) -> bool {
        self.tracks.iter().any(|(ch, t)| ch.is_fx() && !t.is_empty())
    }

    /// True when at least one keyframed numeric adjustment channel holds a keyframe.
    pub fn has_adjustment_keys(&self) -> bool {
        self.tracks.iter().any(|(ch, t)| ch.is_adjustment() && !t.is_empty())
    }

    /// Removes all keyframed adjustment tracks while preserving transform and FX tracks.
    pub fn strip_adjustment_tracks(&mut self) {
        self.tracks.retain(|ch, _| !ch.is_adjustment());
    }

    /// True when motion is enabled and carries at least one keyframe.
    pub fn is_active(&self) -> bool {
        self.enabled && self.has_any_keys()
    }

    pub fn track(&self, ch: AnimChannelId) -> Option<&ScalarTrack> {
        self.tracks.get(&ch)
    }

    pub fn track_mut(&mut self, ch: AnimChannelId) -> Option<&mut ScalarTrack> {
        self.tracks.get_mut(&ch)
    }

    /// Inserts or replaces a keyframe on `ch`, respecting [`MAX_MOTION_CHANNELS`].
    pub fn set_key(&mut self, ch: AnimChannelId, key: ScalarKey) {
        let (def, min, max) = ch.bounds();
        if let Some(track) = self.tracks.get_mut(&ch) {
            track.set_key(key, def, min, max);
        } else if self.tracks.len() < MAX_MOTION_CHANNELS {
            let mut track = ScalarTrack::default();
            track.set_key(key, def, min, max);
            self.tracks.insert(ch, track);
        }
    }

    /// Removes the keyframe at `frame` on `ch`, dropping the track entry if it becomes empty.
    pub fn delete_key(&mut self, ch: AnimChannelId, frame: u32) -> bool {
        let removed = self.tracks.get_mut(&ch).is_some_and(|t| t.delete_key(frame));
        if self.tracks.get(&ch).is_some_and(ScalarTrack::is_empty) {
            self.tracks.remove(&ch);
        }
        removed
    }

    /// Removes an entire channel track, returning `true` when it existed.
    pub fn clear_channel(&mut self, ch: AnimChannelId) -> bool {
        self.tracks.remove(&ch).is_some()
    }

    /// Sorted, deduplicated union of keyframe indices across every channel.
    pub fn all_key_frames(&self) -> Vec<u32> {
        let mut frames: Vec<u32> = self.tracks.values().flat_map(|t| t.keys.iter().map(|k| k.frame)).collect();
        frames.sort_unstable();
        frames.dedup();
        frames
    }

    /// Sorted, deduplicated union of `PosX` and `PosY` keyframe frames.
    pub fn position_key_frames(&self) -> Vec<u32> {
        let mut frames = Vec::new();
        if let Some(tx) = self.tracks.get(&AnimChannelId::PosX) {
            frames.extend(tx.keys.iter().map(|k| k.frame));
        }
        if let Some(ty) = self.tracks.get(&AnimChannelId::PosY) {
            frames.extend(ty.keys.iter().map(|k| k.frame));
        }
        frames.sort_unstable();
        frames.dedup();
        frames
    }

    /// True when either `PosX` or `PosY` has a keyframe directly authored on `frame`.
    pub fn has_position_key_at(&self, frame: u32) -> bool {
        self.tracks.get(&AnimChannelId::PosX).is_some_and(|t| t.key_at(frame).is_some())
            || self.tracks.get(&AnimChannelId::PosY).is_some_and(|t| t.key_at(frame).is_some())
    }

    /// Drops non-finite pivots or clamps finite pivots to `-MAX_MOTION_OFFSET_PX..=MAX_MOTION_OFFSET_PX`,
    /// normalizes every track, drops empty tracks, prunes zero/orphan spatial handles, clamps
    /// `auto_orient_offset_deg`, and caps channels at [`MAX_MOTION_CHANNELS`].
    pub fn sanitize(&mut self) {
        self.pivot = sanitize_pivot(self.pivot);
        for (&ch, track) in &mut self.tracks {
            let (def, min, max) = ch.bounds();
            track.normalize(def, min, max);
        }
        self.tracks.retain(|_, track| !track.is_empty());
        while self.tracks.len() > MAX_MOTION_CHANNELS {
            let _ = self.tracks.pop_last();
        }
        self.auto_orient_offset_deg = finite_clamp(self.auto_orient_offset_deg, 0.0, -360.0, 360.0);
        let tracks = &self.tracks;
        self.spatial_handles.retain(|&frame, h| {
            h.sanitize();
            let has_pos = tracks.get(&AnimChannelId::PosX).is_some_and(|t| t.key_at(frame).is_some())
                || tracks.get(&AnimChannelId::PosY).is_some_and(|t| t.key_at(frame).is_some());
            !h.is_zero() && has_pos
        });
    }

    /// Extracts keyframes and spatial path handles inside `from..=to` rebased to `0..=(to - from)`.
    pub fn extract_range(&self, from: u32, to: u32) -> LayerMotionClip {
        if to < from {
            return LayerMotionClip::default();
        }
        let mut tracks = BTreeMap::new();
        for (&ch, tr) in &self.tracks {
            let clip = tr.extract_range(from, to);
            if !clip.keys.is_empty() {
                tracks.insert(ch, clip);
            }
        }
        let mut spatial_handles = BTreeMap::new();
        for (&f, &h) in &self.spatial_handles {
            if (from..=to).contains(&f) {
                spatial_handles.insert(f.saturating_sub(from), h);
            }
        }
        LayerMotionClip { tracks, spatial_handles }
    }

    /// Shifts all channel keyframes and spatial handles at `frame >= at` forward by `count`.
    pub fn ripple_insert(&mut self, at: u32, count: u32) {
        if count == 0 {
            return;
        }
        for tr in self.tracks.values_mut() {
            tr.ripple_insert(at, count);
        }
        if !self.spatial_handles.is_empty() {
            let old = std::mem::take(&mut self.spatial_handles);
            for (f, h) in old {
                let nf = if f >= at { f.saturating_add(count).min(MAX_KEY_FRAME) } else { f };
                self.spatial_handles.insert(nf, h);
            }
        }
        self.sanitize();
    }

    /// Removes keyframes and spatial handles in `from..=to` and shifts downstream frames left.
    pub fn ripple_delete(&mut self, from: u32, to: u32) {
        if to < from {
            return;
        }
        let span = to.saturating_sub(from).saturating_add(1);
        for tr in self.tracks.values_mut() {
            tr.ripple_delete(from, to);
        }
        if !self.spatial_handles.is_empty() {
            let old = std::mem::take(&mut self.spatial_handles);
            for (f, h) in old {
                if (from..=to).contains(&f) {
                    continue;
                }
                let nf = if f > to { f.saturating_sub(span) } else { f };
                self.spatial_handles.insert(nf, h);
            }
        }
        self.sanitize();
    }

    /// Clears keyframes and spatial handles inside `from..=to` without shifting downstream frames.
    pub fn clear_range(&mut self, from: u32, to: u32) {
        if to < from {
            return;
        }
        for tr in self.tracks.values_mut() {
            tr.keys.retain(|k| !(from..=to).contains(&k.frame));
        }
        self.spatial_handles.retain(|&f, _| !(from..=to).contains(&f));
        self.sanitize();
    }

    /// Pastes a [`LayerMotionClip`] at `at` over `span` frames (inserting with ripple or replacing).
    pub fn paste_range(&mut self, at: u32, clip: &LayerMotionClip, insert: bool, span: u32) {
        if insert && span > 0 {
            self.ripple_insert(at, span);
        } else if !insert && span > 0 {
            self.clear_range(at, at.saturating_add(span.saturating_sub(1)));
        }
        for (&ch, tr_clip) in &clip.tracks {
            if tr_clip.keys.is_empty() {
                continue;
            }
            let (def, min, max) = ch.bounds();
            if !self.tracks.contains_key(&ch) && self.tracks.len() < MAX_MOTION_CHANNELS {
                self.tracks.insert(ch, ScalarTrack::default());
            }
            if let Some(tr) = self.tracks.get_mut(&ch) {
                tr.paste_range(at, tr_clip, false, 0, def, min, max);
            }
        }
        for (&rel_f, &h) in &clip.spatial_handles {
            let nf = at.saturating_add(rel_f).min(MAX_KEY_FRAME);
            self.spatial_handles.insert(nf, h);
        }
        self.sanitize();
    }

    /// Duplicates all keyframes and spatial handles inside `from..=to` at `to + 1`.
    pub fn duplicate_range(&mut self, from: u32, to: u32, insert: bool) {
        if to < from {
            return;
        }
        let span = to.saturating_sub(from).saturating_add(1);
        let clip = self.extract_range(from, to);
        self.paste_range(to.saturating_add(1), &clip, insert, span);
    }

    /// Repeats keyframes and spatial handles in `from..=to` `repeats` additional times after `to`.
    pub fn cycle_range(&mut self, from: u32, to: u32, repeats: usize, ping_pong: bool) {
        if to < from || repeats == 0 {
            return;
        }
        let span = to.saturating_sub(from).saturating_add(1);
        let total_extra = span.saturating_mul(u32::try_from(repeats).unwrap_or(u32::MAX));
        let clip = self.extract_range(from, to);
        let mut rev_handles = BTreeMap::new();
        if ping_pong {
            let max_rel = span.saturating_sub(1);
            for (&rf, &h) in &clip.spatial_handles {
                let swapped = SpatialPathHandle {
                    in_tan: h.out_tan,
                    out_tan: h.in_tan,
                    broken: h.broken,
                };
                rev_handles.insert(max_rel.saturating_sub(rf), swapped);
            }
        }
        for (&ch, tr) in &mut self.tracks {
            let (def, min, max) = ch.bounds();
            tr.cycle_range(from, to, repeats, ping_pong, def, min, max);
        }
        let insert_at = to.saturating_add(1);
        if !self.spatial_handles.is_empty() || !clip.spatial_handles.is_empty() {
            let old = std::mem::take(&mut self.spatial_handles);
            for (f, h) in old {
                let nf = if f >= insert_at { f.saturating_add(total_extra).min(MAX_KEY_FRAME) } else { f };
                self.spatial_handles.insert(nf, h);
            }
            for r in 0..repeats {
                let dst = insert_at.saturating_add(span.saturating_mul(r as u32));
                let handles = if ping_pong && r.is_multiple_of(2) { &rev_handles } else { &clip.spatial_handles };
                for (&rf, &h) in handles {
                    self.spatial_handles.insert(dst.saturating_add(rf).min(MAX_KEY_FRAME), h);
                }
            }
        }
        self.sanitize();
    }

    /// Reverses all tracks and spatial handles inside `from..=to`, returning total reversed keys.
    pub fn reverse_range(&mut self, from: u32, to: u32) -> usize {
        if to <= from {
            return 0;
        }
        let mut count = 0usize;
        for tr in self.tracks.values_mut() {
            count += tr.reverse_range(from, to);
        }
        if !self.spatial_handles.is_empty() {
            let mut inside = Vec::new();
            self.spatial_handles.retain(|&f, &mut h| {
                if (from..=to).contains(&f) {
                    inside.push((f, h));
                    false
                } else {
                    true
                }
            });
            for (f, h) in inside {
                let nf = from.saturating_add(to.saturating_sub(f));
                let swapped = SpatialPathHandle {
                    in_tan: h.out_tan,
                    out_tan: h.in_tan,
                    broken: h.broken,
                };
                self.spatial_handles.insert(nf, swapped);
            }
        }
        self.sanitize();
        count
    }

    fn eval_scalar_position(&self, frame: f64) -> [f32; 2] {
        let eval_axis = |ch: AnimChannelId| -> f32 {
            let Some(track) = self.tracks.get(&ch).filter(|t| !t.is_empty()) else {
                return 0.0;
            };
            let (_, min, max) = ch.bounds();
            track.eval_at_f64(frame, 0.0, min, max)
        };
        [eval_axis(AnimChannelId::PosX), eval_axis(AnimChannelId::PosY)]
    }

    fn segment_has_spatial_handles(&self, fa: u32, fb: u32) -> ([f32; 2], [f32; 2], bool) {
        let out_tan = self.spatial_handles.get(&fa).map_or([0.0, 0.0], |h| h.out_tan);
        let in_tan = self.spatial_handles.get(&fb).map_or([0.0, 0.0], |h| h.in_tan);
        let active = out_tan[0].abs() >= 1e-4
            || out_tan[1].abs() >= 1e-4
            || in_tan[0].abs() >= 1e-4
            || in_tan[1].abs() >= 1e-4;
        (out_tan, in_tan, active)
    }

    fn resolve_spatial_segment_u(&self, fa: u32, fb: u32, raw_t: f64) -> f64 {
        let pick = |ch: AnimChannelId| -> Option<(CameraInterp, &ScalarTrack, usize)> {
            let tr = self.tracks.get(&ch)?;
            let idx = tr.keys.binary_search_by_key(&fa, |k| k.frame).ok()?;
            let key = tr.keys.get(idx)?;
            Some((key.interp, tr, idx))
        };
        let Some((interp, tr, idx)) = pick(AnimChannelId::PosX).or_else(|| pick(AnimChannelId::PosY)) else {
            return raw_t.clamp(0.0, 1.0);
        };
        match interp {
            CameraInterp::Hold => 0.0,
            CameraInterp::Auto => {
                let (Some(cur), Some(next)) = (tr.keys.get(idx), tr.keys.get(idx + 1)) else {
                    return CameraInterp::EaseInOut.eval_f64(raw_t).clamp(0.0, 1.0);
                };
                if next.frame != fb {
                    return CameraInterp::EaseInOut.eval_f64(raw_t).clamp(0.0, 1.0);
                }
                let prev = idx.checked_sub(1).and_then(|p| tr.keys.get(p)).map(|k| (f64::from(k.frame), f64::from(k.value)));
                let next2 = tr.keys.get(idx + 2).map(|k| (f64::from(k.frame), f64::from(k.value)));
                let (cp1, cp2) = crate::camera::compute_auto_bezier_cps(
                    prev,
                    (f64::from(cur.frame), f64::from(cur.value)),
                    (f64::from(next.frame), f64::from(next.value)),
                    next2,
                );
                CameraInterp::Bezier { cp1, cp2 }.eval_f64(raw_t).clamp(0.0, 1.0)
            }
            other => other.eval_f64(raw_t).clamp(0.0, 1.0),
        }
    }

    fn resolve_spatial_infinity_frame(&self, pos_frames: &[u32], f: f64) -> Option<(InfinityMode, f64, f64, bool)> {
        let (&first_u, &last_u) = (pos_frames.first()?, pos_frames.last()?);
        if pos_frames.len() < 2 || last_u <= first_u {
            return None;
        }
        let first = f64::from(first_u);
        let last = f64::from(last_u);
        let is_pre = if f < first {
            true
        } else if f > last {
            false
        } else {
            return None;
        };
        let mode_of = |ch: AnimChannelId| -> Option<InfinityMode> {
            let tr = self.tracks.get(&ch).filter(|t| !t.is_empty())?;
            Some(if is_pre { tr.pre_infinity } else { tr.post_infinity })
        };
        let mode = match (mode_of(AnimChannelId::PosX), mode_of(AnimChannelId::PosY)) {
            (Some(x), _) if !x.is_constant() => x,
            (_, Some(y)) if !y.is_constant() => y,
            (Some(x), _) => x,
            (None, Some(y)) => y,
            (None, None) => InfinityMode::Constant,
        };
        let span = last - first;
        match mode {
            InfinityMode::Constant => None,
            InfinityMode::Cycle => {
                let wrapped = (f - first).rem_euclid(span);
                Some((mode, first + wrapped, 0.0, false))
            }
            InfinityMode::CycleOffset => {
                let cycles = ((f - first) / span).floor();
                let wrapped = (f - first).rem_euclid(span);
                Some((mode, first + wrapped, cycles, false))
            }
            InfinityMode::Oscillate => {
                let period = 2.0 * span;
                let phase = (f - first).rem_euclid(period);
                let (folded, reversed) = if phase <= span { (phase, false) } else { (period - phase, true) };
                Some((mode, first + folded, 0.0, reversed))
            }
        }
    }

    fn eval_spatial_position_in_range(&self, pos_frames: &[u32], f: f64) -> [f32; 2] {
        let (Some(&first), Some(&last)) = (pos_frames.first(), pos_frames.last()) else {
            return self.eval_scalar_position(f);
        };
        if pos_frames.len() < 2 || f <= f64::from(first) {
            return self.eval_scalar_position(f64::from(first));
        }
        if f >= f64::from(last) {
            return self.eval_scalar_position(f64::from(last));
        }
        let idx = pos_frames.partition_point(|&kf| f64::from(kf) <= f);
        let (Some(&fa), Some(&fb)) = (idx.checked_sub(1).and_then(|i| pos_frames.get(i)), pos_frames.get(idx)) else {
            return self.eval_scalar_position(f);
        };
        if (f - f64::from(fa)).abs() < 1e-9 {
            return self.eval_scalar_position(f64::from(fa));
        }
        let (out_tan, in_tan, active) = self.segment_has_spatial_handles(fa, fb);
        if !active {
            return self.eval_scalar_position(f);
        }
        let span = fb.saturating_sub(fa);
        if span == 0 {
            return self.eval_scalar_position(f64::from(fa));
        }
        let p0 = self.eval_scalar_position(f64::from(fa));
        let p3 = self.eval_scalar_position(f64::from(fb));
        let raw_t = ((f - f64::from(fa)) / f64::from(span)).clamp(0.0, 1.0);
        let u = self.resolve_spatial_segment_u(fa, fb, raw_t);
        let omt = 1.0 - u;
        let b0 = omt * omt * omt;
        let b1 = 3.0 * omt * omt * u;
        let b2 = 3.0 * omt * u * u;
        let b3 = u * u * u;
        let p1 = [f64::from(p0[0]) + f64::from(out_tan[0]), f64::from(p0[1]) + f64::from(out_tan[1])];
        let p2 = [f64::from(p3[0]) + f64::from(in_tan[0]), f64::from(p3[1]) + f64::from(in_tan[1])];
        let x = b0 * f64::from(p0[0]) + b1 * p1[0] + b2 * p2[0] + b3 * f64::from(p3[0]);
        let y = b0 * f64::from(p0[1]) + b1 * p1[1] + b2 * p2[1] + b3 * f64::from(p3[1]);
        [
            finite_clamp(x as f32, 0.0, -MAX_MOTION_OFFSET_PX, MAX_MOTION_OFFSET_PX),
            finite_clamp(y as f32, 0.0, -MAX_MOTION_OFFSET_PX, MAX_MOTION_OFFSET_PX),
        ]
    }

    /// Evaluates `(pos_x, pos_y)` at fractional `frame`, using decoupled 2D cubic spatial Bezier
    /// interpolation whenever either endpoint of the enclosing segment has a non-zero spatial handle,
    /// and honoring Pre/Post-Infinity modes (`Cycle`, `CycleOffset`, `Oscillate`) outside `[first, last]`.
    pub fn eval_position_at_f64(&self, frame: f64) -> [f32; 2] {
        if !self.enabled {
            return [0.0, 0.0];
        }
        let f = if frame.is_finite() { frame } else { 0.0 };
        if self.spatial_handles.is_empty() {
            return self.eval_scalar_position(f);
        }
        let pos_frames = self.position_key_frames();
        let (Some(&first), Some(&last)) = (pos_frames.first(), pos_frames.last()) else {
            return self.eval_scalar_position(f);
        };
        if pos_frames.len() < 2 {
            return self.eval_scalar_position(f);
        }
        if f < f64::from(first) || f > f64::from(last) {
            let Some((mode, remapped_f, cycles, _)) = self.resolve_spatial_infinity_frame(&pos_frames, f) else {
                return self.eval_scalar_position(f);
            };
            let base = self.eval_spatial_position_in_range(&pos_frames, remapped_f);
            if mode == InfinityMode::CycleOffset {
                let p_first = self.eval_scalar_position(f64::from(first));
                let p_last = self.eval_scalar_position(f64::from(last));
                let x = f64::from(base[0]) + cycles * (f64::from(p_last[0]) - f64::from(p_first[0]));
                let y = f64::from(base[1]) + cycles * (f64::from(p_last[1]) - f64::from(p_first[1]));
                return [
                    finite_clamp(x as f32, 0.0, -MAX_MOTION_OFFSET_PX, MAX_MOTION_OFFSET_PX),
                    finite_clamp(y as f32, 0.0, -MAX_MOTION_OFFSET_PX, MAX_MOTION_OFFSET_PX),
                ];
            }
            return base;
        }
        self.eval_spatial_position_in_range(&pos_frames, f)
    }

    fn segment_is_hold(&self, fa: u32, fb: u32) -> bool {
        let (_, _, spatial) = self.segment_has_spatial_handles(fa, fb);
        let key_interp = |ch: AnimChannelId| -> Option<CameraInterp> {
            let tr = self.tracks.get(&ch)?;
            let idx = tr.keys.partition_point(|k| k.frame <= fa);
            idx.checked_sub(1).and_then(|i| tr.keys.get(i)).map(|k| k.interp)
        };
        if spatial {
            let interp = self
                .tracks
                .get(&AnimChannelId::PosX)
                .and_then(|t| t.key_at(fa))
                .or_else(|| self.tracks.get(&AnimChannelId::PosY).and_then(|t| t.key_at(fa)))
                .map_or(CameraInterp::Linear, |k| k.interp);
            return interp == CameraInterp::Hold;
        }
        let ix = key_interp(AnimChannelId::PosX);
        let iy = key_interp(AnimChannelId::PosY);
        let x_static = ix.is_none() || ix == Some(CameraInterp::Hold);
        let y_static = iy.is_none() || iy == Some(CameraInterp::Hold);
        x_static && y_static && (ix == Some(CameraInterp::Hold) || iy == Some(CameraInterp::Hold))
    }

    fn segment_tangent_at(&self, fa: u32, fb: u32, t: f64) -> Option<(f64, f64)> {
        const EPS: f64 = 0.05;
        const VEL_EPS: f64 = 1e-4;
        let lo = f64::from(fa);
        let hi = f64::from(fb);
        let span = hi - lo;
        if span <= 1e-6 || self.segment_is_hold(fa, fb) {
            return None;
        }
        let margin = (span * 0.01).min(1e-4);
        let hi_safe = (hi - margin).max(lo);
        let step = EPS.min(span * 0.25);
        let tc = t.clamp(lo, hi_safe);
        let (t0, t1) = if (tc - lo).abs() < 1e-6 {
            (lo, (lo + step).min(hi_safe))
        } else if (tc - hi_safe).abs() < 1e-6 {
            ((hi_safe - step).max(lo), hi_safe)
        } else {
            ((tc - step).max(lo), (tc + step).min(hi_safe))
        };
        if t1 - t0 <= 1e-7 {
            return None;
        }
        let a = self.eval_position_at_f64(t0);
        let b = self.eval_position_at_f64(t1);
        let dx = f64::from(b[0]) - f64::from(a[0]);
        let dy = f64::from(b[1]) - f64::from(a[1]);
        (dx.is_finite() && dy.is_finite() && dx.hypot(dy) >= VEL_EPS).then_some((dx, dy))
    }

    fn scan_segment_tangent(&self, fa: u32, fb: u32, hi_limit: f64, reverse: bool) -> Option<(f64, f64)> {
        let lo = f64::from(fa);
        let hi = f64::from(fb).min(hi_limit);
        if hi <= lo + 1e-6 || self.segment_is_hold(fa, fb) {
            return None;
        }
        let span = hi - lo;
        let fracs: [f64; 3] = if reverse { [0.95, 0.5, 0.05] } else { [0.05, 0.5, 0.95] };
        for frac in fracs {
            if let Some(v) = self.segment_tangent_at(fa, fb, lo + span * frac) {
                return Some(v);
            }
        }
        None
    }

    fn direct_tangent_in_range(&self, pos_frames: &[u32], f: f64) -> Option<(f64, f64)> {
        const EPS: f64 = 0.05;
        const VEL_EPS: f64 = 1e-4;
        let first = f64::from(*pos_frames.first()?);
        let last = f64::from(*pos_frames.last()?);
        if f < first || f > last {
            return None;
        }
        let idx = pos_frames.partition_point(|&kf| f64::from(kf) <= f);
        if idx == 0 {
            return self.segment_tangent_at(*pos_frames.first()?, *pos_frames.get(1)?, first);
        }
        if idx >= pos_frames.len() {
            let n = pos_frames.len();
            return self.segment_tangent_at(*pos_frames.get(n - 2)?, *pos_frames.get(n - 1)?, last);
        }
        let fa = *pos_frames.get(idx - 1)?;
        let fb = *pos_frames.get(idx)?;
        if (f - f64::from(fa)).abs() < 1e-6 && idx >= 2 {
            let f_prev = *pos_frames.get(idx - 2)?;
            if !self.segment_is_hold(f_prev, fa) && !self.segment_is_hold(fa, fb) {
                let step = EPS.min(f64::from(fa.saturating_sub(f_prev)) * 0.25).min(f64::from(fb.saturating_sub(fa)) * 0.25);
                if step > 1e-6 {
                    let a = self.eval_position_at_f64(f - step);
                    let b = self.eval_position_at_f64(f + step);
                    let dx = f64::from(b[0]) - f64::from(a[0]);
                    let dy = f64::from(b[1]) - f64::from(a[1]);
                    if dx.is_finite() && dy.is_finite() && dx.hypot(dy) >= VEL_EPS {
                        return Some((dx, dy));
                    }
                }
            }
            return self
                .segment_tangent_at(f_prev, fa, f64::from(fa))
                .or_else(|| self.segment_tangent_at(fa, fb, f64::from(fa)));
        }
        self.segment_tangent_at(fa, fb, f)
    }

    fn direct_tangent_at(&self, pos_frames: &[u32], f: f64) -> Option<(f64, f64)> {
        let first = f64::from(*pos_frames.first()?);
        let last = f64::from(*pos_frames.last()?);
        if f < first || f > last {
            let (_, remapped_f, _, reversed) = self.resolve_spatial_infinity_frame(pos_frames, f)?;
            let (dx, dy) = self.direct_tangent_in_range(pos_frames, remapped_f)?;
            return Some(if reversed { (-dx, -dy) } else { (dx, dy) });
        }
        self.direct_tangent_in_range(pos_frames, f)
    }

    /// Evaluates the additive Auto-Orient heading angle (in degrees) along the motion path at
    /// fractional `frame`, holding the last valid non-zero tangent across Hold or stationary segments
    /// and honoring Pre/Post-Infinity modes (`Cycle`, `CycleOffset`, `Oscillate`).
    pub fn eval_auto_orient_deg_at_f64(&self, frame: f64) -> f32 {
        if !self.enabled || !self.auto_orient {
            return 0.0;
        }
        let pos_frames = self.position_key_frames();
        if pos_frames.len() < 2 {
            return 0.0;
        }
        let f = if frame.is_finite() { frame } else { 0.0 };
        let inf = self.resolve_spatial_infinity_frame(&pos_frames, f);
        let scan_f = inf.map_or(f, |(_, rf, _, _)| rf);
        let reversed = inf.is_some_and(|(_, _, _, rev)| rev);
        let tangent = self
            .direct_tangent_at(&pos_frames, f)
            .or_else(|| {
                for win in pos_frames.windows(2).rev() {
                    if let [fa, fb] = *win
                        && f64::from(fa) < scan_f
                        && let Some((dx, dy)) = self.scan_segment_tangent(fa, fb, scan_f, true)
                    {
                        return Some(if reversed { (-dx, -dy) } else { (dx, dy) });
                    }
                }
                None
            })
            .or_else(|| {
                for win in pos_frames.windows(2) {
                    if let [fa, fb] = *win
                        && f64::from(fb) > scan_f
                        && let Some((dx, dy)) = self.scan_segment_tangent(fa, fb, f64::from(fb), false)
                    {
                        return Some(if reversed { (-dx, -dy) } else { (dx, dy) });
                    }
                }
                None
            });
        let Some((dx, dy)) = tangent else {
            return 0.0;
        };
        let deg = dy.atan2(dx).to_degrees() as f32 + finite_clamp(self.auto_orient_offset_deg, 0.0, -360.0, 360.0);
        if deg.is_finite() { deg } else { 0.0 }
    }

    /// Evaluates the transform pose at fractional `frame`. Returns neutral identity when disabled.
    pub fn eval_transform_at_f64(&self, frame: f64, base_z: f32) -> LayerTransformPose {
        if !self.enabled {
            return LayerTransformPose::default();
        }
        let eval_opt = |ch: AnimChannelId, fallback: f32| -> Option<f32> {
            let track = self.tracks.get(&ch).filter(|t| !t.is_empty())?;
            let (_, min, max) = ch.bounds();
            Some(track.eval_at_f64(frame, fallback, min, max))
        };
        let [pos_x, pos_y] = self.eval_position_at_f64(frame);
        let base_rot = eval_opt(AnimChannelId::Rotation, 0.0).unwrap_or(0.0);
        let orient_deg = if self.auto_orient { self.eval_auto_orient_deg_at_f64(frame) } else { 0.0 };
        let rotation = finite_clamp(base_rot + orient_deg, 0.0, -MAX_MOTION_ROTATION_DEG, MAX_MOTION_ROTATION_DEG);
        LayerTransformPose {
            pos_x,
            pos_y,
            depth_z: eval_opt(AnimChannelId::DepthZ, clamp_depth_z(base_z)),
            scale_x: eval_opt(AnimChannelId::ScaleX, 1.0).unwrap_or(1.0),
            scale_y: eval_opt(AnimChannelId::ScaleY, 1.0).unwrap_or(1.0),
            rotation,
            opacity: eval_opt(AnimChannelId::Opacity, 1.0).unwrap_or(1.0),
            pivot: sanitize_pivot(self.pivot),
        }
    }

    /// Evaluates the transform pose at integer `frame`.
    pub fn eval_transform_at(&self, frame: usize, base_z: f32) -> LayerTransformPose {
        self.eval_transform_at_f64(frame as f64, base_z)
    }

    /// Returns a copy of `base` with any keyed FX scalar channels overridden at fractional `frame`,
    /// then sanitized.
    pub fn eval_fx_at_f64(&self, base: &LayerAnimFx, frame: f64) -> LayerAnimFx {
        let mut out = base.clone();
        if !self.enabled {
            return out;
        }
        let mut any = false;
        for (&ch, track) in &self.tracks {
            if !ch.is_fx() || track.is_empty() {
                continue;
            }
            let (def, min, max) = ch.bounds();
            let val = track.eval_at_f64(frame, def, min, max);
            apply_fx_channel(&mut out, ch, val);
            any = true;
        }
        if any {
            out.sanitize();
        }
        out
    }

    /// Returns a copy of `base` with any keyed FX scalar channels overridden at integer `frame`.
    pub fn eval_fx_at(&self, base: &LayerAnimFx, frame: usize) -> LayerAnimFx {
        self.eval_fx_at_f64(base, frame as f64)
    }

    /// Evaluates keyed numeric adjustment channels against `base` at integer `frame`, returning
    /// `Cow::Borrowed(base)` when disabled or no matching adjustment tracks have keyframes.
    pub fn eval_adjustment_at<'a>(&self, base: &'a Adjustment, frame: usize) -> Cow<'a, Adjustment> {
        if !self.enabled {
            return Cow::Borrowed(base);
        }
        let channels = AnimChannelId::adjustment_channels_for(base);
        if channels.is_empty() || !channels.iter().any(|ch| self.tracks.get(ch).is_some_and(|t| !t.is_empty())) {
            return Cow::Borrowed(base);
        }
        let mut out = base.clone();
        for &ch in channels {
            let Some(track) = self.tracks.get(&ch).filter(|t| !t.is_empty()) else {
                continue;
            };
            let (def, min, max) = ch.bounds();
            let val = track.eval_at(frame, def, min, max);
            apply_adjustment_channel(&mut out, ch, val);
        }
        Cow::Owned(out)
    }

    /// Hashes the evaluated transform pose and evaluated keyed FX / adjustment scalars at `frame`
    /// so held segments produce identical content stamps.
    pub fn hash_at(&self, frame: usize, base_z: f32, h: &mut impl Hasher) {
        self.enabled.hash(h);
        if !self.enabled {
            return;
        }
        self.auto_orient.hash(h);
        canon_bits(self.auto_orient_offset_deg).hash(h);
        self.eval_transform_at(frame, base_z).hash_into(h);
        let extra_count = self.tracks.iter().filter(|(ch, t)| !ch.is_transform() && !t.is_empty()).count();
        extra_count.hash(h);
        for (&ch, track) in &self.tracks {
            if ch.is_transform() || track.is_empty() {
                continue;
            }
            ch.hash(h);
            let (def, min, max) = ch.bounds();
            let val = track.eval_at(frame, def, min, max);
            canon_bits(val).hash(h);
        }
    }
}

fn sanitize_pivot(pivot: Option<[f32; 2]>) -> Option<[f32; 2]> {
    pivot.and_then(|[x, y]| {
        (x.is_finite() && y.is_finite())
            .then_some([x.clamp(-MAX_MOTION_OFFSET_PX, MAX_MOTION_OFFSET_PX), y.clamp(-MAX_MOTION_OFFSET_PX, MAX_MOTION_OFFSET_PX)])
    })
}

fn apply_fx_channel(out: &mut LayerAnimFx, ch: AnimChannelId, val: f32) {
    match ch {
        AnimChannelId::FxTimingSpeed => out.timing.speed = val,
        AnimChannelId::FxWaveAmplitude => out.wave.amplitude_px = val,
        AnimChannelId::FxWaveWavelength => out.wave.wavelength_px = val,
        AnimChannelId::FxWaveFrequency => out.wave.frequency_hz = val,
        AnimChannelId::FxWaveAngle => out.wave.angle_deg = val,
        AnimChannelId::FxWaveSwayBias => out.wave.sway_bias = val,
        AnimChannelId::FxTurbStrength => out.turbulence.strength_px = val,
        AnimChannelId::FxTurbScale => out.turbulence.scale_px = val,
        AnimChannelId::FxTurbSpeed => out.turbulence.speed_hz = val,
        AnimChannelId::FxTurbSwirl => out.turbulence.swirl_amount = val,
        AnimChannelId::FxLightRaysSourceX => out.light_rays.source_x = val,
        AnimChannelId::FxLightRaysSourceY => out.light_rays.source_y = val,
        AnimChannelId::FxLightRaysIntensity => out.light_rays.intensity = val,
        AnimChannelId::FxLightRaysLength => out.light_rays.length = val,
        AnimChannelId::FxLightRaysThreshold => out.light_rays.threshold = val,
        AnimChannelId::FxLightRaysShimmer => out.light_rays.shimmer_amount = val,
        AnimChannelId::FxWaterHorizonY => out.water.horizon_y = val,
        AnimChannelId::FxWaterAmplitude => out.water.wave_amplitude_px = val,
        AnimChannelId::FxWaterFrequency => out.water.wave_frequency = val,
        AnimChannelId::FxWaterSpeed => out.water.speed_hz = val,
        AnimChannelId::FxWaterShimmer => out.water.shimmer_strength = val,
        AnimChannelId::FxWaterReflectionOpacity => out.water.reflection_opacity = val,
        AnimChannelId::FxCelLightAngle => out.cel_shading.light_angle_deg = val,
        AnimChannelId::FxCelShadowWidth => out.cel_shading.shadow_width_px = val,
        AnimChannelId::FxCelShadowSoftness => out.cel_shading.shadow_softness = val,
        AnimChannelId::FxCelShadowOpacity => out.cel_shading.shadow_opacity = val,
        AnimChannelId::FxCelRimWidth => out.cel_shading.rim_width_px = val,
        AnimChannelId::FxCelRimIntensity => out.cel_shading.rim_intensity = val,
        AnimChannelId::FxLineBoilAmplitude => out.line_boil.amplitude_px = val,
        AnimChannelId::FxLineBoilScale => out.line_boil.scale_px = val,
        AnimChannelId::FxDriftSpeedX => out.drift.speed_x_px_s = val,
        AnimChannelId::FxDriftSpeedY => out.drift.speed_y_px_s = val,
        AnimChannelId::PosX
        | AnimChannelId::PosY
        | AnimChannelId::DepthZ
        | AnimChannelId::ScaleX
        | AnimChannelId::ScaleY
        | AnimChannelId::Rotation
        | AnimChannelId::Opacity
        | AnimChannelId::AdjExposure
        | AnimChannelId::AdjExposureOffset
        | AnimChannelId::AdjExposureGamma
        | AnimChannelId::AdjHue
        | AnimChannelId::AdjSaturation
        | AnimChannelId::AdjLightness
        | AnimChannelId::AdjBrightness
        | AnimChannelId::AdjContrast
        | AnimChannelId::AdjCbShadowsR
        | AnimChannelId::AdjCbShadowsG
        | AnimChannelId::AdjCbShadowsB
        | AnimChannelId::AdjCbMidtonesR
        | AnimChannelId::AdjCbMidtonesG
        | AnimChannelId::AdjCbMidtonesB
        | AnimChannelId::AdjCbHighlightsR
        | AnimChannelId::AdjCbHighlightsG
        | AnimChannelId::AdjCbHighlightsB
        | AnimChannelId::AdjVibrance
        | AnimChannelId::AdjVibranceSat
        | AnimChannelId::AdjPhotoFilterDensity
        | AnimChannelId::AdjThresholdLevel
        | AnimChannelId::AdjPosterizeLevels => {}
    }
}

fn apply_adjustment_channel(out: &mut Adjustment, ch: AnimChannelId, val: f32) {
    match (out, ch) {
        (Adjustment::Exposure { exposure, .. }, AnimChannelId::AdjExposure) => *exposure = val.clamp(-20.0, 20.0),
        (Adjustment::Exposure { offset, .. }, AnimChannelId::AdjExposureOffset) => *offset = val.clamp(-0.5, 0.5),
        (Adjustment::Exposure { gamma, .. }, AnimChannelId::AdjExposureGamma) => *gamma = val.clamp(0.01, 9.99),
        (Adjustment::HueSaturation { hue, colorize, .. }, AnimChannelId::AdjHue) => {
            *hue = if *colorize { val.clamp(0.0, 360.0) } else { val.clamp(-180.0, 180.0) };
        }
        (Adjustment::HueSaturation { saturation, colorize, .. }, AnimChannelId::AdjSaturation) => {
            *saturation = if *colorize { val.clamp(0.0, 100.0) } else { val.clamp(-100.0, 100.0) };
        }
        (Adjustment::HueSaturation { lightness, .. }, AnimChannelId::AdjLightness) => *lightness = val.clamp(-100.0, 100.0),
        (Adjustment::BrightnessContrast { brightness, .. }, AnimChannelId::AdjBrightness) => *brightness = val.clamp(-150.0, 150.0),
        (Adjustment::BrightnessContrast { contrast, legacy, .. }, AnimChannelId::AdjContrast) => {
            *contrast = if *legacy { val.clamp(-100.0, 100.0) } else { val.clamp(-50.0, 100.0) };
        }
        (Adjustment::ColorBalance { shadows, .. }, AnimChannelId::AdjCbShadowsR) => shadows[0] = val.clamp(-100.0, 100.0),
        (Adjustment::ColorBalance { shadows, .. }, AnimChannelId::AdjCbShadowsG) => shadows[1] = val.clamp(-100.0, 100.0),
        (Adjustment::ColorBalance { shadows, .. }, AnimChannelId::AdjCbShadowsB) => shadows[2] = val.clamp(-100.0, 100.0),
        (Adjustment::ColorBalance { midtones, .. }, AnimChannelId::AdjCbMidtonesR) => midtones[0] = val.clamp(-100.0, 100.0),
        (Adjustment::ColorBalance { midtones, .. }, AnimChannelId::AdjCbMidtonesG) => midtones[1] = val.clamp(-100.0, 100.0),
        (Adjustment::ColorBalance { midtones, .. }, AnimChannelId::AdjCbMidtonesB) => midtones[2] = val.clamp(-100.0, 100.0),
        (Adjustment::ColorBalance { highlights, .. }, AnimChannelId::AdjCbHighlightsR) => highlights[0] = val.clamp(-100.0, 100.0),
        (Adjustment::ColorBalance { highlights, .. }, AnimChannelId::AdjCbHighlightsG) => highlights[1] = val.clamp(-100.0, 100.0),
        (Adjustment::ColorBalance { highlights, .. }, AnimChannelId::AdjCbHighlightsB) => highlights[2] = val.clamp(-100.0, 100.0),
        (Adjustment::Vibrance { vibrance, .. }, AnimChannelId::AdjVibrance) => *vibrance = val.clamp(-100.0, 100.0),
        (Adjustment::Vibrance { saturation, .. }, AnimChannelId::AdjVibranceSat) => *saturation = val.clamp(-100.0, 100.0),
        (Adjustment::PhotoFilter { density, .. }, AnimChannelId::AdjPhotoFilterDensity) => *density = val.clamp(0.0, 100.0) / 100.0,
        (Adjustment::Threshold { level }, AnimChannelId::AdjThresholdLevel) => *level = val.clamp(1.0, 255.0).round() / 255.0,
        (Adjustment::Posterize { levels }, AnimChannelId::AdjPosterizeLevels) => *levels = val.clamp(2.0, 255.0).round() as u32,
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use photocraft_geom::Point;

    use super::*;

    #[test]
    fn scalar_track_evaluates_hold_linear_ease_bezier_and_reverse_symmetry() {
        let mut tr = ScalarTrack::default();
        tr.set_key(ScalarKey { frame: 10, value: 10.0, interp: CameraInterp::Hold, breakdown: false }, 0.0, -500.0, 500.0);
        tr.set_key(ScalarKey { frame: 20, value: 30.0, interp: CameraInterp::Linear, breakdown: false }, 0.0, -500.0, 500.0);
        tr.set_key(ScalarKey { frame: 30, value: 70.0, interp: CameraInterp::EaseInOut, breakdown: true }, 0.0, -500.0, 500.0);
        tr.set_key(
            ScalarKey { frame: 40, value: 110.0, interp: CameraInterp::Bezier { cp1: [0.25, 1.8], cp2: [0.75, 1.8] }, breakdown: false },
            0.0,
            -500.0,
            500.0,
        );
        tr.set_key(ScalarKey { frame: 50, value: 210.0, interp: CameraInterp::Linear, breakdown: false }, 0.0, -500.0, 500.0);

        // Clamp before first key and after last key.
        assert_eq!(tr.eval_at(0, 0.0, -500.0, 500.0), 10.0);
        assert_eq!(tr.eval_at(9, 0.0, -500.0, 500.0), 10.0);
        assert_eq!(tr.eval_at(80, 0.0, -500.0, 500.0), 210.0);

        // Hold segment [10..20).
        assert_eq!(tr.eval_at(10, 0.0, -500.0, 500.0), 10.0);
        assert_eq!(tr.eval_at(15, 0.0, -500.0, 500.0), 10.0);
        assert_eq!(tr.eval_at(19, 0.0, -500.0, 500.0), 10.0);
        assert_eq!(tr.eval_at(20, 0.0, -500.0, 500.0), 30.0);

        // Linear segment [20..30].
        assert!((tr.eval_at(25, 0.0, -500.0, 500.0) - 50.0).abs() < 1e-4);

        // EaseInOut segment [30..40]: midpoint matches linear midpoint, quarters deviate smoothly.
        assert!((tr.eval_at(35, 0.0, -500.0, 500.0) - 90.0).abs() < 1e-4);
        let q1 = tr.eval_at_f64(32.5, 0.0, -500.0, 500.0);
        assert!(q1 > 70.0 && q1 < 80.0, "ease-in-out starts slower than linear: {q1}");

        // Bezier segment [40..50] with Y overshoot > 1.0 exceeds endpoint value 210.0.
        let mid_bez = tr.eval_at(45, 0.0, -500.0, 500.0);
        assert!(mid_bez > 210.0, "bezier Y overshoot should exceed 210.0, got {mid_bez}");

        // Neighbor queries.
        assert_eq!(tr.prev_key_frame(10), None);
        assert_eq!(tr.prev_key_frame(20), Some(10));
        assert_eq!(tr.prev_key_frame(25), Some(20));
        assert_eq!(tr.next_key_frame(25), Some(30));
        assert_eq!(tr.next_key_frame(30), Some(40));
        assert_eq!(tr.next_key_frame(50), None);

        // Reverse range symmetry with an asymmetric Bezier curve.
        let mut asym = ScalarTrack::default();
        asym.set_key(
            ScalarKey { frame: 0, value: 0.0, interp: CameraInterp::Bezier { cp1: [0.15, 0.9], cp2: [0.6, 0.2] }, breakdown: false },
            0.0,
            -500.0,
            500.0,
        );
        asym.set_key(ScalarKey { frame: 20, value: 100.0, interp: CameraInterp::EaseIn, breakdown: false }, 0.0, -500.0, 500.0);
        asym.set_key(ScalarKey { frame: 30, value: 160.0, interp: CameraInterp::Linear, breakdown: false }, 0.0, -500.0, 500.0);

        let before: Vec<f32> = (0..=30).map(|f| asym.eval_at(f, 0.0, -500.0, 500.0)).collect();
        let reversed_count = asym.reverse_range(0, 30);
        assert_eq!(reversed_count, 3);
        for f in 0..=30 {
            let after = asym.eval_at(f, 0.0, -500.0, 500.0);
            let expected = before[30 - f];
            assert!((after - expected).abs() < 1e-3, "frame {f}: reversed {after} != mirrored {expected}");
        }
    }

    #[test]
    fn layer_motion_sanitize_clamps_hostile_values_and_drops_empty_tracks() {
        let mut motion = LayerMotion { enabled: true, pivot: Some([f32::NAN, 10.0]), ..Default::default() };
        motion.tracks.insert(
            AnimChannelId::PosX,
            ScalarTrack::from_keys(vec![
                ScalarKey { frame: 10, value: f32::INFINITY, interp: CameraInterp::Linear, breakdown: false },
                ScalarKey { frame: 2, value: -1e9, interp: CameraInterp::Bezier { cp1: [-5.0, 99.0], cp2: [5.0, f32::NAN] }, breakdown: false },
                ScalarKey { frame: 2, value: 250_000.0, interp: CameraInterp::EaseOut, breakdown: true },
            ]),
        );
        motion.tracks.insert(
            AnimChannelId::ScaleX,
            ScalarTrack::from_keys(vec![
                ScalarKey { frame: 0, value: -5.0, interp: CameraInterp::Linear, breakdown: false },
                ScalarKey { frame: 5, value: 500.0, interp: CameraInterp::Linear, breakdown: false },
            ]),
        );
        motion.tracks.insert(AnimChannelId::Opacity, ScalarTrack::default());
        motion.tracks.insert(
            AnimChannelId::FxCelShadowWidth,
            ScalarTrack::from_keys(vec![
                ScalarKey { frame: 0, value: f32::NAN, interp: CameraInterp::Linear, breakdown: false },
                ScalarKey { frame: 4, value: 999.0, interp: CameraInterp::Linear, breakdown: false },
            ]),
        );
        motion.tracks.insert(
            AnimChannelId::FxCelRimIntensity,
            ScalarTrack::from_keys(vec![
                ScalarKey { frame: 0, value: -3.0, interp: CameraInterp::Linear, breakdown: false },
                ScalarKey { frame: 4, value: 50.0, interp: CameraInterp::Linear, breakdown: false },
            ]),
        );

        motion.sanitize();

        // Non-finite pivot dropped; empty track dropped.
        assert_eq!(motion.pivot, None);
        assert!(!motion.tracks.contains_key(&AnimChannelId::Opacity));

        // Duplicate frame 2 kept last key and clamped; frame 10 fell back to default (0.0).
        let pos_x = motion.track(AnimChannelId::PosX).expect("posX kept");
        assert_eq!(pos_x.len(), 2);
        assert_eq!(pos_x.keys[0].frame, 2);
        assert_eq!(pos_x.keys[0].value, MAX_MOTION_OFFSET_PX);
        assert!(pos_x.keys[0].breakdown);
        assert_eq!(pos_x.keys[1].frame, 10);
        assert_eq!(pos_x.keys[1].value, 0.0);

        // ScaleX clamped to [MIN_MOTION_SCALE, MAX_MOTION_SCALE].
        let scale_x = motion.track(AnimChannelId::ScaleX).expect("scaleX kept");
        assert_eq!(scale_x.keys[0].value, MIN_MOTION_SCALE);
        assert_eq!(scale_x.keys[1].value, MAX_MOTION_SCALE);

        // FxCel* tracks sanitize NaN -> default and clamp out-of-range values cleanly.
        let cel_sw = motion.track(AnimChannelId::FxCelShadowWidth).expect("fxCelShadowWidth kept");
        assert_eq!(cel_sw.keys[0].value, 16.0);
        assert_eq!(cel_sw.keys[1].value, MAX_CEL_SHADOW_WIDTH_PX);
        let cel_ri = motion.track(AnimChannelId::FxCelRimIntensity).expect("fxCelRimIntensity kept");
        assert_eq!(cel_ri.keys[0].value, 0.0);
        assert_eq!(cel_ri.keys[1].value, MAX_CEL_RIM_INTENSITY);

        // Finite pivot out of range gets clamped, and sanitize is idempotent.
        motion.pivot = Some([999_999.0, -999_999.0]);
        motion.sanitize();
        assert_eq!(motion.pivot, Some([MAX_MOTION_OFFSET_PX, -MAX_MOTION_OFFSET_PX]));

        let once = motion.clone();
        motion.sanitize();
        assert_eq!(once, motion);

        // Channel id round-trip check across all channels.
        for &ch in AnimChannelId::ALL {
            assert_eq!(AnimChannelId::from_id(ch.id()), Some(ch));
            assert!(!ch.label().is_empty());
        }
    }

    #[test]
    fn layer_motion_eval_transform_affine_and_fx_overrides() {
        let mut motion = LayerMotion { enabled: true, pivot: Some([100.0, 50.0]), ..Default::default() };
        motion.set_key(AnimChannelId::PosX, ScalarKey { frame: 0, value: 12.0, ..Default::default() });
        motion.set_key(AnimChannelId::PosY, ScalarKey { frame: 0, value: -8.0, ..Default::default() });
        motion.set_key(AnimChannelId::ScaleX, ScalarKey { frame: 0, value: 2.0, ..Default::default() });
        motion.set_key(AnimChannelId::ScaleY, ScalarKey { frame: 0, value: 0.5, ..Default::default() });
        motion.set_key(AnimChannelId::Rotation, ScalarKey { frame: 0, value: 90.0, ..Default::default() });
        motion.set_key(AnimChannelId::Opacity, ScalarKey { frame: 0, value: 0.75, ..Default::default() });

        let pose = motion.eval_transform_at(0, -40.0);
        assert_eq!(pose.depth_z, None, "unkeyed DepthZ must stay None");
        assert!(!pose.is_identity());
        assert_eq!(pose.opacity, 0.75);

        // Pivot maps to pivot + (pos_x, pos_y) under scale + rotation.
        let aff = pose.to_affine([0.0, 0.0]);
        let mapped_pivot = aff.apply(Point::new(100.0, 50.0));
        assert!((mapped_pivot.x - 112.0).abs() < 1e-6);
        assert!((mapped_pivot.y - 42.0).abs() < 1e-6);

        // Point (110, 50) -> relative (+10, 0) -> scale (+20, 0) -> rotate +90deg (0, +20) -> dest (112, 62).
        let mapped_pt = aff.apply(Point::new(110.0, 50.0));
        assert!((mapped_pt.x - 112.0).abs() < 1e-6);
        assert!((mapped_pt.y - 62.0).abs() < 1e-6);

        // Keying DepthZ produces Some(z).
        motion.set_key(AnimChannelId::DepthZ, ScalarKey { frame: 0, value: -120.0, ..Default::default() });
        assert_eq!(motion.eval_transform_at(0, -40.0).depth_z, Some(-120.0));

        // Keyed FX channels override matching LayerAnimFx fields and sanitize (wrapping angle),
        // while unkeyed fields remain intact.
        motion.set_key(AnimChannelId::FxWaveAmplitude, ScalarKey { frame: 0, value: 42.0, ..Default::default() });
        motion.set_key(AnimChannelId::FxWaveAngle, ScalarKey { frame: 0, value: 450.0, ..Default::default() });
        motion.set_key(AnimChannelId::FxWaterHorizonY, ScalarKey { frame: 0, value: 0.4, ..Default::default() });
        motion.set_key(AnimChannelId::FxCelLightAngle, ScalarKey { frame: 0, value: -45.0, ..Default::default() });
        motion.set_key(AnimChannelId::FxCelShadowWidth, ScalarKey { frame: 0, value: 24.0, ..Default::default() });
        motion.set_key(AnimChannelId::FxCelShadowSoftness, ScalarKey { frame: 0, value: 0.2, ..Default::default() });
        motion.set_key(AnimChannelId::FxCelShadowOpacity, ScalarKey { frame: 0, value: 0.6, ..Default::default() });
        motion.set_key(AnimChannelId::FxCelRimWidth, ScalarKey { frame: 0, value: 8.0, ..Default::default() });
        motion.set_key(AnimChannelId::FxCelRimIntensity, ScalarKey { frame: 0, value: 1.4, ..Default::default() });

        let mut base_fx = LayerAnimFx::default();
        base_fx.wave.enabled = true;
        base_fx.wave.wavelength_px = 210.0;
        base_fx.water.enabled = true;
        base_fx.water.reflection_opacity = 0.7;
        base_fx.cel_shading.enabled = true;
        base_fx.cel_shading.preserve_lineart = 0.92;

        let eval_fx = motion.eval_fx_at(&base_fx, 0);
        assert_eq!(eval_fx.wave.amplitude_px, 42.0);
        assert!((eval_fx.wave.angle_deg - 90.0).abs() < 1e-4, "450 deg wraps to 90 deg after sanitize");
        assert_eq!(eval_fx.wave.wavelength_px, 210.0, "unkeyed wavelength preserved");
        assert_eq!(eval_fx.water.horizon_y, 0.4);
        assert_eq!(eval_fx.water.reflection_opacity, 0.7, "unkeyed reflection opacity preserved");
        assert!((eval_fx.cel_shading.light_angle_deg - 315.0).abs() < 1e-4, "-45 deg wraps to 315 deg after sanitize");
        assert_eq!(eval_fx.cel_shading.shadow_width_px, 24.0);
        assert_eq!(eval_fx.cel_shading.shadow_softness, 0.2);
        assert_eq!(eval_fx.cel_shading.shadow_opacity, 0.6);
        assert_eq!(eval_fx.cel_shading.rim_width_px, 8.0);
        assert_eq!(eval_fx.cel_shading.rim_intensity, 1.4);
        assert_eq!(eval_fx.cel_shading.preserve_lineart, 0.92, "unkeyed cel shading field preserved");
    }

    #[test]
    fn scalar_track_live_auto_infinity_modes_and_curve_preserving_insert() {
        // 1. Live Auto updates dynamically when neighbor moves, with zero overshoot.
        let mut auto_tr = ScalarTrack::from_keys(vec![
            ScalarKey { frame: 0, value: 0.0, interp: CameraInterp::Auto, breakdown: false },
            ScalarKey { frame: 10, value: 100.0, interp: CameraInterp::Auto, breakdown: false },
            ScalarKey { frame: 20, value: 100.0, interp: CameraInterp::Auto, breakdown: false },
        ]);
        let mid_flat_neighbor = auto_tr.eval_at_f64(5.0, 0.0, -500.0, 500.0);
        for f in 0..=10 {
            let v = auto_tr.eval_at_f64(f as f64, 0.0, -500.0, 500.0);
            assert!((0.0..=100.0).contains(&v), "Auto must not overshoot at F{f}: {v}");
        }
        auto_tr.set_key(ScalarKey { frame: 20, value: 300.0, interp: CameraInterp::Auto, breakdown: false }, 0.0, -500.0, 500.0);
        let mid_rising_neighbor = auto_tr.eval_at_f64(5.0, 0.0, -500.0, 500.0);
        assert!(
            (mid_rising_neighbor - mid_flat_neighbor).abs() > 1.0,
            "Auto tangent must update live when neighbor moves: before={mid_flat_neighbor}, after={mid_rising_neighbor}"
        );

        // 2. Infinity modes: Cycle, CycleOffset, Oscillate (linear and log space).
        let mut cyc = ScalarTrack::from_keys(vec![
            ScalarKey { frame: 10, value: 10.0, interp: CameraInterp::Linear, breakdown: false },
            ScalarKey { frame: 20, value: 20.0, interp: CameraInterp::Linear, breakdown: false },
        ]);
        cyc.pre_infinity = InfinityMode::Cycle;
        cyc.post_infinity = InfinityMode::Cycle;
        assert!((cyc.eval_at_f64(5.0, 0.0, -1000.0, 1000.0) - 15.0).abs() < 1e-4);
        assert!((cyc.eval_at_f64(25.0, 0.0, -1000.0, 1000.0) - 15.0).abs() < 1e-4);

        cyc.pre_infinity = InfinityMode::CycleOffset;
        cyc.post_infinity = InfinityMode::CycleOffset;
        assert!((cyc.eval_at_f64(5.0, 0.0, -1000.0, 1000.0) - 5.0).abs() < 1e-4);
        assert!((cyc.eval_at_f64(25.0, 0.0, -1000.0, 1000.0) - 25.0).abs() < 1e-4);

        cyc.pre_infinity = InfinityMode::Oscillate;
        cyc.post_infinity = InfinityMode::Oscillate;
        assert!((cyc.eval_at_f64(5.0, 0.0, -1000.0, 1000.0) - 15.0).abs() < 1e-4);
        assert!((cyc.eval_at_f64(0.0, 0.0, -1000.0, 1000.0) - 20.0).abs() < 1e-4);
        assert!((cyc.eval_at_f64(25.0, 0.0, -1000.0, 1000.0) - 15.0).abs() < 1e-4);
        assert!((cyc.eval_at_f64(30.0, 0.0, -1000.0, 1000.0) - 10.0).abs() < 1e-4);

        // Log-space CycleOffset doubles per cycle (1 -> 2 -> 4).
        let mut log_tr = ScalarTrack::from_keys(vec![
            ScalarKey { frame: 0, value: 1.0, interp: CameraInterp::Linear, breakdown: false },
            ScalarKey { frame: 10, value: 2.0, interp: CameraInterp::Linear, breakdown: false },
        ]);
        log_tr.post_infinity = InfinityMode::CycleOffset;
        assert!((log_tr.eval_log_at_f64(20.0, 1.0, 0.05, 32.0) - 4.0).abs() < 1e-3);

        // 3. Curve-preserving insert on EaseInOut, Auto, and custom Bezier (< 1e-2 error everywhere).
        for interp in [
            CameraInterp::EaseInOut,
            CameraInterp::Auto,
            CameraInterp::Bezier { cp1: [0.2, 1.25], cp2: [0.75, 0.85] },
        ] {
            let orig = ScalarTrack::from_keys(vec![
                ScalarKey { frame: 0, value: 0.0, interp, breakdown: false },
                ScalarKey { frame: 12, value: 80.0, interp, breakdown: false },
                ScalarKey { frame: 24, value: 200.0, interp, breakdown: false },
            ]);
            for insert_frame in [5, 18] {
                let mut split = orig.clone();
                assert!(split.insert_key_preserving_curve(insert_frame, 0.0, 0.0, -500.0, 500.0, false, CameraInterp::Auto));
                assert!(!split.insert_key_preserving_curve(insert_frame, 0.0, 0.0, -500.0, 500.0, false, CameraInterp::Auto));
                for f in 0..=24 {
                    let a = orig.eval_at_f64(f as f64, 0.0, -500.0, 500.0);
                    let b = split.eval_at_f64(f as f64, 0.0, -500.0, 500.0);
                    assert!(
                        (a - b).abs() < 1e-2,
                        "curve-preserving insert at F{insert_frame} drifted at F{f} for {interp:?}: orig={a}, split={b}"
                    );
                }
            }
        }
    }

    #[test]
    fn eval_adjustment_at_interpolates_all_8_numeric_kinds_and_preserves_constraints() {
        use crate::adjust::{CurvePoint, HueRange, LevelsChannel, ToneSpace};

        let key = |frame: u32, value: f32| ScalarKey { frame, value, interp: CameraInterp::Linear, breakdown: false };

        // 1. Exposure
        let mut m = LayerMotion::default();
        m.set_key(AnimChannelId::AdjExposure, key(0, 0.0));
        m.set_key(AnimChannelId::AdjExposure, key(10, 4.0));
        m.set_key(AnimChannelId::AdjExposureOffset, key(0, -0.2));
        m.set_key(AnimChannelId::AdjExposureOffset, key(10, 0.2));
        m.set_key(AnimChannelId::AdjExposureGamma, key(0, 1.0));
        m.set_key(AnimChannelId::AdjExposureGamma, key(10, 3.0));
        assert!(m.has_adjustment_keys());
        assert!(!m.has_fx_keys());
        assert!(!m.has_transform_keys());
        let base_exp = Adjustment::Exposure { exposure: 0.0, offset: 0.0, gamma: 1.0 };
        let Adjustment::Exposure { exposure, offset, gamma } = *m.eval_adjustment_at(&base_exp, 5) else {
            panic!("expected Exposure");
        };
        assert!((exposure - 2.0).abs() < 1e-4);
        assert!(offset.abs() < 1e-4);
        assert!((gamma - 2.0).abs() < 1e-4);

        // 2. Hue/Saturation (Master + colorize constraints)
        let mut m_hs = LayerMotion::default();
        m_hs.set_key(AnimChannelId::AdjHue, key(0, -100.0));
        m_hs.set_key(AnimChannelId::AdjHue, key(10, 260.0));
        m_hs.set_key(AnimChannelId::AdjSaturation, key(0, -80.0));
        m_hs.set_key(AnimChannelId::AdjSaturation, key(10, 80.0));
        m_hs.set_key(AnimChannelId::AdjLightness, key(0, -20.0));
        m_hs.set_key(AnimChannelId::AdjLightness, key(10, 60.0));
        let base_hs = Adjustment::HueSaturation { hue: 0.0, saturation: 0.0, lightness: 0.0, colorize: false, ranges: HueRange::defaults() };
        let Adjustment::HueSaturation { hue, saturation, lightness, .. } = *m_hs.eval_adjustment_at(&base_hs, 10) else {
            panic!("expected HueSaturation");
        };
        assert!((hue - 180.0).abs() < 1e-4, "non-colorize hue clamps to 180, got {hue}");
        assert!((saturation - 80.0).abs() < 1e-4);
        assert!((lightness - 60.0).abs() < 1e-4);
        let base_col = Adjustment::HueSaturation { hue: 0.0, saturation: 25.0, lightness: 0.0, colorize: true, ranges: HueRange::defaults() };
        let Adjustment::HueSaturation { hue: ch, saturation: cs, .. } = *m_hs.eval_adjustment_at(&base_col, 0) else {
            panic!("expected HueSaturation");
        };
        assert!((ch - 0.0).abs() < 1e-4, "colorize hue clamps >= 0, got {ch}");
        assert!((cs - 0.0).abs() < 1e-4, "colorize saturation clamps >= 0, got {cs}");

        // 3. Brightness/Contrast (modern contrast clamp >= -50 vs legacy >= -100)
        let mut m_bc = LayerMotion::default();
        m_bc.set_key(AnimChannelId::AdjBrightness, key(0, -60.0));
        m_bc.set_key(AnimChannelId::AdjBrightness, key(10, 60.0));
        m_bc.set_key(AnimChannelId::AdjContrast, key(0, -90.0));
        m_bc.set_key(AnimChannelId::AdjContrast, key(10, 50.0));
        let modern = Adjustment::BrightnessContrast { brightness: 0.0, contrast: 0.0, legacy: false };
        let Adjustment::BrightnessContrast { brightness, contrast, .. } = *m_bc.eval_adjustment_at(&modern, 0) else {
            panic!("expected BrightnessContrast");
        };
        assert!((brightness - -60.0).abs() < 1e-4);
        assert!((contrast - -50.0).abs() < 1e-4, "modern contrast must clamp to >= -50, got {contrast}");
        let legacy = Adjustment::BrightnessContrast { brightness: 0.0, contrast: 0.0, legacy: true };
        let Adjustment::BrightnessContrast { contrast: leg_c, .. } = *m_bc.eval_adjustment_at(&legacy, 0) else {
            panic!("expected BrightnessContrast");
        };
        assert!((leg_c - -90.0).abs() < 1e-4, "legacy contrast allows -90, got {leg_c}");

        // 4. Color Balance (all 9 channels)
        let mut m_cb = LayerMotion::default();
        let cb_chs = [
            AnimChannelId::AdjCbShadowsR,
            AnimChannelId::AdjCbShadowsG,
            AnimChannelId::AdjCbShadowsB,
            AnimChannelId::AdjCbMidtonesR,
            AnimChannelId::AdjCbMidtonesG,
            AnimChannelId::AdjCbMidtonesB,
            AnimChannelId::AdjCbHighlightsR,
            AnimChannelId::AdjCbHighlightsG,
            AnimChannelId::AdjCbHighlightsB,
        ];
        for (idx, ch) in cb_chs.into_iter().enumerate() {
            m_cb.set_key(ch, key(0, 0.0));
            m_cb.set_key(ch, key(10, (idx as f32 + 1.0) * 10.0));
        }
        let base_cb = Adjustment::ColorBalance { shadows: [0.0; 3], midtones: [0.0; 3], highlights: [0.0; 3], preserve_luminosity: true };
        let Adjustment::ColorBalance { shadows, midtones, highlights, preserve_luminosity } = *m_cb.eval_adjustment_at(&base_cb, 5) else {
            panic!("expected ColorBalance");
        };
        assert!(preserve_luminosity);
        assert_eq!(shadows, [5.0, 10.0, 15.0]);
        assert_eq!(midtones, [20.0, 25.0, 30.0]);
        assert_eq!(highlights, [35.0, 40.0, 45.0]);

        // 5. Vibrance
        let mut m_vib = LayerMotion::default();
        m_vib.set_key(AnimChannelId::AdjVibrance, key(0, -20.0));
        m_vib.set_key(AnimChannelId::AdjVibrance, key(10, 80.0));
        m_vib.set_key(AnimChannelId::AdjVibranceSat, key(0, 0.0));
        m_vib.set_key(AnimChannelId::AdjVibranceSat, key(10, 40.0));
        let base_vib = Adjustment::Vibrance { vibrance: 0.0, saturation: 0.0 };
        let Adjustment::Vibrance { vibrance, saturation: vs } = *m_vib.eval_adjustment_at(&base_vib, 5) else {
            panic!("expected Vibrance");
        };
        assert!((vibrance - 30.0).abs() < 1e-4);
        assert!((vs - 20.0).abs() < 1e-4);

        // 6. Photo Filter (UI 0..100 -> struct 0..1)
        let mut m_pf = LayerMotion::default();
        m_pf.set_key(AnimChannelId::AdjPhotoFilterDensity, key(0, 10.0));
        m_pf.set_key(AnimChannelId::AdjPhotoFilterDensity, key(10, 90.0));
        let base_pf = Adjustment::PhotoFilter { color: [1.0, 0.5, 0.0], density: 0.25, preserve_luminosity: true };
        let Adjustment::PhotoFilter { density, .. } = *m_pf.eval_adjustment_at(&base_pf, 5) else {
            panic!("expected PhotoFilter");
        };
        assert!((density - 0.5).abs() < 1e-4, "expected 0.5 density, got {density}");

        // 7. Threshold (UI 1..255 -> struct round/255)
        let mut m_th = LayerMotion::default();
        m_th.set_key(AnimChannelId::AdjThresholdLevel, key(0, 50.0));
        m_th.set_key(AnimChannelId::AdjThresholdLevel, key(10, 150.0));
        let base_th = Adjustment::Threshold { level: 128.0 / 255.0 };
        let Adjustment::Threshold { level } = *m_th.eval_adjustment_at(&base_th, 5) else {
            panic!("expected Threshold");
        };
        assert!((level - 100.0 / 255.0).abs() < 1e-5);

        // 8. Posterize (rounded to u32 in 2..=255)
        let mut m_po = LayerMotion::default();
        m_po.set_key(AnimChannelId::AdjPosterizeLevels, key(0, 2.0));
        m_po.set_key(AnimChannelId::AdjPosterizeLevels, key(10, 12.0));
        let base_po = Adjustment::Posterize { levels: 4 };
        let Adjustment::Posterize { levels } = *m_po.eval_adjustment_at(&base_po, 5) else {
            panic!("expected Posterize");
        };
        assert_eq!(levels, 7);

        // Strip adjustment tracks leaves transform tracks untouched.
        m.set_key(AnimChannelId::PosX, key(0, 12.0));
        m.strip_adjustment_tracks();
        assert!(!m.has_adjustment_keys());
        assert!(m.has_transform_keys());

        // Complex adjustment kinds return empty channel slices.
        let complex = [
            Adjustment::Invert,
            Adjustment::Levels {
                master: LevelsChannel::default(),
                per_channel: [LevelsChannel::default(), LevelsChannel::default(), LevelsChannel::default()],
                space: ToneSpace::Rgb,
                black: LevelsChannel::default(),
            },
            Adjustment::Curves {
                master: vec![CurvePoint { input: 0.0, output: 0.0 }, CurvePoint { input: 1.0, output: 1.0 }],
                per_channel: [Vec::new(), Vec::new(), Vec::new()],
                space: ToneSpace::Rgb,
                black: Vec::new(),
                pencil: false,
            },
            Adjustment::GradientMap { stops: vec![(0.0, [0.0; 3]), (1.0, [1.0; 3])], reverse: false, dither: false, source: None },
            Adjustment::ColorLookup { name: String::new(), size: 0, lut: None, tetrahedral: true, dither: false, source: None },
            Adjustment::SelectiveColor { relative: true, adjustments: [[0.0; 4]; 9] },
            Adjustment::ChannelMixer { matrix: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], monochrome: false },
            Adjustment::BlackWhite { weights: [40.0, 60.0, 40.0, 60.0, 20.0, 80.0], tint: None },
            Adjustment::Unsupported { psd_key: "test".into(), raw: std::sync::Arc::from([]) },
        ];
        for adj in &complex {
            assert!(AnimChannelId::adjustment_channels_for(adj).is_empty(), "complex kind {adj:?} must have no scalar channels");
        }
    }

    #[test]
    fn spatial_bezier_curves_path_without_altering_timing_and_auto_orient_holds_on_stop() {
        let mut m = LayerMotion::default();
        // Segment 0..=10: EaseInOut from (0, 0) -> (100, 0) curved upward by spatial handles.
        // Segment 10..=20: Hold at (100, 0) -> must stay at (100, 0) and hold heading from end of 0..=10!
        // Segment 20..=30: Linear from (100, 0) -> (100, 100) (straight down -> +90 deg).
        m.set_key(AnimChannelId::PosX, ScalarKey { frame: 0, value: 0.0, interp: CameraInterp::EaseInOut, breakdown: false });
        m.set_key(AnimChannelId::PosY, ScalarKey { frame: 0, value: 0.0, interp: CameraInterp::EaseInOut, breakdown: false });
        m.set_key(AnimChannelId::PosX, ScalarKey { frame: 10, value: 100.0, interp: CameraInterp::Hold, breakdown: false });
        m.set_key(AnimChannelId::PosY, ScalarKey { frame: 10, value: 0.0, interp: CameraInterp::Hold, breakdown: false });
        m.set_key(AnimChannelId::PosX, ScalarKey { frame: 20, value: 100.0, interp: CameraInterp::Linear, breakdown: false });
        m.set_key(AnimChannelId::PosY, ScalarKey { frame: 20, value: 0.0, interp: CameraInterp::Linear, breakdown: false });
        m.set_key(AnimChannelId::PosX, ScalarKey { frame: 30, value: 100.0, interp: CameraInterp::Linear, breakdown: false });
        m.set_key(AnimChannelId::PosY, ScalarKey { frame: 30, value: 100.0, interp: CameraInterp::Linear, breakdown: false });

        // Curve segment 0..=10 upward (negative Y) with symmetric spatial handles.
        m.spatial_handles.insert(0, SpatialPathHandle { in_tan: [0.0, 0.0], out_tan: [0.0, -80.0], broken: false });
        m.spatial_handles.insert(10, SpatialPathHandle { in_tan: [0.0, -80.0], out_tan: [20.0, -40.0], broken: true });

        // Midpoint of 0..=10 at F5 (EaseInOut u = 0.5): x = 50, y = 0.375*(-80) + 0.375*(-80) = -60.
        let mid = m.eval_position_at_f64(5.0);
        assert!((mid[0] - 50.0).abs() < 1e-3, "mid x should be 50.0, got {}", mid[0]);
        assert!((mid[1] - (-60.0)).abs() < 1e-3, "mid y should curve to -60.0, got {}", mid[1]);

        // Decoupled timing: EaseInOut at quarter-frame 2.5 progresses slower than linear (u < 0.25 -> x < 25).
        let q1 = m.eval_position_at_f64(2.5);
        assert!(q1[0] > 0.0 && q1[0] < 20.0, "EaseInOut timing must remain decoupled from spatial curve: q1={q1:?}");
        assert!(q1[1] < -10.0, "spatial Bezier must still curve Y at F2.5: q1={q1:?}");

        // Hold segment 10..20 ignores spatial handles (u = 0.0) and stays pinned at (100, 0).
        let held = m.eval_position_at_f64(15.0);
        assert!((held[0] - 100.0).abs() < 1e-4 && held[1].abs() < 1e-4, "Hold segment must stay at (100,0), got {held:?}");

        // Auto-Orient + additive Rotation + offset_deg:
        m.auto_orient = true;
        m.auto_orient_offset_deg = 15.0;
        m.set_key(AnimChannelId::Rotation, ScalarKey { frame: 0, value: 10.0, interp: CameraInterp::Linear, breakdown: false });

        // At F9.9 (approaching F10 along handle (0, -80) -> moving straight down +90 deg), plus 15 offset + 10 base = ~115 deg.
        let end_heading = m.eval_auto_orient_deg_at_f64(9.9);
        assert!(end_heading > 75.0 && end_heading < 115.0, "heading approaching F10 along vertical in_tan should be ~105 deg, got {end_heading}");

        // At F15 (middle of Hold segment), heading must hold the last valid non-zero tangent (~end_heading), NOT snap to 0°!
        let hold_heading = m.eval_auto_orient_deg_at_f64(15.0);
        assert!(
            (hold_heading - end_heading).abs() < 10.0,
            "Auto-Orient must hold last valid heading on Hold segment: hold={hold_heading}, end={end_heading}"
        );
        let pose_hold = m.eval_transform_at(15, 0.0);
        assert!(
            (pose_hold.rotation - (10.0 + hold_heading)).abs() < 1e-3,
            "Auto-Orient must add cleanly on top of Rotation track: rot={}, expected={}",
            pose_hold.rotation,
            10.0 + hold_heading
        );

        // At F25 (moving straight down +Y from (100,0) to (100,100) -> +90 deg) + 15 offset + 10 base = 115 deg.
        let pose_down = m.eval_transform_at(25, 0.0);
        assert!((pose_down.rotation - 115.0).abs() < 1e-2, "expected 90+15+10=115 deg, got {}", pose_down.rotation);

        // Sanitize prunes zero handles and orphan handles without PosX/PosY keys.
        m.spatial_handles.insert(7, SpatialPathHandle { in_tan: [10.0, 0.0], out_tan: [-10.0, 0.0], broken: false });
        m.spatial_handles.insert(20, SpatialPathHandle::default());
        m.sanitize();
        assert!(!m.spatial_handles.contains_key(&7), "orphan handle at F7 must be pruned");
        assert!(!m.spatial_handles.contains_key(&20), "zero handle at F20 must be pruned");
        assert!(m.spatial_handles.contains_key(&0));
        assert!(m.spatial_handles.contains_key(&10));
    }

    #[test]
    fn spatial_bezier_and_auto_orient_follow_cycle_cycle_offset_and_oscillate_infinity() {
        let mut m = LayerMotion { auto_orient: true, ..Default::default() };
        m.set_key(AnimChannelId::PosX, ScalarKey { frame: 10, value: 0.0, interp: CameraInterp::Linear, breakdown: false });
        m.set_key(AnimChannelId::PosY, ScalarKey { frame: 10, value: 0.0, interp: CameraInterp::Linear, breakdown: false });
        m.set_key(AnimChannelId::PosX, ScalarKey { frame: 20, value: 100.0, interp: CameraInterp::Linear, breakdown: false });
        m.set_key(AnimChannelId::PosY, ScalarKey { frame: 20, value: 0.0, interp: CameraInterp::Linear, breakdown: false });
        m.spatial_handles.insert(10, SpatialPathHandle { in_tan: [0.0, 0.0], out_tan: [0.0, -80.0], broken: false });
        m.spatial_handles.insert(20, SpatialPathHandle { in_tan: [0.0, -80.0], out_tan: [0.0, 0.0], broken: false });

        let mid_ref = m.eval_position_at_f64(15.0);
        assert!((mid_ref[0] - 50.0).abs() < 1e-3 && (mid_ref[1] - (-60.0)).abs() < 1e-3);
        let q1_ref = m.eval_position_at_f64(12.5);
        let q1_heading = m.eval_auto_orient_deg_at_f64(12.5);

        // Constant keeps clamping outside [10, 20].
        assert_eq!(m.eval_position_at_f64(25.0), [100.0, 0.0]);
        assert_eq!(m.eval_position_at_f64(5.0), [0.0, 0.0]);

        // Cycle repeats the curved arc both pre (< 10) and post (> 20) and repeats Auto-Orient heading.
        for ch in [AnimChannelId::PosX, AnimChannelId::PosY] {
            let tr = m.track_mut(ch).expect("pos track");
            tr.pre_infinity = InfinityMode::Cycle;
            tr.post_infinity = InfinityMode::Cycle;
        }
        let cyc_post = m.eval_position_at_f64(25.0);
        let cyc_pre = m.eval_position_at_f64(5.0);
        assert!((cyc_post[0] - mid_ref[0]).abs() < 1e-3 && (cyc_post[1] - mid_ref[1]).abs() < 1e-3, "Cycle post: {cyc_post:?}");
        assert!((cyc_pre[0] - mid_ref[0]).abs() < 1e-3 && (cyc_pre[1] - mid_ref[1]).abs() < 1e-3, "Cycle pre: {cyc_pre:?}");
        assert!((m.eval_auto_orient_deg_at_f64(22.5) - q1_heading).abs() < 1e-2, "Cycle post Auto-Orient must match F12.5");
        assert!((m.eval_auto_orient_deg_at_f64(2.5) - q1_heading).abs() < 1e-2, "Cycle pre Auto-Orient must match F12.5");

        // CycleOffset repeats the curve shifted by +100 per forward cycle and -100 per backward cycle.
        for ch in [AnimChannelId::PosX, AnimChannelId::PosY] {
            let tr = m.track_mut(ch).expect("pos track");
            tr.pre_infinity = InfinityMode::CycleOffset;
            tr.post_infinity = InfinityMode::CycleOffset;
        }
        let off_post = m.eval_position_at_f64(25.0);
        let off_pre = m.eval_position_at_f64(5.0);
        assert!((off_post[0] - (mid_ref[0] + 100.0)).abs() < 1e-3 && (off_post[1] - mid_ref[1]).abs() < 1e-3, "CycleOffset post: {off_post:?}");
        assert!((off_pre[0] - (mid_ref[0] - 100.0)).abs() < 1e-3 && (off_pre[1] - mid_ref[1]).abs() < 1e-3, "CycleOffset pre: {off_pre:?}");
        assert!((m.eval_auto_orient_deg_at_f64(22.5) - q1_heading).abs() < 1e-2);

        // Oscillate mirrors the curve back along [20..30] and reverses Auto-Orient heading by 180 deg.
        for ch in [AnimChannelId::PosX, AnimChannelId::PosY] {
            let tr = m.track_mut(ch).expect("pos track");
            tr.pre_infinity = InfinityMode::Oscillate;
            tr.post_infinity = InfinityMode::Oscillate;
        }
        let osc_ret = m.eval_position_at_f64(27.5);
        assert!((osc_ret[0] - q1_ref[0]).abs() < 1e-3 && (osc_ret[1] - q1_ref[1]).abs() < 1e-3, "Oscillate F27.5 mirrors F12.5: {osc_ret:?} vs {q1_ref:?}");
        let osc_ret_heading = m.eval_auto_orient_deg_at_f64(27.5);
        let diff_deg = ((osc_ret_heading - q1_heading).abs() - 180.0).abs();
        assert!(diff_deg < 1.0, "Oscillate return pass must reverse heading by ~180 deg: fwd={q1_heading}, rev={osc_ret_heading}");
        // Forward pass of next oscillation (F32.5 -> remaps to F12.5, not reversed) matches original heading.
        assert!((m.eval_auto_orient_deg_at_f64(32.5) - q1_heading).abs() < 1e-2);
    }
}
