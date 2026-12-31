//! Unified scalar keyframe curve model for per-layer animated transforms (Position X/Y, Depth Z,
//! Scale X/Y, Rotation, Opacity, Pivot) and keyable [`LayerAnimFx`] scalar channels.
//!
//! Pure data and deterministic evaluation; rendering lives in the compositors and editing commands
//! live in `photocraft-engine`.

use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};

use photocraft_geom::Affine;
use serde::{Deserialize, Serialize};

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
        }
    }

    /// True when this channel belongs to layer transform animation.
    pub fn is_transform(self) -> bool {
        matches!(self, Self::PosX | Self::PosY | Self::DepthZ | Self::ScaleX | Self::ScaleY | Self::Rotation | Self::Opacity)
    }

    /// True when this channel drives a [`LayerAnimFx`] scalar parameter.
    pub fn is_fx(self) -> bool {
        !self.is_transform()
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
}

impl Default for LayerMotion {
    fn default() -> Self {
        Self { enabled: true, pivot: None, tracks: BTreeMap::new() }
    }
}

impl LayerMotion {
    /// True when neither a pivot nor any keyframes are stored.
    pub fn is_empty(&self) -> bool {
        self.pivot.is_none() && !self.has_any_keys()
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

    /// Drops non-finite pivots or clamps finite pivots to `-MAX_MOTION_OFFSET_PX..=MAX_MOTION_OFFSET_PX`,
    /// normalizes every track, drops empty tracks, and caps channels at [`MAX_MOTION_CHANNELS`].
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
        LayerTransformPose {
            pos_x: eval_opt(AnimChannelId::PosX, 0.0).unwrap_or(0.0),
            pos_y: eval_opt(AnimChannelId::PosY, 0.0).unwrap_or(0.0),
            depth_z: eval_opt(AnimChannelId::DepthZ, clamp_depth_z(base_z)),
            scale_x: eval_opt(AnimChannelId::ScaleX, 1.0).unwrap_or(1.0),
            scale_y: eval_opt(AnimChannelId::ScaleY, 1.0).unwrap_or(1.0),
            rotation: eval_opt(AnimChannelId::Rotation, 0.0).unwrap_or(0.0),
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

    /// Hashes the evaluated transform pose and evaluated keyed FX scalars at `frame` so held
    /// segments produce identical content stamps.
    pub fn hash_at(&self, frame: usize, base_z: f32, h: &mut impl Hasher) {
        self.enabled.hash(h);
        if !self.enabled {
            return;
        }
        self.eval_transform_at(frame, base_z).hash_into(h);
        let fx_count = self.tracks.iter().filter(|(ch, t)| ch.is_fx() && !t.is_empty()).count();
        fx_count.hash(h);
        for (&ch, track) in &self.tracks {
            if !ch.is_fx() || track.is_empty() {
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
        | AnimChannelId::Opacity => {}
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
        let mut motion = LayerMotion { enabled: true, pivot: Some([f32::NAN, 10.0]), tracks: BTreeMap::new() };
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
        let mut motion = LayerMotion { enabled: true, pivot: Some([100.0, 50.0]), tracks: BTreeMap::new() };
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
}
