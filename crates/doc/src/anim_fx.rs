//! Non-destructive procedural animation FX stored on a layer ([`crate::Layer::anim_fx`]): wave /
//! wind sway, swirl turbulence, a painted motion pin mask, light rays, water reflection and the
//! shared timing (range, fades, mathematically seamless loop). Pure data plus deterministic time
//! evaluation; rendering lives in the compositors.
//!
//! Every float is finite-sanitized and clamped by [`LayerAnimFx::sanitize`], so hostile files and
//! commands can never feed NaN, infinities or absurd sizes to a renderer.

use std::hash::{Hash, Hasher};

use photocraft_color::{ColorMode, PixelFormat};
use photocraft_raster::Surface;
use serde::{Deserialize, Serialize};

/// Largest wave amplitude / turbulence strength, in document pixels.
pub const MAX_ANIM_FX_AMPLITUDE_PX: f32 = 600.0;
/// Shortest wave length / turbulence scale, in document pixels.
pub const MIN_WAVELENGTH_PX: f32 = 8.0;
/// Longest wave length / turbulence scale, in document pixels.
pub const MAX_WAVELENGTH_PX: f32 = 6_000.0;
/// Highest oscillation frequency, in cycles per second.
pub const MAX_ANIM_FX_FREQ_HZ: f32 = 10.0;
/// Highest timing speed multiplier.
pub const MAX_ANIM_FX_SPEED: f32 = 10.0;
/// Largest absolute phase offset, in cycles.
pub const MAX_ANIM_FX_PHASE_OFFSET: f32 = 100.0;
/// Longest explicit loop, in frames.
pub const MAX_ANIM_FX_LOOP_FRAMES: u32 = 100_000;
/// Longest fade in / fade out, in frames.
pub const MAX_ANIM_FX_FADE_FRAMES: u32 = 10_000;
/// Latest start / end frame of the active range.
pub const MAX_ANIM_FX_RANGE_FRAME: u32 = 1_000_000;
/// Most radial samples the light-rays pass may take.
pub const MAX_LIGHT_RAYS_SAMPLES: u8 = 64;
/// Fewest radial samples the light-rays pass may take.
pub const MIN_LIGHT_RAYS_SAMPLES: u8 = 8;
/// Largest water ripple amplitude, in document pixels.
pub const MAX_WATER_AMP_PX: f32 = 300.0;
/// Largest motion mask feather radius, in document pixels.
pub const MAX_MASK_FEATHER_PX: f32 = 256.0;
/// Turbulence octave range.
pub const MIN_TURBULENCE_OCTAVES: u8 = 1;
pub const MAX_TURBULENCE_OCTAVES: u8 = 4;
/// Largest cel-shading shadow band width, in document pixels.
pub const MAX_CEL_SHADOW_WIDTH_PX: f32 = 350.0;
/// Largest anime rim-light band width, in document pixels.
pub const MAX_CEL_RIM_WIDTH_PX: f32 = 150.0;
/// Highest anime rim-light intensity multiplier.
pub const MAX_CEL_RIM_INTENSITY: f32 = 2.0;
/// Largest stepped line-boil displacement amplitude, in document pixels.
pub const MAX_LINE_BOIL_AMPLITUDE_PX: f32 = 64.0;
/// Shortest stepped line-boil noise feature scale, in document pixels.
pub const MIN_LINE_BOIL_SCALE_PX: f32 = 4.0;
/// Longest stepped line-boil noise feature scale, in document pixels.
pub const MAX_LINE_BOIL_SCALE_PX: f32 = 200.0;
/// Maximum frames held per line-boil step (`0` = Match Timeline Step).
pub const MAX_LINE_BOIL_HOLD_FRAMES: u32 = 500;
/// Maximum distinct drawings in a cyclic line-boil loop (`0` = Free non-repeating).
pub const MAX_LINE_BOIL_LOOP_STEPS: u8 = 64;
/// Maximum frames held per shared continuous Anim FX timing step (`0` = Match Timeline Step).
pub const MAX_ANIM_FX_STEP_FRAMES: u32 = 500;
/// Highest camera wind sync response multiplier on Wave / Wind Sway.
pub const MAX_CAMERA_WIND_RESPONSE: f32 = 3.0;
/// Largest absolute drift / scroll speed along either axis, in document pixels per second.
pub const MAX_DRIFT_SPEED_PX_S: f32 = 16_000.0;

/// `v` when finite, else `fallback`; then clamped to `lo..=hi`.
fn finite_clamp(v: f32, fallback: f32, lo: f32, hi: f32) -> f32 {
    let v = if v.is_finite() { v } else { fallback };
    v.clamp(lo, hi)
}

/// Canonical hash bits: `-0.0` and every NaN hash like `0.0`.
fn canon_bits(v: f32) -> u32 {
    if v.is_nan() || v == 0.0 { 0.0f32.to_bits() } else { v.to_bits() }
}

fn sanitize_rgb(rgb: &mut [f32; 3], fallback: [f32; 3]) {
    for (c, f) in rgb.iter_mut().zip(fallback) {
        *c = finite_clamp(*c, f, 0.0, 1.0);
    }
}

/// Which edge of the layer stays pinned while the wave sways the rest (grass roots, flag pole).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum MotionAnchorMode {
    #[default]
    None = 0,
    Bottom = 1,
    Top = 2,
    Left = 3,
    Right = 4,
    Center = 5,
}

/// Shared timing of every Anim FX on the layer.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct AnimFxTiming {
    /// Global speed multiplier, `0.0..=10.0` (`0` freezes the effect at `phase_offset`).
    pub speed: f32,
    /// Phase offset in cycles, `-100.0..=100.0`.
    pub phase_offset: f32,
    /// Quantize the motion so it repeats exactly every loop (frame 0 == frame `loop_frames`).
    pub seamless_loop: bool,
    /// Loop length in frames (`0` = the scene duration), at most [`MAX_ANIM_FX_LOOP_FRAMES`].
    pub loop_frames: u32,
    /// First active frame.
    pub start_frame: u32,
    /// Last active frame (inclusive); `None` = active to the end.
    pub end_frame: Option<u32>,
    /// Frames ramping the envelope up from `start_frame`.
    pub fade_in_frames: u32,
    /// Frames ramping the envelope down to `end_frame` (only with an `end_frame`).
    pub fade_out_frames: u32,
    /// Hold cadence for continuous Anim FX (`0` = Match Timeline Step, `1` = smooth 1s, `2..=500` = hold N frames).
    pub step_frames: u32,
}

impl Default for AnimFxTiming {
    fn default() -> Self {
        Self {
            speed: 1.0,
            phase_offset: 0.0,
            seamless_loop: true,
            loop_frames: 0,
            start_frame: 0,
            end_frame: None,
            fade_in_frames: 0,
            fade_out_frames: 0,
            step_frames: 1,
        }
    }
}

impl AnimFxTiming {
    pub fn sanitize(&mut self) {
        self.speed = finite_clamp(self.speed, 1.0, 0.0, MAX_ANIM_FX_SPEED);
        self.phase_offset = finite_clamp(self.phase_offset, 0.0, -MAX_ANIM_FX_PHASE_OFFSET, MAX_ANIM_FX_PHASE_OFFSET);
        self.loop_frames = self.loop_frames.min(MAX_ANIM_FX_LOOP_FRAMES);
        self.start_frame = self.start_frame.min(MAX_ANIM_FX_RANGE_FRAME);
        self.end_frame = self.end_frame.map(|e| e.clamp(self.start_frame, MAX_ANIM_FX_RANGE_FRAME));
        self.fade_in_frames = self.fade_in_frames.min(MAX_ANIM_FX_FADE_FRAMES);
        self.fade_out_frames = self.fade_out_frames.min(MAX_ANIM_FX_FADE_FRAMES);
        self.step_frames = self.step_frames.min(MAX_ANIM_FX_STEP_FRAMES);
    }

    pub fn hash_into(&self, h: &mut impl Hasher) {
        canon_bits(self.speed).hash(h);
        canon_bits(self.phase_offset).hash(h);
        self.seamless_loop.hash(h);
        self.loop_frames.hash(h);
        self.start_frame.hash(h);
        self.end_frame.hash(h);
        self.fade_in_frames.hash(h);
        self.fade_out_frames.hash(h);
        self.step_frames.hash(h);
    }

    /// Quantizes `frame` onto the shared continuous Anim FX step cadence (`0` = Match Timeline Step).
    pub fn quantized_frame(&self, frame: usize, timeline_step: u32) -> usize {
        let step = if self.step_frames == 0 {
            timeline_step.clamp(1, MAX_ANIM_FX_STEP_FRAMES) as usize
        } else {
            self.step_frames.clamp(1, MAX_ANIM_FX_STEP_FRAMES) as usize
        };
        if step <= 1 { frame } else { (frame / step) * step }
    }

    /// [`Self::quantized_frame`] clamped into `start_frame..=end_frame` (unless the range is
    /// inverted), so the stepped time, envelope and camera-wind sampling agree on one frame.
    pub fn effective_step_frame(&self, frame: usize, timeline_step: u32) -> usize {
        let q_raw = self.quantized_frame(frame, timeline_step);
        if self.end_frame.is_some_and(|e| e < self.start_frame) {
            return q_raw;
        }
        q_raw.clamp(self.start_frame as usize, self.end_frame.map_or(usize::MAX, |e| e as usize))
    }

    /// Activity envelope in `0.0..=1.0` at `frame`: `0` outside `start_frame..=end_frame`, ramped
    /// (smoothstep) over the fades.
    fn envelope(&self, frame: usize) -> f32 {
        let frame = u64::try_from(frame).unwrap_or(u64::MAX);
        let start = u64::from(self.start_frame);
        if frame < start {
            return 0.0;
        }
        let mut env = 1.0f32;
        if self.fade_in_frames > 0 {
            let t = (frame - start) as f32 / self.fade_in_frames as f32;
            env = env.min(smoothstep(t));
        }
        if let Some(end) = self.end_frame.map(u64::from) {
            if frame > end || end < start {
                return 0.0;
            }
            if self.fade_out_frames > 0 {
                let t = (end - frame) as f32 / self.fade_out_frames as f32;
                env = env.min(smoothstep(t));
            }
        }
        if env.is_finite() { env.clamp(0.0, 1.0) } else { 0.0 }
    }

    /// `(phase_in_cycles, envelope)` at `frame`, quantized to `step_frames` / `timeline_step`
    /// while keeping `start_frame..=end_frame` range boundaries exact.
    pub fn eval_time_and_envelope_stepped(&self, frame: usize, fps: f32, scene_duration: usize, timeline_step: u32) -> (f32, f32) {
        let safe_fps = if fps.is_finite() && fps > 0.0 { fps } else { 24.0 };
        let speed = finite_clamp(self.speed, 1.0, 0.0, MAX_ANIM_FX_SPEED);
        let phase_offset = finite_clamp(self.phase_offset, 0.0, -MAX_ANIM_FX_PHASE_OFFSET, MAX_ANIM_FX_PHASE_OFFSET);
        let f_u64 = u64::try_from(frame).unwrap_or(u64::MAX);
        let start_u64 = u64::from(self.start_frame);
        let end_u64 = self.end_frame.map(u64::from);
        let out_of_range = f_u64 < start_u64 || end_u64.is_some_and(|e| f_u64 > e || e < start_u64);
        let q = self.effective_step_frame(frame, timeline_step);
        let env = if out_of_range { 0.0 } else { self.envelope(q) };
        let phase = if self.seamless_loop {
            let cycle_len = if self.loop_frames > 0 { self.loop_frames.min(MAX_ANIM_FX_LOOP_FRAMES) as usize } else { scene_duration.max(1) };
            if speed <= 0.0 {
                phase_offset
            } else {
                let cycles = (speed * (cycle_len as f32 / safe_fps)).round().max(1.0);
                ((q % cycle_len) as f32 / cycle_len as f32) * cycles + phase_offset
            }
        } else {
            (q as f32 / safe_fps) * speed + phase_offset
        };
        (if phase.is_finite() { phase } else { phase_offset }, env)
    }

    /// `(phase_in_cycles, envelope)` at `frame`. With `seamless_loop` the number of cycles per
    /// loop is a whole number, so frame `0` and frame `cycle_len` evaluate identically; otherwise
    /// the phase is free-running real time × speed. Non-finite or non-positive `fps` falls back
    /// to 24.
    pub fn eval_time_and_envelope(&self, frame: usize, fps: f32, scene_duration: usize) -> (f32, f32) {
        self.eval_time_and_envelope_stepped(frame, fps, scene_duration, 1)
    }
}

fn smoothstep(t: f32) -> f32 {
    let t = if t.is_finite() { t.clamp(0.0, 1.0) } else { 1.0 };
    t * t * (3.0 - 2.0 * t)
}

/// Wave / wind sway displacement.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct AnimFxWave {
    pub enabled: bool,
    pub amplitude_px: f32,
    pub wavelength_px: f32,
    pub frequency_hz: f32,
    /// Direction of travel in degrees, wrapped to `0.0..360.0`.
    pub angle_deg: f32,
    /// One-sided lean (wind pushing one way), `-3.0..=3.0`.
    pub sway_bias: f32,
    pub anchor_mode: MotionAnchorMode,
    /// How gradually motion grows away from the anchor, `0.0..=1.0`.
    pub anchor_softness: f32,
    /// Modulate wave amplitude and directional sway bias from the active camera's particle wind and gusts.
    pub sync_camera_wind: bool,
    /// Scaling factor for synced camera wind response, `0.0..=3.0`.
    pub camera_wind_response: f32,
}

impl Default for AnimFxWave {
    fn default() -> Self {
        Self {
            enabled: false,
            amplitude_px: 10.0,
            wavelength_px: 160.0,
            frequency_hz: 0.6,
            angle_deg: 0.0,
            sway_bias: 0.0,
            anchor_mode: MotionAnchorMode::None,
            anchor_softness: 0.65,
            sync_camera_wind: false,
            camera_wind_response: 1.0,
        }
    }
}

impl AnimFxWave {
    pub fn sanitize(&mut self) {
        let d = Self::default();
        self.amplitude_px = finite_clamp(self.amplitude_px, d.amplitude_px, 0.0, MAX_ANIM_FX_AMPLITUDE_PX);
        self.wavelength_px = finite_clamp(self.wavelength_px, d.wavelength_px, MIN_WAVELENGTH_PX, MAX_WAVELENGTH_PX);
        self.frequency_hz = finite_clamp(self.frequency_hz, d.frequency_hz, 0.0, MAX_ANIM_FX_FREQ_HZ);
        self.angle_deg = if self.angle_deg.is_finite() { self.angle_deg.rem_euclid(360.0) } else { 0.0 };
        if !(0.0..360.0).contains(&self.angle_deg) {
            self.angle_deg = 0.0;
        }
        self.sway_bias = finite_clamp(self.sway_bias, 0.0, -3.0, 3.0);
        self.anchor_softness = finite_clamp(self.anchor_softness, d.anchor_softness, 0.0, 1.0);
        self.camera_wind_response = finite_clamp(self.camera_wind_response, d.camera_wind_response, 0.0, MAX_CAMERA_WIND_RESPONSE);
    }

    pub fn hash_into(&self, h: &mut impl Hasher) {
        self.enabled.hash(h);
        canon_bits(self.amplitude_px).hash(h);
        canon_bits(self.wavelength_px).hash(h);
        canon_bits(self.frequency_hz).hash(h);
        canon_bits(self.angle_deg).hash(h);
        canon_bits(self.sway_bias).hash(h);
        self.anchor_mode.hash(h);
        canon_bits(self.anchor_softness).hash(h);
        self.sync_camera_wind.hash(h);
        canon_bits(self.camera_wind_response).hash(h);
    }
}

/// Deterministic camera wind + analytical gust sample evaluated from the active camera's particles.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CameraWindSample {
    pub wind_px_s: f32,
    pub gust_vx: f32,
    pub total_wind_x: f32,
}

fn wind_splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn wind_unit_f32(seed: u64, particle_idx: u32, stream: u64) -> f32 {
    let h = wind_splitmix64(seed ^ stream.wrapping_mul(0x517c_c1b7_2722_0a95));
    let h = wind_splitmix64(h ^ u64::from(particle_idx).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    ((h >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
}

/// Evaluates the active enabled camera's particle wind and gust velocity at `(layer_z, frame, fps)`.
/// Matches the analytical gust envelope in `photocraft-compose::particles::eval_wind_gust`.
pub fn eval_camera_wind_at(doc: &crate::Document, layer_z: f32, frame: usize, fps: f32) -> Option<CameraWindSample> {
    doc.active_camera_at(frame).and_then(|c| eval_camera_wind_from_track(c, layer_z, frame, fps))
}

/// Returns `true` when any layer (including nested group children) has an enabled Anim FX wave
/// synced to camera wind.
pub fn doc_has_camera_wind_sync(doc: &crate::Document) -> bool {
    let mut stack: Vec<(&crate::Layer, usize)> = doc.layers.iter().map(|l| (l, 0usize)).collect();
    while let Some((l, depth)) = stack.pop() {
        if l.anim_fx.as_deref().is_some_and(|fx| fx.enabled && fx.wave.enabled && fx.wave.sync_camera_wind) {
            return true;
        }
        if depth < crate::MAX_GROUP_DEPTH
            && let crate::LayerContent::Group(g) = &l.content
        {
            stack.extend(g.children.iter().map(|c| (c, depth + 1)));
        }
    }
    false
}

/// Same as [`eval_camera_wind_at`] but for an explicit camera track (live drag previews, pinned
/// non-active cameras).
pub fn eval_camera_wind_from_track(cam: &crate::CameraTrack, layer_z: f32, frame: usize, fps: f32) -> Option<CameraWindSample> {
    if !cam.enabled {
        return None;
    }
    let mut chosen = None;
    for idx in 0..cam.particle_layer_count() {
        if let Some(p) = cam.eval_particle_layer_at(idx, frame).filter(|p| p.is_active()) {
            chosen = Some(p);
            break;
        }
    }
    let p = chosen.or_else(|| cam.eval_particle_layer_at(0, frame))?;
    let safe_fps = if fps.is_finite() && fps > 0.0 { f64::from(fps) } else { 24.0 };
    let safe_z = if layer_z.is_finite() { layer_z } else { 0.0 };
    let wind_px_s = if p.wind_px_s.is_finite() { p.wind_px_s } else { 0.0 };
    let gust_strength = if p.gust_strength.is_finite() { p.gust_strength.max(0.0) } else { 0.0 };
    let z_min = if p.z_min.is_finite() { p.z_min } else { 0.0 };
    let gust_vx = if gust_strength <= 1e-4 {
        0.0
    } else {
        let p0 = f64::from(wind_unit_f32(p.seed, 0, 99)) * std::f64::consts::TAU;
        let t = (frame as f64 / safe_fps) - f64::from((safe_z - z_min).clamp(-2000.0, 2000.0)) * 0.0004;
        let p1 = p0;
        let p2 = p0 * 1.7 + 1.1;
        let p3 = p0 * 0.6 + 2.4;
        let (w1, w2, w3) = (0.55_f64, 1.23_f64, 0.27_f64);
        let env_v = 0.55 + 0.25 * (w1 * t + p1).sin() + 0.18 * (w2 * t + p2).sin() + 0.12 * (w3 * t + p3).sin();
        let wind_sign = if wind_px_s < 0.0 { -1.0 } else { 1.0 };
        let amp_x = f64::from(gust_strength) * f64::from(wind_px_s.abs().max(220.0)) * wind_sign * 0.95;
        let g = (amp_x * env_v) as f32;
        if g.is_finite() { g } else { 0.0 }
    };
    let total_wind_x = wind_px_s + gust_vx;
    Some(CameraWindSample {
        wind_px_s,
        gust_vx,
        total_wind_x: if total_wind_x.is_finite() { total_wind_x } else { wind_px_s },
    })
}

/// Returns `(eff_amplitude_px, eff_sway_bias)` for `w` modulated by an optional [`CameraWindSample`].
pub fn effective_wave_wind_params(w: &AnimFxWave, wind: Option<CameraWindSample>) -> (f32, f32) {
    let d = AnimFxWave::default();
    let base_amp = finite_clamp(w.amplitude_px, d.amplitude_px, 0.0, MAX_ANIM_FX_AMPLITUDE_PX);
    let base_bias = finite_clamp(w.sway_bias, d.sway_bias, -3.0, 3.0);
    if !w.sync_camera_wind {
        return (base_amp, base_bias);
    }
    let Some(sample) = wind else {
        return (base_amp, base_bias);
    };
    let resp = finite_clamp(w.camera_wind_response, d.camera_wind_response, 0.0, MAX_CAMERA_WIND_RESPONSE);
    let total_x = if sample.total_wind_x.is_finite() { sample.total_wind_x } else { 0.0 };
    let norm = (total_x / 300.0).clamp(-4.0, 4.0);
    let angle = if w.angle_deg.is_finite() { w.angle_deg } else { 0.0 };
    let perp_x = -angle.to_radians().sin();
    let align = if perp_x.abs() > 1e-4 { perp_x.signum() } else { 1.0 };
    let eff_amp = (base_amp * (1.0 + norm.abs() * 0.65 * resp)).clamp(0.0, MAX_ANIM_FX_AMPLITUDE_PX);
    let eff_bias = (base_bias + norm * align * 0.45 * resp).clamp(-3.0, 3.0);
    (eff_amp, eff_bias)
}

/// Swirl / turbulence displacement (deterministic fractal noise keyed by `seed`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct AnimFxTurbulence {
    pub enabled: bool,
    pub strength_px: f32,
    pub scale_px: f32,
    pub speed_hz: f32,
    /// Noise octaves, `1..=4`.
    pub octaves: u8,
    /// Rotational (curl) share of the displacement, `-1.0..=1.0`.
    pub swirl_amount: f32,
    pub seed: u32,
}

impl Default for AnimFxTurbulence {
    fn default() -> Self {
        Self { enabled: false, strength_px: 8.0, scale_px: 140.0, speed_hz: 0.4, octaves: 2, swirl_amount: 0.35, seed: 1 }
    }
}

impl AnimFxTurbulence {
    pub fn sanitize(&mut self) {
        let d = Self::default();
        self.strength_px = finite_clamp(self.strength_px, d.strength_px, 0.0, MAX_ANIM_FX_AMPLITUDE_PX);
        self.scale_px = finite_clamp(self.scale_px, d.scale_px, MIN_WAVELENGTH_PX, MAX_WAVELENGTH_PX);
        self.speed_hz = finite_clamp(self.speed_hz, d.speed_hz, 0.0, MAX_ANIM_FX_FREQ_HZ);
        self.octaves = self.octaves.clamp(MIN_TURBULENCE_OCTAVES, MAX_TURBULENCE_OCTAVES);
        self.swirl_amount = finite_clamp(self.swirl_amount, d.swirl_amount, -1.0, 1.0);
    }

    pub fn hash_into(&self, h: &mut impl Hasher) {
        self.enabled.hash(h);
        canon_bits(self.strength_px).hash(h);
        canon_bits(self.scale_px).hash(h);
        canon_bits(self.speed_hz).hash(h);
        self.octaves.hash(h);
        canon_bits(self.swirl_amount).hash(h);
        self.seed.hash(h);
    }
}

/// Volumetric light rays radiating from a source point (normalized document coordinates).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct AnimFxLightRays {
    pub enabled: bool,
    /// Source X in document widths, `-1.0..=2.0`.
    pub source_x: f32,
    /// Source Y in document heights, `-1.0..=2.0`.
    pub source_y: f32,
    pub intensity: f32,
    /// Ray length as a share of the document diagonal, `0.05..=2.0`.
    pub length: f32,
    /// Luminance below which pixels emit no rays, `0.0..=1.0`.
    pub threshold: f32,
    /// Radial samples, `8..=64`.
    pub samples: u8,
    pub shimmer_amount: f32,
    pub shimmer_speed: f32,
    pub color_rgb: [f32; 3],
    /// Screen/add the rays over the layer (`false` = normal blend).
    pub blend_additive: bool,
    /// Optional layer whose resolved alpha occludes bright-pixel ray emission.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub occluder_layer: Option<crate::LayerId>,
    /// Occlusion strength in `0.0..=1.0` (`1.0` fully blocks emission behind opaque occluder alpha).
    pub occluder_strength: f32,
    /// Invert occluder alpha so transparent cutouts emit rays (window/canopy shafts).
    pub occluder_invert: bool,
}

impl Default for AnimFxLightRays {
    fn default() -> Self {
        Self {
            enabled: false,
            source_x: 0.5,
            source_y: 0.0,
            intensity: 0.65,
            length: 0.65,
            threshold: 0.35,
            samples: 24,
            shimmer_amount: 0.25,
            shimmer_speed: 0.5,
            color_rgb: [1.0, 0.94, 0.78],
            blend_additive: true,
            occluder_layer: None,
            occluder_strength: 1.0,
            occluder_invert: false,
        }
    }
}

impl AnimFxLightRays {
    pub fn sanitize(&mut self) {
        let d = Self::default();
        self.source_x = finite_clamp(self.source_x, d.source_x, -1.0, 2.0);
        self.source_y = finite_clamp(self.source_y, d.source_y, -1.0, 2.0);
        self.intensity = finite_clamp(self.intensity, d.intensity, 0.0, 3.0);
        self.length = finite_clamp(self.length, d.length, 0.05, 2.0);
        self.threshold = finite_clamp(self.threshold, d.threshold, 0.0, 1.0);
        self.samples = self.samples.clamp(MIN_LIGHT_RAYS_SAMPLES, MAX_LIGHT_RAYS_SAMPLES);
        self.shimmer_amount = finite_clamp(self.shimmer_amount, d.shimmer_amount, 0.0, 1.0);
        self.shimmer_speed = finite_clamp(self.shimmer_speed, d.shimmer_speed, 0.0, MAX_ANIM_FX_FREQ_HZ);
        sanitize_rgb(&mut self.color_rgb, d.color_rgb);
        self.occluder_strength = finite_clamp(self.occluder_strength, d.occluder_strength, 0.0, 1.0);
    }

    pub fn hash_into(&self, h: &mut impl Hasher) {
        self.enabled.hash(h);
        canon_bits(self.source_x).hash(h);
        canon_bits(self.source_y).hash(h);
        canon_bits(self.intensity).hash(h);
        canon_bits(self.length).hash(h);
        canon_bits(self.threshold).hash(h);
        self.samples.hash(h);
        canon_bits(self.shimmer_amount).hash(h);
        canon_bits(self.shimmer_speed).hash(h);
        for c in self.color_rgb {
            canon_bits(c).hash(h);
        }
        self.blend_additive.hash(h);
        self.occluder_layer.hash(h);
        canon_bits(self.occluder_strength).hash(h);
        self.occluder_invert.hash(h);
    }
}

/// Animated water reflection below a horizon line.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct AnimFxWater {
    pub enabled: bool,
    /// Horizon in document heights, `0.0..=1.0`.
    pub horizon_y: f32,
    pub wave_amplitude_px: f32,
    /// Ripple count across the reflection, `1.0..=80.0`.
    pub wave_frequency: f32,
    /// How much ripples grow towards the viewer, `0.0..=4.0`.
    pub perspective_scale: f32,
    pub speed_hz: f32,
    pub shimmer_strength: f32,
    pub tint_rgb: [f32; 3],
    pub tint_opacity: f32,
    pub reflection_opacity: f32,
    /// Share of the reflection over which it fades out, `0.0..=1.0`.
    pub fade_depth: f32,
}

impl Default for AnimFxWater {
    fn default() -> Self {
        Self {
            enabled: false,
            horizon_y: 0.62,
            wave_amplitude_px: 12.0,
            wave_frequency: 16.0,
            perspective_scale: 1.5,
            speed_hz: 0.8,
            shimmer_strength: 0.25,
            tint_rgb: [0.18, 0.36, 0.48],
            tint_opacity: 0.28,
            reflection_opacity: 0.85,
            fade_depth: 0.25,
        }
    }
}

impl AnimFxWater {
    pub fn sanitize(&mut self) {
        let d = Self::default();
        self.horizon_y = finite_clamp(self.horizon_y, d.horizon_y, 0.0, 1.0);
        self.wave_amplitude_px = finite_clamp(self.wave_amplitude_px, d.wave_amplitude_px, 0.0, MAX_WATER_AMP_PX);
        self.wave_frequency = finite_clamp(self.wave_frequency, d.wave_frequency, 1.0, 80.0);
        self.perspective_scale = finite_clamp(self.perspective_scale, d.perspective_scale, 0.0, 4.0);
        self.speed_hz = finite_clamp(self.speed_hz, d.speed_hz, 0.0, MAX_ANIM_FX_FREQ_HZ);
        self.shimmer_strength = finite_clamp(self.shimmer_strength, d.shimmer_strength, 0.0, 1.0);
        sanitize_rgb(&mut self.tint_rgb, d.tint_rgb);
        self.tint_opacity = finite_clamp(self.tint_opacity, d.tint_opacity, 0.0, 1.0);
        self.reflection_opacity = finite_clamp(self.reflection_opacity, d.reflection_opacity, 0.0, 1.0);
        self.fade_depth = finite_clamp(self.fade_depth, d.fade_depth, 0.0, 1.0);
    }

    pub fn hash_into(&self, h: &mut impl Hasher) {
        self.enabled.hash(h);
        canon_bits(self.horizon_y).hash(h);
        canon_bits(self.wave_amplitude_px).hash(h);
        canon_bits(self.wave_frequency).hash(h);
        canon_bits(self.perspective_scale).hash(h);
        canon_bits(self.speed_hz).hash(h);
        canon_bits(self.shimmer_strength).hash(h);
        for c in self.tint_rgb {
            canon_bits(c).hash(h);
        }
        canon_bits(self.tint_opacity).hash(h);
        canon_bits(self.reflection_opacity).hash(h);
        canon_bits(self.fade_depth).hash(h);
    }
}

/// Non-destructive directional Auto Cel-Shading and Anime Rim-Light derived from layer alpha occlusion.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct AnimFxCelShading {
    pub enabled: bool,
    /// Light source angle in degrees, wrapped to `0.0..360.0` (`225.0` = top-left light source).
    pub light_angle_deg: f32,
    pub shadow_width_px: f32,
    pub shadow_softness: f32,
    pub shadow_color_rgb: [f32; 3],
    pub shadow_opacity: f32,
    pub shadow_multiply: bool,
    pub rim_enabled: bool,
    pub rim_width_px: f32,
    pub rim_softness: f32,
    pub rim_intensity: f32,
    pub rim_color_rgb: [f32; 3],
    pub rim_additive: bool,
    pub preserve_lineart: f32,
}

impl Default for AnimFxCelShading {
    fn default() -> Self {
        Self {
            enabled: false,
            light_angle_deg: 225.0,
            shadow_width_px: 16.0,
            shadow_softness: 0.08,
            shadow_color_rgb: [0.32, 0.28, 0.52],
            shadow_opacity: 0.45,
            shadow_multiply: true,
            rim_enabled: true,
            rim_width_px: 5.0,
            rim_softness: 0.10,
            rim_intensity: 0.75,
            rim_color_rgb: [1.0, 0.96, 0.82],
            rim_additive: true,
            preserve_lineart: 0.85,
        }
    }
}

impl AnimFxCelShading {
    pub fn sanitize(&mut self) {
        let d = Self::default();
        self.light_angle_deg = if self.light_angle_deg.is_finite() {
            let wrapped = self.light_angle_deg.rem_euclid(360.0);
            if (0.0..360.0).contains(&wrapped) { wrapped } else { 0.0 }
        } else {
            d.light_angle_deg
        };
        self.shadow_width_px = finite_clamp(self.shadow_width_px, d.shadow_width_px, 0.0, MAX_CEL_SHADOW_WIDTH_PX);
        self.shadow_softness = finite_clamp(self.shadow_softness, d.shadow_softness, 0.0, 1.0);
        sanitize_rgb(&mut self.shadow_color_rgb, d.shadow_color_rgb);
        self.shadow_opacity = finite_clamp(self.shadow_opacity, d.shadow_opacity, 0.0, 1.0);
        self.rim_width_px = finite_clamp(self.rim_width_px, d.rim_width_px, 0.0, MAX_CEL_RIM_WIDTH_PX);
        self.rim_softness = finite_clamp(self.rim_softness, d.rim_softness, 0.0, 1.0);
        self.rim_intensity = finite_clamp(self.rim_intensity, d.rim_intensity, 0.0, MAX_CEL_RIM_INTENSITY);
        sanitize_rgb(&mut self.rim_color_rgb, d.rim_color_rgb);
        self.preserve_lineart = finite_clamp(self.preserve_lineart, d.preserve_lineart, 0.0, 1.0);
    }

    pub fn hash_into(&self, h: &mut impl Hasher) {
        self.enabled.hash(h);
        canon_bits(self.light_angle_deg).hash(h);
        canon_bits(self.shadow_width_px).hash(h);
        canon_bits(self.shadow_softness).hash(h);
        for c in self.shadow_color_rgb {
            canon_bits(c).hash(h);
        }
        canon_bits(self.shadow_opacity).hash(h);
        self.shadow_multiply.hash(h);
        self.rim_enabled.hash(h);
        canon_bits(self.rim_width_px).hash(h);
        canon_bits(self.rim_softness).hash(h);
        canon_bits(self.rim_intensity).hash(h);
        for c in self.rim_color_rgb {
            canon_bits(c).hash(h);
        }
        self.rim_additive.hash(h);
        canon_bits(self.preserve_lineart).hash(h);
    }
}

/// Discrete stepped Line Boil displacement (hand-drawn ink wobble on 2s/3s/4s or Match-Step).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct AnimFxLineBoil {
    pub enabled: bool,
    pub amplitude_px: f32,
    pub scale_px: f32,
    /// Frames held per boil step (`0` = Match Timeline Step; `1..=500` = hold N frames).
    pub hold_frames: u32,
    /// Distinct drawings in the boil cycle (`0` = Free non-repeating; `1..=64` = cycle of K drawings).
    pub loop_steps: u8,
    pub seed: u32,
}

impl Default for AnimFxLineBoil {
    fn default() -> Self {
        Self { enabled: false, amplitude_px: 2.0, scale_px: 24.0, hold_frames: 2, loop_steps: 3, seed: 1 }
    }
}

impl AnimFxLineBoil {
    pub fn sanitize(&mut self) {
        let d = Self::default();
        self.amplitude_px = finite_clamp(self.amplitude_px, d.amplitude_px, 0.0, MAX_LINE_BOIL_AMPLITUDE_PX);
        self.scale_px = finite_clamp(self.scale_px, d.scale_px, MIN_LINE_BOIL_SCALE_PX, MAX_LINE_BOIL_SCALE_PX);
        self.hold_frames = self.hold_frames.min(MAX_LINE_BOIL_HOLD_FRAMES);
        self.loop_steps = self.loop_steps.min(MAX_LINE_BOIL_LOOP_STEPS);
    }

    pub fn hash_into(&self, h: &mut impl Hasher) {
        self.enabled.hash(h);
        canon_bits(self.amplitude_px).hash(h);
        canon_bits(self.scale_px).hash(h);
        self.hold_frames.hash(h);
        self.loop_steps.hash(h);
        self.seed.hash(h);
    }

    /// Deterministic per-step noise seed, completely independent of [`AnimFxTiming::speed`] and Wave.
    pub fn eval_step_seed(&self, frame: usize, timeline_step: u32) -> u32 {
        let hold = if self.hold_frames == 0 {
            timeline_step.clamp(1, MAX_LINE_BOIL_HOLD_FRAMES) as usize
        } else {
            self.hold_frames.clamp(1, MAX_LINE_BOIL_HOLD_FRAMES) as usize
        };
        let raw_step = frame / hold;
        let step_idx = if self.loop_steps > 0 {
            raw_step % usize::from(self.loop_steps.clamp(1, MAX_LINE_BOIL_LOOP_STEPS))
        } else {
            raw_step
        };
        let mut x = self.seed.wrapping_add((step_idx as u32).wrapping_mul(0x9e37_79b9));
        x ^= x >> 16;
        x = x.wrapping_mul(0x85eb_ca6b);
        x ^= x >> 13;
        x = x.wrapping_mul(0xc2b2_ae35);
        x ^ (x >> 16)
    }
}

/// Seamless UV-wrapping drift / scroll (looping clouds, skies, roads, speedlines).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct AnimFxDrift {
    pub enabled: bool,
    pub speed_x_px_s: f32,
    pub speed_y_px_s: f32,
    pub wrap_x: bool,
    pub wrap_y: bool,
}

impl Default for AnimFxDrift {
    fn default() -> Self {
        Self { enabled: false, speed_x_px_s: 60.0, speed_y_px_s: 0.0, wrap_x: true, wrap_y: false }
    }
}

impl AnimFxDrift {
    pub fn sanitize(&mut self) {
        let d = Self::default();
        self.speed_x_px_s = finite_clamp(self.speed_x_px_s, d.speed_x_px_s, -MAX_DRIFT_SPEED_PX_S, MAX_DRIFT_SPEED_PX_S);
        self.speed_y_px_s = finite_clamp(self.speed_y_px_s, d.speed_y_px_s, -MAX_DRIFT_SPEED_PX_S, MAX_DRIFT_SPEED_PX_S);
    }

    pub fn hash_into(&self, h: &mut impl Hasher) {
        self.enabled.hash(h);
        canon_bits(self.speed_x_px_s).hash(h);
        canon_bits(self.speed_y_px_s).hash(h);
        self.wrap_x.hash(h);
        self.wrap_y.hash(h);
    }
}

/// Painted motion pin mask: white (`1.0`) moves fully, black (`0.0`) stays pinned. Not serde:
/// `.pcraft` routes the surface through the tile store (`photocraft-format`'s `AnimFxMaskM`).
#[derive(Clone, Debug, PartialEq)]
pub struct AnimFxMask {
    /// Single-channel grayscale, no alpha (`GRAY8` by default).
    pub surface: Surface,
    pub enabled: bool,
    pub invert: bool,
    /// `0.0..=256.0` document pixels.
    pub feather_px: f32,
    /// Optional layer whose resolved alpha combines multiplicatively with the painted mask.
    pub matte_layer: Option<crate::LayerId>,
    /// When `true` (default), opaque matte alpha pins motion (`1 - a`); when `false`, motion happens inside matte alpha (`a`).
    pub matte_pins_motion: bool,
}

impl Default for AnimFxMask {
    fn default() -> Self {
        Self::full_motion()
    }
}

impl AnimFxMask {
    /// Everything moves (default white).
    pub fn full_motion() -> Self {
        Self {
            surface: Surface::with_default(PixelFormat::GRAY8, &[1.0]),
            enabled: true,
            invert: false,
            feather_px: 0.0,
            matte_layer: None,
            matte_pins_motion: true,
        }
    }

    /// Everything is pinned (default black).
    pub fn pinned_all() -> Self {
        Self {
            surface: Surface::with_default(PixelFormat::GRAY8, &[0.0]),
            enabled: true,
            invert: false,
            feather_px: 0.0,
            matte_layer: None,
            matte_pins_motion: true,
        }
    }

    /// Clamps the feather and forces the surface to single-channel grayscale without alpha
    /// (a hostile file could store any format).
    pub fn sanitize(&mut self) {
        self.feather_px = finite_clamp(self.feather_px, 0.0, 0.0, MAX_MASK_FEATHER_PX);
        let f = self.surface.format();
        if f.mode != ColorMode::Grayscale || f.alpha {
            self.surface = self.surface.convert(PixelFormat { mode: ColorMode::Grayscale, sample: f.sample, alpha: false });
        }
    }

    fn scalars_equal(&self, other: &Self) -> bool {
        self.enabled == other.enabled
            && self.invert == other.invert
            && self.feather_px.to_bits() == other.feather_px.to_bits()
            && self.matte_layer == other.matte_layer
            && self.matte_pins_motion == other.matte_pins_motion
    }
}

/// Every procedural animation effect of one layer. Boxed in [`crate::Layer::anim_fx`] so
/// ordinary layers pay one pointer.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerAnimFx {
    /// Master switch (per-frame overridable through `FrameOverride::fx_enabled`).
    pub enabled: bool,
    pub timing: AnimFxTiming,
    pub wave: AnimFxWave,
    pub turbulence: AnimFxTurbulence,
    pub light_rays: AnimFxLightRays,
    pub water: AnimFxWater,
    pub cel_shading: AnimFxCelShading,
    pub line_boil: AnimFxLineBoil,
    pub drift: AnimFxDrift,
    /// Optional painted pin mask limiting where Wave / Turbulence / Line Boil move pixels.
    pub motion_mask: Option<AnimFxMask>,
}

impl Default for LayerAnimFx {
    fn default() -> Self {
        Self {
            enabled: true,
            timing: AnimFxTiming::default(),
            wave: AnimFxWave::default(),
            turbulence: AnimFxTurbulence::default(),
            light_rays: AnimFxLightRays::default(),
            water: AnimFxWater::default(),
            cel_shading: AnimFxCelShading::default(),
            line_boil: AnimFxLineBoil::default(),
            drift: AnimFxDrift::default(),
            motion_mask: None,
        }
    }
}

impl LayerAnimFx {
    /// Whether any effect is switched on (ignoring the master switch).
    pub fn has_any_effect(&self) -> bool {
        self.wave.enabled
            || self.turbulence.enabled
            || self.light_rays.enabled
            || self.water.enabled
            || self.cel_shading.enabled
            || self.line_boil.enabled
            || self.drift.enabled
    }

    /// Whether the layer renders differently from its plain pixels.
    pub fn is_active(&self) -> bool {
        self.enabled && self.has_any_effect()
    }

    /// Whether any enabled effect depends on continuous timing phase (`timing.speed` / `phase`).
    pub fn uses_continuous_phase(&self) -> bool {
        self.wave.enabled
            || self.turbulence.enabled
            || self.drift.enabled
            || self.water.enabled
            || self.light_rays.enabled
    }

    /// Replaces non-finite floats with defaults and clamps every field to its valid range.
    pub fn sanitize(&mut self) {
        self.timing.sanitize();
        self.wave.sanitize();
        self.turbulence.sanitize();
        self.light_rays.sanitize();
        self.water.sanitize();
        self.cel_shading.sanitize();
        self.line_boil.sanitize();
        self.drift.sanitize();
        if let Some(m) = &mut self.motion_mask {
            m.sanitize();
        }
    }

    /// Hashes every scalar / config field (canonical float bits) and the motion mask's flags.
    /// Mask pixels are not hashed here: callers hash the surface's tile pointers.
    pub fn hash_scalars_into(&self, h: &mut impl Hasher) {
        self.enabled.hash(h);
        self.timing.hash_into(h);
        self.wave.hash_into(h);
        self.turbulence.hash_into(h);
        self.light_rays.hash_into(h);
        self.water.hash_into(h);
        self.cel_shading.hash_into(h);
        self.line_boil.hash_into(h);
        self.drift.hash_into(h);
        if let Some(m) = &self.motion_mask {
            true.hash(h);
            m.enabled.hash(h);
            m.invert.hash(h);
            canon_bits(m.feather_px).hash(h);
            m.matte_layer.hash(h);
            m.matte_pins_motion.hash(h);
        } else {
            false.hash(h);
        }
    }

    /// Equality of everything but the motion mask's pixels (its presence and flags included).
    pub fn scalars_equal(&self, other: &Self) -> bool {
        self.enabled == other.enabled
            && self.timing == other.timing
            && self.wave == other.wave
            && self.turbulence == other.turbulence
            && self.light_rays == other.light_rays
            && self.water == other.water
            && self.cel_shading == other.cel_shading
            && self.line_boil == other.line_boil
            && self.drift == other.drift
            && match (&self.motion_mask, &other.motion_mask) {
                (None, None) => true,
                (Some(a), Some(b)) => a.scalars_equal(b),
                _ => false,
            }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all_finite(fx: &LayerAnimFx) -> bool {
        let t = &fx.timing;
        let w = &fx.wave;
        let tu = &fx.turbulence;
        let l = &fx.light_rays;
        let wa = &fx.water;
        let cs = &fx.cel_shading;
        let lb = &fx.line_boil;
        let dr = &fx.drift;
        [
            t.speed,
            t.phase_offset,
            w.amplitude_px,
            w.wavelength_px,
            w.frequency_hz,
            w.angle_deg,
            w.sway_bias,
            w.anchor_softness,
            tu.strength_px,
            tu.scale_px,
            tu.speed_hz,
            tu.swirl_amount,
            l.source_x,
            l.source_y,
            l.intensity,
            l.length,
            l.threshold,
            l.shimmer_amount,
            l.shimmer_speed,
            wa.horizon_y,
            wa.wave_amplitude_px,
            wa.wave_frequency,
            wa.perspective_scale,
            wa.speed_hz,
            wa.shimmer_strength,
            wa.tint_opacity,
            wa.reflection_opacity,
            wa.fade_depth,
            cs.light_angle_deg,
            cs.shadow_width_px,
            cs.shadow_softness,
            cs.shadow_opacity,
            cs.rim_width_px,
            cs.rim_softness,
            cs.rim_intensity,
            cs.preserve_lineart,
            lb.amplitude_px,
            lb.scale_px,
            dr.speed_x_px_s,
            dr.speed_y_px_s,
        ]
        .iter()
        .chain(l.color_rgb.iter())
        .chain(wa.tint_rgb.iter())
        .chain(cs.shadow_color_rgb.iter())
        .chain(cs.rim_color_rgb.iter())
        .all(|v| v.is_finite())
    }

    #[test]
    fn anim_fx_sanitize_clamps_hostile_and_non_finite_values() {
        let timing = AnimFxTiming {
            speed: f32::NAN,
            phase_offset: f32::INFINITY,
            seamless_loop: true,
            loop_frames: u32::MAX,
            start_frame: u32::MAX,
            end_frame: Some(3),
            fade_in_frames: u32::MAX,
            fade_out_frames: u32::MAX,
            step_frames: 999,
        };
        let wave = AnimFxWave {
            enabled: true,
            amplitude_px: 1e9,
            wavelength_px: -5.0,
            frequency_hz: f32::NEG_INFINITY,
            angle_deg: -90.0,
            sway_bias: 7.0,
            anchor_mode: MotionAnchorMode::Bottom,
            anchor_softness: f32::NAN,
            sync_camera_wind: true,
            camera_wind_response: 99.0,
        };
        let turbulence = AnimFxTurbulence { enabled: true, strength_px: -1.0, scale_px: f32::NAN, speed_hz: 99.0, octaves: 0, swirl_amount: -9.0, seed: 7 };
        let light_rays = AnimFxLightRays {
            enabled: true,
            source_x: f32::INFINITY,
            source_y: -50.0,
            intensity: 50.0,
            length: 0.0,
            threshold: f32::NAN,
            samples: 255,
            shimmer_amount: 2.0,
            shimmer_speed: -1.0,
            color_rgb: [f32::NAN, 5.0, -1.0],
            blend_additive: false,
            occluder_layer: Some(crate::LayerId(7)),
            occluder_strength: 5.0,
            occluder_invert: true,
        };
        let water = AnimFxWater {
            enabled: true,
            horizon_y: 3.0,
            wave_amplitude_px: 1e6,
            wave_frequency: 0.0,
            perspective_scale: f32::NAN,
            speed_hz: f32::INFINITY,
            shimmer_strength: -3.0,
            tint_rgb: [f32::INFINITY, 0.5, f32::NAN],
            tint_opacity: 9.0,
            reflection_opacity: f32::NAN,
            fade_depth: -1.0,
        };
        let cel_shading = AnimFxCelShading {
            enabled: true,
            light_angle_deg: -45.0,
            shadow_width_px: 1e6,
            shadow_softness: f32::NAN,
            shadow_color_rgb: [f32::NAN, 4.0, -2.0],
            shadow_opacity: 5.0,
            shadow_multiply: false,
            rim_enabled: true,
            rim_width_px: -10.0,
            rim_softness: f32::INFINITY,
            rim_intensity: 99.0,
            rim_color_rgb: [f32::NEG_INFINITY, 0.5, 2.0],
            rim_additive: false,
            preserve_lineart: f32::NAN,
        };
        let line_boil = AnimFxLineBoil {
            enabled: true,
            amplitude_px: 1e6,
            scale_px: f32::NAN,
            hold_frames: 999,
            loop_steps: 255,
            seed: 9,
        };
        let drift = AnimFxDrift {
            enabled: true,
            speed_x_px_s: f32::INFINITY,
            speed_y_px_s: -1e9,
            wrap_x: true,
            wrap_y: true,
        };
        let mut mask = AnimFxMask::pinned_all();
        mask.feather_px = f32::INFINITY;
        mask.surface = Surface::new(PixelFormat::RGBA8);
        let mut fx = LayerAnimFx { enabled: true, timing, wave, turbulence, light_rays, water, cel_shading, line_boil, drift, motion_mask: Some(mask) };

        fx.sanitize();
        assert!(all_finite(&fx));

        assert_eq!(
            fx.timing,
            AnimFxTiming {
                speed: 1.0,
                phase_offset: 0.0,
                seamless_loop: true,
                loop_frames: MAX_ANIM_FX_LOOP_FRAMES,
                start_frame: MAX_ANIM_FX_RANGE_FRAME,
                end_frame: Some(MAX_ANIM_FX_RANGE_FRAME),
                fade_in_frames: MAX_ANIM_FX_FADE_FRAMES,
                fade_out_frames: MAX_ANIM_FX_FADE_FRAMES,
                step_frames: MAX_ANIM_FX_STEP_FRAMES,
            }
        );
        assert_eq!(
            fx.wave,
            AnimFxWave {
                enabled: true,
                amplitude_px: MAX_ANIM_FX_AMPLITUDE_PX,
                wavelength_px: MIN_WAVELENGTH_PX,
                frequency_hz: 0.6,
                angle_deg: 270.0,
                sway_bias: 3.0,
                anchor_mode: MotionAnchorMode::Bottom,
                anchor_softness: 0.65,
                sync_camera_wind: true,
                camera_wind_response: MAX_CAMERA_WIND_RESPONSE,
            }
        );
        assert_eq!(
            fx.turbulence,
            AnimFxTurbulence {
                enabled: true,
                strength_px: 0.0,
                scale_px: 140.0,
                speed_hz: MAX_ANIM_FX_FREQ_HZ,
                octaves: MIN_TURBULENCE_OCTAVES,
                swirl_amount: -1.0,
                seed: 7,
            }
        );
        assert_eq!(
            fx.light_rays,
            AnimFxLightRays {
                enabled: true,
                source_x: 0.5,
                source_y: -1.0,
                intensity: 3.0,
                length: 0.05,
                threshold: 0.35,
                samples: MAX_LIGHT_RAYS_SAMPLES,
                shimmer_amount: 1.0,
                shimmer_speed: 0.0,
                color_rgb: [1.0, 1.0, 0.0],
                blend_additive: false,
                occluder_layer: Some(crate::LayerId(7)),
                occluder_strength: 1.0,
                occluder_invert: true,
            }
        );
        assert_eq!(
            fx.water,
            AnimFxWater {
                enabled: true,
                horizon_y: 1.0,
                wave_amplitude_px: MAX_WATER_AMP_PX,
                wave_frequency: 1.0,
                perspective_scale: 1.5,
                speed_hz: 0.8,
                shimmer_strength: 0.0,
                tint_rgb: [0.18, 0.5, 0.48],
                tint_opacity: 1.0,
                reflection_opacity: 0.85,
                fade_depth: 0.0,
            }
        );
        assert_eq!(
            fx.cel_shading,
            AnimFxCelShading {
                enabled: true,
                light_angle_deg: 315.0,
                shadow_width_px: MAX_CEL_SHADOW_WIDTH_PX,
                shadow_softness: 0.08,
                shadow_color_rgb: [0.32, 1.0, 0.0],
                shadow_opacity: 1.0,
                shadow_multiply: false,
                rim_enabled: true,
                rim_width_px: 0.0,
                rim_softness: 0.10,
                rim_intensity: MAX_CEL_RIM_INTENSITY,
                rim_color_rgb: [1.0, 0.5, 1.0],
                rim_additive: false,
                preserve_lineart: 0.85,
            }
        );
        let mut nan_angle = AnimFxCelShading { light_angle_deg: f32::NAN, ..Default::default() };
        nan_angle.sanitize();
        assert_eq!(nan_angle.light_angle_deg, 225.0);

        assert_eq!(
            fx.line_boil,
            AnimFxLineBoil {
                enabled: true,
                amplitude_px: MAX_LINE_BOIL_AMPLITUDE_PX,
                scale_px: 24.0,
                hold_frames: MAX_LINE_BOIL_HOLD_FRAMES,
                loop_steps: MAX_LINE_BOIL_LOOP_STEPS,
                seed: 9,
            }
        );
        assert_eq!(
            fx.drift,
            AnimFxDrift {
                enabled: true,
                speed_x_px_s: 60.0,
                speed_y_px_s: -MAX_DRIFT_SPEED_PX_S,
                wrap_x: true,
                wrap_y: true,
            }
        );

        let m = fx.motion_mask.as_ref().expect("mask kept");
        assert_eq!(m.feather_px, 0.0);
        let f = m.surface.format();
        assert_eq!((f.mode, f.alpha), (ColorMode::Grayscale, false));

        // Sanitizing twice is a no-op, and the hash is stable across it.
        let once = fx.clone();
        fx.sanitize();
        assert_eq!(once, fx);
        assert!(once.scalars_equal(&fx));
    }

    #[test]
    fn anim_fx_seamless_loop_and_range_envelope() {
        let fps = 24.0;
        let timing = AnimFxTiming { speed: 1.3, phase_offset: 0.25, seamless_loop: true, loop_frames: 48, ..Default::default() };
        let (p0, e0) = timing.eval_time_and_envelope(0, fps, 120);
        let (p_loop, e_loop) = timing.eval_time_and_envelope(48, fps, 120);
        assert_eq!(p0.rem_euclid(1.0), p_loop.rem_euclid(1.0), "frame 0 and frame loop_frames match");
        assert_eq!(p0, p_loop);
        assert_eq!((e0, e_loop), (1.0, 1.0));
        // Whole cycles per loop: the phase just before the wrap is one step short of an integer.
        let (p_last, _) = timing.eval_time_and_envelope(47, fps, 120);
        assert!(p_last > p0 && p_last.is_finite());

        // Auto loop length follows the scene duration.
        let auto = AnimFxTiming { loop_frames: 0, ..timing };
        assert_eq!(auto.eval_time_and_envelope(0, fps, 30).0, auto.eval_time_and_envelope(30, fps, 30).0);
        // Hostile fps / zero duration stay finite.
        let (ph, en) = auto.eval_time_and_envelope(usize::MAX, f32::NAN, 0);
        assert!(ph.is_finite() && en.is_finite());

        // Frozen speed returns the offset.
        let frozen = AnimFxTiming { speed: 0.0, ..timing };
        assert_eq!(frozen.eval_time_and_envelope(17, fps, 120).0, 0.25);

        // Free-running time without the loop.
        let free = AnimFxTiming { seamless_loop: false, speed: 2.0, phase_offset: 0.0, ..Default::default() };
        assert!((free.eval_time_and_envelope(24, fps, 120).0 - 2.0).abs() < 1e-6);

        // Range + fades.
        let ranged = AnimFxTiming { start_frame: 10, end_frame: Some(40), fade_in_frames: 5, fade_out_frames: 5, ..Default::default() };
        assert_eq!(ranged.eval_time_and_envelope(9, fps, 120).1, 0.0);
        assert_eq!(ranged.eval_time_and_envelope(41, fps, 120).1, 0.0);
        assert_eq!(ranged.eval_time_and_envelope(25, fps, 120).1, 1.0);
        let mut prev = -1.0f32;
        for f in 10..=15 {
            let e = ranged.eval_time_and_envelope(f, fps, 120).1;
            assert!((0.0..=1.0).contains(&e));
            assert!(e >= prev, "fade in ramps up");
            prev = e;
        }
        assert_eq!(prev, 1.0);
        let mut prev = 2.0f32;
        for f in 35..=40 {
            let e = ranged.eval_time_and_envelope(f, fps, 120).1;
            assert!((0.0..=1.0).contains(&e));
            assert!(e <= prev, "fade out ramps down");
            prev = e;
        }
        assert_eq!(prev, 0.0);
    }

    #[test]
    fn line_boil_step_seed_holds_loops_and_matches_timeline_step() {
        let lb = AnimFxLineBoil { enabled: true, amplitude_px: 3.0, scale_px: 20.0, hold_frames: 2, loop_steps: 3, seed: 1 };
        let s0 = lb.eval_step_seed(0, 1);
        let s1 = lb.eval_step_seed(1, 1);
        let s2 = lb.eval_step_seed(2, 1);
        let s3 = lb.eval_step_seed(3, 1);
        let s4 = lb.eval_step_seed(4, 1);
        let s5 = lb.eval_step_seed(5, 1);
        let s6 = lb.eval_step_seed(6, 1);
        assert_eq!(s0, s1);
        assert_ne!(s1, s2);
        assert_eq!(s2, s3);
        assert_ne!(s3, s4);
        assert_eq!(s4, s5);
        assert_ne!(s0, s4);
        assert_eq!(s6, s0, "3-step cycle wraps back to step 0 at frame 6");

        // hold_frames == 0 follows timeline_step (step = 3 -> f0 == f1 == f2 != f3).
        let match_step = AnimFxLineBoil { hold_frames: 0, loop_steps: 0, ..lb };
        assert_eq!(match_step.eval_step_seed(0, 3), match_step.eval_step_seed(1, 3));
        assert_eq!(match_step.eval_step_seed(1, 3), match_step.eval_step_seed(2, 3));
        assert_ne!(match_step.eval_step_seed(2, 3), match_step.eval_step_seed(3, 3));
        // Zero timeline_step clamps cleanly to 1 without panicking.
        assert_ne!(match_step.eval_step_seed(0, 0), match_step.eval_step_seed(1, 0));

        // Hostile AnimFxLineBoil / AnimFxDrift sanitize cleanly.
        let mut bad_boil = AnimFxLineBoil {
            enabled: true,
            amplitude_px: -5.0,
            scale_px: 0.5,
            hold_frames: 999,
            loop_steps: 200,
            seed: 42,
        };
        bad_boil.sanitize();
        assert_eq!(bad_boil.amplitude_px, 0.0);
        assert_eq!(bad_boil.scale_px, MIN_LINE_BOIL_SCALE_PX);
        assert_eq!(bad_boil.hold_frames, MAX_LINE_BOIL_HOLD_FRAMES);
        assert_eq!(bad_boil.loop_steps, MAX_LINE_BOIL_LOOP_STEPS);

        // High step/hold values up to 500 are preserved while 501 clamps to 500.
        for valid in [300u32, 500] {
            let mut t = AnimFxTiming { step_frames: valid, ..Default::default() };
            t.sanitize();
            assert_eq!(t.step_frames, valid);
            assert_eq!(t.quantized_frame(valid as usize - 1, 1), 0);
            assert_eq!(t.quantized_frame(valid as usize, 1), valid as usize);

            let mut b = AnimFxLineBoil { enabled: true, hold_frames: valid, loop_steps: 0, ..Default::default() };
            b.sanitize();
            assert_eq!(b.hold_frames, valid);
            assert_eq!(b.eval_step_seed(0, 1), b.eval_step_seed(valid as usize - 1, 1));
            assert_ne!(b.eval_step_seed(0, 1), b.eval_step_seed(valid as usize, 1));
        }
        let mut over_t = AnimFxTiming { step_frames: 501, ..Default::default() };
        over_t.sanitize();
        assert_eq!(over_t.step_frames, 500);
        let mut over_b = AnimFxLineBoil { hold_frames: 501, ..Default::default() };
        over_b.sanitize();
        assert_eq!(over_b.hold_frames, 500);

        let mut bad_drift = AnimFxDrift {
            enabled: true,
            speed_x_px_s: 99_999.0,
            speed_y_px_s: f32::NAN,
            wrap_x: false,
            wrap_y: true,
        };
        bad_drift.sanitize();
        assert_eq!(bad_drift.speed_x_px_s, MAX_DRIFT_SPEED_PX_S);
        assert_eq!(bad_drift.speed_y_px_s, 0.0);
    }

    #[test]
    fn timing_step_frames_quantizes_phase_preserves_range_and_seamless_loop() {
        let fps = 24.0;
        let stepped = AnimFxTiming {
            speed: 1.0,
            phase_offset: 0.0,
            seamless_loop: true,
            loop_frames: 24,
            start_frame: 2,
            end_frame: Some(26),
            fade_in_frames: 0,
            fade_out_frames: 0,
            step_frames: 2,
        };
        let (p0, e0) = stepped.eval_time_and_envelope_stepped(0, fps, 48, 1);
        let (p1, e1) = stepped.eval_time_and_envelope_stepped(1, fps, 48, 1);
        assert_eq!((e0, e1), (0.0, 0.0), "exact start_frame cutoff");
        assert_eq!(p0, p1, "step_frames=2 holds phase on frames 0 and 1");

        let (p2, e2) = stepped.eval_time_and_envelope_stepped(2, fps, 48, 1);
        let (p3, e3) = stepped.eval_time_and_envelope_stepped(3, fps, 48, 1);
        let (p4, e4) = stepped.eval_time_and_envelope_stepped(4, fps, 48, 1);
        assert_eq!((p2, e2), (p3, e3), "frames 2 and 3 share stepped phase/envelope");
        assert_eq!(e2, 1.0);
        assert_eq!(e4, 1.0);
        assert_ne!(p2, p4, "phase steps at frame 4");

        let (_, e_after) = stepped.eval_time_and_envelope_stepped(27, fps, 48, 1);
        assert_eq!(e_after, 0.0, "exact end_frame cutoff");

        let loop_t = AnimFxTiming { seamless_loop: true, loop_frames: 24, step_frames: 2, ..Default::default() };
        assert_eq!(
            loop_t.eval_time_and_envelope_stepped(0, fps, 48, 1),
            loop_t.eval_time_and_envelope_stepped(24, fps, 48, 1),
            "seamless_loop remains bit-exact at frame 0 vs loop_frames"
        );

        let match_tl = AnimFxTiming { step_frames: 0, loop_frames: 24, ..Default::default() };
        assert_eq!(
            match_tl.eval_time_and_envelope_stepped(0, fps, 48, 3).0,
            match_tl.eval_time_and_envelope_stepped(2, fps, 48, 3).0
        );
        assert_ne!(
            match_tl.eval_time_and_envelope_stepped(2, fps, 48, 3).0,
            match_tl.eval_time_and_envelope_stepped(3, fps, 48, 3).0
        );
    }

    #[test]
    fn camera_wind_sync_evaluates_gusts_and_modulates_wave_directionally() {
        use photocraft_color::{ColorMode, SampleType};
        use photocraft_geom::Size;

        let mut doc = crate::Document::new("wind-sync", Size::new(64, 64), ColorMode::Rgb, SampleType::U8);
        let wave_off = AnimFxWave { enabled: true, amplitude_px: 12.0, sway_bias: 0.1, sync_camera_wind: false, ..Default::default() };
        let wave_on = AnimFxWave {
            enabled: true,
            amplitude_px: 12.0,
            sway_bias: 0.1,
            angle_deg: 90.0,
            sync_camera_wind: true,
            camera_wind_response: 1.5,
            ..Default::default()
        };
        assert_eq!(eval_camera_wind_at(&doc, 0.0, 0, 24.0), None);
        assert_eq!(effective_wave_wind_params(&wave_on, None), (12.0, 0.1), "neutral when no active camera");

        let cam = crate::CameraTrack {
            enabled: true,
            particles: crate::CameraParticles {
                enabled: true,
                wind_px_s: 300.0,
                gust_strength: 0.8,
                seed: 42,
                ..Default::default()
            },
            ..Default::default()
        };
        doc.cameras = Some(crate::CameraRig::from_single(cam));

        let pos_w = eval_camera_wind_at(&doc, 0.0, 5, 24.0).expect("positive wind sample");
        assert!(pos_w.gust_vx > 0.0 && pos_w.total_wind_x > pos_w.wind_px_s);
        assert_eq!(pos_w, eval_camera_wind_at(&doc, 0.0, 5, 24.0).expect("deterministic wind"));

        let (amp_off, bias_off) = effective_wave_wind_params(&wave_off, Some(pos_w));
        assert_eq!((amp_off, bias_off), (12.0, 0.1), "disabled sync stays neutral");

        let (amp_pos, bias_pos) = effective_wave_wind_params(&wave_on, Some(pos_w));
        assert!(amp_pos > 12.0, "positive wind boosts amplitude, got {amp_pos}");
        assert!(bias_pos < 0.1, "angle_deg=90 has perp_x=-1 so positive wind shifts bias negative, got {bias_pos}");

        doc.cameras.as_mut().expect("rig").tracks[0].particles.wind_px_s = -300.0;
        let neg_w = eval_camera_wind_at(&doc, 0.0, 5, 24.0).expect("negative wind sample");
        assert!(neg_w.gust_vx < 0.0 && neg_w.total_wind_x < neg_w.wind_px_s);
        let (amp_neg, bias_neg) = effective_wave_wind_params(&wave_on, Some(neg_w));
        assert!(amp_neg > 12.0, "negative wind boosts amplitude, got {amp_neg}");
        assert!(bias_neg > 0.1, "negative wind flips sway bias sign, got {bias_neg}");
    }

    #[test]
    fn effective_step_frame_clamps_non_multiple_start_frame_and_wind_from_track_matches_doc() {
        use photocraft_color::{ColorMode, PixelFormat, SampleType};
        use photocraft_geom::Size;

        let timing = AnimFxTiming { start_frame: 1, step_frames: 2, ..Default::default() };
        assert_eq!(timing.quantized_frame(1, 1), 0);
        assert_eq!(timing.effective_step_frame(1, 1), 1);
        assert_eq!(timing.effective_step_frame(3, 1), 2);
        let (phase_eff, _) = timing.eval_time_and_envelope_stepped(1, 24.0, 48, 1);
        assert_eq!(phase_eff, (timing.effective_step_frame(1, 1) as f32 / 24.0) * timing.speed + timing.phase_offset);
        let inverted = AnimFxTiming { start_frame: 10, end_frame: Some(4), step_frames: 4, ..Default::default() };
        assert_eq!(inverted.effective_step_frame(9, 1), inverted.quantized_frame(9, 1));

        let mut cam = crate::CameraTrack {
            enabled: false,
            particles: crate::CameraParticles { enabled: true, wind_px_s: 200.0, gust_strength: 0.5, seed: 7, ..Default::default() },
            ..Default::default()
        };
        assert_eq!(eval_camera_wind_from_track(&cam, 0.0, 5, 24.0), None);
        cam.enabled = true;
        let mut doc = crate::Document::new("wind-track", Size::new(8, 8), ColorMode::Rgb, SampleType::U8);
        doc.cameras = Some(crate::CameraRig::from_single(cam.clone()));
        let from_track = eval_camera_wind_from_track(&cam, 0.0, 5, 24.0);
        assert!(from_track.is_some());
        assert_eq!(from_track, eval_camera_wind_at(&doc, 0.0, 5, 24.0));

        assert!(!doc_has_camera_wind_sync(&doc));
        let mut inner = crate::Layer::raster("inner", PixelFormat::RGBA8);
        inner.anim_fx = Some(Box::new(LayerAnimFx {
            wave: AnimFxWave { enabled: true, sync_camera_wind: true, ..Default::default() },
            ..Default::default()
        }));
        doc.layers.push(crate::Layer::group("g", vec![inner]));
        assert!(doc_has_camera_wind_sync(&doc));
    }
}
