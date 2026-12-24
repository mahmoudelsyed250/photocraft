//! Procedural Anim FX engine commands: configure layer FX parameters, apply curated presets,
//! paint or edit the sparse motion pin mask, toggle per-frame `fx_enabled` overrides, and query
//! effective Anim FX state.

use photocraft_doc::anim_fx::{
    AnimFxCelShading, AnimFxDrift, AnimFxLightRays, AnimFxLineBoil, AnimFxMask, AnimFxTiming, AnimFxTurbulence, AnimFxWater, AnimFxWave, LayerAnimFx,
    MAX_ANIM_FX_AMPLITUDE_PX, MAX_ANIM_FX_FADE_FRAMES, MAX_ANIM_FX_FREQ_HZ, MAX_ANIM_FX_LOOP_FRAMES, MAX_ANIM_FX_PHASE_OFFSET,
    MAX_ANIM_FX_RANGE_FRAME, MAX_ANIM_FX_SPEED, MAX_ANIM_FX_STEP_FRAMES, MAX_CAMERA_WIND_RESPONSE, MAX_CEL_RIM_INTENSITY, MAX_CEL_RIM_WIDTH_PX,
    MAX_CEL_SHADOW_WIDTH_PX, MAX_DRIFT_SPEED_PX_S, MAX_LIGHT_RAYS_SAMPLES, MAX_LINE_BOIL_AMPLITUDE_PX, MAX_LINE_BOIL_HOLD_FRAMES,
    MAX_LINE_BOIL_LOOP_STEPS, MAX_LINE_BOIL_SCALE_PX, MAX_MASK_FEATHER_PX, MAX_TURBULENCE_OCTAVES, MAX_WATER_AMP_PX, MAX_WAVELENGTH_PX,
    MIN_LIGHT_RAYS_SAMPLES, MIN_LINE_BOIL_SCALE_PX, MIN_TURBULENCE_OCTAVES, MIN_WAVELENGTH_PX, MotionAnchorMode,
};
use photocraft_doc::{Document, FrameOverride, Layer, LayerContent, LayerId, MAX_GROUP_DEPTH, PixelFormat, Rect, Surface};
use serde_json::{Map, Value, json};

use crate::animation_cmds::{LayerFrameTargets, resolve_multi_targets};
use crate::commands::{CommandSpec, layer_param};
use crate::timeline_cmds::MAX_DURATION;
use crate::video_cmds::{store, sync};
use crate::{EngineError, Result, Session};

const MAX_MASK_POINTS: usize = 4_096;
const MAX_MASK_COORD: f32 = 1_000_000.0;
const MAX_MASK_DABS: usize = 8_192;
const MASK_BAND_ROWS: i32 = 64;

fn bad(cmd: &str, msg: impl Into<String>) -> EngineError {
    EngineError::BadParams { cmd: cmd.into(), msg: msg.into() }
}

fn has_doc(s: &Session) -> std::result::Result<(), String> {
    if s.active().is_some() { Ok(()) } else { Err("no document".into()) }
}

fn has_layer_target(s: &Session) -> std::result::Result<(), String> {
    has_doc(s)?;
    if s.active().is_some_and(|st| st.active_layer.is_some()) { Ok(()) } else { Err("no active layer".into()) }
}

fn has_video_target(s: &Session) -> std::result::Result<(), String> {
    has_doc(s)?;
    if s.active().is_some_and(|st| st.doc.has_video_layers()) { Ok(()) } else { Err("no animation layer in document".into()) }
}

/// Checks ONLY `locks.all || locks.pixels` so default Background layers (which lock position only)
/// remain editable for non-destructive Anim FX.
fn ensure_fx_layer_unlocked(doc: &Document, id: LayerId) -> Result<()> {
    let layer = doc.layer(id).ok_or(EngineError::NoLayer(id))?;
    let locks = doc.effective_locks(id);
    if locks.all || locks.pixels {
        return Err(EngineError::Other(format!("Could not complete your request because the layer \"{}\" is locked", layer.name)));
    }
    Ok(())
}

// ---------- strict JSON readers ----------

fn object_param<'a>(cmd: &str, p: &'a Value) -> Result<&'a Map<String, Value>> {
    p.as_object().ok_or_else(|| bad(cmd, "expected a JSON object"))
}

fn opt_root_object<'a>(cmd: &str, p: &'a Value) -> Result<Option<&'a Map<String, Value>>> {
    match p {
        Value::Object(m) => Ok(Some(m)),
        Value::Null => Ok(None),
        _ => Err(bad(cmd, "expected a JSON object")),
    }
}

fn opt_obj<'a>(cmd: &str, obj: &'a Map<String, Value>, key: &str) -> Result<Option<&'a Map<String, Value>>> {
    match obj.get(key) {
        None => Ok(None),
        Some(Value::Object(m)) => Ok(Some(m)),
        Some(v) => Err(bad(cmd, format!("`{key}` must be a JSON object, got {v}"))),
    }
}

fn opt_bool(cmd: &str, obj: &Map<String, Value>, key: &str) -> Result<Option<bool>> {
    match obj.get(key) {
        None => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(v) => Err(bad(cmd, format!("`{key}` must be a boolean, got {v}"))),
    }
}

fn opt_f32(cmd: &str, obj: &Map<String, Value>, key: &str, lo: f32, hi: f32) -> Result<Option<f32>> {
    let Some(v) = obj.get(key) else { return Ok(None) };
    let Some(x) = v.as_f64() else {
        return Err(bad(cmd, format!("`{key}` must be a finite number in {lo}..={hi}, got {v}")));
    };
    let n = x as f32;
    if x.is_finite() && n.is_finite() && (lo..=hi).contains(&n) && !(lo == 0.0 && x < 0.0) {
        Ok(Some(n))
    } else {
        Err(bad(cmd, format!("`{key}` must be a finite number in {lo}..={hi}, got {v}")))
    }
}

fn opt_u8(cmd: &str, obj: &Map<String, Value>, key: &str, lo: u8, hi: u8) -> Result<Option<u8>> {
    let Some(v) = obj.get(key) else { return Ok(None) };
    let n = v
        .as_u64()
        .and_then(|u| u8::try_from(u).ok())
        .filter(|n| (lo..=hi).contains(n))
        .ok_or_else(|| bad(cmd, format!("`{key}` must be an integer in {lo}..={hi}, got {v}")))?;
    Ok(Some(n))
}

fn opt_u32(cmd: &str, obj: &Map<String, Value>, key: &str, lo: u32, hi: u32) -> Result<Option<u32>> {
    let Some(v) = obj.get(key) else { return Ok(None) };
    let n = v
        .as_u64()
        .and_then(|u| u32::try_from(u).ok())
        .filter(|n| (lo..=hi).contains(n))
        .ok_or_else(|| bad(cmd, format!("`{key}` must be an integer in {lo}..={hi}, got {v}")))?;
    Ok(Some(n))
}

fn opt_rgb(cmd: &str, obj: &Map<String, Value>, key: &str) -> Result<Option<[f32; 3]>> {
    let Some(v) = obj.get(key) else { return Ok(None) };
    let arr = v.as_array().filter(|a| a.len() == 3).ok_or_else(|| bad(cmd, format!("`{key}` must be [r, g, b] in 0..=1, got {v}")))?;
    let mut out = [0.0f32; 3];
    for (slot, item) in out.iter_mut().zip(arr) {
        let Some(x) = item.as_f64() else {
            return Err(bad(cmd, format!("`{key}` channels must be finite numbers in 0..=1, got {v}")));
        };
        let c = x as f32;
        if !(x.is_finite() && c.is_finite() && (0.0..=1.0).contains(&c)) {
            return Err(bad(cmd, format!("`{key}` channels must be finite numbers in 0..=1, got {v}")));
        }
        *slot = c;
    }
    Ok(Some(out))
}

fn opt_frame_param(cmd: &str, obj: Option<&Map<String, Value>>) -> Result<Option<usize>> {
    let Some(v) = obj.and_then(|m| m.get("frame")).filter(|v| !v.is_null()) else { return Ok(None) };
    v.as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .filter(|n| *n <= MAX_DURATION)
        .map(Some)
        .ok_or_else(|| bad(cmd, format!("`frame` must be an integer in 0..={MAX_DURATION}, got {v}")))
}

fn opt_layer_id(cmd: &str, obj: &Map<String, Value>, key: &str) -> Result<Option<Option<LayerId>>> {
    match obj.get(key) {
        None => Ok(None),
        Some(Value::Null) => Ok(Some(None)),
        Some(v) => {
            let n = v
                .as_u64()
                .ok_or_else(|| bad(cmd, format!("`{key}` must be null or a non-negative integer LayerId, got {v}")))?;
            Ok(Some(Some(LayerId(n))))
        }
    }
}

fn validate_ref_layer(cmd: &str, doc: &Document, self_id: LayerId, ref_id: LayerId) -> Result<()> {
    if ref_id == self_id {
        return Err(bad(cmd, "layer cannot reference itself"));
    }
    if doc.layer(ref_id).is_none() {
        return Err(EngineError::NoLayer(ref_id));
    }
    Ok(())
}

fn parse_anchor_mode(cmd: &str, s: &str) -> Result<MotionAnchorMode> {
    match s {
        "none" => Ok(MotionAnchorMode::None),
        "bottom" => Ok(MotionAnchorMode::Bottom),
        "top" => Ok(MotionAnchorMode::Top),
        "left" => Ok(MotionAnchorMode::Left),
        "right" => Ok(MotionAnchorMode::Right),
        "center" => Ok(MotionAnchorMode::Center),
        _ => Err(bad(cmd, format!("unknown `anchorMode` {s:?} (none|bottom|top|left|right|center)"))),
    }
}

// ---------- patch structs for animation.fx.set ----------

#[derive(Default)]
struct TimingPatch {
    speed: Option<f32>,
    phase_offset: Option<f32>,
    seamless_loop: Option<bool>,
    loop_frames: Option<u32>,
    start_frame: Option<u32>,
    end_frame: Option<Option<u32>>,
    fade_in_frames: Option<u32>,
    fade_out_frames: Option<u32>,
    step_frames: Option<u32>,
}

impl TimingPatch {
    fn parse(cmd: &str, o: &Map<String, Value>) -> Result<Self> {
        let end_frame = match o.get("endFrame") {
            None => None,
            Some(Value::Null) => Some(None),
            Some(v) => {
                let n = v
                    .as_u64()
                    .and_then(|u| u32::try_from(u).ok())
                    .filter(|n| *n <= MAX_ANIM_FX_RANGE_FRAME)
                    .ok_or_else(|| bad(cmd, format!("`endFrame` must be null or an integer in 0..={MAX_ANIM_FX_RANGE_FRAME}, got {v}")))?;
                Some(Some(n))
            }
        };
        Ok(Self {
            speed: opt_f32(cmd, o, "speed", 0.0, MAX_ANIM_FX_SPEED)?,
            phase_offset: opt_f32(cmd, o, "phaseOffset", -MAX_ANIM_FX_PHASE_OFFSET, MAX_ANIM_FX_PHASE_OFFSET)?,
            seamless_loop: opt_bool(cmd, o, "seamlessLoop")?,
            loop_frames: opt_u32(cmd, o, "loopFrames", 0, MAX_ANIM_FX_LOOP_FRAMES)?,
            start_frame: opt_u32(cmd, o, "startFrame", 0, MAX_ANIM_FX_RANGE_FRAME)?,
            end_frame,
            fade_in_frames: opt_u32(cmd, o, "fadeInFrames", 0, MAX_ANIM_FX_FADE_FRAMES)?,
            fade_out_frames: opt_u32(cmd, o, "fadeOutFrames", 0, MAX_ANIM_FX_FADE_FRAMES)?,
            step_frames: opt_u32(cmd, o, "stepFrames", 0, MAX_ANIM_FX_STEP_FRAMES)?,
        })
    }

    fn is_empty(&self) -> bool {
        self.speed.is_none()
            && self.phase_offset.is_none()
            && self.seamless_loop.is_none()
            && self.loop_frames.is_none()
            && self.start_frame.is_none()
            && self.end_frame.is_none()
            && self.fade_in_frames.is_none()
            && self.fade_out_frames.is_none()
            && self.step_frames.is_none()
    }

    fn apply(&self, dst: &mut AnimFxTiming) {
        if let Some(v) = self.speed {
            dst.speed = v;
        }
        if let Some(v) = self.phase_offset {
            dst.phase_offset = v;
        }
        if let Some(v) = self.seamless_loop {
            dst.seamless_loop = v;
        }
        if let Some(v) = self.loop_frames {
            dst.loop_frames = v;
        }
        if let Some(v) = self.start_frame {
            dst.start_frame = v;
        }
        if let Some(v) = self.end_frame {
            dst.end_frame = v;
        }
        if let Some(v) = self.fade_in_frames {
            dst.fade_in_frames = v;
        }
        if let Some(v) = self.fade_out_frames {
            dst.fade_out_frames = v;
        }
        if let Some(v) = self.step_frames {
            dst.step_frames = v;
        }
    }
}

#[derive(Default)]
struct WavePatch {
    enabled: Option<bool>,
    amplitude_px: Option<f32>,
    wavelength_px: Option<f32>,
    frequency_hz: Option<f32>,
    angle_deg: Option<f32>,
    sway_bias: Option<f32>,
    anchor_mode: Option<MotionAnchorMode>,
    anchor_softness: Option<f32>,
    sync_camera_wind: Option<bool>,
    camera_wind_response: Option<f32>,
}

impl WavePatch {
    fn parse(cmd: &str, o: &Map<String, Value>) -> Result<Self> {
        let anchor_mode = match o.get("anchorMode") {
            None => None,
            Some(Value::String(s)) => Some(parse_anchor_mode(cmd, s)?),
            Some(v) => return Err(bad(cmd, format!("`anchorMode` must be a string, got {v}"))),
        };
        Ok(Self {
            enabled: opt_bool(cmd, o, "enabled")?,
            amplitude_px: opt_f32(cmd, o, "amplitudePx", 0.0, MAX_ANIM_FX_AMPLITUDE_PX)?,
            wavelength_px: opt_f32(cmd, o, "wavelengthPx", MIN_WAVELENGTH_PX, MAX_WAVELENGTH_PX)?,
            frequency_hz: opt_f32(cmd, o, "frequencyHz", 0.0, MAX_ANIM_FX_FREQ_HZ)?,
            angle_deg: opt_f32(cmd, o, "angleDeg", -360.0, 360.0)?,
            sway_bias: opt_f32(cmd, o, "swayBias", -3.0, 3.0)?,
            anchor_mode,
            anchor_softness: opt_f32(cmd, o, "anchorSoftness", 0.0, 1.0)?,
            sync_camera_wind: opt_bool(cmd, o, "syncCameraWind")?,
            camera_wind_response: opt_f32(cmd, o, "cameraWindResponse", 0.0, MAX_CAMERA_WIND_RESPONSE)?,
        })
    }

    fn is_empty(&self) -> bool {
        self.enabled.is_none()
            && self.amplitude_px.is_none()
            && self.wavelength_px.is_none()
            && self.frequency_hz.is_none()
            && self.angle_deg.is_none()
            && self.sway_bias.is_none()
            && self.anchor_mode.is_none()
            && self.anchor_softness.is_none()
            && self.sync_camera_wind.is_none()
            && self.camera_wind_response.is_none()
    }

    fn apply(&self, dst: &mut AnimFxWave) {
        if let Some(v) = self.enabled {
            dst.enabled = v;
        }
        if let Some(v) = self.amplitude_px {
            dst.amplitude_px = v;
        }
        if let Some(v) = self.wavelength_px {
            dst.wavelength_px = v;
        }
        if let Some(v) = self.frequency_hz {
            dst.frequency_hz = v;
        }
        if let Some(v) = self.angle_deg {
            dst.angle_deg = v;
        }
        if let Some(v) = self.sway_bias {
            dst.sway_bias = v;
        }
        if let Some(v) = self.anchor_mode {
            dst.anchor_mode = v;
        }
        if let Some(v) = self.anchor_softness {
            dst.anchor_softness = v;
        }
        if let Some(v) = self.sync_camera_wind {
            dst.sync_camera_wind = v;
        }
        if let Some(v) = self.camera_wind_response {
            dst.camera_wind_response = v;
        }
    }
}

#[derive(Default)]
struct TurbulencePatch {
    enabled: Option<bool>,
    strength_px: Option<f32>,
    scale_px: Option<f32>,
    speed_hz: Option<f32>,
    octaves: Option<u8>,
    swirl_amount: Option<f32>,
    seed: Option<u32>,
}

impl TurbulencePatch {
    fn parse(cmd: &str, o: &Map<String, Value>) -> Result<Self> {
        Ok(Self {
            enabled: opt_bool(cmd, o, "enabled")?,
            strength_px: opt_f32(cmd, o, "strengthPx", 0.0, MAX_ANIM_FX_AMPLITUDE_PX)?,
            scale_px: opt_f32(cmd, o, "scalePx", MIN_WAVELENGTH_PX, MAX_WAVELENGTH_PX)?,
            speed_hz: opt_f32(cmd, o, "speedHz", 0.0, MAX_ANIM_FX_FREQ_HZ)?,
            octaves: opt_u8(cmd, o, "octaves", MIN_TURBULENCE_OCTAVES, MAX_TURBULENCE_OCTAVES)?,
            swirl_amount: opt_f32(cmd, o, "swirlAmount", -1.0, 1.0)?,
            seed: opt_u32(cmd, o, "seed", 0, u32::MAX)?,
        })
    }

    fn is_empty(&self) -> bool {
        self.enabled.is_none()
            && self.strength_px.is_none()
            && self.scale_px.is_none()
            && self.speed_hz.is_none()
            && self.octaves.is_none()
            && self.swirl_amount.is_none()
            && self.seed.is_none()
    }

    fn apply(&self, dst: &mut AnimFxTurbulence) {
        if let Some(v) = self.enabled {
            dst.enabled = v;
        }
        if let Some(v) = self.strength_px {
            dst.strength_px = v;
        }
        if let Some(v) = self.scale_px {
            dst.scale_px = v;
        }
        if let Some(v) = self.speed_hz {
            dst.speed_hz = v;
        }
        if let Some(v) = self.octaves {
            dst.octaves = v;
        }
        if let Some(v) = self.swirl_amount {
            dst.swirl_amount = v;
        }
        if let Some(v) = self.seed {
            dst.seed = v;
        }
    }
}

#[derive(Default)]
struct LightRaysPatch {
    enabled: Option<bool>,
    source_x: Option<f32>,
    source_y: Option<f32>,
    intensity: Option<f32>,
    length: Option<f32>,
    threshold: Option<f32>,
    samples: Option<u8>,
    shimmer_amount: Option<f32>,
    shimmer_speed: Option<f32>,
    color_rgb: Option<[f32; 3]>,
    blend_additive: Option<bool>,
    occluder_layer: Option<Option<LayerId>>,
    occluder_strength: Option<f32>,
    occluder_invert: Option<bool>,
}

impl LightRaysPatch {
    fn parse(cmd: &str, o: &Map<String, Value>) -> Result<Self> {
        Ok(Self {
            enabled: opt_bool(cmd, o, "enabled")?,
            source_x: opt_f32(cmd, o, "sourceX", -1.0, 2.0)?,
            source_y: opt_f32(cmd, o, "sourceY", -1.0, 2.0)?,
            intensity: opt_f32(cmd, o, "intensity", 0.0, 3.0)?,
            length: opt_f32(cmd, o, "length", 0.05, 2.0)?,
            threshold: opt_f32(cmd, o, "threshold", 0.0, 1.0)?,
            samples: opt_u8(cmd, o, "samples", MIN_LIGHT_RAYS_SAMPLES, MAX_LIGHT_RAYS_SAMPLES)?,
            shimmer_amount: opt_f32(cmd, o, "shimmerAmount", 0.0, 1.0)?,
            shimmer_speed: opt_f32(cmd, o, "shimmerSpeed", 0.0, MAX_ANIM_FX_FREQ_HZ)?,
            color_rgb: opt_rgb(cmd, o, "colorRgb")?,
            blend_additive: opt_bool(cmd, o, "blendAdditive")?,
            occluder_layer: opt_layer_id(cmd, o, "occluderLayer")?,
            occluder_strength: opt_f32(cmd, o, "occluderStrength", 0.0, 1.0)?,
            occluder_invert: opt_bool(cmd, o, "occluderInvert")?,
        })
    }

    fn is_empty(&self) -> bool {
        self.enabled.is_none()
            && self.source_x.is_none()
            && self.source_y.is_none()
            && self.intensity.is_none()
            && self.length.is_none()
            && self.threshold.is_none()
            && self.samples.is_none()
            && self.shimmer_amount.is_none()
            && self.shimmer_speed.is_none()
            && self.color_rgb.is_none()
            && self.blend_additive.is_none()
            && self.occluder_layer.is_none()
            && self.occluder_strength.is_none()
            && self.occluder_invert.is_none()
    }

    fn apply(&self, dst: &mut AnimFxLightRays) {
        if let Some(v) = self.enabled {
            dst.enabled = v;
        }
        if let Some(v) = self.source_x {
            dst.source_x = v;
        }
        if let Some(v) = self.source_y {
            dst.source_y = v;
        }
        if let Some(v) = self.intensity {
            dst.intensity = v;
        }
        if let Some(v) = self.length {
            dst.length = v;
        }
        if let Some(v) = self.threshold {
            dst.threshold = v;
        }
        if let Some(v) = self.samples {
            dst.samples = v;
        }
        if let Some(v) = self.shimmer_amount {
            dst.shimmer_amount = v;
        }
        if let Some(v) = self.shimmer_speed {
            dst.shimmer_speed = v;
        }
        if let Some(v) = self.color_rgb {
            dst.color_rgb = v;
        }
        if let Some(v) = self.blend_additive {
            dst.blend_additive = v;
        }
        if let Some(v) = self.occluder_layer {
            dst.occluder_layer = v;
        }
        if let Some(v) = self.occluder_strength {
            dst.occluder_strength = v;
        }
        if let Some(v) = self.occluder_invert {
            dst.occluder_invert = v;
        }
    }
}

#[derive(Default)]
struct WaterPatch {
    enabled: Option<bool>,
    horizon_y: Option<f32>,
    wave_amplitude_px: Option<f32>,
    wave_frequency: Option<f32>,
    perspective_scale: Option<f32>,
    speed_hz: Option<f32>,
    shimmer_strength: Option<f32>,
    tint_rgb: Option<[f32; 3]>,
    tint_opacity: Option<f32>,
    reflection_opacity: Option<f32>,
    fade_depth: Option<f32>,
}

impl WaterPatch {
    fn parse(cmd: &str, o: &Map<String, Value>) -> Result<Self> {
        Ok(Self {
            enabled: opt_bool(cmd, o, "enabled")?,
            horizon_y: opt_f32(cmd, o, "horizonY", 0.0, 1.0)?,
            wave_amplitude_px: opt_f32(cmd, o, "waveAmplitudePx", 0.0, MAX_WATER_AMP_PX)?,
            wave_frequency: opt_f32(cmd, o, "waveFrequency", 1.0, 80.0)?,
            perspective_scale: opt_f32(cmd, o, "perspectiveScale", 0.0, 4.0)?,
            speed_hz: opt_f32(cmd, o, "speedHz", 0.0, MAX_ANIM_FX_FREQ_HZ)?,
            shimmer_strength: opt_f32(cmd, o, "shimmerStrength", 0.0, 1.0)?,
            tint_rgb: opt_rgb(cmd, o, "tintRgb")?,
            tint_opacity: opt_f32(cmd, o, "tintOpacity", 0.0, 1.0)?,
            reflection_opacity: opt_f32(cmd, o, "reflectionOpacity", 0.0, 1.0)?,
            fade_depth: opt_f32(cmd, o, "fadeDepth", 0.0, 1.0)?,
        })
    }

    fn is_empty(&self) -> bool {
        self.enabled.is_none()
            && self.horizon_y.is_none()
            && self.wave_amplitude_px.is_none()
            && self.wave_frequency.is_none()
            && self.perspective_scale.is_none()
            && self.speed_hz.is_none()
            && self.shimmer_strength.is_none()
            && self.tint_rgb.is_none()
            && self.tint_opacity.is_none()
            && self.reflection_opacity.is_none()
            && self.fade_depth.is_none()
    }

    fn apply(&self, dst: &mut AnimFxWater) {
        if let Some(v) = self.enabled {
            dst.enabled = v;
        }
        if let Some(v) = self.horizon_y {
            dst.horizon_y = v;
        }
        if let Some(v) = self.wave_amplitude_px {
            dst.wave_amplitude_px = v;
        }
        if let Some(v) = self.wave_frequency {
            dst.wave_frequency = v;
        }
        if let Some(v) = self.perspective_scale {
            dst.perspective_scale = v;
        }
        if let Some(v) = self.speed_hz {
            dst.speed_hz = v;
        }
        if let Some(v) = self.shimmer_strength {
            dst.shimmer_strength = v;
        }
        if let Some(v) = self.tint_rgb {
            dst.tint_rgb = v;
        }
        if let Some(v) = self.tint_opacity {
            dst.tint_opacity = v;
        }
        if let Some(v) = self.reflection_opacity {
            dst.reflection_opacity = v;
        }
        if let Some(v) = self.fade_depth {
            dst.fade_depth = v;
        }
    }
}

#[derive(Default)]
struct CelShadingPatch {
    enabled: Option<bool>,
    light_angle_deg: Option<f32>,
    shadow_width_px: Option<f32>,
    shadow_softness: Option<f32>,
    shadow_color_rgb: Option<[f32; 3]>,
    shadow_opacity: Option<f32>,
    shadow_multiply: Option<bool>,
    rim_enabled: Option<bool>,
    rim_width_px: Option<f32>,
    rim_softness: Option<f32>,
    rim_intensity: Option<f32>,
    rim_color_rgb: Option<[f32; 3]>,
    rim_additive: Option<bool>,
    preserve_lineart: Option<f32>,
}

impl CelShadingPatch {
    fn parse(cmd: &str, o: &Map<String, Value>) -> Result<Self> {
        Ok(Self {
            enabled: opt_bool(cmd, o, "enabled")?,
            light_angle_deg: opt_f32(cmd, o, "lightAngleDeg", -360.0, 360.0)?,
            shadow_width_px: opt_f32(cmd, o, "shadowWidthPx", 0.0, MAX_CEL_SHADOW_WIDTH_PX)?,
            shadow_softness: opt_f32(cmd, o, "shadowSoftness", 0.0, 1.0)?,
            shadow_color_rgb: opt_rgb(cmd, o, "shadowColorRgb")?,
            shadow_opacity: opt_f32(cmd, o, "shadowOpacity", 0.0, 1.0)?,
            shadow_multiply: opt_bool(cmd, o, "shadowMultiply")?,
            rim_enabled: opt_bool(cmd, o, "rimEnabled")?,
            rim_width_px: opt_f32(cmd, o, "rimWidthPx", 0.0, MAX_CEL_RIM_WIDTH_PX)?,
            rim_softness: opt_f32(cmd, o, "rimSoftness", 0.0, 1.0)?,
            rim_intensity: opt_f32(cmd, o, "rimIntensity", 0.0, MAX_CEL_RIM_INTENSITY)?,
            rim_color_rgb: opt_rgb(cmd, o, "rimColorRgb")?,
            rim_additive: opt_bool(cmd, o, "rimAdditive")?,
            preserve_lineart: opt_f32(cmd, o, "preserveLineart", 0.0, 1.0)?,
        })
    }

    fn is_empty(&self) -> bool {
        self.enabled.is_none()
            && self.light_angle_deg.is_none()
            && self.shadow_width_px.is_none()
            && self.shadow_softness.is_none()
            && self.shadow_color_rgb.is_none()
            && self.shadow_opacity.is_none()
            && self.shadow_multiply.is_none()
            && self.rim_enabled.is_none()
            && self.rim_width_px.is_none()
            && self.rim_softness.is_none()
            && self.rim_intensity.is_none()
            && self.rim_color_rgb.is_none()
            && self.rim_additive.is_none()
            && self.preserve_lineart.is_none()
    }

    fn apply(&self, dst: &mut AnimFxCelShading) {
        if let Some(v) = self.enabled {
            dst.enabled = v;
        }
        if let Some(v) = self.light_angle_deg {
            dst.light_angle_deg = v;
        }
        if let Some(v) = self.shadow_width_px {
            dst.shadow_width_px = v;
        }
        if let Some(v) = self.shadow_softness {
            dst.shadow_softness = v;
        }
        if let Some(v) = self.shadow_color_rgb {
            dst.shadow_color_rgb = v;
        }
        if let Some(v) = self.shadow_opacity {
            dst.shadow_opacity = v;
        }
        if let Some(v) = self.shadow_multiply {
            dst.shadow_multiply = v;
        }
        if let Some(v) = self.rim_enabled {
            dst.rim_enabled = v;
        }
        if let Some(v) = self.rim_width_px {
            dst.rim_width_px = v;
        }
        if let Some(v) = self.rim_softness {
            dst.rim_softness = v;
        }
        if let Some(v) = self.rim_intensity {
            dst.rim_intensity = v;
        }
        if let Some(v) = self.rim_color_rgb {
            dst.rim_color_rgb = v;
        }
        if let Some(v) = self.rim_additive {
            dst.rim_additive = v;
        }
        if let Some(v) = self.preserve_lineart {
            dst.preserve_lineart = v;
        }
    }
}

#[derive(Default)]
struct LineBoilPatch {
    enabled: Option<bool>,
    amplitude_px: Option<f32>,
    scale_px: Option<f32>,
    hold_frames: Option<u32>,
    loop_steps: Option<u8>,
    seed: Option<u32>,
}

impl LineBoilPatch {
    fn parse(cmd: &str, o: &Map<String, Value>) -> Result<Self> {
        Ok(Self {
            enabled: opt_bool(cmd, o, "enabled")?,
            amplitude_px: opt_f32(cmd, o, "amplitudePx", 0.0, MAX_LINE_BOIL_AMPLITUDE_PX)?,
            scale_px: opt_f32(cmd, o, "scalePx", MIN_LINE_BOIL_SCALE_PX, MAX_LINE_BOIL_SCALE_PX)?,
            hold_frames: opt_u32(cmd, o, "holdFrames", 0, MAX_LINE_BOIL_HOLD_FRAMES)?,
            loop_steps: opt_u8(cmd, o, "loopSteps", 0, MAX_LINE_BOIL_LOOP_STEPS)?,
            seed: opt_u32(cmd, o, "seed", 0, u32::MAX)?,
        })
    }

    fn is_empty(&self) -> bool {
        self.enabled.is_none()
            && self.amplitude_px.is_none()
            && self.scale_px.is_none()
            && self.hold_frames.is_none()
            && self.loop_steps.is_none()
            && self.seed.is_none()
    }

    fn apply(&self, dst: &mut AnimFxLineBoil) {
        if let Some(v) = self.enabled {
            dst.enabled = v;
        }
        if let Some(v) = self.amplitude_px {
            dst.amplitude_px = v;
        }
        if let Some(v) = self.scale_px {
            dst.scale_px = v;
        }
        if let Some(v) = self.hold_frames {
            dst.hold_frames = v;
        }
        if let Some(v) = self.loop_steps {
            dst.loop_steps = v;
        }
        if let Some(v) = self.seed {
            dst.seed = v;
        }
    }
}

#[derive(Default)]
struct DriftPatch {
    enabled: Option<bool>,
    speed_x_px_s: Option<f32>,
    speed_y_px_s: Option<f32>,
    wrap_x: Option<bool>,
    wrap_y: Option<bool>,
}

impl DriftPatch {
    fn parse(cmd: &str, o: &Map<String, Value>) -> Result<Self> {
        Ok(Self {
            enabled: opt_bool(cmd, o, "enabled")?,
            speed_x_px_s: opt_f32(cmd, o, "speedXPxS", -MAX_DRIFT_SPEED_PX_S, MAX_DRIFT_SPEED_PX_S)?,
            speed_y_px_s: opt_f32(cmd, o, "speedYPxS", -MAX_DRIFT_SPEED_PX_S, MAX_DRIFT_SPEED_PX_S)?,
            wrap_x: opt_bool(cmd, o, "wrapX")?,
            wrap_y: opt_bool(cmd, o, "wrapY")?,
        })
    }

    fn is_empty(&self) -> bool {
        self.enabled.is_none()
            && self.speed_x_px_s.is_none()
            && self.speed_y_px_s.is_none()
            && self.wrap_x.is_none()
            && self.wrap_y.is_none()
    }

    fn apply(&self, dst: &mut AnimFxDrift) {
        if let Some(v) = self.enabled {
            dst.enabled = v;
        }
        if let Some(v) = self.speed_x_px_s {
            dst.speed_x_px_s = v;
        }
        if let Some(v) = self.speed_y_px_s {
            dst.speed_y_px_s = v;
        }
        if let Some(v) = self.wrap_x {
            dst.wrap_x = v;
        }
        if let Some(v) = self.wrap_y {
            dst.wrap_y = v;
        }
    }
}

#[derive(Default)]
struct MaskMetaPatch {
    enabled: Option<bool>,
    invert: Option<bool>,
    feather_px: Option<f32>,
    matte_layer: Option<Option<LayerId>>,
    matte_pins_motion: Option<bool>,
}

impl MaskMetaPatch {
    fn parse(cmd: &str, o: &Map<String, Value>) -> Result<Self> {
        Ok(Self {
            enabled: opt_bool(cmd, o, "enabled")?,
            invert: opt_bool(cmd, o, "invert")?,
            feather_px: opt_f32(cmd, o, "featherPx", 0.0, MAX_MASK_FEATHER_PX)?,
            matte_layer: opt_layer_id(cmd, o, "matteLayer")?,
            matte_pins_motion: opt_bool(cmd, o, "mattePinsMotion")?,
        })
    }

    fn is_empty(&self) -> bool {
        self.enabled.is_none()
            && self.invert.is_none()
            && self.feather_px.is_none()
            && self.matte_layer.is_none()
            && self.matte_pins_motion.is_none()
    }

    fn apply(&self, dst: &mut AnimFxMask) {
        if let Some(v) = self.enabled {
            dst.enabled = v;
        }
        if let Some(v) = self.invert {
            dst.invert = v;
        }
        if let Some(v) = self.feather_px {
            dst.feather_px = v;
        }
        if let Some(v) = self.matte_layer {
            dst.matte_layer = v;
        }
        if let Some(v) = self.matte_pins_motion {
            dst.matte_pins_motion = v;
        }
    }
}

struct FxSetPatch {
    enabled: Option<bool>,
    timing: Option<TimingPatch>,
    wave: Option<WavePatch>,
    turbulence: Option<TurbulencePatch>,
    light_rays: Option<LightRaysPatch>,
    water: Option<WaterPatch>,
    cel_shading: Option<CelShadingPatch>,
    line_boil: Option<LineBoilPatch>,
    drift: Option<DriftPatch>,
    motion_mask: Option<MaskMetaPatch>,
}

impl FxSetPatch {
    fn parse(cmd: &str, obj: &Map<String, Value>) -> Result<Self> {
        let enabled = opt_bool(cmd, obj, "enabled")?;
        let timing = opt_obj(cmd, obj, "timing")?.map(|o| TimingPatch::parse(cmd, o)).transpose()?;
        let wave = opt_obj(cmd, obj, "wave")?.map(|o| WavePatch::parse(cmd, o)).transpose()?;
        let turbulence = opt_obj(cmd, obj, "turbulence")?.map(|o| TurbulencePatch::parse(cmd, o)).transpose()?;
        let light_rays = opt_obj(cmd, obj, "lightRays")?.map(|o| LightRaysPatch::parse(cmd, o)).transpose()?;
        let water = opt_obj(cmd, obj, "water")?.map(|o| WaterPatch::parse(cmd, o)).transpose()?;
        let cel_shading = opt_obj(cmd, obj, "celShading")?.map(|o| CelShadingPatch::parse(cmd, o)).transpose()?;
        let line_boil = opt_obj(cmd, obj, "lineBoil")?.map(|o| LineBoilPatch::parse(cmd, o)).transpose()?;
        let drift = opt_obj(cmd, obj, "drift")?.map(|o| DriftPatch::parse(cmd, o)).transpose()?;
        let motion_mask = opt_obj(cmd, obj, "motionMask")?.map(|o| MaskMetaPatch::parse(cmd, o)).transpose()?;
        let has_any = enabled.is_some()
            || timing.as_ref().is_some_and(|p| !p.is_empty())
            || wave.as_ref().is_some_and(|p| !p.is_empty())
            || turbulence.as_ref().is_some_and(|p| !p.is_empty())
            || light_rays.as_ref().is_some_and(|p| !p.is_empty())
            || water.as_ref().is_some_and(|p| !p.is_empty())
            || cel_shading.as_ref().is_some_and(|p| !p.is_empty())
            || line_boil.as_ref().is_some_and(|p| !p.is_empty())
            || drift.as_ref().is_some_and(|p| !p.is_empty())
            || motion_mask.as_ref().is_some_and(|p| !p.is_empty());
        if !has_any {
            return Err(bad(cmd, "expected at least one Anim FX update key"));
        }
        Ok(Self { enabled, timing, wave, turbulence, light_rays, water, cel_shading, line_boil, drift, motion_mask })
    }

    fn apply(&self, fx: &mut LayerAnimFx) {
        if let Some(v) = self.enabled {
            fx.enabled = v;
        }
        if let Some(p) = &self.timing {
            p.apply(&mut fx.timing);
        }
        if let Some(p) = &self.wave {
            p.apply(&mut fx.wave);
        }
        if let Some(p) = &self.turbulence {
            p.apply(&mut fx.turbulence);
        }
        if let Some(p) = &self.light_rays {
            p.apply(&mut fx.light_rays);
        }
        if let Some(p) = &self.water {
            p.apply(&mut fx.water);
        }
        if let Some(p) = &self.cel_shading {
            p.apply(&mut fx.cel_shading);
        }
        if let Some(p) = &self.line_boil {
            p.apply(&mut fx.line_boil);
        }
        if let Some(p) = &self.drift {
            p.apply(&mut fx.drift);
        }
        if let Some(p) = &self.motion_mask {
            let mask = fx.motion_mask.get_or_insert_with(AnimFxMask::full_motion);
            p.apply(mask);
        }
        fx.sanitize();
    }
}

// ---------- command 1: animation.fx.set ----------

fn fx_set(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.fx.set";
    let obj = object_param(cmd, p)?;
    let patch = FxSetPatch::parse(cmd, obj)?;
    let id = layer_param(s, p)?;
    {
        let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
        ensure_fx_layer_unlocked(doc, id)?;
        if let Some(Some(rid)) = patch.light_rays.as_ref().and_then(|lr| lr.occluder_layer) {
            validate_ref_layer(cmd, doc, id, rid)?;
        }
        if let Some(Some(rid)) = patch.motion_mask.as_ref().and_then(|mm| mm.matte_layer) {
            validate_ref_layer(cmd, doc, id, rid)?;
        }
        if let Some(cur) = doc.layer(id).and_then(|l| l.anim_fx.as_deref()) {
            let mut preview = cur.clone();
            patch.apply(&mut preview);
            if preview.scalars_equal(cur) {
                return Ok(json!({
                    "layer": id.0,
                    "enabled": cur.enabled,
                    "active": cur.is_active(),
                    "hasMotionMask": cur.motion_mask.is_some(),
                }));
            }
        }
    }
    s.edit("Set Anim FX", move |doc, _| {
        ensure_fx_layer_unlocked(doc, id)?;
        if let Some(Some(rid)) = patch.light_rays.as_ref().and_then(|lr| lr.occluder_layer) {
            validate_ref_layer(cmd, doc, id, rid)?;
        }
        if let Some(Some(rid)) = patch.motion_mask.as_ref().and_then(|mm| mm.matte_layer) {
            validate_ref_layer(cmd, doc, id, rid)?;
        }
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        let fx = layer.anim_fx.get_or_insert_with(|| Box::new(LayerAnimFx::default()));
        patch.apply(fx);
        Ok(json!({
            "layer": id.0,
            "enabled": fx.enabled,
            "active": fx.is_active(),
            "hasMotionMask": fx.motion_mask.is_some(),
        }))
    })
}

// ---------- command 2: animation.fx.clear ----------

#[derive(Clone, Copy)]
enum ClearEffect {
    Wave,
    Turbulence,
    LightRays,
    Water,
    CelShading,
    LineBoil,
    Drift,
    MotionMask,
}

fn parse_clear_effect(cmd: &str, obj: Option<&Map<String, Value>>) -> Result<Option<ClearEffect>> {
    match obj.and_then(|m| m.get("effect")) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => match s.as_str() {
            "wave" => Ok(Some(ClearEffect::Wave)),
            "turbulence" => Ok(Some(ClearEffect::Turbulence)),
            "lightRays" => Ok(Some(ClearEffect::LightRays)),
            "water" => Ok(Some(ClearEffect::Water)),
            "celShading" => Ok(Some(ClearEffect::CelShading)),
            "lineBoil" => Ok(Some(ClearEffect::LineBoil)),
            "drift" => Ok(Some(ClearEffect::Drift)),
            "motionMask" => Ok(Some(ClearEffect::MotionMask)),
            _ => Err(bad(cmd, format!("unknown `effect` {s:?} (wave|turbulence|lightRays|water|celShading|lineBoil|drift|motionMask)"))),
        },
        Some(v) => Err(bad(cmd, format!("`effect` must be a string or null, got {v}"))),
    }
}

fn clear_is_noop(fx: Option<&LayerAnimFx>, effect: Option<ClearEffect>) -> bool {
    match (fx, effect) {
        (None, _) => true,
        (Some(_), None) => false,
        (Some(fx), Some(ClearEffect::Wave)) => fx.wave == AnimFxWave::default(),
        (Some(fx), Some(ClearEffect::Turbulence)) => fx.turbulence == AnimFxTurbulence::default(),
        (Some(fx), Some(ClearEffect::LightRays)) => fx.light_rays == AnimFxLightRays::default(),
        (Some(fx), Some(ClearEffect::Water)) => fx.water == AnimFxWater::default(),
        (Some(fx), Some(ClearEffect::CelShading)) => fx.cel_shading == AnimFxCelShading::default(),
        (Some(fx), Some(ClearEffect::LineBoil)) => fx.line_boil == AnimFxLineBoil::default(),
        (Some(fx), Some(ClearEffect::Drift)) => fx.drift == AnimFxDrift::default(),
        (Some(fx), Some(ClearEffect::MotionMask)) => fx.motion_mask.is_none(),
    }
}

fn fx_clear(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.fx.clear";
    let obj = opt_root_object(cmd, p)?;
    let effect = parse_clear_effect(cmd, obj)?;
    let id = layer_param(s, p)?;
    {
        let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
        ensure_fx_layer_unlocked(doc, id)?;
        let fx = doc.layer(id).and_then(|l| l.anim_fx.as_deref());
        if clear_is_noop(fx, effect) {
            return Ok(json!({ "layer": id.0, "cleared": false, "hasAnimFx": fx.is_some() }));
        }
    }
    s.edit("Clear Anim FX", move |doc, _| {
        ensure_fx_layer_unlocked(doc, id)?;
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        match effect {
            None => layer.anim_fx = None,
            Some(kind) => {
                if let Some(fx) = layer.anim_fx.as_deref_mut() {
                    match kind {
                        ClearEffect::Wave => fx.wave = AnimFxWave::default(),
                        ClearEffect::Turbulence => fx.turbulence = AnimFxTurbulence::default(),
                        ClearEffect::LightRays => fx.light_rays = AnimFxLightRays::default(),
                        ClearEffect::Water => fx.water = AnimFxWater::default(),
                        ClearEffect::CelShading => fx.cel_shading = AnimFxCelShading::default(),
                        ClearEffect::LineBoil => fx.line_boil = AnimFxLineBoil::default(),
                        ClearEffect::Drift => fx.drift = AnimFxDrift::default(),
                        ClearEffect::MotionMask => fx.motion_mask = None,
                    }
                    fx.sanitize();
                }
            }
        }
        Ok(json!({ "layer": id.0, "cleared": true, "hasAnimFx": layer.anim_fx.is_some() }))
    })
}

// ---------- command 3: animation.fx.applyPreset ----------

#[derive(Clone, Copy)]
enum AnimFxPreset {
    GentleBreeze,
    StrongWind,
    UnderwaterSwirl,
    Sunbeams,
    LakeReflection,
    FlagFlutter,
    AnimeCelDay,
    DramaticRim,
    LineBoil,
    HeavyBoil,
    ScrollingClouds,
}

impl AnimFxPreset {
    fn parse(cmd: &str, name: &str) -> Result<Self> {
        match name {
            "gentleBreeze" => Ok(Self::GentleBreeze),
            "strongWind" => Ok(Self::StrongWind),
            "underwaterSwirl" => Ok(Self::UnderwaterSwirl),
            "sunbeams" => Ok(Self::Sunbeams),
            "lakeReflection" => Ok(Self::LakeReflection),
            "flagFlutter" => Ok(Self::FlagFlutter),
            "animeCelDay" => Ok(Self::AnimeCelDay),
            "dramaticRim" => Ok(Self::DramaticRim),
            "lineBoil" => Ok(Self::LineBoil),
            "heavyBoil" => Ok(Self::HeavyBoil),
            "scrollingClouds" => Ok(Self::ScrollingClouds),
            _ => Err(bad(
                cmd,
                format!(
                    "unknown `preset` {name:?} (gentleBreeze|strongWind|underwaterSwirl|sunbeams|lakeReflection|flagFlutter|animeCelDay|dramaticRim|lineBoil|heavyBoil|scrollingClouds)"
                ),
            )),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::GentleBreeze => "gentleBreeze",
            Self::StrongWind => "strongWind",
            Self::UnderwaterSwirl => "underwaterSwirl",
            Self::Sunbeams => "sunbeams",
            Self::LakeReflection => "lakeReflection",
            Self::FlagFlutter => "flagFlutter",
            Self::AnimeCelDay => "animeCelDay",
            Self::DramaticRim => "dramaticRim",
            Self::LineBoil => "lineBoil",
            Self::HeavyBoil => "heavyBoil",
            Self::ScrollingClouds => "scrollingClouds",
        }
    }

    fn build(self) -> LayerAnimFx {
        let mut fx = LayerAnimFx { enabled: true, timing: AnimFxTiming { seamless_loop: true, ..AnimFxTiming::default() }, ..LayerAnimFx::default() };
        match self {
            Self::GentleBreeze => {
                fx.wave = AnimFxWave {
                    enabled: true,
                    amplitude_px: 8.0,
                    wavelength_px: 180.0,
                    frequency_hz: 0.45,
                    angle_deg: 0.0,
                    sway_bias: 0.15,
                    anchor_mode: MotionAnchorMode::Bottom,
                    anchor_softness: 0.7,
                    ..AnimFxWave::default()
                };
            }
            Self::StrongWind => {
                fx.wave = AnimFxWave {
                    enabled: true,
                    amplitude_px: 22.0,
                    wavelength_px: 140.0,
                    frequency_hz: 1.1,
                    sway_bias: 0.45,
                    anchor_mode: MotionAnchorMode::Bottom,
                    anchor_softness: 0.65,
                    ..AnimFxWave::default()
                };
                fx.turbulence = AnimFxTurbulence {
                    enabled: true,
                    strength_px: 8.0,
                    scale_px: 110.0,
                    speed_hz: 0.7,
                    octaves: 2,
                    swirl_amount: 0.25,
                    ..AnimFxTurbulence::default()
                };
            }
            Self::UnderwaterSwirl => {
                fx.wave = AnimFxWave { enabled: true, amplitude_px: 6.0, wavelength_px: 200.0, frequency_hz: 0.35, ..AnimFxWave::default() };
                fx.turbulence = AnimFxTurbulence {
                    enabled: true,
                    strength_px: 14.0,
                    scale_px: 130.0,
                    speed_hz: 0.35,
                    octaves: 3,
                    swirl_amount: 0.65,
                    ..AnimFxTurbulence::default()
                };
            }
            Self::Sunbeams => {
                fx.light_rays = AnimFxLightRays {
                    enabled: true,
                    source_x: 0.5,
                    source_y: 0.0,
                    intensity: 0.85,
                    length: 0.75,
                    threshold: 0.30,
                    samples: 28,
                    shimmer_amount: 0.30,
                    shimmer_speed: 0.4,
                    color_rgb: [1.0, 0.94, 0.76],
                    blend_additive: true,
                    ..AnimFxLightRays::default()
                };
            }
            Self::LakeReflection => {
                fx.water = AnimFxWater {
                    enabled: true,
                    horizon_y: 0.62,
                    wave_amplitude_px: 12.0,
                    wave_frequency: 18.0,
                    perspective_scale: 1.6,
                    speed_hz: 0.75,
                    shimmer_strength: 0.30,
                    tint_rgb: [0.16, 0.34, 0.48],
                    tint_opacity: 0.28,
                    reflection_opacity: 0.85,
                    fade_depth: 0.25,
                };
            }
            Self::FlagFlutter => {
                fx.wave = AnimFxWave {
                    enabled: true,
                    amplitude_px: 16.0,
                    wavelength_px: 120.0,
                    frequency_hz: 1.4,
                    angle_deg: 0.0,
                    sway_bias: 0.2,
                    anchor_mode: MotionAnchorMode::Left,
                    anchor_softness: 0.55,
                    ..AnimFxWave::default()
                };
            }
            Self::AnimeCelDay => {
                fx.cel_shading = AnimFxCelShading {
                    enabled: true,
                    light_angle_deg: 225.0,
                    shadow_width_px: 16.0,
                    shadow_softness: 0.06,
                    shadow_color_rgb: [0.34, 0.30, 0.56],
                    shadow_opacity: 0.45,
                    shadow_multiply: true,
                    rim_enabled: true,
                    rim_width_px: 4.5,
                    rim_softness: 0.08,
                    rim_intensity: 0.65,
                    rim_color_rgb: [1.0, 0.97, 0.85],
                    rim_additive: true,
                    preserve_lineart: 0.88,
                };
            }
            Self::DramaticRim => {
                fx.cel_shading = AnimFxCelShading {
                    enabled: true,
                    light_angle_deg: 255.0,
                    shadow_width_px: 28.0,
                    shadow_softness: 0.12,
                    shadow_color_rgb: [0.16, 0.18, 0.38],
                    shadow_opacity: 0.68,
                    shadow_multiply: true,
                    rim_enabled: true,
                    rim_width_px: 8.0,
                    rim_softness: 0.14,
                    rim_intensity: 1.25,
                    rim_color_rgb: [1.0, 0.86, 0.52],
                    rim_additive: true,
                    preserve_lineart: 0.90,
                };
            }
            Self::LineBoil => {
                fx.line_boil = AnimFxLineBoil { enabled: true, amplitude_px: 2.0, scale_px: 24.0, hold_frames: 2, loop_steps: 3, seed: 1 };
            }
            Self::HeavyBoil => {
                fx.line_boil = AnimFxLineBoil { enabled: true, amplitude_px: 4.5, scale_px: 18.0, hold_frames: 2, loop_steps: 4, seed: 7 };
            }
            Self::ScrollingClouds => {
                fx.timing.seamless_loop = true;
                fx.drift = AnimFxDrift { enabled: true, speed_x_px_s: 45.0, speed_y_px_s: 0.0, wrap_x: true, wrap_y: false };
            }
        }
        fx.sanitize();
        fx
    }
}

fn fx_apply_preset(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.fx.applyPreset";
    let obj = object_param(cmd, p)?;
    let preset_name = obj.get("preset").and_then(Value::as_str).ok_or_else(|| bad(cmd, "`preset` must be a preset name string"))?;
    let preset = AnimFxPreset::parse(cmd, preset_name)?;
    let reset_mask = opt_bool(cmd, obj, "resetMask")?.unwrap_or(false);
    let id = layer_param(s, p)?;
    {
        let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
        ensure_fx_layer_unlocked(doc, id)?;
        if let Some(cur) = doc.layer(id).and_then(|l| l.anim_fx.as_deref()) {
            let mut next = preset.build();
            if !reset_mask {
                next.motion_mask = cur.motion_mask.clone();
            }
            next.sanitize();
            if next.scalars_equal(cur) {
                return Ok(json!({
                    "layer": id.0,
                    "preset": preset.as_str(),
                    "active": cur.is_active(),
                    "hasMotionMask": cur.motion_mask.is_some(),
                }));
            }
        }
    }
    s.edit("Apply Anim FX Preset", move |doc, _| {
        ensure_fx_layer_unlocked(doc, id)?;
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        let existing_mask = if reset_mask { None } else { layer.anim_fx.as_deref().and_then(|fx| fx.motion_mask.clone()) };
        let mut fx = preset.build();
        fx.motion_mask = existing_mask;
        fx.sanitize();
        let active = fx.is_active();
        let has_mask = fx.motion_mask.is_some();
        layer.anim_fx = Some(Box::new(fx));
        Ok(json!({
            "layer": id.0,
            "preset": preset.as_str(),
            "active": active,
            "hasMotionMask": has_mask,
        }))
    })
}

// ---------- command 4: animation.fx.mask.paint ----------

fn parse_paint_points(cmd: &str, obj: &Map<String, Value>) -> Result<Vec<(f32, f32)>> {
    let arr = obj
        .get("points")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty() && a.len() <= MAX_MASK_POINTS)
        .ok_or_else(|| bad(cmd, format!("`points` must be an array of 1..={MAX_MASK_POINTS} [x, y] pairs")))?;
    let mut pts = Vec::with_capacity(arr.len());
    for item in arr {
        let pair = item.as_array().filter(|p| p.len() == 2).ok_or_else(|| bad(cmd, "each point must be [x, y]"))?;
        let (Some(x), Some(y)) = (pair.first().and_then(Value::as_f64), pair.get(1).and_then(Value::as_f64)) else {
            return Err(bad(cmd, "point coordinates must be finite numbers"));
        };
        let (xf, yf) = (x as f32, y as f32);
        if !(x.is_finite()
            && y.is_finite()
            && xf.is_finite()
            && yf.is_finite()
            && (-MAX_MASK_COORD..=MAX_MASK_COORD).contains(&xf)
            && (-MAX_MASK_COORD..=MAX_MASK_COORD).contains(&yf))
        {
            return Err(bad(cmd, format!("point coordinates must be finite within ±{MAX_MASK_COORD}")));
        }
        pts.push((xf, yf));
    }
    Ok(pts)
}

fn sample_stroke_dabs(points: &[(f32, f32)], radius: f32) -> Vec<(f32, f32)> {
    let spacing = (radius * 0.25).max(1.0);
    let mut dabs = Vec::with_capacity(points.len());
    if let Some(&first) = points.first() {
        dabs.push(first);
    }
    'outer: for seg in points.windows(2) {
        if dabs.len() >= MAX_MASK_DABS {
            break;
        }
        let (Some(&a), Some(&b)) = (seg.first(), seg.get(1)) else { continue };
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        let dist = dx.hypot(dy);
        if dist <= 0.0 || !dist.is_finite() {
            continue;
        }
        let steps = (dist / spacing).ceil().min(MAX_MASK_DABS as f32) as usize;
        for i in 1..=steps {
            if dabs.len() >= MAX_MASK_DABS {
                break 'outer;
            }
            let t = (i as f32 / steps as f32).min(1.0);
            dabs.push((a.0 + dx * t, a.1 + dy * t));
        }
    }
    dabs
}

fn dab_rect(cx: f32, cy: f32, radius: f32) -> Rect {
    Rect::new((cx - radius).floor() as i32, (cy - radius).floor() as i32, (cx + radius).ceil() as i32, (cy + radius).ceil() as i32)
}

fn dab_falloff(norm: f32, radius: f32, hardness: f32) -> f32 {
    if !norm.is_finite() || norm >= 1.0 {
        return 0.0;
    }
    let inner = if hardness >= 1.0 { (radius - 1.0).max(0.0) / radius } else { hardness };
    if norm <= inner {
        return 1.0;
    }
    let span = (1.0 - inner).max(1e-6);
    let t = ((norm - inner) / span).clamp(0.0, 1.0);
    1.0 - t * t * (3.0 - 2.0 * t)
}

#[derive(Clone, Copy)]
struct DabBrush {
    radius: f32,
    hardness: f32,
    strength: f32,
    target: f32,
}

fn stamp_dab(surface: &mut Surface, channels: usize, center: (f32, f32), dab: Rect, brush: DabBrush) -> Result<()> {
    let mut data = surface.try_read_region(dab)?;
    let w_px = dab.width() as usize;
    let (cx, cy) = center;
    for y in dab.y0..dab.y1 {
        let dy = (y as f32 + 0.5) - cy;
        let row = ((y - dab.y0) as usize).saturating_mul(w_px);
        for x in dab.x0..dab.x1 {
            let dx = (x as f32 + 0.5) - cx;
            let w = dab_falloff(dx.hypot(dy) / brush.radius, brush.radius, brush.hardness) * brush.strength;
            if w > 0.0 {
                let idx = (row + (x - dab.x0) as usize).saturating_mul(channels);
                if let Some(px) = data.get_mut(idx) {
                    *px = (*px + (brush.target - *px) * w).clamp(0.0, 1.0);
                }
            }
        }
    }
    surface.try_write_region(dab, &data)?;
    Ok(())
}

fn fx_mask_paint(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.fx.mask.paint";
    let obj = object_param(cmd, p)?;
    let points = parse_paint_points(cmd, obj)?;
    let (pin, mode_str) = match obj.get("mode") {
        None => (true, "pin"),
        Some(Value::String(m)) if m == "pin" => (true, "pin"),
        Some(Value::String(m)) if m == "move" => (false, "move"),
        Some(v) => return Err(bad(cmd, format!("`mode` must be \"pin\" or \"move\", got {v}"))),
    };
    let radius = opt_f32(cmd, obj, "radius", 1.0, 1_500.0)?.unwrap_or(32.0);
    let hardness = opt_f32(cmd, obj, "hardness", 0.0, 1.0)?.unwrap_or(0.5);
    let strength = opt_f32(cmd, obj, "strength", 0.01, 1.0)?.unwrap_or(1.0);
    let id = layer_param(s, p)?;

    let clipped: Vec<(f32, f32, Rect)> = {
        let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
        ensure_fx_layer_unlocked(doc, id)?;
        let existing_tiles = doc
            .layer(id)
            .and_then(|l| l.anim_fx.as_deref())
            .and_then(|fx| fx.motion_mask.as_ref())
            .map_or(Rect::EMPTY, |m| m.surface.tile_bounds());
        let bounds = if crate::brush_cmds::layer_non_identity_xform(doc, Some(id)).is_some() {
            crate::brush_cmds::paintable_area_for_layer(doc, Some(id), doc.bounds(), existing_tiles)
        } else {
            doc.bounds()
        };
        sample_stroke_dabs(&points, radius)
            .into_iter()
            .filter_map(|(cx, cy)| {
                let r = dab_rect(cx, cy, radius).intersect(&bounds);
                (!r.is_empty()).then_some((cx, cy, r))
            })
            .collect()
    };

    if clipped.is_empty() {
        return Ok(json!({ "layer": id.0, "mode": mode_str, "dabs": 0, "touchedBounds": Value::Null }));
    }

    let dab_count = clipped.len();
    let brush = DabBrush { radius, hardness, strength, target: if pin { 0.0f32 } else { 1.0f32 } };
    s.edit("Paint Anim FX Motion Mask", move |doc, _| {
        ensure_fx_layer_unlocked(doc, id)?;
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        let fx = layer.anim_fx.get_or_insert_with(|| Box::new(LayerAnimFx::default()));
        let mask = fx.motion_mask.get_or_insert_with(AnimFxMask::full_motion);
        mask.sanitize();
        let channels = mask.surface.channels().max(1);
        let mut touched = Rect::EMPTY;
        for (cx, cy, dab) in clipped {
            stamp_dab(&mut mask.surface, channels, (cx, cy), dab, brush)?;
            touched = touched.union(&dab);
        }
        fx.sanitize();
        Ok(json!({
            "layer": id.0,
            "mode": mode_str,
            "dabs": dab_count,
            "touchedBounds": [touched.x0, touched.y0, touched.x1, touched.y1],
            "hasMotionMask": true,
        }))
    })
}

// ---------- command 5: animation.fx.mask.edit ----------

#[derive(Clone, Copy, PartialEq, Eq)]
enum MaskEditOp {
    PinAll,
    MoveAll,
    Invert,
    Clear,
    FromSelection,
}

fn parse_mask_edit_op(cmd: &str, obj: &Map<String, Value>) -> Result<Option<MaskEditOp>> {
    match obj.get("op") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => match s.as_str() {
            "pinAll" => Ok(Some(MaskEditOp::PinAll)),
            "moveAll" => Ok(Some(MaskEditOp::MoveAll)),
            "invert" => Ok(Some(MaskEditOp::Invert)),
            "clear" => Ok(Some(MaskEditOp::Clear)),
            "fromSelection" => Ok(Some(MaskEditOp::FromSelection)),
            _ => Err(bad(cmd, format!("unknown `op` {s:?} (pinAll|moveAll|invert|clear|fromSelection)"))),
        },
        Some(v) => Err(bad(cmd, format!("`op` must be a string or null, got {v}"))),
    }
}

fn mask_surface_from_selection(selection: &Surface, bounds: Rect, pin_selection: bool) -> Result<Surface> {
    let outside = if pin_selection { 1.0f32 } else { 0.0f32 };
    let mut surface = Surface::with_default(PixelFormat::GRAY8, &[outside]);
    if bounds.is_empty() {
        return Ok(surface);
    }
    let sel_channels = selection.channels().max(1);
    let default_empty = selection.default_pixel().first().copied().unwrap_or(0.0) <= 0.0;
    let mut y = bounds.y0;
    while y < bounds.y1 {
        let y1 = y.saturating_add(MASK_BAND_ROWS).min(bounds.y1);
        let band = Rect::new(bounds.x0, y, bounds.x1, y1);
        y = y1;
        if default_empty && !selection.has_tiles_in(band) {
            continue;
        }
        let src = selection.try_read_region(band)?;
        let px_count = (band.width() as usize).saturating_mul(band.height() as usize);
        let mut dst = Vec::new();
        dst.try_reserve_exact(px_count)
            .map_err(|_| photocraft_raster::AllocationError::NotEnoughMemory { bytes: px_count.saturating_mul(std::mem::size_of::<f32>()) })?;
        dst.resize(px_count, outside);
        for (i, slot) in dst.iter_mut().enumerate() {
            let a = src.get(i.saturating_mul(sel_channels)).copied().unwrap_or(0.0).clamp(0.0, 1.0);
            *slot = if pin_selection { 1.0 - a } else { a };
        }
        surface.try_write_region(band, &dst)?;
    }
    Ok(surface)
}

fn mask_edit_reply(id: LayerId, mask: Option<&AnimFxMask>) -> Value {
    match mask {
        Some(m) => json!({
            "layer": id.0,
            "hasMotionMask": true,
            "enabled": m.enabled,
            "invert": m.invert,
            "featherPx": m.feather_px,
            "matteLayer": m.matte_layer.map(|lid| lid.0),
            "mattePinsMotion": m.matte_pins_motion,
        }),
        None => json!({
            "layer": id.0,
            "hasMotionMask": false,
            "enabled": false,
            "invert": false,
            "featherPx": 0.0,
            "matteLayer": Value::Null,
            "mattePinsMotion": true,
        }),
    }
}

fn fx_mask_edit(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.fx.mask.edit";
    let obj = object_param(cmd, p)?;
    let op = parse_mask_edit_op(cmd, obj)?;
    let pin_selection = opt_bool(cmd, obj, "pinSelection")?.unwrap_or(true);
    let enabled = opt_bool(cmd, obj, "enabled")?;
    let invert_flag = if obj.contains_key("invertFlag") { opt_bool(cmd, obj, "invertFlag")? } else { opt_bool(cmd, obj, "invert")? };
    let feather_px = opt_f32(cmd, obj, "featherPx", 0.0, MAX_MASK_FEATHER_PX)?;
    let matte_layer = opt_layer_id(cmd, obj, "matteLayer")?;
    let matte_pins_motion = opt_bool(cmd, obj, "mattePinsMotion")?;
    if op.is_none()
        && enabled.is_none()
        && invert_flag.is_none()
        && feather_px.is_none()
        && matte_layer.is_none()
        && matte_pins_motion.is_none()
    {
        return Err(bad(cmd, "expected at least one of `op`, `enabled`, `invertFlag`, `featherPx`, `matteLayer`, or `mattePinsMotion`"));
    }
    let id = layer_param(s, p)?;
    {
        let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
        ensure_fx_layer_unlocked(doc, id)?;
        if let Some(Some(rid)) = matte_layer {
            validate_ref_layer(cmd, doc, id, rid)?;
        }
        if op == Some(MaskEditOp::FromSelection) && doc.selection.is_none() {
            return Err(bad(cmd, "no active selection"));
        }
        let existing = doc.layer(id).and_then(|l| l.anim_fx.as_deref()).and_then(|fx| fx.motion_mask.as_ref());
        if op == Some(MaskEditOp::Clear) && existing.is_none() {
            return Ok(mask_edit_reply(id, None));
        }
        if op.is_none()
            && let Some(m) = existing
            && enabled.is_none_or(|v| v == m.enabled)
            && invert_flag.is_none_or(|v| v == m.invert)
            && feather_px.is_none_or(|v| v.to_bits() == m.feather_px.to_bits())
            && matte_layer.is_none_or(|v| v == m.matte_layer)
            && matte_pins_motion.is_none_or(|v| v == m.matte_pins_motion)
        {
            return Ok(mask_edit_reply(id, Some(m)));
        }
    }

    s.edit("Edit Anim FX Motion Mask", move |doc, _| {
        ensure_fx_layer_unlocked(doc, id)?;
        if let Some(Some(rid)) = matte_layer {
            validate_ref_layer(cmd, doc, id, rid)?;
        }
        let built_selection = if op == Some(MaskEditOp::FromSelection) {
            let sel = doc.selection.as_ref().ok_or_else(|| bad(cmd, "no active selection"))?;
            Some(mask_surface_from_selection(sel, doc.bounds(), pin_selection)?)
        } else {
            None
        };
        let layer = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        let fx = layer.anim_fx.get_or_insert_with(|| Box::new(LayerAnimFx::default()));
        match op {
            // Repaint only the surface so `matte_layer`, `matte_pins_motion`, `feather_px`, `invert` and `enabled` survive.
            Some(MaskEditOp::PinAll) => {
                let surface = AnimFxMask::pinned_all().surface;
                fx.motion_mask.get_or_insert_with(AnimFxMask::pinned_all).surface = surface;
            }
            Some(MaskEditOp::MoveAll) => {
                let surface = AnimFxMask::full_motion().surface;
                fx.motion_mask.get_or_insert_with(AnimFxMask::full_motion).surface = surface;
            }
            Some(MaskEditOp::Clear) => fx.motion_mask = None,
            Some(MaskEditOp::Invert) => {
                let mask = fx.motion_mask.get_or_insert_with(AnimFxMask::full_motion);
                mask.sanitize();
                mask.surface.map_color(|v| (1.0 - v).clamp(0.0, 1.0));
            }
            Some(MaskEditOp::FromSelection) => {
                if let Some(surface) = built_selection {
                    fx.motion_mask.get_or_insert_with(AnimFxMask::full_motion).surface = surface;
                }
            }
            None => {
                if fx.motion_mask.is_none() {
                    fx.motion_mask = Some(AnimFxMask::full_motion());
                }
            }
        }
        if let Some(mask) = &mut fx.motion_mask {
            if let Some(v) = enabled {
                mask.enabled = v;
            }
            if let Some(v) = invert_flag {
                mask.invert = v;
            }
            if let Some(v) = feather_px {
                mask.feather_px = v;
            }
            if let Some(v) = matte_layer {
                mask.matte_layer = v;
            }
            if let Some(v) = matte_pins_motion {
                mask.matte_pins_motion = v;
            }
        }
        fx.sanitize();
        Ok(mask_edit_reply(id, fx.motion_mask.as_ref()))
    })
}

// ---------- command 6: animation.fx.frame.setEnabled ----------

#[derive(Clone, Copy)]
enum FrameFxMode {
    Toggle,
    Set(bool),
    Clear,
}

fn parse_frame_fx_mode(cmd: &str, obj: Option<&Map<String, Value>>) -> Result<FrameFxMode> {
    match obj.and_then(|m| m.get("enabled")) {
        None => Ok(FrameFxMode::Toggle),
        Some(Value::Null) => Ok(FrameFxMode::Clear),
        Some(Value::Bool(b)) => Ok(FrameFxMode::Set(*b)),
        Some(v) => Err(bad(cmd, format!("`enabled` must be a boolean or null, got {v}"))),
    }
}

fn validate_video_targets(cmd: &str, doc: &Document, targets: &LayerFrameTargets) -> Result<()> {
    for (lid, frames) in targets {
        ensure_fx_layer_unlocked(doc, *lid)?;
        let layer = doc.layer(*lid).ok_or(EngineError::NoLayer(*lid))?;
        let v = layer.video.as_ref().ok_or_else(|| bad(cmd, format!("layer {} is not an animation layer", lid.0)))?;
        for &f in frames {
            if f >= v.len() {
                return Err(bad(cmd, format!("frame {f} is outside layer {}'s {} frames", lid.0, v.len())));
            }
        }
    }
    Ok(())
}

fn compute_frame_fx_desired(doc: &Document, targets: &LayerFrameTargets, mode: FrameFxMode) -> Option<bool> {
    match mode {
        FrameFxMode::Set(b) => Some(b),
        FrameFxMode::Clear => None,
        FrameFxMode::Toggle => {
            let all_disabled = targets
                .iter()
                .all(|(lid, frames)| doc.layer(*lid).is_some_and(|layer| frames.iter().all(|&f| !doc.props_at(layer, f).fx_enabled)));
            Some(all_disabled)
        }
    }
}

fn frame_fx_is_noop(doc: &Document, targets: &LayerFrameTargets, desired: Option<bool>) -> bool {
    targets.iter().all(|(lid, frames)| {
        doc.layer(*lid)
            .and_then(|l| l.video.as_ref())
            .is_some_and(|v| frames.iter().all(|&f| v.overrides.at(f).and_then(|o| o.fx_enabled) == desired))
    })
}

fn fx_frame_set_enabled(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.fx.frame.setEnabled";
    let obj = opt_root_object(cmd, p)?;
    let mode = parse_frame_fx_mode(cmd, obj)?;
    let requested_frame = opt_frame_param(cmd, obj)?;
    let fallback_layer = if p.get("targets").is_some_and(|v| !v.is_null()) { LayerId(0) } else { layer_param(s, p)? };

    let targets: LayerFrameTargets = {
        let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
        let cur = requested_frame.unwrap_or_else(|| doc.timeline.as_ref().map_or(0, |t| t.current));
        let targets = match resolve_multi_targets(cmd, p, fallback_layer)? {
            Some(t) => t,
            None => vec![(fallback_layer, vec![cur])],
        };
        validate_video_targets(cmd, doc, &targets)?;
        let desired = compute_frame_fx_desired(doc, &targets, mode);
        if frame_fx_is_noop(doc, &targets, desired) {
            return Ok(json!({ "updated": 0, "enabled": desired }));
        }
        targets
    };

    s.edit("Set Frame Anim FX Override", move |doc, _| {
        validate_video_targets(cmd, doc, &targets)?;
        store(doc);
        let desired = compute_frame_fx_desired(doc, &targets, mode);
        let mut updated = 0usize;
        for (lid, frames) in &targets {
            let v = doc.layer_mut(*lid).and_then(|l| l.video.as_mut()).ok_or_else(|| bad(cmd, format!("layer {} is not an animation layer", lid.0)))?;
            for &f in frames {
                let mut ov = v.overrides.at(f).cloned().unwrap_or_else(FrameOverride::default);
                ov.fx_enabled = desired;
                v.overrides.set(f, ov);
                updated += 1;
            }
            v.touch();
        }
        sync(doc);
        Ok(json!({ "updated": updated, "enabled": desired }))
    })
}

// ---------- command 7: animation.fx.setEnabled ----------

#[derive(Clone, Copy, PartialEq, Eq)]
enum FxEnableScope {
    Layer,
    AllLayers,
}

#[derive(Clone, Copy)]
struct FxSetEnabledOpts {
    enabled: bool,
    clear_frame: Option<usize>,
    clear_all_overrides: bool,
    reset_timing_range: bool,
}

fn req_bool(cmd: &str, obj: &Map<String, Value>, key: &str) -> Result<bool> {
    match obj.get(key) {
        Some(Value::Bool(b)) => Ok(*b),
        Some(v) => Err(bad(cmd, format!("`{key}` must be a boolean, got {v}"))),
        None => Err(bad(cmd, format!("missing required boolean `{key}`"))),
    }
}

fn parse_enable_scope(cmd: &str, obj: &Map<String, Value>) -> Result<FxEnableScope> {
    match obj.get("scope") {
        None => Ok(FxEnableScope::Layer),
        Some(Value::String(s)) if s == "layer" => Ok(FxEnableScope::Layer),
        Some(Value::String(s)) if s == "allLayers" => Ok(FxEnableScope::AllLayers),
        Some(v) => Err(bad(cmd, format!("`scope` must be \"layer\" or \"allLayers\", got {v}"))),
    }
}

fn opt_clear_frame(cmd: &str, obj: &Map<String, Value>) -> Result<Option<usize>> {
    let Some(v) = obj.get("clearFrame") else { return Ok(None) };
    if v.is_null() {
        return Ok(None);
    }
    v.as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .filter(|n| *n <= MAX_DURATION)
        .map(Some)
        .ok_or_else(|| bad(cmd, format!("`clearFrame` must be an integer in 0..={MAX_DURATION}, got {v}")))
}

fn collect_fx_layer_ids_in_tree(layers: &[Layer], depth: usize, out: &mut Vec<LayerId>) {
    if depth > MAX_GROUP_DEPTH {
        return;
    }
    for layer in layers {
        if layer.anim_fx.as_deref().is_some_and(LayerAnimFx::has_any_effect) {
            out.push(layer.id);
        }
        if let LayerContent::Group(g) = &layer.content {
            collect_fx_layer_ids_in_tree(&g.children, depth + 1, out);
        }
    }
}

fn layer_overrides_would_change(layer: &Layer, opts: FxSetEnabledOpts) -> bool {
    let Some(v) = layer.video.as_ref() else { return false };
    if opts.clear_all_overrides {
        return v.overrides.frames.values().any(|o| o.fx_enabled.is_some());
    }
    opts.clear_frame
        .is_some_and(|f| v.overrides.at(f).and_then(|o| o.fx_enabled) == Some(!opts.enabled))
}

fn layer_fx_would_change(layer: &Layer, opts: FxSetEnabledOpts) -> bool {
    let Some(fx) = layer.anim_fx.as_deref() else { return false };
    if fx.enabled != opts.enabled {
        return true;
    }
    if opts.reset_timing_range && (fx.timing.start_frame != 0 || fx.timing.end_frame.is_some()) {
        return true;
    }
    layer_overrides_would_change(layer, opts)
}

fn clear_layer_fx_overrides(layer: &mut Layer, opts: FxSetEnabledOpts) -> bool {
    let Some(v) = layer.video.as_mut() else { return false };
    let mut changed = false;
    if opts.clear_all_overrides {
        let keys: Vec<usize> = v
            .overrides
            .frames
            .iter()
            .filter_map(|(&k, o)| o.fx_enabled.is_some().then_some(k as usize))
            .collect();
        for f in keys {
            if let Some(mut ov) = v.overrides.at(f).cloned() {
                ov.fx_enabled = None;
                v.overrides.set(f, ov);
                changed = true;
            }
        }
    } else if let Some(f) = opts.clear_frame
        && let Some(mut ov) = v.overrides.at(f).cloned()
        && ov.fx_enabled == Some(!opts.enabled)
    {
        ov.fx_enabled = None;
        v.overrides.set(f, ov);
        changed = true;
    }
    if changed {
        v.touch();
    }
    changed
}

fn apply_fx_enabled_to_layer(layer: &mut Layer, opts: FxSetEnabledOpts) -> bool {
    if !layer_fx_would_change(layer, opts) {
        return false;
    }
    if let Some(fx) = layer.anim_fx.as_deref_mut() {
        fx.enabled = opts.enabled;
        if opts.reset_timing_range {
            fx.timing.start_frame = 0;
            fx.timing.end_frame = None;
        }
        fx.sanitize();
    }
    let _ = clear_layer_fx_overrides(layer, opts);
    true
}

fn resolve_fx_enable_targets(
    s: &Session,
    p: &Value,
    scope: FxEnableScope,
) -> Result<(Vec<LayerId>, usize)> {
    let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
    match scope {
        FxEnableScope::Layer => {
            let id = layer_param(s, p)?;
            ensure_fx_layer_unlocked(doc, id)?;
            let has_fx = doc.layer(id).and_then(|l| l.anim_fx.as_deref()).is_some_and(LayerAnimFx::has_any_effect);
            Ok((if has_fx { vec![id] } else { Vec::new() }, 0))
        }
        FxEnableScope::AllLayers => {
            let mut all_ids = Vec::new();
            collect_fx_layer_ids_in_tree(&doc.layers, 0, &mut all_ids);
            let mut unlocked = Vec::with_capacity(all_ids.len());
            let mut skipped_locked = 0usize;
            for id in all_ids {
                let locks = doc.effective_locks(id);
                if locks.all || locks.pixels {
                    skipped_locked += 1;
                } else {
                    unlocked.push(id);
                }
            }
            Ok((unlocked, skipped_locked))
        }
    }
}

fn fx_set_enabled(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.fx.setEnabled";
    let obj = object_param(cmd, p)?;
    let opts = FxSetEnabledOpts {
        enabled: req_bool(cmd, obj, "enabled")?,
        clear_frame: opt_clear_frame(cmd, obj)?,
        clear_all_overrides: opt_bool(cmd, obj, "clearAllOverrides")?.unwrap_or(false),
        reset_timing_range: opt_bool(cmd, obj, "resetTimingRange")?.unwrap_or(false),
    };
    let scope = parse_enable_scope(cmd, obj)?;
    let (targets, skipped_locked) = resolve_fx_enable_targets(s, p, scope)?;
    {
        let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
        let would_change = targets.iter().any(|&id| doc.layer(id).is_some_and(|l| layer_fx_would_change(l, opts)));
        if !would_change {
            return Ok(json!({ "updated": 0, "skippedLocked": skipped_locked, "enabled": opts.enabled }));
        }
    }

    s.edit("Set Anim FX Enabled", move |doc, _| {
        if scope == FxEnableScope::Layer {
            for &id in &targets {
                ensure_fx_layer_unlocked(doc, id)?;
            }
        }
        let touches_video = targets
            .iter()
            .any(|&id| doc.layer(id).is_some_and(|l| layer_overrides_would_change(l, opts)));
        if touches_video {
            store(doc);
        }
        let mut updated = 0usize;
        for &id in &targets {
            if let Some(layer) = doc.layer_mut(id)
                && apply_fx_enabled_to_layer(layer, opts)
            {
                updated += 1;
            }
        }
        if touches_video {
            sync(doc);
        }
        Ok(json!({ "updated": updated, "skippedLocked": skipped_locked, "enabled": opts.enabled }))
    })
}

// ---------- command 8: animation.fx.get ----------

fn fx_get(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "animation.fx.get";
    let obj = opt_root_object(cmd, p)?;
    let id = layer_param(s, p)?;
    let requested_frame = opt_frame_param(cmd, obj)?;
    let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
    let layer = doc.layer(id).ok_or(EngineError::NoLayer(id))?;
    let frame = requested_frame.unwrap_or_else(|| doc.timeline.as_ref().map_or(0, |t| t.current));
    let fps = doc.timeline.as_ref().map_or(24.0, |t| t.fps);
    let scene_duration = doc.timeline.as_ref().map_or(24, |t| t.duration.max(1));
    let effective_fx_enabled = doc.props_at(layer, frame).fx_enabled;

    let Some(fx) = layer.anim_fx.as_deref() else {
        return Ok(json!({
            "layer": id.0,
            "hasAnimFx": false,
            "animFx": Value::Null,
            "hasMotionMask": false,
            "motionMaskMeta": Value::Null,
            "frame": frame,
            "effectiveFxEnabled": effective_fx_enabled,
            "phase": 0.0f32,
            "envelope": 0.0f32,
        }));
    };

    let timeline_step = doc.timeline.as_ref().map_or(1, |t| t.step.max(1));
    let (phase, envelope) = fx.timing.eval_time_and_envelope_stepped(frame, fps, scene_duration, timeline_step);
    let mask_meta = fx.motion_mask.as_ref().map(|m| {
        json!({
            "enabled": m.enabled,
            "invert": m.invert,
            "featherPx": m.feather_px,
            "matteLayer": m.matte_layer.map(|lid| lid.0),
            "mattePinsMotion": m.matte_pins_motion,
        })
    });
    Ok(json!({
        "layer": id.0,
        "hasAnimFx": true,
        "animFx": {
            "enabled": fx.enabled,
            "active": fx.is_active(),
            "timing": fx.timing,
            "wave": fx.wave,
            "turbulence": fx.turbulence,
            "lightRays": fx.light_rays,
            "water": fx.water,
            "celShading": fx.cel_shading,
            "lineBoil": fx.line_boil,
            "drift": fx.drift,
        },
        "hasMotionMask": fx.motion_mask.is_some(),
        "motionMaskMeta": mask_meta,
        "frame": frame,
        "effectiveFxEnabled": effective_fx_enabled,
        "phase": phase,
        "envelope": envelope,
    }))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        CommandSpec {
            id: "animation.fx.set",
            label: "Set Anim FX",
            menu: &[],
            shortcut: None,
            params: r##"{"layer":id?,"enabled":bool?,"timing":{"speed":0..10?,"phaseOffset":-100..100?,"seamlessLoop":bool?,"loopFrames":0..100000?,"startFrame":0..1000000?,"endFrame":null|0..1000000?,"fadeInFrames":0..10000?,"fadeOutFrames":0..10000?,"stepFrames":0..500?}?,"wave":{"enabled":bool?,"amplitudePx":0..600?,"wavelengthPx":8..6000?,"frequencyHz":0..10?,"angleDeg":-360..360?,"swayBias":-3..3?,"anchorMode":"none|bottom|top|left|right|center"?,"anchorSoftness":0..1?,"syncCameraWind":bool?,"cameraWindResponse":0..3?}?,"turbulence":{"enabled":bool?,"strengthPx":0..600?,"scalePx":8..6000?,"speedHz":0..10?,"octaves":1..4?,"swirlAmount":-1..1?,"seed":u32?}?,"lightRays":{"enabled":bool?,"sourceX":-1..2?,"sourceY":-1..2?,"intensity":0..3?,"length":0.05..2?,"threshold":0..1?,"samples":8..64?,"shimmerAmount":0..1?,"shimmerSpeed":0..10?,"colorRgb":[r,g,b]?,"blendAdditive":bool?,"occluderLayer":id|null?,"occluderStrength":0..1?,"occluderInvert":bool?}?,"water":{"enabled":bool?,"horizonY":0..1?,"waveAmplitudePx":0..300?,"waveFrequency":1..80?,"perspectiveScale":0..4?,"speedHz":0..10?,"shimmerStrength":0..1?,"tintRgb":[r,g,b]?,"tintOpacity":0..1?,"reflectionOpacity":0..1?,"fadeDepth":0..1?}?,"celShading":{"enabled":bool?,"lightAngleDeg":-360..360?,"shadowWidthPx":0..350?,"shadowSoftness":0..1?,"shadowColorRgb":[r,g,b]?,"shadowOpacity":0..1?,"shadowMultiply":bool?,"rimEnabled":bool?,"rimWidthPx":0..150?,"rimSoftness":0..1?,"rimIntensity":0..2?,"rimColorRgb":[r,g,b]?,"rimAdditive":bool?,"preserveLineart":0..1?}?,"lineBoil":{"enabled":bool?,"amplitudePx":0..64?,"scalePx":4..200?,"holdFrames":0..500?,"loopSteps":0..64?,"seed":u32?}?,"drift":{"enabled":bool?,"speedXPxS":-16000..16000?,"speedYPxS":-16000..16000?,"wrapX":bool?,"wrapY":bool?}?,"motionMask":{"enabled":bool?,"invert":bool?,"featherPx":0..256?,"matteLayer":id|null?,"mattePinsMotion":bool?}?}"##,
            enabled: has_layer_target,
            run: fx_set,
            journal: true,
        },
        CommandSpec {
            id: "animation.fx.clear",
            label: "Clear Anim FX",
            menu: &[],
            shortcut: None,
            params: r##"{"layer":id?,"effect":"wave|turbulence|lightRays|water|celShading|lineBoil|drift|motionMask"|null?}"##,
            enabled: has_layer_target,
            run: fx_clear,
            journal: true,
        },
        CommandSpec {
            id: "animation.fx.applyPreset",
            label: "Apply Anim FX Preset",
            menu: &[],
            shortcut: None,
            params: r##"{"layer":id?,"preset":"gentleBreeze|strongWind|underwaterSwirl|sunbeams|lakeReflection|flagFlutter|animeCelDay|dramaticRim|lineBoil|heavyBoil|scrollingClouds","resetMask":bool=false}"##,
            enabled: has_layer_target,
            run: fx_apply_preset,
            journal: true,
        },
        CommandSpec {
            id: "animation.fx.mask.paint",
            label: "Paint Anim FX Motion Mask",
            menu: &[],
            shortcut: None,
            params: r##"{"layer":id?,"points":[[x,y],...],"mode":"pin|move"="pin","radius":1..1500=32,"hardness":0..1=0.5,"strength":0.01..1=1}"##,
            enabled: has_layer_target,
            run: fx_mask_paint,
            journal: true,
        },
        CommandSpec {
            id: "animation.fx.mask.edit",
            label: "Edit Anim FX Motion Mask",
            menu: &[],
            shortcut: None,
            params: r##"{"layer":id?,"op":"pinAll|moveAll|invert|clear|fromSelection"?,"pinSelection":bool=true,"enabled":bool?,"invertFlag":bool?,"featherPx":0..256?,"matteLayer":id|null?,"mattePinsMotion":bool?}"##,
            enabled: has_layer_target,
            run: fx_mask_edit,
            journal: true,
        },
        CommandSpec {
            id: "animation.fx.frame.setEnabled",
            label: "Set Frame Anim FX Override",
            menu: &[],
            shortcut: None,
            params: r##"{"layer":id?,"frame":usize?,"frames":[usize]?,"targets":[{"layer":id,"frames":[usize]}]?,"enabled":bool|null?}"##,
            enabled: has_video_target,
            run: fx_frame_set_enabled,
            journal: true,
        },
        CommandSpec {
            id: "animation.fx.setEnabled",
            label: "Set Anim FX Enabled",
            menu: &[],
            shortcut: None,
            params: r##"{"enabled":bool,"scope":"layer|allLayers"="layer","layer":id?,"clearFrame":usize?,"clearAllOverrides":bool=false,"resetTimingRange":bool=false}"##,
            enabled: has_doc,
            run: fx_set_enabled,
            journal: true,
        },
        CommandSpec {
            id: "animation.fx.get",
            label: "Get Anim FX",
            menu: &[],
            shortcut: None,
            params: r##"{"layer":id?,"frame":usize?}"##,
            enabled: has_layer_target,
            run: fx_get,
            journal: false,
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn new_doc_session(width: u32, height: u32) -> Session {
        let mut s = Session::new();
        s.execute("file.new", json!({ "width": width, "height": height })).unwrap();
        s
    }

    fn active_layer_id(s: &Session) -> LayerId {
        s.active().unwrap().active_layer.unwrap()
    }

    fn mask_sample(s: &Session, id: LayerId, x: i32, y: i32) -> f32 {
        let doc = &s.active().unwrap().doc;
        let mask = doc.layer(id).unwrap().anim_fx.as_deref().unwrap().motion_mask.as_ref().unwrap();
        mask.surface.try_read_region(Rect::from_xywh(x, y, 1, 1)).unwrap()[0]
    }

    fn assert_fx_set_and_get(s: &mut Session, bg_id: LayerId) {
        let res = s
            .execute(
                "animation.fx.set",
                json!({
                    "enabled": true,
                    "timing": { "speed": 1.0, "seamlessLoop": true, "loopFrames": 0, "startFrame": 5, "endFrame": 30, "fadeInFrames": 5, "fadeOutFrames": 5 },
                    "lightRays": { "enabled": true, "intensity": 2.5, "samples": 32 },
                    "motionMask": { "enabled": true, "featherPx": 6.0 }
                }),
            )
            .unwrap();
        assert_eq!(res["layer"], bg_id.0);
        assert_eq!(res["enabled"], true);
        assert_eq!(res["active"], true);
        assert_eq!(res["hasMotionMask"], true);

        let got = s.execute("animation.fx.get", json!({ "frame": 10 })).unwrap();
        assert_eq!(got["hasAnimFx"], true);
        assert_eq!(got["animFx"]["active"], true);
        assert_eq!(got["animFx"]["lightRays"]["intensity"], 2.5);
        assert_eq!(got["animFx"]["lightRays"]["samples"], 32);
        assert_eq!(got["hasMotionMask"], true);
        assert_eq!(got["motionMaskMeta"]["featherPx"], 6.0);
        assert_eq!(got["effectiveFxEnabled"], true);
        assert!((got["phase"].as_f64().unwrap() - 0.5).abs() < 1e-5);
        assert!((got["envelope"].as_f64().unwrap() - 1.0).abs() < 1e-5);

        let got_before_start = s.execute("animation.fx.get", json!({ "frame": 2 })).unwrap();
        assert_eq!(got_before_start["envelope"].as_f64().unwrap(), 0.0);

        s.execute("animation.fx.set", json!({ "timing": { "endFrame": null } })).unwrap();
        let after_null = s.execute("animation.fx.get", json!({ "frame": 35 })).unwrap();
        assert!(after_null["animFx"]["timing"]["endFrame"].is_null());
        assert!((after_null["envelope"].as_f64().unwrap() - 1.0).abs() < 1e-5);
    }

    fn assert_presets_and_clear_round_trip(s: &mut Session) {
        for preset in ["gentleBreeze", "sunbeams", "lakeReflection", "underwaterSwirl"] {
            let p_res = s.execute("animation.fx.applyPreset", json!({ "preset": preset })).unwrap();
            assert_eq!(p_res["preset"], preset);
            assert_eq!(p_res["active"], true);
            assert_eq!(p_res["hasMotionMask"], true);
        }
        let reset_res = s.execute("animation.fx.applyPreset", json!({ "preset": "gentleBreeze", "resetMask": true })).unwrap();
        assert_eq!(reset_res["hasMotionMask"], false);

        s.execute("animation.fx.set", json!({ "lightRays": { "enabled": true, "intensity": 1.2 } })).unwrap();
        let c1 = s.execute("animation.fx.clear", json!({ "effect": "wave" })).unwrap();
        assert_eq!(c1["cleared"], true);
        assert_eq!(c1["hasAnimFx"], true);
        let g1 = s.execute("animation.fx.get", json!({})).unwrap();
        assert_eq!(g1["animFx"]["wave"]["enabled"], false);
        assert_eq!(g1["animFx"]["lightRays"]["enabled"], true);

        let noop_wave = s.execute("animation.fx.clear", json!({ "effect": "wave" })).unwrap();
        assert_eq!(noop_wave["cleared"], false);

        let rev_before_full = s.active().unwrap().revision;
        let c_full = s.execute("animation.fx.clear", json!({})).unwrap();
        assert_eq!(c_full["cleared"], true);
        assert_eq!(c_full["hasAnimFx"], false);
        let rev_after_full = s.active().unwrap().revision;
        assert!(rev_after_full > rev_before_full);

        let c_noop = s.execute("animation.fx.clear", json!({})).unwrap();
        assert_eq!(c_noop["cleared"], false);
        assert_eq!(s.active().unwrap().revision, rev_after_full);

        assert_eq!(s.execute("edit.undo", json!({})).unwrap(), true);
        assert_eq!(s.execute("animation.fx.get", json!({})).unwrap()["hasAnimFx"], true);
        assert_eq!(s.execute("edit.redo", json!({})).unwrap(), true);
        assert_eq!(s.execute("animation.fx.get", json!({})).unwrap()["hasAnimFx"], false);
    }

    #[test]
    fn anim_fx_set_preset_clear_and_undo_redo_round_trip() {
        let mut s = new_doc_session(64, 64);
        s.execute("timeline.create", json!({ "duration": 40, "fps": 20.0 })).unwrap();
        let bg_id = active_layer_id(&s);
        assert_fx_set_and_get(&mut s, bg_id);
        assert_presets_and_clear_round_trip(&mut s);
    }

    #[test]
    fn anim_fx_mask_paint_and_edit_operations() {
        let mut s = new_doc_session(256, 256);
        let id = active_layer_id(&s);

        // Off-canvas stroke is a no-op with no undo step.
        let rev_before = s.active().unwrap().revision;
        let off = s
            .execute(
                "animation.fx.mask.paint",
                json!({ "points": [[-200.0, -200.0], [-180.0, -180.0]], "radius": 10.0 }),
            )
            .unwrap();
        assert_eq!(off["dabs"], 0);
        assert!(off["touchedBounds"].is_null());
        assert_eq!(s.active().unwrap().revision, rev_before);
        assert!(s.active().unwrap().doc.layer(id).unwrap().anim_fx.is_none());

        // Paint pin stroke in center; untouched pixels remain sparse (1.0).
        let pin_res = s
            .execute(
                "animation.fx.mask.paint",
                json!({ "points": [[32.0, 32.0]], "mode": "pin", "radius": 10.0, "hardness": 0.5, "strength": 1.0 }),
            )
            .unwrap();
        assert_eq!(pin_res["dabs"], 1);
        assert_eq!(pin_res["hasMotionMask"], true);
        assert!(mask_sample(&s, id, 32, 32) < 0.05, "center pinned to 0");
        let edge = mask_sample(&s, id, 39, 32);
        assert!(edge > 0.05 && edge < 0.95, "soft falloff at rim, got {edge}");
        assert!((mask_sample(&s, id, 220, 220) - 1.0).abs() < 1e-3, "far pixel untouched");
        let tile_count = s.active().unwrap().doc.layer(id).unwrap().anim_fx.as_deref().unwrap().motion_mask.as_ref().unwrap().surface.tile_count();
        assert!(tile_count <= 4, "sparse mask should not materialize full canvas, got {tile_count}");

        // Restore motion in "move" mode.
        s.execute(
            "animation.fx.mask.paint",
            json!({ "points": [[32.0, 32.0]], "mode": "move", "radius": 10.0, "hardness": 0.5, "strength": 1.0 }),
        )
        .unwrap();
        assert!(mask_sample(&s, id, 32, 32) > 0.95, "center restored to 1");

        // pinAll -> invert -> moveAll.
        s.execute("animation.fx.mask.edit", json!({ "op": "pinAll" })).unwrap();
        assert!(mask_sample(&s, id, 10, 10) < 0.05);
        s.execute("animation.fx.mask.edit", json!({ "op": "invert" })).unwrap();
        assert!(mask_sample(&s, id, 10, 10) > 0.95);
        s.execute("animation.fx.mask.edit", json!({ "op": "moveAll" })).unwrap();
        assert!(mask_sample(&s, id, 10, 10) > 0.95);

        // fromSelection with pinSelection: true and false after select.rect.
        s.execute("select.rect", json!({ "x": 16, "y": 16, "width": 32, "height": 32 })).unwrap();
        s.execute("animation.fx.mask.edit", json!({ "op": "fromSelection", "pinSelection": true })).unwrap();
        assert!(mask_sample(&s, id, 24, 24) < 0.05, "selected area pinned");
        assert!(mask_sample(&s, id, 4, 4) > 0.95, "outside selection moves");

        s.execute("animation.fx.mask.edit", json!({ "op": "fromSelection", "pinSelection": false })).unwrap();
        assert!(mask_sample(&s, id, 24, 24) > 0.95, "selected area moves");
        assert!(mask_sample(&s, id, 4, 4) < 0.05, "outside selection pinned");

        // featherPx + invertFlag, then clear, then 1-step Undo.
        let meta = s.execute("animation.fx.mask.edit", json!({ "featherPx": 12.0, "invertFlag": true })).unwrap();
        assert_eq!(meta["featherPx"], 12.0);
        assert_eq!(meta["invert"], true);

        let cleared = s.execute("animation.fx.mask.edit", json!({ "op": "clear" })).unwrap();
        assert_eq!(cleared["hasMotionMask"], false);

        assert_eq!(s.execute("edit.undo", json!({})).unwrap(), true);
        let restored = s.execute("animation.fx.get", json!({})).unwrap();
        assert_eq!(restored["hasMotionMask"], true);
        assert_eq!(restored["motionMaskMeta"]["featherPx"], 12.0);
        assert_eq!(restored["motionMaskMeta"]["invert"], true);
    }

    #[test]
    fn anim_fx_frame_override_set_clear_and_undo() {
        let mut s = new_doc_session(64, 64);
        s.execute("timeline.create", json!({ "duration": 6, "fps": 24.0 })).unwrap();
        s.execute("layer.videoLayers.newBlankVideoLayer", json!({})).unwrap();
        let vid_id = active_layer_id(&s);
        s.execute("animation.fx.set", json!({ "wave": { "enabled": true } })).unwrap();

        let fx_at = |s: &Session, f: usize| {
            let doc = &s.active().unwrap().doc;
            doc.props_at(doc.layer(vid_id).unwrap(), f).fx_enabled
        };
        assert!(fx_at(&s, 0) && fx_at(&s, 1) && fx_at(&s, 2));

        // Explicitly disable frame 1.
        let r1 = s.execute("animation.fx.frame.setEnabled", json!({ "frame": 1, "enabled": false })).unwrap();
        assert_eq!(r1["updated"], 1);
        assert_eq!(r1["enabled"], false);
        assert!(fx_at(&s, 0) && !fx_at(&s, 1) && fx_at(&s, 2));

        // Uniform batch toggle on mixed frames [0, 1, 2] -> all disabled.
        let r2 = s.execute("animation.fx.frame.setEnabled", json!({ "frames": [0, 1, 2] })).unwrap();
        assert_eq!(r2["enabled"], false);
        assert!(!fx_at(&s, 0) && !fx_at(&s, 1) && !fx_at(&s, 2));

        // Uniform batch toggle when all are disabled -> all enabled.
        let r3 = s.execute("animation.fx.frame.setEnabled", json!({ "frames": [0, 1, 2] })).unwrap();
        assert_eq!(r3["enabled"], true);
        assert!(fx_at(&s, 0) && fx_at(&s, 1) && fx_at(&s, 2));

        // Clear via enabled: null.
        let r4 = s.execute("animation.fx.frame.setEnabled", json!({ "frames": [0, 1, 2], "enabled": null })).unwrap();
        assert!(r4["enabled"].is_null());
        assert!(s.active().unwrap().doc.layer(vid_id).unwrap().video.as_ref().unwrap().overrides.is_empty());

        // 1-step Undo restores the explicit overrides.
        assert_eq!(s.execute("edit.undo", json!({})).unwrap(), true);
        let v = s.active().unwrap().doc.layer(vid_id).unwrap().video.as_ref().unwrap();
        assert_eq!(v.overrides.at(0).and_then(|o| o.fx_enabled), Some(true));
        assert_eq!(v.overrides.at(1).and_then(|o| o.fx_enabled), Some(true));
        assert_eq!(v.overrides.at(2).and_then(|o| o.fx_enabled), Some(true));
    }

    #[test]
    fn anim_fx_commands_reject_hostile_params_and_locked_layers() {
        let mut s = new_doc_session(64, 64);
        s.execute("timeline.create", json!({ "duration": 6, "fps": 24.0 })).unwrap();
        let bg_id = active_layer_id(&s);
        s.execute("layer.videoLayers.newBlankVideoLayer", json!({})).unwrap();
        let vid_id = active_layer_id(&s);

        let rev0 = s.active().unwrap().revision;
        for (cmd, params) in [
            ("animation.fx.set", json!({})),
            ("animation.fx.set", json!({ "wave": {} })),
            ("animation.fx.set", json!(42)),
            ("animation.fx.set", json!({ "wave": { "amplitudePx": -1.0 } })),
            ("animation.fx.set", json!({ "wave": { "amplitudePx": f32::NAN } })),
            ("animation.fx.set", json!({ "wave": { "amplitudePx": f32::INFINITY } })),
            ("animation.fx.set", json!({ "wave": { "amplitudePx": "NaN" } })),
            ("animation.fx.set", json!({ "wave": { "amplitudePx": 1e308 } })),
            ("animation.fx.set", json!({ "wave": { "anchorMode": "diagonal" } })),
            ("animation.fx.set", json!({ "lightRays": { "intensity": 3.5 } })),
            ("animation.fx.set", json!({ "lightRays": { "samples": 2 } })),
            ("animation.fx.set", json!({ "water": { "waveFrequency": 0.5 } })),
            ("animation.fx.clear", json!({ "effect": "smoke" })),
            ("animation.fx.applyPreset", json!({ "preset": "tornado" })),
            ("animation.fx.mask.paint", json!({ "points": [] })),
            ("animation.fx.mask.paint", json!({ "points": [[2_000_000.0, 0.0]] })),
            ("animation.fx.mask.paint", json!({ "points": [[10.0, 10.0]], "radius": 0.5 })),
            ("animation.fx.mask.paint", json!({ "points": [[10.0, 10.0]], "mode": "erase" })),
            ("animation.fx.mask.edit", json!({})),
            ("animation.fx.mask.edit", json!({ "op": "blurAll" })),
            ("animation.fx.mask.edit", json!({ "op": "fromSelection" })),
            ("animation.fx.frame.setEnabled", json!({ "layer": bg_id.0, "frame": 0, "enabled": false })),
            ("animation.fx.frame.setEnabled", json!({ "layer": vid_id.0, "frame": 999, "enabled": false })),
        ] {
            assert!(s.execute(cmd, params.clone()).is_err(), "{cmd} should reject {params}");
        }
        assert_eq!(s.active().unwrap().revision, rev0, "rejected calls must not mutate document");

        // Lock pixels on the video layer: all mutating Anim FX commands (including off-canvas mask.paint) must fail.
        s.execute("layer.setProps", json!({ "layer": vid_id.0, "locks": { "pixels": true } })).unwrap();
        let rev_locked = s.active().unwrap().revision;
        for (cmd, params) in [
            ("animation.fx.set", json!({ "layer": vid_id.0, "wave": { "enabled": true } })),
            ("animation.fx.applyPreset", json!({ "layer": vid_id.0, "preset": "gentleBreeze" })),
            ("animation.fx.clear", json!({ "layer": vid_id.0 })),
            ("animation.fx.mask.paint", json!({ "layer": vid_id.0, "points": [[-500.0, -500.0]], "radius": 8.0 })),
            ("animation.fx.mask.edit", json!({ "layer": vid_id.0, "op": "pinAll" })),
            ("animation.fx.frame.setEnabled", json!({ "layer": vid_id.0, "frame": 0, "enabled": false })),
        ] {
            assert!(s.execute(cmd, params.clone()).is_err(), "{cmd} should reject locked layer");
        }
        assert_eq!(s.active().unwrap().revision, rev_locked);
    }

    fn setup_set_enabled_test_scene() -> (Session, LayerId, LayerId, LayerId) {
        let mut s = new_doc_session(64, 64);
        s.execute("timeline.create", json!({ "duration": 24, "fps": 24.0 })).unwrap();

        // 1) ANIM layer with Wave FX and per-frame fx_enabled overrides on frames 1 & 2.
        s.execute("layer.videoLayers.newBlankVideoLayer", json!({})).unwrap();
        let anim_id = active_layer_id(&s);
        s.execute("animation.fx.set", json!({ "layer": anim_id.0, "wave": { "enabled": true } })).unwrap();
        s.execute("animation.fx.frame.setEnabled", json!({ "layer": anim_id.0, "frames": [1, 2], "enabled": false })).unwrap();

        // 2) STATIC layer inside a Group with Light Rays FX + custom timing range.
        let group_static_id = s
            .edit("Add Group With Static Layer", |doc, active| {
                let child = Layer::raster("Static In Group", doc.pixel_format());
                let cid = child.id;
                doc.layers.push(Layer::group("FX Group", vec![child]));
                *active = Some(cid);
                Ok(cid)
            })
            .unwrap();
        s.execute(
            "animation.fx.set",
            json!({
                "layer": group_static_id.0,
                "lightRays": { "enabled": true, "intensity": 1.1 },
                "timing": { "startFrame": 4, "endFrame": 10 }
            }),
        )
        .unwrap();

        // 3) Pixel-locked layer with Water FX.
        let locked_id = s
            .edit("Add Locked FX Layer", |doc, active| {
                let layer = Layer::raster("Locked Water", doc.pixel_format());
                let lid = layer.id;
                doc.layers.push(layer);
                *active = Some(lid);
                Ok(lid)
            })
            .unwrap();
        s.execute("animation.fx.set", json!({ "layer": locked_id.0, "water": { "enabled": true } })).unwrap();
        s.execute("layer.setProps", json!({ "layer": locked_id.0, "locks": { "pixels": true } })).unwrap();

        (s, anim_id, group_static_id, locked_id)
    }

    fn assert_set_enabled_layer_scope(s: &mut Session, anim_id: LayerId) {
        // scope: "layer" with enabled: true, clearFrame: 1 clears frame 1 override while preserving frame 2.
        let r1 = s
            .execute(
                "animation.fx.setEnabled",
                json!({ "enabled": true, "scope": "layer", "layer": anim_id.0, "clearFrame": 1 }),
            )
            .unwrap();
        assert_eq!(r1["updated"], 1);
        assert_eq!(r1["skippedLocked"], 0);
        assert_eq!(r1["enabled"], true);
        let v = s.active().unwrap().doc.layer(anim_id).unwrap().video.as_ref().unwrap();
        assert_eq!(v.overrides.at(1).and_then(|o| o.fx_enabled), None);
        assert_eq!(v.overrides.at(2).and_then(|o| o.fx_enabled), Some(false));

        // scope: "layer" with enabled: false, clearAllOverrides: true disables layer and removes all overrides in 1 Undo step.
        let r2 = s
            .execute(
                "animation.fx.setEnabled",
                json!({ "enabled": false, "scope": "layer", "layer": anim_id.0, "clearAllOverrides": true }),
            )
            .unwrap();
        assert_eq!(r2["updated"], 1);
        assert_eq!(r2["enabled"], false);
        let layer = s.active().unwrap().doc.layer(anim_id).unwrap();
        assert!(!layer.anim_fx.as_deref().unwrap().enabled);
        assert!(layer.video.as_ref().unwrap().overrides.is_empty());

        assert_eq!(s.execute("edit.undo", json!({})).unwrap(), true);
        let layer = s.active().unwrap().doc.layer(anim_id).unwrap();
        assert!(layer.anim_fx.as_deref().unwrap().enabled);
        assert_eq!(layer.video.as_ref().unwrap().overrides.at(2).and_then(|o| o.fx_enabled), Some(false));
    }

    fn assert_set_enabled_all_layers_and_timing(s: &mut Session, anim_id: LayerId, group_static_id: LayerId, locked_id: LayerId) {
        // scope: "allLayers" with enabled: false, clearAllOverrides: true disables both unlocked FX layers
        // (including nested group child), skips locked layer, and reverts all in 1 edit.undo.
        let r3 = s
            .execute(
                "animation.fx.setEnabled",
                json!({ "enabled": false, "scope": "allLayers", "clearAllOverrides": true }),
            )
            .unwrap();
        assert_eq!(r3["updated"], 2);
        assert_eq!(r3["skippedLocked"], 1);
        assert_eq!(r3["enabled"], false);
        let doc = &s.active().unwrap().doc;
        assert!(!doc.layer(anim_id).unwrap().anim_fx.as_deref().unwrap().enabled);
        assert!(doc.layer(anim_id).unwrap().video.as_ref().unwrap().overrides.is_empty());
        assert!(!doc.layer(group_static_id).unwrap().anim_fx.as_deref().unwrap().enabled);
        assert!(doc.layer(locked_id).unwrap().anim_fx.as_deref().unwrap().enabled);

        assert_eq!(s.execute("edit.undo", json!({})).unwrap(), true);
        let doc = &s.active().unwrap().doc;
        assert!(doc.layer(anim_id).unwrap().anim_fx.as_deref().unwrap().enabled);
        assert_eq!(doc.layer(anim_id).unwrap().video.as_ref().unwrap().overrides.at(2).and_then(|o| o.fx_enabled), Some(false));
        assert!(doc.layer(group_static_id).unwrap().anim_fx.as_deref().unwrap().enabled);

        // scope: "allLayers" with enabled: true, resetTimingRange: true restores start_frame == 0 and end_frame == None
        // on the static FX layer, and repeats as a 0-Undo no-op when already ON.
        let r4 = s
            .execute(
                "animation.fx.setEnabled",
                json!({ "enabled": true, "scope": "allLayers", "resetTimingRange": true }),
            )
            .unwrap();
        assert_eq!(r4["updated"], 1);
        assert_eq!(r4["skippedLocked"], 1);
        let timing = &s.active().unwrap().doc.layer(group_static_id).unwrap().anim_fx.as_deref().unwrap().timing;
        assert_eq!(timing.start_frame, 0);
        assert_eq!(timing.end_frame, None);

        let rev_after_reset = s.active().unwrap().revision;
        let r4_noop = s
            .execute(
                "animation.fx.setEnabled",
                json!({ "enabled": true, "scope": "allLayers", "resetTimingRange": true }),
            )
            .unwrap();
        assert_eq!(r4_noop["updated"], 0);
        assert_eq!(r4_noop["skippedLocked"], 1);
        assert_eq!(s.active().unwrap().revision, rev_after_reset);
    }

    fn assert_set_enabled_hostile_params(s: &mut Session) {
        let rev_before = s.active().unwrap().revision;
        for params in [
            json!({}),
            json!(123),
            json!({ "scope": "allLayers" }),
            json!({ "enabled": "yes" }),
            json!({ "enabled": true, "scope": "scene" }),
            json!({ "enabled": true, "clearFrame": 9_999_999 }),
            json!({ "enabled": true, "clearAllOverrides": "true" }),
            json!({ "enabled": true, "resetTimingRange": 1 }),
        ] {
            assert!(s.execute("animation.fx.setEnabled", params.clone()).is_err(), "must reject {params}");
        }
        assert_eq!(s.active().unwrap().revision, rev_before);
    }

    #[test]
    fn anim_fx_set_enabled_layer_and_all_layers_atomic_undo_and_override_clearing() {
        let (mut s, anim_id, group_static_id, locked_id) = setup_set_enabled_test_scene();
        assert_set_enabled_layer_scope(&mut s, anim_id);
        assert_set_enabled_all_layers_and_timing(&mut s, anim_id, group_static_id, locked_id);
        assert_set_enabled_hostile_params(&mut s);
    }

    #[test]
    fn mask_paint_on_transformed_layer_accepts_negative_rest_pose_dabs() {
        let mut s = new_doc_session(64, 64);
        s.execute("timeline.create", json!({ "duration": 6, "fps": 12.0 })).unwrap();
        let id = active_layer_id(&s);

        // Untransformed off-canvas stroke must remain a 0-dab no-op.
        let off = s
            .execute("animation.fx.mask.paint", json!({ "layer": id.0, "points": [[-20.0, 32.0]], "radius": 8.0, "hardness": 1.0 }))
            .unwrap();
        assert_eq!(off["dabs"], 0, "untransformed off-canvas stroke must stay 0-dab no-op");

        // Translate layer by PosX = +40 so rest-pose (-20, 32) maps to visible canvas (20, 32).
        s.execute("animation.motion.setKey", json!({ "layer": id.0, "frame": 0, "channel": "posX", "value": 40.0, "interp": "hold" }))
            .unwrap();
        let painted = s
            .execute(
                "animation.fx.mask.paint",
                json!({ "layer": id.0, "points": [[-20.0, 32.0]], "mode": "pin", "radius": 8.0, "hardness": 1.0, "strength": 1.0 }),
            )
            .unwrap();
        assert!(painted["dabs"].as_u64().unwrap_or(0) > 0, "transformed layer must accept negative rest-pose dabs, got {painted}");
        let val = mask_sample(&s, id, -20, 32);
        assert!(val < 0.1, "rest-pose (-20, 32) must be pinned < 0.1, got {val}");
    }

    #[test]
    fn anim_fx_cel_shading_set_presets_clear_and_hostile_rejection() {
        let mut s = new_doc_session(64, 64);
        s.execute("timeline.create", json!({ "duration": 24, "fps": 24.0 })).unwrap();
        let id = active_layer_id(&s);

        // 1) celShading patch in animation.fx.set and reply in animation.fx.get.
        let set_res = s
            .execute(
                "animation.fx.set",
                json!({
                    "layer": id.0,
                    "celShading": {
                        "enabled": true,
                        "lightAngleDeg": -45.0,
                        "shadowWidthPx": 22.0,
                        "shadowSoftness": 0.15,
                        "shadowColorRgb": [0.2, 0.25, 0.5],
                        "shadowOpacity": 0.6,
                        "shadowMultiply": false,
                        "rimEnabled": true,
                        "rimWidthPx": 7.0,
                        "rimSoftness": 0.2,
                        "rimIntensity": 1.3,
                        "rimColorRgb": [1.0, 0.9, 0.6],
                        "rimAdditive": false,
                        "preserveLineart": 0.92
                    }
                }),
            )
            .unwrap();
        assert_eq!(set_res["active"], true);

        let got = s.execute("animation.fx.get", json!({ "layer": id.0 })).unwrap();
        let cs = &got["animFx"]["celShading"];
        assert_eq!(cs["enabled"], true);
        assert_eq!(cs["lightAngleDeg"], 315.0);
        assert_eq!(cs["shadowWidthPx"], 22.0);
        assert_eq!(cs["shadowMultiply"], false);
        assert_eq!(cs["rimWidthPx"], 7.0);
        assert_eq!(cs["rimIntensity"], 1.3);
        assert_eq!(cs["rimAdditive"], false);
        assert!((cs["preserveLineart"].as_f64().unwrap() - 0.92).abs() < 1e-5);

        // 2) animeCelDay & dramaticRim presets.
        let p_day = s.execute("animation.fx.applyPreset", json!({ "layer": id.0, "preset": "animeCelDay" })).unwrap();
        assert_eq!(p_day["preset"], "animeCelDay");
        assert_eq!(p_day["active"], true);
        let g_day = s.execute("animation.fx.get", json!({ "layer": id.0 })).unwrap();
        assert_eq!(g_day["animFx"]["celShading"]["enabled"], true);
        assert_eq!(g_day["animFx"]["celShading"]["lightAngleDeg"], 225.0);
        assert_eq!(g_day["animFx"]["celShading"]["shadowWidthPx"], 16.0);

        let p_rim = s.execute("animation.fx.applyPreset", json!({ "layer": id.0, "preset": "dramaticRim" })).unwrap();
        assert_eq!(p_rim["preset"], "dramaticRim");
        assert_eq!(p_rim["active"], true);
        let g_rim = s.execute("animation.fx.get", json!({ "layer": id.0 })).unwrap();
        assert_eq!(g_rim["animFx"]["celShading"]["enabled"], true);
        assert_eq!(g_rim["animFx"]["celShading"]["lightAngleDeg"], 255.0);
        assert_eq!(g_rim["animFx"]["celShading"]["rimIntensity"], 1.25);

        // 3) Clear effect: "celShading" resets celShading only and supports 1-step Undo.
        let clr = s.execute("animation.fx.clear", json!({ "layer": id.0, "effect": "celShading" })).unwrap();
        assert_eq!(clr["cleared"], true);
        assert_eq!(clr["hasAnimFx"], true);
        let g_clr = s.execute("animation.fx.get", json!({ "layer": id.0 })).unwrap();
        assert_eq!(g_clr["animFx"]["celShading"]["enabled"], false);
        let clr_noop = s.execute("animation.fx.clear", json!({ "layer": id.0, "effect": "celShading" })).unwrap();
        assert_eq!(clr_noop["cleared"], false);

        assert_eq!(s.execute("edit.undo", json!({})).unwrap(), true);
        let g_undone = s.execute("animation.fx.get", json!({ "layer": id.0 })).unwrap();
        assert_eq!(g_undone["animFx"]["celShading"]["enabled"], true);
        assert_eq!(g_undone["animFx"]["celShading"]["lightAngleDeg"], 255.0);

        // 4) Hostile / out-of-range / NaN celShading params are rejected without mutating revision.
        let rev0 = s.active().unwrap().revision;
        for params in [
            json!({ "celShading": {} }),
            json!({ "celShading": { "lightAngleDeg": 500.0 } }),
            json!({ "celShading": { "lightAngleDeg": -500.0 } }),
            json!({ "celShading": { "shadowWidthPx": -1.0 } }),
            json!({ "celShading": { "shadowWidthPx": 400.0 } }),
            json!({ "celShading": { "shadowSoftness": 1.5 } }),
            json!({ "celShading": { "shadowOpacity": f32::NAN } }),
            json!({ "celShading": { "shadowColorRgb": [1.5, 0.0, 0.0] } }),
            json!({ "celShading": { "rimWidthPx": 200.0 } }),
            json!({ "celShading": { "rimIntensity": 3.0 } }),
            json!({ "celShading": { "rimIntensity": f32::INFINITY } }),
            json!({ "celShading": { "rimColorRgb": [0.5, 0.5] } }),
            json!({ "celShading": { "preserveLineart": -0.1 } }),
        ] {
            assert!(s.execute("animation.fx.set", params.clone()).is_err(), "celShading must reject {params}");
        }
        assert_eq!(s.active().unwrap().revision, rev0, "rejected celShading calls must not mutate document");
    }

    fn assert_line_boil_and_drift_set_get(s: &mut Session, id: LayerId) {
        let set_res = s
            .execute(
                "animation.fx.set",
                json!({
                    "layer": id.0,
                    "lineBoil": { "enabled": true, "amplitudePx": 3.5, "scalePx": 20.0, "holdFrames": 3, "loopSteps": 4, "seed": 11 },
                    "drift": { "enabled": true, "speedXPxS": 120.0, "speedYPxS": -30.0, "wrapX": true, "wrapY": true }
                }),
            )
            .unwrap();
        assert_eq!(set_res["active"], true);

        let got = s.execute("animation.fx.get", json!({ "layer": id.0 })).unwrap();
        let lb = &got["animFx"]["lineBoil"];
        assert_eq!(
            (lb["enabled"].as_bool(), lb["amplitudePx"].as_f64(), lb["scalePx"].as_f64(), lb["holdFrames"].as_u64(), lb["loopSteps"].as_u64(), lb["seed"].as_u64()),
            (Some(true), Some(3.5), Some(20.0), Some(3), Some(4), Some(11))
        );
        let dr = &got["animFx"]["drift"];
        assert_eq!(
            (dr["enabled"].as_bool(), dr["speedXPxS"].as_f64(), dr["speedYPxS"].as_f64(), dr["wrapX"].as_bool(), dr["wrapY"].as_bool()),
            (Some(true), Some(120.0), Some(-30.0), Some(true), Some(true))
        );
    }

    fn assert_line_boil_and_drift_presets_and_clear(s: &mut Session, id: LayerId) {
        let p_boil = s.execute("animation.fx.applyPreset", json!({ "layer": id.0, "preset": "lineBoil" })).unwrap();
        assert_eq!((p_boil["preset"].as_str(), p_boil["active"].as_bool()), (Some("lineBoil"), Some(true)));
        let g_boil = s.execute("animation.fx.get", json!({ "layer": id.0 })).unwrap();
        assert_eq!(
            (
                g_boil["animFx"]["lineBoil"]["enabled"].as_bool(),
                g_boil["animFx"]["lineBoil"]["amplitudePx"].as_f64(),
                g_boil["animFx"]["lineBoil"]["holdFrames"].as_u64(),
                g_boil["animFx"]["lineBoil"]["loopSteps"].as_u64(),
                g_boil["animFx"]["drift"]["enabled"].as_bool(),
            ),
            (Some(true), Some(2.0), Some(2), Some(3), Some(false))
        );

        let p_heavy = s.execute("animation.fx.applyPreset", json!({ "layer": id.0, "preset": "heavyBoil" })).unwrap();
        assert_eq!(p_heavy["preset"], "heavyBoil");
        let g_heavy = s.execute("animation.fx.get", json!({ "layer": id.0 })).unwrap();
        assert_eq!(
            (
                g_heavy["animFx"]["lineBoil"]["amplitudePx"].as_f64(),
                g_heavy["animFx"]["lineBoil"]["scalePx"].as_f64(),
                g_heavy["animFx"]["lineBoil"]["loopSteps"].as_u64(),
                g_heavy["animFx"]["lineBoil"]["seed"].as_u64(),
            ),
            (Some(4.5), Some(18.0), Some(4), Some(7))
        );

        let p_clouds = s.execute("animation.fx.applyPreset", json!({ "layer": id.0, "preset": "scrollingClouds" })).unwrap();
        assert_eq!(p_clouds["preset"], "scrollingClouds");
        let g_clouds = s.execute("animation.fx.get", json!({ "layer": id.0 })).unwrap();
        assert_eq!(
            (
                g_clouds["animFx"]["drift"]["enabled"].as_bool(),
                g_clouds["animFx"]["drift"]["speedXPxS"].as_f64(),
                g_clouds["animFx"]["drift"]["wrapX"].as_bool(),
                g_clouds["animFx"]["drift"]["wrapY"].as_bool(),
                g_clouds["animFx"]["timing"]["seamlessLoop"].as_bool(),
            ),
            (Some(true), Some(45.0), Some(true), Some(false), Some(true))
        );

        s.execute("animation.fx.set", json!({ "layer": id.0, "lineBoil": { "enabled": true, "amplitudePx": 5.0 } })).unwrap();
        assert_eq!(s.execute("animation.fx.clear", json!({ "layer": id.0, "effect": "lineBoil" })).unwrap()["cleared"], true);
        let after_clr_boil = s.execute("animation.fx.get", json!({ "layer": id.0 })).unwrap();
        assert_eq!(
            (after_clr_boil["animFx"]["lineBoil"]["enabled"].as_bool(), after_clr_boil["animFx"]["drift"]["enabled"].as_bool()),
            (Some(false), Some(true))
        );
        assert_eq!(s.execute("animation.fx.clear", json!({ "layer": id.0, "effect": "lineBoil" })).unwrap()["cleared"], false);
        assert_eq!(s.execute("edit.undo", json!({})).unwrap(), true);
        assert_eq!(s.execute("animation.fx.get", json!({ "layer": id.0 })).unwrap()["animFx"]["lineBoil"]["enabled"], true);

        assert_eq!(s.execute("animation.fx.clear", json!({ "layer": id.0, "effect": "drift" })).unwrap()["cleared"], true);
        assert_eq!(s.execute("animation.fx.get", json!({ "layer": id.0 })).unwrap()["animFx"]["drift"]["enabled"], false);
        assert_eq!(s.execute("animation.fx.clear", json!({ "layer": id.0, "effect": "drift" })).unwrap()["cleared"], false);
        assert_eq!(s.execute("edit.undo", json!({})).unwrap(), true);
        assert_eq!(s.execute("animation.fx.get", json!({ "layer": id.0 })).unwrap()["animFx"]["drift"]["enabled"], true);
    }

    fn assert_line_boil_and_drift_hostile_rejection(s: &mut Session) {
        let rev0 = s.active().unwrap().revision;
        for params in [
            json!({ "lineBoil": {} }),
            json!({ "lineBoil": { "amplitudePx": -0.5 } }),
            json!({ "lineBoil": { "amplitudePx": 64.5 } }),
            json!({ "lineBoil": { "amplitudePx": f32::NAN } }),
            json!({ "lineBoil": { "scalePx": 3.0 } }),
            json!({ "lineBoil": { "scalePx": 250.0 } }),
            json!({ "lineBoil": { "holdFrames": 501 } }),
            json!({ "lineBoil": { "holdFrames": -1 } }),
            json!({ "lineBoil": { "loopSteps": 65 } }),
            json!({ "lineBoil": { "seed": -1 } }),
            json!({ "drift": {} }),
            json!({ "drift": { "speedXPxS": 16_001.0 } }),
            json!({ "drift": { "speedXPxS": -16_001.0 } }),
            json!({ "drift": { "speedYPxS": f32::INFINITY } }),
            json!({ "drift": { "speedYPxS": f32::NAN } }),
            json!({ "drift": { "wrapX": "yes" } }),
            json!({ "drift": { "wrapY": 1 } }),
        ] {
            assert!(s.execute("animation.fx.set", params.clone()).is_err(), "must reject {params}");
        }
        assert_eq!(s.active().unwrap().revision, rev0, "rejected lineBoil/drift calls must not mutate document");
    }

    #[test]
    fn anim_fx_line_boil_and_drift_set_presets_clear_undo_and_hostile_rejection() {
        let mut s = new_doc_session(64, 64);
        s.execute("timeline.create", json!({ "duration": 24, "fps": 24.0 })).unwrap();
        let id = active_layer_id(&s);
        assert_line_boil_and_drift_set_get(&mut s, id);
        assert_line_boil_and_drift_presets_and_clear(&mut s, id);
        assert_line_boil_and_drift_hostile_rejection(&mut s);
    }

    #[test]
    fn anim_fx_step_camera_wind_matte_and_occluder_commands_and_hostile_rejection() {
        let mut s = new_doc_session(64, 64);
        s.execute("timeline.create", json!({ "duration": 24, "fps": 24.0 })).unwrap();
        let ref_id = s
            .edit("Add Matte/Occluder Ref Layer", |doc, active| {
                let l = Layer::raster("MatteRef", doc.pixel_format());
                let lid = l.id;
                doc.layers.push(l);
                *active = Some(lid);
                Ok(lid)
            })
            .unwrap();
        let hero_id = s
            .edit("Add Hero Layer", |doc, active| {
                let l = Layer::raster("Hero", doc.pixel_format());
                let lid = l.id;
                doc.layers.push(l);
                *active = Some(lid);
                Ok(lid)
            })
            .unwrap();

        let rev_before = s.active().unwrap().revision;
        s.execute(
            "animation.fx.set",
            json!({
                "layer": hero_id.0,
                "timing": { "stepFrames": 2, "seamlessLoop": true, "loopFrames": 24 },
                "wave": { "enabled": true, "syncCameraWind": true, "cameraWindResponse": 1.75 },
                "lightRays": { "enabled": true, "occluderLayer": ref_id.0, "occluderStrength": 0.85, "occluderInvert": true },
            }),
        )
        .unwrap();
        assert_eq!(s.active().unwrap().revision, rev_before + 1);

        let g0 = s.execute("animation.fx.get", json!({ "layer": hero_id.0, "frame": 0 })).unwrap();
        let g1 = s.execute("animation.fx.get", json!({ "layer": hero_id.0, "frame": 1 })).unwrap();
        let g2 = s.execute("animation.fx.get", json!({ "layer": hero_id.0, "frame": 2 })).unwrap();
        assert_eq!(g0["animFx"]["timing"]["stepFrames"], 2);
        assert_eq!(g0["animFx"]["wave"]["syncCameraWind"], true);
        assert_eq!(g0["animFx"]["wave"]["cameraWindResponse"], 1.75);
        assert_eq!(g0["animFx"]["lightRays"]["occluderLayer"], ref_id.0);
        assert_eq!(g0["animFx"]["lightRays"]["occluderInvert"], true);
        assert_eq!(g0["phase"], g1["phase"], "fx.get must report stepped phase");
        assert_ne!(g1["phase"], g2["phase"]);

        let mm = s
            .execute(
                "animation.fx.mask.edit",
                json!({ "layer": hero_id.0, "matteLayer": ref_id.0, "mattePinsMotion": false }),
            )
            .unwrap();
        assert_eq!(mm["matteLayer"], ref_id.0);
        assert_eq!(mm["mattePinsMotion"], false);
        let g_mm = s.execute("animation.fx.get", json!({ "layer": hero_id.0 })).unwrap();
        assert_eq!(g_mm["motionMaskMeta"]["matteLayer"], ref_id.0);
        assert_eq!(g_mm["motionMaskMeta"]["mattePinsMotion"], false);

        // 1-step Undo / Redo on mask edit.
        assert_eq!(s.execute("edit.undo", json!({})).unwrap(), true);
        assert!(s.execute("animation.fx.get", json!({ "layer": hero_id.0 })).unwrap()["motionMaskMeta"].is_null());
        assert_eq!(s.execute("edit.redo", json!({})).unwrap(), true);
        assert_eq!(s.execute("animation.fx.get", json!({ "layer": hero_id.0 })).unwrap()["motionMaskMeta"]["matteLayer"], ref_id.0);

        // High stepFrames and holdFrames values (300 and 500) succeed cleanly.
        for val in [300u32, 500] {
            s.execute(
                "animation.fx.set",
                json!({
                    "layer": hero_id.0,
                    "timing": { "stepFrames": val },
                    "lineBoil": { "enabled": true, "holdFrames": val },
                }),
            )
            .unwrap();
            let g_hi = s.execute("animation.fx.get", json!({ "layer": hero_id.0 })).unwrap();
            assert_eq!(g_hi["animFx"]["timing"]["stepFrames"], val);
            assert_eq!(g_hi["animFx"]["lineBoil"]["holdFrames"], val);
        }

        // Hostile rejection without bumping revision.
        let rev_safe = s.active().unwrap().revision;
        for (cmd, params) in [
            ("animation.fx.set", json!({ "layer": hero_id.0, "timing": { "stepFrames": 501 } })),
            ("animation.fx.set", json!({ "layer": hero_id.0, "timing": { "stepFrames": -1 } })),
            ("animation.fx.set", json!({ "layer": hero_id.0, "lineBoil": { "holdFrames": 501 } })),
            ("animation.fx.set", json!({ "layer": hero_id.0, "wave": { "cameraWindResponse": 3.5 } })),
            ("animation.fx.set", json!({ "layer": hero_id.0, "wave": { "cameraWindResponse": -0.1 } })),
            ("animation.fx.set", json!({ "layer": hero_id.0, "lightRays": { "occluderStrength": 1.5 } })),
            ("animation.fx.set", json!({ "layer": hero_id.0, "lightRays": { "occluderLayer": hero_id.0 } })),
            ("animation.fx.set", json!({ "layer": hero_id.0, "lightRays": { "occluderLayer": 999_999 } })),
            ("animation.fx.set", json!({ "layer": hero_id.0, "lightRays": { "occluderLayer": -5 } })),
            ("animation.fx.set", json!({ "layer": hero_id.0, "motionMask": { "matteLayer": hero_id.0 } })),
            ("animation.fx.set", json!({ "layer": hero_id.0, "motionMask": {} })),
            ("animation.fx.mask.edit", json!({ "layer": hero_id.0, "matteLayer": hero_id.0 })),
            ("animation.fx.mask.edit", json!({ "layer": hero_id.0, "matteLayer": 999_999 })),
            ("animation.fx.mask.edit", json!({ "layer": hero_id.0, "matteLayer": "bad" })),
        ] {
            assert!(s.execute(cmd, params.clone()).is_err(), "{cmd} must reject {params}");
        }
        assert_eq!(s.active().unwrap().revision, rev_safe, "rejected calls must not bump revision");
    }

    #[test]
    fn mask_edit_pin_all_move_all_and_from_selection_preserve_matte_and_metadata() {
        let mut s = new_doc_session(64, 64);
        let matte_id = s
            .edit("Add Matte Layer", |doc, active| {
                let l = Layer::raster("Matte", doc.pixel_format());
                let lid = l.id;
                doc.layers.push(l);
                *active = Some(lid);
                Ok(lid)
            })
            .unwrap();
        let hero_id = s
            .edit("Add Hero Layer", |doc, active| {
                let l = Layer::raster("Hero", doc.pixel_format());
                let lid = l.id;
                doc.layers.push(l);
                *active = Some(lid);
                Ok(lid)
            })
            .unwrap();
        s.execute(
            "animation.fx.mask.edit",
            json!({ "layer": hero_id.0, "matteLayer": matte_id.0, "mattePinsMotion": false, "featherPx": 8.0, "invertFlag": true }),
        )
        .unwrap();
        s.execute("select.rect", json!({ "x": 8, "y": 8, "width": 16, "height": 16 })).unwrap();

        let assert_meta = |s: &Session| {
            let doc = &s.active().unwrap().doc;
            let m = doc.layer(hero_id).unwrap().anim_fx.as_deref().unwrap().motion_mask.as_ref().unwrap();
            assert_eq!((m.enabled, m.invert, m.feather_px, m.matte_layer, m.matte_pins_motion), (true, true, 8.0, Some(matte_id), false));
        };
        for (op, probe, expect_pinned) in [("pinAll", (40, 40), true), ("moveAll", (40, 40), false), ("fromSelection", (12, 12), true)] {
            s.execute("animation.fx.mask.edit", json!({ "layer": hero_id.0, "op": op, "pinSelection": true })).unwrap();
            assert_meta(&s);
            let v = mask_sample(&s, hero_id, probe.0, probe.1);
            assert_eq!(v < 0.05, expect_pinned, "{op} must update the painted surface (sample={v})");
        }

        let cleared = s.execute("animation.fx.mask.edit", json!({ "layer": hero_id.0, "op": "clear" })).unwrap();
        assert_eq!(cleared["hasMotionMask"], false);
    }
}
