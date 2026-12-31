//! 2D animation camera tracks, multi-camera cut track, easing curves, deterministic shake,
//! and motion blur data/math.
//!
//! Poses are stored relative to the canvas center: `(x, y)` shifts the camera center in document
//! pixels, `zoom` scales magnification (`1.0` = full canvas, `2.0` = 2× zoom-in), and `rotation`
//! turns the camera frame in degrees clockwise (unwrapped).

use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};

use photocraft_geom::{Affine, Point, Rect, Size};
use serde::{Deserialize, Serialize};

use crate::LabelColor;
use crate::motion::{ScalarKey, ScalarTrack};

/// Upper bound on keyframes a single camera track can hold.
pub const MAX_CAMERA_KEYS: usize = 50_000;
/// Upper bound on cameras a single document rig can hold.
pub const MAX_CAMERAS: usize = 32;
/// Upper bound on cuts in a timeline camera cut track.
pub const MAX_CAMERA_CUTS: usize = 10_000;
/// Upper bound on impact shakes on a single camera track.
pub const MAX_IMPACT_SHAKES: usize = 256;
/// Minimum allowed camera zoom factor.
pub const MIN_CAMERA_ZOOM: f32 = 0.02;
/// Maximum allowed camera zoom factor.
pub const MAX_CAMERA_ZOOM: f32 = 50.0;
/// Maximum absolute pan offset in document pixels along each axis.
pub const MAX_CAMERA_OFFSET: f32 = 100_000.0;
/// Maximum absolute unwrapped camera rotation angle in degrees.
pub const MAX_CAMERA_ROTATION: f32 = 3_600.0;
/// Minimum motion blur sub-frame samples.
pub const MIN_MOTION_BLUR_SAMPLES: u8 = 4;
/// Maximum motion blur sub-frame samples.
pub const MAX_MOTION_BLUR_SAMPLES: u8 = 16;
/// Maximum shutter angle in degrees.
pub const MAX_SHUTTER_ANGLE: f32 = 360.0;
/// Maximum absolute Y overshoot permitted on cubic Bezier handles.
pub const MAX_BEZIER_Y: f32 = 5.0;
/// Minimum simulated lens focal length in millimeters (35mm full-frame equivalent).
pub const MIN_FOCAL_LENGTH_MM: f32 = 12.0;
/// Maximum simulated lens focal length in millimeters (35mm full-frame equivalent).
pub const MAX_FOCAL_LENGTH_MM: f32 = 400.0;
/// Default simulated lens focal length in millimeters (50mm standard prime).
pub const DEFAULT_FOCAL_LENGTH_MM: f32 = 50.0;
/// Full-frame 35mm sensor width in millimeters used to derive reference viewing distance.
pub const FULL_FRAME_SENSOR_MM: f32 = 36.0;
/// Maximum absolute Z depth coordinate in stage units.
pub const MAX_DEPTH_Z: f32 = 50_000.0;
/// Minimum near-plane clip distance in stage units.
pub const MIN_NEAR_CLIP: f32 = 1.0;
/// Maximum near-plane clip distance in stage units.
pub const MAX_NEAR_CLIP: f32 = 5_000.0;
/// Default near-plane clip distance in stage units.
pub const DEFAULT_NEAR_CLIP: f32 = 80.0;
/// Maximum Depth of Field aperture strength.
pub const MAX_DOF_APERTURE: f32 = 100.0;
/// Default Depth of Field aperture strength.
pub const DEFAULT_DOF_APERTURE: f32 = 25.0;
/// Default Depth of Field sharp focus band half-width in stage units.
pub const DEFAULT_DOF_FOCUS_BAND: f32 = 60.0;
/// Maximum Depth of Field blur radius in pixels.
pub const MAX_DOF_BLUR_RADIUS: f32 = 180.0;
/// Default Depth of Field maximum blur radius in pixels.
pub const DEFAULT_DOF_MAX_BLUR: f32 = 24.0;
/// Default Atmospheric Depth Haze start Z coordinate.
pub const DEFAULT_HAZE_START_Z: f32 = 100.0;
/// Default Atmospheric Depth Haze full-density end Z coordinate.
pub const DEFAULT_HAZE_END_Z: f32 = 1_200.0;
/// Default Atmospheric Depth Haze maximum opacity density (`0.0..=1.0`).
pub const DEFAULT_HAZE_DENSITY: f32 = 0.35;
/// Default Atmospheric Depth Haze tint color `[r, g, b]` (`0.0..=1.0`).
pub const DEFAULT_HAZE_COLOR_RGB: [f32; 3] = [0.85, 0.90, 0.95];
/// Maximum Anime HDR Bloom intensity multiplier.
pub const MAX_POST_FX_BLOOM_INTENSITY: f32 = 5.0;
/// Minimum Anime HDR Bloom blur radius in pixels.
pub const MIN_POST_FX_BLOOM_RADIUS_PX: f32 = 1.0;
/// Maximum Anime HDR Bloom blur radius in pixels.
pub const MAX_POST_FX_BLOOM_RADIUS_PX: f32 = 250.0;
/// Maximum Chromatic Aberration channel shift strength in pixels.
pub const MAX_POST_FX_CA_STRENGTH_PX: f32 = 64.0;
/// Minimum deterministic Film Grain cell size.
pub const MIN_POST_FX_GRAIN_SIZE: f32 = 1.0;
/// Maximum deterministic Film Grain cell size.
pub const MAX_POST_FX_GRAIN_SIZE: f32 = 8.0;
/// Maximum Cinema Letterbox bar height percentage per edge.
pub const MAX_POST_FX_LETTERBOX_PCT: f32 = 35.0;
/// Maximum number of simultaneous 2.5D analytical particles per camera track.
pub const MAX_PARTICLE_COUNT: u16 = 15_000;
/// Minimum particle base diameter in pixels.
pub const MIN_PARTICLE_SIZE_PX: f32 = 0.5;
/// Maximum particle base diameter in pixels.
pub const MAX_PARTICLE_SIZE_PX: f32 = 256.0;
/// Maximum absolute particle drift or wind speed in pixels per second.
pub const MAX_PARTICLE_SPEED_PX_S: f32 = 12_000.0;
/// Maximum particle sway turbulence amplitude in pixels.
pub const MAX_PARTICLE_TURBULENCE_PX: f32 = 1_500.0;
/// Maximum independent 2.5D particle layers supported per camera track (`L1..=L4`).
pub const MAX_PARTICLE_LAYERS: usize = 4;
/// Maximum keyable FX scalar tracks stored on a single camera track.
pub const MAX_CAMERA_FX_CHANNELS: usize = 64;

/// Clamps a Z depth coordinate into `[-MAX_DEPTH_Z, MAX_DEPTH_Z]`, mapping non-finite values to `0.0`.
pub fn clamp_depth_z(z: f32) -> f32 {
    if !z.is_finite() { 0.0 } else { z.clamp(-MAX_DEPTH_Z, MAX_DEPTH_Z) }
}

/// Stable identifier for a [`CameraTrack`] inside a [`CameraRig`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct CameraId(pub u64);

impl Default for CameraId {
    fn default() -> Self {
        Self(1)
    }
}

/// Output aspect ratio preset stored on a [`CameraTrack`] (never on keyframes).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum CameraAspectPreset {
    #[default]
    MatchCanvas,
    Widescreen16x9,
    Cinema239,
    Classic4x3,
    Square1x1,
    Vertical9x16,
    Custom {
        width: u32,
        height: u32,
    },
}

impl CameraAspectPreset {
    /// Aspect ratio (`width / height`) for this preset given the document canvas size.
    pub fn aspect_ratio(self, doc_size: Size) -> f64 {
        let dw = f64::from(doc_size.width.max(1));
        let dh = f64::from(doc_size.height.max(1));
        match self {
            Self::MatchCanvas => dw / dh,
            Self::Widescreen16x9 => 16.0 / 9.0,
            Self::Cinema239 => 2.39,
            Self::Classic4x3 => 4.0 / 3.0,
            Self::Square1x1 => 1.0,
            Self::Vertical9x16 => 9.0 / 16.0,
            Self::Custom { width, height } => f64::from(width.max(1)) / f64::from(height.max(1)),
        }
    }

    /// Output pixel dimensions for rendering/exporting through a camera with this preset.
    pub fn output_size(self, doc_size: Size) -> Size {
        let dw = doc_size.width.clamp(1, 32_768);
        let dh = doc_size.height.clamp(1, 32_768);
        match self {
            Self::MatchCanvas => Size::new(dw, dh),
            Self::Custom { width, height } => Size::new(width.clamp(1, 32_768), height.clamp(1, 32_768)),
            _ => {
                let (aw, ah) = self.aperture_size_in_doc(Size::new(dw, dh));
                Size::new((aw.round() as u32).clamp(1, 32_768), (ah.round() as u32).clamp(1, 32_768))
            }
        }
    }

    /// Largest unzoomed camera aperture `(width, height)` in document pixels fitting `doc_size`.
    pub fn aperture_size_in_doc(self, doc_size: Size) -> (f64, f64) {
        let dw = f64::from(doc_size.width.max(1));
        let dh = f64::from(doc_size.height.max(1));
        let r = self.aspect_ratio(doc_size).clamp(0.05, 20.0);
        if dw / dh >= r { (dh * r, dh) } else { (dw, dw / r) }
    }
}

/// Safe-frame & composition overlay guide toggles stored per camera.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct CameraSafeGuides {
    pub action_safe: bool,
    pub title_safe: bool,
    pub rule_of_thirds: bool,
    pub center_cross: bool,
    /// Studio matte opacity outside the camera aperture (`0..=100`).
    pub matte_opacity: u8,
}

impl Default for CameraSafeGuides {
    fn default() -> Self {
        Self { action_safe: true, title_safe: true, rule_of_thirds: false, center_cross: true, matte_opacity: 60 }
    }
}

impl CameraSafeGuides {
    pub fn sanitize(&mut self) {
        self.matte_opacity = self.matte_opacity.min(100);
    }
}

/// Interpolation curve from one camera keyframe to the next.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum CameraInterp {
    Hold,
    #[default]
    Linear,
    EaseIn,
    EaseOut,
    EaseInOut,
    Bezier {
        cp1: [f32; 2],
        cp2: [f32; 2],
    },
    Auto,
}

impl PartialEq for CameraInterp {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Hold, Self::Hold)
            | (Self::Linear, Self::Linear)
            | (Self::EaseIn, Self::EaseIn)
            | (Self::EaseOut, Self::EaseOut)
            | (Self::EaseInOut, Self::EaseInOut)
            | (Self::Auto, Self::Auto) => true,
            (Self::Bezier { cp1: a1, cp2: a2 }, Self::Bezier { cp1: b1, cp2: b2 }) => {
                canon_bits(a1[0]) == canon_bits(b1[0])
                    && canon_bits(a1[1]) == canon_bits(b1[1])
                    && canon_bits(a2[0]) == canon_bits(b2[0])
                    && canon_bits(a2[1]) == canon_bits(b2[1])
            }
            _ => false,
        }
    }
}

impl Eq for CameraInterp {}

impl Hash for CameraInterp {
    fn hash<H: Hasher>(&self, state: &mut H) {
        match self {
            Self::Hold => 0u8.hash(state),
            Self::Linear => 1u8.hash(state),
            Self::EaseIn => 2u8.hash(state),
            Self::EaseOut => 3u8.hash(state),
            Self::EaseInOut => 4u8.hash(state),
            Self::Bezier { cp1, cp2 } => {
                5u8.hash(state);
                canon_bits(cp1[0]).hash(state);
                canon_bits(cp1[1]).hash(state);
                canon_bits(cp2[0]).hash(state);
                canon_bits(cp2[1]).hash(state);
            }
            Self::Auto => 6u8.hash(state),
        }
    }
}

impl CameraInterp {
    /// Clamps Bezier `x` handles to `[0.0, 1.0]` while allowing `y` overshoot.
    pub fn sanitized(self) -> Self {
        match self {
            Self::Bezier { cp1, cp2 } => Self::Bezier {
                cp1: [finite_clamp(cp1[0], 0.25, 0.0, 1.0), finite_clamp(cp1[1], 0.0, -MAX_BEZIER_Y, MAX_BEZIER_Y)],
                cp2: [finite_clamp(cp2[0], 0.75, 0.0, 1.0), finite_clamp(cp2[1], 1.0, -MAX_BEZIER_Y, MAX_BEZIER_Y)],
            },
            other => other,
        }
    }

    /// Time-reversed curve used when reversing a keyframe range.
    pub fn reversed(self) -> Self {
        match self {
            Self::EaseIn => Self::EaseOut,
            Self::EaseOut => Self::EaseIn,
            Self::Bezier { cp1, cp2 } => Self::Bezier {
                cp1: [1.0 - cp2[0], 1.0 - cp2[1]],
                cp2: [1.0 - cp1[0], 1.0 - cp1[1]],
            }
            .sanitized(),
            other => other,
        }
    }

    /// Evaluates the easing factor `u` in `f64` for normalized time `raw_t` in `[0.0, 1.0]`.
    pub fn eval_f64(self, raw_t: f64) -> f64 {
        let x = if raw_t.is_finite() { raw_t.clamp(0.0, 1.0) } else { 0.0 };
        match self {
            Self::Hold => 0.0,
            Self::Linear => x,
            Self::EaseIn => cubic_bezier_eval(0.42, 0.0, 1.0, 1.0, x),
            Self::EaseOut => cubic_bezier_eval(0.0, 0.0, 0.58, 1.0, x),
            Self::EaseInOut | Self::Auto => x * x * (3.0 - 2.0 * x),
            Self::Bezier { .. } => {
                let Self::Bezier { cp1, cp2 } = self.sanitized() else {
                    return x;
                };
                cubic_bezier_eval(f64::from(cp1[0]), f64::from(cp1[1]), f64::from(cp2[0]), f64::from(cp2[1]), x)
            }
        }
    }

    /// Subdivides this segment curve at normalized horizontal coordinate `raw_t` in `(0, 1)` via
    /// exact De Casteljau subdivision so both sub-segments match the original curve identically.
    pub fn split_at(self, raw_t: f64) -> (Self, Self) {
        let t = if raw_t.is_finite() { raw_t.clamp(0.0, 1.0) } else { 0.5 };
        let (cp1, cp2) = match self {
            Self::Hold => return (Self::Hold, Self::Hold),
            Self::Linear => return (Self::Linear, Self::Linear),
            Self::Auto => return (Self::Auto, Self::Auto),
            Self::EaseIn => ([0.42_f64, 0.0], [1.0, 1.0]),
            Self::EaseOut => ([0.0_f64, 0.0], [0.58, 1.0]),
            Self::EaseInOut => ([1.0 / 3.0, 0.0], [2.0 / 3.0, 1.0]),
            Self::Bezier { .. } => {
                let Self::Bezier { cp1, cp2 } = self.sanitized() else {
                    return (Self::Linear, Self::Linear);
                };
                ([f64::from(cp1[0]), f64::from(cp1[1])], [f64::from(cp2[0]), f64::from(cp2[1])])
            }
        };
        let u = solve_cubic_bezier_u(cp1[0], cp2[0], t);
        let lerp2 = |a: [f64; 2], b: [f64; 2], k: f64| [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k];
        let p0 = [0.0, 0.0];
        let p3 = [1.0, 1.0];
        let q0 = lerp2(p0, cp1, u);
        let q1 = lerp2(cp1, cp2, u);
        let q2 = lerp2(cp2, p3, u);
        let r0 = lerp2(q0, q1, u);
        let r1 = lerp2(q1, q2, u);
        let s = lerp2(r0, r1, u);

        let left = if s[0].abs() < 1e-6 || s[1].abs() < 1e-6 {
            Self::Linear
        } else {
            Self::Bezier {
                cp1: [(q0[0] / s[0]) as f32, (q0[1] / s[1]) as f32],
                cp2: [(r0[0] / s[0]) as f32, (r0[1] / s[1]) as f32],
            }
            .sanitized()
        };
        let rx = 1.0 - s[0];
        let ry = 1.0 - s[1];
        let right = if rx.abs() < 1e-6 || ry.abs() < 1e-6 {
            Self::Linear
        } else {
            Self::Bezier {
                cp1: [((r1[0] - s[0]) / rx) as f32, ((r1[1] - s[1]) / ry) as f32],
                cp2: [((q2[0] - s[0]) / rx) as f32, ((q2[1] - s[1]) / ry) as f32],
            }
            .sanitized()
        };
        (left, right)
    }
}

/// Computes monotone-clamped Catmull-Rom / Fritsch-Carlson cubic Bezier control points
/// `([cp1_x, cp1_y], [cp2_x, cp2_y])` for a live [`CameraInterp::Auto`] segment `(cur -> next)`
/// with optional neighbors `prev` and `next2`. Guarantees zero overshoot and flat endpoints/extrema.
pub fn compute_auto_bezier_cps(
    prev: Option<(f64, f64)>,
    cur: (f64, f64),
    next: (f64, f64),
    next2: Option<(f64, f64)>,
) -> ([f32; 2], [f32; 2]) {
    let flat = ([0.33_f32, 0.0], [0.67_f32, 1.0]);
    let dx = next.0 - cur.0;
    let dv = next.1 - cur.1;
    if !dx.is_finite() || dx <= 1e-9 || !dv.is_finite() || dv.abs() < 1e-6 {
        return flat;
    }
    let sec = dv / dx;
    let m0 = match prev {
        Some(p) if cur.0 - p.0 > 1e-9 && p.0.is_finite() && p.1.is_finite() => {
            let d0 = cur.0 - p.0;
            let sec_prev = (cur.1 - p.1) / d0;
            if sec_prev * sec <= 0.0 {
                0.0
            } else {
                let w1 = 2.0 * dx + d0;
                let w2 = dx + 2.0 * d0;
                (w1 + w2) / (w1 / sec_prev + w2 / sec)
            }
        }
        _ => 0.0,
    };
    let m1 = match next2 {
        Some(n2) if n2.0 - next.0 > 1e-9 && n2.0.is_finite() && n2.1.is_finite() => {
            let d1 = n2.0 - next.0;
            let sec_next = (n2.1 - next.1) / d1;
            if sec * sec_next <= 0.0 {
                0.0
            } else {
                let w1 = 2.0 * d1 + dx;
                let w2 = d1 + 2.0 * dx;
                (w1 + w2) / (w1 / sec + w2 / sec_next)
            }
        }
        _ => 0.0,
    };
    let mut alpha = (m0 / sec).clamp(0.0, 3.0);
    let mut beta = (m1 / sec).clamp(0.0, 3.0);
    let r2 = alpha * alpha + beta * beta;
    if r2 > 9.0 {
        let scale = 3.0 / r2.sqrt();
        alpha *= scale;
        beta *= scale;
    }
    let y1 = finite_clamp((alpha / 3.0) as f32, 0.0, -MAX_BEZIER_Y, MAX_BEZIER_Y);
    let y2 = finite_clamp((1.0 - beta / 3.0) as f32, 1.0, -MAX_BEZIER_Y, MAX_BEZIER_Y);
    ([1.0_f32 / 3.0, y1], [2.0_f32 / 3.0, y2])
}

fn solve_cubic_bezier_u(x1: f64, x2: f64, target_x: f64) -> f64 {
    if target_x <= 0.0 {
        return 0.0;
    }
    if target_x >= 1.0 {
        return 1.0;
    }
    let ax = 3.0 * x1 - 3.0 * x2 + 1.0;
    let bx = 3.0 * x2 - 6.0 * x1;
    let cx = 3.0 * x1;
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    let mut u = target_x;
    for _ in 0..8 {
        let x = ((ax * u + bx) * u + cx) * u;
        let err = x - target_x;
        if err.abs() < 1e-10 {
            return u;
        }
        if err < 0.0 {
            lo = u;
        } else {
            hi = u;
        }
        let dx = (3.0 * ax * u + 2.0 * bx) * u + cx;
        if dx.abs() > 1e-7 {
            let next = u - err / dx;
            if next > lo && next < hi {
                u = next;
                continue;
            }
        }
        u = 0.5 * (lo + hi);
    }
    for _ in 0..24 {
        let x = ((ax * u + bx) * u + cx) * u;
        let err = x - target_x;
        if err.abs() < 1e-10 {
            break;
        }
        if err < 0.0 {
            lo = u;
        } else {
            hi = u;
        }
        u = 0.5 * (lo + hi);
    }
    u
}

/// Evaluates `Y(t)` of a `[0, 1]` cubic Bezier curve at horizontal coordinate `target_x`.
pub fn cubic_bezier_eval(x1: f64, y1: f64, x2: f64, y2: f64, target_x: f64) -> f64 {
    if target_x <= 0.0 {
        return 0.0;
    }
    if target_x >= 1.0 {
        return 1.0;
    }
    let ax = 3.0 * x1 - 3.0 * x2 + 1.0;
    let bx = 3.0 * x2 - 6.0 * x1;
    let cx = 3.0 * x1;

    let sample_x = |t: f64| ((ax * t + bx) * t + cx) * t;
    let sample_dx = |t: f64| (3.0 * ax * t + 2.0 * bx) * t + cx;

    let mut t = target_x;
    let mut converged = false;
    for _ in 0..8 {
        let err = sample_x(t) - target_x;
        if err.abs() < 1e-12 {
            converged = true;
            break;
        }
        let dx = sample_dx(t);
        if dx.abs() < 1e-9 {
            break;
        }
        let next = (t - err / dx).clamp(0.0, 1.0);
        if (next - t).abs() < 1e-12 {
            t = next;
            converged = (sample_x(t) - target_x).abs() < 1e-9;
            break;
        }
        t = next;
    }
    if !converged {
        let mut lo = 0.0;
        let mut hi = 1.0;
        t = target_x;
        for _ in 0..60 {
            let x = sample_x(t);
            if (x - target_x).abs() < 1e-12 {
                break;
            }
            if x < target_x {
                lo = t;
            } else {
                hi = t;
            }
            t = 0.5 * (lo + hi);
        }
    }
    let ay = 3.0 * y1 - 3.0 * y2 + 1.0;
    let by = 3.0 * y2 - 6.0 * y1;
    let cy = 3.0 * y1;
    ((ay * t + by) * t + cy) * t
}

/// One animated 2D camera keyframe at 0-based `frame`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct CameraKey {
    pub frame: u32,
    pub x: f32,
    pub y: f32,
    pub zoom: f32,
    /// Unwrapped degrees clockwise (never modulo-wrapped on storage).
    pub rotation: f32,
    /// Shared fallback interpolation curve when per-channel overrides are unset.
    pub interp: CameraInterp,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interp_x: Option<CameraInterp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interp_y: Option<CameraInterp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interp_zoom: Option<CameraInterp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interp_rot: Option<CameraInterp>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub breakdown: bool,
}

impl Default for CameraKey {
    fn default() -> Self {
        Self {
            frame: 0,
            x: 0.0,
            y: 0.0,
            zoom: 1.0,
            rotation: 0.0,
            interp: CameraInterp::Linear,
            interp_x: None,
            interp_y: None,
            interp_zoom: None,
            interp_rot: None,
            breakdown: false,
        }
    }
}

impl CameraKey {
    /// Replaces non-finite floats with safe defaults and clamps every field into valid bounds.
    pub fn sanitize(&mut self) {
        self.x = finite_clamp(self.x, 0.0, -MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET);
        self.y = finite_clamp(self.y, 0.0, -MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET);
        self.zoom = finite_clamp(self.zoom, 1.0, MIN_CAMERA_ZOOM, MAX_CAMERA_ZOOM);
        self.rotation = finite_clamp(self.rotation, 0.0, -MAX_CAMERA_ROTATION, MAX_CAMERA_ROTATION);
        self.interp = self.interp.sanitized();
        self.interp_x = self.interp_x.map(CameraInterp::sanitized);
        self.interp_y = self.interp_y.map(CameraInterp::sanitized);
        self.interp_zoom = self.interp_zoom.map(CameraInterp::sanitized);
        self.interp_rot = self.interp_rot.map(CameraInterp::sanitized);
    }

    pub fn effective_interp_x(&self) -> CameraInterp {
        self.interp_x.unwrap_or(self.interp).sanitized()
    }

    pub fn effective_interp_y(&self) -> CameraInterp {
        self.interp_y.unwrap_or(self.interp).sanitized()
    }

    pub fn effective_interp_zoom(&self) -> CameraInterp {
        self.interp_zoom.unwrap_or(self.interp).sanitized()
    }

    pub fn effective_interp_rot(&self) -> CameraInterp {
        self.interp_rot.unwrap_or(self.interp).sanitized()
    }

    /// Sets the shared curve and clears per-channel overrides.
    pub fn set_all_interp(&mut self, interp: CameraInterp) {
        let clean = interp.sanitized();
        self.interp = clean;
        self.interp_x = None;
        self.interp_y = None;
        self.interp_zoom = None;
        self.interp_rot = None;
    }

    /// Extracts the plain spatial pose of this keyframe.
    pub fn pose(&self) -> CameraPose {
        CameraPose {
            x: finite_clamp(self.x, 0.0, -MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET),
            y: finite_clamp(self.y, 0.0, -MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET),
            zoom: finite_clamp(self.zoom, 1.0, MIN_CAMERA_ZOOM, MAX_CAMERA_ZOOM),
            rotation: finite_clamp(self.rotation, 0.0, -MAX_CAMERA_ROTATION, MAX_CAMERA_ROTATION),
        }
    }
}

/// Preset profiles for procedural handheld camera drift.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum HandheldPreset {
    #[default]
    Subtle,
    Documentary,
    Action,
    Custom,
}

impl HandheldPreset {
    /// Default `(x_amp, y_amp, rot_amp, freq_hz, smoothing)` parameters for this preset.
    pub fn params(self) -> (f32, f32, f32, f32, f32) {
        match self {
            Self::Subtle => (2.5, 2.0, 0.35, 1.4, 0.75),
            Self::Documentary => (6.0, 5.0, 0.9, 2.4, 0.55),
            Self::Action => (14.0, 11.0, 2.2, 5.0, 0.25),
            Self::Custom => (4.0, 4.0, 0.5, 2.0, 0.5),
        }
    }
}

/// Deterministic continuous handheld camera shake evaluated purely from real time `t = frame / fps`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct HandheldShake {
    pub enabled: bool,
    pub preset: HandheldPreset,
    pub x_amp: f32,
    pub y_amp: f32,
    pub rot_amp: f32,
    pub freq: f32,
    pub smoothing: f32,
    pub seed: u64,
}

impl Default for HandheldShake {
    fn default() -> Self {
        let (x_amp, y_amp, rot_amp, freq, smoothing) = HandheldPreset::Subtle.params();
        Self { enabled: false, preset: HandheldPreset::Subtle, x_amp, y_amp, rot_amp, freq, smoothing, seed: 1 }
    }
}

impl HandheldShake {
    pub fn sanitize(&mut self) {
        self.x_amp = finite_clamp(self.x_amp, 0.0, 0.0, 2_000.0);
        self.y_amp = finite_clamp(self.y_amp, 0.0, 0.0, 2_000.0);
        self.rot_amp = finite_clamp(self.rot_amp, 0.0, 0.0, 90.0);
        self.freq = finite_clamp(self.freq, 1.0, 0.05, 60.0);
        self.smoothing = finite_clamp(self.smoothing, 0.5, 0.0, 1.0);
    }

    pub fn hash_into(&self, h: &mut impl Hasher) {
        self.enabled.hash(h);
        if self.enabled {
            (self.preset as u8).hash(h);
            canon_bits(self.x_amp).hash(h);
            canon_bits(self.y_amp).hash(h);
            canon_bits(self.rot_amp).hash(h);
            canon_bits(self.freq).hash(h);
            canon_bits(self.smoothing).hash(h);
            self.seed.hash(h);
        }
    }

    /// Evaluates `(dx, dy, drot_deg)` at `time_sec` with zero stateful RNG.
    pub fn eval_offset(self, time_sec: f64) -> (f64, f64, f64) {
        if !self.enabled || !time_sec.is_finite() {
            return (0.0, 0.0, 0.0);
        }
        let freq = f64::from(finite_clamp(self.freq, 1.0, 0.05, 60.0));
        let smoothing = f64::from(finite_clamp(self.smoothing, 0.5, 0.0, 1.0));
        let phase = time_sec * freq;
        let nx = smooth_noise_1d(self.seed, 1, phase, smoothing);
        let ny = smooth_noise_1d(self.seed, 2, phase + 17.3, smoothing);
        let nr = smooth_noise_1d(self.seed, 3, phase + 53.7, smoothing);
        (
            nx * f64::from(finite_clamp(self.x_amp, 0.0, 0.0, 2_000.0)),
            ny * f64::from(finite_clamp(self.y_amp, 0.0, 0.0, 2_000.0)),
            nr * f64::from(finite_clamp(self.rot_amp, 0.0, 0.0, 90.0)),
        )
    }
}

/// Deterministic decaying impact shake event at `start_frame` for `duration_frames`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ImpactShake {
    pub id: u64,
    pub start_frame: u32,
    pub duration_frames: u32,
    pub intensity: f32,
    pub decay: f32,
    pub seed: u64,
}

impl Default for ImpactShake {
    fn default() -> Self {
        Self { id: 1, start_frame: 0, duration_frames: 8, intensity: 16.0, decay: 3.5, seed: 7 }
    }
}

impl ImpactShake {
    pub fn sanitize(&mut self) {
        self.duration_frames = self.duration_frames.clamp(1, 10_000);
        self.intensity = finite_clamp(self.intensity, 0.0, 0.0, 5_000.0);
        self.decay = finite_clamp(self.decay, 3.0, 0.0, 20.0);
    }

    pub fn hash_into(&self, h: &mut impl Hasher) {
        self.id.hash(h);
        self.start_frame.hash(h);
        self.duration_frames.hash(h);
        canon_bits(self.intensity).hash(h);
        canon_bits(self.decay).hash(h);
        self.seed.hash(h);
    }

    /// Evaluates `(dx, dy, drot_deg)` at fractional `frame_f64` and `fps` (pure function of time).
    pub fn eval_offset(self, frame_f64: f64, fps: f64) -> (f64, f64, f64) {
        if self.duration_frames == 0 || !frame_f64.is_finite() || !fps.is_finite() || fps <= 0.0 {
            return (0.0, 0.0, 0.0);
        }
        let start = f64::from(self.start_frame);
        let dur = f64::from(self.duration_frames);
        if frame_f64 < start || frame_f64 > start + dur {
            return (0.0, 0.0, 0.0);
        }
        let progress = ((frame_f64 - start) / dur).clamp(0.0, 1.0);
        let decay = f64::from(finite_clamp(self.decay, 3.0, 0.0, 20.0));
        let env = (-decay * progress).exp() * (1.0 - progress);
        let amp = f64::from(finite_clamp(self.intensity, 0.0, 0.0, 5_000.0)) * env;
        if amp <= 1e-9 {
            return (0.0, 0.0, 0.0);
        }
        let t_sec = (frame_f64 - start) / fps;
        let phase = t_sec * 18.0;
        let nx = smooth_noise_1d(self.seed ^ self.id, 11, phase, 0.15);
        let ny = smooth_noise_1d(self.seed ^ self.id, 12, phase + 9.1, 0.15);
        let nr = smooth_noise_1d(self.seed ^ self.id, 13, phase + 21.7, 0.25);
        (nx * amp, ny * amp * 0.75, nr * (amp * 0.08).clamp(0.0, 25.0))
    }
}

/// Shutter motion blur settings stored per camera track.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct CameraMotionBlur {
    pub enabled: bool,
    pub samples: u8,
    pub shutter_angle: f32,
}

impl Default for CameraMotionBlur {
    fn default() -> Self {
        Self { enabled: false, samples: 6, shutter_angle: 180.0 }
    }
}

impl CameraMotionBlur {
    pub fn sanitize(&mut self) {
        self.samples = self.samples.clamp(MIN_MOTION_BLUR_SAMPLES, MAX_MOTION_BLUR_SAMPLES);
        self.shutter_angle = finite_clamp(self.shutter_angle, 180.0, 0.0, MAX_SHUTTER_ANGLE);
    }

    pub fn hash_into(&self, h: &mut impl Hasher) {
        self.enabled.hash(h);
        if self.enabled {
            self.samples.clamp(MIN_MOTION_BLUR_SAMPLES, MAX_MOTION_BLUR_SAMPLES).hash(h);
            canon_bits(self.shutter_angle).hash(h);
        }
    }
}

/// Independent animatable camera transform and 2.5D depth channels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum CameraTransformChannelId {
    X,
    Y,
    Zoom,
    Rotation,
    CamZ,
    FocusZ,
}

impl CameraTransformChannelId {
    pub const ALL: [Self; 6] = [Self::X, Self::Y, Self::Zoom, Self::Rotation, Self::CamZ, Self::FocusZ];
    pub const TWO_D: [Self; 4] = [Self::X, Self::Y, Self::Zoom, Self::Rotation];
    pub const DEPTH: [Self; 2] = [Self::CamZ, Self::FocusZ];

    pub const fn id(self) -> &'static str {
        match self {
            Self::X => "x",
            Self::Y => "y",
            Self::Zoom => "zoom",
            Self::Rotation => "rotation",
            Self::CamZ => "camZ",
            Self::FocusZ => "focusZ",
        }
    }

    pub fn from_id(s: &str) -> Option<Self> {
        match s {
            "x" | "X" => Some(Self::X),
            "y" | "Y" => Some(Self::Y),
            "zoom" | "Zoom" => Some(Self::Zoom),
            "rotation" | "rot" | "Rotation" | "Rot" => Some(Self::Rotation),
            "camZ" | "cam_z" | "CamZ" => Some(Self::CamZ),
            "focusZ" | "focus_z" | "FocusZ" => Some(Self::FocusZ),
            _ => None,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::X => "X",
            Self::Y => "Y",
            Self::Zoom => "Zoom",
            Self::Rotation => "Rotation",
            Self::CamZ => "Camera Z",
            Self::FocusZ => "Focus Z",
        }
    }

    pub const fn unit(self) -> &'static str {
        match self {
            Self::X | Self::Y | Self::CamZ | Self::FocusZ => "px",
            Self::Zoom => "x",
            Self::Rotation => "deg",
        }
    }

    /// Returns `(default, min, max)` bounds for this channel.
    pub const fn bounds(self) -> (f32, f32, f32) {
        match self {
            Self::X | Self::Y => (0.0, -MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET),
            Self::Zoom => (1.0, MIN_CAMERA_ZOOM, MAX_CAMERA_ZOOM),
            Self::Rotation => (0.0, -MAX_CAMERA_ROTATION, MAX_CAMERA_ROTATION),
            Self::CamZ | Self::FocusZ => (0.0, -MAX_DEPTH_Z, MAX_DEPTH_Z),
        }
    }

    pub const fn is_depth(self) -> bool {
        matches!(self, Self::CamZ | Self::FocusZ)
    }

    pub const fn is_log_space(self) -> bool {
        matches!(self, Self::Zoom)
    }
}

/// Evaluated 2D camera transform on one frame.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct CameraPose {
    pub x: f32,
    pub y: f32,
    pub zoom: f32,
    pub rotation: f32,
}

impl Default for CameraPose {
    fn default() -> Self {
        Self { x: 0.0, y: 0.0, zoom: 1.0, rotation: 0.0 }
    }
}

impl CameraPose {
    /// True when the pose matches the unmodified full-canvas camera within numerical tolerance.
    pub fn is_identity(self) -> bool {
        self.x.abs() < 1e-4 && self.y.abs() < 1e-4 && (self.zoom - 1.0).abs() < 1e-4 && self.rotation.abs() < 1e-4
    }

    /// Serde helper so identity `base_pose` is omitted from serialized `.pcraft` JSON.
    pub fn is_default_serde(&self) -> bool {
        self.is_identity()
    }

    /// Clamps finite fields and replaces non-finite values with neutral defaults.
    pub fn sanitize(&mut self) {
        self.x = finite_clamp(self.x, 0.0, -MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET);
        self.y = finite_clamp(self.y, 0.0, -MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET);
        self.zoom = finite_clamp(self.zoom, 1.0, MIN_CAMERA_ZOOM, MAX_CAMERA_ZOOM);
        self.rotation = finite_clamp(self.rotation, 0.0, -MAX_CAMERA_ROTATION, MAX_CAMERA_ROTATION);
    }

    /// Feeds canonicalized bit representations into a frame content stamp hasher.
    pub fn hash_into(&self, h: &mut impl Hasher) {
        canon_bits(self.x).hash(h);
        canon_bits(self.y).hash(h);
        canon_bits(self.zoom).hash(h);
        canon_bits(self.rotation).hash(h);
    }

    /// Shared affine mapping output viewport pixels `[0..out_w, 0..out_h]` into document space.
    ///
    /// Uses isotropic scaling `min(dw/ow, dh/oh) / zoom` so mismatched aspect ratios never stretch.
    pub fn doc_from_viewport_affine(self, doc_size: Size, out_size: Size) -> Affine {
        let dw = f64::from(doc_size.width.max(1));
        let dh = f64::from(doc_size.height.max(1));
        let ow = f64::from(out_size.width.max(1));
        let oh = f64::from(out_size.height.max(1));
        let zoom = f64::from(finite_clamp(self.zoom, 1.0, MIN_CAMERA_ZOOM, MAX_CAMERA_ZOOM));
        let ox = f64::from(finite_clamp(self.x, 0.0, -MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET));
        let oy = f64::from(finite_clamp(self.y, 0.0, -MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET));
        let rot = f64::from(finite_clamp(self.rotation, 0.0, -MAX_CAMERA_ROTATION, MAX_CAMERA_ROTATION)).to_radians();

        let iso = (dw / ow).min(dh / oh) / zoom;
        let to_center = Affine::translate(-(ow * 0.5), -(oh * 0.5));
        let scale = Affine { m: [iso, 0.0, 0.0, iso, 0.0, 0.0] };
        let rotate = Affine::rotate(rot);
        let to_doc = Affine::translate(dw * 0.5 + ox, dh * 0.5 + oy);
        to_center.then(&scale).then(&rotate).then(&to_doc)
    }

    /// Four corners `(TL, TR, BR, BL)` of the camera aperture in document space for `out_size`.
    pub fn viewport_corners_for_output(self, doc_size: Size, out_size: Size) -> [[f64; 2]; 4] {
        let w = f64::from(out_size.width.max(1));
        let h = f64::from(out_size.height.max(1));
        let aff = self.doc_from_viewport_affine(doc_size, out_size);
        let pts = [Point::new(0.0, 0.0), Point::new(w, 0.0), Point::new(w, h), Point::new(0.0, h)];
        pts.map(|p| {
            let mapped = aff.apply(p);
            [mapped.x, mapped.y]
        })
    }

    /// Four corners `(TL, TR, BR, BL)` of the camera aperture assuming canvas-matched output size.
    pub fn viewport_corners(self, doc_size: Size) -> [[f64; 2]; 4] {
        self.viewport_corners_for_output(doc_size, doc_size)
    }

    /// Integer document bounding box covering this camera viewport (clamped to `doc_size`).
    pub fn viewport_doc_bounds(self, doc_size: Size, out_size: Size, margin_px: i32) -> Rect {
        let corners = self.viewport_corners_for_output(doc_size, out_size);
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for [x, y] in corners {
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
        }
        if !min_x.is_finite() || !min_y.is_finite() || !max_x.is_finite() || !max_y.is_finite() {
            return Rect::from_size(doc_size);
        }
        let m = margin_px.max(0);
        let x0 = (min_x.floor() as i64).saturating_sub(i64::from(m)).clamp(0, i64::from(doc_size.width)) as i32;
        let y0 = (min_y.floor() as i64).saturating_sub(i64::from(m)).clamp(0, i64::from(doc_size.height)) as i32;
        let x1 = (max_x.ceil() as i64).saturating_add(i64::from(m)).clamp(0, i64::from(doc_size.width)) as i32;
        let y1 = (max_y.ceil() as i64).saturating_add(i64::from(m)).clamp(0, i64::from(doc_size.height)) as i32;
        Rect::new(x0, y0, x1, y1).intersect(&Rect::from_size(doc_size))
    }
}

/// Computes new `(x, y)` camera center offsets so `pivot_doc` remains fixed under zoom/rotation.
pub fn pivot_zoom_rotate_offset(base: CameraPose, doc_size: Size, pivot_doc: [f64; 2], new_zoom: f32, new_rotation: f32) -> (f32, f32) {
    let dw = f64::from(doc_size.width.max(1));
    let dh = f64::from(doc_size.height.max(1));
    let old_zoom = f64::from(finite_clamp(base.zoom, 1.0, MIN_CAMERA_ZOOM, MAX_CAMERA_ZOOM));
    let next_zoom = f64::from(finite_clamp(new_zoom, 1.0, MIN_CAMERA_ZOOM, MAX_CAMERA_ZOOM));
    let old_rot = f64::from(finite_clamp(base.rotation, 0.0, -MAX_CAMERA_ROTATION, MAX_CAMERA_ROTATION)).to_radians();
    let next_rot = f64::from(finite_clamp(new_rotation, 0.0, -MAX_CAMERA_ROTATION, MAX_CAMERA_ROTATION)).to_radians();

    let old_cx = dw * 0.5 + f64::from(finite_clamp(base.x, 0.0, -MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET));
    let old_cy = dh * 0.5 + f64::from(finite_clamp(base.y, 0.0, -MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET));
    let dx = pivot_doc[0] - old_cx;
    let dy = pivot_doc[1] - old_cy;

    // Convert document delta into old unrotated viewport fraction, then project through new pose.
    let (os, oc) = old_rot.sin_cos();
    let local_x = (dx * oc + dy * os) * old_zoom;
    let local_y = (-dx * os + dy * oc) * old_zoom;

    let (ns, nc) = next_rot.sin_cos();
    let new_dx = (local_x * nc - local_y * ns) / next_zoom;
    let new_dy = (local_x * ns + local_y * nc) / next_zoom;

    let nx = finite_clamp((pivot_doc[0] - new_dx - dw * 0.5) as f32, base.x, -MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET);
    let ny = finite_clamp((pivot_doc[1] - new_dy - dh * 0.5) as f32, base.y, -MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET);
    (nx, ny)
}

/// Evaluated 2.5D camera depth pose (`cam_z` dolly position and `focus_z` focal plane) on one frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct CameraDepthPose {
    pub cam_z: f32,
    pub focus_z: f32,
}

impl CameraDepthPose {
    /// True when both `cam_z` and `focus_z` sit at the neutral stage plane (`0.0`) within tolerance.
    pub fn is_neutral(self) -> bool {
        self.cam_z.abs() < 1e-4 && self.focus_z.abs() < 1e-4
    }

    /// Feeds canonicalized bit representations into a frame content stamp hasher.
    pub fn hash_into(&self, h: &mut impl Hasher) {
        canon_bits(self.cam_z).hash(h);
        canon_bits(self.focus_z).hash(h);
    }
}

/// One animated 2.5D camera depth keyframe at 0-based `frame`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct CameraDepthKey {
    pub frame: usize,
    pub cam_z: f32,
    pub focus_z: f32,
    pub interp: CameraInterp,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interp_cam_z: Option<CameraInterp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interp_focus_z: Option<CameraInterp>,
}

impl Default for CameraDepthKey {
    fn default() -> Self {
        Self {
            frame: 0,
            cam_z: 0.0,
            focus_z: 0.0,
            interp: CameraInterp::EaseInOut,
            interp_cam_z: None,
            interp_focus_z: None,
        }
    }
}

impl CameraDepthKey {
    /// Clamps depth values into valid bounds and sanitizes easing curves.
    pub fn sanitize(&mut self) {
        self.cam_z = clamp_depth_z(self.cam_z);
        self.focus_z = clamp_depth_z(self.focus_z);
        self.interp = self.interp.sanitized();
        self.interp_cam_z = self.interp_cam_z.map(CameraInterp::sanitized);
        self.interp_focus_z = self.interp_focus_z.map(CameraInterp::sanitized);
    }

    pub fn effective_interp_cam_z(&self) -> CameraInterp {
        self.interp_cam_z.unwrap_or(self.interp).sanitized()
    }

    pub fn effective_interp_focus_z(&self) -> CameraInterp {
        self.interp_focus_z.unwrap_or(self.interp).sanitized()
    }

    /// Extracts the clamped depth pose of this keyframe.
    pub fn pose(&self) -> CameraDepthPose {
        CameraDepthPose { cam_z: clamp_depth_z(self.cam_z), focus_z: clamp_depth_z(self.focus_z) }
    }

    fn hash_into(&self, h: &mut impl Hasher) {
        self.frame.hash(h);
        canon_bits(self.cam_z).hash(h);
        canon_bits(self.focus_z).hash(h);
        self.interp.hash(h);
        self.interp_cam_z.hash(h);
        self.interp_focus_z.hash(h);
    }
}

/// Distance-driven Depth of Field (DoF) settings stored per camera track.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct CameraDof {
    pub enabled: bool,
    pub focus_z: f32,
    pub focus_band: f32,
    pub aperture: f32,
    pub max_blur_radius: f32,
}

impl Default for CameraDof {
    fn default() -> Self {
        Self {
            enabled: false,
            focus_z: 0.0,
            focus_band: DEFAULT_DOF_FOCUS_BAND,
            aperture: DEFAULT_DOF_APERTURE,
            max_blur_radius: DEFAULT_DOF_MAX_BLUR,
        }
    }
}

impl CameraDof {
    pub fn sanitize(&mut self) {
        self.focus_z = clamp_depth_z(self.focus_z);
        self.focus_band = finite_clamp(self.focus_band, DEFAULT_DOF_FOCUS_BAND, 0.0, MAX_DEPTH_Z);
        self.aperture = finite_clamp(self.aperture, DEFAULT_DOF_APERTURE, 0.0, MAX_DOF_APERTURE);
        self.max_blur_radius = finite_clamp(self.max_blur_radius, DEFAULT_DOF_MAX_BLUR, 0.0, MAX_DOF_BLUR_RADIUS);
    }

    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    pub fn hash_into(&self, h: &mut impl Hasher) {
        self.enabled.hash(h);
        if self.enabled {
            canon_bits(self.focus_z).hash(h);
            canon_bits(self.focus_band).hash(h);
            canon_bits(self.aperture).hash(h);
            canon_bits(self.max_blur_radius).hash(h);
        }
    }
}

/// Atmospheric Depth Haze settings stored per camera track.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct CameraHaze {
    pub enabled: bool,
    pub start_z: f32,
    pub end_z: f32,
    pub density: f32,
    pub color_rgb: [f32; 3],
}

impl Default for CameraHaze {
    fn default() -> Self {
        Self {
            enabled: false,
            start_z: DEFAULT_HAZE_START_Z,
            end_z: DEFAULT_HAZE_END_Z,
            density: DEFAULT_HAZE_DENSITY,
            color_rgb: DEFAULT_HAZE_COLOR_RGB,
        }
    }
}

impl CameraHaze {
    pub fn sanitize(&mut self) {
        self.start_z = clamp_depth_z(self.start_z);
        self.end_z = clamp_depth_z(self.end_z).max((self.start_z + 1.0).min(MAX_DEPTH_Z));
        self.density = finite_clamp(self.density, DEFAULT_HAZE_DENSITY, 0.0, 1.0);
        for (ch, &def) in self.color_rgb.iter_mut().zip(&DEFAULT_HAZE_COLOR_RGB) {
            *ch = finite_clamp(*ch, def, 0.0, 1.0);
        }
    }

    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    pub fn hash_into(&self, h: &mut impl Hasher) {
        self.enabled.hash(h);
        if self.enabled {
            canon_bits(self.start_z).hash(h);
            canon_bits(self.end_z).hash(h);
            canon_bits(self.density).hash(h);
            for ch in self.color_rgb {
                canon_bits(ch).hash(h);
            }
        }
    }
}

/// Evaluated deterministic 2.5D projection metrics for one layer on one frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayerDepthProjection {
    pub optical_distance: f32,
    pub scale: f32,
    pub parallax_factor: f32,
    pub near_alpha: f32,
    pub blur_radius_px: f32,
    pub haze_factor: f32,
    pub visible: bool,
}

/// 2.5D Multiplane depth, DoF, atmospheric haze, and animated depth track stored per camera.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct CameraMultiplane {
    pub enabled: bool,
    pub focal_length_mm: f32,
    pub near_clip: f32,
    pub cam_z: f32,
    pub dof: CameraDof,
    pub haze: CameraHaze,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub depth_keys: Vec<CameraDepthKey>,
    #[serde(default, skip_serializing_if = "ScalarTrack::is_empty")]
    pub cam_z_track: ScalarTrack,
    #[serde(default, skip_serializing_if = "ScalarTrack::is_empty")]
    pub focus_z_track: ScalarTrack,
}

impl Default for CameraMultiplane {
    fn default() -> Self {
        Self {
            enabled: false,
            focal_length_mm: DEFAULT_FOCAL_LENGTH_MM,
            near_clip: DEFAULT_NEAR_CLIP,
            cam_z: 0.0,
            dof: CameraDof::default(),
            haze: CameraHaze::default(),
            depth_keys: Vec::new(),
            cam_z_track: ScalarTrack::default(),
            focus_z_track: ScalarTrack::default(),
        }
    }
}

impl CameraMultiplane {
    /// Exact default check so default 2D tracks omit `multiplane` when serialized to JSON.
    pub fn is_default(&self) -> bool {
        !self.enabled
            && self.focal_length_mm == DEFAULT_FOCAL_LENGTH_MM
            && self.near_clip == DEFAULT_NEAR_CLIP
            && self.cam_z == 0.0
            && self.dof.is_default()
            && self.haze.is_default()
            && self.depth_keys.is_empty()
            && self.cam_z_track.is_empty()
            && self.focus_z_track.is_empty()
    }

    /// Migrates legacy coupled `depth_keys` into independent `cam_z_track` and `focus_z_track`.
    pub fn ensure_depth_migrated(&mut self) {
        if self.cam_z_track.is_empty() && self.focus_z_track.is_empty() && !self.depth_keys.is_empty() {
            for key in &self.depth_keys {
                let mut k = key.clone();
                k.sanitize();
                let f = (k.frame.min(u32::MAX as usize)) as u32;
                self.cam_z_track.set_key(
                    ScalarKey { frame: f, value: k.cam_z, interp: k.effective_interp_cam_z(), breakdown: false },
                    0.0,
                    -MAX_DEPTH_Z,
                    MAX_DEPTH_Z,
                );
                self.focus_z_track.set_key(
                    ScalarKey { frame: f, value: k.focus_z, interp: k.effective_interp_focus_z(), breakdown: false },
                    0.0,
                    -MAX_DEPTH_Z,
                    MAX_DEPTH_Z,
                );
            }
            self.depth_keys.clear();
        }
    }

    /// True when either independent depth track or unmigrated legacy depth keys contain a keyframe.
    pub fn has_any_depth_keys(&self) -> bool {
        !self.cam_z_track.is_empty() || !self.focus_z_track.is_empty() || !self.depth_keys.is_empty()
    }

    /// Sorted deduplicated union of all depth keyframe numbers.
    pub fn all_depth_key_frames(&self) -> Vec<u32> {
        let mut frames = Vec::new();
        for k in &self.cam_z_track.keys {
            frames.push(k.frame);
        }
        for k in &self.focus_z_track.keys {
            frames.push(k.frame);
        }
        for k in &self.depth_keys {
            frames.push(k.frame.min(u32::MAX as usize) as u32);
        }
        frames.sort_unstable();
        frames.dedup();
        frames
    }

    /// Sanitizes all fields, migrates legacy `depth_keys`, and normalizes independent depth tracks.
    pub fn normalize(&mut self) {
        self.focal_length_mm = finite_clamp(self.focal_length_mm, DEFAULT_FOCAL_LENGTH_MM, MIN_FOCAL_LENGTH_MM, MAX_FOCAL_LENGTH_MM);
        self.near_clip = finite_clamp(self.near_clip, DEFAULT_NEAR_CLIP, MIN_NEAR_CLIP, MAX_NEAR_CLIP);
        self.cam_z = clamp_depth_z(self.cam_z);
        self.dof.sanitize();
        self.haze.sanitize();
        for key in &mut self.depth_keys {
            key.sanitize();
        }
        self.depth_keys.sort_by_key(|k| k.frame);
        let mut deduped: Vec<CameraDepthKey> = Vec::with_capacity(self.depth_keys.len().min(MAX_CAMERA_KEYS));
        for key in self.depth_keys.drain(..) {
            if let Some(last) = deduped.last_mut()
                && last.frame == key.frame
            {
                *last = key;
            } else if deduped.len() < MAX_CAMERA_KEYS {
                deduped.push(key);
            }
        }
        self.depth_keys = deduped;
        self.ensure_depth_migrated();
        self.cam_z_track.normalize(0.0, -MAX_DEPTH_Z, MAX_DEPTH_Z);
        self.focus_z_track.normalize(0.0, -MAX_DEPTH_Z, MAX_DEPTH_Z);
    }

    /// Feeds canonicalized multiplane settings into a frame content stamp hasher.
    pub fn hash_into(&self, h: &mut impl Hasher) {
        self.enabled.hash(h);
        if self.enabled {
            canon_bits(self.focal_length_mm).hash(h);
            canon_bits(self.near_clip).hash(h);
            canon_bits(self.cam_z).hash(h);
            self.dof.hash_into(h);
            self.haze.hash_into(h);
            self.depth_keys.len().hash(h);
            for key in &self.depth_keys {
                key.hash_into(h);
            }
            self.cam_z_track.hash_into(h);
            self.focus_z_track.hash_into(h);
        }
    }

    /// Inserts or replaces a coupled depth keyframe on both independent depth tracks.
    pub fn set_depth_key(&mut self, mut key: CameraDepthKey) {
        key.sanitize();
        self.ensure_depth_migrated();
        let f = key.frame.min(u32::MAX as usize) as u32;
        self.cam_z_track.set_key(
            ScalarKey { frame: f, value: key.cam_z, interp: key.effective_interp_cam_z(), breakdown: false },
            0.0,
            -MAX_DEPTH_Z,
            MAX_DEPTH_Z,
        );
        self.focus_z_track.set_key(
            ScalarKey { frame: f, value: key.focus_z, interp: key.effective_interp_focus_z(), breakdown: false },
            0.0,
            -MAX_DEPTH_Z,
            MAX_DEPTH_Z,
        );
    }

    /// Removes the depth keyframe at `frame` from both depth tracks, returning true if present.
    pub fn remove_depth_key(&mut self, frame: usize) -> bool {
        self.ensure_depth_migrated();
        let f = frame.min(u32::MAX as usize) as u32;
        let a = self.cam_z_track.delete_key(f);
        let b = self.focus_z_track.delete_key(f);
        let before = self.depth_keys.len();
        self.depth_keys.retain(|k| k.frame != frame);
        a || b || self.depth_keys.len() != before
    }

    /// Evaluates the interpolated 2.5D depth pose (`cam_z`, `focus_z`) at fractional `frame`.
    pub fn eval_depth_at_f64(&self, frame: f64) -> CameraDepthPose {
        if !self.cam_z_track.is_empty() || !self.focus_z_track.is_empty() {
            let cam_z = if self.cam_z_track.is_empty() {
                clamp_depth_z(self.cam_z)
            } else {
                self.cam_z_track.eval_at_f64(frame, self.cam_z, -MAX_DEPTH_Z, MAX_DEPTH_Z)
            };
            let focus_z = if self.focus_z_track.is_empty() {
                clamp_depth_z(self.dof.focus_z)
            } else {
                self.focus_z_track.eval_at_f64(frame, self.dof.focus_z, -MAX_DEPTH_Z, MAX_DEPTH_Z)
            };
            return CameraDepthPose { cam_z: clamp_depth_z(cam_z), focus_z: clamp_depth_z(focus_z) };
        }
        if self.depth_keys.is_empty() {
            return CameraDepthPose { cam_z: clamp_depth_z(self.cam_z), focus_z: clamp_depth_z(self.dof.focus_z) };
        }
        let f = if frame.is_finite() { frame.max(0.0) } else { 0.0 };
        let idx = self.depth_keys.partition_point(|k| (k.frame as f64) <= f);
        if idx == 0 {
            return self.depth_keys.first().map_or_else(CameraDepthPose::default, CameraDepthKey::pose);
        }
        if idx >= self.depth_keys.len() {
            return self.depth_keys.last().map_or_else(CameraDepthPose::default, CameraDepthKey::pose);
        }
        let (Some(a), Some(b)) = (self.depth_keys.get(idx - 1), self.depth_keys.get(idx)) else {
            return CameraDepthPose::default();
        };
        let span = b.frame.saturating_sub(a.frame);
        if span == 0 {
            return a.pose();
        }
        let raw_t = ((f - (a.frame as f64)) / (span as f64)).clamp(0.0, 1.0);
        let u_cam = a.effective_interp_cam_z().eval_f64(raw_t);
        let u_focus = a.effective_interp_focus_z().eval_f64(raw_t);
        let pa = a.pose();
        let pb = b.pose();
        let cam_z = f64::from(pa.cam_z) + (f64::from(pb.cam_z) - f64::from(pa.cam_z)) * u_cam;
        let focus_z = f64::from(pa.focus_z) + (f64::from(pb.focus_z) - f64::from(pa.focus_z)) * u_focus;
        CameraDepthPose { cam_z: clamp_depth_z(cam_z as f32), focus_z: clamp_depth_z(focus_z as f32) }
    }

    /// Evaluates the interpolated 2.5D depth pose (`cam_z`, `focus_z`) at integer `frame`.
    pub fn eval_depth_at(&self, frame: usize) -> CameraDepthPose {
        self.eval_depth_at_f64(frame as f64)
    }

    /// Reference viewing distance from camera to the neutral Z=0 stage plane in document pixels.
    pub fn reference_distance(&self, doc_width: f32) -> f32 {
        let focal = finite_clamp(self.focal_length_mm, DEFAULT_FOCAL_LENGTH_MM, MIN_FOCAL_LENGTH_MM, MAX_FOCAL_LENGTH_MM);
        let w = if doc_width.is_finite() { doc_width.max(1.0) } else { 1.0 };
        (focal / FULL_FRAME_SENSOR_MM) * w
    }

    /// Deterministic 2.5D projection of a layer at `layer_z` under `depth_pose` using `self.haze`.
    ///
    /// Coordinate convention: `Z = 0.0` neutral stage, `Z < 0.0` Near/Foreground,
    /// `Z > 0.0` Far/Background, `cam_z > 0.0` Dolly Push-In.
    pub fn project_layer(&self, doc_width: f32, layer_z: f32, maintain_size: bool, depth_pose: CameraDepthPose) -> LayerDepthProjection {
        self.project_layer_with_haze(doc_width, layer_z, maintain_size, depth_pose, self.haze)
    }

    /// Deterministic 2.5D projection of a layer at `layer_z` using an explicit evaluated `haze`.
    pub fn project_layer_with_haze(
        &self,
        doc_width: f32,
        layer_z: f32,
        maintain_size: bool,
        depth_pose: CameraDepthPose,
        haze: CameraHaze,
    ) -> LayerDepthProjection {
        let ref_d = self.reference_distance(doc_width);
        if !self.enabled {
            return LayerDepthProjection {
                optical_distance: ref_d,
                scale: 1.0,
                parallax_factor: 1.0,
                near_alpha: 1.0,
                blur_radius_px: 0.0,
                haze_factor: 0.0,
                visible: true,
            };
        }
        let near_clip = finite_clamp(self.near_clip, DEFAULT_NEAR_CLIP, MIN_NEAR_CLIP, MAX_NEAR_CLIP);
        let lz = clamp_depth_z(layer_z);
        let cz = clamp_depth_z(depth_pose.cam_z);
        let optical_distance = ref_d + lz - cz;
        if optical_distance <= near_clip {
            return LayerDepthProjection {
                optical_distance,
                scale: 0.0,
                parallax_factor: 0.0,
                near_alpha: 0.0,
                blur_radius_px: 0.0,
                haze_factor: 0.0,
                visible: false,
            };
        }
        let fade_end = near_clip * 1.5;
        let t_clip = ((optical_distance - near_clip) / (fade_end - near_clip).max(1e-4)).clamp(0.0, 1.0);
        let near_alpha = t_clip * t_clip * (3.0 - 2.0 * t_clip);
        let parallax_factor = ref_d / optical_distance;
        let scale = if maintain_size { (ref_d + lz).max(near_clip) / optical_distance } else { parallax_factor };
        let blur_radius_px = self.eval_dof_blur(ref_d, lz, clamp_depth_z(depth_pose.focus_z));
        let haze_factor = Self::eval_haze_factor_with(haze, lz);
        LayerDepthProjection { optical_distance, scale, parallax_factor, near_alpha, blur_radius_px, haze_factor, visible: true }
    }

    fn eval_dof_blur(&self, ref_d: f32, lz: f32, fz: f32) -> f32 {
        let aperture = finite_clamp(self.dof.aperture, DEFAULT_DOF_APERTURE, 0.0, MAX_DOF_APERTURE);
        let max_blur = finite_clamp(self.dof.max_blur_radius, DEFAULT_DOF_MAX_BLUR, 0.0, MAX_DOF_BLUR_RADIUS);
        if !self.dof.enabled || aperture <= 0.0 || max_blur <= 0.0 {
            return 0.0;
        }
        let focus_band = finite_clamp(self.dof.focus_band, DEFAULT_DOF_FOCUS_BAND, 0.0, MAX_DEPTH_Z);
        let excess = ((lz - fz).abs() - focus_band).max(0.0);
        ((excess / ref_d.max(1.0)) * (aperture / DEFAULT_DOF_APERTURE) * max_blur).clamp(0.0, max_blur)
    }

    /// Evaluates atmospheric haze blend factor `[0..=1]` at stage depth `lz` for `haze`.
    pub fn eval_haze_factor_with(haze: CameraHaze, lz: f32) -> f32 {
        let density = finite_clamp(haze.density, DEFAULT_HAZE_DENSITY, 0.0, 1.0);
        if !haze.enabled || density <= 0.0 {
            return 0.0;
        }
        let start_z = clamp_depth_z(haze.start_z);
        let end_z = clamp_depth_z(haze.end_z);
        let t = ((lz - start_z) / (end_z - start_z).max(1.0)).clamp(0.0, 1.0);
        let s = t * t * (3.0 - 2.0 * t);
        (s * density).clamp(0.0, 1.0)
    }
}

/// Anime HDR Bloom / Glow post-processing settings stored per camera track.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct CameraBloom {
    pub enabled: bool,
    pub threshold: f32,
    pub soft_knee: f32,
    pub intensity: f32,
    pub radius_px: f32,
    pub tint_rgb: [f32; 3],
}

impl Default for CameraBloom {
    fn default() -> Self {
        Self {
            enabled: false,
            threshold: 0.72,
            soft_knee: 0.35,
            intensity: 0.65,
            radius_px: 24.0,
            tint_rgb: [1.0, 0.96, 0.90],
        }
    }
}

impl CameraBloom {
    pub fn sanitize(&mut self) {
        let def = Self::default();
        self.threshold = finite_clamp(self.threshold, def.threshold, 0.0, 1.0);
        self.soft_knee = finite_clamp(self.soft_knee, def.soft_knee, 0.0, 1.0);
        self.intensity = finite_clamp(self.intensity, def.intensity, 0.0, MAX_POST_FX_BLOOM_INTENSITY);
        self.radius_px = finite_clamp(self.radius_px, def.radius_px, MIN_POST_FX_BLOOM_RADIUS_PX, MAX_POST_FX_BLOOM_RADIUS_PX);
        for (ch, d) in self.tint_rgb.iter_mut().zip(def.tint_rgb) {
            *ch = finite_clamp(*ch, d, 0.0, 1.0);
        }
    }

    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    pub fn hash_into(&self, h: &mut impl Hasher) {
        self.enabled.hash(h);
        if self.enabled {
            canon_bits(self.threshold).hash(h);
            canon_bits(self.soft_knee).hash(h);
            canon_bits(self.intensity).hash(h);
            canon_bits(self.radius_px).hash(h);
            for ch in self.tint_rgb {
                canon_bits(ch).hash(h);
            }
        }
    }
}

/// Chromatic Aberration post-processing settings stored per camera track.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct CameraChromaticAberration {
    pub enabled: bool,
    pub strength_px: f32,
    pub radial: bool,
}

impl Default for CameraChromaticAberration {
    fn default() -> Self {
        Self { enabled: false, strength_px: 2.5, radial: true }
    }
}

impl CameraChromaticAberration {
    pub fn sanitize(&mut self) {
        let def = Self::default();
        self.strength_px = finite_clamp(self.strength_px, def.strength_px, 0.0, MAX_POST_FX_CA_STRENGTH_PX);
    }

    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    pub fn hash_into(&self, h: &mut impl Hasher) {
        self.enabled.hash(h);
        if self.enabled {
            canon_bits(self.strength_px).hash(h);
            self.radial.hash(h);
        }
    }
}

/// Optical Vignette post-processing settings stored per camera track.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct CameraVignette {
    pub enabled: bool,
    pub intensity: f32,
    pub roundness: f32,
    pub feather: f32,
    pub color_rgb: [f32; 3],
}

impl Default for CameraVignette {
    fn default() -> Self {
        Self {
            enabled: false,
            intensity: 0.38,
            roundness: 0.75,
            feather: 0.55,
            color_rgb: [0.0, 0.0, 0.0],
        }
    }
}

impl CameraVignette {
    pub fn sanitize(&mut self) {
        let def = Self::default();
        self.intensity = finite_clamp(self.intensity, def.intensity, 0.0, 1.0);
        self.roundness = finite_clamp(self.roundness, def.roundness, 0.0, 1.0);
        self.feather = finite_clamp(self.feather, def.feather, 0.05, 1.0);
        for (ch, d) in self.color_rgb.iter_mut().zip(def.color_rgb) {
            *ch = finite_clamp(*ch, d, 0.0, 1.0);
        }
    }

    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    pub fn hash_into(&self, h: &mut impl Hasher) {
        self.enabled.hash(h);
        if self.enabled {
            canon_bits(self.intensity).hash(h);
            canon_bits(self.roundness).hash(h);
            canon_bits(self.feather).hash(h);
            for ch in self.color_rgb {
                canon_bits(ch).hash(h);
            }
        }
    }
}

/// Deterministic Film Grain post-processing settings stored per camera track.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct CameraFilmGrain {
    pub enabled: bool,
    pub amount: f32,
    pub size: f32,
    pub colored: bool,
    pub animated: bool,
    pub seed: u64,
}

impl Default for CameraFilmGrain {
    fn default() -> Self {
        Self {
            enabled: false,
            amount: 0.12,
            size: 1.25,
            colored: false,
            animated: true,
            seed: 1,
        }
    }
}

impl CameraFilmGrain {
    pub fn sanitize(&mut self) {
        let def = Self::default();
        self.amount = finite_clamp(self.amount, def.amount, 0.0, 1.0);
        self.size = finite_clamp(self.size, def.size, MIN_POST_FX_GRAIN_SIZE, MAX_POST_FX_GRAIN_SIZE);
    }

    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    pub fn hash_into(&self, h: &mut impl Hasher) {
        self.enabled.hash(h);
        if self.enabled {
            canon_bits(self.amount).hash(h);
            canon_bits(self.size).hash(h);
            self.colored.hash(h);
            self.animated.hash(h);
            self.seed.hash(h);
        }
    }
}

/// Cinema Letterbox bar post-processing settings stored per camera track.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct CameraLetterbox {
    pub enabled: bool,
    pub height_pct: f32,
    pub opacity: f32,
    pub color_rgb: [f32; 3],
}

impl Default for CameraLetterbox {
    fn default() -> Self {
        Self {
            enabled: false,
            height_pct: 12.0,
            opacity: 1.0,
            color_rgb: [0.0, 0.0, 0.0],
        }
    }
}

impl CameraLetterbox {
    pub fn sanitize(&mut self) {
        let def = Self::default();
        self.height_pct = finite_clamp(self.height_pct, def.height_pct, 0.0, MAX_POST_FX_LETTERBOX_PCT);
        self.opacity = finite_clamp(self.opacity, def.opacity, 0.0, 1.0);
        for (ch, d) in self.color_rgb.iter_mut().zip(def.color_rgb) {
            *ch = finite_clamp(*ch, d, 0.0, 1.0);
        }
    }

    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    pub fn hash_into(&self, h: &mut impl Hasher) {
        self.enabled.hash(h);
        if self.enabled {
            canon_bits(self.height_pct).hash(h);
            canon_bits(self.opacity).hash(h);
            for ch in self.color_rgb {
                canon_bits(ch).hash(h);
            }
        }
    }
}

/// Camera-level cinematic Post-FX stack stored per camera track.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct CameraPostFx {
    pub enabled: bool,
    pub bloom: CameraBloom,
    pub chromatic_aberration: CameraChromaticAberration,
    pub vignette: CameraVignette,
    pub film_grain: CameraFilmGrain,
    pub letterbox: CameraLetterbox,
}

impl CameraPostFx {
    /// True when at least one sub-effect is enabled.
    pub fn has_any_effect(&self) -> bool {
        self.bloom.enabled
            || self.chromatic_aberration.enabled
            || self.vignette.enabled
            || self.film_grain.enabled
            || self.letterbox.enabled
    }

    /// True when the master switch and at least one sub-effect are enabled.
    pub fn is_active(&self) -> bool {
        self.enabled && self.has_any_effect()
    }

    /// Exact default check so default tracks omit `postFx` when serialized to JSON.
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// Sanitizes all 5 sub-effect structs into safe bounded ranges.
    pub fn sanitize(&mut self) {
        self.bloom.sanitize();
        self.chromatic_aberration.sanitize();
        self.vignette.sanitize();
        self.film_grain.sanitize();
        self.letterbox.sanitize();
    }

    /// Feeds canonicalized Post-FX settings into a frame content stamp hasher.
    pub fn hash_into(&self, h: &mut impl Hasher) {
        self.enabled.hash(h);
        if self.enabled {
            self.bloom.hash_into(h);
            self.chromatic_aberration.hash_into(h);
            self.vignette.hash_into(h);
            self.film_grain.hash_into(h);
            self.letterbox.hash_into(h);
        }
    }
}

/// Visual style of deterministic analytical 2.5D camera particles.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ParticleKind {
    Rain,
    #[default]
    Snow,
    Dust,
    Sakura,
    Embers,
    WindMist,
}

/// Deterministic analytical 2.5D particle & atmosphere settings stored per camera track.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct CameraParticles {
    pub enabled: bool,
    pub kind: ParticleKind,
    pub count: u16,
    pub size_px: f32,
    pub opacity: f32,
    pub speed_px_s: f32,
    pub wind_px_s: f32,
    pub turbulence_px: f32,
    #[serde(default)]
    pub gust_strength: f32,
    #[serde(default)]
    pub swirl_strength: f32,
    pub z_min: f32,
    pub z_max: f32,
    pub color_rgb: [f32; 3],
    pub secondary_color_rgb: [f32; 3],
    pub additive: bool,
    pub seed: u64,
}

impl Default for CameraParticles {
    fn default() -> Self {
        Self {
            enabled: false,
            kind: ParticleKind::Snow,
            count: 180,
            size_px: 5.0,
            opacity: 0.85,
            speed_px_s: 110.0,
            wind_px_s: 25.0,
            turbulence_px: 24.0,
            gust_strength: 0.0,
            swirl_strength: 0.0,
            z_min: -300.0,
            z_max: 500.0,
            color_rgb: [0.95, 0.97, 1.0],
            secondary_color_rgb: [0.82, 0.90, 1.0],
            additive: false,
            seed: 1,
        }
    }
}

impl CameraParticles {
    /// True when particles are enabled with non-zero count and visible opacity.
    pub fn is_active(&self) -> bool {
        self.enabled && self.count > 0 && self.opacity > 1e-4
    }

    /// Exact default check so default tracks omit `particles` when serialized to JSON.
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// Clamps every field into safe bounded ranges and guarantees `z_max >= z_min`.
    pub fn sanitize(&mut self) {
        let def = Self::default();
        self.count = self.count.min(MAX_PARTICLE_COUNT);
        self.size_px = finite_clamp(self.size_px, def.size_px, MIN_PARTICLE_SIZE_PX, MAX_PARTICLE_SIZE_PX);
        self.opacity = finite_clamp(self.opacity, def.opacity, 0.0, 1.0);
        self.speed_px_s = finite_clamp(self.speed_px_s, def.speed_px_s, -MAX_PARTICLE_SPEED_PX_S, MAX_PARTICLE_SPEED_PX_S);
        self.wind_px_s = finite_clamp(self.wind_px_s, def.wind_px_s, -MAX_PARTICLE_SPEED_PX_S, MAX_PARTICLE_SPEED_PX_S);
        self.turbulence_px = finite_clamp(self.turbulence_px, def.turbulence_px, 0.0, MAX_PARTICLE_TURBULENCE_PX);
        self.gust_strength = finite_clamp(self.gust_strength, def.gust_strength, 0.0, 1.0);
        self.swirl_strength = finite_clamp(self.swirl_strength, def.swirl_strength, 0.0, 1.0);
        self.z_min = clamp_depth_z(self.z_min);
        self.z_max = clamp_depth_z(self.z_max).max(self.z_min);
        for (ch, d) in self.color_rgb.iter_mut().zip(def.color_rgb) {
            *ch = finite_clamp(*ch, d, 0.0, 1.0);
        }
        for (ch, d) in self.secondary_color_rgb.iter_mut().zip(def.secondary_color_rgb) {
            *ch = finite_clamp(*ch, d, 0.0, 1.0);
        }
    }

    /// Feeds canonicalized particle settings into a frame content stamp hasher.
    pub fn hash_into(&self, h: &mut impl Hasher) {
        self.enabled.hash(h);
        if self.enabled {
            (self.kind as u8).hash(h);
            self.count.min(MAX_PARTICLE_COUNT).hash(h);
            canon_bits(self.size_px).hash(h);
            canon_bits(self.opacity).hash(h);
            canon_bits(self.speed_px_s).hash(h);
            canon_bits(self.wind_px_s).hash(h);
            canon_bits(self.turbulence_px).hash(h);
            canon_bits(self.gust_strength).hash(h);
            canon_bits(self.swirl_strength).hash(h);
            canon_bits(self.z_min).hash(h);
            canon_bits(self.z_max).hash(h);
            for ch in self.color_rgb {
                canon_bits(ch).hash(h);
            }
            for ch in self.secondary_color_rgb {
                canon_bits(ch).hash(h);
            }
            self.additive.hash(h);
            self.seed.hash(h);
        }
    }
}

/// Slot identifier for one of the 4 independent 2.5D particle layers (`L1..=L4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ParticleLayerSlot {
    L1 = 0,
    L2 = 1,
    L3 = 2,
    L4 = 3,
}

impl ParticleLayerSlot {
    pub const ALL: [Self; MAX_PARTICLE_LAYERS] = [Self::L1, Self::L2, Self::L3, Self::L4];

    pub const fn from_index(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(Self::L1),
            1 => Some(Self::L2),
            2 => Some(Self::L3),
            3 => Some(Self::L4),
            _ => None,
        }
    }

    pub const fn index(self) -> usize {
        self as usize
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::L1 => "L1",
            Self::L2 => "L2",
            Self::L3 => "L3",
            Self::L4 => "L4",
        }
    }
}

/// Stable identifier for a keyable camera atmosphere, particle, Post-FX, or handheld scalar channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CameraFxChannelId {
    ParticleWind(ParticleLayerSlot),
    ParticleSpeed(ParticleLayerSlot),
    ParticleGust(ParticleLayerSlot),
    ParticleSwirl(ParticleLayerSlot),
    ParticleOpacity(ParticleLayerSlot),
    ParticleTurbulence(ParticleLayerSlot),
    ParticleCount(ParticleLayerSlot),
    HazeDensity,
    HazeStartZ,
    HazeEndZ,
    BloomIntensity,
    BloomThreshold,
    BloomRadius,
    CaStrength,
    VignetteIntensity,
    GrainAmount,
    LetterboxHeight,
    HandheldXAmp,
    HandheldYAmp,
}

impl CameraFxChannelId {
    pub const ALL: &'static [Self] = &[
        Self::ParticleWind(ParticleLayerSlot::L1),
        Self::ParticleSpeed(ParticleLayerSlot::L1),
        Self::ParticleGust(ParticleLayerSlot::L1),
        Self::ParticleSwirl(ParticleLayerSlot::L1),
        Self::ParticleOpacity(ParticleLayerSlot::L1),
        Self::ParticleTurbulence(ParticleLayerSlot::L1),
        Self::ParticleCount(ParticleLayerSlot::L1),
        Self::ParticleWind(ParticleLayerSlot::L2),
        Self::ParticleSpeed(ParticleLayerSlot::L2),
        Self::ParticleGust(ParticleLayerSlot::L2),
        Self::ParticleSwirl(ParticleLayerSlot::L2),
        Self::ParticleOpacity(ParticleLayerSlot::L2),
        Self::ParticleTurbulence(ParticleLayerSlot::L2),
        Self::ParticleCount(ParticleLayerSlot::L2),
        Self::ParticleWind(ParticleLayerSlot::L3),
        Self::ParticleSpeed(ParticleLayerSlot::L3),
        Self::ParticleGust(ParticleLayerSlot::L3),
        Self::ParticleSwirl(ParticleLayerSlot::L3),
        Self::ParticleOpacity(ParticleLayerSlot::L3),
        Self::ParticleTurbulence(ParticleLayerSlot::L3),
        Self::ParticleCount(ParticleLayerSlot::L3),
        Self::ParticleWind(ParticleLayerSlot::L4),
        Self::ParticleSpeed(ParticleLayerSlot::L4),
        Self::ParticleGust(ParticleLayerSlot::L4),
        Self::ParticleSwirl(ParticleLayerSlot::L4),
        Self::ParticleOpacity(ParticleLayerSlot::L4),
        Self::ParticleTurbulence(ParticleLayerSlot::L4),
        Self::ParticleCount(ParticleLayerSlot::L4),
        Self::HazeDensity,
        Self::HazeStartZ,
        Self::HazeEndZ,
        Self::BloomIntensity,
        Self::BloomThreshold,
        Self::BloomRadius,
        Self::CaStrength,
        Self::VignetteIntensity,
        Self::GrainAmount,
        Self::LetterboxHeight,
        Self::HandheldXAmp,
        Self::HandheldYAmp,
    ];

    /// Stable camelCase string ID used for JSON map keys and engine commands.
    pub const fn id(self) -> &'static str {
        match self {
            Self::ParticleWind(ParticleLayerSlot::L1) => "p1Wind",
            Self::ParticleWind(ParticleLayerSlot::L2) => "p2Wind",
            Self::ParticleWind(ParticleLayerSlot::L3) => "p3Wind",
            Self::ParticleWind(ParticleLayerSlot::L4) => "p4Wind",
            Self::ParticleSpeed(ParticleLayerSlot::L1) => "p1Speed",
            Self::ParticleSpeed(ParticleLayerSlot::L2) => "p2Speed",
            Self::ParticleSpeed(ParticleLayerSlot::L3) => "p3Speed",
            Self::ParticleSpeed(ParticleLayerSlot::L4) => "p4Speed",
            Self::ParticleGust(ParticleLayerSlot::L1) => "p1Gust",
            Self::ParticleGust(ParticleLayerSlot::L2) => "p2Gust",
            Self::ParticleGust(ParticleLayerSlot::L3) => "p3Gust",
            Self::ParticleGust(ParticleLayerSlot::L4) => "p4Gust",
            Self::ParticleSwirl(ParticleLayerSlot::L1) => "p1Swirl",
            Self::ParticleSwirl(ParticleLayerSlot::L2) => "p2Swirl",
            Self::ParticleSwirl(ParticleLayerSlot::L3) => "p3Swirl",
            Self::ParticleSwirl(ParticleLayerSlot::L4) => "p4Swirl",
            Self::ParticleOpacity(ParticleLayerSlot::L1) => "p1Opacity",
            Self::ParticleOpacity(ParticleLayerSlot::L2) => "p2Opacity",
            Self::ParticleOpacity(ParticleLayerSlot::L3) => "p3Opacity",
            Self::ParticleOpacity(ParticleLayerSlot::L4) => "p4Opacity",
            Self::ParticleTurbulence(ParticleLayerSlot::L1) => "p1Turbulence",
            Self::ParticleTurbulence(ParticleLayerSlot::L2) => "p2Turbulence",
            Self::ParticleTurbulence(ParticleLayerSlot::L3) => "p3Turbulence",
            Self::ParticleTurbulence(ParticleLayerSlot::L4) => "p4Turbulence",
            Self::ParticleCount(ParticleLayerSlot::L1) => "p1Count",
            Self::ParticleCount(ParticleLayerSlot::L2) => "p2Count",
            Self::ParticleCount(ParticleLayerSlot::L3) => "p3Count",
            Self::ParticleCount(ParticleLayerSlot::L4) => "p4Count",
            Self::HazeDensity => "hazeDensity",
            Self::HazeStartZ => "hazeStartZ",
            Self::HazeEndZ => "hazeEndZ",
            Self::BloomIntensity => "bloomIntensity",
            Self::BloomThreshold => "bloomThreshold",
            Self::BloomRadius => "bloomRadius",
            Self::CaStrength => "caStrength",
            Self::VignetteIntensity => "vignetteIntensity",
            Self::GrainAmount => "grainAmount",
            Self::LetterboxHeight => "letterboxHeight",
            Self::HandheldXAmp => "handheldXAmp",
            Self::HandheldYAmp => "handheldYAmp",
        }
    }

    pub fn from_id(raw: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|ch| ch.id() == raw)
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::ParticleWind(ParticleLayerSlot::L1) => "P1 Wind",
            Self::ParticleWind(ParticleLayerSlot::L2) => "P2 Wind",
            Self::ParticleWind(ParticleLayerSlot::L3) => "P3 Wind",
            Self::ParticleWind(ParticleLayerSlot::L4) => "P4 Wind",
            Self::ParticleSpeed(ParticleLayerSlot::L1) => "P1 Speed",
            Self::ParticleSpeed(ParticleLayerSlot::L2) => "P2 Speed",
            Self::ParticleSpeed(ParticleLayerSlot::L3) => "P3 Speed",
            Self::ParticleSpeed(ParticleLayerSlot::L4) => "P4 Speed",
            Self::ParticleGust(ParticleLayerSlot::L1) => "P1 Gusts",
            Self::ParticleGust(ParticleLayerSlot::L2) => "P2 Gusts",
            Self::ParticleGust(ParticleLayerSlot::L3) => "P3 Gusts",
            Self::ParticleGust(ParticleLayerSlot::L4) => "P4 Gusts",
            Self::ParticleSwirl(ParticleLayerSlot::L1) => "P1 Swirl",
            Self::ParticleSwirl(ParticleLayerSlot::L2) => "P2 Swirl",
            Self::ParticleSwirl(ParticleLayerSlot::L3) => "P3 Swirl",
            Self::ParticleSwirl(ParticleLayerSlot::L4) => "P4 Swirl",
            Self::ParticleOpacity(ParticleLayerSlot::L1) => "P1 Opacity",
            Self::ParticleOpacity(ParticleLayerSlot::L2) => "P2 Opacity",
            Self::ParticleOpacity(ParticleLayerSlot::L3) => "P3 Opacity",
            Self::ParticleOpacity(ParticleLayerSlot::L4) => "P4 Opacity",
            Self::ParticleTurbulence(ParticleLayerSlot::L1) => "P1 Sway",
            Self::ParticleTurbulence(ParticleLayerSlot::L2) => "P2 Sway",
            Self::ParticleTurbulence(ParticleLayerSlot::L3) => "P3 Sway",
            Self::ParticleTurbulence(ParticleLayerSlot::L4) => "P4 Sway",
            Self::ParticleCount(ParticleLayerSlot::L1) => "P1 Count",
            Self::ParticleCount(ParticleLayerSlot::L2) => "P2 Count",
            Self::ParticleCount(ParticleLayerSlot::L3) => "P3 Count",
            Self::ParticleCount(ParticleLayerSlot::L4) => "P4 Count",
            Self::HazeDensity => "Haze Density",
            Self::HazeStartZ => "Haze Start Z",
            Self::HazeEndZ => "Haze End Z",
            Self::BloomIntensity => "Bloom Intensity",
            Self::BloomThreshold => "Bloom Threshold",
            Self::BloomRadius => "Bloom Radius",
            Self::CaStrength => "CA Strength",
            Self::VignetteIntensity => "Vignette Intensity",
            Self::GrainAmount => "Grain Amount",
            Self::LetterboxHeight => "Letterbox Height",
            Self::HandheldXAmp => "Handheld X Amp",
            Self::HandheldYAmp => "Handheld Y Amp",
        }
    }

    pub const fn unit(self) -> &'static str {
        match self {
            Self::ParticleWind(_) | Self::ParticleSpeed(_) => "px/s",
            Self::ParticleTurbulence(_) | Self::BloomRadius | Self::CaStrength | Self::HandheldXAmp | Self::HandheldYAmp => "px",
            Self::HazeStartZ | Self::HazeEndZ => "z",
            Self::LetterboxHeight => "%",
            Self::ParticleGust(_)
            | Self::ParticleSwirl(_)
            | Self::ParticleOpacity(_)
            | Self::ParticleCount(_)
            | Self::HazeDensity
            | Self::BloomIntensity
            | Self::BloomThreshold
            | Self::VignetteIntensity
            | Self::GrainAmount => "",
        }
    }

    /// Returns `(default, min, max)` bounds for normalizing keys on this channel.
    pub const fn bounds(self) -> (f32, f32, f32) {
        match self {
            Self::ParticleWind(_) => (25.0, -MAX_PARTICLE_SPEED_PX_S, MAX_PARTICLE_SPEED_PX_S),
            Self::ParticleSpeed(_) => (110.0, -MAX_PARTICLE_SPEED_PX_S, MAX_PARTICLE_SPEED_PX_S),
            Self::ParticleGust(_) => (0.0, 0.0, 1.0),
            Self::ParticleSwirl(_) => (0.0, 0.0, 1.0),
            Self::ParticleOpacity(_) => (0.85, 0.0, 1.0),
            Self::ParticleTurbulence(_) => (24.0, 0.0, MAX_PARTICLE_TURBULENCE_PX),
            Self::ParticleCount(_) => (180.0, 0.0, MAX_PARTICLE_COUNT as f32),
            Self::HazeDensity => (DEFAULT_HAZE_DENSITY, 0.0, 1.0),
            Self::HazeStartZ => (DEFAULT_HAZE_START_Z, -MAX_DEPTH_Z, MAX_DEPTH_Z),
            Self::HazeEndZ => (DEFAULT_HAZE_END_Z, -MAX_DEPTH_Z, MAX_DEPTH_Z),
            Self::BloomIntensity => (0.65, 0.0, MAX_POST_FX_BLOOM_INTENSITY),
            Self::BloomThreshold => (0.72, 0.0, 1.0),
            Self::BloomRadius => (24.0, MIN_POST_FX_BLOOM_RADIUS_PX, MAX_POST_FX_BLOOM_RADIUS_PX),
            Self::CaStrength => (2.5, 0.0, MAX_POST_FX_CA_STRENGTH_PX),
            Self::VignetteIntensity => (0.38, 0.0, 1.0),
            Self::GrainAmount => (0.12, 0.0, 1.0),
            Self::LetterboxHeight => (12.0, 0.0, MAX_POST_FX_LETTERBOX_PCT),
            Self::HandheldXAmp => (2.5, 0.0, 2_000.0),
            Self::HandheldYAmp => (2.0, 0.0, 2_000.0),
        }
    }

    pub const fn particle_slot(self) -> Option<ParticleLayerSlot> {
        match self {
            Self::ParticleWind(s)
            | Self::ParticleSpeed(s)
            | Self::ParticleGust(s)
            | Self::ParticleSwirl(s)
            | Self::ParticleOpacity(s)
            | Self::ParticleTurbulence(s)
            | Self::ParticleCount(s) => Some(s),
            _ => None,
        }
    }

    /// Re-targets a particle channel to `slot`, returning `None` for non-particle channels.
    pub const fn with_particle_slot(self, slot: ParticleLayerSlot) -> Option<Self> {
        match self {
            Self::ParticleWind(_) => Some(Self::ParticleWind(slot)),
            Self::ParticleSpeed(_) => Some(Self::ParticleSpeed(slot)),
            Self::ParticleGust(_) => Some(Self::ParticleGust(slot)),
            Self::ParticleSwirl(_) => Some(Self::ParticleSwirl(slot)),
            Self::ParticleOpacity(_) => Some(Self::ParticleOpacity(slot)),
            Self::ParticleTurbulence(_) => Some(Self::ParticleTurbulence(slot)),
            Self::ParticleCount(_) => Some(Self::ParticleCount(slot)),
            _ => None,
        }
    }
}

impl Serialize for CameraFxChannelId {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.id())
    }
}

impl<'de> Deserialize<'de> for CameraFxChannelId {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = String::deserialize(deserializer)?;
        Self::from_id(&raw).ok_or_else(|| serde::de::Error::custom(format!("unknown camera FX channel id `{raw}`")))
    }
}

/// Optional document-level 2D animation camera track.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct CameraTrack {
    pub id: CameraId,
    pub name: String,
    pub enabled: bool,
    pub locked: bool,
    pub color: LabelColor,
    pub aspect_preset: CameraAspectPreset,
    pub safe_guides: CameraSafeGuides,
    #[serde(default, skip_serializing_if = "CameraPose::is_default_serde")]
    pub base_pose: CameraPose,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub channel_tracks: BTreeMap<CameraTransformChannelId, ScalarTrack>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub keys: Vec<CameraKey>,
    pub handheld: HandheldShake,
    pub impact_shakes: Vec<ImpactShake>,
    pub motion_blur: CameraMotionBlur,
    #[serde(default, skip_serializing_if = "CameraMultiplane::is_default")]
    pub multiplane: CameraMultiplane,
    #[serde(default, skip_serializing_if = "CameraPostFx::is_default")]
    pub post_fx: CameraPostFx,
    #[serde(default, skip_serializing_if = "CameraParticles::is_default")]
    pub particles: CameraParticles,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_particle_layers: Vec<CameraParticles>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub fx_tracks: BTreeMap<CameraFxChannelId, ScalarTrack>,
}

impl Default for CameraTrack {
    fn default() -> Self {
        Self {
            id: CameraId::default(),
            name: "Camera 1".into(),
            enabled: true,
            locked: false,
            color: LabelColor::Blue,
            aspect_preset: CameraAspectPreset::MatchCanvas,
            safe_guides: CameraSafeGuides::default(),
            base_pose: CameraPose::default(),
            channel_tracks: BTreeMap::new(),
            keys: Vec::new(),
            handheld: HandheldShake::default(),
            impact_shakes: Vec::new(),
            motion_blur: CameraMotionBlur::default(),
            multiplane: CameraMultiplane::default(),
            post_fx: CameraPostFx::default(),
            particles: CameraParticles::default(),
            extra_particle_layers: Vec::new(),
            fx_tracks: BTreeMap::new(),
        }
    }
}

impl CameraTrack {
    /// Creates a new named camera track with explicit [`CameraId`].
    pub fn new(id: CameraId, name: impl Into<String>) -> Self {
        Self { id, name: name.into(), ..Self::default() }
    }

    /// Output pixel size for this camera given the document canvas size.
    pub fn output_size(&self, doc_size: Size) -> Size {
        self.aspect_preset.output_size(doc_size)
    }

    /// True if either handheld shake or at least one impact shake is configured.
    pub fn has_shake(&self) -> bool {
        self.handheld.enabled || !self.impact_shakes.is_empty()
    }

    /// Total number of particle layers (`1..=MAX_PARTICLE_LAYERS`).
    pub fn particle_layer_count(&self) -> usize {
        1 + self.extra_particle_layers.len().min(MAX_PARTICLE_LAYERS - 1)
    }

    /// Borrows particle layer `idx` (`0` = `self.particles`, `1..=3` = `self.extra_particle_layers`).
    pub fn particle_layer(&self, idx: usize) -> Option<&CameraParticles> {
        if idx == 0 {
            Some(&self.particles)
        } else if idx < MAX_PARTICLE_LAYERS {
            self.extra_particle_layers.get(idx - 1)
        } else {
            None
        }
    }

    /// Mutably borrows particle layer `idx` (`0` = `self.particles`, `1..=3` = `self.extra_particle_layers`).
    pub fn particle_layer_mut(&mut self, idx: usize) -> Option<&mut CameraParticles> {
        if idx == 0 {
            Some(&mut self.particles)
        } else if idx < MAX_PARTICLE_LAYERS {
            self.extra_particle_layers.get_mut(idx - 1)
        } else {
            None
        }
    }

    /// Returns all particle layers (`L1..=LN`) as a snapshot vector.
    pub fn all_particle_layers(&self) -> Vec<CameraParticles> {
        let mut out = Vec::with_capacity(self.particle_layer_count());
        out.push(self.particles);
        out.extend(self.extra_particle_layers.iter().take(MAX_PARTICLE_LAYERS - 1).copied());
        out
    }

    /// True when any particle layer is statically active or enabled with keyed count/opacity.
    pub fn has_active_particles(&self) -> bool {
        if self.particles.is_active() || self.extra_particle_layers.iter().take(MAX_PARTICLE_LAYERS - 1).any(CameraParticles::is_active) {
            return true;
        }
        for idx in 0..self.particle_layer_count() {
            let (Some(layer), Some(slot)) = (self.particle_layer(idx), ParticleLayerSlot::from_index(idx)) else {
                continue;
            };
            if layer.enabled
                && (self.fx_track(CameraFxChannelId::ParticleCount(slot)).is_some()
                    || self.fx_track(CameraFxChannelId::ParticleOpacity(slot)).is_some())
            {
                return true;
            }
        }
        false
    }

    /// True when any evaluated particle layer is active at `frame`.
    pub fn has_active_particles_at(&self, frame: usize) -> bool {
        (0..self.particle_layer_count()).any(|idx| self.eval_particle_layer_at(idx, frame).is_some_and(|p| p.is_active()))
    }

    /// Returns the non-empty FX scalar track for `ch`, if any.
    pub fn fx_track(&self, ch: CameraFxChannelId) -> Option<&ScalarTrack> {
        self.fx_tracks.get(&ch).filter(|t| !t.is_empty())
    }

    /// Inserts or replaces a keyframe on `ch`, enforcing bounds and track count caps.
    pub fn set_fx_key(&mut self, ch: CameraFxChannelId, key: ScalarKey) {
        if !self.fx_tracks.contains_key(&ch) && self.fx_tracks.len() >= MAX_CAMERA_FX_CHANNELS {
            return;
        }
        let (def, lo, hi) = ch.bounds();
        self.fx_tracks.entry(ch).or_default().set_key(key, def, lo, hi);
    }

    /// Deletes the keyframe at `frame` on `ch`, removing the track when it becomes empty.
    pub fn delete_fx_key(&mut self, ch: CameraFxChannelId, frame: u32) -> bool {
        let Some(track) = self.fx_tracks.get_mut(&ch) else {
            return false;
        };
        let removed = track.delete_key(frame);
        if track.is_empty() {
            self.fx_tracks.remove(&ch);
        }
        removed
    }

    /// Removes all keyframes for `ch`, returning true when a track was cleared.
    pub fn clear_fx_channel(&mut self, ch: CameraFxChannelId) -> bool {
        self.fx_tracks.remove(&ch).is_some_and(|t| !t.is_empty())
    }

    /// True when at least one camera FX channel contains a keyframe.
    pub fn has_any_fx_keys(&self) -> bool {
        self.fx_tracks.values().any(|t| !t.is_empty())
    }

    /// Evaluates a camera FX channel at fractional `frame`, falling back to `fallback` when unkeyed.
    pub fn eval_fx_scalar_at_f64(&self, ch: CameraFxChannelId, frame: f64, fallback: f32) -> f32 {
        let (_, lo, hi) = ch.bounds();
        let safe_fb = finite_clamp(fallback, ch.bounds().0, lo, hi);
        match self.fx_track(ch) {
            Some(track) => track.eval_at_f64(frame, safe_fb, lo, hi),
            None => safe_fb,
        }
    }

    /// Evaluates particle layer `idx` at integer `frame` with keyed scalar overrides applied.
    pub fn eval_particle_layer_at(&self, idx: usize, frame: usize) -> Option<CameraParticles> {
        let slot = ParticleLayerSlot::from_index(idx)?;
        let mut p = *self.particle_layer(idx)?;
        let f = frame as f64;
        p.wind_px_s = self.eval_fx_scalar_at_f64(CameraFxChannelId::ParticleWind(slot), f, p.wind_px_s);
        p.speed_px_s = self.eval_fx_scalar_at_f64(CameraFxChannelId::ParticleSpeed(slot), f, p.speed_px_s);
        p.gust_strength = self.eval_fx_scalar_at_f64(CameraFxChannelId::ParticleGust(slot), f, p.gust_strength);
        p.swirl_strength = self.eval_fx_scalar_at_f64(CameraFxChannelId::ParticleSwirl(slot), f, p.swirl_strength);
        p.opacity = self.eval_fx_scalar_at_f64(CameraFxChannelId::ParticleOpacity(slot), f, p.opacity);
        p.turbulence_px = self.eval_fx_scalar_at_f64(CameraFxChannelId::ParticleTurbulence(slot), f, p.turbulence_px);
        if self.fx_track(CameraFxChannelId::ParticleCount(slot)).is_some() {
            let raw_cnt = self.eval_fx_scalar_at_f64(CameraFxChannelId::ParticleCount(slot), f, f32::from(p.count));
            p.count = raw_cnt.round().clamp(0.0, f32::from(MAX_PARTICLE_COUNT)) as u16;
        }
        p.sanitize();
        Some(p)
    }

    /// Evaluates atmospheric haze at fractional `frame`.
    pub fn eval_haze_at_f64(&self, frame: f64) -> CameraHaze {
        let mut h = self.multiplane.haze;
        h.density = self.eval_fx_scalar_at_f64(CameraFxChannelId::HazeDensity, frame, h.density);
        h.start_z = self.eval_fx_scalar_at_f64(CameraFxChannelId::HazeStartZ, frame, h.start_z);
        h.end_z = self.eval_fx_scalar_at_f64(CameraFxChannelId::HazeEndZ, frame, h.end_z);
        h.sanitize();
        h
    }

    /// Evaluates atmospheric haze at integer `frame`.
    pub fn eval_haze_at(&self, frame: usize) -> CameraHaze {
        self.eval_haze_at_f64(frame as f64)
    }

    /// Evaluates Camera Post-FX at integer `frame` with keyed scalar overrides applied.
    pub fn eval_post_fx_at(&self, frame: usize) -> CameraPostFx {
        let f = frame as f64;
        let mut pf = self.post_fx;
        pf.bloom.intensity = self.eval_fx_scalar_at_f64(CameraFxChannelId::BloomIntensity, f, pf.bloom.intensity);
        pf.bloom.threshold = self.eval_fx_scalar_at_f64(CameraFxChannelId::BloomThreshold, f, pf.bloom.threshold);
        pf.bloom.radius_px = self.eval_fx_scalar_at_f64(CameraFxChannelId::BloomRadius, f, pf.bloom.radius_px);
        pf.chromatic_aberration.strength_px =
            self.eval_fx_scalar_at_f64(CameraFxChannelId::CaStrength, f, pf.chromatic_aberration.strength_px);
        pf.vignette.intensity = self.eval_fx_scalar_at_f64(CameraFxChannelId::VignetteIntensity, f, pf.vignette.intensity);
        pf.film_grain.amount = self.eval_fx_scalar_at_f64(CameraFxChannelId::GrainAmount, f, pf.film_grain.amount);
        pf.letterbox.height_pct = self.eval_fx_scalar_at_f64(CameraFxChannelId::LetterboxHeight, f, pf.letterbox.height_pct);
        pf.sanitize();
        pf
    }

    /// Evaluates handheld shake parameters at fractional `frame`.
    pub fn eval_handheld_at_f64(&self, frame: f64) -> HandheldShake {
        let mut hh = self.handheld;
        hh.x_amp = self.eval_fx_scalar_at_f64(CameraFxChannelId::HandheldXAmp, frame, hh.x_amp);
        hh.y_amp = self.eval_fx_scalar_at_f64(CameraFxChannelId::HandheldYAmp, frame, hh.y_amp);
        hh.sanitize();
        hh
    }

    /// Hashes extra particle layers, FX curves, and evaluated FX values at `frame` for cache invalidation.
    pub fn hash_fx_at(&self, frame: usize, h: &mut impl Hasher) {
        self.extra_particle_layers.len().hash(h);
        for p in self.extra_particle_layers.iter().take(MAX_PARTICLE_LAYERS - 1) {
            p.hash_into(h);
        }
        self.fx_tracks.len().hash(h);
        let mut has_vel_keys = false;
        for (&ch, tr) in &self.fx_tracks {
            if !tr.is_empty() {
                ch.id().hash(h);
                tr.hash_into(h);
                if matches!(ch, CameraFxChannelId::ParticleWind(_) | CameraFxChannelId::ParticleSpeed(_)) {
                    has_vel_keys = true;
                }
            }
        }
        if self.has_any_fx_keys() {
            self.eval_haze_at(frame).hash_into(h);
            self.eval_post_fx_at(frame).hash_into(h);
            self.eval_handheld_at_f64(frame as f64).hash_into(h);
            for idx in 0..self.particle_layer_count() {
                if let Some(p) = self.eval_particle_layer_at(idx, frame) {
                    p.hash_into(h);
                }
            }
        }
        if has_vel_keys || self.has_active_particles_at(frame) {
            frame.hash(h);
        }
    }

    /// Migrates legacy coupled `keys` and `multiplane.depth_keys` into independent tracks.
    pub fn ensure_migrated(&mut self) {
        if self.channel_tracks.is_empty() && !self.keys.is_empty() {
            for key in &self.keys {
                let mut k = key.clone();
                k.sanitize();
                let entries = [
                    (CameraTransformChannelId::X, k.x, k.effective_interp_x()),
                    (CameraTransformChannelId::Y, k.y, k.effective_interp_y()),
                    (CameraTransformChannelId::Zoom, k.zoom, k.effective_interp_zoom()),
                    (CameraTransformChannelId::Rotation, k.rotation, k.effective_interp_rot()),
                ];
                for (ch, val, interp) in entries {
                    let (def, lo, hi) = ch.bounds();
                    self.channel_tracks.entry(ch).or_default().set_key(
                        ScalarKey { frame: k.frame, value: val, interp, breakdown: k.breakdown },
                        def,
                        lo,
                        hi,
                    );
                }
            }
            self.keys.clear();
        }
        self.multiplane.ensure_depth_migrated();
    }

    /// Returns the non-empty scalar track for transform or depth channel `ch`, if any.
    pub fn channel_track(&self, ch: CameraTransformChannelId) -> Option<&ScalarTrack> {
        match ch {
            CameraTransformChannelId::CamZ => (!self.multiplane.cam_z_track.is_empty()).then_some(&self.multiplane.cam_z_track),
            CameraTransformChannelId::FocusZ => (!self.multiplane.focus_z_track.is_empty()).then_some(&self.multiplane.focus_z_track),
            _ => self.channel_tracks.get(&ch).filter(|t| !t.is_empty()),
        }
    }

    /// Returns a mutable reference to an existing non-empty scalar track for `ch`, if any.
    pub fn channel_track_mut(&mut self, ch: CameraTransformChannelId) -> Option<&mut ScalarTrack> {
        match ch {
            CameraTransformChannelId::CamZ => (!self.multiplane.cam_z_track.is_empty()).then_some(&mut self.multiplane.cam_z_track),
            CameraTransformChannelId::FocusZ => (!self.multiplane.focus_z_track.is_empty()).then_some(&mut self.multiplane.focus_z_track),
            _ => self.channel_tracks.get_mut(&ch).filter(|t| !t.is_empty()),
        }
    }

    /// Returns the static base value for `ch` used when the channel has no keyframes.
    pub fn base_channel_value(&self, ch: CameraTransformChannelId) -> f32 {
        match ch {
            CameraTransformChannelId::X => self.base_pose.x,
            CameraTransformChannelId::Y => self.base_pose.y,
            CameraTransformChannelId::Zoom => self.base_pose.zoom,
            CameraTransformChannelId::Rotation => self.base_pose.rotation,
            CameraTransformChannelId::CamZ => self.multiplane.cam_z,
            CameraTransformChannelId::FocusZ => self.multiplane.dof.focus_z,
        }
    }

    /// Sets the static base value for `ch` (sanitized to channel bounds).
    pub fn set_base_channel_value(&mut self, ch: CameraTransformChannelId, value: f32) {
        let (def, lo, hi) = ch.bounds();
        let v = finite_clamp(value, def, lo, hi);
        match ch {
            CameraTransformChannelId::X => self.base_pose.x = v,
            CameraTransformChannelId::Y => self.base_pose.y = v,
            CameraTransformChannelId::Zoom => self.base_pose.zoom = v,
            CameraTransformChannelId::Rotation => self.base_pose.rotation = v,
            CameraTransformChannelId::CamZ => self.multiplane.cam_z = v,
            CameraTransformChannelId::FocusZ => self.multiplane.dof.focus_z = v,
        }
    }

    /// Evaluates one transform or depth channel at fractional `frame` (log-space for `Zoom`).
    pub fn eval_channel_at_f64(&self, ch: CameraTransformChannelId, frame: f64) -> f32 {
        if ch.is_depth() {
            let dp = self.multiplane.eval_depth_at_f64(frame);
            return match ch {
                CameraTransformChannelId::CamZ => dp.cam_z,
                CameraTransformChannelId::FocusZ => dp.focus_z,
                _ => 0.0,
            };
        }
        let pose = self.eval_base_at_f64(frame, 24.0);
        match ch {
            CameraTransformChannelId::X => pose.x,
            CameraTransformChannelId::Y => pose.y,
            CameraTransformChannelId::Zoom => pose.zoom,
            CameraTransformChannelId::Rotation => pose.rotation,
            _ => 0.0,
        }
    }

    /// Inserts or replaces a keyframe on one independent transform or depth channel.
    pub fn set_channel_key(&mut self, ch: CameraTransformChannelId, key: ScalarKey) {
        self.ensure_migrated();
        let (def, lo, hi) = ch.bounds();
        match ch {
            CameraTransformChannelId::CamZ => self.multiplane.cam_z_track.set_key(key, def, lo, hi),
            CameraTransformChannelId::FocusZ => self.multiplane.focus_z_track.set_key(key, def, lo, hi),
            _ => self.channel_tracks.entry(ch).or_default().set_key(key, def, lo, hi),
        }
    }

    /// Deletes a keyframe on `ch` at `frame`, pruning empty 2D channel entries.
    pub fn delete_channel_key(&mut self, ch: CameraTransformChannelId, frame: u32) -> bool {
        self.ensure_migrated();
        match ch {
            CameraTransformChannelId::CamZ => self.multiplane.cam_z_track.delete_key(frame),
            CameraTransformChannelId::FocusZ => self.multiplane.focus_z_track.delete_key(frame),
            _ => {
                let Some(track) = self.channel_tracks.get_mut(&ch) else {
                    return false;
                };
                let removed = track.delete_key(frame);
                if track.is_empty() {
                    self.channel_tracks.remove(&ch);
                }
                removed
            }
        }
    }

    /// Clears all keyframes on `ch`, returning true when any key was removed.
    pub fn clear_channel(&mut self, ch: CameraTransformChannelId) -> bool {
        self.ensure_migrated();
        match ch {
            CameraTransformChannelId::CamZ => {
                let had = !self.multiplane.cam_z_track.is_empty();
                self.multiplane.cam_z_track = ScalarTrack::default();
                had
            }
            CameraTransformChannelId::FocusZ => {
                let had = !self.multiplane.focus_z_track.is_empty();
                self.multiplane.focus_z_track = ScalarTrack::default();
                had
            }
            _ => self.channel_tracks.remove(&ch).is_some_and(|t| !t.is_empty()),
        }
    }

    /// Updates `pre_infinity` and/or `post_infinity` on an existing track for `ch`.
    pub fn set_channel_infinity(
        &mut self,
        ch: CameraTransformChannelId,
        pre: Option<crate::motion::InfinityMode>,
        post: Option<crate::motion::InfinityMode>,
    ) -> bool {
        self.ensure_migrated();
        let Some(track) = self.channel_track_mut(ch) else {
            return false;
        };
        if let Some(p) = pre {
            track.pre_infinity = p;
        }
        if let Some(p) = post {
            track.post_infinity = p;
        }
        true
    }

    /// Inserts a keyframe on `ch` at `frame` preserving the exact evaluated curve shape.
    pub fn insert_channel_key_preserving_curve(
        &mut self,
        ch: CameraTransformChannelId,
        frame: u32,
        default_interp: CameraInterp,
    ) -> bool {
        self.ensure_migrated();
        let (def, lo, hi) = ch.bounds();
        let fallback = self.base_channel_value(ch);
        let log_space = ch.is_log_space();
        match ch {
            CameraTransformChannelId::CamZ => {
                self.multiplane.cam_z_track.insert_key_preserving_curve(frame, fallback, def, lo, hi, false, default_interp)
            }
            CameraTransformChannelId::FocusZ => {
                self.multiplane.focus_z_track.insert_key_preserving_curve(frame, fallback, def, lo, hi, false, default_interp)
            }
            _ => self
                .channel_tracks
                .entry(ch)
                .or_default()
                .insert_key_preserving_curve(frame, fallback, def, lo, hi, log_space, default_interp),
        }
    }

    /// True when at least one 2D transform channel (or unmigrated legacy key) is keyed.
    pub fn has_any_transform_keys(&self) -> bool {
        self.channel_tracks.values().any(|t| !t.is_empty()) || !self.keys.is_empty()
    }

    /// True when at least one depth channel (or unmigrated legacy depth key) is keyed.
    pub fn has_any_depth_keys(&self) -> bool {
        self.multiplane.has_any_depth_keys()
    }

    /// Sorted deduplicated union of all 2D transform keyframe numbers.
    pub fn all_transform_key_frames(&self) -> Vec<u32> {
        let mut frames = Vec::new();
        for ch in CameraTransformChannelId::TWO_D {
            if let Some(tr) = self.channel_tracks.get(&ch) {
                for k in &tr.keys {
                    frames.push(k.frame);
                }
            }
        }
        for k in &self.keys {
            frames.push(k.frame);
        }
        frames.sort_unstable();
        frames.dedup();
        frames
    }

    /// Sorted deduplicated union of all depth keyframe numbers.
    pub fn all_depth_key_frames(&self) -> Vec<u32> {
        self.multiplane.all_depth_key_frames()
    }

    /// True when any 2D transform channel has a keyframe directly at `frame`.
    pub fn has_any_key_at(&self, frame: u32) -> bool {
        CameraTransformChannelId::TWO_D
            .iter()
            .any(|&ch| self.channel_tracks.get(&ch).is_some_and(|t| t.key_at(frame).is_some()))
            || self.keys.binary_search_by_key(&frame, |k| k.frame).is_ok()
    }

    /// Synthesizes a legacy `CameraKey` snapshot at `frame` when any 2D transform channel is keyed there.
    pub fn synthesized_key_at(&self, frame: u32) -> Option<CameraKey> {
        if !self.has_any_key_at(frame) {
            return None;
        }
        if self.channel_tracks.is_empty()
            && let Some(k) = self.key_at(frame)
        {
            return Some(k.clone());
        }
        let pose = self.eval_base_at(frame as usize, 24.0);
        let kx = self.channel_tracks.get(&CameraTransformChannelId::X).and_then(|t| t.key_at(frame));
        let ky = self.channel_tracks.get(&CameraTransformChannelId::Y).and_then(|t| t.key_at(frame));
        let kz = self.channel_tracks.get(&CameraTransformChannelId::Zoom).and_then(|t| t.key_at(frame));
        let kr = self.channel_tracks.get(&CameraTransformChannelId::Rotation).and_then(|t| t.key_at(frame));
        let primary_interp = kx.or(ky).or(kz).or(kr).map_or(CameraInterp::Linear, |k| k.interp);
        let breakdown = [kx, ky, kz, kr].into_iter().flatten().any(|k| k.breakdown);
        Some(CameraKey {
            frame,
            x: pose.x,
            y: pose.y,
            zoom: pose.zoom,
            rotation: pose.rotation,
            interp: primary_interp,
            interp_x: kx.map(|k| k.interp),
            interp_y: ky.map(|k| k.interp),
            interp_zoom: kz.map(|k| k.interp),
            interp_rot: kr.map(|k| k.interp),
            breakdown,
        })
    }

    /// Hashes `base_pose` and independent 2D transform tracks for frame cache invalidation.
    pub fn hash_transform_tracks(&self, h: &mut impl Hasher) {
        self.base_pose.hash_into(h);
        self.channel_tracks.len().hash(h);
        for (&ch, tr) in &self.channel_tracks {
            if !tr.is_empty() {
                ch.id().hash(h);
                tr.hash_into(h);
            }
        }
    }

    /// Sanitizes values, migrates legacy keys into independent channel tracks, and caps counts.
    pub fn normalize(&mut self) {
        if self.id.0 == 0 {
            self.id = CameraId::default();
        }
        if self.name.trim().is_empty() {
            self.name = format!("Camera {}", self.id.0);
        }
        self.base_pose.sanitize();
        self.safe_guides.sanitize();
        self.handheld.sanitize();
        self.motion_blur.sanitize();
        self.multiplane.normalize();
        self.post_fx.sanitize();
        self.particles.sanitize();
        self.extra_particle_layers.truncate(MAX_PARTICLE_LAYERS - 1);
        for layer in &mut self.extra_particle_layers {
            layer.sanitize();
        }
        let layer_count = self.particle_layer_count();
        let mut clean_fx = BTreeMap::new();
        for (ch, mut track) in std::mem::take(&mut self.fx_tracks) {
            if ch.particle_slot().is_some_and(|s| s.index() >= layer_count) {
                continue;
            }
            let (def, lo, hi) = ch.bounds();
            track.normalize(def, lo, hi);
            if !track.is_empty() && clean_fx.len() < MAX_CAMERA_FX_CHANNELS {
                clean_fx.insert(ch, track);
            }
        }
        self.fx_tracks = clean_fx;
        self.impact_shakes.truncate(MAX_IMPACT_SHAKES);
        for imp in &mut self.impact_shakes {
            imp.sanitize();
        }
        for key in &mut self.keys {
            key.sanitize();
        }
        self.keys.sort_by_key(|k| k.frame);
        let mut deduped: Vec<CameraKey> = Vec::with_capacity(self.keys.len().min(MAX_CAMERA_KEYS));
        for key in self.keys.drain(..) {
            if let Some(last) = deduped.last_mut()
                && last.frame == key.frame
            {
                *last = key;
            } else if deduped.len() < MAX_CAMERA_KEYS {
                deduped.push(key);
            }
        }
        self.keys = deduped;
        self.ensure_migrated();
        let mut clean_ch = BTreeMap::new();
        for (ch, mut track) in std::mem::take(&mut self.channel_tracks) {
            if ch.is_depth() {
                continue;
            }
            let (def, lo, hi) = ch.bounds();
            track.normalize(def, lo, hi);
            if !track.is_empty() {
                clean_ch.insert(ch, track);
            }
        }
        self.channel_tracks = clean_ch;
    }

    /// Evaluates the interpolated base camera pose at fractional `frame` WITHOUT shake.
    pub fn eval_base_at_f64(&self, frame: f64, _fps: f32) -> CameraPose {
        if !self.enabled {
            return CameraPose::default();
        }
        if !self.channel_tracks.is_empty() {
            let x = self.channel_tracks.get(&CameraTransformChannelId::X).filter(|t| !t.is_empty()).map_or(
                finite_clamp(self.base_pose.x, 0.0, -MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET),
                |t| t.eval_at_f64(frame, self.base_pose.x, -MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET),
            );
            let y = self.channel_tracks.get(&CameraTransformChannelId::Y).filter(|t| !t.is_empty()).map_or(
                finite_clamp(self.base_pose.y, 0.0, -MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET),
                |t| t.eval_at_f64(frame, self.base_pose.y, -MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET),
            );
            let zoom = self.channel_tracks.get(&CameraTransformChannelId::Zoom).filter(|t| !t.is_empty()).map_or(
                finite_clamp(self.base_pose.zoom, 1.0, MIN_CAMERA_ZOOM, MAX_CAMERA_ZOOM),
                |t| t.eval_log_at_f64(frame, self.base_pose.zoom, MIN_CAMERA_ZOOM, MAX_CAMERA_ZOOM),
            );
            let rotation = self.channel_tracks.get(&CameraTransformChannelId::Rotation).filter(|t| !t.is_empty()).map_or(
                finite_clamp(self.base_pose.rotation, 0.0, -MAX_CAMERA_ROTATION, MAX_CAMERA_ROTATION),
                |t| t.eval_at_f64(frame, self.base_pose.rotation, -MAX_CAMERA_ROTATION, MAX_CAMERA_ROTATION),
            );
            return CameraPose { x, y, zoom, rotation };
        }
        if self.keys.is_empty() {
            let mut p = self.base_pose;
            p.sanitize();
            return p;
        }
        let f = if frame.is_finite() { frame.max(0.0) } else { 0.0 };
        let idx = self.keys.partition_point(|k| f64::from(k.frame) <= f);
        if idx == 0 {
            return self.keys[0].pose();
        }
        if idx >= self.keys.len() {
            return self.keys[self.keys.len() - 1].pose();
        }
        let a = &self.keys[idx - 1];
        let b = &self.keys[idx];
        let span = b.frame.saturating_sub(a.frame);
        if span == 0 {
            return a.pose();
        }
        let raw_t = ((f - f64::from(a.frame)) / f64::from(span)).clamp(0.0, 1.0);
        let ux = a.effective_interp_x().eval_f64(raw_t);
        let uy = a.effective_interp_y().eval_f64(raw_t);
        let uz = a.effective_interp_zoom().eval_f64(raw_t);
        let ur = a.effective_interp_rot().eval_f64(raw_t);

        let pa = a.pose();
        let pb = b.pose();
        let x = f64::from(pa.x) + (f64::from(pb.x) - f64::from(pa.x)) * ux;
        let y = f64::from(pa.y) + (f64::from(pb.y) - f64::from(pa.y)) * uy;
        let ln_za = f64::from(pa.zoom.clamp(MIN_CAMERA_ZOOM, MAX_CAMERA_ZOOM)).ln();
        let ln_zb = f64::from(pb.zoom.clamp(MIN_CAMERA_ZOOM, MAX_CAMERA_ZOOM)).ln();
        let zoom = (ln_za + (ln_zb - ln_za) * uz).exp();
        let rot = f64::from(pa.rotation) + (f64::from(pb.rotation) - f64::from(pa.rotation)) * ur;

        CameraPose {
            x: finite_clamp(x as f32, pa.x, -MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET),
            y: finite_clamp(y as f32, pa.y, -MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET),
            zoom: finite_clamp(zoom as f32, pa.zoom, MIN_CAMERA_ZOOM, MAX_CAMERA_ZOOM),
            rotation: finite_clamp(rot as f32, pa.rotation, -MAX_CAMERA_ROTATION, MAX_CAMERA_ROTATION),
        }
    }

    /// Evaluates the interpolated base camera pose at `frame` WITHOUT shake.
    pub fn eval_base_at(&self, frame: usize, fps: f32) -> CameraPose {
        self.eval_base_at_f64(frame as f64, fps)
    }

    /// Evaluates the final render/export pose at fractional `frame` (base pose + deterministic shake).
    pub fn eval_final_at_f64(&self, frame: f64, fps: f32) -> CameraPose {
        if !self.enabled {
            return CameraPose::default();
        }
        let base = self.eval_base_at_f64(frame, fps);
        if !self.has_shake() {
            return base;
        }
        let safe_fps = if fps.is_finite() && fps > 0.0 { f64::from(fps) } else { 24.0 };
        let f = if frame.is_finite() { frame.max(0.0) } else { 0.0 };
        let t_sec = f / safe_fps;

        let (mut dx, mut dy, mut drot) = self.eval_handheld_at_f64(f).eval_offset(t_sec);
        for imp in &self.impact_shakes {
            let (ix, iy, ir) = imp.eval_offset(f, safe_fps);
            dx += ix;
            dy += iy;
            drot += ir;
        }
        CameraPose {
            x: finite_clamp((f64::from(base.x) + dx) as f32, base.x, -MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET),
            y: finite_clamp((f64::from(base.y) + dy) as f32, base.y, -MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET),
            zoom: base.zoom,
            rotation: finite_clamp((f64::from(base.rotation) + drot) as f32, base.rotation, -MAX_CAMERA_ROTATION, MAX_CAMERA_ROTATION),
        }
    }

    /// Evaluates the final render/export pose at `frame` (base pose + deterministic shake).
    pub fn eval_final_at(&self, frame: usize, fps: f32) -> CameraPose {
        self.eval_final_at_f64(frame as f64, fps)
    }

    /// Evaluates the base camera pose at `frame` (kept for compatibility with callers without `fps`).
    pub fn eval_at(&self, frame: usize) -> CameraPose {
        self.eval_base_at(frame, 24.0)
    }

    /// Samples the base camera `(x, y)` trajectory across `[start_frame..=end_frame]`.
    pub fn sample_motion_path(&self, start_frame: usize, end_frame: usize, fps: f32) -> Vec<(usize, [f32; 2])> {
        if end_frame < start_frame {
            return Vec::new();
        }
        let count = end_frame - start_frame + 1;
        let capped = count.min(MAX_CAMERA_KEYS);
        let mut out = Vec::with_capacity(capped);
        for f in start_frame..start_frame + capped {
            let pose = self.eval_base_at(f, fps);
            out.push((f, [pose.x, pose.y]));
        }
        out
    }

    /// Inserts or replaces all 4 2D transform channels at `key.frame`, maintaining sorted invariants.
    pub fn set_key(&mut self, mut key: CameraKey) {
        key.sanitize();
        self.ensure_migrated();
        self.set_channel_key(
            CameraTransformChannelId::X,
            ScalarKey { frame: key.frame, value: key.x, interp: key.effective_interp_x(), breakdown: key.breakdown },
        );
        self.set_channel_key(
            CameraTransformChannelId::Y,
            ScalarKey { frame: key.frame, value: key.y, interp: key.effective_interp_y(), breakdown: key.breakdown },
        );
        self.set_channel_key(
            CameraTransformChannelId::Zoom,
            ScalarKey { frame: key.frame, value: key.zoom, interp: key.effective_interp_zoom(), breakdown: key.breakdown },
        );
        self.set_channel_key(
            CameraTransformChannelId::Rotation,
            ScalarKey { frame: key.frame, value: key.rotation, interp: key.effective_interp_rot(), breakdown: key.breakdown },
        );
    }

    /// Removes keyframes at `frame` across all 2D transform channels, returning true when any existed.
    pub fn delete_key(&mut self, frame: u32) -> bool {
        self.ensure_migrated();
        let mut removed = false;
        for ch in CameraTransformChannelId::TWO_D {
            removed |= self.delete_channel_key(ch, frame);
        }
        let before = self.keys.len();
        self.keys.retain(|k| k.frame != frame);
        removed || self.keys.len() != before
    }

    /// Returns the legacy keyframe authored directly on `frame`, if unmigrated.
    pub fn key_at(&self, frame: u32) -> Option<&CameraKey> {
        self.keys.binary_search_by_key(&frame, |k| k.frame).ok().and_then(|i| self.keys.get(i))
    }

    /// Reverses keyframes inside `[start_frame..=end_frame]` across all 2D transform tracks.
    pub fn reverse_range(&mut self, start_frame: u32, end_frame: u32) -> usize {
        if end_frame <= start_frame {
            return 0;
        }
        self.ensure_migrated();
        let mut max_count = 0;
        for ch in CameraTransformChannelId::TWO_D {
            if let Some(tr) = self.channel_tracks.get_mut(&ch) {
                max_count = max_count.max(tr.reverse_range(start_frame, end_frame));
            }
        }
        max_count
    }

    /// Time-stretches keyframes inside `[start_frame..=end_frame]` relative to `start_frame`.
    pub fn stretch_range(&mut self, start_frame: u32, end_frame: u32, factor: f64, max_frame: u32) -> usize {
        if end_frame <= start_frame || !factor.is_finite() || factor <= 0.0 {
            return 0;
        }
        self.ensure_migrated();
        let mut max_count = 0;
        for ch in CameraTransformChannelId::TWO_D {
            let (def, lo, hi) = ch.bounds();
            let Some(tr) = self.channel_tracks.get_mut(&ch) else {
                continue;
            };
            let inside: Vec<ScalarKey> = tr.keys.iter().copied().filter(|k| (start_frame..=end_frame).contains(&k.frame)).collect();
            if inside.is_empty() {
                continue;
            }
            max_count = max_count.max(inside.len());
            tr.keys.retain(|k| !(start_frame..=end_frame).contains(&k.frame));
            for mut k in inside {
                let rel = f64::from(k.frame - start_frame) * factor;
                k.frame = (f64::from(start_frame) + rel).round().clamp(0.0, f64::from(max_frame)) as u32;
                tr.set_key(k, def, lo, hi);
            }
        }
        max_count
    }

    /// Copies synthesized keyframes inside `[start_frame..=end_frame]` shifted relative to `start_frame`.
    pub fn copy_range(&self, start_frame: u32, end_frame: u32) -> Vec<CameraKey> {
        if end_frame < start_frame {
            return Vec::new();
        }
        self.all_transform_key_frames()
            .into_iter()
            .filter(|f| (start_frame..=end_frame).contains(f))
            .filter_map(|f| {
                let mut k = self.synthesized_key_at(f)?;
                k.frame -= start_frame;
                Some(k)
            })
            .collect()
    }

    /// Pastes relative keyframes starting at `at_frame`, clamped to `max_frame`.
    pub fn paste_keys(&mut self, at_frame: u32, keys: &[CameraKey], max_frame: u32) -> usize {
        let mut count = 0;
        for src in keys {
            let target = at_frame.saturating_add(src.frame);
            if target > max_frame {
                continue;
            }
            let mut k = src.clone();
            k.frame = target;
            self.set_key(k);
            count += 1;
        }
        count
    }
}

/// One deterministic camera switch marker on the timeline cut track.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CameraCut {
    pub frame: u32,
    pub camera_id: CameraId,
}

/// Timeline track switching deterministically between cameras at cut frames.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct CameraCutTrack {
    pub cuts: Vec<CameraCut>,
}

impl CameraCutTrack {
    pub fn normalize(&mut self, valid_ids: &[CameraId]) {
        if !valid_ids.is_empty() {
            self.cuts.retain(|c| valid_ids.contains(&c.camera_id));
        }
        self.cuts.sort_by_key(|c| c.frame);
        let mut deduped: Vec<CameraCut> = Vec::with_capacity(self.cuts.len().min(MAX_CAMERA_CUTS));
        for cut in self.cuts.drain(..) {
            if let Some(last) = deduped.last_mut()
                && last.frame == cut.frame
            {
                *last = cut;
            } else if deduped.len() < MAX_CAMERA_CUTS {
                deduped.push(cut);
            }
        }
        self.cuts = deduped;
    }

    pub fn add_cut(&mut self, frame: u32, camera_id: CameraId) {
        if let Some(existing) = self.cuts.iter_mut().find(|c| c.frame == frame) {
            existing.camera_id = camera_id;
        } else if self.cuts.len() < MAX_CAMERA_CUTS {
            let pos = self.cuts.partition_point(|c| c.frame < frame);
            self.cuts.insert(pos, CameraCut { frame, camera_id });
        }
    }

    pub fn remove_cut(&mut self, frame: u32) -> bool {
        let before = self.cuts.len();
        self.cuts.retain(|c| c.frame != frame);
        self.cuts.len() != before
    }

    /// Returns the active [`CameraId`] at `frame` according to cut markers, if any.
    pub fn camera_at(&self, frame: usize) -> Option<CameraId> {
        let idx = self.cuts.partition_point(|c| (c.frame as usize) <= frame);
        if idx == 0 { None } else { self.cuts.get(idx - 1).map(|c| c.camera_id) }
    }
}

/// Multi-camera container stored on a [`crate::Document`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct CameraRig {
    pub tracks: Vec<CameraTrack>,
    pub active_camera_id: Option<CameraId>,
    pub cuts: CameraCutTrack,
    pub next_id: u64,
}

impl Default for CameraRig {
    fn default() -> Self {
        Self { tracks: Vec::new(), active_camera_id: None, cuts: CameraCutTrack::default(), next_id: 2 }
    }
}

impl CameraRig {
    /// Migrates a legacy single [`CameraTrack`] into a multi-camera rig.
    pub fn from_single(mut track: CameraTrack) -> Self {
        let id = if track.id.0 == 0 { CameraId::default() } else { track.id };
        track.id = id;
        if track.name.trim().is_empty() {
            track.name = "Camera 1".into();
        }
        track.normalize();
        Self { tracks: vec![track], active_camera_id: Some(id), cuts: CameraCutTrack::default(), next_id: id.0.saturating_add(1).max(2) }
    }

    pub fn alloc_id(&mut self) -> CameraId {
        let mut id = self.next_id.max(1);
        while self.tracks.iter().any(|t| t.id.0 == id) {
            id = id.saturating_add(1);
        }
        self.next_id = id.saturating_add(1);
        CameraId(id)
    }

    pub fn normalize(&mut self) {
        self.tracks.truncate(MAX_CAMERAS);
        let mut seen_ids = Vec::with_capacity(self.tracks.len());
        let mut max_id = 1u64;
        for track in &mut self.tracks {
            if track.id.0 == 0 || seen_ids.contains(&track.id) {
                let mut candidate = max_id.saturating_add(1);
                while seen_ids.contains(&CameraId(candidate)) {
                    candidate = candidate.saturating_add(1);
                }
                track.id = CameraId(candidate);
            }
            seen_ids.push(track.id);
            max_id = max_id.max(track.id.0);
            track.normalize();
        }
        self.next_id = self.next_id.max(max_id.saturating_add(1));
        if let Some(active) = self.active_camera_id
            && !seen_ids.contains(&active)
        {
            self.active_camera_id = self.tracks.first().map(|t| t.id);
        }
        if self.active_camera_id.is_none() {
            self.active_camera_id = self.tracks.first().map(|t| t.id);
        }
        self.cuts.normalize(&seen_ids);
    }

    pub fn add_camera(&mut self, name: Option<&str>, preset: CameraAspectPreset) -> Option<&mut CameraTrack> {
        if self.tracks.len() >= MAX_CAMERAS {
            return None;
        }
        let id = self.alloc_id();
        let label = name.map(str::trim).filter(|s| !s.is_empty()).map(str::to_string).unwrap_or_else(|| format!("Camera {}", self.tracks.len() + 1));
        let mut track = CameraTrack::new(id, label);
        track.aspect_preset = preset;
        self.tracks.push(track);
        if self.active_camera_id.is_none() {
            self.active_camera_id = Some(id);
        }
        self.tracks.last_mut()
    }

    pub fn remove_camera(&mut self, id: CameraId) -> bool {
        let before = self.tracks.len();
        self.tracks.retain(|t| t.id != id);
        if self.tracks.len() == before {
            return false;
        }
        self.cuts.cuts.retain(|c| c.camera_id != id);
        if self.active_camera_id == Some(id) {
            self.active_camera_id = self.tracks.first().map(|t| t.id);
        }
        true
    }

    pub fn camera(&self, id: CameraId) -> Option<&CameraTrack> {
        self.tracks.iter().find(|t| t.id == id)
    }

    pub fn camera_mut(&mut self, id: CameraId) -> Option<&mut CameraTrack> {
        self.tracks.iter_mut().find(|t| t.id == id)
    }

    pub fn active_camera(&self) -> Option<&CameraTrack> {
        self.active_camera_id.and_then(|id| self.camera(id)).or_else(|| self.tracks.first())
    }

    pub fn active_camera_mut(&mut self) -> Option<&mut CameraTrack> {
        let id = self.active_camera_id;
        if let Some(id) = id
            && let Some(pos) = self.tracks.iter().position(|t| t.id == id)
        {
            return self.tracks.get_mut(pos);
        }
        self.tracks.first_mut()
    }

    /// Resolves the deterministic camera at `frame`, checking the cut track before falling back to `active_camera_id`.
    pub fn camera_at_frame(&self, frame: usize) -> Option<&CameraTrack> {
        if let Some(cut_id) = self.cuts.camera_at(frame)
            && let Some(cam) = self.camera(cut_id)
        {
            return Some(cam);
        }
        self.active_camera()
    }

    pub fn eval_base_at(&self, frame: usize, fps: f32) -> CameraPose {
        self.camera_at_frame(frame).map_or_else(CameraPose::default, |c| c.eval_base_at(frame, fps))
    }

    pub fn eval_final_at(&self, frame: usize, fps: f32) -> CameraPose {
        self.camera_at_frame(frame).map_or_else(CameraPose::default, |c| c.eval_final_at(frame, fps))
    }
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn hash_unit_f64(seed: u64, channel: u64, lattice_idx: i64) -> f64 {
    let h = splitmix64(seed ^ channel.wrapping_mul(0x517c_c1b7_2722_0a95));
    let h = splitmix64(h ^ (lattice_idx as u64));
    let u = ((h >> 11) as f64) / ((1u64 << 53) as f64);
    u * 2.0 - 1.0
}

fn value_noise_1d(seed: u64, channel: u64, phase: f64) -> f64 {
    let i0 = phase.floor() as i64;
    let f = phase - (i0 as f64);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let a = hash_unit_f64(seed, channel, i0);
    let b = hash_unit_f64(seed, channel, i0.saturating_add(1));
    a + (b - a) * u
}

fn smooth_noise_1d(seed: u64, channel: u64, phase: f64, smoothing: f64) -> f64 {
    let primary = value_noise_1d(seed, channel, phase);
    let detail_weight = (1.0 - smoothing.clamp(0.0, 1.0)) * 0.35;
    if detail_weight <= 1e-6 {
        return primary;
    }
    let detail = value_noise_1d(seed.wrapping_add(313), channel.wrapping_add(100), phase * 2.35 + 4.1);
    (primary + detail * detail_weight) / (1.0 + detail_weight)
}

fn finite_clamp(v: f32, fallback: f32, min: f32, max: f32) -> f32 {
    if v.is_finite() { v.clamp(min, max) } else { fallback }
}

fn canon_bits(v: f32) -> u32 {
    if !v.is_finite() || v == 0.0 { 0.0f32.to_bits() } else { v.to_bits() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interpolates_hold_linear_log_zoom_and_ease_in_out() {
        let mut track = CameraTrack::default();
        track.set_key(CameraKey { frame: 0, x: 0.0, y: 0.0, zoom: 1.0, rotation: 0.0, interp: CameraInterp::Linear, ..Default::default() });
        track.set_key(CameraKey { frame: 4, x: 40.0, y: 20.0, zoom: 2.0, rotation: 20.0, interp: CameraInterp::Hold, ..Default::default() });
        track.set_key(CameraKey { frame: 8, x: 80.0, y: 0.0, zoom: 1.0, rotation: 350.0, interp: CameraInterp::EaseInOut, ..Default::default() });
        track.set_key(CameraKey { frame: 12, x: 160.0, y: 0.0, zoom: 1.0, rotation: 370.0, interp: CameraInterp::Linear, ..Default::default() });

        let mid_lin = track.eval_at(2);
        assert!((mid_lin.x - 20.0).abs() < 1e-4);
        // Log-space zoom midpoint between 1.0 and 2.0 is sqrt(2) ≈ 1.4142135.
        assert!((mid_lin.zoom - 2.0_f32.sqrt()).abs() < 1e-4);

        let held = track.eval_at(7);
        assert!((held.x - 40.0).abs() < 1e-4);
        assert!((held.zoom - 2.0).abs() < 1e-4);

        let eased = track.eval_at(9);
        assert!((eased.x - 92.5).abs() < 1e-3);
        let mid_rot = track.eval_at(10);
        assert!((mid_rot.x - 120.0).abs() < 1e-4);
        // Unwrapped rotation crosses 360 cleanly instead of wrapping backwards.
        assert!((mid_rot.rotation - 360.0).abs() < 1e-4);
    }

    #[test]
    fn per_channel_bezier_and_overshoot_evaluate_cleanly() {
        let mut track = CameraTrack::default();
        track.set_key(CameraKey {
            frame: 0,
            x: 0.0,
            y: 0.0,
            zoom: 1.0,
            rotation: 0.0,
            interp: CameraInterp::Linear,
            interp_x: Some(CameraInterp::Bezier { cp1: [0.2, 1.5], cp2: [0.8, 1.5] }),
            interp_zoom: Some(CameraInterp::Hold),
            ..Default::default()
        });
        track.set_key(CameraKey { frame: 10, x: 100.0, y: 100.0, zoom: 4.0, rotation: 720.0, ..Default::default() });

        let p = track.eval_base_at(5, 24.0);
        assert!(p.x > 100.0, "expected Bezier Y overshoot on X channel, got {}", p.x);
        assert!((p.y - 50.0).abs() < 1e-4, "Y channel remains linear");
        assert!((p.zoom - 1.0).abs() < 1e-4, "Zoom channel remains Hold");
        assert!((p.rotation - 360.0).abs() < 1e-4, "Unwrapped multi-turn rotation");
    }

    #[test]
    fn sanitizes_non_finite_values_and_computes_viewport_corners() {
        let mut bad = CameraKey {
            frame: 0,
            x: f32::NAN,
            y: f32::INFINITY,
            zoom: -5.0,
            rotation: f32::NEG_INFINITY,
            interp: CameraInterp::Bezier { cp1: [-2.0, f32::NAN], cp2: [3.0, 2.0] },
            ..Default::default()
        };
        bad.sanitize();
        assert_eq!(bad.x, 0.0);
        assert_eq!(bad.y, 0.0);
        assert_eq!(bad.zoom, MIN_CAMERA_ZOOM);
        assert_eq!(bad.rotation, 0.0);
        assert_eq!(bad.interp, CameraInterp::Bezier { cp1: [0.0, 0.0], cp2: [1.0, 2.0] });

        let pose = CameraPose { x: 10.0, y: 0.0, zoom: 2.0, rotation: 0.0 };
        let corners = pose.viewport_corners(Size::new(100, 80));
        assert!((corners[0][0] - 35.0).abs() < 1e-6);
        assert!((corners[0][1] - 20.0).abs() < 1e-6);
        assert!((corners[2][0] - 85.0).abs() < 1e-6);
        assert!((corners[2][1] - 60.0).abs() < 1e-6);
    }

    #[test]
    fn legacy_single_camera_roundtrip() {
        let legacy_json = r#"{
            "enabled": true,
            "keys": [
                {"frame": 0, "x": 0.0, "y": 0.0, "zoom": 1.0, "rotation": 0.0, "interp": "linear"},
                {"frame": 6, "x": 30.0, "y": -15.0, "zoom": 2.0, "rotation": 45.0, "interp": "easeInOut"}
            ]
        }"#;
        let legacy: CameraTrack = serde_json::from_str(legacy_json).expect("legacy CameraTrack loads");
        assert_eq!(legacy.keys.len(), 2);
        assert_eq!(legacy.keys[0].interp, CameraInterp::Linear);
        assert_eq!(legacy.keys[1].interp, CameraInterp::EaseInOut);

        let mut rig = CameraRig::from_single(legacy);
        rig.normalize();
        let encoded = serde_json::to_string(&rig).expect("rig serializes");
        let back: CameraRig = serde_json::from_str(&encoded).expect("rig deserializes");
        assert_eq!(back, rig);
    }

    #[test]
    fn deterministic_forward_equals_backward_shake() {
        let mut track = CameraTrack::default();
        track.set_key(CameraKey { frame: 0, x: 0.0, y: 0.0, zoom: 1.0, rotation: 0.0, ..Default::default() });
        track.set_key(CameraKey { frame: 24, x: 100.0, y: 50.0, zoom: 2.0, rotation: 30.0, ..Default::default() });
        track.handheld = HandheldShake { enabled: true, preset: HandheldPreset::Action, ..HandheldShake::default() };
        track.impact_shakes.push(ImpactShake { id: 1, start_frame: 8, duration_frames: 10, intensity: 24.0, decay: 3.0, seed: 42 });

        let base_mid = track.eval_base_at(10, 24.0);
        let mut forward = Vec::new();
        for f in 0..=24 {
            forward.push(track.eval_final_at(f, 24.0));
        }
        let mut backward = Vec::new();
        for f in (0..=24).rev() {
            backward.push(track.eval_final_at(f, 24.0));
        }
        backward.reverse();
        assert_eq!(forward, backward, "forward and backward scrubbing must be bit-identical");
        // Verify eval_base_at never bakes shake.
        assert_ne!(base_mid, forward[10]);
        assert!((base_mid.x - track.eval_at(10).x).abs() < 1e-6);
    }

    #[test]
    fn bezier_reverse_symmetry() {
        let curve = CameraInterp::Bezier { cp1: [0.15, 0.85], cp2: [0.65, 0.2] };
        let rev = curve.reversed();
        assert_eq!(rev, CameraInterp::Bezier { cp1: [1.0 - 0.65, 1.0 - 0.2], cp2: [1.0 - 0.15, 1.0 - 0.85] }.sanitized());

        for i in 0..=20 {
            let t = i as f64 / 20.0;
            let a = curve.eval_f64(t);
            let b = 1.0 - rev.eval_f64(1.0 - t);
            assert!((a - b).abs() < 1e-5, "symmetry mismatch at t={t}: {a} vs {b}");
        }

        let mut track = CameraTrack::default();
        track.set_key(CameraKey { frame: 0, x: 0.0, interp: curve, ..Default::default() });
        track.set_key(CameraKey { frame: 10, x: 100.0, interp: CameraInterp::Linear, ..Default::default() });
        assert_eq!(track.reverse_range(0, 10), 2);
        assert!((f64::from(track.eval_base_at(3, 24.0).x) - 100.0 * curve.eval_f64(0.7)).abs() < 1e-3);
    }

    #[test]
    fn viewport_vs_export_affine_parity() {
        let doc_size = Size::new(1920, 1080);
        let out_size = CameraAspectPreset::Square1x1.output_size(doc_size);
        assert_eq!(out_size, Size::new(1080, 1080));

        let pose = CameraPose { x: 120.0, y: -45.0, zoom: 1.5, rotation: 18.0 };
        let aff = pose.doc_from_viewport_affine(doc_size, out_size);
        let corners = pose.viewport_corners_for_output(doc_size, out_size);

        // Center of output maps directly to (doc_center + (x, y)).
        let center = aff.apply(Point::new(f64::from(out_size.width) * 0.5, f64::from(out_size.height) * 0.5));
        assert!((center.x - (960.0 + 120.0)).abs() < 1e-6);
        assert!((center.y - (540.0 - 45.0)).abs() < 1e-6);

        // Isotropic scale check: width and height in document space match for 1:1 output aspect.
        let top_len = ((corners[1][0] - corners[0][0]).powi(2) + (corners[1][1] - corners[0][1]).powi(2)).sqrt();
        let left_len = ((corners[3][0] - corners[0][0]).powi(2) + (corners[3][1] - corners[0][1]).powi(2)).sqrt();
        assert!((top_len - left_len).abs() < 1e-6, "isotropic affine must never stretch: {top_len} vs {left_len}");
        assert!((top_len - 1080.0 / 1.5).abs() < 1e-5);
    }

    #[test]
    fn multi_camera_cut_track_and_pivot_math() {
        let mut rig = CameraRig::default();
        let id_a = rig.add_camera(Some("Wide"), CameraAspectPreset::MatchCanvas).expect("cam a").id;
        let id_b = rig.add_camera(Some("Close"), CameraAspectPreset::Widescreen16x9).expect("cam b").id;
        rig.active_camera_id = Some(id_a);
        rig.camera_mut(id_a).unwrap().set_key(CameraKey { frame: 0, x: 10.0, ..Default::default() });
        rig.camera_mut(id_b).unwrap().set_key(CameraKey { frame: 0, x: 250.0, zoom: 2.0, ..Default::default() });
        rig.cuts.add_cut(10, id_b);
        rig.cuts.add_cut(20, id_a);

        assert_eq!(rig.camera_at_frame(0).unwrap().id, id_a);
        assert_eq!(rig.camera_at_frame(10).unwrap().id, id_b);
        assert!((rig.eval_base_at(12, 24.0).x - 250.0).abs() < 1e-4);
        assert_eq!(rig.camera_at_frame(20).unwrap().id, id_a);

        // Pivot stability check: doc point at pivot maps to same viewport fractional position before & after zoom+rot.
        let doc_size = Size::new(400, 300);
        let base = CameraPose { x: 20.0, y: -10.0, zoom: 1.0, rotation: 0.0 };
        let pivot = [250.0, 120.0];
        let (nx, ny) = pivot_zoom_rotate_offset(base, doc_size, pivot, 2.0, 30.0);
        let next = CameraPose { x: nx, y: ny, zoom: 2.0, rotation: 30.0 };
        let aff_old = base.doc_from_viewport_affine(doc_size, doc_size);
        let aff_new = next.doc_from_viewport_affine(doc_size, doc_size);
        // Check a point mapped from viewport normalized coords matches pivot in both.
        let vp_test = Point::new(230.0, 130.0);
        assert!((aff_old.apply(vp_test).x - pivot[0]).abs() < 1e-4);
        assert!((aff_new.apply(vp_test).x - pivot[0]).abs() < 1e-3);
        assert!((aff_new.apply(vp_test).y - pivot[1]).abs() < 1e-3);
    }

    #[test]
    fn camera_key_breakdown_defaults_false_and_roundtrips() {
        let legacy_json = r#"{"frame":4,"x":10.0,"y":-5.0,"zoom":1.5,"rotation":0.0,"interp":"linear"}"#;
        let legacy: CameraKey = serde_json::from_str(legacy_json).expect("legacy CameraKey loads");
        assert!(!legacy.breakdown);

        let default_json = serde_json::to_string(&legacy).expect("serialize default key");
        assert!(!default_json.contains("breakdown"), "false breakdown must be skipped: {default_json}");

        let bd_key = CameraKey { frame: 8, breakdown: true, ..Default::default() };
        let bd_json = serde_json::to_string(&bd_key).expect("serialize breakdown key");
        assert!(bd_json.contains("\"breakdown\":true"), "true breakdown must serialize: {bd_json}");
        let back: CameraKey = serde_json::from_str(&bd_json).expect("deserialize breakdown key");
        assert!(back.breakdown);
    }

    #[test]
    fn test_multiplane_disabled_is_neutral() {
        let mp = CameraMultiplane {
            enabled: false,
            focal_length_mm: 35.0,
            near_clip: 120.0,
            cam_z: 400.0,
            dof: CameraDof { enabled: true, focus_z: -50.0, focus_band: 10.0, aperture: 80.0, max_blur_radius: 40.0 },
            haze: CameraHaze { enabled: true, start_z: 0.0, end_z: 200.0, density: 0.8, color_rgb: [0.5, 0.6, 0.7] },
            depth_keys: Vec::new(),
            ..CameraMultiplane::default()
        };
        let proj = mp.project_layer(1920.0, 500.0, false, CameraDepthPose { cam_z: 400.0, focus_z: -50.0 });
        assert!(proj.visible);
        assert!((proj.optical_distance - mp.reference_distance(1920.0)).abs() < 1e-4);
        assert!((proj.scale - 1.0).abs() < 1e-6);
        assert!((proj.parallax_factor - 1.0).abs() < 1e-6);
        assert!((proj.near_alpha - 1.0).abs() < 1e-6);
        assert_eq!(proj.blur_radius_px, 0.0);
        assert_eq!(proj.haze_factor, 0.0);
    }

    #[test]
    fn test_multiplane_maintain_size_and_dolly_push_in() {
        let mp = CameraMultiplane { enabled: true, focal_length_mm: 50.0, ..CameraMultiplane::default() };
        let neutral_pose = CameraDepthPose::default();
        assert!(neutral_pose.is_neutral());

        let near_at_zero = mp.project_layer(1080.0, -300.0, true, neutral_pose);
        let stage_at_zero = mp.project_layer(1080.0, 0.0, true, neutral_pose);
        let far_at_zero = mp.project_layer(1080.0, 600.0, true, neutral_pose);
        assert!((near_at_zero.scale - 1.0).abs() < 1e-5);
        assert!((stage_at_zero.scale - 1.0).abs() < 1e-5);
        assert!((far_at_zero.scale - 1.0).abs() < 1e-5);
        assert!(near_at_zero.parallax_factor > stage_at_zero.parallax_factor);
        assert!(stage_at_zero.parallax_factor > far_at_zero.parallax_factor);

        // Dolly push-in (cam_z > 0.0) enlarges near layers faster than stage and far layers.
        let push_in = CameraDepthPose { cam_z: 250.0, focus_z: 0.0 };
        let near_push = mp.project_layer(1080.0, -300.0, true, push_in);
        let stage_push = mp.project_layer(1080.0, 0.0, true, push_in);
        let far_push = mp.project_layer(1080.0, 600.0, true, push_in);
        assert!(near_push.scale > stage_push.scale, "near {} should exceed stage {}", near_push.scale, stage_push.scale);
        assert!(stage_push.scale > far_push.scale, "stage {} should exceed far {}", stage_push.scale, far_push.scale);
        assert!(far_push.scale > 1.0, "dolly push-in should still enlarge far layer slightly");
    }

    #[test]
    fn test_multiplane_near_clip_fade_and_cull() {
        let mp = CameraMultiplane { enabled: true, near_clip: 100.0, ..CameraMultiplane::default() };
        let ref_d = mp.reference_distance(1080.0);

        // Exactly at near_clip -> culled.
        let at_clip = mp.project_layer(1080.0, 0.0, true, CameraDepthPose { cam_z: ref_d - 100.0, focus_z: 0.0 });
        assert!(!at_clip.visible);
        assert_eq!(at_clip.near_alpha, 0.0);
        assert_eq!(at_clip.scale, 0.0);
        assert_eq!(at_clip.parallax_factor, 0.0);

        // Behind camera -> culled.
        let behind = mp.project_layer(1080.0, 0.0, true, CameraDepthPose { cam_z: ref_d + 50.0, focus_z: 0.0 });
        assert!(!behind.visible);

        // Midpoint of near_clip..near_clip*1.5 (optical_distance = 125.0) -> smoothstep(0.5) == 0.5.
        let mid_fade = mp.project_layer(1080.0, 0.0, true, CameraDepthPose { cam_z: ref_d - 125.0, focus_z: 0.0 });
        assert!(mid_fade.visible);
        assert!((mid_fade.near_alpha - 0.5).abs() < 1e-4, "expected 0.5 alpha, got {}", mid_fade.near_alpha);

        // At near_clip*1.5 -> full alpha.
        let past_fade = mp.project_layer(1080.0, 0.0, true, CameraDepthPose { cam_z: ref_d - 150.0, focus_z: 0.0 });
        assert!(past_fade.visible);
        assert!((past_fade.near_alpha - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_multiplane_dof_and_haze_math() {
        let mp = CameraMultiplane {
            enabled: true,
            dof: CameraDof { enabled: true, focus_z: 100.0, focus_band: 50.0, aperture: DEFAULT_DOF_APERTURE, max_blur_radius: 30.0 },
            haze: CameraHaze { enabled: true, start_z: 200.0, end_z: 600.0, density: 0.4, color_rgb: DEFAULT_HAZE_COLOR_RGB },
            ..CameraMultiplane::default()
        };
        let pose = CameraDepthPose { cam_z: 0.0, focus_z: 100.0 };

        // Inside focus_band [50..=150] -> zero blur.
        let in_focus_center = mp.project_layer(1080.0, 100.0, true, pose);
        let in_focus_edge = mp.project_layer(1080.0, 150.0, true, pose);
        assert_eq!(in_focus_center.blur_radius_px, 0.0);
        assert_eq!(in_focus_edge.blur_radius_px, 0.0);

        // Outside focus_band -> monotonic increase, capped at max_blur_radius.
        let blur_near = mp.project_layer(1080.0, 300.0, true, pose).blur_radius_px;
        let blur_far = mp.project_layer(1080.0, 800.0, true, pose).blur_radius_px;
        let blur_extreme = mp.project_layer(1080.0, 20_000.0, true, pose).blur_radius_px;
        assert!(blur_near > 0.0);
        assert!(blur_far > blur_near);
        assert!((blur_extreme - 30.0).abs() < 1e-5);

        // Haze smoothstep across start_z (200) .. end_z (600) with density 0.4.
        let haze_before = mp.project_layer(1080.0, 150.0, true, pose).haze_factor;
        let haze_mid = mp.project_layer(1080.0, 400.0, true, pose).haze_factor;
        let haze_end = mp.project_layer(1080.0, 600.0, true, pose).haze_factor;
        let haze_beyond = mp.project_layer(1080.0, 1500.0, true, pose).haze_factor;
        assert_eq!(haze_before, 0.0);
        assert!((haze_mid - 0.2).abs() < 1e-5, "expected 0.2 haze at midpoint, got {haze_mid}");
        assert!((haze_end - 0.4).abs() < 1e-5);
        assert!((haze_beyond - 0.4).abs() < 1e-5);
    }

    #[test]
    fn test_multiplane_depth_key_interpolation_and_serde() {
        // Default CameraTrack omits multiplane in JSON.
        let default_track = CameraTrack::default();
        assert!(default_track.multiplane.is_default());
        let default_json = serde_json::to_string(&default_track).expect("serialize default track");
        assert!(!default_json.contains("multiplane"), "default multiplane must be skipped: {default_json}");

        let mut mp = CameraMultiplane {
            enabled: true,
            focal_length_mm: 35.0,
            near_clip: 60.0,
            cam_z: 10.0,
            dof: CameraDof { enabled: true, focus_z: 25.0, ..CameraDof::default() },
            haze: CameraHaze { enabled: true, density: 0.5, ..CameraHaze::default() },
            depth_keys: Vec::new(),
            ..CameraMultiplane::default()
        };
        // Empty depth_keys falls back to mp.cam_z and mp.dof.focus_z.
        let fallback = mp.eval_depth_at(5);
        assert_eq!(fallback, CameraDepthPose { cam_z: 10.0, focus_z: 25.0 });

        mp.set_depth_key(CameraDepthKey {
            frame: 0,
            cam_z: 0.0,
            focus_z: 0.0,
            interp: CameraInterp::Linear,
            interp_cam_z: Some(CameraInterp::Hold),
            interp_focus_z: Some(CameraInterp::Linear),
        });
        mp.set_depth_key(CameraDepthKey {
            frame: 10,
            cam_z: 200.0,
            focus_z: 400.0,
            interp: CameraInterp::EaseInOut,
            interp_cam_z: None,
            interp_focus_z: None,
        });

        let mid = mp.eval_depth_at(5);
        assert!((mid.cam_z - 0.0).abs() < 1e-4, "cam_z held at 0.0, got {}", mid.cam_z);
        assert!((mid.focus_z - 200.0).abs() < 1e-4, "focus_z linear midpoint 200.0, got {}", mid.focus_z);

        let end = mp.eval_depth_at(20);
        assert!((end.cam_z - 200.0).abs() < 1e-4);
        assert!((end.focus_z - 400.0).abs() < 1e-4);

        let mut track = CameraTrack { multiplane: mp, ..CameraTrack::default() };
        track.normalize();
        let encoded = serde_json::to_string(&track).expect("serialize multiplane track");
        assert!(encoded.contains("multiplane"), "non-default multiplane must serialize");
        let decoded: CameraTrack = serde_json::from_str(&encoded).expect("deserialize multiplane track");
        assert_eq!(decoded, track);

        assert!(track.multiplane.remove_depth_key(0));
        assert!(!track.multiplane.remove_depth_key(999));
        assert_eq!(track.multiplane.cam_z_track.len(), 1);
        assert_eq!(track.multiplane.focus_z_track.len(), 1);
    }

    #[test]
    fn camera_post_fx_defaults_sanitize_and_serde_skip_when_default() {
        let default_track = CameraTrack::default();
        assert!(default_track.post_fx.is_default());
        assert!(!default_track.post_fx.has_any_effect());
        assert!(!default_track.post_fx.is_active());
        let default_json = serde_json::to_string(&default_track).expect("serialize default track");
        assert!(!default_json.contains("postFx"), "default postFx must be skipped: {default_json}");

        let mut hostile = CameraPostFx {
            enabled: true,
            bloom: CameraBloom {
                enabled: true,
                threshold: f32::NAN,
                soft_knee: 9.0,
                intensity: -5.0,
                radius_px: 999.0,
                tint_rgb: [f32::INFINITY, -1.0, 2.0],
            },
            chromatic_aberration: CameraChromaticAberration { enabled: true, strength_px: 500.0, radial: false },
            vignette: CameraVignette {
                enabled: true,
                intensity: f32::NEG_INFINITY,
                roundness: 4.0,
                feather: 0.0,
                color_rgb: [f32::NAN, 0.5, 5.0],
            },
            film_grain: CameraFilmGrain {
                enabled: true,
                amount: 3.0,
                size: 0.1,
                colored: true,
                animated: false,
                seed: 77,
            },
            letterbox: CameraLetterbox {
                enabled: true,
                height_pct: 90.0,
                opacity: -2.0,
                color_rgb: [-0.5, f32::NAN, 1.5],
            },
        };
        hostile.sanitize();
        assert!(hostile.is_active());
        assert_eq!(hostile.bloom.threshold, CameraBloom::default().threshold);
        assert_eq!(hostile.bloom.soft_knee, 1.0);
        assert_eq!(hostile.bloom.intensity, 0.0);
        assert_eq!(hostile.bloom.radius_px, MAX_POST_FX_BLOOM_RADIUS_PX);
        assert_eq!(hostile.bloom.tint_rgb, [1.0, 0.0, 1.0]);
        assert_eq!(hostile.chromatic_aberration.strength_px, MAX_POST_FX_CA_STRENGTH_PX);
        assert_eq!(hostile.vignette.intensity, CameraVignette::default().intensity);
        assert_eq!(hostile.vignette.roundness, 1.0);
        assert_eq!(hostile.vignette.feather, 0.05);
        assert_eq!(hostile.vignette.color_rgb, [0.0, 0.5, 1.0]);
        assert_eq!(hostile.film_grain.amount, 1.0);
        assert_eq!(hostile.film_grain.size, MIN_POST_FX_GRAIN_SIZE);
        assert_eq!(hostile.letterbox.height_pct, MAX_POST_FX_LETTERBOX_PCT);
        assert_eq!(hostile.letterbox.opacity, 0.0);
        assert_eq!(hostile.letterbox.color_rgb, [0.0, 0.0, 1.0]);

        let mut track = CameraTrack { post_fx: hostile, ..CameraTrack::default() };
        track.normalize();
        let encoded = serde_json::to_string(&track).expect("serialize postFx track");
        assert!(encoded.contains("postFx"), "non-default postFx must serialize");
        let decoded: CameraTrack = serde_json::from_str(&encoded).expect("deserialize postFx track");
        assert_eq!(decoded, track);
    }

    fn assert_wind_mist_and_legacy_particles_serde() {
        let mist = CameraParticles {
            enabled: true,
            kind: ParticleKind::WindMist,
            count: 320,
            gust_strength: 0.75,
            swirl_strength: 0.65,
            ..CameraParticles::default()
        };
        let mist_json = serde_json::to_string(&mist).expect("serialize WindMist particles");
        assert!(mist_json.contains("\"windMist\""), "WindMist must serialize as camelCase windMist: {mist_json}");
        let mist_back: CameraParticles = serde_json::from_str(&mist_json).expect("deserialize WindMist particles");
        assert_eq!(mist_back, mist);

        let legacy_json = r#"{
            "enabled": true,
            "kind": "snow",
            "count": 200,
            "sizePx": 6.0,
            "opacity": 0.9,
            "speedPxS": 100.0,
            "windPxS": 20.0,
            "turbulencePx": 15.0,
            "zMin": -200.0,
            "zMax": 400.0,
            "colorRgb": [1.0, 1.0, 1.0],
            "secondaryColorRgb": [0.8, 0.9, 1.0],
            "additive": false,
            "seed": 7
        }"#;
        let legacy: CameraParticles = serde_json::from_str(legacy_json).expect("deserialize legacy CameraParticles");
        assert_eq!(legacy.gust_strength, 0.0);
        assert_eq!(legacy.swirl_strength, 0.0);
        assert_eq!(legacy.kind, ParticleKind::Snow);
    }

    #[test]
    fn camera_particles_defaults_sanitize_and_serde_skip_when_default() {
        assert_eq!(MAX_PARTICLE_COUNT, 15_000);
        let default_track = CameraTrack::default();
        assert!(default_track.particles.is_default() && !default_track.particles.is_active());
        assert_eq!((default_track.particles.gust_strength, default_track.particles.swirl_strength), (0.0, 0.0));
        let default_json = serde_json::to_string(&default_track).expect("serialize default track");
        assert!(!default_json.contains("particles"), "default particles must be skipped: {default_json}");

        let mut hostile = CameraParticles {
            enabled: true,
            kind: ParticleKind::Embers,
            count: 25_000,
            size_px: f32::NAN,
            opacity: 2.5,
            speed_px_s: -99_999.0,
            wind_px_s: f32::INFINITY,
            turbulence_px: -40.0,
            gust_strength: 2.5,
            swirl_strength: -0.4,
            z_min: 600.0,
            z_max: 200.0,
            color_rgb: [f32::NAN, -0.5, 3.0],
            secondary_color_rgb: [f32::NEG_INFINITY, 0.4, 1.5],
            additive: true,
            seed: 42,
        };
        hostile.sanitize();
        let def = CameraParticles::default();
        assert!(hostile.is_active());
        assert_eq!(
            (hostile.count, hostile.size_px, hostile.opacity, hostile.speed_px_s, hostile.wind_px_s),
            (MAX_PARTICLE_COUNT, def.size_px, 1.0, -MAX_PARTICLE_SPEED_PX_S, def.wind_px_s),
        );
        assert_eq!((hostile.turbulence_px, hostile.gust_strength, hostile.swirl_strength), (0.0, 1.0, 0.0));
        assert_eq!((hostile.z_min, hostile.z_max), (600.0, 600.0));
        assert_eq!(hostile.color_rgb, [def.color_rgb[0], 0.0, 1.0]);
        assert_eq!(hostile.secondary_color_rgb, [def.secondary_color_rgb[0], 0.4, 1.0]);

        let mut low_size = CameraParticles {
            size_px: 0.01,
            gust_strength: f32::NAN,
            swirl_strength: f32::INFINITY,
            z_min: f32::NAN,
            z_max: -90_000.0,
            ..CameraParticles::default()
        };
        low_size.sanitize();
        assert_eq!(
            (low_size.size_px, low_size.gust_strength, low_size.swirl_strength, low_size.z_min, low_size.z_max),
            (MIN_PARTICLE_SIZE_PX, 0.0, 0.0, 0.0, 0.0),
        );

        let mut track = CameraTrack { particles: hostile, ..CameraTrack::default() };
        track.normalize();
        let encoded = serde_json::to_string(&track).expect("serialize particles track");
        assert!(encoded.contains("particles"), "non-default particles must serialize");
        let decoded: CameraTrack = serde_json::from_str(&encoded).expect("deserialize particles track");
        assert_eq!(decoded, track);

        assert_wind_mist_and_legacy_particles_serde();
    }

    #[test]
    fn multi_layer_particles_and_camera_fx_tracks_serde_sanitize_and_eval() {
        // Legacy single-particles JSON deserializes with empty extra_particle_layers and fx_tracks.
        let legacy_json = r#"{"id":1,"name":"Cam","particles":{"enabled":true,"kind":"snow","count":42}}"#;
        let legacy: CameraTrack = serde_json::from_str(legacy_json).expect("legacy camera JSON must parse");
        assert!(legacy.extra_particle_layers.is_empty());
        assert!(legacy.fx_tracks.is_empty());
        assert_eq!(legacy.particle_layer_count(), 1);
        assert!(legacy.has_active_particles_at(0));

        // Default track omits both extraParticleLayers and fxTracks.
        let def_json = serde_json::to_string(&CameraTrack::default()).expect("serialize default track");
        assert!(!def_json.contains("extraParticleLayers"));
        assert!(!def_json.contains("fxTracks"));

        // All 40 CameraFxChannelId variants round-trip through string-keyed BTreeMap.
        assert_eq!(CameraFxChannelId::ALL.len(), 40);
        let mut track = CameraTrack::default();
        track.extra_particle_layers.push(CameraParticles { enabled: true, count: 10, seed: 2, ..CameraParticles::default() });
        track.extra_particle_layers.push(CameraParticles { enabled: true, count: 20, seed: 3, ..CameraParticles::default() });
        track.extra_particle_layers.push(CameraParticles { enabled: true, count: 30, seed: 4, ..CameraParticles::default() });
        track.extra_particle_layers.push(CameraParticles { enabled: true, count: 99, seed: 5, ..CameraParticles::default() });
        for (idx, &ch) in CameraFxChannelId::ALL.iter().enumerate() {
            let (def, _, _) = ch.bounds();
            track.set_fx_key(ch, ScalarKey { frame: (idx as u32) % 10, value: def, ..ScalarKey::default() });
            assert_eq!(CameraFxChannelId::from_id(ch.id()), Some(ch));
        }
        track.fx_tracks.insert(
            CameraFxChannelId::ParticleOpacity(ParticleLayerSlot::L1),
            ScalarTrack::from_keys(vec![ScalarKey { frame: 0, value: f32::NAN, ..ScalarKey::default() }, ScalarKey { frame: 10, value: 9.0, ..ScalarKey::default() }]),
        );
        track.fx_tracks.insert(
            CameraFxChannelId::ParticleCount(ParticleLayerSlot::L2),
            ScalarTrack::from_keys(vec![ScalarKey { frame: 0, value: -5.0, ..ScalarKey::default() }, ScalarKey { frame: 10, value: 99_999.0, ..ScalarKey::default() }]),
        );
        track.fx_tracks.insert(CameraFxChannelId::HazeDensity, ScalarTrack::from_keys(vec![ScalarKey { frame: 0, value: 0.2, ..ScalarKey::default() }, ScalarKey { frame: 10, value: 0.8, ..ScalarKey::default() }]));
        track.fx_tracks.insert(CameraFxChannelId::BloomIntensity, ScalarTrack::from_keys(vec![ScalarKey { frame: 0, value: 1.0, ..ScalarKey::default() }, ScalarKey { frame: 10, value: 3.0, ..ScalarKey::default() }]));
        track.fx_tracks.insert(CameraFxChannelId::HandheldXAmp, ScalarTrack::from_keys(vec![ScalarKey { frame: 0, value: 4.0, ..ScalarKey::default() }, ScalarKey { frame: 10, value: 20.0, ..ScalarKey::default() }]));
        track.normalize();
        assert_eq!(track.particle_layer_count(), MAX_PARTICLE_LAYERS);

        let encoded = serde_json::to_string(&track).expect("serialize full fx track");
        let decoded: CameraTrack = serde_json::from_str(&encoded).expect("deserialize full fx track");
        assert_eq!(decoded.fx_tracks.len(), CameraFxChannelId::ALL.len());
        assert_eq!(decoded.extra_particle_layers.len(), MAX_PARTICLE_LAYERS - 1);

        // Eval overrides only keyed fields and clamps hostile values safely.
        let p1 = decoded.eval_particle_layer_at(0, 5).expect("L1 eval");
        assert!((p1.opacity - 0.925).abs() < 1e-3, "NaN sanitized to 0.85 and 9.0 clamped to 1.0 -> mid 0.925, got {}", p1.opacity);
        let p2 = decoded.eval_particle_layer_at(1, 10).expect("L2 eval");
        assert_eq!(p2.count, MAX_PARTICLE_COUNT);
        assert!((decoded.eval_haze_at(5).density - 0.5).abs() < 1e-4);
        assert!((decoded.eval_post_fx_at(5).bloom.intensity - 2.0).abs() < 1e-4);
        assert!((decoded.eval_post_fx_at(5).vignette.intensity - CameraPostFx::default().vignette.intensity).abs() < 1e-4);
        assert!((decoded.eval_handheld_at_f64(5.0).x_amp - 12.0).abs() < 1e-4);
        assert!((decoded.eval_handheld_at_f64(5.0).y_amp - HandheldShake::default().y_amp).abs() < 1e-4);
    }

    #[test]
    fn normalize_prunes_orphaned_particle_fx_channels() {
        let mut track = CameraTrack::default();
        track.extra_particle_layers.push(CameraParticles { enabled: true, seed: 2, ..CameraParticles::default() });
        track.extra_particle_layers.push(CameraParticles { enabled: true, seed: 3, ..CameraParticles::default() });
        track.extra_particle_layers.push(CameraParticles { enabled: true, seed: 4, ..CameraParticles::default() });
        assert_eq!(track.particle_layer_count(), 4);

        let key = |frame, value| ScalarKey { frame, value, ..ScalarKey::default() };
        track.set_fx_key(CameraFxChannelId::ParticleWind(ParticleLayerSlot::L1), key(0, 10.0));
        track.set_fx_key(CameraFxChannelId::ParticleWind(ParticleLayerSlot::L3), key(0, 30.0));
        track.set_fx_key(CameraFxChannelId::ParticleWind(ParticleLayerSlot::L4), key(0, 40.0));
        track.set_fx_key(CameraFxChannelId::BloomIntensity, key(0, 1.5));

        // Shrink to 3 total layers (L1 + 2 extra layers: L2, L3).
        track.extra_particle_layers.truncate(2);
        track.normalize();
        assert_eq!(track.particle_layer_count(), 3);
        assert!(track.fx_track(CameraFxChannelId::ParticleWind(ParticleLayerSlot::L4)).is_none(), "L4 orphan FX track must be pruned");
        assert!(track.fx_track(CameraFxChannelId::ParticleWind(ParticleLayerSlot::L1)).is_some());
        assert!(track.fx_track(CameraFxChannelId::ParticleWind(ParticleLayerSlot::L3)).is_some());
        assert!(track.fx_track(CameraFxChannelId::BloomIntensity).is_some());
    }

    #[test]
    fn per_channel_camera_migration_independent_keys_and_log_zoom() {
        let legacy_json = r#"{
            "enabled": true,
            "keys": [
                {"frame": 0, "x": 0.0, "y": 10.0, "zoom": 1.0, "rotation": 0.0, "interp": "linear", "interpX": "easeIn"},
                {"frame": 10, "x": 100.0, "y": 30.0, "zoom": 4.0, "rotation": 40.0, "interp": "hold"}
            ],
            "multiplane": {
                "enabled": true,
                "depthKeys": [
                    {"frame": 0, "camZ": 0.0, "focusZ": 100.0, "interp": "linear", "interpCamZ": "hold"},
                    {"frame": 10, "camZ": 200.0, "focusZ": 300.0, "interp": "linear"}
                ]
            }
        }"#;
        let unmigrated: CameraTrack = serde_json::from_str(legacy_json).expect("legacy json");
        let before_pose = unmigrated.eval_base_at_f64(5.0, 24.0);
        let before_depth = unmigrated.multiplane.eval_depth_at_f64(5.0);

        let mut migrated = unmigrated.clone();
        migrated.normalize();
        assert!(migrated.keys.is_empty(), "legacy keys cleared after migration");
        assert!(migrated.multiplane.depth_keys.is_empty(), "legacy depth_keys cleared after migration");
        let after_pose = migrated.eval_base_at_f64(5.0, 24.0);
        let after_depth = migrated.multiplane.eval_depth_at_f64(5.0);

        assert!((before_pose.x - after_pose.x).abs() < 1e-4);
        assert!((before_pose.y - after_pose.y).abs() < 1e-4);
        assert!((before_pose.zoom - after_pose.zoom).abs() < 1e-4);
        assert!((after_pose.zoom - 2.0).abs() < 1e-4, "log-space zoom midpoint of 1.0..4.0 must be 2.0, got {}", after_pose.zoom);
        assert!((before_pose.rotation - after_pose.rotation).abs() < 1e-4);
        assert!((before_depth.cam_z - after_depth.cam_z).abs() < 1e-4);
        assert!((before_depth.focus_z - after_depth.focus_z).abs() < 1e-4);

        // Independent keying of Zoom leaves X/Y/Rotation unkeyed; CamZ leaves FocusZ unkeyed.
        let mut fresh = CameraTrack::default();
        fresh.set_channel_key(
            CameraTransformChannelId::Zoom,
            ScalarKey { frame: 0, value: 1.0, interp: CameraInterp::Linear, breakdown: false },
        );
        fresh.set_channel_key(
            CameraTransformChannelId::Zoom,
            ScalarKey { frame: 10, value: 4.0, interp: CameraInterp::Linear, breakdown: false },
        );
        assert!(fresh.channel_track(CameraTransformChannelId::Zoom).is_some());
        assert!(fresh.channel_track(CameraTransformChannelId::X).is_none());
        assert!(fresh.channel_track(CameraTransformChannelId::Y).is_none());
        assert!(fresh.channel_track(CameraTransformChannelId::Rotation).is_none());
        assert!((fresh.eval_base_at_f64(5.0, 24.0).zoom - 2.0).abs() < 1e-4);

        fresh.set_channel_key(
            CameraTransformChannelId::CamZ,
            ScalarKey { frame: 0, value: 50.0, interp: CameraInterp::Linear, breakdown: false },
        );
        assert!(fresh.channel_track(CameraTransformChannelId::CamZ).is_some());
        assert!(fresh.channel_track(CameraTransformChannelId::FocusZ).is_none());
    }
}
