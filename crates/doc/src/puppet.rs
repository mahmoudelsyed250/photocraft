//! Non-destructive keyframed Puppet Warp data model for per-layer animation rigs.
//!
//! Pure data and deterministic evaluation; solver caching and rendering live in `photocraft-compose`,
//! and `.pcraft` persistence lives in `photocraft-format`.

use std::collections::HashSet;
use std::hash::{Hash, Hasher};

use serde::{Deserialize, Serialize};

use crate::motion::ScalarTrack;

/// Maximum number of puppet pins stored on a single layer.
pub const MAX_PUPPET_PINS: usize = 64;
/// Maximum absolute mesh expansion in document pixels (`-200.0..=200.0`).
pub const MAX_PUPPET_EXPANSION_PX: f32 = 200.0;
/// Default mesh expansion in document pixels (matches `photocraft_algo::puppet`).
pub const DEFAULT_PUPPET_EXPANSION_PX: f32 = 2.0;
/// Maximum absolute pin rest coordinate or displacement offset in document pixels.
pub const MAX_PUPPET_COORD_PX: f32 = 100_000.0;
/// Maximum absolute unwrapped pin rotation angle in degrees.
pub const MAX_PUPPET_ROTATION_DEG: f32 = 36_000.0;
/// Maximum absolute pin draw depth (`-10_000..=10_000`).
pub const MAX_PUPPET_DEPTH: i32 = 10_000;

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

fn canon_f32_bits(v: f32) -> u32 {
    if v.is_nan() || v == 0.0 { 0.0f32.to_bits() } else { v.to_bits() }
}

fn canon_f64_bits(v: f64) -> u64 {
    if v.is_nan() || v == 0.0 { 0.0f64.to_bits() } else { v.to_bits() }
}

fn default_true() -> bool {
    true
}

fn default_expansion() -> f32 {
    DEFAULT_PUPPET_EXPANSION_PX
}

fn default_next_pin_id() -> u32 {
    1
}

fn is_zero_i32(v: &i32) -> bool {
    *v == 0
}

/// ARAP deformation stiffness mode for animated puppet rigs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum AnimPuppetMode {
    Rigid,
    #[default]
    Normal,
    Distort,
}

impl AnimPuppetMode {
    /// Stable camelCase identifier matching serde serialization.
    pub fn id(self) -> &'static str {
        match self {
            Self::Rigid => "rigid",
            Self::Normal => "normal",
            Self::Distort => "distort",
        }
    }

    /// Parses a mode from its stable [`Self::id`] string.
    pub fn from_id(s: &str) -> Option<Self> {
        match s {
            "rigid" => Some(Self::Rigid),
            "normal" => Some(Self::Normal),
            "distort" => Some(Self::Distort),
            _ => None,
        }
    }
}

/// Triangle mesh density preset for animated puppet rigs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum AnimPuppetDensity {
    Fewer,
    #[default]
    Normal,
    More,
}

impl AnimPuppetDensity {
    /// Stable camelCase identifier matching serde serialization.
    pub fn id(self) -> &'static str {
        match self {
            Self::Fewer => "fewer",
            Self::Normal => "normal",
            Self::More => "more",
        }
    }

    /// Parses a density from its stable [`Self::id`] string.
    pub fn from_id(s: &str) -> Option<Self> {
        match s {
            "fewer" => Some(Self::Fewer),
            "normal" => Some(Self::Normal),
            "more" => Some(Self::More),
            _ => None,
        }
    }
}

/// Per-layer unique identifier for a puppet pin.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct PuppetPinId(pub u32);

/// One animated puppet pin: rest position (`src`), draw depth, rotation lock, and keyable offsets.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct PuppetPinTrack {
    pub id: PuppetPinId,
    pub name: String,
    /// Rest position in document pixels.
    pub src: [f32; 2],
    #[serde(default, skip_serializing_if = "is_zero_i32")]
    pub depth: i32,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub fixed_rotate: bool,
    #[serde(default, skip_serializing_if = "ScalarTrack::is_empty")]
    pub dx: ScalarTrack,
    #[serde(default, skip_serializing_if = "ScalarTrack::is_empty")]
    pub dy: ScalarTrack,
    #[serde(default, skip_serializing_if = "ScalarTrack::is_empty")]
    pub rotate: ScalarTrack,
}

impl PuppetPinTrack {
    /// Clamps rest coordinates, depth, and normalizes all keyframe tracks in place.
    pub fn sanitize(&mut self) {
        self.src = [
            finite_clamp(self.src[0], 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX),
            finite_clamp(self.src[1], 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX),
        ];
        self.depth = self.depth.clamp(-MAX_PUPPET_DEPTH, MAX_PUPPET_DEPTH);
        self.dx.normalize(0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
        self.dy.normalize(0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
        self.rotate.normalize(0.0, -MAX_PUPPET_ROTATION_DEG, MAX_PUPPET_ROTATION_DEG);
    }

    /// True when any offset or rotation track holds at least one keyframe.
    pub fn has_any_keys(&self) -> bool {
        !self.dx.is_empty() || !self.dy.is_empty() || !self.rotate.is_empty()
    }

    /// Evaluates this pin's world-space source, target, optional rotation, and depth at fractional `frame`.
    pub fn eval_at_f64(&self, frame: f64) -> EvaluatedPuppetPin {
        let sx = f64::from(finite_clamp(self.src[0], 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX));
        let sy = f64::from(finite_clamp(self.src[1], 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX));
        let dx = f64::from(self.dx.eval_at_f64(frame, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX));
        let dy = f64::from(self.dy.eval_at_f64(frame, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX));
        let rotate = self.fixed_rotate.then(|| f64::from(self.rotate.eval_at_f64(frame, 0.0, -MAX_PUPPET_ROTATION_DEG, MAX_PUPPET_ROTATION_DEG)));
        EvaluatedPuppetPin {
            id: self.id,
            src: [sx, sy],
            dst: [sx + dx, sy + dy],
            rotate,
            depth: self.depth.clamp(-MAX_PUPPET_DEPTH, MAX_PUPPET_DEPTH),
        }
    }

    /// Evaluates this pin at integer `frame`.
    pub fn eval_at(&self, frame: usize) -> EvaluatedPuppetPin {
        self.eval_at_f64(frame as f64)
    }
}

/// Evaluated puppet pin state on a single frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EvaluatedPuppetPin {
    pub id: PuppetPinId,
    pub src: [f64; 2],
    pub dst: [f64; 2],
    pub rotate: Option<f64>,
    pub depth: i32,
}

/// Non-destructive keyframed Puppet Warp rig attached to a [`crate::Layer`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct LayerPuppet {
    #[serde(default = "default_true")]
    pub enabled: bool,
    pub mode: AnimPuppetMode,
    pub density: AnimPuppetDensity,
    #[serde(default = "default_expansion")]
    pub expansion: f32,
    #[serde(default = "default_next_pin_id")]
    pub next_pin_id: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pins: Vec<PuppetPinTrack>,
}

impl Default for LayerPuppet {
    fn default() -> Self {
        Self {
            enabled: true,
            mode: AnimPuppetMode::Normal,
            density: AnimPuppetDensity::Normal,
            expansion: DEFAULT_PUPPET_EXPANSION_PX,
            next_pin_id: 1,
            pins: Vec::new(),
        }
    }
}

fn alloc_free_pin_id(used: &mut HashSet<u32>, candidate: &mut u32) -> u32 {
    let mut id = (*candidate).max(1);
    while used.contains(&id) {
        if id == u32::MAX {
            id = 1;
        } else {
            id += 1;
        }
    }
    used.insert(id);
    *candidate = id.saturating_add(1).max(1);
    id
}

fn is_neutral_rotation(deg: f64) -> bool {
    if !deg.is_finite() {
        return true;
    }
    let rem = deg.rem_euclid(360.0);
    rem.min(360.0 - rem) < 1e-4
}

impl LayerPuppet {
    /// Clamps expansion, truncates pins to [`MAX_PUPPET_PINS`], sanitizes every pin, repairs zero
    /// or duplicate pin IDs, and advances `next_pin_id` past `max(id) + 1`.
    pub fn sanitize(&mut self) {
        self.expansion = finite_clamp(self.expansion, DEFAULT_PUPPET_EXPANSION_PX, -MAX_PUPPET_EXPANSION_PX, MAX_PUPPET_EXPANSION_PX);
        self.pins.truncate(MAX_PUPPET_PINS);
        for pin in &mut self.pins {
            pin.sanitize();
        }
        let mut used: HashSet<u32> = HashSet::with_capacity(self.pins.len());
        let mut needs_repair: Vec<usize> = Vec::new();
        for (idx, pin) in self.pins.iter().enumerate() {
            if pin.id.0 != 0 && used.insert(pin.id.0) {
                continue;
            }
            needs_repair.push(idx);
        }
        let mut candidate = used.iter().copied().max().unwrap_or(0).saturating_add(1).max(1);
        for idx in needs_repair {
            let new_id = alloc_free_pin_id(&mut used, &mut candidate);
            if let Some(pin) = self.pins.get_mut(idx) {
                pin.id = PuppetPinId(new_id);
            }
        }
        let max_id = self.pins.iter().map(|p| p.id.0).max().unwrap_or(0);
        self.next_pin_id = self.next_pin_id.max(max_id.saturating_add(1)).max(1);
    }

    /// True when the rig has no pins.
    pub fn is_empty(&self) -> bool {
        self.pins.is_empty()
    }

    /// True when the rig is enabled and carries at least one pin.
    pub fn is_active(&self) -> bool {
        self.enabled && !self.pins.is_empty()
    }

    /// True when any pin carries at least one keyframe.
    pub fn has_any_keys(&self) -> bool {
        self.pins.iter().any(PuppetPinTrack::has_any_keys)
    }

    /// Sorted, deduplicated union of keyframe indices across every pin channel.
    pub fn all_key_frames(&self) -> Vec<u32> {
        let mut frames: Vec<u32> = self
            .pins
            .iter()
            .flat_map(|p| p.dx.keys.iter().chain(&p.dy.keys).chain(&p.rotate.keys).map(|k| k.frame))
            .collect();
        frames.sort_unstable();
        frames.dedup();
        frames
    }

    /// Evaluates every pin at fractional `frame`.
    pub fn eval_at_f64(&self, frame: f64) -> Vec<EvaluatedPuppetPin> {
        self.pins.iter().map(|p| p.eval_at_f64(frame)).collect()
    }

    /// Evaluates every pin at integer `frame`.
    pub fn eval_at(&self, frame: usize) -> Vec<EvaluatedPuppetPin> {
        self.eval_at_f64(frame as f64)
    }

    /// True when inactive or every evaluated pin sits at its rest position with neutral rotation.
    pub fn is_identity_at(&self, frame: usize) -> bool {
        if !self.is_active() {
            return true;
        }
        self.eval_at(frame)
            .iter()
            .all(|p| (p.dst[0] - p.src[0]).abs() < 1e-4 && (p.dst[1] - p.src[1]).abs() < 1e-4 && p.rotate.is_none_or(is_neutral_rotation))
    }

    /// Returns `(max_hypot_disp, any_rotation_or_multi_pin_move)` for conservative bounds estimation.
    pub fn max_pin_displacement_at(&self, frame: usize) -> (f64, bool) {
        if !self.is_active() {
            return (0.0, false);
        }
        let pins = self.eval_at(frame);
        let mut max_disp = 0.0f64;
        let mut any_rotation = false;
        for p in &pins {
            let d = (p.dst[0] - p.src[0]).hypot(p.dst[1] - p.src[1]);
            if d.is_finite() {
                max_disp = max_disp.max(d);
            }
            if p.rotate.is_some_and(|r| !is_neutral_rotation(r)) {
                any_rotation = true;
            }
        }
        let multi_pin_move = pins.len() > 1 && max_disp >= 1e-4;
        (max_disp, any_rotation || multi_pin_move)
    }

    /// Hashes the mesh & solver rest configuration (`density`, canonical `expansion`, and each pin's
    /// canonical `src` and `fixed_rotate`). Intentionally excludes `mode`, `depth`, and animated
    /// `dx`/`dy`/`rotate` so changing those reuses the cached Cholesky factorization.
    pub fn hash_rest_config_into(&self, h: &mut impl Hasher) {
        self.density.hash(h);
        let exp = finite_clamp(self.expansion, DEFAULT_PUPPET_EXPANSION_PX, -MAX_PUPPET_EXPANSION_PX, MAX_PUPPET_EXPANSION_PX);
        canon_f32_bits(exp).hash(h);
        self.pins.len().hash(h);
        for pin in &self.pins {
            let sx = finite_clamp(pin.src[0], 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
            let sy = finite_clamp(pin.src[1], 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
            canon_f32_bits(sx).hash(h);
            canon_f32_bits(sy).hash(h);
            pin.fixed_rotate.hash(h);
        }
    }

    /// Hashes the evaluated puppet state at `frame` so held segments produce identical hashes.
    pub fn hash_at(&self, frame: usize, h: &mut impl Hasher) {
        self.enabled.hash(h);
        self.mode.hash(h);
        self.density.hash(h);
        let exp = finite_clamp(self.expansion, DEFAULT_PUPPET_EXPANSION_PX, -MAX_PUPPET_EXPANSION_PX, MAX_PUPPET_EXPANSION_PX);
        canon_f32_bits(exp).hash(h);
        if !self.enabled {
            return;
        }
        let pins = self.eval_at(frame);
        pins.len().hash(h);
        for p in &pins {
            canon_f64_bits(p.src[0]).hash(h);
            canon_f64_bits(p.src[1]).hash(h);
            canon_f64_bits(p.dst[0]).hash(h);
            canon_f64_bits(p.dst[1]).hash(h);
            match p.rotate {
                Some(r) => {
                    true.hash(h);
                    canon_f64_bits(r).hash(h);
                }
                None => false.hash(h),
            }
            p.depth.hash(h);
        }
    }

    /// Appends a new pin at `src`, returning its unique [`PuppetPinId`] or `None` when at [`MAX_PUPPET_PINS`].
    pub fn add_pin(&mut self, src: [f32; 2], name: Option<String>) -> Option<PuppetPinId> {
        if self.pins.len() >= MAX_PUPPET_PINS {
            return None;
        }
        let mut used: HashSet<u32> = self.pins.iter().map(|p| p.id.0).collect();
        let mut candidate = self.next_pin_id.max(1);
        let id = alloc_free_pin_id(&mut used, &mut candidate);
        self.next_pin_id = candidate;
        let pin_id = PuppetPinId(id);
        let pin_name = name.unwrap_or_else(|| format!("Pin {id}"));
        let clean_src = [
            finite_clamp(src[0], 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX),
            finite_clamp(src[1], 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX),
        ];
        self.pins.push(PuppetPinTrack {
            id: pin_id,
            name: pin_name,
            src: clean_src,
            depth: 0,
            fixed_rotate: false,
            dx: ScalarTrack::default(),
            dy: ScalarTrack::default(),
            rotate: ScalarTrack::default(),
        });
        Some(pin_id)
    }

    pub fn pin(&self, id: PuppetPinId) -> Option<&PuppetPinTrack> {
        self.pins.iter().find(|p| p.id == id)
    }

    pub fn pin_mut(&mut self, id: PuppetPinId) -> Option<&mut PuppetPinTrack> {
        self.pins.iter_mut().find(|p| p.id == id)
    }

    /// Removes the pin with `id`, returning `true` when one was removed.
    pub fn remove_pin(&mut self, id: PuppetPinId) -> bool {
        let before = self.pins.len();
        self.pins.retain(|p| p.id != id);
        self.pins.len() != before
    }
}

#[cfg(test)]
mod tests {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::Hasher;

    use crate::camera::CameraInterp;
    use crate::motion::ScalarKey;

    use super::*;

    fn hash_puppet_at(p: &LayerPuppet, frame: usize) -> u64 {
        let mut h = DefaultHasher::new();
        p.hash_at(frame, &mut h);
        h.finish()
    }

    #[test]
    fn puppet_sanitize_clamps_hostile_values_dedups_ids_and_caps_pins() {
        let mut rig = LayerPuppet {
            enabled: true,
            mode: AnimPuppetMode::Distort,
            density: AnimPuppetDensity::More,
            expansion: f32::NAN,
            next_pin_id: 0,
            pins: Vec::new(),
        };

        // Push > MAX_PUPPET_PINS pins with zero, colliding, and out-of-range values.
        for i in 0..(MAX_PUPPET_PINS + 10) {
            let mut dx = ScalarTrack::default();
            dx.keys.push(ScalarKey { frame: 5, value: 999_999.0, interp: CameraInterp::Linear, breakdown: false });
            dx.keys.push(ScalarKey { frame: 5, value: f32::INFINITY, interp: CameraInterp::Linear, breakdown: false });
            let mut dy = ScalarTrack::default();
            dy.keys.push(ScalarKey { frame: 0, value: -500_000.0, interp: CameraInterp::Linear, breakdown: false });
            let mut rot = ScalarTrack::default();
            rot.keys.push(ScalarKey { frame: 2, value: 90_000.0, interp: CameraInterp::Linear, breakdown: false });

            let id = match i {
                0 => PuppetPinId(0),
                1 | 2 => PuppetPinId(7),
                _ => PuppetPinId((i % 5) as u32),
            };
            let src = match i {
                0 => [f32::NAN, f32::NEG_INFINITY],
                1 => [500_000.0, -500_000.0],
                _ => [i as f32 * 10.0, i as f32 * 5.0],
            };
            rig.pins.push(PuppetPinTrack {
                id,
                name: format!("P{i}"),
                src,
                depth: if i % 2 == 0 { 99_999 } else { -99_999 },
                fixed_rotate: i % 3 == 0,
                dx,
                dy,
                rotate: rot,
            });
        }

        rig.sanitize();

        assert_eq!(rig.expansion, DEFAULT_PUPPET_EXPANSION_PX, "NaN expansion resets to default");
        assert_eq!(rig.pins.len(), MAX_PUPPET_PINS, "pins truncated to MAX_PUPPET_PINS");

        let mut seen = HashSet::new();
        let mut max_id = 0u32;
        for pin in &rig.pins {
            assert_ne!(pin.id.0, 0, "zero pin ID repaired");
            assert!(seen.insert(pin.id.0), "pin IDs deduplicated: {:?}", pin.id);
            max_id = max_id.max(pin.id.0);
            assert!(pin.src[0].is_finite() && pin.src[0].abs() <= MAX_PUPPET_COORD_PX);
            assert!(pin.src[1].is_finite() && pin.src[1].abs() <= MAX_PUPPET_COORD_PX);
            assert!((-MAX_PUPPET_DEPTH..=MAX_PUPPET_DEPTH).contains(&pin.depth));
            assert_eq!(pin.dx.len(), 1, "same-frame keys deduplicated");
            assert_eq!(pin.dx.keys[0].value, 0.0, "non-finite key falls back to 0.0");
            assert_eq!(pin.dy.keys[0].value, -MAX_PUPPET_COORD_PX);
            assert_eq!(pin.rotate.keys[0].value, MAX_PUPPET_ROTATION_DEG);
        }
        assert_eq!(rig.pins[0].src, [0.0, 0.0]);
        assert_eq!(rig.pins[1].src, [MAX_PUPPET_COORD_PX, -MAX_PUPPET_COORD_PX]);
        assert!(rig.next_pin_id > max_id, "next_pin_id advances past max pin id");

        // Clamping finite out-of-range expansion and verifying idempotency.
        rig.expansion = 999.0;
        rig.sanitize();
        assert_eq!(rig.expansion, MAX_PUPPET_EXPANSION_PX);

        let snap = rig.clone();
        rig.sanitize();
        assert_eq!(rig, snap, "sanitize is idempotent");
    }

    #[test]
    fn puppet_eval_interpolates_pins_and_detects_identity_and_hash_holds() {
        let mut rig = LayerPuppet::default();
        let p0 = rig.add_pin([10.0, 20.0], Some("Anchor".into())).expect("pin 0");
        let p1 = rig.add_pin([60.0, 20.0], Some("Tip".into())).expect("pin 1");

        // Rest pose with no keys is identity.
        assert!(rig.is_active());
        assert!(!rig.has_any_keys());
        assert!(rig.is_identity_at(0));

        // Key Tip pin: F0=0 (Linear) -> F4=20 (Hold) -> F8=40 (EaseInOut) -> F12=80.
        let tip = rig.pin_mut(p1).expect("tip");
        tip.fixed_rotate = true;
        tip.dx.set_key(ScalarKey { frame: 0, value: 0.0, interp: CameraInterp::Linear, breakdown: false }, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
        tip.dx.set_key(ScalarKey { frame: 4, value: 20.0, interp: CameraInterp::Hold, breakdown: false }, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
        tip.dx.set_key(ScalarKey { frame: 8, value: 40.0, interp: CameraInterp::EaseInOut, breakdown: false }, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
        tip.dx.set_key(ScalarKey { frame: 12, value: 80.0, interp: CameraInterp::Linear, breakdown: false }, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
        tip.dy.set_key(ScalarKey { frame: 0, value: 0.0, interp: CameraInterp::Linear, breakdown: false }, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
        tip.dy.set_key(ScalarKey { frame: 4, value: -10.0, interp: CameraInterp::Hold, breakdown: false }, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
        tip.rotate.set_key(ScalarKey { frame: 0, value: 0.0, interp: CameraInterp::Hold, breakdown: false }, 0.0, -MAX_PUPPET_ROTATION_DEG, MAX_PUPPET_ROTATION_DEG);
        tip.rotate.set_key(ScalarKey { frame: 8, value: 45.0, interp: CameraInterp::Linear, breakdown: false }, 0.0, -MAX_PUPPET_ROTATION_DEG, MAX_PUPPET_ROTATION_DEG);

        assert!(rig.has_any_keys());
        assert_eq!(rig.all_key_frames(), vec![0, 4, 8, 12]);
        assert!(rig.is_identity_at(0), "F0 has zero dx/dy and 0 deg rotation");
        assert!(!rig.is_identity_at(2), "F2 is displaced");

        // Linear midpoint at F2.
        let e2 = rig.eval_at(2);
        assert_eq!(e2[0].id, p0);
        assert_eq!(e2[0].dst, [10.0, 20.0]);
        assert!((e2[1].dst[0] - 70.0).abs() < 1e-4);
        assert!((e2[1].dst[1] - 15.0).abs() < 1e-4);
        assert_eq!(e2[1].rotate, Some(0.0));

        // Hold segment across F4..=F7 produces equal evaluated pose and hash.
        let e4 = rig.eval_at(4);
        let e6 = rig.eval_at(6);
        assert_eq!(e4, e6);
        assert_eq!(hash_puppet_at(&rig, 4), hash_puppet_at(&rig, 5));
        assert_eq!(hash_puppet_at(&rig, 5), hash_puppet_at(&rig, 7));
        assert_ne!(hash_puppet_at(&rig, 2), hash_puppet_at(&rig, 4));
        assert_ne!(hash_puppet_at(&rig, 7), hash_puppet_at(&rig, 8));

        // EaseInOut midpoint at F10 equals exact halfway (60.0) while F9 lags linear.
        let e9 = rig.eval_at(9);
        let e10 = rig.eval_at(10);
        assert!((e10[1].dst[0] - 120.0).abs() < 1e-3, "EaseInOut midpoint matches 60 + 60");
        assert!(e9[1].dst[0] < 60.0 + 50.0, "EaseInOut starts slower than linear at t=0.25");

        // Pure rotation on a zero-displacement pin is not identity (unless multiple of 360).
        let mut rot_only = LayerPuppet::default();
        let rp = rot_only.add_pin([30.0, 30.0], None).expect("rot pin");
        let rpin = rot_only.pin_mut(rp).expect("rpin");
        rpin.fixed_rotate = true;
        rpin.rotate.set_key(ScalarKey { frame: 0, value: 360.0, interp: CameraInterp::Hold, breakdown: false }, 0.0, -MAX_PUPPET_ROTATION_DEG, MAX_PUPPET_ROTATION_DEG);
        rpin.rotate.set_key(ScalarKey { frame: 4, value: 30.0, interp: CameraInterp::Hold, breakdown: false }, 0.0, -MAX_PUPPET_ROTATION_DEG, MAX_PUPPET_ROTATION_DEG);
        assert!(rot_only.is_identity_at(0), "360 deg is neutral rotation");
        assert!(!rot_only.is_identity_at(4), "30 deg rotation is non-identity");

        // Rest-config hash ignores mode, depth, and animated key edits.
        let rest_hash = |p: &LayerPuppet| {
            let mut h = DefaultHasher::new();
            p.hash_rest_config_into(&mut h);
            h.finish()
        };
        let r_before = rest_hash(&rig);
        rig.mode = AnimPuppetMode::Rigid;
        rig.pin_mut(p1).expect("tip").depth = 3;
        assert_eq!(r_before, rest_hash(&rig), "rest hash ignores mode and depth");
        rig.density = AnimPuppetDensity::More;
        assert_ne!(r_before, rest_hash(&rig), "rest hash tracks density");
    }
}
