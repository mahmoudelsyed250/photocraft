//! Non-destructive keyframed Puppet Warp data model for per-layer animation rigs.
//!
//! Pure data and deterministic evaluation; solver caching and rendering live in `photocraft-compose`,
//! and `.pcraft` persistence lives in `photocraft-format`.

use std::collections::HashSet;
use std::hash::{Hash, Hasher};

use serde::{Deserialize, Serialize};

use crate::motion::{ScalarTrack, ScalarTrackClip};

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
/// Maximum per-pin influence radius in document pixels (`0.0` = automatic).
pub const MAX_PUPPET_INFLUENCE_RADIUS_PX: f32 = 2000.0;
/// Default joint softness falloff (`0.0` = crisp, `1.0` = smoothstep).
pub const DEFAULT_PUPPET_JOINT_SOFTNESS: f32 = 0.5;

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

fn is_zero_f32(v: &f32) -> bool {
    *v == 0.0
}

fn default_joint_softness() -> f32 {
    DEFAULT_PUPPET_JOINT_SOFTNESS
}

fn is_default_joint_softness(v: &f32) -> bool {
    (*v - DEFAULT_PUPPET_JOINT_SOFTNESS).abs() < 1e-6
}

fn rotate2d(v: [f64; 2], rad: f64) -> [f64; 2] {
    let (s, c) = rad.sin_cos();
    [v[0] * c - v[1] * s, v[0] * s + v[1] * c]
}

fn wrap_deg_180(deg: f64) -> f64 {
    if !deg.is_finite() {
        return 0.0;
    }
    let mut d = (deg + 180.0).rem_euclid(360.0) - 180.0;
    if d <= -180.0 {
        d += 360.0;
    }
    d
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

fn deserialize_stiffness<'de, D: serde::Deserializer<'de>>(de: D) -> Result<f32, D::Error> {
    struct StiffnessVisitor;

    impl<'de> serde::de::Visitor<'de> for StiffnessVisitor {
        type Value = f32;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a stiffness float in 0..=1 or a legacy boolean")
        }

        fn visit_bool<E: serde::de::Error>(self, v: bool) -> Result<f32, E> {
            Ok(if v { 1.0 } else { 0.0 })
        }

        fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<f32, E> {
            Ok(if v.is_finite() { (v as f32).clamp(0.0, 1.0) } else { 0.0 })
        }

        fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<f32, E> {
            Ok((v as f32).clamp(0.0, 1.0))
        }

        fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<f32, E> {
            Ok((v as f32).clamp(0.0, 1.0))
        }
    }

    de.deserialize_any(StiffnessVisitor)
}

/// One animated puppet pin: rest position (`src`), draw depth, rotation lock, hierarchy/IK rig
/// settings, and keyable offsets.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_id: Option<PuppetPinId>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub rigid_bone: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub ik_enabled: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub ik_flip_bend: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub keep_world_angle: bool,
    #[serde(default, alias = "stiff", deserialize_with = "deserialize_stiffness", skip_serializing_if = "is_zero_f32")]
    pub stiffness: f32,
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub influence_radius: f32,
    #[serde(default = "default_joint_softness", skip_serializing_if = "is_default_joint_softness")]
    pub joint_softness: f32,
    #[serde(default, skip_serializing_if = "ScalarTrack::is_empty")]
    pub dx: ScalarTrack,
    #[serde(default, skip_serializing_if = "ScalarTrack::is_empty")]
    pub dy: ScalarTrack,
    #[serde(default, skip_serializing_if = "ScalarTrack::is_empty")]
    pub rotate: ScalarTrack,
}

impl Default for PuppetPinTrack {
    fn default() -> Self {
        Self {
            id: PuppetPinId::default(),
            name: String::new(),
            src: [0.0, 0.0],
            depth: 0,
            fixed_rotate: false,
            parent_id: None,
            rigid_bone: false,
            ik_enabled: false,
            ik_flip_bend: false,
            keep_world_angle: false,
            stiffness: 0.0,
            influence_radius: 0.0,
            joint_softness: DEFAULT_PUPPET_JOINT_SOFTNESS,
            dx: ScalarTrack::default(),
            dy: ScalarTrack::default(),
            rotate: ScalarTrack::default(),
        }
    }
}

impl PuppetPinTrack {
    /// Clamps rest coordinates, depth, rig parameters, and normalizes all keyframe tracks in place.
    pub fn sanitize(&mut self) {
        self.src = [
            finite_clamp(self.src[0], 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX),
            finite_clamp(self.src[1], 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX),
        ];
        self.depth = self.depth.clamp(-MAX_PUPPET_DEPTH, MAX_PUPPET_DEPTH);
        self.stiffness = finite_clamp(self.stiffness, 0.0, 0.0, 1.0);
        self.influence_radius = finite_clamp(self.influence_radius, 0.0, 0.0, MAX_PUPPET_INFLUENCE_RADIUS_PX);
        self.joint_softness = finite_clamp(self.joint_softness, DEFAULT_PUPPET_JOINT_SOFTNESS, 0.0, 1.0);
        self.dx.normalize(0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
        self.dy.normalize(0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
        self.rotate.normalize(0.0, -MAX_PUPPET_ROTATION_DEG, MAX_PUPPET_ROTATION_DEG);
    }

    /// True when any offset or rotation track holds at least one keyframe.
    pub fn has_any_keys(&self) -> bool {
        !self.dx.is_empty() || !self.dy.is_empty() || !self.rotate.is_empty()
    }

    /// Evaluates this pin's standalone (unparented) source, target, optional rotation, and depth at fractional `frame`.
    pub fn eval_at_f64(&self, frame: f64) -> EvaluatedPuppetPin {
        let sx = f64::from(finite_clamp(self.src[0], 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX));
        let sy = f64::from(finite_clamp(self.src[1], 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX));
        let dx = f64::from(self.dx.eval_at_f64(frame, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX));
        let dy = f64::from(self.dy.eval_at_f64(frame, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX));
        let rot = f64::from(self.rotate.eval_at_f64(frame, 0.0, -MAX_PUPPET_ROTATION_DEG, MAX_PUPPET_ROTATION_DEG));
        let world_rotate_deg = if self.fixed_rotate || self.keep_world_angle { rot } else { 0.0 };
        let rotate = (self.fixed_rotate || self.keep_world_angle).then_some(world_rotate_deg);
        let stiffness = f64::from(finite_clamp(self.stiffness, 0.0, 0.0, 1.0));
        let influence_radius = f64::from(finite_clamp(self.influence_radius, 0.0, 0.0, MAX_PUPPET_INFLUENCE_RADIUS_PX));
        let joint_softness = f64::from(finite_clamp(self.joint_softness, DEFAULT_PUPPET_JOINT_SOFTNESS, 0.0, 1.0));
        EvaluatedPuppetPin {
            id: self.id,
            src: [sx, sy],
            dst: [sx + dx, sy + dy],
            rotate,
            depth: self.depth.clamp(-MAX_PUPPET_DEPTH, MAX_PUPPET_DEPTH),
            parent_id: self.parent_id,
            rigid_bone: self.rigid_bone,
            stiffness,
            influence_radius,
            joint_softness,
            world_rotate_deg,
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
    pub parent_id: Option<PuppetPinId>,
    pub rigid_bone: bool,
    pub stiffness: f64,
    pub influence_radius: f64,
    pub joint_softness: f64,
    pub world_rotate_deg: f64,
}

/// Extracted relative-frame keyframe slice for one [`PuppetPinTrack`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct PuppetPinClip {
    pub pin_id: PuppetPinId,
    pub dx: ScalarTrackClip,
    pub dy: ScalarTrackClip,
    pub rotate: ScalarTrackClip,
}

/// Extracted relative-frame keyframe slice for a [`LayerPuppet`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct LayerPuppetClip {
    pub pins: Vec<PuppetPinClip>,
}

impl LayerPuppetClip {
    pub fn is_empty(&self) -> bool {
        self.pins
            .iter()
            .all(|p| p.dx.keys.is_empty() && p.dy.keys.is_empty() && p.rotate.keys.is_empty())
    }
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

        // Clear self-references and missing parent references.
        let valid_ids: HashSet<PuppetPinId> = self.pins.iter().map(|p| p.id).collect();
        for pin in &mut self.pins {
            if let Some(pid) = pin.parent_id
                && (pid == pin.id || !valid_ids.contains(&pid))
            {
                pin.parent_id = None;
            }
        }
        // Deterministically break any parent cycles via ancestor walk.
        let n = self.pins.len();
        for idx in 0..n {
            let Some(start_id) = self.pins.get(idx).map(|p| p.id) else {
                continue;
            };
            let mut cur = self.pins.get(idx).and_then(|p| p.parent_id);
            let mut seen = HashSet::new();
            seen.insert(start_id);
            let mut cyclic = false;
            for _ in 0..=n {
                let Some(pid) = cur else {
                    break;
                };
                if !seen.insert(pid) {
                    cyclic = true;
                    break;
                }
                cur = self.pin(pid).and_then(|p| p.parent_id);
            }
            if cyclic && let Some(pin) = self.pins.get_mut(idx) {
                pin.parent_id = None;
            }
        }
        // Validate 2-Bone IK chains: require distinct 3-pin chain and unique mid pin claim.
        let mut claimed_mids: HashSet<PuppetPinId> = HashSet::new();
        for idx in 0..n {
            if !self.pins.get(idx).is_some_and(|p| p.ik_enabled) {
                continue;
            }
            let tip_id = self.pins[idx].id;
            match self.ik_chain(tip_id) {
                Some((_, mid, _)) if claimed_mids.insert(mid) => {}
                _ => {
                    if let Some(pin) = self.pins.get_mut(idx) {
                        pin.ik_enabled = false;
                    }
                }
            }
        }
    }

    /// True when `candidate` is a strict descendant of `ancestor` in the pin hierarchy.
    pub fn is_descendant(&self, candidate: PuppetPinId, ancestor: PuppetPinId) -> bool {
        if candidate == ancestor {
            return false;
        }
        let mut cur = self.pin(candidate).and_then(|p| p.parent_id);
        let max_steps = self.pins.len();
        for _ in 0..max_steps {
            let Some(pid) = cur else {
                return false;
            };
            if pid == ancestor {
                return true;
            }
            cur = self.pin(pid).and_then(|p| p.parent_id);
        }
        false
    }

    /// Returns `Some((root, mid, tip_id))` when `tip_id` has a valid 3-pin chain
    /// `root -> mid -> tip_id` of three distinct pins in this rig.
    pub fn ik_chain(&self, tip_id: PuppetPinId) -> Option<(PuppetPinId, PuppetPinId, PuppetPinId)> {
        let tip = self.pin(tip_id)?;
        let mid_id = tip.parent_id?;
        if mid_id == tip_id {
            return None;
        }
        let mid = self.pin(mid_id)?;
        let root_id = mid.parent_id?;
        if root_id == mid_id || root_id == tip_id || self.pin(root_id).is_none() {
            return None;
        }
        Some((root_id, mid_id, tip_id))
    }

    /// Returns the evaluated world rotation (degrees) of `pin_id`'s parent at `frame`, or `0.0`.
    pub fn effective_parent_world_rot_deg(&self, pin_id: PuppetPinId, frame: f64) -> f64 {
        let Some(parent_id) = self.pin(pin_id).and_then(|p| p.parent_id) else {
            return 0.0;
        };
        let eval = self.eval_at_f64(frame);
        eval.iter()
            .find(|p| p.id == parent_id)
            .map_or(0.0, |p| p.world_rotate_deg)
    }

    /// Computes exact local `(dx, dy, rotate)` keys for `(root, mid, tip)` at `frame` that
    /// reproduce the solved 2-Bone IK pose once `tip_id.ik_enabled` is turned off.
    pub fn bake_ik_to_fk_pose_at(&self, tip_id: PuppetPinId, frame: f64) -> Vec<(PuppetPinId, f32, f32, Option<f32>)> {
        let Some((root_id, mid_id, _)) = self.ik_chain(tip_id) else {
            return Vec::new();
        };
        let eval = self.eval_at_f64(frame);
        let find_ev = |id: PuppetPinId| eval.iter().find(|p| p.id == id).copied();
        let (Some(ev_root), Some(ev_mid), Some(ev_tip)) = (find_ev(root_id), find_ev(mid_id), find_ev(tip_id)) else {
            return Vec::new();
        };
        let (Some(root_pin), Some(mid_pin), Some(tip_pin)) = (self.pin(root_id), self.pin(mid_id), self.pin(tip_id)) else {
            return Vec::new();
        };

        let root_dx = root_pin.dx.eval_at_f64(frame, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
        let root_dy = root_pin.dy.eval_at_f64(frame, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
        let upper_deg = ev_root.world_rotate_deg;
        let lower_deg = ev_mid.world_rotate_deg;

        let (root_rot_key, fk_root_world_rot) = if let Some(gp_id) = root_pin.parent_id {
            let gp_rot = find_ev(gp_id).map_or(0.0, |p| p.world_rotate_deg);
            let local_rot = if root_pin.keep_world_angle {
                upper_deg
            } else {
                wrap_deg_180(upper_deg - gp_rot)
            };
            (Some(finite_clamp(local_rot as f32, 0.0, -MAX_PUPPET_ROTATION_DEG, MAX_PUPPET_ROTATION_DEG)), upper_deg)
        } else if root_pin.fixed_rotate {
            (Some(finite_clamp(upper_deg as f32, 0.0, -MAX_PUPPET_ROTATION_DEG, MAX_PUPPET_ROTATION_DEG)), upper_deg)
        } else {
            (None, 0.0)
        };

        let rest_upper = [ev_mid.src[0] - ev_root.src[0], ev_mid.src[1] - ev_root.src[1]];
        let fk_mid_base = rotate2d(rest_upper, fk_root_world_rot.to_radians());
        let mid_world_err = [
            ev_mid.dst[0] - ev_root.dst[0] - fk_mid_base[0],
            ev_mid.dst[1] - ev_root.dst[1] - fk_mid_base[1],
        ];
        let mid_local = rotate2d(mid_world_err, -fk_root_world_rot.to_radians());
        let mid_rot = if mid_pin.keep_world_angle {
            lower_deg
        } else {
            wrap_deg_180(lower_deg - fk_root_world_rot)
        };

        let rest_lower = [ev_tip.src[0] - ev_mid.src[0], ev_tip.src[1] - ev_mid.src[1]];
        let fk_tip_base = rotate2d(rest_lower, lower_deg.to_radians());
        let tip_world_err = [
            ev_tip.dst[0] - ev_mid.dst[0] - fk_tip_base[0],
            ev_tip.dst[1] - ev_mid.dst[1] - fk_tip_base[1],
        ];
        let tip_local = rotate2d(tip_world_err, -lower_deg.to_radians());
        let tip_rot = tip_pin.rotate.eval_at_f64(frame, 0.0, -MAX_PUPPET_ROTATION_DEG, MAX_PUPPET_ROTATION_DEG);

        vec![
            (root_id, root_dx, root_dy, root_rot_key),
            (
                mid_id,
                finite_clamp(mid_local[0] as f32, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX),
                finite_clamp(mid_local[1] as f32, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX),
                Some(finite_clamp(mid_rot as f32, 0.0, -MAX_PUPPET_ROTATION_DEG, MAX_PUPPET_ROTATION_DEG)),
            ),
            (
                tip_id,
                finite_clamp(tip_local[0] as f32, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX),
                finite_clamp(tip_local[1] as f32, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX),
                Some(tip_rot),
            ),
        ]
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

    fn topological_pin_order(&self, parent_idx: &[Option<usize>]) -> Vec<usize> {
        let n = self.pins.len();
        let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut indeg = vec![0usize; n];
        for (i, &p) in parent_idx.iter().enumerate() {
            if let Some(pi) = p {
                children[pi].push(i);
                indeg[i] += 1;
            }
        }
        let mut order = Vec::with_capacity(n);
        let mut visited = vec![false; n];
        let mut queue: Vec<usize> = (0..n).filter(|&i| indeg[i] == 0).collect();
        let mut qhead = 0usize;
        while let Some(&u) = queue.get(qhead) {
            qhead += 1;
            if visited[u] {
                continue;
            }
            visited[u] = true;
            order.push(u);
            for &v in &children[u] {
                indeg[v] = indeg[v].saturating_sub(1);
                if indeg[v] == 0 && !visited[v] {
                    queue.push(v);
                }
            }
        }
        for (i, &vis) in visited.iter().enumerate() {
            if !vis {
                order.push(i);
            }
        }
        order
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_two_bone_ik(
        &self,
        root_idx: usize,
        mid_idx: usize,
        tip_idx: usize,
        src: &[[f64; 2]],
        raw_dx: &[f64],
        raw_dy: &[f64],
        raw_rot: &[f64],
        world_pos: &mut [[f64; 2]],
        world_rot: &mut [f64],
    ) {
        let tip_pin = &self.pins[tip_idx];
        let root_pos = world_pos[root_idx];
        let s_root = src[root_idx];
        let s_mid = src[mid_idx];
        let s_tip = src[tip_idx];

        let r1 = [s_mid[0] - s_root[0], s_mid[1] - s_root[1]];
        let r2 = [s_tip[0] - s_mid[0], s_tip[1] - s_mid[1]];
        let l1 = r1[0].hypot(r1[1]);
        let l2 = r2[0].hypot(r2[1]);
        let raw_target = [s_tip[0] + raw_dx[tip_idx], s_tip[1] + raw_dy[tip_idx]];

        let at_rest = !tip_pin.ik_flip_bend
            && (raw_target[0] - s_tip[0]).abs() < 1e-6
            && (raw_target[1] - s_tip[1]).abs() < 1e-6
            && (root_pos[0] - s_root[0]).abs() < 1e-6
            && (root_pos[1] - s_root[1]).abs() < 1e-6;
        if at_rest {
            world_pos[mid_idx] = s_mid;
            world_pos[tip_idx] = s_tip;
            world_rot[root_idx] = 0.0;
            world_rot[mid_idx] = 0.0;
            world_rot[tip_idx] = raw_rot[tip_idx];
            return;
        }

        let to_t = [raw_target[0] - root_pos[0], raw_target[1] - root_pos[1]];
        let d = to_t[0].hypot(to_t[1]);
        let min_d = (l1 - l2).abs().max(1e-3);
        let max_d = (l1 + l2) * 0.999;

        if l1 <= 1e-4 || l2 <= 1e-4 {
            world_pos[tip_idx] = raw_target;
            world_rot[tip_idx] = if tip_pin.keep_world_angle { raw_rot[tip_idx] } else { world_rot[mid_idx] + raw_rot[tip_idx] };
            return;
        }

        let (dir_x, dir_y, d_eff) = if d > 1e-6 {
            (to_t[0] / d, to_t[1] / d, d.clamp(min_d, max_d))
        } else {
            let r_span = [s_tip[0] - s_root[0], s_tip[1] - s_root[1]];
            let r_len = r_span[0].hypot(r_span[1]);
            if r_len > 1e-6 { (r_span[0] / r_len, r_span[1] / r_len, min_d) } else { (1.0, 0.0, min_d) }
        };

        let cos_a = ((l1 * l1 + d_eff * d_eff - l2 * l2) / (2.0 * l1 * d_eff)).clamp(-1.0, 1.0);
        let alpha = cos_a.acos();
        let rest_rt = [s_tip[0] - s_root[0], s_tip[1] - s_root[1]];
        let cross_rest = rest_rt[0] * r1[1] - rest_rt[1] * r1[0];
        let natural_sign = if cross_rest < -1e-4 { -1.0 } else { 1.0 };
        let bend_sign = if tip_pin.ik_flip_bend { -natural_sign } else { natural_sign };

        let base = dir_y.atan2(dir_x);
        let theta1 = base + bend_sign * alpha;
        let mid_pos = [root_pos[0] + l1 * theta1.cos(), root_pos[1] + l1 * theta1.sin()];
        let tip_pos = [root_pos[0] + dir_x * d_eff, root_pos[1] + dir_y * d_eff];

        let rest_a1 = r1[1].atan2(r1[0]);
        let cur_a1 = (mid_pos[1] - root_pos[1]).atan2(mid_pos[0] - root_pos[0]);
        let upper_deg = wrap_deg_180((cur_a1 - rest_a1).to_degrees());

        let rest_a2 = r2[1].atan2(r2[0]);
        let cur_a2 = (tip_pos[1] - mid_pos[1]).atan2(tip_pos[0] - mid_pos[0]);
        let lower_deg = wrap_deg_180((cur_a2 - rest_a2).to_degrees());

        world_pos[mid_idx] = mid_pos;
        world_pos[tip_idx] = tip_pos;
        world_rot[root_idx] = upper_deg;
        world_rot[mid_idx] = lower_deg;
        world_rot[tip_idx] = if tip_pin.keep_world_angle {
            raw_rot[tip_idx]
        } else {
            lower_deg + raw_rot[tip_idx]
        };
    }

    /// Evaluates every pin at fractional `frame` using topological FK and analytical 2-Bone IK,
    /// preserving `self.pins` ordering in the returned slice.
    pub fn eval_at_f64(&self, frame: f64) -> Vec<EvaluatedPuppetPin> {
        let n = self.pins.len();
        if n == 0 {
            return Vec::new();
        }
        let mut src = Vec::with_capacity(n);
        let mut raw_dx = Vec::with_capacity(n);
        let mut raw_dy = Vec::with_capacity(n);
        let mut raw_rot = Vec::with_capacity(n);
        let mut parent_idx = Vec::with_capacity(n);

        for pin in &self.pins {
            src.push([
                f64::from(finite_clamp(pin.src[0], 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX)),
                f64::from(finite_clamp(pin.src[1], 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX)),
            ]);
            raw_dx.push(f64::from(pin.dx.eval_at_f64(frame, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX)));
            raw_dy.push(f64::from(pin.dy.eval_at_f64(frame, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX)));
            raw_rot.push(f64::from(pin.rotate.eval_at_f64(frame, 0.0, -MAX_PUPPET_ROTATION_DEG, MAX_PUPPET_ROTATION_DEG)));
            let p_idx = pin
                .parent_id
                .filter(|&pid| pid != pin.id)
                .and_then(|pid| self.pins.iter().position(|p| p.id == pid));
            parent_idx.push(p_idx);
        }

        // Map mid_idx -> (root_idx, tip_idx) for every valid active 2-Bone IK tip.
        let mut mid_to_ik: Vec<Option<(usize, usize)>> = vec![None; n];
        let mut tip_is_ik = vec![false; n];
        for (ti, pin) in self.pins.iter().enumerate() {
            if !pin.ik_enabled {
                continue;
            }
            let Some(mi) = parent_idx[ti] else {
                continue;
            };
            let Some(ri) = parent_idx[mi] else {
                continue;
            };
            if ri != mi && mi != ti && ri != ti && mid_to_ik[mi].is_none() {
                mid_to_ik[mi] = Some((ri, ti));
                tip_is_ik[ti] = true;
            }
        }

        let topo = self.topological_pin_order(&parent_idx);
        let mut world_pos = src.clone();
        let mut world_rot = vec![0.0f64; n];

        for &i in &topo {
            if tip_is_ik[i] {
                // Already solved alongside its mid pin so children of mid and tip see solved poses.
                continue;
            }
            if let Some((ri, ti)) = mid_to_ik[i] {
                self.solve_two_bone_ik(ri, i, ti, &src, &raw_dx, &raw_dy, &raw_rot, &mut world_pos, &mut world_rot);
                continue;
            }
            let pin = &self.pins[i];
            if let Some(p) = parent_idx[i] {
                let rest_vec = [src[i][0] - src[p][0], src[i][1] - src[p][1]];
                let pr = world_rot[p].to_radians();
                let r_rest = rotate2d(rest_vec, pr);
                let r_off = rotate2d([raw_dx[i], raw_dy[i]], pr);
                world_pos[i] = [world_pos[p][0] + r_rest[0] + r_off[0], world_pos[p][1] + r_rest[1] + r_off[1]];
                world_rot[i] = if pin.keep_world_angle { raw_rot[i] } else { world_rot[p] + raw_rot[i] };
            } else {
                world_pos[i] = [src[i][0] + raw_dx[i], src[i][1] + raw_dy[i]];
                world_rot[i] = if pin.fixed_rotate { raw_rot[i] } else { 0.0 };
            }
        }

        self.pins
            .iter()
            .enumerate()
            .map(|(i, pin)| {
                let wrot = world_rot[i];
                let rotate = (pin.fixed_rotate || pin.keep_world_angle).then_some(wrot);
                EvaluatedPuppetPin {
                    id: pin.id,
                    src: src[i],
                    dst: world_pos[i],
                    rotate,
                    depth: pin.depth.clamp(-MAX_PUPPET_DEPTH, MAX_PUPPET_DEPTH),
                    parent_id: pin.parent_id,
                    rigid_bone: pin.rigid_bone && pin.parent_id.is_some(),
                    stiffness: f64::from(finite_clamp(pin.stiffness, 0.0, 0.0, 1.0)),
                    influence_radius: f64::from(finite_clamp(pin.influence_radius, 0.0, 0.0, MAX_PUPPET_INFLUENCE_RADIUS_PX)),
                    joint_softness: f64::from(finite_clamp(pin.joint_softness, DEFAULT_PUPPET_JOINT_SOFTNESS, 0.0, 1.0)),
                    world_rotate_deg: wrot,
                }
            })
            .collect()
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
    /// canonical `src`, rotation/stiffness/bone topology). Intentionally excludes `mode`, `depth`,
    /// and animated `dx`/`dy`/`rotate` so dragging FK/IK reuses the cached Cholesky factorization.
    pub fn hash_rest_config_into(&self, h: &mut impl Hasher) {
        self.density.hash(h);
        let exp = finite_clamp(self.expansion, DEFAULT_PUPPET_EXPANSION_PX, -MAX_PUPPET_EXPANSION_PX, MAX_PUPPET_EXPANSION_PX);
        canon_f32_bits(exp).hash(h);
        self.pins.len().hash(h);
        for pin in &self.pins {
            let sx = finite_clamp(pin.src[0], 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
            let sy = finite_clamp(pin.src[1], 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
            let inf = finite_clamp(pin.influence_radius, 0.0, 0.0, MAX_PUPPET_INFLUENCE_RADIUS_PX);
            let soft = finite_clamp(pin.joint_softness, DEFAULT_PUPPET_JOINT_SOFTNESS, 0.0, 1.0);
            canon_f32_bits(sx).hash(h);
            canon_f32_bits(sy).hash(h);
            (pin.fixed_rotate || pin.keep_world_angle).hash(h);
            pin.parent_id.hash(h);
            pin.rigid_bone.hash(h);
            let stiff = finite_clamp(pin.stiffness, 0.0, 0.0, 1.0);
            canon_f32_bits(stiff).hash(h);
            canon_f32_bits(inf).hash(h);
            canon_f32_bits(soft).hash(h);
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
            p.parent_id.hash(h);
            p.rigid_bone.hash(h);
            canon_f64_bits(p.stiffness).hash(h);
            canon_f64_bits(p.influence_radius).hash(h);
            canon_f64_bits(p.joint_softness).hash(h);
        }
    }

    /// Extracts all pin `dx`/`dy`/`rotate` keyframes inside `from..=to` rebased to `0..=(to - from)`.
    pub fn extract_range(&self, from: u32, to: u32) -> LayerPuppetClip {
        if to < from {
            return LayerPuppetClip::default();
        }
        let mut pins = Vec::new();
        for pin in &self.pins {
            let dx = pin.dx.extract_range(from, to);
            let dy = pin.dy.extract_range(from, to);
            let rotate = pin.rotate.extract_range(from, to);
            if !dx.keys.is_empty() || !dy.keys.is_empty() || !rotate.keys.is_empty() {
                pins.push(PuppetPinClip { pin_id: pin.id, dx, dy, rotate });
            }
        }
        LayerPuppetClip { pins }
    }

    /// Shifts all pin keyframes at `frame >= at` forward by `count`.
    pub fn ripple_insert(&mut self, at: u32, count: u32) {
        if count == 0 {
            return;
        }
        for pin in &mut self.pins {
            pin.dx.ripple_insert(at, count);
            pin.dy.ripple_insert(at, count);
            pin.rotate.ripple_insert(at, count);
        }
    }

    /// Removes pin keyframes in `from..=to` and shifts downstream keyframes left by `to - from + 1`.
    pub fn ripple_delete(&mut self, from: u32, to: u32) {
        if to < from {
            return;
        }
        for pin in &mut self.pins {
            pin.dx.ripple_delete(from, to);
            pin.dy.ripple_delete(from, to);
            pin.rotate.ripple_delete(from, to);
        }
    }

    /// Clears pin keyframes inside `from..=to` without shifting downstream keyframes.
    pub fn clear_range(&mut self, from: u32, to: u32) {
        if to < from {
            return;
        }
        for pin in &mut self.pins {
            pin.dx.keys.retain(|k| !(from..=to).contains(&k.frame));
            pin.dy.keys.retain(|k| !(from..=to).contains(&k.frame));
            pin.rotate.keys.retain(|k| !(from..=to).contains(&k.frame));
        }
    }

    /// Pastes a [`LayerPuppetClip`] at `at` over `span` frames (inserting with ripple or replacing).
    pub fn paste_range(&mut self, at: u32, clip: &LayerPuppetClip, insert: bool, span: u32) {
        if insert && span > 0 {
            self.ripple_insert(at, span);
        } else if !insert && span > 0 {
            self.clear_range(at, at.saturating_add(span.saturating_sub(1)));
        }
        for pclip in &clip.pins {
            if let Some(pin) = self.pins.iter_mut().find(|p| p.id == pclip.pin_id) {
                pin.dx.paste_range(at, &pclip.dx, false, 0, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
                pin.dy.paste_range(at, &pclip.dy, false, 0, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
                pin.rotate.paste_range(at, &pclip.rotate, false, 0, 0.0, -MAX_PUPPET_ROTATION_DEG, MAX_PUPPET_ROTATION_DEG);
            }
        }
    }

    /// Duplicates all pin keyframes inside `from..=to` immediately after `to`.
    pub fn duplicate_range(&mut self, from: u32, to: u32, insert: bool) {
        if to < from {
            return;
        }
        let span = to.saturating_sub(from).saturating_add(1);
        let clip = self.extract_range(from, to);
        self.paste_range(to.saturating_add(1), &clip, insert, span);
    }

    /// Repeats all pin keyframes inside `from..=to` `repeats` additional times after `to` with ripple.
    pub fn cycle_range(&mut self, from: u32, to: u32, repeats: usize, ping_pong: bool) {
        if to < from || repeats == 0 {
            return;
        }
        for pin in &mut self.pins {
            pin.dx.cycle_range(from, to, repeats, ping_pong, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
            pin.dy.cycle_range(from, to, repeats, ping_pong, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
            pin.rotate.cycle_range(from, to, repeats, ping_pong, 0.0, -MAX_PUPPET_ROTATION_DEG, MAX_PUPPET_ROTATION_DEG);
        }
    }

    /// Reverses all pin `dx`/`dy`/`rotate` keyframes inside `from..=to`.
    pub fn reverse_range(&mut self, from: u32, to: u32) -> usize {
        if to <= from {
            return 0;
        }
        let mut count = 0usize;
        for pin in &mut self.pins {
            count += pin.dx.reverse_range(from, to);
            count += pin.dy.reverse_range(from, to);
            count += pin.rotate.reverse_range(from, to);
        }
        count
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
            ..PuppetPinTrack::default()
        });
        Some(pin_id)
    }

    pub fn pin(&self, id: PuppetPinId) -> Option<&PuppetPinTrack> {
        self.pins.iter().find(|p| p.id == id)
    }

    pub fn pin_mut(&mut self, id: PuppetPinId) -> Option<&mut PuppetPinTrack> {
        self.pins.iter_mut().find(|p| p.id == id)
    }

    /// Removes the pin with `id`, clearing broken parent links and invalid IK flags on remaining
    /// children/grandchildren. Returns `true` when one was removed.
    pub fn remove_pin(&mut self, id: PuppetPinId) -> bool {
        let before = self.pins.len();
        self.pins.retain(|p| p.id != id);
        let removed = self.pins.len() != before;
        if removed {
            for pin in &mut self.pins {
                if pin.parent_id == Some(id) {
                    pin.parent_id = None;
                    pin.ik_enabled = false;
                }
            }
            let invalid_ik: Vec<PuppetPinId> = self
                .pins
                .iter()
                .filter(|p| p.ik_enabled && self.ik_chain(p.id).is_none())
                .map(|p| p.id)
                .collect();
            for tid in invalid_ik {
                if let Some(pin) = self.pin_mut(tid) {
                    pin.ik_enabled = false;
                }
            }
        }
        removed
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
                ..PuppetPinTrack::default()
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

    #[test]
    fn puppet_fk_hierarchy_preserves_bone_length_and_keep_world_angle() {
        let mut rig = LayerPuppet::default();
        let shoulder = rig.add_pin([10.0, 20.0], Some("Shoulder".into())).expect("shoulder");
        let elbow = rig.add_pin([60.0, 20.0], Some("Elbow".into())).expect("elbow");
        let hand = rig.add_pin([100.0, 20.0], Some("Hand".into())).expect("hand");

        rig.pin_mut(shoulder).expect("shoulder").fixed_rotate = true;
        rig.pin_mut(elbow).expect("elbow").parent_id = Some(shoulder);
        rig.pin_mut(hand).expect("hand").parent_id = Some(elbow);
        rig.pin_mut(hand).expect("hand").keep_world_angle = true;

        assert!(rig.is_descendant(elbow, shoulder));
        assert!(rig.is_descendant(hand, shoulder));
        assert!(!rig.is_descendant(shoulder, hand));
        assert!(!rig.is_descendant(shoulder, shoulder));

        // Rotate shoulder by +90 deg and move shoulder by (+5, -5); hand holds world angle = 15 deg.
        rig.pin_mut(shoulder).expect("shoulder").dx.set_key(
            ScalarKey { frame: 0, value: 5.0, interp: CameraInterp::Linear, breakdown: false },
            0.0,
            -MAX_PUPPET_COORD_PX,
            MAX_PUPPET_COORD_PX,
        );
        rig.pin_mut(shoulder).expect("shoulder").dy.set_key(
            ScalarKey { frame: 0, value: -5.0, interp: CameraInterp::Linear, breakdown: false },
            0.0,
            -MAX_PUPPET_COORD_PX,
            MAX_PUPPET_COORD_PX,
        );
        rig.pin_mut(shoulder).expect("shoulder").rotate.set_key(
            ScalarKey { frame: 0, value: 90.0, interp: CameraInterp::Linear, breakdown: false },
            0.0,
            -MAX_PUPPET_ROTATION_DEG,
            MAX_PUPPET_ROTATION_DEG,
        );
        rig.pin_mut(hand).expect("hand").rotate.set_key(
            ScalarKey { frame: 0, value: 15.0, interp: CameraInterp::Linear, breakdown: false },
            0.0,
            -MAX_PUPPET_ROTATION_DEG,
            MAX_PUPPET_ROTATION_DEG,
        );

        let ev = rig.eval_at(0);
        // Shoulder at (15, 15). Elbow rest offset (+50, 0) rotated +90 deg -> (0, +50) -> (15, 65).
        assert!((ev[0].dst[0] - 15.0).abs() < 1e-4 && (ev[0].dst[1] - 15.0).abs() < 1e-4);
        assert!((ev[1].dst[0] - 15.0).abs() < 1e-4 && (ev[1].dst[1] - 65.0).abs() < 1e-4);
        // Hand rest offset (+40, 0) from elbow rotated +90 deg -> (0, +40) -> (15, 105).
        assert!((ev[2].dst[0] - 15.0).abs() < 1e-4 && (ev[2].dst[1] - 105.0).abs() < 1e-4);
        // Bone lengths preserved exactly.
        let l1 = (ev[1].dst[0] - ev[0].dst[0]).hypot(ev[1].dst[1] - ev[0].dst[1]);
        let l2 = (ev[2].dst[0] - ev[1].dst[0]).hypot(ev[2].dst[1] - ev[1].dst[1]);
        assert!((l1 - 50.0).abs() < 1e-4 && (l2 - 40.0).abs() < 1e-4);
        // Keep World Angle holds hand's world angle fixed at 15 deg despite parent's 90 deg rotation.
        assert_eq!(ev[2].rotate, Some(15.0));
        assert!((ev[2].world_rotate_deg - 15.0).abs() < 1e-4);

        // Cycle detection in sanitize clears cyclic parent_id deterministically.
        rig.pin_mut(shoulder).expect("shoulder").parent_id = Some(hand);
        rig.sanitize();
        assert!(rig.pin(shoulder).expect("shoulder").parent_id.is_none(), "cycle must be broken cleanly");

        // remove_pin clears child parent_id and breaks grandchild IK.
        rig.pin_mut(hand).expect("hand").ik_enabled = true;
        rig.sanitize();
        assert!(rig.pin(hand).expect("hand").ik_enabled);
        assert!(rig.remove_pin(shoulder));
        assert!(rig.pin(elbow).expect("elbow").parent_id.is_none());
        assert!(!rig.pin(hand).expect("hand").ik_enabled, "grandchild IK must clear when root is removed");
    }

    #[test]
    fn puppet_two_bone_ik_solves_analytically_soft_clamps_flips_bend_and_bakes_to_fk() {
        let mut rig = LayerPuppet::default();
        let root = rig.add_pin([0.0, 0.0], Some("Shoulder".into())).expect("root");
        let mid = rig.add_pin([50.0, 20.0], Some("Elbow".into())).expect("mid");
        let tip = rig.add_pin([100.0, 0.0], Some("Hand".into())).expect("tip");

        rig.pin_mut(root).expect("root").fixed_rotate = true;
        rig.pin_mut(mid).expect("mid").parent_id = Some(root);
        rig.pin_mut(tip).expect("tip").parent_id = Some(mid);
        rig.pin_mut(tip).expect("tip").ik_enabled = true;
        rig.sanitize();
        assert_eq!(rig.ik_chain(tip), Some((root, mid, tip)));

        let l1 = 50.0_f64.hypot(20.0);
        let l2 = 50.0_f64.hypot(-20.0);

        // Rest pose produces zero jump and stays identity.
        assert!(rig.is_identity_at(0), "untouched IK rig at rest pose must be identity");
        let rest_ev = rig.eval_at(0);
        assert!((rest_ev[1].dst[0] - 50.0).abs() < 1e-4 && (rest_ev[1].dst[1] - 20.0).abs() < 1e-4);
        assert!((rest_ev[2].dst[0] - 100.0).abs() < 1e-4 && rest_ev[2].dst[1].abs() < 1e-4);

        // Reachable target: (70, 30) -> dx = -30, dy = +30.
        if let Some(t) = rig.pin_mut(tip) {
            t.dx.set_key(ScalarKey { frame: 5, value: -30.0, interp: CameraInterp::Linear, breakdown: false }, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
            t.dy.set_key(ScalarKey { frame: 5, value: 30.0, interp: CameraInterp::Linear, breakdown: false }, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
        }
        let solved = rig.eval_at(5);
        let d_rm = (solved[1].dst[0] - solved[0].dst[0]).hypot(solved[1].dst[1] - solved[0].dst[1]);
        let d_mt = (solved[2].dst[0] - solved[1].dst[0]).hypot(solved[2].dst[1] - solved[1].dst[1]);
        assert!((d_rm - l1).abs() < 1e-4, "|mid - root| must equal L1: {d_rm} vs {l1}");
        assert!((d_mt - l2).abs() < 1e-4, "|tip - mid| must equal L2: {d_mt} vs {l2}");
        assert!((solved[2].dst[0] - 70.0).abs() < 1e-4 && (solved[2].dst[1] - 30.0).abs() < 1e-4);

        // Flip bend mirrors elbow across the root->tip line while keeping exact bone lengths and tip pos.
        let mut flipped = rig.clone();
        flipped.pin_mut(tip).expect("tip").ik_flip_bend = true;
        let solved_flip = flipped.eval_at(5);
        assert!((solved_flip[2].dst[0] - solved[2].dst[0]).abs() < 1e-4);
        assert!((solved_flip[2].dst[1] - solved[2].dst[1]).abs() < 1e-4);
        let cross_norm = solved[2].dst[0] * solved[1].dst[1] - solved[2].dst[1] * solved[1].dst[0];
        let cross_flip = solved_flip[2].dst[0] * solved_flip[1].dst[1] - solved_flip[2].dst[1] * solved_flip[1].dst[0];
        assert!(cross_norm * cross_flip < -100.0, "ik_flip_bend must mirror elbow across root->tip line");

        // Over-extended target soft-clamps to (L1 + L2) * 0.999 without NaN.
        let mut stretched = rig.clone();
        if let Some(t) = stretched.pin_mut(tip) {
            t.dx.set_key(ScalarKey { frame: 8, value: 400.0, interp: CameraInterp::Linear, breakdown: false }, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
            t.dy.set_key(ScalarKey { frame: 8, value: 0.0, interp: CameraInterp::Linear, breakdown: false }, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
        }
        let ov = stretched.eval_at(8);
        assert!(ov.iter().all(|p| p.dst[0].is_finite() && p.dst[1].is_finite()));
        let reach = ov[2].dst[0].hypot(ov[2].dst[1]);
        assert!((reach - (l1 + l2) * 0.999).abs() < 1e-3, "over-extended reach must soft-clamp: {reach}");

        // Bake IK to FK at frame 5, disable IK, and confirm zero-pop match within 1e-3.
        let baked_keys = rig.bake_ik_to_fk_pose_at(tip, 5.0);
        assert_eq!(baked_keys.len(), 3);
        let mut fk_rig = rig.clone();
        for (pid, dx, dy, rot) in baked_keys {
            if let Some(p) = fk_rig.pin_mut(pid) {
                p.dx.set_key(ScalarKey { frame: 5, value: dx, interp: CameraInterp::Linear, breakdown: false }, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
                p.dy.set_key(ScalarKey { frame: 5, value: dy, interp: CameraInterp::Linear, breakdown: false }, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
                if let Some(r) = rot {
                    p.rotate.set_key(ScalarKey { frame: 5, value: r, interp: CameraInterp::Linear, breakdown: false }, 0.0, -MAX_PUPPET_ROTATION_DEG, MAX_PUPPET_ROTATION_DEG);
                }
            }
        }
        fk_rig.pin_mut(tip).expect("tip").ik_enabled = false;
        let after_bake = fk_rig.eval_at(5);
        for (a, b) in solved.iter().zip(&after_bake) {
            assert!((a.dst[0] - b.dst[0]).abs() < 1e-3 && (a.dst[1] - b.dst[1]).abs() < 1e-3, "pin {:?} popped: {:?} vs {:?}", a.id, a.dst, b.dst);
            assert!((a.world_rotate_deg - b.world_rotate_deg).abs() < 1e-2, "pin {:?} angle popped", a.id);
        }
    }
}
