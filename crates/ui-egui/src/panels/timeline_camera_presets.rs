//! Independent dockable/floating Camera Presets panel with an honest 2D camera motion catalog,
//! 4-mode range targeting, anime stepped timing (On-2s / On-3s / Match Step), custom presets,
//! and ultra-lightweight GPU-only live hover/select preview.

use std::collections::hash_map::DefaultHasher;
use std::f32::consts::TAU;
use std::hash::{Hash, Hasher};
use std::time::Duration;

use egui::{CornerRadius, Rect, RichText, Sense, Stroke, StrokeKind, pos2, vec2};
use photocraft_doc::camera::{
    CameraInterp, CameraKey, CameraPose, CameraTrack, ImpactShake, MAX_CAMERA_OFFSET, MAX_CAMERA_ROTATION, MAX_CAMERA_ZOOM, MIN_CAMERA_ZOOM,
};
use photocraft_doc::{Document, Timeline};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::panels::timeline_ui::TimelineSelection;
use crate::theme::Tokens;

pub const MAX_CUSTOM_PRESETS: usize = 64;
const PREVIEW_CYCLE_SEC: f64 = 1.60;
const PREVIEW_MOTION_SEC: f64 = 1.35;
const PREVIEW_REPAINT_MS: u64 = 16;

/// Live GPU-only camera preset preview rendered on canvas without touching the document or Undo.
#[derive(Clone, Debug, PartialEq)]
pub struct CameraPresetPreview {
    pub camera_id: u64,
    pub pose: CameraPose,
    pub path_doc: Vec<[f32; 2]>,
    pub lens_preview: bool,
    pub label: String,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PresetCategory {
    #[default]
    All,
    Framing,
    PanTilt,
    Zoom,
    Moves,
    Action,
    Custom,
}

impl PresetCategory {
    const ALL: [Self; 7] = [Self::All, Self::Framing, Self::PanTilt, Self::Zoom, Self::Moves, Self::Action, Self::Custom];

    fn label(self) -> &'static str {
        match self {
            Self::All => "All",
            Self::Framing => "Framing",
            Self::PanTilt => "Pan/Tilt",
            Self::Zoom => "Zoom",
            Self::Moves => "Moves",
            Self::Action => "Action",
            Self::Custom => "Custom",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum RangeTargetMode {
    #[default]
    AutoSelection,
    FromPlayhead,
    WorkArea,
    Custom,
}

impl RangeTargetMode {
    const ALL: [Self; 4] = [Self::AutoSelection, Self::FromPlayhead, Self::WorkArea, Self::Custom];

    fn label(self) -> &'static str {
        match self {
            Self::AutoSelection => "Auto",
            Self::FromPlayhead => "Playhead",
            Self::WorkArea => "Work Area",
            Self::Custom => "Custom",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PresetOriginMode {
    #[default]
    FromCurrent,
    FromNeutral,
}

impl PresetOriginMode {
    fn label(self) -> &'static str {
        match self {
            Self::FromCurrent => "From Current",
            Self::FromNeutral => "From Neutral",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PresetEndingMode {
    #[default]
    Stay,
    Return,
}

impl PresetEndingMode {
    fn label(self) -> &'static str {
        match self {
            Self::Stay => "Stay",
            Self::Return => "Return",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PresetEasingMode {
    #[default]
    Auto,
    Linear,
    EaseIn,
    EaseOut,
    EaseInOut,
    Hold,
}

impl PresetEasingMode {
    const ALL: [Self; 6] = [Self::Auto, Self::Linear, Self::EaseIn, Self::EaseOut, Self::EaseInOut, Self::Hold];

    fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Linear => "Linear",
            Self::EaseIn => "Ease In",
            Self::EaseOut => "Ease Out",
            Self::EaseInOut => "Ease In/Out",
            Self::Hold => "Hold",
        }
    }

    fn override_interp(self) -> Option<CameraInterp> {
        match self {
            Self::Auto => None,
            Self::Linear => Some(CameraInterp::Linear),
            Self::EaseIn => Some(CameraInterp::EaseIn),
            Self::EaseOut => Some(CameraInterp::EaseOut),
            Self::EaseInOut => Some(CameraInterp::EaseInOut),
            Self::Hold => Some(CameraInterp::Hold),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PresetStepMode {
    #[default]
    Off,
    On2s,
    On3s,
    MatchTimelineStep,
}

impl PresetStepMode {
    const ALL: [Self; 4] = [Self::Off, Self::On2s, Self::On3s, Self::MatchTimelineStep];

    fn label(self) -> &'static str {
        match self {
            Self::Off => "Off (Smooth)",
            Self::On2s => "On 2s",
            Self::On3s => "On 3s",
            Self::MatchTimelineStep => "Match Step",
        }
    }

    pub(crate) fn resolved_step(self, timeline_step: u32) -> u32 {
        match self {
            Self::Off => 1,
            Self::On2s => 2,
            Self::On3s => 3,
            Self::MatchTimelineStep => timeline_step.clamp(1, 24),
        }
    }
}

fn default_strength() -> f32 {
    1.0
}

fn default_true() -> bool {
    true
}

fn default_playhead_len() -> u32 {
    24
}

fn default_custom_from() -> u32 {
    1
}

fn default_custom_to() -> u32 {
    24
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PresetBuildOptions {
    #[serde(default = "default_strength")]
    pub strength: f32,
    pub origin: PresetOriginMode,
    pub ending: PresetEndingMode,
    pub easing: PresetEasingMode,
    #[serde(default = "default_true")]
    pub replace_in_range: bool,
    pub step_mode: PresetStepMode,
}

impl Default for PresetBuildOptions {
    fn default() -> Self {
        Self {
            strength: 1.0,
            origin: PresetOriginMode::FromCurrent,
            ending: PresetEndingMode::Stay,
            easing: PresetEasingMode::Auto,
            replace_in_range: true,
            step_mode: PresetStepMode::Off,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CustomCameraPresetKey {
    pub t: f32,
    pub dx: f32,
    pub dy: f32,
    pub zoom_ratio: f32,
    pub drot: f32,
    pub interp: CameraInterp,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CustomCameraPreset {
    pub id: u64,
    pub name: String,
    pub keys: Vec<CustomCameraPresetKey>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PresetSelectionId {
    BuiltIn(String),
    Custom(u64),
}

#[derive(Clone, Debug)]
pub(crate) struct CachedPreviewTrack {
    pub fingerprint: u64,
    pub track: CameraTrack,
    pub path_doc: Vec<[f32; 2]>,
    pub label: String,
}

impl PartialEq for CachedPreviewTrack {
    fn eq(&self, other: &Self) -> bool {
        self.fingerprint == other.fingerprint
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CameraPresetsUiState {
    pub category: PresetCategory,
    #[serde(skip)]
    pub search: String,
    pub range_mode: RangeTargetMode,
    #[serde(default = "default_playhead_len")]
    pub playhead_len: u32,
    #[serde(default = "default_custom_from")]
    pub custom_from_1: u32,
    #[serde(default = "default_custom_to")]
    pub custom_to_1: u32,
    pub options: PresetBuildOptions,
    pub instant_apply: bool,
    pub lens_preview: bool,
    #[serde(skip)]
    pub selected_preset: Option<PresetSelectionId>,
    #[serde(skip)]
    pub save_name: String,
    #[serde(default)]
    pub custom_presets: Vec<CustomCameraPreset>,
    #[serde(skip)]
    pub custom_loaded: bool,
    #[serde(skip)]
    pub preview_start_time: f64,
    #[serde(skip)]
    pub last_preview_key: Option<PresetSelectionId>,
    #[serde(skip)]
    pub(crate) preview_cache: Option<CachedPreviewTrack>,
}

impl Default for CameraPresetsUiState {
    fn default() -> Self {
        Self {
            category: PresetCategory::All,
            search: String::new(),
            range_mode: RangeTargetMode::AutoSelection,
            playhead_len: default_playhead_len(),
            custom_from_1: default_custom_from(),
            custom_to_1: default_custom_to(),
            options: PresetBuildOptions::default(),
            instant_apply: false,
            lens_preview: false,
            selected_preset: None,
            save_name: String::new(),
            custom_presets: Vec::new(),
            custom_loaded: false,
            preview_start_time: 0.0,
            last_preview_key: None,
            preview_cache: None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct BuiltInPresetDef {
    id: &'static str,
    name: &'static str,
    short: &'static str,
    category: PresetCategory,
    desc: &'static str,
    is_framing: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct BuiltPresetResult {
    pub keys: Vec<CameraKey>,
    pub impact_shake: Option<ImpactShake>,
}

#[derive(Clone, Copy, Debug)]
struct ResolvedTargetRange {
    start: u32,
    end: u32,
    source_label: &'static str,
}

impl ResolvedTargetRange {
    fn len(self) -> u32 {
        self.end.saturating_sub(self.start).saturating_add(1)
    }

    fn badge_text(self) -> String {
        format!("Target: {} F{}..F{} - {}f", self.source_label, self.start + 1, self.end + 1, self.len())
    }
}

/// Complete honest 2D camera preset catalog (zero fake-3D gimmicks).
const BUILTIN_PRESETS: &[BuiltInPresetDef] = &[
    // Framing (8)
    BuiltInPresetDef { id: "framing.reset", name: "Static / Reset", short: "Reset", category: PresetCategory::Framing, desc: "Reset to neutral center, 1.0x zoom, 0 deg rotation.", is_framing: true },
    BuiltInPresetDef { id: "framing.medium", name: "Medium Shot", short: "Medium 1.35x", category: PresetCategory::Framing, desc: "Static framing at 1.35x zoom.", is_framing: true },
    BuiltInPresetDef { id: "framing.closeup", name: "Close-Up", short: "Close-Up 1.85x", category: PresetCategory::Framing, desc: "Static close-up framing at 1.85x zoom.", is_framing: true },
    BuiltInPresetDef { id: "framing.extreme", name: "Extreme Close-Up", short: "ECU 2.6x", category: PresetCategory::Framing, desc: "Tight dramatic framing at 2.6x zoom.", is_framing: true },
    BuiltInPresetDef { id: "framing.thirds_left", name: "Thirds Left", short: "Thirds L", category: PresetCategory::Framing, desc: "Rule-of-thirds composition shifted left.", is_framing: true },
    BuiltInPresetDef { id: "framing.thirds_right", name: "Thirds Right", short: "Thirds R", category: PresetCategory::Framing, desc: "Rule-of-thirds composition shifted right.", is_framing: true },
    BuiltInPresetDef { id: "framing.dutch_left", name: "Dutch Left", short: "Dutch -12d", category: PresetCategory::Framing, desc: "Static Dutch angle tilted -12 deg.", is_framing: true },
    BuiltInPresetDef { id: "framing.dutch_right", name: "Dutch Right", short: "Dutch +12d", category: PresetCategory::Framing, desc: "Static Dutch angle tilted +12 deg.", is_framing: true },
    // Pan/Tilt (12)
    BuiltInPresetDef { id: "pan.right", name: "Pan Right", short: "Pan R", category: PresetCategory::PanTilt, desc: "Smooth horizontal camera pan to the right.", is_framing: false },
    BuiltInPresetDef { id: "pan.left", name: "Pan Left", short: "Pan L", category: PresetCategory::PanTilt, desc: "Smooth horizontal camera pan to the left.", is_framing: false },
    BuiltInPresetDef { id: "tilt.up", name: "Tilt Up", short: "Tilt Up", category: PresetCategory::PanTilt, desc: "Smooth vertical camera tilt upward.", is_framing: false },
    BuiltInPresetDef { id: "tilt.down", name: "Tilt Down", short: "Tilt Down", category: PresetCategory::PanTilt, desc: "Smooth vertical camera tilt downward.", is_framing: false },
    BuiltInPresetDef { id: "slider.right", name: "Slider Right", short: "Slider R", category: PresetCategory::PanTilt, desc: "Constant-speed linear lateral slide right.", is_framing: false },
    BuiltInPresetDef { id: "slider.left", name: "Slider Left", short: "Slider L", category: PresetCategory::PanTilt, desc: "Constant-speed linear lateral slide left.", is_framing: false },
    BuiltInPresetDef { id: "pedestal.up", name: "Pedestal Up", short: "Pedestal Up", category: PresetCategory::PanTilt, desc: "Constant-speed vertical lift upward.", is_framing: false },
    BuiltInPresetDef { id: "pedestal.down", name: "Pedestal Down", short: "Pedestal Dn", category: PresetCategory::PanTilt, desc: "Constant-speed vertical drop downward.", is_framing: false },
    BuiltInPresetDef { id: "whip.right", name: "Whip Pan Right", short: "Whip Pan R", category: PresetCategory::PanTilt, desc: "High-speed snap pan to the right.", is_framing: false },
    BuiltInPresetDef { id: "whip.left", name: "Whip Pan Left", short: "Whip Pan L", category: PresetCategory::PanTilt, desc: "High-speed snap pan to the left.", is_framing: false },
    BuiltInPresetDef { id: "swish.right", name: "Swish Pan Right", short: "Swish R", category: PresetCategory::PanTilt, desc: "Fast sweep right with subtle overshoot settle.", is_framing: false },
    BuiltInPresetDef { id: "swish.left", name: "Swish Pan Left", short: "Swish L", category: PresetCategory::PanTilt, desc: "Fast sweep left with subtle overshoot settle.", is_framing: false },
    // Zoom (10)
    BuiltInPresetDef { id: "zoom.slow_in", name: "Slow Zoom In", short: "Slow In", category: PresetCategory::Zoom, desc: "Gentle smooth zoom in (1.25x).", is_framing: false },
    BuiltInPresetDef { id: "zoom.slow_out", name: "Slow Zoom Out", short: "Slow Out", category: PresetCategory::Zoom, desc: "Gentle smooth zoom out (0.80x).", is_framing: false },
    BuiltInPresetDef { id: "zoom.fast_in", name: "Fast Zoom In", short: "Fast In", category: PresetCategory::Zoom, desc: "Brisk ease-out zoom in (1.85x).", is_framing: false },
    BuiltInPresetDef { id: "zoom.fast_out", name: "Fast Zoom Out", short: "Fast Out", category: PresetCategory::Zoom, desc: "Brisk ease-out zoom out (0.58x).", is_framing: false },
    BuiltInPresetDef { id: "zoom.crash_in", name: "Crash Zoom In", short: "Crash In", category: PresetCategory::Zoom, desc: "Aggressive anime crash zoom in (2.5x).", is_framing: false },
    BuiltInPresetDef { id: "zoom.crash_out", name: "Crash Zoom Out", short: "Crash Out", category: PresetCategory::Zoom, desc: "Aggressive rapid crash zoom out (0.45x).", is_framing: false },
    BuiltInPresetDef { id: "zoom.dolly_in", name: "Dolly Push In", short: "Dolly In", category: PresetCategory::Zoom, desc: "Steady linear 2D push-in (1.45x).", is_framing: false },
    BuiltInPresetDef { id: "zoom.dolly_out", name: "Dolly Pull Back", short: "Dolly Out", category: PresetCategory::Zoom, desc: "Steady linear 2D pull-back (0.70x).", is_framing: false },
    BuiltInPresetDef { id: "zoom.infinite_in", name: "Infinite Zoom In", short: "Infinite In", category: PresetCategory::Zoom, desc: "Deep accelerating zoom in (3.2x).", is_framing: false },
    BuiltInPresetDef { id: "zoom.earth_out", name: "Earth Zoom Out", short: "Earth Out", category: PresetCategory::Zoom, desc: "Wide accelerating zoom out (0.32x).", is_framing: false },
    // Moves (11)
    BuiltInPresetDef { id: "move.ken_burns", name: "Ken Burns In", short: "Ken Burns", category: PresetCategory::Moves, desc: "Classic slow linear push-in with diagonal drift.", is_framing: false },
    BuiltInPresetDef { id: "move.crane_up", name: "Crane Up", short: "Crane Up", category: PresetCategory::Moves, desc: "Rising vertical move paired with wide pull-out.", is_framing: false },
    BuiltInPresetDef { id: "move.crane_down", name: "Crane Down", short: "Crane Down", category: PresetCategory::Moves, desc: "Descending move paired with gentle push-in.", is_framing: false },
    BuiltInPresetDef { id: "move.arc_right", name: "Arc Right", short: "Arc R", category: PresetCategory::Moves, desc: "2D curved sweep right with subtle roll.", is_framing: false },
    BuiltInPresetDef { id: "move.arc_left", name: "Arc Left", short: "Arc L", category: PresetCategory::Moves, desc: "2D curved sweep left with subtle roll.", is_framing: false },
    BuiltInPresetDef { id: "move.orbit_cw", name: "Orbit CW", short: "Orbit CW", category: PresetCategory::Moves, desc: "2D clockwise circular framing sweep.", is_framing: false },
    BuiltInPresetDef { id: "move.orbit_ccw", name: "Orbit CCW", short: "Orbit CCW", category: PresetCategory::Moves, desc: "2D counter-clockwise circular framing sweep.", is_framing: false },
    BuiltInPresetDef { id: "move.barrel_cw", name: "Barrel Roll CW", short: "Roll CW", category: PresetCategory::Moves, desc: "Full 360 deg clockwise 2D camera roll.", is_framing: false },
    BuiltInPresetDef { id: "move.barrel_ccw", name: "Barrel Roll CCW", short: "Roll CCW", category: PresetCategory::Moves, desc: "Full -360 deg counter-clockwise 2D camera roll.", is_framing: false },
    BuiltInPresetDef { id: "move.dramatic_tilt", name: "Dramatic Tilt Push", short: "Tilt Push", category: PresetCategory::Moves, desc: "Push-in combined with dramatic Dutch roll.", is_framing: false },
    BuiltInPresetDef { id: "move.speed_ramp", name: "Speed Ramp Push", short: "Speed Ramp", category: PresetCategory::Moves, desc: "Slow approach, rapid mid-surge, smooth settle.", is_framing: false },
    // Action (9)
    BuiltInPresetDef { id: "action.steadicam", name: "Steadicam Glide", short: "Steadicam", category: PresetCategory::Action, desc: "Floating lateral glide with soft vertical sway.", is_framing: false },
    BuiltInPresetDef { id: "action.handheld", name: "Handheld Shot", short: "Handheld", category: PresetCategory::Action, desc: "Bounded organic handheld drift that settles calmly.", is_framing: false },
    BuiltInPresetDef { id: "action.breathing", name: "Breathing Float", short: "Breathing", category: PresetCategory::Action, desc: "Gentle rhythmic breathing motion and micro-zoom.", is_framing: false },
    BuiltInPresetDef { id: "action.snorricam", name: "Snorricam Close", short: "Snorricam", category: PresetCategory::Action, desc: "Tight close-up with lively locked micro-tilt.", is_framing: false },
    BuiltInPresetDef { id: "action.chase", name: "Chase Track", short: "Chase Track", category: PresetCategory::Action, desc: "Energetic lateral chase with bobbing stride.", is_framing: false },
    BuiltInPresetDef { id: "action.fpv_dive", name: "FPV Dive", short: "FPV Dive", category: PresetCategory::Action, desc: "Banked diving push with dynamic roll shift.", is_framing: false },
    BuiltInPresetDef { id: "action.punch_return", name: "Punch-In & Return", short: "Punch Return", category: PresetCategory::Action, desc: "Fast punch-in on beat followed by smooth return.", is_framing: false },
    BuiltInPresetDef { id: "action.impact_hit", name: "Impact Hit", short: "Impact Hit", category: PresetCategory::Action, desc: "Punch zoom synchronized with ImpactShake in 1 Undo.", is_framing: false },
    BuiltInPresetDef { id: "action.quick_hold_cut", name: "Quick Hold Cut", short: "Hold Cut", category: PresetCategory::Action, desc: "Hard Hold jump-cut framing beat.", is_framing: false },
];

#[derive(Clone, Copy)]
struct RelSample {
    t: f32,
    dx_frac: f32,
    dy_frac: f32,
    zoom_mul: f32,
    drot: f32,
    interp: CameraInterp,
}

impl RelSample {
    const fn new(t: f32, dx_frac: f32, dy_frac: f32, zoom_mul: f32, drot: f32, interp: CameraInterp) -> Self {
        Self { t, dx_frac, dy_frac, zoom_mul, drot, interp }
    }
}

fn clamp_pose(p: CameraPose) -> CameraPose {
    CameraPose {
        x: if p.x.is_finite() { p.x.clamp(-MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET) } else { 0.0 },
        y: if p.y.is_finite() { p.y.clamp(-MAX_CAMERA_OFFSET, MAX_CAMERA_OFFSET) } else { 0.0 },
        zoom: if p.zoom.is_finite() { p.zoom.clamp(MIN_CAMERA_ZOOM, MAX_CAMERA_ZOOM) } else { 1.0 },
        rotation: if p.rotation.is_finite() { p.rotation.clamp(-MAX_CAMERA_ROTATION, MAX_CAMERA_ROTATION) } else { 0.0 },
    }
}

fn scale_zoom_mul(zoom_mul: f32, strength: f32) -> f32 {
    if !zoom_mul.is_finite() || zoom_mul <= 0.0 {
        return 1.0;
    }
    zoom_mul.powf(strength.clamp(0.25, 2.0)).clamp(MIN_CAMERA_ZOOM, MAX_CAMERA_ZOOM)
}

fn resolve_target_range(ui_state: &CameraPresetsUiState, tl: &Timeline, selection: &TimelineSelection) -> ResolvedTargetRange {
    let max_f = tl.duration.saturating_sub(1) as u32;
    let playhead = (tl.current as u32).min(max_f);
    let playhead_range = || {
        let len = ui_state.playhead_len.clamp(1, 10_000);
        let end = playhead.saturating_add(len.saturating_sub(1)).min(max_f);
        ResolvedTargetRange { start: playhead, end, source_label: "Playhead" }
    };
    match ui_state.range_mode {
        RangeTargetMode::AutoSelection => {
            let sel_bounds = match selection {
                TimelineSelection::Drawing(_) | TimelineSelection::Camera(_) => selection.frame_bounds().filter(|(a, b)| b > a),
                _ => None,
            };
            if let Some((a, b)) = sel_bounds {
                let s = (a as u32).min(max_f);
                let e = (b as u32).clamp(s, max_f);
                ResolvedTargetRange { start: s, end: e, source_label: "Selected" }
            } else {
                playhead_range()
            }
        }
        RangeTargetMode::FromPlayhead => playhead_range(),
        RangeTargetMode::WorkArea => {
            let s = (tl.work_start as u32).min(max_f);
            let e = (tl.work_end.saturating_sub(1) as u32).clamp(s, max_f);
            ResolvedTargetRange { start: s, end: e, source_label: "Work Area" }
        }
        RangeTargetMode::Custom => {
            let s0 = ui_state.custom_from_1.saturating_sub(1).min(max_f);
            let e0 = ui_state.custom_to_1.saturating_sub(1).min(max_f);
            let (s, e) = (s0.min(e0), s0.max(e0));
            ResolvedTargetRange { start: s, end: e, source_label: "Custom" }
        }
    }
}

fn builtin_framing_target(id: &str, strength: f32) -> (bool, f32, f32, f32, f32) {
    // Returns (is_absolute_reset, dx_frac, dy_frac, zoom_mul, drot)
    match id {
        "framing.reset" => (true, 0.0, 0.0, 1.0, 0.0),
        "framing.medium" => (false, 0.0, 0.0, scale_zoom_mul(1.35, strength), 0.0),
        "framing.closeup" => (false, 0.0, 0.0, scale_zoom_mul(1.85, strength), 0.0),
        "framing.extreme" => (false, 0.0, 0.0, scale_zoom_mul(2.60, strength), 0.0),
        "framing.thirds_left" => (false, -0.16 * strength, 0.0, scale_zoom_mul(1.15, strength), 0.0),
        "framing.thirds_right" => (false, 0.16 * strength, 0.0, scale_zoom_mul(1.15, strength), 0.0),
        "framing.dutch_left" => (false, 0.0, 0.0, 1.0, -12.0 * strength),
        "framing.dutch_right" => (false, 0.0, 0.0, 1.0, 12.0 * strength),
        _ => (false, 0.0, 0.0, 1.0, 0.0),
    }
}

fn builtin_pan_tilt_samples(id: &str) -> Option<Vec<RelSample>> {
    let whip = CameraInterp::Bezier { cp1: [0.85, 0.0], cp2: [0.15, 1.0] };
    let v = match id {
        "pan.right" => vec![RelSample::new(0.0, 0.0, 0.0, 1.0, 0.0, CameraInterp::EaseInOut), RelSample::new(1.0, 0.22, 0.0, 1.0, 0.0, CameraInterp::Linear)],
        "pan.left" => vec![RelSample::new(0.0, 0.0, 0.0, 1.0, 0.0, CameraInterp::EaseInOut), RelSample::new(1.0, -0.22, 0.0, 1.0, 0.0, CameraInterp::Linear)],
        "tilt.up" => vec![RelSample::new(0.0, 0.0, 0.0, 1.0, 0.0, CameraInterp::EaseInOut), RelSample::new(1.0, 0.0, -0.22, 1.0, 0.0, CameraInterp::Linear)],
        "tilt.down" => vec![RelSample::new(0.0, 0.0, 0.0, 1.0, 0.0, CameraInterp::EaseInOut), RelSample::new(1.0, 0.0, 0.22, 1.0, 0.0, CameraInterp::Linear)],
        "slider.right" => vec![RelSample::new(0.0, 0.0, 0.0, 1.0, 0.0, CameraInterp::Linear), RelSample::new(1.0, 0.16, 0.0, 1.0, 0.0, CameraInterp::Linear)],
        "slider.left" => vec![RelSample::new(0.0, 0.0, 0.0, 1.0, 0.0, CameraInterp::Linear), RelSample::new(1.0, -0.16, 0.0, 1.0, 0.0, CameraInterp::Linear)],
        "pedestal.up" => vec![RelSample::new(0.0, 0.0, 0.0, 1.0, 0.0, CameraInterp::Linear), RelSample::new(1.0, 0.0, -0.16, 1.0, 0.0, CameraInterp::Linear)],
        "pedestal.down" => vec![RelSample::new(0.0, 0.0, 0.0, 1.0, 0.0, CameraInterp::Linear), RelSample::new(1.0, 0.0, 0.16, 1.0, 0.0, CameraInterp::Linear)],
        "whip.right" => vec![RelSample::new(0.0, 0.0, 0.0, 1.0, 0.0, whip), RelSample::new(1.0, 0.42, 0.0, 1.0, 0.0, CameraInterp::Linear)],
        "whip.left" => vec![RelSample::new(0.0, 0.0, 0.0, 1.0, 0.0, whip), RelSample::new(1.0, -0.42, 0.0, 1.0, 0.0, CameraInterp::Linear)],
        "swish.right" => vec![
            RelSample::new(0.0, 0.0, 0.0, 1.0, 0.0, whip),
            RelSample::new(0.82, 0.39, 0.015, 1.0, 2.5, CameraInterp::EaseOut),
            RelSample::new(1.0, 0.36, 0.0, 1.0, 0.0, CameraInterp::Linear),
        ],
        "swish.left" => vec![
            RelSample::new(0.0, 0.0, 0.0, 1.0, 0.0, whip),
            RelSample::new(0.82, -0.39, 0.015, 1.0, -2.5, CameraInterp::EaseOut),
            RelSample::new(1.0, -0.36, 0.0, 1.0, 0.0, CameraInterp::Linear),
        ],
        _ => return None,
    };
    Some(v)
}

fn builtin_zoom_samples(id: &str) -> Option<Vec<RelSample>> {
    let crash = CameraInterp::Bezier { cp1: [0.8, 0.0], cp2: [0.2, 1.0] };
    let v = match id {
        "zoom.slow_in" => vec![RelSample::new(0.0, 0.0, 0.0, 1.0, 0.0, CameraInterp::EaseInOut), RelSample::new(1.0, 0.0, 0.0, 1.25, 0.0, CameraInterp::Linear)],
        "zoom.slow_out" => vec![RelSample::new(0.0, 0.0, 0.0, 1.0, 0.0, CameraInterp::EaseInOut), RelSample::new(1.0, 0.0, 0.0, 0.80, 0.0, CameraInterp::Linear)],
        "zoom.fast_in" => vec![RelSample::new(0.0, 0.0, 0.0, 1.0, 0.0, CameraInterp::EaseOut), RelSample::new(1.0, 0.0, 0.0, 1.85, 0.0, CameraInterp::Linear)],
        "zoom.fast_out" => vec![RelSample::new(0.0, 0.0, 0.0, 1.0, 0.0, CameraInterp::EaseOut), RelSample::new(1.0, 0.0, 0.0, 0.58, 0.0, CameraInterp::Linear)],
        "zoom.crash_in" => vec![
            RelSample::new(0.0, 0.0, 0.0, 1.0, 0.0, crash),
            RelSample::new(0.85, 0.0, 0.0, 2.58, 0.0, CameraInterp::EaseOut),
            RelSample::new(1.0, 0.0, 0.0, 2.50, 0.0, CameraInterp::Linear),
        ],
        "zoom.crash_out" => vec![
            RelSample::new(0.0, 0.0, 0.0, 1.0, 0.0, crash),
            RelSample::new(0.85, 0.0, 0.0, 0.43, 0.0, CameraInterp::EaseOut),
            RelSample::new(1.0, 0.0, 0.0, 0.45, 0.0, CameraInterp::Linear),
        ],
        "zoom.dolly_in" => vec![RelSample::new(0.0, 0.0, 0.0, 1.0, 0.0, CameraInterp::Linear), RelSample::new(1.0, 0.0, 0.0, 1.45, 0.0, CameraInterp::Linear)],
        "zoom.dolly_out" => vec![RelSample::new(0.0, 0.0, 0.0, 1.0, 0.0, CameraInterp::Linear), RelSample::new(1.0, 0.0, 0.0, 0.70, 0.0, CameraInterp::Linear)],
        "zoom.infinite_in" => vec![RelSample::new(0.0, 0.0, 0.0, 1.0, 0.0, CameraInterp::EaseIn), RelSample::new(1.0, 0.0, 0.0, 3.20, 0.0, CameraInterp::Linear)],
        "zoom.earth_out" => vec![RelSample::new(0.0, 0.0, 0.0, 1.0, 0.0, CameraInterp::EaseIn), RelSample::new(1.0, 0.0, 0.0, 0.32, 0.0, CameraInterp::Linear)],
        _ => return None,
    };
    Some(v)
}

fn orbit_samples(dir: f32) -> Vec<RelSample> {
    let steps = 8usize;
    let mut out = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let ang = dir * t * TAU;
        let dx = (ang.cos() - 1.0) * 0.09;
        let dy = ang.sin() * 0.09;
        let rot = ang.sin() * 3.0;
        let zoom = 1.0 + 0.12 * (t * std::f32::consts::PI).sin();
        out.push(RelSample::new(t, dx, dy, zoom, rot, CameraInterp::EaseInOut));
    }
    out
}

fn builtin_moves_samples(id: &str) -> Option<Vec<RelSample>> {
    let v = match id {
        "move.ken_burns" => vec![
            RelSample::new(0.0, 0.0, 0.0, 1.0, 0.0, CameraInterp::Linear),
            RelSample::new(1.0, 0.08, -0.05, 1.22, 0.0, CameraInterp::Linear),
        ],
        "move.crane_up" => vec![
            RelSample::new(0.0, 0.0, 0.0, 1.0, 0.0, CameraInterp::EaseInOut),
            RelSample::new(1.0, 0.0, -0.22, 0.82, 0.0, CameraInterp::Linear),
        ],
        "move.crane_down" => vec![
            RelSample::new(0.0, 0.0, 0.0, 1.0, 0.0, CameraInterp::EaseInOut),
            RelSample::new(1.0, 0.0, 0.22, 1.22, 0.0, CameraInterp::Linear),
        ],
        "move.arc_right" => vec![
            RelSample::new(0.0, 0.0, 0.0, 1.0, 0.0, CameraInterp::EaseInOut),
            RelSample::new(0.5, 0.12, 0.06, 1.08, 4.0, CameraInterp::EaseInOut),
            RelSample::new(1.0, 0.24, 0.0, 1.0, 0.0, CameraInterp::Linear),
        ],
        "move.arc_left" => vec![
            RelSample::new(0.0, 0.0, 0.0, 1.0, 0.0, CameraInterp::EaseInOut),
            RelSample::new(0.5, -0.12, 0.06, 1.08, -4.0, CameraInterp::EaseInOut),
            RelSample::new(1.0, -0.24, 0.0, 1.0, 0.0, CameraInterp::Linear),
        ],
        "move.orbit_cw" => orbit_samples(1.0),
        "move.orbit_ccw" => orbit_samples(-1.0),
        "move.barrel_cw" => vec![
            RelSample::new(0.0, 0.0, 0.0, 1.0, 0.0, CameraInterp::EaseInOut),
            RelSample::new(1.0, 0.0, 0.0, 1.0, 360.0, CameraInterp::Linear),
        ],
        "move.barrel_ccw" => vec![
            RelSample::new(0.0, 0.0, 0.0, 1.0, 0.0, CameraInterp::EaseInOut),
            RelSample::new(1.0, 0.0, 0.0, 1.0, -360.0, CameraInterp::Linear),
        ],
        "move.dramatic_tilt" => vec![
            RelSample::new(0.0, 0.0, 0.0, 1.0, 0.0, CameraInterp::EaseOut),
            RelSample::new(1.0, 0.0, -0.04, 1.55, 10.0, CameraInterp::Linear),
        ],
        "move.speed_ramp" => vec![
            RelSample::new(0.0, 0.0, 0.0, 1.0, 0.0, CameraInterp::EaseIn),
            RelSample::new(0.40, 0.02, -0.01, 1.10, 0.0, CameraInterp::Bezier { cp1: [0.85, 0.0], cp2: [0.15, 1.0] }),
            RelSample::new(0.70, 0.06, -0.02, 1.80, 0.0, CameraInterp::EaseOut),
            RelSample::new(1.0, 0.08, -0.02, 1.95, 0.0, CameraInterp::Linear),
        ],
        _ => return None,
    };
    Some(v)
}

fn handheld_organic_samples() -> Vec<RelSample> {
    let steps = 8usize;
    let mut out = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let env = (t * std::f32::consts::PI).sin();
        let dx = (t * 17.3).sin() * 0.022 * env + (t * 7.1).cos() * 0.012 * env;
        let dy = (t * 13.7 + 0.8).cos() * 0.018 * env + (t * 5.3).sin() * 0.010 * env;
        let rot = (t * 11.2 + 0.4).sin() * 1.8 * env;
        let zoom = 1.0 + 0.02 * (t * 9.0).sin() * env;
        out.push(RelSample::new(t, dx, dy, zoom, rot, CameraInterp::EaseInOut));
    }
    out
}

fn builtin_action_samples(id: &str) -> Vec<RelSample> {
    match id {
        "action.steadicam" => vec![
            RelSample::new(0.0, 0.0, 0.0, 1.0, 0.0, CameraInterp::EaseInOut),
            RelSample::new(0.33, 0.06, -0.025, 1.04, 1.5, CameraInterp::EaseInOut),
            RelSample::new(0.67, 0.12, 0.020, 1.06, -1.5, CameraInterp::EaseInOut),
            RelSample::new(1.0, 0.18, 0.0, 1.08, 0.0, CameraInterp::Linear),
        ],
        "action.handheld" => handheld_organic_samples(),
        "action.breathing" => vec![
            RelSample::new(0.0, 0.0, 0.0, 1.0, 0.0, CameraInterp::EaseInOut),
            RelSample::new(0.5, 0.0, -0.025, 1.04, 0.4, CameraInterp::EaseInOut),
            RelSample::new(1.0, 0.0, 0.0, 1.0, 0.0, CameraInterp::Linear),
        ],
        "action.snorricam" => vec![
            RelSample::new(0.0, 0.0, 0.0, 1.75, -3.5, CameraInterp::EaseInOut),
            RelSample::new(0.33, 0.015, -0.015, 1.78, 3.5, CameraInterp::EaseInOut),
            RelSample::new(0.67, -0.015, 0.012, 1.76, -2.8, CameraInterp::EaseInOut),
            RelSample::new(1.0, 0.0, 0.0, 1.75, 0.0, CameraInterp::Linear),
        ],
        "action.chase" => vec![
            RelSample::new(0.0, 0.0, 0.0, 1.0, 0.0, CameraInterp::EaseInOut),
            RelSample::new(0.25, 0.07, -0.03, 1.12, 3.0, CameraInterp::EaseInOut),
            RelSample::new(0.50, 0.14, 0.02, 1.18, 1.5, CameraInterp::EaseInOut),
            RelSample::new(0.75, 0.21, -0.025, 1.22, 3.2, CameraInterp::EaseInOut),
            RelSample::new(1.0, 0.28, 0.0, 1.25, 0.0, CameraInterp::Linear),
        ],
        "action.fpv_dive" => vec![
            RelSample::new(0.0, 0.0, 0.0, 1.0, 0.0, CameraInterp::EaseIn),
            RelSample::new(0.45, 0.08, 0.08, 1.38, -14.0, CameraInterp::EaseOut),
            RelSample::new(0.80, 0.02, 0.18, 1.82, 8.0, CameraInterp::EaseOut),
            RelSample::new(1.0, 0.0, 0.20, 1.90, 0.0, CameraInterp::Linear),
        ],
        "action.punch_return" => vec![
            RelSample::new(0.0, 0.0, 0.0, 1.0, 0.0, CameraInterp::EaseOut),
            RelSample::new(0.32, 0.0, 0.0, 1.65, 0.0, CameraInterp::Hold),
            RelSample::new(0.52, 0.0, 0.0, 1.65, 0.0, CameraInterp::EaseInOut),
            RelSample::new(1.0, 0.0, 0.0, 1.0, 0.0, CameraInterp::Linear),
        ],
        "action.impact_hit" => vec![
            RelSample::new(0.0, 0.0, 0.0, 1.0, 0.0, CameraInterp::EaseOut),
            RelSample::new(0.18, 0.0, 0.0, 1.35, -2.5, CameraInterp::EaseInOut),
            RelSample::new(1.0, 0.0, 0.0, 1.12, 0.0, CameraInterp::Linear),
        ],
        "action.quick_hold_cut" => vec![
            RelSample::new(0.0, 0.06, -0.02, 1.45, 0.0, CameraInterp::Hold),
            RelSample::new(0.50, -0.05, 0.02, 1.90, -4.0, CameraInterp::Hold),
            RelSample::new(1.0, 0.0, 0.0, 1.25, 0.0, CameraInterp::Linear),
        ],
        _ => vec![RelSample::new(0.0, 0.0, 0.0, 1.0, 0.0, CameraInterp::Linear), RelSample::new(1.0, 0.0, 0.0, 1.0, 0.0, CameraInterp::Linear)],
    }
}

fn invert_return_interp(interp: CameraInterp) -> CameraInterp {
    match interp {
        CameraInterp::EaseIn => CameraInterp::EaseOut,
        CameraInterp::EaseOut => CameraInterp::EaseIn,
        CameraInterp::Bezier { cp1, cp2 } => CameraInterp::Bezier {
            cp1: [1.0 - cp2[0], 1.0 - cp2[1]],
            cp2: [1.0 - cp1[0], 1.0 - cp1[1]],
        }
        .sanitized(),
        other => other,
    }
}

fn mirror_for_return(samples: Vec<RelSample>) -> Vec<RelSample> {
    let n = samples.len();
    if n < 2 {
        return samples;
    }
    let mut out = Vec::with_capacity(n * 2 - 1);
    for s in &samples[..n - 1] {
        out.push(RelSample { t: s.t * 0.5, ..*s });
    }
    let last = samples[n - 1];
    if last.t < 1.0 - 1e-5 {
        out.push(RelSample { t: last.t * 0.5, interp: CameraInterp::Linear, ..last });
    }
    for i in (1..n).rev() {
        let s = samples[i];
        let rt = 0.5 + (1.0 - s.t) * 0.5;
        let interp = invert_return_interp(samples[i - 1].interp);
        out.push(RelSample { t: rt, interp, ..s });
    }
    let first = samples[0];
    let end_t = 0.5 + (1.0 - first.t) * 0.5;
    out.push(RelSample { t: end_t, interp: CameraInterp::Linear, ..first });
    out
}

fn mirror_custom_for_return(src: &[CustomCameraPresetKey]) -> Vec<CustomCameraPresetKey> {
    let n = src.len();
    if n < 2 {
        return src.to_vec();
    }
    let mut out = Vec::with_capacity(n * 2 - 1);
    for k in &src[..n - 1] {
        out.push(CustomCameraPresetKey { t: k.t.clamp(0.0, 1.0) * 0.5, ..k.clone() });
    }
    let last = &src[n - 1];
    let last_t = last.t.clamp(0.0, 1.0);
    if last_t < 1.0 - 1e-5 {
        out.push(CustomCameraPresetKey { t: last_t * 0.5, interp: CameraInterp::Linear, ..last.clone() });
    }
    for i in (1..n).rev() {
        let k = &src[i];
        let rt = 0.5 + (1.0 - k.t.clamp(0.0, 1.0)) * 0.5;
        let interp = invert_return_interp(src[i - 1].interp);
        out.push(CustomCameraPresetKey { t: rt, interp, ..k.clone() });
    }
    let first = &src[0];
    let end_t = 0.5 + (1.0 - first.t.clamp(0.0, 1.0)) * 0.5;
    out.push(CustomCameraPresetKey { t: end_t, interp: CameraInterp::Linear, ..first.clone() });
    out
}

fn materialize_rel_samples(
    samples: &[RelSample],
    start_frame: u32,
    end_frame: u32,
    origin_pose: CameraPose,
    doc_w: f32,
    doc_h: f32,
    opts: &PresetBuildOptions,
) -> Vec<CameraKey> {
    let span = f64::from(end_frame.saturating_sub(start_frame));
    let strength = if opts.strength.is_finite() { opts.strength.clamp(0.25, 2.0) } else { 1.0 };
    let mut keys: Vec<CameraKey> = Vec::with_capacity(samples.len());
    for s in samples {
        let f = start_frame.saturating_add((f64::from(s.t.clamp(0.0, 1.0)) * span).round() as u32).min(end_frame);
        let pose = clamp_pose(CameraPose {
            x: origin_pose.x + s.dx_frac * doc_w * strength,
            y: origin_pose.y + s.dy_frac * doc_h * strength,
            zoom: origin_pose.zoom * scale_zoom_mul(s.zoom_mul, strength),
            rotation: origin_pose.rotation + s.drot * strength,
        });
        let interp = opts.easing.override_interp().unwrap_or(s.interp);
        let mut k = CameraKey { frame: f, x: pose.x, y: pose.y, zoom: pose.zoom, rotation: pose.rotation, interp, ..CameraKey::default() };
        k.sanitize();
        if let Some(last) = keys.last_mut().filter(|prev| prev.frame == k.frame) {
            *last = k;
        } else {
            keys.push(k);
        }
    }
    if keys.is_empty() {
        let mut k = CameraKey {
            frame: start_frame,
            x: origin_pose.x,
            y: origin_pose.y,
            zoom: origin_pose.zoom,
            rotation: origin_pose.rotation,
            ..CameraKey::default()
        };
        k.sanitize();
        keys.push(k);
    }
    keys
}

fn resample_stepped_hold(keys: Vec<CameraKey>, start_frame: u32, end_frame: u32, step: u32, fps: f32) -> Vec<CameraKey> {
    if step <= 1 || end_frame <= start_frame || keys.len() < 2 {
        return keys;
    }
    let mut tmp = CameraTrack { enabled: true, keys, ..CameraTrack::default() };
    tmp.normalize();
    let mut out = Vec::new();
    let mut f = start_frame;
    while f <= end_frame {
        let p = clamp_pose(tmp.eval_base_at(f as usize, fps));
        let mut k = CameraKey { frame: f, x: p.x, y: p.y, zoom: p.zoom, rotation: p.rotation, interp: CameraInterp::Hold, ..CameraKey::default() };
        k.sanitize();
        out.push(k);
        if f == end_frame {
            break;
        }
        let next = f.saturating_add(step);
        f = if next > end_frame { end_frame } else { next };
    }
    out
}

fn build_framing_keys(
    def_id: &str,
    start_frame: u32,
    end_frame: u32,
    origin_pose: CameraPose,
    doc_w: f32,
    doc_h: f32,
    opts: &PresetBuildOptions,
) -> Vec<CameraKey> {
    let strength = if opts.strength.is_finite() { opts.strength.clamp(0.25, 2.0) } else { 1.0 };
    let (is_reset, dx_f, dy_f, zm, drot) = builtin_framing_target(def_id, strength);
    let target = if is_reset {
        CameraPose::default()
    } else {
        clamp_pose(CameraPose {
            x: origin_pose.x + dx_f * doc_w,
            y: origin_pose.y + dy_f * doc_h,
            zoom: origin_pose.zoom * zm,
            rotation: origin_pose.rotation + drot,
        })
    };
    if end_frame <= start_frame {
        let mut k = CameraKey {
            frame: start_frame,
            x: target.x,
            y: target.y,
            zoom: target.zoom,
            rotation: target.rotation,
            interp: opts.easing.override_interp().unwrap_or(CameraInterp::Hold),
            ..CameraKey::default()
        };
        k.sanitize();
        return vec![k];
    }
    let mut k0 = CameraKey {
        frame: start_frame,
        x: target.x,
        y: target.y,
        zoom: target.zoom,
        rotation: target.rotation,
        interp: CameraInterp::Hold,
        ..CameraKey::default()
    };
    k0.sanitize();
    let end_pose = if opts.ending == PresetEndingMode::Return { origin_pose } else { target };
    let mut k1 = CameraKey {
        frame: end_frame,
        x: end_pose.x,
        y: end_pose.y,
        zoom: end_pose.zoom,
        rotation: end_pose.rotation,
        interp: CameraInterp::Linear,
        ..CameraKey::default()
    };
    k1.sanitize();
    vec![k0, k1]
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct PresetBuildCtx {
    pub start_frame: u32,
    pub end_frame: u32,
    pub doc_size: photocraft_geom::Size,
    pub current_start_pose: CameraPose,
    pub fps: f32,
    pub timeline_step: u32,
}

pub(crate) fn build_builtin_preset(preset_id: &str, ctx: PresetBuildCtx, opts: &PresetBuildOptions) -> BuiltPresetResult {
    let doc_w = ctx.doc_size.width.max(1) as f32;
    let doc_h = ctx.doc_size.height.max(1) as f32;
    let origin = match opts.origin {
        PresetOriginMode::FromCurrent => clamp_pose(ctx.current_start_pose),
        PresetOriginMode::FromNeutral => CameraPose::default(),
    };
    let is_framing = BUILTIN_PRESETS.iter().find(|d| d.id == preset_id).is_some_and(|d| d.is_framing);
    if is_framing {
        let keys = build_framing_keys(preset_id, ctx.start_frame, ctx.end_frame, origin, doc_w, doc_h, opts);
        return BuiltPresetResult { keys, impact_shake: None };
    }
    let mut samples = builtin_pan_tilt_samples(preset_id)
        .or_else(|| builtin_zoom_samples(preset_id))
        .or_else(|| builtin_moves_samples(preset_id))
        .unwrap_or_else(|| builtin_action_samples(preset_id));
    if opts.ending == PresetEndingMode::Return {
        samples = mirror_for_return(samples);
    }
    let mut keys = materialize_rel_samples(&samples, ctx.start_frame, ctx.end_frame, origin, doc_w, doc_h, opts);
    let step = opts.step_mode.resolved_step(ctx.timeline_step);
    if step > 1 {
        keys = resample_stepped_hold(keys, ctx.start_frame, ctx.end_frame, step, ctx.fps);
    }
    let impact_shake = if preset_id == "action.impact_hit" {
        let span = ctx.end_frame.saturating_sub(ctx.start_frame);
        let hit_offset = ((f64::from(span) * 0.18).round() as u32).min(span);
        let dur = (span.saturating_sub(hit_offset)).clamp(4, 18);
        let strength = if opts.strength.is_finite() { opts.strength.clamp(0.25, 2.0) } else { 1.0 };
        let mut imp = ImpactShake {
            id: 0,
            start_frame: ctx.start_frame.saturating_add(hit_offset),
            duration_frames: dur,
            intensity: (18.0 * strength).clamp(2.0, 120.0),
            decay: 3.5,
            seed: 42,
        };
        imp.sanitize();
        Some(imp)
    } else {
        None
    };
    BuiltPresetResult { keys, impact_shake }
}

pub(crate) fn build_custom_preset(preset: &CustomCameraPreset, ctx: PresetBuildCtx, opts: &PresetBuildOptions) -> BuiltPresetResult {
    let origin = match opts.origin {
        PresetOriginMode::FromCurrent => clamp_pose(ctx.current_start_pose),
        PresetOriginMode::FromNeutral => CameraPose::default(),
    };
    let strength = if opts.strength.is_finite() { opts.strength.clamp(0.25, 2.0) } else { 1.0 };
    let src: Vec<CustomCameraPresetKey> = if opts.ending == PresetEndingMode::Return && preset.keys.len() >= 2 {
        mirror_custom_for_return(&preset.keys)
    } else {
        preset.keys.clone()
    };
    let span = f64::from(ctx.end_frame.saturating_sub(ctx.start_frame));
    let mut keys: Vec<CameraKey> = Vec::with_capacity(src.len().max(1));
    for ck in &src {
        let f = ctx.start_frame.saturating_add((f64::from(ck.t.clamp(0.0, 1.0)) * span).round() as u32).min(ctx.end_frame);
        let pose = clamp_pose(CameraPose {
            x: origin.x + ck.dx * strength,
            y: origin.y + ck.dy * strength,
            zoom: origin.zoom * scale_zoom_mul(ck.zoom_ratio, strength),
            rotation: origin.rotation + ck.drot * strength,
        });
        let interp = opts.easing.override_interp().unwrap_or(ck.interp);
        let mut k = CameraKey { frame: f, x: pose.x, y: pose.y, zoom: pose.zoom, rotation: pose.rotation, interp, ..CameraKey::default() };
        k.sanitize();
        if let Some(last) = keys.last_mut().filter(|prev| prev.frame == k.frame) {
            *last = k;
        } else {
            keys.push(k);
        }
    }
    if keys.is_empty() {
        let mut k = CameraKey {
            frame: ctx.start_frame,
            x: origin.x,
            y: origin.y,
            zoom: origin.zoom,
            rotation: origin.rotation,
            ..CameraKey::default()
        };
        k.sanitize();
        keys.push(k);
    }
    let step = opts.step_mode.resolved_step(ctx.timeline_step);
    if step > 1 {
        keys = resample_stepped_hold(keys, ctx.start_frame, ctx.end_frame, step, ctx.fps);
    }
    BuiltPresetResult { keys, impact_shake: None }
}

fn eval_track_preview_pose(track: &CameraTrack, f_cont: f64, fps: f32, stepped: bool) -> CameraPose {
    if stepped {
        return clamp_pose(track.eval_final_at(f_cont.floor().max(0.0) as usize, fps));
    }
    let f0 = f_cont.floor().max(0.0) as usize;
    let f1 = f0.saturating_add(1);
    let frac = (f_cont - f0 as f64).clamp(0.0, 1.0) as f32;
    let p0 = track.eval_base_at(f0, fps);
    let hold_seg = track.keys.iter().rev().find(|k| (k.frame as usize) <= f0).is_some_and(|k| k.interp == CameraInterp::Hold);
    let base = if hold_seg || frac <= 1e-4 {
        p0
    } else {
        let p1 = track.eval_base_at(f1, fps);
        let z0 = p0.zoom.max(MIN_CAMERA_ZOOM);
        let z1 = p1.zoom.max(MIN_CAMERA_ZOOM);
        let zoom = (z0.ln() + (z1.ln() - z0.ln()) * frac).exp();
        CameraPose {
            x: p0.x + (p1.x - p0.x) * frac,
            y: p0.y + (p1.y - p0.y) * frac,
            zoom,
            rotation: p0.rotation + (p1.rotation - p0.rotation) * frac,
        }
    };
    let safe_fps = if fps.is_finite() && fps > 0.0 { f64::from(fps) } else { 24.0 };
    let (mut dx, mut dy, mut drot) = (0.0_f64, 0.0_f64, 0.0_f64);
    for imp in &track.impact_shakes {
        let (ix, iy, ir) = imp.eval_offset(f_cont, safe_fps);
        dx += ix;
        dy += iy;
        drot += ir;
    }
    clamp_pose(CameraPose {
        x: base.x + dx as f32,
        y: base.y + dy as f32,
        zoom: base.zoom,
        rotation: base.rotation + drot as f32,
    })
}

fn canon_f32_bits(v: f32) -> u32 {
    if v == 0.0 { 0.0_f32.to_bits() } else { v.to_bits() }
}

fn preview_cache_fingerprint(
    target_id: &PresetSelectionId,
    range: ResolvedTargetRange,
    opts: &PresetBuildOptions,
    bctx: PresetBuildCtx,
    custom_presets: &[CustomCameraPreset],
) -> u64 {
    let mut h = DefaultHasher::new();
    target_id.hash(&mut h);
    range.start.hash(&mut h);
    range.end.hash(&mut h);
    canon_f32_bits(opts.strength).hash(&mut h);
    (opts.origin as u8).hash(&mut h);
    (opts.ending as u8).hash(&mut h);
    (opts.easing as u8).hash(&mut h);
    opts.replace_in_range.hash(&mut h);
    (opts.step_mode as u8).hash(&mut h);
    bctx.doc_size.width.hash(&mut h);
    bctx.doc_size.height.hash(&mut h);
    canon_f32_bits(bctx.current_start_pose.x).hash(&mut h);
    canon_f32_bits(bctx.current_start_pose.y).hash(&mut h);
    canon_f32_bits(bctx.current_start_pose.zoom).hash(&mut h);
    canon_f32_bits(bctx.current_start_pose.rotation).hash(&mut h);
    canon_f32_bits(bctx.fps).hash(&mut h);
    bctx.timeline_step.hash(&mut h);
    custom_presets.len().hash(&mut h);
    if let PresetSelectionId::Custom(cid) = target_id
        && let Some(cp) = custom_presets.iter().find(|p| p.id == *cid)
    {
        cp.name.hash(&mut h);
        cp.keys.len().hash(&mut h);
    }
    h.finish()
}

fn build_cached_preview_track(
    fingerprint: u64,
    built: &BuiltPresetResult,
    range: ResolvedTargetRange,
    bctx: PresetBuildCtx,
    stepped: bool,
    label: String,
) -> CachedPreviewTrack {
    let mut track = CameraTrack { enabled: true, keys: built.keys.clone(), ..CameraTrack::default() };
    if let Some(imp) = built.impact_shake {
        track.impact_shakes.push(imp);
    }
    track.normalize();
    let span = f64::from(range.end.saturating_sub(range.start));
    let cx = bctx.doc_size.width as f32 * 0.5;
    let cy = bctx.doc_size.height as f32 * 0.5;
    let path_steps = 20usize;
    let mut path_doc = Vec::with_capacity(path_steps + 1);
    for i in 0..=path_steps {
        let t = i as f64 / path_steps as f64;
        let sample_f = f64::from(range.start) + span * t;
        let sp = eval_track_preview_pose(&track, sample_f, bctx.fps, stepped);
        path_doc.push([cx + sp.x, cy + sp.y]);
    }
    CachedPreviewTrack { fingerprint, track, path_doc, label }
}

fn interp_to_json(i: CameraInterp) -> Value {
    match i {
        CameraInterp::Hold => json!("hold"),
        CameraInterp::Linear => json!("linear"),
        CameraInterp::EaseIn => json!("easeIn"),
        CameraInterp::EaseOut => json!("easeOut"),
        CameraInterp::EaseInOut => json!("easeInOut"),
        CameraInterp::Bezier { cp1, cp2 } => json!({ "bezier": { "cp1": cp1, "cp2": cp2 } }),
    }
}

fn build_apply_payload(built: &BuiltPresetResult, range: ResolvedTargetRange, replace_range: bool, camera_id: Option<u64>) -> Value {
    let keys_json: Vec<Value> = built
        .keys
        .iter()
        .map(|k| {
            json!({
                "frame": k.frame,
                "x": k.x,
                "y": k.y,
                "zoom": k.zoom,
                "rotation": k.rotation,
                "interp": interp_to_json(k.interp),
                "breakdown": k.breakdown,
            })
        })
        .collect();
    let mut obj = serde_json::Map::new();
    if let Some(cid) = camera_id {
        obj.insert("cameraId".into(), json!(cid));
    }
    obj.insert("startFrame".into(), json!(range.start));
    obj.insert("endFrame".into(), json!(range.end));
    obj.insert("replaceRange".into(), json!(replace_range));
    obj.insert("enableCamera".into(), json!(true));
    obj.insert("keys".into(), Value::Array(keys_json));
    if let Some(imp) = built.impact_shake {
        obj.insert(
            "impactShake".into(),
            json!({
                "startFrame": imp.start_frame,
                "durationFrames": imp.duration_frames,
                "intensity": imp.intensity,
                "decay": imp.decay,
                "seed": imp.seed,
            }),
        );
    }
    Value::Object(obj)
}

#[cfg(not(target_arch = "wasm32"))]
fn custom_presets_file_path() -> Option<std::path::PathBuf> {
    if let Some(dir) = std::env::var_os("PHOTOCRAFT_CONFIG_DIR").filter(|s| !s.is_empty()) {
        return Some(std::path::PathBuf::from(dir).join("camera_presets.json"));
    }
    #[cfg(target_os = "windows")]
    let base = std::env::var_os("APPDATA").map(std::path::PathBuf::from);
    #[cfg(target_os = "macos")]
    let base = std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join("Library").join("Application Support"));
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    let base = std::env::var_os("XDG_CONFIG_HOME")
        .filter(|s| !s.is_empty())
        .map(std::path::PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".config")));
    base.map(|b| b.join("PhotoCraft").join("camera_presets.json"))
}

fn load_custom_presets_once(ui_state: &mut CameraPresetsUiState) {
    if ui_state.custom_loaded {
        return;
    }
    ui_state.custom_loaded = true;
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(path) = custom_presets_file_path()
        && let Ok(raw) = std::fs::read_to_string(path)
        && let Ok(mut loaded) = serde_json::from_str::<Vec<CustomCameraPreset>>(&raw)
    {
        loaded.truncate(MAX_CUSTOM_PRESETS);
        if ui_state.custom_presets.is_empty() {
            ui_state.custom_presets = loaded;
        }
    }
}

fn save_custom_presets_disk(presets: &[CustomCameraPreset]) {
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(path) = custom_presets_file_path() {
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(text) = serde_json::to_string_pretty(presets) {
            let _ = std::fs::write(path, text);
        }
    }
    #[cfg(target_arch = "wasm32")]
    let _ = presets;
}

fn capture_custom_preset_from_track(track: &CameraTrack, range: ResolvedTargetRange, fps: f32, name: String, next_id: u64) -> CustomCameraPreset {
    let start_pose = track.eval_base_at(range.start as usize, fps);
    let base_z = start_pose.zoom.max(MIN_CAMERA_ZOOM);
    let span = (range.end.saturating_sub(range.start) as f32).max(1.0);
    let mut keys: Vec<CustomCameraPresetKey> = track
        .keys
        .iter()
        .filter(|k| (range.start..=range.end).contains(&k.frame))
        .map(|k| CustomCameraPresetKey {
            t: if range.end > range.start { ((k.frame - range.start) as f32 / span).clamp(0.0, 1.0) } else { 0.0 },
            dx: k.x - start_pose.x,
            dy: k.y - start_pose.y,
            zoom_ratio: (k.zoom / base_z).clamp(MIN_CAMERA_ZOOM, MAX_CAMERA_ZOOM),
            drot: k.rotation - start_pose.rotation,
            interp: k.interp,
        })
        .collect();
    if keys.is_empty() {
        let end_pose = track.eval_base_at(range.end as usize, fps);
        keys.push(CustomCameraPresetKey { t: 0.0, dx: 0.0, dy: 0.0, zoom_ratio: 1.0, drot: 0.0, interp: CameraInterp::EaseInOut });
        if range.end > range.start {
            keys.push(CustomCameraPresetKey {
                t: 1.0,
                dx: end_pose.x - start_pose.x,
                dy: end_pose.y - start_pose.y,
                zoom_ratio: (end_pose.zoom / base_z).clamp(MIN_CAMERA_ZOOM, MAX_CAMERA_ZOOM),
                drot: end_pose.rotation - start_pose.rotation,
                interp: CameraInterp::Linear,
            });
        }
    }
    CustomCameraPreset { id: next_id, name, keys }
}

/// Saves the camera motion inside `[start_frame..=end_frame]` into `ui_state.custom_presets`
/// and configures the panel's Custom range fields to match.
pub(crate) fn save_clip_preset_for_range(
    ui_state: &mut CameraPresetsUiState,
    doc: &Document,
    fps: f32,
    start_frame: u32,
    end_frame: u32,
    label: &str,
) {
    load_custom_presets_once(ui_state);
    let (s, e) = (start_frame.min(end_frame), start_frame.max(end_frame));
    ui_state.range_mode = RangeTargetMode::Custom;
    ui_state.custom_from_1 = s.saturating_add(1);
    ui_state.custom_to_1 = e.saturating_add(1);
    if ui_state.custom_presets.len() >= MAX_CUSTOM_PRESETS {
        return;
    }
    let default_cam = CameraTrack::default();
    let track = crate::canvas::camera_overlay::active_camera_for_edit(doc).unwrap_or(&default_cam);
    let next_id = ui_state.custom_presets.iter().map(|p| p.id).max().unwrap_or(0).saturating_add(1);
    let trimmed = label.trim();
    let name = if trimmed.is_empty() { format!("Custom Move {next_id}") } else { format!("{trimmed} (F{}..F{})", s + 1, e + 1) };
    let range = ResolvedTargetRange { start: s, end: e, source_label: "Custom" };
    let preset = capture_custom_preset_from_track(track, range, fps, name, next_id);
    ui_state.custom_presets.push(preset);
    ui_state.category = PresetCategory::Custom;
    save_custom_presets_disk(&ui_state.custom_presets);
}

#[derive(Default)]
struct PresetPanelCollect {
    apply_target: Option<PresetSelectionId>,
    select_target: Option<PresetSelectionId>,
    hovered_target: Option<PresetSelectionId>,
    stop_preview: bool,
    save_custom: bool,
    delete_custom_id: Option<u64>,
}

fn draw_range_section(ui: &mut egui::Ui, t: &Tokens, ui_state: &mut CameraPresetsUiState, duration: u32) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(3.0, 3.0);
        for mode in RangeTargetMode::ALL {
            let active = ui_state.range_mode == mode;
            let btn = egui::Button::new(RichText::new(tl!(mode.label())).size(10.5).color(if active { t.accent_text } else { t.text }))
                .fill(if active { t.accent_soft } else { t.field })
                .stroke(Stroke::new(1.0, if active { t.accent } else { t.field_border }))
                .corner_radius(CornerRadius::from(t.radius_sm));
            let resp = ui.add(btn);
            let acc = format!("Target Range {}", mode.label());
            resp.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Button, true, acc.clone()));
            if resp.clicked() {
                ui_state.range_mode = mode;
            }
        }
    });
    if ui_state.range_mode == RangeTargetMode::FromPlayhead || ui_state.range_mode == RangeTargetMode::AutoSelection {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(3.0, 3.0);
            ui.label(RichText::new(tl!("Len:")).size(10.5).color(t.text_dim));
            for len in [6u32, 12, 24, 48] {
                let active = ui_state.playhead_len == len;
                let btn = egui::Button::new(RichText::new(format!("{len}f")).size(10.0).color(if active { t.accent_text } else { t.text }))
                    .fill(if active { t.accent_soft } else { t.field })
                    .stroke(Stroke::new(1.0, if active { t.accent } else { t.field_border }))
                    .corner_radius(CornerRadius::from(t.radius_sm));
                if ui.add(btn).clicked() {
                    ui_state.playhead_len = len;
                }
            }
            ui.add(egui::DragValue::new(&mut ui_state.playhead_len).range(1..=10_000).suffix("f").speed(0.5));
        });
    } else if ui_state.range_mode == RangeTargetMode::Custom {
        let max_1 = duration.max(1);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
            ui.label(RichText::new(tl!("From F")).size(10.5).color(t.text_dim));
            ui.add(egui::DragValue::new(&mut ui_state.custom_from_1).range(1..=max_1).speed(0.5));
            ui.label(RichText::new(tl!("To F")).size(10.5).color(t.text_dim));
            ui.add(egui::DragValue::new(&mut ui_state.custom_to_1).range(1..=max_1).speed(0.5));
        });
    }
}

fn draw_build_options_section(ui: &mut egui::Ui, t: &Tokens, ui_state: &mut CameraPresetsUiState) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
        ui.label(RichText::new(tl!("Strength")).size(10.5).color(t.text_dim));
        ui.add(
            egui::DragValue::new(&mut ui_state.options.strength)
                .range(0.25..=2.0)
                .speed(0.02)
                .fixed_decimals(2)
                .suffix("x"),
        );
        let origin_lbl = tl!(ui_state.options.origin.label());
        if ui
            .add(
                egui::Button::new(RichText::new(origin_lbl).size(10.0))
                    .fill(t.field)
                    .stroke(Stroke::new(1.0, t.field_border))
                    .corner_radius(CornerRadius::from(t.radius_sm)),
            )
            .on_hover_text(tl!("Toggle Origin: From Current pose vs From Neutral"))
            .clicked()
        {
            ui_state.options.origin = match ui_state.options.origin {
                PresetOriginMode::FromCurrent => PresetOriginMode::FromNeutral,
                PresetOriginMode::FromNeutral => PresetOriginMode::FromCurrent,
            };
        }
        let end_lbl = tl!(ui_state.options.ending.label());
        if ui
            .add(
                egui::Button::new(RichText::new(end_lbl).size(10.0))
                    .fill(if ui_state.options.ending == PresetEndingMode::Return { t.accent_soft } else { t.field })
                    .stroke(Stroke::new(1.0, if ui_state.options.ending == PresetEndingMode::Return { t.accent } else { t.field_border }))
                    .corner_radius(CornerRadius::from(t.radius_sm)),
            )
            .on_hover_text(tl!("Toggle Ending: Stay at end pose vs Return smoothly to start"))
            .clicked()
        {
            ui_state.options.ending = match ui_state.options.ending {
                PresetEndingMode::Stay => PresetEndingMode::Return,
                PresetEndingMode::Return => PresetEndingMode::Stay,
            };
        }
    });

    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
        craft_ui::ComboBox::from_id_salt(egui::Id::unique("cam-presets-easing"))
            .selected_text(format!("{}: {}", tl!("Ease"), tl!(ui_state.options.easing.label())))
            .width(106.0)
            .show_ui(ui, |ui| {
                for e in PresetEasingMode::ALL {
                    ui.selectable_value(&mut ui_state.options.easing, e, tl!(e.label()));
                }
            });
        craft_ui::ComboBox::from_id_salt(egui::Id::unique("cam-presets-step"))
            .selected_text(format!("{}: {}", tl!("Step"), tl!(ui_state.options.step_mode.label())))
            .width(106.0)
            .show_ui(ui, |ui| {
                for s in PresetStepMode::ALL {
                    ui.selectable_value(&mut ui_state.options.step_mode, s, tl!(s.label()));
                }
            });
    });

    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(6.0, 2.0);
        ui.checkbox(&mut ui_state.options.replace_in_range, RichText::new(tl!("Replace")).size(10.5))
            .on_hover_text(tl!("Replace existing camera keyframes inside target range"));
        ui.checkbox(&mut ui_state.instant_apply, RichText::new(tl!("Instant")).size(10.5))
            .on_hover_text(tl!("Single-click applies immediately (off: single-click previews, double-click applies)"));
        ui.checkbox(&mut ui_state.lens_preview, RichText::new(tl!("Lens Preview")).size(10.5))
            .on_hover_text(tl!("Preview inside camera lens even when Look Through Camera is off"));
    });
}

fn draw_search_and_categories(ui: &mut egui::Ui, t: &Tokens, ui_state: &mut CameraPresetsUiState) {
    ui.horizontal(|ui| {
        let lbl_id = ui.label(RichText::new(tl!("Find")).size(10.5).color(t.text_dim)).id;
        let w = (ui.available_width() - 24.0).max(80.0);
        let te = ui
            .add_sized(
                vec2(w, 20.0),
                egui::TextEdit::singleline(&mut ui_state.search).hint_text(tl!("Filter presets...")),
            )
            .labelled_by(lbl_id);
        if te.has_focus() {
            crate::panels::timeline_camera_graph::mark_camera_rename_active(ui.ctx());
            if ui.ctx().input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape)) {
                te.surrender_focus();
            }
        }
        if !ui_state.search.is_empty() && crate::icons::button_with_icon_size(ui, "x", 20.0, 12.0, false, tl!("Clear preset search")).clicked() {
            ui_state.search.clear();
        }
    });
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(3.0, 3.0);
        for cat in PresetCategory::ALL {
            let active = ui_state.category == cat;
            let btn = egui::Button::new(RichText::new(tl!(cat.label())).size(10.0).color(if active { t.accent_text } else { t.text }))
                .fill(if active { t.accent_soft } else { t.field })
                .stroke(Stroke::new(1.0, if active { t.accent } else { t.field_border }))
                .corner_radius(CornerRadius::from(t.radius_sm));
            let resp = ui.add(btn);
            let acc = format!("Preset Category {}", cat.label());
            resp.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Button, true, acc.clone()));
            if resp.clicked() {
                ui_state.category = cat;
            }
        }
    });
}

fn draw_action_bar(ui: &mut egui::Ui, t: &Tokens, ui_state: &CameraPresetsUiState, preview_active: bool, out: &mut PresetPanelCollect) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
        let has_sel = ui_state.selected_preset.is_some();
        let apply_btn = egui::Button::new(RichText::new(tl!("Apply")).size(11.0).color(if has_sel { t.primary_text } else { t.text_dim }))
            .fill(if has_sel { t.accent } else { t.field })
            .stroke(Stroke::new(1.0, if has_sel { t.accent } else { t.field_border }))
            .corner_radius(CornerRadius::from(t.radius_sm));
        let apply_resp = ui.add_enabled(has_sel, apply_btn);
        apply_resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, has_sel, tl!("Apply Selected Camera Preset")));
        if apply_resp.clicked() {
            out.apply_target = ui_state.selected_preset.clone();
        }
        if preview_active {
            let stop_btn = egui::Button::new(RichText::new(tl!("Stop Preview")).size(10.5).color(t.warning))
                .fill(t.card)
                .stroke(Stroke::new(1.0, t.warning))
                .corner_radius(CornerRadius::from(t.radius_sm));
            let stop_resp = ui.add(stop_btn);
            stop_resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, tl!("Stop Camera Preset Preview")));
            if stop_resp.clicked() {
                out.stop_preview = true;
            }
        }
    });
}

fn draw_save_custom_section(ui: &mut egui::Ui, t: &Tokens, ui_state: &mut CameraPresetsUiState, out: &mut PresetPanelCollect) {
    ui.horizontal(|ui| {
        let lbl_id = ui.label(RichText::new(tl!("Save")).size(10.5).color(t.text_dim)).id;
        let w = (ui.available_width() - 56.0).max(72.0);
        let te = ui
            .add_sized(
                vec2(w, 20.0),
                egui::TextEdit::singleline(&mut ui_state.save_name).hint_text(tl!("Custom preset name")),
            )
            .labelled_by(lbl_id);
        if te.has_focus() {
            crate::panels::timeline_camera_graph::mark_camera_rename_active(ui.ctx());
            if ui.ctx().input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape)) {
                te.surrender_focus();
            }
        }
        let can_save = ui_state.custom_presets.len() < MAX_CUSTOM_PRESETS;
        let btn = egui::Button::new(RichText::new(tl!("+ Save")).size(10.0).color(if can_save { t.text } else { t.text_dim }))
            .fill(t.field)
            .stroke(Stroke::new(1.0, t.field_border))
            .corner_radius(CornerRadius::from(t.radius_sm));
        let save_resp = ui.add_enabled(can_save, btn).on_hover_text(tl!("Save current camera range as a reusable Custom Preset"));
        save_resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, can_save, tl!("Save Custom Camera Preset")));
        if save_resp.clicked() {
            out.save_custom = true;
        }
    });
}

struct CardItem<'a> {
    id: PresetSelectionId,
    title: &'a str,
    subtitle: &'a str,
    tooltip: String,
    custom_delete_id: Option<u64>,
}

fn draw_preset_card(ui: &mut egui::Ui, t: &Tokens, card: &CardItem<'_>, card_w: f32, selected: bool, instant_apply: bool, out: &mut PresetPanelCollect) {
    let card_h = 40.0;
    let (rect, resp) = ui.allocate_exact_size(vec2(card_w, card_h), Sense::click());
    let (fill, stroke) = if selected {
        (t.accent_soft, Stroke::new(1.2, t.accent))
    } else if resp.hovered() {
        (t.hover, Stroke::new(1.0, t.accent_border))
    } else {
        (t.field, Stroke::new(1.0, t.field_border))
    };
    ui.painter().rect_filled(rect, CornerRadius::from(t.radius_sm), fill);
    ui.painter().rect_stroke(rect, CornerRadius::from(t.radius_sm), stroke, StrokeKind::Inside);

    let text_right = if card.custom_delete_id.is_some() { rect.right() - 22.0 } else { rect.right() - 6.0 };
    let clip_rect = Rect::from_min_max(pos2(rect.left() + 6.0, rect.top() + 3.0), pos2(text_right.max(rect.left() + 12.0), rect.bottom() - 3.0));
    let clipped = ui.painter().with_clip_rect(clip_rect);
    clipped.text(
        pos2(clip_rect.left(), clip_rect.top() + 1.0),
        egui::Align2::LEFT_TOP,
        card.title,
        crate::theme::semibold(10.5),
        if selected { t.accent_text } else { t.text },
    );
    clipped.text(
        pos2(clip_rect.left(), clip_rect.bottom() - 1.0),
        egui::Align2::LEFT_BOTTOM,
        card.subtitle,
        egui::FontId::proportional(9.5),
        t.text_dim,
    );

    let mut del_clicked = false;
    if let Some(cid) = card.custom_delete_id {
        let del_rect = Rect::from_min_size(pos2(rect.right() - 20.0, rect.center().y - 8.0), vec2(16.0, 16.0));
        let del_resp = ui.interact(del_rect, ui.scope_id().with(("del-custom", cid)), Sense::click());
        let del_tint = if del_resp.hovered() { t.danger } else { t.text_dim };
        crate::icons::paint(ui, del_rect, "trash", 11.0, del_tint);
        let del_label = format!("Delete Custom Preset {}", card.title);
        del_resp.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Button, true, del_label.clone()));
        if del_resp.on_hover_text(tl!("Delete custom preset")).clicked() {
            out.delete_custom_id = Some(cid);
            del_clicked = true;
        }
    }

    let access_name = format!("Camera Preset {}", card.title);
    resp.widget_info(move || egui::WidgetInfo::labeled(egui::Role::Button, true, access_name.clone()));
    let resp = resp.on_hover_text(card.tooltip.as_str());
    if resp.hovered() && !del_clicked {
        out.hovered_target = Some(card.id.clone());
    }
    if !del_clicked && resp.double_clicked() {
        out.select_target = Some(card.id.clone());
        out.apply_target = Some(card.id.clone());
    } else if !del_clicked && resp.clicked() {
        out.select_target = Some(card.id.clone());
        if instant_apply {
            out.apply_target = Some(card.id.clone());
        }
    }
}

fn collect_visible_cards<'a>(ui_state: &'a CameraPresetsUiState) -> Vec<CardItem<'a>> {
    let q = ui_state.search.trim().to_ascii_lowercase();
    let matches_q = |name: &str, desc: &str| q.is_empty() || name.to_ascii_lowercase().contains(&q) || desc.to_ascii_lowercase().contains(&q);
    let mut items = Vec::new();
    if ui_state.category != PresetCategory::Custom {
        for def in BUILTIN_PRESETS {
            if (ui_state.category == PresetCategory::All || ui_state.category == def.category) && matches_q(def.name, def.desc) {
                items.push(CardItem {
                    id: PresetSelectionId::BuiltIn(def.id.to_owned()),
                    title: def.name,
                    subtitle: def.short,
                    tooltip: format!("{}\n{}", def.name, def.desc),
                    custom_delete_id: None,
                });
            }
        }
    }
    if ui_state.category == PresetCategory::All || ui_state.category == PresetCategory::Custom {
        for cp in &ui_state.custom_presets {
            if matches_q(&cp.name, "custom") {
                items.push(CardItem {
                    id: PresetSelectionId::Custom(cp.id),
                    title: cp.name.as_str(),
                    subtitle: "Custom",
                    tooltip: format!("{} ({} keys)", cp.name, cp.keys.len()),
                    custom_delete_id: Some(cp.id),
                });
            }
        }
    }
    items
}

fn draw_presets_grid(ui: &mut egui::Ui, t: &Tokens, ui_state: &CameraPresetsUiState, out: &mut PresetPanelCollect) {
    let cards = collect_visible_cards(ui_state);
    let avail_w = ui.available_width().max(120.0);
    let cols = if avail_w < 320.0 {
        1usize
    } else if avail_w < 520.0 {
        2usize
    } else {
        3usize
    };
    let gap = 4.0;
    let scroll_w = (avail_w - 10.0).max(100.0);
    let card_w = ((scroll_w - gap * (cols.saturating_sub(1) as f32)) / cols as f32).max(96.0);

    egui::ScrollArea::vertical()
        .id_salt(egui::Id::unique("cam-presets-grid-scroll"))
        .min_scrolled_height(96.0)
        .auto_shrink([false, false])
        .show(ui, |ui| {
            if cards.is_empty() {
                ui.weak(tl!("No matching camera presets."));
                return;
            }
            for row in cards.chunks(cols) {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = gap;
                    for card in row {
                        let is_sel = ui_state.selected_preset.as_ref() == Some(&card.id);
                        draw_preset_card(ui, t, card, card_w, is_sel, ui_state.instant_apply, out);
                    }
                });
                ui.add_space(gap);
            }
        });
}

fn build_for_selection(
    sel: &PresetSelectionId,
    custom_presets: &[CustomCameraPreset],
    bctx: PresetBuildCtx,
    opts: &PresetBuildOptions,
) -> Option<(BuiltPresetResult, String)> {
    match sel {
        PresetSelectionId::BuiltIn(id) => {
            let label = BUILTIN_PRESETS.iter().find(|d| d.id == id).map_or_else(|| id.clone(), |d| d.name.to_owned());
            let built = build_builtin_preset(id, bctx, opts);
            Some((built, label))
        }
        PresetSelectionId::Custom(cid) => {
            let cp = custom_presets.iter().find(|p| p.id == *cid)?;
            let built = build_custom_preset(cp, bctx, opts);
            Some((built, cp.name.clone()))
        }
    }
}

fn update_live_preview_state(
    app: &mut PhotocraftApp,
    ctx: &egui::Context,
    bctx: PresetBuildCtx,
    range: ResolvedTargetRange,
    camera_id: u64,
    hovered: Option<PresetSelectionId>,
) {
    if app.ui.timeline.playing {
        app.ui.timeline.camera_preset_preview = None;
        return;
    }
    let active_target = hovered.or_else(|| app.ui.timeline.camera_presets_ui.selected_preset.clone());
    let Some(target_id) = active_target else {
        app.ui.timeline.camera_preset_preview = None;
        app.ui.timeline.camera_presets_ui.last_preview_key = None;
        return;
    };
    let now = ctx.input(|i| i.time);
    let ui_state = &mut app.ui.timeline.camera_presets_ui;
    if ui_state.last_preview_key.as_ref() != Some(&target_id) {
        ui_state.last_preview_key = Some(target_id.clone());
        ui_state.preview_start_time = now;
    }
    let elapsed = (now - ui_state.preview_start_time).max(0.0);
    let cyc = elapsed % PREVIEW_CYCLE_SEC;
    let phase = (cyc / PREVIEW_MOTION_SEC).clamp(0.0, 1.0);
    let stepped = ui_state.options.step_mode.resolved_step(bctx.timeline_step) > 1 || ui_state.options.easing == PresetEasingMode::Hold;
    let lens_preview = ui_state.lens_preview;
    let fp = preview_cache_fingerprint(&target_id, range, &ui_state.options, bctx, &ui_state.custom_presets);

    let cache_hit = ui_state.preview_cache.as_ref().is_some_and(|c| c.fingerprint == fp);
    if !cache_hit {
        let Some((built, label)) = build_for_selection(&target_id, &ui_state.custom_presets, bctx, &ui_state.options) else {
            ui_state.preview_cache = None;
            app.ui.timeline.camera_preset_preview = None;
            return;
        };
        ui_state.preview_cache = Some(build_cached_preview_track(fp, &built, range, bctx, stepped, label));
    }

    let Some(cached) = ui_state.preview_cache.as_ref() else {
        app.ui.timeline.camera_preset_preview = None;
        return;
    };
    let span = f64::from(range.end.saturating_sub(range.start));
    let f_cont = f64::from(range.start) + span * phase;
    let pose = eval_track_preview_pose(&cached.track, f_cont, bctx.fps, stepped);

    if cache_hit
        && let Some(prev) = app.ui.timeline.camera_preset_preview.as_mut()
        && prev.camera_id == camera_id
        && prev.lens_preview == lens_preview
        && prev.label == cached.label
    {
        prev.pose = pose;
    } else {
        app.ui.timeline.camera_preset_preview = Some(CameraPresetPreview {
            camera_id,
            pose,
            path_doc: cached.path_doc.clone(),
            lens_preview,
            label: cached.label.clone(),
        });
    }
    ctx.request_repaint_after(Duration::from_millis(PREVIEW_REPAINT_MS));
}

fn handle_collected_actions(
    app: &mut PhotocraftApp,
    doc: &Document,
    bctx: PresetBuildCtx,
    range: ResolvedTargetRange,
    cam_id_opt: Option<u64>,
    out: PresetPanelCollect,
) {
    if out.stop_preview {
        app.ui.timeline.camera_preset_preview = None;
        app.ui.timeline.camera_presets_ui.selected_preset = None;
        app.ui.timeline.camera_presets_ui.last_preview_key = None;
    }
    if let Some(sel) = out.select_target {
        app.ui.timeline.camera_presets_ui.selected_preset = Some(sel);
    }
    if let Some(del_id) = out.delete_custom_id {
        app.ui.timeline.camera_presets_ui.custom_presets.retain(|p| p.id != del_id);
        if app.ui.timeline.camera_presets_ui.selected_preset == Some(PresetSelectionId::Custom(del_id)) {
            app.ui.timeline.camera_presets_ui.selected_preset = None;
            app.ui.timeline.camera_preset_preview = None;
        }
        save_custom_presets_disk(&app.ui.timeline.camera_presets_ui.custom_presets);
    }
    if out.save_custom && app.ui.timeline.camera_presets_ui.custom_presets.len() < MAX_CUSTOM_PRESETS {
        let default_cam = CameraTrack::default();
        let track = crate::canvas::camera_overlay::active_camera_for_edit(doc).unwrap_or(&default_cam);
        let next_id = app.ui.timeline.camera_presets_ui.custom_presets.iter().map(|p| p.id).max().unwrap_or(0).saturating_add(1);
        let raw_name = app.ui.timeline.camera_presets_ui.save_name.trim().to_owned();
        let name = if raw_name.is_empty() { format!("Custom Move {next_id}") } else { raw_name };
        let preset = capture_custom_preset_from_track(track, range, bctx.fps, name, next_id);
        app.ui.timeline.camera_presets_ui.custom_presets.push(preset);
        app.ui.timeline.camera_presets_ui.save_name.clear();
        save_custom_presets_disk(&app.ui.timeline.camera_presets_ui.custom_presets);
    }
    if let Some(apply_id) = out.apply_target {
        let opts = app.ui.timeline.camera_presets_ui.options.clone();
        let custom_copy = app.ui.timeline.camera_presets_ui.custom_presets.clone();
        if let Some((built, _)) = build_for_selection(&apply_id, &custom_copy, bctx, &opts) {
            let payload = build_apply_payload(&built, range, opts.replace_in_range, cam_id_opt);
            if let Err(err) = app.run("animation.camera.applyPreset", payload) {
                app.ui.status = err;
                app.ui.status_error = true;
            }
        }
    }
}

/// Dockable / floating body for the independent `Camera Presets` panel.
pub fn camera_presets_panel_body(app: &mut PhotocraftApp, ui: &mut egui::Ui) {
    load_custom_presets_once(&mut app.ui.timeline.camera_presets_ui);
    let Some((doc, tl)) = app.session.active().and_then(|st| Some((st.doc.clone(), st.doc.timeline.clone()?))) else {
        app.ui.timeline.camera_preset_preview = None;
        ui.weak(tl!("Create a timeline to use Camera Presets."));
        return;
    };
    let t = Tokens::get(ui.ctx());
    let range = resolve_target_range(&app.ui.timeline.camera_presets_ui, &tl, &app.ui.timeline.selection);
    let active_cam = crate::canvas::camera_overlay::active_camera_for_edit(&doc);
    let cam_id_opt = active_cam.map(|c| c.id.0);
    let start_pose = active_cam.map_or_else(CameraPose::default, |c| c.eval_base_at(range.start as usize, tl.fps));
    let bctx = PresetBuildCtx {
        start_frame: range.start,
        end_frame: range.end,
        doc_size: doc.size,
        current_start_pose: start_pose,
        fps: tl.fps,
        timeline_step: tl.step,
    };
    let preview_active = app.ui.timeline.camera_preset_preview.is_some();

    let mut out = PresetPanelCollect::default();
    egui::Frame::NONE.inner_margin(egui::Margin::same(6)).show(ui, |ui| {
        ui.spacing_mut().item_spacing.y = 3.0;
        ui.label(RichText::new(range.badge_text()).size(10.0).monospace().color(t.accent_text));
        draw_action_bar(ui, &t, &app.ui.timeline.camera_presets_ui, preview_active, &mut out);
        egui::CollapsingHeader::new(RichText::new(tl!("Range & Build Options")).size(10.5))
            .id_salt(egui::Id::unique("cam-presets-range-opts-collapse"))
            .default_open(false)
            .show(ui, |ui| {
                draw_range_section(ui, &t, &mut app.ui.timeline.camera_presets_ui, tl.duration as u32);
                ui.add_space(2.0);
                draw_build_options_section(ui, &t, &mut app.ui.timeline.camera_presets_ui);
            });
        egui::CollapsingHeader::new(RichText::new(tl!("Save Custom")).size(10.5))
            .id_salt(egui::Id::unique("cam-presets-save-custom-collapse"))
            .default_open(false)
            .show(ui, |ui| {
                draw_save_custom_section(ui, &t, &mut app.ui.timeline.camera_presets_ui, &mut out);
            });
        ui.separator();
        draw_search_and_categories(ui, &t, &mut app.ui.timeline.camera_presets_ui);
        ui.separator();
        draw_presets_grid(ui, &t, &app.ui.timeline.camera_presets_ui, &mut out);
    });

    let hovered = out.hovered_target.clone();
    let ctx = ui.ctx().clone();
    handle_collected_actions(app, &doc, bctx, range, cam_id_opt, out);
    update_live_preview_state(app, &ctx, bctx, range, cam_id_opt.unwrap_or(0), hovered);
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui_kittest::Harness;

    #[test]
    fn presets_catalog_math_respects_range_return_and_step_modes() {
        let size = photocraft_geom::Size::new(1920, 1080);
        let start_pose = CameraPose { x: 40.0, y: -20.0, zoom: 1.2, rotation: 5.0 };

        // 1. Every built-in preset must produce finite, bounded keys across Stay and Return modes.
        let range_ctx = PresetBuildCtx {
            start_frame: 10,
            end_frame: 34,
            doc_size: size,
            current_start_pose: start_pose,
            fps: 24.0,
            timeline_step: 2,
        };
        for def in BUILTIN_PRESETS {
            for ending in [PresetEndingMode::Stay, PresetEndingMode::Return] {
                let opts = PresetBuildOptions { ending, ..PresetBuildOptions::default() };
                let built = build_builtin_preset(def.id, range_ctx, &opts);
                assert!(!built.keys.is_empty(), "empty keys for {}", def.id);
                for k in &built.keys {
                    assert!((10..=34).contains(&k.frame), "frame out of range for {}", def.id);
                    assert!(k.x.is_finite() && (-MAX_CAMERA_OFFSET..=MAX_CAMERA_OFFSET).contains(&k.x));
                    assert!(k.y.is_finite() && (-MAX_CAMERA_OFFSET..=MAX_CAMERA_OFFSET).contains(&k.y));
                    assert!(k.zoom.is_finite() && (MIN_CAMERA_ZOOM..=MAX_CAMERA_ZOOM).contains(&k.zoom));
                    assert!(k.rotation.is_finite() && (-MAX_CAMERA_ROTATION..=MAX_CAMERA_ROTATION).contains(&k.rotation));
                }
            }
        }

        // 2. Framing: 1-frame range -> 1 key; multi-frame range -> Hold key at start + settle key at end.
        let one_ctx = PresetBuildCtx {
            start_frame: 5,
            end_frame: 5,
            doc_size: size,
            current_start_pose: CameraPose::default(),
            fps: 24.0,
            timeline_step: 1,
        };
        let one_f = build_builtin_preset("framing.closeup", one_ctx, &PresetBuildOptions::default());
        assert_eq!(one_f.keys.len(), 1);
        assert_eq!(one_f.keys[0].frame, 5);
        assert!((one_f.keys[0].zoom - 1.85).abs() < 1e-3);

        let multi_ctx = PresetBuildCtx { end_frame: 20, ..one_ctx };
        let multi_f = build_builtin_preset("framing.closeup", multi_ctx, &PresetBuildOptions::default());
        assert_eq!(multi_f.keys.len(), 2);
        assert_eq!(multi_f.keys[0].interp, CameraInterp::Hold);
        assert_eq!(multi_f.keys[1].frame, 20);

        // 3. Return mode on Pan Right must peak mid-range and return to start_pose at end.
        let ret_opts = PresetBuildOptions { ending: PresetEndingMode::Return, ..PresetBuildOptions::default() };
        let ret_ctx = PresetBuildCtx {
            start_frame: 0,
            end_frame: 24,
            doc_size: size,
            current_start_pose: start_pose,
            fps: 24.0,
            timeline_step: 1,
        };
        let ret = build_builtin_preset("pan.right", ret_ctx, &ret_opts);
        assert!((ret.keys.first().unwrap().x - start_pose.x).abs() < 1e-3);
        assert!((ret.keys.last().unwrap().x - start_pose.x).abs() < 1e-3);
        assert!(ret.keys.iter().any(|k| k.x > start_pose.x + 100.0));

        // 4. On-2s stepped mode produces Hold keys spaced every 2 frames.
        let step_opts = PresetBuildOptions { step_mode: PresetStepMode::On2s, ..PresetBuildOptions::default() };
        let step_ctx = PresetBuildCtx {
            start_frame: 4,
            end_frame: 14,
            doc_size: size,
            current_start_pose: CameraPose::default(),
            fps: 24.0,
            timeline_step: 1,
        };
        let stepped = build_builtin_preset("zoom.fast_in", step_ctx, &step_opts);
        let frames: Vec<u32> = stepped.keys.iter().map(|k| k.frame).collect();
        assert_eq!(frames, vec![4, 6, 8, 10, 12, 14]);
        assert!(stepped.keys.iter().all(|k| k.interp == CameraInterp::Hold));

        // 5. Impact Hit produces both zoom keys and a synchronized ImpactShake.
        let imp_ctx = PresetBuildCtx {
            start_frame: 10,
            end_frame: 30,
            doc_size: size,
            current_start_pose: CameraPose::default(),
            fps: 24.0,
            timeline_step: 1,
        };
        let impact = build_builtin_preset("action.impact_hit", imp_ctx, &PresetBuildOptions::default());
        let imp = impact.impact_shake.expect("Impact Hit must emit ImpactShake");
        assert!((10..=30).contains(&imp.start_frame));
        assert!(imp.duration_frames >= 4 && imp.intensity > 0.0);
    }

    #[test]
    fn mirror_for_return_inverts_easing_and_bezier_handles() {
        let bez = CameraInterp::Bezier { cp1: [0.85, 0.05], cp2: [0.15, 0.90] };
        let forward = vec![
            RelSample::new(0.0, 0.0, 0.0, 1.0, 0.0, CameraInterp::EaseIn),
            RelSample::new(0.4, 0.1, 0.0, 1.2, 0.0, bez),
            RelSample::new(0.8, 0.2, 0.0, 1.5, 0.0, CameraInterp::EaseOut),
            RelSample::new(1.0, 0.3, 0.0, 1.8, 0.0, CameraInterp::Linear),
        ];
        let mirrored = mirror_for_return(forward);
        assert_eq!(mirrored.len(), 7);
        // Forward segments keep original interps.
        assert_eq!(mirrored[0].interp, CameraInterp::EaseIn);
        assert_eq!(mirrored[1].interp, bez);
        assert_eq!(mirrored[2].interp, CameraInterp::EaseOut);
        // Return segment samples[3] -> samples[2] inverts samples[2].interp (EaseOut -> EaseIn).
        assert!((mirrored[3].t - 0.5).abs() < 1e-5);
        assert_eq!(mirrored[3].interp, CameraInterp::EaseIn);
        // Return segment samples[2] -> samples[1] inverts samples[1].interp (Bezier).
        assert!((mirrored[4].t - 0.6).abs() < 1e-5);
        match mirrored[4].interp {
            CameraInterp::Bezier { cp1, cp2 } => {
                assert!((cp1[0] - 0.85).abs() < 1e-4 && (cp1[1] - 0.10).abs() < 1e-4);
                assert!((cp2[0] - 0.15).abs() < 1e-4 && (cp2[1] - 0.95).abs() < 1e-4);
            }
            other => panic!("expected mirrored Bezier, got {other:?}"),
        }
        // Return segment samples[1] -> samples[0] inverts samples[0].interp (EaseIn -> EaseOut).
        assert!((mirrored[5].t - 0.8).abs() < 1e-5);
        assert_eq!(mirrored[5].interp, CameraInterp::EaseOut);
        assert!((mirrored[6].t - 1.0).abs() < 1e-5);

        // Verify custom preset return mode applies the same inversion.
        let custom = CustomCameraPreset {
            id: 1,
            name: "Custom Bez".into(),
            keys: vec![
                CustomCameraPresetKey { t: 0.0, dx: 0.0, dy: 0.0, zoom_ratio: 1.0, drot: 0.0, interp: CameraInterp::EaseIn },
                CustomCameraPresetKey { t: 0.5, dx: 50.0, dy: 0.0, zoom_ratio: 1.3, drot: 0.0, interp: bez },
                CustomCameraPresetKey { t: 1.0, dx: 100.0, dy: 0.0, zoom_ratio: 1.6, drot: 0.0, interp: CameraInterp::Linear },
            ],
        };
        let bctx = PresetBuildCtx {
            start_frame: 0,
            end_frame: 20,
            doc_size: photocraft_geom::Size::new(640, 360),
            current_start_pose: CameraPose::default(),
            fps: 24.0,
            timeline_step: 1,
        };
        let built = build_custom_preset(&custom, bctx, &PresetBuildOptions { ending: PresetEndingMode::Return, ..PresetBuildOptions::default() });
        assert_eq!(built.keys.len(), 5);
        assert_eq!(built.keys[0].interp, CameraInterp::EaseIn);
        assert_eq!(built.keys[1].interp, bez);
        match built.keys[2].interp {
            CameraInterp::Bezier { cp1, cp2 } => {
                assert!((cp1[0] - 0.85).abs() < 1e-4 && (cp1[1] - 0.10).abs() < 1e-4);
                assert!((cp2[0] - 0.15).abs() < 1e-4 && (cp2[1] - 0.95).abs() < 1e-4);
            }
            other => panic!("expected mirrored custom Bezier, got {other:?}"),
        }
        assert_eq!(built.keys[3].interp, CameraInterp::EaseOut);
    }

    #[test]
    fn camera_presets_panel_registers_in_docking_and_opens_standalone() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        app.run("file.new", json!({"width": 320, "height": 180})).unwrap();
        app.run("timeline.create", json!({"duration": 48, "fps": 24.0})).unwrap();

        let open_res = crate::panel_docking::command(&mut app, "window.panel.cameraPresets", &json!({"show": true}))
            .expect("window.panel.cameraPresets must be registered");
        assert!(open_res.is_ok(), "opening failed: {open_res:?}");
        assert_eq!(crate::panel_docking::checked(&app, "window.panel.cameraPresets"), Some(true));
        assert!(app.ui.panels.camera_presets);
        let ws = app.ui.docking.as_ref().expect("docking workspace materialized");
        assert!(crate::panel_docking::valid_workspace(ws));
        assert_eq!(ws.layout.panels().into_iter().filter(|id| id.as_str() == "cameraPresets").count(), 1);

        // Render cleanly at narrow & short 220x260px dimensions without panicking.
        let mut h = Harness::builder()
            .with_size(vec2(220.0, 260.0))
            .build_ui_state(
                |ui, app: &mut PhotocraftApp| {
                    if !ui.ctx().fonts(|f| f.families().contains(&egui::FontFamily::Name("medium".into()))) {
                        return;
                    }
                    camera_presets_panel_body(app, ui);
                },
                app,
            );
        PhotocraftApp::setup_context(&h.ctx, crate::theme::ThemeKind::ALL[0]);
        h.run_steps(2);

        let app = h.state_mut();
        let close_res = crate::panel_docking::command(app, "window.panel.cameraPresets", &json!({"show": false}))
            .expect("close command must be registered");
        assert!(close_res.is_ok());
        assert_eq!(crate::panel_docking::checked(app, "window.panel.cameraPresets"), Some(false));
        assert!(!app.ui.panels.camera_presets);
        assert!(crate::panel_docking::valid_workspace(app.ui.docking.as_ref().unwrap()));
    }
}
