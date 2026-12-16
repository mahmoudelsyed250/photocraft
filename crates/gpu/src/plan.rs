//! Planner: walks the layer tree into a linear list of GPU passes over abstract buffer slots.
//!
//! The structure mirrors `photocraft_compose::composite_stack` / `composite_layer` /
//! `composite_atop` one to one, so both backends share Photoshop semantics (pass-through vs
//! isolated groups, clipping, masks, opacity × fill, adjustments, layer effects). Every pass
//! reads slots and writes a fresh slot; slots are recycled as soon as nothing refers to them.
//!
//! Layer effects follow `photocraft_compose::effects::composite_with_effects`: the layer's
//! effect maps (shadow / glow / satin / bevel coverage, stroke bands) are built once per layer
//! state by [`crate::fx`] and sampled here; exterior effects paint into a copy of the backdrop,
//! the layer at fill opacity takes the interior effects, and the two merge with the layer's mode
//! (or the layer merges first and the effects paint over it: `effects::premerges_layer`) and
//! opacity. Effect passes are clipped to the layer's effect region and the result is copied
//! back into the backdrop in place, so a small text layer costs only its own pixels.

use photocraft_color::BlendMode;
use photocraft_compose::adjust::{self, Transfer};
use photocraft_compose::effects::has_effects;
use photocraft_doc::adjust::{ToneSpace, lut3d_len};
use photocraft_doc::{Adjustment, Document, Effect, Fill, FxPaint, GlobalLight, Glow, Gradient, Layer, LayerContent, LayerId, Pattern, StrokePosition};
use photocraft_geom::Rect;
use photocraft_raster::Surface;

use crate::bounds;

mod lower;
mod planner;
mod types;

#[cfg(test)]
use lower::check_gradient_stops;
pub use lower::{adjustment_on_gpu, adjustment_program, mode_index, stroke_widths};
use planner::Planner;
#[cfg(test)]
use planner::blend_if_params;
pub use planner::{
    F_ADD_DIFF, F_ATOP, F_BLEND_IF, F_CHANNELS, F_FIRST, F_GATE, F_HDR, F_KNOCKOUT, F_LAB, F_LAYER_SHAPE, F_NO_LAYER, F_OUTLINE, F_QUANT, F_REL, F_STROKE_OUT,
    F_TEXT_GAMMA, F_VECTOR, INIT_ALPHA, INIT_COVER, INIT_INSIDE, INIT_OPAQUE, INIT_OUTLINE, INIT_RELATIVE, INIT_SCALE, INIT_VSTROKE, SHAPE_MAP,
};
pub use types::{Checkpoint, DocCtx, FxLayer, Kernel, MapRef, MaskUse, Pass, Role, SurfaceRef, TexUse, Unsupported};

/// Index of a chunk-sized accumulator texture.
pub type Slot = u32;

#[derive(Debug)]
pub struct Plan<'a> {
    pub passes: Vec<Pass<'a>>,
    pub slots: u32,
    pub root: Slot,
    /// Effect layers in dependency order (a group's inner effect layers come first).
    pub fx: Vec<FxLayer<'a>>,
    /// Complete root stack units, where only the accumulated backdrop remains live.
    pub checkpoints: Vec<Checkpoint>,
}

/// Build the pass list for `doc`.
pub fn plan(doc: &Document) -> Result<Plan<'_>, Unsupported> {
    if doc.mode == photocraft_color::ColorMode::Multichannel {
        return Err(Unsupported("Multichannel inks (printed on the CPU)".into()));
    }
    if doc.has_active_anim_fx() {
        return Err(Unsupported("Procedural Anim FX (composited on the CPU)".into()));
    }
    if doc.has_active_anim_motion() {
        return Err(Unsupported("Layer Motion (composited on the CPU)".into()));
    }
    if doc.has_active_anim_puppet() {
        return Err(Unsupported("Animated Puppet Warp (composited on the CPU)".into()));
    }
    let mut p = Planner::new(DocCtx::of(doc));
    let root = p.clear();
    // Start at the topmost layer that hides everything beneath it (an opaque fill layer): the
    // layers below can't change the result, so they cost no passes or uploads.
    let start = doc.layers.iter().rposition(|l| photocraft_compose::occludes_below(l, doc.mode)).unwrap_or(0);
    let root = p.stack_inner(doc.layers.get(start..).unwrap_or(&doc.layers), root, Some(start))?;
    let plan = p.finish(root);
    // Every slot becomes a chunk-sized texture before the first pass runs: a compact document
    // of deeply nested isolated groups must not ask for hundreds of them.
    if plan.slots > planner::MAX_PLAN_SLOTS {
        return Err(Unsupported(format!("{} accumulator slots, more than the {} the GPU keeps (composited on the CPU)", plan.slots, planner::MAX_PLAN_SLOTS)));
    }
    Ok(plan)
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod anim_fx_tests {
    use photocraft_color::{ColorMode, PixelFormat, SampleType};
    use photocraft_doc::{AnimFxWave, Document, Layer, LayerAnimFx};
    use photocraft_geom::Size;

    use super::{Unsupported, plan};

    #[test]
    fn plan_rejects_active_anim_fx_for_cpu_fallback() {
        let mut doc = Document::new("anim-fx-gpu", Size::new(64, 64), ColorMode::Rgb, SampleType::U8);
        doc.layers.push(Layer::raster("Layer 1", PixelFormat::RGBA8));

        // Plain document without Anim FX plans on GPU.
        assert!(plan(&doc).is_ok());

        // Disabled Anim FX stays on GPU.
        doc.layers[0].anim_fx = Some(Box::new(LayerAnimFx {
            enabled: false,
            wave: AnimFxWave { enabled: true, ..Default::default() },
            ..Default::default()
        }));
        assert!(plan(&doc).is_ok());

        // Active Anim FX on a visible layer falls back to CPU.
        if let Some(fx) = doc.layers[0].anim_fx.as_deref_mut() {
            fx.enabled = true;
        }
        assert!(matches!(plan(&doc), Err(Unsupported(_))));
    }

    #[test]
    fn plan_rejects_active_anim_motion_for_cpu_fallback() {
        use photocraft_doc::{AnimChannelId, CameraInterp, LayerMotion, ScalarKey};

        let mut doc = Document::new("anim-motion-gpu", Size::new(64, 64), ColorMode::Rgb, SampleType::U8);
        doc.layers.push(Layer::raster("Layer 1", PixelFormat::RGBA8));

        // Plain document without LayerMotion plans on GPU.
        assert!(plan(&doc).is_ok());

        // Disabled LayerMotion stays on GPU.
        let mut motion = LayerMotion { enabled: false, ..Default::default() };
        motion.set_key(AnimChannelId::PosX, ScalarKey { frame: 0, value: 12.0, interp: CameraInterp::Linear, breakdown: false });
        doc.layers[0].anim_motion = Some(Box::new(motion));
        assert!(plan(&doc).is_ok());

        // Active LayerMotion on a visible layer falls back to CPU.
        if let Some(m) = doc.layers[0].anim_motion.as_deref_mut() {
            m.enabled = true;
        }
        assert!(matches!(plan(&doc), Err(Unsupported(_))));
    }

    #[test]
    fn plan_rejects_active_anim_puppet_for_cpu_fallback() {
        use photocraft_doc::LayerPuppet;

        let mut doc = Document::new("anim-puppet-gpu", Size::new(64, 64), ColorMode::Rgb, SampleType::U8);
        doc.layers.push(Layer::raster("Layer 1", PixelFormat::RGBA8));

        // Plain document without LayerPuppet plans on GPU.
        assert!(plan(&doc).is_ok());

        // Disabled LayerPuppet stays on GPU.
        let mut puppet = LayerPuppet { enabled: false, ..Default::default() };
        let _ = puppet.add_pin([16.0, 16.0], None);
        doc.layers[0].anim_puppet = Some(Box::new(puppet));
        assert!(plan(&doc).is_ok());

        // Active LayerPuppet falls back to CPU.
        if let Some(p) = doc.layers[0].anim_puppet.as_deref_mut() {
            p.enabled = true;
        }
        assert!(matches!(plan(&doc), Err(Unsupported(_))));
    }
}
