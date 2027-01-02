//! Non-destructive animated Puppet Warp evaluation and solver caching for the CPU compositor.
//!
//! Evaluates [`photocraft_doc::LayerPuppet`] before procedural Anim FX, `LayerMotion` affine
//! transforms, Layer Effects, and 2.5D Multiplane projection. Reuses a bounded global LRU cache of
//! [`photocraft_algo::puppet::PuppetSolver`] (mesh + banded Cholesky factorization) keyed by
//! copy-on-write tile pointers and rest pin configuration, plus per-[`Ctx`] pre-tiling buffers for
//! bit-exact tile independence.

use std::collections::HashMap;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};

use photocraft_algo::puppet::{
    ITERATIONS, PuppetDensity, PuppetMode, PuppetPinRigOpt, PuppetRigSolverOpts, PuppetSolver, build_mesh, render, render_mask,
};
use photocraft_algo::transform::Interp;
use photocraft_doc::{AnimPuppetDensity, AnimPuppetMode, Layer};
use photocraft_geom::Rect;
use photocraft_raster::{Surface, Tile};

use crate::ctx::Ctx;

/// Maximum number of prepared ARAP solvers retained in the global LRU cache.
const MAX_PUPPET_SOLVER_CACHE: usize = 32;

/// Default memory budget (`128 MiB`) for the global cross-render `PreparedPuppet` LRU cache.
pub const DEFAULT_PUPPET_RESULT_CACHE_BYTES: usize = 128 * 1024 * 1024;

/// Maximum bounding-box area (16 MP) allowed for a deformed animated puppet result before falling
/// back gracefully to a no-op so hostile pin offsets never OOM.
pub(crate) const MAX_ANIM_PUPPET_PIXELS: f64 = 16_777_216.0;

/// Solved per-frame Puppet Warp mesh shared by CPU rasterization and GPU triangle rendering.
#[derive(Clone, Debug)]
pub struct SolvedPuppetMesh {
    pub rest_bounds: Rect,
    pub rest_verts: Vec<[f64; 2]>,
    pub deformed_verts: Vec<[f64; 2]>,
    pub tris: Vec<[usize; 3]>,
    pub draw_order: Vec<usize>,
}

/// Prepared per-frame puppet deformation result shared across all render tiles in [`Ctx`].
pub(crate) struct PreparedPuppet {
    pub(crate) surface: Surface,
    pub(crate) mask: Option<Surface>,
    pub(crate) bounds: Rect,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct PuppetSolverKey {
    surface_fp: u64,
    bounds: [i32; 4],
    rest_hash: u64,
}

struct PuppetSolverEntry {
    solver: Arc<PuppetSolver>,
    tick: u64,
    _pins: Vec<Weak<Tile>>,
}

struct PuppetSolverCache {
    entries: HashMap<PuppetSolverKey, PuppetSolverEntry>,
    tick: u64,
    #[cfg(test)]
    hits: u64,
    #[cfg(test)]
    misses: u64,
}

impl PuppetSolverCache {
    fn new() -> Self {
        Self {
            entries: HashMap::new(),
            tick: 0,
            #[cfg(test)]
            hits: 0,
            #[cfg(test)]
            misses: 0,
        }
    }

    fn get(&mut self, key: PuppetSolverKey) -> Option<Arc<PuppetSolver>> {
        self.tick = self.tick.saturating_add(1);
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.tick = self.tick;
            #[cfg(test)]
            {
                self.hits = self.hits.saturating_add(1);
            }
            return Some(Arc::clone(&entry.solver));
        }
        #[cfg(test)]
        {
            self.misses = self.misses.saturating_add(1);
        }
        None
    }

    fn insert(&mut self, key: PuppetSolverKey, solver: Arc<PuppetSolver>, pins: Vec<Weak<Tile>>) {
        if !self.entries.contains_key(&key) {
            while self.entries.len() >= MAX_PUPPET_SOLVER_CACHE {
                let Some(victim) = self.entries.iter().min_by_key(|(_, e)| e.tick).map(|(&k, _)| k) else {
                    break;
                };
                self.entries.remove(&victim);
            }
        }
        self.tick = self.tick.saturating_add(1);
        self.entries.insert(key, PuppetSolverEntry { solver, tick: self.tick, _pins: pins });
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.tick = 0;
        #[cfg(test)]
        {
            self.hits = 0;
            self.misses = 0;
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct PuppetResultKey {
    surface_fp: u64,
    mask_fp: u64,
    rest_bounds: [i32; 4],
    rest_hash: u64,
    evaluated_pins_hash: u64,
}

struct PuppetResultEntry {
    prepared: Arc<PreparedPuppet>,
    bytes: usize,
    tick: u64,
    _pins: Vec<Weak<Tile>>,
}

struct PuppetResultCache {
    entries: HashMap<PuppetResultKey, PuppetResultEntry>,
    total_bytes: usize,
    tick: u64,
    #[cfg(test)]
    hits: u64,
    #[cfg(test)]
    misses: u64,
}

impl PuppetResultCache {
    fn new() -> Self {
        Self {
            entries: HashMap::new(),
            total_bytes: 0,
            tick: 0,
            #[cfg(test)]
            hits: 0,
            #[cfg(test)]
            misses: 0,
        }
    }

    fn get(&mut self, key: PuppetResultKey) -> Option<Arc<PreparedPuppet>> {
        self.tick = self.tick.saturating_add(1);
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.tick = self.tick;
            #[cfg(test)]
            {
                self.hits = self.hits.saturating_add(1);
            }
            return Some(Arc::clone(&entry.prepared));
        }
        #[cfg(test)]
        {
            self.misses = self.misses.saturating_add(1);
        }
        None
    }

    fn insert(&mut self, key: PuppetResultKey, prepared: Arc<PreparedPuppet>, bytes: usize, pins: Vec<Weak<Tile>>) {
        if bytes > DEFAULT_PUPPET_RESULT_CACHE_BYTES {
            return;
        }
        if let Some(prev) = self.entries.remove(&key) {
            self.total_bytes = self.total_bytes.saturating_sub(prev.bytes);
        }
        while self.total_bytes.saturating_add(bytes) > DEFAULT_PUPPET_RESULT_CACHE_BYTES {
            let Some(victim) = self.entries.iter().min_by_key(|(_, e)| e.tick).map(|(&k, _)| k) else {
                break;
            };
            if let Some(evicted) = self.entries.remove(&victim) {
                self.total_bytes = self.total_bytes.saturating_sub(evicted.bytes);
            }
        }
        self.tick = self.tick.saturating_add(1);
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        self.entries.insert(key, PuppetResultEntry { prepared, bytes, tick: self.tick, _pins: pins });
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.total_bytes = 0;
        self.tick = 0;
        #[cfg(test)]
        {
            self.hits = 0;
            self.misses = 0;
        }
    }
}

fn solver_cache() -> &'static Mutex<PuppetSolverCache> {
    static CACHE: OnceLock<Mutex<PuppetSolverCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(PuppetSolverCache::new()))
}

fn result_cache() -> &'static Mutex<PuppetResultCache> {
    static CACHE: OnceLock<Mutex<PuppetResultCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(PuppetResultCache::new()))
}

fn prepared_puppet_bytes(p: &PreparedPuppet) -> usize {
    let surf_bytes = photocraft_raster::stored_tiles_bytes(p.surface.tile_count() as u64, &p.surface.format());
    let mask_bytes = p.mask.as_ref().map_or(0, |m| photocraft_raster::stored_tiles_bytes(m.tile_count() as u64, &m.format()));
    usize::try_from(surf_bytes.saturating_add(mask_bytes)).unwrap_or(usize::MAX)
}

/// Drops every cached Puppet Warp mesh, Cholesky solver, and deformed result.
pub fn purge_puppet_cache() {
    solver_cache().lock().unwrap_or_else(PoisonError::into_inner).clear();
    result_cache().lock().unwrap_or_else(PoisonError::into_inner).clear();
}

#[cfg(test)]
pub(crate) fn puppet_cache_stats() -> (u64, u64) {
    let c = solver_cache().lock().unwrap_or_else(PoisonError::into_inner);
    (c.hits, c.misses)
}

#[cfg(test)]
pub(crate) fn puppet_result_cache_stats() -> (u64, u64) {
    let c = result_cache().lock().unwrap_or_else(PoisonError::into_inner);
    (c.hits, c.misses)
}

#[cfg(test)]
pub(crate) fn puppet_test_guard() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(())).lock().unwrap_or_else(PoisonError::into_inner)
}

fn algo_mode(mode: AnimPuppetMode) -> PuppetMode {
    match mode {
        AnimPuppetMode::Rigid => PuppetMode::Rigid,
        AnimPuppetMode::Normal => PuppetMode::Normal,
        AnimPuppetMode::Distort => PuppetMode::Distort,
    }
}

fn algo_density(density: AnimPuppetDensity) -> PuppetDensity {
    match density {
        AnimPuppetDensity::Fewer => PuppetDensity::Fewer,
        AnimPuppetDensity::Normal => PuppetDensity::Normal,
        AnimPuppetDensity::More => PuppetDensity::More,
    }
}

fn surface_fingerprint_and_pins(s: &Surface) -> (u64, Vec<Weak<Tile>>, bool) {
    let mut h = DefaultHasher::new();
    s.format().hash(&mut h);
    for sample in s.default_pixel() {
        sample.to_bits().hash(&mut h);
    }
    let mut pins = Vec::with_capacity(s.tile_count());
    let mut readable = true;
    let tiles = s.tiles().fold(s.tile_count() as u64, |acc, (c, t)| {
        readable &= t.scratch_health().is_ok();
        pins.push(Arc::downgrade(t));
        let mut x = (Arc::as_ptr(t) as usize as u64) ^ ((c.tx as u64) << 40) ^ ((c.ty as u32 as u64) << 8);
        x = x.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        acc.wrapping_add(x ^ (x >> 29))
    });
    tiles.hash(&mut h);
    (h.finish(), pins, readable)
}

struct SolvedPuppetCore {
    solver: Arc<PuppetSolver>,
    deformed: Vec<[f64; 2]>,
    order: Vec<usize>,
}

#[allow(clippy::too_many_arguments)]
fn solve_puppet_core(
    puppet: &photocraft_doc::LayerPuppet,
    src: &Surface,
    rest_bounds: Rect,
    evaluated: &[photocraft_doc::puppet::EvaluatedPuppetPin],
    surface_fp: u64,
    solver_pins: Vec<Weak<Tile>>,
    surface_readable: bool,
    rest_hash: u64,
) -> Option<SolvedPuppetCore> {
    let pin_src: Vec<[f64; 2]> = evaluated.iter().map(|p| p.src).collect();
    let pin_dst: Vec<[f64; 2]> = evaluated.iter().map(|p| p.dst).collect();
    let pin_rot: Vec<Option<f64>> = evaluated.iter().map(|p| p.rotate).collect();
    let fixed_rot: Vec<bool> = puppet.pins.iter().map(|p| p.fixed_rotate || p.keep_world_angle).collect();
    let pin_depths: Vec<i32> = evaluated.iter().map(|p| p.depth).collect();

    let rest_bounds_arr = [rest_bounds.x0, rest_bounds.y0, rest_bounds.x1, rest_bounds.y1];
    let key = PuppetSolverKey { surface_fp, bounds: rest_bounds_arr, rest_hash };

    let solver = {
        let cached = solver_cache().lock().unwrap_or_else(PoisonError::into_inner).get(key);
        match cached {
            Some(s) => s,
            None => {
                let generation = photocraft_raster::spill::read_error_generation();
                let exp = if puppet.expansion.is_finite() {
                    f64::from(puppet.expansion.clamp(-200.0, 200.0))
                } else {
                    f64::from(photocraft_doc::puppet::DEFAULT_PUPPET_EXPANSION_PX)
                };
                let pin_opts: Vec<PuppetPinRigOpt> = puppet
                    .pins
                    .iter()
                    .map(|p| PuppetPinRigOpt {
                        influence_radius: f64::from(p.influence_radius),
                        joint_softness: f64::from(p.joint_softness),
                        stiffness: f64::from(p.stiffness),
                    })
                    .collect();
                let rigid_bones: Vec<(usize, usize)> = puppet
                    .pins
                    .iter()
                    .enumerate()
                    .filter_map(|(ci, pin)| {
                        if !pin.rigid_bone {
                            return None;
                        }
                        let pid = pin.parent_id?;
                        let pi = puppet.pins.iter().position(|p| p.id == pid)?;
                        (pi != ci).then_some((pi, ci))
                    })
                    .collect();
                let mesh = build_mesh(src, rest_bounds, algo_density(puppet.density), exp);
                let built = Arc::new(PuppetSolver::new_with_rig(
                    mesh,
                    &pin_src,
                    &fixed_rot,
                    &PuppetRigSolverOpts { pin_opts: &pin_opts, rigid_bones: &rigid_bones },
                ));
                if surface_readable && photocraft_raster::spill::check_since(generation).is_ok() && !built.mesh.tris.is_empty() {
                    solver_cache().lock().unwrap_or_else(PoisonError::into_inner).insert(key, Arc::clone(&built), solver_pins);
                }
                built
            }
        }
    };

    if solver.mesh.tris.is_empty() {
        return None;
    }

    let (deformed, _) = solver.solve(&pin_dst, &pin_rot, algo_mode(puppet.mode), ITERATIONS, None);
    if deformed.len() != solver.mesh.verts.len() || deformed.is_empty() {
        return None;
    }

    let (mut x0, mut y0, mut x1, mut y1) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for p in &deformed {
        if !(p[0].is_finite() && p[1].is_finite()) {
            return None;
        }
        x0 = x0.min(p[0]);
        y0 = y0.min(p[1]);
        x1 = x1.max(p[0]);
        y1 = y1.max(p[1]);
    }
    let area = (x1 - x0 + 1.0) * (y1 - y0 + 1.0);
    if !area.is_finite() || area > MAX_ANIM_PUPPET_PIXELS {
        return None;
    }

    let order = solver.draw_order(&pin_depths, &pin_src);
    Some(SolvedPuppetCore { solver, deformed, order })
}

/// Solves `layer`'s animated Puppet Warp mesh at `frame` using the shared [`PuppetSolverCache`]
/// without rasterizing pixels on the CPU. Returns `None` when inactive, identity, non-surface,
/// empty, or oversized/invalid.
pub fn solve_puppet_mesh_at(layer: &Layer, frame: usize) -> Option<SolvedPuppetMesh> {
    let puppet = layer.anim_puppet.as_deref().filter(|p| p.is_active())?;
    if puppet.is_identity_at(frame) {
        return None;
    }
    let src = layer.surface()?;
    let rest_bounds = crate::bounds::content_bounds(src);
    if rest_bounds.is_empty() {
        return None;
    }
    let evaluated = puppet.eval_at(frame);
    if evaluated.is_empty() {
        return None;
    }
    let mut rest_hasher = DefaultHasher::new();
    puppet.hash_rest_config_into(&mut rest_hasher);
    let rest_hash = rest_hasher.finish();
    let (surface_fp, solver_pins, surface_readable) = surface_fingerprint_and_pins(src);
    let solved = solve_puppet_core(puppet, src, rest_bounds, &evaluated, surface_fp, solver_pins, surface_readable, rest_hash)?;
    Some(SolvedPuppetMesh {
        rest_bounds,
        rest_verts: solved.solver.mesh.verts.clone(),
        deformed_verts: solved.deformed,
        tris: solved.solver.mesh.tris.clone(),
        draw_order: solved.order,
    })
}

/// Evaluates `layer`'s active animated Puppet Warp at `frame`, returning `None` when inactive,
/// identity, non-surface-backed, empty, or oversized/invalid (graceful no-op fallback).
pub(crate) fn evaluate_layer_puppet(layer: &Layer, frame: usize) -> Option<Arc<PreparedPuppet>> {
    let puppet = layer.anim_puppet.as_deref().filter(|p| p.is_active())?;
    if puppet.is_identity_at(frame) {
        return None;
    }
    let src = layer.surface()?;
    let rest_bounds = crate::bounds::content_bounds(src);
    if rest_bounds.is_empty() {
        return None;
    }
    let evaluated = puppet.eval_at(frame);
    if evaluated.is_empty() {
        return None;
    }

    let mut rest_hasher = DefaultHasher::new();
    puppet.hash_rest_config_into(&mut rest_hasher);
    let rest_hash = rest_hasher.finish();

    let (surface_fp, solver_pins, surface_readable) = surface_fingerprint_and_pins(src);
    let mut result_pins = solver_pins.clone();
    let mut result_readable = surface_readable;
    let mask_fp = if let Some(m) = layer.mask.as_ref().filter(|m| m.enabled && m.linked) {
        let (mfp, mpins, mread) = surface_fingerprint_and_pins(&m.surface);
        result_readable &= mread;
        result_pins.extend(mpins);
        mfp
    } else {
        0
    };
    let mut eval_hasher = DefaultHasher::new();
    puppet.hash_at(frame, &mut eval_hasher);
    let evaluated_pins_hash = eval_hasher.finish();

    let draft = crate::anim_fx::is_interactive_draft();
    let rest_bounds_arr = [rest_bounds.x0, rest_bounds.y0, rest_bounds.x1, rest_bounds.y1];
    let result_key = PuppetResultKey {
        surface_fp,
        mask_fp,
        rest_bounds: rest_bounds_arr,
        rest_hash,
        evaluated_pins_hash,
    };
    if !draft
        && let Some(cached) = result_cache().lock().unwrap_or_else(PoisonError::into_inner).get(result_key)
    {
        return Some(cached);
    }

    let result_generation = photocraft_raster::spill::read_error_generation();
    let solved = solve_puppet_core(puppet, src, rest_bounds, &evaluated, surface_fp, solver_pins, surface_readable, rest_hash)?;
    let surface = render(src, rest_bounds, &solved.solver.mesh, &solved.deformed, &solved.order, Interp::Bilinear);
    let mask = layer
        .mask
        .as_ref()
        .filter(|m| m.enabled && m.linked)
        .map(|m| render_mask(&m.surface, &solved.solver.mesh, &solved.deformed, &solved.order, Interp::Bilinear));
    let bounds = surface.content_bounds();
    let prepared = Arc::new(PreparedPuppet { surface, mask, bounds });
    if !draft && result_readable && photocraft_raster::spill::check_since(result_generation).is_ok() {
        let bytes = prepared_puppet_bytes(&prepared);
        if bytes <= DEFAULT_PUPPET_RESULT_CACHE_BYTES {
            result_cache()
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .insert(result_key, Arc::clone(&prepared), bytes, result_pins);
        }
    }
    Some(prepared)
}

/// Pre-populates `cx.puppet_buffers` for `layer` once before parallel tile rendering.
pub(crate) fn prepare_layer(layer: &Layer, cx: &Ctx) {
    if !cx.layer_keys.is_in_doc(layer, cx.doc) {
        return;
    }
    let addr = std::ptr::from_ref(layer) as usize;
    if cx.puppet_buffers.lock().unwrap_or_else(PoisonError::into_inner).contains_key(&addr) {
        return;
    }
    if let Some(prepared) = evaluate_layer_puppet(layer, cx.anim_frame) {
        cx.puppet_buffers.lock().unwrap_or_else(PoisonError::into_inner).entry(addr).or_insert(prepared);
    }
}

/// Fetches the prepared puppet buffer for `layer` (caching per-`Ctx` for in-doc layers), returning
/// `None` when inactive, identity, or falling back to rest pixels.
pub(crate) fn prepared_or_eval(layer: &Layer, cx: &Ctx) -> Option<Arc<PreparedPuppet>> {
    let puppet = layer.anim_puppet.as_deref().filter(|p| p.is_active())?;
    if puppet.is_identity_at(cx.anim_frame) {
        return None;
    }
    let in_doc = cx.layer_keys.is_in_doc(layer, cx.doc);
    let addr = std::ptr::from_ref(layer) as usize;
    if in_doc {
        if let Some(cached) = cx.puppet_buffers.lock().unwrap_or_else(PoisonError::into_inner).get(&addr).cloned() {
            return Some(cached);
        }
        let prepared = evaluate_layer_puppet(layer, cx.anim_frame)?;
        let mut map = cx.puppet_buffers.lock().unwrap_or_else(PoisonError::into_inner);
        Some(Arc::clone(map.entry(addr).or_insert(prepared)))
    } else {
        evaluate_layer_puppet(layer, cx.anim_frame)
    }
}

/// Conservative document-space bounds that `layer`'s active Puppet Warp can reach at `frame`.
pub(crate) fn puppet_bounds_at(layer: &Layer, canvas: Rect, frame: usize) -> Rect {
    if !layer.has_active_anim_puppet() || layer.surface().is_none() {
        return Rect::EMPTY;
    }
    let base = crate::extents::layer_bounds(layer, canvas);
    if base.is_empty() {
        return Rect::EMPTY;
    }
    let Some(p) = layer.anim_puppet.as_deref() else {
        return Rect::EMPTY;
    };
    if p.is_identity_at(frame) {
        return base;
    }
    let (max_disp, may_rotate) = p.max_pin_displacement_at(frame);
    let diag = if may_rotate { f64::from(base.width()).hypot(f64::from(base.height())) } else { 0.0 };
    let exp = if p.expansion.is_finite() { f64::from(p.expansion.max(0.0)) } else { f64::from(photocraft_doc::puppet::DEFAULT_PUPPET_EXPANSION_PX) };
    let pad = (max_disp + exp + diag).ceil().clamp(0.0, 32_768.0) as i32 + 4;
    let inflated = base.inflate(pad);
    if layer.has_active_anim_motion() { inflated } else { inflated.intersect(&canvas) }
}

#[cfg(test)]
mod tests {
    use photocraft_color::{BlendMode, Color, ColorMode, PixelFormat, SampleType};
    use photocraft_doc::puppet::MAX_PUPPET_COORD_PX;
    use photocraft_doc::{
        AnimChannelId, AnimFxTiming, AnimFxWave, CameraInterp, CameraMultiplane, CameraTrack, Document, Effect, FxCommon, Layer, LayerAnimFx,
        LayerMotion, LayerPuppet, ScalarKey, Shadow, Timeline,
    };
    use photocraft_geom::{Rect, Size};

    use crate::camera::CameraResampleQuality;
    use crate::multiplane::{multiplane_cache_stats, multiplane_test_guard, purge_multiplane_cache, render_multiplane_frame_with_quality};
    use crate::{cmyk, native, native_lab, render_at_frame, render_tiled_at_frame, uniform};

    use super::*;

    fn bar_doc() -> Document {
        let mut doc = Document::new("puppet-bar", Size::new(128, 128), ColorMode::Rgb, SampleType::U8);
        doc.timeline = Some(Timeline::new(24, 24.0));
        let mut layer = Layer::raster("Bar", PixelFormat::RGBA8);
        if let Some(s) = layer.surface_mut() {
            s.fill_rect(Rect::new(20, 56, 108, 72), &[1.0, 0.5, 0.1, 1.0]);
        }
        doc.layers.push(layer);
        doc
    }

    #[test]
    fn animated_puppet_deforms_across_frames_is_tile_independent_and_reuses_cached_solver() {
        let _guard = puppet_test_guard();
        purge_puppet_cache();

        let mut doc = bar_doc();
        let baseline = render_at_frame(&doc, doc.bounds(), 0);

        let mut rig = LayerPuppet::default();
        let _root = rig.add_pin([28.0, 64.0], Some("Anchor".into())).expect("anchor");
        let tip = rig.add_pin([100.0, 64.0], Some("Tip".into())).expect("tip");
        if let Some(t) = rig.pin_mut(tip) {
            t.dy.set_key(ScalarKey { frame: 0, value: 0.0, interp: CameraInterp::Linear, breakdown: false }, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
            t.dy.set_key(ScalarKey { frame: 10, value: -28.0, interp: CameraInterp::Linear, breakdown: false }, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
            t.dx.set_key(ScalarKey { frame: 0, value: 0.0, interp: CameraInterp::Linear, breakdown: false }, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
            t.dx.set_key(ScalarKey { frame: 10, value: -6.0, interp: CameraInterp::Linear, breakdown: false }, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
        }
        doc.layers[0].anim_puppet = Some(Box::new(rig));

        // Frame 0 is identity pose: fast-paths with zero solver misses and matches original pixels bit-for-bit.
        let f0 = render_at_frame(&doc, doc.bounds(), 0);
        assert_eq!(f0.px, baseline.px, "identity frame 0 must match original pixels exactly");
        assert_eq!(puppet_cache_stats(), (0, 0), "identity fast-path must not build a solver");

        // Frame 10 visibly shifts deformed pixels and is bit-exact across tile sizes 16 vs 256.
        let f10_t16 = render_tiled_at_frame(&doc, doc.bounds(), 16, 10);
        let f10_t256 = render_tiled_at_frame(&doc, doc.bounds(), 256, 10);
        assert_eq!(f10_t16.px, f10_t256.px, "puppet warp must be bit-exact between tile=16 and tile=256");

        // Verify tip pixels moved upward toward (94, 36) and left old tip (100, 64) transparent.
        assert!(baseline.get(94, 36)[3] < 0.01, "rest pose is transparent at lifted tip");
        assert!(f10_t256.get(94, 36)[3] > 0.75, "frame 10 deformed bar reaches lifted tip (94, 36)");
        assert!(f10_t256.get(100, 64)[3] < 0.2, "frame 10 vacates old tip position (100, 64)");
        assert!(f10_t256.get(28, 64)[3] > 0.9, "anchored pin stays opaque at rest position");

        // Evaluating F2..=F10 hits PuppetSolverCache with 0 extra misses after the first solve.
        purge_puppet_cache();
        let _ = render_at_frame(&doc, doc.bounds(), 2);
        let (h_first, m_first) = puppet_cache_stats();
        assert_eq!((h_first, m_first), (0, 1), "first non-identity frame builds solver once");
        for f in 3..=10 {
            let _ = render_at_frame(&doc, doc.bounds(), f);
        }
        let (h_after, m_after) = puppet_cache_stats();
        assert_eq!(m_after, 1, "subsequent frames F3..=F10 must incur zero extra solver misses");
        assert_eq!(h_after, 8, "every subsequent frame F3..=F10 must hit the cached solver");

        // Hostile 1e6 pin offset falls back gracefully without panicking.
        let mut hostile_doc = doc.clone();
        if let Some(t) = hostile_doc.layers[0].anim_puppet.as_deref_mut().and_then(|p| p.pin_mut(tip)) {
            t.dx.keys.push(ScalarKey { frame: 15, value: 1_000_000.0, interp: CameraInterp::Hold, breakdown: false });
        }
        let hostile_out = render_at_frame(&hostile_doc, hostile_doc.bounds(), 15);
        assert_eq!(hostile_out.px, baseline.px, "oversized deformed bbox must fall back gracefully to rest pixels");
    }

    #[test]
    fn animated_puppet_composes_before_anim_fx_layer_motion_and_drop_shadow_and_works_in_multiplane() {
        let _pguard = puppet_test_guard();
        let _mguard = multiplane_test_guard();
        purge_puppet_cache();
        purge_multiplane_cache();

        let mut doc = bar_doc();
        let mut rig = LayerPuppet::default();
        let _root = rig.add_pin([28.0, 64.0], Some("Root".into())).expect("root");
        let tip = rig.add_pin([100.0, 64.0], Some("Tip".into())).expect("tip");
        if let Some(t) = rig.pin_mut(tip) {
            t.dy.set_key(ScalarKey { frame: 0, value: 0.0, interp: CameraInterp::Hold, breakdown: false }, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
            t.dy.set_key(ScalarKey { frame: 4, value: -24.0, interp: CameraInterp::Hold, breakdown: false }, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
            t.dy.set_key(ScalarKey { frame: 8, value: 24.0, interp: CameraInterp::Hold, breakdown: false }, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
        }
        doc.layers[0].anim_puppet = Some(Box::new(rig));

        // Add Wave Anim FX + LayerMotion + Drop Shadow.
        doc.layers[0].anim_fx = Some(Box::new(LayerAnimFx {
            enabled: true,
            timing: AnimFxTiming { speed: 0.0, phase_offset: 0.25, seamless_loop: false, ..Default::default() },
            wave: AnimFxWave { enabled: true, amplitude_px: 3.0, wavelength_px: 40.0, frequency_hz: 1.0, ..Default::default() },
            ..Default::default()
        }));
        let mut motion = LayerMotion::default();
        motion.set_key(AnimChannelId::PosX, ScalarKey { frame: 0, value: 0.0, interp: CameraInterp::Hold, breakdown: false });
        motion.set_key(AnimChannelId::PosX, ScalarKey { frame: 4, value: 8.0, interp: CameraInterp::Hold, breakdown: false });
        doc.layers[0].anim_motion = Some(Box::new(motion));
        doc.layers[0].effects.enabled = true;
        doc.layers[0].effects.items.push(Effect::DropShadow(Shadow {
            common: FxCommon { enabled: true, blend: BlendMode::Normal, opacity: 1.0 },
            color: Color::BLACK,
            angle: 135.0,
            use_global_light: false,
            distance: 6.0,
            spread: 0.0,
            size: 2.0,
            contour: Default::default(),
            anti_alias: false,
            noise: 0.0,
            knocks_out: true,
        }));

        let f0 = render_at_frame(&doc, doc.bounds(), 0);
        let f4 = render_at_frame(&doc, doc.bounds(), 4);
        let f8 = render_at_frame(&doc, doc.bounds(), 8);
        assert_ne!(f0.px, f4.px, "puppet + wave + motion + shadow must change between F0 and F4");
        assert_ne!(f4.px, f8.px, "moving puppet pin at F8 must update deformed pixels and drop shadow");

        // Multiplane cache hits on held puppet frames (F4 -> F5) and invalidates when pins move (F8).
        doc.layers[0].anim_fx = None;
        doc.layers[0].anim_motion = None;
        let cam = CameraTrack {
            multiplane: CameraMultiplane { enabled: true, ..CameraMultiplane::default() },
            ..CameraTrack::default()
        };
        purge_multiplane_cache();
        let mp4 = render_multiplane_frame_with_quality(&doc, &cam, 4, 24.0, 128, 128, CameraResampleQuality::Bilinear);
        let (h4, m4) = multiplane_cache_stats();
        let mp5 = render_multiplane_frame_with_quality(&doc, &cam, 5, 24.0, 128, 128, CameraResampleQuality::Bilinear);
        let (h5, m5) = multiplane_cache_stats();
        assert_eq!(m5, m4, "held puppet frame F5 must incur zero extra MultiplaneCache misses");
        assert!(h5 > h4, "held puppet frame F5 must hit MultiplaneCache");
        assert_eq!(mp4.px, mp5.px, "held puppet frames F4 and F5 must produce identical multiplane pixels");

        let mp8 = render_multiplane_frame_with_quality(&doc, &cam, 8, 24.0, 128, 128, CameraResampleQuality::Bilinear);
        let (_, m8) = multiplane_cache_stats();
        assert!(m8 > m5, "moved puppet pin at F8 must invalidate MultiplaneCache");
        assert_ne!(mp4.px, mp8.px, "moved puppet pin at F8 must produce different multiplane output");

        // Uniform fast-path defers when anim_puppet is active and resumes when disabled.
        let mut uniform_doc = bar_doc();
        uniform_doc.layers[0].anim_puppet = doc.layers[0].anim_puppet.clone();
        assert!(uniform::UniformAreas::new(&uniform_doc).is_none(), "UniformAreas must defer for active anim_puppet");
        if let Some(p) = uniform_doc.layers[0].anim_puppet.as_deref_mut() {
            p.enabled = false;
        }
        assert!(uniform::UniformAreas::new(&uniform_doc).is_some(), "UniformAreas resumes when anim_puppet is disabled");

        // CMYK native/ink/split paths defer when anim_puppet is active and resume when disabled.
        let mut cmyk_doc = Document::new("cmyk-puppet", Size::new(64, 64), ColorMode::Cmyk, SampleType::U8);
        let mut cmyk_layer = Layer::raster("Ink", PixelFormat::CMYKA8);
        cmyk_layer.anim_puppet = doc.layers[0].anim_puppet.clone();
        cmyk_doc.layers.push(cmyk_layer);
        assert!(!cmyk::supports(&cmyk_doc));
        assert!(!cmyk::split::supports(&cmyk_doc));
        assert!(native::InkStack::new(&cmyk_doc).is_none());
        if let Some(p) = cmyk_doc.layers[0].anim_puppet.as_deref_mut() {
            p.enabled = false;
        }
        assert!(cmyk::supports(&cmyk_doc));
        assert!(cmyk::split::supports(&cmyk_doc));
        assert!(native::InkStack::new(&cmyk_doc).is_some());

        // Lab native path defers when anim_puppet is active and resumes when disabled.
        let mut lab_doc = Document::new("lab-puppet", Size::new(64, 64), ColorMode::Lab, SampleType::U8);
        let mut lab_layer = Layer::raster("Lab", PixelFormat::new(ColorMode::Lab, SampleType::U8, true));
        lab_layer.anim_puppet = doc.layers[0].anim_puppet.clone();
        lab_doc.layers.push(lab_layer);
        assert!(native_lab::LabStack::new(&lab_doc).is_none());
        if let Some(p) = lab_doc.layers[0].anim_puppet.as_deref_mut() {
            p.enabled = false;
        }
        assert!(native_lab::LabStack::new(&lab_doc).is_some());

        purge_multiplane_cache();
        purge_puppet_cache();
    }

    #[test]
    fn puppet_result_cache_reuses_deformed_surface_across_renders_and_invalidates_on_pin_edit() {
        let _guard = puppet_test_guard();
        purge_puppet_cache();

        let mut doc = bar_doc();
        let mut rig = LayerPuppet::default();
        let _root = rig.add_pin([28.0, 64.0], Some("Anchor".into())).expect("anchor");
        let tip = rig.add_pin([100.0, 64.0], Some("Tip".into())).expect("tip");
        if let Some(t) = rig.pin_mut(tip) {
            t.dy.set_key(ScalarKey { frame: 0, value: 0.0, interp: CameraInterp::Linear, breakdown: false }, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
            t.dy.set_key(ScalarKey { frame: 4, value: -20.0, interp: CameraInterp::Linear, breakdown: false }, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
        }
        doc.layers[0].anim_puppet = Some(Box::new(rig));

        let f4_first = render_at_frame(&doc, doc.bounds(), 4);
        assert_eq!(puppet_result_cache_stats(), (0, 1), "first render of frame 4 must miss PuppetResultCache once");

        // Second separate render at frame 4 simulates another parallel background redraw block.
        let f4_second = render_at_frame(&doc, doc.bounds(), 4);
        assert_eq!(f4_first.px, f4_second.px);
        let (hits, misses) = puppet_result_cache_stats();
        assert_eq!((hits, misses), (1, 1), "second render of frame 4 must hit PuppetResultCache with zero extra misses");

        // Moving the pin key at frame 4 must invalidate PuppetResultCache and change output pixels.
        if let Some(t) = doc.layers[0].anim_puppet.as_deref_mut().and_then(|p| p.pin_mut(tip)) {
            t.dy.set_key(ScalarKey { frame: 4, value: 24.0, interp: CameraInterp::Linear, breakdown: false }, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
        }
        let f4_edited = render_at_frame(&doc, doc.bounds(), 4);
        let (hits_after, misses_after) = puppet_result_cache_stats();
        assert_eq!(misses_after, misses + 1, "moving a pin key must cause a new PuppetResultCache miss");
        assert_eq!(hits_after, hits);
        assert_ne!(f4_first.px, f4_edited.px, "moving a pin key must produce different deformed pixels");

        purge_puppet_cache();
    }

    #[test]
    fn puppet_result_cache_skips_interactive_draft_while_keeping_solver_cache() {
        let _guard = puppet_test_guard();
        purge_puppet_cache();

        let mut doc = bar_doc();
        let mut rig = LayerPuppet::default();
        let _root = rig.add_pin([28.0, 64.0], Some("Anchor".into())).expect("anchor");
        let tip = rig.add_pin([100.0, 64.0], Some("Tip".into())).expect("tip");
        if let Some(t) = rig.pin_mut(tip) {
            t.dy.set_key(ScalarKey { frame: 0, value: 0.0, interp: CameraInterp::Linear, breakdown: false }, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
            t.dy.set_key(ScalarKey { frame: 8, value: -24.0, interp: CameraInterp::Linear, breakdown: false }, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
        }
        doc.layers[0].anim_puppet = Some(Box::new(rig));

        {
            let _draft = crate::anim_fx::InteractiveDraftGuard::enter();
            let _ = render_at_frame(&doc, doc.bounds(), 4);
            assert_eq!(puppet_result_cache_stats(), (0, 0), "interactive draft must bypass PuppetResultCache reads/inserts");
            assert_eq!(puppet_cache_stats(), (0, 1), "interactive draft must still build and cache PuppetSolver");

            let _ = render_at_frame(&doc, doc.bounds(), 8);
            assert_eq!(puppet_result_cache_stats(), (0, 0), "second draft frame must still bypass PuppetResultCache");
            assert_eq!(puppet_cache_stats(), (1, 1), "second draft frame must hit cached PuppetSolver");
        }

        // After leaving InteractiveDraftGuard, PuppetResultCache resumes normal miss -> hit behavior.
        let _ = render_at_frame(&doc, doc.bounds(), 4);
        assert_eq!(puppet_result_cache_stats(), (0, 1));
        let _ = render_at_frame(&doc, doc.bounds(), 4);
        assert_eq!(puppet_result_cache_stats(), (1, 1));

        purge_puppet_cache();
    }

    #[test]
    fn solve_puppet_mesh_at_shares_solver_cache_and_rejects_identity_or_oversized() {
        let _guard = puppet_test_guard();
        purge_puppet_cache();

        let mut doc = bar_doc();
        let mut rig = LayerPuppet::default();
        let _root = rig.add_pin([28.0, 64.0], Some("Anchor".into())).expect("anchor");
        let tip = rig.add_pin([100.0, 64.0], Some("Tip".into())).expect("tip");
        if let Some(t) = rig.pin_mut(tip) {
            t.dy.set_key(ScalarKey { frame: 0, value: 0.0, interp: CameraInterp::Linear, breakdown: false }, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
            t.dy.set_key(ScalarKey { frame: 10, value: -24.0, interp: CameraInterp::Linear, breakdown: false }, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
        }
        doc.layers[0].anim_puppet = Some(Box::new(rig));

        // Identity frame returns None without touching PuppetSolverCache.
        assert!(solve_puppet_mesh_at(&doc.layers[0], 0).is_none());
        assert_eq!(puppet_cache_stats(), (0, 0));

        // Deformed frame returns valid mesh and populates PuppetSolverCache once.
        let solved = solve_puppet_mesh_at(&doc.layers[0], 10).expect("deformed puppet mesh");
        assert!(!solved.rest_bounds.is_empty());
        assert!(!solved.rest_verts.is_empty());
        assert_eq!(solved.rest_verts.len(), solved.deformed_verts.len());
        assert!(!solved.tris.is_empty());
        assert_eq!(solved.draw_order.len(), solved.tris.len());
        assert_eq!(puppet_cache_stats(), (0, 1));

        // Calling render_at_frame alongside solve_puppet_mesh_at hits the exact same cached solver.
        let _ = render_at_frame(&doc, doc.bounds(), 10);
        assert_eq!(puppet_cache_stats(), (1, 1), "render_at_frame must hit solver cached by solve_puppet_mesh_at");
        let _ = solve_puppet_mesh_at(&doc.layers[0], 6).expect("intermediate deformed puppet mesh");
        assert_eq!(puppet_cache_stats(), (2, 1), "subsequent solve_puppet_mesh_at must incur zero extra misses");

        // Hostile oversized pin offset returns None cleanly.
        let mut hostile_doc = doc.clone();
        if let Some(t) = hostile_doc.layers[0].anim_puppet.as_deref_mut().and_then(|p| p.pin_mut(tip)) {
            t.dx.keys.push(ScalarKey { frame: 15, value: 1_000_000.0, interp: CameraInterp::Hold, breakdown: false });
        }
        assert!(solve_puppet_mesh_at(&hostile_doc.layers[0], 15).is_none());

        purge_puppet_cache();
    }

    #[test]
    fn puppet_only_raster_deforms_over_transparent_and_opaque_backdrops() {
        let _guard = puppet_test_guard();
        purge_puppet_cache();

        let mut rig = LayerPuppet::default();
        let _root = rig.add_pin([28.0, 64.0], Some("Anchor".into())).expect("anchor");
        let tip = rig.add_pin([100.0, 64.0], Some("Tip".into())).expect("tip");
        if let Some(t) = rig.pin_mut(tip) {
            t.dy.set_key(ScalarKey { frame: 0, value: 0.0, interp: CameraInterp::Linear, breakdown: false }, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
            t.dy.set_key(ScalarKey { frame: 8, value: -26.0, interp: CameraInterp::Linear, breakdown: false }, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
        }

        // Case 1: plain Raster layer with active anim_puppet ONLY (no anim_fx, no anim_motion)
        // over a completely transparent backdrop (guards the `read_rgba_into` fast path).
        let mut transparent_doc = bar_doc();
        transparent_doc.layers[0].anim_puppet = Some(Box::new(rig.clone()));
        assert!(!transparent_doc.layers[0].has_active_anim_fx());
        assert!(!transparent_doc.layers[0].has_active_anim_motion());
        assert!(transparent_doc.layers[0].has_active_anim_puppet());

        let tr_rest = render_at_frame(&transparent_doc, transparent_doc.bounds(), 0);
        let tr_warped = render_at_frame(&transparent_doc, transparent_doc.bounds(), 8);
        assert_ne!(tr_rest.px, tr_warped.px, "puppet-only raster over transparent backdrop must deform");
        assert!(tr_warped.get(100, 38)[3] > 0.75, "lifted tip reaches (100, 38) over transparent backdrop");
        assert!(tr_warped.get(100, 64)[3] < 0.2, "old tip (100, 64) becomes transparent after warp");

        // Case 2: same puppet-only Raster layer over an opaque background layer
        // (guards the `composite_pixel_layer` fast path).
        let mut opaque_doc = bar_doc();
        let mut bg = Layer::raster("Background", PixelFormat::RGBA8);
        if let Some(s) = bg.surface_mut() {
            s.fill_rect(Rect::new(0, 0, 128, 128), &[0.1, 0.2, 0.9, 1.0]);
        }
        opaque_doc.layers[0].anim_puppet = Some(Box::new(rig.clone()));
        opaque_doc.layers.insert(0, bg);

        let op_rest = render_at_frame(&opaque_doc, opaque_doc.bounds(), 0);
        let op_warped = render_at_frame(&opaque_doc, opaque_doc.bounds(), 8);
        assert_ne!(op_rest.px, op_warped.px, "puppet-only raster over opaque background must deform");
        let lifted_px = op_warped.get(100, 38);
        assert!(lifted_px[0] > 0.75 && lifted_px[2] < 0.3, "lifted tip shows orange bar over blue background: {lifted_px:?}");
        let vacated_px = op_warped.get(100, 64);
        assert!(vacated_px[2] > 0.75 && vacated_px[0] < 0.3, "old tip reveals blue background after warp: {vacated_px:?}");

        // `occludes_below` must return false when anim_puppet is active on an opaque fill layer.
        let mut fill_layer = Layer::new(
            "OpaqueFill",
            photocraft_doc::LayerContent::Fill(photocraft_doc::Fill::Solid(Color::rgba(1.0, 0.0, 0.0, 1.0))),
        );
        assert!(crate::composite::occludes_below(&fill_layer, ColorMode::Rgb));
        fill_layer.anim_puppet = Some(Box::new(rig));
        assert!(!crate::composite::occludes_below(&fill_layer, ColorMode::Rgb));

        purge_puppet_cache();
    }
}
