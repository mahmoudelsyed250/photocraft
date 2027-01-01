//! 2.5D Multiplane, Distance-Driven Depth of Field (DoF), and Atmospheric Depth Haze CPU compositor.
//!
//! 7-layer performance architecture:
//! 1. Same-Z plane batching (consecutive root layers sharing `(z_depth, maintain_size)`).
//! 2. Frustum and near-clip culling before rendering or resampling.
//! 3. Tight document-space ROI cropping with `render_reduced` fallback above `CROP_RENDER_MAX_PIXELS`.
//! 4. 512 MiB bounded weighted-LRU per-plane pre-FX cache with automatic mipmaps and current-frame pinning.
//! 5. Premultiplied separable Gaussian DoF blur with 2x / 4x downsampled fast paths (`radius > 6px`).
//! 6. Reusable `Buffer` storage backed by `photocraft_raster::scratch`.
//! 7. Native Rayon row parallelism with clean sequential fallback on `wasm32`.

use std::collections::HashMap;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};

use photocraft_color::BlendMode;
use photocraft_doc::{
    CameraDepthPose, CameraPose, CameraTrack, Document, Group, Layer, LayerContent, LayerDepthProjection, MAX_GROUP_DEPTH, clamp_depth_z,
};
use photocraft_geom::{Affine, Point, Rect, Size};
use photocraft_raster::Tile;

use crate::Buffer;
use crate::camera::{
    CROP_RENDER_MAX_PIXELS, CameraResampleQuality, PremulGrid, clamp_px, composite_straight_over_slice, hide_ignored_layers, px_to_premul,
    sample_bicubic_premul_grid, sample_bilinear_premul_grid, unpremultiply,
};
use crate::motion::{affine_is_identity, has_descendant_motion, layer_effective_z, layer_local_affine, layer_local_pose, transform_rect_bounds};

/// Default memory cap (512 MiB) for the global 2.5D multiplane pre-FX plane cache.
pub const DEFAULT_MULTIPLANE_CACHE_BYTES: usize = 512 * 1024 * 1024;

/// Maximum per-plane full-resolution pixel count (16 MP / 4096×4096) before falling back to `render_reduced_at_frame`.
pub const GPU_PLANE_MAX_PIXELS: u64 = 16_777_216;

/// One Z-sorted depth plane extracted for GPU 2.5D Multiplane rendering.
#[derive(Clone, Debug)]
pub struct GpuDepthPlane {
    pub z_depth: f32,
    pub maintain_size: bool,
    pub blend: BlendMode,
    pub is_adjustment: bool,
    pub world_affine: Affine,
    pub motion_opacity: f32,
    pub rest_content_bounds: Rect,
    pub content_bounds: Rect,
    pub fingerprint: u64,
    pub is_static: bool,
    pub has_anim_fx_or_puppet: bool,
    pub sub_doc: Document,
}

/// Complete Z-sorted plan for GPU 2.5D Multiplane rendering (planes, shutter samples, particles).
#[derive(Clone, Debug)]
pub struct GpuMultiplanePlan {
    pub planes: Vec<GpuDepthPlane>,
    pub shutter: Vec<(CameraPose, CameraDepthPose)>,
    pub particles: Vec<crate::particles::ProjectedParticle>,
    pub has_adjustment_plane: bool,
}

const DOF_ACTIVE_EPSILON: f32 = 0.25;
const DOF_DOWNSAMPLE_2X_THRESHOLD: f32 = 6.0;
const DOF_DOWNSAMPLE_4X_THRESHOLD: f32 = 20.0;
const NEAR_ALPHA_EPSILON: f32 = 1e-5;
const STICKY_BONUS_PER_WEIGHT: u64 = 16;

#[derive(Clone, Debug)]
struct DepthPlane {
    z_depth: f32,
    maintain_size: bool,
    blend: BlendMode,
    is_adjustment: bool,
    layers: Vec<Layer>,
    content_bounds: Rect,
    rest_content_bounds: Rect,
    world_affine: Affine,
    motion_opacity: f32,
    allow_merge: bool,
    fingerprint: u64,
    is_static: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct PlaneCacheKey {
    doc_id: u64,
    fingerprint: u64,
    mip_level: u8,
    reduced_w: u32,
    reduced_h: u32,
}

struct PlaneCacheEntry {
    buf: Arc<Buffer>,
    bytes: usize,
    last_used_tick: u64,
    current_frame_tag: u64,
    sticky_weight: u32,
    _pins: Vec<Weak<Tile>>,
}

struct MultiplaneCache {
    entries: HashMap<PlaneCacheKey, PlaneCacheEntry>,
    bytes: usize,
    budget_bytes: usize,
    tick: u64,
    #[cfg(test)]
    hits: u64,
    #[cfg(test)]
    misses: u64,
}

impl MultiplaneCache {
    fn new(budget_bytes: usize) -> Self {
        Self {
            entries: HashMap::new(),
            bytes: 0,
            budget_bytes,
            tick: 0,
            #[cfg(test)]
            hits: 0,
            #[cfg(test)]
            misses: 0,
        }
    }

    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.saturating_add(1);
        self.tick
    }

    fn get(&mut self, key: PlaneCacheKey, frame_tag: u64) -> Option<Arc<Buffer>> {
        let tick = self.next_tick();
        if let Some(entry) = self.entries.get_mut(&key) {
            if entry.current_frame_tag != frame_tag {
                entry.sticky_weight = entry.sticky_weight.saturating_add(2).min(64);
                entry.current_frame_tag = frame_tag;
            }
            entry.last_used_tick = tick;
            #[cfg(test)]
            {
                self.hits = self.hits.saturating_add(1);
            }
            return Some(Arc::clone(&entry.buf));
        }
        #[cfg(test)]
        {
            self.misses = self.misses.saturating_add(1);
        }
        None
    }

    fn insert(&mut self, key: PlaneCacheKey, buf: Arc<Buffer>, frame_tag: u64, is_static: bool, pins: Vec<Weak<Tile>>) {
        let bytes = buffer_cache_bytes(&buf, pins.len());
        if bytes > self.budget_bytes {
            return;
        }
        if let Some(old) = self.entries.remove(&key) {
            self.bytes = self.bytes.saturating_sub(old.bytes);
        }
        self.evict_for_space(bytes, frame_tag);
        if self.bytes.saturating_add(bytes) > self.budget_bytes {
            return;
        }
        let tick = self.next_tick();
        let entry = PlaneCacheEntry {
            buf,
            bytes,
            last_used_tick: tick,
            current_frame_tag: frame_tag,
            sticky_weight: if is_static { 4 } else { 1 },
            _pins: pins,
        };
        self.bytes = self.bytes.saturating_add(bytes);
        self.entries.insert(key, entry);
    }

    fn evict_for_space(&mut self, needed: usize, active_frame_tag: u64) {
        while self.bytes.saturating_add(needed) > self.budget_bytes {
            let victim = self
                .entries
                .iter()
                .filter(|(_, e)| e.current_frame_tag != active_frame_tag)
                .min_by_key(|(_, e)| {
                    e.last_used_tick
                        .saturating_add(u64::from(e.sticky_weight).saturating_mul(STICKY_BONUS_PER_WEIGHT))
                })
                .map(|(k, _)| *k);
            let Some(k) = victim else {
                break;
            };
            if let Some(removed) = self.entries.remove(&k) {
                self.bytes = self.bytes.saturating_sub(removed.bytes);
            }
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.bytes = 0;
    }
}

fn buffer_cache_bytes(buf: &Buffer, pin_count: usize) -> usize {
    let px_bytes = buf.px.len().saturating_mul(std::mem::size_of::<[f32; 4]>());
    let pin_bytes = pin_count.saturating_mul(std::mem::size_of::<Tile>() + 2 * std::mem::size_of::<usize>());
    px_bytes.saturating_add(pin_bytes)
}

fn multiplane_cache() -> &'static Mutex<MultiplaneCache> {
    static CACHE: OnceLock<Mutex<MultiplaneCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(MultiplaneCache::new(DEFAULT_MULTIPLANE_CACHE_BYTES)))
}

fn next_render_tag() -> u64 {
    static TAG: AtomicU64 = AtomicU64::new(1);
    TAG.fetch_add(1, Ordering::Relaxed)
}

/// Drops every cached pre-FX 2.5D multiplane buffer.
pub fn purge_multiplane_cache() {
    let mut cache = multiplane_cache().lock().unwrap_or_else(PoisonError::into_inner);
    cache.clear();
}

/// Returns total bytes currently retained by the 2.5D multiplane pre-FX cache.
pub fn multiplane_cache_bytes() -> usize {
    multiplane_cache().lock().unwrap_or_else(PoisonError::into_inner).bytes
}

#[cfg(test)]
pub(crate) fn multiplane_cache_stats() -> (u64, u64) {
    let c = multiplane_cache().lock().unwrap_or_else(PoisonError::into_inner);
    (c.hits, c.misses)
}

#[cfg(test)]
pub(crate) fn multiplane_test_guard() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(())).lock().unwrap_or_else(PoisonError::into_inner)
}

fn canonical_z(z: f32) -> f32 {
    let c = clamp_depth_z(z);
    if c == 0.0 { 0.0 } else { c }
}

fn layer_is_time_varying(layer: &Layer, depth: usize) -> bool {
    if depth > photocraft_doc::MAX_GROUP_DEPTH {
        return true;
    }
    if layer.video.is_some()
        || layer.has_active_anim_fx()
        || layer.has_active_anim_motion()
        || layer.has_active_anim_puppet()
        || layer.track_matte.is_some_and(|tm| tm.is_active())
    {
        return true;
    }
    layer
        .children()
        .is_some_and(|children| children.iter().any(|c| layer_is_time_varying(c, depth + 1)))
}

fn plane_has_anim_fx(layers: &[Layer], depth: usize) -> bool {
    if depth > MAX_GROUP_DEPTH {
        return false;
    }
    layers.iter().any(|l| {
        l.has_active_anim_fx() || l.children().is_some_and(|children| plane_has_anim_fx(children, depth + 1))
    })
}

fn plane_has_anim_puppet(layers: &[Layer], depth: usize) -> bool {
    if depth > MAX_GROUP_DEPTH {
        return false;
    }
    layers.iter().any(|l| {
        l.has_active_anim_puppet() || l.children().is_some_and(|children| plane_has_anim_puppet(children, depth + 1))
    })
}

#[inline]
fn canon_f32_bits(v: f32) -> u32 {
    if v.is_nan() || v == 0.0 { 0.0f32.to_bits() } else { v.to_bits() }
}

fn hash_ref_layer_identity_and_motion(
    doc: &Document,
    self_id: photocraft_doc::LayerId,
    ref_id: photocraft_doc::LayerId,
    frame: usize,
    h: &mut DefaultHasher,
) {
    if ref_id == self_id {
        return;
    }
    let Some(ref_layer) = doc.layer(ref_id) else {
        return;
    };
    ref_id.0.hash(h);
    crate::fx_cache::layer_identity(ref_layer, h, &mut |_| {});
    let aff = crate::motion::layer_world_affine(doc, ref_id, frame);
    let self_aff = crate::motion::layer_world_affine(doc, self_id, frame);
    for c in aff.m.into_iter().chain(self_aff.m) {
        (if c.is_nan() || c == 0.0 { 0.0f64.to_bits() } else { c.to_bits() }).hash(h);
    }
}

/// True when `layer` (or any visible descendant) has active Anim FX that sample another layer
/// (`matte_layer` / `occluder_layer`) and therefore needs its own world affine intact.
fn layer_uses_anim_fx_ref_layer(layer: &Layer, frame: usize, depth: usize) -> bool {
    if depth > MAX_GROUP_DEPTH {
        return false;
    }
    if let Some(fx) = crate::anim_fx::effective_anim_fx(layer, frame).filter(|fx| fx.is_active()) {
        let matte = (fx.wave.enabled || fx.turbulence.enabled || fx.line_boil.enabled)
            && fx.motion_mask.as_ref().filter(|m| m.enabled).and_then(|m| m.matte_layer).is_some_and(|id| id != layer.id);
        let occluder = fx.light_rays.enabled
            && fx.light_rays.occluder_strength > 1e-6
            && fx.light_rays.occluder_layer.is_some_and(|id| id != layer.id);
        if matte || occluder {
            return true;
        }
    }
    layer.children().is_some_and(|c| c.iter().any(|ch| ch.visible && layer_uses_anim_fx_ref_layer(ch, frame, depth + 1)))
}

#[allow(clippy::too_many_arguments)]
fn hash_anim_fx_time(
    doc: &Document,
    track: &CameraTrack,
    layer: &Layer,
    frame: usize,
    fps: f32,
    scene_duration: usize,
    tl_step: u32,
    depth: usize,
    h: &mut DefaultHasher,
) {
    if depth > MAX_GROUP_DEPTH {
        return;
    }
    if let Some(fx) = crate::anim_fx::effective_anim_fx(layer, frame)
        && fx.is_active()
    {
        let (phase, env) = fx.timing.eval_time_and_envelope_stepped(frame, fps, scene_duration, tl_step);
        let q_frame = fx.timing.effective_step_frame(frame, tl_step);
        let phase_bits = if fx.uses_continuous_phase() { canon_f32_bits(phase) } else { 0 };
        (true, phase_bits, canon_f32_bits(env)).hash(h);
        if fx.wave.enabled && fx.wave.sync_camera_wind {
            let z = crate::motion::layer_effective_z(layer, frame);
            photocraft_doc::anim_fx::eval_camera_wind_from_track(track, z, q_frame, fps)
                .map(|w| canon_f32_bits(w.total_wind_x))
                .hash(h);
        }
        if (fx.wave.enabled || fx.turbulence.enabled || fx.line_boil.enabled)
            && let Some(mask) = fx.motion_mask.as_ref().filter(|m| m.enabled)
            && let Some(ref_id) = mask.matte_layer
        {
            hash_ref_layer_identity_and_motion(doc, layer.id, ref_id, frame, h);
        }
        if fx.light_rays.enabled
            && fx.light_rays.occluder_strength > 1e-6
            && let Some(ref_id) = fx.light_rays.occluder_layer
        {
            hash_ref_layer_identity_and_motion(doc, layer.id, ref_id, frame, h);
        }
        if fx.line_boil.enabled {
            (true, fx.line_boil.eval_step_seed(frame, tl_step)).hash(h);
        }
        if layer.anim_motion.as_deref().is_some_and(|m| m.enabled && m.has_fx_keys()) {
            fx.hash_scalars_into(h);
        }
    }
    if let Some(children) = layer.children() {
        for c in children {
            if c.visible {
                hash_anim_fx_time(doc, track, c, frame, fps, scene_duration, tl_step, depth + 1, h);
            }
        }
    }
}

fn hash_anim_motion_at(layer: &Layer, frame: usize, depth: usize, h: &mut DefaultHasher) {
    if depth > MAX_GROUP_DEPTH {
        return;
    }
    if let Some(m) = layer.anim_motion.as_deref().filter(|m| m.is_active()) {
        true.hash(h);
        m.hash_at(frame, layer.z_depth, h);
    } else {
        false.hash(h);
    }
    if let Some(children) = layer.children() {
        for c in children {
            if c.visible {
                hash_anim_motion_at(c, frame, depth + 1, h);
            }
        }
    }
}

fn hash_anim_puppet_at(layer: &Layer, frame: usize, depth: usize, h: &mut DefaultHasher) {
    if depth > MAX_GROUP_DEPTH {
        return;
    }
    if let Some(p) = layer.anim_puppet.as_deref().filter(|p| p.is_active()) {
        true.hash(h);
        p.hash_at(frame, h);
    } else {
        false.hash(h);
    }
    if let Some(children) = layer.children() {
        for c in children {
            if c.visible {
                hash_anim_puppet_at(c, frame, depth + 1, h);
            }
        }
    }
}

fn compute_plane_fingerprint(doc: &Document, track: &CameraTrack, plane: &DepthPlane, frame: usize, fps: f32, scene_duration: usize) -> u64 {
    let mut h = DefaultHasher::new();
    doc.id.0.hash(&mut h);
    (doc.size.width, doc.size.height).hash(&mut h);
    format!("{:?}{:?}", doc.mode, doc.depth).hash(&mut h);
    (doc.global_light.angle.to_bits(), doc.global_light.altitude.to_bits()).hash(&mut h);
    doc.icc_profile.as_ref().map(|p| Arc::as_ptr(p) as usize).hash(&mut h);
    doc.patterns.len().hash(&mut h);
    format!("{:?}", plane.blend).hash(&mut h);
    let rb = plane.rest_content_bounds;
    (rb.x0, rb.y0, rb.x1, rb.y1).hash(&mut h);
    let doc_bounds = doc.bounds();
    let tl_step = doc.timeline.as_ref().map_or(1, |t| t.step.max(1));
    for layer in &plane.layers {
        let lb = layer_bounds_with_anim_fx_at(layer, doc_bounds, frame, false, 0);
        (
            layer.id.0,
            layer.visible,
            layer.clipped,
            layer.ignore_camera,
            layer.opacity.to_bits(),
            layer.fill_opacity.to_bits(),
            layer.excluded_channels,
            lb.x0,
            lb.y0,
            lb.x1,
            lb.y1,
        )
            .hash(&mut h);
        format!("{:?}", layer.blend).hash(&mut h);
        crate::fx_cache::layer_identity(layer, &mut h, &mut |_| {});
        hash_anim_fx_time(doc, track, layer, frame, fps, scene_duration, tl_step, 0, &mut h);
        hash_anim_motion_at(layer, frame, 0, &mut h);
        hash_anim_puppet_at(layer, frame, 0, &mut h);
    }
    h.finish()
}

fn collect_plane_ref_layer_ids(layers: &[Layer], depth: usize, out: &mut Vec<photocraft_doc::LayerId>) {
    if depth > MAX_GROUP_DEPTH {
        return;
    }
    for layer in layers {
        if let Some(fx) = layer.anim_fx.as_deref().filter(|f| f.enabled) {
            if let Some(mask) = fx.motion_mask.as_ref().filter(|m| m.enabled)
                && let Some(ref_id) = mask.matte_layer
                && ref_id != layer.id
                && !out.contains(&ref_id)
            {
                out.push(ref_id);
            }
            if fx.light_rays.enabled
                && fx.light_rays.occluder_strength > 1e-6
                && let Some(ref_id) = fx.light_rays.occluder_layer
                && ref_id != layer.id
                && !out.contains(&ref_id)
            {
                out.push(ref_id);
            }
        }
        if let Some(children) = layer.children() {
            collect_plane_ref_layer_ids(children, depth + 1, out);
        }
    }
}

fn collect_plane_tile_pins(doc: &Document, layers: &[Layer]) -> (Vec<Weak<Tile>>, bool) {
    let mut pins = Vec::new();
    let mut readable = true;
    let mut scratch_hasher = DefaultHasher::new();
    for layer in layers {
        crate::fx_cache::layer_identity(layer, &mut scratch_hasher, &mut |tile| {
            readable &= tile.scratch_health().is_ok();
            pins.push(Arc::downgrade(tile));
        });
    }
    let mut ref_ids = Vec::new();
    collect_plane_ref_layer_ids(layers, 0, &mut ref_ids);
    for ref_id in ref_ids {
        if let Some(ref_layer) = doc.layer(ref_id) {
            crate::fx_cache::layer_identity(ref_layer, &mut scratch_hasher, &mut |tile| {
                readable &= tile.scratch_health().is_ok();
                pins.push(Arc::downgrade(tile));
            });
        }
    }
    (pins, readable)
}

fn layer_bounds_with_anim_fx_at(layer: &Layer, doc_bounds: Rect, frame: usize, allow_unbounded: bool, depth: usize) -> Rect {
    let unbounded = Rect::new(i32::MIN / 4, i32::MIN / 4, i32::MAX / 4, i32::MAX / 4);
    let query_bounds = if allow_unbounded
        && !crate::advanced::shapeless(layer)
        && !matches!(layer.content, LayerContent::Fill(_))
        && crate::extents::transparent_outside(layer)
    {
        unbounded
    } else {
        doc_bounds
    };
    let mut lb = crate::layer_bounds(layer, query_bounds);
    if lb == unbounded {
        lb = crate::layer_bounds(layer, doc_bounds);
    }
    if layer.has_active_anim_puppet() {
        let pb = crate::puppet::puppet_bounds_at(layer, doc_bounds, frame);
        if !pb.is_empty() {
            lb = if lb.is_empty() { pb } else { lb.union(&pb) };
        }
    }
    if layer.has_active_anim_fx() {
        let fx_b = crate::anim_fx::anim_fx_bounds_at(layer, doc_bounds, frame);
        if !fx_b.is_empty() {
            lb = if lb.is_empty() { fx_b } else { lb.union(&fx_b) };
        }
    }
    if depth < MAX_GROUP_DEPTH
        && let Some(children) = layer.children()
    {
        for c in children.iter().filter(|c| c.visible) {
            let cb = layer_bounds_with_anim_fx_at(c, doc_bounds, frame, allow_unbounded, depth + 1);
            if !cb.is_empty() {
                lb = if lb.is_empty() { cb } else { lb.union(&cb) };
            }
        }
    }
    lb
}

fn plane_content_bounds(layers: &[Layer], doc_bounds: Rect, frame: usize) -> Rect {
    let mut acc = Rect::EMPTY;
    for layer in layers {
        let lb = layer_bounds_with_anim_fx_at(layer, doc_bounds, frame, false, 0);
        if !lb.is_empty() {
            acc = if acc.is_empty() { lb } else { acc.union(&lb) };
        }
    }
    acc.intersect(&doc_bounds)
}

fn group_has_varied_depth(group_z_bits: u32, group_ms: bool, children: &[Layer], depth: usize, frame: usize) -> bool {
    if depth > MAX_GROUP_DEPTH {
        return false;
    }
    for child in children {
        if !child.visible || child.matte_hidden || child.ignore_camera {
            continue;
        }
        if canonical_z(layer_effective_z(child, frame)).to_bits() != group_z_bits || child.maintain_size != group_ms {
            return true;
        }
        if let LayerContent::Group(sub) = &child.content
            && group_has_varied_depth(group_z_bits, group_ms, &sub.children, depth + 1, frame)
        {
            return true;
        }
    }
    false
}

fn can_split_passthrough_group(base: &Layer, has_clipped: bool, depth: usize, frame: usize, doc_bounds: Rect) -> Option<&[Layer]> {
    if depth >= MAX_GROUP_DEPTH || has_clipped || base.blend != BlendMode::PassThrough {
        return None;
    }
    // A child that samples a reference layer needs its ancestor's motion kept intact.
    if !affine_is_identity(&layer_local_affine(base, doc_bounds, frame)) && layer_uses_anim_fx_ref_layer(base, frame, 0) {
        return None;
    }
    let LayerContent::Group(g) = &base.content else {
        return None;
    };
    let transparent_shell = base.mask.is_none()
        && base.vector_mask.is_none()
        && !crate::effects::has_effects(base)
        && !base.has_active_anim_fx()
        && g.artboard.is_none()
        && base.frame.is_none()
        && base.blend_if.is_default()
        && base.excluded_channels == 0;
    if !transparent_shell {
        return None;
    }
    let gz_bits = canonical_z(layer_effective_z(base, frame)).to_bits();
    group_has_varied_depth(gz_bits, base.maintain_size, &g.children, depth + 1, frame).then_some(g.children.as_slice())
}

fn strip_transform_motion(layer: &mut Layer) {
    if let Some(m) = layer.anim_motion.as_deref_mut() {
        if m.enabled && m.has_fx_keys() {
            m.pivot = None;
            m.tracks.retain(|ch, t| ch.is_fx() && !t.is_empty());
        } else {
            layer.anim_motion = None;
        }
    }
}

fn clone_layer_for_frame(layer: &Layer, frame: usize, depth: usize) -> Layer {
    let mut content = match &layer.content {
        LayerContent::Group(g) if depth <= MAX_GROUP_DEPTH => LayerContent::Group(Group {
            children: g.children.iter().map(|c| clone_layer_for_frame(c, frame, depth + 1)).collect(),
            expanded: g.expanded,
            artboard: g.artboard.clone(),
            frame_stroke: g.frame_stroke.clone(),
        }),
        LayerContent::Group(g) => LayerContent::Group(Group {
            children: Vec::new(),
            expanded: g.expanded,
            artboard: g.artboard.clone(),
            frame_stroke: g.frame_stroke.clone(),
        }),
        LayerContent::Adjustment(adj) => {
            LayerContent::Adjustment(crate::composite::effective_adjustment(layer, adj, frame).into_owned())
        }
        other => other.clone(),
    };
    let mut visible = layer.visible;
    let mut opacity = layer.opacity;
    let mut blend = layer.blend;
    let mut anim_fx = layer.anim_fx.clone();
    if let Some(v) = &layer.video {
        let at = frame.min(v.len().saturating_sub(1));
        let shown = if !v.show_altered && v.original_frames.is_some() {
            v.original_frames.as_ref().and_then(|f| f.get(at)).cloned()
        } else {
            v.cel_at(at)
                .and_then(|cid| v.cel(cid))
                .filter(|c| c.linked_index.is_none())
                .map(|c| c.surface.clone())
        };
        if let Some(surf) = shown
            && let LayerContent::Raster(s) = &mut content
        {
            *s = surf;
        }
        if let Some(o) = v.overrides.at(at) {
            if let Some(vis) = o.visible {
                visible = vis;
            }
            if let Some(op) = o.opacity.filter(|op| op.is_finite()) {
                opacity = op.clamp(0.0, 1.0);
            }
            if let Some(b) = o.blend {
                blend = b;
            }
            if let Some(fx_en) = o.fx_enabled
                && let Some(fx) = anim_fx.as_deref_mut()
            {
                fx.enabled = fx_en;
            }
        }
    }
    Layer {
        id: layer.id,
        name: layer.name.clone(),
        visible,
        locks: layer.locks,
        blend,
        opacity,
        fill_opacity: layer.fill_opacity,
        clipped: layer.clipped,
        mask: layer.mask.clone(),
        vector_mask: layer.vector_mask.clone(),
        effects: layer.effects.clone(),
        label: layer.label,
        content,
        frame: layer.frame.clone(),
        psd_blocks: layer.psd_blocks.clone(),
        psd_id: layer.psd_id,
        fill_cache: layer.fill_cache.clone(),
        link_group: layer.link_group,
        excluded_channels: layer.excluded_channels,
        blend_if: layer.blend_if.clone(),
        advanced: layer.advanced,
        video: None,
        ignore_camera: layer.ignore_camera,
        z_depth: layer.z_depth,
        maintain_size: layer.maintain_size,
        anim_fx,
        anim_motion: layer.anim_motion.clone(),
        anim_puppet: layer.anim_puppet.clone(),
        track_matte: layer.track_matte,
        matte_hidden: layer.matte_hidden,
        xmp: layer.xmp.clone(),
    }
}

fn layer_tree_has_video(layer: &Layer, depth: usize) -> bool {
    if depth > MAX_GROUP_DEPTH {
        return true;
    }
    layer.video.is_some()
        || layer.children().is_some_and(|children| children.iter().any(|c| layer_tree_has_video(c, depth + 1)))
}

fn try_build_fast_path_plane(
    base: &Layer,
    z_depth: f32,
    unit_world_affine: Affine,
    motion_opacity: f32,
    has_motion: bool,
    frame: usize,
    doc_bounds: Rect,
) -> Option<DepthPlane> {
    let blend = if base.blend == BlendMode::PassThrough { BlendMode::Normal } else { base.blend };
    let unclipped_rest = !affine_is_identity(&unit_world_affine) || base.has_active_anim_motion();
    let raw_rest = layer_bounds_with_anim_fx_at(base, doc_bounds, frame, unclipped_rest, 0);
    let rest_content_bounds = if unclipped_rest { raw_rest } else { raw_rest.intersect(&doc_bounds) };
    if (base.has_active_anim_fx() || base.has_active_anim_puppet()) && !doc_bounds.contains_rect(&rest_content_bounds) {
        return None;
    }
    let content_bounds = if affine_is_identity(&unit_world_affine) {
        rest_content_bounds.intersect(&doc_bounds)
    } else {
        transform_rect_bounds(rest_content_bounds, &unit_world_affine).intersect(&doc_bounds)
    };
    let has_video = layer_tree_has_video(base, 0);
    let mut layer = clone_layer_for_frame(base, frame, 0);
    strip_transform_motion(&mut layer);
    let is_static = !has_video && !layer_is_time_varying(&layer, 0);
    let allow_merge = blend == BlendMode::Normal && !has_motion && motion_opacity >= 1.0 - 1e-4;
    Some(DepthPlane {
        z_depth,
        maintain_size: base.maintain_size,
        blend,
        is_adjustment: false,
        layers: vec![layer],
        content_bounds,
        rest_content_bounds,
        world_affine: unit_world_affine,
        motion_opacity,
        allow_merge,
        fingerprint: 0,
        is_static,
    })
}

fn build_depth_plane(
    slice: &[Layer],
    ancestor_opacity: f32,
    ancestor_affine: Affine,
    frame: usize,
    doc_bounds: Rect,
) -> Option<DepthPlane> {
    let base = slice.first()?;
    let z_depth = canonical_z(layer_effective_z(base, frame));
    let blend = if base.blend == BlendMode::PassThrough { BlendMode::Normal } else { base.blend };
    let base_pose = layer_local_pose(base, frame);
    let unit_world_affine = layer_local_affine(base, doc_bounds, frame).then(&ancestor_affine);

    if matches!(base.content, LayerContent::Adjustment(_)) {
        let is_static = slice.iter().all(|l| !layer_is_time_varying(l, 0));
        let layers = slice.iter().map(|l| clone_layer_for_frame(l, frame, 0)).collect();
        return Some(DepthPlane {
            z_depth,
            maintain_size: base.maintain_size,
            blend,
            is_adjustment: true,
            layers,
            content_bounds: doc_bounds,
            rest_content_bounds: doc_bounds,
            world_affine: Affine::IDENTITY,
            motion_opacity: (ancestor_opacity * base_pose.opacity).clamp(0.0, 1.0),
            allow_merge: false,
            fingerprint: 0,
            is_static,
        });
    }

    let has_motion = slice.iter().any(|l| l.has_active_anim_motion() || has_descendant_motion(l, 0))
        || !affine_is_identity(&unit_world_affine);
    let fast_eligible = slice.len() == 1
        && !crate::effects::has_effects(base)
        && !has_descendant_motion(base, 0)
        && !(layer_uses_anim_fx_ref_layer(base, frame, 0) && !affine_is_identity(&unit_world_affine));
    if fast_eligible {
        let motion_opacity = (ancestor_opacity * base_pose.opacity).clamp(0.0, 1.0);
        if let Some(plane) = try_build_fast_path_plane(base, z_depth, unit_world_affine, motion_opacity, has_motion, frame, doc_bounds) {
            return (!plane.rest_content_bounds.is_empty() && !plane.content_bounds.is_empty()).then_some(plane);
        }
    }

    let is_static = slice.iter().all(|l| !layer_is_time_varying(l, 0));
    let mut unit_layers: Vec<Layer> = slice.iter().map(|l| clone_layer_for_frame(l, frame, 0)).collect();
    if ancestor_opacity < 1.0
        && let Some(first) = unit_layers.first_mut()
    {
        first.opacity = (first.opacity * ancestor_opacity).clamp(0.0, 1.0);
    }
    let (rest_content_bounds, content_bounds) = if has_motion {
        let cb = if affine_is_identity(&ancestor_affine) {
            doc_bounds
        } else {
            transform_rect_bounds(doc_bounds, &ancestor_affine).intersect(&doc_bounds)
        };
        (doc_bounds, cb)
    } else {
        let cb = plane_content_bounds(&unit_layers, doc_bounds, frame);
        (cb, cb)
    };
    if rest_content_bounds.is_empty() || content_bounds.is_empty() {
        return None;
    }
    let allow_merge = blend == BlendMode::Normal && !has_motion && ancestor_opacity >= 1.0 - 1e-4;
    Some(DepthPlane {
        z_depth,
        maintain_size: base.maintain_size,
        blend,
        is_adjustment: false,
        layers: unit_layers,
        content_bounds,
        rest_content_bounds,
        world_affine: ancestor_affine,
        motion_opacity: 1.0,
        allow_merge,
        fingerprint: 0,
        is_static,
    })
}

fn push_depth_plane(plane: DepthPlane, doc_bounds: Rect, planes: &mut Vec<DepthPlane>) {
    let z_bits = plane.z_depth.to_bits();
    let merge_with_prev = plane.allow_merge
        && planes.last().is_some_and(|p| {
            p.allow_merge && p.z_depth.to_bits() == z_bits && p.maintain_size == plane.maintain_size
        });
    if merge_with_prev && let Some(prev) = planes.last_mut() {
        prev.layers.extend(plane.layers);
        prev.content_bounds = prev.content_bounds.union(&plane.content_bounds).intersect(&doc_bounds);
        prev.rest_content_bounds = prev.rest_content_bounds.union(&plane.rest_content_bounds).intersect(&doc_bounds);
        prev.is_static &= plane.is_static;
    } else {
        planes.push(plane);
    }
}

fn collect_depth_planes(
    layers: &[Layer],
    depth: usize,
    ancestor_opacity: f32,
    ancestor_affine: Affine,
    frame: usize,
    doc_bounds: Rect,
    planes: &mut Vec<DepthPlane>,
) {
    if depth > MAX_GROUP_DEPTH {
        return;
    }
    let mut i = 0;
    while i < layers.len() {
        let mut end = i + 1;
        while end < layers.len() && layers.get(end).is_some_and(|l| l.clipped) {
            end += 1;
        }
        let Some(base) = layers.get(i) else {
            i = end;
            continue;
        };
        if !base.visible || base.matte_hidden || base.ignore_camera {
            i = end;
            continue;
        }
        if let Some(children) = can_split_passthrough_group(base, end > i + 1, depth, frame, doc_bounds) {
            let base_pose = layer_local_pose(base, frame);
            let child_affine = layer_local_affine(base, doc_bounds, frame).then(&ancestor_affine);
            let next_opacity = (ancestor_opacity * base.opacity * base_pose.opacity * base.fill_opacity).clamp(0.0, 1.0);
            collect_depth_planes(children, depth + 1, next_opacity, child_affine, frame, doc_bounds, planes);
            i = end;
            continue;
        }
        if let Some(slice) = layers.get(i..end)
            && let Some(plane) = build_depth_plane(slice, ancestor_opacity, ancestor_affine, frame, doc_bounds)
        {
            push_depth_plane(plane, doc_bounds, planes);
        }
        i = end;
    }
}

fn group_depth_planes(doc: &Document, track: &CameraTrack, frame: usize, fps: f32, scene_duration: usize) -> Vec<DepthPlane> {
    let mut planes: Vec<DepthPlane> = Vec::new();
    collect_depth_planes(&doc.layers, 0, 1.0, Affine::IDENTITY, frame, doc.bounds(), &mut planes);
    planes.sort_by(|a, b| b.z_depth.total_cmp(&a.z_depth));
    for plane in &mut planes {
        plane.fingerprint = compute_plane_fingerprint(doc, track, plane, frame, fps, scene_duration);
    }
    planes
}

/// Evaluates shutter samples `(CameraPose, CameraDepthPose)` for `track` at `(frame, fps)`.
pub fn collect_shutter_samples(track: &CameraTrack, frame: usize, fps: f32) -> Vec<(CameraPose, CameraDepthPose)> {
    if !track.enabled {
        return vec![(CameraPose::default(), CameraDepthPose::default())];
    }
    if !track.motion_blur.enabled || track.motion_blur.shutter_angle <= 0.0 {
        return vec![(track.eval_final_at(frame, fps), track.multiplane.eval_depth_at(frame))];
    }
    let samples = track
        .motion_blur
        .samples
        .clamp(photocraft_doc::camera::MIN_MOTION_BLUR_SAMPLES, photocraft_doc::camera::MAX_MOTION_BLUR_SAMPLES);
    let half = 0.5 * f64::from(track.motion_blur.shutter_angle.clamp(0.0, 360.0)) / 360.0;
    let center = frame as f64;
    let denom = f64::from(samples.saturating_sub(1).max(1));
    (0..samples)
        .map(|i| {
            let t = (center - half + (2.0 * half) * (f64::from(i) / denom)).max(0.0);
            (track.eval_final_at_f64(t, fps), track.multiplane.eval_depth_at_f64(t))
        })
        .collect()
}

#[derive(Clone, Copy)]
struct PlaneSample {
    effective_pose: CameraPose,
    proj: LayerDepthProjection,
    roi: Rect,
}

fn evaluate_plane_samples(
    doc: &Document,
    track: &CameraTrack,
    plane: &DepthPlane,
    shutter: &[(CameraPose, CameraDepthPose)],
    out_size: Size,
    pad: i32,
    haze: photocraft_doc::CameraHaze,
) -> Vec<PlaneSample> {
    let doc_bounds = doc.bounds();
    let doc_w = doc.size.width.max(1) as f32;
    let mut active = Vec::with_capacity(shutter.len());
    for &(base_pose, depth_pose) in shutter {
        let proj = track.multiplane.project_layer_with_haze(doc_w, plane.z_depth, plane.maintain_size, depth_pose, haze);
        if !proj.visible || proj.near_alpha <= NEAR_ALPHA_EPSILON {
            continue;
        }
        let eff_zoom = (base_pose.zoom * proj.scale).clamp(1e-4, 200.0);
        let scale_safe = proj.scale.max(1e-4);
        let pan_ratio = proj.parallax_factor / scale_safe;
        let effective_pose = CameraPose {
            x: base_pose.x * pan_ratio,
            y: base_pose.y * pan_ratio,
            zoom: eff_zoom,
            rotation: base_pose.rotation,
        };
        let blur_halo = (f64::from(proj.blur_radius_px.max(0.0)) / f64::from(eff_zoom)).ceil().clamp(0.0, 256.0) as i32;
        let roi = effective_pose
            .viewport_doc_bounds(doc.size, out_size, pad.saturating_add(blur_halo))
            .intersect(&doc_bounds);
        if !roi.is_empty() {
            active.push(PlaneSample { effective_pose, proj, roi });
        }
    }
    active
}

fn select_mip_level(doc_size: Size, out_size: Size, samples: &[PlaneSample], crop_rect: Rect, world_affine: Affine) -> u8 {
    let base_scale = (f64::from(out_size.width.max(1)) / f64::from(doc_size.width.max(1)))
        .max(f64::from(out_size.height.max(1)) / f64::from(doc_size.height.max(1)));
    let layer_scale = world_affine.m[0]
        .hypot(world_affine.m[1])
        .max(world_affine.m[2].hypot(world_affine.m[3]))
        .max(1e-4);
    let max_scale = samples
        .iter()
        .map(|s| base_scale * f64::from(s.effective_pose.zoom) * layer_scale)
        .fold(0.0f64, f64::max);
    let desired = if max_scale <= 0.30 {
        2
    } else if max_scale <= 0.60 {
        1
    } else {
        0
    };
    if crop_rect.width() < 4 || crop_rect.height() < 4 {
        0
    } else if crop_rect.width() < 8 || crop_rect.height() < 8 {
        desired.min(1)
    } else {
        desired
    }
}

fn strip_plane_ref_anim_fx(layer: &mut Layer, depth: usize) {
    if depth > MAX_GROUP_DEPTH {
        return;
    }
    layer.anim_fx = None;
    if let LayerContent::Group(g) = &mut layer.content {
        for child in &mut g.children {
            strip_plane_ref_anim_fx(child, depth + 1);
        }
    }
}

fn clone_hidden_ref_with_ancestor_motion(doc: &Document, ref_id: photocraft_doc::LayerId, frame: usize) -> Option<Layer> {
    let src = doc.layer(ref_id)?;
    let mut wrapped = clone_layer_for_frame(src, frame, 0);
    wrapped.visible = false;
    wrapped.clipped = false;
    strip_plane_ref_anim_fx(&mut wrapped, 0);
    if let Some(path) = doc.path_of(ref_id)
        && path.len() > 1
    {
        let canvas = doc.bounds();
        for len in (1..path.len()).rev() {
            if let Some(anc) = doc.layer_at(&path[..len])
                && anc.has_active_anim_motion()
            {
                let mut motion = anc.anim_motion.as_deref().cloned().unwrap_or_default();
                if motion.pivot.is_none() {
                    let p = crate::motion::default_layer_pivot(anc, canvas);
                    motion.pivot = Some([p[0] as f32, p[1] as f32]);
                }
                let mut shell = Layer::group(anc.name.clone(), vec![wrapped]);
                shell.visible = false;
                shell.anim_motion = Some(Box::new(motion));
                wrapped = shell;
            }
        }
    }
    Some(wrapped)
}

fn build_plane_document_with_layers(
    doc: &Document,
    track: &CameraTrack,
    layers: Vec<Layer>,
    blend: BlendMode,
    frame: usize,
    strip_ignored: bool,
) -> Document {
    let mut sub = Document::new("__multiplane_batch", doc.size, doc.mode, doc.depth);
    sub.id = doc.id;
    sub.resolution_dpi = doc.resolution_dpi;
    sub.icc_profile = doc.icc_profile.clone();
    sub.global_light = doc.global_light;
    sub.patterns = doc.patterns.clone();
    sub.color_table = doc.color_table.clone();
    sub.duotone = doc.duotone.clone();
    sub.timeline = doc.timeline.clone();
    sub.cameras = Some(photocraft_doc::CameraRig::from_single(track.clone()));
    sub.layers = layers;
    if blend != BlendMode::Normal
        && let Some(first) = sub.layers.first_mut()
    {
        first.blend = BlendMode::Normal;
    }
    if strip_ignored {
        hide_ignored_layers(&mut sub.layers);
    }
    let mut ref_ids = Vec::new();
    collect_plane_ref_layer_ids(&sub.layers, 0, &mut ref_ids);
    for ref_id in ref_ids {
        if sub.layer(ref_id).is_none()
            && let Some(hidden_ref) = clone_hidden_ref_with_ancestor_motion(doc, ref_id, frame)
        {
            sub.layers.push(hidden_ref);
        }
    }
    sub
}

fn build_plane_document(doc: &Document, track: &CameraTrack, plane: &DepthPlane, frame: usize, strip_ignored: bool) -> Document {
    build_plane_document_with_layers(doc, track, plane.layers.clone(), plane.blend, frame, strip_ignored)
}

fn build_plane_document_owned(doc: &Document, track: &CameraTrack, plane: &mut DepthPlane, frame: usize, strip_ignored: bool) -> Document {
    let layers = std::mem::take(&mut plane.layers);
    build_plane_document_with_layers(doc, track, layers, plane.blend, frame, strip_ignored)
}

fn premultiply_buffer_in_place(buf: &mut Buffer) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        buf.px.par_chunks_mut(16 * 1024).for_each(|chunk| {
            for p in chunk {
                *p = px_to_premul(*p);
            }
        });
    }
    #[cfg(target_arch = "wasm32")]
    {
        for p in &mut buf.px {
            *p = px_to_premul(*p);
        }
    }
}

fn downsample_2x_row_premul(src: &[[f32; 4]], sw: usize, sh: usize, dy: usize, dst_row: &mut [[f32; 4]], unpremul_out: bool) {
    let sy0 = dy * 2;
    let sy1 = (sy0 + 1).min(sh.saturating_sub(1));
    let y_count = if sy0 + 1 < sh { 2usize } else { 1usize };
    for (dx, dst) in dst_row.iter_mut().enumerate() {
        let sx0 = dx * 2;
        let sx1 = (sx0 + 1).min(sw.saturating_sub(1));
        let x_count = if sx0 + 1 < sw { 2usize } else { 1usize };
        let mut acc = [0.0f32; 4];
        for sy in [sy0, sy1].into_iter().take(y_count) {
            let row_off = sy * sw;
            for sx in [sx0, sx1].into_iter().take(x_count) {
                let raw = src.get(row_off + sx).copied().unwrap_or([0.0; 4]);
                let p = if unpremul_out { px_to_premul(raw) } else { raw };
                acc[0] += p[0];
                acc[1] += p[1];
                acc[2] += p[2];
                acc[3] += p[3];
            }
        }
        let inv = 1.0 / (x_count * y_count) as f32;
        let avg = [acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv];
        *dst = if unpremul_out { unpremultiply(avg) } else { avg };
    }
}

fn downsample_2x_buffer(src: &Buffer, straight_io: bool) -> Buffer {
    let sw = src.rect.width() as usize;
    let sh = src.rect.height() as usize;
    if sw == 0 || sh == 0 {
        return Buffer::transparent(Rect::EMPTY);
    }
    let dw = (src.rect.width().div_ceil(2)).max(1);
    let dh = (src.rect.height().div_ceil(2)).max(1);
    let mut dst = Buffer::transparent(Rect::from_xywh(0, 0, dw, dh));
    let dw_usize = dw as usize;
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        dst.px
            .par_chunks_mut(dw_usize)
            .enumerate()
            .for_each(|(dy, row)| downsample_2x_row_premul(&src.px, sw, sh, dy, row, straight_io));
    }
    #[cfg(target_arch = "wasm32")]
    {
        for (dy, row) in dst.px.chunks_mut(dw_usize).enumerate() {
            downsample_2x_row_premul(&src.px, sw, sh, dy, row, straight_io);
        }
    }
    dst
}

fn build_mip_from_base(base: Buffer, mip_level: u8) -> Buffer {
    match mip_level {
        0 => base,
        1 => downsample_2x_buffer(&base, false),
        _ => {
            let m1 = downsample_2x_buffer(&base, false);
            downsample_2x_buffer(&m1, false)
        }
    }
}

fn build_mip_from_base_ref(base: &Buffer, mip_level: u8) -> Buffer {
    if mip_level == 1 {
        downsample_2x_buffer(base, false)
    } else {
        let m1 = downsample_2x_buffer(base, false);
        downsample_2x_buffer(&m1, false)
    }
}

#[derive(Clone, Copy)]
struct SourceMapping {
    origin_x: f64,
    origin_y: f64,
    scale_x: f64,
    scale_y: f64,
}

fn quantized_reduced_dims(doc_size: Size, out_size: Size) -> (u32, u32) {
    let doc_w = doc_size.width.max(1);
    let doc_h = doc_size.height.max(1);
    let raw_w = out_size.width.saturating_mul(2).clamp(1, doc_w);
    let raw_h = out_size.height.saturating_mul(2).clamp(1, doc_h);
    let mut rw = raw_w.div_ceil(256).saturating_mul(256).clamp(1, doc_w);
    let mut rh = raw_h.div_ceil(256).saturating_mul(256).clamp(1, doc_h);
    let prod = u64::from(rw).saturating_mul(u64::from(rh));
    if prod > CROP_RENDER_MAX_PIXELS {
        let scale = (CROP_RENDER_MAX_PIXELS as f64 / prod as f64).sqrt();
        rw = ((f64::from(rw) * scale).floor() as u32).max(1);
        rh = ((f64::from(rh) * scale).floor() as u32).max(1);
        while u64::from(rw).saturating_mul(u64::from(rh)) > CROP_RENDER_MAX_PIXELS {
            if rw >= rh && rw > 1 {
                rw -= 1;
            } else if rh > 1 {
                rh -= 1;
            } else {
                break;
            }
        }
    }
    (rw, rh)
}

fn reduced_source_mapping(doc_size: Size, src: &Buffer) -> SourceMapping {
    SourceMapping {
        origin_x: 0.0,
        origin_y: 0.0,
        scale_x: f64::from(src.rect.width()) / f64::from(doc_size.width.max(1)),
        scale_y: f64::from(src.rect.height()) / f64::from(doc_size.height.max(1)),
    }
}

fn fetch_or_render_oversized_plane(
    doc: &Document,
    track: &CameraTrack,
    plane: &DepthPlane,
    out_size: Size,
    frame: usize,
    frame_tag: u64,
    strip_ignored: bool,
) -> (Arc<Buffer>, SourceMapping) {
    let skip_cache = crate::anim_fx::is_interactive_draft()
        && (plane_has_anim_fx(&plane.layers, 0) || plane_has_anim_puppet(&plane.layers, 0));
    let (reduced_w, reduced_h) = quantized_reduced_dims(doc.size, out_size);
    let key = PlaneCacheKey {
        doc_id: doc.id.0,
        fingerprint: plane.fingerprint,
        mip_level: 0,
        reduced_w,
        reduced_h,
    };
    if !skip_cache
        && let Some(hit) = multiplane_cache().lock().unwrap_or_else(PoisonError::into_inner).get(key, frame_tag)
    {
        let map = reduced_source_mapping(doc.size, &hit);
        return (hit, map);
    }

    let generation = photocraft_raster::spill::read_error_generation();
    let sub = build_plane_document(doc, track, plane, frame, strip_ignored);
    let mut src = crate::render_reduced_at_frame(&sub, reduced_w, reduced_h, frame);
    premultiply_buffer_in_place(&mut src);
    let map = reduced_source_mapping(doc.size, &src);
    let arc = Arc::new(src);
    if !skip_cache && photocraft_raster::spill::check_since(generation).is_ok() {
        let (pins, readable) = collect_plane_tile_pins(doc, &plane.layers);
        if readable {
            multiplane_cache()
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .insert(key, Arc::clone(&arc), frame_tag, plane.is_static, pins);
        }
    }
    (arc, map)
}

fn fetch_or_render_plane(
    doc: &Document,
    track: &CameraTrack,
    plane: &DepthPlane,
    out_size: Size,
    mip_level: u8,
    frame: usize,
    frame_tag: u64,
) -> (Arc<Buffer>, SourceMapping) {
    let bounds = plane.rest_content_bounds;
    let content_pixels = u64::from(bounds.width()).saturating_mul(u64::from(bounds.height()));
    let strip_ignored = doc.has_camera_ignored_layers();
    if content_pixels > CROP_RENDER_MAX_PIXELS {
        return fetch_or_render_oversized_plane(doc, track, plane, out_size, frame, frame_tag, strip_ignored);
    }

    let skip_cache = crate::anim_fx::is_interactive_draft()
        && (plane_has_anim_fx(&plane.layers, 0) || plane_has_anim_puppet(&plane.layers, 0));
    let mip_scale = 1.0 / f64::from(1u32 << mip_level.min(2));
    let map = SourceMapping {
        origin_x: f64::from(bounds.x0),
        origin_y: f64::from(bounds.y0),
        scale_x: mip_scale,
        scale_y: mip_scale,
    };
    let key = PlaneCacheKey {
        doc_id: doc.id.0,
        fingerprint: plane.fingerprint,
        mip_level,
        reduced_w: 0,
        reduced_h: 0,
    };

    if !skip_cache {
        if let Some(hit) = multiplane_cache().lock().unwrap_or_else(PoisonError::into_inner).get(key, frame_tag) {
            return (hit, map);
        }
        // If a full-resolution mip 0 is already cached for this plane, downsample from it without re-rendering.
        if mip_level > 0 {
            let mip0_key = PlaneCacheKey { mip_level: 0, ..key };
            let base_hit = multiplane_cache().lock().unwrap_or_else(PoisonError::into_inner).get(mip0_key, frame_tag);
            if let Some(base_buf) = base_hit {
                let arc = Arc::new(build_mip_from_base_ref(&base_buf, mip_level));
                let (pins, readable) = collect_plane_tile_pins(doc, &plane.layers);
                if readable {
                    multiplane_cache()
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .insert(key, Arc::clone(&arc), frame_tag, plane.is_static, pins);
                }
                return (arc, map);
            }
        }
    }

    let generation = photocraft_raster::spill::read_error_generation();
    let sub = build_plane_document(doc, track, plane, frame, strip_ignored);
    let mut rendered = crate::render_at_frame(&sub, bounds, frame);
    premultiply_buffer_in_place(&mut rendered);
    let spill_ok = !skip_cache && photocraft_raster::spill::check_since(generation).is_ok();
    let (pins, readable) = if spill_ok { collect_plane_tile_pins(doc, &plane.layers) } else { (Vec::new(), false) };
    let can_cache = spill_ok && readable;
    let arc = if can_cache && mip_level > 0 && plane.is_static {
        let base_arc = Arc::new(rendered);
        let arc = Arc::new(build_mip_from_base_ref(&base_arc, mip_level));
        let mip0_key = PlaneCacheKey { mip_level: 0, ..key };
        let mut cache = multiplane_cache().lock().unwrap_or_else(PoisonError::into_inner);
        cache.insert(mip0_key, base_arc, frame_tag, true, pins.clone());
        cache.insert(key, Arc::clone(&arc), frame_tag, true, pins);
        arc
    } else {
        let arc = Arc::new(build_mip_from_base(rendered, mip_level));
        if can_cache {
            multiplane_cache()
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .insert(key, Arc::clone(&arc), frame_tag, plane.is_static, pins);
        }
        arc
    };
    (arc, map)
}

fn compute_plane_screen_rect(
    plane: &DepthPlane,
    doc_size: Size,
    out_size: Size,
    samples: &[PlaneSample],
    quality: CameraResampleQuality,
    scaled_blur_px: f32,
) -> Rect {
    let out_bounds = Rect::from_size(out_size);
    if out_bounds.is_empty() || samples.is_empty() || plane.rest_content_bounds.is_empty() {
        return Rect::EMPTY;
    }
    let rb = plane.rest_content_bounds;
    let world_corners = [
        plane.world_affine.apply(Point::new(f64::from(rb.x0), f64::from(rb.y0))),
        plane.world_affine.apply(Point::new(f64::from(rb.x1), f64::from(rb.y0))),
        plane.world_affine.apply(Point::new(f64::from(rb.x1), f64::from(rb.y1))),
        plane.world_affine.apply(Point::new(f64::from(rb.x0), f64::from(rb.y1))),
    ];
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for s in samples {
        let Some(vp_from_doc) = s.effective_pose.doc_from_viewport_affine(doc_size, out_size).inverse() else {
            return out_bounds;
        };
        for c in world_corners {
            let vp = vp_from_doc.apply(c);
            if !vp.x.is_finite() || !vp.y.is_finite() {
                return out_bounds;
            }
            min_x = min_x.min(vp.x);
            min_y = min_y.min(vp.y);
            max_x = max_x.max(vp.x);
            max_y = max_y.max(vp.y);
        }
    }
    if !min_x.is_finite() || !min_y.is_finite() || !max_x.is_finite() || !max_y.is_finite() {
        return out_bounds;
    }
    let resample_pad = match quality {
        CameraResampleQuality::Bilinear => 2,
        CameraResampleQuality::Bicubic => 3,
    };
    let dof_pad = if scaled_blur_px > DOF_ACTIVE_EPSILON {
        ((scaled_blur_px * 0.5).max(0.35) * 3.0).ceil().clamp(1.0, 100.0) as i32 + 4
    } else {
        0
    };
    let pad = i64::from(resample_pad + dof_pad);
    let x0 = (min_x.floor() as i64).saturating_sub(pad).clamp(0, i64::from(out_size.width)) as i32;
    let y0 = (min_y.floor() as i64).saturating_sub(pad).clamp(0, i64::from(out_size.height)) as i32;
    let x1 = (max_x.ceil() as i64).saturating_add(pad).clamp(0, i64::from(out_size.width)) as i32;
    let y1 = (max_y.ceil() as i64).saturating_add(pad).clamp(0, i64::from(out_size.height)) as i32;
    Rect::new(x0, y0, x1, y1).intersect(&out_bounds)
}

#[allow(clippy::too_many_arguments)]
fn resample_plane_premul(
    src: &Buffer,
    map: SourceMapping,
    doc_size: Size,
    world_affine: Affine,
    samples: &[PlaneSample],
    total_shutter_samples: usize,
    out_size: Size,
    screen_rect: Rect,
    quality: CameraResampleQuality,
) -> Buffer {
    let rw = screen_rect.width() as usize;
    let rh = screen_rect.height() as usize;
    if rw == 0 || rh == 0 || src.rect.is_empty() || samples.is_empty() {
        return Buffer::transparent(screen_rect);
    }
    let inv_world = if affine_is_identity(&world_affine) {
        Affine::IDENTITY
    } else {
        world_affine.inverse().unwrap_or(Affine::IDENTITY)
    };
    let affines: Vec<_> = samples
        .iter()
        .map(|s| s.effective_pose.doc_from_viewport_affine(doc_size, out_size).then(&inv_world))
        .collect();
    let inv_samples = 1.0 / (total_shutter_samples.max(1) as f32);
    let grid = PremulGrid {
        rect: Rect::from_xywh(0, 0, src.rect.width(), src.rect.height()),
        stride: src.rect.width() as usize,
        px: &src.px,
    };
    let mut out = Buffer::transparent(screen_rect);
    let rx0 = f64::from(screen_rect.x0);
    let ry0 = f64::from(screen_rect.y0);

    let render_row = |local_y: usize, row: &mut [[f32; 4]]| {
        let py = ry0 + local_y as f64 + 0.5;
        for (local_x, dst) in row.iter_mut().enumerate() {
            let vp_pt = Point::new(rx0 + local_x as f64 + 0.5, py);
            let mut acc = [0.0f32; 4];
            for aff in &affines {
                let doc_pt = aff.apply(vp_pt);
                let sx = (doc_pt.x - map.origin_x) * map.scale_x - 0.5;
                let sy = (doc_pt.y - map.origin_y) * map.scale_y - 0.5;
                let s = match quality {
                    CameraResampleQuality::Bicubic => sample_bicubic_premul_grid(grid, sx, sy),
                    CameraResampleQuality::Bilinear => sample_bilinear_premul_grid(grid, sx, sy),
                };
                acc[0] += s[0];
                acc[1] += s[1];
                acc[2] += s[2];
                acc[3] += s[3];
            }
            *dst = [acc[0] * inv_samples, acc[1] * inv_samples, acc[2] * inv_samples, acc[3] * inv_samples];
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        out.px.par_chunks_mut(rw).enumerate().for_each(|(local_y, row)| render_row(local_y, row));
    }
    #[cfg(target_arch = "wasm32")]
    {
        for (local_y, row) in out.px.chunks_mut(rw).enumerate() {
            render_row(local_y, row);
        }
    }
    out
}

fn build_gaussian_half_kernel(radius: f32) -> Vec<f32> {
    let sigma = (radius * 0.5).max(0.35);
    let k_rad = (sigma * 3.0).ceil().clamp(1.0, 64.0) as usize;
    let inv_two_sigma2 = 1.0 / (2.0 * sigma * sigma);
    let mut weights = Vec::with_capacity(k_rad + 1);
    let mut sum = 1.0f32;
    weights.push(1.0);
    for d in 1..=k_rad {
        let df = d as f32;
        let w = (-df * df * inv_two_sigma2).exp();
        weights.push(w);
        sum += 2.0 * w;
    }
    let inv_sum = 1.0 / sum.max(1e-6);
    for w in &mut weights {
        *w *= inv_sum;
    }
    weights
}

fn blur_horiz_row(src_row: &[[f32; 4]], dst_row: &mut [[f32; 4]], weights: &[f32]) {
    let w = src_row.len();
    if w == 0 {
        return;
    }
    let max_x = w - 1;
    let w0 = weights.first().copied().unwrap_or(1.0);
    for (x, dst) in dst_row.iter_mut().enumerate() {
        let c = src_row.get(x).copied().unwrap_or([0.0; 4]);
        let mut acc = [c[0] * w0, c[1] * w0, c[2] * w0, c[3] * w0];
        for (d, &wt) in weights.iter().enumerate().skip(1) {
            let lx = x.saturating_sub(d);
            let rx = x.saturating_add(d).min(max_x);
            let lp = src_row.get(lx).copied().unwrap_or([0.0; 4]);
            let rp = src_row.get(rx).copied().unwrap_or([0.0; 4]);
            acc[0] += (lp[0] + rp[0]) * wt;
            acc[1] += (lp[1] + rp[1]) * wt;
            acc[2] += (lp[2] + rp[2]) * wt;
            acc[3] += (lp[3] + rp[3]) * wt;
        }
        *dst = acc;
    }
}

fn blur_vert_row(src: &[[f32; 4]], w: usize, h: usize, y: usize, dst_row: &mut [[f32; 4]], weights: &[f32]) {
    if w == 0 || h == 0 {
        return;
    }
    let max_y = h - 1;
    let w0 = weights.first().copied().unwrap_or(1.0);
    if let Some(center) = src.get(y * w..(y + 1) * w) {
        for (dst, &c) in dst_row.iter_mut().zip(center) {
            *dst = [c[0] * w0, c[1] * w0, c[2] * w0, c[3] * w0];
        }
    }
    for (d, &wt) in weights.iter().enumerate().skip(1) {
        let uy = y.saturating_sub(d);
        let dy = y.saturating_add(d).min(max_y);
        let (Some(up), Some(dn)) = (src.get(uy * w..(uy + 1) * w), src.get(dy * w..(dy + 1) * w)) else {
            continue;
        };
        for ((dst, &u), &b) in dst_row.iter_mut().zip(up).zip(dn) {
            dst[0] += (u[0] + b[0]) * wt;
            dst[1] += (u[1] + b[1]) * wt;
            dst[2] += (u[2] + b[2]) * wt;
            dst[3] += (u[3] + b[3]) * wt;
        }
    }
}

fn separable_gaussian_premul(src: &Buffer, radius: f32) -> Buffer {
    let w = src.rect.width() as usize;
    let h = src.rect.height() as usize;
    if w == 0 || h == 0 || radius <= DOF_ACTIVE_EPSILON {
        return src.clone();
    }
    let weights = build_gaussian_half_kernel(radius);
    let mut tmp = Buffer::transparent(src.rect);
    let mut dst = Buffer::transparent(src.rect);

    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        tmp.px
            .par_chunks_mut(w)
            .zip(src.px.par_chunks(w))
            .for_each(|(d_row, s_row)| blur_horiz_row(s_row, d_row, &weights));
        dst.px
            .par_chunks_mut(w)
            .enumerate()
            .for_each(|(y, d_row)| blur_vert_row(&tmp.px, w, h, y, d_row, &weights));
    }
    #[cfg(target_arch = "wasm32")]
    {
        for (d_row, s_row) in tmp.px.chunks_mut(w).zip(src.px.chunks(w)) {
            blur_horiz_row(s_row, d_row, &weights);
        }
        for (y, d_row) in dst.px.chunks_mut(w).enumerate() {
            blur_vert_row(&tmp.px, w, h, y, d_row, &weights);
        }
    }
    dst
}

fn upsample_bilinear_row(src: &[[f32; 4]], sw: usize, sh: usize, oy: usize, ow: usize, oh: usize, dst_row: &mut [[f32; 4]]) {
    let scale_x = sw as f32 / ow.max(1) as f32;
    let scale_y = sh as f32 / oh.max(1) as f32;
    let sy = ((oy as f32 + 0.5) * scale_y - 0.5).clamp(0.0, sh.saturating_sub(1) as f32);
    let y0 = sy.floor() as usize;
    let y1 = (y0 + 1).min(sh.saturating_sub(1));
    let fy = sy - y0 as f32;
    let max_x = sw.saturating_sub(1);
    let row0_off = y0 * sw;
    let row1_off = y1 * sw;
    for (ox, dst) in dst_row.iter_mut().enumerate() {
        let sx = ((ox as f32 + 0.5) * scale_x - 0.5).clamp(0.0, max_x as f32);
        let x0 = sx.floor() as usize;
        let x1 = (x0 + 1).min(max_x);
        let fx = sx - x0 as f32;
        let p00 = src.get(row0_off + x0).copied().unwrap_or([0.0; 4]);
        let p10 = src.get(row0_off + x1).copied().unwrap_or([0.0; 4]);
        let p01 = src.get(row1_off + x0).copied().unwrap_or([0.0; 4]);
        let p11 = src.get(row1_off + x1).copied().unwrap_or([0.0; 4]);
        let w00 = (1.0 - fx) * (1.0 - fy);
        let w10 = fx * (1.0 - fy);
        let w01 = (1.0 - fx) * fy;
        let w11 = fx * fy;
        *dst = [
            p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11,
            p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11,
            p00[2] * w00 + p10[2] * w10 + p01[2] * w01 + p11[2] * w11,
            p00[3] * w00 + p10[3] * w10 + p01[3] * w01 + p11[3] * w11,
        ];
    }
}

fn upsample_bilinear_premul(src: &Buffer, out_rect: Rect) -> Buffer {
    let sw = src.rect.width() as usize;
    let sh = src.rect.height() as usize;
    let ow = out_rect.width() as usize;
    let oh = out_rect.height() as usize;
    if sw == 0 || sh == 0 || ow == 0 || oh == 0 {
        return Buffer::transparent(out_rect);
    }
    let mut dst = Buffer::transparent(out_rect);
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        dst.px
            .par_chunks_mut(ow)
            .enumerate()
            .for_each(|(oy, row)| upsample_bilinear_row(&src.px, sw, sh, oy, ow, oh, row));
    }
    #[cfg(target_arch = "wasm32")]
    {
        for (oy, row) in dst.px.chunks_mut(ow).enumerate() {
            upsample_bilinear_row(&src.px, sw, sh, oy, ow, oh, row);
        }
    }
    dst
}

fn apply_dof_blur_premul(premul: Buffer, radius: f32) -> Buffer {
    if !radius.is_finite() || radius <= DOF_ACTIVE_EPSILON {
        return premul;
    }
    let out_rect = premul.rect;
    let rw = out_rect.width();
    let rh = out_rect.height();
    if radius <= DOF_DOWNSAMPLE_2X_THRESHOLD || rw < 4 || rh < 4 {
        return separable_gaussian_premul(&premul, radius);
    }
    if radius > DOF_DOWNSAMPLE_4X_THRESHOLD && rw >= 8 && rh >= 8 {
        let ds2 = downsample_2x_buffer(&premul, false);
        let ds4 = downsample_2x_buffer(&ds2, false);
        let blurred = separable_gaussian_premul(&ds4, radius * 0.25);
        return upsample_bilinear_premul(&blurred, out_rect);
    }
    let ds2 = downsample_2x_buffer(&premul, false);
    let blurred = separable_gaussian_premul(&ds2, radius * 0.5);
    upsample_bilinear_premul(&blurred, out_rect)
}

fn finalize_plane_slice(px: &mut [[f32; 4]], haze_factor: f32, haze_rgb: [f32; 3], near_alpha: f32) {
    let h = clamp_px(haze_factor);
    let inv_h = 1.0 - h;
    let na = clamp_px(near_alpha);
    let hr = clamp_px(haze_rgb[0]);
    let hg = clamp_px(haze_rgb[1]);
    let hb = clamp_px(haze_rgb[2]);
    for p in px.iter_mut() {
        let mut s = unpremultiply(*p);
        if s[3] <= 1e-6 {
            *p = [0.0; 4];
            continue;
        }
        if h > 1e-6 {
            s[0] = (s[0] * inv_h + hr * h).clamp(0.0, 1.0);
            s[1] = (s[1] * inv_h + hg * h).clamp(0.0, 1.0);
            s[2] = (s[2] * inv_h + hb * h).clamp(0.0, 1.0);
        }
        s[3] = (s[3] * na).clamp(0.0, 1.0);
        *p = if s[3] <= 1e-6 { [0.0; 4] } else { s };
    }
}

fn finalize_plane_straight(buf: &mut Buffer, haze_factor: f32, haze_rgb: [f32; 3], near_alpha: f32) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        buf.px
            .par_chunks_mut(16 * 1024)
            .for_each(|chunk| finalize_plane_slice(chunk, haze_factor, haze_rgb, near_alpha));
    }
    #[cfg(target_arch = "wasm32")]
    {
        finalize_plane_slice(&mut buf.px, haze_factor, haze_rgb, near_alpha);
    }
}

fn average_plane_fx(samples: &[PlaneSample]) -> (f32, f32, f32) {
    let inv = 1.0 / (samples.len().max(1) as f32);
    let (mut blur, mut haze, mut near_a) = (0.0f32, 0.0f32, 0.0f32);
    for s in samples {
        blur += s.proj.blur_radius_px;
        haze += s.proj.haze_factor;
        near_a += s.proj.near_alpha;
    }
    (blur * inv, haze * inv, near_a * inv)
}

struct RenderPlaneCtx<'a> {
    doc: &'a Document,
    track: &'a CameraTrack,
    shutter: &'a [(CameraPose, CameraDepthPose)],
    out_size: Size,
    quality: CameraResampleQuality,
    frame: usize,
    frame_tag: u64,
}

fn composite_blend_slice(dst: &mut [[f32; 4]], src: &[[f32; 4]], mode: BlendMode) {
    for (d, &s) in dst.iter_mut().zip(src) {
        if s[3] > 1e-6 {
            *d = crate::psblend::composite(mode, *d, s, 1.0);
        }
    }
}

fn composite_straight_over_at(dst: &mut Buffer, src: &Buffer) {
    let inter = dst.rect.intersect(&src.rect);
    if inter.is_empty() {
        return;
    }
    let iw = inter.width() as usize;
    let ih = inter.height() as usize;
    let dst_w = dst.rect.width() as usize;
    let src_w = src.rect.width() as usize;
    let dx0 = (inter.x0 - dst.rect.x0) as usize;
    let dy0 = (inter.y0 - dst.rect.y0) as usize;
    let sx0 = (inter.x0 - src.rect.x0) as usize;
    let sy0 = (inter.y0 - src.rect.y0) as usize;
    let Some(dst_rows) = dst.px.get_mut(dy0 * dst_w..(dy0 + ih) * dst_w) else {
        return;
    };
    let Some(src_rows) = src.px.get(sy0 * src_w..(sy0 + ih) * src_w) else {
        return;
    };
    let blend_row = |(d_row, s_row): (&mut [[f32; 4]], &[[f32; 4]])| {
        if let (Some(ds), Some(ss)) = (d_row.get_mut(dx0..dx0 + iw), s_row.get(sx0..sx0 + iw)) {
            composite_straight_over_slice(ds, ss);
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    if iw.saturating_mul(ih) >= 4096 {
        use rayon::prelude::*;
        dst_rows.par_chunks_mut(dst_w).zip(src_rows.par_chunks(src_w)).for_each(blend_row);
        return;
    }
    for pair in dst_rows.chunks_mut(dst_w).zip(src_rows.chunks(src_w)) {
        blend_row(pair);
    }
}

fn composite_blend_over_at(dst: &mut Buffer, src: &Buffer, mode: BlendMode) {
    let inter = dst.rect.intersect(&src.rect);
    if inter.is_empty() {
        return;
    }
    let iw = inter.width() as usize;
    let ih = inter.height() as usize;
    let dst_w = dst.rect.width() as usize;
    let src_w = src.rect.width() as usize;
    let dx0 = (inter.x0 - dst.rect.x0) as usize;
    let dy0 = (inter.y0 - dst.rect.y0) as usize;
    let sx0 = (inter.x0 - src.rect.x0) as usize;
    let sy0 = (inter.y0 - src.rect.y0) as usize;
    let Some(dst_rows) = dst.px.get_mut(dy0 * dst_w..(dy0 + ih) * dst_w) else {
        return;
    };
    let Some(src_rows) = src.px.get(sy0 * src_w..(sy0 + ih) * src_w) else {
        return;
    };
    let blend_row = |(d_row, s_row): (&mut [[f32; 4]], &[[f32; 4]])| {
        if let (Some(ds), Some(ss)) = (d_row.get_mut(dx0..dx0 + iw), s_row.get(sx0..sx0 + iw)) {
            composite_blend_slice(ds, ss, mode);
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    if iw.saturating_mul(ih) >= 4096 {
        use rayon::prelude::*;
        dst_rows.par_chunks_mut(dst_w).zip(src_rows.par_chunks(src_w)).for_each(blend_row);
        return;
    }
    for pair in dst_rows.chunks_mut(dst_w).zip(src_rows.chunks(src_w)) {
        blend_row(pair);
    }
}

fn blend_adjustment_slice(backdrop: &mut [[f32; 4]], adjusted: &[[f32; 4]], k: f32, mode: BlendMode, fill: f32) {
    let j = 1.0 - k;
    for (b, a) in backdrop.iter_mut().zip(adjusted) {
        if b[3] <= 0.0 {
            continue;
        }
        let s = [a[0], a[1], a[2]];
        let blended = if mode == BlendMode::Normal {
            s
        } else {
            crate::psblend::blend_rgb_fill(mode, [b[0], b[1], b[2]], s, fill)
        };
        *b = [b[0] * j + blended[0] * k, b[1] * j + blended[1] * k, b[2] * j + blended[2] * k, b[3]];
    }
}

fn blend_adjustment_over(backdrop: &mut Buffer, adjusted: &Buffer, k: f32, mode: BlendMode, fill: f32) {
    if k <= 0.0 {
        return;
    }
    let len = backdrop.px.len().min(adjusted.px.len());
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        backdrop.px[..len]
            .par_chunks_mut(16 * 1024)
            .zip(adjusted.px[..len].par_chunks(16 * 1024))
            .for_each(|(b, a)| blend_adjustment_slice(b, a, k, mode, fill));
    }
    #[cfg(target_arch = "wasm32")]
    {
        blend_adjustment_slice(&mut backdrop.px[..len], &adjusted.px[..len], k, mode, fill);
    }
}

fn apply_adjustment_plane(ctx: &RenderPlaneCtx<'_>, plane: &DepthPlane, out: &mut Buffer) {
    let Some(layer) = plane.layers.first() else {
        return;
    };
    let LayerContent::Adjustment(adj) = &layer.content else {
        return;
    };
    let pad = match ctx.quality {
        CameraResampleQuality::Bilinear => 2,
        CameraResampleQuality::Bicubic => 3,
    };
    let haze = ctx.track.eval_haze_at(ctx.frame);
    let active = evaluate_plane_samples(ctx.doc, ctx.track, plane, ctx.shutter, ctx.out_size, pad, haze);
    if active.is_empty() {
        return;
    }
    let (_, _, near_alpha) = average_plane_fx(&active);
    let eff_alpha = (near_alpha * plane.motion_opacity).clamp(0.0, 1.0);
    if eff_alpha <= NEAR_ALPHA_EPSILON {
        return;
    }
    let mode = plane.blend;
    let (k, fill) = if layer.fill_opacity < 1.0 && crate::psblend::fill_is_special(mode) {
        ((layer.opacity * eff_alpha).clamp(0.0, 1.0), layer.fill_opacity)
    } else {
        ((layer.opacity * layer.fill_opacity * eff_alpha).clamp(0.0, 1.0), 1.0)
    };
    if k <= 0.0 {
        return;
    }
    let mut adjusted = out.clone();
    let transfer = crate::adjust::Transfer::for_document(ctx.doc.mode, ctx.doc.depth);
    let eff = crate::composite::effective_adjustment(layer, adj, ctx.frame);
    crate::adjust::apply_in(&eff, &mut adjusted, transfer, Some(ctx.doc.depth), ctx.doc.mode);
    blend_adjustment_over(out, &adjusted, k, mode, fill);
}

fn render_single_plane(ctx: &RenderPlaneCtx<'_>, plane: &DepthPlane) -> Option<Buffer> {
    if plane.content_bounds.is_empty() || plane.rest_content_bounds.is_empty() || plane.motion_opacity <= NEAR_ALPHA_EPSILON {
        return None;
    }
    let pad = match ctx.quality {
        CameraResampleQuality::Bilinear => 2,
        CameraResampleQuality::Bicubic => 3,
    };
    let haze = ctx.track.eval_haze_at(ctx.frame);
    let active = evaluate_plane_samples(ctx.doc, ctx.track, plane, ctx.shutter, ctx.out_size, pad, haze);
    if active.is_empty() {
        return None;
    }
    let mut union_roi = Rect::EMPTY;
    for s in &active {
        union_roi = union_roi.union(&s.roi);
    }
    union_roi = union_roi.intersect(&ctx.doc.bounds());
    if union_roi.is_empty() || union_roi.intersect(&plane.content_bounds).is_empty() {
        return None;
    }

    let (blur_px, haze_factor, near_alpha) = average_plane_fx(&active);
    let preview_scale = (ctx.out_size.width.max(1) as f32 / ctx.doc.size.width.max(1) as f32)
        .min(ctx.out_size.height.max(1) as f32 / ctx.doc.size.height.max(1) as f32);
    let scaled_blur_px = blur_px * preview_scale;
    let screen_rect = compute_plane_screen_rect(plane, ctx.doc.size, ctx.out_size, &active, ctx.quality, scaled_blur_px);
    if screen_rect.is_empty() {
        return None;
    }

    let mip_level = select_mip_level(ctx.doc.size, ctx.out_size, &active, plane.rest_content_bounds, plane.world_affine);
    let (src_buf, map) = fetch_or_render_plane(ctx.doc, ctx.track, plane, ctx.out_size, mip_level, ctx.frame, ctx.frame_tag);
    let premul = resample_plane_premul(
        &src_buf,
        map,
        ctx.doc.size,
        plane.world_affine,
        &active,
        ctx.shutter.len(),
        ctx.out_size,
        screen_rect,
        ctx.quality,
    );
    let mut finished = apply_dof_blur_premul(premul, scaled_blur_px);
    finalize_plane_straight(&mut finished, haze_factor, haze.color_rgb, near_alpha * plane.motion_opacity);
    Some(finished)
}

/// Renders a 2.5D multiplane scene (excluding `ignore_camera` HUD layers) through `track`.
pub fn render_multiplane_frame_with_quality(
    doc: &Document,
    track: &CameraTrack,
    frame: usize,
    fps: f32,
    out_w: u32,
    out_h: u32,
    quality: CameraResampleQuality,
) -> Buffer {
    if out_w == 0 || out_h == 0 || doc.size.is_empty() {
        return Buffer::transparent(Rect::EMPTY);
    }
    let pixels = u64::from(out_w).saturating_mul(u64::from(out_h));
    if pixels > crate::MAX_RENDER_PIXELS {
        return Buffer::transparent(Rect::EMPTY);
    }

    let out_size = Size::new(out_w, out_h);
    let mut out = Buffer::transparent(Rect::from_size(out_size));
    let anim_fps = doc.timeline.as_ref().map_or(24.0, |t| if t.fps.is_finite() && t.fps > 0.0 { t.fps } else { 24.0 });
    let anim_duration = doc.timeline.as_ref().map_or(24, |t| t.duration.max(1));
    let planes = group_depth_planes(doc, track, frame, anim_fps, anim_duration);
    let particles_active = track.enabled && track.has_active_particles_at(frame);
    if planes.is_empty() && !particles_active {
        return out;
    }
    let shutter = collect_shutter_samples(track, frame, fps);
    let projected_particles = if particles_active {
        crate::particles::evaluate_particles_for_camera(doc.size, out_size, track, &shutter, frame, anim_fps, true)
    } else {
        Vec::new()
    };
    let mut p_cursor = 0usize;
    let ctx = RenderPlaneCtx { doc, track, shutter: &shutter, out_size, quality, frame, frame_tag: next_render_tag() };

    for plane in &planes {
        if p_cursor < projected_particles.len() {
            let mut end = p_cursor;
            while projected_particles.get(end).is_some_and(|pt| pt.z > plane.z_depth) {
                end += 1;
            }
            if end > p_cursor
                && let Some(slice) = projected_particles.get(p_cursor..end)
            {
                crate::particles::rasterize_particles(&mut out, slice);
                p_cursor = end;
            }
        }
        if plane.is_adjustment {
            apply_adjustment_plane(&ctx, plane, &mut out);
        } else if let Some(plane_buf) = render_single_plane(&ctx, plane) {
            if plane.blend == BlendMode::Normal {
                composite_straight_over_at(&mut out, &plane_buf);
            } else {
                composite_blend_over_at(&mut out, &plane_buf, plane.blend);
            }
        }
    }
    if p_cursor < projected_particles.len()
        && let Some(slice) = projected_particles.get(p_cursor..)
    {
        crate::particles::rasterize_particles(&mut out, slice);
    }
    out
}

/// Builds a [`GpuMultiplanePlan`] reusing the exact CPU multiplane grouping, shutter sampling,
/// sub-document extraction, and analytical 2.5D particle evaluation.
pub fn build_gpu_multiplane_plan(
    doc: &Document,
    track: &CameraTrack,
    frame: usize,
    fps: f32,
    out_size: Size,
) -> GpuMultiplanePlan {
    let anim_fps = doc.timeline.as_ref().map_or(24.0, |t| if t.fps.is_finite() && t.fps > 0.0 { t.fps } else { 24.0 });
    let anim_duration = doc.timeline.as_ref().map_or(24, |t| t.duration.max(1));
    let raw_planes = group_depth_planes(doc, track, frame, anim_fps, anim_duration);
    let shutter = collect_shutter_samples(track, frame, fps);
    let particles_active = track.enabled && track.has_active_particles_at(frame) && !out_size.is_empty() && !doc.size.is_empty();
    let particles = if particles_active {
        crate::particles::evaluate_particles_for_camera(doc.size, out_size, track, &shutter, frame, anim_fps, true)
    } else {
        Vec::new()
    };
    let strip_ignored = doc.has_camera_ignored_layers();
    let mut has_adjustment_plane = false;
    let mut planes = Vec::with_capacity(raw_planes.len());
    for mut plane in raw_planes {
        if plane.is_adjustment {
            has_adjustment_plane = true;
        }
        let has_anim_fx_or_puppet = plane_has_anim_fx(&plane.layers, 0) || plane_has_anim_puppet(&plane.layers, 0);
        let sub_doc = build_plane_document_owned(doc, track, &mut plane, frame, strip_ignored);
        planes.push(GpuDepthPlane {
            z_depth: plane.z_depth,
            maintain_size: plane.maintain_size,
            blend: plane.blend,
            is_adjustment: plane.is_adjustment,
            world_affine: plane.world_affine,
            motion_opacity: plane.motion_opacity,
            rest_content_bounds: plane.rest_content_bounds,
            content_bounds: plane.content_bounds,
            fingerprint: plane.fingerprint,
            is_static: plane.is_static,
            has_anim_fx_or_puppet,
            sub_doc,
        });
    }
    GpuMultiplanePlan { planes, shutter, particles, has_adjustment_plane }
}

#[cfg(test)]
mod tests {
    use photocraft_color::{ColorMode, PixelFormat, SampleType};
    use photocraft_doc::{CameraDof, CameraHaze, CameraKey, CameraMultiplane, LayerContent};
    use photocraft_raster::Surface;

    use super::*;

    fn test_cache_guard() -> std::sync::MutexGuard<'static, ()> {
        multiplane_test_guard()
    }

    fn make_rect_layer(name: &str, rect: Rect, color: [f32; 4], z_depth: f32, maintain_size: bool) -> Layer {
        let mut surf = Surface::new(PixelFormat::RGBA8);
        surf.fill_rect(rect, &color);
        let mut layer = Layer::new(name, LayerContent::Raster(surf));
        layer.z_depth = z_depth;
        layer.maintain_size = maintain_size;
        layer
    }

    fn centroid_x_for_channel(buf: &Buffer, channel: usize) -> f64 {
        let mut sum_x = 0.0f64;
        let mut sum_w = 0.0f64;
        for y in buf.rect.y0..buf.rect.y1 {
            for x in buf.rect.x0..buf.rect.x1 {
                let p = buf.get(x, y);
                let w = f64::from(p[channel] * p[3]);
                if w > 0.25 {
                    sum_x += f64::from(x) * w;
                    sum_w += w;
                }
            }
        }
        if sum_w > 0.0 { sum_x / sum_w } else { 0.0 }
    }

    #[test]
    fn test_multiplane_parallax_shifts_near_faster_than_far() {
        let _g = test_cache_guard();
        let size = Size::new(400, 120);
        let mut doc = Document::new("parallax", size, ColorMode::Rgb, SampleType::U8);

        // Near red patch on top half (Z = -200), far blue patch on bottom half (Z = +400), both centered at x = 200.
        let far = make_rect_layer("Far", Rect::from_xywh(190, 70, 20, 20), [0.0, 0.0, 1.0, 1.0], 400.0, true);
        let near = make_rect_layer("Near", Rect::from_xywh(190, 20, 20, 20), [1.0, 0.0, 0.0, 1.0], -200.0, true);
        doc.layers.push(far);
        doc.layers.push(near);

        let mut cam = CameraTrack {
            multiplane: CameraMultiplane { enabled: true, ..CameraMultiplane::default() },
            ..CameraTrack::default()
        };
        cam.set_key(CameraKey { frame: 0, x: 40.0, y: 0.0, zoom: 1.0, rotation: 0.0, ..CameraKey::default() });

        let out = render_multiplane_frame_with_quality(&doc, &cam, 0, 24.0, 400, 120, CameraResampleQuality::Bilinear);
        let near_x = centroid_x_for_channel(&out, 0);
        let far_x = centroid_x_for_channel(&out, 2);

        // Original center is ~199.5. Pan +40 shifts objects left; near must shift significantly further left than far.
        let near_shift = 199.5 - near_x;
        let far_shift = 199.5 - far_x;
        assert!(near_shift > 50.0, "expected near layer to shift > 50px, got {near_shift}");
        assert!(far_shift > 10.0 && far_shift < 35.0, "expected far layer moderate shift, got {far_shift}");
        assert!(
            near_shift > far_shift * 2.0,
            "near shift ({near_shift}) must be significantly larger than far shift ({far_shift})"
        );
    }

    #[test]
    fn test_multiplane_dof_blurs_out_of_focus_keeps_focused_sharp() {
        let _g = test_cache_guard();
        let size = Size::new(128, 128);
        let mut doc = Document::new("dof", size, ColorMode::Rgb, SampleType::U8);

        // Far out-of-focus square on left (Z = 600), focused square on right (Z = 0).
        let far = make_rect_layer("Far", Rect::from_xywh(20, 48, 24, 24), [0.0, 0.0, 1.0, 1.0], 600.0, true);
        let focused = make_rect_layer("Focus", Rect::from_xywh(84, 48, 24, 24), [1.0, 0.0, 0.0, 1.0], 0.0, true);
        doc.layers.push(far);
        doc.layers.push(focused);

        // (a) Small blur radius (<= 6px direct separable Gaussian path).
        let cam_small = CameraTrack {
            multiplane: CameraMultiplane {
                enabled: true,
                dof: CameraDof { enabled: true, focus_z: 0.0, focus_band: 50.0, aperture: 10.0, max_blur_radius: 4.0 },
                ..CameraMultiplane::default()
            },
            ..CameraTrack::default()
        };
        let out_small = render_multiplane_frame_with_quality(&doc, &cam_small, 0, 24.0, 128, 128, CameraResampleQuality::Bilinear);
        // Focused square edge stays crisp: inside (84, 60) is opaque, outside (83, 60) is transparent.
        assert!(out_small.get(84, 60)[3] > 0.99, "focused square interior must stay opaque");
        assert!(out_small.get(83, 60)[3] < 0.01, "focused square outside edge must remain sharp");
        // Out-of-focus square bleeds alpha across its boundary at (18, 60) (2px outside left edge x=20).
        let bleeds_small = out_small.get(18, 60)[3];
        assert!(bleeds_small > 0.05 && bleeds_small < 0.95, "small DoF should blur outside edge, got alpha={bleeds_small}");

        // (b) Large blur radius (> 12px downsampled fast path).
        let cam_large = CameraTrack {
            multiplane: CameraMultiplane {
                enabled: true,
                dof: CameraDof { enabled: true, focus_z: 0.0, focus_band: 50.0, aperture: 40.0, max_blur_radius: 18.0 },
                ..CameraMultiplane::default()
            },
            ..CameraTrack::default()
        };
        let out_large = render_multiplane_frame_with_quality(&doc, &cam_large, 0, 24.0, 128, 128, CameraResampleQuality::Bilinear);
        assert!(out_large.get(84, 60)[3] > 0.99, "focused square must stay sharp under large DoF");
        assert!(out_large.get(83, 60)[3] < 0.01, "focused edge must stay sharp under large DoF");
        // Large DoF bleeds much further (e.g. 6px outside edge at x=14).
        let bleeds_large = out_large.get(14, 60)[3];
        assert!(bleeds_large > 0.05, "large downsampled DoF should bleed far past edge, got alpha={bleeds_large}");
        assert!(
            out_large.get(14, 60)[3] > out_small.get(14, 60)[3] + 0.04,
            "large DoF must blur wider than small DoF"
        );
    }

    #[test]
    fn test_multiplane_haze_tints_far_preserves_transparent() {
        let _g = test_cache_guard();
        let size = Size::new(64, 64);
        let mut doc = Document::new("haze", size, ColorMode::Rgb, SampleType::U8);
        let far = make_rect_layer("FarRed", Rect::from_xywh(20, 20, 24, 24), [1.0, 0.0, 0.0, 1.0], 1000.0, true);
        doc.layers.push(far);

        let cam = CameraTrack {
            multiplane: CameraMultiplane {
                enabled: true,
                haze: CameraHaze { enabled: true, start_z: 100.0, end_z: 1000.0, density: 0.6, color_rgb: [0.0, 0.5, 1.0] },
                ..CameraMultiplane::default()
            },
            ..CameraTrack::default()
        };
        let out = render_multiplane_frame_with_quality(&doc, &cam, 0, 24.0, 64, 64, CameraResampleQuality::Bilinear);

        // Center pixel of pure red square shifts 60% toward [0.0, 0.5, 1.0] -> [0.4, 0.3, 0.6, 1.0].
        let center = out.get(32, 32);
        assert!((center[0] - 0.4).abs() < 0.03, "expected hazed R ~0.4, got {center:?}");
        assert!((center[1] - 0.3).abs() < 0.03, "expected hazed G ~0.3, got {center:?}");
        assert!((center[2] - 0.6).abs() < 0.03, "expected hazed B ~0.6, got {center:?}");
        assert!((center[3] - 1.0).abs() < 0.02, "expected opaque alpha, got {center:?}");

        // Transparent pixel outside the square must remain strictly alpha 0.0 with zero tint.
        let empty = out.get(4, 4);
        assert_eq!(empty, [0.0, 0.0, 0.0, 0.0], "transparent pixels must not be tinted by haze");
    }

    #[test]
    fn test_multiplane_near_clip_and_hud_pin() {
        let _g = test_cache_guard();
        let size = Size::new(128, 128);
        let mut doc = Document::new("near-clip-hud", size, ColorMode::Rgb, SampleType::U8);

        // ref_d = (50/36)*128 = 177.8; near_clip = 80 -> Z = -120 gives optical_distance = 57.8 <= 80 (culled).
        let clipped = make_rect_layer("TooClose", Rect::from_xywh(40, 40, 48, 48), [1.0, 0.0, 0.0, 1.0], -120.0, true);
        let mut hud = make_rect_layer("HUD", Rect::from_xywh(8, 8, 12, 12), [0.0, 1.0, 0.0, 1.0], 500.0, true);
        hud.ignore_camera = true;
        doc.layers.push(clipped);
        doc.layers.push(hud);

        let mut cam = CameraTrack {
            multiplane: CameraMultiplane {
                enabled: true,
                near_clip: 80.0,
                dof: CameraDof { enabled: true, focus_z: 0.0, focus_band: 10.0, aperture: 50.0, max_blur_radius: 16.0 },
                haze: CameraHaze { enabled: true, start_z: 0.0, end_z: 500.0, density: 0.8, color_rgb: [0.0, 0.0, 1.0] },
                ..CameraMultiplane::default()
            },
            ..CameraTrack::default()
        };
        cam.set_key(CameraKey { frame: 0, x: 30.0, y: 15.0, zoom: 1.0, rotation: 0.0, ..CameraKey::default() });

        let out = crate::camera::render_camera_frame_with_quality(&doc, &cam, 0, 24.0, 128, 128, CameraResampleQuality::Bilinear);

        // Near-clipped layer must be completely absent at center.
        assert_eq!(out.get(64, 64)[3], 0.0, "layer past near_clip must disappear");

        // HUD layer must remain pinned at (8..20, 8..20), sharp, unshifted, unblurred, and unhazed.
        let hud_px = out.get(12, 12);
        assert!(hud_px[0] < 0.01 && hud_px[1] > 0.99 && hud_px[2] < 0.01 && hud_px[3] > 0.99, "HUD must stay sharp & unhazed, got {hud_px:?}");
        assert!(out.get(7, 12)[3] < 0.01, "HUD edge must stay sharp and unblurred");
    }

    #[test]
    fn test_multiplane_cache_hits_and_bounded_eviction() {
        let _g = test_cache_guard();
        purge_multiplane_cache();
        assert_eq!(multiplane_cache_bytes(), 0);

        let size = Size::new(64, 64);
        let mut doc = Document::new("cache-test", size, ColorMode::Rgb, SampleType::U8);
        doc.layers.push(make_rect_layer("BG", Rect::from_xywh(0, 0, 64, 64), [0.2, 0.3, 0.8, 1.0], 300.0, true));
        doc.layers.push(make_rect_layer("FG", Rect::from_xywh(16, 16, 32, 32), [0.9, 0.2, 0.2, 1.0], -100.0, true));

        let cam = CameraTrack {
            multiplane: CameraMultiplane { enabled: true, ..CameraMultiplane::default() },
            ..CameraTrack::default()
        };

        // First render populates cache for both planes.
        let _ = render_multiplane_frame_with_quality(&doc, &cam, 0, 24.0, 64, 64, CameraResampleQuality::Bilinear);
        let bytes_after_first = multiplane_cache_bytes();
        assert!(bytes_after_first > 0, "first render must populate multiplane cache");
        assert!(bytes_after_first <= DEFAULT_MULTIPLANE_CACHE_BYTES);

        let hits_before = multiplane_cache().lock().unwrap_or_else(PoisonError::into_inner).hits;
        // Second identical render must hit the cache for both planes without growing memory.
        let _ = render_multiplane_frame_with_quality(&doc, &cam, 0, 24.0, 64, 64, CameraResampleQuality::Bilinear);
        let hits_after = multiplane_cache().lock().unwrap_or_else(PoisonError::into_inner).hits;
        assert!(hits_after >= hits_before + 2, "expected >= 2 cache hits on repeat render, got {}", hits_after - hits_before);
        assert_eq!(multiplane_cache_bytes(), bytes_after_first, "cache hits must not duplicate memory");

        // Verify bounded weighted-LRU eviction and current-frame pinning directly on MultiplaneCache.
        let one_buf = Arc::new(Buffer::transparent(Rect::from_xywh(0, 0, 16, 16)));
        let one_bytes = buffer_cache_bytes(&one_buf, 0);
        let budget = one_bytes * 2;
        let mut bounded = MultiplaneCache::new(budget);
        let mk_key = |fp: u64| PlaneCacheKey { doc_id: 1, fingerprint: fp, mip_level: 0, reduced_w: 0, reduced_h: 0 };

        // Insert 2 entries in frame 1 (fills 100% of budget).
        bounded.insert(mk_key(1), Arc::clone(&one_buf), 1, true, Vec::new());
        bounded.insert(mk_key(2), Arc::clone(&one_buf), 1, false, Vec::new());
        assert_eq!(bounded.bytes, budget);

        // Frame 1 pinning: inserting a 3rd entry during the SAME frame 1 must NOT evict pinned frame-1 entries.
        bounded.insert(mk_key(3), Arc::clone(&one_buf), 1, false, Vec::new());
        assert!(bounded.entries.contains_key(&mk_key(1)) && bounded.entries.contains_key(&mk_key(2)));
        assert!(bounded.bytes <= budget);

        // Frame 2: inserting entry 3 evicts the non-sticky entry (key 2) while preserving the static entry (key 1).
        bounded.insert(mk_key(3), Arc::clone(&one_buf), 2, false, Vec::new());
        assert!(bounded.bytes <= budget, "bounded cache must stay within budget");
        assert!(bounded.entries.contains_key(&mk_key(1)), "sticky static plane should be retained over non-sticky cel");
        assert!(!bounded.entries.contains_key(&mk_key(2)), "non-sticky plane should be evicted first");

        purge_multiplane_cache();
        assert_eq!(multiplane_cache_bytes(), 0, "purge must clear cache bytes to zero");
    }

    #[test]
    fn test_multiplane_parallax_ratio_no_squaring_and_dolly_z() {
        let _g = test_cache_guard();
        purge_multiplane_cache();
        let size = Size::new(400, 180);
        let mut doc = Document::new("parallax-ratio", size, ColorMode::Rgb, SampleType::U8);

        let mp_base = CameraMultiplane { enabled: true, ..CameraMultiplane::default() };
        let ref_d = mp_base.reference_distance(size.width as f32);

        // Z = 0 -> parallax 1.0; Z = -0.5*ref_d -> parallax 2.0; Z = +ref_d -> parallax 0.5 (all maintain_size = false).
        let base_layer = make_rect_layer("Base", Rect::from_xywh(190, 20, 20, 20), [0.0, 1.0, 0.0, 1.0], 0.0, false);
        let near_layer = make_rect_layer("Near", Rect::from_xywh(190, 75, 20, 20), [1.0, 0.0, 0.0, 1.0], -0.5 * ref_d, false);
        let far_layer = make_rect_layer("Far", Rect::from_xywh(190, 135, 20, 20), [0.0, 0.0, 1.0, 1.0], ref_d, false);
        doc.layers.push(far_layer);
        doc.layers.push(base_layer);
        doc.layers.push(near_layer);

        let mut cam = CameraTrack { multiplane: mp_base.clone(), ..CameraTrack::default() };
        cam.set_key(CameraKey { frame: 0, x: 20.0, y: 0.0, zoom: 1.0, rotation: 0.0, ..CameraKey::default() });

        let out = render_multiplane_frame_with_quality(&doc, &cam, 0, 24.0, 400, 180, CameraResampleQuality::Bilinear);
        let base_shift = 199.5 - centroid_x_for_channel(&out, 1);
        let near_shift = 199.5 - centroid_x_for_channel(&out, 0);
        let far_shift = 199.5 - centroid_x_for_channel(&out, 2);

        assert!((base_shift - 20.0).abs() < 1.5, "base Z=0 should shift ~20px, got {base_shift}");
        assert!(
            (near_shift / base_shift - 2.0).abs() < 0.15,
            "near parallax 2.0 must shift ~2x (not 4x): base={base_shift}, near={near_shift}"
        );
        assert!(
            (far_shift / base_shift - 0.5).abs() < 0.15,
            "far parallax 0.5 must shift ~0.5x (not 0.25x): base={base_shift}, far={far_shift}"
        );

        // Dolly Z with maintain_size = true: pan ratio must still track parallax_factor linearly without squaring.
        let mut doc_dolly = Document::new("dolly-z", size, ColorMode::Rgb, SampleType::U8);
        doc_dolly
            .layers
            .push(make_rect_layer("BaseMS", Rect::from_xywh(190, 30, 20, 20), [0.0, 1.0, 0.0, 1.0], 0.0, true));
        doc_dolly
            .layers
            .push(make_rect_layer("NearMS", Rect::from_xywh(190, 100, 20, 20), [1.0, 0.0, 0.0, 1.0], -150.0, true));

        let mut cam_dolly = CameraTrack {
            multiplane: CameraMultiplane { enabled: true, cam_z: 150.0, ..CameraMultiplane::default() },
            ..CameraTrack::default()
        };
        cam_dolly.set_key(CameraKey { frame: 0, x: 20.0, y: 0.0, zoom: 1.0, rotation: 0.0, ..CameraKey::default() });
        let dp = cam_dolly.multiplane.eval_depth_at(0);
        let p_base = cam_dolly.multiplane.project_layer(size.width as f32, 0.0, true, dp);
        let p_near = cam_dolly.multiplane.project_layer(size.width as f32, -150.0, true, dp);
        let expected_ratio = f64::from(p_near.parallax_factor / p_base.parallax_factor);

        let out_dolly = render_multiplane_frame_with_quality(&doc_dolly, &cam_dolly, 0, 24.0, 400, 180, CameraResampleQuality::Bilinear);
        let dolly_base = 199.5 - centroid_x_for_channel(&out_dolly, 1);
        let dolly_near = 199.5 - centroid_x_for_channel(&out_dolly, 0);
        assert!(
            ((dolly_near / dolly_base) - expected_ratio).abs() < 0.15,
            "Dolly Z maintain_size=true shift ratio {} must match parallax ratio {expected_ratio}",
            dolly_near / dolly_base
        );
    }

    #[test]
    fn test_multiplane_dof_blur_scales_proportionally_with_output_size() {
        let _g = test_cache_guard();
        purge_multiplane_cache();
        let size = Size::new(256, 128);
        let mut doc = Document::new("dof-scale", size, ColorMode::Rgb, SampleType::U8);
        doc.layers
            .push(make_rect_layer("Far", Rect::from_xywh(64, 32, 64, 64), [0.2, 0.5, 1.0, 1.0], 600.0, true));

        let cam = CameraTrack {
            multiplane: CameraMultiplane {
                enabled: true,
                dof: CameraDof { enabled: true, focus_z: 0.0, focus_band: 20.0, aperture: 40.0, max_blur_radius: 16.0 },
                ..CameraMultiplane::default()
            },
            ..CameraTrack::default()
        };

        let full = render_multiplane_frame_with_quality(&doc, &cam, 0, 24.0, 256, 128, CameraResampleQuality::Bilinear);
        let half = render_multiplane_frame_with_quality(&doc, &cam, 0, 24.0, 128, 64, CameraResampleQuality::Bilinear);

        // Matching relative distance (4px outside left edge in 256w == 2px outside left edge in 128w).
        let full_bleed = full.get(60, 64)[3];
        let half_bleed = half.get(30, 32)[3];
        assert!(full_bleed > 0.05 && full_bleed < 0.95, "expected partial DoF bleed at full-res, got {full_bleed}");
        assert!(
            (full_bleed - half_bleed).abs() < 0.12,
            "half-res DoF bleed ({half_bleed}) must match full-res ({full_bleed}) at the same relative offset"
        );

        let soft_ratio = |buf: &Buffer, row: i32| -> f64 {
            let mut soft = 0u32;
            for x in 0..buf.rect.x1 {
                let a = buf.get(x, row)[3];
                if a > 0.05 && a < 0.95 {
                    soft += 1;
                }
            }
            f64::from(soft) / f64::from(buf.rect.width().max(1))
        };
        let r_full = soft_ratio(&full, 64);
        let r_half = soft_ratio(&half, 32);
        assert!(
            (r_full - r_half).abs() < 0.04,
            "normalized DoF blur transition width must match across output sizes: full={r_full}, half={r_half}"
        );
    }

    #[test]
    fn test_multiplane_cache_hits_across_pan_zoom_focus_and_4k_reduced() {
        let _g = test_cache_guard();
        purge_multiplane_cache();

        let size = Size::new(128, 128);
        let mut doc = Document::new("cache-stable", size, ColorMode::Rgb, SampleType::U8);
        doc.layers
            .push(make_rect_layer("BG", Rect::from_xywh(16, 16, 96, 96), [0.2, 0.4, 0.8, 1.0], 300.0, true));
        doc.layers
            .push(make_rect_layer("FG", Rect::from_xywh(40, 40, 48, 48), [0.9, 0.2, 0.2, 1.0], -100.0, true));

        let mut cam = CameraTrack {
            multiplane: CameraMultiplane { enabled: true, ..CameraMultiplane::default() },
            ..CameraTrack::default()
        };
        let _ = render_multiplane_frame_with_quality(&doc, &cam, 0, 24.0, 128, 128, CameraResampleQuality::Bilinear);

        let snapshot = || {
            let c = multiplane_cache().lock().unwrap_or_else(PoisonError::into_inner);
            (c.hits, c.misses)
        };
        let (h0, m0) = snapshot();

        // Pan change -> 2 hits, 0 misses.
        cam.set_key(CameraKey { frame: 0, x: 18.0, y: -12.0, zoom: 1.0, rotation: 0.0, ..CameraKey::default() });
        let _ = render_multiplane_frame_with_quality(&doc, &cam, 0, 24.0, 128, 128, CameraResampleQuality::Bilinear);
        let (h1, m1) = snapshot();
        assert_eq!(m1, m0, "panning must not miss plane cache");
        assert!(h1 >= h0 + 2, "panning must hit both cached planes");

        // Zoom change (within mip 0) -> 2 hits, 0 misses.
        cam.set_key(CameraKey { frame: 0, x: 18.0, y: -12.0, zoom: 1.5, rotation: 0.0, ..CameraKey::default() });
        let _ = render_multiplane_frame_with_quality(&doc, &cam, 0, 24.0, 128, 128, CameraResampleQuality::Bilinear);
        let (h2, m2) = snapshot();
        assert_eq!(m2, m1, "zooming within mip 0 must not miss plane cache");
        assert!(h2 >= h1 + 2, "zooming must hit both cached planes");

        // Dolly Z + Focus Z change -> 2 hits, 0 misses.
        cam.multiplane.cam_z = 60.0;
        cam.multiplane.dof = CameraDof { enabled: true, focus_z: 200.0, focus_band: 30.0, aperture: 25.0, max_blur_radius: 10.0 };
        let _ = render_multiplane_frame_with_quality(&doc, &cam, 0, 24.0, 128, 128, CameraResampleQuality::Bilinear);
        let (h3, m3) = snapshot();
        assert_eq!(m3, m2, "Dolly Z and Focus Z changes must not miss plane cache");
        assert!(h3 >= h2 + 2, "Dolly Z and Focus Z changes must hit both cached planes");

        // Oversized (> 4 MP) plane must populate and hit MultiplaneCache via quantized reduced dimensions.
        purge_multiplane_cache();
        let big_size = Size::new(2560, 1700);
        assert!(u64::from(big_size.width) * u64::from(big_size.height) > CROP_RENDER_MAX_PIXELS);
        let mut big_doc = Document::new("cache-4k", big_size, ColorMode::Rgb, SampleType::U8);
        let fill = Layer::new("BigFill", LayerContent::Fill(photocraft_doc::Fill::Solid(photocraft_color::Color::rgb(0.3, 0.5, 0.7))));
        big_doc.layers.push(fill);

        let mut big_cam = CameraTrack {
            multiplane: CameraMultiplane { enabled: true, ..CameraMultiplane::default() },
            ..CameraTrack::default()
        };
        let (_hb0, mb0) = snapshot();
        let _ = render_multiplane_frame_with_quality(&big_doc, &big_cam, 0, 24.0, 256, 170, CameraResampleQuality::Bilinear);
        let (hb1, mb1) = snapshot();
        assert!(mb1 > mb0, "first >4MP render should record a cache miss");
        assert!(multiplane_cache_bytes() > 0, ">4MP reduced plane must be inserted into MultiplaneCache");

        big_cam.set_key(CameraKey { frame: 0, x: 120.0, y: -40.0, zoom: 1.2, rotation: 0.0, ..CameraKey::default() });
        let _ = render_multiplane_frame_with_quality(&big_doc, &big_cam, 0, 24.0, 256, 170, CameraResampleQuality::Bilinear);
        let (hb2, mb2) = snapshot();
        assert_eq!(mb2, mb1, "repeat >4MP render after pan/zoom must not miss");
        assert!(hb2 > hb1, "repeat >4MP render must hit MultiplaneCache");
        purge_multiplane_cache();
    }

    #[test]
    fn test_multiplane_z_sort_group_children_blend_modes_and_adjustment() {
        let _g = test_cache_guard();
        purge_multiplane_cache();

        // (a) Negative-Z layer lower in doc.layers renders in front of positive-Z layer higher in doc.layers.
        let mut z_doc = Document::new("z-sort", Size::new(64, 64), ColorMode::Rgb, SampleType::U8);
        z_doc
            .layers
            .push(make_rect_layer("NearBelow", Rect::from_xywh(16, 16, 32, 32), [1.0, 0.0, 0.0, 1.0], -200.0, true));
        z_doc
            .layers
            .push(make_rect_layer("FarAbove", Rect::from_xywh(16, 16, 32, 32), [0.0, 0.0, 1.0, 1.0], 300.0, true));
        let cam_idle = CameraTrack {
            multiplane: CameraMultiplane { enabled: true, ..CameraMultiplane::default() },
            ..CameraTrack::default()
        };
        let z_out = render_multiplane_frame_with_quality(&z_doc, &cam_idle, 0, 24.0, 64, 64, CameraResampleQuality::Bilinear);
        let mid = z_out.get(32, 32);
        assert!(mid[0] > 0.95 && mid[2] < 0.05, "negative-Z layer must render in front of positive-Z layer, got {mid:?}");

        // (b) Mixed-Z children inside a PassThrough Group receive independent parallax.
        let mut grp_doc = Document::new("group-parallax", Size::new(400, 120), ColorMode::Rgb, SampleType::U8);
        let g_far = make_rect_layer("GFar", Rect::from_xywh(190, 70, 20, 20), [0.0, 1.0, 0.0, 1.0], 400.0, true);
        let g_near = make_rect_layer("GNear", Rect::from_xywh(190, 20, 20, 20), [1.0, 0.0, 0.0, 1.0], -200.0, true);
        grp_doc.layers.push(Layer::group("MixedGroup", vec![g_far, g_near]));
        let mut cam_pan = CameraTrack {
            multiplane: CameraMultiplane { enabled: true, ..CameraMultiplane::default() },
            ..CameraTrack::default()
        };
        cam_pan.set_key(CameraKey { frame: 0, x: 40.0, y: 0.0, zoom: 1.0, rotation: 0.0, ..CameraKey::default() });
        let grp_out = render_multiplane_frame_with_quality(&grp_doc, &cam_pan, 0, 24.0, 400, 120, CameraResampleQuality::Bilinear);
        let g_near_shift = 199.5 - centroid_x_for_channel(&grp_out, 0);
        let g_far_shift = 199.5 - centroid_x_for_channel(&grp_out, 1);
        assert!(
            g_near_shift > g_far_shift * 2.0,
            "mixed-Z PassThrough group children must parallax independently: near={g_near_shift}, far={g_far_shift}"
        );

        // (c) Non-Normal BlendModes (Multiply and Screen) at distinct Z preserve blend math.
        let mut blend_doc = Document::new("blend-z", Size::new(64, 64), ColorMode::Rgb, SampleType::U8);
        blend_doc
            .layers
            .push(make_rect_layer("Backdrop", Rect::from_xywh(0, 0, 64, 64), [0.8, 0.5, 0.2, 1.0], 300.0, true));
        let mut mul = make_rect_layer("Mul", Rect::from_xywh(4, 4, 24, 56), [0.5, 0.5, 0.5, 1.0], 0.0, true);
        mul.blend = BlendMode::Multiply;
        let mut scr = make_rect_layer("Scr", Rect::from_xywh(36, 4, 24, 56), [0.5, 0.5, 0.5, 1.0], -100.0, true);
        scr.blend = BlendMode::Screen;
        blend_doc.layers.push(mul);
        blend_doc.layers.push(scr);
        let blend_out = render_multiplane_frame_with_quality(&blend_doc, &cam_idle, 0, 24.0, 64, 64, CameraResampleQuality::Bilinear);
        let mul_px = blend_out.get(16, 32);
        assert!(
            (mul_px[0] - 0.4).abs() < 0.03 && (mul_px[1] - 0.25).abs() < 0.03 && (mul_px[2] - 0.1).abs() < 0.03,
            "Multiply plane must preserve blend math, got {mul_px:?}"
        );
        let scr_px = blend_out.get(48, 32);
        assert!(
            (scr_px[0] - 0.9).abs() < 0.03 && (scr_px[1] - 0.75).abs() < 0.03 && (scr_px[2] - 0.6).abs() < 0.03,
            "Screen plane must preserve blend math, got {scr_px:?}"
        );

        // (d) Unclipped Invert adjustment layer modifies layers behind it while leaving closer layers untouched.
        let mut adj_doc = Document::new("adj-z", Size::new(64, 64), ColorMode::Rgb, SampleType::U8);
        adj_doc
            .layers
            .push(make_rect_layer("Behind", Rect::from_xywh(0, 0, 64, 64), [0.2, 0.4, 0.8, 1.0], 200.0, true));
        let mut invert = Layer::new("Invert", LayerContent::Adjustment(photocraft_doc::Adjustment::Invert));
        invert.z_depth = 0.0;
        adj_doc.layers.push(invert);
        adj_doc
            .layers
            .push(make_rect_layer("InFront", Rect::from_xywh(40, 20, 20, 20), [0.2, 0.8, 0.1, 1.0], -200.0, true));
        let adj_out = render_multiplane_frame_with_quality(&adj_doc, &cam_idle, 0, 24.0, 64, 64, CameraResampleQuality::Bilinear);
        let inverted_bg = adj_out.get(10, 10);
        assert!(
            (inverted_bg[0] - 0.8).abs() < 0.03 && (inverted_bg[1] - 0.6).abs() < 0.03 && (inverted_bg[2] - 0.2).abs() < 0.03,
            "unclipped Invert adjustment must invert layers behind it, got {inverted_bg:?}"
        );
        let front_px = adj_out.get(50, 30);
        assert!(
            (front_px[0] - 0.2).abs() < 0.03 && (front_px[1] - 0.8).abs() < 0.03 && (front_px[2] - 0.1).abs() < 0.03,
            "layer in front of Invert adjustment must remain uninverted, got {front_px:?}"
        );
    }

    #[test]
    fn test_multiplane_layer_motion_dynamic_z_and_cache_hits() {
        use photocraft_doc::{AnimChannelId, AnimFxTiming, AnimFxWave, CameraInterp, LayerAnimFx, LayerMotion, ScalarKey, Timeline};

        let _g = test_cache_guard();
        purge_multiplane_cache();

        let snapshot = || {
            let c = multiplane_cache().lock().unwrap_or_else(PoisonError::into_inner);
            (c.hits, c.misses)
        };

        // (a) Keying DepthZ shifts parallax speed between frames (far at frame 0 vs near at frame 10).
        let mut z_doc = Document::new("mp-dyn-z", Size::new(400, 120), ColorMode::Rgb, SampleType::U8);
        z_doc.timeline = Some(Timeline { fps: 24.0, duration: 24, current: 0, work_start: 0, work_end: 24, ..Default::default() });
        let mut z_layer = make_rect_layer("DynZ", Rect::from_xywh(190, 50, 20, 20), [1.0, 0.0, 0.0, 1.0], 0.0, true);
        let mut z_motion = LayerMotion::default();
        z_motion.set_key(AnimChannelId::DepthZ, ScalarKey { frame: 0, value: 400.0, interp: CameraInterp::Hold, breakdown: false });
        z_motion.set_key(AnimChannelId::DepthZ, ScalarKey { frame: 10, value: -200.0, interp: CameraInterp::Hold, breakdown: false });
        z_layer.anim_motion = Some(Box::new(z_motion));
        z_doc.layers.push(z_layer);

        let mut cam_pan = CameraTrack {
            multiplane: CameraMultiplane { enabled: true, ..CameraMultiplane::default() },
            ..CameraTrack::default()
        };
        cam_pan.set_key(CameraKey { frame: 0, x: 40.0, y: 0.0, zoom: 1.0, rotation: 0.0, ..CameraKey::default() });

        let out_far = render_multiplane_frame_with_quality(&z_doc, &cam_pan, 0, 24.0, 400, 120, CameraResampleQuality::Bilinear);
        let out_near = render_multiplane_frame_with_quality(&z_doc, &cam_pan, 10, 24.0, 400, 120, CameraResampleQuality::Bilinear);
        let far_shift = 199.5 - centroid_x_for_channel(&out_far, 0);
        let near_shift = 199.5 - centroid_x_for_channel(&out_near, 0);
        assert!(
            near_shift > far_shift * 2.0,
            "keyed DepthZ must shift parallax speed between far ({far_shift}) and near ({near_shift})"
        );

        // (b) Keying PosX/Rotation/Opacity transforms & fades in one resample with zero extra MultiplaneCache misses.
        purge_multiplane_cache();
        let mut xf_doc = Document::new("mp-xf-cache", Size::new(128, 128), ColorMode::Rgb, SampleType::U8);
        xf_doc.timeline = Some(Timeline { fps: 24.0, duration: 24, current: 0, work_start: 0, work_end: 24, ..Default::default() });
        let mut xf_layer = make_rect_layer("Mover", Rect::from_xywh(24, 48, 20, 12), [0.2, 0.9, 0.3, 1.0], 0.0, true);
        let mut xf_motion = LayerMotion { enabled: true, pivot: Some([34.0, 54.0]), ..Default::default() };
        xf_motion.set_key(AnimChannelId::PosX, ScalarKey { frame: 0, value: 0.0, interp: CameraInterp::Hold, breakdown: false });
        xf_motion.set_key(AnimChannelId::PosX, ScalarKey { frame: 4, value: 40.0, interp: CameraInterp::Hold, breakdown: false });
        xf_motion.set_key(AnimChannelId::Rotation, ScalarKey { frame: 0, value: 0.0, interp: CameraInterp::Hold, breakdown: false });
        xf_motion.set_key(AnimChannelId::Rotation, ScalarKey { frame: 4, value: 90.0, interp: CameraInterp::Hold, breakdown: false });
        xf_motion.set_key(AnimChannelId::Opacity, ScalarKey { frame: 0, value: 1.0, interp: CameraInterp::Hold, breakdown: false });
        xf_motion.set_key(AnimChannelId::Opacity, ScalarKey { frame: 4, value: 0.5, interp: CameraInterp::Hold, breakdown: false });
        xf_layer.anim_motion = Some(Box::new(xf_motion));
        xf_doc.layers.push(xf_layer);

        let cam_idle = CameraTrack {
            multiplane: CameraMultiplane { enabled: true, ..CameraMultiplane::default() },
            ..CameraTrack::default()
        };
        let f0 = render_multiplane_frame_with_quality(&xf_doc, &cam_idle, 0, 24.0, 128, 128, CameraResampleQuality::Bilinear);
        let (h0, m0) = snapshot();
        let f4 = render_multiplane_frame_with_quality(&xf_doc, &cam_idle, 4, 24.0, 128, 128, CameraResampleQuality::Bilinear);
        let (h1, m1) = snapshot();
        assert_eq!(m1, m0, "transform/opacity keyframes must reuse cached rest-pose plane with zero extra misses");
        assert!(h1 > h0, "frame 4 must hit MultiplaneCache");

        assert!(f0.get(34, 54)[3] > 0.95, "frame 0 should be opaque at rest center");
        assert!(f4.get(34, 54)[3] < 0.05, "frame 4 should move away from rest center");
        let moved_px = f4.get(74, 54);
        assert!(
            moved_px[1] > 0.85 && (moved_px[3] - 0.5).abs() < 0.05,
            "frame 4 should render rotated & faded to alpha ~0.5 at (74, 54), got {moved_px:?}"
        );

        // (c) Keyed FxWaveAmplitude invalidates MultiplaneCache properly across frames.
        purge_multiplane_cache();
        let mut fx_doc = Document::new("mp-fx-key", Size::new(64, 64), ColorMode::Rgb, SampleType::U8);
        fx_doc.timeline = Some(Timeline { fps: 24.0, duration: 24, current: 0, work_start: 0, work_end: 24, ..Default::default() });
        let mut fx_layer = make_rect_layer("Wavy", Rect::from_xywh(28, 10, 8, 44), [1.0, 0.4, 0.1, 1.0], 0.0, true);
        fx_layer.anim_fx = Some(Box::new(LayerAnimFx {
            enabled: true,
            timing: AnimFxTiming { speed: 0.0, phase_offset: 0.25, seamless_loop: false, ..Default::default() },
            wave: AnimFxWave { enabled: true, amplitude_px: 0.0, wavelength_px: 32.0, frequency_hz: 1.0, angle_deg: 90.0, ..Default::default() },
            ..Default::default()
        }));
        let mut fx_motion = LayerMotion::default();
        fx_motion.set_key(AnimChannelId::FxWaveAmplitude, ScalarKey { frame: 0, value: 0.0, interp: CameraInterp::Hold, breakdown: false });
        fx_motion.set_key(AnimChannelId::FxWaveAmplitude, ScalarKey { frame: 4, value: 12.0, interp: CameraInterp::Hold, breakdown: false });
        fx_layer.anim_motion = Some(Box::new(fx_motion));
        fx_doc.layers.push(fx_layer);

        let fx0 = render_multiplane_frame_with_quality(&fx_doc, &cam_idle, 0, 24.0, 64, 64, CameraResampleQuality::Bilinear);
        let (_, mf0) = snapshot();
        let fx4 = render_multiplane_frame_with_quality(&fx_doc, &cam_idle, 4, 24.0, 64, 64, CameraResampleQuality::Bilinear);
        let (_, mf4) = snapshot();
        assert!(mf4 > mf0, "keyed FxWaveAmplitude change must invalidate MultiplaneCache");
        let fx_diff = fx0
            .px
            .iter()
            .zip(&fx4.px)
            .flat_map(|(a, b)| (0..4).map(move |c| (a[c] - b[c]).abs()))
            .fold(0.0f32, f32::max);
        assert!(fx_diff > 0.25, "keyed FxWaveAmplitude must alter multiplane output, diff={fx_diff}");
        purge_multiplane_cache();
    }

    #[test]
    fn test_multiplane_line_boil_hits_cache_within_hold_step_and_invalidates_on_step() {
        use photocraft_doc::{AnimFxLineBoil, LayerAnimFx, Timeline};

        let _g = test_cache_guard();
        purge_multiplane_cache();

        let snapshot = || {
            let c = multiplane_cache().lock().unwrap_or_else(PoisonError::into_inner);
            (c.hits, c.misses)
        };

        let mut doc = Document::new("mp-boil-cache", Size::new(64, 64), ColorMode::Rgb, SampleType::U8);
        doc.timeline = Some(Timeline { fps: 24.0, duration: 24, current: 0, work_start: 0, work_end: 24, ..Default::default() });
        let mut layer = make_rect_layer("Ink", Rect::from_xywh(16, 16, 32, 32), [0.1, 0.1, 0.1, 1.0], 0.0, true);
        layer.anim_fx = Some(Box::new(LayerAnimFx {
            enabled: true,
            line_boil: AnimFxLineBoil { enabled: true, amplitude_px: 4.0, scale_px: 16.0, hold_frames: 2, loop_steps: 3, seed: 1 },
            ..Default::default()
        }));
        doc.layers.push(layer);

        let cam_idle = CameraTrack {
            multiplane: CameraMultiplane { enabled: true, ..CameraMultiplane::default() },
            ..CameraTrack::default()
        };

        let f0 = render_multiplane_frame_with_quality(&doc, &cam_idle, 0, 24.0, 64, 64, CameraResampleQuality::Bilinear);
        let (h0, m0) = snapshot();
        let f1 = render_multiplane_frame_with_quality(&doc, &cam_idle, 1, 24.0, 64, 64, CameraResampleQuality::Bilinear);
        let (h1, m1) = snapshot();
        assert_eq!(m1, m0, "held line-boil frame 1 must reuse cached plane with 0 extra misses even when timing.speed == 1.0");
        assert!(h1 > h0, "held line-boil frame 1 must hit MultiplaneCache");
        assert_eq!(f0.px, f1.px, "held line-boil frames 0 and 1 must produce identical pixels");

        let f2 = render_multiplane_frame_with_quality(&doc, &cam_idle, 2, 24.0, 64, 64, CameraResampleQuality::Bilinear);
        let (_, m2) = snapshot();
        assert!(m2 > m1, "crossing line-boil hold step at frame 2 must miss MultiplaneCache");
        let diff = f0
            .px
            .iter()
            .zip(&f2.px)
            .flat_map(|(a, b)| (0..4).map(move |c| (a[c] - b[c]).abs()))
            .fold(0.0f32, f32::max);
        assert!(diff > 0.1, "crossing line-boil hold step must produce visibly different pixels, diff={diff}");
        purge_multiplane_cache();
    }

    #[test]
    fn multiplane_tight_screen_roi_matches_full_frame_and_skips_draft_anim_fx_cache() {
        use photocraft_doc::{AnimFxTiming, AnimFxWave, LayerAnimFx, Timeline};

        let _g = test_cache_guard();
        purge_multiplane_cache();

        // 1. Small off-center layer with DoF blur + Haze renders cleanly without clipping DoF halo.
        let size = Size::new(128, 128);
        let mut doc = Document::new("mp-tight-roi", size, ColorMode::Rgb, SampleType::U8);
        let patch = make_rect_layer("OffCenter", Rect::from_xywh(88, 76, 16, 16), [1.0, 0.0, 0.0, 1.0], 600.0, true);
        doc.layers.push(patch);

        let cam = CameraTrack {
            multiplane: CameraMultiplane {
                enabled: true,
                dof: CameraDof { enabled: true, focus_z: 0.0, focus_band: 20.0, aperture: 35.0, max_blur_radius: 14.0 },
                haze: CameraHaze { enabled: true, start_z: 100.0, end_z: 1000.0, density: 0.5, color_rgb: [0.0, 0.5, 1.0] },
                ..CameraMultiplane::default()
            },
            ..CameraTrack::default()
        };

        let planes = group_depth_planes(&doc, &cam, 0, 24.0, 24);
        assert_eq!(planes.len(), 1);
        let shutter = collect_shutter_samples(&cam, 0, 24.0);
        let samples = evaluate_plane_samples(&doc, &cam, &planes[0], &shutter, size, 2, cam.multiplane.haze);
        let (blur_px, _, _) = average_plane_fx(&samples);
        let screen_rect = compute_plane_screen_rect(&planes[0], size, size, &samples, CameraResampleQuality::Bilinear, blur_px);
        assert!(
            screen_rect.width() < size.width && screen_rect.height() < size.height,
            "tight screen ROI must be strictly smaller than full frame, got {screen_rect:?}"
        );

        let out = render_multiplane_frame_with_quality(&doc, &cam, 0, 24.0, 128, 128, CameraResampleQuality::Bilinear);
        for p in &out.px {
            assert!(p.iter().all(|c| c.is_finite() && (0.0..=1.0).contains(c)), "invalid pixel {p:?}");
        }
        let center = out.get(96, 84);
        assert!(center[3] > 0.7 && center[2] > 0.15, "center should show hazed red patch, got {center:?}");
        let left_halo = out.get(83, 84);
        let right_halo = out.get(108, 84);
        assert!(left_halo[3] > 0.03 && left_halo[3] < 0.9, "left DoF halo must not be clipped, got {left_halo:?}");
        assert!(right_halo[3] > 0.03 && right_halo[3] < 0.9, "right DoF halo must not be clipped, got {right_halo:?}");
        assert_eq!(out.get(4, 4), [0.0; 4], "far outside tight ROI must remain transparent");

        // 2. InteractiveDraftGuard bypasses MultiplaneCache for Anim FX planes while caching static planes.
        purge_multiplane_cache();
        let mut draft_doc = Document::new("mp-draft-cache", Size::new(64, 64), ColorMode::Rgb, SampleType::U8);
        draft_doc.timeline = Some(Timeline { fps: 24.0, duration: 24, current: 0, work_start: 0, work_end: 24, ..Default::default() });
        let static_bg = make_rect_layer("StaticBG", Rect::from_xywh(8, 8, 24, 24), [0.2, 0.5, 0.8, 1.0], 300.0, true);
        let mut fx_fg = make_rect_layer("AnimFxFG", Rect::from_xywh(32, 32, 24, 24), [0.9, 0.3, 0.1, 1.0], -100.0, true);
        fx_fg.anim_fx = Some(Box::new(LayerAnimFx {
            enabled: true,
            timing: AnimFxTiming { speed: 1.0, phase_offset: 0.25, seamless_loop: false, ..Default::default() },
            wave: AnimFxWave { enabled: true, amplitude_px: 4.0, wavelength_px: 24.0, frequency_hz: 1.0, ..Default::default() },
            ..Default::default()
        }));
        draft_doc.layers.push(static_bg);
        draft_doc.layers.push(fx_fg);

        let cam_idle = CameraTrack {
            multiplane: CameraMultiplane { enabled: true, ..CameraMultiplane::default() },
            ..CameraTrack::default()
        };

        {
            let _draft = crate::anim_fx::InteractiveDraftGuard::enter();
            let _ = render_multiplane_frame_with_quality(&draft_doc, &cam_idle, 0, 24.0, 64, 64, CameraResampleQuality::Bilinear);
            let (h1, m1) = multiplane_cache_stats();
            assert_eq!((h1, m1), (0, 1), "draft render must cache only static plane and skip Anim FX plane cache");

            let _ = render_multiplane_frame_with_quality(&draft_doc, &cam_idle, 0, 24.0, 64, 64, CameraResampleQuality::Bilinear);
            let (h2, m2) = multiplane_cache_stats();
            assert_eq!((h2, m2), (1, 1), "repeat draft render must hit static plane while skipping Anim FX cache");
        }

        // Outside InteractiveDraftGuard, Anim FX plane populates cache cleanly and hits on repeat.
        let _ = render_multiplane_frame_with_quality(&draft_doc, &cam_idle, 0, 24.0, 64, 64, CameraResampleQuality::Bilinear);
        let (h3, m3) = multiplane_cache_stats();
        assert_eq!((h3, m3), (2, 2), "non-draft render must hit static plane and miss+insert full-res Anim FX plane");

        let _ = render_multiplane_frame_with_quality(&draft_doc, &cam_idle, 0, 24.0, 64, 64, CameraResampleQuality::Bilinear);
        let (h4, m4) = multiplane_cache_stats();
        assert_eq!((h4, m4), (4, 2), "repeat non-draft render must hit both static and Anim FX planes");

        purge_multiplane_cache();
    }

    #[test]
    fn multiplane_draft_bypasses_puppet_cache_and_large_dof_pad_preserves_outer_halo() {
        use photocraft_doc::puppet::MAX_PUPPET_COORD_PX;
        use photocraft_doc::{CameraInterp, LayerPuppet, ScalarKey, Timeline};

        let _g = test_cache_guard();
        purge_multiplane_cache();

        // 1. InteractiveDraftGuard bypasses MultiplaneCache for animated Puppet planes while caching static planes.
        let mut draft_doc = Document::new("mp-draft-puppet", Size::new(64, 64), ColorMode::Rgb, SampleType::U8);
        draft_doc.timeline = Some(Timeline { fps: 24.0, duration: 24, current: 0, work_start: 0, work_end: 24, ..Default::default() });
        let static_bg = make_rect_layer("StaticBG", Rect::from_xywh(8, 8, 24, 24), [0.2, 0.5, 0.8, 1.0], 300.0, true);
        let mut puppet_fg = make_rect_layer("PuppetFG", Rect::from_xywh(24, 24, 32, 32), [0.9, 0.3, 0.1, 1.0], -100.0, true);
        let mut rig = LayerPuppet::default();
        let _anchor = rig.add_pin([30.0, 40.0], Some("Anchor".into())).expect("anchor");
        let tip = rig.add_pin([50.0, 40.0], Some("Tip".into())).expect("tip");
        if let Some(pin) = rig.pin_mut(tip) {
            pin.dy.set_key(
                ScalarKey { frame: 0, value: -6.0, interp: CameraInterp::Hold, breakdown: false },
                0.0,
                -MAX_PUPPET_COORD_PX,
                MAX_PUPPET_COORD_PX,
            );
        }
        puppet_fg.anim_puppet = Some(Box::new(rig));
        assert!(puppet_fg.has_active_anim_puppet(), "puppet rig must be active");
        draft_doc.layers.push(static_bg);
        draft_doc.layers.push(puppet_fg);

        let cam_idle = CameraTrack {
            multiplane: CameraMultiplane { enabled: true, ..CameraMultiplane::default() },
            ..CameraTrack::default()
        };

        let (h0, m0) = multiplane_cache_stats();
        {
            let _draft = crate::anim_fx::InteractiveDraftGuard::enter();
            let _ = render_multiplane_frame_with_quality(&draft_doc, &cam_idle, 0, 24.0, 64, 64, CameraResampleQuality::Bilinear);
            let (h1, m1) = multiplane_cache_stats();
            assert_eq!(
                (h1 - h0, m1 - m0),
                (0, 1),
                "draft render must cache only static plane and skip Puppet plane cache"
            );

            let _ = render_multiplane_frame_with_quality(&draft_doc, &cam_idle, 0, 24.0, 64, 64, CameraResampleQuality::Bilinear);
            let (h2, m2) = multiplane_cache_stats();
            assert_eq!(
                (h2 - h0, m2 - m0),
                (1, 1),
                "repeat draft render must hit static plane while skipping Puppet cache"
            );
        }

        // Outside InteractiveDraftGuard, Puppet plane populates cache cleanly and hits on repeat.
        let _ = render_multiplane_frame_with_quality(&draft_doc, &cam_idle, 0, 24.0, 64, 64, CameraResampleQuality::Bilinear);
        let (h3, m3) = multiplane_cache_stats();
        assert_eq!(
            (h3 - h0, m3 - m0),
            (2, 2),
            "non-draft render must hit static plane and populate Puppet plane cache"
        );

        let _ = render_multiplane_frame_with_quality(&draft_doc, &cam_idle, 0, 24.0, 64, 64, CameraResampleQuality::Bilinear);
        let (h4, m4) = multiplane_cache_stats();
        assert_eq!(
            (h4 - h0, m4 - m0),
            (4, 2),
            "repeat non-draft render must hit both static and Puppet planes"
        );

        // 2. Large DoF blur radius (60px) expands screen ROI beyond 68px and preserves smooth outer halo.
        purge_multiplane_cache();
        let size = Size::new(256, 256);
        let mut dof_doc = Document::new("mp-large-dof", size, ColorMode::Rgb, SampleType::U8);
        let patch_rect = Rect::from_xywh(104, 104, 32, 32);
        let patch = make_rect_layer("OffCenterLargeDof", patch_rect, [1.0, 0.25, 0.1, 1.0], 600.0, true);
        dof_doc.layers.push(patch);

        let cam_dof = CameraTrack {
            multiplane: CameraMultiplane {
                enabled: true,
                dof: CameraDof { enabled: true, focus_z: 0.0, focus_band: 0.0, aperture: 120.0, max_blur_radius: 60.0 },
                ..CameraMultiplane::default()
            },
            ..CameraTrack::default()
        };

        let planes = group_depth_planes(&dof_doc, &cam_dof, 0, 24.0, 24);
        assert_eq!(planes.len(), 1);
        let shutter = collect_shutter_samples(&cam_dof, 0, 24.0);
        let samples = evaluate_plane_samples(&dof_doc, &cam_dof, &planes[0], &shutter, size, 2, cam_dof.multiplane.haze);
        let (blur_px, _, _) = average_plane_fx(&samples);
        assert!(blur_px > 42.0, "expected large DoF blur > 42px, got {blur_px}");
        let screen_rect = compute_plane_screen_rect(&planes[0], size, size, &samples, CameraResampleQuality::Bilinear, blur_px);
        let left_expand = patch_rect.x0 - screen_rect.x0;
        let right_expand = screen_rect.x1 - patch_rect.x1;
        let top_expand = patch_rect.y0 - screen_rect.y0;
        let bottom_expand = screen_rect.y1 - patch_rect.y1;
        assert!(
            left_expand > 68 && right_expand > 68 && top_expand > 68 && bottom_expand > 68,
            "large DoF screen_rect must expand > 68px around patch: {screen_rect:?} (expands: L={left_expand}, R={right_expand}, T={top_expand}, B={bottom_expand})"
        );

        let out = render_multiplane_frame_with_quality(&dof_doc, &cam_dof, 0, 24.0, 256, 256, CameraResampleQuality::Bilinear);
        for p in &out.px {
            assert!(p.iter().all(|c| c.is_finite() && (0.0..=1.0).contains(c)), "invalid pixel {p:?}");
        }
        // Beyond the old 68px clamp (74px from left/right patch edges), outer DoF halo must remain non-zero and smooth.
        let y_mid = 120;
        let outer_left = out.get(patch_rect.x0 - 74, y_mid)[3];
        let outer_right = out.get(patch_rect.x1 + 73, y_mid)[3];
        assert!(outer_left > 1e-4, "left outer DoF halo past 68px must not be clipped, got {outer_left}");
        assert!(outer_right > 1e-4, "right outer DoF halo past 68px must not be clipped, got {outer_right}");
        for x in (patch_rect.x0 - 76)..(patch_rect.x0 - 60) {
            let a0 = out.get(x, y_mid)[3];
            let a1 = out.get(x + 1, y_mid)[3];
            assert!(
                (a1 - a0).abs() < 0.01 && a1 + 1e-5 >= a0,
                "outer DoF falloff around 68px boundary must be smooth at x={x}: a0={a0}, a1={a1}"
            );
        }

        purge_multiplane_cache();
    }

    #[test]
    fn build_gpu_multiplane_plan_preserves_z_order_shutter_and_adjustment_flag() {
        use photocraft_doc::{Adjustment, CameraMotionBlur, CameraParticles, ParticleKind};

        let size = Size::new(128, 128);
        let mut doc = Document::new("gpu-mp-plan", size, ColorMode::Rgb, SampleType::U8);
        let near = make_rect_layer("Near", Rect::from_xywh(16, 16, 32, 32), [1.0, 0.2, 0.2, 1.0], -150.0, false);
        let mid = make_rect_layer("Mid", Rect::from_xywh(32, 32, 32, 32), [0.2, 1.0, 0.2, 1.0], 0.0, true);
        let far = make_rect_layer("Far", Rect::from_xywh(48, 48, 32, 32), [0.2, 0.2, 1.0, 1.0], 300.0, false);
        doc.layers.push(near);
        doc.layers.push(far);
        doc.layers.push(mid);

        let mut cam = CameraTrack {
            enabled: true,
            multiplane: CameraMultiplane { enabled: true, ..CameraMultiplane::default() },
            motion_blur: CameraMotionBlur { enabled: true, shutter_angle: 180.0, samples: 6 },
            particles: CameraParticles {
                enabled: true,
                kind: ParticleKind::Snow,
                count: 80,
                size_px: 8.0,
                opacity: 0.9,
                z_min: -100.0,
                z_max: 200.0,
                seed: 13,
                ..CameraParticles::default()
            },
            ..CameraTrack::default()
        };
        cam.set_key(CameraKey { frame: 0, x: 0.0, y: 0.0, zoom: 1.0, rotation: 0.0, ..CameraKey::default() });
        cam.set_key(CameraKey { frame: 10, x: 60.0, y: 0.0, zoom: 1.0, rotation: 0.0, ..CameraKey::default() });

        let plan = build_gpu_multiplane_plan(&doc, &cam, 5, 24.0, size);
        assert!(!plan.has_adjustment_plane);
        assert_eq!(plan.planes.len(), 3);
        // Back-to-front ordering: largest Z first (300 -> 0 -> -150).
        assert!(plan.planes[0].z_depth > plan.planes[1].z_depth);
        assert!(plan.planes[1].z_depth > plan.planes[2].z_depth);
        assert_eq!(plan.planes[0].z_depth, 300.0);
        assert_eq!(plan.planes[1].z_depth, 0.0);
        assert_eq!(plan.planes[2].z_depth, -150.0);
        assert_eq!(plan.shutter.len(), 6, "motion blur must populate 6 shutter samples");
        assert!(!plan.particles.is_empty(), "active particles must be projected into plan");

        // Adding an unclipped Adjustment layer sets has_adjustment_plane = true and retains it in exact Z-sorted order.
        let mut adj_doc = doc.clone();
        let mut invert = Layer::new("InvertAdj", LayerContent::Adjustment(Adjustment::Invert));
        invert.z_depth = 100.0;
        adj_doc.layers.push(invert);
        let adj_plan = build_gpu_multiplane_plan(&adj_doc, &cam, 5, 24.0, size);
        assert!(adj_plan.has_adjustment_plane);
        assert_eq!(adj_plan.planes.len(), 4);
        assert_eq!(adj_plan.planes[0].z_depth, 300.0);
        assert!(!adj_plan.planes[0].is_adjustment);
        assert_eq!(adj_plan.planes[1].z_depth, 100.0);
        assert!(adj_plan.planes[1].is_adjustment);
        assert_eq!(adj_plan.planes[2].z_depth, 0.0);
        assert!(!adj_plan.planes[2].is_adjustment);
        assert_eq!(adj_plan.planes[3].z_depth, -150.0);
        assert!(!adj_plan.planes[3].is_adjustment);
    }

    #[test]
    fn multiplane_plane_forwards_camera_wind_and_hidden_occluder_layer() {
        use photocraft_doc::{AnimFxLightRays, AnimFxWave, CameraRig, LayerAnimFx};

        purge_multiplane_cache();
        let mut doc = Document::new("mp-wind-occ", Size::new(64, 64), ColorMode::Rgb, SampleType::U8);
        doc.timeline = Some(photocraft_doc::Timeline { fps: 24.0, duration: 24, current: 0, work_start: 0, work_end: 24, ..Default::default() });

        let mut occ_surf = Surface::new(PixelFormat::RGBA8);
        occ_surf.fill_rect(Rect::new(26, 0, 38, 24), &[0.0, 0.0, 0.0, 1.0]);
        let mut occ = Layer::new("TrunkPlane", LayerContent::Raster(occ_surf));
        occ.z_depth = -100.0;
        occ.visible = false;
        let occ_id = occ.id;

        let mut sun_surf = Surface::new(PixelFormat::RGBA8);
        sun_surf.fill_rect(Rect::new(16, 4, 48, 16), &[1.0, 1.0, 1.0, 1.0]);
        let mut sun = Layer::new("SunPlane", LayerContent::Raster(sun_surf));
        sun.z_depth = 100.0;
        sun.anim_fx = Some(Box::new(LayerAnimFx {
            enabled: true,
            wave: AnimFxWave {
                enabled: true,
                amplitude_px: 5.0,
                wavelength_px: 32.0,
                frequency_hz: 1.0,
                angle_deg: 90.0,
                sync_camera_wind: true,
                camera_wind_response: 1.5,
                ..Default::default()
            },
            light_rays: AnimFxLightRays {
                enabled: true,
                source_x: 0.5,
                source_y: 0.1,
                intensity: 1.6,
                length: 0.9,
                threshold: 0.4,
                samples: 24,
                occluder_layer: Some(occ_id),
                occluder_strength: 1.0,
                occluder_invert: false,
                ..Default::default()
            },
            ..Default::default()
        }));
        doc.layers = vec![sun, occ];

        let mut cam = CameraTrack {
            enabled: true,
            multiplane: photocraft_doc::CameraMultiplane { enabled: true, ..Default::default() },
            particles: photocraft_doc::CameraParticles {
                enabled: false,
                wind_px_s: 0.0,
                gust_strength: 0.0,
                ..Default::default()
            },
            ..Default::default()
        };
        doc.cameras = Some(CameraRig::from_single(cam.clone()));

        let out_calm = render_multiplane_frame_with_quality(&doc, &cam, 0, 24.0, 64, 64, CameraResampleQuality::Bilinear);
        let center_ray = out_calm.get(32, 34)[3];
        let side_ray = out_calm.get(20, 34)[3];
        assert!(side_ray > center_ray + 0.05, "cross-plane occluder must block center shaft: side={side_ray}, center={center_ray}");

        cam.particles.wind_px_s = 600.0;
        doc.cameras = Some(CameraRig::from_single(cam.clone()));
        let out_wind = render_multiplane_frame_with_quality(&doc, &cam, 0, 24.0, 64, 64, CameraResampleQuality::Bilinear);
        let max_diff = out_calm
            .px
            .iter()
            .zip(&out_wind.px)
            .flat_map(|(a, b)| (0..4).map(move |c| (a[c] - b[c]).abs()))
            .fold(0.0f32, f32::max);
        assert!(max_diff > 0.15, "multiplane cache must invalidate and reflect synced camera wind, diff={max_diff}");
        purge_multiplane_cache();
    }

    #[test]
    fn multiplane_uses_passed_track_for_camera_wind_and_aligns_transformed_layer_occluder() {
        use photocraft_doc::{
            AnimChannelId, AnimFxLightRays, AnimFxWave, CameraInterp, CameraRig, LayerAnimFx, LayerMotion, ScalarKey,
        };

        purge_multiplane_cache();
        // 1) Wind comes from the passed track, not from `doc.cameras`.
        let mut wdoc = Document::new("mp-track-wind", Size::new(64, 64), ColorMode::Rgb, SampleType::U8);
        wdoc.timeline = Some(photocraft_doc::Timeline { fps: 24.0, duration: 24, current: 0, work_start: 0, work_end: 24, ..Default::default() });
        let mut flag = make_rect_layer("Flag", Rect::new(28, 8, 36, 56), [1.0, 0.2, 0.1, 1.0], 0.0, true);
        flag.anim_fx = Some(Box::new(LayerAnimFx {
            enabled: true,
            wave: AnimFxWave {
                enabled: true,
                amplitude_px: 5.0,
                wavelength_px: 32.0,
                frequency_hz: 1.0,
                angle_deg: 90.0,
                sync_camera_wind: true,
                camera_wind_response: 1.5,
                ..Default::default()
            },
            ..Default::default()
        }));
        wdoc.layers.push(flag);
        let mut calm = CameraTrack {
            enabled: true,
            multiplane: photocraft_doc::CameraMultiplane { enabled: true, ..Default::default() },
            particles: photocraft_doc::CameraParticles { enabled: true, wind_px_s: 0.0, gust_strength: 0.0, ..Default::default() },
            ..Default::default()
        };
        wdoc.cameras = Some(CameraRig::from_single(calm.clone()));
        let out_calm = render_multiplane_frame_with_quality(&wdoc, &calm, 0, 24.0, 64, 64, CameraResampleQuality::Bilinear);
        calm.particles.wind_px_s = 600.0;
        let out_live = render_multiplane_frame_with_quality(&wdoc, &calm, 0, 24.0, 64, 64, CameraResampleQuality::Bilinear);
        let wind_diff = out_calm
            .px
            .iter()
            .zip(&out_live.px)
            .flat_map(|(a, b)| (0..4).map(move |c| (a[c] - b[c]).abs()))
            .fold(0.0f32, f32::max);
        assert!(wind_diff > 0.1, "passed track wind must drive synced Anim FX, diff={wind_diff}");

        // 2) A LayerMotion-translated light-ray plane aligns with a static hidden occluder in world space.
        let mut doc = Document::new("mp-moved-occ", Size::new(96, 64), ColorMode::Rgb, SampleType::U8);
        doc.timeline = Some(photocraft_doc::Timeline { fps: 24.0, duration: 24, current: 0, work_start: 0, work_end: 24, ..Default::default() });
        let mut occ_surf = Surface::new(PixelFormat::RGBA8);
        occ_surf.fill_rect(Rect::new(46, 0, 58, 24), &[0.0, 0.0, 0.0, 1.0]);
        let mut occ = Layer::new("TrunkPlane", LayerContent::Raster(occ_surf));
        occ.z_depth = -100.0;
        occ.visible = false;
        let occ_id = occ.id;
        let mut sun_surf = Surface::new(PixelFormat::RGBA8);
        sun_surf.fill_rect(Rect::new(16, 4, 48, 16), &[1.0, 1.0, 1.0, 1.0]);
        let mut sun = Layer::new("SunPlane", LayerContent::Raster(sun_surf));
        sun.z_depth = 100.0;
        sun.anim_fx = Some(Box::new(LayerAnimFx {
            enabled: true,
            light_rays: AnimFxLightRays {
                enabled: true,
                source_x: 32.0 / 96.0,
                source_y: 0.1,
                intensity: 1.6,
                length: 0.9,
                threshold: 0.4,
                samples: 24,
                occluder_layer: Some(occ_id),
                occluder_strength: 1.0,
                ..Default::default()
            },
            ..Default::default()
        }));
        let mut motion = LayerMotion::default();
        motion.set_key(AnimChannelId::PosX, ScalarKey { frame: 0, value: 20.0, interp: CameraInterp::Hold, breakdown: false });
        sun.anim_motion = Some(Box::new(motion));
        doc.layers = vec![sun, occ];
        let cam = CameraTrack {
            enabled: true,
            multiplane: photocraft_doc::CameraMultiplane { enabled: true, ..Default::default() },
            ..Default::default()
        };
        doc.cameras = Some(CameraRig::from_single(cam.clone()));
        let out = render_multiplane_frame_with_quality(&doc, &cam, 0, 24.0, 96, 64, CameraResampleQuality::Bilinear);
        let behind = out.get(52, 34)[3];
        let side = out.get(40, 34)[3];
        assert!(side > behind + 0.05, "translated plane must align with world-space occluder: side={side}, center={behind}");
        purge_multiplane_cache();
    }

    #[test]
    fn build_gpu_multiplane_plan_strips_video_vectors_and_preserves_static_flag() {
        use photocraft_doc::{Cel, FrameOverride, VideoData};

        let size = Size::new(32, 32);
        let fmt = PixelFormat::RGBA8;
        let mut doc = Document::new("mp-strip-video", size, ColorMode::Rgb, SampleType::U8);
        doc.timeline = Some(photocraft_doc::Timeline { fps: 24.0, duration: 2, current: 0, work_start: 0, work_end: 2, ..Default::default() });

        let mut s0 = Surface::new(fmt);
        s0.fill_rect(Rect::new(0, 0, 16, 16), &[1.0, 0.0, 0.0, 1.0]);
        let mut s1 = Surface::new(fmt);
        s1.fill_rect(Rect::new(0, 0, 16, 16), &[0.0, 1.0, 0.0, 1.0]);

        let mut v = VideoData::from_cels(vec![Cel::blank(fmt)], vec![VideoData::EMPTY; 2], 24.0);
        let mut c0 = Cel::blank(fmt);
        c0.surface = s0.clone();
        let id0 = v.push_cel(c0);
        let mut c1 = Cel::blank(fmt);
        c1.surface = s1;
        let id1 = v.push_cel(c1);
        v.exposure[0] = id0;
        v.exposure[1] = id1;
        v.overrides.set(1, FrameOverride { opacity: Some(0.5), ..Default::default() });

        let mut layer = Layer::new("Anim", LayerContent::Raster(s0));
        layer.z_depth = 100.0;
        layer.video = Some(v);
        let lid = layer.id;
        doc.layers = vec![layer];

        let cam = CameraTrack {
            enabled: true,
            multiplane: CameraMultiplane { enabled: true, ..Default::default() },
            ..Default::default()
        };
        let plan = build_gpu_multiplane_plan(&doc, &cam, 1, 24.0, size);
        let plane = plan.planes.iter().find(|p| p.sub_doc.layer(lid).is_some()).expect("video layer plane");
        assert!(!plane.is_static, "video plane must remain marked non-static after stripping VideoData");
        let sub_layer = plane.sub_doc.layer(lid).unwrap();
        assert!(sub_layer.video.is_none(), "plane.sub_doc must strip VideoData vectors");
        assert!((sub_layer.opacity - 0.5).abs() < 1e-4, "frame override opacity must be applied");
        let LayerContent::Raster(surf) = &sub_layer.content else {
            panic!("expected raster content on resolved plane layer");
        };
        let px = surf.pixel(4, 4);
        assert!(px[1] > 0.9 && px[0] < 0.1, "plane content must hold frame 1's green surface, got {px:?}");
    }

    #[test]
    fn static_layer_with_layer_motion_stays_static_in_multiplane_plan() {
        use photocraft_doc::{AnimChannelId, CameraInterp, LayerMotion, ScalarKey};

        let size = Size::new(64, 64);
        let mut doc = Document::new("mp-static-motion", size, ColorMode::Rgb, SampleType::U8);
        doc.timeline = Some(photocraft_doc::Timeline { fps: 24.0, duration: 12, current: 0, work_start: 0, work_end: 12, ..Default::default() });

        let mut surf = Surface::new(PixelFormat::RGBA8);
        surf.fill_rect(Rect::new(8, 8, 24, 24), &[0.2, 0.4, 0.8, 1.0]);
        let mut layer = Layer::new("StaticMotion", LayerContent::Raster(surf));
        layer.z_depth = 50.0;
        let mut motion = LayerMotion::default();
        motion.set_key(AnimChannelId::PosX, ScalarKey { frame: 0, value: 0.0, interp: CameraInterp::Linear, breakdown: false });
        motion.set_key(AnimChannelId::PosX, ScalarKey { frame: 10, value: 20.0, interp: CameraInterp::Linear, breakdown: false });
        layer.anim_motion = Some(Box::new(motion));
        let lid = layer.id;
        doc.layers = vec![layer];

        let cam = CameraTrack {
            enabled: true,
            multiplane: CameraMultiplane { enabled: true, ..Default::default() },
            ..Default::default()
        };
        let plan = build_gpu_multiplane_plan(&doc, &cam, 4, 24.0, size);
        let plane = plan.planes.iter().find(|p| p.sub_doc.layer(lid).is_some()).expect("motion layer plane");
        assert!(plane.is_static, "static raster layer with LayerMotion must remain cached (is_static == true)");
    }

    #[test]
    fn multiplane_evaluates_keyframed_adjustment_per_frame_and_skips_matte_hidden() {
        use photocraft_doc::{Adjustment, AnimChannelId, CameraInterp, LayerMotion, ScalarKey};

        let _guard = multiplane_test_guard();
        purge_multiplane_cache();

        let size = Size::new(32, 32);
        let mut doc = Document::new("mp-keyed-adj", size, ColorMode::Rgb, SampleType::U8);
        doc.timeline = Some(photocraft_doc::Timeline { fps: 24.0, duration: 16, current: 0, work_start: 0, work_end: 16, ..Default::default() });

        let mut bg = Surface::new(PixelFormat::RGBA8);
        bg.fill_rect(Rect::new(0, 0, 32, 32), &[0.25, 0.25, 0.25, 1.0]);
        let mut bg_layer = Layer::new("BG", LayerContent::Raster(bg));
        bg_layer.z_depth = 100.0;

        let mut hidden_surf = Surface::new(PixelFormat::RGBA8);
        hidden_surf.fill_rect(Rect::new(0, 0, 32, 32), &[1.0, 0.0, 0.0, 1.0]);
        let mut hidden_matte = Layer::new("HiddenMatte", LayerContent::Raster(hidden_surf));
        hidden_matte.z_depth = 0.0;
        hidden_matte.matte_hidden = true;

        let mut adj_layer = Layer::new("KeyedExposure", LayerContent::Adjustment(Adjustment::Exposure { exposure: 0.0, offset: 0.0, gamma: 1.0 }));
        adj_layer.z_depth = 50.0;
        let mut motion = LayerMotion::default();
        motion.set_key(AnimChannelId::AdjExposure, ScalarKey { frame: 0, value: 0.0, interp: CameraInterp::Linear, breakdown: false });
        motion.set_key(AnimChannelId::AdjExposure, ScalarKey { frame: 10, value: 2.0, interp: CameraInterp::Linear, breakdown: false });
        adj_layer.anim_motion = Some(Box::new(motion));

        doc.layers = vec![bg_layer, adj_layer, hidden_matte];

        let cam = CameraTrack {
            enabled: true,
            multiplane: CameraMultiplane { enabled: true, ..Default::default() },
            ..Default::default()
        };

        let out0 = render_multiplane_frame_with_quality(&doc, &cam, 0, 24.0, size.width, size.height, CameraResampleQuality::Bilinear);
        let out10 = render_multiplane_frame_with_quality(&doc, &cam, 10, 24.0, size.width, size.height, CameraResampleQuality::Bilinear);
        let px0 = out0.px[16 * 32 + 16];
        let px10 = out10.px[16 * 32 + 16];

        // Hidden red matte source must be skipped (pixel stays neutral gray, not red).
        assert!((px0[0] - px0[1]).abs() < 0.02 && (px0[1] - px0[2]).abs() < 0.02, "matte_hidden layer leaked into multiplane: {px0:?}");
        // Frame 10 (+2.0 EV) must be significantly brighter than frame 0 (0.0 EV).
        assert!(px10[0] > px0[0] + 0.25, "expected brighter frame 10 than frame 0: f0={px0:?}, f10={px10:?}");
    }

    #[test]
    fn multiplane_marks_active_track_matte_target_time_varying() {
        use photocraft_doc::{LayerId, TrackMatte, TrackMatteMode};

        let mut layer = Layer::raster("StaticTarget", PixelFormat::RGBA8);
        assert!(!layer_is_time_varying(&layer, 0), "plain static layer must not be time-varying");

        // Disabled TrackMatte or TrackMatteMode::None keeps layer static.
        layer.track_matte = Some(TrackMatte { mode: TrackMatteMode::Alpha, source: LayerId(99), enabled: false });
        assert!(!layer_is_time_varying(&layer, 0), "disabled track matte must not mark layer time-varying");
        layer.track_matte = Some(TrackMatte { mode: TrackMatteMode::None, source: LayerId(99), enabled: true });
        assert!(!layer_is_time_varying(&layer, 0), "TrackMatteMode::None must not mark layer time-varying");

        // Active TrackMatte marks layer time-varying so static depth plane cache never goes stale.
        layer.track_matte = Some(TrackMatte::new(TrackMatteMode::Alpha, LayerId(99)));
        assert!(layer_is_time_varying(&layer, 0), "active track matte target must be marked time-varying");
    }
}
