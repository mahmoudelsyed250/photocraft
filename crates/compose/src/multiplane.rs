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

use photocraft_doc::{CameraDepthPose, CameraPose, CameraTrack, Document, Layer, LayerDepthProjection, clamp_depth_z};
use photocraft_geom::{Point, Rect, Size};
use photocraft_raster::Tile;

use crate::Buffer;
use crate::camera::{
    CROP_RENDER_MAX_PIXELS, CameraResampleQuality, PremulGrid, clamp_px, composite_straight_over, hide_ignored_layers,
    precompute_premul, px_to_premul, sample_bicubic_premul_grid, sample_bilinear_premul_grid, unpremultiply,
};

/// Default memory cap (512 MiB) for the global 2.5D multiplane pre-FX plane cache.
pub const DEFAULT_MULTIPLANE_CACHE_BYTES: usize = 512 * 1024 * 1024;

const DOF_ACTIVE_EPSILON: f32 = 0.25;
const DOF_DOWNSAMPLE_2X_THRESHOLD: f32 = 6.0;
const DOF_DOWNSAMPLE_4X_THRESHOLD: f32 = 20.0;
const NEAR_ALPHA_EPSILON: f32 = 1e-5;
const STICKY_BONUS_PER_WEIGHT: u64 = 16;

#[derive(Clone, Debug)]
struct DepthPlane {
    z_depth: f32,
    maintain_size: bool,
    layer_indices: Vec<usize>,
    fingerprint: u64,
    is_static: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct PlaneCacheKey {
    doc_id: u64,
    fingerprint: u64,
    crop_x0: i32,
    crop_y0: i32,
    crop_x1: i32,
    crop_y1: i32,
    mip_level: u8,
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

fn canonical_z(z: f32) -> f32 {
    let c = clamp_depth_z(z);
    if c == 0.0 { 0.0 } else { c }
}

fn layer_has_video(layer: &Layer, depth: usize) -> bool {
    if depth > photocraft_doc::MAX_GROUP_DEPTH {
        return true;
    }
    if layer.video.is_some() {
        return true;
    }
    layer
        .children()
        .is_some_and(|children| children.iter().any(|c| layer_has_video(c, depth + 1)))
}

fn compute_plane_fingerprint(doc: &Document, indices: &[usize]) -> u64 {
    let mut h = DefaultHasher::new();
    doc.id.0.hash(&mut h);
    (doc.size.width, doc.size.height).hash(&mut h);
    format!("{:?}{:?}", doc.mode, doc.depth).hash(&mut h);
    (doc.global_light.angle.to_bits(), doc.global_light.altitude.to_bits()).hash(&mut h);
    doc.icc_profile.as_ref().map(|p| Arc::as_ptr(p) as usize).hash(&mut h);
    doc.patterns.len().hash(&mut h);
    let doc_bounds = doc.bounds();
    for &idx in indices {
        let Some(layer) = doc.layers.get(idx) else {
            continue;
        };
        let lb = crate::layer_bounds(layer, doc_bounds);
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
    }
    h.finish()
}

fn collect_plane_tile_pins(doc: &Document, indices: &[usize]) -> (Vec<Weak<Tile>>, bool) {
    let mut pins = Vec::new();
    let mut readable = true;
    let mut scratch_hasher = DefaultHasher::new();
    for &idx in indices {
        if let Some(layer) = doc.layers.get(idx) {
            crate::fx_cache::layer_identity(layer, &mut scratch_hasher, &mut |tile| {
                readable &= tile.scratch_health().is_ok();
                pins.push(Arc::downgrade(tile));
            });
        }
    }
    (pins, readable)
}

fn group_depth_planes(doc: &Document) -> Vec<DepthPlane> {
    let mut planes: Vec<DepthPlane> = Vec::new();
    let mut i = 0;
    while i < doc.layers.len() {
        let mut end = i + 1;
        while end < doc.layers.len() && doc.layers.get(end).is_some_and(|l| l.clipped) {
            end += 1;
        }
        let Some(base) = doc.layers.get(i) else {
            i = end;
            continue;
        };
        if !base.visible || base.ignore_camera {
            i = end;
            continue;
        }
        let z_depth = canonical_z(base.z_depth);
        let z_bits = z_depth.to_bits();
        let maintain_size = base.maintain_size;
        let unit_static = doc.layers.get(i..end).is_some_and(|s| s.iter().all(|l| !layer_has_video(l, 0)));

        let merge_with_prev = planes
            .last()
            .is_some_and(|p| p.z_depth.to_bits() == z_bits && p.maintain_size == maintain_size);
        if merge_with_prev && let Some(prev) = planes.last_mut() {
            prev.layer_indices.extend(i..end);
            prev.is_static &= unit_static;
        } else {
            planes.push(DepthPlane {
                z_depth,
                maintain_size,
                layer_indices: (i..end).collect(),
                fingerprint: 0,
                is_static: unit_static,
            });
        }
        i = end;
    }
    for plane in &mut planes {
        plane.fingerprint = compute_plane_fingerprint(doc, &plane.layer_indices);
    }
    planes
}

fn collect_shutter_samples(track: &CameraTrack, frame: usize, fps: f32) -> Vec<(CameraPose, CameraDepthPose)> {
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
) -> Vec<PlaneSample> {
    let doc_bounds = doc.bounds();
    let doc_w = doc.size.width.max(1) as f32;
    let base_iso = (f64::from(doc.size.width.max(1)) / f64::from(out_size.width.max(1)))
        .min(f64::from(doc.size.height.max(1)) / f64::from(out_size.height.max(1)));
    let mut active = Vec::with_capacity(shutter.len());
    for &(base_pose, depth_pose) in shutter {
        let proj = track.multiplane.project_layer(doc_w, plane.z_depth, plane.maintain_size, depth_pose);
        if !proj.visible || proj.near_alpha <= NEAR_ALPHA_EPSILON {
            continue;
        }
        let eff_zoom = (base_pose.zoom * proj.scale).clamp(1e-4, 200.0);
        let effective_pose = CameraPose {
            x: base_pose.x * proj.parallax_factor,
            y: base_pose.y * proj.parallax_factor,
            zoom: eff_zoom,
            rotation: base_pose.rotation,
        };
        let doc_per_out = base_iso / f64::from(eff_zoom);
        let blur_halo = (f64::from(proj.blur_radius_px.max(0.0)) * doc_per_out).ceil().clamp(0.0, 256.0) as i32;
        let roi = effective_pose
            .viewport_doc_bounds(doc.size, out_size, pad.saturating_add(blur_halo))
            .intersect(&doc_bounds);
        if !roi.is_empty() {
            active.push(PlaneSample { effective_pose, proj, roi });
        }
    }
    active
}

fn select_mip_level(doc_size: Size, out_size: Size, samples: &[PlaneSample], crop_rect: Rect) -> u8 {
    let base_scale = (f64::from(out_size.width.max(1)) / f64::from(doc_size.width.max(1)))
        .max(f64::from(out_size.height.max(1)) / f64::from(doc_size.height.max(1)));
    let max_scale = samples
        .iter()
        .map(|s| base_scale * f64::from(s.effective_pose.zoom))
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

fn build_plane_document(doc: &Document, indices: &[usize], strip_ignored: bool) -> Document {
    let mut sub = Document::new("__multiplane_batch", doc.size, doc.mode, doc.depth);
    sub.id = doc.id;
    sub.resolution_dpi = doc.resolution_dpi;
    sub.icc_profile = doc.icc_profile.clone();
    sub.global_light = doc.global_light;
    sub.patterns = doc.patterns.clone();
    sub.color_table = doc.color_table.clone();
    sub.duotone = doc.duotone.clone();
    sub.layers = indices.iter().filter_map(|&idx| doc.layers.get(idx).cloned()).collect();
    if strip_ignored {
        hide_ignored_layers(&mut sub.layers);
    }
    sub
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
        1 => downsample_2x_buffer(&base, true),
        _ => {
            let m1 = downsample_2x_buffer(&base, true);
            downsample_2x_buffer(&m1, true)
        }
    }
}

#[derive(Clone, Copy)]
struct SourceMapping {
    origin_x: f64,
    origin_y: f64,
    scale_x: f64,
    scale_y: f64,
}

fn fetch_or_render_plane(
    doc: &Document,
    plane: &DepthPlane,
    crop_rect: Rect,
    out_size: Size,
    mip_level: u8,
    frame_tag: u64,
) -> (Arc<Buffer>, SourceMapping) {
    let crop_pixels = u64::from(crop_rect.width()).saturating_mul(u64::from(crop_rect.height()));
    let strip_ignored = doc.has_camera_ignored_layers();
    if crop_pixels > CROP_RENDER_MAX_PIXELS {
        let src_w = out_size.width.saturating_mul(2).clamp(1, doc.size.width.max(1));
        let src_h = out_size.height.saturating_mul(2).clamp(1, doc.size.height.max(1));
        let sub = build_plane_document(doc, &plane.layer_indices, strip_ignored);
        let src = crate::render_reduced(&sub, src_w, src_h);
        let map = SourceMapping {
            origin_x: 0.0,
            origin_y: 0.0,
            scale_x: f64::from(src.rect.width()) / f64::from(doc.size.width.max(1)),
            scale_y: f64::from(src.rect.height()) / f64::from(doc.size.height.max(1)),
        };
        return (Arc::new(src), map);
    }

    let mip_scale = 1.0 / f64::from(1u32 << mip_level.min(2));
    let map = SourceMapping {
        origin_x: f64::from(crop_rect.x0),
        origin_y: f64::from(crop_rect.y0),
        scale_x: mip_scale,
        scale_y: mip_scale,
    };
    let key = PlaneCacheKey {
        doc_id: doc.id.0,
        fingerprint: plane.fingerprint,
        crop_x0: crop_rect.x0,
        crop_y0: crop_rect.y0,
        crop_x1: crop_rect.x1,
        crop_y1: crop_rect.y1,
        mip_level,
    };

    if let Some(hit) = multiplane_cache().lock().unwrap_or_else(PoisonError::into_inner).get(key, frame_tag) {
        return (hit, map);
    }

    // If a full-resolution mip 0 is already cached for this exact ROI, downsample from it without re-rendering.
    if mip_level > 0 {
        let mip0_key = PlaneCacheKey { mip_level: 0, ..key };
        let base_hit = multiplane_cache().lock().unwrap_or_else(PoisonError::into_inner).get(mip0_key, frame_tag);
        if let Some(base_buf) = base_hit {
            let derived = if mip_level == 1 {
                downsample_2x_buffer(&base_buf, true)
            } else {
                let m1 = downsample_2x_buffer(&base_buf, true);
                downsample_2x_buffer(&m1, true)
            };
            let arc = Arc::new(derived);
            let (pins, readable) = collect_plane_tile_pins(doc, &plane.layer_indices);
            if readable {
                multiplane_cache()
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .insert(key, Arc::clone(&arc), frame_tag, plane.is_static, pins);
            }
            return (arc, map);
        }
    }

    let generation = photocraft_raster::spill::read_error_generation();
    let sub = build_plane_document(doc, &plane.layer_indices, strip_ignored);
    let rendered = crate::render(&sub, crop_rect);
    let final_buf = build_mip_from_base(rendered, mip_level);
    let arc = Arc::new(final_buf);
    let (pins, readable) = collect_plane_tile_pins(doc, &plane.layer_indices);
    if readable && photocraft_raster::spill::check_since(generation).is_ok() {
        multiplane_cache()
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(key, Arc::clone(&arc), frame_tag, plane.is_static, pins);
    }
    (arc, map)
}

fn resample_plane_premul(
    src: &Buffer,
    map: SourceMapping,
    doc_size: Size,
    samples: &[PlaneSample],
    total_shutter_samples: usize,
    out_size: Size,
    quality: CameraResampleQuality,
) -> Buffer {
    let ow = out_size.width as usize;
    let oh = out_size.height as usize;
    if ow == 0 || oh == 0 || src.rect.is_empty() || samples.is_empty() {
        return Buffer::transparent(Rect::from_size(out_size));
    }
    let affines: Vec<_> = samples
        .iter()
        .map(|s| s.effective_pose.doc_from_viewport_affine(doc_size, out_size))
        .collect();
    let inv_samples = 1.0 / (total_shutter_samples.max(1) as f32);
    let premul_px = precompute_premul(&src.px);
    let grid = PremulGrid {
        rect: Rect::from_xywh(0, 0, src.rect.width(), src.rect.height()),
        stride: src.rect.width() as usize,
        px: &premul_px,
    };
    let mut out = Buffer::transparent(Rect::from_size(out_size));

    let render_row = |oy: usize, row: &mut [[f32; 4]]| {
        let py = oy as f64 + 0.5;
        for (ox, dst) in row.iter_mut().enumerate() {
            let vp_pt = Point::new(ox as f64 + 0.5, py);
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
        out.px.par_chunks_mut(ow).enumerate().for_each(|(oy, row)| render_row(oy, row));
    }
    #[cfg(target_arch = "wasm32")]
    {
        for (oy, row) in out.px.chunks_mut(ow).enumerate() {
            render_row(oy, row);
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

fn upsample_bilinear_premul(src: &Buffer, out_size: Size) -> Buffer {
    let sw = src.rect.width() as usize;
    let sh = src.rect.height() as usize;
    let ow = out_size.width as usize;
    let oh = out_size.height as usize;
    if sw == 0 || sh == 0 || ow == 0 || oh == 0 {
        return Buffer::transparent(Rect::from_size(out_size));
    }
    let mut dst = Buffer::transparent(Rect::from_size(out_size));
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

fn apply_dof_blur_premul(premul: Buffer, radius: f32, out_size: Size) -> Buffer {
    if !radius.is_finite() || radius <= DOF_ACTIVE_EPSILON {
        return premul;
    }
    if radius <= DOF_DOWNSAMPLE_2X_THRESHOLD || out_size.width < 4 || out_size.height < 4 {
        return separable_gaussian_premul(&premul, radius);
    }
    if radius > DOF_DOWNSAMPLE_4X_THRESHOLD && out_size.width >= 8 && out_size.height >= 8 {
        let ds2 = downsample_2x_buffer(&premul, false);
        let ds4 = downsample_2x_buffer(&ds2, false);
        let blurred = separable_gaussian_premul(&ds4, radius * 0.25);
        return upsample_bilinear_premul(&blurred, out_size);
    }
    let ds2 = downsample_2x_buffer(&premul, false);
    let blurred = separable_gaussian_premul(&ds2, radius * 0.5);
    upsample_bilinear_premul(&blurred, out_size)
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
    frame_tag: u64,
}

fn render_single_plane(ctx: &RenderPlaneCtx<'_>, plane: &DepthPlane) -> Option<Buffer> {
    let pad = match ctx.quality {
        CameraResampleQuality::Bilinear => 2,
        CameraResampleQuality::Bicubic => 3,
    };
    let active = evaluate_plane_samples(ctx.doc, ctx.track, plane, ctx.shutter, ctx.out_size, pad);
    if active.is_empty() {
        return None;
    }
    let mut union_roi = Rect::EMPTY;
    for s in &active {
        union_roi = union_roi.union(&s.roi);
    }
    union_roi = union_roi.intersect(&ctx.doc.bounds());
    if union_roi.is_empty() {
        return None;
    }

    let mip_level = select_mip_level(ctx.doc.size, ctx.out_size, &active, union_roi);
    let (src_buf, map) = fetch_or_render_plane(ctx.doc, plane, union_roi, ctx.out_size, mip_level, ctx.frame_tag);
    let premul = resample_plane_premul(&src_buf, map, ctx.doc.size, &active, ctx.shutter.len(), ctx.out_size, ctx.quality);
    let (blur_px, haze_factor, near_alpha) = average_plane_fx(&active);
    let mut finished = apply_dof_blur_premul(premul, blur_px, ctx.out_size);
    finalize_plane_straight(&mut finished, haze_factor, ctx.track.multiplane.haze.color_rgb, near_alpha);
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
    let planes = group_depth_planes(doc);
    if planes.is_empty() {
        return out;
    }
    let shutter = collect_shutter_samples(track, frame, fps);
    let ctx = RenderPlaneCtx { doc, track, shutter: &shutter, out_size, quality, frame_tag: next_render_tag() };

    for plane in &planes {
        if let Some(plane_buf) = render_single_plane(&ctx, plane) {
            composite_straight_over(&mut out, &plane_buf);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use photocraft_color::{ColorMode, PixelFormat, SampleType};
    use photocraft_doc::{CameraDof, CameraHaze, CameraKey, CameraMultiplane, LayerContent};
    use photocraft_raster::Surface;

    use super::*;

    fn test_cache_guard() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        LOCK.get_or_init(|| Mutex::new(())).lock().unwrap_or_else(PoisonError::into_inner)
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
        let mk_key = |fp: u64| PlaneCacheKey { doc_id: 1, fingerprint: fp, crop_x0: 0, crop_y0: 0, crop_x1: 16, crop_y1: 16, mip_level: 0 };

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
}
