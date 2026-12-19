//! Procedural non-destructive Animation FX evaluation for the CPU compositor.
//!
//! Renders Wave / Wind Sway, Swirl Turbulence (with optional Motion Pin Mask),
//! Water Reflection, and Volumetric Light Rays deterministically in straight-alpha
//! RGBA float buffers with premultiplied bilinear resampling, exact seamless looping,
//! Rayon row parallelism on native targets, and a 4 MP working-buffer cap.

use std::collections::HashMap;
use std::collections::hash_map::DefaultHasher;
use std::f32::consts::TAU;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};

use photocraft_doc::anim_fx::{
    CameraWindSample, MAX_ANIM_FX_AMPLITUDE_PX, MAX_ANIM_FX_FREQ_HZ, MAX_ANIM_FX_LOOP_FRAMES, MAX_ANIM_FX_PHASE_OFFSET, MAX_ANIM_FX_SPEED,
    MAX_CAMERA_WIND_RESPONSE, MAX_CEL_RIM_INTENSITY, MAX_CEL_RIM_WIDTH_PX, MAX_CEL_SHADOW_WIDTH_PX, MAX_DRIFT_SPEED_PX_S,
    MAX_LIGHT_RAYS_SAMPLES, MAX_LINE_BOIL_AMPLITUDE_PX, MAX_LINE_BOIL_SCALE_PX, MAX_MASK_FEATHER_PX, MAX_TURBULENCE_OCTAVES, MAX_WATER_AMP_PX,
    MAX_WAVELENGTH_PX, MIN_LIGHT_RAYS_SAMPLES, MIN_LINE_BOIL_SCALE_PX, MIN_TURBULENCE_OCTAVES, MIN_WAVELENGTH_PX, effective_wave_wind_params,
    eval_camera_wind_at,
};
use photocraft_doc::{
    AnimFxCelShading, AnimFxLightRays, AnimFxLineBoil, AnimFxMask, AnimFxTiming, AnimFxTurbulence, AnimFxWater, AnimFxWave, Document, Fill, Layer,
    LayerAnimFx, LayerContent, LayerId, MotionAnchorMode,
};
use photocraft_geom::Rect;
use photocraft_raster::Tile;

use crate::Buffer;
use crate::camera::{PremulGrid, clamp_px, precompute_premul, sample_bilinear_premul_grid, unpremultiply};
use crate::ctx::Ctx;

/// Working-buffer pixel cap (4 MP, matching `camera::CROP_RENDER_MAX_PIXELS`) so hostile or 8K+
/// canvases never blow RAM while preparing cross-tile Anim FX.
pub(crate) const MAX_ANIM_FX_WORK_PIXELS: u64 = 4_194_304;

/// Reduced working-buffer pixel cap (0.5 MP) used only during live interactive slider/gizmo drags.
const INTERACTIVE_ANIM_FX_WORK_PIXELS: u64 = 524_288;

/// Default memory budget (`128 MiB`) for the global cross-render `PreparedAnimFx` LRU cache.
pub const DEFAULT_ANIM_FX_CACHE_BYTES: usize = 128 * 1024 * 1024;

static INTERACTIVE_DRAFT_DEPTH: AtomicUsize = AtomicUsize::new(0);

/// Scoped RAII guard enabling interactive draft quality caps for procedural Anim FX evaluation.
///
/// While at least one guard is active, `work_grid_dims` caps at 0.5 MP, Light Rays cap at 16
/// samples, and `evaluate_layer_anim_fx` bypasses the global [`DEFAULT_ANIM_FX_CACHE_BYTES`] cache
/// so draft buffers never pollute full-resolution entries.
pub struct InteractiveDraftGuard {
    _private: (),
}

impl InteractiveDraftGuard {
    /// Enters an interactive draft scope; restored automatically on drop.
    pub fn enter() -> Self {
        INTERACTIVE_DRAFT_DEPTH.fetch_add(1, Ordering::Release);
        Self { _private: () }
    }

    /// True while at least one [`InteractiveDraftGuard`] is active.
    #[inline]
    pub fn is_active() -> bool {
        is_interactive_draft()
    }
}

impl Drop for InteractiveDraftGuard {
    fn drop(&mut self) {
        INTERACTIVE_DRAFT_DEPTH.fetch_sub(1, Ordering::Release);
    }
}

/// True when at least one [`InteractiveDraftGuard`] is currently active.
#[inline]
pub(crate) fn is_interactive_draft() -> bool {
    INTERACTIVE_DRAFT_DEPTH.load(Ordering::Acquire) > 0
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct AnimFxCacheKey(u64);

struct AnimFxCacheEntry {
    prepared: Arc<PreparedAnimFx>,
    bytes: usize,
    tick: u64,
    _pins: Vec<Weak<Tile>>,
}

struct AnimFxCache {
    entries: HashMap<AnimFxCacheKey, AnimFxCacheEntry>,
    total_bytes: usize,
    tick: u64,
    #[cfg(test)]
    hits: u64,
    #[cfg(test)]
    misses: u64,
}

impl AnimFxCache {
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

    fn get(&mut self, key: AnimFxCacheKey) -> Option<Arc<PreparedAnimFx>> {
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

    fn insert(&mut self, key: AnimFxCacheKey, prepared: Arc<PreparedAnimFx>, bytes: usize, pins: Vec<Weak<Tile>>) {
        if bytes > DEFAULT_ANIM_FX_CACHE_BYTES {
            return;
        }
        if let Some(prev) = self.entries.remove(&key) {
            self.total_bytes = self.total_bytes.saturating_sub(prev.bytes);
        }
        while self.total_bytes.saturating_add(bytes) > DEFAULT_ANIM_FX_CACHE_BYTES {
            let Some(victim) = self.entries.iter().min_by_key(|(_, e)| e.tick).map(|(&k, _)| k) else {
                break;
            };
            if let Some(evicted) = self.entries.remove(&victim) {
                self.total_bytes = self.total_bytes.saturating_sub(evicted.bytes);
            }
        }
        self.tick = self.tick.saturating_add(1);
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        self.entries.insert(key, AnimFxCacheEntry { prepared, bytes, tick: self.tick, _pins: pins });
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

fn anim_fx_cache() -> &'static Mutex<AnimFxCache> {
    static CACHE: OnceLock<Mutex<AnimFxCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(AnimFxCache::new()))
}

/// Drops every cached [`PreparedAnimFx`] entry from the global Anim FX cache.
pub fn purge_anim_fx_cache() {
    anim_fx_cache().lock().unwrap_or_else(PoisonError::into_inner).clear();
}

#[cfg(test)]
pub(crate) fn anim_fx_cache_stats() -> (u64, u64) {
    let c = anim_fx_cache().lock().unwrap_or_else(PoisonError::into_inner);
    (c.hits, c.misses)
}

#[cfg(test)]
pub(crate) fn anim_fx_test_guard() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(())).lock().unwrap_or_else(PoisonError::into_inner)
}

#[inline]
fn canon_f32_bits(v: f32) -> u32 {
    if v.is_nan() || v == 0.0 { 0.0f32.to_bits() } else { v.to_bits() }
}

fn prepared_anim_fx_bytes(prepared: &PreparedAnimFx) -> usize {
    let px_size = std::mem::size_of::<[f32; 4]>();
    let buf_bytes = prepared.buf.px.len().saturating_mul(px_size);
    let premul_bytes = prepared.premul_downscaled.as_ref().map_or(0, |v| v.len().saturating_mul(px_size));
    buf_bytes.saturating_add(premul_bytes)
}

/// Maximum pixels decoded per strip when downsampling a >4 MP working rect.
const DOWNSAMPLE_STRIP_PIXELS: u64 = 524_288;

/// Prepared Anim FX result for one layer at one frame, shared across all render tiles in [`Ctx`].
pub(crate) struct PreparedAnimFx {
    pub(crate) work_rect: Rect,
    pub(crate) buf: Buffer,
    pub(crate) downscaled: bool,
    pub(crate) premul_downscaled: Option<Vec<[f32; 4]>>,
}

/// Mapping between the working grid (`0..w` × `0..h`) and document pixel coordinates.
#[derive(Clone, Copy)]
struct GridSpace {
    work_rect: Rect,
    canvas: Rect,
    w: usize,
    h: usize,
    scale_x: f32,
    scale_y: f32,
    inv_scale_x: f32,
    inv_scale_y: f32,
}

impl GridSpace {
    fn new(work_rect: Rect, canvas: Rect, w: u32, h: u32) -> Self {
        let rw = work_rect.width().max(1) as f32;
        let rh = work_rect.height().max(1) as f32;
        let gw = w.max(1) as f32;
        let gh = h.max(1) as f32;
        Self {
            work_rect,
            canvas,
            w: w.max(1) as usize,
            h: h.max(1) as usize,
            scale_x: gw / rw,
            scale_y: gh / rh,
            inv_scale_x: rw / gw,
            inv_scale_y: rh / gh,
        }
    }

    #[inline]
    fn doc_x(self, gx: usize) -> f32 {
        self.work_rect.x0 as f32 + (gx as f32 + 0.5) * self.inv_scale_x - 0.5
    }

    #[inline]
    fn doc_y(self, gy: usize) -> f32 {
        self.work_rect.y0 as f32 + (gy as f32 + 0.5) * self.inv_scale_y - 0.5
    }

    #[inline]
    fn to_grid_x(self, doc_x: f32) -> f64 {
        f64::from((doc_x - self.work_rect.x0 as f32 + 0.5) * self.scale_x - 0.5)
    }

    #[inline]
    fn to_grid_y(self, doc_y: f32) -> f64 {
        f64::from((doc_y - self.work_rect.y0 as f32 + 0.5) * self.scale_y - 0.5)
    }
}

#[inline]
fn finite_clamp(v: f32, fallback: f32, lo: f32, hi: f32) -> f32 {
    let v = if v.is_finite() { v } else { fallback };
    v.clamp(lo, hi)
}

#[inline]
fn sanitize_rgb(rgb: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    [
        finite_clamp(rgb[0], fallback[0], 0.0, 1.0),
        finite_clamp(rgb[1], fallback[1], 0.0, 1.0),
        finite_clamp(rgb[2], fallback[2], 0.0, 1.0),
    ]
}

/// Evaluates `layer`'s effective [`LayerAnimFx`] at `frame`, applying any enabled keyed FX scalar
/// overrides from `layer.anim_motion` without mutating the document.
pub fn effective_anim_fx(layer: &Layer, frame: usize) -> Option<std::borrow::Cow<'_, LayerAnimFx>> {
    let fx = layer.anim_fx.as_deref()?;
    if let Some(m) = layer.anim_motion.as_deref().filter(|m| m.enabled && m.has_fx_keys()) {
        Some(std::borrow::Cow::Owned(m.eval_fx_at(fx, frame)))
    } else {
        Some(std::borrow::Cow::Borrowed(fx))
    }
}

fn cel_shading_blur_pad(cs: &AnimFxCelShading) -> i32 {
    let sh_opacity = finite_clamp(cs.shadow_opacity, 0.45, 0.0, 1.0);
    let sh_w = finite_clamp(cs.shadow_width_px, 16.0, 0.0, MAX_CEL_SHADOW_WIDTH_PX);
    let sh_soft = finite_clamp(cs.shadow_softness, 0.08, 0.0, 1.0);
    let sh_blur = if sh_opacity > 1e-6 && sh_w > 1e-4 { 0.8 + sh_soft * sh_w * 0.35 } else { 0.0 };

    let rim_int = finite_clamp(cs.rim_intensity, 0.75, 0.0, MAX_CEL_RIM_INTENSITY);
    let rim_w = finite_clamp(cs.rim_width_px, 5.0, 0.0, MAX_CEL_RIM_WIDTH_PX);
    let rim_soft = finite_clamp(cs.rim_softness, 0.10, 0.0, 1.0);
    let rim_blur = if cs.rim_enabled && rim_int > 1e-6 && rim_w > 1e-4 { 0.8 + rim_soft * rim_w * 0.35 } else { 0.0 };

    (sh_blur.max(rim_blur) * 1.5).ceil().clamp(2.0, 48.0) as i32
}

/// Document-space bounds that `layer`'s active Anim FX can affect within `canvas` at `frame`,
/// using `doc` (when present) to evaluate synced camera wind instead of a conservative cap.
pub fn anim_fx_bounds_for_doc_at(doc: Option<&Document>, layer: &Layer, canvas: Rect, frame: usize, fps: f32) -> Rect {
    if canvas.is_empty() {
        return Rect::EMPTY;
    }
    let Some(fx) = effective_anim_fx(layer, frame) else {
        return Rect::EMPTY;
    };
    if !fx.is_active() {
        return Rect::EMPTY;
    }
    if fx.water.enabled || fx.light_rays.enabled || fx.drift.enabled {
        return canvas;
    }
    let unbounded = Rect::new(i32::MIN / 4, i32::MIN / 4, i32::MAX / 4, i32::MAX / 4);
    let allow_unbounded = layer.has_active_anim_motion()
        && !crate::advanced::shapeless(layer)
        && !matches!(layer.content, photocraft_doc::LayerContent::Fill(_))
        && crate::extents::transparent_outside(layer);
    let (mut base, is_unbounded) = if allow_unbounded {
        let b = crate::extents::layer_bounds(layer, unbounded);
        if b == unbounded {
            (crate::extents::layer_bounds(layer, canvas), false)
        } else {
            (b, true)
        }
    } else {
        (crate::extents::layer_bounds(layer, canvas), false)
    };
    if layer.has_active_anim_puppet() {
        let pb = crate::puppet::puppet_bounds_at(layer, canvas, frame);
        if !pb.is_empty() {
            base = if base.is_empty() { pb } else { base.union(&pb) };
        }
    }
    if base.is_empty() {
        return Rect::EMPTY;
    }
    let (wave_amp, sway_bias) = if fx.wave.enabled {
        if fx.wave.sync_camera_wind {
            match doc {
                Some(d) => {
                    let tl_step = d.timeline.as_ref().map_or(1, |t| t.step.max(1));
                    let q_frame = fx.timing.effective_step_frame(frame, tl_step);
                    let wind = eval_camera_wind_at(d, crate::motion::layer_effective_z(layer, frame), q_frame, fps);
                    effective_wave_wind_params(&fx.wave, wind)
                }
                None => {
                    let base_amp = finite_clamp(fx.wave.amplitude_px, 10.0, 0.0, MAX_ANIM_FX_AMPLITUDE_PX);
                    let base_bias = finite_clamp(fx.wave.sway_bias, 0.0, -3.0, 3.0);
                    let resp = finite_clamp(fx.wave.camera_wind_response, 1.0, 0.0, MAX_CAMERA_WIND_RESPONSE);
                    let max_amp = (base_amp * (1.0 + 4.0 * 0.65 * resp)).clamp(0.0, MAX_ANIM_FX_AMPLITUDE_PX);
                    let max_bias = (base_bias.abs() + 4.0 * 0.45 * resp).min(3.0);
                    (max_amp, max_bias)
                }
            }
        } else {
            (
                finite_clamp(fx.wave.amplitude_px, 10.0, 0.0, MAX_ANIM_FX_AMPLITUDE_PX),
                finite_clamp(fx.wave.sway_bias, 0.0, -3.0, 3.0),
            )
        }
    } else {
        (0.0, 0.0)
    };
    let turb_strength = if fx.turbulence.enabled { finite_clamp(fx.turbulence.strength_px, 8.0, 0.0, MAX_ANIM_FX_AMPLITUDE_PX) } else { 0.0 };
    let boil_amp = if fx.line_boil.enabled { finite_clamp(fx.line_boil.amplitude_px, 2.0, 0.0, MAX_LINE_BOIL_AMPLITUDE_PX) } else { 0.0 };
    let mut max_disp = (wave_amp * (1.0 + sway_bias.abs()) + turb_strength + boil_amp).ceil() as i32 + 2;
    if fx.cel_shading.enabled {
        max_disp = max_disp.max(cel_shading_blur_pad(&fx.cel_shading));
    }
    let inflated = base.inflate(max_disp);
    if is_unbounded { inflated } else { inflated.intersect(&canvas) }
}

/// Document-space bounds that `layer`'s active Anim FX can affect within `canvas` at `frame`.
pub fn anim_fx_bounds_at(layer: &Layer, canvas: Rect, frame: usize) -> Rect {
    anim_fx_bounds_for_doc_at(None, layer, canvas, frame, 24.0)
}

/// Document-space bounds that `layer`'s active Anim FX can affect within `canvas` (at frame 0).
pub(crate) fn anim_fx_bounds(layer: &Layer, canvas: Rect) -> Rect {
    anim_fx_bounds_at(layer, canvas, 0)
}

/// Exact angular phase (radians) for an effect oscillating at `hz`.
/// When `timing.seamless_loop` is enabled, `eff_cycles` is quantized to an integer >= 1 so
/// frame `0` and frame `loop_frames` produce bit-exact identical angles with zero seam jump.
pub fn effect_theta(timing: &AnimFxTiming, hz: f32, frame: usize, fps: f32, scene_duration: usize) -> f32 {
    let safe_fps = if fps.is_finite() && fps > 0.0 { fps } else { 24.0 };
    let speed = finite_clamp(timing.speed, 1.0, 0.0, MAX_ANIM_FX_SPEED);
    let hz = finite_clamp(hz, 0.0, 0.0, MAX_ANIM_FX_FREQ_HZ);
    let phase_offset = finite_clamp(timing.phase_offset, 0.0, -MAX_ANIM_FX_PHASE_OFFSET, MAX_ANIM_FX_PHASE_OFFSET);
    if timing.seamless_loop {
        let cycle_len = if timing.loop_frames > 0 { timing.loop_frames.min(MAX_ANIM_FX_LOOP_FRAMES) as usize } else { scene_duration.max(1) };
        if speed <= 0.0 || hz <= 0.0 {
            TAU * phase_offset
        } else {
            let eff_cycles = (speed * hz * (cycle_len as f32 / safe_fps)).round().max(1.0);
            let u = (frame % cycle_len) as f32 / cycle_len as f32;
            TAU * (u * eff_cycles + phase_offset)
        }
    } else {
        let (phase, _) = timing.eval_time_and_envelope(frame, safe_fps, scene_duration);
        TAU * (phase * hz)
    }
}

fn work_grid_dims(work_rect: Rect) -> (u32, u32, bool) {
    let rw = work_rect.width().max(1);
    let rh = work_rect.height().max(1);
    let max_pixels = if is_interactive_draft() { INTERACTIVE_ANIM_FX_WORK_PIXELS } else { MAX_ANIM_FX_WORK_PIXELS };
    let area = u64::from(rw).saturating_mul(u64::from(rh));
    if area <= max_pixels {
        return (rw, rh, false);
    }
    let scale = (max_pixels as f64 / area as f64).sqrt();
    let mut gw = ((f64::from(rw) * scale).floor() as u32).max(1);
    let mut gh = ((f64::from(rh) * scale).floor() as u32).max(1);
    while u64::from(gw).saturating_mul(u64::from(gh)) > max_pixels {
        if gw >= gh && gw > 1 {
            gw -= 1;
        } else if gh > 1 {
            gh -= 1;
        } else {
            break;
        }
    }
    (gw, gh, true)
}

/// Renders `layer`'s base content into a working buffer of `(grid.w, grid.h)` without exceeding
/// [`MAX_ANIM_FX_WORK_PIXELS`] peak memory even on >8K canvases.
fn render_base_into_grid(layer: &Layer, grid: GridSpace, downscaled: bool, cx: &Ctx) -> Option<Buffer> {
    if !downscaled {
        let mut buf = crate::content::render_content_raw(layer, grid.work_rect, cx)?;
        buf.rect = Rect::from_xywh(0, 0, grid.w as u32, grid.h as u32);
        return Some(buf);
    }
    let mut out = Buffer::transparent(Rect::from_xywh(0, 0, grid.w as u32, grid.h as u32));
    let rw = grid.work_rect.width().max(1);
    let tile_w = (DOWNSAMPLE_STRIP_PIXELS.min(16_384) as u32).min(rw).max(1) as i32;
    let max_strip_h = (DOWNSAMPLE_STRIP_PIXELS / u64::from(tile_w.max(1) as u32)).clamp(1, 256) as i32;
    let mut gy = 0usize;
    while gy < grid.h {
        let sy0 = (grid.doc_y(gy).floor() as i32).clamp(grid.work_rect.y0, grid.work_rect.y1 - 1);
        let mut gy_end = gy + 1;
        let mut sy1 = (sy0 + 2).min(grid.work_rect.y1);
        while gy_end < grid.h {
            let next_y = (grid.doc_y(gy_end).floor() as i32).clamp(grid.work_rect.y0, grid.work_rect.y1 - 1);
            let next_y1 = (next_y + 2).min(grid.work_rect.y1);
            if next_y1.saturating_sub(sy0) > max_strip_h {
                break;
            }
            sy1 = next_y1;
            gy_end += 1;
        }
        fill_downsampled_band(layer, grid, cx, gy, gy_end, sy0, sy1, tile_w, &mut out)?;
        gy = gy_end;
    }
    Some(out)
}

#[allow(clippy::too_many_arguments)]
fn fill_downsampled_band(
    layer: &Layer,
    grid: GridSpace,
    cx: &Ctx,
    gy_start: usize,
    gy_end: usize,
    sy0: i32,
    sy1: i32,
    tile_w: i32,
    out: &mut Buffer,
) -> Option<()> {
    let mut gx = 0usize;
    while gx < grid.w {
        let sx0 = (grid.doc_x(gx).floor() as i32).clamp(grid.work_rect.x0, grid.work_rect.x1 - 1);
        let mut gx_end = gx + 1;
        let mut sx1 = (sx0 + 2).min(grid.work_rect.x1);
        while gx_end < grid.w {
            let next_x = (grid.doc_x(gx_end).floor() as i32).clamp(grid.work_rect.x0, grid.work_rect.x1 - 1);
            let next_x1 = (next_x + 2).min(grid.work_rect.x1);
            if next_x1.saturating_sub(sx0) > tile_w {
                break;
            }
            sx1 = next_x1;
            gx_end += 1;
        }
        let strip_rect = Rect::new(sx0, sy0, sx1, sy1);
        let strip = crate::content::render_content_raw(layer, strip_rect, cx)?;
        let premul = precompute_premul(&strip.px);
        let pgrid = PremulGrid { rect: strip_rect, stride: strip_rect.width() as usize, px: &premul };
        for y in gy_start..gy_end {
            let dy = f64::from(grid.doc_y(y));
            let row_off = y * grid.w;
            for x in gx..gx_end {
                let dx = f64::from(grid.doc_x(x));
                let sample = sample_bilinear_premul_grid(pgrid, dx, dy);
                if let Some(dst) = out.px.get_mut(row_off + x) {
                    *dst = unpremultiply(sample);
                }
            }
        }
        gx = gx_end;
    }
    Some(())
}

// ---------------------------------------------------------------------------------------------
// Motion Pin Mask evaluation & fast separable 1D Gaussian feather

fn build_gaussian_half_kernel(radius: f32) -> Vec<f32> {
    let sigma = (radius * 0.5).max(0.35);
    let k_rad = (sigma * 3.0).ceil().clamp(1.0, 96.0) as usize;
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

fn blur_f32_horiz_row(src_row: &[f32], dst_row: &mut [f32], weights: &[f32]) {
    let w = src_row.len();
    if w == 0 {
        return;
    }
    let max_x = w - 1;
    let w0 = weights.first().copied().unwrap_or(1.0);
    for (x, dst) in dst_row.iter_mut().enumerate() {
        let mut acc = src_row.get(x).copied().unwrap_or(0.0) * w0;
        for (d, &wt) in weights.iter().enumerate().skip(1) {
            let l = src_row.get(x.saturating_sub(d)).copied().unwrap_or(0.0);
            let r = src_row.get(x.saturating_add(d).min(max_x)).copied().unwrap_or(0.0);
            acc += (l + r) * wt;
        }
        *dst = acc.clamp(0.0, 1.0);
    }
}

fn blur_f32_vert_row(src: &[f32], w: usize, h: usize, y: usize, dst_row: &mut [f32], weights: &[f32]) {
    if w == 0 || h == 0 {
        return;
    }
    let max_y = h - 1;
    let w0 = weights.first().copied().unwrap_or(1.0);
    if let Some(center) = src.get(y * w..(y + 1) * w) {
        for (dst, &c) in dst_row.iter_mut().zip(center) {
            *dst = c * w0;
        }
    }
    for (d, &wt) in weights.iter().enumerate().skip(1) {
        let uy = y.saturating_sub(d);
        let dy = y.saturating_add(d).min(max_y);
        let (Some(up), Some(dn)) = (src.get(uy * w..(uy + 1) * w), src.get(dy * w..(dy + 1) * w)) else {
            continue;
        };
        for ((dst, &u), &b) in dst_row.iter_mut().zip(up).zip(dn) {
            *dst += (u + b) * wt;
        }
    }
    for dst in dst_row.iter_mut() {
        *dst = dst.clamp(0.0, 1.0);
    }
}

fn blur_mask_weights_full(src: &[f32], w: usize, h: usize, radius: f32) -> Vec<f32> {
    let weights = build_gaussian_half_kernel(radius);
    let mut tmp = vec![0.0f32; w * h];
    let mut dst = vec![0.0f32; w * h];
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        tmp.par_chunks_mut(w).zip(src.par_chunks(w)).for_each(|(d_row, s_row)| blur_f32_horiz_row(s_row, d_row, &weights));
        dst.par_chunks_mut(w).enumerate().for_each(|(y, d_row)| blur_f32_vert_row(&tmp, w, h, y, d_row, &weights));
    }
    #[cfg(target_arch = "wasm32")]
    {
        for (d_row, s_row) in tmp.chunks_mut(w).zip(src.chunks(w)) {
            blur_f32_horiz_row(s_row, d_row, &weights);
        }
        for (y, d_row) in dst.chunks_mut(w).enumerate() {
            blur_f32_vert_row(&tmp, w, h, y, d_row, &weights);
        }
    }
    dst
}

fn box_downsample_f32(src: &[f32], w: usize, h: usize, factor: usize) -> (Vec<f32>, usize, usize) {
    let dw = w.div_ceil(factor).max(1);
    let dh = h.div_ceil(factor).max(1);
    let mut small = vec![0.0f32; dw * dh];
    let eval_row = |dy: usize, out_row: &mut [f32]| {
        let sy0 = dy * factor;
        let sy1 = (sy0 + factor).min(h);
        for (dx, dst) in out_row.iter_mut().enumerate() {
            let sx0 = dx * factor;
            let sx1 = (sx0 + factor).min(w);
            let mut sum = 0.0f32;
            let mut count = 0u32;
            for sy in sy0..sy1 {
                let row_off = sy * w;
                for sx in sx0..sx1 {
                    sum += src.get(row_off + sx).copied().unwrap_or(0.0);
                    count += 1;
                }
            }
            *dst = if count > 0 { sum / count as f32 } else { 0.0 };
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        small.par_chunks_mut(dw).enumerate().for_each(|(dy, row)| eval_row(dy, row));
    }
    #[cfg(target_arch = "wasm32")]
    {
        for (dy, row) in small.chunks_mut(dw).enumerate() {
            eval_row(dy, row);
        }
    }
    (small, dw, dh)
}

fn bilinear_upsample_f32(small: &[f32], dw: usize, dh: usize, w: usize, h: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; w * h];
    let scale_x = dw as f32 / w as f32;
    let scale_y = dh as f32 / h as f32;
    let eval_row = |y: usize, out_row: &mut [f32]| {
        let sy = (y as f32 + 0.5) * scale_y - 0.5;
        for (x, dst_v) in out_row.iter_mut().enumerate() {
            let sx = (x as f32 + 0.5) * scale_x - 0.5;
            *dst_v = sample_bilinear_clamped_f32(small, dw, dh, sx, sy);
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        dst.par_chunks_mut(w).enumerate().for_each(|(y, row)| eval_row(y, row));
    }
    #[cfg(target_arch = "wasm32")]
    {
        for (y, row) in dst.chunks_mut(w).enumerate() {
            eval_row(y, row);
        }
    }
    dst
}

fn blur_mask_weights(src: &[f32], w: usize, h: usize, radius: f32) -> Vec<f32> {
    if w == 0 || h == 0 || radius <= 0.25 {
        return src.to_vec();
    }
    if radius > 8.0 && w >= 256 && h >= 256 {
        let factor = if radius > 20.0 && w >= 512 && h >= 512 { 4usize } else { 2usize };
        let (small, dw, dh) = box_downsample_f32(src, w, h, factor);
        let blurred = blur_mask_weights_full(&small, dw, dh, radius / factor as f32);
        return bilinear_upsample_f32(&blurred, dw, dh, w, h);
    }
    blur_mask_weights_full(src, w, h, radius)
}

#[derive(Debug, PartialEq)]
enum MotionMaskEval {
    FullMotion,
    PinnedAll,
    Uniform(f32),
    PerPixel(Vec<f32>),
}

fn read_mask_downscaled(mask: &AnimFxMask, grid: GridSpace) -> Vec<f32> {
    let ch = mask.surface.format().channels().max(1);
    let default_v = clamp_px(mask.surface.default_pixel().first().copied().unwrap_or(1.0));
    let mut weights = vec![default_v; grid.w * grid.h];
    let rw = grid.work_rect.width().max(1);
    let tile_w = (DOWNSAMPLE_STRIP_PIXELS.min(16_384) as u32).min(rw).max(1) as i32;
    for gy in 0..grid.h {
        let sy = (grid.doc_y(gy).round() as i32).clamp(grid.work_rect.y0, grid.work_rect.y1 - 1);
        let row_rect = Rect::new(grid.work_rect.x0, sy, grid.work_rect.x1, sy + 1);
        if !mask.surface.has_tiles_in(row_rect) {
            continue;
        }
        let row_off = gy * grid.w;
        let mut gx = 0usize;
        while gx < grid.w {
            let sx0 = (grid.doc_x(gx).round() as i32).clamp(grid.work_rect.x0, grid.work_rect.x1 - 1);
            let mut gx_end = gx + 1;
            let mut sx1 = (sx0 + 1).min(grid.work_rect.x1);
            while gx_end < grid.w {
                let nx = (grid.doc_x(gx_end).round() as i32).clamp(grid.work_rect.x0, grid.work_rect.x1 - 1);
                let nx1 = (nx + 1).min(grid.work_rect.x1);
                if nx1.saturating_sub(sx0) > tile_w {
                    break;
                }
                sx1 = nx1;
                gx_end += 1;
            }
            let strip_rect = Rect::new(sx0, sy, sx1, sy + 1);
            if mask.surface.has_tiles_in(strip_rect)
                && let Ok(raw) = mask.surface.try_read_region(strip_rect)
            {
                for x in gx..gx_end {
                    let sx = (grid.doc_x(x).round() as i32).clamp(sx0, sx1 - 1);
                    let idx = (sx - sx0) as usize * ch;
                    let v = clamp_px(raw.get(idx).copied().unwrap_or(default_v));
                    if let Some(dst) = weights.get_mut(row_off + x) {
                        *dst = v;
                    }
                }
            }
            gx = gx_end;
        }
    }
    weights
}

fn strip_anim_fx_recursive(layer: &mut Layer, depth: usize) {
    if depth > photocraft_doc::MAX_GROUP_DEPTH {
        return;
    }
    layer.anim_fx = None;
    if let LayerContent::Group(g) = &mut layer.content {
        for child in &mut g.children {
            strip_anim_fx_recursive(child, depth + 1);
        }
    }
}

/// Renders a live, animated, or hidden reference layer's resolved alpha over `grid` without
/// allowing self-references or recursive Anim FX evaluation (breaking A<->B cycles).
fn render_ref_layer_alpha(
    doc: &Document,
    self_id: LayerId,
    ref_id: LayerId,
    grid: GridSpace,
    downscaled: bool,
    cx: &Ctx,
) -> Option<Vec<f32>> {
    if ref_id == self_id {
        return None;
    }
    let ref_layer = doc.layer(ref_id)?;
    if matches!(ref_layer.content, LayerContent::Adjustment(_)) {
        return None;
    }
    let self_world = crate::motion::layer_world_affine(doc, self_id, cx.anim_frame);
    let ref_world = crate::motion::layer_world_affine(doc, ref_id, cx.anim_frame);
    // Map the reference layer into the target layer's rest-pose space (the target's own world
    // affine is applied after Anim FX, so the reference must be pre-compensated).
    let world_affine = if crate::motion::affine_is_identity(&self_world) {
        ref_world
    } else {
        let inv_self = self_world.inverse()?;
        ref_world.then(&inv_self)
    };
    let mut cloned = ref_layer.clone();
    cloned.visible = true;
    cloned.opacity = 1.0;
    cloned.blend = photocraft_color::BlendMode::Normal;
    cloned.clipped = false;
    // `world_affine` already includes `ref_layer`'s own local motion; clear it so `composite_layer` applies it once.
    cloned.anim_motion = None;
    strip_anim_fx_recursive(&mut cloned, 0);
    let scope = crate::advanced::Scope { root: true, isolated: false, world_affine };

    if !downscaled {
        let mut buf = Buffer::transparent(grid.work_rect);
        crate::composite::composite_layer(&cloned, &[], &mut buf, cx, None, scope);
        let mut out = buf.px.iter().map(|p| clamp_px(p[3])).collect::<Vec<_>>();
        out.resize(grid.w.saturating_mul(grid.h), 0.0);
        return Some(out);
    }

    let mut out = vec![0.0f32; grid.w.saturating_mul(grid.h)];
    let rw = grid.work_rect.width().max(1);
    let tile_w = (DOWNSAMPLE_STRIP_PIXELS.min(16_384) as u32).min(rw).max(1) as i32;
    let max_strip_h = (DOWNSAMPLE_STRIP_PIXELS / u64::from(tile_w.max(1) as u32)).clamp(1, 256) as i32;
    let mut gy = 0usize;
    while gy < grid.h {
        let sy0 = (grid.doc_y(gy).floor() as i32).clamp(grid.work_rect.y0, grid.work_rect.y1 - 1);
        let mut gy_end = gy + 1;
        let mut sy1 = (sy0 + 2).min(grid.work_rect.y1);
        while gy_end < grid.h {
            let next_y = (grid.doc_y(gy_end).floor() as i32).clamp(grid.work_rect.y0, grid.work_rect.y1 - 1);
            let next_y1 = (next_y + 2).min(grid.work_rect.y1);
            if next_y1.saturating_sub(sy0) > max_strip_h {
                break;
            }
            sy1 = next_y1;
            gy_end += 1;
        }
        let mut gx = 0usize;
        while gx < grid.w {
            let sx0 = (grid.doc_x(gx).floor() as i32).clamp(grid.work_rect.x0, grid.work_rect.x1 - 1);
            let mut gx_end = gx + 1;
            let mut sx1 = (sx0 + 2).min(grid.work_rect.x1);
            while gx_end < grid.w {
                let next_x = (grid.doc_x(gx_end).floor() as i32).clamp(grid.work_rect.x0, grid.work_rect.x1 - 1);
                let next_x1 = (next_x + 2).min(grid.work_rect.x1);
                if next_x1.saturating_sub(sx0) > tile_w {
                    break;
                }
                sx1 = next_x1;
                gx_end += 1;
            }
            let strip_rect = Rect::new(sx0, sy0, sx1, sy1);
            let mut strip = Buffer::transparent(strip_rect);
            crate::composite::composite_layer(&cloned, &[], &mut strip, cx, None, scope);
            let sw = strip_rect.width() as usize;
            let sh = strip_rect.height() as usize;
            let alpha_map: Vec<f32> = strip.px.iter().map(|p| clamp_px(p[3])).collect();
            for y in gy..gy_end {
                let sy = grid.doc_y(y) - strip_rect.y0 as f32;
                let row_off = y * grid.w;
                for x in gx..gx_end {
                    let sx = grid.doc_x(x) - strip_rect.x0 as f32;
                    if let Some(dst) = out.get_mut(row_off + x) {
                        *dst = sample_bilinear_clamped_f32(&alpha_map, sw, sh, sx, sy);
                    }
                }
            }
            gx = gx_end;
        }
        gy = gy_end;
    }
    Some(out)
}

fn read_painted_mask_weights(mask: &AnimFxMask, grid: GridSpace, downscaled: bool) -> Vec<f32> {
    let n = grid.w.saturating_mul(grid.h);
    let default_v = clamp_px(mask.surface.default_pixel().first().copied().unwrap_or(1.0));
    if mask.surface.tile_count() == 0 || !mask.surface.has_tiles_in(grid.work_rect) {
        return vec![default_v; n];
    }
    let mut weights = if !downscaled {
        let ch = mask.surface.format().channels().max(1);
        match mask.surface.try_read_region(grid.work_rect) {
            Ok(raw) if ch == 1 && raw.len() == n => raw.into_iter().map(clamp_px).collect(),
            Ok(raw) => raw.chunks_exact(ch).map(|c| clamp_px(c.first().copied().unwrap_or(default_v))).collect(),
            Err(_) => vec![default_v; n],
        }
    } else {
        read_mask_downscaled(mask, grid)
    };
    if weights.len() != n {
        weights.resize(n, default_v);
    }
    weights
}

fn finalize_mask_weights(mask: &AnimFxMask, mut weights: Vec<f32>, grid: GridSpace) -> MotionMaskEval {
    let feather_px = finite_clamp(mask.feather_px, 0.0, 0.0, MAX_MASK_FEATHER_PX);
    let scaled_feather = feather_px * 0.5 * (grid.scale_x + grid.scale_y);
    if scaled_feather > 0.25 {
        weights = blur_mask_weights(&weights, grid.w, grid.h, scaled_feather);
    }
    if mask.invert {
        for w in &mut weights {
            *w = (1.0 - *w).clamp(0.0, 1.0);
        }
    }
    MotionMaskEval::PerPixel(weights)
}

fn build_motion_mask_weights_ctx(
    mask: Option<&AnimFxMask>,
    self_id: LayerId,
    grid: GridSpace,
    downscaled: bool,
    cx: &Ctx,
) -> MotionMaskEval {
    let Some(mask) = mask.filter(|m| m.enabled) else {
        return MotionMaskEval::FullMotion;
    };
    if let Some(ref_id) = mask.matte_layer
        && let Some(doc) = cx.doc
        && let Some(occ_alpha) = render_ref_layer_alpha(doc, self_id, ref_id, grid, downscaled, cx)
    {
        let mut weights = read_painted_mask_weights(mask, grid, downscaled);
        for (w, occ_a) in weights.iter_mut().zip(occ_alpha) {
            let matte_w = if mask.matte_pins_motion { 1.0 - occ_a } else { occ_a };
            *w = (*w * matte_w).clamp(0.0, 1.0);
        }
        return finalize_mask_weights(mask, weights, grid);
    }
    build_motion_mask_weights(Some(mask), grid, downscaled)
}

fn build_motion_mask_weights(mask: Option<&AnimFxMask>, grid: GridSpace, downscaled: bool) -> MotionMaskEval {
    let Some(mask) = mask.filter(|m| m.enabled) else {
        return MotionMaskEval::FullMotion;
    };
    if mask.surface.tile_count() == 0 || !mask.surface.has_tiles_in(grid.work_rect) {
        let default_v = clamp_px(mask.surface.default_pixel().first().copied().unwrap_or(1.0));
        let eff = if mask.invert { 1.0 - default_v } else { default_v };
        return if eff >= 1.0 - 1e-6 {
            MotionMaskEval::FullMotion
        } else if eff <= 1e-6 {
            MotionMaskEval::PinnedAll
        } else {
            MotionMaskEval::Uniform(eff)
        };
    }
    let weights = read_painted_mask_weights(mask, grid, downscaled);
    finalize_mask_weights(mask, weights, grid)
}

// ---------------------------------------------------------------------------------------------
// Deterministic pure-Rust 2D gradient fBM noise for Turbulence / Swirl

#[inline]
fn hash_grid_2d(ix: i32, iy: i32, seed: u32) -> u32 {
    let mut h = (ix as u32).wrapping_mul(0x9e37_79b1) ^ (iy as u32).wrapping_mul(0x85eb_ca77) ^ seed.wrapping_mul(0xc2b2_ae3d);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b_3c6d);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297a_2d39);
    h ^ (h >> 15)
}

#[inline]
fn grad_dot_2d(h: u32, dx: f32, dy: f32) -> f32 {
    const D: f32 = std::f32::consts::FRAC_1_SQRT_2;
    match h & 7 {
        0 => dx,
        1 => -dx,
        2 => dy,
        3 => -dy,
        4 => (dx + dy) * D,
        5 => (-dx + dy) * D,
        6 => (dx - dy) * D,
        _ => (-dx - dy) * D,
    }
}

#[inline]
fn fade_quintic(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

fn grad_noise_2d(x: f32, y: f32, seed: u32) -> f32 {
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let fx = x - ix as f32;
    let fy = y - iy as f32;
    let u = fade_quintic(fx);
    let v = fade_quintic(fy);
    let g00 = grad_dot_2d(hash_grid_2d(ix, iy, seed), fx, fy);
    let g10 = grad_dot_2d(hash_grid_2d(ix.wrapping_add(1), iy, seed), fx - 1.0, fy);
    let g01 = grad_dot_2d(hash_grid_2d(ix, iy.wrapping_add(1), seed), fx, fy - 1.0);
    let g11 = grad_dot_2d(hash_grid_2d(ix.wrapping_add(1), iy.wrapping_add(1), seed), fx - 1.0, fy - 1.0);
    let nx0 = g00 + (g10 - g00) * u;
    let nx1 = g01 + (g11 - g01) * u;
    nx0 + (nx1 - nx0) * v
}

fn fbm_2d(x: f32, y: f32, octaves: u8, seed: u32) -> f32 {
    let mut sum = 0.0f32;
    let mut amp = 1.0f32;
    let mut freq = 1.0f32;
    let mut norm = 0.0f32;
    for o in 0..octaves {
        sum += grad_noise_2d(x * freq, y * freq, seed.wrapping_add(u32::from(o).wrapping_mul(0x9e37_79b9))) * amp;
        norm += amp;
        amp *= 0.5;
        freq *= 2.0;
    }
    if norm > 0.0 { sum / norm } else { 0.0 }
}

// ---------------------------------------------------------------------------------------------
// Pass 0.5 — Seamless UV-Wrapping Drift / Scroll

#[allow(clippy::too_many_arguments)]
pub fn eval_drift_axis_offset(
    speed_px_s: f32,
    wrap: bool,
    tile_dim: f32,
    timing: &AnimFxTiming,
    frame: usize,
    safe_fps: f32,
    duration: usize,
) -> f32 {
    let speed_px_s = finite_clamp(speed_px_s, 0.0, -MAX_DRIFT_SPEED_PX_S, MAX_DRIFT_SPEED_PX_S);
    let t_speed = finite_clamp(timing.speed, 1.0, 0.0, MAX_ANIM_FX_SPEED);
    let phase_offset = finite_clamp(timing.phase_offset, 0.0, -MAX_ANIM_FX_PHASE_OFFSET, MAX_ANIM_FX_PHASE_OFFSET);
    let off = if timing.seamless_loop {
        let cycle_len = if timing.loop_frames > 0 { timing.loop_frames.min(MAX_ANIM_FX_LOOP_FRAMES) as usize } else { duration.max(1) };
        if wrap {
            if speed_px_s.abs() <= 1e-4 {
                0.0
            } else if t_speed <= 0.0 {
                phase_offset * tile_dim
            } else {
                let loop_sec = cycle_len as f32 / safe_fps;
                let u = (frame % cycle_len) as f32 / cycle_len as f32;
                let raw_dist = speed_px_s * t_speed * loop_sec;
                let rounded = (raw_dist / tile_dim).round();
                let w_cnt = if rounded == 0.0 { raw_dist.signum() } else { rounded };
                (u * w_cnt + phase_offset) * tile_dim
            }
        } else {
            ((frame % cycle_len) as f32 / safe_fps) * t_speed * speed_px_s
        }
    } else {
        let base = (frame as f32 / safe_fps) * t_speed * speed_px_s;
        if speed_px_s.abs() > 1e-4 { base + phase_offset * tile_dim } else { base }
    };
    if off.is_finite() { off } else { 0.0 }
}

/// Premultiplied bilinear sample wrapping both `ix0` and `ix0 + 1` via `rem_euclid` on wrapped axes
/// (eliminating 1px transparent edge seams) and returning `[0.0; 4]` out-of-bounds on non-wrapped axes.
fn sample_bilinear_premul_wrapped(grid: PremulGrid<'_>, sx: f64, sy: f64, wrap_x: bool, wrap_y: bool) -> [f32; 4] {
    if !sx.is_finite() || !sy.is_finite() {
        return [0.0; 4];
    }
    let w = i64::from(grid.rect.width());
    let h = i64::from(grid.rect.height());
    if w <= 0 || h <= 0 {
        return [0.0; 4];
    }
    let x0_f = sx.floor();
    let y0_f = sy.floor();
    let fx = (sx - x0_f) as f32;
    let fy = (sy - y0_f) as f32;
    let ix0 = x0_f.clamp((i64::MIN / 2) as f64, (i64::MAX / 2) as f64) as i64;
    let iy0 = y0_f.clamp((i64::MIN / 2) as f64, (i64::MAX / 2) as f64) as i64;

    let resolve = |coord: i64, dim: i64, wrap: bool| -> Option<usize> {
        if wrap {
            Some(coord.rem_euclid(dim) as usize)
        } else if (0..dim).contains(&coord) {
            Some(coord as usize)
        } else {
            None
        }
    };

    let rx0 = resolve(ix0, w, wrap_x);
    let rx1 = resolve(ix0.saturating_add(1), w, wrap_x);
    let ry0 = resolve(iy0, h, wrap_y);
    let ry1 = resolve(iy0.saturating_add(1), h, wrap_y);

    let read = |rx: Option<usize>, ry: Option<usize>| -> [f32; 4] {
        match (rx, ry) {
            (Some(x), Some(y)) => grid.px.get(y * grid.stride + x).copied().unwrap_or([0.0; 4]),
            _ => [0.0; 4],
        }
    };

    let p00 = read(rx0, ry0);
    let p10 = read(rx1, ry0);
    let p01 = read(rx0, ry1);
    let p11 = read(rx1, ry1);

    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;

    [
        p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11,
        p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11,
        p00[2] * w00 + p10[2] * w10 + p01[2] * w01 + p11[2] * w11,
        p00[3] * w00 + p10[3] * w10 + p01[3] * w01 + p11[3] * w11,
    ]
}

fn apply_drift_pass(fx: &LayerAnimFx, src: &Buffer, grid: GridSpace, env: f32, frame: usize, fps: f32, duration: usize) -> Buffer {
    let safe_fps = if fps.is_finite() && fps > 0.0 { fps } else { 24.0 };
    let tile_w = grid.work_rect.width().max(1) as f32;
    let tile_h = grid.work_rect.height().max(1) as f32;
    let offset_x = eval_drift_axis_offset(fx.drift.speed_x_px_s, fx.drift.wrap_x, tile_w, &fx.timing, frame, safe_fps, duration) * env;
    let offset_y = eval_drift_axis_offset(fx.drift.speed_y_px_s, fx.drift.wrap_y, tile_h, &fx.timing, frame, safe_fps, duration) * env;
    if offset_x.abs() <= 1e-6 && offset_y.abs() <= 1e-6 {
        return src.clone();
    }
    let dx_grid = f64::from(offset_x) * f64::from(grid.scale_x);
    let dy_grid = f64::from(offset_y) * f64::from(grid.scale_y);
    let wrap_x = fx.drift.wrap_x;
    let wrap_y = fx.drift.wrap_y;
    let premul_px = precompute_premul(&src.px);
    let pgrid = PremulGrid { rect: Rect::from_xywh(0, 0, grid.w as u32, grid.h as u32), stride: grid.w, px: &premul_px };
    let mut dst = Buffer::transparent(src.rect);

    let eval_row = |gy: usize, out_row: &mut [[f32; 4]]| {
        let sy = gy as f64 - dy_grid;
        for (gx, out_px) in out_row.iter_mut().enumerate() {
            let sx = gx as f64 - dx_grid;
            *out_px = unpremultiply(sample_bilinear_premul_wrapped(pgrid, sx, sy, wrap_x, wrap_y));
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        dst.px.par_chunks_mut(grid.w).enumerate().for_each(|(gy, row)| eval_row(gy, row));
    }
    #[cfg(target_arch = "wasm32")]
    {
        for (gy, row) in dst.px.chunks_mut(grid.w).enumerate() {
            eval_row(gy, row);
        }
    }
    dst
}

// ---------------------------------------------------------------------------------------------
// Pass 1 — Motion Displacement (Wave / Wind Sway + Swirl Turbulence + Stepped Line Boil)

fn anchor_weight(mode: MotionAnchorMode, softness: f32, x: f32, y: f32, r: Rect) -> f32 {
    let w = (r.width().saturating_sub(1)).max(1) as f32;
    let h = (r.height().saturating_sub(1)).max(1) as f32;
    let t = match mode {
        MotionAnchorMode::None => return 1.0,
        MotionAnchorMode::Bottom => ((r.y1 - 1) as f32 - y) / h,
        MotionAnchorMode::Top => (y - r.y0 as f32) / h,
        MotionAnchorMode::Left => (x - r.x0 as f32) / w,
        MotionAnchorMode::Right => ((r.x1 - 1) as f32 - x) / w,
        MotionAnchorMode::Center => {
            let cx = r.x0 as f32 + 0.5 * w;
            let cy = r.y0 as f32 + 0.5 * h;
            let rx = (0.5 * w).max(1.0);
            let ry = (0.5 * h).max(1.0);
            ((x - cx) / rx).hypot((y - cy) / ry)
        }
    };
    let t = t.clamp(0.0, 1.0);
    if t <= 0.0 {
        return 0.0;
    }
    let span = softness.clamp(0.0, 1.0).max(0.05);
    let u = (t / span).clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

#[derive(Clone, Copy)]
struct WaveEval {
    enabled: bool,
    amp_env: f32,
    inv_wavelength: f32,
    dir: (f32, f32),
    perp: (f32, f32),
    sway_bias: f32,
    anchor_mode: MotionAnchorMode,
    anchor_softness: f32,
    theta: f32,
}

impl WaveEval {
    fn from_cfg(w: &AnimFxWave, timing: &AnimFxTiming, wind: Option<CameraWindSample>, env: f32, q_frame: usize, fps: f32, duration: usize) -> Self {
        let angle = finite_clamp(w.angle_deg, 0.0, -36000.0, 36000.0).to_radians();
        let (c, s) = (angle.cos(), angle.sin());
        let wavelength = finite_clamp(w.wavelength_px, 160.0, MIN_WAVELENGTH_PX, MAX_WAVELENGTH_PX);
        let (eff_amp, eff_bias) = effective_wave_wind_params(w, wind);
        Self {
            enabled: w.enabled,
            amp_env: eff_amp * env,
            inv_wavelength: 1.0 / wavelength,
            dir: (c, s),
            perp: (-s, c),
            sway_bias: eff_bias,
            anchor_mode: w.anchor_mode,
            anchor_softness: finite_clamp(w.anchor_softness, 0.65, 0.0, 1.0),
            theta: effect_theta(timing, w.frequency_hz, q_frame, fps, duration),
        }
    }

    #[inline]
    fn disp(self, doc_x: f32, doc_y: f32, anchor_rect: Rect) -> (f32, f32) {
        if !self.enabled || self.amp_env <= 1e-6 {
            return (0.0, 0.0);
        }
        let aw = anchor_weight(self.anchor_mode, self.anchor_softness, doc_x, doc_y, anchor_rect);
        if aw <= 0.0 {
            return (0.0, 0.0);
        }
        let s = (doc_x * self.dir.0 + doc_y * self.dir.1) * self.inv_wavelength;
        let osc = (TAU * s - self.theta).sin() + self.sway_bias;
        let mag = osc * self.amp_env * aw;
        (self.perp.0 * mag, self.perp.1 * mag)
    }
}

#[derive(Clone, Copy)]
struct TurbEval {
    enabled: bool,
    strength_env: f32,
    inv_scale: f32,
    octaves: u8,
    swirl: f32,
    seed: u32,
    loop_x: f32,
    loop_y: f32,
}

impl TurbEval {
    fn from_cfg(t: &AnimFxTurbulence, timing: &AnimFxTiming, env: f32, frame: usize, fps: f32, duration: usize) -> Self {
        let theta = effect_theta(timing, t.speed_hz, frame, fps, duration);
        let loop_r = 1.25f32;
        let scale = finite_clamp(t.scale_px, 140.0, MIN_WAVELENGTH_PX, MAX_WAVELENGTH_PX);
        Self {
            enabled: t.enabled,
            strength_env: finite_clamp(t.strength_px, 8.0, 0.0, MAX_ANIM_FX_AMPLITUDE_PX) * env,
            inv_scale: 1.0 / scale,
            octaves: t.octaves.clamp(MIN_TURBULENCE_OCTAVES, MAX_TURBULENCE_OCTAVES),
            swirl: finite_clamp(t.swirl_amount, 0.35, -1.0, 1.0),
            seed: t.seed,
            loop_x: theta.cos() * loop_r,
            loop_y: theta.sin() * loop_r,
        }
    }

    #[inline]
    fn disp(self, doc_x: f32, doc_y: f32) -> (f32, f32) {
        if !self.enabled || self.strength_env <= 1e-6 {
            return (0.0, 0.0);
        }
        let u = doc_x * self.inv_scale + self.loop_x;
        let v = doc_y * self.inv_scale + self.loop_y;
        let nx = fbm_2d(u, v, self.octaves, self.seed);
        let ny = fbm_2d(u + 17.3, v + 31.7, self.octaves, self.seed.wrapping_add(1013));
        let curl_mix = self.swirl.abs();
        let (tx, ty) = if curl_mix > 1e-4 {
            let eps = 0.05f32;
            let inv = 0.25 / eps;
            let c_seed = self.seed.wrapping_add(2027);
            let cu = u + 5.1;
            let cv = v - 9.4;
            let dndx = (fbm_2d(cu + eps, cv, self.octaves, c_seed) - fbm_2d(cu - eps, cv, self.octaves, c_seed)) * inv;
            let dndy = (fbm_2d(cu, cv + eps, self.octaves, c_seed) - fbm_2d(cu, cv - eps, self.octaves, c_seed)) * inv;
            let dir_mix = 1.0 - curl_mix;
            (nx * dir_mix + dndy * self.swirl, ny * dir_mix - dndx * self.swirl)
        } else {
            (nx, ny)
        };
        (tx * self.strength_env, ty * self.strength_env)
    }
}

#[derive(Clone, Copy)]
struct LineBoilEval {
    enabled: bool,
    amp_env: f32,
    inv_scale: f32,
    step_seed: u32,
}

impl LineBoilEval {
    fn from_cfg(lb: &AnimFxLineBoil, env: f32, frame: usize, timeline_step: u32) -> Self {
        let scale = finite_clamp(lb.scale_px, 24.0, MIN_LINE_BOIL_SCALE_PX, MAX_LINE_BOIL_SCALE_PX);
        Self {
            enabled: lb.enabled,
            amp_env: finite_clamp(lb.amplitude_px, 2.0, 0.0, MAX_LINE_BOIL_AMPLITUDE_PX) * env,
            inv_scale: 1.0 / scale,
            step_seed: lb.eval_step_seed(frame, timeline_step),
        }
    }

    #[inline]
    fn disp(self, doc_x: f32, doc_y: f32) -> (f32, f32) {
        if !self.enabled || self.amp_env <= 1e-6 {
            return (0.0, 0.0);
        }
        let u = doc_x * self.inv_scale;
        let v = doc_y * self.inv_scale;
        let bx = fbm_2d(u, v, 2, self.step_seed) * self.amp_env;
        let by = fbm_2d(u + 19.7, v + 41.3, 2, self.step_seed.wrapping_add(1597)) * self.amp_env;
        (bx, by)
    }
}

pub fn compute_wave_anchor_rect(layer: &Layer, canvas: Rect) -> Rect {
    let r = if layer.has_active_anim_motion() {
        let unbounded = Rect::new(i32::MIN / 4, i32::MIN / 4, i32::MAX / 4, i32::MAX / 4);
        let b = crate::extents::layer_bounds(layer, unbounded);
        if b == unbounded {
            crate::extents::layer_bounds(layer, canvas).intersect(&canvas)
        } else {
            b
        }
    } else {
        crate::extents::layer_bounds(layer, canvas).intersect(&canvas)
    };
    if r.is_empty() { canvas } else { r }
}

struct CoarseTurbField {
    data: Vec<[f32; 2]>,
    cw: usize,
    ch: usize,
    stride: usize,
}

impl CoarseTurbField {
    fn build(turb: TurbEval, grid: GridSpace) -> Option<Self> {
        if !turb.enabled || turb.strength_env <= 1e-6 || grid.w < 256 || grid.h < 256 {
            return None;
        }
        let grid_scale_px = (1.0 / turb.inv_scale) * 0.5 * (grid.scale_x + grid.scale_y);
        let stride = if grid_scale_px >= 64.0 {
            4usize
        } else if grid_scale_px >= 24.0 {
            2usize
        } else {
            1usize
        };
        if stride <= 1 {
            return None;
        }
        let cw = grid.w.div_ceil(stride) + 1;
        let ch = grid.h.div_ceil(stride) + 1;
        let mut data = vec![[0.0f32; 2]; cw * ch];
        let eval_row = |cy: usize, row: &mut [[f32; 2]]| {
            let doc_y = grid.doc_y(cy * stride);
            for (cx, cell) in row.iter_mut().enumerate() {
                let (tx, ty) = turb.disp(grid.doc_x(cx * stride), doc_y);
                *cell = [tx, ty];
            }
        };
        #[cfg(not(target_arch = "wasm32"))]
        {
            use rayon::prelude::*;
            data.par_chunks_mut(cw).enumerate().for_each(|(cy, row)| eval_row(cy, row));
        }
        #[cfg(target_arch = "wasm32")]
        {
            for (cy, row) in data.chunks_mut(cw).enumerate() {
                eval_row(cy, row);
            }
        }
        Some(Self { data, cw, ch, stride })
    }

    #[inline]
    fn sample(&self, gx: usize, gy: usize) -> (f32, f32) {
        let cx0 = (gx / self.stride).min(self.cw - 1);
        let cy0 = (gy / self.stride).min(self.ch - 1);
        let cx1 = (cx0 + 1).min(self.cw - 1);
        let cy1 = (cy0 + 1).min(self.ch - 1);
        let inv_stride = 1.0 / self.stride as f32;
        let fx = (gx.saturating_sub(cx0 * self.stride)) as f32 * inv_stride;
        let fy = (gy.saturating_sub(cy0 * self.stride)) as f32 * inv_stride;
        let v00 = self.data.get(cy0 * self.cw + cx0).copied().unwrap_or([0.0; 2]);
        let v10 = self.data.get(cy0 * self.cw + cx1).copied().unwrap_or([0.0; 2]);
        let v01 = self.data.get(cy1 * self.cw + cx0).copied().unwrap_or([0.0; 2]);
        let v11 = self.data.get(cy1 * self.cw + cx1).copied().unwrap_or([0.0; 2]);
        let top_x = v00[0] + (v10[0] - v00[0]) * fx;
        let bot_x = v01[0] + (v11[0] - v01[0]) * fx;
        let top_y = v00[1] + (v10[1] - v00[1]) * fx;
        let bot_y = v01[1] + (v11[1] - v01[1]) * fx;
        (top_x + (bot_x - top_x) * fy, top_y + (bot_y - top_y) * fy)
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_motion_pass(
    layer: &Layer,
    fx: &LayerAnimFx,
    src: &Buffer,
    grid: GridSpace,
    mask_eval: &MotionMaskEval,
    wind: Option<CameraWindSample>,
    env: f32,
    frame: usize,
    q_frame: usize,
    fps: f32,
    duration: usize,
    timeline_step: u32,
) -> Buffer {
    let anchor_rect = compute_wave_anchor_rect(layer, grid.canvas);
    let wave = WaveEval::from_cfg(&fx.wave, &fx.timing, wind, env, q_frame, fps, duration);
    let turb = TurbEval::from_cfg(&fx.turbulence, &fx.timing, env, q_frame, fps, duration);
    let coarse_turb = CoarseTurbField::build(turb, grid);
    // Keep AnimFxLineBoil on unquantized `frame` so its independent `hold_frames` is preserved.
    let boil = LineBoilEval::from_cfg(&fx.line_boil, env, frame, timeline_step);
    let premul_px = precompute_premul(&src.px);
    let pgrid = PremulGrid { rect: Rect::from_xywh(0, 0, grid.w as u32, grid.h as u32), stride: grid.w, px: &premul_px };
    let mut dst = Buffer::transparent(src.rect);

    let eval_row = |gy: usize, out_row: &mut [[f32; 4]]| {
        let doc_y = grid.doc_y(gy);
        let row_off = gy * grid.w;
        for (gx, out_px) in out_row.iter_mut().enumerate() {
            let idx = row_off + gx;
            let mw = match mask_eval {
                MotionMaskEval::FullMotion => 1.0,
                MotionMaskEval::PinnedAll => 0.0,
                MotionMaskEval::Uniform(v) => *v,
                MotionMaskEval::PerPixel(m) => m.get(idx).copied().unwrap_or(1.0),
            };
            if mw <= 1e-6 {
                *out_px = src.px.get(idx).copied().unwrap_or([0.0; 4]);
                continue;
            }
            let doc_x = grid.doc_x(gx);
            let (wx, wy) = wave.disp(doc_x, doc_y, anchor_rect);
            let (tx, ty) = match &coarse_turb {
                Some(ct) => ct.sample(gx, gy),
                None => turb.disp(doc_x, doc_y),
            };
            let (bx, by) = boil.disp(doc_x, doc_y);
            let dx = (wx + tx + bx) * mw;
            let dy = (wy + ty + by) * mw;
            if dx.abs() <= 1e-7 && dy.abs() <= 1e-7 {
                *out_px = src.px.get(idx).copied().unwrap_or([0.0; 4]);
                continue;
            }
            let sx = gx as f64 - f64::from(dx * grid.scale_x);
            let sy = gy as f64 - f64::from(dy * grid.scale_y);
            *out_px = unpremultiply(sample_bilinear_premul_grid(pgrid, sx, sy));
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        dst.px.par_chunks_mut(grid.w).enumerate().for_each(|(gy, row)| eval_row(gy, row));
    }
    #[cfg(target_arch = "wasm32")]
    {
        for (gy, row) in dst.px.chunks_mut(grid.w).enumerate() {
            eval_row(gy, row);
        }
    }
    dst
}

// ---------------------------------------------------------------------------------------------
// Pass 1.5 — Auto Cel-Shading & Anime Rim-Light

#[inline]
fn smoothstep_unit(t: f32) -> f32 {
    let t = if t.is_finite() { t.clamp(0.0, 1.0) } else { 0.0 };
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn sample_bilinear_clamped_f32(map: &[f32], w: usize, h: usize, sx: f32, sy: f32) -> f32 {
    if !sx.is_finite() || !sy.is_finite() || w == 0 || h == 0 {
        return 0.0;
    }
    let max_x = (w - 1) as f32;
    let max_y = (h - 1) as f32;
    let cx = sx.clamp(0.0, max_x);
    let cy = sy.clamp(0.0, max_y);
    let ix = cx.floor() as usize;
    let iy = cy.floor() as usize;
    let fx = cx - ix as f32;
    let fy = cy - iy as f32;
    let ix1 = (ix + 1).min(w - 1);
    let iy1 = (iy + 1).min(h - 1);
    let v00 = map.get(iy * w + ix).copied().unwrap_or(0.0);
    let v10 = map.get(iy * w + ix1).copied().unwrap_or(0.0);
    let v01 = map.get(iy1 * w + ix).copied().unwrap_or(0.0);
    let v11 = map.get(iy1 * w + ix1).copied().unwrap_or(0.0);
    let top = v00 + (v10 - v00) * fx;
    let bot = v01 + (v11 - v01) * fx;
    top + (bot - top) * fy
}

#[derive(Clone, Copy)]
struct CelShadingEval {
    l_dir: (f32, f32),
    s_dir: (f32, f32),
    shadow_width_px: f32,
    shadow_softness: f32,
    shadow_color_rgb: [f32; 3],
    shadow_opacity_env: f32,
    shadow_multiply: bool,
    rim_enabled: bool,
    rim_width_px: f32,
    rim_softness: f32,
    rim_intensity_env: f32,
    rim_color_rgb: [f32; 3],
    rim_additive: bool,
    preserve_lineart: f32,
}

impl CelShadingEval {
    fn from_cfg(c: &AnimFxCelShading, env: f32) -> Self {
        let angle = finite_clamp(c.light_angle_deg, 225.0, -36_000.0, 36_000.0).to_radians();
        let l_dir = (angle.cos(), angle.sin());
        Self {
            l_dir,
            s_dir: (-l_dir.0, -l_dir.1),
            shadow_width_px: finite_clamp(c.shadow_width_px, 16.0, 0.0, MAX_CEL_SHADOW_WIDTH_PX),
            shadow_softness: finite_clamp(c.shadow_softness, 0.08, 0.0, 1.0),
            shadow_color_rgb: sanitize_rgb(c.shadow_color_rgb, [0.32, 0.28, 0.52]),
            shadow_opacity_env: finite_clamp(c.shadow_opacity, 0.45, 0.0, 1.0) * env,
            shadow_multiply: c.shadow_multiply,
            rim_enabled: c.rim_enabled,
            rim_width_px: finite_clamp(c.rim_width_px, 5.0, 0.0, MAX_CEL_RIM_WIDTH_PX),
            rim_softness: finite_clamp(c.rim_softness, 0.10, 0.0, 1.0),
            rim_intensity_env: finite_clamp(c.rim_intensity, 0.75, 0.0, MAX_CEL_RIM_INTENSITY) * env,
            rim_color_rgb: sanitize_rgb(c.rim_color_rgb, [1.0, 0.96, 0.82]),
            rim_additive: c.rim_additive,
            preserve_lineart: finite_clamp(c.preserve_lineart, 0.85, 0.0, 1.0),
        }
    }
}

fn eval_cel_shading_pixel(
    sh_map: Option<&[f32]>,
    rim_map: Option<&[f32]>,
    grid: GridSpace,
    c: CelShadingEval,
    gx: usize,
    gy: usize,
    base: [f32; 4],
) -> [f32; 4] {
    let a = clamp_px(base[3]);
    if a <= 1e-6 {
        return base;
    }
    let base_rgb = [clamp_px(base[0]), clamp_px(base[1]), clamp_px(base[2])];
    let mut rgb = base_rgb;
    let luma = 0.2126 * base_rgb[0] + 0.7152 * base_rgb[1] + 0.0722 * base_rgb[2];
    let ink_keep = smoothstep_unit((luma - 0.06) / 0.16);
    let ink_mod = 1.0 - c.preserve_lineart * (1.0 - ink_keep);

    if let Some(sh) = sh_map {
        let sx = gx as f32 + c.s_dir.0 * c.shadow_width_px * grid.scale_x;
        let sy = gy as f32 + c.s_dir.1 * c.shadow_width_px * grid.scale_y;
        let sh_alpha = sample_bilinear_clamped_f32(sh, grid.w, grid.h, sx, sy);
        let sh_occ = (1.0 - sh_alpha).clamp(0.0, 1.0);
        let sh_edge = (0.04 + c.shadow_softness * 0.44).clamp(0.04, 0.48);
        let sh_mask = smoothstep_unit((sh_occ - (0.5 - sh_edge)) / (2.0 * sh_edge)) * c.shadow_opacity_env * ink_mod;
        for i in 0..3 {
            let target = if c.shadow_multiply { base_rgb[i] * c.shadow_color_rgb[i] } else { c.shadow_color_rgb[i] };
            rgb[i] += (target - rgb[i]) * sh_mask;
        }
    }

    if let Some(rim) = rim_map {
        let rx = gx as f32 + c.l_dir.0 * c.rim_width_px * grid.scale_x;
        let ry = gy as f32 + c.l_dir.1 * c.rim_width_px * grid.scale_y;
        let rim_alpha = sample_bilinear_clamped_f32(rim, grid.w, grid.h, rx, ry);
        let rim_occ = (1.0 - rim_alpha).clamp(0.0, 1.0);
        let rim_edge = (0.04 + c.rim_softness * 0.44).clamp(0.04, 0.48);
        let rim_mask = smoothstep_unit((rim_occ - (0.5 - rim_edge)) / (2.0 * rim_edge)) * c.rim_intensity_env * ink_mod;
        if c.rim_additive {
            for (dst, &rc) in rgb.iter_mut().zip(&c.rim_color_rgb) {
                *dst = (*dst + rc * rim_mask).clamp(0.0, 1.0);
            }
        } else {
            let t = rim_mask.clamp(0.0, 1.0);
            for (dst, &rc) in rgb.iter_mut().zip(&c.rim_color_rgb) {
                *dst += (rc - *dst) * t;
            }
        }
    }

    [rgb[0].clamp(0.0, 1.0), rgb[1].clamp(0.0, 1.0), rgb[2].clamp(0.0, 1.0), a]
}

fn apply_cel_shading_pass(fx: &LayerAnimFx, src: &Buffer, grid: GridSpace, env: f32) -> Buffer {
    let c = CelShadingEval::from_cfg(&fx.cel_shading, env);
    let do_shadow = c.shadow_opacity_env > 1e-6 && c.shadow_width_px > 1e-4;
    let do_rim = c.rim_enabled && c.rim_intensity_env > 1e-6 && c.rim_width_px > 1e-4;
    if !do_shadow && !do_rim {
        return src.clone();
    }
    let alpha: Vec<f32> = src.px.iter().map(|p| clamp_px(p[3])).collect();
    let avg_scale = 0.5 * (grid.scale_x + grid.scale_y);
    let sh_map = do_shadow.then(|| blur_mask_weights(&alpha, grid.w, grid.h, (0.8 + c.shadow_softness * c.shadow_width_px * 0.35) * avg_scale));
    let rim_map = do_rim.then(|| blur_mask_weights(&alpha, grid.w, grid.h, (0.8 + c.rim_softness * c.rim_width_px * 0.35) * avg_scale));
    let sh_slice = sh_map.as_deref();
    let rim_slice = rim_map.as_deref();
    let mut dst = Buffer::transparent(src.rect);

    let eval_row = |gy: usize, out_row: &mut [[f32; 4]]| {
        let row_off = gy * grid.w;
        let Some(src_row) = src.px.get(row_off..row_off + grid.w) else {
            return;
        };
        for (gx, (out_px, &base)) in out_row.iter_mut().zip(src_row).enumerate() {
            *out_px = eval_cel_shading_pixel(sh_slice, rim_slice, grid, c, gx, gy, base);
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        dst.px.par_chunks_mut(grid.w).enumerate().for_each(|(gy, row)| eval_row(gy, row));
    }
    #[cfg(target_arch = "wasm32")]
    {
        for (gy, row) in dst.px.chunks_mut(grid.w).enumerate() {
            eval_row(gy, row);
        }
    }
    dst
}

// ---------------------------------------------------------------------------------------------
// Pass 2 — Water Reflection

#[derive(Clone, Copy)]
struct WaterEval {
    horizon_px: f32,
    below_span: f32,
    cw: f32,
    amp_env: f32,
    freq: f32,
    persp: f32,
    shimmer_env: f32,
    tint_rgb: [f32; 3],
    tint_opacity: f32,
    refl_opacity_env: f32,
    fade_depth: f32,
    theta: f32,
}

impl WaterEval {
    fn from_cfg(w: &AnimFxWater, timing: &AnimFxTiming, canvas: Rect, env: f32, frame: usize, fps: f32, duration: usize) -> Self {
        let horizon_y = finite_clamp(w.horizon_y, 0.62, 0.0, 1.0);
        let horizon_px = canvas.y0 as f32 + horizon_y * canvas.height().max(1) as f32;
        Self {
            horizon_px,
            below_span: (canvas.y1 as f32 - horizon_px).max(1.0),
            cw: canvas.width().max(1) as f32,
            amp_env: finite_clamp(w.wave_amplitude_px, 12.0, 0.0, MAX_WATER_AMP_PX) * env,
            freq: finite_clamp(w.wave_frequency, 16.0, 1.0, 80.0),
            persp: finite_clamp(w.perspective_scale, 1.5, 0.0, 4.0),
            shimmer_env: finite_clamp(w.shimmer_strength, 0.25, 0.0, 1.0) * env,
            tint_rgb: sanitize_rgb(w.tint_rgb, [0.18, 0.36, 0.48]),
            tint_opacity: finite_clamp(w.tint_opacity, 0.28, 0.0, 1.0),
            refl_opacity_env: finite_clamp(w.reflection_opacity, 0.85, 0.0, 1.0) * env,
            fade_depth: finite_clamp(w.fade_depth, 0.25, 0.0, 1.0),
            theta: effect_theta(timing, w.speed_hz, frame, fps, duration),
        }
    }
}

#[inline]
fn composite_over_straight(base: [f32; 4], over: [f32; 4]) -> [f32; 4] {
    let sa = clamp_px(over[3]);
    if sa <= 1e-6 {
        return base;
    }
    let da = clamp_px(base[3]);
    let inv_sa = 1.0 - sa;
    let out_a = (sa + da * inv_sa).clamp(0.0, 1.0);
    if out_a <= 1e-6 {
        return [0.0; 4];
    }
    let inv_out = 1.0 / out_a;
    [
        ((clamp_px(over[0]) * sa + clamp_px(base[0]) * da * inv_sa) * inv_out).clamp(0.0, 1.0),
        ((clamp_px(over[1]) * sa + clamp_px(base[1]) * da * inv_sa) * inv_out).clamp(0.0, 1.0),
        ((clamp_px(over[2]) * sa + clamp_px(base[2]) * da * inv_sa) * inv_out).clamp(0.0, 1.0),
        out_a,
    ]
}

#[derive(Clone, Copy)]
struct WaterRowPrecomp {
    depth: f32,
    wave_p1: f32,
    sin_p1: f32,
    cos_p1_shift: f32,
    wave_p2: f32,
    depth_amp: f32,
    fade: f32,
    persp_scale_x: f32,
}

impl WaterRowPrecomp {
    #[inline]
    fn new(w: WaterEval, doc_y: f32) -> Self {
        let depth = ((doc_y - w.horizon_px) / w.below_span).clamp(0.0, 1.0);
        let persp_k = 1.0 + w.persp * depth;
        let wave_p1 = TAU * (depth * w.freq * (1.0 + 0.5 * w.persp * (1.0 - depth))) - w.theta;
        let wave_p2 = TAU * (depth * w.freq * 1.9 + 0.13) - 2.0 * w.theta;
        let depth_amp = w.amp_env * (0.2 + 0.8 * depth);
        let fade = (1.0 - depth * w.fade_depth).clamp(0.0, 1.0);
        let persp_scale_x = depth_amp * (0.6 + 0.4 * persp_k.min(3.0));
        Self {
            depth,
            wave_p1,
            sin_p1: wave_p1.sin(),
            cos_p1_shift: (wave_p1 + 1.1).cos(),
            wave_p2,
            depth_amp,
            fade,
            persp_scale_x,
        }
    }
}

fn eval_water_pixel(pgrid: PremulGrid<'_>, grid: GridSpace, w: WaterEval, row: WaterRowPrecomp, doc_x: f32, doc_y: f32, base: [f32; 4]) -> [f32; 4] {
    let nx = (doc_x - grid.canvas.x0 as f32) / w.cw;
    let rip_x = (row.sin_p1 * 0.72 + (row.wave_p2 + TAU * nx * 3.0).sin() * 0.28) * row.persp_scale_x;
    let rip_y = (row.cos_p1_shift * 0.65 + (row.wave_p2 - TAU * nx * 2.0).cos() * 0.35) * row.depth_amp * 0.35;

    let mirror_x = doc_x + rip_x;
    let mirror_y = (2.0 * w.horizon_px - doc_y + rip_y).min(w.horizon_px - 0.5);
    let refl = unpremultiply(sample_bilinear_premul_grid(pgrid, grid.to_grid_x(mirror_x), grid.to_grid_y(mirror_y)));
    if refl[3] <= 1e-6 {
        return base;
    }
    let ra = (refl[3] * w.refl_opacity_env * row.fade).clamp(0.0, 1.0);
    if ra <= 1e-6 {
        return base;
    }
    let inv_tint = 1.0 - w.tint_opacity;
    let shim_wave = ((row.wave_p1 + TAU * nx * 5.0).sin() * (row.wave_p2 - TAU * nx * 3.0).cos()).max(0.0);
    let spec = shim_wave * shim_wave * w.shimmer_env * (1.0 - 0.5 * row.depth);
    let over = [
        (refl[0] * inv_tint + w.tint_rgb[0] * w.tint_opacity + spec).clamp(0.0, 1.0),
        (refl[1] * inv_tint + w.tint_rgb[1] * w.tint_opacity + spec).clamp(0.0, 1.0),
        (refl[2] * inv_tint + w.tint_rgb[2] * w.tint_opacity + spec).clamp(0.0, 1.0),
        ra,
    ];
    composite_over_straight(base, over)
}

fn apply_water_pass(fx: &LayerAnimFx, src: &Buffer, grid: GridSpace, env: f32, frame: usize, fps: f32, duration: usize) -> Buffer {
    let w = WaterEval::from_cfg(&fx.water, &fx.timing, grid.canvas, env, frame, fps, duration);
    if w.refl_opacity_env <= 1e-6 {
        return src.clone();
    }
    let src_rows = ((grid.to_grid_y(w.horizon_px).ceil() as isize) + 2).clamp(0, grid.h as isize) as usize;
    if src_rows == 0 {
        return src.clone();
    }
    let premul_len = src_rows.saturating_mul(grid.w).min(src.px.len());
    let premul_px = precompute_premul(&src.px[..premul_len]);
    let pgrid = PremulGrid { rect: Rect::from_xywh(0, 0, grid.w as u32, src_rows as u32), stride: grid.w, px: &premul_px };
    let mut dst = Buffer::transparent(src.rect);

    let eval_row = |gy: usize, out_row: &mut [[f32; 4]]| {
        let row_off = gy * grid.w;
        let Some(src_row) = src.px.get(row_off..row_off + grid.w) else {
            return;
        };
        let doc_y = grid.doc_y(gy);
        if doc_y < w.horizon_px {
            out_row.copy_from_slice(src_row);
            return;
        }
        let row = WaterRowPrecomp::new(w, doc_y);
        for (gx, (out_px, &base)) in out_row.iter_mut().zip(src_row).enumerate() {
            *out_px = eval_water_pixel(pgrid, grid, w, row, grid.doc_x(gx), doc_y, base);
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        dst.px.par_chunks_mut(grid.w).enumerate().for_each(|(gy, row)| eval_row(gy, row));
    }
    #[cfg(target_arch = "wasm32")]
    {
        for (gy, row) in dst.px.chunks_mut(grid.w).enumerate() {
            eval_row(gy, row);
        }
    }
    dst
}

// ---------------------------------------------------------------------------------------------
// Pass 3 — Volumetric Light Rays

#[derive(Clone, Copy)]
struct LightRaysEval {
    sx: f32,
    sy: f32,
    max_len: f32,
    intensity_env: f32,
    threshold: f32,
    samples: usize,
    decay: f32,
    shimmer_amount: f32,
    color_rgb: [f32; 3],
    blend_additive: bool,
    theta: f32,
}

impl LightRaysEval {
    fn from_cfg(r: &AnimFxLightRays, timing: &AnimFxTiming, canvas: Rect, env: f32, frame: usize, fps: f32, duration: usize) -> Self {
        let cw = canvas.width().max(1) as f32;
        let ch = canvas.height().max(1) as f32;
        let samples = r.samples.clamp(MIN_LIGHT_RAYS_SAMPLES, MAX_LIGHT_RAYS_SAMPLES) as usize;
        let samples = if is_interactive_draft() { samples.min(16) } else { samples };
        Self {
            sx: canvas.x0 as f32 + finite_clamp(r.source_x, 0.5, -1.0, 2.0) * cw,
            sy: canvas.y0 as f32 + finite_clamp(r.source_y, 0.0, -1.0, 2.0) * ch,
            max_len: finite_clamp(r.length, 0.65, 0.05, 2.0) * cw.hypot(ch),
            intensity_env: finite_clamp(r.intensity, 0.65, 0.0, 3.0) * env,
            threshold: finite_clamp(r.threshold, 0.35, 0.0, 1.0),
            samples,
            decay: (-2.4 / samples as f32).exp(),
            shimmer_amount: finite_clamp(r.shimmer_amount, 0.25, 0.0, 1.0),
            color_rgb: sanitize_rgb(r.color_rgb, [1.0, 0.94, 0.78]),
            blend_additive: r.blend_additive,
            theta: effect_theta(timing, r.shimmer_speed, frame, fps, duration),
        }
    }
}

#[inline]
fn pixel_emission(p: [f32; 4], threshold: f32, inv_span: f32) -> f32 {
    if threshold >= 1.0 {
        return 0.0;
    }
    let a = clamp_px(p[3]);
    let luma = (0.2126 * clamp_px(p[0]) + 0.7152 * clamp_px(p[1]) + 0.0722 * clamp_px(p[2])) * a;
    ((luma - threshold) * inv_span).clamp(0.0, 1.0)
}

fn build_emission_map(px: &[[f32; 4]], threshold: f32, occ_alpha: Option<&[f32]>, occ_strength: f32, occ_invert: bool) -> Vec<f32> {
    let inv_span = if threshold < 1.0 { 1.0 / (1.0 - threshold) } else { 0.0 };
    px.iter()
        .enumerate()
        .map(|(i, &p)| {
            let mut e = pixel_emission(p, threshold, inv_span);
            if let Some(occ) = occ_alpha {
                let oa = occ.get(i).copied().unwrap_or(0.0).clamp(0.0, 1.0);
                let block = if occ_invert { 1.0 - oa } else { oa };
                e *= (1.0 - block * occ_strength).clamp(0.0, 1.0);
            }
            e
        })
        .collect()
}

fn build_half_emission_map(
    px: &[[f32; 4]],
    w: usize,
    h: usize,
    threshold: f32,
    occ_alpha: Option<&[f32]>,
    occ_strength: f32,
    occ_invert: bool,
) -> (Vec<f32>, usize, usize) {
    let hw = w.div_ceil(2).max(1);
    let hh = h.div_ceil(2).max(1);
    let inv_span = if threshold < 1.0 { 1.0 / (1.0 - threshold) } else { 0.0 };
    let mut emit = vec![0.0f32; hw * hh];
    let eval_row = |hy: usize, out_row: &mut [f32]| {
        let sy0 = hy * 2;
        let sy1 = (sy0 + 2).min(h);
        for (hx, dst) in out_row.iter_mut().enumerate() {
            let sx0 = hx * 2;
            let sx1 = (sx0 + 2).min(w);
            let mut sum = 0.0f32;
            let mut count = 0u32;
            for sy in sy0..sy1 {
                let row_off = sy * w;
                for sx in sx0..sx1 {
                    let idx = row_off + sx;
                    if let Some(&p) = px.get(idx) {
                        let mut e = pixel_emission(p, threshold, inv_span);
                        if let Some(occ) = occ_alpha {
                            let oa = occ.get(idx).copied().unwrap_or(0.0).clamp(0.0, 1.0);
                            let block = if occ_invert { 1.0 - oa } else { oa };
                            e *= (1.0 - block * occ_strength).clamp(0.0, 1.0);
                        }
                        sum += e;
                    }
                    count += 1;
                }
            }
            *dst = if count > 0 { sum / count as f32 } else { 0.0 };
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        emit.par_chunks_mut(hw).enumerate().for_each(|(hy, row)| eval_row(hy, row));
    }
    #[cfg(target_arch = "wasm32")]
    {
        for (hy, row) in emit.chunks_mut(hw).enumerate() {
            eval_row(hy, row);
        }
    }
    (emit, hw, hh)
}

#[inline]
fn sample_bilinear_f32(map: &[f32], w: usize, h: usize, sx: f32, sy: f32) -> f32 {
    if !sx.is_finite() || !sy.is_finite() || w == 0 || h == 0 {
        return 0.0;
    }
    let ix = sx.floor() as i32;
    let iy = sy.floor() as i32;
    let fx = sx - ix as f32;
    let fy = sy - iy as f32;
    let read = |x: i32, y: i32| -> f32 {
        if x < 0 || y < 0 || x as usize >= w || y as usize >= h {
            return 0.0;
        }
        map.get(y as usize * w + x as usize).copied().unwrap_or(0.0)
    };
    let v00 = read(ix, iy);
    let v10 = read(ix + 1, iy);
    let v01 = read(ix, iy + 1);
    let v11 = read(ix + 1, iy + 1);
    let top = v00 + (v10 - v00) * fx;
    let bot = v01 + (v11 - v01) * fx;
    top + (bot - top) * fy
}

#[inline]
fn march_light_ray_raw(emit: &[f32], (w, h): (usize, usize), (start_x, start_y): (f32, f32), (step_x, step_y): (f32, f32), r: LightRaysEval) -> f32 {
    let mut acc = 0.0f32;
    let mut w_sum = 0.0f32;
    let mut weight = 1.0f32;
    for i in 0..r.samples {
        let t = i as f32 + 0.5;
        let e = sample_bilinear_f32(emit, w, h, start_x + step_x * t, start_y + step_y * t);
        acc += e * weight;
        w_sum += weight;
        weight *= r.decay;
    }
    if w_sum > 1e-6 { acc / w_sum } else { 0.0 }
}

#[inline]
fn blend_light_ray_pixel(doc_x: f32, doc_y: f32, r: LightRaysEval, ray_raw: f32, base: [f32; 4]) -> [f32; 4] {
    if ray_raw <= 1e-6 {
        return base;
    }
    let angle = (doc_y - r.sy).atan2(doc_x - r.sx);
    let shim = 0.5 + 0.5 * ((angle * 7.0 + r.theta).sin() * 0.65 + (angle * 13.0 - 2.0 * r.theta).cos() * 0.35);
    let shim_mod = 1.0 - r.shimmer_amount * (1.0 - shim);
    let strength = (ray_raw * r.intensity_env * shim_mod).clamp(0.0, 4.0);
    let ra = strength.clamp(0.0, 1.0);
    if ra <= 1e-6 {
        return base;
    }
    if r.blend_additive {
        let ba = clamp_px(base[3]);
        let out_a = (ba + ra * (1.0 - ba)).clamp(0.0, 1.0);
        if out_a <= 1e-6 {
            return [0.0; 4];
        }
        let inv_a = 1.0 / out_a;
        [
            ((clamp_px(base[0]) * ba + strength * r.color_rgb[0]) * inv_a).clamp(0.0, 1.0),
            ((clamp_px(base[1]) * ba + strength * r.color_rgb[1]) * inv_a).clamp(0.0, 1.0),
            ((clamp_px(base[2]) * ba + strength * r.color_rgb[2]) * inv_a).clamp(0.0, 1.0),
            out_a,
        ]
    } else {
        composite_over_straight(base, [r.color_rgb[0], r.color_rgb[1], r.color_rgb[2], ra])
    }
}

fn eval_light_ray_pixel(emit: &[f32], grid: GridSpace, r: LightRaysEval, gx: usize, gy: usize, base: [f32; 4]) -> [f32; 4] {
    let doc_x = grid.doc_x(gx);
    let doc_y = grid.doc_y(gy);
    let vx = r.sx - doc_x;
    let vy = r.sy - doc_y;
    let dist = vx.hypot(vy);
    let (step_gx, step_gy) = if dist > 1e-4 {
        let march_dist = dist.min(r.max_len);
        let frac = march_dist / (dist * r.samples as f32);
        (vx * frac * grid.scale_x, vy * frac * grid.scale_y)
    } else {
        (0.0, 0.0)
    };
    let ray_raw = march_light_ray_raw(emit, (grid.w, grid.h), (gx as f32, gy as f32), (step_gx, step_gy), r);
    blend_light_ray_pixel(doc_x, doc_y, r, ray_raw, base)
}

fn apply_light_rays_half_res(src: &Buffer, grid: GridSpace, r: LightRaysEval, occ_alpha: Option<&[f32]>, occ_strength: f32, occ_invert: bool) -> Buffer {
    let (emit_half, hw, hh) = build_half_emission_map(&src.px, grid.w, grid.h, r.threshold, occ_alpha, occ_strength, occ_invert);
    if !emit_half.iter().any(|&v| v > 1e-6) {
        return src.clone();
    }
    let mut ray_half = vec![0.0f32; hw * hh];
    let march_row = |hy: usize, out_row: &mut [f32]| {
        let doc_y = grid.work_rect.y0 as f32 + (hy as f32 * 2.0 + 1.0) * grid.inv_scale_y - 0.5;
        let hyf = hy as f32;
        for (hx, dst_ray) in out_row.iter_mut().enumerate() {
            let doc_x = grid.work_rect.x0 as f32 + (hx as f32 * 2.0 + 1.0) * grid.inv_scale_x - 0.5;
            let vx = r.sx - doc_x;
            let vy = r.sy - doc_y;
            let dist = vx.hypot(vy);
            let (step_hx, step_hy) = if dist > 1e-4 {
                let march_dist = dist.min(r.max_len);
                let frac = march_dist / (dist * r.samples as f32);
                (vx * frac * grid.scale_x * 0.5, vy * frac * grid.scale_y * 0.5)
            } else {
                (0.0, 0.0)
            };
            *dst_ray = march_light_ray_raw(&emit_half, (hw, hh), (hx as f32, hyf), (step_hx, step_hy), r);
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        ray_half.par_chunks_mut(hw).enumerate().for_each(|(hy, row)| march_row(hy, row));
    }
    #[cfg(target_arch = "wasm32")]
    {
        for (hy, row) in ray_half.chunks_mut(hw).enumerate() {
            march_row(hy, row);
        }
    }

    let mut dst = Buffer::transparent(src.rect);
    let blend_row = |gy: usize, out_row: &mut [[f32; 4]]| {
        let row_off = gy * grid.w;
        let Some(src_row) = src.px.get(row_off..row_off + grid.w) else {
            return;
        };
        let doc_y = grid.doc_y(gy);
        let sy = (gy as f32 + 0.5) * 0.5 - 0.5;
        for (gx, (out_px, &base)) in out_row.iter_mut().zip(src_row).enumerate() {
            let sx = (gx as f32 + 0.5) * 0.5 - 0.5;
            let ray_raw = sample_bilinear_clamped_f32(&ray_half, hw, hh, sx, sy);
            *out_px = blend_light_ray_pixel(grid.doc_x(gx), doc_y, r, ray_raw, base);
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        dst.px.par_chunks_mut(grid.w).enumerate().for_each(|(gy, row)| blend_row(gy, row));
    }
    #[cfg(target_arch = "wasm32")]
    {
        for (gy, row) in dst.px.chunks_mut(grid.w).enumerate() {
            blend_row(gy, row);
        }
    }
    dst
}

#[allow(clippy::too_many_arguments)]
fn apply_light_rays_pass(
    self_id: LayerId,
    fx: &LayerAnimFx,
    src: &Buffer,
    grid: GridSpace,
    downscaled: bool,
    env: f32,
    q_frame: usize,
    cx: &Ctx,
) -> Buffer {
    let r = LightRaysEval::from_cfg(&fx.light_rays, &fx.timing, grid.canvas, env, q_frame, cx.anim_fps, cx.anim_duration);
    if r.intensity_env <= 1e-6 || r.threshold >= 1.0 {
        return src.clone();
    }
    let occ_strength = finite_clamp(fx.light_rays.occluder_strength, 1.0, 0.0, 1.0);
    let occ_invert = fx.light_rays.occluder_invert;
    let occ_alpha = if occ_strength > 1e-6
        && let Some(ref_id) = fx.light_rays.occluder_layer
        && let Some(doc) = cx.doc
    {
        render_ref_layer_alpha(doc, self_id, ref_id, grid, downscaled, cx)
    } else {
        None
    };
    if grid.w >= 256 && grid.h >= 256 {
        return apply_light_rays_half_res(src, grid, r, occ_alpha.as_deref(), occ_strength, occ_invert);
    }
    let emit = build_emission_map(&src.px, r.threshold, occ_alpha.as_deref(), occ_strength, occ_invert);
    if !emit.iter().any(|&v| v > 1e-6) {
        return src.clone();
    }
    let mut dst = Buffer::transparent(src.rect);

    let eval_row = |gy: usize, out_row: &mut [[f32; 4]]| {
        let row_off = gy * grid.w;
        let Some(src_row) = src.px.get(row_off..row_off + grid.w) else {
            return;
        };
        for (gx, (out_px, &base)) in out_row.iter_mut().zip(src_row).enumerate() {
            *out_px = eval_light_ray_pixel(&emit, grid, r, gx, gy, base);
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        dst.px.par_chunks_mut(grid.w).enumerate().for_each(|(gy, row)| eval_row(gy, row));
    }
    #[cfg(target_arch = "wasm32")]
    {
        for (gy, row) in dst.px.chunks_mut(grid.w).enumerate() {
            eval_row(gy, row);
        }
    }
    dst
}

// ---------------------------------------------------------------------------------------------
// Entrypoints & per-Ctx caching

struct AnimFxTimeHashCtx {
    env: f32,
    q_frame: usize,
    tl_step: u32,
    wind: Option<CameraWindSample>,
}

fn hash_anim_fx_pass_time_state(
    layer: &Layer,
    fx: &LayerAnimFx,
    work_rect: Rect,
    tctx: AnimFxTimeHashCtx,
    cx: &Ctx,
    h: &mut DefaultHasher,
) {
    let AnimFxTimeHashCtx { env, q_frame, tl_step, wind } = tctx;
    if fx.drift.enabled {
        let safe_fps = if cx.anim_fps.is_finite() && cx.anim_fps > 0.0 { cx.anim_fps } else { 24.0 };
        let tile_w = work_rect.width().max(1) as f32;
        let tile_h = work_rect.height().max(1) as f32;
        let ox = eval_drift_axis_offset(fx.drift.speed_x_px_s, fx.drift.wrap_x, tile_w, &fx.timing, q_frame, safe_fps, cx.anim_duration) * env;
        let oy = eval_drift_axis_offset(fx.drift.speed_y_px_s, fx.drift.wrap_y, tile_h, &fx.timing, q_frame, safe_fps, cx.anim_duration) * env;
        (canon_f32_bits(ox), canon_f32_bits(oy)).hash(h);
    }
    if fx.wave.enabled {
        let wave = WaveEval::from_cfg(&fx.wave, &fx.timing, wind, env, q_frame, cx.anim_fps, cx.anim_duration);
        let anchor_rect = compute_wave_anchor_rect(layer, cx.canvas);
        canon_f32_bits(wave.theta).hash(h);
        if fx.wave.sync_camera_wind {
            wind.map(|w| canon_f32_bits(w.total_wind_x)).hash(h);
        }
        [anchor_rect.x0, anchor_rect.y0, anchor_rect.x1, anchor_rect.y1].hash(h);
    }
    if fx.turbulence.enabled {
        let turb = TurbEval::from_cfg(&fx.turbulence, &fx.timing, env, q_frame, cx.anim_fps, cx.anim_duration);
        (canon_f32_bits(turb.loop_x), canon_f32_bits(turb.loop_y)).hash(h);
    }
    if fx.line_boil.enabled {
        fx.line_boil.eval_step_seed(cx.anim_frame, tl_step).hash(h);
    }
    if fx.water.enabled {
        let water = WaterEval::from_cfg(&fx.water, &fx.timing, cx.canvas, env, q_frame, cx.anim_fps, cx.anim_duration);
        canon_f32_bits(water.theta).hash(h);
    }
    if fx.light_rays.enabled {
        let rays = LightRaysEval::from_cfg(&fx.light_rays, &fx.timing, cx.canvas, env, q_frame, cx.anim_fps, cx.anim_duration);
        canon_f32_bits(rays.theta).hash(h);
    }
}

fn hash_ref_layer_for_cache(
    doc: &Document,
    self_id: LayerId,
    ref_id: LayerId,
    frame: usize,
    h: &mut DefaultHasher,
    pins: &mut Vec<Weak<Tile>>,
    readable: &mut bool,
) {
    if ref_id == self_id {
        return;
    }
    let Some(ref_layer) = doc.layer(ref_id) else {
        return;
    };
    ref_id.0.hash(h);
    crate::fx_cache::layer_identity(ref_layer, h, &mut |t| {
        *readable &= t.scratch_health().is_ok();
        pins.push(Arc::downgrade(t));
    });
    let aff = crate::motion::layer_world_affine(doc, ref_id, frame);
    let self_aff = crate::motion::layer_world_affine(doc, self_id, frame);
    for c in aff.m.into_iter().chain(self_aff.m) {
        (if c.is_nan() || c == 0.0 { 0.0f64.to_bits() } else { c.to_bits() }).hash(h);
    }
}

#[allow(clippy::too_many_arguments)]
fn build_anim_fx_cache_key(
    layer: &Layer,
    fx: &LayerAnimFx,
    work_rect: Rect,
    downscaled: bool,
    env: f32,
    q_frame: usize,
    tl_step: u32,
    wind: Option<CameraWindSample>,
    cx: &Ctx,
) -> (AnimFxCacheKey, Vec<Weak<Tile>>, bool) {
    let mut h = DefaultHasher::new();
    let mut pins = Vec::new();
    let mut readable = true;
    crate::fx_cache::layer_identity(layer, &mut h, &mut |t| {
        readable &= t.scratch_health().is_ok();
        pins.push(Arc::downgrade(t));
    });
    [cx.canvas.x0, cx.canvas.y0, cx.canvas.x1, cx.canvas.y1].hash(&mut h);
    cx.mode.hash(&mut h);
    cx.depth.hash(&mut h);
    cx.doc.and_then(|d| d.icc_profile.as_ref()).map(|b| (Arc::as_ptr(b) as usize, b.len())).hash(&mut h);
    [work_rect.x0, work_rect.y0, work_rect.x1, work_rect.y1].hash(&mut h);
    downscaled.hash(&mut h);
    fx.hash_scalars_into(&mut h);
    canon_f32_bits(env).hash(&mut h);
    hash_anim_fx_pass_time_state(layer, fx, work_rect, AnimFxTimeHashCtx { env, q_frame, tl_step, wind }, cx, &mut h);
    if let Some(doc) = cx.doc {
        if (fx.wave.enabled || fx.turbulence.enabled || fx.line_boil.enabled)
            && let Some(mask) = fx.motion_mask.as_ref().filter(|m| m.enabled)
            && let Some(ref_id) = mask.matte_layer
        {
            hash_ref_layer_for_cache(doc, layer.id, ref_id, cx.anim_frame, &mut h, &mut pins, &mut readable);
        }
        if fx.light_rays.enabled
            && fx.light_rays.occluder_strength > 1e-6
            && let Some(ref_id) = fx.light_rays.occluder_layer
        {
            hash_ref_layer_for_cache(doc, layer.id, ref_id, cx.anim_frame, &mut h, &mut pins, &mut readable);
        }
    }
    if layer.has_active_anim_puppet()
        && let Some(p) = layer.anim_puppet.as_deref()
    {
        p.hash_at(cx.anim_frame, &mut h);
    }
    if matches!(layer.content, LayerContent::Group(_)) {
        (cx.anim_frame, cx.anim_fps.to_bits(), cx.anim_duration).hash(&mut h);
    }
    (AnimFxCacheKey(h.finish()), pins, readable)
}

/// Evaluates all enabled Anim FX passes for `layer` once over its working region (capped at 4 MP).
/// Returns `None` when Anim FX is inactive, the timing envelope is 0, or the working bounds are empty.
pub(crate) fn evaluate_layer_anim_fx(layer: &Layer, cx: &Ctx) -> Option<Arc<PreparedAnimFx>> {
    let fx = effective_anim_fx(layer, cx.anim_frame)?;
    if !fx.is_active() {
        return None;
    }
    let tl_step = cx.doc.and_then(|d| d.timeline.as_ref()).map_or(1, |t| t.step.max(1));
    let (_, env) = fx.timing.eval_time_and_envelope_stepped(cx.anim_frame, cx.anim_fps, cx.anim_duration, tl_step);
    if env <= 1e-6 {
        return None;
    }
    let q_frame = fx.timing.effective_step_frame(cx.anim_frame, tl_step);
    let wind = if fx.wave.enabled && fx.wave.sync_camera_wind {
        cx.doc.and_then(|d| eval_camera_wind_at(d, crate::motion::layer_effective_z(layer, cx.anim_frame), q_frame, cx.anim_fps))
    } else {
        None
    };
    let work_rect = anim_fx_bounds_for_doc_at(cx.doc, layer, cx.canvas, cx.anim_frame, cx.anim_fps);
    if work_rect.is_empty() {
        return None;
    }
    let (gw, gh, downscaled) = work_grid_dims(work_rect);
    let draft = is_interactive_draft();
    let cache_meta = if draft {
        None
    } else {
        let (key, pins, readable) = build_anim_fx_cache_key(layer, &fx, work_rect, downscaled, env, q_frame, tl_step, wind, cx);
        if let Some(cached) = anim_fx_cache().lock().unwrap_or_else(PoisonError::into_inner).get(key) {
            return Some(cached);
        }
        Some((key, pins, readable, photocraft_raster::spill::read_error_generation()))
    };

    let grid = GridSpace::new(work_rect, cx.canvas, gw, gh);
    let mut buf = render_base_into_grid(layer, grid, downscaled, cx)?;

    if fx.drift.enabled {
        buf = apply_drift_pass(&fx, &buf, grid, env, q_frame, cx.anim_fps, cx.anim_duration);
    }
    if fx.wave.enabled || fx.turbulence.enabled || fx.line_boil.enabled {
        let mask_eval = build_motion_mask_weights_ctx(fx.motion_mask.as_ref(), layer.id, grid, downscaled, cx);
        if !matches!(mask_eval, MotionMaskEval::PinnedAll) {
            buf = apply_motion_pass(layer, &fx, &buf, grid, &mask_eval, wind, env, cx.anim_frame, q_frame, cx.anim_fps, cx.anim_duration, tl_step);
        }
    }
    if fx.cel_shading.enabled {
        buf = apply_cel_shading_pass(&fx, &buf, grid, env);
    }
    if fx.water.enabled {
        buf = apply_water_pass(&fx, &buf, grid, env, q_frame, cx.anim_fps, cx.anim_duration);
    }
    if fx.light_rays.enabled {
        buf = apply_light_rays_pass(layer.id, &fx, &buf, grid, downscaled, env, q_frame, cx);
    }

    let premul_downscaled = if downscaled { Some(precompute_premul(&buf.px)) } else { None };
    if !downscaled {
        buf.rect = work_rect;
    }
    let prepared = Arc::new(PreparedAnimFx { work_rect, buf, downscaled, premul_downscaled });
    if let Some((key, pins, readable, generation)) = cache_meta
        && readable
        && !matches!(layer.content, LayerContent::Fill(Fill::Pattern { .. }))
        && photocraft_raster::spill::check_since(generation).is_ok()
    {
        let bytes = prepared_anim_fx_bytes(&prepared);
        if bytes <= DEFAULT_ANIM_FX_CACHE_BYTES {
            anim_fx_cache()
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .insert(key, Arc::clone(&prepared), bytes, pins);
        }
    }
    Some(prepared)
}

/// Pre-populates `cx.anim_fx_buffers` for `layer` before parallel tile rendering.
pub(crate) fn prepare_layer(layer: &Layer, cx: &Ctx) {
    if !cx.layer_keys.is_in_doc(layer, cx.doc) {
        return;
    }
    let addr = std::ptr::from_ref(layer) as usize;
    if cx.anim_fx_buffers.lock().unwrap_or_else(PoisonError::into_inner).contains_key(&addr) {
        return;
    }
    if let Some(prepared) = evaluate_layer_anim_fx(layer, cx) {
        cx.anim_fx_buffers.lock().unwrap_or_else(PoisonError::into_inner).entry(addr).or_insert(prepared);
    }
}

fn slice_prepared(prepared: &PreparedAnimFx, rect: Rect) -> Buffer {
    let mut out = Buffer::transparent(rect);
    let inter = rect.intersect(&prepared.work_rect);
    if inter.is_empty() {
        return out;
    }
    let ow = rect.width() as usize;
    if !prepared.downscaled {
        let sw = prepared.buf.rect.width() as usize;
        let copy_w = inter.width() as usize;
        for y in inter.y0..inter.y1 {
            let sy = (y - prepared.buf.rect.y0) as usize;
            let sx = (inter.x0 - prepared.buf.rect.x0) as usize;
            let dy = (y - rect.y0) as usize;
            let dx = (inter.x0 - rect.x0) as usize;
            if let (Some(src), Some(dst)) = (
                prepared.buf.px.get(sy * sw + sx..sy * sw + sx + copy_w),
                out.px.get_mut(dy * ow + dx..dy * ow + dx + copy_w),
            ) {
                dst.copy_from_slice(src);
            }
        }
        return out;
    }
    let Some(premul) = prepared.premul_downscaled.as_deref() else {
        return out;
    };
    let gw = prepared.buf.rect.width() as usize;
    let gh = prepared.buf.rect.height() as usize;
    let pgrid = PremulGrid { rect: Rect::from_xywh(0, 0, gw as u32, gh as u32), stride: gw, px: premul };
    let scale_x = gw as f64 / f64::from(prepared.work_rect.width().max(1));
    let scale_y = gh as f64 / f64::from(prepared.work_rect.height().max(1));
    let max_sx = gw.saturating_sub(1) as f64;
    let max_sy = gh.saturating_sub(1) as f64;
    for y in inter.y0..inter.y1 {
        let sy = ((f64::from(y - prepared.work_rect.y0) + 0.5) * scale_y - 0.5).clamp(0.0, max_sy);
        let dy = (y - rect.y0) as usize;
        for x in inter.x0..inter.x1 {
            let sx = ((f64::from(x - prepared.work_rect.x0) + 0.5) * scale_x - 0.5).clamp(0.0, max_sx);
            let dx = (x - rect.x0) as usize;
            if let Some(dst) = out.px.get_mut(dy * ow + dx) {
                *dst = unpremultiply(sample_bilinear_premul_grid(pgrid, sx, sy));
            }
        }
    }
    out
}

/// Fetches the prepared Anim FX buffer for `layer` (caching per-`Ctx` for in-doc layers) and
/// slices `rect` out of it. Returns `None` when Anim FX is inactive or has zero envelope so the
/// caller falls back to `render_content_raw`.
pub(crate) fn slice_or_eval(layer: &Layer, rect: Rect, cx: &Ctx) -> Option<Buffer> {
    let fx = effective_anim_fx(layer, cx.anim_frame)?;
    if !fx.is_active() {
        return None;
    }
    let tl_step = cx.doc.and_then(|d| d.timeline.as_ref()).map_or(1, |t| t.step.max(1));
    let (_, env) = fx.timing.eval_time_and_envelope_stepped(cx.anim_frame, cx.anim_fps, cx.anim_duration, tl_step);
    if env <= 1e-6 {
        return None;
    }
    let in_doc = cx.layer_keys.is_in_doc(layer, cx.doc);
    let addr = std::ptr::from_ref(layer) as usize;
    let prepared = if in_doc {
        let cached = cx.anim_fx_buffers.lock().unwrap_or_else(PoisonError::into_inner).get(&addr).cloned();
        match cached {
            Some(p) => p,
            None => {
                let p = evaluate_layer_anim_fx(layer, cx)?;
                let mut map = cx.anim_fx_buffers.lock().unwrap_or_else(PoisonError::into_inner);
                Arc::clone(map.entry(addr).or_insert(p))
            }
        }
    } else {
        evaluate_layer_anim_fx(layer, cx)?
    };
    Some(slice_prepared(&prepared, rect))
}

#[cfg(test)]
mod tests {
    use photocraft_color::{ColorMode, PixelFormat, SampleType};
    use photocraft_doc::{
        AnimChannelId, AnimFxCelShading, AnimFxDrift, AnimFxLightRays, AnimFxLineBoil, AnimFxMask, AnimFxTiming, AnimFxTurbulence, AnimFxWater,
        AnimFxWave, CameraKey, CameraTrack, Document, Layer, LayerAnimFx, LayerContent, LayerMotion, MotionAnchorMode, ScalarKey, Timeline,
    };
    use photocraft_geom::{Rect, Size};
    use photocraft_raster::Surface;

    use crate::camera::{CameraResampleQuality, render_camera_frame_with_quality};
    use crate::multiplane::purge_multiplane_cache;
    use crate::{render_at_frame, render_tiled_at_frame};

    fn make_doc_with_timeline(w: u32, h: u32, duration: usize) -> Document {
        let mut doc = Document::new("anim-fx-test", Size::new(w, h), ColorMode::Rgb, SampleType::U8);
        doc.timeline = Some(Timeline { fps: 24.0, duration, current: 0, work_start: 0, work_end: duration, ..Default::default() });
        doc
    }

    fn max_abs_diff(a: &crate::Buffer, b: &crate::Buffer) -> f32 {
        assert_eq!(a.rect, b.rect);
        a.px.iter()
            .zip(&b.px)
            .flat_map(|(pa, pb)| (0..4).map(move |c| (pa[c] - pb[c]).abs()))
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn wave_and_turbulence_displace_pixels_respect_pin_mask_and_loop_seamlessly() {
        let mut doc = make_doc_with_timeline(64, 64, 48);
        let mut surf = Surface::new(PixelFormat::RGBA8);
        // Vertical painted stripe in the center (x = 28..36, y = 8..56).
        surf.fill_rect(Rect::new(28, 8, 36, 56), &[1.0, 0.25, 0.1, 1.0]);

        let mut layer = Layer::new("Stripe", LayerContent::Raster(surf));
        // Motion pin mask: top half moves (1.0), bottom half (y = 32..64) pinned (0.0).
        let mut mask = AnimFxMask::pinned_all();
        mask.surface.fill_rect(Rect::new(0, 0, 64, 32), &[1.0]);

        let fx = LayerAnimFx {
            enabled: true,
            timing: AnimFxTiming { speed: 1.0, phase_offset: 0.0, seamless_loop: true, loop_frames: 24, ..Default::default() },
            wave: AnimFxWave {
                enabled: true,
                amplitude_px: 8.0,
                wavelength_px: 32.0,
                frequency_hz: 1.0,
                angle_deg: 90.0,
                sway_bias: 0.0,
                anchor_mode: MotionAnchorMode::None,
                anchor_softness: 0.5,
                sync_camera_wind: false,
                camera_wind_response: 1.0,
            },
            turbulence: AnimFxTurbulence::default(),
            light_rays: AnimFxLightRays::default(),
            water: AnimFxWater::default(),
            cel_shading: AnimFxCelShading::default(),
            line_boil: AnimFxLineBoil::default(),
            drift: AnimFxDrift::default(),
            motion_mask: Some(mask),
        };
        layer.anim_fx = Some(Box::new(fx));
        doc.layers.push(layer);

        let f0 = render_at_frame(&doc, doc.bounds(), 0);
        let f6 = render_at_frame(&doc, doc.bounds(), 6);
        let f24 = render_at_frame(&doc, doc.bounds(), 24);

        // Seamless loop: frame 0 and frame loop_frames (24) are bit-exact identical.
        assert_eq!(f0.px, f24.px, "seamless_loop must be bit-exact at frame 0 vs loop_frames");

        // Unpinned top half moves between frame 0 and frame 6.
        let mut top_diff = 0.0f32;
        for y in 10..28 {
            for x in 16..48 {
                let a = f0.get(x, y);
                let b = f6.get(x, y);
                for c in 0..4 {
                    top_diff = top_diff.max((a[c] - b[c]).abs());
                }
            }
        }
        assert!(top_diff > 0.3, "unpinned top half should move across frames, diff={top_diff}");

        // Pinned bottom half (mask = 0.0) stays completely stationary across frames.
        for y in 36..54 {
            for x in 0..64 {
                assert_eq!(f0.get(x, y), f6.get(x, y), "pinned pixel ({x},{y}) must stay stationary");
            }
        }

        // Bottom anchor keeps bottom row fixed while top sways (disable pin mask).
        let fx_mut = doc.layers[0].anim_fx.as_mut().expect("fx");
        fx_mut.motion_mask = None;
        fx_mut.wave.anchor_mode = MotionAnchorMode::Bottom;
        fx_mut.wave.anchor_softness = 0.8;
        let a0 = render_at_frame(&doc, doc.bounds(), 0);
        let a6 = render_at_frame(&doc, doc.bounds(), 6);
        // Bottom row of stripe is y = 55 (r.y1 - 1): anchor weight == 0.0 -> unchanged.
        for x in 0..64 {
            assert_eq!(a0.get(x, 55), a6.get(x, 55), "bottom-anchored pixel ({x},55) must stay fixed");
        }
        let mut anchor_top_diff = 0.0f32;
        for x in 16..48 {
            anchor_top_diff = anchor_top_diff.max((a0.get(x, 12)[3] - a6.get(x, 12)[3]).abs());
        }
        assert!(anchor_top_diff > 0.3, "top of bottom-anchored stripe should sway, diff={anchor_top_diff}");

        // Turbulence swirls pixels deterministically and loops seamlessly.
        let fx_mut = doc.layers[0].anim_fx.as_mut().expect("fx");
        fx_mut.wave.enabled = false;
        fx_mut.turbulence = AnimFxTurbulence { enabled: true, strength_px: 10.0, scale_px: 24.0, speed_hz: 1.0, octaves: 3, swirl_amount: 0.75, seed: 42 };
        let t0 = render_at_frame(&doc, doc.bounds(), 0);
        let t6 = render_at_frame(&doc, doc.bounds(), 6);
        let t24 = render_at_frame(&doc, doc.bounds(), 24);
        assert_eq!(t0.px, t24.px, "turbulence seamless_loop must be bit-exact at frame 0 vs loop_frames");
        assert!(max_abs_diff(&t0, &t6) > 0.25, "turbulence must displace pixels across frames");
    }

    #[test]
    fn water_reflection_mirrors_above_horizon_and_light_rays_emit_volumetric_beams() {
        // 1) Water reflection test: painted warm sky band above horizon, transparent below horizon.
        let mut doc = make_doc_with_timeline(64, 64, 48);
        let mut surf = Surface::new(PixelFormat::RGBA8);
        surf.fill_rect(Rect::new(12, 8, 52, 30), &[1.0, 0.5, 0.1, 1.0]);
        let mut layer = Layer::new("Sky", LayerContent::Raster(surf));
        layer.anim_fx = Some(Box::new(LayerAnimFx {
            enabled: true,
            timing: AnimFxTiming { seamless_loop: true, loop_frames: 24, ..Default::default() },
            water: AnimFxWater {
                enabled: true,
                horizon_y: 0.5, // y = 32
                wave_amplitude_px: 6.0,
                wave_frequency: 12.0,
                perspective_scale: 1.5,
                speed_hz: 1.0,
                shimmer_strength: 0.3,
                tint_rgb: [0.1, 0.4, 0.8],
                tint_opacity: 0.4,
                reflection_opacity: 0.9,
                fade_depth: 0.2,
            },
            ..Default::default()
        }));
        doc.layers.push(layer);

        let w0 = render_at_frame(&doc, doc.bounds(), 0);
        let w6 = render_at_frame(&doc, doc.bounds(), 6);
        let w24 = render_at_frame(&doc, doc.bounds(), 24);
        assert_eq!(w0.px, w24.px, "water reflection seamless loop must be bit-exact");

        // Above horizon (y < 32) stays completely unchanged from original pixels.
        let mut plain_doc = doc.clone();
        plain_doc.layers[0].anim_fx = None;
        let plain = render_at_frame(&plain_doc, doc.bounds(), 0);
        for y in 0..32 {
            for x in 0..64 {
                assert_eq!(w0.get(x, y), plain.get(x, y), "water must not alter pixels above horizon at ({x},{y})");
            }
        }
        // Below horizon (where source is transparent) now has tinted reflected pixels!
        let refl_px = w0.get(32, 44);
        assert!(refl_px[3] > 0.5, "water reflection should appear below horizon, got {refl_px:?}");
        assert!(refl_px[2] > plain.get(32, 20)[2] + 0.1, "water tint should add blue to reflection, got {refl_px:?}");
        assert!(max_abs_diff(&w0, &w6) > 0.02, "water ripples should animate across frames");

        // 2) Light Rays test: bright white sun spot on transparent canvas, rays radiate outward.
        let mut ray_doc = make_doc_with_timeline(64, 64, 48);
        let mut sun = Surface::new(PixelFormat::RGBA8);
        sun.fill_rect(Rect::new(26, 6, 38, 18), &[1.0, 1.0, 1.0, 1.0]);
        let mut ray_layer = Layer::new("Sun", LayerContent::Raster(sun));
        ray_layer.anim_fx = Some(Box::new(LayerAnimFx {
            enabled: true,
            timing: AnimFxTiming { seamless_loop: true, loop_frames: 24, start_frame: 2, ..Default::default() },
            light_rays: AnimFxLightRays {
                enabled: true,
                source_x: 0.5,
                source_y: 0.18,
                intensity: 1.5,
                length: 0.8,
                threshold: 0.5,
                samples: 24,
                shimmer_amount: 0.35,
                shimmer_speed: 1.0,
                color_rgb: [1.0, 0.85, 0.45],
                blend_additive: true,
                ..Default::default()
            },
            ..Default::default()
        }));
        ray_doc.layers.push(ray_layer);

        // Before start_frame (frame 0): envelope == 0 -> exact no-op!
        let mut ray_plain_doc = ray_doc.clone();
        ray_plain_doc.layers[0].anim_fx = None;
        let ray_plain = render_at_frame(&ray_plain_doc, ray_doc.bounds(), 0);
        let ray_before = render_at_frame(&ray_doc, ray_doc.bounds(), 0);
        assert_eq!(ray_before.px, ray_plain.px, "envelope == 0 must be exact no-op");

        // Active frame (frame 4): transparent region below the sun receives warm volumetric beams.
        let ray_active = render_at_frame(&ray_doc, ray_doc.bounds(), 4);
        let beam_px = ray_active.get(32, 34);
        assert!(beam_px[3] > 0.05 && beam_px[0] > beam_px[2], "light rays should emit warm beams into transparent area, got {beam_px:?}");

        // Threshold = 1.0 suppresses all rays.
        ray_doc.layers[0].anim_fx.as_mut().expect("fx").light_rays.threshold = 1.0;
        let ray_thresh = render_at_frame(&ray_doc, ray_doc.bounds(), 4);
        assert_eq!(ray_thresh.get(32, 34)[3], 0.0, "threshold=1.0 must emit no rays");
    }

    #[test]
    fn anim_fx_is_tile_independent_and_works_in_camera_and_multiplane() {
        let mut doc = make_doc_with_timeline(64, 64, 48);
        let mut surf = Surface::new(PixelFormat::RGBA8);
        surf.fill_rect(Rect::new(14, 8, 50, 28), &[1.0, 0.9, 0.6, 1.0]);
        let mut layer = Layer::new("Hero", LayerContent::Raster(surf));
        layer.z_depth = 0.0;
        layer.anim_fx = Some(Box::new(LayerAnimFx {
            enabled: true,
            timing: AnimFxTiming { seamless_loop: true, loop_frames: 24, ..Default::default() },
            wave: AnimFxWave {
                enabled: true,
                amplitude_px: 5.0,
                wavelength_px: 28.0,
                frequency_hz: 1.0,
                angle_deg: 45.0,
                ..Default::default()
            },
            water: AnimFxWater { enabled: true, horizon_y: 0.5, wave_amplitude_px: 5.0, speed_hz: 1.0, ..Default::default() },
            light_rays: AnimFxLightRays { enabled: true, source_x: 0.5, source_y: 0.2, intensity: 1.0, samples: 16, ..Default::default() },
            ..Default::default()
        }));
        doc.layers.push(layer);

        // 1) Tile independence: tile=16 vs tile=256 must match bit-for-bit.
        let t16 = render_tiled_at_frame(&doc, doc.bounds(), 16, 5);
        let t256 = render_tiled_at_frame(&doc, doc.bounds(), 256, 5);
        assert_eq!(t16.px, t256.px, "Anim FX tiled render must be bit-for-bit tile-independent");

        // 2) 2D Camera rendering at frame 0 vs frame 6 (even though doc.timeline.current == 0).
        let mut cam_2d = CameraTrack::default();
        cam_2d.set_key(CameraKey { frame: 0, x: 0.0, y: 0.0, zoom: 1.1, rotation: 0.0, ..Default::default() });
        let c0 = render_camera_frame_with_quality(&doc, &cam_2d, 0, 24.0, 64, 64, CameraResampleQuality::Bilinear);
        let c6 = render_camera_frame_with_quality(&doc, &cam_2d, 6, 24.0, 64, 64, CameraResampleQuality::Bilinear);
        let c24 = render_camera_frame_with_quality(&doc, &cam_2d, 24, 24.0, 64, 64, CameraResampleQuality::Bilinear);
        assert!(max_abs_diff(&c0, &c6) > 0.1, "2D camera must produce distinct frames for Anim FX");
        assert_eq!(c0.px, c24.px, "2D camera seamless loop must match at frame 0 and loop_frames");

        // 3) 2.5D Multiplane rendering: distinct frames at 0 vs 6 with zero stale MultiplaneCache hits.
        purge_multiplane_cache();
        let mut cam_mp = cam_2d;
        cam_mp.multiplane.enabled = true;
        let m0 = render_camera_frame_with_quality(&doc, &cam_mp, 0, 24.0, 64, 64, CameraResampleQuality::Bilinear);
        let m6 = render_camera_frame_with_quality(&doc, &cam_mp, 6, 24.0, 64, 64, CameraResampleQuality::Bilinear);
        let m24 = render_camera_frame_with_quality(&doc, &cam_mp, 24, 24.0, 64, 64, CameraResampleQuality::Bilinear);
        assert!(max_abs_diff(&m0, &m6) > 0.1, "2.5D multiplane must produce distinct frames without stale cache hits");
        assert_eq!(m0.px, m24.px, "2.5D multiplane seamless loop must match at frame 0 and loop_frames");
    }

    #[test]
    fn downscaled_slice_preserves_opaque_outer_border_without_alpha_drop() {
        let work_rect = Rect::from_xywh(0, 0, 2500, 2000);
        let grid_rect = Rect::from_xywh(0, 0, 250, 200);
        let fill = [0.8, 0.4, 0.2, 1.0];
        let buf = super::Buffer::filled(grid_rect, fill);
        let premul = super::precompute_premul(&buf.px);
        let prepared = super::PreparedAnimFx { work_rect, buf, downscaled: true, premul_downscaled: Some(premul) };

        let top_left = super::slice_prepared(&prepared, Rect::from_xywh(0, 0, 4, 4));
        assert!(
            top_left.get(0, 0)[3] >= 0.999,
            "outer border pixel (0, 0) must keep full opacity, got {:?}",
            top_left.get(0, 0)
        );

        let bottom_right = super::slice_prepared(&prepared, Rect::from_xywh(2496, 1996, 4, 4));
        assert!(
            bottom_right.get(2499, 1999)[3] >= 0.999,
            "outer border pixel (2499, 1999) must keep full opacity, got {:?}",
            bottom_right.get(2499, 1999)
        );
    }

    #[test]
    fn styled_group_with_anim_fx_child_updates_effect_maps_across_frames() {
        use photocraft_color::{BlendMode, Color};
        use photocraft_doc::{Contour, Effect, FxCommon, Shadow};

        let mut doc = make_doc_with_timeline(64, 64, 48);
        let mut surf = Surface::new(PixelFormat::RGBA8);
        surf.fill_rect(Rect::new(28, 10, 36, 54), &[1.0, 0.0, 0.0, 1.0]);
        let mut child = Layer::new("WavingChild", LayerContent::Raster(surf));
        child.anim_fx = Some(Box::new(LayerAnimFx {
            enabled: true,
            timing: AnimFxTiming { seamless_loop: true, loop_frames: 24, ..Default::default() },
            wave: AnimFxWave {
                enabled: true,
                amplitude_px: 10.0,
                wavelength_px: 32.0,
                frequency_hz: 1.0,
                angle_deg: 90.0,
                ..Default::default()
            },
            ..Default::default()
        }));

        let mut group = Layer::group("StyledGroup", vec![child]);
        group.effects.enabled = true;
        group.effects.items.push(Effect::DropShadow(Shadow {
            common: FxCommon::new(BlendMode::Normal, 1.0),
            color: Color::rgb(0.0, 0.0, 1.0),
            angle: 0.0,
            use_global_light: false,
            distance: 12.0,
            spread: 0.0,
            size: 0.0,
            contour: Contour::Linear,
            anti_alias: false,
            noise: 0.0,
            knocks_out: true,
        }));
        doc.layers.push(group);

        crate::purge_effect_cache();
        let f0 = render_at_frame(&doc, doc.bounds(), 0);
        let f6 = render_at_frame(&doc, doc.bounds(), 6);

        let max_blue_f0 = f0.px.iter().map(|p| p[2]).fold(0.0f32, f32::max);
        assert!(max_blue_f0 > 0.5, "group drop shadow should render blue pixels at frame 0, max_blue={max_blue_f0}");

        let max_shadow_diff = f0.px.iter().zip(&f6.px).map(|(a, b)| (a[2] - b[2]).abs()).fold(0.0f32, f32::max);
        assert!(
            max_shadow_diff > 0.3,
            "styled group drop shadow must update across frames when child Anim FX moves, diff={max_shadow_diff}"
        );
    }

    #[test]
    fn stroked_shape_with_drop_shadow_applies_anim_fx_and_updates_on_fps_change() {
        use photocraft_color::{BlendMode, Color};
        use photocraft_doc::vector::{Path, ShapeLayer, ShapeStroke, Subpath};
        use photocraft_doc::{Contour, Effect, Fill, FxCommon, Shadow};

        let mut doc = make_doc_with_timeline(64, 64, 48);
        let mut shape = ShapeLayer {
            path: Path::new(vec![Subpath::polygon(&[(24.0, 10.0), (40.0, 10.0), (40.0, 54.0), (24.0, 54.0)])]),
            fill: Some(Fill::Solid(Color::rgb(1.0, 0.0, 0.0))),
            stroke: Some(ShapeStroke {
                width: 4.0,
                paint: Fill::Solid(Color::rgb(0.0, 1.0, 0.0)),
                ..ShapeStroke::default()
            }),
            live: None,
            cache: None,
            psd_raw: None,
            ..ShapeLayer::default()
        };
        shape.cache = Some(
            photocraft_vector::CompiledShape::new(&shape, photocraft_vector::DEFAULT_TOLERANCE, doc.bounds())
                .render(doc.pixel_format(), doc.bounds()),
        );
        let mut layer = Layer::new("StrokedWaveShape", LayerContent::Shape(shape));
        layer.effects.enabled = true;
        layer.effects.items.push(Effect::DropShadow(Shadow {
            common: FxCommon::new(BlendMode::Normal, 1.0),
            color: Color::rgb(0.0, 0.0, 1.0),
            angle: 0.0,
            use_global_light: false,
            distance: 12.0,
            spread: 0.0,
            size: 0.0,
            contour: Contour::Linear,
            anti_alias: false,
            noise: 0.0,
            knocks_out: true,
        }));
        layer.anim_fx = Some(Box::new(LayerAnimFx {
            enabled: true,
            timing: AnimFxTiming { speed: 1.0, phase_offset: 0.0, seamless_loop: false, ..Default::default() },
            wave: AnimFxWave {
                enabled: true,
                amplitude_px: 10.0,
                wavelength_px: 32.0,
                frequency_hz: 1.0,
                angle_deg: 90.0,
                ..Default::default()
            },
            ..Default::default()
        }));
        doc.layers.push(layer);

        crate::purge_effect_cache();
        let f0 = render_at_frame(&doc, doc.bounds(), 0);
        let f6_24fps = render_at_frame(&doc, doc.bounds(), 6);

        let shape_diff = f0.px.iter().zip(&f6_24fps.px).map(|(a, b)| (a[0] - b[0]).abs()).fold(0.0f32, f32::max);
        assert!(shape_diff > 0.3, "stroked shape with Layer Effects must apply Anim FX across frames, diff={shape_diff}");

        // Change Scene FPS without purging fx_cache; cached Drop Shadow must invalidate and reflect the new wave phase.
        doc.timeline.as_mut().expect("timeline").fps = 12.0;
        let f6_12fps = render_at_frame(&doc, doc.bounds(), 6);
        let shadow_diff_fps = f6_24fps.px.iter().zip(&f6_12fps.px).map(|(a, b)| (a[2] - b[2]).abs()).fold(0.0f32, f32::max);
        assert!(
            shadow_diff_fps > 0.2,
            "drop shadow effect map must invalidate when timeline.fps changes, diff={shadow_diff_fps}"
        );
    }

    #[test]
    fn filled_unstroked_shape_drop_shadow_moves_with_anim_fx() {
        use photocraft_color::{BlendMode, Color};
        use photocraft_doc::vector::{Path, ShapeLayer, Subpath};
        use photocraft_doc::{Contour, Effect, Fill, FxCommon, Shadow};

        let mut doc = make_doc_with_timeline(64, 64, 48);
        let mut shape = ShapeLayer {
            path: Path::new(vec![Subpath::polygon(&[(24.0, 10.0), (40.0, 10.0), (40.0, 54.0), (24.0, 54.0)])]),
            fill: Some(Fill::Solid(Color::rgb(1.0, 0.0, 0.0))),
            stroke: None,
            live: None,
            cache: None,
            psd_raw: None,
            ..ShapeLayer::default()
        };
        shape.cache = Some(
            photocraft_vector::CompiledShape::new(&shape, photocraft_vector::DEFAULT_TOLERANCE, doc.bounds())
                .render(doc.pixel_format(), doc.bounds()),
        );
        let mut layer = Layer::new("FilledWaveShape", LayerContent::Shape(shape));
        layer.effects.enabled = true;
        layer.effects.items.push(Effect::DropShadow(Shadow {
            common: FxCommon::new(BlendMode::Normal, 1.0),
            color: Color::rgb(0.0, 0.0, 1.0),
            angle: 0.0,
            use_global_light: false,
            distance: 12.0,
            spread: 0.0,
            size: 0.0,
            contour: Contour::Linear,
            anti_alias: false,
            noise: 0.0,
            knocks_out: true,
        }));
        layer.anim_fx = Some(Box::new(LayerAnimFx {
            enabled: true,
            timing: AnimFxTiming { speed: 1.0, phase_offset: 0.0, seamless_loop: true, loop_frames: 24, ..Default::default() },
            wave: AnimFxWave {
                enabled: true,
                amplitude_px: 10.0,
                wavelength_px: 32.0,
                frequency_hz: 1.0,
                angle_deg: 90.0,
                ..Default::default()
            },
            ..Default::default()
        }));
        doc.layers.push(layer);

        assert!(
            crate::effect_outline(&doc.layers[0]).is_none(),
            "filled shape with active Anim FX must bypass static effect_outline"
        );

        crate::purge_effect_cache();
        let f0 = render_at_frame(&doc, doc.bounds(), 0);
        let f6 = render_at_frame(&doc, doc.bounds(), 6);

        let max_blue_f0 = f0.px.iter().map(|p| p[2]).fold(0.0f32, f32::max);
        assert!(max_blue_f0 > 0.5, "drop shadow should render blue pixels at frame 0, max_blue={max_blue_f0}");

        let shadow_diff = f0.px.iter().zip(&f6.px).map(|(a, b)| (a[2] - b[2]).abs()).fold(0.0f32, f32::max);
        assert!(
            shadow_diff > 0.2,
            "filled unstroked shape drop shadow must move with Wave Anim FX across frames, diff={shadow_diff}"
        );
    }

    #[test]
    fn cmyk_doc_with_active_anim_fx_defers_to_rgb_compositor() {
        use photocraft_color::{BlendMode, Color};
        use photocraft_doc::{Contour, Effect, FxCommon, Shadow};

        let mut doc = Document::new("cmyk-anim-fx", Size::new(32, 32), ColorMode::Cmyk, SampleType::U8);
        let mut surf = Surface::new(PixelFormat::CMYKA8);
        surf.fill_rect(Rect::new(8, 8, 24, 24), &[0.0, 0.8, 0.9, 0.1, 1.0]);
        let layer = Layer::new("CmykWave", LayerContent::Raster(surf));
        doc.layers.push(layer);

        let wave_fx = LayerAnimFx {
            enabled: true,
            timing: AnimFxTiming { seamless_loop: true, loop_frames: 24, ..Default::default() },
            wave: AnimFxWave {
                enabled: true,
                amplitude_px: 8.0,
                wavelength_px: 24.0,
                frequency_hz: 1.0,
                angle_deg: 90.0,
                ..Default::default()
            },
            ..Default::default()
        };

        // Plain CMYK layer: handled natively by cmyk::supports until Anim FX is active.
        assert!(crate::cmyk::supports(&doc), "plain CMYK layer without Anim FX should use native ink path");
        assert!(crate::cmyk::renders_inks(&doc), "plain CMYK layer without Anim FX should render inks");

        doc.layers[0].anim_fx = Some(Box::new(wave_fx.clone()));
        assert!(!crate::cmyk::supports(&doc), "plain CMYK layer with active Anim FX must defer to RGB compositor");
        assert!(!crate::cmyk::renders_inks(&doc), "plain CMYK layer with active Anim FX must not render via CMYK inks");

        // Styled CMYK layer with Drop Shadow: handled by cmyk::split::supports until Anim FX is active.
        doc.layers[0].anim_fx = None;
        doc.layers[0].effects.enabled = true;
        doc.layers[0].effects.items.push(Effect::DropShadow(Shadow {
            common: FxCommon::new(BlendMode::Normal, 1.0),
            color: Color::rgb(0.0, 0.0, 0.0),
            angle: 0.0,
            use_global_light: false,
            distance: 6.0,
            spread: 0.0,
            size: 0.0,
            contour: Contour::Linear,
            anti_alias: false,
            noise: 0.0,
            knocks_out: true,
        }));
        assert!(!crate::cmyk::supports(&doc), "styled CMYK layer should use split path rather than plain path");
        assert!(crate::cmyk::split::supports(&doc), "styled CMYK layer without Anim FX should use cmyk::split");
        assert!(crate::cmyk::renders_inks(&doc), "styled CMYK layer without Anim FX should render inks");

        doc.layers[0].anim_fx = Some(Box::new(wave_fx));
        assert!(!crate::cmyk::split::supports(&doc), "styled CMYK layer with active Anim FX must defer to RGB compositor");
        assert!(!crate::cmyk::renders_inks(&doc), "styled CMYK layer with active Anim FX must not render via CMYK inks");
    }

    #[test]
    fn uniform_sparse_motion_mask_fast_paths_full_and_pinned() {
        let grid = super::GridSpace::new(Rect::new(0, 0, 64, 64), Rect::new(0, 0, 64, 64), 64, 64);

        let mut pinned = AnimFxMask::pinned_all();
        pinned.feather_px = 12.0;
        assert_eq!(super::build_motion_mask_weights(Some(&pinned), grid, false), super::MotionMaskEval::PinnedAll);

        let mut full = AnimFxMask::full_motion();
        full.feather_px = 12.0;
        assert_eq!(super::build_motion_mask_weights(Some(&full), grid, false), super::MotionMaskEval::FullMotion);

        // End-to-end check: pinned_all produces zero displacement; full_motion matches no mask bit-for-bit.
        let mut doc = make_doc_with_timeline(64, 64, 48);
        let mut surf = Surface::new(PixelFormat::RGBA8);
        surf.fill_rect(Rect::new(26, 8, 38, 56), &[0.9, 0.3, 0.2, 1.0]);
        let mut layer = Layer::new("Stripe", LayerContent::Raster(surf));
        doc.layers.push(layer.clone());
        let plain = render_at_frame(&doc, doc.bounds(), 6);

        let base_fx = LayerAnimFx {
            enabled: true,
            timing: AnimFxTiming { seamless_loop: true, loop_frames: 24, ..Default::default() },
            wave: AnimFxWave {
                enabled: true,
                amplitude_px: 8.0,
                wavelength_px: 32.0,
                frequency_hz: 1.0,
                angle_deg: 90.0,
                ..Default::default()
            },
            ..Default::default()
        };

        layer.anim_fx = Some(Box::new(LayerAnimFx { motion_mask: Some(pinned), ..base_fx.clone() }));
        doc.layers[0] = layer.clone();
        let rendered_pinned = render_at_frame(&doc, doc.bounds(), 6);
        assert_eq!(rendered_pinned.px, plain.px, "pinned_all fast path must produce zero motion displacement");

        layer.anim_fx = Some(Box::new(LayerAnimFx { motion_mask: None, ..base_fx.clone() }));
        doc.layers[0] = layer.clone();
        let rendered_no_mask = render_at_frame(&doc, doc.bounds(), 6);
        assert!(max_abs_diff(&rendered_no_mask, &plain) > 0.3, "unmasked wave must displace pixels");

        layer.anim_fx = Some(Box::new(LayerAnimFx { motion_mask: Some(full), ..base_fx }));
        doc.layers[0] = layer;
        let rendered_full = render_at_frame(&doc, doc.bounds(), 6);
        assert_eq!(rendered_full.px, rendered_no_mask.px, "full_motion fast path must match no mask bit-for-bit");
    }

    #[test]
    fn cel_shading_casts_directional_shadow_and_rim_preserves_lineart_and_is_tile_independent() {
        let mut doc = make_doc_with_timeline(80, 80, 24);
        let mut surf = Surface::new(PixelFormat::RGBA8);
        let base_rgb = [0.70_f32, 0.55_f32, 0.45_f32];
        let (cx, cy, r2) = (40_i32, 40_i32, 22_i32 * 22_i32);
        for y in 0..80_i32 {
            for x in 0..80_i32 {
                let dx = x - cx;
                let dy = y - cy;
                if dx * dx + dy * dy <= r2 {
                    surf.write_pixel(x, y, &[base_rgb[0], base_rgb[1], base_rgb[2], 1.0]);
                }
            }
        }
        // Paint a dark ink stroke pixel near the top-left lit edge (dist = 19.8 <= 22).
        surf.write_pixel(26, 26, &[0.02, 0.02, 0.02, 1.0]);

        let mut layer = Layer::new("Character", LayerContent::Raster(surf));
        doc.layers.push(layer.clone());
        let plain = render_at_frame(&doc, doc.bounds(), 0);

        layer.anim_fx = Some(Box::new(LayerAnimFx {
            enabled: true,
            cel_shading: AnimFxCelShading {
                enabled: true,
                light_angle_deg: 225.0,
                shadow_width_px: 8.0,
                shadow_softness: 0.06,
                shadow_color_rgb: [0.30, 0.25, 0.55],
                shadow_opacity: 0.55,
                shadow_multiply: true,
                rim_enabled: true,
                rim_width_px: 5.0,
                rim_softness: 0.08,
                rim_intensity: 0.85,
                rim_color_rgb: [1.0, 0.95, 0.75],
                rim_additive: true,
                preserve_lineart: 0.90,
            },
            ..Default::default()
        }));
        doc.layers[0] = layer;

        let f0 = render_at_frame(&doc, doc.bounds(), 0);

        // (a) Top-left 225 deg light: bottom-right (52, 52) darkened by shadow, center (40, 40) unchanged,
        // and top-left lit edge (28, 24) brightened by warm Rim Light.
        let center = f0.get(40, 40);
        for c in 0..3 {
            assert!((center[c] - base_rgb[c]).abs() < 0.02, "center channel {c} should stay base color, got {center:?}");
        }
        let shadow_px = f0.get(52, 52);
        assert!(
            shadow_px[0] < base_rgb[0] - 0.15 && shadow_px[1] < base_rgb[1] - 0.15,
            "bottom-right pixel should be darkened by cel shadow, got {shadow_px:?}"
        );
        let rim_px = f0.get(28, 24);
        assert!(
            rim_px[0] > base_rgb[0] + 0.15 && rim_px[1] > base_rgb[1] + 0.15,
            "top-left edge should receive warm rim light, got {rim_px:?}"
        );

        // (b) Alpha is preserved identically with zero exterior bleed.
        for y in 0..80 {
            for x in 0..80 {
                let p = plain.get(x, y);
                let o = f0.get(x, y);
                assert!((o[3] - p[3]).abs() < 1e-6, "alpha must be preserved identically at ({x},{y}): {o:?} vs {p:?}");
                if p[3] == 0.0 {
                    assert_eq!(o, [0.0; 4], "exterior transparent pixel ({x},{y}) must have zero bleed");
                }
            }
        }

        // (c) Dark ink outline pixel at (26, 26) stays dark when preserve_lineart = 0.90.
        let ink_px = f0.get(26, 26);
        let ink_luma = 0.2126 * ink_px[0] + 0.7152 * ink_px[1] + 0.0722 * ink_px[2];
        assert!(ink_luma < 0.15, "dark ink pixel must remain dark under preserve_lineart=0.90, got {ink_px:?} (luma={ink_luma})");

        // (d) Rotating FxCelLightAngle via LayerMotion from 225 deg (frame 0) to 45 deg (frame 10) flips shadow/rim sides.
        let mut motion = LayerMotion::default();
        motion.set_key(AnimChannelId::FxCelLightAngle, ScalarKey { frame: 0, value: 225.0, ..Default::default() });
        motion.set_key(AnimChannelId::FxCelLightAngle, ScalarKey { frame: 10, value: 45.0, ..Default::default() });
        doc.layers[0].anim_motion = Some(Box::new(motion));

        let m0 = render_at_frame(&doc, doc.bounds(), 0);
        let m10 = render_at_frame(&doc, doc.bounds(), 10);
        assert!(
            m10.get(52, 52)[0] > m0.get(52, 52)[0] + 0.3,
            "rotating light to 45 deg should brighten bottom-right (52,52): f0={:?}, f10={:?}",
            m0.get(52, 52),
            m10.get(52, 52)
        );
        assert!(
            m10.get(28, 24)[0] < m0.get(28, 24)[0] - 0.3,
            "rotating light to 45 deg should shadow top-left (28,24): f0={:?}, f10={:?}",
            m0.get(28, 24),
            m10.get(28, 24)
        );

        // (e) Tile independence: tile=16 vs tile=256 are bit-exact identical.
        let t16 = render_tiled_at_frame(&doc, doc.bounds(), 16, 0);
        let t256 = render_tiled_at_frame(&doc, doc.bounds(), 256, 0);
        assert_eq!(t16.px, t256.px, "cel shading tiled render must be bit-for-bit tile-independent");
    }

    #[test]
    fn cel_shading_high_softness_isolated_silhouette_keeps_full_shadow_and_cropped_edge_stays_clean() {
        // (a) Isolated 64x64 tile-aligned square inside a 200x200 canvas with shadow_softness = 1.0, shadow_width_px = 40.0.
        let mut doc = make_doc_with_timeline(200, 200, 24);
        let base_rgb = [0.80_f32, 0.70_f32, 0.60_f32];
        let mut surf = Surface::new(PixelFormat::RGBA8);
        surf.fill_rect(Rect::new(64, 64, 128, 128), &[base_rgb[0], base_rgb[1], base_rgb[2], 1.0]);
        let mut layer = Layer::new("IsolatedSquare", LayerContent::Raster(surf));
        layer.anim_fx = Some(Box::new(LayerAnimFx {
            enabled: true,
            cel_shading: AnimFxCelShading {
                enabled: true,
                light_angle_deg: 225.0,
                shadow_width_px: 40.0,
                shadow_softness: 1.0,
                shadow_color_rgb: [0.10, 0.10, 0.20],
                shadow_opacity: 0.80,
                shadow_multiply: true,
                rim_enabled: false,
                preserve_lineart: 0.0,
                ..Default::default()
            },
            ..Default::default()
        }));
        doc.layers.push(layer);

        let base_bounds = crate::layer_bounds(&doc.layers[0], doc.bounds());
        let fx_bounds = super::anim_fx_bounds_at(&doc.layers[0], doc.bounds(), 0);
        // sh_blur = 0.8 + 1.0 * 40.0 * 0.35 = 14.8 -> cel_pad = ceil(14.8 * 1.5) = 23.
        assert_eq!(
            fx_bounds,
            base_bounds.inflate(23).intersect(&doc.bounds()),
            "cel shading bounds must inflate by full Gaussian half-kernel pad (23px)"
        );

        let rendered = render_at_frame(&doc, doc.bounds(), 0);
        // Right-middle edge pixel (125, 96) samples shifted (+28.3, +28.3) -> near outer border of work_rect;
        // with full cel_pad, blurred border alpha is ~0 so shadow reaches full darkening (~0.224 red, no leak attenuation).
        let edge_px = rendered.get(125, 96);
        assert!(
            edge_px[0] < 0.27,
            "isolated silhouette shadow edge at softness=1.0 must darken fully without border-leak attenuation, got {edge_px:?}"
        );

        // (b) Layer painted flush against the canvas bottom-right edge must produce zero false shadow along that border.
        let mut cropped_doc = make_doc_with_timeline(80, 80, 24);
        let mut cropped_surf = Surface::new(PixelFormat::RGBA8);
        cropped_surf.fill_rect(Rect::new(16, 16, 80, 80), &[base_rgb[0], base_rgb[1], base_rgb[2], 1.0]);
        let mut cropped_layer = Layer::new("CroppedEdge", LayerContent::Raster(cropped_surf));
        cropped_layer.anim_fx = Some(Box::new(LayerAnimFx {
            enabled: true,
            cel_shading: AnimFxCelShading {
                enabled: true,
                light_angle_deg: 225.0,
                shadow_width_px: 16.0,
                shadow_softness: 0.2,
                shadow_color_rgb: [0.10, 0.10, 0.20],
                shadow_opacity: 0.70,
                shadow_multiply: true,
                rim_enabled: false,
                preserve_lineart: 0.0,
                ..Default::default()
            },
            ..Default::default()
        }));
        cropped_doc.layers.push(cropped_layer);

        let cropped_out = render_at_frame(&cropped_doc, cropped_doc.bounds(), 0);
        for (px, py) in [(76, 76), (79, 79), (79, 50), (50, 79)] {
            let got = cropped_out.get(px, py);
            for c in 0..3 {
                assert!(
                    (got[c] - base_rgb[c]).abs() < 0.01,
                    "viewport-cropped edge ({px},{py}) ch {c} must have zero false shadow: got {got:?}, expected {base_rgb:?}"
                );
            }
        }
    }

    #[test]
    fn stepped_line_boil_hops_independently_of_wave_speed_and_loops_seamlessly() {
        let mut doc = make_doc_with_timeline(64, 64, 48);
        let mut surf = Surface::new(PixelFormat::RGBA8);
        // Vertical ink stripe in the center (x = 28..36, y = 8..56).
        surf.fill_rect(Rect::new(28, 8, 36, 56), &[0.05, 0.05, 0.08, 1.0]);

        let mut mask = AnimFxMask::pinned_all();
        mask.surface.fill_rect(Rect::new(0, 0, 64, 32), &[1.0]);

        let mut layer = Layer::new("InkBoil", LayerContent::Raster(surf));
        layer.anim_fx = Some(Box::new(LayerAnimFx {
            enabled: true,
            timing: AnimFxTiming { speed: 0.0, ..Default::default() },
            line_boil: AnimFxLineBoil { enabled: true, amplitude_px: 4.0, scale_px: 16.0, hold_frames: 2, loop_steps: 3, seed: 1 },
            motion_mask: Some(mask),
            ..Default::default()
        }));
        doc.layers.push(layer);

        let f0 = render_at_frame(&doc, doc.bounds(), 0);
        let f1 = render_at_frame(&doc, doc.bounds(), 1);
        let f2 = render_at_frame(&doc, doc.bounds(), 2);
        let f3 = render_at_frame(&doc, doc.bounds(), 3);
        let f6 = render_at_frame(&doc, doc.bounds(), 6);

        assert_eq!(f0.px, f1.px, "line boil must hold bit-exact identical pixels within hold_frames=2");
        assert_eq!(f2.px, f3.px, "step 1 must hold bit-exact identical pixels across frames 2..3");
        assert!(max_abs_diff(&f0, &f2) > 0.15, "line boil must hop visibly across steps even with timing.speed == 0.0");
        assert_eq!(f0.px, f6.px, "loop_steps=3 with hold_frames=2 must loop bit-exact at frame 6");

        // Pinned bottom half (mask = 0.0) stays completely stationary across boil steps.
        for y in 36..54 {
            for x in 0..64 {
                assert_eq!(f0.get(x, y), f2.get(x, y), "pinned pixel ({x},{y}) must stay stationary during line boil");
            }
        }

        // Tile independence: tile=16 vs tile=256 must match bit-for-bit.
        let t16 = render_tiled_at_frame(&doc, doc.bounds(), 16, 2);
        let t256 = render_tiled_at_frame(&doc, doc.bounds(), 256, 2);
        assert_eq!(t16.px, t256.px, "stepped line boil must be bit-for-bit tile-independent");
    }

    #[test]
    fn seamless_drift_wraps_without_edge_seam_and_loops_bit_exact() {
        let mut doc = make_doc_with_timeline(64, 32, 48);
        let mut surf = Surface::new(PixelFormat::RGBA8);
        // Full-width opaque horizontal gradient/pattern so wrap boundary is unmistakable.
        for y in 0..32_i32 {
            for x in 0..64_i32 {
                let r = if x < 32 { 0.9 } else { 0.15 };
                let g = (x as f32) / 63.0;
                surf.write_pixel(x, y, &[r, g, 0.35, 1.0]);
            }
        }

        let mut layer = Layer::new("Clouds", LayerContent::Raster(surf));
        layer.anim_fx = Some(Box::new(LayerAnimFx {
            enabled: true,
            timing: AnimFxTiming { speed: 1.0, phase_offset: 0.0, seamless_loop: true, loop_frames: 24, ..Default::default() },
            drift: AnimFxDrift { enabled: true, speed_x_px_s: 64.0, speed_y_px_s: 0.0, wrap_x: true, wrap_y: false },
            ..Default::default()
        }));
        doc.layers.push(layer);

        let f0 = render_at_frame(&doc, doc.bounds(), 0);
        let f6 = render_at_frame(&doc, doc.bounds(), 6);
        let f24 = render_at_frame(&doc, doc.bounds(), 24);

        assert_eq!(f0.px, f24.px, "seamless_loop drift must be bit-exact identical at frame 0 vs frame loop_frames (24)");
        assert!(max_abs_diff(&f0, &f6) > 0.5, "drift must visibly shift pixels between frame 0 and frame 6");

        // Zero 1px transparent seam anywhere across the full width including wrap boundaries (even on fractional shifts).
        let f5 = render_at_frame(&doc, doc.bounds(), 5);
        for (label, buf) in [("f5", &f5), ("f6", &f6)] {
            for y in 0..32 {
                for x in 0..64 {
                    let a = buf.get(x, y)[3];
                    assert!(a >= 0.999, "wrapped drift {label} pixel ({x},{y}) must keep full opaque alpha without seam, got {a}");
                }
            }
        }

        // Tile independence: tile=16 vs tile=256 must match bit-for-bit.
        let t16 = render_tiled_at_frame(&doc, doc.bounds(), 16, 5);
        let t256 = render_tiled_at_frame(&doc, doc.bounds(), 256, 5);
        assert_eq!(t16.px, t256.px, "seamless drift tiled render must be bit-for-bit tile-independent");
    }

    #[test]
    fn anim_fx_global_cache_reuses_identical_frames_invalidates_on_edit_and_skips_draft() {
        let _guard = super::anim_fx_test_guard();
        super::purge_anim_fx_cache();

        let mut doc = make_doc_with_timeline(64, 64, 48);
        let mut surf = Surface::new(PixelFormat::RGBA8);
        surf.fill_rect(Rect::new(24, 10, 40, 54), &[0.9, 0.3, 0.15, 1.0]);
        let mut layer = Layer::new("WaveStripe", LayerContent::Raster(surf));
        layer.anim_fx = Some(Box::new(LayerAnimFx {
            enabled: true,
            timing: AnimFxTiming { seamless_loop: true, loop_frames: 24, ..Default::default() },
            wave: AnimFxWave {
                enabled: true,
                amplitude_px: 8.0,
                wavelength_px: 32.0,
                frequency_hz: 1.0,
                angle_deg: 90.0,
                ..Default::default()
            },
            ..Default::default()
        }));
        doc.layers.push(layer);

        let f0_a = render_at_frame(&doc, doc.bounds(), 0);
        assert_eq!(super::anim_fx_cache_stats(), (0, 1), "first render must populate AnimFxCache with one miss");

        let f0_b = render_at_frame(&doc, doc.bounds(), 0);
        assert_eq!(f0_a.px, f0_b.px);
        let (h1, m1) = super::anim_fx_cache_stats();
        assert!(h1 > 0 && m1 == 1, "second identical render must hit AnimFxCache with zero extra misses, got ({h1}, {m1})");

        let f24 = render_at_frame(&doc, doc.bounds(), 24);
        assert_eq!(f0_a.px, f24.px, "seamless-loop endpoint must match frame 0 bit-for-bit");
        let (h2, m2) = super::anim_fx_cache_stats();
        assert!(h2 > h1 && m2 == 1, "seamless-loop endpoint (frame 24) must hit AnimFxCache, got ({h2}, {m2})");

        // Interactive draft scope neither reads nor inserts into the global AnimFxCache.
        {
            let _draft = super::InteractiveDraftGuard::enter();
            let _ = render_at_frame(&doc, doc.bounds(), 0);
            let _ = render_at_frame(&doc, doc.bounds(), 6);
        }
        assert_eq!(super::anim_fx_cache_stats(), (h2, m2), "InteractiveDraftGuard must bypass global AnimFxCache reads and inserts");

        // Editing an FX parameter invalidates the cache key and produces distinct pixels.
        doc.layers[0].anim_fx.as_mut().expect("fx").wave.amplitude_px = 18.0;
        let f0_edited_fx = render_at_frame(&doc, doc.bounds(), 0);
        let (_, m3) = super::anim_fx_cache_stats();
        assert_eq!(m3, m2 + 1, "editing an FX parameter must cause a new cache miss");
        assert!(max_abs_diff(&f0_a, &f0_edited_fx) > 0.1, "editing wave amplitude must produce distinct pixels");

        // Editing layer pixels invalidates the cache key and produces distinct pixels.
        if let Some(s) = doc.layers[0].surface_mut() {
            s.fill_rect(Rect::new(26, 16, 38, 48), &[0.1, 0.85, 0.95, 1.0]);
        }
        let f0_edited_px = render_at_frame(&doc, doc.bounds(), 0);
        let (_, m4) = super::anim_fx_cache_stats();
        assert_eq!(m4, m3 + 1, "editing layer pixels must cause a new cache miss");
        assert!(max_abs_diff(&f0_edited_fx, &f0_edited_px) > 0.3, "editing layer pixels must produce distinct output");

        super::purge_anim_fx_cache();
    }

    #[test]
    fn large_grid_fast_paths_preserve_seamless_loop_and_tile_independence() {
        let _guard = super::anim_fx_test_guard();
        super::purge_anim_fx_cache();

        let mut doc = make_doc_with_timeline(256, 256, 48);
        let mut surf = Surface::new(PixelFormat::RGBA8);
        // Bright sun above horizon + colored body so Turbulence, Cel Shading, Water, and Light Rays all engage.
        surf.fill_rect(Rect::new(108, 20, 148, 60), &[1.0, 1.0, 1.0, 1.0]);
        surf.fill_rect(Rect::new(72, 68, 184, 120), &[0.85, 0.45, 0.25, 1.0]);

        let mut layer = Layer::new("LargeGridFx", LayerContent::Raster(surf));
        layer.anim_fx = Some(Box::new(LayerAnimFx {
            enabled: true,
            timing: AnimFxTiming { seamless_loop: true, loop_frames: 24, ..Default::default() },
            turbulence: AnimFxTurbulence {
                enabled: true,
                strength_px: 10.0,
                scale_px: 64.0,
                speed_hz: 1.0,
                octaves: 3,
                swirl_amount: 0.6,
                seed: 7,
            },
            cel_shading: AnimFxCelShading {
                enabled: true,
                light_angle_deg: 225.0,
                shadow_width_px: 32.0,
                shadow_softness: 0.85,
                shadow_opacity: 0.65,
                rim_enabled: true,
                rim_width_px: 16.0,
                rim_softness: 0.85,
                rim_intensity: 0.8,
                ..Default::default()
            },
            water: AnimFxWater {
                enabled: true,
                horizon_y: 0.55,
                wave_amplitude_px: 8.0,
                wave_frequency: 12.0,
                speed_hz: 1.0,
                reflection_opacity: 0.85,
                ..Default::default()
            },
            light_rays: AnimFxLightRays {
                enabled: true,
                source_x: 0.5,
                source_y: 0.15,
                intensity: 1.4,
                length: 0.75,
                threshold: 0.5,
                samples: 24,
                shimmer_amount: 0.3,
                shimmer_speed: 1.0,
                color_rgb: [1.0, 0.9, 0.5],
                blend_additive: true,
                ..Default::default()
            },
            ..Default::default()
        }));
        doc.layers.push(layer);

        // Tile independence across 64px vs 256px tiles on 256x256 grid.
        let t64 = render_tiled_at_frame(&doc, doc.bounds(), 64, 4);
        super::purge_anim_fx_cache();
        let t256 = render_tiled_at_frame(&doc, doc.bounds(), 256, 4);
        assert_eq!(t64.px, t256.px, "large-grid fast paths must stay bit-exact tile-independent (64 vs 256)");

        // Seamless loop: frame 0 and frame loop_frames (24) match bit-for-bit.
        super::purge_anim_fx_cache();
        let f0 = render_at_frame(&doc, doc.bounds(), 0);
        super::purge_anim_fx_cache();
        let f24 = render_at_frame(&doc, doc.bounds(), 24);
        assert_eq!(f0.px, f24.px, "large-grid fast paths must preserve bit-exact seamless loop");

        // Light rays emit visible beams, while threshold = 1.0 returns unmodified pre-ray pixels.
        let mut no_rays_doc = doc.clone();
        no_rays_doc.layers[0].anim_fx.as_mut().expect("fx").light_rays.enabled = false;
        let without_rays = render_at_frame(&no_rays_doc, doc.bounds(), 4);
        assert!(max_abs_diff(&t256, &without_rays) > 0.05, "256x256 half-res light rays must emit visible beams");

        let mut thresh_doc = doc.clone();
        thresh_doc.layers[0].anim_fx.as_mut().expect("fx").light_rays.threshold = 1.0;
        let thresh_out = render_at_frame(&thresh_doc, doc.bounds(), 4);
        assert_eq!(thresh_out.px, without_rays.px, "light rays with threshold = 1.0 must return unmodified pixels");

        super::purge_anim_fx_cache();
    }

    #[test]
    fn step_timing_holds_wave_pixels_and_camera_wind_sync_boosts_sway() {
        let _guard = super::anim_fx_test_guard();
        super::purge_anim_fx_cache();

        let mut doc = make_doc_with_timeline(64, 64, 48);
        let mut surf = Surface::new(PixelFormat::RGBA8);
        surf.fill_rect(Rect::new(28, 8, 36, 56), &[0.9, 0.3, 0.1, 1.0]);
        let mut layer = Layer::new("Grass", LayerContent::Raster(surf));
        layer.anim_fx = Some(Box::new(LayerAnimFx {
            enabled: true,
            timing: AnimFxTiming { seamless_loop: true, loop_frames: 24, step_frames: 2, ..Default::default() },
            wave: AnimFxWave {
                enabled: true,
                amplitude_px: 6.0,
                wavelength_px: 32.0,
                frequency_hz: 1.0,
                angle_deg: 90.0,
                sync_camera_wind: false,
                camera_wind_response: 1.5,
                ..Default::default()
            },
            ..Default::default()
        }));
        doc.layers.push(layer);

        let f0 = render_at_frame(&doc, doc.bounds(), 0);
        let f1 = render_at_frame(&doc, doc.bounds(), 1);
        let f2 = render_at_frame(&doc, doc.bounds(), 2);
        assert_eq!(f0.px, f1.px, "step_frames=2 must hold bit-exact wave pixels on frames 0 and 1");
        assert!(max_abs_diff(&f0, &f2) > 0.1, "wave must step on frame 2");

        // Enable camera wind sync with strong camera wind -> visibly stronger sway/bias.
        let cam = CameraTrack {
            enabled: true,
            particles: photocraft_doc::CameraParticles {
                enabled: true,
                wind_px_s: 600.0,
                gust_strength: 0.0,
                ..Default::default()
            },
            ..Default::default()
        };
        doc.cameras = Some(photocraft_doc::CameraRig::from_single(cam));
        doc.layers[0].anim_fx.as_mut().expect("fx").wave.sync_camera_wind = true;
        let f0_wind = render_at_frame(&doc, doc.bounds(), 0);
        let f1_wind = render_at_frame(&doc, doc.bounds(), 1);
        assert_eq!(f0_wind.px, f1_wind.px, "held frames with wind sync stay bit-exact identical");
        assert!(max_abs_diff(&f0, &f0_wind) > 0.25, "sync_camera_wind must visibly alter displacement under strong wind");

        super::purge_anim_fx_cache();
    }

    #[test]
    fn dynamic_matte_layer_pins_motion_and_light_rays_occluder_carves_shadow_shafts() {
        let _guard = super::anim_fx_test_guard();
        super::purge_anim_fx_cache();

        // 1) Hidden matte layer pinning bottom half of a waving stripe.
        let mut doc = make_doc_with_timeline(64, 64, 48);
        let mut stripe_surf = Surface::new(PixelFormat::RGBA8);
        stripe_surf.fill_rect(Rect::new(28, 8, 36, 56), &[1.0, 0.2, 0.1, 1.0]);
        let mut matte_surf = Surface::new(PixelFormat::RGBA8);
        matte_surf.fill_rect(Rect::new(0, 32, 64, 64), &[1.0, 1.0, 1.0, 1.0]);
        let mut matte_layer = Layer::new("HiddenMatte", LayerContent::Raster(matte_surf));
        matte_layer.visible = false;
        let matte_id = matte_layer.id;

        let mut stripe = Layer::new("Stripe", LayerContent::Raster(stripe_surf));
        let mut mask = AnimFxMask::full_motion();
        mask.matte_layer = Some(matte_id);
        mask.matte_pins_motion = true;
        stripe.anim_fx = Some(Box::new(LayerAnimFx {
            enabled: true,
            timing: AnimFxTiming { seamless_loop: true, loop_frames: 24, ..Default::default() },
            wave: AnimFxWave {
                enabled: true,
                amplitude_px: 8.0,
                wavelength_px: 32.0,
                frequency_hz: 1.0,
                angle_deg: 90.0,
                ..Default::default()
            },
            motion_mask: Some(mask),
            ..Default::default()
        }));
        doc.layers.push(matte_layer);
        doc.layers.push(stripe);

        let p0 = render_at_frame(&doc, doc.bounds(), 0);
        let p6 = render_at_frame(&doc, doc.bounds(), 6);
        assert_eq!(p0.get(32, 44), p6.get(32, 44), "hidden matte with matte_pins_motion=true must pin bottom half");
        let mut top_diff = 0.0f32;
        for y in 10..28 {
            for x in 20..44 {
                top_diff = top_diff.max((p0.get(x, y)[3] - p6.get(x, y)[3]).abs());
            }
        }
        assert!(top_diff > 0.3, "unmatted top half must still wave, diff={top_diff}");

        // Flip matte_pins_motion = false -> motion happens only INSIDE matte alpha (bottom moves, top pinned).
        doc.layers[1].anim_fx.as_mut().expect("fx").motion_mask.as_mut().expect("mask").matte_pins_motion = false;
        let m0 = render_at_frame(&doc, doc.bounds(), 0);
        let m6 = render_at_frame(&doc, doc.bounds(), 6);
        assert_eq!(m0.get(32, 16), m6.get(32, 16), "matte_pins_motion=false must pin outside matte alpha");
        let mut bot_diff = 0.0f32;
        for y in 36..52 {
            for x in 20..44 {
                bot_diff = bot_diff.max((m0.get(x, y)[3] - m6.get(x, y)[3]).abs());
            }
        }
        assert!(bot_diff > 0.3, "inside matte alpha must move when matte_pins_motion=false, diff={bot_diff}");

        // 2) Light Rays occluder layer blocks emission behind its silhouette (and inverts when occluder_invert=true).
        let mut rdoc = make_doc_with_timeline(64, 64, 24);
        let mut sun_surf = Surface::new(PixelFormat::RGBA8);
        sun_surf.fill_rect(Rect::new(16, 4, 48, 16), &[1.0, 1.0, 1.0, 1.0]);
        let mut occ_surf = Surface::new(PixelFormat::RGBA8);
        occ_surf.fill_rect(Rect::new(26, 0, 38, 24), &[0.0, 0.0, 0.0, 1.0]);
        let mut occ_layer = Layer::new("Trunk", LayerContent::Raster(occ_surf));
        occ_layer.visible = false;
        let occ_id = occ_layer.id;
        let mut sun = Layer::new("Sun", LayerContent::Raster(sun_surf));
        sun.anim_fx = Some(Box::new(LayerAnimFx {
            enabled: true,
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
        rdoc.layers.push(occ_layer);
        rdoc.layers.push(sun);

        let r_occ = render_at_frame(&rdoc, rdoc.bounds(), 0);
        let behind_trunk = r_occ.get(32, 34)[3];
        let side_gap = r_occ.get(20, 34)[3];
        assert!(side_gap > behind_trunk + 0.05, "occluder must block center shaft: side={side_gap}, center={behind_trunk}");

        rdoc.layers[1].anim_fx.as_mut().expect("fx").light_rays.occluder_invert = true;
        let r_inv = render_at_frame(&rdoc, rdoc.bounds(), 0);
        let inv_center = r_inv.get(32, 34)[3];
        let inv_side = r_inv.get(20, 34)[3];
        assert!(inv_center > inv_side + 0.05, "inverted occluder must carve window shaft: center={inv_center}, side={inv_side}");

        // 3) Cyclic A<->B reference terminates cleanly without recursion or panic.
        let mut cdoc = make_doc_with_timeline(32, 32, 24);
        let mut surf_a = Surface::new(PixelFormat::RGBA8);
        surf_a.fill_rect(Rect::new(8, 8, 24, 24), &[1.0, 0.5, 0.2, 1.0]);
        let mut surf_b = Surface::new(PixelFormat::RGBA8);
        surf_b.fill_rect(Rect::new(12, 12, 20, 20), &[0.2, 0.5, 1.0, 1.0]);
        let mut a = Layer::new("A", LayerContent::Raster(surf_a));
        let mut b = Layer::new("B", LayerContent::Raster(surf_b));
        let (a_id, b_id) = (a.id, b.id);
        let mut ma = AnimFxMask::full_motion();
        ma.matte_layer = Some(b_id);
        let mut mb = AnimFxMask::full_motion();
        mb.matte_layer = Some(a_id);
        a.anim_fx = Some(Box::new(LayerAnimFx {
            enabled: true,
            wave: AnimFxWave { enabled: true, amplitude_px: 4.0, ..Default::default() },
            motion_mask: Some(ma),
            ..Default::default()
        }));
        b.anim_fx = Some(Box::new(LayerAnimFx {
            enabled: true,
            wave: AnimFxWave { enabled: true, amplitude_px: 4.0, ..Default::default() },
            motion_mask: Some(mb),
            ..Default::default()
        }));
        cdoc.layers.push(a);
        cdoc.layers.push(b);
        let _ = render_at_frame(&cdoc, cdoc.bounds(), 3);

        super::purge_anim_fx_cache();
    }

    fn pos_x_motion(x_at_start: f32, x_later: f32) -> LayerMotion {
        use photocraft_doc::CameraInterp;
        let mut motion = LayerMotion::default();
        motion.set_key(AnimChannelId::PosX, ScalarKey { frame: 0, value: x_at_start, interp: CameraInterp::Hold, breakdown: false });
        motion.set_key(AnimChannelId::PosX, ScalarKey { frame: 4, value: x_later, interp: CameraInterp::Hold, breakdown: false });
        motion
    }

    fn region_diff(a: &crate::Buffer, b: &crate::Buffer, xs: std::ops::Range<i32>, ys: std::ops::Range<i32>) -> f32 {
        let mut d = 0.0f32;
        for y in ys {
            for x in xs.clone() {
                let (pa, pb) = (a.get(x, y), b.get(x, y));
                d = d.max((0..4).map(|c| (pa[c] - pb[c]).abs()).fold(0.0, f32::max));
            }
        }
        d
    }

    #[test]
    fn dynamic_matte_and_occluder_align_with_transformed_target_layer_and_invalidate_cache() {
        let _guard = super::anim_fx_test_guard();
        super::purge_anim_fx_cache();

        // 1) Waving stripe translated by PosX (+20 at frame 4+) over a static hidden matte on the right.
        let build = |wave: bool| {
            let mut doc = make_doc_with_timeline(96, 64, 48);
            let mut stripe_surf = Surface::new(PixelFormat::RGBA8);
            stripe_surf.fill_rect(Rect::new(28, 8, 36, 56), &[1.0, 0.2, 0.1, 1.0]);
            let mut matte_surf = Surface::new(PixelFormat::RGBA8);
            matte_surf.fill_rect(Rect::new(40, 0, 96, 64), &[1.0, 1.0, 1.0, 1.0]);
            let mut matte_layer = Layer::new("HiddenMatte", LayerContent::Raster(matte_surf));
            matte_layer.visible = false;
            let mut stripe = Layer::new("Stripe", LayerContent::Raster(stripe_surf));
            let mut mask = AnimFxMask::full_motion();
            mask.matte_layer = Some(matte_layer.id);
            mask.matte_pins_motion = true;
            stripe.anim_fx = Some(Box::new(LayerAnimFx {
                enabled: true,
                timing: AnimFxTiming { seamless_loop: true, loop_frames: 24, ..Default::default() },
                wave: AnimFxWave {
                    enabled: wave,
                    amplitude_px: 8.0,
                    wavelength_px: 32.0,
                    frequency_hz: 1.0,
                    angle_deg: 90.0,
                    ..Default::default()
                },
                motion_mask: Some(mask),
                ..Default::default()
            }));
            stripe.anim_motion = Some(Box::new(pos_x_motion(0.0, 20.0)));
            doc.layers.push(matte_layer);
            doc.layers.push(stripe);
            doc
        };
        let waving = build(true);
        let still = build(false);
        // Frame 6: stripe sits at world x 48..56 inside the matte -> fully pinned (== no wave).
        let w6 = render_at_frame(&waving, waving.bounds(), 6);
        let s6 = render_at_frame(&still, still.bounds(), 6);
        assert!(region_diff(&w6, &s6, 40..72, 8..56) < 1e-3, "translated target must be pinned by the world-space matte");
        // Frame 2: stripe at rest (28..36) outside the matte -> waves.
        let w2 = render_at_frame(&waving, waving.bounds(), 2);
        let s2 = render_at_frame(&still, still.bounds(), 2);
        assert!(region_diff(&w2, &s2, 16..48, 8..56) > 0.1, "untranslated stripe outside the matte must still wave");

        // 2) Light Rays translated by PosX behind a static hidden occluder in world space.
        let mut rdoc = make_doc_with_timeline(96, 64, 24);
        let mut sun_surf = Surface::new(PixelFormat::RGBA8);
        sun_surf.fill_rect(Rect::new(16, 4, 48, 16), &[1.0, 1.0, 1.0, 1.0]);
        let mut occ_surf = Surface::new(PixelFormat::RGBA8);
        occ_surf.fill_rect(Rect::new(46, 0, 58, 24), &[0.0, 0.0, 0.0, 1.0]);
        let mut occ_layer = Layer::new("Trunk", LayerContent::Raster(occ_surf));
        occ_layer.visible = false;
        let occ_id = occ_layer.id;
        let mut sun = Layer::new("Sun", LayerContent::Raster(sun_surf));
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
        sun.anim_motion = Some(Box::new(pos_x_motion(0.0, 20.0)));
        rdoc.layers.push(occ_layer);
        rdoc.layers.push(sun);
        let r = render_at_frame(&rdoc, rdoc.bounds(), 6);
        let behind_trunk = r.get(52, 34)[3];
        let side_gap = r.get(40, 34)[3];
        assert!(side_gap > behind_trunk + 0.05, "translated rays must be blocked by the world-space occluder: side={side_gap}, center={behind_trunk}");
        // Cache invalidation: moving the target back changes the output instead of reusing frame 6.
        let r2 = render_at_frame(&rdoc, rdoc.bounds(), 2);
        assert!(region_diff(&r, &r2, 0..96, 0..64) > 0.05, "PosX change must invalidate the Anim FX cache");

        super::purge_anim_fx_cache();
    }
}
