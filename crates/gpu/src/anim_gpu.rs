//! Self-contained wgpu animation compositor for RGB documents with active `LayerPuppet`,
//! `LayerAnimFx`, and/or `LayerMotion`.
//!
//! Renders eligible layer trees directly into a document-sized straight-alpha `acc_format`
//! texture with zero CPU readback, caching uploaded layer/mask/feathered-mask surfaces in VRAM
//! by copy-on-write tile pointer fingerprint under a bounded LRU budget.

use std::collections::HashMap;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::num::NonZeroU64;
use std::sync::{Arc, Weak};

use photocraft_color::{BlendMode, ColorMode, PixelFormat, SampleType};
use photocraft_compose::anim_fx::{
    anim_fx_bounds_for_doc_at, compute_wave_anchor_rect, effect_theta, effective_anim_fx, eval_drift_axis_offset,
};
use photocraft_compose::motion::{layer_effective_z, layer_local_affine, layer_local_pose, layer_world_affine, transform_rect_bounds};
use photocraft_compose::puppet::solve_puppet_mesh_at;
use photocraft_doc::anim_fx::{
    MAX_ANIM_FX_AMPLITUDE_PX, MAX_CEL_RIM_INTENSITY, MAX_CEL_RIM_WIDTH_PX, MAX_CEL_SHADOW_WIDTH_PX,
    MAX_LIGHT_RAYS_SAMPLES, MAX_LINE_BOIL_AMPLITUDE_PX, MAX_LINE_BOIL_SCALE_PX, MAX_MASK_FEATHER_PX,
    MAX_TURBULENCE_OCTAVES, MAX_WATER_AMP_PX, MAX_WAVELENGTH_PX, MIN_LIGHT_RAYS_SAMPLES, MIN_LINE_BOIL_SCALE_PX,
    MIN_TURBULENCE_OCTAVES, MIN_WAVELENGTH_PX, effective_wave_wind_params, eval_camera_wind_at,
};
use photocraft_doc::{
    AnimFxCelShading, AnimFxLightRays, AnimFxMask, AnimFxWater, BevelStyle, Contour, DocId, Document, Effect, Fill, FxPaint,
    Glow, GlowSource, GlowTechnique, Layer, LayerAnimFx, LayerContent, LayerId, LayerMask, MAX_GROUP_DEPTH,
    MotionAnchorMode, Shadow, StrokeFx,
};
use photocraft_geom::{Affine, Rect, TILE_SIZE, TileCoord};
use photocraft_raster::{Surface, Tile};

use crate::adjust_gpu::{AdjustDispatch, AdjustGpuPass, AdjustMask, adjustment_supported, probe_r32f_lut};
use crate::health::DeviceHealth;
use crate::paging::{first_error, scoped_work};
use crate::plan::{Unsupported, mode_index, stroke_widths};
use crate::textures::{ChunkOut, Stats, Tex};

/// WGSL source for the GPU animation compositor passes.
pub const ANIM_GPU_SHADER: &str = include_str!("anim_gpu.wgsl");

/// Default VRAM budget (512 MiB) for cached layer, pixel-mask, and feathered motion-mask surfaces.
pub const DEFAULT_ANIM_GPU_CACHE_BYTES: u64 = 512 * 1024 * 1024;

/// Maximum nested isolated group depth supported by `AnimGpuRenderer`.
const MAX_ISOLATED_GROUP_DEPTH: usize = 8;

/// Maximum scratch pool entries retained between frames.
const MAX_SCRATCH_POOL: usize = 24;

// Compose uniform flags (must match `anim_gpu.wgsl`).
const CF_SOLID: u32 = 1;
const CF_HAS_SRC: u32 = 2;
const CF_HAS_AFFINE: u32 = 4;
const CF_HAS_MASK: u32 = 8;
const CF_MASK_TEX: u32 = 16;
const CF_MASK_LINKED: u32 = 32;
const CF_ATOP: u32 = 64;
const CF_HDR: u32 = 128;
const CF_PASSTHROUGH_MIX: u32 = 256;
const CF_BLIT_MASKED: u32 = 512;

// Style uniform bitflags (must match `anim_gpu.wgsl`).
const SF_HDR: u32 = 1;
const SF_SEED_FROM_R: u32 = 1;
const SF_CENTER_INVERT: u32 = 2;
const SF_PREMERGE: u32 = 4;
const SF_BLEND_INTERIOR: u32 = 8;
const SF_MUL_SHAPE_ALPHA: u32 = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum CachedTexRole {
    Content,
    PixelMask,
    MotionMask,
    FeatheredMask(u32),
    VectorCombinedMask,
    HybridBake(u64),
    StaticRun(u64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct SurfaceCacheKey {
    doc_id: DocId,
    surface_fp: u64,
    bounds: [i32; 4],
    role: CachedTexRole,
}

struct CachedSurface {
    tex: TexRect,
    bytes: u64,
    last_used: u64,
    pins: Vec<Weak<Tile>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct IncrementalTexKey {
    doc_id: DocId,
    layer_id: LayerId,
    role: CachedTexRole,
}

struct IncrementalTexEntry {
    tex: TexRect,
    format: PixelFormat,
    bounds: Rect,
    default_bits: Vec<u32>,
    bytes: u64,
    last_used: u64,
    tiles: HashMap<TileCoord, (usize, Weak<Tile>)>,
}

type ScratchEntry = (u32, u32, wgpu::TextureFormat, Tex);

struct PuppetPassOut {
    deformed: TexRect,
    mask: Option<MaskBinding>,
    returns: Vec<ScratchEntry>,
}

#[derive(Clone)]
struct TexRect {
    tex: Tex,
    origin: [i32; 2],
    size: [u32; 2],
    default_pixel: [f32; 4],
}

#[derive(Clone)]
struct MaskBinding {
    tex: Option<TexRect>,
    density: f32,
    default_val: f32,
    linked: bool,
}

struct LayerSource {
    solid: Option<[f32; 4]>,
    tex: Option<TexRect>,
    mask: Option<MaskBinding>,
    /// True when `layer.fill_opacity` was already baked into `tex` (hybrid LayerEffects bake).
    baked_fill_opacity: bool,
    /// Owned scratch textures that should be returned to the scratch pool after compositing.
    scratch_returns: Vec<ScratchEntry>,
}

type PreparedMotionMask = (u32, f32, u32, Option<TexRect>, Vec<ScratchEntry>);

struct RenderFrameCtx<'a> {
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
    doc: &'a Document,
    canvas: Rect,
    frame: usize,
    fps: f32,
    duration: usize,
    timeline_step: u32,
    hdr: bool,
    is_interactive_draft: bool,
    max_dim: u32,
    allow_ref_layers: bool,
    matte_depth: u8,
    pool_uniforms: bool,
}

/// Supported render-target and sampling formats probed from an adapter for [`AnimGpuRenderer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AnimGpuFormats {
    /// Accumulator format (`Rgba16Float`, `Rgba32Float`, or `Rgba8Unorm`).
    pub acc: wgpu::TextureFormat,
    /// Single-channel effect/blur map format (`R16Float` or `R8Unorm`).
    pub map: wgpu::TextureFormat,
    /// Whether `Rgba16Float` can be bound as a sampled texture (required for U16/F32 layers).
    pub supports_rgba16f_sample: bool,
    /// Whether 4096-wide `R32Float` LUT textures can be bound (required for LUT-backed adjustments).
    pub supports_r32f_lut: bool,
}

impl AnimGpuFormats {
    /// Pure capability selection helper used by [`AnimGpuRenderer::preferred_formats`] and unit tests.
    fn choose(
        acc_ok: impl Fn(wgpu::TextureFormat) -> bool,
        map_ok: impl Fn(wgpu::TextureFormat) -> bool,
        supports_rgba16f_sample: bool,
        supports_r32f_lut: bool,
    ) -> Option<Self> {
        let acc = [
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureFormat::Rgba32Float,
            wgpu::TextureFormat::Rgba8Unorm,
        ]
        .into_iter()
        .find(|&f| acc_ok(f))?;
        let map = [wgpu::TextureFormat::R16Float, wgpu::TextureFormat::R8Unorm]
            .into_iter()
            .find(|&f| map_ok(f))?;
        Some(Self { acc, map, supports_rgba16f_sample, supports_r32f_lut })
    }
}

struct Pipelines {
    puppet_bgl: wgpu::BindGroupLayout,
    blur_bgl: wgpu::BindGroupLayout,
    drift_bgl: wgpu::BindGroupLayout,
    mask_combine_bgl: wgpu::BindGroupLayout,
    motion_bgl: wgpu::BindGroupLayout,
    cel_bgl: wgpu::BindGroupLayout,
    water_bgl: wgpu::BindGroupLayout,
    emit_bgl: wgpu::BindGroupLayout,
    rays_bgl: wgpu::BindGroupLayout,
    compose_bgl: wgpu::BindGroupLayout,
    style_bgl: wgpu::BindGroupLayout,
    puppet_rgba: wgpu::RenderPipeline,
    puppet_mask_r8: wgpu::RenderPipeline,
    puppet_mask_r16f: Option<wgpu::RenderPipeline>,
    blur_r8: wgpu::RenderPipeline,
    blur_r16f: Option<wgpu::RenderPipeline>,
    blur_alpha: wgpu::RenderPipeline,
    anim_drift: wgpu::RenderPipeline,
    anim_mask_combine: wgpu::RenderPipeline,
    anim_motion: wgpu::RenderPipeline,
    anim_cel: wgpu::RenderPipeline,
    anim_water: wgpu::RenderPipeline,
    anim_emit: wgpu::RenderPipeline,
    anim_rays: wgpu::RenderPipeline,
    compose: wgpu::RenderPipeline,
    style_jfa_seed: wgpu::RenderPipeline,
    style_jfa_step: wgpu::RenderPipeline,
    style_extract_alpha_r8: wgpu::RenderPipeline,
    style_extract_alpha_r16f: Option<wgpu::RenderPipeline>,
    style_apply: wgpu::RenderPipeline,
    track_matte_mix: wgpu::RenderPipeline,
}

/// Self-contained wgpu animation compositor for LayerPuppet, LayerAnimFx, and LayerMotion.
pub struct AnimGpuRenderer {
    pipes: Pipelines,
    adjust_pass: AdjustGpuPass,
    formats: AnimGpuFormats,
    dummy_rgba: Tex,
    dummy_r: Tex,
    surface_cache: HashMap<SurfaceCacheKey, CachedSurface>,
    incremental_cache: HashMap<IncrementalTexKey, IncrementalTexEntry>,
    cache_bytes: u64,
    cache_budget: u64,
    tick: u64,
    acc_size: [u32; 2],
    acc_pool: Vec<Tex>,
    scratch_pool: Vec<ScratchEntry>,
    uniform_pool: HashMap<u64, Vec<wgpu::Buffer>>,
    uniform_in_flight: Vec<(u64, wgpu::Buffer)>,
    warmed_up: bool,
    health: Option<DeviceHealth>,
}

impl AnimGpuRenderer {
    /// Probes `adapter` for the highest-precision render-target and map formats supported by
    /// [`AnimGpuRenderer`]. Returns `None` if even `Rgba8Unorm` + `R8Unorm` are unavailable.
    pub fn preferred_formats(adapter: &wgpu::Adapter) -> Option<AnimGpuFormats> {
        let acc_req = wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST;
        let map_req = wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST;
        let supports_rgba16f_sample = adapter
            .get_texture_format_features(wgpu::TextureFormat::Rgba16Float)
            .allowed_usages
            .contains(wgpu::TextureUsages::TEXTURE_BINDING);
        let max_dim = adapter.limits().max_texture_dimension_2d;
        let supports_r32f_lut = probe_r32f_lut(adapter, max_dim);
        AnimGpuFormats::choose(
            |f| adapter.get_texture_format_features(f).allowed_usages.contains(acc_req),
            |f| adapter.get_texture_format_features(f).allowed_usages.contains(map_req),
            supports_rgba16f_sample,
            supports_r32f_lut,
        )
    }

    /// Returns the probed format bundle this renderer was created with.
    #[allow(dead_code)]
    pub(crate) fn formats(&self) -> AnimGpuFormats {
        self.formats
    }

    /// Returns `true` when `doc` should route through [`AnimGpuRenderer`] (active Anim FX,
    /// Layer Motion, Puppet Warp, or a timeline document containing styled frame-by-frame video).
    pub fn uses_anim_gpu(doc: &Document) -> bool {
        uses_anim_gpu(doc)
    }

    /// Checks whether `doc` can be composited on GPU by [`AnimGpuRenderer`] on a device whose
    /// maximum 2D texture side is `max_dim`.
    pub fn supports(doc: &Document, max_dim: u32) -> Result<(), Unsupported> {
        let frame = doc.timeline.as_ref().map_or(0, |t| t.current);
        validate_document(doc, frame, max_dim, max_dim >= 4096, true)
    }

    /// Checks whether `doc` is supported on a renderer configured with `formats`.
    pub fn supports_with_formats(doc: &Document, max_dim: u32, formats: AnimGpuFormats) -> Result<(), Unsupported> {
        let frame = doc.timeline.as_ref().map_or(0, |t| t.current);
        validate_document_with_formats(doc, frame, max_dim, formats, true)
    }

    /// Creates a new [`AnimGpuRenderer`] for `device` using probed `formats`.
    /// Wrapped in `first_error` so shader/pipeline failures return `Err`.
    pub fn new(device: &wgpu::Device, formats: AnimGpuFormats) -> Result<Self, Unsupported> {
        let (renderer, error) = first_error(device, || Self::build(device, formats));
        match error {
            Some(e) => Err(Unsupported(format!("couldn't build anim-gpu pipelines: {e}"))),
            None => Ok(renderer),
        }
    }

    /// Sets the VRAM budget (in bytes, clamped to at least 64 MiB) for cached surfaces and
    /// immediately evicts excess entries.
    pub fn set_cache_budget(&mut self, bytes: u64) {
        self.cache_budget = bytes.max(64 << 20);
        self.tick = self.tick.saturating_add(1);
        self.evict_cache_for(0);
    }

    /// Attaches a shared [`DeviceHealth`] watcher so device loss/errors abort cleanly.
    pub fn set_health(&mut self, health: DeviceHealth) {
        self.health = Some(health);
    }

    /// Drops every cached VRAM surface owned by `doc`.
    pub fn forget_doc(&mut self, doc: DocId) {
        self.retain_docs(|d| d != doc);
    }

    /// Retains only cached VRAM surfaces for documents where `keep(doc_id)` returns `true`.
    pub fn retain_docs(&mut self, keep: impl Fn(DocId) -> bool) {
        self.surface_cache.retain(|k, _| keep(k.doc_id));
        self.incremental_cache.retain(|k, _| keep(k.doc_id));
        self.recompute_cache_bytes();
    }

    /// Releases all cached surfaces, accumulator slots, and scratch textures immediately.
    pub fn clear_caches(&mut self) {
        self.surface_cache.clear();
        self.incremental_cache.clear();
        self.adjust_pass.clear_caches();
        self.cache_bytes = 0;
        self.acc_pool.clear();
        self.acc_size = [0, 0];
        self.scratch_pool.clear();
        self.uniform_pool.clear();
        self.uniform_in_flight.clear();
    }

    /// Composites `doc` at its current timeline frame on GPU and hands the finished document-sized
    /// straight-alpha `acc_format` texture as a single [`ChunkOut`] to `sink`.
    pub fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        doc: &Document,
        sink: impl FnMut(&mut wgpu::CommandEncoder, ChunkOut<'_>),
    ) -> Result<Stats, Unsupported> {
        self.render_with_draft(device, queue, doc, false, sink)
    }

    /// Composites `doc` at its current timeline frame on GPU, forwarding `is_interactive_draft` so
    /// live slider/gizmo drags skip hybrid-bake cache writes without polluting `surface_cache`.
    pub fn render_with_draft(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        doc: &Document,
        is_interactive_draft: bool,
        sink: impl FnMut(&mut wgpu::CommandEncoder, ChunkOut<'_>),
    ) -> Result<Stats, Unsupported> {
        let frame = doc.timeline.as_ref().map_or(0, |t| t.current);
        self.render_frame_with_draft(device, queue, doc, frame, is_interactive_draft, sink)
    }

    /// Composites `doc` at an explicit `frame` on GPU without mutating `doc.timeline.current`.
    pub fn render_frame_with_draft(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        doc: &Document,
        frame: usize,
        is_interactive_draft: bool,
        mut sink: impl FnMut(&mut wgpu::CommandEncoder, ChunkOut<'_>),
    ) -> Result<Stats, Unsupported> {
        if let Some(f) = self.health.as_ref().and_then(DeviceHealth::fault) {
            return Err(Unsupported(f.to_string()));
        }
        let max_dim = device.limits().max_texture_dimension_2d;
        validate_document_with_formats(doc, frame, max_dim, self.formats, false)?;

        let result = scoped_work(device, self.health.clone(), || {
            self.render_inner(device, queue, doc, frame, max_dim, is_interactive_draft, &mut sink)
        });
        if result.is_err() {
            self.clear_caches();
        }
        result
    }

    /// GPU-to-GPU handoff: composites `doc` at `frame` over `dst_rect` directly onto the caller's
    /// `encoder` (zero `queue.submit`, zero CPU readback, zero PCIe upload) and returns the
    /// straight-alpha `acc_format` texture. Caller must recycle it via [`Self::release_handoff_tex`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn render_region_into_encoder(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        doc: &Document,
        frame: usize,
        dst_rect: Rect,
        is_interactive_draft: bool,
    ) -> Result<Tex, Unsupported> {
        if let Some(f) = self.health.as_ref().and_then(DeviceHealth::fault) {
            return Err(Unsupported(f.to_string()));
        }
        let max_dim = device.limits().max_texture_dimension_2d;
        if dst_rect.is_empty() || dst_rect.width() > max_dim || dst_rect.height() > max_dim {
            return Err(Unsupported(format!(
                "anim-gpu handoff: invalid dst_rect {}x{} (max {max_dim})",
                dst_rect.width(),
                dst_rect.height()
            )));
        }
        validate_document_with_formats(doc, frame, max_dim, self.formats, false)?;

        self.tick = self.tick.saturating_add(1);
        let tl = doc.timeline.as_ref();
        let fps = tl.map_or(24.0, |t| if t.fps.is_finite() && t.fps > 0.0 { t.fps } else { 24.0 });
        let duration = tl.map_or(24, |t| t.duration.max(1));
        let timeline_step = tl.map_or(1, |t| t.step.max(1));
        let rctx = RenderFrameCtx {
            device,
            queue,
            doc,
            canvas: doc.bounds(),
            frame,
            fps,
            duration,
            timeline_step,
            hdr: doc.depth == SampleType::F32,
            is_interactive_draft,
            max_dim,
            allow_ref_layers: true,
            matte_depth: 0,
            pool_uniforms: false,
        };
        let mut stats = Stats { chunks: 1, ..Stats::default() };
        let root_acc = self.acquire_cleared_acc(device, encoder, [dst_rect.width(), dst_rect.height()]);
        let finished = self.render_stack(&rctx, encoder, &doc.layers, root_acc, dst_rect, Affine::IDENTITY, true, &mut stats)?;
        self.trim_scratch_pool();
        Ok(finished)
    }

    /// Recycles a texture returned by [`Self::render_region_into_encoder`] into the internal pool.
    pub(crate) fn release_handoff_tex(&mut self, tex: Tex) {
        self.release_acc(tex);
    }

    fn build(device: &wgpu::Device, formats: AnimGpuFormats) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pc_anim_gpu"),
            source: wgpu::ShaderSource::Wgsl(ANIM_GPU_SHADER.into()),
        });
        let pipes = build_pipelines(device, &module, formats);
        let adjust_pass = AdjustGpuPass::new(device, formats.acc, formats.supports_r32f_lut);
        let dummy_rgba = Tex::new(
            device,
            "pc_anim_dummy_rgba",
            1,
            1,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        );
        let dummy_r = Tex::new(
            device,
            "pc_anim_dummy_r",
            1,
            1,
            wgpu::TextureFormat::R8Unorm,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        );
        Self {
            pipes,
            adjust_pass,
            formats,
            dummy_rgba,
            dummy_r,
            surface_cache: HashMap::new(),
            incremental_cache: HashMap::new(),
            cache_bytes: 0,
            cache_budget: DEFAULT_ANIM_GPU_CACHE_BYTES,
            tick: 0,
            acc_size: [0, 0],
            acc_pool: Vec::new(),
            scratch_pool: Vec::new(),
            uniform_pool: HashMap::new(),
            uniform_in_flight: Vec::new(),
            warmed_up: false,
            health: None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_inner(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        doc: &Document,
        frame: usize,
        max_dim: u32,
        is_interactive_draft: bool,
        sink: &mut impl FnMut(&mut wgpu::CommandEncoder, ChunkOut<'_>),
    ) -> Result<Stats, Unsupported> {
        if !self.warmed_up {
            // Land the first submission after device creation on an empty command buffer so
            // Linux AMD RADV does not drop the first rendered frame.
            queue.submit(std::iter::empty::<wgpu::CommandBuffer>());
            self.warmed_up = true;
        }
        self.recycle_uniform_bufs();
        self.tick = self.tick.saturating_add(1);
        let doc_size = [doc.size.width, doc.size.height];
        if self.acc_size != doc_size {
            self.acc_pool.clear();
            self.acc_size = doc_size;
        }
        let tl = doc.timeline.as_ref();
        let fps = tl.map_or(24.0, |t| if t.fps.is_finite() && t.fps > 0.0 { t.fps } else { 24.0 });
        let duration = tl.map_or(24, |t| t.duration.max(1));
        let timeline_step = tl.map_or(1, |t| t.step.max(1));
        let rctx = RenderFrameCtx {
            device,
            queue,
            doc,
            canvas: doc.bounds(),
            frame,
            fps,
            duration,
            timeline_step,
            hdr: doc.depth == SampleType::F32,
            is_interactive_draft,
            max_dim,
            allow_ref_layers: true,
            matte_depth: 0,
            pool_uniforms: true,
        };

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("pc_anim_gpu") });
        let mut stats = Stats { chunks: 1, ..Stats::default() };

        let root_acc = self.acquire_cleared_acc(device, &mut encoder, doc_size);
        let finished = self.render_stack(&rctx, &mut encoder, &doc.layers, root_acc, rctx.canvas, Affine::IDENTITY, true, &mut stats)?;

        sink(&mut encoder, ChunkOut { rect: rctx.canvas, texture: &finished.texture, view: &finished.view });
        queue.submit([encoder.finish()]);
        self.recycle_uniform_bufs();
        self.release_acc(finished);
        self.trim_scratch_pool();
        Ok(stats)
    }

    fn acquire_uniform_buf(&mut self, rctx: &RenderFrameCtx<'_>, label: &str, bytes: &[u8]) -> wgpu::Buffer {
        if !rctx.pool_uniforms {
            return make_mapped_buf(rctx.device, label, bytes, wgpu::BufferUsages::UNIFORM);
        }
        let padded = (bytes.len() as u64).next_multiple_of(16).max(16);
        let buf = self.uniform_pool.get_mut(&padded).and_then(Vec::pop).unwrap_or_else(|| {
            rctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: padded,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        rctx.queue.write_buffer(&buf, 0, bytes);
        self.uniform_in_flight.push((padded, buf.clone()));
        buf
    }

    fn recycle_uniform_bufs(&mut self) {
        for (bucket, buf) in self.uniform_in_flight.drain(..) {
            let list = self.uniform_pool.entry(bucket).or_default();
            if list.len() < 64 {
                list.push(buf);
            }
        }
    }

    // ---- Pool & Cache Management -----------------------------------------------------------

    fn acquire_acc(&mut self, device: &wgpu::Device, size: [u32; 2]) -> Tex {
        let size = [size[0].max(1), size[1].max(1)];
        if size == self.acc_size
            && let Some(t) = self.acc_pool.pop()
        {
            return t;
        }
        if size != self.acc_size {
            return self.acquire_scratch(device, size[0], size[1], self.formats.acc);
        }
        Tex::new(
            device,
            "pc_anim_acc",
            size[0],
            size[1],
            self.formats.acc,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
        )
    }

    fn acquire_cleared_acc(&mut self, device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder, size: [u32; 2]) -> Tex {
        let tex = self.acquire_acc(device, size);
        clear_target(encoder, &tex.view, wgpu::Color::TRANSPARENT);
        tex
    }

    fn release_acc(&mut self, tex: Tex) {
        let sz = tex.texture.size();
        if [sz.width, sz.height] == self.acc_size && self.acc_pool.len() < 16 {
            self.acc_pool.push(tex);
        } else {
            self.release_scratch(sz.width, sz.height, self.formats.acc, tex);
        }
    }

    fn acquire_scratch(&mut self, device: &wgpu::Device, w: u32, h: u32, format: wgpu::TextureFormat) -> Tex {
        let (w, h) = (w.max(1), h.max(1));
        if let Some(pos) = self.scratch_pool.iter().position(|(sw, sh, sf, _)| *sw == w && *sh == h && *sf == format) {
            return self.scratch_pool.swap_remove(pos).3;
        }
        Tex::new(
            device,
            "pc_anim_scratch",
            w,
            h,
            format,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
        )
    }

    fn release_scratch(&mut self, w: u32, h: u32, format: wgpu::TextureFormat, tex: Tex) {
        if self.scratch_pool.len() < MAX_SCRATCH_POOL {
            self.scratch_pool.push((w.max(1), h.max(1), format, tex));
        }
    }

    fn trim_scratch_pool(&mut self) {
        while self.scratch_pool.len() > MAX_SCRATCH_POOL {
            self.scratch_pool.remove(0);
        }
    }

    fn recompute_cache_bytes(&mut self) {
        let s_bytes: u64 = self.surface_cache.values().map(|e| e.bytes).sum();
        let i_bytes: u64 = self.incremental_cache.values().map(|e| e.bytes).sum();
        self.cache_bytes = s_bytes.saturating_add(i_bytes);
    }

    fn evict_cache_for(&mut self, incoming: u64) {
        let now_tick = self.tick;
        while self.cache_bytes.saturating_add(incoming) > self.cache_budget {
            let s_victim = self
                .surface_cache
                .iter()
                .filter(|(_, e)| e.last_used < now_tick)
                .min_by_key(|(_, e)| e.last_used)
                .map(|(&k, e)| (k, e.last_used));
            let i_victim = self
                .incremental_cache
                .iter()
                .filter(|(_, e)| e.last_used < now_tick)
                .min_by_key(|(_, e)| e.last_used)
                .map(|(&k, e)| (k, e.last_used));
            match (s_victim, i_victim) {
                (Some((sk, st)), Some((ik, it))) => {
                    if st <= it {
                        if let Some(removed) = self.surface_cache.remove(&sk) {
                            self.cache_bytes = self.cache_bytes.saturating_sub(removed.bytes);
                        }
                    } else if let Some(removed) = self.incremental_cache.remove(&ik) {
                        self.cache_bytes = self.cache_bytes.saturating_sub(removed.bytes);
                    }
                }
                (Some((sk, _)), None) => {
                    if let Some(removed) = self.surface_cache.remove(&sk) {
                        self.cache_bytes = self.cache_bytes.saturating_sub(removed.bytes);
                    }
                }
                (None, Some((ik, _))) => {
                    if let Some(removed) = self.incremental_cache.remove(&ik) {
                        self.cache_bytes = self.cache_bytes.saturating_sub(removed.bytes);
                    }
                }
                (None, None) => break,
            }
        }
    }

    fn cache_lookup(&mut self, key: SurfaceCacheKey) -> Option<TexRect> {
        let alive = self.surface_cache.get(&key).is_some_and(|e| e.pins.iter().all(|w| w.strong_count() > 0));
        if !alive {
            if let Some(stale) = self.surface_cache.remove(&key) {
                self.cache_bytes = self.cache_bytes.saturating_sub(stale.bytes);
            }
            return None;
        }
        if let Some(entry) = self.surface_cache.get_mut(&key) {
            entry.last_used = self.tick;
            return Some(entry.tex.clone());
        }
        None
    }

    fn cache_insert(&mut self, key: SurfaceCacheKey, tex: TexRect, bytes: u64, pins: Vec<Weak<Tile>>) {
        if bytes > self.cache_budget {
            return;
        }
        if let Some(prev) = self.surface_cache.remove(&key) {
            self.cache_bytes = self.cache_bytes.saturating_sub(prev.bytes);
        }
        self.evict_cache_for(bytes);
        if self.cache_bytes.saturating_add(bytes) <= self.cache_budget {
            self.cache_bytes = self.cache_bytes.saturating_add(bytes);
            self.surface_cache.insert(key, CachedSurface { tex, bytes, last_used: self.tick, pins });
        }
    }

    /// Incrementally patches only changed/added/removed 256×256 COW tiles for RGBA8 content
    /// or unfeathered GRAY8 mask surfaces, eliminating full-layer re-uploads during brush strokes.
    #[allow(clippy::too_many_arguments)]
    fn upload_incremental_u8_surface(
        &mut self,
        rctx: &RenderFrameCtx<'_>,
        layer_id: LayerId,
        role: CachedTexRole,
        surf: &Surface,
        bounds: Rect,
        stats: &mut Stats,
    ) -> Result<TexRect, Unsupported> {
        let fmt = surf.format();
        let is_rgba8 = fmt == PixelFormat::RGBA8;
        let bpp = if is_rgba8 { 4u32 } else { 1u32 };
        let default_bits: Vec<u32> = surf.default_pixel().iter().map(|v| v.to_bits()).collect();
        let inc_key = IncrementalTexKey { doc_id: rctx.doc.id, layer_id, role };

        let slot_matches = self
            .incremental_cache
            .get(&inc_key)
            .is_some_and(|e| e.bounds == bounds && e.format == fmt && e.default_bits == default_bits);

        if slot_matches && let Some(entry) = self.incremental_cache.get_mut(&inc_key) {
            entry.last_used = self.tick;
            let def_rgba = if is_rgba8 {
                surface_default_rgba(surf).map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8)
            } else {
                let d = (surf.default_pixel().first().copied().unwrap_or(1.0).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                [d, 0, 0, 0]
            };
            patch_dirty_u8_tiles(rctx.queue, surf, bounds, bpp, def_rgba, &entry.tex.tex.texture, &mut entry.tiles, stats);
            return Ok(entry.tex.clone());
        }

        let (tex_fmt, bytes, default_pixel) = if is_rgba8 {
            let (f, b, dp, _) = encode_content_surface(surf, bounds, self.formats.supports_rgba16f_sample)?;
            (f, b, dp)
        } else {
            let (f, b, dv, _) = encode_mask_surface(surf, bounds, false)?;
            (f, b, [dv, 0.0, 0.0, 1.0])
        };
        let label = if is_rgba8 { "pc_anim_layer_inc" } else { "pc_anim_mask_inc" };
        let tex = upload_2d_texture(rctx.device, rctx.queue, label, [bounds.width(), bounds.height()], tex_fmt, &bytes, bpp);
        let tex_bytes = u64::from(bounds.width()) * u64::from(bounds.height()) * u64::from(bpp);
        stats.tiles_uploaded = stats.tiles_uploaded.saturating_add(surf.tile_count().max(1));
        stats.bytes_uploaded = stats.bytes_uploaded.saturating_add(tex_bytes as usize);

        let tr = TexRect { tex, origin: [bounds.x0, bounds.y0], size: [bounds.width(), bounds.height()], default_pixel };
        let mut tiles = HashMap::new();
        for coord in bounds.tiles() {
            if let Some(t) = surf.tile(coord) {
                tiles.insert(coord, (Arc::as_ptr(t) as usize, Arc::downgrade(t)));
            }
        }
        if let Some(prev) = self.incremental_cache.remove(&inc_key) {
            self.cache_bytes = self.cache_bytes.saturating_sub(prev.bytes);
        }
        if tex_bytes <= self.cache_budget {
            self.evict_cache_for(tex_bytes);
            if self.cache_bytes.saturating_add(tex_bytes) <= self.cache_budget {
                self.cache_bytes = self.cache_bytes.saturating_add(tex_bytes);
                self.incremental_cache.insert(
                    inc_key,
                    IncrementalTexEntry {
                        tex: tr.clone(),
                        format: fmt,
                        bounds,
                        default_bits,
                        bytes: tex_bytes,
                        last_used: self.tick,
                        tiles,
                    },
                );
            }
        }
        Ok(tr)
    }

    fn upload_content_surface(
        &mut self,
        rctx: &RenderFrameCtx<'_>,
        layer_id: Option<LayerId>,
        surf: &Surface,
        stats: &mut Stats,
    ) -> Result<Option<TexRect>, Unsupported> {
        let bounds = photocraft_compose::bounds::content_bounds(surf);
        if bounds.is_empty() {
            return Ok(None);
        }
        if bounds.width() > rctx.max_dim || bounds.height() > rctx.max_dim {
            return Err(Unsupported(format!("anim-gpu: layer surface {}x{} exceeds max texture side {}", bounds.width(), bounds.height(), rctx.max_dim)));
        }
        if let Some(lid) = layer_id
            && surf.format() == PixelFormat::RGBA8
            && surf.tiles().all(|(_, t)| t.scratch_health().is_ok())
        {
            let tr = self.upload_incremental_u8_surface(rctx, lid, CachedTexRole::Content, surf, bounds, stats)?;
            return Ok(Some(tr));
        }

        let (surface_fp, pins, readable) = surface_fingerprint_and_pins(surf);
        let key = SurfaceCacheKey {
            doc_id: rctx.doc.id,
            surface_fp,
            bounds: [bounds.x0, bounds.y0, bounds.x1, bounds.y1],
            role: CachedTexRole::Content,
        };
        if readable && let Some(hit) = self.cache_lookup(key) {
            return Ok(Some(hit));
        }

        let (format, bytes, default_pixel, bpp) = encode_content_surface(surf, bounds, self.formats.supports_rgba16f_sample)?;
        let tex = upload_2d_texture(rctx.device, rctx.queue, "pc_anim_layer", [bounds.width(), bounds.height()], format, &bytes, bpp);
        let tex_bytes = u64::from(bounds.width()) * u64::from(bounds.height()) * u64::from(bpp);
        stats.tiles_uploaded = stats.tiles_uploaded.saturating_add(surf.tile_count().max(1));
        stats.bytes_uploaded = stats.bytes_uploaded.saturating_add(tex_bytes as usize);
        let tr = TexRect { tex, origin: [bounds.x0, bounds.y0], size: [bounds.width(), bounds.height()], default_pixel };
        if readable {
            self.cache_insert(key, tr.clone(), tex_bytes, pins);
        }
        Ok(Some(tr))
    }

    #[allow(clippy::too_many_arguments)]
    fn upload_mask_surface(
        &mut self,
        rctx: &RenderFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        layer_id: Option<LayerId>,
        surf: &Surface,
        role: CachedTexRole,
        feather_radius: f32,
        stats: &mut Stats,
    ) -> Result<Option<TexRect>, Unsupported> {
        let raw_bounds = photocraft_compose::bounds::content_bounds(surf);
        if raw_bounds.is_empty() {
            return Ok(None);
        }
        let do_blur = feather_radius.is_finite() && feather_radius > 0.25;
        let pad = if do_blur { (feather_radius * 0.5 * 3.0).ceil().clamp(1.0, 96.0) as i32 } else { 0 };
        let bounds = if pad > 0 { raw_bounds.inflate(pad) } else { raw_bounds };
        if bounds.width() > rctx.max_dim || bounds.height() > rctx.max_dim {
            return Err(Unsupported(format!("anim-gpu: mask surface {}x{} exceeds max texture side {}", bounds.width(), bounds.height(), rctx.max_dim)));
        }
        if !do_blur
            && let Some(lid) = layer_id
            && surf.format() == PixelFormat::GRAY8
            && surf.tiles().all(|(_, t)| t.scratch_health().is_ok())
        {
            let tr = self.upload_incremental_u8_surface(rctx, lid, role, surf, bounds, stats)?;
            return Ok(Some(tr));
        }

        let (surface_fp, pins, readable) = surface_fingerprint_and_pins(surf);
        let eff_role = if do_blur { CachedTexRole::FeatheredMask(feather_radius.to_bits()) } else { role };
        let key = SurfaceCacheKey {
            doc_id: rctx.doc.id,
            surface_fp,
            bounds: [bounds.x0, bounds.y0, bounds.x1, bounds.y1],
            role: eff_role,
        };
        if readable && let Some(hit) = self.cache_lookup(key) {
            return Ok(Some(hit));
        }

        let allow_r16f = self.formats.map == wgpu::TextureFormat::R16Float && role != CachedTexRole::VectorCombinedMask;
        let (format, bytes, default_val, bpp) = encode_mask_surface(surf, bounds, allow_r16f)?;
        let uploaded = upload_2d_texture(rctx.device, rctx.queue, "pc_anim_mask", [bounds.width(), bounds.height()], format, &bytes, bpp);
        let tex_bytes = u64::from(bounds.width()) * u64::from(bounds.height()) * u64::from(bpp);
        stats.tiles_uploaded = stats.tiles_uploaded.saturating_add(surf.tile_count().max(1));
        stats.bytes_uploaded = stats.bytes_uploaded.saturating_add(tex_bytes as usize);

        let final_tex = if do_blur {
            self.run_blur_gpu(rctx, encoder, &uploaded.view, bounds.width(), bounds.height(), format, false, feather_radius, false, stats)
        } else {
            uploaded
        };
        let tr = TexRect {
            tex: final_tex,
            origin: [bounds.x0, bounds.y0],
            size: [bounds.width(), bounds.height()],
            default_pixel: [default_val, 0.0, 0.0, 1.0],
        };
        if readable {
            self.cache_insert(key, tr.clone(), tex_bytes, pins);
        }
        Ok(Some(tr))
    }

    // ---- Pass 2: GPU Separable 1D Gaussian Blur --------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn run_blur_gpu(
        &mut self,
        rctx: &RenderFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        src_view: &wgpu::TextureView,
        w: u32,
        h: u32,
        out_format: wgpu::TextureFormat,
        src_is_alpha: bool,
        radius: f32,
        use_scratch: bool,
        stats: &mut Stats,
    ) -> Tex {
        if radius > 8.0 && w >= 256 && h >= 256 {
            let factor: u32 = if radius > 20.0 && w >= 512 && h >= 512 { 4 } else { 2 };
            let dw = w.div_ceil(factor).max(1);
            let dh = h.div_ceil(factor).max(1);
            let down = self.acquire_scratch(rctx.device, dw, dh, out_format);
            self.dispatch_blur_pass(rctx, encoder, src_view, &down.view, (w, h), (dw, dh), (0, 0), factor as i32, 1, &[], out_format, src_is_alpha, stats);
            let blurred_small = self.run_blur_full_res(rctx, encoder, &down.view, dw, dh, out_format, false, radius / factor as f32, true, stats);
            self.release_scratch(dw, dh, out_format, down);
            let up = if use_scratch {
                self.acquire_scratch(rctx.device, w, h, out_format)
            } else {
                Tex::new(
                    rctx.device,
                    "pc_anim_blur_up",
                    w,
                    h,
                    out_format,
                    wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                )
            };
            self.dispatch_blur_pass(rctx, encoder, &blurred_small.view, &up.view, (dw, dh), (w, h), (0, 0), 0, 2, &[], out_format, false, stats);
            self.release_scratch(dw, dh, out_format, blurred_small);
            return up;
        }
        self.run_blur_full_res(rctx, encoder, src_view, w, h, out_format, src_is_alpha, radius, use_scratch, stats)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_blur_full_res(
        &mut self,
        rctx: &RenderFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        src_view: &wgpu::TextureView,
        w: u32,
        h: u32,
        out_format: wgpu::TextureFormat,
        src_is_alpha: bool,
        radius: f32,
        use_scratch: bool,
        stats: &mut Stats,
    ) -> Tex {
        let weights = build_gaussian_half_kernel(radius);
        let rad = (weights.len().saturating_sub(1)).min(64) as i32;
        let tmp = self.acquire_scratch(rctx.device, w, h, out_format);
        self.dispatch_blur_pass(rctx, encoder, src_view, &tmp.view, (w, h), (w, h), (1, 0), rad, 0, &weights, out_format, src_is_alpha, stats);
        let dst = if use_scratch {
            self.acquire_scratch(rctx.device, w, h, out_format)
        } else {
            Tex::new(
                rctx.device,
                "pc_anim_blur_out",
                w,
                h,
                out_format,
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            )
        };
        self.dispatch_blur_pass(rctx, encoder, &tmp.view, &dst.view, (w, h), (w, h), (0, 1), rad, 0, &weights, out_format, false, stats);
        self.release_scratch(w, h, out_format, tmp);
        dst
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_blur_pass(
        &mut self,
        rctx: &RenderFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        src_view: &wgpu::TextureView,
        dst_view: &wgpu::TextureView,
        src_sz: (u32, u32),
        dst_sz: (u32, u32),
        dir: (i32, i32),
        rad_or_factor: i32,
        mode: i32,
        weights: &[f32],
        out_format: wgpu::TextureFormat,
        src_is_alpha: bool,
        stats: &mut Stats,
    ) {
        let mut bytes = Vec::with_capacity(304);
        write_i32s(&mut bytes, &[dir.0, dir.1, rad_or_factor, src_sz.0 as i32, src_sz.1 as i32, dst_sz.0 as i32, dst_sz.1 as i32, mode]);
        let mut w_arr = [0.0f32; 68];
        for (dst, &src) in w_arr.iter_mut().zip(weights.iter()) {
            *dst = src;
        }
        write_f32s(&mut bytes, &w_arr);
        let ubuf = self.acquire_uniform_buf(rctx, "pc_anim_blur_u", &bytes);
        let bg = rctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pc_anim_blur_bg"),
            layout: &self.pipes.blur_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(src_view) },
                wgpu::BindGroupEntry { binding: 4, resource: ubuf.as_entire_binding() },
            ],
        });
        let pipe = if src_is_alpha {
            &self.pipes.blur_alpha
        } else if out_format == wgpu::TextureFormat::R8Unorm {
            &self.pipes.blur_r8
        } else {
            self.pipes.blur_r16f.as_ref().unwrap_or(&self.pipes.blur_r8)
        };
        draw_fullscreen(encoder, dst_view, pipe, &bg, "pc_anim_blur");
        stats.passes += 1;
    }

    // ---- Pass 1: GPU Puppet Warp -----------------------------------------------------------

    fn run_puppet_pass(
        &mut self,
        rctx: &RenderFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        layer: &Layer,
        rest_tex: &TexRect,
        linked_mask: Option<&LayerMask>,
        stats: &mut Stats,
    ) -> Result<Option<PuppetPassOut>, Unsupported> {
        let Some(solved) = solve_puppet_mesh_at(layer, rctx.frame) else {
            return Ok(None);
        };
        let Some(dst_rect) = deformed_mesh_rect(&solved.deformed_verts, rctx.max_dim) else {
            return Ok(None);
        };
        let (dw, dh) = (dst_rect.width(), dst_rect.height());
        let vbytes = build_puppet_vertices(&solved, rest_tex.origin, rest_tex.size);
        let vert_count = (vbytes.len() / 16) as u32;
        if vert_count == 0 {
            return Ok(None);
        }
        let vbuf = make_vertex_buf(rctx.device, "pc_anim_puppet_vb", &vbytes);

        let mut u_bytes = Vec::with_capacity(48);
        write_f32s(
            &mut u_bytes,
            &[
                dst_rect.x0 as f32,
                dst_rect.y0 as f32,
                dw as f32,
                dh as f32,
                rest_tex.size[0] as f32,
                rest_tex.size[1] as f32,
                1.0,
                0.0,
                rest_tex.default_pixel[0],
                rest_tex.default_pixel[1],
                rest_tex.default_pixel[2],
                rest_tex.default_pixel[3],
            ],
        );
        let ubuf = self.acquire_uniform_buf(rctx, "pc_anim_puppet_u", &u_bytes);
        let bg = rctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pc_anim_puppet_bg"),
            layout: &self.pipes.puppet_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&rest_tex.tex.view) },
                wgpu::BindGroupEntry { binding: 3, resource: ubuf.as_entire_binding() },
            ],
        });
        let dst_tex = self.acquire_scratch(rctx.device, dw, dh, self.formats.acc);
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("pc_anim_puppet"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &dst_tex.view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.pipes.puppet_rgba);
            pass.set_bind_group(0, &bg, &[]);
            pass.set_vertex_buffer(0, vbuf.slice(..));
            pass.draw(0..vert_count, 0..1);
        }
        stats.passes += 1;

        let mut returns = vec![(dw, dh, self.formats.acc, dst_tex.clone())];
        let deformed_tr = TexRect {
            tex: dst_tex,
            origin: [dst_rect.x0, dst_rect.y0],
            size: [dw, dh],
            default_pixel: [0.0; 4],
        };
        let warped_mask = match linked_mask {
            Some(m) => {
                let (mb, m_ret) = self.run_puppet_mask_pass(rctx, encoder, layer.id, &solved, dst_rect, &vbuf, vert_count, m, stats)?;
                returns.push(m_ret);
                Some(mb)
            }
            None => None,
        };
        Ok(Some(PuppetPassOut { deformed: deformed_tr, mask: warped_mask, returns }))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_puppet_mask_pass(
        &mut self,
        rctx: &RenderFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        layer_id: LayerId,
        solved: &photocraft_compose::puppet::SolvedPuppetMesh,
        dst_rect: Rect,
        fallback_vbuf: &wgpu::Buffer,
        vert_count: u32,
        m: &LayerMask,
        stats: &mut Stats,
    ) -> Result<(MaskBinding, ScratchEntry), Unsupported> {
        let (dw, dh) = (dst_rect.width(), dst_rect.height());
        let def_v = m.surface.default_pixel().first().copied().unwrap_or(1.0).clamp(0.0, 1.0);
        let src_mask = self.upload_mask_surface(rctx, encoder, Some(layer_id), &m.surface, CachedTexRole::PixelMask, 0.0, stats)?;
        let m_fmt = if m.surface.format().sample == SampleType::U8 || self.formats.map != wgpu::TextureFormat::R16Float {
            wgpu::TextureFormat::R8Unorm
        } else {
            wgpu::TextureFormat::R16Float
        };
        let owned_vbuf;
        let (m_vbuf, m_sz, has_src) = match &src_mask {
            Some(sm) => {
                let mv = build_puppet_vertices(solved, sm.origin, sm.size);
                owned_vbuf = make_vertex_buf(rctx.device, "pc_anim_pmask_vb", &mv);
                (&owned_vbuf, sm.size, 1.0f32)
            }
            None => (fallback_vbuf, [1, 1], 0.0f32),
        };
        let mut mu_bytes = Vec::with_capacity(48);
        write_f32s(
            &mut mu_bytes,
            &[dst_rect.x0 as f32, dst_rect.y0 as f32, dw as f32, dh as f32, m_sz[0] as f32, m_sz[1] as f32, has_src, 1.0, def_v, 0.0, 0.0, 1.0],
        );
        let mu_buf = self.acquire_uniform_buf(rctx, "pc_anim_pmask_u", &mu_bytes);
        let m_view = src_mask.as_ref().map_or(&self.dummy_r.view, |sm| &sm.tex.view);
        let m_bg = rctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pc_anim_pmask_bg"),
            layout: &self.pipes.puppet_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(m_view) },
                wgpu::BindGroupEntry { binding: 3, resource: mu_buf.as_entire_binding() },
            ],
        });
        let dst_m = self.acquire_scratch(rctx.device, dw, dh, m_fmt);
        let m_pipe = if m_fmt == wgpu::TextureFormat::R8Unorm {
            &self.pipes.puppet_mask_r8
        } else {
            self.pipes
                .puppet_mask_r16f
                .as_ref()
                .ok_or_else(|| Unsupported("anim-gpu: R16Float puppet mask pipeline unavailable".into()))?
        };
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("pc_anim_puppet_mask"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &dst_m.view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color { r: f64::from(def_v), g: 0.0, b: 0.0, a: 1.0 }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(m_pipe);
            pass.set_bind_group(0, &m_bg, &[]);
            pass.set_vertex_buffer(0, m_vbuf.slice(..));
            pass.draw(0..vert_count, 0..1);
        }
        stats.passes += 1;
        let feather_sigma = photocraft_compose::masks::feather_sigma(m.feather);
        let final_m = if feather_sigma > 0.0 {
            let blurred = self.run_blur_gpu(rctx, encoder, &dst_m.view, dw, dh, m_fmt, false, feather_sigma * 2.0, true, stats);
            self.release_scratch(dw, dh, m_fmt, dst_m);
            blurred
        } else {
            dst_m
        };
        let mb = MaskBinding {
            tex: Some(TexRect {
                tex: final_m.clone(),
                origin: [dst_rect.x0, dst_rect.y0],
                size: [dw, dh],
                default_pixel: [def_v, 0.0, 0.0, 1.0],
            }),
            density: m.density,
            default_val: def_v,
            linked: true,
        };
        Ok((mb, (dw, dh, m_fmt, final_m)))
    }

    // ---- Pass 3: GPU Anim FX Chain ---------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn run_anim_fx_chain(
        &mut self,
        rctx: &RenderFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        layer: &Layer,
        fx: &LayerAnimFx,
        env: f32,
        base_solid: Option<[f32; 4]>,
        base_tex: Option<&TexRect>,
        linked_mask: Option<&MaskBinding>,
        self_world_affine: &Affine,
        stats: &mut Stats,
    ) -> Result<Option<(TexRect, ScratchEntry)>, Unsupported> {
        let work_rect = anim_fx_bounds_for_doc_at(Some(rctx.doc), layer, rctx.canvas, rctx.frame, rctx.fps);
        if work_rect.is_empty() {
            return Ok(None);
        }
        let q_frame = fx.timing.effective_step_frame(rctx.frame, rctx.timeline_step);
        let (ww, wh) = (work_rect.width(), work_rect.height());
        if ww > rctx.max_dim || wh > rctx.max_dim {
            return Err(Unsupported(format!("anim-gpu: Anim FX working rect {ww}x{wh} exceeds max texture side {}", rctx.max_dim)));
        }

        // Blit rest-pose base content + linked mask into ping-pong A covering `work_rect`.
        let mut cur = self.acquire_scratch(rctx.device, ww, wh, self.formats.acc);
        self.dispatch_compose_pass(
            rctx,
            encoder,
            &self.dummy_rgba.view.clone(),
            &cur.view,
            work_rect,
            base_solid,
            base_tex,
            linked_mask,
            Affine::IDENTITY,
            BlendMode::Normal,
            1.0,
            1.0,
            CF_BLIT_MASKED,
            stats,
        );

        // Stage 1: Drift / Scroll
        if fx.drift.enabled {
            let ox = eval_drift_axis_offset(fx.drift.speed_x_px_s, fx.drift.wrap_x, ww as f32, &fx.timing, q_frame, rctx.fps, rctx.duration) * env;
            let oy = eval_drift_axis_offset(fx.drift.speed_y_px_s, fx.drift.wrap_y, wh as f32, &fx.timing, q_frame, rctx.fps, rctx.duration) * env;
            if ox.abs() > 1e-6 || oy.abs() > 1e-6 {
                let next = self.acquire_scratch(rctx.device, ww, wh, self.formats.acc);
                self.dispatch_drift_pass(rctx, encoder, &cur.view, &next.view, ww, wh, ox, oy, fx.drift.wrap_x, fx.drift.wrap_y, stats);
                self.release_scratch(ww, wh, self.formats.acc, cur);
                cur = next;
            }
        }

        // Stage 2: Wave + Swirl Turbulence + Stepped Line Boil
        if fx.wave.enabled || fx.turbulence.enabled || fx.line_boil.enabled {
            let (mask_mode, mask_default_or_uniform, mask_invert, mask_tex, mask_returns) =
                self.prepare_motion_mask(rctx, encoder, layer.id, self_world_affine, fx.motion_mask.as_ref(), work_rect, stats)?;
            if mask_mode != 1 || mask_default_or_uniform > 1e-6 {
                let next = self.acquire_scratch(rctx.device, ww, wh, self.formats.acc);
                self.dispatch_motion_pass(
                    rctx,
                    encoder,
                    layer,
                    fx,
                    env,
                    q_frame,
                    work_rect,
                    &cur.view,
                    &next.view,
                    mask_mode,
                    mask_default_or_uniform,
                    mask_invert,
                    mask_tex.as_ref(),
                    stats,
                );
                self.release_scratch(ww, wh, self.formats.acc, cur);
                cur = next;
            }
            for (sw, sh, sf, st) in mask_returns {
                self.release_scratch(sw, sh, sf, st);
            }
        }

        // Stage 3: Auto Cel-Shading & Anime Rim-Light
        if fx.cel_shading.enabled {
            let next_opt = self.run_cel_pass(rctx, encoder, &fx.cel_shading, env, ww, wh, &cur.view, stats);
            if let Some(next) = next_opt {
                self.release_scratch(ww, wh, self.formats.acc, cur);
                cur = next;
            }
        }

        // Stage 4: Water Reflection
        if fx.water.enabled {
            let refl_op = finite_clamp(fx.water.reflection_opacity, 0.85, 0.0, 1.0) * env;
            if refl_op > 1e-6 {
                let next = self.acquire_scratch(rctx.device, ww, wh, self.formats.acc);
                self.dispatch_water_pass(rctx, encoder, &fx.water, &fx.timing, env, q_frame, work_rect, &cur.view, &next.view, stats);
                self.release_scratch(ww, wh, self.formats.acc, cur);
                cur = next;
            }
        }

        // Stage 5: Volumetric Light Rays
        if fx.light_rays.enabled {
            let intensity = finite_clamp(fx.light_rays.intensity, 0.65, 0.0, 3.0) * env;
            let threshold = finite_clamp(fx.light_rays.threshold, 0.35, 0.0, 1.0);
            if intensity > 1e-6 && threshold < 1.0 {
                let next = self.acquire_scratch(rctx.device, ww, wh, self.formats.acc);
                self.dispatch_rays_pass(rctx, encoder, layer.id, self_world_affine, &fx.light_rays, &fx.timing, env, q_frame, work_rect, &cur.view, &next.view, stats)?;
                self.release_scratch(ww, wh, self.formats.acc, cur);
                cur = next;
            }
        }

        let tr = TexRect {
            tex: cur.clone(),
            origin: [work_rect.x0, work_rect.y0],
            size: [ww, wh],
            default_pixel: [0.0; 4],
        };
        Ok(Some((tr, (ww, wh, self.formats.acc, cur))))
    }

    #[allow(clippy::too_many_arguments)]
    fn render_ref_layer_tex(
        &mut self,
        rctx: &RenderFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        self_id: LayerId,
        self_world_affine: &Affine,
        ref_id: LayerId,
        work_rect: Rect,
        stats: &mut Stats,
    ) -> Result<Option<(Tex, ScratchEntry)>, Unsupported> {
        if !rctx.allow_ref_layers || ref_id == self_id {
            return Ok(None);
        }
        let Some(ref_layer) = rctx.doc.layer(ref_id) else {
            return Ok(None);
        };
        if matches!(ref_layer.content, LayerContent::Adjustment(_)) {
            return Ok(None);
        }
        let ref_world = layer_world_affine(rctx.doc, ref_id, rctx.frame);
        // Map the reference layer into the target layer's rest-pose space (the target's own world
        // affine is applied after the Anim FX chain).
        let rel_affine = if affine_is_identity(self_world_affine) {
            ref_world
        } else {
            let Some(inv_self) = self_world_affine.inverse() else {
                return Ok(None);
            };
            ref_world.then(&inv_self)
        };
        if !affine_is_identity(&rel_affine) && rel_affine.inverse().is_none() {
            return Ok(None);
        }
        let mut cloned = ref_layer.clone();
        cloned.visible = true;
        cloned.opacity = 1.0;
        cloned.blend = BlendMode::Normal;
        cloned.clipped = false;
        strip_anim_fx_recursive(&mut cloned, 0);

        let ref_rctx = RenderFrameCtx { allow_ref_layers: false, ..*rctx };
        let src = self.prepare_layer_source(&ref_rctx, encoder, &cloned, work_rect, &rel_affine, stats)?;
        let (ww, wh) = (work_rect.width(), work_rect.height());
        let dst = self.acquire_scratch(rctx.device, ww, wh, self.formats.acc);
        let eff_fill = if src.baked_fill_opacity { 1.0 } else { cloned.fill_opacity };
        self.dispatch_compose_pass(
            &ref_rctx,
            encoder,
            &self.dummy_rgba.view.clone(),
            &dst.view,
            work_rect,
            src.solid,
            src.tex.as_ref(),
            src.mask.as_ref(),
            rel_affine,
            BlendMode::Normal,
            1.0,
            eff_fill,
            CF_BLIT_MASKED,
            stats,
        );
        for (sw, sh, sf, st) in src.scratch_returns {
            self.release_scratch(sw, sh, sf, st);
        }
        Ok(Some((dst.clone(), (ww, wh, self.formats.acc, dst))))
    }

    #[allow(clippy::too_many_arguments)]
    fn render_track_matte_tex(
        &mut self,
        rctx: &RenderFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        source_id: LayerId,
        dst_rect: Rect,
        stats: &mut Stats,
    ) -> Result<Option<Tex>, Unsupported> {
        if rctx.matte_depth >= 2 {
            return Ok(None);
        }
        let Some(src_layer) = rctx.doc.layer(source_id) else {
            return Ok(None);
        };
        if matches!(src_layer.content, LayerContent::Adjustment(_)) {
            return Ok(None);
        }
        let anc_affine = ancestor_world_affine(rctx.doc, source_id, rctx.frame);
        let clipped = clipped_siblings_of(rctx.doc, source_id);
        let mut cloned = src_layer.clone();
        cloned.visible = true;
        cloned.matte_hidden = false;
        cloned.clipped = false;
        cloned.blend = BlendMode::Normal;

        let matte_rctx = RenderFrameCtx { matte_depth: rctx.matte_depth + 1, ..*rctx };
        let matte_acc = self.acquire_cleared_acc(rctx.device, encoder, [dst_rect.width(), dst_rect.height()]);
        let finished = self.render_layer_unit(&matte_rctx, encoder, &cloned, clipped, matte_acc, dst_rect, anc_affine, stats)?;
        Ok(Some(finished))
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_motion_mask(
        &mut self,
        rctx: &RenderFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        layer_id: LayerId,
        self_world_affine: &Affine,
        mask: Option<&AnimFxMask>,
        work_rect: Rect,
        stats: &mut Stats,
    ) -> Result<PreparedMotionMask, Unsupported> {
        let Some(mask) = mask.filter(|m| m.enabled) else {
            return Ok((0, 1.0, 0, None, Vec::new()));
        };
        let default_v = mask.surface.default_pixel().first().copied().unwrap_or(1.0).clamp(0.0, 1.0);
        let feather_px = finite_clamp(mask.feather_px, 0.0, 0.0, MAX_MASK_FEATHER_PX);
        let has_painted = mask.surface.tile_count() > 0 && mask.surface.has_tiles_in(work_rect);

        if let Some(ref_id) = mask.matte_layer
            && let Some((matte_tex, matte_ret)) = self.render_ref_layer_tex(rctx, encoder, layer_id, self_world_affine, ref_id, work_rect, stats)?
        {
            let painted_opt = if has_painted {
                self.upload_mask_surface(rctx, encoder, Some(layer_id), &mask.surface, CachedTexRole::MotionMask, 0.0, stats)?
            } else {
                None
            };
            let (ww, wh) = (work_rect.width(), work_rect.height());
            let (p_org, p_sz, has_p) = match &painted_opt {
                Some(pt) => (pt.origin, pt.size, 1.0f32),
                None => ([0, 0], [0, 0], 0.0f32),
            };
            let mut u_bytes = Vec::with_capacity(48);
            write_f32s(
                &mut u_bytes,
                &[
                    work_rect.x0 as f32,
                    work_rect.y0 as f32,
                    ww as f32,
                    wh as f32,
                    p_org[0] as f32,
                    p_org[1] as f32,
                    p_sz[0] as f32,
                    p_sz[1] as f32,
                    default_v,
                    has_p,
                    if mask.matte_pins_motion { 1.0 } else { 0.0 },
                    0.0,
                ],
            );
            let ubuf = self.acquire_uniform_buf(rctx, "pc_anim_mask_combine_u", &u_bytes);
            let p_view = painted_opt.as_ref().map_or(&self.dummy_r.view, |pt| &pt.tex.view);
            let bg = rctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("pc_anim_mask_combine_bg"),
                layout: &self.pipes.mask_combine_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(p_view) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&matte_tex.view) },
                    wgpu::BindGroupEntry { binding: 11, resource: ubuf.as_entire_binding() },
                ],
            });
            let map_fmt = self.formats.map;
            let combined = self.acquire_scratch(rctx.device, ww, wh, map_fmt);
            draw_fullscreen(encoder, &combined.view, &self.pipes.anim_mask_combine, &bg, "pc_anim_mask_combine");
            stats.passes += 1;
            self.release_scratch(matte_ret.0, matte_ret.1, matte_ret.2, matte_ret.3);

            let final_tex = if feather_px > 0.25 {
                let blurred = self.run_blur_gpu(rctx, encoder, &combined.view, ww, wh, map_fmt, false, feather_px, true, stats);
                self.release_scratch(ww, wh, map_fmt, combined);
                blurred
            } else {
                combined
            };
            let tr = TexRect {
                tex: final_tex.clone(),
                origin: [work_rect.x0, work_rect.y0],
                size: [ww, wh],
                default_pixel: [default_v, 0.0, 0.0, 1.0],
            };
            return Ok((2, default_v, u32::from(mask.invert), Some(tr), vec![(ww, wh, map_fmt, final_tex)]));
        }

        if !has_painted {
            let eff = if mask.invert { 1.0 - default_v } else { default_v };
            return if eff >= 1.0 - 1e-6 {
                Ok((0, 1.0, 0, None, Vec::new()))
            } else {
                Ok((1, eff.clamp(0.0, 1.0), 0, None, Vec::new()))
            };
        }
        let tex = self.upload_mask_surface(rctx, encoder, Some(layer_id), &mask.surface, CachedTexRole::MotionMask, feather_px, stats)?;
        Ok((2, default_v, u32::from(mask.invert), tex, Vec::new()))
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_drift_pass(
        &mut self,
        rctx: &RenderFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        src_view: &wgpu::TextureView,
        dst_view: &wgpu::TextureView,
        ww: u32,
        wh: u32,
        ox: f32,
        oy: f32,
        wrap_x: bool,
        wrap_y: bool,
        stats: &mut Stats,
    ) {
        let mut bytes = Vec::with_capacity(32);
        write_f32s(&mut bytes, &[ww as f32, wh as f32, ox, oy]);
        write_u32s(&mut bytes, &[u32::from(wrap_x), u32::from(wrap_y), 0, 0]);
        let ubuf = self.acquire_uniform_buf(rctx, "pc_anim_drift_u", &bytes);
        let bg = rctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pc_anim_drift_bg"),
            layout: &self.pipes.drift_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(src_view) },
                wgpu::BindGroupEntry { binding: 5, resource: ubuf.as_entire_binding() },
            ],
        });
        draw_fullscreen(encoder, dst_view, &self.pipes.anim_drift, &bg, "pc_anim_drift");
        stats.passes += 1;
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_motion_pass(
        &mut self,
        rctx: &RenderFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        layer: &Layer,
        fx: &LayerAnimFx,
        env: f32,
        q_frame: usize,
        work_rect: Rect,
        src_view: &wgpu::TextureView,
        dst_view: &wgpu::TextureView,
        mask_mode: u32,
        mask_default_or_uniform: f32,
        mask_invert: u32,
        mask_tex: Option<&TexRect>,
        stats: &mut Stats,
    ) {
        let anchor_rect = compute_wave_anchor_rect(layer, rctx.canvas);
        let w = &fx.wave;
        let w_angle = finite_clamp(w.angle_deg, 0.0, -36_000.0, 36_000.0).to_radians();
        let (wc, ws) = (w_angle.cos(), w_angle.sin());
        let wavelength = finite_clamp(w.wavelength_px, 160.0, MIN_WAVELENGTH_PX, MAX_WAVELENGTH_PX);
        let w_theta = effect_theta(&fx.timing, w.frequency_hz, q_frame, rctx.fps, rctx.duration);
        let wind = if w.enabled && w.sync_camera_wind {
            eval_camera_wind_at(rctx.doc, layer_effective_z(layer, rctx.frame), q_frame, rctx.fps)
        } else {
            None
        };
        let (eff_amp, eff_bias) = effective_wave_wind_params(w, wind);
        let anchor_id = match w.anchor_mode {
            MotionAnchorMode::None => 0.0f32,
            MotionAnchorMode::Bottom => 1.0,
            MotionAnchorMode::Top => 2.0,
            MotionAnchorMode::Left => 3.0,
            MotionAnchorMode::Right => 4.0,
            MotionAnchorMode::Center => 5.0,
        };

        let t = &fx.turbulence;
        let t_theta = effect_theta(&fx.timing, t.speed_hz, q_frame, rctx.fps, rctx.duration);
        let t_scale = finite_clamp(t.scale_px, 140.0, MIN_WAVELENGTH_PX, MAX_WAVELENGTH_PX);
        let t_oct = t.octaves.clamp(MIN_TURBULENCE_OCTAVES, MAX_TURBULENCE_OCTAVES);
        let t_swirl = finite_clamp(t.swirl_amount, 0.35, -1.0, 1.0);

        let lb = &fx.line_boil;
        let lb_scale = finite_clamp(lb.scale_px, 24.0, MIN_LINE_BOIL_SCALE_PX, MAX_LINE_BOIL_SCALE_PX);
        let lb_seed = lb.eval_step_seed(rctx.frame, rctx.timeline_step);

        let (m_org, m_sz) = match mask_tex {
            Some(mt) => (mt.origin, mt.size),
            None => ([0, 0], [0, 0]),
        };

        let mut bytes = Vec::with_capacity(176);
        write_f32s(
            &mut bytes,
            &[
                work_rect.x0 as f32,
                work_rect.y0 as f32,
                work_rect.width() as f32,
                work_rect.height() as f32,
                anchor_rect.x0 as f32,
                anchor_rect.y0 as f32,
                anchor_rect.x1 as f32,
                anchor_rect.y1 as f32,
                eff_amp * env,
                1.0 / wavelength,
                wc,
                ws,
                -ws,
                wc,
                eff_bias,
                w_theta,
                finite_clamp(w.anchor_softness, 0.65, 0.0, 1.0),
                anchor_id,
                if w.enabled { 1.0 } else { 0.0 },
                0.0,
                finite_clamp(t.strength_px, 8.0, 0.0, MAX_ANIM_FX_AMPLITUDE_PX) * env,
                1.0 / t_scale,
                t_swirl,
                t_theta.cos() * 1.25,
                t_theta.sin() * 1.25,
                f32::from(t_oct),
                if t.enabled { 1.0 } else { 0.0 },
                0.0,
                finite_clamp(lb.amplitude_px, 2.0, 0.0, MAX_LINE_BOIL_AMPLITUDE_PX) * env,
                1.0 / lb_scale,
                if lb.enabled { 1.0 } else { 0.0 },
                0.0,
            ],
        );
        write_u32s(&mut bytes, &[t.seed, lb_seed, mask_mode, mask_invert]);
        write_f32s(
            &mut bytes,
            &[m_org[0] as f32, m_org[1] as f32, m_sz[0] as f32, m_sz[1] as f32, mask_default_or_uniform, 0.0, 0.0, 0.0],
        );

        let ubuf = self.acquire_uniform_buf(rctx, "pc_anim_motion_u", &bytes);
        let m_view = mask_tex.map_or(&self.dummy_r.view, |mt| &mt.tex.view);
        let bg = rctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pc_anim_motion_bg"),
            layout: &self.pipes.motion_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(src_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(m_view) },
                wgpu::BindGroupEntry { binding: 6, resource: ubuf.as_entire_binding() },
            ],
        });
        draw_fullscreen(encoder, dst_view, &self.pipes.anim_motion, &bg, "pc_anim_motion");
        stats.passes += 1;
    }

    #[allow(clippy::too_many_arguments)]
    fn run_cel_pass(
        &mut self,
        rctx: &RenderFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        cs: &AnimFxCelShading,
        env: f32,
        ww: u32,
        wh: u32,
        src_view: &wgpu::TextureView,
        stats: &mut Stats,
    ) -> Option<Tex> {
        let sh_w = finite_clamp(cs.shadow_width_px, 16.0, 0.0, MAX_CEL_SHADOW_WIDTH_PX);
        let sh_soft = finite_clamp(cs.shadow_softness, 0.08, 0.0, 1.0);
        let sh_op = finite_clamp(cs.shadow_opacity, 0.45, 0.0, 1.0) * env;
        let rim_w = finite_clamp(cs.rim_width_px, 5.0, 0.0, MAX_CEL_RIM_WIDTH_PX);
        let rim_soft = finite_clamp(cs.rim_softness, 0.10, 0.0, 1.0);
        let rim_int = finite_clamp(cs.rim_intensity, 0.75, 0.0, MAX_CEL_RIM_INTENSITY) * env;
        let do_shadow = sh_op > 1e-6 && sh_w > 1e-4;
        let do_rim = cs.rim_enabled && rim_int > 1e-6 && rim_w > 1e-4;
        if !do_shadow && !do_rim {
            return None;
        }

        let sh_rad = 0.8 + sh_soft * sh_w * 0.35;
        let rim_rad = 0.8 + rim_soft * rim_w * 0.35;
        let map_fmt = self.formats.map;
        let sh_tex = do_shadow.then(|| self.run_blur_gpu(rctx, encoder, src_view, ww, wh, map_fmt, true, sh_rad, true, stats));
        let mut rim_shared = false;
        let rim_tex = if do_rim {
            if let Some(st) = sh_tex.as_ref().filter(|_| (sh_rad - rim_rad).abs() <= 1e-4) {
                rim_shared = true;
                Some(st.clone())
            } else {
                Some(self.run_blur_gpu(rctx, encoder, src_view, ww, wh, map_fmt, true, rim_rad, true, stats))
            }
        } else {
            None
        };

        let angle = finite_clamp(cs.light_angle_deg, 225.0, -36_000.0, 36_000.0).to_radians();
        let (lx, ly) = (angle.cos(), angle.sin());
        let sh_rgb = sanitize_rgb(cs.shadow_color_rgb, [0.32, 0.28, 0.52]);
        let rim_rgb = sanitize_rgb(cs.rim_color_rgb, [1.0, 0.96, 0.82]);
        let preserve = finite_clamp(cs.preserve_lineart, 0.85, 0.0, 1.0);
        let flags = u32::from(do_shadow)
            | (u32::from(cs.shadow_multiply) << 1)
            | (u32::from(do_rim) << 2)
            | (u32::from(cs.rim_additive) << 3);

        let mut bytes = Vec::with_capacity(96);
        write_f32s(
            &mut bytes,
            &[
                lx, ly, -lx, -ly, sh_w, sh_soft, sh_op, preserve, sh_rgb[0], sh_rgb[1], sh_rgb[2], 0.0, rim_w, rim_soft, rim_int, 0.0, rim_rgb[0],
                rim_rgb[1], rim_rgb[2], 0.0,
            ],
        );
        write_u32s(&mut bytes, &[ww, wh, flags, 0]);
        let ubuf = self.acquire_uniform_buf(rctx, "pc_anim_cel_u", &bytes);
        let sh_view = sh_tex.as_ref().map_or(&self.dummy_r.view, |t| &t.view);
        let rim_view = rim_tex.as_ref().map_or(&self.dummy_r.view, |t| &t.view);
        let bg = rctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pc_anim_cel_bg"),
            layout: &self.pipes.cel_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(src_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(sh_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(rim_view) },
                wgpu::BindGroupEntry { binding: 7, resource: ubuf.as_entire_binding() },
            ],
        });
        let dst = self.acquire_scratch(rctx.device, ww, wh, self.formats.acc);
        draw_fullscreen(encoder, &dst.view, &self.pipes.anim_cel, &bg, "pc_anim_cel");
        stats.passes += 1;
        if let Some(t) = sh_tex {
            self.release_scratch(ww, wh, map_fmt, t);
        }
        if !rim_shared && let Some(t) = rim_tex {
            self.release_scratch(ww, wh, map_fmt, t);
        }
        Some(dst)
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_water_pass(
        &mut self,
        rctx: &RenderFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        w: &AnimFxWater,
        timing: &photocraft_doc::AnimFxTiming,
        env: f32,
        q_frame: usize,
        work_rect: Rect,
        src_view: &wgpu::TextureView,
        dst_view: &wgpu::TextureView,
        stats: &mut Stats,
    ) {
        let horizon_y = finite_clamp(w.horizon_y, 0.62, 0.0, 1.0);
        let horizon_px = rctx.canvas.y0 as f32 + horizon_y * rctx.canvas.height().max(1) as f32;
        let below_span = (rctx.canvas.y1 as f32 - horizon_px).max(1.0);
        let cw = rctx.canvas.width().max(1) as f32;
        let tint_rgb = sanitize_rgb(w.tint_rgb, [0.18, 0.36, 0.48]);
        let theta = effect_theta(timing, w.speed_hz, q_frame, rctx.fps, rctx.duration);

        let mut bytes = Vec::with_capacity(80);
        write_f32s(
            &mut bytes,
            &[
                work_rect.x0 as f32,
                work_rect.y0 as f32,
                work_rect.width() as f32,
                work_rect.height() as f32,
                rctx.canvas.x0 as f32,
                cw,
                horizon_px,
                below_span,
                finite_clamp(w.wave_amplitude_px, 12.0, 0.0, MAX_WATER_AMP_PX) * env,
                finite_clamp(w.wave_frequency, 16.0, 1.0, 80.0),
                finite_clamp(w.perspective_scale, 1.5, 0.0, 4.0),
                theta,
                finite_clamp(w.shimmer_strength, 0.25, 0.0, 1.0) * env,
                finite_clamp(w.tint_opacity, 0.28, 0.0, 1.0),
                finite_clamp(w.reflection_opacity, 0.85, 0.0, 1.0) * env,
                finite_clamp(w.fade_depth, 0.25, 0.0, 1.0),
                tint_rgb[0],
                tint_rgb[1],
                tint_rgb[2],
                0.0,
            ],
        );
        let ubuf = self.acquire_uniform_buf(rctx, "pc_anim_water_u", &bytes);
        let bg = rctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pc_anim_water_bg"),
            layout: &self.pipes.water_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(src_view) },
                wgpu::BindGroupEntry { binding: 8, resource: ubuf.as_entire_binding() },
            ],
        });
        draw_fullscreen(encoder, dst_view, &self.pipes.anim_water, &bg, "pc_anim_water");
        stats.passes += 1;
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_rays_pass(
        &mut self,
        rctx: &RenderFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        self_id: LayerId,
        self_world_affine: &Affine,
        r: &AnimFxLightRays,
        timing: &photocraft_doc::AnimFxTiming,
        env: f32,
        q_frame: usize,
        work_rect: Rect,
        src_view: &wgpu::TextureView,
        dst_view: &wgpu::TextureView,
        stats: &mut Stats,
    ) -> Result<(), Unsupported> {
        let cw = rctx.canvas.width().max(1) as f32;
        let ch = rctx.canvas.height().max(1) as f32;
        let max_s = if rctx.is_interactive_draft { 16 } else { u32::from(MAX_LIGHT_RAYS_SAMPLES) };
        let samples = u32::from(r.samples.clamp(MIN_LIGHT_RAYS_SAMPLES, MAX_LIGHT_RAYS_SAMPLES)).min(max_s);
        let sx = rctx.canvas.x0 as f32 + finite_clamp(r.source_x, 0.5, -1.0, 2.0) * cw;
        let sy = rctx.canvas.y0 as f32 + finite_clamp(r.source_y, 0.0, -1.0, 2.0) * ch;
        let max_len = finite_clamp(r.length, 0.65, 0.05, 2.0) * cw.hypot(ch);
        let intensity_env = finite_clamp(r.intensity, 0.65, 0.0, 3.0) * env;
        let threshold = finite_clamp(r.threshold, 0.35, 0.0, 1.0);
        let inv_span = if threshold < 1.0 { 1.0 / (1.0 - threshold) } else { 0.0 };
        let decay = (-2.4 / samples as f32).exp();
        let shimmer_amount = finite_clamp(r.shimmer_amount, 0.25, 0.0, 1.0);
        let color_rgb = sanitize_rgb(r.color_rgb, [1.0, 0.94, 0.78]);
        let theta = effect_theta(timing, r.shimmer_speed, q_frame, rctx.fps, rctx.duration);
        let occ_strength = finite_clamp(r.occluder_strength, 1.0, 0.0, 1.0);
        let occ_out = if occ_strength > 1e-6
            && let Some(ref_id) = r.occluder_layer
        {
            self.render_ref_layer_tex(rctx, encoder, self_id, self_world_affine, ref_id, work_rect, stats)?
        } else {
            None
        };
        let has_occ = occ_out.is_some();

        let mut bytes = Vec::with_capacity(96);
        write_f32s(
            &mut bytes,
            &[
                work_rect.x0 as f32,
                work_rect.y0 as f32,
                work_rect.width() as f32,
                work_rect.height() as f32,
                sx,
                sy,
                max_len,
                intensity_env,
                threshold,
                decay,
                shimmer_amount,
                theta,
                color_rgb[0],
                color_rgb[1],
                color_rgb[2],
                inv_span,
            ],
        );
        write_u32s(&mut bytes, &[samples, u32::from(r.blend_additive), u32::from(has_occ), u32::from(r.occluder_invert)]);
        write_f32s(&mut bytes, &[occ_strength, 0.0, 0.0, 0.0]);
        let ubuf = self.acquire_uniform_buf(rctx, "pc_anim_rays_u", &bytes);

        let (ww, wh) = (work_rect.width(), work_rect.height());
        let map_fmt = self.formats.map;
        let emit_tex = self.acquire_scratch(rctx.device, ww, wh, map_fmt);
        let occ_view = occ_out.as_ref().map_or(&self.dummy_rgba.view, |(t, _)| &t.view);
        let emit_bg = rctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pc_anim_emit_bg"),
            layout: &self.pipes.emit_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(src_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(occ_view) },
                wgpu::BindGroupEntry { binding: 9, resource: ubuf.as_entire_binding() },
            ],
        });
        draw_fullscreen(encoder, &emit_tex.view, &self.pipes.anim_emit, &emit_bg, "pc_anim_emit");
        stats.passes += 1;
        if let Some((_, occ_ret)) = occ_out {
            self.release_scratch(occ_ret.0, occ_ret.1, occ_ret.2, occ_ret.3);
        }

        let rays_bg = rctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pc_anim_rays_bg"),
            layout: &self.pipes.rays_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(src_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&emit_tex.view) },
                wgpu::BindGroupEntry { binding: 9, resource: ubuf.as_entire_binding() },
            ],
        });
        draw_fullscreen(encoder, dst_view, &self.pipes.anim_rays, &rays_bg, "pc_anim_rays");
        stats.passes += 1;
        self.release_scratch(ww, wh, map_fmt, emit_tex);
        Ok(())
    }

    // ---- Pass 4: Layer Tree, Groups, Clipping, Compose -------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn render_stack(
        &mut self,
        rctx: &RenderFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        layers: &[Layer],
        mut backdrop: Tex,
        dst_rect: Rect,
        ancestor_affine: Affine,
        backdrop_is_clear: bool,
        stats: &mut Stats,
    ) -> Result<Tex, Unsupported> {
        let units = collect_visible_units(layers);
        let mut idx = 0;
        while idx < units.len() {
            let (base, clipped) = units[idx];
            if !layer_unit_is_static(base, clipped, rctx.frame) {
                backdrop = self.render_layer_unit(rctx, encoder, base, clipped, backdrop, dst_rect, ancestor_affine, stats)?;
                idx += 1;
                continue;
            }
            if idx == 0 && backdrop_is_clear {
                let mut end = idx + 1;
                while end < units.len() && layer_unit_is_static(units[end].0, units[end].1, rctx.frame) {
                    end += 1;
                }
                if end - idx >= 2 {
                    backdrop = self.render_static_prefix_run(rctx, encoder, &units[idx..end], backdrop, dst_rect, ancestor_affine, stats)?;
                    idx = end;
                    continue;
                }
            } else if layer_unit_normal_isolated(base, clipped, rctx.frame) {
                let mut end = idx + 1;
                while end < units.len()
                    && layer_unit_is_static(units[end].0, units[end].1, rctx.frame)
                    && layer_unit_normal_isolated(units[end].0, units[end].1, rctx.frame)
                {
                    end += 1;
                }
                if end - idx >= 2 {
                    backdrop = self.render_static_overlay_run(rctx, encoder, &units[idx..end], backdrop, dst_rect, ancestor_affine, stats)?;
                    idx = end;
                    continue;
                }
            }
            backdrop = self.render_layer_unit(rctx, encoder, base, clipped, backdrop, dst_rect, ancestor_affine, stats)?;
            idx += 1;
        }
        Ok(backdrop)
    }

    #[allow(clippy::too_many_arguments)]
    fn render_static_prefix_run(
        &mut self,
        rctx: &RenderFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        run: &[(&Layer, &[Layer])],
        mut backdrop: Tex,
        dst_rect: Rect,
        ancestor_affine: Affine,
        stats: &mut Stats,
    ) -> Result<Tex, Unsupported> {
        let (fp, pins, readable) = static_run_fingerprint_and_pins(rctx, run, dst_rect, ancestor_affine);
        let key = SurfaceCacheKey {
            doc_id: rctx.doc.id,
            surface_fp: fp,
            bounds: [dst_rect.x0, dst_rect.y0, dst_rect.x1, dst_rect.y1],
            role: CachedTexRole::StaticRun(fp),
        };
        let extent = wgpu::Extent3d { width: dst_rect.width(), height: dst_rect.height(), depth_or_array_layers: 1 };
        if readable && let Some(hit) = self.cache_lookup(key) {
            encoder.copy_texture_to_texture(hit.tex.texture.as_image_copy(), backdrop.texture.as_image_copy(), extent);
            return Ok(backdrop);
        }
        for &(base, clipped) in run {
            backdrop = self.render_layer_unit(rctx, encoder, base, clipped, backdrop, dst_rect, ancestor_affine, stats)?;
        }
        let tex_bytes = u64::from(dst_rect.width()) * u64::from(dst_rect.height()) * acc_texel_bytes(self.formats.acc);
        if readable && tex_bytes <= self.cache_budget {
            let cached = Tex::new(
                rctx.device,
                "pc_anim_static_run",
                dst_rect.width(),
                dst_rect.height(),
                self.formats.acc,
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
            );
            encoder.copy_texture_to_texture(backdrop.texture.as_image_copy(), cached.texture.as_image_copy(), extent);
            let tr = TexRect {
                tex: cached,
                origin: [dst_rect.x0, dst_rect.y0],
                size: [dst_rect.width(), dst_rect.height()],
                default_pixel: [0.0; 4],
            };
            self.cache_insert(key, tr, tex_bytes, pins);
        }
        Ok(backdrop)
    }

    #[allow(clippy::too_many_arguments)]
    fn render_static_overlay_run(
        &mut self,
        rctx: &RenderFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        run: &[(&Layer, &[Layer])],
        backdrop: Tex,
        dst_rect: Rect,
        ancestor_affine: Affine,
        stats: &mut Stats,
    ) -> Result<Tex, Unsupported> {
        let (fp, pins, readable) = static_run_fingerprint_and_pins(rctx, run, dst_rect, ancestor_affine);
        let key = SurfaceCacheKey {
            doc_id: rctx.doc.id,
            surface_fp: fp,
            bounds: [dst_rect.x0, dst_rect.y0, dst_rect.x1, dst_rect.y1],
            role: CachedTexRole::StaticRun(fp),
        };
        let (ww, wh) = (dst_rect.width(), dst_rect.height());
        if readable && let Some(hit) = self.cache_lookup(key) {
            let next = self.acquire_acc(rctx.device, [ww, wh]);
            self.dispatch_compose_pass(rctx, encoder, &backdrop.view, &next.view, dst_rect, None, Some(&hit), None, Affine::IDENTITY, BlendMode::Normal, 1.0, 1.0, 0, stats);
            self.release_acc(backdrop);
            return Ok(next);
        }
        let mut run_acc = self.acquire_cleared_acc(rctx.device, encoder, [ww, wh]);
        for &(base, clipped) in run {
            run_acc = self.render_layer_unit(rctx, encoder, base, clipped, run_acc, dst_rect, ancestor_affine, stats)?;
        }
        let tex_bytes = u64::from(ww) * u64::from(wh) * acc_texel_bytes(self.formats.acc);
        if readable && tex_bytes <= self.cache_budget {
            let cached = Tex::new(
                rctx.device,
                "pc_anim_static_run",
                ww,
                wh,
                self.formats.acc,
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
            );
            let extent = wgpu::Extent3d { width: ww, height: wh, depth_or_array_layers: 1 };
            encoder.copy_texture_to_texture(run_acc.texture.as_image_copy(), cached.texture.as_image_copy(), extent);
            let tr = TexRect { tex: cached, origin: [dst_rect.x0, dst_rect.y0], size: [ww, wh], default_pixel: [0.0; 4] };
            self.cache_insert(key, tr, tex_bytes, pins);
        }
        let run_tr = TexRect { tex: run_acc.clone(), origin: [dst_rect.x0, dst_rect.y0], size: [ww, wh], default_pixel: [0.0; 4] };
        let next = self.acquire_acc(rctx.device, [ww, wh]);
        self.dispatch_compose_pass(rctx, encoder, &backdrop.view, &next.view, dst_rect, None, Some(&run_tr), None, Affine::IDENTITY, BlendMode::Normal, 1.0, 1.0, 0, stats);
        self.release_acc(run_acc);
        self.release_acc(backdrop);
        Ok(next)
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_adjustment_layer(
        &mut self,
        rctx: &RenderFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        layer: &Layer,
        adj: &photocraft_doc::Adjustment,
        backdrop: Tex,
        dst_rect: Rect,
        world_affine: Affine,
        eff_opacity: f32,
        stats: &mut Stats,
    ) -> Result<Tex, Unsupported> {
        if !affine_is_identity(&world_affine) && world_affine.inverse().is_none() {
            return Ok(backdrop);
        }
        let inc_layer_id = layer.video.is_none().then_some(layer.id);
        let mask_binding = self.prepare_pixel_mask(rctx, encoder, inc_layer_id, layer.mask.as_ref(), stats)?;
        let mask_arg = mask_binding.as_ref().map(|m| AdjustMask {
            view: m.tex.as_ref().map(|t| &t.tex.view),
            origin: m.tex.as_ref().map_or([0, 0], |t| t.origin),
            size: m.tex.as_ref().map_or([0, 0], |t| t.size),
            density: m.density,
            default_val: m.default_val,
            linked: m.linked,
        });
        let next = self.acquire_acc(rctx.device, [dst_rect.width(), dst_rect.height()]);
        let eff_adj = effective_adjustment(layer, adj, rctx.frame);
        self.adjust_pass.dispatch(
            rctx.device,
            rctx.queue,
            encoder,
            AdjustDispatch {
                adj: &eff_adj,
                mode: rctx.doc.mode,
                depth: rctx.doc.depth,
                backdrop_view: &backdrop.view,
                dst_view: &next.view,
                dst_rect,
                mask: mask_arg,
                world_affine,
                blend: effective_blend(layer),
                opacity: eff_opacity,
                fill_opacity: layer.fill_opacity,
                hdr: rctx.hdr,
            },
        );
        stats.passes += 1;
        self.release_acc(backdrop);
        Ok(next)
    }

    #[allow(clippy::too_many_arguments)]
    fn render_layer_unit(
        &mut self,
        rctx: &RenderFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        layer: &Layer,
        clipped: &[Layer],
        backdrop: Tex,
        dst_rect: Rect,
        ancestor_affine: Affine,
        stats: &mut Stats,
    ) -> Result<Tex, Unsupported> {
        let active_matte = layer
            .track_matte
            .filter(|tm| tm.is_active())
            .filter(|_| rctx.matte_depth < 2)
            .filter(|tm| rctx.doc.layer(tm.source).is_some());
        let Some(tm) = active_matte else {
            return self.render_layer_unit_inner(rctx, encoder, layer, clipped, backdrop, dst_rect, ancestor_affine, stats);
        };
        let (ww, wh) = (dst_rect.width(), dst_rect.height());
        let before = self.acquire_acc(rctx.device, [ww, wh]);
        let extent = wgpu::Extent3d { width: ww, height: wh, depth_or_array_layers: 1 };
        encoder.copy_texture_to_texture(backdrop.texture.as_image_copy(), before.texture.as_image_copy(), extent);
        let after = self.render_layer_unit_inner(rctx, encoder, layer, clipped, backdrop, dst_rect, ancestor_affine, stats)?;
        let Some(matte_tex) = self.render_track_matte_tex(rctx, encoder, tm.source, dst_rect, stats)? else {
            self.release_acc(before);
            return Ok(after);
        };
        let dst = self.acquire_acc(rctx.device, [ww, wh]);
        self.dispatch_style_pass(
            rctx,
            encoder,
            StylePassKind::TrackMatteMix,
            &before.view,
            &after.view,
            &matte_tex.view,
            &dst.view,
            StyleUniformParams {
                fx_rect: dst_rect,
                style_op: track_matte_mode_u32(tm.mode),
                ..StyleUniformParams::default()
            },
            stats,
        );
        self.release_acc(before);
        self.release_acc(after);
        self.release_acc(matte_tex);
        Ok(dst)
    }

    #[allow(clippy::too_many_arguments)]
    fn render_layer_unit_inner(
        &mut self,
        rctx: &RenderFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        layer: &Layer,
        clipped: &[Layer],
        backdrop: Tex,
        dst_rect: Rect,
        ancestor_affine: Affine,
        stats: &mut Stats,
    ) -> Result<Tex, Unsupported> {
        let pose = layer_local_pose(layer, rctx.frame);
        let eff_opacity = (layer.opacity * pose.opacity).clamp(0.0, 1.0);
        if eff_opacity <= 0.0 {
            return Ok(backdrop);
        }
        let local_affine = layer_local_affine(layer, rctx.canvas, rctx.frame);
        let world_affine = local_affine.then(&ancestor_affine);
        let has_clipped = clipped.iter().any(|c| c.visible);

        if let LayerContent::Adjustment(adj) = &layer.content {
            return self.apply_adjustment_layer(rctx, encoder, layer, adj, backdrop, dst_rect, world_affine, eff_opacity, stats);
        }

        // PassThrough group (pushes local affine onto ancestor stack without isolating children).
        if let LayerContent::Group(g) = &layer.content
            && !is_isolated_group(layer, has_clipped, &world_affine, rctx.frame)
        {
            return self.render_passthrough_group(rctx, encoder, layer, &g.children, backdrop, dst_rect, world_affine, eff_opacity, stats);
        }

        if !affine_is_identity(&world_affine) && world_affine.inverse().is_none() {
            return Ok(backdrop);
        }

        let native_fx = layer_effects_native_gpu(layer);
        let source = self.prepare_layer_source(rctx, encoder, layer, dst_rect, &world_affine, stats)?;
        let out = if native_fx {
            self.render_native_styled_layer_unit(rctx, encoder, layer, &source, clipped, backdrop, dst_rect, world_affine, ancestor_affine, eff_opacity, stats)?
        } else if has_clipped {
            self.render_clipping_unit(rctx, encoder, layer, &source, clipped, backdrop, dst_rect, world_affine, ancestor_affine, eff_opacity, stats)?
        } else {
            let next = self.acquire_acc(rctx.device, [dst_rect.width(), dst_rect.height()]);
            let eff_fill = if source.baked_fill_opacity { 1.0 } else { layer.fill_opacity };
            self.dispatch_compose_pass(
                rctx,
                encoder,
                &backdrop.view,
                &next.view,
                dst_rect,
                source.solid,
                source.tex.as_ref(),
                source.mask.as_ref(),
                world_affine,
                effective_blend(layer),
                eff_opacity,
                eff_fill,
                0,
                stats,
            );
            self.release_acc(backdrop);
            next
        };
        for (sw, sh, sf, st) in source.scratch_returns {
            self.release_scratch(sw, sh, sf, st);
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_style_pass(
        &mut self,
        rctx: &RenderFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        kind: StylePassKind,
        tex_a: &wgpu::TextureView,
        tex_b: &wgpu::TextureView,
        tex_c: &wgpu::TextureView,
        dst_view: &wgpu::TextureView,
        params: StyleUniformParams,
        stats: &mut Stats,
    ) {
        let mut bytes = Vec::with_capacity(96);
        write_f32s(
            &mut bytes,
            &[
                params.fx_rect.x0 as f32,
                params.fx_rect.y0 as f32,
                params.fx_rect.width() as f32,
                params.fx_rect.height() as f32,
                params.dst_origin[0] as f32,
                params.dst_origin[1] as f32,
                params.shift[0],
                params.shift[1],
                params.color[0],
                params.color[1],
                params.color[2],
                params.opacity,
                params.fill_opacity,
                params.range_inv,
                params.noise_amount,
                params.see_through,
                params.width_px,
                params.step_px,
                0.0,
                0.0,
            ],
        );
        write_u32s(&mut bytes, &[mode_index(params.blend) as u32, params.style_op, params.bitflags, params.jfa_invert]);
        let ubuf = self.acquire_uniform_buf(rctx, "pc_anim_style_u", &bytes);
        let bg = rctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pc_anim_style_bg"),
            layout: &self.pipes.style_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(tex_a) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(tex_b) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(tex_c) },
                wgpu::BindGroupEntry { binding: 12, resource: ubuf.as_entire_binding() },
            ],
        });
        let pipe = match kind {
            StylePassKind::JfaSeed => &self.pipes.style_jfa_seed,
            StylePassKind::JfaStep => &self.pipes.style_jfa_step,
            StylePassKind::ExtractAlpha => {
                if self.formats.map == wgpu::TextureFormat::R8Unorm {
                    &self.pipes.style_extract_alpha_r8
                } else {
                    self.pipes.style_extract_alpha_r16f.as_ref().unwrap_or(&self.pipes.style_extract_alpha_r8)
                }
            }
            StylePassKind::Apply => &self.pipes.style_apply,
            StylePassKind::TrackMatteMix => &self.pipes.track_matte_mix,
        };
        draw_fullscreen(encoder, dst_view, pipe, &bg, "pc_anim_style");
        stats.passes += 1;
    }

    #[allow(clippy::too_many_arguments)]
    fn run_style_jfa(
        &mut self,
        rctx: &RenderFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        src_view: &wgpu::TextureView,
        fx_rect: Rect,
        max_radius: f32,
        from_r: bool,
        invert: bool,
        stats: &mut Stats,
    ) -> Tex {
        let (fw, fh) = (fx_rect.width(), fx_rect.height());
        let dummy = self.dummy_rgba.view.clone();
        let mut a = self.acquire_scratch(rctx.device, fw, fh, wgpu::TextureFormat::Rgba8Unorm);
        let mut b = self.acquire_scratch(rctx.device, fw, fh, wgpu::TextureFormat::Rgba8Unorm);
        self.dispatch_style_pass(
            rctx,
            encoder,
            StylePassKind::JfaSeed,
            src_view,
            &dummy,
            &dummy,
            &a.view,
            StyleUniformParams {
                fx_rect,
                bitflags: if from_r { SF_SEED_FROM_R } else { 0 },
                jfa_invert: u32::from(invert),
                ..StyleUniformParams::default()
            },
            stats,
        );
        let eff_radius = if rctx.is_interactive_draft { max_radius.min(32.0) } else { max_radius };
        for step in style_jfa_steps(eff_radius) {
            self.dispatch_style_pass(
                rctx,
                encoder,
                StylePassKind::JfaStep,
                &a.view,
                &dummy,
                &dummy,
                &b.view,
                StyleUniformParams { fx_rect, step_px: step as f32, ..StyleUniformParams::default() },
                stats,
            );
            std::mem::swap(&mut a, &mut b);
        }
        self.release_scratch(fw, fh, wgpu::TextureFormat::Rgba8Unorm, b);
        a
    }

    #[allow(clippy::too_many_arguments)]
    fn run_style_extract_alpha(
        &mut self,
        rctx: &RenderFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        tex_a: &wgpu::TextureView,
        tex_b: &wgpu::TextureView,
        fx_rect: Rect,
        extract_mode: u32,
        shift: [f32; 2],
        radius: f32,
        from_r: bool,
        stats: &mut Stats,
    ) -> Tex {
        let (fw, fh) = (fx_rect.width(), fx_rect.height());
        let dst = self.acquire_scratch(rctx.device, fw, fh, self.formats.map);
        let dummy = self.dummy_rgba.view.clone();
        self.dispatch_style_pass(
            rctx,
            encoder,
            StylePassKind::ExtractAlpha,
            tex_a,
            tex_b,
            &dummy,
            &dst.view,
            StyleUniformParams {
                fx_rect,
                shift,
                width_px: radius,
                style_op: extract_mode,
                bitflags: if from_r { SF_SEED_FROM_R } else { 0 },
                ..StyleUniformParams::default()
            },
            stats,
        );
        dst
    }

    #[allow(clippy::too_many_arguments)]
    fn build_style_layer_tex(
        &mut self,
        rctx: &RenderFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        source: &LayerSource,
        clipped: &[Layer],
        fx_rect: Rect,
        world_affine: Affine,
        ancestor_affine: Affine,
        stats: &mut Stats,
    ) -> Result<Tex, Unsupported> {
        let (fw, fh) = (fx_rect.width(), fx_rect.height());
        let mut combined = self.acquire_scratch(rctx.device, fw, fh, self.formats.acc);
        let dummy = self.dummy_rgba.view.clone();
        self.dispatch_compose_pass(
            rctx,
            encoder,
            &dummy,
            &combined.view,
            fx_rect,
            source.solid,
            source.tex.as_ref(),
            source.mask.as_ref(),
            world_affine,
            BlendMode::Normal,
            1.0,
            1.0,
            CF_BLIT_MASKED,
            stats,
        );
        for sib in clipped.iter().filter(|c| c.visible) {
            let pose = layer_local_pose(sib, rctx.frame);
            let sib_op = (sib.opacity * pose.opacity).clamp(0.0, 1.0);
            if sib_op <= 0.0 {
                continue;
            }
            let sib_world = layer_local_affine(sib, rctx.canvas, rctx.frame).then(&ancestor_affine);
            if !affine_is_identity(&sib_world) && sib_world.inverse().is_none() {
                continue;
            }
            if let LayerContent::Adjustment(adj) = &sib.content {
                combined = self.apply_adjustment_layer(rctx, encoder, sib, adj, combined, fx_rect, sib_world, sib_op, stats)?;
                continue;
            }
            let sib_src = self.prepare_layer_source(rctx, encoder, sib, fx_rect, &sib_world, stats)?;
            let next = self.acquire_scratch(rctx.device, fw, fh, self.formats.acc);
            let sib_fill = if sib_src.baked_fill_opacity { 1.0 } else { sib.fill_opacity };
            self.dispatch_compose_pass(
                rctx,
                encoder,
                &combined.view,
                &next.view,
                fx_rect,
                sib_src.solid,
                sib_src.tex.as_ref(),
                sib_src.mask.as_ref(),
                sib_world,
                effective_blend(sib),
                sib_op,
                sib_fill,
                CF_ATOP,
                stats,
            );
            for (sw, sh, sf, st) in sib_src.scratch_returns {
                self.release_scratch(sw, sh, sf, st);
            }
            self.release_scratch(fw, fh, self.formats.acc, combined);
            combined = next;
        }
        Ok(combined)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_drop_shadow_map(
        &mut self,
        rctx: &RenderFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        layer_tex: &Tex,
        s: &Shadow,
        fx_rect: Rect,
        stats: &mut Stats,
    ) -> Tex {
        let (fw, fh) = (fx_rect.width(), fx_rect.height());
        let angle = if s.use_global_light { rctx.doc.global_light.angle } else { s.angle };
        let rad = angle.to_radians();
        let dx = (-rad.cos() * s.distance).round();
        let dy = (rad.sin() * s.distance).round();
        let (r_raw, bw) = photocraft_compose::effects::spread_split(s.size, s.spread);
        let r = if rctx.is_interactive_draft { r_raw.min(32.0) } else { r_raw };
        let blur_sigma = style_blur_sigma(bw, rctx.is_interactive_draft);
        if dx == 0.0 && dy == 0.0 && r <= 0.0 && bw > 1.0 {
            return self.run_blur_gpu(rctx, encoder, &layer_tex.view, fw, fh, self.formats.map, true, blur_sigma, true, stats);
        }
        let dummy = self.dummy_rgba.view.clone();
        let mut map = self.run_style_extract_alpha(rctx, encoder, &layer_tex.view, &dummy, fx_rect, 0, [dx, dy], 0.0, false, stats);
        if r > 0.0 {
            let jfa = self.run_style_jfa(rctx, encoder, &map.view, fx_rect, r, true, false, stats);
            let dil = self.run_style_extract_alpha(rctx, encoder, &map.view, &jfa.view, fx_rect, 2, [0.0, 0.0], r, true, stats);
            self.release_scratch(fw, fh, wgpu::TextureFormat::Rgba8Unorm, jfa);
            self.release_scratch(fw, fh, self.formats.map, map);
            map = dil;
        }
        if bw > 1.0 {
            let blurred = self.run_blur_gpu(rctx, encoder, &map.view, fw, fh, self.formats.map, false, blur_sigma, true, stats);
            self.release_scratch(fw, fh, self.formats.map, map);
            map = blurred;
        }
        map
    }

    #[allow(clippy::too_many_arguments)]
    fn build_outer_glow_map(
        &mut self,
        rctx: &RenderFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        layer_tex: &Tex,
        outside_jfa: Option<&Tex>,
        g: &Glow,
        fx_rect: Rect,
        stats: &mut Stats,
    ) -> Tex {
        let (fw, fh) = (fx_rect.width(), fx_rect.height());
        let (r_raw, bw) = photocraft_compose::effects::spread_split(g.size, g.spread);
        let r = if rctx.is_interactive_draft { r_raw.min(32.0) } else { r_raw };
        let blur_sigma = style_blur_sigma(bw, rctx.is_interactive_draft);
        if r > 0.0
            && let Some(jfa) = outside_jfa
        {
            let mut map = self.run_style_extract_alpha(rctx, encoder, &layer_tex.view, &jfa.view, fx_rect, 2, [0.0, 0.0], r, false, stats);
            if bw > 1.0 {
                let blurred = self.run_blur_gpu(rctx, encoder, &map.view, fw, fh, self.formats.map, false, blur_sigma, true, stats);
                self.release_scratch(fw, fh, self.formats.map, map);
                map = blurred;
            }
            return map;
        }
        if bw > 1.0 {
            return self.run_blur_gpu(rctx, encoder, &layer_tex.view, fw, fh, self.formats.map, true, blur_sigma, true, stats);
        }
        let dummy = self.dummy_rgba.view.clone();
        self.run_style_extract_alpha(rctx, encoder, &layer_tex.view, &dummy, fx_rect, 0, [0.0, 0.0], 0.0, false, stats)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_inner_glow_map(
        &mut self,
        rctx: &RenderFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        layer_tex: &Tex,
        g: &Glow,
        fx_rect: Rect,
        stats: &mut Stats,
    ) -> Tex {
        let (fw, fh) = (fx_rect.width(), fx_rect.height());
        let (r_raw, bw) = photocraft_compose::effects::spread_split(g.size, g.spread);
        let r = if rctx.is_interactive_draft { r_raw.min(32.0) } else { r_raw };
        let blur_sigma = style_blur_sigma(bw, rctx.is_interactive_draft);
        let dummy = self.dummy_rgba.view.clone();
        let mut map = self.run_style_extract_alpha(rctx, encoder, &layer_tex.view, &dummy, fx_rect, 1, [0.0, 0.0], 0.0, false, stats);
        if r > 0.0 {
            let jfa = self.run_style_jfa(rctx, encoder, &map.view, fx_rect, r, true, false, stats);
            let dil = self.run_style_extract_alpha(rctx, encoder, &map.view, &jfa.view, fx_rect, 2, [0.0, 0.0], r, true, stats);
            self.release_scratch(fw, fh, wgpu::TextureFormat::Rgba8Unorm, jfa);
            self.release_scratch(fw, fh, self.formats.map, map);
            map = dil;
        }
        if bw > 1.0 {
            let blurred = self.run_blur_gpu(rctx, encoder, &map.view, fw, fh, self.formats.map, false, blur_sigma, true, stats);
            self.release_scratch(fw, fh, self.formats.map, map);
            map = blurred;
        }
        map
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_style_exterior_passes(
        &mut self,
        rctx: &RenderFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        layer: &Layer,
        items: &[&Effect],
        layer_tex: &Tex,
        mut work: Tex,
        fx_rect: Rect,
        outside_jfa: Option<&Tex>,
        stats: &mut Stats,
    ) -> Tex {
        let (fw, fh) = (fx_rect.width(), fx_rect.height());
        let hdr_flag = if rctx.hdr { SF_HDR } else { 0 };
        for e in items.iter().rev().copied() {
            if let Effect::DropShadow(s) = e {
                let map = self.build_drop_shadow_map(rctx, encoder, layer_tex, s, fx_rect, stats);
                let next = self.acquire_scratch(rctx.device, fw, fh, self.formats.acc);
                let see_through = if s.knocks_out { photocraft_compose::effects::shadow_see_through(layer) } else { 0.0 };
                self.dispatch_style_pass(
                    rctx,
                    encoder,
                    StylePassKind::Apply,
                    &work.view,
                    &layer_tex.view,
                    &map.view,
                    &next.view,
                    StyleUniformParams {
                        fx_rect,
                        color: s.color.to_rgb(),
                        opacity: s.common.opacity.clamp(0.0, 1.0),
                        range_inv: 1.0,
                        noise_amount: finite_clamp(s.noise, 0.0, 0.0, 1.0),
                        see_through,
                        blend: s.common.blend,
                        style_op: 0,
                        bitflags: hdr_flag,
                        ..StyleUniformParams::default()
                    },
                    stats,
                );
                self.release_scratch(fw, fh, self.formats.map, map);
                self.release_scratch(fw, fh, self.formats.acc, work);
                work = next;
            }
        }
        for e in items.iter().rev().copied() {
            if let Effect::OuterGlow(g) = e
                && let FxPaint::Color(c) = &g.paint
            {
                let map = self.build_outer_glow_map(rctx, encoder, layer_tex, outside_jfa, g, fx_rect, stats);
                let next = self.acquire_scratch(rctx.device, fw, fh, self.formats.acc);
                let range_inv = 1.0 / finite_clamp(g.range, 1.0, 0.01, 1.0);
                let see_through = 1.0 - layer.fill_opacity.clamp(0.0, 1.0);
                self.dispatch_style_pass(
                    rctx,
                    encoder,
                    StylePassKind::Apply,
                    &work.view,
                    &layer_tex.view,
                    &map.view,
                    &next.view,
                    StyleUniformParams {
                        fx_rect,
                        color: c.to_rgb(),
                        opacity: g.common.opacity.clamp(0.0, 1.0),
                        range_inv,
                        noise_amount: finite_clamp(g.noise, 0.0, 0.0, 1.0),
                        see_through,
                        blend: g.common.blend,
                        style_op: 0,
                        bitflags: hdr_flag,
                        ..StyleUniformParams::default()
                    },
                    stats,
                );
                self.release_scratch(fw, fh, self.formats.map, map);
                self.release_scratch(fw, fh, self.formats.acc, work);
                work = next;
            }
        }
        work
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_style_interior_passes(
        &mut self,
        rctx: &RenderFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        layer: &Layer,
        items: &[&Effect],
        strokes: &[&StrokeFx],
        layer_tex: &Tex,
        work: &Tex,
        fx_rect: Rect,
        premerge: bool,
        interior_group: bool,
        stats: &mut Stats,
    ) -> (Tex, bool) {
        let (fw, fh) = (fx_rect.width(), fx_rect.height());
        let hdr_flag = if rctx.hdr { SF_HDR } else { 0 };
        let dummy = self.dummy_rgba.view.clone();

        let mut lay = self.acquire_scratch(rctx.device, fw, fh, self.formats.acc);
        let prep_flags = hdr_flag | if premerge { SF_PREMERGE } else { 0 } | if interior_group { SF_BLEND_INTERIOR } else { 0 };
        self.dispatch_style_pass(
            rctx,
            encoder,
            StylePassKind::Apply,
            &work.view,
            &layer_tex.view,
            &dummy,
            &lay.view,
            StyleUniformParams {
                fx_rect,
                fill_opacity: layer.fill_opacity.clamp(0.0, 1.0),
                blend: effective_blend(layer),
                style_op: 5,
                bitflags: prep_flags,
                jfa_invert: 0,
                ..StyleUniformParams::default()
            },
            stats,
        );

        for e in items.iter().rev().copied() {
            if let Effect::ColorOverlay { common, color } = e {
                let next = self.acquire_scratch(rctx.device, fw, fh, self.formats.acc);
                self.dispatch_style_pass(
                    rctx,
                    encoder,
                    StylePassKind::Apply,
                    &lay.view,
                    &layer_tex.view,
                    &dummy,
                    &next.view,
                    StyleUniformParams {
                        fx_rect,
                        color: color.to_rgb(),
                        opacity: common.opacity.clamp(0.0, 1.0),
                        blend: common.blend,
                        style_op: 1,
                        bitflags: hdr_flag,
                        ..StyleUniformParams::default()
                    },
                    stats,
                );
                self.release_scratch(fw, fh, self.formats.acc, lay);
                lay = next;
            }
        }

        for e in items.iter().rev().copied() {
            if let Effect::InnerGlow(g) = e
                && let FxPaint::Color(c) = &g.paint
            {
                let map = self.build_inner_glow_map(rctx, encoder, layer_tex, g, fx_rect, stats);
                let next = self.acquire_scratch(rctx.device, fw, fh, self.formats.acc);
                let range_inv = 1.0 / finite_clamp(g.range, 1.0, 0.01, 1.0);
                let bf = hdr_flag | if g.source == GlowSource::Center { SF_CENTER_INVERT } else { 0 };
                self.dispatch_style_pass(
                    rctx,
                    encoder,
                    StylePassKind::Apply,
                    &lay.view,
                    &layer_tex.view,
                    &map.view,
                    &next.view,
                    StyleUniformParams {
                        fx_rect,
                        color: c.to_rgb(),
                        opacity: g.common.opacity.clamp(0.0, 1.0),
                        range_inv,
                        noise_amount: finite_clamp(g.noise, 0.0, 0.0, 1.0),
                        blend: g.common.blend,
                        style_op: 2,
                        bitflags: bf,
                        ..StyleUniformParams::default()
                    },
                    stats,
                );
                self.release_scratch(fw, fh, self.formats.map, map);
                self.release_scratch(fw, fh, self.formats.acc, lay);
                lay = next;
            }
        }

        let max_in_w = strokes.iter().map(|st| stroke_widths(st).0).fold(0.0f32, f32::max);
        let mut interior_scaled = false;
        if max_in_w > 0.0 {
            if interior_group {
                let scaled = self.acquire_scratch(rctx.device, fw, fh, self.formats.acc);
                self.dispatch_style_pass(
                    rctx,
                    encoder,
                    StylePassKind::Apply,
                    &lay.view,
                    &layer_tex.view,
                    &dummy,
                    &scaled.view,
                    StyleUniformParams {
                        fx_rect,
                        fill_opacity: layer.fill_opacity.clamp(0.0, 1.0),
                        style_op: 5,
                        bitflags: hdr_flag | SF_BLEND_INTERIOR,
                        jfa_invert: 1,
                        ..StyleUniformParams::default()
                    },
                    stats,
                );
                self.release_scratch(fw, fh, self.formats.acc, lay);
                lay = scaled;
                interior_scaled = true;
            }
            let inside_jfa = self.run_style_jfa(rctx, encoder, &layer_tex.view, fx_rect, max_in_w, false, true, stats);
            for st in strokes.iter().rev().copied() {
                let (in_w, _) = stroke_widths(st);
                if in_w <= 0.0 {
                    continue;
                }
                if let FxPaint::Color(c) = &st.paint {
                    let next = self.acquire_scratch(rctx.device, fw, fh, self.formats.acc);
                    self.dispatch_style_pass(
                        rctx,
                        encoder,
                        StylePassKind::Apply,
                        &lay.view,
                        &layer_tex.view,
                        &inside_jfa.view,
                        &next.view,
                        StyleUniformParams {
                            fx_rect,
                            color: c.to_rgb(),
                            opacity: st.common.opacity.clamp(0.0, 1.0),
                            width_px: in_w,
                            blend: st.common.blend,
                            style_op: 3,
                            bitflags: hdr_flag,
                            ..StyleUniformParams::default()
                        },
                        stats,
                    );
                    self.release_scratch(fw, fh, self.formats.acc, lay);
                    lay = next;
                }
            }
            self.release_scratch(fw, fh, wgpu::TextureFormat::Rgba8Unorm, inside_jfa);
        }
        (lay, interior_scaled)
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_style_outside_strokes(
        &mut self,
        rctx: &RenderFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        strokes: &[&StrokeFx],
        lay: &Tex,
        jfa: &Tex,
        work: Tex,
        work_rect: Rect,
        hdr_flag: u32,
        stats: &mut Stats,
    ) -> Tex {
        let outside_strokes: Vec<(&StrokeFx, f32, [f32; 3])> = strokes
            .iter()
            .copied()
            .filter_map(|st| {
                let (_, out_w) = stroke_widths(st);
                if out_w <= 0.0 {
                    return None;
                }
                let FxPaint::Color(c) = &st.paint else { return None };
                Some((st, out_w, c.to_rgb()))
            })
            .collect();
        if outside_strokes.is_empty() {
            return work;
        }
        let (ww, wh) = (work_rect.width(), work_rect.height());
        if outside_strokes.len() == 1 {
            let (st, out_w, rgb) = outside_strokes[0];
            let next = self.acquire_scratch(rctx.device, ww, wh, self.formats.acc);
            self.dispatch_style_pass(
                rctx,
                encoder,
                StylePassKind::Apply,
                &work.view,
                &lay.view,
                &jfa.view,
                &next.view,
                StyleUniformParams {
                    fx_rect: work_rect,
                    color: rgb,
                    opacity: st.common.opacity.clamp(0.0, 1.0),
                    width_px: out_w,
                    blend: st.common.blend,
                    style_op: 4,
                    bitflags: hdr_flag,
                    ..StyleUniformParams::default()
                },
                stats,
            );
            self.release_scratch(ww, wh, self.formats.acc, work);
            return next;
        }
        // Stacked outside strokes: accumulate coverage top-to-bottom matching CPU `outside_share`
        // so upper strokes occlude lower ones and blend against the pre-stroke backdrop.
        let dummy = self.dummy_rgba.view.clone();
        let base_work = work;
        let mut cover = self.acquire_scratch(rctx.device, ww, wh, self.formats.map);
        clear_target(encoder, &cover.view, wgpu::Color::TRANSPARENT);
        let mut acc = self.acquire_scratch(rctx.device, ww, wh, self.formats.acc);
        clear_target(encoder, &acc.view, wgpu::Color::TRANSPARENT);
        for (st, out_w, rgb) in outside_strokes {
            let share = self.acquire_scratch(rctx.device, ww, wh, self.formats.map);
            self.dispatch_style_pass(
                rctx,
                encoder,
                StylePassKind::ExtractAlpha,
                &cover.view,
                &lay.view,
                &jfa.view,
                &share.view,
                StyleUniformParams {
                    fx_rect: work_rect,
                    opacity: st.common.opacity.clamp(0.0, 1.0),
                    width_px: out_w,
                    style_op: 3,
                    ..StyleUniformParams::default()
                },
                stats,
            );
            let next_acc = self.acquire_scratch(rctx.device, ww, wh, self.formats.acc);
            self.dispatch_style_pass(
                rctx,
                encoder,
                StylePassKind::Apply,
                &acc.view,
                &base_work.view,
                &share.view,
                &next_acc.view,
                StyleUniformParams {
                    fx_rect: work_rect,
                    color: rgb,
                    blend: st.common.blend,
                    style_op: 7,
                    bitflags: hdr_flag,
                    ..StyleUniformParams::default()
                },
                stats,
            );
            self.release_scratch(ww, wh, self.formats.acc, acc);
            acc = next_acc;
            let next_cover = self.acquire_scratch(rctx.device, ww, wh, self.formats.map);
            self.dispatch_style_pass(
                rctx,
                encoder,
                StylePassKind::ExtractAlpha,
                &cover.view,
                &share.view,
                &dummy,
                &next_cover.view,
                StyleUniformParams { fx_rect: work_rect, style_op: 4, ..StyleUniformParams::default() },
                stats,
            );
            self.release_scratch(ww, wh, self.formats.map, cover);
            self.release_scratch(ww, wh, self.formats.map, share);
            cover = next_cover;
        }
        let final_work = self.acquire_scratch(rctx.device, ww, wh, self.formats.acc);
        self.dispatch_style_pass(
            rctx,
            encoder,
            StylePassKind::Apply,
            &base_work.view,
            &acc.view,
            &cover.view,
            &final_work.view,
            StyleUniformParams { fx_rect: work_rect, style_op: 8, bitflags: hdr_flag, ..StyleUniformParams::default() },
            stats,
        );
        self.release_scratch(ww, wh, self.formats.acc, base_work);
        self.release_scratch(ww, wh, self.formats.acc, acc);
        self.release_scratch(ww, wh, self.formats.map, cover);
        final_work
    }

    #[allow(clippy::too_many_arguments)]
    fn render_native_styled_layer_unit(
        &mut self,
        rctx: &RenderFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        layer: &Layer,
        source: &LayerSource,
        clipped: &[Layer],
        backdrop: Tex,
        dst_rect: Rect,
        world_affine: Affine,
        ancestor_affine: Affine,
        eff_opacity: f32,
        stats: &mut Stats,
    ) -> Result<Tex, Unsupported> {
        let (out_rect, work_rect) = compute_native_style_rects(layer, source, &world_affine, dst_rect, rctx.max_dim);
        if out_rect.is_empty() {
            return Ok(backdrop);
        }
        let (ww, wh) = (work_rect.width(), work_rect.height());
        let (ow, oh) = (out_rect.width(), out_rect.height());
        let dst_ox = (out_rect.x0 - dst_rect.x0) as u32;
        let dst_oy = (out_rect.y0 - dst_rect.y0) as u32;
        let work_ox = (out_rect.x0 - work_rect.x0) as u32;
        let work_oy = (out_rect.y0 - work_rect.y0) as u32;
        let out_extent = wgpu::Extent3d { width: ow, height: oh, depth_or_array_layers: 1 };
        let hdr_flag = if rctx.hdr { SF_HDR } else { 0 };
        let dummy = self.dummy_rgba.view.clone();

        let layer_tex = self.build_style_layer_tex(rctx, encoder, source, clipped, work_rect, world_affine, ancestor_affine, stats)?;
        let before_crop = self.acquire_scratch(rctx.device, ww, wh, self.formats.acc);
        let work_init = self.acquire_scratch(rctx.device, ww, wh, self.formats.acc);
        if work_rect != out_rect {
            clear_target(encoder, &before_crop.view, wgpu::Color::TRANSPARENT);
            clear_target(encoder, &work_init.view, wgpu::Color::TRANSPARENT);
        }
        let backdrop_sub = wgpu::TexelCopyTextureInfo {
            texture: &backdrop.texture,
            mip_level: 0,
            origin: wgpu::Origin3d { x: dst_ox, y: dst_oy, z: 0 },
            aspect: wgpu::TextureAspect::All,
        };
        let work_origin = wgpu::Origin3d { x: work_ox, y: work_oy, z: 0 };
        let before_sub = wgpu::TexelCopyTextureInfo {
            texture: &before_crop.texture,
            mip_level: 0,
            origin: work_origin,
            aspect: wgpu::TextureAspect::All,
        };
        let work_init_sub = wgpu::TexelCopyTextureInfo {
            texture: &work_init.texture,
            mip_level: 0,
            origin: work_origin,
            aspect: wgpu::TextureAspect::All,
        };
        encoder.copy_texture_to_texture(backdrop_sub, before_sub, out_extent);
        encoder.copy_texture_to_texture(backdrop_sub, work_init_sub, out_extent);

        let items: Vec<&Effect> = layer.effects.items.iter().filter(|e| e.enabled()).collect();
        let strokes: Vec<&StrokeFx> = items.iter().filter_map(|e| if let Effect::Stroke(s) = e { Some(s) } else { None }).collect();
        let max_outer_glow_r = items
            .iter()
            .filter_map(|e| if let Effect::OuterGlow(g) = e { Some(photocraft_compose::effects::spread_split(g.size, g.spread).0) } else { None })
            .fold(0.0f32, f32::max);
        let max_out_stroke_w = strokes.iter().map(|st| stroke_widths(st).1).fold(0.0f32, f32::max);
        let max_outside_r = max_outer_glow_r.max(max_out_stroke_w);
        let outside_jfa = (max_outside_r > 0.0).then(|| self.run_style_jfa(rctx, encoder, &layer_tex.view, work_rect, max_outside_r, false, false, stats));

        let mut work = self.apply_style_exterior_passes(rctx, encoder, layer, &items, &layer_tex, work_init, work_rect, outside_jfa.as_ref(), stats);
        let premerge = photocraft_compose::effects::premerges_layer(layer);
        let interior_group = layer.advanced.blend_interior && layer.fill_opacity < 1.0;
        let (mut lay, interior_scaled) =
            self.apply_style_interior_passes(rctx, encoder, layer, &items, &strokes, &layer_tex, &work, work_rect, premerge, interior_group, stats);

        let need_fill_scale = interior_group && !interior_scaled;
        let final_mode = if premerge || layer.blend == BlendMode::PassThrough { BlendMode::Normal } else { layer.blend };
        if max_out_stroke_w > 0.0 {
            let shaped = self.acquire_scratch(rctx.device, ww, wh, self.formats.acc);
            let scale_bf = hdr_flag | SF_MUL_SHAPE_ALPHA | if need_fill_scale { SF_BLEND_INTERIOR } else { 0 };
            self.dispatch_style_pass(
                rctx,
                encoder,
                StylePassKind::Apply,
                &lay.view,
                &layer_tex.view,
                &dummy,
                &shaped.view,
                StyleUniformParams {
                    fx_rect: work_rect,
                    fill_opacity: layer.fill_opacity.clamp(0.0, 1.0),
                    style_op: 5,
                    bitflags: scale_bf,
                    jfa_invert: 1,
                    ..StyleUniformParams::default()
                },
                stats,
            );
            self.release_scratch(ww, wh, self.formats.acc, lay);
            lay = shaped;
            if let Some(jfa) = outside_jfa.as_ref() {
                work = self.apply_style_outside_strokes(rctx, encoder, &strokes, &lay, jfa, work, work_rect, hdr_flag, stats);
            }
            let merged = self.acquire_scratch(rctx.device, ww, wh, self.formats.acc);
            self.dispatch_style_pass(
                rctx,
                encoder,
                StylePassKind::Apply,
                &work.view,
                &lay.view,
                &dummy,
                &merged.view,
                StyleUniformParams { fx_rect: work_rect, blend: final_mode, style_op: 5, bitflags: hdr_flag, jfa_invert: 2, ..StyleUniformParams::default() },
                stats,
            );
            self.release_scratch(ww, wh, self.formats.acc, work);
            work = merged;
        } else {
            let merged = self.acquire_scratch(rctx.device, ww, wh, self.formats.acc);
            let merge_bf = hdr_flag | SF_MUL_SHAPE_ALPHA | if need_fill_scale { SF_BLEND_INTERIOR } else { 0 };
            self.dispatch_style_pass(
                rctx,
                encoder,
                StylePassKind::Apply,
                &work.view,
                &lay.view,
                &layer_tex.view,
                &merged.view,
                StyleUniformParams {
                    fx_rect: work_rect,
                    fill_opacity: layer.fill_opacity.clamp(0.0, 1.0),
                    blend: final_mode,
                    style_op: 5,
                    bitflags: merge_bf,
                    jfa_invert: 2,
                    ..StyleUniformParams::default()
                },
                stats,
            );
            self.release_scratch(ww, wh, self.formats.acc, work);
            work = merged;
        }

        self.release_scratch(ww, wh, self.formats.acc, lay);
        self.release_scratch(ww, wh, self.formats.acc, layer_tex);
        if let Some(jfa) = outside_jfa {
            self.release_scratch(ww, wh, wgpu::TextureFormat::Rgba8Unorm, jfa);
        }

        if eff_opacity < 1.0 - 1e-6 {
            let written = self.acquire_scratch(rctx.device, ww, wh, self.formats.acc);
            self.dispatch_style_pass(
                rctx,
                encoder,
                StylePassKind::Apply,
                &before_crop.view,
                &work.view,
                &dummy,
                &written.view,
                StyleUniformParams { fx_rect: work_rect, opacity: eff_opacity, style_op: 6, bitflags: hdr_flag, ..StyleUniformParams::default() },
                stats,
            );
            let written_sub = wgpu::TexelCopyTextureInfo {
                texture: &written.texture,
                mip_level: 0,
                origin: work_origin,
                aspect: wgpu::TextureAspect::All,
            };
            encoder.copy_texture_to_texture(written_sub, backdrop_sub, out_extent);
            self.release_scratch(ww, wh, self.formats.acc, written);
        } else {
            let final_work_sub = wgpu::TexelCopyTextureInfo {
                texture: &work.texture,
                mip_level: 0,
                origin: work_origin,
                aspect: wgpu::TextureAspect::All,
            };
            encoder.copy_texture_to_texture(final_work_sub, backdrop_sub, out_extent);
        }
        self.release_scratch(ww, wh, self.formats.acc, before_crop);
        self.release_scratch(ww, wh, self.formats.acc, work);
        Ok(backdrop)
    }

    #[allow(clippy::too_many_arguments)]
    fn render_passthrough_group(
        &mut self,
        rctx: &RenderFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        layer: &Layer,
        children: &[Layer],
        backdrop: Tex,
        dst_rect: Rect,
        world_affine: Affine,
        eff_opacity: f32,
        stats: &mut Stats,
    ) -> Result<Tex, Unsupported> {
        let has_mask = layer.mask.as_ref().is_some_and(|m| m.enabled) || layer.vector_mask.as_ref().is_some_and(|v| v.enabled);
        let needs_mix = eff_opacity < 1.0 || has_mask;
        if !needs_mix {
            return self.render_stack(rctx, encoder, children, backdrop, dst_rect, world_affine, false, stats);
        }
        let saved = self.acquire_acc(rctx.device, [dst_rect.width(), dst_rect.height()]);
        encoder.copy_texture_to_texture(
            backdrop.texture.as_image_copy(),
            saved.texture.as_image_copy(),
            wgpu::Extent3d { width: dst_rect.width(), height: dst_rect.height(), depth_or_array_layers: 1 },
        );
        let after = self.render_stack(rctx, encoder, children, backdrop, dst_rect, world_affine, false, stats)?;
        let mask_binding = self.prepare_layer_mask(rctx, encoder, layer, stats)?;
        let mixed = self.acquire_acc(rctx.device, [dst_rect.width(), dst_rect.height()]);
        let after_tr = TexRect {
            tex: after.clone(),
            origin: [dst_rect.x0, dst_rect.y0],
            size: [dst_rect.width(), dst_rect.height()],
            default_pixel: [0.0; 4],
        };
        self.dispatch_compose_pass(
            rctx,
            encoder,
            &saved.view,
            &mixed.view,
            dst_rect,
            None,
            Some(&after_tr),
            mask_binding.as_ref(),
            Affine::IDENTITY,
            BlendMode::Normal,
            eff_opacity,
            1.0,
            CF_PASSTHROUGH_MIX,
            stats,
        );
        self.release_acc(saved);
        self.release_acc(after);
        Ok(mixed)
    }

    #[allow(clippy::too_many_arguments)]
    fn render_clipping_unit(
        &mut self,
        rctx: &RenderFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        base: &Layer,
        base_source: &LayerSource,
        clipped: &[Layer],
        backdrop: Tex,
        dst_rect: Rect,
        base_world_affine: Affine,
        parent_affine: Affine,
        base_opacity: f32,
        stats: &mut Stats,
    ) -> Result<Tex, Unsupported> {
        let mut combined = self.acquire_acc(rctx.device, [dst_rect.width(), dst_rect.height()]);
        self.dispatch_compose_pass(
            rctx,
            encoder,
            &self.dummy_rgba.view.clone(),
            &combined.view,
            dst_rect,
            base_source.solid,
            base_source.tex.as_ref(),
            base_source.mask.as_ref(),
            base_world_affine,
            BlendMode::Normal,
            1.0,
            1.0,
            CF_BLIT_MASKED,
            stats,
        );

        for sib in clipped {
            if !sib.visible {
                continue;
            }
            let pose = layer_local_pose(sib, rctx.frame);
            let sib_op = (sib.opacity * pose.opacity).clamp(0.0, 1.0);
            if sib_op <= 0.0 {
                continue;
            }
            let sib_world = layer_local_affine(sib, rctx.canvas, rctx.frame).then(&parent_affine);
            if !affine_is_identity(&sib_world) && sib_world.inverse().is_none() {
                continue;
            }
            if let LayerContent::Adjustment(adj) = &sib.content {
                combined = self.apply_adjustment_layer(rctx, encoder, sib, adj, combined, dst_rect, sib_world, sib_op, stats)?;
                continue;
            }
            let sib_src = self.prepare_layer_source(rctx, encoder, sib, dst_rect, &sib_world, stats)?;
            let next = self.acquire_acc(rctx.device, [dst_rect.width(), dst_rect.height()]);
            let sib_fill = if sib_src.baked_fill_opacity { 1.0 } else { sib.fill_opacity };
            self.dispatch_compose_pass(
                rctx,
                encoder,
                &combined.view,
                &next.view,
                dst_rect,
                sib_src.solid,
                sib_src.tex.as_ref(),
                sib_src.mask.as_ref(),
                sib_world,
                effective_blend(sib),
                sib_op,
                sib_fill,
                CF_ATOP,
                stats,
            );
            for (sw, sh, sf, st) in sib_src.scratch_returns {
                self.release_scratch(sw, sh, sf, st);
            }
            self.release_acc(combined);
            combined = next;
        }

        let out = self.acquire_acc(rctx.device, [dst_rect.width(), dst_rect.height()]);
        let comb_tr = TexRect {
            tex: combined.clone(),
            origin: [dst_rect.x0, dst_rect.y0],
            size: [dst_rect.width(), dst_rect.height()],
            default_pixel: [0.0; 4],
        };
        let base_fill = if base_source.baked_fill_opacity { 1.0 } else { base.fill_opacity };
        self.dispatch_compose_pass(
            rctx,
            encoder,
            &backdrop.view,
            &out.view,
            dst_rect,
            None,
            Some(&comb_tr),
            None,
            Affine::IDENTITY,
            effective_blend(base),
            base_opacity,
            base_fill,
            0,
            stats,
        );
        self.release_acc(combined);
        self.release_acc(backdrop);
        Ok(out)
    }

    fn prepare_pixel_mask(
        &mut self,
        rctx: &RenderFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        layer_id: Option<LayerId>,
        mask: Option<&LayerMask>,
        stats: &mut Stats,
    ) -> Result<Option<MaskBinding>, Unsupported> {
        let Some(m) = mask.filter(|m| m.enabled) else {
            return Ok(None);
        };
        let default_val = m.surface.default_pixel().first().copied().unwrap_or(1.0).clamp(0.0, 1.0);
        let feather_sigma = photocraft_compose::masks::feather_sigma(m.feather);
        let feather_rad = if feather_sigma > 0.0 { feather_sigma * 2.0 } else { 0.0 };
        let tex = self.upload_mask_surface(rctx, encoder, layer_id, &m.surface, CachedTexRole::PixelMask, feather_rad, stats)?;
        Ok(Some(MaskBinding { tex, density: m.density, default_val, linked: m.linked }))
    }

    fn prepare_layer_mask(
        &mut self,
        rctx: &RenderFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        layer: &Layer,
        stats: &mut Stats,
    ) -> Result<Option<MaskBinding>, Unsupported> {
        if layer.vector_mask.as_ref().is_some_and(|v| v.enabled)
            && let Some(combined) = photocraft_compose::masks::combined_mask(layer, rctx.canvas)
        {
            let default_val = combined.default_pixel().first().copied().unwrap_or(1.0).clamp(0.0, 1.0);
            let linked = layer
                .mask
                .as_ref()
                .filter(|m| m.enabled)
                .map_or_else(|| layer.vector_mask.as_ref().is_none_or(|v| v.linked), |m| m.linked);
            let tex = self.upload_mask_surface(rctx, encoder, None, &combined, CachedTexRole::VectorCombinedMask, 0.0, stats)?;
            return Ok(Some(MaskBinding { tex, density: 1.0, default_val, linked }));
        }
        let inc_layer_id = layer.video.is_none().then_some(layer.id);
        self.prepare_pixel_mask(rctx, encoder, inc_layer_id, layer.mask.as_ref(), stats)
    }

    fn bake_hybrid_effects_layer(
        &mut self,
        rctx: &RenderFrameCtx<'_>,
        layer: &Layer,
        stats: &mut Stats,
    ) -> Result<LayerSource, Unsupported> {
        let has_fx = photocraft_compose::effects::has_effects(layer);
        let region = if has_fx {
            tight_effect_region_for_layer(rctx.doc, layer, rctx.canvas, rctx.frame)
        } else {
            rctx.canvas
        };
        if region.is_empty() {
            return Ok(LayerSource { solid: None, tex: None, mask: None, baked_fill_opacity: true, scratch_returns: Vec::new() });
        }
        if region.width() > rctx.max_dim || region.height() > rctx.max_dim {
            return Err(Unsupported(format!(
                "anim-gpu: hybrid effect region {}x{} exceeds max texture side {}",
                region.width(),
                region.height(),
                rctx.max_dim
            )));
        }
        let skip_cache = rctx.is_interactive_draft
            && (layer.has_active_anim_fx() || layer.has_active_anim_puppet());
        let (bake_fp, pins, readable) = hybrid_effects_fingerprint_and_pins(rctx, layer);
        let key = SurfaceCacheKey {
            doc_id: rctx.doc.id,
            surface_fp: bake_fp,
            bounds: [region.x0, region.y0, region.x1, region.y1],
            role: CachedTexRole::HybridBake(layer.id.0),
        };
        if !skip_cache && readable && let Some(hit) = self.cache_lookup(key) {
            return Ok(LayerSource { solid: None, tex: Some(hit), mask: None, baked_fill_opacity: true, scratch_returns: Vec::new() });
        }

        let mut baked_layer = layer.clone();
        baked_layer.opacity = 1.0;
        baked_layer.blend = BlendMode::Normal;
        baked_layer.clipped = false;
        baked_layer.visible = true;
        strip_transform_motion(&mut baked_layer);
        let sub = build_hybrid_sub_doc(rctx.doc, baked_layer);
        let buf = photocraft_compose::render_at_frame(&sub, region, rctx.frame);
        let (tr, tex_bytes) = upload_straight_buffer(
            rctx.device,
            rctx.queue,
            "pc_anim_hybrid_fx",
            &buf,
            rctx.doc.depth != SampleType::U8,
            self.formats.supports_rgba16f_sample,
        )?;
        stats.tiles_uploaded = stats.tiles_uploaded.saturating_add(1);
        stats.bytes_uploaded = stats.bytes_uploaded.saturating_add(tex_bytes as usize);
        if !skip_cache && readable {
            self.cache_insert(key, tr.clone(), tex_bytes, pins);
        }
        Ok(LayerSource { solid: None, tex: Some(tr), mask: None, baked_fill_opacity: true, scratch_returns: Vec::new() })
    }

    fn bake_hybrid_fill_layer(
        &mut self,
        rctx: &RenderFrameCtx<'_>,
        layer: &Layer,
        stats: &mut Stats,
    ) -> Result<Option<TexRect>, Unsupported> {
        let region = rctx.canvas;
        if region.is_empty() {
            return Ok(None);
        }
        if region.width() > rctx.max_dim || region.height() > rctx.max_dim {
            return Err(Unsupported(format!(
                "anim-gpu: hybrid fill region {}x{} exceeds max texture side {}",
                region.width(),
                region.height(),
                rctx.max_dim
            )));
        }
        let (bake_fp, pins, readable) = hybrid_fill_fingerprint_and_pins(rctx.doc, layer);
        let key = SurfaceCacheKey {
            doc_id: rctx.doc.id,
            surface_fp: bake_fp,
            bounds: [region.x0, region.y0, region.x1, region.y1],
            role: CachedTexRole::HybridBake(layer.id.0),
        };
        if readable && let Some(hit) = self.cache_lookup(key) {
            return Ok(Some(hit));
        }

        let mut rest_layer = layer.clone();
        rest_layer.opacity = 1.0;
        rest_layer.fill_opacity = 1.0;
        rest_layer.blend = BlendMode::Normal;
        rest_layer.clipped = false;
        rest_layer.visible = true;
        rest_layer.mask = None;
        rest_layer.vector_mask = None;
        rest_layer.effects = Default::default();
        rest_layer.anim_motion = None;
        rest_layer.anim_fx = None;
        rest_layer.anim_puppet = None;
        let sub = build_hybrid_sub_doc(rctx.doc, rest_layer);
        let buf = photocraft_compose::render_at_frame(&sub, region, rctx.frame);
        let (tr, tex_bytes) = upload_straight_buffer(
            rctx.device,
            rctx.queue,
            "pc_anim_hybrid_fill",
            &buf,
            rctx.doc.depth != SampleType::U8,
            self.formats.supports_rgba16f_sample,
        )?;
        stats.tiles_uploaded = stats.tiles_uploaded.saturating_add(1);
        stats.bytes_uploaded = stats.bytes_uploaded.saturating_add(tex_bytes as usize);
        if readable {
            self.cache_insert(key, tr.clone(), tex_bytes, pins);
        }
        Ok(Some(tr))
    }

    fn prepare_layer_source(
        &mut self,
        rctx: &RenderFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        layer: &Layer,
        parent_dst_rect: Rect,
        world_affine: &Affine,
        stats: &mut Stats,
    ) -> Result<LayerSource, Unsupported> {
        if !matches!(layer.content, LayerContent::Group(_) | LayerContent::Adjustment(_))
            && ((photocraft_compose::effects::has_effects(layer) && !layer_effects_native_gpu(layer)) || layer.frame.is_some())
        {
            return self.bake_hybrid_effects_layer(rctx, layer, stats);
        }

        let mut scratch_returns = Vec::new();
        let mut solid: Option<[f32; 4]> = None;
        let mut tex: Option<TexRect> = None;
        let mut mask_override: Option<MaskBinding> = None;

        match &layer.content {
            LayerContent::Group(g) => {
                let child_rect = isolated_group_rect(layer, world_affine, rctx.canvas, parent_dst_rect, rctx.max_dim);
                let child_acc = self.acquire_cleared_acc(rctx.device, encoder, [child_rect.width(), child_rect.height()]);
                let done = self.render_stack(rctx, encoder, &g.children, child_acc, child_rect, Affine::IDENTITY, true, stats)?;
                let tr = TexRect {
                    tex: done.clone(),
                    origin: [child_rect.x0, child_rect.y0],
                    size: [child_rect.width(), child_rect.height()],
                    default_pixel: [0.0; 4],
                };
                scratch_returns.push((child_rect.width(), child_rect.height(), self.formats.acc, done));
                tex = Some(tr);
            }
            LayerContent::Fill(Fill::Solid(c)) => {
                let rgb = c.to_rgb();
                solid = Some([rgb[0], rgb[1], rgb[2], c.alpha]);
            }
            LayerContent::Fill(Fill::Gradient { .. } | Fill::Pattern { .. }) => {
                let baked = self.bake_hybrid_fill_layer(rctx, layer, stats)?;
                if layer.has_active_anim_puppet()
                    && let Some(rest_tr) = baked.as_ref()
                {
                    let linked_mask = layer.mask.as_ref().filter(|m| m.enabled && m.linked && !layer.vector_mask.as_ref().is_some_and(|v| v.enabled));
                    if let Some(mut p_out) = self.run_puppet_pass(rctx, encoder, layer, rest_tr, linked_mask, stats)? {
                        scratch_returns.append(&mut p_out.returns);
                        tex = Some(p_out.deformed);
                        mask_override = p_out.mask;
                    } else {
                        tex = baked;
                    }
                } else {
                    tex = baked;
                }
            }
            _ => {
                if let Some(surf) = layer.surface() {
                    let inc_layer_id = layer.video.is_none().then_some(layer.id);
                    let uploaded = self.upload_content_surface(rctx, inc_layer_id, surf, stats)?;
                    if layer.has_active_anim_puppet()
                        && let Some(rest_tr) = uploaded.as_ref()
                    {
                        let linked_mask = layer.mask.as_ref().filter(|m| m.enabled && m.linked && !layer.vector_mask.as_ref().is_some_and(|v| v.enabled));
                        if let Some(mut p_out) = self.run_puppet_pass(rctx, encoder, layer, rest_tr, linked_mask, stats)? {
                            scratch_returns.append(&mut p_out.returns);
                            tex = Some(p_out.deformed);
                            mask_override = p_out.mask;
                        } else {
                            tex = uploaded;
                        }
                    } else {
                        tex = uploaded;
                    }
                    if tex.is_none() {
                        let dp = surface_default_rgba(surf);
                        if dp[3] > 0.0 {
                            solid = Some(dp);
                        }
                    }
                }
            }
        }

        let mask = match mask_override {
            Some(m) => Some(m),
            None => self.prepare_layer_mask(rctx, encoder, layer, stats)?,
        };

        // Run procedural Anim FX chain in rest-pose space if active with non-zero envelope.
        if let Some(fx) = effective_anim_fx(layer, rctx.frame).filter(|f| f.is_active()) {
            let (_, env) = fx.timing.eval_time_and_envelope_stepped(rctx.frame, rctx.fps, rctx.duration, rctx.timeline_step);
            if env > 1e-6 {
                let (linked_m, remaining_m) = match mask {
                    Some(m) if m.linked => (Some(m), None),
                    other => (None, other),
                };
                if let Some((fx_tr, ret)) =
                    self.run_anim_fx_chain(rctx, encoder, layer, &fx, env, solid, tex.as_ref(), linked_m.as_ref(), world_affine, stats)?
                {
                    scratch_returns.push(ret);
                    return Ok(LayerSource { solid: None, tex: Some(fx_tr), mask: remaining_m, baked_fill_opacity: false, scratch_returns });
                }
                return Ok(LayerSource { solid, tex, mask: linked_m.or(remaining_m), baked_fill_opacity: false, scratch_returns });
            }
        }

        Ok(LayerSource { solid, tex, mask, baked_fill_opacity: false, scratch_returns })
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_compose_pass(
        &mut self,
        rctx: &RenderFrameCtx<'_>,
        encoder: &mut wgpu::CommandEncoder,
        backdrop_view: &wgpu::TextureView,
        dst_view: &wgpu::TextureView,
        dst_rect: Rect,
        solid: Option<[f32; 4]>,
        src: Option<&TexRect>,
        mask: Option<&MaskBinding>,
        world_affine: Affine,
        blend: BlendMode,
        opacity: f32,
        fill_opacity: f32,
        extra_flags: u32,
        stats: &mut Stats,
    ) {
        let mut flags = extra_flags;
        if rctx.hdr {
            flags |= CF_HDR;
        }
        let (src_org, src_sz, solid_color) = if let Some(c) = solid {
            flags |= CF_SOLID;
            ([0, 0], [0, 0], c)
        } else if let Some(s) = src {
            flags |= CF_HAS_SRC;
            (s.origin, s.size, s.default_pixel)
        } else {
            ([0, 0], [0, 0], [0.0; 4])
        };

        let (inv0, inv1) = if !affine_is_identity(&world_affine)
            && let Some(inv) = world_affine.inverse()
        {
            flags |= CF_HAS_AFFINE;
            let [a, b, c, d, e, f] = inv.m;
            ([a as f32, c as f32, e as f32, 0.0], [b as f32, d as f32, f as f32, 0.0])
        } else {
            ([1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0])
        };

        let (m_org, m_sz, m_density, m_default) = if let Some(m) = mask {
            flags |= CF_HAS_MASK;
            if m.linked {
                flags |= CF_MASK_LINKED;
            }
            if let Some(mt) = &m.tex {
                flags |= CF_MASK_TEX;
                (mt.origin, mt.size, m.density, m.default_val)
            } else {
                ([0, 0], [0, 0], m.density, m.default_val)
            }
        } else {
            ([0, 0], [0, 0], 1.0, 1.0)
        };

        let mut bytes = Vec::with_capacity(128);
        write_f32s(
            &mut bytes,
            &[
                dst_rect.x0 as f32,
                dst_rect.y0 as f32,
                dst_rect.width() as f32,
                dst_rect.height() as f32,
                src_org[0] as f32,
                src_org[1] as f32,
                src_sz[0] as f32,
                src_sz[1] as f32,
                m_org[0] as f32,
                m_org[1] as f32,
                m_sz[0] as f32,
                m_sz[1] as f32,
                inv0[0],
                inv0[1],
                inv0[2],
                inv0[3],
                inv1[0],
                inv1[1],
                inv1[2],
                inv1[3],
                solid_color[0],
                solid_color[1],
                solid_color[2],
                solid_color[3],
                opacity.clamp(0.0, 1.0),
                fill_opacity.clamp(0.0, 1.0),
                m_density.clamp(0.0, 1.0),
                m_default.clamp(0.0, 1.0),
            ],
        );
        let mode_u = mode_index(blend).max(0) as u32;
        write_u32s(&mut bytes, &[mode_u, flags, 0, 0]);
        let ubuf = self.acquire_uniform_buf(rctx, "pc_anim_compose_u", &bytes);
        let src_view = if solid.is_some() {
            &self.dummy_rgba.view
        } else {
            src.map_or(&self.dummy_rgba.view, |s| &s.tex.view)
        };
        let m_view = mask.and_then(|m| m.tex.as_ref()).map_or(&self.dummy_r.view, |mt| &mt.tex.view);
        let bg = rctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pc_anim_compose_bg"),
            layout: &self.pipes.compose_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(backdrop_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(src_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(m_view) },
                wgpu::BindGroupEntry { binding: 10, resource: ubuf.as_entire_binding() },
            ],
        });
        draw_fullscreen(encoder, dst_view, &self.pipes.compose, &bg, "pc_anim_compose");
        stats.passes += 1;
    }
}

fn acc_texel_bytes(format: wgpu::TextureFormat) -> u64 {
    match format {
        wgpu::TextureFormat::Rgba32Float => 16,
        wgpu::TextureFormat::Rgba16Float => 8,
        _ => 4,
    }
}

fn collect_visible_units(layers: &[Layer]) -> Vec<(&Layer, &[Layer])> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < layers.len() {
        let base = &layers[i];
        let mut j = i + 1;
        while j < layers.len() && layers[j].clipped && !base.clipped {
            j += 1;
        }
        if base.visible && !base.matte_hidden {
            out.push((base, &layers[i + 1..j]));
        }
        i = j.max(i + 1);
    }
    out
}

fn layer_tree_is_static(layer: &Layer, frame: usize, depth: usize) -> bool {
    if depth > MAX_GROUP_DEPTH {
        return false;
    }
    if !layer.visible {
        return true;
    }
    if layer.video.is_some()
        || effective_anim_fx(layer, frame).is_some_and(|f| f.is_active())
        || layer.has_active_anim_motion()
        || layer.has_active_anim_puppet()
        || layer.track_matte.is_some()
        || layer.matte_hidden
        || matches!(layer.content, LayerContent::Adjustment(_))
    {
        return false;
    }
    match &layer.content {
        LayerContent::Group(g) => g.children.iter().all(|c| layer_tree_is_static(c, frame, depth + 1)),
        _ => true,
    }
}

fn layer_unit_is_static(base: &Layer, clipped: &[Layer], frame: usize) -> bool {
    layer_tree_is_static(base, frame, 0) && clipped.iter().all(|c| layer_tree_is_static(c, frame, 0))
}

fn layer_has_non_normal_passthrough_descendant(layer: &Layer, frame: usize, depth: usize) -> bool {
    if depth > MAX_GROUP_DEPTH {
        return true;
    }
    if !layer.visible {
        return false;
    }
    if effective_blend(layer) != BlendMode::Normal {
        return true;
    }
    if let LayerContent::Group(g) = &layer.content
        && !is_isolated_group(layer, false, &Affine::IDENTITY, frame)
    {
        return g
            .children
            .iter()
            .any(|c| layer_has_non_normal_passthrough_descendant(c, frame, depth + 1));
    }
    false
}

#[derive(Clone, Copy)]
enum StylePassKind {
    JfaSeed,
    JfaStep,
    ExtractAlpha,
    Apply,
    TrackMatteMix,
}

fn style_blur_sigma(bw: f32, is_interactive_draft: bool) -> f32 {
    let sigma = bw * 0.816;
    if is_interactive_draft { sigma.min(16.0) } else { sigma }
}

fn track_matte_mode_u32(mode: photocraft_doc::TrackMatteMode) -> u32 {
    match mode {
        photocraft_doc::TrackMatteMode::None | photocraft_doc::TrackMatteMode::Alpha => 0,
        photocraft_doc::TrackMatteMode::AlphaInverted => 1,
        photocraft_doc::TrackMatteMode::Luma => 2,
        photocraft_doc::TrackMatteMode::LumaInverted => 3,
    }
}

/// Ancestor-only world affine of `layer_id` (excludes `layer_id`'s own local affine because
/// `render_layer_unit` composes `layer_local_affine` onto `ancestor_affine`).
fn ancestor_world_affine(doc: &Document, layer_id: LayerId, frame: usize) -> Affine {
    let Some(path) = doc.path_of(layer_id) else {
        return Affine::IDENTITY;
    };
    let canvas = doc.bounds();
    let mut world = Affine::IDENTITY;
    for len in 1..path.len() {
        let Some(prefix) = path.get(..len) else {
            break;
        };
        let Some(ancestor) = doc.layer_at(prefix) else {
            break;
        };
        let local = layer_local_affine(ancestor, canvas, frame);
        if !affine_is_identity(&local) {
            world = local.then(&world);
        }
    }
    world
}

#[derive(Clone, Copy)]
struct StyleUniformParams {
    fx_rect: Rect,
    dst_origin: [i32; 2],
    shift: [f32; 2],
    color: [f32; 3],
    opacity: f32,
    fill_opacity: f32,
    range_inv: f32,
    noise_amount: f32,
    see_through: f32,
    width_px: f32,
    step_px: f32,
    blend: BlendMode,
    style_op: u32,
    bitflags: u32,
    jfa_invert: u32,
}

impl Default for StyleUniformParams {
    fn default() -> Self {
        Self {
            fx_rect: Rect::EMPTY,
            dst_origin: [0, 0],
            shift: [0.0, 0.0],
            color: [0.0; 3],
            opacity: 1.0,
            fill_opacity: 1.0,
            range_inv: 1.0,
            noise_amount: 0.0,
            see_through: 0.0,
            width_px: 0.0,
            step_px: 1.0,
            blend: BlendMode::Normal,
            style_op: 0,
            bitflags: 0,
            jfa_invert: 0,
        }
    }
}

fn join_rect(a: Rect, b: Rect) -> Rect {
    if a.is_empty() {
        b
    } else if b.is_empty() {
        a
    } else {
        a.union(&b)
    }
}

fn clamp_work_rect_around(work: Rect, out_rect: Rect, max_dim: u32) -> Rect {
    let max_d = i32::try_from(max_dim).unwrap_or(i32::MAX).max(1);
    let (x0, x1) = if work.width() > max_dim {
        let ow = out_rect.width() as i32;
        if ow >= max_d {
            (out_rect.x0, out_rect.x0.saturating_add(max_d))
        } else {
            let extra = max_d - ow;
            let left = extra / 2;
            let right = extra - left;
            (out_rect.x0.saturating_sub(left), out_rect.x1.saturating_add(right))
        }
    } else {
        (work.x0, work.x1)
    };
    let (y0, y1) = if work.height() > max_dim {
        let oh = out_rect.height() as i32;
        if oh >= max_d {
            (out_rect.y0, out_rect.y0.saturating_add(max_d))
        } else {
            let extra = max_d - oh;
            let top = extra / 2;
            let bottom = extra - top;
            (out_rect.y0.saturating_sub(top), out_rect.y1.saturating_add(bottom))
        }
    } else {
        (work.y0, work.y1)
    };
    Rect::new(x0, y0, x1, y1)
}

fn compute_native_style_rects(layer: &Layer, source: &LayerSource, world_affine: &Affine, dst_rect: Rect, max_dim: u32) -> (Rect, Rect) {
    let out_rect = compute_native_style_fx_rect(layer, source, world_affine, dst_rect);
    if out_rect.is_empty() {
        return (Rect::EMPTY, Rect::EMPTY);
    }
    let pad = photocraft_compose::effects::margin(layer).clamp(0, 128);
    let work_rect = clamp_work_rect_around(out_rect.inflate(pad), out_rect, max_dim);
    (out_rect, work_rect)
}

fn compute_native_style_fx_rect(layer: &Layer, source: &LayerSource, world_affine: &Affine, dst_rect: Rect) -> Rect {
    let m = photocraft_compose::effects::margin(layer);
    let base = if source.solid.is_some() {
        if let Some(mask) = &source.mask
            && mask.default_val <= 0.0
            && let Some(mt) = &mask.tex
        {
            let r = Rect::new(mt.origin[0], mt.origin[1], mt.origin[0] + mt.size[0] as i32, mt.origin[1] + mt.size[1] as i32);
            if mask.linked && !affine_is_identity(world_affine) {
                transform_rect_bounds(r, world_affine)
            } else {
                r
            }
        } else {
            dst_rect
        }
    } else if let Some(tr) = &source.tex {
        if tr.default_pixel[3] > 0.0 {
            dst_rect
        } else {
            let r = Rect::new(tr.origin[0], tr.origin[1], tr.origin[0] + tr.size[0] as i32, tr.origin[1] + tr.size[1] as i32);
            if affine_is_identity(world_affine) {
                r
            } else {
                transform_rect_bounds(r, world_affine)
            }
        }
    } else {
        Rect::EMPTY
    };
    if base.is_empty() {
        Rect::EMPTY
    } else {
        base.inflate(m).intersect(&dst_rect)
    }
}

fn tight_effect_region_for_layer(doc: &Document, layer: &Layer, canvas: Rect, frame: usize) -> Rect {
    let m = photocraft_compose::effects::margin(layer);
    if !layer.advanced.transparency_shapes || matches!(layer.content, LayerContent::Fill(_)) {
        return canvas;
    }
    let unbounded = Rect::new(i32::MIN / 4, i32::MIN / 4, i32::MAX / 4, i32::MAX / 4);
    let mut base = if layer.frame.is_some() {
        photocraft_compose::layer_bounds(layer, canvas)
    } else {
        photocraft_compose::layer_bounds(layer, unbounded)
    };
    if layer.has_active_anim_puppet()
        && let Some(solved) = solve_puppet_mesh_at(layer, frame)
        && let Some(pb) = deformed_mesh_rect(&solved.deformed_verts, u32::MAX)
    {
        base = join_rect(base, pb);
    }
    if layer.has_active_anim_fx() {
        let fps = doc.timeline.as_ref().map_or(24.0, |t| t.fps);
        base = join_rect(base, anim_fx_bounds_for_doc_at(Some(doc), layer, canvas, frame, fps));
    }
    if base.is_empty() {
        Rect::EMPTY
    } else {
        base.inflate(m).intersect(&canvas)
    }
}

fn effect_is_native_gpu(e: &Effect) -> bool {
    match e {
        Effect::DropShadow(s) => {
            s.contour == Contour::Linear
                && s.common.blend != BlendMode::Dissolve
                && photocraft_compose::effects::spread_split(s.size, s.spread).0 <= 120.0
        }
        Effect::OuterGlow(g) | Effect::InnerGlow(g) => {
            matches!(g.paint, FxPaint::Color(_))
                && g.technique == GlowTechnique::Softer
                && g.contour == Contour::Linear
                && g.common.blend != BlendMode::Dissolve
                && photocraft_compose::effects::spread_split(g.size, g.spread).0 <= 120.0
        }
        Effect::Stroke(st) => {
            matches!(st.paint, FxPaint::Color(_))
                && st.common.blend != BlendMode::Dissolve
                && st.size.is_finite()
                && st.size <= 120.0
        }
        Effect::ColorOverlay { common, .. } => common.blend != BlendMode::Dissolve,
        _ => false,
    }
}

/// Returns `true` when `layer`'s active Layer Effects can execute natively on GPU in
/// [`AnimGpuRenderer`] (Drop Shadow, Outer Glow, Inner Glow, solid Stroke <= 120px, and Color
/// Overlay with non-Dissolve blend modes, linear contours, and standard transparency shape).
pub fn layer_effects_native_gpu(layer: &Layer) -> bool {
    photocraft_compose::effects::has_effects(layer)
        && layer.frame.is_none()
        && layer.vector_mask.as_ref().is_none_or(|v| !v.enabled || v.path.is_empty())
        && !layer.advanced.layer_mask_hides_effects
        && !layer.advanced.vector_mask_hides_effects
        && layer.advanced.transparency_shapes
        && layer.blend != BlendMode::Dissolve
        && photocraft_compose::effect_outline(layer).is_none()
        && layer.effects.items.iter().filter(|e| e.enabled()).all(effect_is_native_gpu)
}

fn layers_have_styled_video(layers: &[Layer], ancestor_styled: bool, depth: usize) -> bool {
    if depth > MAX_GROUP_DEPTH {
        return false;
    }
    for l in layers.iter().filter(|l| l.visible) {
        let styled = ancestor_styled || layer_effects_native_gpu(l);
        if styled && l.video.is_some() {
            return true;
        }
        if let LayerContent::Group(g) = &l.content
            && layers_have_styled_video(&g.children, styled, depth + 1)
        {
            return true;
        }
    }
    false
}

/// Returns `true` when `doc` has a timeline and a visible frame-by-frame video layer (or one of
/// its ancestor groups) carries native-GPU-compatible Layer Effects.
pub fn doc_has_styled_video_layer(doc: &Document) -> bool {
    doc.timeline.is_some() && layers_have_styled_video(&doc.layers, false, 0)
}

/// Returns `true` when `doc` should route through [`AnimGpuRenderer`].
pub fn uses_anim_gpu(doc: &Document) -> bool {
    doc.has_active_anim_fx()
        || doc.has_active_anim_motion()
        || doc.has_active_anim_puppet()
        || doc_has_styled_video_layer(doc)
        || doc.has_active_track_matte()
        || doc.has_matte_hidden_layers()
}

fn layer_unit_normal_isolated(base: &Layer, clipped: &[Layer], frame: usize) -> bool {
    let has_clipped = clipped.iter().any(|c| c.visible);
    if photocraft_compose::effects::has_effects(base) || effective_blend(base) != BlendMode::Normal {
        return false;
    }
    if let LayerContent::Group(g) = &base.content
        && !is_isolated_group(base, has_clipped, &Affine::IDENTITY, frame)
    {
        return g
            .children
            .iter()
            .all(|c| !layer_has_non_normal_passthrough_descendant(c, frame, 1));
    }
    true
}

fn hash_static_layer_tree(
    layer: &Layer,
    frame: usize,
    canvas: Rect,
    depth: usize,
    h: &mut DefaultHasher,
    pins: &mut Vec<Weak<Tile>>,
    readable: &mut bool,
) {
    if depth > MAX_GROUP_DEPTH {
        *readable = false;
        return;
    }
    (layer.id.0, layer.visible, layer.clipped, layer.blend, layer.opacity.to_bits(), layer.fill_opacity.to_bits(), layer.track_matte, layer.matte_hidden).hash(h);
    if !layer.visible {
        return;
    }
    let pose = layer_local_pose(layer, frame);
    pose.opacity.to_bits().hash(h);
    for c in layer_local_affine(layer, canvas, frame).m {
        (if c.is_nan() || c == 0.0 { 0.0f64.to_bits() } else { c.to_bits() }).hash(h);
    }
    format!("{:?}", layer.effects).hash(h);
    format!("{:?}", layer.frame).hash(h);
    format!("{:?}", layer.vector_mask).hash(h);
    if let Some(m) = &layer.mask {
        (m.enabled, m.linked, m.density.to_bits(), m.feather.to_bits()).hash(h);
        let (fp, p, r) = surface_fingerprint_and_pins(&m.surface);
        fp.hash(h);
        pins.extend(p);
        *readable &= r;
    }
    match &layer.content {
        LayerContent::Group(g) => {
            1u8.hash(h);
            g.children.len().hash(h);
            for child in &g.children {
                hash_static_layer_tree(child, frame, canvas, depth + 1, h, pins, readable);
            }
        }
        _ => {
            if let Some(s) = layer.surface() {
                2u8.hash(h);
                let (fp, p, r) = surface_fingerprint_and_pins(s);
                fp.hash(h);
                pins.extend(p);
                *readable &= r;
            } else {
                3u8.hash(h);
                format!("{:?}", layer.content).hash(h);
            }
        }
    }
}

fn static_run_fingerprint_and_pins(
    rctx: &RenderFrameCtx<'_>,
    units: &[(&Layer, &[Layer])],
    dst_rect: Rect,
    ancestor_affine: Affine,
) -> (u64, Vec<Weak<Tile>>, bool) {
    static_run_fingerprint_and_pins_inner(rctx.doc, units, dst_rect, ancestor_affine, rctx.frame, rctx.hdr)
}

fn static_run_fingerprint_and_pins_inner(
    doc: &Document,
    units: &[(&Layer, &[Layer])],
    dst_rect: Rect,
    ancestor_affine: Affine,
    frame: usize,
    hdr: bool,
) -> (u64, Vec<Weak<Tile>>, bool) {
    let mut h = DefaultHasher::new();
    let mut pins = Vec::new();
    let mut readable = true;
    (
        doc.size.width,
        doc.size.height,
        doc.mode,
        doc.depth,
        hdr,
        doc.global_light.angle.to_bits(),
        doc.global_light.altitude.to_bits(),
        [dst_rect.x0, dst_rect.y0, dst_rect.x1, dst_rect.y1],
        units.len(),
    )
        .hash(&mut h);
    for c in ancestor_affine.m {
        (if c.is_nan() || c == 0.0 { 0.0f64.to_bits() } else { c.to_bits() }).hash(&mut h);
    }
    hash_doc_pattern_state(doc, &mut h, &mut pins, &mut readable);
    let canvas = doc.bounds();
    for &(base, clipped) in units {
        hash_static_layer_tree(base, frame, canvas, 0, &mut h, &mut pins, &mut readable);
        clipped.len().hash(&mut h);
        for c in clipped {
            hash_static_layer_tree(c, frame, canvas, 0, &mut h, &mut pins, &mut readable);
        }
    }
    (h.finish(), pins, readable)
}

// ---- Validation Helpers --------------------------------------------------------------------

fn validate_document_inner(
    doc: &Document,
    frame: usize,
    max_dim: u32,
    supports_r32f_lut: bool,
    supports_rgba16f_sample: bool,
    require_active_anim: bool,
) -> Result<(), Unsupported> {
    if doc.mode != ColorMode::Rgb {
        return Err(Unsupported(format!("anim-gpu requires RGB document (got {:?})", doc.mode)));
    }
    if doc.size.width == 0 || doc.size.height == 0 {
        return Err(Unsupported("anim-gpu: empty document".into()));
    }
    if doc.size.width > max_dim || doc.size.height > max_dim {
        return Err(Unsupported(format!("anim-gpu: document {}x{} exceeds max texture side {max_dim}", doc.size.width, doc.size.height)));
    }
    if require_active_anim && !AnimGpuRenderer::uses_anim_gpu(doc) {
        return Err(Unsupported("anim-gpu: no active animation features".into()));
    }
    validate_layers(doc, &doc.layers, doc.bounds(), doc.depth, frame, max_dim, supports_r32f_lut, 0, 0)?;
    validate_anim_fx_ref_layers(doc, frame, max_dim, supports_r32f_lut, supports_rgba16f_sample)?;
    validate_track_matte_sources(doc, frame, max_dim, supports_r32f_lut, supports_rgba16f_sample)
}

/// Evaluates keyframed adjustment channels for `layer` at `frame` when enabled and present.
fn effective_adjustment<'a>(
    layer: &'a Layer,
    adj: &'a photocraft_doc::Adjustment,
    frame: usize,
) -> std::borrow::Cow<'a, photocraft_doc::Adjustment> {
    if let Some(m) = layer.anim_motion.as_deref().filter(|m| m.enabled && m.has_adjustment_keys()) {
        m.eval_adjustment_at(adj, frame)
    } else {
        std::borrow::Cow::Borrowed(adj)
    }
}

/// Computes the GPU JFA jump step schedule for `eff_radius`.
/// Never emits `step > 64` (rejected by `abs(cdx) <= 127.0` in `fs_style_jfa_step`); for radii
/// above 64px, runs two 64px passes followed by 32..1 to reach up to 127px accurately.
fn style_jfa_steps(eff_radius: f32) -> Vec<u32> {
    if eff_radius > 64.0 {
        return vec![64, 64, 32, 16, 8, 4, 2, 1];
    }
    let mut step = (eff_radius.ceil().max(1.0) as u32).next_power_of_two().clamp(1, 64);
    let mut steps = Vec::with_capacity(8);
    while step >= 1 {
        steps.push(step);
        step /= 2;
    }
    steps
}

/// Locates `source_id` in its parent sibling slice and returns its contiguous trailing
/// `clipped == true` siblings so clipped layers on a Track Matte source contribute to the matte.
fn clipped_siblings_of(doc: &Document, source_id: LayerId) -> &[Layer] {
    let Some(path) = doc.path_of(source_id) else {
        return &[];
    };
    let Some((&idx, parent_path)) = path.split_last() else {
        return &[];
    };
    let siblings: &[Layer] = if parent_path.is_empty() {
        &doc.layers
    } else {
        match doc.layer_at(parent_path).and_then(Layer::children) {
            Some(ch) => ch,
            None => return &[],
        }
    };
    let Some(base) = siblings.get(idx) else {
        return &[];
    };
    if base.clipped {
        return &[];
    }
    let start = idx + 1;
    let mut end = start;
    while siblings.get(end).is_some_and(|l| l.clipped) {
        end += 1;
    }
    siblings.get(start..end).unwrap_or(&[])
}

fn validate_track_matte_sources(
    doc: &Document,
    frame: usize,
    max_dim: u32,
    supports_r32f_lut: bool,
    supports_rgba16f_sample: bool,
) -> Result<(), Unsupported> {
    let mut sources = Vec::new();
    for (_, _, l) in doc.walk() {
        if let Some(tm) = l.track_matte.filter(|tm| tm.is_active())
            && !sources.contains(&tm.source)
        {
            sources.push(tm.source);
        }
    }
    for src_id in sources {
        let Some(src) = doc.layer(src_id) else {
            continue;
        };
        if matches!(src.content, LayerContent::Adjustment(_)) {
            continue;
        }
        let clipped = clipped_siblings_of(doc, src_id);
        let has_clipped = clipped.iter().any(|c| c.visible);
        let mut cloned = src.clone();
        cloned.visible = true;
        cloned.matte_hidden = false;
        cloned.clipped = false;
        cloned.blend = BlendMode::Normal;
        let iso_depth = usize::from(matches!(cloned.content, LayerContent::Group(_)));
        validate_layer(doc, &cloned, has_clipped, doc.bounds(), doc.depth, frame, max_dim, supports_r32f_lut, 0, iso_depth)?;
        if !supports_rgba16f_sample && layer_tree_has_high_bit_surface(&cloned, 0) {
            return Err(Unsupported("anim-gpu: U16/F32 Track Matte source requires Rgba16Float sampling".into()));
        }
        for sib in clipped.iter().filter(|c| c.visible) {
            validate_layer(doc, sib, false, doc.bounds(), doc.depth, frame, max_dim, supports_r32f_lut, 0, iso_depth)?;
            if !supports_rgba16f_sample && layer_tree_has_high_bit_surface(sib, 0) {
                return Err(Unsupported("anim-gpu: U16/F32 Track Matte clipped layer requires Rgba16Float sampling".into()));
            }
        }
    }
    Ok(())
}

fn validate_document(
    doc: &Document,
    frame: usize,
    max_dim: u32,
    supports_r32f_lut: bool,
    require_active_anim: bool,
) -> Result<(), Unsupported> {
    validate_document_inner(doc, frame, max_dim, supports_r32f_lut, true, require_active_anim)
}

/// Collects unique non-self `matte_layer` / `occluder_layer` ids used by active Anim FX on visible
/// layers; rejects transformed hybrid-effects layers that use a reference layer.
fn collect_active_ref_layers_in_tree(doc: &Document, layers: &[Layer], frame: usize, depth: usize, refs: &mut Vec<LayerId>) -> Result<(), Unsupported> {
    if depth > MAX_GROUP_DEPTH {
        return Ok(());
    }
    for l in layers.iter().filter(|l| l.visible) {
        if let Some(fx) = effective_anim_fx(l, frame).filter(|f| f.is_active()) {
            let matte = (fx.wave.enabled || fx.turbulence.enabled || fx.line_boil.enabled)
                .then(|| fx.motion_mask.as_ref().filter(|m| m.enabled).and_then(|m| m.matte_layer))
                .flatten();
            let occluder = (fx.light_rays.enabled && fx.light_rays.occluder_strength > 1e-6).then_some(fx.light_rays.occluder_layer).flatten();
            let ids: Vec<LayerId> = [matte, occluder].into_iter().flatten().filter(|id| *id != l.id).collect();
            if !ids.is_empty() {
                let hybrid = !matches!(l.content, LayerContent::Group(_) | LayerContent::Adjustment(_))
                    && ((photocraft_compose::effects::has_effects(l) && !layer_effects_native_gpu(l)) || l.frame.is_some());
                if hybrid && !affine_is_identity(&layer_world_affine(doc, l.id, frame)) {
                    return Err(Unsupported("anim-gpu: transformed hybrid layer with Anim FX reference layer".into()));
                }
                for id in ids {
                    if !refs.contains(&id) {
                        refs.push(id);
                    }
                }
            }
        }
        if let LayerContent::Group(g) = &l.content {
            collect_active_ref_layers_in_tree(doc, &g.children, frame, depth + 1, refs)?;
        }
    }
    Ok(())
}

fn layer_tree_has_high_bit_surface(layer: &Layer, depth: usize) -> bool {
    layers_have_high_bit_surface(std::slice::from_ref(layer), depth)
}

/// Validates hidden reference layers up front so an unsupported matte/occluder never fails mid-render
/// (which would wipe the GPU caches every frame).
fn validate_anim_fx_ref_layers(
    doc: &Document,
    frame: usize,
    max_dim: u32,
    supports_r32f_lut: bool,
    supports_rgba16f_sample: bool,
) -> Result<(), Unsupported> {
    let mut refs = Vec::new();
    collect_active_ref_layers_in_tree(doc, &doc.layers, frame, 0, &mut refs)?;
    for ref_id in refs {
        let Some(ref_layer) = doc.layer(ref_id) else {
            continue;
        };
        if matches!(ref_layer.content, LayerContent::Adjustment(_)) {
            continue;
        }
        let mut cloned = ref_layer.clone();
        cloned.visible = true;
        cloned.opacity = 1.0;
        cloned.blend = BlendMode::Normal;
        cloned.clipped = false;
        strip_anim_fx_recursive(&mut cloned, 0);
        let iso_depth = usize::from(matches!(cloned.content, LayerContent::Group(_)));
        validate_layer(doc, &cloned, false, doc.bounds(), doc.depth, frame, max_dim, supports_r32f_lut, 0, iso_depth)?;
        if !supports_rgba16f_sample && layer_tree_has_high_bit_surface(&cloned, 0) {
            return Err(Unsupported("anim-gpu: U16/F32 Anim FX reference layer requires Rgba16Float sampling".into()));
        }
    }
    Ok(())
}

fn validate_document_with_formats(
    doc: &Document,
    frame: usize,
    max_dim: u32,
    formats: AnimGpuFormats,
    require_active_anim: bool,
) -> Result<(), Unsupported> {
    validate_document_inner(doc, frame, max_dim, formats.supports_r32f_lut, formats.supports_rgba16f_sample, require_active_anim)?;
    if formats.acc == wgpu::TextureFormat::Rgba8Unorm && doc.depth == SampleType::F32 {
        return Err(Unsupported("anim-gpu: F32 document requires float accumulator".into()));
    }
    if !formats.supports_rgba16f_sample && matches!(doc.depth, SampleType::U16 | SampleType::F32) {
        return Err(Unsupported("anim-gpu: U16/F32 document requires Rgba16Float sampling".into()));
    }
    if !formats.supports_rgba16f_sample && layers_have_high_bit_surface(&doc.layers, 0) {
        return Err(Unsupported("anim-gpu: U16/F32 layer surface requires Rgba16Float sampling".into()));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_layers(
    doc: &Document,
    layers: &[Layer],
    canvas: Rect,
    depth: SampleType,
    frame: usize,
    max_dim: u32,
    supports_r32f_lut: bool,
    group_depth: usize,
    iso_depth: usize,
) -> Result<(), Unsupported> {
    if group_depth > MAX_GROUP_DEPTH {
        return Err(Unsupported(format!("anim-gpu: group nesting exceeds MAX_GROUP_DEPTH ({MAX_GROUP_DEPTH})")));
    }
    let mut i = 0;
    while i < layers.len() {
        let base = &layers[i];
        let mut j = i + 1;
        while j < layers.len() && layers[j].clipped && !base.clipped {
            j += 1;
        }
        let clipped = &layers[i + 1..j];
        if base.visible {
            let has_clipped = clipped.iter().any(|c| c.visible);
            validate_layer(doc, base, has_clipped, canvas, depth, frame, max_dim, supports_r32f_lut, group_depth, iso_depth)?;
            for sib in clipped {
                if sib.visible {
                    validate_layer(doc, sib, false, canvas, depth, frame, max_dim, supports_r32f_lut, group_depth, iso_depth)?;
                }
            }
        }
        i = j.max(i + 1);
    }
    Ok(())
}

fn is_black_rgb(c: &photocraft_color::Color) -> bool {
    let rgb = c.to_rgb();
    rgb[0] <= 0.01 && rgb[1] <= 0.01 && rgb[2] <= 0.01
}

fn exterior_effect_compatible(e: &Effect, layer_blend: BlendMode, has_outside_stroke: bool) -> bool {
    let ok_blend = |b: BlendMode| b == BlendMode::Normal || b == layer_blend;
    match e {
        Effect::DropShadow(s) => ok_blend(s.common.blend) || (s.common.blend == BlendMode::Multiply && is_black_rgb(&s.color)),
        Effect::OuterGlow(g) => ok_blend(g.common.blend),
        Effect::Stroke(st) => stroke_widths(st).1 <= 0.0 || ok_blend(st.common.blend),
        Effect::BevelEmboss(b) => {
            let exterior = match b.style {
                BevelStyle::InnerBevel => false,
                BevelStyle::StrokeEmboss => has_outside_stroke,
                BevelStyle::OuterBevel | BevelStyle::Emboss | BevelStyle::PillowEmboss => true,
            };
            !exterior
                || (ok_blend(b.highlight.blend)
                    && (ok_blend(b.shadow.blend) || (b.shadow.blend == BlendMode::Multiply && is_black_rgb(&b.shadow_color))))
        }
        Effect::InnerShadow(_)
        | Effect::InnerGlow(_)
        | Effect::ColorOverlay { .. }
        | Effect::GradientOverlay { .. }
        | Effect::PatternOverlay { .. }
        | Effect::Satin(_) => true,
    }
}

fn effects_are_hybrid_compatible(l: &Layer) -> bool {
    let layer_blend = effective_blend(l);
    let has_outside_stroke = l
        .effects
        .items
        .iter()
        .filter(|e| e.enabled())
        .any(|e| matches!(e, Effect::Stroke(st) if stroke_widths(st).1 > 0.0));
    l.effects
        .items
        .iter()
        .filter(|e| e.enabled())
        .all(|e| exterior_effect_compatible(e, layer_blend, has_outside_stroke))
}

#[allow(clippy::too_many_arguments)]
fn validate_layer(
    doc: &Document,
    l: &Layer,
    has_clipped: bool,
    canvas: Rect,
    depth: SampleType,
    frame: usize,
    max_dim: u32,
    supports_r32f_lut: bool,
    group_depth: usize,
    iso_depth: usize,
) -> Result<(), Unsupported> {
    if !l.blend_if.is_default() {
        return Err(Unsupported("anim-gpu: Blend If not supported".into()));
    }
    if l.excluded_channels != 0 {
        return Err(Unsupported("anim-gpu: channel restrictions not supported".into()));
    }
    if l.artboard().is_some() {
        return Err(Unsupported("anim-gpu: artboards not supported".into()));
    }
    if l.blend == BlendMode::Dissolve {
        return Err(Unsupported("anim-gpu: Dissolve blend mode not supported".into()));
    }

    let is_group = matches!(l.content, LayerContent::Group(_));
    let has_fx = photocraft_compose::effects::has_effects(l);

    if let LayerContent::Adjustment(adj) = &l.content {
        if has_fx || l.vector_mask.is_some() || l.frame.is_some() || has_clipped {
            return Err(Unsupported("anim-gpu: adjustment layer with effects/vector mask/frame/clipped children not supported".into()));
        }
        let eff_adj = effective_adjustment(l, adj, frame);
        if !adjustment_supported(&eff_adj, ColorMode::Rgb, depth, supports_r32f_lut) {
            return Err(Unsupported("anim-gpu: adjustment not supported on current GPU formats".into()));
        }
        if let Some(m) = l.mask.as_ref().filter(|m| m.enabled) {
            let pad = (photocraft_compose::masks::feather_sigma(m.feather) * 3.0).ceil().clamp(0.0, 96.0) as i32;
            check_surface_bounds_padded(&m.surface, pad, max_dim, "layer mask")?;
        }
        return Ok(());
    }

    if has_fx && !layer_effects_native_gpu(l) {
        if is_group {
            return Err(Unsupported("anim-gpu: group layer effects not supported".into()));
        }
        if !effects_are_hybrid_compatible(l) {
            return Err(Unsupported("anim-gpu: incompatible exterior layer effect blend mode".into()));
        }
        let region = tight_effect_region_for_layer(doc, l, canvas, frame);
        if region.width() > max_dim || region.height() > max_dim {
            return Err(Unsupported(format!("anim-gpu: effect region {}x{} exceeds max texture side {max_dim}", region.width(), region.height())));
        }
    }
    if l.frame.is_some() && is_group {
        return Err(Unsupported("anim-gpu: group frames not supported".into()));
    }

    validate_layer_surfaces_and_anim(l, has_fx, frame, max_dim)?;

    if let LayerContent::Group(g) = &l.content {
        let local_aff = layer_local_affine(l, canvas, frame);
        let iso = is_isolated_group(l, has_clipped, &local_aff, frame);
        let next_iso = iso_depth + usize::from(iso);
        if next_iso > MAX_ISOLATED_GROUP_DEPTH {
            return Err(Unsupported(format!("anim-gpu: isolated group nesting depth exceeds {MAX_ISOLATED_GROUP_DEPTH}")));
        }
        validate_layers(doc, &g.children, canvas, depth, frame, max_dim, supports_r32f_lut, group_depth + 1, next_iso)?;
    }
    Ok(())
}

fn validate_layer_surfaces_and_anim(l: &Layer, has_fx: bool, frame: usize, max_dim: u32) -> Result<(), Unsupported> {
    if let Some(s) = l.surface() {
        check_surface_bounds(s, max_dim, "layer content")?;
    }
    if let Some(m) = l.mask.as_ref().filter(|m| m.enabled) {
        let pad = (photocraft_compose::masks::feather_sigma(m.feather) * 3.0).ceil().clamp(0.0, 96.0) as i32;
        check_surface_bounds_padded(&m.surface, pad, max_dim, "layer mask")?;
    }
    if let Some(fx) = effective_anim_fx(l, frame).filter(|f| f.is_active())
        && let Some(mm) = fx.motion_mask.as_ref().filter(|m| m.enabled)
    {
        let pad = (finite_clamp(mm.feather_px, 0.0, 0.0, MAX_MASK_FEATHER_PX) * 1.5).ceil().clamp(0.0, 96.0) as i32;
        check_surface_bounds_padded(&mm.surface, pad, max_dim, "motion pin mask")?;
    }
    if l.has_active_anim_puppet() {
        let has_puppet_src = l.surface().is_some()
            || matches!(l.content, LayerContent::Fill(Fill::Gradient { .. } | Fill::Pattern { .. }))
            || has_fx
            || l.frame.is_some();
        if !has_puppet_src {
            return Err(Unsupported("anim-gpu: active LayerPuppet requires a raster/cached surface".into()));
        }
        if l.mask.as_ref().is_some_and(|m| m.enabled && m.linked && m.surface.format().channels() != 1) {
            return Err(Unsupported("anim-gpu: unsupported puppet linked mask format".into()));
        }
    }
    Ok(())
}

fn check_surface_bounds(s: &Surface, max_dim: u32, label: &str) -> Result<(), Unsupported> {
    check_surface_bounds_padded(s, 0, max_dim, label)
}

fn check_surface_bounds_padded(s: &Surface, pad: i32, max_dim: u32, label: &str) -> Result<(), Unsupported> {
    let b = photocraft_compose::bounds::content_bounds(s);
    if b.is_empty() {
        return Ok(());
    }
    let padded = if pad > 0 { b.inflate(pad) } else { b };
    if padded.width() > max_dim || padded.height() > max_dim {
        return Err(Unsupported(format!("anim-gpu: {label} {}x{} exceeds max texture side {max_dim}", padded.width(), padded.height())));
    }
    Ok(())
}

fn is_isolated_group(layer: &Layer, has_clipped: bool, world_affine: &Affine, frame: usize) -> bool {
    let has_mask = layer.mask.as_ref().is_some_and(|m| m.enabled) || layer.vector_mask.as_ref().is_some_and(|v| v.enabled);
    let has_fx = effective_anim_fx(layer, frame).is_some_and(|f| f.is_active());
    let has_spatial = !affine_is_identity(world_affine);
    layer.blend != BlendMode::PassThrough
        || layer.fill_opacity < 1.0
        || has_fx
        || has_clipped
        || (has_spatial && has_mask)
        || photocraft_compose::effects::has_effects(layer)
}

fn effective_blend(layer: &Layer) -> BlendMode {
    if layer.blend == BlendMode::PassThrough { BlendMode::Normal } else { layer.blend }
}

fn affine_is_identity(aff: &Affine) -> bool {
    aff.m.iter().zip(Affine::IDENTITY.m).all(|(&a, b)| a.is_finite() && (a - b).abs() < 1e-5)
}

fn layers_have_high_bit_surface(layers: &[Layer], depth: usize) -> bool {
    if depth > MAX_GROUP_DEPTH {
        return false;
    }
    for l in layers {
        if !l.visible {
            continue;
        }
        if l.surface().is_some_and(|s| matches!(s.format().sample, SampleType::U16 | SampleType::F32)) {
            return true;
        }
        if let LayerContent::Group(g) = &l.content
            && layers_have_high_bit_surface(&g.children, depth + 1)
        {
            return true;
        }
    }
    false
}

fn isolated_group_rect(layer: &Layer, world_affine: &Affine, canvas: Rect, fallback: Rect, max_dim: u32) -> Rect {
    if !layer.has_active_anim_motion() && affine_is_identity(world_affine) {
        return fallback;
    }
    let unbounded = Rect::new(i32::MIN / 4, i32::MIN / 4, i32::MAX / 4, i32::MAX / 4);
    let bounds = photocraft_compose::effect_source_bounds(layer, unbounded);
    if bounds.is_empty() || bounds == unbounded {
        return fallback;
    }
    let joined = bounds.union(&canvas);
    if joined.width() <= max_dim && joined.height() <= max_dim {
        joined
    } else if bounds.width() <= max_dim && bounds.height() <= max_dim {
        bounds
    } else {
        fallback
    }
}

// ---- Surface Fingerprinting & Encoding Helpers ---------------------------------------------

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

fn surface_default_rgba(s: &Surface) -> [f32; 4] {
    photocraft_raster::to_rgba(&s.format(), &s.default_pixel())
}

fn encode_content_surface(
    s: &Surface,
    bounds: Rect,
    supports_rgba16f_sample: bool,
) -> Result<(wgpu::TextureFormat, Vec<u8>, [f32; 4], u32), Unsupported> {
    let fmt = s.format();
    let default_px = surface_default_rgba(s);
    let w = bounds.width() as usize;
    let h = bounds.height() as usize;
    let n = w.checked_mul(h).ok_or_else(|| Unsupported("anim-gpu: surface pixel count overflow".into()))?;

    if fmt == PixelFormat::RGBA8 {
        let def_u8 = default_px.map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
        let mut out = vec![0u8; n * 4];
        if def_u8 != [0, 0, 0, 0] {
            for px in out.as_chunks_mut::<4>().0 {
                *px = def_u8;
            }
        }
        copy_u8_tiles(s, bounds, 4, &mut out);
        return Ok((wgpu::TextureFormat::Rgba8Unorm, out, default_px, 4));
    }

    let raw = s.try_read_region(bounds).map_err(|_| Unsupported("anim-gpu: unreadable surface tile".into()))?;
    let ch = fmt.channels().max(1);
    if fmt.sample == SampleType::U8 {
        let mut out = Vec::with_capacity(n * 4);
        for px in raw.chunks_exact(ch) {
            let rgba = photocraft_raster::to_rgba(&fmt, px);
            for v in rgba {
                out.push((v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
            }
        }
        Ok((wgpu::TextureFormat::Rgba8Unorm, out, default_px, 4))
    } else {
        if !supports_rgba16f_sample {
            return Err(Unsupported("anim-gpu: adapter cannot sample Rgba16Float layer surface".into()));
        }
        let mut out = Vec::with_capacity(n * 8);
        for px in raw.chunks_exact(ch) {
            let rgba = photocraft_raster::to_rgba(&fmt, px);
            for v in rgba {
                out.extend_from_slice(&crate::f32_to_f16(v).to_le_bytes());
            }
        }
        Ok((wgpu::TextureFormat::Rgba16Float, out, default_px, 8))
    }
}

fn encode_mask_surface(
    s: &Surface,
    bounds: Rect,
    allow_r16f: bool,
) -> Result<(wgpu::TextureFormat, Vec<u8>, f32, u32), Unsupported> {
    let fmt = s.format();
    let default_v = s.default_pixel().first().copied().unwrap_or(1.0).clamp(0.0, 1.0);
    let w = bounds.width() as usize;
    let h = bounds.height() as usize;
    let n = w.checked_mul(h).ok_or_else(|| Unsupported("anim-gpu: mask pixel count overflow".into()))?;

    if fmt == PixelFormat::GRAY8 {
        let def_u8 = (default_v * 255.0 + 0.5) as u8;
        let mut out = vec![def_u8; n];
        copy_u8_tiles(s, bounds, 1, &mut out);
        return Ok((wgpu::TextureFormat::R8Unorm, out, default_v, 1));
    }

    let raw = s.try_read_region(bounds).map_err(|_| Unsupported("anim-gpu: unreadable mask tile".into()))?;
    let ch = fmt.channels().max(1);
    if fmt.sample == SampleType::U8 || !allow_r16f {
        let mut out = Vec::with_capacity(n);
        for px in raw.chunks_exact(ch) {
            let v = px.first().copied().unwrap_or(default_v).clamp(0.0, 1.0);
            out.push((v * 255.0 + 0.5) as u8);
        }
        Ok((wgpu::TextureFormat::R8Unorm, out, default_v, 1))
    } else {
        let mut out = Vec::with_capacity(n * 2);
        for px in raw.chunks_exact(ch) {
            let v = px.first().copied().unwrap_or(default_v).clamp(0.0, 1.0);
            out.extend_from_slice(&crate::f32_to_f16(v).to_le_bytes());
        }
        Ok((wgpu::TextureFormat::R16Float, out, default_v, 2))
    }
}

fn copy_u8_tiles(s: &Surface, bounds: Rect, bpp: usize, out: &mut [u8]) {
    let dst_w = bounds.width() as usize;
    let tile_stride = TILE_SIZE as usize * bpp;
    for coord in bounds.tiles() {
        let Some(tile) = s.tile(coord) else {
            continue;
        };
        let tr = coord.rect();
        let inter = tr.intersect(&bounds);
        if inter.is_empty() {
            continue;
        }
        let bytes = tile.bytes();
        let copy_bytes = inter.width() as usize * bpp;
        let sx0 = (inter.x0 - tr.x0) as usize * bpp;
        let dx0 = (inter.x0 - bounds.x0) as usize * bpp;
        for y in inter.y0..inter.y1 {
            let sy = (y - tr.y0) as usize;
            let dy = (y - bounds.y0) as usize;
            let s_off = sy * tile_stride + sx0;
            let d_off = dy * dst_w * bpp + dx0;
            if let (Some(src), Some(dst)) = (bytes.get(s_off..s_off + copy_bytes), out.get_mut(d_off..d_off + copy_bytes)) {
                dst.copy_from_slice(src);
            }
        }
    }
}

fn upload_2d_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    size: [u32; 2],
    format: wgpu::TextureFormat,
    bytes: &[u8],
    bpp: u32,
) -> Tex {
    let [w, h] = size;
    let tex = Tex::new(device, label, w, h, format, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
    queue.write_texture(
        wgpu::TexelCopyTextureInfo { texture: &tex.texture, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        bytes,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * bpp), rows_per_image: Some(h) },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    tex
}

#[allow(clippy::too_many_arguments)]
fn patch_dirty_u8_tiles(
    queue: &wgpu::Queue,
    surf: &Surface,
    bounds: Rect,
    bpp: u32,
    default_rgba: [u8; 4],
    texture: &wgpu::Texture,
    stored: &mut HashMap<TileCoord, (usize, Weak<Tile>)>,
    stats: &mut Stats,
) {
    let bpp_usize = bpp as usize;
    let tile_stride = TILE_SIZE as usize * bpp_usize;
    let mut scratch: Vec<u8> = Vec::new();
    for coord in bounds.tiles() {
        let tr = coord.rect();
        let inter = tr.intersect(&bounds);
        if inter.is_empty() {
            continue;
        }
        let iw = inter.width();
        let ih = inter.height();
        let row_bytes = iw as usize * bpp_usize;
        let origin = wgpu::Origin3d {
            x: (inter.x0 - bounds.x0) as u32,
            y: (inter.y0 - bounds.y0) as u32,
            z: 0,
        };
        let extent = wgpu::Extent3d { width: iw, height: ih, depth_or_array_layers: 1 };
        match surf.tile(coord) {
            Some(tile) => {
                let ptr = Arc::as_ptr(tile) as usize;
                let unchanged = stored
                    .get(&coord)
                    .is_some_and(|(old_ptr, old_weak)| *old_ptr == ptr && old_weak.strong_count() > 0);
                if unchanged {
                    continue;
                }
                let tbytes = tile.bytes();
                let sx0 = (inter.x0 - tr.x0) as usize * bpp_usize;
                scratch.clear();
                scratch.reserve(row_bytes * ih as usize);
                for y in inter.y0..inter.y1 {
                    let sy = (y - tr.y0) as usize;
                    let off = sy * tile_stride + sx0;
                    if let Some(row) = tbytes.get(off..off + row_bytes) {
                        scratch.extend_from_slice(row);
                    }
                }
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo { texture, mip_level: 0, origin, aspect: wgpu::TextureAspect::All },
                    &scratch,
                    wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(iw * bpp), rows_per_image: Some(ih) },
                    extent,
                );
                stored.insert(coord, (ptr, Arc::downgrade(tile)));
                stats.tiles_uploaded = stats.tiles_uploaded.saturating_add(1);
                stats.bytes_uploaded = stats.bytes_uploaded.saturating_add(scratch.len());
            }
            None => {
                if stored.remove(&coord).is_none() {
                    continue;
                }
                let n = iw as usize * ih as usize;
                scratch.clear();
                if bpp == 4 {
                    scratch.resize(n * 4, 0);
                    if default_rgba != [0, 0, 0, 0] {
                        for px in scratch.as_chunks_mut::<4>().0 {
                            *px = default_rgba;
                        }
                    }
                } else {
                    scratch.resize(n, default_rgba[0]);
                }
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo { texture, mip_level: 0, origin, aspect: wgpu::TextureAspect::All },
                    &scratch,
                    wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(iw * bpp), rows_per_image: Some(ih) },
                    extent,
                );
                stats.tiles_uploaded = stats.tiles_uploaded.saturating_add(1);
                stats.bytes_uploaded = stats.bytes_uploaded.saturating_add(scratch.len());
            }
        }
    }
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

fn strip_anim_fx_recursive(layer: &mut Layer, depth: usize) {
    if depth > MAX_GROUP_DEPTH {
        return;
    }
    layer.anim_fx = None;
    if let LayerContent::Group(g) = &mut layer.content {
        for child in &mut g.children {
            strip_anim_fx_recursive(child, depth + 1);
        }
    }
}

fn clone_hidden_ref_for_hybrid(doc: &Document, ref_id: LayerId) -> Option<Layer> {
    let src = doc.layer(ref_id)?;
    let mut wrapped = src.clone();
    wrapped.visible = false;
    wrapped.clipped = false;
    strip_anim_fx_recursive(&mut wrapped, 0);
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
                    let p = photocraft_compose::default_layer_pivot(anc, canvas);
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

fn build_hybrid_sub_doc(doc: &Document, layer: Layer) -> Document {
    let mut sub = Document::new("__anim_gpu_hybrid", doc.size, doc.mode, doc.depth);
    sub.id = doc.id;
    sub.resolution_dpi = doc.resolution_dpi;
    sub.icc_profile = doc.icc_profile.clone();
    sub.global_light = doc.global_light;
    sub.patterns = doc.patterns.clone();
    sub.color_table = doc.color_table.clone();
    sub.duotone = doc.duotone.clone();
    sub.timeline = doc.timeline.clone();
    sub.cameras = doc.cameras.clone();
    let self_id = layer.id;
    let mut ref_ids = Vec::new();
    if let Some(fx) = layer.anim_fx.as_deref().filter(|f| f.enabled) {
        if let Some(m) = fx.motion_mask.as_ref().filter(|m| m.enabled)
            && let Some(rid) = m.matte_layer
            && rid != self_id
        {
            ref_ids.push(rid);
        }
        if fx.light_rays.enabled
            && fx.light_rays.occluder_strength > 1e-6
            && let Some(rid) = fx.light_rays.occluder_layer
            && rid != self_id
            && !ref_ids.contains(&rid)
        {
            ref_ids.push(rid);
        }
    }
    sub.layers = vec![layer];
    for rid in ref_ids {
        if let Some(hidden_ref) = clone_hidden_ref_for_hybrid(doc, rid) {
            sub.layers.push(hidden_ref);
        }
    }
    sub
}

fn hash_doc_pattern_state(doc: &Document, h: &mut DefaultHasher, pins: &mut Vec<Weak<Tile>>, readable: &mut bool) {
    doc.patterns.len().hash(h);
    for p in &doc.patterns {
        (p.id.as_str(), p.name.as_str(), p.width, p.height).hash(h);
        let (fp, tp, ok) = surface_fingerprint_and_pins(&p.surface);
        fp.hash(h);
        pins.extend(tp);
        *readable &= ok;
    }
}

fn hybrid_fill_fingerprint_and_pins(doc: &Document, layer: &Layer) -> (u64, Vec<Weak<Tile>>, bool) {
    let mut h = DefaultHasher::new();
    let mut pins = Vec::new();
    let mut readable = true;
    (doc.size.width, doc.size.height, doc.depth, layer.id.0).hash(&mut h);
    format!("{:?}", layer.content).hash(&mut h);
    hash_doc_pattern_state(doc, &mut h, &mut pins, &mut readable);
    if let LayerContent::Fill(f) = &layer.content
        && let Some(c) = &layer.fill_cache
        && c.fill == *f
    {
        let (fp, p, r) = surface_fingerprint_and_pins(&c.surface);
        fp.hash(&mut h);
        pins.extend(p);
        readable &= r;
    }
    (h.finish(), pins, readable)
}

fn hash_and_pin_ref_layer_tree(
    layer: &Layer,
    depth: usize,
    h: &mut DefaultHasher,
    pins: &mut Vec<Weak<Tile>>,
    readable: &mut bool,
) {
    if depth > MAX_GROUP_DEPTH {
        return;
    }
    (layer.id.0, layer.fill_opacity.to_bits(), layer.excluded_channels).hash(h);
    format!("{:?}{:?}{:?}{:?}", layer.effects, layer.frame, layer.advanced, layer.blend_if).hash(h);
    if let Some(m) = &layer.mask {
        (m.enabled, m.linked, m.density.to_bits(), m.feather.to_bits()).hash(h);
        let (fp, p, r) = surface_fingerprint_and_pins(&m.surface);
        fp.hash(h);
        pins.extend(p);
        *readable &= r;
    }
    if let Some(vm) = &layer.vector_mask {
        format!("{vm:?}").hash(h);
    }
    if let Some(p) = layer.anim_puppet.as_deref().filter(|p| p.is_active()) {
        format!("{p:?}").hash(h);
    }
    match &layer.content {
        LayerContent::Group(g) => {
            for c in &g.children {
                (c.visible, c.opacity.to_bits(), c.clipped).hash(h);
                format!("{:?}", c.blend).hash(h);
                hash_and_pin_ref_layer_tree(c, depth + 1, h, pins, readable);
            }
            format!("{:?}{:?}", g.artboard, g.frame_stroke).hash(h);
        }
        LayerContent::Fill(f) => {
            format!("{f:?}").hash(h);
            if let Some(c) = &layer.fill_cache
                && c.fill == *f
            {
                let (fp, p, r) = surface_fingerprint_and_pins(&c.surface);
                fp.hash(h);
                pins.extend(p);
                *readable &= r;
            }
        }
        _ => {
            if let Some(s) = layer.surface() {
                let (fp, p, r) = surface_fingerprint_and_pins(s);
                fp.hash(h);
                pins.extend(p);
                *readable &= r;
            } else {
                format!("{:?}", layer.content).hash(h);
            }
        }
    }
}

fn hash_hybrid_ref_layer(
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
    hash_and_pin_ref_layer_tree(ref_layer, 0, h, pins, readable);
    for c in layer_world_affine(doc, ref_id, frame).m.into_iter().chain(layer_world_affine(doc, self_id, frame).m) {
        (if c.is_nan() || c == 0.0 { 0.0f64.to_bits() } else { c.to_bits() }).hash(h);
    }
}

fn hybrid_effects_fingerprint_and_pins(rctx: &RenderFrameCtx<'_>, layer: &Layer) -> (u64, Vec<Weak<Tile>>, bool) {
    let mut h = DefaultHasher::new();
    let mut pins = Vec::new();
    let mut readable = true;
    (
        rctx.doc.size.width,
        rctx.doc.size.height,
        rctx.doc.depth,
        rctx.doc.global_light.angle.to_bits(),
        rctx.doc.global_light.altitude.to_bits(),
        layer.id.0,
        layer.fill_opacity.to_bits(),
    )
        .hash(&mut h);
    format!("{:?}", layer.effects).hash(&mut h);
    format!("{:?}", layer.frame).hash(&mut h);
    format!("{:?}", layer.vector_mask).hash(&mut h);
    hash_doc_pattern_state(rctx.doc, &mut h, &mut pins, &mut readable);
    if let Some(s) = layer.surface() {
        let (fp, p, r) = surface_fingerprint_and_pins(s);
        fp.hash(&mut h);
        pins.extend(p);
        readable &= r;
    } else {
        format!("{:?}", layer.content).hash(&mut h);
    }
    if let Some(m) = &layer.mask {
        (m.enabled, m.linked, m.density.to_bits(), m.feather.to_bits()).hash(&mut h);
        let (fp, p, r) = surface_fingerprint_and_pins(&m.surface);
        fp.hash(&mut h);
        pins.extend(p);
        readable &= r;
    }
    if let Some(fx) = effective_anim_fx(layer, rctx.frame).filter(|f| f.is_active()) {
        let (phase, env) = fx.timing.eval_time_and_envelope_stepped(rctx.frame, rctx.fps, rctx.duration, rctx.timeline_step);
        let q_frame = fx.timing.effective_step_frame(rctx.frame, rctx.timeline_step);
        let phase_bits = if fx.uses_continuous_phase() { phase.to_bits() } else { 0 };
        (true, phase_bits, env.to_bits()).hash(&mut h);
        fx.hash_scalars_into(&mut h);
        if fx.wave.enabled && fx.wave.sync_camera_wind {
            eval_camera_wind_at(rctx.doc, layer_effective_z(layer, rctx.frame), q_frame, rctx.fps)
                .map(|w| w.total_wind_x.to_bits())
                .hash(&mut h);
        }
        if (fx.wave.enabled || fx.turbulence.enabled || fx.line_boil.enabled)
            && let Some(mm) = fx.motion_mask.as_ref().filter(|m| m.enabled)
            && let Some(rid) = mm.matte_layer
        {
            hash_hybrid_ref_layer(rctx.doc, layer.id, rid, rctx.frame, &mut h, &mut pins, &mut readable);
        }
        if fx.light_rays.enabled
            && fx.light_rays.occluder_strength > 1e-6
            && let Some(rid) = fx.light_rays.occluder_layer
        {
            hash_hybrid_ref_layer(rctx.doc, layer.id, rid, rctx.frame, &mut h, &mut pins, &mut readable);
        }
        if fx.line_boil.enabled {
            fx.line_boil.eval_step_seed(rctx.frame, rctx.timeline_step).hash(&mut h);
        }
        if let Some(mm) = &fx.motion_mask {
            (mm.enabled, mm.invert, mm.feather_px.to_bits(), mm.matte_layer, mm.matte_pins_motion).hash(&mut h);
            let (fp, p, r) = surface_fingerprint_and_pins(&mm.surface);
            fp.hash(&mut h);
            pins.extend(p);
            readable &= r;
        }
    }
    if let Some(p) = layer.anim_puppet.as_deref().filter(|p| p.is_active()) {
        true.hash(&mut h);
        p.hash_at(rctx.frame, &mut h);
    }
    (h.finish(), pins, readable)
}

fn upload_straight_buffer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    buf: &photocraft_compose::Buffer,
    high_bit: bool,
    supports_rgba16f_sample: bool,
) -> Result<(TexRect, u64), Unsupported> {
    let w = buf.rect.width().max(1);
    let h = buf.rect.height().max(1);
    let use_f16 = high_bit && supports_rgba16f_sample;
    let (format, bpp, bytes) = if use_f16 {
        let mut out = Vec::with_capacity(buf.px.len().saturating_mul(8));
        for p in &buf.px {
            let a = if p[3].is_finite() { p[3].clamp(0.0, 1.0) } else { 0.0 };
            let c_safe = |v: f32| if v.is_finite() { v.max(0.0) } else { 0.0 };
            for c in [c_safe(p[0]), c_safe(p[1]), c_safe(p[2]), a] {
                out.extend_from_slice(&crate::f32_to_f16(c).to_le_bytes());
            }
        }
        (wgpu::TextureFormat::Rgba16Float, 8u32, out)
    } else {
        let mut out = Vec::with_capacity(buf.px.len().saturating_mul(4));
        for p in &buf.px {
            for c in *p {
                let v = if c.is_finite() { c.clamp(0.0, 1.0) } else { 0.0 };
                out.push((v * 255.0 + 0.5) as u8);
            }
        }
        (wgpu::TextureFormat::Rgba8Unorm, 4u32, out)
    };
    let tex = upload_2d_texture(device, queue, label, [w, h], format, &bytes, bpp);
    let total_bytes = u64::from(w) * u64::from(h) * u64::from(bpp);
    let tr = TexRect {
        tex,
        origin: [buf.rect.x0, buf.rect.y0],
        size: [w, h],
        default_pixel: [0.0; 4],
    };
    Ok((tr, total_bytes))
}

// ---- Math & Geometry Helpers ---------------------------------------------------------------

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

fn deformed_mesh_rect(deformed: &[[f64; 2]], max_dim: u32) -> Option<Rect> {
    let (mut x0, mut y0, mut x1, mut y1) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for p in deformed {
        if !(p[0].is_finite() && p[1].is_finite()) {
            return None;
        }
        x0 = x0.min(p[0]);
        y0 = y0.min(p[1]);
        x1 = x1.max(p[0]);
        y1 = y1.max(p[1]);
    }
    let lo = f64::from(i32::MIN / 4);
    let hi = f64::from(i32::MAX / 4);
    let r = Rect::new(
        (x0.floor() as i32).saturating_sub(2).clamp(lo as i32, hi as i32),
        (y0.floor() as i32).saturating_sub(2).clamp(lo as i32, hi as i32),
        (x1.ceil() as i32).saturating_add(2).clamp(lo as i32, hi as i32),
        (y1.ceil() as i32).saturating_add(2).clamp(lo as i32, hi as i32),
    );
    if r.is_empty() || r.width() > max_dim || r.height() > max_dim {
        None
    } else {
        Some(r)
    }
}

fn build_puppet_vertices(solved: &photocraft_compose::puppet::SolvedPuppetMesh, src_origin: [i32; 2], src_size: [u32; 2]) -> Vec<u8> {
    let ox = f64::from(src_origin[0]);
    let oy = f64::from(src_origin[1]);
    let inv_w = 1.0 / f64::from(src_size[0].max(1));
    let inv_h = 1.0 / f64::from(src_size[1].max(1));
    let mut out = Vec::with_capacity(solved.draw_order.len().saturating_mul(3 * 16));
    for &tri_idx in &solved.draw_order {
        let Some(&tri) = solved.tris.get(tri_idx) else {
            continue;
        };
        for vi in tri {
            let (Some(&dst), Some(&rest)) = (solved.deformed_verts.get(vi), solved.rest_verts.get(vi)) else {
                continue;
            };
            let u = ((rest[0] - ox) * inv_w) as f32;
            let v = ((rest[1] - oy) * inv_h) as f32;
            write_f32s(&mut out, &[dst[0] as f32, dst[1] as f32, u, v]);
        }
    }
    out
}

// ---- Low-level wgpu Buffer & Pipeline Helpers ----------------------------------------------

fn write_f32s(out: &mut Vec<u8>, vals: &[f32]) {
    for v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

fn write_i32s(out: &mut Vec<u8>, vals: &[i32]) {
    for v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

fn write_u32s(out: &mut Vec<u8>, vals: &[u32]) {
    for v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

fn make_vertex_buf(device: &wgpu::Device, label: &str, bytes: &[u8]) -> wgpu::Buffer {
    make_mapped_buf(device, label, bytes, wgpu::BufferUsages::VERTEX)
}

fn make_mapped_buf(device: &wgpu::Device, label: &str, bytes: &[u8], usage: wgpu::BufferUsages) -> wgpu::Buffer {
    let padded = (bytes.len() as u64).next_multiple_of(16).max(16);
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: padded,
        usage,
        mapped_at_creation: true,
    });
    if let Ok(mut view) = buf.slice(..).get_mapped_range_mut()
        && view.len() >= bytes.len()
    {
        view.slice(..bytes.len()).copy_from_slice(bytes);
    }
    buf.unmap();
    buf
}

fn clear_target(encoder: &mut wgpu::CommandEncoder, view: &wgpu::TextureView, color: wgpu::Color) {
    let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("pc_anim_clear"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            resolve_target: None,
            depth_slice: None,
            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(color), store: wgpu::StoreOp::Store },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
}

fn draw_fullscreen(
    encoder: &mut wgpu::CommandEncoder,
    dst_view: &wgpu::TextureView,
    pipe: &wgpu::RenderPipeline,
    bg: &wgpu::BindGroup,
    label: &str,
) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: dst_view,
            resolve_target: None,
            depth_slice: None,
            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(pipe);
    pass.set_bind_group(0, bg, &[]);
    pass.draw(0..3, 0..1);
}

fn tex_bgl_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            multisampled: false,
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

fn uniform_bgl_entry(binding: u32, size: u64, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: NonZeroU64::new(size),
        },
        count: None,
    }
}

fn make_fullscreen_pipeline(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    bgl: &wgpu::BindGroupLayout,
    fs_entry: &str,
    format: wgpu::TextureFormat,
    label: &str,
) -> wgpu::RenderPipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(bgl)],
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        vertex: wgpu::VertexState { module, entry_point: Some("vs_fullscreen"), buffers: &[], compilation_options: Default::default() },
        primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, ..Default::default() },
        depth_stencil: None,
        multisample: wgpu::MultisampleState { count: 1, mask: !0, alpha_to_coverage_enabled: false },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(fs_entry),
            targets: &[Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            compilation_options: Default::default(),
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn make_puppet_pipeline(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    bgl: &wgpu::BindGroupLayout,
    fs_entry: &str,
    format: wgpu::TextureFormat,
    label: &str,
) -> wgpu::RenderPipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(bgl)],
        immediate_size: 0,
    });
    const ATTRS: [wgpu::VertexAttribute; 2] = [
        wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 0, shader_location: 0 },
        wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x2, offset: 8, shader_location: 1 },
    ];
    let vbuf_layout = wgpu::VertexBufferLayout {
        array_stride: 16,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &ATTRS,
    };
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_puppet"),
            buffers: &[Some(vbuf_layout)],
            compilation_options: Default::default(),
        },
        primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, ..Default::default() },
        depth_stencil: None,
        multisample: wgpu::MultisampleState { count: 1, mask: !0, alpha_to_coverage_enabled: false },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(fs_entry),
            targets: &[Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            compilation_options: Default::default(),
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn build_pipelines(device: &wgpu::Device, module: &wgpu::ShaderModule, formats: AnimGpuFormats) -> Pipelines {
    let acc_format = formats.acc;
    let map_format = formats.map;
    let has_r16f = map_format == wgpu::TextureFormat::R16Float;
    let frag = wgpu::ShaderStages::FRAGMENT;
    let both = wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT;

    let puppet_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("pc_anim_puppet_bgl"),
        entries: &[tex_bgl_entry(0), uniform_bgl_entry(3, 48, both)],
    });
    let blur_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("pc_anim_blur_bgl"),
        entries: &[tex_bgl_entry(0), uniform_bgl_entry(4, 304, frag)],
    });
    let drift_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("pc_anim_drift_bgl"),
        entries: &[tex_bgl_entry(0), uniform_bgl_entry(5, 32, frag)],
    });
    let mask_combine_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("pc_anim_mask_combine_bgl"),
        entries: &[tex_bgl_entry(0), tex_bgl_entry(1), uniform_bgl_entry(11, 48, frag)],
    });
    let motion_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("pc_anim_motion_bgl"),
        entries: &[tex_bgl_entry(0), tex_bgl_entry(2), uniform_bgl_entry(6, 176, frag)],
    });
    let cel_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("pc_anim_cel_bgl"),
        entries: &[tex_bgl_entry(0), tex_bgl_entry(1), tex_bgl_entry(2), uniform_bgl_entry(7, 96, frag)],
    });
    let water_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("pc_anim_water_bgl"),
        entries: &[tex_bgl_entry(0), uniform_bgl_entry(8, 80, frag)],
    });
    let emit_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("pc_anim_emit_bgl"),
        entries: &[tex_bgl_entry(0), tex_bgl_entry(1), uniform_bgl_entry(9, 96, frag)],
    });
    let rays_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("pc_anim_rays_bgl"),
        entries: &[tex_bgl_entry(0), tex_bgl_entry(1), uniform_bgl_entry(9, 96, frag)],
    });
    let compose_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("pc_anim_compose_bgl"),
        entries: &[tex_bgl_entry(0), tex_bgl_entry(1), tex_bgl_entry(2), uniform_bgl_entry(10, 128, frag)],
    });
    let style_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("pc_anim_style_bgl"),
        entries: &[tex_bgl_entry(0), tex_bgl_entry(1), tex_bgl_entry(2), uniform_bgl_entry(12, 96, frag)],
    });

    Pipelines {
        puppet_rgba: make_puppet_pipeline(device, module, &puppet_bgl, "fs_puppet", acc_format, "pc_anim_puppet"),
        puppet_mask_r8: make_puppet_pipeline(device, module, &puppet_bgl, "fs_puppet_mask", wgpu::TextureFormat::R8Unorm, "pc_anim_puppet_mask_r8"),
        puppet_mask_r16f: has_r16f.then(|| {
            make_puppet_pipeline(device, module, &puppet_bgl, "fs_puppet_mask", wgpu::TextureFormat::R16Float, "pc_anim_puppet_mask_r16f")
        }),
        blur_r8: make_fullscreen_pipeline(device, module, &blur_bgl, "fs_blur_r", wgpu::TextureFormat::R8Unorm, "pc_anim_blur_r8"),
        blur_r16f: has_r16f.then(|| {
            make_fullscreen_pipeline(device, module, &blur_bgl, "fs_blur_r", wgpu::TextureFormat::R16Float, "pc_anim_blur_r16f")
        }),
        blur_alpha: make_fullscreen_pipeline(device, module, &blur_bgl, "fs_blur_alpha", map_format, "pc_anim_blur_alpha"),
        anim_drift: make_fullscreen_pipeline(device, module, &drift_bgl, "fs_anim_drift", acc_format, "pc_anim_drift"),
        anim_mask_combine: make_fullscreen_pipeline(device, module, &mask_combine_bgl, "fs_anim_mask_combine", map_format, "pc_anim_mask_combine"),
        anim_motion: make_fullscreen_pipeline(device, module, &motion_bgl, "fs_anim_motion", acc_format, "pc_anim_motion"),
        anim_cel: make_fullscreen_pipeline(device, module, &cel_bgl, "fs_anim_cel", acc_format, "pc_anim_cel"),
        anim_water: make_fullscreen_pipeline(device, module, &water_bgl, "fs_anim_water", acc_format, "pc_anim_water"),
        anim_emit: make_fullscreen_pipeline(device, module, &emit_bgl, "fs_anim_emit", map_format, "pc_anim_emit"),
        anim_rays: make_fullscreen_pipeline(device, module, &rays_bgl, "fs_anim_rays", acc_format, "pc_anim_rays"),
        compose: make_fullscreen_pipeline(device, module, &compose_bgl, "fs_compose", acc_format, "pc_anim_compose"),
        style_jfa_seed: make_fullscreen_pipeline(device, module, &style_bgl, "fs_style_jfa_seed", wgpu::TextureFormat::Rgba8Unorm, "pc_anim_style_jfa_seed"),
        style_jfa_step: make_fullscreen_pipeline(device, module, &style_bgl, "fs_style_jfa_step", wgpu::TextureFormat::Rgba8Unorm, "pc_anim_style_jfa_step"),
        style_extract_alpha_r8: make_fullscreen_pipeline(device, module, &style_bgl, "fs_style_extract_alpha", wgpu::TextureFormat::R8Unorm, "pc_anim_style_extract_r8"),
        style_extract_alpha_r16f: has_r16f.then(|| {
            make_fullscreen_pipeline(device, module, &style_bgl, "fs_style_extract_alpha", wgpu::TextureFormat::R16Float, "pc_anim_style_extract_r16f")
        }),
        style_apply: make_fullscreen_pipeline(device, module, &style_bgl, "fs_style_apply", acc_format, "pc_anim_style_apply"),
        track_matte_mix: make_fullscreen_pipeline(device, module, &style_bgl, "fs_track_matte_mix", acc_format, "pc_anim_track_matte_mix"),
        puppet_bgl,
        blur_bgl,
        drift_bgl,
        mask_combine_bgl,
        motion_bgl,
        cel_bgl,
        water_bgl,
        emit_bgl,
        rays_bgl,
        compose_bgl,
        style_bgl,
    }
}

#[cfg(test)]
mod tests {
    use photocraft_color::{BlendMode, Color, ColorMode, PixelFormat, SampleType};
    use photocraft_doc::{
        Adjustment, AnimChannelId, AnimFxWave, BlendRange, CameraInterp, Document, Effect, Fill, FxCommon, Layer, LayerAnimFx,
        LayerContent, LayerMotion, LayerPuppet, ScalarKey, Shadow,
    };
    use photocraft_geom::Size;

    use super::*;

    fn animated_rgb_doc() -> Document {
        let mut doc = Document::new("anim-gpu-test", Size::new(128, 128), ColorMode::Rgb, SampleType::U8);
        let mut base = Layer::raster("Base", PixelFormat::RGBA8);
        base.anim_fx = Some(Box::new(LayerAnimFx {
            enabled: true,
            wave: AnimFxWave { enabled: true, ..Default::default() },
            ..Default::default()
        }));
        doc.layers.push(base);
        doc
    }

    #[test]
    fn anim_gpu_supports_accepts_puppet_fx_motion_and_rejects_unsupported_features() {
        // 1. Eligible RGB document with LayerAnimFx, LayerMotion, LayerPuppet, clipping group, isolated group, and solid fill.
        let mut doc = animated_rgb_doc();
        let mut clipped = Layer::new("ClippedSolid", LayerContent::Fill(Fill::Solid(Color::rgb(0.2, 0.6, 0.9))));
        clipped.clipped = true;
        doc.layers.push(clipped);

        let mut motion = LayerMotion { enabled: true, ..Default::default() };
        motion.set_key(AnimChannelId::PosX, ScalarKey { frame: 0, value: 12.0, interp: CameraInterp::Linear, breakdown: false });
        let mut puppet_layer = Layer::raster("PuppetChar", PixelFormat::RGBA8);
        let mut rig = LayerPuppet::default();
        let _ = rig.add_pin([32.0, 32.0], None);
        puppet_layer.anim_puppet = Some(Box::new(rig));
        puppet_layer.anim_motion = Some(Box::new(motion));

        let mut iso_group = Layer::group("IsoGroup", vec![puppet_layer]);
        iso_group.blend = BlendMode::Multiply;
        doc.layers.push(iso_group);

        assert!(AnimGpuRenderer::supports(&doc, 4096).is_ok());

        // 2. Rejects CMYK document.
        let mut cmyk = doc.clone();
        cmyk.mode = ColorMode::Cmyk;
        assert!(matches!(AnimGpuRenderer::supports(&cmyk, 4096), Err(Unsupported(_))));

        // 3. Rejects incompatible non-native hybrid exterior LayerEffects (e.g. Gradient OuterGlow with ColorDodge on Normal layer).
        let mut with_incompat_fx = animated_rgb_doc();
        with_incompat_fx.layers[0].effects.enabled = true;
        with_incompat_fx.layers[0].effects.items.push(Effect::OuterGlow(Glow {
            common: FxCommon { enabled: true, blend: BlendMode::ColorDodge, opacity: 1.0 },
            paint: FxPaint::Gradient(photocraft_doc::Gradient::default()),
            technique: GlowTechnique::Softer,
            spread: 0.0,
            size: 6.0,
            contour: Default::default(),
            anti_alias: false,
            range: 0.5,
            jitter: 0.0,
            noise: 0.0,
            source: GlowSource::Edge,
        }));
        assert!(matches!(AnimGpuRenderer::supports(&with_incompat_fx, 4096), Err(Unsupported(_))));

        // 4. Rejects Adjustment layer with CMYK-channel tone space.
        let mut with_cmyk_adj = animated_rgb_doc();
        with_cmyk_adj.layers.push(Layer::new(
            "CmykCurves",
            LayerContent::Adjustment(Adjustment::Curves {
                master: Vec::new(),
                per_channel: [Vec::new(), Vec::new(), Vec::new()],
                space: photocraft_doc::adjust::ToneSpace::Cmyk,
                black: Vec::new(),
                pencil: false,
            }),
        ));
        assert!(matches!(AnimGpuRenderer::supports(&with_cmyk_adj, 4096), Err(Unsupported(_))));

        // 5. Rejects Dissolve blend mode.
        let mut with_dissolve = animated_rgb_doc();
        with_dissolve.layers[0].blend = BlendMode::Dissolve;
        assert!(matches!(AnimGpuRenderer::supports(&with_dissolve, 4096), Err(Unsupported(_))));

        // 6. Rejects BlendIf.
        let mut with_blend_if = animated_rgb_doc();
        with_blend_if.layers[0].blend_if.ranges = vec![[BlendRange { black: [10, 20], white: [255, 255] }, BlendRange::FULL]];
        assert!(matches!(AnimGpuRenderer::supports(&with_blend_if, 4096), Err(Unsupported(_))));

        // 7. Rejects oversized document dimensions.
        assert!(matches!(AnimGpuRenderer::supports(&doc, 64), Err(Unsupported(_))));
    }

    #[test]
    fn anim_gpu_supports_rejects_unsupported_hidden_matte_and_occluder_layers() {
        use photocraft_doc::{AnimFxLightRays, AnimFxMask};

        let modern = AnimGpuFormats {
            acc: wgpu::TextureFormat::Rgba16Float,
            map: wgpu::TextureFormat::R16Float,
            supports_rgba16f_sample: true,
            supports_r32f_lut: true,
        };
        let legacy = AnimGpuFormats { acc: wgpu::TextureFormat::Rgba8Unorm, supports_rgba16f_sample: false, ..modern };

        // Visible waving target referencing a hidden matte (`use_occluder = false`) or occluder.
        let build = |hidden: Layer, use_occluder: bool| {
            let mut doc = Document::new("anim-gpu-ref", Size::new(128, 128), ColorMode::Rgb, SampleType::U8);
            let mut hidden = hidden;
            hidden.visible = false;
            let hid = hidden.id;
            let mut target = Layer::raster("Target", PixelFormat::RGBA8);
            let mut fx = LayerAnimFx { enabled: true, ..Default::default() };
            if use_occluder {
                fx.light_rays = AnimFxLightRays { enabled: true, occluder_layer: Some(hid), occluder_strength: 1.0, ..Default::default() };
            } else {
                let mut mask = AnimFxMask::full_motion();
                mask.matte_layer = Some(hid);
                fx.wave = AnimFxWave { enabled: true, ..Default::default() };
                fx.motion_mask = Some(mask);
            }
            target.anim_fx = Some(Box::new(fx));
            doc.layers.push(hidden);
            doc.layers.push(target);
            doc
        };

        for use_occluder in [false, true] {
            let ok = build(Layer::raster("Ref", PixelFormat::RGBA8), use_occluder);
            assert!(AnimGpuRenderer::supports(&ok, 4096).is_ok());
            assert!(AnimGpuRenderer::supports_with_formats(&ok, 4096, modern).is_ok());

            let mut blend_if = Layer::raster("RefBlendIf", PixelFormat::RGBA8);
            blend_if.blend_if.ranges = vec![[BlendRange { black: [10, 20], white: [255, 255] }, BlendRange::FULL]];
            let doc = build(blend_if, use_occluder);
            assert!(matches!(AnimGpuRenderer::supports(&doc, 4096), Err(Unsupported(_))));

            let mut group = Layer::group("RefGroup", vec![Layer::raster("Child", PixelFormat::RGBA8)]);
            group.effects.enabled = true;
            group.effects.items.push(Effect::BevelEmboss(photocraft_doc::Bevel {
                enabled: true,
                style: BevelStyle::InnerBevel,
                technique: Default::default(),
                depth: 1.0,
                up: true,
                size: 5.0,
                soften: 0.0,
                angle: 120.0,
                altitude: 30.0,
                use_global_light: false,
                gloss_contour: Default::default(),
                gloss_anti_alias: false,
                highlight: FxCommon::new(BlendMode::Screen, 0.75),
                highlight_color: Color::WHITE,
                shadow: FxCommon::new(BlendMode::Multiply, 0.75),
                shadow_color: Color::BLACK,
                contour: None,
                texture: None,
            }));
            let doc = build(group, use_occluder);
            assert!(matches!(AnimGpuRenderer::supports_with_formats(&doc, 4096, modern), Err(Unsupported(_))));

            let mut wide_surf = photocraft_raster::Surface::new(PixelFormat::RGBA8);
            wide_surf.fill_rect(photocraft_geom::Rect::new(0, 0, 300, 8), &[1.0, 1.0, 1.0, 1.0]);
            let doc = build(Layer::new("RefWide", LayerContent::Raster(wide_surf)), use_occluder);
            assert!(matches!(AnimGpuRenderer::supports(&doc, 128), Err(Unsupported(_))));

            let mut hi_surf = photocraft_raster::Surface::new(PixelFormat::RGBA16);
            hi_surf.fill_rect(photocraft_geom::Rect::new(0, 0, 8, 8), &[1.0, 1.0, 1.0, 1.0]);
            let doc = build(Layer::new("RefU16", LayerContent::Raster(hi_surf)), use_occluder);
            assert!(AnimGpuRenderer::supports_with_formats(&doc, 4096, modern).is_ok());
            assert!(matches!(AnimGpuRenderer::supports_with_formats(&doc, 4096, legacy), Err(Unsupported(_))));

            // Transformed hybrid-effects target referencing a layer is rejected up front.
            let mut doc = build(Layer::raster("Ref", PixelFormat::RGBA8), use_occluder);
            if let Some(target) = doc.layers.get_mut(1) {
                target.effects.enabled = true;
                target.effects.items.push(Effect::BevelEmboss(photocraft_doc::Bevel {
                    enabled: true,
                    style: BevelStyle::InnerBevel,
                    technique: Default::default(),
                    depth: 1.0,
                    up: true,
                    size: 5.0,
                    soften: 0.0,
                    angle: 120.0,
                    altitude: 30.0,
                    use_global_light: false,
                    gloss_contour: Default::default(),
                    gloss_anti_alias: false,
                    highlight: FxCommon::new(BlendMode::Screen, 0.75),
                    highlight_color: Color::WHITE,
                    shadow: FxCommon::new(BlendMode::Multiply, 0.75),
                    shadow_color: Color::BLACK,
                    contour: None,
                    texture: None,
                }));
                let mut motion = LayerMotion { enabled: true, ..Default::default() };
                motion.set_key(AnimChannelId::PosX, ScalarKey { frame: 0, value: 12.0, interp: CameraInterp::Hold, breakdown: false });
                target.anim_motion = Some(Box::new(motion));
            }
            assert!(matches!(AnimGpuRenderer::supports(&doc, 4096), Err(Unsupported(_))));
        }
    }

    #[test]
    fn anim_gpu_accepts_adjustments_gradients_vector_masks_and_compatible_effects() {
        use photocraft_doc::adjust::{CurvePoint, ToneSpace};
        use photocraft_doc::{GradientStyle, VectorMask};

        let modern = AnimGpuFormats {
            acc: wgpu::TextureFormat::Rgba16Float,
            map: wgpu::TextureFormat::R16Float,
            supports_rgba16f_sample: true,
            supports_r32f_lut: true,
        };
        let legacy_no_lut = AnimGpuFormats { supports_r32f_lut: false, ..modern };

        let mut doc = animated_rgb_doc();
        // Compatible DropShadow (Normal) on animated layer.
        doc.layers[0].effects.enabled = true;
        doc.layers[0].effects.items.push(Effect::DropShadow(Shadow {
            common: FxCommon { enabled: true, blend: BlendMode::Normal, opacity: 0.75 },
            color: Color::rgb(0.2, 0.1, 0.3),
            angle: 120.0,
            use_global_light: false,
            distance: 4.0,
            spread: 0.0,
            size: 3.0,
            contour: Default::default(),
            anti_alias: false,
            noise: 0.0,
            knocks_out: true,
        }));
        // Compatible black Multiply DropShadow on another layer with a VectorMask.
        let mut styled = Layer::raster("StyledMasked", PixelFormat::RGBA8);
        styled.vector_mask = Some(VectorMask {
            path: Default::default(),
            enabled: true,
            linked: true,
            density: 1.0,
            feather: 0.0,
        });
        styled.effects.enabled = true;
        styled.effects.items.push(Effect::default_drop_shadow());
        doc.layers.push(styled);

        // Fill::Gradient layer.
        let grad = Layer::new(
            "GradFill",
            LayerContent::Fill(Fill::gradient(
                vec![(0.0, Color::BLACK), (1.0, Color::WHITE)],
                90.0,
                1.0,
                GradientStyle::Linear,
                false,
            )),
        );
        doc.layers.push(grad);

        // Analytic Adjustment::Invert layer (works even when supports_r32f_lut == false).
        doc.layers.push(Layer::new("Invert", LayerContent::Adjustment(Adjustment::Invert)));
        assert!(AnimGpuRenderer::supports_with_formats(&doc, 4096, modern).is_ok());
        assert!(AnimGpuRenderer::supports_with_formats(&doc, 4096, legacy_no_lut).is_ok());

        // LUT-backed Adjustment::Curves layer (works with supports_r32f_lut == true, rejected when false).
        let curves = Adjustment::Curves {
            master: vec![CurvePoint { input: 0.0, output: 0.0 }, CurvePoint { input: 1.0, output: 1.0 }],
            per_channel: [Vec::new(), Vec::new(), Vec::new()],
            space: ToneSpace::Rgb,
            black: Vec::new(),
            pencil: false,
        };
        doc.layers.push(Layer::new("Curves", LayerContent::Adjustment(curves)));
        assert!(AnimGpuRenderer::supports_with_formats(&doc, 4096, modern).is_ok());
        assert!(matches!(AnimGpuRenderer::supports_with_formats(&doc, 4096, legacy_no_lut), Err(Unsupported(_))));

        // Still rejects CMYK, Dissolve, and BlendIf.
        let mut cmyk = doc.clone();
        cmyk.mode = ColorMode::Cmyk;
        assert!(matches!(AnimGpuRenderer::supports_with_formats(&cmyk, 4096, modern), Err(Unsupported(_))));

        let mut dissolve = doc.clone();
        dissolve.layers[0].blend = BlendMode::Dissolve;
        assert!(matches!(AnimGpuRenderer::supports_with_formats(&dissolve, 4096, modern), Err(Unsupported(_))));

        let mut blend_if = doc.clone();
        blend_if.layers[0].blend_if.ranges = vec![[BlendRange { black: [10, 20], white: [255, 255] }, BlendRange::FULL]];
        assert!(matches!(AnimGpuRenderer::supports_with_formats(&blend_if, 4096, modern), Err(Unsupported(_))));
    }

    #[test]
    fn anim_gpu_wgsl_validates_cleanly() {
        let module = wgpu::naga::front::wgsl::parse_str(ANIM_GPU_SHADER)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(ANIM_GPU_SHADER)));
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}"));

        for ep in [
            "vs_fullscreen",
            "vs_puppet",
            "fs_puppet",
            "fs_puppet_mask",
            "fs_blur_r",
            "fs_blur_alpha",
            "fs_anim_drift",
            "fs_anim_mask_combine",
            "fs_anim_motion",
            "fs_anim_cel",
            "fs_anim_water",
            "fs_anim_emit",
            "fs_anim_rays",
            "fs_compose",
        ] {
            assert!(module.entry_points.iter().any(|entry| entry.name == ep), "missing entry point {ep}");
        }
    }

    #[test]
    fn anim_gpu_formats_degrade_cleanly_for_legacy_adapters() {
        // Legacy OpenGL-class adapter lacking float render targets and Rgba16Float sampling.
        let legacy = AnimGpuFormats::choose(
            |f| f == wgpu::TextureFormat::Rgba8Unorm,
            |f| f == wgpu::TextureFormat::R8Unorm,
            false,
            false,
        )
        .expect("Rgba8Unorm + R8Unorm fallback must succeed");
        assert_eq!(legacy.acc, wgpu::TextureFormat::Rgba8Unorm);
        assert_eq!(legacy.map, wgpu::TextureFormat::R8Unorm);
        assert!(!legacy.supports_rgba16f_sample);
        assert!(!legacy.supports_r32f_lut);

        // Mid-tier adapter: Rgba16Float acc, R8Unorm map (no R16Float render target), Rgba16Float sampling.
        let mid = AnimGpuFormats::choose(
            |f| matches!(f, wgpu::TextureFormat::Rgba16Float | wgpu::TextureFormat::Rgba8Unorm),
            |f| f == wgpu::TextureFormat::R8Unorm,
            true,
            true,
        )
        .expect("Rgba16Float + R8Unorm fallback must succeed");
        assert_eq!(mid.acc, wgpu::TextureFormat::Rgba16Float);
        assert_eq!(mid.map, wgpu::TextureFormat::R8Unorm);
        assert!(mid.supports_rgba16f_sample);
        assert!(mid.supports_r32f_lut);

        // Adapter supporting nothing returns None.
        assert!(AnimGpuFormats::choose(|_| false, |_| true, false, false).is_none());
        assert!(AnimGpuFormats::choose(|_| true, |_| false, false, false).is_none());

        // U8 RGB doc remains eligible on legacy formats, whereas HDR F32 and U16 docs are rejected.
        let u8_doc = animated_rgb_doc();
        assert!(AnimGpuRenderer::supports_with_formats(&u8_doc, 4096, legacy).is_ok());

        let mut f32_doc = animated_rgb_doc();
        f32_doc.depth = SampleType::F32;
        assert!(matches!(AnimGpuRenderer::supports_with_formats(&f32_doc, 4096, legacy), Err(Unsupported(_))));

        // Even with supports_rgba16f_sample = true, Rgba8Unorm acc rejects HDR F32 docs.
        let legacy_with_f16_sample = AnimGpuFormats { supports_rgba16f_sample: true, ..legacy };
        assert!(matches!(
            AnimGpuRenderer::supports_with_formats(&f32_doc, 4096, legacy_with_f16_sample),
            Err(Unsupported(_))
        ));
        assert!(AnimGpuRenderer::supports_with_formats(&u8_doc, 4096, legacy_with_f16_sample).is_ok());

        let mut u16_doc = animated_rgb_doc();
        u16_doc.depth = SampleType::U16;
        assert!(matches!(AnimGpuRenderer::supports_with_formats(&u16_doc, 4096, legacy), Err(Unsupported(_))));
        assert!(AnimGpuRenderer::supports_with_formats(&u16_doc, 4096, mid).is_ok());
    }

    #[test]
    fn anim_gpu_formats_prefer_rgba16f_over_rgba32f_and_preserve_hdr() {
        // When both Rgba32Float and Rgba16Float are available, prefer Rgba16Float (8 B/px vs 16 B/px).
        let preferred = AnimGpuFormats::choose(
            |f| matches!(f, wgpu::TextureFormat::Rgba32Float | wgpu::TextureFormat::Rgba16Float | wgpu::TextureFormat::Rgba8Unorm),
            |f| matches!(f, wgpu::TextureFormat::R16Float | wgpu::TextureFormat::R8Unorm),
            true,
            true,
        )
        .expect("preferred formats must succeed");
        assert_eq!(preferred.acc, wgpu::TextureFormat::Rgba16Float);
        assert_eq!(preferred.map, wgpu::TextureFormat::R16Float);

        // Fall back to Rgba32Float when Rgba16Float is unavailable.
        let fallback_f32 = AnimGpuFormats::choose(
            |f| matches!(f, wgpu::TextureFormat::Rgba32Float | wgpu::TextureFormat::Rgba8Unorm),
            |f| matches!(f, wgpu::TextureFormat::R16Float | wgpu::TextureFormat::R8Unorm),
            true,
            true,
        )
        .expect("Rgba32Float fallback must succeed");
        assert_eq!(fallback_f32.acc, wgpu::TextureFormat::Rgba32Float);

        // HDR F32 documents remain accepted with the Rgba16Float accumulator.
        let mut f32_doc = animated_rgb_doc();
        f32_doc.depth = SampleType::F32;
        assert!(AnimGpuRenderer::supports_with_formats(&f32_doc, 4096, preferred).is_ok());
    }

    #[test]
    fn static_layer_run_detection_and_fingerprint_invalidation() {
        use photocraft_doc::{
            Adjustment, AnimChannelId, AnimFxWave, CameraInterp, LayerAnimFx, LayerMotion, LayerPuppet, ScalarKey, VideoData,
        };
        use photocraft_doc::puppet::MAX_PUPPET_COORD_PX;

        let mut doc = Document::new("static-run", photocraft_geom::Size::new(32, 32), ColorMode::Rgb, SampleType::U8);
        let mut bg = Layer::raster("BG", PixelFormat::RGBA8);
        bg.surface_mut().unwrap().write_pixel(0, 0, &[1.0, 0.0, 0.0, 1.0]);
        let mut fg = Layer::raster("FG", PixelFormat::RGBA8);
        fg.surface_mut().unwrap().write_pixel(1, 1, &[0.0, 1.0, 0.0, 1.0]);
        assert!(layer_unit_is_static(&bg, &[], 0));
        assert!(layer_unit_is_static(&fg, &[], 0));

        let mut video_layer = Layer::raster("Video", PixelFormat::RGBA8);
        video_layer.video = Some(VideoData::new(vec![Surface::new(PixelFormat::RGBA8)], 24.0));
        assert!(!layer_unit_is_static(&video_layer, &[], 0));

        let mut fx_layer = Layer::raster("Fx", PixelFormat::RGBA8);
        fx_layer.anim_fx = Some(Box::new(LayerAnimFx {
            enabled: true,
            wave: AnimFxWave { enabled: true, ..Default::default() },
            ..Default::default()
        }));
        assert!(!layer_unit_is_static(&fx_layer, &[], 0));

        let mut motion_layer = Layer::raster("Motion", PixelFormat::RGBA8);
        let mut motion = LayerMotion::default();
        motion.set_key(AnimChannelId::PosX, ScalarKey { frame: 0, value: 0.0, interp: CameraInterp::Linear, breakdown: false });
        motion.set_key(AnimChannelId::PosX, ScalarKey { frame: 5, value: 12.0, interp: CameraInterp::Linear, breakdown: false });
        motion_layer.anim_motion = Some(Box::new(motion));
        assert!(!layer_unit_is_static(&motion_layer, &[], 0));

        let mut puppet_layer = Layer::raster("Puppet", PixelFormat::RGBA8);
        let mut rig = LayerPuppet::default();
        let _root = rig.add_pin([4.0, 16.0], Some("Root".into())).unwrap();
        let tip = rig.add_pin([28.0, 16.0], Some("Tip".into())).unwrap();
        if let Some(t) = rig.pin_mut(tip) {
            t.dy.set_key(ScalarKey { frame: 0, value: 0.0, interp: CameraInterp::Linear, breakdown: false }, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
            t.dy.set_key(ScalarKey { frame: 5, value: 8.0, interp: CameraInterp::Linear, breakdown: false }, 0.0, -MAX_PUPPET_COORD_PX, MAX_PUPPET_COORD_PX);
        }
        puppet_layer.anim_puppet = Some(Box::new(rig));
        assert!(!layer_unit_is_static(&puppet_layer, &[], 0));

        let adj_layer = Layer::new("Adj", LayerContent::Adjustment(Adjustment::Invert));
        assert!(!layer_unit_is_static(&adj_layer, &[], 0));

        doc.layers = vec![bg, fg];
        let units = collect_visible_units(&doc.layers);
        let (fp_before, pins_before, readable_before) =
            static_run_fingerprint_and_pins_inner(&doc, &units, doc.bounds(), Affine::IDENTITY, 0, false);
        assert!(readable_before);
        assert!(pins_before.iter().all(|w| w.strong_count() > 0));

        doc.layers[0].surface_mut().unwrap().write_pixel(0, 0, &[0.0, 0.0, 1.0, 1.0]);
        let units_after = collect_visible_units(&doc.layers);
        let (fp_after, _, _) = static_run_fingerprint_and_pins_inner(&doc, &units_after, doc.bounds(), Affine::IDENTITY, 0, false);
        assert_ne!(fp_before, fp_after, "modifying a static layer tile must invalidate the static run fingerprint");
        assert!(
            pins_before.iter().any(|w| w.strong_count() == 0),
            "mutating CoW tile must drop at least one Weak<Tile> pin"
        );
    }

    #[test]
    fn anim_gpu_wgsl_style_entry_points_validate_with_empty_capabilities() {
        let module = wgpu::naga::front::wgsl::parse_str(ANIM_GPU_SHADER)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(ANIM_GPU_SHADER)));
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}"));

        for ep in ["fs_style_jfa_seed", "fs_style_jfa_step", "fs_style_extract_alpha", "fs_style_apply"] {
            assert!(module.entry_points.iter().any(|entry| entry.name == ep), "missing style entry point {ep}");
        }
    }

    #[test]
    fn native_gpu_layer_styles_accept_common_effects_groups_and_styled_video_layers() {
        use photocraft_doc::{Bevel, StrokePosition, Timeline, VideoData};

        let mut layer = Layer::raster("Styled", PixelFormat::RGBA8);
        layer.effects.enabled = true;
        layer.effects.items = vec![
            Effect::OuterGlow(Glow {
                common: FxCommon::new(BlendMode::Screen, 0.8),
                paint: FxPaint::Color(Color::rgb(1.0, 0.9, 0.4)),
                technique: GlowTechnique::Softer,
                spread: 0.2,
                size: 10.0,
                contour: Contour::Linear,
                anti_alias: false,
                range: 0.5,
                jitter: 0.0,
                noise: 0.0,
                source: GlowSource::Edge,
            }),
            Effect::DropShadow(Shadow {
                common: FxCommon::new(BlendMode::ColorDodge, 0.7),
                color: Color::rgb(0.8, 0.2, 0.2),
                angle: 135.0,
                use_global_light: false,
                distance: 8.0,
                spread: 0.1,
                size: 12.0,
                contour: Contour::Linear,
                anti_alias: false,
                noise: 0.0,
                knocks_out: true,
            }),
            Effect::InnerGlow(Glow {
                common: FxCommon::new(BlendMode::LinearDodge, 0.6),
                paint: FxPaint::Color(Color::WHITE),
                technique: GlowTechnique::Softer,
                spread: 0.0,
                size: 8.0,
                contour: Contour::Linear,
                anti_alias: false,
                range: 0.5,
                jitter: 0.0,
                noise: 0.0,
                source: GlowSource::Center,
            }),
            Effect::Stroke(StrokeFx {
                common: FxCommon::new(BlendMode::Multiply, 0.9),
                size: 12.0,
                position: StrokePosition::Center,
                paint: FxPaint::Color(Color::rgb(0.1, 0.1, 0.1)),
                overprint: false,
            }),
            Effect::ColorOverlay {
                common: FxCommon::new(BlendMode::Overlay, 0.5),
                color: Color::rgb(0.2, 0.4, 0.9),
            },
        ];
        assert!(layer_effects_native_gpu(&layer));
        assert!(!layer_unit_normal_isolated(&layer, &[], 0));

        // Styled PassThrough group must isolate and stay native-GPU-compatible.
        let mut group = Layer::group("StyledGroup", vec![Layer::raster("Child", PixelFormat::RGBA8)]);
        group.blend = BlendMode::PassThrough;
        group.effects = layer.effects.clone();
        assert!(layer_effects_native_gpu(&group));
        assert!(is_isolated_group(&group, false, &Affine::IDENTITY, 0));
        assert!(!layer_unit_normal_isolated(&group, &[], 0));

        let mut anim_doc = animated_rgb_doc();
        anim_doc.layers.push(layer.clone());
        anim_doc.layers.push(group);
        assert!(AnimGpuRenderer::supports(&anim_doc, 4096).is_ok());

        // Styled frame-by-frame video layer WITHOUT Anim FX routes onto AnimGpuRenderer.
        let mut video_doc = Document::new("styled-video", Size::new(128, 128), ColorMode::Rgb, SampleType::U8);
        video_doc.timeline = Some(Timeline { fps: 24.0, duration: 12, current: 0, work_start: 0, work_end: 12, ..Default::default() });
        let mut vlayer = layer.clone();
        vlayer.video = Some(VideoData::new(vec![Surface::new(PixelFormat::RGBA8)], 24.0));
        video_doc.layers.push(vlayer);
        assert!(doc_has_styled_video_layer(&video_doc));
        assert!(AnimGpuRenderer::uses_anim_gpu(&video_doc));
        assert!(AnimGpuRenderer::supports(&video_doc, 4096).is_ok());

        // Rejects non-native BevelEmboss and Stroke > 64px from layer_effects_native_gpu.
        let mut bevel_layer = Layer::raster("Bevel", PixelFormat::RGBA8);
        bevel_layer.effects.enabled = true;
        bevel_layer.effects.items.push(Effect::BevelEmboss(Bevel {
            enabled: true,
            style: BevelStyle::InnerBevel,
            technique: Default::default(),
            depth: 1.0,
            up: true,
            size: 5.0,
            soften: 0.0,
            angle: 120.0,
            altitude: 30.0,
            use_global_light: false,
            gloss_contour: Default::default(),
            gloss_anti_alias: false,
            highlight: FxCommon::new(BlendMode::Screen, 0.75),
            highlight_color: Color::WHITE,
            shadow: FxCommon::new(BlendMode::Multiply, 0.75),
            shadow_color: Color::BLACK,
            contour: None,
            texture: None,
        }));
        assert!(!layer_effects_native_gpu(&bevel_layer));

        let mut wide_stroke = Layer::raster("WideStroke", PixelFormat::RGBA8);
        wide_stroke.effects.enabled = true;
        wide_stroke.effects.items.push(Effect::Stroke(StrokeFx {
            common: FxCommon::new(BlendMode::Normal, 1.0),
            size: 121.0,
            position: StrokePosition::Outside,
            paint: FxPaint::Color(Color::BLACK),
            overprint: false,
        }));
        assert!(!layer_effects_native_gpu(&wide_stroke));
    }

    #[test]
    fn native_style_off_canvas_shadow_not_clipped_at_edge() {
        let mut layer = Layer::raster("EdgeShadow", PixelFormat::RGBA8);
        layer.effects.enabled = true;
        layer.effects.items.push(Effect::DropShadow(Shadow {
            common: FxCommon::new(BlendMode::Multiply, 0.75),
            color: Color::BLACK,
            angle: 120.0,
            use_global_light: false,
            distance: 40.0,
            spread: 0.0,
            size: 40.0,
            contour: Contour::Linear,
            anti_alias: false,
            noise: 0.0,
            knocks_out: true,
        }));
        layer.effects.items.push(Effect::Stroke(StrokeFx {
            common: FxCommon::new(BlendMode::Normal, 1.0),
            size: 100.0,
            position: photocraft_doc::StrokePosition::Outside,
            paint: FxPaint::Color(Color::rgb(1.0, 0.0, 0.0)),
            overprint: false,
        }));
        assert!(layer_effects_native_gpu(&layer), "Stroke 100px and DropShadow must stay native GPU");
        assert!(effect_is_native_gpu(&layer.effects.items[1]), "Stroke 100px accepted natively");

        // Off-canvas source whose bounds sit partly left of dst_rect (x0 = -30..20).
        let dst_rect = Rect::new(0, 0, 256, 256);
        let source = LayerSource {
            solid: Some([1.0, 0.0, 0.0, 1.0]),
            tex: None,
            mask: None,
            baked_fill_opacity: false,
            scratch_returns: Vec::new(),
        };
        let (out_rect, work_rect) = compute_native_style_rects(&layer, &source, &Affine::IDENTITY, dst_rect, 4096);
        assert_eq!(out_rect, dst_rect);
        assert!(work_rect.x0 < dst_rect.x0, "work_rect must pad beyond left edge of dst_rect");
        assert!(work_rect.y0 < dst_rect.y0, "work_rect must pad beyond top edge of dst_rect");
        assert!(work_rect.x1 > dst_rect.x1, "work_rect must pad beyond right edge of dst_rect");
        assert!(work_rect.y1 > dst_rect.y1, "work_rect must pad beyond bottom edge of dst_rect");
        assert!(work_rect.width() <= 4096 && work_rect.height() <= 4096);

        // Clamping to tight max_dim keeps work_rect <= max_dim and contains out_rect.
        let (out_clamped, work_clamped) = compute_native_style_rects(&layer, &source, &Affine::IDENTITY, dst_rect, 300);
        assert_eq!(out_clamped, dst_rect);
        assert_eq!(work_clamped.width(), 300);
        assert_eq!(work_clamped.height(), 300);
        assert!(work_clamped.contains_rect(&out_clamped));

        // Interactive draft attenuation caps style blur sigma at 16px while full render keeps exact sigma.
        assert!((style_blur_sigma(50.0, true) - 16.0).abs() < 1e-5);
        assert!((style_blur_sigma(50.0, false) - (50.0 * 0.816)).abs() < 1e-5);
    }

    #[test]
    fn uses_anim_gpu_true_for_static_doc_with_track_matte() {
        let mut doc = Document::new("static-matte", Size::new(64, 64), ColorMode::Rgb, SampleType::U8);
        assert!(doc.timeline.is_none());
        let mut target = Layer::raster("Target", PixelFormat::RGBA8);
        let mut matte = Layer::raster("Matte", PixelFormat::RGBA8);
        matte.matte_hidden = true;
        target.track_matte = Some(photocraft_doc::TrackMatte::new(photocraft_doc::TrackMatteMode::Alpha, matte.id));
        doc.layers.push(target);
        doc.layers.push(matte);

        assert!(doc.has_active_track_matte());
        assert!(AnimGpuRenderer::uses_anim_gpu(&doc));
        assert!(AnimGpuRenderer::supports(&doc, 4096).is_ok());
        assert!(matches!(crate::plan::plan(&doc), Err(Unsupported(_))));
    }

    #[test]
    fn jfa_schedule_reaches_120px_without_exceeding_step_64() {
        let steps_120 = style_jfa_steps(120.0);
        assert_eq!(steps_120, [64, 64, 32, 16, 8, 4, 2, 1]);
        assert!(steps_120.iter().all(|&s| s <= 64));
        assert!(steps_120.iter().sum::<u32>() >= 120);
        assert_eq!(steps_120.iter().filter(|&&s| s == 64).count(), 2);

        assert_eq!(style_jfa_steps(64.0), [64, 32, 16, 8, 4, 2, 1]);
        assert_eq!(style_jfa_steps(12.0), [16, 8, 4, 2, 1]);
        assert_eq!(style_jfa_steps(1.0), [1]);
    }

    #[test]
    fn uses_anim_gpu_stays_true_when_track_matte_bypassed_on_static_doc() {
        let mut doc = Document::new("static-matte-bypass", Size::new(64, 64), ColorMode::Rgb, SampleType::U8);
        assert!(doc.timeline.is_none());
        let mut target = Layer::raster("Target", PixelFormat::RGBA8);
        let mut matte = Layer::raster("Matte", PixelFormat::RGBA8);
        matte.matte_hidden = true;
        let mut tm = photocraft_doc::TrackMatte::new(photocraft_doc::TrackMatteMode::Alpha, matte.id);
        tm.enabled = false;
        target.track_matte = Some(tm);
        doc.layers.push(target);
        doc.layers.push(matte);

        assert!(!doc.has_active_track_matte());
        assert!(doc.has_matte_hidden_layers());
        assert!(AnimGpuRenderer::uses_anim_gpu(&doc));
        assert!(AnimGpuRenderer::supports(&doc, 4096).is_ok());
        assert!(matches!(crate::plan::plan(&doc), Err(Unsupported(_))));
    }
}
