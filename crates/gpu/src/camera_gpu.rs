//! Self-contained wgpu 2D/2.5D Camera, Multiplane, Particles & Post-FX preview renderer.
//!
//! Renders 2D Camera and 2.5D Multiplane scenes (Parallax, Dolly Z, 4x–8x Motion Blur, separable
//! Gaussian DoF, Atmospheric Haze, Z-interleaved 2.5D Particles, full Camera Post-FX, HUD-pinned
//! layers, and optional Rec.709 Value Check) directly into a caller-provided `Rgba8Unorm`
//! premultiplied sRGB texture view with zero CPU readback.

use std::collections::HashMap;
use std::num::NonZeroU64;

use photocraft_color::{BlendMode, ColorMode, SampleType};
use photocraft_compose::multiplane::{GPU_PLANE_MAX_PIXELS, GpuDepthPlane, build_gpu_multiplane_plan, collect_shutter_samples};
use photocraft_compose::particles::{ProjectedParticle, evaluate_particles_for_camera};
use photocraft_doc::camera::{
    CameraBloom, CameraChromaticAberration, CameraPostFx, MAX_POST_FX_BLOOM_INTENSITY, MAX_POST_FX_BLOOM_RADIUS_PX, MAX_POST_FX_CA_STRENGTH_PX,
    MAX_POST_FX_GRAIN_SIZE, MAX_POST_FX_LETTERBOX_PCT, MIN_POST_FX_BLOOM_RADIUS_PX, MIN_POST_FX_GRAIN_SIZE,
};
use photocraft_doc::{
    CameraDepthPose, CameraPose, CameraTrack, DocId, Document, Group, Layer, LayerContent, LayerDepthProjection, MAX_GROUP_DEPTH, ParticleKind, clamp_depth_z,
};
use photocraft_geom::{Affine, Point, Rect, Size};

use crate::adjust_gpu::{AdjustDispatch, AdjustGpuPass, adjustment_supported, probe_r32f_lut};
use crate::health::DeviceHealth;
use crate::paging::{first_error, scoped_work};
use crate::plan::{Unsupported, mode_index};
use crate::textures::Tex;

/// WGSL source for the GPU camera/multiplane/particles/post-FX passes.
pub const CAMERA_GPU_SHADER: &str = include_str!("camera_gpu.wgsl");

/// Default VRAM budget (256 MiB) for cached plane, 2D scene, and HUD textures.
pub const DEFAULT_CAMERA_GPU_CACHE_BYTES: u64 = 256 * 1024 * 1024;

const MIN_CAMERA_GPU_CACHE_BYTES: u64 = 64 << 20;
const MAX_SCRATCH_POOL: usize = 24;
const MAX_ACC_POOL: usize = 8;
const MAX_SHUTTER_SAMPLES: usize = 16;

const DOF_ACTIVE_EPSILON: f32 = 0.25;
const DOF_DOWNSAMPLE_2X_THRESHOLD: f32 = 6.0;
const DOF_DOWNSAMPLE_4X_THRESHOLD: f32 = 20.0;
const NEAR_ALPHA_EPSILON: f32 = 1e-5;

const COMP_FLAG_PARTICLE_ADDITIVE: u32 = 1;
const COMP_FLAG_HDR: u32 = 2;

const VGL_FLAG_VIG: u32 = 1;
const VGL_FLAG_GRAIN: u32 = 2;
const VGL_FLAG_GRAIN_COLORED: u32 = 4;
const VGL_FLAG_LETTERBOX: u32 = 8;

/// Supported render-target and sampling formats probed from an adapter for [`CameraGpuRenderer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CameraGpuFormats {
    /// Accumulator format (`Rgba16Float` or `Rgba8Unorm`; never requires `Rgba32Float`).
    pub acc: wgpu::TextureFormat,
    /// Whether `Rgba16Float` can be bound as a sampled texture.
    pub supports_rgba16f_sample: bool,
    /// Whether 4096-wide `R32Float` LUT textures can be bound (required for LUT-backed adjustments).
    pub supports_r32f_lut: bool,
}

impl CameraGpuFormats {
    fn choose(
        acc_ok: impl Fn(wgpu::TextureFormat) -> bool,
        out_ok: bool,
        supports_rgba16f_sample: bool,
        supports_r32f_lut: bool,
    ) -> Option<Self> {
        if !out_ok {
            return None;
        }
        let acc = [wgpu::TextureFormat::Rgba16Float, wgpu::TextureFormat::Rgba8Unorm]
            .into_iter()
            .find(|&f| acc_ok(f))?;
        Some(Self { acc, supports_rgba16f_sample, supports_r32f_lut })
    }
}

/// Parameters for one zero-readback GPU camera preview render.
pub struct CameraGpuRequest<'a> {
    pub doc: &'a Document,
    pub track: &'a CameraTrack,
    pub frame: usize,
    pub fps: f32,
    pub out_w: u32,
    pub out_h: u32,
    pub value_check: bool,
    pub encode_srgb: bool,
    pub is_interactive_draft: bool,
    pub is_playing: bool,
    pub scene_stamp: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum CameraCacheRole {
    MultiplanePlane,
    Scene2d,
    Hud,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct PlaneTexCacheKey {
    doc_id: DocId,
    fingerprint: u64,
    width: u32,
    height: u32,
    role: CameraCacheRole,
}

#[derive(Clone, Copy)]
struct SourceMapping {
    origin_x: f64,
    origin_y: f64,
    scale_x: f64,
    scale_y: f64,
}

struct CachedPlaneTex {
    tex: Tex,
    bytes: u64,
    last_used: u64,
    is_static: bool,
}

fn select_plane_eviction_victim<K: Copy>(entries: impl Iterator<Item = (K, bool, u64)>, now_tick: u64) -> Option<K> {
    entries
        .filter(|&(_, _, last_used)| last_used < now_tick)
        .min_by_key(|&(_, is_static, last_used)| (is_static, last_used))
        .map(|(k, _, _)| k)
}

type ScratchEntry = (u32, u32, wgpu::TextureFormat, Tex);

struct Pipelines {
    straight_to_premul_bgl: wgpu::BindGroupLayout,
    resample_bgl: wgpu::BindGroupLayout,
    blur_bgl: wgpu::BindGroupLayout,
    comp_bgl: wgpu::BindGroupLayout,
    particle_bgl: wgpu::BindGroupLayout,
    ca_bgl: wgpu::BindGroupLayout,
    bloom_extract_bgl: wgpu::BindGroupLayout,
    bloom_comp_bgl: wgpu::BindGroupLayout,
    vgl_bgl: wgpu::BindGroupLayout,
    out_bgl: wgpu::BindGroupLayout,
    straight_to_premul: wgpu::RenderPipeline,
    plane_resample: wgpu::RenderPipeline,
    downsample_2x: wgpu::RenderPipeline,
    blur_h: wgpu::RenderPipeline,
    blur_v: wgpu::RenderPipeline,
    plane_composite: wgpu::RenderPipeline,
    particle_normal: wgpu::RenderPipeline,
    particle_additive: wgpu::RenderPipeline,
    post_ca: wgpu::RenderPipeline,
    post_bloom_extract: wgpu::RenderPipeline,
    post_bloom_composite: wgpu::RenderPipeline,
    post_vgl: wgpu::RenderPipeline,
    camera_output: wgpu::RenderPipeline,
}

#[derive(Clone, Copy)]
struct PlaneSample {
    effective_pose: CameraPose,
    proj: LayerDepthProjection,
    roi: Rect,
}

/// Self-contained wgpu 2D/2.5D Camera, Multiplane, Particles & Post-FX renderer.
pub struct CameraGpuRenderer {
    pipes: Pipelines,
    adjust_pass: AdjustGpuPass,
    formats: CameraGpuFormats,
    dummy_rgba: Tex,
    plane_cache: HashMap<PlaneTexCacheKey, CachedPlaneTex>,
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

impl CameraGpuRenderer {
    /// Probes `adapter` for preview accumulator and output formats (`Rgba16Float -> Rgba8Unorm`).
    pub fn preferred_formats(adapter: &wgpu::Adapter) -> Option<CameraGpuFormats> {
        let acc_req = wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST;
        let out_req = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        let out_ok = adapter
            .get_texture_format_features(wgpu::TextureFormat::Rgba8Unorm)
            .allowed_usages
            .contains(out_req);
        let supports_rgba16f_sample = adapter
            .get_texture_format_features(wgpu::TextureFormat::Rgba16Float)
            .allowed_usages
            .contains(wgpu::TextureUsages::TEXTURE_BINDING);
        let max_dim = adapter.limits().max_texture_dimension_2d;
        let supports_r32f_lut = probe_r32f_lut(adapter, max_dim);
        CameraGpuFormats::choose(
            |f| adapter.get_texture_format_features(f).allowed_usages.contains(acc_req),
            out_ok,
            supports_rgba16f_sample,
            supports_r32f_lut,
        )
    }

    /// Checks whether `(doc, track, out_w, out_h)` can be rendered by [`CameraGpuRenderer`].
    pub fn supports(doc: &Document, track: &CameraTrack, out_w: u32, out_h: u32, max_dim: u32) -> Result<(), Unsupported> {
        validate_camera_scene(doc, track, out_w, out_h, max_dim, max_dim >= 4096)
    }

    /// Checks whether `(doc, track, out_w, out_h)` is supported with probed `formats`.
    pub fn supports_with_formats(
        doc: &Document,
        track: &CameraTrack,
        out_w: u32,
        out_h: u32,
        max_dim: u32,
        formats: CameraGpuFormats,
    ) -> Result<(), Unsupported> {
        validate_camera_scene(doc, track, out_w, out_h, max_dim, formats.supports_r32f_lut)
    }

    /// Creates a new [`CameraGpuRenderer`] for `device` using probed `formats`.
    pub fn new(device: &wgpu::Device, formats: CameraGpuFormats) -> Result<Self, Unsupported> {
        let (renderer, error) = first_error(device, || Self::build(device, formats));
        match error {
            Some(e) => Err(Unsupported(format!("couldn't build camera-gpu pipelines: {e}"))),
            None => Ok(renderer),
        }
    }

    /// Attaches a shared [`DeviceHealth`] watcher so device loss/errors abort cleanly.
    pub fn set_health(&mut self, health: DeviceHealth) {
        self.health = Some(health);
    }

    /// Sets the VRAM cache budget (clamped to at least 64 MiB) and evicts excess entries immediately.
    pub fn set_cache_budget(&mut self, bytes: u64) {
        self.cache_budget = bytes.max(MIN_CAMERA_GPU_CACHE_BYTES);
        self.tick = self.tick.saturating_add(1);
        self.evict_cache_for(0);
    }

    /// Drops every cached plane/scene/HUD texture owned by `doc`.
    pub fn forget_doc(&mut self, doc: DocId) {
        self.retain_docs(|d| d != doc);
    }

    /// Retains only cached textures for documents where `keep(doc_id)` returns `true`.
    pub fn retain_docs(&mut self, keep: impl Fn(DocId) -> bool) {
        self.plane_cache.retain(|k, _| keep(k.doc_id));
        self.cache_bytes = self.plane_cache.values().map(|e| e.bytes).sum();
    }

    /// Releases all cached plane textures, accumulator slots, and scratch textures immediately.
    pub fn clear_caches(&mut self) {
        self.plane_cache.clear();
        self.adjust_pass.clear_caches();
        self.cache_bytes = 0;
        self.acc_pool.clear();
        self.acc_size = [0, 0];
        self.scratch_pool.clear();
        self.uniform_pool.clear();
        self.uniform_in_flight.clear();
    }

    /// Renders `req` directly into caller-provided `Rgba8Unorm` `dst_view` with zero CPU readback.
    /// When `anim_gpu` is provided on the same device, animated Multiplane planes and 2D Camera
    /// scenes execute GPU-to-GPU on the same `wgpu::CommandEncoder` with zero CPU rasterization.
    pub fn render_into(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        req: &CameraGpuRequest<'_>,
        dst_view: &wgpu::TextureView,
        anim_gpu: Option<&mut crate::anim_gpu::AnimGpuRenderer>,
    ) -> Result<(), Unsupported> {
        if let Some(f) = self.health.as_ref().and_then(DeviceHealth::fault) {
            return Err(Unsupported(f.to_string()));
        }
        let max_dim = device.limits().max_texture_dimension_2d;
        Self::supports_with_formats(req.doc, req.track, req.out_w, req.out_h, max_dim, self.formats)?;

        let result = scoped_work(device, self.health.clone(), || {
            self.render_inner(device, queue, req, max_dim, dst_view, anim_gpu)
        });
        if result.is_err() {
            self.clear_caches();
        }
        result
    }

    fn build(device: &wgpu::Device, formats: CameraGpuFormats) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pc_camera_gpu"),
            source: wgpu::ShaderSource::Wgsl(CAMERA_GPU_SHADER.into()),
        });
        let pipes = build_pipelines(device, &module, formats.acc);
        let adjust_pass = AdjustGpuPass::new(device, formats.acc, formats.supports_r32f_lut);
        let dummy_rgba = Tex::new(
            device,
            "pc_camera_dummy_rgba",
            1,
            1,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        );
        Self {
            pipes,
            adjust_pass,
            formats,
            dummy_rgba,
            plane_cache: HashMap::new(),
            cache_bytes: 0,
            cache_budget: DEFAULT_CAMERA_GPU_CACHE_BYTES,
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

    fn render_inner(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        req: &CameraGpuRequest<'_>,
        max_dim: u32,
        dst_view: &wgpu::TextureView,
        anim_gpu: Option<&mut crate::anim_gpu::AnimGpuRenderer>,
    ) -> Result<(), Unsupported> {
        if !self.warmed_up {
            // Land the first submission on an empty buffer for Linux AMD RADV warmup.
            queue.submit(std::iter::empty::<wgpu::CommandBuffer>());
            self.warmed_up = true;
        }
        self.tick = self.tick.saturating_add(1);
        self.recycle_uniform_bufs();
        let out_size = [req.out_w, req.out_h];
        if self.acc_size != out_size {
            self.acc_pool.clear();
            self.acc_size = out_size;
        }

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("pc_camera_gpu") });
        let mut acc = if req.track.enabled && req.track.multiplane.enabled {
            self.render_multiplane_scene(device, queue, &mut encoder, req, max_dim, anim_gpu)?
        } else {
            self.render_2d_scene(device, queue, &mut encoder, req, max_dim, anim_gpu)?
        };

        let post_fx = req.track.eval_post_fx_at(req.frame);
        if req.track.enabled && post_fx.is_active() {
            let ref_h = req.track.output_size(req.doc.size).height.max(1);
            let res_scale = (req.out_h as f32 / ref_h as f32).clamp(0.05, 4.0);
            acc = self.apply_post_fx(device, queue, &mut encoder, acc, &post_fx, req.frame, req.out_w, req.out_h, res_scale);
        }

        let hud = if req.doc.has_camera_ignored_layers() {
            Some(self.fetch_or_upload_hud(device, queue, req, max_dim))
        } else {
            None
        };
        self.dispatch_output_pass(device, queue, &mut encoder, &acc.view, hud.as_ref(), req, dst_view);

        queue.submit([encoder.finish()]);
        self.recycle_uniform_bufs();
        self.release_acc(acc);
        self.trim_scratch_pool();
        Ok(())
    }

    // ---- Pool & Cache Management -----------------------------------------------------------

    fn acquire_acc(&mut self, device: &wgpu::Device, size: [u32; 2]) -> Tex {
        if size == self.acc_size
            && let Some(t) = self.acc_pool.pop()
        {
            return t;
        }
        Tex::new(
            device,
            "pc_cam_acc",
            size[0].max(1),
            size[1].max(1),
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
        if [sz.width, sz.height] == self.acc_size && self.acc_pool.len() < MAX_ACC_POOL {
            self.acc_pool.push(tex);
        }
    }

    fn acquire_scratch(&mut self, device: &wgpu::Device, w: u32, h: u32, format: wgpu::TextureFormat) -> Tex {
        let (w, h) = (w.max(1), h.max(1));
        if let Some(pos) = self.scratch_pool.iter().position(|(sw, sh, sf, _)| *sw == w && *sh == h && *sf == format) {
            return self.scratch_pool.swap_remove(pos).3;
        }
        Tex::new(
            device,
            "pc_cam_scratch",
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

    fn recycle_uniform_bufs(&mut self) {
        for (sz, buf) in self.uniform_in_flight.drain(..) {
            let bucket = self.uniform_pool.entry(sz).or_default();
            if bucket.len() < 64 {
                bucket.push(buf);
            }
        }
    }

    fn acquire_uniform_buf(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, label: &str, bytes: &[u8]) -> wgpu::Buffer {
        let padded = (bytes.len() as u64).next_multiple_of(16).max(16);
        let buf = self.uniform_pool.get_mut(&padded).and_then(Vec::pop).unwrap_or_else(|| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: padded,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        if bytes.len().is_multiple_of(4) && (bytes.len() as u64) <= padded {
            queue.write_buffer(&buf, 0, bytes);
        } else {
            let mut tmp = vec![0u8; padded as usize];
            let n = bytes.len().min(tmp.len());
            tmp[..n].copy_from_slice(&bytes[..n]);
            queue.write_buffer(&buf, 0, &tmp);
        }
        self.uniform_in_flight.push((padded, buf.clone()));
        buf
    }

    fn evict_cache_for(&mut self, incoming: u64) {
        let now_tick = self.tick;
        while self.cache_bytes.saturating_add(incoming) > self.cache_budget {
            let victim = select_plane_eviction_victim(
                self.plane_cache.iter().map(|(&k, e)| (k, e.is_static, e.last_used)),
                now_tick,
            );
            let Some(k) = victim else {
                break;
            };
            if let Some(removed) = self.plane_cache.remove(&k) {
                self.cache_bytes = self.cache_bytes.saturating_sub(removed.bytes);
            }
        }
    }

    fn cache_lookup(&mut self, key: PlaneTexCacheKey) -> Option<Tex> {
        let entry = self.plane_cache.get_mut(&key)?;
        entry.last_used = self.tick;
        Some(entry.tex.clone())
    }

    fn cache_insert(&mut self, key: PlaneTexCacheKey, tex: Tex, bytes: u64, is_static: bool) {
        if bytes > self.cache_budget {
            return;
        }
        if let Some(prev) = self.plane_cache.remove(&key) {
            self.cache_bytes = self.cache_bytes.saturating_sub(prev.bytes);
        }
        self.evict_cache_for(bytes);
        if self.cache_bytes.saturating_add(bytes) <= self.cache_budget {
            self.cache_bytes = self.cache_bytes.saturating_add(bytes);
            self.plane_cache.insert(key, CachedPlaneTex { tex, bytes, last_used: self.tick, is_static });
        }
    }

    // ---- Plane / Scene / HUD Texture Fetch & Upload ----------------------------------------

    fn upload_premul_buffer(&self, device: &wgpu::Device, queue: &wgpu::Queue, label: &str, buf: &photocraft_compose::Buffer, high_bit: bool) -> (Tex, u64) {
        let w = buf.rect.width().max(1);
        let h = buf.rect.height().max(1);
        let use_f16 = high_bit && self.formats.supports_rgba16f_sample;
        let (format, bpp, bytes) = if use_f16 {
            let mut out = Vec::with_capacity(buf.px.len().saturating_mul(8));
            let c_safe = |v: f32| if v.is_finite() { v.max(0.0) } else { 0.0 };
            for p in &buf.px {
                let a = clamp01(p[3]);
                for c in [c_safe(p[0]) * a, c_safe(p[1]) * a, c_safe(p[2]) * a, a] {
                    out.extend_from_slice(&crate::f32_to_f16(c).to_le_bytes());
                }
            }
            (wgpu::TextureFormat::Rgba16Float, 8u32, out)
        } else {
            let mut out = Vec::with_capacity(buf.px.len().saturating_mul(4));
            for p in &buf.px {
                let a = clamp01(p[3]);
                out.push((clamp01(p[0]) * a * 255.0 + 0.5) as u8);
                out.push((clamp01(p[1]) * a * 255.0 + 0.5) as u8);
                out.push((clamp01(p[2]) * a * 255.0 + 0.5) as u8);
                out.push((a * 255.0 + 0.5) as u8);
            }
            (wgpu::TextureFormat::Rgba8Unorm, 4u32, out)
        };
        let tex = Tex::new(device, label, w, h, format, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
        queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &tex.texture, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            &bytes,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * bpp), rows_per_image: Some(h) },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        let total_bytes = u64::from(w) * u64::from(h) * u64::from(bpp);
        (tex, total_bytes)
    }

    fn dispatch_straight_to_premul(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        src_view: &wgpu::TextureView,
        dst_view: &wgpu::TextureView,
    ) {
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pc_cam_s2p_bg"),
            layout: &self.pipes.straight_to_premul_bgl,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(src_view) }],
        });
        draw_fullscreen(encoder, dst_view, &self.pipes.straight_to_premul, &bg, "pc_cam_s2p");
    }

    #[allow(clippy::too_many_arguments)]
    fn handoff_straight_to_premul(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        src_view: &wgpu::TextureView,
        size: [u32; 2],
        skip_cache: bool,
        is_static: bool,
        cache_key: PlaneTexCacheKey,
        label: &str,
    ) -> (Tex, bool) {
        let [w, h] = [size[0].max(1), size[1].max(1)];
        let dst = if skip_cache {
            self.acquire_scratch(device, w, h, self.formats.acc)
        } else {
            Tex::new(
                device,
                label,
                w,
                h,
                self.formats.acc,
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            )
        };
        self.dispatch_straight_to_premul(device, encoder, src_view, &dst.view);
        if !skip_cache {
            let bpp = if self.formats.acc == wgpu::TextureFormat::Rgba16Float { 8u64 } else { 4u64 };
            let bytes = u64::from(w) * u64::from(h) * bpp;
            self.cache_insert(cache_key, dst.clone(), bytes, is_static);
        }
        (dst, skip_cache)
    }

    #[allow(clippy::too_many_arguments)]
    fn fetch_or_upload_plane(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        req: &CameraGpuRequest<'_>,
        plane: &GpuDepthPlane,
        max_dim: u32,
        anim_gpu: Option<&mut crate::anim_gpu::AnimGpuRenderer>,
    ) -> (Tex, [u32; 2], SourceMapping, bool) {
        let bounds = plane.rest_content_bounds;
        let full_pixels = u64::from(bounds.width()).saturating_mul(u64::from(bounds.height()));
        let oversized = full_pixels > GPU_PLANE_MAX_PIXELS || bounds.width() > max_dim || bounds.height() > max_dim;
        let (tex_w, tex_h, map) = if oversized {
            let (rw, rh) = quantized_reduced_dims(req.doc.size, Size::new(req.out_w, req.out_h), max_dim);
            let m = SourceMapping {
                origin_x: 0.0,
                origin_y: 0.0,
                scale_x: f64::from(rw) / f64::from(req.doc.size.width.max(1)),
                scale_y: f64::from(rh) / f64::from(req.doc.size.height.max(1)),
            };
            (rw, rh, m)
        } else {
            let m = SourceMapping {
                origin_x: f64::from(bounds.x0),
                origin_y: f64::from(bounds.y0),
                scale_x: 1.0,
                scale_y: 1.0,
            };
            (bounds.width().max(1), bounds.height().max(1), m)
        };

        let skip_cache = !plane.is_static && (req.is_interactive_draft || (req.is_playing && plane.has_anim_fx_or_puppet));
        let key = PlaneTexCacheKey {
            doc_id: req.doc.id,
            fingerprint: plane.fingerprint,
            width: tex_w,
            height: tex_h,
            role: CameraCacheRole::MultiplanePlane,
        };
        if !skip_cache
            && let Some(hit) = self.cache_lookup(key)
        {
            return (hit, [tex_w, tex_h], map, false);
        }

        // GPU-to-GPU plane handoff on the same CommandEncoder (zero CPU raster/readback/upload).
        if !oversized
            && let Some(anim) = anim_gpu
            && let Ok(straight_tex) =
                anim.render_region_into_encoder(device, queue, encoder, &plane.sub_doc, req.frame, bounds, req.is_interactive_draft)
        {
            let (premul, is_scratch) = self.handoff_straight_to_premul(
                device,
                encoder,
                &straight_tex.view,
                [tex_w, tex_h],
                skip_cache,
                plane.is_static,
                key,
                "pc_cam_plane_gpu",
            );
            anim.release_handoff_tex(straight_tex);
            return (premul, [tex_w, tex_h], map, is_scratch);
        }

        let _draft = req.is_interactive_draft.then(photocraft_compose::InteractiveDraftGuard::enter);
        let buf = if oversized {
            photocraft_compose::render_reduced_at_frame(&plane.sub_doc, tex_w, tex_h, req.frame)
        } else {
            photocraft_compose::render_at_frame(&plane.sub_doc, bounds, req.frame)
        };
        drop(_draft);

        let actual_w = buf.rect.width().max(1);
        let actual_h = buf.rect.height().max(1);
        let actual_map = if oversized {
            SourceMapping {
                origin_x: 0.0,
                origin_y: 0.0,
                scale_x: f64::from(actual_w) / f64::from(req.doc.size.width.max(1)),
                scale_y: f64::from(actual_h) / f64::from(req.doc.size.height.max(1)),
            }
        } else {
            map
        };
        let high_bit = req.doc.depth != SampleType::U8;
        let (tex, bytes) = self.upload_premul_buffer(device, queue, "pc_cam_plane", &buf, high_bit);
        if !skip_cache {
            let store_key = PlaneTexCacheKey { width: actual_w, height: actual_h, ..key };
            self.cache_insert(store_key, tex.clone(), bytes, plane.is_static);
        }
        (tex, [actual_w, actual_h], actual_map, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn fetch_or_upload_2d_scene(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        req: &CameraGpuRequest<'_>,
        max_dim: u32,
        anim_gpu: Option<&mut crate::anim_gpu::AnimGpuRenderer>,
    ) -> (Tex, [u32; 2], SourceMapping, bool) {
        let doc_size = req.doc.size;
        let oversized = doc_size.area() > GPU_PLANE_MAX_PIXELS || doc_size.width > max_dim || doc_size.height > max_dim;
        let (tex_w, tex_h) = if oversized {
            quantized_reduced_dims(doc_size, Size::new(req.out_w, req.out_h), max_dim)
        } else {
            (doc_size.width.max(1), doc_size.height.max(1))
        };
        let map = SourceMapping {
            origin_x: 0.0,
            origin_y: 0.0,
            scale_x: f64::from(tex_w) / f64::from(doc_size.width.max(1)),
            scale_y: f64::from(tex_h) / f64::from(doc_size.height.max(1)),
        };
        let is_dynamic = req.doc.has_active_anim_fx()
            || req.doc.has_active_anim_motion()
            || req.doc.has_active_anim_puppet()
            || req.doc.has_video_layers();
        let skip_cache = is_dynamic && (req.is_interactive_draft || req.is_playing);
        let key = PlaneTexCacheKey {
            doc_id: req.doc.id,
            fingerprint: req.scene_stamp,
            width: tex_w,
            height: tex_h,
            role: CameraCacheRole::Scene2d,
        };
        if !skip_cache
            && let Some(hit) = self.cache_lookup(key)
        {
            return (hit, [tex_w, tex_h], map, false);
        }

        let stripped;
        let scene_doc = if req.doc.has_camera_ignored_layers() {
            stripped = clone_without_ignored_layers(req.doc, req.frame);
            &stripped
        } else {
            req.doc
        };

        // GPU-to-GPU 2D scene handoff on the same CommandEncoder.
        if !oversized
            && let Some(anim) = anim_gpu
            && let Ok(straight_tex) =
                anim.render_region_into_encoder(device, queue, encoder, scene_doc, req.frame, scene_doc.bounds(), req.is_interactive_draft)
        {
            let (premul, is_scratch) = self.handoff_straight_to_premul(
                device,
                encoder,
                &straight_tex.view,
                [tex_w, tex_h],
                skip_cache,
                !is_dynamic,
                key,
                "pc_cam_scene2d_gpu",
            );
            anim.release_handoff_tex(straight_tex);
            return (premul, [tex_w, tex_h], map, is_scratch);
        }

        let _draft = req.is_interactive_draft.then(photocraft_compose::InteractiveDraftGuard::enter);
        let buf = if oversized {
            photocraft_compose::render_reduced_at_frame(scene_doc, tex_w, tex_h, req.frame)
        } else {
            photocraft_compose::render_at_frame(scene_doc, scene_doc.bounds(), req.frame)
        };
        drop(_draft);

        let actual_w = buf.rect.width().max(1);
        let actual_h = buf.rect.height().max(1);
        let actual_map = SourceMapping {
            origin_x: 0.0,
            origin_y: 0.0,
            scale_x: f64::from(actual_w) / f64::from(doc_size.width.max(1)),
            scale_y: f64::from(actual_h) / f64::from(doc_size.height.max(1)),
        };
        let (tex, bytes) = self.upload_premul_buffer(device, queue, "pc_cam_scene2d", &buf, req.doc.depth != SampleType::U8);
        if !skip_cache {
            self.cache_insert(PlaneTexCacheKey { width: actual_w, height: actual_h, ..key }, tex.clone(), bytes, !is_dynamic);
        }
        (tex, [actual_w, actual_h], actual_map, false)
    }

    fn fetch_or_upload_hud(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        req: &CameraGpuRequest<'_>,
        max_dim: u32,
    ) -> (Tex, [u32; 2], SourceMapping) {
        let doc_size = req.doc.size;
        let oversized = doc_size.area() > GPU_PLANE_MAX_PIXELS || doc_size.width > max_dim || doc_size.height > max_dim;
        let (tex_w, tex_h) = if oversized {
            quantized_reduced_dims(doc_size, Size::new(req.out_w, req.out_h), max_dim)
        } else {
            (doc_size.width.max(1), doc_size.height.max(1))
        };
        let map = SourceMapping {
            origin_x: 0.0,
            origin_y: 0.0,
            scale_x: f64::from(tex_w) / f64::from(doc_size.width.max(1)),
            scale_y: f64::from(tex_h) / f64::from(doc_size.height.max(1)),
        };
        let key = PlaneTexCacheKey {
            doc_id: req.doc.id,
            fingerprint: req.scene_stamp,
            width: tex_w,
            height: tex_h,
            role: CameraCacheRole::Hud,
        };
        if let Some(hit) = self.cache_lookup(key) {
            return (hit, [tex_w, tex_h], map);
        }

        let hud_doc = clone_only_ignored_layers(req.doc, req.frame);
        let buf = if oversized {
            photocraft_compose::render_reduced_at_frame(&hud_doc, tex_w, tex_h, req.frame)
        } else {
            photocraft_compose::render_at_frame(&hud_doc, hud_doc.bounds(), req.frame)
        };
        let actual_w = buf.rect.width().max(1);
        let actual_h = buf.rect.height().max(1);
        let actual_map = SourceMapping {
            origin_x: 0.0,
            origin_y: 0.0,
            scale_x: f64::from(actual_w) / f64::from(doc_size.width.max(1)),
            scale_y: f64::from(actual_h) / f64::from(doc_size.height.max(1)),
        };
        let (tex, bytes) = self.upload_premul_buffer(device, queue, "pc_cam_hud", &buf, req.doc.depth != SampleType::U8);
        self.cache_insert(PlaneTexCacheKey { width: actual_w, height: actual_h, ..key }, tex.clone(), bytes, !req.doc.has_video_layers());
        (tex, [actual_w, actual_h], actual_map)
    }

    // ---- 2D & 2.5D Scene Renderers ---------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn render_multiplane_scene(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        req: &CameraGpuRequest<'_>,
        max_dim: u32,
        mut anim_gpu: Option<&mut crate::anim_gpu::AnimGpuRenderer>,
    ) -> Result<Tex, Unsupported> {
        let out_size = Size::new(req.out_w, req.out_h);
        let plan = build_gpu_multiplane_plan(req.doc, req.track, req.frame, req.fps, out_size);
        let mut acc = self.acquire_cleared_acc(device, encoder, [req.out_w, req.out_h]);
        let mut p_cursor = 0usize;
        let hdr = req.doc.depth == SampleType::F32;

        for plane in &plan.planes {
            if plane.blend == BlendMode::Dissolve {
                self.release_acc(acc);
                return Err(Unsupported("camera-gpu: Dissolve blend mode inside Multiplane not supported".into()));
            }
            if p_cursor < plan.particles.len() {
                let mut end = p_cursor;
                while plan.particles.get(end).is_some_and(|pt| pt.z > plane.z_depth) {
                    end += 1;
                }
                if end > p_cursor
                    && let Some(slice) = plan.particles.get(p_cursor..end)
                {
                    acc = self.render_particle_slice(device, queue, encoder, acc, out_size, slice);
                    p_cursor = end;
                }
            }
            if plane.is_adjustment {
                acc = self.apply_adjustment_plane_gpu(device, queue, encoder, req, plane, &plan.shutter, acc, hdr)?;
            } else {
                acc = self.render_single_multiplane(
                    device,
                    queue,
                    encoder,
                    req,
                    plane,
                    &plan.shutter,
                    acc,
                    max_dim,
                    hdr,
                    anim_gpu.as_deref_mut(),
                );
            }
        }

        if p_cursor < plan.particles.len()
            && let Some(slice) = plan.particles.get(p_cursor..)
        {
            acc = self.render_particle_slice(device, queue, encoder, acc, out_size, slice);
        }
        Ok(acc)
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_adjustment_plane_gpu(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        req: &CameraGpuRequest<'_>,
        plane: &GpuDepthPlane,
        shutter: &[(CameraPose, CameraDepthPose)],
        acc: Tex,
        hdr: bool,
    ) -> Result<Tex, Unsupported> {
        let Some(layer) = plane.sub_doc.layers.first() else {
            return Ok(acc);
        };
        let LayerContent::Adjustment(adj) = &layer.content else {
            return Ok(acc);
        };
        let eff_adj = effective_adjustment(layer, adj, req.frame);
        if !adjustment_supported(&eff_adj, req.doc.mode, req.doc.depth, self.formats.supports_r32f_lut) {
            self.release_acc(acc);
            return Err(Unsupported("camera-gpu: adjustment plane not supported on current GPU formats".into()));
        }
        let out_size = Size::new(req.out_w, req.out_h);
        let haze = req.track.eval_haze_at(req.frame);
        let active = evaluate_plane_samples(req.doc, req.track, plane, shutter, out_size, haze);
        if active.is_empty() {
            return Ok(acc);
        }
        let (_, _, near_alpha) = average_plane_fx(&active);
        let eff_alpha = (near_alpha * plane.motion_opacity).clamp(0.0, 1.0);
        if eff_alpha <= NEAR_ALPHA_EPSILON {
            return Ok(acc);
        }
        let mode = plane.blend;
        let (k, fill) = if layer.fill_opacity < 1.0 && photocraft_compose::psblend::fill_is_special(mode) {
            ((layer.opacity * eff_alpha).clamp(0.0, 1.0), layer.fill_opacity)
        } else {
            ((layer.opacity * layer.fill_opacity * eff_alpha).clamp(0.0, 1.0), 1.0)
        };
        if k <= 0.0 {
            return Ok(acc);
        }
        let next = self.acquire_acc(device, [req.out_w, req.out_h]);
        self.adjust_pass.dispatch(
            device,
            queue,
            encoder,
            AdjustDispatch {
                adj: &eff_adj,
                mode: req.doc.mode,
                depth: req.doc.depth,
                backdrop_view: &acc.view,
                dst_view: &next.view,
                dst_rect: Rect::from_size(out_size),
                mask: None,
                world_affine: Affine::IDENTITY,
                blend: mode,
                opacity: k,
                fill_opacity: fill,
                hdr,
            },
        );
        self.release_acc(acc);
        Ok(next)
    }

    #[allow(clippy::too_many_arguments)]
    fn render_single_multiplane(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        req: &CameraGpuRequest<'_>,
        plane: &GpuDepthPlane,
        shutter: &[(CameraPose, CameraDepthPose)],
        acc: Tex,
        max_dim: u32,
        hdr: bool,
        anim_gpu: Option<&mut crate::anim_gpu::AnimGpuRenderer>,
    ) -> Tex {
        if plane.content_bounds.is_empty() || plane.rest_content_bounds.is_empty() || plane.motion_opacity <= NEAR_ALPHA_EPSILON {
            return acc;
        }
        let out_size = Size::new(req.out_w, req.out_h);
        let haze = req.track.eval_haze_at(req.frame);
        let active = evaluate_plane_samples(req.doc, req.track, plane, shutter, out_size, haze);
        if active.is_empty() {
            return acc;
        }
        let mut union_roi = Rect::EMPTY;
        for s in &active {
            union_roi = union_roi.union(&s.roi);
        }
        union_roi = union_roi.intersect(&req.doc.bounds());
        if union_roi.is_empty() || union_roi.intersect(&plane.content_bounds).is_empty() {
            return acc;
        }

        let (blur_px, haze_factor, near_alpha) = average_plane_fx(&active);
        let eff_alpha = (near_alpha * plane.motion_opacity).clamp(0.0, 1.0);
        if eff_alpha <= NEAR_ALPHA_EPSILON {
            return acc;
        }
        let preview_scale = (req.out_w.max(1) as f32 / req.doc.size.width.max(1) as f32)
            .min(req.out_h.max(1) as f32 / req.doc.size.height.max(1) as f32);
        let scaled_blur_px = blur_px * preview_scale;
        let screen_rect = compute_plane_screen_rect(plane, req.doc.size, out_size, &active, scaled_blur_px);
        if screen_rect.is_empty() {
            return acc;
        }

        let (src_tex, src_sz, map, src_is_scratch) = self.fetch_or_upload_plane(device, queue, encoder, req, plane, max_dim, anim_gpu);
        let inv_world = if affine_is_identity(&plane.world_affine) {
            Affine::IDENTITY
        } else {
            plane.world_affine.inverse().unwrap_or(Affine::IDENTITY)
        };
        let affines: Vec<Affine> = active
            .iter()
            .take(MAX_SHUTTER_SAMPLES)
            .map(|s| fold_source_mapping(s.effective_pose.doc_from_viewport_affine(req.doc.size, out_size).then(&inv_world), map))
            .collect();

        let (rw, rh) = (screen_rect.width().max(1), screen_rect.height().max(1));
        let resampled = self.acquire_scratch(device, rw, rh, self.formats.acc);
        self.dispatch_plane_resample(device, queue, encoder, &src_tex.view, &resampled.view, screen_rect, src_sz, &affines, shutter.len());
        if src_is_scratch {
            self.release_scratch(src_sz[0], src_sz[1], self.formats.acc, src_tex);
        }

        let (final_plane, final_sz) = self.apply_dof_blur_gpu(device, queue, encoder, resampled, [rw, rh], scaled_blur_px);
        let next = self.acquire_acc(device, [req.out_w, req.out_h]);
        let comp_flags = if hdr { COMP_FLAG_HDR } else { 0 };
        self.dispatch_plane_composite(
            device,
            queue,
            encoder,
            &acc.view,
            &final_plane.view,
            &next.view,
            screen_rect,
            final_sz,
            plane.blend,
            comp_flags,
            haze_factor,
            eff_alpha,
            haze.color_rgb,
        );
        self.release_scratch(final_sz[0], final_sz[1], self.formats.acc, final_plane);
        self.release_acc(acc);
        next
    }

    fn render_2d_scene(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        req: &CameraGpuRequest<'_>,
        max_dim: u32,
        anim_gpu: Option<&mut crate::anim_gpu::AnimGpuRenderer>,
    ) -> Result<Tex, Unsupported> {
        let out_size = Size::new(req.out_w, req.out_h);
        let shutter = collect_shutter_samples(req.track, req.frame, req.fps);
        let (src_tex, src_sz, map, src_is_scratch) = self.fetch_or_upload_2d_scene(device, queue, encoder, req, max_dim, anim_gpu);
        let affines: Vec<Affine> = shutter
            .iter()
            .take(MAX_SHUTTER_SAMPLES)
            .map(|(pose, _)| fold_source_mapping(pose.doc_from_viewport_affine(req.doc.size, out_size), map))
            .collect();

        let full_rect = Rect::from_size(out_size);
        let resampled = self.acquire_scratch(device, req.out_w, req.out_h, self.formats.acc);
        self.dispatch_plane_resample(device, queue, encoder, &src_tex.view, &resampled.view, full_rect, src_sz, &affines, shutter.len());
        if src_is_scratch {
            self.release_scratch(src_sz[0], src_sz[1], self.formats.acc, src_tex);
        }

        let cleared = self.acquire_cleared_acc(device, encoder, [req.out_w, req.out_h]);
        let mut acc = self.acquire_acc(device, [req.out_w, req.out_h]);
        let comp_flags = if req.doc.depth == SampleType::F32 { COMP_FLAG_HDR } else { 0 };
        self.dispatch_plane_composite(
            device,
            queue,
            encoder,
            &cleared.view,
            &resampled.view,
            &acc.view,
            full_rect,
            [req.out_w, req.out_h],
            BlendMode::Normal,
            comp_flags,
            0.0,
            1.0,
            [0.0; 3],
        );
        self.release_scratch(req.out_w, req.out_h, self.formats.acc, resampled);
        self.release_acc(cleared);

        if req.track.enabled && req.track.has_active_particles_at(req.frame) {
            let anim_fps = req.doc.timeline.as_ref().map_or(req.fps, |t| if t.fps.is_finite() && t.fps > 0.0 { t.fps } else { req.fps });
            let projected = evaluate_particles_for_camera(req.doc.size, out_size, req.track, &shutter, req.frame, anim_fps, false);
            if !projected.is_empty() {
                acc = self.render_particle_slice(device, queue, encoder, acc, out_size, &projected);
            }
        }
        Ok(acc)
    }

    // ---- Pass 1, 2, 3 Dispatchers ----------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn dispatch_plane_resample(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        src_view: &wgpu::TextureView,
        dst_view: &wgpu::TextureView,
        screen_rect: Rect,
        src_sz: [u32; 2],
        affines: &[Affine],
        total_shutter: usize,
    ) {
        let count = affines.len().min(MAX_SHUTTER_SAMPLES);
        let mut bytes = Vec::with_capacity(544);
        write_f32s(&mut bytes, &[screen_rect.x0 as f32, screen_rect.y0 as f32, src_sz[0] as f32, src_sz[1] as f32]);
        write_u32s(&mut bytes, &[count as u32, total_shutter.max(1) as u32, 0, 0]);
        for i in 0..MAX_SHUTTER_SAMPLES {
            let m = affines.get(i).map_or(Affine::IDENTITY.m, |a| a.m);
            write_f32s(&mut bytes, &[m[0] as f32, m[2] as f32, m[4] as f32, 0.0]);
        }
        for i in 0..MAX_SHUTTER_SAMPLES {
            let m = affines.get(i).map_or(Affine::IDENTITY.m, |a| a.m);
            write_f32s(&mut bytes, &[m[1] as f32, m[3] as f32, m[5] as f32, 0.0]);
        }
        let ubuf = self.acquire_uniform_buf(device, queue, "pc_cam_resample_u", &bytes);
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pc_cam_resample_bg"),
            layout: &self.pipes.resample_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(src_view) },
                wgpu::BindGroupEntry { binding: 2, resource: ubuf.as_entire_binding() },
            ],
        });
        draw_fullscreen(encoder, dst_view, &self.pipes.plane_resample, &bg, "pc_cam_resample");
    }

    fn apply_dof_blur_gpu(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        src: Tex,
        sz: [u32; 2],
        radius: f32,
    ) -> (Tex, [u32; 2]) {
        if !radius.is_finite() || radius <= DOF_ACTIVE_EPSILON {
            return (src, sz);
        }
        let [w, h] = sz;
        if radius <= DOF_DOWNSAMPLE_2X_THRESHOLD || w < 4 || h < 4 {
            let weights = build_dof_gaussian_half_kernel(radius);
            let out = self.run_separable_blur_rgba(device, queue, encoder, &src.view, w, h, &weights);
            self.release_scratch(w, h, self.formats.acc, src);
            return (out, [w, h]);
        }
        if radius > DOF_DOWNSAMPLE_4X_THRESHOLD && w >= 8 && h >= 8 {
            let (w2, h2) = (w.div_ceil(2).max(1), h.div_ceil(2).max(1));
            let ds2 = self.acquire_scratch(device, w2, h2, self.formats.acc);
            self.dispatch_downsample_2x(device, queue, encoder, &src.view, &ds2.view, [w, h], [w2, h2]);
            self.release_scratch(w, h, self.formats.acc, src);

            let (w4, h4) = (w2.div_ceil(2).max(1), h2.div_ceil(2).max(1));
            let ds4 = self.acquire_scratch(device, w4, h4, self.formats.acc);
            self.dispatch_downsample_2x(device, queue, encoder, &ds2.view, &ds4.view, [w2, h2], [w4, h4]);
            self.release_scratch(w2, h2, self.formats.acc, ds2);

            let weights = build_dof_gaussian_half_kernel(radius * 0.25);
            let out = self.run_separable_blur_rgba(device, queue, encoder, &ds4.view, w4, h4, &weights);
            self.release_scratch(w4, h4, self.formats.acc, ds4);
            return (out, [w4, h4]);
        }
        let (w2, h2) = (w.div_ceil(2).max(1), h.div_ceil(2).max(1));
        let ds2 = self.acquire_scratch(device, w2, h2, self.formats.acc);
        self.dispatch_downsample_2x(device, queue, encoder, &src.view, &ds2.view, [w, h], [w2, h2]);
        self.release_scratch(w, h, self.formats.acc, src);

        let weights = build_dof_gaussian_half_kernel(radius * 0.5);
        let out = self.run_separable_blur_rgba(device, queue, encoder, &ds2.view, w2, h2, &weights);
        self.release_scratch(w2, h2, self.formats.acc, ds2);
        (out, [w2, h2])
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_downsample_2x(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        src_view: &wgpu::TextureView,
        dst_view: &wgpu::TextureView,
        src_sz: [u32; 2],
        dst_sz: [u32; 2],
    ) {
        let bytes = make_blur_uniform(src_sz, dst_sz, 0, &[]);
        let ubuf = self.acquire_uniform_buf(device, queue, "pc_cam_blur_u", &bytes);
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pc_cam_ds2_bg"),
            layout: &self.pipes.blur_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(src_view) },
                wgpu::BindGroupEntry { binding: 3, resource: ubuf.as_entire_binding() },
            ],
        });
        draw_fullscreen(encoder, dst_view, &self.pipes.downsample_2x, &bg, "pc_cam_ds2");
    }

    #[allow(clippy::too_many_arguments)]
    fn run_separable_blur_rgba(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        src_view: &wgpu::TextureView,
        w: u32,
        h: u32,
        weights: &[f32],
    ) -> Tex {
        let rad = weights.len().saturating_sub(1).min(64) as i32;
        let bytes = make_blur_uniform([w, h], [w, h], rad, weights);
        let ubuf = self.acquire_uniform_buf(device, queue, "pc_cam_blur_u", &bytes);

        let tmp = self.acquire_scratch(device, w, h, self.formats.acc);
        let bg_h = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pc_cam_blur_h_bg"),
            layout: &self.pipes.blur_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(src_view) },
                wgpu::BindGroupEntry { binding: 3, resource: ubuf.as_entire_binding() },
            ],
        });
        draw_fullscreen(encoder, &tmp.view, &self.pipes.blur_h, &bg_h, "pc_cam_blur_h");

        let dst = self.acquire_scratch(device, w, h, self.formats.acc);
        let bg_v = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pc_cam_blur_v_bg"),
            layout: &self.pipes.blur_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&tmp.view) },
                wgpu::BindGroupEntry { binding: 3, resource: ubuf.as_entire_binding() },
            ],
        });
        draw_fullscreen(encoder, &dst.view, &self.pipes.blur_v, &bg_v, "pc_cam_blur_v");
        self.release_scratch(w, h, self.formats.acc, tmp);
        dst
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_plane_composite(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        backdrop_view: &wgpu::TextureView,
        plane_view: &wgpu::TextureView,
        dst_view: &wgpu::TextureView,
        roi: Rect,
        src_sz: [u32; 2],
        blend: BlendMode,
        flags: u32,
        haze_factor: f32,
        alpha_mul: f32,
        haze_rgb: [f32; 3],
    ) {
        let mode_i = mode_index(blend).max(0);
        let mut bytes = Vec::with_capacity(64);
        write_i32s(&mut bytes, &[roi.x0, roi.y0, roi.width() as i32, roi.height() as i32]);
        write_i32s(&mut bytes, &[src_sz[0] as i32, src_sz[1] as i32, mode_i, flags as i32]);
        write_f32s(&mut bytes, &[clamp01(haze_factor), clamp01(alpha_mul), 0.0, 0.0]);
        write_f32s(&mut bytes, &[clamp01(haze_rgb[0]), clamp01(haze_rgb[1]), clamp01(haze_rgb[2]), 0.0]);
        let ubuf = self.acquire_uniform_buf(device, queue, "pc_cam_comp_u", &bytes);
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pc_cam_comp_bg"),
            layout: &self.pipes.comp_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(backdrop_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(plane_view) },
                wgpu::BindGroupEntry { binding: 4, resource: ubuf.as_entire_binding() },
            ],
        });
        draw_fullscreen(encoder, dst_view, &self.pipes.plane_composite, &bg, "pc_cam_comp");
    }

    // ---- Pass 4: GPU Instanced 2.5D Particles ----------------------------------------------

    fn render_particle_slice(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        mut acc: Tex,
        out_size: Size,
        particles: &[ProjectedParticle],
    ) -> Tex {
        if particles.is_empty() {
            return acc;
        }
        let Some((normal, add)) = partition_particle_slab(particles) else {
            let additive = particles[0].additive();
            return self.render_particle_run(device, queue, encoder, acc, out_size, particles, additive);
        };
        if !normal.is_empty() {
            acc = self.render_particle_run(device, queue, encoder, acc, out_size, &normal, false);
        }
        if !add.is_empty() {
            acc = self.render_particle_run(device, queue, encoder, acc, out_size, &add, true);
        }
        acc
    }

    #[allow(clippy::too_many_arguments)]
    fn render_particle_run(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        acc: Tex,
        out_size: Size,
        run: &[ProjectedParticle],
        additive: bool,
    ) -> Tex {
        let count = run.len() as u32;
        if count == 0 {
            return acc;
        }
        let mut inst_bytes = Vec::with_capacity(run.len().saturating_mul(56));
        for p in run {
            let rgb = p.rgb();
            let kind_u = match p.kind() {
                ParticleKind::Rain => 0u32,
                ParticleKind::Snow => 1u32,
                ParticleKind::Dust => 2u32,
                ParticleKind::Sakura => 3u32,
                ParticleKind::Embers => 4u32,
                ParticleKind::WindMist => 5u32,
            };
            write_f32s(
                &mut inst_bytes,
                &[
                    p.sx(),
                    p.sy(),
                    p.vx(),
                    p.vy(),
                    p.radius_px(),
                    p.dof_blur_px(),
                    p.rot_rad(),
                    p.aspect_y(),
                    rgb[0],
                    rgb[1],
                    rgb[2],
                    p.alpha(),
                ],
            );
            write_u32s(&mut inst_bytes, &[kind_u, u32::from(p.additive())]);
        }
        let vbuf = make_mapped_buf(device, "pc_cam_part_vb", &inst_bytes, wgpu::BufferUsages::VERTEX);

        let mut u_bytes = Vec::with_capacity(16);
        write_f32s(&mut u_bytes, &[out_size.width as f32, out_size.height as f32, 0.0, 0.0]);
        let ubuf = self.acquire_uniform_buf(device, queue, "pc_cam_part_u", &u_bytes);
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pc_cam_part_bg"),
            layout: &self.pipes.particle_bgl,
            entries: &[wgpu::BindGroupEntry { binding: 5, resource: ubuf.as_entire_binding() }],
        });

        let layer = self.acquire_scratch(device, out_size.width, out_size.height, self.formats.acc);
        let pipe = if additive { &self.pipes.particle_additive } else { &self.pipes.particle_normal };
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("pc_cam_particles"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &layer.view,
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
            pass.set_bind_group(0, &bg, &[]);
            pass.set_vertex_buffer(0, vbuf.slice(..));
            pass.draw(0..6, 0..count);
        }

        let next = self.acquire_acc(device, [out_size.width, out_size.height]);
        let flags = if additive { COMP_FLAG_PARTICLE_ADDITIVE } else { 0 };
        self.dispatch_plane_composite(
            device,
            queue,
            encoder,
            &acc.view,
            &layer.view,
            &next.view,
            Rect::from_size(out_size),
            [out_size.width, out_size.height],
            BlendMode::Normal,
            flags,
            0.0,
            1.0,
            [0.0; 3],
        );
        self.release_scratch(out_size.width, out_size.height, self.formats.acc, layer);
        self.release_acc(acc);
        next
    }

    // ---- Pass 5: GPU Camera Post-FX Chain --------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn apply_post_fx(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        mut acc: Tex,
        post_fx: &CameraPostFx,
        frame: usize,
        w: u32,
        h: u32,
        res_scale: f32,
    ) -> Tex {
        acc = self.apply_post_ca(device, queue, encoder, acc, &post_fx.chromatic_aberration, w, h, res_scale);
        acc = self.apply_post_bloom(device, queue, encoder, acc, &post_fx.bloom, w, h, res_scale);
        self.apply_post_vgl(device, queue, encoder, acc, post_fx, frame, w, h, res_scale)
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_post_ca(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        acc: Tex,
        ca: &CameraChromaticAberration,
        w: u32,
        h: u32,
        res_scale: f32,
    ) -> Tex {
        let strength = finite_clamp(ca.strength_px, 2.5, 0.0, MAX_POST_FX_CA_STRENGTH_PX);
        let shift = strength * res_scale;
        if !ca.enabled || shift <= 1e-4 {
            return acc;
        }
        let mut bytes = Vec::with_capacity(32);
        write_f32s(&mut bytes, &[w as f32, h as f32, shift, 0.0]);
        write_u32s(&mut bytes, &[u32::from(ca.radial), 0, 0, 0]);
        let ubuf = self.acquire_uniform_buf(device, queue, "pc_cam_ca_u", &bytes);
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pc_cam_ca_bg"),
            layout: &self.pipes.ca_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&acc.view) },
                wgpu::BindGroupEntry { binding: 6, resource: ubuf.as_entire_binding() },
            ],
        });
        let next = self.acquire_acc(device, [w, h]);
        draw_fullscreen(encoder, &next.view, &self.pipes.post_ca, &bg, "pc_cam_ca");
        self.release_acc(acc);
        next
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_post_bloom(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        acc: Tex,
        bloom: &CameraBloom,
        w: u32,
        h: u32,
        res_scale: f32,
    ) -> Tex {
        let intensity = finite_clamp(bloom.intensity, 0.65, 0.0, MAX_POST_FX_BLOOM_INTENSITY);
        if !bloom.enabled || intensity <= 1e-4 {
            return acc;
        }
        let threshold = finite_clamp(bloom.threshold, 0.72, 0.0, 1.0);
        let soft_knee = finite_clamp(bloom.soft_knee, 0.35, 0.0, 1.0);
        let radius_px = finite_clamp(bloom.radius_px, 24.0, MIN_POST_FX_BLOOM_RADIUS_PX, MAX_POST_FX_BLOOM_RADIUS_PX);
        let tint = [
            finite_clamp(bloom.tint_rgb[0], 1.0, 0.0, 1.0),
            finite_clamp(bloom.tint_rgb[1], 0.96, 0.0, 1.0),
            finite_clamp(bloom.tint_rgb[2], 0.90, 0.0, 1.0),
        ];
        let knee = (threshold * soft_knee).max(1e-4);

        let (bw, bh) = if w >= 4 && h >= 4 { (w / 2, h / 2) } else { (w, h) };
        let bright = self.acquire_scratch(device, bw, bh, self.formats.acc);
        let ext_bytes = make_bloom_uniform(threshold, knee, intensity, tint, [w, h], [bw, bh]);
        let u_extract = self.acquire_uniform_buf(device, queue, "pc_cam_bloom_u", &ext_bytes);
        let bg_extract = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pc_cam_bloom_ext_bg"),
            layout: &self.pipes.bloom_extract_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&acc.view) },
                wgpu::BindGroupEntry { binding: 7, resource: u_extract.as_entire_binding() },
            ],
        });
        draw_fullscreen(encoder, &bright.view, &self.pipes.post_bloom_extract, &bg_extract, "pc_cam_bloom_ext");

        let blur_r = (radius_px * res_scale * (bw as f32 / w.max(1) as f32)).clamp(0.5, 64.0);
        let (blurred, gw, gh) = if blur_r > 12.0 && bw >= 128 && bh >= 128 {
            let (qw, qh) = ((bw / 2).max(1), (bh / 2).max(1));
            let q = self.acquire_scratch(device, qw, qh, self.formats.acc);
            self.dispatch_downsample_2x(device, queue, encoder, &bright.view, &q.view, [bw, bh], [qw, qh]);
            self.release_scratch(bw, bh, self.formats.acc, bright);
            let weights = build_bloom_gaussian_half_kernel(blur_r * 0.5);
            let b = self.run_separable_blur_rgba(device, queue, encoder, &q.view, qw, qh, &weights);
            self.release_scratch(qw, qh, self.formats.acc, q);
            (b, qw, qh)
        } else {
            let weights = build_bloom_gaussian_half_kernel(blur_r);
            let b = self.run_separable_blur_rgba(device, queue, encoder, &bright.view, bw, bh, &weights);
            self.release_scratch(bw, bh, self.formats.acc, bright);
            (b, bw, bh)
        };

        let comp_bytes = make_bloom_uniform(threshold, knee, intensity, tint, [w, h], [gw, gh]);
        let u_comp = self.acquire_uniform_buf(device, queue, "pc_cam_bloom_u", &comp_bytes);
        let bg_comp = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pc_cam_bloom_comp_bg"),
            layout: &self.pipes.bloom_comp_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&acc.view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&blurred.view) },
                wgpu::BindGroupEntry { binding: 7, resource: u_comp.as_entire_binding() },
            ],
        });
        let next = self.acquire_acc(device, [w, h]);
        draw_fullscreen(encoder, &next.view, &self.pipes.post_bloom_composite, &bg_comp, "pc_cam_bloom_comp");
        self.release_scratch(gw, gh, self.formats.acc, blurred);
        self.release_acc(acc);
        next
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_post_vgl(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        acc: Tex,
        post_fx: &CameraPostFx,
        frame: usize,
        w: u32,
        h: u32,
        res_scale: f32,
    ) -> Tex {
        let vig = &post_fx.vignette;
        let vig_intensity = finite_clamp(vig.intensity, 0.38, 0.0, 1.0);
        let vig_active = vig.enabled && vig_intensity > 1e-4;
        let vig_roundness = finite_clamp(vig.roundness, 0.75, 0.0, 1.0);
        let vig_feather = finite_clamp(vig.feather, 0.55, 0.05, 1.0);
        let vig_inner = (1.0 - vig_feather).clamp(0.0, 0.95);
        let vig_inv_span = 1.0 / (1.0 - vig_inner).max(1e-4);

        let grain = &post_fx.film_grain;
        let grain_amount = finite_clamp(grain.amount, 0.12, 0.0, 1.0);
        let grain_active = grain.enabled && grain_amount > 1e-4;
        let grain_size = finite_clamp(grain.size, 1.25, MIN_POST_FX_GRAIN_SIZE, MAX_POST_FX_GRAIN_SIZE);
        let inv_grain_cell = 1.0 / (grain_size * res_scale).max(1.0);
        let seed_u64 = grain
            .seed
            .wrapping_add(if grain.animated { (frame as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) } else { 0 });
        let frame_seed = (seed_u64 ^ (seed_u64 >> 32)) as u32;

        let lb = &post_fx.letterbox;
        let lb_height_pct = finite_clamp(lb.height_pct, 12.0, 0.0, MAX_POST_FX_LETTERBOX_PCT);
        let lb_opacity = finite_clamp(lb.opacity, 1.0, 0.0, 1.0);
        let lb_active = lb.enabled && lb_height_pct > 1e-4 && lb_opacity > 1e-4;
        let lb_bar_h = (h as f32 * (lb_height_pct / 100.0)).clamp(0.0, h as f32 * 0.45);

        if !vig_active && !grain_active && !lb_active {
            return acc;
        }
        let mut flags = 0u32;
        if vig_active {
            flags |= VGL_FLAG_VIG;
        }
        if grain_active {
            flags |= VGL_FLAG_GRAIN;
        }
        if grain.colored {
            flags |= VGL_FLAG_GRAIN_COLORED;
        }
        if lb_active {
            flags |= VGL_FLAG_LETTERBOX;
        }

        let mut bytes = Vec::with_capacity(96);
        write_u32s(&mut bytes, &[w, h, frame_seed, flags]);
        write_f32s(&mut bytes, &[vig_intensity, vig_roundness, vig_inner, vig_inv_span]);
        write_f32s(&mut bytes, &[clamp01(vig.color_rgb[0]), clamp01(vig.color_rgb[1]), clamp01(vig.color_rgb[2]), 0.0]);
        write_f32s(&mut bytes, &[grain_amount, inv_grain_cell, 0.0, 0.0]);
        write_f32s(&mut bytes, &[lb_bar_h, lb_opacity, 0.0, 0.0]);
        write_f32s(&mut bytes, &[clamp01(lb.color_rgb[0]), clamp01(lb.color_rgb[1]), clamp01(lb.color_rgb[2]), 0.0]);

        let ubuf = self.acquire_uniform_buf(device, queue, "pc_cam_vgl_u", &bytes);
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pc_cam_vgl_bg"),
            layout: &self.pipes.vgl_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&acc.view) },
                wgpu::BindGroupEntry { binding: 8, resource: ubuf.as_entire_binding() },
            ],
        });
        let next = self.acquire_acc(device, [w, h]);
        draw_fullscreen(encoder, &next.view, &self.pipes.post_vgl, &bg, "pc_cam_vgl");
        self.release_acc(acc);
        next
    }

    // ---- Pass 6: HUD Over + Value Check + Final Output Encode ------------------------------

    #[allow(clippy::too_many_arguments)]
    fn dispatch_output_pass(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        scene_view: &wgpu::TextureView,
        hud: Option<&(Tex, [u32; 2], SourceMapping)>,
        req: &CameraGpuRequest<'_>,
        dst_view: &wgpu::TextureView,
    ) {
        let (has_hud, hud_sz, hud_m) = match hud {
            Some((_, sz, map)) => {
                let aff = fold_source_mapping(
                    CameraPose::default().doc_from_viewport_affine(req.doc.size, Size::new(req.out_w, req.out_h)),
                    *map,
                );
                (1u32, *sz, aff.m)
            }
            None => (0u32, [1, 1], Affine::IDENTITY.m),
        };
        let mut bytes = Vec::with_capacity(64);
        write_f32s(&mut bytes, &[hud_m[0] as f32, hud_m[2] as f32, hud_m[4] as f32, 0.0]);
        write_f32s(&mut bytes, &[hud_m[1] as f32, hud_m[3] as f32, hud_m[5] as f32, 0.0]);
        write_i32s(&mut bytes, &[hud_sz[0] as i32, hud_sz[1] as i32, 0, 0]);
        write_u32s(&mut bytes, &[has_hud, u32::from(req.value_check), u32::from(req.encode_srgb), 0]);

        let ubuf = self.acquire_uniform_buf(device, queue, "pc_cam_out_u", &bytes);
        let hud_view = hud.map_or(&self.dummy_rgba.view, |(tex, _, _)| &tex.view);
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pc_cam_out_bg"),
            layout: &self.pipes.out_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(scene_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(hud_view) },
                wgpu::BindGroupEntry { binding: 9, resource: ubuf.as_entire_binding() },
            ],
        });
        draw_fullscreen(encoder, dst_view, &self.pipes.camera_output, &bg, "pc_cam_output");
    }
}

// ---- Multiplane Validation & Geometry Helpers ----------------------------------------------

fn canonical_z(z: f32) -> f32 {
    let c = clamp_depth_z(z);
    if c == 0.0 { 0.0 } else { c }
}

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

fn group_has_varied_depth(group_z_bits: u32, group_ms: bool, children: &[Layer], depth: usize, frame: usize) -> bool {
    if depth > MAX_GROUP_DEPTH {
        return false;
    }
    for child in children {
        if !child.visible || child.matte_hidden || child.ignore_camera {
            continue;
        }
        let cz = canonical_z(photocraft_compose::motion::layer_effective_z(child, frame));
        if cz.to_bits() != group_z_bits || child.maintain_size != group_ms {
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

fn can_split_passthrough(base: &Layer, has_clipped: bool, depth: usize, frame: usize) -> Option<&[Layer]> {
    if depth >= MAX_GROUP_DEPTH || has_clipped || base.blend != BlendMode::PassThrough {
        return None;
    }
    let LayerContent::Group(g) = &base.content else {
        return None;
    };
    let transparent_shell = base.mask.is_none()
        && base.vector_mask.is_none()
        && !photocraft_compose::effects::has_effects(base)
        && !base.has_active_anim_fx()
        && g.artboard.is_none()
        && base.frame.is_none()
        && base.blend_if.is_default()
        && base.excluded_channels == 0;
    if !transparent_shell {
        return None;
    }
    let gz_bits = canonical_z(photocraft_compose::motion::layer_effective_z(base, frame)).to_bits();
    group_has_varied_depth(gz_bits, base.maintain_size, &g.children, depth + 1, frame).then_some(g.children.as_slice())
}

fn validate_camera_scene(
    doc: &Document,
    track: &CameraTrack,
    out_w: u32,
    out_h: u32,
    max_dim: u32,
    supports_r32f_lut: bool,
) -> Result<(), Unsupported> {
    if doc.mode != ColorMode::Rgb {
        return Err(Unsupported(format!("camera-gpu requires RGB document (got {:?})", doc.mode)));
    }
    if doc.size.width == 0 || doc.size.height == 0 {
        return Err(Unsupported("camera-gpu: empty document".into()));
    }
    if out_w == 0 || out_h == 0 || out_w > max_dim || out_h > max_dim {
        return Err(Unsupported(format!("camera-gpu: output {out_w}x{out_h} exceeds max texture side {max_dim}")));
    }
    if track.enabled && track.multiplane.enabled {
        let frame = doc.timeline.as_ref().map_or(0, |t| t.current);
        validate_multiplane_layers(&doc.layers, doc.depth, frame, supports_r32f_lut, 0)?;
    }
    Ok(())
}

fn validate_multiplane_layers(
    layers: &[Layer],
    doc_depth: SampleType,
    frame: usize,
    supports_r32f_lut: bool,
    depth: usize,
) -> Result<(), Unsupported> {
    if depth > MAX_GROUP_DEPTH {
        return Ok(());
    }
    let mut i = 0;
    while i < layers.len() {
        let mut end = i + 1;
        while end < layers.len() && layers.get(end).is_some_and(|l| l.clipped) {
            end += 1;
        }
        if let Some(base) = layers.get(i)
            && base.visible
            && !base.matte_hidden
            && !base.ignore_camera
        {
            if let Some(children) = can_split_passthrough(base, end > i + 1, depth, frame) {
                validate_multiplane_layers(children, doc_depth, frame, supports_r32f_lut, depth + 1)?;
            } else {
                if base.blend == BlendMode::Dissolve {
                    return Err(Unsupported("camera-gpu: Dissolve blend mode inside Multiplane not supported".into()));
                }
                if let LayerContent::Adjustment(adj) = &base.content
                    && !adjustment_supported(&effective_adjustment(base, adj, frame), ColorMode::Rgb, doc_depth, supports_r32f_lut)
                {
                    return Err(Unsupported("camera-gpu: adjustment plane not supported on current GPU formats".into()));
                }
            }
        }
        i = end;
    }
    Ok(())
}

/// Partitions a mixed-blend particle slab into `(normal, additive)` batches preserving Z order.
/// Returns `None` when every particle shares the same `additive` flag (zero-allocation fast path).
fn partition_particle_slab(particles: &[ProjectedParticle]) -> Option<(Vec<ProjectedParticle>, Vec<ProjectedParticle>)> {
    let first = particles.first()?.additive();
    if particles.iter().all(|p| p.additive() == first) {
        return None;
    }
    let mut normal = Vec::with_capacity(particles.len());
    let mut add = Vec::new();
    for &p in particles {
        if p.additive() {
            add.push(p);
        } else {
            normal.push(p);
        }
    }
    Some((normal, add))
}

fn evaluate_plane_samples(
    doc: &Document,
    track: &CameraTrack,
    plane: &GpuDepthPlane,
    shutter: &[(CameraPose, CameraDepthPose)],
    out_size: Size,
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
        let pan_ratio = proj.parallax_factor / proj.scale.max(1e-4);
        let effective_pose = CameraPose {
            x: base_pose.x * pan_ratio,
            y: base_pose.y * pan_ratio,
            zoom: eff_zoom,
            rotation: base_pose.rotation,
        };
        let blur_halo = (f64::from(proj.blur_radius_px.max(0.0)) / f64::from(eff_zoom)).ceil().clamp(0.0, 256.0) as i32;
        let roi = effective_pose
            .viewport_doc_bounds(doc.size, out_size, 2i32.saturating_add(blur_halo))
            .intersect(&doc_bounds);
        if !roi.is_empty() {
            active.push(PlaneSample { effective_pose, proj, roi });
        }
    }
    active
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

fn compute_plane_screen_rect(
    plane: &GpuDepthPlane,
    doc_size: Size,
    out_size: Size,
    samples: &[PlaneSample],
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
    let (mut min_x, mut min_y, mut max_x, mut max_y) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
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
    let dof_pad = if scaled_blur_px > DOF_ACTIVE_EPSILON {
        ((scaled_blur_px * 0.5).max(0.35) * 3.0).ceil().clamp(1.0, 100.0) as i32 + 4
    } else {
        0
    };
    let pad = i64::from(2 + dof_pad);
    let x0 = (min_x.floor() as i64).saturating_sub(pad).clamp(0, i64::from(out_size.width)) as i32;
    let y0 = (min_y.floor() as i64).saturating_sub(pad).clamp(0, i64::from(out_size.height)) as i32;
    let x1 = (max_x.ceil() as i64).saturating_add(pad).clamp(0, i64::from(out_size.width)) as i32;
    let y1 = (max_y.ceil() as i64).saturating_add(pad).clamp(0, i64::from(out_size.height)) as i32;
    Rect::new(x0, y0, x1, y1).intersect(&out_bounds)
}

fn quantized_reduced_dims(doc_size: Size, out_size: Size, max_dim: u32) -> (u32, u32) {
    let doc_w = doc_size.width.max(1).min(max_dim);
    let doc_h = doc_size.height.max(1).min(max_dim);
    let raw_w = out_size.width.saturating_mul(2).clamp(1, doc_w);
    let raw_h = out_size.height.saturating_mul(2).clamp(1, doc_h);
    let mut rw = raw_w.div_ceil(256).saturating_mul(256).clamp(1, doc_w);
    let mut rh = raw_h.div_ceil(256).saturating_mul(256).clamp(1, doc_h);
    let prod = u64::from(rw).saturating_mul(u64::from(rh));
    if prod > GPU_PLANE_MAX_PIXELS {
        let scale = (GPU_PLANE_MAX_PIXELS as f64 / prod as f64).sqrt();
        rw = ((f64::from(rw) * scale).floor() as u32).clamp(1, max_dim);
        rh = ((f64::from(rh) * scale).floor() as u32).clamp(1, max_dim);
        while u64::from(rw).saturating_mul(u64::from(rh)) > GPU_PLANE_MAX_PIXELS {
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

fn fold_source_mapping(aff: Affine, map: SourceMapping) -> Affine {
    let m_map = Affine {
        m: [
            map.scale_x,
            0.0,
            0.0,
            map.scale_y,
            -map.origin_x * map.scale_x - 0.5,
            -map.origin_y * map.scale_y - 0.5,
        ],
    };
    aff.then(&m_map)
}

fn affine_is_identity(aff: &Affine) -> bool {
    aff.m.iter().zip(Affine::IDENTITY.m).all(|(&a, b)| a.is_finite() && (a - b).abs() < 1e-5)
}

fn hide_ignored_layers(layers: &mut [Layer]) {
    for l in layers {
        if l.ignore_camera {
            l.visible = false;
            continue;
        }
        if let LayerContent::Group(g) = &mut l.content {
            hide_ignored_layers(&mut g.children);
        }
    }
}

fn keep_only_ignored_layers(layers: &mut [Layer], ancestor_ignored: bool) -> bool {
    let mut any_visible = false;
    for l in layers {
        if !l.visible {
            continue;
        }
        if ancestor_ignored || l.ignore_camera {
            any_visible = true;
            continue;
        }
        if let LayerContent::Group(g) = &mut l.content {
            let child_visible = keep_only_ignored_layers(&mut g.children, false);
            l.visible = child_visible;
            any_visible |= child_visible;
        } else {
            l.visible = false;
        }
    }
    any_visible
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
        LayerContent::Adjustment(adj) => LayerContent::Adjustment(effective_adjustment(layer, adj, frame).into_owned()),
        other => other.clone(),
    };
    let mut visible = layer.visible;
    let mut opacity = layer.opacity;
    let mut blend = layer.blend;
    let mut anim_fx = layer.anim_fx.clone();
    if let Some(v) = &layer.video {
        match v.resolved_source_frame(frame) {
            Some(at) => {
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
            None => {
                if let LayerContent::Raster(s) = &mut content {
                    let fmt = s.format();
                    *s = v.cel(photocraft_doc::CelId::EMPTY).map_or_else(|| photocraft_doc::Surface::new(fmt), |c| c.surface.clone());
                }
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

fn clone_shell_document_for_frame(doc: &Document, frame: usize) -> Document {
    let mut out = Document::new(doc.name.as_str(), doc.size, doc.mode, doc.depth);
    out.id = doc.id;
    out.resolution_dpi = doc.resolution_dpi;
    out.icc_profile = doc.icc_profile.clone();
    out.global_light = doc.global_light;
    out.patterns = doc.patterns.clone();
    out.color_table = doc.color_table.clone();
    out.duotone = doc.duotone.clone();
    out.timeline = doc.timeline.clone();
    out.cameras = doc.cameras.clone();
    out.layers = doc.layers.iter().map(|l| clone_layer_for_frame(l, frame, 0)).collect();
    out
}

fn clone_without_ignored_layers(doc: &Document, frame: usize) -> Document {
    let mut out = clone_shell_document_for_frame(doc, frame);
    hide_ignored_layers(&mut out.layers);
    out
}

fn clone_only_ignored_layers(doc: &Document, frame: usize) -> Document {
    let mut out = clone_shell_document_for_frame(doc, frame);
    keep_only_ignored_layers(&mut out.layers, false);
    out
}

// ---- Math & Kernel Helpers -----------------------------------------------------------------

#[inline]
fn clamp01(v: f32) -> f32 {
    if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }
}

#[inline]
fn finite_clamp(v: f32, fallback: f32, lo: f32, hi: f32) -> f32 {
    if v.is_finite() { v.clamp(lo, hi) } else { fallback }
}

fn build_dof_gaussian_half_kernel(radius: f32) -> Vec<f32> {
    let sigma = (radius * 0.5).max(0.35);
    let k_rad = (sigma * 3.0).ceil().clamp(1.0, 64.0) as usize;
    build_gaussian_weights(k_rad, sigma)
}

fn build_bloom_gaussian_half_kernel(radius: f32) -> Vec<f32> {
    let k_rad = (radius.ceil() as usize).clamp(1, 64);
    let sigma = (radius / 2.5).max(0.35);
    build_gaussian_weights(k_rad, sigma)
}

fn build_gaussian_weights(k_rad: usize, sigma: f32) -> Vec<f32> {
    let inv_2s2 = 1.0 / (2.0 * sigma * sigma);
    let mut weights = Vec::with_capacity(k_rad + 1);
    weights.push(1.0f32);
    let mut sum = 1.0f32;
    for d in 1..=k_rad {
        let df = d as f32;
        let w = (-df * df * inv_2s2).exp();
        weights.push(w);
        sum += 2.0 * w;
    }
    let inv_sum = 1.0 / sum.max(1e-6);
    for w in &mut weights {
        *w *= inv_sum;
    }
    weights
}

// ---- Low-Level wgpu Buffer & Pipeline Helpers ----------------------------------------------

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

fn make_blur_uniform(src_sz: [u32; 2], dst_sz: [u32; 2], rad: i32, weights: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(304);
    write_i32s(&mut bytes, &[src_sz[0] as i32, src_sz[1] as i32, dst_sz[0] as i32, dst_sz[1] as i32]);
    write_i32s(&mut bytes, &[rad, 0, 0, 0]);
    let mut w_arr = [0.0f32; 68];
    for (dst, &src) in w_arr.iter_mut().zip(weights.iter()) {
        *dst = src;
    }
    write_f32s(&mut bytes, &w_arr);
    bytes
}

fn make_bloom_uniform(
    threshold: f32,
    knee: f32,
    intensity: f32,
    tint: [f32; 3],
    src_sz: [u32; 2],
    dst_sz: [u32; 2],
) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(48);
    write_f32s(&mut bytes, &[threshold, knee, intensity, 0.0]);
    write_f32s(&mut bytes, &[tint[0], tint[1], tint[2], 0.0]);
    write_u32s(&mut bytes, &[src_sz[0], src_sz[1], dst_sz[0], dst_sz[1]]);
    bytes
}

fn clear_target(encoder: &mut wgpu::CommandEncoder, view: &wgpu::TextureView, color: wgpu::Color) {
    let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("pc_cam_clear"),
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

fn make_particle_pipeline(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    bgl: &wgpu::BindGroupLayout,
    format: wgpu::TextureFormat,
    blend: wgpu::BlendState,
    label: &str,
) -> wgpu::RenderPipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(bgl)],
        immediate_size: 0,
    });
    const ATTRS: [wgpu::VertexAttribute; 4] = [
        wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 0, shader_location: 0 },
        wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 16, shader_location: 1 },
        wgpu::VertexAttribute { format: wgpu::VertexFormat::Float32x4, offset: 32, shader_location: 2 },
        wgpu::VertexAttribute { format: wgpu::VertexFormat::Uint32x2, offset: 48, shader_location: 3 },
    ];
    let inst_layout = wgpu::VertexBufferLayout {
        array_stride: 56,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &ATTRS,
    };
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_particle"),
            buffers: &[Some(inst_layout)],
            compilation_options: Default::default(),
        },
        primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, ..Default::default() },
        depth_stencil: None,
        multisample: wgpu::MultisampleState { count: 1, mask: !0, alpha_to_coverage_enabled: false },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some("fs_particle"),
            targets: &[Some(wgpu::ColorTargetState { format, blend: Some(blend), write_mask: wgpu::ColorWrites::ALL })],
            compilation_options: Default::default(),
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn build_pipelines(device: &wgpu::Device, module: &wgpu::ShaderModule, acc_format: wgpu::TextureFormat) -> Pipelines {
    let frag = wgpu::ShaderStages::FRAGMENT;
    let vert = wgpu::ShaderStages::VERTEX;

    let straight_to_premul_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("pc_cam_s2p_bgl"),
        entries: &[tex_bgl_entry(0)],
    });
    let resample_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("pc_cam_resample_bgl"),
        entries: &[tex_bgl_entry(0), uniform_bgl_entry(2, 544, frag)],
    });
    let blur_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("pc_cam_blur_bgl"),
        entries: &[tex_bgl_entry(0), uniform_bgl_entry(3, 304, frag)],
    });
    let comp_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("pc_cam_comp_bgl"),
        entries: &[tex_bgl_entry(0), tex_bgl_entry(1), uniform_bgl_entry(4, 64, frag)],
    });
    let particle_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("pc_cam_part_bgl"),
        entries: &[uniform_bgl_entry(5, 16, vert)],
    });
    let ca_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("pc_cam_ca_bgl"),
        entries: &[tex_bgl_entry(0), uniform_bgl_entry(6, 32, frag)],
    });
    let bloom_extract_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("pc_cam_bloom_ext_bgl"),
        entries: &[tex_bgl_entry(0), uniform_bgl_entry(7, 48, frag)],
    });
    let bloom_comp_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("pc_cam_bloom_comp_bgl"),
        entries: &[tex_bgl_entry(0), tex_bgl_entry(1), uniform_bgl_entry(7, 48, frag)],
    });
    let vgl_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("pc_cam_vgl_bgl"),
        entries: &[tex_bgl_entry(0), uniform_bgl_entry(8, 96, frag)],
    });
    let out_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("pc_cam_out_bgl"),
        entries: &[tex_bgl_entry(0), tex_bgl_entry(1), uniform_bgl_entry(9, 64, frag)],
    });

    let premul_over_blend = wgpu::BlendState {
        color: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
            operation: wgpu::BlendOperation::Add,
        },
        alpha: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
            operation: wgpu::BlendOperation::Add,
        },
    };
    let additive_blend = wgpu::BlendState {
        color: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        },
        alpha: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
            operation: wgpu::BlendOperation::Add,
        },
    };

    Pipelines {
        straight_to_premul: make_fullscreen_pipeline(device, module, &straight_to_premul_bgl, "fs_straight_to_premul", acc_format, "pc_cam_s2p"),
        plane_resample: make_fullscreen_pipeline(device, module, &resample_bgl, "fs_plane_resample", acc_format, "pc_cam_resample"),
        downsample_2x: make_fullscreen_pipeline(device, module, &blur_bgl, "fs_downsample_2x", acc_format, "pc_cam_ds2"),
        blur_h: make_fullscreen_pipeline(device, module, &blur_bgl, "fs_blur_rgba_h", acc_format, "pc_cam_blur_h"),
        blur_v: make_fullscreen_pipeline(device, module, &blur_bgl, "fs_blur_rgba_v", acc_format, "pc_cam_blur_v"),
        plane_composite: make_fullscreen_pipeline(device, module, &comp_bgl, "fs_plane_composite", acc_format, "pc_cam_comp"),
        particle_normal: make_particle_pipeline(device, module, &particle_bgl, acc_format, premul_over_blend, "pc_cam_part_norm"),
        particle_additive: make_particle_pipeline(device, module, &particle_bgl, acc_format, additive_blend, "pc_cam_part_add"),
        post_ca: make_fullscreen_pipeline(device, module, &ca_bgl, "fs_post_ca", acc_format, "pc_cam_ca"),
        post_bloom_extract: make_fullscreen_pipeline(device, module, &bloom_extract_bgl, "fs_post_bloom_extract", acc_format, "pc_cam_bloom_ext"),
        post_bloom_composite: make_fullscreen_pipeline(device, module, &bloom_comp_bgl, "fs_post_bloom_composite", acc_format, "pc_cam_bloom_comp"),
        post_vgl: make_fullscreen_pipeline(device, module, &vgl_bgl, "fs_post_vig_grain_lb", acc_format, "pc_cam_vgl"),
        camera_output: make_fullscreen_pipeline(device, module, &out_bgl, "fs_camera_output", wgpu::TextureFormat::Rgba8Unorm, "pc_cam_output"),
        straight_to_premul_bgl,
        resample_bgl,
        blur_bgl,
        comp_bgl,
        particle_bgl,
        ca_bgl,
        bloom_extract_bgl,
        bloom_comp_bgl,
        vgl_bgl,
        out_bgl,
    }
}

#[cfg(test)]
mod tests {
    use photocraft_color::{BlendMode, ColorMode, PixelFormat, SampleType};
    use photocraft_doc::{
        Adjustment, CameraBloom, CameraMultiplane, CameraParticles, CameraPostFx, CameraTrack, Document, Layer, LayerContent, ParticleKind,
    };
    use photocraft_geom::Size;

    use super::*;

    fn multiplane_rgb_scene() -> (Document, CameraTrack) {
        let mut doc = Document::new("cam-gpu-test", Size::new(256, 256), ColorMode::Rgb, SampleType::U8);
        let mut bg = Layer::raster("BG", PixelFormat::RGBA8);
        bg.z_depth = 300.0;
        let mut fg = Layer::raster("FG", PixelFormat::RGBA8);
        fg.z_depth = -100.0;
        fg.blend = BlendMode::Screen;
        doc.layers.push(bg);
        doc.layers.push(fg);

        let track = CameraTrack {
            enabled: true,
            multiplane: CameraMultiplane { enabled: true, ..CameraMultiplane::default() },
            particles: CameraParticles { enabled: true, kind: ParticleKind::Snow, count: 64, ..CameraParticles::default() },
            post_fx: CameraPostFx {
                enabled: true,
                bloom: CameraBloom { enabled: true, ..CameraBloom::default() },
                ..CameraPostFx::default()
            },
            ..CameraTrack::default()
        };
        (doc, track)
    }

    #[test]
    fn camera_gpu_supports_filters_eligible_and_unsupported_scenes() {
        let (doc, mp_track) = multiplane_rgb_scene();
        let mut track_2d = mp_track.clone();
        track_2d.multiplane.enabled = false;

        // 1. Eligible 2D and 2.5D Multiplane + Particles + Post-FX scenes pass.
        assert!(CameraGpuRenderer::supports(&doc, &track_2d, 1280, 720, 4096).is_ok());
        assert!(CameraGpuRenderer::supports(&doc, &mp_track, 1280, 720, 4096).is_ok());

        // 2. Rejects CMYK document.
        let mut cmyk = doc.clone();
        cmyk.mode = ColorMode::Cmyk;
        assert!(matches!(CameraGpuRenderer::supports(&cmyk, &mp_track, 512, 512, 4096), Err(Unsupported(_))));

        // 3. Rejects Dissolve plane inside Multiplane.
        let mut with_dissolve = doc.clone();
        with_dissolve.layers[0].blend = BlendMode::Dissolve;
        assert!(matches!(CameraGpuRenderer::supports(&with_dissolve, &mp_track, 512, 512, 4096), Err(Unsupported(_))));

        // 4. Rejects oversized output dimensions.
        assert!(matches!(CameraGpuRenderer::supports(&doc, &mp_track, 4097, 512, 4096), Err(Unsupported(_))));
        assert!(matches!(CameraGpuRenderer::supports(&doc, &mp_track, 0, 512, 4096), Err(Unsupported(_))));

        // 5. Accepts RGB Adjustment plane inside Multiplane, rejects CMYK-space adjustment plane.
        let mut with_adj = doc.clone();
        with_adj.layers.push(Layer::new("Invert", LayerContent::Adjustment(Adjustment::Invert)));
        assert!(CameraGpuRenderer::supports(&with_adj, &mp_track, 512, 512, 4096).is_ok());

        let mut with_cmyk_adj = doc.clone();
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
        assert!(matches!(CameraGpuRenderer::supports(&with_cmyk_adj, &mp_track, 512, 512, 4096), Err(Unsupported(_))));

        // 6. Format capability fallback degrades cleanly from Rgba16Float -> Rgba8Unorm.
        let legacy = CameraGpuFormats::choose(|f| f == wgpu::TextureFormat::Rgba8Unorm, true, false, false)
            .expect("Rgba8Unorm fallback must succeed");
        assert_eq!(legacy.acc, wgpu::TextureFormat::Rgba8Unorm);
        assert!(!legacy.supports_rgba16f_sample);
        assert!(!legacy.supports_r32f_lut);
        assert!(CameraGpuFormats::choose(|_| true, false, true, true).is_none());
    }

    #[test]
    fn camera_gpu_accepts_rgb_adjustment_plane_and_validates_premul_shader() {
        use photocraft_doc::adjust::{CurvePoint, ToneSpace};

        let (doc, mp_track) = multiplane_rgb_scene();
        let modern = CameraGpuFormats {
            acc: wgpu::TextureFormat::Rgba16Float,
            supports_rgba16f_sample: true,
            supports_r32f_lut: true,
        };
        let legacy_no_lut = CameraGpuFormats { supports_r32f_lut: false, ..modern };

        let mut with_invert = doc.clone();
        with_invert.layers.push(Layer::new("Invert", LayerContent::Adjustment(Adjustment::Invert)));
        assert!(CameraGpuRenderer::supports_with_formats(&with_invert, &mp_track, 512, 512, 4096, modern).is_ok());
        assert!(CameraGpuRenderer::supports_with_formats(&with_invert, &mp_track, 512, 512, 4096, legacy_no_lut).is_ok());

        let mut with_curves = doc.clone();
        with_curves.layers.push(Layer::new(
            "Curves",
            LayerContent::Adjustment(Adjustment::Curves {
                master: vec![CurvePoint { input: 0.0, output: 0.0 }, CurvePoint { input: 1.0, output: 1.0 }],
                per_channel: [Vec::new(), Vec::new(), Vec::new()],
                space: ToneSpace::Rgb,
                black: Vec::new(),
                pencil: false,
            }),
        ));
        assert!(CameraGpuRenderer::supports_with_formats(&with_curves, &mp_track, 512, 512, 4096, modern).is_ok());
        assert!(matches!(
            CameraGpuRenderer::supports_with_formats(&with_curves, &mp_track, 512, 512, 4096, legacy_no_lut),
            Err(Unsupported(_))
        ));

        let mut cmyk = with_invert.clone();
        cmyk.mode = ColorMode::Cmyk;
        assert!(matches!(CameraGpuRenderer::supports_with_formats(&cmyk, &mp_track, 512, 512, 4096, modern), Err(Unsupported(_))));

        let mut dissolve = with_invert.clone();
        dissolve.layers[0].blend = BlendMode::Dissolve;
        assert!(matches!(CameraGpuRenderer::supports_with_formats(&dissolve, &mp_track, 512, 512, 4096, modern), Err(Unsupported(_))));

        let module = wgpu::naga::front::wgsl::parse_str(CAMERA_GPU_SHADER)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(CAMERA_GPU_SHADER)));
        assert!(
            module.entry_points.iter().any(|entry| entry.name == "fs_straight_to_premul"),
            "missing entry point fs_straight_to_premul"
        );
    }

    #[test]
    fn camera_gpu_wgsl_validates_cleanly() {
        let module = wgpu::naga::front::wgsl::parse_str(CAMERA_GPU_SHADER)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(CAMERA_GPU_SHADER)));
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}"));

        for ep in [
            "vs_fullscreen",
            "fs_straight_to_premul",
            "fs_plane_resample",
            "fs_downsample_2x",
            "fs_blur_rgba_h",
            "fs_blur_rgba_v",
            "fs_plane_composite",
            "vs_particle",
            "fs_particle",
            "fs_post_ca",
            "fs_post_bloom_extract",
            "fs_post_bloom_composite",
            "fs_post_vig_grain_lb",
            "fs_camera_output",
        ] {
            assert!(module.entry_points.iter().any(|entry| entry.name == ep), "missing entry point {ep}");
        }
    }

    #[test]
    fn camera_gpu_wgsl_validates_oriented_flat_particles_and_slab_batching() {
        let module = wgpu::naga::front::wgsl::parse_str(CAMERA_GPU_SHADER)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(CAMERA_GPU_SHADER)));
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}"));

        let vs = module.entry_points.iter().find(|e| e.name == "vs_particle").expect("vs_particle");
        let fs = module.entry_points.iter().find(|e| e.name == "fs_particle").expect("fs_particle");
        let ret_ty = vs.function.result.as_ref().expect("vs_particle result").ty;
        if let wgpu::naga::TypeInner::Struct { members, .. } = &module.types[ret_ty].inner {
            for m in members {
                if let Some(wgpu::naga::Binding::Location { location, interpolation, .. }) = m.binding
                    && location <= 3
                {
                    assert_eq!(interpolation, Some(wgpu::naga::Interpolation::Flat), "ParticleVOut @location({location}) must be @interpolate(flat)");
                }
            }
        } else {
            panic!("expected ParticleVOut struct");
        }
        assert_eq!(fs.stage, wgpu::naga::ShaderStage::Fragment);

        // Uniform slab returns None (single pass fast path).
        let base_pt = photocraft_doc::CameraParticles {
            enabled: true,
            kind: ParticleKind::Snow,
            count: 3,
            opacity: 1.0,
            z_min: 100.0,
            z_max: 500.0,
            additive: false,
            seed: 1,
            ..photocraft_doc::CameraParticles::default()
        };
        let uniform_cam = CameraTrack { particles: base_pt, ..CameraTrack::default() };
        let shutter = [(CameraPose::default(), CameraDepthPose::default())];
        let uniform = evaluate_particles_for_camera(Size::new(256, 256), Size::new(256, 256), &uniform_cam, &shutter, 0, 24.0, false);
        assert!(partition_particle_slab(&uniform).is_none());

        // Interleaved normal + additive slab partitions into at most 2 runs while preserving Z order.
        let mixed_cam = CameraTrack {
            particles: base_pt,
            extra_particle_layers: vec![photocraft_doc::CameraParticles {
                additive: true,
                seed: 2,
                ..base_pt
            }],
            ..CameraTrack::default()
        };
        let mixed = evaluate_particles_for_camera(Size::new(256, 256), Size::new(256, 256), &mixed_cam, &shutter, 0, 24.0, false);
        let (normal, add) = partition_particle_slab(&mixed).expect("mixed slab must partition");
        assert!(!normal.is_empty() && !add.is_empty());
        assert_eq!(normal.len() + add.len(), mixed.len());
        assert!(normal.iter().all(|p| !p.additive()));
        assert!(add.iter().all(ProjectedParticle::additive));
        for w in normal.windows(2) {
            assert!(w[0].z >= w[1].z, "normal batch must preserve descending Z order");
        }
        for w in add.windows(2) {
            assert!(w[0].z >= w[1].z, "additive batch must preserve descending Z order");
        }
    }

    #[test]
    fn camera_gpu_plane_cache_evicts_dynamic_before_static() {
        // Static entries are much older (tick 1, 2) than dynamic entries (tick 5, 7).
        let entries = [
            ("static-oldest", true, 1u64),
            ("static-newer", true, 2u64),
            ("dyn-oldest", false, 5u64),
            ("dyn-newer", false, 7u64),
            ("dyn-current-tick", false, 10u64),
        ];
        // Must pick oldest dynamic entry strictly before now_tick, protecting older static planes.
        assert_eq!(select_plane_eviction_victim(entries.into_iter(), 10), Some("dyn-oldest"));

        // Once no dynamic entry with last_used < now_tick remains, evict oldest static entry.
        let static_only = [
            ("static-oldest", true, 1u64),
            ("static-newer", true, 2u64),
            ("dyn-current-tick", false, 10u64),
        ];
        assert_eq!(select_plane_eviction_victim(static_only.into_iter(), 10), Some("static-oldest"));

        // Entries stamped at now_tick must never be evicted mid-frame.
        let current_only = [("dyn-now", false, 10u64), ("static-now", true, 10u64)];
        assert_eq!(select_plane_eviction_victim(current_only.into_iter(), 10), None);
    }
}
