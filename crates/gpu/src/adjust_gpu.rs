//! Shared native GPU Adjustment pass used by both [`crate::anim_gpu::AnimGpuRenderer`] and
//! [`crate::camera_gpu::CameraGpuRenderer`].
//!
//! Reuses [`crate::plan::adjustment_program`], [`crate::plan::adjustment_on_gpu`], and
//! [`crate::convert::lut_texture`] with a bounded LRU LUT texture cache (`MAX_LUT_CACHE = 256`)
//! and safe legacy-GPU capability probing (`R32Float` + `max_dim >= 4096`).

use std::collections::HashMap;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::num::NonZeroU64;

use photocraft_color::{BlendMode, ColorMode, SampleType};
use photocraft_doc::Adjustment;
use photocraft_doc::adjust::lut3d_len;
use photocraft_geom::{Affine, Rect};

use crate::plan::{adjustment_on_gpu, adjustment_program, mode_index};
use crate::textures::Tex;

/// WGSL source for the shared native GPU adjustment pass.
pub const ADJUST_GPU_SHADER: &str = include_str!("adjust_gpu.wgsl");

const MAX_LUT_CACHE: usize = 256;
const ADJUST_UNIFORM_BYTES: u64 = 160;

const AF_HDR: u32 = 1;
const AF_HAS_MASK: u32 = 2;
const AF_MASK_TEX: u32 = 4;
const AF_MASK_LINKED: u32 = 8;
const AF_HAS_AFFINE: u32 = 16;

/// Probes whether `adapter` supports 4096-wide `R32Float` LUT textures for LUT-backed adjustments.
pub(crate) fn probe_r32f_lut(adapter: &wgpu::Adapter, max_dim: u32) -> bool {
    max_dim >= 4096
        && adapter
            .get_texture_format_features(wgpu::TextureFormat::R32Float)
            .allowed_usages
            .contains(wgpu::TextureUsages::TEXTURE_BINDING)
}

/// Returns whether `adj` at `depth` requires uploading a 4096-wide `R32Float` LUT texture.
fn adjustment_needs_lut(adj: &Adjustment, _depth: SampleType) -> bool {
    match adj {
        Adjustment::Invert
        | Adjustment::Threshold { .. }
        | Adjustment::Posterize { .. }
        | Adjustment::BrightnessContrast { legacy: true, .. }
        | Adjustment::Exposure { .. }
        | Adjustment::Vibrance { .. }
        | Adjustment::ChannelMixer { .. }
        | Adjustment::PhotoFilter { .. }
        | Adjustment::BlackWhite { .. }
        | Adjustment::Unsupported { .. } => false,
        Adjustment::HueSaturation { colorize, ranges, .. } => !*colorize && ranges.iter().any(|r| !r.is_neutral()),
        Adjustment::ColorLookup { lut: Some(table), size, .. } => lut3d_len(*size).is_some_and(|len| table.len() >= len),
        Adjustment::ColorLookup { lut: None, .. } => false,
        Adjustment::BrightnessContrast { legacy: false, .. }
        | Adjustment::Levels { .. }
        | Adjustment::Curves { .. }
        | Adjustment::GradientMap { .. }
        | Adjustment::ColorBalance { .. }
        | Adjustment::SelectiveColor { .. } => true,
    }
}

/// Returns whether `adj` can run natively on GPU in `(mode, depth)` given `supports_r32f_lut`.
/// Analytic adjustments (Invert, Threshold, Posterize, Legacy B/C, Exposure, master Hue/Sat,
/// Vibrance, ChannelMixer, PhotoFilter, BlackWhite) stay GPU-eligible even on legacy adapters
/// lacking `R32Float` LUT support.
pub(crate) fn adjustment_supported(adj: &Adjustment, mode: ColorMode, depth: SampleType, supports_r32f_lut: bool) -> bool {
    if !adjustment_on_gpu(adj, mode) {
        return false;
    }
    if !supports_r32f_lut && adjustment_needs_lut(adj, depth) {
        return false;
    }
    true
}

/// Optional pixel mask binding for [`AdjustGpuPass::dispatch`].
pub(crate) struct AdjustMask<'a> {
    pub view: Option<&'a wgpu::TextureView>,
    pub origin: [i32; 2],
    pub size: [u32; 2],
    pub density: f32,
    pub default_val: f32,
    pub linked: bool,
}

/// Parameters for one fullscreen native GPU adjustment pass.
pub(crate) struct AdjustDispatch<'a> {
    pub adj: &'a Adjustment,
    pub mode: ColorMode,
    pub depth: SampleType,
    pub backdrop_view: &'a wgpu::TextureView,
    pub dst_view: &'a wgpu::TextureView,
    pub dst_rect: Rect,
    pub mask: Option<AdjustMask<'a>>,
    pub world_affine: Affine,
    pub blend: BlendMode,
    pub opacity: f32,
    pub fill_opacity: f32,
    pub hdr: bool,
}

struct CachedLut {
    tex: wgpu::Texture,
    view: wgpu::TextureView,
    rows: u32,
    last_used: u64,
}

/// Reusable GPU pass for evaluating all 15 Photoshop GPU-eligible Adjustment layers.
pub(crate) struct AdjustGpuPass {
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    dummy_mask: Tex,
    dummy_lut: Tex,
    supports_r32f_lut: bool,
    lut_cache: HashMap<u64, CachedLut>,
    tick: u64,
}

impl AdjustGpuPass {
    /// Builds the shared adjustment pipeline targeting `acc_format`.
    pub(crate) fn new(device: &wgpu::Device, acc_format: wgpu::TextureFormat, supports_r32f_lut: bool) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pc_adjust_gpu"),
            source: wgpu::ShaderSource::Wgsl(ADJUST_GPU_SHADER.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pc_adjust_gpu_bgl"),
            entries: &[
                tex_bgl_entry(0),
                tex_bgl_entry(1),
                tex_bgl_entry(2),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(ADJUST_UNIFORM_BYTES),
                    },
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pc_adjust_gpu_layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pc_adjust_gpu_pipe"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_fullscreen"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, ..Default::default() },
            depth_stencil: None,
            multisample: wgpu::MultisampleState { count: 1, mask: !0, alpha_to_coverage_enabled: false },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_adjust_apply"),
                targets: &[Some(wgpu::ColorTargetState { format: acc_format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
                compilation_options: Default::default(),
            }),
            multiview_mask: None,
            cache: None,
        });
        let dummy_mask = Tex::new(
            device,
            "pc_adjust_dummy_mask",
            1,
            1,
            wgpu::TextureFormat::R8Unorm,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        );
        // Never allocate an R32Float texture on adapters that lack R32Float TEXTURE_BINDING.
        let dummy_lut_fmt = if supports_r32f_lut { wgpu::TextureFormat::R32Float } else { wgpu::TextureFormat::R8Unorm };
        let dummy_lut = Tex::new(
            device,
            "pc_adjust_dummy_lut",
            1,
            1,
            dummy_lut_fmt,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        );
        Self {
            bgl,
            pipeline,
            dummy_mask,
            dummy_lut,
            supports_r32f_lut,
            lut_cache: HashMap::new(),
            tick: 0,
        }
    }

    /// Releases all cached LUT textures.
    pub(crate) fn clear_caches(&mut self) {
        self.lut_cache.clear();
    }

    /// Records one fullscreen adjustment render pass onto `encoder`.
    pub(crate) fn dispatch(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        args: AdjustDispatch<'_>,
    ) {
        let transfer = photocraft_compose::adjust::Transfer::for_document(args.mode, args.depth);
        let (kind, params, lut_rows) = adjustment_program(args.adj, transfer, args.depth, args.mode);
        let quant_steps = photocraft_compose::adjustment_quantum(args.depth).unwrap_or(0.0);

        let lut_view_owned = lut_rows
            .as_deref()
            .filter(|rows| !rows.is_empty() && self.supports_r32f_lut)
            .map(|rows| {
                let fast_key = fast_lut_cache_key(args.adj, args.mode, args.depth, rows.len());
                self.get_or_upload_lut(device, queue, fast_key, rows)
            });
        let lut_view = lut_view_owned.as_ref().unwrap_or(&self.dummy_lut.view);

        let mut flags = 0u32;
        if args.hdr {
            flags |= AF_HDR;
        }
        let (inv0, inv1) = if !affine_is_identity(&args.world_affine)
            && let Some(inv) = args.world_affine.inverse()
        {
            flags |= AF_HAS_AFFINE;
            let [a, b, c, d, e, f] = inv.m;
            ([a as f32, c as f32, e as f32, 0.0], [b as f32, d as f32, f as f32, 0.0])
        } else {
            ([1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0])
        };

        let (m_org, m_sz, m_view, m_density, m_default) = if let Some(m) = args.mask {
            flags |= AF_HAS_MASK;
            if m.linked {
                flags |= AF_MASK_LINKED;
            }
            if let Some(mv) = m.view {
                flags |= AF_MASK_TEX;
                (m.origin, m.size, mv, m.density, m.default_val)
            } else {
                ([0, 0], [0, 0], &self.dummy_mask.view, m.density, m.default_val)
            }
        } else {
            ([0, 0], [0, 0], &self.dummy_mask.view, 1.0, 1.0)
        };

        let mut u_bytes = Vec::with_capacity(ADJUST_UNIFORM_BYTES as usize);
        write_f32s(
            &mut u_bytes,
            &[
                args.dst_rect.x0 as f32,
                args.dst_rect.y0 as f32,
                args.dst_rect.width() as f32,
                args.dst_rect.height() as f32,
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
                params[0][0],
                params[0][1],
                params[0][2],
                params[0][3],
                params[1][0],
                params[1][1],
                params[1][2],
                params[1][3],
                params[2][0],
                params[2][1],
                params[2][2],
                params[2][3],
                params[3][0],
                params[3][1],
                params[3][2],
                params[3][3],
                args.opacity.clamp(0.0, 1.0),
                args.fill_opacity.clamp(0.0, 1.0),
                m_density.clamp(0.0, 1.0),
                m_default.clamp(0.0, 1.0),
            ],
        );
        u_bytes.extend_from_slice(&kind.to_le_bytes());
        let mode_u = mode_index(args.blend).max(0) as u32;
        u_bytes.extend_from_slice(&mode_u.to_le_bytes());
        u_bytes.extend_from_slice(&flags.to_le_bytes());
        u_bytes.extend_from_slice(&quant_steps.to_le_bytes());

        let ubuf = make_uniform_buf(device, "pc_adjust_gpu_u", &u_bytes);
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pc_adjust_gpu_bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(args.backdrop_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(m_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(lut_view) },
                wgpu::BindGroupEntry { binding: 3, resource: ubuf.as_entire_binding() },
            ],
        });

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("pc_adjust_gpu"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: args.dst_view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.draw(0..3, 0..1);
    }

    fn get_or_upload_lut(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        fast_key: Option<u64>,
        rows: &[[f32; 4096]],
    ) -> wgpu::TextureView {
        self.tick = self.tick.saturating_add(1);
        let key = fast_key.unwrap_or_else(|| hash_lut_rows(rows));
        if let Some(entry) = self.lut_cache.get_mut(&key) {
            entry.last_used = self.tick;
            return entry.view.clone();
        }
        let target_rows = rows.len() as u32;
        let mut reusable: Option<CachedLut> = None;
        while self.lut_cache.len() >= MAX_LUT_CACHE {
            let Some(victim) = self.lut_cache.iter().min_by_key(|(_, e)| e.last_used).map(|(&k, _)| k) else {
                break;
            };
            if let Some(entry) = self.lut_cache.remove(&victim)
                && reusable.is_none()
                && entry.rows == target_rows
            {
                reusable = Some(entry);
            }
        }
        let entry = if let Some(mut recycled) = reusable {
            let bytes: Vec<u8> = rows.iter().flat_map(|r| r.iter().flat_map(|v| v.to_le_bytes())).collect();
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &recycled.tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(4096 * 4),
                    rows_per_image: Some(target_rows),
                },
                wgpu::Extent3d { width: 4096, height: target_rows, depth_or_array_layers: 1 },
            );
            recycled.last_used = self.tick;
            recycled
        } else {
            let (tex, view) = crate::convert::lut_texture(device, queue, rows);
            CachedLut { tex, view, rows: target_rows, last_used: self.tick }
        };
        let out_view = entry.view.clone();
        self.lut_cache.insert(key, entry);
        out_view
    }
}

#[inline]
fn canon_bits(v: f32) -> u32 {
    if v.is_nan() || v == 0.0 { 0.0f32.to_bits() } else { v.to_bits() }
}

fn hash_levels_channel(c: &photocraft_doc::adjust::LevelsChannel, h: &mut DefaultHasher) {
    canon_bits(c.in_black).hash(h);
    canon_bits(c.in_white).hash(h);
    canon_bits(c.gamma).hash(h);
    canon_bits(c.out_black).hash(h);
    canon_bits(c.out_white).hash(h);
}

fn hash_curve_points(pts: &[photocraft_doc::adjust::CurvePoint], h: &mut DefaultHasher) {
    pts.len().hash(h);
    for p in pts {
        canon_bits(p.input).hash(h);
        canon_bits(p.output).hash(h);
    }
}

/// Fast deterministic parameter key hashed directly from `(adj, mode, depth, row_count)`,
/// avoiding 4096-sample row hashing on animated LUT-backed adjustments. Returns `None` for
/// 3D `ColorLookup` blobs so those fall back to [`hash_lut_rows`].
fn fast_lut_cache_key(adj: &Adjustment, mode: ColorMode, depth: SampleType, row_count: usize) -> Option<u64> {
    let mut h = DefaultHasher::new();
    0u8.hash(&mut h);
    (mode as u8, depth as u8, row_count).hash(&mut h);
    match adj {
        Adjustment::BrightnessContrast { brightness, contrast, legacy } => {
            1u8.hash(&mut h);
            (canon_bits(*brightness), canon_bits(*contrast), *legacy).hash(&mut h);
        }
        Adjustment::ColorBalance { shadows, midtones, highlights, preserve_luminosity } => {
            2u8.hash(&mut h);
            for triple in [shadows, midtones, highlights] {
                for &v in triple {
                    canon_bits(v).hash(&mut h);
                }
            }
            preserve_luminosity.hash(&mut h);
        }
        Adjustment::HueSaturation { hue, saturation, lightness, colorize, ranges } => {
            3u8.hash(&mut h);
            (canon_bits(*hue), canon_bits(*saturation), canon_bits(*lightness), *colorize).hash(&mut h);
            for r in ranges {
                (canon_bits(r.hue), canon_bits(r.saturation), canon_bits(r.lightness)).hash(&mut h);
                for &b in &r.bounds {
                    canon_bits(b).hash(&mut h);
                }
            }
        }
        Adjustment::Levels { master, per_channel, space, black } => {
            4u8.hash(&mut h);
            (*space as u8).hash(&mut h);
            hash_levels_channel(master, &mut h);
            for c in per_channel {
                hash_levels_channel(c, &mut h);
            }
            hash_levels_channel(black, &mut h);
        }
        Adjustment::Curves { master, per_channel, space, black, pencil } => {
            5u8.hash(&mut h);
            (*space as u8, *pencil).hash(&mut h);
            hash_curve_points(master, &mut h);
            for c in per_channel {
                hash_curve_points(c, &mut h);
            }
            hash_curve_points(black, &mut h);
        }
        Adjustment::GradientMap { stops, reverse, dither, .. } => {
            6u8.hash(&mut h);
            (*reverse, *dither, stops.len()).hash(&mut h);
            for &(pos, rgb) in stops {
                (canon_bits(pos), canon_bits(rgb[0]), canon_bits(rgb[1]), canon_bits(rgb[2])).hash(&mut h);
            }
        }
        Adjustment::SelectiveColor { relative, adjustments } => {
            7u8.hash(&mut h);
            relative.hash(&mut h);
            for row in adjustments {
                for &v in row {
                    canon_bits(v).hash(&mut h);
                }
            }
        }
        Adjustment::ColorLookup { .. } => return None,
        _ => return None,
    }
    Some(h.finish())
}

fn hash_lut_rows(rows: &[[f32; 4096]]) -> u64 {
    let mut h = DefaultHasher::new();
    1u8.hash(&mut h);
    rows.len().hash(&mut h);
    for row in rows {
        for &v in row {
            v.to_bits().hash(&mut h);
        }
    }
    h.finish()
}

fn affine_is_identity(aff: &Affine) -> bool {
    aff.m.iter().zip(Affine::IDENTITY.m).all(|(&a, b)| a.is_finite() && (a - b).abs() < 1e-5)
}

fn write_f32s(out: &mut Vec<u8>, vals: &[f32]) {
    for v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

fn make_uniform_buf(device: &wgpu::Device, label: &str, bytes: &[u8]) -> wgpu::Buffer {
    let padded = (bytes.len() as u64).next_multiple_of(16).max(16);
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: padded,
        usage: wgpu::BufferUsages::UNIFORM,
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

#[cfg(test)]
mod tests {
    use photocraft_color::{ColorMode, SampleType};
    use photocraft_doc::Adjustment;
    use photocraft_doc::adjust::{CurvePoint, LevelsChannel, ToneSpace};

    use super::*;

    #[test]
    fn adjust_gpu_wgsl_validates_and_legacy_r32f_gating_works() {
        let module = wgpu::naga::front::wgsl::parse_str(ADJUST_GPU_SHADER)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(ADJUST_GPU_SHADER)));
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}"));

        for ep in ["vs_fullscreen", "fs_adjust_apply"] {
            assert!(module.entry_points.iter().any(|entry| entry.name == ep), "missing entry point {ep}");
        }

        let analytic = [
            Adjustment::Invert,
            Adjustment::Exposure { exposure: 0.5, offset: 0.0, gamma: 1.0 },
            Adjustment::Threshold { level: 0.5 },
        ];
        for adj in &analytic {
            assert!(
                adjustment_supported(adj, ColorMode::Rgb, SampleType::U8, false),
                "analytic adjustment {adj:?} must stay GPU-supported without R32Float LUT"
            );
            assert!(
                adjustment_supported(adj, ColorMode::Rgb, SampleType::U8, true),
                "analytic adjustment {adj:?} must be GPU-supported with R32Float LUT"
            );
        }

        let curves = Adjustment::Curves {
            master: vec![CurvePoint { input: 0.0, output: 0.0 }, CurvePoint { input: 1.0, output: 1.0 }],
            per_channel: [Vec::new(), Vec::new(), Vec::new()],
            space: ToneSpace::Rgb,
            black: Vec::new(),
            pencil: false,
        };
        let levels = Adjustment::Levels {
            master: LevelsChannel::default(),
            per_channel: [LevelsChannel::default(), LevelsChannel::default(), LevelsChannel::default()],
            space: ToneSpace::Rgb,
            black: LevelsChannel::default(),
        };
        for adj in [&curves, &levels] {
            assert!(
                !adjustment_supported(adj, ColorMode::Rgb, SampleType::U8, false),
                "LUT adjustment {adj:?} must be rejected when supports_r32f_lut == false"
            );
            assert!(
                adjustment_supported(adj, ColorMode::Rgb, SampleType::U8, true),
                "LUT adjustment {adj:?} must be accepted when supports_r32f_lut == true"
            );
        }

        // CMYK-space curves/levels stay rejected even with R32Float LUT.
        let cmyk_curves = Adjustment::Curves {
            master: vec![CurvePoint { input: 0.0, output: 0.0 }, CurvePoint { input: 1.0, output: 1.0 }],
            per_channel: [Vec::new(), Vec::new(), Vec::new()],
            space: ToneSpace::Cmyk,
            black: Vec::new(),
            pencil: false,
        };
        assert!(!adjustment_supported(&cmyk_curves, ColorMode::Rgb, SampleType::U8, true));
    }

    #[test]
    fn lut_cache_handles_64_color_balance_frames_without_eviction() {
        use std::collections::HashSet;

        const { assert!(MAX_LUT_CACHE >= 256); }
        let mut keys = HashSet::new();
        for frame in 0..64 {
            let v = -64.0 + (frame as f32) * 2.0;
            let adj = Adjustment::ColorBalance {
                shadows: [v, -v * 0.5, 0.0],
                midtones: [0.0, v * 0.25, 0.0],
                highlights: [0.0, 0.0, -v * 0.25],
                preserve_luminosity: true,
            };
            let k = fast_lut_cache_key(&adj, ColorMode::Rgb, SampleType::U8, 4).expect("ColorBalance uses fast parameter cache key");
            keys.insert(k);
        }
        assert_eq!(keys.len(), 64, "64 distinct animated ColorBalance frames must produce 64 distinct fast cache keys");
    }
}
