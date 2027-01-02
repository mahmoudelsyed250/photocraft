//! Document ⇄ manifest conversion. Binary data is routed through a
//! [`Sink`] (save) or [`Fetch`] (load) keyed by BLAKE3 hash.

use std::sync::Arc;

use photocraft_color::{PixelFormat, SampleType};
use photocraft_doc::{
    AlphaChannel, CompAppearance, CompLayerState, DocId, Document, Effects, FillCache, Group, Layer, LayerComp, LayerContent, LayerId, LayerMask, Metadata,
    NamedPath, Pattern, ShapeLayer, SmartContentsId, SmartObject, SmartSource, TextLayer,
};
use photocraft_geom::{TILE_SIZE, TileCoord};
use photocraft_raster::{Surface, Tile, decode_pixel, encode_pixel};

use crate::manifest::{
    AnimFxMaskM, AudioAssetM, AudioTimelineM, ChannelM, CompAppearanceM, CompStateM, ContentM, DocM, EffectsM, FillCacheM, Hash, LayerAnimFxM, LayerCompM, LayerM,
    MaskM, MetadataM, NamedPathM, PatternM, SmartSourceM, SurfaceM, TileRef, VectorPreviewM,
};
use crate::{FormatError, Result};

/// Deepest group nesting a bundle may hold — the one nesting limit every consumer of the layer
/// tree shares; see [`photocraft_doc::MAX_GROUP_DEPTH`].
pub use photocraft_doc::MAX_GROUP_DEPTH;

fn too_deep() -> FormatError {
    FormatError::LimitExceeded(format!("layer groups nested deeper than {MAX_GROUP_DEPTH}"))
}

/// Refuses to save a document the loader would reject for its group nesting.
pub(crate) fn check_nesting(layers: &[Layer]) -> Result<()> {
    // Bounded recursion: it stops at the first layer past the limit.
    fn too_deep_at(layers: &[Layer], depth: usize) -> bool {
        (depth > MAX_GROUP_DEPTH && !layers.is_empty())
            || layers.iter().any(|l| matches!(&l.content, LayerContent::Group(g) if too_deep_at(&g.children, depth + 1)))
    }
    if too_deep_at(layers, 0) { Err(too_deep()) } else { Ok(()) }
}

pub(crate) trait Sink {
    /// Register a tile, returning its hash.
    fn tile(&mut self, format: PixelFormat, tile: &Arc<Tile>) -> Hash;
    fn blob(&mut self, data: &Arc<Vec<u8>>) -> Hash;
}

pub(crate) trait Fetch {
    /// Canonical (little-endian) tile bytes of the given expected length.
    fn tile(&mut self, hash: &str, len: usize) -> Result<Vec<u8>>;
    fn blob(&mut self, hash: &str) -> Result<Arc<Vec<u8>>>;
    /// Fetch an optional display payload without allocating beyond its stricter limit.
    fn blob_bounded(&mut self, hash: &str, limit: usize) -> Result<Arc<Vec<u8>>>;
}

pub(crate) fn hex(bytes: &[u8]) -> String {
    const H: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push(H[(b >> 4) as usize] as char);
        s.push(H[(b & 15) as usize] as char);
    }
    s
}

pub(crate) fn unhex(s: &str) -> Result<Vec<u8>> {
    if !s.len().is_multiple_of(2) {
        return Err(FormatError::corrupt(format!("bad hex `{s}`")));
    }
    (0..s.len())
        .step_by(2)
        .map(|i| {
            let pair = s.get(i..i + 2).unwrap_or("x");
            // `from_str_radix` accepts a leading `+`; reject anything that is not
            // two ASCII hex digits so a malformed string fails as corrupt (#1818).
            if !pair.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(FormatError::corrupt(format!("bad hex `{s}`")));
            }
            u8::from_str_radix(pair, 16).map_err(|_| FormatError::corrupt(format!("bad hex `{s}`")))
        })
        .collect()
}

fn key4(s: &str) -> Result<[u8; 4]> {
    unhex(s)?.try_into().map_err(|_| FormatError::corrupt(format!("bad 4-byte key `{s}`")))
}

/// Convert native-endian sample bytes to little-endian in place (and back:
/// the swap is an involution).
pub(crate) fn swap_to_le(bytes: &mut [u8], sample: SampleType) {
    if cfg!(target_endian = "big") {
        match sample {
            SampleType::U8 => {}
            SampleType::U16 => bytes.as_chunks_mut::<2>().0.iter_mut().for_each(|c| c.reverse()),
            SampleType::F32 => bytes.as_chunks_mut::<4>().0.iter_mut().for_each(|c| c.reverse()),
        }
    }
}

pub(crate) fn tile_len(format: &PixelFormat) -> usize {
    (TILE_SIZE * TILE_SIZE) as usize * format.bytes_per_pixel()
}

// ---------------------------------------------------------------------------
// Save
// ---------------------------------------------------------------------------

fn surface_m(s: &Surface, sink: &mut dyn Sink) -> SurfaceM {
    let f = s.format();
    let mut dp = vec![0u8; f.bytes_per_pixel()];
    encode_pixel(&f, &s.default_pixel(), &mut dp);
    swap_to_le(&mut dp, f.sample);
    SurfaceM { format: f, default: hex(&dp), tiles: s.tiles().map(|(c, t)| TileRef::new(c.tx, c.ty, sink.tile(f, t))).collect() }
}

fn remap_anim_fx_layer_refs(layers: &mut [Layer], id_map: &std::collections::HashMap<u64, LayerId>, depth: usize) {
    if depth > MAX_GROUP_DEPTH {
        return;
    }
    for layer in layers {
        let self_id = layer.id;
        if let Some(fx) = layer.anim_fx.as_deref_mut() {
            if let Some(mask) = fx.motion_mask.as_mut() {
                mask.matte_layer = mask
                    .matte_layer
                    .and_then(|old| id_map.get(&old.0).copied())
                    .filter(|&mapped| mapped != self_id);
            }
            fx.light_rays.occluder_layer = fx
                .light_rays
                .occluder_layer
                .and_then(|old| id_map.get(&old.0).copied())
                .filter(|&mapped| mapped != self_id);
        }
        if let LayerContent::Group(g) = &mut layer.content {
            remap_anim_fx_layer_refs(&mut g.children, id_map, depth + 1);
        }
    }
}

fn remap_track_matte_layer_refs(layers: &mut [Layer], id_map: &std::collections::HashMap<u64, LayerId>, depth: usize) -> bool {
    if depth > MAX_GROUP_DEPTH {
        return false;
    }
    let mut missing = false;
    for layer in layers {
        if let Some(tm) = layer.track_matte.as_mut() {
            if tm.mode == photocraft_doc::TrackMatteMode::None {
                layer.track_matte = None;
                missing = true;
            } else if let Some(&mapped) = id_map.get(&tm.source.0) {
                tm.source = mapped;
            } else {
                layer.track_matte = None;
                missing = true;
            }
        }
        if let LayerContent::Group(g) = &mut layer.content {
            missing |= remap_track_matte_layer_refs(&mut g.children, id_map, depth + 1);
        }
    }
    missing
}

fn opt_blob(b: &Option<Arc<Vec<u8>>>, sink: &mut dyn Sink) -> Option<Hash> {
    b.as_ref().map(|b| sink.blob(b))
}

fn video_m(v: &photocraft_doc::VideoData, sink: &mut dyn Sink) -> crate::manifest::VideoDataM {
    // Decision D5: keep writing the expanded stack for older readers unless the track is backed by
    // a linked sequence, where expanding every unedited linked frame would bloat the manifest.
    let blank = v.cels.first().map(|c| &c.surface);
    let frames = if v.linked.is_some() {
        Vec::new()
    } else {
        (0..v.exposure.len()).filter_map(|f| v.frame(f).or(blank)).map(|s| surface_m(s, sink)).collect()
    };
    let cels = v
        .cels
        .iter()
        .map(|c| crate::manifest::CelM {
            surface: surface_m(&c.surface, sink),
            label: c.label,
            kind: c.kind,
            linked_index: c.linked_index,
        })
        .collect();
    crate::manifest::VideoDataM {
        frames,
        cels,
        exposure: v.exposure.iter().map(|id| id.0).collect(),
        original_frames: v.original_frames.as_ref().map(|frames| frames.iter().map(|f| surface_m(f, sink)).collect()),
        source: v.source.clone(),
        fps: v.fps,
        show_altered: v.show_altered,
        overrides: v.overrides.frames.clone(),
        linked: v.linked.as_deref().cloned(),
        live_loop: v.live_loop,
    }
}

fn layer_m(l: &Layer, sink: &mut dyn Sink) -> LayerM {
    let content = match &l.content {
        LayerContent::Raster(s) => ContentM::Raster { surface: surface_m(s, sink) },
        LayerContent::Group(g) => ContentM::Group {
            children: g.children.iter().map(|c| layer_m(c, sink)).collect(),
            expanded: g.expanded,
            artboard: g.artboard.clone(),
            frame_stroke: g.frame_stroke.clone(),
        },
        LayerContent::Adjustment(a) => ContentM::Adjustment { adjustment: a.clone() },
        LayerContent::Fill(f) => ContentM::Fill { fill: f.clone() },
        LayerContent::Text(t) => ContentM::Text {
            text: t.text.clone(),
            font_family: t.font_family.clone(),
            size_pt: t.size_pt,
            color: t.color,
            transform: t.transform,
            cache: t.cache.as_ref().map(|s| surface_m(s, sink)),
            psd_raw: opt_blob(&t.psd_raw, sink),
            runs: t.runs.clone(),
            paragraphs: t.paragraphs.clone(),
            shape: t.shape.clone(),
            orientation: t.orientation,
            antialias: t.antialias,
            warp: t.warp.clone(),
        },
        LayerContent::Shape(s) => ContentM::Shape {
            fill: s.fill.clone(),
            cache: s.cache.as_ref().map(|c| surface_m(c, sink)),
            psd_raw: opt_blob(&s.psd_raw, sink),
            path: s.path.clone(),
            stroke: s.stroke.clone(),
            // Older PhotoCraft versions cannot deserialize ArrowLine.
            // The saved path preserves the arrow's visual appearance.
            live: match &s.live {
                Some(photocraft_doc::LiveShape::ArrowLine { .. } | photocraft_doc::LiveShape::Triangle { .. }) => None,
                other => other.clone(),
            },
            arrow_live: match &s.live {
                Some(arrow @ photocraft_doc::LiveShape::ArrowLine { .. }) => Some(arrow.clone()),
                _ => None,
            },
            // Likewise for a triangle: older builds cannot read the kind, so they open its path.
            triangle_live: match &s.live {
                Some(triangle @ photocraft_doc::LiveShape::Triangle { .. }) => Some(triangle.clone()),
                _ => None,
            },
            density: s.density,
            feather: s.feather,
        },
        LayerContent::Smart(s) => ContentM::Smart {
            contents_id: Some(s.contents_id.0),
            source: match &s.source {
                SmartSource::Embedded { file_name, bytes } => SmartSourceM::Embedded { file_name: file_name.clone(), blob: sink.blob(bytes) },
                SmartSource::Linked { path } => SmartSourceM::Linked { path: path.clone() },
            },
            vector_preview: s.vector_preview.as_ref().map(|preview| VectorPreviewM { source_hash: preview.source_hash, svg: sink.blob(&preview.svg) }),
            transform: s.transform,
            smart_filters: s.smart_filters.clone(),
            cache: s.cache.as_ref().map(|c| surface_m(c, sink)),
            psd_raw: opt_blob(&s.psd_raw, sink),
            filters_enabled: s.filters_enabled,
            filter_mask: s.filter_mask.as_ref().map(|m| MaskM {
                surface: surface_m(&m.surface, sink),
                enabled: m.enabled,
                linked: m.linked,
                density: m.density,
                feather: m.feather,
            }),
            warp: s.warp.clone(),
            stack_mode: s.stack_mode,
            perspective: s.perspective,
            precomp: s.precomp,
        },
    };
    LayerM {
        id: l.id.0,
        name: l.name.clone(),
        visible: l.visible,
        locks: l.locks,
        blend: l.blend,
        opacity: l.opacity,
        fill_opacity: l.fill_opacity,
        clipped: l.clipped,
        mask: l.mask.as_ref().map(|m| MaskM {
            surface: surface_m(&m.surface, sink),
            enabled: m.enabled,
            linked: m.linked,
            density: m.density,
            feather: m.feather,
        }),
        vector_mask: l.vector_mask.clone(),
        frame: l.frame.as_deref().cloned(),
        effects: EffectsM {
            enabled: l.effects.enabled,
            items: l.effects.items.clone(),
            psd_raw: opt_blob(&l.effects.psd_raw, sink),
            reference: l.effects.reference,
        },
        label: l.label,
        content,
        psd_blocks: l.psd_blocks.iter().map(|(k, d)| (hex(k), sink.blob(d))).collect(),
        psd_id: l.psd_id,
        fill_cache: l.fill_cache.as_ref().map(|fc| FillCacheM { fill: fc.fill.clone(), surface: surface_m(&fc.surface, sink) }),
        link_group: l.link_group,
        excluded_channels: l.excluded_channels,
        blend_if: l.blend_if.clone(),
        advanced: l.advanced,
        video: l.video.as_ref().map(|v| video_m(v, sink)),
        ignore_camera: l.ignore_camera,
        z_depth: l.z_depth,
        maintain_size: l.maintain_size,
        xmp: l.xmp.as_deref().map(str::to_string),
        anim_fx: l.anim_fx.as_deref().map(|fx| anim_fx_m(fx, sink)),
        anim_motion: l.anim_motion.as_deref().filter(|m| !m.is_empty()).cloned(),
        anim_puppet: l.anim_puppet.as_deref().filter(|p| !p.is_empty()).cloned(),
        track_matte: l.track_matte,
        matte_hidden: l.matte_hidden,
    }
}

/// Anim FX to the manifest; the motion mask's pixels go to the tile store, never into JSON.
fn anim_fx_m(fx: &photocraft_doc::LayerAnimFx, sink: &mut dyn Sink) -> LayerAnimFxM {
    // Destructured so a new `LayerAnimFx` field fails to compile here until it is saved.
    let photocraft_doc::LayerAnimFx { enabled, timing, wave, turbulence, light_rays, water, cel_shading, line_boil, drift, motion_mask } = fx;
    LayerAnimFxM {
        enabled: *enabled,
        timing: *timing,
        wave: *wave,
        turbulence: *turbulence,
        light_rays: *light_rays,
        water: *water,
        cel_shading: *cel_shading,
        line_boil: *line_boil,
        drift: *drift,
        motion_mask: motion_mask.as_ref().map(|m| AnimFxMaskM {
            surface: surface_m(&m.surface, sink),
            enabled: m.enabled,
            invert: m.invert,
            feather_px: m.feather_px,
            matte_layer: m.matte_layer.map(|id| id.0),
            matte_pins_motion: m.matte_pins_motion,
        }),
    }
}

fn channel_m(c: &AlphaChannel, sink: &mut dyn Sink) -> ChannelM {
    // Destructured so a new `AlphaChannel` field fails to compile here until it is saved.
    let AlphaChannel { name, surface, spot, color, opacity, indicates } = c;
    ChannelM { name: name.clone(), surface: surface_m(surface, sink), spot: *spot, color: *color, opacity: *opacity, indicates: *indicates }
}

/// Build native document manifest data, sending durable conversion provenance through the same bounded content sink as
/// other stored data.
pub(crate) fn doc_m(d: &Document, sink: &mut dyn Sink) -> Result<DocM> {
    let import_conversion = d.metadata.import_conversion.as_deref().map(|report| crate::import_conversion::to_manifest(report, sink)).transpose()?;
    Ok(DocM {
        id: d.id.0,
        name: d.name.clone(),
        size: d.size,
        resolution_dpi: d.resolution_dpi,
        mode: d.mode,
        depth: d.depth,
        icc_profile: opt_blob(&d.icc_profile, sink),
        layers: d.layers.iter().map(|l| layer_m(l, sink)).collect(),
        channels: d.channels.iter().map(|c| channel_m(c, sink)).collect(),
        guides: d.guides.clone(),
        ruler_origin: d.ruler_origin,
        selection: d.selection.as_ref().map(|s| surface_m(s, sink)),
        metadata: MetadataM {
            import_conversion,
            xmp: d.metadata.xmp.as_deref().map(str::to_owned),
            exif: opt_blob(&d.metadata.exif, sink),
            text: d.metadata.text.clone(),
            psd_resources: d.metadata.psd_resources.iter().map(|(id, n, b)| (*id, n.clone(), sink.blob(b))).collect(),
            psd_global_blocks: d.metadata.psd_global_blocks.iter().map(|(s, k, b)| (hex(s), hex(k), sink.blob(b))).collect(),
        },
        global_light: d.global_light,
        paths: d.paths.iter().map(|p| NamedPathM { name: p.name.clone(), path: p.path.clone(), psd_raw: opt_blob(&p.psd_raw, sink) }).collect(),
        work_path: d.work_path.clone(),
        clipping_path: d.clipping_path.clone(),
        quick_mask: d.quick_mask.as_ref().map(|c| channel_m(c, sink)),
        quick_mask_unselected: d.quick_mask_unselected,
        patterns: d
            .patterns
            .iter()
            .map(|p| PatternM { id: p.id.clone(), name: p.name.clone(), width: p.width, height: p.height, surface: surface_m(&p.surface, sink) })
            .collect(),
        color_table: d.color_table.clone(),
        duotone: d.duotone.clone(),
        variables: d.variables.clone(),
        timeline: d.timeline.clone(),
        cameras: d.cameras.clone(),
        audio: None,
        audio_timeline: d.audio.as_ref().map(|at| AudioTimelineM {
            assets: at
                .assets
                .values()
                .map(|a| AudioAssetM {
                    id: a.id.0,
                    name: a.name.clone(),
                    sample_rate: a.sample_rate,
                    channels: a.channels,
                    pcm_i16_le: sink.blob(&Arc::new(a.to_pcm_i16_le_bytes())),
                })
                .collect(),
            tracks: at.tracks.clone(),
            markers: at.markers.clone(),
            next_id: at.next_id,
        }),
        file_encoding: d.file_encoding,
        layer_comps: d.layer_comps.iter().map(|c| comp_m(c, sink)).collect(),
        last_applied_comp: d.last_applied_comp,
        last_document_state: d.last_document_state.as_ref().map(|c| comp_m(c, sink)),
        measurement: d.measurement.clone(),
        notes: d.notes.clone(),
        text_styles: d.text_styles.clone(),
        slices: d.slices.clone(),
    })
}

fn effects_m(e: &Effects, sink: &mut dyn Sink) -> EffectsM {
    EffectsM { enabled: e.enabled, items: e.items.clone(), psd_raw: opt_blob(&e.psd_raw, sink), reference: e.reference }
}

fn comp_m(c: &LayerComp, sink: &mut dyn Sink) -> LayerCompM {
    // Destructured so a new `LayerComp` field fails to compile here until it is saved.
    let LayerComp { id, name, comment, apply_visibility, apply_position, apply_appearance, states } = c;
    LayerCompM {
        id: *id,
        name: name.clone(),
        comment: comment.clone(),
        apply_visibility: *apply_visibility,
        apply_position: *apply_position,
        apply_appearance: *apply_appearance,
        states: states
            .iter()
            .map(|s| {
                let CompLayerState { layer, visible, position, appearance } = s;
                CompStateM {
                    layer: layer.0,
                    visible: *visible,
                    position: *position,
                    appearance: appearance.as_ref().map(|a| {
                        let CompAppearance { blend, opacity, fill_opacity, effects } = a;
                        CompAppearanceM { blend: *blend, opacity: *opacity, fill_opacity: *fill_opacity, effects: effects_m(effects, sink) }
                    }),
                }
            })
            .collect(),
    }
}

// ---------------------------------------------------------------------------
// Load
// ---------------------------------------------------------------------------

pub(crate) struct Loader<'a> {
    pub fetch: &'a mut dyn Fetch,
    pub preserve_ids: bool,
    /// Stored layer id → loaded id (differs when ids are remapped), for layer comp states.
    pub id_map: std::collections::HashMap<u64, LayerId>,
    pub contents_id_map: std::collections::HashMap<u64, SmartContentsId>,
    pub legacy_linked_contents: std::collections::HashMap<String, SmartContentsId>,
    /// Decoded tiles by content hash and sample type. Saves store a tile once however often it
    /// is referenced (a solid fill shares one tile), so a load decodes and charges the byte
    /// budget once per distinct tile and hands every reference the same copy-on-write `Arc`
    /// (#3315). Grouped by sample type: in-memory byte order depends on it.
    pub tiles: std::collections::HashMap<SampleType, std::collections::HashMap<Hash, Arc<Tile>>>,
}

impl Loader<'_> {
    fn video(&mut self, m: &crate::manifest::VideoDataM) -> Result<photocraft_doc::VideoData> {
        use photocraft_doc::{Cel, CelId, FrameOverrides, VideoData};

        let original_frames = m
            .original_frames
            .as_ref()
            .map(|source| source.iter().map(|f| self.surface(f)).collect::<Result<Vec<_>>>())
            .transpose()?;

        let (cels, exposure) = if m.cels.is_empty() {
            // Files written before cels existed hold one surface per frame, each shown once.
            let mut cels = Vec::with_capacity(m.frames.len().saturating_add(1));
            let format = m.frames.first().map_or(photocraft_doc::PixelFormat::RGBA8, |f| f.format);
            cels.push(Cel::blank(format));
            let mut exposure = Vec::with_capacity(m.frames.len());
            for frame in &m.frames {
                cels.push(Cel::from_surface(self.surface(frame)?));
                let id = u32::try_from(cels.len() - 1)
                    .map_err(|_| FormatError::LimitExceeded("a track holds too many drawings".into()))?;
                exposure.push(CelId(id));
            }
            (cels, exposure)
        } else {
            let mut cels = Vec::with_capacity(m.cels.len());
            for cel in &m.cels {
                cels.push(Cel { surface: self.surface(&cel.surface)?, label: cel.label, kind: cel.kind, linked_index: cel.linked_index });
            }
            (cels, m.exposure.iter().copied().map(CelId).collect())
        };

        let linked = m.linked.clone().map(|mut seq| {
            seq.sanitize();
            Arc::new(seq)
        });
        let mut live_loop = m.live_loop;
        live_loop.sanitize(exposure.len());
        let video = VideoData {
            cels,
            exposure,
            original_frames,
            source: m.source.clone(),
            fps: m.fps,
            show_altered: m.show_altered,
            overrides: FrameOverrides { frames: m.overrides.clone() },
            linked,
            live_loop,
            epoch: 0,
        };

        // A damaged manifest is an error, never a panic and never a silently dropped drawing.
        video.validate().map_err(FormatError::corrupt)?;
        if !m.frames.is_empty() && m.frames.len() != video.exposure.len() {
            return Err(FormatError::corrupt(format!(
                "{} expanded frames for {} exposed slots",
                m.frames.len(),
                video.exposure.len()
            )));
        }
        if let Some(original) = &video.original_frames
            && original.len() != video.exposure.len()
        {
            return Err(FormatError::corrupt("video original frame count differs from edited frame count"));
        }
        Ok(video)
    }

    fn surface(&mut self, m: &SurfaceM) -> Result<Surface> {
        let f = m.format;
        let mut dp = unhex(&m.default)?;
        if dp.len() != f.bytes_per_pixel() {
            return Err(FormatError::corrupt("default pixel has wrong size for its format"));
        }
        swap_to_le(&mut dp, f.sample);
        let mut s = Surface::with_default(f, &decode_pixel(&f, &dp));
        let len = tile_len(&f);
        // Both edges of a tile's rectangle must fit in i32 (`TileCoord::rect` multiplies by the
        // tile size): -8388608 ..= 8388606. A damaged manifest can name any index (#938).
        let fits = |i: i32| i.checked_mul(TILE_SIZE).is_some() && i.checked_add(1).and_then(|e| e.checked_mul(TILE_SIZE)).is_some();
        for t in &m.tiles {
            if !fits(t.tx) || !fits(t.ty) {
                return Err(FormatError::corrupt(format!("tile ({}, {}) is outside the coordinate range", t.tx, t.ty)));
            }
            let c = TileCoord::new(t.tx, t.ty);
            if s.tile(c).is_some() {
                return Err(FormatError::corrupt(format!("duplicate tile ({}, {})", t.tx, t.ty)));
            }
            if let Some(tile) = self.tiles.get(&f.sample).and_then(|m| m.get(&t.hash)) {
                // One hash names one byte string, so a cached tile of another length means
                // the same hash was referenced from formats of different pixel sizes.
                if tile.len() != len {
                    return Err(FormatError::corrupt(format!("tile {} is referenced with different sizes", t.hash)));
                }
                s.put_tiles([(c, tile.clone())]);
                continue;
            }
            let mut bytes = self.fetch.tile(&t.hash, len)?;
            swap_to_le(&mut bytes, f.sample);
            s.tile_mut(c).bytes_mut().copy_from_slice(&bytes);
            if let Some(tile) = s.tile(c) {
                self.tiles.entry(f.sample).or_default().insert(t.hash.clone(), tile.clone());
            }
        }
        Ok(s)
    }

    fn opt_surface(&mut self, m: &Option<SurfaceM>) -> Result<Option<Surface>> {
        m.as_ref().map(|s| self.surface(s)).transpose()
    }

    fn opt_blob(&mut self, h: &Option<Hash>) -> Result<Option<Arc<Vec<u8>>>> {
        h.as_ref().map(|h| self.fetch.blob(h)).transpose()
    }

    fn id(&mut self, raw: u64) -> LayerId {
        let id = if self.preserve_ids { LayerId(raw) } else { LayerId::fresh() };
        self.id_map.insert(raw, id);
        id
    }

    fn contents_id(&mut self, raw: Option<u64>, source: &SmartSourceM) -> SmartContentsId {
        if let Some(raw) = raw {
            return *self.contents_id_map.entry(raw).or_insert_with(|| if self.preserve_ids { SmartContentsId(raw) } else { SmartContentsId::fresh() });
        }
        // Legacy embedded blobs may be deduplicated despite representing independent objects.
        // Only a nonempty linked path provides an existing shared-source identity.
        if let SmartSourceM::Linked { path } = source
            && !path.is_empty()
        {
            return *self.legacy_linked_contents.entry(path.clone()).or_insert_with(SmartContentsId::fresh);
        }
        SmartContentsId::fresh()
    }

    fn comp(&mut self, m: &LayerCompM) -> Result<LayerComp> {
        let mut states = Vec::with_capacity(m.states.len());
        for s in &m.states {
            let appearance = match &s.appearance {
                Some(a) => Some(CompAppearance {
                    blend: a.blend,
                    opacity: a.opacity,
                    fill_opacity: a.fill_opacity,
                    effects: Effects {
                        enabled: a.effects.enabled,
                        items: a.effects.items.clone(),
                        psd_raw: self.opt_blob(&a.effects.psd_raw)?,
                        reference: a.effects.reference,
                    },
                }),
                None => None,
            };
            // States of layers deleted before the save keep their (now dangling) id, which
            // `layerComp.updateWarnings` reports; it must not collide with a live layer.
            let layer = self.id_map.get(&s.layer).copied().unwrap_or(LayerId(u64::MAX - s.layer.min(u64::MAX / 2)));
            states.push(CompLayerState { layer, visible: s.visible, position: s.position, appearance });
        }
        Ok(LayerComp {
            id: m.id,
            name: m.name.clone(),
            comment: m.comment.clone(),
            apply_visibility: m.apply_visibility,
            apply_position: m.apply_position,
            apply_appearance: m.apply_appearance,
            states,
        })
    }

    fn layer(&mut self, m: &LayerM, depth: usize) -> Result<Layer> {
        if depth > MAX_GROUP_DEPTH {
            return Err(too_deep());
        }
        // Children first, from this small frame: the conversion's large locals stay off the stack
        // that grows with each nesting level.
        let mut children = Vec::new();
        if let ContentM::Group { children: kids, .. } = &m.content {
            children.reserve(kids.len());
            for c in kids {
                children.push(self.layer(c, depth + 1)?);
            }
        }
        self.layer_with(m, children)
    }

    /// One layer, given its already converted group children.
    #[inline(never)]
    fn layer_with(&mut self, m: &LayerM, children: Vec<Layer>) -> Result<Layer> {
        // Unusable frame metadata is dropped rather than making the whole document unreadable;
        // the group and its vector mask still load.
        let frame = m.frame.clone().filter(|f| f.valid() && matches!(m.content, ContentM::Group { .. }));
        let content = match &m.content {
            ContentM::Raster { surface } => LayerContent::Raster(self.surface(surface)?),
            ContentM::Group { expanded, artboard, frame_stroke, .. } => {
                LayerContent::Group(Group { artboard: artboard.clone(), children, expanded: *expanded, frame_stroke: frame_stroke.clone() })
            }
            ContentM::Adjustment { adjustment } => LayerContent::Adjustment(adjustment.clone()),
            ContentM::Fill { fill } => LayerContent::Fill(fill.clone()),
            ContentM::Text { text, font_family, size_pt, color, transform, cache, psd_raw, runs, paragraphs, shape, orientation, antialias, warp } => {
                LayerContent::Text(TextLayer {
                    text: text.clone(),
                    font_family: font_family.clone(),
                    size_pt: *size_pt,
                    color: *color,
                    transform: *transform,
                    cache: self.opt_surface(cache)?,
                    psd_raw: self.opt_blob(psd_raw)?,
                    runs: runs.clone(),
                    paragraphs: paragraphs.clone(),
                    shape: shape.clone(),
                    orientation: *orientation,
                    antialias: *antialias,
                    warp: warp.clone(),
                })
            }
            ContentM::Shape { fill, cache, psd_raw, path, stroke, live, arrow_live, triangle_live, density, feather } => LayerContent::Shape(ShapeLayer {
                path: path.clone(),
                fill: fill.clone(),
                stroke: stroke.clone(),
                live: arrow_live
                    .as_ref()
                    .filter(|shape| matches!(shape, photocraft_doc::LiveShape::ArrowLine { .. }))
                    .or_else(|| triangle_live.as_ref().filter(|shape| matches!(shape, photocraft_doc::LiveShape::Triangle { .. })))
                    .cloned()
                    .or_else(|| live.clone()),
                cache: self.opt_surface(cache)?,
                psd_raw: self.opt_blob(psd_raw)?,
                density: *density,
                feather: *feather,
            }),
            ContentM::Smart {
                contents_id,
                source,
                vector_preview,
                transform,
                smart_filters,
                cache,
                psd_raw,
                filters_enabled,
                filter_mask,
                warp,
                stack_mode,
                perspective,
                precomp,
            } => LayerContent::Smart(SmartObject {
                contents_id: self.contents_id(*contents_id, source),
                source: match source {
                    SmartSourceM::Embedded { file_name, blob } => SmartSource::Embedded { file_name: file_name.clone(), bytes: self.fetch.blob(blob)? },
                    SmartSourceM::Linked { path } => SmartSource::Linked { path: path.clone() },
                },
                vector_preview: match vector_preview {
                    // A display-only preview must not prevent recovery of the native source
                    // and cached pixels if its optional blob is missing or damaged.
                    Some(preview) => {
                        self.fetch.blob_bounded(&preview.svg, 16 << 20).ok().map(|svg| photocraft_doc::VectorPreview { source_hash: preview.source_hash, svg })
                    }
                    None => None,
                },
                transform: *transform,
                smart_filters: smart_filters.clone(),
                cache: self.opt_surface(cache)?,
                psd_raw: self.opt_blob(psd_raw)?,
                filters_enabled: *filters_enabled,
                filter_mask: match filter_mask {
                    Some(mm) => Some(LayerMask {
                        surface: self.surface(&mm.surface)?,
                        enabled: mm.enabled,
                        linked: mm.linked,
                        density: mm.density,
                        feather: mm.feather,
                    }),
                    None => None,
                },
                warp: warp.clone().filter(|w| w.mesh.as_ref().is_none_or(|m| m.is_valid())),
                stack_mode: *stack_mode,
                perspective: perspective.filter(|p| p.iter().all(|v| v.is_finite())),
                precomp: precomp.map(|mut pc| {
                    pc.sanitize();
                    pc
                }),
            }),
        };
        let mask = match &m.mask {
            Some(mm) => {
                Some(LayerMask { surface: self.surface(&mm.surface)?, enabled: mm.enabled, linked: mm.linked, density: mm.density, feather: mm.feather })
            }
            None => None,
        };
        let fill_cache = match &m.fill_cache {
            Some(fc) => Some(FillCache { fill: fc.fill.clone(), surface: self.surface(&fc.surface)? }),
            None => None,
        };
        let mut psd_blocks = Vec::with_capacity(m.psd_blocks.len());
        for (k, h) in &m.psd_blocks {
            psd_blocks.push((key4(k)?, self.fetch.blob(h)?));
        }
        let anim_fx = match &m.anim_fx {
            Some(fm) => {
                let motion_mask = match &fm.motion_mask {
                    Some(mm) => Some(photocraft_doc::AnimFxMask {
                        surface: self.surface(&mm.surface)?,
                        enabled: mm.enabled,
                        invert: mm.invert,
                        feather_px: mm.feather_px,
                        matte_layer: mm.matte_layer.map(LayerId),
                        matte_pins_motion: mm.matte_pins_motion,
                    }),
                    None => None,
                };
                let mut fx = photocraft_doc::LayerAnimFx {
                    enabled: fm.enabled,
                    timing: fm.timing,
                    wave: fm.wave,
                    turbulence: fm.turbulence,
                    light_rays: fm.light_rays,
                    water: fm.water,
                    cel_shading: fm.cel_shading,
                    line_boil: fm.line_boil,
                    drift: fm.drift,
                    motion_mask,
                };
                fx.sanitize();
                Some(Box::new(fx))
            }
            None => None,
        };
        let anim_motion = m.anim_motion.clone().and_then(|mut motion| {
            motion.sanitize();
            (!motion.is_empty()).then(|| Box::new(motion))
        });
        let anim_puppet = m.anim_puppet.clone().and_then(|mut p| {
            p.sanitize();
            (!p.is_empty()).then(|| Box::new(p))
        });
        Ok(Layer {
            id: self.id(m.id),
            name: m.name.clone(),
            visible: m.visible,
            locks: m.locks,
            blend: m.blend,
            opacity: m.opacity,
            fill_opacity: m.fill_opacity,
            clipped: m.clipped,
            mask,
            vector_mask: m.vector_mask.clone(),
            frame: frame.map(Box::new),
            effects: Effects {
                enabled: m.effects.enabled,
                items: m.effects.items.clone(),
                psd_raw: self.opt_blob(&m.effects.psd_raw)?,
                reference: m.effects.reference,
            },
            label: m.label,
            content,
            psd_blocks,
            psd_id: m.psd_id,
            fill_cache,
            link_group: m.link_group,
            excluded_channels: m.excluded_channels,
            blend_if: m.blend_if.clone(),
            advanced: m.advanced,
            video: m.video.as_ref().map(|v| self.video(v)).transpose()?,
            ignore_camera: m.ignore_camera,
            z_depth: photocraft_doc::camera::clamp_depth_z(m.z_depth),
            maintain_size: m.maintain_size,
            anim_fx,
            anim_motion,
            anim_puppet,
            track_matte: m.track_matte,
            matte_hidden: m.matte_hidden,
            xmp: m.xmp.as_deref().map(Arc::from),
        })
    }

    /// Reconstruct checked native data while reserving/remapping IDs, validating resources and preserving references
    /// plus opaque conversion provenance.
    pub(crate) fn document(&mut self, m: &DocM) -> Result<Document> {
        // Reserve every stored id before allocating identities missing from older bundles. If an
        // id is implausibly large, remap the whole document while retaining shared contents groups.
        if self.preserve_ids {
            fn max_ids(layers: &[LayerM], depth: usize, max: &mut u64) -> Result<()> {
                if depth > MAX_GROUP_DEPTH && !layers.is_empty() {
                    return Err(too_deep());
                }
                for l in layers {
                    *max = (*max).max(l.id);
                    match &l.content {
                        ContentM::Group { children, .. } => max_ids(children, depth + 1, max)?,
                        ContentM::Smart { contents_id: Some(id), .. } => *max = (*max).max(*id),
                        _ => {}
                    }
                }
                Ok(())
            }
            let mut max = m.id;
            max_ids(&m.layers, 0, &mut max)?;
            self.preserve_ids = reserve_ids_through(max);
        }
        let mut layers = m.layers.iter().map(|l| self.layer(l, 0)).collect::<Result<Vec<_>>>()?;
        remap_anim_fx_layer_refs(&mut layers, &self.id_map, 0);
        let missing_track_matte = remap_track_matte_layer_refs(&mut layers, &self.id_map, 0);
        let mut channels = Vec::with_capacity(m.channels.len());
        for c in &m.channels {
            channels.push(self.channel(c)?);
        }
        let quick_mask = m.quick_mask.as_ref().map(|c| self.channel(c)).transpose()?;
        let mut md = Metadata {
            import_conversion: m.metadata.import_conversion.as_ref().map(|report| crate::import_conversion::from_manifest(report, self.fetch)).transpose()?,
            xmp: m.metadata.xmp.as_deref().map(std::sync::Arc::from),
            exif: self.opt_blob(&m.metadata.exif)?,
            text: m.metadata.text.clone(),
            psd_resources: Vec::new(),
            psd_global_blocks: Vec::new(),
        };
        for (id, n, h) in &m.metadata.psd_resources {
            md.psd_resources.push((*id, n.clone(), self.fetch.blob(h)?));
        }
        for (s, k, h) in &m.metadata.psd_global_blocks {
            md.psd_global_blocks.push((key4(s)?, key4(k)?, self.fetch.blob(h)?));
        }
        let mut paths = Vec::with_capacity(m.paths.len());
        for p in &m.paths {
            paths.push(NamedPath { name: p.name.clone(), path: p.path.clone(), psd_raw: self.opt_blob(&p.psd_raw)? });
        }
        let mut patterns = Vec::with_capacity(m.patterns.len());
        for p in &m.patterns {
            // Sizes come from the file: a pattern with no tiles can claim any size, and renderers
            // allocate per pixel.
            let max = photocraft_doc::pattern::MAX_EDGE;
            if p.width == 0 || p.height == 0 {
                return Err(FormatError::corrupt(format!("pattern `{}` is {}×{} px", p.name, p.width, p.height)));
            }
            if p.width > max || p.height > max {
                return Err(FormatError::LimitExceeded(format!("pattern `{}` is {}×{} px (max {max} per side)", p.name, p.width, p.height)));
            }
            patterns.push(Pattern { id: p.id.clone(), name: p.name.clone(), width: p.width, height: p.height, surface: self.surface(&p.surface)? });
        }
        let layer_comps = m.layer_comps.iter().map(|c| self.comp(c)).collect::<Result<Vec<_>>>()?;
        let last_document_state = m.last_document_state.as_ref().map(|c| self.comp(c)).transpose()?;
        // Layer-based slices follow their layer through id remapping; a dangling one becomes a
        // user slice (its rect stays where it was).
        let mut slices = m.slices.clone();
        for sl in &mut slices.list {
            if let Some(l) = sl.layer {
                sl.layer = self.id_map.get(&l.0).copied();
                if sl.layer.is_none() && sl.origin == photocraft_doc::SliceOrigin::Layer {
                    sl.origin = photocraft_doc::SliceOrigin::User;
                }
            }
        }
        // Variable targets follow their layers through id remapping; a dangling one keeps a
        // non-colliding placeholder so it stays a missing-layer skip rather than driving an
        // unrelated layer (#4969). With preserved ids the map is the identity and defs stay as saved.
        let mut variables = m.variables.clone();
        if !self.preserve_ids {
            for vd in &mut variables.defs {
                vd.layer = self.id_map.get(&vd.layer.0).copied().unwrap_or(LayerId(u64::MAX - vd.layer.0.min(u64::MAX / 2)));
            }
        }
        let audio = if let Some(at) = &m.audio_timeline {
            let mut assets = std::collections::BTreeMap::new();
            for am in &at.assets {
                let blob = self.fetch.blob_bounded(&am.pcm_i16_le, photocraft_doc::MAX_AUDIO_PCM_BYTES)?;
                let id = photocraft_doc::AudioAssetId(am.id);
                let asset = photocraft_doc::AudioAsset::from_pcm_i16_le_bytes(id, am.name.clone(), am.sample_rate, am.channels, &blob)
                    .map_err(FormatError::corrupt)?;
                assets.insert(id, Arc::new(asset));
            }
            let mut tracks = at.tracks.clone();
            for track in &mut tracks {
                track.sanitize(&assets);
            }
            Some(photocraft_doc::AudioTimeline {
                assets,
                tracks,
                markers: at.markers.clone(),
                next_id: at.next_id.max(1),
            })
        } else if let Some(legacy) = &m.audio {
            // Legacy .pcraft audio blobs stored mono i16 PCM; migrate `Timeline.audio_offset` once to seconds.
            let blob = self.fetch.blob_bounded(&legacy.pcm_i16_le, photocraft_doc::MAX_AUDIO_PCM_BYTES)?;
            let asset_id = photocraft_doc::AudioAssetId::fresh();
            let asset = Arc::new(
                photocraft_doc::AudioAsset::from_pcm_i16_le_bytes(asset_id, legacy.name.clone(), legacy.sample_rate, 1, &blob)
                    .map_err(FormatError::corrupt)?,
            );
            let start_sec = m
                .timeline
                .as_ref()
                .map_or(0.0, |tl| f64::from(tl.audio_offset) / f64::from(tl.fps.max(1e-3)));
            let mut timeline = photocraft_doc::AudioTimeline::from_single_asset(asset, start_sec);
            if let Some(tr) = timeline.primary_track_mut() {
                tr.volume = if legacy.volume.is_finite() { legacy.volume.clamp(0.0, 2.0) } else { 1.0 };
                tr.mute = legacy.muted;
            }
            Some(timeline)
        } else {
            None
        };
        let mut timeline = m.timeline.clone();
        if let Some(tl) = &mut timeline {
            tl.clamp();
        }
        let cameras = if let Some(mut rig) = m.cameras.clone() {
            rig.normalize();
            Some(rig)
        } else if let Some(legacy_cam) = timeline.as_ref().and_then(|t| t.camera.as_ref()) {
            let mut rig = photocraft_doc::CameraRig::from_single(legacy_cam.clone());
            rig.normalize();
            Some(rig)
        } else {
            None
        };
        let id = if self.preserve_ids { DocId(m.id) } else { DocId::fresh() };
        let mut doc = Document {
            id,
            name: m.name.clone(),
            size: m.size,
            resolution_dpi: m.resolution_dpi,
            mode: m.mode,
            depth: m.depth,
            icc_profile: self.opt_blob(&m.icc_profile)?,
            layers,
            channels,
            guides: m.guides.clone(),
            ruler_origin: m.ruler_origin,
            selection: self.opt_surface(&m.selection)?,
            metadata: md,
            global_light: m.global_light,
            paths,
            work_path: m.work_path.clone(),
            clipping_path: m.clipping_path.clone(),
            quick_mask,
            quick_mask_unselected: m.quick_mask_unselected,
            patterns,
            color_table: m.color_table.clone(),
            duotone: m.duotone.clone(),
            variables,
            timeline,
            cameras,
            audio,
            file_encoding: m.file_encoding,
            layer_comps,
            last_applied_comp: m.last_applied_comp,
            last_document_state,
            measurement: m.measurement.clone(),
            notes: m.notes.clone(),
            text_styles: m.text_styles.clone(),
            slices,
        };
        doc.sync_legacy_timeline_camera();
        if missing_track_matte || doc.has_active_track_matte() || doc.has_matte_hidden_layers() {
            doc.prune_track_mattes();
        }
        Ok(doc)
    }

    fn channel(&mut self, c: &ChannelM) -> Result<AlphaChannel> {
        Ok(AlphaChannel { name: c.name.clone(), surface: self.surface(&c.surface)?, spot: c.spot, color: c.color, opacity: c.opacity, indicates: c.indicates })
    }
}

/// Advance the global id counter past `max` so ids loaded from a file never
/// collide with ids minted later in this process. Returns `false` if `max`
/// is implausibly far ahead (the caller then remaps ids instead).
pub(crate) fn reserve_ids_through(max: u64) -> bool {
    let probe = LayerId::fresh().0;
    if max < probe {
        return true;
    }
    if max - probe > 10_000_000 {
        return false;
    }
    photocraft_doc::ensure_ids_above(max);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unhex_rejects_leading_plus() {
        // `u8::from_str_radix` accepts a leading `+`; unhex must not (#1818).
        assert!(unhex("+5").is_err());
        assert!(unhex("ab+5").is_err());
        assert!(unhex("+5cd").is_err());
    }

    #[test]
    fn unhex_rejects_non_hex_characters() {
        assert!(unhex("zz").is_err());
        assert!(unhex(" 1").is_err());
        assert!(unhex("g0").is_err());
    }

    #[test]
    fn unhex_accepts_valid_hex() {
        assert_eq!(unhex("00").unwrap(), vec![0x00]);
        assert_eq!(unhex("ff").unwrap(), vec![0xff]);
        assert_eq!(unhex("0123456789abcdef").unwrap(), vec![0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef]);
        assert_eq!(unhex("FF").unwrap(), vec![0xff]);
    }

    #[test]
    fn unhex_rejects_odd_length() {
        assert!(unhex("0").is_err());
        assert!(unhex("abc").is_err());
    }

    #[test]
    fn audio_track_round_trips_as_binary_blob_in_pcraft() {
        let mut doc = Document::new("with-audio", photocraft_geom::Size::new(8, 8), photocraft_color::ColorMode::Rgb, SampleType::U8);
        doc.timeline = Some(photocraft_doc::Timeline::new(12, 24.0));
        let mut at = photocraft_doc::AudioTimeline::from_f32_samples("beep.wav", &vec![0.5f32; 48_000], 48_000, 1).expect("audio track");
        at.tracks[0].clips[0].volume_points = vec![
            photocraft_doc::VolumePoint { time_sec: 0.1, gain: 1.0 },
            photocraft_doc::VolumePoint { time_sec: 0.35, gain: 0.25 },
            photocraft_doc::VolumePoint { time_sec: 0.65, gain: 0.25 },
            photocraft_doc::VolumePoint { time_sec: 0.9, gain: 1.0 },
        ];
        doc.audio = Some(at);

        let bytes = crate::save_to_bytes(&doc, &crate::SaveOptions::default()).expect("save pcraft");
        let manifest = crate::read_manifest(&bytes).expect("read manifest");
        assert!(manifest.document.audio_timeline.is_some());
        assert!(manifest.document.audio.is_none());

        let loaded = crate::load_from_bytes(&bytes).expect("load pcraft");
        assert_eq!(loaded.audio, doc.audio);
        let loaded_pts = &loaded.audio.as_ref().unwrap().tracks[0].clips[0].volume_points;
        assert_eq!(loaded_pts.len(), 4);
        assert!((loaded_pts[1].gain - 0.25).abs() < 1e-6);

        // Legacy .pcraft clips missing `volumePoints` deserialize cleanly with empty volume_points.
        let legacy_clip_json = serde_json::json!({
            "id": 1,
            "assetId": 2,
            "timelineStartSec": 0.5,
            "sourceOffsetSec": 0.0,
            "durationSec": 1.0,
            "gain": 0.8,
            "fadeInSec": 0.0,
            "fadeOutSec": 0.0,
            "fadeCurve": "linear",
            "playbackRate": 1.0
        });
        let legacy_clip: photocraft_doc::AudioClip = serde_json::from_value(legacy_clip_json).expect("legacy clip");
        assert!(legacy_clip.volume_points.is_empty());
        assert!((legacy_clip.eval_gain_at(0.25) - 0.8).abs() < 1e-6);
    }

    #[test]
    fn pcraft_round_trips_timeline_camera_track() {
        let mut doc = Document::new("with-camera", photocraft_geom::Size::new(64, 48), photocraft_color::ColorMode::Rgb, SampleType::U8);
        let mut tl = photocraft_doc::Timeline::new(24, 24.0);
        let mut cam = photocraft_doc::CameraTrack::default();
        cam.set_key(photocraft_doc::CameraKey { frame: 0, x: -12.5, y: 8.0, zoom: 1.0, rotation: 0.0, interp: photocraft_doc::CameraInterp::Linear, ..Default::default() });
        cam.set_key(photocraft_doc::CameraKey { frame: 10, x: 24.0, y: -6.0, zoom: 1.75, rotation: 15.0, interp: photocraft_doc::CameraInterp::EaseInOut, ..Default::default() });
        tl.camera = Some(cam);
        doc.timeline = Some(tl);

        let bytes = crate::save_to_bytes(&doc, &crate::SaveOptions::default()).expect("save pcraft");
        let loaded = crate::load_from_bytes(&bytes).expect("load pcraft");
        assert_eq!(loaded.timeline, doc.timeline);
        assert!(loaded.cameras.is_some(), "legacy single camera migrates to Document.cameras");
    }

    #[test]
    fn pcraft_round_trips_multi_camera_rig_cuts_shake_blur_and_ignore_camera() {
        use photocraft_doc::{
            CameraAspectPreset, CameraInterp, CameraKey, CameraMotionBlur, CameraRig, HandheldPreset, HandheldShake, ImpactShake, Layer,
        };
        let mut doc = Document::new("multi-cam", photocraft_geom::Size::new(128, 72), photocraft_color::ColorMode::Rgb, SampleType::U8);
        let mut hud = Layer::raster("HUD", doc.pixel_format());
        hud.ignore_camera = true;
        doc.layers.push(hud);

        let tl = photocraft_doc::Timeline::new(30, 24.0);
        let mut rig = CameraRig::default();
        let cam_a = rig.add_camera(Some("Wide"), CameraAspectPreset::Widescreen16x9).unwrap().id;
        let cam_b = rig.add_camera(Some("Close"), CameraAspectPreset::Square1x1).unwrap().id;
        if let Some(a) = rig.camera_mut(cam_a) {
            a.set_key(CameraKey {
                frame: 0,
                x: 5.0,
                y: -3.0,
                zoom: 1.2,
                rotation: 10.0,
                interp: CameraInterp::Bezier { cp1: [0.2, 0.9], cp2: [0.8, 0.1] },
                ..Default::default()
            });
            a.handheld = HandheldShake { enabled: true, preset: HandheldPreset::Documentary, ..Default::default() };
            a.motion_blur = CameraMotionBlur { enabled: true, samples: 8, shutter_angle: 180.0 };
        }
        if let Some(b) = rig.camera_mut(cam_b) {
            b.impact_shakes.push(ImpactShake { id: 3, start_frame: 12, duration_frames: 6, intensity: 20.0, decay: 3.0, seed: 99 });
        }
        rig.cuts.add_cut(12, cam_b);
        rig.active_camera_id = Some(cam_a);
        doc.cameras = Some(rig);
        doc.timeline = Some(tl);
        doc.sync_legacy_timeline_camera();

        let bytes = crate::save_to_bytes(&doc, &crate::SaveOptions::default()).expect("save multi-cam");
        let loaded = crate::load_from_bytes(&bytes).expect("load multi-cam");
        assert_eq!(loaded.cameras, doc.cameras);
        assert!(loaded.layers[0].ignore_camera);
        assert_eq!(loaded.active_camera_at(12).unwrap().id, cam_b);
    }

    #[test]
    fn pcraft_round_trips_linked_sequence_without_expanding_frames() {
        use photocraft_doc::{Cel, CelId, Layer, LinkedSequence, VideoData};

        let mut doc = Document::new("linked-seq", photocraft_geom::Size::new(32, 32), photocraft_color::ColorMode::Rgb, SampleType::U8);
        let fmt = doc.pixel_format();
        let mut c0 = Cel::blank(fmt);
        let mut c1 = Cel::blank(fmt);
        c1.linked_index = Some(0);
        let mut c2 = Cel::blank(fmt);
        c2.linked_index = Some(1);
        c0.linked_index = None;

        let mut video = VideoData::from_cels(vec![c0, c1, c2], vec![CelId(1), CelId(2)], 24.0);
        video.linked = Some(Arc::new(LinkedSequence {
            base_dir: "D:/seq".into(),
            files: vec!["f001.png".into(), "f002.png".into()],
            center_align: true,
            scale: 0.5,
            transform: [1.0, 0.0, 0.0, 1.0, 12.0, -4.0],
        }));

        let mut layer = Layer::raster("Anim", fmt);
        layer.video = Some(video.clone());
        doc.layers.push(layer);

        let bytes = crate::save_to_bytes(&doc, &crate::SaveOptions::default()).expect("save linked sequence");
        let manifest = crate::read_manifest(&bytes).expect("read manifest");
        let vm = manifest.document.layers[0].video.as_ref().expect("video manifest");
        assert!(vm.frames.is_empty(), "linked video must not expand frames in manifest");
        assert!(vm.linked.is_some());

        let loaded = crate::load_from_bytes(&bytes).expect("load linked sequence");
        let loaded_v = loaded.layers[0].video.as_ref().expect("loaded video");
        assert_eq!(loaded_v, &video);
        assert_eq!(loaded_v.cels[1].linked_index, Some(0));
        assert_eq!(loaded_v.cels[2].linked_index, Some(1));
    }

    #[test]
    fn test_pcraft_roundtrip_multiplane_and_layer_depth() {
        use photocraft_doc::{
            CameraAspectPreset, CameraDepthKey, CameraDof, CameraHaze, CameraInterp, CameraMultiplane, CameraRig, Layer,
        };

        let mut doc = Document::new("multiplane-doc", photocraft_geom::Size::new(128, 72), photocraft_color::ColorMode::Rgb, SampleType::U8);
        let fmt = doc.pixel_format();
        let mut fg = Layer::raster("Foreground", fmt);
        fg.z_depth = -220.5;
        fg.maintain_size = false;
        let mut bg = Layer::raster("Background", fmt);
        bg.z_depth = 640.0;
        bg.maintain_size = true;
        doc.layers.push(fg);
        doc.layers.push(bg);

        let mut rig = CameraRig::default();
        let cam_id = rig.add_camera(Some("Main"), CameraAspectPreset::Widescreen16x9).expect("cam").id;
        if let Some(track) = rig.camera_mut(cam_id) {
            let mut mp = CameraMultiplane {
                enabled: true,
                focal_length_mm: 35.0,
                near_clip: 110.0,
                cam_z: 45.0,
                dof: CameraDof { enabled: true, focus_z: -100.0, focus_band: 40.0, aperture: 50.0, max_blur_radius: 18.0 },
                haze: CameraHaze { enabled: true, start_z: 150.0, end_z: 900.0, density: 0.45, color_rgb: [0.7, 0.8, 0.9] },
                depth_keys: Vec::new(),
                ..CameraMultiplane::default()
            };
            mp.set_depth_key(CameraDepthKey {
                frame: 0,
                cam_z: 0.0,
                focus_z: -100.0,
                interp: CameraInterp::EaseInOut,
                interp_cam_z: Some(CameraInterp::Linear),
                interp_focus_z: Some(CameraInterp::Hold),
            });
            mp.set_depth_key(CameraDepthKey {
                frame: 12,
                cam_z: 180.0,
                focus_z: 300.0,
                interp: CameraInterp::Linear,
                interp_cam_z: None,
                interp_focus_z: None,
            });
            track.multiplane = mp;
        }
        rig.active_camera_id = Some(cam_id);
        rig.normalize();
        doc.cameras = Some(rig);
        doc.timeline = Some(photocraft_doc::Timeline::new(24, 24.0));
        doc.sync_legacy_timeline_camera();

        let bytes = crate::save_to_bytes(&doc, &crate::SaveOptions::default()).expect("save multiplane pcraft");
        let manifest = crate::read_manifest(&bytes).expect("read manifest");
        let loaded = crate::load_from_bytes(&bytes).expect("load multiplane pcraft");

        assert_eq!(loaded.cameras, doc.cameras);
        assert_eq!(loaded.layers[0].z_depth, -220.5);
        assert!(!loaded.layers[0].maintain_size);
        assert_eq!(loaded.layers[1].z_depth, 640.0);
        assert!(loaded.layers[1].maintain_size);

        // Legacy LayerM JSON without `z_depth` and `maintain_size` must default to 0.0 and true.
        let mut legacy_val = serde_json::to_value(&manifest.document.layers[0]).expect("layer json");
        let obj = legacy_val.as_object_mut().expect("layer json object");
        obj.remove("z_depth");
        obj.remove("maintain_size");
        let legacy_layer: LayerM = serde_json::from_value(legacy_val).expect("deserialize legacy LayerM");
        assert_eq!(legacy_layer.z_depth, 0.0);
        assert!(legacy_layer.maintain_size);
    }

    #[test]
    fn pcraft_round_trips_layer_anim_fx_motion_mask_and_fx_enabled_override() {
        use photocraft_doc::{
            AnimFxCelShading, AnimFxDrift, AnimFxLightRays, AnimFxLineBoil, AnimFxMask, AnimFxTiming, AnimFxTurbulence, AnimFxWater, AnimFxWave, Cel,
            CelId, FrameOverride, LayerAnimFx, MotionAnchorMode, VideoData,
        };

        let mut doc = Document::new("anim-fx", photocraft_geom::Size::new(64, 64), photocraft_color::ColorMode::Rgb, SampleType::U8);
        doc.timeline = Some(photocraft_doc::Timeline::new(48, 24.0));
        let fmt = doc.pixel_format();
        let mut mask = AnimFxMask::full_motion();
        mask.surface.write_pixel(3, 60, &[0.0]);
        mask.surface.write_pixel(10, 61, &[0.5]);
        mask.invert = true;
        mask.feather_px = 6.5;
        let fx = LayerAnimFx {
            enabled: true,
            timing: AnimFxTiming {
                speed: 1.5,
                phase_offset: -0.25,
                seamless_loop: true,
                loop_frames: 36,
                start_frame: 2,
                end_frame: Some(40),
                fade_in_frames: 4,
                fade_out_frames: 6,
                step_frames: 2,
            },
            wave: AnimFxWave {
                enabled: true,
                amplitude_px: 14.0,
                wavelength_px: 220.0,
                frequency_hz: 0.9,
                angle_deg: 30.0,
                sway_bias: 0.4,
                anchor_mode: MotionAnchorMode::Bottom,
                anchor_softness: 0.8,
                sync_camera_wind: true,
                camera_wind_response: 1.75,
            },
            turbulence: AnimFxTurbulence { enabled: true, strength_px: 6.0, scale_px: 90.0, speed_hz: 0.3, octaves: 3, swirl_amount: -0.5, seed: 42 },
            light_rays: AnimFxLightRays {
                enabled: true,
                source_x: 0.2,
                source_y: -0.1,
                samples: 32,
                color_rgb: [0.9, 0.8, 0.6],
                occluder_strength: 0.8,
                occluder_invert: true,
                ..Default::default()
            },
            water: AnimFxWater { enabled: true, horizon_y: 0.55, wave_amplitude_px: 9.0, tint_rgb: [0.1, 0.3, 0.5], ..Default::default() },
            cel_shading: AnimFxCelShading {
                enabled: true,
                light_angle_deg: 240.0,
                shadow_width_px: 20.0,
                shadow_softness: 0.12,
                shadow_color_rgb: [0.25, 0.22, 0.48],
                shadow_opacity: 0.55,
                shadow_multiply: true,
                rim_enabled: true,
                rim_width_px: 6.5,
                rim_softness: 0.15,
                rim_intensity: 0.9,
                rim_color_rgb: [1.0, 0.92, 0.72],
                rim_additive: false,
                preserve_lineart: 0.9,
            },
            line_boil: AnimFxLineBoil { enabled: true, amplitude_px: 3.5, scale_px: 20.0, hold_frames: 3, loop_steps: 4, seed: 13 },
            drift: AnimFxDrift { enabled: true, speed_x_px_s: 95.0, speed_y_px_s: -25.0, wrap_x: true, wrap_y: true },
            motion_mask: Some(mask),
        };
        let mut layer = photocraft_doc::Layer::raster("Grass", fmt);
        layer.video = Some(VideoData::from_cels(vec![Cel::blank(fmt), Cel::blank(fmt)], vec![CelId(1); 4], 24.0));
        layer.video.as_mut().expect("video").overrides.set(2, FrameOverride { fx_enabled: Some(false), ..Default::default() });
        layer.anim_fx = Some(Box::new(fx));
        doc.layers.push(layer);

        let bytes = crate::save_to_bytes(&doc, &crate::SaveOptions::default()).expect("save anim fx");
        let manifest = crate::read_manifest(&bytes).expect("read manifest");
        let lm = &manifest.document.layers[0];
        let fm = lm.anim_fx.as_ref().expect("anim_fx in manifest");
        assert!(!fm.motion_mask.as_ref().expect("mask manifest").surface.tiles.is_empty(), "mask pixels go to the tile store");
        let json = serde_json::to_string(fm).expect("anim fx json");
        assert!(json.len() < 4096, "no pixels inlined in JSON");

        let loaded = crate::load_from_bytes(&bytes).expect("load anim fx");
        let l = &loaded.layers[0];
        assert_eq!(l.anim_fx, doc.layers[0].anim_fx, "every Anim FX field and mask pixel round-trips");
        let m = l.anim_fx.as_ref().and_then(|fx| fx.motion_mask.as_ref()).expect("loaded mask");
        assert_eq!(m.surface.pixel(3, 60), vec![0.0]);
        assert!((m.surface.pixel(10, 61)[0] - 0.5).abs() < 0.01);
        assert_eq!(m.surface.pixel(0, 0), vec![1.0]);
        let v = l.video.as_ref().expect("loaded video");
        assert_eq!(v.overrides.at(2).and_then(|o| o.fx_enabled), Some(false));
        assert!(!loaded.props_at(l, 2).fx_enabled);
        assert!(loaded.props_at(l, 1).fx_enabled);

        // Legacy LayerAnimFxM JSON without `cel_shading`, `line_boil`, or `drift` deserializes cleanly with defaults.
        let mut legacy_fx_val = serde_json::to_value(fm).expect("anim fx json value");
        let legacy_fx_obj = legacy_fx_val.as_object_mut().expect("anim fx json object");
        legacy_fx_obj.remove("cel_shading");
        legacy_fx_obj.remove("line_boil");
        legacy_fx_obj.remove("drift");
        if let Some(t) = legacy_fx_obj.get_mut("timing").and_then(serde_json::Value::as_object_mut) {
            t.remove("stepFrames");
        }
        if let Some(w) = legacy_fx_obj.get_mut("wave").and_then(serde_json::Value::as_object_mut) {
            w.remove("syncCameraWind");
            w.remove("cameraWindResponse");
        }
        if let Some(lr) = legacy_fx_obj.get_mut("light_rays").and_then(serde_json::Value::as_object_mut) {
            lr.remove("occluderLayer");
            lr.remove("occluderStrength");
            lr.remove("occluderInvert");
        }
        if let Some(mm) = legacy_fx_obj.get_mut("motion_mask").and_then(serde_json::Value::as_object_mut) {
            mm.remove("matte_layer");
            mm.remove("matte_pins_motion");
        }
        let legacy_fx: LayerAnimFxM = serde_json::from_value(legacy_fx_val).expect("deserialize legacy LayerAnimFxM");
        assert_eq!(legacy_fx.cel_shading, AnimFxCelShading::default());
        assert_eq!(legacy_fx.line_boil, AnimFxLineBoil::default());
        assert_eq!(legacy_fx.drift, AnimFxDrift::default());
        assert_eq!(legacy_fx.timing.step_frames, 1);
        assert!(!legacy_fx.wave.sync_camera_wind);
        assert_eq!(legacy_fx.wave.camera_wind_response, 1.0);
        assert_eq!(legacy_fx.light_rays.occluder_layer, None);
        assert_eq!(legacy_fx.light_rays.occluder_strength, 1.0);
        assert!(!legacy_fx.light_rays.occluder_invert);
        let legacy_mm = legacy_fx.motion_mask.as_ref().expect("legacy mask");
        assert_eq!(legacy_mm.matte_layer, None);
        assert!(legacy_mm.matte_pins_motion);

        // Legacy LayerM JSON without `anim_fx` loads as none.
        let mut legacy_val = serde_json::to_value(lm).expect("layer json");
        legacy_val.as_object_mut().expect("layer json object").remove("anim_fx");
        let legacy_layer: LayerM = serde_json::from_value(legacy_val).expect("deserialize legacy LayerM");
        assert!(legacy_layer.anim_fx.is_none());
        // Legacy FrameOverride JSON without `fxEnabled` loads as none.
        let legacy_override: FrameOverride = serde_json::from_str(r#"{"visible":false,"opacity":0.5}"#).expect("legacy override");
        assert_eq!(legacy_override.fx_enabled, None);
        assert_eq!(legacy_override.visible, Some(false));
        let fresh = serde_json::to_string(&FrameOverride { opacity: Some(0.5), ..Default::default() }).expect("override json");
        assert!(!fresh.contains("fxEnabled"), "an unset fx_enabled is not written");
    }

    #[test]
    fn pcraft_round_trips_layer_motion_and_loads_legacy_layer_without_anim_motion() {
        use photocraft_doc::{AnimChannelId, CameraInterp, LayerMotion, ScalarKey};

        let mut doc = Document::new("anim-motion", photocraft_geom::Size::new(64, 64), photocraft_color::ColorMode::Rgb, SampleType::U8);
        doc.timeline = Some(photocraft_doc::Timeline::new(24, 24.0));
        let fmt = doc.pixel_format();

        let mut motion = LayerMotion { enabled: true, pivot: Some([32.0, 24.5]), ..Default::default() };
        motion.set_key(
            AnimChannelId::PosX,
            ScalarKey { frame: 0, value: -15.0, interp: CameraInterp::Bezier { cp1: [0.2, 1.4], cp2: [0.8, 0.9] }, breakdown: false },
        );
        motion.set_key(AnimChannelId::PosX, ScalarKey { frame: 12, value: 45.0, interp: CameraInterp::EaseInOut, breakdown: true });
        motion.set_key(AnimChannelId::Rotation, ScalarKey { frame: 0, value: 0.0, interp: CameraInterp::Linear, breakdown: false });
        motion.set_key(AnimChannelId::Rotation, ScalarKey { frame: 12, value: 180.0, interp: CameraInterp::Hold, breakdown: false });
        motion.set_key(AnimChannelId::FxWaveAmplitude, ScalarKey { frame: 0, value: 6.0, interp: CameraInterp::Linear, breakdown: false });
        motion.set_key(AnimChannelId::FxWaveAmplitude, ScalarKey { frame: 12, value: 22.0, interp: CameraInterp::Linear, breakdown: false });

        let mut animated_layer = photocraft_doc::Layer::raster("Animated", fmt);
        animated_layer.anim_motion = Some(Box::new(motion));
        let mut empty_motion_layer = photocraft_doc::Layer::raster("EmptyMotion", fmt);
        empty_motion_layer.anim_motion = Some(Box::new(LayerMotion::default()));
        doc.layers.push(animated_layer);
        doc.layers.push(empty_motion_layer);

        let bytes = crate::save_to_bytes(&doc, &crate::SaveOptions::default()).expect("save anim motion");
        let manifest = crate::read_manifest(&bytes).expect("read manifest");

        assert!(manifest.document.layers[0].anim_motion.is_some());
        assert!(manifest.document.layers[1].anim_motion.is_none(), "empty LayerMotion must be omitted from manifest");
        let empty_json = serde_json::to_string(&manifest.document.layers[1]).expect("empty layer json");
        assert!(!empty_json.contains("anim_motion"), "omitted empty anim_motion must not appear in JSON");

        let loaded = crate::load_from_bytes(&bytes).expect("load anim motion");
        assert_eq!(loaded.layers[0].anim_motion, doc.layers[0].anim_motion, "LayerMotion round-trips identically");
        assert!(loaded.layers[1].anim_motion.is_none(), "empty LayerMotion reloads as None");

        // Legacy LayerM JSON missing `anim_motion` deserializes cleanly as None.
        let mut legacy_val = serde_json::to_value(&manifest.document.layers[0]).expect("layer json");
        legacy_val.as_object_mut().expect("layer json object").remove("anim_motion");
        let legacy_layer: LayerM = serde_json::from_value(legacy_val).expect("deserialize legacy LayerM");
        assert!(legacy_layer.anim_motion.is_none());
    }

    #[test]
    fn test_pcraft_roundtrip_camera_post_fx_and_legacy_default() {
        use photocraft_doc::{
            CameraAspectPreset, CameraBloom, CameraChromaticAberration, CameraFilmGrain, CameraLetterbox, CameraPostFx, CameraRig, CameraTrack,
            CameraVignette,
        };

        let mut doc = Document::new("postfx-doc", photocraft_geom::Size::new(128, 72), photocraft_color::ColorMode::Rgb, SampleType::U8);
        let mut rig = CameraRig::default();
        let cam_fx_id = rig.add_camera(Some("Styled"), CameraAspectPreset::Widescreen16x9).expect("cam fx").id;
        let cam_def_id = rig.add_camera(Some("DefaultCam"), CameraAspectPreset::MatchCanvas).expect("cam def").id;
        let custom_pf = CameraPostFx {
            enabled: true,
            bloom: CameraBloom {
                enabled: true,
                threshold: 0.66,
                soft_knee: 0.42,
                intensity: 1.15,
                radius_px: 32.0,
                tint_rgb: [1.0, 0.92, 0.84],
            },
            chromatic_aberration: CameraChromaticAberration { enabled: true, strength_px: 3.75, radial: false },
            vignette: CameraVignette {
                enabled: true,
                intensity: 0.52,
                roundness: 0.68,
                feather: 0.44,
                color_rgb: [0.05, 0.03, 0.08],
            },
            film_grain: CameraFilmGrain {
                enabled: true,
                amount: 0.22,
                size: 1.75,
                colored: true,
                animated: false,
                seed: 1337,
            },
            letterbox: CameraLetterbox {
                enabled: true,
                height_pct: 13.5,
                opacity: 0.95,
                color_rgb: [0.02, 0.02, 0.03],
            },
        };
        if let Some(track) = rig.camera_mut(cam_fx_id) {
            track.post_fx = custom_pf;
        }
        rig.active_camera_id = Some(cam_fx_id);
        doc.cameras = Some(rig);
        doc.timeline = Some(photocraft_doc::Timeline::new(24, 24.0));
        doc.sync_legacy_timeline_camera();

        let bytes = crate::save_to_bytes(&doc, &crate::SaveOptions::default()).expect("save postfx pcraft");
        let manifest = crate::read_manifest(&bytes).expect("read manifest");
        let loaded = crate::load_from_bytes(&bytes).expect("load postfx pcraft");

        assert_eq!(loaded.cameras, doc.cameras);
        let loaded_rig = loaded.cameras.as_ref().expect("loaded rig");
        assert_eq!(loaded_rig.camera(cam_fx_id).expect("fx cam").post_fx, custom_pf);
        assert_eq!(loaded_rig.camera(cam_def_id).expect("default cam").post_fx, CameraPostFx::default());

        // Default CameraTrack omits "postFx" from manifest JSON.
        let manifest_rig = manifest.document.cameras.as_ref().expect("manifest rig");
        let def_track_json = serde_json::to_string(manifest_rig.camera(cam_def_id).expect("manifest def cam")).expect("def cam json");
        assert!(!def_track_json.contains("postFx"), "default CameraTrack must omit postFx: {def_track_json}");

        // Legacy CameraTrack JSON missing "postFx" deserializes cleanly to CameraPostFx::default().
        let mut legacy_val = serde_json::to_value(manifest_rig.camera(cam_fx_id).expect("manifest fx cam")).expect("fx cam val");
        legacy_val.as_object_mut().expect("camera json object").remove("postFx");
        let legacy_track: CameraTrack = serde_json::from_value(legacy_val).expect("deserialize legacy CameraTrack");
        assert_eq!(legacy_track.post_fx, CameraPostFx::default());
    }

    #[test]
    fn test_pcraft_roundtrip_camera_particles_and_legacy_default() {
        use photocraft_doc::{CameraAspectPreset, CameraParticles, CameraRig, CameraTrack, ParticleKind};

        let mut doc = Document::new("particles-doc", photocraft_geom::Size::new(128, 72), photocraft_color::ColorMode::Rgb, SampleType::U8);
        let mut rig = CameraRig::default();
        let cam_pt_id = rig.add_camera(Some("Storm"), CameraAspectPreset::Widescreen16x9).expect("cam pt").id;
        let cam_def_id = rig.add_camera(Some("DefaultCam"), CameraAspectPreset::MatchCanvas).expect("cam def").id;
        let custom_pt = CameraParticles {
            enabled: true,
            kind: ParticleKind::Embers,
            count: 360,
            size_px: 7.25,
            opacity: 0.92,
            speed_px_s: -240.0,
            wind_px_s: 64.5,
            turbulence_px: 52.0,
            gust_strength: 0.4,
            swirl_strength: 0.25,
            z_min: -260.0,
            z_max: 420.0,
            color_rgb: [1.0, 0.86, 0.32],
            secondary_color_rgb: [1.0, 0.34, 0.06],
            additive: true,
            seed: 9001,
        };
        if let Some(track) = rig.camera_mut(cam_pt_id) {
            track.particles = custom_pt;
        }
        rig.active_camera_id = Some(cam_pt_id);
        doc.cameras = Some(rig);
        doc.timeline = Some(photocraft_doc::Timeline::new(24, 24.0));
        doc.sync_legacy_timeline_camera();

        let bytes = crate::save_to_bytes(&doc, &crate::SaveOptions::default()).expect("save particles pcraft");
        let manifest = crate::read_manifest(&bytes).expect("read manifest");
        let loaded = crate::load_from_bytes(&bytes).expect("load particles pcraft");

        assert_eq!(loaded.cameras, doc.cameras);
        let loaded_rig = loaded.cameras.as_ref().expect("loaded rig");
        assert_eq!(loaded_rig.camera(cam_pt_id).expect("pt cam").particles, custom_pt);
        assert_eq!(loaded_rig.camera(cam_def_id).expect("default cam").particles, CameraParticles::default());

        // Default CameraTrack omits "particles" from manifest JSON.
        let manifest_rig = manifest.document.cameras.as_ref().expect("manifest rig");
        let def_track_json = serde_json::to_string(manifest_rig.camera(cam_def_id).expect("manifest def cam")).expect("def cam json");
        assert!(!def_track_json.contains("particles"), "default CameraTrack must omit particles: {def_track_json}");

        // Legacy CameraTrack JSON missing "particles" deserializes cleanly to CameraParticles::default().
        let mut legacy_val = serde_json::to_value(manifest_rig.camera(cam_pt_id).expect("manifest pt cam")).expect("pt cam val");
        legacy_val.as_object_mut().expect("camera json object").remove("particles");
        let legacy_track: CameraTrack = serde_json::from_value(legacy_val).expect("deserialize legacy CameraTrack");
        assert_eq!(legacy_track.particles, CameraParticles::default());
    }

    #[test]
    fn pcraft_round_trips_layer_puppet_and_loads_legacy_layer_without_anim_puppet() {
        use photocraft_doc::puppet::{
            DEFAULT_PUPPET_JOINT_SOFTNESS, MAX_PUPPET_COORD_PX, MAX_PUPPET_ROTATION_DEG, PuppetPinTrack,
        };
        use photocraft_doc::{AnimPuppetDensity, AnimPuppetMode, CameraInterp, LayerPuppet, ScalarKey};

        let mut doc = Document::new("anim-puppet", photocraft_geom::Size::new(64, 64), photocraft_color::ColorMode::Rgb, SampleType::U8);
        doc.timeline = Some(photocraft_doc::Timeline::new(24, 24.0));
        let fmt = doc.pixel_format();

        let mut puppet = LayerPuppet {
            enabled: true,
            mode: AnimPuppetMode::Rigid,
            density: AnimPuppetDensity::More,
            expansion: 4.5,
            ..Default::default()
        };
        let p_root = puppet.add_pin([12.0, 32.0], Some("Shoulder".into())).expect("root pin");
        let p_mid = puppet.add_pin([32.0, 38.0], Some("Elbow".into())).expect("mid pin");
        let p_tip = puppet.add_pin([50.0, 32.0], Some("Hand".into())).expect("tip pin");
        if let Some(root) = puppet.pin_mut(p_root) {
            root.depth = -2;
            root.stiffness = 0.75;
            root.influence_radius = 42.5;
            root.joint_softness = 0.25;
            root.dx.set_key(
                ScalarKey { frame: 0, value: 0.0, interp: CameraInterp::Hold, breakdown: false },
                0.0,
                -MAX_PUPPET_COORD_PX,
                MAX_PUPPET_COORD_PX,
            );
        }
        if let Some(mid) = puppet.pin_mut(p_mid) {
            mid.parent_id = Some(p_root);
            mid.rigid_bone = true;
            mid.joint_softness = 0.75;
        }
        if let Some(tip) = puppet.pin_mut(p_tip) {
            tip.depth = 5;
            tip.fixed_rotate = true;
            tip.parent_id = Some(p_mid);
            tip.rigid_bone = true;
            tip.ik_enabled = true;
            tip.ik_flip_bend = true;
            tip.keep_world_angle = true;
            tip.dx.set_key(
                ScalarKey { frame: 0, value: 0.0, interp: CameraInterp::Bezier { cp1: [0.25, 1.2], cp2: [0.75, 0.9] }, breakdown: false },
                0.0,
                -MAX_PUPPET_COORD_PX,
                MAX_PUPPET_COORD_PX,
            );
            tip.dx.set_key(
                ScalarKey { frame: 10, value: 18.5, interp: CameraInterp::Linear, breakdown: true },
                0.0,
                -MAX_PUPPET_COORD_PX,
                MAX_PUPPET_COORD_PX,
            );
            tip.dy.set_key(
                ScalarKey { frame: 0, value: 0.0, interp: CameraInterp::Linear, breakdown: false },
                0.0,
                -MAX_PUPPET_COORD_PX,
                MAX_PUPPET_COORD_PX,
            );
            tip.dy.set_key(
                ScalarKey { frame: 10, value: -14.0, interp: CameraInterp::Hold, breakdown: false },
                0.0,
                -MAX_PUPPET_COORD_PX,
                MAX_PUPPET_COORD_PX,
            );
            tip.rotate.set_key(
                ScalarKey { frame: 0, value: 0.0, interp: CameraInterp::Linear, breakdown: false },
                0.0,
                -MAX_PUPPET_ROTATION_DEG,
                MAX_PUPPET_ROTATION_DEG,
            );
            tip.rotate.set_key(
                ScalarKey { frame: 10, value: 35.0, interp: CameraInterp::Hold, breakdown: false },
                0.0,
                -MAX_PUPPET_ROTATION_DEG,
                MAX_PUPPET_ROTATION_DEG,
            );
        }

        let mut puppet_layer = photocraft_doc::Layer::raster("Arm", fmt);
        puppet_layer.anim_puppet = Some(Box::new(puppet));
        let mut empty_puppet_layer = photocraft_doc::Layer::raster("EmptyPuppet", fmt);
        empty_puppet_layer.anim_puppet = Some(Box::new(LayerPuppet::default()));
        doc.layers.push(puppet_layer);
        doc.layers.push(empty_puppet_layer);

        let bytes = crate::save_to_bytes(&doc, &crate::SaveOptions::default()).expect("save anim puppet");
        let manifest = crate::read_manifest(&bytes).expect("read manifest");

        assert!(manifest.document.layers[0].anim_puppet.is_some());
        assert!(manifest.document.layers[1].anim_puppet.is_none(), "empty LayerPuppet must be omitted from manifest");
        let empty_json = serde_json::to_string(&manifest.document.layers[1]).expect("empty layer json");
        assert!(!empty_json.contains("anim_puppet"), "omitted empty anim_puppet must not appear in JSON");

        let loaded = crate::load_from_bytes(&bytes).expect("load anim puppet");
        assert_eq!(loaded.layers[0].anim_puppet, doc.layers[0].anim_puppet, "LayerPuppet round-trips identically");
        assert!(loaded.layers[1].anim_puppet.is_none(), "empty LayerPuppet reloads as None");

        // Legacy PuppetPinTrack JSON missing all new rig fields deserializes with safe defaults.
        let legacy_pin: PuppetPinTrack = serde_json::from_value(serde_json::json!({
            "id": 1,
            "name": "OldPin",
            "src": [10.0, 20.0]
        }))
        .expect("deserialize legacy PuppetPinTrack");
        assert_eq!(legacy_pin.parent_id, None);
        assert!(!legacy_pin.rigid_bone);
        assert!(!legacy_pin.ik_enabled);
        assert!(!legacy_pin.ik_flip_bend);
        assert!(!legacy_pin.keep_world_angle);
        assert_eq!(legacy_pin.stiffness, 0.0);

        // Legacy boolean `stiff: true` / `stiff: false` deserialize cleanly to 1.0 / 0.0.
        let legacy_stiff_true: PuppetPinTrack = serde_json::from_value(serde_json::json!({
            "id": 2,
            "name": "LegacyStiff",
            "src": [5.0, 6.0],
            "stiff": true
        }))
        .expect("deserialize legacy stiff: true");
        assert!((legacy_stiff_true.stiffness - 1.0).abs() < 1e-6);
        let legacy_stiff_false: PuppetPinTrack = serde_json::from_value(serde_json::json!({
            "id": 3,
            "name": "LegacySoft",
            "src": [5.0, 6.0],
            "stiff": false
        }))
        .expect("deserialize legacy stiff: false");
        assert_eq!(legacy_stiff_false.stiffness, 0.0);
        assert_eq!(legacy_pin.influence_radius, 0.0);
        assert!((legacy_pin.joint_softness - DEFAULT_PUPPET_JOINT_SOFTNESS).abs() < 1e-6);

        // Legacy LayerM JSON missing `anim_puppet` deserializes cleanly as None.
        let mut legacy_val = serde_json::to_value(&manifest.document.layers[0]).expect("layer json");
        legacy_val.as_object_mut().expect("layer json object").remove("anim_puppet");
        let legacy_layer: LayerM = serde_json::from_value(legacy_val).expect("deserialize legacy LayerM");
        assert!(legacy_layer.anim_puppet.is_none());
    }

    #[test]
    fn pcraft_remaps_anim_fx_matte_and_occluder_layer_ids_and_defaults_legacy() {
        use photocraft_doc::{AnimFxLightRays, AnimFxMask, AnimFxTiming, AnimFxWave, LayerAnimFx};

        let mut doc = Document::new("anim-fx-refs", photocraft_geom::Size::new(32, 32), photocraft_color::ColorMode::Rgb, SampleType::U8);
        let fmt = doc.pixel_format();
        let matte_layer = photocraft_doc::Layer::raster("Matte", fmt);
        let matte_id = matte_layer.id;
        let occ_layer = photocraft_doc::Layer::raster("Occluder", fmt);
        let occ_id = occ_layer.id;

        let mut fx_layer = photocraft_doc::Layer::raster("Hero", fmt);
        let mut mask = AnimFxMask::full_motion();
        mask.matte_layer = Some(matte_id);
        mask.matte_pins_motion = false;
        fx_layer.anim_fx = Some(Box::new(LayerAnimFx {
            enabled: true,
            timing: AnimFxTiming { step_frames: 3, ..Default::default() },
            wave: AnimFxWave { enabled: true, sync_camera_wind: true, camera_wind_response: 2.0, ..Default::default() },
            light_rays: AnimFxLightRays {
                enabled: true,
                occluder_layer: Some(occ_id),
                occluder_strength: 0.75,
                occluder_invert: true,
                ..Default::default()
            },
            motion_mask: Some(mask),
            ..Default::default()
        }));

        doc.layers.push(matte_layer);
        doc.layers.push(occ_layer);
        doc.layers.push(fx_layer);

        let bytes = crate::save_to_bytes(&doc, &crate::SaveOptions::default()).expect("save refs");
        let loaded_same = crate::load_from_bytes(&bytes).expect("load preserve ids");
        let same_fx = loaded_same.layers[2].anim_fx.as_deref().expect("fx");
        assert_eq!(same_fx.timing.step_frames, 3);
        assert!(same_fx.wave.sync_camera_wind);
        assert_eq!(same_fx.wave.camera_wind_response, 2.0);
        assert_eq!(same_fx.motion_mask.as_ref().expect("mask").matte_layer, Some(matte_id));
        assert!(!same_fx.motion_mask.as_ref().expect("mask").matte_pins_motion);
        assert_eq!(same_fx.light_rays.occluder_layer, Some(occ_id));
        assert_eq!(same_fx.light_rays.occluder_strength, 0.75);
        assert!(same_fx.light_rays.occluder_invert);

        // Reload with preserve_ids = false: matte_layer and occluder_layer remap to the fresh LayerIds.
        let remapped = crate::load_from_bytes_with(&bytes, &crate::LoadOptions { preserve_ids: false, ..Default::default() })
            .expect("load remapped ids");
        let new_matte_id = remapped.layers[0].id;
        let new_occ_id = remapped.layers[1].id;
        assert_ne!(new_matte_id, matte_id);
        assert_ne!(new_occ_id, occ_id);
        let remapped_fx = remapped.layers[2].anim_fx.as_deref().expect("remapped fx");
        assert_eq!(remapped_fx.motion_mask.as_ref().expect("mask").matte_layer, Some(new_matte_id));
        assert_eq!(remapped_fx.light_rays.occluder_layer, Some(new_occ_id));

        // Legacy JSON missing new fields deserializes with defaults.
        let manifest = crate::read_manifest(&bytes).expect("read manifest");
        let fm = manifest.document.layers[2].anim_fx.as_ref().expect("manifest fx");
        let mut val = serde_json::to_value(fm).expect("fx json");
        let obj = val.as_object_mut().expect("obj");
        obj.get_mut("timing").and_then(serde_json::Value::as_object_mut).expect("timing").remove("stepFrames");
        obj.get_mut("wave").and_then(serde_json::Value::as_object_mut).expect("wave").remove("syncCameraWind");
        obj.get_mut("light_rays").and_then(serde_json::Value::as_object_mut).expect("lr").remove("occluderLayer");
        obj.get_mut("motion_mask").and_then(serde_json::Value::as_object_mut).expect("mm").remove("matte_layer");
        let legacy: LayerAnimFxM = serde_json::from_value(val).expect("legacy fx");
        assert_eq!(legacy.timing.step_frames, 1);
        assert!(!legacy.wave.sync_camera_wind);
        assert_eq!(legacy.light_rays.occluder_layer, None);
        assert_eq!(legacy.motion_mask.expect("mm").matte_layer, None);
    }

    #[test]
    fn high_step_and_hold_values_up_to_500_roundtrip_in_pcraft() {
        use photocraft_color::{ColorMode, PixelFormat, SampleType};
        use photocraft_doc::{AnimFxLineBoil, AnimFxTiming, LayerAnimFx, Timeline};
        use photocraft_geom::Size;

        let mut doc = Document::new("high-step", Size::new(16, 16), ColorMode::Rgb, SampleType::U8);
        let mut tl = Timeline::new(24, 24.0);
        tl.step = 500;
        doc.timeline = Some(tl);
        let mut layer = photocraft_doc::Layer::raster("Hero", PixelFormat::RGBA8);
        layer.anim_fx = Some(Box::new(LayerAnimFx {
            enabled: true,
            timing: AnimFxTiming { step_frames: 300, ..Default::default() },
            line_boil: AnimFxLineBoil { enabled: true, hold_frames: 500, ..Default::default() },
            ..Default::default()
        }));
        doc.layers.push(layer);

        let bytes = crate::save_to_bytes(&doc, &crate::SaveOptions::default()).expect("save high step");
        let loaded = crate::load_from_bytes(&bytes).expect("load high step");
        assert_eq!(loaded.timeline.as_ref().expect("tl").step, 500);
        let fx = loaded.layers[0].anim_fx.as_deref().expect("fx");
        assert_eq!(fx.timing.step_frames, 300);
        assert_eq!(fx.line_boil.hold_frames, 500);
    }

    #[test]
    fn pcraft_round_trips_track_matte_and_loads_legacy_default() {
        use photocraft_color::{ColorMode, PixelFormat, SampleType};
        use photocraft_doc::{TrackMatte, TrackMatteMode};
        use photocraft_geom::Size;

        let mut doc = Document::new("track-matte-io", Size::new(32, 32), ColorMode::Rgb, SampleType::U8);
        let mut matte = Layer::raster("MatteSrc", PixelFormat::RGBA8);
        matte.matte_hidden = true;
        let matte_id = matte.id;
        let mut target = Layer::raster("Target", PixelFormat::RGBA8);
        target.track_matte = Some(TrackMatte { mode: TrackMatteMode::LumaInverted, source: matte_id, enabled: false });
        doc.layers.push(target);
        doc.layers.push(matte);

        let bytes = crate::save_to_bytes(&doc, &crate::SaveOptions::default()).expect("save track matte");
        let loaded_same = crate::load_from_bytes(&bytes).expect("load preserve ids");
        assert_eq!(
            loaded_same.layers[0].track_matte,
            Some(TrackMatte { mode: TrackMatteMode::LumaInverted, source: matte_id, enabled: false })
        );
        assert!(loaded_same.layers[1].matte_hidden);

        // Reload with remapped IDs: track_matte.source follows the new matte ID.
        let remapped = crate::load_from_bytes_with(&bytes, &crate::LoadOptions { preserve_ids: false, ..Default::default() })
            .expect("load remapped");
        let new_matte_id = remapped.layers[1].id;
        assert_ne!(new_matte_id, matte_id);
        let remapped_tm = remapped.layers[0].track_matte.expect("remapped track matte");
        assert_eq!(remapped_tm.source, new_matte_id);
        assert_eq!(remapped_tm.mode, TrackMatteMode::LumaInverted);
        assert!(!remapped_tm.enabled);
        assert!(remapped.layers[1].matte_hidden);

        // Legacy LayerM JSON without `track_matte` and `matte_hidden` loads as None / false.
        let manifest = crate::read_manifest(&bytes).expect("read manifest");
        let mut val = serde_json::to_value(&manifest.document.layers[0]).expect("layer json");
        let obj = val.as_object_mut().expect("obj");
        obj.remove("track_matte");
        obj.remove("matte_hidden");
        let legacy: LayerM = serde_json::from_value(val).expect("legacy layer");
        assert_eq!(legacy.track_matte, None);
        assert!(!legacy.matte_hidden);
    }

    #[test]
    fn pcraft_round_trips_spatial_handles_and_auto_orient_and_loads_legacy() {
        use photocraft_doc::motion::SpatialPathHandle;
        use photocraft_doc::{AnimChannelId, CameraInterp, LayerMotion, ScalarKey};

        let mut doc = Document::new("spatial-path-io", photocraft_geom::Size::new(64, 64), photocraft_color::ColorMode::Rgb, SampleType::U8);
        doc.timeline = Some(photocraft_doc::Timeline::new(24, 24.0));
        let fmt = doc.pixel_format();

        let mut motion = LayerMotion {
            enabled: true,
            auto_orient: true,
            auto_orient_offset_deg: -45.5,
            ..Default::default()
        };
        motion.set_key(AnimChannelId::PosX, ScalarKey { frame: 0, value: 0.0, interp: CameraInterp::Linear, breakdown: false });
        motion.set_key(AnimChannelId::PosY, ScalarKey { frame: 0, value: 0.0, interp: CameraInterp::Linear, breakdown: false });
        motion.set_key(AnimChannelId::PosX, ScalarKey { frame: 12, value: 120.0, interp: CameraInterp::EaseInOut, breakdown: false });
        motion.set_key(AnimChannelId::PosY, ScalarKey { frame: 12, value: 40.0, interp: CameraInterp::EaseInOut, breakdown: false });
        motion.spatial_handles.insert(0, SpatialPathHandle { in_tan: [0.0, 0.0], out_tan: [30.0, -50.0], broken: false });
        motion.spatial_handles.insert(12, SpatialPathHandle { in_tan: [-25.0, -35.0], out_tan: [15.0, 10.0], broken: true });

        let mut layer = Layer::raster("PathLayer", fmt);
        layer.anim_motion = Some(Box::new(motion));
        doc.layers.push(layer);

        let bytes = crate::save_to_bytes(&doc, &crate::SaveOptions::default()).expect("save spatial path");
        let loaded = crate::load_from_bytes(&bytes).expect("load spatial path");
        let lm = loaded.layers[0].anim_motion.as_deref().expect("loaded LayerMotion");
        assert!(lm.auto_orient);
        assert!((lm.auto_orient_offset_deg - (-45.5)).abs() < 1e-4);
        assert_eq!(lm.spatial_handles.len(), 2);
        assert_eq!(lm.spatial_handles.get(&0), Some(&SpatialPathHandle { in_tan: [0.0, 0.0], out_tan: [30.0, -50.0], broken: false }));
        assert_eq!(lm.spatial_handles.get(&12), Some(&SpatialPathHandle { in_tan: [-25.0, -35.0], out_tan: [15.0, 10.0], broken: true }));

        // Legacy LayerMotion JSON without spatialHandles / autoOrient / autoOrientOffsetDeg loads cleanly with defaults.
        let manifest = crate::read_manifest(&bytes).expect("read manifest");
        let mut m_val = serde_json::to_value(manifest.document.layers[0].anim_motion.as_ref().expect("manifest motion")).expect("motion json");
        let obj = m_val.as_object_mut().expect("motion json obj");
        obj.remove("spatialHandles");
        obj.remove("autoOrient");
        obj.remove("autoOrientOffsetDeg");
        let legacy: LayerMotion = serde_json::from_value(m_val).expect("deserialize legacy LayerMotion");
        assert!(!legacy.auto_orient);
        assert_eq!(legacy.auto_orient_offset_deg, 0.0);
        assert!(legacy.spatial_handles.is_empty());
        assert_eq!(legacy.position_key_frames(), [0, 12]);
    }

    #[test]
    fn video_live_loop_round_trips_and_legacy_defaults_off() {
        use photocraft_color::{ColorMode, PixelFormat, SampleType};
        use photocraft_doc::{Cel, CelId, VideoData, VideoLoop, VideoLoopAfterEnd, VideoLoopMode};
        use photocraft_geom::Size;

        let mut doc = Document::new("live-loop-io", Size::new(16, 16), ColorMode::Rgb, SampleType::U8);
        doc.timeline = Some(photocraft_doc::Timeline::new(12, 24.0));
        let fmt = PixelFormat::RGBA8;

        let mut looped_video = VideoData::from_cels(vec![Cel::blank(fmt)], vec![CelId::EMPTY; 12], 24.0);
        looped_video.live_loop = VideoLoop {
            mode: VideoLoopMode::PingPong,
            from: 1,
            to: 4,
            repeats: Some(3),
            start_offset: 2,
            after_end: VideoLoopAfterEnd::Blank,
        };
        let mut looped_layer = Layer::raster("Looped", fmt);
        looped_layer.video = Some(looped_video);

        let mut off_layer = Layer::raster("PlainVideo", fmt);
        off_layer.video = Some(VideoData::from_cels(vec![Cel::blank(fmt)], vec![CelId::EMPTY; 6], 24.0));

        doc.layers.push(looped_layer);
        doc.layers.push(off_layer);

        let bytes = crate::save_to_bytes(&doc, &crate::SaveOptions::default()).expect("save live loop");
        let manifest = crate::read_manifest(&bytes).expect("read manifest");

        let off_json = serde_json::to_string(manifest.document.layers[1].video.as_ref().expect("off video")).expect("off video json");
        assert!(!off_json.contains("live_loop"), "Off live_loop must be omitted from manifest JSON");

        let loaded = crate::load_from_bytes(&bytes).expect("load live loop");
        let lv = loaded.layers[0].video.as_ref().expect("loaded video");
        assert_eq!(
            lv.live_loop,
            VideoLoop {
                mode: VideoLoopMode::PingPong,
                from: 1,
                to: 4,
                repeats: Some(3),
                start_offset: 2,
                after_end: VideoLoopAfterEnd::Blank,
            }
        );
        assert_eq!(loaded.layers[1].video.as_ref().expect("plain").live_loop, VideoLoop::default());

        // Legacy VideoDataM JSON omitting `live_loop` deserializes cleanly as Off.
        let mut v_val = serde_json::to_value(manifest.document.layers[0].video.as_ref().expect("manifest video")).expect("video json");
        v_val.as_object_mut().expect("video obj").remove("live_loop");
        let legacy: crate::manifest::VideoDataM = serde_json::from_value(v_val).expect("deserialize legacy VideoDataM");
        assert_eq!(legacy.live_loop, VideoLoop::default());
        assert!(legacy.live_loop.is_off());
    }

    #[test]
    fn precomp_timing_round_trips_in_pcraft_and_legacy_defaults_none() {
        use photocraft_color::{ColorMode, SampleType};
        use photocraft_doc::{PreCompAfterEnd, PreCompTimeMode, PreCompTiming};
        use photocraft_geom::{Affine, Size};

        let mut doc = Document::new("precomp-io", Size::new(16, 16), ColorMode::Rgb, SampleType::U8);
        doc.timeline = Some(photocraft_doc::Timeline::new(24, 24.0));

        let mut pc_sm = SmartObject::new(
            SmartSource::Embedded { file_name: "walk.pcraft".into(), bytes: Arc::new(vec![1, 2, 3, 4]) },
            Affine::IDENTITY,
            None,
        );
        pc_sm.precomp = Some(PreCompTiming {
            mode: PreCompTimeMode::PingPong,
            start_offset: -3,
            speed: 1.5,
            hold_frame: 2,
            source_frames: 8,
            source_fps: 12.0,
            play_after_end: PreCompAfterEnd::Blank,
        });
        let plain_sm = SmartObject::new(
            SmartSource::Embedded { file_name: "still.pcraft".into(), bytes: Arc::new(vec![9, 8, 7]) },
            Affine::IDENTITY,
            None,
        );
        doc.layers.push(Layer::new("WalkPreComp", LayerContent::Smart(pc_sm)));
        doc.layers.push(Layer::new("PlainSmart", LayerContent::Smart(plain_sm)));

        let bytes = crate::save_to_bytes(&doc, &crate::SaveOptions::default()).expect("save precomp");
        let manifest = crate::read_manifest(&bytes).expect("read manifest");

        let plain_json = serde_json::to_string(&manifest.document.layers[1].content).expect("plain smart json");
        assert!(!plain_json.contains("precomp"), "static SmartObject must omit precomp field");

        let loaded = crate::load_from_bytes(&bytes).expect("load precomp");
        let LayerContent::Smart(loaded_pc) = &loaded.layers[0].content else { panic!("expected smart") };
        assert_eq!(
            loaded_pc.precomp,
            Some(PreCompTiming {
                mode: PreCompTimeMode::PingPong,
                start_offset: -3,
                speed: 1.5,
                hold_frame: 2,
                source_frames: 8,
                source_fps: 12.0,
                play_after_end: PreCompAfterEnd::Blank,
            })
        );
        let LayerContent::Smart(loaded_plain) = &loaded.layers[1].content else { panic!("expected plain smart") };
        assert_eq!(loaded_plain.precomp, None);

        // Legacy PreCompTiming JSON omitting `playAfterEnd` defaults to HoldLast.
        let mut legacy_pc_val = serde_json::to_value(loaded_pc.precomp.unwrap()).expect("precomp json");
        legacy_pc_val.as_object_mut().expect("precomp obj").remove("playAfterEnd");
        let legacy_pc: PreCompTiming = serde_json::from_value(legacy_pc_val).expect("deserialize legacy PreCompTiming");
        assert_eq!(legacy_pc.play_after_end, PreCompAfterEnd::HoldLast);

        // Legacy ContentM::Smart JSON omitting `precomp` deserializes cleanly as None.
        let mut sm_val = serde_json::to_value(&manifest.document.layers[0].content).expect("smart json");
        sm_val.as_object_mut().expect("smart obj").remove("precomp");
        let legacy: ContentM = serde_json::from_value(sm_val).expect("deserialize legacy ContentM::Smart");
        let ContentM::Smart { precomp, .. } = legacy else { panic!("expected Smart") };
        assert_eq!(precomp, None);
    }
}
