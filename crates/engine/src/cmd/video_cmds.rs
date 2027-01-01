//! Layer › Video Layers (and Rasterize › Video). A video layer holds a sequence of drawings
//! (`VideoData`) plus an exposure naming the drawing each frame shows; the layer's displayed raster
//! content is the drawing at the timeline playhead, kept in sync by [`sync`] after any edit or
//! navigation. Paint, fills and filters edit that displayed content, so [`store`] writes it back
//! into the drawing at the playhead before anything re-syncs. Headless and scriptable. `.pcraft`
//! saves every drawing and the exposure (crates/format `VideoDataM`).

use photocraft_doc::{Cel, CelKind, Document, Layer, LayerContent, Timeline, VideoData};
use photocraft_raster::Surface;
use serde_json::{Value, json};

use crate::commands::CommandSpec;
use crate::{EngineError, Result, Session};

/// Maximum dense RGBA staging pixels in one animated GIF frame.
const MAX_GIF_FRAME_PIXELS: u64 = 64 << 20;
/// The GIF format stores each side as 16 bits.
const MAX_GIF_SIDE: u64 = 65_535;

/// Reject a single GIF frame whose dimensions exceed GIF89a 16-bit bounds or per-frame pixel
/// limits. Streaming writes one frame at a time directly to disk, so total sequence size is not
/// capped by an in-memory staging ceiling.
pub(crate) fn check_gif_frame_limits(w: u64, h: u64) -> std::result::Result<(), String> {
    if w == 0 || h == 0 || w > MAX_GIF_SIDE || h > MAX_GIF_SIDE {
        return Err(format!("{w} × {h} is too large to render as an animated GIF (the GIF format allows 1..={MAX_GIF_SIDE} pixels per side)"));
    }
    if w.checked_mul(h).is_none_or(|p| p > MAX_GIF_FRAME_PIXELS) {
        return Err(format!("{w} × {h} is too large to render as an animated GIF (limit {MAX_GIF_FRAME_PIXELS} pixels per frame)"));
    }
    Ok(())
}

#[cfg(test)]
const MAX_GIF_STAGED_BYTES: u64 = MAX_FOOTAGE_BYTES;

#[cfg(test)]
pub(crate) fn check_gif_budget(w: u64, h: u64, frames: u64) -> std::result::Result<(), String> {
    check_gif_frame_limits(w, h)?;
    let per_frame = w * h + 768;
    if frames.checked_mul(per_frame).is_none_or(|total| total > MAX_GIF_STAGED_BYTES) {
        return Err(format!(
            "{frames} frames of {w} × {h} are too large to render as an animated GIF (limit {} MiB staged in total); shorten the timeline or reduce the canvas",
            MAX_GIF_STAGED_BYTES >> 20
        ));
    }
    Ok(())
}

/// One LZW-compressed GIF frame ready to write to a [`StreamingGifEncoder`].
pub(crate) struct EncodedGifFrame {
    palette: Vec<[u8; 3]>,
    bits: u8,
    transparent: Option<u8>,
    lzw: Vec<u8>,
}

impl EncodedGifFrame {
    pub(crate) fn approx_bytes(&self) -> usize {
        self.palette.len() * 3 + self.lzw.len() + 64
    }
}

/// Quantized indices and local palette compressed with GIF LZW so the caller can drop all raw
/// RGBA / index buffers before moving to the next frame.
pub(crate) fn encode_gif_frame_lzw(frame: photocraft_codecs::web::GifFrame, w: usize, h: usize) -> Result<EncodedGifFrame> {
    let expected = w.checked_mul(h).ok_or_else(|| EngineError::Other("GIF frame size overflow".into()))?;
    if frame.palette.is_empty()
        || frame.palette.len() > 256
        || frame.indices.len() != expected
        || frame.indices.iter().any(|&i| usize::from(i) >= frame.palette.len())
    {
        return Err(EngineError::Other("invalid GIF frame palette or index buffer".into()));
    }
    let bits = (1..=8u8).find(|b| (1usize << b) >= frame.palette.len()).unwrap_or(8);
    let lzw = photocraft_codecs::web::lzw_encode(&frame.indices, bits.max(2));
    Ok(EncodedGifFrame { palette: frame.palette, bits, transparent: frame.transparent, lzw })
}

/// Incremental GIF89a writer emitting one local-palette frame at a time straight to a sink.
pub(crate) struct StreamingGifEncoder<W: std::io::Write> {
    writer: W,
    width: u16,
    height: u16,
    frames_written: usize,
}

impl<W: std::io::Write> StreamingGifEncoder<W> {
    pub(crate) fn new(mut writer: W, width: u32, height: u32, loop_forever: bool) -> Result<Self> {
        check_gif_frame_limits(u64::from(width), u64::from(height)).map_err(EngineError::Other)?;
        let (w16, h16) = (width as u16, height as u16);
        let io_err = |e: std::io::Error| EngineError::Other(format!("write GIF header: {e}"));
        writer.write_all(b"GIF89a").map_err(io_err)?;
        writer.write_all(&w16.to_le_bytes()).map_err(io_err)?;
        writer.write_all(&h16.to_le_bytes()).map_err(io_err)?;
        // No global colour table; 8-bit colour resolution.
        writer.write_all(&[0x70, 0, 0]).map_err(io_err)?;
        if loop_forever {
            writer.write_all(&[0x21, 0xFF, 0x0B]).map_err(io_err)?;
            writer.write_all(b"NETSCAPE2.0").map_err(io_err)?;
            writer.write_all(&[0x03, 0x01, 0x00, 0x00, 0x00]).map_err(io_err)?;
        }
        Ok(Self { writer, width: w16, height: h16, frames_written: 0 })
    }

    pub(crate) fn write_encoded_frame(&mut self, frame: &EncodedGifFrame, delay_cs: u16) -> Result<()> {
        let io_err = |e: std::io::Error| EngineError::Other(format!("write GIF frame: {e}"));
        let packed = if frame.transparent.is_some() { 0x09 } else { 0x04 };
        self.writer.write_all(&[0x21, 0xF9, 0x04, packed]).map_err(io_err)?;
        self.writer.write_all(&delay_cs.to_le_bytes()).map_err(io_err)?;
        self.writer.write_all(&[frame.transparent.unwrap_or(0), 0]).map_err(io_err)?;
        self.writer.write_all(&[0x2C, 0, 0, 0, 0]).map_err(io_err)?;
        self.writer.write_all(&self.width.to_le_bytes()).map_err(io_err)?;
        self.writer.write_all(&self.height.to_le_bytes()).map_err(io_err)?;
        self.writer.write_all(&[0x80 | (frame.bits - 1)]).map_err(io_err)?;
        for i in 0..(1usize << frame.bits) {
            let rgb = frame.palette.get(i).copied().unwrap_or([0, 0, 0]);
            self.writer.write_all(&rgb).map_err(io_err)?;
        }
        self.writer.write_all(&[frame.bits.max(2)]).map_err(io_err)?;
        for chunk in frame.lzw.chunks(255) {
            self.writer.write_all(&[chunk.len() as u8]).map_err(io_err)?;
            self.writer.write_all(chunk).map_err(io_err)?;
        }
        self.writer.write_all(&[0]).map_err(io_err)?;
        self.frames_written += 1;
        Ok(())
    }

    pub(crate) fn finish(mut self) -> Result<W> {
        if self.frames_written == 0 {
            return Err(EngineError::Other("an animated GIF needs at least one frame".into()));
        }
        let io_err = |e: std::io::Error| EngineError::Other(format!("finish GIF: {e}"));
        self.writer.write_all(&[0x3B]).map_err(io_err)?;
        self.writer.flush().map_err(io_err)?;
        Ok(self.writer)
    }
}

/// Stream an animated GIF directly to `path` one frame at a time without buffering all frames.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn stream_gif_to_file<F>(path: &str, width: u32, height: u32, loop_forever: bool, emit: F) -> Result<()>
where
    F: FnOnce(&mut StreamingGifEncoder<std::io::BufWriter<std::fs::File>>) -> Result<()>,
{
    let out_path = std::path::Path::new(path);
    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| EngineError::Other(format!("mkdir `{}`: {e}", parent.display())))?;
    }
    let file = std::fs::File::create(out_path).map_err(|e| EngineError::Other(format!("create `{path}`: {e}")))?;
    let writer = std::io::BufWriter::with_capacity(64 * 1024, file);
    let mut enc = match StreamingGifEncoder::new(writer, width, height, loop_forever) {
        Ok(enc) => enc,
        Err(e) => {
            let _ = std::fs::remove_file(out_path);
            return Err(e);
        }
    };
    if let Err(e) = emit(&mut enc).and_then(|()| enc.finish().map(|_| ())) {
        let _ = std::fs::remove_file(out_path);
        return Err(e);
    }
    Ok(())
}

#[cfg(target_arch = "wasm32")]
pub(crate) fn stream_gif_to_file<F>(path: &str, width: u32, height: u32, loop_forever: bool, emit: F) -> Result<()>
where
    F: FnOnce(&mut StreamingGifEncoder<Vec<u8>>) -> Result<()>,
{
    let mut enc = StreamingGifEncoder::new(Vec::new(), width, height, loop_forever)?;
    emit(&mut enc)?;
    let bytes = enc.finish()?;
    crate::file_cmds::write_file(path, &bytes)
}

/// Resolves the surface shown at `frame` for `v`.
///
/// For linked cels (`cel.linked_index == Some(idx)` with `v.linked == Some(seq)`), looks up the
/// bounded LRU cache first; if missing and `blocking == true`, decodes synchronously at Full
/// quality (`divisor = 1`), otherwise requests an async Latest-Wins decode and returns `None`.
pub fn resolve_video_frame_surface(
    v: &VideoData,
    frame: usize,
    doc_size: photocraft_geom::Size,
    fmt: photocraft_color::PixelFormat,
    preview_divisor: u8,
    blocking: bool,
) -> Option<Surface> {
    resolve_video_frame_surface_srgb(
        v,
        frame,
        doc_size,
        fmt,
        preview_divisor,
        blocking,
        fmt.mode == photocraft_color::ColorMode::Rgb,
    )
}

pub(crate) fn resolve_video_frame_surface_srgb(
    v: &VideoData,
    frame: usize,
    doc_size: photocraft_geom::Size,
    fmt: photocraft_color::PixelFormat,
    preview_divisor: u8,
    blocking: bool,
    doc_is_srgb: bool,
) -> Option<Surface> {
    if v.is_empty() {
        return None;
    }
    let Some(at) = v.resolved_source_frame(frame) else {
        return v.cel(photocraft_doc::CelId::EMPTY).map(|c| c.surface.clone());
    };
    if !v.show_altered && v.original_frames.is_some() {
        return v.original_frames.as_ref().and_then(|f| f.get(at)).cloned();
    }
    let cid = v.cel_at(at)?;
    let cel = v.cel(cid)?;
    if let (Some(idx), Some(seq)) = (cel.linked_index, v.linked.as_ref()) {
        let target_fmt = photocraft_color::PixelFormat::new(fmt.mode, fmt.sample, true);
        let eff_div = if blocking { 1 } else { crate::linked_seq_cache::normalize_divisor(preview_divisor) };
        if let Some(hit) = crate::linked_seq_cache::lookup_cached(seq, idx, doc_size, target_fmt, eff_div) {
            return Some(hit);
        }
        if blocking {
            return crate::linked_seq_cache::resolve_linked_surface_with_quality_srgb(
                seq,
                idx,
                doc_size,
                target_fmt,
                1,
                true,
                doc_is_srgb,
            )
            .ok();
        }
        if !crate::linked_seq_cache::async_decode_suppressed() {
            crate::linked_seq_cache::request_frame_srgb(
                std::sync::Arc::clone(seq),
                idx,
                doc_size,
                target_fmt,
                eff_div,
                doc_is_srgb,
            );
        }
        return None;
    }
    Some(cel.surface.clone())
}

#[derive(Clone, Copy)]
struct SyncCtx {
    doc_id: u64,
    doc_size: photocraft_geom::Size,
    fmt: photocraft_color::PixelFormat,
    doc_is_srgb: bool,
    cur: usize,
    preview_divisor: u8,
    blocking: bool,
}

fn direct_reduced_active(doc: &Document) -> bool {
    crate::linked_seq_cache::preview_divisor() > 1
        && crate::linked_seq_cache::is_playback_active()
        && crate::linked_seq_cache::is_direct_reduced_allowed()
        && crate::linked_seq_cache::can_use_direct_reduced_playback(doc)
}

/// Set every video layer's displayed content to its frame at the playhead.
pub fn sync(doc: &mut Document) {
    let cur = doc.timeline.as_ref().map_or(0, |t| t.current);
    let div = crate::linked_seq_cache::preview_divisor();
    let doc_is_srgb = crate::linked_seq_cache::doc_is_srgb(doc);
    if direct_reduced_active(doc) {
        crate::linked_seq_cache::mark_direct_reduced_stale(doc.id.0);
        // Direct reduced-resolution playback composites from compact `ReducedLinkedFrame` cache
        // entries on the GPU without expanding to full-resolution tiled surfaces per frame.
        if !crate::linked_seq_cache::async_decode_suppressed() {
            let f = doc.pixel_format();
            let target_fmt = photocraft_color::PixelFormat::new(f.mode, f.sample, true);
            for l in &doc.layers {
                if !l.visible {
                    continue;
                }
                if let Some(v) = &l.video
                    && let Some(seq) = &v.linked
                    && !v.is_empty()
                    && let Some(at) = v.resolved_source_frame(cur)
                    && let Some(idx) = v.cel_at(at).and_then(|cid| v.cel(cid)).and_then(|c| c.linked_index)
                    && !crate::linked_seq_cache::is_cached(seq, idx, doc.size, target_fmt, div)
                {
                    crate::linked_seq_cache::request_frame_srgb(
                        std::sync::Arc::clone(seq),
                        idx,
                        doc.size,
                        target_fmt,
                        div,
                        doc_is_srgb,
                    );
                }
            }
        }
        crate::smart_cmds::sync_precomps_at_frame(doc, cur);
        return;
    }
    crate::linked_seq_cache::clear_direct_reduced_stale(doc.id.0);
    let ctx = SyncCtx {
        doc_id: doc.id.0,
        doc_size: doc.size,
        fmt: doc.pixel_format(),
        doc_is_srgb,
        cur,
        preview_divisor: div,
        blocking: false,
    };
    sync_layers(&mut doc.layers, ctx);
    crate::smart_cmds::sync_precomps_at_frame(doc, cur);
}

/// Synchronous full-quality sync used by export and rendering pipelines.
pub(crate) fn sync_blocking(doc: &mut Document) {
    crate::linked_seq_cache::clear_direct_reduced_stale(doc.id.0);
    let cur = doc.timeline.as_ref().map_or(0, |t| t.current);
    let ctx = SyncCtx {
        doc_id: doc.id.0,
        doc_size: doc.size,
        fmt: doc.pixel_format(),
        doc_is_srgb: crate::linked_seq_cache::doc_is_srgb(doc),
        cur,
        preview_divisor: 1,
        blocking: true,
    };
    sync_layers(&mut doc.layers, ctx);
    crate::smart_cmds::sync_precomps_at_frame(doc, cur);
}

/// Immediately resolves and syncs one linked video layer at `cur` (blocking at current preview divisor).
pub(crate) fn sync_layer_linked_now(
    doc_id: u64,
    l: &mut Layer,
    cur: usize,
    doc_size: photocraft_geom::Size,
    fmt: photocraft_color::PixelFormat,
    doc_is_srgb: bool,
) {
    let Some(v) = &l.video else { return };
    if v.is_empty() {
        return;
    }
    let resolved = match v.resolved_source_frame(cur) {
        None => v.cel(photocraft_doc::CelId::EMPTY).map(|c| c.surface.clone()),
        Some(at) => {
            let Some(cid) = v.cel_at(at) else { return };
            let Some(cel) = v.cel(cid) else { return };
            if let (Some(idx), Some(seq)) = (cel.linked_index, v.linked.as_ref()) {
                let target_fmt = photocraft_color::PixelFormat::new(fmt.mode, fmt.sample, true);
                let div = crate::linked_seq_cache::preview_divisor();
                crate::linked_seq_cache::resolve_linked_surface_srgb(seq, idx, doc_size, target_fmt, div, doc_is_srgb).ok()
            } else {
                Some(cel.surface.clone())
            }
        }
    };
    if let Some(surf) = resolved
        && let LayerContent::Raster(s) = &mut l.content
    {
        if v.linked.is_some() {
            crate::linked_seq_cache::note_layer_synced(doc_id, l.id.0, &surf);
        }
        *s = surf;
    }
}

/// Resolves any linked video layers in `doc` at `frame` with `blocking = true` and `Full` quality.
#[allow(dead_code)]
pub(crate) fn resolve_linked_layers_at_blocking(doc: &mut Document, frame: usize) {
    fn walk(
        layers: &mut [Layer],
        frame: usize,
        doc_size: photocraft_geom::Size,
        fmt: photocraft_color::PixelFormat,
        doc_is_srgb: bool,
        depth: usize,
    ) {
        if depth > photocraft_doc::MAX_GROUP_DEPTH {
            return;
        }
        for l in layers.iter_mut() {
            if let Some(v) = &l.video
                && v.linked.is_some()
                && !v.is_empty()
            {
                if let Some(at) = v.resolved_source_frame(frame) {
                    let is_linked_cel = v.cel_at(at).and_then(|cid| v.cel(cid)).is_some_and(|c| c.linked_index.is_some());
                    if is_linked_cel
                        && let Some(surf) = resolve_video_frame_surface_srgb(v, frame, doc_size, fmt, 1, true, doc_is_srgb)
                        && let LayerContent::Raster(s) = &mut l.content
                    {
                        *s = surf;
                    }
                } else if let Some(blank) = v.cel(photocraft_doc::CelId::EMPTY)
                    && let LayerContent::Raster(s) = &mut l.content
                {
                    *s = blank.surface.clone();
                }
            }
            if let Some(ch) = l.children_mut() {
                walk(ch, frame, doc_size, fmt, doc_is_srgb, depth + 1);
            }
        }
    }
    let doc_size = doc.size;
    let fmt = doc.pixel_format();
    let doc_is_srgb = crate::linked_seq_cache::doc_is_srgb(doc);
    walk(&mut doc.layers, frame, doc_size, fmt, doc_is_srgb, 0);
}

#[derive(Clone, Copy)]
struct ExportResolveCtx {
    frame: usize,
    doc_size: photocraft_geom::Size,
    target_fmt: photocraft_color::PixelFormat,
    divisor: u8,
    high_quality: bool,
    doc_is_srgb: bool,
}

#[cfg(not(target_arch = "wasm32"))]
fn resolve_layer_linked_for_export_with<F>(l: &mut Layer, ctx: ExportResolveCtx, read_bytes: &F)
where
    F: Fn(&std::path::Path) -> Result<Vec<u8>>,
{
    let Some(v) = &l.video else { return };
    let Some(seq) = &v.linked else { return };
    if v.is_empty() {
        return;
    }
    let Some(at) = v.resolved_source_frame(ctx.frame) else {
        if let Some(blank) = v.cel(photocraft_doc::CelId::EMPTY)
            && let LayerContent::Raster(s) = &mut l.content
        {
            *s = blank.surface.clone();
        }
        return;
    };
    let resolved = if !v.show_altered && v.original_frames.is_some() {
        v.original_frames.as_ref().and_then(|f| f.get(at)).cloned()
    } else {
        let Some(idx) = v.cel_at(at).and_then(|cid| v.cel(cid)).and_then(|c| c.linked_index) else {
            return;
        };
        let opts = crate::linked_seq_cache::ExportSurfaceOpts {
            doc_size: ctx.doc_size,
            target_fmt: ctx.target_fmt,
            preview_divisor: ctx.divisor,
            high_quality: ctx.high_quality,
            doc_is_srgb: ctx.doc_is_srgb,
        };
        crate::linked_seq_cache::resolve_linked_surface_for_export_with(seq, idx, opts, read_bytes).ok()
    };
    if let Some(surf) = resolved
        && let LayerContent::Raster(s) = &mut l.content
    {
        *s = surf;
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn resolve_linked_layers_for_export_walk_with<F>(layers: &mut [Layer], ctx: ExportResolveCtx, depth: usize, read_bytes: &F)
where
    F: Fn(&std::path::Path) -> Result<Vec<u8>>,
{
    if depth > photocraft_doc::MAX_GROUP_DEPTH {
        return;
    }
    for l in layers.iter_mut() {
        if !l.visible {
            continue;
        }
        resolve_layer_linked_for_export_with(l, ctx, read_bytes);
        if let Some(ch) = l.children_mut() {
            resolve_linked_layers_for_export_walk_with(ch, ctx, depth + 1, read_bytes);
        }
    }
}

/// Like [`resolve_linked_layers_for_export`], reading encoded bytes through `read_bytes` so
/// Playblast can reuse files prefetched asynchronously by `LinkedFilePrefetcher`.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn resolve_linked_layers_for_export_with_reader<F>(
    doc: &mut Document,
    frame: usize,
    divisor: u8,
    high_quality: bool,
    read_bytes: &F,
) where
    F: Fn(&std::path::Path) -> Result<Vec<u8>>,
{
    let f = doc.pixel_format();
    let ctx = ExportResolveCtx {
        frame,
        doc_size: doc.size,
        target_fmt: photocraft_color::PixelFormat::new(f.mode, f.sample, true),
        divisor: crate::linked_seq_cache::normalize_divisor(divisor),
        high_quality,
        doc_is_srgb: crate::linked_seq_cache::doc_is_srgb(doc),
    };
    resolve_linked_layers_for_export_walk_with(&mut doc.layers, ctx, 0, read_bytes);
}

#[cfg(target_arch = "wasm32")]
fn resolve_layer_linked_for_export(l: &mut Layer, ctx: ExportResolveCtx) {
    let Some(v) = &l.video else { return };
    let Some(seq) = &v.linked else { return };
    if v.is_empty() {
        return;
    }
    let Some(at) = v.resolved_source_frame(ctx.frame) else {
        if let Some(blank) = v.cel(photocraft_doc::CelId::EMPTY)
            && let LayerContent::Raster(s) = &mut l.content
        {
            *s = blank.surface.clone();
        }
        return;
    };
    let resolved = if !v.show_altered && v.original_frames.is_some() {
        v.original_frames.as_ref().and_then(|f| f.get(at)).cloned()
    } else {
        let Some(idx) = v.cel_at(at).and_then(|cid| v.cel(cid)).and_then(|c| c.linked_index) else {
            return;
        };
        crate::linked_seq_cache::resolve_linked_surface_for_export(
            seq,
            idx,
            ctx.doc_size,
            ctx.target_fmt,
            ctx.divisor,
            ctx.high_quality,
        )
        .ok()
    };
    if let Some(surf) = resolved
        && let LayerContent::Raster(s) = &mut l.content
    {
        *s = surf;
    }
}

#[cfg(target_arch = "wasm32")]
fn resolve_linked_layers_for_export_walk(layers: &mut [Layer], ctx: ExportResolveCtx, depth: usize) {
    if depth > photocraft_doc::MAX_GROUP_DEPTH {
        return;
    }
    for l in layers.iter_mut() {
        if !l.visible {
            continue;
        }
        resolve_layer_linked_for_export(l, ctx);
        if let Some(ch) = l.children_mut() {
            resolve_linked_layers_for_export_walk(ch, ctx, depth + 1);
        }
    }
}

/// Resolves visible linked video layers in `doc` at `frame` for export/Playblast, skipping hidden
/// layers and groups and avoiding eviction of the live playback cache.
pub(crate) fn resolve_linked_layers_for_export(doc: &mut Document, frame: usize, divisor: u8, high_quality: bool) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        resolve_linked_layers_for_export_with_reader(doc, frame, divisor, high_quality, &|path| {
            crate::allocation::read_file_within(path, crate::animation_sequence_cmds::MAX_SINGLE_FILE_BYTES)
                .map_err(|e| EngineError::Other(format!("read `{}`: {e}", path.display())))
        });
    }
    #[cfg(target_arch = "wasm32")]
    {
        let f = doc.pixel_format();
        let ctx = ExportResolveCtx {
            frame,
            doc_size: doc.size,
            target_fmt: photocraft_color::PixelFormat::new(f.mode, f.sample, true),
            divisor: crate::linked_seq_cache::normalize_divisor(divisor),
            high_quality,
            doc_is_srgb: crate::linked_seq_cache::doc_is_srgb(doc),
        };
        resolve_linked_layers_for_export_walk(&mut doc.layers, ctx, 0);
    }
}

/// Returns `true` if any visible layer in `doc` holds a `LinkedSequence` whose current cel is
/// not yet present in the linked-frame cache.
pub fn has_uncached_current_linked_frame(doc: &Document) -> bool {
    let cur = doc.timeline.as_ref().map_or(0, |t| t.current);
    let div = crate::linked_seq_cache::preview_divisor();
    let f = doc.pixel_format();
    let target_fmt = photocraft_color::PixelFormat::new(f.mode, f.sample, true);
    fn walk(
        layers: &[Layer],
        cur: usize,
        doc_size: photocraft_geom::Size,
        target_fmt: photocraft_color::PixelFormat,
        div: u8,
        depth: usize,
    ) -> bool {
        if depth > photocraft_doc::MAX_GROUP_DEPTH {
            return false;
        }
        for l in layers {
            if !l.visible {
                continue;
            }
            if let Some(v) = &l.video
                && let Some(seq) = &v.linked
                && !v.is_empty()
                && let Some(at) = v.resolved_source_frame(cur)
                && let Some(idx) = v.cel_at(at).and_then(|cid| v.cel(cid)).and_then(|c| c.linked_index)
                && !crate::linked_seq_cache::is_cached(seq, idx, doc_size, target_fmt, div)
            {
                return true;
            }
            if let Some(ch) = l.children()
                && walk(ch, cur, doc_size, target_fmt, div, depth + 1)
            {
                return true;
            }
        }
        false
    }
    walk(&doc.layers, cur, doc.size, target_fmt, div, 0)
}

/// Returns `true` when every visible layer holding a `LinkedSequence` at `frame` is already
/// displaying a raster surface whose tile identity matches the cached surface for `(frame, div)`
/// (or, during direct reduced-resolution playback, has its reduced frame cached for GPU compositing).
pub fn all_visible_linked_layers_synced(doc: &Document, frame: usize) -> bool {
    #[derive(Clone, Copy)]
    struct SyncCheckCtx {
        frame: usize,
        doc_size: photocraft_geom::Size,
        target_fmt: photocraft_color::PixelFormat,
        div: u8,
        direct_reduced: bool,
    }
    fn walk(layers: &[Layer], ctx: SyncCheckCtx, depth: usize) -> bool {
        if depth > photocraft_doc::MAX_GROUP_DEPTH {
            return true;
        }
        for l in layers {
            if !l.visible {
                continue;
            }
            if let Some(v) = &l.video
                && let Some(seq) = &v.linked
                && !v.is_empty()
                && let Some(at) = v.resolved_source_frame(ctx.frame)
                && let Some(idx) = v.cel_at(at).and_then(|cid| v.cel(cid)).and_then(|cel| cel.linked_index)
            {
                let matched = if ctx.direct_reduced {
                    crate::linked_seq_cache::is_cached(seq, idx, ctx.doc_size, ctx.target_fmt, ctx.div)
                } else {
                    matches!(&l.content, LayerContent::Raster(shown)
                        if crate::linked_seq_cache::cached_surface_matches(seq, idx, ctx.doc_size, ctx.target_fmt, ctx.div, shown))
                };
                if !matched {
                    return false;
                }
            }
            if let Some(ch) = l.children()
                && !walk(ch, ctx, depth + 1)
            {
                return false;
            }
        }
        true
    }
    let div = crate::linked_seq_cache::preview_divisor();
    let f = doc.pixel_format();
    let target_fmt = photocraft_color::PixelFormat::new(f.mode, f.sample, true);
    let direct_reduced = direct_reduced_active(doc);
    walk(&doc.layers, SyncCheckCtx { frame, doc_size: doc.size, target_fmt, div, direct_reduced }, 0)
}

fn layer_tree_needs_linked_sync(
    l: &Layer,
    cur: usize,
    doc_size: photocraft_geom::Size,
    target_fmt: photocraft_color::PixelFormat,
    div: u8,
    depth: usize,
) -> bool {
    if depth > photocraft_doc::MAX_GROUP_DEPTH {
        return false;
    }
    if let (Some(v), LayerContent::Raster(shown)) = (&l.video, &l.content)
        && let Some(seq) = &v.linked
        && !v.is_empty()
        && let Some(at) = v.resolved_source_frame(cur)
        && let Some(idx) = v.cel_at(at).and_then(|cid| v.cel(cid)).and_then(|c| c.linked_index)
    {
        match crate::linked_seq_cache::lookup_cached(seq, idx, doc_size, target_fmt, div) {
            Some(cached) if same_surface_tiles(shown, &cached) => {}
            _ => return true,
        }
    }
    if let Some(ch) = l.children() {
        return ch.iter().any(|c| layer_tree_needs_linked_sync(c, cur, doc_size, target_fmt, div, depth + 1));
    }
    false
}

fn sync_target_subtree_linked_now(
    doc_id: u64,
    l: &mut Layer,
    cur: usize,
    doc_size: photocraft_geom::Size,
    fmt: photocraft_color::PixelFormat,
    doc_is_srgb: bool,
    depth: usize,
) {
    if depth > photocraft_doc::MAX_GROUP_DEPTH {
        return;
    }
    sync_layer_linked_now(doc_id, l, cur, doc_size, fmt, doc_is_srgb);
    if let Some(ch) = l.children_mut() {
        for c in ch.iter_mut() {
            sync_target_subtree_linked_now(doc_id, c, cur, doc_size, fmt, doc_is_srgb, depth + 1);
        }
    }
}

/// Synchronously resolves and syncs only the current frame of linked video layers in `ids`
/// before opening Free Transform so the bounding box and preview match the active frame.
pub fn sync_linked_targets_now(s: &mut Session, ids: &[photocraft_doc::LayerId]) -> bool {
    let div = crate::linked_seq_cache::preview_divisor();
    let needs_sync = s.active().is_some_and(|st| {
        let cur = st.doc.timeline.as_ref().map_or(0, |t| t.current);
        let f = st.doc.pixel_format();
        let target_fmt = photocraft_color::PixelFormat::new(f.mode, f.sample, true);
        ids.iter().any(|id| {
            st.doc
                .layer(*id)
                .is_some_and(|l| layer_tree_needs_linked_sync(l, cur, st.doc.size, target_fmt, div, 0))
        })
    });
    if !needs_sync {
        return false;
    }
    let Some(st) = s.active_mut() else {
        return false;
    };
    let before = st.doc.clone();
    let mut doc = (*before).clone();
    let doc_id = doc.id.0;
    let doc_size = doc.size;
    let fmt = doc.pixel_format();
    let doc_is_srgb = crate::linked_seq_cache::doc_is_srgb(&doc);
    let cur = doc.timeline.as_ref().map_or(0, |t| t.current);
    for &id in ids {
        if let Some(l) = doc.layer_mut(id) {
            sync_target_subtree_linked_now(doc_id, l, cur, doc_size, fmt, doc_is_srgb, 0);
        }
    }
    st.doc = std::sync::Arc::new(doc);
    st.bump_non_edit_revision();
    st.last_damage = crate::layer_multi_cmds::step_damage(&before, &st.doc);
    true
}

/// Returns `true` if any layer in `doc` holds a `LinkedSequence`.
pub fn doc_has_linked_video(doc: &Document) -> bool {
    fn walk(layers: &[Layer], depth: usize) -> bool {
        if depth > photocraft_doc::MAX_GROUP_DEPTH {
            return false;
        }
        for l in layers {
            if l.video.as_ref().is_some_and(|v| v.linked.is_some()) {
                return true;
            }
            if let Some(ch) = l.children()
                && walk(ch, depth + 1)
            {
                return true;
            }
        }
        false
    }
    walk(&doc.layers, 0)
}

fn has_ready_linked_update(layers: &[Layer], cur: usize, doc_size: photocraft_geom::Size, fmt: photocraft_color::PixelFormat, div: u8) -> bool {
    let target_fmt = photocraft_color::PixelFormat::new(fmt.mode, fmt.sample, true);
    for l in layers {
        if let (Some(v), LayerContent::Raster(shown)) = (&l.video, &l.content)
            && !v.is_empty()
            && let Some(seq) = &v.linked
            && let Some(at) = v.resolved_source_frame(cur)
            && let Some(idx) = v.cel_at(at).and_then(|cid| v.cel(cid)).and_then(|c| c.linked_index)
            && crate::linked_seq_cache::is_cached(seq, idx, doc_size, target_fmt, div)
            && !crate::linked_seq_cache::cached_surface_matches(seq, idx, doc_size, target_fmt, div, shown)
        {
            return true;
        }
        if let Some(ch) = l.children()
            && has_ready_linked_update(ch, cur, doc_size, fmt, div)
        {
            return true;
        }
    }
    false
}

fn scratch_placeholder_doc() -> std::sync::Arc<Document> {
    static PLACEHOLDER: std::sync::OnceLock<std::sync::Arc<Document>> = std::sync::OnceLock::new();
    std::sync::Arc::clone(PLACEHOLDER.get_or_init(|| {
        std::sync::Arc::new(Document::new(
            "",
            photocraft_geom::Size::new(1, 1),
            photocraft_color::ColorMode::Rgb,
            photocraft_color::SampleType::U8,
        ))
    }))
}

/// Takes ownership of a uniquely-held `Arc<Document>` without cloning `Document` (or its
/// `VideoData` vectors), swapping a shared 1x1 placeholder into `slot` temporarily.
/// Succeeds even when `Weak<Document>` observers exist, dropping their strong count to 0 so
/// re-wrapping in `Arc::new(doc)` cannot alias stale weak caches.
pub(crate) fn take_unique_doc(slot: &mut std::sync::Arc<Document>) -> Option<Document> {
    if std::sync::Arc::strong_count(slot) != 1 {
        return None;
    }
    let owned = std::mem::replace(slot, scratch_placeholder_doc());
    match std::sync::Arc::try_unwrap(owned) {
        Ok(doc) => Some(doc),
        Err(arc) => {
            *slot = arc;
            None
        }
    }
}

/// Refreshes displayed content for linked layers whose async decoded frame is now cached, without adding a history step.
pub fn refresh_ready_linked_frames(s: &mut Session) -> bool {
    let div = crate::linked_seq_cache::preview_divisor();
    if s.active().is_some_and(|st| direct_reduced_active(&st.doc)) {
        return false;
    }
    let needs_update = s.active().is_some_and(|st| {
        let cur = st.doc.timeline.as_ref().map_or(0, |t| t.current);
        has_ready_linked_update(&st.doc.layers, cur, st.doc.size, st.doc.pixel_format(), div)
    });
    if !needs_update {
        return false;
    }
    let Some(st) = s.active_mut() else {
        return false;
    };
    if let Some(mut doc) = take_unique_doc(&mut st.doc) {
        sync(&mut doc);
        st.doc = std::sync::Arc::new(doc);
        st.bump_non_edit_revision();
        st.last_damage = None;
        return true;
    }
    let before = st.doc.clone();
    let mut doc = (*before).clone();
    sync(&mut doc);
    st.doc = std::sync::Arc::new(doc);
    st.bump_non_edit_revision();
    st.last_damage = crate::layer_multi_cmds::step_damage(&before, &st.doc);
    true
}

/// Re-syncs the active document's linked layers after a preview quality change (no history step).
pub fn resync_linked_after_quality_change(s: &mut Session) {
    let Some(st) = s.active_mut() else { return };
    if !doc_has_linked_video(&st.doc) {
        return;
    }
    if let Some(mut doc) = take_unique_doc(&mut st.doc) {
        store(&mut doc);
        sync(&mut doc);
        st.doc = std::sync::Arc::new(doc);
        st.bump_non_edit_revision();
        st.last_damage = None;
        return;
    }
    let before = st.doc.clone();
    let mut doc = (*before).clone();
    store(&mut doc);
    sync(&mut doc);
    st.doc = std::sync::Arc::new(doc);
    st.bump_non_edit_revision();
    st.last_damage = crate::layer_multi_cmds::step_damage(&before, &st.doc);
}

fn sync_layers(layers: &mut [Layer], ctx: SyncCtx) {
    for l in layers.iter_mut() {
        if let Some(v) = l.video.as_ref()
            && let Some(surf) = resolve_video_frame_surface_srgb(
                v,
                ctx.cur,
                ctx.doc_size,
                ctx.fmt,
                ctx.preview_divisor,
                ctx.blocking,
                ctx.doc_is_srgb,
            )
            && let LayerContent::Raster(s) = &mut l.content
        {
            if v.linked.is_some() {
                crate::linked_seq_cache::note_layer_synced(ctx.doc_id, l.id.0, &surf);
            }
            *s = surf;
        }
        if let Some(ch) = l.children_mut() {
            sync_layers(ch, ctx);
        }
    }
}

/// Keep edits made to every video layer's displayed content (paint, fills, filters) by writing it
/// back into its drawing at the playhead. Call before moving the playhead or re-syncing.
///
/// A frame showing the shared blank drawing forks a drawing of its own first, so painting one
/// empty frame never paints every empty frame.
pub fn store(doc: &mut Document) {
    store_with(doc, false);
}

/// Like [`store`], optionally splitting a held cel from the playhead forward when its pixels
/// actually changed and `auto_unlink_held` is enabled (`[A, A, A]` at frame 1 -> `[A, B, B]`).
pub fn store_with(doc: &mut Document, auto_unlink_held: bool) {
    store_with_opts(doc, auto_unlink_held, false);
}

#[derive(Clone, Copy)]
struct StoreCtx {
    doc_id: u64,
    doc_size: photocraft_geom::Size,
    target_fmt: photocraft_color::PixelFormat,
    cur: usize,
    auto_unlink_held: bool,
    auto_classify: bool,
}

/// Like [`store_with`], optionally auto-classifying newly forked cels as Key / Breakdown /
/// In-Between based on neighboring drawn cels.
pub fn store_with_opts(doc: &mut Document, auto_unlink_held: bool, auto_classify: bool) {
    let cur = doc.timeline.as_ref().map_or(0, |t| t.current);
    let f = doc.pixel_format();
    let ctx = StoreCtx {
        doc_id: doc.id.0,
        doc_size: doc.size,
        target_fmt: photocraft_color::PixelFormat::new(f.mode, f.sample, true),
        cur,
        auto_unlink_held,
        auto_classify,
    };
    store_layers(&mut doc.layers, ctx);
}

/// Infers Key / Breakdown / In-Between for a new cel at `frame` from neighboring drawn cels.
pub(crate) fn infer_cel_kind(v: &VideoData, frame: usize) -> CelKind {
    let before = (0..frame).rev().find_map(|f| {
        v.cel_at(f).filter(|c| !c.is_empty()).and_then(|c| v.cel(c)).map(|cel| cel.kind)
    });
    let after = ((frame + 1)..v.len()).find_map(|f| {
        v.cel_at(f).filter(|c| !c.is_empty()).and_then(|c| v.cel(c)).map(|cel| cel.kind)
    });
    match (before, after) {
        (Some(CelKind::Key), Some(CelKind::Key)) => CelKind::Breakdown,
        (Some(_), Some(_)) => CelKind::InBetween,
        _ => CelKind::Key,
    }
}

/// A copy of `doc` as a save, autosave or export should write it: paint made on a video layer's
/// displayed frame is first stored into its drawing at the playhead. The live document is not
/// touched, so saving never adds or eats a history step (plan X2/R9). Clones share pixel tiles,
/// so this costs the layer tree, not the image.
pub fn snapshot_for_write(doc: &Document) -> Document {
    let mut copy = doc.clone();
    store(&mut copy);
    copy
}

fn store_layers(layers: &mut [Layer], ctx: StoreCtx) {
    // Skip stale pre-playback surfaces on all video layers while direct reduced playback skipped `sync_layers`.
    let stale_direct_reduced = crate::linked_seq_cache::is_direct_reduced_stale(ctx.doc_id);
    if stale_direct_reduced {
        return;
    }
    for l in layers.iter_mut() {
        if let (Some(v), LayerContent::Raster(s)) = (&mut l.video, &l.content) {
            // When showing the original, the layer's displayed surface is a preview,
            // not an edit to write over the altered frame (#3060).
            if (v.show_altered || v.original_frames.is_none())
                && let Some(at) = v.resolved_source_frame(ctx.cur)
            {
                store_layer_frame(v, l.id.0, at, s, ctx);
            }
        }
        if let Some(ch) = l.children_mut() {
            store_layers(ch, ctx);
        }
    }
}

fn is_linked_surface_unchanged(v: &VideoData, layer_id: u64, idx: u32, surface: &Surface, ctx: StoreCtx) -> bool {
    if surface.content_bounds().is_empty() {
        return true;
    }
    if crate::linked_seq_cache::is_unmodified_synced_surface(ctx.doc_id, layer_id, surface) {
        return true;
    }
    let Some(seq) = v.linked.as_ref() else {
        return false;
    };
    let div = crate::linked_seq_cache::preview_divisor();
    if let Some(cached) = crate::linked_seq_cache::lookup_cached(seq, idx, ctx.doc_size, ctx.target_fmt, div)
        && same_surface_tiles(surface, &cached)
    {
        return true;
    }
    if div != 1
        && let Some(full) = crate::linked_seq_cache::lookup_cached(seq, idx, ctx.doc_size, ctx.target_fmt, 1)
        && same_surface_tiles(surface, &full)
    {
        return true;
    }
    false
}

fn store_layer_frame(v: &mut VideoData, layer_id: u64, frame: usize, surface: &Surface, ctx: StoreCtx) {
    if v.linked.is_some() && crate::linked_seq_cache::is_unmodified_synced_surface(ctx.doc_id, layer_id, surface) {
        return;
    }
    let Some(id) = v.cel_at(frame) else { return };
    if let Some(cel) = v.cel(id)
        && let Some(idx) = cel.linked_index
        && is_linked_surface_unchanged(v, layer_id, idx, surface, ctx)
    {
        return;
    }
    if set_frame_surface_with_opts(v, frame, surface.clone(), ctx.auto_unlink_held, ctx.auto_classify) {
        crate::linked_seq_cache::clear_layer_synced(ctx.doc_id, layer_id);
    }
}

fn same_surface_tiles(a: &Surface, b: &Surface) -> bool {
    a.format() == b.format()
        && a.default_bytes() == b.default_bytes()
        && a.tile_count() == b.tile_count()
        && a.tiles().zip(b.tiles()).all(|((ca, ta), (cb, tb))| ca == cb && std::sync::Arc::ptr_eq(ta, tb))
}

/// Write `surface` into the drawing shown at `frame`, forking the shared blank drawing when the
/// slot is empty so no other empty frame is painted.
pub(crate) fn set_frame_surface(v: &mut VideoData, frame: usize, surface: Surface) {
    set_frame_surface_with(v, frame, surface, false);
}

pub(crate) fn set_frame_surface_with(v: &mut VideoData, frame: usize, surface: Surface, auto_unlink_held: bool) {
    set_frame_surface_with_opts(v, frame, surface, auto_unlink_held, false);
}

pub(crate) fn set_frame_surface_with_opts(v: &mut VideoData, frame: usize, surface: Surface, auto_unlink_held: bool, auto_classify: bool) -> bool {
    let Some(id) = v.cel_at(frame) else { return false };
    if v.cel(id).is_some_and(|c| c.linked_index.is_none() && same_surface_tiles(&surface, &c.surface)) {
        return false;
    }
    if id.is_empty() {
        // Writing a still-blank surface changes nothing: keep the shared blank cel instead of
        // forking one per empty frame the playhead visits. Painting the frame forks it below.
        if surface.content_bounds().is_empty() {
            return false;
        }
        let format = surface.format();
        let mut cel = Cel::blank(format);
        if auto_classify {
            cel.kind = infer_cel_kind(v, frame);
        }
        let fork = v.push_cel(cel);
        if let Some(slot) = v.exposure.get_mut(frame) {
            *slot = fork;
        }
    } else if auto_unlink_held && frame > 0 && v.cel_at(frame - 1) == Some(id) {
        let _ = v.split_hold_at(frame);
    }
    if let Some(new_id) = v.cel_at(frame)
        && let Some(cel) = v.cel_mut(new_id)
    {
        cel.surface = surface;
        // Copy-on-Write: once the artist modifies a linked frame, detach only this cel.
        cel.linked_index = None;
    }
    v.touch();
    true
}

/// Pad any shorter video layer in `doc` with empty cels up to `target_len`, so extending one
/// layer's timeline does not freeze other layers' last drawing on newly added frames.
pub(crate) fn sync_other_video_lengths(doc: &mut Document, target_len: usize) {
    let target = target_len.min(photocraft_doc::video::MAX_FRAMES);
    if target == 0 {
        return;
    }
    let format = doc.pixel_format();
    fn walk(layers: &mut [Layer], target: usize, format: photocraft_color::PixelFormat, depth: usize) {
        if depth > photocraft_doc::MAX_GROUP_DEPTH {
            return;
        }
        for l in layers.iter_mut() {
            if let Some(v) = &mut l.video
                && v.len() < target
            {
                v.resize(target, format);
            }
            if let Some(ch) = l.children_mut() {
                walk(ch, target, format, depth + 1);
            }
        }
    }
    walk(&mut doc.layers, target, format, 0);
}

/// Longest video layer frame count across `doc` (0 when there are no video layers).
pub(crate) fn max_video_len(doc: &Document) -> usize {
    fn walk(layers: &[Layer], depth: usize) -> usize {
        if depth > photocraft_doc::MAX_GROUP_DEPTH {
            return 0;
        }
        let mut best = 0usize;
        for l in layers {
            if let Some(v) = &l.video {
                best = best.max(v.len());
            }
            if let Some(ch) = l.children() {
                best = best.max(walk(ch, depth + 1));
            }
        }
        best
    }
    walk(&doc.layers, 0)
}

/// Grow or shrink every video layer's frame count to `frames`, so a scene's length is the length
/// of the layers that draw in it: a scene of 48 frames has 48 frames to draw on, and a shorter
/// one drops the frames past its end (the drawings nothing shows any more are freed).
pub fn resize_layers(doc: &mut Document, frames: usize, format: photocraft_color::PixelFormat) {
    fn walk(layers: &mut [Layer], frames: usize, format: photocraft_color::PixelFormat) {
        for l in layers.iter_mut() {
            if let Some(v) = &mut l.video {
                v.resize(frames, format);
            }
            if let Some(ch) = l.children_mut() {
                walk(ch, frames, format);
            }
        }
    }
    walk(&mut doc.layers, frames, format);
}

pub(crate) type FrameTarget = (photocraft_doc::LayerId, std::collections::BTreeSet<usize>);
pub(crate) type FrameTargetList = Vec<FrameTarget>;

pub(crate) fn parse_frame_targets(cmd: &str, p: &Value) -> Result<Option<FrameTargetList>> {
    let Some(val) = p.get("frameTargets") else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    let arr = val
        .as_array()
        .ok_or_else(|| EngineError::BadParams { cmd: cmd.into(), msg: "`frameTargets` must be an array of {layer, frames}".into() })?;
    let mut order: Vec<photocraft_doc::LayerId> = Vec::new();
    let mut map: std::collections::HashMap<photocraft_doc::LayerId, std::collections::BTreeSet<usize>> = std::collections::HashMap::new();
    let mut total_frames = 0usize;
    for entry in arr {
        let lid = entry
            .get("layer")
            .and_then(Value::as_u64)
            .map(photocraft_doc::LayerId)
            .ok_or_else(|| EngineError::BadParams { cmd: cmd.into(), msg: "every entry in `frameTargets` needs numeric `layer`".into() })?;
        let frames_arr = entry
            .get("frames")
            .and_then(Value::as_array)
            .ok_or_else(|| EngineError::BadParams { cmd: cmd.into(), msg: "every entry in `frameTargets` needs `frames` array".into() })?;
        total_frames = total_frames.saturating_add(frames_arr.len());
        if total_frames > photocraft_doc::video::MAX_FRAMES {
            return Err(EngineError::BadParams {
                cmd: cmd.into(),
                msg: format!("too many frames in `frameTargets` (max {})", photocraft_doc::video::MAX_FRAMES),
            });
        }
        let set = map.entry(lid).or_insert_with(|| {
            order.push(lid);
            std::collections::BTreeSet::new()
        });
        for fv in frames_arr {
            let f = fv
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .filter(|&n| n < photocraft_doc::video::MAX_FRAMES)
                .ok_or_else(|| EngineError::BadParams { cmd: cmd.into(), msg: format!("invalid frame index {fv} in `frameTargets`") })?;
            set.insert(f);
        }
    }
    let out: Vec<_> = order
        .into_iter()
        .filter_map(|lid| map.remove(&lid).filter(|s| !s.is_empty()).map(|s| (lid, s)))
        .collect();
    Ok((!out.is_empty()).then_some(out))
}

fn collect_outside_shared_cels(
    v: &VideoData,
    selected_frames: &std::collections::BTreeSet<usize>,
    unique_in: &std::collections::HashSet<photocraft_doc::CelId>,
) -> Vec<photocraft_doc::CelId> {
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for (f, &cid) in v.exposure.iter().enumerate() {
        if !selected_frames.contains(&f) && !cid.is_empty() && unique_in.contains(&cid) && seen.insert(cid) {
            out.push(cid);
        }
    }
    out
}

fn fork_shared_cels_in_selection(v: &mut VideoData, in_sel: &[usize], shared: Vec<photocraft_doc::CelId>) {
    if shared.is_empty() {
        return;
    }
    let mut remap = std::collections::HashMap::with_capacity(shared.len());
    for old_cid in shared {
        if let Some(cloned) = v.cel(old_cid).cloned() {
            remap.insert(old_cid, v.push_cel(cloned));
        }
    }
    for &f in in_sel {
        if let Some(&new_cid) = remap.get(&v.exposure[f]) {
            v.exposure[f] = new_cid;
        }
    }
}

/// Auto-unlinks any `CelId` referenced both inside `selected_frames` and outside it, optionally
/// creating blank cels for empty selected slots, and returns the deduplicated `CelId`s in
/// `selected_frames`.
pub(crate) fn unlink_selected_cels(
    v: &mut VideoData,
    selected_frames: &std::collections::BTreeSet<usize>,
    create_missing_blanks: bool,
    fmt: photocraft_color::PixelFormat,
) -> Vec<photocraft_doc::CelId> {
    let in_sel: Vec<usize> = selected_frames.iter().copied().filter(|&f| f < v.len()).collect();
    if in_sel.is_empty() {
        return Vec::new();
    }
    if create_missing_blanks {
        for &f in &in_sel {
            if v.exposure[f].is_empty() {
                let mut blank = Cel::blank(fmt);
                blank.kind = infer_cel_kind(v, f);
                let cid = v.push_cel(blank);
                v.exposure[f] = cid;
            }
        }
    }

    let mut unique_in = std::collections::HashSet::with_capacity(in_sel.len());
    for &f in &in_sel {
        let cid = v.exposure[f];
        if !cid.is_empty() {
            unique_in.insert(cid);
        }
    }
    if unique_in.is_empty() {
        return Vec::new();
    }

    let outside_shared = collect_outside_shared_cels(v, selected_frames, &unique_in);
    fork_shared_cels_in_selection(v, &in_sel, outside_shared);

    let mut final_seen = std::collections::HashSet::with_capacity(unique_in.len());
    let mut final_cels = Vec::with_capacity(unique_in.len());
    for &f in &in_sel {
        let cid = v.exposure[f];
        if !cid.is_empty() && final_seen.insert(cid) {
            final_cels.push(cid);
        }
    }
    final_cels
}

/// Replace a track's drawings with `frames`, keeping its frame rate and the overrides that still
/// land inside the new length.
fn set_frames(v: &mut VideoData, frames: Vec<Surface>) {
    let fresh = VideoData::new(frames, v.fps);
    v.cels = fresh.cels;
    v.exposure = fresh.exposure;
    let len = v.exposure.len();
    v.overrides.frames.retain(|frame, _| (*frame as usize) < len);
    v.touch();
}

/// The active layer, if it's a video layer.
fn active_video(s: &Session) -> std::result::Result<(), String> {
    let st = s.active().ok_or("no document")?;
    match st.active_layer.and_then(|id| st.doc.layer(id)) {
        Some(l) if l.video.is_some() => Ok(()),
        _ => Err("select a video layer".into()),
    }
}

fn has_doc(s: &Session) -> std::result::Result<(), String> {
    s.active().map(|_| ()).ok_or_else(|| "no document".into())
}

/// Grow the timeline to at least `frames` frames (never shrink it). Only a work area that reached
/// the old end follows the new end; a narrowed one stays where the user put it (#4170).
pub(crate) fn grow_duration(t: &mut Timeline, frames: usize) {
    let old = t.duration;
    t.duration = t.duration.max(frames.max(1));
    if t.work_end >= old {
        t.work_end = t.duration;
    }
    t.clamp();
}

/// Edit the active video layer's [`VideoData`] at the playhead, then re-sync the displayed frame.
fn edit_video(s: &mut Session, label: &str, f: impl FnOnce(&mut VideoData, usize) -> Result<()>) -> Result<Value> {
    let count = s.edit(label, |doc, active| {
        store(doc);
        let cur = doc.timeline.as_ref().map_or(0, |t| t.current);
        let id = active.ok_or(EngineError::NoDocument)?;
        let l = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        let v = l.video.as_mut().ok_or_else(|| EngineError::BadParams { cmd: label.into(), msg: "the active layer is not a video layer".into() })?;
        f(v, cur)?;
        let n = v.len();
        if let Some(t) = &mut doc.timeline {
            grow_duration(t, n);
        }
        sync(doc);
        Ok(n)
    })?;
    Ok(json!({"frames": count}))
}

fn blank_of(fmt: photocraft_color::PixelFormat) -> Surface {
    Surface::new(fmt)
}

/// Both the altered and original footage stacks must have room for an added frame.
fn check_frame_growth(frames: usize, original_frames: Option<usize>) -> Result<()> {
    let limit = crate::timeline_cmds::MAX_DURATION;
    if frames.max(original_frames.unwrap_or(0)) >= limit {
        return Err(EngineError::Other(format!("a video layer is limited to {limit} frames")));
    }
    Ok(())
}

fn new_blank(s: &mut Session, _p: &Value) -> Result<Value> {
    let id = s.edit("New Blank Video Layer", |doc, active| {
        store(doc);
        let fmt = doc.pixel_format();
        if doc.timeline.is_none() {
            doc.timeline = Some(Timeline::new(1, 30.0));
        }
        let fps = doc.timeline.as_ref().map_or(30.0, |t| t.fps);
        let n = doc.timeline.as_ref().map_or(1, |t| t.duration).max(1);
        // A loaded timeline's duration bypasses the validation of timeline.create / setProps.
        if n > crate::timeline_cmds::MAX_DURATION {
            return Err(EngineError::Other(format!("the timeline is {n} frames; a video layer is limited to {} frames", crate::timeline_cmds::MAX_DURATION)));
        }
        // Every frame starts on the shared blank drawing: an empty scene costs one cel, not one
        // surface per timeline frame (2D animation, plan B4). Painting a frame forks it.
        let v = VideoData::from_cels(vec![Cel::blank(fmt)], vec![VideoData::EMPTY; n], fps);
        let name = doc.next_layer_name("Video Layer");
        let mut l = Layer::raster(name, fmt);
        l.video = Some(v);
        let id = crate::layer_place::insert_new(doc, *active, l, crate::layer_place::Place::AutoEditable);
        *active = Some(id);
        sync(doc);
        Ok(id)
    })?;
    Ok(json!({"layer": id.0}))
}

fn insert_blank(s: &mut Session, _p: &Value) -> Result<Value> {
    let fmt = s.active().ok_or(EngineError::NoDocument)?.doc.pixel_format();
    edit_video(s, "Insert Blank Frame", move |v, cur| {
        check_frame_growth(v.len(), v.original_frames.as_ref().map(Vec::len))?;
        let at = cur.saturating_add(1).min(v.len());
        v.insert_blank_at(at, fmt);
        if let Some(original) = &mut v.original_frames {
            // The stacks stay aligned, but never index past a shorter one.
            original.insert(at.min(original.len()), blank_of(fmt));
        }
        Ok(())
    })
}

fn duplicate_frame(s: &mut Session, _p: &Value) -> Result<Value> {
    edit_video(s, "Duplicate Frame", |v, cur| {
        if let Some(cel) = v.cel_at(cur).and_then(|id| v.cel(id)).cloned() {
            check_frame_growth(v.len(), v.original_frames.as_ref().map(Vec::len))?;
            if let Some(original) = &mut v.original_frames {
                let orig = original.get(cur).cloned().unwrap_or_else(|| blank_of(cel.surface.format()));
                original.insert((cur + 1).min(original.len()), orig);
            }
            let id = v.push_cel(cel);
            let at = (cur + 1).min(v.len());
            v.exposure.insert(at, id);
            v.touch();
        }
        Ok(())
    })
}

fn delete_frame(s: &mut Session, _p: &Value) -> Result<Value> {
    edit_video(s, "Delete Frame", |v, cur| {
        if v.len() > 1 && cur < v.len() {
            v.remove_frames_at(cur, 1);
            if let Some(original) = &mut v.original_frames
                && cur < original.len()
            {
                original.remove(cur);
            }
        }
        Ok(())
    })
}

fn restore_frame(s: &mut Session, _p: &Value) -> Result<Value> {
    let fmt = s.active().ok_or(EngineError::NoDocument)?.doc.pixel_format();
    edit_video(s, "Restore Frame", move |v, cur| {
        let original = v.original_frames.as_ref().and_then(|frames| frames.get(cur)).cloned();
        set_frame_surface(v, cur, original.unwrap_or_else(|| blank_of(fmt)));
        Ok(())
    })
}

fn restore_all(s: &mut Session, _p: &Value) -> Result<Value> {
    let fmt = s.active().ok_or(EngineError::NoDocument)?.doc.pixel_format();
    edit_video(s, "Restore All Frames", move |v, _| {
        let restored: Vec<Surface> = (0..v.len())
            .map(|i| v.original_frames.as_ref().and_then(|frames| frames.get(i)).cloned().unwrap_or_else(|| blank_of(fmt)))
            .collect();
        for (i, surface) in restored.into_iter().enumerate() {
            set_frame_surface(v, i, surface);
        }
        Ok(())
    })
}

fn show_altered(s: &mut Session, _p: &Value) -> Result<Value> {
    edit_video(s, "Show Altered Video", |v, _| {
        v.show_altered = !v.show_altered;
        Ok(())
    })
}

/// Rasterize: drop the frame stack, keeping the current frame as a normal pixel layer.
fn rasterize(s: &mut Session, _p: &Value) -> Result<Value> {
    s.edit("Rasterize Video", |doc, active| {
        let id = active.ok_or(EngineError::NoDocument)?;
        let l = doc.layer_mut(id).ok_or(EngineError::NoLayer(id))?;
        // The content already shows the current frame (kept in sync); just drop the stack.
        l.video = None;
        Ok(())
    })?;
    Ok(json!({"rasterized": true}))
}

// ------------------------------------------------------------------ file-based footage

/// Frames loaded from a file or an image sequence.
struct Footage {
    frames: Vec<Surface>,
    /// The frame rate the footage itself implies (a single animated GIF's or WebP's delays); `None` for
    /// stills and sequences, which carry none.
    fps: Option<f32>,
    /// Decoder warnings that survived salvaging, e.g. a GIF or WebP truncated mid-animation
    /// (#11113): the frames are real but incomplete, and the caller must disclose that.
    warnings: Vec<String>,
}

/// The frame rate for a GIF's frame delays (milliseconds): that of the most common delay, the
/// first one seen on a tie. GIF has a delay per frame but the timeline one rate. Delays under
/// 20 ms, which includes the 0 and 10 ms many encoders write, are shown at 100 ms, as browsers
/// do, since they would otherwise play at an unintended 50-100 fps.
fn fps_from_delays(delays: &[u32]) -> Option<f32> {
    let clean = |d: u32| if d < 20 { 100 } else { d };
    // Count delays with a map keyed on the cleaned delay, recording first-seen order
    // separately. A linear scan per frame (iter_mut().find) was O(n^2) for a GIF with many
    // distinct delays. order[] preserves the tie-break: the earliest-seen delay wins.
    let mut counts: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
    let mut order: Vec<u32> = Vec::new();
    for d in delays.iter().copied().map(clean) {
        let n = counts.entry(d).or_insert_with(|| {
            order.push(d);
            0
        });
        *n += 1;
    }
    let best = order.iter().fold(None::<(u32, usize)>, |best, &d| {
        let n = counts[&d];
        match best {
            Some((_, bn)) if bn >= n => best,
            _ => Some((d, n)),
        }
    });
    best.map(|(d, _)| 1000.0 / d as f32)
}

/// `photocraft_io::import_gif_frames` / `import_webp_frames`.
type ImportFrames = fn(
    &str,
    &[u8],
    &mut dyn FnMut(photocraft_doc::Document, u32) -> std::result::Result<(), photocraft_io::IoError>,
) -> std::result::Result<photocraft_io::FramesImport, photocraft_io::IoError>;

/// Frame storage one footage import may keep (whole tiles, all frames together).
const MAX_FOOTAGE_BYTES: u64 = 2 << 30;

/// The footage frame limit this import applies: the production cap, or a test scope's lowered
/// cap so a regression can reach the refusal without keeping gibibytes of frames.
fn footage_byte_limit() -> u64 {
    #[cfg(test)]
    if let Some(limit) = limits::max_footage_bytes() {
        return limit;
    }
    MAX_FOOTAGE_BYTES
}

/// Import options for footage files. A test scope may lower the PSD/layered-TIFF memory limit,
/// which the user's preferences do not expose, to reach an admission refusal on a small file.
fn footage_import_options(s: &Session) -> photocraft_io::ImportOptions {
    #[cfg(test)]
    if let Some(limit) = limits::psd_max_pixel_bytes() {
        return photocraft_io::ImportOptions { psd_max_pixel_bytes: limit, ..crate::jobs::import_options(s.prefs()) };
    }
    crate::jobs::import_options(s.prefs())
}

/// Per-thread test overrides for the footage import limits. A scope restores the previous values
/// on drop, and the thread-local keeps parallel tests from lowering each other's limits.
#[cfg(test)]
mod limits {
    use std::cell::Cell;

    #[derive(Clone, Copy, Default)]
    struct Overrides {
        psd_max_pixel_bytes: Option<u64>,
        max_footage_bytes: Option<u64>,
    }

    thread_local! {
        static CURRENT: Cell<Overrides> = const { Cell::new(Overrides { psd_max_pixel_bytes: None, max_footage_bytes: None }) };
    }

    /// Restores the previous overrides when dropped.
    pub(crate) struct Scoped(Overrides);

    impl Scoped {
        /// Lowers the PSD/layered-TIFF memory admission limit for the current thread.
        pub(crate) fn psd_max_pixel_bytes(limit: u64) -> Self {
            Self::set(Overrides { psd_max_pixel_bytes: Some(limit), ..Default::default() })
        }

        /// Lowers the retained footage-frame limit for the current thread.
        pub(crate) fn max_footage_bytes(limit: u64) -> Self {
            Self::set(Overrides { max_footage_bytes: Some(limit), ..Default::default() })
        }

        fn set(next: Overrides) -> Self {
            Self(CURRENT.with(|current| current.replace(next)))
        }
    }

    impl Drop for Scoped {
        fn drop(&mut self) {
            CURRENT.with(|current| current.set(self.0));
        }
    }

    pub(super) fn psd_max_pixel_bytes() -> Option<u64> {
        CURRENT.with(|current| current.get().psd_max_pixel_bytes)
    }

    pub(super) fn max_footage_bytes() -> Option<u64> {
        CURRENT.with(|current| current.get().max_footage_bytes)
    }
}

/// The engine error for a failed page of a multi-page TIFF. A memory refusal keeps its typed form,
/// so the UI, control channel and agents still get the required and limit fields they need to
/// offer approval or explain the hard limit; any other failure keeps the page's text.
fn tiff_page_error(display: &std::path::Path, name: &str, page: usize, error: photocraft_io::IoError) -> EngineError {
    match error {
        photocraft_io::IoError::PsdApprovalRequired { .. } | photocraft_io::IoError::PsdImportBudget { .. } => crate::error::io_open_error(name, error),
        error => EngineError::Other(format!("`{}` page {}: {error}", display.display(), page + 1)),
    }
}

/// Load frames from `path`: a single image (1 frame, or every frame of an animated GIF or WebP), or a
/// directory of images (sorted = an image sequence). Each becomes a full raster frame in the
/// document's format.
fn load_frames(path: &str, fmt: photocraft_color::PixelFormat, opts: &photocraft_io::ImportOptions) -> Result<Footage> {
    let p = std::path::Path::new(path);
    let is_img = |f: &std::path::Path| {
        matches!(
            f.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase()).as_deref(),
            Some("png" | "jpg" | "jpeg" | "tif" | "tiff" | "webp" | "bmp" | "gif" | "tga" | "exr" | "pcraft" | "psd")
        )
    };
    let files: Vec<std::path::PathBuf> = if p.is_dir() {
        let mut v: Vec<_> = std::fs::read_dir(p)
            .map_err(|e| EngineError::Other(format!("read dir `{path}`: {e}")))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|f| is_img(f))
            .collect();
        v.sort();
        v
    } else {
        vec![p.to_path_buf()]
    };
    if files.is_empty() {
        return Err(EngineError::Other(format!("no images in `{path}`")));
    }
    let mut frames: Vec<Surface> = Vec::with_capacity(files.len());
    let mut delays = Vec::new();
    let mut warnings: Vec<String> = Vec::new();
    // Each frame stores whole tiles however little it draws, so count the tiles kept so far.
    let mut kept_bytes = 0u64;
    let max_footage_bytes = footage_byte_limit();
    let mut keep = |frames: &mut Vec<Surface>, surface: Surface| -> std::result::Result<(), String> {
        // A frame of fully transparent pixels stores no tiles, so the count needs its own limit.
        if frames.len() >= crate::timeline_cmds::MAX_DURATION {
            return Err(format!("the footage has more than {} frames", crate::timeline_cmds::MAX_DURATION));
        }
        let tile = u64::from(photocraft_geom::TILE_SIZE.unsigned_abs()).pow(2) * surface.format().bytes_per_pixel() as u64;
        kept_bytes = kept_bytes.saturating_add(tile.saturating_mul(surface.tile_count() as u64));
        if kept_bytes > max_footage_bytes {
            return Err(format!("the footage needs more than {} MiB of frames", max_footage_bytes >> 20));
        }
        frames.push(surface);
        Ok(())
    };
    for f in &files {
        let bytes = crate::allocation::read_file_within(f, max_footage_bytes).map_err(|e| EngineError::Other(format!("read `{}`: {e}", f.display())))?;
        let name = f.to_string_lossy();
        // A GIF (a still one is its only frame) or an animated WebP brings every frame.
        let animation = match photocraft_formats::detect(&name, &bytes) {
            Some(photocraft_formats::Format::Gif) => Some(photocraft_io::import_gif_frames as ImportFrames),
            Some(photocraft_formats::Format::WebP) if photocraft_codecs::webp_is_animated(&bytes) => Some(photocraft_io::import_webp_frames as ImportFrames),
            _ => None,
        };
        if let Some(import) = animation {
            let mut over = None;
            let done = import(&name, &bytes, &mut |doc, delay_ms| {
                if let Err(msg) = keep(&mut frames, crate::file_cmds::flattened(&doc, fmt)) {
                    over = Some(msg);
                    return Err(photocraft_io::IoError::Cancelled);
                }
                delays.push(delay_ms);
                Ok(())
            });
            if let Some(msg) = over {
                return Err(EngineError::Other(format!("`{}`: {msg}", f.display())));
            }
            let done = done.map_err(|e| EngineError::Other(format!("`{}`: {e}", f.display())))?;
            // A file that decoded with salvage (a truncation warning, #11113) must still be
            // disclosed even though the frames themselves came through.
            for w in done.warnings {
                let w = format!("`{}`: {w}", f.display());
                if !warnings.contains(&w) {
                    warnings.push(w);
                }
            }
            continue;
        }
        // A multi-page TIFF: every full-resolution page of the main chain, in order, as the
        // GIF's frames are (#6379). Thumbnails, reduced-resolution copies and masks are left out.
        if photocraft_formats::detect(&name, &bytes) == Some(photocraft_formats::Format::Tiff) {
            let (pages, complete) = tiff_pages(&bytes);
            if pages.len() > 1 {
                // A damaged or looping page chain, or one past the 10,000-directory limit, lists
                // only its first pages: refuse it rather than silently import part of the file.
                if !complete {
                    return Err(EngineError::Other(format!(
                        "`{}`: only the first {} pages could be read (its page list is damaged or too long), so not every page would be imported",
                        f.display(),
                        pages.len()
                    )));
                }
                for page in pages {
                    // Same admission policy, caller limit and import settings as any other TIFF
                    // page import: a multi-page TIFF is not a way around the memory budget.
                    let doc = photocraft_io::import_tiff_page_with_options(&name, &bytes, Some(page), opts, &photocraft_raster::Interrupt::NONE)
                        .map_err(|e| tiff_page_error(f, &name, page, e))?
                        .document;
                    // The page is flattened before admission of the next one, so the retained
                    // frames of every page count against the footage limit, as GIF and WebP
                    // frames do.
                    keep(&mut frames, crate::file_cmds::flattened(&doc, fmt)).map_err(|msg| EngineError::Other(format!("`{}`: {msg}", f.display())))?;
                }
                continue;
            }
        }
        let mut doc = crate::file_cmds::import_with_options(&name, &bytes, opts)?;
        // A Targa's alpha opens as a channel (as in Photoshop); a frame's alpha is transparency.
        if f.extension().is_some_and(|e| e.eq_ignore_ascii_case("tga")) {
            photocraft_io::tga_alpha_channel_to_transparency(&mut doc);
        }
        keep(&mut frames, crate::file_cmds::flattened_checked(&doc, fmt, "layer.videoLayers.newVideoLayerFromFile")?)
            .map_err(|msg| EngineError::Other(format!("`{}`: {msg}", f.display())))?;
    }
    // Only a lone GIF or WebP says how fast it plays; a sequence mixing files has no single rate.
    let fps = if files.len() == 1 { fps_from_delays(&delays) } else { None };
    Ok(Footage { frames, fps, warnings })
}

fn new_from_file(s: &mut Session, p: &Value) -> Result<Value> {
    let path = p
        .get("path")
        .and_then(Value::as_str)
        .ok_or_else(|| EngineError::BadParams { cmd: "layer.videoLayers.newVideoLayerFromFile".into(), msg: "need `path`".into() })?
        .to_string();
    let fmt = s.active().ok_or(EngineError::NoDocument)?.doc.pixel_format();
    let Footage { frames, fps: footage_fps, warnings } = load_frames(&path, fmt, &footage_import_options(s))?;
    // An explicit `fps` wins, then the rate the footage implies, then 30.
    let fps = crate::timeline_cmds::fps_param("layer.videoLayers.newVideoLayerFromFile", p)?.or(footage_fps).unwrap_or(30.0);
    let n = frames.len();
    let id = s.edit("New Video Layer from File", |doc, active| {
        store(doc);
        if doc.timeline.is_none() {
            doc.timeline = Some(Timeline::new(n, fps));
        } else if let Some(t) = &mut doc.timeline {
            grow_duration(t, n);
        }
        let name = doc.next_layer_name(std::path::Path::new(&path).file_stem().and_then(|s| s.to_str()).unwrap_or("Video"));
        let mut l = Layer::raster(name, fmt);
        let mut v = VideoData::new(frames.clone(), fps);
        v.original_frames = Some(frames);
        v.source = photocraft_doc::VideoSource::File { path: path.clone() };
        // The first frame is the layer's content before it is placed: an active artboard takes
        // the layer only when its content is on the board, as `frames_to_layers` does.
        if let (Some(first), LayerContent::Raster(surf)) = (v.frame(0).cloned(), &mut l.content) {
            *surf = first;
        }
        l.video = Some(v);
        let id = crate::layer_place::insert_new(doc, *active, l, crate::layer_place::Place::AutoEditable);
        *active = Some(id);
        sync(doc);
        Ok(id)
    })?;
    Ok(json!({"layer": id.0, "frames": n, "warnings": warnings}))
}

fn replace_footage(s: &mut Session, p: &Value) -> Result<Value> {
    let path = p
        .get("path")
        .and_then(Value::as_str)
        .ok_or_else(|| EngineError::BadParams { cmd: "layer.videoLayers.replaceFootage".into(), msg: "need `path`".into() })?
        .to_string();
    let fmt = s.active().ok_or(EngineError::NoDocument)?.doc.pixel_format();
    let Footage { frames, warnings, .. } = load_frames(&path, fmt, &footage_import_options(s))?;
    let mut out = edit_video(s, "Replace Footage", move |v, _| {
        v.original_frames = Some(frames.clone());
        set_frames(v, frames);
        v.source = photocraft_doc::VideoSource::File { path: path.clone() };
        Ok(())
    })?;
    if !warnings.is_empty() {
        out["warnings"] = Value::from(warnings);
    }
    Ok(out)
}

fn interpret_footage(s: &mut Session, p: &Value) -> Result<Value> {
    let fps = crate::timeline_cmds::fps_param("layer.videoLayers.interpretFootage", p)?;
    edit_video(s, "Interpret Footage", move |v, _| {
        if let Some(f) = fps {
            v.fps = f;
        }
        Ok(())
    })
}

fn reload_frame(s: &mut Session, _p: &Value) -> Result<Value> {
    // Reload the whole stack from its file source (what a frame reload needs for a sequence).
    let (src, fmt) = {
        let st = s.active().ok_or(EngineError::NoDocument)?;
        let id = st.active_layer.ok_or(EngineError::NoDocument)?;
        let v = st
            .doc
            .layer(id)
            .and_then(|l| l.video.as_ref())
            .ok_or_else(|| EngineError::BadParams { cmd: "layer.videoLayers.reloadFrame".into(), msg: "not a video layer".into() })?;
        (v.source.clone(), st.doc.pixel_format())
    };
    let photocraft_doc::VideoSource::File { path } = src else {
        return Err(EngineError::BadParams { cmd: "layer.videoLayers.reloadFrame".into(), msg: "this layer has no file source to reload".into() });
    };
    // The footage path is stored in the document.
    let file = crate::doc_path::resolve(&path).map_err(|why| crate::doc_path::refusal("the footage", &path, why))?;
    let Footage { frames, warnings, .. } = load_frames(&file.to_string_lossy(), fmt, &footage_import_options(s))?;
    let mut out = edit_video(s, "Reload Frame", move |v, _| {
        v.original_frames = Some(frames.clone());
        set_frames(v, frames);
        Ok(())
    })?;
    if !warnings.is_empty() {
        out["warnings"] = Value::from(warnings);
    }
    Ok(out)
}

/// The pages of a TIFF that are pages of the document: full-resolution directories of the main
/// chain (not SubIFDs, thumbnails or masks), by index into [`photocraft_codecs::tiff_info`]'s
/// pages, and whether the walk listed every directory. Empty when the file can't be listed.
fn tiff_pages(bytes: &[u8]) -> (Vec<usize>, bool) {
    let Ok(info) = photocraft_codecs::tiff_info(bytes) else { return (Vec::new(), true) };
    let pages = info.pages.iter().enumerate().filter(|(_, p)| p.parent.is_none() && p.kind == photocraft_codecs::TiffPageKind::Page).map(|(i, _)| i).collect();
    (pages, info.complete)
}

/// Import › Video Frames to Layers: load frames from a file/sequence and add each as its own layer.
fn frames_to_layers(s: &mut Session, p: &Value) -> Result<Value> {
    let path = p
        .get("path")
        .and_then(Value::as_str)
        .ok_or_else(|| EngineError::BadParams { cmd: "file.import.videoFramesToLayers".into(), msg: "need `path`".into() })?
        .to_string();
    let fmt = s.active().ok_or(EngineError::NoDocument)?.doc.pixel_format();
    let Footage { frames, warnings, .. } = load_frames(&path, fmt, &footage_import_options(s))?;
    let n = frames.len();
    s.edit("Video Frames to Layers", |doc, active| {
        let mut above = *active;
        let mut place = crate::layer_place::Place::AutoEditable;
        for (i, f) in frames.into_iter().enumerate() {
            let mut l = Layer::raster(format!("Frame {}", i + 1), fmt);
            if let LayerContent::Raster(surf) = &mut l.content {
                *surf = f;
            }
            above = Some(crate::layer_place::insert_new(doc, above, l, place));
            place = crate::layer_place::Place::Above;
        }
        *active = above;
        Ok(())
    })?;
    Ok(json!({"layers": n, "warnings": warnings}))
}

/// The document's name without its extension, as a file name: a native document keeps whatever
/// name its file declares, parent-directory components included, and the frames are written
/// beside the chosen folder, not wherever the name leads.
pub(crate) fn safe_stem(name: &str) -> String {
    let leaf = name.rsplit(['/', '\\']).next().unwrap_or(name);
    let stem = leaf.rsplit_once('.').map_or(leaf, |(a, _)| a).trim();
    if stem.is_empty() || stem.chars().all(|c| c == '.') { "video".to_string() } else { stem.to_string() }
}

/// Export › Render Video: composite the whole document at each timeline frame and write an image
/// sequence (`{dir}/{stem}_NNNN.{format}`). Clean-room; no proprietary codec.
fn render_video(s: &mut Session, p: &Value) -> Result<Value> {
    let dir = p.get("dir").and_then(Value::as_str).ok_or_else(|| EngineError::BadParams { cmd: "file.export.renderVideo".into(), msg: "need `dir`".into() })?;
    #[cfg(not(target_arch = "wasm32"))]
    if p.get("format").and_then(Value::as_str).unwrap_or("png").eq_ignore_ascii_case("gif") {
        return render_video_gif_to_disk(s, dir);
    }
    std::fs::create_dir_all(dir).map_err(|e| EngineError::Other(format!("mkdir `{dir}`: {e}")))?;
    render_video_with(s, p, |name, bytes| crate::file_cmds::write_file(&format!("{dir}/{name}"), bytes), |_, _| true)
}

fn prepare_render_video(s: &Session) -> Result<(Document, usize, f32, String)> {
    let st = s.active().ok_or(EngineError::NoDocument)?;
    let mut base = (*st.doc).clone();
    store(&mut base);
    let frames = base.timeline.as_ref().map_or(1, |t| t.duration).max(1);
    // Loaded timelines bypass the duration validation used by timeline.create/setProps.
    if frames > crate::timeline_cmds::MAX_DURATION {
        return Err(EngineError::Other(format!("the timeline is {frames} frames; Render Video is limited to {} frames", crate::timeline_cmds::MAX_DURATION)));
    }
    // Only the GIF delay reads the rate (frames come from the duration); rates under 1 fps are
    // valid timelines, so only an unusable loaded rate falls back to 30.
    let fps = base.timeline.as_ref().map(|t| t.fps).filter(|f| f.is_finite() && *f > 0.0).unwrap_or(30.0);
    let stem = safe_stem(&base.name);
    Ok((base, frames, fps, stem))
}

fn render_gif_frames<W: std::io::Write>(
    doc: &mut Document,
    frames: usize,
    fps: f32,
    enc: &mut StreamingGifEncoder<W>,
    progress: &mut impl FnMut(usize, usize) -> bool,
) -> Result<()> {
    let fmt = doc.pixel_format();
    let bounds = doc.bounds();
    let (w, h) = (bounds.width() as usize, bounds.height() as usize);
    let delay = (100.0 / fps).round().clamp(1.0, 65535.0) as u16;
    let mut last: Option<(u64, EncodedGifFrame)> = None;
    for f in 0..frames {
        let stamp = doc.content_stamp(f);
        if let Some((prev_stamp, prev)) = &last
            && *prev_stamp == stamp
        {
            enc.write_encoded_frame(prev, delay)?;
        } else {
            if let Some(t) = &mut doc.timeline {
                t.current = f;
            }
            sync_blocking(doc);
            let surf = crate::file_cmds::flattened(doc, fmt);
            let mut px = vec![[0.0f32; 4]; w * h];
            surf.read_rgba_into(bounds, &mut px);
            drop(surf);
            let encoded = encode_gif_frame_lzw(gif_frame(px, w, delay)?, w, h)?;
            enc.write_encoded_frame(&encoded, delay)?;
            last = Some((stamp, encoded));
        }
        // The final report follows encoding/writing, so total means the output exists.
        if !progress((f + 1).min(frames.saturating_sub(1)), frames) {
            return Err(EngineError::Other("render cancelled".into()));
        }
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn render_video_gif_to_disk(s: &Session, dir: &str) -> Result<Value> {
    let (mut doc, frames, fps, stem) = prepare_render_video(s)?;
    let bounds = doc.bounds();
    let (w, h) = (bounds.width(), bounds.height());
    check_gif_frame_limits(u64::from(w), u64::from(h)).map_err(EngineError::Other)?;
    let name = format!("{stem}.gif");
    let path = format!("{dir}/{name}");
    stream_gif_to_file(&path, w, h, true, |enc| render_gif_frames(&mut doc, frames, fps, enc, &mut |_, _| true))?;
    Ok(json!({"frames": frames, "file": path}))
}

struct VideoSeqTarget<'a> {
    stem: &'a str,
    dir: &'a str,
    format: &'a str,
}

fn render_video_sequence(
    s: &Session,
    mut doc: Document,
    frames: usize,
    target: VideoSeqTarget<'_>,
    write: &mut impl FnMut(&str, &[u8]) -> Result<()>,
    progress: &mut impl FnMut(usize, usize) -> bool,
) -> Result<Value> {
    // PSD / PSB frames would embed the files linked smart objects name: not for a restricted session.
    let mut opts = photocraft_io::ExportOptions { read_linked_files: s.authorize.is_none(), ..Default::default() };
    if target.format.eq_ignore_ascii_case("png") {
        opts.encode.png_compression = photocraft_codecs::PngCompression::Fast;
    }
    let mut last: Option<(u64, Vec<u8>)> = None;
    for f in 0..frames {
        let path = format!("{}_{f:04}.{}", target.stem, target.format);
        let stamp = doc.content_stamp(f);
        if let Some((prev_stamp, prev_bytes)) = &last
            && *prev_stamp == stamp
        {
            write(&path, prev_bytes)?;
        } else {
            if let Some(t) = &mut doc.timeline {
                t.current = f;
            }
            sync_blocking(&mut doc);
            let bytes = photocraft_io::export(&doc, target.format, &opts).map(|r| r.bytes).map_err(|e| EngineError::Other(format!("render frame {f}: {e}")))?;
            write(&path, &bytes)?;
            last = Some((stamp, bytes));
        }
        if !progress(f + 1, frames) {
            return Err(EngineError::Other("render cancelled".into()));
        }
    }
    Ok(json!({"frames": frames, "dir": target.dir}))
}

/// Render through a caller-owned writer. The writer receives one filename, never an ambient
/// directory. Returning false from progress stops at a frame boundary; the caller owns cleanup.
pub fn render_video_with(
    s: &Session,
    p: &Value,
    mut write: impl FnMut(&str, &[u8]) -> Result<()>,
    mut progress: impl FnMut(usize, usize) -> bool,
) -> Result<Value> {
    let dir = p.get("dir").and_then(Value::as_str).unwrap_or("");
    let format = p.get("format").and_then(Value::as_str).unwrap_or("png");
    let (mut doc, frames, fps, stem) = prepare_render_video(s)?;

    let cancelled = || EngineError::Other("render cancelled".into());
    if !progress(0, frames) {
        return Err(cancelled());
    }

    // Animated GIF: one file, every frame quantised to its own palette, encoded one frame at a time.
    if format.eq_ignore_ascii_case("gif") {
        let bounds = doc.bounds();
        let (w, h) = (bounds.width(), bounds.height());
        check_gif_frame_limits(u64::from(w), u64::from(h)).map_err(EngineError::Other)?;
        let mut enc = StreamingGifEncoder::new(Vec::new(), w, h, true)?;
        render_gif_frames(&mut doc, frames, fps, &mut enc, &mut progress)?;
        let gif = enc.finish()?;
        let name = format!("{stem}.gif");
        write(&name, &gif)?;
        if !progress(frames, frames) {
            return Err(cancelled());
        }
        let path = format!("{dir}/{name}");
        return Ok(json!({"frames": frames, "file": path}));
    }

    render_video_sequence(s, doc, frames, VideoSeqTarget { stem: &stem, dir, format }, &mut write, &mut progress)
}

/// One animated GIF frame from straight RGBA pixels, as Save for Web's GIF does (#3061): pixels
/// under 50 % opacity get the frame's transparent index, the rest are drawn opaque, and the
/// palette is built from the visible pixels with one entry kept for transparency.
pub(crate) fn gif_frame(mut px: Vec<[f32; 4]>, w: usize, delay_cs: u16) -> Result<photocraft_codecs::web::GifFrame> {
    use photocraft_algo::quantize::{self, Dither, Forced, PaletteKind};
    let transparent = px.iter().any(|p| p[3] < 0.5);
    let visible: Vec<[f32; 4]> = px.iter().filter(|p| p[3] >= 0.5).map(|p| [p[0], p[1], p[2], 1.0]).collect();
    // A fully transparent frame still needs a palette.
    let src = if visible.is_empty() { &px } else { &visible };
    let mut pal = quantize::build_palette(src, PaletteKind::Adaptive, if transparent { 255 } else { 256 }, Forced::None).map_err(EngineError::Other)?;
    let t = transparent.then(|| {
        pal.truncate(255);
        pal.push(pal.first().copied().unwrap_or([0, 0, 0]));
        pal.len() - 1
    });
    let indices = quantize::quantize(&mut px, w, &pal, Dither::None, 1.0, t);
    Ok(photocraft_codecs::web::GifFrame { indices, palette: pal, transparent: t.map(|i| i as u8), delay_cs })
}

macro_rules! spec {
    ($id:expr, $label:expr, $menu:expr, $en:expr, $run:expr) => {
        CommandSpec { id: $id, label: $label, menu: $menu, shortcut: None, params: "{} → {}", enabled: $en, journal: true, run: $run }
    };
}

pub fn specs() -> Vec<CommandSpec> {
    let vl = &["Layer", "Video Layers"] as &[&str];
    vec![
        spec!("layer.videoLayers.newBlankVideoLayer", "New Blank Video Layer", vl, has_doc, |s, p| new_blank(s, p)),
        spec!("layer.videoLayers.insertBlankFrame", "Insert Blank Frame", vl, active_video, |s, p| insert_blank(s, p)),
        spec!("layer.videoLayers.duplicateFrame", "Duplicate Frame", vl, active_video, |s, p| duplicate_frame(s, p)),
        spec!("layer.videoLayers.deleteFrame", "Delete Frame", vl, active_video, |s, p| delete_frame(s, p)),
        spec!("layer.videoLayers.restoreFrame", "Restore Frame", vl, active_video, |s, p| restore_frame(s, p)),
        spec!("layer.videoLayers.restoreAllFrames", "Restore All Frames", vl, active_video, |s, p| restore_all(s, p)),
        spec!("layer.videoLayers.showAlteredVideo", "Show Altered Video", vl, active_video, |s, p| show_altered(s, p)),
        spec!("layer.videoLayers.rasterize", "Rasterize", vl, active_video, |s, p| rasterize(s, p)),
        spec!("layer.rasterize.video", "Video", &["Layer", "Rasterize"], active_video, |s, p| rasterize(s, p)),
        spec!("layer.videoLayers.newVideoLayerFromFile", "New Video Layer from File…", vl, has_doc, |s, p| new_from_file(s, p)),
        spec!("layer.videoLayers.replaceFootage", "Replace Footage…", vl, active_video, |s, p| replace_footage(s, p)),
        spec!("layer.videoLayers.interpretFootage", "Interpret Footage…", vl, active_video, |s, p| interpret_footage(s, p)),
        spec!("layer.videoLayers.reloadFrame", "Reload Frame", vl, active_video, |s, p| reload_frame(s, p)),
        spec!("file.import.videoFramesToLayers", "Video Frames to Layers…", &["File", "Import"], has_doc, |s, p| frames_to_layers(s, p)),
        spec!("file.export.renderVideo", "Render Video…", &["File", "Export"], has_doc, |s, p| render_video(s, p)),
    ]
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod linked_sync_tests {
    use super::*;
    use photocraft_color::{ColorMode, PixelFormat, SampleType};
    use photocraft_doc::LinkedSequence;
    use photocraft_geom::{Rect, Size};

    #[test]
    fn all_visible_linked_layers_synced_rejects_stale_displayed_surface() {
        let size = Size::new(32, 32);
        let fmt = PixelFormat::RGBA8;
        let div = crate::linked_seq_cache::preview_divisor();

        let seq = LinkedSequence {
            base_dir: format!("__test_linked_sync_{}", std::process::id()),
            files: vec!["f0.png".into(), "f1.png".into()],
            ..Default::default()
        };

        let mut s0 = Surface::new(fmt);
        s0.fill_rect(Rect::new(0, 0, 8, 8), &[1.0, 0.0, 0.0, 1.0]);
        let mut s1 = Surface::new(fmt);
        s1.fill_rect(Rect::new(0, 0, 8, 8), &[0.0, 1.0, 0.0, 1.0]);

        let k0 = crate::linked_seq_cache::LinkedFrameKey::from_seq(&seq, 0, size, fmt, div);
        let k1 = crate::linked_seq_cache::LinkedFrameKey::from_seq(&seq, 1, size, fmt, div);
        crate::linked_seq_cache::insert_cached(k0, s0.clone());
        crate::linked_seq_cache::insert_cached(k1, s1);

        let mut v = VideoData::from_cels(vec![Cel::blank(fmt)], vec![VideoData::EMPTY; 2], 24.0);
        let mut c0 = Cel::blank(fmt);
        c0.linked_index = Some(0);
        let id0 = v.push_cel(c0);
        let mut c1 = Cel::blank(fmt);
        c1.linked_index = Some(1);
        let id1 = v.push_cel(c1);
        v.exposure[0] = id0;
        v.exposure[1] = id1;
        v.linked = Some(std::sync::Arc::new(seq));

        let mut layer = Layer::raster("LinkedSeq", fmt);
        layer.video = Some(v);
        if let LayerContent::Raster(shown) = &mut layer.content {
            *shown = s0;
        }

        let mut doc = Document::new("linked_sync_test", size, ColorMode::Rgb, SampleType::U8);
        let mut tl = Timeline::new(2, 24.0);
        tl.current = 1;
        doc.timeline = Some(tl);
        doc.layers.push(layer);

        // Frame 1 is in linked_seq_cache, but layer.content still holds frame 0's surface.
        assert!(!all_visible_linked_layers_synced(&doc, 1));
        assert!(all_visible_linked_layers_synced(&doc, 0));

        // Syncing updates layer.content to frame 1's cached surface.
        sync(&mut doc);
        assert!(all_visible_linked_layers_synced(&doc, 1));
    }

    #[test]
    fn take_unique_doc_unwraps_unique_arc_and_invalidates_weak_refs() {
        let mut slot = std::sync::Arc::new(Document::new("unique_test", Size::new(8, 8), ColorMode::Rgb, SampleType::U8));
        let extra = std::sync::Arc::clone(&slot);
        assert!(take_unique_doc(&mut slot).is_none());
        assert!(std::sync::Arc::ptr_eq(&slot, &extra));

        drop(extra);
        let weak = std::sync::Arc::downgrade(&slot);
        let doc = take_unique_doc(&mut slot).expect("unique Arc must unwrap even with Weak observers");
        assert_eq!(weak.strong_count(), 0);

        let new_arc = std::sync::Arc::new(doc);
        assert!(!weak.ptr_eq(&std::sync::Arc::downgrade(&new_arc)));
    }

    #[test]
    fn refresh_ready_linked_frames_reuses_unique_doc_without_cloning_cels() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 32, "height": 32})).unwrap();
        let size = Size::new(32, 32);
        let fmt = PixelFormat::RGBA8;
        let div = crate::linked_seq_cache::preview_divisor();

        let seq = LinkedSequence {
            base_dir: format!("__test_linked_refresh_unique_{}", std::process::id()),
            files: vec!["f0.png".into(), "f1.png".into()],
            ..Default::default()
        };

        let mut s0 = Surface::new(fmt);
        s0.fill_rect(Rect::new(0, 0, 8, 8), &[1.0, 0.0, 0.0, 1.0]);
        let mut s1 = Surface::new(fmt);
        s1.fill_rect(Rect::new(0, 0, 8, 8), &[0.0, 1.0, 0.0, 1.0]);

        let k0 = crate::linked_seq_cache::LinkedFrameKey::from_seq(&seq, 0, size, fmt, div);
        let k1 = crate::linked_seq_cache::LinkedFrameKey::from_seq(&seq, 1, size, fmt, div);
        crate::linked_seq_cache::insert_cached(k0, s0.clone());

        let mut v = VideoData::from_cels(vec![Cel::blank(fmt)], vec![VideoData::EMPTY; 2], 24.0);
        let mut c0 = Cel::blank(fmt);
        c0.linked_index = Some(0);
        let id0 = v.push_cel(c0);
        let mut c1 = Cel::blank(fmt);
        c1.linked_index = Some(1);
        let id1 = v.push_cel(c1);
        v.exposure[0] = id0;
        v.exposure[1] = id1;
        v.linked = Some(std::sync::Arc::new(seq));

        let mut layer = Layer::raster("LinkedSeq", fmt);
        layer.video = Some(v);
        if let LayerContent::Raster(shown) = &mut layer.content {
            *shown = s0;
        }
        let lid = layer.id;

        {
            let st = s.active_mut().unwrap();
            let mut doc = (*st.doc).clone();
            doc.timeline = Some(Timeline::new(2, 24.0));
            doc.layers.push(layer);
            st.doc = std::sync::Arc::new(doc);
        }

        s.execute("timeline.setFrame", json!({"frame": 1})).unwrap();
        let (cels_ptr, weak) = {
            let st = s.active().unwrap();
            assert_eq!(std::sync::Arc::strong_count(&st.doc), 1);
            let v = st.doc.layer(lid).unwrap().video.as_ref().unwrap();
            (v.cels.as_ptr(), std::sync::Arc::downgrade(&st.doc))
        };

        crate::linked_seq_cache::insert_cached(k1, s1);

        assert!(refresh_ready_linked_frames(&mut s));
        let st = s.active().unwrap();
        assert!(all_visible_linked_layers_synced(&st.doc, 1));
        let v = st.doc.layer(lid).unwrap().video.as_ref().unwrap();
        assert_eq!(v.cels.as_ptr(), cels_ptr);
        assert_eq!(weak.strong_count(), 0);
        assert!(st.last_damage.is_none());
    }

    #[test]
    fn resync_linked_after_quality_change_reuses_unique_doc_without_cloning_cels() {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 32, "height": 32})).unwrap();
        let fmt = PixelFormat::RGBA8;

        let seq = LinkedSequence {
            base_dir: format!("__test_linked_quality_resync_{}", std::process::id()),
            files: vec!["f0.png".into(), "f1.png".into()],
            ..Default::default()
        };

        let mut v = VideoData::from_cels(vec![Cel::blank(fmt)], vec![VideoData::EMPTY; 2], 24.0);
        let mut c0 = Cel::blank(fmt);
        c0.linked_index = Some(0);
        let id0 = v.push_cel(c0);
        let mut c1 = Cel::blank(fmt);
        c1.linked_index = Some(1);
        let id1 = v.push_cel(c1);
        v.exposure[0] = id0;
        v.exposure[1] = id1;
        v.linked = Some(std::sync::Arc::new(seq));

        let mut layer = Layer::raster("LinkedSeq", fmt);
        layer.video = Some(v);
        let lid = layer.id;

        {
            let st = s.active_mut().unwrap();
            let mut doc = (*st.doc).clone();
            doc.timeline = Some(Timeline::new(2, 24.0));
            doc.layers.push(layer);
            st.doc = std::sync::Arc::new(doc);
        }

        s.execute("timeline.setFrame", json!({"frame": 1})).unwrap();
        let (cels_ptr, exposure_ptr, rev_before, weak) = {
            let st = s.active().unwrap();
            assert_eq!(std::sync::Arc::strong_count(&st.doc), 1);
            let v = st.doc.layer(lid).unwrap().video.as_ref().unwrap();
            (v.cels.as_ptr(), v.exposure.as_ptr(), st.revision, std::sync::Arc::downgrade(&st.doc))
        };

        resync_linked_after_quality_change(&mut s);
        let st = s.active().unwrap();
        assert_eq!(std::sync::Arc::strong_count(&st.doc), 1);
        let v = st.doc.layer(lid).unwrap().video.as_ref().unwrap();
        assert_eq!(v.cels.as_ptr(), cels_ptr);
        assert_eq!(v.exposure.as_ptr(), exposure_ptr);
        assert_eq!(weak.strong_count(), 0);
        assert_eq!(st.revision, rev_before + 1);
        assert!(st.last_damage.is_none());
    }

    fn direct_reduced_test_lock() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    #[test]
    fn direct_reduced_playback_sync_check_uses_reduced_cache_and_resyncs_on_stop() {
        let _lock = direct_reduced_test_lock();
        struct RestoreGlobals(u8, bool, bool);
        impl Drop for RestoreGlobals {
            fn drop(&mut self) {
                crate::linked_seq_cache::set_preview_divisor(self.0);
                crate::linked_seq_cache::set_playback_active(self.1);
                crate::linked_seq_cache::set_direct_reduced_allowed(self.2);
            }
        }
        let _guard = RestoreGlobals(
            crate::linked_seq_cache::preview_divisor(),
            crate::linked_seq_cache::is_playback_active(),
            crate::linked_seq_cache::is_direct_reduced_allowed(),
        );
        crate::linked_seq_cache::set_direct_reduced_allowed(true);

        let mut s = Session::new();
        s.execute("file.new", json!({"width": 8, "height": 8})).unwrap();
        let size = Size::new(8, 8);
        let fmt = PixelFormat::RGBA8;

        let seq = LinkedSequence {
            base_dir: format!("__test_direct_reduced_sync_{}", std::process::id()),
            files: vec!["f0.png".into(), "f1.png".into()],
            center_align: true,
            scale: 1.0,
            transform: LinkedSequence::IDENTITY_TRANSFORM,
        };

        let mut s0 = Surface::new(fmt);
        s0.fill_rect(Rect::new(0, 0, 8, 8), &[1.0, 0.0, 0.0, 1.0]);
        let r1 = crate::linked_seq_cache::ReducedLinkedFrame {
            width: 4,
            height: 4,
            ox: 0,
            oy: 0,
            full_w: 8,
            full_h: 8,
            div: 2,
            has_alpha: false,
            rgba8: std::sync::Arc::new([0, 220, 40, 255].repeat(4 * 4)),
        };

        let k0 = crate::linked_seq_cache::LinkedFrameKey::from_seq(&seq, 0, size, fmt, 2);
        let k1 = crate::linked_seq_cache::LinkedFrameKey::from_seq(&seq, 1, size, fmt, 2);
        crate::linked_seq_cache::insert_cached(k0, s0.clone());
        crate::linked_seq_cache::insert_cached_reduced(k1, r1);

        let mut v = VideoData::from_cels(vec![Cel::blank(fmt)], vec![VideoData::EMPTY; 2], 24.0);
        let mut c0 = Cel::blank(fmt);
        c0.linked_index = Some(0);
        let id0 = v.push_cel(c0);
        let mut c1 = Cel::blank(fmt);
        c1.linked_index = Some(1);
        let id1 = v.push_cel(c1);
        v.exposure[0] = id0;
        v.exposure[1] = id1;
        v.linked = Some(std::sync::Arc::new(seq));
        v.show_altered = true;

        let mut layer = Layer::raster("LinkedSeq", fmt);
        layer.video = Some(v);
        if let LayerContent::Raster(shown) = &mut layer.content {
            *shown = s0.clone();
        }
        let lid = layer.id;

        {
            let st = s.active_mut().unwrap();
            let mut doc = (*st.doc).clone();
            doc.layers.clear();
            let mut tl = Timeline::new(2, 24.0);
            tl.current = 1;
            doc.timeline = Some(tl);
            doc.layers.push(layer);
            st.doc = std::sync::Arc::new(doc);
        }

        crate::linked_seq_cache::set_preview_divisor(2);
        crate::linked_seq_cache::set_playback_active(true);

        {
            let st = s.active().unwrap();
            assert!(crate::linked_seq_cache::can_use_direct_reduced_playback(&st.doc));
            // During active direct reduced playback, frame 1 is ready from ReducedLinkedFrame even
            // while layer.content still holds frame 0's stale surface.
            assert!(all_visible_linked_layers_synced(&st.doc, 1));
        }

        // Stopping playback disables direct reduced mode: layer.content is now stale until resynced.
        crate::linked_seq_cache::set_playback_active(false);
        assert!(!all_visible_linked_layers_synced(&s.active().unwrap().doc, 1));

        resync_linked_after_quality_change(&mut s);
        let st = s.active().unwrap();
        assert!(all_visible_linked_layers_synced(&st.doc, 1));
        let LayerContent::Raster(shown_after) = &st.doc.layer(lid).unwrap().content else {
            panic!("expected raster linked layer");
        };
        assert!(!same_surface_tiles(shown_after, &s0), "stop resync must update layer.content to frame 1");
    }

    #[test]
    fn direct_reduced_playback_never_overwrites_blank_or_cow_cel_and_respects_display_gate() {
        let _lock = direct_reduced_test_lock();
        struct RestoreGlobals(u8, bool, bool, u64);
        impl Drop for RestoreGlobals {
            fn drop(&mut self) {
                crate::linked_seq_cache::set_preview_divisor(self.0);
                crate::linked_seq_cache::set_playback_active(self.1);
                crate::linked_seq_cache::set_direct_reduced_allowed(self.2);
                crate::linked_seq_cache::clear_direct_reduced_stale(self.3);
            }
        }

        let mut s = Session::new();
        s.execute("file.new", json!({"width": 8, "height": 8})).unwrap();
        let size = Size::new(8, 8);
        let fmt = PixelFormat::RGBA8;
        let doc_id = s.active().unwrap().doc.id.0;
        let _guard = RestoreGlobals(
            crate::linked_seq_cache::preview_divisor(),
            crate::linked_seq_cache::is_playback_active(),
            crate::linked_seq_cache::is_direct_reduced_allowed(),
            doc_id,
        );

        let seq = LinkedSequence {
            base_dir: format!("__test_direct_reduced_guard_{}", std::process::id()),
            files: vec!["f0.png".into(), "f1.png".into(), "f2.png".into(), "f3.png".into()],
            center_align: true,
            scale: 1.0,
            transform: LinkedSequence::IDENTITY_TRANSFORM,
        };

        let mut s0 = Surface::new(fmt);
        s0.fill_rect(Rect::new(0, 0, 8, 8), &[1.0, 0.0, 0.0, 1.0]);
        let mut s2_cow = Surface::new(fmt);
        s2_cow.fill_rect(Rect::new(0, 0, 8, 8), &[0.0, 0.0, 1.0, 1.0]);
        let mut s3 = Surface::new(fmt);
        s3.fill_rect(Rect::new(0, 0, 8, 8), &[1.0, 1.0, 0.0, 1.0]);

        let k0_full = crate::linked_seq_cache::LinkedFrameKey::from_seq(&seq, 0, size, fmt, 1);
        let k0_half = crate::linked_seq_cache::LinkedFrameKey::from_seq(&seq, 0, size, fmt, 2);
        let k3_half = crate::linked_seq_cache::LinkedFrameKey::from_seq(&seq, 3, size, fmt, 2);
        crate::linked_seq_cache::insert_cached(k0_full, s0.clone());
        crate::linked_seq_cache::insert_cached(k0_half, s0.clone());
        crate::linked_seq_cache::insert_cached(k3_half, s3.clone());

        let mut v = VideoData::from_cels(vec![Cel::blank(fmt)], vec![VideoData::EMPTY; 4], 24.0);
        let mut c0 = Cel::blank(fmt);
        c0.linked_index = Some(0);
        let id0 = v.push_cel(c0);
        let mut c2 = Cel::blank(fmt);
        c2.linked_index = None;
        c2.surface = s2_cow.clone();
        let id2 = v.push_cel(c2);
        let mut c3 = Cel::blank(fmt);
        c3.linked_index = Some(3);
        let id3 = v.push_cel(c3);
        v.exposure[0] = id0;
        v.exposure[1] = VideoData::EMPTY;
        v.exposure[2] = id2;
        v.exposure[3] = id3;
        v.linked = Some(std::sync::Arc::new(seq));
        v.show_altered = true;

        let mut layer = Layer::raster("LinkedSeq", fmt);
        layer.video = Some(v);
        if let LayerContent::Raster(shown) = &mut layer.content {
            *shown = s0.clone();
        }
        let lid = layer.id;

        {
            let st = s.active_mut().unwrap();
            let mut doc = (*st.doc).clone();
            doc.layers.clear();
            let mut tl = Timeline::new(4, 24.0);
            tl.current = 0;
            doc.timeline = Some(tl);
            doc.layers.push(layer);
            crate::linked_seq_cache::set_preview_divisor(1);
            crate::linked_seq_cache::set_playback_active(false);
            crate::linked_seq_cache::set_direct_reduced_allowed(true);
            sync(&mut doc);
            st.doc = std::sync::Arc::new(doc);
        }

        // Start 1/2 direct reduced playback on frame 0 so direct_reduced_stale is marked.
        crate::linked_seq_cache::set_preview_divisor(2);
        crate::linked_seq_cache::set_playback_active(true);
        crate::linked_seq_cache::set_direct_reduced_allowed(true);
        {
            let mut doc = (*s.active().unwrap().doc).clone();
            assert!(crate::linked_seq_cache::can_use_direct_reduced_playback(&doc));
            sync(&mut doc);
            assert!(crate::linked_seq_cache::is_direct_reduced_stale(doc.id.0));

            // Step to blank frame 1: store must not write stale frame 0 pixels into blank cel 1.
            store(&mut doc);
            doc.timeline.as_mut().unwrap().current = 1;
            sync(&mut doc);
            assert!(crate::linked_seq_cache::can_use_direct_reduced_playback(&doc));
            assert_eq!(doc.layer(lid).unwrap().video.as_ref().unwrap().cel_at(1), Some(VideoData::EMPTY));

            // Calling store while parked on blank frame 1 with stale frame 0 content must keep cel 1 blank.
            store(&mut doc);
            assert_eq!(doc.layer(lid).unwrap().video.as_ref().unwrap().cel_at(1), Some(VideoData::EMPTY));
            s.active_mut().unwrap().doc = std::sync::Arc::new(doc);
        }

        // Stop playback on blank frame 1: resync calls store() first and must still leave cel 1 blank.
        crate::linked_seq_cache::set_playback_active(false);
        resync_linked_after_quality_change(&mut s);
        {
            let st = s.active().unwrap();
            let v_after = st.doc.layer(lid).unwrap().video.as_ref().unwrap();
            assert_eq!(v_after.cel_at(1), Some(VideoData::EMPTY), "stopping playback must not overwrite blank cel");
        }

        // Re-enter direct reduced playback with stale frame 0 content and step onto detached CoW frame 2.
        {
            let mut doc = (*s.active().unwrap().doc).clone();
            doc.timeline.as_mut().unwrap().current = 0;
            if let LayerContent::Raster(shown) = &mut doc.layer_mut(lid).unwrap().content {
                *shown = s0.clone();
            }
            crate::linked_seq_cache::note_layer_synced(doc.id.0, lid.0, &s0);
            crate::linked_seq_cache::set_playback_active(true);
            sync(&mut doc);
            assert!(crate::linked_seq_cache::is_direct_reduced_stale(doc.id.0));

            doc.timeline.as_mut().unwrap().current = 2;
            // Even before sync(), store() must not overwrite detached CoW cel 2 with stale frame 0 pixels.
            store(&mut doc);
            let cow_surf = &doc.layer(lid).unwrap().video.as_ref().unwrap().cel(id2).unwrap().surface;
            assert!(same_surface_tiles(cow_surf, &s2_cow), "detached CoW cel must not be overwritten by stale content");

            // (b) Detached CoW cel at current frame disables direct reduced playback.
            assert!(!crate::linked_seq_cache::can_use_direct_reduced_playback(&doc));
            sync(&mut doc);
            assert!(!crate::linked_seq_cache::is_direct_reduced_stale(doc.id.0));
            let LayerContent::Raster(shown_f2) = &doc.layer(lid).unwrap().content else {
                panic!("expected raster linked layer");
            };
            assert!(same_surface_tiles(shown_f2, &s2_cow), "sync on CoW frame must display painted CoW surface");

            // (c) Setting direct_reduced_allowed(false) forces normal sync during 1/2 playback.
            doc.timeline.as_mut().unwrap().current = 3;
            if let LayerContent::Raster(shown) = &mut doc.layer_mut(lid).unwrap().content {
                *shown = s0.clone();
            }
            crate::linked_seq_cache::set_direct_reduced_allowed(false);
            sync(&mut doc);
            let LayerContent::Raster(shown_f3) = &doc.layer(lid).unwrap().content else {
                panic!("expected raster linked layer");
            };
            assert!(same_surface_tiles(shown_f3, &s3), "disabling direct reduced gate must sync layer.content");
        }
    }
}
