//! Animated Pre-Comps: Smart Objects with [`PreCompTiming`] whose embedded `.pcraft` document is
//! evaluated non-destructively at the mapped child frame, with a shared bounded LRU cache across
//! instances and a nesting-depth / cycle guard.

use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError, Weak};

use photocraft_color::{BlendMode, PixelFormat};
use photocraft_doc::{
    Document, Layer, LayerContent, LayerId, MAX_GROUP_DEPTH, PreCompAfterEnd, PreCompTimeMode, PreCompTiming, SmartObject, SmartSource, Timeline,
};
use photocraft_geom::{Affine, Rect};
use photocraft_raster::Surface;
use serde_json::{Value, json};

use super::contents::commit_child;
use super::filters::{smart, smart_mut};
use super::placing::placement;
use super::rendering::apply_smart_filters;
use super::source::{buffer_to_surface, source_bytes};
use super::{bad, decode_source, encode_source, other, stack_cache};
use crate::commands::layer_param;
use crate::{EngineError, Result, Session};

/// Maximum legal nesting depth of Animated Pre-Comps.
pub const MAX_PRECOMP_DEPTH: usize = 4;

#[cfg(not(target_arch = "wasm32"))]
const DOC_CACHE_CAP: usize = 16;
#[cfg(target_arch = "wasm32")]
const DOC_CACHE_CAP: usize = 4;

#[cfg(not(target_arch = "wasm32"))]
const FRAME_CACHE_CAP: usize = 128;
#[cfg(not(target_arch = "wasm32"))]
const FRAME_CACHE_BYTES: usize = 256 << 20;
#[cfg(target_arch = "wasm32")]
const FRAME_CACHE_CAP: usize = 16;
#[cfg(target_arch = "wasm32")]
const FRAME_CACHE_BYTES: usize = 64 << 20;

const DIGEST_CACHE_CAP: usize = 64;

type FrameCacheKey = ([u8; 32], usize, PixelFormat);
type DigestCacheEntry = (Weak<Vec<u8>>, [u8; 32]);

struct DocCacheEntry {
    hash: [u8; 32],
    doc: Arc<Document>,
}

struct FrameCacheEntry {
    key: FrameCacheKey,
    surface: Arc<Surface>,
    bounds: Rect,
    bytes: usize,
}

static PRECOMP_DIGESTS: Mutex<Vec<DigestCacheEntry>> = Mutex::new(Vec::new());
static PRECOMP_DOC_CACHE: Mutex<Vec<DocCacheEntry>> = Mutex::new(Vec::new());
static PRECOMP_FRAME_CACHE: Mutex<Vec<FrameCacheEntry>> = Mutex::new(Vec::new());
static PRECOMP_RENDER_COUNT: AtomicU64 = AtomicU64::new(0);
#[cfg(test)]
static PRECOMP_DIGEST_COMPUTE_COUNT: AtomicU64 = AtomicU64::new(0);

/// Clears all cached decoded Pre-Comp documents, BLAKE3 digests, and rendered child frames.
pub fn purge_precomp_caches() {
    PRECOMP_DIGESTS.lock().unwrap_or_else(PoisonError::into_inner).clear();
    PRECOMP_DOC_CACHE.lock().unwrap_or_else(PoisonError::into_inner).clear();
    PRECOMP_FRAME_CACHE.lock().unwrap_or_else(PoisonError::into_inner).clear();
}

/// Computes or retrieves the memoized BLAKE3 digest for an `Arc<Vec<u8>>` Pre-Comp payload.
///
/// Prunes dead weak references first so freed allocations can never collide with a new `Arc`
/// allocated at the same address, matches live entries by pointer identity, and moves hits to the
/// MRU end of the bounded cache.
pub(crate) fn precomp_bytes_digest(bytes: &Arc<Vec<u8>>) -> [u8; 32] {
    let ptr = Arc::as_ptr(bytes);
    {
        let mut cache = PRECOMP_DIGESTS.lock().unwrap_or_else(PoisonError::into_inner);
        cache.retain(|(w, _)| w.strong_count() > 0);
        if let Some(pos) = cache.iter().position(|(w, _)| std::ptr::eq(w.as_ptr(), ptr)) {
            let entry = cache.remove(pos);
            let digest = entry.1;
            cache.push(entry);
            return digest;
        }
    }
    let digest = *blake3::hash(bytes).as_bytes();
    #[cfg(test)]
    PRECOMP_DIGEST_COMPUTE_COUNT.fetch_add(1, Ordering::Relaxed);
    let mut cache = PRECOMP_DIGESTS.lock().unwrap_or_else(PoisonError::into_inner);
    cache.retain(|(w, _)| w.strong_count() > 0 && !std::ptr::eq(w.as_ptr(), ptr));
    cache.push((Arc::downgrade(bytes), digest));
    while cache.len() > DIGEST_CACHE_CAP {
        cache.remove(0);
    }
    digest
}

/// Total child frames actually rendered on cache misses (monotonic counter for tests & diagnostics).
pub fn precomp_render_count() -> u64 {
    PRECOMP_RENDER_COUNT.load(Ordering::Relaxed)
}

/// Returns `(cached_frame_entries, total_actual_renders)` for deterministic cache verification.
pub fn precomp_frame_cache_stats() -> (usize, u64) {
    let entries = PRECOMP_FRAME_CACHE.lock().unwrap_or_else(PoisonError::into_inner).len();
    (entries, precomp_render_count())
}

fn cached_precomp_doc(file_name: &str, bytes: &[u8], hash: [u8; 32]) -> Result<Arc<Document>> {
    {
        let mut cache = PRECOMP_DOC_CACHE.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(pos) = cache.iter().position(|e| e.hash == hash) {
            let entry = cache.remove(pos);
            let doc = Arc::clone(&entry.doc);
            cache.push(entry);
            return Ok(doc);
        }
    }
    let decoded = Arc::new(decode_source(file_name, bytes)?);
    let mut cache = PRECOMP_DOC_CACHE.lock().unwrap_or_else(PoisonError::into_inner);
    cache.retain(|e| e.hash != hash);
    cache.push(DocCacheEntry { hash, doc: Arc::clone(&decoded) });
    while cache.len() > DOC_CACHE_CAP {
        cache.remove(0);
    }
    Ok(decoded)
}

fn cached_frame_get(key: &FrameCacheKey) -> Option<(Arc<Surface>, Rect)> {
    let mut cache = PRECOMP_FRAME_CACHE.lock().unwrap_or_else(PoisonError::into_inner);
    let pos = cache.iter().position(|e| e.key == *key)?;
    let entry = cache.remove(pos);
    let out = (Arc::clone(&entry.surface), entry.bounds);
    cache.push(entry);
    Some(out)
}

fn cached_frame_put(key: FrameCacheKey, surface: Arc<Surface>, bounds: Rect) {
    let bytes = stack_cache::surface_bytes(&surface);
    if bytes > FRAME_CACHE_BYTES {
        return;
    }
    let mut cache = PRECOMP_FRAME_CACHE.lock().unwrap_or_else(PoisonError::into_inner);
    cache.retain(|e| e.key != key);
    cache.push(FrameCacheEntry { key, surface, bounds, bytes });
    while cache.len() > FRAME_CACHE_CAP || cache.iter().map(|e| e.bytes).sum::<usize>() > FRAME_CACHE_BYTES {
        cache.remove(0);
    }
}

/// Inspects embedded Pre-Comp sources inside `layers` up to [`MAX_PRECOMP_DEPTH`], returning the
/// maximum nesting depth reached or an error if depth exceeds `MAX_PRECOMP_DEPTH` or a cycle is found.
fn max_layers_nesting_depth(
    meta: &photocraft_doc::Metadata,
    layers: &[Layer],
    visited_hashes: &mut Vec<[u8; 32]>,
    depth: usize,
) -> Result<usize> {
    let mut max_depth = depth;
    let mut stack: Vec<(&Layer, usize)> = layers.iter().map(|l| (l, 0usize)).collect();
    while let Some((layer, group_depth)) = stack.pop() {
        match &layer.content {
            LayerContent::Smart(sm) if sm.precomp.is_some() => {
                if depth >= MAX_PRECOMP_DEPTH {
                    return Err(other(format!("Animated Pre-Comp nesting cannot exceed {MAX_PRECOMP_DEPTH} levels")));
                }
                if let Some((file_name, bytes)) = source_bytes(meta, &sm.source) {
                    let hash = precomp_bytes_digest(&bytes);
                    if visited_hashes.contains(&hash) {
                        return Err(other("circular Animated Pre-Comp reference detected"));
                    }
                    let child_doc = cached_precomp_doc(&file_name, &bytes, hash)?;
                    visited_hashes.push(hash);
                    let sub_res = max_precomp_nesting_depth(&child_doc, visited_hashes, depth + 1);
                    visited_hashes.pop();
                    max_depth = max_depth.max(sub_res?);
                } else {
                    max_depth = max_depth.max(depth + 1);
                }
            }
            LayerContent::Group(g) if group_depth < MAX_GROUP_DEPTH => {
                for child in &g.children {
                    stack.push((child, group_depth + 1));
                }
            }
            _ => {}
        }
    }
    Ok(max_depth)
}

/// Inspects embedded Pre-Comp sources inside `doc` up to [`MAX_PRECOMP_DEPTH`].
pub(crate) fn max_precomp_nesting_depth(doc: &Document, visited_hashes: &mut Vec<[u8; 32]>, depth: usize) -> Result<usize> {
    max_layers_nesting_depth(&doc.metadata, &doc.layers, visited_hashes, depth)
}

fn render_precomp_frame_inner(
    file_name: &str,
    bytes: &[u8],
    hash: [u8; 32],
    child_frame: usize,
    fmt: PixelFormat,
    depth: usize,
    ancestors: &mut Vec<[u8; 32]>,
) -> Option<(Arc<Surface>, Rect)> {
    let key = (hash, child_frame, fmt);
    if let Some(hit) = cached_frame_get(&key) {
        return Some(hit);
    }
    let child_doc = cached_precomp_doc(file_name, bytes, hash).ok()?;
    let bounds = child_doc.bounds();
    let buf = if child_doc.has_video_layers() || child_doc.has_animated_precomps() {
        let mut owned = child_doc.frame_at(child_frame).into_owned();
        if owned.has_video_layers() {
            crate::video_cmds::resolve_linked_layers_at_blocking(&mut owned, child_frame);
        }
        if owned.has_animated_precomps() {
            ancestors.push(hash);
            sync_precomps_at_frame_inner(&mut owned, child_frame, depth + 1, ancestors);
            ancestors.pop();
        }
        photocraft_compose::render_at_frame(&owned, bounds, child_frame)
    } else {
        photocraft_compose::render_at_frame(&child_doc, bounds, child_frame)
    };
    let surface = Arc::new(buffer_to_surface(&buf, fmt));
    PRECOMP_RENDER_COUNT.fetch_add(1, Ordering::Relaxed);
    cached_frame_put(key, Arc::clone(&surface), bounds);
    Some((surface, bounds))
}

/// Renders one Animated Pre-Comp instance at `(parent_frame, parent_fps)`, sharing the cached child
/// frame across instances and applying any placement transform / perspective / warp / smart filters.
pub(crate) fn render_precomp_frame(
    doc: &Document,
    sm: &SmartObject,
    parent_frame: usize,
    parent_fps: f32,
    depth: usize,
    ancestors: &mut Vec<[u8; 32]>,
) -> Option<Surface> {
    let pc = sm.precomp?;
    let fmt = doc.pixel_format();
    let Some(cf) = pc.resolve_child_frame(parent_frame, parent_fps) else {
        return Some(Surface::new(fmt));
    };
    let (file_name, bytes) = source_bytes(&doc.metadata, &sm.source)?;
    let hash = precomp_bytes_digest(&bytes);
    if depth >= MAX_PRECOMP_DEPTH || ancestors.contains(&hash) {
        return Some(Surface::new(fmt));
    }
    let (cached, bounds) = render_precomp_frame_inner(&file_name, &bytes, hash, cf, fmt, depth, ancestors)?;
    let has_filters = sm.filters_enabled && sm.smart_filters.iter().any(|f| f.visible);
    let identity_place = sm.perspective.is_none() && sm.warp.is_none() && sm.transform == Affine::IDENTITY;
    if identity_place && !has_filters {
        return Some((*cached).clone());
    }
    let placed = if identity_place {
        (*cached).clone()
    } else {
        let h = placement(sm);
        if crate::transform_cmds::check_budget(bounds, &h, "smart object", fmt).is_err() {
            return None;
        }
        match &sm.perspective {
            Some(_) => photocraft_algo::warp::place_source_projective(&cached, bounds, &h, sm.warp.as_ref()).ok()?,
            None => photocraft_algo::warp::place_source(&cached, bounds, &sm.transform, sm.warp.as_ref()).ok()?,
        }
    };
    if has_filters {
        apply_smart_filters(&placed, sm, doc.bounds()).ok()
    } else {
        Some(placed)
    }
}

fn surfaces_share_tiles(a: &Surface, b: &Surface) -> bool {
    if a.format() != b.format() || a.default_bytes() != b.default_bytes() {
        return false;
    }
    let mut count = 0usize;
    for (coord, tile_a) in a.tiles() {
        count += 1;
        if !b.tile(*coord).is_some_and(|tile_b| Arc::ptr_eq(tile_a, tile_b)) {
            return false;
        }
    }
    count == b.tiles().count()
}

fn collect_active_matte_refs(layers: &[Layer]) -> HashSet<LayerId> {
    let mut refs = HashSet::new();
    let mut stack: Vec<(&Layer, usize, bool)> = layers.iter().map(|l| (l, 0usize, true)).collect();
    while let Some((layer, depth, ancestors_visible)) = stack.pop() {
        let eff_visible = ancestors_visible && layer.visible;
        if eff_visible {
            if let Some(tm) = &layer.track_matte
                && tm.is_active()
            {
                refs.insert(tm.source);
            }
            if let Some(fx) = layer.anim_fx.as_deref()
                && fx.enabled
                && let Some(mask) = &fx.motion_mask
                && mask.enabled
                && let Some(matte_id) = mask.matte_layer
            {
                refs.insert(matte_id);
            }
        }
        if let LayerContent::Group(g) = &layer.content
            && depth < MAX_GROUP_DEPTH
        {
            for child in &g.children {
                stack.push((child, depth + 1, eff_visible));
            }
        }
    }
    refs
}

fn collect_precomp_ids(layers: &[Layer], matte_refs: &HashSet<LayerId>) -> Vec<LayerId> {
    let mut out = Vec::new();
    let mut stack: Vec<(&Layer, usize, bool)> = layers.iter().map(|l| (l, 0usize, true)).collect();
    while let Some((layer, depth, ancestors_visible)) = stack.pop() {
        let eff_visible = (ancestors_visible && layer.visible) || matte_refs.contains(&layer.id);
        match &layer.content {
            LayerContent::Smart(sm) if sm.precomp.is_some() => {
                if eff_visible {
                    out.push(layer.id);
                }
            }
            LayerContent::Group(g) if depth < MAX_GROUP_DEPTH => {
                for child in &g.children {
                    stack.push((child, depth + 1, eff_visible));
                }
            }
            _ => {}
        }
    }
    out
}

fn sync_precomps_at_frame_inner(doc: &mut Document, frame: usize, depth: usize, ancestors: &mut Vec<[u8; 32]>) {
    if !doc.has_animated_precomps() {
        return;
    }
    let fps = doc.timeline.as_ref().map_or(24.0, |t| t.fps);
    let matte_refs = collect_active_matte_refs(&doc.layers);
    let ids = collect_precomp_ids(&doc.layers, &matte_refs);
    for id in ids {
        let rendered = doc.layer(id).and_then(|l| match &l.content {
            LayerContent::Smart(sm) if sm.precomp.is_some() => render_precomp_frame(doc, sm, frame, fps, depth, ancestors),
            _ => None,
        });
        if let Some(surface) = rendered
            && let Some(LayerContent::Smart(sm)) = doc.layer_mut(id).map(|l| &mut l.content)
            && sm.cache.as_ref().is_none_or(|cur| !surfaces_share_tiles(cur, &surface))
        {
            sm.cache = Some(surface);
        }
    }
}

/// Synchronizes every Animated Pre-Comp layer cache in `doc` to `frame`.
pub fn sync_precomps_at_frame(doc: &mut Document, frame: usize) {
    let mut ancestors = Vec::new();
    sync_precomps_at_frame_inner(doc, frame, 0, &mut ancestors);
}

// ---------- enablement & commands ----------

pub(super) fn has_precomp(s: &Session) -> std::result::Result<(), String> {
    let sm = super::active_smart(s)?;
    if sm.precomp.is_some() {
        Ok(())
    } else {
        Err("the active smart object is not an Animated Pre-Comp".into())
    }
}

fn has_nested_smart(layers: &[Layer]) -> bool {
    let mut stack: Vec<(&Layer, usize)> = layers.iter().map(|l| (l, 0usize)).collect();
    while let Some((layer, depth)) = stack.pop() {
        match &layer.content {
            LayerContent::Smart(_) => return true,
            LayerContent::Group(g) if depth < MAX_GROUP_DEPTH => {
                for child in &g.children {
                    stack.push((child, depth + 1));
                }
            }
            _ => {}
        }
    }
    false
}

fn compute_source_frames(layers: &[Layer], parent_duration: Option<usize>) -> usize {
    let mut max_span: Option<usize> = None;
    let mut bump = |n: usize| {
        if n > 0 {
            max_span = Some(max_span.map_or(n, |cur| cur.max(n)));
        }
    };
    let mut stack: Vec<(&Layer, usize)> = layers.iter().map(|l| (l, 0usize)).collect();
    while let Some((layer, depth)) = stack.pop() {
        if let Some(v) = &layer.video {
            if let Some((_, to)) = v.drawn_frame_span() {
                bump(to.saturating_add(1));
            } else if !v.exposure.is_empty() {
                bump(v.exposure.len());
            }
        }
        if let Some(m) = layer.anim_motion.as_deref()
            && let Some(max_k) = m.all_key_frames().into_iter().max()
        {
            bump((max_k as usize).saturating_add(1));
        }
        if let Some(p) = layer.anim_puppet.as_deref()
            && let Some(max_k) = p.all_key_frames().into_iter().max()
        {
            bump((max_k as usize).saturating_add(1));
        }
        match &layer.content {
            LayerContent::Smart(sm) => {
                if let Some(pc) = sm.precomp {
                    bump(pc.source_frames);
                }
            }
            LayerContent::Group(g) if depth < MAX_GROUP_DEPTH => {
                for child in &g.children {
                    stack.push((child, depth + 1));
                }
            }
            _ => {}
        }
    }
    let fallback = parent_duration.unwrap_or(24);
    max_span.unwrap_or(fallback).clamp(1, photocraft_doc::video::MAX_FRAMES)
}

fn build_precomp_layer(doc: &Document, name: &str, inner_layers: Vec<Layer>, outer_props: Option<&Layer>) -> Result<Layer> {
    let mut visited = Vec::new();
    let existing_depth = max_layers_nesting_depth(&doc.metadata, &inner_layers, &mut visited, 0)?;
    if existing_depth > MAX_PRECOMP_DEPTH - 1 {
        return Err(other(format!("Animated Pre-Comp nesting cannot exceed {MAX_PRECOMP_DEPTH} levels")));
    }

    let parent_fps = doc.timeline.as_ref().map_or(24.0, |t| t.fps);
    let parent_dur = doc.timeline.as_ref().map(|t| t.duration);
    let source_frames = compute_source_frames(&inner_layers, parent_dur);
    let mode = if parent_dur.is_some_and(|d| d > source_frames) {
        PreCompTimeMode::Loop
    } else {
        PreCompTimeMode::Play
    };

    let mut sub = Document::new(format!("{name}.pcraft"), doc.size, doc.mode, doc.depth);
    sub.resolution_dpi = doc.resolution_dpi;
    sub.icc_profile = doc.icc_profile.clone();
    sub.global_light = doc.global_light;
    sub.patterns = doc.patterns.clone();
    if has_nested_smart(&inner_layers) {
        sub.metadata.psd_global_blocks = doc.metadata.psd_global_blocks.clone();
    }
    sub.layers = inner_layers;
    sub.timeline = Some(Timeline::new(source_frames, parent_fps));
    crate::video_cmds::sync(&mut sub);

    let bytes = Arc::new(encode_source(&sub)?);
    let mut sm = SmartObject::new(SmartSource::Embedded { file_name: sub.name.clone(), bytes }, Affine::IDENTITY, None);
    let mut timing = PreCompTiming {
        mode,
        start_offset: 0,
        speed: 1.0,
        hold_frame: 0,
        source_frames,
        source_fps: parent_fps,
        play_after_end: PreCompAfterEnd::HoldLast,
    };
    timing.sanitize();
    sm.precomp = Some(timing);

    let mut out = Layer::new(name, LayerContent::Smart(sm));
    if let Some(orig) = outer_props {
        let is_bg = doc.is_background(orig.id);
        out.visible = orig.visible;
        out.opacity = orig.opacity;
        out.blend = if orig.blend == BlendMode::PassThrough { BlendMode::Normal } else { orig.blend };
        out.clipped = orig.clipped;
        out.label = orig.label;
        if !is_bg {
            out.locks = orig.locks;
        }
    }
    Ok(out)
}

fn retarget_layer_refs(doc: &mut Document, from: LayerId, to: LayerId) {
    let Some((fill_opacity, effects)) = doc.layer(to).map(|l| (l.fill_opacity, l.effects.clone())) else {
        return;
    };
    for comp in doc.layer_comps.iter_mut().chain(doc.last_document_state.as_mut()) {
        for state in comp.states.iter_mut().filter(|state| state.layer == from) {
            state.layer = to;
            if let Some(appearance) = &mut state.appearance {
                appearance.fill_opacity = fill_opacity;
                appearance.effects = effects.clone();
            }
        }
    }
    for def in doc.variables.defs.iter_mut().filter(|def| def.layer == from) {
        def.layer = to;
    }
    for slice in doc.slices.list.iter_mut().filter(|slice| slice.layer == Some(from)) {
        slice.layer = Some(to);
    }
}

pub(super) fn convert_to_precomp(s: &mut Session, p: &Value) -> Result<Value> {
    let ids = match crate::commands::explicit_layer(s, p)? {
        Some(id) => vec![id],
        None => crate::layer_multi_cmds::selected(s),
    };
    if ids.is_empty() {
        return Err(other("no layer selected"));
    }
    let new_id = s.edit("Convert to Animated Pre-Comp", |doc, active| {
        crate::video_cmds::store(doc);
        let ids = crate::layer_multi_cmds::top_level(doc, &ids);
        let top = *ids.last().ok_or_else(|| other("no layer selected"))?;
        let top_layer = doc.layer(top).ok_or(EngineError::NoLayer(top))?;
        let so = if let [only] = ids.as_slice() {
            let is_bg = doc.is_background(*only);
            let mut inner = top_layer.clone();
            inner.visible = true;
            inner.opacity = 1.0;
            inner.clipped = false;
            inner.locks = Default::default();
            if !(inner.is_group() && inner.blend == BlendMode::PassThrough) {
                inner.blend = BlendMode::Normal;
            }
            if is_bg {
                inner.name = "Layer 0".into();
            }
            let out_name = if is_bg { "Layer 0" } else { top_layer.name.as_str() };
            build_precomp_layer(doc, out_name, vec![inner], Some(top_layer))?
        } else {
            let mut children = Vec::with_capacity(ids.len());
            for &id in &ids {
                let mut child = doc.layer(id).cloned().ok_or(EngineError::NoLayer(id))?;
                if doc.is_background(id) {
                    child.name = "Layer 0".into();
                    child.locks = Default::default();
                }
                children.push(child);
            }
            build_precomp_layer(doc, &top_layer.name, children, None)?
        };
        let new_id = so.id;
        doc.insert_above(Some(top), so);
        for &id in &ids {
            doc.remove(id).ok_or(EngineError::NoLayer(id))?;
        }
        if let [only] = ids.as_slice() {
            retarget_layer_refs(doc, *only, new_id);
        }
        *active = Some(new_id);
        let cur = doc.timeline.as_ref().map_or(0, |t| t.current);
        sync_precomps_at_frame(doc, cur);
        Ok(new_id)
    })?;
    crate::layer_multi_cmds::reselect(s, vec![new_id], Some(new_id));
    Ok(json!({ "layer": new_id.0 }))
}

struct TimingPatch {
    mode: Option<PreCompTimeMode>,
    start_offset: Option<i32>,
    speed: Option<f32>,
    hold_frame: Option<usize>,
    after_end: Option<PreCompAfterEnd>,
    coalesce: bool,
}

fn parse_timing_patch(p: &Value) -> Result<TimingPatch> {
    const CMD: &str = "layer.smartObjects.setPreCompTiming";
    let mode = match p.get("mode") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => {
            Some(PreCompTimeMode::from_id(s).ok_or_else(|| bad(CMD, format!("unknown mode `{s}`")))?)
        }
        Some(v) => return Err(bad(CMD, format!("`mode` must be a string, got {v}"))),
    };
    let start_offset = match p.get("startOffset") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let n = v.as_i64().ok_or_else(|| bad(CMD, format!("`startOffset` must be an integer, got {v}")))?;
            Some(n.clamp(-100_000, 100_000) as i32)
        }
    };
    let speed = match p.get("speed") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let f = v
                .as_f64()
                .filter(|x| x.is_finite() && *x > 0.0)
                .ok_or_else(|| bad(CMD, format!("`speed` must be a finite positive number, got {v}")))?;
            Some((f as f32).clamp(0.05, 8.0))
        }
    };
    let hold_frame = match p.get("holdFrame") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let n = v
                .as_u64()
                .and_then(|u| usize::try_from(u).ok())
                .ok_or_else(|| bad(CMD, format!("`holdFrame` must be a non-negative integer, got {v}")))?;
            Some(n)
        }
    };
    let after_end = match p.get("afterEnd") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => {
            Some(PreCompAfterEnd::from_id(s).ok_or_else(|| bad(CMD, format!("unknown afterEnd `{s}`")))?)
        }
        Some(v) => return Err(bad(CMD, format!("`afterEnd` must be a string, got {v}"))),
    };
    let coalesce = match p.get("coalesce") {
        None | Some(Value::Null) | Some(Value::String(_)) => false,
        Some(Value::Bool(b)) => *b,
        Some(v) => return Err(bad(CMD, format!("`coalesce` must be a boolean or string, got {v}"))),
    };
    Ok(TimingPatch { mode, start_offset, speed, hold_frame, after_end, coalesce })
}

pub(super) fn set_precomp_timing(s: &mut Session, p: &Value) -> Result<Value> {
    let patch = parse_timing_patch(p)?;
    let id = layer_param(s, p)?;
    {
        let doc = &s.active().ok_or(EngineError::NoDocument)?.doc;
        if smart(doc, id)?.precomp.is_none() {
            return Err(other("the layer is not an Animated Pre-Comp"));
        }
    }
    let prev_coalesce = s.coalesce_request.clone();
    if patch.coalesce && s.coalesce_request.is_none() {
        s.coalesce_request = Some(format!("precomp-timing:{}", id.0));
    }
    let edit_res = s.edit("Pre-Comp Timing", |doc, _| {
        let sm = smart_mut(doc, id)?;
        let pc = sm.precomp.as_mut().ok_or_else(|| other("the layer is not an Animated Pre-Comp"))?;
        if let Some(m) = patch.mode {
            pc.mode = m;
        }
        if let Some(off) = patch.start_offset {
            pc.start_offset = off;
        }
        if let Some(sp) = patch.speed {
            pc.speed = sp;
        }
        if let Some(hf) = patch.hold_frame {
            pc.hold_frame = hf;
        }
        if let Some(ae) = patch.after_end {
            pc.play_after_end = ae;
        }
        pc.sanitize();
        let saved = *pc;
        let cur = doc.timeline.as_ref().map_or(0, |t| t.current);
        let fps = doc.timeline.as_ref().map_or(24.0, |t| t.fps);
        let mut ancestors = Vec::new();
        if let Some(rendered) = doc.layer(id).and_then(|l| match &l.content {
            LayerContent::Smart(sm) => render_precomp_frame(doc, sm, cur, fps, 0, &mut ancestors),
            _ => None,
        }) && let Some(LayerContent::Smart(sm)) = doc.layer_mut(id).map(|l| &mut l.content)
        {
            sm.cache = Some(rendered);
        }
        Ok(saved)
    });
    s.coalesce_request = prev_coalesce;
    let timing = edit_res?;
    Ok(json!({ "layer": id.0, "timing": timing }))
}

pub(super) fn save_and_return(s: &mut Session, _p: &Value) -> Result<Value> {
    let active_idx = s.active_index().ok_or(EngineError::NoDocument)?;
    let active_doc_id = s.documents().get(active_idx).ok_or(EngineError::NoDocument)?.doc.id;
    let link = s
        .smart_links
        .iter()
        .find(|l| l.child == active_doc_id)
        .copied()
        .ok_or_else(|| other("this document isn't smart object contents"))?;
    commit_child(s, active_idx)?;
    s.close(active_idx);
    if let Some(parent_idx) = s.documents().iter().position(|d| d.doc.id == link.parent) {
        s.set_active(parent_idx);
    }
    Ok(json!({ "returnedTo": link.parent.0, "layer": link.layer.0 }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use photocraft_doc::{LayerId, PreCompTimeMode};

    fn make_moving_animated_group(s: &mut Session) -> LayerId {
        s.execute("file.new", json!({"width": 32, "height": 16, "background": "transparent"})).unwrap();
        s.execute("timeline.create", json!({"duration": 8, "fps": 24.0})).unwrap();
        s.execute("layer.videoLayers.newBlankVideoLayer", json!({})).unwrap();
        let v1 = s.active().unwrap().active_layer.unwrap();
        // Frame 0 draws on far left (x=0..4), frame 1 at x=8..12, frame 2 at x=16..20, frame 3 on far right (x=24..28).
        for (f, (x, color)) in [(0usize, (0, "#ff0000")), (1, (8, "#00ff00")), (2, (16, "#0000ff")), (3, (24, "#ffff00"))] {
            s.execute("timeline.setFrame", json!({"frame": f})).unwrap();
            s.execute("select.rect", json!({"x": x, "y": 2, "width": 4, "height": 4})).unwrap();
            s.execute("edit.fill", json!({"color": color})).unwrap();
        }
        s.execute("select.deselect", json!({})).unwrap();
        s.execute("layer.new.layer", json!({})).unwrap();
        let static_accent = s.active().unwrap().active_layer.unwrap();
        s.execute("select.rect", json!({"x": 0, "y": 10, "width": 4, "height": 4})).unwrap();
        s.execute("edit.fill", json!({"color": "#ffffff"})).unwrap();
        s.execute("select.deselect", json!({})).unwrap();

        s.execute("layer.select", json!({"layer": v1.0})).unwrap();
        s.execute("layer.select", json!({"layer": static_accent.0, "mode": "add"})).unwrap();
        s.execute("layer.groupLayers", json!({})).unwrap();
        s.execute("timeline.setFrame", json!({"frame": 0})).unwrap();
        s.active().unwrap().active_layer.unwrap()
    }

    fn pixel_at(s: &Session, layer_id: LayerId, x: i32, y: i32) -> Vec<f32> {
        let doc = &s.active().unwrap().doc;
        let LayerContent::Smart(sm) = &doc.layer(layer_id).unwrap().content else { panic!("expected smart") };
        sm.cache.as_ref().expect("precomp cache").pixel(x, y)
    }

    fn assert_shared_cache_across_instances(s: &mut Session, pc1: LayerId) -> Vec<LayerId> {
        let mut instances = vec![pc1];
        for off in 1..4i32 {
            s.execute("layer.select", json!({"layer": pc1.0})).unwrap();
            let dup = s.execute("layer.duplicate", json!({})).unwrap();
            let id = LayerId(dup["layer"].as_u64().unwrap());
            s.execute("layer.smartObjects.setPreCompTiming", json!({"layer": id.0, "startOffset": off})).unwrap();
            instances.push(id);
        }
        assert_eq!(instances.len(), 4);

        purge_precomp_caches();
        let renders_before = precomp_render_count();
        for f in 0..6usize {
            s.execute("timeline.setFrame", json!({"frame": f})).unwrap();
        }
        let renders_delta = precomp_render_count().saturating_sub(renders_before);
        assert!(renders_delta <= 4, "4 instances across 6 frames must render <= 4 unique child frames, got {renders_delta}");
        assert!(precomp_frame_cache_stats().0 >= 1);
        instances
    }

    fn assert_save_and_return_updates_instances_and_decouples_unique(s: &mut Session, instances: &[LayerId]) {
        s.execute("layer.select", json!({"layer": instances[0].0})).unwrap();
        let unique_id = LayerId(s.execute("layer.smartObjects.newSmartObjectViaCopy", json!({})).unwrap()["layer"].as_u64().unwrap());
        s.execute("timeline.setFrame", json!({"frame": 0})).unwrap();

        let parent_id = s.active().unwrap().doc.id;
        let history_before = s.active().unwrap().history.past_len();
        s.execute("layer.smartObjects.editContents", json!({"layer": instances[0].0})).unwrap();
        assert_eq!(s.documents().len(), 2);
        s.execute("timeline.setFrame", json!({"frame": 0})).unwrap();
        s.execute("layer.new.layer", json!({})).unwrap();
        s.execute("select.rect", json!({"x": 10, "y": 10, "width": 4, "height": 4})).unwrap();
        s.execute("edit.fill", json!({"color": "#ff00ff"})).unwrap();
        s.execute("select.deselect", json!({})).unwrap();

        s.execute("layer.smartObjects.saveAndReturn", json!({})).unwrap();
        assert_eq!((s.documents().len(), s.active().unwrap().doc.id), (1, parent_id));
        assert_eq!(s.active().unwrap().history.past_len(), history_before + 1);

        for (idx, &inst_id) in instances.iter().enumerate() {
            s.execute("timeline.setFrame", json!({"frame": idx})).unwrap();
            let px = pixel_at(s, inst_id, 12, 12);
            assert!(px[0] > 0.9 && px[1] < 0.1 && px[2] > 0.9 && px[3] > 0.9, "instance {idx} updated: {px:?}");
        }
        s.execute("timeline.setFrame", json!({"frame": 0})).unwrap();
        assert!(pixel_at(s, unique_id, 12, 12)[3] < 0.1, "Make Unique copy must stay decoupled");

        s.execute("edit.undo", json!({})).unwrap();
        for (idx, &inst_id) in instances.iter().enumerate() {
            s.execute("timeline.setFrame", json!({"frame": idx})).unwrap();
            assert!(pixel_at(s, inst_id, 12, 12)[3] < 0.1, "atomic undo must revert instance {idx}");
        }
    }

    #[test]
    fn precomp_convert_preserves_full_canvas_shares_frame_cache_and_updates_all_instances_on_save_and_return() {
        let mut s = Session::new();
        let group_id = make_moving_animated_group(&mut s);

        let res = s.execute("layer.smartObjects.convertToPreComp", json!({"layer": group_id.0})).unwrap();
        let pc1 = LayerId(res["layer"].as_u64().unwrap());

        {
            let doc = &s.active().unwrap().doc;
            let LayerContent::Smart(sm) = &doc.layer(pc1).unwrap().content else { panic!("expected smart") };
            assert_eq!(sm.transform, Affine::IDENTITY);
            let timing = sm.precomp.expect("precomp timing");
            assert_eq!((timing.source_frames, timing.mode), (4, PreCompTimeMode::Loop));
        }
        s.execute("timeline.setFrame", json!({"frame": 3})).unwrap();
        let px_f3 = pixel_at(&s, pc1, 26, 4);
        assert!(px_f3[0] > 0.9 && px_f3[1] > 0.9 && px_f3[3] > 0.9, "frame 3 pixel unclipped: {px_f3:?}");

        let instances = assert_shared_cache_across_instances(&mut s, pc1);
        assert_save_and_return_updates_instances_and_decouples_unique(&mut s, &instances);
    }

    fn make_two_frame_video_session() -> Session {
        let mut s = Session::new();
        s.execute("file.new", json!({"width": 16, "height": 16, "background": "transparent"})).unwrap();
        s.execute("timeline.create", json!({"duration": 4, "fps": 24.0})).unwrap();
        s.execute("layer.videoLayers.newBlankVideoLayer", json!({})).unwrap();
        for (f, color) in [(0usize, "#ff0000"), (1, "#00ff00")] {
            s.execute("timeline.setFrame", json!({"frame": f})).unwrap();
            s.execute("select.rect", json!({"x": 2, "y": 2, "width": 4, "height": 4})).unwrap();
            s.execute("edit.fill", json!({"color": color})).unwrap();
        }
        s.execute("select.deselect", json!({})).unwrap();
        s
    }

    #[test]
    fn precomp_rejects_excessive_nesting_depth_and_unpack_restores_animation() {
        let mut s = make_two_frame_video_session();
        s.execute("timeline.setFrame", json!({"frame": 1})).unwrap();
        let mut cur_id = s.active().unwrap().active_layer.unwrap();
        for level in 1..=MAX_PRECOMP_DEPTH {
            let r = s
                .execute("layer.smartObjects.convertToPreComp", json!({"layer": cur_id.0}))
                .unwrap_or_else(|e| panic!("nesting level {level} should succeed: {e}"));
            cur_id = LayerId(r["layer"].as_u64().unwrap());
        }
        assert!(s.execute("layer.smartObjects.convertToPreComp", json!({"layer": cur_id.0})).is_err());

        let mut s2 = make_two_frame_video_session();
        let pc = LayerId(s2.execute("layer.smartObjects.convertToPreComp", json!({})).unwrap()["layer"].as_u64().unwrap());
        s2.execute("timeline.setFrame", json!({"frame": 1})).unwrap();
        let unpacked = LayerId(s2.execute("layer.smartObjects.convertToLayers", json!({"layer": pc.0})).unwrap()["layer"].as_u64().unwrap());
        let doc = &s2.active().unwrap().doc;
        let layer = doc.layer(unpacked).expect("unpacked layer");
        assert!(layer.video.is_some(), "unpacked Pre-Comp must restore live animated VideoData");
        let px = layer.surface().expect("video raster surface").pixel(3, 3);
        assert!(px[1] > 0.9 && px[0] < 0.1, "unpacked layer must sync to parent playhead frame 1 (green): {px:?}");
    }

    #[test]
    fn precomp_digest_cache_avoids_rehash_and_hidden_unused_precomp_skips_render() {
        let mut s = make_two_frame_video_session();
        let pc = LayerId(s.execute("layer.smartObjects.convertToPreComp", json!({})).unwrap()["layer"].as_u64().unwrap());

        // Hide the Pre-Comp with no active Track Matte or Motion Mask referencing it.
        s.execute("layer.setProps", json!({"layer": pc.0, "visible": false})).unwrap();
        purge_precomp_caches();
        let renders_before = precomp_render_count();
        s.execute("timeline.setFrame", json!({"frame": 0})).unwrap();
        s.execute("timeline.setFrame", json!({"frame": 1})).unwrap();
        assert_eq!(
            precomp_render_count(),
            renders_before,
            "hidden unreferenced Pre-Comp must not render or pollute PRECOMP_FRAME_CACHE"
        );

        // Add a visible layer using the hidden Pre-Comp as an active Alpha Track Matte source.
        s.execute("layer.new.layer", json!({})).unwrap();
        let target_id = s.active().unwrap().active_layer.unwrap();
        {
            let st = s.active_mut().unwrap();
            let doc = Arc::make_mut(&mut st.doc);
            doc.layer_mut(target_id).unwrap().track_matte =
                Some(photocraft_doc::TrackMatte::new(photocraft_doc::TrackMatteMode::Alpha, pc));
        }

        purge_precomp_caches();
        let renders_before_matte = precomp_render_count();
        let digests_before = PRECOMP_DIGEST_COMPUTE_COUNT.load(Ordering::Relaxed);
        s.execute("timeline.setFrame", json!({"frame": 0})).unwrap();
        assert!(
            precomp_render_count() > renders_before_matte,
            "hidden Pre-Comp referenced by an active Track Matte must render"
        );
        let digests_after_first = PRECOMP_DIGEST_COMPUTE_COUNT.load(Ordering::Relaxed);
        assert!(digests_after_first > digests_before, "first sync computes BLAKE3 digest");

        // Repeated syncs across frames reuse the memoized weak-pointer BLAKE3 digest without rehashing.
        for f in [1usize, 0, 1, 0] {
            s.execute("timeline.setFrame", json!({"frame": f})).unwrap();
        }
        assert_eq!(
            PRECOMP_DIGEST_COMPUTE_COUNT.load(Ordering::Relaxed),
            digests_after_first,
            "repeated syncs on the same embedded Arc<Vec<u8>> must reuse memoized BLAKE3 digest"
        );
    }

    #[test]
    fn precomp_only_scene_navigation_reports_damage_activates_cache_and_respects_after_end_and_hold_offset() {
        use photocraft_doc::PreCompAfterEnd;

        let mut s = make_two_frame_video_session();
        let pc = LayerId(s.execute("layer.smartObjects.convertToPreComp", json!({})).unwrap()["layer"].as_u64().unwrap());
        assert!(!s.active().unwrap().doc.has_video_layers(), "scene must be Pre-Comp-only");
        assert!(s.active().unwrap().doc.has_animated_precomps());

        // 1) Navigation on a Pre-Comp-only scene must report full-canvas damage (None), never Rect::EMPTY.
        s.execute("timeline.setFrame", json!({"frame": 1})).unwrap();
        assert!(s.active().unwrap().last_damage.is_none(), "timeline.setFrame must not return Some(Rect::EMPTY)");
        s.execute("timeline.nextFrame", json!({})).unwrap();
        assert!(s.active().unwrap().last_damage.is_none(), "timeline.nextFrame must not return Some(Rect::EMPTY)");

        // 2) smarts_cmp / step_damage detects PreCompTiming edits even if cache wasn't compared.
        let before_doc = s.active().unwrap().doc.clone();
        let past_before = s.active().unwrap().history.past_len();
        s.execute(
            "layer.smartObjects.setPreCompTiming",
            json!({"layer": pc.0, "mode": "play", "afterEnd": "blank", "startOffset": 1, "coalesce": true}),
        )
        .unwrap();
        s.execute(
            "layer.smartObjects.setPreCompTiming",
            json!({"layer": pc.0, "startOffset": 2, "coalesce": true}),
        )
        .unwrap();
        assert_eq!(
            s.active().unwrap().history.past_len(),
            past_before + 1,
            "continuous coalesced Pre-Comp offset drags must produce 1 Undo step"
        );
        let after_doc = s.active().unwrap().doc.clone();
        assert_ne!(
            crate::layer_multi_cmds::step_damage(&before_doc, &after_doc),
            Some(photocraft_geom::Rect::EMPTY),
            "step_damage / smarts_cmp must detect PreCompTiming changes"
        );

        // 3) Play + Blank returns None past source_frames (and before offset); HoldFrame returns None before positive start_offset.
        let timing_play_blank = PreCompTiming {
            source_frames: 3,
            source_fps: 24.0,
            mode: PreCompTimeMode::Play,
            start_offset: 2,
            speed: 1.0,
            hold_frame: 1,
            play_after_end: PreCompAfterEnd::Blank,
        };
        assert_eq!(timing_play_blank.resolve_child_frame(1, 24.0), None);
        assert_eq!(timing_play_blank.resolve_child_frame(2, 24.0), Some(0));
        assert_eq!(timing_play_blank.resolve_child_frame(4, 24.0), Some(2));
        assert_eq!(timing_play_blank.resolve_child_frame(5, 24.0), None);

        let timing_hold = PreCompTiming {
            source_frames: 3,
            source_fps: 24.0,
            mode: PreCompTimeMode::HoldFrame,
            start_offset: 2,
            speed: 1.0,
            hold_frame: 1,
            play_after_end: PreCompAfterEnd::HoldLast,
        };
        assert_eq!(timing_hold.resolve_child_frame(0, 24.0), None);
        assert_eq!(timing_hold.resolve_child_frame(1, 24.0), None);
        assert_eq!(timing_hold.resolve_child_frame(2, 24.0), Some(1));
        assert_eq!(timing_hold.resolve_child_frame(6, 24.0), Some(1));
    }
}
