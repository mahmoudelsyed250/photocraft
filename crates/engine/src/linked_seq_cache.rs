//! Thread-safe bounded LRU cache and async latest-wins streamer for `LinkedSequence` frames.
//!
//! Keeps memory usage strictly bounded at [`LINKED_CACHE_MAX_BYTES`] (384 MiB) regardless of
//! sequence length (10,000+ frames), supports `Full` / `Half` / `Quarter` preview divisors via
//! lock-free `AtomicU8`, and decodes/warps into true canvas coordinates so every brush, effect,
//! and compositor path works transparently.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError};

use photocraft_algo::transform::{Homography, Interp, warp_surface, warp_surface_clipped};
use photocraft_color::PixelFormat;
use photocraft_doc::LinkedSequence;
use photocraft_geom::{Rect, Size};
use photocraft_raster::Surface;

use crate::{EngineError, Result};

/// Maximum memory retained by the global linked-sequence frame cache (384 MiB).
pub const LINKED_CACHE_MAX_BYTES: usize = 384 * 1024 * 1024;

/// Maximum number of per-layer synced-surface entries tracked to avoid false Copy-on-Write.
const MAX_SYNCED_RECORDS: usize = 256;

/// Preview downsampling level for linked-sequence playback and scrubbing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PreviewQuality {
    Full = 1,
    Half = 2,
    Quarter = 4,
}

impl PreviewQuality {
    pub fn divisor(self) -> u8 {
        self as u8
    }

    pub fn from_divisor(div: u8) -> Self {
        match normalize_divisor(div) {
            4 => Self::Quarter,
            2 => Self::Half,
            _ => Self::Full,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Half => "half",
            Self::Quarter => "quarter",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "full" | "1" => Some(Self::Full),
            "half" | "1/2" | "2" => Some(Self::Half),
            "quarter" | "1/4" | "4" => Some(Self::Quarter),
            _ => None,
        }
    }
}

static PREVIEW_DIVISOR: AtomicU8 = AtomicU8::new(1);
static PLAYBACK_ACTIVE: AtomicBool = AtomicBool::new(false);

type RepaintCb = Arc<dyn Fn() + Send + Sync>;

fn repaint_notifier() -> &'static Mutex<Option<RepaintCb>> {
    static NOTIFIER: OnceLock<Mutex<Option<RepaintCb>>> = OnceLock::new();
    NOTIFIER.get_or_init(|| Mutex::new(None))
}

/// Registers a UI repaint callback invoked whenever a background linked-frame decode finishes.
pub fn set_repaint_notifier(cb: Arc<dyn Fn() + Send + Sync>) {
    let mut guard = repaint_notifier().lock().unwrap_or_else(PoisonError::into_inner);
    *guard = Some(cb);
}

fn notify_repaint() {
    let cb = repaint_notifier().lock().unwrap_or_else(PoisonError::into_inner).clone();
    if let Some(cb) = cb {
        cb();
    }
}

/// Updates whether timeline playback is currently running so async decode requests avoid
/// cancelling in-flight frames.
pub fn set_playback_active(active: bool) {
    PLAYBACK_ACTIVE.store(active, Ordering::Release);
}

/// Returns `true` when timeline playback is currently active.
pub fn is_playback_active() -> bool {
    PLAYBACK_ACTIVE.load(Ordering::Acquire)
}

/// Clamps any divisor to a supported preview divisor (`1`, `2`, or `4`).
pub fn normalize_divisor(div: u8) -> u8 {
    if div >= 4 {
        4
    } else if div >= 2 {
        2
    } else {
        1
    }
}

/// Active global linked-sequence preview divisor (`1` = Full, `2` = Half, `4` = Quarter).
pub fn preview_divisor() -> u8 {
    normalize_divisor(PREVIEW_DIVISOR.load(Ordering::Acquire))
}

/// Active global [`PreviewQuality`].
pub fn preview_quality() -> PreviewQuality {
    PreviewQuality::from_divisor(preview_divisor())
}

/// Updates the global linked-sequence preview divisor (`1`, `2`, or `4`).
pub fn set_preview_divisor(div: u8) {
    PREVIEW_DIVISOR.store(normalize_divisor(div), Ordering::Release);
}

/// Updates the global [`PreviewQuality`].
pub fn set_preview_quality(quality: PreviewQuality) {
    set_preview_divisor(quality.divisor());
}

fn canon_f64_bits(v: f64) -> u64 {
    if !v.is_finite() || v == 0.0 {
        0.0f64.to_bits()
    } else {
        v.to_bits()
    }
}

fn compute_base_dir_hash(seq: &LinkedSequence, file_index: u32) -> u64 {
    let mut hasher = blake3::Hasher::new();
    hasher.update(seq.base_dir.as_bytes());
    hasher.update(&[0]);
    if let Some(rel) = seq.files.get(file_index as usize) {
        hasher.update(rel.as_bytes());
    }
    let digest = hasher.finalize();
    let bytes = digest.as_bytes();
    u64::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7]])
}

/// Cache key uniquely identifying a decoded, placed, and transformed linked frame.
///
/// Any change to document dimensions, pixel format, alignment, scale, non-destructive affine
/// `transform`, or `preview_divisor` immediately produces a distinct key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LinkedFrameKey {
    pub base_dir_hash: u64,
    pub file_index: u32,
    pub doc_w: u32,
    pub doc_h: u32,
    pub fmt_mode: u8,
    pub fmt_sample: u8,
    pub fmt_alpha: bool,
    pub center_align: bool,
    pub scale_bits: u64,
    pub transform_bits: [u64; 6],
    pub preview_divisor: u8,
    pub high_quality: bool,
}

impl LinkedFrameKey {
    pub fn from_seq(
        seq: &LinkedSequence,
        file_index: u32,
        doc_size: Size,
        target_fmt: PixelFormat,
        preview_divisor: u8,
    ) -> Self {
        Self::from_seq_with_quality(seq, file_index, doc_size, target_fmt, preview_divisor, false)
    }

    pub fn from_seq_with_quality(
        seq: &LinkedSequence,
        file_index: u32,
        doc_size: Size,
        target_fmt: PixelFormat,
        preview_divisor: u8,
        high_quality: bool,
    ) -> Self {
        let scale = if seq.scale.is_finite() { seq.scale.clamp(0.05, 1.0) } else { 1.0 };
        Self {
            base_dir_hash: compute_base_dir_hash(seq, file_index),
            file_index,
            doc_w: doc_size.width,
            doc_h: doc_size.height,
            fmt_mode: target_fmt.mode as u8,
            fmt_sample: target_fmt.sample as u8,
            fmt_alpha: target_fmt.alpha,
            center_align: seq.center_align,
            scale_bits: canon_f64_bits(scale),
            transform_bits: seq.transform.map(canon_f64_bits),
            preview_divisor: normalize_divisor(preview_divisor),
            high_quality,
        }
    }

    pub fn with_high_quality(mut self, high_quality: bool) -> Self {
        self.high_quality = high_quality;
        self
    }
}

struct CacheEntry {
    surface: Surface,
    bytes: usize,
    last_used: u64,
}

struct LruInner {
    entries: HashMap<LinkedFrameKey, CacheEntry>,
    order: BTreeMap<u64, LinkedFrameKey>,
    total_bytes: usize,
    max_bytes: usize,
    tick: u64,
}

impl LruInner {
    fn new(max_bytes: usize) -> Self {
        Self {
            entries: HashMap::new(),
            order: BTreeMap::new(),
            total_bytes: 0,
            max_bytes: max_bytes.max(1024),
            tick: 0,
        }
    }

    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1);
        self.tick
    }

    fn evict_to_budget(&mut self) {
        while self.total_bytes > self.max_bytes && self.entries.len() > 1 {
            let Some((&oldest_tick, &oldest_key)) = self.order.first_key_value() else {
                break;
            };
            self.order.remove(&oldest_tick);
            if let Some(removed) = self.entries.remove(&oldest_key) {
                self.total_bytes = self.total_bytes.saturating_sub(removed.bytes);
            }
        }
    }
}

/// Thread-safe LRU cache of decoded `LinkedSequence` surfaces bounded by byte budget.
pub struct LinkedFrameCache {
    inner: Mutex<LruInner>,
}

impl LinkedFrameCache {
    pub fn with_max_bytes(max_bytes: usize) -> Self {
        Self { inner: Mutex::new(LruInner::new(max_bytes)) }
    }

    fn surface_bytes(surface: &Surface) -> usize {
        let tile_bytes = photocraft_raster::stored_tiles_bytes(surface.tile_count() as u64, &surface.format());
        usize::try_from(tile_bytes).unwrap_or(usize::MAX).max(256)
    }

    pub fn contains(&self, key: &LinkedFrameKey) -> bool {
        let inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        inner.entries.contains_key(key)
    }

    pub fn get(&self, key: &LinkedFrameKey) -> Option<Surface> {
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        let new_tick = inner.next_tick();
        let entry = inner.entries.get_mut(key)?;
        let old_tick = entry.last_used;
        entry.last_used = new_tick;
        let out = entry.surface.clone();
        inner.order.remove(&old_tick);
        inner.order.insert(new_tick, *key);
        Some(out)
    }

    pub fn insert(&self, key: LinkedFrameKey, surface: Surface) {
        let bytes = Self::surface_bytes(&surface);
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        let tick = inner.next_tick();
        if let Some(old) = inner.entries.remove(&key) {
            inner.order.remove(&old.last_used);
            inner.total_bytes = inner.total_bytes.saturating_sub(old.bytes);
        }
        inner.total_bytes = inner.total_bytes.saturating_add(bytes);
        inner.entries.insert(key, CacheEntry { surface, bytes, last_used: tick });
        inner.order.insert(tick, key);
        inner.evict_to_budget();
    }

    pub fn clear(&self) {
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        inner.entries.clear();
        inner.order.clear();
        inner.total_bytes = 0;
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner).entries.len()
    }

    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[cfg(test)]
    pub fn total_bytes(&self) -> usize {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner).total_bytes
    }
}

fn global_cache() -> &'static LinkedFrameCache {
    static CACHE: OnceLock<LinkedFrameCache> = OnceLock::new();
    CACHE.get_or_init(|| LinkedFrameCache::with_max_bytes(LINKED_CACHE_MAX_BYTES))
}

/// Immediate O(1) non-blocking check whether a linked frame surface is cached without cloning
/// the `Surface` or modifying LRU eviction order.
pub fn is_cached(
    seq: &LinkedSequence,
    file_index: u32,
    doc_size: Size,
    target_fmt: PixelFormat,
    preview_divisor: u8,
) -> bool {
    let key = LinkedFrameKey::from_seq(seq, file_index, doc_size, target_fmt, preview_divisor);
    global_cache().contains(&key)
}

/// Immediate O(1) non-blocking lookup of a cached linked frame surface.
pub fn lookup_cached(
    seq: &LinkedSequence,
    file_index: u32,
    doc_size: Size,
    target_fmt: PixelFormat,
    preview_divisor: u8,
) -> Option<Surface> {
    let key = LinkedFrameKey::from_seq(seq, file_index, doc_size, target_fmt, preview_divisor);
    global_cache().get(&key)
}

/// Inserts a decoded surface into the global bounded LRU cache.
pub fn insert_cached(key: LinkedFrameKey, surface: Surface) {
    global_cache().insert(key, surface);
}

/// Clears all entries from the global linked-frame cache.
pub fn clear_cache() {
    global_cache().clear();
}

// ---------- Synced surface tracking (prevents false Copy-on-Write while scrubbing) ----------

struct SyncedRecord {
    surface: Surface,
    tick: u64,
}

#[derive(Default)]
struct SyncedTracker {
    entries: HashMap<(u64, u64), SyncedRecord>,
    tick: u64,
}

fn synced_tracker() -> &'static Mutex<SyncedTracker> {
    static TRACKER: OnceLock<Mutex<SyncedTracker>> = OnceLock::new();
    TRACKER.get_or_init(|| Mutex::new(SyncedTracker::default()))
}

pub(crate) fn same_surface_tiles(a: &Surface, b: &Surface) -> bool {
    a.format() == b.format()
        && a.default_bytes() == b.default_bytes()
        && a.tile_count() == b.tile_count()
        && a.tiles().zip(b.tiles()).all(|((ca, ta), (cb, tb))| ca == cb && Arc::ptr_eq(ta, tb))
}

pub(crate) fn note_layer_synced(doc_id: u64, layer_id: u64, surface: &Surface) {
    let mut tracker = synced_tracker().lock().unwrap_or_else(PoisonError::into_inner);
    tracker.tick = tracker.tick.wrapping_add(1);
    let tick = tracker.tick;
    tracker.entries.insert((doc_id, layer_id), SyncedRecord { surface: surface.clone(), tick });
    if tracker.entries.len() > MAX_SYNCED_RECORDS
        && let Some(oldest) = tracker.entries.iter().min_by_key(|(_, rec)| rec.tick).map(|(&k, _)| k)
    {
        tracker.entries.remove(&oldest);
    }
}

pub(crate) fn is_unmodified_synced_surface(doc_id: u64, layer_id: u64, surface: &Surface) -> bool {
    let tracker = synced_tracker().lock().unwrap_or_else(PoisonError::into_inner);
    tracker.entries.get(&(doc_id, layer_id)).is_some_and(|rec| same_surface_tiles(&rec.surface, surface))
}

pub(crate) fn clear_layer_synced(doc_id: u64, layer_id: u64) {
    let mut tracker = synced_tracker().lock().unwrap_or_else(PoisonError::into_inner);
    tracker.entries.remove(&(doc_id, layer_id));
}

// ---------- Synchronous decode + placement + non-destructive transform ----------

/// Resolves a relative or absolute frame path against `LinkedSequence::base_dir`.
pub fn resolve_linked_path(base_dir: &str, rel: &str) -> PathBuf {
    let rel_path = Path::new(rel);
    if base_dir.is_empty() || rel_path.is_absolute() {
        rel_path.to_path_buf()
    } else {
        Path::new(base_dir).join(rel_path)
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn affine_to_homography(m: [f64; 6]) -> Homography {
    // Affine [a, b, c, d, e, f] -> Homography [a, c, e, b, d, f, 0, 0, 1].
    Homography([m[0], m[2], m[4], m[1], m[3], m[5], 0.0, 0.0, 1.0])
}

#[cfg(not(target_arch = "wasm32"))]
fn has_non_identity_transform(seq: &LinkedSequence) -> bool {
    seq.transform.iter().zip(LinkedSequence::IDENTITY_TRANSFORM).any(|(a, b)| (a - b).abs() > 1e-9)
}

/// Returns `Some((tx, ty))` when `m` represents an integer-aligned pure translation
/// (`a ≈ 1, b ≈ 0, c ≈ 0, d ≈ 1`, with `e, f` within `1e-3` of whole integers), allowing
/// direct placement without invoking `warp_surface`.
pub fn is_pure_translation(m: [f64; 6]) -> Option<(i32, i32)> {
    if !m.iter().all(|v| v.is_finite()) {
        return None;
    }
    if (m[0] - 1.0).abs() >= 1e-6
        || m[1].abs() >= 1e-6
        || m[2].abs() >= 1e-6
        || (m[3] - 1.0).abs() >= 1e-6
    {
        return None;
    }
    let tx_r = m[4].round();
    let ty_r = m[5].round();
    if (m[4] - tx_r).abs() >= 1e-3 || (m[5] - ty_r).abs() >= 1e-3 {
        return None;
    }
    let limit = f64::from(i32::MAX / 2);
    if tx_r.abs() > limit || ty_r.abs() > limit {
        return None;
    }
    Some((tx_r as i32, ty_r as i32))
}

#[inline]
fn rgba_u32_at(src: &[u8], sw: usize, sx: usize, sy: usize) -> [u32; 4] {
    let off = (sy * sw + sx) * 4;
    match src.get(off..off + 4) {
        Some(&[r, g, b, a]) => [u32::from(r), u32::from(g), u32::from(b), u32::from(a)],
        _ => [0, 0, 0, 0],
    }
}

fn downscale_rgba8_div2(sw: usize, sh: usize, src: &[u8]) -> (u32, u32, Vec<u8>) {
    let pw = (sw / 2).max(1);
    let ph = (sh / 2).max(1);
    let mut out = Vec::with_capacity(pw * ph * 4);
    for y in 0..ph {
        let sy0 = (y * 2).min(sh - 1);
        let sy1 = (sy0 + 1).min(sh - 1);
        for x in 0..pw {
            let sx0 = (x * 2).min(sw - 1);
            let sx1 = (sx0 + 1).min(sw - 1);
            let p00 = rgba_u32_at(src, sw, sx0, sy0);
            let p01 = rgba_u32_at(src, sw, sx1, sy0);
            let p10 = rgba_u32_at(src, sw, sx0, sy1);
            let p11 = rgba_u32_at(src, sw, sx1, sy1);
            out.extend_from_slice(&[
                ((p00[0] + p01[0] + p10[0] + p11[0] + 2) >> 2) as u8,
                ((p00[1] + p01[1] + p10[1] + p11[1] + 2) >> 2) as u8,
                ((p00[2] + p01[2] + p10[2] + p11[2] + 2) >> 2) as u8,
                ((p00[3] + p01[3] + p10[3] + p11[3] + 2) >> 2) as u8,
            ]);
        }
    }
    (pw as u32, ph as u32, out)
}

fn downscale_rgba8_div4(sw: usize, sh: usize, src: &[u8]) -> (u32, u32, Vec<u8>) {
    let pw = (sw / 4).max(1);
    let ph = (sh / 4).max(1);
    let mut out = Vec::with_capacity(pw * ph * 4);
    for y in 0..ph {
        let base_y = y * 4;
        for x in 0..pw {
            let base_x = x * 4;
            let mut sum = [0u32; 4];
            for oy in 0..4 {
                let sy = (base_y + oy).min(sh - 1);
                for ox in 0..4 {
                    let sx = (base_x + ox).min(sw - 1);
                    let px = rgba_u32_at(src, sw, sx, sy);
                    sum[0] += px[0];
                    sum[1] += px[1];
                    sum[2] += px[2];
                    sum[3] += px[3];
                }
            }
            out.extend_from_slice(&[
                ((sum[0] + 8) >> 4) as u8,
                ((sum[1] + 8) >> 4) as u8,
                ((sum[2] + 8) >> 4) as u8,
                ((sum[3] + 8) >> 4) as u8,
            ]);
        }
    }
    (pw as u32, ph as u32, out)
}

/// Pure-integer preview downscaler (`div = 2` averages 2x2 blocks, `div = 4` averages 4x4 blocks).
pub(crate) fn downscale_rgba8_fast_div(w: u32, h: u32, src: &[u8], div: u8) -> (u32, u32, Vec<u8>) {
    let div = normalize_divisor(div);
    if div <= 1 || w == 0 || h == 0 {
        return (w, h, src.to_vec());
    }
    let (sw, sh) = (w as usize, h as usize);
    let Some(expected) = sw.checked_mul(sh).and_then(|px| px.checked_mul(4)) else {
        return (w, h, src.to_vec());
    };
    if src.len() < expected {
        return (w, h, src.to_vec());
    }
    match div {
        4 => downscale_rgba8_div4(sw, sh, src),
        2 => downscale_rgba8_div2(sw, sh, src),
        _ => (w, h, src.to_vec()),
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct BlockExpandSpec<'a> {
    small: &'a [u8],
    pw: u32,
    ph: u32,
    fw: u32,
    fh: u32,
    div: u8,
    ox: i32,
    oy: i32,
}

#[cfg(not(target_arch = "wasm32"))]
fn expand_rgba8_blocks_to_surface(spec: BlockExpandSpec<'_>) -> Surface {
    let (fw, fh) = (spec.fw as usize, spec.fh as usize);
    let (pw, ph) = (spec.pw as usize, spec.ph as usize);
    let div = usize::from(spec.div.max(1));
    let Some(total_bytes) = fw.checked_mul(fh).and_then(|px| px.checked_mul(4)) else {
        return Surface::new(PixelFormat::RGBA8);
    };
    if total_bytes == 0 || pw == 0 || ph == 0 {
        return Surface::new(PixelFormat::RGBA8);
    }
    let row_bytes = fw * 4;
    let mut full_buf = vec![0u8; total_bytes];
    let mut row_scratch = vec![0u8; row_bytes];
    for sy in 0..ph {
        let src_row_off = sy * pw * 4;
        for (x, dst_px) in row_scratch.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let sx = (x / div).min(pw - 1);
            let off = src_row_off + sx * 4;
            if let Some(px) = spec.small.get(off..off + 4) {
                dst_px.copy_from_slice(px);
            }
        }
        let y0 = (sy * div).min(fh);
        let y1 = if sy + 1 == ph { fh } else { ((sy + 1) * div).min(fh) };
        for dy in y0..y1 {
            let dst_off = dy * row_bytes;
            if let Some(dst_row) = full_buf.get_mut(dst_off..dst_off + row_bytes) {
                dst_row.copy_from_slice(&row_scratch);
            }
        }
    }
    let rect = Rect::new(
        spec.ox,
        spec.oy,
        spec.ox.saturating_add(spec.fw as i32),
        spec.oy.saturating_add(spec.fh as i32),
    );
    Surface::from_interleaved(PixelFormat::RGBA8, rect, &full_buf)
}

#[cfg(not(target_arch = "wasm32"))]
fn warp_linked_surface(
    surface: &Surface,
    src_rect: Rect,
    h: &Homography,
    doc_size: Size,
    div: u8,
    high_quality: bool,
) -> Result<Surface> {
    if high_quality {
        return Ok(warp_surface(surface, src_rect, h, Interp::Bicubic)?);
    }
    let interp = if div >= 4 { Interp::Nearest } else { Interp::Bilinear };
    let clip = Rect::from_size(doc_size);
    Ok(warp_surface_clipped(surface, src_rect, h, interp, clip)?)
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy)]
struct FastDecodeSpec {
    doc_size: Size,
    target_fmt: PixelFormat,
    div: u8,
    high_quality: bool,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy)]
struct FastPlacement {
    fw: u32,
    fh: u32,
    dx: i32,
    dy: i32,
    has_alpha: bool,
    spec: FastDecodeSpec,
}

#[cfg(not(target_arch = "wasm32"))]
fn finish_fast_rgba8_div1(seq: &LinkedSequence, base_px: &[u8], pl: FastPlacement) -> Result<Surface> {
    if let Some((tx, ty)) = is_pure_translation(seq.transform) {
        let ox = pl.dx.saturating_add(tx);
        let oy = pl.dy.saturating_add(ty);
        let rect = Rect::new(ox, oy, ox.saturating_add(pl.fw as i32), oy.saturating_add(pl.fh as i32));
        let mut surface = Surface::from_interleaved(PixelFormat::RGBA8, rect, base_px);
        if pl.has_alpha {
            surface.prune();
        }
        return Ok(surface);
    }
    let rect = Rect::new(pl.dx, pl.dy, pl.dx.saturating_add(pl.fw as i32), pl.dy.saturating_add(pl.fh as i32));
    let surface = Surface::from_interleaved(PixelFormat::RGBA8, rect, base_px);
    let bounds = if pl.has_alpha { surface.content_bounds() } else { rect };
    if bounds.is_empty() {
        return Ok(surface);
    }
    warp_linked_surface(&surface, bounds, &affine_to_homography(seq.transform), pl.spec.doc_size, 1, pl.spec.high_quality)
}

#[cfg(not(target_arch = "wasm32"))]
fn finish_fast_rgba8_reduced(seq: &LinkedSequence, base_px: &[u8], pl: FastPlacement) -> Result<Surface> {
    let (pw, ph, preview_rgba) = downscale_rgba8_fast_div(pl.fw, pl.fh, base_px, pl.spec.div);
    if let Some((tx, ty)) = is_pure_translation(seq.transform) {
        let mut surface = expand_rgba8_blocks_to_surface(BlockExpandSpec {
            small: &preview_rgba,
            pw,
            ph,
            fw: pl.fw,
            fh: pl.fh,
            div: pl.spec.div,
            ox: pl.dx.saturating_add(tx),
            oy: pl.dy.saturating_add(ty),
        });
        if pl.has_alpha {
            surface.prune();
        }
        return Ok(surface);
    }
    let small_rect = Rect::new(0, 0, pw as i32, ph as i32);
    let small = Surface::from_interleaved(PixelFormat::RGBA8, small_rect, &preview_rgba);
    let sx = f64::from(pl.fw) / f64::from(pw);
    let sy = f64::from(pl.fh) / f64::from(ph);
    let [a, b, c, d, e, f] = seq.transform;
    let total_h = Homography([
        a * sx,
        c * sy,
        a * f64::from(pl.dx) + c * f64::from(pl.dy) + e,
        b * sx,
        d * sy,
        b * f64::from(pl.dx) + d * f64::from(pl.dy) + f,
        0.0,
        0.0,
        1.0,
    ]);
    warp_linked_surface(&small, small_rect, &total_h, pl.spec.doc_size, pl.spec.div, false)
}

#[cfg(not(target_arch = "wasm32"))]
fn decode_linked_fast_rgba8(
    bytes: &[u8],
    path: &Path,
    seq: &LinkedSequence,
    spec: FastDecodeSpec,
) -> Result<Option<Surface>> {
    if spec.target_fmt != PixelFormat::RGBA8 {
        return Ok(None);
    }
    let skip_ext = path.extension().is_some_and(|e| {
        e.eq_ignore_ascii_case("tga") || e.eq_ignore_ascii_case("tif") || e.eq_ignore_ascii_case("tiff")
    });
    if skip_ext {
        return Ok(None);
    }
    let Ok(img) = photocraft_codecs::decode_with(bytes, &photocraft_codecs::DecodeOptions::default()) else {
        return Ok(None);
    };
    if img.icc.is_some() {
        return Ok(None);
    }
    let (w, h) = img.dimensions();
    if w == 0 || h == 0 || u64::from(w) * u64::from(h) > photocraft_compose::MAX_RENDER_PIXELS {
        return Ok(None);
    }
    let has_alpha = matches!(img.layout(), photocraft_codecs::ChannelLayout::Rgba | photocraft_codecs::ChannelLayout::GrayA);
    let Some(rgba) = crate::animation_sequence_cmds::img_to_rgba8(&img) else {
        return Ok(None);
    };
    let scale = if seq.scale.is_finite() { seq.scale.clamp(0.05, 1.0) } else { 1.0 };
    let owned_scaled;
    let (fw, fh, base_px): (u32, u32, &[u8]) = if scale < 0.999 {
        let (dw, dh, s) = crate::animation_sequence_cmds::downscale_rgba8(w, h, &rgba, scale);
        owned_scaled = s;
        (dw, dh, &owned_scaled)
    } else {
        (w, h, &rgba)
    };
    let (dx, dy) = crate::animation_sequence_cmds::center_offset(fw, fh, spec.doc_size, seq.center_align);
    let pl = FastPlacement { fw, fh, dx, dy, has_alpha, spec };
    let surf = if spec.div <= 1 {
        finish_fast_rgba8_div1(seq, base_px, pl)?
    } else {
        finish_fast_rgba8_reduced(seq, base_px, pl)?
    };
    Ok(Some(surf))
}

#[cfg(not(target_arch = "wasm32"))]
fn decode_linked_bytes(
    bytes: &[u8],
    path: &Path,
    seq: &LinkedSequence,
    spec: FastDecodeSpec,
) -> Result<Surface> {
    if let Some(surface) = decode_linked_fast_rgba8(bytes, path, seq, spec)? {
        return Ok(surface);
    }
    let scale = if seq.scale.is_finite() { seq.scale.clamp(0.05, 1.0) } else { 1.0 };
    let opts = photocraft_io::ImportOptions::default();
    let decoded = crate::animation_sequence_cmds::decode_fallback(
        bytes,
        path,
        &opts,
        "linked.decode",
        spec.target_fmt,
        spec.doc_size,
        seq.center_align,
        scale,
        false,
    )?;
    let mut surface = decoded.surface;
    if let Some((tx, ty)) = is_pure_translation(seq.transform) {
        if tx != 0 || ty != 0 {
            let bounds = surface.content_bounds();
            surface = surface.translated(tx, ty, bounds);
        }
    } else if has_non_identity_transform(seq) {
        let bounds = surface.content_bounds();
        if !bounds.is_empty() {
            surface = warp_linked_surface(&surface, bounds, &affine_to_homography(seq.transform), spec.doc_size, spec.div, spec.high_quality)?;
        }
    }
    Ok(surface)
}

/// Decodes, scales, aligns, and non-destructively transforms one linked frame into true canvas
/// coordinates, caching the result in the global LRU cache.
pub fn resolve_linked_surface(
    seq: &LinkedSequence,
    file_index: u32,
    doc_size: Size,
    target_fmt: PixelFormat,
    preview_divisor: u8,
) -> Result<Surface> {
    resolve_linked_surface_with_quality(seq, file_index, doc_size, target_fmt, preview_divisor, false)
}

/// Like [`resolve_linked_surface`], using `Interp::Bicubic` and unclipped bounds when
/// `high_quality == true` (for export, Playblast, and Copy-on-Write materialization), or
/// `Interp::Bilinear`/`Interp::Nearest` during interactive preview and playback.
pub fn resolve_linked_surface_with_quality(
    seq: &LinkedSequence,
    file_index: u32,
    doc_size: Size,
    target_fmt: PixelFormat,
    preview_divisor: u8,
    high_quality: bool,
) -> Result<Surface> {
    let div = if high_quality { 1 } else { normalize_divisor(preview_divisor) };
    let hq_key = high_quality && div == 1 && has_non_identity_transform(seq) && is_pure_translation(seq.transform).is_none();
    let key = LinkedFrameKey::from_seq_with_quality(seq, file_index, doc_size, target_fmt, div, hq_key);
    if let Some(hit) = global_cache().get(&key) {
        return Ok(hit);
    }
    let rel = seq
        .files
        .get(file_index as usize)
        .ok_or_else(|| EngineError::Other(format!("linked frame index {file_index} out of bounds")))?;
    let path = resolve_linked_path(&seq.base_dir, rel);

    #[cfg(not(target_arch = "wasm32"))]
    {
        let bytes = crate::allocation::read_file_within(&path, crate::animation_sequence_cmds::MAX_SINGLE_FILE_BYTES)
            .map_err(|e| EngineError::Other(format!("read `{}`: {e}", path.display())))?;
        let spec = FastDecodeSpec { doc_size, target_fmt, div, high_quality };
        let surface = decode_linked_bytes(&bytes, &path, seq, spec)?;
        global_cache().insert(key, surface.clone());
        Ok(surface)
    }

    #[cfg(target_arch = "wasm32")]
    {
        let _ = path;
        Err(EngineError::Other("reading linked image sequences from disk is unavailable on the web".into()))
    }
}

// ---------- Async Latest-Wins Background Streamer ----------

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone)]
struct StreamJob {
    generation: u64,
    seq_key: LinkedFrameKey,
    seq: Arc<LinkedSequence>,
    raw_primary: Option<u32>,
    primary_index: Option<u32>,
    lookahead_indices: Vec<u32>,
    doc_size: Size,
    target_fmt: PixelFormat,
    preview_divisor: u8,
    playing: bool,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, PartialEq, Eq)]
struct DispatchedTag {
    primary: Option<LinkedFrameKey>,
    lookahead: Vec<u32>,
    seq_key: LinkedFrameKey,
    playing: bool,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy)]
struct ActiveJobInfo {
    seq_key: LinkedFrameKey,
    raw_primary: Option<u32>,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
struct StreamerState {
    pending: Option<StreamJob>,
    active: Option<ActiveJobInfo>,
    last_dispatched: Option<DispatchedTag>,
}

#[cfg(not(target_arch = "wasm32"))]
struct EnqueueArgs {
    seq: Arc<LinkedSequence>,
    primary_index: Option<u32>,
    lookahead_indices: Vec<u32>,
    doc_size: Size,
    target_fmt: PixelFormat,
    div: u8,
    playing: bool,
}

/// Asynchronous background decoder implementing Latest-Wins cancellation + lookahead prefetching.
#[cfg(not(target_arch = "wasm32"))]
pub struct LinkedSeqStreamer {
    generation: AtomicU64,
    ready_generation: AtomicU64,
    last_polled: AtomicU64,
    state: Mutex<StreamerState>,
    cvar: Condvar,
}

#[cfg(not(target_arch = "wasm32"))]
impl LinkedSeqStreamer {
    fn start() -> Arc<Self> {
        let me = Arc::new(Self {
            generation: AtomicU64::new(0),
            ready_generation: AtomicU64::new(0),
            last_polled: AtomicU64::new(0),
            state: Mutex::new(StreamerState::default()),
            cvar: Condvar::new(),
        });
        let bg = Arc::clone(&me);
        let _ = std::thread::Builder::new().name("pc-linked-seq-stream".into()).spawn(move || {
            bg.worker_loop();
        });
        me
    }

    fn worker_loop(&self) {
        loop {
            let job = {
                let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
                while guard.pending.is_none() {
                    guard = self.cvar.wait(guard).unwrap_or_else(PoisonError::into_inner);
                }
                let taken = guard.pending.take();
                if let Some(ref j) = taken {
                    guard.active = Some(ActiveJobInfo { seq_key: j.seq_key, raw_primary: j.raw_primary });
                }
                taken
            };
            if let Some(job) = job {
                self.run_job(job);
                let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
                guard.active = None;
            }
        }
    }

    fn is_stale(&self, job_gen: u64) -> bool {
        self.generation.load(Ordering::Acquire) != job_gen
    }

    fn has_pending(&self) -> bool {
        self.state.lock().unwrap_or_else(PoisonError::into_inner).pending.is_some()
    }

    fn mark_frame_ready(&self) {
        self.ready_generation.fetch_add(1, Ordering::Release);
        notify_repaint();
    }

    fn decode_if_uncached(&self, job: &StreamJob, idx: u32) -> bool {
        if self.is_stale(job.generation) {
            return false;
        }
        let key = LinkedFrameKey::from_seq(&job.seq, idx, job.doc_size, job.target_fmt, job.preview_divisor);
        if global_cache().contains(&key) {
            return false;
        }
        if resolve_linked_surface(&job.seq, idx, job.doc_size, job.target_fmt, job.preview_divisor).is_ok() {
            self.mark_frame_ready();
            return true;
        }
        false
    }

    fn run_job(&self, job: StreamJob) {
        use rayon::prelude::*;

        if self.is_stale(job.generation) {
            return;
        }
        if let Some(primary) = job.primary_index {
            let _ = self.decode_if_uncached(&job, primary);
        }
        for chunk in job.lookahead_indices.chunks(4) {
            if self.is_stale(job.generation) {
                return;
            }
            if job.playing && self.has_pending() {
                return;
            }
            chunk.par_iter().for_each(|&idx| {
                let _ = self.decode_if_uncached(&job, idx);
            });
        }
    }

    fn enqueue(&self, args: EnqueueArgs) {
        let div = normalize_divisor(args.div);
        let uncached_primary = args
            .primary_index
            .filter(|&idx| !is_cached(&args.seq, idx, args.doc_size, args.target_fmt, div));
        let uncached_lookahead: Vec<u32> = args
            .lookahead_indices
            .into_iter()
            .filter(|&idx| !is_cached(&args.seq, idx, args.doc_size, args.target_fmt, div))
            .collect();
        if uncached_primary.is_none() && uncached_lookahead.is_empty() {
            return;
        }
        let seq_key = LinkedFrameKey::from_seq(&args.seq, 0, args.doc_size, args.target_fmt, div);
        let playing = args.playing || is_playback_active();
        let tag = DispatchedTag {
            primary: uncached_primary.map(|idx| LinkedFrameKey::from_seq(&args.seq, idx, args.doc_size, args.target_fmt, div)),
            lookahead: uncached_lookahead.clone(),
            seq_key,
            playing,
        };
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let same_active = state.active.is_some_and(|a| a.seq_key == seq_key);
        if state.last_dispatched.as_ref() == Some(&tag) && (state.pending.is_some() || same_active) {
            return;
        }
        state.last_dispatched = Some(tag);

        if playing {
            let same_pending = state.pending.as_ref().is_some_and(|p| p.seq_key == seq_key);
            let job_gen = if same_active || same_pending {
                self.generation.load(Ordering::Acquire)
            } else {
                self.generation.fetch_add(1, Ordering::AcqRel).wrapping_add(1)
            };
            let keep_lookahead = if uncached_lookahead.is_empty() && same_pending {
                state.pending.as_ref().map_or_else(Vec::new, |p| p.lookahead_indices.clone())
            } else {
                uncached_lookahead
            };
            state.pending = Some(StreamJob {
                generation: job_gen,
                seq_key,
                seq: args.seq,
                raw_primary: args.primary_index,
                primary_index: uncached_primary,
                lookahead_indices: keep_lookahead,
                doc_size: args.doc_size,
                target_fmt: args.target_fmt,
                preview_divisor: div,
                playing: true,
            });
            self.cvar.notify_one();
            return;
        }

        if let Some(pending) = state.pending.as_mut()
            && pending.seq_key == seq_key
            && pending.raw_primary == args.primary_index
        {
            if !uncached_lookahead.is_empty() {
                pending.lookahead_indices = uncached_lookahead;
            }
            pending.primary_index = pending.primary_index.or(uncached_primary);
            self.cvar.notify_one();
            return;
        }

        let same_active_primary = state.active.is_some_and(|a| a.seq_key == seq_key && a.raw_primary == args.primary_index);
        let job_gen = if same_active_primary {
            self.generation.load(Ordering::Acquire)
        } else {
            self.generation.fetch_add(1, Ordering::AcqRel).wrapping_add(1)
        };
        state.pending = Some(StreamJob {
            generation: job_gen,
            seq_key,
            seq: args.seq,
            raw_primary: args.primary_index,
            primary_index: uncached_primary,
            lookahead_indices: uncached_lookahead,
            doc_size: args.doc_size,
            target_fmt: args.target_fmt,
            preview_divisor: div,
            playing: false,
        });
        self.cvar.notify_one();
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn global_streamer() -> &'static Arc<LinkedSeqStreamer> {
    static STREAMER: OnceLock<Arc<LinkedSeqStreamer>> = OnceLock::new();
    STREAMER.get_or_init(LinkedSeqStreamer::start)
}

/// Enqueues an async decode for `file_index` (preserving in-flight playback jobs when playing).
pub fn request_frame(
    seq: Arc<LinkedSequence>,
    file_index: u32,
    doc_size: Size,
    target_fmt: PixelFormat,
    preview_divisor: u8,
) {
    #[cfg(not(target_arch = "wasm32"))]
    global_streamer().enqueue(EnqueueArgs {
        seq,
        primary_index: Some(file_index),
        lookahead_indices: Vec::new(),
        doc_size,
        target_fmt,
        div: preview_divisor,
        playing: is_playback_active(),
    });
    #[cfg(target_arch = "wasm32")]
    let _ = (seq, file_index, doc_size, target_fmt, preview_divisor);
}

/// Enqueues an async decode for an optional primary frame plus upcoming lookahead frames.
///
/// When `playing == true`, avoids cancelling an active job on the same sequence and divisor,
/// updating only the pending lookahead window so in-flight frames finish and wake the UI.
pub fn request_lookahead(
    seq: Arc<LinkedSequence>,
    primary_index: Option<u32>,
    lookahead_indices: Vec<u32>,
    doc_size: Size,
    target_fmt: PixelFormat,
    preview_divisor: u8,
    playing: bool,
) {
    #[cfg(not(target_arch = "wasm32"))]
    global_streamer().enqueue(EnqueueArgs {
        seq,
        primary_index,
        lookahead_indices,
        doc_size,
        target_fmt,
        div: preview_divisor,
        playing,
    });
    #[cfg(target_arch = "wasm32")]
    let _ = (seq, primary_index, lookahead_indices, doc_size, target_fmt, preview_divisor, playing);
}

/// Returns `true` while the background streamer is decoding or has a pending job.
pub fn is_busy() -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let state = global_streamer().state.lock().unwrap_or_else(PoisonError::into_inner);
        state.active.is_some() || state.pending.is_some()
    }
    #[cfg(target_arch = "wasm32")]
    false
}

/// Returns the latest ready generation counter and marks it as observed.
pub fn take_ready_generation() -> u64 {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let s = global_streamer();
        let ready_gen = s.ready_generation.load(Ordering::Acquire);
        s.last_polled.store(ready_gen, Ordering::Release);
        ready_gen
    }
    #[cfg(target_arch = "wasm32")]
    0
}

/// Returns `true` once whenever background decoding has completed new frames since the last poll.
pub fn poll_completed() -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let s = global_streamer();
        let ready = s.ready_generation.load(Ordering::Acquire);
        let prev = s.last_polled.swap(ready, Ordering::AcqRel);
        ready != prev
    }
    #[cfg(target_arch = "wasm32")]
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use photocraft_doc::{Document, Layer};
    use photocraft_color::{ColorMode, SampleType};

    fn make_solid_surface(w: i32, h: i32, rgba: [f32; 4]) -> Surface {
        let mut s = Surface::new(PixelFormat::RGBA8);
        s.fill_rect(Rect::new(0, 0, w, h), &rgba);
        s
    }

    fn write_test_png(dir: &Path, name: &str, rgba: [u8; 4]) {
        let mut doc = Document::new("", Size::new(8, 8), ColorMode::Rgb, SampleType::U8);
        let mut layer = Layer::raster("L", PixelFormat::RGBA8);
        if let Some(s) = layer.surface_mut() {
            s.fill_rect(Rect::new(0, 0, 8, 8), &rgba.map(|v| f32::from(v) / 255.0));
        }
        doc.layers.push(layer);
        let bytes = photocraft_io::export(&doc, "frame.png", &Default::default()).unwrap().bytes;
        std::fs::write(dir.join(name), bytes).unwrap();
    }

    #[test]
    fn lru_cache_evicts_oldest_within_budget_and_hits_repeated_key() {
        let s0 = make_solid_surface(64, 64, [1.0, 0.0, 0.0, 1.0]);
        let one_bytes = LinkedFrameCache::surface_bytes(&s0);
        // Budget fits 2 surfaces, evicts on 3rd.
        let cache = LinkedFrameCache::with_max_bytes(one_bytes * 2);

        let seq = LinkedSequence {
            base_dir: "C:/seq".into(),
            files: vec!["a.png".into(), "b.png".into(), "c.png".into()],
            ..Default::default()
        };
        let sz = Size::new(64, 64);
        let k0 = LinkedFrameKey::from_seq(&seq, 0, sz, PixelFormat::RGBA8, 1);
        let k1 = LinkedFrameKey::from_seq(&seq, 1, sz, PixelFormat::RGBA8, 1);
        let k2 = LinkedFrameKey::from_seq(&seq, 2, sz, PixelFormat::RGBA8, 1);

        cache.insert(k0, s0);
        cache.insert(k1, make_solid_surface(64, 64, [0.0, 1.0, 0.0, 1.0]));

        // Touch k0 so k1 becomes the LRU victim.
        let hit0 = cache.get(&k0).expect("k0 must hit");
        let hit0_again = cache.get(&k0).expect("k0 must hit again");
        assert!(same_surface_tiles(&hit0, &hit0_again), "repeated lookup returns identical Arc tiles");

        cache.insert(k2, make_solid_surface(64, 64, [0.0, 0.0, 1.0, 1.0]));
        assert!(cache.total_bytes() <= one_bytes * 2);
        assert!(cache.len() <= 2);
        assert!(cache.get(&k0).is_some(), "recently used k0 must stay cached");
        assert!(cache.get(&k1).is_none(), "least recently used k1 must be evicted");
        assert!(cache.get(&k2).is_some(), "newly inserted k2 must stay cached");
    }

    #[test]
    fn cache_key_invalidates_on_transform_or_preview_divisor() {
        let mut seq = LinkedSequence {
            base_dir: "/shots/shot01".into(),
            files: vec!["f_0001.png".into()],
            center_align: true,
            scale: 1.0,
            transform: LinkedSequence::IDENTITY_TRANSFORM,
        };
        let sz = Size::new(1920, 1080);
        let k_full = LinkedFrameKey::from_seq(&seq, 0, sz, PixelFormat::RGBA8, 1);
        let k_half = LinkedFrameKey::from_seq(&seq, 0, sz, PixelFormat::RGBA8, 2);
        let k_quarter = LinkedFrameKey::from_seq(&seq, 0, sz, PixelFormat::RGBA8, 4);
        assert_ne!(k_full, k_half);
        assert_ne!(k_half, k_quarter);

        seq.transform[4] = 12.5;
        let k_moved = LinkedFrameKey::from_seq(&seq, 0, sz, PixelFormat::RGBA8, 1);
        assert_ne!(k_full, k_moved);

        seq.transform = LinkedSequence::IDENTITY_TRANSFORM;
        seq.scale = 0.5;
        let k_scaled = LinkedFrameKey::from_seq(&seq, 0, sz, PixelFormat::RGBA8, 1);
        assert_ne!(k_full, k_scaled);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn resolve_linked_surface_decodes_and_transforms_into_canvas_coords() {
        clear_cache();
        let dir = std::env::temp_dir().join(format!("photocraft-linked-cache-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        write_test_png(&dir, "frame_001.png", [255, 40, 20, 255]);

        let mut seq = LinkedSequence {
            base_dir: dir.to_string_lossy().into_owned(),
            files: vec!["frame_001.png".into()],
            center_align: false,
            scale: 1.0,
            transform: [1.0, 0.0, 0.0, 1.0, 10.0, 20.0],
        };
        let doc_sz = Size::new(64, 64);
        let s = resolve_linked_surface(&seq, 0, doc_sz, PixelFormat::RGBA8, 1).unwrap();
        assert_eq!(s.content_bounds(), Rect::new(10, 20, 18, 28));
        assert!(lookup_cached(&seq, 0, doc_sz, PixelFormat::RGBA8, 1).is_some());

        // Changing preview divisor creates a distinct entry and keeps valid bounds.
        let s_half = resolve_linked_surface(&seq, 0, doc_sz, PixelFormat::RGBA8, 2).unwrap();
        assert!(!s_half.content_bounds().is_empty());

        // Updating transform invalidates lookup immediately.
        seq.transform[4] = 30.0;
        assert!(lookup_cached(&seq, 0, doc_sz, PixelFormat::RGBA8, 1).is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pure_translation_fast_path_matches_warp_without_warping() {
        assert_eq!(is_pure_translation([1.0, 0.0, 0.0, 1.0, 12.0, -7.0]), Some((12, -7)));
        assert_eq!(is_pure_translation([1.0, 0.0, 0.0, 1.0, 12.0004, -6.9996]), Some((12, -7)));
        assert_eq!(is_pure_translation([1.0, 0.0, 0.0, 1.0, 12.5, 0.0]), None);
        assert_eq!(is_pure_translation([2.0, 0.0, 0.0, 1.0, 0.0, 0.0]), None);
        assert_eq!(is_pure_translation([1.0, 0.1, 0.0, 1.0, 0.0, 0.0]), None);

        #[cfg(not(target_arch = "wasm32"))]
        {
            let dir = std::env::temp_dir().join(format!("photocraft-linked-pure-tx-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            write_test_png(&dir, "frame_001.png", [120, 200, 45, 255]);

            let seq = LinkedSequence {
                base_dir: dir.to_string_lossy().into_owned(),
                files: vec!["frame_001.png".into()],
                center_align: false,
                scale: 1.0,
                transform: [1.0, 0.0, 0.0, 1.0, 15.0, 22.0],
            };
            let doc_sz = Size::new(64, 64);
            let fast = resolve_linked_surface(&seq, 0, doc_sz, PixelFormat::RGBA8, 1).unwrap();
            assert_eq!(fast.content_bounds(), Rect::new(15, 22, 23, 30));

            let mut origin = Surface::new(PixelFormat::RGBA8);
            origin.fill_rect(Rect::new(0, 0, 8, 8), &[120.0 / 255.0, 200.0 / 255.0, 45.0 / 255.0, 1.0]);
            let warped = warp_surface(&origin, Rect::new(0, 0, 8, 8), &affine_to_homography(seq.transform), Interp::Bicubic).unwrap();
            assert_eq!(fast.content_bounds(), warped.content_bounds());
            assert_eq!(fast.read_region(fast.content_bounds()), warped.read_region(warped.content_bounds()));

            let fast_half = resolve_linked_surface(&seq, 0, doc_sz, PixelFormat::RGBA8, 2).unwrap();
            assert_eq!(fast_half.content_bounds(), Rect::new(15, 22, 23, 30));

            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn is_cached_does_not_mutate_lru_and_matches_lookup() {
        let s0 = make_solid_surface(64, 64, [1.0, 0.0, 0.0, 1.0]);
        let one_bytes = LinkedFrameCache::surface_bytes(&s0);
        let cache = LinkedFrameCache::with_max_bytes(one_bytes * 2);

        let seq = LinkedSequence {
            base_dir: format!("C:/seq-lru-check-{}", std::process::id()),
            files: vec!["a.png".into(), "b.png".into(), "c.png".into()],
            ..Default::default()
        };
        let sz = Size::new(64, 64);
        let k0 = LinkedFrameKey::from_seq(&seq, 0, sz, PixelFormat::RGBA8, 1);
        let k1 = LinkedFrameKey::from_seq(&seq, 1, sz, PixelFormat::RGBA8, 1);
        let k2 = LinkedFrameKey::from_seq(&seq, 2, sz, PixelFormat::RGBA8, 1);

        cache.insert(k0, s0);
        cache.insert(k1, make_solid_surface(64, 64, [0.0, 1.0, 0.0, 1.0]));

        // Checking `contains` on k0 must NOT promote k0 above k1 in the LRU order.
        assert!(cache.contains(&k0));
        assert!(cache.contains(&k1));
        assert!(!cache.contains(&k2));

        cache.insert(k2, make_solid_surface(64, 64, [0.0, 0.0, 1.0, 1.0]));
        assert!(!cache.contains(&k0), "k0 remained the oldest after contains() and was evicted");
        assert!(cache.contains(&k1), "k1 stayed cached");
        assert!(cache.contains(&k2), "k2 stayed cached");

        // Verify global is_cached matches lookup_cached.
        assert!(!is_cached(&seq, 0, sz, PixelFormat::RGBA8, 1));
        assert!(lookup_cached(&seq, 0, sz, PixelFormat::RGBA8, 1).is_none());
        insert_cached(k0, make_solid_surface(64, 64, [1.0, 0.0, 0.0, 1.0]));
        assert!(is_cached(&seq, 0, sz, PixelFormat::RGBA8, 1));
        assert!(lookup_cached(&seq, 0, sz, PixelFormat::RGBA8, 1).is_some());
    }

    #[test]
    fn downscale_rgba8_fast_div_accuracy_for_half_and_quarter() {
        // 4x4 block: top-left 2x2 is [10, 20, 30, 255], rest are [50, 60, 70, 255].
        let mut src = Vec::with_capacity(4 * 4 * 4);
        for y in 0..4 {
            for x in 0..4 {
                if x < 2 && y < 2 {
                    src.extend_from_slice(&[10, 20, 30, 255]);
                } else {
                    src.extend_from_slice(&[50, 60, 70, 255]);
                }
            }
        }
        let (pw2, ph2, half) = downscale_rgba8_fast_div(4, 4, &src, 2);
        assert_eq!((pw2, ph2), (2, 2));
        assert_eq!(&half[0..4], &[10, 20, 30, 255]);
        assert_eq!(&half[4..8], &[50, 60, 70, 255]);
        assert_eq!(&half[8..12], &[50, 60, 70, 255]);
        assert_eq!(&half[12..16], &[50, 60, 70, 255]);

        let (pw4, ph4, quarter) = downscale_rgba8_fast_div(4, 4, &src, 4);
        assert_eq!((pw4, ph4), (1, 1));
        // 4 pixels of [10,20,30,255] + 12 pixels of [50,60,70,255] -> average is [40, 50, 60, 255].
        assert_eq!(&quarter[0..4], &[40, 50, 60, 255]);

        // Odd small dimensions never panic.
        let tiny = [100u8, 150, 200, 255];
        let (tw, th, t_out) = downscale_rgba8_fast_div(1, 1, &tiny, 4);
        assert_eq!((tw, th), (1, 1));
        assert_eq!(t_out, tiny);
    }
}
