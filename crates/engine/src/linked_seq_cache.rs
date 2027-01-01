//! Thread-safe bounded LRU cache and async latest-wins streamer for `LinkedSequence` frames.
//!
//! Keeps memory usage strictly bounded at [`LINKED_CACHE_MAX_BYTES`] (384 MiB) regardless of
//! sequence length (10,000+ frames), supports `Full` / `Half` / `Quarter` preview divisors via
//! lock-free `AtomicU8`, and decodes/warps into true canvas coordinates so every brush, effect,
//! and compositor path works transparently.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError, RwLock};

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

/// Maximum number of distinct non-builtin ICC profiles cached by [`is_srgb_icc_bytes`].
const MAX_SRGB_ICC_CACHE_ENTRIES: usize = 128;

fn builtin_srgb_icc_bytes() -> &'static [u8] {
    static SRGB_BYTES: OnceLock<Arc<Vec<u8>>> = OnceLock::new();
    SRGB_BYTES.get_or_init(|| craft_cms::Builtin::Srgb.profile().to_bytes()).as_slice()
}

fn srgb_icc_cache() -> &'static RwLock<HashMap<[u8; 32], bool>> {
    static CACHE: OnceLock<RwLock<HashMap<[u8; 32], bool>>> = OnceLock::new();
    CACHE.get_or_init(|| RwLock::new(HashMap::new()))
}

/// Returns `true` when `bytes` encodes an RGB ICC profile colorimetrically equivalent to standard
/// sRGB (covering PhotoCraft, Photoshop, Clip Studio Paint, and After Effects sRGB profiles).
///
/// Uses a zero-allocation byte comparison for the built-in sRGB profile and a small bounded hash
/// cache for other profiles so sequences avoid re-parsing ICC profiles per frame.
pub fn is_srgb_icc_bytes(bytes: &[u8]) -> bool {
    if bytes == builtin_srgb_icc_bytes() {
        return true;
    }
    let key = *blake3::hash(bytes).as_bytes();
    if let Some(&cached) = srgb_icc_cache().read().unwrap_or_else(PoisonError::into_inner).get(&key) {
        return cached;
    }
    let ok = craft_cms::Profile::parse(bytes)
        .is_ok_and(|p| p.color_space == craft_cms::ColorSpace::Rgb && p.same_colors(craft_cms::Builtin::Srgb.profile()));
    let mut guard = srgb_icc_cache().write().unwrap_or_else(PoisonError::into_inner);
    if guard.len() >= MAX_SRGB_ICC_CACHE_ENTRIES {
        guard.clear();
    }
    guard.insert(key, ok);
    ok
}

/// Returns `true` when `doc` operates in standard RGB sRGB (untagged or an sRGB-equivalent ICC profile).
pub fn doc_is_srgb(doc: &photocraft_doc::Document) -> bool {
    doc.mode == photocraft_color::ColorMode::Rgb
        && doc.icc_profile.as_deref().is_none_or(|icc| is_srgb_icc_bytes(icc))
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn icc_allows_fast_srgb(icc: Option<&[u8]>, doc_is_srgb: bool) -> bool {
    match icc {
        None => true,
        Some(bytes) => doc_is_srgb && is_srgb_icc_bytes(bytes),
    }
}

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
static DIRECT_REDUCED_ALLOWED: AtomicBool = AtomicBool::new(true);
static SUPPRESS_ASYNC_DECODE: AtomicBool = AtomicBool::new(false);

const MAX_LOOKAHEAD_PLAYING: usize = 24;
const MAX_LOOKAHEAD_IDLE: usize = 8;

/// Suppresses enqueueing background async decodes when the target frame is already cached in `PlaybackCache`.
pub fn set_suppress_async_decode(suppress: bool) {
    SUPPRESS_ASYNC_DECODE.store(suppress, Ordering::Release);
}

/// Returns `true` when async background decode enqueueing is currently suppressed.
pub fn async_decode_suppressed() -> bool {
    SUPPRESS_ASYNC_DECODE.load(Ordering::Acquire)
}

#[cfg(test)]
fn cap_lookahead(mut indices: Vec<u32>, playing: bool) -> Vec<u32> {
    let limit = if playing { MAX_LOOKAHEAD_PLAYING } else { MAX_LOOKAHEAD_IDLE };
    indices.truncate(limit);
    indices
}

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

/// Updates whether the active display path supports direct reduced GPU playback.
pub fn set_direct_reduced_allowed(allowed: bool) {
    DIRECT_REDUCED_ALLOWED.store(allowed, Ordering::Release);
}

/// Returns `true` when direct reduced GPU playback is allowed by the active display path.
pub fn is_direct_reduced_allowed() -> bool {
    DIRECT_REDUCED_ALLOWED.load(Ordering::Acquire)
}

fn direct_reduced_stale_docs() -> &'static Mutex<HashSet<u64>> {
    static STALE: OnceLock<Mutex<HashSet<u64>>> = OnceLock::new();
    STALE.get_or_init(|| Mutex::new(HashSet::new()))
}

pub(crate) fn mark_direct_reduced_stale(doc_id: u64) {
    direct_reduced_stale_docs().lock().unwrap_or_else(PoisonError::into_inner).insert(doc_id);
}

pub(crate) fn clear_direct_reduced_stale(doc_id: u64) {
    direct_reduced_stale_docs().lock().unwrap_or_else(PoisonError::into_inner).remove(&doc_id);
}

pub(crate) fn is_direct_reduced_stale(doc_id: u64) -> bool {
    direct_reduced_stale_docs().lock().unwrap_or_else(PoisonError::into_inner).contains(&doc_id)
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

/// Compact reduced-resolution RGBA8 linked frame (`1/2` or `1/4`) stored without full-canvas
/// block expansion so the 384 MiB LRU cache holds 4x-16x more frames and GPU playback uploads
/// 4x-16x fewer bytes.
#[derive(Clone, Debug)]
pub struct ReducedLinkedFrame {
    pub width: u32,
    pub height: u32,
    pub ox: i32,
    pub oy: i32,
    pub full_w: u32,
    pub full_h: u32,
    pub div: u8,
    pub has_alpha: bool,
    pub rgba8: Arc<Vec<u8>>,
}

impl ReducedLinkedFrame {
    #[cfg(not(target_arch = "wasm32"))]
    fn expand_to_surface(&self) -> Surface {
        let mut surface = expand_rgba8_blocks_to_surface(BlockExpandSpec {
            small: &self.rgba8,
            pw: self.width,
            ph: self.height,
            fw: self.full_w,
            fh: self.full_h,
            div: self.div,
            ox: self.ox,
            oy: self.oy,
        });
        if self.has_alpha {
            surface.prune();
        }
        surface
    }

    #[cfg(target_arch = "wasm32")]
    fn expand_to_surface(&self) -> Surface {
        Surface::new(PixelFormat::RGBA8)
    }
}

enum CachedFrameData {
    FullSurface(Surface),
    Reduced { frame: ReducedLinkedFrame, expanded: Option<Surface> },
}

struct CacheEntry {
    data: CachedFrameData,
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
        self.evict_to_budget_keeping(None);
    }

    fn evict_to_budget_keeping(&mut self, keep: Option<&LinkedFrameKey>) {
        while self.total_bytes > self.max_bytes && self.entries.len() > 1 {
            let Some((&oldest_tick, &oldest_key)) = self.order.first_key_value() else {
                break;
            };
            if keep.is_some_and(|k| *k == oldest_key) {
                break;
            }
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

    /// Returns `true` when `key` is cached and its stored surface shares identical tile identity
    /// with `shown`, without mutating LRU tick/order or cloning `Surface`.
    pub fn contains_matching(&self, key: &LinkedFrameKey, shown: &Surface) -> bool {
        let inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        inner.entries.get(key).is_some_and(|e| match &e.data {
            CachedFrameData::FullSurface(s) => same_surface_tiles(s, shown),
            CachedFrameData::Reduced { expanded, .. } => expanded.as_ref().is_some_and(|s| same_surface_tiles(s, shown)),
        })
    }

    pub fn get(&self, key: &LinkedFrameKey) -> Option<Surface> {
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        let new_tick = inner.next_tick();
        let (out, old_tick, bytes_delta) = {
            let entry = inner.entries.get_mut(key)?;
            let old_tick = entry.last_used;
            entry.last_used = new_tick;
            match &mut entry.data {
                CachedFrameData::FullSurface(s) => (s.clone(), old_tick, 0usize),
                CachedFrameData::Reduced { frame, expanded } => {
                    if let Some(surf) = expanded.as_ref() {
                        (surf.clone(), old_tick, 0usize)
                    } else {
                        let surf = frame.expand_to_surface();
                        let added = Self::surface_bytes(&surf);
                        entry.bytes = entry.bytes.saturating_add(added);
                        *expanded = Some(surf.clone());
                        (surf, old_tick, added)
                    }
                }
            }
        };
        inner.order.remove(&old_tick);
        inner.order.insert(new_tick, *key);
        if bytes_delta > 0 {
            inner.total_bytes = inner.total_bytes.saturating_add(bytes_delta);
            inner.evict_to_budget_keeping(Some(key));
        }
        Some(out)
    }

    pub fn get_reduced(&self, key: &LinkedFrameKey) -> Option<ReducedLinkedFrame> {
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        let new_tick = inner.next_tick();
        let entry = inner.entries.get_mut(key)?;
        let CachedFrameData::Reduced { frame, .. } = &entry.data else {
            return None;
        };
        let old_tick = entry.last_used;
        entry.last_used = new_tick;
        let out = frame.clone();
        inner.order.remove(&old_tick);
        inner.order.insert(new_tick, *key);
        Some(out)
    }

    pub fn insert(&self, key: LinkedFrameKey, surface: Surface) {
        let bytes = Self::surface_bytes(&surface);
        self.insert_data(key, CachedFrameData::FullSurface(surface), bytes);
    }

    pub fn insert_reduced(&self, key: LinkedFrameKey, frame: ReducedLinkedFrame) {
        let bytes = frame.rgba8.len().max(256);
        self.insert_data(key, CachedFrameData::Reduced { frame, expanded: None }, bytes);
    }

    fn insert_data(&self, key: LinkedFrameKey, data: CachedFrameData, bytes: usize) {
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        let tick = inner.next_tick();
        if let Some(old) = inner.entries.remove(&key) {
            inner.order.remove(&old.last_used);
            inner.total_bytes = inner.total_bytes.saturating_sub(old.bytes);
        }
        inner.total_bytes = inner.total_bytes.saturating_add(bytes);
        inner.entries.insert(key, CacheEntry { data, bytes, last_used: tick });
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

/// Non-mutating check verifying that the global cache entry for `(seq, file_index, ...)` exists
/// and shares identical tile pointers with `shown`.
pub fn cached_surface_matches(
    seq: &LinkedSequence,
    file_index: u32,
    doc_size: Size,
    target_fmt: PixelFormat,
    preview_divisor: u8,
    shown: &Surface,
) -> bool {
    let key = LinkedFrameKey::from_seq(seq, file_index, doc_size, target_fmt, preview_divisor);
    global_cache().contains_matching(&key, shown)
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

/// Immediate O(1) non-blocking lookup of a compact reduced-resolution (`1/2` or `1/4`) linked frame.
pub fn lookup_cached_reduced(
    seq: &LinkedSequence,
    file_index: u32,
    doc_size: Size,
    target_fmt: PixelFormat,
    preview_divisor: u8,
) -> Option<ReducedLinkedFrame> {
    let div = normalize_divisor(preview_divisor);
    if div <= 1 {
        return None;
    }
    let key = LinkedFrameKey::from_seq(seq, file_index, doc_size, target_fmt, div);
    global_cache().get_reduced(&key)
}

/// Inserts a decoded surface into the global bounded LRU cache.
pub fn insert_cached(key: LinkedFrameKey, surface: Surface) {
    global_cache().insert(key, surface);
}

#[cfg(test)]
pub(crate) fn insert_cached_reduced(key: LinkedFrameKey, frame: ReducedLinkedFrame) {
    global_cache().insert_reduced(key, frame);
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

/// Returns the full on-disk path for `file_index` in `seq`, or `None` if out of bounds.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn linked_frame_path(seq: &LinkedSequence, file_index: u32) -> Option<PathBuf> {
    let rel = seq.files.get(file_index as usize)?;
    Some(resolve_linked_path(&seq.base_dir, rel))
}

#[cfg(not(target_arch = "wasm32"))]
fn affine_to_homography(m: [f64; 6]) -> Homography {
    // Affine [a, b, c, d, e, f] -> Homography [a, c, e, b, d, f, 0, 0, 1].
    Homography([m[0], m[2], m[4], m[1], m[3], m[5], 0.0, 0.0, 1.0])
}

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
    doc_is_srgb: bool,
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
#[derive(Clone, Copy)]
struct SrcBuf<'a> {
    data: &'a [u8],
    w: i32,
    h: i32,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy)]
struct AffineInv {
    inv_a: f64,
    inv_b: f64,
    inv_c: f64,
    inv_d: f64,
    inv_e: f64,
    inv_f: f64,
    inv_a_fp: i64,
    inv_b_fp: i64,
}

#[cfg(not(target_arch = "wasm32"))]
fn compute_warp_dst_rect(sw: u32, sh: u32, affine: [f64; 6], doc_size: Size) -> Option<Rect> {
    let [a, b, c, d, e, f] = affine;
    let w = f64::from(sw);
    let h = f64::from(sh);
    let corners = [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)].map(|(x, y)| (a * x + c * y + e, b * x + d * y + f));
    if !corners.iter().all(|&(x, y)| x.is_finite() && y.is_finite()) {
        return None;
    }
    let min_x = corners.iter().map(|p| p.0).fold(f64::MAX, f64::min).floor() - 1.0;
    let min_y = corners.iter().map(|p| p.1).fold(f64::MAX, f64::min).floor() - 1.0;
    let max_x = corners.iter().map(|p| p.0).fold(f64::MIN, f64::max).ceil() + 1.0;
    let max_y = corners.iter().map(|p| p.1).fold(f64::MIN, f64::max).ceil() + 1.0;
    let lim = 1_048_576.0f64;
    let x0 = min_x.clamp(-lim, lim) as i32;
    let y0 = min_y.clamp(-lim, lim) as i32;
    let x1 = max_x.clamp(-lim, lim) as i32;
    let y1 = max_y.clamp(-lim, lim) as i32;
    Some(Rect::new(x0, y0, x1, y1).intersect(&Rect::from_size(doc_size)))
}

#[cfg(not(target_arch = "wasm32"))]
fn invert_affine_for_warp(affine: [f64; 6]) -> Option<AffineInv> {
    if !affine.iter().all(|v| v.is_finite()) {
        return None;
    }
    let [a, b, c, d, e, f] = affine;
    let det = a * d - b * c;
    if !det.is_finite() || det.abs() < 1e-12 {
        return None;
    }
    let inv_a = d / det;
    let inv_c = -c / det;
    let inv_b = -b / det;
    let inv_d = a / det;
    let inv_e = -(inv_a * e + inv_c * f);
    let inv_f = -(inv_b * e + inv_d * f);
    if [inv_a, inv_b, inv_c, inv_d, inv_e, inv_f].iter().any(|v| !v.is_finite() || v.abs() > 1e7) {
        return None;
    }
    Some(AffineInv {
        inv_a,
        inv_b,
        inv_c,
        inv_d,
        inv_e,
        inv_f,
        inv_a_fp: (inv_a * 65536.0).round() as i64,
        inv_b_fp: (inv_b * 65536.0).round() as i64,
    })
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn sample_rgba_or_zero(src: SrcBuf<'_>, x: i32, y: i32) -> [u8; 4] {
    if x < 0 || y < 0 || x >= src.w || y >= src.h {
        return [0, 0, 0, 0];
    }
    let off = (y as usize * src.w as usize + x as usize) * 4;
    match src.data.get(off..off + 4) {
        Some(&[r, g, b, a]) => [r, g, b, a],
        _ => [0, 0, 0, 0],
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn blend_bilinear_rgba8(p00: [u8; 4], p01: [u8; 4], p10: [u8; 4], p11: [u8; 4], fx: u64, fy: u64) -> [u8; 4] {
    let wx0 = 65536 - fx;
    let wy0 = 65536 - fy;
    let w00 = wx0 * wy0;
    let w01 = fx * wy0;
    let w10 = wx0 * fy;
    let w11 = fx * fy;
    if p00[3] == 255 && p01[3] == 255 && p10[3] == 255 && p11[3] == 255 {
        let ch = |c: usize| -> u8 {
            let sum = u64::from(p00[c]) * w00 + u64::from(p01[c]) * w01 + u64::from(p10[c]) * w10 + u64::from(p11[c]) * w11;
            ((sum + (1u64 << 31)) >> 32).min(255) as u8
        };
        return [ch(0), ch(1), ch(2), 255];
    }
    let a00 = u64::from(p00[3]) * w00;
    let a01 = u64::from(p01[3]) * w01;
    let a10 = u64::from(p10[3]) * w10;
    let a11 = u64::from(p11[3]) * w11;
    let a_sum = a00 + a01 + a10 + a11;
    let a_out = ((a_sum + (1u64 << 31)) >> 32).min(255) as u8;
    if a_out == 0 || a_sum == 0 {
        return [0, 0, 0, 0];
    }
    let ch = |c: usize| -> u8 {
        let pm = u64::from(p00[c]) * a00 + u64::from(p01[c]) * a01 + u64::from(p10[c]) * a10 + u64::from(p11[c]) * a11;
        ((pm + (a_sum >> 1)) / a_sum).min(255) as u8
    };
    [ch(0), ch(1), ch(2), a_out]
}

#[cfg(not(target_arch = "wasm32"))]
fn warp_row_nearest(src: SrcBuf<'_>, dst_row: &mut [u8], sx0: i64, sy0: i64, inv: &AffineInv) {
    let mut sx = sx0;
    let mut sy = sy0;
    for px in dst_row.as_chunks_mut::<4>().0 {
        let ix = (sx >> 16) as i32;
        let iy = (sy >> 16) as i32;
        if (0..src.w).contains(&ix) && (0..src.h).contains(&iy) {
            let off = (iy as usize * src.w as usize + ix as usize) * 4;
            if let Some(s) = src.data.get(off..off + 4) {
                px.copy_from_slice(s);
            }
        }
        sx += inv.inv_a_fp;
        sy += inv.inv_b_fp;
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn warp_row_bilinear(src: SrcBuf<'_>, dst_row: &mut [u8], sx0: i64, sy0: i64, inv: &AffineInv) {
    let mut sx = sx0;
    let mut sy = sy0;
    let stride = src.w as usize * 4;
    for px in dst_row.as_chunks_mut::<4>().0 {
        let ix = (sx >> 16) as i32;
        let iy = (sy >> 16) as i32;
        if ix >= -1 && iy >= -1 && ix < src.w && iy < src.h {
            let fx = (sx & 0xFFFF) as u64;
            let fy = (sy & 0xFFFF) as u64;
            let (p00, p01, p10, p11) = if ix >= 0 && ix + 1 < src.w && iy >= 0 && iy + 1 < src.h {
                let off0 = iy as usize * stride + ix as usize * 4;
                let off1 = off0 + stride;
                (
                    [src.data[off0], src.data[off0 + 1], src.data[off0 + 2], src.data[off0 + 3]],
                    [src.data[off0 + 4], src.data[off0 + 5], src.data[off0 + 6], src.data[off0 + 7]],
                    [src.data[off1], src.data[off1 + 1], src.data[off1 + 2], src.data[off1 + 3]],
                    [src.data[off1 + 4], src.data[off1 + 5], src.data[off1 + 6], src.data[off1 + 7]],
                )
            } else {
                (
                    sample_rgba_or_zero(src, ix, iy),
                    sample_rgba_or_zero(src, ix + 1, iy),
                    sample_rgba_or_zero(src, ix, iy + 1),
                    sample_rgba_or_zero(src, ix + 1, iy + 1),
                )
            };
            px.copy_from_slice(&blend_bilinear_rgba8(p00, p01, p10, p11, fx, fy));
        }
        sx += inv.inv_a_fp;
        sy += inv.inv_b_fp;
    }
}

/// Direct flat-buffer RGBA8 affine warp (16.16 fixed-point bilinear or nearest) clipped to `doc_size`.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn warp_flat_rgba8_affine(
    src: &[u8],
    sw: u32,
    sh: u32,
    affine: [f64; 6],
    doc_size: Size,
    nearest: bool,
) -> Option<Surface> {
    if sw == 0 || sh == 0 || doc_size.width == 0 || doc_size.height == 0 {
        return Some(Surface::new(PixelFormat::RGBA8));
    }
    let sw_i = i32::try_from(sw).ok()?;
    let sh_i = i32::try_from(sh).ok()?;
    let expected = (sw as usize).checked_mul(sh as usize)?.checked_mul(4)?;
    if src.len() < expected {
        return None;
    }
    let dst_rect = compute_warp_dst_rect(sw, sh, affine, doc_size)?;
    if dst_rect.is_empty() {
        return Some(Surface::new(PixelFormat::RGBA8));
    }
    let dst_w = dst_rect.width() as usize;
    let dst_h = dst_rect.height() as usize;
    if (dst_w as u64).saturating_mul(dst_h as u64) > photocraft_compose::MAX_RENDER_PIXELS {
        return None;
    }
    let inv = invert_affine_for_warp(affine)?;
    let out_len = dst_w.checked_mul(dst_h)?.checked_mul(4)?;
    let mut out = vec![0u8; out_len];
    let row_bytes = dst_w * 4;
    let src_buf = SrcBuf { data: &src[..expected], w: sw_i, h: sh_i };
    let bias = if nearest { 0.0 } else { -0.5 };
    let xd = f64::from(dst_rect.x0) + 0.5;
    for (ry, dst_row) in out.chunks_exact_mut(row_bytes).enumerate() {
        let yd = f64::from(dst_rect.y0) + ry as f64 + 0.5;
        let u0 = inv.inv_a * xd + inv.inv_c * yd + inv.inv_e + bias;
        let v0 = inv.inv_b * xd + inv.inv_d * yd + inv.inv_f + bias;
        if !u0.is_finite() || !v0.is_finite() || u0.abs() > 1e8 || v0.abs() > 1e8 {
            return None;
        }
        let sx0 = (u0 * 65536.0).round() as i64;
        let sy0 = (v0 * 65536.0).round() as i64;
        if nearest {
            warp_row_nearest(src_buf, dst_row, sx0, sy0, &inv);
        } else {
            warp_row_bilinear(src_buf, dst_row, sx0, sy0, &inv);
        }
    }
    Some(Surface::from_interleaved(PixelFormat::RGBA8, dst_rect, &out))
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
    if !pl.spec.high_quality {
        let [a, b, c, d, e, f] = seq.transform;
        let dx = f64::from(pl.dx);
        let dy = f64::from(pl.dy);
        let total_affine = [a, b, c, d, a * dx + c * dy + e, b * dx + d * dy + f];
        if let Some(mut surface) = warp_flat_rgba8_affine(base_px, pl.fw, pl.fh, total_affine, pl.spec.doc_size, false) {
            if pl.has_alpha {
                surface.prune();
            }
            return Ok(surface);
        }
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
    let sx = f64::from(pl.fw) / f64::from(pw);
    let sy = f64::from(pl.fh) / f64::from(ph);
    let [a, b, c, d, e, f] = seq.transform;
    let dx = f64::from(pl.dx);
    let dy = f64::from(pl.dy);
    let total_affine = [a * sx, b * sx, c * sy, d * sy, a * dx + c * dy + e, b * dx + d * dy + f];
    if let Some(mut surface) = warp_flat_rgba8_affine(&preview_rgba, pw, ph, total_affine, pl.spec.doc_size, pl.spec.div >= 4) {
        if pl.has_alpha {
            surface.prune();
        }
        return Ok(surface);
    }
    let small_rect = Rect::new(0, 0, pw as i32, ph as i32);
    let small = Surface::from_interleaved(PixelFormat::RGBA8, small_rect, &preview_rgba);
    let total_h = affine_to_homography(total_affine);
    warp_linked_surface(&small, small_rect, &total_h, pl.spec.doc_size, pl.spec.div, false)
}

/// Decoded, scaled, and positioned linked frame stored as flat RGBA8 bytes without surface tiling.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) struct FlatRgba8Frame {
    pub width: u32,
    pub height: u32,
    pub ox: i32,
    pub oy: i32,
    pub has_alpha: bool,
    pub pixels: Vec<u8>,
}

#[cfg(not(target_arch = "wasm32"))]
fn has_skipped_fast_ext(path: &Path) -> bool {
    path.extension().is_some_and(|e| {
        e.eq_ignore_ascii_case("tga") || e.eq_ignore_ascii_case("tif") || e.eq_ignore_ascii_case("tiff")
    })
}

/// Decodes a linked image directly into a flat RGBA8 frame buffer without allocating or tiling a
/// `Surface`, when `seq.transform` is an integer-aligned pure translation, the extension is not
/// `tga`/`tif`/`tiff`, and any embedded ICC profile matches an sRGB document.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn decode_linked_flat_rgba8_from_bytes(
    bytes: &[u8],
    path: &Path,
    seq: &LinkedSequence,
    doc_size: Size,
    div: u8,
    doc_is_srgb: bool,
) -> Result<Option<FlatRgba8Frame>> {
    let Some((tx, ty)) = is_pure_translation(seq.transform) else {
        return Ok(None);
    };
    if has_skipped_fast_ext(path) {
        return Ok(None);
    }
    let Ok(img) = photocraft_codecs::decode_with(bytes, &photocraft_codecs::DecodeOptions::default()) else {
        return Ok(None);
    };
    if !icc_allows_fast_srgb(img.icc.as_deref(), doc_is_srgb) {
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
    let (fw, fh, base_px) = if scale < 0.999 {
        crate::animation_sequence_cmds::downscale_rgba8(w, h, &rgba, scale)
    } else {
        (w, h, rgba)
    };
    let (dx, dy) = crate::animation_sequence_cmds::center_offset(fw, fh, doc_size, seq.center_align);
    let ox = dx.saturating_add(tx);
    let oy = dy.saturating_add(ty);
    let eff_div = normalize_divisor(div);
    let (width, height, pixels) = if eff_div > 1 {
        downscale_rgba8_fast_div(fw, fh, &base_px, eff_div)
    } else {
        (fw, fh, base_px)
    };
    Ok(Some(FlatRgba8Frame { width, height, ox, oy, has_alpha, pixels }))
}

#[cfg(not(target_arch = "wasm32"))]
fn decode_linked_fast_rgba8(
    bytes: &[u8],
    path: &Path,
    seq: &LinkedSequence,
    spec: FastDecodeSpec,
) -> Result<Option<Surface>> {
    if spec.target_fmt != PixelFormat::RGBA8 || has_skipped_fast_ext(path) {
        return Ok(None);
    }
    let Ok(img) = photocraft_codecs::decode_with(bytes, &photocraft_codecs::DecodeOptions::default()) else {
        return Ok(None);
    };
    if !icc_allows_fast_srgb(img.icc.as_deref(), spec.doc_is_srgb) {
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

/// Decodes and downscales a pure-translation linked frame directly into a compact
/// [`ReducedLinkedFrame`] without allocating or tiling a full-resolution `Surface`.
#[cfg(not(target_arch = "wasm32"))]
fn decode_linked_reduced_rgba8(
    bytes: &[u8],
    path: &Path,
    seq: &LinkedSequence,
    spec: FastDecodeSpec,
) -> Result<Option<ReducedLinkedFrame>> {
    if spec.div <= 1 || spec.high_quality || spec.target_fmt != PixelFormat::RGBA8 || has_skipped_fast_ext(path) {
        return Ok(None);
    }
    let Some((tx, ty)) = is_pure_translation(seq.transform) else {
        return Ok(None);
    };
    let Ok(img) = photocraft_codecs::decode_with(bytes, &photocraft_codecs::DecodeOptions::default()) else {
        return Ok(None);
    };
    if !icc_allows_fast_srgb(img.icc.as_deref(), spec.doc_is_srgb) {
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
    let (pw, ph, small) = downscale_rgba8_fast_div(fw, fh, base_px, spec.div);
    Ok(Some(ReducedLinkedFrame {
        width: pw,
        height: ph,
        ox: dx.saturating_add(tx),
        oy: dy.saturating_add(ty),
        full_w: fw,
        full_h: fh,
        div: spec.div,
        has_alpha,
        rgba8: Arc::new(small),
    }))
}

/// Decodes one linked frame into the global bounded LRU cache, storing a compact
/// [`ReducedLinkedFrame`] (4x-16x smaller, zero block expansion) when `div > 1` on a pure
/// translation RGBA8 layer, or a full `Surface` otherwise.
#[cfg(not(target_arch = "wasm32"))]
fn resolve_and_cache_linked(
    seq: &LinkedSequence,
    file_index: u32,
    doc_size: Size,
    target_fmt: PixelFormat,
    preview_divisor: u8,
    doc_is_srgb: bool,
) -> Result<()> {
    let div = normalize_divisor(preview_divisor);
    let key = LinkedFrameKey::from_seq(seq, file_index, doc_size, target_fmt, div);
    if global_cache().contains(&key) {
        return Ok(());
    }
    let rel = seq
        .files
        .get(file_index as usize)
        .ok_or_else(|| EngineError::Other(format!("linked frame index {file_index} out of bounds")))?;
    let path = resolve_linked_path(&seq.base_dir, rel);
    let bytes = crate::allocation::read_file_within(&path, crate::animation_sequence_cmds::MAX_SINGLE_FILE_BYTES)
        .map_err(|e| EngineError::Other(format!("read `{}`: {e}", path.display())))?;
    let spec = FastDecodeSpec { doc_size, target_fmt, div, high_quality: false, doc_is_srgb };
    if let Some(reduced) = decode_linked_reduced_rgba8(&bytes, &path, seq, spec)? {
        global_cache().insert_reduced(key, reduced);
        return Ok(());
    }
    let surface = decode_linked_bytes(&bytes, &path, seq, spec)?;
    global_cache().insert(key, surface);
    Ok(())
}

fn surface_is_empty_transparent(s: &Surface) -> bool {
    s.tile_count() == 0 && s.format().alpha && s.default_bytes().iter().all(|&b| b == 0)
}

fn non_linked_video_empty_at(v: &photocraft_doc::VideoData, frame: usize) -> bool {
    if v.is_empty() {
        return true;
    }
    let Some(at) = v.resolved_source_frame(frame) else {
        return true;
    };
    if !v.show_altered
        && let Some(orig) = &v.original_frames
    {
        return orig.get(at).is_none_or(surface_is_empty_transparent);
    }
    let Some(cid) = v.cel_at(at) else {
        return true;
    };
    if cid.is_empty() {
        return true;
    }
    v.cel(cid).is_none_or(|c| surface_is_empty_transparent(&c.surface))
}

fn can_use_direct_reduced_playback_at(doc: &photocraft_doc::Document, cur: usize) -> bool {
    use photocraft_doc::{AdvancedBlending, BlendIf, BlendMode, ColorMode, LayerContent, SampleType};

    if doc.mode != ColorMode::Rgb
        || doc.depth != SampleType::U8
        || doc.has_active_anim_fx()
        || doc.has_active_anim_motion()
        || doc.has_active_anim_puppet()
    {
        return false;
    }
    let mut saw_linked = false;
    for l in &doc.layers {
        let props = doc.props_at(l, cur);
        if !props.visible || props.opacity <= 0.0 {
            continue;
        }
        let plain_style = props.blend == BlendMode::Normal
            && !l.clipped
            && l.mask.is_none()
            && l.vector_mask.is_none()
            && l.effects.items.is_empty()
            && l.excluded_channels == 0
            && l.blend_if == BlendIf::default()
            && l.advanced == AdvancedBlending::default()
            && l.fill_opacity >= 0.999;
        if !plain_style {
            return false;
        }
        if let Some(v) = &l.video {
            let Some(seq) = &v.linked else {
                if non_linked_video_empty_at(v, cur) {
                    continue;
                }
                return false;
            };
            if v.is_empty() || is_pure_translation(seq.transform).is_none() || (!v.show_altered && v.original_frames.is_some()) {
                return false;
            }
            if let Some(at) = v.resolved_source_frame(cur)
                && v.cel_at(at).is_some_and(|cid| !cid.is_empty() && v.cel(cid).is_some_and(|c| c.linked_index.is_none()))
            {
                return false;
            }
            saw_linked = true;
            continue;
        }
        match &l.content {
            LayerContent::Raster(s) if (doc.is_background(l.id) && s.tile_count() == 0) || surface_is_empty_transparent(s) => {}
            _ => return false,
        }
    }
    saw_linked
}

/// Returns `true` when `doc` can composite directly at reduced `1/2` or `1/4` resolution from
/// compact [`ReducedLinkedFrame`] entries during playback without full-resolution CPU expansion.
pub fn can_use_direct_reduced_playback(doc: &photocraft_doc::Document) -> bool {
    let cur = doc.timeline.as_ref().map_or(0, |t| t.current);
    can_use_direct_reduced_playback_at(doc, cur)
}

fn fill_premul_bg(buf: &mut [u8], default_bytes: &[u8], opacity: f32) -> bool {
    let (r, g, b, a) = match default_bytes {
        [r, g, b, a, ..] => (*r, *g, *b, *a),
        _ => (0, 0, 0, 0),
    };
    let eff_a = ((f32::from(a) * opacity.clamp(0.0, 1.0)).round() as u32).min(255);
    if eff_a == 0 {
        return false;
    }
    let pr = ((u32::from(r) * eff_a + 127) / 255) as u8;
    let pg = ((u32::from(g) * eff_a + 127) / 255) as u8;
    let pb = ((u32::from(b) * eff_a + 127) / 255) as u8;
    let pa = eff_a as u8;
    for px in buf.as_chunks_mut::<4>().0 {
        px.copy_from_slice(&[pr, pg, pb, pa]);
    }
    pa == 255
}

fn composite_reduced_over(dst: &mut [u8], pw: usize, ph: usize, frame: &ReducedLinkedFrame, opacity: f32) {
    let div = i32::from(frame.div.max(1));
    let ox = frame.ox.div_euclid(div);
    let oy = frame.oy.div_euclid(div);
    let sw = frame.width as usize;
    let sh = frame.height as usize;
    let op_u8 = (opacity.clamp(0.0, 1.0) * 255.0).round() as u32;
    if op_u8 == 0 || sw == 0 || sh == 0 {
        return;
    }
    let y0 = oy.max(0) as usize;
    let y1 = oy.saturating_add(sh as i32).clamp(0, ph as i32) as usize;
    let x0 = ox.max(0) as usize;
    let x1 = ox.saturating_add(sw as i32).clamp(0, pw as i32) as usize;
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    let src = &frame.rgba8;
    for dy in y0..y1 {
        let sy = (dy as i32 - oy) as usize;
        let dst_row = dy * pw * 4;
        let src_row = sy * sw * 4;
        for dx in x0..x1 {
            let sx = (dx as i32 - ox) as usize;
            let soff = src_row + sx * 4;
            let doff = dst_row + dx * 4;
            let Some(&[sr, sg, sb, sa]) = src.get(soff..soff + 4) else { continue };
            let eff_a = (u32::from(sa) * op_u8 + 127) / 255;
            if eff_a == 0 {
                continue;
            }
            if eff_a == 255 {
                if let Some(d) = dst.get_mut(doff..doff + 4) {
                    d.copy_from_slice(&[sr, sg, sb, 255]);
                }
                continue;
            }
            let pr = (u32::from(sr) * eff_a + 127) / 255;
            let pg = (u32::from(sg) * eff_a + 127) / 255;
            let pb = (u32::from(sb) * eff_a + 127) / 255;
            let inv = 255 - eff_a;
            if let Some(d) = dst.get_mut(doff..doff + 4) {
                d[0] = (pr + (u32::from(d[0]) * inv + 127) / 255).min(255) as u8;
                d[1] = (pg + (u32::from(d[1]) * inv + 127) / 255).min(255) as u8;
                d[2] = (pb + (u32::from(d[2]) * inv + 127) / 255).min(255) as u8;
                d[3] = (eff_a + (u32::from(d[3]) * inv + 127) / 255).min(255) as u8;
            }
        }
    }
}

/// Composites `doc` at `frame` directly into a compact premultiplied RGBA8 buffer of size
/// `(doc_w / div, doc_h / div)` from cached [`ReducedLinkedFrame`] entries. Returns `None` if
/// any visible linked layer's frame at `frame` is not yet cached at `div`.
pub fn compose_direct_reduced_playback_rgba8(
    doc: &photocraft_doc::Document,
    frame: usize,
    div: u8,
) -> Option<(u32, u32, Vec<u8>, bool)> {
    let div = normalize_divisor(div);
    if div <= 1 || !can_use_direct_reduced_playback_at(doc, frame) {
        return None;
    }
    let pw = doc.size.width.div_ceil(u32::from(div)).max(1);
    let ph = doc.size.height.div_ceil(u32::from(div)).max(1);
    let total_bytes = (pw as usize).checked_mul(ph as usize)?.checked_mul(4)?;
    let target_fmt = PixelFormat::RGBA8;

    enum ReducedLayerSource<'a> {
        Linked(ReducedLinkedFrame),
        Bg(&'a [u8]),
    }

    let mut resolved_layers: Vec<(ReducedLayerSource<'_>, f32)> = Vec::with_capacity(doc.layers.len());
    for l in &doc.layers {
        let props = doc.props_at(l, frame);
        if !props.visible || props.opacity <= 0.0 {
            continue;
        }
        if let Some(v) = &l.video {
            let Some(seq) = &v.linked else {
                continue;
            };
            let Some(at) = v.resolved_source_frame(frame) else { continue };
            let Some(cid) = v.cel_at(at) else { continue };
            let Some(cel) = v.cel(cid) else { continue };
            if let Some(idx) = cel.linked_index {
                let reduced = lookup_cached_reduced(seq, idx, doc.size, target_fmt, div)?;
                resolved_layers.push((ReducedLayerSource::Linked(reduced), props.opacity));
            }
        } else if let photocraft_doc::LayerContent::Raster(s) = &l.content
            && s.default_bytes().get(3).copied().unwrap_or(255) > 0
        {
            resolved_layers.push((ReducedLayerSource::Bg(s.default_bytes()), props.opacity));
        }
    }

    let mut out = vec![0u8; total_bytes];
    let mut opaque = false;
    for (src, opacity) in resolved_layers {
        match src {
            ReducedLayerSource::Bg(bg) => {
                opaque |= fill_premul_bg(&mut out, bg, opacity);
            }
            ReducedLayerSource::Linked(rf) => {
                let covers_all = !rf.has_alpha
                    && opacity >= 0.999
                    && rf.ox <= 0
                    && rf.oy <= 0
                    && rf.width >= pw
                    && rf.height >= ph;
                composite_reduced_over(&mut out, pw as usize, ph as usize, &rf, opacity);
                opaque |= covers_all;
            }
        }
    }
    Some((pw, ph, out, opaque))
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
    resolve_linked_surface_with_quality_srgb(
        seq,
        file_index,
        doc_size,
        target_fmt,
        preview_divisor,
        false,
        target_fmt.mode == photocraft_color::ColorMode::Rgb,
    )
}

/// Like [`resolve_linked_surface`], passing whether the target document uses standard sRGB.
pub(crate) fn resolve_linked_surface_srgb(
    seq: &LinkedSequence,
    file_index: u32,
    doc_size: Size,
    target_fmt: PixelFormat,
    preview_divisor: u8,
    doc_is_srgb: bool,
) -> Result<Surface> {
    resolve_linked_surface_with_quality_srgb(seq, file_index, doc_size, target_fmt, preview_divisor, false, doc_is_srgb)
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
    resolve_linked_surface_with_quality_srgb(
        seq,
        file_index,
        doc_size,
        target_fmt,
        preview_divisor,
        high_quality,
        target_fmt.mode == photocraft_color::ColorMode::Rgb,
    )
}

/// Like [`resolve_linked_surface_with_quality`], passing whether the target document uses standard sRGB.
pub(crate) fn resolve_linked_surface_with_quality_srgb(
    seq: &LinkedSequence,
    file_index: u32,
    doc_size: Size,
    target_fmt: PixelFormat,
    preview_divisor: u8,
    high_quality: bool,
    doc_is_srgb: bool,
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
        let spec = FastDecodeSpec { doc_size, target_fmt, div, high_quality, doc_is_srgb };
        let surface = decode_linked_bytes(&bytes, &path, seq, spec)?;
        global_cache().insert(key, surface.clone());
        Ok(surface)
    }

    #[cfg(target_arch = "wasm32")]
    {
        let _ = (path, doc_is_srgb);
        Err(EngineError::Other("reading linked image sequences from disk is unavailable on the web".into()))
    }
}

/// Options for decoding a linked frame surface during export / Playblast.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy)]
pub(crate) struct ExportSurfaceOpts {
    pub doc_size: Size,
    pub target_fmt: PixelFormat,
    pub preview_divisor: u8,
    pub high_quality: bool,
    pub doc_is_srgb: bool,
}

/// Like [`resolve_linked_surface_for_export`], reading encoded bytes via `read_bytes` (e.g. from an
/// async SSD prefetcher) when the frame is not already present in the live playback LRU cache.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn resolve_linked_surface_for_export_with<F>(
    seq: &LinkedSequence,
    file_index: u32,
    opts: ExportSurfaceOpts,
    read_bytes: F,
) -> Result<Surface>
where
    F: FnOnce(&Path) -> Result<Vec<u8>>,
{
    let div = if opts.high_quality { 1 } else { normalize_divisor(opts.preview_divisor) };
    let hq_key = opts.high_quality && div == 1 && has_non_identity_transform(seq) && is_pure_translation(seq.transform).is_none();
    let key = LinkedFrameKey::from_seq_with_quality(seq, file_index, opts.doc_size, opts.target_fmt, div, hq_key);
    if let Some(hit) = global_cache().get(&key) {
        return Ok(hit);
    }
    if div > 1 && !opts.high_quality {
        let full_key = LinkedFrameKey::from_seq_with_quality(seq, file_index, opts.doc_size, opts.target_fmt, 1, false);
        if let Some(hit) = global_cache().get(&full_key) {
            return Ok(hit);
        }
    }
    let path = linked_frame_path(seq, file_index)
        .ok_or_else(|| EngineError::Other(format!("linked frame index {file_index} out of bounds")))?;
    let bytes = read_bytes(&path)?;
    let spec = FastDecodeSpec {
        doc_size: opts.doc_size,
        target_fmt: opts.target_fmt,
        div,
        high_quality: opts.high_quality,
        doc_is_srgb: opts.doc_is_srgb,
    };
    decode_linked_bytes(&bytes, &path, seq, spec)
}

/// Decodes a linked frame for Playblast / export without inserting into the live playback LRU cache.
///
/// Reuses any already-cached frame (including a cached full-resolution `div = 1` surface when
/// `div > 1 && !high_quality`), and otherwise decodes directly from disk without evicting live
/// timeline playback entries.
pub fn resolve_linked_surface_for_export(
    seq: &LinkedSequence,
    file_index: u32,
    doc_size: Size,
    target_fmt: PixelFormat,
    preview_divisor: u8,
    high_quality: bool,
) -> Result<Surface> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let opts = ExportSurfaceOpts {
            doc_size,
            target_fmt,
            preview_divisor,
            high_quality,
            doc_is_srgb: target_fmt.mode == photocraft_color::ColorMode::Rgb,
        };
        resolve_linked_surface_for_export_with(seq, file_index, opts, |path| {
            crate::allocation::read_file_within(path, crate::animation_sequence_cmds::MAX_SINGLE_FILE_BYTES)
                .map_err(|e| EngineError::Other(format!("read `{}`: {e}", path.display())))
        })
    }

    #[cfg(target_arch = "wasm32")]
    {
        let _ = (seq, file_index, doc_size, target_fmt, preview_divisor, high_quality);
        Err(EngineError::Other("reading linked image sequences from disk is unavailable on the web".into()))
    }
}

// ---------- Async Latest-Wins Background Streamer ----------

/// One visible linked-sequence layer's prefetch target for multi-layer interleaved streaming.
#[derive(Clone)]
pub struct LinkedPrefetchTarget {
    pub seq: Arc<LinkedSequence>,
    pub primary_index: Option<u32>,
    pub lookahead_indices: Vec<u32>,
    pub doc_size: Size,
    pub target_fmt: PixelFormat,
    pub preview_divisor: u8,
    pub doc_is_srgb: bool,
}

#[cfg(any(not(target_arch = "wasm32"), test))]
#[derive(Clone)]
struct DecodeWorkItem {
    key: LinkedFrameKey,
    seq: Arc<LinkedSequence>,
    file_index: u32,
    doc_size: Size,
    target_fmt: PixelFormat,
    preview_divisor: u8,
    doc_is_srgb: bool,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone)]
struct StreamJob {
    generation: u64,
    primary_keys: Vec<LinkedFrameKey>,
    primary_count: usize,
    work: Vec<DecodeWorkItem>,
    playing: bool,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, PartialEq, Eq)]
struct DispatchedTag {
    keys: Vec<LinkedFrameKey>,
    playing: bool,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone)]
struct ActiveJobInfo {
    primary_keys: Vec<LinkedFrameKey>,
    playing: bool,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
struct StreamerState {
    pending: Option<StreamJob>,
    active: Option<ActiveJobInfo>,
    last_dispatched: Option<DispatchedTag>,
}

#[cfg(test)]
fn collect_uncached_work_indices(
    primary_index: Option<u32>,
    lookahead_indices: &[u32],
    mut is_cached_fn: impl FnMut(u32) -> bool,
) -> Vec<u32> {
    let cap = lookahead_indices.len() + usize::from(primary_index.is_some());
    let mut out = Vec::with_capacity(cap);
    let mut seen = Vec::with_capacity(cap);
    for idx in primary_index.into_iter().chain(lookahead_indices.iter().copied()) {
        if seen.contains(&idx) {
            continue;
        }
        seen.push(idx);
        if !is_cached_fn(idx) {
            out.push(idx);
        }
    }
    out
}

#[cfg(any(not(target_arch = "wasm32"), test))]
fn interleave_prefetch_targets(
    targets: &[LinkedPrefetchTarget],
    playing: bool,
    mut is_cached_fn: impl FnMut(&LinkedFrameKey) -> bool,
) -> (Vec<DecodeWorkItem>, usize, Vec<LinkedFrameKey>) {
    const MAX_LOOKAHEAD_IDLE_EXTENDED: usize = MAX_LOOKAHEAD_IDLE + 23;
    let per_layer_cap = if playing {
        MAX_LOOKAHEAD_PLAYING
    } else {
        targets
            .iter()
            .map(|t| t.lookahead_indices.len())
            .max()
            .unwrap_or(0)
            .clamp(MAX_LOOKAHEAD_IDLE, MAX_LOOKAHEAD_IDLE_EXTENDED)
    };
    let total_lookahead_cap = per_layer_cap.saturating_mul(targets.len().clamp(1, 4));
    let mut out = Vec::new();
    let mut seen: Vec<LinkedFrameKey> = Vec::new();
    let mut primary_keys = Vec::new();

    for t in targets {
        let div = normalize_divisor(t.preview_divisor);
        if let Some(idx) = t.primary_index {
            let key = LinkedFrameKey::from_seq(&t.seq, idx, t.doc_size, t.target_fmt, div);
            if !primary_keys.contains(&key) {
                primary_keys.push(key);
            }
            if !seen.contains(&key) && !is_cached_fn(&key) {
                seen.push(key);
                out.push(DecodeWorkItem {
                    key,
                    seq: Arc::clone(&t.seq),
                    file_index: idx,
                    doc_size: t.doc_size,
                    target_fmt: t.target_fmt,
                    preview_divisor: div,
                    doc_is_srgb: t.doc_is_srgb,
                });
            }
        }
    }
    let primary_count = out.len();

    let max_steps = targets.iter().map(|t| t.lookahead_indices.len().min(per_layer_cap)).max().unwrap_or(0);
    let mut lookahead_added = 0usize;
    'outer: for step in 0..max_steps {
        for t in targets {
            let Some(&idx) = t.lookahead_indices.get(step) else { continue };
            let div = normalize_divisor(t.preview_divisor);
            let key = LinkedFrameKey::from_seq(&t.seq, idx, t.doc_size, t.target_fmt, div);
            if seen.contains(&key) || is_cached_fn(&key) {
                continue;
            }
            seen.push(key);
            out.push(DecodeWorkItem {
                key,
                seq: Arc::clone(&t.seq),
                file_index: idx,
                doc_size: t.doc_size,
                target_fmt: t.target_fmt,
                preview_divisor: div,
                doc_is_srgb: t.doc_is_srgb,
            });
            lookahead_added += 1;
            if lookahead_added >= total_lookahead_cap {
                break 'outer;
            }
        }
    }
    (out, primary_count, primary_keys)
}

#[cfg(not(target_arch = "wasm32"))]
fn decode_pool() -> Option<&'static rayon::ThreadPool> {
    static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        let threads = (std::thread::available_parallelism().map(usize::from).unwrap_or(4) / 2).clamp(2, 6);
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("pc-linked-dec-{i}"))
            .build()
            .ok()
    })
    .as_ref()
}

#[cfg(not(target_arch = "wasm32"))]
fn playback_batch_size(playing: bool) -> usize {
    if playing {
        decode_pool().map_or(2, |pool| pool.current_num_threads()).clamp(2, 6)
    } else {
        2
    }
}

/// Asynchronous background decoder implementing multi-layer interleaved lookahead prefetching
/// and Latest-Wins cancellation while scrubbing.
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
                    guard.active = Some(ActiveJobInfo {
                        primary_keys: j.primary_keys.clone(),
                        playing: j.playing,
                    });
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

    fn decode_item_if_uncached(&self, job_gen: u64, item: &DecodeWorkItem) -> bool {
        if self.is_stale(job_gen) || global_cache().contains(&item.key) {
            return false;
        }
        if resolve_and_cache_linked(
            &item.seq,
            item.file_index,
            item.doc_size,
            item.target_fmt,
            item.preview_divisor,
            item.doc_is_srgb,
        )
        .is_ok()
        {
            self.mark_frame_ready();
            return true;
        }
        false
    }

    fn decode_chunk(&self, job_gen: u64, chunk: &[DecodeWorkItem]) {
        use rayon::prelude::*;

        if let Some(pool) = decode_pool() {
            pool.install(|| {
                chunk.par_iter().for_each(|item| {
                    let _ = self.decode_item_if_uncached(job_gen, item);
                });
            });
        } else {
            for item in chunk {
                let _ = self.decode_item_if_uncached(job_gen, item);
            }
        }
    }

    fn run_job(&self, job: StreamJob) {
        if self.is_stale(job.generation) {
            return;
        }
        let batch = playback_batch_size(job.playing);
        if job.playing {
            for (chunk_idx, chunk) in job.work.chunks(batch).enumerate() {
                if self.is_stale(job.generation) {
                    return;
                }
                if chunk_idx > 0 && self.has_pending() {
                    return;
                }
                self.decode_chunk(job.generation, chunk);
            }
            return;
        }
        let (primaries, lookahead) = job.work.split_at(job.primary_count.min(job.work.len()));
        if !primaries.is_empty() {
            self.decode_chunk(job.generation, primaries);
        }
        for chunk in lookahead.chunks(batch) {
            if self.is_stale(job.generation) {
                return;
            }
            self.decode_chunk(job.generation, chunk);
        }
    }

    fn enqueue_single_urgent(&self, target: LinkedPrefetchTarget) {
        let playing = is_playback_active();
        let div = normalize_divisor(target.preview_divisor);
        let Some(idx) = target.primary_index else { return };
        let key = LinkedFrameKey::from_seq(&target.seq, idx, target.doc_size, target.target_fmt, div);
        if global_cache().contains(&key) {
            return;
        }
        let item = DecodeWorkItem {
            key,
            seq: target.seq,
            file_index: idx,
            doc_size: target.doc_size,
            target_fmt: target.target_fmt,
            preview_divisor: div,
            doc_is_srgb: target.doc_is_srgb,
        };
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if playing && let Some(pending) = state.pending.as_mut() {
            if !pending.work.iter().any(|w| w.key == key) {
                pending.work.insert(0, item);
                pending.primary_count += 1;
                if !pending.primary_keys.contains(&key) {
                    pending.primary_keys.push(key);
                }
                self.cvar.notify_one();
            }
            return;
        }
        let job_gen = if playing && state.active.as_ref().is_some_and(|a| a.playing) {
            self.generation.load(Ordering::Acquire)
        } else {
            self.generation.fetch_add(1, Ordering::AcqRel).wrapping_add(1)
        };
        state.pending = Some(StreamJob {
            generation: job_gen,
            primary_keys: vec![key],
            primary_count: 1,
            work: vec![item],
            playing,
        });
        state.last_dispatched = Some(DispatchedTag { keys: vec![key], playing });
        self.cvar.notify_one();
    }

    fn enqueue_batch(&self, targets: Vec<LinkedPrefetchTarget>, playing: bool) {
        let playing = playing || is_playback_active();
        let (work, primary_count, primary_keys) = interleave_prefetch_targets(&targets, playing, |key| global_cache().contains(key));
        if work.is_empty() {
            return;
        }
        let keys: Vec<LinkedFrameKey> = work.iter().map(|w| w.key).collect();
        let tag = DispatchedTag { keys, playing };
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if state.last_dispatched.as_ref() == Some(&tag) && (state.pending.is_some() || state.active.is_some()) {
            return;
        }
        state.last_dispatched = Some(tag);

        let keep_active_gen = if playing {
            state.active.as_ref().is_some_and(|a| a.playing)
                || state.pending.as_ref().is_some_and(|p| p.playing)
        } else {
            state.active.as_ref().is_some_and(|a| !a.playing && a.primary_keys == primary_keys)
        };
        let job_gen = if keep_active_gen {
            self.generation.load(Ordering::Acquire)
        } else {
            self.generation.fetch_add(1, Ordering::AcqRel).wrapping_add(1)
        };
        state.pending = Some(StreamJob {
            generation: job_gen,
            primary_keys,
            primary_count,
            work,
            playing,
        });
        self.cvar.notify_one();
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn global_streamer() -> &'static Arc<LinkedSeqStreamer> {
    static STREAMER: OnceLock<Arc<LinkedSeqStreamer>> = OnceLock::new();
    STREAMER.get_or_init(LinkedSeqStreamer::start)
}

/// Enqueues an async decode for `file_index`, merging into pending playback batches when playing
/// so simultaneous linked layers never cancel each other.
pub fn request_frame(
    seq: Arc<LinkedSequence>,
    file_index: u32,
    doc_size: Size,
    target_fmt: PixelFormat,
    preview_divisor: u8,
) {
    request_frame_srgb(
        seq,
        file_index,
        doc_size,
        target_fmt,
        preview_divisor,
        target_fmt.mode == photocraft_color::ColorMode::Rgb,
    );
}

/// Like [`request_frame`], passing whether the target document uses standard sRGB.
pub(crate) fn request_frame_srgb(
    seq: Arc<LinkedSequence>,
    file_index: u32,
    doc_size: Size,
    target_fmt: PixelFormat,
    preview_divisor: u8,
    doc_is_srgb: bool,
) {
    #[cfg(not(target_arch = "wasm32"))]
    global_streamer().enqueue_single_urgent(LinkedPrefetchTarget {
        seq,
        primary_index: Some(file_index),
        lookahead_indices: Vec::new(),
        doc_size,
        target_fmt,
        preview_divisor,
        doc_is_srgb,
    });
    #[cfg(target_arch = "wasm32")]
    let _ = (seq, file_index, doc_size, target_fmt, preview_divisor, doc_is_srgb);
}

/// Enqueues one interleaved multi-layer prefetch batch across all visible linked layers so
/// frame `N+1` of every layer decodes before frame `N+2`, without layers cancelling each other.
pub fn request_lookahead_batch(targets: Vec<LinkedPrefetchTarget>, playing: bool) {
    #[cfg(not(target_arch = "wasm32"))]
    global_streamer().enqueue_batch(targets, playing);
    #[cfg(target_arch = "wasm32")]
    let _ = (targets, playing);
}

/// Enqueues an async decode for an optional primary frame plus upcoming lookahead frames.
pub fn request_lookahead(
    seq: Arc<LinkedSequence>,
    primary_index: Option<u32>,
    lookahead_indices: Vec<u32>,
    doc_size: Size,
    target_fmt: PixelFormat,
    preview_divisor: u8,
    playing: bool,
) {
    request_lookahead_batch(
        vec![LinkedPrefetchTarget {
            seq,
            primary_index,
            lookahead_indices,
            doc_size,
            target_fmt,
            preview_divisor,
            doc_is_srgb: target_fmt.mode == photocraft_color::ColorMode::Rgb,
        }],
        playing,
    );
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

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn warp_flat_rgba8_affine_matches_bilinear_warp_surface_clipped() {
        let (sw, sh) = (32u32, 24u32);
        let mut src_rgba = vec![0u8; (sw * sh * 4) as usize];
        let mut src_surf = Surface::new(PixelFormat::RGBA8);
        for y in 0..sh {
            for x in 0..sw {
                let r = ((x * 255) / (sw - 1)) as u8;
                let g = ((y * 255) / (sh - 1)) as u8;
                let b = (((x + y) * 127) / (sw + sh - 2)) as u8;
                let a = if x < 16 && y < 12 { 190 } else { 255 };
                let off = (y as usize * sw as usize + x as usize) * 4;
                src_rgba[off..off + 4].copy_from_slice(&[r, g, b, a]);
                src_surf.write_pixel(
                    x as i32,
                    y as i32,
                    &[f32::from(r) / 255.0, f32::from(g) / 255.0, f32::from(b) / 255.0, f32::from(a) / 255.0],
                );
            }
        }
        let doc_size = Size::new(96, 80);
        let angle = 22.0f64.to_radians();
        let (cos_a, sin_a) = (angle.cos(), angle.sin());
        let (sx, sy) = (1.25f64, 0.85f64);
        let affine = [sx * cos_a, sx * sin_a, -sy * sin_a, sy * cos_a, 24.5, 14.25];
        let fast = warp_flat_rgba8_affine(&src_rgba, sw, sh, affine, doc_size, false).expect("valid warp");
        let clip = Rect::from_size(doc_size);
        let ref_surf = warp_surface_clipped(&src_surf, Rect::new(0, 0, sw as i32, sh as i32), &affine_to_homography(affine), Interp::Bilinear, clip)
            .expect("ref warp");

        let fb = fast.content_bounds();
        let rb = ref_surf.content_bounds();
        assert!(!fb.is_empty() && !rb.is_empty());
        assert!((fb.x0 - rb.x0).abs() <= 1 && (fb.y0 - rb.y0).abs() <= 1);
        assert!((fb.x1 - rb.x1).abs() <= 1 && (fb.y1 - rb.y1).abs() <= 1);

        let inv = invert_affine_for_warp(affine).expect("invertible");
        let mut checked_interior = 0usize;
        let mut p_fast = [0.0f32; 4];
        let mut p_ref = [0.0f32; 4];
        for y in rb.y0..rb.y1 {
            for x in rb.x0..rb.x1 {
                let xd = f64::from(x) + 0.5;
                let yd = f64::from(y) + 0.5;
                let u = inv.inv_a * xd + inv.inv_c * yd + inv.inv_e - 0.5;
                let v = inv.inv_b * xd + inv.inv_d * yd + inv.inv_f - 0.5;
                if u >= 1.5 && u <= f64::from(sw) - 2.5 && v >= 1.5 && v <= f64::from(sh) - 2.5 {
                    fast.read_pixel(x, y, &mut p_fast);
                    ref_surf.read_pixel(x, y, &mut p_ref);
                    for c in 0..4 {
                        let diff = (p_fast[c] - p_ref[c]).abs();
                        assert!(diff <= 2.0 / 255.0 + 1e-4, "pixel ({x},{y}) ch {c} diff {diff}");
                    }
                    checked_interior += 1;
                }
            }
        }
        assert!(checked_interior > 100);
        let nearest = warp_flat_rgba8_affine(&src_rgba, sw, sh, affine, doc_size, true).expect("nearest");
        assert!(!nearest.content_bounds().is_empty());
        assert!(warp_flat_rgba8_affine(&src_rgba, sw, sh, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], doc_size, false).is_none());
    }

    #[test]
    fn lookahead_cap_and_suppress_async_decode_guard() {
        let many: Vec<u32> = (0..32).collect();
        assert_eq!(cap_lookahead(many.clone(), true), (0..24).collect::<Vec<u32>>());
        assert_eq!(cap_lookahead(many, false), (0..8).collect::<Vec<u32>>());

        set_suppress_async_decode(true);
        assert!(async_decode_suppressed());
        set_suppress_async_decode(false);
        assert!(!async_decode_suppressed());
    }

    #[test]
    fn cached_surface_matches_verifies_tiles_and_preserves_lru() {
        let s0 = make_solid_surface(64, 64, [1.0, 0.0, 0.0, 1.0]);
        let s0_clone = s0.clone();
        let s1 = make_solid_surface(64, 64, [0.0, 1.0, 0.0, 1.0]);
        let s_other = make_solid_surface(64, 64, [1.0, 0.0, 0.0, 1.0]);
        let one_bytes = LinkedFrameCache::surface_bytes(&s0);
        let cache = LinkedFrameCache::with_max_bytes(one_bytes * 2);

        let seq = LinkedSequence {
            base_dir: format!("C:/seq-contains-matching-{}", std::process::id()),
            files: vec!["a.png".into(), "b.png".into(), "c.png".into()],
            ..Default::default()
        };
        let sz = Size::new(64, 64);
        let k0 = LinkedFrameKey::from_seq(&seq, 0, sz, PixelFormat::RGBA8, 1);
        let k1 = LinkedFrameKey::from_seq(&seq, 1, sz, PixelFormat::RGBA8, 1);
        let k2 = LinkedFrameKey::from_seq(&seq, 2, sz, PixelFormat::RGBA8, 1);

        cache.insert(k0, s0);
        cache.insert(k1, s1);

        assert!(cache.contains_matching(&k0, &s0_clone));
        assert!(!cache.contains_matching(&k0, &s_other));
        assert!(!cache.contains_matching(&k2, &s0_clone));

        // Inserting k2 must evict k0 because contains_matching does not promote k0 in LRU order.
        cache.insert(k2, make_solid_surface(64, 64, [0.0, 0.0, 1.0, 1.0]));
        assert!(!cache.contains(&k0), "k0 must remain oldest after contains_matching and be evicted");
        assert!(cache.contains(&k1), "k1 must remain cached");
        assert!(cache.contains(&k2), "k2 must remain cached");

        // Verify top-level cached_surface_matches against the global cache.
        insert_cached(k0, s0_clone.clone());
        assert!(cached_surface_matches(&seq, 0, sz, PixelFormat::RGBA8, 1, &s0_clone));
        assert!(!cached_surface_matches(&seq, 0, sz, PixelFormat::RGBA8, 1, &s_other));
    }

    #[test]
    fn collect_uncached_work_indices_deduplicates_primary_and_lookahead() {
        let work = collect_uncached_work_indices(Some(5), &[6, 5, 7, 6, 8, 9, 8], |idx| idx == 7 || idx == 9);
        assert_eq!(work, vec![5, 6, 8]);

        let primary_cached = collect_uncached_work_indices(Some(5), &[5, 6, 6, 7], |idx| idx == 5);
        assert_eq!(primary_cached, vec![6, 7]);

        let none_primary = collect_uncached_work_indices(None, &[3, 4, 3, 5], |idx| idx == 4);
        assert_eq!(none_primary, vec![3, 5]);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn resolve_linked_surface_for_export_does_not_pollute_global_cache() {
        let dir = std::env::temp_dir().join(format!("photocraft-linked-export-nocache-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        write_test_png(&dir, "frame_001.png", [40, 180, 220, 255]);

        let seq = LinkedSequence {
            base_dir: dir.to_string_lossy().into_owned(),
            files: vec!["frame_001.png".into()],
            center_align: false,
            scale: 1.0,
            transform: [1.0, 0.0, 0.0, 1.0, 4.0, 6.0],
        };
        let doc_sz = Size::new(64, 64);
        let key_full = LinkedFrameKey::from_seq_with_quality(&seq, 0, doc_sz, PixelFormat::RGBA8, 1, false);
        let key_half = LinkedFrameKey::from_seq_with_quality(&seq, 0, doc_sz, PixelFormat::RGBA8, 2, false);
        assert!(!global_cache().contains(&key_full));
        assert!(!global_cache().contains(&key_half));

        let exported = resolve_linked_surface_for_export(&seq, 0, doc_sz, PixelFormat::RGBA8, 1, false).unwrap();
        assert_eq!(exported.content_bounds(), Rect::new(4, 6, 12, 14));
        assert!(!global_cache().contains(&key_full), "export decode must not insert into global playback cache");

        // When a full-res div=1 surface is already in global_cache, div=2 export reuses it without disk IO or inserting div=2.
        insert_cached(key_full, exported.clone());
        let _ = std::fs::remove_file(dir.join("frame_001.png"));
        let reused = resolve_linked_surface_for_export(&seq, 0, doc_sz, PixelFormat::RGBA8, 2, false).unwrap();
        assert!(same_surface_tiles(&reused, &exported));
        assert!(!global_cache().contains(&key_half), "div=2 export must not pollute global cache when reusing div=1");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn decode_linked_flat_rgba8_skips_surface_tiling_for_pure_translation() {
        let dir = std::env::temp_dir().join(format!("photocraft-linked-flat-rgba8-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        write_test_png(&dir, "frame_001.png", [72, 164, 230, 255]);

        let seq = LinkedSequence {
            base_dir: dir.to_string_lossy().into_owned(),
            files: vec!["frame_001.png".into()],
            center_align: true,
            scale: 1.0,
            transform: [1.0, 0.0, 0.0, 1.0, 11.0, -5.0],
        };
        let path = linked_frame_path(&seq, 0).expect("valid index");
        assert_eq!(path, dir.join("frame_001.png"));
        assert!(linked_frame_path(&seq, 1).is_none());

        let doc_sz = Size::new(64, 48);
        let bytes = std::fs::read(&path).unwrap();
        let flat = decode_linked_flat_rgba8_from_bytes(&bytes, &path, &seq, doc_sz, 1, true)
            .unwrap()
            .expect("pure translation must decode flat RGBA8");
        let surf = resolve_linked_surface_for_export(&seq, 0, doc_sz, PixelFormat::RGBA8, 1, false).unwrap();
        let bounds = surf.content_bounds();
        assert_eq!((flat.ox, flat.oy), (bounds.x0, bounds.y0));
        assert_eq!((flat.width, flat.height), (bounds.width(), bounds.height()));

        let ref_f32 = surf.read_region(bounds);
        let ref_u8: Vec<u8> = ref_f32.iter().map(|&v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8).collect();
        assert_eq!(flat.pixels, ref_u8);

        let flat_half = decode_linked_flat_rgba8_from_bytes(&bytes, &path, &seq, doc_sz, 2, true)
            .unwrap()
            .expect("div=2 pure translation must decode reduced flat RGBA8");
        assert_eq!((flat_half.width, flat_half.height), (4, 4));
        assert_eq!((flat_half.ox, flat_half.oy), (flat.ox, flat.oy));
        assert_eq!(&flat_half.pixels[..4], &[72, 164, 230, 255]);

        let mut rotated = seq.clone();
        rotated.transform = [0.0, 1.0, -1.0, 0.0, 0.0, 0.0];
        assert!(decode_linked_flat_rgba8_from_bytes(&bytes, &path, &rotated, doc_sz, 1, true).unwrap().is_none());

        let mut scaled = seq;
        scaled.transform = [1.5, 0.0, 0.0, 1.5, 0.0, 0.0];
        assert!(decode_linked_flat_rgba8_from_bytes(&bytes, &path, &scaled, doc_sz, 1, true).unwrap().is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn interleave_prefetch_targets_alternates_layers_by_frame_step() {
        let mk_seq = |name: &str| {
            Arc::new(LinkedSequence {
                base_dir: name.into(),
                files: (0..8).map(|i| format!("f{i}.png")).collect(),
                center_align: true,
                scale: 1.0,
                transform: LinkedSequence::IDENTITY_TRANSFORM,
            })
        };
        let a = mk_seq("layer_a");
        let b = mk_seq("layer_b");
        let targets = vec![
            LinkedPrefetchTarget {
                seq: Arc::clone(&a),
                primary_index: Some(0),
                lookahead_indices: vec![1, 2, 3],
                doc_size: Size::new(32, 32),
                target_fmt: PixelFormat::RGBA8,
                preview_divisor: 1,
                doc_is_srgb: true,
            },
            LinkedPrefetchTarget {
                seq: Arc::clone(&b),
                primary_index: Some(0),
                lookahead_indices: vec![1, 2, 3],
                doc_size: Size::new(32, 32),
                target_fmt: PixelFormat::RGBA8,
                preview_divisor: 1,
                doc_is_srgb: true,
            },
        ];
        let (work, primary_count, _) = interleave_prefetch_targets(&targets, true, |_| false);
        assert_eq!(primary_count, 2);
        let order: Vec<(&str, u32)> = work.iter().map(|w| (w.seq.base_dir.as_str(), w.file_index)).collect();
        assert_eq!(
            order,
            vec![
                ("layer_a", 0),
                ("layer_b", 0),
                ("layer_a", 1),
                ("layer_b", 1),
                ("layer_a", 2),
                ("layer_b", 2),
                ("layer_a", 3),
                ("layer_b", 3),
            ]
        );
    }

    #[test]
    fn reduced_linked_cache_stores_compact_bytes_and_composites_directly() {
        let dir = std::env::temp_dir().join(format!("pc_reduced_cache_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        write_test_png(&dir, "f0.png", [200, 100, 50, 255]);

        let seq = Arc::new(LinkedSequence {
            base_dir: dir.to_string_lossy().into_owned(),
            files: vec!["f0.png".into()],
            center_align: true,
            scale: 1.0,
            transform: LinkedSequence::IDENTITY_TRANSFORM,
        });
        let doc_sz = Size::new(8, 8);
        clear_cache();
        resolve_and_cache_linked(&seq, 0, doc_sz, PixelFormat::RGBA8, 4, true).unwrap();
        let rf = lookup_cached_reduced(&seq, 0, doc_sz, PixelFormat::RGBA8, 4).expect("div=4 must cache compact reduced frame");
        assert_eq!((rf.width, rf.height, rf.rgba8.len()), (2, 2, 2 * 2 * 4));

        let mut doc = Document::new("reduced-play", doc_sz, ColorMode::Rgb, SampleType::U8);
        doc.layers.clear();
        let mut layer = Layer::raster("Seq", PixelFormat::RGBA8);
        let cel = photocraft_doc::Cel {
            surface: Surface::new(PixelFormat::RGBA8),
            kind: photocraft_doc::CelKind::Key,
            linked_index: Some(0),
            label: photocraft_doc::LabelColor::default(),
        };
        let mut v = photocraft_doc::VideoData::from_cels(vec![cel], vec![photocraft_doc::CelId(1)], 24.0);
        v.linked = Some(Arc::clone(&seq));
        v.show_altered = true;
        layer.video = Some(v);
        doc.layers.push(layer);
        assert!(can_use_direct_reduced_playback(&doc));
        let (pw, ph, premul, opaque) = compose_direct_reduced_playback_rgba8(&doc, 0, 4).expect("direct reduced compose");
        assert_eq!((pw, ph, premul.len(), opaque), (2, 2, 16, true));
        assert_eq!(&premul[..4], &[200, 100, 50, 255]);

        clear_cache();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn reduced_cache_entry_expands_once_and_matches_contains_matching() {
        let seq = LinkedSequence {
            base_dir: format!("__test_reduced_expand_once_{}", std::process::id()),
            files: vec!["f0.png".into()],
            center_align: true,
            scale: 1.0,
            transform: LinkedSequence::IDENTITY_TRANSFORM,
        };
        let doc_sz = Size::new(8, 8);
        let key = LinkedFrameKey::from_seq(&seq, 0, doc_sz, PixelFormat::RGBA8, 2);
        let reduced = ReducedLinkedFrame {
            width: 4,
            height: 4,
            ox: 0,
            oy: 0,
            full_w: 8,
            full_h: 8,
            div: 2,
            has_alpha: false,
            rgba8: Arc::new([180, 90, 45, 255].repeat(4 * 4)),
        };

        // 1) Local cache verifies get_reduced does not expand and get expands once into `expanded`.
        let local = LinkedFrameCache::with_max_bytes(LINKED_CACHE_MAX_BYTES);
        local.insert_reduced(key, reduced.clone());
        let bytes_before = local.total_bytes();
        let got_r = local.get_reduced(&key).expect("reduced frame must be returned");
        assert_eq!((got_r.width, got_r.height), (4, 4));
        assert_eq!(local.total_bytes(), bytes_before, "get_reduced must not allocate expanded surface");

        let s1 = local.get(&key).expect("first get must expand reduced frame");
        let bytes_after_expand = local.total_bytes();
        assert!(bytes_after_expand > bytes_before);
        assert!(local.contains_matching(&key, &s1), "contains_matching must match expanded surface");
        let s2 = local.get(&key).expect("second get must reuse cached expanded surface");
        assert!(same_surface_tiles(&s1, &s2), "second get must not re-expand into new tiles");
        assert_eq!(local.total_bytes(), bytes_after_expand);

        // 2) Global lookup helpers agree on the same invariant.
        insert_cached_reduced(key, reduced);
        assert!(is_cached(&seq, 0, doc_sz, PixelFormat::RGBA8, 2));
        assert!(lookup_cached_reduced(&seq, 0, doc_sz, PixelFormat::RGBA8, 2).is_some());
        let g1 = lookup_cached(&seq, 0, doc_sz, PixelFormat::RGBA8, 2).expect("global lookup expands once");
        let g2 = lookup_cached(&seq, 0, doc_sz, PixelFormat::RGBA8, 2).expect("global second lookup reuses");
        assert!(same_surface_tiles(&g1, &g2));
        assert!(cached_surface_matches(&seq, 0, doc_sz, PixelFormat::RGBA8, 2, &g1));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn fast_decode_paths_accept_srgb_icc_and_reject_wide_gamut_or_non_srgb_doc() {
        let make_png = |icc: Option<Arc<Vec<u8>>>| -> Vec<u8> {
            let mut doc = Document::new("icc-png", Size::new(8, 8), ColorMode::Rgb, SampleType::U8);
            doc.icc_profile = icc;
            let mut layer = Layer::raster("L", PixelFormat::RGBA8);
            if let Some(s) = layer.surface_mut() {
                s.fill_rect(Rect::new(0, 0, 8, 8), &[0.2, 0.6, 0.9, 1.0]);
            }
            doc.layers.push(layer);
            let opts = photocraft_io::ExportOptions::default();
            let bytes = photocraft_io::export(&doc, "frame.png", &opts).unwrap().bytes;
            let decoded = photocraft_codecs::decode_with(&bytes, &photocraft_codecs::DecodeOptions::default()).unwrap();
            assert_eq!(decoded.icc.is_some(), doc.icc_profile.is_some(), "test PNG must preserve embedded ICC chunk");
            bytes
        };

        let builtin_srgb = craft_cms::Builtin::Srgb.profile().to_bytes();
        let mut custom_profile = craft_cms::Builtin::Srgb.profile().clone();
        custom_profile.description = "Clip Studio Paint sRGB".into();
        let custom_srgb = custom_profile.with_encoded_bytes().to_bytes();
        assert_ne!(custom_srgb, builtin_srgb);

        let p3 = craft_cms::Builtin::DisplayP3.profile().to_bytes();
        let adobe = craft_cms::Builtin::AdobeRgbCompat.profile().to_bytes();

        assert!(is_srgb_icc_bytes(&builtin_srgb));
        assert!(is_srgb_icc_bytes(&custom_srgb));
        assert!(is_srgb_icc_bytes(&custom_srgb), "cached second lookup remains true");
        assert!(!is_srgb_icc_bytes(&p3));
        assert!(!is_srgb_icc_bytes(&adobe));

        let mut doc = Document::new("d", Size::new(8, 8), ColorMode::Rgb, SampleType::U8);
        assert!(doc_is_srgb(&doc));
        doc.icc_profile = Some(Arc::clone(&builtin_srgb));
        assert!(doc_is_srgb(&doc));
        doc.icc_profile = Some(Arc::clone(&custom_srgb));
        assert!(doc_is_srgb(&doc));
        doc.icc_profile = Some(Arc::clone(&p3));
        assert!(!doc_is_srgb(&doc));
        let gray_doc = Document::new("g", Size::new(8, 8), ColorMode::Grayscale, SampleType::U8);
        assert!(!doc_is_srgb(&gray_doc));

        let png_srgb = make_png(Some(builtin_srgb));
        let png_custom = make_png(Some(custom_srgb));
        let png_p3 = make_png(Some(p3));
        let png_adobe = make_png(Some(adobe));

        let seq = LinkedSequence {
            base_dir: String::new(),
            files: vec!["frame.png".into()],
            center_align: false,
            scale: 1.0,
            transform: LinkedSequence::IDENTITY_TRANSFORM,
        };
        let path = Path::new("frame.png");
        let doc_sz = Size::new(8, 8);
        let spec_full_srgb = FastDecodeSpec { doc_size: doc_sz, target_fmt: PixelFormat::RGBA8, div: 1, high_quality: false, doc_is_srgb: true };
        let spec_red_srgb = FastDecodeSpec { doc_size: doc_sz, target_fmt: PixelFormat::RGBA8, div: 2, high_quality: false, doc_is_srgb: true };
        let spec_full_p3 = FastDecodeSpec { doc_is_srgb: false, ..spec_full_srgb };
        let spec_red_p3 = FastDecodeSpec { doc_is_srgb: false, ..spec_red_srgb };

        // Standard sRGB and modified-description sRGB enter all three fast paths when doc is sRGB.
        for png in [&png_srgb, &png_custom] {
            assert!(decode_linked_fast_rgba8(png, path, &seq, spec_full_srgb).unwrap().is_some());
            assert!(decode_linked_reduced_rgba8(png, path, &seq, spec_red_srgb).unwrap().is_some());
            assert!(decode_linked_flat_rgba8_from_bytes(png, path, &seq, doc_sz, 1, true).unwrap().is_some());
            // Non-sRGB document (e.g. Display P3) rejects fast path for ICC-tagged PNGs.
            assert!(decode_linked_fast_rgba8(png, path, &seq, spec_full_p3).unwrap().is_none());
            assert!(decode_linked_reduced_rgba8(png, path, &seq, spec_red_p3).unwrap().is_none());
            assert!(decode_linked_flat_rgba8_from_bytes(png, path, &seq, doc_sz, 1, false).unwrap().is_none());
        }

        // Display P3 and Adobe RGB PNGs reject all three fast paths even when doc is sRGB.
        for png in [&png_p3, &png_adobe] {
            assert!(decode_linked_fast_rgba8(png, path, &seq, spec_full_srgb).unwrap().is_none());
            assert!(decode_linked_reduced_rgba8(png, path, &seq, spec_red_srgb).unwrap().is_none());
            assert!(decode_linked_flat_rgba8_from_bytes(png, path, &seq, doc_sz, 1, true).unwrap().is_none());
        }
    }

    #[test]
    fn direct_reduced_playback_allows_empty_animation_and_empty_raster_layers_but_rejects_drawn_layers() {
        let doc_sz = Size::new(8, 8);
        let seq = Arc::new(LinkedSequence {
            base_dir: format!("__test_direct_reduced_empty_layers_{}", std::process::id()),
            files: vec!["f0.png".into()],
            center_align: true,
            scale: 1.0,
            transform: LinkedSequence::IDENTITY_TRANSFORM,
        });
        let key = LinkedFrameKey::from_seq(&seq, 0, doc_sz, PixelFormat::RGBA8, 2);
        insert_cached_reduced(
            key,
            ReducedLinkedFrame {
                width: 4,
                height: 4,
                ox: 0,
                oy: 0,
                full_w: 8,
                full_h: 8,
                div: 2,
                has_alpha: false,
                rgba8: Arc::new([210, 120, 40, 255].repeat(4 * 4)),
            },
        );

        let mut doc = Document::new("direct-reduced-empty", doc_sz, ColorMode::Rgb, SampleType::U8);
        assert!(doc.is_background(doc.layers[0].id));

        let mut linked_layer = Layer::raster("LinkedSeq", PixelFormat::RGBA8);
        let linked_cel = photocraft_doc::Cel {
            surface: Surface::new(PixelFormat::RGBA8),
            kind: photocraft_doc::CelKind::Key,
            linked_index: Some(0),
            label: photocraft_doc::LabelColor::default(),
        };
        let mut linked_video = photocraft_doc::VideoData::from_cels(vec![linked_cel], vec![photocraft_doc::CelId(1)], 24.0);
        linked_video.linked = Some(Arc::clone(&seq));
        linked_video.show_altered = true;
        linked_layer.video = Some(linked_video);
        doc.layers.push(linked_layer);

        let mut empty_anim = Layer::raster("EmptyAnim", PixelFormat::RGBA8);
        empty_anim.video = Some(photocraft_doc::VideoData::new(vec![Surface::new(PixelFormat::RGBA8)], 24.0));
        doc.layers.push(empty_anim);

        let empty_raster = Layer::raster("EmptyRaster", PixelFormat::RGBA8);
        doc.layers.push(empty_raster);

        assert!(can_use_direct_reduced_playback(&doc));
        let (pw, ph, premul, opaque) = compose_direct_reduced_playback_rgba8(&doc, 0, 2).expect("direct reduced compose");
        assert_eq!((pw, ph, premul.len(), opaque), (4, 4, 4 * 4 * 4, true));
        assert_eq!(&premul[..4], &[210, 120, 40, 255]);

        // Painting a pixel on the non-linked animation layer's cel disables direct reduced playback.
        if let Some(v) = doc.layers[2].video.as_mut()
            && let Some(cid) = v.cel_at(0)
            && let Some(cel) = v.cel_mut(cid)
        {
            cel.surface.write_pixel(1, 1, &[1.0, 0.0, 0.0, 1.0]);
        }
        assert!(!can_use_direct_reduced_playback(&doc));

        // Reset non-linked animation cel to empty, then paint on the transparent raster layer.
        if let Some(v) = doc.layers[2].video.as_mut()
            && let Some(cid) = v.cel_at(0)
            && let Some(cel) = v.cel_mut(cid)
        {
            cel.surface = Surface::new(PixelFormat::RGBA8);
        }
        assert!(can_use_direct_reduced_playback(&doc));
        if let Some(s) = doc.layers[3].surface_mut() {
            s.write_pixel(2, 2, &[0.0, 1.0, 0.0, 1.0]);
        }
        assert!(!can_use_direct_reduced_playback(&doc));
    }

    #[test]
    fn direct_reduced_playback_respects_per_frame_visibility_and_blend_overrides() {
        let doc_sz = Size::new(8, 8);
        let seq = Arc::new(LinkedSequence {
            base_dir: format!("__test_direct_reduced_overrides_{}", std::process::id()),
            files: vec!["f0.png".into(), "f1.png".into()],
            center_align: true,
            scale: 1.0,
            transform: LinkedSequence::IDENTITY_TRANSFORM,
        });
        for idx in 0..2u32 {
            let key = LinkedFrameKey::from_seq(&seq, idx, doc_sz, PixelFormat::RGBA8, 2);
            insert_cached_reduced(
                key,
                ReducedLinkedFrame {
                    width: 4,
                    height: 4,
                    ox: 0,
                    oy: 0,
                    full_w: 8,
                    full_h: 8,
                    div: 2,
                    has_alpha: false,
                    rgba8: Arc::new([180, 90, 40, 255].repeat(4 * 4)),
                },
            );
        }

        let mut doc = Document::new("direct-reduced-overrides", doc_sz, ColorMode::Rgb, SampleType::U8);
        doc.timeline = Some(photocraft_doc::Timeline {
            fps: 24.0,
            duration: 2,
            current: 0,
            work_start: 0,
            work_end: 2,
            ..Default::default()
        });

        let mut linked_layer = Layer::raster("LinkedSeq", PixelFormat::RGBA8);
        let cel0 = photocraft_doc::Cel {
            surface: Surface::new(PixelFormat::RGBA8),
            kind: photocraft_doc::CelKind::Key,
            linked_index: Some(0),
            label: photocraft_doc::LabelColor::default(),
        };
        let cel1 = photocraft_doc::Cel {
            surface: Surface::new(PixelFormat::RGBA8),
            kind: photocraft_doc::CelKind::Key,
            linked_index: Some(1),
            label: photocraft_doc::LabelColor::default(),
        };
        let mut linked_video = photocraft_doc::VideoData::from_cels(
            vec![cel0, cel1],
            vec![photocraft_doc::CelId(1), photocraft_doc::CelId(2)],
            24.0,
        );
        linked_video.linked = Some(Arc::clone(&seq));
        linked_video.show_altered = true;
        linked_layer.video = Some(linked_video);
        doc.layers.push(linked_layer);

        // Hidden non-linked drawn layer with per-frame `visible: Some(true)` override on frame 1.
        let mut hidden_drawn = Layer::raster("HiddenDrawn", PixelFormat::RGBA8);
        hidden_drawn.visible = false;
        let mut drawn_surf = Surface::new(PixelFormat::RGBA8);
        drawn_surf.write_pixel(1, 1, &[1.0, 0.0, 0.0, 1.0]);
        let mut hidden_video = photocraft_doc::VideoData::new(vec![drawn_surf], 24.0);
        hidden_video.extend_hold_by(0, 1);
        hidden_video.overrides.set(
            1,
            photocraft_doc::FrameOverride { visible: Some(true), ..Default::default() },
        );
        hidden_drawn.video = Some(hidden_video);
        doc.layers.push(hidden_drawn);

        assert!(can_use_direct_reduced_playback_at(&doc, 0));
        assert!(compose_direct_reduced_playback_rgba8(&doc, 0, 2).is_some());
        assert!(
            !can_use_direct_reduced_playback_at(&doc, 1),
            "per-frame visible=Some(true) on a hidden drawn layer must disable direct reduced playback on frame 1"
        );
        assert!(compose_direct_reduced_playback_rgba8(&doc, 1, 2).is_none());

        // Clear hidden layer override, then add a per-frame non-Normal blend override on frame 1.
        doc.layers.pop();
        if let Some(v) = doc.layers[1].video.as_mut() {
            v.overrides.set(
                1,
                photocraft_doc::FrameOverride {
                    blend: Some(photocraft_doc::BlendMode::Multiply),
                    ..Default::default()
                },
            );
        }
        assert!(can_use_direct_reduced_playback_at(&doc, 0));
        assert!(compose_direct_reduced_playback_rgba8(&doc, 0, 2).is_some());
        assert!(
            !can_use_direct_reduced_playback_at(&doc, 1),
            "per-frame non-Normal blend override must disable direct reduced playback on frame 1"
        );
        assert!(compose_direct_reduced_playback_rgba8(&doc, 1, 2).is_none());
    }
}
